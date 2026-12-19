//! Constrained decoding (docs/DESIGN.md §6): a reply's answer held to JSON (`response_format`)
//! or to a tool call (`tool_choice`), token by token while it is sampled.
//!
//! A [`Constraint`] knows each token id's bytes ([`TokenBytes`]). While the reply reasons it
//! only refuses an end token; after `</think>` (or from the start, without reasoning) it keeps
//! one or more [`Alternative`]s alive: a JSON value checked against a [`Schema`], or a prefix the
//! answer must start with (a tool call's opening), anything after it. A token is allowed when
//! some alternative takes all of its bytes, an end token when one is complete. Sampling draws
//! from the model's distribution and draws again without a refused token
//! ([`crate::sampling::choose_where`]), so the allowed tokens keep their relative probabilities.
//!
//! A [`Suppression`] refuses, on top of that or alone, every token that would write a letter a
//! request's `suppress` names, in the reasoning as in the answer. Alone it leaves a reply's drafts
//! in place: it is known of a token at once, so a draft it refuses counts as rejected by the target
//! ([`Constraint::mask_rows`]).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use crate::model::Rng;
use crate::pyjson::{self, Value};
use crate::sampling::{self, Generated, Sampling};

/// The one thing a request's `suppress` names: Han letters with no CP932 form.
pub const NOT_CP932_HAN: &str = "not_cp932_han";

/// U+3400..=U+9FFF, a bit a character (the low bit first), set where CP932 has it: 6682 of them, by Python's `cp932` codec,
/// and the same by Windows' code page 932 (WideCharToMultiByte without best fit).
static CP932_HAN: &[u8; 3456] = include_bytes!("cp932_han.bin");
const CP932_HAN_FIRST: u32 = 0x3400;
/// Real Japanese kanji CP932 has no form of, which a reply may still write.
const BEYOND_CP932: [char; 8] = ['塡', '剝', '頰', '噓', '俱', '繫', '鷗', '醬'];

/// Whether a suppression refuses this character: a Han letter in U+3400-U+9FFF with no CP932 form (U+4DC0-U+4DFF, between the two
/// blocks, are hexagrams, not letters), or a letter of a script CP932 has none of and a Japanese reply never writes, which Qwen4-35B-A3B
/// slips into one: Hangul (its syllables, jamo and compatibility jamo; 10 of 102 Japanese answers with the Han suppressed, 2026-12-09),
/// Thai and Lao, the Indic scripts. Greek and Cyrillic stay: CP932 has them, and Japanese writes β-グルカン.
fn suppressed_letter(code: u32) -> bool {
    if matches!(code, 0x0900..=0x0DFF | 0x0E00..=0x0EFF | 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7A3 | 0xD7B0..=0xD7FF) {
        return true;
    }
    if !matches!(code, 0x3400..=0x4DBF | 0x4E00..=0x9FFF) {
        return false;
    }
    let at = (code - CP932_HAN_FIRST) as usize;
    CP932_HAN[at / 8] & (1 << (at % 8)) == 0 && char::from_u32(code).is_none_or(|letter| !BEYOND_CP932.contains(&letter))
}

/// What the bytes so far leave open of a character that could be a suppressed letter: every one is three bytes long and
/// starts with 0xE0 to 0xED (U+0800-U+D7FF). A token can end inside one, the next finish it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct OpenLetter {
    /// 0: none.
    lead: u8,
    /// 0: not yet.
    second: u8,
}

impl OpenLetter {
    /// Read a byte; whether it finished a suppressed letter. Anything else that breaks the character closes it, as a decode
    /// does, which writes a replacement character there.
    fn read(&mut self, byte: u8) -> bool {
        let OpenLetter { lead, second } = std::mem::take(self);
        if lead != 0 && byte & 0xC0 == 0x80 {
            if second == 0 {
                *self = OpenLetter { lead, second: byte };
                return false;
            }
            let code = (u32::from(lead & 0x0F) << 12) | (u32::from(second & 0x3F) << 6) | u32::from(byte & 0x3F);
            return suppressed_letter(code);
        }
        if matches!(byte, 0xE0..=0xED) {
            self.lead = byte;
        }
        false
    }

    /// Read a token's bytes; whether they finished a suppressed letter.
    fn read_all(&mut self, bytes: &[u8]) -> bool {
        // (no short cut: what is left open has to be known after any of them)
        bytes.iter().fold(false, |found, &byte| self.read(byte) | found)
    }
}

/// Which tokens a suppression refuses, whatever came before and after what came before.
pub struct SuppressedTokens {
    /// Those whose own bytes hold a suppressed letter, ascending: a row's mask.
    always: Vec<u32>,
    /// The same, a bit a token.
    bits: Vec<u64>,
    /// Those whose first byte goes on a character: they may finish a letter the last token left open.
    openers: Vec<u32>,
}

impl SuppressedTokens {
    fn new(tokens: &TokenBytes) -> SuppressedTokens {
        let mut table = SuppressedTokens { always: Vec::new(), bits: vec![0; tokens.bytes.len().div_ceil(64)], openers: Vec::new() };
        for token in 0..tokens.bytes.len() as u32 {
            // (a control token is never refused: an end token ends any reply)
            let Some(bytes) = tokens.text_of(token) else { continue };
            if OpenLetter::default().read_all(bytes) {
                table.always.push(token);
                table.bits[token as usize / 64] |= 1 << (token % 64);
            } else if bytes.first().is_some_and(|byte| byte & 0xC0 == 0x80) {
                table.openers.push(token);
            }
        }
        table
    }

    /// How many tokens are always refused, and how many may finish a letter.
    pub fn counts(&self) -> (usize, usize) {
        (self.always.len(), self.openers.len())
    }

    fn always_refused(&self, token: u32) -> bool {
        self.bits.get(token as usize / 64).is_some_and(|word| word & (1 << (token % 64)) != 0)
    }
}

/// A reply's suppression as far as it has gone: the table, and what the reply has left open.
#[derive(Clone)]
pub struct Suppression {
    tokens: Arc<TokenBytes>,
    open: OpenLetter,
}

impl Suppression {
    pub fn new(tokens: Arc<TokenBytes>) -> Suppression {
        Suppression { tokens, open: OpenLetter::default() }
    }

    /// Whether `token` may come next.
    pub fn allows(&self, token: u32) -> bool {
        !self.tokens.suppressed().always_refused(token) && (self.open == OpenLetter::default() || !self.finishes(token))
    }

    /// Whether `token` finishes a suppressed letter left open.
    fn finishes(&self, token: u32) -> bool {
        let mut open = self.open;
        self.tokens.bytes.get(token as usize).is_some_and(|bytes| open.read_all(bytes))
    }

    /// Take `token`.
    pub fn advance(&mut self, token: u32) {
        if let Some(bytes) = self.tokens.bytes.get(token as usize) {
            self.open.read_all(bytes);
        }
    }

    /// The refused tokens of a row at negative infinity.
    pub fn mask(&self, row: &mut [f32]) {
        let table = self.tokens.suppressed();
        for &token in &table.always {
            if let Some(logit) = row.get_mut(token as usize) {
                *logit = f32::NEG_INFINITY;
            }
        }
        if self.open != OpenLetter::default() {
            for &token in table.openers.iter().filter(|&&token| self.finishes(token)) {
                if let Some(logit) = row.get_mut(token as usize) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Close tag of a thinking block (Qwen, DeepSeek-V4.1, and compatible templates).
const THINK_CLOSE: &[u8] = b"</think>";
/// Muse-Glimmer thinking segment header after `<|start|>assistant` and post-`<|eom|>` restart prefix.
const MUSE_THINK_OPEN: &[u8] = b" to=self<|message|>";
const MUSE_AFTER_EOM: &[u8] = b"<|start|>assistant";
/// Whitespace in a row the JSON may hold: a pretty-printed line's indentation fits, a model
/// stuck emitting newlines does not.
const WHITESPACE_RUN: usize = 64;
/// Whitespace before the value starts, or after it ends: a model that wanted to write prose
/// otherwise padded the answer with lines of it (16 blank lines before a `{`).
const WHITESPACE_AROUND: usize = 4;
/// Characters a number may hold.
const NUMBER_LENGTH: usize = 40;
/// How deep a schema may nest, `$ref`s followed.
const SCHEMA_DEPTH: usize = 48;

/// The bytes each token id stands for, and whether it is a control token.
pub struct TokenBytes {
    bytes: Vec<Vec<u8>>,
    special: Vec<bool>,
    /// The template's `</think>` when it is one added token: only it ends a reasoning.
    think_close: Option<u32>,
    /// [`TokenBytes::suppressed`], built on first use.
    suppressed: OnceLock<SuppressedTokens>,
    /// [`TokenBytes::void`], built on first use.
    void: OnceLock<Vec<u32>>,
}

impl TokenBytes {
    /// How many token ids there are.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The bytes a token is in a rendered text: what it spells, a special or added one's own text (none for an id that is no
    /// token).
    pub fn bytes_of(&self, token: u32) -> &[u8] {
        self.bytes.get(token as usize).map_or(&[], Vec::as_slice)
    }

    /// What a token spells; none for a special one.
    pub fn text_of(&self, token: u32) -> Option<&[u8]> {
        let at = token as usize;
        (!*self.special.get(at)?).then(|| self.bytes[at].as_slice())
    }

    pub fn new(bytes: Vec<Vec<u8>>, special: Vec<bool>) -> TokenBytes {
        assert_eq!(bytes.len(), special.len());
        TokenBytes { bytes, special, think_close: None, suppressed: OnceLock::new(), void: OnceLock::new() }
    }

    /// The tokens a suppression refuses, read off the vocabulary once, by the first request that asks.
    pub fn suppressed(&self) -> &SuppressedTokens {
        self.suppressed.get_or_init(|| SuppressedTokens::new(self))
    }

    /// The same, with the vocabulary's `</think>` token: a reasoning ends at it, never at the same
    /// text written otherwise (the reasoning quoting the tag), as the worker's reasoning_end does.
    pub fn with_think_close(mut self, token: Option<u32>) -> TokenBytes {
        self.think_close = token;
        self
    }

    /// The ids in the table that no token has (no bytes), read off it once.
    fn void(&self) -> &[u32] {
        self.void.get_or_init(|| (0..self.bytes.len()).filter(|&at| self.bytes[at].is_empty()).map(|at| at as u32).collect())
    }

    /// A token's bytes and whether it is a control token; None for an id no token has.
    fn get(&self, token: u32) -> Option<(&[u8], bool)> {
        let index = token as usize;
        let bytes = self.bytes.get(index).filter(|bytes| !bytes.is_empty())?;
        Some((bytes.as_slice(), self.special[index]))
    }
}

/// GPT-2's byte-level BPE alphabet, read back: the character each byte is written as.
pub fn byte_level_decoder() -> HashMap<char, u8> {
    let mut bytes: Vec<u32> = (u32::from(b'!')..=u32::from(b'~')).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut chars = bytes.clone();
    let mut extra = 0;
    for byte in 0..256u32 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(256 + extra);
            extra += 1;
        }
    }
    bytes.into_iter().zip(chars).map(|(byte, char)| (char::from_u32(char).unwrap(), byte as u8)).collect()
}

/// A JSON Schema, compiled: the subset structured outputs use (`type` and its lists, `properties`,
/// `required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`/`oneOf`, `$ref` into
/// `$defs`/`definitions`, recursion included). Keywords it does not hold to (`pattern`,
/// `minLength`, `format`, ...) are accepted and not enforced; an `anyOf` whose alternatives a
/// value's first byte does not tell apart is held to JSON alone there.
#[derive(Debug, Clone)]
pub struct Schema {
    nodes: Vec<Node>,
    root: usize,
}

#[derive(Debug, Clone)]
enum Node {
    Any,
    Object { properties: Vec<(Vec<u8>, usize)>, required: Vec<usize>, additional: Option<usize> },
    Array { items: usize },
    Str,
    Number { integer: bool },
    Bool,
    Null,
    /// `enum`/`const`: the values as JSON text.
    Literals(Vec<Vec<u8>>),
    Union(Vec<usize>),
}

/// Index of [`Node::Any`] in every schema.
const ANY: usize = 0;

/// An object's properties (names as JSON string bodies, with their nodes), the required ones'
/// indices, and the node of any other key (none: no other keys).
type ObjectShape<'a> = (&'a [(Vec<u8>, usize)], &'a [usize], Option<usize>);

impl Schema {
    /// `{"type": "json_object"}`: any JSON object.
    pub fn any_object() -> Schema {
        Schema { nodes: vec![Node::Any, Node::Object { properties: Vec::new(), required: Vec::new(), additional: Some(ANY) }], root: 1 }
    }

    pub fn compile(schema: &Value) -> Result<Schema, String> {
        let mut compiler = Compiler { root: schema, nodes: vec![Node::Any], refs: HashMap::new() };
        let root = compiler.node(schema, 0)?;
        Ok(Schema { nodes: compiler.nodes, root })
    }

    /// The node a value starting with `byte` is checked against, if one may start so.
    fn resolve(&self, node: usize, byte: u8) -> Option<usize> {
        match &self.nodes[node] {
            Node::Union(choices) => {
                let mut fits = choices.iter().filter_map(|&choice| self.resolve(choice, byte));
                let first = fits.next()?;
                Some(if fits.next().is_some() { ANY } else { first })
            }
            Node::Any => starts_value(byte).then_some(node),
            Node::Object { .. } => (byte == b'{').then_some(node),
            Node::Array { .. } => (byte == b'[').then_some(node),
            Node::Str => (byte == b'"').then_some(node),
            Node::Number { .. } => (byte == b'-' || byte.is_ascii_digit()).then_some(node),
            Node::Bool => (byte == b't' || byte == b'f').then_some(node),
            Node::Null => (byte == b'n').then_some(node),
            Node::Literals(values) => values.iter().any(|value| value.first() == Some(&byte)).then_some(node),
        }
    }

    /// An object node's properties, required ones and the schema of other keys (none: no others).
    fn object(&self, node: usize) -> ObjectShape<'_> {
        match &self.nodes[node] {
            Node::Object { properties, required, additional } => (properties, required, *additional),
            _ => (&[], &[], Some(ANY)),
        }
    }
}

fn starts_value(byte: u8) -> bool {
    matches!(byte, b'{' | b'[' | b'"' | b'-' | b't' | b'f' | b'n') || byte.is_ascii_digit()
}

struct Compiler<'a> {
    root: &'a Value,
    nodes: Vec<Node>,
    refs: HashMap<String, usize>,
}

impl Compiler<'_> {
    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn node(&mut self, schema: &Value, depth: usize) -> Result<usize, String> {
        if depth > SCHEMA_DEPTH {
            return Err("the JSON schema nests too deeply".into());
        }
        let fields = match schema {
            Value::Bool(true) => return Ok(ANY),
            Value::Object(fields) => fields,
            _ => return Err("a JSON schema must be an object".into()),
        };
        if fields.is_empty() {
            return Ok(ANY);
        }
        if let Some(reference) = schema.get("$ref") {
            let Some(reference) = reference.as_str() else { return Err("a JSON schema $ref must be a string".into()) };
            return self.reference(reference, depth);
        }
        if let Some(value) = schema.get("const") {
            return Ok(self.push(Node::Literals(vec![pyjson::dumps(value).into_bytes()])));
        }
        if let Some(values) = schema.get("enum") {
            let Value::Array(values) = values else { return Err("a JSON schema enum must be a list".into()) };
            if values.is_empty() {
                return Err("a JSON schema enum must not be empty".into());
            }
            return Ok(self.push(Node::Literals(values.iter().map(|value| pyjson::dumps(value).into_bytes()).collect())));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(choices) = schema.get(key) {
                let Value::Array(choices) = choices else { return Err(format!("a JSON schema {key} must be a list")) };
                let nodes = choices.iter().map(|choice| self.node(choice, depth + 1)).collect::<Result<Vec<_>, _>>()?;
                return Ok(self.push(Node::Union(nodes)));
            }
        }
        match schema.get("type") {
            None if schema.get("properties").is_some() => self.typed("object", schema, depth),
            None if schema.get("items").is_some() => self.typed("array", schema, depth),
            None => Ok(ANY),
            Some(Value::Str(kind)) => self.typed(kind, schema, depth),
            Some(Value::Array(kinds)) => {
                let mut nodes = Vec::new();
                for kind in kinds {
                    let kind = kind.as_str().ok_or("a JSON schema type must be a string")?;
                    nodes.push(self.typed(kind, schema, depth)?);
                }
                Ok(self.push(Node::Union(nodes)))
            }
            Some(_) => Err("a JSON schema type must be a string or a list".into()),
        }
    }

    fn typed(&mut self, kind: &str, schema: &Value, depth: usize) -> Result<usize, String> {
        Ok(match kind {
            "object" => {
                let mut properties = Vec::new();
                let mut names = Vec::new();
                if let Some(given) = schema.get("properties") {
                    let Value::Object(given) = given else { return Err("JSON schema properties must be an object".into()) };
                    for (name, property) in given {
                        let node = self.node(property, depth + 1)?;
                        properties.push((json_string_body(name), node));
                        names.push(name.as_str());
                    }
                }
                let required = match schema.get("required") {
                    None => Vec::new(),
                    Some(Value::Array(list)) => {
                        let mut required = Vec::new();
                        for name in list {
                            let index = name.as_str().and_then(|name| names.iter().position(|known| *known == name))
                                .ok_or("a JSON schema requires a property it does not define")?;
                            required.push(index);
                        }
                        required
                    }
                    Some(_) => return Err("JSON schema required must be a list".into()),
                };
                let additional = match schema.get("additionalProperties") {
                    None | Some(Value::Bool(true)) => Some(ANY),
                    Some(Value::Bool(false)) => None,
                    Some(other) => Some(self.node(other, depth + 1)?),
                };
                self.push(Node::Object { properties, required, additional })
            }
            "array" => {
                let items = match schema.get("items") {
                    None => ANY,
                    Some(items) => self.node(items, depth + 1)?,
                };
                self.push(Node::Array { items })
            }
            "string" => self.push(Node::Str),
            "number" => self.push(Node::Number { integer: false }),
            "integer" => self.push(Node::Number { integer: true }),
            "boolean" => self.push(Node::Bool),
            "null" => self.push(Node::Null),
            other => return Err(format!("JSON schema type {other} is not supported")),
        })
    }

    /// A `$ref` to `#/$defs/<name>` or `#/definitions/<name>`, compiled once (a recursive one
    /// refers to its own node).
    fn reference(&mut self, reference: &str, depth: usize) -> Result<usize, String> {
        if let Some(&node) = self.refs.get(reference) {
            return Ok(node);
        }
        let root = self.root;
        let target = ["$defs", "definitions"].into_iter().find_map(|section| {
            let name = reference.strip_prefix("#/")?.strip_prefix(section)?.strip_prefix('/')?;
            root.get(section)?.get(name)
        });
        let Some(target) = target else { return Err(format!("JSON schema $ref {reference} is not supported")) };
        let placeholder = self.push(Node::Any);
        self.refs.insert(reference.to_string(), placeholder);
        let compiled = self.node(target, depth + 1)?;
        self.nodes[placeholder] = self.nodes[compiled].clone();
        Ok(placeholder)
    }
}

/// A name as it appears between a JSON string's quotes.
fn json_string_body(name: &str) -> Vec<u8> {
    let quoted = pyjson::dumps(&Value::Str(name.to_string())).into_bytes();
    quoted[1..quoted.len() - 1].to_vec()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjectState {
    KeyOrClose,
    Key,
    Colon,
    Value,
    CommaOrClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayState {
    ValueOrClose,
    Value,
    CommaOrClose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumberState {
    Sign,
    Zero,
    Int,
    Dot,
    Fraction,
    E,
    ExponentSign,
    Exponent,
}

impl NumberState {
    fn complete(self) -> bool {
        matches!(self, NumberState::Zero | NumberState::Int | NumberState::Fraction | NumberState::Exponent)
    }

    fn first(byte: u8) -> NumberState {
        match byte {
            b'-' => NumberState::Sign,
            b'0' => NumberState::Zero,
            _ => NumberState::Int,
        }
    }

    fn next(self, byte: u8, integer: bool) -> Option<NumberState> {
        Some(match (self, byte) {
            (NumberState::Sign, b'0') => NumberState::Zero,
            (NumberState::Sign | NumberState::Int, b'1'..=b'9') | (NumberState::Int, b'0') => NumberState::Int,
            (NumberState::Zero | NumberState::Int, b'.') if !integer => NumberState::Dot,
            (NumberState::Zero | NumberState::Int | NumberState::Fraction, b'e' | b'E') if !integer => NumberState::E,
            (NumberState::Dot | NumberState::Fraction, b'0'..=b'9') => NumberState::Fraction,
            (NumberState::E, b'+' | b'-') => NumberState::ExponentSign,
            (NumberState::E | NumberState::ExponentSign | NumberState::Exponent, b'0'..=b'9') => NumberState::Exponent,
            _ => return None,
        })
    }
}

/// String escapes: 0 none, 1 after a backslash, 2..=5 hex digits of `\u` left (5: four).
type Escape = u8;

#[derive(Debug, Clone)]
enum Frame {
    /// A value of the node, not started.
    Value(usize),
    Object { node: usize, state: ObjectState, seen: Vec<bool>, property: Option<usize> },
    /// An object's key: its raw bytes so far.
    Key { node: usize, buffer: Vec<u8>, escape: Escape },
    Array { items: usize, state: ArrayState },
    Str { escape: Escape },
    Number { integer: bool, state: NumberState, length: usize },
    /// Literal texts still possible, `at` bytes matched.
    Literal { choices: Vec<Vec<u8>>, at: usize },
}

enum Step {
    Taken,
    Refused,
    /// The frame's value ended before the byte, which its parent reads.
    Again,
}

/// One JSON value checked against a [`Schema`] byte by byte: whitespace around it, then nothing.
#[derive(Debug, Clone)]
pub struct JsonMatcher {
    schema: Arc<Schema>,
    stack: Vec<Frame>,
    whitespace: usize,
}

impl JsonMatcher {
    pub fn new(schema: Arc<Schema>) -> JsonMatcher {
        let root = schema.root;
        JsonMatcher { schema, stack: vec![Frame::Value(root)], whitespace: 0 }
    }

    /// The value is complete (a number or literal at the top level completes here).
    pub fn complete(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Number { state, .. }] => state.complete(),
            [Frame::Literal { choices, at }] => choices.iter().any(|choice| choice.len() == *at),
            _ => false,
        }
    }

    pub fn feed_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&byte| self.feed(byte))
    }

    pub fn feed(&mut self, byte: u8) -> bool {
        if !is_space(byte) {
            self.whitespace = 0;
        }
        loop {
            let Some(frame) = self.stack.pop() else { return self.space(byte) };
            match self.step(frame, byte) {
                Step::Taken => return true,
                Step::Refused => return false,
                Step::Again => {}
            }
        }
    }

    fn space(&mut self, byte: u8) -> bool {
        self.whitespace += 1;
        let around = matches!(self.stack.as_slice(), [] | [Frame::Value(_)]);
        is_space(byte) && self.whitespace <= if around { WHITESPACE_AROUND } else { WHITESPACE_RUN }
    }

    fn taken(ok: bool) -> Step {
        if ok { Step::Taken } else { Step::Refused }
    }

    /// `frame` (popped) reads `byte`, pushing back what goes on.
    fn step(&mut self, frame: Frame, byte: u8) -> Step {
        match frame {
            Frame::Value(node) => {
                if is_space(byte) {
                    self.stack.push(Frame::Value(node));
                    return Self::taken(self.space(byte));
                }
                let Some(node) = self.schema.resolve(node, byte) else { return Step::Refused };
                let started = match &self.schema.nodes[node] {
                    Node::Object { properties, .. } => {
                        Frame::Object { node, state: ObjectState::KeyOrClose, seen: vec![false; properties.len()], property: None }
                    }
                    Node::Array { items } => Frame::Array { items: *items, state: ArrayState::ValueOrClose },
                    Node::Str => Frame::Str { escape: 0 },
                    Node::Number { integer } => Frame::Number { integer: *integer, state: NumberState::first(byte), length: 1 },
                    Node::Bool => literal(&[b"true", b"false"], byte),
                    Node::Null => literal(&[b"null"], byte),
                    Node::Literals(values) => {
                        Frame::Literal { choices: values.iter().filter(|value| value.first() == Some(&byte)).cloned().collect(), at: 1 }
                    }
                    Node::Any => match byte {
                        b'{' => Frame::Object { node: ANY, state: ObjectState::KeyOrClose, seen: Vec::new(), property: None },
                        b'[' => Frame::Array { items: ANY, state: ArrayState::ValueOrClose },
                        b'"' => Frame::Str { escape: 0 },
                        b't' | b'f' => literal(&[b"true", b"false"], byte),
                        b'n' => literal(&[b"null"], byte),
                        _ => Frame::Number { integer: false, state: NumberState::first(byte), length: 1 },
                    },
                    Node::Union(_) => return Step::Refused,
                };
                self.stack.push(started);
                self.finish_literal();
                Step::Taken
            }
            Frame::Object { node, state, seen, property } => {
                if is_space(byte) {
                    self.stack.push(Frame::Object { node, state, seen, property });
                    return Self::taken(self.space(byte));
                }
                let (properties, required, additional) = self.schema.object(node);
                match (state, byte) {
                    (ObjectState::KeyOrClose | ObjectState::Key, b'"') => {
                        self.stack.push(Frame::Object { node, state: ObjectState::Colon, seen, property });
                        self.stack.push(Frame::Key { node, buffer: Vec::new(), escape: 0 });
                        Step::Taken
                    }
                    (ObjectState::KeyOrClose | ObjectState::CommaOrClose, b'}') => {
                        if required.iter().any(|&index| !seen[index]) {
                            return Step::Refused;
                        }
                        self.ended();
                        Step::Taken
                    }
                    (ObjectState::Colon, b':') => {
                        let value = property.map_or(additional.unwrap_or(ANY), |index| properties[index].1);
                        self.stack.push(Frame::Object { node, state: ObjectState::Value, seen, property });
                        self.stack.push(Frame::Value(value));
                        Step::Taken
                    }
                    (ObjectState::CommaOrClose, b',') => {
                        // A closed object with every property given takes no more keys.
                        if additional.is_none() && seen.iter().all(|seen| *seen) {
                            return Step::Refused;
                        }
                        self.stack.push(Frame::Object { node, state: ObjectState::Key, seen, property: None });
                        Step::Taken
                    }
                    _ => Step::Refused,
                }
            }
            Frame::Key { node, mut buffer, mut escape } => {
                let Some(closing) = string_byte(&mut escape, byte) else { return Step::Refused };
                let schema = Arc::clone(&self.schema);
                let (properties, _, additional) = schema.object(node);
                let Some(Frame::Object { seen, property, .. }) = self.stack.last_mut() else { return Step::Refused };
                if closing {
                    let matched = properties.iter().position(|(name, _)| *name == buffer);
                    match matched {
                        Some(index) if seen[index] => return Step::Refused,
                        Some(index) => seen[index] = true,
                        None if additional.is_none() => return Step::Refused,
                        None => {}
                    }
                    *property = matched;
                    return Step::Taken;
                }
                buffer.push(byte);
                let possible = additional.is_some()
                    || properties.iter().enumerate().any(|(index, (name, _))| !seen[index] && name.starts_with(&buffer));
                self.stack.push(Frame::Key { node, buffer, escape });
                Self::taken(possible)
            }
            Frame::Array { items, state } => {
                if is_space(byte) && state != ArrayState::Value {
                    self.stack.push(Frame::Array { items, state });
                    return Self::taken(self.space(byte));
                }
                match (state, byte) {
                    (ArrayState::ValueOrClose | ArrayState::CommaOrClose, b']') => {
                        self.ended();
                        Step::Taken
                    }
                    (ArrayState::CommaOrClose, b',') => {
                        self.stack.push(Frame::Array { items, state: ArrayState::Value });
                        self.stack.push(Frame::Value(items));
                        Step::Taken
                    }
                    (ArrayState::ValueOrClose, _) => {
                        // the byte starts the first item
                        self.stack.push(Frame::Array { items, state: ArrayState::Value });
                        self.stack.push(Frame::Value(items));
                        Step::Again
                    }
                    _ => Step::Refused,
                }
            }
            Frame::Str { mut escape } => match string_byte(&mut escape, byte) {
                None => Step::Refused,
                Some(true) => {
                    self.ended();
                    Step::Taken
                }
                Some(false) => {
                    self.stack.push(Frame::Str { escape });
                    Step::Taken
                }
            },
            Frame::Number { integer, state, length } => match state.next(byte, integer) {
                Some(next) => {
                    self.stack.push(Frame::Number { integer, state: next, length: length + 1 });
                    Self::taken(length < NUMBER_LENGTH)
                }
                None if state.complete() => {
                    self.ended();
                    Step::Again
                }
                None => Step::Refused,
            },
            Frame::Literal { mut choices, at } => {
                if choices.iter().any(|choice| choice.get(at) == Some(&byte)) {
                    choices.retain(|choice| choice.get(at) == Some(&byte));
                    self.stack.push(Frame::Literal { choices, at: at + 1 });
                    self.finish_literal();
                    return Step::Taken;
                }
                if !choices.iter().any(|choice| choice.len() == at) {
                    return Step::Refused;
                }
                // A literal another extends ("1" of "1" and "12") ends before this byte.
                self.ended();
                Step::Again
            }
        }
    }

    /// A literal no other way extends, and done, has ended.
    fn finish_literal(&mut self) {
        if let Some(Frame::Literal { choices, at }) = self.stack.last() {
            if !choices.is_empty() && choices.iter().all(|choice| choice.len() == *at) {
                self.stack.pop();
                self.ended();
            }
        }
    }

    /// A value (already off the stack) has ended: its parent moves on.
    fn ended(&mut self) {
        match self.stack.last_mut() {
            Some(Frame::Object { state, .. }) => *state = ObjectState::CommaOrClose,
            Some(Frame::Array { state, .. }) => *state = ArrayState::CommaOrClose,
            _ => {}
        }
    }
}

/// A Literal frame for those of `words` that start with `byte`.
fn literal(words: &[&[u8]], byte: u8) -> Frame {
    Frame::Literal { choices: words.iter().filter(|word| word.first() == Some(&byte)).map(|word| word.to_vec()).collect(), at: 1 }
}

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// A byte inside a JSON string, advancing `escape`: None when it cannot be one (a raw control
/// character, a bad escape), Some(true) for the closing quote.
fn string_byte(escape: &mut Escape, byte: u8) -> Option<bool> {
    match *escape {
        0 => match byte {
            b'"' => Some(true),
            b'\\' => {
                *escape = 1;
                Some(false)
            }
            0x00..=0x1f => None,
            _ => Some(false),
        },
        1 => {
            *escape = match byte {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                b'u' => 5,
                _ => return None,
            };
            Some(false)
        }
        left => {
            if !byte.is_ascii_hexdigit() {
                return None;
            }
            *escape = if left == 2 { 0 } else { left - 1 };
            Some(false)
        }
    }
}

/// One way the answer may go.
#[derive(Debug, Clone)]
pub enum Alternative {
    Json(JsonMatcher),
    /// The answer starts with `rest` (after at most `whitespace` whitespace bytes), then goes on
    /// as `then`.
    Prefix { rest: Vec<u8>, whitespace: usize, then: Box<Alternative> },
    /// Anything up to and including `marker` (the bytes seen of it in `tail`), then `then`.
    Until { marker: Vec<u8>, tail: Vec<u8>, then: Box<Alternative> },
    /// Exactly `rest`, then nothing but the end.
    Exact { rest: Vec<u8> },
    Free,
}

impl Alternative {
    pub fn json(schema: Schema) -> Alternative {
        Alternative::Json(JsonMatcher::new(Arc::new(schema)))
    }

    /// The answer starts with `text`, then anything.
    pub fn prefix(text: &str, whitespace: usize) -> Alternative {
        Alternative::Prefix { rest: text.as_bytes().to_vec(), whitespace, then: Box::new(Alternative::Free) }
    }

    /// The answer starts with `text`, then follows `then` (e.g. a segment header followed by JSON).
    pub fn prefix_then(text: &str, whitespace: usize, then: Alternative) -> Alternative {
        Alternative::Prefix { rest: text.as_bytes().to_vec(), whitespace, then: Box::new(then) }
    }

    /// One call: the answer starts with `text`, goes on to `marker` (the call's close), then is
    /// exactly `close` and ends.
    pub fn single_call(text: &str, whitespace: usize, marker: &str, close: &str) -> Alternative {
        let closing = Alternative::Exact { rest: close.as_bytes().to_vec() };
        let until = Alternative::Until { marker: marker.as_bytes().to_vec(), tail: Vec::new(), then: Box::new(closing) };
        Alternative::Prefix { rest: text.as_bytes().to_vec(), whitespace, then: Box::new(until) }
    }

    /// Take a token's bytes; `special` (a control token) only the non-JSON ways take.
    fn take(&mut self, bytes: &[u8], special: bool) -> bool {
        if let Alternative::Json(json) = self {
            return !special && json.feed_all(bytes);
        }
        bytes.iter().all(|&byte| self.take_byte(byte))
    }

    fn take_byte(&mut self, byte: u8) -> bool {
        match self {
            Alternative::Json(json) => json.feed(byte),
            Alternative::Free => true,
            Alternative::Exact { rest } => {
                if rest.first() != Some(&byte) {
                    return false;
                }
                rest.remove(0);
                true
            }
            Alternative::Prefix { rest, whitespace, then } => {
                if rest.first() == Some(&byte) {
                    rest.remove(0);
                    // (whitespace may only come before the prefix starts)
                    *whitespace = 0;
                } else if *whitespace > 0 && is_space(byte) {
                    *whitespace -= 1;
                } else {
                    return false;
                }
                if rest.is_empty() {
                    let then = std::mem::replace(then, Box::new(Alternative::Free));
                    *self = *then;
                }
                true
            }
            Alternative::Until { marker, tail, then } => {
                tail.push(byte);
                if tail.ends_with(marker) {
                    let then = std::mem::replace(then, Box::new(Alternative::Free));
                    *self = *then;
                } else if tail.len() > marker.len() {
                    tail.remove(0);
                }
                true
            }
        }
    }

    fn can_end(&self) -> bool {
        match self {
            Alternative::Json(json) => json.complete(),
            Alternative::Free => true,
            Alternative::Exact { rest } => rest.is_empty(),
            Alternative::Prefix { .. } | Alternative::Until { .. } => false,
        }
    }
}

/// Optional Muse-Glimmer thinking phase (` to=self<|message|>...<|eom|><|start|>assistant`)
/// before the reply's constrained segment (` to=user<|message|>{json}` or ` to={tool}<|message|>...`).
#[derive(Clone)]
enum MuseThink {
    /// At `<|start|>assistant`: may enter thinking (` to=self<|message|>`) or go directly to `alternatives`.
    Opening { index: usize, eom: u32, saved: Vec<Alternative> },
    /// Inside ` to=self<|message|>...` reasoning body: all non-end tokens allowed (drafting stays enabled) until `<|eom|>`.
    Body { eom: u32 },
    /// Immediately after `<|eom|>`: must emit `<|start|>assistant` before enforcing `alternatives`.
    AfterEom { index: usize },
}

/// A reply held to its [`Alternative`]s after its reasoning, and (or only) to a [`Suppression`].
#[derive(Clone)]
pub struct Constraint {
    tokens: Arc<TokenBytes>,
    end: Vec<u32>,
    /// While the reply reasons: its last bytes, to see `</think>` across tokens.
    thinking: Option<Vec<u8>>,
    /// Muse-Glimmer optional thinking phase (` to=self<|message|>...<|eom|><|start|>assistant`).
    muse_think: Option<MuseThink>,
    /// None: only the suppression holds the reply.
    alternatives: Vec<Alternative>,
    suppression: Option<Suppression>,
    /// (token, tokens left): a token refused for the reply's next few tokens, as a reply that looped goes on
    /// (crates/straydog/src/loop_guard.rs): the token its copies began with.
    bans: Vec<(u32, u32)>,
    /// The template's `</think>` token and whether the reply still reasons: once it does not, the token is refused
    /// ([`Constraint::closing_once`]).
    close_after: Option<(u32, bool)>,
}

impl Constraint {
    /// `thinking`: the reply starts as reasoning, held to nothing but going on until `</think>`.
    pub fn new(tokens: Arc<TokenBytes>, end: &[u32], thinking: bool, alternatives: Vec<Alternative>) -> Constraint {
        Constraint { tokens, end: end.to_vec(), thinking: thinking.then(Vec::new), muse_think: None, alternatives,
                     suppression: None, bans: Vec::new(), close_after: None }
    }

    /// Allow an optional Muse-Glimmer thinking segment (` to=self<|message|>...<|eom|><|start|>assistant`)
    /// before enforcing the constraint's alternatives, keeping speculative drafting active during reasoning.
    pub fn with_muse_thinking(mut self, eom: u32) -> Constraint {
        if !self.alternatives.is_empty() {
            self.thinking = None;
            self.muse_think = Some(MuseThink::Opening { index: 0, eom, saved: self.alternatives.clone() });
        }
        self
    }

    fn has_alternatives(&self) -> bool {
        !self.alternatives.is_empty() || self.muse_think.is_some()
    }

    /// Whether the reply, as it stands, takes drafts ([`Constraint::allowed_prefix`], [`Constraint::mask_rows`]): held by a
    /// suppression alone; else while it reasons (to the template's `</think>` token), and once a way it may go is free, past a
    /// forced call's opening. There it may take any token there is (an end token where it may end), which a row's mask says as
    /// cheaply as a suppression's refusals. Elsewhere (a call's opening, JSON, a named call's close) every token is chosen against
    /// the alternatives one by one. A forced call took no drafts at all before: Dogmind's file written right after a reasoning it
    /// had stopped (`tool_choice` required, 18,792 tokens in one call) came at one token a pass, 44.9 tok/s on two R9700 with
    /// DeepSeek-V4.1, where the replies around it drafted 2.3 to 3.0 tokens a pass, at 55 to 64 tok/s.
    pub fn takes_drafts(&self) -> bool {
        self.open().is_some()
    }

    /// Where the reply takes drafts ([`Constraint::takes_drafts`]), whether an end token may come; None elsewhere.
    fn open(&self) -> Option<bool> {
        if !self.has_alternatives() {
            return Some(true);
        }
        if let Some(mt) = &self.muse_think {
            return match mt {
                MuseThink::Body { .. } => Some(false),
                MuseThink::Opening { .. } | MuseThink::AfterEom { .. } => None,
            };
        }
        if self.thinking.is_some() {
            // (a `</think>` written as text can end the reasoning in the middle of a token: each is chosen against the alternatives)
            return self.tokens.think_close.map(|_| false);
        }
        self.alternatives.iter().any(|alternative| matches!(alternative, Alternative::Free)).then_some(true)
    }

    /// In a row of a reply that takes drafts and is held to alternatives: what it refuses at negative infinity, the ids no token
    /// has, and the end tokens unless it may end (`ends`).
    fn mask_open(&self, row: &mut [f32], ends: bool) {
        let refused = self.tokens.void().iter().chain(if ends { &[][..] } else { &self.end[..] });
        for &token in refused {
            if let Some(logit) = row.get_mut(token as usize) {
                *logit = f32::NEG_INFINITY;
            }
        }
        for logit in row.iter_mut().skip(self.tokens.len()) {
            *logit = f32::NEG_INFINITY;
        }
    }

    /// The reply's suppression, if it has one.
    pub fn suppression(&self) -> Option<&Suppression> {
        self.suppression.as_ref()
    }

    /// Whether `token` may come next.
    pub fn allows(&self, token: u32) -> bool {
        !self.banned(token)
            && self.suppression.as_ref().is_none_or(|suppression| suppression.allows(token))
            && (!self.has_alternatives() || self.after(token).is_some())
    }

    /// `token` refused for the reply's next `tokens` tokens.
    pub fn ban(&mut self, token: u32, tokens: u32) {
        self.bans.push((token, tokens));
    }

    /// A reply held to nothing but `token` refused for its next `tokens` tokens.
    pub fn banning(vocabulary: Arc<TokenBytes>, token: u32, tokens: u32) -> Constraint {
        Constraint { tokens: vocabulary, end: Vec::new(), thinking: None, muse_think: None, alternatives: Vec::new(),
                     suppression: None, bans: vec![(token, tokens)], close_after: None }
    }

    fn banned(&self, token: u32) -> bool {
        self.bans.iter().any(|&(banned, left)| banned == token && left > 0)
            || matches!(self.close_after, Some((close, false)) if close == token)
    }

    /// Take `token` (one [`Constraint::allows`] accepted).
    pub fn advance(&mut self, token: u32) {
        for (_, left) in &mut self.bans {
            *left = left.saturating_sub(1);
        }
        self.bans.retain(|&(_, left)| left > 0);
        if let Some(suppression) = &mut self.suppression {
            suppression.advance(token);
        }
        if let Some((close, true)) = self.close_after {
            if token == close {
                self.close_after = Some((close, false));
            }
        }
        if !self.has_alternatives() {
            return;
        }
        if let Some(next) = self.after(token) {
            *self = next;
        }
    }

    /// How many of `drafts`, in order from where the reply is, the reply may take while it takes drafts: the one with which it
    /// stops (a `</think>`) is the last, the row after it then chosen from against the alternatives ([`Constraint::settle`]).
    pub fn allowed_prefix(&self, drafts: &[u32]) -> usize {
        let mut held = self.clone();
        drafts.iter().take_while(|&&draft| {
            let allowed = held.takes_drafts() && held.allows(draft);
            held.advance(draft);
            allowed
        }).count()
    }

    /// How many of `drafts` drawn from a drafter's distribution a verification takes: as [`Constraint::allowed_prefix`], but one
    /// the reply refuses is left to the accept rule, masked to nothing in its row ([`Constraint::mask_rows`]), whose replacement
    /// of it keeps the tokens' distribution the target's. (Cut where the reply stops taking drafts, after the draft that stops
    /// it: a place the drafts before it decide.)
    pub fn open_prefix(&self, drafts: &[u32]) -> usize {
        let mut held = self.clone();
        drafts.iter().take_while(|&&draft| {
            let open = held.takes_drafts();
            held.advance(draft);
            open
        }).count()
    }

    /// A verification's rows (`vocabulary` wide) for the accept rule: each with what the reply refuses masked, row `i`'s as the
    /// reply stands after the first `i` of `drafts` (its suppression's refusals, and where it is held to alternatives and takes
    /// drafts, [`Constraint::mask_open`]'s). (A row is read only when the drafts before it were kept.) A draft masked has
    /// probability 0 under its row, so the rule rejects it; the token is drawn from the row without it. The row after a draft
    /// with which the reply stops taking drafts, the last ([`Constraint::allowed_prefix`]), is left to [`Constraint::settle`].
    pub fn mask_rows(&self, rows: &mut [f32], vocabulary: usize, drafts: &[u32]) {
        if self.suppression.is_none() && !self.has_alternatives() && self.bans.is_empty() && self.close_after.is_none() {
            return;
        }
        let mut held = self.clone();
        for (index, row) in rows.chunks_exact_mut(vocabulary).enumerate() {
            if let Some(suppression) = &held.suppression {
                suppression.mask(row);
            }
            for &(token, _) in &held.bans {
                if let Some(logit) = row.get_mut(token as usize) {
                    *logit = f32::NEG_INFINITY;
                }
            }
            if let Some((close, false)) = held.close_after {
                if let Some(logit) = row.get_mut(close as usize) {
                    *logit = f32::NEG_INFINITY;
                }
            }
            if let (true, Some(ends)) = (held.has_alternatives(), held.open()) {
                held.mask_open(row, ends);
            }
            if let Some(&draft) = drafts.get(index) {
                held.advance(draft);
            }
        }
    }

    /// After the accept rule over [`Constraint::mask_rows`]'s rows: take the drafts it `kept`, and `token`, the one it chose
    /// from `row` after them. (Single-precision weights can leave a masked token some 1e-38, which a rounding can land on:
    /// the token is then chosen anew, so that nothing refused ever comes out.)
    pub fn settle(&mut self, kept: &[u32], token: u32, row: &[f32], sampling: &Sampling, generated: &Generated, rng: &mut Rng) -> Result<u32, String> {
        for &draft in kept {
            self.advance(draft);
        }
        let token = if self.allows(token) {
            token
        } else {
            sampling::choose_where(row, sampling, generated, rng, &mut |token| self.allows(token))
                .ok_or("Straydog's constraint left no token to choose")?
        };
        self.advance(token);
        Ok(token)
    }

    /// Certifies and runs the accept rule from raw GPU top rows (`Scores::Top`) while the constraint
    /// takes drafts (`Suppression` or open `Alternative::Free` / thinking spans), avoiding a full-vocabulary
    /// logits download and CPU mask/top-k scan. Returns `None` without mutating `self`, `generated`, or `rng`
    /// if any row leaves `takes_drafts` or fails completeness proof, so the caller falls back to full logits.
    #[allow(clippy::too_many_arguments)]
    pub fn try_accept_top(
        &mut self,
        drafts: &[u32],
        proposed: &[Vec<(f32, u32)>],
        top: &[Vec<(f32, u32)>],
        vocabulary: usize,
        sampling: &Sampling,
        generated: &mut Generated,
        rng: &mut Rng,
    ) -> Option<(usize, u32)> {
        if top.len() != drafts.len().checked_add(1)? {
            return None;
        }
        let mut states = Vec::with_capacity(top.len());
        let mut cur = self.clone();
        for index in 0..top.len() {
            if !cur.takes_drafts() {
                return None;
            }
            states.push(cur.clone());
            if let Some(&draft) = drafts.get(index) {
                cur.advance(draft);
            }
        }
        let (accepted, token) = sampling::try_accept_top_filtered(
            drafts,
            proposed,
            top,
            vocabulary,
            sampling,
            generated,
            rng,
            &mut |row, tok| states[row].allows(tok),
        )?;
        for &draft in &drafts[..accepted] {
            self.advance(draft);
        }
        self.advance(token);
        Some((accepted, token))
    }

    /// The accept rule over a verification's rows of whole logits (`rows`, masked here): [`sampling::accept_top_drawn`] of drafts
    /// drawn from `proposed`, each row's top read here rather than by the head, else [`sampling::accept`]. Accepted draft count and
    /// the next token, all taken.
    #[allow(clippy::too_many_arguments)]
    pub fn accept_rows(&mut self, drafts: &[u32], proposed: &[Vec<(f32, u32)>], rows: &mut [f32], vocabulary: usize, sampling: &Sampling,
                       generated: &mut Generated, rng: &mut Rng) -> Result<(usize, u32), String> {
        self.mask_rows(rows, vocabulary, drafts);
        let (accepted, token) = match sampling.top_candidates().filter(|_| !drafts.is_empty() && proposed.len() == drafts.len()) {
            Some(keep) => {
                let top: Vec<Vec<(f32, u32)>> = rows.chunks_exact(vocabulary).map(|row| sampling::top_of(row, keep)).collect();
                sampling::accept_top_drawn(drafts, proposed, &top, sampling, generated, rng)
            }
            None => sampling::accept(drafts, rows, vocabulary, sampling, generated, rng),
        };
        let row = &rows[accepted * vocabulary..(accepted + 1) * vocabulary];
        let token = self.settle(&drafts[..accepted], token, row, sampling, generated, rng)?;
        Ok((accepted, token))
    }

    fn after(&self, token: u32) -> Option<Constraint> {
        let end = self.end.contains(&token);
        let (bytes, special) = self.tokens.get(token)?;
        if let Some(mt) = &self.muse_think {
            match mt {
                MuseThink::Body { eom } => {
                    if end {
                        return None;
                    }
                    if token == *eom {
                        return Some(Constraint { muse_think: Some(MuseThink::AfterEom { index: 0 }), ..self.clone() });
                    }
                    return Some(self.clone());
                }
                MuseThink::AfterEom { index } => {
                    if end || bytes.is_empty() {
                        return None;
                    }
                    let mut i = *index;
                    let mut pos = 0usize;
                    while pos < bytes.len() && i < MUSE_AFTER_EOM.len() {
                        if bytes[pos] != MUSE_AFTER_EOM[i] {
                            return None;
                        }
                        i += 1;
                        pos += 1;
                    }
                    if i < MUSE_AFTER_EOM.len() {
                        return Some(Constraint { muse_think: Some(MuseThink::AfterEom { index: i }), ..self.clone() });
                    }
                    let rest = &bytes[pos..];
                    if rest.is_empty() {
                        return Some(Constraint { muse_think: None, ..self.clone() });
                    }
                    let alternatives: Vec<Alternative> = self.alternatives.iter().cloned()
                        .filter_map(|mut alternative| alternative.take(rest, special && !rest.is_empty()).then_some(alternative))
                        .collect();
                    return (!alternatives.is_empty()).then(|| Constraint { muse_think: None, alternatives, ..self.clone() });
                }
                MuseThink::Opening { index, eom, saved } => {
                    if end {
                        return self.alternatives.iter().any(Alternative::can_end)
                            .then(|| Constraint { muse_think: None, ..self.clone() });
                    }
                    let mut next_opening = None;
                    if !bytes.is_empty() {
                        let mut i = *index;
                        let mut pos = 0usize;
                        let mut ok = true;
                        while pos < bytes.len() && i < MUSE_THINK_OPEN.len() {
                            if bytes[pos] != MUSE_THINK_OPEN[i] {
                                ok = false;
                                break;
                            }
                            i += 1;
                            pos += 1;
                        }
                        if ok {
                            if i == MUSE_THINK_OPEN.len() {
                                return Some(Constraint {
                                    muse_think: Some(MuseThink::Body { eom: *eom }),
                                    alternatives: saved.clone(),
                                    ..self.clone()
                                });
                            }
                            next_opening = Some(MuseThink::Opening { index: i, eom: *eom, saved: saved.clone() });
                        }
                    }
                    let next_alts: Vec<Alternative> = self.alternatives.iter().cloned()
                        .filter_map(|mut alternative| alternative.take(bytes, special && !bytes.is_empty()).then_some(alternative))
                        .collect();
                    if next_opening.is_none() && next_alts.is_empty() {
                        return None;
                    }
                    return Some(Constraint { muse_think: next_opening, alternatives: next_alts, ..self.clone() });
                }
            }
        }
        let mut answer = bytes;
        if let Some(tail) = &self.thinking {
            if end {
                return None;
            }
            if let Some(close) = self.tokens.think_close {
                if token != close {
                    return Some(self.clone());
                }
                answer = &[];
            } else {
                let mut joined = tail.clone();
                joined.extend_from_slice(bytes);
                let Some(at) = find(&joined, THINK_CLOSE) else {
                    let keep = joined.len().saturating_sub(THINK_CLOSE.len() - 1);
                    return Some(Constraint { thinking: Some(joined[keep..].to_vec()), ..self.clone() });
                };
                answer = &bytes[at + THINK_CLOSE.len() - tail.len()..];
            }
        }
        if end {
            return self.alternatives.iter().any(Alternative::can_end).then(|| self.clone());
        }
        let alternatives: Vec<Alternative> = self.alternatives.iter().cloned()
            .filter_map(|mut alternative| alternative.take(answer, special && !answer.is_empty()).then_some(alternative))
            .collect();
        (!alternatives.is_empty()).then(|| Constraint { thinking: None, alternatives, ..self.clone() })
    }
}

impl Constraint {
    /// The constraint a worker request's `constraint` asks for (straydog-api's request.rs):
    /// `{"alternatives": [{"json": true | <schema>}, {"prefix": <text>, "whitespace": <count>}]}`;
    /// None for null.
    pub fn from_request(spec: &Value, tokens: Arc<TokenBytes>, end: &[u32], thinking: bool) -> Result<Option<Constraint>, String> {
        let list = match spec {
            Value::Null => return Ok(None),
            spec => match spec.get("alternatives") {
                Some(Value::Array(list)) if !list.is_empty() => list,
                _ => return Err("a Straydog constraint needs alternatives".into()),
            },
        };
        let mut alternatives = Vec::new();
        for alternative in list {
            if let Some(json) = alternative.get("json") {
                let schema = if matches!(json, Value::Bool(true)) { Schema::any_object() } else { Schema::compile(json)? };
                if let Some(Value::Str(prefix)) = alternative.get("prefix") {
                    let whitespace = match alternative.get("whitespace") {
                        None => 0,
                        Some(Value::Int(count)) => usize::try_from(*count).map_err(|_| "a Straydog constraint's whitespace must be a count")?,
                        Some(_) => return Err("a Straydog constraint's whitespace must be a count".into()),
                    };
                    alternatives.push(Alternative::prefix_then(prefix, whitespace, Alternative::json(schema)));
                } else {
                    alternatives.push(Alternative::json(schema));
                }
            } else if let Some(Value::Str(prefix)) = alternative.get("prefix") {
                let whitespace = match alternative.get("whitespace") {
                    None => 0,
                    Some(Value::Int(count)) => usize::try_from(*count).map_err(|_| "a Straydog constraint's whitespace must be a count")?,
                    Some(_) => return Err("a Straydog constraint's whitespace must be a count".into()),
                };
                let text = |key: &str| match alternative.get(key) {
                    None | Some(Value::Null) => Ok(None),
                    Some(Value::Str(text)) => Ok(Some(text.as_str())),
                    Some(_) => Err(format!("a Straydog constraint's {key} must be a string")),
                };
                alternatives.push(match (text("until")?, text("close")?) {
                    (Some(marker), Some(close)) => Alternative::single_call(prefix, whitespace, marker, close),
                    (None, None) => Alternative::prefix(prefix, whitespace),
                    _ => return Err("a Straydog constraint's until and close come together".into()),
                });
            } else {
                return Err("a Straydog constraint alternative is json or prefix".into());
            }
        }
        Ok(Some(Constraint::new(tokens, end, thinking, alternatives)))
    }

    /// `constraint` (if any), refusing the template's `</think>` token where the reply does not reason: from the start
    /// (`thinking` false), or once it has closed the reasoning. There the token is no reply's text (the worker drops it from
    /// the deltas), and a model that writes it there writes its answer again: DeepSeek-V4.1-Flash-1214 with --expert-keep put
    /// the token in place of the end of sentence at an answer's end (teacher forced on two Dogmind replies, P 0.15 and 0.52
    /// against 0.001 and 0.007 with every expert; 2026-12-18), and the reply went on with its answer from its first token, over
    /// and over, to 21,676 characters. None when the vocabulary has no such token.
    pub fn closing_once(constraint: Option<Constraint>, tokens: Arc<TokenBytes>, thinking: bool) -> Option<Constraint> {
        let Some(close) = tokens.think_close else { return constraint };
        let mut held = constraint.unwrap_or_else(|| Constraint { tokens, end: Vec::new(), thinking: None, muse_think: None,
                                                                  alternatives: Vec::new(), suppression: None, bans: Vec::new(),
                                                                  close_after: None });
        held.close_after = Some((close, thinking));
        Some(held)
    }

    /// `constraint` (if any) and what a worker request's `suppress` asks for: [`NOT_CP932_HAN`]; null asks nothing.
    pub fn suppressing(constraint: Option<Constraint>, spec: &Value, tokens: Arc<TokenBytes>) -> Result<Option<Constraint>, String> {
        match spec {
            Value::Null => Ok(constraint),
            Value::Str(kind) if kind == NOT_CP932_HAN => {
                tokens.suppressed();
                let suppression = Some(Suppression::new(Arc::clone(&tokens)));
                Ok(Some(match constraint {
                    Some(constraint) => Constraint { suppression, ..constraint },
                    None => Constraint { tokens, end: Vec::new(), thinking: None, muse_think: None, alternatives: Vec::new(),
                                         suppression, bans: Vec::new(), close_after: None },
                }))
            }
            _ => Err(format!("a Straydog suppress must be {NOT_CP932_HAN}")),
        }
    }
}

/// The next token: sampled, or chosen against `constraint` and taken by it.
pub fn pick(logits: &[f32], sampling: &Sampling, generated: &Generated, rng: &mut Rng, constraint: &mut Option<&mut Constraint>)
            -> Result<u32, String> {
    let Some(constraint) = constraint else { return Ok(sampling::choose(logits, sampling, generated, rng)) };
    let token = sampling::choose_where(logits, sampling, generated, rng, &mut |token| constraint.allows(token))
        .ok_or("Straydog's constraint left no token to choose")?;
    constraint.advance(token);
    Ok(token)
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(text: &str) -> Schema {
        Schema::compile(&pyjson::parse(text).unwrap()).unwrap()
    }

    fn accepts(schema: &Schema, text: &str) -> bool {
        let mut json = JsonMatcher::new(Arc::new(schema.clone()));
        json.feed_all(text.as_bytes()) && json.complete()
    }

    /// Fed as far as it goes: a prefix some valid document continues.
    fn prefix(schema: &Schema, text: &str) -> bool {
        JsonMatcher::new(Arc::new(schema.clone())).feed_all(text.as_bytes())
    }

    #[test]
    fn any_object_takes_any_json_object_and_nothing_else() {
        let any = Schema::any_object();
        for good in [r#"{}"#, r#"{"a": 1, "b": [true, null, -1.5e3, "x\"yé"], "c": {"d": {}}}"#, " \n{ \"k\" : \"v\" } \n"] {
            assert!(accepts(&any, good), "{good}");
        }
        for bad in [r#"[]"#, r#""s""#, r#"{"a" 1}"#, r#"{"a": 01}"#, r#"{"a": tru}"#, r#"{"a": "x"#, "{\"a\": \"\n\"}", r#"{} {}"#] {
            assert!(!accepts(&any, bad), "{bad}");
        }
        assert!(prefix(&any, r#"{"a": [1, 2"#));
        assert!(!prefix(&any, "x"));
    }

    #[test]
    fn a_schema_holds_types_required_closed_keys_and_enums() {
        let s = schema(r#"{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
            "role": {"enum": ["admin", "user"]}, "tags": {"type": "array", "items": {"type": "string"}},
            "boss": {"type": ["string", "null"]}}, "required": ["name", "age"], "additionalProperties": false}"#);
        assert!(accepts(&s, r#"{"name": "Ann", "age": 41, "role": "user", "tags": ["a", "b"], "boss": null}"#));
        assert!(accepts(&s, r#"{"age": 3, "name": "B"}"#));
        assert!(!accepts(&s, r#"{"name": "Ann"}"#), "age is required");
        assert!(!accepts(&s, r#"{"name": "Ann", "age": 4.5}"#), "an integer");
        assert!(!accepts(&s, r#"{"name": "Ann", "age": 4, "role": "root"}"#), "an enum");
        assert!(!prefix(&s, r#"{"nick"#), "no such key");
        assert!(!accepts(&s, r#"{"name": "A", "name": "B", "age": 1}"#), "a repeated key");
        assert!(!accepts(&s, r#"{"name": 1, "age": 1}"#));
        assert!(!prefix(&s, r#"{"name": "A", "age": 1, "role": "user", "tags": [], "boss": "x","#), "every key given");
    }

    #[test]
    fn refs_recurse_and_scalars_complete_at_the_top() {
        let tree = schema(r##"{"$defs": {"node": {"type": "object", "properties": {"v": {"type": "number"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v"]}}, "$ref": "#/$defs/node"}"##);
        assert!(accepts(&tree, r#"{"v": 1, "kids": [{"v": 2, "kids": []}, {"v": 3}]}"#));
        assert!(!accepts(&tree, r#"{"v": 1, "kids": [{"kids": []}]}"#));
        let number = schema(r#"{"type": "number"}"#);
        assert!(accepts(&number, "-12.5"));
        assert!(!accepts(&number, "-"));
        let literal = schema(r#"{"const": 12}"#);
        assert!(accepts(&literal, "12") && !accepts(&literal, "1") && !prefix(&literal, "13"));
    }

    #[test]
    fn whitespace_runs_are_bounded() {
        let any = Schema::any_object();
        assert!(!prefix(&any, &format!("{{{}", " ".repeat(WHITESPACE_RUN + 1))));
        assert!(prefix(&any, &format!("{{{}\"a\"", " ".repeat(WHITESPACE_RUN))));
        assert!(prefix(&any, &format!("{}{{", " ".repeat(WHITESPACE_AROUND))));
        assert!(!prefix(&any, &" ".repeat(WHITESPACE_AROUND + 1)), "padding before the value");
        assert!(!prefix(&any, &format!("{{}}{}", " ".repeat(WHITESPACE_AROUND + 1))), "padding after it");
    }

    fn tokens(pieces: &[&str]) -> Arc<TokenBytes> {
        let special = pieces.iter().map(|piece| piece.starts_with("<|")).collect();
        Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), special))
    }

    #[test]
    fn the_constraint_waits_for_the_reasoning_and_ends_only_when_complete() {
        // 0 end, 1 "</think>", 2 "{", 3 "}", 4 "hmm", 5 "\n\n", 6 "<|x|>", 7 "think>{"
        let vocabulary = tokens(&["<|end|>", "</think>", "{", "}", "hmm", "\n\n", "<|x|>", "think>{"]);
        let mut constraint = Constraint::new(vocabulary, &[0], true, vec![Alternative::json(Schema::any_object())]);
        assert!(constraint.allows(4) && constraint.allows(3) && !constraint.allows(0), "reasoning: anything but the end");
        constraint.advance(1);
        assert!(!constraint.allows(4) && !constraint.allows(0) && !constraint.allows(6));
        assert!(constraint.allows(5) && constraint.allows(2));
        constraint.advance(2);
        assert!(!constraint.allows(0));
        constraint.advance(3);
        assert!(constraint.allows(0) && !constraint.allows(2));
    }

    #[test]
    fn a_think_close_token_ends_the_reasoning_and_its_text_does_not() {
        // 0 end, 1 "</think>" (the vocabulary's one token), 2 "</", 3 "think>", 4 "{", 5 "}"
        let pieces = ["<|end|>", "</think>", "</", "think>", "{", "}"];
        let vocabulary = TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; pieces.len()]);
        let mut constraint = Constraint::new(Arc::new(vocabulary.with_think_close(Some(1))), &[0], true,
                                             vec![Alternative::json(Schema::any_object())]);
        // the reasoning writes the tag's text: still reasoning, anything goes
        for token in [2, 3, 5] {
            assert!(constraint.allows(token));
            constraint.advance(token);
        }
        assert!(!constraint.allows(0));
        constraint.advance(1);
        // the answer is held to JSON
        assert!(!constraint.allows(5) && constraint.allows(4));
    }

    /// Where a reply no longer reasons, the template's `</think>` token is refused ([`Constraint::closing_once`]): once a reasoning
    /// has closed (its verification rows too, from the row after the draft that closes it), and from the start in a reply that
    /// does not reason; the request's own constraint holds beside it, and a vocabulary with no such token holds nothing.
    #[test]
    fn a_think_close_after_the_reasoning_is_refused() {
        // 0 end, 1 "</think>", 2 "a", 3 "b"
        let pieces = ["<|end|>", "</think>", "a", "b"];
        let bytes = || pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect::<Vec<_>>();
        let tokens = Arc::new(TokenBytes::new(bytes(), vec![false; pieces.len()]).with_think_close(Some(1)));
        let masked = |held: &Constraint, drafts: &[u32]| {
            let mut rows = vec![0.0f32; pieces.len() * (drafts.len() + 1)];
            held.mask_rows(&mut rows, pieces.len(), drafts);
            rows.chunks_exact(pieces.len()).map(|row| (0..pieces.len()).filter(|&token| row[token] == f32::NEG_INFINITY).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let mut held = Constraint::closing_once(None, Arc::clone(&tokens), true).unwrap();
        assert!(held.takes_drafts());
        assert!((0..4).all(|token| held.allows(token)), "a reasoning may close, end or go on");
        assert_eq!(held.allowed_prefix(&[2, 1, 3, 1, 2]), 3, "the second close is the first draft refused");
        assert_eq!(masked(&held, &[2, 1, 3]), vec![vec![], vec![], vec![1], vec![1]]);
        held.advance(2);
        held.advance(1);
        assert!(!held.allows(1) && held.allows(0) && held.allows(2) && held.allows(3));
        let chat = Constraint::closing_once(None, Arc::clone(&tokens), false).unwrap();
        assert!(!chat.allows(1) && chat.allows(0) && chat.allows(2));
        assert_eq!(masked(&chat, &[2]), vec![vec![1], vec![1]]);
        // (beside a request's own constraint: its forced call's opening still holds)
        let call = Constraint::new(Arc::clone(&tokens), &[0], true, vec![Alternative::prefix("ab", 0)]);
        let mut held = Constraint::closing_once(Some(call), Arc::clone(&tokens), true).unwrap();
        held.advance(1);
        assert!(!held.allows(1) && !held.allows(3) && held.allows(2));
        // (no `</think>` token: nothing to hold)
        assert!(Constraint::closing_once(None, Arc::new(TokenBytes::new(bytes(), vec![false; pieces.len()])), true).is_none());
    }

    /// A reply takes drafts while it reasons to the `</think>` token and once a forced call's opening is written, not in the
    /// opening: the draft that closes the reasoning is the last a verification takes, and the rows refuse what the reply would
    /// (the end while it reasons, an id no token has), as `allows` does.
    #[test]
    fn drafts_are_taken_in_a_reasoning_and_past_a_call_opening() {
        // 0 end, 1 "</think>", 2 "ab" (a call's opening), 3 "a", 4 "b", 5 "x", 6 no token
        let pieces = ["<|end|>", "</think>", "ab", "a", "b", "x", ""];
        let vocabulary = TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; pieces.len()]);
        let tokens = Arc::new(vocabulary.with_think_close(Some(1)));
        let call = Constraint::new(Arc::clone(&tokens), &[0], true, vec![Alternative::prefix("ab", 0), Alternative::prefix("ay", 0)]);
        let masked = |held: &Constraint, drafts: &[u32]| {
            let mut rows = vec![0.0f32; 8 * (drafts.len() + 1)];
            held.mask_rows(&mut rows, 8, drafts);
            rows.chunks_exact(8).map(|row| (0..8).filter(|&token| row[token] == f32::NEG_INFINITY).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        assert!(call.takes_drafts());
        // (reasoning: the end and the void refused, the ids past the table too; the close is the last draft taken)
        assert_eq!(call.allowed_prefix(&[5, 3, 1, 2, 5]), 3);
        assert_eq!(call.open_prefix(&[5, 0, 1, 2, 5]), 3, "a refused drawn draft is left to its row");
        assert_eq!(masked(&call, &[5, 1]), vec![vec![0, 6, 7], vec![0, 6, 7], vec![]], "the row after the close is settled");
        for token in 0..8 {
            assert_eq!(!masked(&call, &[])[0].contains(&(token as usize)), call.allows(token), "{token}");
        }
        // (the opening: one by one)
        let mut held = call.clone();
        held.advance(1);
        assert!(!held.takes_drafts());
        assert_eq!(held.allowed_prefix(&[3, 4]), 0);
        held.advance(3);
        assert!(!held.takes_drafts(), "\"a\" opens both calls");
        held.advance(4);
        // (past it: anything there is, and the end)
        assert!(held.takes_drafts());
        assert_eq!(held.allowed_prefix(&[5, 0, 3]), 3);
        assert_eq!(masked(&held, &[5]), vec![vec![6, 7], vec![6, 7]]);
        for token in 0..7 {
            assert_eq!(held.allows(token), token != 6, "{token}");
        }
        // (JSON, and a reasoning whose close is only text: one by one)
        assert!(!Constraint::new(Arc::clone(&tokens), &[0], false, vec![Alternative::json(Schema::any_object())]).takes_drafts());
        let text_close = Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.as_bytes().to_vec()).collect(), vec![false; pieces.len()]));
        assert!(!Constraint::new(text_close, &[0], true, vec![Alternative::prefix("ab", 0)]).takes_drafts());
    }

    #[test]
    fn think_close_split_across_tokens_starts_the_answer_mid_token() {
        let vocabulary = tokens(&["<|end|>", "</", "think>{", "think>x", "}"]);
        let mut constraint = Constraint::new(vocabulary, &[0], true, vec![Alternative::json(Schema::any_object())]);
        constraint.advance(1);
        assert!(constraint.allows(2) && !constraint.allows(3));
        constraint.advance(2);
        assert!(constraint.allows(4));
    }

    #[test]
    fn a_tool_prefix_is_forced_then_free_and_races_the_json() {
        let vocabulary = tokens(&["<|end|>", "\n\n", "<tool>", "{", "get", "\"a\"", "}"]);
        let tool = || Alternative::prefix("<tool>get", 2);
        let mut forced = Constraint::new(Arc::clone(&vocabulary), &[0], false, vec![tool()]);
        assert!(!forced.allows(3) && !forced.allows(0) && forced.allows(1));
        forced.advance(1);
        forced.advance(2);
        assert!(!forced.allows(0) && forced.allows(4));
        forced.advance(4);
        assert!(forced.allows(0) && forced.allows(3), "free after the prefix");
        let mut either = Constraint::new(vocabulary, &[0], false, vec![Alternative::json(Schema::any_object()), tool()]);
        assert!(either.allows(2) && either.allows(3));
        either.advance(3);
        assert!(!either.allows(2) && either.allows(5));
    }

    /// A call held to one of the request's tools: each tool's name is its own prefix, and the call goes on only as one of them.
    #[test]
    fn a_call_of_one_of_the_given_tools_is_held_to_their_names() {
        let vocabulary = tokens(&["<|end|>", "<call name=\"", "read", "write", "_file\">", "_page\">", "x"]);
        let call = |name: &str| Alternative::prefix(&format!("<call name=\"{name}\">"), 0);
        let mut any = Constraint::new(vocabulary, &[0], false, vec![call("read_file"), call("check_page")]);
        assert!(any.allows(1) && !any.allows(6) && !any.allows(0));
        any.advance(1);
        // (write_file was not given: its name does not begin)
        assert!(any.allows(2) && !any.allows(3));
        any.advance(2);
        assert!(any.allows(4) && !any.allows(5), "read_page is no tool");
        any.advance(4);
        assert!(any.allows(6) && any.allows(0), "free after the name");
    }

    /// A vocabulary of raw byte strings; the first is a control token that ends a reply.
    fn raw_tokens(pieces: &[&[u8]]) -> Arc<TokenBytes> {
        let special = (0..pieces.len()).map(|index| index == 0).collect();
        Arc::new(TokenBytes::new(pieces.iter().map(|piece| piece.to_vec()).collect(), special))
    }

    fn suppressing(tokens: &Arc<TokenBytes>) -> Constraint {
        Constraint::suppressing(None, &Value::Str(NOT_CP932_HAN.into()), Arc::clone(tokens)).unwrap().unwrap()
    }

    #[test]
    fn the_letters_are_those_without_a_cp932_form_but_for_the_japanese_ones() {
        for letter in ['员', '约', '叠', '们', '这', '你', '㐀', '鿿'] {
            assert!(suppressed_letter(letter as u32), "{letter}");
        }
        for letter in ['会', '員', '約', '畳', '疊', '国', '語', '亜', '熙', '塡', '剝', '頰', '噓', '俱', '繫', '鷗', '醬', '為', '們', '一', '龠'] {
            assert!(!suppressed_letter(letter as u32), "{letter}");
        }
        // Not Han letters of the range: kana, a hexagram, past the range; and the letters CP932 has that Japanese writes.
        for letter in ['あ', 'ア', '䷀', '\u{2000B}', '！', '々', 'β', 'α', 'к', 'Ж', 'é', 'Ω'] {
            assert!(!suppressed_letter(letter as u32), "{letter}");
        }
        // Scripts CP932 has none of: Hangul (a syllable, a jamo, a compatibility jamo), Thai, Lao, Devanagari, Bengali, Tamil.
        for letter in ['한', '비', '교', 'ᄀ', 'ㄱ', 'ก', 'ກ', 'क', 'ल', 'ক', 'த'] {
            assert!(suppressed_letter(letter as u32), "{letter}");
        }
        let cp932 = (0x3400..=0x9FFFu32).filter(|code| CP932_HAN[(code - CP932_HAN_FIRST) as usize / 8] & (1 << ((code - CP932_HAN_FIRST) % 8)) != 0).count();
        assert_eq!(cp932, 6682);
    }

    #[test]
    fn a_token_holding_a_suppressed_letter_is_refused_and_others_are_not() {
        let pieces: Vec<&[u8]> = vec![b"<|end|>", "员".as_bytes(), "会员".as_bytes(), "x约y".as_bytes(), "員".as_bytes(), "会員".as_bytes(),
                                      "塡".as_bytes(), "あ".as_bytes(), b"hello", "<|员|>".as_bytes(), "비교".as_bytes(), " 한".as_bytes(),
                                      "β-グルカン".as_bytes(), "Ж".as_bytes(), "ภาษา".as_bytes()];
        let vocabulary = raw_tokens(&pieces);
        let held = suppressing(&vocabulary);
        let allowed: Vec<bool> = (0..pieces.len() as u32).map(|token| held.allows(token)).collect();
        // (the 10th looks like a control token, and is an ordinary one)
        assert_eq!(allowed, [true, false, false, false, true, true, true, true, true, false, false, false, true, true, false]);
        // A control token spells nothing a reply writes.
        let marked = Arc::new(TokenBytes::new(vec!["员".as_bytes().to_vec()], vec![true]));
        assert!(suppressing(&marked).allows(0));
    }

    #[test]
    fn a_banned_token_is_refused_for_its_tokens_then_taken_again() {
        let vocabulary = raw_tokens(&[b"<|end|>", b"here", "所".as_bytes()]);
        let mut held = Constraint::banning(Arc::clone(&vocabulary), 1, 2);
        assert!(!held.allows(1) && held.allows(2) && held.takes_drafts());
        // Rows of two drafts and the token after them: refused in the first two, taken in the third.
        let mut rows = vec![0.0, 5.0, 1.0, 0.0, 5.0, 1.0, 0.0, 5.0, 1.0];
        held.mask_rows(&mut rows, 3, &[2, 2]);
        assert_eq!((rows[1], rows[4], rows[7]), (f32::NEG_INFINITY, f32::NEG_INFINITY, 5.0));
        held.advance(2);
        assert!(!held.allows(1));
        held.advance(2);
        assert!(held.allows(1));
        // With a suppression: both hold.
        let both = raw_tokens(&[b"<|end|>", b"here", "员".as_bytes(), "所".as_bytes()]);
        let mut held = suppressing(&both);
        held.ban(1, 1);
        assert!(!held.allows(1) && !held.allows(2) && held.allows(3));
        held.advance(3);
        assert!(held.allows(1) && !held.allows(2));
    }

    #[test]
    fn a_letter_split_across_tokens_is_refused_where_it_would_finish() {
        // 员 is E5 91 98, 員 E5 93 A1, 约 E7 BA A6, 你 E4 BD A0.
        let pieces: Vec<&[u8]> = vec![b"<|end|>", b"\xE5\x91", b"\x98", b"\xE5\x93", b"\xA1", b"\xE5", b"\x91", b"a", b"x\xE5\x91", b"\x98a",
                                      b"\x91\x98", b"\x98\xE5\x91", b"\xF0\x9F\x98"];
        let vocabulary = raw_tokens(&pieces);
        let (lead_two, last, other_two, other_last, lead, second, plain, ends_open, opens_text, two, both, four) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        let held = suppressing(&vocabulary);
        // Nothing open: a stray byte writes no letter, only a replacement character.
        assert!(held.allows(last) && held.allows(two) && held.allows(opens_text) && held.allows(lead_two) && held.allows(ends_open));
        let after = |tokens: &[u32]| {
            let mut held = suppressing(&vocabulary);
            for &token in tokens {
                assert!(held.allows(token), "{token} after {tokens:?}");
                held.advance(token);
            }
            held
        };
        for open in [&[lead_two][..], &[lead, second], &[ends_open], &[plain, lead_two], &[both]] {
            let held = after(open);
            assert!(!held.allows(last), "{open:?}");
            assert!(!held.allows(opens_text), "{open:?}: it goes on after the byte");
            assert!(held.allows(plain) && held.allows(lead) && held.allows(0), "{open:?}");
        }
        // Two bytes to go: those two together finish it, one alone does not.
        let held = after(&[lead]);
        assert!(!held.allows(two) && held.allows(second));
        // Another letter's first bytes, that byte fine; the same byte after a broken character is stray.
        assert!(after(&[other_two]).allows(other_last));
        assert!(after(&[lead_two, plain]).allows(last));
        // A character that cannot be a letter leaves nothing open, whatever goes on.
        assert!(after(&[four]).allows(last));
        // A row's mask says the same, for the stray byte too.
        let mut row = vec![1.0; pieces.len()];
        after(&[lead_two]).suppression().unwrap().mask(&mut row);
        assert_eq!(row[last as usize], f32::NEG_INFINITY);
        assert_eq!(row[opens_text as usize], f32::NEG_INFINITY);
        let mut row = vec![1.0; pieces.len()];
        after(&[other_two]).suppression().unwrap().mask(&mut row);
        assert_eq!(row[other_last as usize], 1.0);
        let mut row = vec![1.0; pieces.len()];
        suppressing(&vocabulary).suppression().unwrap().mask(&mut row);
        assert_eq!(row, vec![1.0; pieces.len()], "nothing here holds a whole letter");
    }

    /// The token the model likes most, by far, cannot come out, greedy or sampled, split or whole.
    #[test]
    fn a_refused_token_with_the_greatest_logit_never_comes_out() {
        let pieces: Vec<&[u8]> = vec![b"<|end|>", "员".as_bytes(), "員".as_bytes(), "約".as_bytes(), b"\xE5\x91", b"\x98", b"a"];
        let vocabulary = raw_tokens(&pieces);
        let samplings = [Sampling::GREEDY, Sampling { temperature: 1.0, ..Sampling::GREEDY }, Sampling::recommended(true), Sampling::recommended(false),
                         Sampling { top_k: 1, ..Sampling::recommended(true) }, Sampling { temperature: 0.1, ..Sampling::GREEDY }];
        for sampling in &samplings {
            let generated = Generated::new(pieces.len());
            let mut rng = Rng::new(7);
            let logits = [-5.0, 40.0, 1.0, 0.5, -3.0, 9.0, -4.0];
            for _ in 0..200 {
                let mut held = Some(suppressing(&vocabulary));
                let token = pick(&logits, sampling, &generated, &mut rng, &mut held.as_mut()).unwrap();
                assert!(token != 1, "{sampling:?}");
            }
            // Open at the byte that finishes 员, which is now the greatest.
            let logits = [-5.0, 1.0, 1.0, 0.5, -3.0, 40.0, -4.0];
            for _ in 0..200 {
                let mut held = suppressing(&vocabulary);
                held.advance(4);
                let token = pick(&logits, sampling, &generated, &mut rng, &mut Some(&mut held)).unwrap();
                assert!(token != 5 && token != 1, "{sampling:?}");
            }
        }
    }

    /// With a grammar too, both hold.
    #[test]
    fn a_suppression_holds_on_top_of_a_constraint() {
        let pieces: Vec<&[u8]> = vec![b"<|end|>", b"<tool>", "员".as_bytes(), "員".as_bytes(), b"}"];
        let vocabulary = raw_tokens(&pieces);
        let tool = Constraint::new(Arc::clone(&vocabulary), &[0], false, vec![Alternative::prefix("<tool>", 0)]);
        let mut held = Constraint::suppressing(Some(tool), &Value::Str(NOT_CP932_HAN.into()), Arc::clone(&vocabulary)).unwrap().unwrap();
        assert!(!held.takes_drafts());
        assert!(!held.allows(3) && held.allows(1), "the grammar first");
        held.advance(1);
        assert!(!held.allows(2) && held.allows(3) && held.allows(4), "free after the prefix, but not of the letter");
        assert!(held.takes_drafts() && suppressing(&vocabulary).takes_drafts());
    }

    #[test]
    fn only_the_known_suppression_is_taken() {
        let vocabulary = raw_tokens(&[b"<|end|>"]);
        assert!(Constraint::suppressing(None, &Value::Null, Arc::clone(&vocabulary)).unwrap().is_none());
        for bad in [Value::Str("simplified".into()), Value::Str(String::new()), Value::Bool(true), Value::Array(Vec::new())] {
            assert!(Constraint::suppressing(None, &bad, Arc::clone(&vocabulary)).is_err());
        }
    }

    /// The accept rule's side: a draft masked is rejected, whatever the proposal, and the tokens that come out follow the target
    /// without the refused tokens, a drawn draft (kept by min(1, p / q)) as a point one.
    #[test]
    fn a_masked_draft_counts_as_rejected_and_the_tokens_follow_the_masked_target() {
        let pieces: Vec<&[u8]> = vec![b"<|end|>", "员".as_bytes(), "員".as_bytes(), "約".as_bytes(), "会".as_bytes(), b"a"];
        let vocabulary = raw_tokens(&pieces);
        let size = pieces.len();
        let row = [-30.0f32, 3.0, 2.0, 1.0, 0.5, 0.0];
        let expected = {
            let weights: Vec<f64> = (0..size).map(|token| if token <= 1 { 0.0 } else { f64::from(row[token]).exp() }).collect();
            let total: f64 = weights.iter().sum();
            weights.into_iter().map(|weight| weight / total).collect::<Vec<f64>>()
        };
        let plain = Sampling { temperature: 1.0, ..Sampling::GREEDY };
        let cut = Sampling { temperature: 1.0, top_k: 5, ..Sampling::GREEDY };
        // Greedy: not kept, though it is the row's greatest; the row's best allowed comes.
        let mut rows = [row, row].concat();
        let mut held = suppressing(&vocabulary);
        let (accepted, token) = held.accept_rows(&[1], &[], &mut rows, size, &Sampling::GREEDY, &mut Generated::new(size), &mut Rng::new(1)).unwrap();
        assert_eq!((accepted, token), (0, 2));
        // A kept draft moves the state on, and the next row is masked as of it.
        let split = raw_tokens(&[b"<|end|>", b"\xE5\x91", b"\x98", "員".as_bytes()]);
        let mut rows = vec![0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 5.0, 1.0];
        let mut held = suppressing(&split);
        let (accepted, token) = held.accept_rows(&[1], &[], &mut rows, 4, &Sampling::GREEDY, &mut Generated::new(4), &mut Rng::new(1)).unwrap();
        assert_eq!((accepted, token), (1, 3), "the byte that finishes the letter is refused in the second row");
        // Sampled: point proposals, over every token and over a cut; each draft the refused one.
        for sampling in [&plain, &cut] {
            let mut counts = vec![0u32; size];
            let mut rng = Rng::new(11);
            for _ in 0..40000 {
                let mut rows = [row, row].concat();
                let mut held = suppressing(&vocabulary);
                let (accepted, token) = held.accept_rows(&[1], &[], &mut rows, size, sampling, &mut Generated::new(size), &mut rng).unwrap();
                assert_eq!(accepted, 0);
                counts[token as usize] += 1;
            }
            for token in 0..size {
                let seen = f64::from(counts[token]) / 40000.0;
                assert!((seen - expected[token]).abs() < 0.015, "{sampling:?} token {token}: {seen} against {}", expected[token]);
            }
        }
        // A draft drawn from a drafter's own top, without what it refuses (as Model::draft does): the same distribution comes out, and
        // only an allowed token is ever drafted or kept.
        let proposal = [(0.5f32, 3u32), (0.2, 2), (0.0, 5), (-1.0, 4)];
        let sampling = Sampling { temperature: 1.0, top_k: 5, ..Sampling::GREEDY };
        let (mut counts, mut kept, mut rng) = (vec![0u32; size], 0u32, Rng::new(13));
        for _ in 0..40000 {
            let (draft, _) = sampling::draw_top(&proposal, &sampling, &mut rng);
            let mut rows = [row, row].concat();
            let mut held = suppressing(&vocabulary);
            let (accepted, token) = held.accept_rows(&[draft], &[proposal.to_vec()], &mut rows, size, &sampling, &mut Generated::new(size), &mut rng).unwrap();
            kept += accepted as u32;
            counts[if accepted == 1 { draft } else { token } as usize] += 1;
        }
        assert!(kept > 20000, "{kept}");
        for token in 0..size {
            let seen = f64::from(counts[token]) / 40000.0;
            assert!((seen - expected[token]).abs() < 0.015, "drawn: token {token}: {seen} against {}", expected[token]);
        }
    }

    /// A drafter that draws on its device (DSpark) knows no suppression: it may draw the refused token. The accept rule rejects
    /// that always, its replacement comes from norm(max(0, p - q)) over the rows' single-precision sums, and the tokens still follow the
    /// target without the refused one.
    #[test]
    fn a_draft_drawn_with_no_regard_to_the_suppression_is_rejected_on_a_wide_row() {
        let size = 5000;
        let mut pieces = vec![b"x".to_vec(); size];
        pieces[10] = "员".as_bytes().to_vec();
        let vocabulary = Arc::new(TokenBytes::new(pieces, vec![false; size]));
        let mut target = vec![-20.0f32; size];
        let mut drafter = vec![-20.0f32; size];
        for (token, logit, proposed) in [(10, 3.0, 2.5), (20, 2.0, 1.0), (30, 1.0, 1.5), (40, 0.0, -1.0)] {
            target[token] = logit;
            drafter[token] = proposed;
        }
        let expected = |token: usize| {
            let weight = |logit: f32| f64::from(logit).exp();
            let total = weight(2.0) + weight(1.0) + weight(0.0) + 4996.0 * weight(-20.0);
            weight(target[token]) / total
        };
        let plain = Sampling { temperature: 1.0, ..Sampling::GREEDY };
        let drafter_rows = [drafter];
        let draws = sampling::distribution(&drafter_rows[0], &plain, &Generated::new(0));
        let (mut counts, mut drafted, mut rng) = (vec![0u32; size], 0u32, Rng::new(17));
        const SAMPLES: u32 = 5000;
        for _ in 0..SAMPLES {
            let draft = draws.draw(&mut rng);
            let mut proposals = sampling::Rows::new(&drafter_rows, &plain);
            let mut rows = [target.as_slice(), target.as_slice()].concat();
            let mut held = Constraint::suppressing(None, &Value::Str(NOT_CP932_HAN.into()), Arc::clone(&vocabulary)).unwrap().unwrap();
            held.mask_rows(&mut rows, size, &[draft]);
            let mut generated = Generated::new(size);
            let (accepted, token) = sampling::accept_drawn(&[draft], &mut proposals, &rows, size, &plain, &mut generated, &mut rng);
            let token = held.settle(&[draft][..accepted], token, &rows[accepted * size..(accepted + 1) * size], &plain, &generated, &mut rng).unwrap();
            assert!(token != 10);
            if draft == 10 {
                drafted += 1;
                assert_eq!(accepted, 0, "a refused draft is never kept");
            }
            counts[if accepted == 1 { draft } else { token } as usize] += 1;
        }
        assert!(drafted > SAMPLES / 3, "{drafted}");
        for token in [20, 30, 40] {
            let seen = f64::from(counts[token]) / f64::from(SAMPLES);
            assert!((seen - expected(token)).abs() < 0.035, "token {token}: {seen} against {}", expected(token));
        }
    }

    #[test]
    fn a_single_call_closes_after_its_invoke_and_ends() {
        // 0 end, 1 "<call name=f>", 2 "x", 3 "</invoke>", 4 "\n</calls>", 5 "<call name=g>"
        let vocabulary = tokens(&["<|end|>", "<call name=f>", "x", "</invoke>", "\n</calls>", "<call name=g>"]);
        let one = Alternative::single_call("<call name=f>", 0, "</invoke>", "\n</calls>");
        let mut constraint = Constraint::new(vocabulary, &[0], false, vec![one]);
        assert!(constraint.allows(1) && !constraint.allows(5));
        constraint.advance(1);
        assert!(constraint.allows(2) && constraint.allows(5) && !constraint.allows(0), "free inside the call");
        constraint.advance(2);
        constraint.advance(3);
        assert!(!constraint.allows(5) && !constraint.allows(0) && constraint.allows(4), "the close, nothing else");
        constraint.advance(4);
        assert!(constraint.allows(0) && !constraint.allows(2));
    }

    #[test]
    fn try_accept_top_matches_full_accept_rows_and_falls_back_cleanly() {
        let size = 256;
        let mut pieces: Vec<Vec<u8>> = (0..size).map(|i| format!("t{i}").into_bytes()).collect();
        // Put suppressed non-CP932 Hanzi at tokens 10..20, and a 3-byte split suppressed Hanzi ("员" = E5 91 98) at 21 (first 2 bytes) + 22 (last byte).
        let suppressed_bytes = "员".as_bytes();
        for tok in 10..20 {
            pieces[tok] = suppressed_bytes.to_vec();
        }
        pieces[21] = suppressed_bytes[..2].to_vec();
        pieces[22] = suppressed_bytes[2..].to_vec();
        let vocabulary = Arc::new(TokenBytes::new(pieces, vec![false; size]));
        let make_row = |seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..size)
                .map(|i| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let base = ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0;
                    // Push several suppressed tokens into the very top so filtering is exercised.
                    if (10..18).contains(&i) || i == 22 { base + 5.0 } else { base }
                })
                .collect()
        };

        let row0 = make_row(101);
        let row1 = make_row(202);
        let row2 = make_row(303);
        let all_rows = [row0.as_slice(), row1.as_slice(), row2.as_slice()].concat();
        let top_rows: Vec<Vec<(f32, u32)>> = [&row0, &row1, &row2].iter().map(|r| sampling::top_of(r, 64)).collect();

        // 1. Greedy, top-k point drafts, top-k drawn proposals, and split UTF-8 opener draft (token 21 -> row 1 forbids 22):
        let cases: Vec<(Sampling, Vec<u32>, Vec<Vec<(f32, u32)>>, bool)> = vec![
            (Sampling::GREEDY, vec![21, 5], vec![], false),
            (Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Sampling::GREEDY }, vec![21, 5], vec![], false),
            (
                Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Sampling::GREEDY },
                vec![21, 5],
                vec![
                    sampling::top_of(&row0, 20).into_iter().filter(|&(_, t)| !(10..20).contains(&(t as usize))).collect(),
                    sampling::top_of(&row1, 20).into_iter().filter(|&(_, t)| !(10..20).contains(&(t as usize)) && t != 22).collect(),
                ],
                false,
            ),
            (Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, presence_penalty: 1.5, ..Sampling::GREEDY }, vec![21, 5], vec![], true),
        ];

        for (case_idx, (sampling, drafts, proposed, with_generated)) in cases.into_iter().enumerate() {
            for seed in 1u64..=12 {
                let mut gen_full = Generated::new(size);
                if with_generated {
                    for t in [1u32, 3, 5, 7, 25, 30] {
                        gen_full.insert(t);
                    }
                }
                let mut gen_top = gen_full.clone();
                let mut held_full = Constraint::suppressing(None, &Value::Str(NOT_CP932_HAN.into()), Arc::clone(&vocabulary)).unwrap().unwrap();
                let mut held_top = held_full.clone();
                let mut rng_full = Rng::new(seed);
                let mut rng_top = Rng::new(seed);

                let mut full_buf = all_rows.clone();
                let full_res = held_full.accept_rows(&drafts, &proposed, &mut full_buf, size, &sampling, &mut gen_full, &mut rng_full).unwrap();
                if let Some(top_res) = held_top.try_accept_top(&drafts, &proposed, &top_rows, size, &sampling, &mut gen_top, &mut rng_top) {
                    assert_eq!(top_res, full_res, "case {case_idx} seed {seed}");
                    assert_eq!(rng_top.random().to_bits(), rng_full.random().to_bits(), "rng drift case {case_idx} seed {seed}");
                    assert_eq!(held_top.allows(22), held_full.allows(22), "constraint state mismatch case {case_idx} seed {seed}");
                } else {
                    // On None (only possible here for presence_penalty proof failure), rng and constraint must be untouched.
                    assert!(with_generated, "unexpected None on non-penalty case {case_idx} seed {seed}");
                    assert_eq!(rng_top.random().to_bits(), Rng::new(seed).random().to_bits());
                    assert!(held_top.allows(22));
                }
            }
        }

        // 2. Fallback when > (64 - top_k) tokens in raw top-64 are suppressed: must return None with zero side effects.
        let mut many_suppressed = vec![b"ok".to_vec(); size];
        for tok in 0..50 {
            many_suppressed[tok] = suppressed_bytes.to_vec();
        }
        let voc2 = Arc::new(TokenBytes::new(many_suppressed, vec![false; size]));
        let mut held = Constraint::suppressing(None, &Value::Str(NOT_CP932_HAN.into()), Arc::clone(&voc2)).unwrap().unwrap();
        let row_sup: Vec<f32> = (0..size).map(|i| if i < 50 { 10.0 } else { (i as f32) * 0.01 }).collect();
        let top_sup = vec![sampling::top_of(&row_sup, 64)];
        let samp = Sampling { temperature: 1.0, top_k: 20, top_p: 0.95, ..Sampling::GREEDY };
        let mut gen = Generated::new(size);
        let mut rng = Rng::new(99);
        assert!(held.try_accept_top(&[], &[], &top_sup, size, &samp, &mut gen, &mut rng).is_none());
        assert_eq!(rng.random().to_bits(), Rng::new(99).random().to_bits(), "rng untouched on fallback");

        // 3. Fallback when a draft closes thinking (`</think>`) so row 1 is no longer `takes_drafts`: must return None with zero side effects.
        let mut think_pieces: Vec<Vec<u8>> = (0..size).map(|i| format!("w{i}").into_bytes()).collect();
        think_pieces[0] = b"<|end|>".to_vec();
        think_pieces[1] = b"</think>".to_vec();
        think_pieces[2] = b"{".to_vec();
        let mut think_special = vec![false; size];
        think_special[0] = true;
        think_special[1] = true;
        let voc3 = Arc::new(TokenBytes::new(think_pieces, think_special).with_think_close(Some(1)));
        let mut held3 = Constraint::new(voc3, &[0], true, vec![Alternative::prefix("{", 0)]);
        assert!(held3.takes_drafts());
        let two_tops = vec![sampling::top_of(&row0, 64), sampling::top_of(&row1, 64)];
        let mut rng3 = Rng::new(77);
        assert!(held3.try_accept_top(&[1], &[], &two_tops, size, &samp, &mut gen, &mut rng3).is_none());
        assert!(held3.takes_drafts(), "constraint state untouched on fallback");
        assert_eq!(rng3.random().to_bits(), Rng::new(77).random().to_bits(), "rng untouched on fallback");
    }

    #[test]
    fn muse_thinking_and_prefixed_json_or_forced_tool() {
        // Minimal Muse-Glimmer token vocabulary covering headers, control tokens, JSON, and ATEM calls.
        let pieces: Vec<Vec<u8>> = vec![
            b"<|eot|>".to_vec(),                                 // 0 (end)
            b"<|eom|>".to_vec(),                                 // 1 (eom)
            b"<|start|>".to_vec(),                               // 2 (special)
            b"<|message|>".to_vec(),                             // 3 (special)
            b"assistant".to_vec(),                               // 4
            b" to=".to_vec(),                                    // 5
            b"self".to_vec(),                                    // 6
            b"user".to_vec(),                                    // 7
            b"ping".to_vec(),                                    // 8
            b"thinking...".to_vec(),                             // 9
            b"{\"ok\":true}".to_vec(),                           // 10
            b"<atem:function_calls>\n<atem:invoke name=\"ping\">\n".to_vec(), // 11
            b"body".to_vec(),                                    // 12
            b"</atem:invoke>".to_vec(),                          // 13
            b"\n</atem:function_calls>".to_vec(),                // 14
        ];
        let mut special = vec![false; pieces.len()];
        special[0] = true;
        special[1] = true;
        special[2] = true;
        special[3] = true;
        let tokens = Arc::new(TokenBytes::new(pieces, special));

        // 1. response_format JSON with Muse thinking: think first -> <|eom|><|start|>assistant -> to=user<|message|>{"ok":true}<|eot|>
        let spec_json = crate::pyjson::parse(
            r#"{"alternatives":[{"prefix":" to=user<|message|>","json":true}]}"#
        ).unwrap();
        let mut c = Constraint::from_request(&spec_json, Arc::clone(&tokens), &[0], false)
            .unwrap().unwrap().with_muse_thinking(1);
        assert!(c.allows(5)); // " to="
        assert!(!c.allows(0)); // <|eot|> refused
        c.advance(5);
        assert!(c.allows(6)); // "self" (thinking branch)
        assert!(c.allows(7)); // "user" (direct JSON branch)
        c.advance(6);
        assert!(c.allows(3)); // <|message|>
        c.advance(3);
        assert!(c.takes_drafts(), "drafting must stay enabled during Muse reasoning");
        assert!(c.allows(9)); // "thinking..."
        assert!(!c.allows(0)); // <|eot|> refused while thinking
        c.advance(9);
        assert!(c.allows(1)); // <|eom|>
        c.advance(1);
        assert!(!c.takes_drafts());
        assert!(c.allows(2)); // <|start|>
        c.advance(2);
        assert!(c.allows(4)); // assistant
        c.advance(4);
        assert!(c.allows(5)); // " to="
        c.advance(5);
        assert!(!c.allows(6), "cannot re-enter thinking after <|eom|>");
        assert!(c.allows(7)); // "user"
        c.advance(7);
        assert!(c.allows(3)); // <|message|>
        c.advance(3);
        assert!(!c.allows(0)); // JSON not started yet
        assert!(c.allows(10)); // {"ok":true}
        c.advance(10);
        assert!(c.allows(0)); // <|eot|> now allowed!

        // 2. Direct JSON without thinking (`reasoning_effort: none`).
        let mut c_none = Constraint::from_request(&spec_json, Arc::clone(&tokens), &[0], false).unwrap().unwrap();
        for tok in [5, 7, 3, 10] {
            assert!(c_none.allows(tok), "direct JSON should allow token {tok}");
            c_none.advance(tok);
        }
        assert!(c_none.allows(0));

        // 3. Forced named tool call with Muse thinking -> single ATEM call -> clean <|eot|>.
        let spec_tool = crate::pyjson::parse(
            r#"{"alternatives":[{"prefix":" to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n","whitespace":0,"until":"</atem:invoke>","close":"\n</atem:function_calls>"}]}"#
        ).unwrap();
        let mut c_tool = Constraint::from_request(&spec_tool, Arc::clone(&tokens), &[0], false)
            .unwrap().unwrap().with_muse_thinking(1);
        for tok in [5, 6, 3, 9, 1, 2, 4, 5, 8, 3, 11, 12, 13, 14] {
            assert!(c_tool.allows(tok), "forced tool should allow token {tok}");
            c_tool.advance(tok);
        }
        assert!(c_tool.allows(0), "<|eot|> must be allowed right after </atem:function_calls>");
    }
}
