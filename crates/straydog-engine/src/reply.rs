//! A family's generated text split as an OpenAI answer: reasoning up to `</think>`, then the
//! answer, then optional tool-call markup turned into structured calls ([`Markup`]: Qwen's
//! `<tool_call>` blocks or DeepSeek-V4.1's DSML). Stop strings end the text first.

use std::sync::LazyLock;

use regex::Regex;

use crate::chat::python_strip;
use crate::pyjson::{self, Value};

/// The templates' end of reasoning.
pub const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
/// DSML: the tool calls follow the answer after a blank line (DeepSeek-V4.1's tag names start
/// with a space).
const DSML_CALLS_TAG: &str = "<｜DSML｜ calls";
const DSML_CALLS_OPEN: &str = "\n\n<｜DSML｜ calls";
const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";

/// Where `text` (a reasoning that never closed) ends with a whole block of DSML tool calls, the block's start (its blank lines): the calls a
/// DeepSeek-V4.1 reply wrote in its thinking and then ended on, without the `</think>` before them. Served on two R9700s (UD-IQ2_XXS), one
/// of Dogmind's first requests ended so 2 to 9 times in 20 (2026-11-27, v0.1.18 and 0.1.19 alike), each block whole and the last of the text.
pub fn dsml_calls_at_end(text: &str) -> Option<usize> {
    let trimmed = text.trim_end();
    if !trimmed.ends_with(DSML_CALLS_CLOSE) {
        return None;
    }
    let open = trimmed.rfind(&DSML_CALLS_OPEN[2..])?;
    // (the opening's blank lines, where the text has them; else from the tag itself, and the caller adds them)
    Some(if trimmed[..open].ends_with("\n\n") { open - 2 } else { open })
}
const DSML_INVOKE_OPEN: &str = "<｜DSML｜ invoke";
const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke";
const DSML_PARAMETER_OPEN: &str = "<｜DSML｜ parameter";
const DSML_PARAMETER_CLOSE: &str = "/｜DSML｜ parameter";
/// The closes of an invoke and of a parameter, whole (the pieces of a call being written read up to their `>`).
const DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
const DSML_PARAMETER_END: &str = "</｜DSML｜ parameter>";

/// How a family's template marks the end of reasoning and writes tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Markup {
    /// Qwen3.8: `</think>` and `<tool_call>` count only at a line start, and the answer's leading
    /// blank lines are the template's.
    Qwen,
    /// Qwen4: Qwen's `<tool_call>` blocks, but the template writes its tags with no line ends around
    /// them (`<think>` reasoning `</think>` answer, then the calls): the reasoning ends at the
    /// template's own `</think>` token, the answer is verbatim, and a call's `<tool_call>` follows the
    /// answer wherever it ends.
    Qwen4,
    /// DeepSeek-V4.1: the first `</think>` ends the reasoning, the answer is verbatim, and a
    /// `<｜DSML｜ calls>` block after a blank line holds the tool calls.
    Dsml,
    /// Inkling-2-Mini: the reply is segments of its own tokens ([`InklingSplitter`]): `<|content_thinking|>` reasoning, `<|content_text|>`
    /// answer, `<|message_model|>NAME<|content_invoke_tool_json|>` a call's JSON, each up to `<|end_message|>`.
    Inkling,
    /// NemoChonk (Mistral v15): `[THINK]`…`[/THINK]` reasoning, verbatim answer, and `[TOOL_CALLS]NAME[ARGS]{json}` calls ([`NemoChonkSplitter`]).
    NemoChonk,
    /// Muse-Glimmer: `<|start|>assistant to=self|user|commentary|<tool><|message|>…<|eom|>/<|eot|>` with ATEM XML tool calls ([`MuseGlimmerSplitter`]).
    MuseGlimmer,
}

impl Markup {
    /// The markup of a model's chat template, by its GGUF architecture and its name ([`crate::bundle::MODELS`]): the two
    /// `qwen4exp` models' templates differ.
    pub fn of_model(architecture: &str, model: &str) -> Option<Markup> {
        match architecture {
            "qwen4exp" if model == crate::bundle::QWEN4 => Some(Markup::Qwen4),
            "qwen4exp" => Some(Markup::Qwen),
            "deepseek41" => Some(Markup::Dsml),
            "inkling2_loop" => Some(Markup::Inkling),
            "nemochonk" => Some(Markup::NemoChonk),
            "muse-glimmer" => Some(Markup::MuseGlimmer),
            _ => None,
        }
    }

    /// Whether tool calls are Qwen's `<tool_call>` blocks (Qwen3.8's and Qwen4's).
    pub fn qwen_calls(self) -> bool {
        matches!(self, Markup::Qwen | Markup::Qwen4)
    }

    /// Whether this markup's splitter streams in-progress tool-call pieces (`straydog.tool_writing`).
    pub fn supports_tool_writing(self) -> bool {
        matches!(self, Markup::Qwen | Markup::Qwen4 | Markup::Dsml | Markup::MuseGlimmer | Markup::NemoChonk)
    }
}
// Python's \s: Unicode whitespace and the separators U+001C-U+001F.
static TOOL_CALL_BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<tool_call>[\s\x1c-\x1f]*<function=([^>\s\x1c-\x1f]+)>(.*?)</function>[\s\x1c-\x1f]*</tool_call>")
        .unwrap()
});
static TOOL_PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<parameter=([^>\s\x1c-\x1f]+)>(.*?)</parameter>").unwrap());
/// An invoke's name line; one with no parameters is closed after a blank line, as the template writes it (its parameter lines, none, joined between two
/// line ends), and so as the model writes it.
static DSML_NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?s)^[\s\x1c-\x1f]*name="(.*?)">\n\n?$"#).unwrap());
static DSML_PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)^ name="(.*?)" string="(true|false)">(.*?)<$"#).unwrap());

/// Length of the tail of `text` that could be the start of a split `tag`.
fn split_tail(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1))
        .rev()
        .find(|n| text.is_char_boundary(text.len() - n) && tag.starts_with(&text[text.len() - n..]))
        .unwrap_or(0)
}

/// Index of the first `tag` in `text` that opens a line. The template writes its control
/// tags only at a line start; a model discussing them writes them mid-line, and both decode
/// to the same token, so position is the only signal. `line_start`: the text before ended a line.
fn line_tag(text: &str, tag: &str, line_start: bool) -> Option<usize> {
    let mut from = 0;
    while let Some(found) = text[from..].find(tag) {
        let at = from + found;
        let opens_line = if at == 0 { line_start } else { text.as_bytes()[at - 1] == b'\n' };
        if opens_line {
            return Some(at);
        }
        from = at + 1;
    }
    None
}

/// Generation starts inside an open `<think>` block when thinking: only the template's
/// line-start `</think>` turns it into the answer.
pub struct ReasoningSplitter {
    reasoning: bool,
    carry: String,
    answer_lead: bool,
    line_start: bool,
    markup: Markup,
    /// Reasoning ends only at [`ReasoningSplitter::end`] (the worker's, at the template's own
    /// `</think>` token), never at the text.
    by_token: bool,
}

impl ReasoningSplitter {
    pub fn new(thinking: bool) -> ReasoningSplitter {
        ReasoningSplitter::with_markup(thinking, Markup::Qwen)
    }

    pub fn with_markup(thinking: bool, markup: Markup) -> ReasoningSplitter {
        // The prompt ends with "<think>\n" (Qwen) or "<think>" (DSML).
        ReasoningSplitter { reasoning: thinking, carry: String::new(), answer_lead: markup == Markup::Qwen, line_start: true, markup,
                            by_token: false }
    }

    /// The same, the reasoning ending only at [`ReasoningSplitter::end`]: the worker sees the
    /// template's `</think>` as its token and leaves it out of the text, where the same text is
    /// the reasoning's own (quoting the tag) and was taken for its end.
    pub fn ending_by_token(mut self) -> ReasoningSplitter {
        self.by_token = true;
        self
    }

    /// The reasoning's end ([`ReasoningSplitter::ending_by_token`]): what it held, as reasoning.
    pub fn end(&mut self) -> String {
        self.reasoning = false;
        std::mem::take(&mut self.carry)
    }

    /// (answer, reasoning) for one delta.
    pub fn feed(&mut self, text: &str) -> (String, String) {
        if !self.reasoning {
            return (self.answer(text), String::new());
        }
        if self.by_token {
            return (String::new(), text.to_string());
        }
        let mut buffer = std::mem::take(&mut self.carry) + text;
        let close = match self.markup {
            Markup::Qwen => line_tag(&buffer, THINK_CLOSE, self.line_start),
            // (Inkling-2-Mini's replies go to InklingSplitter: none reaches here)
            Markup::Qwen4 | Markup::Dsml | Markup::Inkling | Markup::NemoChonk | Markup::MuseGlimmer => buffer.find(THINK_CLOSE),
        };
        if let Some(end) = close {
            self.reasoning = false;
            let answer = self.answer(&buffer[end + THINK_CLOSE.len()..]);
            buffer.truncate(end);
            return (answer, buffer);
        }
        let hold = split_tail(&buffer, THINK_CLOSE);
        if hold > 0 {
            self.carry = buffer.split_off(buffer.len() - hold);
        }
        if !buffer.is_empty() {
            self.line_start = buffer.ends_with('\n');
        }
        (String::new(), buffer)
    }

    /// A held tail when the stream ended while still reasoning.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.carry)
    }

    fn answer(&mut self, text: &str) -> String {
        // The template separates reasoning from the answer with blank lines.
        if self.answer_lead {
            let text = text.trim_start_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
            self.answer_lead = text.is_empty();
            return text.to_string();
        }
        text.to_string()
    }
}

/// One structured tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// JSON, as the reference writes it.
    pub arguments: String,
    /// DSML's tool namespace (`namespace::name`), when the call names one.
    pub namespace: Option<String>,
}

/// The template's tool-call markup held back from the answer and parsed at the end. Only
/// an opener at a line start counts; markup that does not parse is released as text.
pub struct ToolCallSplitter {
    /// Each tool's parameters by what its schema says they are.
    parameters: Vec<(String, Kinds)>,
    enabled: bool,
    carry: String,
    markup: Option<String>,
    line_start: bool,
    seen_answer: bool,
    format: Markup,
    /// Malformed tool calls [`ToolCallSplitter::finish`] dropped (see `parse_dsml`, `ToolCallSplitter::repair`).
    pub dropped: usize,
    /// The text ended before the model did (a token limit, a stop string): a call left open is not a call.
    pub cut: bool,
    /// [`ToolCallSplitter::finish`] read Qwen's calls only by repairing their markup.
    pub repaired: bool,
    /// [`ToolCallSplitter::finish`] released markup that held no call it could read, as text.
    pub unread: bool,
    /// Bytes of markup [`ToolCallSplitter::finish`] left out of the text: a call the reply was cut in, which is neither run nor
    /// shown (as text it reached the client's screen and its next request, the model's own markup half written).
    pub left_out: usize,
    /// The calls as they are being written ([`ToolCallSplitter::writing`]); none unless asked for.
    writer: Option<CallWriter>,
}

fn is_string_schema(schema: Option<&Value>) -> bool {
    let kinds: Vec<&Value> = match schema.and_then(|schema| schema.get("type")) {
        Some(Value::Array(kinds)) => kinds.iter().collect(),
        Some(kind) => vec![kind],
        None => vec![&Value::Null],
    };
    kinds.iter().any(|kind| kind.as_str() == Some("string"))
        && kinds.iter().all(|kind| matches!(kind.as_str(), Some("string" | "null")))
}

/// A schema of a boolean: `"boolean"`, or that and `"null"`.
fn is_boolean_schema(schema: &Value) -> bool {
    let kinds: Vec<&Value> = match schema.get("type") {
        Some(Value::Array(kinds)) => kinds.iter().collect(),
        Some(kind) => vec![kind],
        None => return false,
    };
    kinds.iter().any(|kind| kind.as_str() == Some("boolean"))
        && kinds.iter().all(|kind| matches!(kind.as_str(), Some("boolean" | "null")))
}

/// A tool's parameters by what its schema says they are: how Qwen's values, which its markup writes as text, are read.
#[derive(Default)]
struct Kinds {
    strings: Vec<String>,
    booleans: Vec<String>,
}

impl Kinds {
    fn string(&self, key: &str) -> bool {
        self.strings.iter().any(|known| known == key)
    }

    fn boolean(&self, key: &str) -> bool {
        self.booleans.iter().any(|known| known == key)
    }
}

/// A Qwen value of a parameter whose schema says boolean, as Qwen's own tool-call reader takes it: true or false in any case. A model
/// writes Python's `True` there, which is no JSON: passed on as the string "True", a client read it as false (a command meant to go on
/// in the background held the agent until its time ran out). None for any other text, which is read as any value is.
fn qwen_boolean(value: &str) -> Option<bool> {
    match python_strip(value).to_ascii_lowercase().as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// A Qwen value as the call's arguments hold it: a string parameter's text as it is, true or false for a boolean's ([`qwen_boolean`]),
/// and otherwise its JSON (the template writes non-strings with tojson), or the text where it is no JSON.
fn qwen_value(text: &str, kinds: Option<&Kinds>, key: &str) -> Value {
    if kinds.is_some_and(|kinds| kinds.string(key)) {
        return Value::Str(text.to_string());
    }
    if let Some(boolean) = kinds.filter(|kinds| kinds.boolean(key)).and_then(|_| qwen_boolean(text)) {
        return Value::Bool(boolean);
    }
    pyjson::parse(text).unwrap_or_else(|_| Value::Str(text.to_string()))
}

impl ToolCallSplitter {
    pub fn new(tools: Option<&Value>) -> ToolCallSplitter {
        ToolCallSplitter::with_markup(tools, Markup::Qwen)
    }

    pub fn with_markup(tools: Option<&Value>, format: Markup) -> ToolCallSplitter {
        let mut parameters = Vec::new();
        let list = match tools {
            Some(Value::Array(list)) => list.as_slice(),
            _ => &[],
        };
        for tool in list {
            let Some(function @ Value::Object(_)) = tool.get("function") else { continue };
            let Some(name) = function.get("name").and_then(Value::as_str) else { continue };
            let mut kinds = Kinds::default();
            if let Some(Value::Object(properties)) = function.get("parameters").and_then(|p| p.get("properties")) {
                for (key, schema) in properties {
                    if is_string_schema(Some(schema)) {
                        kinds.strings.push(key.clone());
                    } else if is_boolean_schema(schema) {
                        kinds.booleans.push(key.clone());
                    }
                }
            }
            parameters.push((name.to_string(), kinds));
        }
        ToolCallSplitter {
            parameters,
            enabled: !list.is_empty(),
            carry: String::new(),
            markup: None,
            line_start: true,
            seen_answer: false,
            format,
            dropped: 0,
            cut: false,
            repaired: false,
            unread: false,
            left_out: 0,
            writer: None,
        }
    }

    /// The same, also reading the markup as it arrives for the calls being written ([`ToolCallSplitter::take_pieces`]). What
    /// [`ToolCallSplitter::feed`] and [`ToolCallSplitter::finish`] return is the same with or without it.
    pub fn writing(mut self) -> ToolCallSplitter {
        if self.enabled {
            self.writer = Some(CallWriter::new(self.format));
        }
        self
    }

    /// The pieces of the calls being written that the text fed since the last call made known (none unless
    /// [`ToolCallSplitter::writing`]). Display data: a repair, a dropped block or markup released as text at the end changes
    /// nothing in what was shown, and what was shown changes nothing in the calls [`ToolCallSplitter::finish`] returns.
    pub fn take_pieces(&mut self) -> Vec<ToolPiece> {
        self.writer.as_mut().map(|writer| std::mem::take(&mut writer.pieces)).unwrap_or_default()
    }

    /// The answer text safe to show for one delta.
    pub fn feed(&mut self, text: &str) -> String {
        if !self.enabled {
            return text.to_string();
        }
        if let Some(markup) = self.markup.as_mut() {
            markup.push_str(text);
            if let Some(writer) = self.writer.as_mut() {
                writer.feed(text, &self.parameters);
            }
            return String::new();
        }
        let mut buffer = std::mem::take(&mut self.carry) + text;
        if self.format == Markup::Dsml && !self.seen_answer {
            let trimmed = buffer.trim_start_matches('\n');
            let lead = buffer.len() - trimmed.len();
            if lead <= 2 {
                if trimmed.starts_with(DSML_CALLS_TAG) {
                    if let Some(writer) = self.writer.as_mut() {
                        writer.feed(&buffer, &self.parameters);
                    }
                    self.markup = Some(buffer);
                    return String::new();
                }
                if trimmed.is_empty() || DSML_CALLS_TAG.starts_with(trimmed) {
                    self.carry = buffer;
                    return String::new();
                }
            }
        }
        let (open, start) = match self.format {
            Markup::Qwen => (TOOL_CALL_OPEN, line_tag(&buffer, TOOL_CALL_OPEN, self.line_start)),
            Markup::Qwen4 | Markup::Inkling | Markup::NemoChonk | Markup::MuseGlimmer => (TOOL_CALL_OPEN, buffer.find(TOOL_CALL_OPEN)),
            Markup::Dsml => (DSML_CALLS_OPEN, buffer.find(DSML_CALLS_OPEN)),
        };
        if let Some(start) = start {
            let markup = buffer.split_off(start);
            if let Some(writer) = self.writer.as_mut() {
                writer.feed(&markup, &self.parameters);
            }
            self.markup = Some(markup);
            if !buffer.is_empty() {
                self.seen_answer = true;
            }
            return buffer;
        }
        let hold = split_tail(&buffer, open);
        if hold > 0 {
            self.carry = buffer.split_off(buffer.len() - hold);
        }
        if !buffer.is_empty() {
            self.line_start = buffer.ends_with('\n');
            self.seen_answer = true;
        }
        buffer
    }

    /// (late answer text, tool calls) once the stream ends.
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let carry = std::mem::take(&mut self.carry);
        let Some(markup) = self.markup.take() else { return (carry, Vec::new()) };
        let parsed = match self.format {
            Markup::Qwen | Markup::Qwen4 | Markup::Inkling | Markup::NemoChonk | Markup::MuseGlimmer => match self.parse(&markup) {
                Some(calls) => Some((calls, 0, String::new())),
                None => {
                    let repaired = self.repair(&markup);
                    self.repaired = repaired.is_some();
                    repaired
                }
            },
            Markup::Dsml => parse_dsml(&markup).map(|(calls, dropped)| (calls, dropped, String::new())),
        };
        match parsed {
            Some((calls, dropped, prose)) => {
                self.dropped = dropped;
                (carry + &prose, calls)
            }
            None if self.cut => {
                self.left_out = markup.len();
                (carry, Vec::new())
            }
            None => {
                self.unread = true;
                (carry + &markup, Vec::new())
            }
        }
    }

    /// Qwen's calls from markup [`ToolCallSplitter::parse`] refuses, the model's slips the reference reads as no call at all
    /// (its calls then reach the client as answer text, which ends an agent's run): prose after or between the calls (the
    /// answer's), a close left out, a block it cannot read among others (dropped), a block of JSON. (calls, dropped, prose).
    /// What could be a value holding markup is never read as the end of a call: any closing tag left outside a block, or a
    /// block open where another opens, and the whole is released as text, where a cut-short call would run as if complete.
    fn repair(&self, markup: &str) -> Option<(Vec<ToolCall>, usize, String)> {
        // (a reply cut short may stop inside a value quoting closes, with the real ones never written: nothing shows what is
        // whole, so only the strict reading makes calls of it)
        if self.cut {
            return None;
        }
        let (mut calls, mut dropped, mut prose) = (Vec::new(), 0, String::new());
        let mut at = 0;
        while at < markup.len() {
            let open = if self.format == Markup::Qwen4 {
                markup[at..].find(TOOL_CALL_OPEN)
            } else {
                line_tag(&markup[at..], TOOL_CALL_OPEN, at == 0 || markup.as_bytes()[at - 1] == b'\n')
            };
            let Some(open) = open else {
                prose.push_str(&markup[at..]);
                break;
            };
            prose.push_str(&markup[at..at + open]);
            let body = at + open + TOOL_CALL_OPEN.len();
            let next = if self.format == Markup::Qwen4 {
                markup[body..].find(TOOL_CALL_OPEN)
            } else {
                line_tag(&markup[body..], TOOL_CALL_OPEN, false)
            }.map_or(markup.len(), |found| body + found);
            let block = read_block(&markup[body..next]);
            let last = next == markup.len();
            match block {
                Block::Open(..) if !last => return None,
                Block::Open(call) => self.keep(call, &mut calls, &mut dropped),
                Block::Closed(call, end) => {
                    self.keep(call, &mut calls, &mut dropped);
                    prose.push_str(&markup[body + end..next]);
                }
            }
            at = next;
        }
        if calls.is_empty() || ["</tool_call>", "</function>", "</parameter>"].iter().any(|close| prose.contains(close)) {
            return None;
        }
        // (the blank between the answer's last line and the markup, or what the calls left)
        let prose = if python_strip(&prose).is_empty() { String::new() } else { python_strip(&prose).to_string() };
        Some((calls, dropped, prose))
    }

    /// What the schema of the tool so named says of its parameters (the last tool of the name, where the request gave two).
    fn kinds(&self, name: &str) -> Option<&Kinds> {
        self.parameters.iter().rev().find(|(tool, _)| tool == name).map(|(_, kinds)| kinds)
    }

    /// A block's call among `calls`; `dropped` counts one it cannot read, or whose key comes twice.
    fn keep(&self, call: Option<BlockCall>, calls: &mut Vec<ToolCall>, dropped: &mut usize) {
        let Some((name, arguments)) = call else {
            *dropped += 1;
            return;
        };
        if arguments.iter().enumerate().any(|(at, (key, _))| arguments[..at].iter().any(|(earlier, _)| earlier == key)) {
            *dropped += 1;
            return;
        }
        let kinds = self.kinds(&name);
        let arguments = arguments.into_iter().map(|(key, value)| {
            let value = match value {
                Value::Str(text) => qwen_value(&text, kinds, &key),
                value => value,
            };
            (key, value)
        }).collect();
        calls.push(ToolCall { index: calls.len(), id: format!("call_{}", random_hex(24)), name,
                              arguments: pyjson::dumps(&Value::Object(arguments)), namespace: None });
    }

    fn parse(&self, markup: &str) -> Option<Vec<ToolCall>> {
        let blocks: Vec<_> = TOOL_CALL_BLOCK.captures_iter(markup).collect();
        if blocks.is_empty() || !python_strip(&TOOL_CALL_BLOCK.replace_all(markup, "")).is_empty() {
            return None;
        }
        let mut calls = Vec::new();
        for (index, block) in blocks.iter().enumerate() {
            let (name, body) = (&block[1], &block[2]);
            if !python_strip(&TOOL_PARAMETER.replace_all(body, "")).is_empty() {
                return None;
            }
            let kinds = self.kinds(name);
            let mut arguments: Vec<(String, Value)> = Vec::new();
            for parameter in TOOL_PARAMETER.captures_iter(body) {
                let key = parameter[1].to_string();
                if arguments.iter().any(|(existing, _)| *existing == key) {
                    return None;
                }
                let parsed = qwen_value(template_value(&parameter[2]), kinds, &key);
                arguments.push((key, parsed));
            }
            calls.push(ToolCall {
                index,
                id: format!("call_{}", random_hex(24)),
                name: name.to_string(),
                arguments: pyjson::dumps(&Value::Object(arguments)),
                namespace: None,
            });
        }
        Some(calls)
    }
}

/// A piece of a tool call being written, as far as the markup read so far shows ([`ToolCallSplitter::writing`]): part of its
/// arguments JSON. A call's pieces, joined, are what the markup read so far makes of the arguments the call has once whole
/// (`pyjson::dumps` of its object: the same key order, separators and escaping): the whole of them when the markup is well
/// formed, and otherwise not guaranteed to be JSON, or to match. Display data, never the call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolPiece {
    /// The call's place among the calls the markup opened (a block dropped for a slip is counted here, not in the final calls).
    pub index: usize,
    /// The tool's name: on the call's first piece only, which carries no arguments (the name is known as soon as the
    /// `<function=NAME>` is whole, before any parameter text).
    pub name: Option<String>,
    /// The next part of the arguments JSON.
    pub arguments: String,
}

/// Where [`CallWriter`] is in the markup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// Qwen: past a block, or before the first, looking for the next `<tool_call>` that opens a line.
    Between,
    /// Qwen: past `<tool_call>`, before its `<function=NAME>`.
    Block,
    /// DSML: the calls' open.
    Calls,
    /// DSML: between invokes.
    Invoke,
    /// Inside a call, between its parameters.
    Body,
    /// A string parameter's value, shown as it arrives.
    Text,
    /// Any other parameter's value, shown whole once it has ended.
    Whole,
    /// Markup that is no call it can follow (a block of JSON: the rare Hermes form shows nothing before the call is whole; a slip):
    /// nothing is shown up to the block's close.
    Skip,
    /// Nothing more is shown.
    Done,
}

/// Where a parameter's value ends in the text held.
enum End {
    /// The value is `..value` and the markup goes on at `after`.
    Closed { value: usize, after: usize },
    /// No end yet: the first `sure` bytes are the value's, the rest may still be its close.
    Open { sure: usize },
}

/// Reads tool-call markup as it arrives, without reading it again: a call's name when its opener is whole, then its arguments
/// JSON, a string parameter's text as it comes (escaped) and any other parameter's value once it has ended. Only what could still
/// be a close (and, for Qwen, the one newline the template writes before it) is held, so a piece never has to be taken back.
struct CallWriter {
    format: Markup,
    part: Part,
    /// Markup received and not yet read: a tag perhaps split across deltas, or a value's held tail.
    pending: String,
    /// The text before `pending` ended a line (Qwen: a `<tool_call>` opens a block only there).
    line_start: bool,
    /// Calls opened so far.
    started: usize,
    /// Parameters begun in the call in hand.
    parameters: usize,
    /// The tool of the call in hand.
    tool: String,
    /// The call in hand's current parameter, `, "key": ` as its JSON writes it: shown with a value that is shown whole.
    key: String,
    /// Qwen: a string value's one leading newline (the template's) is still to be read away.
    lead: bool,
    /// Qwen: the parameter in hand is a boolean by its tool's schema, whose value is shown as the final arguments read it ([`qwen_boolean`]).
    boolean: bool,
    /// The bytes of `pending` that hold no close of a value read whole.
    checked: usize,
    pieces: Vec<ToolPiece>,
}

/// A tag at the start of `text`: whole, the start of one still to come, or not there.
fn tag_at(text: &str, tag: &str) -> Option<bool> {
    if text.starts_with(tag) {
        Some(true)
    } else if tag.starts_with(text) {
        Some(false)
    } else {
        None
    }
}

/// A string as JSON writes it, without its quotes.
fn escaped(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    pyjson::write_string(&mut quoted, text);
    quoted[1..quoted.len() - 1].to_string()
}

/// A DSML parameter's tag past `<｜DSML｜ parameter`, up to its `>`: (name, whether it is a string).
fn dsml_parameter(head: &str) -> Option<(&str, bool)> {
    let (name, flag) = head.strip_prefix(" name=\"")?.split_once("\" string=\"")?;
    match flag.strip_suffix('"')? {
        "true" => Some((name, true)),
        "false" => Some((name, false)),
        _ => None,
    }
}

impl CallWriter {
    fn new(format: Markup) -> CallWriter {
        CallWriter {
            format,
            part: if format.qwen_calls() { Part::Between } else { Part::Calls },
            pending: String::new(),
            line_start: true,
            started: 0,
            parameters: 0,
            tool: String::new(),
            key: String::new(),
            lead: false,
            boolean: false,
            checked: 0,
            pieces: Vec::new(),
        }
    }

    fn qwen(&self) -> bool {
        self.format.qwen_calls()
    }

    fn feed(&mut self, text: &str, tools: &[(String, Kinds)]) {
        self.pending.push_str(text);
        while self.step(tools) {}
    }

    /// Reads what `pending` holds in the part in hand: whether that moved on, so that there may be more to read.
    fn step(&mut self, tools: &[(String, Kinds)]) -> bool {
        match self.part {
            Part::Done => {
                self.pending.clear();
                false
            }
            Part::Skip => self.skip(),
            Part::Between => self.between(),
            Part::Block => self.block(),
            Part::Calls => self.calls(),
            Part::Invoke => self.invoke(),
            Part::Body => self.body(tools),
            Part::Text => self.text(),
            Part::Whole => self.whole(),
        }
    }

    /// The next part of the call in hand's arguments, joined to the piece before it when that is one of the same call's
    /// arguments (the name's piece carries none).
    fn show(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let index = self.started - 1;
        match self.pieces.last_mut() {
            Some(last) if last.index == index && last.name.is_none() => last.arguments.push_str(text),
            _ => self.pieces.push(ToolPiece { index, name: None, arguments: text.to_string() }),
        }
    }

    /// A call opens: its name is shown at once, as a piece of its own.
    fn open(&mut self, name: &str) {
        self.pieces.push(ToolPiece { index: self.started, name: Some(name.to_string()), arguments: String::new() });
        self.started += 1;
        self.parameters = 0;
        self.tool = name.to_string();
        self.show("{");
    }

    /// A call ends; the markup goes on with the next block or invoke.
    fn close(&mut self) {
        self.show("}");
        (self.part, self.line_start) = (if self.qwen() { Part::Between } else { Part::Invoke }, true);
    }

    /// Drops what is read, keeping the tail of `pending` that could still be the start of `tag`.
    fn keep_tail(&mut self, tag: &str) {
        let drop = self.pending.len() - split_tail(&self.pending, tag);
        self.pending.drain(..drop);
    }

    /// Qwen: to the next `<tool_call>` that opens a line (Qwen4's, wherever it is).
    fn between(&mut self) -> bool {
        let found = if self.format == Markup::Qwen4 { self.pending.find(TOOL_CALL_OPEN) } else { line_tag(&self.pending, TOOL_CALL_OPEN, self.line_start) };
        if let Some(at) = found {
            self.pending.drain(..at + TOOL_CALL_OPEN.len());
            self.part = Part::Block;
            return true;
        }
        let drop = self.pending.len() - split_tail(&self.pending, TOOL_CALL_OPEN);
        if drop > 0 {
            self.line_start = self.pending[..drop].ends_with('\n');
            self.pending.drain(..drop);
        }
        false
    }

    /// Qwen: past `<tool_call>`, the `<function=NAME>` that opens the call.
    fn block(&mut self) -> bool {
        let rest = python_strip_start(&self.pending);
        let skipped = self.pending.len() - rest.len();
        let Some(after) = rest.strip_prefix("<function=") else {
            // (a block of JSON, or a slip: nothing is shown of it before the call is whole)
            if "<function=".starts_with(rest) {
                self.pending.drain(..skipped);
                return false;
            }
            // (a block of JSON is a call of the final answer: it keeps its place among them)
            if rest.starts_with('{') {
                self.started += 1;
            }
            self.part = Part::Skip;
            return true;
        };
        let name = match after.find('>') {
            Some(end) => Some((&after[..end], end)),
            // (a name has no whitespace, and is not thousands of characters long)
            None if after.len() > 4096 || after.chars().any(python_space) => None,
            None => {
                self.pending.drain(..skipped);
                return false;
            }
        };
        match name {
            Some((name, end)) if !name.is_empty() && !name.chars().any(python_space) => {
                let name = name.to_string();
                self.pending.drain(..skipped + "<function=".len() + end + 1);
                self.open(&name);
                self.part = Part::Body;
            }
            _ => self.part = Part::Skip,
        }
        true
    }

    /// DSML: the calls' open (with 0 to 2 leading newlines), `>` and the line it ends.
    fn calls(&mut self) -> bool {
        let trimmed = self.pending.trim_start_matches('\n');
        let lead = self.pending.len() - trimmed.len();
        if lead > 2 {
            self.part = Part::Done;
            return true;
        }
        match trimmed.strip_prefix(DSML_CALLS_TAG) {
            Some(after) if after.starts_with('>') => {
                self.pending.drain(..lead + DSML_CALLS_TAG.len() + 1);
                self.part = Part::Invoke;
            }
            Some(after) if after.is_empty() => return false,
            _ if trimmed.is_empty() || DSML_CALLS_TAG.starts_with(trimmed) => return false,
            _ => self.part = Part::Done,
        }
        true
    }

    /// DSML: the next invoke, `<｜DSML｜ invoke name="NAME">`, or the calls' close.
    fn invoke(&mut self) -> bool {
        let rest = python_strip_start(&self.pending);
        let skipped = self.pending.len() - rest.len();
        let (opens, closes) = (tag_at(rest, DSML_INVOKE_OPEN), tag_at(rest, DSML_CALLS_CLOSE));
        if closes == Some(true) {
            self.part = Part::Done;
            return true;
        }
        let Some(after) = rest.strip_prefix(DSML_INVOKE_OPEN) else {
            if opens == Some(false) || closes == Some(false) {
                self.pending.drain(..skipped);
                return false;
            }
            self.part = Part::Done;
            return true;
        };
        let Some(end) = after.find('>') else {
            if after.len() > 4096 {
                self.part = Part::Done;
                return true;
            }
            self.pending.drain(..skipped);
            return false;
        };
        let name = python_strip_start(&after[..end]).strip_prefix("name=\"").and_then(|name| name.strip_suffix('"'));
        match name {
            Some(qualified) => {
                // (the namespace is the call's own field, not part of its name)
                let name = qualified.split_once("::").map_or(qualified, |(_, name)| name).to_string();
                self.pending.drain(..skipped + DSML_INVOKE_OPEN.len() + end + 1);
                self.open(&name);
                self.part = Part::Body;
            }
            None => self.part = Part::Skip,
        }
        true
    }

    /// Qwen: a function's body, DSML: an invoke's: its next parameter, or its close.
    fn body(&mut self, tools: &[(String, Kinds)]) -> bool {
        let rest = python_strip_start(&self.pending);
        let skipped = self.pending.len() - rest.len();
        let qwen = self.qwen();
        let (end, open) = if qwen { ("</function>", "<parameter=") } else { (DSML_INVOKE_END, DSML_PARAMETER_OPEN) };
        if rest.starts_with(end) {
            self.pending.drain(..skipped + end.len());
            self.close();
            return true;
        }
        if qwen && rest.starts_with("</tool_call>") {
            // (the function's close left out)
            self.pending.drain(..skipped);
            self.show("}");
            self.part = Part::Skip;
            return true;
        }
        let Some(after) = rest.strip_prefix(open) else {
            if end.starts_with(rest) || open.starts_with(rest) || (qwen && "</tool_call>".starts_with(rest)) {
                self.pending.drain(..skipped);
                return false;
            }
            self.part = Part::Skip;
            return true;
        };
        let Some(stop) = after.find('>') else {
            // (a Qwen key has no whitespace; a DSML tag is short)
            if (qwen && after.chars().any(python_space)) || after.len() > 4096 {
                self.part = Part::Skip;
                return true;
            }
            self.pending.drain(..skipped);
            return false;
        };
        let head = &after[..stop];
        let mut boolean = false;
        let parameter = if qwen {
            let kinds = tools.iter().rev().find(|(tool, _)| *tool == self.tool).map(|(_, kinds)| kinds);
            boolean = kinds.is_some_and(|kinds| kinds.boolean(head));
            (!head.is_empty() && !head.chars().any(python_space)).then(|| (head, kinds.is_some_and(|kinds| kinds.string(head))))
        } else {
            dsml_parameter(head)
        };
        let Some((key, string)) = parameter else {
            self.part = Part::Skip;
            return true;
        };
        self.key = format!("{}{}: ", if self.parameters > 0 { ", " } else { "" }, pyjson::dumps(&Value::Str(key.to_string())));
        self.pending.drain(..skipped + open.len() + stop + 1);
        self.parameters += 1;
        self.checked = 0;
        self.lead = string && qwen;
        self.boolean = boolean;
        if string {
            let key = std::mem::take(&mut self.key);
            self.show(&format!("{key}\""));
        }
        self.part = if string { Part::Text } else { Part::Whole };
        true
    }

    /// Where the value ends in `pending`, its first `from` bytes known to hold no end. Qwen's `</parameter>` ends it only where
    /// the markup goes on with a tag or the text ends (as `read_parameters` reads it); one before other text is the value's own.
    fn value_end(&self, from: usize) -> End {
        let text = &self.pending;
        if !self.qwen() {
            return match text[from..].find(DSML_PARAMETER_END) {
                Some(at) => End::Closed { value: from + at, after: from + at + DSML_PARAMETER_END.len() },
                None => End::Open { sure: text.len() - split_tail(&text[from..], DSML_PARAMETER_END) },
            };
        }
        const CLOSE: &str = "</parameter>";
        const NEXT: [&str; 3] = ["<parameter=", "</function>", "</tool_call>"];
        let mut from = from;
        loop {
            let Some(found) = text[from..].find(CLOSE) else {
                return End::Open { sure: text.len() - split_tail(&text[from..], CLOSE) };
            };
            let (close, after) = (from + found, from + found + CLOSE.len());
            let next = python_strip_start(&text[after..]);
            if NEXT.iter().any(|tag| next.starts_with(tag)) {
                return End::Closed { value: close, after };
            }
            // (the text ends, or ends inside the tag that would decide)
            if NEXT.iter().any(|tag| tag.starts_with(next)) {
                return End::Open { sure: close };
            }
            from = after;
        }
    }

    /// A string parameter's value, up to what could still be its close.
    fn text(&mut self) -> bool {
        let qwen = self.qwen();
        if self.lead {
            if self.pending.is_empty() {
                return false;
            }
            if self.pending.starts_with('\n') {
                self.pending.remove(0);
            }
            self.lead = false;
        }
        // (Qwen's template writes a newline before the close, which is not the value's: held until more follows it)
        let own = |raw: &str| if qwen { raw.strip_suffix('\n').unwrap_or(raw).len() } else { raw.len() };
        match self.value_end(0) {
            End::Closed { value, after } => {
                let shown = escaped(&self.pending[..own(&self.pending[..value])]);
                self.pending.drain(..after);
                self.show(&(shown + "\""));
                self.part = Part::Body;
                true
            }
            End::Open { sure } => {
                let shown = own(&self.pending[..sure]);
                let text = escaped(&self.pending[..shown]);
                self.pending.drain(..shown);
                self.show(&text);
                false
            }
        }
    }

    /// Any other parameter's value, whole, as the final arguments write it.
    fn whole(&mut self) -> bool {
        match self.value_end(self.checked) {
            End::Closed { value, after } => {
                let raw = &self.pending[..value];
                let value = if self.qwen() { template_value(raw) } else { raw };
                let boolean = (self.qwen() && self.boolean).then(|| qwen_boolean(value)).flatten();
                let shown = match (boolean, pyjson::parse(value)) {
                    (Some(boolean), _) => pyjson::dumps(&Value::Bool(boolean)),
                    // (a DSML value that is JSON stays as the model wrote it)
                    (None, Ok(parsed)) if self.qwen() => pyjson::dumps(&parsed),
                    (None, Ok(_)) => value.to_string(),
                    (None, Err(_)) => pyjson::dumps(&Value::Str(value.to_string())),
                };
                self.pending.drain(..after);
                let key = std::mem::take(&mut self.key);
                self.show(&(key + &shown));
                self.part = Part::Body;
                true
            }
            End::Open { sure } => {
                self.checked = sure;
                false
            }
        }
    }

    /// Markup no call is read from: dropped up to the block's close.
    fn skip(&mut self) -> bool {
        let close = if self.qwen() { "</tool_call>" } else { DSML_INVOKE_END };
        let Some(at) = self.pending.find(close) else {
            self.keep_tail(close);
            return false;
        };
        self.pending.drain(..at + close.len());
        (self.part, self.line_start) = (if self.qwen() { Part::Between } else { Part::Invoke }, true);
        true
    }
}

/// A `<tool_call>` block as [`ToolCallSplitter::repair`] reads it, past its opener: its call (None: one that cannot be read) and
/// whether its close was written.
enum Block {
    /// Closed; the text after its close begins at the index.
    Closed(Option<BlockCall>, usize),
    /// Its text ended first.
    Open(Option<BlockCall>),
}

/// A block's tool and its parameters in order, a key perhaps twice.
type BlockCall = (String, Vec<(String, Value)>);

/// The block in `text`, which runs up to the next opener or the end of the markup.
fn read_block(text: &str) -> Block {
    let start = text.len() - python_strip_start(text).len();
    let inner = &text[start..];
    if inner.starts_with('{') {
        return read_json_block(text, start);
    }
    let Some(rest) = inner.strip_prefix("<function=") else {
        return match text.find("</tool_call>") {
            Some(close) => Block::Closed(None, close + "</tool_call>".len()),
            None => Block::Open(None),
        };
    };
    let Some(name_end) = rest.find('>') else { return Block::Open(None) };
    let name = &rest[..name_end];
    if name.is_empty() || name.chars().any(python_space) {
        return match text.find("</tool_call>") {
            Some(close) => Block::Closed(None, close + "</tool_call>".len()),
            None => Block::Open(None),
        };
    }
    let body_start = start + "<function=".len() + name_end + 1;
    let (arguments, read, closed) = read_parameters(&text[body_start..]);
    let after = body_start + read;
    let call = arguments.map(|arguments| (name.to_string(), arguments));
    if !closed {
        return Block::Open(call);
    }
    let tail = &text[after..];
    let spaced = tail.len() - python_strip_start(tail).len();
    match tail[spaced..].strip_prefix("</tool_call>") {
        Some(_) => Block::Closed(call, after + spaced + "</tool_call>".len()),
        // (its own close left out: the call is whole, and what follows is the answer's)
        None => Block::Closed(call, after),
    }
}

/// The parameters of a function's body, up to and past `</function>`: their values (None: text no parameter holds), the bytes
/// read and whether the close was there. A value ends at the first `</parameter>` the markup goes on from; at the text's
/// end without one, the value is the rest.
fn read_parameters(body: &str) -> (Option<Vec<(String, Value)>>, usize, bool) {
    let mut arguments = Vec::new();
    let mut at = 0;
    loop {
        let spaced = at + (body[at..].len() - python_strip_start(&body[at..]).len());
        let rest = &body[spaced..];
        if rest.is_empty() {
            return (Some(arguments), body.len(), false);
        }
        if let Some(after) = rest.strip_prefix("</function>") {
            return (Some(arguments), body.len() - after.len(), true);
        }
        if rest.starts_with("</tool_call>") {
            // (the function's close left out)
            return (Some(arguments), spaced, true);
        }
        let Some(open) = rest.strip_prefix("<parameter=") else {
            return match rest.find("</function>") {
                Some(close) => (None, spaced + close + "</function>".len(), true),
                None => (None, body.len(), false),
            };
        };
        let Some(key_end) = open.find('>') else { return (None, body.len(), false) };
        let key = &open[..key_end];
        if key.is_empty() || key.chars().any(python_space) {
            return (None, body.len(), false);
        }
        let value_start = spaced + "<parameter=".len() + key_end + 1;
        let mut from = value_start;
        let end = loop {
            let Some(close) = body[from..].find("</parameter>") else { break None };
            let close = from + close;
            let past = close + "</parameter>".len();
            let next = python_strip_start(&body[past..]);
            if next.is_empty() || ["<parameter=", "</function>", "</tool_call>"].iter().any(|tag| next.starts_with(tag)) {
                break Some((close, past));
            }
            from = past;
        };
        let Some((close, past)) = end else {
            let value = template_value(&body[value_start..]);
            arguments.push((key.to_string(), Value::Str(value.to_string())));
            return (Some(arguments), body.len(), false);
        };
        arguments.push((key.to_string(), Value::Str(template_value(&body[value_start..close]).to_string())));
        at = past;
    }
}

/// A block holding `{"name": ..., "arguments": {...}}` (arguments as an object, or a string of one), as Hermes-style chat
/// templates write it.
fn read_json_block(text: &str, start: usize) -> Block {
    let close = text.find("</tool_call>");
    let json = python_strip(&text[start..close.unwrap_or(text.len())]);
    let call = pyjson::parse(json).ok().and_then(|value| {
        let name = value.get("name")?.as_str().filter(|name| !name.is_empty() && !name.contains('>') && !name.chars().any(python_space))?;
        let arguments = match value.get("arguments").or_else(|| value.get("parameters"))? {
            Value::Object(fields) => fields.clone(),
            Value::Str(encoded) => match pyjson::parse(encoded).ok()? {
                Value::Object(fields) => fields,
                _ => return None,
            },
            _ => return None,
        };
        Some((name.to_string(), arguments))
    });
    match close {
        Some(close) => Block::Closed(call, close + "</tool_call>".len()),
        None => Block::Open(call),
    }
}

fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn python_strip_start(text: &str) -> &str {
    text.trim_start_matches(python_space)
}

/// The text from `at` to the first of `stops`: (index after the stop, text before it, the stop).
fn read_until<'a>(text: &'a str, at: usize, stops: &[&'static str]) -> (usize, &'a str, Option<&'static str>) {
    let found = stops.iter().filter_map(|stop| text[at..].find(stop).map(|position| (at + position, *stop))).min_by_key(|(position, _)| *position);
    match found {
        Some((position, stop)) => (position + stop.len(), &text[at..position], Some(stop)),
        None => (text.len(), &text[at..], None),
    }
}

/// DSML tool calls from `[0..=2 newlines]<｜DSML｜ calls>\n` to the end of the text, and the
/// invokes dropped. Invokes and parameters are parsed sequentially so DSML tags quoted inside a
/// parameter's value (such as `<｜DSML｜ invoke`, `</｜DSML｜ parameter>`, or `</｜DSML｜ calls>`)
/// never split or invalidate surrounding calls. An invoke that does not parse (mismatched tag or
/// duplicate parameter name) is dropped and the calls around it kept. None when no invoke reads or
/// non-whitespace trails the calls' close.
fn parse_dsml(markup: &str) -> Option<(Vec<ToolCall>, usize)> {
    let trimmed = markup.trim_start_matches('\n');
    if markup.len() - trimmed.len() > 2 {
        return None;
    }
    let body = trimmed.strip_prefix(DSML_CALLS_TAG)?.strip_prefix(">\n")?;
    let (mut calls, mut dropped) = (Vec::new(), 0);
    let mut at = 0;
    while at < body.len() {
        let rest = &body[at..];
        if let Some(after) = rest.strip_prefix(DSML_CALLS_CLOSE) {
            if !python_strip(after).is_empty() {
                return None;
            }
            break;
        }
        if !rest.starts_with(DSML_INVOKE_OPEN) {
            return None;
        }
        match parse_invoke_at(body, at + DSML_INVOKE_OPEN.len()) {
            Ok((next, namespace, name, arguments)) => {
                calls.push(ToolCall {
                    index: calls.len(),
                    id: format!("call_{}", random_hex(24)),
                    name,
                    arguments,
                    namespace,
                });
                at = next;
            }
            Err(next) => {
                dropped += 1;
                match next {
                    Some(pos) => at = pos,
                    None => break,
                }
            }
        }
    }
    (!calls.is_empty()).then_some((calls, dropped))
}

/// Find the end of a malformed DSML invoke starting at `from`, returning the offset of the next
/// invoke or calls' close (`None` if none follows).
fn recover_dsml_invoke(body: &str, from: usize) -> Option<usize> {
    if let Some(close) = body[from..].find(DSML_INVOKE_END) {
        let after = from + close + DSML_INVOKE_END.len();
        let next = if body[after..].starts_with('\n') { after + 1 } else { after };
        if next < body.len() && (body[next..].starts_with(DSML_INVOKE_OPEN) || body[next..].starts_with(DSML_CALLS_CLOSE)) {
            return Some(next);
        }
    }
    let next_invoke = body[from..].find(DSML_INVOKE_OPEN).map(|pos| from + pos);
    let next_close = body[from..].find(DSML_CALLS_CLOSE).map(|pos| from + pos);
    match (next_invoke, next_close) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Parse one DSML invoke starting right after `<｜DSML｜ invoke` at `start` in `body`.
/// Returns `Ok((next_offset, namespace, name, arguments))` on success, or `Err(recovery_offset)` if
/// the invoke is malformed.
fn parse_invoke_at(body: &str, start: usize) -> Result<(usize, Option<String>, String, String), Option<usize>> {
    let fail = || Err(recover_dsml_invoke(body, start));
    let (next, header, mut stop) = read_until(body, start, &[DSML_PARAMETER_OPEN, DSML_INVOKE_CLOSE]);
    let mut at = next;
    let Some(qualified) = DSML_NAME.captures(header).and_then(|c| c.get(1)).map(|m| m.as_str()) else {
        return fail();
    };
    let mut arguments: Vec<String> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    while stop == Some(DSML_PARAMETER_OPEN) {
        // Scan for the real `</｜DSML｜ parameter>\n` followed by the next parameter or invoke close
        // so quoted DSML tags inside string parameter values never prematurely terminate the value.
        let mut scan = at;
        let found = loop {
            let Some(rel) = body[scan..].find(DSML_PARAMETER_CLOSE) else {
                break None;
            };
            let close_start = scan + rel;
            let close_end = close_start + DSML_PARAMETER_CLOSE.len();
            if let Some(after_tag) = body[close_end..].strip_prefix(">\n") {
                if after_tag.starts_with(DSML_PARAMETER_OPEN) {
                    let next_at = close_end + ">\n".len() + DSML_PARAMETER_OPEN.len();
                    break Some((close_start, next_at, Some(DSML_PARAMETER_OPEN)));
                }
                if after_tag.starts_with(DSML_INVOKE_CLOSE) {
                    let next_at = close_end + ">\n".len() + DSML_INVOKE_CLOSE.len();
                    break Some((close_start, next_at, Some(DSML_INVOKE_CLOSE)));
                }
            }
            scan = close_end;
        };
        let Some((close_start, next_at, after)) = found else {
            return fail();
        };
        let parameter = &body[at..close_start];
        let Some(fields) = DSML_PARAMETER.captures(parameter) else {
            return fail();
        };
        let (Some(name_m), Some(val_m)) = (fields.get(1), fields.get(3)) else {
            return fail();
        };
        let (name, string, value) = (name_m.as_str(), &fields[2], val_m.as_str());
        if names.contains(&name) {
            return fail();
        }
        names.push(name);
        // A non-string value that is not JSON (the model's slip, such as an invalid escape) goes
        // as the string it is: the call still reaches the client, whose schema check then says
        // what is wrong, where the reference's parser would refuse the whole reply.
        let value = if string == "true" || pyjson::parse(value).is_err() {
            pyjson::dumps(&Value::Str(value.to_string()))
        } else {
            value.to_string()
        };
        arguments.push(format!("{}: {value}", pyjson::dumps(&Value::Str(name.to_string()))));
        (at, stop) = (next_at, after);
    }
    if stop != Some(DSML_INVOKE_CLOSE) {
        return fail();
    }
    let next = if let Some(after) = body[at..].strip_prefix(">\n") {
        let _ = after;
        at + ">\n".len()
    } else if body[at..].strip_prefix('>').is_some_and(|after| after.is_empty() || after.starts_with(DSML_CALLS_CLOSE)) {
        at + 1
    } else {
        return fail();
    };
    let (namespace, name) = match qualified.split_once("::") {
        Some((namespace, name)) => (Some(namespace.to_string()), name),
        None => (None, qualified),
    };
    if name.contains("::") {
        return fail();
    }
    Ok((next, namespace, name.to_string(), format!("{{{}}}", arguments.join(", "))))
}

/// Undo the newline the template writes on each side of a value.
fn template_value(raw: &str) -> &str {
    let raw = raw.strip_prefix('\n').unwrap_or(raw);
    raw.strip_suffix('\n').unwrap_or(raw)
}

fn random_hex(digits: usize) -> String {
    let mut bytes = vec![0u8; digits.div_ceil(2)];
    getrandom::fill(&mut bytes).expect("the OS random source");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>()[..digits].to_string()
}

/// Ends the text at the first stop string; a tail that could begin one across deltas is
/// held until the next delta decides it.
pub struct StopMatcher {
    stops: Vec<String>,
    carry: String,
    pub stopped: bool,
}

impl StopMatcher {
    pub fn new(stops: &[String]) -> StopMatcher {
        StopMatcher { stops: stops.iter().filter(|stop| !stop.is_empty()).cloned().collect(), carry: String::new(),
                      stopped: false }
    }

    /// The text before any stop string; after a match, nothing.
    pub fn feed(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.stops.is_empty() {
            return text.to_string();
        }
        let mut buffer = std::mem::take(&mut self.carry) + text;
        if let Some(at) = self.stops.iter().filter_map(|stop| buffer.find(stop.as_str())).min() {
            self.stopped = true;
            buffer.truncate(at);
            return buffer;
        }
        let hold = self.stops.iter().map(|stop| split_tail(&buffer, stop)).max().unwrap_or(0);
        if hold > 0 {
            self.carry = buffer.split_off(buffer.len() - hold);
        }
        buffer
    }

    pub fn finish(&mut self) -> String {
        let carry = std::mem::take(&mut self.carry);
        if self.stopped { String::new() } else { carry }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_reasoning_ending_by_token_keeps_a_quoted_tag() {
        let mut splitter = ReasoningSplitter::with_markup(true, Markup::Dsml).ending_by_token();
        assert_eq!(splitter.feed("Notes: after `</think>`; tool_choice"), (String::new(), "Notes: after `</think>`; tool_choice".to_string()));
        assert_eq!(splitter.feed("</th"), (String::new(), "</th".to_string()));
        assert_eq!(splitter.end(), "");
        assert_eq!(splitter.feed("The answer."), ("The answer.".to_string(), String::new()));
        // (by text, as before: the quoted tag ends it)
        let mut by_text = ReasoningSplitter::with_markup(true, Markup::Dsml);
        assert_eq!(by_text.feed("after `</think>`; x").0, "`; x");
    }

    use super::*;

    fn split(deltas: &[&str], thinking: bool, tools: Option<&Value>) -> (String, String, Vec<ToolCall>) {
        let (mut reasoning, mut calls) = (ReasoningSplitter::new(thinking), ToolCallSplitter::new(tools));
        let (mut thoughts, mut answer) = (String::new(), String::new());
        for delta in deltas {
            let (content, thought) = reasoning.feed(delta);
            thoughts += &thought;
            answer += &calls.feed(&content);
        }
        thoughts += &reasoning.finish();
        let (late, calls) = calls.finish();
        (thoughts, answer + &late, calls)
    }

    fn read_file() -> Value {
        pyjson::parse(r#"[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}]"#).unwrap()
    }

    #[test]
    fn reasoning_ends_only_at_a_line_start_close_tag() {
        let (thoughts, answer, _) = split(&["Let me think", " about it.\n</th", "ink>\n\n", "Hello", " there"], true, None);
        assert_eq!(thoughts.trim_end(), "Let me think about it.");
        assert_eq!(answer, "Hello there");
        let deltas = ["It renders `</think>` mid-line,", " and </think> again.\n", "</think>\n\nThe answer", "."];
        let (thoughts, answer, _) = split(&deltas, true, None);
        assert!(thoughts.ends_with("and </think> again.\n"));
        assert_eq!(answer, "The answer.");
        let (thoughts, answer, _) = split(&["cut off at </thi"], true, None);
        assert_eq!((thoughts.as_str(), answer.as_str()), ("cut off at </thi", ""));
    }

    #[test]
    fn tool_call_markup_becomes_structured_calls() {
        let tools = read_file();
        let deltas = ["Let me look.\n\n<tool", "_call>\n<function=read_file>\n<parameter=path>\n123\n</param",
                      "eter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>"];
        let (_, answer, calls) = split(&deltas, false, Some(&tools));
        assert_eq!(answer, "Let me look.\n\n");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 29);
        assert_eq!(calls[0].arguments, r#"{"path": "123", "limit": 50}"#);
        let quoted = ["Qwen wraps calls in <tool_call> blocks.\n", "<tool_call>\n<function=read_file>\n</function>\n</tool_call>"];
        let (_, answer, calls) = split(&quoted, false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len()), ("Qwen wraps calls in <tool_call> blocks.\n", 1));
        let bad = "Example: <tool_call><function=read_file>oops</tool_call> done";
        let (_, answer, calls) = split(&[bad], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len()), (bad, 0));
        let markup = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
        let (_, answer, calls) = split(&[markup], false, None);
        assert_eq!((answer.as_str(), calls.len()), (markup, 0));
    }

    /// Finish a reply's markup: (answer text, calls, the splitter).
    fn repaired(markup: &str, cut: bool) -> (String, Vec<ToolCall>, ToolCallSplitter) {
        let tools = read_file();
        let mut splitter = ToolCallSplitter::new(Some(&tools));
        splitter.cut = cut;
        assert_eq!(splitter.feed(markup), "");
        let (text, calls) = splitter.finish();
        (text, calls, splitter)
    }

    const CALL: &str = "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn a_well_formed_call_needs_no_repair() {
        let (text, calls, splitter) = repaired(&format!("{CALL}\n{CALL}\n"), false);
        assert!(text.is_empty() && calls.len() == 2 && !splitter.repaired && !splitter.unread);
    }

    #[test]
    fn prose_after_or_between_the_calls_is_the_answers() {
        let (text, calls, splitter) = repaired(&format!("{CALL}\nI will now read it."), false);
        assert_eq!((text.as_str(), calls.len()), ("I will now read it.", 1));
        assert_eq!(calls[0].arguments, r#"{"path": "a.rs", "limit": 5}"#);
        assert!(splitter.repaired);
        let (text, calls, _) = repaired(&format!("{CALL}\nThen:\n{CALL}"), false);
        assert_eq!((text.as_str(), calls.len(), calls[1].index), ("Then:", 2, 1));
    }

    #[test]
    fn a_close_left_out_is_read_when_the_model_ended_the_reply() {
        let open = "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n";
        for markup in [format!("{open}</function>\n"), format!("{open}</tool_call>"), open.to_string(),
                       "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n".to_string()] {
            let (text, calls, _) = repaired(&markup, false);
            assert!(text.is_empty() && calls.len() == 1 && calls[0].arguments == r#"{"path": "a.rs"}"#, "{markup:?} {text:?} {calls:?}");
        }
        let (_, calls, _) = repaired(&format!("{open}</function>\n{CALL}"), false);
        assert_eq!(calls.len(), 2);
    }

    /// A call the token limit cut short must not run as if it were whole (a write of half a file), nor reach the answer's text as
    /// markup: it is left out.
    #[test]
    fn a_call_cut_short_is_neither_run_nor_text() {
        let open = "<tool_call>\n<function=read_file>\n<parameter=path>\nhalf of a";
        let (text, calls, splitter) = repaired(open, true);
        assert!(calls.is_empty() && !splitter.unread && text.is_empty());
        assert_eq!(splitter.left_out, open.len());
        // cut inside a value quoting closes: what precedes the quote must not run as the whole value
        for quote in ["</parameter>\n</function>\nmore of the file", "</parameter>\n</function>\n</tool_call>\nmore of the file"] {
            let quoted = format!("<tool_call>\n<function=read_file>\n<parameter=path>\nfirst half\n{quote}");
            let (text, calls, splitter) = repaired(&quoted, true);
            assert!(calls.is_empty() && text.is_empty() && splitter.left_out == quoted.len(), "{text:?} {calls:?}");
        }
        // the same markup, not cut, is the answer's text as before
        let (text, calls, splitter) = repaired(open, false);
        assert!(calls.len() == 1 || (splitter.unread && text == open), "{text:?} {calls:?}");
    }

    /// A value that holds markup is a value, or the reply is text: never a call cut short at the markup it quotes.
    #[test]
    fn a_value_holding_markup_is_not_cut_at_it() {
        let quoted = "<tool_call>\n<function=read_file>\n<parameter=path>\nthe </parameter> tag\n</parameter>\n</function>\n</tool_call>";
        let (text, calls, _) = repaired(quoted, false);
        assert!(text.is_empty() && calls[0].arguments == r#"{"path": "the </parameter> tag"}"#, "{text:?} {calls:?}");
        // a whole example in a value: the strict reading ends at its close, and what is left closes nothing it opened
        let example = "<tool_call>\n<function=read_file>\n<parameter=path>\n<tool_call>\n<function=f>\n</function>\n</tool_call>\n</parameter>\n</function>\n</tool_call>";
        let (text, calls, splitter) = repaired(example, false);
        assert!(calls.is_empty() && splitter.unread && text == example, "{text:?} {calls:?}");
        let tail = "<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>\nmore\n</parameter>";
        let (text, calls, _) = repaired(tail, false);
        assert!(calls.is_empty() && text == tail);
    }

    #[test]
    fn an_unreadable_block_among_others_is_dropped() {
        let bad = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>";
        let (text, calls, splitter) = repaired(&format!("{bad}\n{CALL}"), false);
        assert!(text.is_empty() && calls.len() == 1 && splitter.dropped == 1, "{text:?} {calls:?}");
        let junk = "<tool_call>\n<function=read_file>\nnot a parameter\n</function>\n</tool_call>";
        let (_, calls, splitter) = repaired(&format!("{junk}\n{CALL}"), false);
        assert!(calls.len() == 1 && calls[0].index == 0 && splitter.dropped == 1);
        let (text, calls, splitter) = repaired(junk, false);
        assert!(calls.is_empty() && splitter.unread && text == junk, "no call: the text as it was");
    }

    #[test]
    fn a_json_block_is_a_call() {
        let block = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\", \"limit\": 5}}\n</tool_call>";
        let (text, calls, _) = repaired(block, false);
        assert!(text.is_empty() && calls[0].name == "read_file" && calls[0].arguments == r#"{"path": "a.rs", "limit": 5}"#, "{calls:?}");
        let encoded = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": \"{\\\"path\\\": \\\"a.rs\\\"}\"}\n</tool_call>";
        let (_, calls, _) = repaired(encoded, false);
        assert_eq!(calls[0].arguments, r#"{"path": "a.rs"}"#);
        let (_, calls, splitter) = repaired("<tool_call>\n{\"nope\": 1}\n</tool_call>", false);
        assert!(calls.is_empty() && splitter.unread);
    }

    fn split_dsml(deltas: &[&str], thinking: bool, tools: Option<&Value>) -> (String, String, Vec<ToolCall>) {
        let (mut reasoning, mut calls) =
            (ReasoningSplitter::with_markup(thinking, Markup::Dsml), ToolCallSplitter::with_markup(tools, Markup::Dsml));
        let (mut thoughts, mut answer) = (String::new(), String::new());
        for delta in deltas {
            let (content, thought) = reasoning.feed(delta);
            thoughts += &thought;
            answer += &calls.feed(&content);
        }
        thoughts += &reasoning.finish();
        let (late, calls) = calls.finish();
        (thoughts, answer + &late, calls)
    }

    /// The reference parser's (DeepSeek-V4.1's encoding.py) results for the same completions.
    #[test]
    fn dsml_replies_split_as_the_reference_parses_them() {
        let (thoughts, answer, calls) = split_dsml(&["Simple arith", "metic.</th", "ink>2 + 2", " = 4."], true, None);
        assert_eq!((thoughts.as_str(), answer.as_str(), calls.len()), ("Simple arithmetic.", "2 + 2 = 4.", 0));
        let tools = read_file();
        let text = "Let me check.</think>I'll look it up.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n\
                    <｜DSML｜ parameter name=\"path\" string=\"true\">a \"b\"\nc</｜DSML｜ parameter>\n\
                    <｜DSML｜ parameter name=\"limit\" string=\"false\">50</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
                    <｜DSML｜ invoke name=\"ns::lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"false\">{\"x\": [1, 2]}\
                    </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        // Every split point: the deltas a stream could bring.
        for cut in (0..text.len()).filter(|cut| text.is_char_boundary(*cut)).step_by(7) {
            let (thoughts, answer, calls) = split_dsml(&[&text[..cut], &text[cut..]], true, Some(&tools));
            assert_eq!((thoughts.as_str(), answer.as_str()), ("Let me check.", "I'll look it up."), "cut at {cut}");
            assert_eq!(calls.len(), 2);
            assert_eq!((calls[0].name.as_str(), calls[0].namespace.as_deref()), ("read_file", None));
            assert_eq!(calls[0].arguments, r#"{"path": "a \"b\"\nc", "limit": 50}"#);
            assert_eq!((calls[1].name.as_str(), calls[1].namespace.as_deref()), ("lookup", Some("ns")));
            assert_eq!(calls[1].arguments, r#"{"q": {"x": [1, 2]}}"#);
        }
        let text = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"now\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, answer, calls) = split_dsml(&[text], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len(), calls[0].arguments.as_str()), ("", 1, "{}"));
        // A call with no parameters as the template writes one, and so as the model learned it: a blank line inside the invoke. A client's
        // load_workspace_dependencies came back as answer text this way, which ended its turn.
        let blank = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"load_workspace_dependencies\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, answer, calls) = split_dsml(&[blank], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len(), calls[0].name.as_str(), calls[0].arguments.as_str()), ("", 1, "load_workspace_dependencies", "{}"));
        // Without tools, or not parsing (a value that is not JSON), the markup stays text.
        let (_, answer, calls) = split_dsml(&[text], false, None);
        assert_eq!((answer.as_str(), calls.len()), (text, 0));
        // A non-string value that is not JSON goes as the string it is (the client's schema check
        // then reports it), where the reference refuses the reply.
        let bad = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"x\" string=\"false\">oops\
                   </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, answer, calls) = split_dsml(&["Answer.", bad], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len(), calls[0].arguments.as_str()), ("Answer.", 1, r#"{"x": "oops"}"#));
        // Only the first </think> ends reasoning; a later one is the answer's text.
        let (thoughts, answer, _) = split_dsml(&["a</think>b</think>c"], true, None);
        assert_eq!((thoughts.as_str(), answer.as_str()), ("a", "b</think>c"));
    }

    /// A malformed invoke (the model's slip, seen from DeepSeek-V4.1 IQ2_XS in an agent's run) is
    /// dropped and the well-formed calls around it kept.
    #[test]
    fn a_malformed_dsml_invoke_drops_alone() {
        let tools = pyjson::parse(r#"[{"type": "function", "function": {"name": "read_file", "parameters": {"properties": {"path": {"type": "string"}}}}}]"#).unwrap();
        let slipped = "Let me read it.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n\
                       <｜DSML｜ parameter name=\"limit\" string=\"false\">80</｜DSML｜ parameter>\n\
                       <｜DSML｜ parameter name=\"path\" string=\"true\">src/a.py</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
                       <｜DSML｜ invoke name=\"note\">placeholder</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let mut splitter = ToolCallSplitter::with_markup(Some(&tools), Markup::Dsml);
        let answer = splitter.feed(slipped);
        let (late, calls) = splitter.finish();
        assert_eq!((answer.as_str(), late.as_str(), splitter.dropped), ("Let me read it.", "", 1));
        assert_eq!((calls.len(), calls[0].name.as_str(), calls[0].arguments.as_str()),
                   (1, "read_file", r#"{"limit": 80, "path": "src/a.py"}"#));
        // A slip between two good calls keeps both, numbered in order.
        let good = "<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n";
        let text = format!("\n\n<｜DSML｜ calls>\n{good}<｜DSML｜ invoke name=\"x\">\n<｜DSML｜ parameter name=\"y\" string=\"false\">1</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"y\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n{good}</｜DSML｜ calls>");
        let (_, answer, calls) = split_dsml(&[&text], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len(), calls[1].index), ("", 2, 1));
        // The slip seen next: an invalid escape in an array argument; the call still comes, its value
        // a string.
        let escape = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n<｜DSML｜ parameter name=\"q\" string=\"false\">\
                      [{\"p\": \"\\]\"}]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, answer, calls) = split_dsml(&[escape], false, Some(&tools));
        assert_eq!((answer.as_str(), calls.len(), calls[0].arguments.as_str()), ("", 1, r#"{"q": "[{\"p\": \"\\]\"}]"}"#));
        // Text after the calls' close still makes the whole block text.
        let trailing = format!("\n\n<｜DSML｜ calls>\n{good}</｜DSML｜ calls>\nmore");
        let (_, answer, calls) = split_dsml(&[&trailing], false, Some(&tools));
        assert_eq!((answer, calls.len()), (trailing.clone(), 0));
    }

    #[test]
    fn dsml_parameter_values_may_contain_dsml_tags_and_start_without_blank_line() {
        let tools = create_file();
        let embedded = "fn parser() {\n    let a = \"<｜DSML｜ invoke name=\\\"fake\\\">\";\n    let b = \"</｜DSML｜ parameter>\";\n    let c = \"</｜DSML｜ calls>\";\n}";
        let markup = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"create_file\">\n\
             <｜DSML｜ parameter name=\"path\" string=\"true\">src/reply.rs</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"content\" string=\"true\">{embedded}</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        for prefix in ["", "\n", "\n\n"] {
            let full = format!("{prefix}{markup}");
            let (_, answer, calls) = split_dsml(&[&full], false, Some(&tools));
            assert_eq!((answer.as_str(), calls.len()), ("", 1), "prefix={prefix:?}");
            assert_eq!(calls[0].name, "create_file");
            let parsed = pyjson::parse(&calls[0].arguments).unwrap();
            assert_eq!(parsed.get("path").and_then(Value::as_str), Some("src/reply.rs"));
            assert_eq!(parsed.get("content").and_then(Value::as_str), Some(embedded));
        }
    }

    // The calls as they are written (`ToolCallSplitter::writing`).

    fn create_file() -> Value {
        pyjson::parse(r#"[{"type": "function", "function": {"name": "create_file", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "executable": {"type": "boolean"},
                           "lines": {"type": "array"}}}}}]"#).unwrap()
    }

    /// `deltas` through a splitter that shows the calls being written: the pieces after each delta, the answer text and the
    /// calls at the end.
    fn write_calls(format: Markup, deltas: &[&str], tools: &Value) -> (Vec<Vec<ToolPiece>>, String, Vec<ToolCall>) {
        let mut splitter = ToolCallSplitter::with_markup(Some(tools), format).writing();
        let (mut answer, mut seen) = (String::new(), Vec::new());
        for delta in deltas {
            answer += &splitter.feed(delta);
            seen.push(splitter.take_pieces());
        }
        let (late, calls) = splitter.finish();
        assert!(splitter.take_pieces().is_empty());
        (seen, answer + &late, calls)
    }

    /// What the pieces show of each call: (name, arguments joined). A call's name comes first and alone.
    fn joined(pieces: &[Vec<ToolPiece>]) -> Vec<(String, String)> {
        let mut calls: Vec<(String, String)> = Vec::new();
        for piece in pieces.iter().flatten() {
            if let Some(name) = &piece.name {
                assert_eq!((piece.index, piece.arguments.as_str()), (calls.len(), ""), "a call's name comes first, with no arguments");
                calls.push((name.clone(), String::new()));
            } else {
                assert!(!piece.arguments.is_empty());
                calls.get_mut(piece.index).expect("arguments follow the call's name").1 += &piece.arguments;
            }
        }
        calls
    }

    /// Every way a stream could cut `text` into two deltas, and into single characters.
    fn cuts(text: &str) -> Vec<Vec<&str>> {
        let mut all: Vec<Vec<&str>> = (0..=text.len()).filter(|cut| text.is_char_boundary(*cut)).map(|cut| vec![&text[..cut], &text[cut..]]).collect();
        all.push(text.char_indices().map(|(at, c)| &text[at..at + c.len_utf8()]).collect());
        all
    }

    /// Whatever the stream's cuts, the pieces joined are the call's arguments, to the character, and at every delta a prefix of them.
    fn assert_written(format: Markup, markup: &str, tools: &Value, names: &[&str], answer: &str) -> Vec<ToolCall> {
        let mut last = Vec::new();
        for deltas in cuts(markup) {
            let (seen, text, calls) = write_calls(format, &deltas, tools);
            assert_eq!(text, answer, "{deltas:?}");
            assert_eq!(calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), names, "{deltas:?}");
            for upto in 1..=seen.len() {
                for ((_, shown), call) in joined(&seen[..upto]).iter().zip(&calls) {
                    assert!(call.arguments.starts_with(shown.as_str()), "{shown:?} is no start of {:?}", call.arguments);
                }
            }
            let shown = joined(&seen);
            assert_eq!(shown.len(), calls.len(), "{deltas:?}");
            for ((name, arguments), call) in shown.iter().zip(&calls) {
                assert_eq!((name, arguments), (&call.name, &call.arguments), "{deltas:?}");
            }
            last = calls;
        }
        last
    }

    #[test]
    fn the_pieces_of_a_well_formed_call_make_its_arguments() {
        let tools = create_file();
        let content = "fn main() {\n    println!(\"héllo \\ wörld\");\n}\n\n\ttab </parameter> not a close, nor </param\n";
        let markup = format!("I will write it.\n\n<tool_call>\n<function=create_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n\
                              <parameter=content>\n{content}\n</parameter>\n<parameter=executable>\ntrue\n</parameter>\n\
                              <parameter=lines>\n[1,  2]\n</parameter>\n</function>\n</tool_call>");
        let calls = assert_written(Markup::Qwen, &markup, &tools, &["create_file"], "I will write it.\n\n");
        let arguments = pyjson::parse(&calls[0].arguments).unwrap();
        assert_eq!(arguments.get("content").and_then(Value::as_str), Some(content));
        assert!(calls[0].arguments.ends_with(r#", "executable": true, "lines": [1, 2]}"#), "{}", calls[0].arguments);
    }

    #[test]
    fn two_calls_are_written_in_turn() {
        let tools = create_file();
        let one = "<tool_call>\n<function=create_file>\n<parameter=path>\na.rs\n</parameter>\n<parameter=content>\nfn a() {}\n</parameter>\n</function>\n</tool_call>";
        let two = "<tool_call>\n<function=create_file>\n<parameter=content>\n\n\nb\n</parameter>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, &format!("{one}\n{two}\n"), &tools, &["create_file", "create_file"], "");
        assert_eq!(calls[1].arguments, r#"{"content": "\n\nb", "path": "b.rs"}"#);
        // (a call with no parameters is `{}`)
        let empty = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, empty, &read_file(), &["read_file"], "");
        assert_eq!(calls[0].arguments, "{}");
    }

    /// What is held back at the end of a delta is what could still be a close, and the one newline before it.
    #[test]
    fn what_could_still_be_a_close_is_held_back() {
        let tools = create_file();
        let head = "<tool_call>\n<function=create_file>\n<parameter=path>\nsrc/a.rs\n</parameter>\n<parameter=content>";
        let args = |seen: &[Vec<ToolPiece>], delta: usize| -> String {
            seen[delta].iter().filter(|piece| piece.name.is_none()).map(|piece| piece.arguments.as_str()).collect()
        };
        let first = format!("{head}\nline one\nline two\n</para");
        let (seen, _, calls) = write_calls(Markup::Qwen, &[&first, "meter>\n</function>"], &tools);
        // the name alone, then the arguments: the template's newline after `<parameter=content>` is never sent, nor the one
        // before the close it holds, nor the start of the close
        assert_eq!(seen[0][0], ToolPiece { index: 0, name: Some("create_file".into()), arguments: String::new() });
        assert_eq!(args(&seen, 0), r#"{"path": "src/a.rs", "content": "line one\nline two"#);
        assert_eq!(args(&seen, 1), r#""}"#);
        assert_eq!(calls[0].arguments, r#"{"path": "src/a.rs", "content": "line one\nline two"}"#);
        // the value's own newlines: held until more follows, then sent
        let (seen, _, calls) = write_calls(Markup::Qwen, &[&format!("{head}\nab\n"), "\ncd\n</parameter>", "\n</function>"], &tools);
        assert_eq!(args(&seen, 0), r#"{"path": "src/a.rs", "content": "ab"#);
        assert_eq!(args(&seen, 1), r#"\n\ncd"#);
        assert_eq!(args(&seen, 2), r#""}"#);
        assert_eq!(calls[0].arguments, r#"{"path": "src/a.rs", "content": "ab\n\ncd"}"#);
        // nothing of the value before its first character
        let (seen, ..) = write_calls(Markup::Qwen, &[&format!("{head}\n")], &tools);
        assert_eq!(args(&seen, 0), r#"{"path": "src/a.rs", "content": ""#);
        // the name is shown with the opener, before any parameter
        let (seen, ..) = write_calls(Markup::Qwen, &["Text.\n<tool_call>\n<function=create_f"], &tools);
        assert!(seen[0].is_empty());
        let (seen, ..) = write_calls(Markup::Qwen, &["Text.\n<tool_call>\n<function=create_file>\n<paramet"], &tools);
        assert_eq!(seen[0], [ToolPiece { index: 0, name: Some("create_file".into()), arguments: String::new() },
                             ToolPiece { index: 0, name: None, arguments: "{".into() }]);
    }

    /// A `</parameter>` the markup does not go on from is the value's text, held until the markup shows which it is.
    #[test]
    fn a_close_the_markup_does_not_go_on_from_is_the_values_text() {
        let tools = create_file();
        let head = "<tool_call>\n<function=create_file>\n<parameter=content>\n";
        let tail = "\n</parameter>\n</function>\n</tool_call>";
        // (undecided after the close: nothing of it is sent; text follows, and it is the value's)
        let (seen, _, calls) = write_calls(Markup::Qwen, &[&format!("{head}the </parameter>"), " tag", tail], &tools);
        let shown: Vec<String> = seen.iter().map(|pieces| pieces.iter().filter(|p| p.name.is_none()).map(|p| p.arguments.as_str()).collect()).collect();
        assert_eq!(shown, [r#"{"content": "the "#, "</parameter> tag", r#""}"#]);
        assert_eq!(calls[0].arguments, r#"{"content": "the </parameter> tag"}"#);
        // (a tag that goes on as a parameter's: it was the close)
        let markup = "<tool_call>\n<function=create_file>\n<parameter=content>\nthe </parameter>\n<parameter=path>\np\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, markup, &tools, &["create_file"], "");
        assert_eq!(calls[0].arguments, r#"{"content": "the ", "path": "p"}"#);
        // (a close before other text, however often)
        let markup = "<tool_call>\n<function=create_file>\n<parameter=content>\nx </parameter>  y </parameter>\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, markup, &tools, &["create_file"], "");
        assert_eq!(calls[0].arguments, r#"{"content": "x </parameter>  y </parameter>"}"#);
    }

    #[test]
    fn a_parameter_that_is_not_a_string_is_sent_whole_once_it_ends() {
        let tools = create_file();
        let (seen, _, calls) = write_calls(Markup::Qwen, &[
            "<tool_call>\n<function=create_file>\n<parameter=path>\na\n</parameter>\n<parameter=lines>\n[1,", " 2,\n", "3]\n</param",
            "eter>\n<parameter=executable>\nfalse", "\n</parameter>\n</function>"], &tools);
        let shown: Vec<String> = seen.iter().map(|pieces| pieces.iter().filter(|p| p.name.is_none()).map(|p| p.arguments.as_str()).collect()).collect();
        assert_eq!(shown, [r#"{"path": "a""#, "", "", r#", "lines": [1, 2, 3]"#, r#", "executable": false}"#]);
        assert_eq!(calls[0].arguments, r#"{"path": "a", "lines": [1, 2, 3], "executable": false}"#);
        // a value that is no JSON goes as the string it is, as in the final arguments
        let markup = "<tool_call>\n<function=create_file>\n<parameter=lines>\nnot json\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, markup, &tools, &["create_file"], "");
        assert_eq!(calls[0].arguments, r#"{"lines": "not json"}"#);
        // (a tool the request does not list: every value is read as JSON where it can be)
        let markup = "<tool_call>\n<function=unknown>\n<parameter=a>\n5\n</parameter>\n<parameter=b>\nfive\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, markup, &tools, &["unknown"], "");
        assert_eq!(calls[0].arguments, r#"{"a": 5, "b": "five"}"#);
    }

    /// A boolean parameter written as Python writes it (`True`), or in any other case, is true or false: in the final arguments, as they are
    /// written and in a call read by repairing its markup, as Qwen's own reader takes it. Passed on as the string "True", it held an agent for
    /// minutes: its command meant to go on in the background ran in the foreground until its time ran out. Other text stays the string it is,
    /// and so does `True` where the schema says nothing of a boolean.
    #[test]
    fn a_boolean_parameter_in_any_case_is_a_boolean() {
        let tools = create_file();
        let call = |value: &str| format!("<tool_call>\n<function=create_file>\n<parameter=path>\na\n</parameter>\n<parameter=executable>\n{value}\n</parameter>\n</function>\n</tool_call>");
        for (written, read) in [("True", "true"), ("FALSE", "false"), ("true", "true"), (" False ", "false")] {
            let calls = assert_written(Markup::Qwen, &call(written), &tools, &["create_file"], "");
            assert_eq!(calls[0].arguments, format!(r#"{{"path": "a", "executable": {read}}}"#), "{written:?}");
            let mut splitter = ToolCallSplitter::new(Some(&tools));
            assert_eq!(splitter.feed(&format!("{}\nDone.", call(written))), "");
            let (text, calls) = splitter.finish();
            assert!(splitter.repaired && text == "Done.", "{text:?}");
            assert_eq!(calls[0].arguments, format!(r#"{{"path": "a", "executable": {read}}}"#), "{written:?}");
        }
        let calls = assert_written(Markup::Qwen, &call("yes"), &tools, &["create_file"], "");
        assert_eq!(calls[0].arguments, r#"{"path": "a", "executable": "yes"}"#);
        let markup = "<tool_call>\n<function=create_file>\n<parameter=lines>\nTrue\n</parameter>\n</function>\n</tool_call>";
        let calls = assert_written(Markup::Qwen, markup, &tools, &["create_file"], "");
        assert_eq!(calls[0].arguments, r#"{"lines": "True"}"#);
    }

    /// A block of JSON is a call only once it is whole: nothing is shown before. A slip shows what it showed and changes nothing.
    #[test]
    fn a_json_block_and_a_slip_show_no_call() {
        let tools = read_file();
        let block = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\", \"limit\": 5}}\n</tool_call>";
        let (seen, _, calls) = write_calls(Markup::Qwen, &cuts(block).pop().unwrap(), &tools);
        assert!(seen.iter().all(|pieces| pieces.is_empty()));
        assert_eq!(calls[0].arguments, r#"{"path": "a.rs", "limit": 5}"#);
        // (the call after it still has the place in the final calls it will have)
        let both = format!("{block}\n{CALL}");
        let (seen, _, calls) = write_calls(Markup::Qwen, &[&both], &tools);
        assert_eq!(calls.len(), 2);
        assert_eq!(seen[0][0], ToolPiece { index: 1, name: Some("read_file".into()), arguments: String::new() });
    }

    /// Whatever is shown, the splitter's answer text and calls are what they are without it.
    #[test]
    fn showing_the_calls_changes_nothing_in_the_answer() {
        let tools = read_file();
        let open = "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n";
        let slip = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>";
        let json = "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>";
        let quoted = "<tool_call>\n<function=read_file>\n<parameter=path>\nthe </parameter> tag\n</parameter>\n</function>\n</tool_call>";
        let cases = [
            format!("Text.\n{CALL}\n{CALL}\n"), format!("{CALL}\nI will now read it."), format!("{CALL}\nThen:\n{CALL}"),
            format!("{open}</function>\n"), format!("{open}</tool_call>"), open.to_string(), format!("{slip}\n{CALL}"), slip.to_string(),
            json.to_string(), format!("{json}\n{CALL}"), quoted.to_string(), "<tool_call>\n<function=read_file>\nnot a parameter\n</function>\n</tool_call>".into(),
            "Example: <tool_call><function=read_file>oops</tool_call> done".into(), "Qwen wraps calls in <tool_call> blocks.\n".into(),
            "Text.\n<tool_call>\n<function=read_file>\n<parameter=path>\nhalf of a".to_string(),
        ];
        for text in &cases {
            for cut in [false, true] {
                for deltas in cuts(text) {
                    let run = |writing: bool| {
                        let splitter = ToolCallSplitter::new(Some(&tools));
                        let mut splitter = if writing { splitter.writing() } else { splitter };
                        splitter.cut = cut;
                        let mut answer: String = deltas.iter().map(|delta| splitter.feed(delta)).collect();
                        let (late, calls) = splitter.finish();
                        answer += &late;
                        let calls: Vec<_> = calls.into_iter().map(|call| (call.index, call.name, call.arguments)).collect();
                        (answer, calls, splitter.dropped, splitter.repaired, splitter.unread, splitter.take_pieces().len())
                    };
                    let (shown, plain) = (run(true), run(false));
                    assert_eq!(shown.0, plain.0, "{text:?} {deltas:?}");
                    assert_eq!(shown.1, plain.1, "{text:?} {deltas:?}");
                    assert_eq!((shown.2, shown.3, shown.4, plain.5), (plain.2, plain.3, plain.4, 0), "{text:?} {deltas:?}");
                }
            }
        }
    }

    /// A call is read once as it arrives: a file of 24,000 characters in 6,000 deltas, whole in its pieces.
    #[test]
    fn a_long_call_is_read_as_it_arrives() {
        let tools = create_file();
        let content: String = (0..1000).map(|line| format!("    let value_{line} = \"text\\n\"; // </p>\n")).collect();
        assert!(content.len() > 24_000);
        let markup = format!("<tool_call>\n<function=create_file>\n<parameter=path>\nbig.rs\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>");
        let deltas = cuts(&markup).pop().unwrap();
        let deltas: Vec<String> = deltas.chunks(4).map(|chars| chars.concat()).collect();
        let deltas: Vec<&str> = deltas.iter().map(String::as_str).collect();
        let (seen, _, calls) = write_calls(Markup::Qwen, &deltas, &tools);
        assert_eq!(joined(&seen)[0].1, calls[0].arguments);
        // (the value arrives as it is written: most deltas carry a piece)
        assert!(seen.iter().filter(|pieces| !pieces.is_empty()).count() > deltas.len() * 3 / 4);
    }

    #[test]
    fn dsml_calls_are_written_too() {
        let tools = create_file();
        let markup = "Looking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ns::create_file\">\n\
                      <｜DSML｜ parameter name=\"path\" string=\"true\">a \"b\"\nc</｜DSML｜ parameter>\n\
                      <｜DSML｜ parameter name=\"lines\" string=\"false\">[1, 2]</｜DSML｜ parameter>\n\
                      <｜DSML｜ parameter name=\"content\" string=\"true\">fn main() {}\n\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
                      <｜DSML｜ invoke name=\"now\">\n\n</｜DSML｜ invoke>\n\
                      <｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"x\" string=\"false\">oops</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n\
                      </｜DSML｜ calls>";
        let calls = assert_written(Markup::Dsml, markup, &tools, &["create_file", "now", "f"], "Looking.");
        assert_eq!(calls[0].arguments, "{\"path\": \"a \\\"b\\\"\\nc\", \"lines\": [1, 2], \"content\": \"fn main() {}\\n\\n\"}");
        assert_eq!((calls[0].namespace.as_deref(), calls[1].arguments.as_str(), calls[2].arguments.as_str()), (Some("ns"), "{}", r#"{"x": "oops"}"#));
    }

    #[test]
    fn nothing_is_shown_without_asking() {
        let tools = read_file();
        let mut splitter = ToolCallSplitter::new(Some(&tools));
        assert_eq!(splitter.feed(&format!("Let me look.\n\n{CALL}")), "Let me look.\n\n");
        assert!(splitter.take_pieces().is_empty());
        // (and none for text that holds no tools)
        let mut splitter = ToolCallSplitter::new(None).writing();
        assert_eq!(splitter.feed(CALL), CALL);
        assert!(splitter.take_pieces().is_empty());
    }

    #[test]
    fn stop_strings_end_the_text_across_deltas() {
        let mut stop = StopMatcher::new(&["END".into(), "</x>".into()]);
        assert_eq!(stop.feed("abc E"), "abc ");
        assert_eq!(stop.feed("N"), "");
        assert_eq!(stop.feed("Dmore"), "");
        assert!(stop.stopped && stop.finish().is_empty());
        let mut stop = StopMatcher::new(&["END".into()]);
        assert_eq!(stop.feed("hello E"), "hello ");
        assert_eq!(stop.finish(), "E");
    }
}

/// Inkling-2-Mini's reply ([`Markup::Inkling`]) as reasoning, answer and tool calls. The reply is segments, each opened by a content
/// token and closed by `<|end_message|>`: `<|content_thinking|>` (reasoning), `<|content_text|>` (the answer, as are
/// `<|content_invoke_tool_text|>` and `<|content_tool_error|>`: the reference's response_template reads them so), and a tool call's
/// `<|content_invoke_tool_json|>`, whose JSON is `{"name": …, "args": {…}}` and whose segment header (after `<|message_model|>`) names the
/// tool. `<|message_model|>` starts a later segment, `<|content_model_end_sampling|>` ends the reply. A marker split across pieces of the
/// text waits for its end.
pub struct InklingSplitter {
    carry: String,
    state: InklingSegment,
    header: String,
    call: String,
    calls: Vec<ToolCall>,
    /// Calls whose JSON did not parse (released as text).
    pub dropped: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum InklingSegment {
    Header,
    Thinking,
    Text,
    Call,
    Done,
}

impl Default for InklingSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl InklingSplitter {
    pub fn new() -> InklingSplitter {
        InklingSplitter { carry: String::new(), state: InklingSegment::Header, header: String::new(), call: String::new(), calls: Vec::new(),
                          dropped: 0 }
    }

    /// The answer and the reasoning in `text` (the reply's next piece).
    pub fn feed(&mut self, text: &str) -> (String, String) {
        self.carry.push_str(text);
        let (mut content, mut thought) = (String::new(), String::new());
        loop {
            let Some(at) = self.carry.find("<|") else {
                // (a "<" at the end may begin a marker)
                let keep = usize::from(self.carry.ends_with('<'));
                let all: String = self.carry.drain(..self.carry.len() - keep).collect();
                self.text(&all, &mut content, &mut thought);
                break;
            };
            let before = self.carry[..at].to_string();
            self.text(&before, &mut content, &mut thought);
            self.carry.drain(..at);
            // (a marker is "<|", lowercase letters, digits and underscores, "|>": anything else after the "<|" is the text's own)
            let name = self.carry[2..].bytes().take_while(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_').count();
            let rest = &self.carry[2 + name..];
            if rest.starts_with("|>") && name > 0 {
                let marker = self.carry[..2 + name + 2].to_string();
                self.carry.drain(..2 + name + 2);
                self.marker(&marker, &mut content, &mut thought);
            } else if (rest.is_empty() || rest == "|") && name < 48 {
                // (a marker still being written)
                break;
            } else {
                let head = self.carry[..2].to_string();
                self.carry.drain(..2);
                self.text(&head, &mut content, &mut thought);
            }
        }
        (content, thought)
    }

    fn text(&mut self, text: &str, content: &mut String, thought: &mut String) {
        match self.state {
            InklingSegment::Header => self.header.push_str(text),
            InklingSegment::Thinking => thought.push_str(text),
            InklingSegment::Text => content.push_str(text),
            InklingSegment::Call => self.call.push_str(text),
            InklingSegment::Done => {}
        }
    }

    fn marker(&mut self, marker: &str, content: &mut String, thought: &mut String) {
        match marker {
            "<|content_thinking|>" => self.state = InklingSegment::Thinking,
            "<|content_text|>" | "<|content_invoke_tool_text|>" | "<|content_tool_error|>" => self.state = InklingSegment::Text,
            "<|content_invoke_tool_json|>" => {
                self.state = InklingSegment::Call;
                self.call.clear();
            }
            "<|end_message|>" => {
                if self.state == InklingSegment::Call {
                    self.close_call(content);
                }
                self.state = InklingSegment::Header;
                self.header.clear();
            }
            "<|message_model|>" => {
                self.state = InklingSegment::Header;
                self.header.clear();
            }
            "<|content_model_end_sampling|>" => self.state = InklingSegment::Done,
            other => self.text(other, content, thought),
        }
    }

    fn close_call(&mut self, content: &mut String) {
        let json = std::mem::take(&mut self.call);
        let parsed = crate::pyjson::parse(json.trim()).ok();
        let name = parsed.as_ref().and_then(|value| value.get("name")).and_then(|name| name.as_str().map(str::to_string))
            .unwrap_or_else(|| self.header.trim().to_string());
        let arguments = parsed.as_ref().and_then(|value| value.get("args")).map(crate::pyjson::dumps);
        match arguments {
            Some(arguments) if !name.is_empty() => {
                self.calls.push(ToolCall { index: self.calls.len(), id: format!("call_{}", random_hex(24)), name, arguments, namespace: None });
            }
            _ => {
                self.dropped += 1;
                content.push_str(&json);
            }
        }
    }

    /// The text still held (a marker never finished) and the calls, once the reply has ended.
    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let (mut content, mut thought) = (String::new(), String::new());
        let held = std::mem::take(&mut self.carry);
        self.text(&held, &mut content, &mut thought);
        if self.state == InklingSegment::Call && !self.call.is_empty() {
            self.close_call(&mut content);
        }
        (content, thought, std::mem::take(&mut self.calls))
    }
}

/// NemoChonk's reply ([`Markup::NemoChonk`]) as reasoning, answer and tool calls:
/// `[THINK]`…`[/THINK]` reasoning, verbatim answer text, and one or more
/// `[TOOL_CALLS]NAME[ARGS]{json}` (with optional `[CALL_ID]id` before `[ARGS]`).
pub struct NemoChonkSplitter {
    carry: String,
    state: NemoChonkSegment,
    call_name: String,
    call_id: String,
    call_args: String,
    calls: Vec<ToolCall>,
    writing: bool,
    started: usize,
    call_open: bool,
    pieces: Vec<ToolPiece>,
    /// Calls whose JSON did not parse (released as text).
    pub dropped: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum NemoChonkSegment {
    Answer,
    Thinking,
    CallName,
    CallId,
    CallArgs,
}

impl Default for NemoChonkSplitter {
    fn default() -> Self {
        Self::new()
    }
}

/// NemoChonk control tokens resolved by token ID in the worker so literal `[THINK]` or
/// `[TOOL_CALLS]` text in ordinary prose or code can never trigger false segment transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoControl {
    ThinkOpen,
    ThinkClose,
    ToolCalls,
    CallId,
    Args,
}

impl NemoChonkSplitter {
    const TAGS: [&'static str; 5] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]"];

    pub fn new() -> NemoChonkSplitter {
        NemoChonkSplitter {
            carry: String::new(),
            state: NemoChonkSegment::Answer,
            call_name: String::new(),
            call_id: String::new(),
            call_args: String::new(),
            calls: Vec::new(),
            writing: false,
            started: 0,
            call_open: false,
            pieces: Vec::new(),
            dropped: 0,
        }
    }

    /// Emit in-progress tool-call pieces (`straydog.tool_writing`) as `[ARGS]` and JSON text arrive.
    pub fn writing(mut self) -> Self {
        self.writing = true;
        self
    }

    /// Pieces of tool calls produced since the last call.
    pub fn take_pieces(&mut self) -> Vec<ToolPiece> {
        std::mem::take(&mut self.pieces)
    }

    /// Feed ordinary decoded text directly into the current segment without scanning for tag strings.
    pub fn feed_text(&mut self, text: &str) -> (String, String) {
        let (mut content, mut thought) = (String::new(), String::new());
        self.push_text(text, &mut content, &mut thought);
        (content, thought)
    }

    /// Apply a control token transition identified by exact Tekken control token ID.
    pub fn control(&mut self, ctrl: NemoControl) -> (String, String) {
        let (mut content, mut thought) = (String::new(), String::new());
        let tag = match ctrl {
            NemoControl::ThinkOpen => "[THINK]",
            NemoControl::ThinkClose => "[/THINK]",
            NemoControl::ToolCalls => "[TOOL_CALLS]",
            NemoControl::CallId => "[CALL_ID]",
            NemoControl::Args => "[ARGS]",
        };
        self.handle_tag(tag, &mut content, &mut thought);
        (content, thought)
    }

    pub fn feed(&mut self, text: &str) -> (String, String) {
        self.carry.push_str(text);
        let (mut content, mut thought) = (String::new(), String::new());
        loop {
            let next_tag = Self::TAGS.iter().filter_map(|&tag| self.carry.find(tag).map(|at| (at, tag))).min_by_key(|&(at, _)| at);
            match next_tag {
                Some((at, tag)) => {
                    let before = self.carry[..at].to_string();
                    self.push_text(&before, &mut content, &mut thought);
                    self.carry.drain(..at + tag.len());
                    self.handle_tag(tag, &mut content, &mut thought);
                }
                None => {
                    let keep = Self::TAGS.iter().map(|tag| split_tail(&self.carry, tag)).max().unwrap_or(0);
                    let emit_len = self.carry.len() - keep;
                    if emit_len > 0 {
                        let ready: String = self.carry.drain(..emit_len).collect();
                        self.push_text(&ready, &mut content, &mut thought);
                    }
                    break;
                }
            }
        }
        (content, thought)
    }

    fn push_text(&mut self, text: &str, content: &mut String, thought: &mut String) {
        if text.is_empty() {
            return;
        }
        match self.state {
            NemoChonkSegment::Answer => content.push_str(text),
            NemoChonkSegment::Thinking => thought.push_str(text),
            NemoChonkSegment::CallName => self.call_name.push_str(text),
            NemoChonkSegment::CallId => self.call_id.push_str(text),
            NemoChonkSegment::CallArgs => {
                self.call_args.push_str(text);
                if self.writing && self.call_open {
                    let index = self.started - 1;
                    match self.pieces.last_mut() {
                        Some(last) if last.index == index && last.name.is_none() => last.arguments.push_str(text),
                        _ => self.pieces.push(ToolPiece { index, name: None, arguments: text.to_string() }),
                    }
                }
            }
        }
    }

    fn handle_tag(&mut self, tag: &str, content: &mut String, thought: &mut String) {
        match tag {
            "[THINK]" => {
                if self.state == NemoChonkSegment::CallArgs {
                    self.close_call(content);
                }
                self.state = NemoChonkSegment::Thinking;
            }
            "[/THINK]" => {
                if self.state == NemoChonkSegment::Thinking {
                    self.state = NemoChonkSegment::Answer;
                }
            }
            "[TOOL_CALLS]" => {
                if self.state == NemoChonkSegment::CallArgs {
                    self.close_call(content);
                }
                self.call_name.clear();
                self.call_id.clear();
                self.call_args.clear();
                self.state = NemoChonkSegment::CallName;
            }
            "[CALL_ID]" => {
                if self.state == NemoChonkSegment::CallName {
                    self.state = NemoChonkSegment::CallId;
                } else {
                    self.push_text(tag, content, thought);
                }
            }
            "[ARGS]" => {
                if matches!(self.state, NemoChonkSegment::CallName | NemoChonkSegment::CallId) {
                    self.state = NemoChonkSegment::CallArgs;
                    if self.writing {
                        let name = self.call_name.trim();
                        if !name.is_empty() {
                            self.pieces.push(ToolPiece {
                                index: self.started,
                                name: Some(name.to_string()),
                                arguments: String::new(),
                            });
                            self.started += 1;
                            self.call_open = true;
                        }
                    }
                } else {
                    self.push_text(tag, content, thought);
                }
            }
            _ => self.push_text(tag, content, thought),
        }
    }

    fn close_call(&mut self, content: &mut String) {
        self.call_open = false;
        let name = std::mem::take(&mut self.call_name).trim().to_string();
        let raw_id = std::mem::take(&mut self.call_id).trim().to_string();
        let raw_args = std::mem::take(&mut self.call_args);
        let trimmed = raw_args.trim();
        let parsed = if trimmed.is_empty() {
            Some(crate::pyjson::Value::Object(Vec::new()))
        } else {
            crate::pyjson::parse(trimmed).ok()
        };
        match parsed {
            Some(value) if !name.is_empty() => {
                let id = if raw_id.is_empty() { format!("call_{}", random_hex(24)) } else { raw_id };
                self.calls.push(ToolCall {
                    index: self.calls.len(),
                    id,
                    name,
                    arguments: crate::pyjson::dumps(&value),
                    namespace: None,
                });
            }
            _ => {
                self.dropped += 1;
                content.push_str(&raw_args);
            }
        }
    }

    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let (mut content, mut thought) = (String::new(), String::new());
        let held = std::mem::take(&mut self.carry);
        self.push_text(&held, &mut content, &mut thought);
        if self.state == NemoChonkSegment::CallArgs {
            self.close_call(&mut content);
        } else if matches!(self.state, NemoChonkSegment::CallName | NemoChonkSegment::CallId) {
            if !self.call_name.is_empty() {
                self.dropped += 1;
                content.push_str(&std::mem::take(&mut self.call_name));
            }
        }
        (content, thought, std::mem::take(&mut self.calls))
    }
}

#[cfg(test)]
mod nemochonk_tests {
    use super::*;

    fn split_in_pieces(text: &str, size: usize) -> (String, String, Vec<ToolCall>) {
        let mut splitter = NemoChonkSplitter::new();
        let (mut content, mut thought) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(size) {
            let (c, t) = splitter.feed(&piece.iter().collect::<String>());
            content.push_str(&c);
            thought.push_str(&t);
        }
        let (c, t, calls) = splitter.finish();
        content.push_str(&c);
        thought.push_str(&t);
        (content, thought, calls)
    }

    #[test]
    fn splits_thinking_answer_and_multiple_tool_calls_across_arbitrary_chunks() {
        let sample = "[THINK]plan step 1[/THINK]Checking files.[TOOL_CALLS]read_file[ARGS]{\"path\":\"a.rs\"}[TOOL_CALLS]run_cmd[CALL_ID]cid_42[ARGS]{\"cmd\":\"ls\"}";
        for size in [1, 2, 3, 7, 19, sample.len()] {
            let (content, thought, calls) = split_in_pieces(sample, size);
            assert_eq!(thought, "plan step 1", "size {size}");
            assert_eq!(content, "Checking files.", "size {size}");
            assert_eq!(calls.len(), 2, "size {size}");
            assert_eq!(calls[0].name, "read_file");
            assert_eq!(calls[0].arguments, "{\"path\": \"a.rs\"}");
            assert_eq!(calls[1].name, "run_cmd");
            assert_eq!(calls[1].id, "cid_42");
            assert_eq!(calls[1].arguments, "{\"cmd\": \"ls\"}");
        }
    }

    #[test]
    fn nemochonk_streams_tool_writing_pieces_on_args_and_text() {
        let mut s = NemoChonkSplitter::new().writing();
        let mut pieces = Vec::new();
        let _ = s.control(NemoControl::ThinkOpen);
        let _ = s.feed_text("plan");
        let _ = s.control(NemoControl::ThinkClose);
        let (c, _) = s.feed_text("Opening file.");
        assert_eq!(c, "Opening file.");
        assert!(s.take_pieces().is_empty());

        let _ = s.control(NemoControl::ToolCalls);
        let _ = s.feed_text("create_file");
        let _ = s.control(NemoControl::CallId);
        let _ = s.feed_text("cid_1");
        assert!(s.take_pieces().is_empty());

        let _ = s.control(NemoControl::Args);
        let opened = s.take_pieces();
        assert_eq!(opened, [ToolPiece { index: 0, name: Some("create_file".into()), arguments: String::new() }]);
        pieces.extend(opened);

        for chunk in ["{\"path\":\"a.html\",", "\"content\":\"hello\"}"] {
            let _ = s.feed_text(chunk);
            pieces.extend(s.take_pieces());
        }
        let (_, _, calls) = s.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "create_file");
        let joined: String = pieces.iter().filter(|p| p.index == 0).map(|p| p.arguments.as_str()).collect();
        assert_eq!(joined, "{\"path\":\"a.html\",\"content\":\"hello\"}");
    }

    #[test]
    fn literal_tags_in_text_do_not_trigger_control_transitions() {
        let mut s = NemoChonkSplitter::new();
        let (mut content, mut thought) = (String::new(), String::new());
        let mut push = |(c, t): (String, String)| {
            content.push_str(&c);
            thought.push_str(&t);
        };
        push(s.control(NemoControl::ThinkOpen));
        push(s.feed_text("Docs mention [/THINK] and [TOOL_CALLS] literally."));
        push(s.control(NemoControl::ThinkClose));
        push(s.feed_text("Use [THINK] and [TOOL_CALLS]fn[ARGS]{} in Mistral format."));
        push(s.control(NemoControl::ToolCalls));
        push(s.feed_text("write_doc"));
        push(s.control(NemoControl::Args));
        push(s.feed_text(r#"{"body":"example [THINK]x[/THINK] [TOOL_CALLS]y"}"#));
        let (c, t, calls) = s.finish();
        content.push_str(&c);
        thought.push_str(&t);
        assert_eq!(thought, "Docs mention [/THINK] and [TOOL_CALLS] literally.");
        assert_eq!(content, "Use [THINK] and [TOOL_CALLS]fn[ARGS]{} in Mistral format.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_doc");
        assert_eq!(calls[0].arguments, r#"{"body": "example [THINK]x[/THINK] [TOOL_CALLS]y"}"#);
    }
}

#[cfg(test)]
mod inkling_tests {
    use super::*;

    fn split_in_pieces(text: &str, size: usize) -> (String, String, Vec<ToolCall>) {
        let mut splitter = InklingSplitter::new();
        let (mut content, mut thought) = (String::new(), String::new());
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(size) {
            let (c, t) = splitter.feed(&piece.iter().collect::<String>());
            content.push_str(&c);
            thought.push_str(&t);
        }
        let (c, t, calls) = splitter.finish();
        content.push_str(&c);
        thought.push_str(&t);
        (content, thought, calls)
    }

    /// Decides: Inkling-2-Mini's segments come apart as reasoning, answer and calls however the text arrives, a marker split across
    /// its pieces included.
    #[test]
    fn inkling_segments_split_into_reasoning_answer_and_calls() {
        let text = "<|message_model|><|content_thinking|>Need the tool.<|end_message|><|message_model|><|content_text|>Checking.<|end_message|>\
<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>\
<|content_model_end_sampling|>";
        for size in [1, 3, 7, 1000] {
            let (content, thought, calls) = split_in_pieces(text, size);
            assert_eq!((thought.as_str(), content.as_str()), ("Need the tool.", "Checking."), "pieces of {size}");
            assert_eq!(calls.len(), 1);
            assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("get_weather", "{\"city\": \"Tokyo\"}"));
        }
    }

    /// Decides: the segments the reference reads as answer text besides `<|content_text|>` (a text tool invocation, a tool error) are the
    /// answer's, not dropped with the segment's header.
    #[test]
    fn inkling_text_invocations_and_tool_errors_are_answer_text() {
        let text = "<|message_model|>shell<|content_invoke_tool_text|>ls -la<|end_message|><|message_model|><|content_tool_error|>no such tool\
<|end_message|><|content_model_end_sampling|>";
        for size in [1, 4, 1000] {
            let (content, thought, calls) = split_in_pieces(text, size);
            assert_eq!((content.as_str(), thought.as_str(), calls.len()), ("ls -lano such tool", "", 0), "pieces of {size}");
        }
    }

    /// Decides: a "<|" of the answer itself stays the answer's, and the marker after it still ends the segment.
    #[test]
    fn inkling_text_keeps_its_own_angle_bars() {
        let text = "<|message_model|><|content_text|>a <| b |> c<|end_message|><|content_model_end_sampling|>";
        for size in [1, 2, 1000] {
            let (content, thought, calls) = split_in_pieces(text, size);
            assert_eq!((content.as_str(), thought.as_str(), calls.len()), ("a <| b |> c", "", 0), "pieces of {size}");
        }
    }

    /// Decides: Qwen4's repair path accepts inline `<tool_call>` tags without requiring a leading newline.
    #[test]
    fn qwen4_repair_recovers_inline_tool_calls() {
        let tools = crate::pyjson::parse(r#"[{"type": "function", "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}}]"#).unwrap();
        let mut splitter = ToolCallSplitter::with_markup(Some(&tools), Markup::Qwen4);
        // Inline `<tool_call>` after prose and back-to-back `</tool_call><tool_call>` with an unclosed trailing call triggers repair().
        let text = "Checking.<tool_call><function=read><parameter=path>a.rs</parameter></function></tool_call><tool_call><function=read><parameter=path>b.rs</parameter></function>";
        let _ = splitter.feed(text);
        let (late, calls) = splitter.finish();
        assert_eq!(calls.len(), 2, "expected both inline calls recovered, late={late:?}");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, "{\"path\": \"a.rs\"}");
        assert_eq!(calls[1].name, "read");
        assert_eq!(calls[1].arguments, "{\"path\": \"b.rs\"}");
        assert!(!late.contains("<tool_call>"), "raw markup leaked: {late:?}");
    }
}

/// Control-token events for [`MuseGlimmerSplitter`] (dispatched by exact token ID so literal
/// `<|start|>` / `<|message|>` / `<atem:function_calls>` in ordinary text never trigger splits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseControl {
    Start,
    Message,
    Eom,
    Eot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MuseSegment {
    /// Reading header text after `<|start|>` (e.g. `assistant to=self`) until `<|message|>`.
    Header,
    /// Between `<|eom|>` and the next `<|start|>`.
    Between,
    /// `to=self` private reasoning.
    Thinking,
    /// `to=user` or `to=commentary` user-visible answer.
    Answer,
    /// `to=<tool_name>` ATEM XML tool invocation.
    Call,
    /// After `<|eot|>`.
    Done,
}

/// Splits Muse-Glimmer's recipient-routed reply segments (`to=self`, `to=user`, `to=commentary`,
/// `to=<tool>`) into reasoning, answer content, and OpenAI-structured [`ToolCall`]s.
pub struct MuseGlimmerSplitter {
    parameters: Vec<(String, Kinds)>,
    carry: String,
    state: MuseSegment,
    header: String,
    call_recipient: String,
    call_body: String,
    calls: Vec<ToolCall>,
    writer: Option<AtemWriter>,
    pub dropped: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtemPart {
    Invoke,
    Body,
    Text,
    Whole,
    Skip,
}

/// Streams ATEM XML tool calls (`<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>`)
/// into JSON [`ToolPiece`]s as tokens arrive, matching [`MuseGlimmerSplitter::close_call`].
struct AtemWriter {
    part: AtemPart,
    pending: String,
    started: usize,
    parameters: usize,
    tool: String,
    param_name: String,
    key: String,
    checked: usize,
    pieces: Vec<ToolPiece>,
}

impl AtemWriter {
    fn new() -> Self {
        Self {
            part: AtemPart::Invoke,
            pending: String::new(),
            started: 0,
            parameters: 0,
            tool: String::new(),
            param_name: String::new(),
            key: String::new(),
            checked: 0,
            pieces: Vec::new(),
        }
    }

    fn reset_segment(&mut self) {
        self.part = AtemPart::Invoke;
        self.pending.clear();
        self.parameters = 0;
        self.tool.clear();
        self.param_name.clear();
        self.key.clear();
        self.checked = 0;
    }

    fn show(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let index = self.started - 1;
        match self.pieces.last_mut() {
            Some(last) if last.index == index && last.name.is_none() => last.arguments.push_str(text),
            _ => self.pieces.push(ToolPiece { index, name: None, arguments: text.to_string() }),
        }
    }

    fn open(&mut self, name: &str) {
        self.pieces.push(ToolPiece { index: self.started, name: Some(name.to_string()), arguments: String::new() });
        self.started += 1;
        self.parameters = 0;
        self.tool = name.to_string();
        self.show("{");
    }

    fn feed(&mut self, text: &str, tools: &[(String, Kinds)], recipient: &str) {
        self.pending.push_str(text);
        while self.step(tools, recipient) {}
    }

    fn step(&mut self, tools: &[(String, Kinds)], recipient: &str) -> bool {
        match self.part {
            AtemPart::Invoke => self.invoke(recipient),
            AtemPart::Body => self.body(tools),
            AtemPart::Text => self.text(),
            AtemPart::Whole => self.whole(tools),
            AtemPart::Skip => self.skip(),
        }
    }

    fn invoke(&mut self, recipient: &str) -> bool {
        const OPEN: &str = "<atem:invoke";
        let Some(at) = self.pending.find(OPEN) else {
            let keep = split_tail(&self.pending, OPEN);
            let drop = self.pending.len() - keep;
            self.pending.drain(..drop);
            return false;
        };
        self.pending.drain(..at);
        let after = &self.pending[OPEN.len()..];
        let Some(end) = after.find('>') else {
            if after.len() > 4096 {
                self.pending.drain(..OPEN.len());
                self.part = AtemPart::Skip;
                return true;
            }
            return false;
        };
        let attrs = &after[..end];
        let name = python_strip_start(attrs)
            .strip_prefix("name=\"")
            .and_then(|s| s.strip_suffix('"'))
            .map(unescape_xml_attr);
        self.pending.drain(..OPEN.len() + end + 1);
        match name {
            Some(parsed) => {
                let final_name = if parsed.is_empty() { recipient.to_string() } else { parsed };
                if final_name.is_empty() {
                    self.part = AtemPart::Skip;
                } else {
                    self.open(&final_name);
                    self.part = AtemPart::Body;
                }
            }
            None => self.part = AtemPart::Skip,
        }
        true
    }

    fn body(&mut self, tools: &[(String, Kinds)]) -> bool {
        const END: &str = "</atem:invoke>";
        const PARAM: &str = "<atem:parameter";
        let rest = python_strip_start(&self.pending);
        let skipped = self.pending.len() - rest.len();
        if rest.starts_with(END) {
            self.pending.drain(..skipped + END.len());
            self.show("}");
            self.part = AtemPart::Invoke;
            return true;
        }
        let Some(after) = rest.strip_prefix(PARAM) else {
            if rest.is_empty() || END.starts_with(rest) || PARAM.starts_with(rest) {
                self.pending.drain(..skipped);
                return false;
            }
            self.part = AtemPart::Skip;
            return true;
        };
        let Some(stop) = after.find('>') else {
            if after.len() > 4096 {
                self.part = AtemPart::Skip;
                return true;
            }
            self.pending.drain(..skipped);
            return false;
        };
        let attrs = &after[..stop];
        let Some(key) = python_strip_start(attrs)
            .strip_prefix("name=\"")
            .and_then(|s| s.strip_suffix('"'))
            .map(unescape_xml_attr)
        else {
            self.part = AtemPart::Skip;
            return true;
        };
        let kinds = tools.iter().find(|(n, _)| n == &self.tool).map(|(_, k)| k);
        let is_string = kinds.is_some_and(|k| k.string(&key));
        self.key = format!("{}{}: ", if self.parameters > 0 { ", " } else { "" }, pyjson::dumps(&Value::Str(key.clone())));
        self.param_name = key;
        self.pending.drain(..skipped + PARAM.len() + stop + 1);
        self.parameters += 1;
        self.checked = 0;
        if is_string {
            let key = std::mem::take(&mut self.key);
            self.show(&format!("{key}\""));
            self.part = AtemPart::Text;
        } else {
            self.part = AtemPart::Whole;
        }
        true
    }

    fn text(&mut self) -> bool {
        const CLOSE: &str = "</atem:parameter>";
        if let Some(at) = self.pending.find(CLOSE) {
            let shown = escaped(&self.pending[..at]);
            self.pending.drain(..at + CLOSE.len());
            self.show(&(shown + "\""));
            self.part = AtemPart::Body;
            return true;
        }
        let sure = self.pending.len() - split_tail(&self.pending, CLOSE);
        if sure > 0 {
            let text = escaped(&self.pending[..sure]);
            self.pending.drain(..sure);
            self.show(&text);
        }
        false
    }

    fn whole(&mut self, tools: &[(String, Kinds)]) -> bool {
        const CLOSE: &str = "</atem:parameter>";
        if let Some(rel) = self.pending[self.checked..].find(CLOSE) {
            let value_end = self.checked + rel;
            let raw = &self.pending[..value_end];
            let kinds = tools.iter().find(|(n, _)| n == &self.tool).map(|(_, k)| k);
            let parsed = qwen_value(raw, kinds, &self.param_name);
            let shown = pyjson::dumps(&parsed);
            self.pending.drain(..value_end + CLOSE.len());
            let key = std::mem::take(&mut self.key);
            self.show(&(key + &shown));
            self.part = AtemPart::Body;
            return true;
        }
        self.checked = self.pending.len() - split_tail(&self.pending, CLOSE);
        false
    }

    fn skip(&mut self) -> bool {
        const END: &str = "</atem:invoke>";
        if let Some(at) = self.pending.find(END) {
            self.pending.drain(..at + END.len());
            self.part = AtemPart::Invoke;
            return true;
        }
        let keep = split_tail(&self.pending, END);
        let drop = self.pending.len() - keep;
        self.pending.drain(..drop);
        false
    }
}

static ATEM_INVOKE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>"#).unwrap());
static ATEM_PARAM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>"#).unwrap());

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

impl MuseGlimmerSplitter {
    const TAGS: [&'static str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];

    pub fn new(tools: Option<&Value>) -> Self {
        let mut parameters = Vec::new();
        if let Some(Value::Array(list)) = tools {
            for tool in list {
                let Some(function @ Value::Object(_)) = tool.get("function") else { continue };
                let Some(name) = function.get("name").and_then(Value::as_str) else { continue };
                let mut kinds = Kinds::default();
                if let Some(Value::Object(props)) = function.get("parameters").and_then(|p| p.get("properties")) {
                    for (key, schema) in props {
                        if is_string_schema(Some(schema)) {
                            kinds.strings.push(key.clone());
                        } else if is_boolean_schema(schema) {
                            kinds.booleans.push(key.clone());
                        }
                    }
                }
                parameters.push((name.to_string(), kinds));
            }
        }
        Self {
            parameters,
            carry: String::new(),
            // Prompt ends with `<|start|>assistant`, so generation starts directly in the header!
            state: MuseSegment::Header,
            header: String::new(),
            call_recipient: String::new(),
            call_body: String::new(),
            calls: Vec::new(),
            writer: None,
            dropped: 0,
        }
    }

    /// Emit in-progress tool-call pieces (`straydog.tool_writing`) as ATEM XML arrives.
    pub fn writing(mut self) -> Self {
        self.writer = Some(AtemWriter::new());
        self
    }

    /// Pieces of tool calls produced since the last call.
    pub fn take_pieces(&mut self) -> Vec<ToolPiece> {
        self.writer.as_mut().map_or_else(Vec::new, |w| std::mem::take(&mut w.pieces))
    }

    pub fn in_call(&self) -> bool {
        self.state == MuseSegment::Call
    }

    /// Feed plain (non-control) decoded text verbatim into the active segment.
    pub fn feed_text(&mut self, text: &str) -> (String, String) {
        let (mut content, mut thought) = (String::new(), String::new());
        self.push_text(text, &mut content, &mut thought);
        (content, thought)
    }

    /// Handle an exact Muse-Glimmer control token (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`).
    pub fn control(&mut self, ctrl: MuseControl) -> (String, String) {
        let (mut content, thought) = (String::new(), String::new());
        match ctrl {
            MuseControl::Start => {
                if self.state == MuseSegment::Call {
                    self.close_call(&mut content);
                }
                self.header.clear();
                self.state = MuseSegment::Header;
            }
            MuseControl::Message => {
                if self.state == MuseSegment::Call {
                    self.close_call(&mut content);
                }
                let hdr = std::mem::take(&mut self.header);
                let recipient = hdr
                    .find("to=")
                    .map(|at| hdr[at + 3..].trim())
                    .unwrap_or("");
                match recipient {
                    "self" => self.state = MuseSegment::Thinking,
                    "user" | "commentary" | "" => self.state = MuseSegment::Answer,
                    other => {
                        self.call_recipient = other.to_string();
                        self.call_body.clear();
                        if let Some(writer) = self.writer.as_mut() {
                            writer.reset_segment();
                        }
                        self.state = MuseSegment::Call;
                    }
                }
            }
            MuseControl::Eom => {
                if self.state == MuseSegment::Call {
                    self.close_call(&mut content);
                }
                self.header.clear();
                self.state = MuseSegment::Between;
            }
            MuseControl::Eot => {
                if self.state == MuseSegment::Call {
                    self.close_call(&mut content);
                }
                self.header.clear();
                self.state = MuseSegment::Done;
            }
        }
        (content, thought)
    }

    /// Text-based fallback splitter (useful for offline tests and non-control-event streams).
    pub fn feed(&mut self, text: &str) -> (String, String) {
        self.carry.push_str(text);
        let (mut content, mut thought) = (String::new(), String::new());
        loop {
            let next_tag = Self::TAGS.iter().filter_map(|&tag| self.carry.find(tag).map(|at| (at, tag))).min_by_key(|&(at, _)| at);
            match next_tag {
                Some((at, tag)) => {
                    let before = self.carry[..at].to_string();
                    self.push_text(&before, &mut content, &mut thought);
                    self.carry.drain(..at + tag.len());
                    let ctrl = match tag {
                        "<|start|>" => MuseControl::Start,
                        "<|message|>" => MuseControl::Message,
                        "<|eom|>" => MuseControl::Eom,
                        _ => MuseControl::Eot,
                    };
                    let (c, t) = self.control(ctrl);
                    content.push_str(&c);
                    thought.push_str(&t);
                }
                None => {
                    let keep = Self::TAGS.iter().map(|tag| split_tail(&self.carry, tag)).max().unwrap_or(0);
                    let emit_len = self.carry.len() - keep;
                    if emit_len > 0 {
                        let ready: String = self.carry.drain(..emit_len).collect();
                        self.push_text(&ready, &mut content, &mut thought);
                    }
                    break;
                }
            }
        }
        (content, thought)
    }

    fn push_text(&mut self, text: &str, content: &mut String, thought: &mut String) {
        if text.is_empty() {
            return;
        }
        match self.state {
            MuseSegment::Header => self.header.push_str(text),
            MuseSegment::Thinking => thought.push_str(text),
            MuseSegment::Answer => content.push_str(text),
            MuseSegment::Call => {
                self.call_body.push_str(text);
                if let Some(writer) = self.writer.as_mut() {
                    writer.feed(text, &self.parameters, &self.call_recipient);
                }
            }
            MuseSegment::Between | MuseSegment::Done => {}
        }
    }

    fn close_call(&mut self, content: &mut String) {
        if let Some(writer) = self.writer.as_mut() {
            writer.reset_segment();
        }
        let recipient = std::mem::take(&mut self.call_recipient);
        let raw_body = std::mem::take(&mut self.call_body);
        let mut parsed_any = false;
        for cap in ATEM_INVOKE.captures_iter(&raw_body) {
            let invoke_name = unescape_xml_attr(&cap[1]);
            let name = if invoke_name.is_empty() { recipient.clone() } else { invoke_name };
            let kinds = self.parameters.iter().find(|(n, _)| n == &name).map(|(_, k)| k);
            let mut entries = Vec::new();
            for pcap in ATEM_PARAM.captures_iter(&cap[2]) {
                let p_name = unescape_xml_attr(&pcap[1]);
                let p_val = qwen_value(&pcap[2], kinds, &p_name);
                entries.push((p_name, p_val));
            }
            self.calls.push(ToolCall {
                index: self.calls.len(),
                id: format!("call_{}", random_hex(24)),
                name,
                arguments: pyjson::dumps(&Value::Object(entries)),
                namespace: None,
            });
            parsed_any = true;
        }
        if !parsed_any && !raw_body.trim().is_empty() {
            self.dropped += 1;
            content.push_str(&raw_body);
        }
    }

    pub fn finish(&mut self) -> (String, String, Vec<ToolCall>) {
        let (mut content, mut thought) = (String::new(), String::new());
        let held = std::mem::take(&mut self.carry);
        self.push_text(&held, &mut content, &mut thought);
        if self.state == MuseSegment::Call {
            self.close_call(&mut content);
        }
        (content, thought, std::mem::take(&mut self.calls))
    }
}

/// Incremental output of [`ReplySplitter::feed`] or a control event.
#[derive(Debug, Default)]
pub struct SplitOutput {
    pub content: String,
    pub thought: String,
    pub writing: Vec<ToolPiece>,
}

/// Final flushed output of [`ReplySplitter::finish`].
#[derive(Debug, Default)]
pub struct FinishOutput {
    pub content: String,
    pub thought: String,
    pub writing: Vec<ToolPiece>,
    pub calls: Vec<ToolCall>,
    /// Human-readable warnings (dropped/repaired/rescued tool calls) for stderr logging.
    pub warnings: Vec<String>,
}

/// Unified reply splitter over every supported [`Markup`] family.
pub enum ReplySplitter {
    Standard {
        reasoning: ReasoningSplitter,
        tools: ToolCallSplitter,
        /// DSML unclosed reasoning buffer for rescuing end-of-reply tool calls.
        open_thought: Option<String>,
    },
    Inkling(InklingSplitter),
    NemoChonk(NemoChonkSplitter),
    MuseGlimmer(MuseGlimmerSplitter),
}

impl ReplySplitter {
    pub fn new(markup: Markup, thinking: bool, tools: Option<&Value>, tool_writing: bool) -> Self {
        match markup {
            Markup::Inkling => Self::Inkling(InklingSplitter::new()),
            Markup::NemoChonk => {
                let splitter = NemoChonkSplitter::new();
                Self::NemoChonk(if tool_writing { splitter.writing() } else { splitter })
            }
            Markup::MuseGlimmer => {
                let splitter = MuseGlimmerSplitter::new(tools);
                Self::MuseGlimmer(if tool_writing { splitter.writing() } else { splitter })
            }
            Markup::Dsml | Markup::Qwen4 | Markup::Qwen => {
                let reasoning = ReasoningSplitter::with_markup(thinking, markup).ending_by_token();
                let tc = ToolCallSplitter::with_markup(tools, markup);
                let tc = if tool_writing { tc.writing() } else { tc };
                let open_thought = (markup == Markup::Dsml && thinking && tools.is_some()).then(String::new);
                Self::Standard { reasoning, tools: tc, open_thought }
            }
        }
    }

    pub fn feed(&mut self, text: &str) -> SplitOutput {
        match self {
            Self::Inkling(s) => {
                let (content, thought) = s.feed(text);
                SplitOutput { content, thought, writing: Vec::new() }
            }
            Self::NemoChonk(s) => {
                let (content, thought) = s.feed_text(text);
                SplitOutput { content, thought, writing: s.take_pieces() }
            }
            Self::MuseGlimmer(s) => {
                let (content, thought) = s.feed_text(text);
                SplitOutput { content, thought, writing: s.take_pieces() }
            }
            Self::Standard { reasoning, tools, open_thought } => {
                let (content, thought) = reasoning.feed(text);
                let content = tools.feed(&content);
                if !thought.is_empty() {
                    if let Some(open) = open_thought.as_mut() {
                        open.push_str(&thought);
                    }
                }
                SplitOutput { content, thought, writing: tools.take_pieces() }
            }
        }
    }

    pub fn end_reasoning(&mut self) -> SplitOutput {
        match self {
            Self::Standard { reasoning, open_thought, .. } => {
                *open_thought = None;
                SplitOutput { content: String::new(), thought: reasoning.end(), writing: Vec::new() }
            }
            _ => SplitOutput::default(),
        }
    }

    pub fn nemo_control(&mut self, ctrl: NemoControl) -> SplitOutput {
        match self {
            Self::NemoChonk(s) => {
                let (content, thought) = s.control(ctrl);
                SplitOutput { content, thought, writing: s.take_pieces() }
            }
            _ => SplitOutput::default(),
        }
    }

    pub fn muse_control(&mut self, ctrl: MuseControl) -> SplitOutput {
        match self {
            Self::MuseGlimmer(s) => {
                let (content, thought) = s.control(ctrl);
                SplitOutput { content, thought, writing: s.take_pieces() }
            }
            _ => SplitOutput::default(),
        }
    }

    pub fn finish(&mut self, cut: bool) -> FinishOutput {
        let mut out = FinishOutput::default();
        match self {
            Self::Inkling(s) => {
                let (content, thought, calls) = s.finish();
                if s.dropped > 0 {
                    out.warnings.push(format!(
                        "Straydog released {} tool call(s) of a reply as text: their JSON did not parse",
                        s.dropped
                    ));
                }
                out.content = content;
                out.thought = thought;
                out.calls = calls;
            }
            Self::NemoChonk(s) => {
                let (content, thought, calls) = s.finish();
                if s.dropped > 0 {
                    out.warnings.push(format!(
                        "Straydog released {} tool call(s) of a reply as text: their JSON did not parse",
                        s.dropped
                    ));
                }
                out.content = content;
                out.thought = thought;
                out.writing = s.take_pieces();
                out.calls = calls;
            }
            Self::MuseGlimmer(s) => {
                let (content, thought, calls) = s.finish();
                if s.dropped > 0 {
                    out.warnings.push(format!(
                        "Straydog released {} tool call(s) of a reply as text: their ATEM XML did not parse",
                        s.dropped
                    ));
                }
                out.content = content;
                out.thought = thought;
                out.writing = s.take_pieces();
                out.calls = calls;
            }
            Self::Standard { reasoning, tools, open_thought } => {
                tools.cut = cut;
                let thought = reasoning.finish();
                if !thought.is_empty() {
                    if let Some(open) = open_thought.as_mut() {
                        open.push_str(&thought);
                    }
                    out.thought = thought;
                }
                let mut rescued_open_thought = false;
                let mut rescued_bytes = 0usize;
                if let Some(open) = open_thought.take().filter(|_| !cut) {
                    if let Some(start) = dsml_calls_at_end(&open) {
                        let block = &open[start..];
                        let block = if block.starts_with("\n\n") { block.to_string() } else { format!("\n\n{block}") };
                        let _ = tools.feed(&block);
                        rescued_open_thought = true;
                        rescued_bytes = block.len();
                    }
                }
                let (late, calls) = tools.finish();
                if rescued_open_thought && !calls.is_empty() {
                    out.warnings.push(format!(
                        "Straydog took the tool calls a reply wrote in its unclosed reasoning ({rescued_bytes} bytes of markup)"
                    ));
                }
                if tools.dropped > 0 {
                    out.warnings.push(format!(
                        "Straydog dropped {} malformed tool call(s) of a reply and kept {}",
                        tools.dropped,
                        calls.len()
                    ));
                }
                if tools.repaired {
                    out.warnings.push(format!(
                        "Straydog repaired the tool-call markup of a reply: {} call(s)",
                        calls.len()
                    ));
                }
                if tools.unread && !rescued_open_thought {
                    out.warnings.push(
                        "Straydog read no tool call in a reply's tool-call markup and released it as text".into(),
                    );
                }
                if tools.left_out > 0 {
                    out.warnings.push(format!(
                        "Straydog left out a tool call the reply was cut in ({} bytes of markup): neither run nor sent as text",
                        tools.left_out
                    ));
                }
                if !late.is_empty() && !rescued_open_thought {
                    out.content = late;
                }
                out.writing = tools.take_pieces();
                out.calls = calls;
            }
        }
        out
    }
}

#[cfg(test)]
mod muse_glimmer_tests {
    use super::*;

    #[test]
    fn splits_reasoning_commentary_parallel_atem_calls_and_final_answer() {
        let tools = pyjson::parse(
            r#"[
              {"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"array"}}}}},
              {"type":"function","function":{"name":"run","parameters":{"properties":{"cmd":{"type":"string"},"bg":{"type":"boolean"}}}}}
            ]"#,
        )
        .unwrap();
        let sample = " to=self<|message|>Plan first.<|eom|>\
<|start|>assistant to=commentary<|message|>Checking files.<|eom|>\
<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/main.rs</atem:parameter>\n<atem:parameter name=\"lines\">[1, 20]</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
<|start|>assistant to=run<|message|><atem:function_calls>\n<atem:invoke name=\"run\">\n<atem:parameter name=\"cmd\">echo \"hi\"\nline2</atem:parameter>\n<atem:parameter name=\"bg\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        for size in [1, 3, 11, sample.len()] {
            let mut s = MuseGlimmerSplitter::new(Some(&tools));
            let (mut content, mut thought) = (String::new(), String::new());
            let chars: Vec<char> = sample.chars().collect();
            for chunk in chars.chunks(size) {
                let (c, t) = s.feed(&chunk.iter().collect::<String>());
                content.push_str(&c);
                thought.push_str(&t);
            }
            let (c, t, calls) = s.finish();
            content.push_str(&c);
            thought.push_str(&t);
            assert_eq!(thought, "Plan first.", "size {size}");
            assert_eq!(content, "Checking files.", "size {size}");
            assert_eq!(calls.len(), 2, "size {size}");
            assert_eq!(calls[0].name, "read_file");
            assert_eq!(calls[0].arguments, r#"{"path": "src/main.rs", "lines": [1, 20]}"#);
            assert_eq!(calls[1].name, "run");
            assert_eq!(calls[1].arguments, "{\"cmd\": \"echo \\\"hi\\\"\\nline2\", \"bg\": true}");
        }
    }

    #[test]
    fn literal_control_tags_in_text_do_not_split_muse_segments() {
        let mut s = MuseGlimmerSplitter::new(None);
        let (mut content, mut thought) = (String::new(), String::new());
        let mut push = |(c, t): (String, String)| {
            content.push_str(&c);
            thought.push_str(&t);
        };
        push(s.feed_text(" to=self"));
        push(s.control(MuseControl::Message));
        push(s.feed_text("Mentioning <|eom|> and <|start|> literally."));
        push(s.control(MuseControl::Eom));
        push(s.control(MuseControl::Start));
        push(s.feed_text("assistant to=user"));
        push(s.control(MuseControl::Message));
        push(s.feed_text("Literal <atem:function_calls> and <|eot|> in code."));
        push(s.control(MuseControl::Eot));
        let (c, t, calls) = s.finish();
        content.push_str(&c);
        thought.push_str(&t);
        assert_eq!(thought, "Mentioning <|eom|> and <|start|> literally.");
        assert_eq!(content, "Literal <atem:function_calls> and <|eot|> in code.");
        assert!(calls.is_empty());
    }

    #[test]
    fn muse_glimmer_streams_tool_writing_pieces_matching_final_calls() {
        let tools = pyjson::parse(
            r#"[
              {"type":"function","function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string"},"lines":{"type":"array"}}}}},
              {"type":"function","function":{"name":"run","parameters":{"properties":{"cmd":{"type":"string"},"bg":{"type":"boolean"}}}}}
            ]"#,
        )
        .unwrap();
        let sample = " to=self<|message|>Plan.<|eom|>\
<|start|>assistant to=user<|message|>Working.<|eom|>\
<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/a \"b\".rs</atem:parameter>\n<atem:parameter name=\"lines\">[1, 20]</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>\
<|start|>assistant to=run<|message|><atem:function_calls>\n<atem:invoke name=\"run\">\n<atem:parameter name=\"cmd\">echo \"hi\"\nline2</atem:parameter>\n<atem:parameter name=\"bg\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        for size in [1, 3, 11, sample.len()] {
            let mut s = MuseGlimmerSplitter::new(Some(&tools)).writing();
            let mut pieces = Vec::new();
            let (mut content, mut thought) = (String::new(), String::new());
            let chars: Vec<char> = sample.chars().collect();
            for chunk in chars.chunks(size) {
                let (c, t) = s.feed(&chunk.iter().collect::<String>());
                content.push_str(&c);
                thought.push_str(&t);
                pieces.extend(s.take_pieces());
            }
            let (c, t, calls) = s.finish();
            content.push_str(&c);
            thought.push_str(&t);
            pieces.extend(s.take_pieces());
            assert_eq!(thought, "Plan.", "size {size}");
            assert_eq!(content, "Working.", "size {size}");
            assert_eq!(calls.len(), 2, "size {size}");
            let names: Vec<(usize, &str)> = pieces
                .iter()
                .filter_map(|p| p.name.as_deref().map(|n| (p.index, n)))
                .collect();
            assert_eq!(names, [(0, "read_file"), (1, "run")], "size {size}");
            for (idx, call) in calls.iter().enumerate() {
                let joined: String = pieces.iter().filter(|p| p.index == idx).map(|p| p.arguments.as_str()).collect();
                assert_eq!(joined, call.arguments, "size {size} call {idx}");
            }
        }
        assert!(Markup::MuseGlimmer.supports_tool_writing());
        assert!(Markup::NemoChonk.supports_tool_writing());
        assert!(!Markup::Inkling.supports_tool_writing());
    }
}
