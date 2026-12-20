//! An OpenAI chat completion request as the worker's request (docs/DESIGN.md §6).
//!
//! `messages` and `tools` pass through as Python's `json.loads` read them, so the template
//! renders the client's numbers, key order and strings. Everything else is checked here, and
//! what the engine cannot honor is a 400: a sampling control it does not implement is
//! accepted only at the value that turns it off, never ignored. Sampling a request leaves
//! out follows the server's settings, then the model card for the request's mode.

use std::str::FromStr;

use straydog_engine::constraint::NOT_CP932_HAN;
use straydog_engine::pyjson::{self, Value};

use crate::{ApiConfig, ApiError, Markup};

/// The OpenAI `reasoning_effort` levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

const EFFORTS: &str = "reasoning_effort must be none, minimal, low, medium, high or xhigh";

impl ReasoningEffort {
    /// Whether the template thinks, and at which of its own levels. Qwen3.8's has no "none" and calls
    /// its highest level, its default, xhigh; Qwen4's are xhigh, high (its default), low and off;
    /// DeepSeek-V4.1's are budgets named low (50), medium (62), high (75, its default) and max (100).
    fn template(self, markup: Markup) -> (bool, &'static str) {
        match (markup, self) {
            (Markup::Qwen4, ReasoningEffort::None) => (false, "off"),
            (Markup::Qwen4, ReasoningEffort::Minimal | ReasoningEffort::Low) => (true, "low"),
            (Markup::Qwen4, ReasoningEffort::Medium | ReasoningEffort::High) => (true, "high"),
            (Markup::Qwen4, ReasoningEffort::Xhigh) => (true, "xhigh"),
            (Markup::Qwen, ReasoningEffort::None) => (false, "medium"),
            (Markup::Qwen, ReasoningEffort::Minimal | ReasoningEffort::Low) => (true, "low"),
            (Markup::Qwen, ReasoningEffort::Medium) => (true, "medium"),
            (Markup::Qwen, ReasoningEffort::High | ReasoningEffort::Xhigh) => (true, "xhigh"),
            (Markup::Dsml, ReasoningEffort::None) => (false, "high"),
            (Markup::Dsml, ReasoningEffort::Minimal | ReasoningEffort::Low) => (true, "low"),
            (Markup::Dsml, ReasoningEffort::Medium) => (true, "medium"),
            (Markup::Dsml, ReasoningEffort::High) => (true, "high"),
            (Markup::Dsml, ReasoningEffort::Xhigh) => (true, "max"),
            // (Inkling-2-Mini's template takes the levels by name, "none" its effort of 0: the model may still think a line)
            (Markup::Inkling, ReasoningEffort::None) => (false, "none"),
            (Markup::Inkling, ReasoningEffort::Minimal) => (true, "minimal"),
            (Markup::Inkling, ReasoningEffort::Low) => (true, "low"),
            (Markup::Inkling, ReasoningEffort::Medium) => (true, "medium"),
            (Markup::Inkling, ReasoningEffort::High) => (true, "high"),
            (Markup::Inkling, ReasoningEffort::Xhigh) => (true, "xhigh"),
            // (NemoChonk's template takes reasoning_effort in ["low", "high", "max"])
            (Markup::NemoChonk, ReasoningEffort::None) => (false, "low"),
            (Markup::NemoChonk, ReasoningEffort::Minimal | ReasoningEffort::Low) => (true, "low"),
            (Markup::NemoChonk, ReasoningEffort::Medium | ReasoningEffort::High) => (true, "high"),
            (Markup::NemoChonk, ReasoningEffort::Xhigh) => (true, "max"),
            // (Muse-Glimmer's template takes reasoning_effort in ["low", "medium", "high", "xhigh"])
            (Markup::MuseGlimmer, ReasoningEffort::None) => (false, "low"),
            (Markup::MuseGlimmer, ReasoningEffort::Minimal | ReasoningEffort::Low) => (true, "low"),
            (Markup::MuseGlimmer, ReasoningEffort::Medium) => (true, "medium"),
            (Markup::MuseGlimmer, ReasoningEffort::High) => (true, "high"),
            (Markup::MuseGlimmer, ReasoningEffort::Xhigh) => (true, "xhigh"),
        }
    }

    /// The template's own levels a request may name in `chat_template_kwargs`.
    fn levels(markup: Markup) -> &'static [&'static str] {
        match markup {
            Markup::Qwen => &["low", "medium", "xhigh"],
            Markup::Qwen4 => &["low", "high", "xhigh", "off"],
            Markup::Dsml => &["low", "medium", "high", "max"],
            Markup::Inkling => &["none", "minimal", "low", "medium", "high", "xhigh", "max"],
            Markup::NemoChonk => &["low", "high", "max"],
            Markup::MuseGlimmer => &["low", "medium", "high", "xhigh"],
        }
    }
}

impl FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(name: &str) -> Result<ReasoningEffort, String> {
        Ok(match name {
            "none" => ReasoningEffort::None,
            "minimal" => ReasoningEffort::Minimal,
            "low" => ReasoningEffort::Low,
            "medium" => ReasoningEffort::Medium,
            "high" => ReasoningEffort::High,
            "xhigh" | "max" => ReasoningEffort::Xhigh,
            _ => return Err(EFFORTS.into()),
        })
    }
}

/// Controls the engine does not implement, each with the one value a request may give: the
/// one that turns it off.
const NEUTRAL: [(&str, &str); 10] = [
    ("n", "1"),
    ("typical_p", "1"),
    ("frequency_penalty", "0"),
    ("repeat_penalty", "1"),
    ("repetition_penalty", "1"),
    ("logit_bias", "{}"),
    ("logprobs", "false"),
    ("top_logprobs", "0"),
    ("parallel_tool_calls", "true"),
    ("modalities", r#"["text"]"#),
];

/// What the `straydog` object of a request may hold.
const EXTENSION: &str = "the straydog object supports checkpoint, tool_writing and reasoning";

/// Features the engine does not have: a request may only leave them out.
const UNSUPPORTED: [&str; 4] = ["functions", "function_call", "audio", "prediction"];

/// The message fields the template reads or a client sends back.
const MESSAGE_KEYS: [&str; 6] = ["role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"];

/// How the answer to a request is shaped.
pub(crate) struct Shape {
    /// The answer starts as reasoning.
    pub thinking: bool,
    /// How the template marks reasoning and tool calls.
    pub markup: Markup,
    /// The tools whose calls are parsed; none when tool calls stay text.
    pub tools: Option<Value>,
    pub stops: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    /// The stream also carries the pieces of the tool calls being written (`straydog.tool_writing`, for a stream with tools).
    pub tool_writing: bool,
}

/// The worker request for an OpenAI chat completion request, and the shape of its answer.
pub(crate) fn translate(payload: &Value, config: &ApiConfig, vision: bool, reminders: bool) -> Result<(Value, Shape), ApiError> {
    let messages = match given(payload, "messages") {
        Some(Value::Array(messages)) if !messages.is_empty() => messages,
        _ => return Err(ApiError::invalid("messages must be a non-empty list")),
    };
    for (key, neutral) in NEUTRAL {
        let value = pyjson::parse(neutral).expect("the neutral values are JSON");
        if given(payload, key).is_some_and(|given| !same(given, &value)) {
            return Err(ApiError::invalid(format!("{key} is not supported (only {neutral})")));
        }
    }
    if let Some(key) = UNSUPPORTED.into_iter().find(|key| given(payload, key).is_some()) {
        return Err(ApiError::invalid(format!("{key} is not supported")));
    }

    let tools = match given(payload, "tools") {
        None => None,
        Some(Value::Array(list)) if list.is_empty() => None,
        Some(tools @ Value::Array(list)) if list.iter().all(|tool| matches!(tool, Value::Object(_))) => {
            Some(tools.clone())
        }
        Some(_) => return Err(ApiError::invalid("tools must be a list of tool objects")),
    };
    // Without tools in the prompt the model cannot call one; with them it might, or (required, or
    // a function named) must.
    let choice_error = || ApiError::invalid("tool_choice must be auto, none, required or {\"type\": \"function\", \"function\": {\"name\": ...}}");
    let (tools, forced) = match given(payload, "tool_choice") {
        None => (tools, None),
        Some(Value::Str(choice)) => match choice.as_str() {
            "auto" => (tools, None),
            "none" => (None, None),
            "required" if tools.is_some() => (tools, Some(None)),
            "required" => return Err(ApiError::invalid("tool_choice required needs tools")),
            _ => return Err(choice_error()),
        },
        Some(choice @ Value::Object(_)) => {
            let name = match (choice.get("type").and_then(Value::as_str), choice.get("function").and_then(|function| function.get("name"))) {
                (Some("function"), Some(Value::Str(name))) => name.clone(),
                _ => return Err(choice_error()),
            };
            let known = tools.as_ref().is_some_and(|tools| match tools {
                Value::Array(list) => list.iter().any(|tool| tool.get("function").and_then(|function| function.get("name")) == Some(&Value::Str(name.clone()))),
                _ => false,
            });
            if !known {
                return Err(ApiError::invalid(format!("tool_choice names {name}, which is not among the tools")));
            }
            (tools, Some(Some(name)))
        }
        Some(_) => return Err(choice_error()),
    };
    let json = match given(payload, "response_format") {
        None => None,
        Some(format) => match format.get("type").and_then(Value::as_str) {
            Some("text") => None,
            Some("json_object") => Some(Value::Bool(true)),
            Some("json_schema") => {
                let schema = format.get("json_schema").and_then(|spec| spec.get("schema"))
                    .ok_or_else(|| ApiError::invalid("response_format json_schema needs json_schema.schema"))?;
                straydog_engine::constraint::Schema::compile(schema)
                    .map_err(|error| ApiError::invalid(format!("response_format json_schema: {error}")))?;
                Some(schema.clone())
            }
            _ => return Err(ApiError::invalid("response_format type must be text, json_object or json_schema")),
        },
    };
    let names: Vec<String> = match &tools {
        Some(Value::Array(list)) => list.iter().filter_map(|tool| tool.get("function")?.get("name")?.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    let constraint = constraint(config.markup, json, &names, forced);
    let suppress = match given(payload, "suppress") {
        None => None,
        Some(Value::Str(kind)) if kind == NOT_CP932_HAN => Some(Value::Str(kind.clone())),
        Some(_) => return Err(ApiError::invalid(format!("suppress must be {NOT_CP932_HAN}"))),
    };

    let limit = ["max_completion_tokens", "max_tokens"].into_iter().find_map(|key| Some((key, given(payload, key)?)));
    let max_tokens = match limit {
        None => Value::Null,
        Some((_, Value::Int(count))) if *count >= 1 => Value::Int(*count),
        Some((key, _)) => return Err(ApiError::invalid(format!("{key} must be a positive integer"))),
    };
    let temperature = number(payload, "temperature", |value| (0.0..=2.0).contains(&value), "between 0 and 2")?;
    let top_p = number(payload, "top_p", |value| value > 0.0 && value <= 1.0, "in (0, 1]")?;
    let min_p = number(payload, "min_p", |value| (0.0..1.0).contains(&value), "in [0, 1)")?;
    let presence_penalty = number(payload, "presence_penalty", |value| (-2.0..=2.0).contains(&value), "between -2 and 2")?;
    // 0 and -1 (vLLM's spelling) keep every token.
    let top_k = match given(payload, "top_k") {
        None => None,
        Some(Value::Int(-1)) => Some(0),
        Some(Value::Int(count)) => Some(usize::try_from(*count).ok().filter(|count| *count <= 1_000_000)
            .ok_or_else(|| ApiError::invalid("top_k must be -1, 0 or a positive integer"))?),
        Some(_) => return Err(ApiError::invalid("top_k must be -1, 0 or a positive integer")),
    };
    let seed = match given(payload, "seed") {
        None => Some(config.seed.unwrap_or_else(|| getrandom::u64().expect("the OS random source"))),
        Some(Value::Int(seed)) => u64::try_from(*seed).ok(),
        Some(_) => None,
    }
    .ok_or_else(|| ApiError::invalid("seed must be a nonnegative 64-bit integer"))?;

    // An empty effort is no effort given, as the reference reads it.
    let effort = match given(payload, "reasoning_effort") {
        None => config.reasoning_effort,
        Some(Value::Str(name)) if name.is_empty() => config.reasoning_effort,
        Some(value) => value.as_str().unwrap_or_default().parse().map_err(ApiError::invalid)?,
    };
    let markup = config.markup;
    let (mut thinking, mut level) = effort.template(markup);
    let kwargs_error = || ApiError::invalid("chat_template_kwargs supports enable_thinking and reasoning_effort");
    match given(payload, "chat_template_kwargs") {
        None => {}
        Some(Value::Object(kwargs)) => {
            for (key, value) in kwargs {
                match key.as_str() {
                    "enable_thinking" => {
                        let Value::Bool(flag) = value else {
                            return Err(ApiError::invalid("chat_template_kwargs.enable_thinking must be a boolean"));
                        };
                        thinking = *flag;
                    }
                    "reasoning_effort" => {
                        let levels = ReasoningEffort::levels(markup);
                        level = levels.iter().copied().find(|name| value.as_str() == Some(name)).ok_or_else(|| {
                            let (last, rest) = levels.split_last().unwrap();
                            ApiError::invalid(format!("chat_template_kwargs.reasoning_effort must be {} or {last}", rest.join(", ")))
                        })?;
                    }
                    _ => return Err(kwargs_error()),
                }
            }
        }
        Some(_) => return Err(kwargs_error()),
    }
    // (Qwen4's template thinks at a level, or not at all at its "off": either control turns off the other)
    if markup == Markup::Qwen4 {
        if !thinking {
            level = "off";
        } else if level == "off" {
            thinking = false;
        }
    }

    let stops = match given(payload, "stop") {
        None => Vec::new(),
        Some(Value::Str(stop)) => vec![stop.clone()],
        Some(Value::Array(list)) if list.len() <= 16 && list.iter().all(|stop| stop.as_str().is_some()) => {
            list.iter().filter_map(Value::as_str).map(str::to_string).collect()
        }
        Some(_) => return Err(ApiError::invalid("stop must be a string or a list of at most 16 strings")),
    };
    let (mut checkpoint, mut tool_writing, mut reasoning) = (true, false, true);
    match given(payload, "straydog") {
        None => {}
        Some(Value::Object(extension)) => {
            for (key, value) in extension {
                match (key.as_str(), value) {
                    ("checkpoint", Value::Bool(flag)) => checkpoint = *flag,
                    ("checkpoint", Value::Null) => {}
                    ("checkpoint", _) => return Err(ApiError::invalid("straydog.checkpoint must be a boolean")),
                    ("tool_writing", Value::Bool(flag)) => tool_writing = *flag,
                    ("tool_writing", Value::Null) => {}
                    ("tool_writing", _) => return Err(ApiError::invalid("straydog.tool_writing must be a boolean")),
                    ("reasoning", Value::Bool(flag)) => reasoning = *flag,
                    ("reasoning", Value::Null) => {}
                    ("reasoning", _) => return Err(ApiError::invalid("straydog.reasoning must be a boolean")),
                    _ => return Err(ApiError::invalid(EXTENSION)),
                }
            }
        }
        Some(_) => return Err(ApiError::invalid(EXTENSION)),
    }
    let stream = match given(payload, "stream") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err(ApiError::invalid("stream must be a boolean")),
    };
    let include_usage = match given(payload, "stream_options") {
        None => false,
        Some(options @ Value::Object(_)) => match given(options, "include_usage") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(ApiError::invalid("stream_options.include_usage must be a boolean")),
        },
        Some(_) => return Err(ApiError::invalid("stream_options must be an object")),
    };

    let messages = messages.iter().map(|item| message(item, vision, reminders)).collect::<Result<Vec<_>, _>>()?;
    reminder_ends(&messages)?;
    // Qwen's card is the API's; another family's worker reports its own card and fills in what is
    // left null here.
    let (temperature, top_k, top_p, min_p, presence_penalty) = match markup {
        Markup::Qwen | Markup::Qwen4 => {
            let defaults = config.sampling.resolve(thinking);
            (Value::Float(temperature.unwrap_or(defaults.temperature)), Value::Int(top_k.unwrap_or(defaults.top_k) as i128),
             Value::Float(top_p.unwrap_or(defaults.top_p)), Value::Float(min_p.unwrap_or(defaults.min_p)),
             Value::Float(presence_penalty.unwrap_or(defaults.presence_penalty)))
        }
        Markup::Dsml | Markup::Inkling | Markup::NemoChonk | Markup::MuseGlimmer => {
            let set = &config.sampling;
            let float = |value: Option<f64>| value.map_or(Value::Null, Value::Float);
            (float(temperature.or(set.temperature)), top_k.or(set.top_k).map_or(Value::Null, |k| Value::Int(k as i128)),
             float(top_p.or(set.top_p)), float(min_p.or(set.min_p)), float(presence_penalty.or(set.presence_penalty)))
        }
    };
    let mut fields = vec![
        ("messages".into(), Value::Array(messages)),
        ("tools".into(), tools.clone().unwrap_or(Value::Null)),
        ("max_tokens".into(), max_tokens),
        ("temperature".into(), temperature),
        ("top_k".into(), top_k),
        ("top_p".into(), top_p),
        ("min_p".into(), min_p),
        ("presence_penalty".into(), presence_penalty),
        ("seed".into(), Value::Int(seed.into())),
        ("thinking".into(), Value::Bool(thinking)),
        ("reasoning_effort".into(), Value::Str(level.into())),
        ("checkpoint".into(), Value::Bool(checkpoint)),
        ("constraint".into(), constraint),
    ];
    // (a request that asks nothing is the worker's request it always was)
    if let Some(kind) = suppress {
        fields.push(("suppress".into(), kind));
    }
    // `straydog.reasoning` false: this one reply is written with no reasoning, in a conversation that thinks. The prompt stays the
    // thinking one's (its head says the effort: asked with another effort or with none, the whole conversation is read again), and
    // the reply begins where its reasoning ends, as the template writes a reply back that had none (DSML's `</think>`, and Qwen's
    // empty `<think>\n\n</think>\n\n`: each worker closes it so).
    let unreasoned = thinking && !reasoning;
    if unreasoned {
        fields.push(("reasoning".into(), Value::Bool(false)));
    }
    // (only a stream with tools has calls being written to tell)
    let tool_writing = tool_writing && stream && tools.is_some();
    Ok((Value::Object(fields), Shape { thinking: thinking && !unreasoned, markup, tools, stops, stream, include_usage, tool_writing }))
}

/// What the worker holds the answer to ([`straydog_engine::constraint`]), as its request's
/// `constraint`: a forced tool call's opening (the markup's, with the named function's name, or
/// with one of `names`, the request's tools, where any is required), or the JSON `response_format`
/// asks for (`true`: any object), racing the opening of a call of one of `names` when the model
/// may call one. Null: nothing.
fn constraint(markup: Markup, json: Option<Value>, names: &[String], forced: Option<Option<String>>) -> Value {
    // A call's opening with its function's name; a named function is called once: its invoke's close, then the block's, then the end.
    let call = |name: &str, once: bool| {
        let (open, whitespace, until, close) = match markup {
            Markup::Dsml => (format!("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"{name}\">\n"), 0, "</｜DSML｜ invoke>", "\n</｜DSML｜ calls>"),
            Markup::Qwen | Markup::Qwen4 => (format!("<tool_call>\n<function={name}>\n"), 4, "</function>", "\n</tool_call>"),
            // (the reply opens its own segment: a call's header names the tool, its JSON follows)
            Markup::Inkling => (format!("<|message_model|>{name}<|content_invoke_tool_json|>"), 0, "<|end_message|>", "<|content_model_end_sampling|>"),
            Markup::NemoChonk => (format!("[TOOL_CALLS]{name}[ARGS]"), 0, "</s>", "</s>"),
            Markup::MuseGlimmer => (format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n"), 0, "</atem:invoke>", "\n</atem:function_calls>"),
        };
        let mut fields = vec![("prefix".into(), Value::Str(open)), ("whitespace".into(), Value::Int(whitespace))];
        if once {
            fields.push(("until".into(), Value::Str(until.into())));
            fields.push(("close".into(), Value::Str(close.into())));
        }
        Value::Object(fields)
    };
    // (a call the model must make, or may make in place of the JSON, is of a tool the request gave: held to the opening alone, a
    // model told a call was required called write_file, which no request had offered, and wrote "test" over the page it had made)
    let any_of = || names.iter().map(|name| call(name, false)).collect::<Vec<_>>();
    let alternatives = match (forced, json) {
        (Some(Some(name)), _) => vec![call(&name, true)],
        (Some(None), _) => any_of(),
        (None, Some(schema)) => {
            let json_alt = if markup == Markup::MuseGlimmer {
                Value::Object(vec![
                    ("prefix".into(), Value::Str(" to=user<|message|>".into())),
                    ("json".into(), schema),
                ])
            } else {
                Value::Object(vec![("json".into(), schema)])
            };
            std::iter::once(json_alt).chain(any_of()).collect()
        }
        (None, None) => return Value::Null,
    };
    Value::Object(vec![("alternatives".into(), Value::Array(alternatives))])
}

/// A number the request gives, checked by `valid`.
fn number(payload: &Value, key: &str, valid: impl Fn(f64) -> bool, range: &str) -> Result<Option<f64>, ApiError> {
    match given(payload, key) {
        None => Ok(None),
        Some(Value::Int(number)) if valid(*number as f64) => Ok(Some(*number as f64)),
        Some(Value::Float(number)) if valid(*number) => Ok(Some(*number)),
        Some(_) => Err(ApiError::invalid(format!("{key} must be {range}"))),
    }
}

/// A field of `object`, null counting as absent.
fn given<'a>(object: &'a Value, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !matches!(value, Value::Null))
}

/// Python's `==` between JSON values, except that a bool is not a number.
fn same(value: &Value, other: &Value) -> bool {
    match (value, other) {
        (Value::Int(int), Value::Float(float)) | (Value::Float(float), Value::Int(int)) => *int as f64 == *float,
        _ => value == other,
    }
}

/// What an image is refused with where the model reads none.
pub(crate) const NO_IMAGES: &str = "this model reads no images";
/// A `latest_reminder` message to a model whose template has no such role.
pub(crate) const NO_REMINDERS: &str = "this model's chat template has no latest_reminder role";
/// The messages end with a `latest_reminder` that does not follow a user's message ([`reminder_ends`]).
pub(crate) const REMINDER_LAST: &str = "a latest_reminder that ends the messages must come right after a user's message: the template \
     begins the answer there, and after anything else the prompt would end with no answer begun";

/// Messages that end with `latest_reminder` messages must have a user's message before them (or a system message after the first,
/// as the template has it): it begins the answer after that message, and the reminders go into it. After an assistant's or a tool's
/// message the prompt ends with no answer begun, and the model writes on from the reminder's text: a client's note after a stopped
/// reply was written on for 3.7 and 4.7 thousand characters, minutes of a turn, before a tool was called.
fn reminder_ends(messages: &[Value]) -> Result<(), ApiError> {
    let role = |message: &Value| message.get("role").and_then(Value::as_str).map(str::to_string);
    if messages.last().and_then(role).as_deref() != Some("latest_reminder") {
        return Ok(());
    }
    match messages.iter().enumerate().rev().find(|(_, message)| role(message).as_deref() != Some("latest_reminder")) {
        Some((_, message)) if role(message).as_deref() == Some("user") => Ok(()),
        Some((at, message)) if at > 0 && role(message).as_deref() == Some("system") => Ok(()),
        _ => Err(ApiError::invalid(REMINDER_LAST)),
    }
}

/// A message for the template: the known fields in the client's order, a developer message
/// as a system one, and the content as text; with `vision` (a model that reads images), a user's
/// or a tool's content with images as its parts. With `reminders` (a template that renders it), a `latest_reminder` message too: a
/// client's own notes beside a user's message, which the model reads as not the user's.
fn message(message: &Value, vision: bool, reminders: bool) -> Result<Value, ApiError> {
    let role = message.get("role").and_then(Value::as_str);
    if role == Some("latest_reminder") && !reminders {
        return Err(ApiError::invalid(NO_REMINDERS));
    }
    let (Value::Object(fields), Some("system" | "developer" | "user" | "assistant" | "tool" | "latest_reminder")) = (message, role) else {
        return Err(ApiError::invalid("each message needs a role: system, developer, user, assistant or tool"));
    };
    let mut kept = Vec::new();
    for (key, value) in fields {
        if !MESSAGE_KEYS.contains(&key.as_str()) || matches!(value, Value::Null) {
            continue;
        }
        let value = match key.as_str() {
            "role" if role == Some("developer") => Value::Str("system".into()),
            "content" if vision && matches!(role, Some("user" | "tool")) && has_images(value) => parts(value)?,
            "content" => Value::Str(text(value)?),
            _ => value.clone(),
        };
        kept.push((key.clone(), value));
    }
    Ok(Value::Object(kept))
}

/// Message content as text: a string, or text parts concatenated, as the template renders a
/// list of them.
fn text(content: &Value) -> Result<String, ApiError> {
    match content {
        Value::Str(text) => Ok(text.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match (part.get("type").and_then(Value::as_str), part.get("text")) {
                (Some("text"), Some(Value::Str(text))) => Ok(text.as_str()),
                (Some("image_url" | "image"), _) => Err(ApiError::invalid(NO_IMAGES)),
                _ => Err(ApiError::invalid("only text and image content is supported")),
            })
            .collect::<Result<String, _>>(),
        _ => Err(ApiError::invalid("message content must be a string or a list of text parts")),
    }
}

fn has_images(content: &Value) -> bool {
    matches!(content, Value::Array(parts) if parts.iter().any(|part| matches!(part.get("type").and_then(Value::as_str), Some("image_url" | "image"))))
}

/// Content with images, as its parts for the template (the worker takes the images out): text
/// parts, and images as `image_url` parts with a `data:` URL (or `sha256:` and the digest of one sent before) or `image` parts with a
/// base64 source.
fn parts(content: &Value) -> Result<Value, ApiError> {
    let Value::Array(parts) = content else { return Err(ApiError::invalid("message content must be a list of parts")) };
    for part in parts {
        let valid = match part.get("type").and_then(Value::as_str) {
            Some("text") => matches!(part.get("text"), Some(Value::Str(_))),
            Some("image_url") => {
                let url = match part.get("image_url") {
                    Some(Value::Str(url)) => Some(url.as_str()),
                    Some(object) => object.get("url").and_then(Value::as_str),
                    None => None,
                };
                // (or `sha256:` and the digest of an image sent before, whose rows the worker keeps: it says if it does not)
                match url {
                    Some(url) if url.starts_with("data:") || url.starts_with("sha256:") => true,
                    Some(_) => return Err(ApiError::invalid("an image_url must be a data: URL, or sha256: and an image's digest (the server fetches nothing)")),
                    None => false,
                }
            }
            Some("image") => part.get("source").is_some_and(|source| source.get("data").and_then(Value::as_str).is_some()),
            _ => false,
        };
        if !valid {
            return Err(ApiError::invalid("only text and image content is supported"));
        }
    }
    Ok(content.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reminders that end the messages follow a user's message (the template begins the answer after it), or the request is refused.
    #[test]
    fn a_latest_reminder_ends_the_messages_only_after_a_users() {
        let list = |roles: &[&str]| -> Vec<Value> {
            roles.iter().map(|role| pyjson::parse(&format!(r#"{{"role": "{role}", "content": "x"}}"#)).unwrap()).collect()
        };
        for fine in [&["user"][..], &["system", "user", "latest_reminder"], &["user", "latest_reminder", "latest_reminder"],
                     &["system", "latest_reminder", "user"], &["user", "assistant", "tool", "user", "latest_reminder"],
                     &["user", "assistant", "system", "latest_reminder"]] {
            assert!(reminder_ends(&list(fine)).is_ok(), "{fine:?}");
        }
        for refused in [&["user", "assistant", "latest_reminder"][..], &["user", "assistant", "tool", "latest_reminder"],
                        &["system", "latest_reminder"], &["latest_reminder"]] {
            assert_eq!(reminder_ends(&list(refused)).unwrap_err().message, REMINDER_LAST, "{refused:?}");
        }
    }

    /// A `latest_reminder` message goes to a model whose template renders that role (as its text), and is refused for any other.
    #[test]
    fn a_latest_reminder_is_taken_where_the_template_has_the_role() {
        let reminder = pyjson::parse(r#"{"role": "latest_reminder", "content": [{"type": "text", "text": "Now: 19:43"}], "name": "app"}"#).unwrap();
        let taken = message(&reminder, false, true).unwrap();
        assert_eq!(taken.get("role"), Some(&Value::Str("latest_reminder".into())));
        assert_eq!(taken.get("content"), Some(&Value::Str("Now: 19:43".into())));
        assert_eq!(message(&reminder, true, false).unwrap_err().message, NO_REMINDERS);
        let other = pyjson::parse(r#"{"role": "reminder", "content": "x"}"#).unwrap();
        assert!(message(&other, false, true).unwrap_err().message.starts_with("each message needs a role"));
    }

    /// An image part's URL is a `data:` URL or `sha256:` and the digest of one sent before (the worker checks the digest's form); the server fetches nothing.
    #[test]
    fn an_image_is_its_data_or_the_digest_of_one_sent_before() {
        let part = |url: &str| pyjson::parse(&format!(r#"[{{"type": "image_url", "image_url": {{"url": "{url}"}}}}]"#)).unwrap();
        assert!(parts(&part("data:image/png;base64,AAEC")).is_ok());
        assert!(parts(&part(&format!("sha256:{}", "ab".repeat(32)))).is_ok());
        for url in ["https://example.com/a.png", "file:///a.png", "SHA256:ab"] {
            assert!(parts(&part(url)).unwrap_err().message.contains("sha256: and an image's digest"), "{url}");
        }
    }
}
