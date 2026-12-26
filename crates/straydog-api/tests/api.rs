//! The API over a scripted engine: request translation, answer shapes, errors, keys and
//! cancellation.

use std::collections::VecDeque;
use std::future::IntoFuture;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use straydog_api::{router, ApiConfig, Engine, EngineState, Generation, Markup, ReasoningEffort, SamplingDefaults, SubmitError};
use straydog_engine::pyjson;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;
use tower::ServiceExt;

/// What one `generate` call answers.
enum Script {
    /// These events, then the end of the stream.
    Events(Vec<Value>),
    /// These events, then nothing until the stream is dropped.
    Hang(Vec<Value>),
    /// These events, each after this wait (tokio's clock: a test with it paused takes no time).
    Paced(Vec<Value>, Duration),
    Refuse(SubmitError),
}

struct Mock {
    state: Mutex<EngineState>,
    scripts: Mutex<VecDeque<Script>>,
    requests: Mutex<Vec<pyjson::Value>>,
    interrupts: Arc<AtomicUsize>,
    submitted: Notify,
    /// Notified when a generation's events are dropped: it is cancelled.
    dropped: Arc<Notify>,
}

impl Mock {
    fn new(scripts: Vec<Script>) -> Arc<Mock> {
        Arc::new(Mock {
            state: Mutex::new(EngineState::ready_single(131072, 0, false, json!({"resident": true}))),
            scripts: Mutex::new(scripts.into()),
            requests: Mutex::new(Vec::new()),
            interrupts: Arc::new(AtomicUsize::new(0)),
            submitted: Notify::new(),
            dropped: Arc::new(Notify::new()),
        })
    }

    fn set_state(&self, state: EngineState) {
        *self.state.lock().unwrap() = state;
    }

    fn requests(&self) -> Vec<pyjson::Value> {
        self.requests.lock().unwrap().clone()
    }

    fn interrupts(&self) -> usize {
        self.interrupts.load(Ordering::SeqCst)
    }
}

struct DropGuard(Arc<Notify>);

impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

impl Engine for Mock {
    fn state(&self) -> EngineState {
        self.state.lock().unwrap().clone()
    }

    fn generate(&self, request: pyjson::Value) -> BoxFuture<'static, Result<Generation, SubmitError>> {
        self.requests.lock().unwrap().push(request);
        self.submitted.notify_one();
        let script = self.scripts.lock().unwrap().pop_front().expect("a scripted generation");
        let interrupts = self.interrupts.clone();
        let guard = DropGuard(self.dropped.clone());
        Box::pin(async move {
            let (events, tail, wait) = match script {
                Script::Events(events) => (events, stream::empty().boxed(), None),
                Script::Hang(events) => (events, stream::pending().boxed(), None),
                Script::Paced(events, wait) => (events, stream::empty().boxed(), Some(wait)),
                Script::Refuse(error) => return Err(error),
            };
            let events = stream::iter(events)
                .then(move |event| async move {
                    if let Some(wait) = wait {
                        tokio::time::sleep(wait).await;
                    }
                    event
                })
                .chain(tail)
                .map(move |event| {
                    let _ = &guard;
                    event
                })
                .boxed();
            let interrupt = Box::new(move || {
                interrupts.fetch_add(1, Ordering::SeqCst);
            });
            Ok(Generation { events, interrupt })
        })
    }
}

fn config() -> ApiConfig {
    ApiConfig {
        model_id: "Qwen3.8-Flash-Next-IQ3_S".into(),
        context: 262144,
        quantization: "IQ3_S".into(),
        api_key: None,
        sampling: SamplingDefaults::default(),
        seed: Some(0),
        reasoning_effort: ReasoningEffort::High,
        created: 1_760_000_000,
        markup: Markup::Qwen,
    }
}

fn app(mock: &Arc<Mock>) -> Router {
    router(mock.clone(), config())
}

fn delta(text: &str) -> Value {
    json!({"event": "delta", "content": text})
}

/// The worker's mark of the reasoning's end: it saw the template's `</think>` token.
fn reasoning_end() -> Value {
    json!({"event": "reasoning_end"})
}

fn progress(done: u64, total: u64) -> Value {
    json!({"event": "progress", "done": done, "total": total})
}

fn done(finish_reason: &str) -> Value {
    json!({"event": "done", "finish_reason": finish_reason,
           "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cached_tokens": 100},
           "timings": {"prefill_seconds": 0.25, "decode_tokens_per_second": 97.5}})
}

fn failure(message: &str, fatal: bool) -> Value {
    json!({"event": "error", "message": message, "fatal": fatal})
}

fn read_file() -> Value {
    json!([{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object",
           "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}])
}

/// A chat completion request with one user message and `fields`.
fn ask(fields: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "Read main.rs"}]});
    for (key, value) in fields.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

fn chat(body: impl Into<Body>) -> Request<Body> {
    Request::post("/v1/chat/completions").header("content-type", "application/json").body(body.into()).unwrap()
}

fn get(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

/// Status, content type and body of the answer.
async fn send(app: Router, request: Request<Body>) -> (StatusCode, String, String) {
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let kind = response.headers().get("content-type").map(|kind| kind.to_str().unwrap().to_string());
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, kind.unwrap_or_default(), String::from_utf8(body.to_vec()).unwrap())
}

/// A JSON answer: status and body.
async fn fetch(app: Router, request: Request<Body>) -> (StatusCode, Value) {
    let (status, kind, text) = send(app, request).await;
    assert_eq!(kind, "application/json", "{text}");
    (status, serde_json::from_str(&text).unwrap())
}

/// A non-streamed completion: status and JSON body.
async fn complete(mock: &Arc<Mock>, body: Value) -> (StatusCode, Value) {
    fetch(app(mock), chat(body.to_string())).await
}

#[derive(Debug, PartialEq)]
enum Sse {
    Chunk(Value),
    Done,
    Comment(String),
    Error(Value),
}

/// A streamed request: status and SSE events.
async fn stream(mock: &Arc<Mock>, mut body: Value) -> (StatusCode, Vec<Sse>) {
    body["stream"] = true.into();
    let (status, kind, text) = send(app(mock), chat(body.to_string())).await;
    assert_eq!(kind, "text/event-stream");
    (status, parse_sse(&text))
}

fn parse_sse(text: &str) -> Vec<Sse> {
    assert!(text.ends_with("\n\n"), "{text:?}");
    text.split_terminator("\n\n")
        .map(|block| {
            let (mut event, mut data, mut comment) = (None, None, None);
            for line in block.lines() {
                if let Some(name) = line.strip_prefix("event: ") {
                    event = Some(name);
                } else if let Some(text) = line.strip_prefix("data: ") {
                    data = Some(text);
                } else if let Some(text) = line.strip_prefix(": ") {
                    comment = Some(text);
                } else {
                    panic!("unexpected SSE line {line:?}");
                }
            }
            match (event, data, comment) {
                (Some("error"), Some(data), None) => Sse::Error(serde_json::from_str(data).unwrap()),
                (None, Some("[DONE]"), None) => Sse::Done,
                (None, Some(data), None) => Sse::Chunk(serde_json::from_str(data).unwrap()),
                (None, None, Some(comment)) => Sse::Comment(comment.to_string()),
                other => panic!("unexpected SSE event {other:?}"),
            }
        })
        .collect()
}

fn chunks(events: &[Sse]) -> Vec<&Value> {
    events.iter().filter_map(|event| if let Sse::Chunk(chunk) = event { Some(chunk) } else { None }).collect()
}

fn deltas(events: &[Sse]) -> Vec<Value> {
    let choices = chunks(events).into_iter().filter_map(|chunk| chunk["choices"].get(0));
    choices.map(|choice| choice["delta"].clone()).collect()
}

/// A tool call's id is random: check its form, then fix it for comparison.
fn fix_ids(calls: &mut Value) {
    for call in calls.as_array_mut().unwrap() {
        let id = call["id"].as_str().unwrap();
        assert!(id.starts_with("call_") && id.len() == 29, "{id}");
        call["id"] = "call".into();
    }
}

/// The status and OpenAI error object of a refusal.
fn refused(code: u16, kind: &str, message: &str) -> (StatusCode, Value) {
    (StatusCode::from_u16(code).unwrap(), json!({"error": {"code": code, "message": message, "type": kind}}))
}

fn invalid(message: &str) -> (StatusCode, Value) {
    refused(400, "invalid_request_error", message)
}

fn field<'a>(request: &'a pyjson::Value, key: &str) -> &'a pyjson::Value {
    request.get(key).unwrap_or_else(|| panic!("no {key} in the worker request"))
}

/// A tool call written for longer than the quiet span sends SSE comments meanwhile, so a proxy or client that closes an idle
/// connection keeps it: arguments over 13 s at one piece a second give two comments, and the call comes whole at the end.
#[tokio::test(start_paused = true)]
async fn a_long_tool_call_keeps_the_stream_alive() {
    let mut events = vec![delta("Reading it.\n"), reasoning_end(), delta("\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n")];
    events.extend((0..11).map(|_| delta("a")));
    events.push(delta("a\n</parameter>\n</function>\n</tool_call>"));
    events.push(done("stop"));
    let mock = Mock::new(vec![Script::Paced(events, Duration::from_secs(1))]);
    let (status, events) = stream(&mock, ask(json!({"tools": read_file()}))).await;
    assert_eq!(status, StatusCode::OK);
    let comments: Vec<&Sse> = events.iter().filter(|event| matches!(event, Sse::Comment(_))).collect();
    assert_eq!(comments, [&Sse::Comment("writing".into()), &Sse::Comment("writing".into())], "{events:?}");
    assert_eq!(events.last(), Some(&Sse::Done));
    let mut deltas = deltas(&events);
    fix_ids(&mut deltas[1]["tool_calls"]);
    assert_eq!(deltas[1]["tool_calls"], json!([{"index": 0, "id": "call", "type": "function",
                                               "function": {"name": "read_file", "arguments": r#"{"path": "aaaaaaaaaaaa"}"#}}]));
}

#[tokio::test]
async fn streams_reasoning_answer_and_tool_calls() {
    let mock = Mock::new(vec![Script::Events(vec![
        progress(512, 1024),
        progress(1024, 1024),
        delta("Let me check"),
        delta(" the file.\n"),
        reasoning_end(),
        delta("\n\nReading it"),
        delta(" now.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n"),
        delta("<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>"),
        done("stop"),
    ])]);
    let (status, events) = stream(&mock, ask(json!({"tools": read_file()}))).await;
    assert_eq!(status, StatusCode::OK);
    // One keep-alive comment: the second progress event came within a second.
    assert_eq!(events[0], Sse::Comment("prefill 512/1024".into()));
    assert!(!events[1..].iter().any(|event| matches!(event, Sse::Comment(_))));
    assert_eq!(events.last(), Some(&Sse::Done));

    let mut deltas = deltas(&events);
    fix_ids(&mut deltas[4]["tool_calls"]);
    let call = json!({"index": 0, "id": "call", "type": "function",
                      "function": {"name": "read_file", "arguments": r#"{"path": "src/main.rs", "limit": 50}"#}});
    assert_eq!(deltas, [
        json!({"role": "assistant", "reasoning_content": "Let me check"}),
        json!({"reasoning_content": " the file.\n"}),
        json!({"content": "Reading it"}),
        json!({"content": " now.\n"}),
        json!({"tool_calls": [call]}),
        json!({}),
    ]);
    let chunks = chunks(&events);
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-") && id.len() == 41, "{id}");
    for (index, chunk) in chunks.iter().enumerate() {
        let last = index == chunks.len() - 1;
        assert_eq!(chunk["id"], id);
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["model"], "Qwen3.8-Flash-Next-IQ3_S");
        assert!(chunk["created"].as_u64().unwrap() > 1_760_000_000);
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunk["choices"][0]["finish_reason"], if last { json!("tool_calls") } else { Value::Null });
        assert!(chunk.get("usage").is_none());
        assert_eq!(chunk.get("timings").is_some(), last);
    }
    assert_eq!(chunks.last().unwrap()["timings"], json!({"prefill_seconds": 0.25, "decode_tokens_per_second": 97.5}));

    let requests = mock.requests();
    let request = &requests[0];
    assert_eq!(field(request, "thinking"), &pyjson::Value::Bool(true));
    assert_eq!(field(request, "reasoning_effort").as_str(), Some("xhigh"));
    let tools = pyjson::parse(&read_file().to_string()).unwrap();
    assert_eq!(pyjson::dumps(field(request, "tools")), pyjson::dumps(&tools));
    assert_eq!(mock.interrupts(), 0);
}

#[tokio::test]
async fn quoted_tags_stay_text() {
    let mock = Mock::new(vec![Script::Events(vec![
        delta("Templates close with `</think>` and\n"),
        delta("</think>\n"),
        delta("call with <tool_call> mid-line.\n"),
        reasoning_end(),
        delta("\n\nWrite <tool_call> like this:\n"),
        delta("<tool_call> is how a call starts."),
        done("stop"),
    ])]);
    let (status, body) = complete(&mock, ask(json!({"tools": read_file()}))).await;
    assert_eq!(status, StatusCode::OK);
    let choice = &body["choices"][0];
    assert_eq!(choice["message"], json!({
        "role": "assistant",
        "content": "Write <tool_call> like this:\n<tool_call> is how a call starts.",
        "reasoning_content": "Templates close with `</think>` and\n</think>\ncall with <tool_call> mid-line.\n",
    }));
    assert_eq!(choice["finish_reason"], "stop");
}

#[tokio::test]
async fn stop_strings_end_the_answer_across_deltas() {
    let mock = Mock::new(vec![Script::Events(vec![
        delta("Hello E"),
        delta("N"),
        delta("D tail"),
        delta(" more"),
        done("cancelled"),
    ])]);
    let (status, events) = stream(&mock, ask(json!({"stop": ["</x>", "END"], "reasoning_effort": "none"}))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deltas(&events), [json!({"role": "assistant", "content": "Hello "}), json!({})]);
    assert_eq!(chunks(&events).last().unwrap()["choices"][0]["finish_reason"], "stop");
    assert_eq!(mock.interrupts(), 1);

    // A held tail that never completes a stop string is answer text; the length limit still shows.
    let mock = Mock::new(vec![Script::Events(vec![delta("Hello "), delta("E"), done("length")])]);
    let (_, body) = complete(&mock, ask(json!({"stop": "END", "reasoning_effort": "none"}))).await;
    assert_eq!(body["choices"][0]["message"]["content"], "Hello E");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(mock.interrupts(), 0);

    // A stop that ends the text at the length limit is a stop.
    let mock = Mock::new(vec![Script::Events(vec![delta("Hello END"), done("length")])]);
    let (_, body) = complete(&mock, ask(json!({"stop": "END", "reasoning_effort": "none"}))).await;
    assert_eq!(body["choices"][0]["message"]["content"], "Hello ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(mock.interrupts(), 1);
}

#[tokio::test]
async fn usage_chunk_when_requested() {
    let usage = json!({"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                       "prompt_tokens_details": {"cached_tokens": 100}});
    let mock = Mock::new(vec![Script::Events(vec![delta("Hi"), done("stop")])]);
    let body = ask(json!({"reasoning_effort": "none", "stream_options": {"include_usage": true}}));
    let (_, events) = stream(&mock, body).await;
    let [Sse::Chunk(first), Sse::Chunk(last), Sse::Chunk(totals), Sse::Done] = &events[..] else {
        panic!("{events:?}")
    };
    assert_eq!(first["choices"][0]["delta"], json!({"role": "assistant", "content": "Hi"}));
    assert_eq!((&first["usage"], &last["usage"]), (&Value::Null, &Value::Null));
    assert!(first.get("usage").is_some() && last.get("usage").is_some());
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(totals["choices"], json!([]));
    assert_eq!(totals["usage"], usage);
    assert_eq!(totals["id"], first["id"]);

    // An empty answer still says who answered.
    let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
    let (_, events) = stream(&mock, ask(json!({}))).await;
    assert_eq!(deltas(&events), [json!({"role": "assistant", "content": ""})]);
}

#[tokio::test]
async fn non_streaming_answers() {
    let events = vec![progress(1, 2), delta("Hmm.\n"), reasoning_end(), delta("\n\n"), delta("Hello"), done("length")];
    let mock = Mock::new(vec![Script::Events(events)]);
    let (status, body) = complete(&mock, ask(json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    let id = body["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"));
    assert_eq!(body, json!({
        "id": id,
        "object": "chat.completion",
        "created": body["created"],
        "model": "Qwen3.8-Flash-Next-IQ3_S",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello", "reasoning_content": "Hmm.\n"},
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                  "prompt_tokens_details": {"cached_tokens": 100}},
        "timings": {"prefill_seconds": 0.25, "decode_tokens_per_second": 97.5},
    }));

    // Tool calls alone: content is null.
    let markup = "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>";
    let mock = Mock::new(vec![Script::Events(vec![delta(markup), done("stop")])]);
    let (_, body) = complete(&mock, ask(json!({"tools": read_file(), "reasoning_effort": "none"}))).await;
    let mut message = body["choices"][0]["message"].clone();
    fix_ids(&mut message["tool_calls"]);
    assert_eq!(message, json!({"role": "assistant", "content": null, "tool_calls": [
        {"id": "call", "type": "function", "function": {"name": "read_file", "arguments": r#"{"path": "a.rs"}"#}}]}));
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");

    // A close the model left out is read; the same text cut by the token limit is neither a call nor text.
    let open = "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs";
    let mock = Mock::new(vec![Script::Events(vec![delta(open), done("stop")])]);
    let (_, body) = complete(&mock, ask(json!({"tools": read_file(), "reasoning_effort": "none"}))).await;
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], r#"{"path": "a.rs"}"#);
    let mock = Mock::new(vec![Script::Events(vec![delta(open), done("length")])]);
    let (_, body) = complete(&mock, ask(json!({"tools": read_file(), "reasoning_effort": "none"}))).await;
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["choices"][0]["message"], json!({"role": "assistant", "content": ""}));

    // With tool_choice none the tools leave the prompt, and markup stays text.
    let mock = Mock::new(vec![Script::Events(vec![delta(markup), done("stop")])]);
    let fields = json!({"tools": read_file(), "tool_choice": "none", "reasoning_effort": "none"});
    let (_, body) = complete(&mock, ask(fields)).await;
    assert_eq!(body["choices"][0]["message"], json!({"role": "assistant", "content": markup}));
    assert_eq!(field(&mock.requests()[0], "tools"), &pyjson::Value::Null);
}

#[tokio::test]
async fn messages_and_tools_reach_the_engine_as_python_reads_them() {
    // Expected output from Python: json.dumps(json.loads(body)[...], ensure_ascii=False) after the
    // translation (unknown and null fields dropped, developer as system, text parts joined).
    let body = r#"{"model": "anything", "temperature": 0.5E0,
     "messages": [
      {"content": "Be brief.", "role": "developer", "extra": 1},
      {"role": "user", "content": [{"type": "text", "text": "caf\u00e9 "}, {"type": "text", "text": "\ud83d\ude00 \"q\"\n\u0001"}], "name": null},
      {"role": "assistant", "content": null, "reasoning_content": "Think 1E-3", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"b\": 1e-3, \"a\": 1}"}}], "refusal": null},
      {"role": "tool", "tool_call_id": "call_1", "content": "{\"z\": 0.10}"},
      {"role": "user", "content": "again"}
     ],
     "tools": [{"type": "function", "function": {"name": "f", "description": "\u00e9\u3042\t\/", "parameters": {"type": "object", "properties": {"b": {"type": "number", "default": 1e-3, "dup": 1, "maximum": 1E+2}, "a": {"type": "integer", "minimum": -0.0, "big": 12345678901234567890123, "small": 1e400, "tiny": 5e-324, "x": 1.5e16, "dup": 2, "b": 3, "dup": [true, false, null]}}}}}]
    }"#;
    let messages = r#"[{"content": "Be brief.", "role": "system"}, {"role": "user", "content": "café 😀 \"q\"\n\u0001"}, {"role": "assistant", "reasoning_content": "Think 1E-3", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"b\": 1e-3, \"a\": 1}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "{\"z\": 0.10}"}, {"role": "user", "content": "again"}]"#;
    let tools = r#"[{"type": "function", "function": {"name": "f", "description": "éあ\t/", "parameters": {"type": "object", "properties": {"b": {"type": "number", "default": 0.001, "dup": 1, "maximum": 100.0}, "a": {"type": "integer", "minimum": -0.0, "big": 12345678901234567890123, "small": Infinity, "tiny": 5e-324, "x": 1.5e+16, "dup": [true, false, null], "b": 3}}}}}]"#;
    let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
    let (status, _, _) = send(app(&mock), chat(body)).await;
    assert_eq!(status, StatusCode::OK);
    let expected = format!(
        r#"{{"messages": {messages}, "tools": {tools}, "max_tokens": null, "temperature": 0.5, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "seed": 0, "thinking": true, "reasoning_effort": "xhigh", "checkpoint": true, "constraint": null}}"#
    );
    assert_eq!(pyjson::dumps(&mock.requests()[0]), expected);
}

#[tokio::test]
async fn response_format_and_tool_choice_reach_the_worker_as_a_constraint() {
    let dsml_call = r#"\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\""#;
    let cases = [
        (json!({"response_format": {"type": "json_object"}}), Markup::Qwen, r#"{"alternatives": [{"json": true}]}"#.to_string()),
        (json!({"response_format": {"type": "text"}}), Markup::Qwen, "null".to_string()),
        (json!({"response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}}}),
         Markup::Qwen, r#"{"alternatives": [{"json": {"type": "object"}}]}"#.to_string()),
        (json!({"response_format": {"type": "json_object"}, "tools": read_file()}), Markup::Qwen,
         r#"{"alternatives": [{"json": true}, {"prefix": "<tool_call>\n<function=read_file>\n", "whitespace": 4}]}"#.to_string()),
        (json!({"response_format": {"type": "json_object"}, "tools": read_file(), "tool_choice": "none"}), Markup::Qwen,
         r#"{"alternatives": [{"json": true}]}"#.to_string()),
        (json!({"tools": read_file(), "tool_choice": "required"}), Markup::Dsml,
         format!(r#"{{"alternatives": [{{"prefix": "{dsml_call}read_file\">\n", "whitespace": 0}}]}}"#)),
        // (a required call is of one of the tools given, each its own opening)
        (json!({"tools": [read_file()[0].clone(), {"type": "function", "function": {"name": "check_page", "parameters": {"type": "object"}}}],
                "tool_choice": "required"}), Markup::Dsml,
         format!(r#"{{"alternatives": [{{"prefix": "{dsml_call}read_file\">\n", "whitespace": 0}}, {{"prefix": "{dsml_call}check_page\">\n", "whitespace": 0}}]}}"#)),
        (json!({"tools": read_file(), "tool_choice": {"type": "function", "function": {"name": "read_file"}}}), Markup::Qwen,
         r#"{"alternatives": [{"prefix": "<tool_call>\n<function=read_file>\n", "whitespace": 4, "until": "</function>", "close": "\n</tool_call>"}]}"#.to_string()),
    ];
    for (fields, markup, expected) in cases {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let (status, _, _) = send(router(mock.clone(), ApiConfig { markup, ..config() }), chat(ask(fields.clone()).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{fields}");
        assert_eq!(pyjson::dumps(field(&mock.requests()[0], "constraint")), expected, "{fields}");
    }
}

/// A request that asks for a suppression hands it on, after everything else; one that does not (null is none) leaves the worker's
/// request as it was, field for field.
#[tokio::test]
async fn suppress_reaches_the_worker_only_when_given() {
    let sent = |fields: serde_json::Value| async move {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let (status, _, _) = send(app(&mock), chat(ask(fields).to_string())).await;
        assert_eq!(status, StatusCode::OK);
        mock.requests()[0].clone()
    };
    let asking = sent(json!({"seed": 1, "suppress": "not_cp932_han"})).await;
    assert_eq!(field(&asking, "suppress"), &pyjson::Value::Str("not_cp932_han".into()));
    let (absent, null) = (sent(json!({"seed": 1})).await, sent(json!({"seed": 1, "suppress": null})).await);
    assert_eq!(pyjson::dumps(&absent), pyjson::dumps(&null));
    assert!(!pyjson::dumps(&absent).contains("suppress"));
    assert_eq!(pyjson::dumps(&asking), pyjson::dumps(&absent).strip_suffix('}').unwrap().to_string() + r#", "suppress": "not_cp932_han"}"#);
}

/// `straydog.reasoning` false asks one reply with no reasoning in a conversation that thinks: the worker's request is the thinking
/// one with `"reasoning": false` after it (its prompt is not another mode's), and the answer is read as words from its first.
/// Both templates close a reasoning so (DSML and Qwen, which say so in `/props`); not asked, the request is the request it always was.
#[tokio::test]
async fn a_reply_asked_with_no_reasoning_keeps_the_thinking_request() {
    let sent = |markup: Markup, fields: serde_json::Value| async move {
        let mock = Mock::new(vec![Script::Events(vec![delta("Written."), done("stop")])]);
        let app = router(mock.clone(), ApiConfig { markup, ..config() });
        let (status, body) = fetch(app, chat(ask(fields).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        (mock.requests()[0].clone(), body["choices"][0]["message"].clone())
    };
    let (plain, thought) = sent(Markup::Dsml, json!({"seed": 1})).await;
    assert_eq!(plain.get("thinking"), Some(&pyjson::Value::Bool(true)));
    assert_eq!((thought["reasoning_content"].as_str(), thought["content"].as_str()), (Some("Written."), Some("")), "a thinking reply that never closed its reasoning");
    let (asking, written) = sent(Markup::Dsml, json!({"seed": 1, "straydog": {"reasoning": false}})).await;
    assert_eq!(pyjson::dumps(&asking), pyjson::dumps(&plain).strip_suffix('}').unwrap().to_string() + r#", "reasoning": false}"#);
    assert_eq!((written.get("reasoning_content").and_then(|reasoning| reasoning.as_str()), written["content"].as_str()), (None, Some("Written.")));
    for fields in [json!({"seed": 1, "straydog": {"reasoning": true}}), json!({"seed": 1, "straydog": {"reasoning": null}})] {
        assert_eq!(pyjson::dumps(&sent(Markup::Dsml, fields).await.0), pyjson::dumps(&plain));
    }
    // (a request that does not think has no reasoning to leave out)
    let chat_mode = json!({"seed": 1, "chat_template_kwargs": {"enable_thinking": false}});
    let mut both = chat_mode.clone();
    both["straydog"] = json!({"reasoning": false});
    assert_eq!(pyjson::dumps(&sent(Markup::Dsml, both).await.0), pyjson::dumps(&sent(Markup::Dsml, chat_mode).await.0));
    let (qwen, _) = sent(Markup::Qwen, json!({"seed": 1, "reasoning_effort": "medium"})).await;
    let (qwen_asking, qwen_written) = sent(Markup::Qwen, json!({"seed": 1, "reasoning_effort": "medium", "straydog": {"reasoning": false}})).await;
    assert_eq!(pyjson::dumps(&qwen_asking), pyjson::dumps(&qwen).strip_suffix('}').unwrap().to_string() + r#", "reasoning": false}"#);
    assert_eq!(qwen_written["content"].as_str(), Some("Written."));
    let mock = Mock::new(vec![]);
    mock.set_state(EngineState::ready_single(65536, 0, false, json!({})));
    let (_, props) = fetch(router(mock.clone(), ApiConfig { markup: Markup::Dsml, ..config() }), get("/props")).await;
    assert_eq!(props["reasoning_off"], true);
    let (status, body) = fetch(router(mock, ApiConfig { markup: Markup::Dsml, ..config() }), chat(ask(json!({"straydog": {"reasoning": 0}})).to_string())).await;
    assert_eq!((status, body["error"]["message"].as_str()), (StatusCode::BAD_REQUEST, Some("straydog.reasoning must be a boolean")));
}

/// A client's X-Request-Id reaches the worker request as its `request_id`, for the server's log: printable ASCII but the space
/// and at most 64 of it, nothing at all when none is left, and a request without one is the request it always was.
#[tokio::test]
async fn a_clients_request_id_reaches_the_worker_request_cut_to_printable_ascii() {
    let sent = |id: Option<Vec<u8>>| async move {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let mut request = chat(ask(json!({"seed": 1})).to_string());
        if let Some(id) = id {
            request.headers_mut().insert(straydog_api::REQUEST_ID, axum::http::HeaderValue::from_bytes(&id).unwrap());
        }
        let (status, _, _) = send(app(&mock), request).await;
        assert_eq!(status, StatusCode::OK);
        mock.requests()[0].clone()
    };
    let plain = sent(None).await;
    assert!(plain.get("request_id").is_none());
    let named = sent(Some(b"8f3c2a/12".to_vec())).await;
    assert_eq!(pyjson::dumps(&named), pyjson::dumps(&plain).strip_suffix('}').unwrap().to_string() + r#", "request_id": "8f3c2a/12"}"#);
    // (spaces, tabs and bytes past ASCII are dropped, and the rest is cut at 64)
    let cut = sent(Some([b"a b\tc\xff".as_slice(), &[b'x'; 100]].concat())).await;
    assert_eq!(field(&cut, "request_id"), &pyjson::Value::Str(format!("abc{}", "x".repeat(61))));
    for nothing in [b" ".to_vec(), b"\t\xff".to_vec()] {
        assert!(sent(Some(nothing)).await.get("request_id").is_none());
    }
}

#[tokio::test]
async fn settings_reach_the_worker_request() {
    let cases = [
        (json!({}), ReasoningEffort::High, true, "xhigh"),
        (json!({}), ReasoningEffort::None, false, "medium"),
        (json!({"reasoning_effort": ""}), ReasoningEffort::Low, true, "low"),
        (json!({"reasoning_effort": "none"}), ReasoningEffort::High, false, "medium"),
        (json!({"reasoning_effort": "minimal"}), ReasoningEffort::High, true, "low"),
        (json!({"reasoning_effort": "low"}), ReasoningEffort::High, true, "low"),
        (json!({"reasoning_effort": "medium"}), ReasoningEffort::High, true, "medium"),
        (json!({"reasoning_effort": "high"}), ReasoningEffort::None, true, "xhigh"),
        (json!({"reasoning_effort": "xhigh"}), ReasoningEffort::None, true, "xhigh"),
        (json!({"chat_template_kwargs": {"enable_thinking": false}}), ReasoningEffort::High, false, "xhigh"),
        (json!({"reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}}),
         ReasoningEffort::High, true, "low"),
    ];
    for (fields, default, thinking, level) in cases {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let mut settings = config();
        settings.reasoning_effort = default;
        let (status, _, _) = send(router(mock.clone(), settings), chat(ask(fields.clone()).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{fields}");
        let request = &mock.requests()[0];
        assert_eq!(field(request, "thinking"), &pyjson::Value::Bool(thinking), "{fields}");
        assert_eq!(field(request, "reasoning_effort").as_str(), Some(level), "{fields}");
    }

    let card = r#""top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0"#;
    let cases = [
        (json!({}), format!(r#"null, "temperature": 0.7, {card}, "seed": 42, "#), true),
        (json!({"max_tokens": 5, "temperature": 1, "seed": 7}), format!(r#"5, "temperature": 1.0, {card}, "seed": 7, "#), true),
        (json!({"max_tokens": 5, "max_completion_tokens": 9, "straydog": {"checkpoint": false}}),
         format!(r#"9, "temperature": 0.7, {card}, "seed": 42, "#), false),
        (json!({"max_completion_tokens": null, "max_tokens": 3, "straydog": {}}),
         format!(r#"3, "temperature": 0.7, {card}, "seed": 42, "#), true),
    ];
    for (fields, numbers, checkpoint) in cases {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let mut settings = config();
        (settings.sampling.temperature, settings.seed) = (Some(0.7), Some(42));
        let (status, _, _) = send(router(mock.clone(), settings), chat(ask(fields.clone()).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{fields}");
        let request = pyjson::dumps(&mock.requests()[0]);
        assert!(request.contains(&format!(r#""max_tokens": {numbers}"#)), "{request}");
        assert!(request.ends_with(&format!(r#""checkpoint": {checkpoint}, "constraint": null}}"#)), "{request}");
    }
}

#[tokio::test]
async fn sampling_follows_the_request_then_the_server_then_the_model_card_for_the_mode() {
    let sampling = |request: &pyjson::Value| -> Vec<String> {
        ["temperature", "top_k", "top_p", "min_p", "presence_penalty"].iter()
            .map(|key| pyjson::dumps(field(request, key))).collect()
    };
    let cases = [
        // The model card: thinking, and not.
        (json!({}), SamplingDefaults::default(), ["1.0", "20", "0.95", "0.0", "0.0"]),
        (json!({"reasoning_effort": "none"}), SamplingDefaults::default(), ["0.7", "20", "0.8", "0.0", "1.5"]),
        (json!({"chat_template_kwargs": {"enable_thinking": false}}), SamplingDefaults::default(),
         ["0.7", "20", "0.8", "0.0", "1.5"]),
        // The server's settings, then the request's.
        (json!({"reasoning_effort": "none"}), SamplingDefaults { top_k: Some(40), presence_penalty: Some(0.0), ..Default::default() },
         ["0.7", "40", "0.8", "0.0", "0.0"]),
        (json!({"temperature": 0, "top_k": -1, "top_p": 1, "min_p": 0.05, "presence_penalty": -0.5}),
         SamplingDefaults { top_k: Some(40), ..Default::default() }, ["0.0", "0", "1.0", "0.05", "-0.5"]),
    ];
    for (fields, defaults, expected) in cases {
        let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
        let mut settings = config();
        settings.sampling = defaults;
        let (status, _, _) = send(router(mock.clone(), settings), chat(ask(fields.clone()).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{fields}");
        assert_eq!(sampling(&mock.requests()[0]), expected, "{fields}");
    }
    // Without a seed anywhere, each request gets a fresh one.
    let mock = Mock::new(vec![Script::Events(vec![done("stop")]), Script::Events(vec![done("stop")])]);
    let mut settings = config();
    settings.seed = None;
    for _ in 0..2 {
        let (status, _, _) = send(router(mock.clone(), settings.clone()), chat(ask(json!({})).to_string())).await;
        assert_eq!(status, StatusCode::OK);
    }
    let seeds: Vec<String> = mock.requests().iter().map(|request| pyjson::dumps(field(request, "seed"))).collect();
    assert_ne!(seeds[0], seeds[1]);
}

#[tokio::test]
async fn neutral_values_are_accepted() {
    let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
    let fields = json!({"n": 1, "top_p": 1.0, "top_k": 0, "min_p": 0, "typical_p": 1, "presence_penalty": 0.0,
                        "frequency_penalty": 0, "repeat_penalty": 1, "repetition_penalty": 1.0, "logit_bias": {},
                        "logprobs": false, "top_logprobs": 0, "parallel_tool_calls": true,
                        "response_format": {"type": "text"}, "modalities": ["text"], "functions": null,
                        "user": "someone", "metadata": {"a": "b"}, "store": false, "tools": [], "tool_choice": "auto",
                        "stop": null, "stream": false, "stream_options": null, "chat_template_kwargs": {}});
    let (status, body) = complete(&mock, ask(fields)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn invalid_requests_are_refused() {
    let seventeen: Vec<String> = (0..17).map(|stop| stop.to_string()).collect();
    let role = "each message needs a role: system, developer, user, assistant or tool";
    let content = "message content must be a string or a list of text parts";
    let effort = "reasoning_effort must be none, minimal, low, medium, high or xhigh";
    let kwargs = "chat_template_kwargs supports enable_thinking and reasoning_effort";
    let cases = [
        (json!({}), "messages must be a non-empty list"),
        (json!({"messages": []}), "messages must be a non-empty list"),
        (json!({"messages": "hi"}), "messages must be a non-empty list"),
        (json!({"messages": ["hi"]}), role),
        (json!({"messages": [{"content": "hi"}]}), role),
        (json!({"messages": [{"role": "robot", "content": "hi"}]}), role),
        (json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
         "this model reads no images"),
        (json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]}), "only text and image content is supported"),
        (json!({"messages": [{"role": "user", "content": 5}]}), content),
        (ask(json!({"n": 2})), "n is not supported (only 1)"),
        (ask(json!({"top_p": 0})), "top_p must be in (0, 1]"),
        (ask(json!({"top_p": true})), "top_p must be in (0, 1]"),
        (ask(json!({"top_k": 1.5})), "top_k must be -1, 0 or a positive integer"),
        (ask(json!({"top_k": -2})), "top_k must be -1, 0 or a positive integer"),
        (ask(json!({"min_p": 1})), "min_p must be in [0, 1)"),
        (ask(json!({"typical_p": 0.9})), "typical_p is not supported (only 1)"),
        (ask(json!({"presence_penalty": 2.5})), "presence_penalty must be between -2 and 2"),
        (ask(json!({"frequency_penalty": 1})), "frequency_penalty is not supported (only 0)"),
        (ask(json!({"repeat_penalty": 1.1})), "repeat_penalty is not supported (only 1)"),
        (ask(json!({"repetition_penalty": 1.05})), "repetition_penalty is not supported (only 1)"),
        (ask(json!({"logit_bias": {"42": 5}})), "logit_bias is not supported (only {})"),
        (ask(json!({"suppress": "simplified"})), "suppress must be not_cp932_han"),
        (ask(json!({"suppress": ""})), "suppress must be not_cp932_han"),
        (ask(json!({"suppress": ["not_cp932_han"]})), "suppress must be not_cp932_han"),
        (ask(json!({"suppress": true})), "suppress must be not_cp932_han"),
        (ask(json!({"logprobs": true})), "logprobs is not supported (only false)"),
        (ask(json!({"top_logprobs": 3})), "top_logprobs is not supported (only 0)"),
        (ask(json!({"parallel_tool_calls": false})), "parallel_tool_calls is not supported (only true)"),
        (ask(json!({"response_format": {"type": "xml"}})), "response_format type must be text, json_object or json_schema"),
        (ask(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}})),
         "response_format json_schema needs json_schema.schema"),
        (ask(json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "date"}}}})),
         "response_format json_schema: JSON schema type date is not supported"),
        (ask(json!({"modalities": ["text", "audio"]})), r#"modalities is not supported (only ["text"])"#),
        (ask(json!({"functions": [{"name": "f"}]})), "functions is not supported"),
        (ask(json!({"function_call": "auto"})), "function_call is not supported"),
        (ask(json!({"audio": {"voice": "alloy"}})), "audio is not supported"),
        (ask(json!({"prediction": {"type": "content", "content": "x"}})), "prediction is not supported"),
        (ask(json!({"tools": {"type": "function"}})), "tools must be a list of tool objects"),
        (ask(json!({"tools": ["read_file"]})), "tools must be a list of tool objects"),
        (ask(json!({"tool_choice": "required"})), "tool_choice required needs tools"),
        (ask(json!({"tool_choice": {"type": "function", "function": {"name": "read_file"}}})),
         "tool_choice names read_file, which is not among the tools"),
        (ask(json!({"tool_choice": "always"})),
         r#"tool_choice must be auto, none, required or {"type": "function", "function": {"name": ...}}"#),
        (ask(json!({"max_tokens": 0})), "max_tokens must be a positive integer"),
        (ask(json!({"max_tokens": 1.5})), "max_tokens must be a positive integer"),
        (ask(json!({"max_tokens": true})), "max_tokens must be a positive integer"),
        (ask(json!({"max_tokens": 5, "max_completion_tokens": -1})),
         "max_completion_tokens must be a positive integer"),
        (ask(json!({"temperature": 2.5})), "temperature must be between 0 and 2"),
        (ask(json!({"temperature": -0.1})), "temperature must be between 0 and 2"),
        (ask(json!({"temperature": "0.5"})), "temperature must be between 0 and 2"),
        (ask(json!({"temperature": false})), "temperature must be between 0 and 2"),
        (ask(json!({"seed": -1})), "seed must be a nonnegative 64-bit integer"),
        (ask(json!({"seed": 1.5})), "seed must be a nonnegative 64-bit integer"),
        (ask(json!({"reasoning_effort": "maximum"})), effort),
        (ask(json!({"reasoning_effort": 3})), effort),
        (ask(json!({"chat_template_kwargs": {"enable_thinking": "yes"}})),
         "chat_template_kwargs.enable_thinking must be a boolean"),
        (ask(json!({"chat_template_kwargs": {"reasoning_effort": "high"}})),
         "chat_template_kwargs.reasoning_effort must be low, medium or xhigh"),
        (ask(json!({"chat_template_kwargs": {"add_vision_id": true}})), kwargs),
        (ask(json!({"chat_template_kwargs": "thinking"})), kwargs),
        (ask(json!({"stop": 5})), "stop must be a string or a list of at most 16 strings"),
        (ask(json!({"stop": ["a", 1]})), "stop must be a string or a list of at most 16 strings"),
        (ask(json!({"stop": seventeen})), "stop must be a string or a list of at most 16 strings"),
        (ask(json!({"straydog": {"checkpoint": "no"}})), "straydog.checkpoint must be a boolean"),
        (ask(json!({"straydog": {"tool_writing": "yes"}})), "straydog.tool_writing must be a boolean"),
        (ask(json!({"straydog": {"cache": false}})), "the straydog object supports checkpoint, tool_writing and reasoning"),
        (ask(json!({"straydog": true})), "the straydog object supports checkpoint, tool_writing and reasoning"),
        (ask(json!({"stream": "yes"})), "stream must be a boolean"),
        (ask(json!({"stream_options": true})), "stream_options must be an object"),
        (ask(json!({"stream_options": {"include_usage": 1}})), "stream_options.include_usage must be a boolean"),
    ];
    let mock = Mock::new(Vec::new());
    for (body, message) in cases {
        assert_eq!(complete(&mock, body.clone()).await, invalid(message), "{body}");
    }

    let raw: [(&[u8], &str); 5] = [
        (b"{\"messages\": ", "the request body is not valid JSON: expecting value at byte 13"),
        (b"[1]", "the request body must be a JSON object"),
        (b"{\"messages\": \"\xff\"}", "the request body is not UTF-8"),
        (br#"{"messages": [{"role": "user", "content": "\ud800"}]}"#,
         "the request body is not valid JSON: lone surrogate at byte 49"),
        (br#"{"messages": [{"role": "user", "content": "hi"}], "seed": 18446744073709551616}"#,
         "seed must be a nonnegative 64-bit integer"),
    ];
    for (body, message) in raw {
        assert_eq!(fetch(app(&mock), chat(body.to_vec())).await, invalid(message));
    }
    assert!(mock.requests().is_empty());

    // The engine's own refusals: a submit error, or an error event before any output.
    let mock = Mock::new(vec![
        Script::Refuse(SubmitError::Invalid("the prompt exceeds the context".into())),
        Script::Events(vec![failure("the prompt exceeds the context", false)]),
        Script::Events(vec![failure("No user query found in messages.", false)]),
    ]);
    assert_eq!(complete(&mock, ask(json!({}))).await, invalid("the prompt exceeds the context"));
    assert_eq!(complete(&mock, ask(json!({}))).await, invalid("the prompt exceeds the context"));
    let streamed = ask(json!({"stream": true}));
    assert_eq!(complete(&mock, streamed).await, invalid("No user query found in messages."));

    // Images named by digest that the worker does not keep: their own error type, for the client to send their bytes, streamed or not.
    let gone = "Straydog does not hold 1 of the images named by digest (sha256:ab); send their bytes";
    let not_held = json!({"event": "error", "message": gone, "fatal": false, "kind": "image_not_held"});
    let mock = Mock::new(vec![Script::Events(vec![not_held.clone()]), Script::Events(vec![not_held])]);
    assert_eq!(complete(&mock, ask(json!({}))).await, refused(400, "image_not_held", gone));
    assert_eq!(complete(&mock, ask(json!({"stream": true}))).await, refused(400, "image_not_held", gone));
}

#[tokio::test]
async fn oversized_bodies_are_refused() {
    let mock = Mock::new(Vec::new());
    let large = format!(r#"{{"messages": "{}"}}"#, "a".repeat(64 * 1024 * 1024));
    let too_large = refused(413, "invalid_request_error", "request body too large");
    assert_eq!(fetch(app(&mock), chat(large)).await, too_large);
    let mut declared = chat("{}");
    declared.headers_mut().insert("content-length", "68000000".parse().unwrap());
    assert_eq!(fetch(app(&mock), declared).await, too_large);
}

#[tokio::test]
async fn the_key_guards_everything_but_health() {
    let mock = Mock::new(vec![Script::Events(vec![done("stop")])]);
    let mut settings = config();
    settings.api_key = Some("sk-local".into());
    let app = router(mock.clone(), settings);
    let with_key = |mut request: Request<Body>, authorization: &str| {
        request.headers_mut().insert("authorization", authorization.parse().unwrap());
        request
    };
    let unauthorized = refused(401, "authentication_error", "invalid API key");
    assert_eq!(fetch(app.clone(), get("/health")).await.0, StatusCode::OK);
    for path in ["/v1/models", "/props", "/slots"] {
        assert_eq!(fetch(app.clone(), get(path)).await, unauthorized, "{path}");
    }
    for authorization in ["Bearer sk-wrong", "Bearer sk-loca", "Basic sk-local", "sk-local", "Bearer"] {
        let request = with_key(get("/v1/models"), authorization);
        assert_eq!(fetch(app.clone(), request).await, unauthorized, "{authorization}");
    }
    assert_eq!(fetch(app.clone(), with_key(get("/v1/models"), "bearer  sk-local ")).await.0, StatusCode::OK);
    assert_eq!(fetch(app.clone(), chat(ask(json!({})).to_string())).await, unauthorized);
    assert!(mock.requests().is_empty());
    let request = with_key(chat(ask(json!({})).to_string()), "Bearer sk-local");
    assert_eq!(fetch(app.clone(), request).await.0, StatusCode::OK);

    // Without a key, nothing is asked.
    assert_eq!(fetch(router(mock, config()), get("/v1/models")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn health_and_models_follow_the_engine() {
    let mock = Mock::new(Vec::new());
    let progress = json!({"stage": "weights", "done": 3, "total": 10});
    mock.set_state(EngineState::Loading { progress: progress.clone() });
    let mut loading = refused(503, "unavailable_error", "Loading model");
    loading.1["status"] = "loading".into();
    loading.1["progress"] = progress;
    assert_eq!(fetch(app(&mock), get("/health")).await, loading);
    let (_, models) = fetch(app(&mock), get("/v1/models")).await;
    assert_eq!(models, json!({"object": "list", "data": [{
        "id": "Qwen3.8-Flash-Next-IQ3_S", "object": "model", "created": 1_760_000_000, "owned_by": "straydog",
        "meta": {"n_ctx": 262144, "quantization": "IQ3_S", "ready": false, "vision": false, "suppress": ["not_cp932_han"],
                 "tool_writing": true, "reasoning_off": true, "image_digests": true, "latest_reminder": false,
                 "system_after_first": null}}]}));
    for path in ["/props", "/slots"] {
        assert_eq!(fetch(app(&mock), get(path)).await, refused(503, "unavailable_error", "Loading model"), "{path}");
    }

    mock.set_state(EngineState::ready_single(131072, 3, true,
                                             json!({"resident": true, "host_kv": false, "system_after_first": false})));
    assert_eq!(fetch(app(&mock), get("/health")).await, (StatusCode::OK, json!({"status": "ok"})));
    let (_, models) = fetch(app(&mock), get("/v1/models")).await;
    assert_eq!(models["data"][0]["meta"], json!({"n_ctx": 131072, "quantization": "IQ3_S", "ready": true, "vision": false, "suppress": ["not_cp932_han"],
                                                 "tool_writing": true, "reasoning_off": true, "image_digests": true, "latest_reminder": false, "system_after_first": false,
                                                 "placement": {"resident": true, "host_kv": false, "system_after_first": false}}));
    // llama-server's endpoints, where its clients read the context.
    let slot = json!({"id": 0, "n_ctx": 131072, "speculative": true, "is_processing": true,
                      "params": {"n_predict": -1, "seed": 0, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
                                 "min_p": 0.0, "presence_penalty": 0.0, "speculative.n_max": 3}});
    let (status, props) = fetch(app(&mock), get("/props")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(props, json!({"default_generation_settings": slot, "total_slots": 1,
                             "model_alias": "Qwen3.8-Flash-Next-IQ3_S", "modalities": {"vision": false, "audio": false},
                             "suppress": ["not_cp932_han"], "tool_writing": true, "reasoning_off": true, "image_digests": true, "latest_reminder": false,
                             "system_after_first": false, "build_info": concat!("straydog-", env!("CARGO_PKG_VERSION")), "is_sleeping": false}));
    assert_eq!(fetch(app(&mock), get("/slots")).await, (StatusCode::OK, json!([slot])));

    // Multi-slot state reports total_slots and per-slot real n_ctx / is_processing.
    mock.set_state(EngineState::Ready {
        context: 131072,
        speculative: 3,
        processing: true,
        active: 1,
        queued: 2,
        total_slots: 2,
        effective_parallel: 2,
        slot_context: 65536,
        pressure: "none".into(),
        slot_layout: "fixed_split".into(),
        concurrency_mode: "timeslice".into(),
        placement: json!({"resident": true, "host_kv": false, "system_after_first": false}),
    });
    let (status, multi_props) = fetch(app(&mock), get("/props")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(multi_props["total_slots"], 2);
    assert_eq!(multi_props["default_generation_settings"]["n_ctx"], 65536);
    let (status, multi_slots) = fetch(app(&mock), get("/slots")).await;
    assert_eq!(status, StatusCode::OK);
    let arr = multi_slots.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!((arr[0]["id"].as_u64(), arr[0]["n_ctx"].as_u64(), arr[0]["is_processing"].as_bool()), (Some(0), Some(65536), Some(true)));
    assert_eq!((arr[1]["id"].as_u64(), arr[1]["n_ctx"].as_u64(), arr[1]["is_processing"].as_bool()), (Some(1), Some(65536), Some(false)));

    mock.set_state(EngineState::Failed("the GPU stopped responding".into()));
    let mut failed = refused(500, "server_error", "the GPU stopped responding");
    failed.1["status"] = "error".into();
    assert_eq!(fetch(app(&mock), get("/health")).await, failed);
    // With a key, a request without it is told that the engine failed, and not what it said: that names the model and the worker's last words.
    let mut keyed = config();
    keyed.api_key = Some("sk-local".into());
    let mut told_less = refused(500, "server_error", "the engine failed to start");
    told_less.1["status"] = "error".into();
    assert_eq!(fetch(router(mock.clone(), keyed.clone()), get("/health")).await, told_less);
    let mut with_key = get("/health");
    with_key.headers_mut().insert("authorization", "Bearer sk-local".parse().unwrap());
    assert_eq!(fetch(router(mock.clone(), keyed), with_key).await, failed);

    assert_eq!(fetch(app(&mock), get("/v1/nothing")).await, refused(404, "not_found_error", "no such route"));
    let wrong_method = refused(405, "invalid_request_error", "method not allowed");
    assert_eq!(fetch(app(&mock), get("/v1/chat/completions")).await, wrong_method);
}

#[tokio::test]
async fn loading_and_busy_engines_answer_503() {
    let mock = Mock::new(vec![
        Script::Refuse(SubmitError::Busy("Straydog generation queue is full".into())),
        Script::Refuse(SubmitError::Unavailable("Straydog is restarting".into())),
    ]);
    mock.set_state(EngineState::Loading { progress: json!({}) });
    assert_eq!(complete(&mock, ask(json!({}))).await, refused(503, "unavailable_error", "Loading model"));
    mock.set_state(EngineState::Failed("the worker exited".into()));
    assert_eq!(complete(&mock, ask(json!({}))).await, refused(503, "unavailable_error", "the worker exited"));
    assert!(mock.requests().is_empty());

    mock.set_state(EngineState::ready_single(131072, 0, false, json!({})));
    let busy = refused(503, "server_busy", "Straydog generation queue is full");
    assert_eq!(complete(&mock, ask(json!({}))).await, busy);
    let restarting = refused(503, "unavailable_error", "Straydog is restarting");
    assert_eq!(complete(&mock, ask(json!({"stream": true}))).await, restarting);
}

#[tokio::test]
async fn engine_failures_before_and_after_the_first_byte() {
    let gpu_fault = refused(500, "server_error", "GPU fault");
    let unfinished = refused(500, "server_error", "Straydog generation ended without a terminal event");
    let mock = Mock::new(vec![
        Script::Events(vec![failure("GPU fault", true)]),
        Script::Events(vec![failure("GPU fault", true)]),
        Script::Events(vec![delta("Hel"), failure("GPU fault", true)]),
        Script::Events(vec![delta("Hel"), failure("GPU fault", true)]),
        Script::Events(vec![delta("Hel")]),
        Script::Events(vec![delta("Hel")]),
        Script::Events(vec![progress(1, 2), failure("GPU fault", true)]),
    ]);
    let quick = || ask(json!({"reasoning_effort": "none"}));
    // Before any output, the status says it.
    assert_eq!(complete(&mock, quick()).await, gpu_fault);
    let mut body = quick();
    body["stream"] = true.into();
    assert_eq!(complete(&mock, body).await, gpu_fault);
    // A JSON answer has sent nothing until the end.
    assert_eq!(complete(&mock, quick()).await, gpu_fault);
    // A stream that has begun ends with an error event.
    let (status, events) = stream(&mock, quick()).await;
    assert_eq!(status, StatusCode::OK);
    let [Sse::Chunk(first), Sse::Error(error)] = &events[..] else { panic!("{events:?}") };
    assert_eq!(first["choices"][0]["delta"], json!({"role": "assistant", "content": "Hel"}));
    assert_eq!(error, &gpu_fault.1);
    // A generation that ends without its terminal event failed.
    assert_eq!(complete(&mock, quick()).await, unfinished);
    let (_, events) = stream(&mock, quick()).await;
    assert_eq!(events.last(), Some(&Sse::Error(unfinished.1)));
    // Progress is output: an error after it arrives in the stream.
    let (status, events) = stream(&mock, quick()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(events, [Sse::Comment("prefill 1/2".into()), Sse::Error(gpu_fault.1)]);
}

fn timeout<F: IntoFuture>(future: F) -> tokio::time::Timeout<F::IntoFuture> {
    tokio::time::timeout(Duration::from_secs(5), future)
}

/// A raw HTTP/1.1 request on a real connection, so that the client can go away.
async fn connect(mock: &Arc<Mock>, body: Value) -> tokio::net::TcpStream {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(axum::serve(listener, app(mock)).into_future());
    let mut connection = tokio::net::TcpStream::connect(address).await.unwrap();
    let body = body.to_string();
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: {address}\r\ncontent-type: application/json\r\n\
                        content-length: {}\r\n\r\n", body.len());
    connection.write_all((head + &body).as_bytes()).await.unwrap();
    connection
}

#[tokio::test]
async fn a_client_that_disconnects_cancels_its_generation() {
    // Streaming: the client reads the first chunk and leaves.
    let mock = Mock::new(vec![Script::Hang(vec![delta("Hello")])]);
    let mut connection = connect(&mock, ask(json!({"stream": true, "reasoning_effort": "none"}))).await;
    let mut received = Vec::new();
    while !String::from_utf8_lossy(&received).contains("Hello") {
        let mut buffer = [0u8; 4096];
        let read = connection.read(&mut buffer).await.unwrap();
        assert!(read > 0, "the server closed the stream");
        received.extend_from_slice(&buffer[..read]);
    }
    drop(connection);
    timeout(mock.dropped.notified()).await.expect("the generation is cancelled");

    // Non-streaming: the client leaves while the answer is collected.
    let mock = Mock::new(vec![Script::Hang(vec![delta("Hello")])]);
    let connection = connect(&mock, ask(json!({"reasoning_effort": "none"}))).await;
    timeout(mock.submitted.notified()).await.expect("the request reaches the engine");
    drop(connection);
    timeout(mock.dropped.notified()).await.expect("the generation is cancelled");
}

/// A DeepSeek-V4.1 server: its own reasoning levels, the card left to the worker (which reports
/// it), and DSML tool calls turned into structured ones.
#[tokio::test]
async fn a_dsml_model_gets_its_own_levels_card_and_tool_calls() {
    // (the reasoning quotes the tag: its end is the worker's reasoning_end, not that text)
    let text = "Reading.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n\
                <｜DSML｜ parameter name=\"path\" string=\"true\">main.rs</｜DSML｜ parameter>\n\
                <｜DSML｜ parameter name=\"limit\" string=\"false\">50</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let (first, rest) = text.split_at(text.find("<｜DSML｜ invoke").unwrap());
    let mock = Mock::new(vec![Script::Events(vec![delta("Need the file; after `</think>`"), delta(" the answer."), reasoning_end(),
                                                  delta(first), delta(rest), done("stop")]),
                              Script::Events(vec![delta("Hi"), done("stop")])]);
    mock.set_state(EngineState::ready_single(65536, 0, false,
                                             json!({"sampling": {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
                                                                 "presence_penalty": 0.0}})));
    let app = || router(mock.clone(), ApiConfig { markup: Markup::Dsml, ..config() });
    let (status, body) = fetch(app(), chat(ask(json!({"tools": read_file(), "reasoning_effort": "xhigh", "top_p": 0.9})).to_string())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!((message["reasoning_content"].as_str(), message["content"].as_str()),
               (Some("Need the file; after `</think>` the answer."), Some("Reading.")));
    let call = &message["tool_calls"][0]["function"];
    assert_eq!((call["name"].as_str(), call["arguments"].as_str()), (Some("read_file"), Some(r#"{"path": "main.rs", "limit": 50}"#)));
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let request = &mock.requests()[0];
    assert_eq!(request.get("reasoning_effort"), Some(&pyjson::Value::Str("max".into())));
    // What the request leaves out stays null for the worker's card; what it gives is kept.
    assert_eq!(request.get("temperature"), Some(&pyjson::Value::Null));
    assert_eq!(request.get("top_p"), Some(&pyjson::Value::Float(0.9)));
    let (status, _) = fetch(app(), chat(ask(json!({"chat_template_kwargs": {"reasoning_effort": "xhigh"}})).to_string())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = fetch(app(), chat(ask(json!({"chat_template_kwargs": {"reasoning_effort": "max", "enable_thinking": false}})).to_string())).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(mock.requests()[1].get("thinking"), Some(&pyjson::Value::Bool(false)));
    let (_, props) = fetch(app(), get("/props")).await;
    assert_eq!((props["default_generation_settings"]["params"]["top_k"].as_u64(), props["default_generation_settings"]["params"]["top_p"].as_f64()),
               (Some(0), Some(1.0)));
}

/// A DSML reply that writes its calls in its thinking and ends there, with no `</think>` before them (DeepSeek-V4.1 did so for one of
/// Dogmind's first requests 2 to 9 times in 20): the whole block of calls at the reasoning's end is the reply's calls; a block the
/// thinking goes on after, or a reply cut by its token limit, is left as reasoning.
#[tokio::test]
async fn a_dsml_reply_that_ends_in_its_thinking_on_its_calls_makes_them() {
    let block = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read_file\">\n\
                 <｜DSML｜ parameter name=\"path\" string=\"true\">main.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let (first, rest) = block.split_at(block.find("<｜DSML｜ invoke").unwrap());
    let mock = Mock::new(vec![Script::Events(vec![delta(" Let me look at the files."), delta(first), delta(rest), done("stop")]),
                              Script::Events(vec![delta(" Maybe:"), delta(block), delta("\n\nNo, first the tests."), done("stop")]),
                              Script::Events(vec![delta(" Let me look."), delta(block), done("length")])]);
    let app = || router(mock.clone(), ApiConfig { markup: Markup::Dsml, ..config() });
    let (status, body) = fetch(app(), chat(ask(json!({"tools": read_file()})).to_string())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let call = &body["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!((call["name"].as_str(), call["arguments"].as_str()), (Some("read_file"), Some(r#"{"path": "main.rs"}"#)), "{body}");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert!(body["choices"][0]["message"]["reasoning_content"].as_str().unwrap().starts_with(" Let me look at the files."), "{body}");
    for (index, reason) in [(1, "stop"), (2, "length")] {
        let (status, body) = fetch(app(), chat(ask(json!({"tools": read_file()})).to_string())).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body["choices"][0]["message"]["tool_calls"].is_null(), "reply {index}: {body}");
        assert_eq!(body["choices"][0]["finish_reason"], reason, "reply {index}");
    }
    // A malformed DSML block at the end of unclosed reasoning must not be duplicated into content.
    let malformed = "\n\n<｜DSML｜ calls>\nnot an invoke\n</｜DSML｜ calls>";
    let mock = Mock::new(vec![Script::Events(vec![delta("Thinking."), delta(malformed), done("stop")])]);
    let (status, body) = fetch(router(mock, ApiConfig { markup: Markup::Dsml, ..config() }), chat(ask(json!({"tools": read_file()})).to_string())).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["choices"][0]["message"]["tool_calls"].is_null(), "{body}");
    assert_eq!(body["choices"][0]["message"]["content"].as_str(), Some(""), "{body}");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"].as_str(), Some(&format!("Thinking.{malformed}")[..]), "{body}");
}

/// A streamed body with what the server draws at random (the ids) and the clock (`created`) replaced.
fn normalized(body: &str) -> String {
    fn after(text: &str, marker: &str, keep: impl Fn(char) -> bool, with: &str) -> String {
        let (mut out, mut rest) = (String::new(), text);
        while let Some(at) = rest.find(marker) {
            let end = at + marker.len();
            out.push_str(&rest[..end]);
            let tail = &rest[end..];
            out.push_str(with);
            rest = &tail[tail.find(|c| !keep(c)).unwrap_or(tail.len())..];
        }
        out.push_str(rest);
        out
    }
    let body = after(body, "chatcmpl-", |c| c.is_ascii_hexdigit(), "ID");
    let body = after(&body, "call_", |c| c.is_ascii_hexdigit(), "ID");
    after(&body, "\"created\":", |c| c.is_ascii_digit(), "0")
}

/// The whole body of a streamed request, normalized.
async fn streamed_body(events: Vec<Value>, fields: Value) -> String {
    let mock = Mock::new(vec![Script::Events(events)]);
    let mut body = ask(fields);
    body["stream"] = true.into();
    let (status, kind, text) = send(app(&mock), chat(body.to_string())).await;
    assert_eq!((status, kind.as_str()), (StatusCode::OK, "text/event-stream"));
    normalized(&text)
}

fn tool_calling_events() -> Vec<Value> {
    vec![
        progress(512, 1024),
        delta("Let me check"),
        delta(" the file.\n"),
        reasoning_end(),
        delta("\n\nReading it"),
        delta(" now.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n"),
        delta("<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/"),
        delta("lib \"two\".rs\nline\n</param"),
        delta("eter>\n</function>\n</tool_call>"),
        done("stop"),
    ]
}

/// A request that does not ask for the calls as they are written streams what it always has: the whole body, byte for byte (the
/// ids and the clock aside), as the server streamed it before the option existed (`tests/golden/`).
#[tokio::test]
async fn a_request_that_does_not_ask_streams_what_it_always_has() {
    let usage = streamed_body(tool_calling_events(), json!({"tools": read_file(), "stream_options": {"include_usage": true}})).await;
    assert_eq!(usage, include_str!("golden/tool_calls_usage.sse").replace("\r\n", "\n"));
    let plain = streamed_body(tool_calling_events(), json!({"tools": read_file()})).await;
    assert_eq!(plain, include_str!("golden/tool_calls.sse").replace("\r\n", "\n"));
    assert!(!plain.contains("straydog_tool_writing"));
    // (asking for nothing is not asking)
    for straydog in [json!({}), json!({"tool_writing": false}), json!({"tool_writing": null}), json!({"checkpoint": true})] {
        let body = streamed_body(tool_calling_events(), json!({"tools": read_file(), "straydog": straydog})).await;
        assert_eq!(body, plain);
    }
}

/// A streaming client with tools that asks gets the pieces of a call being written in a field of its own, and the same stream
/// beside them: the calls it ends with are the ones it gets without asking.
#[tokio::test]
async fn a_client_that_asks_gets_the_calls_as_they_are_written() {
    let run = |straydog: Value| async move {
        let mock = Mock::new(vec![Script::Events(tool_calling_events())]);
        let mut fields = json!({"tools": read_file()});
        if !straydog.is_null() {
            fields["straydog"] = straydog;
        }
        let (status, events) = stream(&mock, ask(fields)).await;
        assert_eq!(status, StatusCode::OK);
        (events, mock.requests())
    };
    let ((asking, asked_request), (plain, plain_request)) = (run(json!({"tool_writing": true})).await, run(Value::Null).await);
    // the worker never hears of it
    assert_eq!(pyjson::dumps(&asked_request[0]), pyjson::dumps(&plain_request[0]));

    // the chunks that carry pieces, in order: before the calls themselves
    let mut asked = deltas(&asking);
    // (a chunk as it is written: the name of the call alone, then what its arguments are so far)
    let example = asked.iter().find(|delta| delta.get("straydog_tool_writing").is_some()).unwrap();
    assert_eq!(example, &json!({"straydog_tool_writing": [{"index": 0, "name": "read_file", "arguments": ""},
                                                          {"index": 0, "arguments": r#"{"path": "src/main.rs"#}]}));
    let (mut shown, mut at) = (Vec::new(), Vec::new());
    for (position, delta) in asked.iter_mut().enumerate() {
        if let Some(pieces) = delta.as_object_mut().and_then(|fields| fields.remove("straydog_tool_writing")) {
            shown.push(pieces);
            at.push(position);
        }
    }
    let name = |index: u64| json!({"index": index, "name": "read_file", "arguments": ""});
    assert_eq!(shown, [
        json!([name(0), {"index": 0, "arguments": r#"{"path": "src/main.rs"#}]),
        json!([{"index": 0, "arguments": r#"", "limit": 50}"#}, name(1), {"index": 1, "arguments": r#"{"path": "src/"#}]),
        json!([{"index": 1, "arguments": r#"lib \"two\".rs\nline"#}]),
        json!([{"index": 1, "arguments": r#""}"#}]),
    ]);
    let calls_at = asked.iter().position(|delta| delta.get("tool_calls").is_some()).unwrap();
    assert!(at.iter().all(|position| *position < calls_at), "the pieces come before the calls");

    // what is left is the stream without the option: the same chunks, but those that held only pieces
    let mut without = deltas(&plain);
    let mut kept: Vec<Value> = asked.iter().enumerate().filter(|(position, delta)| !(at.contains(position) && **delta == json!({}))).map(|(_, d)| d.clone()).collect();
    for list in [&mut kept, &mut without] {
        for delta in list.iter_mut() {
            if let Some(calls) = delta.get_mut("tool_calls") {
                fix_ids(calls);
            }
        }
    }
    assert_eq!(kept, without);
    // the pieces, joined, are what the calls end with
    let ended: Vec<String> = without.iter().filter_map(|delta| delta.get("tool_calls")).flat_map(|calls| calls.as_array().unwrap())
        .map(|call| call["function"]["arguments"].as_str().unwrap().to_string()).collect();
    let joined = |index: u64| -> String {
        shown.iter().flat_map(|pieces| pieces.as_array().unwrap()).filter(|piece| piece["index"] == index)
            .map(|piece| piece["arguments"].as_str().unwrap()).collect()
    };
    assert_eq!(ended, [joined(0), joined(1)]);
    assert_eq!(ended[1], r#"{"path": "src/lib \"two\".rs\nline"}"#);
    // and the finish is the same
    let finish = |events: &[Sse]| chunks(events).last().map(|chunk| chunk["choices"][0]["finish_reason"].clone());
    assert_eq!((finish(&asking), finish(&plain)), (Some(json!("tool_calls")), Some(json!("tool_calls"))));
}

/// Pieces are for a stream with tools: a client that asks otherwise gets the answer it would get without asking.
#[tokio::test]
async fn the_option_is_ignored_without_a_stream_or_tools() {
    let events = || vec![delta("Reading.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>"), done("stop")];
    let no_think = json!({"chat_template_kwargs": {"enable_thinking": false}});
    let with = |extra: Value| {
        let mut fields = json!({"tools": read_file(), "chat_template_kwargs": no_think["chat_template_kwargs"]});
        for (key, value) in extra.as_object().unwrap() {
            fields[key] = value.clone();
        }
        ask(fields)
    };
    let (status, mut plain) = complete(&Mock::new(vec![Script::Events(events())]), with(json!({}))).await;
    let (asking_status, mut asking) = complete(&Mock::new(vec![Script::Events(events())]), with(json!({"straydog": {"tool_writing": true}}))).await;
    assert_eq!((status, asking_status), (StatusCode::OK, StatusCode::OK));
    for body in [&mut plain, &mut asking] {
        fix_ids(&mut body["choices"][0]["message"]["tool_calls"]);
        body["id"] = "id".into();
        body["created"] = 0.into();
    }
    assert_eq!(asking, plain);
    assert_eq!(asking["choices"][0]["finish_reason"], "tool_calls");
    assert!(!asking.to_string().contains("straydog_tool_writing"));
    // (streamed, with no tools: the markup is text)
    let body = streamed_body(events(), json!({"straydog": {"tool_writing": true}, "chat_template_kwargs": no_think["chat_template_kwargs"]})).await;
    assert!(!body.contains("straydog_tool_writing"));
    assert_eq!(body, streamed_body(events(), no_think).await);
}

/// Muse-Glimmer and NemoChonk advertise `tool_writing: true` and stream `straydog_tool_writing`
/// pieces as tool calls are written, whereas retired Inkling advertises `tool_writing: false`.
#[tokio::test]
async fn muse_glimmer_and_nemochonk_stream_tool_writing_and_models_meta_matches() {
    for (markup, expected) in [
        (Markup::MuseGlimmer, true),
        (Markup::NemoChonk, true),
        (Markup::Inkling, false),
    ] {
        let mock = Mock::new(vec![]);
        let mut cfg = config();
        cfg.markup = markup;
        let app = router(mock, cfg);
        let (status, _, body) = send(app.clone(), Request::builder().uri("/v1/models").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::OK);
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["data"][0]["meta"]["tool_writing"], json!(expected), "{markup:?} /v1/models");
        let (status, _, body) = send(app, Request::builder().uri("/props").body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::OK);
        let parsed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["tool_writing"], json!(expected), "{markup:?} /props");
    }

    // Muse-Glimmer SSE stream with tool_writing: true
    let muse_events = vec![
        delta(" to=self"),
        json!({"event": "muse_control", "kind": "message"}),
        delta("Plan."),
        json!({"event": "muse_control", "kind": "eom"}),
        json!({"event": "muse_control", "kind": "start"}),
        delta("assistant to=user"),
        json!({"event": "muse_control", "kind": "message"}),
        delta("Making file."),
        json!({"event": "muse_control", "kind": "eom"}),
        json!({"event": "muse_control", "kind": "start"}),
        delta("assistant to=read_file"),
        json!({"event": "muse_control", "kind": "message"}),
        delta("<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/"),
        delta("main.rs</atem:parameter>\n<atem:parameter name=\"limit\">50</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"),
        json!({"event": "muse_control", "kind": "eot"}),
        done("stop"),
    ];
    let mock = Mock::new(vec![Script::Events(muse_events)]);
    let mut cfg = config();
    cfg.markup = Markup::MuseGlimmer;
    let app = router(mock, cfg);
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(ask(json!({"stream": true, "tools": read_file(), "straydog": {"tool_writing": true}})).to_string()))
        .unwrap();
    let (status, _, raw) = send(app, request).await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(&raw);
    let ds = deltas(&events);
    let writing_positions: Vec<usize> = ds.iter().enumerate().filter_map(|(i, d)| d.get("straydog_tool_writing").map(|_| i)).collect();
    let calls_at = ds.iter().position(|d| d.get("tool_calls").is_some()).expect("final tool_calls");
    assert!(!writing_positions.is_empty(), "Muse-Glimmer must emit straydog_tool_writing");
    assert!(writing_positions.iter().all(|&p| p < calls_at));
    let joined: String = ds.iter().filter_map(|d| d.get("straydog_tool_writing").and_then(Value::as_array)).flatten()
        .map(|p| p["arguments"].as_str().unwrap_or("")).collect();
    assert_eq!(joined, ds[calls_at]["tool_calls"][0]["function"]["arguments"].as_str().unwrap());

    // NemoChonk SSE stream with tool_writing: true
    let nemo_events = vec![
        json!({"event": "nemo_control", "kind": "think_open"}),
        delta("Plan."),
        json!({"event": "nemo_control", "kind": "think_close"}),
        delta("Reading."),
        json!({"event": "nemo_control", "kind": "tool_calls"}),
        delta("read_file"),
        json!({"event": "nemo_control", "kind": "args"}),
        delta("{\"path\":\"src/"),
        delta("main.rs\"}"),
        done("stop"),
    ];
    let mock = Mock::new(vec![Script::Events(nemo_events)]);
    let mut cfg = config();
    cfg.markup = Markup::NemoChonk;
    let app = router(mock, cfg);
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(ask(json!({"stream": true, "tools": read_file(), "straydog": {"tool_writing": true}})).to_string()))
        .unwrap();
    let (status, _, raw) = send(app, request).await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(&raw);
    let ds = deltas(&events);
    let writing_positions: Vec<usize> = ds.iter().enumerate().filter_map(|(i, d)| d.get("straydog_tool_writing").map(|_| i)).collect();
    let calls_at = ds.iter().position(|d| d.get("tool_calls").is_some()).expect("final tool_calls");
    assert!(writing_positions.len() >= 2, "NemoChonk must stream tool name and argument pieces");
    assert!(writing_positions.iter().all(|&p| p < calls_at));
    let first_piece = &ds[writing_positions[0]]["straydog_tool_writing"][0];
    assert_eq!(first_piece["name"], json!("read_file"));
    let joined: String = ds.iter().filter_map(|d| d.get("straydog_tool_writing").and_then(Value::as_array)).flatten()
        .map(|p| p["arguments"].as_str().unwrap_or("")).collect();
    assert_eq!(joined, "{\"path\":\"src/main.rs\"}");
}
