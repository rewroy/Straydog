//! The OpenAI-compatible HTTP API (docs/DESIGN.md §6) over an [`Engine`]: the server's
//! runtime, which owns the isolated worker.
//!
//! `GET /health` needs no key; `GET /v1/models`, `POST /v1/chat/completions` and
//! llama-server's `GET /props` and `GET /slots` need the Bearer key once one is configured. A chat completion request becomes a worker request
//! ([`WorkerRequest`]); the worker's raw template text comes back as reasoning, answer and
//! structured tool calls.

mod answer;
mod request;

use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_LENGTH};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use futures::future::BoxFuture;
use futures::stream::{BoxStream, StreamExt};
use serde_json::json;
use straydog_engine::pyjson;
pub use straydog_engine::reply::Markup;
use straydog_engine::constraint::NOT_CP932_HAN;
use straydog_engine::sampling::Sampling;
use subtle::ConstantTimeEq;

pub use request::ReasoningEffort;

/// The engine as the API sees it.
pub trait Engine: Send + Sync + 'static {
    fn state(&self) -> EngineState;

    /// Start a generation for a worker request body (see [`WorkerRequest`]). The events end
    /// with a `done` or `error` event; dropping the stream cancels the generation.
    fn generate(&self, request: pyjson::Value) -> BoxFuture<'static, Result<Generation, SubmitError>>;
}

/// A running generation.
pub struct Generation {
    /// Worker events as JSON objects: `{"event": "delta", "content"}`, `{"event": "progress",
    /// "done", "total"}`, `{"event": "done", "finish_reason", "usage": {"prompt_tokens",
    /// "completion_tokens", "total_tokens", "cached_tokens"}, "timings"}` or `{"event":
    /// "error", "message", "fatal"}`. A non-fatal error is the request's fault (400), a fatal
    /// one the engine's (500).
    pub events: BoxStream<'static, serde_json::Value>,
    /// Ask the worker to end early (a stop string matched); its `done` event still follows.
    pub interrupt: Box<dyn Fn() + Send + Sync>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineState {
    /// `progress` is shown as is by `/health`.
    Loading { progress: serde_json::Value },
    /// `context` in tokens; `speculative` MTP drafts per step (0: none); `processing` while a
    /// generation runs or waits; concurrency fields report active/queued counts, total & effective
    /// parallel slots, per-slot context limit, pressure state (`"none"` / `"ram"` / `"vram_experts"`),
    /// slot layout (`"single"` / `"independent_full"` / `"fixed_split"` / `"per_slot_lent"`), and
    /// execution mode (`"serial"` / `"timeslice"` / `"batched"` / `"multi_instance"`).
    /// `placement` is shown as is by `/v1/models`.
    Ready {
        context: u64,
        speculative: u64,
        processing: bool,
        active: usize,
        queued: usize,
        total_slots: usize,
        effective_parallel: usize,
        slot_context: u64,
        pressure: String,
        slot_layout: String,
        concurrency_mode: String,
        placement: serde_json::Value,
    },
    Failed(String),
}

impl EngineState {
    /// Convenience constructor for single-slot serial ready state (used in tests and single-slot fallbacks).
    pub fn ready_single(context: u64, speculative: u64, processing: bool, placement: serde_json::Value) -> Self {
        Self::Ready {
            context,
            speculative,
            processing,
            active: usize::from(processing),
            queued: 0,
            total_slots: 1,
            effective_parallel: 1,
            slot_context: context,
            pressure: "none".into(),
            slot_layout: "single".into(),
            concurrency_mode: "serial".into(),
            placement,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// The bounded queue is full (503).
    Busy(String),
    /// The request cannot run (400).
    Invalid(String),
    /// Loading or failed (503).
    Unavailable(String),
}

/// The worker request body, built from an OpenAI request with Python-compatible JSON
/// (`messages` and `tools` keep the client's numbers, key order and strings exactly):
/// `{"messages": [...], "tools": [...] | null, "max_tokens": n | null, "temperature": t,
/// "top_k": k, "top_p": p, "min_p": p, "presence_penalty": x, "seed": n, "thinking": bool,
/// "reasoning_effort": "low" | "medium" | "xhigh",
/// "checkpoint": bool}`, and `"suppress": "not_cp932_han"` and `"reasoning": false` (`straydog.reasoning`) only when asked for.
/// `straydog.tool_writing` is the API's own: it never reaches the worker. `"request_id"` follows only when the
/// client sent one ([`REQUEST_ID`]): the worker reads nothing of it, and the server's log line for the request names it.
///
/// Each message keeps, in the client's order, the fields the template reads or a client
/// sends back (`role`, `content`, `name`, `tool_call_id`, `tool_calls`,
/// `reasoning_content`) that are not null; a developer message is a system one, and text
/// parts are joined into one string as the template would render them.
pub struct WorkerRequest;

/// What the API takes from the server's settings (docs/DESIGN.md §5).
#[derive(Clone)]
pub struct ApiConfig {
    /// The model id in `/v1/models` and in every answer (`--alias`).
    pub model_id: String,
    /// The configured context in tokens, shown as `n_ctx` until the engine reports its own.
    pub context: u64,
    /// The bundle's quantization, e.g. `IQ3_S`.
    pub quantization: String,
    /// The Bearer key every route but `/health` then requires (`--api-key`).
    pub api_key: Option<String>,
    /// Sampling when a request gives none (`--temp`, `--top-k`, ...).
    pub sampling: SamplingDefaults,
    /// The sampling seed when a request gives none (`--seed`); unset, a fresh one each time.
    pub seed: Option<u64>,
    /// The reasoning when a request gives none (`--reasoning-effort`).
    pub reasoning_effort: ReasoningEffort,
    /// The model's `created` time in Unix seconds: when the server started.
    pub created: u64,
    /// The model family's template: its reasoning levels and reply markup.
    pub markup: Markup,
}

/// The server's sampling settings: each one set applies to every request that gives none, and
/// each one unset follows the model card for the request's mode (thinking or not).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub presence_penalty: Option<f64>,
}

impl SamplingDefaults {
    pub fn resolve(&self, thinking: bool) -> Sampling {
        self.resolve_with(Sampling::recommended(thinking))
    }

    /// Each setting, else the given model card's.
    pub fn resolve_with(&self, card: Sampling) -> Sampling {
        Sampling {
            temperature: self.temperature.unwrap_or(card.temperature),
            top_k: self.top_k.unwrap_or(card.top_k),
            top_p: self.top_p.unwrap_or(card.top_p),
            min_p: self.min_p.unwrap_or(card.min_p),
            presence_penalty: self.presence_penalty.unwrap_or(card.presence_penalty),
        }
    }
}

/// The largest request body.
pub const BODY_LIMIT: usize = 64 * 1024 * 1024;
/// How long a request body may go without a byte: a client that stopped halfway (or never meant to finish) is answered 408 and its
/// connection let go, not held with its buffered part for as long as it keeps the socket open.
pub const BODY_STALL: std::time::Duration = std::time::Duration::from_secs(30);

/// The error `type` of a request that names by digest (`sha256:`) images the worker no longer keeps: the client sends it again with their bytes.
pub const IMAGE_NOT_HELD: &str = "image_not_held";
/// What a request sees while the model loads (llama-server's wording).
const LOADING: &str = "Loading model";

/// The routes over one engine.
pub fn router(engine: Arc<dyn Engine>, config: ApiConfig) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .fallback(|| async { ApiError::new(StatusCode::NOT_FOUND, "not_found_error", "no such route") })
        .method_not_allowed_fallback(|| async {
            ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "invalid_request_error", "method not allowed")
        })
        .with_state(Arc::new(Api { engine, config }))
}

struct Api {
    engine: Arc<dyn Engine>,
    config: ApiConfig,
}

impl Api {
    fn authorize(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        if authorized(self.config.api_key.as_deref(), headers) {
            Ok(())
        } else {
            Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
        }
    }

    /// The engine's state once it is ready: 503 while it loads or after it failed.
    fn ready(&self) -> Result<(u64, u64, bool), ApiError> {
        match self.engine.state() {
            EngineState::Ready { context, speculative, processing, .. } => Ok((context, speculative, processing)),
            EngineState::Loading { .. } => Err(ApiError::unavailable(LOADING)),
            EngineState::Failed(message) => Err(ApiError::unavailable(message)),
        }
    }

    /// Whether the model reads images (the worker reports its vision encoder).
    fn vision(&self) -> bool {
        matches!(self.engine.state(), EngineState::Ready { placement, .. } if placement["vision"] == true)
    }

    /// Whether the model's chat template renders the `latest_reminder` role (DeepSeek-V4.1's): a client's own notes beside a user's
    /// message reach the model marked as not the user's.
    fn reminders(&self) -> bool {
        matches!(self.engine.state(), EngineState::Ready { placement, .. } if placement["latest_reminder"] == true)
    }

    /// Whether this model's reply markup streams in-progress tool-call pieces (`straydog.tool_writing`).
    fn tool_writing(&self) -> bool {
        self.config.markup.supports_tool_writing()
    }

    /// Whether the model's chat template takes a system message after the first, where the conversation has it: a client's own notes go so
    /// where it does, and as the user's where it does not (Qwen3.8's refuses one). None until the model is ready, or where the worker did not say.
    fn system_after_first(&self) -> Option<bool> {
        match self.engine.state() {
            EngineState::Ready { placement, .. } => placement["system_after_first"].as_bool(),
            _ => None,
        }
    }

    /// One slot entry as llama-server describes a slot, with its real `n_ctx` (`slot_context` for
    /// `FixedSplit`, full `context` otherwise) and processing status.
    fn slot_at(&self, id: usize, n_ctx: u64, speculative: u64, is_processing: bool) -> serde_json::Value {
        // The defaults of the default reasoning (the card the worker reports, if it does); -1 is
        // llama-server's random seed.
        let sampling = match self.engine.state() {
            EngineState::Ready { placement, .. } if placement["sampling"].is_object() => {
                self.config.sampling.resolve_with(card(&placement["sampling"]))
            }
            _ => self.config.sampling.resolve(self.config.reasoning_effort != ReasoningEffort::None),
        };
        json!({
            "id": id, "n_ctx": n_ctx, "speculative": speculative > 0, "is_processing": is_processing,
            "params": {"n_predict": -1, "seed": self.config.seed.map_or(-1, |seed| seed as i128),
                       "temperature": sampling.temperature, "top_k": sampling.top_k, "top_p": sampling.top_p,
                       "min_p": sampling.min_p, "presence_penalty": sampling.presence_penalty,
                       "speculative.n_max": speculative},
        })
    }

    fn slots_info(&self) -> Result<(usize, Vec<serde_json::Value>), ApiError> {
        match self.engine.state() {
            EngineState::Ready {
                context,
                speculative,
                processing,
                active,
                total_slots,
                slot_context,
                ..
            } => {
                let total = total_slots.max(1);
                let n_ctx = if slot_context > 0 { slot_context } else { context };
                let slots = (0..total)
                    .map(|id| {
                        let busy = if total == 1 { processing || active > 0 } else { id < active };
                        self.slot_at(id, n_ctx, speculative, busy)
                    })
                    .collect();
                Ok((total, slots))
            }
            EngineState::Loading { .. } => Err(ApiError::unavailable(LOADING)),
            EngineState::Failed(message) => Err(ApiError::unavailable(message)),
        }
    }
}

/// A model card the worker reports (`{"temperature", "top_k", "top_p", "min_p", "presence_penalty"}`).
fn card(card: &serde_json::Value) -> Sampling {
    let number = |key: &str, neutral: f64| card[key].as_f64().unwrap_or(neutral);
    Sampling {
        temperature: number("temperature", 1.0),
        top_k: card["top_k"].as_u64().unwrap_or(0) as usize,
        top_p: number("top_p", 1.0),
        min_p: number("min_p", 0.0),
        presence_penalty: number("presence_penalty", 0.0),
    }
}

/// Whether `headers` carry the Bearer `key`, compared in constant time; without a key, every
/// client may call.
pub fn authorized(key: Option<&str>, headers: &HeaderMap) -> bool {
    let Some(key) = key else { return true };
    headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok()?.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .is_some_and(|(_, token)| bool::from(token.trim().as_bytes().ct_eq(key.as_bytes())))
}

/// Why a request is refused before any route, where the server has no API key (an app's own engine is started so): a web page's request from a site
/// on the internet (a browser sends `Origin` with it, its own site's), and a request that names a host that is not this machine or its local network
/// (a public name made to lead here, DNS rebinding, whose page could read even the routes a browser sends no `Origin` to). Otherwise any page the person
/// had open could have the engine generate, holding the GPU and taking the place of the conversation it keeps, and a rebound one could read what it
/// wrote and the logs. This machine and its local network are loopback, `*.localhost`, `*.local` and private or link-local IPv4 addresses: a proxy on
/// the network (Caddy) passes on its client's host, `server.local` or `192.168.1.20`. With a key, the key is the test, and neither is looked at.
pub fn foreign_request(headers: &HeaderMap, keyed: bool) -> Option<&'static str> {
    if keyed {
        return None;
    }
    let named_local = |header| headers.get(header).map(|value| value.to_str().ok().map(host_name).is_some_and(local_name));
    if named_local(axum::http::header::HOST) == Some(false) {
        return Some("a host name that is not this machine or its local network");
    }
    let origin = headers.get(axum::http::header::ORIGIN)?;
    // (only a page's own scheme names a host: `chrome-extension://<id>` and the like name none, and are not local)
    let local = origin.to_str().ok().and_then(|origin| origin.split_once("://"))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        .map(|(_, rest)| host_name(rest)).is_some_and(local_name);
    (!local).then_some("a web page's request from a site that is not on this machine or its local network")
}

/// The host of `host[:port][/...]`, an IPv6 one with its brackets.
fn host_name(authority: &str) -> &str {
    let authority = authority.split(['/', '?', '#']).next().unwrap_or(authority);
    if authority.starts_with('[') {
        return authority.find(']').map_or(authority, |end| &authority[..=end]);
    }
    authority.split(':').next().unwrap_or(authority)
}

/// A name of this machine or its local network: `localhost` and names under it, a `.local` name (mDNS), a machine's own name with no dot (as
/// another machine of the network opens it, `http://nas:8080`), `[::1]`, and an IPv4 address that is loopback, private or link-local. A public
/// name never is, whatever address it is made to lead to: a name a site can lead here is a domain, with a dot in it.
fn local_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    // (a name may end in the root's dot, `localhost.`, and be the same name)
    let name = name.strip_suffix('.').unwrap_or(&name);
    if name == "localhost" || name.ends_with(".localhost") || name.ends_with(".local") || name == "[::1]" {
        return true;
    }
    if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') && !name.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    name.parse::<std::net::Ipv4Addr>().is_ok_and(|ip| ip.is_loopback() || ip.is_private() || ip.is_link_local())
}

/// The answer to a request [`foreign_request`] refuses.
pub fn forbidden(why: &str) -> Response {
    ApiError::new(StatusCode::FORBIDDEN, "permission_error", why).into_response()
}

/// The answer to a request without the key.
pub fn unauthorized() -> Response {
    ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key").into_response()
}

/// An OpenAI-style error, `{"error": {"code", "message", "type"}}`, with its HTTP status.
#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> ApiError {
        ApiError { status, kind, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    fn server(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
    }

    fn unavailable(message: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "unavailable_error", message)
    }

    fn object(&self) -> serde_json::Value {
        json!({"code": self.status.as_u16(), "message": self.message, "type": self.kind})
    }

    fn body(&self) -> serde_json::Value {
        json!({"error": self.object()})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

impl From<SubmitError> for ApiError {
    fn from(error: SubmitError) -> ApiError {
        match error {
            SubmitError::Busy(message) => ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_busy", message),
            SubmitError::Invalid(message) => ApiError::invalid(message),
            SubmitError::Unavailable(message) => ApiError::unavailable(message),
        }
    }
}

async fn health(State(api): State<Arc<Api>>, headers: HeaderMap) -> Response {
    // (with a key, a request without it is told the status alone: what failed names the model and the worker's last words)
    let told = api.config.api_key.is_none() || authorized(api.config.api_key.as_deref(), &headers);
    match api.engine.state() {
        EngineState::Ready { .. } => Json(json!({"status": "ok"})).into_response(),
        EngineState::Loading { progress } => {
            let error = ApiError::unavailable(LOADING).object();
            (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "loading", "progress": progress, "error": error})))
                .into_response()
        }
        EngineState::Failed(message) => {
            let error = ApiError::server(if told { message } else { "the engine failed to start".to_string() }).object();
            (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"status": "error", "error": error}))).into_response()
        }
    }
}

async fn models(State(api): State<Arc<Api>>, headers: HeaderMap) -> Result<Json<serde_json::Value>, ApiError> {
    api.authorize(&headers)?;
    let config = &api.config;
    let mut meta = json!({"n_ctx": config.context, "quantization": config.quantization, "ready": false, "vision": api.vision(),
                          "suppress": [NOT_CP932_HAN], "tool_writing": api.tool_writing(), "reasoning_off": true, "image_digests": true,
                          "latest_reminder": api.reminders(), "system_after_first": api.system_after_first()});
    if let EngineState::Ready { context, placement, .. } = api.engine.state() {
        meta["n_ctx"] = context.into();
        meta["ready"] = true.into();
        meta["placement"] = placement;
    }
    let model = json!({"id": config.model_id, "object": "model", "created": config.created, "owned_by": "straydog",
                       "meta": meta});
    Ok(Json(json!({"object": "list", "data": [model]})))
}

/// llama-server's `/props`, where its clients read the context (`n_ctx`) and `total_slots`.
async fn props(State(api): State<Arc<Api>>, headers: HeaderMap) -> Result<Json<serde_json::Value>, ApiError> {
    api.authorize(&headers)?;
    let (total_slots, slots) = api.slots_info()?;
    Ok(Json(json!({
        "default_generation_settings": slots[0], "total_slots": total_slots, "model_alias": api.config.model_id,
        "modalities": {"vision": api.vision(), "audio": false},
        // (what a chat completion's `suppress` may name)
        "suppress": [NOT_CP932_HAN],
        // (a streamed chat completion with tools may ask for the calls as they are written: `straydog.tool_writing`)
        "tool_writing": api.tool_writing(),
        // (one reply may be asked with no reasoning in a conversation that thinks, its prompt unchanged: `straydog.reasoning` false)
        "reasoning_off": true,
        // (an image sent before may be named by its digest, `sha256:`, and one the worker no longer keeps is refused as IMAGE_NOT_HELD)
        "image_digests": true,
        // (a message of the role `latest_reminder` is taken: the model's template marks it as not the user's)
        "latest_reminder": api.reminders(),
        // (whether a system message past the first is taken where it is: where not, a client's notes go as the user's)
        "system_after_first": api.system_after_first(),
        "build_info": concat!("straydog-", env!("CARGO_PKG_VERSION")), "is_sleeping": false,
    })))
}

/// llama-server's `/slots`.
async fn slots(State(api): State<Arc<Api>>, headers: HeaderMap) -> Result<Json<serde_json::Value>, ApiError> {
    api.authorize(&headers)?;
    let (_, slots) = api.slots_info()?;
    Ok(Json(serde_json::Value::Array(slots)))
}

/// A client that disconnects drops this handler, or the stream it returned, and with it the
/// generation: hyper ends a connection whose client closed it mid-request.
async fn chat_completions(State(api): State<Arc<Api>>, headers: HeaderMap, body: Body) -> Result<Response, ApiError> {
    api.authorize(&headers)?;
    api.ready()?;
    let payload = read_payload(&headers, body).await?;
    let (mut request, shape) = request::translate(&payload, &api.config, api.vision(), api.reminders()).map_err(|mut error| {
        // (what the worker found wrong with the model's vision encoder file, for the one who sent the image)
        if error.message == request::NO_IMAGES {
            if let EngineState::Ready { placement, .. } = api.engine.state() {
                if let Some(reason) = placement["vision_refusal"].as_str() {
                    error.message = format!("{}: {reason}", request::NO_IMAGES);
                }
            }
        }
        error
    })?;
    if let (Some(id), pyjson::Value::Object(fields)) = (request_id(&headers), &mut request) {
        fields.push(("request_id".into(), pyjson::Value::Str(id)));
    }
    let generation = api.engine.generate(request).await?;
    answer::respond(generation, shape, &api.config.model_id).await
}

/// The header a client names its request by, for matching its own records with the server's log.
pub const REQUEST_ID: &str = "x-request-id";
/// The most of it the log keeps.
const REQUEST_ID_CHARS: usize = 64;

/// The client's [`REQUEST_ID`] as the log line names it: printable ASCII but the space, and at most
/// [`REQUEST_ID_CHARS`] of it, so that no caller can break or flood the line. None when nothing of it is left.
fn request_id(headers: &HeaderMap) -> Option<String> {
    let id: String = headers.get(REQUEST_ID)?.as_bytes().iter().filter(|byte| byte.is_ascii_graphic())
        .take(REQUEST_ID_CHARS).map(|&byte| char::from(byte)).collect();
    (!id.is_empty()).then_some(id)
}

/// The request body as Python's `json.loads` reads it: the prompt is rendered from it.
async fn read_payload(headers: &HeaderMap, body: Body) -> Result<pyjson::Value, ApiError> {
    let too_large = || ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", "request body too large");
    let declared = headers.get(CONTENT_LENGTH).and_then(|value| value.to_str().ok()?.parse::<u64>().ok());
    if declared.is_some_and(|length| length > BODY_LIMIT as u64) {
        return Err(too_large());
    }
    let mut data = Vec::new();
    let mut chunks = body.into_data_stream();
    let stalled = || ApiError::new(StatusCode::REQUEST_TIMEOUT, "invalid_request_error", "the request body stopped coming");
    while let Some(chunk) = tokio::time::timeout(BODY_STALL, chunks.next()).await.map_err(|_| stalled())? {
        let chunk = chunk.map_err(|_| ApiError::invalid("the request body could not be read"))?;
        if data.len() + chunk.len() > BODY_LIMIT {
            return Err(too_large());
        }
        data.extend_from_slice(&chunk);
    }
    let text = std::str::from_utf8(&data).map_err(|_| ApiError::invalid("the request body is not UTF-8"))?;
    let payload =
        pyjson::parse(text).map_err(|error| ApiError::invalid(format!("the request body is not valid JSON: {error}")))?;
    if !matches!(payload, pyjson::Value::Object(_)) {
        return Err(ApiError::invalid("the request body must be a JSON object"));
    }
    Ok(payload)
}

#[cfg(test)]
mod tests {
    /// A request body that stops coming is answered 408 after [`BODY_STALL`] without a byte, not held open with its part (2026-11-28).
    #[tokio::test(start_paused = true)]
    async fn a_body_that_stops_coming_is_answered_408() {
        let stalled = futures::stream::once(async { Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{\"messages\": ")) })
            .chain(futures::stream::pending());
        let error = super::read_payload(&super::HeaderMap::new(), super::Body::from_stream(stalled)).await.unwrap_err();
        assert_eq!(error.status, super::StatusCode::REQUEST_TIMEOUT);
    }

    use super::*;

    /// Decides: without a key, a browser's request from a site on the internet, a null origin and a public host name (a rebound one) are refused; a
    /// request with no Origin naming a local host (a native client, a proxy's own request, Caddy passing `server.local` on) and a page of this machine
    /// or the local network are let through. With a key, nothing is refused here.
    #[test]
    fn a_request_from_a_site_on_the_internet_is_refused() {
        let headers = |pairs: &[(&'static str, &str)]| {
            let mut map = HeaderMap::new();
            for (name, value) in pairs {
                map.insert(*name, value.parse().unwrap());
            }
            map
        };
        for host in ["127.0.0.1:8080", "localhost:8080", "[::1]:8080", "192.168.1.20:8080", "server.local", "172.17.0.1:8080", "nas:8080", "DESKTOP-A1B2:18581"] {
            assert_eq!(foreign_request(&headers(&[("host", host)]), false), None, "{host}");
        }
        assert_eq!(foreign_request(&headers(&[]), false), None, "no host at all (HTTP/1.0)");
        for origin in ["http://localhost:3000", "http://127.0.0.1:8080", "http://[::1]:5173", "http://app.localhost", "http://server.local",
                       "http://192.168.1.20", "http://10.0.0.7:8080", "http://169.254.1.1", "http://nas:3000"] {
            assert_eq!(foreign_request(&headers(&[("host", "server.local"), ("origin", origin)]), false), None, "{origin}");
        }
        // A page of an extension or another scheme names no host: not local, whatever its id looks like; a name may end in the root's dot,
        // and a dotless name may hold an underscore.
        for origin in ["chrome-extension://abcdefghijklmnopabcdefghijklmnop", "moz-extension://1b2c3d4e-0000-4000-8000-000000000000", "file://", "ws://localhost"] {
            assert!(foreign_request(&headers(&[("host", "127.0.0.1:8080"), ("origin", origin)]), false).is_some(), "{origin}");
        }
        for host in ["localhost.", "localhost.:8080", "server.local.", "my_box:8080"] {
            assert_eq!(foreign_request(&headers(&[("host", host)]), false), None, "{host}");
        }
        assert!(foreign_request(&headers(&[("host", "evil.example.")]), false).is_some(), "a public name with the root's dot");
        for origin in ["https://evil.example", "null", "http://localhost.evil.example", "http://8.8.8.8"] {
            assert!(foreign_request(&headers(&[("host", "127.0.0.1:8080"), ("origin", origin)]), false).is_some(), "{origin}");
        }
        for host in ["rebound.example:8080", "8.8.8.8", "localhost.evil.example", "2130706433:8080"] {
            assert!(foreign_request(&headers(&[("host", host)]), false).is_some(), "{host}: a rebound name, with no Origin on a GET");
        }
        assert_eq!(foreign_request(&headers(&[("host", "rebound.example:8080"), ("origin", "https://evil.example")]), true), None, "with a key");
    }
}
