//! HTTP server: an OpenAI-compatible chat API over a running engine (`CLAUDE.md` §7, Phase 4).
//!
//! - `POST /v1/chat/completions`: one reply, as JSON or (with `"stream": true`) as server-sent
//!   events ending with `data: [DONE]`.
//! - `GET /v1/models`: the one model loaded.
//! - `GET /health`: 200 while the engine takes requests.
//! - `GET /metrics`: counters in the Prometheus text format.
//!
//! HTTP/1.1 and cleartext HTTP/2, no TLS: the server is meant for the loopback interface or to
//! sit behind something that terminates TLS.
//!
//! tokio is used here and nowhere else. The engine runs on its own two threads; a handler hands
//! it a request and is woken through the request's waker when tokens are ready.
//!
//! What is accepted and what is refused is in [`api`]; how messages become a prompt is in
//! [`template`].

pub mod api;
pub mod metrics;
pub mod stop;
pub mod template;

use api::{ApiError, ChatParams, ChatRequest, UsageBody};
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use engine_core::{EngineConfig, EngineError, StreamDecoder, Tokenizer};
use engine_scheduler::{
    EngineHandle, EngineInfo, Failure, FinishReason, GenerationRequest, LaunchOptions, Sampling,
    ShutdownReport, StreamEvent, TokenStream, Usage,
};
use engine_weights::GgufFile;
use metrics::ServerMetrics;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use stop::{Released, StopMatcher};
use template::ChatTemplate;
use tokio::net::TcpListener;
use tokio::sync::{Notify, mpsc};

/// How often a stream with nothing to send checks that its client is still there.
const DISCONNECT_CHECK: Duration = Duration::from_millis(250);

/// Everything the handlers share.
pub struct AppState {
    engine: EngineHandle,
    tokenizer: Tokenizer,
    /// Where the tokenizer came from, for a person: a `tokenizer.json` path, or the model
    /// file's own vocabulary.
    tokenizer_source: String,
    template: ChatTemplate,
    /// The name the model is listed under.
    model_id: String,
    /// When the server started, in seconds since 1970.
    created: u64,
    metrics: ServerMetrics,
    next_id: AtomicU64,
    shutdown_report: Mutex<Option<ShutdownReport>>,
}

impl AppState {
    pub fn new(
        engine: EngineHandle,
        tokenizer: Tokenizer,
        tokenizer_source: String,
        template: ChatTemplate,
        model_id: String,
    ) -> Arc<AppState> {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Arc::new(AppState {
            engine,
            tokenizer,
            tokenizer_source,
            template,
            model_id,
            created,
            metrics: ServerMetrics::default(),
            next_id: AtomicU64::new(1),
            shutdown_report: Mutex::new(None),
        })
    }

    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Where the tokenizer came from: a `tokenizer.json` path, or the model file's vocabulary.
    pub fn tokenizer_source(&self) -> &str {
        &self.tokenizer_source
    }

    pub fn template(&self) -> ChatTemplate {
        self.template
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn metrics(&self) -> &ServerMetrics {
        &self.metrics
    }

    /// What the engine reported when [`run`] shut it down.
    pub fn shutdown_report(&self) -> Option<ShutdownReport> {
        self.shutdown_report
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// A seed for a request that brought none: different for every request.
    fn fresh_seed(&self, id: u64) -> u64 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        nanos ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (u64::from(std::process::id()) << 32)
    }
}

/// Which model to serve, and how to talk to it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSetup {
    /// A `.gguf` file, or a `.safetensors` file with `config.json` beside it.
    pub model: PathBuf,
    /// The `tokenizer.json` to use. Default: the one in the model's directory, or else, for a
    /// GGUF file, the vocabulary the file carries.
    pub tokenizer: Option<PathBuf>,
    /// "chatml", "llama3" or "qwen4". Default: whichever the model's own template text shows.
    pub chat_template: Option<String>,
    /// The name to list the model under. Default: the model file's name without its extension.
    pub model_id: Option<String>,
}

/// The chat template text a model carries: `tokenizer.chat_template` of a GGUF file, or
/// `chat_template` in the `tokenizer_config.json` beside a safetensors file.
pub fn model_template_text(model: &Path) -> engine_core::Result<Option<String>> {
    if model.extension().and_then(|e| e.to_str()) == Some("gguf") {
        let file = GgufFile::open(model)?;
        return Ok(file
            .get("tokenizer.chat_template")
            .and_then(|value| value.as_str())
            .map(str::to_owned));
    }
    let config = model.with_file_name("tokenizer_config.json");
    let Ok(bytes) = std::fs::read(&config) else {
        return Ok(None);
    };
    let value: Value = serde_json::from_slice(&bytes).map_err(|e| EngineError::Format {
        format: "tokenizer_config.json",
        reason: e.to_string(),
    })?;
    Ok(value
        .get("chat_template")
        .and_then(Value::as_str)
        .map(str::to_owned))
}

/// Opens the model, its tokenizer and its chat template, starts an engine and returns the
/// state the routes need.
///
/// The tokens that end the assistant's turn in the chat format end a sequence, besides the
/// model's own end-of-sequence tokens and `launch.extra_eos`.
pub fn open(
    setup: &ModelSetup,
    cfg: &EngineConfig,
    mut launch: LaunchOptions,
) -> engine_core::Result<(Arc<AppState>, EngineInfo)> {
    let (tokenizer, tokenizer_source) = open_tokenizer(setup)?;
    let template_text = model_template_text(&setup.model)?;
    let template = ChatTemplate::choose(setup.chat_template.as_deref(), template_text.as_deref())?;
    for token in template.end_tokens() {
        if let Some(id) = tokenizer.token_to_id(token) {
            launch.extra_eos.push(id);
        }
    }
    let launched = engine_scheduler::launch(&setup.model, cfg, &launch)?;
    let vocab = launched.info.model.vocab_size as usize;
    if tokenizer.vocab_size() > vocab {
        // Dropping the handle stops the engine.
        return Err(EngineError::Config(format!(
            "the tokenizer ({tokenizer_source}) has {} tokens, the model {vocab}: they do not \
             belong together",
            tokenizer.vocab_size()
        )));
    }
    let model_id = setup.model_id.clone().unwrap_or_else(|| {
        setup
            .model
            .file_stem()
            .map_or_else(|| "model".to_owned(), |s| s.to_string_lossy().into_owned())
    });
    let state = AppState::new(
        launched.engine,
        tokenizer,
        tokenizer_source,
        template,
        model_id,
    );
    Ok((state, launched.info))
}

/// The tokenizer [`open`] uses, and where it came from: the one named, else a `tokenizer.json`
/// beside the model, else (for a GGUF file) the vocabulary the file carries.
pub fn open_tokenizer(setup: &ModelSetup) -> engine_core::Result<(Tokenizer, String)> {
    if let Some(path) = &setup.tokenizer {
        if !path.is_file() {
            return Err(EngineError::Config(format!(
                "no tokenizer at {}",
                path.display()
            )));
        }
        return Ok((Tokenizer::from_file(path)?, path.display().to_string()));
    }
    let beside = setup.model.with_file_name("tokenizer.json");
    if beside.is_file() {
        return Ok((Tokenizer::from_file(&beside)?, beside.display().to_string()));
    }
    if setup.model.extension().and_then(|e| e.to_str()) == Some("gguf") && setup.model.is_file() {
        let file = GgufFile::open(&setup.model)?;
        let tokenizer = Tokenizer::from_gguf(&file)?;
        return Ok((tokenizer, "the model file's vocabulary".to_owned()));
    }
    Err(EngineError::Config(format!(
        "no tokenizer at {}: put the model's tokenizer.json beside the model, or name one",
        beside.display()
    )))
}

/// The routes.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models))
        .route("/health", get(health))
        .route("/metrics", get(metrics_page))
        .with_state(state)
}

/// Serves until `shutdown` completes, then stops the engine (which ends every request still
/// running), lets the open connections finish and returns the engine's shutdown report.
pub async fn run(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<Option<ShutdownReport>> {
    run_with_key(listener, state, shutdown, None).await
}

/// Serve a private worker when the caller supplies a per-session bearer token.
pub async fn run_with_key(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    key: Option<String>,
) -> std::io::Result<Option<ShutdownReport>> {
    let mut app = router(state.clone());
    if let Some(key) = key {
        let expected = Arc::new(format!("Bearer {key}"));
        app = app.layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let authorized = req
                    .headers()
                    .get(header::AUTHORIZATION)
                    .is_some_and(|h| h.as_bytes() == expected.as_bytes());
                async move {
                    if authorized {
                        next.run(req).await
                    } else {
                        StatusCode::UNAUTHORIZED.into_response()
                    }
                }
            },
        ));
    }
    let stopping = state.clone();
    let stop_engine = async move {
        shutdown.await;
        // Joining the engine's threads blocks, so not on a runtime thread.
        let handle = stopping.clone();
        let report = tokio::task::spawn_blocking(move || handle.engine.shutdown()).await;
        if let Ok(Some(report)) = report {
            *stopping
                .shutdown_report
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(report);
        }
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(stop_engine)
        .await?;
    Ok(state.shutdown_report())
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.engine.is_running() {
        axum::Json(json!({"status": "ok"})).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(json!({"status": "stopped"})),
        )
            .into_response()
    }
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    axum::Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": state.created,
            "owned_by": "vortex-engine",
        }],
    }))
    .into_response()
}

async fn metrics_page(State(state): State<Arc<AppState>>) -> Response {
    let page = metrics::render(
        &state.engine.metrics(),
        &state.metrics,
        state.engine.is_running(),
    );
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        page,
    )
        .into_response()
}

/// A request handed to the engine, and what the handler needs to turn its tokens into a reply.
struct Generation {
    id: String,
    tokens: TokenStream,
    notify: Arc<Notify>,
    stops: Vec<String>,
    arrived: Instant,
    params_stream: bool,
    include_usage: bool,
}

fn engine_refusal(e: EngineError) -> ApiError {
    match e {
        EngineError::Config(message) => ApiError {
            code: Some("context_length_exceeded"),
            ..ApiError::invalid("messages", message)
        },
        EngineError::Protocol(message) => ApiError::invalid("messages", message),
        EngineError::KvExhausted {
            tier: "request queue",
            ..
        } => ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "server_error",
            message: "the server's request queue is full; try again shortly".to_owned(),
            param: None,
            code: Some("queue_full"),
        },
        other => ApiError::server(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            other.to_string(),
        ),
    }
}

fn failure(failure: Failure) -> ApiError {
    match failure {
        Failure::Engine => ApiError::server(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine_error",
            "the engine failed while computing this request",
        ),
        Failure::CacheTooSmall => ApiError::server(
            StatusCode::INSUFFICIENT_STORAGE,
            "kv_cache_too_small",
            "the request does not fit the server's KV memory",
        ),
        Failure::Shutdown => ApiError::server(
            StatusCode::SERVICE_UNAVAILABLE,
            "shutting_down",
            "the server is shutting down",
        ),
    }
}

/// Validates the body, renders and tokenizes the prompt and hands the request to the engine.
async fn begin(state: &Arc<AppState>, body: &[u8]) -> Result<Generation, ApiError> {
    let arrived = Instant::now();
    let params: ChatParams = ChatRequest::parse(body)?.validate()?;
    let prompt_text = state.template.render(&params.messages);
    // Tokenizing a long prompt takes milliseconds of CPU: not on a runtime thread.
    let tokenizing = state.clone();
    let prompt = tokio::task::spawn_blocking(move || {
        // The template wrote the special tokens itself.
        tokenizing.tokenizer.encode(&prompt_text, false)
    })
    .await
    .map_err(|e| {
        ApiError::server(
            StatusCode::INTERNAL_SERVER_ERROR,
            "tokenizer",
            e.to_string(),
        )
    })?
    .map_err(|e| ApiError::invalid("messages", e.to_string()))?;

    let context = state.engine.max_context();
    if prompt.len() >= context {
        return Err(ApiError {
            code: Some("context_length_exceeded"),
            ..ApiError::invalid(
                "messages",
                format!(
                    "the prompt is {} tokens; the context holds {context}, and a reply needs \
                     at least one",
                    prompt.len()
                ),
            )
        });
    }
    // A reply ends where the context does, whatever was asked for.
    let room = (context - prompt.len()) as u32;
    let max_tokens = params.max_tokens.map_or(room, |n| n.min(room));

    let number = state.next_id.fetch_add(1, Ordering::Relaxed);
    let sampling = Sampling {
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed.unwrap_or_else(|| state.fresh_seed(number)),
    };
    let (request, tokens) = GenerationRequest::new(prompt, max_tokens, sampling)
        .map_err(|e| ApiError::invalid("body", e.to_string()))?;
    let notify = Arc::new(Notify::new());
    let waker = notify.clone();
    let request = request.with_waker(Arc::new(move || waker.notify_one()));
    state.engine.submit(request).map_err(engine_refusal)?;
    Ok(Generation {
        id: format!("chatcmpl-{:x}-{number:x}", state.created),
        tokens,
        notify,
        stops: params.stop,
        arrived,
        params_stream: params.stream,
        include_usage: params.include_usage,
    })
}

/// One step of a reply.
enum Step {
    /// Text to send.
    Text(String),
    /// Nothing came for a while. A caller that can tell whether its client is still there
    /// should look.
    Idle,
    /// The reply is complete.
    End { finish: &'static str, usage: Usage },
    /// The reply ends with an error.
    Failed(ApiError),
}

/// Turns a request's token stream into text: detokenizes, applies stop strings, and waits for
/// the engine's wake-ups in between.
struct Pump<'a> {
    decoder: StreamDecoder<'a>,
    stop: StopMatcher,
    tokens: TokenStream,
    notify: Arc<Notify>,
    arrived: Instant,
    saw_first_token: bool,
    metrics: &'a ServerMetrics,
    /// The end, when text still has to go out before it.
    end: Option<(&'static str, Usage)>,
}

impl<'a> Pump<'a> {
    fn new(state: &'a AppState, generation: Generation) -> Pump<'a> {
        Pump {
            // Special tokens are structure, not text.
            decoder: state.tokenizer.stream_decoder(true),
            stop: StopMatcher::new(generation.stops),
            tokens: generation.tokens,
            notify: generation.notify,
            arrived: generation.arrived,
            saw_first_token: false,
            metrics: &state.metrics,
            end: None,
        }
    }

    async fn next(&mut self) -> Step {
        loop {
            if let Some((finish, usage)) = self.end.take() {
                return Step::End { finish, usage };
            }
            match self.tokens.try_next() {
                Some(StreamEvent::Token(id)) => {
                    if !std::mem::replace(&mut self.saw_first_token, true) {
                        self.metrics
                            .time_to_first_token
                            .observe(self.arrived.elapsed());
                    }
                    if self.stop.stopped() {
                        // Tokens computed before the engine saw the cancellation.
                        continue;
                    }
                    let piece = match self.decoder.step(id) {
                        Ok(Some(piece)) => piece,
                        Ok(None) => continue,
                        Err(e) => {
                            self.tokens.cancel();
                            return Step::Failed(ApiError::server(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "tokenizer",
                                e.to_string(),
                            ));
                        }
                    };
                    match self.stop.push(&piece) {
                        Released::Text(text) if text.is_empty() => {}
                        Released::Text(text) => return Step::Text(text),
                        Released::Stopped(text) => {
                            // The engine need not compute the rest. Its final event still
                            // comes, with the usage.
                            self.tokens.cancel();
                            if !text.is_empty() {
                                return Step::Text(text);
                            }
                        }
                    }
                }
                Some(StreamEvent::Done { reason, usage }) => {
                    let finish = match reason {
                        _ if self.stop.stopped() => "stop",
                        FinishReason::Stop => "stop",
                        FinishReason::Length => "length",
                        // Only this handler cancels, and only for a stop string.
                        FinishReason::Cancelled => "stop",
                        FinishReason::Failed(why) => return Step::Failed(failure(why)),
                    };
                    self.end = Some((finish, usage));
                    // What the decoder still held: the bytes of a character the reply was cut
                    // in. Then what the stop matcher held.
                    let mut last = String::new();
                    if !self.stop.stopped() {
                        match self.decoder.finish() {
                            Ok(Some(tail)) => match self.stop.push(&tail) {
                                Released::Text(text) => last = text,
                                Released::Stopped(text) => {
                                    last = text;
                                    self.end = Some(("stop", usage));
                                }
                            },
                            Ok(None) => {}
                            Err(e) => {
                                self.end = None;
                                return Step::Failed(ApiError::server(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    "tokenizer",
                                    e.to_string(),
                                ));
                            }
                        }
                    }
                    last.push_str(&self.stop.finish());
                    if !last.is_empty() {
                        return Step::Text(last);
                    }
                }
                None if self.tokens.is_abandoned() => {
                    return Step::Failed(failure(Failure::Shutdown));
                }
                None => {
                    let woken = tokio::time::timeout(DISCONNECT_CHECK, self.notify.notified());
                    if woken.await.is_err() {
                        return Step::Idle;
                    }
                }
            }
        }
    }
}

fn chunk(state: &AppState, id: &str, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": state.model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })
}

fn usage_body(usage: Usage) -> UsageBody {
    UsageBody::new(
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.completion_tokens,
    )
}

/// The events of a streamed reply, as the task that produces them sends them.
struct EventStream {
    events: mpsc::Receiver<Event>,
}

impl futures_core::Stream for EventStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.events.poll_recv(cx).map(|event| event.map(Ok))
    }
}

/// Produces a streamed reply. Ends early, cancelling the request, when the client is gone.
async fn stream_reply(state: Arc<AppState>, generation: Generation, events: mpsc::Sender<Event>) {
    let id = generation.id.clone();
    let include_usage = generation.include_usage;
    let mut pump = Pump::new(&state, generation);
    let data = |value: Value| Event::default().data(value.to_string());
    let role = json!({"role": "assistant", "content": ""});
    if events
        .send(data(chunk(&state, &id, role, None)))
        .await
        .is_err()
    {
        state.metrics.client_gone.fetch_add(1, Ordering::Relaxed);
        return;
    }
    loop {
        let event = match pump.next().await {
            Step::Text(text) => data(chunk(&state, &id, json!({"content": text}), None)),
            Step::Idle => {
                if events.is_closed() {
                    state.metrics.client_gone.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                continue;
            }
            Step::End { finish, usage } => {
                let last = chunk(&state, &id, json!({}), Some(finish));
                let mut ok = events.send(data(last)).await.is_ok();
                if ok && include_usage {
                    let mut tail = chunk(&state, &id, json!({}), None);
                    tail["choices"] = json!([]);
                    tail["usage"] = json!(usage_body(usage));
                    ok = events.send(data(tail)).await.is_ok();
                }
                ok = ok && events.send(Event::default().data("[DONE]")).await.is_ok();
                let counter = if ok {
                    &state.metrics.chat_ok
                } else {
                    &state.metrics.client_gone
                };
                counter.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Step::Failed(error) => {
                // The status line has been sent: the error goes into the stream, which then
                // ends without `[DONE]`.
                state.metrics.chat_failed.fetch_add(1, Ordering::Relaxed);
                let _ = events.send(data(error.body())).await;
                return;
            }
        };
        if events.send(event).await.is_err() {
            state.metrics.client_gone.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
}

/// Produces a reply in one piece.
async fn whole_reply(state: &AppState, generation: Generation) -> Result<Value, ApiError> {
    let id = generation.id.clone();
    let mut pump = Pump::new(state, generation);
    let mut content = String::new();
    loop {
        match pump.next().await {
            Step::Text(text) => content.push_str(&text),
            // If the client is gone this future is dropped, and the request with it.
            Step::Idle => {}
            Step::End { finish, usage } => {
                return Ok(json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": state.created,
                    "model": state.model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }],
                    "usage": usage_body(usage),
                }));
            }
            Step::Failed(error) => return Err(error),
        }
    }
}

async fn chat_completions(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let generation = match begin(&state, &body).await {
        Ok(generation) => generation,
        Err(error) => {
            let counter = if error.status.is_client_error() {
                &state.metrics.chat_rejected
            } else {
                &state.metrics.chat_failed
            };
            counter.fetch_add(1, Ordering::Relaxed);
            return error.into_response();
        }
    };
    if generation.params_stream {
        let (events, receiver) = mpsc::channel(64);
        tokio::spawn(stream_reply(state, generation, events));
        return Sse::new(EventStream { events: receiver })
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    match whole_reply(&state, generation).await {
        Ok(reply) => {
            state.metrics.chat_ok.fetch_add(1, Ordering::Relaxed);
            axum::Json(reply).into_response()
        }
        Err(error) => {
            state.metrics.chat_failed.fetch_add(1, Ordering::Relaxed);
            error.into_response()
        }
    }
}
