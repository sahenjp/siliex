mod http;
mod json;

use crate::gpu_orchestrator::ImagePipelineOrchestrator;
use crate::grammar::JsonGrammar;
use crate::photon::PhotonStats;
use crate::sampler::Sampler;
use crate::scheduler::{
    ContinuousBatchScheduler, PrefixCacheMetrics, SchedulerEvent, SchedulerRequest,
};
use crate::tokenizer::{ChatMessage, ChatRole, Tokenizer};
use crate::transformer::Transformer;
use crate::types::{KvDtype, Result, SampleParams, SiliexError};
use http::{Request, RequestError};
use json::Value;
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_CONNECTIONS: usize = 64;
const MAX_COMPLETION_CONNECTIONS: usize = 32;
const MAX_PROMPT_BYTES: usize = 64 * 1024;
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

#[derive(Clone, Copy, Default)]
struct InferenceStatus {
    active: usize,
    queued: usize,
    moe_hit_rate: f64,
    photon: PhotonStats,
}

#[derive(Clone, Copy, Default)]
struct SchedulerTelemetry {
    active: usize,
    queued: usize,
    prefix: PrefixCacheMetrics,
}

fn scheduler_telemetry(
    telemetry: &Arc<Mutex<SchedulerTelemetry>>,
    active: usize,
    queued: usize,
    prefix: PrefixCacheMetrics,
) {
    if let Ok(mut snapshot) = telemetry.lock() {
        *snapshot = SchedulerTelemetry {
            active,
            queued,
            prefix,
        };
    }
}

fn read_scheduler_telemetry(telemetry: &Arc<Mutex<SchedulerTelemetry>>) -> SchedulerTelemetry {
    telemetry
        .lock()
        .map(|snapshot| *snapshot)
        .unwrap_or_default()
}

fn prefix_metrics_json(prefix: PrefixCacheMetrics) -> String {
    format!(
        "\"prefix_cache_hits\":{},\"prefix_cache_saved_tokens\":{},\"prefix_cache_entries\":{}",
        prefix.hits, prefix.saved_tokens, prefix.entries
    )
}

fn inject_prefix_metrics(json: String, prefix: PrefixCacheMetrics) -> String {
    if let Some(head) = json.strip_suffix('}') {
        format!("{head},{}}}", prefix_metrics_json(prefix))
    } else {
        json
    }
}

struct ImageApi {
    pipeline: Arc<ImagePipelineOrchestrator>,
    status: Mutex<InferenceStatus>,
    serial_active: AtomicUsize,
}

impl ImageApi {
    fn update_counts(&self, active: usize, queued: usize) {
        self.pipeline.set_llm_active_slots(active);
        if let Ok(mut status) = self.status.lock() {
            status.active = active;
            status.queued = queued;
        }
    }

    fn update_model(&self, model: &Transformer) -> Result<()> {
        if let Ok(mut status) = self.status.lock() {
            status.moe_hit_rate = model.moe_hit_rate();
            status.photon = model.photon_stats();
        }
        self.pipeline
            .partitioner()
            .set_llm_used(model.vram_used_bytes().div_ceil(1024 * 1024))
            .map_err(|error| SiliexError(error.to_string()))
    }

    fn status_json(&self, telemetry: SchedulerTelemetry) -> String {
        let status = self.status.lock().map(|status| *status).unwrap_or_default();
        inject_prefix_metrics(
            self.pipeline.gpu_status_json(
                status.active + self.serial_active.load(Ordering::Relaxed),
                status.queued,
                status.moe_hit_rate,
                status.photon,
            ),
            telemetry.prefix,
        )
    }
}

/// Zero-dependency OpenAI-compatible HTTP/1.1 and SSE server.
#[derive(Clone)]
pub struct HttpServer<'a> {
    model: Arc<Mutex<&'a mut Transformer>>,
    model_name: String,
    tokenizer: &'a Tokenizer,
    kv_dtype: KvDtype,
    max_ctx: usize,
    max_batch: usize,
    scheduler_tx: mpsc::Sender<SchedulerRequest>,
    image_api: Option<Arc<ImageApi>>,
    scheduler_rx: Arc<Mutex<Option<mpsc::Receiver<SchedulerRequest>>>>,
    telemetry: Arc<Mutex<SchedulerTelemetry>>,
}

impl<'a> HttpServer<'a> {
    pub fn new(
        model: &'a mut Transformer,
        tokenizer: &'a Tokenizer,
        kv_dtype: KvDtype,
        max_ctx: usize,
    ) -> Self {
        Self::new_batched(model, tokenizer, kv_dtype, max_ctx, 1)
    }

    pub fn new_batched(
        model: &'a mut Transformer,
        tokenizer: &'a Tokenizer,
        kv_dtype: KvDtype,
        max_ctx: usize,
        max_batch: usize,
    ) -> Self {
        let (scheduler_tx, scheduler_rx) = mpsc::channel();
        Self {
            model_name: model.config().model_name.clone(),
            model: Arc::new(Mutex::new(model)),
            tokenizer,
            kv_dtype,
            max_ctx,
            max_batch: max_batch.clamp(1, 16),
            scheduler_tx,
            image_api: None,
            scheduler_rx: Arc::new(Mutex::new(Some(scheduler_rx))),
            telemetry: Arc::new(Mutex::new(SchedulerTelemetry::default())),
        }
    }

    pub fn with_image_pipeline(mut self, pipeline: Arc<ImagePipelineOrchestrator>) -> Result<Self> {
        let api = ImageApi {
            pipeline,
            status: Mutex::new(InferenceStatus::default()),
            serial_active: AtomicUsize::new(0),
        };
        {
            let model = self
                .model
                .lock()
                .map_err(|_| SiliexError("inference engine is unavailable".into()))?;
            api.update_model(&model)?;
        }
        self.image_api = Some(Arc::new(api));
        Ok(self)
    }

    pub fn serve(&self, host: &str, port: u16) -> Result<()> {
        let listener = TcpListener::bind((host, port))
            .map_err(|e| SiliexError(format!("bind() failed on {host}:{port}: {e}")))?;
        println!("siliex server listening on http://{host}:{port}/ (Playground + OpenAI API)");
        let connections = AtomicUsize::new(0);
        let completions = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            if self.max_batch > 1 {
                let rx = self
                    .scheduler_rx
                    .lock()
                    .ok()
                    .and_then(|mut slot| slot.take());
                if let Some(rx) = rx {
                    let model = Arc::clone(&self.model);
                    let tokenizer = self.tokenizer;
                    let kv_dtype = self.kv_dtype;
                    let max_ctx = self.max_ctx;
                    let max_batch = self.max_batch;
                    let image_api = self.image_api.clone();
                    let telemetry = Arc::clone(&self.telemetry);
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        let context = model
                            .lock()
                            .map_err(|_| SiliexError("inference engine is unavailable".into()))
                            .and_then(|mut engine| engine.bind_inference_thread());
                        let _context = match context {
                            Ok(context) => context,
                            Err(error) => {
                                eprintln!("[server] {error}");
                                return;
                            }
                        };
                        let mut scheduler =
                            ContinuousBatchScheduler::new(max_batch, kv_dtype, max_ctx, tokenizer);
                        loop {
                            if scheduler.is_idle() {
                                match rx.recv() {
                                    Ok(request) => scheduler.submit(request),
                                    Err(_) => break,
                                }
                            }
                            for request in rx.try_iter() {
                                scheduler.submit(request);
                            }
                            let mut engine = match model.lock() {
                                Ok(engine) => engine,
                                Err(_) => break,
                            };
                            let result = scheduler.tick_reporting(&mut engine, |active, queued| {
                                if let Some(api) = &image_api {
                                    api.update_counts(active, queued);
                                }
                            });
                            if let Err(error) = result {
                                eprintln!("[server] scheduler tick failed: {error}");
                            }
                            scheduler_telemetry(
                                &telemetry,
                                scheduler.active_slots(),
                                scheduler.queued_requests(),
                                scheduler.prefix_cache_metrics(),
                            );
                            if let Some(api) = &image_api {
                                api.update_counts(
                                    scheduler.active_slots(),
                                    scheduler.queued_requests(),
                                );
                                if let Err(error) = api.update_model(&engine) {
                                    eprintln!("[server] {error}");
                                }
                            }
                        }
                    })?;
                }
            }
            for incoming in listener.incoming() {
                let mut stream = match incoming {
                    Ok(stream) => stream,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                };
                let Some(slot) = Slot::acquire(&connections, MAX_CONNECTIONS) else {
                    // A saturated listener must never block on an extra client.
                    if stream.set_nonblocking(true).is_ok() {
                        let _ = send_error(&mut stream, "503 Service Unavailable", "server busy");
                    }
                    continue;
                };

                let server = self.clone();
                let completions = &completions;
                let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let _slot = slot;
                    let result = handle_connection(
                        &mut stream,
                        &server.model_name,
                        server.image_api.as_deref(),
                        &server.telemetry,
                        |stream, request, is_chat| {
                            // Keep capacity for lightweight routes if generation queues up.
                            let Some(_slot) =
                                Slot::acquire(completions, MAX_COMPLETION_CONNECTIONS)
                            else {
                                return send_error(
                                    stream,
                                    "503 Service Unavailable",
                                    "inference queue is full",
                                );
                            };
                            server.handle_completion(stream, request, is_chat)
                        },
                    );
                    if let Err(e) = result {
                        eprintln!("[server] connection ended: {e}");
                    }
                });
                if let Err(e) = worker {
                    eprintln!("[server] could not start connection worker: {e}");
                }
            }
            Ok(())
        })
    }

    fn handle_completion(
        &self,
        stream: &mut TcpStream,
        request: CompletionRequest<'_>,
        is_chat: bool,
    ) -> Result<()> {
        let mut tokens = match request.prompt {
            Prompt::Text(text) => self.tokenizer.encode(text, true),
            Prompt::Chat(ref messages) => self.tokenizer.encode_chat(messages),
        };
        if tokens.is_empty() && (self.tokenizer.bos_id() as usize) < self.tokenizer.vocab_size() {
            tokens.push(self.tokenizer.bos_id());
        }
        if tokens.is_empty() {
            return send_error(stream, "400 Bad Request", "prompt has no tokens");
        }

        let created = unix_time();
        let mut response = GenerationResponse {
            stream,
            is_chat,
            streaming: request.stream,
            model_name: &self.model_name,
            created,
            text: String::new(),
            include_usage: request.include_usage,
        };

        if self.max_batch > 1 {
            return self.handle_completion_batched(response, tokens, &request);
        }

        let (completion_tokens, reason) = {
            let Ok(mut model) = self.model.lock() else {
                return send_error(
                    response.stream,
                    "500 Internal Server Error",
                    "inference engine is unavailable",
                );
            };
            // CUDA's current context belongs to the calling OS thread.
            let _context = match model.bind_inference_thread() {
                Ok(context) => context,
                Err(e) => {
                    return send_error(response.stream, "500 Internal Server Error", &e.to_string())
                }
            };
            let _active = self
                .image_api
                .as_ref()
                .and_then(|api| Slot::acquire(&api.serial_active, 1));
            let mut kv = model.new_kv_cache(self.max_ctx, self.kv_dtype);
            let mut logits = match model.prefill(&tokens, &mut kv) {
                Ok(logits) => logits.to_vec(),
                Err(e) => {
                    return send_error(response.stream, "500 Internal Server Error", &e.to_string())
                }
            };

            response.start()?;
            let mut sampler = Sampler::new(request.sample_params.clone());
            let mut grammar = JsonGrammar::new();
            let mut pending = PendingOutput::new(&request.stop);
            let prompt_tokens = tokens.len();
            let mut reason = "length";

            for step in 0..request.max_tokens {
                if request.json_mode {
                    if let Err(error) = grammar.mask_tokenizer_logits(&mut logits, self.tokenizer) {
                        return response.inference_error(&error);
                    }
                }
                let token = sampler.sample(&mut logits, &tokens);
                if self.tokenizer.is_eos(token) {
                    reason = "stop";
                    break;
                }
                let piece = self.tokenizer.decode_token_bytes(token);
                tokens.push(token);
                if request.json_mode {
                    grammar.accept_piece(&piece);
                }
                let (text, matched_stop) = pending.push(&piece);
                response.write_text(&text, tokens.len() - prompt_tokens)?;
                if matched_stop || (request.json_mode && grammar.is_done()) {
                    reason = "stop";
                    break;
                }
                if step + 1 < request.max_tokens {
                    logits = match model.forward(token, prompt_tokens + step, &mut kv) {
                        Ok(logits) => logits.to_vec(),
                        Err(e) => return response.inference_error(&e),
                    };
                }
            }
            response.write_text(&pending.finish(), tokens.len() - prompt_tokens)?;
            if let Some(api) = &self.image_api {
                if let Err(error) = api.update_model(&model) {
                    eprintln!("[server] {error}");
                }
            }
            (tokens.len() - prompt_tokens, reason)
        };

        response.finish(tokens.len() - completion_tokens, completion_tokens, reason)
    }

    fn handle_completion_batched(
        &self,
        mut response: GenerationResponse<'_>,
        tokens: Vec<u32>,
        request: &CompletionRequest<'_>,
    ) -> Result<()> {
        let prompt_tokens = tokens.len();
        let (tx, rx) = mpsc::channel();
        let stop = request.stop.iter().map(|s| (*s).to_string()).collect();
        let scheduler_request = SchedulerRequest::with_params(
            tokens,
            request.max_tokens,
            request.sample_params.clone(),
            request.json_mode,
            stop,
            tx,
        );
        let cancel = scheduler_request.cancellation_token();
        let _cancel_on_drop = CancelOnDrop(cancel);
        if self.scheduler_tx.send(scheduler_request).is_err() {
            return send_error(
                response.stream,
                "503 Service Unavailable",
                "inference queue is unavailable",
            );
        }
        response.start()?;
        let mut streamed_tokens = 0;
        let completion_tokens;
        let reason;
        loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(SchedulerEvent::Token { text, .. }) => {
                    streamed_tokens += 1;
                    response.write_text(&String::from_utf8_lossy(&text), streamed_tokens)?;
                }
                Ok(SchedulerEvent::Finished {
                    reason: finish_reason,
                    completion_tokens: count,
                    tail,
                    ..
                }) => {
                    completion_tokens = count;
                    reason = finish_reason;
                    response.write_text(&String::from_utf8_lossy(&tail), count)?;
                    break;
                }
                Ok(SchedulerEvent::Error(message)) => {
                    return response.inference_error(&SiliexError(message));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if client_disconnected(response.stream) {
                        return Ok(());
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return response
                        .inference_error(&SiliexError("inference worker disconnected".into()));
                }
            }
        }
        response.finish(prompt_tokens, completion_tokens, &reason)
    }
}

fn client_disconnected(stream: &mut TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let mut byte = [0u8; 1];
    let peeked = stream.peek(&mut byte);
    let restore_failed = stream.set_nonblocking(false).is_err();
    restore_failed
        || match peeked {
            Ok(0) => true,
            Ok(_) => false,
            Err(error) => !matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ),
        }
}

struct Slot<'a>(&'a AtomicUsize);

impl<'a> Slot<'a> {
    fn acquire(count: &'a AtomicUsize, limit: usize) -> Option<Self> {
        let slot = Self(count);
        (count.fetch_add(1, Ordering::Relaxed) < limit).then_some(slot)
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn handle_connection(
    stream: &mut TcpStream,
    model_name: &str,
    image_api: Option<&ImageApi>,
    telemetry: &Arc<Mutex<SchedulerTelemetry>>,
    complete: impl FnOnce(&mut TcpStream, CompletionRequest<'_>, bool) -> Result<()>,
) -> Result<()> {
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    let request = match Request::read(stream) {
        Ok(Some(request)) => request,
        Ok(None) => return Ok(()),
        Err(error @ (RequestError::BadRequest | RequestError::TooLarge)) => {
            let (status, message) = if matches!(error, RequestError::BadRequest) {
                ("400 Bad Request", "invalid HTTP request")
            } else {
                ("413 Payload Too Large", "HTTP request too large")
            };
            send_error(stream, status, message)?;
            http::finish_rejected_request(stream);
            return Ok(());
        }
        Err(RequestError::Io(e)) => return Err(e.into()),
    };

    let read_only = match request.path.as_str() {
        "/" | "/index.html" | "/health" | "/v1/models" => true,
        "/v1/chat/completions" | "/v1/completions" => false,
        "/v1/images/models" if image_api.is_some() => true,
        "/v1/gpu/status" => true,
        "/v1/images/generations" | "/v1/images/models/select" if image_api.is_some() => false,
        _ => return send_error(stream, "404 Not Found", "not found"),
    };
    if request.method == "OPTIONS" {
        let head = format!("HTTP/1.1 204 No Content\r\n{CORS}Connection: close\r\n\r\n");
        stream.write_all(head.as_bytes())?;
        return Ok(());
    }
    let allowed_method = if read_only { "GET" } else { "POST" };
    if request.method != allowed_method {
        let body = r#"{"error":{"message":"method not allowed"}}"#;
        let head = format!(
            "HTTP/1.1 405 Method Not Allowed\r\nAllow: {allowed_method}, OPTIONS\r\n{CORS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes())?;
        stream.write_all(body.as_bytes())?;
        return Ok(());
    }
    if request.path == "/v1/gpu/status" {
        let snapshot = read_scheduler_telemetry(telemetry);
        let body = if let Some(api) = image_api {
            api.status_json(snapshot)
        } else {
            format!(
                "{{\"llm\":{{\"active_slots\":{},\"queued\":{}}},{}}}",
                snapshot.active,
                snapshot.queued,
                prefix_metrics_json(snapshot.prefix)
            )
        };
        return send_response(stream, "200 OK", "application/json", &body);
    }
    if let Some(api) = image_api {
        let response = match request.path.as_str() {
            "/v1/images/generations" => Some(api.pipeline.generate_image_json(&request.body)),
            "/v1/images/models" => Some((200, api.pipeline.list_image_models_json())),
            "/v1/images/models/select" => Some(api.pipeline.select_model_json(&request.body)),
            _ => None,
        };
        if let Some((code, body)) = response {
            let reason = match code {
                200 => "OK",
                400 => "Bad Request",
                404 => "Not Found",
                409 => "Conflict",
                503 => "Service Unavailable",
                _ => "Internal Server Error",
            };
            return send_response(
                stream,
                &format!("{code} {reason}"),
                "application/json",
                &body,
            );
        }
    }
    match request.path.as_str() {
        "/" | "/index.html" => send_response(
            stream,
            "200 OK",
            "text/html; charset=utf-8",
            playground_html(),
        ),
        "/health" => send_response(
            stream,
            "200 OK",
            "application/json",
            r#"{"status":"ok","engine":"siliex"}"#,
        ),
        "/v1/models" => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"siliex\"}}]}}",
                json_escape(model_name),
                unix_time()
            );
            send_response(stream, "200 OK", "application/json", &body)
        }
        _ => {
            let is_chat = request.path == "/v1/chat/completions";
            let Some(body) = json::parse(&request.body) else {
                return send_error(stream, "400 Bad Request", "invalid JSON body");
            };
            match CompletionRequest::parse(&body, is_chat) {
                Ok(request) => complete(stream, request, is_chat),
                Err(message) => send_error(stream, "400 Bad Request", message),
            }
        }
    }
}

enum Prompt<'a> {
    Text(&'a str),
    Chat(Vec<ChatMessage<'a>>),
}

struct CompletionRequest<'a> {
    prompt: Prompt<'a>,
    max_tokens: usize,
    sample_params: SampleParams,
    stream: bool,
    include_usage: bool,
    json_mode: bool,
    stop: Vec<&'a str>,
}

impl<'a> CompletionRequest<'a> {
    fn parse(body: &'a Value<'_>, is_chat: bool) -> std::result::Result<Self, &'static str> {
        if !matches!(body, Value::Object(_)) {
            return Err("request body must be a JSON object");
        }
        let prompt = if is_chat {
            let messages = match body.get("messages") {
                Some(Value::Array(values)) if !values.is_empty() => {
                    let mut messages = Vec::with_capacity(values.len());
                    for value in values {
                        let role = value
                            .get("role")
                            .and_then(Value::as_str)
                            .and_then(ChatRole::parse)
                            .ok_or("message role must be system, user or assistant")?;
                        let content = value
                            .get("content")
                            .and_then(Value::as_str)
                            .ok_or("message content must be a string")?;
                        messages.push(ChatMessage { role, content });
                    }
                    messages
                }
                Some(_) => return Err("messages must be a nonempty array"),
                None => {
                    let content = body
                        .get("prompt")
                        .and_then(Value::as_str)
                        .ok_or("messages must be a nonempty array")?;
                    vec![ChatMessage {
                        role: ChatRole::User,
                        content,
                    }]
                }
            };
            if messages.iter().map(|m| m.content.len() + 64).sum::<usize>() > MAX_PROMPT_BYTES {
                return Err("messages exceed the input size limit");
            }
            Prompt::Chat(messages)
        } else {
            let text = body
                .get("prompt")
                .and_then(Value::as_str)
                .ok_or("prompt must be a string")?;
            if text.len() > MAX_PROMPT_BYTES {
                return Err("prompt exceeds the input size limit");
            }
            Prompt::Text(text)
        };
        let max_value = ["max_tokens", "max_completion_tokens", "n_predict"]
            .iter()
            .find_map(|key| body.get(key).map(|value| (*key, value)));
        let max_tokens = match max_value {
            None => 128,
            Some((_, Value::Number(value))) => value
                .parse::<i32>()
                .map_err(|_| "max_tokens must be an integer")?
                .clamp(0, 4096) as usize,
            _ => return Err("max_tokens must be an integer"),
        };
        let mut sample_params = SampleParams::default();
        macro_rules! float_param {
            ($key:literal, $field:ident, $err:literal) => {
                match body.get($key) {
                    None => {}
                    Some(Value::Number(value)) => {
                        sample_params.$field = value
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or($err)?;
                    }
                    _ => return Err($err),
                }
            };
        }
        macro_rules! int_param {
            ($key:literal, $field:ident, $err:literal) => {
                match body.get($key) {
                    None => {}
                    Some(Value::Number(value)) => {
                        sample_params.$field = value.parse::<i32>().map_err(|_| $err)?;
                    }
                    _ => return Err($err),
                }
            };
        }
        float_param!(
            "temperature",
            temperature,
            "temperature must be a finite number"
        );
        float_param!("top_p", top_p, "top_p must be a finite number");
        float_param!("min_p", min_p, "min_p must be a finite number");
        float_param!(
            "repeat_penalty",
            repeat_penalty,
            "repeat_penalty must be a finite number"
        );
        float_param!(
            "frequency_penalty",
            frequency_penalty,
            "frequency_penalty must be a finite number"
        );
        float_param!(
            "presence_penalty",
            presence_penalty,
            "presence_penalty must be a finite number"
        );
        int_param!("top_k", top_k, "top_k must be an integer");
        int_param!(
            "repeat_last_n",
            repeat_last_n,
            "repeat_last_n must be an integer"
        );
        match body.get("seed") {
            None => {}
            Some(Value::Number(value)) => {
                sample_params.seed = value
                    .parse::<u64>()
                    .map_err(|_| "seed must be a nonnegative integer")?;
            }
            _ => return Err("seed must be a nonnegative integer"),
        }
        let stream = match body.get("stream") {
            Some(Value::Bool(value)) => *value,
            None => false,
            _ => return Err("stream must be a boolean"),
        };
        let include_usage = match body.get("stream_options") {
            None | Some(Value::Null) => false,
            Some(options) => match options.get("include_usage") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(value)) => *value,
                _ => return Err("stream_options.include_usage must be a boolean"),
            },
        };
        let json_mode = match body.get("response_format") {
            None => false,
            Some(format) => match format.get("type").and_then(Value::as_str) {
                Some("json_object") => true,
                Some("text") => false,
                _ => return Err("response_format.type must be text or json_object"),
            },
        };
        let stop = match body.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(value)) => vec![value.as_ref()],
            Some(Value::Array(values)) if values.len() <= 4 => values
                .iter()
                .map(|value| value.as_str().ok_or("stop must contain only strings"))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            _ => return Err("stop must be a string or an array of up to four strings"),
        };
        if stop
            .iter()
            .any(|value| value.is_empty() || value.len() > 1024)
        {
            return Err("stop strings must contain 1 to 1024 bytes");
        }
        Ok(Self {
            prompt,
            max_tokens,
            sample_params,
            stream,
            include_usage,
            json_mode,
            stop,
        })
    }
}

/// Retain suffixes that could complete a stop sequence or a UTF-8 character
/// with the next token. This keeps partial stop markers out of SSE chunks.
struct PendingOutput<'a> {
    bytes: Vec<u8>,
    stops: &'a [&'a str],
}

impl<'a> PendingOutput<'a> {
    fn new(stops: &'a [&'a str]) -> Self {
        Self {
            bytes: Vec::new(),
            stops,
        }
    }

    fn push(&mut self, piece: &[u8]) -> (String, bool) {
        self.bytes.extend_from_slice(piece);
        if let Some(index) = self
            .stops
            .iter()
            .filter_map(|stop| {
                self.bytes
                    .windows(stop.len())
                    .position(|window| window == stop.as_bytes())
            })
            .min()
        {
            let text = String::from_utf8_lossy(&self.bytes[..index]).into_owned();
            self.bytes.clear();
            return (text, true);
        }

        let keep = self
            .stops
            .iter()
            .filter_map(|stop| {
                let max_len = self.bytes.len().min(stop.len() - 1);
                (1..=max_len)
                    .rev()
                    .find(|&len| self.bytes.ends_with(&stop.as_bytes()[..len]))
            })
            .max()
            .unwrap_or(0);
        let mut end = self.bytes.len() - keep;
        if let Some(chunk) = self.bytes[..end].utf8_chunks().last() {
            let invalid = chunk.invalid();
            if std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none()) {
                end -= invalid.len();
            }
        }
        let text = String::from_utf8_lossy(&self.bytes[..end]).into_owned();
        self.bytes.drain(..end);
        (text, false)
    }

    fn finish(self) -> String {
        String::from_utf8_lossy(&self.bytes).into_owned()
    }
}

struct GenerationResponse<'a> {
    stream: &'a mut TcpStream,
    is_chat: bool,
    streaming: bool,
    model_name: &'a str,
    created: u64,
    text: String,
    include_usage: bool,
}

impl GenerationResponse<'_> {
    fn start(&mut self) -> Result<()> {
        if self.streaming {
            self.stream.set_nodelay(true)?;
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{CORS}Connection: close\r\n\r\n"
            );
            self.stream.write_all(header.as_bytes())?;
            if self.is_chat {
                self.stream.write_all(
                    sse_chunk_with_role("", true, self.model_name, self.created, None, 0, true)
                        .as_bytes(),
                )?;
            }
        }
        Ok(())
    }

    fn write_text(&mut self, text: &str, completion_tokens: usize) -> Result<()> {
        if self.streaming {
            if !text.is_empty() {
                self.stream.write_all(
                    sse_chunk(
                        text,
                        self.is_chat,
                        self.model_name,
                        self.created,
                        None,
                        completion_tokens,
                    )
                    .as_bytes(),
                )?;
            }
        } else {
            self.text.push_str(text);
        }
        Ok(())
    }

    fn inference_error(&mut self, err: &SiliexError) -> Result<()> {
        if self.streaming {
            self.stream.write_all(
                format!("data: {}\n\ndata: [DONE]\n\n", error_json(&err.to_string())).as_bytes(),
            )?;
            Ok(())
        } else {
            send_error(self.stream, "500 Internal Server Error", &err.to_string())
        }
    }

    fn finish(self, prompt_tokens: usize, completion_tokens: usize, reason: &str) -> Result<()> {
        if self.streaming {
            self.stream.write_all(
                sse_chunk(
                    "",
                    self.is_chat,
                    self.model_name,
                    self.created,
                    Some(reason),
                    completion_tokens,
                )
                .as_bytes(),
            )?;
            if self.include_usage {
                self.stream.write_all(
                    sse_usage_chunk(
                        self.is_chat,
                        self.model_name,
                        self.created,
                        prompt_tokens,
                        completion_tokens,
                    )
                    .as_bytes(),
                )?;
            }
            self.stream.write_all(b"data: [DONE]\n\n")?;
            return Ok(());
        }

        let total_tokens = prompt_tokens + completion_tokens;
        let usage = format!(
            "{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}"
        );
        let text = json_escape(&self.text);
        let model = json_escape(self.model_name);
        let created = self.created;
        let body = if self.is_chat {
            format!(
                "{{\"id\":\"chatcmpl-siliex-{created}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{text}\"}},\"finish_reason\":\"{reason}\"}}],\"usage\":{usage}}}"
            )
        } else {
            format!(
                "{{\"id\":\"cmpl-siliex-{created}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"text\":\"{text}\",\"finish_reason\":\"{reason}\"}}],\"usage\":{usage}}}"
            )
        };
        send_response(self.stream, "200 OK", "application/json", &body)
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if c < '\u{20}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn sse_chunk(
    content: &str,
    is_chat: bool,
    model: &str,
    created: u64,
    reason: Option<&str>,
    completion_tokens: usize,
) -> String {
    sse_chunk_with_role(
        content,
        is_chat,
        model,
        created,
        reason,
        completion_tokens,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn sse_chunk_with_role(
    content: &str,
    is_chat: bool,
    model: &str,
    created: u64,
    reason: Option<&str>,
    completion_tokens: usize,
    include_role: bool,
) -> String {
    let content = json_escape(content);
    let model = json_escape(model);
    let reason = reason.map_or_else(|| "null".to_string(), |reason| format!("\"{reason}\""));
    if is_chat {
        let delta = if reason == "null" {
            if include_role {
                format!("{{\"role\":\"assistant\",\"content\":\"{content}\"}}")
            } else {
                format!("{{\"content\":\"{content}\"}}")
            }
        } else {
            "{}".to_string()
        };
        format!(
            "data: {{\"id\":\"chatcmpl-siliex-{created}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"siliex_completion_tokens\":{completion_tokens},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{reason}}}]}}\n\n"
        )
    } else {
        format!(
            "data: {{\"id\":\"cmpl-siliex-{created}\",\"object\":\"text_completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"text\":\"{content}\",\"finish_reason\":{reason}}}]}}\n\n"
        )
    }
}

fn sse_usage_chunk(
    is_chat: bool,
    model: &str,
    created: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let total_tokens = prompt_tokens + completion_tokens;
    let model = json_escape(model);
    let (id, object) = if is_chat {
        (
            format!("chatcmpl-siliex-{created}"),
            "chat.completion.chunk",
        )
    } else {
        (format!("cmpl-siliex-{created}"), "text_completion.chunk")
    };
    format!(
        "data: {{\"id\":\"{id}\",\"object\":\"{object}\",\"created\":{created},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}\n\n"
    )
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn error_json(message: &str) -> String {
    format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(message))
}

fn send_error(stream: &mut TcpStream, status: &str, message: &str) -> Result<()> {
    send_response(stream, status, "application/json", &error_json(message))
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n{CORS}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    Ok(())
}

fn unix_time() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
pub(crate) fn playground_html() -> &'static str {
    include_str!("server/playground.html")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendKind;
    use crate::gpu_orchestrator::ImagePipelineConfig;
    use crate::scheduler::tests::fixture;
    use std::io::Read;
    use std::net::Shutdown;

    fn request(raw: &[u8]) -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let (mut stream, _) = listener.accept().unwrap();
                handle_connection(
                    &mut stream,
                    "test-model",
                    None,
                    &Arc::new(Mutex::new(SchedulerTelemetry::default())),
                    |stream, request, is_chat| {
                        assert!(is_chat);
                        let Prompt::Chat(messages) = request.prompt else {
                            panic!("expected chat messages");
                        };
                        assert_eq!(messages.len(), 2);
                        assert_eq!(messages[0].role, ChatRole::System);
                        assert_eq!(messages[1].role, ChatRole::User);
                        assert_eq!(messages[1].content, "hello\n😀");
                        assert_eq!(request.max_tokens, 42);
                        assert_eq!(request.sample_params.temperature, 0.25);
                        assert!(request.stream && request.json_mode);
                        assert_eq!(request.stop, ["END", "終"]);
                        let chunk = sse_chunk("hello\nworld", true, "test-model", 123, None, 3);
                        send_response(stream, "200 OK", "text/event-stream", &chunk)
                    },
                )
                .unwrap();
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            client.write_all(raw).unwrap();
            client.shutdown(Shutdown::Write).unwrap();
            let mut result = String::new();
            client.read_to_string(&mut result).unwrap();
            worker.join().unwrap();
            result
        })
    }

    fn post(body: &str) -> String {
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        request(raw.as_bytes())
    }

    fn serial_completion(server: &HttpServer<'_>, body: &str) -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        let body = json::parse(body).unwrap();
        let request = CompletionRequest::parse(&body, false).unwrap();
        server
            .handle_completion(&mut stream, request, false)
            .unwrap();
        drop(stream);
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn serial_sse_finishes_even_when_gpu_telemetry_fails() {
        let (gguf, tokenizer, _) = fixture("telemetry-failure");
        let mut model = Transformer::with_backend(&gguf, 1, BackendKind::Cuda).unwrap();
        if model.vram_used_bytes() == 0 {
            return;
        }
        let pipeline = ImagePipelineOrchestrator::new(ImagePipelineConfig {
            llm_reserved_mb: 0,
            ..ImagePipelineConfig::default()
        })
        .unwrap();
        let api = ImageApi {
            pipeline: Arc::new(pipeline),
            status: Mutex::new(InferenceStatus::default()),
            serial_active: AtomicUsize::new(0),
        };
        assert!(api.update_model(&model).is_err());
        let mut server = HttpServer::new(&mut model, &tokenizer, KvDtype::F16, 64);
        server.image_api = Some(Arc::new(api));
        let response = serial_completion(
            &server,
            r#"{"prompt":"t1","max_tokens":0,"stream":true,"stream_options":{"include_usage":true}}"#,
        );
        assert!(response.contains(r#""finish_reason":"length""#));
        assert!(response.contains(r#""completion_tokens":0"#));
        assert!(response.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn serial_json_sse_reports_an_error_when_no_candidate_is_valid() {
        let (_gguf, tokenizer, mut model) = fixture("serial-json-no-candidate");
        let server = HttpServer::new(&mut model, &tokenizer, KvDtype::F32, 64);
        let response = serial_completion(
            &server,
            r#"{"prompt":"t1","max_tokens":1,"stream":true,"response_format":{"type":"json_object"}}"#,
        );
        assert!(response.contains("no valid token for the current JSON grammar state"));
        assert!(response.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn playground_contains_local_api_and_telemetry_controls() {
        let html = playground_html();
        for marker in [
            "/v1/chat/completions",
            "siliex_completion_tokens",
            "response_format",
            "chat-temperature",
            "chat-tokens",
            "chat-json",
            "512x512",
            "768x768",
            "1024x1024",
            "/v1/images/models",
            "/v1/images/models/select",
            "/v1/images/generations",
            "report.summary",
            "data:image/png;base64,",
            "/v1/gpu/status",
            "bar-llm",
            "bar-image",
            "bar-free",
            "photon_live_kv_compression_ratio",
        ] {
            assert!(html.contains(marker), "missing {marker}");
        }
        assert!(!html.contains("https://"));
        assert!(!html.contains("<script src="));
    }

    #[test]
    fn valid_chat_request_decodes_json_and_returns_sse() {
        let body = r#"{
            "messages": [{"role":"system","content":"test"}, {"role":"user","content":"hello\n\uD83D\uDE00"}],
            "max_tokens":42, "temperature":2.5e-1, "stream":true,
            "response_format":{"type":"json_object"}, "stop":["END","終"]
        }"#;
        let response = post(body);
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response.contains("Content-Type: text/event-stream\r\n"));
        assert!(response.contains("\r\n\r\ndata: {"));
        assert!(response.contains("\"object\":\"chat.completion.chunk\""));
        assert!(response.contains("\"model\":\"test-model\""));
        assert!(response.contains("hello\\nworld"));
        assert_eq!(json_escape("a\"b\n"), "a\\\"b\\n");
        assert!(sse_chunk("", true, "test-model", 123, Some("stop"), 3)
            .contains(r#""delta":{},"finish_reason":"stop""#));
    }

    #[test]
    fn malformed_http_and_oversized_requests_return_4xx() {
        let oversized = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            http::MAX_BODY_BYTES + 1,
        );
        assert!(request(oversized.as_bytes()).starts_with("HTTP/1.1 413 "));
        let oversized_header = format!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Fill: {}\r\n\r\n",
            "a".repeat(16 * 1024)
        );
        assert!(request(oversized_header.as_bytes()).starts_with("HTTP/1.1 413 "));

        for raw in [
            "GET /health HTTP/2\r\nHost: localhost\r\n\r\n",
            "GET /health HTTP/1.1\r\n\r\n",
            "GET /health HTTP/1.1\r\nHost: localhost\r\nNot a header\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: x\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n",
        ] {
            assert!(request(raw.as_bytes()).starts_with("HTTP/1.1 400 "), "{raw:?}");
        }

        assert!(request(b"GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .starts_with("HTTP/1.1 404 "));
        let response = request(b"GET /v1/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(response.starts_with("HTTP/1.1 405 "));
        assert!(response.contains("Allow: POST, OPTIONS\r\n"));
        assert!(
            request(b"GET /health?ready=yes HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .starts_with("HTTP/1.1 200 ")
        );
    }

    #[test]
    fn invalid_json_and_completion_fields_return_400() {
        for body in [
            r#"{"prompt":"hello",}"#,
            r#"{"prompt":"\ué001"}"#,
            r#"{"prompt":"\uD800"}"#,
            r#"{"prompt":"\😀"}"#,
            r#"{"prompt":"hello"} trailing"#,
            r#"{"prompt":"hello","max_tokens":1e}"#,
            r#"{"prompt":"hello","stream":falsey}"#,
            r#"{"prompt":"hello","temperature":9e99}"#,
            r#"{"prompt":"hello","stop":["END",null]}"#,
            r#"{"prompt":"hello","stop":[""]}"#,
            r#"{"messages":[{"role":"user","content":true}]}"#,
            r#"{"messages":[{"role":"other","content":"hello"}]}"#,
            r#"{"messages":[]}"#,
        ] {
            assert!(post(body).starts_with("HTTP/1.1 400 "), "{body}");
        }
        let deep = format!("{}0{}", "[".repeat(64), "]".repeat(64));
        assert!(post(&deep).starts_with("HTTP/1.1 400 "));
    }

    #[test]
    fn stops_and_utf8_sequences_can_span_sse_chunks() {
        let mut pending = PendingOutput::new(&["END", "終"]);
        assert_eq!(pending.push(b"text E"), ("text ".into(), false));
        assert_eq!(pending.push(b"N"), (String::new(), false));
        assert_eq!(pending.push(b"D never emitted"), (String::new(), true));
        assert!(pending.finish().is_empty());

        let mut pending = PendingOutput::new(&["END", "終"]);
        let bytes = "日終".as_bytes();
        assert_eq!(pending.push(&bytes[..2]), (String::new(), false));
        assert_eq!(pending.push(&bytes[2..4]), ("日".into(), false));
        assert_eq!(pending.push(&bytes[4..]), (String::new(), true));

        let mut pending = PendingOutput::new(&["END"]);
        assert_eq!(pending.push(b"E"), (String::new(), false));
        assert_eq!(pending.push(b"x EN"), ("Ex ".into(), false));
        assert_eq!(pending.finish(), "EN");
    }

    #[test]
    fn openai_sampling_aliases_and_stream_options_parse() {
        let raw = r#"{
            "prompt":"hello",
            "max_completion_tokens":7,
            "temperature":0.4,
            "top_p":0.81,
            "top_k":12,
            "min_p":0.03,
            "seed":123456789,
            "presence_penalty":0.2,
            "frequency_penalty":0.3,
            "repeat_penalty":1.05,
            "repeat_last_n":19,
            "stream":true,
            "stream_options":{"include_usage":true}
        }"#;
        let body = json::parse(raw).unwrap();
        let request = CompletionRequest::parse(&body, false).unwrap();
        assert_eq!(request.max_tokens, 7);
        assert!(request.include_usage);
        let params = &request.sample_params;
        assert_eq!(params.temperature, 0.4);
        assert_eq!(params.top_p, 0.81);
        assert_eq!(params.top_k, 12);
        assert_eq!(params.min_p, 0.03);
        assert_eq!(params.seed, 123456789);
        assert_eq!(params.presence_penalty, 0.2);
        assert_eq!(params.frequency_penalty, 0.3);
        assert_eq!(params.repeat_penalty, 1.05);
        assert_eq!(params.repeat_last_n, 19);

        for aliased in [
            r#"{"prompt":"x","max_completion_tokens":3}"#,
            r#"{"prompt":"x","n_predict":4}"#,
        ] {
            let body = json::parse(aliased).unwrap();
            let request = CompletionRequest::parse(&body, false).unwrap();
            assert!(matches!(request.max_tokens, 3 | 4));
        }
    }

    #[test]
    fn sse_first_delta_role_and_usage_chunk_shapes() {
        let first = sse_chunk_with_role("", true, "test-model", 9, None, 0, true);
        assert!(first.contains(r#""delta":{"role":"assistant","content":""}"#));
        let usage = sse_usage_chunk(true, "test-model", 9, 11, 5);
        assert!(usage.starts_with("data: {"));
        assert!(usage.contains(r#""choices":[]"#));
        assert!(usage
            .contains(r#""usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16}"#));
        assert!(inject_prefix_metrics(
            r#"{"x":1}"#.into(),
            PrefixCacheMetrics {
                hits: 2,
                saved_tokens: 9,
                entries: 1
            }
        )
        .contains(r#""prefix_cache_saved_tokens":9"#));
    }

    #[test]
    fn tcp_half_close_is_detected_for_cancellation_polling() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (mut server_side, _) = listener.accept().unwrap();
        assert!(!client_disconnected(&mut server_side));
        drop(client);
        for _ in 0..20 {
            if client_disconnected(&mut server_side) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("closed peer was not detected");
    }
}
