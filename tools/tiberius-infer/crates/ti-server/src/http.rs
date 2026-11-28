//! Zero-dependency multi-threaded HTTP/1.1 + SSE inference server (`ti-server`).
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `GET  /metrics` (Prometheus text exposition from `ti_sched::EngineMetrics`)
//! - `POST /v1/chat/completions` (OpenAI Chat Completions JSON + SSE streaming + `tool_calls` + `reasoning_content` + `cached_tokens`)
//! - `POST /v1/messages` (Anthropic Messages JSON + SSE `message_start`/`content_block_*`/`message_delta`/`message_stop`)

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ti_format::json::{parse_json, JVal};
use ti_sched::{
    EngineMetrics, FinishReason, ModelRunner, Priority, RequestSubmission, SamplingParams,
    Scheduler, SchedulerConfig, StepDelta,
};

use crate::tokenizer::{
    json_escape, jval_to_json, ChatMessage, Hy4Tokenizer, ReasoningEffort, StreamUtf8Decoder,
    ToolCall, ToolSpec,
};

#[derive(Clone)]
pub struct ServerConfig {
    pub model_id: String,
    pub max_context: usize,
    pub vram_experts_loaded: usize,
    pub total_vram_bytes: usize,
}

struct PendingQueue {
    items: VecDeque<RequestSubmission>,
    shutdown: bool,
}

/// Shared handle to the background continuous-batching scheduler thread.
pub struct EngineHandle {
    queue: Arc<(Mutex<PendingQueue>, Condvar)>,
    next_req_id: AtomicU64,
    pub tokenizer: Arc<Hy4Tokenizer>,
    pub metrics: Arc<EngineMetrics>,
    pub cfg: ServerConfig,
    shutdown_flag: Arc<AtomicBool>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl EngineHandle {
    pub fn spawn<R: ModelRunner + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
    ) -> Arc<Self> {
        let metrics = Arc::new(EngineMetrics::default());
        metrics
            .vram_bytes_used
            .store(srv_cfg.total_vram_bytes as u64, Ordering::Relaxed);
        metrics
            .vram_experts_loaded
            .store(srv_cfg.vram_experts_loaded as u64, Ordering::Relaxed);
        let queue = Arc::new((
            Mutex::new(PendingQueue {
                items: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let q_w = Arc::clone(&queue);
        let m_w = Arc::clone(&metrics);
        let worker = thread::Builder::new()
            .name("ti-scheduler".to_string())
            .spawn(move || {
                let mut runner = runner;
                if let Err(e) = runner.on_worker_start() {
                    eprintln!("[ti-scheduler] worker init error: {e}");
                }
                let mut sched = Scheduler::new(runner, sched_cfg, m_w);
                loop {
                    let mut should_exit = false;
                    {
                        let (lock, cv) = &*q_w;
                        let mut g = lock.lock().unwrap();
                        while g.items.is_empty() && !sched.has_work() && !g.shutdown {
                            g = cv.wait_timeout(g, Duration::from_millis(200)).unwrap().0;
                        }
                        while let Some(req) = g.items.pop_front() {
                            sched.submit(req);
                        }
                        if g.shutdown && !sched.has_work() {
                            should_exit = true;
                        }
                    }
                    if should_exit {
                        sched.runner.flush_profile();
                        break;
                    }
                    if sched.has_work() {
                        if let Err(e) = sched.step() {
                            eprintln!("[ti-scheduler] step error: {e}");
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
            })
            .expect("spawn scheduler worker");

        Arc::new(Self {
            queue,
            next_req_id: AtomicU64::new(1),
            tokenizer: Arc::new(tokenizer),
            metrics,
            cfg: srv_cfg,
            shutdown_flag,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> (u64, mpsc::Receiver<StepDelta>) {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        let (lock, cv) = &*self.queue;
        let mut g = lock.lock().unwrap();
        g.items.push_back(RequestSubmission {
            req_id,
            priority,
            prompt_tokens,
            sampling,
            tx,
        });
        cv.notify_one();
        (req_id, rx)
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let (lock, cv) = &*self.queue;
        {
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let (lock, cv) = &*self.queue;
        {
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

pub fn serve(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;
    let mut conns: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Relaxed) && !engine.shutdown_flag.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                let eng = Arc::clone(&engine);
                let h = thread::spawn(move || handle_connection(stream, eng));
                conns.push(h);
                conns.retain(|j| !j.is_finished());
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return Err(format!("accept error: {e}"));
            }
        }
    }
    for h in conns {
        let _ = h.join();
    }
    engine.shutdown();
    Ok(())
}

#[cfg(test)]
pub fn bind_and_run_background(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    let h = thread::spawn(move || {
        let _ = serve(listener, engine, stop);
    });
    Ok((local, h))
}

struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    close_conn: bool,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        let low = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &low)
            .map(|(_, v)| v.as_str())
    }
}

fn read_http_request(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, String> {
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("read req line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let line = req_line.trim_end_matches(['\r', '\n']);
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let raw_target = parts.next().unwrap_or("/");
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();

    let mut headers = Vec::new();
    let mut content_len = 0usize;
    let mut chunked = false;
    let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
    loop {
        let mut hline = String::new();
        let hn = reader
            .read_line(&mut hline)
            .map_err(|e| format!("read header: {e}"))?;
        if hn == 0 {
            break;
        }
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim().to_string();
            if kl == "content-length" {
                content_len = vt.parse::<usize>().unwrap_or(0);
            } else if kl == "transfer-encoding" && vt.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if kl == "connection" {
                if vt.eq_ignore_ascii_case("close") {
                    close_conn = true;
                } else if vt.eq_ignore_ascii_case("keep-alive") {
                    close_conn = false;
                }
            }
            headers.push((kl, vt));
        }
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(hex, 16).unwrap_or(0);
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let mut chunk = vec![0u8; sz];
            reader
                .read_exact(&mut chunk)
                .map_err(|e| format!("read chunk: {e}"))?;
            body.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_len > 0 {
        if content_len > 32 * 1024 * 1024 {
            return Err("request body > 32 MiB limit".to_string());
        }
        body.resize(content_len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body: {e}"))?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        close_conn,
    }))
}

fn handle_connection(stream: TcpStream, engine: Arc<EngineHandle>) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    loop {
        let req = match read_http_request(&mut reader) {
            Ok(Some(r)) => r,
            _ => break,
        };
        let keep_open = dispatch_request(&req, &mut writer, &engine);
        if !keep_open || req.close_conn {
            break;
        }
    }
}

fn write_response(
    w: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    close_conn: bool,
) -> bool {
    let conn = if close_conn { "close" } else { "keep-alive" };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    if w.write_all(head.as_bytes()).is_err() {
        return false;
    }
    if w.write_all(body).is_err() {
        return false;
    }
    let _ = w.flush();
    !close_conn
}

fn write_json_error(w: &mut TcpStream, status: &str, msg: &str, close: bool) -> bool {
    let body = format!("{{\"error\":{{\"message\":{}}}}}", json_escape(msg));
    write_response(w, status, "application/json", body.as_bytes(), close)
}

fn begin_sse(w: &mut TcpStream) -> bool {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    w.write_all(head.as_bytes()).is_ok() && w.flush().is_ok()
}

fn send_sse_data(w: &mut TcpStream, json: &str) -> bool {
    let msg = format!("data: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

fn send_sse_event(w: &mut TcpStream, event: &str, json: &str) -> bool {
    let msg = format!("event: {event}\ndata: {json}\n\n");
    w.write_all(msg.as_bytes()).is_ok() && w.flush().is_ok()
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn dispatch_request(req: &HttpRequest, w: &mut TcpStream, engine: &EngineHandle) -> bool {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"loaded\":true,\"max_context\":{},\"vram_experts\":{},\"vram_bytes\":{}}}",
                json_escape(&engine.cfg.model_id),
                engine.cfg.max_context,
                engine.cfg.vram_experts_loaded,
                engine.cfg.total_vram_bytes,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"tiberius-infer\"}}]}}",
                json_escape(&engine.cfg.model_id),
                unix_secs(),
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/metrics") => {
            let text = engine.metrics.render_prometheus();
            write_response(
                w,
                "200 OK",
                "text/plain; version=0.0.4",
                text.as_bytes(),
                req.close_conn,
            )
        }
        ("POST", "/v1/chat/completions") => handle_openai_chat(req, w, engine),
        ("POST", "/v1/messages") => handle_anthropic_messages(req, w, engine),
        _ => write_json_error(w, "404 Not Found", "not found", req.close_conn),
    }
}

fn extract_text_content(val: &JVal) -> String {
    match val {
        JVal::Str(s) => s.clone(),
        JVal::Arr(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str().ok()) {
                    out.push_str(t);
                } else if let Some(c) = item.get("content").and_then(|v| v.as_str().ok()) {
                    out.push_str(c);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_priority(root: &JVal, req: &HttpRequest) -> Priority {
    let hdr = req.header("x-priority").unwrap_or("");
    let body_p = root
        .get("priority")
        .or_else(|| root.get("x_priority"))
        .and_then(|v| v.as_str().ok())
        .unwrap_or("");
    if hdr.eq_ignore_ascii_case("batch") || body_p.eq_ignore_ascii_case("batch") {
        Priority::Batch
    } else {
        Priority::Interactive
    }
}

fn parse_effort_openai(root: &JVal) -> ReasoningEffort {
    if let Some(s) = root.get("reasoning_effort").and_then(|v| v.as_str().ok()) {
        return match s.to_ascii_lowercase().as_str() {
            "max" => ReasoningEffort::Max,
            "none" | "no_think" | "disabled" | "off" => ReasoningEffort::NoThink,
            _ => ReasoningEffort::High,
        };
    }
    if let Some(JVal::Obj(kw)) = root.get("chat_template_kwargs") {
        if let Some(JVal::Bool(false)) = kw.get("enable_thinking") {
            return ReasoningEffort::NoThink;
        }
    }
    ReasoningEffort::High
}

fn parse_openai_tools(root: &JVal) -> Vec<ToolSpec> {
    let mut out = Vec::new();
    let Some(JVal::Arr(arr)) = root.get("tools") else {
        return out;
    };
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str().ok()) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_string();
        let parameters_json = f
            .get("parameters")
            .map(jval_to_json)
            .unwrap_or_else(|| "{}".to_string());
        out.push(ToolSpec {
            name: name.to_string(),
            description,
            parameters_json,
        });
    }
    out
}

fn parse_sampling(root: &JVal, stop_tokens: &[i32]) -> SamplingParams {
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(2048)
        .max(1) as usize;
    let temperature = root
        .get("temperature")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.95) as f32;
    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(0)
        .max(0) as usize;
    let seed = root
        .get("seed")
        .and_then(|v| v.as_u64().ok())
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    SamplingParams {
        temperature,
        top_p,
        top_k,
        max_tokens,
        seed,
        stop_tokens: stop_tokens.to_vec(),
    }
}

fn openai_finish_reason_str(fr: Option<FinishReason>, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_calls"
    } else {
        match fr {
            Some(FinishReason::Length) => "length",
            _ => "stop",
        }
    }
}

fn format_tool_calls_json(calls: &[ToolCall], include_index: bool) -> String {
    let items: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, tc)| {
            if include_index {
                format!(
                    "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            } else {
                format!(
                    "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                    json_escape(&tc.id),
                    json_escape(&tc.name),
                    json_escape(&tc.arguments_json),
                )
            }
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn handle_openai_chat(req: &HttpRequest, w: &mut TcpStream, engine: &EngineHandle) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let msg_arr = match root.get("messages").and_then(|v| v.as_arr().ok()) {
        Some(a) => a,
        None => {
            return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn)
        }
    };
    let mut messages = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role = item
            .get("role")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("user")
            .to_string();
        let content = item.get("content").map(extract_text_content).unwrap_or_default();
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(|v| v.as_str().ok())
            .map(ToString::to_string);
        let mut tool_calls = Vec::new();
        if let Some(JVal::Arr(tcs)) = item.get("tool_calls") {
            for (idx, tc) in tcs.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str().ok())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("call_{}", idx + 1));
                let f = tc.get("function").unwrap_or(tc);
                let fn_name = f
                    .get("name")
                    .and_then(|v| v.as_str().ok())
                    .unwrap_or("")
                    .to_string();
                let args_json = match f.get("arguments") {
                    Some(JVal::Str(s)) => s.clone(),
                    Some(v) => jval_to_json(v),
                    None => "{}".to_string(),
                };
                tool_calls.push(ToolCall {
                    id,
                    name: fn_name,
                    arguments_json: args_json,
                });
            }
        }
        messages.push(ChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
        });
    }

    let tools = parse_openai_tools(&root);
    let effort = parse_effort_openai(&root);
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
    let priority = parse_priority(&root, req);
    let sampling = parse_sampling(&root, &engine.tokenizer.stop_tokens);

    let prompt_str = engine.tokenizer.format_prompt(&messages, &tools, effort, true);
    let prompt_tokens = engine.tokenizer.encode(&prompt_str, false);
    let prompt_count = prompt_tokens.len();
    let model = root
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or(&engine.cfg.model_id)
        .to_string();

    let (req_id, rx) = engine.submit(priority, prompt_tokens, sampling);
    let chat_id = format!("chatcmpl-{req_id}");
    let created = unix_secs();
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = None;
        while let Ok(ev) = rx.recv() {
            cached_tokens = ev.cached_tokens;
            completion_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id {
                if !engine.tokenizer.stop_tokens.contains(&tid) {
                    tok_ids.push(tid);
                }
            }
            if ev.finished {
                finish_reason = ev.finish_reason;
                break;
            }
        }
        let raw = engine.tokenizer.decode(&tok_ids, true);
        let parsed = engine.tokenizer.parse_completion(&raw, started_in_think);
        let fr = openai_finish_reason_str(finish_reason, !parsed.tool_calls.is_empty());

        let content_json = if parsed.content.is_empty() && !parsed.tool_calls.is_empty() {
            "null".to_string()
        } else {
            json_escape(&parsed.content)
        };
        let mut extra_fields = String::new();
        if !parsed.reasoning_content.is_empty() {
            extra_fields.push_str(&format!(
                ",\"reasoning_content\":{}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.tool_calls.is_empty() {
            extra_fields.push_str(&format!(
                ",\"tool_calls\":{}",
                format_tool_calls_json(&parsed.tool_calls, false)
            ));
        }
        let body = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{extra_fields}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}",
            json_escape(&chat_id),
            json_escape(&model),
            json_escape(fr),
            prompt_count + completion_tokens,
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    // Streaming OpenAI SSE
    if !begin_sse(w) {
        return false;
    }
    let init_chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}",
        json_escape(&chat_id),
        json_escape(&model),
    );
    if !send_sse_data(w, &init_chunk) {
        return false;
    }

    let mut dec = StreamUtf8Decoder::default();
    let mut in_think = started_in_think;
    let mut in_tool = false;
    let mut raw_full = String::new();
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = None;

    while let Ok(ev) = rx.recv() {
        cached_tokens = ev.cached_tokens;
        completion_tokens = ev.completion_tokens;
        if let Some(tid) = ev.token_id {
            if !engine.tokenizer.stop_tokens.contains(&tid) {
                if engine.tokenizer.think_open_id == Some(tid) {
                    in_think = true;
                    raw_full.push_str(engine.tokenizer.think_open_str);
                } else if engine.tokenizer.think_close_id == Some(tid) {
                    in_think = false;
                    raw_full.push_str(engine.tokenizer.think_close_str);
                } else {
                    let piece = dec.push_token(&engine.tokenizer, tid, true);
                    raw_full.push_str(&piece);
                    if engine.tokenizer.is_tool_call_marker(&piece, &raw_full) {
                        in_tool = true;
                    }
                    if !piece.is_empty() && !in_tool {
                        let delta_field = if in_think {
                            format!("{{\"reasoning_content\":{}}}", json_escape(&piece))
                        } else {
                            format!("{{\"content\":{}}}", json_escape(&piece))
                        };
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_field},\"finish_reason\":null}}]}}",
                            json_escape(&chat_id),
                            json_escape(&model),
                        );
                        if !send_sse_data(w, &chunk) {
                            return false;
                        }
                    }
                }
            }
        }
        if ev.finished {
            finish_reason = ev.finish_reason;
            break;
        }
    }
    let tail = dec.flush();
    if !tail.is_empty() {
        raw_full.push_str(&tail);
        if !in_tool {
            let delta_field = if in_think {
                format!("{{\"reasoning_content\":{}}}", json_escape(&tail))
            } else {
                format!("{{\"content\":{}}}", json_escape(&tail))
            };
            let chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_field},\"finish_reason\":null}}]}}",
                json_escape(&chat_id),
                json_escape(&model),
            );
            let _ = send_sse_data(w, &chunk);
        }
    }

    let parsed = engine.tokenizer.parse_completion(&raw_full, started_in_think);
    if !parsed.tool_calls.is_empty() {
        let tc_delta = format!(
            "{{\"tool_calls\":{}}}",
            format_tool_calls_json(&parsed.tool_calls, true)
        );
        let chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{tc_delta},\"finish_reason\":null}}]}}",
            json_escape(&chat_id),
            json_escape(&model),
        );
        let _ = send_sse_data(w, &chunk);
    }

    let fr = openai_finish_reason_str(finish_reason, !parsed.tool_calls.is_empty());
    let final_chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}}}",
        json_escape(&chat_id),
        json_escape(&model),
        json_escape(fr),
        prompt_count + completion_tokens,
    );
    let _ = send_sse_data(w, &final_chunk);
    let _ = w.write_all(b"data: [DONE]\n\n");
    let _ = w.flush();
    false
}

fn handle_anthropic_messages(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &EngineHandle,
) -> bool {
    let root = match parse_json(&req.body, true) {
        Ok(v) => v,
        Err(e) => return write_json_error(w, "400 Bad Request", &e, req.close_conn),
    };
    let mut messages = Vec::new();
    if let Some(sys) = root.get("system") {
        let st = extract_text_content(sys);
        if !st.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: st,
                reasoning_content: None,
                tool_calls: vec![],
            });
        }
    }
    let Some(msg_arr) = root.get("messages").and_then(|v| v.as_arr().ok()) else {
        return write_json_error(w, "400 Bad Request", "missing 'messages'", req.close_conn);
    };
    for item in msg_arr {
        let role = item
            .get("role")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("user")
            .to_string();
        match item.get("content") {
            Some(JVal::Str(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s.clone(),
                    reasoning_content: None,
                    tool_calls: vec![],
                });
            }
            Some(JVal::Arr(blocks)) => {
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for b in blocks {
                    let btype = b.get("type").and_then(|v| v.as_str().ok()).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str().ok()) {
                                text.push_str(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|v| v.as_str().ok()) {
                                thinking.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("toolu_1")
                                .to_string();
                            let name = b
                                .get("name")
                                .and_then(|v| v.as_str().ok())
                                .unwrap_or("")
                                .to_string();
                            let args = b
                                .get("input")
                                .map(jval_to_json)
                                .unwrap_or_else(|| "{}".to_string());
                            tool_calls.push(ToolCall {
                                id,
                                name,
                                arguments_json: args,
                            });
                        }
                        "tool_result" => {
                            let res = b
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            tool_results.push(res);
                        }
                        _ => {}
                    }
                }
                if !tool_results.is_empty() {
                    for tr in tool_results {
                        messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: tr,
                            reasoning_content: None,
                            tool_calls: vec![],
                        });
                    }
                } else {
                    messages.push(ChatMessage {
                        role,
                        content: text,
                        reasoning_content: if thinking.is_empty() {
                            None
                        } else {
                            Some(thinking)
                        },
                        tool_calls,
                    });
                }
            }
            _ => {}
        }
    }

    let mut tools = Vec::new();
    if let Some(JVal::Arr(arr)) = root.get("tools") {
        for t in arr {
            if let Some(name) = t.get("name").and_then(|v| v.as_str().ok()) {
                tools.push(ToolSpec {
                    name: name.to_string(),
                    description: t
                        .get("description")
                        .and_then(|v| v.as_str().ok())
                        .unwrap_or("")
                        .to_string(),
                    parameters_json: t
                        .get("input_schema")
                        .map(jval_to_json)
                        .unwrap_or_else(|| "{}".to_string()),
                });
            }
        }
    }

    let effort = match root
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|v| v.as_str().ok())
    {
        Some("disabled") => ReasoningEffort::NoThink,
        _ => ReasoningEffort::High,
    };
    let stream = matches!(root.get("stream"), Some(JVal::Bool(true)));
    let priority = parse_priority(&root, req);
    let sampling = parse_sampling(&root, &engine.tokenizer.stop_tokens);

    let prompt_str = engine.tokenizer.format_prompt(&messages, &tools, effort, true);
    let prompt_tokens = engine.tokenizer.encode(&prompt_str, false);
    let input_tokens = prompt_tokens.len();
    let model = root
        .get("model")
        .and_then(|v| v.as_str().ok())
        .unwrap_or(&engine.cfg.model_id)
        .to_string();

    let (req_id, rx) = engine.submit(priority, prompt_tokens, sampling);
    let msg_id = format!("msg_{req_id}");
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached = 0usize;
        let mut out_tokens = 0usize;
        let mut finish_reason = None;
        while let Ok(ev) = rx.recv() {
            cached = ev.cached_tokens;
            out_tokens = ev.completion_tokens;
            if let Some(tid) = ev.token_id {
                if !engine.tokenizer.stop_tokens.contains(&tid) {
                    tok_ids.push(tid);
                }
            }
            if ev.finished {
                finish_reason = ev.finish_reason;
                break;
            }
        }
        let raw = engine.tokenizer.decode(&tok_ids, true);
        let parsed = engine.tokenizer.parse_completion(&raw, started_in_think);
        let mut blocks = Vec::new();
        if !parsed.reasoning_content.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":{}}}",
                json_escape(&parsed.reasoning_content)
            ));
        }
        if !parsed.content.is_empty() || parsed.tool_calls.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"text\",\"text\":{}}}",
                json_escape(&parsed.content)
            ));
        }
        for tc in &parsed.tool_calls {
            blocks.push(format!(
                "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{}}}",
                json_escape(&tc.id),
                json_escape(&tc.name),
                if tc.arguments_json.is_empty() {
                    "{}"
                } else {
                    &tc.arguments_json
                }
            ));
        }
        let stop_reason = if !parsed.tool_calls.is_empty() {
            "tool_use"
        } else if finish_reason == Some(FinishReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        };
        let body = format!(
            "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"cache_read_input_tokens\":{cached},\"output_tokens\":{out_tokens}}}}}",
            json_escape(&msg_id),
            json_escape(&model),
            blocks.join(","),
            json_escape(stop_reason),
        );
        return write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn);
    }

    // Streaming Anthropic SSE
    if !begin_sse(w) {
        return false;
    }
    let start_ev = format!(
        "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"cache_read_input_tokens\":0,\"output_tokens\":0}}}}}}",
        json_escape(&msg_id),
        json_escape(&model),
    );
    if !send_sse_event(w, "message_start", &start_ev) {
        return false;
    }

    let mut block_idx = 0usize;
    let mut open_block: Option<&'static str> = None;
    let mut dec = StreamUtf8Decoder::default();
    let mut in_think = started_in_think;
    let mut in_tool = false;
    let mut raw_full = String::new();
    let mut out_tokens = 0usize;
    let mut finish_reason = None;

    let ensure_block = |w: &mut TcpStream,
                        open_block: &mut Option<&'static str>,
                        block_idx: &mut usize,
                        want: &'static str|
     -> bool {
        if *open_block == Some(want) {
            return true;
        }
        if open_block.is_some() {
            let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *block_idx);
            if !send_sse_event(w, "content_block_stop", &stop) {
                return false;
            }
            *block_idx += 1;
        }
        let payload = if want == "thinking" {
            format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}",
                *block_idx
            )
        } else {
            format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}",
                *block_idx
            )
        };
        *open_block = Some(want);
        send_sse_event(w, "content_block_start", &payload)
    };

    while let Ok(ev) = rx.recv() {
        out_tokens = ev.completion_tokens;
        if let Some(tid) = ev.token_id {
            if !engine.tokenizer.stop_tokens.contains(&tid) {
                if engine.tokenizer.think_open_id == Some(tid) {
                    in_think = true;
                    raw_full.push_str(engine.tokenizer.think_open_str);
                } else if engine.tokenizer.think_close_id == Some(tid) {
                    in_think = false;
                    raw_full.push_str(engine.tokenizer.think_close_str);
                } else {
                    let piece = dec.push_token(&engine.tokenizer, tid, true);
                    raw_full.push_str(&piece);
                    if engine.tokenizer.is_tool_call_marker(&piece, &raw_full) {
                        in_tool = true;
                    }
                    if !piece.is_empty() && !in_tool {
                        let bkind = if in_think { "thinking" } else { "text" };
                        if !ensure_block(w, &mut open_block, &mut block_idx, bkind) {
                            return false;
                        }
                        let delta = if in_think {
                            format!(
                                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                                json_escape(&piece)
                            )
                        } else {
                            format!(
                                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                                json_escape(&piece)
                            )
                        };
                        if !send_sse_event(w, "content_block_delta", &delta) {
                            return false;
                        }
                    }
                }
            }
        }
        if ev.finished {
            finish_reason = ev.finish_reason;
            break;
        }
    }
    let tail = dec.flush();
    if !tail.is_empty() {
        raw_full.push_str(&tail);
        if !in_tool {
            let bkind = if in_think { "thinking" } else { "text" };
            if ensure_block(w, &mut open_block, &mut block_idx, bkind) {
                let delta = if in_think {
                    format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                        json_escape(&tail)
                    )
                } else {
                    format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                        json_escape(&tail)
                    )
                };
                let _ = send_sse_event(w, "content_block_delta", &delta);
            }
        }
    }
    if open_block.is_some() {
        let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
        let _ = send_sse_event(w, "content_block_stop", &stop);
        block_idx += 1;
    }

    let parsed = engine.tokenizer.parse_completion(&raw_full, started_in_think);
    for tc in &parsed.tool_calls {
        let bs = format!(
            "{{\"type\":\"content_block_start\",\"index\":{block_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}",
            json_escape(&tc.id),
            json_escape(&tc.name),
        );
        let _ = send_sse_event(w, "content_block_start", &bs);
        let bd = format!(
            "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
            json_escape(&tc.arguments_json),
        );
        let _ = send_sse_event(w, "content_block_delta", &bd);
        let be = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
        let _ = send_sse_event(w, "content_block_stop", &be);
        block_idx += 1;
    }

    let stop_reason = if !parsed.tool_calls.is_empty() {
        "tool_use"
    } else if finish_reason == Some(FinishReason::Length) {
        "max_tokens"
    } else {
        "end_turn"
    };
    let md = format!(
        "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{out_tokens}}}}}",
        json_escape(stop_reason),
    );
    let _ = send_sse_event(w, "message_delta", &md);
    let _ = send_sse_event(w, "message_stop", r#"{"type":"message_stop"}"#);
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{HY4_EOS_ID, HY4_THINK_CLOSE_ID};
    use ti_sched::MockModelRunner;

    fn http_post_raw(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    }

    fn http_get_raw(addr: std::net::SocketAddr, path: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn mock_http_openai_and_anthropic_endpoints() {
        let tok = Hy4Tokenizer::mock_tokenizer();
        // Reply: "ok" inside thinking? Close think then "42" then EOS!
        let reply = vec![
            b'a' as i32,
            HY4_THINK_CLOSE_ID,
            b'4' as i32,
            b'2' as i32,
        ];
        let runner = MockModelRunner::new(tok.vocab_size(), reply, HY4_EOS_ID);
        let engine = EngineHandle::spawn(
            runner,
            SchedulerConfig::default(),
            tok,
            ServerConfig {
                model_id: "hy4-flash".to_string(),
                max_context: 32768,
                vram_experts_loaded: 0,
                total_vram_bytes: 0,
            },
        );
        let stop = Arc::new(AtomicBool::new(false));
        let (addr, handle) =
            bind_and_run_background("127.0.0.1:0", Arc::clone(&engine), Arc::clone(&stop))
                .unwrap();

        let health = http_get_raw(addr, "/health");
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"status\":\"ok\""));

        let models = http_get_raw(addr, "/v1/models");
        assert!(models.contains("\"id\":\"hy4-flash\""));

        // First OpenAI non-streaming request populates radix prefix cache
        let body_sync = r#"{"model":"hy4-flash","messages":[{"role":"system","content":"You are a concise assistant for testing cached prefixes."},{"role":"user","content":"Say 42"}],"stream":false}"#;
        let r1 = http_post_raw(addr, "/v1/chat/completions", body_sync);
        assert!(r1.contains("\"content\":\"42\""));
        assert!(r1.contains("\"reasoning_content\":\"a\""));

        // Second OpenAI request sharing system prefix hits radix cache (`cached_tokens >= 16`)
        let r2 = http_post_raw(
            addr,
            "/v1/chat/completions",
            r#"{"model":"hy4-flash","messages":[{"role":"system","content":"You are a concise assistant for testing cached prefixes."},{"role":"user","content":"Now 43"}],"stream":true}"#,
        );
        assert!(r2.contains("data: [DONE]"));
        assert!(r2.contains("\"reasoning_content\":\"a\""));
        assert!(r2.contains("\"content\":\"4\""));

        // Anthropic SSE endpoint
        let anth = http_post_raw(
            addr,
            "/v1/messages",
            r#"{"model":"hy4-flash","max_tokens":32,"messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
        );
        assert!(anth.contains("event: message_start"));
        assert!(anth.contains("event: content_block_start"));
        assert!(anth.contains("event: message_stop"));

        // Metrics endpoint reports counters
        let met = http_get_raw(addr, "/metrics");
        assert!(met.contains("ti_requests_total 3"));

        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
    }
}
