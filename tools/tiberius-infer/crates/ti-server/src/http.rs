use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ti_format::json::{parse_json, JVal};
use ti_sched::{
    EngineMetrics, FinishReason, ModelRunner, Priority, RequestSubmission, SamplingParams,
    Scheduler, SchedulerConfig, StepDelta,
};

pub use crate::telemetry::{
    AtomicPhaseTelemetry, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData,
};
use crate::telemetry::append_prometheus_roofline;
use crate::tokenizer::{
    json_escape, jval_to_json, ChatMessage, Hy4Tokenizer, ReasoningEffort, StreamUtf8Decoder,
    ToolCall, ToolSpec,
};

pub const MAX_CONNECTIONS: usize = 64;
pub const MAX_ENGINE_QUEUE: usize = 128;
pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HEADER_COUNT: usize = 128;
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
pub const SOCKET_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

const MAX_CHUNK_LINE_BYTES: usize = 1024;
const MAX_COMPLETION_TOKENS: usize = 131_072;

#[inline]
fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[derive(Clone)]
pub struct ServerConfig {
    pub model_id: String,
    pub max_context: usize,
    pub vram_experts_loaded: usize,
    pub total_vram_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull,
    Shutdown,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull => write!(f, "engine queue saturated: max queued requests reached"),
            Self::Shutdown => write!(f, "engine shutting down"),
        }
    }
}

impl std::error::Error for SubmitError {}

struct QueuePermit {
    depth: Arc<AtomicUsize>,
}

impl QueuePermit {
    fn try_acquire(depth: &Arc<AtomicUsize>, max: usize) -> Option<Self> {
        let mut cur = depth.load(Ordering::Acquire);
        loop {
            if cur >= max {
                return None;
            }
            match depth.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    return Some(Self {
                        depth: Arc::clone(depth),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        let prev = self.depth.fetch_sub(1, Ordering::AcqRel);
        assert!(prev > 0);
    }
}

enum ActorCommand {
    Submit {
        req: RequestSubmission,
        permit: QueuePermit,
    },
    Shutdown,
}

pub struct EngineHandle {
    cmd_tx: mpsc::SyncSender<ActorCommand>,
    channel_depth: Arc<AtomicUsize>,
    sched_pending: Arc<AtomicUsize>,
    rejected_total: AtomicU64,
    max_queue: usize,
    next_req_id: AtomicU64,
    pub tokenizer: Arc<Hy4Tokenizer>,
    pub metrics: Arc<EngineMetrics>,
    pub phase_telemetry: Arc<AtomicPhaseTelemetry>,
    pub cfg: ServerConfig,
    shutdown_flag: Arc<AtomicBool>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl EngineHandle {
    pub fn try_spawn<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
    ) -> Result<Arc<Self>, String> {
        Self::try_spawn_with_queue_cap(runner, sched_cfg, tokenizer, srv_cfg, MAX_ENGINE_QUEUE)
    }

    pub fn try_spawn_with_queue_cap<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
        max_queue: usize,
    ) -> Result<Arc<Self>, String> {
        if max_queue == 0 {
            return Err("max_queue must be >= 1".to_string());
        }
        let metrics = Arc::new(EngineMetrics::default());
        metrics
            .vram_bytes_used
            .store(srv_cfg.total_vram_bytes as u64, Ordering::Relaxed);
        metrics
            .vram_experts_loaded
            .store(srv_cfg.vram_experts_loaded as u64, Ordering::Relaxed);
        let engine_kind = runner.engine_kind();
        let phase_telemetry = Arc::new(AtomicPhaseTelemetry::new(engine_kind));
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<ActorCommand>(max_queue.saturating_add(1));
        let channel_depth = Arc::new(AtomicUsize::new(0));
        let sched_pending = Arc::new(AtomicUsize::new(0));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let m_w = Arc::clone(&metrics);
        let telemetry_w = Arc::clone(&phase_telemetry);
        let sched_pending_w = Arc::clone(&sched_pending);
        let shutdown_w = Arc::clone(&shutdown_flag);
        let worker = thread::Builder::new()
            .name("ti-scheduler".to_string())
            .spawn(move || {
                let mut runner = runner;
                if let Err(e) = runner.on_worker_start() {
                    eprintln!("[ti-scheduler] worker init error: {e}");
                }
                telemetry_w.publish(&runner.phase_metrics_snapshot());
                let mut sched = Scheduler::new(runner, sched_cfg, m_w);
                let mut shutdown_requested = false;
                let mut mock_steps = 0u64;
                let mut mock_other_us = 0u64;
                let drain_bound = max_queue.saturating_add(1);

                loop {
                    if !sched.has_work() {
                        if shutdown_requested || shutdown_w.load(Ordering::Acquire) {
                            break;
                        }
                        match cmd_rx.recv_timeout(Duration::from_millis(100)) {
                            Ok(ActorCommand::Submit { req, permit }) => {
                                sched.submit(req);
                                sched_pending_w.store(sched.pending_len(), Ordering::Release);
                                drop(permit);
                            }
                            Ok(ActorCommand::Shutdown) => {
                                shutdown_requested = true;
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }

                    for _ in 0..drain_bound {
                        match cmd_rx.try_recv() {
                            Ok(ActorCommand::Submit { req, permit }) => {
                                sched.submit(req);
                                sched_pending_w.store(sched.pending_len(), Ordering::Release);
                                drop(permit);
                            }
                            Ok(ActorCommand::Shutdown) => {
                                shutdown_requested = true;
                            }
                            Err(mpsc::TryRecvError::Empty) => break,
                            Err(mpsc::TryRecvError::Disconnected) => {
                                shutdown_requested = true;
                                break;
                            }
                        }
                    }

                    let want_shutdown = shutdown_requested || shutdown_w.load(Ordering::Acquire);
                    if want_shutdown && !sched.has_work() {
                        break;
                    }

                    if sched.has_work() {
                        let t_step = Instant::now();
                        let step_res = sched.step();
                        let step_us = t_step.elapsed().as_micros() as u64;
                        sched_pending_w.store(sched.pending_len(), Ordering::Release);
                        match step_res {
                            Err(e) => {
                                eprintln!("[ti-scheduler] step error: {e}");
                                thread::sleep(Duration::from_millis(5));
                            }
                            Ok(0) => {
                                if sched.running_len() == 0
                                    && (shutdown_requested || shutdown_w.load(Ordering::Acquire))
                                {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(1));
                            }
                            Ok(_) => {
                                if engine_kind == EngineKind::Mock {
                                    mock_steps = mock_steps.saturating_add(1);
                                    mock_other_us = mock_other_us.saturating_add(step_us);
                                }
                            }
                        }
                        let mut snap = sched.runner.phase_metrics_snapshot();
                        if engine_kind == EngineKind::Mock {
                            snap.steps = mock_steps;
                            snap.other_us = mock_other_us;
                        }
                        telemetry_w.publish(&snap);
                    }
                }

                sched.runner.flush_profile();
                sched_pending_w.store(0, Ordering::Release);
                let mut final_snap = sched.runner.phase_metrics_snapshot();
                if engine_kind == EngineKind::Mock {
                    final_snap.steps = mock_steps;
                    final_snap.other_us = mock_other_us;
                }
                telemetry_w.publish(&final_snap);
            })
            .map_err(|e| format!("spawn scheduler worker: {e}"))?;

        Ok(Arc::new(Self {
            cmd_tx,
            channel_depth,
            sched_pending,
            rejected_total: AtomicU64::new(0),
            max_queue,
            next_req_id: AtomicU64::new(1),
            tokenizer: Arc::new(tokenizer),
            metrics,
            phase_telemetry,
            cfg: srv_cfg,
            shutdown_flag,
            worker: Mutex::new(Some(worker)),
        }))
    }

    pub fn spawn<R: ModelRunner + PhaseMetricsSnapshot + Send + 'static>(
        runner: R,
        sched_cfg: SchedulerConfig,
        tokenizer: Hy4Tokenizer,
        srv_cfg: ServerConfig,
    ) -> Arc<Self> {
        match Self::try_spawn(runner, sched_cfg, tokenizer, srv_cfg) {
            Ok(h) => h,
            Err(e) => panic!("{e}"),
        }
    }

    pub fn try_submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> Result<(u64, mpsc::Receiver<StepDelta>), SubmitError> {
        if self.shutdown_flag.load(Ordering::Acquire) {
            return Err(SubmitError::Shutdown);
        }
        let pending = self.sched_pending.load(Ordering::Acquire);
        let avail = self.max_queue.saturating_sub(pending);
        let Some(permit) = QueuePermit::try_acquire(&self.channel_depth, avail) else {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(SubmitError::QueueFull);
        };
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        let cmd = ActorCommand::Submit {
            req: RequestSubmission {
                req_id,
                priority,
                prompt_tokens,
                sampling,
                tx,
            },
            permit,
        };
        match self.cmd_tx.try_send(cmd) {
            Ok(()) => Ok((req_id, rx)),
            Err(mpsc::TrySendError::Full(_)) => {
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
                Err(SubmitError::QueueFull)
            }
            Err(mpsc::TrySendError::Disconnected(_)) => Err(SubmitError::Shutdown),
        }
    }

    pub fn submit(
        &self,
        priority: Priority,
        prompt_tokens: Vec<i32>,
        sampling: SamplingParams,
    ) -> (u64, mpsc::Receiver<StepDelta>) {
        match self.try_submit(priority, prompt_tokens, sampling) {
            Ok(pair) => pair,
            Err(_) => {
                let (tx, rx) = mpsc::channel();
                drop(tx);
                (0, rx)
            }
        }
    }

    pub fn actor_queue_depth(&self) -> usize {
        self.channel_depth
            .load(Ordering::Acquire)
            .saturating_add(self.sched_pending.load(Ordering::Acquire))
            .min(self.max_queue)
    }

    pub fn actor_queue_capacity(&self) -> usize {
        self.max_queue
    }

    pub fn actor_rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    pub fn phase_snapshot(&self) -> PhaseTelemetryData {
        self.phase_telemetry.load()
    }

    pub fn render_metrics(&self) -> String {
        let mut out = self.metrics.render_prometheus();
        let snap = self.phase_telemetry.load();
        append_prometheus_roofline(
            &mut out,
            &snap,
            self.actor_queue_depth(),
            self.max_queue,
            self.actor_rejected_total(),
        );
        out
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.try_send(ActorCommand::Shutdown);
        if let Some(h) = lock_unpoisoned(&self.worker).take() {
            let _ = h.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ConnectionLimiter {
    active: AtomicUsize,
    max: usize,
}

struct ConnectionPermit {
    limiter: Arc<ConnectionLimiter>,
}

impl ConnectionLimiter {
    fn new(max: usize) -> Arc<Self> {
        assert!(max > 0, "max_connections must be > 0");
        Arc::new(Self {
            active: AtomicUsize::new(0),
            max,
        })
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnectionPermit {
                        limiter: Arc::clone(self),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn wait_all_closed(&self) {
        const MAX_WAIT_ITERS: usize = 600;
        for _ in 0..MAX_WAIT_ITERS {
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        let prev = self.limiter.active.fetch_sub(1, Ordering::AcqRel);
        assert!(prev > 0);
    }
}

pub fn serve(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    serve_with_max_connections(listener, engine, stop, MAX_CONNECTIONS)
}

pub fn serve_with_max_connections(
    listener: TcpListener,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(), String> {
    assert!(max_connections > 0, "max_connections must be > 0");
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking: {e}"))?;
    let limiter = ConnectionLimiter::new(max_connections);
    let mut conns: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Relaxed) && !engine.shutdown_flag.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(SOCKET_READ_TIMEOUT));
                let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
                let Some(permit) = limiter.try_acquire() else {
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                    let _ = write_json_error(
                        &mut stream,
                        "503 Service Unavailable",
                        "server saturated: max concurrent connections reached",
                        true,
                    );
                    continue;
                };
                let eng = Arc::clone(&engine);
                if let Ok(h) = thread::Builder::new()
                    .name("ti-http-conn".to_string())
                    .spawn(move || {
                        let _permit = permit;
                        handle_connection(stream, eng);
                    })
                {
                    conns.push(h);
                    conns.retain(|j| !j.is_finished());
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                conns.retain(|j| !j.is_finished());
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
    limiter.wait_all_closed();
    engine.shutdown();
    Ok(())
}

pub fn bind_and_run_background(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    bind_and_run_background_with_limit(addr, engine, stop, MAX_CONNECTIONS)
}

pub fn bind_and_run_background_with_limit(
    addr: &str,
    engine: Arc<EngineHandle>,
    stop: Arc<AtomicBool>,
    max_connections: usize,
) -> Result<(std::net::SocketAddr, thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    let h = thread::Builder::new()
        .name("ti-http-accept".to_string())
        .spawn(move || {
            let _ = serve_with_max_connections(listener, engine, stop, max_connections);
        })
        .map_err(|e| format!("spawn accept thread: {e}"))?;
    Ok((local, h))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HttpParseError {
    HeadersTooLarge,
    PayloadTooLarge,
    MalformedRequest(String),
    Io(String),
}

impl HttpParseError {
    pub fn status_line(&self) -> &'static str {
        match self {
            Self::HeadersTooLarge => "431 Request Header Fields Too Large",
            Self::PayloadTooLarge => "413 Payload Too Large",
            Self::MalformedRequest(_) => "400 Bad Request",
            Self::Io(_) => "400 Bad Request",
        }
    }
}

impl std::fmt::Display for HttpParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HeadersTooLarge => write!(f, "request headers exceed limit"),
            Self::PayloadTooLarge => write!(f, "request payload exceeds limit"),
            Self::MalformedRequest(msg) => write!(f, "malformed HTTP request: {msg}"),
            Self::Io(msg) => write!(f, "socket read error: {msg}"),
        }
    }
}

impl std::error::Error for HttpParseError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub close_conn: bool,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let low = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &low)
            .map(|(_, v)| v.as_str())
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    too_large_err: fn() -> HttpParseError,
) -> Result<Option<String>, HttpParseError> {
    let mut raw = Vec::new();
    loop {
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(HttpParseError::Io(e.to_string())),
        };
        if avail.is_empty() {
            break;
        }
        let nl = avail.iter().position(|&b| b == b'\n');
        let take = match nl {
            Some(p) => p + 1,
            None => avail.len(),
        };
        if raw.len().saturating_add(take) > max_bytes {
            return Err(too_large_err());
        }
        raw.extend_from_slice(&avail[..take]);
        reader.consume(take);
        if nl.is_some() {
            break;
        }
    }
    if raw.is_empty() {
        return Ok(None);
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| HttpParseError::MalformedRequest("invalid UTF-8 in HTTP header".to_string()))
}

pub fn read_http_request<R: Read>(
    reader: &mut BufReader<R>,
) -> Result<Option<HttpRequest>, HttpParseError> {
    read_http_request_with_limits(reader, MAX_HEADER_BYTES, MAX_BODY_BYTES)
}

pub fn read_http_request_with_limits<R: Read>(
    reader: &mut BufReader<R>,
    max_header_bytes: usize,
    max_body_bytes: usize,
) -> Result<Option<HttpRequest>, HttpParseError> {
    let Some(req_line) =
        read_bounded_line(reader, max_header_bytes, || HttpParseError::HeadersTooLarge)?
    else {
        return Ok(None);
    };
    let mut total_header_bytes = req_line.len();
    let line = req_line.trim_end_matches(['\r', '\n']);
    let mut parts = line.split_whitespace();
    let method = parts
        .next()
        .filter(|m| !m.is_empty() && m.bytes().all(|b| b.is_ascii_alphabetic()))
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid HTTP method".to_string())
        })?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .filter(|t| t.starts_with('/') || *t == "*")
        .ok_or_else(|| {
            HttpParseError::MalformedRequest("missing or invalid request target".to_string())
        })?;
    let version = parts
        .next()
        .ok_or_else(|| HttpParseError::MalformedRequest("missing HTTP version".to_string()))?;
    if !version.eq_ignore_ascii_case("HTTP/1.1") && !version.eq_ignore_ascii_case("HTTP/1.0") {
        return Err(HttpParseError::MalformedRequest(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    if parts.next().is_some() {
        return Err(HttpParseError::MalformedRequest(
            "unexpected trailing tokens in request line".to_string(),
        ));
    }
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = Vec::new();
    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut close_conn = version.eq_ignore_ascii_case("HTTP/1.0");
    loop {
        let rem_hdr = max_header_bytes.saturating_sub(total_header_bytes);
        if rem_hdr == 0 {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some(hline) =
            read_bounded_line(reader, rem_hdr, || HttpParseError::HeadersTooLarge)?
        else {
            return Err(HttpParseError::MalformedRequest(
                "unexpected EOF in HTTP headers".to_string(),
            ));
        };
        total_header_bytes = total_header_bytes.saturating_add(hline.len());
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err(HttpParseError::HeadersTooLarge);
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            return Err(HttpParseError::MalformedRequest(
                "header line missing ':'".to_string(),
            ));
        };
        let kl = k.trim().to_ascii_lowercase();
        if kl.is_empty() {
            return Err(HttpParseError::MalformedRequest(
                "empty header name".to_string(),
            ));
        }
        let vt = v.trim().to_string();
        if kl == "content-length" {
            let parsed = vt.parse::<usize>().map_err(|_| {
                HttpParseError::MalformedRequest("invalid Content-Length".to_string())
            })?;
            if let Some(prev) = content_len {
                if prev != parsed {
                    return Err(HttpParseError::MalformedRequest(
                        "conflicting Content-Length headers".to_string(),
                    ));
                }
            }
            content_len = Some(parsed);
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

    let mut body = Vec::new();
    if chunked {
        let mut trailer_bytes = 0usize;
        loop {
            let Some(sz_line) = read_bounded_line(reader, MAX_CHUNK_LINE_BYTES, || {
                HttpParseError::MalformedRequest("chunk header line too long".to_string())
            })?
            else {
                return Err(HttpParseError::MalformedRequest(
                    "unexpected EOF in chunked body".to_string(),
                ));
            };
            let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex, 16).map_err(|_| {
                HttpParseError::MalformedRequest(format!("invalid chunk size '{hex}'"))
            })?;
            if sz == 0 {
                loop {
                    let rem = max_header_bytes.saturating_sub(trailer_bytes);
                    if rem == 0 {
                        return Err(HttpParseError::HeadersTooLarge);
                    }
                    match read_bounded_line(reader, rem, || HttpParseError::HeadersTooLarge)? {
                        None => break,
                        Some(t) => {
                            trailer_bytes = trailer_bytes.saturating_add(t.len());
                            if t.trim_end_matches(['\r', '\n']).is_empty() {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            let new_len = body
                .len()
                .checked_add(sz)
                .ok_or(HttpParseError::PayloadTooLarge)?;
            if new_len > max_body_bytes {
                return Err(HttpParseError::PayloadTooLarge);
            }
            let start = body.len();
            body.resize(new_len, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| HttpParseError::Io(format!("read chunk: {e}")))?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| HttpParseError::Io(format!("read chunk crlf: {e}")))?;
            if crlf != *b"\r\n" {
                return Err(HttpParseError::MalformedRequest(
                    "expected CRLF after chunk body".to_string(),
                ));
            }
        }
    } else if let Some(cl) = content_len {
        if cl > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge);
        }
        if cl > 0 {
            body.resize(cl, 0);
            reader
                .read_exact(&mut body)
                .map_err(|e| HttpParseError::Io(format!("read body: {e}")))?;
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        close_conn,
    }))
}

enum ConnState {
    Reading,
    Dispatching(HttpRequest),
    Closing,
}

fn handle_connection(stream: TcpStream, engine: Arc<EngineHandle>) {
    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    let mut state = ConnState::Reading;
    loop {
        state = match state {
            ConnState::Reading => match read_http_request(&mut reader) {
                Ok(Some(req)) => ConnState::Dispatching(req),
                Ok(None) | Err(HttpParseError::Io(_)) => ConnState::Closing,
                Err(err) => {
                    let _ = write_json_error(
                        &mut writer,
                        err.status_line(),
                        &err.to_string(),
                        true,
                    );
                    ConnState::Closing
                }
            },
            ConnState::Dispatching(req) => {
                let keep_open = dispatch_request(&req, &mut writer, &engine);
                if keep_open && !req.close_conn {
                    ConnState::Reading
                } else {
                    ConnState::Closing
                }
            }
            ConnState::Closing => break,
        };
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
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"tiberius-infer\",\"context_length\":{},\"max_model_len\":{}}}]}}",
                json_escape(&engine.cfg.model_id),
                unix_secs(),
                engine.cfg.max_context,
                engine.cfg.max_context,
            );
            write_response(w, "200 OK", "application/json", body.as_bytes(), req.close_conn)
        }
        ("GET", "/metrics") => {
            let text = engine.render_metrics();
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

pub fn parse_effort_openai(root: &JVal) -> ReasoningEffort {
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

pub fn parse_openai_tools(root: &JVal) -> Vec<ToolSpec> {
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

pub fn parse_sampling(root: &JVal, stop_tokens: &[i32]) -> SamplingParams {
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(2048)
        .clamp(1, MAX_COMPLETION_TOKENS as i64) as usize;
    let raw_temp = root
        .get("temperature")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.0) as f32;
    let temperature = if raw_temp.is_finite() {
        raw_temp.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let raw_top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(0.95) as f32;
    let top_p = if raw_top_p.is_finite() {
        raw_top_p.clamp(1e-6, 1.0)
    } else {
        0.95
    };
    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_i64().ok())
        .unwrap_or(0)
        .clamp(0, 1_000_000) as usize;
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

pub fn format_tool_calls_json(calls: &[ToolCall], include_index: bool) -> String {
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
        let content = item
            .get("content")
            .map(extract_text_content)
            .unwrap_or_default();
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

    let (req_id, rx) = match engine.try_submit(priority, prompt_tokens, sampling) {
        Ok(pair) => pair,
        Err(SubmitError::QueueFull) => {
            return write_json_error(
                w,
                "503 Service Unavailable",
                "engine queue saturated: max queued requests reached",
                req.close_conn,
            );
        }
        Err(SubmitError::Shutdown) => {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
    };
    let chat_id = format!("chatcmpl-{req_id}");
    let created = unix_secs();
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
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
                completed = true;
                break;
            }
        }
        if !completed && completion_tokens == 0 && engine.is_shutting_down() {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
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

    let (req_id, rx) = match engine.try_submit(priority, prompt_tokens, sampling) {
        Ok(pair) => pair,
        Err(SubmitError::QueueFull) => {
            return write_json_error(
                w,
                "503 Service Unavailable",
                "engine queue saturated: max queued requests reached",
                req.close_conn,
            );
        }
        Err(SubmitError::Shutdown) => {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
        }
    };
    let msg_id = format!("msg_{req_id}");
    let started_in_think = effort != ReasoningEffort::NoThink;

    if !stream {
        let mut tok_ids = Vec::new();
        let mut cached = 0usize;
        let mut out_tokens = 0usize;
        let mut finish_reason = None;
        let mut completed = false;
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
                completed = true;
                break;
            }
        }
        if !completed && out_tokens == 0 && engine.is_shutting_down() {
            return write_json_error(w, "503 Service Unavailable", "engine shutting down", true);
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
    let mut open_block: Option<AnthropicBlockKind> = None;
    let mut dec = StreamUtf8Decoder::default();
    let mut in_think = started_in_think;
    let mut in_tool = false;
    let mut raw_full = String::new();
    let mut out_tokens = 0usize;
    let mut finish_reason = None;

    let ensure_block = |w: &mut TcpStream,
                        open_block: &mut Option<AnthropicBlockKind>,
                        block_idx: &mut usize,
                        want: AnthropicBlockKind|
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
        let payload = match want {
            AnthropicBlockKind::Thinking => format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}",
                *block_idx
            ),
            AnthropicBlockKind::Text => format!(
                "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}",
                *block_idx
            ),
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
                        let bkind = if in_think {
                            AnthropicBlockKind::Thinking
                        } else {
                            AnthropicBlockKind::Text
                        };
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
            let bkind = if in_think {
                AnthropicBlockKind::Thinking
            } else {
                AnthropicBlockKind::Text
            };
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
