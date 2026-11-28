//! `ti-sched`: Continuous batcher, priority scheduler (`Interactive` > `Batch`),
//! chunked prefill, `ti-kv` radix reuse, and sampling (`greedy` / `top-p` / `top-k` / `temp`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use ti_kv::SeqKvState;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Batch = 0,
    Interactive = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "stop",
        }
    }

    pub fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop => "end_turn",
            Self::Length => "max_tokens",
            Self::Cancelled => "stop_sequence",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub seed: u64,
    pub stop_tokens: Vec<i32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 256,
            seed: 0x9E37_79B9_7F4A_7C15,
            stop_tokens: Vec::new(),
        }
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x517C_C1B7_2722_0A95;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Sample one token from `logits` (`temp <= 0 || top_k == 1` -> deterministic greedy argmax).
pub fn sample_token(logits: &[f32], params: &SamplingParams, rng_state: &mut u64) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        all.truncate(params.top_k);
        all
    } else {
        // Pre-filter extreme tail to avoid sorting full 120K vocab when top_p is active
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 25.0 / inv_t;
        let mut filtered: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .collect();
        if filtered.is_empty() {
            filtered.push((0, logits[0]));
        }
        filtered
    };

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return candidates[0].0 as i32;
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    let sub_sum: f64 = probs[..keep].iter().map(|x| x.1).sum();
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * sub_sum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p;
        if acc >= u {
            return id as i32;
        }
    }
    probs[keep - 1].0 as i32
}

#[derive(Clone, Debug)]
pub struct DraftCandidate {
    pub token_id: i32,
    /// Sparse candidate distribution `(token_id, q_prob)` for lossless stochastic SpecInfer.
    /// Empty in greedy mode (`temperature <= 0.0 || top_k == 1`).
    pub q_dist: Vec<(i32, f32)>,
}

/// Compute target token probability distribution matching `(temperature, top_k, top_p)`
/// over `logits`, returning sorted `(token_id, p_prob)` pairs over the active nucleus.
pub fn compute_target_probs(logits: &[f32], params: &SamplingParams) -> Vec<(usize, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        all.truncate(params.top_k);
        all
    } else {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 25.0 / inv_t;
        let mut filtered: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .collect();
        if filtered.is_empty() {
            filtered.push((0, logits[0]));
        }
        filtered
    };
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return vec![(candidates[0].0, 1.0)];
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / psum;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let sub_sum: f64 = probs.iter().map(|x| x.1).sum();
    if sub_sum > 0.0 {
        for x in &mut probs {
            x.1 /= sub_sum;
        }
    }
    probs
}

/// Lossless speculative verification for stochastic sampling: returns `(accepted, emitted_token)`.
pub fn specinfer_verify_step(
    target_logits: &[f32],
    draft: &DraftCandidate,
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (bool, i32) {
    let p_vec = compute_target_probs(target_logits, params);
    if p_vec.is_empty() {
        return (false, 0);
    }
    let p_draft_tok = p_vec
        .iter()
        .find(|&&(id, _)| id as i32 == draft.token_id)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_draft_tok = draft
        .q_dist
        .iter()
        .find(|&&(id, _)| id == draft.token_id)
        .map(|&(_, q)| q as f64)
        .unwrap_or(0.0);
    let accept_prob = if q_draft_tok > 0.0 {
        (p_draft_tok / q_draft_tok).min(1.0)
    } else if p_draft_tok > 0.0 {
        1.0
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64);
    if u <= accept_prob {
        return (true, draft.token_id);
    }
    // Sample residual norm(max(0, p - q))
    let mut rem: Vec<(usize, f64)> = Vec::with_capacity(p_vec.len());
    let mut rsum = 0.0f64;
    for &(id, p) in &p_vec {
        let q = draft
            .q_dist
            .iter()
            .find(|&&(qid, _)| qid == id as i32)
            .map(|&(_, qv)| qv as f64)
            .unwrap_or(0.0);
        let d = (p - q).max(0.0);
        if d > 0.0 {
            rem.push((id, d));
            rsum += d;
        }
    }
    if rsum <= 0.0 {
        return (false, p_vec[0].0 as i32);
    }
    let u2 = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * rsum;
    let mut acc = 0.0f64;
    for &(id, d) in &rem {
        acc += d;
        if acc >= u2 {
            return (false, id as i32);
        }
    }
    (false, rem.last().unwrap().0 as i32)
}

#[derive(Clone, Debug)]
pub struct StepDelta {
    pub req_id: u64,
    pub token_id: Option<i32>,
    pub finished: bool,
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    pub max_batch_tokens: usize,
    pub prefill_chunk_size: usize,
    pub interactive_batch_prefill_cap: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_slots: 8,
            max_batch_tokens: 256,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 16,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunnerStepMetrics {
    pub vram_hits: u64,
    pub cpu_misses: u64,
    pub engram_us: u64,
    pub attn_router_us: u64,
    pub cpu_moe_us: u64,
    pub gpu_moe_us: u64,
    pub up_post_us: u64,
    pub head_us: u64,
    pub vcache_slots: u64,
    pub vcache_promotes_total: u64,
}

/// Prometheus-friendly atomic engine counters exported on `GET /metrics`.
#[derive(Default)]
pub struct EngineMetrics {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub cached_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub decode_steps_total: AtomicU64,
    pub batch_tokens_total: AtomicU64,
    pub interactive_steps_total: AtomicU64,
    pub vram_bytes_used: AtomicU64,
    pub vram_experts_loaded: AtomicU64,
    pub vram_expert_hits_total: AtomicU64,
    pub cpu_expert_misses_total: AtomicU64,
    pub phase_engram_us_total: AtomicU64,
    pub phase_attn_router_us_total: AtomicU64,
    pub phase_cpu_moe_us_total: AtomicU64,
    pub phase_gpu_moe_us_total: AtomicU64,
    pub phase_up_post_us_total: AtomicU64,
    pub phase_head_us_total: AtomicU64,
    pub vcache_slots: AtomicU64,
    pub vcache_promotes_total: AtomicU64,
    pub spec_draft_tokens_total: AtomicU64,
    pub spec_accepted_tokens_total: AtomicU64,
    pub spec_verify_steps_total: AtomicU64,
}

impl EngineMetrics {
    pub fn record_step_metrics(&self, m: &RunnerStepMetrics) {
        self.vram_expert_hits_total
            .fetch_add(m.vram_hits, Ordering::Relaxed);
        self.cpu_expert_misses_total
            .fetch_add(m.cpu_misses, Ordering::Relaxed);
        self.phase_engram_us_total
            .fetch_add(m.engram_us, Ordering::Relaxed);
        self.phase_attn_router_us_total
            .fetch_add(m.attn_router_us, Ordering::Relaxed);
        self.phase_cpu_moe_us_total
            .fetch_add(m.cpu_moe_us, Ordering::Relaxed);
        self.phase_gpu_moe_us_total
            .fetch_add(m.gpu_moe_us, Ordering::Relaxed);
        self.phase_up_post_us_total
            .fetch_add(m.up_post_us, Ordering::Relaxed);
        self.phase_head_us_total
            .fetch_add(m.head_us, Ordering::Relaxed);
        self.vcache_slots.store(m.vcache_slots, Ordering::Relaxed);
        self.vcache_promotes_total
            .store(m.vcache_promotes_total, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        let hits = self.vram_expert_hits_total.load(Ordering::Relaxed);
        let misses = self.cpu_expert_misses_total.load(Ordering::Relaxed);
        let hit_ratio = if hits + misses > 0 {
            hits as f64 / (hits + misses) as f64
        } else {
            0.0
        };
        let spec_draft = self.spec_draft_tokens_total.load(Ordering::Relaxed);
        let spec_acc = self.spec_accepted_tokens_total.load(Ordering::Relaxed);
        let spec_steps = self.spec_verify_steps_total.load(Ordering::Relaxed);
        let spec_rate = if spec_draft > 0 {
            spec_acc as f64 / spec_draft as f64
        } else {
            0.0
        };
        format!(
            concat!(
                "# TYPE ti_requests_total counter\nti_requests_total {}\n",
                "# TYPE ti_requests_active gauge\nti_requests_active {}\n",
                "# TYPE ti_prompt_tokens_total counter\nti_prompt_tokens_total {}\n",
                "# TYPE ti_cached_tokens_total counter\nti_cached_tokens_total {}\n",
                "# TYPE ti_generation_tokens_total counter\nti_generation_tokens_total {}\n",
                "# TYPE ti_decode_steps_total counter\nti_decode_steps_total {}\n",
                "# TYPE ti_batch_tokens_total counter\nti_batch_tokens_total {}\n",
                "# TYPE ti_interactive_steps_total counter\nti_interactive_steps_total {}\n",
                "# TYPE ti_vram_bytes_used gauge\nti_vram_bytes_used {}\n",
                "# TYPE ti_vram_experts_loaded gauge\nti_vram_experts_loaded {}\n",
                "# TYPE ti_vram_expert_hits_total counter\nti_vram_expert_hits_total {}\n",
                "# TYPE ti_cpu_expert_misses_total counter\nti_cpu_expert_misses_total {}\n",
                "# TYPE ti_vram_expert_hit_ratio gauge\nti_vram_expert_hit_ratio {:.6}\n",
                "# TYPE ti_phase_engram_us_total counter\nti_phase_engram_us_total {}\n",
                "# TYPE ti_phase_attn_router_us_total counter\nti_phase_attn_router_us_total {}\n",
                "# TYPE ti_phase_cpu_moe_us_total counter\nti_phase_cpu_moe_us_total {}\n",
                "# TYPE ti_phase_gpu_moe_us_total counter\nti_phase_gpu_moe_us_total {}\n",
                "# TYPE ti_phase_up_post_us_total counter\nti_phase_up_post_us_total {}\n",
                "# TYPE ti_phase_head_us_total counter\nti_phase_head_us_total {}\n",
                "# TYPE ti_vcache_slots gauge\nti_vcache_slots {}\n",
                "# TYPE ti_vcache_promotes_total counter\nti_vcache_promotes_total {}\n",
                "# TYPE ti_spec_draft_tokens_total counter\nti_spec_draft_tokens_total {}\n",
                "# TYPE ti_spec_accepted_tokens_total counter\nti_spec_accepted_tokens_total {}\n",
                "# TYPE ti_spec_verify_steps_total counter\nti_spec_verify_steps_total {}\n",
                "# TYPE ti_spec_accept_rate gauge\nti_spec_accept_rate {:.6}\n",
            ),
            self.requests_total.load(Ordering::Relaxed),
            self.requests_active.load(Ordering::Relaxed),
            self.prompt_tokens_total.load(Ordering::Relaxed),
            self.cached_tokens_total.load(Ordering::Relaxed),
            self.generation_tokens_total.load(Ordering::Relaxed),
            self.decode_steps_total.load(Ordering::Relaxed),
            self.batch_tokens_total.load(Ordering::Relaxed),
            self.interactive_steps_total.load(Ordering::Relaxed),
            self.vram_bytes_used.load(Ordering::Relaxed),
            self.vram_experts_loaded.load(Ordering::Relaxed),
            hits,
            misses,
            hit_ratio,
            self.phase_engram_us_total.load(Ordering::Relaxed),
            self.phase_attn_router_us_total.load(Ordering::Relaxed),
            self.phase_cpu_moe_us_total.load(Ordering::Relaxed),
            self.phase_gpu_moe_us_total.load(Ordering::Relaxed),
            self.phase_up_post_us_total.load(Ordering::Relaxed),
            self.phase_head_us_total.load(Ordering::Relaxed),
            self.vcache_slots.load(Ordering::Relaxed),
            self.vcache_promotes_total.load(Ordering::Relaxed),
            spec_draft,
            spec_acc,
            spec_steps,
            spec_rate,
        )
    }
}

/// Abstract backend trait implemented by `Hy4GpuRuntime` and unit-test `MockModelRunner`.
pub trait ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn kv_window(&self) -> usize {
        512
    }
    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        RunnerStepMetrics::default()
    }
    fn flush_profile(&self) {}
    fn vocab_size(&self) -> usize;
    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String>;
    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String>;
    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]);
    fn free_seq(&mut self, seq: SeqKvState);
    fn draft_tokens(
        &mut self,
        _anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        _max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        Ok(Vec::new())
    }
    fn snapshot_swa_for_spec(&mut self, _swa_slots: &[usize]) -> Result<(), String> {
        Ok(())
    }
    fn finish_spec_verify(
        &mut self,
        _seq: &mut SeqKvState,
        _new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        Ok(())
    }
    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String>;
}

pub struct RequestSubmission {
    pub req_id: u64,
    pub priority: Priority,
    pub prompt_tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub tx: Sender<StepDelta>,
}

struct ActiveRequest {
    req_id: u64,
    priority: Priority,
    prompt_tokens: Vec<i32>,
    all_tokens: Vec<i32>,
    prefill_cursor: usize,
    committed_blocks: usize,
    completion_tokens: usize,
    next_decode_tok: Option<i32>,
    kv_state: SeqKvState,
    sampling: SamplingParams,
    rng_state: u64,
    tx: Sender<StepDelta>,
}

/// Continuous batching scheduler with `Interactive > Batch` priority, chunked prefill, and radix KV reuse.
pub struct Scheduler<R: ModelRunner> {
    pub runner: R,
    pub cfg: SchedulerConfig,
    pub metrics: Arc<EngineMetrics>,
    pending: VecDeque<RequestSubmission>,
    running: Vec<ActiveRequest>,
}

impl<R: ModelRunner> Scheduler<R> {
    pub fn new(runner: R, cfg: SchedulerConfig, metrics: Arc<EngineMetrics>) -> Self {
        Self {
            runner,
            cfg,
            metrics,
            pending: VecDeque::new(),
            running: Vec::new(),
        }
    }

    pub fn submit(&mut self, req: RequestSubmission) {
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if req.priority == Priority::Interactive {
            // Place interactive requests ahead of queued batch requests
            let pos = self
                .pending
                .iter()
                .position(|r| r.priority < Priority::Interactive)
                .unwrap_or(self.pending.len());
            self.pending.insert(pos, req);
        } else {
            self.pending.push_back(req);
        }
    }

    pub fn has_work(&self) -> bool {
        !self.pending.is_empty() || !self.running.is_empty()
    }

    fn admit_pending(&mut self) -> Result<(), String> {
        while self.running.len() < self.cfg.max_slots && !self.pending.is_empty() {
            let sub = self.pending.pop_front().unwrap();
            if sub.prompt_tokens.is_empty() {
                let _ = sub.tx.send(StepDelta {
                    req_id: sub.req_id,
                    token_id: None,
                    finished: true,
                    finish_reason: Some(FinishReason::Stop),
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    completion_tokens: 0,
                });
                continue;
            }
            let kv_state = match self.runner.allocate_seq(&sub.prompt_tokens) {
                Ok(s) => s,
                Err(_) => {
                    // Put back at front if KV pool is temporarily full
                    self.pending.push_front(sub);
                    break;
                }
            };
            let cached = kv_state.cached_tokens;
            self.metrics
                .prompt_tokens_total
                .fetch_add(sub.prompt_tokens.len() as u64, Ordering::Relaxed);
            self.metrics
                .cached_tokens_total
                .fetch_add(cached as u64, Ordering::Relaxed);
            let rng_state = sub.sampling.seed ^ sub.req_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let all_tokens = sub.prompt_tokens[..cached].to_vec();
            self.running.push(ActiveRequest {
                req_id: sub.req_id,
                priority: sub.priority,
                prompt_tokens: sub.prompt_tokens,
                all_tokens,
                prefill_cursor: cached,
                committed_blocks: cached / ti_kv::KV_BLOCK_SIZE,
                completion_tokens: 0,
                next_decode_tok: None,
                kv_state,
                sampling: sub.sampling,
                rng_state,
                tx: sub.tx,
            });
        }
        // Keep Interactive slots ordered first inside `running`
        self.running.sort_by(|a, b| b.priority.cmp(&a.priority));
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn abort_request_kv_oom(&mut self, idx: usize) {
        let req = self.running.remove(idx);
        let _ = req.tx.send(StepDelta {
            req_id: req.req_id,
            token_id: None,
            finished: true,
            finish_reason: Some(FinishReason::Length),
            prompt_tokens: req.prompt_tokens.len(),
            cached_tokens: req.kv_state.cached_tokens,
            completion_tokens: req.completion_tokens,
        });
        self.runner.free_seq(req.kv_state);
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
    }

    /// Execute one scheduler iteration across admitted slots. Returns number of tokens processed.
    pub fn step(&mut self) -> Result<usize, String> {
        self.admit_pending()?;
        if self.running.is_empty() {
            return Ok(0);
        }

        let has_interactive = self
            .running
            .iter()
            .any(|r| r.priority == Priority::Interactive);
        if has_interactive {
            self.metrics
                .interactive_steps_total
                .fetch_add(1, Ordering::Relaxed);
        }

        // Lossless speculative decoding fast-path when exactly 1 slot is active in decode
        // (supports both greedy & stochastic SpecInfer). Auto-bypassed when `running.len() > 1`.
        if self.running.len() == 1 {
            let can_spec = {
                let r = &self.running[0];
                r.prefill_cursor == r.prompt_tokens.len() && r.next_decode_tok.is_some()
            };
            if can_spec {
                let a = self.running[0].all_tokens.len();
                let anchor_tok = self.running[0].next_decode_tok.unwrap();
                let rem_emit = self.running[0]
                    .sampling
                    .max_tokens
                    .saturating_sub(self.running[0].completion_tokens);
                let win = self.runner.kv_window().max(1);
                let room_in_win = win - (a % win);
                let max_draft = 7
                    .min(rem_emit.saturating_sub(1))
                    .min(room_in_win.saturating_sub(1))
                    .min(self.cfg.max_batch_tokens.saturating_sub(1));
                if max_draft > 0 {
                    let sampling_clone = self.running[0].sampling.clone();
                    let kv_clone = self.running[0].kv_state.clone();
                    let mut rng = self.running[0].rng_state;
                    let drafted = self.runner.draft_tokens(
                        anchor_tok,
                        a,
                        &kv_clone,
                        max_draft,
                        &sampling_clone,
                        &mut rng,
                    )?;
                    self.running[0].rng_state = rng;
                    if !drafted.is_empty() {
                        if let Ok(slots) = self
                            .runner
                            .reserve_positions(&mut self.running[0].kv_state, 1 + drafted.len())
                        {
                        let m = drafted.len();
                        let swa_slots: Vec<usize> = slots[1..].iter().map(|s| s.1).collect();
                        self.runner.snapshot_swa_for_spec(&swa_slots)?;

                        let mut tokens = Vec::with_capacity(1 + m);
                        let mut positions = Vec::with_capacity(1 + m);
                        let mut histories: Vec<Vec<i32>> = Vec::with_capacity(1 + m);
                        let base_hist = &self.running[0].all_tokens;
                        let mut cur_hist = base_hist.clone();
                        cur_hist.push(anchor_tok);
                        tokens.push(anchor_tok);
                        positions.push(a as i32);
                        histories.push(cur_hist.clone());
                        for (i, dc) in drafted.iter().enumerate() {
                            cur_hist.push(dc.token_id);
                            tokens.push(dc.token_id);
                            positions.push((a + 1 + i) as i32);
                            histories.push(cur_hist.clone());
                        }
                        let hist_refs: Vec<&[i32]> = histories.iter().map(|v| v.as_slice()).collect();
                        let seq_refs = vec![&self.running[0].kv_state; 1 + m];
                        let logit_rows: Vec<usize> = (0..=m).collect();
                        let logits = self.runner.step_batch(
                            &tokens,
                            &positions,
                            &hist_refs,
                            &seq_refs,
                            &slots,
                            &logit_rows,
                        )?;
                        let step_met = self.runner.take_step_metrics();
                        self.metrics.record_step_metrics(&step_met);
                        let vocab = self.runner.vocab_size();

                        let is_greedy = sampling_clone.temperature <= 0.0 || sampling_clone.top_k == 1;
                        let mut accepted_draft = 0usize;
                        let mut emitted = Vec::with_capacity(1 + m);
                        let mut bonus = 0i32;
                        for i in 0..=m {
                            let row = &logits[i * vocab..(i + 1) * vocab];
                            let mut rng = self.running[0].rng_state;
                            if i < m {
                                if is_greedy {
                                    let t_i = sample_token(row, &sampling_clone, &mut rng);
                                    self.running[0].rng_state = rng;
                                    if t_i == drafted[i].token_id {
                                        emitted.push(drafted[i].token_id);
                                        accepted_draft += 1;
                                    } else {
                                        bonus = t_i;
                                        emitted.push(t_i);
                                        break;
                                    }
                                } else {
                                    let (ok, tok) = specinfer_verify_step(
                                        row,
                                        &drafted[i],
                                        &sampling_clone,
                                        &mut rng,
                                    );
                                    self.running[0].rng_state = rng;
                                    if ok {
                                        emitted.push(tok);
                                        accepted_draft += 1;
                                    } else {
                                        bonus = tok;
                                        emitted.push(tok);
                                        break;
                                    }
                                }
                            } else {
                                let t_i = sample_token(row, &sampling_clone, &mut rng);
                                self.running[0].rng_state = rng;
                                bonus = t_i;
                                emitted.push(t_i);
                            }
                        }

                        let new_kv_len = a + 1 + accepted_draft;
                        self.runner.finish_spec_verify(
                            &mut self.running[0].kv_state,
                            new_kv_len,
                            accepted_draft,
                            &swa_slots,
                            accepted_draft,
                        )?;
                        let req = &mut self.running[0];
                        req.all_tokens.push(anchor_tok);
                        for dc in &drafted[..accepted_draft] {
                            req.all_tokens.push(dc.token_id);
                        }
                        let n_full = req.all_tokens.len() / ti_kv::KV_BLOCK_SIZE;
                        if n_full > req.committed_blocks {
                            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
                            req.committed_blocks = n_full;
                        }

                        self.metrics
                            .decode_steps_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .batch_tokens_total
                            .fetch_add((1 + m) as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_draft_tokens_total
                            .fetch_add(m as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_accepted_tokens_total
                            .fetch_add(accepted_draft as u64, Ordering::Relaxed);
                        self.metrics
                            .spec_verify_steps_total
                            .fetch_add(1, Ordering::Relaxed);

                        req.next_decode_tok = None;
                        let mut is_done = false;
                        for tok in emitted {
                            req.completion_tokens += 1;
                            self.metrics
                                .generation_tokens_total
                                .fetch_add(1, Ordering::Relaxed);
                            let is_stop = req.sampling.stop_tokens.contains(&tok);
                            let is_len = req.completion_tokens >= req.sampling.max_tokens;
                            let finish_reason = if is_stop {
                                Some(FinishReason::Stop)
                            } else if is_len {
                                Some(FinishReason::Length)
                            } else {
                                None
                            };
                            let finished = finish_reason.is_some();
                            let send_res = req.tx.send(StepDelta {
                                req_id: req.req_id,
                                token_id: Some(tok),
                                finished,
                                finish_reason,
                                prompt_tokens: req.prompt_tokens.len(),
                                cached_tokens: req.kv_state.cached_tokens,
                                completion_tokens: req.completion_tokens,
                            });
                            if finished || send_res.is_err() {
                                is_done = true;
                                break;
                            }
                        }
                        if is_done {
                            let req = self.running.remove(0);
                            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
                            self.runner.free_seq(req.kv_state);
                            self.metrics.requests_active.store(0, Ordering::Relaxed);
                        } else {
                            self.running[0].next_decode_tok = Some(bonus);
                        }
                        return Ok(1 + m);
                        }
                    }
                }
            }
        }

        let mut budget = self.cfg.max_batch_tokens.max(1);
        let mut batch_tokens: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_pos: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_slots: Vec<(usize, usize)> = Vec::with_capacity(budget);
        let mut batch_histories: Vec<Vec<i32>> = Vec::with_capacity(budget);
        let mut batch_req_idx: Vec<usize> = Vec::with_capacity(budget);
        let mut emit_for_req: Vec<(usize, usize)> = Vec::new(); // (req_idx, token_pos_in_batch)

        // Phase A: schedule all active decode tokens first (1 token per decoding slot, Interactive first)
        for idx in 0..self.running.len() {
            if budget == 0 {
                break;
            }
            if let Some(tok) = self.running[idx].next_decode_tok {
                let p = self.running[idx].all_tokens.len();
                let slots = match self.runner.reserve_positions(&mut self.running[idx].kv_state, 1) {
                    Ok(s) => s,
                    Err(e) => {
                        if !batch_tokens.is_empty() {
                            break;
                        }
                        self.abort_request_kv_oom(idx);
                        return Err(e);
                    }
                };
                let req = &mut self.running[idx];
                req.all_tokens.push(tok);
                let batch_i = batch_tokens.len();
                batch_tokens.push(tok);
                batch_pos.push(p as i32);
                batch_slots.push(slots[0]);
                batch_histories.push(req.all_tokens.clone());
                batch_req_idx.push(idx);
                emit_for_req.push((idx, batch_i));
                req.next_decode_tok = None;
                budget -= 1;
            }
        }

        // Phase B: fill remaining batch budget with prefill chunks (capped for Batch if Interactive present).
        // When `batch_tokens` is empty and a single request needs > 256 tokens (or would cross an SWA boundary),
        // schedule it alone up to `prefill_chunk_size` (2048); `ti-hy4` sub-chunks attention at 256 with `d_swa_stage`.
        // Otherwise pack short/mixed prefills into <= 256 tokens without wrapping SWA so concurrent bursts stay batched.
        for idx in 0..self.running.len() {
            if budget == 0 {
                break;
            }
            if self.running[idx].prefill_cursor < self.running[idx].prompt_tokens.len() {
                let is_pure_prefill = batch_tokens.is_empty();
                let mixed_rem_cap = 256usize.saturating_sub(batch_tokens.len());
                if !is_pure_prefill && mixed_rem_cap == 0 {
                    break;
                }
                let rem = self.running[idx].prompt_tokens.len() - self.running[idx].prefill_cursor;
                let cap = if has_interactive && self.running[idx].priority == Priority::Batch {
                    self.cfg.interactive_batch_prefill_cap.min(budget)
                } else {
                    self.cfg.prefill_chunk_size.min(budget)
                };
                let p0 = self.running[idx].prefill_cursor;
                let win = self.runner.kv_window().max(1);
                let room_in_win = win - (p0 % win);
                let large_single_prefill = is_pure_prefill && (rem > 256 || rem > room_in_win);
                let take = if large_single_prefill {
                    rem.min(cap).max(1)
                } else {
                    rem.min(cap).min(mixed_rem_cap).min(room_in_win).max(1)
                };
                let slots = match self.runner.reserve_positions(&mut self.running[idx].kv_state, take) {
                    Ok(s) => s,
                    Err(e) => {
                        if !batch_tokens.is_empty() {
                            break;
                        }
                        self.abort_request_kv_oom(idx);
                        return Err(e);
                    }
                };
                let req = &mut self.running[idx];
                for j in 0..take {
                    let tok = req.prompt_tokens[p0 + j];
                    req.all_tokens.push(tok);
                    batch_tokens.push(tok);
                    batch_pos.push((p0 + j) as i32);
                    batch_slots.push(slots[j]);
                    batch_histories.push(req.all_tokens.clone());
                    batch_req_idx.push(idx);
                }
                req.prefill_cursor += take;
                if req.prefill_cursor == req.prompt_tokens.len() {
                    emit_for_req.push((idx, batch_tokens.len() - 1));
                }
                budget -= take;
                if large_single_prefill {
                    break;
                }
            }
        }

        if batch_tokens.is_empty() {
            return Ok(0);
        }

        let hist_refs: Vec<&[i32]> = batch_histories.iter().map(|v| v.as_slice()).collect();
        let seq_refs: Vec<&SeqKvState> = batch_req_idx
            .iter()
            .map(|&idx| &self.running[idx].kv_state)
            .collect();
        let logit_rows: Vec<usize> = emit_for_req.iter().map(|&(_, bi)| bi).collect();
        let logits = self.runner.step_batch(
            &batch_tokens,
            &batch_pos,
            &hist_refs,
            &seq_refs,
            &batch_slots,
            &logit_rows,
        )?;
        let step_met = self.runner.take_step_metrics();
        self.metrics.record_step_metrics(&step_met);
        let vocab = self.runner.vocab_size();

        self.metrics
            .decode_steps_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .batch_tokens_total
            .fetch_add(batch_tokens.len() as u64, Ordering::Relaxed);

        // Snapshot any newly completed 16-token blocks right after step_batch
        // while their SWA ring slots are guaranteed unwrapped.
        for req in &mut self.running {
            let n_full = req.all_tokens.len() / ti_kv::KV_BLOCK_SIZE;
            if n_full > req.committed_blocks {
                self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
                req.committed_blocks = n_full;
            }
        }

        let mut finished_indices = Vec::new();
        for (emit_k, (req_idx, _batch_i)) in emit_for_req.into_iter().enumerate() {
            let row = &logits[emit_k * vocab..(emit_k + 1) * vocab];
            let req = &mut self.running[req_idx];
            let tok = sample_token(row, &req.sampling, &mut req.rng_state);
            req.completion_tokens += 1;
            self.metrics
                .generation_tokens_total
                .fetch_add(1, Ordering::Relaxed);

            let is_stop = req.sampling.stop_tokens.contains(&tok);
            let is_len = req.completion_tokens >= req.sampling.max_tokens;
            let finish_reason = if is_stop {
                Some(FinishReason::Stop)
            } else if is_len {
                Some(FinishReason::Length)
            } else {
                None
            };
            let finished = finish_reason.is_some();
            if !finished {
                req.next_decode_tok = Some(tok);
            }
            let send_res = req.tx.send(StepDelta {
                req_id: req.req_id,
                token_id: Some(tok),
                finished,
                finish_reason,
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: req.kv_state.cached_tokens,
                completion_tokens: req.completion_tokens,
            });
            if finished || send_res.is_err() {
                finished_indices.push(req_idx);
            }
        }

        // Remove finished requests in reverse index order and commit radix prefix blocks
        finished_indices.sort_unstable();
        finished_indices.dedup();
        for &idx in finished_indices.iter().rev() {
            let req = self.running.remove(idx);
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            self.runner.free_seq(req.kv_state);
        }
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);

        Ok(batch_tokens.len())
    }
}

/// Deterministic mock `ModelRunner` for unit testing and `ti-server --mock` without a GPU.
pub struct MockModelRunner {
    pub kv_pool: ti_kv::PagedKvPool,
    pub vocab: usize,
    pub reply_tokens: Vec<i32>,
    pub eos_token: i32,
}

impl MockModelRunner {
    pub fn new(vocab: usize, reply_tokens: Vec<i32>, eos_token: i32) -> Self {
        let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let is_swa: Vec<bool> = (0..42).map(|l| !sparse.contains(&l)).collect();
        let kv_pool = ti_kv::PagedKvPool::new(is_swa, 512, ti_kv::KvDtype::Q8, 256, 16);
        Self {
            kv_pool,
            vocab,
            reply_tokens,
            eos_token,
        }
    }
}

impl ModelRunner for MockModelRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let mut matched = 0usize;
            for k in (1..=self.reply_tokens.len()).rev() {
                if hist.ends_with(&self.reply_tokens[..k]) {
                    matched = k;
                    break;
                }
            }
            let chosen = if matched < self.reply_tokens.len() {
                self.reply_tokens[matched]
            } else {
                self.eos_token
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn continuous_batching_priority_and_radix_reuse() {
        let runner = MockModelRunner::new(1024, vec![10, 11, 12], 99);
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 8,
                prefill_chunk_size: 8,
                interactive_batch_prefill_cap: 2,
            },
            Arc::clone(&metrics),
        );

        let (tx_b, rx_b) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Batch,
            prompt_tokens: (1..41).collect(), // 40 tokens (first 32 will cache in radix)
            sampling: SamplingParams {
                max_tokens: 4,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_b,
        });

        // Submit Interactive request right after -> must overtake queued Batch prefill
        let (tx_i, rx_i) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Interactive,
            prompt_tokens: vec![5, 6, 7],
            sampling: SamplingParams {
                max_tokens: 3,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_i,
        });

        while sched.has_work() {
            sched.step().unwrap();
        }
        let i_events: Vec<StepDelta> = rx_i.try_iter().collect();
        let b_events: Vec<StepDelta> = rx_b.try_iter().collect();
        assert_eq!(i_events.len(), 3);
        assert_eq!(b_events.len(), 4);
        assert!(metrics.interactive_steps_total.load(Ordering::Relaxed) > 0);

        // Now submit a follow-up request sharing the 32-token prefix of req 1 -> cached_tokens == 32!
        let (tx_c, rx_c) = mpsc::channel();
        let mut prompt_c: Vec<i32> = (1..33).collect();
        prompt_c.extend([500, 501, 502]);
        sched.submit(RequestSubmission {
            req_id: 3,
            priority: Priority::Interactive,
            prompt_tokens: prompt_c,
            sampling: SamplingParams {
                max_tokens: 2,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_c,
        });
        while sched.has_work() {
            sched.step().unwrap();
        }
        let c_events: Vec<StepDelta> = rx_c.try_iter().collect();
        assert_eq!(c_events[0].cached_tokens, 32);
        assert!(metrics.cached_tokens_total.load(Ordering::Relaxed) >= 32);
    }

    #[test]
    fn sampler_respects_greedy_and_topk_bounds() {
        let mut logits = vec![0.0f32; 64];
        logits[42] = 10.0;
        logits[7] = 9.5;
        let mut rng = 12345u64;
        assert_eq!(
            sample_token(&logits, &SamplingParams::default(), &mut rng),
            42
        );
        for _ in 0..20 {
            let tok = sample_token(
                &logits,
                &SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 2,
                    ..Default::default()
                },
                &mut rng,
            );
            assert!(tok == 42 || tok == 7, "unexpected top_k=2 token {tok}");
        }
    }

    #[test]
    fn chunked_prefill_never_wraps_swa_window_in_one_batch() {
        struct SpyRunner {
            inner: MockModelRunner,
            seen_batches: Vec<Vec<i32>>,
            commits: Vec<usize>,
        }
        impl ModelRunner for SpyRunner {
            fn kv_window(&self) -> usize {
                self.inner.kv_window()
            }
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn allocate_seq(&mut self, p: &[i32]) -> Result<SeqKvState, String> {
                self.inner.allocate_seq(p)
            }
            fn reserve_positions(&mut self, s: &mut SeqKvState, n: usize) -> Result<Vec<(usize, usize)>, String> {
                self.inner.reserve_positions(s, n)
            }
            fn commit_prefix(&mut self, s: &SeqKvState, full: &[i32]) {
                self.commits.push(full.len());
                self.inner.commit_prefix(s, full);
            }
            fn free_seq(&mut self, s: SeqKvState) {
                self.inner.free_seq(s);
            }
            fn step_batch(
                &mut self,
                tokens: &[i32],
                positions: &[i32],
                tok_histories: &[&[i32]],
                seq_states: &[&SeqKvState],
                phys_slots: &[(usize, usize)],
                logit_rows: &[usize],
            ) -> Result<Vec<f32>, String> {
                self.seen_batches.push(positions.to_vec());
                self.inner
                    .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
            }
        }

        let spy = SpyRunner {
            inner: MockModelRunner::new(256, vec![10, 11, 12, 13, 14, 15], 99),
            seen_batches: Vec::new(),
            commits: Vec::new(),
        };
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            spy,
            SchedulerConfig {
                max_slots: 2,
                max_batch_tokens: 1024,
                prefill_chunk_size: 1024,
                interactive_batch_prefill_cap: 16,
            },
            metrics,
        );
        // Pure prefill >512 crossing pos=512 is allowed as one contiguous single-seq batch (d_swa_stage handles it).
        let prompt_a: Vec<i32> = (0..600).collect();
        let (tx_a, rx_a) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 1,
            priority: Priority::Interactive,
            prompt_tokens: prompt_a,
            sampling: SamplingParams {
                max_tokens: 4,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_a,
        });
        sched.step().unwrap();
        assert_eq!(sched.runner.seen_batches[0].len(), 600);

        // Mixed decode + prefill (req 1 decoding alongside req 2 prefill) MUST stay <= 256 and never wrap pos=512!
        let prompt_b: Vec<i32> = (1000..1530).collect(); // 530 tokens, crosses pos=512
        let (tx_b, rx_b) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 2,
            priority: Priority::Batch,
            prompt_tokens: prompt_b,
            sampling: SamplingParams {
                max_tokens: 1,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx: tx_b,
        });
        while sched.has_work() {
            sched.step().unwrap();
        }
        assert_eq!(rx_a.try_iter().count(), 4);
        assert_eq!(rx_b.try_iter().count(), 1);
        for batch in &sched.runner.seen_batches[1..] {
            let has_req1_decode = batch.iter().any(|&p| p >= 600);
            let prefill_pos: Vec<i32> = batch.iter().copied().filter(|&p| p < 600).collect();
            if has_req1_decode && !prefill_pos.is_empty() {
                assert!(batch.len() <= 256, "mixed batch exceeded 256: {}", batch.len());
                let has_below = prefill_pos.iter().any(|&p| p < 512);
                let has_above = prefill_pos.iter().any(|&p| p >= 512);
                assert!(
                    !(has_below && has_above),
                    "mixed batch spanned SWA window=512 wrap boundary: {prefill_pos:?}"
                );
            }
        }
        assert!(!sched.runner.commits.is_empty());

        // 4 concurrent short 40-token prompts must pack into a single 160-token batch.
        let mut s2 = Scheduler::new(
            SpyRunner {
                inner: MockModelRunner::new(256, vec![10], 99),
                seen_batches: Vec::new(),
                commits: Vec::new(),
            },
            SchedulerConfig {
                max_slots: 8,
                max_batch_tokens: 1024,
                prefill_chunk_size: 1024,
                interactive_batch_prefill_cap: 16,
            },
            Arc::new(EngineMetrics::default()),
        );
        let mut rxs = Vec::new();
        for rid in 1..=4u64 {
            let (tx, rx) = mpsc::channel();
            rxs.push(rx);
            s2.submit(RequestSubmission {
                req_id: rid,
                priority: Priority::Interactive,
                prompt_tokens: vec![rid as i32; 40],
                sampling: SamplingParams {
                    max_tokens: 1,
                    stop_tokens: vec![99],
                    ..Default::default()
                },
                tx,
            });
        }
        s2.step().unwrap();
        assert_eq!(s2.runner.seen_batches[0].len(), 160);
    }

    #[test]
    fn speculative_verify_and_rollback_matches_oracle() {
        struct MockSpecRunner {
            inner: MockModelRunner,
            rollbacks: Vec<(usize, usize)>,
        }
        impl ModelRunner for MockSpecRunner {
            fn kv_window(&self) -> usize {
                self.inner.kv_window()
            }
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
                self.inner.allocate_seq(prompt_tokens)
            }
            fn reserve_positions(
                &mut self,
                seq: &mut SeqKvState,
                add_tokens: usize,
            ) -> Result<Vec<(usize, usize)>, String> {
                self.inner.reserve_positions(seq, add_tokens)
            }
            fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
                self.inner.commit_prefix(seq, full_tokens);
            }
            fn free_seq(&mut self, seq: SeqKvState) {
                self.inner.free_seq(seq);
            }
            fn draft_tokens(
                &mut self,
                _anchor_tok: i32,
                _anchor_pos: usize,
                _seq: &SeqKvState,
                max_draft: usize,
                _sampling: &SamplingParams,
                _rng_state: &mut u64,
            ) -> Result<Vec<DraftCandidate>, String> {
                // Draft [12, 13, 77, 88] where 12,13 match reply [11, 12, 13, 14, 15, 16] and 77 rejects
                let cand = [12, 13, 77, 88];
                Ok(cand[..cand.len().min(max_draft)]
                    .iter()
                    .map(|&token_id| DraftCandidate {
                        token_id,
                        q_dist: Vec::new(),
                    })
                    .collect())
            }
            fn finish_spec_verify(
                &mut self,
                seq: &mut SeqKvState,
                new_len: usize,
                _accepted_row: usize,
                all_swa_slots: &[usize],
                rollback_from: usize,
            ) -> Result<(), String> {
                self.rollbacks.push((new_len, all_swa_slots.len() - rollback_from));
                self.inner.kv_pool.rollback_seq(seq, new_len);
                Ok(())
            }
            fn step_batch(
                &mut self,
                tokens: &[i32],
                positions: &[i32],
                tok_histories: &[&[i32]],
                seq_states: &[&SeqKvState],
                phys_slots: &[(usize, usize)],
                logit_rows: &[usize],
            ) -> Result<Vec<f32>, String> {
                self.inner
                    .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
            }
        }

        let runner = MockSpecRunner {
            inner: MockModelRunner::new(256, vec![11, 12, 13, 14, 15, 16], 99),
            rollbacks: Vec::new(),
        };
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(runner, SchedulerConfig::default(), metrics.clone());
        let (tx, rx) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 7,
            priority: Priority::Interactive,
            prompt_tokens: vec![1, 2, 3],
            sampling: SamplingParams {
                max_tokens: 6,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx,
        });
        while sched.has_work() {
            sched.step().unwrap();
        }
        let toks: Vec<i32> = rx.try_iter().filter_map(|d| d.token_id).collect();
        assert_eq!(toks, vec![11, 12, 13, 14, 15, 16]);
        assert!(metrics.spec_accepted_tokens_total.load(Ordering::Relaxed) >= 2);
        assert!(!sched.runner.rollbacks.is_empty());
        assert_eq!(sched.runner.inner.kv_pool.free_dsa_blocks(), 256);
    }

    #[test]
    fn specinfer_stochastic_preserves_target_distribution() {
        // Biased draft distribution vs skewed 4-token target logits; empirical counts must match target p(v).
        let target_logits = [2.0f32, 1.0, 0.2, -0.5];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 1,
            seed: 42,
            stop_tokens: Vec::new(),
        };
        let p_ref = compute_target_probs(&target_logits, &params);
        let q_dist = vec![(0, 0.20f32), (1, 0.50f32), (2, 0.30f32)]; // token 3 intentionally omitted (q=0)!

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut counts = [0usize; 4];
        let trials = 40_000usize;
        for _ in 0..trials {
            let u = ((next_u64(&mut rng) >> 11) as f64) / ((1u64 << 53) as f64);
            let mut acc = 0.0f64;
            let mut ytok = 2;
            for &(id, q) in &q_dist {
                acc += q as f64;
                if acc >= u {
                    ytok = id;
                    break;
                }
            }
            let cand = DraftCandidate {
                token_id: ytok,
                q_dist: q_dist.clone(),
            };
            let (_, out_tok) = specinfer_verify_step(&target_logits, &cand, &params, &mut rng);
            counts[out_tok as usize] += 1;
        }
        for &(id, p_exp) in &p_ref {
            let p_emp = counts[id] as f64 / trials as f64;
            assert!(
                (p_emp - p_exp).abs() < 0.015,
                "token {id}: emp={p_emp:.4} vs target={p_exp:.4}"
            );
        }
    }

    #[test]
    fn kv_oom_aborts_cleanly_without_spinning_or_leaking() {
        let mut runner = MockModelRunner::new(256, vec![11], 99);
        // Shrink pool to 4 DSA blocks (64 tokens)
        runner.kv_pool = ti_kv::PagedKvPool::new(
            runner.kv_pool.is_swa.clone(),
            512,
            ti_kv::KvDtype::Q8,
            4,
            4,
        );
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(runner, SchedulerConfig::default(), metrics.clone());
        let (tx, rx) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 42,
            priority: Priority::Interactive,
            prompt_tokens: (1..=128).collect(),
            sampling: SamplingParams {
                max_tokens: 4,
                ..Default::default()
            },
            tx,
        });
        let err = sched.step().expect_err("oversized prompt should fail KV reservation");
        assert!(err.contains("PagedKvPool"), "unexpected err: {err}");
        assert!(!sched.has_work(), "aborted request must not spin in scheduler");
        let deltas: Vec<StepDelta> = rx.try_iter().collect();
        assert_eq!(deltas.len(), 1);
        assert!(deltas[0].finished);
        assert_eq!(deltas[0].finish_reason, Some(FinishReason::Length));
        assert_eq!(sched.runner.kv_pool.free_dsa_blocks(), 4);
        assert_eq!(sched.runner.kv_pool.free_swa_rings(), 4);
    }
}
