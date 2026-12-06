use std::sync::Arc;
use std::time::Instant;

use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use ti_kv::SeqKvState;
use ti_qwen4::config::VRAM_HARD_CAP_MIB;
use ti_qwen4::runtime::{CompactLogitsRow, Qwen4Engine, DECODE_BATCH_MAX, PREFILL_GPU_STATIC_MAX};
use ti_sched::{
    compact_row_covers_top_p, BatchedSpecDraftReq, DraftCandidate, LogitRow, ModelRunner,
    RunnerStepMetrics, SamplingParams, BATCHED_SPEC_MAX_PER_REQ_K,
};

use crate::telemetry::{sanitize_ratio, EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};
use crate::tokenizer::{
    meet_held_prefix, splice_held_prefix, Hy4Tokenizer, QWEN_IM_START_ID, QWEN_THINK_OPEN_ID,
};

const QWEN4_CHECKPOINT_STRIDE: usize = 1024;
const QWEN4_MIN_CHECKPOINT_LEN: usize = 16;
const QWEN4_SUFFIX_SPLIT_MIN_TOTAL: usize = 128;
const QWEN4_MIN_CHECKPOINT_ADVANCE: usize = 64;
const QWEN4_MIN_BRANCH_POST_LEN: usize = 64;
const QWEN4_FALLBACK_SPLIT_MIN_CHUNK: usize = 64;
const QWEN4_BRANCH_BOUNDARY_MIN: usize = 512;
const QWEN4_BRANCH_MAX_TAIL: usize = 512;
const QWEN4_MAX_CHECKPOINTS_PER_SLOT: usize = 32;
const QWEN4_SUFFIX_FALLBACK_MAX_K: usize = 4;
const QWEN4_DEFAULT_MTP_COST_ALPHA: f32 = 0.66;
const QWEN4_DEFAULT_DFLASH2_COST_ALPHA: f32 = 0.30;
const QWEN4_DEFAULT_DFLASH2_FULL_RES_ALPHA: f32 = 0.14;
const QWEN4_MTP_BUCKETS: &[usize] = &[1, 2, 3, 4, 5, 6, 7];
pub const QWEN4_DFLASH2_BUCKETS: &[usize] = &[1, 2, 3, 5, 7];

const CHANCE_EDGES: [f32; 8] = [0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.995];
const CHANCE_PRIOR_MID: [f64; 9] = [0.15, 0.40, 0.60, 0.75, 0.85, 0.925, 0.965, 0.9875, 0.9975];
const CHANCE_PRIOR_N: f64 = 10.0;
const CHANCE_DECAY: f64 = 0.98;

const LOOKUP_EDGES: [usize; 5] = [5, 8, 12, 16, 24];
const LOOKUP_PRIOR_MID: [f64; 6] = [0.55, 0.72, 0.84, 0.90, 0.94, 0.97];
const LOOKUP_PRIOR_N: f64 = 6.0;

const POLICY_SCALE_ALPHA: f64 = 0.20;
const POLICY_COST_ALPHA: f64 = 0.10;
const POLICY_STALE_STEPS: u64 = 24;
const POLICY_PROBE_MIN_P0: f32 = 0.70;
const SUFFIX_PRESKIP_MIN_MATCH: usize = 12;
const SUFFIX_PRESKIP_MIN_K: usize = 4;
const SUFFIX_PRESKIP_MIN_RATE: f64 = 0.90;
const SUFFIX_OVERRIDE_MARGIN: f64 = 1.05;
const HYBRID_TAIL_MIN_NEURAL: usize = 4;
const HYBRID_TAIL_MIN_JOINT: f64 = 0.60;
const HYBRID_TAIL_MIN_MATCH: usize = 6;

const MOE_COST_KEEP: f64 = 0.995;
const MOE_COST_MIN_WINDOWS: u64 = 12;
const BANDIT_WARMUP_SAMPLES: u64 = 2;
const BANDIT_EMA_ALPHA: f64 = 0.25;

pub fn compute_batched_per_slot_k(
    n_eligible: usize,
    extra_budget: usize,
    k_limit: usize,
) -> usize {
    if n_eligible == 0 || extra_budget == 0 || k_limit == 0 {
        return 0;
    }
    extra_budget.div_ceil(n_eligible).min(k_limit)
}

fn parse_env_f32_or(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn use_static_draft_policy_from_env() -> bool {
    std::env::var("TI_QWEN4_DRAFT_POLICY")
        .ok()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("static"))
}

pub fn plan_prefill_chunk_splits(
    tokens: &[i32],
    base_pos: usize,
    last_cp: usize,
    want_logits: bool,
) -> Vec<usize> {
    if !want_logits || tokens.len() <= 1 {
        return Vec::new();
    }
    let total_end = base_pos.saturating_add(tokens.len());
    if total_end < QWEN4_SUFFIX_SPLIT_MIN_TOTAL {
        return Vec::new();
    }
    let Some(split_at) = Qwen4ModelRunner::find_generation_suffix_split(tokens, base_pos) else {
        return Vec::new();
    };
    let head = &tokens[..split_at];
    let branch_at = Qwen4ModelRunner::find_branch_boundary_split(head, base_pos, last_cp);
    let min_cp_pos = last_cp.saturating_add(QWEN4_MIN_CHECKPOINT_ADVANCE);
    match branch_at {
        Some(b) => {
            let post_len = split_at.saturating_sub(b);
            if post_len >= QWEN4_MIN_BRANCH_POST_LEN {
                vec![b, split_at]
            } else {
                vec![b]
            }
        }
        None => {
            if base_pos.saturating_add(split_at) >= min_cp_pos {
                vec![split_at]
            } else {
                Vec::new()
            }
        }
    }
}

pub fn select_optimal_spec_k(probs: &[f32], alpha: f32, buckets: &[usize]) -> usize {
    let n = probs.len();
    if n == 0 {
        return 0;
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return n;
    }
    let mut e_tok = [0.0f32; DECODE_BATCH_MAX + 1];
    let limit = n.min(DECODE_BATCH_MAX);
    e_tok[0] = 1.0;
    let mut surv = 1.0f32;
    for i in 0..limit {
        let p = if probs[i].is_finite() {
            probs[i].clamp(0.0, 1.0)
        } else {
            0.0
        };
        surv *= p;
        e_tok[i + 1] = e_tok[i] + surv;
    }
    let mut cands = [0usize; DECODE_BATCH_MAX + 1];
    let mut n_cands = 0usize;
    for &b in buckets {
        if b >= 1 && b <= limit && !cands[..n_cands].contains(&b) {
            cands[n_cands] = b;
            n_cands += 1;
        }
    }
    if n_cands < 3 && !cands[..n_cands].contains(&limit) {
        cands[n_cands] = limit;
        n_cands += 1;
    }
    cands[..n_cands].sort_unstable();
    let mut best_k = 0usize;
    let mut best_score = 1.0f32;
    for &k in &cands[..n_cands] {
        let score = e_tok[k] / (1.0 + alpha * (k as f32));
        if score > best_score {
            best_score = score;
            best_k = k;
        }
    }
    best_k
}

#[derive(Clone, Debug)]
pub struct BayesianDraftPolicy {
    chance_hits: [f64; 9],
    chance_n: [f64; 9],
    lookup_hits: [f64; 6],
    lookup_n: [f64; 6],
    base_ms: [f64; DECODE_BATCH_MAX + 1],
    seen_ms: [u64; DECODE_BATCH_MAX + 1],
    last_seen: [u64; DECODE_BATCH_MAX + 1],
    scale: f64,
    draft_ms_ema: f64,
    draft_ms_n: u64,
    step_count: u64,
}

impl BayesianDraftPolicy {
    pub fn new(init_alpha: f32) -> Self {
        let a = if init_alpha.is_finite() && init_alpha > 0.0 {
            init_alpha as f64
        } else {
            QWEN4_DEFAULT_DFLASH2_COST_ALPHA as f64
        };
        let mut base_ms = [1.0f64; DECODE_BATCH_MAX + 1];
        for t in 1..=DECODE_BATCH_MAX {
            base_ms[t] = 1.0 + a * ((t - 1) as f64);
        }
        Self {
            chance_hits: [0.0; 9],
            chance_n: [0.0; 9],
            lookup_hits: [0.0; 6],
            lookup_n: [0.0; 6],
            base_ms,
            seen_ms: [0; DECODE_BATCH_MAX + 1],
            last_seen: [0; DECODE_BATCH_MAX + 1],
            scale: 1.0,
            draft_ms_ema: 0.0,
            draft_ms_n: 0,
            step_count: 0,
        }
    }

    #[inline]
    fn chance_bin(p: f32) -> usize {
        let v = if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut b = 0usize;
        while b < CHANCE_EDGES.len() && v >= CHANCE_EDGES[b] {
            b += 1;
        }
        b
    }

    #[inline]
    fn lookup_bin(match_len: usize) -> usize {
        let mut b = 0usize;
        while b < LOOKUP_EDGES.len() && match_len >= LOOKUP_EDGES[b] {
            b += 1;
        }
        b
    }

    #[inline]
    pub fn chance_rate(&self, p: f32) -> f64 {
        let b = Self::chance_bin(p);
        ((self.chance_hits[b] + CHANCE_PRIOR_N * CHANCE_PRIOR_MID[b])
            / (self.chance_n[b] + CHANCE_PRIOR_N))
            .clamp(0.01, 0.999)
    }

    #[inline]
    pub fn lookup_rate(&self, match_len: usize) -> f64 {
        if match_len == 0 {
            return 0.0;
        }
        let b = Self::lookup_bin(match_len);
        ((self.lookup_hits[b] + LOOKUP_PRIOR_N * LOOKUP_PRIOR_MID[b])
            / (self.lookup_n[b] + LOOKUP_PRIOR_N))
            .clamp(0.05, 0.995)
    }

    pub fn observe_chances(&mut self, probs: &[f32], accepted: usize) {
        let n_obs = accepted.saturating_add(1).min(probs.len());
        for (j, &p) in probs.iter().take(n_obs).enumerate() {
            let b = Self::chance_bin(p);
            let hit = if j < accepted { 1.0 } else { 0.0 };
            self.chance_hits[b] = self.chance_hits[b] * CHANCE_DECAY + hit;
            self.chance_n[b] = self.chance_n[b] * CHANCE_DECAY + 1.0;
        }
    }

    pub fn observe_lookup(&mut self, match_len: usize, drafted: usize, accepted: usize) {
        if match_len == 0 || drafted == 0 {
            return;
        }
        let b = Self::lookup_bin(match_len);
        let n_obs = accepted.saturating_add(1).min(drafted);
        for j in 0..n_obs {
            let hit = if j < accepted { 1.0 } else { 0.0 };
            self.lookup_hits[b] = self.lookup_hits[b] * CHANCE_DECAY + hit;
            self.lookup_n[b] = self.lookup_n[b] * CHANCE_DECAY + 1.0;
        }
    }

    pub fn observe_draft_ms(&mut self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        if self.draft_ms_n == 0 {
            self.draft_ms_ema = ms;
        } else {
            self.draft_ms_ema += POLICY_COST_ALPHA * (ms - self.draft_ms_ema);
        }
        self.draft_ms_n = self.draft_ms_n.saturating_add(1);
    }

    #[inline]
    pub fn draft_ms(&self) -> f64 {
        if self.draft_ms_n == 0 {
            0.0
        } else {
            self.draft_ms_ema.max(0.0)
        }
    }

    pub fn observe_cost(&mut self, t: usize, ms: f64) {
        if t == 0 || t > DECODE_BATCH_MAX || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.step_count = self.step_count.saturating_add(1);
        let any_seen = self.seen_ms[1..=DECODE_BATCH_MAX].iter().any(|&c| c > 0);
        if !any_seen {
            let init_scale = (ms / self.base_ms[t].max(1e-6)).max(1e-3);
            self.scale = init_scale;
        } else {
            let pred = (self.scale * self.base_ms[t]).max(1e-6);
            let ratio = (ms / pred).clamp(0.4, 2.5);
            self.scale = (self.scale * (1.0 + POLICY_SCALE_ALPHA * (ratio - 1.0))).max(1e-3);
            let norm = (ms / self.scale).clamp(0.25 * self.base_ms[t], 4.0 * self.base_ms[t]);
            if self.seen_ms[t] == 0 {
                self.base_ms[t] = norm;
            } else {
                self.base_ms[t] += POLICY_COST_ALPHA * (norm - self.base_ms[t]);
            }
            let b1 = self.base_ms[1];
            if b1.is_finite() && b1 > 1e-6 && (b1 - 1.0).abs() > 1e-9 {
                self.scale = (self.scale * b1).max(1e-3);
                for j in 1..=DECODE_BATCH_MAX {
                    self.base_ms[j] = (self.base_ms[j] / b1).max(1e-3);
                }
                self.base_ms[1] = 1.0;
            }
            for j in (t + 1)..=DECODE_BATCH_MAX {
                if self.base_ms[j] < self.base_ms[j - 1] {
                    self.base_ms[j] = self.base_ms[j - 1];
                }
            }
            for j in (2..t).rev() {
                if self.base_ms[j] > self.base_ms[j + 1] {
                    self.base_ms[j] = self.base_ms[j + 1];
                }
            }
        }
        self.seen_ms[t] = self.seen_ms[t].saturating_add(1);
        self.last_seen[t] = self.step_count;
    }

    pub fn cost_ms(&self, t: usize) -> f64 {
        let tc = t.clamp(1, DECODE_BATCH_MAX);
        if self.seen_ms[tc] > 0 {
            return (self.scale * self.base_ms[tc]).max(1e-3);
        }
        let mut lo = 0usize;
        for j in (1..tc).rev() {
            if self.seen_ms[j] > 0 {
                lo = j;
                break;
            }
        }
        let mut hi = 0usize;
        for j in (tc + 1)..=DECODE_BATCH_MAX {
            if self.seen_ms[j] > 0 {
                hi = j;
                break;
            }
        }
        let base_est = if lo > 0 && hi > 0 {
            let frac = ((tc - lo) as f64) / ((hi - lo) as f64);
            self.base_ms[lo] + frac * (self.base_ms[hi] - self.base_ms[lo])
        } else {
            self.base_ms[tc]
        };
        (self.scale * base_est).max(1e-3)
    }

    pub fn expected_neural_tokens(&self, probs: &[f32], k: usize) -> f64 {
        let limit = k.min(probs.len()).min(DECODE_BATCH_MAX - 1);
        let mut e_tok = 1.0f64;
        let mut surv = 1.0f64;
        for &p in probs.iter().take(limit) {
            surv *= self.chance_rate(p);
            e_tok += surv;
        }
        e_tok
    }

    pub fn neural_tok_per_ms(&self, probs: &[f32], k: usize) -> f64 {
        let e_tok = self.expected_neural_tokens(probs, k);
        let extra = if k > 0 { self.draft_ms() } else { 0.0 };
        e_tok / (self.cost_ms(1 + k) + extra).max(1e-6)
    }

    pub fn lookup_tok_per_ms(&self, match_len: usize, k: usize) -> f64 {
        let limit = k.min(DECODE_BATCH_MAX - 1);
        let r = self.lookup_rate(match_len);
        let mut e_tok = 1.0f64;
        let mut surv = 1.0f64;
        for _ in 0..limit {
            surv *= r;
            e_tok += surv;
        }
        e_tok / self.cost_ms(1 + limit).max(1e-6)
    }

    pub fn select_neural_k(&self, probs: &[f32], buckets: &[usize], fixed_alpha: f32) -> usize {
        let n = probs.len();
        if n == 0 {
            return 0;
        }
        if !fixed_alpha.is_finite() || fixed_alpha <= 0.0 {
            return n;
        }
        let limit = n.min(DECODE_BATCH_MAX - 1);
        let mut cands = [0usize; DECODE_BATCH_MAX];
        let mut n_cands = 0usize;
        for &b in buckets {
            if b >= 1 && b <= limit && !cands[..n_cands].contains(&b) {
                cands[n_cands] = b;
                n_cands += 1;
            }
        }
        if n_cands < 3 && !cands[..n_cands].contains(&limit) {
            cands[n_cands] = limit;
            n_cands += 1;
        }
        cands[..n_cands].sort_unstable();

        let p0 = probs[0];
        if p0.is_finite() && p0 >= POLICY_PROBE_MIN_P0 && self.step_count >= POLICY_STALE_STEPS {
            for &k in &cands[..n_cands] {
                let t = 1 + k;
                if (self.seen_ms[t] == 0
                    || self.step_count.saturating_sub(self.last_seen[t]) >= POLICY_STALE_STEPS)
                    && self.expected_neural_tokens(probs, k) >= 1.0 + 0.35 * (k as f64)
                {
                    return k;
                }
            }
        }

        let draft_ms = self.draft_ms();
        let mut best_k = 0usize;
        let mut best_rate = 1.0 / (self.cost_ms(1) + draft_ms).max(1e-6);
        for &k in &cands[..n_cands] {
            let e_tok = self.expected_neural_tokens(probs, k);
            let rate = e_tok / (self.cost_ms(1 + k) + draft_ms).max(1e-6);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub fn should_preskip_for_suffix(&self, match_len: usize, sfx_k: usize) -> bool {
        match_len >= SUFFIX_PRESKIP_MIN_MATCH
            && sfx_k >= SUFFIX_PRESKIP_MIN_K
            && self.lookup_rate(match_len) >= SUFFIX_PRESKIP_MIN_RATE
    }

    pub fn should_override_with_suffix(
        &self,
        neural_probs: &[f32],
        neural_k: usize,
        first_matches: bool,
        sfx_match_len: usize,
        sfx_k: usize,
    ) -> bool {
        if sfx_k == 0 || sfx_match_len < HYBRID_TAIL_MIN_MATCH {
            return false;
        }
        let p0 = neural_probs.first().copied().unwrap_or(0.0);
        let allow_override =
            neural_k == 0 || first_matches || (sfx_match_len >= 8 && p0 < POLICY_PROBE_MIN_P0);
        if !allow_override {
            return false;
        }
        let sfx_rate = self.lookup_tok_per_ms(sfx_match_len, sfx_k);
        let nn_rate = self.neural_tok_per_ms(neural_probs, neural_k);
        sfx_rate > nn_rate * SUFFIX_OVERRIDE_MARGIN
    }
}

#[derive(Clone, Debug)]
pub struct MoEDraftCostModel {
    n_expert: usize,
    n_used: usize,
    m: [[f64; 3]; 3],
    v: [f64; 3],
    p: [f64; 3],
    w: f64,
    draft_ms: f64,
    n: u64,
    nd: u64,
    rounds: u64,
    ok: bool,
    rng_seed: u32,
}

impl MoEDraftCostModel {
    pub fn new(n_expert: usize, n_used: usize) -> Self {
        Self {
            n_expert,
            n_used,
            m: [[0.0; 3]; 3],
            v: [0.0; 3],
            p: [1.0, 0.05, 0.05],
            w: 0.0,
            draft_ms: 0.0,
            n: 0,
            nd: 0,
            rounds: 0,
            ok: false,
            rng_seed: 12_345,
        }
    }

    #[inline]
    pub fn uniq(&self, rows: usize) -> f64 {
        if self.n_expert == 0 || self.n_used == 0 || rows == 0 {
            return 0.0;
        }
        let e = self.n_expert as f64;
        let p_miss = (1.0 - (self.n_used as f64) / e).clamp(0.0, 1.0);
        e * (1.0 - p_miss.powi(rows as i32))
    }

    #[inline]
    pub fn ready(&self) -> bool {
        self.ok
    }

    #[inline]
    pub fn predict(&self, rows: usize) -> f64 {
        (self.p[0] + self.p[1] * (rows as f64) + self.p[2] * self.uniq(rows)).max(1e-3)
    }

    pub fn observe_draft(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.nd == 0 {
            self.draft_ms = ms;
        } else {
            self.draft_ms += 0.1 * (ms - self.draft_ms);
        }
        self.nd = self.nd.saturating_add(1);
    }

    pub fn observe_window(&mut self, rows: usize, ms: f64) {
        if rows == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let f = [1.0, rows as f64, self.uniq(rows)];
        for i in 0..3 {
            for j in 0..3 {
                self.m[i][j] = MOE_COST_KEEP * self.m[i][j] + f[i] * f[j];
            }
            self.v[i] = MOE_COST_KEEP * self.v[i] + f[i] * ms;
        }
        self.w = MOE_COST_KEEP * self.w + 1.0;
        self.n = self.n.saturating_add(1);
        self.fit();
    }

    fn fit(&mut self) {
        if self.n < MOE_COST_MIN_WINDOWS || self.w <= 0.0 {
            return;
        }
        let mut norm = [0.0f64; 3];
        let mut g = [[0.0f64; 3]; 3];
        let mut r = [0.0f64; 3];
        let mut x = [0.0f64; 3];
        for i in 0..3 {
            let diag = self.m[i][i] / self.w;
            norm[i] = if diag > 0.0 { diag.sqrt() } else { 0.0 };
        }
        for i in 0..3 {
            r[i] = if norm[i] > 0.0 {
                self.v[i] / (self.w * norm[i])
            } else {
                0.0
            };
            for j in 0..3 {
                g[i][j] = if norm[i] > 0.0 && norm[j] > 0.0 {
                    self.m[i][j] / (self.w * norm[i] * norm[j])
                } else {
                    0.0
                };
            }
        }
        for _ in 0..400 {
            let mut change = 0.0f64;
            for j in 0..3 {
                if norm[j] <= 0.0 {
                    continue;
                }
                let mut off = 0.0;
                for k in 0..3 {
                    if k != j {
                        off += g[j][k] * x[k];
                    }
                }
                let ridge = if j == 0 { 1e-6 } else { 0.015 };
                let nx = ((r[j] - off) / (g[j][j] + ridge)).max(0.0);
                change = change.max((nx - x[j]).abs());
                x[j] = nx;
            }
            if change <= 1e-10 {
                break;
            }
        }
        let mut p = [0.0f64; 3];
        for i in 0..3 {
            p[i] = if norm[i] > 0.0 { x[i] / norm[i] } else { 0.0 };
        }
        if p[0] + p[1] + p[2] * self.uniq(1) > 0.0 {
            self.p = p;
            self.ok = true;
        }
    }

    #[inline]
    fn next_rng(&mut self) -> u32 {
        self.rng_seed = self
            .rng_seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.rng_seed
    }

    pub fn allocate_shares(
        &mut self,
        joint: &[Vec<f64>],
        max_per_slot: usize,
        cap_rows: usize,
    ) -> Vec<usize> {
        let n = joint.len();
        let mut out = vec![1usize; n];
        if n == 0 || cap_rows <= n || max_per_slot <= 1 {
            return out;
        }
        self.rounds = self.rounds.saturating_add(1);
        let mut marg: Vec<(f64, usize)> = Vec::new();
        for (i, jv) in joint.iter().enumerate() {
            for (j, &prob) in jv.iter().enumerate() {
                if j + 1 < max_per_slot && prob.is_finite() && prob > 0.0 {
                    marg.push((prob.clamp(0.0, 1.0), i));
                }
            }
        }
        marg.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let room = marg.len().min(cap_rows.saturating_sub(n));
        let take = if !self.ok {
            if self.rounds % 4 == 0 && room > 0 {
                (self.next_rng() as usize) % (room + 1)
            } else {
                room
            }
        } else {
            let mut tok = n as f64;
            let mut best = tok / (self.predict(n) + self.draft_ms).max(1e-6);
            let mut best_m = 0usize;
            for (idx, &(p_m, _)) in marg.iter().take(room).enumerate() {
                let m = idx + 1;
                tok += p_m;
                let rate = tok / (self.predict(n + m) + self.draft_ms).max(1e-6);
                if rate > best {
                    best = rate;
                    best_m = m;
                }
            }
            best_m
        };
        for &(_, slot_idx) in marg.iter().take(take) {
            out[slot_idx] += 1;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct MultiSlotSpecBandit {
    prefer_on: bool,
    ema_on: f64,
    ema_off: f64,
    n_on: u64,
    n_off: u64,
    rounds: u64,
}

impl MultiSlotSpecBandit {
    pub fn new(prefer_on: bool) -> Self {
        Self {
            prefer_on,
            ema_on: 0.0,
            ema_off: 0.0,
            n_on: 0,
            n_off: 0,
            rounds: 0,
        }
    }

    pub fn choose_enable_spec(&mut self) -> bool {
        self.rounds = self.rounds.saturating_add(1);
        if self.n_on < BANDIT_WARMUP_SAMPLES && self.n_off < BANDIT_WARMUP_SAMPLES {
            return if self.prefer_on {
                self.n_on <= self.n_off
            } else {
                self.n_on < self.n_off
            };
        }
        if self.n_on < BANDIT_WARMUP_SAMPLES {
            return true;
        }
        if self.n_off < BANDIT_WARMUP_SAMPLES {
            return false;
        }
        let best_is_on = self.ema_on >= self.ema_off;
        if self.rounds % 32 == 0 {
            !best_is_on
        } else {
            best_is_on
        }
    }

    pub fn observe(&mut self, used_spec: bool, tokens_emitted: usize, elapsed_ms: f64) {
        if tokens_emitted == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let rate = (tokens_emitted as f64) / elapsed_ms;
        if used_spec {
            if self.n_on == 0 {
                self.ema_on = rate;
            } else {
                self.ema_on += BANDIT_EMA_ALPHA * (rate - self.ema_on);
            }
            self.n_on = self.n_on.saturating_add(1);
        } else {
            if self.n_off == 0 {
                self.ema_off = rate;
            } else {
                self.ema_off += BANDIT_EMA_ALPHA * (rate - self.ema_off);
            }
            self.n_off = self.n_off.saturating_add(1);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4SpecMode {
    Off,
    Auto,
    Mtp,
    Suffix,
    Dflash2,
}

impl Qwen4SpecMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "auto" => Some(Self::Auto),
            "mtp" => Some(Self::Mtp),
            "suffix" | "pld" => Some(Self::Suffix),
            "dflash2" | "df2" => Some(Self::Dflash2),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("TI_QWEN4_SPEC_MODE")
            .ok()
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Auto)
    }
}

#[derive(Clone, Debug)]
enum Qwen4DraftSource {
    Mtp(Vec<f32>),
    Dflash2(Vec<f32>),
    HybridTail {
        neural_probs: Vec<f32>,
        tail_match_len: usize,
        tail_k: usize,
    },
    Suffix {
        phats: Vec<f32>,
        match_len: usize,
    },
}

#[derive(Clone, Debug)]
struct PendingSpec {
    slot_id: usize,
    start_pos: usize,
    draft_source: Qwen4DraftSource,
    verified_tokens: Vec<i32>,
    verify_elapsed_ms: Option<f32>,
    shadow_captured: bool,
}

#[derive(Clone, Debug)]
struct PendingBatchSlotSpec {
    slot_id: usize,
    start_pos: usize,
    draft_probs: Vec<f32>,
    verified_len: usize,
    shadow_captured: bool,
    completed: bool,
    emitted_tokens: usize,
}

#[derive(Clone, Debug, Default)]
struct PendingBatchSpec {
    slots: Vec<PendingBatchSlotSpec>,
    verify_elapsed_ms: Option<f64>,
    draft_ms: f64,
    total_rows: usize,
    batch_size: usize,
    undrafted_slots: usize,
}

struct Qwen4RunnerSlot {
    kv_tokens: Vec<i32>,
    qsa_valid_tokens: Vec<i32>,
    checkpoint_lens: Vec<usize>,
    last_checkpoint_len: usize,
    last_used_tick: u64,
    in_use: bool,
}

pub struct Qwen4ModelRunner {
    pub rt: Qwen4Engine,
    pub spec_mode: Qwen4SpecMode,
    tokenizer: Option<Arc<Hy4Tokenizer>>,
    mtp_cost_alpha: f32,
    dflash2_cost_alpha: f32,
    use_static_policy: bool,
    draft_policy: BayesianDraftPolicy,
    moe_cost: MoEDraftCostModel,
    batch_bandits: [MultiSlotSpecBandit; 5],
    suffix: SuffixDrafter,
    suffix_sync_state: Option<(usize, usize)>,
    slots: Vec<Qwen4RunnerSlot>,
    slot_lru_tick: u64,
    pending_spec: Option<PendingSpec>,
    pending_batch_spec: Option<PendingBatchSpec>,
    pending_aborted_batch_draft: Option<(usize, f64)>,
    last_step_metrics: RunnerStepMetrics,
    steps_total: u64,
    suffix_draft_us: u64,
    spec_verify_us: u64,
}

impl Qwen4ModelRunner {
    pub fn new(rt: Qwen4Engine) -> Self {
        let mut spec_mode = Qwen4SpecMode::from_env();
        if spec_mode == Qwen4SpecMode::Dflash2
            && (!rt.has_dflash2() || rt.rt_cfg.dflash2_max_k == 0)
        {
            spec_mode = Qwen4SpecMode::Off;
        } else if spec_mode == Qwen4SpecMode::Mtp && rt.rt_cfg.mtp_draft_len == 0 {
            spec_mode = Qwen4SpecMode::Off;
        } else if spec_mode == Qwen4SpecMode::Auto
            && ((rt.has_dflash2() && rt.rt_cfg.dflash2_max_k == 0)
                || (rt.rt_cfg.mtp_draft_len == 0
                    && (!rt.has_dflash2() || rt.rt_cfg.dflash2_max_k == 0)))
        {
            spec_mode = Qwen4SpecMode::Off;
        }
        let full_res = rt.vcache.full_resident;
        let mtp_cost_alpha =
            parse_env_f32_or("TI_QWEN4_MTP_COST_ALPHA", QWEN4_DEFAULT_MTP_COST_ALPHA);
        let default_df2_alpha = if full_res {
            QWEN4_DEFAULT_DFLASH2_FULL_RES_ALPHA
        } else {
            QWEN4_DEFAULT_DFLASH2_COST_ALPHA
        };
        let dflash2_cost_alpha =
            parse_env_f32_or("TI_QWEN4_DFLASH2_COST_ALPHA", default_df2_alpha);
        let init_alpha = if rt.has_dflash2() {
            dflash2_cost_alpha
        } else {
            mtp_cost_alpha
        };
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let n_slots = rt.num_slots();
        let n_expert = rt.cfg.n_expert;
        let n_used = rt.cfg.n_expert_used;
        let batch_bandits = [
            MultiSlotSpecBandit::new(full_res),
            MultiSlotSpecBandit::new(full_res),
            MultiSlotSpecBandit::new(true),
            MultiSlotSpecBandit::new(full_res),
            MultiSlotSpecBandit::new(full_res),
        ];
        let slots = (0..n_slots)
            .map(|_| Qwen4RunnerSlot {
                kv_tokens: Vec::new(),
                qsa_valid_tokens: Vec::new(),
                checkpoint_lens: Vec::new(),
                last_checkpoint_len: 0,
                last_used_tick: 0,
                in_use: false,
            })
            .collect();
        Self {
            rt,
            spec_mode,
            tokenizer: None,
            mtp_cost_alpha,
            dflash2_cost_alpha,
            use_static_policy: use_static_draft_policy_from_env(),
            draft_policy: BayesianDraftPolicy::new(init_alpha),
            moe_cost: MoEDraftCostModel::new(n_expert, n_used),
            batch_bandits,
            suffix,
            suffix_sync_state: None,
            slots,
            slot_lru_tick: 0,
            pending_spec: None,
            pending_batch_spec: None,
            pending_aborted_batch_draft: None,
            last_step_metrics: RunnerStepMetrics::default(),
            steps_total: 0,
            suffix_draft_us: 0,
            spec_verify_us: 0,
        }
    }

    pub fn with_tokenizer(mut self, tok: Arc<Hy4Tokenizer>) -> Self {
        self.tokenizer = Some(tok);
        self
    }

    #[inline]
    fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.in_use).count()
    }

    #[inline]
    fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        while i < n && a[i] == b[i] {
            i += 1;
        }
        i
    }

    #[inline]
    fn active_drafter_kind(&self) -> (bool, bool, bool) {
        let can_df2 = self.rt.has_dflash2() && self.rt.rt_cfg.dflash2_max_k > 0;
        let can_mtp = self.rt.cfg.has_mtp()
            && self.rt.mtp_head.is_some()
            && self.rt.mtp_block.is_some()
            && self.rt.rt_cfg.mtp_draft_len > 0;
        let use_dflash2 = match self.spec_mode {
            Qwen4SpecMode::Dflash2 => can_df2,
            Qwen4SpecMode::Auto => can_df2,
            _ => false,
        };
        let use_mtp = match self.spec_mode {
            Qwen4SpecMode::Mtp => can_mtp,
            Qwen4SpecMode::Auto => !use_dflash2 && can_mtp,
            _ => false,
        };
        let use_suffix = self.spec_mode == Qwen4SpecMode::Suffix
            || (self.spec_mode == Qwen4SpecMode::Auto && !use_dflash2 && !use_mtp);
        (use_dflash2, use_mtp, use_suffix)
    }

    fn sync_single_slot_suffix(&mut self, slot_id: usize) {
        let cur_len = self.slots[slot_id].kv_tokens.len();
        match self.suffix_sync_state {
            Some((prev_slot, prev_len)) if prev_slot == slot_id && cur_len >= prev_len => {
                if cur_len > prev_len {
                    self.suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens[prev_len..cur_len]);
                }
            }
            _ => {
                self.suffix.begin_sequence();
                let start = cur_len.saturating_sub(4096);
                if cur_len > start {
                    self.suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens[start..cur_len]);
                }
            }
        }
        self.suffix_sync_state = Some((slot_id, cur_len));
    }

    fn suffix_plan_to_candidates(plan: &SuffixDraftPlan) -> Vec<DraftCandidate> {
        plan.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    fn maybe_snapshot_slot(&mut self, slot_id: usize, min_delta: usize) {
        if slot_id >= self.slots.len() {
            return;
        }
        let cur_len = self.rt.slot(slot_id).seq_len;
        if cur_len < QWEN4_MIN_CHECKPOINT_LEN || cur_len != self.slots[slot_id].kv_tokens.len() {
            return;
        }
        let last_cp = self.slots[slot_id].last_checkpoint_len;
        if cur_len < last_cp.saturating_add(min_delta) {
            return;
        }
        if self.rt.snapshot_prefix_checkpoint(slot_id).is_ok() {
            let slot = &mut self.slots[slot_id];
            slot.last_checkpoint_len = cur_len;
            if slot.checkpoint_lens.last().copied() != Some(cur_len) {
                slot.checkpoint_lens.push(cur_len);
                if slot.checkpoint_lens.len() > QWEN4_MAX_CHECKPOINTS_PER_SLOT {
                    let drop_n = slot.checkpoint_lens.len() - QWEN4_MAX_CHECKPOINTS_PER_SLOT;
                    slot.checkpoint_lens.drain(..drop_n);
                }
            }
        }
    }

    fn find_generation_suffix_split(tokens: &[i32], base_pos: usize) -> Option<usize> {
        let len = tokens.len();
        if len <= 1 || base_pos.saturating_add(len) < QWEN4_MIN_CHECKPOINT_LEN + 1 {
            return None;
        }
        let scan_start = len.saturating_sub(DECODE_BATCH_MAX);
        let tail = &tokens[scan_start..];
        let split_at = if let Some(rel) = tail.iter().rposition(|&t| t == QWEN_IM_START_ID) {
            scan_start + rel
        } else if let Some(rel) = tail.iter().rposition(|&t| t == QWEN_THINK_OPEN_ID) {
            scan_start + rel
        } else if len >= QWEN4_FALLBACK_SPLIT_MIN_CHUNK {
            len - 2
        } else {
            return None;
        };
        if split_at == 0
            || split_at >= len
            || len - split_at > DECODE_BATCH_MAX
            || base_pos.saturating_add(split_at) < QWEN4_MIN_CHECKPOINT_LEN
        {
            return None;
        }
        Some(split_at)
    }

    fn find_branch_boundary_split(
        head: &[i32],
        base_pos: usize,
        last_cp: usize,
    ) -> Option<usize> {
        let len = head.len();
        if len < 2 {
            return None;
        }
        let min_global =
            QWEN4_BRANCH_BOUNDARY_MIN.max(last_cp.saturating_add(QWEN4_CHECKPOINT_STRIDE));
        if base_pos.saturating_add(len) <= min_global {
            return None;
        }
        let scan_start = len.saturating_sub(QWEN4_BRANCH_MAX_TAIL);
        let rel = head[scan_start..].iter().rposition(|&t| t == QWEN_IM_START_ID)?;
        let split_at = scan_start + rel;
        if split_at == 0 || split_at >= len {
            return None;
        }
        let global_pos = base_pos.saturating_add(split_at);
        if global_pos < min_global {
            return None;
        }
        Some(split_at)
    }

    fn prefill_single_slot_chunk(
        &mut self,
        slot_id: usize,
        tokens: &[i32],
        want_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let base_pos = self.rt.slot(slot_id).seq_len;
        let last_cp = self.slots[slot_id].last_checkpoint_len;
        let splits = plan_prefill_chunk_splits(tokens, base_pos, last_cp, want_logits);
        if !splits.is_empty() {
            let mut prev = 0usize;
            for &sp in &splits {
                let seg = &tokens[prev..sp];
                let _ = self.rt.forward_chunk_for_slot_ex(slot_id, seg, true)?;
                self.record_slot_tokens(slot_id, seg);
                self.maybe_snapshot_slot(slot_id, 1);
                prev = sp;
            }
            let tail = &tokens[prev..];
            if tail.len() <= PREFILL_GPU_STATIC_MAX {
                self.rt.release_held_prefill_macro_vmm()?;
            }
            let lg = self.rt.forward_chunk_for_slot_ex(slot_id, tail, false)?;
            self.record_slot_tokens(slot_id, tail);
            return Ok(lg);
        }
        let lg = self
            .rt
            .forward_chunk_for_slot_ex(slot_id, tokens, !want_logits)?;
        self.record_slot_tokens(slot_id, tokens);
        if !want_logits {
            self.maybe_snapshot_slot(slot_id, QWEN4_CHECKPOINT_STRIDE);
            Ok(Vec::new())
        } else {
            Ok(lg)
        }
    }

    fn estimate_shadow_bytes(&self) -> usize {
        if self.rt.spec_shadow.is_some() {
            return 0;
        }
        let cfg = &self.rt.cfg;
        let gdn_c = cfg.n_gdn_trunk() * cfg.ssm_conv_kernel.saturating_sub(1) * cfg.gdn_conv_ch() * 4;
        let ple_c = cfg.ple_layers.len() * cfg.ple_conv_history_len() * cfg.hc_dim() * 4;
        let idx_r = cfg.n_qsa_trunk() * 4 * cfg.indexer_key_length * 4;
        gdn_c + ple_c + idx_r
    }

    fn clear_slot_state(&mut self, slot_id: usize) -> Result<(), String> {
        self.rt.reset_slot(slot_id)?;
        let slot = &mut self.slots[slot_id];
        slot.kv_tokens.clear();
        slot.qsa_valid_tokens.clear();
        slot.checkpoint_lens.clear();
        slot.last_checkpoint_len = 0;
        Ok(())
    }

    fn record_slot_tokens(&mut self, slot_id: usize, tokens: &[i32]) {
        let slot = &mut self.slots[slot_id];
        slot.kv_tokens.extend_from_slice(tokens);
        slot.qsa_valid_tokens.extend_from_slice(tokens);
    }

    fn is_contiguous_slot_segments(&self, slot_ids: &[usize], positions: &[i32]) -> bool {
        if slot_ids.is_empty() || slot_ids.len() > DECODE_BATCH_MAX {
            return false;
        }
        let mut seen = [usize::MAX; DECODE_BATCH_MAX];
        let mut n_seen = 0usize;
        let mut i = 0usize;
        while i < slot_ids.len() {
            let sid = slot_ids[i];
            if sid >= self.slots.len() || seen[..n_seen].contains(&sid) {
                return false;
            }
            seen[n_seen] = sid;
            n_seen += 1;
            let expected_pos = self.rt.slot(sid).seq_len as i32;
            if positions[i] != expected_pos {
                return false;
            }
            i += 1;
            while i < slot_ids.len() && slot_ids[i] == sid {
                if positions[i] != positions[i - 1] + 1 {
                    return false;
                }
                i += 1;
            }
        }
        true
    }

    #[inline]
    fn inv_temp_for_sampling(sp: &SamplingParams) -> f32 {
        if sp.temperature <= 0.0 || sp.top_k == 1 {
            0.0
        } else {
            1.0 / sp.temperature.max(1e-5)
        }
    }

    fn compact_to_logit_row(
        &self,
        row: CompactLogitsRow,
        gpu_row_idx: usize,
        sp: &SamplingParams,
    ) -> Result<LogitRow, String> {
        let _ = row.max_logit;
        if compact_row_covers_top_p(&row.pairs, sp, row.sum_exp_all) {
            Ok(LogitRow::CompactWithZ {
                pairs: row.pairs,
                sum_exp_all: row.sum_exp_all,
            })
        } else {
            Ok(LogitRow::Full(self.rt.download_last_full_logits(gpu_row_idx)?))
        }
    }

    fn snapshot_step_metrics(
        &mut self,
        prev_hits: u64,
        prev_misses: u64,
        prev_ple: u64,
        prev_gdn: u64,
        prev_qsa: u64,
        prev_cpu_moe: u64,
        prev_gpu_moe: u64,
        prev_trunk: u64,
    ) {
        self.steps_total = self.steps_total.saturating_add(1);
        let d_hits = self.rt.vcache.hits.saturating_sub(prev_hits);
        let d_misses = self.rt.vcache.misses.saturating_sub(prev_misses);
        let d_ple = self.rt.stats.ple_us.saturating_sub(prev_ple);
        let d_attn = self
            .rt
            .stats
            .gdn_us
            .saturating_sub(prev_gdn)
            .saturating_add(self.rt.stats.qsa_us.saturating_sub(prev_qsa));
        let d_cpu_moe = self.rt.stats.moe_cpu_us.saturating_sub(prev_cpu_moe);
        let d_gpu_moe = self.rt.stats.moe_gpu_us.saturating_sub(prev_gpu_moe);
        let d_trunk = self.rt.stats.trunk_us.saturating_sub(prev_trunk);
        self.last_step_metrics = RunnerStepMetrics {
            vram_hits: d_hits,
            cpu_misses: d_misses,
            engram_us: d_ple,
            attn_router_us: d_attn,
            cpu_moe_us: d_cpu_moe,
            gpu_moe_us: d_gpu_moe,
            up_post_us: 0,
            head_us: d_trunk,
            vcache_slots: self.rt.vcache.resident_experts as u64,
            vcache_promotes_total: self.rt.vcache.swaps,
        };
    }

    fn record_segment_tokens(&mut self, slot_ids: &[usize], tokens: &[i32]) {
        let mut i = 0usize;
        while i < slot_ids.len() {
            let sid = slot_ids[i];
            let start = i;
            i += 1;
            while i < slot_ids.len() && slot_ids[i] == sid {
                i += 1;
            }
            self.record_slot_tokens(sid, &tokens[start..i]);
        }
    }
}

impl ModelRunner for Qwen4ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.rt.ctx.set_current()
    }

    fn splice_prompt_prefix(&self, prompt: &[i32]) -> Option<Vec<i32>> {
        let tok = self.tokenizer.as_ref()?;
        if prompt.len() <= QWEN4_MIN_CHECKPOINT_LEN {
            return None;
        }
        let max_reuse = prompt.len() - 1;
        let mut best_exact = 0usize;
        for slot in &self.slots {
            let lcp = Self::common_prefix_len(&slot.qsa_valid_tokens, prompt).min(max_reuse);
            best_exact = best_exact.max(lcp);
        }
        let mut best_spliced: Option<(usize, Vec<i32>)> = None;
        for (sid, slot) in self.slots.iter().enumerate() {
            if slot.qsa_valid_tokens.len() <= best_exact {
                continue;
            }
            let (_, best_h) = meet_held_prefix(tok, prompt, &slot.qsa_valid_tokens);
            if best_h <= best_exact || best_h < QWEN4_MIN_CHECKPOINT_LEN {
                continue;
            }
            let backed = (best_h == slot.kv_tokens.len() && best_h == self.rt.slot(sid).seq_len)
                || slot.checkpoint_lens.iter().any(|&cp| {
                    cp > best_exact
                        && cp <= best_h
                        && self.rt.has_prefix_checkpoint(&slot.qsa_valid_tokens[..cp])
                });
            if !backed {
                continue;
            }
            if let Some(cand) = splice_held_prefix(tok, prompt, &slot.qsa_valid_tokens) {
                if cand.len() < self.rt.max_ctx
                    && best_spliced
                        .as_ref()
                        .is_none_or(|(prev_h, _)| best_h > *prev_h)
                {
                    best_spliced = Some((best_h, cand));
                }
            }
        }
        best_spliced.map(|(_, v)| v)
    }

    fn kv_window(&self) -> usize {
        self.rt.max_ctx
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        core::mem::take(&mut self.last_step_metrics)
    }

    fn flush_profile(&self) {
        let _ = self.rt.flush_expert_profile();
    }

    fn vocab_size(&self) -> usize {
        self.rt.vocab_size
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        if prompt_tokens.len() >= self.rt.max_ctx {
            return Err(format!(
                "prompt length {} exceeds Qwen4 max_ctx {}",
                prompt_tokens.len(),
                self.rt.max_ctx
            ));
        }

        let max_reuse = prompt_tokens.len().saturating_sub(1);
        let mut chosen: Option<(usize, usize, usize, bool, bool, u64)> = None;
        let mut best_copy_dst: Option<(usize, bool, u64)> = None;

        for (sid, slot) in self.slots.iter().enumerate() {
            if slot.in_use {
                continue;
            }
            let is_empty = slot.kv_tokens.is_empty();
            let lru_tick = slot.last_used_tick;
            let dst_better = match best_copy_dst {
                None => true,
                Some((_, b_empty, b_lru)) => {
                    if is_empty != b_empty {
                        is_empty
                    } else {
                        lru_tick < b_lru
                    }
                }
            };
            if dst_better {
                best_copy_dst = Some((sid, is_empty, lru_tick));
            }

            let lcp = Self::common_prefix_len(&slot.qsa_valid_tokens, prompt_tokens).min(max_reuse);
            let (reuse, needs_restore) = if lcp > 0
                && lcp == slot.kv_tokens.len()
                && lcp == self.rt.slot(sid).seq_len
                && slot.kv_tokens.as_slice() == &prompt_tokens[..lcp]
            {
                (lcp, false)
            } else if lcp > 0 {
                let best_cp = slot
                    .checkpoint_lens
                    .iter()
                    .rev()
                    .copied()
                    .find(|&cp_len| cp_len > 0 && cp_len <= lcp);
                match best_cp {
                    Some(cp_len) => (cp_len, true),
                    None => (0, false),
                }
            } else {
                (0, false)
            };
            let better = match chosen {
                None => true,
                Some((_, best_r, _, best_restore, best_empty, best_lru)) => {
                    if reuse != best_r {
                        reuse > best_r
                    } else if reuse > 0 && best_restore != needs_restore {
                        !needs_restore
                    } else if is_empty != best_empty {
                        is_empty
                    } else {
                        lru_tick < best_lru
                    }
                }
            };
            if better {
                chosen = Some((sid, reuse, lcp, needs_restore, is_empty, lru_tick));
            }
        }

        let Some((mut slot_id, mut reuse, lcp, needs_restore, _, _)) = chosen else {
            return Err("Qwen4ModelRunner all KV slots are busy".to_string());
        };

        let mut active_src: Option<(usize, usize)> = None;
        for (sid, slot) in self.slots.iter().enumerate() {
            if !slot.in_use {
                continue;
            }
            let a_lcp =
                Self::common_prefix_len(&slot.qsa_valid_tokens, prompt_tokens).min(max_reuse);
            if a_lcp < QWEN4_MIN_CHECKPOINT_LEN {
                continue;
            }
            let cand_cp = if a_lcp == slot.kv_tokens.len()
                && a_lcp == self.rt.slot(sid).seq_len
                && slot.kv_tokens.as_slice() == &prompt_tokens[..a_lcp]
            {
                Some(a_lcp)
            } else {
                slot.checkpoint_lens.iter().rev().copied().find(|&cp_len| {
                    cp_len >= QWEN4_MIN_CHECKPOINT_LEN
                        && cp_len <= a_lcp
                        && self.rt.has_prefix_checkpoint(&prompt_tokens[..cp_len])
                })
            };
            if let Some(cp_len) = cand_cp {
                if cp_len > reuse
                    && active_src
                        .as_ref()
                        .is_none_or(|&(_, best_cp)| cp_len > best_cp)
                {
                    active_src = Some((sid, cp_len));
                }
            }
        }

        let mut copied_d2d = false;
        if let (Some((src_sid, cp_len)), Some((dst_sid, _, _))) = (active_src, best_copy_dst) {
            if self.rt.copy_prefix_d2d(src_sid, dst_sid, cp_len).is_ok() {
                let src_cps: Vec<usize> = self.slots[src_sid]
                    .checkpoint_lens
                    .iter()
                    .copied()
                    .filter(|&l| l <= cp_len)
                    .collect();
                let dst = &mut self.slots[dst_sid];
                dst.kv_tokens.clear();
                dst.kv_tokens.extend_from_slice(&prompt_tokens[..cp_len]);
                dst.qsa_valid_tokens.clear();
                dst.qsa_valid_tokens
                    .extend_from_slice(&prompt_tokens[..cp_len]);
                dst.checkpoint_lens = src_cps;
                dst.last_checkpoint_len = dst.checkpoint_lens.last().copied().unwrap_or(0);
                slot_id = dst_sid;
                reuse = cp_len;
                copied_d2d = true;
            }
        }

        if !copied_d2d {
            if reuse == 0 {
                self.clear_slot_state(slot_id)?;
            } else if needs_restore {
                let candidates: Vec<usize> = self.slots[slot_id]
                    .checkpoint_lens
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&cp_len| cp_len > 0 && cp_len <= lcp)
                    .collect();
                let mut restored_len = 0usize;
                for cp_len in candidates {
                    if self
                        .rt
                        .restore_prefix_checkpoint(slot_id, &prompt_tokens[..cp_len])?
                    {
                        restored_len = cp_len;
                        break;
                    }
                }
                if restored_len > 0 {
                    let slot = &mut self.slots[slot_id];
                    slot.kv_tokens.truncate(restored_len);
                    slot.qsa_valid_tokens.truncate(restored_len);
                    slot.checkpoint_lens.retain(|&l| l <= restored_len);
                    slot.last_checkpoint_len = restored_len;
                    reuse = restored_len;
                } else {
                    self.clear_slot_state(slot_id)?;
                    reuse = 0;
                }
            }
        }

        self.slot_lru_tick = self.slot_lru_tick.wrapping_add(1);
        self.slots[slot_id].last_used_tick = self.slot_lru_tick;
        self.slots[slot_id].in_use = true;
        self.pending_spec = None;
        self.pending_batch_spec = None;
        self.pending_aborted_batch_draft = None;
        if self.active_slot_count() == 1 {
            self.suffix_sync_state = None;
            self.sync_single_slot_suffix(slot_id);
        } else {
            self.suffix_sync_state = None;
        }
        assert_eq!(self.rt.slot(slot_id).seq_len, reuse);
        assert_eq!(self.slots[slot_id].kv_tokens.len(), reuse);
        Ok(SeqKvState {
            swa_ring_id: slot_id,
            seq_len: reuse,
            block_table: Vec::new(),
            cached_tokens: reuse,
        })
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if seq.seq_len + add_tokens > self.rt.max_ctx {
            return Err(format!(
                "Qwen4 KV capacity exceeded: {} + {} > {}",
                seq.seq_len, add_tokens, self.rt.max_ctx
            ));
        }
        let start = seq.seq_len;
        seq.seq_len += add_tokens;
        Ok((start..seq.seq_len).map(|p| (p, p)).collect())
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        let slot_id = seq.swa_ring_id;
        if let Some(pending) = self.pending_spec.take() {
            if pending.slot_id == slot_id && pending.shadow_captured {
                let _ = self.rt.rollback_spec_shadow(slot_id);
            }
        }
        if let Some(ref mut batch) = self.pending_batch_spec {
            for entry in &mut batch.slots {
                if entry.slot_id == slot_id && entry.shadow_captured && !entry.completed {
                    let _ = self.rt.rollback_spec_shadow(slot_id);
                    entry.completed = true;
                }
            }
            if batch.slots.iter().all(|e| e.completed) {
                self.pending_batch_spec = None;
            }
        }
        if slot_id < self.slots.len() {
            let cur = self.rt.slot(slot_id).seq_len.min(orig_len);
            let slot = &mut self.slots[slot_id];
            slot.kv_tokens.truncate(cur);
            slot.qsa_valid_tokens.truncate(cur);
            slot.checkpoint_lens.retain(|&l| l <= cur);
            slot.last_checkpoint_len = slot.checkpoint_lens.last().copied().unwrap_or(0);
            seq.seq_len = cur;
        } else {
            seq.seq_len = orig_len;
        }
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return;
        }
        if self.rt.slot(slot_id).seq_len == full_tokens.len() {
            self.maybe_snapshot_slot(slot_id, QWEN4_CHECKPOINT_STRIDE);
        }
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return;
        }
        if self.rt.slot(slot_id).seq_len == full_tokens.len() {
            self.maybe_snapshot_slot(slot_id, QWEN4_CHECKPOINT_STRIDE);
        }
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        let slot_id = seq.swa_ring_id;
        if slot_id < self.slots.len() {
            self.maybe_snapshot_slot(slot_id, 64);
            let keep_len = self.rt.slot(slot_id).seq_len;
            let _ = self.rt.trim_slot_kv(slot_id, keep_len);
            self.slot_lru_tick = self.slot_lru_tick.wrapping_add(1);
            self.slots[slot_id].last_used_tick = self.slot_lru_tick;
            self.slots[slot_id].in_use = false;
            if slot_id > 0 && self.active_slot_count() == 0 && keep_len > 32_768 {
                let _ = self.clear_slot_state(slot_id);
            }
        }
        if self.pending_spec.as_ref().is_some_and(|p| p.slot_id == slot_id) {
            self.pending_spec = None;
        }
        if let Some(ref mut batch) = self.pending_batch_spec {
            batch.slots.retain(|e| e.slot_id != slot_id);
            if batch.slots.is_empty() {
                self.pending_batch_spec = None;
            }
        }
        self.pending_aborted_batch_draft = None;
        if self.active_slot_count() == 0 {
            let _ = self.rt.release_held_prefill_macro_vmm();
        }
        if self.suffix_sync_state.is_some_and(|(s, _)| s == slot_id) {
            self.suffix_sync_state = None;
        }
    }

    fn supports_batched_spec(&self) -> bool {
        if self.spec_mode == Qwen4SpecMode::Off || self.slots.len() <= 1 {
            return false;
        }
        let (use_df2, use_mtp, _) = self.active_drafter_kind();
        use_df2 || use_mtp
    }

    fn draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        self.pending_spec = None;
        self.pending_batch_spec = None;
        self.pending_aborted_batch_draft = None;
        let c = reqs.len();
        let empty: Vec<(Vec<DraftCandidate>, u64)> =
            reqs.iter().map(|r| (Vec::new(), r.rng_state)).collect();
        if c < 2 || max_drafted_slots == 0 || !self.supports_batched_spec() {
            return Ok(empty);
        }
        if !self.batch_bandits[c.min(4)].choose_enable_spec() {
            return Ok(empty);
        }

        let (use_dflash2, use_mtp, _) = self.active_drafter_kind();
        let k_limit = if use_dflash2 {
            self.rt.rt_cfg.dflash2_max_k.min(BATCHED_SPEC_MAX_PER_REQ_K)
        } else if use_mtp {
            self.rt.rt_cfg.mtp_draft_len.min(BATCHED_SPEC_MAX_PER_REQ_K)
        } else {
            0
        };
        let cap_rows = (c + max_drafted_slots).min(DECODE_BATCH_MAX);
        let extra_budget = cap_rows.saturating_sub(c);
        let mut eligible_mask: Vec<bool> = Vec::with_capacity(c);
        let mut n_eligible = 0usize;
        for r in reqs {
            let sid = r.seq.swa_ring_id;
            let ok = r.eligible
                && sid < self.slots.len()
                && r.anchor_pos == self.rt.slot(sid).seq_len
                && r.max_k > 0
                && r.anchor_pos + 2 <= self.rt.max_ctx;
            if ok {
                n_eligible += 1;
            }
            eligible_mask.push(ok);
        }
        let per_slot_k = compute_batched_per_slot_k(n_eligible, extra_budget, k_limit);
        if per_slot_k == 0 {
            return Ok(empty);
        }

        let t_draft = Instant::now();
        let mut raw_tokens: Vec<Vec<i32>> = vec![Vec::new(); c];
        let mut raw_probs: Vec<Vec<f32>> = vec![Vec::new(); c];
        let mut joint: Vec<Vec<f64>> = vec![Vec::new(); c];
        for (i, r) in reqs.iter().enumerate() {
            if !eligible_mask[i] {
                continue;
            }
            let sid = r.seq.swa_ring_id;
            let max_ctx_k = self.rt.max_ctx.saturating_sub(r.anchor_pos + 1);
            let ki = r.max_k.min(per_slot_k).min(max_ctx_k);
            if ki == 0 {
                continue;
            }
            let res = if use_dflash2 {
                self.rt.dflash2_draft_k(sid, r.anchor_tok, ki)?
            } else {
                self.rt.mtp_draft_k(sid, r.anchor_tok, ki)?
            };
            let mut surv = 1.0f64;
            let mut jv = Vec::with_capacity(res.draft_probs.len());
            for &p in &res.draft_probs {
                surv *= self.draft_policy.chance_rate(p);
                jv.push(surv);
            }
            raw_tokens[i] = res.draft_tokens;
            raw_probs[i] = res.draft_probs;
            joint[i] = jv;
        }
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        self.moe_cost.observe_draft(draft_ms);

        let shares = self
            .moe_cost
            .allocate_shares(&joint, per_slot_k + 1, cap_rows);
        let mut out = Vec::with_capacity(c);
        let mut batch_slots = Vec::new();
        let mut any_draft = false;
        let mut total_rows = 0usize;
        for (i, r) in reqs.iter().enumerate() {
            let sid = r.seq.swa_ring_id;
            let take_k = shares[i].saturating_sub(1).min(raw_tokens[i].len());
            total_rows += 1 + take_k;
            if take_k > 0 {
                if self.rt.snapshot_spec_shadow(sid).is_err() {
                    out.push((Vec::new(), r.rng_state));
                    total_rows -= take_k;
                    continue;
                }
                any_draft = true;
                let cands: Vec<DraftCandidate> = raw_tokens[i][..take_k]
                    .iter()
                    .map(|&tok| DraftCandidate {
                        token_id: tok,
                        q_dist: vec![(tok, 1.0)],
                    })
                    .collect();
                batch_slots.push(PendingBatchSlotSpec {
                    slot_id: sid,
                    start_pos: r.anchor_pos,
                    draft_probs: raw_probs[i][..take_k].to_vec(),
                    verified_len: 1 + take_k,
                    shadow_captured: true,
                    completed: false,
                    emitted_tokens: 0,
                });
                out.push((cands, r.rng_state));
            } else {
                out.push((Vec::new(), r.rng_state));
            }
        }
        if any_draft {
            let undrafted_slots = c.saturating_sub(batch_slots.len());
            self.pending_batch_spec = Some(PendingBatchSpec {
                slots: batch_slots,
                verify_elapsed_ms: None,
                draft_ms,
                total_rows,
                batch_size: c,
                undrafted_slots,
            });
        } else {
            self.pending_aborted_batch_draft = Some((c, draft_ms));
        }
        Ok(out)
    }

    fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _swa_slots: &[usize],
        _backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "Qwen4ModelRunner finish_batched_spec_slot_multi invalid slot {slot_id}"
            ));
        }
        if drafted_k == 0 {
            seq.seq_len = new_len;
            return Ok(());
        }
        let n_keep = 1 + accepted_k;
        self.rt.commit_spec_verify_keep(slot_id, n_keep)?;
        if self.rt.has_dflash2() {
            self.rt.dflash2_commit_accepted(slot_id, n_keep)?;
        }
        self.slots[slot_id].kv_tokens.truncate(new_len);
        self.slots[slot_id].qsa_valid_tokens.truncate(new_len);
        assert_eq!(self.rt.slot(slot_id).seq_len, new_len);
        assert_eq!(self.slots[slot_id].kv_tokens.len(), new_len);
        seq.seq_len = new_len;

        let mut finished_batch = None;
        if let Some(ref mut batch) = self.pending_batch_spec {
            for entry in &mut batch.slots {
                if entry.slot_id == slot_id && !entry.completed {
                    assert!(
                        new_len >= entry.start_pos
                            && new_len.saturating_sub(entry.start_pos) <= entry.verified_len,
                        "Qwen4ModelRunner batched spec keep out of bounds"
                    );
                    self.draft_policy
                        .observe_chances(&entry.draft_probs, accepted_k);
                    entry.emitted_tokens = n_keep;
                    entry.completed = true;
                    break;
                }
            }
            if batch.slots.iter().all(|e| e.completed) {
                finished_batch = self.pending_batch_spec.take();
            }
        }
        if let Some(batch) = finished_batch {
            if let Some(ms) = batch.verify_elapsed_ms {
                let total_emitted: usize = batch
                    .slots
                    .iter()
                    .map(|e| e.emitted_tokens)
                    .sum::<usize>()
                    .saturating_add(batch.undrafted_slots)
                    .max(1);
                self.moe_cost.observe_window(batch.total_rows, ms);
                self.batch_bandits[batch.batch_size.min(4)].observe(
                    true,
                    total_emitted,
                    ms + batch.draft_ms,
                );
            }
        }
        Ok(())
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.pending_spec = None;
        self.pending_batch_spec = None;
        if self.spec_mode == Qwen4SpecMode::Off || self.active_slot_count() != 1 {
            return Ok(Vec::new());
        }
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() || anchor_pos != self.rt.slot(slot_id).seq_len {
            return Ok(Vec::new());
        }
        let (use_dflash2, use_mtp, use_suffix) = self.active_drafter_kind();
        let k_limit = if use_dflash2 {
            self.rt.rt_cfg.dflash2_max_k
        } else if use_mtp {
            self.rt.rt_cfg.mtp_draft_len
        } else if use_suffix {
            if self.rt.rt_cfg.mtp_draft_len > 0 {
                self.rt.rt_cfg.mtp_draft_len.min(QWEN4_SUFFIX_FALLBACK_MAX_K)
            } else if self.spec_mode == Qwen4SpecMode::Suffix {
                QWEN4_SUFFIX_FALLBACK_MAX_K
            } else {
                0
            }
        } else {
            0
        };
        let capped_k = max_draft.min(DECODE_BATCH_MAX - 1).min(k_limit);
        if capped_k == 0 || anchor_pos + 1 + capped_k > self.rt.max_ctx {
            return Ok(Vec::new());
        }

        let shadow_extra = self.estimate_shadow_bytes();
        let hard_cap = (VRAM_HARD_CAP_MIB + 64) * 1024 * 1024;
        if shadow_extra > 0 && self.rt.vram_bytes().saturating_add(shadow_extra) > hard_cap {
            return Ok(Vec::new());
        }

        self.sync_single_slot_suffix(slot_id);
        let t_sfx0 = Instant::now();
        let sfx_plan = self.suffix.draft(
            &self.slots[slot_id].kv_tokens,
            anchor_tok,
            capped_k,
            sampling.temperature,
            sampling.top_k,
        );
        self.suffix_draft_us = self
            .suffix_draft_us
            .saturating_add(t_sfx0.elapsed().as_micros() as u64);

        let fixed_alpha = if use_dflash2 {
            self.dflash2_cost_alpha
        } else {
            self.mtp_cost_alpha
        };
        let allow_synergy = !self.use_static_policy && fixed_alpha.is_finite() && fixed_alpha > 0.0;

        let (cands, source) = if (use_dflash2 || use_mtp)
            && allow_synergy
            && !sfx_plan.tokens.is_empty()
            && self
                .draft_policy
                .should_preskip_for_suffix(sfx_plan.match_len, sfx_plan.tokens.len())
        {
            let phats: Vec<f32> = sfx_plan.tokens.iter().map(|t| t.p_hat).collect();
            (
                Self::suffix_plan_to_candidates(&sfx_plan),
                Qwen4DraftSource::Suffix {
                    phats,
                    match_len: sfx_plan.match_len,
                },
            )
        } else if use_dflash2 || use_mtp {
            let t_nn0 = Instant::now();
            let res = if use_dflash2 {
                self.rt.dflash2_draft_k(slot_id, anchor_tok, capped_k)?
            } else {
                self.rt.mtp_draft_k(slot_id, anchor_tok, capped_k)?
            };
            let draft_ms = t_nn0.elapsed().as_secs_f64() * 1000.0;
            self.draft_policy.observe_draft_ms(draft_ms);

            let buckets = if use_dflash2 {
                QWEN4_DFLASH2_BUCKETS
            } else {
                QWEN4_MTP_BUCKETS
            };
            let n_use = if self.use_static_policy {
                select_optimal_spec_k(&res.draft_probs, fixed_alpha, buckets)
            } else {
                self.draft_policy
                    .select_neural_k(&res.draft_probs, buckets, fixed_alpha)
            }
            .min(res.draft_tokens.len());

            let first_matches = !sfx_plan.tokens.is_empty()
                && !res.draft_tokens.is_empty()
                && sfx_plan.tokens[0].token_id == res.draft_tokens[0];
            if allow_synergy
                && !sfx_plan.tokens.is_empty()
                && self.draft_policy.should_override_with_suffix(
                    &res.draft_probs,
                    n_use,
                    first_matches,
                    sfx_plan.match_len,
                    sfx_plan.tokens.len(),
                )
            {
                let phats: Vec<f32> = sfx_plan.tokens.iter().map(|t| t.p_hat).collect();
                (
                    Self::suffix_plan_to_candidates(&sfx_plan),
                    Qwen4DraftSource::Suffix {
                        phats,
                        match_len: sfx_plan.match_len,
                    },
                )
            } else {
                let mut cands: Vec<DraftCandidate> = res
                    .draft_tokens
                    .iter()
                    .take(n_use)
                    .map(|&tok| DraftCandidate {
                        token_id: tok,
                        q_dist: vec![(tok, 1.0)],
                    })
                    .collect();
                let used_probs: Vec<f32> = res.draft_probs.iter().take(n_use).copied().collect();

                let mut hybrid_tail: Option<(usize, usize)> = None;
                if allow_synergy
                    && n_use >= HYBRID_TAIL_MIN_NEURAL
                    && n_use < capped_k
                    && !res.draft_tokens.is_empty()
                {
                    let mut joint = 1.0f64;
                    for &p in &used_probs {
                        joint *= self.draft_policy.chance_rate(p);
                    }
                    if joint >= HYBRID_TAIL_MIN_JOINT {
                        let kv = &self.slots[slot_id].kv_tokens;
                        let tail_start = kv.len().saturating_sub(64);
                        let mut ext_hist = Vec::with_capacity((kv.len() - tail_start) + 1 + n_use);
                        ext_hist.extend_from_slice(&kv[tail_start..]);
                        ext_hist.push(anchor_tok);
                        if n_use > 1 {
                            ext_hist.extend_from_slice(&res.draft_tokens[..n_use - 1]);
                        }
                        let tail_anchor = res.draft_tokens[n_use - 1];
                        let rem_k = capped_k - n_use;
                        let tail_plan = self.suffix.draft(
                            &ext_hist,
                            tail_anchor,
                            rem_k,
                            sampling.temperature,
                            sampling.top_k,
                        );
                        if tail_plan.match_len >= HYBRID_TAIL_MIN_MATCH
                            && !tail_plan.tokens.is_empty()
                        {
                            let ext_n = tail_plan.tokens.len().min(rem_k);
                            for t in tail_plan.tokens.iter().take(ext_n) {
                                cands.push(DraftCandidate {
                                    token_id: t.token_id,
                                    q_dist: t.q_dist.clone(),
                                });
                            }
                            hybrid_tail = Some((tail_plan.match_len, ext_n));
                        }
                    }
                }

                let src = if let Some((tail_match_len, tail_k)) = hybrid_tail {
                    Qwen4DraftSource::HybridTail {
                        neural_probs: used_probs,
                        tail_match_len,
                        tail_k,
                    }
                } else if use_dflash2 {
                    Qwen4DraftSource::Dflash2(used_probs)
                } else {
                    Qwen4DraftSource::Mtp(used_probs)
                };
                (cands, src)
            }
        } else if use_suffix {
            let phats: Vec<f32> = sfx_plan.tokens.iter().map(|t| t.p_hat).collect();
            (
                Self::suffix_plan_to_candidates(&sfx_plan),
                Qwen4DraftSource::Suffix {
                    phats,
                    match_len: sfx_plan.match_len,
                },
            )
        } else {
            (Vec::new(), Qwen4DraftSource::Mtp(Vec::new()))
        };

        if cands.is_empty() {
            return Ok(Vec::new());
        }
        if self.rt.snapshot_spec_shadow(slot_id).is_err() {
            return Ok(Vec::new());
        }
        self.pending_spec = Some(PendingSpec {
            slot_id,
            start_pos: anchor_pos,
            draft_source: source,
            verified_tokens: Vec::new(),
            verify_elapsed_ms: None,
            shadow_captured: true,
        });
        Ok(cands)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Err(format!(
                "Qwen4ModelRunner finish_spec_verify invalid slot {slot_id}"
            ));
        }
        let Some(pending) = self.pending_spec.take() else {
            seq.seq_len = new_len;
            return Ok(());
        };
        if pending.slot_id != slot_id {
            return Err(format!(
                "Qwen4ModelRunner finish_spec_verify slot mismatch {} != {}",
                pending.slot_id, slot_id
            ));
        }
        let total_verified = pending.verified_tokens.len();
        let n_keep = new_len.saturating_sub(pending.start_pos);
        if n_keep > total_verified {
            return Err(format!(
                "Qwen4ModelRunner finish_spec_verify keep {n_keep} > verified {total_verified}"
            ));
        }

        self.rt.commit_spec_verify_keep(slot_id, n_keep)?;
        if self.rt.has_dflash2() {
            self.rt.dflash2_commit_accepted(slot_id, n_keep)?;
        }

        if let Some(ms) = pending.verify_elapsed_ms {
            self.draft_policy.observe_cost(total_verified, ms as f64);
        }
        let accepted_drafts = n_keep.saturating_sub(1);
        match pending.draft_source {
            Qwen4DraftSource::Suffix { phats, match_len } => {
                if !phats.is_empty() {
                    self.draft_policy
                        .observe_lookup(match_len, phats.len(), accepted_drafts);
                    self.suffix.record_verification_outcome(
                        &phats,
                        accepted_row,
                        pending.verify_elapsed_ms,
                    );
                }
            }
            Qwen4DraftSource::Mtp(probs) | Qwen4DraftSource::Dflash2(probs) => {
                if !probs.is_empty() {
                    self.draft_policy
                        .observe_chances(&probs, accepted_drafts.min(probs.len()));
                }
            }
            Qwen4DraftSource::HybridTail {
                neural_probs,
                tail_match_len,
                tail_k,
            } => {
                let nn_n = neural_probs.len();
                self.draft_policy
                    .observe_chances(&neural_probs, accepted_drafts.min(nn_n));
                if accepted_drafts >= nn_n && tail_k > 0 {
                    let tail_acc = accepted_drafts.saturating_sub(nn_n).min(tail_k);
                    self.draft_policy
                        .observe_lookup(tail_match_len, tail_k, tail_acc);
                }
            }
        }

        self.slots[slot_id].kv_tokens.truncate(new_len);
        self.slots[slot_id].qsa_valid_tokens.truncate(new_len);
        assert_eq!(self.rt.slot(slot_id).seq_len, new_len);
        assert_eq!(self.slots[slot_id].kv_tokens.len(), new_len);
        self.sync_single_slot_suffix(slot_id);
        seq.seq_len = new_len;
        Ok(())
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), tok_histories.len());
        assert_eq!(tokens.len(), seq_states.len());
        assert_eq!(logit_rows.len(), row_sampling.len());
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let prev_hits = self.rt.vcache.hits;
        let prev_misses = self.rt.vcache.misses;
        let prev_ple = self.rt.stats.ple_us;
        let prev_gdn = self.rt.stats.gdn_us;
        let prev_qsa = self.rt.stats.qsa_us;
        let prev_cpu_moe = self.rt.stats.moe_cpu_us;
        let prev_gpu_moe = self.rt.stats.moe_gpu_us;
        let prev_trunk = self.rt.stats.trunk_us;

        let slot_ids: Vec<usize> = seq_states.iter().map(|s| s.swa_ring_id).collect();
        let slot0 = slot_ids[0];
        let is_single_slot = slot_ids.iter().all(|&s| s == slot0)
            && positions.windows(2).all(|w| w[1] == w[0] + 1);

        if is_single_slot && tokens.len() == 1 && logit_rows == [0] {
            if slot0 >= self.slots.len() {
                return Err(format!("Qwen4ModelRunner invalid slot {slot0}"));
            }
            let pos0 = positions[0] as usize;
            if pos0 != self.rt.slot(slot0).seq_len {
                return Err(format!(
                    "Qwen4ModelRunner position mismatch on slot {slot0}: expected {}, got {pos0}",
                    self.rt.slot(slot0).seq_len
                ));
            }
            let inv_t = Self::inv_temp_for_sampling(row_sampling[0]);
            let t0 = Instant::now();
            let row = self
                .rt
                .forward_token_slot_compact(slot0, tokens[0], inv_t)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.draft_policy.observe_cost(1, elapsed_ms);
            self.record_slot_tokens(slot0, tokens);
            let out_row = self.compact_to_logit_row(row, 0, row_sampling[0])?;
            self.snapshot_step_metrics(
                prev_hits,
                prev_misses,
                prev_ple,
                prev_gdn,
                prev_qsa,
                prev_cpu_moe,
                prev_gpu_moe,
                prev_trunk,
            );
            return Ok(vec![out_row]);
        }

        if is_single_slot
            && logit_rows.len() > 1
            && logit_rows.len() == tokens.len()
            && tokens.len() <= DECODE_BATCH_MAX
            && logit_rows.iter().enumerate().all(|(i, &r)| r == i)
        {
            if slot0 >= self.slots.len() {
                return Err(format!("Qwen4ModelRunner invalid slot {slot0}"));
            }
            let pos0 = positions[0] as usize;
            if pos0 != self.rt.slot(slot0).seq_len {
                return Err(format!(
                    "Qwen4ModelRunner position mismatch on slot {slot0}: expected {}, got {pos0}",
                    self.rt.slot(slot0).seq_len
                ));
            }
            let inv_t = Self::inv_temp_for_sampling(row_sampling[0]);
            let t0 = Instant::now();
            let rows = self
                .rt
                .forward_chunk_spec_for_slot_compact(slot0, tokens, inv_t)?;
            let elapsed_us = t0.elapsed().as_micros() as u64;
            self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
            if let Some(ref mut p) = self.pending_spec {
                if p.slot_id == slot0 {
                    p.verified_tokens = tokens.to_vec();
                    p.verify_elapsed_ms = Some(elapsed_us as f32 / 1000.0);
                }
            }
            self.record_slot_tokens(slot0, tokens);
            let mut out = Vec::with_capacity(rows.len());
            for (i, row) in rows.into_iter().enumerate() {
                out.push(self.compact_to_logit_row(row, i, row_sampling[i])?);
            }
            self.snapshot_step_metrics(
                prev_hits,
                prev_misses,
                prev_ple,
                prev_gdn,
                prev_qsa,
                prev_cpu_moe,
                prev_gpu_moe,
                prev_trunk,
            );
            return Ok(out);
        }

        if !is_single_slot && self.is_contiguous_slot_segments(&slot_ids, positions) {
            self.suffix_sync_state = None;
            let mut inv_temps = vec![0.0f32; tokens.len()];
            for (&row_idx, &sp) in logit_rows.iter().zip(row_sampling.iter()) {
                if row_idx < inv_temps.len() {
                    inv_temps[row_idx] = Self::inv_temp_for_sampling(sp);
                }
            }
            let t0 = Instant::now();
            let rows = self
                .rt
                .forward_batch_slots_compact(&slot_ids, tokens, &inv_temps)?;
            let elapsed_us = t0.elapsed().as_micros() as u64;
            let elapsed_ms = elapsed_us as f64 / 1000.0;
            if let Some(ref mut batch) = self.pending_batch_spec {
                self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
                batch.verify_elapsed_ms = Some(elapsed_ms);
            } else if logit_rows.len() == tokens.len() {
                self.moe_cost.observe_window(tokens.len(), elapsed_ms);
                if let Some((bc, d_ms)) = self.pending_aborted_batch_draft.take() {
                    if bc == tokens.len() {
                        self.batch_bandits[bc.min(4)].observe(
                            true,
                            tokens.len(),
                            elapsed_ms + d_ms,
                        );
                    } else {
                        self.batch_bandits[tokens.len().min(4)].observe(
                            false,
                            tokens.len(),
                            elapsed_ms,
                        );
                    }
                } else {
                    self.batch_bandits[tokens.len().min(4)].observe(
                        false,
                        tokens.len(),
                        elapsed_ms,
                    );
                }
            } else {
                self.pending_aborted_batch_draft = None;
            }
            self.record_segment_tokens(&slot_ids, tokens);
            let mut out = Vec::with_capacity(logit_rows.len());
            for (&row_idx, &sp) in logit_rows.iter().zip(row_sampling.iter()) {
                out.push(self.compact_to_logit_row(rows[row_idx].clone(), row_idx, sp)?);
            }
            self.snapshot_step_metrics(
                prev_hits,
                prev_misses,
                prev_ple,
                prev_gdn,
                prev_qsa,
                prev_cpu_moe,
                prev_gpu_moe,
                prev_trunk,
            );
            return Ok(out);
        }

        let flat = self.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let vocab = self.rt.vocab_size;
        let mut out = Vec::with_capacity(logit_rows.len());
        for i in 0..logit_rows.len() {
            out.push(LogitRow::Full(flat[i * vocab..(i + 1) * vocab].to_vec()));
        }
        Ok(out)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        assert_eq!(tokens.len(), positions.len());
        assert_eq!(tokens.len(), tok_histories.len());
        assert_eq!(tokens.len(), seq_states.len());
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let prev_hits = self.rt.vcache.hits;
        let prev_misses = self.rt.vcache.misses;
        let prev_ple = self.rt.stats.ple_us;
        let prev_gdn = self.rt.stats.gdn_us;
        let prev_qsa = self.rt.stats.qsa_us;
        let prev_cpu_moe = self.rt.stats.moe_cpu_us;
        let prev_gpu_moe = self.rt.stats.moe_gpu_us;
        let prev_trunk = self.rt.stats.trunk_us;

        let slot_ids: Vec<usize> = seq_states.iter().map(|s| s.swa_ring_id).collect();
        let slot0 = slot_ids[0];
        let is_single_slot = slot_ids.iter().all(|&s| s == slot0)
            && positions.windows(2).all(|w| w[1] == w[0] + 1);

        let vocab = self.rt.vocab_size;
        let logits = if is_single_slot {
            if slot0 >= self.slots.len() {
                return Err(format!("Qwen4ModelRunner invalid slot {slot0}"));
            }
            let pos0 = positions[0] as usize;
            if pos0 != self.rt.slot(slot0).seq_len {
                return Err(format!(
                    "Qwen4ModelRunner position mismatch on slot {slot0}: expected {}, got {pos0}",
                    self.rt.slot(slot0).seq_len
                ));
            }
            let want_logits = !logit_rows.is_empty();
            let is_spec_multi_logit = want_logits && logit_rows.len() > 1;
            if is_spec_multi_logit {
                let contiguous_all = logit_rows.len() == tokens.len()
                    && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
                if !contiguous_all || tokens.len() > DECODE_BATCH_MAX {
                    return Err(format!(
                        "Qwen4ModelRunner spec verify expects logit_rows=0..m (m<={DECODE_BATCH_MAX}), got m={} logit_rows={logit_rows:?}",
                        tokens.len()
                    ));
                }
                let t0 = Instant::now();
                let lg = self.rt.forward_chunk_spec_for_slot(slot0, tokens)?;
                let elapsed_us = t0.elapsed().as_micros() as u64;
                self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
                if let Some(ref mut p) = self.pending_spec {
                    if p.slot_id == slot0 {
                        p.verified_tokens = tokens.to_vec();
                        p.verify_elapsed_ms = Some(elapsed_us as f32 / 1000.0);
                    }
                }
                self.record_slot_tokens(slot0, tokens);
                lg
            } else if tokens.len() == 1 {
                let t0 = Instant::now();
                let lg = self.rt.forward_token_slot(slot0, tokens[0])?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.draft_policy.observe_cost(1, elapsed_ms);
                self.record_slot_tokens(slot0, tokens);
                if want_logits {
                    lg
                } else {
                    Vec::new()
                }
            } else {
                if want_logits && (logit_rows.len() != 1 || logit_rows[0] != tokens.len() - 1) {
                    return Err(format!(
                        "Qwen4ModelRunner single-slot chunk expects logit_rows=[last], got {logit_rows:?}"
                    ));
                }
                self.prefill_single_slot_chunk(slot0, tokens, want_logits)?
            }
        } else {
            self.suffix_sync_state = None;
            if self.is_contiguous_slot_segments(&slot_ids, positions) {
                let t0 = Instant::now();
                let all_lg = self.rt.forward_batch_slots(&slot_ids, tokens)?;
                let elapsed_us = t0.elapsed().as_micros() as u64;
                let elapsed_ms = elapsed_us as f64 / 1000.0;
                if let Some(ref mut batch) = self.pending_batch_spec {
                    self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
                    batch.verify_elapsed_ms = Some(elapsed_ms);
                } else if logit_rows.len() == tokens.len() {
                    self.moe_cost.observe_window(tokens.len(), elapsed_ms);
                    if let Some((bc, d_ms)) = self.pending_aborted_batch_draft.take() {
                        if bc == tokens.len() {
                            self.batch_bandits[bc.min(4)].observe(
                                true,
                                tokens.len(),
                                elapsed_ms + d_ms,
                            );
                        } else {
                            self.batch_bandits[tokens.len().min(4)].observe(
                                false,
                                tokens.len(),
                                elapsed_ms,
                            );
                        }
                    } else {
                        self.batch_bandits[tokens.len().min(4)].observe(
                            false,
                            tokens.len(),
                            elapsed_ms,
                        );
                    }
                } else {
                    self.pending_aborted_batch_draft = None;
                }
                self.record_segment_tokens(&slot_ids, tokens);
                let mut out = Vec::with_capacity(logit_rows.len() * vocab);
                for &row in logit_rows {
                    out.extend_from_slice(&all_lg[row * vocab..(row + 1) * vocab]);
                }
                out
            } else {
                let mut expected_pos: Vec<usize> = (0..self.slots.len())
                    .map(|s| self.rt.slot(s).seq_len)
                    .collect();
                for (&sid, &pos) in slot_ids.iter().zip(positions.iter()) {
                    if sid >= self.slots.len() {
                        return Err(format!("Qwen4ModelRunner invalid slot {sid}"));
                    }
                    if pos < 0 || pos as usize != expected_pos[sid] {
                        return Err(format!(
                            "Qwen4ModelRunner position mismatch on slot {sid}: expected {}, got {pos}",
                            expected_pos[sid]
                        ));
                    }
                    expected_pos[sid] += 1;
                }

                let t0 = Instant::now();
                let mut runs: Vec<(usize, usize, usize)> = Vec::new();
                let mut i = 0usize;
                while i < tokens.len() {
                    let sid = slot_ids[i];
                    let start = i;
                    i += 1;
                    while i < tokens.len()
                        && slot_ids[i] == sid
                        && positions[i] == positions[i - 1] + 1
                    {
                        i += 1;
                    }
                    runs.push((sid, start, i));
                }

                let mut single_runs: Vec<(usize, usize, i32)> = Vec::new();
                let mut multi_runs: Vec<(usize, usize, usize)> = Vec::new();
                for (sid, start, end) in runs {
                    if end - start == 1
                        && !single_runs.iter().any(|&(s, _, _)| s == sid)
                        && !multi_runs.iter().any(|&(s, _, _)| s == sid)
                    {
                        single_runs.push((sid, start, tokens[start]));
                    } else {
                        multi_runs.push((sid, start, end));
                    }
                }

                let mut row_logits: Vec<(usize, Vec<f32>)> = Vec::with_capacity(logit_rows.len());
                for chunk in single_runs.chunks(DECODE_BATCH_MAX) {
                    let c_sids: Vec<usize> = chunk.iter().map(|&(s, _, _)| s).collect();
                    let c_toks: Vec<i32> = chunk.iter().map(|&(_, _, t)| t).collect();
                    let lg = self.rt.forward_batch_slots(&c_sids, &c_toks)?;
                    for (ci, &(sid, bi, tok)) in chunk.iter().enumerate() {
                        self.record_slot_tokens(sid, &[tok]);
                        if logit_rows.contains(&bi) {
                            row_logits.push((bi, lg[ci * vocab..(ci + 1) * vocab].to_vec()));
                        }
                    }
                }
                for (sid, start, end) in multi_runs {
                    let slice = &tokens[start..end];
                    let run_rows: Vec<usize> = logit_rows
                        .iter()
                        .copied()
                        .filter(|&r| r >= start && r < end)
                        .collect();
                    if slice.len() == 1 {
                        let out = self.rt.forward_token_slot(sid, slice[0])?;
                        self.record_slot_tokens(sid, slice);
                        if !run_rows.is_empty() {
                            row_logits.push((start, out));
                        }
                    } else if run_rows.len() > 1 || run_rows.iter().any(|&r| r != end - 1) {
                        if slice.len() <= DECODE_BATCH_MAX {
                            let lg = self.rt.forward_chunk_spec_for_slot(sid, slice)?;
                            self.record_slot_tokens(sid, slice);
                            for r in run_rows {
                                let rel = r - start;
                                row_logits
                                    .push((r, lg[rel * vocab..(rel + 1) * vocab].to_vec()));
                            }
                        } else {
                            for (off, &tok) in slice.iter().enumerate() {
                                let bi = start + off;
                                let out = self.rt.forward_token_slot(sid, tok)?;
                                self.record_slot_tokens(sid, &[tok]);
                                if run_rows.contains(&bi) {
                                    row_logits.push((bi, out));
                                }
                            }
                        }
                    } else {
                        let want_lg = !run_rows.is_empty();
                        let lg = self.prefill_single_slot_chunk(sid, slice, want_lg)?;
                        if want_lg {
                            row_logits.push((end - 1, lg));
                        }
                    }
                }
                let elapsed_us = t0.elapsed().as_micros() as u64;
                if let Some(ref mut batch) = self.pending_batch_spec {
                    self.spec_verify_us = self.spec_verify_us.saturating_add(elapsed_us);
                    batch.verify_elapsed_ms = Some(elapsed_us as f64 / 1000.0);
                }

                let mut out = Vec::with_capacity(logit_rows.len() * vocab);
                for &row in logit_rows {
                    let (_, vec) = row_logits
                        .iter()
                        .find(|&&(bi, _)| bi == row)
                        .ok_or_else(|| {
                            format!("Qwen4ModelRunner missing logit row {row} in mixed batch")
                        })?;
                    out.extend_from_slice(vec);
                }
                out
            }
        };

        self.snapshot_step_metrics(
            prev_hits,
            prev_misses,
            prev_ple,
            prev_gdn,
            prev_qsa,
            prev_cpu_moe,
            prev_gpu_moe,
            prev_trunk,
        );

        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for Qwen4ModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Dsv41
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        let t = self.rt.phase_telemetry();
        let r4 = self.rt.cpu_moe.r4_stats();
        let total_vc = t.vcache_hits.saturating_add(t.vcache_misses);
        let vc_ratio = if total_vc > 0 {
            t.vcache_hits as f64 / total_vc as f64
        } else {
            0.0
        };
        PhaseTelemetryData {
            engine: EngineKind::Dsv41,
            prefill_tokens: t.prefill_tokens,
            decode_tokens: t.decode_tokens,
            steps: self.steps_total,
            gpu_trunk_us: t.trunk_us,
            cpu_moe_us: t.moe_cpu_us,
            pcie_dma_us: t.pcie_dma_us,
            kv_attn_us: t.gdn_us.saturating_add(t.qsa_us),
            engram_us: t.ple_us,
            spec_draft_us: t.mtp_us.saturating_add(self.suffix_draft_us),
            spec_verify_us: self.spec_verify_us,
            dfly2_us: 0,
            other_us: 0,
            vcache_hits: t.vcache_hits,
            vcache_misses: t.vcache_misses,
            vram_bytes_moved: 0,
            ddr4_bytes_moved: r4.arena_bytes as u64,
            pcie_bytes_moved: 0,
            optane_dax_bytes_moved: 0,
            r4_hits: r4.repacked_experts as u64,
            r4_misses: 0,
            r4_cold_bypasses: 0,
            r4_evictions: 0,
            vcache_hit_ratio: sanitize_ratio(vc_ratio),
            r4_hit_ratio: if r4.repacked_experts > 0 { 1.0 } else { 0.0 },
            gddr6_roofline_util: 0.0,
            ddr4_roofline_util: 0.0,
            pcie_roofline_util: 0.0,
            optane_dax_roofline_util: 0.0,
        }
    }
}
