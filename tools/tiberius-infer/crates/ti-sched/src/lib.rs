use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use ti_kv::SeqKvState;

pub const SUFFIX_RING_CAP: usize = 262_144;
pub const SUFFIX_HASH_BUCKETS: usize = 65_536;
pub const SUFFIX_MAX_DRAFT: usize = 8;
pub const SUFFIX_MAX_CHAIN_STEPS: usize = 32;
pub const SUFFIX_MAX_MATCH_LEN: usize = 32;
pub const VERIFY_COST_MAX_M: usize = 8;
pub const BATCHED_SPEC_MAX_PER_REQ_K: usize = 3;
pub const COMPACT_LOGITS_DEFAULT_CAP: usize = 4096;
pub const COMPACT_LOGITS_WITH_Z_MARGIN_SCALE: f32 = 12.0;
pub const DEFAULT_THINK_WRAP_FRAC: f32 = 0.80;
pub const THINK_WRAP_MIN_MAX_TOKENS: usize = 2048;
pub const THINK_WRAP_LARGE_CAP_THRESHOLD: usize = 4096;
pub const THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS: usize = 1536;
pub const THINK_WRAP_MAX_RESERVE_TOKENS: usize = 4096;
pub const THINK_LOOP_MIN_SPAN: usize = 8;
pub const THINK_LOOP_MAX_SPAN: usize = 64;
pub const THINK_LOOP_REPEAT_THRESHOLD: usize = 5;
const THINK_LOOP_TAIL_CAP: usize = THINK_LOOP_MAX_SPAN * THINK_LOOP_REPEAT_THRESHOLD * 2;
pub const THINK_PASSAGE_NGRAM: usize = 16;
pub const THINK_PASSAGE_WINDOW: usize = 2000;
pub const THINK_PASSAGE_HISTORY_CAP: usize = 8192;
pub const THINK_PASSAGE_CHECK_STRIDE: usize = 256;
pub const THINK_PASSAGE_MIN_OCCURRENCES: usize = 3;
pub const THINK_PASSAGE_COVERAGE_THRESHOLD: f32 = 0.30;
pub const THINK_SINGLE_TOK_RUN_THRESHOLD: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct ThinkGuardConfig {
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub wrap_tokens: Vec<i32>,
    pub wrap_frac: f32,
    pub enable_loop_break: bool,
}

impl ThinkGuardConfig {
    pub fn think_budget_for_max_tokens(&self, max_tokens: usize) -> Option<usize> {
        if !self.wrap_frac.is_finite() || self.wrap_frac <= 0.0 {
            return None;
        }
        if max_tokens < THINK_WRAP_MIN_MAX_TOKENS || self.wrap_tokens.is_empty() {
            return None;
        }
        let frac = self.wrap_frac.clamp(0.05, 0.98) as f64;
        let reserve_from_frac = ((max_tokens as f64) * (1.0 - frac)).ceil() as usize;
        let floor_reserve = if max_tokens >= THINK_WRAP_LARGE_CAP_THRESHOLD {
            THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS
        } else {
            0
        };
        let min_reserve = self.wrap_tokens.len().saturating_add(16).max(floor_reserve);
        let reserve = reserve_from_frac
            .min(THINK_WRAP_MAX_RESERVE_TOKENS)
            .max(min_reserve);
        if reserve >= max_tokens {
            return None;
        }
        Some(max_tokens - reserve)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkGuardTrigger {
    LoopBroken,
    SoftClosed,
}

pub fn detect_think_repetition_loop(tokens: &[i32]) -> Option<usize> {
    let n = tokens.len();
    let min_total = THINK_LOOP_MIN_SPAN * THINK_LOOP_REPEAT_THRESHOLD;
    if n < min_total {
        return None;
    }
    let max_span = THINK_LOOP_MAX_SPAN.min(n / THINK_LOOP_REPEAT_THRESHOLD);
    for span in THINK_LOOP_MIN_SPAN..=max_span {
        let total = span * THINK_LOOP_REPEAT_THRESHOLD;
        let base = n - total;
        let pat = &tokens[n - span..n];
        let mut all_match = true;
        for r in 0..(THINK_LOOP_REPEAT_THRESHOLD - 1) {
            if &tokens[base + r * span..base + (r + 1) * span] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(span);
        }
    }
    None
}

#[inline]
fn hash_token_ngram(slice: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in slice {
        for b in tok.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub fn detect_think_passage_loop(tokens: &[i32]) -> Option<f32> {
    let n = tokens.len();
    if n >= THINK_SINGLE_TOK_RUN_THRESHOLD {
        let last = tokens[n - 1];
        if tokens[n - THINK_SINGLE_TOK_RUN_THRESHOLD..n]
            .iter()
            .all(|&t| t == last)
        {
            return Some(1.0);
        }
    }
    if n < THINK_PASSAGE_WINDOW || n < THINK_PASSAGE_NGRAM {
        return None;
    }
    let n_grams = n - THINK_PASSAGE_NGRAM + 1;
    let mut hashes = Vec::with_capacity(n_grams);
    for i in 0..n_grams {
        hashes.push(hash_token_ngram(&tokens[i..i + THINK_PASSAGE_NGRAM]));
    }
    let mut sorted = hashes.clone();
    sorted.sort_unstable();
    let mut repeated = Vec::new();
    let mut i = 0usize;
    while i < sorted.len() {
        let h = sorted[i];
        let mut j = i + 1;
        while j < sorted.len() && sorted[j] == h {
            j += 1;
        }
        if j - i >= THINK_PASSAGE_MIN_OCCURRENCES {
            repeated.push(h);
        }
        i = j;
    }
    if repeated.is_empty() {
        return None;
    }
    let start = n.saturating_sub(THINK_PASSAGE_WINDOW);
    let mut mark_until = start;
    let mut covered = 0usize;
    for pos in start..n_grams {
        if repeated.binary_search(&hashes[pos]).is_ok() {
            let span_end = (pos + THINK_PASSAGE_NGRAM).min(n);
            let add_from = pos.max(mark_until);
            if span_end > add_from {
                covered += span_end - add_from;
                mark_until = span_end;
            }
        }
    }
    let window_len = n - start;
    let cov = (covered as f32) / (window_len as f32);
    if cov >= THINK_PASSAGE_COVERAGE_THRESHOLD {
        Some(cov)
    } else {
        None
    }
}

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

#[inline]
pub fn probs_entropy_nats(probs: &[(usize, f64)]) -> f32 {
    let mut h = 0.0f64;
    for &(_, p) in probs {
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    if h.is_finite() && h >= 0.0 {
        h as f32
    } else {
        0.0
    }
}

pub fn compute_target_probs_compact(
    compact: &[(usize, f32)],
    params: &SamplingParams,
) -> Vec<(usize, f64)> {
    compute_target_probs_compact_with_z(compact, params, 0.0)
}

pub fn compact_row_covers_top_p(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> bool {
    if compact.is_empty() {
        return false;
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        return true;
    }
    if params.top_k > 1 {
        return compact.len() >= params.top_k;
    }
    if !sum_exp_all.is_finite() || sum_exp_all <= 0.0 {
        return false;
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut max_l = compact[0].1;
    for &(_, lg) in &compact[1..] {
        if lg > max_l {
            max_l = lg;
        }
    }
    if !max_l.is_finite() {
        return false;
    }
    let mut kept_sum = 0.0f64;
    for &(_, lg) in compact {
        kept_sum += (((lg - max_l) * inv_t) as f64).exp();
    }
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    if top_p >= 0.9999 {
        kept_sum >= 0.9999 * sum_exp_all
    } else {
        kept_sum >= (top_p + 1e-4).min(1.0) * sum_exp_all
    }
}

pub fn compute_target_probs_compact_with_z(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
) -> Vec<(usize, f64)> {
    if compact.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = compact.to_vec();
    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let cutoff = max_l - 25.0 / inv_t;
    if params.top_k == 0 {
        candidates.retain(|&(_, v)| v >= cutoff);
        if candidates.is_empty() {
            candidates.push(compact[0]);
        }
    }
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return vec![(candidates[0].0, 1.0)];
    }
    let denom = if params.top_k == 0 && sum_exp_all.is_finite() && sum_exp_all > psum {
        sum_exp_all
    } else {
        psum
    };
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / denom;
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

pub fn sample_token_compact_with_entropy(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, f32) {
    sample_token_compact_with_entropy_and_z(compact, params, 0.0, rng_state)
}

pub fn sample_token_compact_with_entropy_and_z(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    sum_exp_all: f64,
    rng_state: &mut u64,
) -> (i32, f32) {
    if compact.is_empty() {
        return (0, 0.0);
    }
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best_i = compact[0].0;
        let mut best_v = compact[0].1;
        for &(i, v) in &compact[1..] {
            if v > best_v || (v == best_v && i < best_i) {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as i32, -1.0);
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = compact.to_vec();
    if params.top_k > 0 && params.top_k < candidates.len() {
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = candidates[0].1;
    let cutoff = max_l - 25.0 / inv_t;
    if params.top_k == 0 {
        candidates.retain(|&(_, v)| v >= cutoff);
        if candidates.is_empty() {
            candidates.push(compact[0]);
        }
    }
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return (candidates[0].0 as i32, 0.0);
    }
    let denom = if params.top_k == 0 && sum_exp_all.is_finite() && sum_exp_all > psum {
        sum_exp_all
    } else {
        psum
    };
    let top_p = params.top_p.clamp(1e-6, 1.0) as f64;
    let mut cum = 0.0f64;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p / denom;
        if cum >= top_p {
            keep = idx + 1;
            break;
        }
    }
    let mut sub_sum = 0.0f64;
    let mut sum_p_ln_p = 0.0f64;
    for &(_, p) in &probs[..keep] {
        sub_sum += p;
        if p > 1e-30 {
            sum_p_ln_p += p * p.ln();
        }
    }
    let ent = if sub_sum > 0.0 {
        let h = sub_sum.ln() - sum_p_ln_p / sub_sum;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * sub_sum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p;
        if acc >= u {
            return (id as i32, ent);
        }
    }
    (probs[keep - 1].0 as i32, ent)
}

pub fn sample_token_compact(
    compact: &[(usize, f32)],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> i32 {
    sample_token_compact_with_entropy(compact, params, rng_state).0
}

pub fn sample_token_with_entropy(
    logits: &[f32],
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (i32, f32) {
    if logits.is_empty() {
        return (0, 0.0);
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
        return (best_i as i32, -1.0);
    }

    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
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
    let mut probs = Vec::with_capacity(candidates.len());
    let mut psum = 0.0f64;
    for &(id, lg) in &candidates {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((id, p));
        psum += p;
    }
    if psum <= 0.0 {
        return (candidates[0].0 as i32, 0.0);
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
    let mut sub_sum = 0.0f64;
    let mut sum_p_ln_p = 0.0f64;
    for &(_, p) in &probs[..keep] {
        sub_sum += p;
        if p > 1e-30 {
            sum_p_ln_p += p * p.ln();
        }
    }
    let ent = if sub_sum > 0.0 {
        let h = sub_sum.ln() - sum_p_ln_p / sub_sum;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    } else {
        0.0
    };
    let u = ((next_u64(rng_state) >> 11) as f64) / ((1u64 << 53) as f64) * sub_sum;
    let mut acc = 0.0f64;
    for &(id, p) in &probs[..keep] {
        acc += p;
        if acc >= u {
            return (id as i32, ent);
        }
    }
    (probs[keep - 1].0 as i32, ent)
}

pub fn sample_token(logits: &[f32], params: &SamplingParams, rng_state: &mut u64) -> i32 {
    sample_token_with_entropy(logits, params, rng_state).0
}

#[derive(Clone, Debug)]
pub struct DraftCandidate {
    pub token_id: i32,
    pub q_dist: Vec<(i32, f32)>,
}

pub fn compute_target_probs(logits: &[f32], params: &SamplingParams) -> Vec<(usize, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut candidates: Vec<(usize, f32)> = if params.top_k > 0 && params.top_k < logits.len() {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.select_nth_unstable_by(params.top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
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

pub fn specinfer_verify_step_probs(
    p_vec: &[(usize, f64)],
    draft: &DraftCandidate,
    rng_state: &mut u64,
) -> (bool, i32) {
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
    let mut rem: Vec<(usize, f64)> = Vec::with_capacity(p_vec.len());
    let mut rsum = 0.0f64;
    for &(id, p) in p_vec {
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
    let fallback = rem.last().map(|&(id, _)| id as i32).unwrap_or(p_vec[0].0 as i32);
    (false, fallback)
}

pub fn specinfer_verify_step(
    target_logits: &[f32],
    draft: &DraftCandidate,
    params: &SamplingParams,
    rng_state: &mut u64,
) -> (bool, i32) {
    let p_vec = compute_target_probs(target_logits, params);
    specinfer_verify_step_probs(&p_vec, draft, rng_state)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixMatch {
    pub tokens: [i32; SUFFIX_MAX_DRAFT],
    pub len: usize,
    pub match_len: usize,
}

impl SuffixMatch {
    pub fn to_draft_candidates(&self) -> Vec<DraftCandidate> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let tok = self.tokens[i];
            out.push(DraftCandidate {
                token_id: tok,
                q_dist: vec![(tok, 1.0)],
            });
        }
        out
    }
}

#[inline]
fn suffix_hash_3gram(a: i32, b: i32, c: i32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) & (SUFFIX_HASH_BUCKETS - 1)
}

pub struct SuffixDrafter {
    tokens: Vec<i32>,
    prev: Vec<u32>,
    buckets: Vec<u32>,
    ring_cap: usize,
    synced_total_len: usize,
    accept_ema: f32,
    samples: u32,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new(SUFFIX_RING_CAP)
    }
}

impl SuffixDrafter {
    pub fn new(ring_cap: usize) -> Self {
        let cap = ring_cap.clamp(64, SUFFIX_RING_CAP);
        Self {
            tokens: Vec::new(),
            prev: Vec::new(),
            buckets: vec![u32::MAX; SUFFIX_HASH_BUCKETS],
            ring_cap: cap,
            synced_total_len: 0,
            accept_ema: 0.78,
            samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.buckets.fill(u32::MAX);
        self.synced_total_len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn accept_ema(&self) -> f32 {
        self.accept_ema
    }

    #[inline]
    pub fn samples(&self) -> u32 {
        self.samples
    }

    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted.min(drafted) as f32) / (drafted as f32);
        let alpha = if self.samples < 8 { 0.30 } else { 0.15 };
        self.accept_ema = (1.0 - alpha) * self.accept_ema + alpha * rate;
        self.samples = self.samples.saturating_add(1);
    }

    #[inline]
    pub fn estimated_accept_prob(&self, match_len: usize) -> f32 {
        let bonus = ((match_len.saturating_sub(3)) as f32 * 0.03).min(0.14);
        (self.accept_ema + bonus).clamp(0.10, 0.97)
    }

    fn compact_tail(&mut self) {
        let keep = self.ring_cap / 2;
        if self.tokens.len() <= keep {
            return;
        }
        let drop_n = self.tokens.len() - keep;
        self.tokens.drain(0..drop_n);
        self.prev.clear();
        self.prev.resize(self.tokens.len(), u32::MAX);
        self.buckets.fill(u32::MAX);
        for pos in 2..self.tokens.len() {
            let h = suffix_hash_3gram(
                self.tokens[pos - 2],
                self.tokens[pos - 1],
                self.tokens[pos],
            );
            self.prev[pos] = self.buckets[h];
            self.buckets[h] = pos as u32;
        }
    }

    pub fn push_token(&mut self, tok: i32) {
        if self.tokens.len() >= self.ring_cap {
            self.compact_tail();
        }
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= 2 {
            let h = suffix_hash_3gram(self.tokens[pos - 2], self.tokens[pos - 1], tok);
            let old = self.buckets[h];
            self.prev.push(old);
            self.buckets[h] = pos as u32;
        } else {
            self.prev.push(u32::MAX);
        }
    }

    pub fn extend_tokens(&mut self, toks: &[i32]) {
        if toks.len() > self.ring_cap {
            self.reset();
            let start = toks.len() - self.ring_cap;
            for &t in &toks[start..] {
                self.push_token(t);
            }
            return;
        }
        for &t in toks {
            self.push_token(t);
        }
    }

    pub fn sync_from_slice(&mut self, history: &[i32]) {
        let hlen = history.len();
        let tail_matches = self.synced_total_len > 0
            && hlen >= self.synced_total_len
            && hlen - self.synced_total_len <= 64
            && !self.tokens.is_empty()
            && self.tokens[self.tokens.len() - 1] == history[self.synced_total_len - 1]
            && (self.synced_total_len < 2
                || self.tokens.len() < 2
                || self.tokens[self.tokens.len() - 2] == history[self.synced_total_len - 2])
            && (self.synced_total_len != self.tokens.len() || self.tokens[0] == history[0]);
        if tail_matches {
            for &t in &history[self.synced_total_len..] {
                self.push_token(t);
            }
            self.synced_total_len = hlen;
            return;
        }
        self.reset();
        self.extend_tokens(history);
        self.synced_total_len = hlen;
    }

    pub fn sync_with_anchor(&mut self, history: &[i32], anchor_tok: i32) {
        self.sync_from_slice(history);
        self.push_token(anchor_tok);
        self.synced_total_len = history.len().saturating_add(1);
    }

    pub fn draft(&self, max_k: usize, min_match_len: usize) -> Option<SuffixMatch> {
        let n = self.tokens.len();
        let k_cap = max_k.min(SUFFIX_MAX_DRAFT);
        let req_match = min_match_len.max(3);
        if k_cap == 0 || n < req_match + 1 {
            return None;
        }
        let tail = n - 1;
        let h = suffix_hash_3gram(self.tokens[tail - 2], self.tokens[tail - 1], self.tokens[tail]);
        let mut cur = self.buckets[h];
        if cur as usize == tail {
            cur = self.prev[tail];
        }
        let mut best_pos: Option<usize> = None;
        let mut best_mlen = 0usize;
        let mut steps = 0usize;
        while cur != u32::MAX && steps < SUFFIX_MAX_CHAIN_STEPS {
            let p = cur as usize;
            cur = self.prev[p];
            steps += 1;
            if p >= tail || p < 2 {
                continue;
            }
            if self.tokens[p] != self.tokens[tail]
                || self.tokens[p - 1] != self.tokens[tail - 1]
                || self.tokens[p - 2] != self.tokens[tail - 2]
            {
                continue;
            }
            let max_back = p.min(SUFFIX_MAX_MATCH_LEN - 1);
            let mut mlen = 3usize;
            while mlen <= max_back && self.tokens[p - mlen] == self.tokens[tail - mlen] {
                mlen += 1;
            }
            if mlen >= req_match && mlen > best_mlen {
                best_mlen = mlen;
                best_pos = Some(p);
                if best_mlen >= SUFFIX_MAX_MATCH_LEN {
                    break;
                }
            }
        }
        let p = best_pos?;
        let avail = (tail - p).min(k_cap);
        if avail == 0 {
            return None;
        }
        let mut out = [0i32; SUFFIX_MAX_DRAFT];
        for i in 0..avail {
            out[i] = self.tokens[p + 1 + i];
        }
        Some(SuffixMatch {
            tokens: out,
            len: avail,
            match_len: best_mlen,
        })
    }
}

#[derive(Clone, Debug)]
pub struct LiveVerifyCostTracker {
    pub ema_ms: [f32; VERIFY_COST_MAX_M + 1],
    pub samples: [u32; VERIFY_COST_MAX_M + 1],
    pub prior_ratios: [f32; VERIFY_COST_MAX_M + 1],
    pub draft_ms_ema: f32,
    pub draft_samples: u32,
}

impl LiveVerifyCostTracker {
    pub fn new(t1_prior_ms: f32, prior_ratios: [f32; VERIFY_COST_MAX_M + 1], draft_prior_ms: f32) -> Self {
        let t1 = if t1_prior_ms.is_finite() && t1_prior_ms > 0.1 {
            t1_prior_ms
        } else {
            33.5
        };
        let mut ema_ms = [0.0f32; VERIFY_COST_MAX_M + 1];
        for m in 1..=VERIFY_COST_MAX_M {
            let r = if prior_ratios[m].is_finite() && prior_ratios[m] >= 1.0 {
                prior_ratios[m]
            } else {
                1.0 + 0.28 * ((m - 1) as f32)
            };
            ema_ms[m] = t1 * r;
        }
        let draft_ms = if draft_prior_ms.is_finite() && draft_prior_ms >= 0.0 {
            draft_prior_ms
        } else {
            3.0
        };
        Self {
            ema_ms,
            samples: [0; VERIFY_COST_MAX_M + 1],
            prior_ratios,
            draft_ms_ema: draft_ms,
            draft_samples: 0,
        }
    }

    pub fn observe_verify_ms(&mut self, m: usize, elapsed_ms: f32) {
        if m == 0 || m > VERIFY_COST_MAX_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.05 {
            return;
        }
        let base_t1 = if self.samples[1] > 0 {
            self.ema_ms[1]
        } else {
            self.ema_ms[1].max(1.0)
        };
        let expected = base_t1 * self.prior_ratios[m].max(1.0);
        let guarded = if self.samples[m] >= 2 {
            elapsed_ms.clamp(expected * 0.45, expected * 2.50)
        } else {
            elapsed_ms.clamp(0.2, expected * 4.0)
        };
        if self.samples[m] == 0 {
            self.ema_ms[m] = guarded;
            if m == 1 {
                for k in 2..=VERIFY_COST_MAX_M {
                    if self.samples[k] == 0 {
                        self.ema_ms[k] = guarded * self.prior_ratios[k].max(1.0);
                    }
                }
            }
        } else {
            let alpha = if self.samples[m] < 6 { 0.30 } else { 0.15 };
            self.ema_ms[m] = (1.0 - alpha) * self.ema_ms[m] + alpha * guarded;
        }
        self.samples[m] = self.samples[m].saturating_add(1);
    }

    pub fn observe_draft_ms(&mut self, elapsed_ms: f32) {
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return;
        }
        let clamped = elapsed_ms.clamp(0.0, 50.0);
        if self.draft_samples == 0 {
            self.draft_ms_ema = clamped;
        } else {
            let alpha = if self.draft_samples < 8 { 0.25 } else { 0.12 };
            self.draft_ms_ema = (1.0 - alpha) * self.draft_ms_ema + alpha * clamped;
        }
        self.draft_samples = self.draft_samples.saturating_add(1);
    }

    #[inline]
    pub fn cost_ms(&self, m: usize) -> f32 {
        let mc = m.clamp(1, VERIFY_COST_MAX_M);
        let mut c = if self.samples[mc] >= 2 {
            self.ema_ms[mc]
        } else {
            self.ema_ms[1] * self.prior_ratios[mc].max(1.0)
        };
        if mc > 1 {
            let prev = self.cost_ms(mc - 1);
            c = c.max(prev * 1.02);
        }
        c.max(0.1)
    }

    #[inline]
    pub fn expected_tokens(confs: &[f32], cal: f32, k: usize) -> f32 {
        let kc = k.min(confs.len());
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for &raw in &confs[..kc] {
            let p = if raw.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
        }
        etok
    }

    pub fn choose_post_draft_k(&self, confs: &[f32], cal: f32) -> usize {
        self.choose_post_draft_k_with_draft_ms(confs, cal, 0.0, 0.0)
    }

    pub fn choose_post_draft_k_with_draft_ms(
        &self,
        confs: &[f32],
        cal: f32,
        draft_ms: f32,
        sunk_ms: f32,
    ) -> usize {
        let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
        let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
            draft_ms
        } else {
            0.0
        };
        let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
            sunk_ms
        } else {
            0.0
        };
        let mut best_k = 0usize;
        let mut best_rate = 1.0f32 / (self.cost_ms(1) + s_ms);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for k in 1..=k_max {
            let raw = confs[k - 1];
            let p = if raw.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
            let rate = etok / (self.cost_ms(1 + k) + d_ms);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub fn choose_post_draft_k_per_pos_with_draft_ms(
        &self,
        confs: &[f32],
        cals: &[f32],
        draft_ms: f32,
        sunk_ms: f32,
    ) -> usize {
        let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
        let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
            draft_ms
        } else {
            0.0
        };
        let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
            sunk_ms
        } else {
            0.0
        };
        let fallback_cal = cals.last().copied().unwrap_or(1.0);
        let mut best_k = 0usize;
        let mut best_rate = 1.0f32 / (self.cost_ms(1) + s_ms);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for k in 1..=k_max {
            let raw = confs[k - 1];
            let cal = cals.get(k - 1).copied().unwrap_or(fallback_cal);
            let p = if raw.is_finite() && cal.is_finite() {
                (raw * cal).clamp(0.0, 0.99)
            } else {
                0.0
            };
            surv *= p;
            etok += surv;
            let rate = etok / (self.cost_ms(1 + k) + d_ms);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }

    pub fn should_draft_pre_check(
        &self,
        expected_p: f32,
        k: usize,
        include_draft_cost: bool,
    ) -> bool {
        let kc = k.min(VERIFY_COST_MAX_M - 1);
        if kc == 0 || !expected_p.is_finite() {
            return false;
        }
        let p = expected_p.clamp(0.0, 0.99);
        let mut surv = 1.0f32;
        let mut etok = 1.0f32;
        for _ in 0..kc {
            surv *= p;
            etok += surv;
        }
        let t1 = self.cost_ms(1);
        let draft_c = if include_draft_cost {
            self.draft_ms_ema
        } else {
            0.0
        };
        let tk = self.cost_ms(1 + kc) + draft_c;
        (etok / tk) > (1.0 / t1)
    }

    #[inline]
    pub fn j1_break_even_prob(&self, include_draft_cost: bool) -> f32 {
        let t1 = self.cost_ms(1);
        let extra = if include_draft_cost {
            self.draft_ms_ema
        } else {
            0.0
        };
        let t2 = self.cost_ms(2) + extra;
        ((t2 / t1) - 1.0).clamp(0.05, 0.98)
    }

    #[inline]
    pub fn batched_k1_min_accept(&self, batch_c: usize, per_req_draft_ms: f32) -> f32 {
        let c = batch_c.clamp(2, 4);
        let max_m = (2 * c).min(VERIFY_COST_MAX_M);
        let span = max_m.saturating_sub(c).max(1) as f32;
        let tc = self.cost_ms(c);
        let t_hi = self.cost_ms(max_m);
        let base_per_tok = (tc / (c as f32)).max(0.1);
        let marginal_per_tok = (t_hi - tc).max(0.0) / span;
        let draft_frac = if per_req_draft_ms.is_finite() && per_req_draft_ms > 0.0 {
            per_req_draft_ms / base_per_tok
        } else {
            0.0
        };
        (marginal_per_tok / base_per_tok + draft_frac + 0.03).clamp(0.35, 0.96)
    }

    #[inline]
    pub fn batched_k1_marginal_min_accept(&self, batch_c: usize, cur_m: usize) -> f32 {
        let c = batch_c.clamp(2, 4);
        let m0 = cur_m.clamp(c, VERIFY_COST_MAX_M - 1);
        let tc = self.cost_ms(c);
        let base_per_tok = (tc / (c as f32)).max(0.1);
        let marginal = (self.cost_ms(m0 + 1) - self.cost_ms(m0)).max(0.0);
        (marginal / base_per_tok + 0.02).clamp(0.35, 0.90)
    }
}

#[derive(Clone, Debug)]
pub struct TargetEntropyGate {
    pub ema_entropy: f32,
    pub ema_accept: f32,
    pub high_entropy_thr: f32,
    pub low_entropy_thr: f32,
    pub cooldown_rem: u32,
    pub consecutive_zero_acc: u32,
    pub steps_allowed: u64,
    pub steps_gated_off: u64,
    pub entropy_samples: u32,
    pub j1_abort_ema: f32,
    pub consecutive_j1_aborts: u32,
    pub j1_abort_samples: u32,
}

impl Default for TargetEntropyGate {
    fn default() -> Self {
        Self::new(2.55, 0.85)
    }
}

impl TargetEntropyGate {
    pub fn new(high_entropy_thr: f32, low_entropy_thr: f32) -> Self {
        Self {
            ema_entropy: 1.2,
            ema_accept: 0.65,
            high_entropy_thr: high_entropy_thr.max(0.5),
            low_entropy_thr: low_entropy_thr.clamp(0.05, high_entropy_thr.max(0.5)),
            cooldown_rem: 0,
            consecutive_zero_acc: 0,
            steps_allowed: 0,
            steps_gated_off: 0,
            entropy_samples: 0,
            j1_abort_ema: 0.0,
            consecutive_j1_aborts: 0,
            j1_abort_samples: 0,
        }
    }

    pub fn logits_entropy_nats(logits: &[f32], temperature: f32) -> f32 {
        if logits.is_empty() {
            return 0.0;
        }
        let inv_t = 1.0f32 / temperature.max(1e-5);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max_l.is_finite() {
            return 0.0;
        }
        let cutoff = max_l - 25.0 / inv_t;
        let mut z = 0.0f64;
        let mut sum_p_logw = 0.0f64;
        for &v in logits {
            if v >= cutoff {
                let s = ((v - max_l) * inv_t) as f64;
                let w = s.exp();
                z += w;
                sum_p_logw += w * s;
            }
        }
        if z <= 0.0 {
            return 0.0;
        }
        let h = z.ln() - sum_p_logw / z;
        if h.is_finite() && h >= 0.0 {
            h as f32
        } else {
            0.0
        }
    }

    pub fn observe_entropy(&mut self, entropy_nats: f32) {
        if !entropy_nats.is_finite() || entropy_nats < 0.0 {
            return;
        }
        let e = entropy_nats.clamp(0.0, 12.0);
        if self.entropy_samples == 0 {
            self.ema_entropy = e;
        } else {
            self.ema_entropy = 0.75 * self.ema_entropy + 0.25 * e;
        }
        self.entropy_samples = self.entropy_samples.saturating_add(1);
    }

    pub fn observe_j1_abort(&mut self) {
        let alpha = if self.j1_abort_samples < 6 { 0.30 } else { 0.15 };
        self.j1_abort_ema = (1.0 - alpha) * self.j1_abort_ema + alpha;
        self.j1_abort_samples = self.j1_abort_samples.saturating_add(1);
        self.consecutive_j1_aborts = self.consecutive_j1_aborts.saturating_add(1);
    }

    pub fn observe_j1_pass(&mut self) {
        let alpha = if self.j1_abort_samples < 6 { 0.30 } else { 0.15 };
        self.j1_abort_ema = (1.0 - alpha) * self.j1_abort_ema;
        self.j1_abort_samples = self.j1_abort_samples.saturating_add(1);
        self.consecutive_j1_aborts = 0;
    }

    pub fn observe_spec_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        if self.consecutive_j1_aborts > 0 {
            self.observe_j1_pass();
        }
        let rate = (accepted.min(drafted) as f32) / (drafted as f32);
        self.ema_accept = 0.80 * self.ema_accept + 0.20 * rate;
        if accepted == 0 {
            self.consecutive_zero_acc = self.consecutive_zero_acc.saturating_add(1);
        } else {
            self.consecutive_zero_acc = 0;
        }
    }

    pub fn recommend_k_req(&mut self, base_max_k: usize, max_expand_k: usize) -> usize {
        let base_k = base_max_k.clamp(1, VERIFY_COST_MAX_M - 1);
        let exp_k = max_expand_k.clamp(base_k, VERIFY_COST_MAX_M - 1);
        if self.cooldown_rem > 0 {
            self.cooldown_rem -= 1;
            self.j1_abort_ema *= 0.85;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if self.entropy_samples >= 3
            && self.ema_entropy > self.high_entropy_thr
            && self.ema_accept < 0.38
        {
            self.cooldown_rem = 3;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if self.consecutive_zero_acc >= 3 && self.ema_entropy > 1.75 {
            self.cooldown_rem = 2;
            self.consecutive_zero_acc = 0;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if self.consecutive_j1_aborts >= 3 {
            self.cooldown_rem = 1;
            self.consecutive_j1_aborts = 0;
            self.j1_abort_ema *= 0.85;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        if self.entropy_samples >= 3
            && self.j1_abort_samples >= 4
            && self.ema_entropy > 2.2
            && self.j1_abort_ema > 0.55
        {
            self.cooldown_rem = 1;
            self.consecutive_j1_aborts = 0;
            self.j1_abort_ema *= 0.80;
            self.steps_gated_off = self.steps_gated_off.saturating_add(1);
            return 0;
        }
        self.steps_allowed = self.steps_allowed.saturating_add(1);
        if self.entropy_samples >= 3
            && self.ema_entropy < self.low_entropy_thr
            && self.ema_accept > 0.78
        {
            return exp_k;
        }
        if self.entropy_samples >= 3 && self.ema_entropy > 2.20 {
            return base_k.min(2);
        }
        base_k
    }
}

pub const CONF_CAL_MIN_FACTOR: f32 = 0.80;
pub const CONF_CAL_MAX_FACTOR: f32 = 1.15;

#[derive(Clone, Debug)]
pub struct OnlineConfCalibrator {
    pub ema_pred: f32,
    pub ema_real: f32,
    pub samples: u32,
}

impl Default for OnlineConfCalibrator {
    fn default() -> Self {
        Self {
            ema_pred: 0.65,
            ema_real: 0.65,
            samples: 0,
        }
    }
}

impl OnlineConfCalibrator {
    #[inline]
    pub fn factor(&self) -> f32 {
        if self.samples < 4 || self.ema_pred < 0.05 {
            1.0
        } else {
            (self.ema_real / self.ema_pred).clamp(CONF_CAL_MIN_FACTOR, CONF_CAL_MAX_FACTOR)
        }
    }

    pub fn observe(&mut self, confs: &[f32], accepted: usize) {
        if confs.is_empty() {
            return;
        }
        let n_check = (accepted + 1).min(confs.len());
        let alpha = if self.samples < 8 { 0.25 } else { 0.12 };
        for (i, &c) in confs[..n_check].iter().enumerate() {
            if !c.is_finite() {
                continue;
            }
            let pred = c.clamp(0.01, 0.99);
            let real = if i < accepted { 1.0f32 } else { 0.0f32 };
            self.ema_pred = (1.0 - alpha) * self.ema_pred + alpha * pred;
            self.ema_real = (1.0 - alpha) * self.ema_real + alpha * real;
            self.samples = self.samples.saturating_add(1);
        }
    }
}

pub const SPLIT_CONF_CAL_MIN_FACTOR: f32 = 0.75;
pub const SPLIT_CONF_CAL_MAX_FACTOR: f32 = 1.80;

#[derive(Clone, Debug, Default)]
pub struct SplitConfCalibrator {
    pub j1: OnlineConfCalibrator,
    pub tail: OnlineConfCalibrator,
    pub batched: OnlineConfCalibrator,
}

impl SplitConfCalibrator {
    #[inline]
    fn wide_factor(cal: &OnlineConfCalibrator) -> f32 {
        if cal.samples < 4 || cal.ema_pred < 0.05 {
            1.0
        } else {
            (cal.ema_real / cal.ema_pred)
                .clamp(SPLIT_CONF_CAL_MIN_FACTOR, SPLIT_CONF_CAL_MAX_FACTOR)
        }
    }

    pub fn observe_single(&mut self, confs: &[f32], accepted: usize) {
        if confs.is_empty() {
            return;
        }
        self.j1.observe(&confs[..1], usize::from(accepted >= 1));
        if accepted >= 1 && confs.len() > 1 {
            self.tail.observe(&confs[1..], accepted - 1);
        }
    }

    pub fn observe_batched(&mut self, conf_1: f32, accepted: bool) {
        self.batched.observe(&[conf_1], usize::from(accepted));
    }

    #[inline]
    pub fn factor_j1(&self) -> f32 {
        Self::wide_factor(&self.j1)
    }

    #[inline]
    pub fn factor_tail(&self) -> f32 {
        Self::wide_factor(&self.tail)
    }

    #[inline]
    pub fn factor_batched(&self) -> f32 {
        Self::wide_factor(&self.batched)
    }

    #[inline]
    pub fn factor_at(&self, pos: usize) -> f32 {
        if pos == 0 {
            self.factor_j1()
        } else {
            self.factor_tail()
        }
    }

    #[inline]
    pub fn factors_array(&self) -> [f32; VERIFY_COST_MAX_M] {
        let f1 = self.factor_j1();
        let ft = self.factor_tail();
        [f1, ft, ft, ft, ft, ft, ft, ft]
    }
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
    pub think_soft_closed_total: AtomicU64,
    pub think_loop_broken_total: AtomicU64,
    pub think_close_retried_total: AtomicU64,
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
                "# TYPE ti_think_soft_closed_total counter\nti_think_soft_closed_total {}\n",
                "# TYPE ti_think_loop_broken_total counter\nti_think_loop_broken_total {}\n",
                "# TYPE ti_think_close_retried_total counter\nti_think_close_retried_total {}\n",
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
            self.think_soft_closed_total.load(Ordering::Relaxed),
            self.think_loop_broken_total.load(Ordering::Relaxed),
            self.think_close_retried_total.load(Ordering::Relaxed),
        )
    }
}

#[derive(Clone, Debug)]
pub enum LogitRow {
    Full(Vec<f32>),
    Compact(Vec<(usize, f32)>),
    CompactWithZ {
        pairs: Vec<(usize, f32)>,
        sum_exp_all: f64,
    },
}

enum StepLogits {
    Flat { data: Vec<f32>, vocab: usize },
    Rows(Vec<LogitRow>),
}

impl StepLogits {
    #[inline]
    fn sample_with_entropy(
        &self,
        row_idx: usize,
        params: &SamplingParams,
        rng_state: &mut u64,
    ) -> (i32, f32) {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                sample_token_with_entropy(row, params, rng_state)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => sample_token_with_entropy(v, params, rng_state),
                LogitRow::Compact(c) => sample_token_compact_with_entropy(c, params, rng_state),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    sample_token_compact_with_entropy_and_z(pairs, params, *sum_exp_all, rng_state)
                }
            },
        }
    }

    #[inline]
    fn sample(&self, row_idx: usize, params: &SamplingParams, rng_state: &mut u64) -> i32 {
        self.sample_with_entropy(row_idx, params, rng_state).0
    }

    #[inline]
    fn compute_probs(&self, row_idx: usize, params: &SamplingParams) -> Vec<(usize, f64)> {
        match self {
            Self::Flat { data, vocab } => {
                let row = &data[row_idx * *vocab..(row_idx + 1) * *vocab];
                compute_target_probs(row, params)
            }
            Self::Rows(rows) => match &rows[row_idx] {
                LogitRow::Full(v) => compute_target_probs(v, params),
                LogitRow::Compact(c) => compute_target_probs_compact(c, params),
                LogitRow::CompactWithZ { pairs, sum_exp_all } => {
                    compute_target_probs_compact_with_z(pairs, params, *sum_exp_all)
                }
            },
        }
    }
}

#[inline]
fn logit_row_margin(params: &SamplingParams) -> f32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        0.0
    } else {
        25.0 * params.temperature.max(1e-5) + 1e-3
    }
}

#[inline]
pub fn logit_row_margin_with_z(params: &SamplingParams) -> f32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        0.0
    } else if params.top_k == 0 && params.top_p < 0.9999 {
        COMPACT_LOGITS_WITH_Z_MARGIN_SCALE * params.temperature.max(1e-5) + 1e-3
    } else {
        25.0 * params.temperature.max(1e-5) + 1e-3
    }
}

#[inline]
fn logit_row_min_count(params: &SamplingParams) -> usize {
    if params.temperature > 0.0 && params.top_k > 1 {
        params.top_k
    } else {
        1
    }
}

pub struct BatchedSpecDraftReq<'a> {
    pub anchor_tok: i32,
    pub anchor_pos: usize,
    pub seq: &'a SeqKvState,
    pub sampling: &'a SamplingParams,
    pub history: &'a [i32],
    pub rng_state: u64,
    pub eligible: bool,
    pub max_k: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptProgress {
    pub total: usize,
    pub cache: usize,
    pub processed: usize,
}

pub type SharedPromptProgress = Arc<Mutex<BTreeMap<u64, PromptProgress>>>;

pub trait ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn splice_prompt_prefix(&self, _prompt: &[i32]) -> Option<Vec<i32>> {
        None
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
    fn rollback_reserved_positions(&mut self, _seq: &mut SeqKvState, _orig_len: usize) {}
    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]);
    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        let _ = (seq, full_tokens);
    }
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
    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        _history: &[i32],
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.draft_tokens(anchor_tok, anchor_pos, seq, max_draft, sampling, rng_state)
    }
    fn supports_batched_spec(&self) -> bool {
        false
    }
    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        _max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        Ok(reqs.iter().map(|r| (None, r.rng_state)).collect())
    }
    fn draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        let k1 = self.draft_batch_k1(reqs, max_drafted_slots)?;
        Ok(k1
            .into_iter()
            .map(|(opt, rng)| match opt {
                Some(dc) => (vec![dc], rng),
                None => (Vec::new(), rng),
            })
            .collect())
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
    fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        if rejected {
            let swa_slice = [swa_slot];
            let _ = backup_idx;
            self.finish_spec_verify(seq, new_len, accepted_row, &swa_slice, 0)
        } else {
            self.finish_spec_verify(seq, new_len, accepted_row, &[], 0)
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        if drafted_k == 0 {
            return Ok(());
        }
        if drafted_k == 1 {
            return self.finish_batched_spec_slot(
                seq,
                new_len,
                accepted_row,
                swa_slots[0],
                backup_start,
                accepted_k == 0,
            );
        }
        for j in 0..drafted_k {
            let rejected = j >= accepted_k;
            self.finish_batched_spec_slot(
                seq,
                new_len,
                accepted_row,
                swa_slots[j],
                backup_start + j,
                rejected,
            )?;
        }
        Ok(())
    }
    fn notify_spec_outcome(&mut self, _drafted: usize, _accepted: usize, _entropy_nats: f32) {}
    fn notify_decode_entropy(&mut self, _batch_m: usize, _entropy_nats: f32) {}
    fn supports_compact_logits(&self) -> bool {
        false
    }
    fn supports_compact_logits_with_z(&self) -> bool {
        false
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
        row_margins: &[f32],
        row_min_counts: &[usize],
        _row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        self.step_batch_compact(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
            row_margins,
            row_min_counts,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn step_batch_compact(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
    ) -> Result<Vec<LogitRow>, String> {
        let flat = self.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let vocab = self.vocab_size();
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum RequestPhase {
    Prefill { cursor: usize },
    Inject {
        tokens: Vec<i32>,
        cursor: usize,
        emit_from: usize,
    },
    Decode { next_token: i32 },
    AwaitingSample,
}

struct ActiveRequest {
    req_id: u64,
    priority: Priority,
    prompt_tokens: Vec<i32>,
    all_tokens: Vec<i32>,
    phase: RequestPhase,
    committed_blocks: usize,
    prefill_full_blocks: usize,
    last_swa_commit_blocks: usize,
    in_think: bool,
    think_guard_triggered: bool,
    think_close_retried: bool,
    answer_tokens_emitted: usize,
    think_tail: Vec<i32>,
    think_history: Vec<i32>,
    think_passage_next_check: usize,
    completion_tokens: usize,
    kv_state: SeqKvState,
    sampling: SamplingParams,
    rng_state: u64,
    tx: Sender<StepDelta>,
}

pub struct Scheduler<R: ModelRunner> {
    pub runner: R,
    pub cfg: SchedulerConfig,
    pub metrics: Arc<EngineMetrics>,
    think_guard: Option<ThinkGuardConfig>,
    progress_tracker: Option<SharedPromptProgress>,
    pending: VecDeque<RequestSubmission>,
    running: Vec<ActiveRequest>,
}

impl<R: ModelRunner> Scheduler<R> {
    pub fn new(runner: R, cfg: SchedulerConfig, metrics: Arc<EngineMetrics>) -> Self {
        assert!(cfg.max_slots > 0, "scheduler max_slots must be > 0");
        assert!(
            cfg.max_batch_tokens > 0,
            "scheduler max_batch_tokens must be > 0"
        );
        assert!(
            cfg.prefill_chunk_size > 0,
            "scheduler prefill_chunk_size must be > 0"
        );
        Self {
            runner,
            cfg,
            metrics,
            think_guard: None,
            progress_tracker: None,
            pending: VecDeque::new(),
            running: Vec::new(),
        }
    }

    pub fn set_think_guard(&mut self, guard: ThinkGuardConfig) {
        self.think_guard = Some(guard);
    }

    pub fn set_progress_tracker(&mut self, tracker: SharedPromptProgress) {
        self.progress_tracker = Some(tracker);
    }

    fn update_prompt_progress(&self, req_id: u64, total: usize, cache: usize, processed: usize) {
        let Some(ref tracker) = self.progress_tracker else {
            return;
        };
        let mut guard = match tracker.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.insert(
            req_id,
            PromptProgress {
                total,
                cache: cache.min(total),
                processed: processed.min(total),
            },
        );
    }

    fn clear_prompt_progress(&self, req_id: u64) {
        let Some(ref tracker) = self.progress_tracker else {
            return;
        };
        let mut guard = match tracker.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.remove(&req_id);
    }

    pub fn with_think_guard(mut self, guard: ThinkGuardConfig) -> Self {
        self.think_guard = Some(guard);
        self
    }

    fn commit_req_prefix_if_needed(&mut self, idx: usize, force_swa: bool) {
        let win_blocks = (self.runner.kv_window() / ti_kv::KV_BLOCK_SIZE).max(1);
        let swa_stride = (win_blocks / 2).max(1);
        let req = &mut self.running[idx];
        let n_full = req.all_tokens.len() / ti_kv::KV_BLOCK_SIZE;
        if n_full <= req.committed_blocks {
            return;
        }
        let need_swa = force_swa
            || (req.completion_tokens > 0
                && req.last_swa_commit_blocks <= req.prefill_full_blocks
                && n_full > req.prefill_full_blocks)
            || n_full >= req.last_swa_commit_blocks.saturating_add(swa_stride);
        if need_swa {
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            req.last_swa_commit_blocks = n_full;
            req.committed_blocks = n_full;
        } else if !matches!(req.phase, RequestPhase::Prefill { .. }) {
            self.runner
                .commit_prefix_dsa_only(&req.kv_state, &req.all_tokens);
            req.committed_blocks = n_full;
        }
    }

    fn observe_think_token(guard: Option<&ThinkGuardConfig>, req: &mut ActiveRequest, tok: i32) {
        let Some(tg) = guard else {
            return;
        };
        if tg.think_open_id == Some(tok) {
            req.in_think = true;
            req.think_tail.clear();
            req.think_history.clear();
            req.think_passage_next_check = THINK_PASSAGE_WINDOW;
        } else if tg.think_close_id == Some(tok) {
            req.in_think = false;
            req.think_tail.clear();
            req.think_history.clear();
            req.think_passage_next_check = THINK_PASSAGE_WINDOW;
        } else if req.in_think {
            req.think_tail.push(tok);
            if req.think_tail.len() > THINK_LOOP_TAIL_CAP {
                req.think_tail.drain(..THINK_LOOP_TAIL_CAP / 2);
            }
            req.think_history.push(tok);
            if req.think_history.len() > THINK_PASSAGE_HISTORY_CAP {
                let drop_n = THINK_PASSAGE_HISTORY_CAP / 2;
                req.think_history.drain(..drop_n);
                req.think_passage_next_check = req
                    .think_passage_next_check
                    .saturating_sub(drop_n)
                    .max(THINK_PASSAGE_WINDOW);
            }
        } else if !req.sampling.stop_tokens.contains(&tok) {
            req.answer_tokens_emitted = req.answer_tokens_emitted.saturating_add(1);
        }
    }

    fn try_intercept_think_eos(
        guard: Option<&ThinkGuardConfig>,
        metrics: &EngineMetrics,
        req: &mut ActiveRequest,
        tok: i32,
    ) -> Option<Vec<i32>> {
        let tg = guard?;
        let close_id = tg.think_close_id?;
        if !req.in_think
            || req.think_close_retried
            || req.think_guard_triggered
            || req.answer_tokens_emitted > 0
            || !req.sampling.stop_tokens.contains(&tok)
        {
            return None;
        }
        let rem_cap = req.sampling.max_tokens.saturating_sub(req.completion_tokens);
        if rem_cap < 2 {
            return None;
        }
        req.think_close_retried = true;
        req.in_think = false;
        req.think_tail.clear();
        req.think_history.clear();
        req.think_passage_next_check = THINK_PASSAGE_WINDOW;
        metrics
            .think_close_retried_total
            .fetch_add(1, Ordering::Relaxed);
        Some(vec![close_id])
    }

    fn next_decode_phase_or_guard(&mut self, idx: usize, next_tok: i32) -> RequestPhase {
        let Some(tg) = self.think_guard.as_ref() else {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        };
        let req = &mut self.running[idx];
        if !req.in_think || req.think_guard_triggered || tg.wrap_tokens.is_empty() {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        }
        let passage_loop = if tg.enable_loop_break
            && req.think_history.len() >= req.think_passage_next_check
        {
            req.think_passage_next_check = req
                .think_history
                .len()
                .saturating_add(THINK_PASSAGE_CHECK_STRIDE);
            detect_think_passage_loop(&req.think_history).is_some()
        } else {
            false
        };
        let trigger = if tg.enable_loop_break
            && (detect_think_repetition_loop(&req.think_tail).is_some() || passage_loop)
        {
            Some(ThinkGuardTrigger::LoopBroken)
        } else if tg
            .think_budget_for_max_tokens(req.sampling.max_tokens)
            .is_some_and(|budget| req.completion_tokens >= budget)
        {
            Some(ThinkGuardTrigger::SoftClosed)
        } else {
            None
        };
        let Some(kind) = trigger else {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        };
        let rem_cap = req.sampling.max_tokens.saturating_sub(req.completion_tokens);
        if rem_cap == 0 {
            return RequestPhase::Decode {
                next_token: next_tok,
            };
        }
        req.think_guard_triggered = true;
        req.in_think = false;
        req.think_tail.clear();
        req.think_history.clear();
        req.think_passage_next_check = THINK_PASSAGE_WINDOW;
        match kind {
            ThinkGuardTrigger::LoopBroken => {
                self.metrics
                    .think_loop_broken_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            ThinkGuardTrigger::SoftClosed => {
                self.metrics
                    .think_soft_closed_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut inject = Vec::with_capacity(1 + tg.wrap_tokens.len().min(rem_cap));
        inject.push(next_tok);
        if rem_cap >= tg.wrap_tokens.len() {
            inject.extend_from_slice(&tg.wrap_tokens);
        } else if let Some(close_id) = tg.think_close_id {
            let text_take = rem_cap.saturating_sub(1);
            inject.extend_from_slice(&tg.wrap_tokens[..text_take]);
            inject.push(close_id);
        } else {
            inject.extend_from_slice(&tg.wrap_tokens[..rem_cap]);
        }
        RequestPhase::Inject {
            tokens: inject,
            cursor: 0,
            emit_from: 1,
        }
    }

    pub fn submit(&mut self, req: RequestSubmission) {
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if req.priority == Priority::Interactive {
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

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    fn admit_pending(&mut self) -> Result<(), String> {
        while self.running.len() < self.cfg.max_slots {
            let Some(sub) = self.pending.pop_front() else {
                break;
            };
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
            let mut sub = sub;
            if let Some(spliced) = self.runner.splice_prompt_prefix(&sub.prompt_tokens) {
                if !spliced.is_empty() {
                    sub.prompt_tokens = spliced;
                }
            }
            let kv_state = match self.runner.allocate_seq(&sub.prompt_tokens) {
                Ok(s) => s,
                Err(_) => {
                    self.pending.push_front(sub);
                    break;
                }
            };
            let cached = kv_state.cached_tokens;
            self.update_prompt_progress(sub.req_id, sub.prompt_tokens.len(), cached, cached);
            assert!(
                cached < sub.prompt_tokens.len(),
                "cached prefix {cached} must leave >= 1 prompt token (len={})",
                sub.prompt_tokens.len()
            );
            self.metrics
                .prompt_tokens_total
                .fetch_add(sub.prompt_tokens.len() as u64, Ordering::Relaxed);
            self.metrics
                .cached_tokens_total
                .fetch_add(cached as u64, Ordering::Relaxed);
            let rng_state = sub.sampling.seed ^ sub.req_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let all_tokens = sub.prompt_tokens[..cached].to_vec();
            let cached_blocks = cached / ti_kv::KV_BLOCK_SIZE;
            let prefill_full_blocks = sub.prompt_tokens.len() / ti_kv::KV_BLOCK_SIZE;
            let in_think = self.think_guard.as_ref().is_some_and(|tg| {
                let open = tg.think_open_id;
                let last = sub.prompt_tokens.last().copied();
                let prev = sub
                    .prompt_tokens
                    .len()
                    .checked_sub(2)
                    .map(|i| sub.prompt_tokens[i]);
                open.is_some() && (last == open || (prev == open && last != tg.think_close_id))
            });
            self.running.push(ActiveRequest {
                req_id: sub.req_id,
                priority: sub.priority,
                prompt_tokens: sub.prompt_tokens,
                all_tokens,
                phase: RequestPhase::Prefill { cursor: cached },
                committed_blocks: cached_blocks,
                prefill_full_blocks,
                last_swa_commit_blocks: cached_blocks,
                in_think,
                think_guard_triggered: false,
                think_close_retried: false,
                answer_tokens_emitted: 0,
                think_tail: Vec::new(),
                think_history: Vec::new(),
                think_passage_next_check: THINK_PASSAGE_WINDOW,
                completion_tokens: 0,
                kv_state,
                sampling: sub.sampling,
                rng_state,
                tx: sub.tx,
            });
        }
        self.running.sort_by(|a, b| b.priority.cmp(&a.priority));
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn abort_request_kv_oom(&mut self, idx: usize) {
        let req = self.running.remove(idx);
        self.clear_prompt_progress(req.req_id);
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

    fn try_step_batched_spec(&mut self) -> Result<Option<usize>, String> {
        let c = self.running.len();
        if !(2..=4).contains(&c)
            || !self.runner.supports_batched_spec()
            || self.cfg.max_batch_tokens <= c
        {
            return Ok(None);
        }
        let max_extra = self.cfg.max_batch_tokens.min(VERIFY_COST_MAX_M).saturating_sub(c);
        if max_extra == 0 {
            return Ok(None);
        }
        let win = self.runner.kv_window().max(1);
        let mut anchors: [i32; 4] = [0; 4];
        let mut base_lens: [usize; 4] = [0; 4];
        let mut eligibles: [bool; 4] = [false; 4];
        let mut max_req_ks: [usize; 4] = [0; 4];
        let mut any_eligible = false;
        for i in 0..c {
            let RequestPhase::Decode { next_token } = self.running[i].phase else {
                return Ok(None);
            };
            let a = self.running[i].all_tokens.len();
            let rem_emit = self.running[i]
                .sampling
                .max_tokens
                .saturating_sub(self.running[i].completion_tokens);
            let room_in_win = win - (a % win);
            let max_req_k = rem_emit
                .saturating_sub(1)
                .min(room_in_win.saturating_sub(1))
                .min(BATCHED_SPEC_MAX_PER_REQ_K);
            let elig = max_req_k > 0;
            anchors[i] = next_token;
            base_lens[i] = a;
            eligibles[i] = elig;
            max_req_ks[i] = max_req_k;
            if elig {
                any_eligible = true;
            }
        }
        if !any_eligible {
            return Ok(None);
        }

        let drafted_vec = {
            let mut req_views: Vec<BatchedSpecDraftReq<'_>> = Vec::with_capacity(c);
            for i in 0..c {
                req_views.push(BatchedSpecDraftReq {
                    anchor_tok: anchors[i],
                    anchor_pos: base_lens[i],
                    seq: &self.running[i].kv_state,
                    sampling: &self.running[i].sampling,
                    history: &self.running[i].all_tokens,
                    rng_state: self.running[i].rng_state,
                    eligible: eligibles[i],
                    max_k: max_req_ks[i],
                });
            }
            self.runner.draft_batch_multi_k(&req_views, max_extra)?
        };
        if drafted_vec.len() != c {
            return Ok(None);
        }

        let mut drafts: [Vec<DraftCandidate>; 4] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut n_spec = 0usize;
        for i in 0..c {
            let (mut cands, new_rng) = drafted_vec[i].clone();
            self.running[i].rng_state = new_rng;
            let take_k = if eligibles[i] {
                cands
                    .len()
                    .min(max_req_ks[i])
                    .min(max_extra.saturating_sub(n_spec))
            } else {
                0
            };
            if take_k > 0 {
                cands.truncate(take_k);
                n_spec += take_k;
                drafts[i] = cands;
            }
        }
        if n_spec == 0 {
            return Ok(None);
        }

        let mut orig_kv_lens: [usize; 4] = [0; 4];
        let mut reserved_slots: Vec<Vec<(usize, usize)>> = Vec::with_capacity(c);
        for i in 0..c {
            orig_kv_lens[i] = self.running[i].kv_state.seq_len;
            let add_n = 1 + drafts[i].len();
            match self.runner.reserve_positions(&mut self.running[i].kv_state, add_n) {
                Ok(sl) => {
                    assert_eq!(sl.len(), add_n);
                    reserved_slots.push(sl);
                }
                Err(_) => {
                    for j in 0..i {
                        self.runner
                            .rollback_reserved_positions(&mut self.running[j].kv_state, orig_kv_lens[j]);
                    }
                    return Ok(None);
                }
            }
        }

        let total_m = c + n_spec;
        let mut spec_swa_slots: Vec<usize> = Vec::with_capacity(n_spec);
        let mut req_backup_start: [Option<usize>; 4] = [None; 4];
        for i in 0..c {
            if !drafts[i].is_empty() {
                req_backup_start[i] = Some(spec_swa_slots.len());
                for sl in &reserved_slots[i][1..] {
                    spec_swa_slots.push(sl.1);
                }
            }
        }
        if let Err(e) = self.runner.snapshot_swa_for_spec(&spec_swa_slots) {
            for j in 0..c {
                self.runner
                    .rollback_reserved_positions(&mut self.running[j].kv_state, orig_kv_lens[j]);
            }
            return Err(e);
        }

        let mut batch_tokens: Vec<i32> = Vec::with_capacity(total_m);
        let mut batch_pos: Vec<i32> = Vec::with_capacity(total_m);
        let mut batch_slots: Vec<(usize, usize)> = Vec::with_capacity(total_m);
        let mut batch_req_idx: Vec<usize> = Vec::with_capacity(total_m);
        let mut batch_hist_lens: Vec<usize> = Vec::with_capacity(total_m);
        let mut req_anchor_row: [usize; 4] = [0; 4];

        for i in 0..c {
            let a = base_lens[i];
            let anchor_tok = anchors[i];
            req_anchor_row[i] = batch_tokens.len();
            self.running[i].all_tokens.push(anchor_tok);
            batch_tokens.push(anchor_tok);
            batch_pos.push(a as i32);
            batch_slots.push(reserved_slots[i][0]);
            batch_req_idx.push(i);
            batch_hist_lens.push(self.running[i].all_tokens.len());
            for (k_i, dc) in drafts[i].iter().enumerate() {
                self.running[i].all_tokens.push(dc.token_id);
                batch_tokens.push(dc.token_id);
                batch_pos.push((a + 1 + k_i) as i32);
                batch_slots.push(reserved_slots[i][1 + k_i]);
                batch_req_idx.push(i);
                batch_hist_lens.push(self.running[i].all_tokens.len());
            }
        }

        let logit_rows: Vec<usize> = (0..total_m).collect();
        let use_compact_with_z = self.runner.supports_compact_logits_with_z();
        let use_compact = use_compact_with_z || self.runner.supports_compact_logits();
        let step_res: Result<StepLogits, String> = {
            let hist_refs: Vec<&[i32]> = batch_req_idx
                .iter()
                .zip(batch_hist_lens.iter())
                .map(|(&idx, &hlen)| &self.running[idx].all_tokens[..hlen])
                .collect();
            let seq_refs: Vec<&SeqKvState> = batch_req_idx
                .iter()
                .map(|&idx| &self.running[idx].kv_state)
                .collect();
            if use_compact_with_z {
                let row_margins: Vec<f32> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_margin_with_z(&self.running[idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_min_count(&self.running[idx].sampling))
                    .collect();
                let row_sampling: Vec<&SamplingParams> = batch_req_idx
                    .iter()
                    .map(|&idx| &self.running[idx].sampling)
                    .collect();
                self.runner
                    .step_batch_compact_with_z(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                        &row_sampling,
                    )
                    .map(StepLogits::Rows)
            } else if use_compact {
                let row_margins: Vec<f32> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_margin(&self.running[idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = batch_req_idx
                    .iter()
                    .map(|&idx| logit_row_min_count(&self.running[idx].sampling))
                    .collect();
                self.runner
                    .step_batch_compact(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                        &row_margins,
                        &row_min_counts,
                    )
                    .map(StepLogits::Rows)
            } else {
                let vocab = self.runner.vocab_size();
                self.runner
                    .step_batch(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                    )
                    .map(|data| StepLogits::Flat { data, vocab })
            }
        };
        let logits = match step_res {
            Ok(l) => l,
            Err(e) => {
                for i in 0..c {
                    self.running[i].all_tokens.truncate(base_lens[i]);
                    self.runner
                        .rollback_reserved_positions(&mut self.running[i].kv_state, orig_kv_lens[i]);
                }
                return Err(e);
            }
        };

        let step_met = self.runner.take_step_metrics();
        self.metrics.record_step_metrics(&step_met);
        match &logits {
            StepLogits::Flat { data, vocab } => assert_eq!(
                data.len(),
                total_m * *vocab,
                "batched spec step_batch logits length mismatch"
            ),
            StepLogits::Rows(rows) => assert_eq!(
                rows.len(),
                total_m,
                "batched spec step_batch_compact rows length mismatch"
            ),
        }

        let mut total_accepted = 0usize;
        let mut finished_indices: Vec<usize> = Vec::new();
        let mut ent_sum = 0.0f32;
        let mut ent_cnt = 0usize;

        for i in 0..c {
            let row0 = req_anchor_row[i];
            let req = &mut self.running[i];
            let is_greedy = req.sampling.temperature <= 0.0 || req.sampling.top_k == 1;

            let mut emitted_buf: [i32; BATCHED_SPEC_MAX_PER_REQ_K + 1] =
                [0; BATCHED_SPEC_MAX_PER_REQ_K + 1];
            let mut emitted_len = 0usize;
            let mut next_tok = 0i32;

            if !drafts[i].is_empty() {
                let k_i = drafts[i].len();
                let b_start = req_backup_start[i].unwrap_or(0);
                let mut acc_i = 0usize;
                for j in 0..=k_i {
                    if j < k_i {
                        let dc = &drafts[i][j];
                        let (accepted, tok) = if is_greedy {
                            let t_j = logits.sample(row0 + j, &req.sampling, &mut req.rng_state);
                            (t_j == dc.token_id, t_j)
                        } else {
                            let p_vec = logits.compute_probs(row0 + j, &req.sampling);
                            ent_sum += probs_entropy_nats(&p_vec);
                            ent_cnt += 1;
                            specinfer_verify_step_probs(&p_vec, dc, &mut req.rng_state)
                        };
                        emitted_buf[emitted_len] = tok;
                        emitted_len += 1;
                        if accepted {
                            acc_i += 1;
                        } else {
                            next_tok = tok;
                            break;
                        }
                    } else {
                        let bonus = logits.sample(row0 + k_i, &req.sampling, &mut req.rng_state);
                        emitted_buf[emitted_len] = bonus;
                        emitted_len += 1;
                        next_tok = bonus;
                    }
                }
                total_accepted += acc_i;
                let new_len = base_lens[i] + 1 + acc_i;
                req.all_tokens.truncate(new_len);
                let acc_row = row0 + acc_i;
                self.runner.finish_batched_spec_slot_multi(
                    &mut req.kv_state,
                    new_len,
                    acc_row,
                    &spec_swa_slots[b_start..b_start + k_i],
                    b_start,
                    acc_i,
                    k_i,
                )?;
            } else {
                let tok = logits.sample(row0, &req.sampling, &mut req.rng_state);
                emitted_buf[0] = tok;
                emitted_len = 1;
                next_tok = tok;
            }

            self.commit_req_prefix_if_needed(i, false);

            let think_guard_ref = self.think_guard.as_ref();
            let req = &mut self.running[i];
            req.phase = RequestPhase::AwaitingSample;
            let mut is_done = false;
            let mut retry_inject: Option<Vec<i32>> = None;
            for (ei, &tok) in emitted_buf[..emitted_len].iter().enumerate() {
                if ei + 1 == emitted_len {
                    if let Some(close_toks) =
                        Self::try_intercept_think_eos(think_guard_ref, &self.metrics, req, tok)
                    {
                        retry_inject = Some(close_toks);
                        break;
                    }
                }
                req.completion_tokens += 1;
                self.metrics
                    .generation_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
                Self::observe_think_token(think_guard_ref, req, tok);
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
            if let Some(close_toks) = retry_inject {
                self.running[i].phase = RequestPhase::Inject {
                    tokens: close_toks,
                    cursor: 0,
                    emit_from: 0,
                };
            } else if is_done {
                finished_indices.push(i);
            } else {
                let next_phase = self.next_decode_phase_or_guard(i, next_tok);
                self.running[i].phase = next_phase;
            }
        }

        self.metrics
            .decode_steps_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .batch_tokens_total
            .fetch_add(total_m as u64, Ordering::Relaxed);
        self.metrics
            .spec_draft_tokens_total
            .fetch_add(n_spec as u64, Ordering::Relaxed);
        self.metrics
            .spec_accepted_tokens_total
            .fetch_add(total_accepted as u64, Ordering::Relaxed);
        self.metrics
            .spec_verify_steps_total
            .fetch_add(1, Ordering::Relaxed);

        let mean_ent = if ent_cnt > 0 {
            ent_sum / (ent_cnt as f32)
        } else {
            -1.0
        };
        self.runner
            .notify_spec_outcome(n_spec, total_accepted, mean_ent);

        finished_indices.sort_unstable();
        finished_indices.dedup();
        for &idx in finished_indices.iter().rev() {
            let req = self.running.remove(idx);
            self.clear_prompt_progress(req.req_id);
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            self.runner.free_seq(req.kv_state);
        }
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);

        Ok(Some(total_m))
    }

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

        if self.running.len() == 1 {
            if let RequestPhase::Decode {
                next_token: anchor_tok,
            } = self.running[0].phase
            {
                let a = self.running[0].all_tokens.len();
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
                    let drafted = {
                        let req0 = &mut self.running[0];
                        self.runner.draft_tokens_with_history(
                            anchor_tok,
                            a,
                            &req0.kv_state,
                            &req0.all_tokens,
                            max_draft,
                            &req0.sampling,
                            &mut req0.rng_state,
                        )?
                    };
                    if !drafted.is_empty() {
                        assert!(
                            drafted.len() <= max_draft,
                            "runner drafted {} > max_draft {max_draft}",
                            drafted.len()
                        );
                        if let Ok(slots) = self
                            .runner
                            .reserve_positions(&mut self.running[0].kv_state, 1 + drafted.len())
                        {
                            let m = drafted.len();
                            assert_eq!(slots.len(), 1 + m);
                            let swa_slots: Vec<usize> = slots[1..].iter().map(|s| s.1).collect();
                            self.runner.snapshot_swa_for_spec(&swa_slots)?;

                            let mut tokens = Vec::with_capacity(1 + m);
                            let mut positions = Vec::with_capacity(1 + m);
                            tokens.push(anchor_tok);
                            positions.push(a as i32);
                            self.running[0].all_tokens.push(anchor_tok);
                            for (i, dc) in drafted.iter().enumerate() {
                                tokens.push(dc.token_id);
                                positions.push((a + 1 + i) as i32);
                                self.running[0].all_tokens.push(dc.token_id);
                            }
                            let logit_rows: Vec<usize> = (0..=m).collect();
                            let use_compact_with_z = self.runner.supports_compact_logits_with_z();
                            let use_compact =
                                use_compact_with_z || self.runner.supports_compact_logits();
                            let step_res: Result<StepLogits, String> = {
                                let hist_all = self.running[0].all_tokens.as_slice();
                                let mut hist_refs: Vec<&[i32]> = Vec::with_capacity(1 + m);
                                for i in 0..=m {
                                    hist_refs.push(&hist_all[..a + 1 + i]);
                                }
                                let seq_refs = vec![&self.running[0].kv_state; 1 + m];
                                if use_compact_with_z {
                                    let row_margins = vec![
                                        logit_row_margin_with_z(&self.running[0].sampling);
                                        1 + m
                                    ];
                                    let row_min_counts =
                                        vec![logit_row_min_count(&self.running[0].sampling); 1 + m];
                                    let row_sampling = vec![&self.running[0].sampling; 1 + m];
                                    self.runner
                                        .step_batch_compact_with_z(
                                            &tokens,
                                            &positions,
                                            &hist_refs,
                                            &seq_refs,
                                            &slots,
                                            &logit_rows,
                                            &row_margins,
                                            &row_min_counts,
                                            &row_sampling,
                                        )
                                        .map(StepLogits::Rows)
                                } else if use_compact {
                                    let row_margins =
                                        vec![logit_row_margin(&self.running[0].sampling); 1 + m];
                                    let row_min_counts =
                                        vec![logit_row_min_count(&self.running[0].sampling); 1 + m];
                                    self.runner
                                        .step_batch_compact(
                                            &tokens,
                                            &positions,
                                            &hist_refs,
                                            &seq_refs,
                                            &slots,
                                            &logit_rows,
                                            &row_margins,
                                            &row_min_counts,
                                        )
                                        .map(StepLogits::Rows)
                                } else {
                                    let vocab = self.runner.vocab_size();
                                    self.runner
                                        .step_batch(
                                            &tokens,
                                            &positions,
                                            &hist_refs,
                                            &seq_refs,
                                            &slots,
                                            &logit_rows,
                                        )
                                        .map(|data| StepLogits::Flat { data, vocab })
                                }
                            };
                            let logits = match step_res {
                                Ok(l) => l,
                                Err(e) => {
                                    self.running[0].all_tokens.truncate(a);
                                    return Err(e);
                                }
                            };
                            let step_met = self.runner.take_step_metrics();
                            self.metrics.record_step_metrics(&step_met);
                            match &logits {
                                StepLogits::Flat { data, vocab } => assert_eq!(
                                    data.len(),
                                    (1 + m) * *vocab,
                                    "spec step_batch logits length mismatch"
                                ),
                                StepLogits::Rows(rows) => assert_eq!(
                                    rows.len(),
                                    1 + m,
                                    "spec step_batch_compact rows length mismatch"
                                ),
                            }

                            let mut accepted_draft = 0usize;
                            let mut emitted = Vec::with_capacity(1 + m);
                            let mut bonus = 0i32;
                            let mut ent_sum = 0.0f32;
                            let mut ent_cnt = 0usize;
                            {
                                let req0 = &mut self.running[0];
                                let is_greedy = req0.sampling.temperature <= 0.0
                                    || req0.sampling.top_k == 1;
                                for i in 0..=m {
                                    if i < m {
                                        if is_greedy {
                                            let t_i = logits.sample(
                                                i,
                                                &req0.sampling,
                                                &mut req0.rng_state,
                                            );
                                            if t_i == drafted[i].token_id {
                                                emitted.push(drafted[i].token_id);
                                                accepted_draft += 1;
                                            } else {
                                                bonus = t_i;
                                                emitted.push(t_i);
                                                break;
                                            }
                                        } else {
                                            let p_vec = logits.compute_probs(i, &req0.sampling);
                                            ent_sum += probs_entropy_nats(&p_vec);
                                            ent_cnt += 1;
                                            let (ok, tok) = specinfer_verify_step_probs(
                                                &p_vec,
                                                &drafted[i],
                                                &mut req0.rng_state,
                                            );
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
                                        let t_i = logits.sample(
                                            i,
                                            &req0.sampling,
                                            &mut req0.rng_state,
                                        );
                                        bonus = t_i;
                                        emitted.push(t_i);
                                    }
                                }
                            }

                            let new_kv_len = a + 1 + accepted_draft;
                            self.running[0].all_tokens.truncate(new_kv_len);
                            self.runner.finish_spec_verify(
                                &mut self.running[0].kv_state,
                                new_kv_len,
                                accepted_draft,
                                &swa_slots,
                                accepted_draft,
                            )?;
                            let mean_ent = if ent_cnt > 0 {
                                ent_sum / (ent_cnt as f32)
                            } else {
                                -1.0
                            };
                            self.runner.notify_spec_outcome(m, accepted_draft, mean_ent);

                            self.commit_req_prefix_if_needed(0, false);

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

                            let think_guard_ref = self.think_guard.as_ref();
                            let req = &mut self.running[0];
                            req.phase = RequestPhase::AwaitingSample;
                            let mut is_done = false;
                            let mut retry_inject: Option<Vec<i32>> = None;
                            let emitted_len = emitted.len();
                            for (ei, tok) in emitted.into_iter().enumerate() {
                                if ei + 1 == emitted_len {
                                    if let Some(close_toks) = Self::try_intercept_think_eos(
                                        think_guard_ref,
                                        &self.metrics,
                                        req,
                                        tok,
                                    ) {
                                        retry_inject = Some(close_toks);
                                        break;
                                    }
                                }
                                req.completion_tokens += 1;
                                self.metrics
                                    .generation_tokens_total
                                    .fetch_add(1, Ordering::Relaxed);
                                Self::observe_think_token(think_guard_ref, req, tok);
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
                            if let Some(close_toks) = retry_inject {
                                self.running[0].phase = RequestPhase::Inject {
                                    tokens: close_toks,
                                    cursor: 0,
                                    emit_from: 0,
                                };
                            } else if is_done {
                                let req = self.running.remove(0);
                                self.clear_prompt_progress(req.req_id);
                                self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
                                self.runner.free_seq(req.kv_state);
                                self.metrics.requests_active.store(0, Ordering::Relaxed);
                            } else {
                                let next_phase = self.next_decode_phase_or_guard(0, bonus);
                                self.running[0].phase = next_phase;
                            }
                            return Ok(1 + m);
                        }
                    }
                }
            }
        } else if let Some(n_tok) = self.try_step_batched_spec()? {
            return Ok(n_tok);
        }

        let mut budget = self.cfg.max_batch_tokens.max(1);
        let mut batch_tokens: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_pos: Vec<i32> = Vec::with_capacity(budget);
        let mut batch_slots: Vec<(usize, usize)> = Vec::with_capacity(budget);
        let mut batch_hist_lens: Vec<usize> = Vec::with_capacity(budget);
        let mut batch_req_idx: Vec<usize> = Vec::with_capacity(budget);
        let mut emit_for_req: Vec<(usize, usize)> = Vec::new();
        let mut injected_emits: Vec<(usize, Vec<i32>)> = Vec::new();

        for idx in 0..self.running.len() {
            if budget == 0 {
                break;
            }
            if let RequestPhase::Decode { next_token: tok } = self.running[idx].phase {
                let p = self.running[idx].all_tokens.len();
                let slots =
                    match self
                        .runner
                        .reserve_positions(&mut self.running[idx].kv_state, 1)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            self.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                assert_eq!(slots.len(), 1);
                let req = &mut self.running[idx];
                req.all_tokens.push(tok);
                let batch_i = batch_tokens.len();
                batch_tokens.push(tok);
                batch_pos.push(p as i32);
                batch_slots.push(slots[0]);
                batch_hist_lens.push(req.all_tokens.len());
                batch_req_idx.push(idx);
                emit_for_req.push((idx, batch_i));
                req.phase = RequestPhase::AwaitingSample;
                budget -= 1;
            }
        }

        for idx in 0..self.running.len() {
            if budget == 0 {
                break;
            }
            let inject_len = match &self.running[idx].phase {
                RequestPhase::Inject {
                    tokens,
                    cursor,
                    emit_from,
                } => Some((tokens.len(), *cursor, *emit_from)),
                _ => None,
            };
            if let Some((total_len, cur, emit_from)) = inject_len {
                assert!(cur < total_len);
                let is_pure_chunk = batch_tokens.is_empty();
                let mixed_rem_cap = 256usize.saturating_sub(batch_tokens.len());
                if !is_pure_chunk && mixed_rem_cap == 0 {
                    break;
                }
                let rem = total_len - cur;
                let kv_pos = self.running[idx].all_tokens.len();
                let win = self.runner.kv_window().max(1);
                let room_in_win = win - (kv_pos % win);
                let cap = self.cfg.prefill_chunk_size.min(budget);
                let take = if is_pure_chunk {
                    rem.min(cap).min(room_in_win).max(1)
                } else {
                    rem.min(cap).min(mixed_rem_cap).min(room_in_win).max(1)
                };
                let slots =
                    match self
                        .runner
                        .reserve_positions(&mut self.running[idx].kv_state, take)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            self.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                assert_eq!(slots.len(), take);
                let req = &mut self.running[idx];
                let old_phase = std::mem::replace(&mut req.phase, RequestPhase::AwaitingSample);
                let RequestPhase::Inject { tokens, .. } = old_phase else {
                    unreachable!();
                };
                req.all_tokens.reserve(take);
                for j in 0..take {
                    let tok = tokens[cur + j];
                    req.all_tokens.push(tok);
                    batch_tokens.push(tok);
                    batch_pos.push((kv_pos + j) as i32);
                    batch_slots.push(slots[j]);
                    batch_hist_lens.push(req.all_tokens.len());
                    batch_req_idx.push(idx);
                }
                let next_cursor = cur + take;
                let emit_lo = emit_from.max(cur);
                let will_emit_n = next_cursor.saturating_sub(emit_lo);
                if next_cursor > emit_lo {
                    injected_emits.push((idx, tokens[emit_lo..next_cursor].to_vec()));
                }
                let hits_len_on_inject =
                    req.completion_tokens.saturating_add(will_emit_n) >= req.sampling.max_tokens;
                if next_cursor == total_len {
                    req.phase = RequestPhase::AwaitingSample;
                    if !hits_len_on_inject {
                        emit_for_req.push((idx, batch_tokens.len() - 1));
                    }
                } else {
                    req.phase = RequestPhase::Inject {
                        tokens,
                        cursor: next_cursor,
                        emit_from: next_cursor,
                    };
                }
                budget -= take;
            }
        }

        for idx in 0..self.running.len() {
            if budget == 0 {
                break;
            }
            if let RequestPhase::Prefill { cursor: p0 } = self.running[idx].phase {
                assert!(p0 < self.running[idx].prompt_tokens.len());
                let is_pure_prefill = batch_tokens.is_empty();
                let mixed_rem_cap = 256usize.saturating_sub(batch_tokens.len());
                if !is_pure_prefill && mixed_rem_cap == 0 {
                    break;
                }
                let rem = self.running[idx].prompt_tokens.len() - p0;
                let cap = if has_interactive && self.running[idx].priority == Priority::Batch {
                    self.cfg.interactive_batch_prefill_cap.min(budget)
                } else {
                    self.cfg.prefill_chunk_size.min(budget)
                };
                let win = self.runner.kv_window().max(1);
                let room_in_win = win - (p0 % win);
                let large_single_prefill = is_pure_prefill && (rem > 256 || rem > room_in_win);
                let take = if large_single_prefill {
                    rem.min(cap).max(1)
                } else {
                    rem.min(cap).min(mixed_rem_cap).min(room_in_win).max(1)
                };
                let slots =
                    match self
                        .runner
                        .reserve_positions(&mut self.running[idx].kv_state, take)
                    {
                        Ok(s) => s,
                        Err(e) => {
                            if !batch_tokens.is_empty() {
                                break;
                            }
                            self.abort_request_kv_oom(idx);
                            return Err(e);
                        }
                    };
                assert_eq!(slots.len(), take);
                let req = &mut self.running[idx];
                req.all_tokens.reserve(take);
                for j in 0..take {
                    let tok = req.prompt_tokens[p0 + j];
                    req.all_tokens.push(tok);
                    batch_tokens.push(tok);
                    batch_pos.push((p0 + j) as i32);
                    batch_slots.push(slots[j]);
                    batch_hist_lens.push(req.all_tokens.len());
                    batch_req_idx.push(idx);
                }
                let next_cursor = p0 + take;
                let progress_req_id = req.req_id;
                let progress_total = req.prompt_tokens.len();
                let progress_cache = req.kv_state.cached_tokens;
                if next_cursor == req.prompt_tokens.len() {
                    req.phase = RequestPhase::AwaitingSample;
                    emit_for_req.push((idx, batch_tokens.len() - 1));
                } else {
                    req.phase = RequestPhase::Prefill {
                        cursor: next_cursor,
                    };
                }
                self.update_prompt_progress(
                    progress_req_id,
                    progress_total,
                    progress_cache,
                    next_cursor,
                );
                budget -= take;
                if large_single_prefill {
                    break;
                }
            }
        }

        if batch_tokens.is_empty() {
            return Ok(0);
        }

        let logit_rows: Vec<usize> = emit_for_req.iter().map(|&(_, bi)| bi).collect();
        let use_compact_with_z =
            !emit_for_req.is_empty() && self.runner.supports_compact_logits_with_z();
        let use_compact = use_compact_with_z
            || (!emit_for_req.is_empty() && self.runner.supports_compact_logits());
        let logits: StepLogits = {
            let hist_refs: Vec<&[i32]> = batch_req_idx
                .iter()
                .zip(batch_hist_lens.iter())
                .map(|(&idx, &hlen)| &self.running[idx].all_tokens[..hlen])
                .collect();
            let seq_refs: Vec<&SeqKvState> = batch_req_idx
                .iter()
                .map(|&idx| &self.running[idx].kv_state)
                .collect();
            if use_compact_with_z {
                let row_margins: Vec<f32> = emit_for_req
                    .iter()
                    .map(|&(req_idx, _)| logit_row_margin_with_z(&self.running[req_idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = emit_for_req
                    .iter()
                    .map(|&(req_idx, _)| logit_row_min_count(&self.running[req_idx].sampling))
                    .collect();
                let row_sampling: Vec<&SamplingParams> = emit_for_req
                    .iter()
                    .map(|&(req_idx, _)| &self.running[req_idx].sampling)
                    .collect();
                StepLogits::Rows(self.runner.step_batch_compact_with_z(
                    &batch_tokens,
                    &batch_pos,
                    &hist_refs,
                    &seq_refs,
                    &batch_slots,
                    &logit_rows,
                    &row_margins,
                    &row_min_counts,
                    &row_sampling,
                )?)
            } else if use_compact {
                let row_margins: Vec<f32> = emit_for_req
                    .iter()
                    .map(|&(req_idx, _)| logit_row_margin(&self.running[req_idx].sampling))
                    .collect();
                let row_min_counts: Vec<usize> = emit_for_req
                    .iter()
                    .map(|&(req_idx, _)| logit_row_min_count(&self.running[req_idx].sampling))
                    .collect();
                StepLogits::Rows(self.runner.step_batch_compact(
                    &batch_tokens,
                    &batch_pos,
                    &hist_refs,
                    &seq_refs,
                    &batch_slots,
                    &logit_rows,
                    &row_margins,
                    &row_min_counts,
                )?)
            } else {
                let vocab = self.runner.vocab_size();
                StepLogits::Flat {
                    data: self.runner.step_batch(
                        &batch_tokens,
                        &batch_pos,
                        &hist_refs,
                        &seq_refs,
                        &batch_slots,
                        &logit_rows,
                    )?,
                    vocab,
                }
            }
        };
        let step_met = self.runner.take_step_metrics();
        self.metrics.record_step_metrics(&step_met);
        match &logits {
            StepLogits::Flat { data, vocab } => assert_eq!(
                data.len(),
                emit_for_req.len() * *vocab,
                "step_batch logits length mismatch"
            ),
            StepLogits::Rows(rows) => assert_eq!(
                rows.len(),
                emit_for_req.len(),
                "step_batch_compact rows length mismatch"
            ),
        }

        self.metrics
            .decode_steps_total
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .batch_tokens_total
            .fetch_add(batch_tokens.len() as u64, Ordering::Relaxed);

        for idx in 0..self.running.len() {
            let prefill_just_finished = !matches!(self.running[idx].phase, RequestPhase::Prefill { .. })
                && self.running[idx].completion_tokens == 0;
            self.commit_req_prefix_if_needed(idx, prefill_just_finished);
        }

        let mut finished_indices = Vec::new();
        for (req_idx, toks) in injected_emits {
            let req = &mut self.running[req_idx];
            let mut is_done = false;
            for tok in toks {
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
                finished_indices.push(req_idx);
            }
        }

        let mut ent_sum = 0.0f32;
        let mut ent_cnt = 0usize;
        for (emit_k, (req_idx, _batch_i)) in emit_for_req.into_iter().enumerate() {
            if finished_indices.contains(&req_idx) {
                continue;
            }
            let think_guard_ref = self.think_guard.as_ref();
            let req = &mut self.running[req_idx];
            assert_eq!(req.phase, RequestPhase::AwaitingSample);
            let tok = if batch_tokens.len() == 1 {
                let (t, ent) =
                    logits.sample_with_entropy(emit_k, &req.sampling, &mut req.rng_state);
                if ent >= 0.0 {
                    ent_sum += ent;
                    ent_cnt += 1;
                }
                t
            } else {
                logits.sample(emit_k, &req.sampling, &mut req.rng_state)
            };
            if let Some(close_toks) =
                Self::try_intercept_think_eos(think_guard_ref, &self.metrics, req, tok)
            {
                req.phase = RequestPhase::Inject {
                    tokens: close_toks,
                    cursor: 0,
                    emit_from: 0,
                };
                continue;
            }
            req.completion_tokens += 1;
            self.metrics
                .generation_tokens_total
                .fetch_add(1, Ordering::Relaxed);
            Self::observe_think_token(think_guard_ref, req, tok);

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
                finished_indices.push(req_idx);
            } else {
                let next_phase = self.next_decode_phase_or_guard(req_idx, tok);
                self.running[req_idx].phase = next_phase;
            }
        }

        if ent_cnt > 0 {
            self.runner
                .notify_decode_entropy(batch_tokens.len(), ent_sum / (ent_cnt as f32));
        }

        finished_indices.sort_unstable();
        finished_indices.dedup();
        for &idx in finished_indices.iter().rev() {
            let req = self.running.remove(idx);
            self.clear_prompt_progress(req.req_id);
            self.runner.commit_prefix(&req.kv_state, &req.all_tokens);
            self.runner.free_seq(req.kv_state);
        }
        self.metrics
            .requests_active
            .store(self.running.len() as u64, Ordering::Relaxed);

        Ok(batch_tokens.len())
    }
}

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

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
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
