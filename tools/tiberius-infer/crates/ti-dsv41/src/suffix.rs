//! Phase S1: Zero-VRAM MoE-Aware Adaptive Suffix-Tree / PLD Speculative Drafter (`<2 MiB` RAM, `<50 us`).
//!
//! Indexes prompt + generated tokens + rolling 64K-token session history inside a fixed-capacity
//! ring buffer with chained 2-gram and 4-gram suffix hash indices (`2.0 MiB` total RAM).
//!
//! Key MoE-aware properties for hybrid GPU/CPU `DeepSeek-V4.1-Flash`:
//! - Computes empirical continuation probabilities `p_hat_i` with match-length-calibrated
//!   Dirichlet shrinkage, online acceptance self-calibration, and stochastic temperature discounting.
//! - Selects optimal draft length `K* = argmax_{k in 0..=max_k} (1 + sum_{j=1..k} prod_{i=1..j} p_hat_i) / (T_draft + T_verify(k+1))`
//!   against the hybrid MoE verification curve `T_verify(M)`.
//! - Enforces a minimum expected speedup hurdle (`default 1.02x`): returns `K* = 0` on low-confidence
//!   prose matches, guaranteeing **0% prose regression**.
//! - Emits 1-hot `q_dist = [(tok, 1.0)]` in stochastic mode for 100% mathematically lossless
//!   `ti_sched::specinfer_verify_step` verification (empty `q_dist` in greedy mode).

use crate::kv::DSV41_MAX_SPEC_M;

/// Rolling 64K-token session buffer capacity (power of two; total index memory = `2.0 MiB` << `16 MiB`).
pub const SUFFIX_RING_CAP: usize = 65_536;
const SUFFIX_RING_MASK: usize = SUFFIX_RING_CAP - 1;
const HEAD2_BUCKETS: usize = 65_536;
const HEAD2_MASK: usize = HEAD2_BUCKETS - 1;
const HEAD4_BUCKETS: usize = 131_072;
const HEAD4_MASK: usize = HEAD4_BUCKETS - 1;
const EMPTY_POS: u32 = u32::MAX;
const MAX_MATCH_BACKTRACK: usize = 64;
const MAX_SCAN_4GRAM: usize = 32;
const MAX_SCAN_2GRAM: usize = 32;

/// Max draft tokens supported per speculative verify step (`DSV41_MAX_SPEC_M - 1 = 7`).
pub const SUFFIX_MAX_K: usize = DSV41_MAX_SPEC_M - 1;

/// Hybrid GPU/CPU MoE verification latency curve `T_verify(M)` in milliseconds (`M = 1..=8`).
///
/// Shared by both Phase S1 (`SuffixDrafter`) and Phase S3 (`DsparkScheduler`) so economic `K*`
/// decisions optimize actual wall-clock `tok/s` on `tiberius`.
#[derive(Clone, Debug)]
pub struct VerifyCostModel {
    /// `costs_ms[m]` = verification wall-time (ms) for batch size `M = m` (`m in 1..=8`).
    pub costs_ms: [f32; DSV41_MAX_SPEC_M + 1],
    /// EMA smoothing factor for live `observe_ms` updates.
    pub ema_alpha: f32,
}

impl VerifyCostModel {
    /// Live-calibrated Regime A curve (`ti-dsv41` Gen 133 `7c06065` + multi-row head:
    /// `M=1: 33.21 ms (1.00x)`, `M=2: 66.41 ms (2.00x)`, `M=4: 97.43 ms (2.93x)`, `M=8: 164.20 ms (4.94x)`).
    pub const fn tiberius_regime_a() -> Self {
        Self {
            costs_ms: [0.0, 33.21, 66.41, 85.16, 97.43, 115.45, 133.43, 148.82, 164.20],
            ema_alpha: 0.10,
        }
    }

    /// Live-calibrated Round-2 Regime B curve (post `_R4` 22 GiB + `sm_75` R2 + Global `vcache`
    /// measured on `tiberius`: `M=1: 33.79 ms (1.00x)`, `M=2: 54.92 ms (1.63x)`,
    /// `M=3: 63.97 ms (1.89x)`, `M=4: 73.76 ms (2.18x)`, `M=6: 100.94 ms (2.99x)`, `M=8: 124.94 ms (3.70x)`).
    pub const fn tiberius_regime_b() -> Self {
        Self {
            costs_ms: [0.0, 33.79, 54.92, 63.97, 73.76, 87.35, 100.94, 112.94, 124.94],
            ema_alpha: 0.10,
        }
    }

    #[inline]
    pub fn cost_ms(&self, m: usize) -> f32 {
        let idx = m.clamp(1, DSV41_MAX_SPEC_M);
        self.costs_ms[idx].max(1e-3)
    }

    /// Update the live cost model from an observed verification step of batch size `m`.
    ///
    /// Preserves ratio invariance: when `M=1` updates (e.g. cold-to-warm or context-length shift),
    /// `M=2..=8` scale proportionally so `T(M)/T(1)` ratios never invert while `M>1` is unobserved.
    pub fn observe_ms(&mut self, m: usize, elapsed_ms: f32) {
        if m == 0 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let a = self.ema_alpha.clamp(0.01, 0.5);
        if m == 1 {
            let old_t1 = self.costs_ms[1].max(1e-3);
            let new_t1 = (1.0 - a) * old_t1 + a * elapsed_ms;
            let scale = (new_t1 / old_t1).clamp(0.5, 2.0);
            self.costs_ms[1] = new_t1;
            for k in 2..=DSV41_MAX_SPEC_M {
                self.costs_ms[k] = (self.costs_ms[k] * scale).max(new_t1 * (1.0 + 0.15 * (k - 1) as f32));
            }
        } else {
            let t1 = self.costs_ms[1].max(1e-3);
            let floor_ms = t1 * (1.0 + 0.15 * (m - 1) as f32);
            self.costs_ms[m] = ((1.0 - a) * self.costs_ms[m] + a * elapsed_ms).max(floor_ms);
            // Enforce smooth monotonicity across M=2..=8 so one cold/warm outlier cannot starve neighbors.
            let min_step = 0.12 * t1;
            for k in (m + 1)..=DSV41_MAX_SPEC_M {
                if self.costs_ms[k] < self.costs_ms[k - 1] + min_step {
                    self.costs_ms[k] = self.costs_ms[k - 1] + min_step;
                }
            }
            for k in (2..m).rev() {
                if self.costs_ms[k] > self.costs_ms[k + 1] - min_step {
                    self.costs_ms[k] = (self.costs_ms[k + 1] - min_step)
                        .max(t1 * (1.0 + 0.15 * (k - 1) as f32));
                }
            }
        }
    }

    /// Compute exact expected accepted+bonus tokens `1 + sum_{j=1..k} prod_{i=1..j} p_hat_i`.
    #[inline]
    pub fn expected_tokens(p_hats: &[f32], k: usize) -> f32 {
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        for &p in p_hats.iter().take(k) {
            survival *= p.clamp(0.0, 1.0);
            expected += survival;
        }
        expected
    }

    /// Economic optimal draft depth:
    /// `K* = argmax_{k in 0..=max_k} E[tokens(k)] / (T_draft + T_verify(k + 1))`.
    ///
    /// Returns `(k_star, expected_speedup_ratio)`. Returns `(0, 1.0)` whenever the best
    /// candidate speedup is strictly below `min_speedup` (e.g. `1.02`), guaranteeing zero regression.
    pub fn optimal_k(
        &self,
        p_hats: &[f32],
        draft_overhead_ms: f32,
        min_speedup: f32,
    ) -> (usize, f32) {
        let t1 = self.cost_ms(1);
        let max_k = p_hats.len().min(SUFFIX_MAX_K);
        if max_k == 0 {
            return (0, 1.0);
        }

        let mut best_k = 0usize;
        let mut best_speedup = 1.0f32;
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;

        for k in 1..=max_k {
            survival *= p_hats[k - 1].clamp(0.0, 1.0);
            expected += survival;
            let total_ms = draft_overhead_ms.max(0.0) + self.cost_ms(k + 1);
            let speedup = (expected / total_ms) * t1;
            if speedup > best_speedup {
                best_speedup = speedup;
                best_k = k;
            }
        }

        if best_speedup >= min_speedup {
            (best_k, best_speedup)
        } else {
            (0, 1.0)
        }
    }
}

impl Default for VerifyCostModel {
    fn default() -> Self {
        Self::tiberius_regime_a()
    }
}

#[derive(Clone, Debug)]
pub struct SuffixDraftConfig {
    /// Minimum required expected speedup vs `M=1` baseline before drafting (`default: 1.02`).
    pub min_speedup: f32,
    /// Maximum draft tokens per verify step (`1..=7`, default: `7`).
    pub max_k: usize,
    /// Minimum suffix match length to even consider drafting (`default: 2`; short matches still
    /// face heavy Dirichlet shrinkage and economic gating).
    pub min_match_len: usize,
    /// Draft lookup overhead in ms passed to economic objective (`default: 0.05 ms`).
    pub draft_overhead_ms: f32,
    /// Relative weight boost for occurrences inside the active request vs prior session turns.
    pub active_doc_boost: f32,
    /// Hybrid MoE verification latency curve.
    pub cost_model: VerifyCostModel,
}

impl Default for SuffixDraftConfig {
    fn default() -> Self {
        Self {
            min_speedup: 1.02,
            max_k: SUFFIX_MAX_K,
            min_match_len: 3,
            draft_overhead_ms: 0.05,
            active_doc_boost: 1.5,
            cost_model: VerifyCostModel::default(),
        }
    }
}

/// One proposed speculative token from `SuffixDrafter`, ready for either greedy or lossless
/// stochastic `ti_sched::specinfer_verify_step` verification.
#[derive(Clone, Debug, PartialEq)]
pub struct SuffixDraftToken {
    pub token_id: i32,
    /// Estimated single-step continuation probability `p_hat_i`.
    pub p_hat: f32,
    /// Sparse proposal distribution for `ti_sched::DraftCandidate`:
    /// empty when greedy, or 1-hot `vec![(token_id, 1.0)]` for lossless stochastic SpecInfer.
    pub q_dist: Vec<(i32, f32)>,
}

/// Full output of a `SuffixDrafter::draft` call, including diagnostics for telemetry/cascading.
#[derive(Clone, Debug, Default)]
pub struct SuffixDraftPlan {
    pub tokens: Vec<SuffixDraftToken>,
    pub match_len: usize,
    pub match_support: usize,
    pub expected_speedup: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SuffixDraftStats {
    pub queries: u64,
    pub drafts_emitted: u64,
    pub skipped_low_roi: u64,
    pub tokens_proposed: u64,
    pub tokens_accepted: u64,
}

#[inline]
fn hash2(a: i32, b: i32) -> usize {
    let mut h = (a as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 27)) as usize) & HEAD2_MASK
}

#[inline]
fn hash4(a: i32, b: i32, c: i32, d: i32) -> usize {
    let mut h = (a as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c as u32 as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (d as u32 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 27)) as usize) & HEAD4_MASK
}

/// Match-length-calibrated Dirichlet prior pseudo-count `alpha(L_eff)`.
///
/// Short accidental 2-gram hits get strong shrinkage so `K* = 0` on prose, while longer
/// structural/code/RAG suffix matches (`L >= 4`) converge rapidly toward empirical certainty.
#[inline]
fn dirichlet_prior_alpha(effective_match_len: usize) -> f32 {
    match effective_match_len {
        0 | 1 => 6.0,
        2 => 2.5,
        3 => 1.2,
        4 => 0.45,
        5 => 0.25,
        l => 0.12 * 0.85f32.powi((l - 6).min(16) as i32),
    }
}

/// Rolling 64K-token MoE-aware suffix drafter (`2.0 MiB` RAM, `0 MiB` VRAM).
pub struct SuffixDrafter {
    pub cfg: SuffixDraftConfig,
    tokens: Vec<i32>,
    doc_ids: Vec<u32>,
    slot_pos: Vec<u32>,
    prev2: Vec<u32>,
    prev4: Vec<u32>,
    head2: Vec<u32>,
    head4: Vec<u32>,
    /// Next monotonic global position to write (`0, 1, 2, ...`).
    cur_pos: u32,
    /// Monotonic document/request ID (`>= 1`); prevents matches across unrelated turns.
    current_doc_id: u32,
    /// Online calibration ratio `observed_accept / predicted_p_hat` (EMA, clamped `[0.55, 1.15]`).
    calib_scale: f32,
    pub stats: SuffixDraftStats,
}

impl SuffixDrafter {
    pub fn new(cfg: SuffixDraftConfig) -> Self {
        Self {
            cfg,
            tokens: vec![0; SUFFIX_RING_CAP],
            doc_ids: vec![0; SUFFIX_RING_CAP],
            slot_pos: vec![EMPTY_POS; SUFFIX_RING_CAP],
            prev2: vec![EMPTY_POS; SUFFIX_RING_CAP],
            prev4: vec![EMPTY_POS; SUFFIX_RING_CAP],
            head2: vec![EMPTY_POS; HEAD2_BUCKETS],
            head4: vec![EMPTY_POS; HEAD4_BUCKETS],
            cur_pos: 0,
            current_doc_id: 1,
            calib_scale: 1.0,
            stats: SuffixDraftStats::default(),
        }
    }

    /// Exact heap footprint of the rolling 64K suffix index in bytes (`~2.0 MiB`, strictly `<16 MiB`).
    pub fn memory_bytes(&self) -> usize {
        self.tokens.capacity() * core::mem::size_of::<i32>()
            + self.doc_ids.capacity() * core::mem::size_of::<u32>()
            + self.slot_pos.capacity() * core::mem::size_of::<u32>()
            + self.prev2.capacity() * core::mem::size_of::<u32>()
            + self.prev4.capacity() * core::mem::size_of::<u32>()
            + self.head2.capacity() * core::mem::size_of::<u32>()
            + self.head4.capacity() * core::mem::size_of::<u32>()
    }

    /// Start a fresh document/turn boundary in the rolling 64K cache (retaining prior session history).
    pub fn begin_sequence(&mut self) {
        self.current_doc_id = self.current_doc_id.wrapping_add(1);
        if self.current_doc_id == 0 {
            // Avoid doc_id == 0 sentinel on u32 wraparound.
            self.doc_ids.fill(0);
            self.current_doc_id = 1;
        }
    }

    /// Clear the entire rolling session cache.
    pub fn clear_session(&mut self) {
        self.doc_ids.fill(0);
        self.slot_pos.fill(EMPTY_POS);
        self.prev2.fill(EMPTY_POS);
        self.prev4.fill(EMPTY_POS);
        self.head2.fill(EMPTY_POS);
        self.head4.fill(EMPTY_POS);
        self.cur_pos = 0;
        self.current_doc_id = 1;
        self.calib_scale = 1.0;
    }

    #[inline]
    fn is_live_pos(&self, pos: u32) -> bool {
        if pos == EMPTY_POS || pos >= self.cur_pos {
            return false;
        }
        let age = self.cur_pos - pos;
        if (age as usize) > SUFFIX_RING_CAP {
            return false;
        }
        let idx = (pos as usize) & SUFFIX_RING_MASK;
        self.slot_pos[idx] == pos && self.doc_ids[idx] != 0
    }

    #[inline]
    fn token_at(&self, pos: u32) -> i32 {
        self.tokens[(pos as usize) & SUFFIX_RING_MASK]
    }

    #[inline]
    fn doc_at(&self, pos: u32) -> u32 {
        self.doc_ids[(pos as usize) & SUFFIX_RING_MASK]
    }

    /// Append one committed token into the rolling 64K suffix index in `O(1)` time.
    #[inline]
    pub fn push_token(&mut self, tok: i32) {
        // Guard against u32 overflow after ~4B tokens by resetting cleanly.
        if self.cur_pos >= u32::MAX - 2 {
            self.clear_session();
        }
        let pos = self.cur_pos;
        let idx = (pos as usize) & SUFFIX_RING_MASK;
        let doc = self.current_doc_id;
        self.tokens[idx] = tok;
        self.doc_ids[idx] = doc;
        self.slot_pos[idx] = pos;
        self.prev2[idx] = EMPTY_POS;
        self.prev4[idx] = EMPTY_POS;
        self.cur_pos = pos + 1;

        if pos >= 1 && self.is_live_pos(pos - 1) && self.doc_at(pos - 1) == doc {
            let t1 = self.token_at(pos - 1);
            let h2 = hash2(t1, tok);
            self.prev2[idx] = self.head2[h2];
            self.head2[h2] = pos;

            if pos >= 3
                && self.is_live_pos(pos - 3)
                && self.doc_at(pos - 3) == doc
                && self.doc_at(pos - 2) == doc
            {
                let t3 = self.token_at(pos - 3);
                let t2 = self.token_at(pos - 2);
                let h4 = hash4(t3, t2, t1, tok);
                self.prev4[idx] = self.head4[h4];
                self.head4[h4] = pos;
            }
        }
    }

    /// Ingest a slice of committed tokens (e.g. prompt or newly accepted generation tokens).
    pub fn extend_tokens(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push_token(t);
        }
    }

    /// Feed observed speculative verification feedback back into online calibration.
    pub fn record_verification_outcome(
        &mut self,
        proposed_p_hats: &[f32],
        accepted_draft: usize,
        verify_ms: Option<f32>,
    ) {
        let m = proposed_p_hats.len();
        if m == 0 {
            return;
        }
        self.stats.tokens_proposed += m as u64;
        self.stats.tokens_accepted += accepted_draft as u64;

        if let Some(ms) = verify_ms {
            self.cfg.cost_model.observe_ms(m + 1, ms);
        }

        let pred_acc = (VerifyCostModel::expected_tokens(proposed_p_hats, m) - 1.0).max(0.05);
        let obs_ratio = (accepted_draft as f32 / pred_acc).clamp(0.4, 1.35);
        self.calib_scale = (0.92 * self.calib_scale + 0.08 * obs_ratio).clamp(0.55, 1.15);
    }

    /// Draft up to `max_draft` tokens following `context_tail` + `anchor_tok`.
    ///
    /// - `context_tail`: committed sequence tokens `[..., t_{A-2}, t_{A-1}]` (does NOT need to
    ///   include `anchor_tok`; only the last 64 tokens are inspected).
    /// - `anchor_tok`: the token at position `A` whose continuation `A+1..A+K` we are drafting.
    /// - `temperature`, `top_k`: target sampling parameters (`is_greedy = temperature <= 0.0 || top_k == 1`).
    ///   When stochastic, every draft token carries a 1-hot `q_dist = vec![(tok, 1.0)]` for
    ///   100% lossless `ti_sched::specinfer_verify_step`.
    pub fn draft(
        &mut self,
        context_tail: &[i32],
        anchor_tok: i32,
        max_draft: usize,
        temperature: f32,
        top_k: usize,
    ) -> SuffixDraftPlan {
        self.stats.queries += 1;
        let max_k = max_draft.min(self.cfg.max_k).min(SUFFIX_MAX_K);
        if max_k == 0 || self.cur_pos < 2 || context_tail.is_empty() {
            return SuffixDraftPlan::default();
        }

        // Assemble bounded query suffix `[..., prev_tok, anchor_tok]` on the stack (0 heap allocs!).
        let tail_keep = context_tail.len().min(MAX_MATCH_BACKTRACK - 1);
        let tail_slice = &context_tail[context_tail.len() - tail_keep..];
        let mut query = [0i32; MAX_MATCH_BACKTRACK];
        query[..tail_keep].copy_from_slice(tail_slice);
        query[tail_keep] = anchor_tok;
        let qlen = tail_keep + 1;
        if qlen < self.cfg.min_match_len.max(2) {
            return SuffixDraftPlan::default();
        }

        // Collect candidate occurrences `(pos, match_len, weight)` in stack scratch (0 allocs).
        let mut hits: [(u32, usize, f32); MAX_SCAN_4GRAM] = [(0, 0, 0.0); MAX_SCAN_4GRAM];
        let mut n_hits = 0usize;
        let mut max_match = 0usize;

        // Fast path: 4-gram suffix hash lookup (typically 0..8 occurrences -> <1 us).
        if qlen >= 4 {
            let h4 = hash4(
                query[qlen - 4],
                query[qlen - 3],
                query[qlen - 2],
                query[qlen - 1],
            );
            let mut pos = self.head4[h4];
            let mut steps = 0usize;
            while pos != EMPTY_POS && steps < MAX_SCAN_4GRAM {
                steps += 1;
                if !self.is_live_pos(pos) {
                    break;
                }
                let next_chain = self.prev4[(pos as usize) & SUFFIX_RING_MASK];
                // Need at least 1 valid continuation token inside the same document.
                if pos + 1 < self.cur_pos
                    && self.is_live_pos(pos + 1)
                    && self.doc_at(pos + 1) == self.doc_at(pos)
                {
                    let mlen = self.measure_suffix_match(pos, &query[..qlen]);
                    if mlen >= 4 {
                        if mlen > max_match {
                            max_match = mlen;
                        }
                        if n_hits < MAX_SCAN_4GRAM {
                            let w = self.occurrence_weight(pos, mlen);
                            hits[n_hits] = (pos, mlen, w);
                            n_hits += 1;
                        }
                    }
                }
                pos = next_chain;
            }
        }

        // Fallback to 2-gram lookup when no 4-gram match was found (allows 2-3 gram hits if
        // heavily corroborated across the session and economically profitable).
        if n_hits == 0 {
            let h2 = hash2(query[qlen - 2], query[qlen - 1]);
            let mut pos = self.head2[h2];
            let mut steps = 0usize;
            while pos != EMPTY_POS && steps < MAX_SCAN_2GRAM {
                steps += 1;
                if !self.is_live_pos(pos) {
                    break;
                }
                let next_chain = self.prev2[(pos as usize) & SUFFIX_RING_MASK];
                if pos + 1 < self.cur_pos
                    && self.is_live_pos(pos + 1)
                    && self.doc_at(pos + 1) == self.doc_at(pos)
                {
                    let mlen = self.measure_suffix_match(pos, &query[..qlen]);
                    if mlen >= self.cfg.min_match_len.max(2) {
                        if mlen > max_match {
                            max_match = mlen;
                        }
                        if n_hits < MAX_SCAN_4GRAM {
                            let w = self.occurrence_weight(pos, mlen);
                            hits[n_hits] = (pos, mlen, w);
                            n_hits += 1;
                        }
                    }
                }
                pos = next_chain;
            }
        }

        if n_hits == 0 || max_match < self.cfg.min_match_len {
            self.stats.skipped_low_roi += 1;
            return SuffixDraftPlan::default();
        }

        // Retain occurrences matching at the longest match length (for long matches `>= 6`,
        // allow 1-token tolerance only if strictly shorter matches exist? No: exact longest-match
        // suffix-tree node matches Arctic-Inference SuffixDecoding cleanly).
        let min_keep_len = max_match;
        let mut active: [(u32, f32); MAX_SCAN_4GRAM] = [(0, 0.0); MAX_SCAN_4GRAM];
        let mut n_active = 0usize;
        for &(pos, mlen, w) in &hits[..n_hits] {
            if mlen >= min_keep_len {
                active[n_active] = (pos, w);
                n_active += 1;
            }
        }
        let initial_support = n_active;

        let is_greedy = temperature <= 0.0 || top_k == 1;
        let temp_factor = if is_greedy {
            1.0f32
        } else {
            1.0f32 / (1.0f32 + 0.35 * temperature.max(0.0))
        };

        // Descend the implicit suffix tree for `step = 0..max_k`, tracking surviving paths and
        // empirical branching probabilities `p_hat[step]`.
        let mut cand_toks = [0i32; SUFFIX_MAX_K];
        let mut cand_phats = [0.0f32; SUFFIX_MAX_K];
        let mut cand_len = 0usize;

        for step in 0..max_k {
            // Accumulate weighted next-token counts on stack (<= MAX_SCAN_4GRAM distinct tokens).
            let mut counts: [(i32, f32); MAX_SCAN_4GRAM] = [(0, 0.0); MAX_SCAN_4GRAM];
            let mut n_distinct = 0usize;
            let mut total_w = 0.0f32;

            for &(base_pos, w) in &active[..n_active] {
                let next_pos = base_pos + 1 + step as u32;
                if next_pos >= self.cur_pos
                    || !self.is_live_pos(next_pos)
                    || self.doc_at(next_pos) != self.doc_at(base_pos)
                {
                    continue;
                }
                let tok = self.token_at(next_pos);
                total_w += w;
                let mut found = false;
                for c in &mut counts[..n_distinct] {
                    if c.0 == tok {
                        c.1 += w;
                        found = true;
                        break;
                    }
                }
                if !found && n_distinct < MAX_SCAN_4GRAM {
                    counts[n_distinct] = (tok, w);
                    n_distinct += 1;
                }
            }

            if n_distinct == 0 || total_w <= 0.0 {
                break;
            }

            // Pick highest-weight continuation (tie-break by most recent occurrence order).
            let mut best_tok = counts[0].0;
            let mut best_w = counts[0].1;
            for &(tok, w) in &counts[1..n_distinct] {
                if w > best_w {
                    best_w = w;
                    best_tok = tok;
                }
            }

            let alpha = dirichlet_prior_alpha(max_match + step);
            let p_hat = ((best_w / (total_w + alpha)) * self.calib_scale * temp_factor)
                .clamp(0.0, 0.98);

            cand_toks[cand_len] = best_tok;
            cand_phats[cand_len] = p_hat;
            cand_len += 1;

            // Filter surviving paths in-place to follow `best_tok` down the suffix tree.
            let mut new_active = 0usize;
            for i in 0..n_active {
                let (base_pos, w) = active[i];
                let next_pos = base_pos + 1 + step as u32;
                if next_pos < self.cur_pos
                    && self.is_live_pos(next_pos)
                    && self.doc_at(next_pos) == self.doc_at(base_pos)
                    && self.token_at(next_pos) == best_tok
                {
                    active[new_active] = (base_pos, w);
                    new_active += 1;
                }
            }
            n_active = new_active;
            if n_active == 0 {
                break;
            }
        }

        if cand_len == 0 {
            self.stats.skipped_low_roi += 1;
            return SuffixDraftPlan::default();
        }

        let (k_star, expected_speedup) = self.cfg.cost_model.optimal_k(
            &cand_phats[..cand_len],
            self.cfg.draft_overhead_ms,
            self.cfg.min_speedup,
        );

        if k_star == 0 {
            self.stats.skipped_low_roi += 1;
            return SuffixDraftPlan {
                tokens: Vec::new(),
                match_len: max_match,
                match_support: initial_support,
                expected_speedup: 1.0,
            };
        }

        self.stats.drafts_emitted += 1;
        let mut tokens = Vec::with_capacity(k_star);
        for i in 0..k_star {
            let tid = cand_toks[i];
            tokens.push(SuffixDraftToken {
                token_id: tid,
                p_hat: cand_phats[i],
                q_dist: if is_greedy {
                    Vec::new()
                } else {
                    vec![(tid, 1.0)]
                },
            });
        }
        SuffixDraftPlan {
            tokens,
            match_len: max_match,
            match_support: initial_support,
            expected_speedup,
        }
    }

    #[inline]
    fn measure_suffix_match(&self, end_pos: u32, query: &[i32]) -> usize {
        let doc = self.doc_at(end_pos);
        let qlen = query.len();
        let mut matched = 0usize;
        while matched < qlen {
            let Some(p) = end_pos.checked_sub(matched as u32) else {
                break;
            };
            if !self.is_live_pos(p) || self.doc_at(p) != doc {
                break;
            }
            if self.token_at(p) != query[qlen - 1 - matched] {
                break;
            }
            matched += 1;
        }
        matched
    }

    #[inline]
    fn occurrence_weight(&self, pos: u32, _mlen: usize) -> f32 {
        let age = self.cur_pos.saturating_sub(pos) as f32;
        let recency = 1.0f32 / (1.0f32 + age / 4096.0f32);
        let doc_boost = if self.doc_at(pos) == self.current_doc_id {
            self.cfg.active_doc_boost
        } else {
            1.0
        };
        recency * doc_boost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn suffix_ram_footprint_is_under_16_mib() {
        let d = SuffixDrafter::new(SuffixDraftConfig::default());
        let bytes = d.memory_bytes();
        assert!(
            bytes < 4 * 1024 * 1024,
            "expected < 4 MiB (budget < 16 MiB), got {bytes} B"
        );
    }

    #[test]
    fn prose_spurious_two_gram_returns_k0_zero_regression() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Prose with unique tokens except a single repeated 2-gram (10, 11) -> 12
        let mut prose: Vec<i32> = (100..600).collect();
        prose[50] = 10;
        prose[51] = 11;
        prose[52] = 12;
        d.extend_tokens(&prose);

        let plan = d.draft(&[999, 998, 10], 11, 7, 0.0, 0);
        assert!(
            plan.tokens.is_empty(),
            "single 2-gram hit in prose must return K=0, got {:?}",
            plan.tokens
        );

        // Ratio invariance: rising M=1 latency must never invert T(M)/T(1) below 1.0!
        let mut cm = VerifyCostModel::tiberius_regime_b();
        for _ in 0..30 {
            cm.observe_ms(1, 95.0);
        }
        assert!(cm.cost_ms(2) > cm.cost_ms(1) * 1.3);
        assert!(cm.cost_ms(4) > cm.cost_ms(1) * 1.8);
    }

    #[test]
    fn code_and_rag_exact_match_drafts_economically_optimal_k() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Simulate a prompt containing a Rust function signature + body
        let code: Vec<i32> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ];
        d.extend_tokens(&code);

        // Query ending with tokens [3,4,5,6,7,8] -> expects [9,10,11,...]
        let plan = d.draft(&[3, 4, 5, 6, 7], 8, 7, 0.0, 0);
        assert_eq!(plan.match_len, 6);
        assert!(
            plan.tokens.len() >= 3,
            "expected >=3 draft tokens for exact 6-gram code match, got {}",
            plan.tokens.len()
        );
        assert!(plan.expected_speedup >= 1.02);
        for (i, dt) in plan.tokens.iter().enumerate() {
            assert_eq!(dt.token_id, 9 + i as i32);
            assert!(dt.q_dist.is_empty(), "greedy mode leaves q_dist empty");
        }
    }

    #[test]
    fn stochastic_mode_emits_exact_one_hot_q_dist_for_lossless_specinfer() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let seq: Vec<i32> = (1000..1030).collect();
        d.extend_tokens(&seq);
        d.extend_tokens(&seq); // strong support

        let plan = d.draft(&[1002, 1003, 1004, 1005, 1006, 1007], 1008, 5, 0.7, 40);
        assert!(!plan.tokens.is_empty());
        for (i, dt) in plan.tokens.iter().enumerate() {
            assert_eq!(dt.token_id, 1009 + i as i32);
            assert_eq!(dt.q_dist, vec![(dt.token_id, 1.0)]);
        }
    }

    #[test]
    fn cross_session_64k_cache_works_and_never_bridges_doc_boundaries() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Turn 1: ends with [50, 51, 52, 53, 54, 55]
        d.extend_tokens(&[50, 51, 52, 53, 54, 55]);
        // Turn 2: starts with [900, 901] — must NOT be treated as continuation of 55!
        d.begin_sequence();
        d.extend_tokens(&[900, 901, 902, 903, 904, 905]);

        let plan_boundary = d.draft(&[50, 51, 52, 53, 54], 55, 5, 0.0, 0);
        assert!(
            plan_boundary.tokens.is_empty(),
            "must never draft across document boundary"
        );

        // Turn 3: queries Turn 1 prefix [50..53] -> SHOULD find Turn 1 continuation [54, 55]!
        d.begin_sequence();
        let plan_cross = d.draft(&[50, 51, 52], 53, 5, 0.0, 0);
        assert_eq!(plan_cross.match_len, 4);
        if !plan_cross.tokens.is_empty() {
            assert_eq!(plan_cross.tokens[0].token_id, 54);
        }
    }

    #[test]
    fn ring_wraparound_evicts_stale_entries_cleanly() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Push a distinctive pattern at offset 0..16
        let old_pat: Vec<i32> = (70_000..70_016).collect();
        d.extend_tokens(&old_pat);
        // Overwrite the entire 64K ring with fresh tokens
        d.begin_sequence();
        for i in 0..(SUFFIX_RING_CAP + 128) {
            d.push_token((i % 50_000) as i32);
        }
        // Old pattern must be completely evicted (zero stale/corrupt hits!)
        let plan = d.draft(&[70_000, 70_001, 70_002, 70_003, 70_004], 70_005, 5, 0.0, 0);
        assert!(plan.tokens.is_empty());
        assert_eq!(plan.match_len, 0);
    }

    #[test]
    fn empirical_branching_and_online_calibration_adapt_k_star() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Insert 4 occurrences of [1,2,3,4,5,6] followed by 4 different tokens (high entropy branch!)
        for branch in [101, 102, 103, 104] {
            d.begin_sequence();
            d.extend_tokens(&[1, 2, 3, 4, 5, 6, branch, 200, 201]);
        }
        let plan = d.draft(&[1, 2, 3, 4, 5], 6, 5, 0.0, 0);
        assert!(
            plan.tokens.is_empty(),
            "4-way split (p_hat ~= 0.25) must be gated to K=0 by MoE verify cost"
        );

        // Online calibration responds to repeated rejections by lowering calib_scale
        let initial_calib = d.calib_scale;
        for _ in 0..10 {
            d.record_verification_outcome(&[0.9, 0.9, 0.9], 0, Some(100.0));
        }
        assert!(d.calib_scale < initial_calib);
    }

    #[test]
    fn latency_under_50_microseconds_at_full_64k_session_capacity() {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
        // Fill the entire 64K rolling session buffer with realistic semi-repetitive code-like tokens
        let mut state = 0x5EED_CAFE_1234_5678u64;
        for i in 0..SUFFIX_RING_CAP {
            if i % 1024 == 0 {
                d.begin_sequence();
            }
            // Mix structured motifs + random tokens to stress hash chains
            let tok = if (i % 64) < 12 {
                1000 + (i % 64) as i32
            } else {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % 32_000) as i32
            };
            d.push_token(tok);
        }

        let query_hit = [1000, 1001, 1002, 1003, 1004, 1005];
        let query_miss = [99_101, 99_102, 99_103, 99_104, 99_105, 99_106];

        let iters = 1000usize;
        let t0 = Instant::now();
        let mut total_drafted = 0usize;
        for i in 0..iters {
            let plan = if (i & 1) == 0 {
                d.draft(&query_hit, 1006, 7, 0.0, 0)
            } else {
                d.draft(&query_miss, 99_107, 7, 0.0, 0)
            };
            total_drafted += plan.tokens.len();
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        assert!(total_drafted > 0, "hit queries should emit drafts");
        assert!(
            avg_us < 50.0,
            "suffix draft avg latency {avg_us:.2} us exceeded 50 us budget"
        );
    }
}
