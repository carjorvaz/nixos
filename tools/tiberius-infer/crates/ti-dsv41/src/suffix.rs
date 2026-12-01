use crate::kv::DSV41_MAX_SPEC_M;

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

pub const SUFFIX_MAX_K: usize = DSV41_MAX_SPEC_M - 1;

#[derive(Clone, Debug)]
pub struct VerifyCostModel {
    pub costs_ms: [f32; DSV41_MAX_SPEC_M + 1],
    pub ema_alpha: f32,
}

impl VerifyCostModel {
    pub const fn tiberius_regime_a() -> Self {
        Self {
            costs_ms: [0.0, 33.21, 66.41, 85.16, 97.43, 115.45, 133.43, 148.82, 164.20],
            ema_alpha: 0.10,
        }
    }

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

    pub fn observe_ms(&mut self, m: usize, elapsed_ms: f32) {
        const PRIOR_RATIOS: [f32; DSV41_MAX_SPEC_M + 1] = [
            0.0,
            1.0,
            54.92 / 33.79,
            63.97 / 33.79,
            73.76 / 33.79,
            87.35 / 33.79,
            100.94 / 33.79,
            112.94 / 33.79,
            124.94 / 33.79,
        ];
        if m == 0 || m > DSV41_MAX_SPEC_M || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let a = self.ema_alpha.clamp(0.01, 0.5);
        if m == 1 {
            let old_t1 = self.costs_ms[1].max(1e-3);
            let clamped = elapsed_ms.clamp(0.25 * old_t1, 3.0 * old_t1);
            let new_t1 = (1.0 - a) * old_t1 + a * clamped;
            let scale = (new_t1 / old_t1).clamp(0.5, 2.0);
            self.costs_ms[1] = new_t1;
            for k in 2..=DSV41_MAX_SPEC_M {
                let floor_ms = new_t1 * (1.0 + 0.15 * (k - 1) as f32);
                let ceil_ms = new_t1 * (1.0 + 0.65 * (k - 1) as f32);
                let scaled = self.costs_ms[k] * scale;
                let prior = new_t1 * PRIOR_RATIOS[k];
                self.costs_ms[k] = (0.97 * scaled + 0.03 * prior).clamp(floor_ms, ceil_ms);
            }
        } else {
            let t1 = self.costs_ms[1].max(1e-3);
            let prev = self.costs_ms[m].max(1e-3);
            let clamped = elapsed_ms.clamp(0.35 * prev, 2.0 * prev);
            let floor_ms = t1 * (1.0 + 0.15 * (m - 1) as f32);
            let ceil_ms = t1 * (1.0 + 0.65 * (m - 1) as f32);
            self.costs_ms[m] = ((1.0 - a) * prev + a * clamped).clamp(floor_ms, ceil_ms);
            let min_step = 0.12 * t1;
            for k in (m + 1)..=DSV41_MAX_SPEC_M {
                let k_ceil = t1 * (1.0 + 0.65 * (k - 1) as f32);
                if self.costs_ms[k] < self.costs_ms[k - 1] + min_step {
                    self.costs_ms[k] = (self.costs_ms[k - 1] + min_step).min(k_ceil);
                }
            }
            for k in (2..m).rev() {
                let k_floor = t1 * (1.0 + 0.15 * (k - 1) as f32);
                if self.costs_ms[k] > self.costs_ms[k + 1] - min_step {
                    self.costs_ms[k] = (self.costs_ms[k + 1] - min_step).max(k_floor);
                }
            }
        }
    }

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
    pub min_speedup: f32,
    pub max_k: usize,
    pub min_match_len: usize,
    pub draft_overhead_ms: f32,
    pub active_doc_boost: f32,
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

#[derive(Clone, Debug, PartialEq)]
pub struct SuffixDraftToken {
    pub token_id: i32,
    pub p_hat: f32,
    pub q_dist: Vec<(i32, f32)>,
}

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

pub struct SuffixDrafter {
    pub cfg: SuffixDraftConfig,
    tokens: Vec<i32>,
    doc_ids: Vec<u32>,
    slot_pos: Vec<u32>,
    prev2: Vec<u32>,
    prev4: Vec<u32>,
    head2: Vec<u32>,
    head4: Vec<u32>,
    cur_pos: u32,
    current_doc_id: u32,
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

    #[inline]
    pub fn calib_scale(&self) -> f32 {
        self.calib_scale
    }

    pub fn memory_bytes(&self) -> usize {
        self.tokens.capacity() * core::mem::size_of::<i32>()
            + self.doc_ids.capacity() * core::mem::size_of::<u32>()
            + self.slot_pos.capacity() * core::mem::size_of::<u32>()
            + self.prev2.capacity() * core::mem::size_of::<u32>()
            + self.prev4.capacity() * core::mem::size_of::<u32>()
            + self.head2.capacity() * core::mem::size_of::<u32>()
            + self.head4.capacity() * core::mem::size_of::<u32>()
    }

    pub fn begin_sequence(&mut self) {
        self.current_doc_id = self.current_doc_id.wrapping_add(1);
        if self.current_doc_id == 0 {
            self.doc_ids.fill(0);
            self.current_doc_id = 1;
        }
    }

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

    #[inline]
    pub fn push_token(&mut self, tok: i32) {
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

    pub fn extend_tokens(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push_token(t);
        }
    }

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

        let tail_keep = context_tail.len().min(MAX_MATCH_BACKTRACK - 1);
        let tail_slice = &context_tail[context_tail.len() - tail_keep..];
        let mut query = [0i32; MAX_MATCH_BACKTRACK];
        query[..tail_keep].copy_from_slice(tail_slice);
        query[tail_keep] = anchor_tok;
        let qlen = tail_keep + 1;
        if qlen < self.cfg.min_match_len.max(2) {
            return SuffixDraftPlan::default();
        }

        let mut hits: [(u32, usize, f32); MAX_SCAN_4GRAM] = [(0, 0, 0.0); MAX_SCAN_4GRAM];
        let mut n_hits = 0usize;
        let mut max_match = 0usize;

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

        let mut cand_toks = [0i32; SUFFIX_MAX_K];
        let mut cand_phats = [0.0f32; SUFFIX_MAX_K];
        let mut cand_len = 0usize;

        for step in 0..max_k {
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
