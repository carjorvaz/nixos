//! Single-slot `ti_sched::ModelRunner` adapter over `ti_dsv41::Dsv41Runtime`
//! with exact + sliding-window-safe prefix KV cache reuse and Prometheus metrics.

use ti_dsv41::runtime::Dsv41Runtime;
use ti_kv::SeqKvState;
use ti_sched::{ModelRunner, RunnerStepMetrics};

pub struct Dsv41ModelRunner {
    pub rt: Dsv41Runtime,
    kv_tokens: Vec<i32>,
    in_use: bool,
    last_step_metrics: RunnerStepMetrics,
}

impl Dsv41ModelRunner {
    pub fn new(rt: Dsv41Runtime) -> Self {
        Self {
            rt,
            kv_tokens: Vec::new(),
            in_use: false,
            last_step_metrics: RunnerStepMetrics::default(),
        }
    }

    /// Compute the maximum safely reusable prefix length for `prompt_tokens` against
    /// the tokens currently resident in `self.rt.kv`.
    ///
    /// Guarantees zero KV corruption:
    /// - Exact continuation (`lcp == kv_len`): all raw ring slots, compressed caches,
    ///   and pending `r2` pair state remain 100% intact.
    /// - Rewind (`lcp < kv_len`): requires rounding down to an even boundary (`even_lcp`)
    ///   so `state_kv_r2` has no pending odd-token state, AND verifying that tokens written
    ///   in `[even_lcp..kv_len)` never wrapped around `raw_ring_size` onto any slot needed
    ///   by positions `>= even_lcp` (within `sliding_window`).
    fn compute_safe_prefix_reuse(
        kv_tokens: &[i32],
        prompt_tokens: &[i32],
        sliding_window: usize,
        raw_ring_size: usize,
    ) -> usize {
        if kv_tokens.is_empty() || prompt_tokens.len() <= 1 {
            return 0;
        }
        // Always leave at least 1 trailing prompt token so forward_chunk produces next-token logits.
        let max_k = kv_tokens.len().min(prompt_tokens.len() - 1);
        let mut lcp = 0usize;
        while lcp < max_k && kv_tokens[lcp] == prompt_tokens[lcp] {
            lcp += 1;
        }
        if lcp == 0 {
            return 0;
        }
        if lcp == kv_tokens.len() {
            return lcp;
        }
        let even_lcp = lcp & !1;
        if even_lcp < 2 {
            return 0;
        }
        // Conservative 2-token margin around sliding_window.
        let q_min = even_lcp.saturating_sub(sliding_window + 2);
        if kv_tokens.len() <= q_min + raw_ring_size {
            even_lcp
        } else {
            0
        }
    }
}

impl ModelRunner for Dsv41ModelRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.rt.ctx.set_current()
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
        if self.in_use {
            return Err("Dsv41ModelRunner single KV slot is busy".to_string());
        }
        if prompt_tokens.len() >= self.rt.max_ctx {
            return Err(format!(
                "prompt length {} exceeds Dsv41 max_ctx {}",
                prompt_tokens.len(),
                self.rt.max_ctx
            ));
        }
        let reuse = Self::compute_safe_prefix_reuse(
            &self.kv_tokens,
            prompt_tokens,
            self.rt.cfg.sliding_window,
            self.rt.kv.raw_ring_size,
        );
        if reuse == 0 {
            self.rt.reset()?;
            self.kv_tokens.clear();
        } else if reuse < self.kv_tokens.len() {
            self.rt.rewind_kv_even(reuse)?;
            self.kv_tokens.truncate(reuse);
        }
        debug_assert_eq!(self.rt.kv.seq_len, reuse);
        debug_assert_eq!(self.kv_tokens.len(), reuse);
        self.in_use = true;
        Ok(SeqKvState {
            swa_ring_id: 0,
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
                "Dsv41 KV capacity exceeded: {} + {} > {}",
                seq.seq_len, add_tokens, self.rt.max_ctx
            ));
        }
        let start = seq.seq_len;
        seq.seq_len += add_tokens;
        Ok((start..seq.seq_len).map(|p| (p, p)).collect())
    }

    fn commit_prefix(&mut self, _seq: &SeqKvState, _full_tokens: &[i32]) {
        // Prefix state is already tracked live in `self.kv_tokens` and `self.rt.kv`.
    }

    fn free_seq(&mut self, _seq: SeqKvState) {
        // Keep `self.kv_tokens` and GPU KV resident for subsequent turn prefix reuse.
        self.in_use = false;
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let pos0 = positions[0] as usize;
        if pos0 != self.rt.kv.seq_len {
            return Err(format!(
                "Dsv41ModelRunner position mismatch: expected {}, got {pos0}",
                self.rt.kv.seq_len
            ));
        }
        let full_history = tok_histories[tokens.len() - 1];
        let want_logits = !logit_rows.is_empty();
        if want_logits && (logit_rows.len() != 1 || logit_rows[0] != tokens.len() - 1) {
            return Err(format!(
                "Dsv41ModelRunner expects logit_rows=[last] for single-slot execution, got {logit_rows:?}"
            ));
        }

        let prev_hits = self.rt.vcache.hits;
        let prev_accesses = self.rt.vcache.accesses;
        let prev_engram = self.rt.stats.engram_us;
        let prev_attn = self.rt.stats.attn_us;
        let prev_cpu_moe = self.rt.stats.cpu_moe_us;
        let prev_moe = self.rt.stats.moe_us;
        let prev_trunk = self.rt.stats.trunk_us;

        let logits = self
            .rt
            .forward_chunk(tokens, full_history, pos0, want_logits)?;
        self.kv_tokens.extend_from_slice(tokens);

        let d_hits = self.rt.vcache.hits.saturating_sub(prev_hits);
        let d_acc = self.rt.vcache.accesses.saturating_sub(prev_accesses);
        let d_cpu_moe = self.rt.stats.cpu_moe_us.saturating_sub(prev_cpu_moe);
        let d_moe = self.rt.stats.moe_us.saturating_sub(prev_moe);
        self.last_step_metrics = RunnerStepMetrics {
            vram_hits: d_hits,
            cpu_misses: d_acc.saturating_sub(d_hits),
            engram_us: self.rt.stats.engram_us.saturating_sub(prev_engram),
            attn_router_us: self.rt.stats.attn_us.saturating_sub(prev_attn),
            cpu_moe_us: d_cpu_moe,
            gpu_moe_us: d_moe.saturating_sub(d_cpu_moe),
            up_post_us: 0,
            head_us: self.rt.stats.trunk_us.saturating_sub(prev_trunk),
            vcache_slots: self.rt.vcache.resident_experts as u64,
            vcache_promotes_total: self.rt.vcache.swaps,
        };

        Ok(logits.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_reuse_rules_prevent_ring_wrap_and_odd_r2_corruption() {
        // Exact continuation (even or odd) is always safe (leaving >= 1 token to run)
        assert_eq!(
            Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3, 4], 512, 800),
            3
        );
        // Same exact prompt leaves 1 trailing token -> rewinds to even prefix 2
        assert_eq!(
            Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3], 512, 800),
            2
        );
        // Rewind within unwrapped ring (len <= 800): rounds down to even lcp
        let kv: Vec<i32> = (0..100).collect();
        let mut p: Vec<i32> = (0..45).collect();
        p.push(999);
        assert_eq!(
            Dsv41ModelRunner::compute_safe_prefix_reuse(&kv, &p, 512, 800),
            44
        );
        // Rewind on long context within ring slack (kv_len - lcp < 800 - 514 = 286)
        let kv_long: Vec<i32> = (0..2050).collect();
        let mut p_long: Vec<i32> = (0..2001).collect();
        p_long.push(9999);
        assert_eq!(
            Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_long, &p_long, 512, 800),
            2000
        );
        // Rewind where ring wrapped and overwrote needed window -> returns 0 (safe full reset)
        let kv_wrap: Vec<i32> = (0..2400).collect();
        let mut p_wrap: Vec<i32> = (0..2001).collect();
        p_wrap.push(9999);
        assert_eq!(
            Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_wrap, &p_wrap, 512, 800),
            0
        );
    }
}
