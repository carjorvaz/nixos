//! Single-slot `ti_sched::ModelRunner` adapter over `ti_dsv41::Dsv41Runtime`
//! with exact + sliding-window-safe prefix KV cache reuse, Phase S0/S1/S3 speculative
//! decoding integration hooks, and Prometheus metrics.

use std::path::Path;
use std::time::Instant;

use ti_dsv41::dspark::{
    dspark_prune_vocab_from_env, plan_dspark_prefill_chunks, CascadeDecision, Dspark1017Runner,
    DsparkBlockOutput, DsparkConfidenceScheduler, HybridDraftCascade, TargetEntropyGate,
};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::runtime::Dsv41Runtime;
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use ti_kv::SeqKvState;
use ti_sched::{DraftCandidate, ModelRunner, RunnerStepMetrics, SamplingParams};

/// Live Phase S0 multi-logit speculative verification (`forward_chunk_spec` + `commit_spec_kv`) is wired.
const RUNTIME_MULTI_LOGIT_SPEC_READY: bool = true;

/// Speculative drafting strategy for `Dsv41ModelRunner` (`TI_DSV41_SPEC_MODE=off|suffix|dspark|hybrid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41SpecMode {
    Off,
    Suffix,
    Dspark,
    Hybrid,
}

impl Dsv41SpecMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "suffix" | "pld" | "s1" => Some(Self::Suffix),
            "dspark" | "s3" => Some(Self::Dspark),
            "hybrid" | "cascade" => Some(Self::Hybrid),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        if let Some(m) = std::env::var("TI_DSV41_SPEC_MODE")
            .ok()
            .and_then(|s| Self::parse(&s))
        {
            return m;
        }
        // If `TI_DSV41_DSPARK_GGUF` is configured without an explicit mode, default to `Hybrid`.
        if std::env::var("TI_DSV41_DSPARK_GGUF")
            .ok()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            return Self::Hybrid;
        }
        Self::Off
    }
}

#[derive(Clone, Debug)]
enum PendingDraftSource {
    None,
    Suffix(Vec<f32>),
    Dspark {
        draft_elapsed_ms: f32,
        used_confs: Vec<f32>,
    },
}

pub struct Dsv41ModelRunner {
    // CRITICAL CUDA RAII ORDER: `dspark` borrows `rt.ctx` and MUST drop BEFORE `rt`!
    pub dspark: Option<Dspark1017Runner>,
    pub rt: Dsv41Runtime,
    pub spec_mode: Dsv41SpecMode,
    pub cascade: HybridDraftCascade,
    kv_tokens: Vec<i32>,
    in_use: bool,
    last_step_metrics: RunnerStepMetrics,
    pending_spec_start_pos: Option<usize>,
    pending_draft_source: PendingDraftSource,
    last_verify_elapsed_ms: Option<f32>,
}

impl Dsv41ModelRunner {
    pub fn new(mut rt: Dsv41Runtime) -> Self {
        let spec_mode = Dsv41SpecMode::from_env();
        let use_regime_a = std::env::var("TI_DSV41_SPEC_REGIME")
            .ok()
            .as_deref()
            .map(|s| s.eq_ignore_ascii_case("a"))
            .unwrap_or(false);
        let cost_model = if use_regime_a {
            VerifyCostModel::tiberius_regime_a()
        } else {
            VerifyCostModel::tiberius_regime_b()
        };
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model,
            ..Default::default()
        });
        let mut dspark_sched = if use_regime_a {
            DsparkConfidenceScheduler::regime_a()
        } else {
            DsparkConfidenceScheduler::regime_b()
        };
        if let Ok(pm) = std::env::var("TI_DSV41_DSPARK_PMIN") {
            if let Ok(v) = pm.parse::<f32>() {
                dspark_sched.p_min_early_stop = v.clamp(0.0, 0.99);
            }
        }

        let want_dspark = matches!(spec_mode, Dsv41SpecMode::Dspark | Dsv41SpecMode::Hybrid);
        let dspark = if want_dspark {
            match std::env::var("TI_DSV41_DSPARK_GGUF") {
                Ok(p) if !p.trim().is_empty() => {
                    let prune = dspark_prune_vocab_from_env();
                    match Dspark1017Runner::load(&mut rt, Path::new(p.trim()), prune) {
                        Ok(runner) => {
                            eprintln!(
                                "[ti-server] loaded DSpark-1017 drafter {} (VRAM={:.1} MiB, eff_vocab={}, routed={:?}, p_min={:.2})",
                                p.trim(),
                                runner.total_vram_bytes as f64 / (1024.0 * 1024.0),
                                runner.eff_vocab_size,
                                runner.model.manifest.routed_quant_type,
                                dspark_sched.p_min_early_stop,
                            );
                            Some(runner)
                        }
                        Err(e) => {
                            eprintln!(
                                "[ti-server] WARNING: failed to load TI_DSV41_DSPARK_GGUF={}: {e}; continuing without DSpark",
                                p.trim()
                            );
                            None
                        }
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let dspark_enabled = dspark.is_some();
        Self {
            dspark,
            rt,
            spec_mode,
            cascade: HybridDraftCascade::new(suffix, dspark_sched, dspark_enabled),
            kv_tokens: Vec::new(),
            in_use: false,
            last_step_metrics: RunnerStepMetrics::default(),
            pending_spec_start_pos: None,
            pending_draft_source: PendingDraftSource::None,
            last_verify_elapsed_ms: None,
        }
    }

    /// Convert a `SuffixDraftPlan` into `ti_sched::DraftCandidate` entries (greedy or 1-hot stochastic).
    pub(crate) fn suffix_plan_to_candidates(plan: &SuffixDraftPlan) -> Vec<DraftCandidate> {
        plan.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    /// Convert a `DsparkBlockOutput` into `ti_sched::DraftCandidate` entries (greedy or lossless pruned `q_dist`).
    pub(crate) fn dspark_output_to_candidates(out: &DsparkBlockOutput) -> Vec<DraftCandidate> {
        out.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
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
        let mut reuse = Self::compute_safe_prefix_reuse(
            &self.kv_tokens,
            prompt_tokens,
            self.rt.cfg.sliding_window,
            self.rt.kv.raw_ring_size,
        );
        // When DSpark is active, only exact continuation preserves `mtp_kv_rings` without slot overwrite;
        // partial rewind cleanly resets both target KV and DSpark's 384 KiB SWA-128 ring.
        if self.dspark.is_some() && reuse < self.kv_tokens.len() {
            reuse = 0;
        }
        if reuse == 0 {
            self.rt.reset()?;
            if let Some(ref mut ds) = self.dspark {
                ds.reset()?;
            }
            self.kv_tokens.clear();
            self.cascade.suffix.begin_sequence();
        } else if reuse < self.kv_tokens.len() {
            self.rt.rewind_kv_even(reuse)?;
            self.kv_tokens.truncate(reuse);
            // Start a new document segment in the rolling 64K suffix ring and seed the reused prefix
            // so suffix queries see the exact active prompt without bridging rolled-back tokens.
            self.cascade.suffix.begin_sequence();
            self.cascade.suffix.extend_tokens(&self.kv_tokens);
        }
        self.cascade.entropy_gate.reset();
        self.pending_spec_start_pos = None;
        self.pending_draft_source = PendingDraftSource::None;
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
        // Keep `self.kv_tokens`, rolling 64K suffix cache, and GPU KV resident for prefix reuse.
        self.pending_spec_start_pos = None;
        self.pending_draft_source = PendingDraftSource::None;
        self.in_use = false;
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        _seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.pending_spec_start_pos = None;
        self.pending_draft_source = PendingDraftSource::None;

        if !RUNTIME_MULTI_LOGIT_SPEC_READY || self.spec_mode == Dsv41SpecMode::Off {
            return Ok(Vec::new());
        }
        let capped_draft = max_draft.min(DSV41_MAX_SPEC_M - 1);
        if capped_draft == 0
            || anchor_pos != self.rt.kv.seq_len
            || !self.rt.kv.is_spec_verify_safe(
                anchor_pos,
                1 + capped_draft,
                self.rt.cfg.sliding_window,
            )
        {
            return Ok(Vec::new());
        }

        let decision = match self.spec_mode {
            Dsv41SpecMode::Off => CascadeDecision::SkipToBaseline,
            Dsv41SpecMode::Dspark => {
                if self.dspark.is_some() && self.cascade.entropy_gate.allow_dspark() {
                    CascadeDecision::RunDspark
                } else {
                    CascadeDecision::SkipToBaseline
                }
            }
            Dsv41SpecMode::Suffix | Dsv41SpecMode::Hybrid => self.cascade.plan_step(
                &self.kv_tokens,
                anchor_tok,
                capped_draft,
                sampling.temperature,
                sampling.top_k,
            ),
        };
        match decision {
            CascadeDecision::UseSuffix(plan) => {
                if plan.tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.pending_spec_start_pos = Some(anchor_pos);
                self.pending_draft_source =
                    PendingDraftSource::Suffix(plan.tokens.iter().map(|t| t.p_hat).collect());
                Ok(Self::suffix_plan_to_candidates(&plan))
            }
            CascadeDecision::RunDspark => {
                let Some(ref mut ds) = self.dspark else {
                    return Ok(Vec::new());
                };
                if ds.model.committed_seq_len != anchor_pos {
                    return Ok(Vec::new());
                }
                let mut out = ds.draft_block_5(
                    &self.rt,
                    anchor_tok,
                    anchor_pos,
                    sampling.temperature,
                    sampling.top_k,
                    rng_state,
                    &self.cascade.dspark_sched,
                )?;
                if out.tokens.len() > capped_draft {
                    out.tokens.truncate(capped_draft);
                }
                if out.low_roi_step {
                    self.cascade.entropy_gate.trigger_low_roi_cooldown();
                }
                if out.tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.pending_spec_start_pos = Some(anchor_pos);
                self.pending_draft_source = PendingDraftSource::Dspark {
                    draft_elapsed_ms: out.draft_elapsed_ms,
                    used_confs: out.tokens.iter().map(|t| t.raw_conf).collect(),
                };
                Ok(Self::dspark_output_to_candidates(&out))
            }
            CascadeDecision::SkipToBaseline => Ok(Vec::new()),
        }
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        let start_pos = self
            .pending_spec_start_pos
            .take()
            .unwrap_or_else(|| new_len.saturating_sub(1 + accepted_row));
        if new_len < start_pos || new_len > self.kv_tokens.len() {
            return Err(format!(
                "Dsv41ModelRunner finish_spec_verify out of bounds: start_pos={start_pos}, new_len={new_len}, kv_tokens={}",
                self.kv_tokens.len()
            ));
        }

        // Update Phase S1 / Phase S3 online calibration & live `T_verify(M)` cost curve.
        let verify_ms = self.last_verify_elapsed_ms.take();
        match core::mem::replace(&mut self.pending_draft_source, PendingDraftSource::None) {
            PendingDraftSource::None => {}
            PendingDraftSource::Suffix(phats) => {
                if !phats.is_empty() {
                    self.cascade.suffix.record_verification_outcome(
                        &phats,
                        accepted_row,
                        verify_ms,
                    );
                }
            }
            PendingDraftSource::Dspark {
                draft_elapsed_ms,
                used_confs,
            } => {
                let vms = verify_ms.unwrap_or(0.0);
                self.cascade.dspark_sched.observe_step(
                    draft_elapsed_ms,
                    1 + used_confs.len(),
                    vms,
                    &used_confs,
                    accepted_row,
                );
                if accepted_row >= 2 {
                    self.cascade.entropy_gate.record_dspark_win();
                } else if accepted_row == 0 && !used_confs.is_empty() {
                    self.cascade.entropy_gate.trigger_low_roi_cooldown();
                }
            }
        }

        // Truncate host token mirror to committed prefix and ingest ONLY accepted tokens into
        // the rolling 64K suffix cache (rejected drafts NEVER pollute the suffix index!).
        self.kv_tokens.truncate(new_len);
        if new_len > start_pos {
            self.cascade
                .suffix
                .extend_tokens(&self.kv_tokens[start_pos..new_len]);
        }
        seq.seq_len = new_len;

        // Always finalize `r=2` KV stash unconditionally after `forward_chunk_spec`
        // (even on full accept when `new_len == self.rt.kv.seq_len`, because odd `new_len`
        // must restore `state_{kv,score}_r2[slot][0]` from `spec_r2_*`).
        self.rt.commit_spec_kv(start_pos, new_len)?;

        // Inject ONLY the committed tokens' `main_hidden[0 .. new_len - start_pos]` into DSpark's SWA-128 ring!
        if let Some(ref mut ds) = self.dspark {
            if new_len > start_pos {
                ds.inject_committed_kv(&self.rt, start_pos, new_len - start_pos)?;
            }
        }
        Ok(())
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
        let is_spec_multi_logit = want_logits && logit_rows.len() > 1;
        if is_spec_multi_logit {
            let contiguous_all = logit_rows.len() == tokens.len()
                && logit_rows.iter().enumerate().all(|(i, &r)| r == i);
            if !contiguous_all || tokens.len() > DSV41_MAX_SPEC_M {
                return Err(format!(
                    "Dsv41ModelRunner spec verify expects logit_rows=0..nt (nt<={DSV41_MAX_SPEC_M}), got nt={} logit_rows={logit_rows:?}",
                    tokens.len()
                ));
            }
        } else if want_logits && (logit_rows.len() != 1 || logit_rows[0] != tokens.len() - 1) {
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

        let t0 = Instant::now();
        let logits = if is_spec_multi_logit {
            Some(self.rt.forward_chunk_spec(tokens, full_history, pos0)?)
        } else if let Some(ref mut ds) = self.dspark {
            if tokens.len() <= DSV41_MAX_SPEC_M {
                let lg = self
                    .rt
                    .forward_chunk(tokens, full_history, pos0, want_logits)?;
                ds.inject_committed_kv(&self.rt, pos0, tokens.len())?;
                lg
            } else {
                // Bulk prefill: run [0..bulk_len) in 1 batched call, then capture last min(nt, 128) in <=8 chunks!
                let (bulk_len, tail_chunks) = plan_dspark_prefill_chunks(
                    tokens.len(),
                    ds.model.cfg.sliding_window,
                    DSV41_MAX_SPEC_M,
                );
                if bulk_len > 0 {
                    let _ = self.rt.forward_chunk(
                        &tokens[..bulk_len],
                        &full_history[..pos0 + bulk_len],
                        pos0,
                        false,
                    )?;
                }
                let mut out_lg = None;
                for (ci, &(c0, c1)) in tail_chunks.iter().enumerate() {
                    let is_last = ci + 1 == tail_chunks.len();
                    let lg = self.rt.forward_chunk(
                        &tokens[c0..c1],
                        &full_history[..pos0 + c1],
                        pos0 + c0,
                        is_last && want_logits,
                    )?;
                    ds.inject_committed_kv(&self.rt, pos0 + c0, c1 - c0)?;
                    if is_last {
                        out_lg = lg;
                    }
                }
                out_lg
            }
        } else {
            self.rt
                .forward_chunk(tokens, full_history, pos0, want_logits)?
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() as f32 * 1000.0;
        self.kv_tokens.extend_from_slice(tokens);

        // Feed rolling 64K suffix cache on normal committed steps (prefill & M=1 decode),
        // and update live `T_verify(M)` + `TargetEntropyGate` telemetry.
        if !is_spec_multi_logit && self.pending_spec_start_pos.is_none() {
            self.cascade.suffix.extend_tokens(tokens);
            if tokens.len() <= DSV41_MAX_SPEC_M {
                self.cascade
                    .suffix
                    .cfg
                    .cost_model
                    .observe_ms(tokens.len(), elapsed_ms);
                self.cascade
                    .dspark_sched
                    .cost_model
                    .observe_ms(tokens.len(), elapsed_ms);
            }
            if let Some(ref lg) = logits {
                if tokens.len() == 1 {
                    let h = TargetEntropyGate::logits_entropy_nats(lg, 1.0);
                    self.cascade.entropy_gate.observe_target_entropy(h);
                }
            }
        } else {
            self.last_verify_elapsed_ms = Some(elapsed_ms);
            self.cascade
                .dspark_sched
                .cost_model
                .observe_ms(tokens.len(), elapsed_ms);
            if let Some(ref lg) = logits {
                let vocab = self.rt.vocab_size;
                if lg.len() >= vocab {
                    let h = TargetEntropyGate::logits_entropy_nats(&lg[..vocab], 1.0);
                    self.cascade.entropy_gate.observe_target_entropy(h);
                }
            }
        }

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
    use ti_sched::specinfer_verify_step;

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

    #[test]
    fn suffix_plan_integrates_losslessly_with_ti_sched_specinfer_verify_step() {
        assert_eq!(Dsv41SpecMode::parse("off"), Some(Dsv41SpecMode::Off));
        assert_eq!(Dsv41SpecMode::parse("suffix"), Some(Dsv41SpecMode::Suffix));
        assert_eq!(Dsv41SpecMode::parse("dspark"), Some(Dsv41SpecMode::Dspark));
        assert_eq!(Dsv41SpecMode::parse("hybrid"), Some(Dsv41SpecMode::Hybrid));

        let mut drafter = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let seq: Vec<i32> = (0..20).collect();
        drafter.extend_tokens(&seq);
        drafter.extend_tokens(&seq);

        let plan = drafter.draft(&[1, 2, 3, 4, 5], 6, 5, 0.8, 16);
        let cands = Dsv41ModelRunner::suffix_plan_to_candidates(&plan);
        assert!(!cands.is_empty());
        assert_eq!(cands[0].token_id, 7);
        assert_eq!(cands[0].q_dist, vec![(7, 1.0)]);

        // Monte-Carlo check with ti_sched::specinfer_verify_step: 1-hot q_dist matches exact target p!
        let mut logits = vec![-20.0f32; 16];
        logits[7] = 0.0; // p(7) = 0.5
        logits[9] = 0.0; // p(9) = 0.5
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            seed: 42,
            stop_tokens: Vec::new(),
        };
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut count_7 = 0usize;
        let mut count_9 = 0usize;
        let trials = 4000usize;
        for _ in 0..trials {
            let (_acc, tok) = specinfer_verify_step(&logits, &cands[0], &params, &mut rng);
            if tok == 7 {
                count_7 += 1;
            } else if tok == 9 {
                count_9 += 1;
            }
        }
        let frac_7 = count_7 as f64 / trials as f64;
        let frac_9 = count_9 as f64 / trials as f64;
        assert!(
            (frac_7 - 0.5).abs() < 0.03 && (frac_9 - 0.5).abs() < 0.03,
            "1-hot suffix draft must preserve exact target distribution: frac_7={frac_7:.3}, frac_9={frac_9:.3}"
        );
    }
}
