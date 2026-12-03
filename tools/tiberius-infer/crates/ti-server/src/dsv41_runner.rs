use std::path::Path;
use std::time::Instant;

use ti_dsv41::dspark::{
    dspark_profile_enabled, dspark_prune_vocab_from_env, CascadeDecision, Dspark1017Runner,
    DsparkBlockOutput, DsparkConfidenceScheduler, HybridDraftCascade, LiveVerifyCostTracker,
    TargetEntropyGate,
};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::runtime::Dsv41Runtime;
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDraftPlan, SuffixDrafter, VerifyCostModel};
use ti_kv::SeqKvState;
use ti_sched::{DraftCandidate, ModelRunner, RunnerStepMetrics, SamplingParams};

use crate::telemetry::{EngineKind, PhaseMetricsSnapshot, PhaseTelemetryData};

const RUNTIME_MULTI_LOGIT_SPEC_READY: bool = true;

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

struct Dsv41SlotState {
    kv_tokens: Vec<i32>,
    in_use: bool,
}

pub struct Dsv41ModelRunner {
    pub dspark: Option<Dspark1017Runner>,
    pub rt: Dsv41Runtime,
    pub spec_mode: Dsv41SpecMode,
    pub cascade: HybridDraftCascade,
    slots: Vec<Dsv41SlotState>,
    suffix_sync_state: Option<(usize, usize)>,
    last_step_metrics: RunnerStepMetrics,
    pending_spec_start_pos: Option<usize>,
    pending_draft_source: PendingDraftSource,
    pending_verify_entropies: Vec<f32>,
    last_verify_elapsed_ms: Option<f32>,
    live_verify_costs: LiveVerifyCostTracker,
    verify_prior_ratios: [f32; DSV41_MAX_SPEC_M + 1],
    low_roi_cooldown_rem: usize,
    low_roi_streak: u32,
    sharp_entropy_streak: u8,
    last_target_entropy: f32,
    prof_low_roi_gated: u64,
    prof_last_ent_gated: u64,
    prof_dspark_wins: u64,
    prof_dspark_zero_acc: u64,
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
        let live_verify_costs = LiveVerifyCostTracker::new_with_regime_priors(&cost_model);
        let verify_prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&cost_model);
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model,
            ..Default::default()
        });
        let mut dspark_sched = if use_regime_a {
            DsparkConfidenceScheduler::regime_a()
        } else {
            let mut s = DsparkConfidenceScheduler::regime_b();
            s.draft_ms = 4.5;
            s
        };
        if let Ok(pm) = std::env::var("TI_DSV41_DSPARK_PMIN") {
            if let Ok(v) = pm.parse::<f32>() {
                if v.is_finite() {
                    dspark_sched.p_min_early_stop = v.clamp(0.0, 0.99);
                }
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
        let n_slots = rt.max_slots();
        let slots = (0..n_slots)
            .map(|_| Dsv41SlotState {
                kv_tokens: Vec::new(),
                in_use: false,
            })
            .collect();
        let mut cascade = HybridDraftCascade::new(suffix, dspark_sched, dspark_enabled);
        cascade.entropy_gate.high_entropy_nats = 0.90;
        cascade.entropy_gate.wake_entropy_nats = 0.30;
        cascade.entropy_gate.wake_streak_required = 2;
        cascade.entropy_gate.base_cooldown_steps = 6;
        cascade.entropy_gate.max_cooldown_steps = 48;
        Self {
            dspark,
            rt,
            spec_mode,
            cascade,
            slots,
            suffix_sync_state: None,
            last_step_metrics: RunnerStepMetrics::default(),
            pending_spec_start_pos: None,
            pending_draft_source: PendingDraftSource::None,
            pending_verify_entropies: Vec::new(),
            last_verify_elapsed_ms: None,
            live_verify_costs,
            verify_prior_ratios,
            low_roi_cooldown_rem: 0,
            low_roi_streak: 0,
            sharp_entropy_streak: 0,
            last_target_entropy: 0.0,
            prof_low_roi_gated: 0,
            prof_last_ent_gated: 0,
            prof_dspark_wins: 0,
            prof_dspark_zero_acc: 0,
        }
    }

    #[inline]
    fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.in_use).count()
    }

    fn sync_single_slot_spec_state(&mut self, slot_id: usize) {
        let cur_len = self.slots[slot_id].kv_tokens.len();
        match self.suffix_sync_state {
            Some((prev_slot, prev_len)) if prev_slot == slot_id && cur_len >= prev_len => {
                if cur_len > prev_len {
                    self.cascade
                        .suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens[prev_len..cur_len]);
                }
            }
            _ => {
                self.cascade.suffix.begin_sequence();
                let start = cur_len.saturating_sub(4096);
                if cur_len > start {
                    self.cascade
                        .suffix
                        .extend_tokens(&self.slots[slot_id].kv_tokens[start..cur_len]);
                }
                self.cascade.entropy_gate.reset();
                self.low_roi_cooldown_rem = 0;
                self.low_roi_streak = 0;
                self.sharp_entropy_streak = 0;
                self.last_target_entropy = 0.0;
            }
        }
        self.suffix_sync_state = Some((slot_id, cur_len));
    }

    fn trigger_dspark_low_roi_backoff(&mut self) {
        self.low_roi_streak = self.low_roi_streak.saturating_add(1);
        let shift = self.low_roi_streak.saturating_sub(1).min(3);
        self.low_roi_cooldown_rem = (4usize << shift).min(32);
        self.sharp_entropy_streak = 0;
    }

    pub fn suffix_plan_to_candidates(plan: &SuffixDraftPlan) -> Vec<DraftCandidate> {
        plan.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    pub fn dspark_output_to_candidates(out: &DsparkBlockOutput) -> Vec<DraftCandidate> {
        out.tokens
            .iter()
            .map(|t| DraftCandidate {
                token_id: t.token_id,
                q_dist: t.q_dist.clone(),
            })
            .collect()
    }

    pub fn compute_safe_prefix_reuse(
        kv_tokens: &[i32],
        prompt_tokens: &[i32],
        sliding_window: usize,
        raw_ring_size: usize,
    ) -> usize {
        if kv_tokens.is_empty() || prompt_tokens.len() <= 1 {
            return 0;
        }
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
        if prompt_tokens.len() >= self.rt.max_ctx {
            return Err(format!(
                "prompt length {} exceeds Dsv41 max_ctx {}",
                prompt_tokens.len(),
                self.rt.max_ctx
            ));
        }
        let prefer_slot0 = self.dspark.is_some() && self.active_slot_count() == 0;
        let mut chosen: Option<(usize, usize)> = None;
        for (sid, slot) in self.slots.iter().enumerate() {
            if slot.in_use {
                continue;
            }
            let mut reuse = Self::compute_safe_prefix_reuse(
                &slot.kv_tokens,
                prompt_tokens,
                self.rt.cfg.sliding_window,
                self.rt.kv_slot(sid).raw_ring_size,
            );
            if sid == 0 {
                if let Some(ref ds) = self.dspark {
                    if reuse > 0 && !ds.can_rewind_kv(reuse, slot.kv_tokens.len()) {
                        reuse = 0;
                    }
                }
            }
            let better = match chosen {
                None => true,
                Some((0, best_r)) if prefer_slot0 => reuse > best_r.max(32),
                Some((_, best_r)) => reuse > best_r,
            };
            if better {
                chosen = Some((sid, reuse));
            }
        }
        let Some((slot_id, reuse)) = chosen else {
            return Err("Dsv41ModelRunner all KV slots are busy".to_string());
        };
        if reuse == 0 {
            self.rt.reset_slot(slot_id)?;
            if slot_id == 0 {
                if let Some(ref mut ds) = self.dspark {
                    ds.reset()?;
                }
            }
            self.slots[slot_id].kv_tokens.clear();
        } else if reuse < self.slots[slot_id].kv_tokens.len() {
            self.rt.rewind_kv_even_slot(slot_id, reuse)?;
            if slot_id == 0 {
                if let Some(ref mut ds) = self.dspark {
                    ds.rewind_kv(reuse)?;
                }
            }
            self.slots[slot_id].kv_tokens.truncate(reuse);
        }
        self.slots[slot_id].in_use = true;
        if self.active_slot_count() == 1 {
            self.cascade.suffix.begin_sequence();
            if !self.slots[slot_id].kv_tokens.is_empty() {
                self.cascade.suffix.extend_tokens(&self.slots[slot_id].kv_tokens);
            }
            self.cascade.entropy_gate.reset();
            self.suffix_sync_state = Some((slot_id, self.slots[slot_id].kv_tokens.len()));
            self.pending_spec_start_pos = None;
            self.pending_draft_source = PendingDraftSource::None;
            self.pending_verify_entropies.clear();
        } else {
            self.suffix_sync_state = None;
        }
        assert_eq!(self.rt.kv_slot(slot_id).seq_len, reuse);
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
                "Dsv41 KV capacity exceeded: {} + {} > {}",
                seq.seq_len, add_tokens, self.rt.max_ctx
            ));
        }
        let start = seq.seq_len;
        seq.seq_len += add_tokens;
        Ok((start..seq.seq_len).map(|p| (p, p)).collect())
    }

    fn commit_prefix(&mut self, _seq: &SeqKvState, _full_tokens: &[i32]) {}

    fn free_seq(&mut self, seq: SeqKvState) {
        if seq.swa_ring_id < self.slots.len() {
            self.slots[seq.swa_ring_id].in_use = false;
        }
        if self.suffix_sync_state.is_some_and(|(s, _)| s == seq.swa_ring_id) {
            self.suffix_sync_state = None;
        }
        if self.active_slot_count() == 0 {
            self.suffix_sync_state = None;
            self.pending_spec_start_pos = None;
            self.pending_draft_source = PendingDraftSource::None;
            self.pending_verify_entropies.clear();
        }
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        anchor_pos: usize,
        seq: &SeqKvState,
        max_draft: usize,
        sampling: &SamplingParams,
        rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        self.pending_spec_start_pos = None;
        self.pending_draft_source = PendingDraftSource::None;
        self.pending_verify_entropies.clear();

        if !RUNTIME_MULTI_LOGIT_SPEC_READY
            || self.spec_mode == Dsv41SpecMode::Off
            || self.active_slot_count() != 1
        {
            return Ok(Vec::new());
        }
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Ok(Vec::new());
        }
        let capped_draft = max_draft.min(DSV41_MAX_SPEC_M - 1);
        if capped_draft == 0
            || anchor_pos != self.rt.kv_slot(slot_id).seq_len
            || !self.rt.kv_slot(slot_id).is_spec_verify_safe(
                anchor_pos,
                1 + capped_draft,
                self.rt.cfg.sliding_window,
            )
        {
            return Ok(Vec::new());
        }

        self.sync_single_slot_spec_state(slot_id);
        let deterministic = self.rt.deterministic;
        if self.low_roi_cooldown_rem > 0 {
            self.prof_low_roi_gated = self.prof_low_roi_gated.saturating_add(1);
        } else if self.last_target_entropy > 1.25 {
            self.prof_last_ent_gated = self.prof_last_ent_gated.saturating_add(1);
        }
        let dspark_ready_now = slot_id == 0
            && self.low_roi_cooldown_rem == 0
            && self.last_target_entropy <= 1.25
            && self.dspark.as_mut().is_some_and(|ds| {
                ds.model.committed_seq_len == anchor_pos && (deterministic || ds.poll_r4_ready())
            });
        let t_draft = Instant::now();
        let decision = match self.spec_mode {
            Dsv41SpecMode::Off => CascadeDecision::SkipToBaseline,
            Dsv41SpecMode::Dspark => {
                if dspark_ready_now && self.cascade.entropy_gate.allow_dspark() {
                    CascadeDecision::RunDspark
                } else {
                    CascadeDecision::SkipToBaseline
                }
            }
            Dsv41SpecMode::Suffix | Dsv41SpecMode::Hybrid => {
                let saved_dspark_enabled = self.cascade.dspark_enabled;
                self.cascade.dspark_enabled = saved_dspark_enabled && dspark_ready_now;
                let dec = self.cascade.plan_step(
                    &self.slots[slot_id].kv_tokens,
                    anchor_tok,
                    capped_draft,
                    sampling.temperature,
                    sampling.top_k,
                );
                self.cascade.dspark_enabled = saved_dspark_enabled;
                dec
            }
        };
        match decision {
            CascadeDecision::UseSuffix(plan) => {
                self.rt
                    .record_spec_draft_us(t_draft.elapsed().as_micros() as u64);
                if plan.tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.pending_spec_start_pos = Some(anchor_pos);
                self.pending_draft_source =
                    PendingDraftSource::Suffix(plan.tokens.iter().map(|t| t.p_hat).collect());
                Ok(Self::suffix_plan_to_candidates(&plan))
            }
            CascadeDecision::RunDspark => {
                if slot_id != 0 {
                    return Ok(Vec::new());
                }
                let Some(ref mut ds) = self.dspark else {
                    return Ok(Vec::new());
                };
                if ds.model.committed_seq_len != anchor_pos {
                    return Ok(Vec::new());
                }
                if !self.rt.deterministic && !ds.poll_r4_ready() {
                    return Ok(Vec::new());
                }
                let mut out = ds.draft_block_5_with_live_costs(
                    &self.rt,
                    anchor_tok,
                    anchor_pos,
                    sampling.temperature,
                    sampling.top_k,
                    rng_state,
                    &self.cascade.dspark_sched,
                    Some(&self.live_verify_costs),
                )?;
                self.rt
                    .record_spec_draft_us(t_draft.elapsed().as_micros() as u64);
                if out.tokens.len() > capped_draft {
                    out.tokens.truncate(capped_draft);
                }
                if out.low_roi_step {
                    self.trigger_dspark_low_roi_backoff();
                }
                if out.tokens.is_empty() {
                    self.cascade
                        .dspark_sched
                        .observe_draft_ms(out.draft_elapsed_ms);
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
        let slot_id = seq.swa_ring_id;
        if slot_id >= self.slots.len() {
            return Err(format!("Dsv41ModelRunner finish_spec_verify invalid slot {slot_id}"));
        }
        let start_pos = self
            .pending_spec_start_pos
            .take()
            .unwrap_or_else(|| new_len.saturating_sub(1 + accepted_row));
        if new_len < start_pos || new_len > self.slots[slot_id].kv_tokens.len() {
            return Err(format!(
                "Dsv41ModelRunner finish_spec_verify out of bounds: start_pos={start_pos}, new_len={new_len}, kv_tokens={}",
                self.slots[slot_id].kv_tokens.len()
            ));
        }

        if let Some(&h) = self
            .pending_verify_entropies
            .get(accepted_row)
            .or_else(|| self.pending_verify_entropies.last())
        {
            self.last_target_entropy = h;
            self.cascade.entropy_gate.observe_target_entropy(h);
        }
        self.pending_verify_entropies.clear();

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
                self.low_roi_cooldown_rem =
                    self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row);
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
                if accepted_row >= 1 {
                    self.prof_dspark_wins = self.prof_dspark_wins.saturating_add(1);
                    self.low_roi_streak = 0;
                    self.low_roi_cooldown_rem = 0;
                    self.sharp_entropy_streak = 0;
                    self.cascade.entropy_gate.record_dspark_win();
                } else if accepted_row == 0 && used_confs.len() >= 2 {
                    self.prof_dspark_zero_acc = self.prof_dspark_zero_acc.saturating_add(1);
                    self.trigger_dspark_low_roi_backoff();
                }
            }
        }

        self.slots[slot_id].kv_tokens.truncate(new_len);
        self.sync_single_slot_spec_state(slot_id);
        seq.seq_len = new_len;

        self.rt.commit_spec_kv_slot(slot_id, start_pos, new_len)?;

        if slot_id == 0 {
            if let Some(ref mut ds) = self.dspark {
                if new_len > start_pos {
                    if ds.model.committed_seq_len == start_pos || start_pos == 0 {
                        ds.inject_committed_kv_async(&self.rt, start_pos, new_len - start_pos)?;
                    } else {
                        ds.invalidate_kv();
                    }
                }
            }
        }
        Ok(())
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

        let slot_ids: Vec<usize> = seq_states.iter().map(|s| s.swa_ring_id).collect();
        let slot0 = slot_ids[0];
        let is_single_slot = slot_ids.iter().all(|&s| s == slot0)
            && positions.windows(2).all(|w| w[1] == w[0] + 1);

        let prev_hits = self.rt.vcache.hits;
        let prev_accesses = self.rt.vcache.accesses;
        let prev_engram = self.rt.stats.engram_us;
        let prev_attn = self.rt.stats.attn_us;
        let prev_cpu_moe = self.rt.stats.cpu_moe_us;
        let prev_moe = self.rt.stats.moe_us;
        let prev_trunk = self.rt.stats.trunk_us;

        if let Some(ref mut ds) = self.dspark {
            if ds.take_inject_pending() {
                self.rt.wait_external_event(ds.inject_done_event())?;
            }
        }
        self.pending_verify_entropies.clear();

        let logits = if is_single_slot {
            if slot0 >= self.slots.len() {
                return Err(format!("Dsv41ModelRunner invalid slot {slot0}"));
            }
            let pos0 = positions[0] as usize;
            if pos0 != self.rt.kv_slot(slot0).seq_len {
                return Err(format!(
                    "Dsv41ModelRunner position mismatch: expected {}, got {pos0}",
                    self.rt.kv_slot(slot0).seq_len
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

            let t0 = Instant::now();
            let (lg_opt, elapsed_ms) = if is_spec_multi_logit {
                let lg = self.rt.forward_chunk_spec_for_slot(slot0, tokens, full_history, pos0)?;
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                (Some(lg), dt)
            } else if slot0 == 0 && self.dspark.is_some() {
                let lg = self
                    .rt
                    .forward_chunk_for_slot(0, tokens, full_history, pos0, want_logits)?;
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                let is_sole_active = self.active_slot_count() == 1;
                if let Some(ref mut ds) = self.dspark {
                    if is_sole_active
                        && (ds.model.committed_seq_len == pos0 || pos0 == 0)
                    {
                        ds.inject_committed_kv_async(&self.rt, pos0, tokens.len())?;
                    } else {
                        ds.invalidate_kv();
                    }
                }
                (lg, dt)
            } else {
                let lg = self
                    .rt
                    .forward_chunk_for_slot(slot0, tokens, full_history, pos0, want_logits)?;
                let dt = t0.elapsed().as_secs_f64() as f32 * 1000.0;
                (lg, dt)
            };
            self.slots[slot0].kv_tokens.extend_from_slice(tokens);

            if self.spec_mode != Dsv41SpecMode::Off && self.active_slot_count() == 1 {
                if !is_spec_multi_logit && self.pending_spec_start_pos.is_none() {
                    self.sync_single_slot_spec_state(slot0);
                    if tokens.len() == 1 {
                        self.live_verify_costs
                            .observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios);
                    }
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
                    if let Some(ref lg) = lg_opt {
                        if tokens.len() == 1 {
                            let h = TargetEntropyGate::logits_entropy_nats(lg, 1.0);
                            self.last_target_entropy = h;
                            self.cascade.entropy_gate.observe_target_entropy(h);
                            if self.low_roi_cooldown_rem > 0 {
                                if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45 {
                                    self.sharp_entropy_streak =
                                        self.sharp_entropy_streak.saturating_add(1);
                                } else {
                                    self.sharp_entropy_streak = 0;
                                }
                                if self.sharp_entropy_streak >= 2 {
                                    self.low_roi_cooldown_rem = 0;
                                    self.low_roi_streak = 0;
                                    self.sharp_entropy_streak = 0;
                                } else {
                                    self.low_roi_cooldown_rem -= 1;
                                }
                            }
                        }
                    }
                } else {
                    self.last_verify_elapsed_ms = Some(elapsed_ms);
                    self.live_verify_costs.observe_verify_guarded(
                        tokens.len(),
                        elapsed_ms,
                        &self.verify_prior_ratios,
                    );
                    if !matches!(self.pending_draft_source, PendingDraftSource::Dspark { .. }) {
                        self.cascade
                            .dspark_sched
                            .cost_model
                            .observe_ms(tokens.len(), elapsed_ms);
                    }
                    if let Some(ref lg) = lg_opt {
                        let vocab = self.rt.vocab_size;
                        if vocab > 0 && lg.len() >= vocab {
                            let n_rows = lg.len() / vocab;
                            self.pending_verify_entropies.reserve(n_rows);
                            for r in 0..n_rows {
                                let h = TargetEntropyGate::logits_entropy_nats(
                                    &lg[r * vocab..(r + 1) * vocab],
                                    1.0,
                                );
                                self.pending_verify_entropies.push(h);
                            }
                        }
                    }
                }
            } else if self.active_slot_count() != 1 {
                self.suffix_sync_state = None;
            }
            lg_opt.unwrap_or_default()
        } else {
            self.suffix_sync_state = None;
            let lg = self.rt.forward_batch_slots(
                tokens,
                positions,
                &slot_ids,
                tok_histories,
                logit_rows,
            )?;
            for (&tok, &sid) in tokens.iter().zip(slot_ids.iter()) {
                if sid < self.slots.len() {
                    self.slots[sid].kv_tokens.push(tok);
                }
            }
            if slot_ids.contains(&0) {
                if let Some(ref mut ds) = self.dspark {
                    ds.invalidate_kv();
                }
            }
            lg
        };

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

        Ok(logits)
    }
}

impl PhaseMetricsSnapshot for Dsv41ModelRunner {
    fn engine_kind(&self) -> EngineKind {
        EngineKind::Dsv41
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        PhaseTelemetryData::from_dsv41(self.rt.phase_telemetry())
    }
}

impl Drop for Dsv41ModelRunner {
    fn drop(&mut self) {
        if dspark_profile_enabled() && self.spec_mode != Dsv41SpecMode::Off {
            let t1 = self.live_verify_costs.cost_ms(1);
            let t2 = self.live_verify_costs.cost_ms(2);
            let t3 = self.live_verify_costs.cost_ms(3);
            let t4 = self.live_verify_costs.cost_ms(4);
            let t5 = self.live_verify_costs.cost_ms(5);
            let s = &self.live_verify_costs.samples;
            eprintln!(
                "[dsv41-spec-profile] ema_ms=[{t1:.1},{t2:.1}({:.2}x),{t3:.1}({:.2}x),{t4:.1}({:.2}x),{t5:.1}({:.2}x)] n=[{},{},{},{},{}] | draft_ms={:.2} conf_calib={:.3} | ent_allow={} ent_off={} low_roi_off={} last_ent_off={} wins={} zero_acc={}",
                t2 / t1,
                t3 / t1,
                t4 / t1,
                t5 / t1,
                s[1],
                s[2],
                s[3],
                s[4],
                s[5],
                self.cascade.dspark_sched.draft_ms,
                self.cascade.dspark_sched.conf_calib,
                self.cascade.entropy_gate.steps_allowed,
                self.cascade.entropy_gate.steps_gated_off,
                self.prof_low_roi_gated,
                self.prof_last_ent_gated,
                self.prof_dspark_wins,
                self.prof_dspark_zero_acc,
            );
        }
    }
}
