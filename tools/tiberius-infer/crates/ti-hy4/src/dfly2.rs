use std::collections::BTreeMap;

use ti_cuda::{CudaBuffer, CudaPinnedBuffer};
use ti_format::WeightFormat;
use ti_sched::{
    LiveVerifyCostTracker, OnlineConfCalibrator, SplitConfCalibrator, SuffixDrafter, SuffixMatch,
    TargetEntropyGate, SUFFIX_MAX_DRAFT, SUFFIX_RING_CAP, VERIFY_COST_MAX_M,
};

pub const DFLY_NUM_LAYERS: usize = 5;
pub const DFLY_TARGET_KV_LAYERS: [usize; DFLY_NUM_LAYERS] = [25, 29, 33, 37, 41];
pub const DFLY_NH: usize = 32;
pub const DFLY_Q_LORA: usize = 1024;
pub const DFLY_MLP_INTER: usize = 9216;
pub const DFLY_HIDDEN: usize = 3072;
pub const DFLY_MASK_ID: i32 = 120009;
pub const DFLY_KMAX: usize = 7;
pub const DFLY_BMAX: usize = 8;
pub const DFLY_DEFAULT_MAX_K: usize = 3;
pub const DFLY_WAVE10_BASE_MAX_K: usize = 3;
pub const DFLY_WAVE8_EXPAND_MAX_K: usize = 5;
pub const DFLY_TOPN_CANDS: usize = 64;
pub const DFLY_SUFFIX_MIN_MATCH_LEN: usize = 4;
pub const DFLY_WAVE10_CONT_CONF_SCALE: f32 = 0.50;
pub const DFLY_BATCHED_K2_MIN_CONF: f32 = 0.85;
pub const DFLY_HY4_VERIFY_PRIOR_RATIOS: [f32; VERIFY_COST_MAX_M + 1] =
    [0.0, 1.00, 1.38, 1.74, 2.08, 2.40, 2.68, 2.95, 3.20];
pub const DFLY_HY4_SHARE_SLOPE_CURVE: [f32; VERIFY_COST_MAX_M + 1] =
    [0.0, 0.0, 1.00, 1.94, 2.84, 3.66, 4.42, 5.14, 5.84];
pub const DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS: [f32; VERIFY_COST_MAX_M + 1] =
    [0.0, 1.00, 1.68, 2.22, 2.75, 3.22, 3.66, 4.10, 4.50];
pub const DFLY_SINGLE_MAX_VERIFY_M: usize = 6;
pub const DFLY_J1_SINGLE_ROW_MIN_P1: f32 = 0.45;
pub const DFLY_LOOP_CTRL_BYTES: usize = core::mem::size_of::<DflyLoopCtrl>();
pub const DFLY_LOOP_OUT_BYTES: usize = core::mem::size_of::<DflyLoopOut>();
pub const DFLY_LOOP_OUT_GREEDY_BYTES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DflyLoopCtrl {
    pub u_draws: [f32; 8],
    pub inv_temp: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub cont_thr: f32,
}

impl Default for DflyLoopCtrl {
    fn default() -> Self {
        Self {
            u_draws: [-1.0; 8],
            inv_temp: 1.0,
            top_p: 1.0,
            top_k: 0,
            cont_thr: 0.20,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DflyLoopOut {
    pub stop_flag: i32,
    pub draft_n: i32,
    pub toks: [i32; DFLY_KMAX],
    pub confs: [f32; DFLY_KMAX],
    pub q_counts: [i32; DFLY_KMAX],
    pub _pad: i32,
    pub q_ids: [[i32; DFLY_TOPN_CANDS]; DFLY_KMAX],
    pub q_probs: [[f32; DFLY_TOPN_CANDS]; DFLY_KMAX],
}

impl Default for DflyLoopOut {
    fn default() -> Self {
        Self {
            stop_flag: 0,
            draft_n: 0,
            toks: [0; DFLY_KMAX],
            confs: [0.0; DFLY_KMAX],
            q_counts: [0; DFLY_KMAX],
            _pad: 0,
            q_ids: [[0; DFLY_TOPN_CANDS]; DFLY_KMAX],
            q_probs: [[0.0; DFLY_TOPN_CANDS]; DFLY_KMAX],
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<DflyLoopCtrl>() == 48);
    assert!(core::mem::size_of::<DflyLoopOut>() == 3680);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DraftMode {
    #[default]
    Off,
    Dfly2,
}

impl DraftMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "dfly2" | "dflash2" => Ok(Self::Dfly2),
            other => Err(format!("unknown --draft mode '{other}' (expected off|dfly2)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Dfly2 => "dfly2",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DevTensorDesc {
    pub dev_ptr: u64,
    pub bytes: usize,
    pub format: WeightFormat,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
pub struct DflyLayerDevHandles {
    pub input_norm_ptr: u64,
    pub post_attn_norm_ptr: u64,
    pub q_a: DevTensorDesc,
    pub q_a_norm_ptr: u64,
    pub q_b: DevTensorDesc,
    pub kv_a: DevTensorDesc,
    pub kv_a_norm_ptr: u64,
    pub kv_b: DevTensorDesc,
    pub kv_b_code: i32,
    pub linear_gate: DevTensorDesc,
    pub o_proj: DevTensorDesc,
    pub post_proj_norm_ptr: u64,
    pub sinks_ptr: u64,
    pub mlp_gate: DevTensorDesc,
    pub mlp_up: DevTensorDesc,
    pub mlp_down: DevTensorDesc,
}

pub struct DflyDevState {
    pub _d_weights: CudaBuffer,
    pub vram_bytes: usize,
    pub mtp_enorm_ptr: u64,
    pub mtp_hnorm_ptr: u64,
    pub mtp_eh_proj: DevTensorDesc,
    pub mtp_gate_ptr: u64,
    pub layers: [DflyLayerDevHandles; DFLY_NUM_LAYERS],
    pub final_norm_ptr: u64,
    pub hc_hidden_norm_ptr: u64,
    pub hc_embed_norm_ptr: u64,
    pub hc_gate: DevTensorDesc,
    pub hc_up: DevTensorDesc,
    pub hc_down: DevTensorDesc,
    pub conf_w_ptr: u64,
    pub conf_b_ptr: u64,

    pub d_h: CudaBuffer,
    pub d_hf: CudaBuffer,
    pub d_hcin: CudaBuffer,
    pub d_ec: CudaBuffer,
    pub d_hcorr: CudaBuffer,
    pub d_draft_kv: CudaBuffer,
    pub d_draft_slots: CudaBuffer,
    pub d_conf: CudaBuffer,
    pub d_h_slots: CudaBuffer,
    pub has_hidden: Vec<bool>,

    pub d_swa_backup: CudaBuffer,
    pub d_swa_snap_slots: CudaBuffer,

    pub d_cand: CudaBuffer,
    pub d_cscore: CudaBuffer,
    pub h_cand: CudaPinnedBuffer,
    pub h_cscore: CudaPinnedBuffer,
    pub h_conf: CudaPinnedBuffer,
    pub d_loop_ctrl: CudaBuffer,
    pub h_loop_ctrl: CudaPinnedBuffer,
    pub d_loop_out: CudaBuffer,
    pub h_loop_out: CudaPinnedBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DflyPreDraftAction {
    Skip,
    SuffixDraft(SuffixMatch),
    RunDfly { k_req: usize, min_conf_j1: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflyJ1Decision {
    pub abort_all: bool,
    pub lm_head_rows: usize,
}

pub struct DflyAdaptiveController {
    pub base_max_k: usize,
    pub expand_max_k: usize,
    pub base_conf_threshold: f32,
    pub deterministic: bool,
    pub cost_tracker: LiveVerifyCostTracker,
    pub batched_cost_tracker: LiveVerifyCostTracker,
    pub entropy_gate: TargetEntropyGate,
    pub conf_cal: OnlineConfCalibrator,
    pub split_cal: SplitConfCalibrator,
    pub suffix: SuffixDrafter,
    active_slot: Option<usize>,
    pub suffix_drafts_total: u64,
    pub dfly_drafts_total: u64,
    pub entropy_skips_total: u64,
    pub j1_aborts_total: u64,
    pub batched_spec_ms_per_tok_ema: [f32; 5],
    pub batched_spec_samples: [u32; 5],
    pub batched_dfly_cooldown: [u32; 5],
    pub batched_dfly_roi_skips: u64,
}

impl DflyAdaptiveController {
    pub fn new(
        base_max_k: usize,
        expand_max_k: usize,
        base_conf_threshold: f32,
        deterministic: bool,
    ) -> Self {
        let base_k = base_max_k.clamp(1, DFLY_KMAX);
        let exp_k = expand_max_k.clamp(base_k, DFLY_KMAX);
        Self {
            base_max_k: base_k,
            expand_max_k: exp_k,
            base_conf_threshold,
            deterministic,
            cost_tracker: LiveVerifyCostTracker::new(33.5, DFLY_HY4_VERIFY_PRIOR_RATIOS, 3.0),
            batched_cost_tracker: LiveVerifyCostTracker::new(
                33.5,
                DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS,
                2.0,
            ),
            entropy_gate: TargetEntropyGate::default(),
            conf_cal: OnlineConfCalibrator::default(),
            split_cal: SplitConfCalibrator::default(),
            suffix: SuffixDrafter::new(SUFFIX_RING_CAP),
            active_slot: None,
            suffix_drafts_total: 0,
            dfly_drafts_total: 0,
            entropy_skips_total: 0,
            j1_aborts_total: 0,
            batched_spec_ms_per_tok_ema: [0.0; 5],
            batched_spec_samples: [0; 5],
            batched_dfly_cooldown: [0; 5],
            batched_dfly_roi_skips: 0,
        }
    }

    #[inline]
    pub fn single_cost_tracker(&self) -> &LiveVerifyCostTracker {
        &self.cost_tracker
    }

    #[inline]
    pub fn batched_cost_tracker(&self) -> &LiveVerifyCostTracker {
        &self.batched_cost_tracker
    }

    #[inline]
    pub fn observe_single_verify_ms(&mut self, m: usize, elapsed_ms: f32) {
        if (1..=DFLY_SINGLE_MAX_VERIFY_M).contains(&m) {
            self.cost_tracker.observe_verify_ms(m, elapsed_ms);
            if m == 1 {
                self.batched_cost_tracker.observe_verify_ms(1, elapsed_ms);
            }
            if (m == 1 || m == 2)
                && self.cost_tracker.samples[1] >= 2
                && self.cost_tracker.samples[2] >= 2
                && self.cost_tracker.ema_ms[1] > 0.1
            {
                let slope_2 =
                    (self.cost_tracker.ema_ms[2] / self.cost_tracker.ema_ms[1] - 1.0).clamp(0.22, 0.45);
                for k in 3..=VERIFY_COST_MAX_M {
                    let r = 1.0 + slope_2 * DFLY_HY4_SHARE_SLOPE_CURVE[k];
                    let target_k = self.cost_tracker.ema_ms[1] * r;
                    if self.cost_tracker.samples[k] < 2 {
                        self.cost_tracker.prior_ratios[k] = r;
                        if self.cost_tracker.samples[k] == 0 {
                            self.cost_tracker.ema_ms[k] = target_k;
                        }
                    } else if self.cost_tracker.ema_ms[k] > target_k * 1.12 {
                        self.cost_tracker.ema_ms[k] =
                            0.90 * self.cost_tracker.ema_ms[k] + 0.10 * target_k;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn observe_batched_verify_ms(&mut self, m: usize, elapsed_ms: f32) {
        if (2..=VERIFY_COST_MAX_M).contains(&m) {
            self.batched_cost_tracker.observe_verify_ms(m, elapsed_ms);
        }
    }

    #[inline]
    pub fn batched_suffix_min_accept(&self, batch_c: usize) -> f32 {
        self.batched_cost_tracker.batched_k1_min_accept(batch_c, 0.0)
    }

    #[inline]
    pub fn batched_net_gain_ms_per_tok(&self, batch_c: usize) -> f32 {
        if !(2..=4).contains(&batch_c) || self.batched_spec_samples[batch_c] == 0 {
            return 0.0;
        }
        let base_ms_per_tok = self.batched_cost_tracker.cost_ms(batch_c) / (batch_c as f32);
        base_ms_per_tok - self.batched_spec_ms_per_tok_ema[batch_c]
    }

    #[inline]
    pub fn observe_batched_conf(&mut self, conf_1: f32, accepted: bool) {
        self.split_cal.observe_batched(conf_1, accepted);
    }

    #[inline]
    pub fn needs_batched_baseline_probe(&self, batch_c: usize) -> bool {
        !self.deterministic
            && (2..=4).contains(&batch_c)
            && self.batched_cost_tracker.samples[batch_c] < 2
            && self.batched_spec_samples[batch_c] >= 2
            && self.batched_spec_samples[batch_c] < 4
    }

    pub fn allow_batched_dfly(&mut self, batch_c: usize) -> bool {
        if self.deterministic || !(2..=4).contains(&batch_c) {
            return false;
        }
        if self.batched_dfly_cooldown[batch_c] > 0 {
            self.batched_dfly_cooldown[batch_c] -= 1;
            self.batched_dfly_roi_skips = self.batched_dfly_roi_skips.saturating_add(1);
            if self.batched_dfly_cooldown[batch_c] == 0 && self.batched_spec_samples[batch_c] > 0 {
                let base_ms_per_tok =
                    self.batched_cost_tracker.cost_ms(batch_c) / (batch_c as f32);
                self.batched_spec_ms_per_tok_ema[batch_c] = base_ms_per_tok;
            }
            return false;
        }
        if self.batched_cost_tracker.samples[batch_c] >= 2
            && self.batched_spec_samples[batch_c] >= 4
        {
            let base_ms_per_tok = self.batched_cost_tracker.cost_ms(batch_c) / (batch_c as f32);
            let ema = self.batched_spec_ms_per_tok_ema[batch_c];
            if ema > base_ms_per_tok * 1.12 {
                self.batched_dfly_cooldown[batch_c] = 7;
                self.batched_dfly_roi_skips = self.batched_dfly_roi_skips.saturating_add(1);
                return false;
            }
            if ema > base_ms_per_tok * 1.03 {
                self.batched_dfly_cooldown[batch_c] = 3;
                self.batched_dfly_roi_skips = self.batched_dfly_roi_skips.saturating_add(1);
                return false;
            }
        }
        true
    }

    pub fn observe_batched_spec_outcome(
        &mut self,
        batch_c: usize,
        verify_m: usize,
        verify_ms: f32,
        draft_ms: f32,
        drafted_dfly: usize,
        accepted_total: usize,
    ) {
        self.observe_batched_verify_ms(verify_m, verify_ms);
        if !(2..=4).contains(&batch_c)
            || drafted_dfly == 0
            || !verify_ms.is_finite()
            || verify_ms <= 0.05
        {
            return;
        }
        let d_ms = if draft_ms.is_finite() && draft_ms >= 0.0 {
            draft_ms
        } else {
            0.0
        };
        self.batched_cost_tracker.observe_draft_ms(d_ms);
        let committed = batch_c.saturating_add(accepted_total).max(1) as f32;
        let ms_per_tok = ((verify_ms + d_ms) / committed).clamp(0.1, 500.0);
        let prev_n = self.batched_spec_samples[batch_c];
        if prev_n == 0 {
            self.batched_spec_ms_per_tok_ema[batch_c] = ms_per_tok;
        } else {
            let alpha = if prev_n < 6 { 0.30 } else { 0.15 };
            self.batched_spec_ms_per_tok_ema[batch_c] =
                (1.0 - alpha) * self.batched_spec_ms_per_tok_ema[batch_c] + alpha * ms_per_tok;
        }
        self.batched_spec_samples[batch_c] = prev_n.saturating_add(1);
        let has_real_base = self.batched_cost_tracker.samples[batch_c] >= 2;
        if self.batched_spec_samples[batch_c] >= 4 {
            let base_ms_per_tok = self.batched_cost_tracker.cost_ms(batch_c) / (batch_c as f32);
            let ratio = self.batched_spec_ms_per_tok_ema[batch_c] / base_ms_per_tok.max(0.1);
            if has_real_base {
                if ratio > 1.12 {
                    self.batched_dfly_cooldown[batch_c] = 8;
                } else if ratio > 1.03 {
                    self.batched_dfly_cooldown[batch_c] = 4;
                }
            } else if ratio > 1.18 {
                self.batched_dfly_cooldown[batch_c] = 4;
            }
        }
    }

    pub fn reset_slot(&mut self, slot_id: usize) {
        if self.active_slot == Some(slot_id) {
            self.active_slot = None;
            self.suffix.reset();
        }
    }

    pub fn plan_pre_draft(
        &mut self,
        slot_id: usize,
        history: &[i32],
        anchor_tok: i32,
        max_draft: usize,
    ) -> DflyPreDraftAction {
        let cap_k = max_draft.min(DFLY_KMAX);
        if cap_k == 0 {
            return DflyPreDraftAction::Skip;
        }
        if self.deterministic {
            self.dfly_drafts_total = self.dfly_drafts_total.saturating_add(1);
            return DflyPreDraftAction::RunDfly {
                k_req: self.base_max_k.min(cap_k).max(1),
                min_conf_j1: self.base_conf_threshold,
            };
        }

        if self.active_slot != Some(slot_id) {
            self.active_slot = Some(slot_id);
            self.suffix.reset();
        }
        self.suffix.sync_with_anchor(history, anchor_tok);

        let suf_cap = cap_k.min(self.expand_max_k.saturating_add(1)).min(SUFFIX_MAX_DRAFT);
        if let Some(mut sm) = self.suffix.draft(suf_cap, DFLY_SUFFIX_MIN_MATCH_LEN) {
            let p_suf = self.suffix.estimated_accept_prob(sm.match_len);
            let mut suf_confs = [0.0f32; SUFFIX_MAX_DRAFT];
            for c in &mut suf_confs[..sm.len] {
                *c = p_suf;
            }
            let best_suf_k = self.cost_tracker.choose_post_draft_k(&suf_confs[..sm.len], 1.0);
            if best_suf_k >= 2 || (best_suf_k == 1 && sm.match_len >= 6) {
                let suf_etok =
                    LiveVerifyCostTracker::expected_tokens(&suf_confs[..best_suf_k], 1.0, best_suf_k);
                let suf_rate = suf_etok / self.cost_tracker.cost_ms(1 + best_suf_k);
                let base_rate = 1.0 / self.cost_tracker.cost_ms(1);
                let dfly_p = self.entropy_gate.ema_accept.clamp(0.15, 0.92);
                let dfly_k = self.base_max_k.min(cap_k);
                let mut dfly_confs = [dfly_p; DFLY_KMAX];
                for c in &mut dfly_confs[..dfly_k] {
                    *c = dfly_p;
                }
                let dfly_etok =
                    LiveVerifyCostTracker::expected_tokens(&dfly_confs[..dfly_k], 1.0, dfly_k);
                let dfly_rate = dfly_etok
                    / (self.cost_tracker.cost_ms(1 + dfly_k) + self.cost_tracker.draft_ms_ema);
                if suf_rate > base_rate && (suf_rate >= dfly_rate * 0.96 || sm.match_len >= 6) {
                    sm.len = best_suf_k;
                    self.suffix_drafts_total = self.suffix_drafts_total.saturating_add(1);
                    return DflyPreDraftAction::SuffixDraft(sm);
                }
            }
        }

        let eff_base_k = self
            .base_max_k
            .max(DFLY_WAVE10_BASE_MAX_K)
            .min(self.expand_max_k);
        let rec_k = self
            .entropy_gate
            .recommend_k_req(eff_base_k, self.expand_max_k);
        if rec_k == 0 {
            self.entropy_skips_total = self.entropy_skips_total.saturating_add(1);
            return DflyPreDraftAction::Skip;
        }
        let k_req = rec_k.min(cap_k).max(1);
        let min_conf_j1 = if self.base_conf_threshold.is_finite() && self.base_conf_threshold > 0.0
        {
            self.base_conf_threshold.min(0.32)
        } else {
            0.0
        };
        self.dfly_drafts_total = self.dfly_drafts_total.saturating_add(1);
        DflyPreDraftAction::RunDfly { k_req, min_conf_j1 }
    }

    pub fn decide_after_j1(&mut self, conf_1: f32, k_req: usize) -> DflyJ1Decision {
        let kr = k_req.clamp(1, DFLY_KMAX);
        let raw_floor = if self.deterministic {
            self.base_conf_threshold
        } else if self.base_conf_threshold.is_finite() && self.base_conf_threshold > 0.0 {
            self.base_conf_threshold.min(0.32)
        } else {
            0.0
        };
        if !dfly_should_accept_conf(conf_1, raw_floor) {
            self.j1_aborts_total = self.j1_aborts_total.saturating_add(1);
            if !self.deterministic {
                self.entropy_gate.observe_j1_abort();
            }
            return DflyJ1Decision {
                abort_all: true,
                lm_head_rows: 0,
            };
        }
        if self.deterministic {
            return DflyJ1Decision {
                abort_all: false,
                lm_head_rows: kr,
            };
        }
        let f_j1 = self.split_cal.factor_j1();
        let p1 = if conf_1.is_finite() {
            (conf_1 * f_j1).clamp(0.0, 0.99)
        } else {
            0.0
        };
        let d_ms = self.cost_tracker.draft_ms_ema.clamp(0.4, 10.0);
        let sunk_ms = (d_ms * 0.55).clamp(0.4, 5.0);
        let r0 = 1.0f32 / (self.cost_tracker.cost_ms(1) + sunk_ms);
        let r1 = (1.0f32 + p1) / (self.cost_tracker.cost_ms(2) + d_ms);
        if r1 <= r0 * 1.015 {
            self.j1_aborts_total = self.j1_aborts_total.saturating_add(1);
            self.entropy_gate.observe_j1_abort();
            return DflyJ1Decision {
                abort_all: true,
                lm_head_rows: 0,
            };
        }
        self.entropy_gate.observe_j1_pass();
        if kr == 1 || p1 < DFLY_J1_SINGLE_ROW_MIN_P1 {
            return DflyJ1Decision {
                abort_all: false,
                lm_head_rows: 1,
            };
        }
        let mut best_lm_rows = 1usize;
        let mut best_opt_r = r1;
        let mut surv = p1;
        let mut etok = 1.0f32 + p1;
        for k in 2..=kr {
            let bonus = if k <= 3 { 0.12f32 } else { 0.06f32 };
            let p_j = (p1 + bonus).clamp(0.30, 0.92);
            surv *= p_j;
            etok += surv;
            let rk = etok / (self.cost_tracker.cost_ms(1 + k) + d_ms);
            if rk > best_opt_r {
                best_opt_r = rk;
                best_lm_rows = k;
            }
        }
        DflyJ1Decision {
            abort_all: false,
            lm_head_rows: best_lm_rows,
        }
    }

    pub fn select_post_draft_k(&self, confs: &[f32]) -> usize {
        if confs.is_empty() {
            return 0;
        }
        if self.deterministic {
            let mut k = 0usize;
            for &c in confs.iter().take(DFLY_KMAX) {
                if !dfly_should_accept_conf(c, self.base_conf_threshold) {
                    break;
                }
                k += 1;
            }
            return k;
        }
        let raw_floor = if self.base_conf_threshold.is_finite() && self.base_conf_threshold > 0.0 {
            self.base_conf_threshold.min(0.32)
        } else {
            0.0
        };
        if !dfly_should_accept_conf(confs[0], raw_floor) {
            return 0;
        }
        let d_ms = self.cost_tracker.draft_ms_ema;
        let mut cals = self.split_cal.factors_array();
        if self.split_cal.tail.samples < 4 {
            let boot_tail = cals[0].max(1.15);
            for c in &mut cals[1..] {
                *c = boot_tail;
            }
        }
        self.cost_tracker
            .choose_post_draft_k_per_pos_with_draft_ms(confs, &cals, d_ms, d_ms)
    }

    #[inline]
    pub fn min_batched_k1_conf(&self, batch_c: usize, per_req_draft_ms: f32) -> f32 {
        let p_min = self
            .batched_cost_tracker
            .batched_k1_min_accept(batch_c, per_req_draft_ms);
        let cal = self.split_cal.factor_batched();
        (p_min / cal).clamp(0.45, 0.78)
    }

    #[inline]
    pub fn min_batched_k1_marginal_conf(&self, batch_c: usize, cur_m: usize) -> f32 {
        let p_min = self
            .batched_cost_tracker
            .batched_k1_marginal_min_accept(batch_c, cur_m);
        let cal = self.split_cal.factor_batched();
        (p_min / cal).clamp(0.42, 0.72)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_step(
        &mut self,
        drafted: usize,
        accepted: usize,
        confs_used: &[f32],
        verify_m: usize,
        verify_ms: f32,
        draft_ms: f32,
        target_entropy_nats: f32,
        used_suffix: bool,
    ) {
        self.observe_single_verify_ms(verify_m, verify_ms);
        if !used_suffix && draft_ms > 0.0 {
            self.cost_tracker.observe_draft_ms(draft_ms);
        }
        if target_entropy_nats >= 0.0 {
            self.entropy_gate.observe_entropy(target_entropy_nats);
        }
        if drafted > 0 {
            if used_suffix {
                self.suffix.observe(drafted, accepted);
            } else {
                self.entropy_gate.observe_spec_outcome(drafted, accepted);
                self.conf_cal.observe(confs_used, accepted);
                self.split_cal.observe_single(confs_used, accepted);
            }
        }
    }
}

pub fn dfly_tensor_candidates(layer_idx: usize, suffix: &str) -> [String; 2] {
    [
        format!("model.dfly_layers.{layer_idx}.{suffix}"),
        format!("model.dfly_layers.layers.{layer_idx}.{suffix}"),
    ]
}

pub fn dfly_should_accept_conf(conf: f32, threshold: f32) -> bool {
    if !threshold.is_finite() || threshold <= 0.0 {
        return true;
    }
    conf.is_finite() && conf >= threshold
}

pub fn resolve_dfly_tensor<'a, T: Copy>(
    map: &'a BTreeMap<String, T>,
    candidates: &[&str],
) -> Result<T, String> {
    for &c in candidates {
        if let Some(&v) = map.get(c) {
            return Ok(v);
        }
    }
    Err(format!(
        "missing DFly2 tensor (tried {:?})",
        candidates
    ))
}
