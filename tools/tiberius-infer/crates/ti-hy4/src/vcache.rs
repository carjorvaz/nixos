use ti_cpu::{SkCode, HY4_E};

pub const VPROM_RING: usize = 8;
pub const VPROM_RING_PINNED: usize = 24;
pub const VPROM_MAX_PER_LAYER: usize = 4;
pub const VCACHE_DECAY: f64 = 0.992;
pub const VCACHE_HYST_STEADY: f32 = 1.25;
pub const VCACHE_HYST_WARMUP: f32 = 1.05;
pub const VCACHE_WARMUP_STEPS: u64 = 128;
pub const VCACHE_ADMIT_MIN_HITS: u16 = 2;
pub const VCACHE_PREFILL_SCORE_CAP: f32 = 56.0;
pub const VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT: f32 = 0.08;
pub const VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT: f32 = 0.10;
pub const VCACHE_STALE_PREFILL_VICTIM_DISCOUNT: f32 = 0.25;
pub const VCACHE_CROSS_CLASS_PENALTY: f32 = 1.5;

#[inline]
pub fn align4k(n: usize) -> usize {
    (n + 4095) & !4095
}

#[derive(Clone, Copy, Debug)]
pub struct GpuExpertEntry {
    pub dev_offset: usize,
    pub dn_off: usize,
    pub gu_code: SkCode,
    pub dn_code: SkCode,
    pub vcache_slot: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcacheSlotState {
    Free,
    Ready { ml: usize, eid: usize },
    Promoting { ml: usize, eid: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct VcachePromoteCmd {
    pub ml: usize,
    pub eid: usize,
    pub vslot: usize,
    pub dev_offset: usize,
    pub dn_off: usize,
    pub gu_code: SkCode,
    pub dn_code: SkCode,
    pub evicted: Option<(usize, usize)>,
}

pub struct AdaptiveVcache {
    pub n_slots: usize,
    pub slot_stride: usize,
    pub base_offset: usize,
    pub moe_layers: usize,
    pub decay: f64,
    pub slots: Vec<VcacheSlotState>,
    pub vscore: Vec<f32>,
    pub inv_scale: f64,
    pub promoting_mask: Vec<bool>,
    pub step_count: u64,
    pub promotes_total: u64,
    pub deterministic: bool,
    slot_offsets: Vec<usize>,
    slot_caps: Vec<usize>,
    access_hits: Vec<u16>,
    admit_min_hits: u16,
    slot_prefill_only: Vec<bool>,
    slot_prefill_step: Vec<u64>,
}

impl AdaptiveVcache {
    pub fn new(moe_layers: usize, n_slots: usize, slot_stride: usize, base_offset: usize) -> Self {
        assert!(slot_stride == 0 || (slot_stride & 255) == 0);
        assert!((base_offset & 255) == 0);
        let slot_offsets: Vec<usize> = (0..n_slots).map(|s| base_offset + s * slot_stride).collect();
        let slot_caps = vec![slot_stride; n_slots];
        Self {
            n_slots,
            slot_stride,
            base_offset,
            moe_layers,
            decay: VCACHE_DECAY,
            slots: vec![VcacheSlotState::Free; n_slots],
            vscore: vec![0.0f32; moe_layers * HY4_E],
            inv_scale: 1.0,
            promoting_mask: vec![false; moe_layers * HY4_E],
            step_count: 0,
            promotes_total: 0,
            deterministic: false,
            slot_offsets,
            slot_caps,
            access_hits: vec![0u16; moe_layers * HY4_E],
            admit_min_hits: VCACHE_ADMIT_MIN_HITS,
            slot_prefill_only: vec![false; n_slots],
            slot_prefill_step: vec![0u64; n_slots],
        }
    }

    pub fn new_with_slots(
        moe_layers: usize,
        slot_offsets: Vec<usize>,
        slot_caps: Vec<usize>,
        base_offset: usize,
    ) -> Self {
        assert_eq!(slot_offsets.len(), slot_caps.len());
        assert!((base_offset & 255) == 0);
        let mut max_cap = 0usize;
        for (&off, &cap) in slot_offsets.iter().zip(slot_caps.iter()) {
            assert!((off & 255) == 0);
            assert!(cap == 0 || (cap & 255) == 0);
            max_cap = max_cap.max(cap);
        }
        let n_slots = slot_offsets.len();
        Self {
            n_slots,
            slot_stride: max_cap,
            base_offset,
            moe_layers,
            decay: VCACHE_DECAY,
            slots: vec![VcacheSlotState::Free; n_slots],
            vscore: vec![0.0f32; moe_layers * HY4_E],
            inv_scale: 1.0,
            promoting_mask: vec![false; moe_layers * HY4_E],
            step_count: 0,
            promotes_total: 0,
            deterministic: false,
            slot_offsets,
            slot_caps,
            access_hits: vec![0u16; moe_layers * HY4_E],
            admit_min_hits: VCACHE_ADMIT_MIN_HITS,
            slot_prefill_only: vec![false; n_slots],
            slot_prefill_step: vec![0u64; n_slots],
        }
    }

    #[inline]
    pub fn seed_expert(&mut self, ml: usize, eid: usize, init_score: f32, init_hits: u16) {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            self.vscore[idx] = (init_score as f64 * self.inv_scale) as f32;
            self.access_hits[idx] = init_hits;
        }
    }

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
    }

    #[inline]
    pub fn score(&self, ml: usize, eid: usize) -> f32 {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            (self.vscore[idx] as f64 / self.inv_scale.max(1e-12)) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn advance_step(&mut self) {
        self.step_count += 1;
        self.inv_scale /= self.decay;
        if self.inv_scale > 1.0e12 {
            let norm = (1.0 / self.inv_scale) as f32;
            for s in &mut self.vscore {
                *s *= norm;
            }
            self.inv_scale = 1.0;
        }
        if (self.step_count & 63) == 0 {
            for h in &mut self.access_hits {
                *h >>= 1;
            }
        }
    }

    #[inline]
    pub fn record_access(&mut self, ml: usize, eid: usize, rw: f32) {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            let inc = ((1.0 + 0.5 * rw) as f64 * self.inv_scale) as f32;
            self.vscore[idx] += inc;
            self.access_hits[idx] = self.access_hits[idx].saturating_add(1);
        }
    }

    #[inline]
    pub fn record_prefill_chunk_access(
        &mut self,
        ml: usize,
        eid: usize,
        cnt: u16,
        resident_slot: Option<usize>,
    ) {
        if cnt == 0 {
            return;
        }
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            let boost = ((cnt as f32).sqrt() * 3.5).min(48.0);
            let cur_norm = self.score(ml, eid);
            let target_norm = (cur_norm + boost)
                .min(VCACHE_PREFILL_SCORE_CAP)
                .max(cur_norm);
            self.vscore[idx] = (target_norm as f64 * self.inv_scale) as f32;
            let hit_add = if cnt >= 4 { 2u16 } else { 1u16 };
            self.access_hits[idx] = self.access_hits[idx].saturating_add(hit_add);
        }
        if let Some(s) = resident_slot {
            if s < self.slot_prefill_step.len() {
                self.slot_prefill_step[s] = self.step_count;
            }
        }
    }

    #[inline]
    pub fn touch_decode_hit(
        &mut self,
        ml: usize,
        eid: usize,
        rw: f32,
        resident_slot: Option<usize>,
    ) {
        if let Some(s) = resident_slot {
            if s < self.slot_prefill_only.len() && self.slot_prefill_only[s] {
                self.slot_prefill_only[s] = false;
                let idx = ml * HY4_E + eid;
                if idx < self.vscore.len() && self.score(ml, eid) > 8.0 {
                    self.vscore[idx] = (8.0f64 * self.inv_scale) as f32;
                }
            }
        }
        self.record_access(ml, eid, rw);
    }

    #[inline]
    pub fn slot_is_prefill_only(&self, slot: usize) -> bool {
        self.slot_prefill_only.get(slot).copied().unwrap_or(false)
    }

    #[inline]
    fn effective_victim_score(&self, s_idx: usize, vml: usize, veid: usize, for_prefill: bool) -> f32 {
        let raw = self.vscore[vml * HY4_E + veid];
        let is_pf_slot = self.slot_prefill_only[s_idx];
        if for_prefill {
            if is_pf_slot {
                if self.step_count.saturating_sub(self.slot_prefill_step[s_idx]) >= 2 {
                    raw * VCACHE_STALE_PREFILL_VICTIM_DISCOUNT
                } else {
                    raw
                }
            } else {
                raw * VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT
            }
        } else if is_pf_slot {
            raw * VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT
        } else {
            raw
        }
    }

    #[inline]
    pub fn hyst_threshold(&self) -> f32 {
        if self.step_count < VCACHE_WARMUP_STEPS {
            VCACHE_HYST_WARMUP
        } else {
            VCACHE_HYST_STEADY
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_victim_slot(
        &mut self,
        ml: usize,
        cand_eid: usize,
        cand_score: f32,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        hyst: f32,
        active_mask: Option<&[u64; 8]>,
        for_prefill: bool,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if body_bytes > self.slot_stride
            || idx >= self.promoting_mask.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let cand_cap = align4k(body_bytes);
        let cand_admit = self.access_hits[idx] >= self.admit_min_hits;
        let mut has_exact_class = false;
        let mut best_exact: Option<(usize, f32, Option<(usize, usize)>)> = None;
        let mut best_fallback: Option<(usize, usize, f32, Option<(usize, usize)>)> = None;
        let mut best_cross: Option<(usize, usize, f32, Option<(usize, usize)>)> = None;

        for (s_idx, &st) in self.slots.iter().enumerate() {
            let cap = self.slot_caps[s_idx];
            if cap < body_bytes {
                continue;
            }
            let is_exact = cap == cand_cap;
            if is_exact {
                has_exact_class = true;
            }
            match st {
                VcacheSlotState::Free => {
                    if is_exact {
                        best_exact = Some((s_idx, -1.0, None));
                        break;
                    }
                    let take = best_fallback
                        .as_ref()
                        .map(|&(_, bcap, bv, _)| bv >= 0.0 || cap < bcap)
                        .unwrap_or(true);
                    if take {
                        best_fallback = Some((s_idx, cap, -1.0, None));
                    }
                    let take_cross = best_cross
                        .as_ref()
                        .map(|&(_, bcap, bv, _)| bv >= 0.0 || cap < bcap)
                        .unwrap_or(true);
                    if take_cross {
                        best_cross = Some((s_idx, cap, -1.0, None));
                    }
                }
                VcacheSlotState::Ready { ml: vml, eid: veid } => {
                    if !cand_admit {
                        continue;
                    }
                    if vml == ml {
                        match active_mask {
                            Some(mask) => {
                                if veid < HY4_E && ((mask[veid >> 6] >> (veid & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                            None => continue,
                        }
                    }
                    let vs = self.effective_victim_score(s_idx, vml, veid, for_prefill);
                    let eff_hyst = if vml == ml {
                        (hyst * 0.92).max(1.08)
                    } else {
                        hyst
                    };
                    if cand_score > vs * eff_hyst {
                        if is_exact {
                            let take = best_exact
                                .as_ref()
                                .map(|&(_, bv, _)| vs < bv)
                                .unwrap_or(true);
                            if take {
                                best_exact = Some((s_idx, vs, Some((vml, veid))));
                            }
                        } else {
                            let take = best_fallback
                                .as_ref()
                                .map(|&(_, bcap, bv, _)| {
                                    bv >= 0.0 && (cap < bcap || (cap == bcap && vs < bv))
                                })
                                .unwrap_or(true);
                            if take {
                                best_fallback = Some((s_idx, cap, vs, Some((vml, veid))));
                            }
                            if cand_score > vs * (eff_hyst * VCACHE_CROSS_CLASS_PENALTY) {
                                let take_cross = best_cross
                                    .as_ref()
                                    .map(|&(_, bcap, bv, _)| {
                                        bv >= 0.0 && (cap < bcap || (cap == bcap && vs < bv))
                                    })
                                    .unwrap_or(true);
                                if take_cross {
                                    best_cross = Some((s_idx, cap, vs, Some((vml, veid))));
                                }
                            }
                        }
                    }
                }
                VcacheSlotState::Promoting { .. } => {}
            }
        }

        let (vslot, evicted) = if has_exact_class {
            if let Some((s, _, ev)) = best_exact {
                (s, ev)
            } else {
                let (s, _, _, ev) = best_cross?;
                (s, ev)
            }
        } else {
            let (s, _, _, ev) = best_fallback?;
            (s, ev)
        };
        if let Some((eml, eeid)) = evicted {
            resident[eml * HY4_E + eeid] = None;
        }
        self.promoting_mask[idx] = true;
        self.slots[vslot] = VcacheSlotState::Promoting { ml, eid: cand_eid };
        self.slot_prefill_only[vslot] = for_prefill;
        if for_prefill {
            self.slot_prefill_step[vslot] = self.step_count;
        }
        Some(VcachePromoteCmd {
            ml,
            eid: cand_eid,
            vslot,
            dev_offset: self.slot_offsets[vslot],
            dn_off,
            gu_code,
            dn_code,
            evicted,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_eid(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
    ) -> Option<VcachePromoteCmd> {
        self.try_promote_eid_with_active(
            ml,
            cand_eid,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_eid_with_active(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        active_mask: Option<&[u64; 8]>,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if self.deterministic
            || self.n_slots == 0
            || idx >= self.vscore.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let cand_score = self.vscore[idx];
        let hyst = self.hyst_threshold();
        self.reserve_victim_slot(
            ml,
            cand_eid,
            cand_score,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            hyst,
            active_mask,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_promote_prefill_eid_with_active(
        &mut self,
        ml: usize,
        cand_eid: usize,
        resident: &mut [Option<GpuExpertEntry>],
        body_bytes: usize,
        dn_off: usize,
        gu_code: SkCode,
        dn_code: SkCode,
        active_mask: Option<&[u64; 8]>,
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if self.deterministic
            || self.n_slots == 0
            || idx >= self.vscore.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let cand_score = self.vscore[idx];
        let hyst = self.hyst_threshold();
        self.reserve_victim_slot(
            ml,
            cand_eid,
            cand_score,
            resident,
            body_bytes,
            dn_off,
            gu_code,
            dn_code,
            hyst,
            active_mask,
            true,
        )
    }

    pub fn plan_layer_promotions<F>(
        &mut self,
        ml: usize,
        layer_misses: &[(usize, f32)],
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        max_cmds: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_layer_promotions_with_active(ml, layer_misses, resident, meta_of, max_cmds, None)
    }

    pub fn plan_layer_promotions_with_active<F>(
        &mut self,
        ml: usize,
        layer_misses: &[(usize, f32)],
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        max_cmds: usize,
        active_mask: Option<&[u64; 8]>,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        if self.deterministic || self.n_slots == 0 || max_cmds == 0 || layer_misses.is_empty() {
            return Vec::new();
        }
        let mut seen = [false; HY4_E];
        let mut raw_cands: [(usize, f32); HY4_E] = [(0, 0.0); HY4_E];
        let mut n_raw = 0usize;
        let mut any_admitted = false;
        for &(eid, _) in layer_misses {
            if eid >= HY4_E || seen[eid] {
                continue;
            }
            seen[eid] = true;
            let idx = ml * HY4_E + eid;
            if idx < self.vscore.len() && resident[idx].is_none() && !self.promoting_mask[idx] {
                raw_cands[n_raw] = (eid, self.vscore[idx]);
                n_raw += 1;
                if self.access_hits[idx] >= self.admit_min_hits {
                    any_admitted = true;
                }
            }
        }
        if n_raw == 0 {
            return Vec::new();
        }

        let hyst = self.hyst_threshold();
        let same_hyst = (hyst * 0.92).max(1.08);
        let mut any_free = false;
        let mut class_caps = [0usize; 8];
        let mut class_free = [false; 8];
        let mut class_min_other = [f32::INFINITY; 8];
        let mut class_min_same = [f32::INFINITY; 8];
        let mut n_classes = 0usize;
        let mut class_overflow = false;

        for (s_idx, &st) in self.slots.iter().enumerate() {
            let cap = self.slot_caps[s_idx];
            let mut ci = 0usize;
            while ci < n_classes && class_caps[ci] != cap {
                ci += 1;
            }
            if ci == n_classes {
                if n_classes < 8 {
                    class_caps[n_classes] = cap;
                    n_classes += 1;
                } else {
                    class_overflow = true;
                }
            }
            match st {
                VcacheSlotState::Free => {
                    any_free = true;
                    if ci < n_classes {
                        class_free[ci] = true;
                    }
                }
                VcacheSlotState::Ready { ml: vml, eid: veid } => {
                    if !any_admitted {
                        continue;
                    }
                    if vml == ml {
                        match active_mask {
                            Some(mask) => {
                                if veid < HY4_E && ((mask[veid >> 6] >> (veid & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                            None => continue,
                        }
                        if ci < n_classes {
                            let vs = self.effective_victim_score(s_idx, vml, veid, false);
                            if vs < class_min_same[ci] {
                                class_min_same[ci] = vs;
                            }
                        }
                    } else if ci < n_classes {
                        let vs = self.effective_victim_score(s_idx, vml, veid, false);
                        if vs < class_min_other[ci] {
                            class_min_other[ci] = vs;
                        }
                    }
                }
                VcacheSlotState::Promoting { .. } => {}
            }
        }

        if !any_free && !any_admitted {
            return Vec::new();
        }

        raw_cands[..n_raw].sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut cmds = Vec::with_capacity(max_cmds);
        for &(cand_eid, cand_score) in &raw_cands[..n_raw] {
            if cmds.len() >= max_cmds {
                break;
            }
            let idx = ml * HY4_E + cand_eid;
            let cand_admit = self.access_hits[idx] >= self.admit_min_hits;
            if !any_free && !cand_admit {
                continue;
            }
            if idx >= self.promoting_mask.len()
                || resident[idx].is_some()
                || self.promoting_mask[idx]
            {
                continue;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, cand_eid) else {
                continue;
            };
            if body_bytes > self.slot_stride {
                continue;
            }
            if !class_overflow {
                let cand_cap = align4k(body_bytes);
                let mut exact_ci = None;
                for ci in 0..n_classes {
                    if class_caps[ci] == cand_cap {
                        exact_ci = Some(ci);
                        break;
                    }
                }
                let can_win = if let Some(ci) = exact_ci {
                    let mut ok = class_free[ci]
                        || (cand_admit
                            && (cand_score > class_min_other[ci] * hyst
                                || cand_score > class_min_same[ci] * same_hyst));
                    if !ok {
                        let cross_hyst = hyst * VCACHE_CROSS_CLASS_PENALTY;
                        let cross_same = same_hyst * VCACHE_CROSS_CLASS_PENALTY;
                        for ci2 in 0..n_classes {
                            if class_caps[ci2] > cand_cap
                                && (class_free[ci2]
                                    || (cand_admit
                                        && (cand_score > class_min_other[ci2] * cross_hyst
                                            || cand_score > class_min_same[ci2] * cross_same)))
                            {
                                ok = true;
                                break;
                            }
                        }
                    }
                    ok
                } else {
                    let mut ok = false;
                    for ci in 0..n_classes {
                        if class_caps[ci] >= body_bytes
                            && (class_free[ci]
                                || (cand_admit
                                    && (cand_score > class_min_other[ci] * hyst
                                        || cand_score > class_min_same[ci] * same_hyst)))
                        {
                            ok = true;
                            break;
                        }
                    }
                    ok
                };
                if !can_win {
                    continue;
                }
            }
            if let Some(cmd) = self.reserve_victim_slot(
                ml,
                cand_eid,
                cand_score,
                resident,
                body_bytes,
                dn_off,
                gu_code,
                dn_code,
                hyst,
                active_mask,
                false,
            ) {
                cmds.push(cmd);
            }
        }
        cmds
    }

    pub fn complete_promotion(
        &mut self,
        cmd: &VcachePromoteCmd,
        resident: &mut [Option<GpuExpertEntry>],
    ) {
        let idx = cmd.ml * HY4_E + cmd.eid;
        if idx < self.promoting_mask.len() {
            self.promoting_mask[idx] = false;
            resident[idx] = Some(GpuExpertEntry {
                dev_offset: cmd.dev_offset,
                dn_off: cmd.dn_off,
                gu_code: cmd.gu_code,
                dn_code: cmd.dn_code,
                vcache_slot: cmd.vslot as i32,
            });
        }
        if cmd.vslot < self.slots.len() {
            self.slots[cmd.vslot] = VcacheSlotState::Ready {
                ml: cmd.ml,
                eid: cmd.eid,
            };
        }
        self.promotes_total += 1;
    }

    pub fn plan_global_rebalance<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_global_rebalance_inner(resident, meta_of, limit, false)
    }

    pub fn plan_prefill_global_rebalance<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        self.plan_global_rebalance_inner(resident, meta_of, limit, true)
    }

    fn plan_global_rebalance_inner<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
        for_prefill: bool,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        if self.deterministic || self.n_slots == 0 || limit == 0 {
            return Vec::new();
        }
        let max_moves = limit.min(self.n_slots / 2).max(1);
        let mut misses: Vec<(usize, usize, f32)> = Vec::new();
        for ml in 0..self.moe_layers {
            for eid in 0..HY4_E {
                let idx = ml * HY4_E + eid;
                if resident[idx].is_none()
                    && !self.promoting_mask[idx]
                    && self.vscore[idx] > 0.0
                    && self.access_hits[idx] >= self.admit_min_hits
                {
                    misses.push((ml, eid, self.vscore[idx]));
                }
            }
        }
        misses.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut victims: Vec<(usize, usize, f32, Option<(usize, usize)>)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(s_idx, &st)| match st {
                VcacheSlotState::Free => Some((s_idx, self.slot_caps[s_idx], -1.0, None)),
                VcacheSlotState::Ready { ml, eid } => Some((
                    s_idx,
                    self.slot_caps[s_idx],
                    self.effective_victim_score(s_idx, ml, eid, for_prefill),
                    Some((ml, eid)),
                )),
                VcacheSlotState::Promoting { .. } => None,
            })
            .collect();
        victims.sort_by(|a, b| a.2.total_cmp(&b.2));

        let hyst = VCACHE_HYST_WARMUP;
        let mut cmds = Vec::new();
        let mut victim_used = vec![false; victims.len()];
        for (ml, eid, cand_score) in misses {
            if cmds.len() >= max_moves {
                break;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, eid) else {
                continue;
            };
            if body_bytes > self.slot_stride {
                continue;
            }
            let cand_cap = align4k(body_bytes);
            let has_exact = self.slot_caps.iter().any(|&c| c == cand_cap);
            let mut chosen: Option<usize> = None;
            for (vi, &(_, vcap, v_score, evicted)) in victims.iter().enumerate() {
                if victim_used[vi] || vcap < body_bytes {
                    continue;
                }
                if has_exact && vcap != cand_cap {
                    continue;
                }
                if evicted.is_some() && cand_score <= v_score * hyst {
                    if has_exact {
                        break;
                    }
                    continue;
                }
                chosen = Some(vi);
                break;
            }
            if chosen.is_none() && has_exact {
                let cross_hyst = hyst * VCACHE_CROSS_CLASS_PENALTY;
                for (vi, &(_, vcap, v_score, evicted)) in victims.iter().enumerate() {
                    if victim_used[vi] || vcap <= cand_cap {
                        continue;
                    }
                    if evicted.is_some() && cand_score <= v_score * cross_hyst {
                        break;
                    }
                    chosen = Some(vi);
                    break;
                }
            }
            let Some(vi) = chosen else {
                continue;
            };
            victim_used[vi] = true;
            let (vslot, _, _, evicted) = victims[vi];
            if let Some((eml, eeid)) = evicted {
                resident[eml * HY4_E + eeid] = None;
            }
            self.promoting_mask[ml * HY4_E + eid] = true;
            self.slots[vslot] = VcacheSlotState::Promoting { ml, eid };
            self.slot_prefill_only[vslot] = for_prefill;
            if for_prefill {
                self.slot_prefill_step[vslot] = self.step_count;
            }
            cmds.push(VcachePromoteCmd {
                ml,
                eid,
                vslot,
                dev_offset: self.slot_offsets[vslot],
                dn_off,
                gu_code,
                dn_code,
                evicted,
            });
        }
        cmds
    }
}
