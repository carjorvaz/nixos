use ti_cpu::{SkCode, HY4_E};

pub const VPROM_RING: usize = 8;
pub const VPROM_MAX_PER_LAYER: usize = 4;
pub const VCACHE_DECAY: f64 = 0.992;
pub const VCACHE_HYST_STEADY: f32 = 1.25;
pub const VCACHE_HYST_WARMUP: f32 = 1.05;
pub const VCACHE_WARMUP_STEPS: u64 = 128;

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
}

impl AdaptiveVcache {
    pub fn new(moe_layers: usize, n_slots: usize, slot_stride: usize, base_offset: usize) -> Self {
        assert!(slot_stride == 0 || (slot_stride & 255) == 0);
        assert!((base_offset & 255) == 0);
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
    }

    #[inline]
    pub fn record_access(&mut self, ml: usize, eid: usize, rw: f32) {
        let idx = ml * HY4_E + eid;
        if idx < self.vscore.len() {
            let inc = ((0.5 + 4.0 * rw) as f64 * self.inv_scale) as f32;
            self.vscore[idx] += inc;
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
    ) -> Option<VcachePromoteCmd> {
        let idx = ml * HY4_E + cand_eid;
        if body_bytes > self.slot_stride
            || idx >= self.promoting_mask.len()
            || resident[idx].is_some()
            || self.promoting_mask[idx]
        {
            return None;
        }
        let mut best_slot: Option<(usize, f32, Option<(usize, usize)>)> = None;
        for (s_idx, &st) in self.slots.iter().enumerate() {
            match st {
                VcacheSlotState::Free => {
                    best_slot = Some((s_idx, -1.0, None));
                    break;
                }
                VcacheSlotState::Ready { ml: vml, eid: veid } => {
                    if vml == ml {
                        continue;
                    }
                    let vs = self.vscore[vml * HY4_E + veid];
                    if cand_score > vs * hyst {
                        let take = best_slot
                            .as_ref()
                            .map(|&(_, bv, _)| vs < bv)
                            .unwrap_or(true);
                        if take {
                            best_slot = Some((s_idx, vs, Some((vml, veid))));
                        }
                    }
                }
                VcacheSlotState::Promoting { .. } => {}
            }
        }

        let (vslot, _, evicted) = best_slot?;
        if let Some((eml, eeid)) = evicted {
            resident[eml * HY4_E + eeid] = None;
        }
        self.promoting_mask[ml * HY4_E + cand_eid] = true;
        self.slots[vslot] = VcacheSlotState::Promoting { ml, eid: cand_eid };
        Some(VcachePromoteCmd {
            ml,
            eid: cand_eid,
            vslot,
            dev_offset: self.base_offset + vslot * self.slot_stride,
            dn_off,
            gu_code,
            dn_code,
            evicted,
        })
    }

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
        self.reserve_victim_slot(ml, cand_eid, cand_score, resident, body_bytes, dn_off, gu_code, dn_code, hyst)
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
        if self.deterministic || self.n_slots == 0 || max_cmds == 0 || layer_misses.is_empty() {
            return Vec::new();
        }
        let mut cands: Vec<(usize, f32)> = layer_misses
            .iter()
            .filter_map(|&(eid, _)| {
                let idx = ml * HY4_E + eid;
                if idx < self.vscore.len()
                    && resident[idx].is_none()
                    && !self.promoting_mask[idx]
                {
                    Some((eid, self.vscore[idx]))
                } else {
                    None
                }
            })
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));

        let hyst = self.hyst_threshold();
        let mut cmds = Vec::with_capacity(max_cmds);

        for (cand_eid, cand_score) in cands {
            if cmds.len() >= max_cmds {
                break;
            }
            let idx = ml * HY4_E + cand_eid;
            if idx >= self.promoting_mask.len()
                || resident[idx].is_some()
                || self.promoting_mask[idx]
            {
                continue;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, cand_eid) else {
                continue;
            };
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
        if self.deterministic || self.n_slots == 0 || limit == 0 {
            return Vec::new();
        }
        let max_moves = limit.min(self.n_slots / 2).max(1);
        let mut misses: Vec<(usize, usize, f32)> = Vec::new();
        for ml in 0..self.moe_layers {
            for eid in 0..HY4_E {
                let idx = ml * HY4_E + eid;
                if resident[idx].is_none() && !self.promoting_mask[idx] && self.vscore[idx] > 0.0 {
                    misses.push((ml, eid, self.vscore[idx]));
                }
            }
        }
        misses.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut victims: Vec<(usize, f32, Option<(usize, usize)>)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(s_idx, &st)| match st {
                VcacheSlotState::Free => Some((s_idx, -1.0, None)),
                VcacheSlotState::Ready { ml, eid } => Some((s_idx, self.vscore[ml * HY4_E + eid], Some((ml, eid)))),
                VcacheSlotState::Promoting { .. } => None,
            })
            .collect();
        victims.sort_by(|a, b| a.1.total_cmp(&b.1));

        let hyst = VCACHE_HYST_WARMUP;
        let mut cmds = Vec::new();
        let mut v_i = 0usize;
        for (ml, eid, cand_score) in misses {
            if cmds.len() >= max_moves || v_i >= victims.len() {
                break;
            }
            let (vslot, v_score, evicted) = victims[v_i];
            if evicted.is_some() && cand_score <= v_score * hyst {
                break;
            }
            let Some((body_bytes, dn_off, gu_code, dn_code)) = meta_of(ml, eid) else {
                continue;
            };
            if body_bytes > self.slot_stride {
                continue;
            }
            if let Some((eml, eeid)) = evicted {
                resident[eml * HY4_E + eeid] = None;
            }
            self.promoting_mask[ml * HY4_E + eid] = true;
            self.slots[vslot] = VcacheSlotState::Promoting { ml, eid };
            cmds.push(VcachePromoteCmd {
                ml,
                eid,
                vslot,
                dev_offset: self.base_offset + vslot * self.slot_stride,
                dn_off,
                gu_code,
                dn_code,
                evicted,
            });
            v_i += 1;
        }
        cmds
    }
}
