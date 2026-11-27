//! `vcache`: Two-tier VRAM expert cache (`static` + `vcache`) with lazy EMA scoring & hysteresis.
//!
//! Splits the GPU expert budget (`<= VRAM_HARD_CAP_BYTES`) into:
//! - `static`: tightly packed by `TIEXPROF` rank / `vram_load_order` (never evicted)
//! - `vcache`: uniform `slot_stride`-aligned (`4096`-byte aligned) slots pre-populated with
//!   the next ranked experts, supporting async decode promotion (`VPROM_RING = 8`, `hyst = 1.25`
//!   / `1.05` warmup, max `4` promotions per layer) and post-prefill rebalancing.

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
    pub vcache_slot: i32, // -1 if static, >= 0 if inside vcache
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
    pub vscore: Vec<f32>,      // [moe_layers * HY4_E]
    pub inv_scale: f64,        // starts at 1.0, divided by `decay` per decode/prefill step
    pub promoting_mask: Vec<bool>, // [moe_layers * HY4_E]
    pub step_count: u64,
    pub promotes_total: u64,
}

impl AdaptiveVcache {
    pub fn new(moe_layers: usize, n_slots: usize, slot_stride: usize, base_offset: usize) -> Self {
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
        }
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
        if body_bytes > self.slot_stride {
            return None;
        }
        // Pick Free slot first, otherwise lowest-score Ready victim not belonging to active layer `ml`
        // (so we never race with `stream` still reading layer `ml` or same-step eviction).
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

    /// Attempt to reserve a vcache slot for an expert `(ml, cand_eid)` already on GPU (D2D promotion).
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
        if self.n_slots == 0 || idx >= self.vscore.len() || resident[idx].is_some() || self.promoting_mask[idx] {
            return None;
        }
        let cand_score = self.vscore[idx];
        let hyst = self.hyst_threshold();
        self.reserve_victim_slot(ml, cand_eid, cand_score, resident, body_bytes, dn_off, gu_code, dn_code, hyst)
    }

    /// Pick up to `max_cmds` `(ml, eid)` misses from `layer_misses` to promote into `vcache`.
    /// Each returned `VcachePromoteCmd` marks `promoting_mask[cand]` and transitions the victim
    /// slot to `Promoting` while unlinking `resident[evicted]` immediately.
    pub fn plan_layer_promotions<F>(
        &mut self,
        ml: usize,
        layer_misses: &[(usize, f32)],
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        max_cmds: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>, // (body_bytes, dn_off, gu, dn)
    {
        if self.n_slots == 0 || max_cmds == 0 || layer_misses.is_empty() {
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

    /// Global prefill rebalance across all layers/experts after `M >= 16` chunks.
    pub fn plan_global_rebalance<F>(
        &mut self,
        resident: &mut [Option<GpuExpertEntry>],
        meta_of: F,
        limit: usize,
    ) -> Vec<VcachePromoteCmd>
    where
        F: Fn(usize, usize) -> Option<(usize, usize, SkCode, SkCode)>,
    {
        if self.n_slots == 0 || limit == 0 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcache_ema_hysteresis_promotion_and_eviction() {
        let moe_layers = 4;
        let mut resident = vec![None; moe_layers * HY4_E];
        let mut vc = AdaptiveVcache::new(moe_layers, 2, 4096, 8192);

        // Pre-seed slot 0 and slot 1 with low-score experts from layer 0
        vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
        vc.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 2 };
        resident[1] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 2048,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S5K,
            vcache_slot: 0,
        });
        resident[2] = Some(GpuExpertEntry {
            dev_offset: 8192 + 4096,
            dn_off: 2048,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        vc.record_access(0, 1, 0.1);
        vc.record_access(0, 2, 0.2);

        vc.advance_step();
        // Hot miss in layer 1 scores much higher than victims in layer 0
        for _ in 0..5 {
            vc.record_access(1, 42, 0.8);
            vc.advance_step();
        }
        let cmds = vc.plan_layer_promotions(
            1,
            &[(42, 0.8)],
            &mut resident,
            |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
        );
        assert_eq!(cmds.len(), 1);
        assert_eq!(cmds[0].evicted, Some((0, 1)));
        assert!(resident[1].is_none());
        assert!(resident[HY4_E + 42].is_none()); // Not usable until complete_promotion!
        vc.complete_promotion(&cmds[0], &mut resident);
        assert!(resident[HY4_E + 42].is_some());
        assert_eq!(vc.promotes_total, 1);
    }
}
