//! Adaptive `~14 GiB` exclusive VRAM hot-expert cache (`vcache`) with parallel double-buffered
//! preload, non-blocking 4-slot promotion ring, and `madvise(MADV_DONTNEED)`.

use std::ffi::c_void;

use ti_cuda::{CudaBuffer, CudaContext, CudaEvent, CudaPinnedBuffer, CudaStream};
use ti_format::gguf::GgmlType;

use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::CpuMoeExperts;
use crate::profile::rank_layer_experts;

pub const DSV41_VRAM_HARD_CAP_BYTES: usize = 20_900usize * 1024 * 1024; // ~20.41 GiB (< 21,504 MiB watchdog)
const VPROM_RING_LEN: usize = 40;
const PRELOAD_BATCH: usize = 8;

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

#[inline]
pub(crate) fn madvise_dontneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        const PAGE: usize = 4096;
        const MADV_DONTNEED: i32 = 4;
        let start = (ptr as usize + PAGE - 1) & !(PAGE - 1);
        let end = (ptr as usize + len) & !(PAGE - 1);
        if end > start {
            let _ = madvise(start as *mut c_void, end - start, MADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, len);
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[derive(Clone, Copy)]
pub struct VramExpertLoc {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
}

struct LayerVcache {
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    slot_stride: usize,
    n_slots: usize,
    slab: CudaBuffer,
    slot_to_exp: Vec<u16>,     // length n_slots
    exp_to_slot: Vec<i16>,     // length n_expert (-1 = host only)
    ema_score: Vec<f32>,       // length n_expert
    promoting_slot: Vec<bool>, // length n_slots
    promoting_exp: Vec<bool>,  // length n_expert
}

#[derive(Clone, Copy)]
struct PromoteCmd {
    il: usize,
    slot: usize,
    new_eid: usize,
}

struct VpromSlot {
    pin: CudaPinnedBuffer,
    ev_evict_safe: CudaEvent,
    ev_done: CudaEvent,
    pending: Option<PromoteCmd>,
}

pub struct Dsv41Vcache {
    layers: Vec<LayerVcache>,
    copy_stream: CudaStream,
    vprom_ring: Vec<VpromSlot>,
    vprom_cursor: usize,
    pub enabled: bool,
    pub resident_experts: usize,
    pub total_vram_bytes: usize,
    pub hits: u64,
    pub accesses: u64,
    pub swaps: u64,
}

impl Dsv41Vcache {
    pub fn new(
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        budget_mib: Option<usize>,
        pool: &Dsv41CpuPool,
        initial_profile: Option<&[u64]>,
    ) -> Result<Self, String> {
        let copy_stream = ctx.new_stream()?;
        let (free_b, total_b) = ctx.mem_info()?;
        let used_b = total_b.saturating_sub(free_b);

        let target_bytes = match budget_mib {
            Some(0) => 0,
            Some(mib) => {
                let req = mib * 1024 * 1024;
                let max_safe = DSV41_VRAM_HARD_CAP_BYTES.saturating_sub(used_b);
                req.min(max_safe)
            }
            None => DSV41_VRAM_HARD_CAP_BYTES
                .saturating_sub(used_b)
                .min(free_b.saturating_sub(512 * 1024 * 1024)),
        };

        let n_layers = moe.layers.len();
        let slot_strides: Vec<usize> = moe
            .layers
            .iter()
            .map(|l| align256(l.gate_mat_bytes) + align256(l.up_mat_bytes) + align256(l.down_mat_bytes))
            .collect();
        let max_slot_bytes = slot_strides.iter().copied().max().unwrap_or(16 * 1024 * 1024);

        if target_bytes < max_slot_bytes * n_layers {
            return Ok(Self {
                layers: Vec::new(),
                copy_stream,
                vprom_ring: Vec::new(),
                vprom_cursor: 0,
                enabled: false,
                resident_experts: 0,
                total_vram_bytes: 0,
                hits: 0,
                accesses: 0,
                swaps: 0,
            });
        }

        let per_layer_budget = target_bytes / n_layers;
        let per_layer_slots: Vec<usize> = slot_strides
            .iter()
            .map(|&st| (per_layer_budget / st).min(n_expert))
            .collect();

        let mut layers = Vec::with_capacity(n_layers);
        let mut resident_experts = 0usize;
        let mut total_vram_bytes = 0usize;

        for il in 0..n_layers {
            let lr = &moe.layers[il];
            let up_off = align256(lr.gate_mat_bytes);
            let down_off = up_off + align256(lr.up_mat_bytes);
            let slot_stride = down_off + align256(lr.down_mat_bytes);
            let n_slots = per_layer_slots[il];
            let slab = ctx.alloc_bytes(n_slots * slot_stride)?;
            total_vram_bytes += slab.bytes();

            let mut slot_to_exp = vec![0u16; n_slots];
            let mut exp_to_slot = vec![-1i16; n_expert];
            let mut ema_score = vec![0.0f32; n_expert];

            if let Some(counts) = initial_profile {
                let ranked = rank_layer_experts(counts, il, n_expert);
                let base = il * n_expert;
                let max_c = counts[base..base + n_expert].iter().copied().max().unwrap_or(0).max(1) as f32;
                for s in 0..n_slots {
                    let eid = ranked[s];
                    slot_to_exp[s] = eid as u16;
                    exp_to_slot[eid] = s as i16;
                    let norm = (counts[base + eid] as f32) / max_c;
                    ema_score[eid] = 0.05 + 0.45 * norm;
                }
            } else {
                for s in 0..n_slots {
                    slot_to_exp[s] = s as u16;
                    exp_to_slot[s] = s as i16;
                    ema_score[s] = 0.05;
                }
            }
            resident_experts += n_slots;
            layers.push(LayerVcache {
                gate_off: 0,
                up_off,
                down_off,
                slot_stride,
                n_slots,
                slab,
                slot_to_exp,
                exp_to_slot,
                ema_score,
                promoting_slot: vec![false; n_slots],
                promoting_exp: vec![false; n_expert],
            });
        }

        let mut vprom_ring = Vec::with_capacity(VPROM_RING_LEN);
        for _ in 0..VPROM_RING_LEN {
            vprom_ring.push(VpromSlot {
                pin: ctx.alloc_pinned_bytes(max_slot_bytes)?,
                ev_evict_safe: ctx.new_event()?,
                ev_done: ctx.new_event()?,
                pending: None,
            });
        }

        let mut vcache = Self {
            layers,
            copy_stream,
            vprom_ring,
            vprom_cursor: 0,
            enabled: true,
            resident_experts,
            total_vram_bytes,
            hits: 0,
            accesses: 0,
            swaps: 0,
        };
        vcache.preload_all(ctx, moe, pool, max_slot_bytes)?;
        Ok(vcache)
    }

    fn preload_all(
        &mut self,
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        pool: &Dsv41CpuPool,
        max_slot_bytes: usize,
    ) -> Result<(), String> {
        let mut stages = [
            ctx.alloc_pinned_bytes(PRELOAD_BATCH * max_slot_bytes)?,
            ctx.alloc_pinned_bytes(PRELOAD_BATCH * max_slot_bytes)?,
        ];
        let evs = [ctx.new_event()?, ctx.new_event()?];
        let mut batch_idx = 0usize;

        for (il, lv) in self.layers.iter().enumerate() {
            let n_slots = lv.n_slots;
            let lr = &moe.layers[il];
            let mut s0 = 0usize;
            while s0 < n_slots {
                let count = (n_slots - s0).min(PRELOAD_BATCH);
                let bi = batch_idx & 1;
                if batch_idx >= 2 {
                    evs[bi].synchronize()?;
                }
                let stage_ptr = stages[bi].as_mut_ptr() as usize;

                struct CopyBatchCtx<'a> {
                    lr: &'a crate::moe::LayerMoERef,
                    slot_to_exp: &'a [u16],
                    gate_off: usize,
                    up_off: usize,
                    down_off: usize,
                    slot_stride: usize,
                    stage_ptr: usize,
                    s0: usize,
                }
                let cctx = CopyBatchCtx {
                    lr,
                    slot_to_exp: &lv.slot_to_exp,
                    gate_off: lv.gate_off,
                    up_off: lv.up_off,
                    down_off: lv.down_off,
                    slot_stride: lv.slot_stride,
                    stage_ptr,
                    s0,
                };
                pool.parallel_for(count * 3, &cctx, |c, item| unsafe {
                    let local = item / 3;
                    let part = item % 3;
                    let eid = c.slot_to_exp[c.s0 + local] as usize;
                    let dst_base = (c.stage_ptr as *mut u8).add(local * c.slot_stride);
                    let (src, dst, bytes) = match part {
                        0 => (
                            c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                            dst_base.add(c.gate_off),
                            c.lr.gate_mat_bytes,
                        ),
                        1 => (
                            c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                            dst_base.add(c.up_off),
                            c.lr.up_mat_bytes,
                        ),
                        _ => (
                            c.lr.down_ptr.add(eid * c.lr.down_mat_bytes),
                            dst_base.add(c.down_off),
                            c.lr.down_mat_bytes,
                        ),
                    };
                    core::ptr::copy_nonoverlapping(src, dst, bytes);
                });

                let total_bytes = count * lv.slot_stride;
                lv.slab.upload_at_async_raw(
                    s0 * lv.slot_stride,
                    stages[bi].as_ptr(),
                    total_bytes,
                    &self.copy_stream,
                )?;
                evs[bi].record(&self.copy_stream)?;

                unsafe {
                    for local in 0..count {
                        let eid = lv.slot_to_exp[s0 + local] as usize;
                        madvise_dontneed(lr.gate_ptr.add(eid * lr.gate_mat_bytes), lr.gate_mat_bytes);
                        madvise_dontneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                        madvise_dontneed(lr.down_ptr.add(eid * lr.down_mat_bytes), lr.down_mat_bytes);
                    }
                }

                s0 += count;
                batch_idx += 1;
            }
        }
        self.copy_stream.synchronize()?;
        Ok(())
    }

    pub fn poll_completions(&mut self, _moe: &CpuMoeExperts) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        for slot in &mut self.vprom_ring {
            if slot.pending.is_some() && slot.ev_done.query()? {
                let cmd = slot.pending.take().unwrap();
                let lv = &mut self.layers[cmd.il];
                lv.exp_to_slot[cmd.new_eid] = cmd.slot as i16;
                lv.slot_to_exp[cmd.slot] = cmd.new_eid as u16;
                lv.promoting_slot[cmd.slot] = false;
                lv.promoting_exp[cmd.new_eid] = false;
            }
        }
        Ok(())
    }

    /// Return up to `k` currently resident expert IDs in layer `il` (for profiling/diagnostics).
    pub fn first_resident_eids(&self, il: usize, k: usize) -> Vec<usize> {
        if !self.enabled || il >= self.layers.len() {
            return Vec::new();
        }
        self.layers[il]
            .slot_to_exp
            .iter()
            .take(k)
            .map(|&e| e as usize)
            .collect()
    }

    #[inline]
    pub fn lookup(&self, il: usize, eid: usize, moe: &CpuMoeExperts) -> Option<VramExpertLoc> {
        if !self.enabled || il >= self.layers.len() {
            return None;
        }
        let lv = &self.layers[il];
        let slot = lv.exp_to_slot[eid];
        if slot < 0 {
            return None;
        }
        let slot_base = lv.slab.as_device_ptr() + ((slot as usize) * lv.slot_stride) as u64;
        let lr = &moe.layers[il];
        Some(VramExpertLoc {
            gate_ptr: slot_base + lv.gate_off as u64,
            up_ptr: slot_base + lv.up_off as u64,
            down_ptr: slot_base + lv.down_off as u64,
            gate_ty: lr.gate_ty,
            up_ty: lr.up_ty,
            down_ty: lr.down_ty,
        })
    }

    /// Record layer expert accesses, track hit rate, and asynchronously enqueue at most 1 hot miss
    /// on the non-blocking 8-slot promotion ring when `allow_promote == true`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_and_maybe_promote(
        &mut self,
        il: usize,
        eids: &[usize],
        moe: &CpuMoeExperts,
        compute_stream: &CudaStream,
        pool: &Dsv41CpuPool,
        allow_promote: bool,
        decay: f32,
        hysteresis: f32,
    ) -> Result<(), String> {
        if !self.enabled || il >= self.layers.len() || eids.is_empty() {
            return Ok(());
        }
        self.poll_completions(moe)?;

        let lv = &mut self.layers[il];
        if !allow_promote {
            for &eid in eids {
                self.accesses += 1;
                if lv.exp_to_slot[eid] >= 0 {
                    self.hits += 1;
                }
            }
            return Ok(());
        }
        for sc in &mut lv.ema_score {
            *sc *= decay;
        }
        let mut active_mask = [0u64; 8];
        let mut best_miss: Option<(usize, f32)> = None;
        for &eid in eids {
            self.accesses += 1;
            lv.ema_score[eid] += 1.0;
            if eid < 512 {
                active_mask[eid >> 6] |= 1u64 << (eid & 63);
            }
            if lv.exp_to_slot[eid] >= 0 {
                self.hits += 1;
            } else if !lv.promoting_exp[eid] {
                let s = lv.ema_score[eid];
                if best_miss.map_or(true, |(_, bs)| s > bs) {
                    best_miss = Some((eid, s));
                }
            }
        }

        if let Some((miss_e, miss_score)) = best_miss {
            let mut free_idx = None;
            let n_ring = self.vprom_ring.len();
            for step in 0..n_ring {
                let r = (self.vprom_cursor + step) % n_ring;
                if self.vprom_ring[r].pending.is_none() {
                    free_idx = Some(r);
                    self.vprom_cursor = (r + 1) % n_ring;
                    break;
                }
            }
            let Some(ridx) = free_idx else {
                return Ok(());
            };

            let mut best_victim: Option<(usize, f32)> = None;
            for (s, &e_res) in lv.slot_to_exp.iter().enumerate() {
                if lv.promoting_slot[s] {
                    continue;
                }
                let eu = e_res as usize;
                if eu < 512 && ((active_mask[eu >> 6] >> (eu & 63)) & 1) != 0 {
                    continue;
                }
                let sc = lv.ema_score[eu];
                if best_victim.map_or(true, |(_, min_sc)| sc < min_sc) {
                    best_victim = Some((s, sc));
                }
            }

            if let Some((min_slot, min_score)) = best_victim {
                if miss_score > min_score * hysteresis && lv.n_slots > 0 {
                    let old_e = lv.slot_to_exp[min_slot] as usize;
                    lv.exp_to_slot[old_e] = -1;
                    lv.promoting_slot[min_slot] = true;
                    lv.promoting_exp[miss_e] = true;

                    let lr = &moe.layers[il];
                    let vprom = &mut self.vprom_ring[ridx];
                    vprom.ev_evict_safe.record(compute_stream)?;
                    self.copy_stream.wait_event(&vprom.ev_evict_safe)?;

                    struct PromCopyCtx {
                        gate_src: usize,
                        up_src: usize,
                        down_src: usize,
                        gate_len: usize,
                        up_len: usize,
                        down_len: usize,
                        dst_base: usize,
                        up_off: usize,
                        down_off: usize,
                    }
                    let pctx = PromCopyCtx {
                        gate_src: unsafe { lr.gate_ptr.add(miss_e * lr.gate_mat_bytes) as usize },
                        up_src: unsafe { lr.up_ptr.add(miss_e * lr.up_mat_bytes) as usize },
                        down_src: unsafe { lr.down_ptr.add(miss_e * lr.down_mat_bytes) as usize },
                        gate_len: lr.gate_mat_bytes,
                        up_len: lr.up_mat_bytes,
                        down_len: lr.down_mat_bytes,
                        dst_base: vprom.pin.as_mut_ptr() as usize,
                        up_off: lv.up_off,
                        down_off: lv.down_off,
                    };
                    pool.parallel_for(12, &pctx, |c, tid| unsafe {
                        for (src_b, dst_off, len) in [
                            (c.gate_src, 0usize, c.gate_len),
                            (c.up_src, c.up_off, c.up_len),
                            (c.down_src, c.down_off, c.down_len),
                        ] {
                            let s = tid * len / 12;
                            let e = (tid + 1) * len / 12;
                            if e > s {
                                core::ptr::copy_nonoverlapping(
                                    (src_b as *const u8).add(s),
                                    (c.dst_base as *mut u8).add(dst_off + s),
                                    e - s,
                                );
                            }
                        }
                    });
                    lv.slab.upload_at_async_raw(
                        min_slot * lv.slot_stride,
                        vprom.pin.as_ptr(),
                        lv.slot_stride,
                        &self.copy_stream,
                    )?;
                    vprom.ev_done.record(&self.copy_stream)?;
                    vprom.pending = Some(PromoteCmd {
                        il,
                        slot: min_slot,
                        new_eid: miss_e,
                    });
                    self.swaps += 1;
                }
            }
        }
        Ok(())
    }

    pub fn sync_copy_stream(&self) -> Result<(), String> {
        if self.enabled {
            self.copy_stream.synchronize()
        } else {
            Ok(())
        }
    }

    pub fn hit_rate_pct(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            100.0 * (self.hits as f64) / (self.accesses as f64)
        }
    }
}

impl Drop for Dsv41Vcache {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
    }
}
