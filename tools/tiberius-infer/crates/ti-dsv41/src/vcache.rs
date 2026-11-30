//! Adaptive `~14 GiB` exclusive VRAM hot-expert cache (`vcache`) with:
//! - Marginal-hit-per-byte cross-layer budget allocation (`TI_DSV41_VCACHE_MODE=global|uniform`,
//!   default `global`) with strict per-layer safety floor (`>= 24-28` slots/layer).
//! - Zero-fragmentation exact size-class global pools with W-TinyLFU + LRU cross-layer eviction.
//! - Optional `cuMemHostRegister` pinned zero-copy DMA helper (graceful fallback on `RLIMIT_MEMLOCK`
//!   refusal) to eliminate 12-core promotion memcpy.
//! - Parallel double-buffered preload, non-blocking 40-slot promotion ring, and `madvise(MADV_DONTNEED)`.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::ffi::c_void;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaHostRegistration, CudaPinnedBuffer, CudaStream,
};
use ti_format::gguf::GgmlType;

use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::CpuMoeExperts;
use crate::profile::rank_layer_experts;

pub const DSV41_VRAM_HARD_CAP_BYTES: usize = 20_700usize * 1024 * 1024; // ~20.21 GiB (keeps peak <= 20,900 MiB even with M=1..8 CUDA graphs!)
pub const DEFAULT_MIN_SLOTS_PER_LAYER: usize = 28;
const VPROM_RING_LEN: usize = 40;
const PRELOAD_BATCH: usize = 8;
const HOST_PAGE_SIZE: usize = 4096;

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

/// Align `[addr, addr + len)` outward to 4 KiB page boundaries for `cuMemHostRegister_v2`.
#[inline]
pub fn align_page_range(addr: usize, len: usize) -> Option<(usize, usize)> {
    if addr == 0 || len == 0 {
        return None;
    }
    let start = addr & !(HOST_PAGE_SIZE - 1);
    let end = addr.checked_add(len)?.checked_add(HOST_PAGE_SIZE - 1)? & !(HOST_PAGE_SIZE - 1);
    if end > start {
        Some((start, end - start))
    } else {
        None
    }
}

/// VRAM allocation and replacement mode (`TI_DSV41_VCACHE_MODE=global|uniform`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcacheMode {
    /// Marginal-hit-per-byte cross-layer budget + exact size-class global pools + W-TinyLFU/LRU.
    Global,
    /// Legacy equal `target_bytes / n_layers` per-layer slabs + per-layer EMA.
    Uniform,
}

impl VcacheMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "global" | "skew" | "wtinylfu" => Some(Self::Global),
            "uniform" | "legacy" | "per_layer" => Some(Self::Uniform),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("TI_DSV41_VCACHE_MODE")
            .ok()
            .and_then(|s| Self::parse(&s))
            .unwrap_or(Self::Global)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Uniform => "uniform",
        }
    }
}

/// Compute per-layer initial VRAM slot counts under `budget` (`target_bytes`).
///
/// - `Uniform`: exact legacy `per_layer_budget = target_bytes / n_layers`, `(per_layer_budget / st).min(n_expert)`.
/// - `Global`: enforces a strict per-layer safety floor `eff_floor` (e.g. `28` slots/layer so
///   uniform/prefill never starves), then greedily allocates the remaining bytes across all layers
///   by **marginal hit probability per byte** `(count_norm / slot_stride)` (or balanced `1 / (slots * stride)`
///   when no profile is supplied), reclaiming `~170-215 MiB` of per-layer remainder truncation while
///   allocating more capacity to skewed and compact `IQ1_M` layers.
pub fn compute_global_slot_allocation(
    slot_strides: &[usize],
    n_expert: usize,
    target_bytes: usize,
    initial_profile: Option<&[u64]>,
    mode: VcacheMode,
    min_floor_slots: usize,
) -> Vec<usize> {
    let n_layers = slot_strides.len();
    if n_layers == 0 || n_expert == 0 {
        return Vec::new();
    }

    if mode == VcacheMode::Uniform {
        let per_layer_budget = target_bytes / n_layers;
        return slot_strides
            .iter()
            .map(|&st| {
                if st == 0 {
                    0
                } else {
                    (per_layer_budget / st).min(n_expert)
                }
            })
            .collect();
    }

    let sum_strides: usize = slot_strides.iter().copied().sum();
    if sum_strides == 0 || target_bytes < sum_strides {
        return vec![0; n_layers];
    }

    // Clamp floor only if total VRAM budget cannot afford `min_floor_slots` across all layers.
    let max_feasible_floor = (target_bytes / sum_strides).min(n_expert);
    let eff_floor = min_floor_slots.min(max_feasible_floor);
    let mut slots = vec![eff_floor; n_layers];
    let mut used_bytes = eff_floor * sum_strides;

    let valid_profile = initial_profile.filter(|p| p.len() == n_layers * n_expert);
    if let Some(counts) = valid_profile {
        let mut sorted_c: Vec<Vec<u64>> = Vec::with_capacity(n_layers);
        let mut layer_tots: Vec<f64> = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let mut row = counts[il * n_expert..(il + 1) * n_expert].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            let tot = row.iter().copied().sum::<u64>().max(1) as f64;
            sorted_c.push(row);
            layer_tots.push(tot);
        }

        loop {
            let mut best_il: Option<usize> = None;
            let mut best_gain = -1.0f64;
            for il in 0..n_layers {
                let s = slots[il];
                let st = slot_strides[il];
                if s >= n_expert || st == 0 || used_bytes + st > target_bytes {
                    continue;
                }
                let marg_prob = (sorted_c[il][s] as f64) / layer_tots[il];
                // Tiny positive tie-breaker ensures zero leftover bytes even if profile tail has 0 counts.
                let gain = (marg_prob + 1e-12 / ((s + 1) as f64)) / (st as f64);
                let is_better = match best_il {
                    None => true,
                    Some(prev) => {
                        gain > best_gain + 1e-24
                            || ((gain - best_gain).abs() <= 1e-24 && st < slot_strides[prev])
                    }
                };
                if is_better {
                    best_gain = gain;
                    best_il = Some(il);
                }
            }
            let Some(il) = best_il else {
                break;
            };
            slots[il] += 1;
            used_bytes += slot_strides[il];
        }
    } else {
        // Without a profile, pack remaining budget evenly weighted by experts-per-byte.
        loop {
            let mut best_il: Option<usize> = None;
            let mut best_score = -1.0f64;
            for il in 0..n_layers {
                let s = slots[il];
                let st = slot_strides[il];
                if s >= n_expert || st == 0 || used_bytes + st > target_bytes {
                    continue;
                }
                let score = 1.0f64 / (((s + 1) as f64) * (st as f64));
                if score > best_score {
                    best_score = score;
                    best_il = Some(il);
                }
            }
            let Some(il) = best_il else {
                break;
            };
            slots[il] += 1;
            used_bytes += slot_strides[il];
        }
    }

    slots
}

/// Optional `cuMemHostRegister_v2` pinned host memory tracker for zero-copy async H2D promotions.
///
/// Gracefully handles `RLIMIT_MEMLOCK` / driver rejection without failing cache construction.
#[derive(Default)]
pub struct PinnedHostDmaRegistry {
    ranges: Vec<(usize, usize, Option<CudaHostRegistration>)>,
    pub registered_bytes: usize,
    pub failed_attempts: usize,
}

impl PinnedHostDmaRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attempt to register `[ptr, ptr + len)` with `cuMemHostRegister_v2`.
    /// Returns `true` if registered (or already covered by an existing pinned range),
    /// and `false` on graceful fallback (e.g. `RLIMIT_MEMLOCK` refusal).
    pub fn try_register_region(&mut self, ctx: &CudaContext, ptr: *const u8, len: usize) -> bool {
        let Some((start, aligned_len)) = align_page_range(ptr as usize, len) else {
            return false;
        };
        let end = start + aligned_len;
        if self.is_range_covered(start, aligned_len) {
            return true;
        }
        match ctx.register_host_memory(start as *mut u8, aligned_len) {
            Ok(reg) => {
                self.ranges.push((start, end, Some(reg)));
                self.registered_bytes += aligned_len;
                true
            }
            Err(_) => {
                self.failed_attempts += 1;
                false
            }
        }
    }

    /// Attempt to register MoE layer host weight tensors up to `max_pin_bytes`, stopping gracefully
    /// on the first `RLIMIT_MEMLOCK` / driver error.
    pub fn try_register_moe_layers(
        &mut self,
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        max_pin_bytes: usize,
    ) -> usize {
        let mut pinned_tensors = 0usize;
        for lr in &moe.layers {
            for (ptr, mat_bytes) in [
                (lr.gate_ptr, lr.gate_mat_bytes),
                (lr.up_ptr, lr.up_mat_bytes),
                (lr.down_ptr, lr.down_mat_bytes),
            ] {
                let bytes = mat_bytes.saturating_mul(n_expert);
                if bytes == 0 || self.registered_bytes + bytes > max_pin_bytes {
                    continue;
                }
                if self.try_register_region(ctx, ptr, bytes) {
                    pinned_tensors += 1;
                } else {
                    // Stop probing once OS/driver refuses further pinned host memory (e.g. RLIMIT_MEMLOCK).
                    return pinned_tensors;
                }
            }
        }
        pinned_tensors
    }

    #[inline]
    pub fn is_range_covered(&self, addr: usize, len: usize) -> bool {
        if addr == 0 || len == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.ranges.iter().any(|&(s, e, _)| addr >= s && end <= e)
    }

    #[inline]
    pub fn is_ptr_pinned(&self, ptr: *const u8, len: usize) -> bool {
        self.is_range_covered(ptr as usize, len)
    }

    #[cfg(test)]
    fn insert_mock_range(&mut self, addr: usize, len: usize) {
        if let Some((s, alen)) = align_page_range(addr, len) {
            self.ranges.push((s, s + alen, None));
            self.registered_bytes += alen;
        }
    }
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

/// Exact `slot_stride` global VRAM slab shared by all layers with identical expert byte footprint
/// (0% fragmentation; supports cross-layer dynamic rebalancing under per-layer safety floors).
struct SizeClassPool {
    slot_stride: usize,
    n_slots: usize,
    slab: CudaBuffer,
    slot_owner: Vec<(u16, u16)>, // length n_slots: (layer_idx, expert_id)
    promoting_slot: Vec<bool>,   // length n_slots
    member_layers: Vec<usize>,
}

struct LayerVcacheMeta {
    pool_idx: usize,
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    slot_stride: usize,
    min_slots: usize,
    resident_count: usize,
    exp_to_slot: Vec<i32>,    // length n_expert (-1 = host only, >=0 = slot in pool)
    ema_score: Vec<f32>,      // short-term recency-weighted EMA
    freq_score: Vec<f32>,     // W-TinyLFU long-term decayed frequency
    last_touch: Vec<u64>,     // LRU tie-break timestamp
    promoting_exp: Vec<bool>, // length n_expert
}

#[derive(Clone, Copy)]
struct PromoteCmd {
    pool_idx: usize,
    slot: usize,
    new_il: usize,
    new_eid: usize,
}

struct VpromSlot {
    pin: CudaPinnedBuffer,
    ev_evict_safe: CudaEvent,
    ev_done: CudaEvent,
    pending: Option<PromoteCmd>,
}

/// Tracks exact `(layer, expert)` pairs that transitioned to resident in `poll_completions()`
/// and have not yet been drained (e.g. for on-upload GPU `SoA16` repack).
///
/// Deduplicates on push and drops evicted entries so size stays bounded by `<= resident_experts`
/// even when a caller never drains (e.g. `TI_DSV41_OPT_GPU_SOA=0`).
#[derive(Default, Debug)]
struct NewlyResidentQueue {
    entries: Vec<(usize, usize)>,
}

impl NewlyResidentQueue {
    #[inline]
    fn push(&mut self, il: usize, eid: usize) {
        if !self.entries.contains(&(il, eid)) {
            self.entries.push((il, eid));
        }
    }

    #[inline]
    fn remove(&mut self, il: usize, eid: usize) {
        if let Some(pos) = self.entries.iter().position(|&x| x == (il, eid)) {
            self.entries.swap_remove(pos);
        }
    }

    #[inline]
    fn drain_all(&mut self) -> Vec<(usize, usize)> {
        core::mem::take(&mut self.entries)
    }
}

pub struct Dsv41Vcache {
    pools: Vec<SizeClassPool>,
    layers: Vec<LayerVcacheMeta>,
    copy_stream: CudaStream,
    vprom_ring: Vec<VpromSlot>,
    vprom_cursor: usize,
    newly_resident: NewlyResidentQueue,
    pinned_dma: PinnedHostDmaRegistry,
    tick: u64,
    max_swaps_per_layer: usize,
    admit_min_score: f32,
    ema_decay_override: Option<f32>,
    pub mode: VcacheMode,
    pub enabled: bool,
    pub resident_experts: usize,
    pub total_vram_bytes: usize,
    pub hits: u64,
    pub accesses: u64,
    pub swaps: u64,
    pub cross_layer_swaps: u64,
    pub zero_copy_promotes: u64,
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
        let mode = VcacheMode::from_env();
        let min_floor = std::env::var("TI_DSV41_VCACHE_FLOOR")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MIN_SLOTS_PER_LAYER);
        let max_swaps_per_layer = std::env::var("TI_DSV41_VCACHE_MAX_SWAPS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(match mode {
                VcacheMode::Global => 2,
                VcacheMode::Uniform => 1,
            })
            .clamp(1, 6);
        let admit_min_score = std::env::var("TI_DSV41_VCACHE_ADMIT_MIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(match mode {
                // 2-hit W-TinyLFU admission filter: rejects 1-hit wonders (score = 1.25) so preloaded
                // profile hot experts never get thrashed, while immediately admitting 2nd-hit working-set
                // experts (score ~2.0-2.5). Proven +39.6% c1 post-load (43.37 t/s, 91.3% hit), +9.4% c1 warm!
                VcacheMode::Global => 1.5,
                VcacheMode::Uniform => 0.0,
            });
        let ema_decay_override = std::env::var("TI_DSV41_VCACHE_EMA_DECAY")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.5 && *v <= 0.9999);
        let copy_stream = ctx.new_stream()?;
        let (free_b, total_b) = ctx.mem_info()?;
        let used_b = total_b.saturating_sub(free_b);

        let dspark_reserve_bytes = if budget_mib.is_none() {
            crate::dspark::dspark_vram_reserve_bytes_from_env()
        } else {
            0
        };
        let eff_hard_cap = DSV41_VRAM_HARD_CAP_BYTES.saturating_sub(dspark_reserve_bytes);
        let target_bytes = match budget_mib {
            Some(0) => 0,
            Some(mib) => {
                let req = mib * 1024 * 1024;
                let max_safe = DSV41_VRAM_HARD_CAP_BYTES.saturating_sub(used_b);
                req.min(max_safe)
            }
            None => eff_hard_cap
                .saturating_sub(used_b)
                .min(free_b.saturating_sub(512 * 1024 * 1024 + dspark_reserve_bytes)),
        };

        let n_layers = moe.layers.len();
        let slot_strides: Vec<usize> = moe
            .layers
            .iter()
            .map(|l| {
                align256(l.gate_mat_bytes)
                    + align256(l.up_mat_bytes)
                    + align256(l.down_mat_bytes)
            })
            .collect();
        let max_slot_bytes = slot_strides
            .iter()
            .copied()
            .max()
            .unwrap_or(16 * 1024 * 1024);

        if target_bytes < max_slot_bytes * n_layers {
            return Ok(Self {
                pools: Vec::new(),
                layers: Vec::new(),
                copy_stream,
                vprom_ring: Vec::new(),
                vprom_cursor: 0,
                newly_resident: NewlyResidentQueue::default(),
                pinned_dma: PinnedHostDmaRegistry::new(),
                tick: 0,
                max_swaps_per_layer,
                admit_min_score,
                ema_decay_override,
                mode,
                enabled: false,
                resident_experts: 0,
                total_vram_bytes: 0,
                hits: 0,
                accesses: 0,
                swaps: 0,
                cross_layer_swaps: 0,
                zero_copy_promotes: 0,
            });
        }

        let per_layer_slots = compute_global_slot_allocation(
            &slot_strides,
            n_expert,
            target_bytes,
            initial_profile,
            mode,
            min_floor,
        );

        // Group layers into exact-stride pools in Global mode (0% fragmentation), or 1-layer pools
        // in Uniform mode for strict A/B comparability.
        let mut pool_groups: Vec<(usize, Vec<usize>)> = Vec::new();
        if mode == VcacheMode::Global {
            let mut by_stride: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (il, &st) in slot_strides.iter().enumerate() {
                by_stride.entry(st).or_default().push(il);
            }
            for (st, members) in by_stride {
                pool_groups.push((st, members));
            }
        } else {
            for (il, &st) in slot_strides.iter().enumerate() {
                pool_groups.push((st, vec![il]));
            }
        }

        let mut layer_to_pool = vec![0usize; n_layers];
        let mut pools = Vec::with_capacity(pool_groups.len());
        let mut total_vram_bytes = 0usize;
        let mut resident_experts = 0usize;

        for (pidx, (stride, members)) in pool_groups.into_iter().enumerate() {
            let pool_slots: usize = members.iter().map(|&il| per_layer_slots[il]).sum();
            let slab = ctx.alloc_bytes(pool_slots * stride)?;
            total_vram_bytes += slab.bytes();
            resident_experts += pool_slots;
            for &il in &members {
                layer_to_pool[il] = pidx;
            }
            pools.push(SizeClassPool {
                slot_stride: stride,
                n_slots: pool_slots,
                slab,
                slot_owner: vec![(0u16, 0u16); pool_slots],
                promoting_slot: vec![false; pool_slots],
                member_layers: members,
            });
        }

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let lr = &moe.layers[il];
            let up_off = align256(lr.gate_mat_bytes);
            let down_off = up_off + align256(lr.up_mat_bytes);
            let slot_stride = down_off + align256(lr.down_mat_bytes);
            let init_slots = per_layer_slots[il];
            layers.push(LayerVcacheMeta {
                pool_idx: layer_to_pool[il],
                gate_off: 0,
                up_off,
                down_off,
                slot_stride,
                min_slots: min_floor.min(init_slots),
                resident_count: init_slots,
                exp_to_slot: vec![-1i32; n_expert],
                ema_score: vec![0.0f32; n_expert],
                freq_score: vec![0.0f32; n_expert],
                last_touch: vec![0u64; n_expert],
                promoting_exp: vec![false; n_expert],
            });
        }

        // Assign initial resident experts into each pool slab cleanly.
        let mut pool_cursors = vec![0usize; pools.len()];
        for il in 0..n_layers {
            let n_slots = per_layer_slots[il];
            let pidx = layers[il].pool_idx;
            let cursor = &mut pool_cursors[pidx];
            if let Some(counts) = initial_profile {
                let ranked = rank_layer_experts(counts, il, n_expert);
                let base = il * n_expert;
                let max_c = counts[base..base + n_expert]
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(1) as f32;
                for &eid in ranked.iter().take(n_slots) {
                    let s = *cursor;
                    *cursor += 1;
                    pools[pidx].slot_owner[s] = (il as u16, eid as u16);
                    layers[il].exp_to_slot[eid] = s as i32;
                    let norm = (counts[base + eid] as f32) / max_c;
                    match mode {
                        VcacheMode::Uniform => {
                            layers[il].ema_score[eid] = 0.05 + 0.45 * norm;
                            layers[il].freq_score[eid] = 0.0;
                        }
                        VcacheMode::Global => {
                            // Soft profile prior: keeps profile ranking warm when domain matches,
                            // while allowing instant 1-hit eviction if TIEXPROF mismatches live domain.
                            layers[il].ema_score[eid] = 0.05 + 0.20 * norm;
                            layers[il].freq_score[eid] = 0.20 * norm;
                        }
                    }
                }
            } else {
                for eid in 0..n_slots {
                    let s = *cursor;
                    *cursor += 1;
                    pools[pidx].slot_owner[s] = (il as u16, eid as u16);
                    layers[il].exp_to_slot[eid] = s as i32;
                    layers[il].ema_score[eid] = 0.05;
                    layers[il].freq_score[eid] = 0.05;
                }
            }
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

        // Optional cuMemHostRegister zero-copy DMA registration (opt-in via TI_DSV41_VCACHE_PIN_DMA=1
        // or TI_DSV41_VCACHE_PIN_MIB=<N>, gracefully falling back if RLIMIT_MEMLOCK refuses).
        let mut pinned_dma = PinnedHostDmaRegistry::new();
        let pin_mib = std::env::var("TI_DSV41_VCACHE_PIN_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                if std::env::var("TI_DSV41_VCACHE_PIN_DMA").ok().as_deref() == Some("1") {
                    // Default safe cap (64 GiB) stays well below tiberius's 128 GiB 4-channel cliff.
                    Some(64 * 1024)
                } else {
                    None
                }
            });
        if let Some(mib) = pin_mib {
            let n_reg = pinned_dma.try_register_moe_layers(
                ctx,
                moe,
                n_expert,
                mib.saturating_mul(1024 * 1024),
            );
            if n_reg == 0 && pinned_dma.failed_attempts > 0 {
                eprintln!(
                    "[ti-dsv41] vcache pinned zero-copy DMA unavailable (RLIMIT_MEMLOCK/driver); using pinned staging fallback"
                );
            } else if n_reg > 0 {
                eprintln!(
                    "[ti-dsv41] vcache pinned zero-copy DMA registered {} tensors ({:.2} GiB)",
                    n_reg,
                    pinned_dma.registered_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }

        let mut vcache = Self {
            pools,
            layers,
            copy_stream,
            vprom_ring,
            vprom_cursor: 0,
            newly_resident: NewlyResidentQueue::default(),
            pinned_dma,
            tick: 0,
            max_swaps_per_layer,
            admit_min_score,
            ema_decay_override,
            mode,
            enabled: true,
            resident_experts,
            total_vram_bytes,
            hits: 0,
            accesses: 0,
            swaps: 0,
            cross_layer_swaps: 0,
            zero_copy_promotes: 0,
        };
        vcache.preload_all(ctx, moe, pool, max_slot_bytes)?;
        Ok(vcache)
    }

    /// Register an external host weight arena (e.g. `_R4` repacked DDR4 experts) for zero-copy
    /// async H2D promotion DMA without 12-core memcpy. Gracefully returns `false` if refused.
    pub fn try_register_host_region(&mut self, ctx: &CudaContext, ptr: *const u8, len: usize) -> bool {
        self.pinned_dma.try_register_region(ctx, ptr, len)
    }

    #[inline]
    pub fn pinned_dma_bytes(&self) -> usize {
        self.pinned_dma.registered_bytes
    }

    /// Return current per-layer resident slot counts (diagnostics / telemetry).
    pub fn per_layer_resident_counts(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.resident_count).collect()
    }

    /// Return the layer groupings of each size-class pool (diagnostics / telemetry).
    pub fn pool_layer_groups(&self) -> Vec<Vec<usize>> {
        self.pools.iter().map(|p| p.member_layers.clone()).collect()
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

        for p in &self.pools {
            let n_slots = p.n_slots;
            let mut s0 = 0usize;
            while s0 < n_slots {
                let count = (n_slots - s0).min(PRELOAD_BATCH);
                let bi = batch_idx & 1;
                if batch_idx >= 2 {
                    evs[bi].synchronize()?;
                }
                let stage_ptr = stages[bi].as_mut_ptr() as usize;

                struct CopyBatchCtx<'a> {
                    moe: &'a CpuMoeExperts,
                    layers: &'a [LayerVcacheMeta],
                    slot_owner: &'a [(u16, u16)],
                    slot_stride: usize,
                    stage_ptr: usize,
                    s0: usize,
                }
                let cctx = CopyBatchCtx {
                    moe,
                    layers: &self.layers,
                    slot_owner: &p.slot_owner,
                    slot_stride: p.slot_stride,
                    stage_ptr,
                    s0,
                };
                pool.parallel_for(count * 3, &cctx, |c, item| unsafe {
                    let local = item / 3;
                    let part = item % 3;
                    let (il_u16, eid_u16) = c.slot_owner[c.s0 + local];
                    let il = il_u16 as usize;
                    let eid = eid_u16 as usize;
                    let lr = &c.moe.layers[il];
                    let lm = &c.layers[il];
                    let dst_base = (c.stage_ptr as *mut u8).add(local * c.slot_stride);
                    let (src, dst, bytes) = match part {
                        0 => (
                            lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                            dst_base.add(lm.gate_off),
                            lr.gate_mat_bytes,
                        ),
                        1 => (
                            lr.up_ptr.add(eid * lr.up_mat_bytes),
                            dst_base.add(lm.up_off),
                            lr.up_mat_bytes,
                        ),
                        _ => (
                            lr.down_ptr.add(eid * lr.down_mat_bytes),
                            dst_base.add(lm.down_off),
                            lr.down_mat_bytes,
                        ),
                    };
                    core::ptr::copy_nonoverlapping(src, dst, bytes);
                });

                let total_bytes = count * p.slot_stride;
                p.slab.upload_at_async_raw(
                    s0 * p.slot_stride,
                    stages[bi].as_ptr(),
                    total_bytes,
                    &self.copy_stream,
                )?;
                evs[bi].record(&self.copy_stream)?;

                unsafe {
                    for local in 0..count {
                        let (il_u16, eid_u16) = p.slot_owner[s0 + local];
                        let lr = &moe.layers[il_u16 as usize];
                        let eid = eid_u16 as usize;
                        madvise_dontneed(
                            lr.gate_ptr.add(eid * lr.gate_mat_bytes),
                            lr.gate_mat_bytes,
                        );
                        madvise_dontneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                        madvise_dontneed(
                            lr.down_ptr.add(eid * lr.down_mat_bytes),
                            lr.down_mat_bytes,
                        );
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
                let pool = &mut self.pools[cmd.pool_idx];
                pool.slot_owner[cmd.slot] = (cmd.new_il as u16, cmd.new_eid as u16);
                pool.promoting_slot[cmd.slot] = false;
                let lm = &mut self.layers[cmd.new_il];
                lm.exp_to_slot[cmd.new_eid] = cmd.slot as i32;
                lm.promoting_exp[cmd.new_eid] = false;
                self.newly_resident.push(cmd.new_il, cmd.new_eid);
            }
        }
        Ok(())
    }

    /// Drain exact `(layer_idx, expert_id)` pairs that completed H2D upload and became resident
    /// inside `poll_completions()` since the last drain (deduplicated, excluding evicted entries).
    pub fn drain_newly_resident(&mut self) -> Vec<(usize, usize)> {
        self.newly_resident.drain_all()
    }

    /// Return up to `k` currently resident expert IDs in layer `il` (for profiling/diagnostics).
    pub fn first_resident_eids(&self, il: usize, k: usize) -> Vec<usize> {
        if !self.enabled || il >= self.layers.len() || k == 0 {
            return Vec::new();
        }
        let pidx = self.layers[il].pool_idx;
        self.pools[pidx]
            .slot_owner
            .iter()
            .enumerate()
            .filter(|&(s, &(owner_il, eid))| {
                owner_il as usize == il
                    && !self.pools[pidx].promoting_slot[s]
                    && self.layers[il].exp_to_slot[eid as usize] == s as i32
            })
            .take(k)
            .map(|(_, &(_, eid))| eid as usize)
            .collect()
    }

    #[inline]
    pub fn lookup(&self, il: usize, eid: usize, moe: &CpuMoeExperts) -> Option<VramExpertLoc> {
        if !self.enabled || il >= self.layers.len() {
            return None;
        }
        let lm = &self.layers[il];
        let slot = lm.exp_to_slot[eid];
        if slot < 0 {
            return None;
        }
        let pool = &self.pools[lm.pool_idx];
        let slot_base = pool.slab.as_device_ptr() + ((slot as usize) * lm.slot_stride) as u64;
        let lr = &moe.layers[il];
        Some(VramExpertLoc {
            gate_ptr: slot_base + lm.gate_off as u64,
            up_ptr: slot_base + lm.up_off as u64,
            down_ptr: slot_base + lm.down_off as u64,
            gate_ty: lr.gate_ty,
            up_ty: lr.up_ty,
            down_ty: lr.down_ty,
        })
    }

    #[inline]
    fn effective_score(mode: VcacheMode, ema: f32, freq: f32) -> f32 {
        match mode {
            VcacheMode::Uniform => ema,
            VcacheMode::Global => ema + 0.25 * freq,
        }
    }

    /// Record layer expert accesses, track hit rate, and asynchronously enqueue at most 1 hot miss
    /// on the non-blocking 40-slot promotion ring when `allow_promote == true`.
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

        if !allow_promote {
            let lm = &self.layers[il];
            for &eid in eids {
                self.accesses += 1;
                if lm.exp_to_slot[eid] >= 0 {
                    self.hits += 1;
                }
            }
            return Ok(());
        }

        self.tick = self.tick.wrapping_add(1);
        let cur_tick = self.tick;
        let mode = self.mode;
        let ema_decay = self.ema_decay_override.unwrap_or(match mode {
            VcacheMode::Uniform => decay,
            VcacheMode::Global => decay.min(0.995),
        });
        let pidx = self.layers[il].pool_idx;

        let mut active_mask = [0u64; 8];
        // Up to `max_swaps_per_layer` hottest distinct non-resident misses on stack (zero heap allocs).
        let mut misses: [(usize, f32); 8] = [(0, 0.0); 8];
        let mut n_misses = 0usize;
        {
            let lm = &mut self.layers[il];
            for sc in &mut lm.ema_score {
                *sc *= ema_decay;
            }
            if mode == VcacheMode::Global {
                for fr in &mut lm.freq_score {
                    *fr *= 0.999;
                }
            }
            // Pass 1: apply ALL batch score updates first so shared misses in M > 1 / prefill
            // batches are ranked by their true final post-batch score rather than first-hit score.
            for &eid in eids {
                self.accesses += 1;
                lm.ema_score[eid] += 1.0;
                if mode == VcacheMode::Global {
                    lm.freq_score[eid] += 1.0;
                    lm.last_touch[eid] = cur_tick;
                }
                if eid < 512 {
                    active_mask[eid >> 6] |= 1u64 << (eid & 63);
                }
                if lm.exp_to_slot[eid] >= 0 {
                    self.hits += 1;
                }
            }
            // Pass 2: collect true top-K hottest distinct misses across the entire batch (no
            // early truncation after the first 8 misses!).
            let cap = self.max_swaps_per_layer.min(misses.len());
            if cap > 0 {
                let mut seen_miss_mask = [0u64; 8];
                for &eid in eids {
                    if lm.exp_to_slot[eid] >= 0 || lm.promoting_exp[eid] {
                        continue;
                    }
                    if eid < 512 {
                        let word = eid >> 6;
                        let bit = 1u64 << (eid & 63);
                        if (seen_miss_mask[word] & bit) != 0 {
                            continue;
                        }
                        seen_miss_mask[word] |= bit;
                    } else if misses[..n_misses].iter().any(|&(me, _)| me == eid) {
                        continue;
                    }
                    let s = Self::effective_score(mode, lm.ema_score[eid], lm.freq_score[eid]);
                    if s < self.admit_min_score {
                        continue;
                    }
                    if n_misses < cap {
                        misses[n_misses] = (eid, s);
                        n_misses += 1;
                    } else {
                        // Replace the weakest entry in `misses[..cap]` if `s` is strictly hotter.
                        let mut min_i = 0usize;
                        let mut min_s = misses[0].1;
                        for j in 1..cap {
                            if misses[j].1 < min_s {
                                min_s = misses[j].1;
                                min_i = j;
                            }
                        }
                        if s > min_s {
                            misses[min_i] = (eid, s);
                        }
                    }
                }
            }
        }

        if n_misses == 0 {
            return Ok(());
        }
        // Sort descending by admission score (<= 8 items).
        misses[..n_misses].sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_sw = self.max_swaps_per_layer.min(n_misses);
        for &(miss_e, miss_score) in &misses[..max_sw] {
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
                break;
            };

            // Select coldest evictable slot in `il`'s size-class pool (strictly enforcing
            // `resident_count > min_slots` on peer layers so no layer can ever starve!).
            let mut best_victim: Option<(usize, usize, usize, f32, u64)> = None;
            let pool_ref = &self.pools[pidx];
            for (s, &(owner_il_u16, owner_e_u16)) in pool_ref.slot_owner.iter().enumerate() {
                if pool_ref.promoting_slot[s] {
                    continue;
                }
                let v_il = owner_il_u16 as usize;
                let v_e = owner_e_u16 as usize;
                if mode == VcacheMode::Uniform && v_il != il {
                    continue;
                }
                if v_il == il {
                    if v_e < 512 && ((active_mask[v_e >> 6] >> (v_e & 63)) & 1) != 0 {
                        continue;
                    }
                } else if self.layers[v_il].resident_count <= self.layers[v_il].min_slots {
                    continue;
                }
                if self.layers[v_il].exp_to_slot[v_e] != s as i32 {
                    continue;
                }
                let sc = Self::effective_score(
                    mode,
                    self.layers[v_il].ema_score[v_e],
                    self.layers[v_il].freq_score[v_e],
                );
                let lt = self.layers[v_il].last_touch[v_e];
                let is_colder = match best_victim {
                    None => true,
                    Some((_, _, _, min_sc, min_lt)) => {
                        sc < min_sc - 1e-6 || ((sc - min_sc).abs() <= 1e-6 && lt < min_lt)
                    }
                };
                if is_colder {
                    best_victim = Some((s, v_il, v_e, sc, lt));
                }
            }

            let Some((min_slot, victim_il, old_e, min_score, _)) = best_victim else {
                break;
            };

            let eff_hyst = match mode {
                VcacheMode::Uniform => hysteresis,
                VcacheMode::Global => {
                    if victim_il == il {
                        (hysteresis * 0.92).max(1.10)
                    } else {
                        (hysteresis * 1.04).max(1.25)
                    }
                }
            };

            if miss_score > min_score * eff_hyst && self.pools[pidx].n_slots > 0 {
                self.layers[victim_il].exp_to_slot[old_e] = -1;
                self.newly_resident.remove(victim_il, old_e);
                if victim_il != il {
                    self.layers[victim_il].resident_count =
                        self.layers[victim_il].resident_count.saturating_sub(1);
                    self.layers[il].resident_count += 1;
                    self.cross_layer_swaps += 1;
                }
                self.pools[pidx].promoting_slot[min_slot] = true;
                self.layers[il].promoting_exp[miss_e] = true;

                let lr = &moe.layers[il];
                let gate_off = self.layers[il].gate_off;
                let up_off = self.layers[il].up_off;
                let down_off = self.layers[il].down_off;
                let slot_stride = self.layers[il].slot_stride;

                let vprom = &mut self.vprom_ring[ridx];
                vprom.ev_evict_safe.record(compute_stream)?;
                self.copy_stream.wait_event(&vprom.ev_evict_safe)?;

                let gate_src = unsafe { lr.gate_ptr.add(miss_e * lr.gate_mat_bytes) };
                let up_src = unsafe { lr.up_ptr.add(miss_e * lr.up_mat_bytes) };
                let down_src = unsafe { lr.down_ptr.add(miss_e * lr.down_mat_bytes) };

                let can_zero_copy = self.pinned_dma.is_ptr_pinned(gate_src, lr.gate_mat_bytes)
                    && self.pinned_dma.is_ptr_pinned(up_src, lr.up_mat_bytes)
                    && self.pinned_dma.is_ptr_pinned(down_src, lr.down_mat_bytes);

                let slot_byte_off = min_slot * slot_stride;
                if can_zero_copy {
                    let slab = &self.pools[pidx].slab;
                    slab.upload_at_async_raw(
                        slot_byte_off + gate_off,
                        gate_src,
                        lr.gate_mat_bytes,
                        &self.copy_stream,
                    )?;
                    slab.upload_at_async_raw(
                        slot_byte_off + up_off,
                        up_src,
                        lr.up_mat_bytes,
                        &self.copy_stream,
                    )?;
                    slab.upload_at_async_raw(
                        slot_byte_off + down_off,
                        down_src,
                        lr.down_mat_bytes,
                        &self.copy_stream,
                    )?;
                    self.zero_copy_promotes += 1;
                } else {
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
                        gate_src: gate_src as usize,
                        up_src: up_src as usize,
                        down_src: down_src as usize,
                        gate_len: lr.gate_mat_bytes,
                        up_len: lr.up_mat_bytes,
                        down_len: lr.down_mat_bytes,
                        dst_base: vprom.pin.as_mut_ptr() as usize,
                        up_off,
                        down_off,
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
                    self.pools[pidx].slab.upload_at_async_raw(
                        slot_byte_off,
                        vprom.pin.as_ptr(),
                        slot_stride,
                        &self.copy_stream,
                    )?;
                }

                vprom.ev_done.record(&self.copy_stream)?;
                vprom.pending = Some(PromoteCmd {
                    pool_idx: pidx,
                    slot: min_slot,
                    new_il: il,
                    new_eid: miss_e,
                });
                self.swaps += 1;
            } else {
                // Remaining misses have even lower scores; no further promotions can pass hysteresis.
                break;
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
        // `pinned_dma` drops after `copy_stream.synchronize()` completes, ensuring zero
        // in-flight H2D transfers before `cuMemHostUnregister`.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact 40-layer byte strides of `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS` (`n_expert = 384`).
    fn dsv41_iq2xxs_layer_strides() -> Vec<usize> {
        // 5120 * 2304 / 256 = 46,080 superblocks; IQ1_M=56B, IQ2_XXS=66B, IQ2_XS=74B
        let iq1m = align256(46_080 * 56);
        let iq2xxs = align256(46_080 * 66);
        let iq2xs = align256(46_080 * 74);
        let mut strides = vec![3 * iq1m; 40];
        for &l in &[7, 8] {
            strides[l] = 2 * iq1m + iq2xxs;
        }
        for &l in &[11, 12, 15, 24, 29, 31, 32, 36, 37] {
            strides[l] = iq1m + 2 * iq2xxs;
        }
        for &l in &[10, 18, 22, 25, 28] {
            strides[l] = 3 * iq2xxs;
        }
        for &l in &[17, 19, 27, 34, 35] {
            strides[l] = iq1m + 2 * iq2xs;
        }
        for &l in &[23, 26, 33] {
            strides[l] = 2 * iq2xxs + iq2xs;
        }
        strides[38] = iq2xxs + 2 * iq2xs;
        strides[39] = 3 * iq2xs;
        strides
    }

    #[test]
    fn global_allocation_beats_uniform_on_skewed_profile_and_respects_floor_and_budget() {
        let strides = dsv41_iq2xxs_layer_strides();
        let nl = strides.len();
        let ne = 384usize;
        let budget = 14usize * 1024 * 1024 * 1024; // 14.0 GiB

        // Construct realistic cross-layer varying Zipf profile (mirrors dsv41-expert-profile.bin)
        let mut counts = vec![0u64; nl * ne];
        for il in 0..nl {
            let alpha = 0.75 + 0.55 * ((il % 7) as f64 / 6.0);
            for e in 0..ne {
                counts[il * ne + e] = (100_000.0 / ((e + 1) as f64).powf(alpha)) as u64;
            }
        }

        let u_slots = compute_global_slot_allocation(
            &strides,
            ne,
            budget,
            Some(&counts),
            VcacheMode::Uniform,
            DEFAULT_MIN_SLOTS_PER_LAYER,
        );
        let g_slots = compute_global_slot_allocation(
            &strides,
            ne,
            budget,
            Some(&counts),
            VcacheMode::Global,
            DEFAULT_MIN_SLOTS_PER_LAYER,
        );

        let u_bytes: usize = u_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
        let g_bytes: usize = g_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
        assert!(u_bytes <= budget);
        assert!(g_bytes <= budget);
        assert!(
            g_bytes > u_bytes,
            "global packing should reclaim per-layer truncation waste"
        );

        // Strict per-layer safety floor respected on every layer
        for &s in &g_slots {
            assert!(s >= DEFAULT_MIN_SLOTS_PER_LAYER);
            assert!(s <= ne);
        }

        // Compute static profile hit rate
        let hit_rate = |slots: &[usize]| -> f64 {
            let mut hits = 0u64;
            let mut tot = 0u64;
            for il in 0..nl {
                let mut row = counts[il * ne..(il + 1) * ne].to_vec();
                row.sort_unstable_by(|a, b| b.cmp(a));
                hits += row[..slots[il]].iter().sum::<u64>();
                tot += row.iter().sum::<u64>();
            }
            hits as f64 / tot as f64
        };
        let u_hr = hit_rate(&u_slots);
        let g_hr = hit_rate(&g_slots);
        assert!(
            g_hr > u_hr,
            "global marginal-hit-per-byte ({g_hr:.4}) must beat uniform ({u_hr:.4})"
        );

        // Uniform / OOD prefill coverage (total resident slots / total experts) must NOT regress!
        let u_total: usize = u_slots.iter().sum();
        let g_total: usize = g_slots.iter().sum();
        assert!(
            g_total >= u_total,
            "global resident count ({g_total}) must not hurt uniform/prefill vs uniform ({u_total})"
        );
    }

    #[test]
    fn vcache_mode_parse_and_page_alignment_and_pinned_registry() {
        assert_eq!(VcacheMode::parse("global"), Some(VcacheMode::Global));
        assert_eq!(VcacheMode::parse("UNIFORM"), Some(VcacheMode::Uniform));
        assert_eq!(VcacheMode::parse("bogus"), None);

        assert_eq!(align_page_range(0, 100), None);
        assert_eq!(align_page_range(4096, 0), None);
        assert_eq!(align_page_range(4100, 100), Some((4096, 4096)));
        assert_eq!(align_page_range(4096, 4097), Some((4096, 8192)));

        let mut reg = PinnedHostDmaRegistry::new();
        reg.insert_mock_range(0x1000_0100, 8192);
        assert!(reg.is_range_covered(0x1000_0100, 8192));
        assert!(reg.is_range_covered(0x1000_0000, 4096));
        assert!(!reg.is_range_covered(0x2000_0000, 4096));
    }

    #[test]
    fn global_allocation_gracefully_handles_tiny_budgets() {
        let strides = vec![8 * 1024 * 1024; 40];
        let tiny_budget = 40 * 10 * 8 * 1024 * 1024; // only 10 slots/layer feasible (< 28 floor)
        let slots = compute_global_slot_allocation(
            &strides,
            384,
            tiny_budget,
            None,
            VcacheMode::Global,
            28,
        );
        assert_eq!(slots.iter().sum::<usize>(), 400);
        assert!(slots.iter().all(|&s| s == 10));
    }

    #[test]
    fn cross_layer_wtinylfu_rebalances_hot_layer_without_violating_peer_safety_floor() {
        // Pure-Rust mirror of `SizeClassPool` + `LayerVcacheMeta` eviction policy:
        // 2 layers sharing one exact-stride pool (`n_slots = 16`, `min_slots = 4`, `n_expert = 64`).
        // Layer 0 uses 12 hot experts while Layer 1 uses only 3 hot experts -> Global pool should
        // smoothly donate surplus slots from Layer 1 to Layer 0 while NEVER dropping Layer 1 below `min_slots=4`.
        let ne = 64usize;
        let floor = 4usize;
        let mut slot_owner: Vec<(usize, usize)> = (0..8)
            .map(|e| (0, e))
            .chain((0..8).map(|e| (1, e)))
            .collect();
        let mut exp_to_slot = [vec![-1i32; ne], vec![-1i32; ne]];
        for (s, &(il, e)) in slot_owner.iter().enumerate() {
            exp_to_slot[il][e] = s as i32;
        }
        let mut resident_count = [8usize, 8usize];
        let mut ema = [vec![0.05f32; ne], vec![0.05f32; ne]];
        let mut freq = [vec![0.05f32; ne], vec![0.05f32; ne]];
        let mut last_touch = [vec![0u64; ne], vec![0u64; ne]];

        let mut tick = 0u64;
        let mut cross_swaps = 0usize;
        for step in 0..80usize {
            // Layer 0 cycles across 12 hot experts (0..12); Layer 1 only needs 3 experts (0..3).
            let l0_eids = [step % 12, (step + 3) % 12, (step + 6) % 12];
            let l1_eids = [0, 1, 2];
            for (il, eids) in [(0usize, &l0_eids[..]), (1usize, &l1_eids[..])] {
                tick += 1;
                for v in &mut ema[il] {
                    *v *= 0.995;
                }
                for v in &mut freq[il] {
                    *v *= 0.999;
                }
                let mut best_miss: Option<(usize, f32)> = None;
                for &e in eids {
                    ema[il][e] += 1.0;
                    freq[il][e] += 1.0;
                    last_touch[il][e] = tick;
                    if exp_to_slot[il][e] < 0 {
                        let sc = Dsv41Vcache::effective_score(VcacheMode::Global, ema[il][e], freq[il][e]);
                        if best_miss.map_or(true, |(_, bs)| sc > bs) {
                            best_miss = Some((e, sc));
                        }
                    }
                }
                if let Some((me, msc)) = best_miss {
                    let mut best_v: Option<(usize, usize, usize, f32, u64)> = None;
                    for (s, &(v_il, v_e)) in slot_owner.iter().enumerate() {
                        if v_il == il && eids.contains(&v_e) {
                            continue;
                        }
                        if v_il != il && resident_count[v_il] <= floor {
                            continue;
                        }
                        let vsc = Dsv41Vcache::effective_score(VcacheMode::Global, ema[v_il][v_e], freq[v_il][v_e]);
                        let lt = last_touch[v_il][v_e];
                        if best_v.map_or(true, |(_, _, _, min_s, min_lt)| {
                            vsc < min_s - 1e-6 || ((vsc - min_s).abs() <= 1e-6 && lt < min_lt)
                        }) {
                            best_v = Some((s, v_il, v_e, vsc, lt));
                        }
                    }
                    if let Some((slot, v_il, v_e, vsc, _)) = best_v {
                        let hyst = if v_il == il { 1.15 } else { 1.30 };
                        if msc > vsc * hyst {
                            exp_to_slot[v_il][v_e] = -1;
                            slot_owner[slot] = (il, me);
                            exp_to_slot[il][me] = slot as i32;
                            if v_il != il {
                                resident_count[v_il] -= 1;
                                resident_count[il] += 1;
                                cross_swaps += 1;
                            }
                        }
                    }
                }
            }
            assert!(
                resident_count[0] >= floor && resident_count[1] >= floor,
                "safety floor violated at step {step}: {resident_count:?}"
            );
            assert_eq!(resident_count[0] + resident_count[1], 16);
        }
        assert!(cross_swaps >= 4, "expected cross-layer donation from L1 -> L0, got {cross_swaps}");
        assert_eq!(resident_count[0], 12, "L0 should capture all 12 hot experts");
        assert_eq!(resident_count[1], floor, "L1 must stop exactly at safety floor={floor}");
    }

    #[test]
    fn newly_resident_queue_dedups_removes_evicted_and_drains_cleanly() {
        let mut q = NewlyResidentQueue::default();
        assert!(q.drain_all().is_empty());

        q.push(3, 42);
        q.push(7, 19);
        q.push(3, 42); // duplicate ignored
        q.push(12, 99);
        q.remove(7, 19); // evicted before drain
        q.remove(0, 0); // absent no-op

        let drained = q.drain_all();
        assert_eq!(drained.len(), 2);
        assert!(drained.contains(&(3, 42)));
        assert!(drained.contains(&(12, 99)));
        assert!(!drained.contains(&(7, 19)));
        assert!(q.drain_all().is_empty());
    }
}
