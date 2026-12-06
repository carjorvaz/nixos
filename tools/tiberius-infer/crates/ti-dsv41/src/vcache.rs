use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::ffi::c_void;

use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaHostRegistration, CudaPinnedBuffer, CudaStream,
};
use ti_format::gguf::GgmlType;

use crate::config::Dsv41RuntimeConfig;
use crate::cpu_iq::Dsv41CpuPool;
use crate::moe::CpuMoeExperts;
use crate::profile::rank_layer_experts;

pub const DSV41_VRAM_HARD_CAP_BYTES: usize = 20_700usize * 1024 * 1024;
pub const DEFAULT_MIN_SLOTS_PER_LAYER: usize = 28;
const VPROM_RING_LEN: usize = 40;
const PRELOAD_BATCH: usize = 8;
const HOST_PAGE_SIZE: usize = 4096;

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[inline]
pub(crate) fn fadvise_sequential_file(file: &std::fs::File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        const POSIX_FADV_SEQUENTIAL: i32 = 2;
        if len > 0 {
            // SAFETY: posix_fadvise operates on an open read-only GGUF file descriptor and valid byte range.
            unsafe {
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    offset as i64,
                    len as i64,
                    POSIX_FADV_SEQUENTIAL,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

#[inline]
pub(crate) fn fadvise_dontneed_file(file: &std::fs::File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        const PAGE: u64 = 4096;
        const POSIX_FADV_DONTNEED: i32 = 4;
        let Some(raw_end) = offset.checked_add(len as u64) else {
            return;
        };
        let start = (offset + PAGE - 1) & !(PAGE - 1);
        let end = raw_end & !(PAGE - 1);
        if end > start {
            // SAFETY: posix_fadvise operates on an open read-only GGUF file descriptor and page-aligned subrange.
            unsafe {
                let _ = posix_fadvise(
                    file.as_raw_fd(),
                    start as i64,
                    (end - start) as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

#[inline]
pub(crate) fn madvise_dontneed(ptr: *const u8, len: usize) {
    #[cfg(target_os = "linux")]
    // SAFETY: madvise(MADV_DONTNEED) operates on the page-aligned subrange inside [ptr, ptr + len).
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
pub fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[inline]
pub fn effective_hysteresis(mode: VcacheMode, same_layer: bool, hysteresis: f32) -> f32 {
    match mode {
        VcacheMode::Uniform => hysteresis,
        VcacheMode::Global => {
            if same_layer {
                (hysteresis * 0.92).max(1.10)
            } else {
                (hysteresis * 1.04).max(1.25)
            }
        }
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcacheMode {
    Global,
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

    pub fn insert_mock_range(&mut self, addr: usize, len: usize) {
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

struct SizeClassPool {
    slot_stride: usize,
    n_slots: usize,
    slab: CudaBuffer,
    slot_owner: Vec<(u16, u16)>,
    promoting_slot: Vec<bool>,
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
    exp_to_slot: Vec<i32>,
    ema_score: Vec<f32>,
    freq_score: Vec<f32>,
    last_touch: Vec<u64>,
    promoting_exp: Vec<bool>,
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

#[derive(Default, Clone, Debug)]
pub struct NewlyResidentQueue {
    entries: Vec<(usize, usize)>,
}

impl NewlyResidentQueue {
    #[inline]
    pub fn push(&mut self, il: usize, eid: usize) {
        if !self.entries.contains(&(il, eid)) {
            self.entries.push((il, eid));
        }
    }

    #[inline]
    pub fn remove(&mut self, il: usize, eid: usize) {
        if let Some(pos) = self.entries.iter().position(|&x| x == (il, eid)) {
            self.entries.swap_remove(pos);
        }
    }

    #[inline]
    pub fn drain_all(&mut self) -> Vec<(usize, usize)> {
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
    pub deterministic: bool,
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
        let rt_cfg = Dsv41RuntimeConfig::from_env()?;
        Self::new_with_config(ctx, moe, n_expert, budget_mib, pool, initial_profile, &rt_cfg)
    }

    pub fn new_with_config(
        ctx: &CudaContext,
        moe: &CpuMoeExperts,
        n_expert: usize,
        budget_mib: Option<usize>,
        pool: &Dsv41CpuPool,
        initial_profile: Option<&[u64]>,
        rt_cfg: &Dsv41RuntimeConfig,
    ) -> Result<Self, String> {
        rt_cfg.validate()?;
        let mode = rt_cfg.vcache_mode;
        let min_floor = rt_cfg.vcache_floor;
        let max_swaps_per_layer = rt_cfg.vcache_max_swaps.clamp(1, 6);
        let admit_min_score = rt_cfg.vcache_admit_min_score;
        let ema_decay_override = rt_cfg.vcache_ema_decay_override;
        let deterministic = rt_cfg.deterministic;
        let copy_stream = ctx.new_stream()?;
        let (free_b, total_b) = ctx.mem_info()?;
        let used_b = total_b.saturating_sub(free_b);

        let dspark_reserve_bytes = if budget_mib.is_none() {
            match rt_cfg.dspark_gguf.as_deref() {
                Some(p) => match crate::dspark::estimate_dspark_vram_reserve_mib(
                    p,
                    rt_cfg.dspark_prune_vocab,
                ) {
                    Ok(mib) => mib * 1024 * 1024,
                    Err(_) => 800 * 1024 * 1024,
                },
                None => 0,
            }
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
                deterministic,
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

        let mut pinned_dma = PinnedHostDmaRegistry::new();
        let pin_mib = rt_cfg.effective_vcache_pin_mib();
        if let Some(mib) = pin_mib {
            if moe.backing_is_dax() {
                eprintln!(
                    "[ti-dsv41] skipping vcache pinned zero-copy DMA registration on FSDAX backing"
                );
            } else {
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
            deterministic,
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

    #[inline]
    pub fn set_deterministic(&mut self, deterministic: bool) {
        self.deterministic = deterministic;
    }

    pub fn try_register_host_region(&mut self, ctx: &CudaContext, ptr: *const u8, len: usize) -> bool {
        self.pinned_dma.try_register_region(ctx, ptr, len)
    }

    #[inline]
    pub fn pinned_dma_bytes(&self) -> usize {
        self.pinned_dma.registered_bytes
    }

    pub fn per_layer_resident_counts(&self) -> Vec<usize> {
        self.layers.iter().map(|l| l.resident_count).collect()
    }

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

                if !moe.backing_is_dax() {
                    // SAFETY: slot_owner indices are valid (il, eid) pairs within moe backing mmaps.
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

    pub fn drain_newly_resident(&mut self) -> Vec<(usize, usize)> {
        self.newly_resident.drain_all()
    }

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
    pub fn effective_score(mode: VcacheMode, ema: f32, freq: f32) -> f32 {
        match mode {
            VcacheMode::Uniform => ema,
            VcacheMode::Global => ema + 0.25 * freq,
        }
    }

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

        if !allow_promote || self.deterministic {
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
        let base_ema_decay = self.ema_decay_override.unwrap_or(match mode {
            VcacheMode::Uniform => decay,
            VcacheMode::Global => decay.min(0.992),
        });
        let batch_toks = if eids.len() <= 48 {
            (eids.len() / 6).clamp(1, 8) as i32
        } else {
            1
        };
        let ema_decay = if batch_toks > 1 {
            base_ema_decay.powi(batch_toks)
        } else {
            base_ema_decay
        };
        let freq_decay = if batch_toks > 1 {
            0.996f32.powi(batch_toks)
        } else {
            0.996f32
        };
        let pidx = self.layers[il].pool_idx;

        let mut active_mask = [0u64; 8];
        let mut misses: [(usize, f32); 8] = [(0, 0.0); 8];
        let mut n_misses = 0usize;
        {
            let lm = &mut self.layers[il];
            for sc in &mut lm.ema_score {
                *sc *= ema_decay;
            }
            if mode == VcacheMode::Global {
                for fr in &mut lm.freq_score {
                    *fr *= freq_decay;
                }
            }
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

            let eff_hyst = effective_hysteresis(mode, victim_il == il, hysteresis);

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
    }
}
