use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use ti_cuda::ffi::OS_PAGE_SIZE;
use ti_cuda::{
    CudaBuffer, CudaContext, CudaEvent, CudaHostRegistration, CudaPinnedBuffer, CudaStream,
    CudaVmmChunk, CudaVmmRange,
};
use ti_format::gguf::GgmlType;

use crate::config::{Qwen4Config, DEFAULT_VCACHE_MAX_SWAPS, VRAM_HARD_CAP_MIB};
use crate::cpu_iq::Qwen4CpuPool;
use crate::moe::LayerMoERef;
use crate::repack_r4::{r4_matrix_bytes, R4ExpertStore};

pub const QWEN4_VRAM_HARD_CAP_BYTES: usize = VRAM_HARD_CAP_MIB * 1024 * 1024;
pub const DEFAULT_DMA_RING_SLOTS: usize = 32;
pub const MAX_DMA_RING_TOTAL_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_DAX_PIN_BYTES: usize = 5_632 * 1024 * 1024;
const SKETCH_WIDTH: usize = 4096;
const SKETCH_MASK: usize = SKETCH_WIDTH - 1;
const SKETCH_HALVE_PERIOD: u64 = 131_072;
const EMA_DECAY_PER_TOKEN: f32 = 0.992;
const FAST_EMA_DECAY_PER_TOKEN: f32 = 0.94;
const FAST_EMA_WEIGHT: f32 = 0.20;
const STRP_FLOOR_DECAY_PER_TOKEN: f32 = 0.992;
const PROMOTE_MIN_SCORE: f32 = 2.00;
const D2D_ADMIT_MIN_SCORE: f32 = 1.50;
const VICTIM_PROTECT_STEPS: u64 = 12;
const DECODE_HIT_PROTECT_STEPS: u64 = 4;

#[inline]
pub fn adaptive_max_swaps_for_coverage(total_slots: usize, total_experts: usize) -> usize {
    if total_experts == 0 || total_slots == 0 || total_slots >= total_experts {
        return 0;
    }
    let cov = (total_slots as f32) / (total_experts as f32);
    if cov < 0.20 {
        12
    } else if cov <= 0.60 {
        24
    } else {
        16
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillPromoteCandidate {
    pub il: usize,
    pub eid: usize,
    pub hits: u64,
}

#[inline]
pub const fn recommended_prefill_promote_budget(prompt_tokens: usize) -> (usize, u64) {
    if prompt_tokens < 64 {
        (0, 0)
    } else if prompt_tokens < 512 {
        (64, 4)
    } else if prompt_tokens < 2048 {
        (128, 12)
    } else {
        (256, 32)
    }
}

pub fn plan_prefill_hot_promotions<F>(
    n_layers: usize,
    n_expert: usize,
    prompt_counts: &[u64],
    is_resident: F,
    max_promote: usize,
    min_hits: u64,
) -> Vec<PrefillPromoteCandidate>
where
    F: Fn(usize, usize) -> bool,
{
    let expected = n_layers.saturating_mul(n_expert);
    if max_promote == 0 || expected == 0 || prompt_counts.len() != expected {
        return Vec::new();
    }
    let floor_hits = min_hits.max(1);
    let mut cands: Vec<PrefillPromoteCandidate> = Vec::new();
    for il in 0..n_layers {
        let base = il * n_expert;
        for eid in 0..n_expert {
            let hits = prompt_counts[base + eid];
            if hits >= floor_hits && !is_resident(il, eid) {
                cands.push(PrefillPromoteCandidate { il, eid, hits });
            }
        }
    }
    cands.sort_unstable_by(|a, b| {
        b.hits
            .cmp(&a.hits)
            .then_with(|| a.il.cmp(&b.il))
            .then_with(|| a.eid.cmp(&b.eid))
    });
    cands.truncate(max_promote);
    cands
}

#[inline]
pub const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSlotPtrs {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerExpertLayout {
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub same_gu: bool,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub slot_stride: usize,
    pub gu_soa16: bool,
    pub down_soa16: bool,
}

impl LayerExpertLayout {
    pub fn from_moe_ref(lyr: &LayerMoERef, opt_gpu_soa: bool) -> Self {
        let up_off = align256(lyr.gate_mat_bytes);
        let down_off = align256(up_off + lyr.up_mat_bytes);
        let slot_stride = align256(down_off + lyr.down_mat_bytes);
        let gu_soa16 = opt_gpu_soa && lyr.same_gu && supports_gpu_soa16(lyr.gate_ty);
        let down_soa16 = opt_gpu_soa && supports_gpu_soa16(lyr.down_ty);
        Self {
            gate_ty: lyr.gate_ty,
            up_ty: lyr.up_ty,
            down_ty: lyr.down_ty,
            same_gu: lyr.same_gu,
            gate_bytes: lyr.gate_mat_bytes,
            up_bytes: lyr.up_mat_bytes,
            down_bytes: lyr.down_mat_bytes,
            up_off,
            down_off,
            slot_stride,
            gu_soa16,
            down_soa16,
        }
    }
}

#[inline]
pub const fn supports_gpu_soa16(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL
            | GgmlType::Q2_0
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ1_M
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4VcacheStats {
    pub full_resident: bool,
    pub resident_experts: usize,
    pub total_slots: usize,
    pub vram_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub accesses: u64,
    pub swaps: u64,
}

struct StageBatchState {
    r4: Option<Arc<R4ExpertStore>>,
    il: usize,
    g_base: usize,
    u_base: usize,
    d_base: usize,
    lay: LayerExpertLayout,
    dst_ptrs: [usize; 3],
    eids: [usize; 3],
    count: usize,
    gen: u64,
    done: usize,
    stop: bool,
}

struct DmaStagePool {
    shared: Arc<(Mutex<StageBatchState>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl DmaStagePool {
    fn new() -> Self {
        let init = StageBatchState {
            r4: None,
            il: 0,
            g_base: 0,
            u_base: 0,
            d_base: 0,
            lay: LayerExpertLayout {
                gate_ty: GgmlType::F32,
                up_ty: GgmlType::F32,
                down_ty: GgmlType::F32,
                same_gu: true,
                gate_bytes: 0,
                up_bytes: 0,
                down_bytes: 0,
                up_off: 0,
                down_off: 0,
                slot_stride: 0,
                gu_soa16: false,
                down_soa16: false,
            },
            dst_ptrs: [0; 3],
            eids: [0; 3],
            count: 0,
            gen: 0,
            done: 0,
            stop: false,
        };
        let shared = Arc::new((Mutex::new(init), Condvar::new(), Condvar::new()));
        let mut workers = Vec::with_capacity(2);
        for w_idx in 0..2usize {
            let sh = Arc::clone(&shared);
            let h = std::thread::Builder::new()
                .name(format!("qwen4-dma-stage-{w_idx}"))
                .spawn(move || {
                    let mut my_gen = 0u64;
                    let (mu, cv_work, cv_done) = &*sh;
                    loop {
                        let job = {
                            let mut st = mu.lock().unwrap();
                            while !st.stop && st.gen == my_gen {
                                st = cv_work.wait(st).unwrap();
                            }
                            if st.stop {
                                return;
                            }
                            my_gen = st.gen;
                            let slot_idx = w_idx + 1;
                            if slot_idx < st.count {
                                Some((
                                    st.r4.clone(),
                                    st.il,
                                    st.eids[slot_idx],
                                    st.dst_ptrs[slot_idx],
                                    st.g_base,
                                    st.u_base,
                                    st.d_base,
                                    st.lay,
                                ))
                            } else {
                                None
                            }
                        };
                        if let Some((r4, il, eid, dst_ptr, gb, ub, db, lay)) = job {
                            // SAFETY: Main thread synchronized slot events and owns disjoint host slots until cv_done.
                            unsafe {
                                copy_expert_raw_ptr(
                                    dst_ptr,
                                    il,
                                    eid,
                                    gb,
                                    ub,
                                    db,
                                    &lay,
                                    r4.as_deref(),
                                );
                            }
                            let mut st = mu.lock().unwrap();
                            st.done += 1;
                            if st.done + 1 == st.count {
                                cv_done.notify_one();
                            }
                        }
                    }
                })
                .expect("spawn qwen4 dma stage worker");
            workers.push(h);
        }
        Self { shared, workers }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch(
        &self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        r4: Option<&Arc<R4ExpertStore>>,
        dst_ptrs: &[usize],
        eids: &[usize],
    ) {
        let count = dst_ptrs.len();
        assert!(count >= 2 && count <= 3 && count == eids.len());
        let (mu, cv_work, cv_done) = &*self.shared;
        let gb = lyr.gate_ptr as usize;
        let ub = lyr.up_ptr as usize;
        let db = lyr.down_ptr as usize;
        {
            let mut st = mu.lock().unwrap();
            st.r4 = r4.cloned();
            st.il = il;
            st.g_base = gb;
            st.u_base = ub;
            st.d_base = db;
            st.lay = *lay;
            for i in 0..count {
                st.dst_ptrs[i] = dst_ptrs[i];
                st.eids[i] = eids[i];
            }
            st.count = count;
            st.done = 0;
            st.gen = st.gen.wrapping_add(1);
            cv_work.notify_all();
        }
        // SAFETY: dst_ptrs[0] is disjoint from worker slots and synchronized before run_batch.
        unsafe {
            copy_expert_raw_ptr(dst_ptrs[0], il, eids[0], gb, ub, db, lay, r4.map(Arc::as_ref));
        }
        let mut st = mu.lock().unwrap();
        while st.done + 1 < count {
            st = cv_done.wait(st).unwrap();
        }
        st.r4 = None;
    }
}

impl Drop for DmaStagePool {
    fn drop(&mut self) {
        let (mu, cv_work, _) = &*self.shared;
        {
            let mut st = mu.lock().unwrap();
            st.stop = true;
            cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_expert_raw_ptr(
    dst_ptr: usize,
    il: usize,
    eid: usize,
    g_base: usize,
    u_base: usize,
    d_base: usize,
    lay: &LayerExpertLayout,
    r4: Option<&R4ExpertStore>,
) {
    let dp = dst_ptr as *mut u8;
    if let Some(store) = r4 {
        // SAFETY: dp points to an exclusive pinned host slot of size >= lay.slot_stride.
        let (dg, du, dd) = unsafe {
            (
                core::slice::from_raw_parts_mut(dp, lay.gate_bytes),
                core::slice::from_raw_parts_mut(dp.add(lay.up_off), lay.up_bytes),
                core::slice::from_raw_parts_mut(dp.add(lay.down_off), lay.down_bytes),
            )
        };
        if store.unrepack_expert_to_raw(il, eid, dg, du, dd) {
            return;
        }
    }
    // SAFETY: eid < n_expert and mat_bytes are validated by CpuMoeDispatch::from_gguf.
    unsafe {
        core::ptr::copy_nonoverlapping(
            (g_base + eid * lay.gate_bytes) as *const u8,
            dp,
            lay.gate_bytes,
        );
        core::ptr::copy_nonoverlapping(
            (u_base + eid * lay.up_bytes) as *const u8,
            dp.add(lay.up_off),
            lay.up_bytes,
        );
        core::ptr::copy_nonoverlapping(
            (d_base + eid * lay.down_bytes) as *const u8,
            dp.add(lay.down_off),
            lay.down_bytes,
        );
    }
}

struct DaxPinnedSpan {
    start: usize,
    end: usize,
    _reg: CudaHostRegistration,
}

pub struct DaxDirectWindow {
    spans: VecDeque<DaxPinnedSpan>,
    pinned_bytes: usize,
    disabled: bool,
}

impl Default for DaxDirectWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl DaxDirectWindow {
    pub fn new() -> Self {
        Self {
            spans: VecDeque::new(),
            pinned_bytes: 0,
            disabled: false,
        }
    }

    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    pub fn ensure_tensor_pinned(
        &mut self,
        ctx: &CudaContext,
        base_ptr: *const u8,
        total_bytes: usize,
    ) -> bool {
        if self.disabled || base_ptr.is_null() || total_bytes == 0 || total_bytes > MAX_DAX_PIN_BYTES {
            return false;
        }
        let raw_start = base_ptr as usize;
        let raw_end = raw_start.saturating_add(total_bytes);
        let page_mask = OS_PAGE_SIZE - 1;
        let start = raw_start & !page_mask;
        let end = raw_end.saturating_add(page_mask) & !page_mask;
        let len = end.saturating_sub(start);
        if len == 0 || len > MAX_DAX_PIN_BYTES {
            return false;
        }
        if self.spans.iter().any(|s| s.start <= start && s.end >= end) {
            return true;
        }
        while self.pinned_bytes.saturating_add(len) > MAX_DAX_PIN_BYTES {
            if let Some(old) = self.spans.pop_front() {
                self.pinned_bytes = self.pinned_bytes.saturating_sub(old.end - old.start);
            } else {
                break;
            }
        }
        match ctx.register_host_memory_ro(start as *mut u8, len) {
            Ok(reg) => {
                self.pinned_bytes += len;
                self.spans.push_back(DaxPinnedSpan {
                    start,
                    end,
                    _reg: reg,
                });
                true
            }
            Err(_) => {
                self.disabled = true;
                self.spans.clear();
                self.pinned_bytes = 0;
                false
            }
        }
    }

    pub fn ensure_layer_pinned(
        &mut self,
        ctx: &CudaContext,
        lyr: &LayerMoERef,
        n_expert: usize,
    ) -> bool {
        if self.disabled {
            return false;
        }
        let ok_g = self.ensure_tensor_pinned(ctx, lyr.gate_ptr, lyr.gate_mat_bytes * n_expert);
        let ok_u = ok_g && self.ensure_tensor_pinned(ctx, lyr.up_ptr, lyr.up_mat_bytes * n_expert);
        ok_u && self.ensure_tensor_pinned(ctx, lyr.down_ptr, lyr.down_mat_bytes * n_expert)
    }

    pub fn clear(&mut self) {
        self.spans.clear();
        self.pinned_bytes = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PcieAutoTracker {
    pub cpu_gbps: f32,
    pub pcie_gbps: f32,
    pub bus_share: [f32; 2],
}

impl Default for PcieAutoTracker {
    fn default() -> Self {
        Self {
            cpu_gbps: 45.0,
            pcie_gbps: 11.2,
            bus_share: [0.0, 0.16],
        }
    }
}

impl PcieAutoTracker {
    #[inline]
    pub fn regime_for_m(m: usize) -> usize {
        if m <= 2 { 0 } else { 1 }
    }

    #[inline]
    pub fn observe_cpu(&mut self, bytes: usize, us: u64) {
        if bytes > 0 && us > 0 {
            let gbps = (bytes as f32) / ((us as f32) * 1000.0);
            if gbps.is_finite() && gbps > 1.0 && gbps < 400.0 {
                self.cpu_gbps = 0.85 * self.cpu_gbps + 0.15 * gbps;
            }
        }
    }

    #[inline]
    pub fn observe_pcie(&mut self, bytes: usize, us: u64) {
        if bytes > 0 && us > 0 {
            let gbps = (bytes as f32) / ((us as f32) * 1000.0);
            if gbps.is_finite() && gbps > 1.0 && gbps < 64.0 {
                self.pcie_gbps = 0.85 * self.pcie_gbps + 0.15 * gbps;
            }
        }
    }

    #[inline]
    pub fn observe_fetch_race(&mut self, m: usize, gpu_finished_first: bool) {
        const STEP_UP: f32 = 0.005;
        const STEP_DOWN: f32 = 0.02;
        let r = Self::regime_for_m(m);
        let cur = self.bus_share[r];
        let next = if gpu_finished_first {
            cur + STEP_UP
        } else {
            cur - STEP_DOWN
        };
        self.bus_share[r] = next.clamp(0.0, 0.45);
    }

    #[inline]
    pub fn pcie_miss_count(&self, n_miss: usize, enabled: bool) -> usize {
        self.pcie_miss_count_for_m(1, n_miss, enabled)
    }

    #[inline]
    pub fn pcie_miss_count_for_m(&self, m: usize, n_unique_miss: usize, enabled: bool) -> usize {
        if !enabled || n_unique_miss < 2 {
            return 0;
        }
        let r = Self::regime_for_m(m);
        let share = self.bus_share[r].clamp(0.0, 0.45);
        if share < 0.05 {
            return 0;
        }
        let raw = ((n_unique_miss as f32) * share).round() as usize;
        raw.min(n_unique_miss.saturating_sub(1))
    }
}

pub struct PinnedDmaRing {
    pub host_slots: Vec<CudaPinnedBuffer>,
    pub dev_slots: Vec<CudaBuffer>,
    pub events: Vec<CudaEvent>,
    pub dma_done_events: Vec<CudaEvent>,
    in_flight: Vec<bool>,
    consumer_recorded: Vec<bool>,
    stage_pool: Option<DmaStagePool>,
    pub slot_bytes: usize,
    pub cursor: usize,
}

impl PinnedDmaRing {
    pub fn alloc(ctx: &CudaContext, max_expert_bytes: usize, want_slots: usize) -> Result<Self, String> {
        let slot_bytes = align256(max_expert_bytes.max(4096));
        let max_by_cap = (MAX_DMA_RING_TOTAL_BYTES / slot_bytes).max(2);
        let n_slots = want_slots.clamp(2, max_by_cap);
        let mut host_slots = Vec::with_capacity(n_slots);
        let mut dev_slots = Vec::with_capacity(n_slots);
        let mut events = Vec::with_capacity(n_slots);
        let mut dma_done_events = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            host_slots.push(ctx.alloc_pinned_bytes(slot_bytes)?);
            dev_slots.push(ctx.alloc_bytes(slot_bytes)?);
            events.push(ctx.new_event()?);
            dma_done_events.push(ctx.new_event()?);
        }
        Ok(Self {
            host_slots,
            dev_slots,
            events,
            dma_done_events,
            in_flight: vec![false; n_slots],
            consumer_recorded: vec![false; n_slots],
            stage_pool: None,
            slot_bytes,
            cursor: 0,
        })
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.host_slots.len()
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.dev_slots.iter().map(CudaBuffer::bytes).sum()
    }

    #[inline]
    pub fn poll_slot_ready(&mut self, si: usize) -> Result<bool, String> {
        if !self.in_flight[si] {
            return Ok(true);
        }
        let done = if self.consumer_recorded[si] {
            self.events[si].query()?
        } else {
            self.dma_done_events[si].query()?
        };
        if done {
            self.in_flight[si] = false;
            self.consumer_recorded[si] = false;
        }
        Ok(done)
    }

    #[inline]
    fn sync_slot_host(&mut self, si: usize) -> Result<(), String> {
        if self.in_flight[si] {
            if self.consumer_recorded[si] {
                self.events[si].synchronize()?;
            } else {
                self.dma_done_events[si].synchronize()?;
            }
            self.in_flight[si] = false;
            self.consumer_recorded[si] = false;
        }
        Ok(())
    }

    #[inline]
    fn wait_slot_dev_async(&mut self, si: usize, stream: &CudaStream) -> Result<(), String> {
        if self.in_flight[si] {
            if self.consumer_recorded[si] {
                stream.wait_event(&self.events[si])?;
            } else {
                stream.wait_event(&self.dma_done_events[si])?;
            }
            self.consumer_recorded[si] = false;
        }
        Ok(())
    }

    #[inline]
    pub fn clear_all_in_flight(&mut self) {
        self.in_flight.fill(false);
        self.consumer_recorded.fill(false);
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_expert_to_host(
        dst_host: &mut [u8],
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        pool: Option<&Qwen4CpuPool>,
    ) {
        assert!(lay.slot_stride <= dst_host.len());
        if let Some(store) = r4 {
            let dp = dst_host.as_mut_ptr();
            // SAFETY: lay.slot_stride <= dst_host.len() guarantees disjoint gate/up/down slices.
            let (dg, du, dd) = unsafe {
                (
                    core::slice::from_raw_parts_mut(dp, lay.gate_bytes),
                    core::slice::from_raw_parts_mut(dp.add(lay.up_off), lay.up_bytes),
                    core::slice::from_raw_parts_mut(dp.add(lay.down_off), lay.down_bytes),
                )
            };
            if store.unrepack_expert_to_raw(il, eid, dg, du, dd) {
                return;
            }
        }
        if let Some(p) = pool {
            if p.n_threads() > 1 && lay.slot_stride >= 256 * 1024 {
                struct CopyCtx {
                    g_src: usize,
                    u_src: usize,
                    d_src: usize,
                    dst: usize,
                    g_len: usize,
                    u_len: usize,
                    d_len: usize,
                    u_off: usize,
                    d_off: usize,
                    chunks: usize,
                }
                let chunks = p.n_threads().min(8);
                // SAFETY: eid < n_expert and mat_bytes are validated by CpuMoeDispatch::from_gguf.
                let (g_src, u_src, d_src) = unsafe {
                    (
                        lyr.gate_ptr.add(eid * lyr.gate_mat_bytes) as usize,
                        lyr.up_ptr.add(eid * lyr.up_mat_bytes) as usize,
                        lyr.down_ptr.add(eid * lyr.down_mat_bytes) as usize,
                    )
                };
                let c = CopyCtx {
                    g_src,
                    u_src,
                    d_src,
                    dst: dst_host.as_mut_ptr() as usize,
                    g_len: lyr.gate_mat_bytes,
                    u_len: lyr.up_mat_bytes,
                    d_len: lyr.down_mat_bytes,
                    u_off: lay.up_off,
                    d_off: lay.down_off,
                    chunks,
                };
                p.parallel_for(chunks, &c, |ctx, ci| {
                    let copy_part = |src_base: usize, dst_base: usize, total: usize| {
                        let s0 = (total * ci) / ctx.chunks;
                        let s1 = (total * (ci + 1)) / ctx.chunks;
                        if s1 > s0 {
                            // SAFETY: Disjoint byte slices within validated src/dst allocations.
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    (src_base + s0) as *const u8,
                                    (dst_base + s0) as *mut u8,
                                    s1 - s0,
                                );
                            }
                        }
                    };
                    copy_part(ctx.g_src, ctx.dst, ctx.g_len);
                    copy_part(ctx.u_src, ctx.dst + ctx.u_off, ctx.u_len);
                    copy_part(ctx.d_src, ctx.dst + ctx.d_off, ctx.d_len);
                });
                return;
            }
        }
        // SAFETY: eid < n_expert and mat_bytes are validated by CpuMoeDispatch::from_gguf.
        unsafe {
            core::ptr::copy_nonoverlapping(
                lyr.gate_ptr.add(eid * lyr.gate_mat_bytes),
                dst_host.as_mut_ptr(),
                lyr.gate_mat_bytes,
            );
            core::ptr::copy_nonoverlapping(
                lyr.up_ptr.add(eid * lyr.up_mat_bytes),
                dst_host.as_mut_ptr().add(lay.up_off),
                lyr.up_mat_bytes,
            );
            core::ptr::copy_nonoverlapping(
                lyr.down_ptr.add(eid * lyr.down_mat_bytes),
                dst_host.as_mut_ptr().add(lay.down_off),
                lyr.down_mat_bytes,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_experts_batch_r4(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eids: &[usize],
        stream: &CudaStream,
        r4: Option<&Arc<R4ExpertStore>>,
        pool: Option<&Qwen4CpuPool>,
        out: &mut Vec<(usize, ExpertSlotPtrs)>,
    ) -> Result<(), String> {
        let count = eids.len();
        if count == 0 {
            return Ok(());
        }
        assert!(count <= 3 && count <= self.host_slots.len());
        let mut slots = [0usize; 3];
        let mut dst_ptrs = [0usize; 3];
        for i in 0..count {
            let si = self.cursor;
            self.cursor = (self.cursor + 1) % self.host_slots.len();
            self.sync_slot_host(si)?;
            assert!(lay.slot_stride <= self.host_slots[si].bytes());
            slots[i] = si;
            dst_ptrs[i] = self.host_slots[si].as_mut_ptr() as usize;
        }

        if count == 1 {
            let dst_host = self.host_slots[slots[0]].as_mut_slice();
            Self::copy_expert_to_host(dst_host, il, lyr, lay, eids[0], r4.map(Arc::as_ref), pool);
        } else {
            let sp = self.stage_pool.get_or_insert_with(DmaStagePool::new);
            sp.run_batch(il, lyr, lay, r4, &dst_ptrs[..count], eids);
        }

        for &si in &slots[..count] {
            self.dev_slots[si].upload_at_async_raw(
                0,
                self.host_slots[si].as_ptr(),
                lay.slot_stride,
                stream,
            )?;
            self.dma_done_events[si].record(stream)?;
            self.in_flight[si] = true;
            self.consumer_recorded[si] = false;
            let base = self.dev_slots[si].as_device_ptr();
            out.push((
                si,
                ExpertSlotPtrs {
                    gate_ptr: base,
                    up_ptr: base + lay.up_off as u64,
                    down_ptr: base + lay.down_off as u64,
                },
            ));
        }
        Ok(())
    }

    pub fn stage_expert_to_ring(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
    ) -> Result<(usize, ExpertSlotPtrs), String> {
        self.stage_expert_to_ring_opt_pool(il, lyr, lay, eid, r4, stream, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_expert_to_ring_opt_pool(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
        pool: Option<&Qwen4CpuPool>,
    ) -> Result<(usize, ExpertSlotPtrs), String> {
        let si = self.cursor;
        self.cursor = (self.cursor + 1) % self.host_slots.len();
        self.sync_slot_host(si)?;

        let dst_host = self.host_slots[si].as_mut_slice();
        Self::copy_expert_to_host(dst_host, il, lyr, lay, eid, r4, pool);

        self.dev_slots[si].upload_at_async_raw(
            0,
            self.host_slots[si].as_ptr(),
            lay.slot_stride,
            stream,
        )?;
        self.dma_done_events[si].record(stream)?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        let base = self.dev_slots[si].as_device_ptr();
        Ok((
            si,
            ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + lay.up_off as u64,
                down_ptr: base + lay.down_off as u64,
            },
        ))
    }

    pub fn mark_ring_slot_done(&mut self, si: usize, stream: &CudaStream) -> Result<(), String> {
        self.in_flight[si] = true;
        self.consumer_recorded[si] = true;
        self.events[si].record(stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_expert_direct_dax(
        &mut self,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        stream: &CudaStream,
    ) -> Result<(usize, ExpertSlotPtrs), String> {
        let si = self.cursor;
        self.cursor = (self.cursor + 1) % self.host_slots.len();
        self.wait_slot_dev_async(si, stream)?;
        // SAFETY: eid < n_expert and mat_bytes are validated; caller pinned the source tensor range.
        let (gp, up, dp) = unsafe {
            (
                lyr.gate_ptr.add(eid * lay.gate_bytes),
                lyr.up_ptr.add(eid * lay.up_bytes),
                lyr.down_ptr.add(eid * lay.down_bytes),
            )
        };
        self.dev_slots[si].upload_at_async_raw(0, gp, lay.gate_bytes, stream)?;
        self.dev_slots[si].upload_at_async_raw(lay.up_off, up, lay.up_bytes, stream)?;
        self.dev_slots[si].upload_at_async_raw(lay.down_off, dp, lay.down_bytes, stream)?;
        self.dma_done_events[si].record(stream)?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        let base = self.dev_slots[si].as_device_ptr();
        Ok((
            si,
            ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + lay.up_off as u64,
                down_ptr: base + lay.down_off as u64,
            },
        ))
    }

    pub fn stage_expert_direct_r4(
        &mut self,
        il: usize,
        eid: usize,
        r4: &R4ExpertStore,
        stream: &CudaStream,
    ) -> Result<Option<(usize, ExpertSlotPtrs)>, String> {
        let Some(span) = r4.expert_r4_ptrs(il, eid) else {
            return Ok(None);
        };
        if !span.pinned || span.total_bytes == 0 || span.total_bytes > self.slot_bytes {
            return Ok(None);
        }
        let si = self.cursor;
        self.cursor = (self.cursor + 1) % self.host_slots.len();
        self.wait_slot_dev_async(si, stream)?;
        self.dev_slots[si].upload_at_async_raw(0, span.base, span.total_bytes, stream)?;
        self.dma_done_events[si].record(stream)?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        let base = self.dev_slots[si].as_device_ptr();
        Ok(Some((
            si,
            ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + span.up_off as u64,
                down_ptr: base + span.down_off as u64,
            },
        )))
    }

    pub fn try_stage_expert_direct_r4(
        &mut self,
        il: usize,
        eid: usize,
        r4: &R4ExpertStore,
        stream: &CudaStream,
    ) -> Result<Option<(usize, ExpertSlotPtrs)>, String> {
        let Some(span) = r4.expert_r4_ptrs(il, eid) else {
            return Ok(None);
        };
        if !span.pinned || span.total_bytes == 0 || span.total_bytes > self.slot_bytes {
            return Ok(None);
        }
        let n = self.host_slots.len();
        let mut chosen = None;
        for step in 0..n {
            let si = (self.cursor + step) % n;
            if self.poll_slot_ready(si)? {
                chosen = Some(si);
                self.cursor = (si + 1) % n;
                break;
            }
        }
        let Some(si) = chosen else {
            return Ok(None);
        };
        self.dev_slots[si].upload_at_async_raw(0, span.base, span.total_bytes, stream)?;
        self.dma_done_events[si].record(stream)?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        let base = self.dev_slots[si].as_device_ptr();
        Ok(Some((
            si,
            ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + span.up_off as u64,
                down_ptr: base + span.down_off as u64,
            },
        )))
    }

    pub fn upload_pinned_r4_to_dptr(
        &mut self,
        il: usize,
        eid: usize,
        r4: &R4ExpertStore,
        dst_dptr: u64,
        dst_cap_bytes: usize,
        stream: &CudaStream,
    ) -> Result<Option<ExpertSlotPtrs>, String> {
        let Some(span) = r4.expert_r4_ptrs(il, eid) else {
            return Ok(None);
        };
        if !span.pinned || span.total_bytes == 0 || span.total_bytes > dst_cap_bytes {
            return Ok(None);
        }
        // SAFETY: dst_dptr holds >= span.total_bytes device bytes and span.base is pinned R4 host memory.
        unsafe {
            stream.copy_htod_raw_async(dst_dptr, span.base, span.total_bytes)?;
        }
        Ok(Some(ExpertSlotPtrs {
            gate_ptr: dst_dptr,
            up_ptr: dst_dptr + span.up_off as u64,
            down_ptr: dst_dptr + span.down_off as u64,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_upload_pinned_to_dptr(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        dst_dptr: u64,
        stream: &CudaStream,
    ) -> Result<Option<usize>, String> {
        let n = self.host_slots.len();
        let mut chosen = None;
        for step in 0..n {
            let si = (self.cursor + step) % n;
            if self.poll_slot_ready(si)? {
                chosen = Some(si);
                self.cursor = (si + 1) % n;
                break;
            }
        }
        let Some(si) = chosen else {
            return Ok(None);
        };

        let dst_host = self.host_slots[si].as_mut_slice();
        Self::copy_expert_to_host(dst_host, il, lyr, lay, eid, r4, None);
        // SAFETY: dst_dptr points to a valid slab slot of >= lay.slot_stride bytes.
        unsafe {
            stream.copy_htod_raw_async(dst_dptr, self.host_slots[si].as_ptr(), lay.slot_stride)?;
        }
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        Ok(Some(si))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_pinned_to_dptr(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        dst_dptr: u64,
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let si = self.cursor;
        self.cursor = (self.cursor + 1) % self.host_slots.len();
        self.sync_slot_host(si)?;

        let dst_host = self.host_slots[si].as_mut_slice();
        Self::copy_expert_to_host(dst_host, il, lyr, lay, eid, r4, None);
        // SAFETY: dst_dptr points to a valid slab slot of >= lay.slot_stride bytes.
        unsafe {
            stream.copy_htod_raw_async(dst_dptr, self.host_slots[si].as_ptr(), lay.slot_stride)?;
        }
        self.in_flight[si] = true;
        self.consumer_recorded[si] = true;
        self.events[si].record(stream)?;
        Ok(si)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_upload_pinned_to_slab(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        slab: &CudaBuffer,
        slab_byte_off: usize,
        stream: &CudaStream,
    ) -> Result<Option<usize>, String> {
        let n = self.host_slots.len();
        let mut chosen = None;
        for step in 0..n {
            let si = (self.cursor + step) % n;
            if self.poll_slot_ready(si)? {
                chosen = Some(si);
                self.cursor = (si + 1) % n;
                break;
            }
        }
        let Some(si) = chosen else {
            return Ok(None);
        };

        let dst_host = self.host_slots[si].as_mut_slice();
        Self::copy_expert_to_host(dst_host, il, lyr, lay, eid, r4, None);
        slab.upload_at_async_raw(
            slab_byte_off,
            self.host_slots[si].as_ptr(),
            lay.slot_stride,
            stream,
        )?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = false;
        Ok(Some(si))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_pinned_to_slab(
        &mut self,
        il: usize,
        lyr: &LayerMoERef,
        lay: &LayerExpertLayout,
        eid: usize,
        r4: Option<&R4ExpertStore>,
        slab: &CudaBuffer,
        slab_byte_off: usize,
        stream: &CudaStream,
    ) -> Result<usize, String> {
        let si = self.cursor;
        self.cursor = (self.cursor + 1) % self.host_slots.len();
        self.sync_slot_host(si)?;

        let dst_host = self.host_slots[si].as_mut_slice();
        Self::copy_expert_to_host(dst_host, il, lyr, lay, eid, r4, None);
        slab.upload_at_async_raw(
            slab_byte_off,
            self.host_slots[si].as_ptr(),
            lay.slot_stride,
            stream,
        )?;
        self.in_flight[si] = true;
        self.consumer_recorded[si] = true;
        self.events[si].record(stream)?;
        Ok(si)
    }
}

struct TinyLfuSketch {
    rows: [[u16; SKETCH_WIDTH]; 4],
    ops: u64,
}

impl TinyLfuSketch {
    fn new() -> Self {
        Self {
            rows: [[0u16; SKETCH_WIDTH]; 4],
            ops: 0,
        }
    }

    #[inline]
    fn hashes(key: u64) -> [usize; 4] {
        let h1 = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h2 = (key ^ (h1 >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let h3 = (key ^ (h2 >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let h4 = (key ^ (h3 >> 27)).wrapping_mul(0x2545_f491_4f6c_dd1d);
        [
            (h1 as usize) & SKETCH_MASK,
            (h2 as usize) & SKETCH_MASK,
            (h3 as usize) & SKETCH_MASK,
            (h4 as usize) & SKETCH_MASK,
        ]
    }

    fn increment(&mut self, key: u64) -> u16 {
        self.add_weight(key, 1)
    }

    fn add_weight(&mut self, key: u64, delta: u16) -> u16 {
        let hs = Self::hashes(key);
        let mut mn = u16::MAX;
        for r in 0..4 {
            let v = self.rows[r][hs[r]].saturating_add(delta);
            self.rows[r][hs[r]] = v;
            if v < mn {
                mn = v;
            }
        }
        self.ops += 1;
        if self.ops >= SKETCH_HALVE_PERIOD {
            self.ops = 0;
            for r in 0..4 {
                for x in &mut self.rows[r] {
                    *x >>= 1;
                }
            }
        }
        mn
    }

    fn estimate(&self, key: u64) -> u16 {
        let hs = Self::hashes(key);
        let mut mn = u16::MAX;
        for r in 0..4 {
            let v = self.rows[r][hs[r]];
            if v < mn {
                mn = v;
            }
        }
        mn
    }
}

struct PendingPromote {
    ring_si: usize,
    ci: usize,
    slot: usize,
    il: usize,
    eid: usize,
}

struct PendingWarmup {
    ci: usize,
    slot: usize,
    il: usize,
    eid: usize,
}

enum SlabStorage {
    Linear(CudaBuffer),
    Vmm(CudaVmmRange),
}

impl SlabStorage {
    #[inline]
    fn as_device_ptr(&self) -> u64 {
        match self {
            Self::Linear(b) => b.as_device_ptr(),
            Self::Vmm(v) => v.as_device_ptr(),
        }
    }

    #[inline]
    fn bytes(&self) -> usize {
        match self {
            Self::Linear(b) => b.bytes(),
            Self::Vmm(v) => v.mapped_bytes(),
        }
    }
}

struct SizeClassSlab {
    stride: usize,
    n_slots: usize,
    storage: SlabStorage,
    owner: Vec<Option<(usize, usize)>>,
    last_tick: Vec<u64>,
    promoted_step: Vec<u64>,
    slot_pending: Vec<bool>,
    free_list: Vec<usize>,
    clock_hand: usize,
}

impl SizeClassSlab {
    fn alloc(
        ctx: &CudaContext,
        stride: usize,
        n_slots: usize,
        use_vmm: bool,
    ) -> Result<Self, String> {
        let total = stride
            .checked_mul(n_slots)
            .ok_or_else(|| "SizeClassSlab byte overflow".to_string())?;
        let storage = if use_vmm && total > 0 {
            if let Some(gran) = ctx.vmm_granularity()? {
                let mut r = ctx.reserve_vmm_range(total)?;
                let n_chunks = total.div_ceil(gran).min(r.capacity_chunks());
                for _ in 0..n_chunks {
                    let ch = ctx.create_vmm_chunk(gran)?;
                    if let Err((_c, e)) = r.map_chunk(ch) {
                        return Err(e);
                    }
                }
                SlabStorage::Vmm(r)
            } else {
                SlabStorage::Linear(ctx.alloc_bytes(total.max(256))?)
            }
        } else {
            SlabStorage::Linear(ctx.alloc_bytes(total.max(256))?)
        };
        let free_list = (0..n_slots).rev().collect();
        Ok(Self {
            stride,
            n_slots,
            storage,
            owner: vec![None; n_slots],
            last_tick: vec![0; n_slots],
            promoted_step: vec![0; n_slots],
            slot_pending: vec![false; n_slots],
            free_list,
            clock_hand: 0,
        })
    }

    #[inline]
    fn slot_dptr(&self, slot: usize) -> u64 {
        self.storage.as_device_ptr() + (slot * self.stride) as u64
    }
}

pub struct Qwen4Vcache {
    pub n_layers: usize,
    pub n_expert: usize,
    pub full_resident: bool,
    pub opt_gpu_soa: bool,
    pub layouts: Vec<LayerExpertLayout>,
    layer_class: Vec<usize>,
    classes: Vec<SizeClassSlab>,
    slot_map: Vec<Vec<Option<usize>>>,
    pub d_g_tables: Vec<CudaBuffer>,
    pub d_u_tables: Vec<CudaBuffer>,
    pub d_d_tables: Vec<CudaBuffer>,
    h_tables_host: Vec<u64>,
    h_tables_pinned: [CudaPinnedBuffer; 2],
    table_events: [CudaEvent; 2],
    table_in_flight: [bool; 2],
    table_buf_idx: usize,
    table_dirty: Vec<bool>,
    pub dma_ring: PinnedDmaRing,
    pub pcie_auto: PcieAutoTracker,
    sketch: TinyLfuSketch,
    tick: u64,
    token_start_tick: u64,
    ema_step: u64,
    ema_score: Vec<f32>,
    fast_score: Vec<f32>,
    last_seen_step: Vec<u64>,
    last_decode_step: Vec<u64>,
    strp_floor: Vec<f32>,
    prefill_counts: Vec<u64>,
    swaps_per_layer: Vec<usize>,
    promote_layer_cursor: usize,
    prev_token_hit_cap: bool,
    cold_start: bool,
    in_prefill: bool,
    max_swaps_per_token: usize,
    auto_max_swaps: bool,
    swaps_this_token: usize,
    h2d_promotes_this_token: usize,
    pending_promotes: Vec<PendingPromote>,
    pending_warmup: Vec<PendingWarmup>,
    warmup_done_event: CudaEvent,
    warmup_in_flight: bool,
    pub expert_counts: Vec<u64>,
    pub resident_experts: usize,
    pub total_slots: usize,
    pub hits: u64,
    pub misses: u64,
    pub accesses: u64,
    pub swaps: u64,
    pub deterministic: bool,
}

impl Qwen4Vcache {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        moe_layers: &[LayerMoERef],
        vcache_budget_bytes: usize,
        full_resident_request: bool,
        opt_gpu_soa: bool,
        deterministic: bool,
    ) -> Result<Self, String> {
        Self::new_with_vmm(
            ctx,
            cfg,
            moe_layers,
            vcache_budget_bytes,
            full_resident_request,
            opt_gpu_soa,
            deterministic,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_vmm(
        ctx: &CudaContext,
        cfg: &Qwen4Config,
        moe_layers: &[LayerMoERef],
        vcache_budget_bytes: usize,
        full_resident_request: bool,
        opt_gpu_soa: bool,
        deterministic: bool,
        use_vmm: bool,
    ) -> Result<Self, String> {
        let n_layers = moe_layers.len();
        let n_expert = cfg.n_expert;
        let layouts: Vec<LayerExpertLayout> = moe_layers
            .iter()
            .map(|l| LayerExpertLayout::from_moe_ref(l, opt_gpu_soa))
            .collect();

        let r4_max_stride = moe_layers
            .iter()
            .filter_map(|l| {
                let gb = r4_matrix_bytes(l.gate_ty, cfg.n_ff_exp, cfg.n_embd)?;
                let ub = r4_matrix_bytes(l.up_ty, cfg.n_ff_exp, cfg.n_embd)?;
                let db = r4_matrix_bytes(l.down_ty, cfg.n_embd, cfg.n_ff_exp)?;
                Some(align256(gb) + align256(ub) + align256(db))
            })
            .max()
            .unwrap_or(0);
        let max_stride = layouts
            .iter()
            .map(|l| l.slot_stride)
            .max()
            .unwrap_or(4096)
            .max(r4_max_stride);
        let ring_cap_slots = if vcache_budget_bytes >= 512 * 1024 * 1024 {
            DEFAULT_DMA_RING_SLOTS
        } else {
            8
        };
        let dma_ring = PinnedDmaRing::alloc(ctx, max_stride, ring_cap_slots)?;

        let mut stride_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (il, lay) in layouts.iter().enumerate() {
            stride_groups.entry(lay.slot_stride).or_default().push(il);
        }

        let total_needed_all: usize = layouts
            .iter()
            .map(|l| l.slot_stride.saturating_mul(n_expert))
            .sum();
        let full_resident = full_resident_request && total_needed_all <= vcache_budget_bytes;

        let mut classes = Vec::with_capacity(stride_groups.len());
        let mut layer_class = vec![0usize; n_layers];
        let mut total_slots = 0usize;

        if full_resident {
            for (ci, (&stride, group_layers)) in stride_groups.iter().enumerate() {
                let n_slots = group_layers.len() * n_expert;
                classes.push(SizeClassSlab::alloc(ctx, stride, n_slots, false)?);
                total_slots += n_slots;
                for &il in group_layers {
                    layer_class[il] = ci;
                }
            }
        } else {
            let eff_budget = vcache_budget_bytes.saturating_sub(dma_ring.vram_bytes());
            let total_weight: f64 = stride_groups
                .iter()
                .map(|(&st, gl)| (st as f64) * (gl.len() as f64))
                .sum();
            let mut allocated_bytes = 0usize;
            for (ci, (&stride, group_layers)) in stride_groups.iter().enumerate() {
                let frac = if total_weight > 0.0 {
                    ((stride as f64) * (group_layers.len() as f64)) / total_weight
                } else {
                    0.0
                };
                let class_budget = ((eff_budget as f64) * frac) as usize;
                let max_slots = group_layers.len() * n_expert;
                let n_slots = if stride > 0 {
                    (class_budget / stride).min(max_slots)
                } else {
                    0
                };
                let remaining_slots = if stride > 0 {
                    eff_budget.saturating_sub(allocated_bytes) / stride
                } else {
                    0
                };
                let final_slots = n_slots.min(remaining_slots);
                allocated_bytes += final_slots * stride;
                classes.push(SizeClassSlab::alloc(ctx, stride, final_slots, use_vmm)?);
                total_slots += final_slots;
                for &il in group_layers {
                    layer_class[il] = ci;
                }
            }
        }

        let mut d_g_tables = Vec::with_capacity(n_layers);
        let mut d_u_tables = Vec::with_capacity(n_layers);
        let mut d_d_tables = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            d_g_tables.push(ctx.alloc_bytes(n_expert * 8)?);
            d_u_tables.push(ctx.alloc_bytes(n_expert * 8)?);
            d_d_tables.push(ctx.alloc_bytes(n_expert * 8)?);
        }

        let slot_map = vec![vec![None; n_expert]; n_layers];
        let total_experts = n_layers * n_expert;
        let total_table_u64 = total_experts.saturating_mul(3);
        let total_table_bytes = total_table_u64.saturating_mul(8).max(24);
        let mut h_tables_pinned_0 = ctx.alloc_pinned_bytes(total_table_bytes)?;
        let mut h_tables_pinned_1 = ctx.alloc_pinned_bytes(total_table_bytes)?;
        h_tables_pinned_0.as_mut_slice().fill(0);
        h_tables_pinned_1.as_mut_slice().fill(0);
        let table_ev_0 = ctx.new_event()?;
        let table_ev_1 = ctx.new_event()?;
        let warmup_done_event = ctx.new_event()?;
        Ok(Self {
            n_layers,
            n_expert,
            full_resident,
            opt_gpu_soa,
            layouts,
            layer_class,
            classes,
            slot_map,
            d_g_tables,
            d_u_tables,
            d_d_tables,
            h_tables_host: vec![0u64; total_table_u64],
            h_tables_pinned: [h_tables_pinned_0, h_tables_pinned_1],
            table_events: [table_ev_0, table_ev_1],
            table_in_flight: [false, false],
            table_buf_idx: 0,
            table_dirty: vec![true; n_layers],
            dma_ring,
            pcie_auto: PcieAutoTracker::default(),
            sketch: TinyLfuSketch::new(),
            tick: 0,
            token_start_tick: 0,
            ema_step: VICTIM_PROTECT_STEPS + 1,
            ema_score: vec![0.0f32; total_experts],
            fast_score: vec![0.0f32; total_experts],
            last_seen_step: vec![0u64; total_experts],
            last_decode_step: vec![0u64; total_experts],
            strp_floor: vec![0.0f32; total_experts],
            prefill_counts: vec![0u64; total_experts],
            swaps_per_layer: vec![0usize; n_layers],
            promote_layer_cursor: 0,
            prev_token_hit_cap: false,
            cold_start: true,
            in_prefill: false,
            max_swaps_per_token: adaptive_max_swaps_for_coverage(total_slots, total_experts),
            auto_max_swaps: true,
            swaps_this_token: 0,
            h2d_promotes_this_token: 0,
            pending_promotes: Vec::new(),
            pending_warmup: Vec::new(),
            warmup_done_event,
            warmup_in_flight: false,
            expert_counts: vec![0u64; total_experts],
            resident_experts: 0,
            total_slots,
            hits: 0,
            misses: 0,
            accesses: 0,
            swaps: 0,
            deterministic,
        })
    }

    pub fn set_max_swaps_per_token(&mut self, max_swaps: usize) {
        self.max_swaps_per_token = max_swaps;
        self.auto_max_swaps = max_swaps == DEFAULT_VCACHE_MAX_SWAPS;
    }

    pub fn set_max_swaps_override(&mut self, max_swaps: Option<usize>) {
        match max_swaps {
            Some(v) => {
                self.max_swaps_per_token = v;
                self.auto_max_swaps = false;
            }
            None => {
                self.max_swaps_per_token = DEFAULT_VCACHE_MAX_SWAPS;
                self.auto_max_swaps = true;
            }
        }
    }

    #[inline]
    pub fn effective_max_swaps_per_token(&self) -> usize {
        if self.full_resident || self.deterministic {
            return 0;
        }
        if self.auto_max_swaps {
            adaptive_max_swaps_for_coverage(self.total_slots, self.n_layers * self.n_expert)
        } else {
            self.max_swaps_per_token
        }
    }

    #[inline]
    pub fn has_pending_promotes(&self) -> bool {
        !self.pending_promotes.is_empty() || self.warmup_in_flight
    }

    #[inline]
    pub fn can_promote_this_token(&self) -> bool {
        if self.warmup_in_flight {
            return false;
        }
        let cap = self.effective_max_swaps_per_token();
        cap > 0 && self.swaps_this_token < cap
    }

    #[inline]
    pub fn can_h2d_promote_this_token(&self) -> bool {
        if self.warmup_in_flight {
            return false;
        }
        let cap = self.effective_max_swaps_per_token();
        cap > 0
            && self.swaps_this_token < cap
            && self.h2d_promotes_this_token < cap.min(self.dma_ring.n_slots())
    }

    pub fn begin_prefill_histogram(&mut self) {
        self.prefill_counts.fill(0);
        self.in_prefill = true;
    }

    #[inline]
    pub fn record_prefill_expert_hits(&mut self, il: usize, eid: usize, hits: u64) {
        self.in_prefill = true;
        if il < self.n_layers && eid < self.n_expert {
            let idx = il * self.n_expert + eid;
            self.prefill_counts[idx] = self.prefill_counts[idx].saturating_add(hits);
            if hits > 0 && idx < self.ema_score.len() {
                let w = ((hits as f32).ln_1p() * 1.5).min(24.0);
                let cur_l = self.decayed_ema(idx);
                let cur_f = self.decayed_fast_ema(idx);
                self.ema_score[idx] = (cur_l + w).min(256.0);
                self.fast_score[idx] = (cur_f + w.min(8.0)).min(64.0);
                self.last_seen_step[idx] = self.ema_step;
                let key = ((il as u64) << 32) | (eid as u64);
                let sk_w = (hits.ilog2() as u16).clamp(1, 8);
                self.sketch.add_weight(key, sk_w);
            }
        }
    }

    #[inline]
    pub fn prefill_histogram(&self) -> &[u64] {
        &self.prefill_counts
    }

    pub fn begin_token(&mut self) -> Result<usize, String> {
        self.in_prefill = false;
        let cap = self.effective_max_swaps_per_token();
        self.prev_token_hit_cap = cap > 0 && self.swaps_this_token >= cap;
        if self.prev_token_hit_cap && self.n_layers > 0 {
            let step = (self.n_layers / 4).max(1);
            self.promote_layer_cursor = (self.promote_layer_cursor + step) % self.n_layers;
        }
        self.ema_step = self.ema_step.wrapping_add(1);
        self.swaps_this_token = 0;
        self.h2d_promotes_this_token = 0;
        self.swaps_per_layer.fill(0);
        self.token_start_tick = self.tick;
        self.poll_completions()
    }

    #[inline]
    fn layer_promote_allowed(&self, il: usize) -> bool {
        if il >= self.n_layers {
            return false;
        }
        let cap = self.effective_max_swaps_per_token();
        let per_layer_cap = (cap / 12).max(2);
        if self.swaps_per_layer[il] >= per_layer_cap {
            return false;
        }
        if self.prev_token_hit_cap && self.n_layers >= 4 {
            let dist = (il + self.n_layers - self.promote_layer_cursor) % self.n_layers;
            if dist >= self.n_layers / 2 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn set_table_entry(&mut self, il: usize, eid: usize, ptrs: Option<ExpertSlotPtrs>) {
        let base = il * 3 * self.n_expert;
        let (gp, up, dp) = match ptrs {
            Some(p) => (p.gate_ptr, p.up_ptr, p.down_ptr),
            None => (0u64, 0u64, 0u64),
        };
        self.h_tables_host[base + eid] = gp;
        self.h_tables_host[base + self.n_expert + eid] = up;
        self.h_tables_host[base + 2 * self.n_expert + eid] = dp;
        self.table_dirty[il] = true;
    }

    pub fn sync_device_tables(&mut self, stream: &CudaStream) -> Result<(), String> {
        let layer_bytes = self.n_expert * 8;
        if layer_bytes == 0 || !self.table_dirty.iter().any(|&d| d) {
            return Ok(());
        }
        let bi = self.table_buf_idx;
        if self.table_in_flight[bi] {
            self.table_events[bi].synchronize()?;
            self.table_in_flight[bi] = false;
        }
        let layer_u64 = 3 * self.n_expert;
        let layer_chunk_bytes = layer_u64 * 8;
        let dst_base = self.h_tables_pinned[bi].as_mut_ptr();
        for il in 0..self.n_layers {
            if self.table_dirty[il] {
                let src_off_u64 = il * layer_u64;
                let dst_off = il * layer_chunk_bytes;
                // SAFETY: h_tables_pinned[bi] holds n_layers * layer_chunk_bytes pinned host bytes.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        self.h_tables_host.as_ptr().add(src_off_u64) as *const u8,
                        dst_base.add(dst_off),
                        layer_chunk_bytes,
                    );
                }
                let base_ptr = self.h_tables_pinned[bi].as_ptr();
                // SAFETY: dst_off + 3 * layer_bytes <= h_tables_pinned[bi].bytes().
                let (gp, up, dp) = unsafe {
                    (
                        base_ptr.add(dst_off),
                        base_ptr.add(dst_off + layer_bytes),
                        base_ptr.add(dst_off + 2 * layer_bytes),
                    )
                };
                self.d_g_tables[il].upload_at_async_raw(0, gp, layer_bytes, stream)?;
                self.d_u_tables[il].upload_at_async_raw(0, up, layer_bytes, stream)?;
                self.d_d_tables[il].upload_at_async_raw(0, dp, layer_bytes, stream)?;
                self.table_dirty[il] = false;
            }
        }
        self.table_events[bi].record(stream)?;
        self.table_in_flight[bi] = true;
        self.table_buf_idx = bi ^ 1;
        Ok(())
    }

    pub fn shrink_for_kv(
        &mut self,
        needed_chunks: usize,
        stream: &CudaStream,
    ) -> Result<Vec<CudaVmmChunk>, String> {
        if needed_chunks == 0 || self.full_resident {
            return Ok(Vec::new());
        }
        self.flush_pending_promotes()?;
        stream.synchronize()?;
        let mut out = Vec::with_capacity(needed_chunks);
        const MIN_SLOTS_FLOOR: usize = 256;
        while out.len() < needed_chunks {
            let best_ci = self
                .classes
                .iter()
                .enumerate()
                .filter_map(|(ci, c)| {
                    if let SlabStorage::Vmm(ref v) = c.storage {
                        let gran = v.granularity();
                        let min_chunks = (MIN_SLOTS_FLOOR * c.stride).div_ceil(gran).max(1);
                        if v.mapped_chunks() > min_chunks {
                            return Some((ci, v.mapped_chunks()));
                        }
                    }
                    None
                })
                .max_by_key(|&(_, mc)| mc)
                .map(|(ci, _)| ci);
            let Some(ci) = best_ci else {
                break;
            };
            let stride = self.classes[ci].stride;
            let new_mapped_bytes = {
                let SlabStorage::Vmm(ref mut v) = self.classes[ci].storage else {
                    break;
                };
                let Some(chunk) = v.unmap_pop()? else {
                    break;
                };
                out.push(chunk);
                v.mapped_bytes()
            };
            let new_n_slots = new_mapped_bytes / stride;
            let old_n_slots = self.classes[ci].n_slots;
            if new_n_slots < old_n_slots {
                for s in new_n_slots..old_n_slots {
                    if let Some((vil, veid)) = self.classes[ci].owner[s].take() {
                        self.slot_map[vil][veid] = None;
                        self.set_table_entry(vil, veid, None);
                        self.resident_experts = self.resident_experts.saturating_sub(1);
                    }
                }
                self.classes[ci].n_slots = new_n_slots;
                self.classes[ci].owner.truncate(new_n_slots);
                self.classes[ci].last_tick.truncate(new_n_slots);
                self.classes[ci].promoted_step.truncate(new_n_slots);
                self.classes[ci].slot_pending.truncate(new_n_slots);
                self.classes[ci].free_list.retain(|&s| s < new_n_slots);
                if self.classes[ci].clock_hand >= new_n_slots.max(1) {
                    self.classes[ci].clock_hand = 0;
                }
                self.total_slots = self.total_slots.saturating_sub(old_n_slots - new_n_slots);
            }
        }
        self.sync_device_tables(stream)?;
        Ok(out)
    }

    pub fn available_vmm_shrink_chunks(&self) -> usize {
        if self.full_resident {
            return 0;
        }
        const MIN_SLOTS_FLOOR: usize = 256;
        self.classes
            .iter()
            .map(|c| {
                if let SlabStorage::Vmm(ref v) = c.storage {
                    let gran = v.granularity();
                    let min_chunks = (MIN_SLOTS_FLOOR * c.stride).div_ceil(gran).max(1);
                    v.mapped_chunks().saturating_sub(min_chunks)
                } else {
                    0
                }
            })
            .sum()
    }

    pub fn regrow_from_kv(
        &mut self,
        mut chunks: Vec<CudaVmmChunk>,
        stream: &CudaStream,
    ) -> Result<usize, String> {
        if chunks.is_empty() || self.full_resident {
            return Ok(0);
        }
        let mut regained_slots = 0usize;
        while let Some(chunk) = chunks.pop() {
            let best_ci = self
                .classes
                .iter()
                .enumerate()
                .filter_map(|(ci, c)| {
                    if let SlabStorage::Vmm(ref v) = c.storage {
                        let gap = v.capacity_chunks().saturating_sub(v.mapped_chunks());
                        if gap > 0 && v.granularity() == chunk.bytes() {
                            return Some((ci, gap));
                        }
                    }
                    None
                })
                .max_by_key(|&(_, gap)| gap)
                .map(|(ci, _)| ci);
            let Some(ci) = best_ci else {
                drop(chunk);
                continue;
            };
            let stride = self.classes[ci].stride;
            let new_mapped_bytes = {
                let SlabStorage::Vmm(ref mut v) = self.classes[ci].storage else {
                    drop(chunk);
                    continue;
                };
                if let Err((_c, e)) = v.map_chunk(chunk) {
                    return Err(e);
                }
                v.mapped_bytes()
            };
            let new_n_slots = new_mapped_bytes / stride;
            let old_n_slots = self.classes[ci].n_slots;
            if new_n_slots > old_n_slots {
                let add = new_n_slots - old_n_slots;
                self.classes[ci].n_slots = new_n_slots;
                self.classes[ci].owner.resize(new_n_slots, None);
                self.classes[ci].last_tick.resize(new_n_slots, 0);
                self.classes[ci].promoted_step.resize(new_n_slots, 0);
                self.classes[ci].slot_pending.resize(new_n_slots, false);
                for s in (old_n_slots..new_n_slots).rev() {
                    self.classes[ci].free_list.push(s);
                }
                self.total_slots = self.total_slots.saturating_add(add);
                regained_slots = regained_slots.saturating_add(add);
            }
        }
        if regained_slots > 0 {
            self.sync_device_tables(stream)?;
        }
        Ok(regained_slots)
    }

    pub fn poll_completions(&mut self) -> Result<usize, String> {
        let mut published = 0usize;
        if self.warmup_in_flight && self.warmup_done_event.query()? {
            self.warmup_in_flight = false;
            for si in 0..self.dma_ring.n_slots() {
                let _ = self.dma_ring.poll_slot_ready(si)?;
            }
            let warmups = core::mem::take(&mut self.pending_warmup);
            for w in warmups {
                self.tick = self.tick.wrapping_add(1);
                self.classes[w.ci].slot_pending[w.slot] = false;
                self.slot_map[w.il][w.eid] = Some(w.slot);
                self.classes[w.ci].last_tick[w.slot] = self.tick;
                let lay = self.layouts[w.il];
                let base = self.classes[w.ci].slot_dptr(w.slot);
                self.set_table_entry(
                    w.il,
                    w.eid,
                    Some(ExpertSlotPtrs {
                        gate_ptr: base,
                        up_ptr: base + lay.up_off as u64,
                        down_ptr: base + lay.down_off as u64,
                    }),
                );
                published += 1;
            }
        }
        if self.pending_promotes.is_empty() {
            return Ok(published);
        }
        let mut keep = Vec::with_capacity(self.pending_promotes.len());
        let pending = core::mem::take(&mut self.pending_promotes);
        for p in pending {
            if self.dma_ring.poll_slot_ready(p.ring_si)? {
                self.tick = self.tick.wrapping_add(1);
                self.classes[p.ci].slot_pending[p.slot] = false;
                self.slot_map[p.il][p.eid] = Some(p.slot);
                self.classes[p.ci].last_tick[p.slot] = self.tick;
                let lay = self.layouts[p.il];
                let base = self.classes[p.ci].slot_dptr(p.slot);
                self.set_table_entry(
                    p.il,
                    p.eid,
                    Some(ExpertSlotPtrs {
                        gate_ptr: base,
                        up_ptr: base + lay.up_off as u64,
                        down_ptr: base + lay.down_off as u64,
                    }),
                );
                published += 1;
            } else {
                keep.push(p);
            }
        }
        self.pending_promotes = keep;
        Ok(published)
    }

    pub fn flush_pending_promotes(&mut self) -> Result<(), String> {
        if self.warmup_in_flight {
            self.warmup_done_event.synchronize()?;
            self.warmup_in_flight = false;
            for si in 0..self.dma_ring.n_slots() {
                let _ = self.dma_ring.poll_slot_ready(si)?;
            }
            let warmups = core::mem::take(&mut self.pending_warmup);
            for w in warmups {
                self.classes[w.ci].slot_pending[w.slot] = false;
                self.slot_map[w.il][w.eid] = Some(w.slot);
                self.classes[w.ci].last_tick[w.slot] = self.tick;
                let lay = self.layouts[w.il];
                let base = self.classes[w.ci].slot_dptr(w.slot);
                self.set_table_entry(
                    w.il,
                    w.eid,
                    Some(ExpertSlotPtrs {
                        gate_ptr: base,
                        up_ptr: base + lay.up_off as u64,
                        down_ptr: base + lay.down_off as u64,
                    }),
                );
            }
        }
        if self.pending_promotes.is_empty() {
            return Ok(());
        }
        let pending = core::mem::take(&mut self.pending_promotes);
        for p in pending {
            self.dma_ring.sync_slot_host(p.ring_si)?;
            self.classes[p.ci].slot_pending[p.slot] = false;
            self.slot_map[p.il][p.eid] = Some(p.slot);
            self.classes[p.ci].last_tick[p.slot] = self.tick;
            let lay = self.layouts[p.il];
            let base = self.classes[p.ci].slot_dptr(p.slot);
            self.set_table_entry(
                p.il,
                p.eid,
                Some(ExpertSlotPtrs {
                    gate_ptr: base,
                    up_ptr: base + lay.up_off as u64,
                    down_ptr: base + lay.down_off as u64,
                }),
            );
        }
        Ok(())
    }

    #[inline]
    fn decayed_ema(&self, idx: usize) -> f32 {
        let dt = self.ema_step.saturating_sub(self.last_seen_step[idx]).min(1024) as i32;
        if dt == 0 {
            self.ema_score[idx]
        } else {
            self.ema_score[idx] * EMA_DECAY_PER_TOKEN.powi(dt)
        }
    }

    #[inline]
    fn decayed_fast_ema(&self, idx: usize) -> f32 {
        let dt = self.ema_step.saturating_sub(self.last_seen_step[idx]).min(256) as i32;
        if dt == 0 {
            self.fast_score[idx]
        } else {
            self.fast_score[idx] * FAST_EMA_DECAY_PER_TOKEN.powi(dt)
        }
    }

    #[inline]
    fn decayed_strp_floor(&self, idx: usize) -> f32 {
        let base = self.strp_floor[idx];
        if base <= 0.0 {
            return 0.0;
        }
        let elapsed = self
            .ema_step
            .saturating_sub(VICTIM_PROTECT_STEPS + 1)
            .min(1024) as i32;
        if elapsed == 0 {
            base
        } else {
            base * STRP_FLOOR_DECAY_PER_TOKEN.powi(elapsed)
        }
    }

    #[inline]
    fn expert_hotness(&self, il: usize, eid: usize) -> f32 {
        let idx = il * self.n_expert + eid;
        let ema = self.decayed_ema(idx).max(self.decayed_strp_floor(idx));
        let fast = self.decayed_fast_ema(idx);
        let key = ((il as u64) << 32) | (eid as u64);
        ema + FAST_EMA_WEIGHT * fast + 0.125f32 * (self.sketch.estimate(key) as f32)
    }

    pub fn preload_and_repack<F>(
        &mut self,
        ctx: &CudaContext,
        moe_layers: &[LayerMoERef],
        profile_counts: Option<&[u64]>,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
        mut repack_fn: F,
    ) -> Result<(), String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
    {
        if let Some(store) = r4 {
            let _ = store.register_cuda_host(ctx);
        }
        if self.full_resident {
            for il in 0..self.n_layers {
                for eid in 0..self.n_expert {
                    let ptrs = self.insert_into_free_slot(il, eid, &moe_layers[il], r4, stream)?;
                    repack_fn(il, ptrs, &self.layouts[il], stream)?;
                }
            }
            self.sync_device_tables(stream)?;
            stream.synchronize()?;
            self.dma_ring.clear_all_in_flight();
            return Ok(());
        }

        let mut ranked: Vec<(u64, usize, usize)> = Vec::new();
        for il in 0..self.n_layers {
            for eid in 0..self.n_expert {
                let score = profile_counts
                    .filter(|p| p.len() == self.n_layers * self.n_expert)
                    .map(|p| p[il * self.n_expert + eid])
                    .unwrap_or((self.n_expert - eid) as u64);
                ranked.push((score, il, eid));
            }
        }
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

        let mut loaded_rank = 0usize;
        let denom = self.total_slots.max(1);
        for &(score, il, eid) in &ranked {
            let ci = self.layer_class[il];
            if self.classes[ci].free_list.is_empty() {
                continue;
            }
            let ptrs = self.insert_into_free_slot(il, eid, &moe_layers[il], r4, stream)?;
            repack_fn(il, ptrs, &self.layouts[il], stream)?;
            let idx = il * self.n_expert + eid;
            if profile_counts.is_some() && score > 0 {
                let key = ((il as u64) << 32) | (eid as u64);
                let (floor, init_ema, seed_cnt) = if loaded_rank * 4 < denom {
                    (4.0f32, 6.0f32, 12usize)
                } else if loaded_rank * 4 < denom * 3 {
                    (2.0f32, 3.5f32, 6usize)
                } else {
                    (0.75f32, 1.5f32, 3usize)
                };
                self.strp_floor[idx] = floor;
                self.ema_score[idx] = init_ema;
                self.fast_score[idx] = init_ema * 0.5;
                self.last_seen_step[idx] = self.ema_step;
                self.sketch.add_weight(key, seed_cnt as u16);
            } else {
                self.ema_score[idx] = 0.0;
                self.fast_score[idx] = 0.0;
                self.last_seen_step[idx] = 0;
            }
            loaded_rank += 1;
        }
        self.cold_start = profile_counts.is_none();
        self.sync_device_tables(stream)?;
        stream.synchronize()?;
        self.dma_ring.clear_all_in_flight();
        let _ = ctx;
        Ok(())
    }

    fn insert_into_free_slot(
        &mut self,
        il: usize,
        eid: usize,
        lyr: &LayerMoERef,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
    ) -> Result<ExpertSlotPtrs, String> {
        let ci = self.layer_class[il];
        let slot = self.classes[ci]
            .free_list
            .pop()
            .ok_or_else(|| format!("no free vcache slot in class {ci}"))?;
        let lay = self.layouts[il];
        let base = self.classes[ci].slot_dptr(slot);
        let _ = self.dma_ring.upload_pinned_to_dptr(
            il,
            lyr,
            &lay,
            eid,
            r4,
            base,
            stream,
        )?;
        self.tick = self.tick.wrapping_add(1);
        self.classes[ci].owner[slot] = Some((il, eid));
        self.classes[ci].last_tick[slot] = self.tick;
        self.slot_map[il][eid] = Some(slot);
        self.resident_experts += 1;
        let ptrs = ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        };
        self.set_table_entry(il, eid, Some(ptrs));
        Ok(ptrs)
    }

    #[inline]
    pub fn lookup(&mut self, il: usize, eid: usize) -> Option<ExpertSlotPtrs> {
        self.accesses += 1;
        let idx = il * self.n_expert + eid;
        if idx < self.expert_counts.len() {
            self.expert_counts[idx] = self.expert_counts[idx].saturating_add(1);
            if !self.in_prefill {
                let cur = self.decayed_ema(idx);
                let cur_f = self.decayed_fast_ema(idx);
                self.ema_score[idx] = (cur + 1.0).min(256.0);
                self.fast_score[idx] = (cur_f + 1.0).min(64.0);
                self.last_seen_step[idx] = self.ema_step;
                self.last_decode_step[idx] = self.ema_step;
            }
        }
        if !self.in_prefill {
            let key = ((il as u64) << 32) | (eid as u64);
            self.sketch.increment(key);
        }
        if let Some(slot) = self.slot_map[il][eid] {
            self.hits += 1;
            self.tick = self.tick.wrapping_add(1);
            let ci = self.layer_class[il];
            self.classes[ci].last_tick[slot] = self.tick;
            let lay = self.layouts[il];
            let base = self.classes[ci].slot_dptr(slot);
            Some(ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + lay.up_off as u64,
                down_ptr: base + lay.down_off as u64,
            })
        } else {
            self.misses += 1;
            None
        }
    }

    #[inline]
    pub fn peek(&self, il: usize, eid: usize) -> Option<ExpertSlotPtrs> {
        let slot = self.slot_map[il][eid]?;
        let ci = self.layer_class[il];
        let lay = self.layouts[il];
        let base = self.classes[ci].slot_dptr(slot);
        Some(ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        })
    }

    fn select_promote_slot(
        &mut self,
        il: usize,
        eid: usize,
        min_score: f32,
        hyst_same: f32,
        hyst_cross: f32,
    ) -> Option<(usize, usize, bool)> {
        let ci = self.layer_class[il];
        let n_slots = self.classes[ci].n_slots;
        if n_slots == 0 {
            return None;
        }
        if let Some(&slot) = self.classes[ci].free_list.last() {
            return Some((ci, slot, true));
        }
        let cand_score = self.expert_hotness(il, eid);
        if cand_score < min_score {
            return None;
        }
        let sample_k = n_slots.min(64);
        let mut best_vic: Option<(usize, f32, u64, bool)> = None;
        for _ in 0..sample_k {
            let s = self.classes[ci].clock_hand;
            self.classes[ci].clock_hand = (s + 1) % n_slots;
            if self.classes[ci].slot_pending[s]
                || self.classes[ci].last_tick[s] > self.token_start_tick
            {
                continue;
            }
            if let Some((vil, veid)) = self.classes[ci].owner[s] {
                let vidx = vil * self.n_expert + veid;
                if self.ema_step.saturating_sub(self.classes[ci].promoted_step[s])
                    <= VICTIM_PROTECT_STEPS
                    || self.ema_step.saturating_sub(self.last_decode_step[vidx])
                        <= DECODE_HIT_PROTECT_STEPS
                {
                    continue;
                }
                let vscore = self.expert_hotness(vil, veid);
                let vtick = self.classes[ci].last_tick[s];
                let same = vil == il;
                let better = match best_vic {
                    None => true,
                    Some((_, bs, bt, _)) => vscore < bs || (vscore == bs && vtick < bt),
                };
                if better {
                    best_vic = Some((s, vscore, vtick, same));
                }
            }
        }
        let (vic_slot, vic_score, _, same_layer) = best_vic?;
        let hyst = if same_layer { hyst_same } else { hyst_cross };
        if cand_score <= (vic_score * hyst).max(min_score) {
            return None;
        }
        Some((ci, vic_slot, false))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maybe_promote<F>(
        &mut self,
        il: usize,
        eid: usize,
        lyr: &LayerMoERef,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
        mut repack_fn: F,
    ) -> Result<bool, String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
    {
        if !self.can_h2d_promote_this_token()
            || !self.layer_promote_allowed(il)
            || self.slot_map[il][eid].is_some()
        {
            return Ok(false);
        }
        if self
            .pending_promotes
            .iter()
            .any(|p| p.il == il && p.eid == eid)
        {
            return Ok(false);
        }
        let Some((ci, slot, was_free)) =
            self.select_promote_slot(il, eid, PROMOTE_MIN_SCORE, 1.20, 1.30)
        else {
            return Ok(false);
        };
        let lay = self.layouts[il];
        let base = self.classes[ci].slot_dptr(slot);
        let Some(ring_si) = self.dma_ring.try_upload_pinned_to_dptr(
            il,
            lyr,
            &lay,
            eid,
            r4,
            base,
            stream,
        )?
        else {
            return Ok(false);
        };
        if was_free {
            let _ = self.classes[ci].free_list.pop();
            self.resident_experts += 1;
        } else if let Some((vil, veid)) = self.classes[ci].owner[slot] {
            self.slot_map[vil][veid] = None;
            self.set_table_entry(vil, veid, None);
        }
        self.tick = self.tick.wrapping_add(1);
        self.classes[ci].owner[slot] = Some((il, eid));
        self.classes[ci].last_tick[slot] = self.tick;
        self.classes[ci].promoted_step[slot] = self.ema_step;
        self.classes[ci].slot_pending[slot] = true;
        let ptrs = ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        };
        repack_fn(il, ptrs, &lay, stream)?;
        self.dma_ring.mark_ring_slot_done(ring_si, stream)?;
        self.pending_promotes.push(PendingPromote {
            ring_si,
            ci,
            slot,
            il,
            eid,
        });
        self.swaps += 1;
        self.swaps_this_token += 1;
        self.h2d_promotes_this_token += 1;
        self.swaps_per_layer[il] += 1;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maybe_promote_r4<F, G>(
        &mut self,
        il: usize,
        eid: usize,
        lyr: &LayerMoERef,
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
        mut repack_raw_fn: F,
        mut repack_r4_fn: G,
    ) -> Result<bool, String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
        G: FnMut(
            usize,
            ExpertSlotPtrs,
            ExpertSlotPtrs,
            &LayerExpertLayout,
            &CudaStream,
        ) -> Result<(), String>,
    {
        if !self.can_h2d_promote_this_token()
            || !self.layer_promote_allowed(il)
            || self.slot_map[il][eid].is_some()
        {
            return Ok(false);
        }
        if self
            .pending_promotes
            .iter()
            .any(|p| p.il == il && p.eid == eid)
        {
            return Ok(false);
        }
        let Some((ci, slot, was_free)) =
            self.select_promote_slot(il, eid, PROMOTE_MIN_SCORE, 1.20, 1.30)
        else {
            return Ok(false);
        };
        let lay = self.layouts[il];
        let base = self.classes[ci].slot_dptr(slot);
        let dst_ptrs = ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        };
        let r4_pinned_ready = lay.gu_soa16
            && lay.down_soa16
            && r4.is_some_and(|st| st.expert_r4_ptrs(il, eid).is_some_and(|s| s.pinned));
        let (ring_si, src_r4_opt) = if r4_pinned_ready {
            let store = r4.unwrap();
            let Some((si, src_r4)) = self.dma_ring.try_stage_expert_direct_r4(il, eid, store, stream)?
            else {
                return Ok(false);
            };
            (si, Some(src_r4))
        } else {
            let Some(si) = self.dma_ring.try_upload_pinned_to_dptr(
                il,
                lyr,
                &lay,
                eid,
                r4,
                base,
                stream,
            )?
            else {
                return Ok(false);
            };
            (si, None)
        };
        if was_free {
            let _ = self.classes[ci].free_list.pop();
            self.resident_experts += 1;
        } else if let Some((vil, veid)) = self.classes[ci].owner[slot] {
            self.slot_map[vil][veid] = None;
            self.set_table_entry(vil, veid, None);
        }
        self.tick = self.tick.wrapping_add(1);
        self.classes[ci].owner[slot] = Some((il, eid));
        self.classes[ci].last_tick[slot] = self.tick;
        self.classes[ci].promoted_step[slot] = self.ema_step;
        self.classes[ci].slot_pending[slot] = true;
        if let Some(src_r4) = src_r4_opt {
            repack_r4_fn(il, src_r4, dst_ptrs, &lay, stream)?;
        } else {
            repack_raw_fn(il, dst_ptrs, &lay, stream)?;
        }
        self.dma_ring.mark_ring_slot_done(ring_si, stream)?;
        self.pending_promotes.push(PendingPromote {
            ring_si,
            ci,
            slot,
            il,
            eid,
        });
        self.swaps += 1;
        self.swaps_this_token += 1;
        self.h2d_promotes_this_token += 1;
        self.swaps_per_layer[il] += 1;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maybe_admit_from_ring_d2d<F>(
        &mut self,
        il: usize,
        eid: usize,
        src_dev_ptr: u64,
        stream: &CudaStream,
        mut repack_fn: F,
    ) -> Result<bool, String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
    {
        if !self.can_promote_this_token()
            || !self.layer_promote_allowed(il)
            || self.slot_map[il][eid].is_some()
        {
            return Ok(false);
        }
        if self
            .pending_promotes
            .iter()
            .any(|p| p.il == il && p.eid == eid)
        {
            return Ok(false);
        }
        let Some((ci, target_slot, was_free)) =
            self.select_promote_slot(il, eid, D2D_ADMIT_MIN_SCORE, 1.12, 1.20)
        else {
            return Ok(false);
        };
        let lay = self.layouts[il];
        if was_free {
            let _ = self.classes[ci].free_list.pop();
            self.resident_experts += 1;
        } else if let Some((vil, veid)) = self.classes[ci].owner[target_slot] {
            self.slot_map[vil][veid] = None;
            self.set_table_entry(vil, veid, None);
        }
        let base = self.classes[ci].slot_dptr(target_slot);
        // SAFETY: base and src_dev_ptr point to valid disjoint device allocations of >= lay.slot_stride bytes.
        unsafe {
            stream.copy_dtod_raw_async(base, src_dev_ptr, lay.slot_stride)?;
        }
        self.tick = self.tick.wrapping_add(1);
        self.classes[ci].owner[target_slot] = Some((il, eid));
        self.classes[ci].last_tick[target_slot] = self.tick;
        self.classes[ci].promoted_step[target_slot] = self.ema_step;
        self.classes[ci].slot_pending[target_slot] = false;
        self.slot_map[il][eid] = Some(target_slot);
        let ptrs = ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        };
        repack_fn(il, ptrs, &lay, stream)?;
        self.set_table_entry(il, eid, Some(ptrs));
        self.swaps += 1;
        self.swaps_this_token += 1;
        self.swaps_per_layer[il] += 1;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn maybe_admit_from_ring_r4<G>(
        &mut self,
        il: usize,
        eid: usize,
        src_r4_ptrs: ExpertSlotPtrs,
        stream: &CudaStream,
        mut repack_r4_fn: G,
    ) -> Result<bool, String>
    where
        G: FnMut(
            usize,
            ExpertSlotPtrs,
            ExpertSlotPtrs,
            &LayerExpertLayout,
            &CudaStream,
        ) -> Result<(), String>,
    {
        if !self.can_promote_this_token()
            || !self.layer_promote_allowed(il)
            || self.slot_map[il][eid].is_some()
        {
            return Ok(false);
        }
        let lay = self.layouts[il];
        if !lay.gu_soa16 || !lay.down_soa16 {
            return Ok(false);
        }
        if self
            .pending_promotes
            .iter()
            .any(|p| p.il == il && p.eid == eid)
        {
            return Ok(false);
        }
        let Some((ci, target_slot, was_free)) =
            self.select_promote_slot(il, eid, D2D_ADMIT_MIN_SCORE, 1.12, 1.20)
        else {
            return Ok(false);
        };
        if was_free {
            let _ = self.classes[ci].free_list.pop();
            self.resident_experts += 1;
        } else if let Some((vil, veid)) = self.classes[ci].owner[target_slot] {
            self.slot_map[vil][veid] = None;
            self.set_table_entry(vil, veid, None);
        }
        let base = self.classes[ci].slot_dptr(target_slot);
        let dst_ptrs = ExpertSlotPtrs {
            gate_ptr: base,
            up_ptr: base + lay.up_off as u64,
            down_ptr: base + lay.down_off as u64,
        };
        repack_r4_fn(il, src_r4_ptrs, dst_ptrs, &lay, stream)?;
        self.tick = self.tick.wrapping_add(1);
        self.classes[ci].owner[target_slot] = Some((il, eid));
        self.classes[ci].last_tick[target_slot] = self.tick;
        self.classes[ci].promoted_step[target_slot] = self.ema_step;
        self.classes[ci].slot_pending[target_slot] = false;
        self.slot_map[il][eid] = Some(target_slot);
        self.set_table_entry(il, eid, Some(dst_ptrs));
        self.swaps += 1;
        self.swaps_this_token += 1;
        self.swaps_per_layer[il] += 1;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote_prefill_hot_experts<F, G>(
        &mut self,
        prompt_counts: &[u64],
        moe_layers: &[LayerMoERef],
        r4: Option<&R4ExpertStore>,
        max_promote: usize,
        min_hits: u64,
        stream: &CudaStream,
        mut repack_raw_fn: F,
        mut repack_r4_fn: G,
    ) -> Result<usize, String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
        G: FnMut(
            usize,
            ExpertSlotPtrs,
            ExpertSlotPtrs,
            &LayerExpertLayout,
            &CudaStream,
        ) -> Result<(), String>,
    {
        if self.full_resident
            || self.deterministic
            || max_promote == 0
            || prompt_counts.len() != self.n_layers * self.n_expert
            || moe_layers.len() < self.n_layers
        {
            return Ok(0);
        }
        self.flush_pending_promotes()?;
        let cands = plan_prefill_hot_promotions(
            self.n_layers,
            self.n_expert,
            prompt_counts,
            |il, eid| self.slot_map[il][eid].is_some(),
            max_promote,
            min_hits,
        );
        if cands.is_empty() {
            return Ok(0);
        }
        let start_tick = self.tick;
        let mut promoted = 0usize;
        for cand in cands {
            if self.slot_map[cand.il][cand.eid].is_some() {
                continue;
            }
            let ci = self.layer_class[cand.il];
            let n_slots = self.classes[ci].n_slots;
            if n_slots == 0 {
                continue;
            }
            let (target_slot, was_free) = if let Some(&slot) = self.classes[ci].free_list.last() {
                (slot, true)
            } else {
                let sample_k = n_slots.min(128);
                let mut best_vic: Option<(usize, u64, f32, u64)> = None;
                for _ in 0..sample_k {
                    let s = self.classes[ci].clock_hand;
                    self.classes[ci].clock_hand = (s + 1) % n_slots;
                    if self.classes[ci].slot_pending[s]
                        || self.classes[ci].last_tick[s] > start_tick
                    {
                        continue;
                    }
                    if let Some((vil, veid)) = self.classes[ci].owner[s] {
                        let v_hits = prompt_counts[vil * self.n_expert + veid];
                        if v_hits >= cand.hits {
                            continue;
                        }
                        let v_hot = self.expert_hotness(vil, veid);
                        let v_tick = self.classes[ci].last_tick[s];
                        let better = match best_vic {
                            None => true,
                            Some((_, bh, bs, bt)) => {
                                v_hits < bh
                                    || (v_hits == bh && (v_hot < bs || (v_hot == bs && v_tick < bt)))
                            }
                        };
                        if better {
                            best_vic = Some((s, v_hits, v_hot, v_tick));
                        }
                    }
                }
                let Some((vic_slot, _, _, _)) = best_vic else {
                    continue;
                };
                (vic_slot, false)
            };

            let lay = self.layouts[cand.il];
            let base = self.classes[ci].slot_dptr(target_slot);
            let dst_ptrs = ExpertSlotPtrs {
                gate_ptr: base,
                up_ptr: base + lay.up_off as u64,
                down_ptr: base + lay.down_off as u64,
            };
            let mut used_r4 = false;
            if lay.gu_soa16 && lay.down_soa16 {
                if let Some(store) = r4 {
                    if let Some((si, src_r4)) =
                        self.dma_ring
                            .stage_expert_direct_r4(cand.il, cand.eid, store, stream)?
                    {
                        repack_r4_fn(cand.il, src_r4, dst_ptrs, &lay, stream)?;
                        self.dma_ring.mark_ring_slot_done(si, stream)?;
                        used_r4 = true;
                    }
                }
            }
            if !used_r4 {
                let _ = self.dma_ring.upload_pinned_to_dptr(
                    cand.il,
                    &moe_layers[cand.il],
                    &lay,
                    cand.eid,
                    r4,
                    base,
                    stream,
                )?;
                repack_raw_fn(cand.il, dst_ptrs, &lay, stream)?;
            }

            if was_free {
                let _ = self.classes[ci].free_list.pop();
                self.resident_experts += 1;
            } else if let Some((vil, veid)) = self.classes[ci].owner[target_slot] {
                self.slot_map[vil][veid] = None;
                self.set_table_entry(vil, veid, None);
            }
            self.tick = self.tick.wrapping_add(1);
            self.classes[ci].owner[target_slot] = Some((cand.il, cand.eid));
            self.classes[ci].last_tick[target_slot] = self.tick;
            self.classes[ci].promoted_step[target_slot] = self.ema_step;
            self.classes[ci].slot_pending[target_slot] = true;
            self.pending_warmup.push(PendingWarmup {
                ci,
                slot: target_slot,
                il: cand.il,
                eid: cand.eid,
            });
            let idx = cand.il * self.n_expert + cand.eid;
            if idx < self.ema_score.len() {
                let boost = ((cand.hits as f32).ln_1p() * 1.5).clamp(4.5, 16.0);
                self.ema_score[idx] = self.decayed_ema(idx).max(boost);
                self.fast_score[idx] = self.decayed_fast_ema(idx).max(4.0);
                self.last_seen_step[idx] = self.ema_step;
            }
            self.swaps += 1;
            promoted += 1;
        }
        if promoted > 0 {
            self.warmup_done_event.record(stream)?;
            self.warmup_in_flight = true;
        }
        Ok(promoted)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote_recorded_prefill_hot_experts<F, G>(
        &mut self,
        prompt_tokens: usize,
        moe_layers: &[LayerMoERef],
        r4: Option<&R4ExpertStore>,
        stream: &CudaStream,
        repack_raw_fn: F,
        repack_r4_fn: G,
    ) -> Result<usize, String>
    where
        F: FnMut(usize, ExpertSlotPtrs, &LayerExpertLayout, &CudaStream) -> Result<(), String>,
        G: FnMut(
            usize,
            ExpertSlotPtrs,
            ExpertSlotPtrs,
            &LayerExpertLayout,
            &CudaStream,
        ) -> Result<(), String>,
    {
        self.in_prefill = false;
        if self.full_resident || self.deterministic {
            return Ok(0);
        }
        let free_slots: usize = self.classes.iter().map(|c| c.free_list.len()).sum();
        let (base_max, base_min) = recommended_prefill_promote_budget(prompt_tokens);
        let cold_boost = self.cold_start && self.swaps < 2_500;
        let (max_promote, min_hits) = if cold_boost {
            if prompt_tokens >= 2048 {
                (base_max.max(free_slots).min(512), base_min.min(8))
            } else if prompt_tokens >= 32 {
                ((base_max * 2).max(64).max(free_slots).min(256), 2)
            } else {
                (free_slots.min(128), 1)
            }
        } else {
            self.cold_start = false;
            if prompt_tokens >= 64 {
                (base_max.max(free_slots).min(512), base_min)
            } else if prompt_tokens >= 32 {
                (64usize.max(free_slots).min(128), 2)
            } else {
                (free_slots.min(128), 1)
            }
        };
        if max_promote == 0 {
            return Ok(0);
        }
        let counts = core::mem::take(&mut self.prefill_counts);
        let res = self.promote_prefill_hot_experts(
            &counts,
            moe_layers,
            r4,
            max_promote,
            min_hits,
            stream,
            repack_raw_fn,
            repack_r4_fn,
        );
        self.prefill_counts = counts;
        res
    }

    pub fn vram_bytes(&self) -> usize {
        let slabs: usize = self.classes.iter().map(|c| c.storage.bytes()).sum();
        let tabs: usize = self.d_g_tables.iter().map(CudaBuffer::bytes).sum::<usize>()
            + self.d_u_tables.iter().map(CudaBuffer::bytes).sum::<usize>()
            + self.d_d_tables.iter().map(CudaBuffer::bytes).sum::<usize>();
        slabs + tabs + self.dma_ring.vram_bytes()
    }

    pub fn stats(&self) -> Qwen4VcacheStats {
        Qwen4VcacheStats {
            full_resident: self.full_resident,
            resident_experts: self.resident_experts,
            total_slots: self.total_slots,
            vram_bytes: self.vram_bytes(),
            hits: self.hits,
            misses: self.misses,
            accesses: self.accesses,
            swaps: self.swaps,
        }
    }

    pub fn load_profile_counts(path: &Path, expected_len: usize) -> Option<Vec<u64>> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() == expected_len * 8 {
            let mut out = Vec::with_capacity(expected_len);
            for chunk in bytes.chunks_exact(8) {
                out.push(u64::from_le_bytes(chunk.try_into().ok()?));
            }
            return Some(out);
        }
        if bytes.len() >= 24 && &bytes[0..4] == b"STRP" {
            let ver = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
            let nl = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
            let ne = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
            let nr = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
            if ver != 1 || nl.checked_mul(ne)? != expected_len || bytes.len() < 24 + nr * 4 {
                return None;
            }
            let mut out = vec![0u64; expected_len];
            for r in 0..nr {
                let off = 24 + r * 4;
                let layer = u16::from_le_bytes(bytes[off..off + 2].try_into().ok()?) as usize;
                let expert = u16::from_le_bytes(bytes[off + 2..off + 4].try_into().ok()?) as usize;
                if layer < nl && expert < ne {
                    out[layer * ne + expert] = (nr - r) as u64;
                }
            }
            return Some(out);
        }
        None
    }

    pub fn flush_profile_counts(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::with_capacity(self.expert_counts.len() * 8);
        for &c in &self.expert_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        std::fs::write(path, out)
            .map_err(|e| format!("failed writing expert profile {}: {e}", path.display()))
    }
}
