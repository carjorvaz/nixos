//! Single-barrier CPU routed MoE execution (`IQ1_M` / `IQ2_XXS` / `IQ2_XS`) over 12 Cascade Lake
//! cores with lazy thread-safe per-expert compact `_R4` repacking into a 2 MiB THP arena and
//! inline parallel `Q8_K` quantization across all `n_cpu >= 1`.

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::repack_r4::{
    r4_supported, use_cpu_r4, use_r4_eager, R4ExpertCache, R4ExpertPtrs, RawLayerDesc,
};
use crate::cpu_iq::{
    matmul_r4_m1_slice_ext, matmul_r4_packed_ptr_ext, matmul_rows_m1_slice, matmul_rows_mt_ptr,
    matmul_rows_packed_ptr, Dsv41CpuPool, PoolRef,
};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};

fn use_fused_cpu_m1() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TI_DSV41_FUSED_CPU_M1").ok().as_deref() != Some("0"))
}

#[derive(Clone, Copy)]
struct SubBatch {
    eid: usize,
    m: usize,
    toks_off: usize,
    mid_off: usize,
}

#[derive(Clone, Copy)]
enum ExecPool<'a> {
    Fg(&'a Dsv41CpuPool),
    Bg(&'a PoolRef),
}

impl<'a> ExecPool<'a> {
    #[inline]
    fn parallel_for<C: Sync>(&self, items: usize, ctx: &C, func: fn(&C, usize)) {
        match self {
            ExecPool::Fg(p) => p.parallel_for(items, ctx, func),
            ExecPool::Bg(p) => p.parallel_for_workers(items, ctx, func),
        }
    }

    #[inline]
    fn n_workers(&self) -> usize {
        match self {
            ExecPool::Fg(p) => p.n_threads().max(1),
            ExecPool::Bg(p) => p.n_threads().saturating_sub(1).max(1),
        }
    }

    #[inline]
    fn has_bg_workers(&self) -> bool {
        match self {
            ExecPool::Fg(p) => p.n_threads() > 1,
            ExecPool::Bg(p) => p.n_threads() > 1,
        }
    }

    #[inline]
    fn wake_idle_workers(&self) {
        match self {
            ExecPool::Fg(p) => p.wake_idle_workers(),
            ExecPool::Bg(p) => p.wake_idle_workers(),
        }
    }
}

struct BgMoeArgs {
    moe_ptr: usize,
    il: usize,
    cur_ptr: usize,
    cur_len: usize,
    nt: usize,
    jobs_ptr: usize,
    jobs_len: usize,
    clamp: f32,
    out_ptr: usize,
    out_len: usize,
}

pub struct LayerMoERef {
    pub gate_ptr: *const u8,
    pub gate_ty: GgmlType,
    pub gate_mat_bytes: usize,
    pub up_ptr: *const u8,
    pub up_ty: GgmlType,
    pub up_mat_bytes: usize,
    pub down_ptr: *const u8,
    pub down_ty: GgmlType,
    pub down_mat_bytes: usize,
}

impl LayerMoERef {
    #[inline]
    fn as_raw_desc(&self) -> RawLayerDesc {
        RawLayerDesc {
            gate_ptr: self.gate_ptr,
            gate_ty: self.gate_ty,
            gate_mat_bytes: self.gate_mat_bytes,
            up_ptr: self.up_ptr,
            up_ty: self.up_ty,
            up_mat_bytes: self.up_mat_bytes,
            down_ptr: self.down_ptr,
            down_ty: self.down_ty,
            down_mat_bytes: self.down_mat_bytes,
        }
    }

    #[inline]
    fn supports_r4(&self) -> bool {
        r4_supported(self.gate_ty) && r4_supported(self.up_ty) && r4_supported(self.down_ty)
    }
}

unsafe impl Send for LayerMoERef {}
unsafe impl Sync for LayerMoERef {}

pub struct CpuMoeExperts {
    pub layers: Vec<LayerMoERef>,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    n_expert: usize,
    use_r4: bool,
    r4_cache: Option<R4ExpertCache>,
    r4_reqs: Vec<(usize, usize)>, // (eid, m_tok)
    r4_ptrs: Vec<R4ExpertPtrs>,
    r4_async_candidates: Vec<usize>,
    q8_x: Vec<BlockQ8K>,
    q8_x_packed: Vec<BlockQ8K>,
    q8_mid: Vec<BlockQ8K>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
    flat_pairs: Vec<(usize, f32)>,
    sub_batches: Vec<SubBatch>,
    slot_meta: Vec<(usize, usize, usize)>, // (mid_off, m, local_t)
    ys_addrs: Vec<(usize, usize)>,
    bg_args: Box<BgMoeArgs>,
    bg_in_flight: bool,
}

impl CpuMoeExperts {
    pub fn from_gguf(m: &GgufModel, cfg: &Dsv41Config, max_batch: usize) -> io::Result<Self> {
        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let get_exp = |kind: &str| -> io::Result<(*const u8, GgmlType, usize)> {
                let name = format!("blk.{il}.ffn_{kind}_exps.weight");
                let info = m.tensor_info(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("missing {name}"))
                })?;
                let bytes = m.tensor_bytes(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("bad bytes {name}"))
                })?;
                let per_exp = bytes.len() / cfg.n_expert;
                Ok((bytes.as_ptr(), info.ggml_type, per_exp))
            };
            let (gate_ptr, gate_ty, gate_mat_bytes) = get_exp("gate")?;
            let (up_ptr, up_ty, up_mat_bytes) = get_exp("up")?;
            let (down_ptr, down_ty, down_mat_bytes) = get_exp("down")?;
            layers.push(LayerMoERef {
                gate_ptr,
                gate_ty,
                gate_mat_bytes,
                up_ptr,
                up_ty,
                up_mat_bytes,
                down_ptr,
                down_ty,
                down_mat_bytes,
            });
        }

        let r4_on = use_cpu_r4();
        let r4_cache = if r4_on {
            let cache = R4ExpertCache::new(cfg.block_count, cfg.n_expert, cfg.n_embd, cfg.n_ff_exp);
            if use_r4_eager() {
                let descs: Vec<RawLayerDesc> = layers.iter().map(LayerMoERef::as_raw_desc).collect();
                unsafe { cache.repack_all_eager(&descs) };
            }
            Some(cache)
        } else {
            None
        };

        let nb_x = cfg.n_embd / QK_K;
        let nb_ff = cfg.n_ff_exp / QK_K;
        let max_slots = max_batch * cfg.n_expert_used;
        Ok(Self {
            layers,
            n_embd: cfg.n_embd,
            n_ff_exp: cfg.n_ff_exp,
            top_k: cfg.n_expert_used,
            n_expert: cfg.n_expert,
            use_r4: r4_on,
            r4_cache,
            r4_reqs: Vec::with_capacity(max_slots),
            r4_ptrs: Vec::with_capacity(max_slots),
            r4_async_candidates: Vec::with_capacity(4),
            q8_x: vec![BlockQ8K::default(); max_batch * nb_x],
            q8_x_packed: Vec::new(),
            q8_mid: vec![BlockQ8K::default(); max_slots * nb_ff],
            gate_buf: vec![0.0; max_slots * cfg.n_ff_exp],
            up_buf: vec![0.0; max_slots * cfg.n_ff_exp],
            down_buf: vec![0.0; max_slots * cfg.n_embd],
            flat_pairs: Vec::with_capacity(max_slots),
            sub_batches: Vec::with_capacity(max_slots),
            slot_meta: Vec::with_capacity(max_slots),
            ys_addrs: Vec::with_capacity(max_slots),
            bg_args: Box::new(BgMoeArgs {
                moe_ptr: 0,
                il: 0,
                cur_ptr: 0,
                cur_len: 0,
                nt: 0,
                jobs_ptr: 0,
                jobs_len: 0,
                clamp: 0.0,
                out_ptr: 0,
                out_len: 0,
            }),
            bg_in_flight: false,
        })
    }

    /// Programmatically toggle `_R4` repacked execution (for in-process A/B/A benchmarking & tests).
    pub fn set_use_r4(&mut self, enabled: bool) {
        self.use_r4 = enabled;
        if enabled && self.r4_cache.is_none() {
            self.r4_cache = Some(R4ExpertCache::new(
                self.layers.len(),
                self.n_expert,
                self.n_embd,
                self.n_ff_exp,
            ));
        }
    }

    /// Programmatically override `_R4` residency limits (budget, decode hit threshold, prefill `nt`
    /// gate) by resetting the cache in deterministic sync mode; intended for benchmarks and tests.
    pub fn set_r4_limits(&mut self, max_bytes: usize, min_hits: u32, max_repack_nt: usize) {
        self.set_r4_limits_mode(max_bytes, min_hits, max_repack_nt, false);
    }

    pub fn set_r4_limits_mode(
        &mut self,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
    ) {
        let nolut = self.r4_iq1m_nolut();
        self.set_r4_limits_mode_ext(max_bytes, min_hits, max_repack_nt, async_repack, nolut);
    }

    pub fn set_r4_limits_mode_ext(
        &mut self,
        max_bytes: usize,
        min_hits: u32,
        max_repack_nt: usize,
        async_repack: bool,
        iq1m_nolut: bool,
    ) {
        self.r4_cache = Some(R4ExpertCache::with_limits_mode_ext(
            self.layers.len(),
            self.n_expert,
            self.n_embd,
            self.n_ff_exp,
            max_bytes,
            min_hits,
            max_repack_nt,
            async_repack,
            iq1m_nolut,
        ));
    }

    #[inline]
    pub fn use_r4(&self) -> bool {
        self.use_r4
    }

    #[inline]
    pub fn r4_iq1m_nolut(&self) -> bool {
        self.r4_cache.as_ref().map_or(false, R4ExpertCache::iq1m_nolut)
    }

    #[inline]
    pub fn r4_repacked_experts(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::repacked_experts)
    }

    #[inline]
    pub fn r4_arena_bytes(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::arena_bytes)
    }

    #[inline]
    pub fn r4_budget_bytes(&self) -> usize {
        self.r4_cache.as_ref().map_or(0, R4ExpertCache::budget_bytes)
    }

    #[inline]
    pub fn r4_hit_stats(&self) -> (usize, usize, usize) {
        self.r4_cache.as_ref().map_or((0, 0, 0), R4ExpertCache::hit_stats)
    }

    /// Populate `self.r4_ptrs` for every `(eid, m_tok)` in `self.r4_reqs`.
    /// - In async mode (default when `exec_pool.has_bg_workers()`): NEVER blocks the decode
    ///   critical path to repack! Warm misses (`nt <= max_repack_nt`, `hits >= min_hits`, within
    ///   budget) are recorded in `self.r4_async_candidates` and staged from hot L3 right after
    ///   the raw matmul finishes (`~40 us`), then repacked for free on idle `Dsv41CpuPool` workers
    ///   during the GPU non-MoE phase.
    /// - In sync mode (`TI_DSV41_R4_ASYNC=0` or 1-thread pool): repacks eligible warm misses
    ///   synchronously across `exec_pool`.
    /// Returns `true` if at least one expert in `self.r4_ptrs` is `_R4`-ready.
    fn prepare_r4_for_reqs(&mut self, il: usize, nt: usize, exec_pool: ExecPool<'_>) -> bool {
        self.r4_async_candidates.clear();
        if !self.use_r4 || !self.layers[il].supports_r4() {
            return false;
        }
        let Some(ref cache) = self.r4_cache else {
            return false;
        };

        let allow_repack = nt <= cache.max_repack_nt();
        if !allow_repack && cache.repacked_experts() == 0 {
            cache.record_stats(0, self.r4_reqs.len(), 0);
            return false;
        }

        // Zero-lock fast path: every requested expert is already `_R4`-ready.
        let all_ready = self.r4_reqs.iter().all(|&(eid, _)| cache.is_ready(il, eid));
        if all_ready {
            self.r4_ptrs.clear();
            for &(eid, _) in &self.r4_reqs {
                self.r4_ptrs
                    .push(cache.get_ready(il, eid).unwrap_or_default());
            }
            cache.record_stats(self.r4_reqs.len(), 0, 0);
            return !self.r4_ptrs.is_empty();
        }

        let use_async = cache.is_async() && exec_pool.has_bg_workers();
        let desc = self.layers[il].as_raw_desc();

        if !use_async && allow_repack {
            let batch = cache.claim_batch_gated(il, &self.r4_reqs, nt, desc);
            if !batch.is_empty() {
                exec_pool.parallel_for(batch.total_items(), &batch, |b, idx| unsafe {
                    b.run_item(idx);
                });
                cache.publish_batch(batch);
            }
        }

        let need_bytes = cache.expert_r4_bytes(&desc).unwrap_or(usize::MAX);
        let max_stage = if nt == 1 { 1usize } else { 2usize };

        self.r4_ptrs.clear();
        let mut any_r4 = false;
        let mut hits_cnt = 0usize;
        let mut cold_cnt = 0usize;
        let mut budget_cnt = 0usize;
        let min_hits = cache.min_hits();
        for &(eid, m_tok) in &self.r4_reqs {
            if let Some(ptrs) = cache.get_ready(il, eid) {
                self.r4_ptrs.push(ptrs);
                any_r4 = true;
                hits_cnt += 1;
            } else {
                self.r4_ptrs.push(R4ExpertPtrs::default());
                if use_async && allow_repack {
                    if cache.record_hit_and_check_async_eligible(il, eid, m_tok, need_bytes)
                        && self.r4_async_candidates.len() < max_stage
                        && !self.r4_async_candidates.contains(&eid)
                    {
                        self.r4_async_candidates.push(eid);
                    }
                }
                if allow_repack && cache.slot_hits(il, eid) >= min_hits {
                    if cache.arena_bytes().saturating_add(need_bytes) > cache.budget_bytes() {
                        budget_cnt += 1;
                    } else {
                        cold_cnt += 1;
                    }
                } else {
                    cold_cnt += 1;
                }
            }
        }
        cache.record_stats(hits_cnt, cold_cnt, budget_cnt);
        any_r4
    }

    /// Stage promoted raw experts from hot L3 cache into owned reusable buffers (`~40 us` across
    /// all workers) and enqueue their 32-row repack chunks onto the `Dsv41CpuPool` idle loop.
    fn stage_async_r4_candidates(&mut self, il: usize, exec_pool: ExecPool<'_>) {
        if self.r4_async_candidates.is_empty() {
            return;
        }
        let Some(ref cache) = self.r4_cache else {
            self.r4_async_candidates.clear();
            return;
        };
        let desc = self.layers[il].as_raw_desc();
        let mut enqueued = false;
        for &eid in &self.r4_async_candidates {
            if let Some(plan) = cache.prepare_async_stage(il, eid, desc) {
                exec_pool.parallel_for(plan.copy_items(), &plan, |p, idx| unsafe {
                    p.run_copy_item(idx);
                });
                plan.enqueue();
                enqueued = true;
            }
        }
        self.r4_async_candidates.clear();
        if enqueued {
            exec_pool.wake_idle_workers();
        }
    }

    pub fn eval_layer(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        topk_ids: &[u32],
        topk_weights: &[f32],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        let mut by_exp: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for t in 0..nt {
            for k in 0..self.top_k {
                let idx = t * self.top_k + k;
                by_exp
                    .entry(topk_ids[idx] as usize)
                    .or_default()
                    .push((t, topk_weights[idx]));
            }
        }
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = by_exp.into_iter().collect();
        self.eval_cpu_jobs(il, cur_f32, nt, &jobs, clamp, out_f32, pool);
    }

    /// Evaluate a subset of CPU-assigned experts `(expert_id, [(tok_idx, router_weight)])`
    /// synchronously across all cores in `pool`.
    pub fn eval_cpu_jobs(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "bg CPU MoE still in flight");
        self.eval_cpu_jobs_exec(
            il,
            cur_f32,
            nt,
            cpu_jobs,
            clamp,
            out_f32,
            ExecPool::Fg(pool),
        );
    }

    /// Launch `eval_cpu_jobs` asynchronously on worker cores `1..11` while core `0` drives GPU/PCIe.
    ///
    /// # Safety
    /// Caller guarantees `cur_f32`, `cpu_jobs`, and `out_f32` stay alive and unaliased until
    /// [`wait_cpu_jobs_bg`] returns.
    pub unsafe fn eval_cpu_jobs_bg(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "overlapping bg CPU MoE");
        self.bg_in_flight = true;
        *self.bg_args = BgMoeArgs {
            moe_ptr: (self as *mut Self) as usize,
            il,
            cur_ptr: cur_f32.as_ptr() as usize,
            cur_len: cur_f32.len(),
            nt,
            jobs_ptr: cpu_jobs.as_ptr() as usize,
            jobs_len: cpu_jobs.len(),
            clamp,
            out_ptr: out_f32.as_mut_ptr() as usize,
            out_len: out_f32.len(),
        };
        fn bg_driver(pr: &PoolRef, arg_addr: usize) {
            unsafe {
                let a = &*(arg_addr as *const BgMoeArgs);
                let moe = &mut *(a.moe_ptr as *mut CpuMoeExperts);
                let cur = core::slice::from_raw_parts(a.cur_ptr as *const f32, a.cur_len);
                let jobs = core::slice::from_raw_parts(
                    a.jobs_ptr as *const (usize, Vec<(usize, f32)>),
                    a.jobs_len,
                );
                let out = core::slice::from_raw_parts_mut(a.out_ptr as *mut f32, a.out_len);
                moe.eval_cpu_jobs_exec(a.il, cur, a.nt, jobs, a.clamp, out, ExecPool::Bg(pr));
            }
        }
        pool.spawn_bg(bg_driver, (&*self.bg_args as *const BgMoeArgs) as usize);
    }

    pub fn wait_cpu_jobs_bg(&mut self, pool: &Dsv41CpuPool) {
        if self.bg_in_flight {
            pool.wait_bg();
            self.bg_in_flight = false;
        }
    }

    fn eval_cpu_jobs_exec(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        nt: usize,
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        exec_pool: ExecPool<'_>,
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        debug_assert_eq!(cur_f32.len(), nt * d);
        debug_assert_eq!(out_f32.len(), nt * d);

        if cpu_jobs.is_empty() {
            out_f32.fill(0.0);
            return;
        }

        if nt == 1
            && use_fused_cpu_m1()
            && cpu_jobs.len() <= 16
            && cpu_jobs.iter().all(|(_, p)| p.len() == 1 && p[0].0 == 0)
        {
            self.eval_cpu_jobs_m1_fused(il, cur_f32, cpu_jobs, clamp, out_f32, exec_pool);
            return;
        }

        out_f32.fill(0.0);

        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        if self.q8_x.len() < nt * nb_x {
            self.q8_x.resize(nt * nb_x, BlockQ8K::default());
        }
        if nt >= 8 {
            struct QuantCtx {
                cur_ptr: usize,
                q8_ptr: usize,
                d: usize,
                nb_x: usize,
            }
            let qctx = QuantCtx {
                cur_ptr: cur_f32.as_ptr() as usize,
                q8_ptr: self.q8_x.as_mut_ptr() as usize,
                d,
                nb_x,
            };
            exec_pool.parallel_for(nt, &qctx, |c, t| unsafe {
                let x_sl = core::slice::from_raw_parts((c.cur_ptr as *const f32).add(t * c.d), c.d);
                let q_sl = core::slice::from_raw_parts_mut(
                    (c.q8_ptr as *mut BlockQ8K).add(t * c.nb_x),
                    c.nb_x,
                );
                quantize_row_q8_k(x_sl, q_sl);
            });
        } else {
            for t in 0..nt {
                quantize_row_q8_k(
                    &cur_f32[t * d..(t + 1) * d],
                    &mut self.q8_x[t * nb_x..(t + 1) * nb_x],
                );
            }
        }

        // Flatten each (expert, <=32-token sub-batch) into an independent work item.
        self.flat_pairs.clear();
        self.sub_batches.clear();
        self.slot_meta.clear();
        self.r4_reqs.clear();
        let mut slot_toks = 0usize;
        let mut has_mt = false;
        for (eid, pairs) in cpu_jobs {
            for ch in pairs.chunks(32) {
                let off = self.flat_pairs.len();
                self.flat_pairs.extend_from_slice(ch);
                let m = ch.len();
                if m > 1 {
                    has_mt = true;
                }
                self.sub_batches.push(SubBatch {
                    eid: *eid,
                    m,
                    toks_off: off,
                    mid_off: slot_toks,
                });
                self.r4_reqs.push((*eid, m));
                for local_t in 0..m {
                    self.slot_meta.push((slot_toks, m, local_t));
                }
                slot_toks += m;
            }
        }
        if slot_toks * ff > self.gate_buf.len() {
            self.gate_buf.resize(slot_toks * ff, 0.0);
            self.up_buf.resize(slot_toks * ff, 0.0);
            self.q8_mid.resize(slot_toks * nb_ff, BlockQ8K::default());
            self.down_buf.resize(slot_toks * d, 0.0);
        }
        if has_mt && slot_toks * nb_x > self.q8_x_packed.len() {
            self.q8_x_packed.resize(slot_toks * nb_x, BlockQ8K::default());
        }

        // Bounded, hit-gated per-expert `_R4` preparation (skips repacking when `nt > max_repack_nt`).
        let use_r4_layer = self.prepare_r4_for_reqs(il, nt, exec_pool);

        if has_mt {
            if slot_toks >= 8 {
                struct PackXCtx<'a> {
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_x_ptr: usize,
                    q8_packed_ptr: usize,
                    nb_x: usize,
                }
                let pctx = PackXCtx {
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_packed_ptr: self.q8_x_packed.as_mut_ptr() as usize,
                    nb_x,
                };
                exec_pool.parallel_for(self.sub_batches.len(), &pctx, |c, sb_idx| unsafe {
                    let sb = &c.sub_batches[sb_idx];
                    if sb.m <= 1 {
                        return;
                    }
                    let src_base = c.q8_x_ptr as *const BlockQ8K;
                    let dst_base = (c.q8_packed_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_x);
                    for local_t in 0..sb.m {
                        let tok = c.flat_pairs[sb.toks_off + local_t].0;
                        let src_tok = src_base.add(tok * c.nb_x);
                        for i in 0..c.nb_x {
                            *dst_base.add(i * sb.m + local_t) = *src_tok.add(i);
                        }
                    }
                });
            } else {
                for sb in &self.sub_batches {
                    if sb.m <= 1 {
                        continue;
                    }
                    let dst_off = sb.mid_off * nb_x;
                    for local_t in 0..sb.m {
                        let tok = self.flat_pairs[sb.toks_off + local_t].0;
                        for i in 0..nb_x {
                            self.q8_x_packed[dst_off + i * sb.m + local_t] =
                                self.q8_x[tok * nb_x + i];
                        }
                    }
                }
            }
        }

        self.ys_addrs.clear();
        let q8x_base = self.q8_x.as_ptr() as usize;
        let q8x_stride = nb_x * core::mem::size_of::<BlockQ8K>();
        for &(t, _) in &self.flat_pairs {
            self.ys_addrs.push((q8x_base + t * q8x_stride, nb_x));
        }
        let ys_x_storage: Vec<&[BlockQ8K]> = self
            .ys_addrs
            .iter()
            .map(|&(p, n)| unsafe { core::slice::from_raw_parts(p as *const BlockQ8K, n) })
            .collect();

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).unwrap();
        let rb_up = lr.up_ty.nbytes(d).unwrap();
        let rb_down = lr.down_ty.nbytes(ff).unwrap();

        let chunk_ff = if self.sub_batches.len() >= 16 { 128usize } else { 64usize };
        let ff_chunks_per_sb = (ff + chunk_ff - 1) / chunk_ff;
        let total_gu_items = self.sub_batches.len() * 2 * ff_chunks_per_sb;

        let iq1m_nolut = self.r4_iq1m_nolut();
        struct GateUpCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            iq1m_nolut: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            rb_gate: usize,
            rb_up: usize,
            ff: usize,
            nb_x: usize,
            chunk_ff: usize,
            ff_chunks_per_sb: usize,
            sub_batches: &'a [SubBatch],
            ys_x: &'a [&'a [BlockQ8K]],
            q8_x_packed_ptr: usize,
            gate_ptr: usize,
            up_ptr: usize,
        }
        let gu_ctx = GateUpCtx {
            lr,
            use_r4: use_r4_layer,
            iq1m_nolut,
            r4_ptrs: &self.r4_ptrs,
            rb_gate,
            rb_up,
            ff,
            nb_x,
            chunk_ff,
            ff_chunks_per_sb,
            sub_batches: &self.sub_batches,
            ys_x: &ys_x_storage,
            q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
            gate_ptr: self.gate_buf.as_mut_ptr() as usize,
            up_ptr: self.up_buf.as_mut_ptr() as usize,
        };
        exec_pool.parallel_for(total_gu_items, &gu_ctx, |c, item| {
            let sb_idx = item / (2 * c.ff_chunks_per_sb);
            let rem = item % (2 * c.ff_chunks_per_sb);
            let is_up = rem >= c.ff_chunks_per_sb;
            let ci = rem % c.ff_chunks_per_sb;
            let sb = &c.sub_batches[sb_idx];
            let r0 = ci * c.chunk_ff;
            let r1 = (r0 + c.chunk_ff).min(c.ff);
            unsafe {
                let out_base = if !is_up { c.gate_ptr } else { c.up_ptr };
                let out_p = (out_base as *mut f32).add(sb.mid_off * c.ff);
                let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    let (ty, r4_p) = if !is_up {
                        (c.lr.gate_ty, rp.gate_ptr)
                    } else {
                        (c.lr.up_ty, rp.up_ptr)
                    };
                    if sb.m > 1 {
                        let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                        matmul_r4_packed_ptr_ext(
                            ty,
                            r4_p,
                            c.nb_x,
                            r0,
                            r1,
                            packed,
                            sb.m,
                            out_p,
                            c.ff,
                            c.iq1m_nolut,
                        );
                    } else {
                        let out_sl = core::slice::from_raw_parts_mut(out_p.add(r0), r1 - r0);
                        matmul_r4_m1_slice_ext(
                            ty,
                            r4_p,
                            c.nb_x,
                            r0,
                            r1,
                            c.ys_x[sb.toks_off],
                            out_sl,
                            c.iq1m_nolut,
                        );
                    }
                } else {
                    let (ty, base, mb, rb) = if !is_up {
                        (c.lr.gate_ty, c.lr.gate_ptr, c.lr.gate_mat_bytes, c.rb_gate)
                    } else {
                        (c.lr.up_ty, c.lr.up_ptr, c.lr.up_mat_bytes, c.rb_up)
                    };
                    let mat = core::slice::from_raw_parts(base.add(sb.eid * mb), mb);
                    if sb.m > 1 {
                        let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                        matmul_rows_packed_ptr(ty, mat, rb, r0, r1, packed, c.nb_x, sb.m, out_p, c.ff);
                    } else {
                        let ys = &c.ys_x[sb.toks_off..sb.toks_off + 1];
                        matmul_rows_mt_ptr(ty, mat, rb, r0, r1, ys, out_p, c.ff);
                    }
                }
            }
        });

        // Clamped SwiGLU + Q8_K requantization directly into block-major q8_mid[mid_off * nb_ff + i * m + local_t].
        if slot_toks >= 4 {
            let swi_chunk = if slot_toks >= 16 { 4usize } else { 1usize };
            let n_swi_items = (slot_toks + swi_chunk - 1) / swi_chunk;
            struct SwiCtx<'a> {
                gate_ptr: usize,
                up_ptr: usize,
                q8m_ptr: usize,
                slot_meta: &'a [(usize, usize, usize)],
                slot_toks: usize,
                swi_chunk: usize,
                ff: usize,
                nb_ff: usize,
                clamp: f32,
            }
            let sctx = SwiCtx {
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                up_ptr: self.up_buf.as_ptr() as usize,
                q8m_ptr: self.q8_mid.as_mut_ptr() as usize,
                slot_meta: &self.slot_meta,
                slot_toks,
                swi_chunk,
                ff,
                nb_ff,
                clamp,
            };
            exec_pool.parallel_for(n_swi_items, &sctx, |c, ci| unsafe {
                let s0 = ci * c.swi_chunk;
                let s1 = (s0 + c.swi_chunk).min(c.slot_toks);
                let mut tmp_q = [BlockQ8K::default(); 16];
                let mut tmp_vec = if c.nb_ff > 16 { vec![BlockQ8K::default(); c.nb_ff] } else { Vec::new() };
                for slot in s0..s1 {
                    let g_sl = core::slice::from_raw_parts_mut(
                        (c.gate_ptr as *mut f32).add(slot * c.ff),
                        c.ff,
                    );
                    let u_sl = core::slice::from_raw_parts(
                        (c.up_ptr as *const f32).add(slot * c.ff),
                        c.ff,
                    );
                    for i in 0..c.ff {
                        let g = g_sl[i];
                        let silu = (g / (1.0f32 + (-g).exp())).min(c.clamp);
                        let u = u_sl[i].clamp(-c.clamp, c.clamp);
                        g_sl[i] = silu * u;
                    }
                    let (mid_off, m, local_t) = c.slot_meta[slot];
                    let dst_base = (c.q8m_ptr as *mut BlockQ8K).add(mid_off * c.nb_ff);
                    if m == 1 {
                        let q_sl = core::slice::from_raw_parts_mut(dst_base, c.nb_ff);
                        quantize_row_q8_k(g_sl, q_sl);
                    } else {
                        let q_tmp: &mut [BlockQ8K] = if c.nb_ff <= 16 {
                            &mut tmp_q[..c.nb_ff]
                        } else {
                            &mut tmp_vec[..c.nb_ff]
                        };
                        quantize_row_q8_k(g_sl, q_tmp);
                        for i in 0..c.nb_ff {
                            *dst_base.add(i * m + local_t) = q_tmp[i];
                        }
                    }
                }
            });
        } else {
            let mut tmp_q = [BlockQ8K::default(); 16];
            let mut tmp_vec = if nb_ff > 16 { vec![BlockQ8K::default(); nb_ff] } else { Vec::new() };
            for slot in 0..slot_toks {
                let g_sl = &mut self.gate_buf[slot * ff..(slot + 1) * ff];
                let u_sl = &self.up_buf[slot * ff..(slot + 1) * ff];
                for i in 0..ff {
                    let g = g_sl[i];
                    let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
                    let u = u_sl[i].clamp(-clamp, clamp);
                    g_sl[i] = silu * u;
                }
                let (mid_off, m, local_t) = self.slot_meta[slot];
                if m == 1 {
                    quantize_row_q8_k(g_sl, &mut self.q8_mid[mid_off * nb_ff..(mid_off + 1) * nb_ff]);
                } else {
                    let q_tmp: &mut [BlockQ8K] = if nb_ff <= 16 {
                        &mut tmp_q[..nb_ff]
                    } else {
                        &mut tmp_vec[..nb_ff]
                    };
                    quantize_row_q8_k(g_sl, q_tmp);
                    for i in 0..nb_ff {
                        self.q8_mid[mid_off * nb_ff + i * m + local_t] = q_tmp[i];
                    }
                }
            }
        }

        let chunk_d = if self.sub_batches.len() <= 2 {
            32usize
        } else if self.sub_batches.len() >= 16 {
            128usize
        } else {
            64usize
        };
        let d_chunks_per_sb = (d + chunk_d - 1) / chunk_d;
        let total_down_items = self.sub_batches.len() * d_chunks_per_sb;
        struct DownCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            iq1m_nolut: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            rb_down: usize,
            d: usize,
            nb_ff: usize,
            chunk_d: usize,
            d_chunks_per_sb: usize,
            sub_batches: &'a [SubBatch],
            q8_mid_ptr: usize,
            down_ptr: usize,
        }
        let down_ctx = DownCtx {
            lr,
            use_r4: use_r4_layer,
            iq1m_nolut,
            r4_ptrs: &self.r4_ptrs,
            rb_down,
            d,
            nb_ff,
            chunk_d,
            d_chunks_per_sb,
            sub_batches: &self.sub_batches,
            q8_mid_ptr: self.q8_mid.as_ptr() as usize,
            down_ptr: self.down_buf.as_mut_ptr() as usize,
        };
        exec_pool.parallel_for(total_down_items, &down_ctx, |c, item| {
            let sb_idx = item / c.d_chunks_per_sb;
            let ci = item % c.d_chunks_per_sb;
            let sb = &c.sub_batches[sb_idx];
            let r0 = ci * c.chunk_d;
            let r1 = (r0 + c.chunk_d).min(c.d);
            unsafe {
                let out_p = (c.down_ptr as *mut f32).add(sb.mid_off * c.d);
                let packed = (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    if sb.m > 1 {
                        matmul_r4_packed_ptr_ext(
                            c.lr.down_ty,
                            rp.down_ptr,
                            c.nb_ff,
                            r0,
                            r1,
                            packed,
                            sb.m,
                            out_p,
                            c.d,
                            c.iq1m_nolut,
                        );
                    } else {
                        let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                        let out_sl = core::slice::from_raw_parts_mut(out_p.add(r0), r1 - r0);
                        matmul_r4_m1_slice_ext(
                            c.lr.down_ty,
                            rp.down_ptr,
                            c.nb_ff,
                            r0,
                            r1,
                            y_mid,
                            out_sl,
                            c.iq1m_nolut,
                        );
                    }
                } else {
                    let mat = core::slice::from_raw_parts(
                        c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                        c.lr.down_mat_bytes,
                    );
                    matmul_rows_packed_ptr(
                        c.lr.down_ty,
                        mat,
                        c.rb_down,
                        r0,
                        r1,
                        packed,
                        c.nb_ff,
                        sb.m,
                        out_p,
                        c.d,
                    );
                }
            }
        });

        if slot_toks >= 16 && d >= 256 {
            const SCATTER_COLS: usize = 256;
            let n_col_chunks = (d + SCATTER_COLS - 1) / SCATTER_COLS;
            struct ScatterCtx<'a> {
                flat_pairs: &'a [(usize, f32)],
                down_ptr: usize,
                out_ptr: usize,
                d: usize,
                slot_toks: usize,
            }
            let sctx = ScatterCtx {
                flat_pairs: &self.flat_pairs,
                down_ptr: self.down_buf.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
                d,
                slot_toks,
            };
            exec_pool.parallel_for(n_col_chunks, &sctx, |c, ci| unsafe {
                let col0 = ci * SCATTER_COLS;
                let col1 = (col0 + SCATTER_COLS).min(c.d);
                let out_p = c.out_ptr as *mut f32;
                let dn_p = c.down_ptr as *const f32;
                for slot in 0..c.slot_toks {
                    let (t, w) = c.flat_pairs[slot];
                    let dst = out_p.add(t * c.d);
                    let src = dn_p.add(slot * c.d);
                    for i in col0..col1 {
                        *dst.add(i) += w * *src.add(i);
                    }
                }
            });
        } else {
            for slot in 0..slot_toks {
                let (t, w) = self.flat_pairs[slot];
                let dst = &mut out_f32[t * d..(t + 1) * d];
                let src = &self.down_buf[slot * d..(slot + 1) * d];
                for i in 0..d {
                    dst[i] += w * src[i];
                }
            }
        }

        self.stage_async_r4_candidates(il, exec_pool);
    }

    /// Fused `M == 1` CPU MoE path:
    /// - Barrier 1: fused `Gate + Up + SwiGLU + inline parallel Q8_K quantization` for ALL
    ///   `n_cpu >= 1` (256-row stack-only path when `n_cpu * nb_ff` divides cleanly across workers,
    ///   otherwise 64-row balanced chunks with atomic 4-subchunk completion countdown triggering
    ///   immediate inline `quantize_row_q8_k` inside Barrier 1!).
    /// - Barrier 2: fused `Down + Weighted Accum` writing directly into `out_f32` (zero `out_f32.fill`,
    ///   zero `down_buf` traffic, zero post-barrier scatter).
    fn eval_cpu_jobs_m1_fused(
        &mut self,
        il: usize,
        cur_f32: &[f32],
        cpu_jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out_f32: &mut [f32],
        exec_pool: ExecPool<'_>,
    ) {
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        let n_cpu = cpu_jobs.len();

        if self.q8_x.len() < nb_x {
            self.q8_x.resize(nb_x, BlockQ8K::default());
        }
        quantize_row_q8_k(cur_f32, &mut self.q8_x[..nb_x]);

        if n_cpu * nb_ff > self.q8_mid.len() {
            self.q8_mid.resize(n_cpu * nb_ff, BlockQ8K::default());
        }

        let mut exp_list = [(0usize, 0.0f32); 16];
        self.r4_reqs.clear();
        for (j, (eid, pairs)) in cpu_jobs.iter().enumerate() {
            exp_list[j] = (*eid, pairs[0].1);
            self.r4_reqs.push((*eid, 1usize));
        }

        let use_r4_layer = self.prepare_r4_for_reqs(il, 1, exec_pool);
        let iq1m_nolut = self.r4_iq1m_nolut();

        let n_workers = exec_pool.n_workers();
        let total_blks = n_cpu * nb_ff;
        let use_direct_256 = ff % QK_K == 0
            && total_blks >= 2 * n_workers
            && total_blks % n_workers == 0;

        if !use_direct_256 && n_cpu * ff > self.gate_buf.len() {
            self.gate_buf.resize(n_cpu * ff, 0.0);
        }

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).unwrap();
        let rb_up = lr.up_ty.nbytes(d).unwrap();
        let rb_down = lr.down_ty.nbytes(ff).unwrap();

        if use_direct_256 {
            struct FusedGuQ8Ctx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                iq1m_nolut: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                rb_gate: usize,
                rb_up: usize,
                nb_x: usize,
                nb_ff: usize,
                clamp: f32,
                exp_list: [(usize, f32); 16],
                q8_x: &'a [BlockQ8K],
                q8_mid_ptr: usize,
            }
            let ctx = FusedGuQ8Ctx {
                lr,
                use_r4: use_r4_layer,
                iq1m_nolut,
                r4_ptrs: &self.r4_ptrs,
                rb_gate,
                rb_up,
                nb_x,
                nb_ff,
                clamp,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(total_blks, &ctx, |c, item| unsafe {
                let j = item / c.nb_ff;
                let blk = item % c.nb_ff;
                let r0 = blk * QK_K;
                let r1 = r0 + QK_K;
                let mut g_tmp = [0.0f32; QK_K];
                let mut u_tmp = [0.0f32; QK_K];
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    matmul_r4_m1_slice_ext(
                        c.lr.gate_ty,
                        rp.gate_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut g_tmp,
                        c.iq1m_nolut,
                    );
                    matmul_r4_m1_slice_ext(
                        c.lr.up_ty,
                        rp.up_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut u_tmp,
                        c.iq1m_nolut,
                    );
                } else {
                    let eid = c.exp_list[j].0;
                    let g_mat = core::slice::from_raw_parts(
                        c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                        c.lr.gate_mat_bytes,
                    );
                    let u_mat = core::slice::from_raw_parts(
                        c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                        c.lr.up_mat_bytes,
                    );
                    matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp);
                    matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp);
                }
                for k in 0..QK_K {
                    let g = g_tmp[k];
                    let silu = (g / (1.0f32 + (-g).exp())).min(c.clamp);
                    let u = u_tmp[k].clamp(-c.clamp, c.clamp);
                    g_tmp[k] = silu * u;
                }
                let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(item);
                quantize_row_q8_k(&g_tmp, core::slice::from_mut(q_dst));
            });
        } else {
            // Balanced 64-row chunks across ALL `n_cpu >= 1` (`36` chunks for `n_cpu=1`, `72` for
            // `n_cpu=2`, etc.) with inline parallel `Q8_K` quantization triggered by the 4th and
            // final 64-row sub-chunk of each 256-row block — zero post-barrier serial loop!
            const CHUNK_GU: usize = 64;
            const SUB_PER_BLK: usize = QK_K / CHUNK_GU; // 4
            debug_assert_eq!(ff % QK_K, 0);

            let stack_done: [AtomicU8; 256] = core::array::from_fn(|_| AtomicU8::new(0));
            let heap_done: Vec<AtomicU8> = if total_blks > 256 {
                (0..total_blks).map(|_| AtomicU8::new(0)).collect()
            } else {
                Vec::new()
            };
            let done_slice: &[AtomicU8] = if total_blks <= 256 {
                &stack_done[..total_blks]
            } else {
                &heap_done[..total_blks]
            };

            struct FusedGuSubQ8Ctx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                iq1m_nolut: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                rb_gate: usize,
                rb_up: usize,
                ff: usize,
                nb_x: usize,
                nb_ff: usize,
                clamp: f32,
                exp_list: [(usize, f32); 16],
                q8_x: &'a [BlockQ8K],
                gate_ptr: usize,
                q8_mid_ptr: usize,
                done_cnt: &'a [AtomicU8],
            }
            let ctx = FusedGuSubQ8Ctx {
                lr,
                use_r4: use_r4_layer,
                iq1m_nolut,
                r4_ptrs: &self.r4_ptrs,
                rb_gate,
                rb_up,
                ff,
                nb_x,
                nb_ff,
                clamp,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                done_cnt: done_slice,
            };
            exec_pool.parallel_for(total_blks * SUB_PER_BLK, &ctx, |c, item| unsafe {
                let blk_global = item / SUB_PER_BLK;
                let sub = item % SUB_PER_BLK;
                let j = blk_global / c.nb_ff;
                let blk = blk_global % c.nb_ff;
                let r0 = blk * QK_K + sub * CHUNK_GU;
                let r1 = r0 + CHUNK_GU;
                let mut g_tmp = [0.0f32; CHUNK_GU];
                let mut u_tmp = [0.0f32; CHUNK_GU];
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    matmul_r4_m1_slice_ext(
                        c.lr.gate_ty,
                        rp.gate_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut g_tmp,
                        c.iq1m_nolut,
                    );
                    matmul_r4_m1_slice_ext(
                        c.lr.up_ty,
                        rp.up_ptr,
                        c.nb_x,
                        r0,
                        r1,
                        c.q8_x,
                        &mut u_tmp,
                        c.iq1m_nolut,
                    );
                } else {
                    let eid = c.exp_list[j].0;
                    let g_mat = core::slice::from_raw_parts(
                        c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                        c.lr.gate_mat_bytes,
                    );
                    let u_mat = core::slice::from_raw_parts(
                        c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                        c.lr.up_mat_bytes,
                    );
                    matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp);
                    matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp);
                }
                let dst = (c.gate_ptr as *mut f32).add(j * c.ff + r0);
                for k in 0..CHUNK_GU {
                    let g = g_tmp[k];
                    let silu = (g / (1.0f32 + (-g).exp())).min(c.clamp);
                    let u = u_tmp[k].clamp(-c.clamp, c.clamp);
                    *dst.add(k) = silu * u;
                }
                // AcqRel release-sequence ensures all 4 disjoint 64-float writes in this 256-row
                // block are visible to the 4th worker before inline Q8_K quantization.
                if c.done_cnt[blk_global].fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                    let blk_sl = core::slice::from_raw_parts(
                        (c.gate_ptr as *const f32).add(j * c.ff + blk * QK_K),
                        QK_K,
                    );
                    let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(blk_global);
                    quantize_row_q8_k(blk_sl, core::slice::from_mut(q_dst));
                }
            });
        }

        let chunk_d = 32usize;
        let n_d_chunks = (d + chunk_d - 1) / chunk_d;
        struct FusedDownCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            iq1m_nolut: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            rb_down: usize,
            d: usize,
            nb_ff: usize,
            chunk_d: usize,
            n_cpu: usize,
            exp_list: [(usize, f32); 16],
            q8_mid_ptr: usize,
            out_ptr: usize,
        }
        let dctx = FusedDownCtx {
            lr,
            use_r4: use_r4_layer,
            iq1m_nolut,
            r4_ptrs: &self.r4_ptrs,
            rb_down,
            d,
            nb_ff,
            chunk_d,
            n_cpu,
            exp_list,
            q8_mid_ptr: self.q8_mid.as_ptr() as usize,
            out_ptr: out_f32.as_mut_ptr() as usize,
        };
        exec_pool.parallel_for(n_d_chunks, &dctx, |c, ci| unsafe {
            let r0 = ci * c.chunk_d;
            let r1 = (r0 + c.chunk_d).min(c.d);
            let len = r1 - r0;
            let mut acc = [0.0f32; 64];
            let mut tmp = [0.0f32; 64];
            for j in 0..c.n_cpu {
                let (eid, w) = c.exp_list[j];
                let y_mid = core::slice::from_raw_parts(
                    (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                    c.nb_ff,
                );
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    matmul_r4_m1_slice_ext(
                        c.lr.down_ty,
                        rp.down_ptr,
                        c.nb_ff,
                        r0,
                        r1,
                        y_mid,
                        &mut tmp[..len],
                        c.iq1m_nolut,
                    );
                } else {
                    let d_mat = core::slice::from_raw_parts(
                        c.lr.down_ptr.add(eid * c.lr.down_mat_bytes),
                        c.lr.down_mat_bytes,
                    );
                    matmul_rows_m1_slice(
                        c.lr.down_ty,
                        d_mat,
                        c.rb_down,
                        r0,
                        r1,
                        y_mid,
                        &mut tmp[..len],
                    );
                }
                if j == 0 {
                    for k in 0..len {
                        acc[k] = w * tmp[k];
                    }
                } else {
                    for k in 0..len {
                        acc[k] += w * tmp[k];
                    }
                }
            }
            let dst = (c.out_ptr as *mut f32).add(r0);
            core::ptr::copy_nonoverlapping(acc.as_ptr(), dst, len);
        });

        self.stage_async_r4_candidates(il, exec_pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_moe(
        d: usize,
        ff: usize,
        n_exp: usize,
        use_r4: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, CpuMoeExperts) {
        let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
        let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
        let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
        let mut g_all = vec![0u8; n_exp * ff * gate_rb];
        let mut u_all = vec![0u8; n_exp * ff * up_rb];
        let mut d_all = vec![0u8; n_exp * d * down_rb];
        for (i, b) in g_all.iter_mut().enumerate() {
            *b = if i % 66 < 2 {
                [0x00, 0x3a][i % 66]
            } else {
                ((i * 37 + 13) & 0xff) as u8
            };
        }
        for (i, b) in u_all.iter_mut().enumerate() {
            *b = if i % 74 < 2 {
                [0x00, 0x3b][i % 74]
            } else {
                ((i * 53 + 7) & 0xff) as u8
            };
        }
        for (i, b) in d_all.iter_mut().enumerate() {
            let rem = i % 56;
            *b = if rem >= 48 && (rem & 1) == 1 {
                0x3c
            } else {
                ((i * 29 + 5) & 0xff) as u8
            };
        }
        let r4_cache = if use_r4 {
            Some(R4ExpertCache::with_limits(1, n_exp, d, ff, usize::MAX, 1, 8))
        } else {
            None
        };
        let moe = CpuMoeExperts {
            layers: vec![LayerMoERef {
                gate_ptr: g_all.as_ptr(),
                gate_ty: GgmlType::IQ2_XXS,
                gate_mat_bytes: ff * gate_rb,
                up_ptr: u_all.as_ptr(),
                up_ty: GgmlType::IQ2_XS,
                up_mat_bytes: ff * up_rb,
                down_ptr: d_all.as_ptr(),
                down_ty: GgmlType::IQ1_M,
                down_mat_bytes: d * down_rb,
            }],
            n_embd: d,
            n_ff_exp: ff,
            top_k: 6,
            n_expert: n_exp,
            use_r4,
            r4_cache,
            r4_reqs: Vec::new(),
            r4_ptrs: Vec::new(),
            r4_async_candidates: Vec::new(),
            q8_x: vec![BlockQ8K::default(); d / QK_K],
            q8_x_packed: Vec::new(),
            q8_mid: vec![BlockQ8K::default(); 6 * (ff / QK_K)],
            gate_buf: vec![0.0; 6 * ff],
            up_buf: vec![0.0; 6 * ff],
            down_buf: vec![0.0; 6 * d],
            flat_pairs: Vec::new(),
            sub_batches: Vec::new(),
            slot_meta: Vec::new(),
            ys_addrs: Vec::new(),
            bg_args: Box::new(BgMoeArgs {
                moe_ptr: 0,
                il: 0,
                cur_ptr: 0,
                cur_len: 0,
                nt: 0,
                jobs_ptr: 0,
                jobs_len: 0,
                clamp: 0.0,
                out_ptr: 0,
                out_len: 0,
            }),
            bg_in_flight: false,
        };
        (g_all, u_all, d_all, moe)
    }

    #[test]
    fn fused_m1_matches_general_path() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let (_g, _u, _d, mut moe_raw) = make_synthetic_moe(d, ff, n_exp, false);
        let (_g2, _u2, _d2, mut moe_r4) = make_synthetic_moe(d, ff, n_exp, true);
        let cur: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.071).sin() * 1.4).collect();
        let pool = Dsv41CpuPool::new(4);

        // Verify lazy zero-startup allocation
        assert_eq!(moe_r4.r4_repacked_experts(), 0);
        assert_eq!(moe_r4.r4_arena_bytes(), 0);

        for n_cpu in [1usize, 2, 3, 4, 5, 6] {
            let jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_cpu)
                .map(|j| (j, vec![(0usize, 0.1 + 0.07 * (j as f32))]))
                .collect();
            let mut out_fused_raw = vec![999.0f32; d];
            moe_raw.eval_cpu_jobs_m1_fused(0, &cur, &jobs, 7.0, &mut out_fused_raw, ExecPool::Fg(&pool));

            let mut out_fused_r4 = vec![888.0f32; d];
            moe_r4.eval_cpu_jobs_m1_fused(0, &cur, &jobs, 7.0, &mut out_fused_r4, ExecPool::Fg(&pool));
            assert_eq!(moe_r4.r4_repacked_experts(), n_cpu);

            // Also verify async bg path matches bit-for-bit!
            let mut out_bg_r4 = vec![777.0f32; d];
            unsafe {
                moe_r4.eval_cpu_jobs_bg(0, &cur, 1, &jobs, 7.0, &mut out_bg_r4, &pool);
            }
            moe_r4.wait_cpu_jobs_bg(&pool);

            // Compare against general path by evaluating nt=2 where tok0 has jobs and tok1 is unused
            let mut cur2 = Vec::with_capacity(2 * d);
            cur2.extend_from_slice(&cur);
            cur2.extend_from_slice(&cur);
            let mut out_gen = vec![0.0f32; 2 * d];
            moe_raw.eval_cpu_jobs(0, &cur2, 2, &jobs, 7.0, &mut out_gen, &pool);

            for i in 0..d {
                let tol = 1e-5f32 * out_gen[i].abs().max(1.0);
                let d_raw = (out_fused_raw[i] - out_gen[i]).abs();
                let d_r4 = (out_fused_r4[i] - out_gen[i]).abs();
                let d_bg = (out_bg_r4[i] - out_fused_r4[i]).abs();
                assert!(d_raw < tol, "n_cpu={n_cpu} idx={i}: fused_raw={} vs gen={}", out_fused_raw[i], out_gen[i]);
                assert!(d_r4 < tol, "n_cpu={n_cpu} idx={i}: fused_r4={} vs gen={}", out_fused_r4[i], out_gen[i]);
                assert_eq!(d_bg, 0.0, "n_cpu={n_cpu} idx={i}: bg_r4={} vs fg_r4={}", out_bg_r4[i], out_fused_r4[i]);
            }
        }
    }

    #[test]
    fn moe_r4_batch_m1_to_m8_and_bg_match_raw() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let (_g, _u, _d, mut moe_raw) = make_synthetic_moe(d, ff, n_exp, false);
        let (_g2, _u2, _d2, mut moe_r4) = make_synthetic_moe(d, ff, n_exp, true);
        let pool = Dsv41CpuPool::new(4);

        for m_tok in [1usize, 2, 3, 4, 6, 8, 12] {
            let mut cur = vec![0.0f32; m_tok * d];
            for t in 0..m_tok {
                for i in 0..d {
                    cur[t * d + i] = (((i * 11 + t * 19) as f32) * 0.053).sin() * 1.2;
                }
            }
            // Build multi-expert routing where expert 0 sees all m_tok tokens, expert 1 sees half, expert 2 sees 1
            let mut jobs = Vec::new();
            jobs.push((0usize, (0..m_tok).map(|t| (t, 0.25 + 0.03 * (t as f32))).collect()));
            if m_tok >= 2 {
                jobs.push((1usize, (0..m_tok).step_by(2).map(|t| (t, 0.4)).collect()));
                jobs.push((2usize, vec![(m_tok - 1, 0.35)]));
            }

            let mut out_raw = vec![0.0f32; m_tok * d];
            let mut out_r4_fg = vec![0.0f32; m_tok * d];
            let mut out_r4_bg = vec![0.0f32; m_tok * d];

            moe_raw.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_raw, &pool);
            moe_r4.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_r4_fg, &pool);
            unsafe {
                moe_r4.eval_cpu_jobs_bg(0, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, &pool);
            }
            moe_r4.wait_cpu_jobs_bg(&pool);

            let mut max_rel = 0.0f32;
            for i in 0..out_raw.len() {
                let denom = out_raw[i].abs().max(1.0);
                max_rel = max_rel.max((out_raw[i] - out_r4_fg[i]).abs() / denom);
                assert_eq!(
                    out_r4_fg[i].to_bits(),
                    out_r4_bg[i].to_bits(),
                    "M={m_tok} idx={i}: fg={} vs bg={}",
                    out_r4_fg[i],
                    out_r4_bg[i]
                );
            }
            assert!(
                max_rel < 1e-5,
                "M={m_tok}: max_rel={max_rel:.3e} between raw and _R4 MoE"
            );
        }
    }

    #[test]
    fn moe_r4_bounded_residency_hit_gate_and_prefill_skip() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let (_g, _u, _d, mut moe_raw) = make_synthetic_moe(d, ff, n_exp, false);
        let (_g2, _u2, _d2, mut moe_r4) = make_synthetic_moe(d, ff, n_exp, true);
        let pool = Dsv41CpuPool::new(4);

        // Compute exact per-expert `_R4` size and cap budget to strictly 2 experts,
        // with default-like `min_hits = 2`, `max_repack_nt = 8`.
        let desc = moe_r4.layers[0].as_raw_desc();
        let exp_bytes = moe_r4
            .r4_cache
            .as_ref()
            .unwrap()
            .expert_r4_bytes(&desc)
            .unwrap();
        let budget = exp_bytes * 2;
        moe_r4.set_r4_limits(budget, 2, 8);
        assert_eq!(crate::cpu_iq::repack_r4::DEFAULT_R4_MAX_MIB, 20_480);
        assert_eq!(moe_r4.r4_repacked_experts(), 0);
        assert_eq!(moe_r4.r4_arena_bytes(), 0);
        assert_eq!(moe_r4.r4_budget_bytes(), budget);

        let cur1: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.061).sin() * 1.1).collect();
        let mut out_raw = vec![0.0f32; d];
        let mut out_r4 = vec![0.0f32; d];

        // 0) Cold prefill (nt=12 > max_repack_nt=8, repacked==0): fast-path returns false cleanly.
        let cur12_cold: Vec<f32> = (0..12 * d)
            .map(|i| ((i as f32) * 0.029).sin() * 0.8)
            .collect();
        let cold_pf_jobs = vec![(0usize, (0..12).map(|t| (t, 0.25f32)).collect())];
        let mut out_raw_pf = vec![0.0f32; 12 * d];
        let mut out_r4_pf = vec![0.0f32; 12 * d];
        moe_raw.eval_cpu_jobs(0, &cur12_cold, 12, &cold_pf_jobs, 7.0, &mut out_raw_pf, &pool);
        moe_r4.eval_cpu_jobs(0, &cur12_cold, 12, &cold_pf_jobs, 7.0, &mut out_r4_pf, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 0);
        assert_eq!(moe_r4.r4_cache.as_ref().unwrap().slot_hits(0, 0), 0);
        assert_eq!(out_raw_pf, out_r4_pf);
        assert_eq!(moe_r4.r4_hit_stats(), (0, 1, 0));

        // 1) M=1 1st touch on expert 0 -> hits=1 < 2 -> stays raw (0 repacks, 0 arena).
        let job0 = vec![(0usize, vec![(0usize, 0.75f32)])];
        moe_raw.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_raw, &pool);
        moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 0);
        assert_eq!(moe_r4.r4_arena_bytes(), 0);
        assert_eq!(moe_r4.r4_hit_stats(), (0, 2, 0));

        // 2) M=1 2nd touch on expert 0 -> hits=2 >= 2 -> repacks expert 0!
        moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 1);
        assert_eq!(moe_r4.r4_arena_bytes(), exp_bytes);
        assert_eq!(moe_r4.r4_hit_stats(), (1, 2, 0));
        for i in 0..d {
            let tol = 1e-5f32 * out_raw[i].abs().max(1.0);
            assert!((out_raw[i] - out_r4[i]).abs() < tol);
        }

        // 3) Large prefill (nt=12 > max_repack_nt=8) touching all 6 experts:
        //    - MUST NOT repack any new experts (still 1 repacked)
        //    - MUST NOT pollute hit counters of cold experts 1..6
        //    - MUST still use already-repacked expert 0 via `_R4` while 1..6 use raw!
        let cur12: Vec<f32> = (0..12 * d)
            .map(|i| ((i as f32) * 0.037).cos() * 0.9)
            .collect();
        let prefill_jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_exp)
            .map(|e| (e, vec![(e * 2, 0.4), (e * 2 + 1, 0.3)]))
            .collect();
        let mut out_raw12 = vec![0.0f32; 12 * d];
        let mut out_r4_12 = vec![0.0f32; 12 * d];
        moe_raw.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_raw12, &pool);
        moe_r4.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_r4_12, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 1, "prefill nt=12 must not repack");
        assert_eq!(moe_r4.r4_cache.as_ref().unwrap().slot_hits(0, 1), 0, "prefill must not pollute hits");
        for i in 0..out_raw12.len() {
            let tol = 1e-5f32 * out_raw12[i].abs().max(1.0);
            assert!((out_raw12[i] - out_r4_12[i]).abs() < tol);
        }

        // 4) Batched decode M=3 (nt=3 <= 8): expert 1 gets m=2 tokens -> hits=2 >= 2 on 1st touch -> repacks immediately!
        //    Expert 2 gets m=1 token -> hits=1 < 2 -> stays raw.
        let cur3 = &cur12[..3 * d];
        let jobs_m3 = vec![
            (1usize, vec![(0usize, 0.5), (1usize, 0.3)]),
            (2usize, vec![(2usize, 0.6)]),
        ];
        let mut out_raw3 = vec![0.0f32; 3 * d];
        let mut out_r4_3 = vec![0.0f32; 3 * d];
        moe_raw.eval_cpu_jobs(0, cur3, 3, &jobs_m3, 7.0, &mut out_raw3, &pool);
        moe_r4.eval_cpu_jobs(0, cur3, 3, &jobs_m3, 7.0, &mut out_r4_3, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 2, "M>=2 expert repacks on 1st touch, M=1 tail stays cold");
        assert_eq!(moe_r4.r4_arena_bytes(), budget);
        for i in 0..out_raw3.len() {
            let tol = 1e-5f32 * out_raw3[i].abs().max(1.0);
            assert!((out_raw3[i] - out_r4_3[i]).abs() < tol);
        }

        // 5) Budget full (2/2 experts): expert 2 gets its 2nd touch alongside ready expert 0 & 1
        //    in fused M=1 (and bg) -> MUST NOT exceed budget, MUST cleanly fall back to raw for expert 2
        //    while running experts 0 & 1 on `_R4` in the exact same call!
        let mixed_jobs = vec![
            (0usize, vec![(0usize, 0.35)]),
            (1usize, vec![(0usize, 0.40)]),
            (2usize, vec![(0usize, 0.25)]),
        ];
        moe_raw.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_raw, &pool);
        moe_r4.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4, &pool);
        let mut out_r4_bg = vec![0.0f32; d];
        unsafe {
            moe_r4.eval_cpu_jobs_bg(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4_bg, &pool);
        }
        moe_r4.wait_cpu_jobs_bg(&pool);

        assert_eq!(moe_r4.r4_repacked_experts(), 2, "budget cap must never be exceeded");
        assert!(moe_r4.r4_arena_bytes() <= budget);
        let (_hits, _cold, bud_raw) = moe_r4.r4_hit_stats();
        assert!(bud_raw >= 2, "overflow expert 2 must record budget fallback (got {bud_raw})");
        for i in 0..d {
            let tol = 1e-5f32 * out_raw[i].abs().max(1.0);
            assert!((out_raw[i] - out_r4[i]).abs() < tol);
            assert_eq!(out_r4[i].to_bits(), out_r4_bg[i].to_bits());
        }
    }

    #[test]
    fn moe_r4_async_idle_pool_repack_end_to_end() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 4usize;
        let (_g, _u, _d, mut moe_raw) = make_synthetic_moe(d, ff, n_exp, false);
        let (_g2, _u2, _d2, mut moe_r4) = make_synthetic_moe(d, ff, n_exp, true);
        moe_r4.set_r4_limits_mode(16 * 1024 * 1024, 2, 8, true);
        let pool = Dsv41CpuPool::new(4);

        let cur: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.083).sin() * 1.1).collect();
        let job0 = vec![(0usize, vec![(0usize, 0.8f32)])];
        let mut out_raw = vec![0.0f32; d];
        let mut out_r4 = vec![0.0f32; d];
        moe_raw.eval_cpu_jobs(0, &cur, 1, &job0, 7.0, &mut out_raw, &pool);

        // Hit 1: cold -> raw, nothing staged
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job0, 7.0, &mut out_r4, &pool);
        assert_eq!(moe_r4.r4_repacked_experts(), 0);

        // Hit 2: crosses min_hits=2 -> stages owned copy & enqueues to Dsv41CpuPool idle workers
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job0, 7.0, &mut out_r4, &pool);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while moe_r4.r4_repacked_experts() < 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "idle pool workers did not finish async _R4 repack in time"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Hit 3: served directly from `_R4` with < 1e-5 parity!
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job0, 7.0, &mut out_r4, &pool);
        let (hits, _, _) = moe_r4.r4_hit_stats();
        assert!(hits >= 1, "expected at least 1 _R4 hit after async repack");
        for i in 0..d {
            let tol = 1e-5f32 * out_raw[i].abs().max(1.0);
            assert!((out_raw[i] - out_r4[i]).abs() < tol);
        }
    }

    #[test]
    fn moe_r4_nolut_matches_compact_and_raw() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 4usize;
        let (_g, _u, _d, mut moe_raw) = make_synthetic_moe(d, ff, n_exp, false);
        let (_g2, _u2, _d2, mut moe_cmp) = make_synthetic_moe(d, ff, n_exp, true);
        let (_g3, _u3, _d3, mut moe_nl) = make_synthetic_moe(d, ff, n_exp, true);
        moe_cmp.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, false);
        moe_nl.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, true);
        assert!(!moe_cmp.r4_iq1m_nolut());
        assert!(moe_nl.r4_iq1m_nolut());

        let pool = Dsv41CpuPool::new(4);
        for m_tok in [1usize, 2, 4, 8] {
            let mut cur = vec![0.0f32; m_tok * d];
            for t in 0..m_tok {
                for i in 0..d {
                    cur[t * d + i] = (((i * 13 + t * 17) as f32) * 0.047).sin() * 1.25;
                }
            }
            let jobs: Vec<(usize, Vec<(usize, f32)>)> = if m_tok == 1 {
                vec![(0, vec![(0, 0.6)]), (1, vec![(0, 0.4)])]
            } else {
                vec![
                    (0, (0..m_tok).map(|t| (t, 0.3 + 0.02 * (t as f32))).collect()),
                    (1, (0..m_tok).step_by(2).map(|t| (t, 0.5)).collect()),
                ]
            };
            let mut out_raw = vec![0.0f32; m_tok * d];
            let mut out_cmp = vec![0.0f32; m_tok * d];
            let mut out_nl = vec![0.0f32; m_tok * d];
            let mut out_nl_bg = vec![0.0f32; m_tok * d];
            moe_raw.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_raw, &pool);
            moe_cmp.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_cmp, &pool);
            moe_nl.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_nl, &pool);
            unsafe {
                moe_nl.eval_cpu_jobs_bg(0, &cur, m_tok, &jobs, 7.0, &mut out_nl_bg, &pool);
            }
            moe_nl.wait_cpu_jobs_bg(&pool);

            for i in 0..out_raw.len() {
                let tol = 1e-5f32 * out_raw[i].abs().max(1.0);
                assert!((out_raw[i] - out_nl[i]).abs() < tol);
                assert_eq!(out_cmp[i].to_bits(), out_nl[i].to_bits(), "M={m_tok} idx={i}: compact vs nolut");
                assert_eq!(out_nl[i].to_bits(), out_nl_bg[i].to_bits(), "M={m_tok} idx={i}: fg vs bg");
            }
        }
    }
}
