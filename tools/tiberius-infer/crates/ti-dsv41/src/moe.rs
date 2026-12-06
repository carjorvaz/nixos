use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::{Dsv41Config, Dsv41RuntimeConfig};
use crate::cpu_iq::repack_r4::{
    madvise_willneed, r4_block_bytes_ext, r4_supported, use_cpu_r4, use_r4_eager, R4BgPrewarmHandle,
    R4CacheSnapshot, R4ExpertCache, R4ExpertPtrs, RawLayerDesc,
};
use crate::cpu_iq::{
    fmadd_scaled_f32, matmul_r4_m1_slice_ext, matmul_r4_packed_ptr_ext, matmul_rows_m1_slice,
    matmul_rows_mt_ptr, matmul_rows_packed_ptr, matmul_rows_packed_tile_ptr, scale_copy_f32,
    swiglu_clamp_inplace, Dsv41CpuPool, PoolRef, MAX_PACKED_M,
};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};

fn use_fused_cpu_m1() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| Dsv41RuntimeConfig::from_env_or_default().fused_cpu_m1)
}

#[derive(Clone, Copy)]
struct SubBatch {
    eid: usize,
    m: usize,
    toks_off: usize,
    mid_off: usize,
}

const MAX_TAPER_CHUNKS: usize = 128;

#[derive(Clone, Copy)]
struct DownRowPlan {
    n_chunks: usize,
    tapered: bool,
    ends: [u32; MAX_TAPER_CHUNKS],
    q_rg: usize,
    rem_rg: usize,
    fixed_chunk: usize,
    d: usize,
}

impl DownRowPlan {
    #[inline]
    fn new(d: usize, n_workers: usize, max_chunk: usize) -> Self {
        if d % 4 == 0 && n_workers > 1 && max_chunk >= 4 {
            let ng = d / 4;
            let max_rg = max_chunk / 4;
            let min_chunks = (d + max_chunk - 1) / max_chunk;
            if max_rg >= 4 && min_chunks >= 2 * n_workers {
                let min_rg = (max_rg / 4).max(1);
                let tail_target = (ng / 4).max(n_workers * min_rg).min(ng);
                let head_rg = ng - tail_target;
                let mut ends = [0u32; MAX_TAPER_CHUNKS];
                let mut n_chunks = 0usize;
                let mut acc = 0usize;
                while acc + max_rg <= head_rg && n_chunks + 1 < MAX_TAPER_CHUNKS {
                    acc += max_rg;
                    ends[n_chunks] = (acc * 4) as u32;
                    n_chunks += 1;
                }
                let rem_start = ng - acc;
                let mut ok = true;
                let mut rem = rem_start;
                while rem > 0 {
                    if n_chunks + 1 == MAX_TAPER_CHUNKS {
                        if rem > max_rg {
                            ok = false;
                            break;
                        }
                        acc += rem;
                        ends[n_chunks] = (acc * 4) as u32;
                        n_chunks += 1;
                        break;
                    }
                    let want = min_rg + ((max_rg - min_rg) * rem) / rem_start;
                    let take = want.clamp(min_rg, max_rg).min(rem);
                    acc += take;
                    rem -= take;
                    ends[n_chunks] = (acc * 4) as u32;
                    n_chunks += 1;
                }
                if ok && n_chunks > 0 && acc == ng {
                    return Self {
                        n_chunks,
                        tapered: true,
                        ends,
                        q_rg: 0,
                        rem_rg: 0,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
            let aligned = ((min_chunks + n_workers - 1) / n_workers) * n_workers;
            if aligned > 0 && aligned <= ng {
                let q_rg = ng / aligned;
                let rem_rg = ng % aligned;
                let max_rows = (q_rg + usize::from(rem_rg > 0)) * 4;
                if max_rows <= max_chunk {
                    return Self {
                        n_chunks: aligned,
                        tapered: false,
                        ends: [0; MAX_TAPER_CHUNKS],
                        q_rg,
                        rem_rg,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
        }
        Self {
            n_chunks: (d + max_chunk - 1) / max_chunk,
            tapered: false,
            ends: [0; MAX_TAPER_CHUNKS],
            q_rg: 0,
            rem_rg: 0,
            fixed_chunk: max_chunk,
            d,
        }
    }

    #[inline]
    fn range(&self, ci: usize) -> (usize, usize) {
        if self.tapered {
            let r0 = if ci == 0 {
                0
            } else {
                self.ends[ci - 1] as usize
            };
            (r0, self.ends[ci] as usize)
        } else if self.fixed_chunk > 0 {
            let r0 = ci * self.fixed_chunk;
            (r0, (r0 + self.fixed_chunk).min(self.d))
        } else {
            let (rg0, rg1) = if ci < self.rem_rg {
                (ci * (self.q_rg + 1), (ci + 1) * (self.q_rg + 1))
            } else {
                let base = self.rem_rg * (self.q_rg + 1) + (ci - self.rem_rg) * self.q_rg;
                (base, base + self.q_rg)
            };
            (rg0 * 4, rg1 * 4)
        }
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertQuantSupport {
    pub ty: GgmlType,
    pub cpu_raw: bool,
    pub cpu_r4: bool,
    pub gpu_raw: bool,
    pub gpu_soa16: bool,
}

#[inline]
pub const fn expert_quant_support(ty: GgmlType) -> ExpertQuantSupport {
    let supported = matches!(
        ty,
        GgmlType::IQ1_M
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
    );
    ExpertQuantSupport {
        ty,
        cpu_raw: supported,
        cpu_r4: supported,
        gpu_raw: supported,
        gpu_soa16: supported,
    }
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
    pub(crate) fn supports_r4(&self) -> bool {
        r4_supported(self.gate_ty) && r4_supported(self.up_ty) && r4_supported(self.down_ty)
    }
}

// SAFETY: LayerMoERef holds immutable weight pointers whose backing GGUF mmap or OwnedCpuMoe buffers outlive use.
unsafe impl Send for LayerMoERef {}
// SAFETY: LayerMoERef pointers are strictly read-only and safe to share across CPU worker threads.
unsafe impl Sync for LayerMoERef {}

pub struct OwnedCpuMoe {
    pub moe: CpuMoeExperts,
    _gate: Box<[u8]>,
    _up: Box<[u8]>,
    _down: Box<[u8]>,
}

impl OwnedCpuMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn new_synthetic_layer(
        d: usize,
        ff: usize,
        n_exp: usize,
        g_ty: GgmlType,
        g_buf: Vec<u8>,
        u_ty: GgmlType,
        u_buf: Vec<u8>,
        d_ty: GgmlType,
        d_buf: Vec<u8>,
        use_r4: bool,
    ) -> Result<Self, String> {
        if d == 0 || ff == 0 || n_exp == 0 || d % QK_K != 0 || ff % QK_K != 0 {
            return Err(format!(
                "invalid synthetic MoE dimensions d={d} ff={ff} n_exp={n_exp}"
            ));
        }
        let gate_rb = g_ty.nbytes(d).map_err(|e| e.to_string())?;
        let up_rb = u_ty.nbytes(d).map_err(|e| e.to_string())?;
        let down_rb = d_ty.nbytes(ff).map_err(|e| e.to_string())?;
        let gate_mat_bytes = ff.checked_mul(gate_rb).ok_or("gate_mat overflow")?;
        let up_mat_bytes = ff.checked_mul(up_rb).ok_or("up_mat overflow")?;
        let down_mat_bytes = d.checked_mul(down_rb).ok_or("down_mat overflow")?;
        let need_g = n_exp.checked_mul(gate_mat_bytes).ok_or("gate_buf overflow")?;
        let need_u = n_exp.checked_mul(up_mat_bytes).ok_or("up_buf overflow")?;
        let need_d = n_exp.checked_mul(down_mat_bytes).ok_or("down_buf overflow")?;
        if g_buf.len() < need_g || u_buf.len() < need_u || d_buf.len() < need_d {
            return Err(format!(
                "synthetic MoE buffer too small: g={}/{need_g} u={}/{need_u} d={}/{need_d}",
                g_buf.len(),
                u_buf.len(),
                d_buf.len()
            ));
        }
        let gate_box = g_buf.into_boxed_slice();
        let up_box = u_buf.into_boxed_slice();
        let down_box = d_buf.into_boxed_slice();
        let r4_cache = if use_r4 {
            Some(R4ExpertCache::with_limits(1, n_exp, d, ff, usize::MAX, 1, 8))
        } else {
            None
        };
        let moe = CpuMoeExperts {
            layers: vec![LayerMoERef {
                gate_ptr: gate_box.as_ptr(),
                gate_ty: g_ty,
                gate_mat_bytes,
                up_ptr: up_box.as_ptr(),
                up_ty: u_ty,
                up_mat_bytes,
                down_ptr: down_box.as_ptr(),
                down_ty: d_ty,
                down_mat_bytes,
            }],
            n_embd: d,
            n_ff_exp: ff,
            top_k: 6,
            n_expert: n_exp,
            backing_is_dax: false,
            use_r4,
            r4_cache,
            r4_bg_prewarm: None,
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
            tok_counts: Vec::new(),
            tok_offsets: Vec::new(),
            tok_slots: Vec::new(),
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
        Ok(Self {
            moe,
            _gate: gate_box,
            _up: up_box,
            _down: down_box,
        })
    }
}

pub struct CpuMoeExperts {
    pub layers: Vec<LayerMoERef>,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    n_expert: usize,
    backing_is_dax: bool,
    use_r4: bool,
    r4_cache: Option<R4ExpertCache>,
    r4_bg_prewarm: Option<R4BgPrewarmHandle>,
    r4_reqs: Vec<(usize, usize)>,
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
    slot_meta: Vec<(usize, usize, usize)>,
    tok_counts: Vec<u32>,
    tok_offsets: Vec<u32>,
    tok_slots: Vec<(u32, f32)>,
    bg_args: Box<BgMoeArgs>,
    bg_in_flight: bool,
}

impl CpuMoeExperts {
    pub fn from_gguf(m: &GgufModel, cfg: &Dsv41Config, max_batch: usize) -> io::Result<Self> {
        let mut layers = Vec::with_capacity(cfg.block_count);
        let mut all_routed_dax = cfg.block_count > 0;
        for il in 0..cfg.block_count {
            let mut get_exp = |kind: &str| -> io::Result<(*const u8, GgmlType, usize)> {
                let name = format!("blk.{il}.ffn_{kind}_exps.weight");
                let info = m.tensor_info(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("missing {name}"))
                })?;
                if !expert_quant_support(info.ggml_type).cpu_raw {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!(
                            "{name} uses unsupported routed quant {:?} (supported: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS)",
                            info.ggml_type
                        ),
                    ));
                }
                let bytes = m.tensor_bytes(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("bad bytes {name}"))
                })?;
                if !m.tensor_is_dax(&name) {
                    all_routed_dax = false;
                }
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
            let mut cache =
                R4ExpertCache::new(cfg.block_count, cfg.n_expert, cfg.n_embd, cfg.n_ff_exp);
            cache.set_backing_is_dax(all_routed_dax);
            if use_r4_eager() {
                let descs: Vec<RawLayerDesc> = layers.iter().map(LayerMoERef::as_raw_desc).collect();
                // SAFETY: layers point into live mmap slices for the duration of repack_all_eager.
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
            backing_is_dax: all_routed_dax,
            use_r4: r4_on,
            r4_cache,
            r4_bg_prewarm: None,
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
            tok_counts: Vec::with_capacity(max_batch),
            tok_offsets: Vec::with_capacity(max_batch + 1),
            tok_slots: Vec::with_capacity(max_slots),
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

    pub fn set_use_r4(&mut self, enabled: bool) {
        self.use_r4 = enabled;
        if enabled && self.r4_cache.is_none() {
            let mut cache = R4ExpertCache::new(
                self.layers.len(),
                self.n_expert,
                self.n_embd,
                self.n_ff_exp,
            );
            cache.set_backing_is_dax(self.backing_is_dax);
            self.r4_cache = Some(cache);
        }
    }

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
        self.stop_r4_prewarm();
        let prev_evict = self
            .r4_cache
            .as_ref()
            .map(|c| (c.evict_min_age_epochs(), c.evict_cooldown_epochs()));
        let prev_cold = self
            .r4_cache
            .as_ref()
            .map(|c| (c.cold_hit_window_epochs(), c.cold_step_hit_cap()));
        let mut cache = R4ExpertCache::with_limits_mode_ext(
            self.layers.len(),
            self.n_expert,
            self.n_embd,
            self.n_ff_exp,
            max_bytes,
            min_hits,
            max_repack_nt,
            async_repack,
            iq1m_nolut,
        );
        cache.set_backing_is_dax(self.backing_is_dax);
        if let Some((min_age, cd)) = prev_evict {
            cache.set_evict_policy(min_age, cd);
        }
        if let Some((win, cap)) = prev_cold {
            cache.set_cold_tail_policy(win, cap);
        }
        self.r4_cache = Some(cache);
    }

    pub fn set_r4_evict_policy(&mut self, min_age_epochs: u64, cooldown_epochs: u64) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_evict_policy(min_age_epochs, cooldown_epochs);
        }
    }

    pub fn set_r4_cold_tail_policy(&mut self, window_epochs: u64, step_hit_cap: u32) {
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_cold_tail_policy(window_epochs, step_hit_cap);
        }
    }

    #[inline]
    pub fn backing_is_dax(&self) -> bool {
        self.backing_is_dax
    }

    pub fn set_backing_is_dax(&mut self, is_dax: bool) {
        self.backing_is_dax = is_dax;
        if let Some(ref mut cache) = self.r4_cache {
            cache.set_backing_is_dax(is_dax);
        }
    }

    pub fn shrink_r4_budget_bytes(&mut self, new_max_bytes: usize) -> bool {
        let shrunk = self
            .r4_cache
            .as_ref()
            .is_some_and(|c| c.shrink_budget_bytes(new_max_bytes));
        if self.r4_arena_bytes() >= new_max_bytes {
            self.stop_r4_prewarm();
        }
        shrunk
    }

    #[inline]
    pub fn r4_stats_snapshot(&self) -> R4CacheSnapshot {
        self.r4_cache
            .as_ref()
            .map_or_else(R4CacheSnapshot::default, R4ExpertCache::snapshot)
    }

    pub fn non_vram_r4_footprint_bytes(&self, per_layer_vram_slots: &[usize]) -> usize {
        let mut total = 0usize;
        for (il, lr) in self.layers.iter().enumerate() {
            let vram_n = per_layer_vram_slots.get(il).copied().unwrap_or(0);
            let cpu_n = self.n_expert.saturating_sub(vram_n);
            let per_exp = self
                .r4_expert_bytes(il)
                .unwrap_or(lr.gate_mat_bytes + lr.up_mat_bytes + lr.down_mat_bytes);
            total = total.saturating_add(cpu_n.saturating_mul(per_exp));
        }
        total
    }

    #[inline]
    pub fn recycle_r4_expert(&self, il: usize, eid: usize) -> bool {
        self.r4_cache
            .as_ref()
            .is_some_and(|c| c.recycle_slot_if_ready(il, eid))
    }

    pub fn stop_r4_prewarm(&mut self) {
        if let Some(handle) = self.r4_bg_prewarm.take() {
            handle.stop();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_r4_from_profile(
        &mut self,
        profile: &[u64],
        vram_resident_mask: &[bool],
        sync_budget_bytes: usize,
        sync_time_budget_ms: u64,
        bg_budget_bytes: usize,
        pool: &Dsv41CpuPool,
    ) -> (usize, usize) {
        self.stop_r4_prewarm();
        let n_layers = self.layers.len();
        let n_exp = self.n_expert;
        if !self.use_r4
            || profile.len() != n_layers * n_exp
            || vram_resident_mask.len() != n_layers * n_exp
        {
            return (0, 0);
        }
        let Some(ref cache) = self.r4_cache else {
            return (0, 0);
        };

        let mut ranked: Vec<(f64, usize, usize)> = Vec::new();
        for il in 0..n_layers {
            if !self.layers[il].supports_r4() {
                continue;
            }
            let row = &profile[il * n_exp..(il + 1) * n_exp];
            let layer_tot = row.iter().copied().sum::<u64>();
            if layer_tot == 0 {
                continue;
            }
            let inv_tot = 1.0f64 / (layer_tot as f64);
            for eid in 0..n_exp {
                if vram_resident_mask[il * n_exp + eid] {
                    continue;
                }
                let c = row[eid];
                if c > 0 {
                    ranked.push(((c as f64) * inv_tot, il, eid));
                }
            }
        }
        if ranked.is_empty() {
            return (0, 0);
        }
        ranked.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let descs: Vec<RawLayerDesc> = self.layers.iter().map(LayerMoERef::as_raw_desc).collect();
        let pairs: Vec<(usize, usize)> = ranked.iter().map(|&(_, il, eid)| (il, eid)).collect();

        let sync_cap = sync_budget_bytes.min(cache.budget_bytes());
        let bg_cap = bg_budget_bytes.min(cache.budget_bytes());
        let mut cursor = 0usize;
        let mut sync_repacked = 0usize;

        if sync_cap > 0 && sync_time_budget_ms > 0 {
            const PREWARM_BATCH: usize = 8;
            let skip_madvise = self.backing_is_dax;
            let prefetch_slice = |sl: &[(usize, usize)]| {
                if skip_madvise {
                    return;
                }
                for &(il, eid) in sl {
                    let lr = &descs[il];
                    // SAFETY: eid < n_expert and layer pointers span n_expert * mat_bytes in backing mmap.
                    unsafe {
                        madvise_willneed(lr.gate_ptr.add(eid * lr.gate_mat_bytes), lr.gate_mat_bytes);
                        madvise_willneed(lr.up_ptr.add(eid * lr.up_mat_bytes), lr.up_mat_bytes);
                        madvise_willneed(lr.down_ptr.add(eid * lr.down_mat_bytes), lr.down_mat_bytes);
                    }
                }
            };
            let t0 = Instant::now();
            let deadline = Duration::from_millis(sync_time_budget_ms);
            let first_end = PREWARM_BATCH.min(pairs.len());
            prefetch_slice(&pairs[..first_end]);
            while cursor < pairs.len() && cache.arena_bytes() < sync_cap && t0.elapsed() < deadline {
                let end = (cursor + PREWARM_BATCH).min(pairs.len());
                let next_end = (end + PREWARM_BATCH).min(pairs.len());
                if end < next_end {
                    prefetch_slice(&pairs[end..next_end]);
                }
                let batch = cache.claim_prewarm_pairs(&pairs[cursor..end], &descs, sync_cap);
                let claimed_n = batch.claimed_len();
                cursor = end;
                if claimed_n == 0 {
                    if cache.arena_bytes() >= sync_cap {
                        break;
                    }
                    continue;
                }
                pool.parallel_for(batch.total_items(), &batch, |b, idx| {
                    // SAFETY: each idx in 0..total_items targets a disjoint row-group range in ThpArena.
                    unsafe {
                        b.run_item(idx);
                    }
                });
                cache.publish_prewarm_batch(batch);
                sync_repacked += claimed_n;
            }
            if sync_repacked > 0 {
                cache.finalize_hugepages();
            }
        }

        let mut bg_queued = 0usize;
        if bg_cap > cache.arena_bytes() && cursor < pairs.len() && pool.n_threads() > 1 {
            let max_bg_pairs = n_layers.saturating_mul(n_exp);
            let rem: Vec<(usize, usize)> = pairs[cursor..]
                .iter()
                .copied()
                .filter(|&(il, eid)| !cache.is_ready(il, eid))
                .take(max_bg_pairs)
                .collect();
            bg_queued = rem.len();
            if !rem.is_empty() {
                // SAFETY: self.stop_r4_prewarm() runs in Dsv41Runtime::drop and CpuMoeExperts::drop before mmap unmap.
                self.r4_bg_prewarm =
                    unsafe { cache.start_bg_prewarm_ext(descs, rem, bg_cap, self.backing_is_dax) };
                if self.r4_bg_prewarm.is_some() {
                    pool.wake_idle_workers();
                } else {
                    bg_queued = 0;
                }
            }
        }

        (sync_repacked, bg_queued)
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

    #[inline]
    pub fn r4_slot_hits(&self, il: usize, eid: usize) -> u32 {
        if il >= self.layers.len() || eid >= self.n_expert {
            return 0;
        }
        self.r4_cache.as_ref().map_or(0, |c| c.slot_hits(il, eid))
    }

    #[inline]
    pub fn r4_expert_bytes(&self, il: usize) -> Option<usize> {
        let lr = self.layers.get(il)?;
        let desc = lr.as_raw_desc();
        self.r4_cache.as_ref()?.expert_r4_bytes(&desc)
    }

    fn prepare_r4_for_reqs(&mut self, il: usize, nt: usize, exec_pool: ExecPool<'_>) -> bool {
        self.r4_async_candidates.clear();
        if !self.use_r4 || !self.layers[il].supports_r4() {
            return false;
        }
        let Some(ref cache) = self.r4_cache else {
            return false;
        };

        let allow_repack = nt <= cache.max_repack_nt();
        if allow_repack {
            cache.advance_epoch();
        }
        if !allow_repack && cache.repacked_experts() == 0 {
            cache.record_stats(0, self.r4_reqs.len(), 0);
            return false;
        }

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
        let in_evict_mode = cache.arena_bytes().saturating_add(need_bytes) > cache.budget_bytes()
            && !cache.has_free_slots();
        let max_stage = if nt == 1 || in_evict_mode { 1usize } else { 2usize };

        self.r4_ptrs.clear();
        let mut any_r4 = false;
        let mut hits_cnt = 0usize;
        let mut cold_cnt = 0usize;
        let mut budget_cnt = 0usize;
        let mut cold_bypass_cnt = 0usize;
        let min_hits = cache.min_hits();
        let evict_min_hits = cache.evict_min_hits();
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
                let slot_h = cache.slot_hits(il, eid);
                if allow_repack && slot_h >= min_hits {
                    if in_evict_mode {
                        budget_cnt += 1;
                        if slot_h < evict_min_hits {
                            cold_bypass_cnt += 1;
                        }
                    } else {
                        cold_cnt += 1;
                    }
                } else {
                    cold_cnt += 1;
                    if allow_repack {
                        cold_bypass_cnt += 1;
                    }
                }
            }
        }
        cache.record_stats(hits_cnt, cold_cnt, budget_cnt);
        cache.record_cold_bypass(cold_bypass_cnt);
        any_r4
    }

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
                cache.record_raw_repack_reads(1);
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
        assert!(il < self.layers.len());
        assert_eq!(cur_f32.len(), nt * self.n_embd);
        assert_eq!(out_f32.len(), nt * self.n_embd);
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

    pub fn eval_cpu_jobs_m1_fused_fg(
        &mut self,
        il: usize,
        cur: &[f32],
        jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(!self.bg_in_flight, "bg CPU MoE still in flight");
        assert!(il < self.layers.len());
        assert_eq!(cur.len(), self.n_embd);
        assert_eq!(out.len(), self.n_embd);
        assert!(!jobs.is_empty() && jobs.len() <= 16);
        assert!(jobs
            .iter()
            .all(|(eid, p)| *eid < self.n_expert && p.len() == 1 && p[0].0 == 0));
        self.eval_cpu_jobs_m1_fused(il, cur, jobs, clamp, out, ExecPool::Fg(pool));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_cpu_jobs_bg_sync(
        &mut self,
        il: usize,
        cur: &[f32],
        nt: usize,
        jobs: &[(usize, Vec<(usize, f32)>)],
        clamp: f32,
        out: &mut [f32],
        pool: &Dsv41CpuPool,
    ) {
        assert!(il < self.layers.len());
        assert_eq!(cur.len(), nt * self.n_embd);
        assert_eq!(out.len(), nt * self.n_embd);
        assert!(jobs.iter().all(|(eid, pairs)| {
            *eid < self.n_expert && pairs.iter().all(|&(t, _)| t < nt)
        }));
        // SAFETY: cur, jobs, and out remain borrowed and unaliased until wait_cpu_jobs_bg completes.
        unsafe {
            self.eval_cpu_jobs_bg(il, cur, nt, jobs, clamp, out, pool);
        }
        self.wait_cpu_jobs_bg(pool);
    }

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
            // SAFETY: each index t < nt owns disjoint cur_f32 and q8_x slices.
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

        self.flat_pairs.clear();
        self.sub_batches.clear();
        self.slot_meta.clear();
        self.r4_reqs.clear();
        let mut has_mt = false;
        let mut max_sb_m = 0usize;
        let fuse_stage1 = ff % QK_K == 0;
        for (eid, pairs) in cpu_jobs {
            for ch in pairs.chunks(MAX_PACKED_M) {
                let off = self.flat_pairs.len();
                self.flat_pairs.extend_from_slice(ch);
                let m = ch.len();
                if m > 1 {
                    has_mt = true;
                }
                if m > max_sb_m {
                    max_sb_m = m;
                }
                self.sub_batches.push(SubBatch {
                    eid: *eid,
                    m,
                    toks_off: off,
                    mid_off: 0,
                });
            }
        }
        if self.sub_batches.is_empty() {
            out_f32.fill(0.0);
            return;
        }
        if self.sub_batches.len() > 1 && has_mt {
            self.sub_batches.sort_unstable_by(|a, b| b.m.cmp(&a.m).then_with(|| a.eid.cmp(&b.eid)));
        }
        let mut slot_toks = 0usize;
        for sb in &mut self.sub_batches {
            sb.mid_off = slot_toks;
            self.r4_reqs.push((sb.eid, sb.m));
            if !fuse_stage1 {
                for local_t in 0..sb.m {
                    self.slot_meta.push((slot_toks, sb.m, local_t));
                }
            }
            slot_toks += sb.m;
        }
        if slot_toks == 0 {
            out_f32.fill(0.0);
            return;
        }
        let use_fused_down_mt = nt <= 8 && max_sb_m <= 8;
        let n_workers = exec_pool.n_workers();
        let total_gu_blks_est = self.sub_batches.len() * nb_ff;
        let use_stage1_sub64 = fuse_stage1
            && max_sb_m <= 8
            && (total_gu_blks_est < 3 * n_workers
                || (nt <= 8
                    && total_gu_blks_est <= 256
                    && total_gu_blks_est % n_workers != 0));
        if slot_toks * nb_ff > self.q8_mid.len() {
            self.q8_mid.resize(slot_toks * nb_ff, BlockQ8K::default());
        }
        if !use_fused_down_mt && slot_toks * d > self.down_buf.len() {
            self.down_buf.resize(slot_toks * d, 0.0);
        }
        if (!fuse_stage1 || use_stage1_sub64) && slot_toks * ff > self.gate_buf.len() {
            self.gate_buf.resize(slot_toks * ff, 0.0);
            if !fuse_stage1 {
                self.up_buf.resize(slot_toks * ff, 0.0);
            }
        }
        if has_mt && slot_toks * nb_x > self.q8_x_packed.len() {
            self.q8_x_packed.resize(slot_toks * nb_x, BlockQ8K::default());
        }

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
                // SAFETY: each sub_batch owns a disjoint mid_off range in q8_x_packed.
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

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).unwrap();
        let rb_up = lr.up_ty.nbytes(d).unwrap();
        let rb_down = lr.down_ty.nbytes(ff).unwrap();
        let iq1m_nolut = self.r4_iq1m_nolut();

        if fuse_stage1 {
            let r4_gate_blk = r4_block_bytes_ext(lr.gate_ty, iq1m_nolut).unwrap_or(0);
            let r4_up_blk = r4_block_bytes_ext(lr.up_ty, iq1m_nolut).unwrap_or(0);
            let n_sb = self.sub_batches.len();
            let total_gu_blks = n_sb * nb_ff;
            let mut stack_ord = [0usize; 64];
            let mut heap_ord = if n_sb > 64 { vec![0usize; n_sb] } else { Vec::new() };
            let ord_mut: &mut [usize] = if n_sb <= 64 {
                &mut stack_ord[..n_sb]
            } else {
                &mut heap_ord[..n_sb]
            };
            for (i, slot) in ord_mut.iter_mut().enumerate() {
                *slot = i;
            }
            if use_r4_layer && n_sb > 1 {
                let r4_ptrs_ref = &self.r4_ptrs;
                let sbs_ref = &self.sub_batches;
                ord_mut.sort_unstable_by(|&a, &b| {
                    let a_r4 = r4_ptrs_ref[a].is_valid();
                    let b_r4 = r4_ptrs_ref[b].is_valid();
                    a_r4.cmp(&b_r4)
                        .then_with(|| sbs_ref[b].m.cmp(&sbs_ref[a].m))
                        .then_with(|| a.cmp(&b))
                });
            }
            let stage1_order: &[usize] = ord_mut;
            if use_stage1_sub64 {
                const CHUNK_GU: usize = 64;
                const SUB_PER_BLK: usize = QK_K / CHUNK_GU;
                let stack_done: [AtomicU8; 256] = core::array::from_fn(|_| AtomicU8::new(0));
                let heap_done: Vec<AtomicU8> = if total_gu_blks > 256 {
                    (0..total_gu_blks).map(|_| AtomicU8::new(0)).collect()
                } else {
                    Vec::new()
                };
                let done_slice: &[AtomicU8] = if total_gu_blks <= 256 {
                    &stack_done[..total_gu_blks]
                } else {
                    &heap_done[..total_gu_blks]
                };
                struct FusedStage1SubCtx<'a> {
                    lr: &'a LayerMoERef,
                    use_r4: bool,
                    iq1m_nolut: bool,
                    r4_ptrs: &'a [R4ExpertPtrs],
                    r4_gate_blk: usize,
                    r4_up_blk: usize,
                    rb_gate: usize,
                    rb_up: usize,
                    ff: usize,
                    nb_x: usize,
                    nb_ff: usize,
                    clamp: f32,
                    stage1_order: &'a [usize],
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_x_ptr: usize,
                    q8_x_packed_ptr: usize,
                    gate_ptr: usize,
                    q8_mid_ptr: usize,
                    done_cnt: &'a [AtomicU8],
                }
                let sctx = FusedStage1SubCtx {
                    lr,
                    use_r4: use_r4_layer,
                    iq1m_nolut,
                    r4_ptrs: &self.r4_ptrs,
                    r4_gate_blk,
                    r4_up_blk,
                    rb_gate,
                    rb_up,
                    ff,
                    nb_x,
                    nb_ff,
                    clamp,
                    stage1_order,
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                    gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                    q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                    done_cnt: done_slice,
                };
                exec_pool.parallel_for(total_gu_blks * SUB_PER_BLK, &sctx, |c, item| {
                    let blk_global = item / SUB_PER_BLK;
                    let sub = item % SUB_PER_BLK;
                    let ord = blk_global / c.nb_ff;
                    let sb_idx = c.stage1_order[ord];
                    let blk = blk_global % c.nb_ff;
                    let sb = &c.sub_batches[sb_idx];
                    let m = sb.m;
                    let r0 = blk * QK_K + sub * CHUNK_GU;
                    let r1 = r0 + CHUNK_GU;
                    let mut g_uninit = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                    let mut u_uninit = core::mem::MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit();
                    let g_ptr = g_uninit.as_mut_ptr() as *mut f32;
                    let u_ptr = u_uninit.as_mut_ptr() as *mut f32;
                    let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                    // SAFETY: each (sb_idx, blk, sub) owns disjoint gate_buf sub-ranges, writes all m * CHUNK_GU floats before read, and atomic counter guards block quantization.
                    unsafe {
                        if m == 1 {
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, CHUNK_GU);
                            let u_sl = core::slice::from_raw_parts_mut(u_ptr, CHUNK_GU);
                            if rp.is_valid() {
                                matmul_r4_m1_slice_ext(c.lr.gate_ty, rp.gate_ptr, c.nb_x, r0, r1, y0, g_sl, c.iq1m_nolut);
                                matmul_r4_m1_slice_ext(c.lr.up_ty, rp.up_ptr, c.nb_x, r0, r1, y0, u_sl, c.iq1m_nolut);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, y0, g_sl);
                                matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, y0, u_sl);
                            }
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            let dst = (c.gate_ptr as *mut f32).add(sb.mid_off * c.ff + r0);
                            core::ptr::copy_nonoverlapping(g_sl.as_ptr(), dst, CHUNK_GU);
                            if c.done_cnt[blk_global].fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                                let blk_sl = core::slice::from_raw_parts(
                                    (c.gate_ptr as *const f32).add(sb.mid_off * c.ff + blk * QK_K),
                                    QK_K,
                                );
                                let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk);
                                quantize_row_q8_k(blk_sl, core::slice::from_mut(q_dst));
                            }
                        } else {
                            let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                            if rp.is_valid() {
                                let rg0 = r0 / 4;
                                matmul_r4_packed_ptr_ext(c.lr.gate_ty, rp.gate_ptr.add(rg0 * c.nb_x * c.r4_gate_blk), c.nb_x, 0, CHUNK_GU, packed, m, g_ptr, CHUNK_GU, c.iq1m_nolut);
                                matmul_r4_packed_ptr_ext(c.lr.up_ty, rp.up_ptr.add(rg0 * c.nb_x * c.r4_up_blk), c.nb_x, 0, CHUNK_GU, packed, m, u_ptr, CHUNK_GU, c.iq1m_nolut);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_packed_tile_ptr(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, packed, c.nb_x, m, g_ptr, CHUNK_GU);
                                matmul_rows_packed_tile_ptr(c.lr.up_ty, u_mat, c.rb_up, r0, r1, packed, c.nb_x, m, u_ptr, CHUNK_GU);
                            }
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, m * CHUNK_GU);
                            let u_sl = core::slice::from_raw_parts(u_ptr, m * CHUNK_GU);
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            for local_t in 0..m {
                                let dst = (c.gate_ptr as *mut f32).add((sb.mid_off + local_t) * c.ff + r0);
                                core::ptr::copy_nonoverlapping(g_sl.as_ptr().add(local_t * CHUNK_GU), dst, CHUNK_GU);
                            }
                            if c.done_cnt[blk_global].fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                                let dst_blk = (c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk * m);
                                let mut q_one = [BlockQ8K::default(); 1];
                                for local_t in 0..m {
                                    let blk_sl = core::slice::from_raw_parts(
                                        (c.gate_ptr as *const f32).add((sb.mid_off + local_t) * c.ff + blk * QK_K),
                                        QK_K,
                                    );
                                    quantize_row_q8_k(blk_sl, &mut q_one);
                                    *dst_blk.add(local_t) = q_one[0];
                                }
                            }
                        }
                    }
                });
            } else {
                struct FusedStage1Ctx<'a> {
                    lr: &'a LayerMoERef,
                    use_r4: bool,
                    iq1m_nolut: bool,
                    r4_ptrs: &'a [R4ExpertPtrs],
                    r4_gate_blk: usize,
                    r4_up_blk: usize,
                    rb_gate: usize,
                    rb_up: usize,
                    nb_x: usize,
                    nb_ff: usize,
                    clamp: f32,
                    stage1_order: &'a [usize],
                    sub_batches: &'a [SubBatch],
                    flat_pairs: &'a [(usize, f32)],
                    q8_x_ptr: usize,
                    q8_x_packed_ptr: usize,
                    q8_mid_ptr: usize,
                }
                let gu_ctx = FusedStage1Ctx {
                    lr,
                    use_r4: use_r4_layer,
                    iq1m_nolut,
                    r4_ptrs: &self.r4_ptrs,
                    r4_gate_blk,
                    r4_up_blk,
                    rb_gate,
                    rb_up,
                    nb_x,
                    nb_ff,
                    clamp,
                    stage1_order,
                    sub_batches: &self.sub_batches,
                    flat_pairs: &self.flat_pairs,
                    q8_x_ptr: self.q8_x.as_ptr() as usize,
                    q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                    q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                };
                exec_pool.parallel_for(total_gu_blks, &gu_ctx, |c, item| {
                    let ord = item / c.nb_ff;
                    let sb_idx = c.stage1_order[ord];
                    let blk = item % c.nb_ff;
                    let sb = &c.sub_batches[sb_idx];
                    let m = sb.m;
                    let r0 = blk * QK_K;
                    let r1 = r0 + QK_K;
                    let mut g_uninit = core::mem::MaybeUninit::<[f32; MAX_PACKED_M * QK_K]>::uninit();
                    let mut u_uninit = core::mem::MaybeUninit::<[f32; MAX_PACKED_M * QK_K]>::uninit();
                    let g_ptr = g_uninit.as_mut_ptr() as *mut f32;
                    let u_ptr = u_uninit.as_mut_ptr() as *mut f32;
                    let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                    // SAFETY: each (sb_idx, blk) owns disjoint q8_mid blocks and writes all m * QK_K tile floats before read.
                    unsafe {
                        if m == 1 {
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, QK_K);
                            let u_sl = core::slice::from_raw_parts_mut(u_ptr, QK_K);
                            if rp.is_valid() {
                                matmul_r4_m1_slice_ext(c.lr.gate_ty, rp.gate_ptr, c.nb_x, r0, r1, y0, g_sl, c.iq1m_nolut);
                                matmul_r4_m1_slice_ext(c.lr.up_ty, rp.up_ptr, c.nb_x, r0, r1, y0, u_sl, c.iq1m_nolut);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, y0, g_sl);
                                matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, y0, u_sl);
                            }
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk);
                            quantize_row_q8_k(g_sl, core::slice::from_mut(q_dst));
                        } else {
                            let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                            if rp.is_valid() {
                                let rg0 = r0 / 4;
                                matmul_r4_packed_ptr_ext(c.lr.gate_ty, rp.gate_ptr.add(rg0 * c.nb_x * c.r4_gate_blk), c.nb_x, 0, QK_K, packed, m, g_ptr, QK_K, c.iq1m_nolut);
                                matmul_r4_packed_ptr_ext(c.lr.up_ty, rp.up_ptr.add(rg0 * c.nb_x * c.r4_up_blk), c.nb_x, 0, QK_K, packed, m, u_ptr, QK_K, c.iq1m_nolut);
                            } else {
                                let g_mat = core::slice::from_raw_parts(c.lr.gate_ptr.add(sb.eid * c.lr.gate_mat_bytes), c.lr.gate_mat_bytes);
                                let u_mat = core::slice::from_raw_parts(c.lr.up_ptr.add(sb.eid * c.lr.up_mat_bytes), c.lr.up_mat_bytes);
                                matmul_rows_packed_tile_ptr(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, packed, c.nb_x, m, g_ptr, QK_K);
                                matmul_rows_packed_tile_ptr(c.lr.up_ty, u_mat, c.rb_up, r0, r1, packed, c.nb_x, m, u_ptr, QK_K);
                            }
                            let g_sl = core::slice::from_raw_parts_mut(g_ptr, m * QK_K);
                            let u_sl = core::slice::from_raw_parts(u_ptr, m * QK_K);
                            swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
                            let dst_blk = (c.q8_mid_ptr as *mut BlockQ8K).add(sb.mid_off * c.nb_ff + blk * m);
                            let mut q_one = [BlockQ8K::default(); 1];
                            for local_t in 0..m {
                                quantize_row_q8_k(&g_sl[local_t * QK_K..(local_t + 1) * QK_K], &mut q_one);
                                *dst_blk.add(local_t) = q_one[0];
                            }
                        }
                    }
                });
            }
        } else {
            let chunk_ff = if self.sub_batches.len() >= 16 { 128usize } else { 64usize };
            let ff_chunks_per_sb = (ff + chunk_ff - 1) / chunk_ff;
            let total_gu_items = self.sub_batches.len() * 2 * ff_chunks_per_sb;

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
                flat_pairs: &'a [(usize, f32)],
                q8_x_ptr: usize,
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
                flat_pairs: &self.flat_pairs,
                q8_x_ptr: self.q8_x.as_ptr() as usize,
                q8_x_packed_ptr: self.q8_x_packed.as_ptr() as usize,
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                up_ptr: self.up_buf.as_mut_ptr() as usize,
            };
            // SAFETY: each (sb_idx, is_up, ci) owns disjoint output slices in gate_buf / up_buf.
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
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let out_sl = core::slice::from_raw_parts_mut(out_p.add(r0), r1 - r0);
                            matmul_r4_m1_slice_ext(
                                ty,
                                r4_p,
                                c.nb_x,
                                r0,
                                r1,
                                y0,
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
                            let tok = c.flat_pairs[sb.toks_off].0;
                            let y0 = core::slice::from_raw_parts(
                                (c.q8_x_ptr as *const BlockQ8K).add(tok * c.nb_x),
                                c.nb_x,
                            );
                            let ys = [y0];
                            matmul_rows_mt_ptr(ty, mat, rb, r0, r1, &ys, out_p, c.ff);
                        }
                    }
                }
            });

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
                // SAFETY: each slot owns disjoint gate_buf, up_buf, and q8_mid entries.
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
                        swiglu_clamp_inplace(g_sl, u_sl, c.clamp);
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
                    swiglu_clamp_inplace(g_sl, u_sl, clamp);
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
        }

        if use_fused_down_mt {
            const DN_CHUNK: usize = 128;
            let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK);
            let r4_down_blk = r4_block_bytes_ext(lr.down_ty, iq1m_nolut).unwrap_or(0);
            struct FusedDownMtCtx<'a> {
                lr: &'a LayerMoERef,
                use_r4: bool,
                iq1m_nolut: bool,
                r4_ptrs: &'a [R4ExpertPtrs],
                r4_down_blk: usize,
                rb_down: usize,
                nt: usize,
                d: usize,
                nb_ff: usize,
                down_plan: DownRowPlan,
                sub_batches: &'a [SubBatch],
                flat_pairs: &'a [(usize, f32)],
                q8_mid_ptr: usize,
                out_ptr: usize,
            }
            let dctx = FusedDownMtCtx {
                lr,
                use_r4: use_r4_layer,
                iq1m_nolut,
                r4_ptrs: &self.r4_ptrs,
                r4_down_blk,
                rb_down,
                nt,
                d,
                nb_ff,
                down_plan,
                sub_batches: &self.sub_batches,
                flat_pairs: &self.flat_pairs,
                q8_mid_ptr: self.q8_mid.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(down_plan.n_chunks, &dctx, |c, ci| {
                let (r0, r1) = c.down_plan.range(ci);
                let len = r1 - r0;
                let mut acc_uninit = core::mem::MaybeUninit::<[[f32; DN_CHUNK]; 8]>::uninit();
                let mut tmp_uninit = core::mem::MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit();
                let acc_base = acc_uninit.as_mut_ptr() as *mut f32;
                let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
                // SAFETY: each ci owns disjoint [r0..r1) columns across all nt output rows, zeros acc[0..nt][0..len], and initializes tmp[0..m][0..len] before read.
                unsafe {
                    for t in 0..c.nt {
                        core::ptr::write_bytes(acc_base.add(t * DN_CHUNK), 0, len);
                    }
                    for (sb_idx, sb) in c.sub_batches.iter().enumerate() {
                        #[cfg(target_arch = "x86_64")]
                        if sb_idx + 1 < c.sub_batches.len() {
                            let next_sb = &c.sub_batches[sb_idx + 1];
                            let next_rp = if c.use_r4 {
                                c.r4_ptrs[sb_idx + 1]
                            } else {
                                R4ExpertPtrs::default()
                            };
                            if next_rp.is_valid() {
                                let rg0 = r0 / 4;
                                let p = next_rp.down_ptr.add(rg0 * c.nb_ff * c.r4_down_blk) as *const i8;
                                let n_pf = (c.nb_ff * c.r4_down_blk).min(256);
                                let mut off = 0usize;
                                while off < n_pf {
                                    core::arch::x86_64::_mm_prefetch(p.add(off), core::arch::x86_64::_MM_HINT_T1);
                                    off += 64;
                                }
                            } else {
                                let next_mat = c.lr.down_ptr.add(next_sb.eid * c.lr.down_mat_bytes);
                                let n_pf = len.min(4);
                                for dr in 0..n_pf {
                                    core::arch::x86_64::_mm_prefetch(
                                        next_mat.add((r0 + dr) * c.rb_down) as *const i8,
                                        core::arch::x86_64::_MM_HINT_T1,
                                    );
                                }
                            }
                        }
                        let m = sb.m;
                        let packed = (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                        let rp = if c.use_r4 { c.r4_ptrs[sb_idx] } else { R4ExpertPtrs::default() };
                        if rp.is_valid() {
                            if m == 1 {
                                let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                matmul_r4_m1_slice_ext(
                                    c.lr.down_ty,
                                    rp.down_ptr,
                                    c.nb_ff,
                                    r0,
                                    r1,
                                    y_mid,
                                    tmp_sl,
                                    c.iq1m_nolut,
                                );
                            } else {
                                let rg0 = r0 / 4;
                                matmul_r4_packed_ptr_ext(
                                    c.lr.down_ty,
                                    rp.down_ptr.add(rg0 * c.nb_ff * c.r4_down_blk),
                                    c.nb_ff,
                                    0,
                                    len,
                                    packed,
                                    m,
                                    tmp_ptr,
                                    DN_CHUNK,
                                    c.iq1m_nolut,
                                );
                            }
                        } else {
                            let mat = core::slice::from_raw_parts(
                                c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                                c.lr.down_mat_bytes,
                            );
                            if m == 1 {
                                let y_mid = core::slice::from_raw_parts(packed, c.nb_ff);
                                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                                matmul_rows_m1_slice(
                                    c.lr.down_ty,
                                    mat,
                                    c.rb_down,
                                    r0,
                                    r1,
                                    y_mid,
                                    tmp_sl,
                                );
                            } else {
                                matmul_rows_packed_tile_ptr(
                                    c.lr.down_ty,
                                    mat,
                                    c.rb_down,
                                    r0,
                                    r1,
                                    packed,
                                    c.nb_ff,
                                    m,
                                    tmp_ptr,
                                    DN_CHUNK,
                                );
                            }
                        }
                        for local_t in 0..m {
                            let (tok, w) = c.flat_pairs[sb.toks_off + local_t];
                            fmadd_scaled_f32(
                                acc_base.add(tok * DN_CHUNK),
                                tmp_ptr.add(local_t * DN_CHUNK),
                                w,
                                len,
                            );
                        }
                    }
                    let out_p = c.out_ptr as *mut f32;
                    for t in 0..c.nt {
                        core::ptr::copy_nonoverlapping(
                            acc_base.add(t * DN_CHUNK),
                            out_p.add(t * c.d + r0),
                            len,
                        );
                    }
                }
            });

            self.stage_async_r4_candidates(il, exec_pool);
            return;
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

        if self.tok_counts.len() < nt {
            self.tok_counts.resize(nt, 0);
        }
        self.tok_counts[..nt].fill(0);
        for &(t, _) in &self.flat_pairs {
            self.tok_counts[t] += 1;
        }
        if self.tok_offsets.len() < nt + 1 {
            self.tok_offsets.resize(nt + 1, 0);
        }
        let mut acc_off = 0u32;
        for t in 0..nt {
            self.tok_offsets[t] = acc_off;
            acc_off += self.tok_counts[t];
            self.tok_counts[t] = self.tok_offsets[t];
        }
        self.tok_offsets[nt] = acc_off;
        if self.tok_slots.len() < slot_toks {
            self.tok_slots.resize(slot_toks, (0, 0.0));
        }
        for sb in &self.sub_batches {
            for local_t in 0..sb.m {
                let (t, w) = self.flat_pairs[sb.toks_off + local_t];
                let pos = self.tok_counts[t] as usize;
                self.tok_counts[t] += 1;
                self.tok_slots[pos] = ((sb.mid_off + local_t) as u32, w);
            }
        }

        if nt >= 2 {
            let tok_chunk = if nt >= 64 { 16usize } else { 1usize };
            let n_tok_chunks = (nt + tok_chunk - 1) / tok_chunk;
            struct TokScatterCtx<'a> {
                tok_offsets: &'a [u32],
                tok_slots: &'a [(u32, f32)],
                down_ptr: usize,
                out_ptr: usize,
                d: usize,
                nt: usize,
                tok_chunk: usize,
            }
            let sctx = TokScatterCtx {
                tok_offsets: &self.tok_offsets[..=nt],
                tok_slots: &self.tok_slots[..slot_toks],
                down_ptr: self.down_buf.as_ptr() as usize,
                out_ptr: out_f32.as_mut_ptr() as usize,
                d,
                nt,
                tok_chunk,
            };
            // SAFETY: each token t owns a disjoint d-element row in out_f32 and reads valid down_buf slots.
            exec_pool.parallel_for(n_tok_chunks, &sctx, |c, ci| unsafe {
                let t0 = ci * c.tok_chunk;
                let t1 = (t0 + c.tok_chunk).min(c.nt);
                let out_p = c.out_ptr as *mut f32;
                let dn_p = c.down_ptr as *const f32;
                for t in t0..t1 {
                    let s0 = c.tok_offsets[t] as usize;
                    let s1 = c.tok_offsets[t + 1] as usize;
                    let dst = out_p.add(t * c.d);
                    if s0 == s1 {
                        core::ptr::write_bytes(dst, 0, c.d);
                    } else {
                        let (slot0, w0) = c.tok_slots[s0];
                        scale_copy_f32(dst, dn_p.add((slot0 as usize) * c.d), w0, c.d);
                        for k in (s0 + 1)..s1 {
                            let (sk, wk) = c.tok_slots[k];
                            fmadd_scaled_f32(dst, dn_p.add((sk as usize) * c.d), wk, c.d);
                        }
                    }
                }
            });
        } else {
            let out_p = out_f32.as_mut_ptr();
            let dn_p = self.down_buf.as_ptr();
            // SAFETY: tok_offsets and tok_slots index within out_f32 (nt * d) and down_buf (slot_toks * d).
            unsafe {
                for t in 0..nt {
                    let s0 = self.tok_offsets[t] as usize;
                    let s1 = self.tok_offsets[t + 1] as usize;
                    let dst = out_p.add(t * d);
                    if s0 == s1 {
                        core::ptr::write_bytes(dst, 0, d);
                    } else {
                        let (slot0, w0) = self.tok_slots[s0];
                        scale_copy_f32(dst, dn_p.add((slot0 as usize) * d), w0, d);
                        for k in (s0 + 1)..s1 {
                            let (sk, wk) = self.tok_slots[k];
                            fmadd_scaled_f32(dst, dn_p.add((sk as usize) * d), wk, d);
                        }
                    }
                }
            }
        }

        self.stage_async_r4_candidates(il, exec_pool);
    }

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
        let mut stage1_order = [0usize; 16];
        for j in 0..n_cpu {
            stage1_order[j] = j;
        }
        if use_r4_layer && n_cpu > 1 {
            let r4_ptrs_ref = &self.r4_ptrs;
            stage1_order[..n_cpu].sort_unstable_by(|&a, &b| {
                r4_ptrs_ref[a]
                    .is_valid()
                    .cmp(&r4_ptrs_ref[b].is_valid())
                    .then_with(|| a.cmp(&b))
            });
        }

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
                stage1_order: [usize; 16],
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
                stage1_order,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(total_blks, &ctx, |c, item| unsafe {
                let ord = item / c.nb_ff;
                let j = c.stage1_order[ord];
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
                swiglu_clamp_inplace(&mut g_tmp, &u_tmp, c.clamp);
                let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(j * c.nb_ff + blk);
                quantize_row_q8_k(&g_tmp, core::slice::from_mut(q_dst));
            });
        } else {
            const CHUNK_GU: usize = 64;
            const SUB_PER_BLK: usize = QK_K / CHUNK_GU;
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
                stage1_order: [usize; 16],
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
                stage1_order,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
                done_cnt: done_slice,
            };
            exec_pool.parallel_for(total_blks * SUB_PER_BLK, &ctx, |c, item| unsafe {
                let blk_global = item / SUB_PER_BLK;
                let sub = item % SUB_PER_BLK;
                let ord = blk_global / c.nb_ff;
                let j = c.stage1_order[ord];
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
                swiglu_clamp_inplace(&mut g_tmp, &u_tmp, c.clamp);
                let dst = (c.gate_ptr as *mut f32).add(j * c.ff + r0);
                core::ptr::copy_nonoverlapping(g_tmp.as_ptr(), dst, CHUNK_GU);
                if c.done_cnt[blk_global].fetch_add(1, Ordering::AcqRel) == (SUB_PER_BLK as u8 - 1) {
                    let blk_sl = core::slice::from_raw_parts(
                        (c.gate_ptr as *const f32).add(j * c.ff + blk * QK_K),
                        QK_K,
                    );
                    let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(j * c.nb_ff + blk);
                    quantize_row_q8_k(blk_sl, core::slice::from_mut(q_dst));
                }
            });
        }

        const DN_CHUNK_M1: usize = 128;
        let down_plan = DownRowPlan::new(d, n_workers, DN_CHUNK_M1);
        #[cfg(target_arch = "x86_64")]
        let r4_down_blk = r4_block_bytes_ext(lr.down_ty, iq1m_nolut).unwrap_or(0);
        struct FusedDownCtx<'a> {
            lr: &'a LayerMoERef,
            use_r4: bool,
            iq1m_nolut: bool,
            r4_ptrs: &'a [R4ExpertPtrs],
            #[cfg(target_arch = "x86_64")]
            r4_down_blk: usize,
            rb_down: usize,
            nb_ff: usize,
            down_plan: DownRowPlan,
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
            #[cfg(target_arch = "x86_64")]
            r4_down_blk,
            rb_down,
            nb_ff,
            down_plan,
            n_cpu,
            exp_list,
            q8_mid_ptr: self.q8_mid.as_ptr() as usize,
            out_ptr: out_f32.as_mut_ptr() as usize,
        };
        exec_pool.parallel_for(down_plan.n_chunks, &dctx, |c, ci| unsafe {
            let (r0, r1) = c.down_plan.range(ci);
            let len = r1 - r0;
            let mut acc_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
            let mut tmp_uninit = core::mem::MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit();
            let acc_ptr = acc_uninit.as_mut_ptr() as *mut f32;
            let tmp_ptr = tmp_uninit.as_mut_ptr() as *mut f32;
            for j in 0..c.n_cpu {
                #[cfg(target_arch = "x86_64")]
                if j + 1 < c.n_cpu {
                    let next_rp = if c.use_r4 {
                        c.r4_ptrs[j + 1]
                    } else {
                        R4ExpertPtrs::default()
                    };
                    if next_rp.is_valid() {
                        let rg0 = r0 / 4;
                        let p = next_rp.down_ptr.add(rg0 * c.nb_ff * c.r4_down_blk) as *const i8;
                        let n_pf = (c.nb_ff * c.r4_down_blk).min(256);
                        let mut off = 0usize;
                        while off < n_pf {
                            core::arch::x86_64::_mm_prefetch(p.add(off), core::arch::x86_64::_MM_HINT_T1);
                            off += 64;
                        }
                    } else {
                        let next_eid = c.exp_list[j + 1].0;
                        let next_mat = c.lr.down_ptr.add(next_eid * c.lr.down_mat_bytes);
                        let n_pf = len.min(4);
                        for dr in 0..n_pf {
                            core::arch::x86_64::_mm_prefetch(
                                next_mat.add((r0 + dr) * c.rb_down) as *const i8,
                                core::arch::x86_64::_MM_HINT_T1,
                            );
                        }
                    }
                }
                let (eid, w) = c.exp_list[j];
                let y_mid = core::slice::from_raw_parts(
                    (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                    c.nb_ff,
                );
                let tmp_sl = core::slice::from_raw_parts_mut(tmp_ptr, len);
                let rp = if c.use_r4 { c.r4_ptrs[j] } else { R4ExpertPtrs::default() };
                if rp.is_valid() {
                    matmul_r4_m1_slice_ext(
                        c.lr.down_ty,
                        rp.down_ptr,
                        c.nb_ff,
                        r0,
                        r1,
                        y_mid,
                        tmp_sl,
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
                        tmp_sl,
                    );
                }
                if j == 0 {
                    scale_copy_f32(acc_ptr, tmp_sl.as_ptr(), w, len);
                } else {
                    fmadd_scaled_f32(acc_ptr, tmp_sl.as_ptr(), w, len);
                }
            }
            let dst = (c.out_ptr as *mut f32).add(r0);
            core::ptr::copy_nonoverlapping(acc_ptr, dst, len);
        });

        self.stage_async_r4_candidates(il, exec_pool);
    }
}

impl Drop for CpuMoeExperts {
    fn drop(&mut self) {
        self.stop_r4_prewarm();
    }
}
