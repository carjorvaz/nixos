//! Single-barrier CPU routed MoE execution (`IQ1_M` / `IQ2_XXS` / `IQ2_XS`) over 12 Cascade Lake cores.

use std::collections::BTreeMap;
use std::io;
use std::sync::OnceLock;

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::{
    matmul_rows_m1_slice, matmul_rows_mt_ptr, matmul_rows_packed_ptr, Dsv41CpuPool, PoolRef,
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

unsafe impl Send for LayerMoERef {}
unsafe impl Sync for LayerMoERef {}

pub struct CpuMoeExperts {
    pub layers: Vec<LayerMoERef>,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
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

        let nb_x = cfg.n_embd / QK_K;
        let nb_ff = cfg.n_ff_exp / QK_K;
        let max_slots = max_batch * cfg.n_expert_used;
        Ok(Self {
            layers,
            n_embd: cfg.n_embd,
            n_ff_exp: cfg.n_ff_exp,
            top_k: cfg.n_expert_used,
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

        if has_mt {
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

        struct GateUpCtx<'a> {
            lr: &'a LayerMoERef,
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
                let (ty, base, mb, rb, out_base) = if !is_up {
                    (c.lr.gate_ty, c.lr.gate_ptr, c.lr.gate_mat_bytes, c.rb_gate, c.gate_ptr)
                } else {
                    (c.lr.up_ty, c.lr.up_ptr, c.lr.up_mat_bytes, c.rb_up, c.up_ptr)
                };
                let mat = core::slice::from_raw_parts(base.add(sb.eid * mb), mb);
                let out_p = (out_base as *mut f32).add(sb.mid_off * c.ff);
                if sb.m > 1 {
                    let packed = (c.q8_x_packed_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_x);
                    matmul_rows_packed_ptr(ty, mat, rb, r0, r1, packed, c.nb_x, sb.m, out_p, c.ff);
                } else {
                    let ys = &c.ys_x[sb.toks_off..sb.toks_off + 1];
                    matmul_rows_mt_ptr(ty, mat, rb, r0, r1, ys, out_p, c.ff);
                }
            }
        });

        // Clamped SwiGLU + Q8_K requantization directly into block-major q8_mid[mid_off * nb_ff + i * m + local_t].
        if slot_toks >= 8 {
            const SWI_CHUNK: usize = 4;
            let n_swi_items = (slot_toks + SWI_CHUNK - 1) / SWI_CHUNK;
            struct SwiCtx<'a> {
                gate_ptr: usize,
                up_ptr: usize,
                q8m_ptr: usize,
                slot_meta: &'a [(usize, usize, usize)],
                slot_toks: usize,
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
                ff,
                nb_ff,
                clamp,
            };
            exec_pool.parallel_for(n_swi_items, &sctx, |c, ci| unsafe {
                let s0 = ci * SWI_CHUNK;
                let s1 = (s0 + SWI_CHUNK).min(c.slot_toks);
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
                let mat = core::slice::from_raw_parts(
                    c.lr.down_ptr.add(sb.eid * c.lr.down_mat_bytes),
                    c.lr.down_mat_bytes,
                );
                let out_p = (c.down_ptr as *mut f32).add(sb.mid_off * c.d);
                let packed = (c.q8_mid_ptr as *const BlockQ8K).add(sb.mid_off * c.nb_ff);
                matmul_rows_packed_ptr(c.lr.down_ty, mat, c.rb_down, r0, r1, packed, c.nb_ff, sb.m, out_p, c.d);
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
    }

    /// Fused `M == 1` CPU MoE path:
    /// - Barrier 1: fused `Gate + Up + SwiGLU` (sharing L1-hot `q8_x`, zero `up_buf`, parallel `expf`,
    ///   plus inline `quantize_row_q8_k` on 256-row blocks when `n_cpu >= 4`).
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
        if n_cpu < 4 && n_cpu * ff > self.gate_buf.len() {
            self.gate_buf.resize(n_cpu * ff, 0.0);
        }

        let mut exp_list = [(0usize, 0.0f32); 16];
        for (j, (eid, pairs)) in cpu_jobs.iter().enumerate() {
            exp_list[j] = (*eid, pairs[0].1);
        }

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).unwrap();
        let rb_up = lr.up_ty.nbytes(d).unwrap();
        let rb_down = lr.down_ty.nbytes(ff).unwrap();

        if n_cpu >= 4 && ff % QK_K == 0 && (n_cpu * nb_ff) % 12 == 0 {
            struct FusedGuQ8Ctx<'a> {
                lr: &'a LayerMoERef,
                rb_gate: usize,
                rb_up: usize,
                nb_ff: usize,
                clamp: f32,
                exp_list: [(usize, f32); 16],
                q8_x: &'a [BlockQ8K],
                q8_mid_ptr: usize,
            }
            let ctx = FusedGuQ8Ctx {
                lr,
                rb_gate,
                rb_up,
                nb_ff,
                clamp,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                q8_mid_ptr: self.q8_mid.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(n_cpu * nb_ff, &ctx, |c, item| unsafe {
                let j = item / c.nb_ff;
                let blk = item % c.nb_ff;
                let eid = c.exp_list[j].0;
                let r0 = blk * QK_K;
                let r1 = r0 + QK_K;
                let g_mat = core::slice::from_raw_parts(
                    c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                    c.lr.gate_mat_bytes,
                );
                let u_mat = core::slice::from_raw_parts(
                    c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                    c.lr.up_mat_bytes,
                );
                let mut g_tmp = [0.0f32; QK_K];
                let mut u_tmp = [0.0f32; QK_K];
                matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp);
                matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp);
                for k in 0..QK_K {
                    let g = g_tmp[k];
                    let silu = (g / (1.0f32 + (-g).exp())).min(c.clamp);
                    let u = u_tmp[k].clamp(-c.clamp, c.clamp);
                    g_tmp[k] = silu * u;
                }
                let q_dst = &mut *(c.q8_mid_ptr as *mut BlockQ8K).add(j * c.nb_ff + blk);
                quantize_row_q8_k(&g_tmp, core::slice::from_mut(q_dst));
            });
        } else {
            const CHUNK_GU: usize = 64;
            let chunks_per_exp = (ff + CHUNK_GU - 1) / CHUNK_GU;
            struct FusedGuCtx<'a> {
                lr: &'a LayerMoERef,
                rb_gate: usize,
                rb_up: usize,
                ff: usize,
                chunks_per_exp: usize,
                clamp: f32,
                exp_list: [(usize, f32); 16],
                q8_x: &'a [BlockQ8K],
                gate_ptr: usize,
            }
            let ctx = FusedGuCtx {
                lr,
                rb_gate,
                rb_up,
                ff,
                chunks_per_exp,
                clamp,
                exp_list,
                q8_x: &self.q8_x[..nb_x],
                gate_ptr: self.gate_buf.as_mut_ptr() as usize,
            };
            exec_pool.parallel_for(n_cpu * chunks_per_exp, &ctx, |c, item| unsafe {
                let j = item / c.chunks_per_exp;
                let ci = item % c.chunks_per_exp;
                let eid = c.exp_list[j].0;
                let r0 = ci * CHUNK_GU;
                let r1 = (r0 + CHUNK_GU).min(c.ff);
                let len = r1 - r0;
                let g_mat = core::slice::from_raw_parts(
                    c.lr.gate_ptr.add(eid * c.lr.gate_mat_bytes),
                    c.lr.gate_mat_bytes,
                );
                let u_mat = core::slice::from_raw_parts(
                    c.lr.up_ptr.add(eid * c.lr.up_mat_bytes),
                    c.lr.up_mat_bytes,
                );
                let mut g_tmp = [0.0f32; CHUNK_GU];
                let mut u_tmp = [0.0f32; CHUNK_GU];
                matmul_rows_m1_slice(c.lr.gate_ty, g_mat, c.rb_gate, r0, r1, c.q8_x, &mut g_tmp[..len]);
                matmul_rows_m1_slice(c.lr.up_ty, u_mat, c.rb_up, r0, r1, c.q8_x, &mut u_tmp[..len]);
                let dst = (c.gate_ptr as *mut f32).add(j * c.ff + r0);
                for k in 0..len {
                    let g = g_tmp[k];
                    let silu = (g / (1.0f32 + (-g).exp())).min(c.clamp);
                    let u = u_tmp[k].clamp(-c.clamp, c.clamp);
                    *dst.add(k) = silu * u;
                }
            });
            for j in 0..n_cpu {
                quantize_row_q8_k(
                    &self.gate_buf[j * ff..(j + 1) * ff],
                    &mut self.q8_mid[j * nb_ff..(j + 1) * nb_ff],
                );
            }
        }

        let chunk_d = 32usize;
        let n_d_chunks = (d + chunk_d - 1) / chunk_d;
        struct FusedDownCtx<'a> {
            lr: &'a LayerMoERef,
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
                let d_mat = core::slice::from_raw_parts(
                    c.lr.down_ptr.add(eid * c.lr.down_mat_bytes),
                    c.lr.down_mat_bytes,
                );
                let y_mid = core::slice::from_raw_parts(
                    (c.q8_mid_ptr as *const BlockQ8K).add(j * c.nb_ff),
                    c.nb_ff,
                );
                matmul_rows_m1_slice(c.lr.down_ty, d_mat, c.rb_down, r0, r1, y_mid, &mut tmp[..len]);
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_m1_matches_general_path() {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
        let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
        let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
        let mut g_all = vec![0u8; n_exp * ff * gate_rb];
        let mut u_all = vec![0u8; n_exp * ff * up_rb];
        let mut d_all = vec![0u8; n_exp * d * down_rb];
        for (i, b) in g_all.iter_mut().enumerate() {
            *b = if i % 66 < 2 { [0x00, 0x3a][i % 66] } else { ((i * 37 + 13) & 0xff) as u8 };
        }
        for (i, b) in u_all.iter_mut().enumerate() {
            *b = if i % 74 < 2 { [0x00, 0x3b][i % 74] } else { ((i * 53 + 7) & 0xff) as u8 };
        }
        for (i, b) in d_all.iter_mut().enumerate() {
            let rem = i % 56;
            *b = if rem >= 48 && (rem & 1) == 1 { 0x3c } else { ((i * 29 + 5) & 0xff) as u8 };
        }
        let make_moe = || CpuMoeExperts {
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
        let cur: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.071).sin() * 1.4).collect();
        let pool = Dsv41CpuPool::new(4);
        let mut moe = make_moe();
        for n_cpu in [1usize, 2, 4, 6] {
            let jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_cpu)
                .map(|j| (j, vec![(0usize, 0.1 + 0.07 * (j as f32))]))
                .collect();
            let mut out_fused = vec![999.0f32; d];
            moe.eval_cpu_jobs_m1_fused(0, &cur, &jobs, 7.0, &mut out_fused, ExecPool::Fg(&pool));

            // Compare against general path by evaluating nt=2 where tok0 has jobs and tok1 is unused
            let mut cur2 = Vec::with_capacity(2 * d);
            cur2.extend_from_slice(&cur);
            cur2.extend_from_slice(&cur);
            let mut out_gen = vec![0.0f32; 2 * d];
            moe.eval_cpu_jobs(0, &cur2, 2, &jobs, 7.0, &mut out_gen, &pool);

            for i in 0..d {
                let diff = (out_fused[i] - out_gen[i]).abs();
                assert!(diff < 1e-4, "n_cpu={n_cpu} idx={i}: fused={} vs gen={}", out_fused[i], out_gen[i]);
            }
        }
    }
}
