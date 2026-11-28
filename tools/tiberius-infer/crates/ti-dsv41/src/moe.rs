//! Single-barrier CPU routed MoE execution (`IQ1_M` / `IQ2_XXS` / `IQ2_XS`) over 12 Cascade Lake cores.

use std::collections::BTreeMap;
use std::io;

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::{matmul_rows_mt_ptr, matmul_rows_packed_ptr, Dsv41CpuPool, PoolRef};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};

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
        out_f32.fill(0.0);

        if cpu_jobs.is_empty() {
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
}
