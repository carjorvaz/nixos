//! CPU routed MoE execution (`IQ1_M` / `IQ2_XXS` / `IQ2_XS`) over 12 physical Cascade Lake cores.

use std::collections::BTreeMap;
use std::io;

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Dsv41Config;
use crate::cpu_iq::{matmul_rows_mt_ptr, Dsv41CpuPool};
use crate::quants::{quantize_row_q8_k, BlockQ8K, QK_K};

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
    q8_mid: Vec<BlockQ8K>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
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
        Ok(Self {
            layers,
            n_embd: cfg.n_embd,
            n_ff_exp: cfg.n_ff_exp,
            top_k: cfg.n_expert_used,
            q8_x: vec![BlockQ8K::default(); max_batch * nb_x],
            q8_mid: vec![BlockQ8K::default(); max_batch * nb_ff],
            gate_buf: vec![0.0; max_batch * cfg.n_ff_exp],
            up_buf: vec![0.0; max_batch * cfg.n_ff_exp],
            down_buf: vec![0.0; max_batch * cfg.n_embd],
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
        let d = self.n_embd;
        let ff = self.n_ff_exp;
        let top_k = self.top_k;
        let nb_x = d / QK_K;
        let nb_ff = ff / QK_K;
        debug_assert_eq!(cur_f32.len(), nt * d);
        debug_assert_eq!(out_f32.len(), nt * d);
        out_f32.fill(0.0);

        for t in 0..nt {
            quantize_row_q8_k(
                &cur_f32[t * d..(t + 1) * d],
                &mut self.q8_x[t * nb_x..(t + 1) * nb_x],
            );
        }

        // Group tokens by unique expert ID so each active expert matrix is touched at most once per layer.
        let mut by_exp: BTreeMap<u32, Vec<(usize, f32)>> = BTreeMap::new();
        for t in 0..nt {
            for k in 0..top_k {
                let idx = t * top_k + k;
                by_exp
                    .entry(topk_ids[idx])
                    .or_default()
                    .push((t, topk_weights[idx]));
            }
        }

        let lr = &self.layers[il];
        let rb_gate = lr.gate_ty.nbytes(d).unwrap();
        let rb_up = lr.up_ty.nbytes(d).unwrap();
        let rb_down = lr.down_ty.nbytes(ff).unwrap();

        const CHUNK_FF: usize = 128;
        const CHUNK_D: usize = 256;

        for (eid, pairs) in by_exp {
            let e = eid as usize;
            let gate_mat = unsafe {
                core::slice::from_raw_parts(
                    lr.gate_ptr.add(e * lr.gate_mat_bytes),
                    lr.gate_mat_bytes,
                )
            };
            let up_mat = unsafe {
                core::slice::from_raw_parts(lr.up_ptr.add(e * lr.up_mat_bytes), lr.up_mat_bytes)
            };
            let down_mat = unsafe {
                core::slice::from_raw_parts(
                    lr.down_ptr.add(e * lr.down_mat_bytes),
                    lr.down_mat_bytes,
                )
            };

            // Process up to 8 tokens per expert pass (cpu_iq supports M <= 8).
            for chunk in pairs.chunks(8) {
                let m = chunk.len();
                let mut y_x_refs: Vec<&[BlockQ8K]> = Vec::with_capacity(m);
                for &(t, _) in chunk {
                    y_x_refs.push(&self.q8_x[t * nb_x..(t + 1) * nb_x]);
                }

                struct GemmCtx<'a> {
                    ty: GgmlType,
                    mat: &'a [u8],
                    rb: usize,
                    rows: usize,
                    chunk_rows: usize,
                    ys: &'a [&'a [BlockQ8K]],
                    out_ptr: usize,
                }

                let gate_ctx = GemmCtx {
                    ty: lr.gate_ty,
                    mat: gate_mat,
                    rb: rb_gate,
                    rows: ff,
                    chunk_rows: CHUNK_FF,
                    ys: &y_x_refs,
                    out_ptr: self.gate_buf.as_mut_ptr() as usize,
                };
                let n_ff_chunks = (ff + CHUNK_FF - 1) / CHUNK_FF;
                pool.parallel_for(n_ff_chunks, &gate_ctx, |c, ci| {
                    let r0 = ci * c.chunk_rows;
                    let r1 = (r0 + c.chunk_rows).min(c.rows);
                    unsafe {
                        matmul_rows_mt_ptr(
                            c.ty,
                            c.mat,
                            c.rb,
                            r0,
                            r1,
                            c.ys,
                            c.out_ptr as *mut f32,
                            c.rows,
                        );
                    }
                });

                let up_ctx = GemmCtx {
                    ty: lr.up_ty,
                    mat: up_mat,
                    rb: rb_up,
                    rows: ff,
                    chunk_rows: CHUNK_FF,
                    ys: &y_x_refs,
                    out_ptr: self.up_buf.as_mut_ptr() as usize,
                };
                pool.parallel_for(n_ff_chunks, &up_ctx, |c, ci| {
                    let r0 = ci * c.chunk_rows;
                    let r1 = (r0 + c.chunk_rows).min(c.rows);
                    unsafe {
                        matmul_rows_mt_ptr(
                            c.ty,
                            c.mat,
                            c.rb,
                            r0,
                            r1,
                            c.ys,
                            c.out_ptr as *mut f32,
                            c.rows,
                        );
                    }
                });

                // Exact clamped SwiGLU + Q8_K requantization (deepseek41.cpp / llama-graph.cpp:2113-2120)
                for mt in 0..m {
                    let g_sl = &mut self.gate_buf[mt * ff..(mt + 1) * ff];
                    let u_sl = &self.up_buf[mt * ff..(mt + 1) * ff];
                    for i in 0..ff {
                        let g = g_sl[i];
                        let silu = (g / (1.0f32 + (-g).exp())).min(clamp);
                        let u = u_sl[i].clamp(-clamp, clamp);
                        g_sl[i] = silu * u;
                    }
                    quantize_row_q8_k(g_sl, &mut self.q8_mid[mt * nb_ff..(mt + 1) * nb_ff]);
                }

                let mut y_mid_refs: Vec<&[BlockQ8K]> = Vec::with_capacity(m);
                for mt in 0..m {
                    y_mid_refs.push(&self.q8_mid[mt * nb_ff..(mt + 1) * nb_ff]);
                }
                let down_ctx = GemmCtx {
                    ty: lr.down_ty,
                    mat: down_mat,
                    rb: rb_down,
                    rows: d,
                    chunk_rows: CHUNK_D,
                    ys: &y_mid_refs,
                    out_ptr: self.down_buf.as_mut_ptr() as usize,
                };
                let n_d_chunks = (d + CHUNK_D - 1) / CHUNK_D;
                pool.parallel_for(n_d_chunks, &down_ctx, |c, ci| {
                    let r0 = ci * c.chunk_rows;
                    let r1 = (r0 + c.chunk_rows).min(c.rows);
                    unsafe {
                        matmul_rows_mt_ptr(
                            c.ty,
                            c.mat,
                            c.rb,
                            r0,
                            r1,
                            c.ys,
                            c.out_ptr as *mut f32,
                            c.rows,
                        );
                    }
                });

                for (mt, &(t, w)) in chunk.iter().enumerate() {
                    let dst = &mut out_f32[t * d..(t + 1) * d];
                    let src = &self.down_buf[mt * d..(mt + 1) * d];
                    for i in 0..d {
                        dst[i] += w * src[i];
                    }
                }
            }
        }
    }
}
