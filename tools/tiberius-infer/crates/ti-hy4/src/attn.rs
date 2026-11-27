//! `Hy4-Flash` Attention layers: 30 `SWA` (`win=512`) + 12 `DSA` sparse MLA (`kv_lora=512`, `learnable_sink_param`).

use ti_cpu::round_f16;

use crate::mhc::{add_rms_post, hc_pre_mix_norm, rmsnorm_rows, sigmoid_f32};
use crate::weights::Hy4Weights;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnPrecision {
    pub kv_q8: bool,
    pub fp16_act: bool,
}

#[inline]
fn round_slice_f16(s: &mut [f32]) {
    for v in s.iter_mut() {
        *v = round_f16(*v);
    }
}

/// Exact replica of `k_write_kv_q8`: 8 × 64-element symmetric INT8 groups with FP16 scale.
fn quantize_kv_q8_64(kv_512: &mut [f32]) {
    debug_assert_eq!(kv_512.len(), 512);
    for grp in kv_512.chunks_exact_mut(64) {
        let mut amax = 0.0f32;
        for &v in grp.iter() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = round_f16(if amax > 1e-12 { amax / 127.0 } else { 1.0 });
        let inv_sc = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
        for v in grp.iter_mut() {
            let q = (*v * inv_sc).round_ties_even().clamp(-127.0, 127.0);
            *v = q * sc;
        }
    }
}

const MLA_KV_LORA: usize = 512;
const MLA_PE: usize = 64;
const MLA_ROW: usize = MLA_KV_LORA + MLA_PE; // 576
const MLA_NOPE: usize = 192;
const MLA_QHEAD: usize = MLA_NOPE + MLA_PE; // 256
const MLA_VHEAD: usize = 256;
const MLA_ATTN_SCALE: f32 = 0.0625; // 1 / sqrt(256)

/// Interleaved RoPE over a 64-dim slice `(2*i, 2*i+1)` (`mla_attn.hip.cpp:58-65`).
#[inline]
pub fn rope64_interleaved(slice64: &mut [f32], pos: usize, theta: f64) {
    debug_assert_eq!(slice64.len(), 64);
    for i in 0..32 {
        let freq = 1.0f64 / theta.powf((2 * i) as f64 / 64.0);
        let ang = (pos as f64) * freq;
        let sn = ang.sin() as f32;
        let cs = ang.cos() as f32;
        let x0 = slice64[2 * i];
        let x1 = slice64[2 * i + 1];
        slice64[2 * i] = x0 * cs - x1 * sn;
        slice64[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

/// Per-layer KV (+ sparse indexer) cache.
pub struct LayerAttnCache {
    pub is_swa: bool,
    pub window: usize,
    pub kcache: Vec<f32>, // [slots * 576] (for SWA ring buffer size = window; sparse grows dynamically)
    pub ivg: Vec<f32>,    // sparse only: [pos * 256] (iv[128] | ig[128])
    pub pooled: Vec<f32>, // sparse only: [groups * 128]
}

impl LayerAttnCache {
    pub fn new(is_swa: bool, window: usize) -> Self {
        let kcache = if is_swa {
            vec![0.0f32; window * MLA_ROW]
        } else {
            Vec::new()
        };
        Self {
            is_swa,
            window,
            kcache,
            ivg: Vec::new(),
            pooled: Vec::new(),
        }
    }

    #[inline]
    fn write_kv_slot(&mut self, pos: usize, kv_cmpr512: &[f32], kpe64: &[f32]) {
        if self.is_swa {
            let slot = pos % self.window;
            let off = slot * MLA_ROW;
            self.kcache[off..off + MLA_KV_LORA].copy_from_slice(kv_cmpr512);
            self.kcache[off + MLA_KV_LORA..off + MLA_ROW].copy_from_slice(kpe64);
        } else {
            let need = (pos + 1) * MLA_ROW;
            if self.kcache.len() < need {
                self.kcache.resize(need, 0.0);
            }
            let off = pos * MLA_ROW;
            self.kcache[off..off + MLA_KV_LORA].copy_from_slice(kv_cmpr512);
            self.kcache[off + MLA_KV_LORA..off + MLA_ROW].copy_from_slice(kpe64);
        }
    }

    #[inline]
    fn read_kv_slot(&self, pos: usize) -> &[f32] {
        let slot = if self.is_swa { pos % self.window } else { pos };
        let off = slot * MLA_ROW;
        &self.kcache[off..off + MLA_ROW]
    }
}

/// Execute `self_attn` (SWA or DSA MLA) at layer `il` for tokens `p0..p0+t`.
pub fn attention_layer(
    weights: &Hy4Weights,
    cache: &mut LayerAttnCache,
    il: usize,
    p0: usize,
    t: usize,
    x: &mut [f32],
    prec: AttnPrecision,
) -> Result<(), String> {
    let cfg = weights.cfg();
    let hid = cfg.hidden;
    let nhc = cfg.hc_mult;
    let is_swa = cfg.is_swa[il];
    let nh = if is_swa { cfg.heads_swa } else { cfg.heads_sparse };
    let theta = if is_swa { cfg.theta_swa } else { cfg.theta_sparse };
    let l_p = format!("model.layers.{il}");
    let pa = format!("{l_p}.self_attn");

    let hfn = weights.read_f32_vec(&format!("{l_p}.hc_attn_layer.hc_pre.hc_fn"))?;
    let hsc = weights.read_f32_vec(&format!("{l_p}.hc_attn_layer.hc_pre.hc_scale"))?;
    let hbs = weights.read_f32_vec(&format!("{l_p}.hc_attn_layer.hc_pre.hc_base"))?;
    let in_ln = weights.read_f32_vec(&format!("{l_p}.input_layernorm.weight"))?;

    let mut cur = vec![0.0f32; t * hid];
    let mut post = vec![0.0f32; t * nhc];
    hc_pre_mix_norm(x, &hfn, &hsc, &hbs, Some(&in_ln), 8, t, cfg, &mut cur, Some(&mut post));
    if prec.fp16_act {
        round_slice_f16(&mut cur);
    }

    let cur_dyn = weights.prepare_dyn_act(&cur, t, hid, true);

    // q_a_proj -> rmsnorm(q_a_layernorm) -> q_b_proj
    let mut q_a = vec![0.0f32; t * cfg.q_lora];
    weights.linear(&format!("{pa}.q_a_proj.weight"), &cur, Some(&cur_dyn), t, &mut q_a, true)?;
    let q_a_ln = weights.read_f32_vec(&format!("{pa}.q_a_layernorm.weight"))?;
    let mut qr = vec![0.0f32; t * cfg.q_lora];
    rmsnorm_rows(&q_a, Some(&q_a_ln), &mut qr, cfg.q_lora, cfg.rms_eps);
    if prec.fp16_act {
        round_slice_f16(&mut qr);
    }

    let mut q_b = vec![0.0f32; t * nh * MLA_QHEAD];
    weights.linear(&format!("{pa}.q_b_proj.weight"), &qr, None, t, &mut q_b, true)?;

    // linear_gate [T, NH * 256]
    let mut gate = vec![0.0f32; t * nh * MLA_VHEAD];
    weights.linear(&format!("{pa}.linear_gate.weight"), &cur, Some(&cur_dyn), t, &mut gate, true)?;

    // kv_a_proj_with_mqa -> [kv_cmpr[512] | k_pe[64]]
    let mut kv_a = vec![0.0f32; t * MLA_ROW];
    weights.linear(
        &format!("{pa}.kv_a_proj_with_mqa.weight"),
        &cur,
        Some(&cur_dyn),
        t,
        &mut kv_a,
        true,
    )?;
    let kv_a_ln = weights.read_f32_vec(&format!("{pa}.kv_a_layernorm.weight"))?;
    let mut kv_normed = vec![0.0f32; MLA_KV_LORA];
    for tok in 0..t {
        let row = &kv_a[tok * MLA_ROW..(tok + 1) * MLA_ROW];
        rmsnorm_rows(&row[..MLA_KV_LORA], Some(&kv_a_ln), &mut kv_normed, MLA_KV_LORA, cfg.rms_eps);
        let mut k_pe = [0.0f32; MLA_PE];
        k_pe.copy_from_slice(&row[MLA_KV_LORA..MLA_ROW]);
        rope64_interleaved(&mut k_pe, p0 + tok, theta);
        if prec.kv_q8 {
            quantize_kv_q8_64(&mut kv_normed);
            round_slice_f16(&mut k_pe);
        } else if prec.fp16_act {
            round_slice_f16(&mut kv_normed);
            round_slice_f16(&mut k_pe);
        }
        cache.write_kv_slot(p0 + tok, &kv_normed, &k_pe);
    }

    // Absorb q_nope with wk_b[h][192, 512] -> qa[T, NH, 576]
    let (kvb_rows, kvb_cols, kvb) = weights.dequant_matrix_f32(&format!("{pa}.kv_b_proj.weight"))?;
    assert_eq!(kvb_rows, nh * (MLA_NOPE + MLA_VHEAD));
    assert_eq!(kvb_cols, MLA_KV_LORA);

    let mut qa = vec![0.0f32; t * nh * MLA_ROW];
    for tok in 0..t {
        let pos = p0 + tok;
        for h in 0..nh {
            let qb_h = &q_b[(tok * nh + h) * MLA_QHEAD..(tok * nh + h + 1) * MLA_QHEAD];
            let qa_h = &mut qa[(tok * nh + h) * MLA_ROW..(tok * nh + h + 1) * MLA_ROW];
            let wk_base = h * 448 * MLA_KV_LORA;
            for i in 0..MLA_NOPE {
                let qv = qb_h[i];
                let wrow = &kvb[wk_base + i * MLA_KV_LORA..wk_base + (i + 1) * MLA_KV_LORA];
                for k in 0..MLA_KV_LORA {
                    qa_h[k] += qv * wrow[k];
                }
            }
            let mut qpe = [0.0f32; MLA_PE];
            qpe.copy_from_slice(&qb_h[MLA_NOPE..MLA_QHEAD]);
            rope64_interleaved(&mut qpe, pos, theta);
            qa_h[MLA_KV_LORA..MLA_ROW].copy_from_slice(&qpe);
            if prec.fp16_act {
                round_slice_f16(qa_h);
            }
        }
    }

    // DSA Compressed Indexer (when !is_swa, always maintain ivg + pooled, select sparse list if end_pos > index_topk)
    let mut sparse_keys: Option<Vec<Vec<usize>>> = None;
    if !is_swa {
        let p_idx = format!("{pa}.compressed_indexer");
        let idx_dim = cfg.idx_dim; // 128
        let mut ik_f = vec![0.0f32; t * idx_dim];
        weights.linear(&format!("{p_idx}.token_key_projection.weight"), &cur, Some(&cur_dyn), t, &mut ik_f, true)?;
        let tk_nw = weights.read_f32_vec(&format!("{p_idx}.token_key_norm.weight"))?;
        let mut ik_h = vec![0.0f32; t * idx_dim];
        rmsnorm_rows(&ik_f, Some(&tk_nw), &mut ik_h, idx_dim, cfg.rms_eps);

        let mut iv_f = vec![0.0f32; t * idx_dim];
        let mut ig_f = vec![0.0f32; t * idx_dim];
        weights.linear(&format!("{p_idx}.key_value_projection.weight"), &ik_h, None, t, &mut iv_f, true)?;
        weights.linear(&format!("{p_idx}.key_gate_projection.weight"), &ik_h, None, t, &mut ig_f, true)?;

        let need_ivg = (p0 + t) * (2 * idx_dim);
        if cache.ivg.len() < need_ivg {
            cache.ivg.resize(need_ivg, 0.0);
        }
        for tok in 0..t {
            let off = (p0 + tok) * (2 * idx_dim);
            cache.ivg[off..off + idx_dim].copy_from_slice(&iv_f[tok * idx_dim..(tok + 1) * idx_dim]);
            cache.ivg[off + idx_dim..off + 2 * idx_dim]
                .copy_from_slice(&ig_f[tok * idx_dim..(tok + 1) * idx_dim]);
        }

        let g_lo = p0 / cfg.kpool;
        let n_grp_total = (p0 + t) / cfg.kpool;
        if n_grp_total > g_lo {
            let ape = weights.read_f32_vec(&format!("{p_idx}.intra_group_ape"))?;
            let knw = weights.read_f32_vec(&format!("{p_idx}.key_norm.weight"))?;
            if cache.pooled.len() < n_grp_total * idx_dim {
                cache.pooled.resize(n_grp_total * idx_dim, 0.0);
            }
            for g in g_lo..n_grp_total {
                let mut acc = vec![0.0f32; idx_dim];
                for d in 0..idx_dim {
                    let mut l = [0.0f32; 4];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..4 {
                        let v = cache.ivg[(4 * g + j) * (2 * idx_dim) + idx_dim + d] + ape[j * idx_dim + d];
                        l[j] = v;
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut s = 0.0f32;
                    for j in 0..4 {
                        l[j] = (l[j] - mx).exp();
                        s += l[j];
                    }
                    let mut wv = 0.0f32;
                    for j in 0..4 {
                        wv += (l[j] / s) * cache.ivg[(4 * g + j) * (2 * idx_dim) + d];
                    }
                    acc[d] = wv;
                }
                let mut normed = vec![0.0f32; idx_dim];
                rmsnorm_rows(&acc, Some(&knw), &mut normed, idx_dim, cfg.rms_eps);
                rope64_interleaved(&mut normed[64..128], 4 * g, theta);
                cache.pooled[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&normed);
            }
        }

        if p0 + t > cfg.index_topk {
            let n_ih = cfg.n_idx_head; // 16
            let mut iq = vec![0.0f32; t * n_ih * idx_dim];
            weights.linear(&format!("{p_idx}.query_projection.weight"), &qr, None, t, &mut iq, true)?;
            let mut hw = vec![0.0f32; t * n_ih];
            weights.linear(&format!("{p_idx}.head_weight_projection.weight"), &cur, Some(&cur_dyn), t, &mut hw, true)?;

            let hscale = 1.0f32 / ((idx_dim * n_ih) as f32).sqrt();
            let n_top = cfg.index_topk / cfg.kpool - 1;
            let mut per_tok_keys = Vec::with_capacity(t);
            for tok in 0..t {
                let pos = p0 + tok;
                let grp = pos / cfg.kpool;
                for h in 0..n_ih {
                    let qh = &mut iq[(tok * n_ih + h) * idx_dim..(tok * n_ih + h + 1) * idx_dim];
                    rope64_interleaved(&mut qh[64..128], pos, theta);
                }
                if grp <= n_top {
                    per_tok_keys.push((0..=pos).collect());
                } else {
                    let mut scored: Vec<(f32, usize)> = (0..grp)
                        .map(|g| {
                            let pk = &cache.pooled[g * idx_dim..(g + 1) * idx_dim];
                            let mut res = 0.0f32;
                            for h in 0..n_ih {
                                let qh = &iq[(tok * n_ih + h) * idx_dim..(tok * n_ih + h + 1) * idx_dim];
                                let mut dsum = 0.0f32;
                                for d in 0..idx_dim {
                                    dsum += qh[d] * pk[d];
                                }
                                res += dsum.max(0.0) * hw[tok * n_ih + h] * hscale;
                            }
                            (res, g)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut kl = Vec::with_capacity(cfg.index_topk);
                    for &(_, g) in scored.iter().take(n_top) {
                        for j in 0..cfg.kpool {
                            kl.push(g * cfg.kpool + j);
                        }
                    }
                    for p_own in (grp * cfg.kpool)..=pos {
                        kl.push(p_own);
                    }
                    per_tok_keys.push(kl);
                }
            }
            sparse_keys = Some(per_tok_keys);
        }
    }

    // Attention with learnable_sink_param -> ctx [T, NH, 512] -> v_up + sigmoid(gate) -> o [T, NH*256]
    let sinks = weights.read_f32_vec(&format!("{pa}.learnable_sink_param"))?;
    let mut o_buf = vec![0.0f32; t * nh * MLA_VHEAD];
    let mut ctx_h = vec![0.0f32; MLA_KV_LORA];
    let mut logits = Vec::new();

    for tok in 0..t {
        let pos = p0 + tok;
        let (lo, hi_inc) = if is_swa {
            ((pos + 1).saturating_sub(cfg.window), pos)
        } else {
            (0usize, pos)
        };
        for h in 0..nh {
            let qa_h = &qa[(tok * nh + h) * MLA_ROW..(tok * nh + h + 1) * MLA_ROW];
            logits.clear();
            let mut max_s = sinks[h];
            if let Some(ref sk) = sparse_keys {
                let kl = &sk[tok];
                logits.reserve(kl.len());
                for &kp in kl {
                    let kr = cache.read_kv_slot(kp);
                    let mut d = 0.0f32;
                    for i in 0..MLA_ROW {
                        d += qa_h[i] * kr[i];
                    }
                    let s = d * MLA_ATTN_SCALE;
                    if s > max_s {
                        max_s = s;
                    }
                    logits.push((kp, s));
                }
            } else {
                logits.reserve(hi_inc - lo + 1);
                for kp in lo..=hi_inc {
                    let kr = cache.read_kv_slot(kp);
                    let mut d = 0.0f32;
                    for i in 0..MLA_ROW {
                        d += qa_h[i] * kr[i];
                    }
                    let s = d * MLA_ATTN_SCALE;
                    if s > max_s {
                        max_s = s;
                    }
                    logits.push((kp, s));
                }
            }

            let mut l_sum = (sinks[h] - max_s).exp();
            ctx_h.fill(0.0);
            for &(kp, s) in &logits {
                let w_exp = (s - max_s).exp();
                l_sum += w_exp;
                let vr = cache.read_kv_slot(kp);
                for d in 0..MLA_KV_LORA {
                    ctx_h[d] += w_exp * vr[d];
                }
            }
            let inv_l = 1.0f32 / l_sum;
            for v in &mut ctx_h {
                *v *= inv_l;
                if prec.fp16_act {
                    *v = round_f16(*v);
                }
            }

            let wv_base = (h * 448 + MLA_NOPE) * MLA_KV_LORA;
            let gi_base = (tok * nh + h) * MLA_VHEAD;
            for j in 0..MLA_VHEAD {
                let wrow = &kvb[wv_base + j * MLA_KV_LORA..wv_base + (j + 1) * MLA_KV_LORA];
                let mut acc = 0.0f32;
                for d in 0..MLA_KV_LORA {
                    acc += wrow[d] * ctx_h[d];
                }
                let out_v = acc * sigmoid_f32(gate[gi_base + j]);
                o_buf[gi_base + j] = if prec.fp16_act { round_f16(out_v) } else { out_v };
            }
        }
    }

    let mut o_proj_out = vec![0.0f32; t * hid];
    weights.linear(&format!("{pa}.o_proj.weight"), &o_buf, None, t, &mut o_proj_out, true)?;
    let post_proj_norm = weights.read_f32_vec(&format!("{pa}.post_proj_norm.weight"))?;
    add_rms_post(
        &o_proj_out,
        None,
        &post_proj_norm,
        x,
        &post,
        t,
        hid,
        nhc,
        cfg.rms_eps,
    );

    Ok(())
}
