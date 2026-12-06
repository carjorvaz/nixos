use core::f64::consts::TAU;

use crate::ple::{ple_hash_sequence, PleHashConfig};

#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else if x < -30.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn matvec_f64(w: &[f64], x: &[f64], n_out: usize, n_in: usize) -> Vec<f64> {
    assert_eq!(w.len(), n_out * n_in);
    assert_eq!(x.len(), n_in);
    let mut out = vec![0.0f64; n_out];
    for r in 0..n_out {
        let row = &w[r * n_in..(r + 1) * n_in];
        let mut acc = 0.0f64;
        for c in 0..n_in {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn rms_norm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), w.len());
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f64) + eps).sqrt();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
    out
}

pub fn grouped_rms_norm_f64(x: &[f64], w: &[f64], d: usize, hc: usize, eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), d * hc);
    assert_eq!(w.len(), d * hc);
    let mut out = vec![0.0f64; d * hc];
    for c in 0..hc {
        let s0 = c * d;
        let s1 = s0 + d;
        let norm = rms_norm_f64(&x[s0..s1], &w[s0..s1], eps);
        out[s0..s1].copy_from_slice(&norm);
    }
    out
}

pub fn l2_norm_f64(x: &[f64], eps: f64) -> Vec<f64> {
    let mut ss = 0.0f64;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn hc_mix_split_f64(
    res_hc: &[f64],
    w_norm: &[f64],
    w_down: &[f64],
    w_up: &[f64],
    w_inject: Option<&[f64]>,
    d: usize,
    hc: usize,
    hc_lr: usize,
    eps: f64,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let hc_dim = d * hc;
    let xn = grouped_rms_norm_f64(res_hc, w_norm, d, hc, eps);
    let inv_hc = 1.0 / (hc as f64);
    let lo_raw = matvec_f64(w_down, &xn, hc_lr, hc_dim);
    let lo: Vec<f64> = lo_raw.into_iter().map(|v| silu_f64(v * inv_hc)).collect();
    let gate = matvec_f64(w_up, &lo, hc_dim, hc_lr);
    let mut mixed = vec![0.0f64; d];
    for c in 0..hc {
        for i in 0..d {
            let idx = c * d + i;
            mixed[i] += xn[idx] * sigmoid_f64(gate[idx]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }
    let inject = w_inject.map(|wi| {
        matvec_f64(wi, &xn, hc, hc_dim)
            .into_iter()
            .map(|v| v * inv_hc)
            .collect()
    });
    (mixed, inject)
}

pub fn hc_mix_fused_f64(
    res_hc: &[f64],
    w_norm: &[f64],
    w_down_inject: &[f64],
    w_up: &[f64],
    d: usize,
    hc: usize,
    hc_lr: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>) {
    let hc_dim = d * hc;
    let xn = grouped_rms_norm_f64(res_hc, w_norm, d, hc, eps);
    let inv_hc = 1.0 / (hc as f64);
    let both = matvec_f64(w_down_inject, &xn, hc_lr + hc, hc_dim);
    let lo: Vec<f64> = both[..hc_lr].iter().map(|&v| silu_f64(v * inv_hc)).collect();
    let inject: Vec<f64> = both[hc_lr..hc_lr + hc].iter().map(|&v| v * inv_hc).collect();
    let gate = matvec_f64(w_up, &lo, hc_dim, hc_lr);
    let mut mixed = vec![0.0f64; d];
    for c in 0..hc {
        for i in 0..d {
            let idx = c * d + i;
            mixed[i] += xn[idx] * sigmoid_f64(gate[idx]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }
    (mixed, inject)
}

pub fn hc_combine_f64(res_hc: &[f64], block_out: &[f64], inject: &[f64], d: usize, hc: usize) -> Vec<f64> {
    assert_eq!(res_hc.len(), d * hc);
    assert_eq!(block_out.len(), d);
    assert_eq!(inject.len(), hc);
    let mut out = res_hc.to_vec();
    for c in 0..hc {
        let w = 2.0 * sigmoid_f64(inject[c]);
        for i in 0..d {
            out[c * d + i] += w * block_out[i];
        }
    }
    out
}

pub fn imrope_fp64_inplace(vec: &mut [f64], n_rot: usize, pos: usize, freq_base: f64) {
    assert!(n_rot % 2 == 0 && n_rot <= vec.len());
    let half = n_rot / 2;
    let pos_f = pos as f64;
    for i in 0..half {
        let inv_freq = freq_base.powf(-(2.0 * (i as f64)) / (n_rot as f64));
        let angle = (pos_f * inv_freq).rem_euclid(TAU);
        let (s, c) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

pub fn quantize_q8_f64(x: &[f64]) -> (Vec<i8>, f64) {
    let mut amax = 0.0f64;
    for &v in x {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    if amax == 0.0 {
        return (vec![0i8; x.len()], 0.0);
    }
    let scale = amax / 127.0;
    let inv = 127.0 / amax;
    let qs = x
        .iter()
        .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (qs, scale)
}

pub fn dequantize_q8_f64(qs: &[i8], scale: f64) -> Vec<f64> {
    qs.iter().map(|&q| (q as f64) * scale).collect()
}

#[derive(Clone, Debug)]
pub struct OracleGdnWeights {
    pub d: usize,
    pub s_dim: usize,
    pub h_k: usize,
    pub h_v: usize,
    pub conv_k: usize,
    pub w_qkv: Vec<f64>,
    pub w_gate: Vec<f64>,
    pub w_beta: Vec<f64>,
    pub w_alpha: Vec<f64>,
    pub ssm_conv1d: Vec<f64>,
    pub ssm_dt_bias: Vec<f64>,
    pub ssm_a: Vec<f64>,
    pub ssm_norm: Vec<f64>,
    pub ssm_out: Vec<f64>,
    pub eps: f64,
}

#[derive(Clone, Debug)]
pub struct OracleGdnState {
    pub s_dim: usize,
    pub h_v: usize,
    pub conv_k: usize,
    pub conv_ch: usize,
    pub conv_buf: Vec<f64>,
    pub s_mat: Vec<f64>,
}

impl OracleGdnState {
    pub fn new(s_dim: usize, h_k: usize, h_v: usize, conv_k: usize) -> Self {
        let conv_ch = (2 * h_k + h_v) * s_dim;
        let hist = conv_k.saturating_sub(1);
        Self {
            s_dim,
            h_v,
            conv_k,
            conv_ch,
            conv_buf: vec![0.0f64; hist * conv_ch],
            s_mat: vec![0.0f64; h_v * s_dim * s_dim],
        }
    }
}

pub fn gdn_step_f64(w: &OracleGdnWeights, st: &mut OracleGdnState, x: &[f64]) -> Vec<f64> {
    let s = w.s_dim;
    let hk = w.h_k;
    let hv = w.h_v;
    let key_dim = hk * s;
    let val_dim = hv * s;
    let conv_ch = 2 * key_dim + val_dim;

    let qkv_raw = matvec_f64(&w.w_qkv, x, conv_ch, w.d);
    let z = matvec_f64(&w.w_gate, x, val_dim, w.d);
    let beta: Vec<f64> = matvec_f64(&w.w_beta, x, hv, w.d)
        .into_iter()
        .map(sigmoid_f64)
        .collect();
    let alpha = matvec_f64(&w.w_alpha, x, hv, w.d);
    let g: Vec<f64> = (0..hv)
        .map(|h| softplus_f64(alpha[h] + w.ssm_dt_bias[h]) * w.ssm_a[h])
        .collect();

    let hist = w.conv_k - 1;
    let mut conv_out = vec![0.0f64; conv_ch];
    for ch in 0..conv_ch {
        let mut acc = 0.0f64;
        for k in 0..hist {
            acc += w.ssm_conv1d[ch * w.conv_k + k] * st.conv_buf[k * conv_ch + ch];
        }
        acc += w.ssm_conv1d[ch * w.conv_k + hist] * qkv_raw[ch];
        conv_out[ch] = silu_f64(acc);
    }
    if hist > 1 {
        st.conv_buf.copy_within(conv_ch..hist * conv_ch, 0);
    }
    if hist > 0 {
        st.conv_buf[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(&qkv_raw);
    }

    let mut q_heads = Vec::with_capacity(hk);
    let mut k_heads = Vec::with_capacity(hk);
    for h in 0..hk {
        q_heads.push(l2_norm_f64(&conv_out[h * s..(h + 1) * s], w.eps));
        k_heads.push(l2_norm_f64(
            &conv_out[key_dim + h * s..key_dim + (h + 1) * s],
            w.eps,
        ));
    }

    let q_scale = 1.0 / (s as f64).sqrt();
    let mut o_gated = vec![0.0f64; val_dim];
    for h in 0..hv {
        let hk_idx = h % hk;
        let q = &q_heads[hk_idx];
        let k = &k_heads[hk_idx];
        let v = &conv_out[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
        let decay = g[h].exp();
        let b = beta[h];
        let sm = &mut st.s_mat[h * s * s..(h + 1) * s * s];
        for elem in sm.iter_mut() {
            *elem *= decay;
        }
        let mut delta = vec![0.0f64; s];
        for j in 0..s {
            let mut sk = 0.0f64;
            for i in 0..s {
                sk += sm[i * s + j] * k[i];
            }
            delta[j] = (v[j] - sk) * b;
        }
        for i in 0..s {
            let ki = k[i];
            for j in 0..s {
                sm[i * s + j] += ki * delta[j];
            }
        }
        let mut o_h = vec![0.0f64; s];
        for j in 0..s {
            let mut acc = 0.0f64;
            for i in 0..s {
                acc += sm[i * s + j] * (q[i] * q_scale);
            }
            o_h[j] = acc;
        }
        let o_norm = rms_norm_f64(&o_h, &w.ssm_norm, w.eps);
        for j in 0..s {
            o_gated[h * s + j] = o_norm[j] * sigmoid_f64(z[h * s + j]);
        }
    }

    matvec_f64(&w.ssm_out, &o_gated, w.d, val_dim)
}

pub fn gdn_chunked_wy_f64(
    w: &OracleGdnWeights,
    st: &mut OracleGdnState,
    x_seq: &[f64],
    n_tokens: usize,
    chunk_size: usize,
) -> Vec<f64> {
    assert_eq!(x_seq.len(), n_tokens * w.d);
    assert!(chunk_size >= 1);
    let s = w.s_dim;
    let hk = w.h_k;
    let hv = w.h_v;
    let key_dim = hk * s;
    let val_dim = hv * s;
    let conv_ch = 2 * key_dim + val_dim;
    let hist = w.conv_k - 1;

    let mut q_all = vec![0.0f64; n_tokens * key_dim];
    let mut k_all = vec![0.0f64; n_tokens * key_dim];
    let mut v_all = vec![0.0f64; n_tokens * val_dim];
    let mut z_all = vec![0.0f64; n_tokens * val_dim];
    let mut beta_all = vec![0.0f64; n_tokens * hv];
    let mut g_all = vec![0.0f64; n_tokens * hv];

    for t in 0..n_tokens {
        let x = &x_seq[t * w.d..(t + 1) * w.d];
        let qkv_raw = matvec_f64(&w.w_qkv, x, conv_ch, w.d);
        let z = matvec_f64(&w.w_gate, x, val_dim, w.d);
        z_all[t * val_dim..(t + 1) * val_dim].copy_from_slice(&z);
        let b_raw = matvec_f64(&w.w_beta, x, hv, w.d);
        let a_raw = matvec_f64(&w.w_alpha, x, hv, w.d);
        for h in 0..hv {
            beta_all[t * hv + h] = sigmoid_f64(b_raw[h]);
            g_all[t * hv + h] = softplus_f64(a_raw[h] + w.ssm_dt_bias[h]) * w.ssm_a[h];
        }
        let mut conv_out = vec![0.0f64; conv_ch];
        for ch in 0..conv_ch {
            let mut acc = 0.0f64;
            for k in 0..hist {
                acc += w.ssm_conv1d[ch * w.conv_k + k] * st.conv_buf[k * conv_ch + ch];
            }
            acc += w.ssm_conv1d[ch * w.conv_k + hist] * qkv_raw[ch];
            conv_out[ch] = silu_f64(acc);
        }
        if hist > 1 {
            st.conv_buf.copy_within(conv_ch..hist * conv_ch, 0);
        }
        if hist > 0 {
            st.conv_buf[(hist - 1) * conv_ch..hist * conv_ch].copy_from_slice(&qkv_raw);
        }
        for h in 0..hk {
            let qn = l2_norm_f64(&conv_out[h * s..(h + 1) * s], w.eps);
            let kn = l2_norm_f64(&conv_out[key_dim + h * s..key_dim + (h + 1) * s], w.eps);
            q_all[t * key_dim + h * s..t * key_dim + (h + 1) * s].copy_from_slice(&qn);
            k_all[t * key_dim + h * s..t * key_dim + (h + 1) * s].copy_from_slice(&kn);
        }
        v_all[t * val_dim..(t + 1) * val_dim].copy_from_slice(&conv_out[2 * key_dim..]);
    }

    let q_scale = 1.0 / (s as f64).sqrt();
    let mut o_all = vec![0.0f64; n_tokens * val_dim];

    let mut t0 = 0usize;
    while t0 < n_tokens {
        let len = (n_tokens - t0).min(chunk_size);
        for h in 0..hv {
            let hk_idx = h % hk;
            let mut g_cs = vec![0.0f64; len];
            let mut running = 0.0f64;
            for i in 0..len {
                running += g_all[(t0 + i) * hv + h];
                g_cs[i] = running;
            }

            let mut a_mat = vec![0.0f64; len * len];
            for i in 0..len {
                a_mat[i * len + i] = 1.0;
                let bi = beta_all[(t0 + i) * hv + h];
                let ki = &k_all[(t0 + i) * key_dim + hk_idx * s..(t0 + i) * key_dim + (hk_idx + 1) * s];
                for j in 0..i {
                    let kj = &k_all[(t0 + j) * key_dim + hk_idx * s..(t0 + j) * key_dim + (hk_idx + 1) * s];
                    let mut dot = 0.0f64;
                    for d in 0..s {
                        dot += ki[d] * kj[d];
                    }
                    a_mat[i * len + j] = bi * dot * (g_cs[i] - g_cs[j]).exp();
                }
            }

            let mut u_mat = vec![0.0f64; len * s];
            let mut w_mat = vec![0.0f64; len * s];
            for i in 0..len {
                let bi = beta_all[(t0 + i) * hv + h];
                let egi = g_cs[i].exp();
                let ki = &k_all[(t0 + i) * key_dim + hk_idx * s..(t0 + i) * key_dim + (hk_idx + 1) * s];
                let vi = &v_all[(t0 + i) * val_dim + h * s..(t0 + i) * val_dim + (h + 1) * s];
                for d in 0..s {
                    let mut rhs_u = vi[d] * bi;
                    let mut rhs_w = ki[d] * bi * egi;
                    for j in 0..i {
                        let aij = a_mat[i * len + j];
                        rhs_u -= aij * u_mat[j * s + d];
                        rhs_w -= aij * w_mat[j * s + d];
                    }
                    u_mat[i * s + d] = rhs_u;
                    w_mat[i * s + d] = rhs_w;
                }
            }

            let sm = &mut st.s_mat[h * s * s..(h + 1) * s * s];
            let mut v_new = vec![0.0f64; len * s];
            for i in 0..len {
                for j in 0..s {
                    let mut ws = 0.0f64;
                    for d in 0..s {
                        ws += w_mat[i * s + d] * sm[d * s + j];
                    }
                    v_new[i * s + j] = u_mat[i * s + j] - ws;
                }
            }

            for i in 0..len {
                let qi = &q_all[(t0 + i) * key_dim + hk_idx * s..(t0 + i) * key_dim + (hk_idx + 1) * s];
                let egi = g_cs[i].exp();
                let mut o_h = vec![0.0f64; s];
                for j in 0..s {
                    let mut inter = 0.0f64;
                    for d in 0..s {
                        inter += sm[d * s + j] * (qi[d] * q_scale * egi);
                    }
                    let mut intra = 0.0f64;
                    for m in 0..=i {
                        let km = &k_all[(t0 + m) * key_dim + hk_idx * s..(t0 + m) * key_dim + (hk_idx + 1) * s];
                        let mut qk = 0.0f64;
                        for d in 0..s {
                            qk += (qi[d] * q_scale) * km[d];
                        }
                        intra += qk * (g_cs[i] - g_cs[m]).exp() * v_new[m * s + j];
                    }
                    o_h[j] = inter + intra;
                }
                let o_norm = rms_norm_f64(&o_h, &w.ssm_norm, w.eps);
                for j in 0..s {
                    o_all[(t0 + i) * val_dim + h * s + j] =
                        o_norm[j] * sigmoid_f64(z_all[(t0 + i) * val_dim + h * s + j]);
                }
            }

            let g_last = g_cs[len - 1];
            let total_decay = g_last.exp();
            for elem in sm.iter_mut() {
                *elem *= total_decay;
            }
            for m in 0..len {
                let km = &k_all[(t0 + m) * key_dim + hk_idx * s..(t0 + m) * key_dim + (hk_idx + 1) * s];
                let dec_m = (g_last - g_cs[m]).exp();
                for i in 0..s {
                    let ki = km[i] * dec_m;
                    for j in 0..s {
                        sm[i * s + j] += ki * v_new[m * s + j];
                    }
                }
            }
        }
        t0 += len;
    }

    let mut out = vec![0.0f64; n_tokens * w.d];
    for t in 0..n_tokens {
        let y = matvec_f64(&w.ssm_out, &o_all[t * val_dim..(t + 1) * val_dim], w.d, val_dim);
        out[t * w.d..(t + 1) * w.d].copy_from_slice(&y);
    }
    out
}

#[derive(Clone, Debug)]
pub struct OracleQsaWeights {
    pub d: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_freq_base: f64,
    pub idx_n_head: usize,
    pub idx_dim: usize,
    pub compress_ratio: usize,
    pub idx_top_k: usize,
    pub eps: f64,
    pub w_q: Vec<f64>,
    pub w_k: Vec<f64>,
    pub w_v: Vec<f64>,
    pub w_o: Vec<f64>,
    pub q_norm: Vec<f64>,
    pub k_norm: Vec<f64>,
    pub idx_q_proj: Vec<f64>,
    pub idx_k_proj: Vec<f64>,
    pub idx_q_norm: Vec<f64>,
    pub idx_k_norm: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OracleQsaCache {
    pub use_q8_kv: bool,
    pub k_cache: Vec<Vec<f64>>,
    pub v_cache: Vec<Vec<f64>>,
    pub idx_k_raw: Vec<Vec<f64>>,
}

impl OracleQsaCache {
    pub fn new(use_q8_kv: bool) -> Self {
        Self {
            use_q8_kv,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k_raw: Vec::new(),
        }
    }
}

pub fn qsa_step_f64(
    w: &OracleQsaWeights,
    cache: &mut OracleQsaCache,
    x: &[f64],
    pos: usize,
) -> Vec<f64> {
    let hd = w.head_dim;
    let q_full = matvec_f64(&w.w_q, x, w.n_head * hd * 2, w.d);
    let k_raw_kv = matvec_f64(&w.w_k, x, w.n_head_kv * hd, w.d);
    let v_raw_kv = matvec_f64(&w.w_v, x, w.n_head_kv * hd, w.d);

    let mut q_heads = Vec::with_capacity(w.n_head);
    let mut gates = Vec::with_capacity(w.n_head);
    for h in 0..w.n_head {
        let base = h * hd * 2;
        let mut qh = rms_norm_f64(&q_full[base..base + hd], &w.q_norm, w.eps);
        imrope_fp64_inplace(&mut qh, w.n_rot, pos, w.rope_freq_base);
        q_heads.push(qh);
        gates.push(q_full[base + hd..base + 2 * hd].to_vec());
    }

    let mut k_entry = vec![0.0f64; w.n_head_kv * hd];
    let mut v_entry = vec![0.0f64; w.n_head_kv * hd];
    for hk in 0..w.n_head_kv {
        let mut kh = rms_norm_f64(&k_raw_kv[hk * hd..(hk + 1) * hd], &w.k_norm, w.eps);
        imrope_fp64_inplace(&mut kh, w.n_rot, pos, w.rope_freq_base);
        let mut vh = v_raw_kv[hk * hd..(hk + 1) * hd].to_vec();
        if cache.use_q8_kv {
            let (kq, ks) = quantize_q8_f64(&kh);
            kh = dequantize_q8_f64(&kq, ks);
            let (vq, vs) = quantize_q8_f64(&vh);
            vh = dequantize_q8_f64(&vq, vs);
        }
        k_entry[hk * hd..(hk + 1) * hd].copy_from_slice(&kh);
        v_entry[hk * hd..(hk + 1) * hd].copy_from_slice(&vh);
    }
    cache.k_cache.push(k_entry);
    cache.v_cache.push(v_entry);

    let idx_k = matvec_f64(&w.idx_k_proj, x, w.idx_dim, w.d);
    cache.idx_k_raw.push(idx_k);

    let n_kv = cache.k_cache.len();
    let r = w.compress_ratio.max(1);
    let max_selected = (w.idx_top_k + r - 1).min(n_kv);

    let selected: Vec<usize> = if n_kv <= max_selected {
        (0..n_kv).collect()
    } else {
        let q_idx_flat = matvec_f64(&w.idx_q_proj, x, w.idx_n_head * w.idx_dim, w.d);
        let mut q_idx = Vec::with_capacity(w.idx_n_head);
        for h in 0..w.idx_n_head {
            let mut qh = rms_norm_f64(
                &q_idx_flat[h * w.idx_dim..(h + 1) * w.idx_dim],
                &w.idx_q_norm,
                w.eps,
            );
            imrope_fp64_inplace(&mut qh, w.n_rot, pos, w.rope_freq_base);
            q_idx.push(qh);
        }

        let n_full_blocks = n_kv / r;
        let tail_start = n_full_blocks * r;
        let mut cell_scores = vec![0.0f64; n_kv];
        for b in 0..n_full_blocks {
            let mut k_pool = vec![0.0f64; w.idx_dim];
            for j in 0..r {
                let raw = &cache.idx_k_raw[b * r + j];
                for d in 0..w.idx_dim {
                    k_pool[d] += raw[d];
                }
            }
            for v in &mut k_pool {
                *v /= r as f64;
            }
            let mut k_b = rms_norm_f64(&k_pool, &w.idx_k_norm, w.eps);
            imrope_fp64_inplace(&mut k_b, w.n_rot, b * r, w.rope_freq_base);
            let mut sc = 0.0f64;
            for h in 0..w.idx_n_head {
                let mut dot = 0.0f64;
                for d in 0..w.idx_dim {
                    dot += q_idx[h][d] * k_b[d];
                }
                if dot > 0.0 {
                    sc += dot;
                }
            }
            for j in 0..r {
                cell_scores[b * r + j] = sc;
            }
        }
        for c in tail_start..n_kv {
            cell_scores[c] = 1e9;
        }
        let mut idxs: Vec<usize> = (0..n_kv).collect();
        idxs.sort_by(|&a, &b| {
            cell_scores[b]
                .total_cmp(&cell_scores[a])
                .then_with(|| a.cmp(&b))
        });
        idxs.truncate(max_selected);
        idxs.sort_unstable();
        idxs
    };

    let kq_scale = 1.0 / (hd as f64).sqrt();
    let group_sz = w.n_head / w.n_head_kv;
    let mut attn_concat = vec![0.0f64; w.n_head * hd];

    for h in 0..w.n_head {
        let hk = h / group_sz;
        let qh = &q_heads[h];
        let mut logits = Vec::with_capacity(selected.len());
        let mut max_l = f64::NEG_INFINITY;
        for &c in &selected {
            let kh = &cache.k_cache[c][hk * hd..(hk + 1) * hd];
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += qh[d] * kh[d];
            }
            let l = dot * kq_scale;
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut sum_e = 0.0f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_e += *l;
        }
        let mut out_h = vec![0.0f64; hd];
        for (&c, &p) in selected.iter().zip(logits.iter()) {
            let w_p = p / sum_e;
            let vh = &cache.v_cache[c][hk * hd..(hk + 1) * hd];
            for d in 0..hd {
                out_h[d] += w_p * vh[d];
            }
        }
        for d in 0..hd {
            attn_concat[h * hd + d] = out_h[d] * sigmoid_f64(gates[h][d]);
        }
    }

    matvec_f64(&w.w_o, &attn_concat, w.d, w.n_head * hd)
}

#[derive(Clone, Debug)]
pub struct OraclePleWeights {
    pub d: usize,
    pub hc: usize,
    pub conv_k: usize,
    pub dilation: usize,
    pub eps: f64,
    pub hash: PleHashConfig,
    pub table: Vec<f64>,
    pub ple_key: Vec<f64>,
    pub ple_value: Vec<f64>,
    pub ple_norm_key: Vec<f64>,
    pub ple_norm_query: Vec<f64>,
    pub ple_norm_conv: Vec<f64>,
    pub ple_conv1d: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct OraclePleState {
    pub hc_dim: usize,
    pub conv_k: usize,
    pub dilation: usize,
    pub hist_len: usize,
    pub ring: Vec<f64>,
}

impl OraclePleState {
    pub fn new(hc_dim: usize, conv_k: usize, dilation: usize) -> Self {
        let hist_len = conv_k.saturating_sub(1) * dilation;
        Self {
            hc_dim,
            conv_k,
            dilation,
            hist_len,
            ring: vec![0.0f64; hist_len * hc_dim],
        }
    }
}

pub fn ple_step_f64(
    w: &OraclePleWeights,
    st: &mut OraclePleState,
    tokens_so_far: &[i32],
    res_hc: &[f64],
) -> Vec<f64> {
    let d = w.d;
    let hc = w.hc;
    let hc_dim = d * hc;
    let pos = tokens_so_far.len() - 1;
    let mut row_ids = vec![0u32; w.hash.n_heads];
    ple_hash_sequence(&w.hash, tokens_so_far, pos, &mut row_ids);

    let mut emb = vec![0.0f64; d];
    for (hi, &rid) in row_ids.iter().enumerate() {
        let src0 = (rid as usize) * w.hash.head_dim;
        emb[hi * w.hash.head_dim..(hi + 1) * w.hash.head_dim]
            .copy_from_slice(&w.table[src0..src0 + w.hash.head_dim]);
    }

    let key_raw = matvec_f64(&w.ple_key, &emb, hc_dim, d);
    let val = matvec_f64(&w.ple_value, &emb, d, d);
    let key = grouped_rms_norm_f64(&key_raw, &w.ple_norm_key, d, hc, w.eps);
    let query = grouped_rms_norm_f64(res_hc, &w.ple_norm_query, d, hc, w.eps);

    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut gated = vec![0.0f64; hc_dim];
    for c in 0..hc {
        let mut s = 0.0f64;
        for i in 0..d {
            s += key[c * d + i] * query[c * d + i];
        }
        s *= inv_sqrt_d;
        let sgn = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = sigmoid_f64(sgn * s.abs().max(1e-6).sqrt());
        for i in 0..d {
            gated[c * d + i] = val[i] * gate;
        }
    }

    let normed = grouped_rms_norm_f64(&gated, &w.ple_norm_conv, d, hc, w.eps);
    let mut conv_out = vec![0.0f64; hc_dim];
    for ch in 0..hc_dim {
        let mut acc = 0.0f64;
        for k in 0..w.conv_k {
            let wt = w.ple_conv1d[ch * w.conv_k + k];
            let x = if k + 1 == w.conv_k {
                normed[ch]
            } else {
                let lag = (w.conv_k - 1 - k) * w.dilation;
                let slot = st.hist_len - lag;
                st.ring[slot * hc_dim + ch]
            };
            acc += wt * x;
        }
        conv_out[ch] = silu_f64(acc);
    }
    if st.hist_len > 0 {
        if st.hist_len > 1 {
            st.ring.copy_within(hc_dim..st.hist_len * hc_dim, 0);
        }
        st.ring[(st.hist_len - 1) * hc_dim..st.hist_len * hc_dim].copy_from_slice(&normed);
    }

    let mut out = vec![0.0f64; hc_dim];
    for i in 0..hc_dim {
        out[i] = res_hc[i] + gated[i] + conv_out[i];
    }
    out
}

#[derive(Clone, Debug)]
pub struct OracleMoeWeights {
    pub d: usize,
    pub ff: usize,
    pub ff_shexp: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub w_router: Vec<f64>,
    pub w_gate: Vec<Vec<f64>>,
    pub w_up: Vec<Vec<f64>>,
    pub w_down: Vec<Vec<f64>>,
    pub w_shexp_gate_inp: Vec<f64>,
    pub w_shexp_gate: Vec<f64>,
    pub w_shexp_up: Vec<f64>,
    pub w_shexp_down: Vec<f64>,
}

pub fn moe_step_f64(w: &OracleMoeWeights, x: &[f64]) -> (Vec<f64>, Vec<(usize, f64)>) {
    let logits = matvec_f64(&w.w_router, x, w.n_expert, w.d);
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<f64> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_p: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum_p;
    }

    let mut order: Vec<usize> = (0..w.n_expert).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    order.truncate(w.top_k);
    let top_sum: f64 = order.iter().map(|&e| probs[e]).sum();
    let routed: Vec<(usize, f64)> = order.iter().map(|&e| (e, probs[e] / top_sum)).collect();

    let mut out = vec![0.0f64; w.d];
    for &(eid, wt) in &routed {
        let g = matvec_f64(&w.w_gate[eid], x, w.ff, w.d);
        let u = matvec_f64(&w.w_up[eid], x, w.ff, w.d);
        let mid: Vec<f64> = g.iter().zip(u.iter()).map(|(&gv, &uv)| silu_f64(gv) * uv).collect();
        let dn = matvec_f64(&w.w_down[eid], &mid, w.d, w.ff);
        for i in 0..w.d {
            out[i] += wt * dn[i];
        }
    }

    let mut sh_dot = 0.0f64;
    for i in 0..w.d {
        sh_dot += w.w_shexp_gate_inp[i] * x[i];
    }
    let sh_gate = sigmoid_f64(sh_dot);
    let sg = matvec_f64(&w.w_shexp_gate, x, w.ff_shexp, w.d);
    let su = matvec_f64(&w.w_shexp_up, x, w.ff_shexp, w.d);
    let smid: Vec<f64> = sg.iter().zip(su.iter()).map(|(&gv, &uv)| silu_f64(gv) * uv).collect();
    let sdn = matvec_f64(&w.w_shexp_down, &smid, w.d, w.ff_shexp);
    for i in 0..w.d {
        out[i] += sh_gate * sdn[i];
    }

    (out, routed)
}

#[derive(Clone, Debug)]
pub enum OracleMixerWeights {
    Gdn(OracleGdnWeights),
    Qsa(OracleQsaWeights),
}

#[derive(Clone, Debug)]
pub struct OracleLayerWeights {
    pub hc_attn_norm: Vec<f64>,
    pub hc_attn_down: Vec<f64>,
    pub hc_attn_up: Vec<f64>,
    pub hc_attn_inject: Vec<f64>,
    pub hc_ffn_norm: Vec<f64>,
    pub hc_ffn_down: Vec<f64>,
    pub hc_ffn_up: Vec<f64>,
    pub hc_ffn_inject: Vec<f64>,
    pub ple: Option<OraclePleWeights>,
    pub mixer: OracleMixerWeights,
    pub moe: OracleMoeWeights,
}

#[derive(Clone, Debug)]
pub struct OracleMtpWeights {
    pub enorm: Vec<f64>,
    pub hnorm: Vec<f64>,
    pub eh_proj: Vec<f64>,
    pub hc_head_norm: Vec<f64>,
    pub hc_head_down: Vec<f64>,
    pub hc_head_up: Vec<f64>,
    pub block: OracleLayerWeights,
}

#[derive(Clone, Debug)]
pub struct MiniQwen4Model {
    pub d: usize,
    pub vocab: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub eps: f64,
    pub tok_embd: Vec<f64>,
    pub layers: Vec<OracleLayerWeights>,
    pub output_hc_norm: Vec<f64>,
    pub output_hc_down: Vec<f64>,
    pub output_hc_up: Vec<f64>,
    pub output: Vec<f64>,
    pub mtp: Option<OracleMtpWeights>,
}

#[derive(Clone, Debug)]
pub enum OracleMixerState {
    Gdn(OracleGdnState),
    Qsa(OracleQsaCache),
}

#[derive(Clone, Debug)]
pub struct MiniQwen4State {
    pub mixers: Vec<OracleMixerState>,
    pub ple_states: Vec<Option<OraclePleState>>,
    pub mtp_qsa: Option<OracleQsaCache>,
    pub tokens: Vec<i32>,
}

impl MiniQwen4State {
    pub fn new(m: &MiniQwen4Model, use_q8_kv: bool) -> Self {
        let mut mixers = Vec::with_capacity(m.layers.len());
        let mut ple_states = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            match &l.mixer {
                OracleMixerWeights::Gdn(g) => {
                    mixers.push(OracleMixerState::Gdn(OracleGdnState::new(
                        g.s_dim, g.h_k, g.h_v, g.conv_k,
                    )));
                }
                OracleMixerWeights::Qsa(_) => {
                    mixers.push(OracleMixerState::Qsa(OracleQsaCache::new(use_q8_kv)));
                }
            }
            ple_states.push(
                l.ple
                    .as_ref()
                    .map(|p| OraclePleState::new(m.d * m.hc, p.conv_k, p.dilation)),
            );
        }
        let mtp_qsa = m.mtp.as_ref().map(|_| OracleQsaCache::new(use_q8_kv));
        Self {
            mixers,
            ple_states,
            mtp_qsa,
            tokens: Vec::new(),
        }
    }
}

pub struct MiniQwen4StepOut {
    pub logits: Vec<f64>,
    pub pre_output_hc: Vec<f64>,
}

impl MiniQwen4Model {
    pub fn forward_token(&self, st: &mut MiniQwen4State, token_id: i32) -> MiniQwen4StepOut {
        let pos = st.tokens.len();
        st.tokens.push(token_id);
        let tok_u = token_id as usize;
        let emb = &self.tok_embd[tok_u * self.d..(tok_u + 1) * self.d];
        let mut res_hc = vec![0.0f64; self.d * self.hc];
        for c in 0..self.hc {
            res_hc[c * self.d..(c + 1) * self.d].copy_from_slice(emb);
        }

        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            if let (Some(pw), Some(ps)) = (&l.ple, &mut st.ple_states[il]) {
                res_hc = ple_step_f64(pw, ps, &st.tokens, &res_hc);
            }
            let (cur, inject_attn) = hc_mix_split_f64(
                &res_hc,
                &l.hc_attn_norm,
                &l.hc_attn_down,
                &l.hc_attn_up,
                Some(&l.hc_attn_inject),
                self.d,
                self.hc,
                self.hc_lr,
                self.eps,
            );
            let attn_out = match (&l.mixer, &mut st.mixers[il]) {
                (OracleMixerWeights::Gdn(gw), OracleMixerState::Gdn(gs)) => {
                    gdn_step_f64(gw, gs, &cur)
                }
                (OracleMixerWeights::Qsa(qw), OracleMixerState::Qsa(qc)) => {
                    qsa_step_f64(qw, qc, &cur, pos)
                }
                _ => unreachable!(),
            };
            res_hc = hc_combine_f64(&res_hc, &attn_out, inject_attn.as_ref().unwrap(), self.d, self.hc);

            let (ffn_in, inject_ffn) = hc_mix_split_f64(
                &res_hc,
                &l.hc_ffn_norm,
                &l.hc_ffn_down,
                &l.hc_ffn_up,
                Some(&l.hc_ffn_inject),
                self.d,
                self.hc,
                self.hc_lr,
                self.eps,
            );
            let (ffn_out, _) = moe_step_f64(&l.moe, &ffn_in);
            res_hc = hc_combine_f64(&res_hc, &ffn_out, inject_ffn.as_ref().unwrap(), self.d, self.hc);
        }

        let pre_output_hc = res_hc.clone();
        let (final_hidden, _) = hc_mix_split_f64(
            &res_hc,
            &self.output_hc_norm,
            &self.output_hc_down,
            &self.output_hc_up,
            None,
            self.d,
            self.hc,
            self.hc_lr,
            self.eps,
        );
        let logits = matvec_f64(&self.output, &final_hidden, self.vocab, self.d);
        MiniQwen4StepOut {
            logits,
            pre_output_hc,
        }
    }

    pub fn forward_mtp_step(
        &self,
        st: &mut MiniQwen4State,
        prev_h_flat: &[f64],
        draft_token_id: i32,
        pos: usize,
    ) -> MiniQwen4StepOut {
        let mtp = self.mtp.as_ref().expect("model has no MTP weights");
        let qsa_cache = st.mtp_qsa.as_mut().expect("state has no MTP QSA cache");
        let hc_dim = self.d * self.hc;
        assert_eq!(prev_h_flat.len(), hc_dim);

        let h_norm = rms_norm_f64(prev_h_flat, &mtp.hnorm, self.eps);
        let tok_u = draft_token_id as usize;
        let e_norm = rms_norm_f64(
            &self.tok_embd[tok_u * self.d..(tok_u + 1) * self.d],
            &mtp.enorm,
            self.eps,
        );

        let mut res_hc = vec![0.0f64; hc_dim];
        for c in 0..self.hc {
            let mut eh = vec![0.0f64; 2 * self.d];
            eh[..self.d].copy_from_slice(&e_norm);
            eh[self.d..].copy_from_slice(&h_norm[c * self.d..(c + 1) * self.d]);
            let proj = matvec_f64(&mtp.eh_proj, &eh, self.d, 2 * self.d);
            res_hc[c * self.d..(c + 1) * self.d].copy_from_slice(&proj);
        }

        let b = &mtp.block;
        let (cur, inject_attn) = hc_mix_split_f64(
            &res_hc,
            &b.hc_attn_norm,
            &b.hc_attn_down,
            &b.hc_attn_up,
            Some(&b.hc_attn_inject),
            self.d,
            self.hc,
            self.hc_lr,
            self.eps,
        );
        let attn_out = match &b.mixer {
            OracleMixerWeights::Qsa(qw) => qsa_step_f64(qw, qsa_cache, &cur, pos),
            OracleMixerWeights::Gdn(_) => panic!("MTP block must be QSA"),
        };
        res_hc = hc_combine_f64(&res_hc, &attn_out, inject_attn.as_ref().unwrap(), self.d, self.hc);

        let (ffn_in, inject_ffn) = hc_mix_split_f64(
            &res_hc,
            &b.hc_ffn_norm,
            &b.hc_ffn_down,
            &b.hc_ffn_up,
            Some(&b.hc_ffn_inject),
            self.d,
            self.hc,
            self.hc_lr,
            self.eps,
        );
        let (ffn_out, _) = moe_step_f64(&b.moe, &ffn_in);
        res_hc = hc_combine_f64(&res_hc, &ffn_out, inject_ffn.as_ref().unwrap(), self.d, self.hc);

        let pre_output_hc = res_hc.clone();
        let (final_hidden, _) = hc_mix_split_f64(
            &res_hc,
            &mtp.hc_head_norm,
            &mtp.hc_head_down,
            &mtp.hc_head_up,
            None,
            self.d,
            self.hc,
            self.hc_lr,
            self.eps,
        );
        let logits = matvec_f64(&self.output, &final_hidden, self.vocab, self.d);
        MiniQwen4StepOut {
            logits,
            pre_output_hc,
        }
    }
}
