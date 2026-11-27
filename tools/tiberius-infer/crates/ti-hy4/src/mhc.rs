//! 4-stream `mHC` residual mixing and `RMSNorm` (`hy4_kernels.hip.h`).

use ti_format::Hy4Config;

/// Compute `out[t, i] = input[t, i] * rsqrt(mean(input[t]^2) + eps) * w_opt[i]`.
pub fn rmsnorm_rows(
    input: &[f32],
    w_opt: Option<&[f32]>,
    out: &mut [f32],
    d: usize,
    eps: f32,
) {
    assert_eq!(input.len(), out.len());
    assert_eq!(input.len() % d, 0);
    if let Some(w) = w_opt {
        assert_eq!(w.len(), d);
    }
    let rows = input.len() / d;
    for r in 0..rows {
        let x = &input[r * d..(r + 1) * d];
        let y = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (d as f32) + eps).sqrt();
        if let Some(w) = w_opt {
            for i in 0..d {
                y[i] = x[i] * inv * w[i];
            }
        } else {
            for i in 0..d {
                y[i] = x[i] * inv;
            }
        }
    }
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// `hc_pre`: flatten `[T, 4, 3072]` -> `pre[T, 4]`, optional `post[T, 4]` (`nout == 8`),
/// collapse `cur = sum_h pre[h]*x[h]`, then `cur_out = rmsnorm(cur, norm_w, rms_eps)`.
pub fn hc_pre_mix_norm(
    x: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    norm_w: Option<&[f32]>,
    nout: usize,
    t: usize,
    cfg: &Hy4Config,
    cur_out: &mut [f32],
    mut post_out: Option<&mut [f32]>,
) {
    let nhc = cfg.hc_mult;
    let hid = cfg.hidden;
    let k = nhc * hid;
    assert!(nout == 4 || nout == 8);
    assert_eq!(x.len(), t * k);
    assert_eq!(hc_fn.len(), nout * k);
    assert_eq!(hc_base.len(), nout);
    assert_eq!(cur_out.len(), t * hid);
    if let Some(ref p) = post_out {
        assert_eq!(p.len(), t * nhc);
    }

    for tok in 0..t {
        let xt = &x[tok * k..(tok + 1) * k];
        let mut ss = 0.0f32;
        let mut acc = [0.0f32; 8];
        for i in 0..k {
            let v = xt[i];
            ss += v * v;
            for j in 0..nout {
                acc[j] += v * hc_fn[j * k + i];
            }
        }
        let inv = 1.0f32 / (ss / (k as f32) + cfg.rms_eps).sqrt();

        let mut pre = [0.0f32; 4];
        for h in 0..nhc {
            let m = acc[h] * inv;
            pre[h] = sigmoid_f32(m * hc_scale[0] + hc_base[h]) + cfg.hc_eps;
        }
        if nout == 8 {
            if let Some(ref mut p_all) = post_out {
                let p_dst = &mut p_all[tok * nhc..(tok + 1) * nhc];
                for h in 0..nhc {
                    let m = acc[nhc + h] * inv;
                    p_dst[h] = cfg.hc_mag * sigmoid_f32(m * hc_scale[1] + hc_base[nhc + h]) + cfg.hc_eps;
                }
            }
        }

        // Collapse cur = sum_h pre[h] * xt[h] and apply RMSNorm(norm_w)
        let c_dst = &mut cur_out[tok * hid..(tok + 1) * hid];
        let mut c_ss = 0.0f32;
        for d in 0..hid {
            let c = xt[d] * pre[0]
                + xt[hid + d] * pre[1]
                + xt[2 * hid + d] * pre[2]
                + xt[3 * hid + d] * pre[3];
            c_dst[d] = c;
            c_ss += c * c;
        }
        let c_inv = 1.0f32 / (c_ss / (hid as f32) + cfg.rms_eps).sqrt();
        if let Some(nw) = norm_w {
            for d in 0..hid {
                c_dst[d] = c_dst[d] * c_inv * nw[d];
            }
        } else {
            for d in 0..hid {
                c_dst[d] *= c_inv;
            }
        }
    }
}

/// Fused `s = rmsnorm(a + b_opt, norm_w, eps); x[t][h] += s * post[t][h]`.
pub fn add_rms_post(
    a: &[f32],
    b_opt: Option<&[f32]>,
    norm_w: &[f32],
    x: &mut [f32],
    post: &[f32],
    t: usize,
    hid: usize,
    nhc: usize,
    eps: f32,
) {
    assert_eq!(a.len(), t * hid);
    if let Some(b) = b_opt {
        assert_eq!(b.len(), t * hid);
    }
    assert_eq!(norm_w.len(), hid);
    assert_eq!(x.len(), t * nhc * hid);
    assert_eq!(post.len(), t * nhc);

    let mut tmp = vec![0.0f32; hid];
    for tok in 0..t {
        let ao = &a[tok * hid..(tok + 1) * hid];
        let mut ss = 0.0f32;
        if let Some(b) = b_opt {
            let bo = &b[tok * hid..(tok + 1) * hid];
            for d in 0..hid {
                let v = ao[d] + bo[d];
                tmp[d] = v;
                ss += v * v;
            }
        } else {
            for d in 0..hid {
                let v = ao[d];
                tmp[d] = v;
                ss += v * v;
            }
        }
        let inv = 1.0f32 / (ss / (hid as f32) + eps).sqrt();
        let p = &post[tok * nhc..(tok + 1) * nhc];
        let xt = &mut x[tok * nhc * hid..(tok + 1) * nhc * hid];
        for d in 0..hid {
            let s = tmp[d] * inv * norm_w[d];
            for h in 0..nhc {
                xt[h * hid + d] += s * p[h];
            }
        }
    }
}
