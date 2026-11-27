//! `Hy4-Flash` MLP layers: `L0` dense SwiGLU and `L1..41` `LatentMoE` + `shared_experts`.

use ti_cpu::{MoePool, HY4_D, HY4_E, HY4_TOPK};

use crate::mhc::{add_rms_post, hc_pre_mix_norm, sigmoid_f32};
use crate::weights::Hy4Weights;

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Top-16 router (`F32` gate.weight -> sigmoid -> + bias -> top-16 tie-break lower index -> renorm * 3.998).
pub fn route_topk(
    logits: &[f32],
    bias: &[f32],
    t: usize,
    n_experts: usize,
    top_k: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    assert_eq!(logits.len(), t * n_experts);
    assert_eq!(bias.len(), n_experts);
    let mut out_idx = vec![0i32; t * top_k];
    let mut out_w = vec![0.0f32; t * top_k];
    let mut p = vec![0.0f32; n_experts];
    let mut scores = vec![0.0f32; n_experts];

    for tok in 0..t {
        let lg = &logits[tok * n_experts..(tok + 1) * n_experts];
        for e in 0..n_experts {
            let pe = sigmoid_f32(lg[e]);
            p[e] = pe;
            scores[e] = pe + bias[e];
        }
        let mut psum = 0.0f32;
        for k in 0..top_k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_e = usize::MAX;
            for e in 0..n_experts {
                let v = scores[e];
                if v > best_v || (v == best_v && e < best_e) {
                    best_v = v;
                    best_e = e;
                }
            }
            if best_e >= n_experts {
                best_e = 0;
            }
            scores[best_e] = f32::NEG_INFINITY;
            out_idx[tok * top_k + k] = best_e as i32;
            psum += p[best_e];
        }
        let inv = scale / (psum + 1e-20);
        for k in 0..top_k {
            let e = out_idx[tok * top_k + k] as usize;
            out_w[tok * top_k + k] = p[e] * inv;
        }
    }
    (out_idx, out_w)
}

/// Execute MLP sublayer (`il == 0` dense, `il >= 1` LatentMoE + shared_experts) updating 4-stream `x`.
pub fn mlp_layer(
    weights: &Hy4Weights,
    moe_pool: &MoePool,
    il: usize,
    t: usize,
    x: &mut [f32],
) -> Result<(), String> {
    let cfg = weights.cfg();
    let hid = cfg.hidden;
    let nhc = cfg.hc_mult;
    let l_p = format!("model.layers.{il}");
    let pm = format!("{l_p}.mlp");

    let hfn = weights.read_f32_vec(&format!("{l_p}.hc_mlp_layer.hc_pre.hc_fn"))?;
    let hsc = weights.read_f32_vec(&format!("{l_p}.hc_mlp_layer.hc_pre.hc_scale"))?;
    let hbs = weights.read_f32_vec(&format!("{l_p}.hc_mlp_layer.hc_pre.hc_base"))?;
    let post_attn_ln = weights.read_f32_vec(&format!("{l_p}.post_attention_layernorm.weight"))?;

    let mut cur = vec![0.0f32; t * hid];
    let mut post = vec![0.0f32; t * nhc];
    hc_pre_mix_norm(
        x,
        &hfn,
        &hsc,
        &hbs,
        Some(&post_attn_ln),
        8,
        t,
        cfg,
        &mut cur,
        Some(&mut post),
    );
    let cur_dyn = weights.prepare_dyn_act(&cur, t, hid, true);

    if il == 0 {
        let inter = weights.trunk_tensor(&format!("{pm}.gate_proj.weight"))?.0.shape[0] as usize;
        let mut g = vec![0.0f32; t * inter];
        let mut u = vec![0.0f32; t * inter];
        weights.linear(&format!("{pm}.gate_proj.weight"), &cur, Some(&cur_dyn), t, &mut g, true)?;
        weights.linear(&format!("{pm}.up_proj.weight"), &cur, Some(&cur_dyn), t, &mut u, true)?;
        let mut h = vec![0.0f32; t * inter];
        for i in 0..(t * inter) {
            h[i] = silu_f32(g[i]) * u[i];
        }
        let mut down_out = vec![0.0f32; t * hid];
        weights.linear(&format!("{pm}.down_proj.weight"), &h, None, t, &mut down_out, true)?;
        let post_fc2_norm = weights.read_f32_vec(&format!("{pm}.post_fc2_norm.weight"))?;
        add_rms_post(
            &down_out,
            None,
            &post_fc2_norm,
            x,
            &post,
            t,
            hid,
            nhc,
            cfg.rms_eps,
        );
        return Ok(());
    }

    // L1..41: Router -> routed_expert_down_proj -> MoePool -> routed_expert_up_proj + shared_experts
    let mut router_logits = vec![0.0f32; t * HY4_E];
    weights.linear(&format!("{pm}.gate.weight"), &cur, None, t, &mut router_logits, true)?;
    let router_bias = weights.read_f32_vec(&format!("{pm}.gate.e_score_correction_bias"))?;
    let (eids, ew) = route_topk(
        &router_logits,
        &router_bias,
        t,
        cfg.n_experts,
        HY4_TOPK,
        cfg.routed_scale,
    );

    let mut z_in = vec![0.0f32; t * HY4_D];
    weights.linear(
        &format!("{pm}.routed_expert_down_proj.weight"),
        &cur,
        Some(&cur_dyn),
        t,
        &mut z_in,
        true,
    )?;

    let mut z_out = vec![0.0f32; t * HY4_D];
    moe_pool.forward_layer(&weights.arena, il - 1, t, &z_in, &eids, &ew, &mut z_out, true, 2);
    weights.arena.release_layer_mmap_pages(il - 1, &eids);

    let mut f2 = vec![0.0f32; t * hid];
    weights.linear(
        &format!("{pm}.routed_expert_up_proj.weight"),
        &z_out,
        None,
        t,
        &mut f2,
        true,
    )?;

    // Shared experts (unclamped SwiGLU)
    let mut sg = vec![0.0f32; t * HY4_D];
    let mut su = vec![0.0f32; t * HY4_D];
    weights.linear(
        &format!("{pm}.shared_experts.gate_proj.weight"),
        &cur,
        Some(&cur_dyn),
        t,
        &mut sg,
        true,
    )?;
    weights.linear(
        &format!("{pm}.shared_experts.up_proj.weight"),
        &cur,
        Some(&cur_dyn),
        t,
        &mut su,
        true,
    )?;
    let mut sh = vec![0.0f32; t * HY4_D];
    for i in 0..(t * HY4_D) {
        sh[i] = silu_f32(sg[i]) * su[i];
    }
    let mut f3m = vec![0.0f32; t * hid];
    weights.linear(
        &format!("{pm}.shared_experts.down_proj.weight"),
        &sh,
        None,
        t,
        &mut f3m,
        true,
    )?;

    let combine_norm = weights.read_f32_vec(&format!("{pm}.combine_output_norm.weight"))?;
    add_rms_post(
        &f2,
        Some(&f3m),
        &combine_norm,
        x,
        &post,
        t,
        hid,
        nhc,
        cfg.rms_eps,
    );
    Ok(())
}
