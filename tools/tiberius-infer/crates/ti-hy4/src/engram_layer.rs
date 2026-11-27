//! `Hy4-Flash` Engram layer (`L1, L11, L21, L31`) using `ti-engram` `MAP_SHARED` `fsdax`.

use std::path::Path;

use ti_engram::{
    dequant_engram_row, engram_hash, EngramReader, ENGRAM_COLS, ENGRAM_ROW_BYTES, ENGRAM_ROW_DIM,
};
use ti_format::StrataFile;

use crate::mhc::sigmoid_f32;
use crate::weights::Hy4Weights;

const ENGRAM_EPS: f32 = 1.1920929e-7; // FLT_EPSILON matching hy4_kernels.hip.h

pub struct EngramRuntime {
    pub reader: EngramReader,
}

impl EngramRuntime {
    pub fn open(shard_path: &Path, trunk_sf: &StrataFile) -> Result<Self, String> {
        let reader = EngramReader::open(shard_path, Some(trunk_sf))?;
        Ok(Self { reader })
    }
}

/// Apply one Engram module `mo` at layer `il` (`1, 11, 21, 31`) in-place on 4-stream `x [T, 4, 3072]`.
pub fn apply_engram_layer(
    weights: &Hy4Weights,
    eng: &EngramRuntime,
    mo: usize,
    il: usize,
    tok_all: &[i32],
    p0: usize,
    t: usize,
    x: &mut [f32],
) -> Result<(), String> {
    let cfg = weights.cfg();
    let ecfg = &weights.manifest.engram;
    let hid = cfg.hidden;
    let nhc = cfg.hc_mult;
    assert_eq!(x.len(), t * nhc * hid);

    let mut row_ids = vec![0u64; t * ENGRAM_COLS];
    let mut valid = vec![0u8; t * ENGRAM_COLS];
    engram_hash(ecfg, mo, tok_all, p0, p0 + t, &mut row_ids, &mut valid);

    let mut raw_rows = vec![0u8; t * ENGRAM_COLS * ENGRAM_ROW_BYTES];
    eng.reader.fetch_raw(&row_ids, &mut raw_rows)?;

    let p = format!("model.layers.{il}.engram_layer");
    let mut lnw = Vec::with_capacity(ENGRAM_COLS);
    for c in 0..ENGRAM_COLS {
        lnw.push(weights.read_f32_vec(&format!("{p}.lookup_per_head_norms.{c}.weight"))?);
    }

    // 1. Dequantize & RMSNorm each 96-dim lookup head -> er [T, 1536]
    let mut er = vec![0.0f32; t * (ENGRAM_COLS * ENGRAM_ROW_DIM)];
    let mut tmp96 = [0.0f32; ENGRAM_ROW_DIM];
    for tok in 0..t {
        for c in 0..ENGRAM_COLS {
            let idx = tok * ENGRAM_COLS + c;
            if valid[idx] == 0 {
                continue;
            }
            let raw = &raw_rows[idx * ENGRAM_ROW_BYTES..(idx + 1) * ENGRAM_ROW_BYTES];
            dequant_engram_row(raw, &mut tmp96);
            let mut ss = 0.0f32;
            for &v in &tmp96 {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss / (ENGRAM_ROW_DIM as f32) + ENGRAM_EPS).sqrt();
            let nw = &lnw[c];
            let dst = &mut er[tok * (ENGRAM_COLS * ENGRAM_ROW_DIM) + c * ENGRAM_ROW_DIM
                ..tok * (ENGRAM_COLS * ENGRAM_ROW_DIM) + (c + 1) * ENGRAM_ROW_DIM];
            for i in 0..ENGRAM_ROW_DIM {
                dst[i] = tmp96[i] * inv * nw[i];
            }
        }
    }

    // 2. 5 projections (key_projs.0..3 + value_proj) sharing `er` activations
    let er_dyn = weights.prepare_dyn_act(&er, t, ENGRAM_COLS * ENGRAM_ROW_DIM, true);
    let mut keys = vec![vec![0.0f32; t * hid]; nhc];
    for j in 0..nhc {
        weights.linear(
            &format!("{p}.key_projs.{j}.weight"),
            &er,
            Some(&er_dyn),
            t,
            &mut keys[j],
            true,
        )?;
    }
    let mut val = vec![0.0f32; t * hid];
    weights.linear(
        &format!("{p}.value_proj.weight"),
        &er,
        Some(&er_dyn),
        t,
        &mut val,
        true,
    )?;

    // 3. Load biases, norm_key * norm_query, pre_gamma, per_hc_scales -> k_engram_apply
    let val_bias = weights.read_f32_vec(&format!("{p}.value_proj.bias"))?;
    let pre_gamma = weights.read_f32_vec(&format!("{p}.unified_pre_gamma"))?;
    let mut key_bias = Vec::with_capacity(nhc);
    let mut egate = Vec::with_capacity(nhc);
    let mut hcs = Vec::with_capacity(nhc);
    for j in 0..nhc {
        key_bias.push(weights.read_f32_vec(&format!("{p}.key_projs.{j}.bias"))?);
        let nk = weights.read_f32_vec(&format!("{p}.norm_key.{j}.weight"))?;
        let nq = weights.read_f32_vec(&format!("{p}.norm_query.{j}.weight"))?;
        let gg: Vec<f32> = nk.iter().zip(nq.iter()).map(|(&a, &b)| a * b).collect();
        egate.push(gg);
        hcs.push(weights.read_f32_vec(&format!("{p}.unified_per_hc_scales.{j}"))?);
    }

    let inv_sqrt_hid = 1.0f32 / (hid as f32).sqrt();
    for tok in 0..t {
        let anyv = valid[tok * ENGRAM_COLS..(tok + 1) * ENGRAM_COLS]
            .iter()
            .any(|&v| v != 0);
        if !anyv {
            continue;
        }
        let v_sl = &val[tok * hid..(tok + 1) * hid];
        let mut sv = 0.0f32;
        for d in 0..hid {
            let vv = v_sl[d] + val_bias[d];
            sv += vv * vv;
        }
        let vi = 1.0f32 / (sv / (hid as f32) + ENGRAM_EPS).sqrt();

        for j in 0..nhc {
            let xs = &mut x[(tok * nhc + j) * hid..(tok * nhc + j + 1) * hid];
            let k_sl = &keys[j][tok * hid..(tok + 1) * hid];
            let kb = &key_bias[j];
            let eg = &egate[j];
            let hc = &hcs[j];

            let mut sx = 0.0f32;
            let mut sk = 0.0f32;
            for d in 0..hid {
                let a = xs[d];
                let k = k_sl[d] + kb[d];
                sx += a * a;
                sk += k * k;
            }
            let xi = 1.0f32 / (sx / (hid as f32) + ENGRAM_EPS).sqrt();
            let ki = 1.0f32 / (sk / (hid as f32) + ENGRAM_EPS).sqrt();

            let mut dot = 0.0f32;
            for d in 0..hid {
                let a = xs[d];
                let k = k_sl[d] + kb[d];
                dot += (a * xi) * (k * ki) * eg[d];
            }
            dot *= inv_sqrt_hid;
            let mag = dot.abs().max(1e-6).sqrt();
            let gate = sigmoid_f32(if dot < 0.0 { -mag } else { mag });

            for d in 0..hid {
                let vv = v_sl[d] + val_bias[d];
                xs[d] += (vv * vi * pre_gamma[d]) * (gate + hc[d]);
            }
        }
    }

    Ok(())
}
