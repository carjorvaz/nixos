use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use ti_cpu::{
    fp32_to_fp16_bits, quantize_dyn_act_row, round_f16, rows_gemm_dyn_dispatch, DynActRow, SkCode,
    HY4_E,
};
use ti_format::Hy4Config;
use ti_hy4::attn::rope64_interleaved;
use ti_hy4::dfly2::{
    dfly_tensor_candidates, resolve_dfly_tensor, DraftMode, DFLY_BMAX, DFLY_KMAX, DFLY_MASK_ID,
    DFLY_TARGET_KV_LAYERS,
};
use ti_hy4::gpu_runtime::{
    audit_ptx, load_or_compile_ptx, Hy4PhaseTelemetry, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    PCIE_ROOFLINE_BPS,
};
use ti_hy4::mhc::{add_rms_post, hc_pre_mix_norm};
use ti_hy4::moe_layer::route_topk;
use ti_hy4::npy::{argmax_f32, compare_f32, parse_npy_f32};
use ti_hy4::profile::{
    load_expert_profile, rank_experts_by_profile, save_expert_profile, HY4_MOE_LAYERS,
};
use ti_hy4::vcache::{
    align4k, AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd, VcacheSlotState,
    VCACHE_ADMIT_MIN_HITS, VPROM_MAX_PER_LAYER,
};
use ti_hy4::RowPool;

use crate::diff_cpu::independent_dot_sk_f64;
use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempDirGuard,
    TempFileGuard, ZipfSampler, ENV_MUTEX,
};

const SUITE: &str = "diff_hy4";

fn make_hy4_cfg(hidden: usize) -> Hy4Config {
    Hy4Config {
        n_layers: 2,
        hidden,
        hc_mult: 4,
        vocab: 64,
        rms_eps: 1e-5,
        hc_eps: 1e-6,
        hc_mag: 2.0,
        q_lora: 1024,
        kv_lora: 512,
        qk_nope: 192,
        qk_rope: 64,
        qk_head: 256,
        v_head: 256,
        window: 512,
        kpool: 4,
        index_topk: 2048,
        n_idx_head: 16,
        idx_dim: 128,
        swiglu_limit: 10.0,
        routed_scale: 3.998,
        n_experts: 512,
        top_k: 16,
        heads_sparse: 32,
        heads_swa: 64,
        theta_sparse: 1e7,
        theta_swa: 1e4,
        is_swa: vec![false, true],
        bos: 1,
        eos: 2,
    }
}

fn run_mhc_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_mhc_pre_and_post_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0001);
    let hid = [32usize, 64, 96, 128][rng.next_usize(4)];
    let cfg = make_hy4_cfg(hid);
    let k = 4 * hid;
    let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(1.5)).collect();
    let fn_w: Vec<f32> = (0..8 * k).map(|_| rng.signed_f32(0.15)).collect();
    let scale = [0.5 + rng.next_f32() * 1.5, 0.5 + rng.next_f32() * 1.5];
    let mut base = [0.0f32; 8];
    for v in &mut base {
        *v = rng.signed_f32(0.5);
    }
    let nw: Vec<f32> = (0..hid).map(|_| 0.5 + rng.next_f32() * 1.5).collect();

    let mut cur = vec![0.0f32; hid];
    let mut post = vec![0.0f32; 4];
    hc_pre_mix_norm(
        &x,
        &fn_w,
        &scale,
        &base,
        Some(&nw),
        8,
        1,
        &cfg,
        &mut cur,
        Some(&mut post),
    );

    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0 / (ss / (k as f64) + cfg.rms_eps as f64).sqrt();
    let mut pre = [0.0f64; 4];
    let mut post_ref = [0.0f64; 4];
    for h in 0..4 {
        let dot1: f64 = (0..k).map(|i| (x[i] as f64) * (fn_w[h * k + i] as f64)).sum();
        pre[h] = 1.0 / (1.0 + (-(dot1 * inv * scale[0] as f64 + base[h] as f64)).exp())
            + cfg.hc_eps as f64;
        let dot2: f64 = (0..k)
            .map(|i| (x[i] as f64) * (fn_w[(4 + h) * k + i] as f64))
            .sum();
        post_ref[h] = (cfg.hc_mag as f64)
            / (1.0 + (-(dot2 * inv * scale[1] as f64 + base[4 + h] as f64)).exp())
            + cfg.hc_eps as f64;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            h as u64,
            "mHC post gate vs f64 oracle",
            post[h] as f64,
            post_ref[h],
            1e-5,
            1e-5,
        )?;
    }
    let mut c_ref = vec![0.0f64; hid];
    let mut css = 0.0f64;
    for d in 0..hid {
        let c: f64 = (0..4).map(|h| pre[h] * (x[h * hid + d] as f64)).sum();
        c_ref[d] = c;
        css += c * c;
    }
    let cinv = 1.0 / (css / (hid as f64) + cfg.rms_eps as f64).sqrt();
    for d in 0..hid {
        let exp_v = c_ref[d] * cinv * (nw[d] as f64);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            d as u64,
            "mHC pre-mix RMSNorm vs f64 oracle",
            cur[d] as f64,
            exp_v,
            1e-4,
            1e-5,
        )?;
    }

    let mut x2 = x.clone();
    let a: Vec<f32> = (0..hid).map(|_| rng.signed_f32(1.2)).collect();
    let b: Vec<f32> = (0..hid).map(|_| rng.signed_f32(1.2)).collect();
    add_rms_post(&a, Some(&b), &nw, &mut x2, &post, 1, hid, 4, cfg.rms_eps);
    let ab: Vec<f64> = a.iter().zip(&b).map(|(&u, &v)| u as f64 + v as f64).collect();
    let ab_inv = 1.0 / (ab.iter().map(|v| v * v).sum::<f64>() / (hid as f64) + cfg.rms_eps as f64).sqrt();
    for h in 0..4 {
        for d in 0..hid {
            let exp_x = x[h * hid + d] as f64 + ab[d] * ab_inv * (nw[d] as f64) * post_ref[h];
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (h * hid + d) as u64,
                "mHC add_rms_post vs f64 oracle",
                x2[h * hid + d] as f64,
                exp_x,
                1e-4,
                1e-5,
            )?;
        }
    }
    Ok(6)
}

fn run_router_and_rope_and_fp16_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_router_rope_fp16_vs_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0002);

    let mut tie_logits = vec![-5.0f32; 512];
    let zero_bias = vec![0.0f32; 512];
    for e in 0..20 {
        tie_logits[e] = 0.0;
    }
    let (tie_idx, tie_w) = route_topk(&tie_logits, &zero_bias, 1, 512, 16, 3.998);
    let tie_wsum: f64 = tie_w.iter().map(|&v| v as f64).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        tie_idx == (0..16).collect::<Vec<i32>>(),
        "router top-k breaks ties by ascending expert id",
        || format!("tie_idx={tie_idx:?}"),
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        1,
        "router top-k weights sum to routed_scale",
        tie_wsum,
        3.998,
        1e-5,
        1e-5,
    )?;

    let rand_logits: Vec<f32> = (0..128).map(|_| rng.signed_f32(4.0)).collect();
    let rand_bias: Vec<f32> = (0..128).map(|_| rng.signed_f32(0.5)).collect();
    let rscale = 1.0 + rng.next_f32() * 4.0;
    let (r_idx, r_w) = route_topk(&rand_logits, &rand_bias, 1, 128, 8, rscale);
    let mut scored: Vec<(usize, f64, f64)> = (0..128)
        .map(|e| {
            let sig = 1.0 / (1.0 + (-(rand_logits[e] as f64)).exp());
            (e, sig + rand_bias[e] as f64, sig)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(8);
    let sum_sig: f64 = scored.iter().map(|t| t.2).sum::<f64>().max(1e-20);
    for k in 0..8 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            r_idx[k] == scored[k].0 as i32,
            "randomized router top-k index matches f64 oracle",
            || format!("k={k} got={} exp={}", r_idx[k], scored[k].0),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "randomized router top-k weight matches f64 oracle",
            r_w[k] as f64,
            scored[k].2 / sum_sig * (rscale as f64),
            1e-5,
            1e-5,
        )?;
    }

    let mut v: Vec<f32> = (0..64).map(|_| rng.signed_f32(2.0)).collect();
    let orig = v.clone();
    let norm_before: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let pos = rng.range_usize(0, 4096);
    let theta = if rng.chance(1, 2) { 1e4f64 } else { 1e7f64 };
    rope64_interleaved(&mut v, pos, theta);
    let norm_after: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "rope64 preserves L2 norm",
        norm_after,
        norm_before,
        1e-4,
        1e-5,
    )?;
    for p in 0..32 {
        let freq = 1.0 / theta.powf((2 * p) as f64 / 64.0);
        let ang = (pos as f64) * freq;
        let x0 = orig[2 * p] as f64;
        let x1 = orig[2 * p + 1] as f64;
        let exp0 = x0 * ang.cos() - x1 * ang.sin();
        let exp1 = x0 * ang.sin() + x1 * ang.cos();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            5,
            "rope64 even lane vs f64 oracle",
            v[2 * p] as f64,
            exp0,
            1e-4,
            1e-5,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            5,
            "rope64 odd lane vs f64 oracle",
            v[2 * p + 1] as f64,
            exp1,
            1e-4,
            1e-5,
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        fp32_to_fp16_bits(0.0) == 0x0000
            && fp32_to_fp16_bits(-0.0) == 0x8000
            && fp32_to_fp16_bits(1.0) == 0x3C00
            && fp32_to_fp16_bits(-1.5) == 0xBE00
            && fp32_to_fp16_bits(65504.0) == 0x7BFF
            && fp32_to_fp16_bits(100000.0) == 0x7C00
            && round_f16(0.125) == 0.125
            && (round_f16(1.2345) - 1.234375).abs() < 1e-6
            && fp32_to_fp16_bits(2.0f32.powi(-25)) == 0x0000
            && (round_f16(1e-5) - 1e-5).abs() < 6e-8
            && (round_f16(-3e-5) + 3e-5).abs() < 6e-8
            && round_f16(1e-5) < 6.11e-5
            && round_f16(1e-5) > 0.0
            && fp32_to_fp16_bits(2.0f32.powi(-24)) == 0x0001
            && fp32_to_fp16_bits(-2.0f32.powi(-24)) == 0x8001,
        "IEEE-754 binary16 roundtrip edge cases and subnormals",
        || "fp16 edge case failed".to_string(),
    )?;

    for step in 0..32u64 {
        let exp_p = rng.range_i32(-20, 14);
        let sign = if rng.chance(1, 2) { -1.0f32 } else { 1.0f32 };
        let val = sign * (1.0 + rng.next_f32()) * 2.0f32.powi(exp_p);
        let r1 = round_f16(val);
        let r2 = round_f16(r1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            7 + step,
            r1.to_bits() == r2.to_bits() && (r1 - val).abs() <= val.abs() * 1e-3 + 2.0f32.powi(-24),
            "round_f16 idempotence and relative precision bound",
            || format!("val={val} r1={r1} r2={r2}"),
        )?;
    }

    Ok(40)
}

fn run_dyn_act_and_row_pool_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_dyn_act_sk_and_row_pool_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4740_0003);
    let pool = RowPool::new(2);
    let mut checks = 0u64;

    for &k in &[512usize, 1024usize, 3072usize] {
        for &code in &[SkCode::S4K, SkCode::S6K, SkCode::S8K] {
            let n_sb = k / 256;
            let rbytes = n_sb * code.superblock_bytes();
            let nrows = 12usize;
            let mut w = vec![0u8; nrows * rbytes];
            for r in 0..nrows {
                for s in 0..n_sb {
                    let blk = &mut w[r * rbytes + s * code.superblock_bytes()
                        ..r * rbytes + (s + 1) * code.superblock_bytes()];
                    blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                    blk[2..6].copy_from_slice(&[200, 215, 230, 245]);
                    for b in &mut blk[6..] {
                        *b = rng.next_u8();
                    }
                }
            }
            let t = 2usize;
            let x: Vec<f32> = (0..t * k).map(|_| rng.signed_f32(1.4)).collect();
            let mut xs = Vec::with_capacity(t);
            for ti in 0..t {
                let mut d = DynActRow::new(k);
                quantize_dyn_act_row(&x[ti * k..(ti + 1) * k], true, &mut d);
                xs.push(d);
            }

            let chunks: Mutex<Vec<(usize, usize, Vec<f32>)>> = Mutex::new(Vec::new());
            pool.par_rows(nrows, |r0, r1| {
                let nr = r1 - r0;
                let w_sl = &w[r0 * rbytes..r1 * rbytes];
                let mut local_out = vec![0.0f32; t * nr];
                rows_gemm_dyn_dispatch(code, n_sb, w_sl, nr, nr, &xs, &mut local_out, true, 2);
                if let Ok(mut guard) = chunks.lock() {
                    guard.push((r0, r1, local_out));
                }
            });

            let mut out = vec![0.0f32; t * nrows];
            let mut covered = vec![false; nrows];
            let gathered = chunks.into_inner().unwrap_or_default();
            for (r0, r1, local) in gathered {
                let nr = r1 - r0;
                for r in r0..r1 {
                    covered[r] = true;
                }
                for ti in 0..t {
                    for local_r in 0..nr {
                        out[ti * nrows + r0 + local_r] = local[ti * nr + local_r];
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                k as u64,
                covered.iter().all(|&c| c),
                "RowPool::par_rows partitions all rows completely",
                || format!("k={k} {code:?} covered={covered:?}"),
            )?;

            for ti in 0..t {
                let mut diff_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for r in 0..nrows {
                    let ref_v = independent_dot_sk_f64(
                        &w[r * rbytes..(r + 1) * rbytes],
                        code,
                        &x[ti * k..(ti + 1) * k],
                    );
                    let d = (out[ti * nrows + r] as f64) - ref_v;
                    diff_sq += d * d;
                    ref_sq += ref_v * ref_v;
                }
                let rel_l2 = (diff_sq / (ref_sq + 1e-12)).sqrt();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (k + ti) as u64,
                    rel_l2 < 1e-4,
                    "DynActRow + RowPool matches independent f64 oracle within rel_l2 < 1e-4",
                    || format!("k={k} {code:?} ti={ti} rel_l2={rel_l2:.3e}"),
                )?;
                checks += 1;
            }
        }
    }

    Ok(checks)
}

fn run_dfly2_ptx_npy_profile_checks(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_dfly2_ptx_npy_profile";
    let mut rng = SimRng::new(seed ^ 0x4740_0004);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_TARGET_KV_LAYERS == [25, 29, 33, 37, 41]
            && DFLY_MASK_ID == 120009
            && DFLY_KMAX == 7
            && DFLY_BMAX == 8
            && DraftMode::parse("off").ok() == Some(DraftMode::Off)
            && DraftMode::parse("DFLY2").ok() == Some(DraftMode::Dfly2)
            && DraftMode::parse("invalid").is_err(),
        "DFly2 constants and DraftMode::parse",
        || "DFly2 constants/parse mismatch".to_string(),
    )?;

    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    for l in 0..5usize {
        map.insert(format!("model.dfly_layers.{l}.input_layernorm.weight"), 100 + l);
    }
    for l in 0..5usize {
        let cands = dfly_tensor_candidates(l, "input_layernorm.weight");
        let refs = [cands[0].as_str(), cands[1].as_str()];
        let resolved = resolve_dfly_tensor(&map, &refs).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, l as u64, "resolve_dfly_tensor", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            l as u64,
            resolved == 100 + l,
            "resolve_dfly_tensor resolves canonical layer name",
            || format!("l={l} got={resolved}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        resolve_dfly_tensor(&map, &["missing.a", "missing.b"]).is_err(),
        "resolve_dfly_tensor returns Err on missing tensor",
        || "missing tensor unexpectedly succeeded".to_string(),
    )?;
    checks += 7;

    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        audit_ptx("clean", b".version 7.0\n.target sm_75\nfma.rn.f32 %f0, %f1, %f2, %f3;\n").is_ok(),
        "ti-hy4 audit_ptx accepts clean sm_75 PTX",
        || "audit_ptx rejected clean PTX".to_string(),
    )?;
    for bad in ["m16n8k16", "cp.async", ".bf16"] {
        let src = format!(".version 7.5\n.target sm_80\n// {bad}\n");
        let err = audit_ptx("bad", src.as_bytes());
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            err.as_ref().err().map_or(false, |e| e.contains(bad)),
            "ti-hy4 audit_ptx rejects forbidden sm_80 opcodes",
            || format!("bad={bad} res={err:?}"),
        )?;
    }
    checks += 4;

    let rows = rng.range_usize(2, 5);
    let cols = rng.range_usize(2, 6);
    let n = rows * cols;
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}").into_bytes();
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(b' ');
    }
    dict.push(b'\n');
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    buf.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    buf.extend_from_slice(&dict);
    let vals: Vec<f32> = (0..n).map(|_| rng.signed_f32(50.0)).collect();
    let perturbed: Vec<f32> = vals.iter().map(|&v| v + rng.signed_f32(0.05)).collect();
    for &v in &vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let parsed = parse_npy_f32(&buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 8, "parse_npy_f32", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        parsed.shape == vec![rows, cols] && parsed.data == vals,
        "npy f32 roundtrip shape and payload exact",
        || format!("shape={:?}", parsed.shape),
    )?;
    let st_id = compare_f32(&parsed.data, &vals);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        st_id.max_abs == 0.0 && st_id.rel_l2 == 0.0 && (st_id.cosine - 1.0).abs() < 1e-12,
        "compare_f32 identity metrics exact",
        || format!("{st_id:?}"),
    )?;
    let st_p = compare_f32(&vals, &perturbed);
    let mut ref_max = 0.0f64;
    let mut ref_d2 = 0.0f64;
    let mut ref_a2 = 0.0f64;
    let mut ref_b2 = 0.0f64;
    let mut ref_dot = 0.0f64;
    for (&a, &b) in vals.iter().zip(&perturbed) {
        let da = (a as f64 - b as f64).abs();
        ref_max = ref_max.max(da);
        ref_d2 += da * da;
        ref_a2 += (a as f64) * (a as f64);
        ref_b2 += (b as f64) * (b as f64);
        ref_dot += (a as f64) * (b as f64);
    }
    let ref_rel_l2 = (ref_d2 / ref_b2.max(1e-30)).sqrt();
    let ref_cos = ref_dot / ((ref_a2 * ref_b2).sqrt().max(1e-30));
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 max_abs", st_p.max_abs, ref_max, 1e-6, 1e-6)?;
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 rel_l2", st_p.rel_l2, ref_rel_l2, 1e-6, 1e-6)?;
    check_close_f64(SUITE, scenario, seed, 10, "compare_f32 cosine", st_p.cosine, ref_cos, 1e-6, 1e-6)?;

    let mut exp_argmax = 0usize;
    let mut exp_max = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > exp_max {
            exp_max = v;
            exp_argmax = i;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        argmax_f32(&vals).0 == exp_argmax && parse_npy_f32(b"NOT_NPY").is_err(),
        "argmax_f32 exact and corrupt npy rejected",
        || format!("got={} exp={exp_argmax}", argmax_f32(&vals).0),
    )?;
    checks += 6;

    if run_io {
        let dir = TempDirGuard::new("hy4_ptx", seed).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 12, "create temp ptx dir", e)
        })?;
        let stem = "ti_sim_ptx_kernel";
        let ptx_path = dir.path().join(format!("{stem}.ptx"));
        {
            let _env_guard = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("TI_PTX_DIR");
            std::fs::write(&ptx_path, b".version 7.0\n.target sm_75\nret;\n").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 12, "write clean ptx", e.to_string())
            })?;
            std::env::set_var("TI_PTX_DIR", dir.path());
            let loaded = load_or_compile_ptx(stem);
            std::fs::write(&ptx_path, b".version 7.5\ncp.async.ca.shared.global [%r0], [%r1], 16;\n").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 12, "write bad ptx", e.to_string())
            })?;
            let bad_res = load_or_compile_ptx(stem);
            match prev {
                Some(v) => std::env::set_var("TI_PTX_DIR", v),
                None => std::env::remove_var("TI_PTX_DIR"),
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                12,
                loaded
                    .as_ref()
                    .map_or(false, |b| String::from_utf8_lossy(b).contains("sm_75"))
                    && bad_res
                        .as_ref()
                        .err()
                        .map_or(false, |e| e.contains("cp.async")),
                "load_or_compile_ptx honors TI_PTX_DIR and rejects forbidden opcodes",
                || format!("loaded_ok={} bad={bad_res:?}", loaded.is_ok()),
            )?;
        }

        let mut counts = vec![0u64; HY4_MOE_LAYERS * HY4_E];
        counts[3 * HY4_E + 7] = 500;
        counts[10 * HY4_E + 2] = 500;
        counts[0 * HY4_E + 1] = 1200;
        let prof_guard = TempFileGuard::new("hy4_exprof", seed, "bin");
        save_expert_profile(prof_guard.path(), &counts).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "save_expert_profile", e)
        })?;
        let loaded_prof = load_expert_profile(prof_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "load_expert_profile", e)
        })?;
        let mut bad_bytes = std::fs::read(prof_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "read exprof", e.to_string())
        })?;
        bad_bytes[0] = b'X';
        let bad_guard = TempFileGuard::new("hy4_exprof_bad", seed, "bin");
        std::fs::write(bad_guard.path(), &bad_bytes).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "write bad exprof", e.to_string())
        })?;
        let items = vec![
            (3, 7, 6_070_272),
            (10, 2, 4_005_888),
            (0, 1, 4_890_624),
            (5, 9, 3_121_152),
        ];
        let ranked = rank_experts_by_profile(&counts, &items);
        check_invariant(
            SUITE,
            scenario,
            seed,
            13,
            loaded_prof == counts
                && load_expert_profile(bad_guard.path()).is_err()
                && ranked == vec![(0, 1), (10, 2), (3, 7), (5, 9)],
            "Hy4 TIEXPROF save/load, corrupt magic rejection, and ranking tie-break",
            || format!("ranked={ranked:?}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn run_hy4_vcache_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_adaptive_vcache_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0005);

    let moe_layers = 4usize;
    let mut resident = vec![None; moe_layers * HY4_E];
    let mut vc = AdaptiveVcache::new(moe_layers, 2, 4096, 8192);
    vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    vc.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 2 };
    resident[1] = Some(GpuExpertEntry {
        dev_offset: 8192,
        dn_off: 2048,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 0,
    });
    resident[2] = Some(GpuExpertEntry {
        dev_offset: 8192 + 4096,
        dn_off: 2048,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 1,
    });
    vc.record_access(0, 1, 0.1);
    vc.record_access(0, 2, 0.2);
    vc.advance_step();
    for _ in 0..5 {
        vc.record_access(1, 42, 0.8);
        vc.advance_step();
    }
    let cmds = vc.plan_layer_promotions(
        1,
        &[(42, 0.8)],
        &mut resident,
        |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
        VPROM_MAX_PER_LAYER,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cmds.len() == 1
            && cmds[0].evicted == Some((0, 1))
            && resident[1].is_none()
            && resident[HY4_E + 42].is_none(),
        "AdaptiveVcache evicts coldest victim and hides promoted expert until complete_promotion",
        || format!("cmds={cmds:?}"),
    )?;
    vc.complete_promotion(&cmds[0], &mut resident);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        resident[HY4_E + 42].is_some() && vc.promotes_total == 1,
        "complete_promotion makes slot visible and increments promotes_total",
        || format!("promotes={}", vc.promotes_total),
    )?;

    vc.set_deterministic(true);
    for _ in 0..10 {
        vc.record_access(2, 99, 1.0);
        vc.advance_step();
    }
    let frozen_cmds = vc.plan_layer_promotions(
        2,
        &[(99, 1.0)],
        &mut resident,
        |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
        VPROM_MAX_PER_LAYER,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        frozen_cmds.is_empty(),
        "set_deterministic(true) freezes AdaptiveVcache swaps",
        || format!("frozen_cmds={frozen_cmds:?}"),
    )?;

    let n_slots = 8usize;
    let mut sim_res = vec![None; moe_layers * HY4_E];
    let mut sim_vc = AdaptiveVcache::new(moe_layers, n_slots, 4096, 8192);
    let zipf = ZipfSampler::new(64, 1.2);
    let mut trace_hash = seed;
    let mut checks = 3u64;

    for step in 0..80u64 {
        let phase = ((step / 20) as usize) * 16;
        for ml in 0..moe_layers {
            let mut misses = Vec::new();
            for _ in 0..4 {
                let eid = (zipf.sample(&mut rng) + phase) % 128;
                let rw = 0.1 + rng.next_f32() * 0.9;
                sim_vc.record_access(ml, eid, rw);
                if sim_res[ml * HY4_E + eid].is_none() {
                    misses.push((eid, rw));
                }
            }
            let pcmds = sim_vc.plan_layer_promotions(
                ml,
                &misses,
                &mut sim_res,
                |_, _| Some((4096, 2048, SkCode::S4K, SkCode::S5K)),
                2,
            );
            for c in &pcmds {
                trace_hash = trace_hash
                    .wrapping_mul(31)
                    .wrapping_add(((c.vslot << 12) ^ (c.ml << 8) ^ c.eid) as u64);
                sim_vc.complete_promotion(c, &mut sim_res);
            }
        }
        sim_vc.advance_step();

        let mut seen = BTreeSet::new();
        let mut ready_count = 0usize;
        for (s, st) in sim_vc.slots.iter().enumerate() {
            if let VcacheSlotState::Ready { ml, eid } = *st {
                ready_count += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step + 3,
                    seen.insert((ml, eid))
                        && sim_res[ml * HY4_E + eid]
                            .map_or(false, |e| e.vcache_slot as usize == s),
                    "AdaptiveVcache ready slot bijection and zero duplicates",
                    || format!("slot={s} ml={ml} eid={eid}"),
                )?;
            }
        }
        let res_count = sim_res.iter().filter(|e| e.is_some()).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 3,
            ready_count == res_count && ready_count <= n_slots,
            "AdaptiveVcache exact resident slot conservation",
            || format!("ready={ready_count} res={res_count} max={n_slots}"),
        )?;
        checks += 1;
    }

    Ok((checks, trace_hash))
}

fn run_hy4_phase_telemetry_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_phase_telemetry_property_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0006);

    let zero = Hy4PhaseTelemetry::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero.total_us() == 0
            && zero.vcache_hit_ratio() == 0.0
            && zero.gddr6_roofline_util() == 0.0
            && zero.ddr4_roofline_util() == 0.0
            && zero.pcie_roofline_util() == 0.0,
        "zero Hy4PhaseTelemetry produces exact 0.0 ratios without NaN/div-by-zero",
        || format!("{zero:?}"),
    )?;

    let bytes_only = Hy4PhaseTelemetry {
        vram_bytes_moved: u64::MAX,
        ddr4_bytes_moved: u64::MAX,
        pcie_bytes_moved: u64::MAX,
        vcache_hits: 1,
        vcache_misses: 0,
        ..Hy4PhaseTelemetry::default()
    };
    let time_only = Hy4PhaseTelemetry {
        gpu_trunk_us: 1,
        cpu_moe_us: 1,
        pcie_dma_us: 1,
        kv_attn_us: 1,
        dfly2_us: 1,
        vcache_hits: 0,
        vcache_misses: 1,
        ..Hy4PhaseTelemetry::default()
    };
    let dfly_only = Hy4PhaseTelemetry {
        dfly2_us: 1_000_000,
        vram_bytes_moved: GDDR6_ROOFLINE_BPS as u64,
        ..Hy4PhaseTelemetry::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        bytes_only.gddr6_roofline_util() == 0.0
            && bytes_only.ddr4_roofline_util() == 0.0
            && bytes_only.pcie_roofline_util() == 0.0
            && (bytes_only.vcache_hit_ratio() - 1.0).abs() < 1e-12
            && time_only.gddr6_roofline_util() == 0.0
            && time_only.ddr4_roofline_util() == 0.0
            && time_only.pcie_roofline_util() == 0.0
            && time_only.vcache_hit_ratio() == 0.0
            && (dfly_only.gddr6_roofline_util() - 1.0).abs() < 1e-6,
        "Hy4PhaseTelemetry zero-bytes/zero-time/dfly2 boundary ratios exact",
        || format!("dfly_util={}", dfly_only.gddr6_roofline_util()),
    )?;

    let mut checks = 2u64;
    let boundary_vals = [
        0u64,
        1,
        2,
        1_000,
        u64::MAX / 4,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let pick_extreme = |r: &mut SimRng| -> Hy4PhaseTelemetry {
        let mut p = || boundary_vals[r.next_usize(boundary_vals.len())];
        Hy4PhaseTelemetry {
            prefill_tokens: p(),
            decode_tokens: p(),
            steps: p(),
            gpu_trunk_us: p(),
            cpu_moe_us: p(),
            pcie_dma_us: p(),
            kv_attn_us: p(),
            engram_us: p(),
            dfly2_us: p(),
            other_us: p(),
            vcache_hits: p(),
            vcache_misses: p(),
            vram_bytes_moved: p(),
            ddr4_bytes_moved: p(),
            pcie_bytes_moved: p(),
        }
    };

    for step in 0..32u64 {
        let a = pick_extreme(&mut rng);
        let b = pick_extreme(&mut rng);
        let mut ab = a;
        ab.add_assign(&b);
        let mut ba = b;
        ba.add_assign(&a);

        let exp_tot_a = a
            .gpu_trunk_us
            .saturating_add(a.cpu_moe_us)
            .saturating_add(a.pcie_dma_us)
            .saturating_add(a.kv_attn_us)
            .saturating_add(a.engram_us)
            .saturating_add(a.dfly2_us)
            .saturating_add(a.other_us);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            a.total_us() == exp_tot_a
                && ab == ba
                && ab.gpu_trunk_us == a.gpu_trunk_us.saturating_add(b.gpu_trunk_us)
                && ab.cpu_moe_us == a.cpu_moe_us.saturating_add(b.cpu_moe_us)
                && ab.pcie_dma_us == a.pcie_dma_us.saturating_add(b.pcie_dma_us)
                && ab.kv_attn_us == a.kv_attn_us.saturating_add(b.kv_attn_us)
                && ab.engram_us == a.engram_us.saturating_add(b.engram_us)
                && ab.dfly2_us == a.dfly2_us.saturating_add(b.dfly2_us)
                && ab.other_us == a.other_us.saturating_add(b.other_us)
                && ab.vcache_hits == a.vcache_hits.saturating_add(b.vcache_hits)
                && ab.vcache_misses == a.vcache_misses.saturating_add(b.vcache_misses)
                && ab.vram_bytes_moved == a.vram_bytes_moved.saturating_add(b.vram_bytes_moved)
                && ab.ddr4_bytes_moved == a.ddr4_bytes_moved.saturating_add(b.ddr4_bytes_moved)
                && ab.pcie_bytes_moved == a.pcie_bytes_moved.saturating_add(b.pcie_bytes_moved),
            "Hy4PhaseTelemetry extreme saturation add_assign and total_us never wrap",
            || format!("a={a:?} b={b:?} ab={ab:?}"),
        )?;

        for t in [a, b, ab] {
            let hr = t.vcache_hit_ratio();
            let g = t.gddr6_roofline_util();
            let d = t.ddr4_roofline_util();
            let p = t.pcie_roofline_util();
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 2,
                hr.is_finite()
                    && (0.0..=1.0).contains(&hr)
                    && g.is_finite()
                    && g >= 0.0
                    && d.is_finite()
                    && d >= 0.0
                    && p.is_finite()
                    && p >= 0.0,
                "Hy4PhaseTelemetry ratios always finite and non-negative under extreme bounds",
                || format!("hr={hr} g={g} d={d} p={p} t={t:?}"),
            )?;
        }
        checks += 1;
    }

    for step in 0..32u64 {
        let mask = (1u64 << 44) - 1;
        let a = Hy4PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            dfly2_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
        };
        let b = Hy4PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            dfly2_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
        };
        let mut c = a;
        c.add_assign(&b);
        let mut id_check = a;
        id_check.add_assign(&zero);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 40,
            id_check == a && c.total_us() == a.total_us() + b.total_us(),
            "Hy4PhaseTelemetry exact non-overflowing additivity and zero identity",
            || format!("c_tot={} a+b={}", c.total_us(), a.total_us() + b.total_us()),
        )?;

        let exp_hr = if c.vcache_hits + c.vcache_misses == 0 {
            0.0
        } else {
            c.vcache_hits as f64 / (c.vcache_hits + c.vcache_misses) as f64
        };
        let gpu_us = c.gpu_trunk_us + c.kv_attn_us + c.dfly2_us;
        let exp_g = if gpu_us == 0 || c.vram_bytes_moved == 0 {
            0.0
        } else {
            (c.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS
        };
        let exp_d = if c.cpu_moe_us == 0 || c.ddr4_bytes_moved == 0 {
            0.0
        } else {
            (c.ddr4_bytes_moved as f64) / ((c.cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS
        };
        let exp_p = if c.pcie_dma_us == 0 || c.pcie_bytes_moved == 0 {
            0.0
        } else {
            (c.pcie_bytes_moved as f64) / ((c.pcie_dma_us as f64) * 1e-6) / PCIE_ROOFLINE_BPS
        };
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 vcache_hit_ratio", c.vcache_hit_ratio(), exp_hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 gddr6_roofline_util", c.gddr6_roofline_util(), exp_g, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 ddr4_roofline_util", c.ddr4_roofline_util(), exp_d, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "hy4 pcie_roofline_util", c.pcie_roofline_util(), exp_p, 1e-12, 1e-12)?;
        checks += 1;
    }

    Ok(checks)
}

fn hy4_active_mask_has(mask: &[u64; 8], eid: usize) -> bool {
    eid < HY4_E && ((mask[eid >> 6] >> (eid & 63)) & 1) != 0
}

fn hy4_active_mask_set(mask: &mut [u64; 8], eid: usize) {
    if eid < HY4_E {
        mask[eid >> 6] |= 1u64 << (eid & 63);
    }
}

fn run_hy4_size_class_vcache_chaos_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_size_class_vcache_wtinylfu_active_mask_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0007);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x51C1_A551;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    const SQ128_CLASSES: [usize; 3] = [4_005_888, 4_890_624, 6_070_272];

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        VCACHE_ADMIT_MIN_HITS == 2
            && align4k(3_121_152) == 3_121_152
            && align4k(4_005_888) == 4_005_888
            && align4k(4_890_624) == 4_890_624
            && align4k(6_070_272) == 6_070_272
            && align4k(3_120_000) == 3_121_152,
        "Hy4 size-class constants and 4 KiB alignment exact",
        || "size-class alignment mismatch".to_string(),
    )?;
    checks += 1;

    {
        let mut cursor = 8192usize;
        let mut offs = Vec::new();
        let mut caps = Vec::new();
        for &sz in &SQ96_CLASSES {
            offs.push(cursor);
            caps.push(sz);
            cursor += sz;
        }
        let mut vc = AdaptiveVcache::new_with_slots(3, offs.clone(), caps.clone(), 8192);
        let mut res = vec![None; 3 * HY4_E];
        for s in 0..3usize {
            let eid = 10 + s;
            vc.slots[s] = VcacheSlotState::Ready { ml: 0, eid };
            res[eid] = Some(GpuExpertEntry {
                dev_offset: offs[s],
                dn_off: 1024,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S5K,
                vcache_slot: s as i32,
            });
            vc.seed_expert(0, eid, 0.1, 2);
        }

        vc.record_access(1, 50, 1.0);
        let one_hit_layer = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let one_hit_try = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        let one_hit_rebal = vc.plan_global_rebalance(
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            one_hit_layer.is_empty() && one_hit_try.is_none() && one_hit_rebal.is_empty(),
            "2-hit admission filter blocks 1-hit wonder across layer/try/global promotion",
            || format!("layer={one_hit_layer:?} try={one_hit_try:?} rebal={one_hit_rebal:?}"),
        )?;

        let over_cap = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            6_070_272,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        vc.record_access(1, 50, 1.0);
        let over_cap_after_2hits = vc.try_promote_eid_with_active(
            1,
            50,
            &mut res,
            6_070_272,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            over_cap.is_none() && over_cap_after_2hits.is_none(),
            "oversized expert > max slot capacity is always rejected",
            || format!("over={over_cap_after_2hits:?}"),
        )?;

        let two_hit_cmds = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0), (50, 1.0), (50, 0.9)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            two_hit_cmds.len() == 1
                && two_hit_cmds[0].vslot == 1
                && two_hit_cmds[0].dev_offset == offs[1]
                && two_hit_cmds[0].evicted == Some((0, 11)),
            "2nd hit admits exact size-class slot and deduplicates duplicate-eid misses",
            || format!("cmds={two_hit_cmds:?}"),
        )?;
        vc.complete_promotion(&two_hit_cmds[0], &mut res);

        vc.record_access(2, 77, 1.0);
        for _ in 0..128 {
            vc.advance_step();
        }
        vc.record_access(2, 77, 1.0);
        let post_decay_one_hit = vc.try_promote_eid_with_active(
            2,
            77,
            &mut res,
            3_121_152,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        vc.record_access(2, 77, 1.0);
        let post_decay_two_hits = vc.try_promote_eid_with_active(
            2,
            77,
            &mut res,
            3_121_152,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            post_decay_one_hit.is_none()
                && post_decay_two_hits
                    .map_or(false, |c| c.vslot == 0 && c.evicted == Some((0, 10))),
            "periodic access_hits halving decays 1-hit expert to 0 requiring 2 fresh hits",
            || format!("one={post_decay_one_hit:?} two={post_decay_two_hits:?}"),
        )?;
        if let Some(cmd) = post_decay_two_hits {
            vc.complete_promotion(&cmd, &mut res);
        }

        let mut same_vc = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut same_res = vec![None; 2 * HY4_E];
        same_vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 10 };
        same_vc.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 20 };
        same_res[10] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 0,
        });
        same_res[20] = Some(GpuExpertEntry {
            dev_offset: 8192 + 4_005_888,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        same_vc.seed_expert(0, 10, 0.05, 2);
        same_vc.seed_expert(0, 20, 0.20, 2);
        for _ in 0..4 {
            same_vc.record_access(0, 30, 1.0);
        }
        let guard_none = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        let mut mask_both = [0u64; 8];
        hy4_active_mask_set(&mut mask_both, 10);
        hy4_active_mask_set(&mut mask_both, 20);
        let guard_both = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            Some(&mask_both),
        );
        let mut mask_only_10 = [0u64; 8];
        hy4_active_mask_set(&mut mask_only_10, 10);
        let guard_skip_10 = same_vc.try_promote_eid_with_active(
            0,
            30,
            &mut same_res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            Some(&mask_only_10),
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            guard_none.is_none()
                && guard_both.is_none()
                && guard_skip_10
                    .map_or(false, |c| c.vslot == 1 && c.evicted == Some((0, 20)))
                && same_res[10].is_some(),
            "same-layer active_mask blocks evicting colder active eid=10 and evicts inactive eid=20",
            || format!("none={guard_none:?} both={guard_both:?} skip10={guard_skip_10:?}"),
        )?;

        let mut fb_vc = AdaptiveVcache::new_with_slots(
            1,
            vec![8192, 8192 + 4_890_624],
            vec![4_890_624, 3_121_152],
            8192,
        );
        let mut fb_res = vec![None; HY4_E];
        fb_vc.record_access(0, 5, 1.0);
        let fb_cmd = fb_vc.try_promote_eid_with_active(
            0,
            5,
            &mut fb_res,
            2_000_000,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            fb_cmd.map_or(false, |c| c.vslot == 1 && c.dev_offset == 8192 + 4_890_624),
            "fallback placement chooses smallest fitting free slot when no exact class exists",
            || format!("fb_cmd={fb_cmd:?}"),
        )?;
        checks += 6;
    }

    let sim_ticks = ticks.min(96);
    for (prof_idx, classes) in [SQ96_CLASSES, SQ128_CLASSES].iter().enumerate() {
        let moe_layers = 4usize;
        let slots_per_class = 6usize;
        let n_slots = classes.len() * slots_per_class;
        let mut slot_offsets = Vec::with_capacity(n_slots);
        let mut slot_caps = Vec::with_capacity(n_slots);
        let mut cursor = 16_384usize;
        for &cap in classes {
            for _ in 0..slots_per_class {
                slot_offsets.push(cursor);
                slot_caps.push(cap);
                cursor += cap;
            }
        }
        let max_cap = *classes.iter().max().unwrap_or(&0);

        let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
        let mut exp_codes = vec![(SkCode::S4K, SkCode::S5K); moe_layers * HY4_E];
        for ml in 0..moe_layers {
            for eid in 0..HY4_E {
                let idx = ml * HY4_E + eid;
                let roll = rng.next_usize(100);
                let (sz, gc, dc) = if roll < 5 {
                    (max_cap + 4096, SkCode::S8K, SkCode::S8K)
                } else if roll < 15 {
                    (2_500_000, SkCode::S4K, SkCode::S4K)
                } else {
                    let cls = classes[rng.next_usize(classes.len())];
                    let jitter = if rng.chance(1, 3) {
                        rng.range_usize(1, 2048)
                    } else {
                        0
                    };
                    let code = match cls {
                        3_121_152 => SkCode::S4K,
                        4_005_888 => SkCode::S5K,
                        4_890_624 => SkCode::S6K,
                        _ => SkCode::S8K,
                    };
                    (cls - jitter, code, code)
                };
                exp_bytes[idx] = sz;
                exp_codes[idx] = (gc, dc);
            }
        }

        let mut vc =
            AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
        let mut resident: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
        let mut shadow_hits = vec![0u16; moe_layers * HY4_E];

        let mut next_seed_eid = [0usize; 4];
        for s in 0..n_slots {
            if s % 2 == 1 {
                continue;
            }
            let cap = slot_caps[s];
            let ml = s % moe_layers;
            let mut found = None;
            while next_seed_eid[ml] < HY4_E {
                let eid = next_seed_eid[ml];
                next_seed_eid[ml] += 1;
                let idx = ml * HY4_E + eid;
                if resident[idx].is_none() && align4k(exp_bytes[idx]) == cap {
                    found = Some(eid);
                    break;
                }
            }
            if let Some(eid) = found {
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                vc.slots[s] = VcacheSlotState::Ready { ml, eid };
                resident[idx] = Some(GpuExpertEntry {
                    dev_offset: slot_offsets[s],
                    dn_off: 2048,
                    gu_code: gc,
                    dn_code: dc,
                    vcache_slot: s as i32,
                });
                let init_score = 0.25 + rng.next_f32() * 2.5;
                let init_hits = if rng.chance(1, 2) { 2u16 } else { 1u16 };
                vc.seed_expert(ml, eid, init_score, init_hits);
                shadow_hits[idx] = init_hits;
            }
        }

        let zipf = ZipfSampler::new(96, 1.15);
        let mut pending: Vec<(u64, VcachePromoteCmd)> = Vec::new();

        for tick in 0..sim_ticks {
            let mut still_pending = Vec::new();
            for (ready_tick, cmd) in pending.drain(..) {
                if ready_tick <= tick {
                    let prev_prom = vc.promotes_total;
                    vc.complete_promotion(&cmd, &mut resident);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        vc.promotes_total == prev_prom + 1,
                        "complete_promotion increments promotes_total by exact 1",
                        || format!("prev={prev_prom} cur={}", vc.promotes_total),
                    )?;
                } else {
                    still_pending.push((ready_tick, cmd));
                }
            }
            pending = still_pending;

            let phase = ((tick / 24) as usize) * 24;
            for ml in 0..moe_layers {
                let n_routed = rng.range_usize(6, 12);
                let mut active_mask = [0u64; 8];
                let mut misses: Vec<(usize, f32)> = Vec::new();
                for _ in 0..n_routed {
                    let eid = (zipf.sample(&mut rng) + phase) % 192;
                    let rw = 0.1 + rng.next_f32() * 0.9;
                    hy4_active_mask_set(&mut active_mask, eid);
                    vc.record_access(ml, eid, rw);
                    let idx = ml * HY4_E + eid;
                    shadow_hits[idx] = shadow_hits[idx].saturating_add(1);
                    if resident[idx].is_none() {
                        misses.push((eid, rw));
                        if rng.chance(1, 3) {
                            misses.push((eid, rw * 0.8));
                        }
                    }
                }

                let use_active = rng.chance(4, 5);
                let active_arg = if use_active { Some(&active_mask) } else { None };
                let cmds = if rng.chance(3, 4) {
                    vc.plan_layer_promotions_with_active(
                        ml,
                        &misses,
                        &mut resident,
                        |l, e| {
                            let idx = l * HY4_E + e;
                            let (gc, dc) = exp_codes[idx];
                            Some((exp_bytes[idx], 2048, gc, dc))
                        },
                        VPROM_MAX_PER_LAYER,
                        active_arg,
                    )
                } else if let Some(&(eid, _)) = misses.first() {
                    let idx = ml * HY4_E + eid;
                    let (gc, dc) = exp_codes[idx];
                    vc.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut resident,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        active_arg,
                    )
                    .into_iter()
                    .collect()
                } else {
                    Vec::new()
                };

                let mut cmd_eids = BTreeSet::new();
                let mut cmd_slots = BTreeSet::new();
                for cmd in cmds {
                    let idx = cmd.ml * HY4_E + cmd.eid;
                    let bsz = exp_bytes[idx];
                    let cap = slot_caps[cmd.vslot];
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cmd_eids.insert((cmd.ml, cmd.eid))
                            && cmd_slots.insert(cmd.vslot)
                            && cmd.dev_offset == slot_offsets[cmd.vslot]
                            && bsz <= cap,
                        "promotion cmd enforces unique eid/slot, offset, and zero over-capacity placement",
                        || format!("prof={prof_idx} cmd={cmd:?} bsz={bsz} cap={cap}"),
                    )?;
                    if let Some((eml, eeid)) = cmd.evicted {
                        let active_violation = if use_active {
                            eml == ml && hy4_active_mask_has(&active_mask, eeid)
                        } else {
                            eml == ml
                        };
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            !active_violation
                                && resident[eml * HY4_E + eeid].is_none()
                                && shadow_hits[idx] >= VCACHE_ADMIT_MIN_HITS,
                            "eviction respects active_mask guard and 2-hit W-TinyLFU filter",
                            || {
                                format!(
                                    "prof={prof_idx} ml={ml} use_active={use_active} ev=({eml},{eeid}) hits={}",
                                    shadow_hits[idx]
                                )
                            },
                        )?;
                    }
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                        ((prof_idx as u64) << 24)
                            ^ ((cmd.vslot as u64) << 16)
                            ^ ((cmd.ml as u64) << 10)
                            ^ (cmd.eid as u64),
                    );
                    let delay = rng.range_usize(0, 2) as u64;
                    if delay == 0 {
                        vc.complete_promotion(&cmd, &mut resident);
                    } else {
                        pending.push((tick + delay, cmd));
                    }
                }
            }

            if tick > 0 && tick % 19 == 0 {
                let rcmds = vc.plan_global_rebalance(
                    &mut resident,
                    |l, e| {
                        let idx = l * HY4_E + e;
                        let (gc, dc) = exp_codes[idx];
                        Some((exp_bytes[idx], 2048, gc, dc))
                    },
                    3,
                );
                for cmd in rcmds {
                    let idx = cmd.ml * HY4_E + cmd.eid;
                    let bsz = exp_bytes[idx];
                    let cap = slot_caps[cmd.vslot];
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cmd.dev_offset == slot_offsets[cmd.vslot]
                            && bsz <= cap
                            && shadow_hits[idx] >= VCACHE_ADMIT_MIN_HITS,
                        "global rebalance enforces zero over-capacity placement and 2-hit filter",
                        || format!("prof={prof_idx} rcmd={cmd:?} bsz={bsz} cap={cap} hits={}", shadow_hits[idx]),
                    )?;
                    trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                        ((cmd.vslot as u64) << 12) ^ ((cmd.ml as u64) << 9) ^ (cmd.eid as u64),
                    );
                    pending.push((tick + 1, cmd));
                }
            }

            vc.advance_step();

            let mut seen_all = BTreeSet::new();
            let mut ready_cnt = 0usize;
            let mut prom_cnt = 0usize;
            let mut free_cnt = 0usize;
            for (s, &st) in vc.slots.iter().enumerate() {
                match st {
                    VcacheSlotState::Free => {
                        free_cnt += 1;
                    }
                    VcacheSlotState::Ready { ml, eid } => {
                        ready_cnt += 1;
                        let idx = ml * HY4_E + eid;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            seen_all.insert((ml, eid))
                                && exp_bytes[idx] <= slot_caps[s]
                                && !vc.promoting_mask[idx]
                                && resident[idx].map_or(false, |e| {
                                    e.vcache_slot as usize == s && e.dev_offset == slot_offsets[s]
                                }),
                            "every Ready slot has exact bijection, offset, non-promoting, and capacity fit",
                            || format!("prof={prof_idx} slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
                        )?;
                    }
                    VcacheSlotState::Promoting { ml, eid } => {
                        prom_cnt += 1;
                        let idx = ml * HY4_E + eid;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            seen_all.insert((ml, eid))
                                && exp_bytes[idx] <= slot_caps[s]
                                && vc.promoting_mask[idx]
                                && resident[idx].is_none(),
                            "every Promoting slot has exact promoting_mask, hidden resident, and capacity fit",
                            || format!("prof={prof_idx} slot={s} ml={ml} eid={eid}"),
                        )?;
                    }
                }
            }
            let res_cnt = resident.iter().filter(|e| e.is_some()).count();
            let mask_cnt = vc.promoting_mask.iter().filter(|&&m| m).count();
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                free_cnt + ready_cnt + prom_cnt == n_slots
                    && ready_cnt == res_cnt
                    && prom_cnt == mask_cnt,
                "exact slot conservation and resident/promoting_mask bijection every tick",
                || format!("free={free_cnt} ready={ready_cnt} res={res_cnt} prom={prom_cnt} mask={mask_cnt} n={n_slots}"),
            )?;
            checks += 1;
        }

        for (_, cmd) in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        let final_prom = vc.promoting_mask.iter().filter(|&&m| m).count();
        let final_res = resident.iter().filter(|e| e.is_some()).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            sim_ticks,
            final_prom == 0 && final_res <= n_slots,
            "all in-flight promotions drain cleanly at end of simulation",
            || format!("final_prom={final_prom} final_res={final_res}"),
        )?;
        checks += 1;
    }

    Ok((checks, trace_hash))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vc_hash: Option<(u64, u64)> = None;
    let mut first_sc_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_mhc_diff(seed)?;
        checks += run_router_and_rope_and_fp16_diff(seed)?;
        checks += run_dfly2_ptx_npy_profile_checks(seed, is_heavy)?;
        checks += run_hy4_phase_telemetry_dst(seed)?;
        let (vc_checks, vc_hash) = run_hy4_vcache_dst(seed)?;
        checks += vc_checks;
        if first_vc_hash.is_none() {
            first_vc_hash = Some((seed, vc_hash));
        }
        let (sc_checks, sc_hash) = run_hy4_size_class_vcache_chaos_dst(seed, cfg.ticks)?;
        checks += sc_checks;
        if first_sc_hash.is_none() {
            first_sc_hash = Some((seed, sc_hash));
        }
        if is_heavy {
            checks += run_dyn_act_and_row_pool_diff(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 80 + cfg.ticks.min(96) * 2;
        report.checks_passed += checks;
    }

    if let Some((seed, exp_hash)) = first_vc_hash {
        let (_, replay_hash) = run_hy4_vcache_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_vcache_deterministic_replay",
            seed,
            80,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_sc_hash {
        let (_, replay_hash) = run_hy4_size_class_vcache_chaos_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_size_class_vcache_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 size-class AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
