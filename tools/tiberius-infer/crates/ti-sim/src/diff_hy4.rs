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
use ti_hy4::gpu_runtime::{audit_ptx, load_or_compile_ptx};
use ti_hy4::mhc::{add_rms_post, hc_pre_mix_norm};
use ti_hy4::moe_layer::route_topk;
use ti_hy4::npy::{argmax_f32, compare_f32, parse_npy_f32};
use ti_hy4::profile::{
    load_expert_profile, rank_experts_by_profile, save_expert_profile, HY4_MOE_LAYERS,
};
use ti_hy4::vcache::{AdaptiveVcache, GpuExpertEntry, VcacheSlotState, VPROM_MAX_PER_LAYER};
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

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vc_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_mhc_diff(seed)?;
        checks += run_router_and_rope_and_fp16_diff(seed)?;
        checks += run_dfly2_ptx_npy_profile_checks(seed, is_heavy)?;
        let (vc_checks, vc_hash) = run_hy4_vcache_dst(seed)?;
        checks += vc_checks;
        if first_vc_hash.is_none() {
            first_vc_hash = Some((seed, vc_hash));
        }
        if is_heavy {
            checks += run_dyn_act_and_row_pool_diff(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 80;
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

    Ok(report)
}
