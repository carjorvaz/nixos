use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use ti_cpu::{
    dot_sk_q8_1_row_scalar, expert_forward_f64_oracle, fp32_to_fp16_bits, quantize_act_row,
    quantize_dyn_act_row, quantize_q8_1_g64, residual_blocks_q8_1, round_f16, rows_gemm_dispatch,
    rows_gemm_dyn_dispatch, ActRow, BlockQ8_1G64, DynActRow, Hy4ExpertArena, MoePool, SkCode,
    HY4_D, HY4_E, HY4_NB, HY4_TOPK,
};
use ti_format::Hy4Config;
use ti_hy4::attn::rope64_interleaved;
use ti_hy4::dfly2::{
    dfly_should_accept_conf, dfly_tensor_candidates, resolve_dfly_tensor, DraftMode, DFLY_BMAX,
    DFLY_KMAX, DFLY_MASK_ID, DFLY_NH, DFLY_TARGET_KV_LAYERS,
};
use ti_hy4::fast_moe::{
    decode_schedule_mode, has_fast_avx512, DecodeScheduleMode, FastMoePool,
};
use ti_hy4::gpu_runtime::{
    audit_ptx, choose_hy4_prefill_pcie_take, load_or_compile_ptx, use_4w_f32_gemv, use_4w_sk_gemv,
    GpuRuntimeOptions, Hy4PhaseTelemetry, ATTN_SUBCHUNK, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    HC_PRE_SPLITS, MAX_LOGIT_ROWS, MAX_PREFILL_CHUNK, PCIE_ROOFLINE_BPS,
    PREFILL_D2D_MAX_SWAPS_PER_LAYER,
};
use ti_hy4::mhc::{add_rms_post, hc_pre_mix_norm};
use ti_hy4::moe_layer::route_topk;
use ti_hy4::npy::{argmax_f32, compare_f32, parse_npy_f32};
use ti_hy4::profile::{
    load_expert_profile, rank_experts_by_profile, save_expert_profile, HY4_MOE_LAYERS,
};
use ti_hy4::vcache::{
    align4k, AdaptiveVcache, GpuExpertEntry, VcachePromoteCmd, VcacheSlotState,
    VCACHE_ADMIT_MIN_HITS, VCACHE_CROSS_CLASS_PENALTY, VCACHE_DECAY,
    VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT, VCACHE_HYST_STEADY, VCACHE_HYST_WARMUP,
    VCACHE_PREFILL_SCORE_CAP, VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT,
    VCACHE_STALE_PREFILL_VICTIM_DISCOUNT, VCACHE_WARMUP_STEPS, VPROM_MAX_PER_LAYER,
};
use ti_hy4::RowPool;

use crate::diff_cpu::{independent_dot_and_l1_sk_f64, independent_dot_sk_f64};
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

fn hy4_prefill_vcache_reps(cnt: u16) -> usize {
    if cnt == 0 {
        0
    } else if cnt >= 64 {
        4
    } else if cnt >= 16 {
        3
    } else if cnt >= 4 {
        2
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_hy4_vcache_state(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    vc: &AdaptiveVcache,
    resident: &[Option<GpuExpertEntry>],
    slot_offsets: &[usize],
    slot_caps: &[usize],
    exp_bytes: &[usize],
    score_ceiling: f32,
) -> Result<(), SimFailure> {
    let n_slots = vc.n_slots;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        vc.inv_scale.is_finite() && vc.inv_scale >= 1.0 && vc.inv_scale <= 1.0e12,
        "AdaptiveVcache inv_scale stays finite and normalized in [1, 1e12]",
        || format!("inv_scale={}", vc.inv_scale),
    )?;
    for ml in 0..vc.moe_layers {
        for eid in 0..HY4_E {
            let sc = vc.score(ml, eid);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                sc.is_finite() && sc >= 0.0 && sc <= score_ceiling,
                "AdaptiveVcache vscore stays finite, non-negative, and bounded",
                || format!("ml={ml} eid={eid} score={sc} ceiling={score_ceiling}"),
            )?;
        }
    }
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
                    "Ready slot maintains bijection, offset, non-promoting mask, and size-class fit",
                    || format!("slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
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
                    "Promoting slot maintains promoting_mask, hidden resident, and size-class fit",
                    || format!("slot={s} ml={ml} eid={eid} bsz={} cap={}", exp_bytes[idx], slot_caps[s]),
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
        free_cnt + ready_cnt + prom_cnt == n_slots && ready_cnt == res_cnt && prom_cnt == mask_cnt,
        "AdaptiveVcache exact slot conservation and resident/promoting_mask bijection",
        || format!("free={free_cnt} ready={ready_cnt} res={res_cnt} prom={prom_cnt} mask={mask_cnt} n={n_slots}"),
    )
}

fn run_hy4_prefill_wtinylfu_antilock_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_prefill_wtinylfu_antilock_32k_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_0008);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x32A0_10CC;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        hy4_prefill_vcache_reps(0) == 0
            && hy4_prefill_vcache_reps(1) == 1
            && hy4_prefill_vcache_reps(3) == 1
            && hy4_prefill_vcache_reps(4) == 2
            && hy4_prefill_vcache_reps(15) == 2
            && hy4_prefill_vcache_reps(16) == 3
            && hy4_prefill_vcache_reps(63) == 3
            && hy4_prefill_vcache_reps(64) == 4
            && hy4_prefill_vcache_reps(2048) == 4
            && hy4_prefill_vcache_reps(u16::MAX) == 4,
        "Hy4 prefill W-TinyLFU log-cap reps exact step boundaries (1..=4)",
        || "prefill log-cap step mismatch".to_string(),
    )?;
    checks += 1;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    let moe_layers = 4usize;
    let slots_per_class = 4usize;
    let n_slots = SQ96_CLASSES.len() * slots_per_class;
    let mut slot_offsets = Vec::with_capacity(n_slots);
    let mut slot_caps = Vec::with_capacity(n_slots);
    let mut cursor = 16_384usize;
    for &cap in &SQ96_CLASSES {
        for _ in 0..slots_per_class {
            slot_offsets.push(cursor);
            slot_caps.push(cap);
            cursor += cap;
        }
    }

    let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S4K, SkCode::S4K); moe_layers * HY4_E];
    for ml in 0..moe_layers {
        for eid in 0..HY4_E {
            let idx = ml * HY4_E + eid;
            let cls = if eid < 24 || (200..224).contains(&eid) {
                SQ96_CLASSES[eid % SQ96_CLASSES.len()]
            } else if rng.chance(1, 20) {
                SQ96_CLASSES[2] + 4096
            } else {
                SQ96_CLASSES[rng.next_usize(SQ96_CLASSES.len())]
            };
            let code = match cls {
                3_121_152 => SkCode::S4K,
                4_005_888 => SkCode::S5K,
                4_890_624 => SkCode::S6K,
                _ => SkCode::S8K,
            };
            exp_bytes[idx] = cls;
            exp_codes[idx] = (code, code);
        }
    }

    let mut vc_capped =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut res_capped: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pend_capped: Vec<VcachePromoteCmd> = Vec::new();

    let mut vc_uncapped =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut res_uncapped: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pend_uncapped: Vec<VcachePromoteCmd> = Vec::new();

    let prefill_chunks = 16usize;
    let prefill_score_cap = 4.125f32 / (1.0 - VCACHE_DECAY as f32) + 1.0;

    for chunk in 0..prefill_chunks {
        for cmd in pend_capped.drain(..) {
            vc_capped.complete_promotion(&cmd, &mut res_capped);
        }
        for cmd in pend_uncapped.drain(..) {
            vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
        }

        for ml in 0..moe_layers {
            let mut pf_cnt = [0u16; HY4_E];
            let mut active_mask = [0u64; 8];

            for eid in 0..12usize {
                let c = rng.range_usize(128, 400) as u16;
                pf_cnt[eid] = c;
                hy4_active_mask_set(&mut active_mask, eid);
            }
            for eid in 12..24usize {
                let c = rng.range_usize(4, 63) as u16;
                pf_cnt[eid] = c;
                hy4_active_mask_set(&mut active_mask, eid);
            }
            for _ in 0..4usize {
                let needle_eid = rng.range_usize(100, 119);
                let c = rng.range_usize(1, 3) as u16;
                pf_cnt[needle_eid] = pf_cnt[needle_eid].saturating_add(c);
                hy4_active_mask_set(&mut active_mask, needle_eid);
            }

            for (eid, &cnt) in pf_cnt.iter().enumerate() {
                if cnt > 0 {
                    let reps = hy4_prefill_vcache_reps(cnt);
                    for _ in 0..reps {
                        vc_capped.record_access(ml, eid, 0.0625);
                    }
                    for _ in 0..cnt {
                        vc_uncapped.record_access(ml, eid, 0.0625);
                    }
                }
            }

            let mut pcie_order: Vec<(usize, u16)> = (0..24usize).map(|e| (e, pf_cnt[e])).collect();
            pcie_order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut swaps_capped = 0usize;
            let mut swaps_uncapped = 0usize;
            for &(eid, _) in &pcie_order {
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                if swaps_capped < PREFILL_D2D_MAX_SWAPS_PER_LAYER {
                    if let Some(cmd) = vc_capped.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut res_capped,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        Some(&active_mask),
                    ) {
                        if let Some((eml, eeid)) = cmd.evicted {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                chunk as u64,
                                !(eml == ml && hy4_active_mask_has(&active_mask, eeid)),
                                "prefill D2D promotion respects active_mask guard",
                                || format!("ml={ml} ev=({eml},{eeid})"),
                            )?;
                        }
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                            ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                        );
                        pend_capped.push(cmd);
                        swaps_capped += 1;
                    }
                }
                if swaps_uncapped < PREFILL_D2D_MAX_SWAPS_PER_LAYER {
                    if let Some(cmd) = vc_uncapped.try_promote_eid_with_active(
                        ml,
                        eid,
                        &mut res_uncapped,
                        exp_bytes[idx],
                        2048,
                        gc,
                        dc,
                        Some(&active_mask),
                    ) {
                        pend_uncapped.push(cmd);
                        swaps_uncapped += 1;
                    }
                }
            }
        }

        vc_capped.advance_step();
        vc_uncapped.advance_step();

        audit_hy4_vcache_state(
            scenario,
            seed,
            chunk as u64,
            &vc_capped,
            &res_capped,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            prefill_score_cap,
        )?;
        checks += 1;
    }

    for cmd in pend_capped.drain(..) {
        vc_capped.complete_promotion(&cmd, &mut res_capped);
    }
    for cmd in pend_uncapped.drain(..) {
        vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
    }

    let mut max_capped_filler = 0.0f32;
    let mut max_uncapped_filler = 0.0f32;
    for ml in 0..moe_layers {
        for eid in 0..12usize {
            max_capped_filler = max_capped_filler.max(vc_capped.score(ml, eid));
            max_uncapped_filler = max_uncapped_filler.max(vc_uncapped.score(ml, eid));
        }
    }
    let filler_res_capped = res_capped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (idx % HY4_E) < 24)
        .count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        prefill_chunks as u64,
        filler_res_capped == n_slots
            && max_capped_filler > 0.0
            && max_capped_filler <= 70.0
            && max_uncapped_filler > max_capped_filler * 20.0,
        "32K prefill log-cap bounds filler vscore <= 70 while uncapped blows up >20x",
        || {
            format!(
                "filler_res={filler_res_capped}/{n_slots} max_cap={max_capped_filler:.2} max_uncap={max_uncapped_filler:.2}"
            )
        },
    )?;
    checks += 1;

    let decode_steps = ticks.clamp(96, 160);
    let decode_score_cap = 350.0f32;
    let mut chat_promotes_capped = 0u64;
    let mut chat_promotes_uncapped = 0u64;
    let mut seen_noise = vec![false; moe_layers * HY4_E];

    for step in 0..decode_steps {
        let tick = prefill_chunks as u64 + step;
        for cmd in pend_capped.drain(..) {
            vc_capped.complete_promotion(&cmd, &mut res_capped);
        }
        for cmd in pend_uncapped.drain(..) {
            vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
        }

        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            let mut misses_capped: Vec<(usize, f32)> = Vec::new();
            let mut misses_uncapped: Vec<(usize, f32)> = Vec::new();

            for j in 0..3usize {
                let eid = 200 + ml * 3 + j;
                let rw = 0.45 + rng.next_f32() * 0.55;
                hy4_active_mask_set(&mut active_mask, eid);
                vc_capped.record_access(ml, eid, rw);
                vc_uncapped.record_access(ml, eid, rw);
                let idx = ml * HY4_E + eid;
                if res_capped[idx].is_none() {
                    misses_capped.push((eid, rw));
                }
                if res_uncapped[idx].is_none() {
                    misses_uncapped.push((eid, rw));
                }
            }
            for _ in 0..2usize {
                let eid = rng.range_usize(212, 223);
                let rw = 0.25 + rng.next_f32() * 0.5;
                hy4_active_mask_set(&mut active_mask, eid);
                vc_capped.record_access(ml, eid, rw);
                vc_uncapped.record_access(ml, eid, rw);
                let idx = ml * HY4_E + eid;
                if res_capped[idx].is_none() {
                    misses_capped.push((eid, rw));
                }
                if res_uncapped[idx].is_none() {
                    misses_uncapped.push((eid, rw));
                }
            }
            let noise_eid = 300 + ((step as usize * 7 + ml * 31) % 180);
            let noise_idx = ml * HY4_E + noise_eid;
            if !seen_noise[noise_idx] {
                seen_noise[noise_idx] = true;
                hy4_active_mask_set(&mut active_mask, noise_eid);
                vc_capped.record_access(ml, noise_eid, 1.0);
                misses_capped.push((noise_eid, 1.0));
            }

            let cmds_c = vc_capped.plan_layer_promotions_with_active(
                ml,
                &misses_capped,
                &mut res_capped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds_c {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    !(300..480).contains(&cmd.eid),
                    "1-hit decode noise expert never bypasses W-TinyLFU 2-hit admission filter",
                    || format!("noise promoted cmd={cmd:?}"),
                )?;
                if let Some((eml, eeid)) = cmd.evicted {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !(eml == ml && hy4_active_mask_has(&active_mask, eeid)),
                        "post-32K decode promotion respects active_mask guard",
                        || format!("ml={ml} ev=({eml},{eeid})"),
                    )?;
                }
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_capped += 1;
                }
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                );
                pend_capped.push(cmd);
            }

            let cmds_u = vc_uncapped.plan_layer_promotions_with_active(
                ml,
                &misses_uncapped,
                &mut res_uncapped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds_u {
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_uncapped += 1;
                }
                pend_uncapped.push(cmd);
            }
        }

        if step > 0 && step % 16 == 0 {
            let rcmds = vc_capped.plan_global_rebalance(
                &mut res_capped,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                3,
            );
            for cmd in rcmds {
                if (200..224).contains(&cmd.eid) {
                    chat_promotes_capped += 1;
                }
                pend_capped.push(cmd);
            }
        }

        vc_capped.advance_step();
        vc_uncapped.advance_step();

        audit_hy4_vcache_state(
            scenario,
            seed,
            tick,
            &vc_capped,
            &res_capped,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            decode_score_cap,
        )?;
        checks += 1;
    }

    for cmd in pend_capped.drain(..) {
        vc_capped.complete_promotion(&cmd, &mut res_capped);
    }
    for cmd in pend_uncapped.drain(..) {
        vc_uncapped.complete_promotion(&cmd, &mut res_uncapped);
    }

    let chat_res_capped = res_capped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (200..224).contains(&(idx % HY4_E)))
        .count();
    let chat_res_uncapped = res_uncapped
        .iter()
        .enumerate()
        .filter(|&(idx, e)| e.is_some() && (200..224).contains(&(idx % HY4_E)))
        .count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        prefill_chunks as u64 + decode_steps,
        chat_promotes_capped >= 8
            && chat_res_capped >= 8
            && chat_promotes_uncapped == 0
            && chat_res_uncapped == 0,
        "log-capped prefill prevents W-TinyLFU lock-out on post-32K chat/tool burst while uncapped locks out",
        || {
            format!(
                "capped_prom={chat_promotes_capped} capped_res={chat_res_capped}/{n_slots} uncapped_prom={chat_promotes_uncapped} uncapped_res={chat_res_uncapped}"
            )
        },
    )?;
    checks += 1;

    let mut vc_norm = AdaptiveVcache::new(1, 4, 4_005_888, 8192);
    let mut saw_renorm = false;
    let mut prev_inv = vc_norm.inv_scale;
    for step in 0..3600u64 {
        if step % 20 == 0 {
            for _ in 0..4 {
                vc_norm.record_access(0, (step as usize / 20) % 16, 0.0625);
            }
        }
        vc_norm.advance_step();
        if vc_norm.inv_scale < prev_inv {
            saw_renorm = true;
        }
        prev_inv = vc_norm.inv_scale;
    }
    let norm_all_bounded = (0..16usize).all(|e| {
        let s = vc_norm.score(0, e);
        s.is_finite() && s >= 0.0 && s <= prefill_score_cap
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        3600,
        saw_renorm && vc_norm.inv_scale.is_finite() && vc_norm.inv_scale >= 1.0 && norm_all_bounded,
        "AdaptiveVcache inv_scale > 1e12 renormalization preserves finite bounded scores",
        || format!("saw_renorm={saw_renorm} inv_scale={}", vc_norm.inv_scale),
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

#[inline]
fn hy4_allow_expert_fp16(moe_hi: bool, m: usize) -> bool {
    !moe_hi || m > ATTN_SUBCHUNK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4GpuExpertTier {
    CublasFp16,
    Q8SubchunkBatched,
    Q8Chunked8,
    Q8Small,
}

fn classify_hy4_gpu_expert_tier(
    moe_hi: bool,
    m: usize,
    mg: usize,
    has_cublas: bool,
) -> Hy4GpuExpertTier {
    let allow_fp16 = hy4_allow_expert_fp16(moe_hi, m);
    if allow_fp16 && mg >= 16 && has_cublas {
        Hy4GpuExpertTier::CublasFp16
    } else if mg > 8 && mg <= ATTN_SUBCHUNK {
        Hy4GpuExpertTier::Q8SubchunkBatched
    } else if mg > ATTN_SUBCHUNK {
        Hy4GpuExpertTier::Q8Chunked8
    } else {
        Hy4GpuExpertTier::Q8Small
    }
}

fn oracle_hy4_prefill_pcie_cost(
    prefill_cpu_frac: f32,
    gpu_res_experts: usize,
    gpu_res_pairs: usize,
    miss_total_bytes: usize,
    miss_total_pairs: usize,
    pcie_cands: &[(usize, usize)],
    k: usize,
) -> f64 {
    let scale = ((1.0 - prefill_cpu_frac as f64) / 0.35).clamp(0.0, 4.0);
    let mut pcie_bytes = 0usize;
    let mut pcie_pairs = 0usize;
    for &(bb, cnt) in pcie_cands.iter().take(k) {
        pcie_bytes = pcie_bytes.saturating_add(bb);
        pcie_pairs = pcie_pairs.saturating_add(cnt);
    }
    let rem_bytes = miss_total_bytes.saturating_sub(pcie_bytes);
    let rem_pairs = miss_total_pairs.saturating_sub(pcie_pairs);
    let t_cpu = (1.0 + (rem_bytes as f64) / 34.0e6 + 0.0016 * (rem_pairs as f64)) * scale;
    let t_gpu_exec =
        0.4 + 0.045 * ((gpu_res_experts + k) as f64) + 0.00016 * ((gpu_res_pairs + pcie_pairs) as f64);
    let t_pcie = if k == 0 {
        0.0
    } else {
        0.35 + (pcie_bytes as f64) / 11.2e6
    };
    t_gpu_exec.max(t_pcie).max(t_cpu)
}

fn oracle_hy4_prefill_pcie_take(
    prefill_cpu_frac: f32,
    gpu_res_experts: usize,
    gpu_res_pairs: usize,
    miss_total_bytes: usize,
    miss_total_pairs: usize,
    pcie_cands: &[(usize, usize)],
) -> usize {
    if pcie_cands.is_empty() || !prefill_cpu_frac.is_finite() || prefill_cpu_frac >= 1.0 {
        return 0;
    }
    if prefill_cpu_frac <= 0.0 {
        return pcie_cands.len();
    }
    let mut best_k = 0usize;
    let mut best_cost = f64::INFINITY;
    for k in 0..=pcie_cands.len() {
        let c = oracle_hy4_prefill_pcie_cost(
            prefill_cpu_frac,
            gpu_res_experts,
            gpu_res_pairs,
            miss_total_bytes,
            miss_total_pairs,
            pcie_cands,
            k,
        );
        if c < best_cost {
            best_cost = c;
            best_k = k;
        }
    }
    best_k
}

fn run_hy4_prefill_pcie_and_fp16_boundary_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_prefill_pcie_balance_and_fp16_boundary_diff";
    let mut rng = SimRng::new(seed ^ 0x4740_0009);
    let mut checks = 0u64;

    let def_opts = GpuRuntimeOptions::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_opts.moe_hi
            && def_opts.prefill_chunk == MAX_PREFILL_CHUNK
            && ATTN_SUBCHUNK == 256
            && MAX_PREFILL_CHUNK == 2048
            && PREFILL_D2D_MAX_SWAPS_PER_LAYER == 20
            && (def_opts.prefill_cpu_frac - 0.75).abs() < 1e-6,
        "Hy4 GpuRuntimeOptions defaults and prefill constants exact",
        || {
            format!(
                "moe_hi={} chunk={} cpu_frac={}",
                def_opts.moe_hi, def_opts.prefill_chunk, def_opts.prefill_cpu_frac
            )
        },
    )?;
    checks += 1;

    let sample_cands = [(4_005_888usize, 120usize), (4_005_888, 80), (4_890_624, 32)];
    let sample_bytes: usize = sample_cands.iter().map(|&(b, _)| b).sum();
    let sample_pairs: usize = sample_cands.iter().map(|&(_, p)| p).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        choose_hy4_prefill_pcie_take(0.5, 10, 500, sample_bytes, sample_pairs, &[]) == 0
            && choose_hy4_prefill_pcie_take(0.0, 10, 500, sample_bytes, sample_pairs, &[]) == 0
            && choose_hy4_prefill_pcie_take(1.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(1.5, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::NAN, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::INFINITY, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(f32::NEG_INFINITY, 10, 500, sample_bytes, sample_pairs, &sample_cands) == 0
            && choose_hy4_prefill_pcie_take(0.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len()
            && choose_hy4_prefill_pcie_take(-0.0, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len()
            && choose_hy4_prefill_pcie_take(-0.25, 10, 500, sample_bytes, sample_pairs, &sample_cands) == sample_cands.len(),
        "choose_hy4_prefill_pcie_take exact empty/NaN/Inf/<=0/>=1 boundary semantics",
        || "boundary semantics mismatch".to_string(),
    )?;

    let huge_cands = [(usize::MAX / 2, usize::MAX / 2), (usize::MAX / 2, usize::MAX / 2)];
    let huge_take = choose_hy4_prefill_pcie_take(0.5, 1, 1, usize::MAX, usize::MAX, &huge_cands);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        huge_take <= huge_cands.len(),
        "choose_hy4_prefill_pcie_take saturates without overflow panic on huge counts",
        || format!("huge_take={huge_take}"),
    )?;
    checks += 2;

    const EXP_SIZES: [usize; 4] = [3_121_152, 4_005_888, 4_890_624, 6_070_272];
    const FRAC_GRID: [f32; 13] = [
        0.0, 0.05, 0.15, 0.30, 0.45, 0.60, 0.70, 0.75, 0.80, 0.88, 0.95, 0.99, 1.0,
    ];

    for case_idx in 0..16u64 {
        let mode = case_idx % 4;
        let gpu_res_experts = match mode {
            0 => 0,
            1 => rng.range_usize(1, 24),
            2 => rng.range_usize(25, 80),
            _ => rng.range_usize(0, 48),
        };
        let gpu_res_pairs = gpu_res_experts * rng.range_usize(8, 120);
        let n_cands = rng.range_usize(1, 64);
        let mut pcie_cands: Vec<(usize, usize)> = Vec::with_capacity(n_cands);
        for _ in 0..n_cands {
            let bb = EXP_SIZES[rng.next_usize(EXP_SIZES.len())];
            let cnt = match mode {
                0 => rng.range_usize(64, 400),
                1 => rng.range_usize(8, 64),
                _ => rng.range_usize(8, 256),
            };
            pcie_cands.push((bb, cnt));
        }
        pcie_cands.sort_by(|a, b| {
            let sa = (a.1 as f64) / (a.0 as f64);
            let sb = (b.1 as f64) / (b.0 as f64);
            sb.total_cmp(&sa)
        });
        let cand_bytes: usize = pcie_cands.iter().map(|&(b, _)| b).sum();
        let cand_pairs: usize = pcie_cands.iter().map(|&(_, p)| p).sum();
        let extra_tail_bytes = rng.range_usize(0, 24) * EXP_SIZES[0];
        let extra_tail_pairs = rng.range_usize(0, 128);
        let miss_total_bytes = cand_bytes.saturating_add(extra_tail_bytes);
        let miss_total_pairs = cand_pairs.saturating_add(extra_tail_pairs);

        let mut prev_take = pcie_cands.len();
        for &frac in &FRAC_GRID {
            let got = choose_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let got_repeat = choose_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let exp = oracle_hy4_prefill_pcie_take(
                frac,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                3 + case_idx,
                got == got_repeat && got == exp && got <= pcie_cands.len() && got <= prev_take,
                "choose_hy4_prefill_pcie_take matches f64 minimax oracle, is deterministic, and non-increasing in prefill_cpu_frac",
                || format!("case={case_idx} frac={frac} got={got} exp={exp} prev={prev_take}"),
            )?;
            if frac > 0.0 && frac < 1.0 {
                let chosen_cost = oracle_hy4_prefill_pcie_cost(
                    frac,
                    gpu_res_experts,
                    gpu_res_pairs,
                    miss_total_bytes,
                    miss_total_pairs,
                    &pcie_cands,
                    got,
                );
                for k in 0..=pcie_cands.len() {
                    let alt_cost = oracle_hy4_prefill_pcie_cost(
                        frac,
                        gpu_res_experts,
                        gpu_res_pairs,
                        miss_total_bytes,
                        miss_total_pairs,
                        &pcie_cands,
                        k,
                    );
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        3 + case_idx,
                        chosen_cost <= alt_cost + 1e-12,
                        "choose_hy4_prefill_pcie_take achieves global minimax makespan",
                        || format!("frac={frac} got={got} k={k} chosen={chosen_cost} alt={alt_cost}"),
                    )?;
                }
            }
            prev_take = got;
        }

        for _ in 0..8 {
            let a = rng.next_f32();
            let b = rng.next_f32();
            let (f_lo, f_hi) = if a <= b { (a, b) } else { (b, a) };
            let t_lo = choose_hy4_prefill_pcie_take(
                f_lo,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            let t_hi = choose_hy4_prefill_pcie_take(
                f_hi,
                gpu_res_experts,
                gpu_res_pairs,
                miss_total_bytes,
                miss_total_pairs,
                &pcie_cands,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                3 + case_idx,
                t_lo >= t_hi,
                "random prefill_cpu_frac pair monotonicity f_lo <= f_hi => take(f_lo) >= take(f_hi)",
                || format!("f_lo={f_lo} f_hi={f_hi} t_lo={t_lo} t_hi={t_hi}"),
            )?;
        }
        checks += 1;
    }

    let cold_cands: Vec<(usize, usize)> = vec![(4_005_888, 80); 40];
    let cold_bytes = 40 * 4_005_888usize;
    let cold_pairs = 40 * 80usize;
    let cold_take = choose_hy4_prefill_pcie_take(
        def_opts.prefill_cpu_frac,
        0,
        0,
        cold_bytes,
        cold_pairs,
        &cold_cands,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        cold_take >= 1 && cold_take < cold_cands.len(),
        "default prefill_cpu_frac=0.75 splits heavy 2048-token miss batch across PCIe/GPU and CPU",
        || format!("cold_take={cold_take} total={}", cold_cands.len()),
    )?;
    checks += 1;

    for m in 1..=MAX_PREFILL_CHUNK {
        let allow_hi = hy4_allow_expert_fp16(true, m);
        let allow_lo = hy4_allow_expert_fp16(false, m);
        check_invariant(
            SUITE,
            scenario,
            seed,
            21,
            allow_hi == (m > ATTN_SUBCHUNK) && allow_lo,
            "allow_fp16 = !moe_hi || m > ATTN_SUBCHUNK holds exhaustively for m=1..=2048",
            || format!("m={m} allow_hi={allow_hi} allow_lo={allow_lo}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        !hy4_allow_expert_fp16(true, 1)
            && !hy4_allow_expert_fp16(true, 8)
            && !hy4_allow_expert_fp16(true, 255)
            && !hy4_allow_expert_fp16(true, ATTN_SUBCHUNK)
            && hy4_allow_expert_fp16(true, ATTN_SUBCHUNK + 1)
            && hy4_allow_expert_fp16(true, 512)
            && hy4_allow_expert_fp16(true, MAX_PREFILL_CHUNK),
        "allow_fp16 transitions cleanly across m=256 -> m=257 boundary under moe_hi=true",
        || "allow_fp16 boundary transition mismatch".to_string(),
    )?;

    for &moe_hi in &[false, true] {
        for &has_cublas in &[false, true] {
            for &m in &[1usize, 4, 8, 16, 64, 255, 256, 257, 512, 1024, 2048] {
                for &mg in &[1usize, 8, 9, 15, 16, 64, 256, 257, 512] {
                    if mg > m {
                        continue;
                    }
                    let tier = classify_hy4_gpu_expert_tier(moe_hi, m, mg, has_cublas);
                    let expect_fp16 = (!moe_hi || m > ATTN_SUBCHUNK) && mg >= 16 && has_cublas;
                    let ok = match tier {
                        Hy4GpuExpertTier::CublasFp16 => expect_fp16,
                        Hy4GpuExpertTier::Q8SubchunkBatched => {
                            !expect_fp16 && mg > 8 && mg <= ATTN_SUBCHUNK
                        }
                        Hy4GpuExpertTier::Q8Chunked8 => !expect_fp16 && mg > ATTN_SUBCHUNK,
                        Hy4GpuExpertTier::Q8Small => !expect_fp16 && mg <= 8,
                    };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        23,
                        ok && !(m <= 8 && tier == Hy4GpuExpertTier::CublasFp16)
                            && !(moe_hi && m <= ATTN_SUBCHUNK && tier == Hy4GpuExpertTier::CublasFp16),
                        "Hy4 GPU expert dispatch tier enforces moe_hi/ATTN_SUBCHUNK/mg>=16/cublas boundaries",
                        || {
                            format!(
                                "moe_hi={moe_hi} cublas={has_cublas} m={m} mg={mg} tier={tier:?}"
                            )
                        },
                    )?;
                }
            }
        }
    }

    let dim = 512usize;
    let x: Vec<f32> = (0..dim).map(|_| rng.signed_f32(2.0)).collect();
    let mut act_hi = DynActRow::new(dim);
    quantize_dyn_act_row(&x, true, &mut act_hi);
    let mut fp16_max_rel = 0.0f64;
    for &v in &x {
        let r = round_f16(v);
        check_invariant(
            SUITE,
            scenario,
            seed,
            24,
            r.is_finite(),
            "FP16 prefill activation rounding stays finite across normal activation range",
            || format!("v={v} r={r}"),
        )?;
        let denom = (v.abs() as f64).max(1e-3);
        fp16_max_rel = fp16_max_rel.max(((r - v).abs() as f64) / denom);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        24,
        act_hi.xd.iter().all(|a| a.0.iter().all(|v| v.is_finite()))
            && act_hi.xdb.iter().all(|a| a.0.iter().all(|v| v.is_finite()))
            && fp16_max_rel < 2e-3,
        "Q8 hi-precision scales and FP16 rounding both stay finite and accurate",
        || format!("fp16_max_rel={fp16_max_rel:.3e}"),
    )?;
    checks += 3;

    Ok(checks)
}

fn rel_l2_f32(got: &[f32], expected: &[f32]) -> f64 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = (a as f64) - (b as f64);
        diff_sq += d * d;
        ref_sq += (b as f64) * (b as f64);
    }
    (diff_sq / (ref_sq + 1e-12)).sqrt()
}

fn run_hy4_two_tier_vcache_w3_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_two_tier_vcache_w3_dst";
    let mut rng = SimRng::new(seed ^ 0x4740_000A);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x271E_0003;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (VCACHE_PREFILL_SCORE_CAP - 56.0).abs() < 1e-6
            && (VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT - 0.08).abs() < 1e-6
            && (VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT - 0.10).abs() < 1e-6
            && (VCACHE_STALE_PREFILL_VICTIM_DISCOUNT - 0.25).abs() < 1e-6,
        "Hy4 Wave-3 two-tier AdaptiveVcache constants exact",
        || "two-tier vcache constant mismatch".to_string(),
    )?;
    checks += 1;

    {
        let mut vc = AdaptiveVcache::new_with_slots(
            3,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res = vec![None; 3 * HY4_E];

        vc.record_prefill_chunk_access(0, 5, 0, None);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            vc.score(0, 5) == 0.0,
            "record_prefill_chunk_access(cnt=0) is an exact no-op",
            || format!("score={}", vc.score(0, 5)),
        )?;

        vc.record_prefill_chunk_access(0, 10, 4, None);
        let sc4 = vc.score(0, 10);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            1,
            "record_prefill_chunk_access(cnt=4) boost == 7.0",
            sc4 as f64,
            7.0,
            1e-3,
            1e-3,
        )?;

        for _ in 0..5 {
            vc.record_prefill_chunk_access(0, 11, 1000, None);
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            2,
            "record_prefill_chunk_access caps score at VCACHE_PREFILL_SCORE_CAP=56.0",
            vc.score(0, 11) as f64,
            VCACHE_PREFILL_SCORE_CAP as f64,
            1e-3,
            1e-3,
        )?;

        vc.seed_expert(0, 12, 80.0, 4);
        vc.record_prefill_chunk_access(0, 12, 100, None);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "record_prefill_chunk_access preserves higher pre-existing decode score > 56.0",
            vc.score(0, 12) as f64,
            80.0,
            1e-3,
            1e-3,
        )?;

        vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 10 };
        res[10] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 0,
        });
        vc.seed_expert(0, 10, 40.0, 4);

        let pf_fill = vc.try_promote_prefill_eid_with_active(
            0,
            11,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            pf_fill.map_or(false, |c| c.vslot == 1 && c.evicted.is_none())
                && !vc.slot_is_prefill_only(0)
                && vc.slot_is_prefill_only(1),
            "try_promote_prefill_eid_with_active marks slot_is_prefill_only(1)==true while decode slot 0 stays false",
            || format!("pf_fill={pf_fill:?} s0={} s1={}", vc.slot_is_prefill_only(0), vc.slot_is_prefill_only(1)),
        )?;
        vc.complete_promotion(&pf_fill.unwrap(), &mut res);

        vc.record_prefill_chunk_access(1, 70, 3, None);
        let one_hit_block = vc.try_promote_prefill_eid_with_active(
            1,
            70,
            &mut res,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            one_hit_block.is_none(),
            "record_prefill_chunk_access(cnt=3) adds only 1 hit and cannot evict full cache",
            || format!("one_hit={one_hit_block:?}"),
        )?;

        for _ in 0..5 {
            vc.record_access(1, 50, 1.0);
        }
        let dec_cmds = vc.plan_layer_promotions_with_active(
            1,
            &[(50, 1.0)],
            &mut res,
            |_, _| Some((4_005_888, 1024, SkCode::S5K, SkCode::S5K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            dec_cmds.len() == 1
                && dec_cmds[0].vslot == 1
                && dec_cmds[0].evicted == Some((0, 11))
                && !vc.slot_is_prefill_only(1)
                && res[10].is_some(),
            "decode promotion applies 0.08x discount to prefill_only slot (56.0->4.48), spares decode slot 0 (40.0), and clears slot_is_prefill_only",
            || format!("dec_cmds={dec_cmds:?} s1={}", vc.slot_is_prefill_only(1)),
        )?;
        vc.complete_promotion(&dec_cmds[0], &mut res);

        let mut vc_touch = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res_touch = vec![None; 2 * HY4_E];
        for _ in 0..4 {
            vc_touch.record_prefill_chunk_access(0, 20, 500, None);
        }
        let c20 = vc_touch
            .try_promote_prefill_eid_with_active(
                0,
                20,
                &mut res_touch,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        vc_touch.complete_promotion(&c20, &mut res_touch);
        vc_touch.slots[1] = VcacheSlotState::Ready { ml: 0, eid: 21 };
        res_touch[21] = Some(GpuExpertEntry {
            dev_offset: 8192 + 4_005_888,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        vc_touch.seed_expert(0, 21, 30.0, 4);

        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            vc_touch.slot_is_prefill_only(0) && !vc_touch.slot_is_prefill_only(1),
            "initial prefill_only flags before touch_decode_hit",
            || format!("s0={} s1={}", vc_touch.slot_is_prefill_only(0), vc_touch.slot_is_prefill_only(1)),
        )?;
        vc_touch.touch_decode_hit(0, 20, 1.0, Some(0));
        vc_touch.touch_decode_hit(0, 21, 1.0, Some(1));
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            !vc_touch.slot_is_prefill_only(0)
                && !vc_touch.slot_is_prefill_only(1)
                && (vc_touch.score(0, 20) - 9.5).abs() < 1e-2
                && (vc_touch.score(0, 21) - 31.5).abs() < 1e-2,
            "touch_decode_hit promotes prefill_only slot to decode tier with 8.0 score clamp while preserving true decode slot score",
            || {
                format!(
                    "s0={} sc20={} sc21={}",
                    vc_touch.slot_is_prefill_only(0),
                    vc_touch.score(0, 20),
                    vc_touch.score(0, 21)
                )
            },
        )?;

        let mut vc_stale = AdaptiveVcache::new_with_slots(
            2,
            vec![8192, 8192 + 4_005_888],
            vec![4_005_888, 4_005_888],
            8192,
        );
        let mut res_stale = vec![None; 2 * HY4_E];
        vc_stale.record_prefill_chunk_access(0, 30, 200, None);
        vc_stale.record_prefill_chunk_access(0, 31, 200, None);
        let p0 = vc_stale
            .try_promote_prefill_eid_with_active(
                0,
                30,
                &mut res_stale,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        let p1 = vc_stale
            .try_promote_prefill_eid_with_active(
                0,
                31,
                &mut res_stale,
                4_005_888,
                1024,
                SkCode::S5K,
                SkCode::S5K,
                None,
            )
            .unwrap();
        vc_stale.complete_promotion(&p0, &mut res_stale);
        vc_stale.complete_promotion(&p1, &mut res_stale);

        vc_stale.advance_step();
        vc_stale.advance_step();
        vc_stale.record_prefill_chunk_access(0, 30, 4, Some(0));

        vc_stale.record_prefill_chunk_access(1, 60, 40, None);
        let ev_stale = vc_stale.try_promote_prefill_eid_with_active(
            1,
            60,
            &mut res_stale,
            4_005_888,
            1024,
            SkCode::S5K,
            SkCode::S5K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            ev_stale.map_or(false, |c| c.vslot == 1 && c.evicted == Some((0, 31)))
                && vc_stale.slot_is_prefill_only(1)
                && res_stale[30].is_some(),
            "prefill eviction applies 0.25x stale discount (age>=2) to slot 1 while protecting fresh prefill slot 0",
            || format!("ev_stale={ev_stale:?} res30={:?}", res_stale[30]),
        )?;
        checks += 8;
    }

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    let moe_layers = 4usize;
    let slots_per_class = 4usize;
    let n_slots = SQ96_CLASSES.len() * slots_per_class;
    let mut slot_offsets = Vec::with_capacity(n_slots);
    let mut slot_caps = Vec::with_capacity(n_slots);
    let mut cursor = 16_384usize;
    for &cap in &SQ96_CLASSES {
        for _ in 0..slots_per_class {
            slot_offsets.push(cursor);
            slot_caps.push(cap);
            cursor += cap;
        }
    }
    let mut exp_bytes = vec![0usize; moe_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S4K, SkCode::S4K); moe_layers * HY4_E];
    for ml in 0..moe_layers {
        for eid in 0..HY4_E {
            let idx = ml * HY4_E + eid;
            let cls = SQ96_CLASSES[eid % SQ96_CLASSES.len()];
            let code = match cls {
                3_121_152 => SkCode::S4K,
                4_005_888 => SkCode::S5K,
                _ => SkCode::S6K,
            };
            exp_bytes[idx] = cls;
            exp_codes[idx] = (code, code);
        }
    }

    let mut vc =
        AdaptiveVcache::new_with_slots(moe_layers, slot_offsets.clone(), slot_caps.clone(), 16_384);
    let mut resident: Vec<Option<GpuExpertEntry>> = vec![None; moe_layers * HY4_E];
    let mut pending: Vec<VcachePromoteCmd> = Vec::new();
    let score_cap = 350.0f32;

    for chunk in 0..16u64 {
        for cmd in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        let filler_base = if chunk < 8 { 0usize } else { 32usize };
        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            for j in 0..12usize {
                let eid = filler_base + j;
                let cnt = rng.range_usize(120, 400) as u16;
                let idx = ml * HY4_E + eid;
                let rslot = resident[idx].map(|e| e.vcache_slot as usize);
                hy4_active_mask_set(&mut active_mask, eid);
                vc.record_prefill_chunk_access(ml, eid, cnt, rslot);
            }
            for j in 0..6usize {
                let eid = filler_base + j;
                let idx = ml * HY4_E + eid;
                let (gc, dc) = exp_codes[idx];
                if let Some(cmd) = vc.try_promote_prefill_eid_with_active(
                    ml,
                    eid,
                    &mut resident,
                    exp_bytes[idx],
                    2048,
                    gc,
                    dc,
                    Some(&active_mask),
                ) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        chunk,
                        vc.slot_is_prefill_only(cmd.vslot)
                            && cmd.evicted.map_or(true, |(eml, eeid)| {
                                !(eml == ml && hy4_active_mask_has(&active_mask, eeid))
                            }),
                        "two-tier prefill promotion marks slot prefill_only and respects active_mask",
                        || format!("cmd={cmd:?}"),
                    )?;
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                        ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                    );
                    pending.push(cmd);
                }
            }
        }
        if chunk == 4 || chunk == 10 {
            let rcmds = vc.plan_prefill_global_rebalance(
                &mut resident,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                4,
            );
            for cmd in rcmds {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    chunk,
                    vc.slot_is_prefill_only(cmd.vslot),
                    "plan_prefill_global_rebalance marks promoted slots prefill_only",
                    || format!("rcmd={cmd:?}"),
                )?;
                pending.push(cmd);
            }
        }
        vc.advance_step();
        audit_hy4_vcache_state(
            scenario,
            seed,
            chunk,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            score_cap,
        )?;
        checks += 1;
    }

    for cmd in pending.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    let pf_only_after_32k = (0..n_slots).filter(|&s| vc.slot_is_prefill_only(s)).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        pf_only_after_32k == n_slots,
        "all 32K prefill-filled slots carry slot_is_prefill_only==true",
        || format!("pf_only={pf_only_after_32k}/{n_slots}"),
    )?;

    let dec_steps = ticks.clamp(32, 64);
    let mut first_reclaim_step: Option<u64> = None;
    let mut chat_promotes = 0u64;
    for step in 0..dec_steps {
        let tick = 20 + step;
        for cmd in pending.drain(..) {
            vc.complete_promotion(&cmd, &mut resident);
        }
        for ml in 0..moe_layers {
            let mut active_mask = [0u64; 8];
            let mut misses = Vec::new();
            for j in 0..3usize {
                let eid = 200 + ml * 3 + j;
                let rw = 0.5 + rng.next_f32() * 0.5;
                let idx = ml * HY4_E + eid;
                let rslot = resident[idx].map(|e| e.vcache_slot as usize);
                hy4_active_mask_set(&mut active_mask, eid);
                vc.touch_decode_hit(ml, eid, rw, rslot);
                if resident[idx].is_none() {
                    misses.push((eid, rw));
                }
            }
            let cmds = vc.plan_layer_promotions_with_active(
                ml,
                &misses,
                &mut resident,
                |l, e| {
                    let idx = l * HY4_E + e;
                    let (gc, dc) = exp_codes[idx];
                    Some((exp_bytes[idx], 2048, gc, dc))
                },
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            );
            for cmd in cmds {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    !vc.slot_is_prefill_only(cmd.vslot),
                    "decode promotion clears slot_is_prefill_only on reclaimed slot",
                    || format!("cmd={cmd:?}"),
                )?;
                if first_reclaim_step.is_none() {
                    first_reclaim_step = Some(step);
                }
                chat_promotes += 1;
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((cmd.vslot as u64) << 16) ^ ((cmd.ml as u64) << 10) ^ (cmd.eid as u64),
                );
                pending.push(cmd);
            }
        }
        vc.advance_step();
        audit_hy4_vcache_state(
            scenario,
            seed,
            tick,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            score_cap,
        )?;
        checks += 1;
    }
    for cmd in pending.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    let decode_slots_final = (0..n_slots).filter(|&s| !vc.slot_is_prefill_only(s)).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        100,
        first_reclaim_step.map_or(false, |s| s <= 12)
            && chat_promotes >= n_slots as u64
            && decode_slots_final == n_slots,
        "two-tier 0.08x discount lets post-32K chat decode start reclaiming prefill_only slots within <=12 steps and convert all slots to decode tier",
        || {
            format!(
                "first_reclaim={first_reclaim_step:?} chat_promotes={chat_promotes} decode_slots={decode_slots_final}/{n_slots}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

fn simulate_dfly_conf_prefix(confs: &[f32], threshold: f32, k_req: usize) -> usize {
    let conf_enabled = threshold > 0.0;
    let mut drafted = 0usize;
    for j in 1..=k_req {
        if conf_enabled {
            let conf_val = confs[j - 1];
            if !dfly_should_accept_conf(conf_val, threshold) {
                break;
            }
        }
        drafted += 1;
    }
    drafted
}

fn make_random_sk_row_hy4(code: SkCode, n_sb: usize, rng: &mut SimRng) -> Vec<u8> {
    let sb = code.superblock_bytes();
    let mut row = vec![0u8; n_sb * sb];
    let scale_pool: [u16; 6] = [0x2C00, 0x3000, 0x3400, 0x3800, 0x3A00, 0x3C00];
    for s in 0..n_sb {
        let blk = &mut row[s * sb..(s + 1) * sb];
        let d_bits = scale_pool[rng.next_usize(scale_pool.len())];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for g in 0..4 {
            blk[2 + g] = rng.range_usize(128, 255) as u8;
        }
        for b in &mut blk[6..] {
            let v = rng.next_u8();
            *b = if code == SkCode::S1_5 { v % 243 } else { v };
        }
    }
    row
}

fn run_hy4_w4_dfly_conf_and_schedule_mode_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_dfly_conf_and_schedule_mode_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_000E);
    let mut checks = 0u64;

    let thresholds: [f32; 13] = [
        -1.0,
        -0.0,
        0.0,
        1e-6,
        0.15,
        0.35,
        0.50,
        0.70,
        0.90,
        1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let edge_confs: [f32; 8] = [
        -0.5,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.05,
        f32::NAN,
        f32::INFINITY,
    ];

    for (ti, &thr) in thresholds.iter().enumerate() {
        let mut conf_grid: Vec<f32> = Vec::with_capacity(115);
        conf_grid.extend_from_slice(&edge_confs);
        conf_grid.push(f32::NEG_INFINITY);
        for step in 0..=100usize {
            conf_grid.push((step as f32) / 100.0);
        }
        if thr.is_finite() && thr > 0.0 {
            let bits = thr.to_bits();
            conf_grid.push(thr);
            if bits > 0 {
                conf_grid.push(f32::from_bits(bits - 1));
            }
            if bits < u32::MAX {
                conf_grid.push(f32::from_bits(bits + 1));
            }
        }
        for &c in &conf_grid {
            let got = dfly_should_accept_conf(c, thr);
            let exp = if !thr.is_finite() || thr <= 0.0 {
                true
            } else {
                c.is_finite() && c >= thr
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                ti as u64,
                got == exp,
                "dfly_should_accept_conf matches exact threshold and NaN/Inf oracle",
                || format!("thr={thr} conf={c} got={got} exp={exp}"),
            )?;
        }
        if thr.is_finite() && thr > 0.0 {
            for s in 0..100usize {
                let c_lo = (s as f32) / 100.0;
                let c_hi = ((s + 1) as f32) / 100.0;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + ti as u64,
                    !dfly_should_accept_conf(c_lo, thr) || dfly_should_accept_conf(c_hi, thr),
                    "dfly_should_accept_conf is monotone non-decreasing in conf",
                    || format!("thr={thr} c_lo={c_lo} c_hi={c_hi}"),
                )?;
            }
        }
    }
    checks += 2;

    for thr in [0.25f32, 0.35, 0.50, 0.70, 0.80] {
        let low_j1_high_tail = [thr - 0.01, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let nan_j1_high_tail = [f32::NAN, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        let high_4 = [0.95f32, 0.92, 0.88, 0.82];
        for k_req in 1..=8usize {
            let d_low = simulate_dfly_conf_prefix(&low_j1_high_tail, thr, k_req);
            let d_nan = simulate_dfly_conf_prefix(&nan_j1_high_tail, thr, k_req);
            check_invariant(
                SUITE,
                scenario,
                seed,
                40 + k_req as u64,
                d_low == 0 && d_nan == 0,
                "j==1 confidence gating rejects low-confidence and NaN single-token drafts to block k=1 net-loss verifies",
                || format!("thr={thr} k_req={k_req} d_low={d_low} d_nan={d_nan}"),
            )?;
        }
        let d_max4 = simulate_dfly_conf_prefix(&high_4, thr, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            50,
            d_max4 == 4,
            "high-confidence sequence up to max_k=4 accepts all 4 tokens",
            || format!("thr={thr} d_max4={d_max4}"),
        )?;

        for k_req in 1..=8usize {
            for break_at in 0..=k_req {
                let mut seq = [0.0f32; 8];
                for j in 0..k_req {
                    seq[j] = if j < break_at {
                        (thr + 0.05).min(1.0)
                    } else if j == break_at && (seed as usize + j) % 3 == 0 {
                        f32::NAN
                    } else {
                        (thr - 0.05).max(0.0)
                    };
                }
                let got_k = simulate_dfly_conf_prefix(&seq, thr, k_req);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    60 + (k_req * 16 + break_at) as u64,
                    got_k == break_at,
                    "dfly_should_accept_conf stops at exact first failing j in 1..=8",
                    || format!("thr={thr} k_req={k_req} break_at={break_at} got_k={got_k}"),
                )?;
            }
        }
    }

    for k_req in 1..=8usize {
        let all_zero = [0.0f32; 8];
        let all_nan = [f32::NAN; 8];
        check_invariant(
            SUITE,
            scenario,
            seed,
            190 + k_req as u64,
            simulate_dfly_conf_prefix(&all_zero, 0.0, k_req) == k_req
                && simulate_dfly_conf_prefix(&all_nan, 0.0, k_req) == k_req
                && simulate_dfly_conf_prefix(&all_zero, -0.5, k_req) == k_req,
            "non-positive threshold disables confidence gating across j=1..=8",
            || format!("k_req={k_req}"),
        )?;
    }

    for case in 0..32u64 {
        let k_req = rng.range_usize(1, 8);
        let thr = if rng.chance(1, 5) {
            0.0
        } else {
            0.05 + rng.next_f32() * 0.90
        };
        let mut seq = [0.0f32; 8];
        for j in 0..k_req {
            seq[j] = if rng.chance(1, 12) {
                f32::NAN
            } else {
                rng.next_f32()
            };
        }
        let got_k = simulate_dfly_conf_prefix(&seq, thr, k_req);
        let exp_k = if thr <= 0.0 {
            k_req
        } else {
            seq[..k_req]
                .iter()
                .take_while(|&&c| c.is_finite() && c >= thr)
                .count()
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + case,
            got_k == exp_k && got_k <= k_req,
            "randomized j=1..=8 dfly_should_accept_conf prefix matches oracle",
            || format!("k_req={k_req} thr={thr} got={got_k} exp={exp_k}"),
        )?;
    }
    checks += 3;

    let thread_counts: [usize; 12] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64];
    for &nt in &thread_counts {
        let thr = nt.max(1).saturating_mul(3);
        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + nt as u64,
            decode_schedule_mode(0, nt) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(thr - 1, nt) == DecodeScheduleMode::SuperblockAligned
                && decode_schedule_mode(thr, nt) == DecodeScheduleMode::WholeExpert
                && decode_schedule_mode(thr + 1, nt) == DecodeScheduleMode::WholeExpert
                && decode_schedule_mode(512, nt) == DecodeScheduleMode::WholeExpert,
            "decode_schedule_mode switches cleanly at exact nact == 3 * n_threads.max(1) boundary",
            || format!("nt={nt} thr={thr}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        390,
        decode_schedule_mode(35, 12) == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(36, 12) == DecodeScheduleMode::WholeExpert
            && decode_schedule_mode(usize::MAX - 1, usize::MAX)
                == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(usize::MAX, usize::MAX) == DecodeScheduleMode::WholeExpert
            && decode_schedule_mode(usize::MAX, 12) == DecodeScheduleMode::WholeExpert,
        "decode_schedule_mode matches 12-thread boundary (35 vs 36) and saturates safely at usize::MAX",
        || "boundary/saturation mismatch".to_string(),
    )?;
    for case in 0..32u64 {
        let nt = rng.range_usize(0, 64);
        let nact = rng.range_usize(0, 256);
        let m = decode_schedule_mode(nact, nt);
        let exp = if nact >= nt.max(1) * 3 {
            DecodeScheduleMode::WholeExpert
        } else {
            DecodeScheduleMode::SuperblockAligned
        };
        let m_more_act = decode_schedule_mode(nact + 1, nt);
        let m_more_thr = decode_schedule_mode(nact, nt + 1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            400 + case,
            m == exp
                && (m != DecodeScheduleMode::WholeExpert
                    || m_more_act == DecodeScheduleMode::WholeExpert)
                && (m != DecodeScheduleMode::SuperblockAligned
                    || m_more_thr == DecodeScheduleMode::SuperblockAligned),
            "decode_schedule_mode satisfies exact threshold, monotonicity in nact, and anti-monotonicity in n_threads",
            || format!("nt={nt} nact={nact} m={m:?} exp={exp:?}"),
        )?;
    }
    checks += 2;

    Ok(checks)
}

fn build_decode_routing_for_counts(
    m: usize,
    counts: &[usize],
    pop: usize,
    shift: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert!(counts.len() <= pop && counts.len() <= HY4_TOPK);
    let mut eids = vec![-1i32; m * HY4_TOPK];
    let mut ew = vec![0.0f32; m * HY4_TOPK];
    let mut tok_slot = vec![0usize; m];
    for (a, &cnt) in counts.iter().enumerate() {
        assert!(cnt >= 1 && cnt <= m);
        let eid = ((a + shift) % pop) as i32;
        for j in 0..cnt {
            let t = (a + j) % m;
            let s = tok_slot[t];
            assert!(s < HY4_TOPK);
            eids[t * HY4_TOPK + s] = eid;
            ew[t * HY4_TOPK + s] = 0.14 + 0.03 * (s as f32) + 0.01 * (a as f32);
            tok_slot[t] = s + 1;
        }
    }
    (eids, ew)
}

fn run_hy4_w4_row_dot_4r_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_row_dot_4r_distinct_tokens_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_4B04);
    let mut checks = 0u64;

    const ALL_CODES: [SkCode; 8] = [
        SkCode::S1_25,
        SkCode::S1_5,
        SkCode::S2K,
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];
    let codes: &[SkCode] = if exhaustive {
        &ALL_CODES
    } else {
        const CORE_CODES: [SkCode; 6] = [
            SkCode::S2K,
            SkCode::S3K,
            SkCode::S4K,
            SkCode::S5K,
            SkCode::S6K,
            SkCode::S8K,
        ];
        &CORE_CODES
    };
    let max_m = 8usize;
    let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    let mut acts_lo = vec![ActRow::default(); max_m];
    let mut acts_hi = vec![ActRow::default(); max_m];
    let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    for t in 0..max_m {
        let scale = 0.6 + rng.next_f32() * 1.8;
        let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(scale)).collect();
        quantize_act_row(&x, false, &mut acts_lo[t]);
        quantize_act_row(&x, true, &mut acts_hi[t]);
        quantize_q8_1_g64(&x, &mut q1s[t]);
        residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
        xs_f32.push(x);
    }

    let nrows_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 5, 7, 8, 9]
    } else {
        &[3, 4, 5]
    };
    let m_list: &[usize] = &[1, 2, 4, 8];

    for &code in codes {
        let row_b = 6 * code.superblock_bytes();
        let max_rows = *nrows_list.iter().max().unwrap();
        let mut w_full = Vec::with_capacity(max_rows * row_b);
        for _ in 0..max_rows {
            w_full.extend_from_slice(&make_random_sk_row_hy4(code, 6, &mut rng));
        }
        let mut ref_lo = vec![0.0f32; max_m * max_rows];
        let mut ref_hi = vec![0.0f32; max_m * max_rows];
        let mut ref_f64 = vec![(0.0f64, 0.0f64); max_m * max_rows];
        for r in 0..max_rows {
            let row = &w_full[r * row_b..(r + 1) * row_b];
            for t in 0..max_m {
                ref_lo[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                ref_hi[t * max_rows + r] = dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                ref_f64[t * max_rows + r] = independent_dot_and_l1_sk_f64(row, code, &xs_f32[t]);
            }
        }
        for &nrows in nrows_list {
            let w_sub = &w_full[..nrows * row_b];
            for &m in m_list {
                let ptrs_lo: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
                let ptrs_hi: Vec<*const ActRow> =
                    (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
                let mut out_lo = vec![0.0f32; m * nrows];
                let mut out_hi = vec![0.0f32; m * nrows];
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_lo, &mut out_lo, false, 2);
                rows_gemm_dispatch(code, w_sub, nrows, &ptrs_hi, &mut out_hi, true, 2);
                for t in 0..m {
                    for r in 0..nrows {
                        let (rf64, l1) = ref_f64[t * max_rows + r];
                        let atol_sc = 1e-4 + 1e-5 * l1;
                        let atol_f64 = 5e-2 + 5e-4 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} lo vs scalar"),
                            out_lo[t * nrows + r] as f64,
                            ref_lo[t * max_rows + r] as f64,
                            atol_sc,
                            1e-5,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} hi vs scalar"),
                            out_hi[t * nrows + r] as f64,
                            ref_hi[t * max_rows + r] as f64,
                            atol_sc,
                            1e-5,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | (nrows << 5) | (t * nrows + r)) as u64,
                            &format!("{code:?} m={m} nrows={nrows} hi vs f64 oracle"),
                            out_hi[t * nrows + r] as f64,
                            rf64,
                            atol_f64,
                            5e-3,
                        )?;
                    }
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

fn run_fast_moe_pool_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_fast_moe_pool_vs_moepool_and_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xFA57_000B);
    let mut checks = 0u64;

    let pool_we = FastMoePool::new(2);
    let pool_sb = FastMoePool::new(3);
    let ref_pool = MoePool::new(3);
    let _avx = has_fast_avx512();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        pool_we.n_threads() == 2
            && pool_sb.n_threads() == 3
            && decode_schedule_mode(6, pool_we.n_threads()) == DecodeScheduleMode::WholeExpert
            && decode_schedule_mode(6, pool_sb.n_threads())
                == DecodeScheduleMode::SuperblockAligned,
        "FastMoePool initializes worker pools spanning WholeExpert and SuperblockAligned regimes",
        || format!("we={} sb={}", pool_we.n_threads(), pool_sb.n_threads()),
    )?;
    checks += 1;

    let all_combos: [(SkCode, SkCode); 6] = [
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];
    let selected: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
        all_combos.iter().copied().enumerate().collect()
    } else {
        let ci = (seed as usize) % all_combos.len();
        vec![(ci, all_combos[ci])]
    };

    let pop = 12usize;
    for (ci, (gu, dn)) in selected {
        let arena = Hy4ExpertArena::from_synthetic_limit(
            1,
            pop,
            gu,
            dn,
            seed ^ (0x51A0_1000 + ci as u64),
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ci as u64, "from_synthetic_limit", e)
        })?;

        let z_zero = vec![0.5f32; 4 * HY4_D];
        let eids_masked = vec![-1i32; 4 * HY4_TOPK];
        let ew_masked = vec![0.25f32; 4 * HY4_TOPK];
        let mut out_masked = vec![99.0f32; 4 * HY4_D];
        pool_sb.forward_layer_f32(
            &arena,
            0,
            4,
            &z_zero,
            &eids_masked,
            &ew_masked,
            &mut out_masked,
            true,
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            out_masked.iter().all(|&v| v == 0.0),
            "FastMoePool outputs exact 0.0 when all routed experts are masked (-1)",
            || "non-zero output on all-masked batch".to_string(),
        )?;
        checks += 1;

        for &m in &[1usize, 2, 4, 8] {
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
            let (sb_counts, we_counts, x_counts): (&[usize], &[usize], &[usize]) = match m {
                1 => (&[1, 1], &[1, 1, 1, 1, 1, 1, 1, 1, 1], &[1, 1, 1, 1, 1, 1]),
                2 => (
                    &[2, 2, 1],
                    &[2, 2, 2, 2, 1, 1, 1, 1, 1],
                    &[2, 2, 2, 1, 1, 1],
                ),
                4 => (
                    &[4, 2, 2, 1],
                    &[4, 4, 3, 3, 2, 2, 1, 1, 1],
                    &[4, 3, 2, 2, 1, 1],
                ),
                8 => (
                    &[8, 4, 2, 1],
                    &[8, 6, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1],
                    &[8, 5, 4, 2, 2, 1],
                ),
                _ => unreachable!(),
            };

            let hi_modes: &[bool] = if m == 2 || m == 8 {
                &[true, false]
            } else {
                &[true]
            };

            for &hi in hi_modes {
                let tol_ref = if hi { 1e-4 } else { 5e-4 };

                let (eids_sb, ew_sb) = build_decode_routing_for_counts(m, sb_counts, pop, ci);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (m * 16 + 1) as u64,
                    decode_schedule_mode(sb_counts.len(), pool_sb.n_threads())
                        == DecodeScheduleMode::SuperblockAligned,
                    "small-nact decode routing targets SuperblockAligned mode",
                    || format!("nact={} thr={}", sb_counts.len(), pool_sb.n_threads()),
                )?;
                let mut out_sb = vec![0.0f32; m * HY4_D];
                let mut out_sb2 = vec![0.0f32; m * HY4_D];
                let mut out_ref_sb = vec![0.0f32; m * HY4_D];
                pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids_sb, &ew_sb, &mut out_sb, hi, 2);
                pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids_sb, &ew_sb, &mut out_sb2, hi, 2);
                ref_pool.forward_layer(&arena, 0, m, &z, &eids_sb, &ew_sb, &mut out_ref_sb, hi, 2);
                let diff_sb = rel_l2_f32(&out_sb, &out_ref_sb);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (m * 16 + 2) as u64,
                    out_sb.iter().all(|v| v.is_finite())
                        && diff_sb <= tol_ref
                        && out_sb
                            .iter()
                            .zip(&out_sb2)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "SuperblockAligned FastMoePool matches MoePool and is bit-deterministic across repeated runs",
                    || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_sb:.3e} tol={tol_ref:.3e}"),
                )?;

                let (eids_we, ew_we) = build_decode_routing_for_counts(m, we_counts, pop, ci + 1);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (m * 16 + 3) as u64,
                    decode_schedule_mode(we_counts.len(), pool_sb.n_threads())
                        == DecodeScheduleMode::WholeExpert,
                    "large-nact decode routing targets WholeExpert mode",
                    || format!("nact={} thr={}", we_counts.len(), pool_sb.n_threads()),
                )?;
                let mut out_we = vec![0.0f32; m * HY4_D];
                let mut out_we2 = vec![0.0f32; m * HY4_D];
                let mut out_ref_we = vec![0.0f32; m * HY4_D];
                pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids_we, &ew_we, &mut out_we, hi, 2);
                pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids_we, &ew_we, &mut out_we2, hi, 2);
                ref_pool.forward_layer(&arena, 0, m, &z, &eids_we, &ew_we, &mut out_ref_we, hi, 2);
                let diff_we = rel_l2_f32(&out_we, &out_ref_we);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (m * 16 + 4) as u64,
                    out_we.iter().all(|v| v.is_finite())
                        && diff_we <= tol_ref
                        && out_we
                            .iter()
                            .zip(&out_we2)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "WholeExpert FastMoePool matches MoePool and is bit-deterministic across repeated runs",
                    || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_we:.3e} tol={tol_ref:.3e}"),
                )?;

                let (eids_x, ew_x) = build_decode_routing_for_counts(m, x_counts, pop, ci + 2);
                let mut out_x_we = vec![0.0f32; m * HY4_D];
                let mut out_x_sb = vec![0.0f32; m * HY4_D];
                let mut out_x_ref = vec![0.0f32; m * HY4_D];
                pool_we.forward_layer_f32(&arena, 0, m, &z, &eids_x, &ew_x, &mut out_x_we, hi, 2);
                pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids_x, &ew_x, &mut out_x_sb, hi, 2);
                ref_pool.forward_layer(&arena, 0, m, &z, &eids_x, &ew_x, &mut out_x_ref, hi, 2);
                let diff_x = rel_l2_f32(&out_x_we, &out_x_ref);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (m * 16 + 5) as u64,
                    out_x_we
                        .iter()
                        .zip(&out_x_sb)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                        && diff_x <= tol_ref,
                    "WholeExpert and SuperblockAligned schedules produce bit-identical output on identical decode routing",
                    || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_x:.3e}"),
                )?;

                if hi && (m == 1 || m == 2) {
                    let mut oracle_sb = vec![0.0f32; m * HY4_D];
                    for t in 0..m {
                        for s in 0..HY4_TOPK {
                            let e = eids_sb[t * HY4_TOPK + s];
                            if e >= 0 {
                                let (meta, body) = arena.expert(0, e as usize).unwrap();
                                let y = expert_forward_f64_oracle(
                                    body,
                                    meta,
                                    &z[t * HY4_D..(t + 1) * HY4_D],
                                );
                                for d in 0..HY4_D {
                                    oracle_sb[t * HY4_D + d] += ew_sb[t * HY4_TOPK + s] * y[d];
                                }
                            }
                        }
                    }
                    let diff_oracle_sb = rel_l2_f32(&out_sb, &oracle_sb);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (m * 16 + 6) as u64,
                        diff_oracle_sb <= 1e-3,
                        "FastMoePool row_dot_4r decode (m<=2) SuperblockAligned matches independent f64 oracle within 1e-3 rel_l2",
                        || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_oracle_sb:.3e}"),
                    )?;
                    if m == 2 && (ci == 0 || !exhaustive) {
                        let mut oracle_we = vec![0.0f32; m * HY4_D];
                        for t in 0..m {
                            for s in 0..HY4_TOPK {
                                let e = eids_we[t * HY4_TOPK + s];
                                if e >= 0 {
                                    let (meta, body) = arena.expert(0, e as usize).unwrap();
                                    let y = expert_forward_f64_oracle(
                                        body,
                                        meta,
                                        &z[t * HY4_D..(t + 1) * HY4_D],
                                    );
                                    for d in 0..HY4_D {
                                        oracle_we[t * HY4_D + d] +=
                                            ew_we[t * HY4_TOPK + s] * y[d];
                                    }
                                }
                            }
                        }
                        let diff_oracle_we = rel_l2_f32(&out_we, &oracle_we);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            (m * 16 + 7) as u64,
                            diff_oracle_we <= 1e-3,
                            "FastMoePool row_dot_4r decode (m=2) WholeExpert matches independent f64 oracle within 1e-3 rel_l2",
                            || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_oracle_we:.3e}"),
                        )?;
                    }
                }
            }
            checks += 2;
        }

        let prefill_sizes: &[usize] = if exhaustive { &[256, 257] } else { &[257] };
        for &m in prefill_sizes {
            let hi = m <= 256;
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
            let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
            let mut eids = vec![-1i32; m * HY4_TOPK];
            let mut ew = vec![0.0f32; m * HY4_TOPK];
            for e in 0..pop {
                let count = if m > 256 {
                    if e == pop - 1 { 9 } else { (e % 7) + 1 }
                } else {
                    (e % 3) + 1
                };
                for j in 0..count {
                    let t = if (e == 0 || e == 2) && j == 0 {
                        0
                    } else if (e == 1 || e == 3) && j == 0 {
                        m - 1
                    } else {
                        ((e * 29 + j * 17 + ci * 7) % (m - 2)) + 1
                    };
                    let slot = (e + j) % HY4_TOPK;
                    if eids[t * HY4_TOPK + slot] < 0 {
                        eids[t * HY4_TOPK + slot] = e as i32;
                        ew[t * HY4_TOPK + slot] = 0.12 + (j as f32) * 0.03;
                    }
                }
            }
            let mut out_fast = vec![0.0f32; m * HY4_D];
            let mut out_ref = vec![0.0f32; m * HY4_D];
            pool_sb.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_fast, hi, 2);
            ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref, hi, 2);
            let diff_ref = rel_l2_f32(&out_fast, &out_ref);
            let tol_ref = if hi { 1e-4 } else { 5e-4 };
            check_invariant(
                SUITE,
                scenario,
                seed,
                m as u64,
                out_fast.iter().all(|v| v.is_finite()) && diff_ref <= tol_ref,
                "FastMoePool prefill forward_layer_f32 matches reference MoePool within tolerance",
                || format!("{gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_ref:.3e} tol={tol_ref:.3e}"),
            )?;
            if m > 256 {
                let mut out_f16_lo = vec![0.0f32; m * HY4_D];
                pool_sb.forward_layer_f16(
                    &arena,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut out_f16_lo,
                    false,
                    2,
                );
                let diff_f16_lo = rel_l2_f32(&out_f16_lo, &out_ref);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    m as u64,
                    out_f16_lo.iter().all(|v| v.is_finite()) && diff_f16_lo <= 1.5e-2,
                    "FastMoePool forward_layer_f16 fused prefill (hi=false) matches reference MoePool",
                    || format!("{gu:?}/{dn:?} m={m} rel_l2={diff_f16_lo:.3e}"),
                )?;
                if exhaustive && ci == 0 {
                    let mut out_f16_hi = vec![0.0f32; m * HY4_D];
                    let mut out_ref_hi = vec![0.0f32; m * HY4_D];
                    pool_sb.forward_layer_f16(
                        &arena,
                        0,
                        m,
                        &z_f16,
                        &eids,
                        &ew,
                        &mut out_f16_hi,
                        true,
                        2,
                    );
                    ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref_hi, true, 2);
                    let diff_f16_hi = rel_l2_f32(&out_f16_hi, &out_ref_hi);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        m as u64,
                        out_f16_hi.iter().all(|v| v.is_finite()) && diff_f16_hi <= 1.5e-2,
                        "FastMoePool forward_layer_f16 fused prefill (hi=true) matches reference MoePool",
                        || format!("{gu:?}/{dn:?} m={m} hi=true rel_l2={diff_f16_hi:.3e}"),
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_hy4_w4_c2_4w_gemv_dispatch_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w4_c2_4w_gemv_dispatch_diff";
    let mut rng = SimRng::new(seed ^ 0x4744_C201);
    let mut checks = 0u64;

    const N_GRID: [usize; 17] = [
        0,
        1,
        2,
        68,
        512,
        576,
        1024,
        1536,
        3071,
        3072,
        3073,
        4096,
        9216,
        16384,
        18432,
        131072,
        usize::MAX,
    ];
    const K_GRID: [usize; 27] = [
        0, 1, 4, 256, 512, 1020, 1023, 1024, 1025, 1026, 1027, 1028, 1536, 1792, 2044, 2047, 2048,
        2052, 2304, 2560, 2816, 3072, 3076, 3328, 4096, 9216, 16384,
    ];
    const M_GRID: [usize; 8] = [1, 2, 3, 4, 5, 8, 16, 64];

    for (ni, &n) in N_GRID.iter().enumerate() {
        for (ki, &k) in K_GRID.iter().enumerate() {
            let got_sk = use_4w_sk_gemv(n, k);
            let got_f32 = use_4w_f32_gemv(n, k);
            let exp_sk = n > 0 && n <= 3072 && k >= 2048 && (k % 1024) == 0;
            let exp_f32 = n > 0 && n <= 3072 && k >= 1024 && (k % 4) == 0;
            let warp_align_ok = (!got_sk || ((k / 256) % 4 == 0 && k >= 2048))
                && (!got_f32 || (k % 4 == 0 && k >= 1024));
            let dominance_ok = !got_sk || got_f32;
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ni << 8) | ki) as u64,
                got_sk == exp_sk && got_f32 == exp_f32 && warp_align_ok && dominance_ok,
                "use_4w_sk_gemv and use_4w_f32_gemv match exact (n, k) boundary, warp alignment, and dominance invariants",
                || {
                    format!(
                        "n={n} k={k} sk={got_sk}/{exp_sk} f32={got_f32}/{exp_f32}"
                    )
                },
            )?;
        }
    }
    checks += 2;

    const TRUNK_SHAPES: [(&str, usize, usize, bool, bool); 9] = [
        ("router", 512, 3072, true, true),
        ("kv_a", 576, 3072, true, true),
        ("q_a", 1536, 3072, true, true),
        ("shared_gu", 1536, 3072, true, true),
        ("o_proj_4k", 3072, 4096, true, true),
        ("o_proj_16k", 3072, 16384, true, true),
        ("shared_dn", 3072, 1536, false, true),
        ("q_b", 18432, 1536, false, false),
        ("lm_head", 131072, 3072, false, false),
    ];
    for (si, &(name, n, k, exp_sk, exp_f32)) in TRUNK_SHAPES.iter().enumerate() {
        let sk = use_4w_sk_gemv(n, k);
        let f32_4w = use_4w_f32_gemv(n, k);
        for &m in &M_GRID {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let grid_sk = if sk { n } else { (n + 3) / 4 };
                let grid_f32 = if f32_4w { n } else { (n + 3) / 4 };
                let occ_ok = (!sk || grid_sk >= 68) && (!f32_4w || grid_f32 >= 68);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    1000 + (si * 32 + m) as u64,
                    sk == exp_sk
                        && f32_4w == exp_f32
                        && mc >= 1
                        && mc <= 8
                        && occ_ok
                        && grid_sk >= (n + 3) / 4
                        && grid_f32 >= (n + 3) / 4,
                    "Hy4 trunk shapes dispatch 4w vs 1w with TU102 SM occupancy >= 68 CTAs across all M chunks",
                    || {
                        format!(
                            "shape={name} m={m} mc={mc} n={n} k={k} sk={sk}/{exp_sk} f32={f32_4w}/{exp_f32} grid=({grid_sk},{grid_f32})"
                        )
                    },
                )?;
                m0 += mc;
            }
        }
    }
    checks += 2;

    for case in 0..64u64 {
        let n = if rng.chance(1, 3) {
            rng.range_usize(0, 3200)
        } else {
            rng.range_usize(1, 131_072)
        };
        let k = match case % 4 {
            0 => rng.range_usize(0, 64) * 256,
            1 => rng.range_usize(0, 24) * 1024,
            2 => rng.range_usize(0, 4096) * 4,
            _ => rng.range_usize(0, 16384),
        };
        let sk = use_4w_sk_gemv(n, k);
        let f32_4w = use_4w_f32_gemv(n, k);
        let exp_sk = (1..=3072).contains(&n) && k >= 2048 && (k % 1024) == 0;
        let exp_f32 = (1..=3072).contains(&n) && k >= 1024 && (k % 4) == 0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2000 + case,
            sk == exp_sk && f32_4w == exp_f32 && (!sk || f32_4w),
            "randomized (n, k) 4w GEMV dispatch matches exact predicate and dominance",
            || format!("n={n} k={k} sk={sk}/{exp_sk} f32={f32_4w}/{exp_f32}"),
        )?;
    }
    checks += 1;

    Ok(checks)
}

fn run_hy4_w4_c2_cross_class_vcache_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w4_c2_cross_class_vcache_spillover_dst";
    let mut rng = SimRng::new(seed ^ 0x4744_C202);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xC205_5C1A_5501;

    const SQ96_CLASSES: [usize; 3] = [3_121_152, 4_005_888, 4_890_624];
    const SQ128_CLASSES: [usize; 3] = [4_005_888, 4_890_624, 6_070_272];

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (VCACHE_CROSS_CLASS_PENALTY - 1.5).abs() < 1e-6
            && (VCACHE_HYST_WARMUP - 1.05).abs() < 1e-6
            && (VCACHE_HYST_STEADY - 1.25).abs() < 1e-6
            && VCACHE_WARMUP_STEPS == 128,
        "VCACHE_CROSS_CLASS_PENALTY == 1.5 and hysteresis constants exact",
        || {
            format!(
                "penalty={} warmup={} steady={} steps={}",
                VCACHE_CROSS_CLASS_PENALTY,
                VCACHE_HYST_WARMUP,
                VCACHE_HYST_STEADY,
                VCACHE_WARMUP_STEPS
            )
        },
    )?;
    checks += 1;

    {
        let small = SQ96_CLASSES[0];
        let mid = SQ96_CLASSES[1];
        let large = SQ96_CLASSES[2];
        let offs = vec![8192usize, 8192 + small, 8192 + small + mid];
        let caps = vec![small, mid, large];
        let make_pool = |v_small: f32, v_mid: f32, v_large: f32, steps: u64| {
            let mut vc = AdaptiveVcache::new_with_slots(3, offs.clone(), caps.clone(), 8192);
            for _ in 0..steps {
                vc.advance_step();
            }
            let mut res = vec![None; 3 * HY4_E];
            let init_scores = [v_small, v_mid, v_large];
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
                vc.seed_expert(0, eid, init_scores[s], 4);
            }
            (vc, res)
        };

        let (mut vc_exact, mut res_exact) = make_pool(8.0, 0.2, 0.1, 0);
        vc_exact.seed_expert(1, 40, 10.0, 4);
        let cmd_exact = vc_exact.try_promote_eid_with_active(
            1,
            40,
            &mut res_exact,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            cmd_exact.as_ref().is_some_and(|c| {
                c.vslot == 0 && c.evicted == Some((0, 10)) && caps[c.vslot] == small
            }),
            "exact-class qualifying victim strictly beats cheaper larger-class victim",
            || format!("cmd_exact={cmd_exact:?}"),
        )?;

        let (mut vc_gap, mut res_gap) = make_pool(20.0, 8.0, 7.0, 0);
        vc_gap.seed_expert(1, 41, 10.0, 4);
        let cmd_gap_try = vc_gap.try_promote_eid_with_active(
            1,
            41,
            &mut res_gap,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        let cmd_gap_layer = vc_gap.plan_layer_promotions_with_active(
            1,
            &[(41, 1.0)],
            &mut res_gap,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let cmd_gap_rebal = vc_gap.plan_global_rebalance(
            &mut res_gap,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            cmd_gap_try.is_none() && cmd_gap_layer.is_empty() && cmd_gap_rebal.is_empty(),
            "cross-class penalty gap (between hyst and hyst*1.5) blocks spillover across try, layer, and global rebalance",
            || {
                format!(
                    "try={cmd_gap_try:?} layer={cmd_gap_layer:?} rebal={cmd_gap_rebal:?}"
                )
            },
        )?;

        let (mut vc_spill, mut res_spill) = make_pool(20.0, 6.0, 0.5, 0);
        vc_spill.seed_expert(1, 42, 10.0, 4);
        let cmd_spill = vc_spill.try_promote_eid_with_active(
            1,
            42,
            &mut res_spill,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            cmd_spill.as_ref().is_some_and(|c| {
                c.vslot == 1
                    && c.evicted == Some((0, 11))
                    && caps[c.vslot] == mid
                    && caps[c.vslot] > small
            }),
            "cross-class spillover prefers smallest qualifying larger slot (mid over large) to limit VRAM waste",
            || format!("cmd_spill={cmd_spill:?}"),
        )?;

        let (mut vc_layer, mut res_layer) = make_pool(20.0, 6.0, 1.0, 0);
        vc_layer.seed_expert(1, 43, 10.0, 4);
        let cmds_layer = vc_layer.plan_layer_promotions_with_active(
            1,
            &[(43, 1.0)],
            &mut res_layer,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            cmds_layer.len() == 1
                && cmds_layer[0].vslot == 1
                && cmds_layer[0].evicted == Some((0, 11))
                && caps[cmds_layer[0].vslot] > small,
            "plan_layer_promotions_with_active fast-filter admits cross-class spillover above hyst*1.5",
            || format!("cmds_layer={cmds_layer:?}"),
        )?;

        let (mut vc_rebal, mut res_rebal) = make_pool(20.0, 5.5, 1.0, 0);
        vc_rebal.seed_expert(1, 44, 10.0, 4);
        let cmds_rebal = vc_rebal.plan_global_rebalance(
            &mut res_rebal,
            |_, _| Some((small, 1024, SkCode::S3K, SkCode::S4K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            cmds_rebal.len() == 1
                && cmds_rebal[0].vslot == 2
                && cmds_rebal[0].evicted == Some((0, 12))
                && caps[cmds_rebal[0].vslot] > small,
            "plan_global_rebalance spills into lowest-score qualifying larger slot above hyst*1.5",
            || format!("cmds_rebal={cmds_rebal:?}"),
        )?;

        let (mut vc_oversize, mut res_oversize) = make_pool(0.01, 0.01, 2000.0, 0);
        vc_oversize.seed_expert(1, 45, 1000.0, 8);
        let cmd_over_try = vc_oversize.try_promote_eid_with_active(
            1,
            45,
            &mut res_oversize,
            large,
            1024,
            SkCode::S6K,
            SkCode::S8K,
            None,
        );
        let cmd_over_layer = vc_oversize.plan_layer_promotions_with_active(
            1,
            &[(45, 1.0)],
            &mut res_oversize,
            |_, _| Some((large, 1024, SkCode::S6K, SkCode::S8K)),
            VPROM_MAX_PER_LAYER,
            None,
        );
        let cmd_over_rebal = vc_oversize.plan_global_rebalance(
            &mut res_oversize,
            |_, _| Some((large, 1024, SkCode::S6K, SkCode::S8K)),
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            cmd_over_try.is_none() && cmd_over_layer.is_empty() && cmd_over_rebal.is_empty(),
            "large expert never spills downward into smaller slots (slot_bytes >= expert_bytes invariant)",
            || {
                format!(
                    "try={cmd_over_try:?} layer={cmd_over_layer:?} rebal={cmd_over_rebal:?}"
                )
            },
        )?;

        let (mut vc_steady_no, mut res_steady_no) = make_pool(20.0, 6.0, 6.0, VCACHE_WARMUP_STEPS);
        vc_steady_no.seed_expert(1, 46, 10.0, 4);
        let cmd_steady_no = vc_steady_no.try_promote_eid_with_active(
            1,
            46,
            &mut res_steady_no,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        let (mut vc_steady_yes, mut res_steady_yes) = make_pool(20.0, 5.0, 6.0, VCACHE_WARMUP_STEPS);
        vc_steady_yes.seed_expert(1, 47, 10.0, 4);
        let cmd_steady_yes = vc_steady_yes.try_promote_eid_with_active(
            1,
            47,
            &mut res_steady_yes,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            cmd_steady_no.is_none()
                && cmd_steady_yes
                    .as_ref()
                    .is_some_and(|c| c.vslot == 1 && caps[c.vslot] > small),
            "steady-state cross-class penalty uses VCACHE_HYST_STEADY * 1.5 (1.875)",
            || format!("no={cmd_steady_no:?} yes={cmd_steady_yes:?}"),
        )?;

        let (mut vc_same, mut res_same) = make_pool(20.0, 0.1, 6.0, VCACHE_WARMUP_STEPS);
        vc_same.seed_expert(0, 48, 10.0, 4);
        let mut active_mask = [0u64; 8];
        hy4_active_mask_set(&mut active_mask, 11);
        let cmd_same_blocked = vc_same.try_promote_eid_with_active(
            0,
            48,
            &mut res_same,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            Some(&active_mask),
        );
        vc_same.seed_expert(0, 12, 5.5, 4);
        let cmd_same_ok = vc_same.try_promote_eid_with_active(
            0,
            48,
            &mut res_same,
            small,
            1024,
            SkCode::S3K,
            SkCode::S4K,
            Some(&active_mask),
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            cmd_same_blocked.is_none()
                && cmd_same_ok.as_ref().is_some_and(|c| {
                    c.vslot == 2 && c.evicted == Some((0, 12)) && caps[c.vslot] > small
                }),
            "same-layer cross-class spillover respects active_mask and same_hyst * 1.5 (1.725)",
            || format!("blocked={cmd_same_blocked:?} ok={cmd_same_ok:?}"),
        )?;
        checks += 4;
    }

    let classes = if (seed & 1) == 0 {
        SQ96_CLASSES
    } else {
        SQ128_CLASSES
    };
    let n_layers = 4usize;
    let mut slot_offsets = Vec::with_capacity(12);
    let mut slot_caps = Vec::with_capacity(12);
    let mut cursor = 8192usize;
    let layout: [usize; 12] = [0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];
    for &cls in &layout {
        slot_offsets.push(cursor);
        slot_caps.push(classes[cls]);
        cursor += classes[cls];
    }

    let mut exp_bytes = vec![classes[0]; n_layers * HY4_E];
    let mut exp_codes = vec![(SkCode::S3K, SkCode::S4K); n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            let cls = if eid < 64 {
                0
            } else if eid < 256 {
                1
            } else {
                2
            };
            exp_bytes[ml * HY4_E + eid] = classes[cls];
            exp_codes[ml * HY4_E + eid] = match cls {
                0 => (SkCode::S3K, SkCode::S4K),
                1 => (SkCode::S4K, SkCode::S5K),
                _ => (SkCode::S6K, SkCode::S8K),
            };
        }
    }

    let mut vc = AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    let mut resident = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let idx = ml * HY4_E + eid;
        let (gu, dn) = exp_codes[idx];
        Some((exp_bytes[idx], 1024 + (eid & 3) * 64, gu, dn))
    };

    for s in 0..12usize {
        let (ml, eid, sc) = if s < 2 {
            (0usize, s, 35.0f32)
        } else if s < 7 {
            (0usize, 64 + s, 1.0f32)
        } else {
            (0usize, 256 + s, 1.0f32)
        };
        vc.slots[s] = VcacheSlotState::Ready { ml, eid };
        resident[ml * HY4_E + eid] = Some(GpuExpertEntry {
            dev_offset: slot_offsets[s],
            dn_off: 1024,
            gu_code: exp_codes[ml * HY4_E + eid].0,
            dn_code: exp_codes[ml * HY4_E + eid].1,
            vcache_slot: s as i32,
        });
        vc.seed_expert(ml, eid, sc, 6);
    }

    let mut spillover_promotes = 0u64;
    let mut large_reclaims = 0u64;

    for i in 0..4usize {
        let eid = 10 + i;
        vc.seed_expert(1, eid, 24.0 - (i as f32) * 1.5, 4);
    }
    let spill_cmds = vc.plan_layer_promotions_with_active(
        1,
        &[(10, 1.0), (11, 1.0), (12, 1.0), (13, 1.0)],
        &mut resident,
        meta_of,
        VPROM_MAX_PER_LAYER,
        None,
    );
    for cmd in spill_cmds {
        let bsz = exp_bytes[cmd.ml * HY4_E + cmd.eid];
        if slot_caps[cmd.vslot] > bsz {
            spillover_promotes += 1;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((cmd.vslot as u64) << 16)
            ^ (cmd.eid as u64);
        vc.complete_promotion(&cmd, &mut resident);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        20,
        &vc,
        &resident,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        500.0,
    )?;

    let chaos_ticks = ticks.clamp(64, 140);
    let reclaim_tick = chaos_ticks / 2;
    for t in 0..chaos_ticks {
        vc.advance_step();
        if t == 16 && vc.step_count < VCACHE_WARMUP_STEPS {
            for _ in 0..(VCACHE_WARMUP_STEPS - vc.step_count) {
                vc.advance_step();
            }
        }

        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 4) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut resident);
            trace_hash = trace_hash
                .wrapping_mul(0x517C_C1B7_2722_0A95)
                ^ ((cmd.vslot as u64) << 8)
                ^ (cmd.eid as u64);
        }

        let ml = rng.next_usize(n_layers);
        let mut active_mask = [0u64; 8];
        let mut layer_misses: Vec<(usize, f32)> = Vec::new();
        let n_routed = 8usize;
        for r in 0..n_routed {
            let eid = if t < reclaim_tick {
                if r < 5 {
                    rng.range_usize(0, 23)
                } else if r < 7 {
                    rng.range_usize(64, 87)
                } else {
                    rng.range_usize(256, 279)
                }
            } else if r < 6 {
                rng.range_usize(256, 271)
            } else {
                rng.range_usize(0, 15)
            };
            hy4_active_mask_set(&mut active_mask, eid);
            let idx = ml * HY4_E + eid;
            let res_slot = resident[idx].map(|e| e.vcache_slot as usize);
            if t % 7 == 0 {
                vc.record_prefill_chunk_access(ml, eid, 6, res_slot);
            } else {
                vc.touch_decode_hit(ml, eid, 0.5 + rng.next_f32() * 0.5, res_slot);
            }
            if res_slot.is_none() {
                layer_misses.push((eid, 1.0));
            }
        }

        if t == reclaim_tick {
            for cmd in inflight.drain(..) {
                vc.complete_promotion(&cmd, &mut resident);
            }
            let empty_mask = [0u64; 8];
            for k in 0..8usize {
                let lg_eid = 260 + k;
                if resident[2 * HY4_E + lg_eid].is_none() && !vc.promoting_mask[2 * HY4_E + lg_eid] {
                    vc.seed_expert(2, lg_eid, 200.0, 8);
                    if let Some(cmd) = vc.try_promote_eid_with_active(
                        2,
                        lg_eid,
                        &mut resident,
                        classes[2],
                        1024,
                        SkCode::S6K,
                        SkCode::S8K,
                        Some(&empty_mask),
                    ) {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            100 + t,
                            slot_caps[cmd.vslot] >= classes[2],
                            "large expert reclamation strictly lands in large-class slot",
                            || format!("vslot={} cap={} need={}", cmd.vslot, slot_caps[cmd.vslot], classes[2]),
                        )?;
                        large_reclaims += 1;
                        inflight.push(cmd);
                        if large_reclaims >= 2 {
                            break;
                        }
                    }
                }
            }
        }

        let new_cmds = if t % 5 == 0 {
            vc.plan_global_rebalance(&mut resident, meta_of, 2)
        } else if t % 7 == 0 {
            let mut out = Vec::new();
            if let Some(&(eid, _)) = layer_misses.first() {
                let (bsz, dn_off, gu, dn) = meta_of(ml, eid).unwrap();
                if let Some(cmd) = vc.try_promote_prefill_eid_with_active(
                    ml,
                    eid,
                    &mut resident,
                    bsz,
                    dn_off,
                    gu,
                    dn,
                    Some(&active_mask),
                ) {
                    out.push(cmd);
                }
            }
            out
        } else {
            vc.plan_layer_promotions_with_active(
                ml,
                &layer_misses,
                &mut resident,
                meta_of,
                VPROM_MAX_PER_LAYER,
                Some(&active_mask),
            )
        };

        for cmd in new_cmds {
            let bsz = exp_bytes[cmd.ml * HY4_E + cmd.eid];
            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + t,
                slot_caps[cmd.vslot] >= bsz && cmd.dev_offset == slot_offsets[cmd.vslot],
                "every promotion command preserves slot_bytes >= expert_bytes and exact dev_offset",
                || format!("vslot={} cap={} bsz={}", cmd.vslot, slot_caps[cmd.vslot], bsz),
            )?;
            if t % 5 != 0 {
                if let Some((eml, eeid)) = cmd.evicted {
                    if eml == ml {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            100 + t,
                            !hy4_active_mask_has(&active_mask, eeid),
                            "active same-layer expert is never evicted during cross-class spillover",
                            || format!("t={t} ml={ml} evicted_active={eeid}"),
                        )?;
                    }
                }
            }
            if slot_caps[cmd.vslot] > bsz {
                spillover_promotes += 1;
            }
            if bsz == classes[2] {
                large_reclaims += 1;
            }
            trace_hash = trace_hash
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ ((cmd.vslot as u64) << 20)
                ^ ((cmd.ml as u64) << 12)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }

        audit_hy4_vcache_state(
            scenario,
            seed,
            100 + t,
            &vc,
            &resident,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            500.0,
        )?;
    }

    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut resident);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &resident,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        500.0,
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1000,
        spillover_promotes >= 3 && large_reclaims >= 1 && vc.step_count >= VCACHE_WARMUP_STEPS,
        "guaranteed cross-class spillover, large-slot reclamation, and warmup-to-steady transition occurred",
        || {
            format!(
                "spillover={spillover_promotes} large_reclaims={large_reclaims} steps={}",
                vc.step_count
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ spillover_promotes
        ^ (large_reclaims << 16)
        ^ vc.promotes_total;
    checks += 4;

    Ok((checks, trace_hash))
}

fn run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w5_c7_knapsack_floor_and_layer_norm_dst";
    let mut rng = SimRng::new(seed ^ 0x4745_00C7);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x4859_3457_3543_3701;

    const MOE_LAYERS: usize = 32;
    const CANDS_PER_LAYER: usize = 32;
    const BODY_CLASSES: [usize; 4] = [
        2_964 * 1024,
        3_870 * 1024,
        4_776 * 1024,
        5_928 * 1024,
    ];

    let mut candidates: Vec<(usize, usize, usize, u64)> =
        Vec::with_capacity(MOE_LAYERS * CANDS_PER_LAYER);
    let mut counts = vec![0u64; MOE_LAYERS * HY4_E];
    for ml in 0..MOE_LAYERS {
        let layer_scale: u64 = if ml < 16 { 10 } else { 1 };
        for eid in 0..CANDS_PER_LAYER {
            let cls = (ml + eid) % BODY_CLASSES.len();
            let body_bytes = BODY_CLASSES[cls];
            let base_c: u64 = match cls {
                3 => 900 + rng.range_usize(0, 350) as u64,
                2 => 800 + rng.range_usize(0, 300) as u64,
                1 => 620 + rng.range_usize(0, 220) as u64,
                _ => 560 + rng.range_usize(0, 180) as u64,
            };
            let c = if ml == 0 && (eid == 0 || eid == 1) {
                12_000
            } else {
                base_c * layer_scale
            };
            counts[ml * HY4_E + eid] = c;
            candidates.push((ml, eid, body_bytes, c));
        }
    }

    let mut ranked_c7: Vec<(u64, usize, usize, usize)> = candidates
        .iter()
        .map(|&(ml, eid, body_bytes, c)| (c, body_bytes, ml, eid))
        .collect();
    ranked_c7.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    for w in ranked_c7.windows(2) {
        let a = w[0];
        let b = w[1];
        let ord_ok = a.0 > b.0
            || (a.0 == b.0 && a.1 < b.1)
            || (a.0 == b.0 && a.1 == b.1 && (a.2, a.3) < (b.2, b.3));
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            ord_ok,
            "Wave-5 C7 raw count ranking enforces strict (count desc, body_bytes asc, ml asc, eid asc)",
            || format!("a={a:?} b={b:?}"),
        )?;
    }
    let tie_pos_0 = ranked_c7
        .iter()
        .position(|&(_, _, ml, eid)| ml == 0 && eid == 0)
        .unwrap();
    let tie_pos_1 = ranked_c7
        .iter()
        .position(|&(_, _, ml, eid)| ml == 0 && eid == 1)
        .unwrap();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        tie_pos_0 < tie_pos_1,
        "equal-count tie breaks toward smaller body_bytes first (2964 KiB before 3870 KiB)",
        || format!("pos0={tie_pos_0} pos1={tie_pos_1}"),
    )?;

    let mut ranked_density: Vec<(f64, u64, usize, usize, usize)> = candidates
        .iter()
        .map(|&(ml, eid, body_bytes, c)| {
            let dens = (c as f64) / (body_bytes.max(1) as f64);
            (dens, c, body_bytes, ml, eid)
        })
        .collect();
    ranked_density.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    let total_budget = 1400usize * 1024 * 1024;
    let vcache_frac = 0.74f32;
    let static_budget = ((total_budget as f64) * (1.0 - vcache_frac as f64)) as usize;

    let mut used_c7 = 0usize;
    let mut saved_ddr4_c7 = 0u128;
    let mut large_selected_c7 = 0usize;
    let mut is_static = vec![false; MOE_LAYERS * HY4_E];
    let mut static_spans: Vec<(usize, usize)> = Vec::new();
    for &(c, body_bytes, ml, eid) in &ranked_c7 {
        let aligned = (used_c7 + 255) & !255;
        if aligned + body_bytes <= static_budget {
            is_static[ml * HY4_E + eid] = true;
            static_spans.push((aligned, aligned + body_bytes));
            used_c7 = aligned + body_bytes;
            saved_ddr4_c7 += (c as u128) * (body_bytes as u128);
            if body_bytes >= 4_776 * 1024 {
                large_selected_c7 += 1;
            }
        }
    }

    let mut used_dens = 0usize;
    let mut saved_ddr4_dens = 0u128;
    for &(_, c, body_bytes, _, _) in &ranked_density {
        let aligned = (used_dens + 255) & !255;
        if aligned + body_bytes <= static_budget {
            used_dens = aligned + body_bytes;
            saved_ddr4_dens += (c as u128) * (body_bytes as u128);
        }
    }

    let mut prev_end = 0usize;
    let mut spans_ok = used_c7 <= static_budget;
    for &(st, en) in &static_spans {
        if !st.is_multiple_of(256) || st < prev_end || en <= st || en > static_budget {
            spans_ok = false;
        }
        prev_end = en;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        spans_ok
            && saved_ddr4_c7 > saved_ddr4_dens
            && large_selected_c7 >= 8,
        "DDR4-optimal raw count knapsack saves strictly more DDR4 bytes than 1/body_bytes density and avoids penalizing 4776/5928 KiB experts",
        || {
            format!(
                "spans_ok={spans_ok} saved_c7={saved_ddr4_c7} saved_dens={saved_ddr4_dens} large_c7={large_selected_c7}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (saved_ddr4_c7 as u64)
        ^ ((large_selected_c7 as u64) << 12);
    checks += 3;

    let vcache_base = align4k(used_c7);
    let vcache_budget = total_budget - vcache_base;
    let mut class_weights_bw: BTreeMap<usize, f64> = BTreeMap::new();
    let mut class_weights_cnt: BTreeMap<usize, f64> = BTreeMap::new();
    let mut total_w_bw = 0.0f64;
    let mut total_w_cnt = 0.0f64;
    for &(c, body_bytes, ml, eid) in &ranked_c7 {
        let idx = ml * HY4_E + eid;
        if is_static[idx] {
            continue;
        }
        let cap = align4k(body_bytes);
        let w_bw = (c.max(1) as f64) * (cap as f64);
        let w_cnt = c.max(1) as f64;
        *class_weights_bw.entry(cap).or_insert(0.0) += w_bw;
        *class_weights_cnt.entry(cap).or_insert(0.0) += w_cnt;
        total_w_bw += w_bw;
        total_w_cnt += w_cnt;
    }

    let largest_cap = align4k(5_928 * 1024);
    let floor_large_bw = (((vcache_budget as f64)
        * 0.15
        * (class_weights_bw[&largest_cap] / total_w_bw)) as usize
        / largest_cap)
        .max(1);
    let floor_large_cnt = (((vcache_budget as f64)
        * 0.15
        * (class_weights_cnt[&largest_cap] / total_w_cnt)) as usize
        / largest_cap)
        .max(1);

    let mut is_vcache = vec![false; MOE_LAYERS * HY4_E];
    let mut vcache_plan: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut cursor = vcache_base;
    let mut per_class_taken: BTreeMap<usize, usize> = BTreeMap::new();
    for (&cap, &cw) in &class_weights_bw {
        let floor_bytes = ((vcache_budget as f64) * 0.15 * (cw / total_w_bw)) as usize;
        let floor_slots = (floor_bytes / cap).max(1);
        let mut taken = 0usize;
        for &(_, body_bytes, ml, eid) in &ranked_c7 {
            if taken >= floor_slots || cursor + cap > total_budget {
                break;
            }
            let idx = ml * HY4_E + eid;
            if is_static[idx] || is_vcache[idx] || align4k(body_bytes) != cap {
                continue;
            }
            vcache_plan.push((ml, eid, cursor, cap));
            is_vcache[idx] = true;
            cursor += cap;
            taken += 1;
        }
        per_class_taken.insert(cap, taken);
    }
    for &(_, body_bytes, ml, eid) in &ranked_c7 {
        let idx = ml * HY4_E + eid;
        if is_static[idx] || is_vcache[idx] {
            continue;
        }
        let cap = align4k(body_bytes);
        if cursor + cap <= total_budget {
            vcache_plan.push((ml, eid, cursor, cap));
            is_vcache[idx] = true;
            cursor += cap;
        }
    }

    let mut prev_vc_end = vcache_base;
    let mut vc_layout_ok = cursor <= total_budget && !vcache_plan.is_empty();
    let mut seen_vc = BTreeSet::new();
    for &(ml, eid, off, cap) in &vcache_plan {
        let idx = ml * HY4_E + eid;
        if !off.is_multiple_of(4096)
            || !cap.is_multiple_of(4096)
            || off != prev_vc_end
            || off + cap > total_budget
            || is_static[idx]
            || !seen_vc.insert((ml, eid))
        {
            vc_layout_ok = false;
        }
        prev_vc_end = off + cap;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        vc_layout_ok
            && floor_large_bw > floor_large_cnt
            && class_weights_bw
                .keys()
                .all(|cap| per_class_taken.get(cap).copied().unwrap_or(0) >= 1),
        "byte-weighted c*cap size-class floor grants strictly more 5928 KiB slots than count-only floor with 4K-aligned disjoint layout",
        || {
            format!(
                "layout={vc_layout_ok} large_bw={floor_large_bw} large_cnt={floor_large_cnt} taken={per_class_taken:?}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ ((floor_large_bw as u64) << 16)
        ^ (vcache_plan.len() as u64);
    checks += 2;

    const SLOTS_PER_LAYER: usize = 4;
    const N_SLOTS: usize = MOE_LAYERS * SLOTS_PER_LAYER;
    let slot_cap = align4k(2_964 * 1024);
    let slot_offsets: Vec<usize> = (0..N_SLOTS).map(|s| s * slot_cap).collect();
    let slot_caps = vec![slot_cap; N_SLOTS];
    let exp_bytes = vec![slot_cap; MOE_LAYERS * HY4_E];

    let mut layer_max = [1.0f32; MOE_LAYERS];
    for (ml, lm) in layer_max.iter_mut().enumerate() {
        let start = ml * HY4_E;
        let end = start + HY4_E;
        *lm = counts[start..end].iter().copied().max().unwrap_or(1).max(1) as f32;
    }
    let global_max = counts.iter().copied().max().unwrap_or(1).max(1) as f32;

    let mut vc_c7 = AdaptiveVcache::new_with_slots(
        MOE_LAYERS,
        slot_offsets.clone(),
        slot_caps.clone(),
        0,
    );
    vc_c7.decay = 0.985;
    let mut vc_old = AdaptiveVcache::new_with_slots(
        MOE_LAYERS,
        slot_offsets.clone(),
        slot_caps.clone(),
        0,
    );
    vc_old.decay = 0.985;

    let mut res_c7: Vec<Option<GpuExpertEntry>> = vec![None; MOE_LAYERS * HY4_E];
    let mut res_old: Vec<Option<GpuExpertEntry>> = vec![None; MOE_LAYERS * HY4_E];

    for ml in 0..MOE_LAYERS {
        let mut layer_eids: Vec<(u64, usize)> = (0..CANDS_PER_LAYER)
            .map(|e| (counts[ml * HY4_E + e], e))
            .collect();
        layer_eids.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (k, &(cnt, eid)) in layer_eids.iter().take(SLOTS_PER_LAYER).enumerate() {
            let slot = ml * SLOTS_PER_LAYER + k;
            let entry = GpuExpertEntry {
                dev_offset: slot_offsets[slot],
                dn_off: 1024,
                gu_code: SkCode::S4K,
                dn_code: SkCode::S5K,
                vcache_slot: slot as i32,
            };
            res_c7[ml * HY4_E + eid] = Some(entry);
            res_old[ml * HY4_E + eid] = Some(entry);
            vc_c7.slots[slot] = VcacheSlotState::Ready { ml, eid };
            vc_old.slots[slot] = VcacheSlotState::Ready { ml, eid };

            let norm_layer = (cnt as f32) / layer_max[ml];
            let norm_global = (cnt as f32) / global_max;
            vc_c7.seed_expert(ml, eid, 0.35 + 0.65 * norm_layer, 1);
            vc_old.seed_expert(ml, eid, 1.0 + 3.0 * norm_global, 2);
        }
    }

    let mut early_sum_c7 = 0.0f64;
    let mut late_sum_c7 = 0.0f64;
    let mut late_max_old = 0.0f32;
    let mut early_max_old = 0.0f32;
    for ml in 0..MOE_LAYERS {
        let mut layer_top_c7 = 0.0f32;
        for k in 0..SLOTS_PER_LAYER {
            let slot = ml * SLOTS_PER_LAYER + k;
            if let VcacheSlotState::Ready { eid, .. } = vc_c7.slots[slot] {
                let sc_c7 = vc_c7.score(ml, eid);
                let sc_old = vc_old.score(ml, eid);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    10 + ml as u64,
                    (0.35 - 1e-5..=1.0 + 1e-5).contains(&sc_c7),
                    "per-layer normalized C7 vcache seed stays in [0.35, 1.0]",
                    || format!("ml={ml} eid={eid} sc={sc_c7}"),
                )?;
                layer_top_c7 = layer_top_c7.max(sc_c7);
                if ml < 16 {
                    early_sum_c7 += sc_c7 as f64;
                    early_max_old = early_max_old.max(sc_old);
                } else {
                    late_sum_c7 += sc_c7 as f64;
                    late_max_old = late_max_old.max(sc_old);
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + ml as u64,
            (layer_top_c7 - 1.0).abs() < 1e-5,
            "every layer L0..L31 normalizes its peak resident seed to exact 1.0",
            || format!("ml={ml} top_c7={layer_top_c7}"),
        )?;
    }
    let mut vc_probe = AdaptiveVcache::new_with_slots(2, vec![0], vec![slot_cap], 0);
    let mut res_probe: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_probe.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 0 };
    res_probe[0] = Some(GpuExpertEntry {
        dev_offset: 0,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S5K,
        vcache_slot: 0,
    });
    vc_probe.seed_expert(0, 0, 0.35, 1);
    vc_probe.seed_expert(1, 5, 10.0, 1);
    let blocked_init1 = vc_probe.try_promote_eid(
        1,
        5,
        &mut res_probe,
        slot_cap,
        1024,
        SkCode::S4K,
        SkCode::S5K,
    );
    vc_probe.record_access(1, 5, 0.5);
    let admitted_after_hit = vc_probe.try_promote_eid(
        1,
        5,
        &mut res_probe,
        slot_cap,
        1024,
        SkCode::S4K,
        SkCode::S5K,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        blocked_init1.is_none() && admitted_after_hit.is_some(),
        "seed_expert with init_hits==1 gates admission below VCACHE_ADMIT_MIN_HITS=2 until one live hit arrives",
        || format!("init1_none={} after_hit_some={}", blocked_init1.is_none(), admitted_after_hit.is_some()),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        ((early_sum_c7 - late_sum_c7).abs() / early_sum_c7.max(1.0)) < 0.15
            && early_max_old >= 3.9
            && late_max_old < 1.5,
        "per-layer C7 seeding equalizes L0..15 vs L16..31 while legacy global-max crushes L16..31",
        || {
            format!(
                "early_c7={early_sum_c7:.2} late_c7={late_sum_c7:.2} old_max=({early_max_old:.2},{late_max_old:.2})"
            )
        },
    )?;
    checks += 2;

    let meta_of = |_ml: usize, _eid: usize| Some((slot_cap, 1024usize, SkCode::S4K, SkCode::S5K));
    let sim_ticks = ticks.clamp(24, 48);
    let mut c7_promotes = 0u64;
    let mut early_late_res_c7 = 0usize;
    let mut early_late_res_old = 0usize;
    let mut early_starved_c7 = 0usize;
    for t in 0..sim_ticks {
        vc_c7.advance_step();
        vc_old.advance_step();
        let cold_shift_phase = t < 6;
        for ml in 0..MOE_LAYERS {
            let mut active = [0u64; 8];
            let mut misses_c7: Vec<(usize, f32)> = Vec::new();
            let mut misses_old: Vec<(usize, f32)> = Vec::new();
            let hot_new = 40 + ((ml + (t as usize / 8)) % 6);
            for r in 0..4usize {
                let eid = if cold_shift_phase {
                    40 + (r % 2)
                } else if r == 0 {
                    hot_new
                } else if r == 1 {
                    (ml + r + (t as usize)) % 8
                } else {
                    40 + rng.next_usize(12)
                };
                hy4_active_mask_set(&mut active, eid);
                let idx = ml * HY4_E + eid;
                let s_c7 = res_c7[idx].map(|e| e.vcache_slot as usize);
                let s_old = res_old[idx].map(|e| e.vcache_slot as usize);
                let rw = 0.35 + 0.15 * (r as f32);
                vc_c7.touch_decode_hit(ml, eid, rw, s_c7);
                vc_old.touch_decode_hit(ml, eid, rw, s_old);
                if s_c7.is_none() {
                    misses_c7.push((eid, rw));
                }
                if s_old.is_none() {
                    misses_old.push((eid, rw));
                }
            }
            if ml < 16 || (!cold_shift_phase && t % 2 == 0) {
                let cmds_c7 = vc_c7.plan_layer_promotions_with_active(
                    ml,
                    &misses_c7,
                    &mut res_c7,
                    meta_of,
                    2,
                    Some(&active),
                );
                for cmd in &cmds_c7 {
                    vc_c7.complete_promotion(cmd, &mut res_c7);
                    c7_promotes += 1;
                    trace_hash = trace_hash
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        ^ ((cmd.ml as u64) << 12)
                        ^ (cmd.eid as u64);
                }
                let cmds_old = vc_old.plan_layer_promotions_with_active(
                    ml,
                    &misses_old,
                    &mut res_old,
                    meta_of,
                    2,
                    Some(&active),
                );
                for cmd in &cmds_old {
                    vc_old.complete_promotion(cmd, &mut res_old);
                }
            }
        }
        if t == 3 {
            let mut pl_c7 = [0usize; MOE_LAYERS];
            let mut pl_old = [0usize; MOE_LAYERS];
            for st in &vc_c7.slots {
                if let VcacheSlotState::Ready { ml, .. } = *st {
                    pl_c7[ml] += 1;
                }
            }
            for st in &vc_old.slots {
                if let VcacheSlotState::Ready { ml, .. } = *st {
                    pl_old[ml] += 1;
                }
            }
            early_late_res_c7 = pl_c7[16..32].iter().sum();
            early_late_res_old = pl_old[16..32].iter().sum();
            early_starved_c7 = pl_c7[16..32].iter().filter(|&&c| c == 0).count();
        }
        if t % 8 == 7 {
            let reb_c7 = vc_c7.plan_global_rebalance(&mut res_c7, meta_of, 4);
            for cmd in &reb_c7 {
                vc_c7.complete_promotion(cmd, &mut res_c7);
                c7_promotes += 1;
            }
            let reb_old = vc_old.plan_global_rebalance(&mut res_old, meta_of, 4);
            for cmd in &reb_old {
                vc_old.complete_promotion(cmd, &mut res_old);
            }
        }
        if t % 8 == 0 || t + 1 == sim_ticks {
            audit_hy4_vcache_state(
                scenario,
                seed,
                100 + t,
                &vc_c7,
                &res_c7,
                &slot_offsets,
                &slot_caps,
                &exp_bytes,
                250.0,
            )?;
        }
    }

    let mut per_layer_c7 = [0usize; MOE_LAYERS];
    for st in &vc_c7.slots {
        if let VcacheSlotState::Ready { ml, .. } = *st {
            per_layer_c7[ml] += 1;
        }
    }
    let late_res_c7: usize = per_layer_c7[16..32].iter().sum();
    let starved_late_c7 = per_layer_c7[16..32].iter().filter(|&&c| c == 0).count();
    check_invariant(
        SUITE,
        scenario,
        seed,
        200,
        early_starved_c7 == 0
            && early_late_res_c7 > early_late_res_old
            && starved_late_c7 == 0
            && late_res_c7 >= 36
            && c7_promotes >= 16,
        "per-layer normalized C7 seeding prevents cold-start and steady L16..31 starvation while adapting quickly to live decode misses",
        || {
            format!(
                "early_starved={early_starved_c7} early_late=({early_late_res_c7},{early_late_res_old}) steady_starved={starved_late_c7} steady_late={late_res_c7} promotes={c7_promotes}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ ((late_res_c7 as u64) << 16)
        ^ c7_promotes;
    checks += 2;

    Ok((checks, trace_hash))
}

fn run_hy4_w5_c7_fast_moe_schedule_and_prefill_diff(
    seed: u64,
    exhaustive: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w5_c7_fast_moe_schedule_and_prefill_diff";
    let mut rng = SimRng::new(seed ^ 0x4745_FA57);
    let mut checks = 0u64;

    let pool8 = FastMoePool::new(8);
    let pool4 = FastMoePool::new(4);
    let ref_pool = MoePool::new(4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        pool8.n_threads() == 8 && pool4.n_threads() == 4,
        "FastMoePool instantiates 8-thread ((12,2) threshold) and 4-thread ((6,4) control) pools",
        || format!("p8={} p4={}", pool8.n_threads(), pool4.n_threads()),
    )?;
    checks += 1;

    let all_combos: [(SkCode, SkCode); 6] = [
        (SkCode::S2K, SkCode::S3K),
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];
    let selected: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
        all_combos.iter().copied().enumerate().collect()
    } else {
        let ci = (seed as usize) % all_combos.len();
        vec![(ci, all_combos[ci])]
    };

    const POP: usize = 16;
    for (ci, (gu, dn)) in selected {
        let arena = Hy4ExpertArena::from_synthetic_limit(
            1,
            POP,
            gu,
            dn,
            seed ^ (0x57C7_1000 + ci as u64),
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ci as u64, "from_synthetic_limit", e)
        })?;

        let nact_cases: [(&str, usize, &[usize]); 5] = [
            ("nact5_m1", 1, &[1, 1, 1, 1, 1]),
            ("nact6_m2", 2, &[2, 2, 1, 1, 1, 1]),
            ("nact11_m2", 2, &[2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            ("nact12_m2", 2, &[2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            ("nact13_m4", 4, &[4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]),
        ];

        for (case_idx, &(label, m, counts)) in nact_cases.iter().enumerate() {
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.15)).collect();
            let (eids, ew) = build_decode_routing_for_counts(m, counts, POP, ci + case_idx);
            let hi_list: &[bool] = if case_idx == 3 || case_idx == 4 {
                &[true, false]
            } else {
                &[true]
            };
            for &hi in hi_list {
                let tol_ref = if hi { 1e-4 } else { 5e-4 };
                let mut out8a = vec![0.0f32; m * HY4_D];
                let mut out8b = vec![0.0f32; m * HY4_D];
                let mut out4 = vec![0.0f32; m * HY4_D];
                let mut out_ref = vec![0.0f32; m * HY4_D];
                pool8.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out8a, hi, 2);
                pool8.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out8b, hi, 2);
                pool4.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out4, hi, 2);
                ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref, hi, 2);

                let diff_ref = rel_l2_f32(&out8a, &out_ref);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (10 + case_idx) as u64,
                    out8a.iter().all(|v| v.is_finite())
                        && out8a
                            .iter()
                            .zip(&out8b)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                        && out8a
                            .iter()
                            .zip(&out4)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                        && diff_ref <= tol_ref,
                    "Wave-5 C7 nact<=12 && n_threads>=8 (12,2) schedule matches (6,4) bit-exact and MoePool within tol",
                    || {
                        format!(
                            "{label} {gu:?}/{dn:?} m={m} nact={} hi={hi} rel_l2={diff_ref:.3e}",
                            counts.len()
                        )
                    },
                )?;

                if hi && case_idx == 3 && (ci == 0 || !exhaustive) {
                    let mut oracle = vec![0.0f32; m * HY4_D];
                    for t in 0..m {
                        for s in 0..HY4_TOPK {
                            let e = eids[t * HY4_TOPK + s];
                            if e >= 0 {
                                let (meta, body) = arena.expert(0, e as usize).unwrap();
                                let y = expert_forward_f64_oracle(
                                    body,
                                    meta,
                                    &z[t * HY4_D..(t + 1) * HY4_D],
                                );
                                for d in 0..HY4_D {
                                    oracle[t * HY4_D + d] += ew[t * HY4_TOPK + s] * y[d];
                                }
                            }
                        }
                    }
                    let diff_oracle = rel_l2_f32(&out8a, &oracle);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        25,
                        diff_oracle <= 1e-3,
                        "exact nact=12 n_threads=8 (12,2) decode schedule matches independent f64 oracle within 1e-3",
                        || format!("{gu:?}/{dn:?} rel_l2={diff_oracle:.3e}"),
                    )?;
                }
            }
            checks += 1;
        }

        let m_big = 1032usize;
        let z_big: Vec<f32> = (0..m_big * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
        let z_big_f16: Vec<u16> = z_big.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
        let mut eids_big = vec![-1i32; m_big * HY4_TOPK];
        let mut ew_big = vec![0.0f32; m_big * HY4_TOPK];
        let mut routed_toks: BTreeSet<usize> = BTreeSet::new();

        let hot_toks: [usize; 16] = [
            0, 1024, 1, 1025, 2, 1026, 3, 1027, 127, 255, 511, 639, 767, 1023, 1030, 1031,
        ];
        let mut tok_load = [0usize; 16];
        for e in 0..POP {
            let cnt = (e % 12) + 1;
            let mut order: Vec<usize> = (0..hot_toks.len()).collect();
            order.sort_by_key(|&hi_idx| (tok_load[hi_idx], (hi_idx + e) % hot_toks.len()));
            for (j, &hi_idx) in order.iter().take(cnt).enumerate() {
                let tok = hot_toks[hi_idx];
                let s = tok_load[hi_idx];
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    40,
                    s < HY4_TOPK,
                    "m=1032 fused prefill routing fits within HY4_TOPK per token across nact=16",
                    || format!("e={e} j={j} tok={tok} s={s}"),
                )?;
                let pos = tok * HY4_TOPK + s;
                eids_big[pos] = e as i32;
                ew_big[pos] = 0.11 + 0.025 * ((e + j) % 7) as f32;
                tok_load[hi_idx] = s + 1;
                routed_toks.insert(tok);
            }
        }

        for &hi in &[false, true] {
            let tol_ref = if hi { 1e-4 } else { 5e-4 };
            let mut out_p8 = vec![0.0f32; m_big * HY4_D];
            let mut out_p4 = vec![0.0f32; m_big * HY4_D];
            let mut out_ref = vec![0.0f32; m_big * HY4_D];
            pool8.forward_layer_f32(&arena, 0, m_big, &z_big, &eids_big, &ew_big, &mut out_p8, hi, 2);
            pool4.forward_layer_f32(&arena, 0, m_big, &z_big, &eids_big, &ew_big, &mut out_p4, hi, 2);
            ref_pool.forward_layer(&arena, 0, m_big, &z_big, &eids_big, &ew_big, &mut out_ref, hi, 2);

            for t in 0..m_big {
                let row8 = &out_p8[t * HY4_D..(t + 1) * HY4_D];
                let row4 = &out_p4[t * HY4_D..(t + 1) * HY4_D];
                let row_ref = &out_ref[t * HY4_D..(t + 1) * HY4_D];
                if !routed_toks.contains(&t) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        50 + t as u64,
                        row8.iter().all(|&v| v == 0.0) && row4.iter().all(|&v| v == 0.0),
                        "unrouted tokens stay exact 0.0 across batched dn_chunk=256 and TOK_LOCK_BUCKETS=1024",
                        || format!("tok={t} hi={hi} {gu:?}/{dn:?}"),
                    )?;
                } else {
                    for sb in 0..(HY4_D / 256) {
                        let lo = sb * 256;
                        let hi_off = lo + 256;
                        let d_sb = rel_l2_f32(&row8[lo..hi_off], &row_ref[lo..hi_off]);
                        let d_48 = rel_l2_f32(&row8[lo..hi_off], &row4[lo..hi_off]);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            60 + sb as u64,
                            row8[lo..hi_off].iter().all(|v| v.is_finite())
                                && d_sb <= tol_ref
                                && d_48 <= 1e-5,
                            "rows_unpacked_many L1D outer-b4 + dn_chunk=256 + TOK_LOCK_BUCKETS=1024 matches MoePool across all 6 chunks",
                            || {
                                format!(
                                    "{gu:?}/{dn:?} hi={hi} tok={t} sb={sb} d_ref={d_sb:.3e} d_48={d_48:.3e}"
                                )
                            },
                        )?;
                    }
                }
            }

            if !hi {
                let mut out_f16 = vec![0.0f32; m_big * HY4_D];
                pool8.forward_layer_f16(
                    &arena,
                    0,
                    m_big,
                    &z_big_f16,
                    &eids_big,
                    &ew_big,
                    &mut out_f16,
                    false,
                    2,
                );
                let diff_f16 = rel_l2_f32(&out_f16, &out_ref);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    70,
                    out_f16.iter().all(|v| v.is_finite()) && diff_f16 <= 1.5e-2,
                    "forward_layer_f16 fused prefill m=1032 matches reference MoePool across colliding lock buckets",
                    || format!("{gu:?}/{dn:?} rel_l2={diff_f16:.3e}"),
                )?;
            } else if ci == 0 || !exhaustive {
                for &check_tok in &[0usize, 1024] {
                    let mut oracle_tok = vec![0.0f32; HY4_D];
                    for s in 0..HY4_TOPK {
                        let e = eids_big[check_tok * HY4_TOPK + s];
                        if e >= 0 {
                            let (meta, body) = arena.expert(0, e as usize).unwrap();
                            let y = expert_forward_f64_oracle(
                                body,
                                meta,
                                &z_big[check_tok * HY4_D..(check_tok + 1) * HY4_D],
                            );
                            for d in 0..HY4_D {
                                oracle_tok[d] += ew_big[check_tok * HY4_TOPK + s] * y[d];
                            }
                        }
                    }
                    let got_tok = &out_p8[check_tok * HY4_D..(check_tok + 1) * HY4_D];
                    let diff_o = rel_l2_f32(got_tok, &oracle_tok);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        75 + check_tok as u64,
                        diff_o <= 1e-3,
                        "colliding TOK_LOCK_BUCKETS=1024 tokens (0 and 1024) match independent f64 oracle within 1e-3",
                        || format!("{gu:?}/{dn:?} tok={check_tok} rel_l2={diff_o:.3e}"),
                    )?;
                }
            }
            checks += 2;
        }
    }

    let odd_codes = [SkCode::S1_5, SkCode::S2K, SkCode::S5K, SkCode::S8K];
    let max_m = 7usize;
    let mut acts_lo = vec![ActRow::default(); max_m];
    let mut acts_hi = vec![ActRow::default(); max_m];
    let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    for t in 0..max_m {
        let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(1.4)).collect();
        quantize_act_row(&x, false, &mut acts_lo[t]);
        quantize_act_row(&x, true, &mut acts_hi[t]);
        quantize_q8_1_g64(&x, &mut q1s[t]);
        residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
    }
    for &code in &odd_codes {
        let row_b = 6 * code.superblock_bytes();
        let nrows = 8usize;
        let mut w = Vec::with_capacity(nrows * row_b);
        for _ in 0..nrows {
            w.extend_from_slice(&make_random_sk_row_hy4(code, 6, &mut rng));
        }
        for &m in &[3usize, 5, 7] {
            let ptrs_lo: Vec<*const ActRow> = (0..m).map(|t| &acts_lo[t] as *const ActRow).collect();
            let ptrs_hi: Vec<*const ActRow> = (0..m).map(|t| &acts_hi[t] as *const ActRow).collect();
            let mut out_lo = vec![0.0f32; m * nrows];
            let mut out_hi = vec![0.0f32; m * nrows];
            rows_gemm_dispatch(code, &w, nrows, &ptrs_lo, &mut out_lo, false, 2);
            rows_gemm_dispatch(code, &w, nrows, &ptrs_hi, &mut out_hi, true, 2);
            for t in 0..m {
                for r in 0..nrows {
                    let row = &w[r * row_b..(r + 1) * row_b];
                    let ref_lo = dot_sk_q8_1_row_scalar(row, code, &q1s[t], None);
                    let ref_hi = dot_sk_q8_1_row_scalar(row, code, &q1s[t], Some(&q2s[t]));
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        (90 + m) as u64,
                        &format!("w5 dpbusd4 tree {code:?} m={m} lo"),
                        out_lo[t * nrows + r] as f64,
                        ref_lo as f64,
                        1e-3,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        (90 + m) as u64,
                        &format!("w5 dpbusd4 tree {code:?} m={m} hi"),
                        out_hi[t * nrows + r] as f64,
                        ref_hi as f64,
                        1e-3,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 1;
    }

    Ok(checks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4SkGemvKernel {
    W1,
    R2,
    R4,
    W4,
    W4R2,
    W4R4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hy4F32GemvKernel {
    W1,
    W4,
    W4R2,
}

fn oracle_hy4_sk_gemv_dispatch(mc: usize, n: usize, k: usize) -> (Hy4SkGemvKernel, u32, usize) {
    let use_4w = use_4w_sk_gemv(n, k);
    if use_4w {
        if mc >= 2 && n >= 2048 && (n & 3) == 0 {
            (Hy4SkGemvKernel::W4R4, (n / 4) as u32, 4)
        } else if mc >= 2 && n >= 512 && (n & 1) == 0 {
            (Hy4SkGemvKernel::W4R2, (n / 2) as u32, 2)
        } else {
            (Hy4SkGemvKernel::W4, n as u32, 1)
        }
    } else if mc >= 2 && n >= 8192 && (n & 15) == 0 {
        (Hy4SkGemvKernel::R4, (n / 16) as u32, 16)
    } else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0 {
        (Hy4SkGemvKernel::R2, (n / 8) as u32, 8)
    } else {
        (Hy4SkGemvKernel::W1, ((n + 3) / 4) as u32, 4)
    }
}

fn oracle_hy4_f32_gemv_dispatch(mc: usize, n: usize, k: usize) -> (Hy4F32GemvKernel, u32, usize) {
    let use_4w = use_4w_f32_gemv(n, k);
    if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0 {
        (Hy4F32GemvKernel::W4R2, (n / 2) as u32, 2)
    } else if use_4w {
        (Hy4F32GemvKernel::W4, n as u32, 1)
    } else {
        (Hy4F32GemvKernel::W1, ((n + 3) / 4) as u32, 4)
    }
}

fn run_hy4_w6_c4_multirow_gemv_and_launch_geometry_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w6_c4_multirow_gemv_and_launch_geometry_diff";
    let mut rng = SimRng::new(seed ^ 0x4746_C403);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        HC_PRE_SPLITS == 12
            && MAX_LOGIT_ROWS == 16
            && PREFILL_D2D_MAX_SWAPS_PER_LAYER == 20
            && DFLY_NH == 32,
        "Hy4 C4 constants pin HC_PRE_SPLITS=12, MAX_LOGIT_ROWS=16, PREFILL_D2D_MAX_SWAPS_PER_LAYER=20, DFLY_NH=32",
        || {
            format!(
                "splits={HC_PRE_SPLITS} max_logit={MAX_LOGIT_ROWS} d2d={PREFILL_D2D_MAX_SWAPS_PER_LAYER} dfly_nh={DFLY_NH}"
            )
        },
    )?;
    checks += 1;

    if exhaustive {
        let prefill_src = include_str!("../../ti-hy4/src/gpu_runtime/prefill.rs");
        let decode_src = include_str!("../../ti-hy4/src/gpu_runtime/decode.rs");
        let ptx_src = include_str!("../../ti-hy4/src/gpu_runtime/ptx.rs");
        let sk_cu = include_str!("../../ti-cuda/kernels/sm75_sk_gemv.cu");
        let ops_cu = include_str!("../../ti-cuda/kernels/sm75_hy4_ops.cu");
        let mhc_cu = include_str!("../../ti-cuda/kernels/sm75_mhc_attn.cu");

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            prefill_src.contains("if mc >= 2 && n >= 2048 && (n & 3) == 0")
                && prefill_src.contains("else if mc >= 2 && n >= 512 && (n & 1) == 0")
                && prefill_src.contains("else if mc >= 2 && n >= 8192 && (n & 15) == 0")
                && prefill_src.contains("else if ((mc >= 2 && n >= 1024) || n >= 65536) && (n & 7) == 0")
                && prefill_src.contains("if use_4w && mc >= 2 && n >= 256 && (n & 1) == 0")
                && prefill_src.contains("if sub_m <= MAX_LOGIT_ROWS && cfg.hidden == 3072 && (nout == 4 || nout == 8)")
                && prefill_src.contains("self.kernels.k_hc_pre_dot_split.launch(\n                    (HC_PRE_SPLITS as u32, sub_m as u32, 1),\n                    (256, 1, 1),")
                && prefill_src.contains("self.kernels.k_mla_vup_gate_sk.launch(\n                        (16, l.nh as u32, 1),\n                        (128, 1, 1),\n                        (sub_m * 512 * 4) as u32,"),
            "prefill.rs pins exact Hy4 C4 multi-row SK/F32 GEMV thresholds and HC/MLA launch geometries",
            || "prefill.rs missing Wave-6 C4 dispatch or launch marker".to_string(),
        )?;

        let vprom_pos = decode_src.find("let prom_bytes = self.schedule_vcache_decode_promotes_with_active(");
        let wait_pos = decode_src.find("self.moe_pool.wait_layer(g);");
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            decode_src.contains("self.kernels.k_mla_vup_gate_sk.launch(\n                    (16, DFLY_NH as u32, 1),\n                    (128, 1, 1),\n                    (b * 512 * 4) as u32,")
                && vprom_pos.is_some()
                && wait_pos.is_some()
                && vprom_pos.unwrap() < wait_pos.unwrap(),
            "decode.rs pins DFly2 k_mla_vup_gate_sk grid=(16, DFLY_NH, 1) and vprom overlap before moe_pool.wait_layer",
            || format!("vprom_pos={vprom_pos:?} wait_pos={wait_pos:?}"),
        )?;

        let mut ptx_and_cu_ok = ptx_src.contains("mod_sk.function(\"k_gemv_f32_row_4w_r2\")?")
            && sk_cu.contains("extern \"C\" __global__ __launch_bounds__(128, 6) void k_gemv_f32_row_4w_r2(")
            && ops_cu.contains("extern \"C\" __global__ __launch_bounds__(128, 4) void k_mla_vup_gate_sk(")
            && ops_cu.contains("int j_base = (int)blockIdx.x * 16 + warp_id * 4;")
            && ops_cu.contains("mla_vup_accum_2r")
            && mhc_cu.contains("extern \"C\" __global__ __launch_bounds__(256, 2) void k_hc_pre_dot_split(");
        for code in ["s3k", "s4k", "s5k", "s6k", "s8k"] {
            let syms = [
                (format!("k_gemv_{code}_p_r2_dp4a"), "(128, 6)"),
                (format!("k_gemv_{code}_p_r4_dp4a"), "(128, 4)"),
                (format!("k_gemv_{code}_p_4w_r2_dp4a"), "(128, 6)"),
                (format!("k_gemv_{code}_p_4w_r4_dp4a"), "(128, 4)"),
            ];
            for (sym, lb) in syms {
                if !ptx_src.contains(&format!("mod_sk.function(\"{sym}\")?"))
                    || !sk_cu.contains(&format!(
                        "extern \"C\" __global__ __launch_bounds__{lb} void {sym}("
                    ))
                {
                    ptx_and_cu_ok = false;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            ptx_and_cu_ok,
            "ptx.rs and sm75_{sk_gemv,hy4_ops,mhc_attn}.cu pin all 21 multi-row GEMV + HC/MLA launch bounds",
            || "missing multi-row PTX symbol or __launch_bounds__ mismatch".to_string(),
        )?;
        checks += 3;
    }

    const CLIFF_CASES: [(usize, usize, usize, Hy4SkGemvKernel, Hy4F32GemvKernel); 28] = [
        (1, 256, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 512, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 1536, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 2048, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 3072, 4096, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (1, 1024, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W4),
        (1, 8192, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 18432, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 65528, 3072, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 65536, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (1, 65540, 3072, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W1),
        (1, 120832, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (1, 131072, 3072, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (2, 254, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 256, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4R2),
        (2, 257, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 510, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4R2),
        (2, 512, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 513, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 2044, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 2048, 3072, Hy4SkGemvKernel::W4R4, Hy4F32GemvKernel::W4R2),
        (2, 2050, 3072, Hy4SkGemvKernel::W4R2, Hy4F32GemvKernel::W4R2),
        (2, 2049, 3072, Hy4SkGemvKernel::W4, Hy4F32GemvKernel::W4),
        (2, 1016, 1536, Hy4SkGemvKernel::W1, Hy4F32GemvKernel::W4R2),
        (2, 1024, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W4R2),
        (2, 8184, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
        (2, 8192, 1536, Hy4SkGemvKernel::R4, Hy4F32GemvKernel::W1),
        (2, 8200, 1536, Hy4SkGemvKernel::R2, Hy4F32GemvKernel::W1),
    ];
    for (ci, &(mc, n, k, exp_sk, exp_f32)) in CLIFF_CASES.iter().enumerate() {
        let (got_sk, gx_sk, rpc_sk) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
        let (got_f32, gx_f32, rpc_f32) = oracle_hy4_f32_gemv_dispatch(mc, n, k);
        let exact_div_sk = got_sk == Hy4SkGemvKernel::W1 || (gx_sk as usize) * rpc_sk == n;
        let exact_div_f32 = got_f32 == Hy4F32GemvKernel::W1 || (gx_f32 as usize) * rpc_f32 == n;
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + ci as u64,
            got_sk == exp_sk && got_f32 == exp_f32 && exact_div_sk && exact_div_f32,
            "Hy4 C4 multi-row SK and F32 GEMV cliff boundaries match exact predicates",
            || {
                format!(
                    "mc={mc} n={n} k={k} sk={got_sk:?}/{exp_sk:?} f32={got_f32:?}/{exp_f32:?}"
                )
            },
        )?;
    }

    const TRUNK_C4_SHAPES: [(&str, usize, usize, Hy4SkGemvKernel, u32, Hy4SkGemvKernel, u32); 12] = [
        ("router", 512, 3072, Hy4SkGemvKernel::W4, 512, Hy4SkGemvKernel::W4R2, 256),
        ("kv_a", 576, 3072, Hy4SkGemvKernel::W4, 576, Hy4SkGemvKernel::W4R2, 288),
        ("q_a", 1536, 3072, Hy4SkGemvKernel::W4, 1536, Hy4SkGemvKernel::W4R2, 768),
        ("shared_gu", 1536, 3072, Hy4SkGemvKernel::W4, 1536, Hy4SkGemvKernel::W4R2, 768),
        ("o_proj_4k", 3072, 4096, Hy4SkGemvKernel::W4, 3072, Hy4SkGemvKernel::W4R4, 768),
        ("o_proj_16k", 3072, 16384, Hy4SkGemvKernel::W4, 3072, Hy4SkGemvKernel::W4R4, 768),
        ("shared_dn", 3072, 1536, Hy4SkGemvKernel::W1, 768, Hy4SkGemvKernel::R2, 384),
        ("dfly_q_b", 8192, 1536, Hy4SkGemvKernel::W1, 2048, Hy4SkGemvKernel::R4, 512),
        ("q_b", 18432, 1536, Hy4SkGemvKernel::W1, 4608, Hy4SkGemvKernel::R4, 1152),
        ("dfly_mtp_256", 256, 3072, Hy4SkGemvKernel::W4, 256, Hy4SkGemvKernel::W4, 256),
        ("lm_head_120k", 120832, 3072, Hy4SkGemvKernel::R2, 15104, Hy4SkGemvKernel::R4, 7552),
        ("lm_head_131k", 131072, 3072, Hy4SkGemvKernel::R2, 16384, Hy4SkGemvKernel::R4, 8192),
    ];
    for (si, &(name, n, k, exp_k1, exp_g1, exp_k2, exp_g2)) in TRUNK_C4_SHAPES.iter().enumerate() {
        for &m in &[1usize, 2, 3, 4, 5, 8, 9, 16] {
            let mut m0 = 0usize;
            while m0 < m {
                let mc = (m - m0).min(8);
                let (got_k, got_g, _) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
                let (ek, eg) = if mc == 1 { (exp_k1, exp_g1) } else { (exp_k2, exp_g2) };
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + (si * 32 + m) as u64,
                    got_k == ek && got_g == eg && got_g >= 68,
                    "Hy4/DFly2 concrete trunk shapes dispatch exact C4 kernel & >=68-CTA TU102 occupancy across M chunks",
                    || format!("shape={name} m={m} mc={mc} got=({got_k:?},{got_g}) exp=({ek:?},{eg})"),
                )?;
                m0 += mc;
            }
        }
    }

    for case in 0..64u64 {
        let mc = rng.range_usize(1, 8);
        let n = match case % 5 {
            0 => rng.range_usize(1, 3200),
            1 => rng.range_usize(65_520, 65_600),
            2 => rng.range_usize(1, 16) * 512,
            3 => rng.range_usize(1, 32) * 1024,
            _ => rng.range_usize(1, 131_072),
        };
        let k = match case % 4 {
            0 => rng.range_usize(1, 20) * 1024,
            1 => rng.range_usize(1, 40) * 256,
            2 => rng.range_usize(1, 4096) * 4,
            _ => rng.range_usize(1, 16384),
        };
        let (sk_k, sk_g, sk_rpc) = oracle_hy4_sk_gemv_dispatch(mc, n, k);
        let (f32_k, f32_g, f32_rpc) = oracle_hy4_f32_gemv_dispatch(mc, n, k);
        let mc1_ok = mc != 1
            || (f32_k != Hy4F32GemvKernel::W4R2
                && match sk_k {
                    Hy4SkGemvKernel::R2 => !use_4w_sk_gemv(n, k) && n >= 65536 && (n & 7) == 0,
                    Hy4SkGemvKernel::W1 | Hy4SkGemvKernel::W4 => true,
                    _ => false,
                });
        let div_ok = (sk_k == Hy4SkGemvKernel::W1 || (sk_g as usize) * sk_rpc == n)
            && (f32_k == Hy4F32GemvKernel::W1 || (f32_g as usize) * f32_rpc == n);
        let smem_ok = (4usize * 2 * 8 * 4) <= 16_384 && (4usize * 4 * 8 * 4) <= 16_384;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1000 + case,
            mc1_ok && div_ok && smem_ok,
            "randomized (mc, n, k) preserves mc==1 gating, exact multi-row divisibility, and <=16 KiB SMEM",
            || format!("mc={mc} n={n} k={k} sk=({sk_k:?},{sk_g}) f32=({f32_k:?},{f32_g})"),
        )?;
    }

    for &(kind, n_check) in &[
        (Hy4SkGemvKernel::R2, 1024usize),
        (Hy4SkGemvKernel::R4, 8192usize),
        (Hy4SkGemvKernel::W4R2, 512usize),
        (Hy4SkGemvKernel::W4R4, 2048usize),
    ] {
        let mut seen = vec![0u8; n_check];
        match kind {
            Hy4SkGemvKernel::R2 => {
                for bx in 0..(n_check / 8) {
                    for warp in 0..4usize {
                        let row0 = (bx * 4 + warp) * 2;
                        seen[row0] += 1;
                        seen[row0 + 1] += 1;
                    }
                }
            }
            Hy4SkGemvKernel::R4 => {
                for bx in 0..(n_check / 16) {
                    for warp in 0..4usize {
                        let row0 = (bx * 4 + warp) * 4;
                        for r in 0..4usize {
                            seen[row0 + r] += 1;
                        }
                    }
                }
            }
            Hy4SkGemvKernel::W4R2 => {
                for bx in 0..(n_check / 2) {
                    let row0 = bx * 2;
                    seen[row0] += 1;
                    seen[row0 + 1] += 1;
                }
            }
            Hy4SkGemvKernel::W4R4 => {
                for bx in 0..(n_check / 4) {
                    let row0 = bx * 4;
                    for r in 0..4usize {
                        seen[row0 + r] += 1;
                    }
                }
            }
            _ => {}
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1500 + n_check as u64,
            seen.iter().all(|&c| c == 1),
            "multi-row SK GEMV (r2/r4/4w_r2/4w_r4) row mapping bijects 0..N with zero gaps or OOB",
            || format!("kind={kind:?} n={n_check}"),
        )?;
    }

    for &sb_bytes in &[102usize, 134, 166, 198, 262] {
        for n_sb in [1usize, 2, 3, 4, 6, 12, 16] {
            let row_bytes = n_sb * sb_bytes;
            let same_parity = (row_bytes & 2) == 0;
            let row0 = rng.range_usize(0, 4096) & !3;
            let base = if rng.chance(1, 2) { 0usize } else { 2usize };
            let p0 = base + row0 * row_bytes;
            let p1 = p0 + row_bytes;
            let p2 = p1 + row_bytes;
            let p3 = p2 + row_bytes;
            let al0 = (p0 & 2) == 0;
            let al1 = if same_parity { al0 } else { !al0 };
            check_invariant(
                SUITE,
                scenario,
                seed,
                1600 + (sb_bytes + n_sb) as u64,
                ((p1 & 2) == 0) == al1 && ((p2 & 2) == 0) == al0 && ((p3 & 2) == 0) == al1,
                "SK multi-row 2-row and 4-row pointer parity alternates strictly with (row_bytes & 2)",
                || format!("sb={sb_bytes} n_sb={n_sb} same={same_parity} base={base}"),
            )?;
        }
    }
    checks += 4;

    {
        let splits = HC_PRE_SPLITS;
        let hid_full = 3072usize;
        let mut cov_full = vec![0u8; hid_full];
        let mut uniform_256 = true;
        for sp in 0..splits {
            let k0 = (hid_full * sp) / splits;
            let k1 = (hid_full * (sp + 1)) / splits;
            if k1 - k0 != 256 {
                uniform_256 = false;
            }
            for k in k0..k1 {
                cov_full[k] += 1;
            }
        }
        let rand_k4 = rng.range_usize(17, 4096);
        let rand_sp = rng.range_usize(1, 24);
        let mut cov_rand = vec![0u8; rand_k4];
        for sp in 0..rand_sp {
            let k0 = (rand_k4 * sp) / rand_sp;
            let k1 = (rand_k4 * (sp + 1)) / rand_sp;
            for k in k0..k1 {
                cov_rand[k] += 1;
            }
        }
        let partials_elems = MAX_LOGIT_ROWS * HC_PRE_SPLITS * 9;
        let max_part_idx = ((MAX_LOGIT_ROWS - 1) * HC_PRE_SPLITS + (HC_PRE_SPLITS - 1)) * 9 + 8;
        let hc_smem_bytes = 9usize * 8 * 4;
        let hc_threads_per_sm = 256usize * 2;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2000,
            uniform_256
                && cov_full.iter().all(|&c| c == 1)
                && cov_rand.iter().all(|&c| c == 1)
                && max_part_idx < partials_elems
                && partials_elems * 4 == 6_912
                && hc_smem_bytes == 288
                && hc_smem_bytes <= 16_384
                && hc_threads_per_sm <= 1024,
            "k_hc_pre_dot_split launch_bounds(256,2), K4 split partition, SMEM, and d_hc_partials bounds exact",
            || format!("unif={uniform_256} max_idx={max_part_idx}/{partials_elems} smem={hc_smem_bytes}"),
        )?;

        let hid_num = if is_heavy { 3072usize } else { 256usize };
        let sub_m = rng.range_usize(1, 3);
        let x: Vec<f32> = (0..sub_m * 4 * hid_num).map(|_| rng.signed_f32(1.5)).collect();
        for &nout in &[4usize, 8usize] {
            let fn_w: Vec<f32> = (0..nout * 4 * hid_num).map(|_| rng.signed_f32(1.0)).collect();
            for t in 0..sub_m {
                let mut ref_vals = [0.0f64; 9];
                for k in 0..(4 * hid_num) {
                    let xv = x[t * 4 * hid_num + k] as f64;
                    ref_vals[0] += xv * xv;
                    for o in 0..nout {
                        ref_vals[1 + o] += xv * (fn_w[o * 4 * hid_num + k] as f64);
                    }
                }
                let mut split_sum = [0.0f32; 9];
                for sp in 0..splits {
                    let k0 = (hid_num * sp) / splits;
                    let k1 = (hid_num * (sp + 1)) / splits;
                    let mut sh9 = [[0.0f32; 8]; 9];
                    for tid in 0..256usize {
                        let warp = tid >> 5;
                        let mut acc = [0.0f32; 9];
                        let mut k = k0 + tid;
                        while k < k1 {
                            for c in 0..4usize {
                                let idx = k * 4 + c;
                                let v = x[t * 4 * hid_num + idx];
                                acc[0] += v * v;
                                for o in 0..nout {
                                    acc[1 + o] += v * fn_w[o * 4 * hid_num + idx];
                                }
                            }
                            k += 256;
                        }
                        for r in 0..=nout {
                            sh9[r][warp] += acc[r];
                        }
                    }
                    for r in 0..=nout {
                        let mut p = 0.0f32;
                        for w in 0..8usize {
                            p += sh9[r][w];
                        }
                        split_sum[r] += p;
                    }
                }
                for r in 0..=nout {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        2100 + ((nout << 6) | (t << 4) | r) as u64,
                        "k_hc_pre_dot_split 12-split reduction matches unsplit f64 oracle",
                        split_sum[r] as f64,
                        ref_vals[r],
                        2e-3,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 2;
    }

    {
        let mut j_seen = [0u8; 256];
        let mut j_bounds_ok = true;
        for bx in 0..16usize {
            for warp_id in 0..4usize {
                let j_base = bx * 16 + warp_id * 4;
                if j_base >= 256 {
                    j_bounds_ok = false;
                }
                for rp in 0..2usize {
                    let j0 = j_base + rp * 2;
                    if j0 + 1 >= 256 || 192 + j0 + 1 >= 448 {
                        j_bounds_ok = false;
                    } else {
                        j_seen[j0] += 1;
                        j_seen[j0 + 1] += 1;
                    }
                }
            }
        }
        let mut d_seen = [0u8; 512];
        let mut subblock_align_ok = true;
        for s in 0..2usize {
            for lane in 0..32usize {
                let g = lane >> 3;
                let l = lane & 7;
                let d0 = g * 64 + l * 4;
                let d1 = d0 + 32;
                if d0 / 64 != g || d1 / 64 != g {
                    subblock_align_ok = false;
                }
                for c in 0..4usize {
                    d_seen[s * 256 + d0 + c] += 1;
                    d_seen[s * 256 + d1 + c] += 1;
                }
            }
        }
        let max_vup_smem = 8usize * 512 * 4;
        let vup_threads_per_sm = 128usize * 4;
        let sctx_coop_exact = 128usize * 4 == 512;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3000,
            j_bounds_ok
                && j_seen.iter().all(|&c| c == 1)
                && subblock_align_ok
                && d_seen.iter().all(|&c| c == 1)
                && max_vup_smem == 16_384
                && vup_threads_per_sm <= 1024
                && sctx_coop_exact,
            "k_mla_vup_gate_sk grid=(16,NH,1) block=(128,1,1) launch_bounds(128,4) 2-row-pair and 512-dim bijections exact",
            || format!("jb={j_bounds_ok} sb={subblock_align_ok} smem={max_vup_smem}"),
        )?;

        let ms_check: &[usize] = if is_heavy { &[1, 2, 3, 4, 5, 8] } else { &[1, 4, 8] };
        let m_max = 8usize;
        let sctx: Vec<f32> = (0..m_max * 512).map(|_| rng.signed_f32(1.2)).collect();
        let wv_pair: Vec<f32> = (0..4 * 512).map(|_| rng.signed_f32(0.8)).collect();
        let gate_pair: Vec<f32> = (0..m_max * 4).map(|_| rng.signed_f32(2.0)).collect();
        for &m in ms_check {
            for &fp16_round in &[false, true] {
                for rp in 0..2usize {
                    let j0 = rp * 2;
                    let mut acc0 = [0.0f32; 8];
                    let mut acc1 = [0.0f32; 8];
                    for lane in 0..32usize {
                        let g = lane >> 3;
                        let l = lane & 7;
                        let d0 = g * 64 + l * 4;
                        let d1 = d0 + 32;
                        for s in 0..2usize {
                            let s_off = s * 256;
                            for mi in 0..m {
                                let mut p0 = 0.0f32;
                                let mut p1 = 0.0f32;
                                for c in 0..4usize {
                                    let a0 = sctx[mi * 512 + s_off + d0 + c];
                                    let a1 = sctx[mi * 512 + s_off + d1 + c];
                                    p0 += wv_pair[j0 * 512 + s_off + d0 + c] * a0
                                        + wv_pair[j0 * 512 + s_off + d1 + c] * a1;
                                    p1 += wv_pair[(j0 + 1) * 512 + s_off + d0 + c] * a0
                                        + wv_pair[(j0 + 1) * 512 + s_off + d1 + c] * a1;
                                }
                                acc0[mi] += p0;
                                acc1[mi] += p1;
                            }
                        }
                    }
                    for mi in 0..m {
                        for (r_off, got_dot) in [(0usize, acc0[mi]), (1usize, acc1[mi])] {
                            let jr = j0 + r_off;
                            let mut ref_dot = 0.0f64;
                            for d in 0..512usize {
                                ref_dot +=
                                    (wv_pair[jr * 512 + d] as f64) * (sctx[mi * 512 + d] as f64);
                            }
                            let gv = gate_pair[mi * 4 + jr];
                            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                            let raw_got = got_dot * sig;
                            let got = if fp16_round { round_f16(raw_got) } else { raw_got };
                            let ref_sig = 1.0f64 / (1.0f64 + (-(gv as f64)).exp());
                            let raw_ref = ref_dot * ref_sig;
                            let exp = if fp16_round {
                                round_f16(raw_ref as f32) as f64
                            } else {
                                raw_ref
                            };
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                3200 + ((m << 6) | (mi << 3) | jr) as u64,
                                "mla_vup_accum_2r gated output matches single-row f64 oracle",
                                got as f64,
                                exp,
                                if fp16_round { 5e-3 } else { 1e-4 },
                                if fp16_round { 2e-3 } else { 1e-4 },
                            )?;
                        }
                    }
                }
            }
        }
        checks += 2;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vc_hash: Option<(u64, u64)> = None;
    let mut first_sc_hash: Option<(u64, u64)> = None;
    let mut first_al_hash: Option<(u64, u64)> = None;
    let mut first_tt_hash: Option<(u64, u64)> = None;
    let mut first_cc_hash: Option<(u64, u64)> = None;
    let mut first_w5_c7_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_mhc_diff(seed)?;
        checks += run_router_and_rope_and_fp16_diff(seed)?;
        checks += run_dfly2_ptx_npy_profile_checks(seed, is_heavy)?;
        checks += run_hy4_w4_dfly_conf_and_schedule_mode_diff(seed)?;
        checks += run_hy4_w4_c2_4w_gemv_dispatch_diff(seed)?;
        checks += run_hy4_w6_c4_multirow_gemv_and_launch_geometry_diff(seed, idx == 0, is_heavy)?;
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
        let (al_checks, al_hash) = run_hy4_prefill_wtinylfu_antilock_dst(seed, cfg.ticks)?;
        checks += al_checks;
        if first_al_hash.is_none() {
            first_al_hash = Some((seed, al_hash));
        }
        let (tt_checks, tt_hash) = run_hy4_two_tier_vcache_w3_dst(seed, cfg.ticks)?;
        checks += tt_checks;
        if first_tt_hash.is_none() {
            first_tt_hash = Some((seed, tt_hash));
        }
        let (cc_checks, cc_hash) = run_hy4_w4_c2_cross_class_vcache_dst(seed, cfg.ticks)?;
        checks += cc_checks;
        if first_cc_hash.is_none() {
            first_cc_hash = Some((seed, cc_hash));
        }
        let (w5_checks, w5_hash) =
            run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(seed, cfg.ticks)?;
        checks += w5_checks;
        if first_w5_c7_hash.is_none() {
            first_w5_c7_hash = Some((seed, w5_hash));
        }
        checks += run_hy4_prefill_pcie_and_fp16_boundary_diff(seed)?;
        if is_heavy {
            checks += run_dyn_act_and_row_pool_diff(seed)?;
            checks += run_hy4_w4_row_dot_4r_diff(seed, idx == 0)?;
            checks += run_fast_moe_pool_diff(seed, idx == 0)?;
            checks += run_hy4_w5_c7_fast_moe_schedule_and_prefill_diff(seed, idx == 0)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 80
            + cfg.ticks.min(96) * 2
            + 16
            + cfg.ticks.clamp(96, 160)
            + 16
            + cfg.ticks.clamp(32, 64)
            + cfg.ticks.clamp(64, 140)
            + cfg.ticks.clamp(24, 48)
            + 16;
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
    if let Some((seed, exp_hash)) = first_al_hash {
        let (_, replay_hash) = run_hy4_prefill_wtinylfu_antilock_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_prefill_antilock_deterministic_replay",
            seed,
            16 + cfg.ticks.clamp(96, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 32K prefill anti-lock trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_tt_hash {
        let (_, replay_hash) = run_hy4_two_tier_vcache_w3_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_two_tier_vcache_w3_deterministic_replay",
            seed,
            16 + cfg.ticks.clamp(32, 64),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-3 two-tier AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_cc_hash {
        let (_, replay_hash) = run_hy4_w4_c2_cross_class_vcache_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w4_c2_cross_class_vcache_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 140),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-4 C2 cross-class spillover AdaptiveVcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_c7_hash {
        let (_, replay_hash) =
            run_hy4_w5_c7_knapsack_floor_and_layer_norm_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w5_c7_knapsack_floor_layer_norm_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 48),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-5 C7 knapsack, byte-weighted floor, and per-layer vcache seeding trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
