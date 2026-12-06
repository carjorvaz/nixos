use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use ti_cpu::{
    dot_sk_q8_1_row_scalar, expert_forward_f64_oracle, fp16_to_fp32, fp32_to_fp16_bits,
    quantize_act_row, quantize_dyn_act_row, quantize_q8_1_g64, residual_blocks_q8_1, round_f16,
    rows_gemm_dispatch, rows_gemm_dyn_dispatch, ActRow, BlockQ8_1G64, DynActRow, ExpertArenaLayout,
    Hy4ExpertArena, MoePool, SkCode, HY4_D, HY4_E, HY4_NB, HY4_TOPK,
};
use ti_engram::{
    engram_hash, EngramReader, ENGRAM_COLS, ENGRAM_ROWS_PER_PAGE, ENGRAM_ROW_BYTES, ENGRAM_ROW_DIM,
};
use ti_format::sha256::sha256;
use ti_format::{
    Hy4Config, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE,
};
use ti_hy4::attn::{attention_layer, rope64_interleaved, AttnPrecision, LayerAttnCache};
use ti_hy4::dfly2::{
    dfly_should_accept_conf, dfly_tensor_candidates, resolve_dfly_tensor, DflyAdaptiveController,
    DflyLoopCtrl, DflyLoopOut, DflyPreDraftAction, DraftMode, DFLY_BMAX, DFLY_DEFAULT_MAX_K,
    DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS, DFLY_HY4_SHARE_SLOPE_CURVE,
    DFLY_HY4_VERIFY_PRIOR_RATIOS, DFLY_J1_SINGLE_ROW_MIN_P1, DFLY_KMAX, DFLY_LOOP_CTRL_BYTES,
    DFLY_LOOP_OUT_BYTES, DFLY_LOOP_OUT_GREEDY_BYTES, DFLY_MASK_ID, DFLY_NH,
    DFLY_SINGLE_MAX_VERIFY_M, DFLY_TARGET_KV_LAYERS, DFLY_TOPN_CANDS, DFLY_WAVE10_BASE_MAX_K,
    DFLY_WAVE8_EXPAND_MAX_K,
};
use ti_hy4::engram_layer::{apply_engram_layer, EngramRuntime};
use ti_hy4::fast_moe::{
    decode_schedule_mode, fetch_engram_raw_parallel, has_fast_avx512, DecodeScheduleMode,
    EngramFetchPool, FastMoePool,
};
use ti_hy4::gpu_runtime::{
    audit_ptx, choose_hy4_prefill_pcie_take, compute_hy4_runtime_reserve_bytes,
    load_or_compile_ptx, plan_hy4_vram_budget, use_4w_f32_gemv, use_4w_sk_gemv, GpuRuntimeOptions,
    Hy4PhaseTelemetry, Hy4ScratchAliasLayout, Hy4ScratchPoolId, Hy4VramBudgetInput, ATTN_SUBCHUNK,
    DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS, HC_PRE_SPLITS, MAX_LOGIT_ROWS, MAX_PREFILL_CHUNK,
    PCIE_ROOFLINE_BPS, PREFILL_CPU_BW_CONTENDED_BPS_MS, PREFILL_CPU_BW_SOLO_BPS_MS,
    PREFILL_CPU_PER_PAIR_MS, PREFILL_D2D_MAX_SWAPS_PER_LAYER, PREFILL_PCIE_MIN_CNT,
    VRAM_DEFAULT_PEAK_CAP_BYTES, VRAM_DEFAULT_SPLIT_W_F16, VRAM_PINNED_ARENA_BASE_GIB,
    VRAM_PINNED_ARENA_PER_GIB_BYTES, VRAM_RESERVE_DFLY2_BYTES, VRAM_RESERVE_OFF_BYTES,
    VRAM_RESERVE_OFF_EXTRA_BYTES, VRAM_SAFE_PEAK_TARGET_BYTES, VRAM_WATCHDOG_CAP_BYTES,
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
    VCACHE_DECODE_VICTIM_PREFILL_DISCOUNT, VCACHE_DEFAULT_MIN_EVICT_AGE, VCACHE_HIT_HALVE_TOKENS,
    VCACHE_HYST_STEADY, VCACHE_HYST_WARMUP, VCACHE_LONG_DECAY, VCACHE_LONG_FREQ_WEIGHT,
    VCACHE_PREFILL_D2D_MIN_CNT, VCACHE_PREFILL_SCORE_CAP,
    VCACHE_PREFILL_VICTIM_DECODE_DISCOUNT, VCACHE_STALE_PREFILL_VICTIM_DISCOUNT,
    VCACHE_STEP_SWAP_BUDGET, VCACHE_WARMUP_STEPS, VPROM_MAX_PER_LAYER,
};
use ti_hy4::{Hy4Weights, RowPool};
use ti_sched::VERIFY_COST_MAX_M;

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
    let cpu_bw = if k == 0 {
        PREFILL_CPU_BW_SOLO_BPS_MS
    } else {
        PREFILL_CPU_BW_CONTENDED_BPS_MS
    };
    let t_cpu_bw = (rem_bytes as f64) / cpu_bw;
    let t_cpu_compute = PREFILL_CPU_PER_PAIR_MS * (rem_pairs as f64);
    let t_cpu = (1.0 + t_cpu_bw.max(t_cpu_compute)) * scale;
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
            && PREFILL_PCIE_MIN_CNT == 8
            && (PREFILL_CPU_BW_SOLO_BPS_MS - 44.0e6).abs() < 1e-6
            && (PREFILL_CPU_BW_CONTENDED_BPS_MS - 37.0e6).abs() < 1e-6
            && (PREFILL_CPU_PER_PAIR_MS - 0.0040).abs() < 1e-9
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
                && prefill_src.contains("self.kernels.k_hc_pre_dot_split.launch(")
                && (prefill_src.contains("(HC_PRE_SPLITS as u32, sub_m as u32, 1),")
                    || prefill_src.contains("(splits as u32, sub_m as u32, 1),"))
                && prefill_src.contains("self.kernels.k_mla_vup_gate_sk.launch(")
                && prefill_src.contains("(16, l.nh as u32, 1),")
                && prefill_src.contains("(sub_m * 512 * 4) as u32,"),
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

fn build_large_nact_routing(
    m: usize,
    nact: usize,
    pop: usize,
    shift: usize,
) -> (Vec<i32>, Vec<f32>) {
    assert!(m >= 3 && nact <= pop && nact >= 4);
    let n_shared = 4usize;
    let n_single = nact - n_shared;
    assert!(n_shared * m + n_single <= m * HY4_TOPK);
    let mut eids = vec![-1i32; m * HY4_TOPK];
    let mut ew = vec![0.0f32; m * HY4_TOPK];
    let mut tok_slot = vec![0usize; m];
    for a in 0..n_shared {
        let eid = ((a + shift) % pop) as i32;
        for t in 0..m {
            let s = tok_slot[t];
            eids[t * HY4_TOPK + s] = eid;
            ew[t * HY4_TOPK + s] = 0.08 + 0.02 * (s as f32) + 0.005 * (t as f32);
            tok_slot[t] = s + 1;
        }
    }
    for u in 0..n_single {
        let eid = ((n_shared + u + shift) % pop) as i32;
        let t = u % m;
        let s = tok_slot[t];
        assert!(s < HY4_TOPK);
        eids[t * HY4_TOPK + s] = eid;
        ew[t * HY4_TOPK + s] = 0.06 + 0.015 * ((u % 7) as f32);
        tok_slot[t] = s + 1;
    }
    (eids, ew)
}

fn run_hy4_w8_odd_batch_12t_cpu_moe_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_odd_batch_12t_cpu_moe_f64_diff";
    let mut rng = SimRng::new(seed ^ 0x4748_0012);
    let mut checks = 0u64;

    const ODD_MS: [usize; 4] = [3, 5, 6, 7];
    const SK_CODES: [SkCode; 5] = [
        SkCode::S3K,
        SkCode::S4K,
        SkCode::S5K,
        SkCode::S6K,
        SkCode::S8K,
    ];
    let selected_codes: Vec<SkCode> = if exhaustive {
        SK_CODES.to_vec()
    } else {
        let i0 = (seed as usize) % SK_CODES.len();
        let i1 = (i0 + 2) % SK_CODES.len();
        vec![SK_CODES[i0], SK_CODES[i1]]
    };

    let max_m = 7usize;
    let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(max_m);
    let mut acts_lo = vec![ActRow::default(); max_m];
    let mut acts_hi = vec![ActRow::default(); max_m];
    let mut q1s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    let mut q2s = vec![[BlockQ8_1G64::default(); HY4_NB]; max_m];
    for t in 0..max_m {
        let sc = 0.5 + rng.next_f32() * 1.8;
        let x: Vec<f32> = (0..HY4_D).map(|_| rng.signed_f32(sc)).collect();
        quantize_act_row(&x, false, &mut acts_lo[t]);
        quantize_act_row(&x, true, &mut acts_hi[t]);
        quantize_q8_1_g64(&x, &mut q1s[t]);
        residual_blocks_q8_1(&x, &q1s[t], &mut q2s[t]);
        xs_f32.push(x);
    }

    let nrows_list: &[usize] = if exhaustive { &[1, 3, 4, 5, 7, 8, 9] } else { &[3, 5, 8] };
    for &code in &selected_codes {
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
            for &m in &ODD_MS {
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
                            &format!("odd-batch {code:?} m={m} nrows={nrows} lo vs scalar"),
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
                            &format!("odd-batch {code:?} m={m} nrows={nrows} hi vs scalar"),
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
                            &format!("odd-batch {code:?} m={m} nrows={nrows} hi vs f64 oracle"),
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

    let pool12 = FastMoePool::new(12);
    let ref_pool = MoePool::new(4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        pool12.n_threads() == 12
            && decode_schedule_mode(10, 12) == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(35, 12) == DecodeScheduleMode::SuperblockAligned
            && decode_schedule_mode(36, 12) == DecodeScheduleMode::WholeExpert,
        "FastMoePool(12) covers SuperblockAligned (nact=10) and WholeExpert (nact=36) regimes",
        || format!("threads={}", pool12.n_threads()),
    )?;
    checks += 1;

    const COMBOS: [(SkCode, SkCode); 5] = [
        (SkCode::S3K, SkCode::S4K),
        (SkCode::S4K, SkCode::S5K),
        (SkCode::S5K, SkCode::S6K),
        (SkCode::S6K, SkCode::S8K),
        (SkCode::S8K, SkCode::S8K),
    ];
    let selected_combos: Vec<(usize, (SkCode, SkCode))> = if exhaustive {
        COMBOS.iter().copied().enumerate().collect()
    } else {
        let ci = (seed as usize) % COMBOS.len();
        vec![(ci, COMBOS[ci])]
    };

    const POP: usize = 40;
    for (ci, (gu, dn)) in selected_combos {
        let arena = Hy4ExpertArena::from_synthetic_limit(
            1,
            POP,
            gu,
            dn,
            seed ^ (0x5812_0000 + ci as u64),
        )
        .map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ci as u64, "from_synthetic_limit", e)
        })?;

        for &m in &ODD_MS {
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.1)).collect();
            let sb_counts: &[usize] = match m {
                3 => &[3, 3, 2, 2, 2, 1, 1, 1, 1, 1],
                5 => &[5, 4, 3, 3, 2, 2, 1, 1, 1, 1],
                6 => &[6, 5, 4, 3, 2, 2, 1, 1, 1, 1],
                7 => &[7, 5, 4, 3, 3, 2, 2, 1, 1, 1],
                _ => unreachable!(),
            };
            let (eids_sb, ew_sb) = build_decode_routing_for_counts(m, sb_counts, POP, ci);
            let (eids_we, ew_we) = build_large_nact_routing(m, 36, POP, ci + 3);

            for &hi in &[true, false] {
                let tol_ref = if hi { 1e-4 } else { 5e-4 };
                for (mode_idx, (eids, ew, label)) in [
                    (&eids_sb, &ew_sb, "sb_nact10"),
                    (&eids_we, &ew_we, "we_nact36"),
                ]
                .into_iter()
                .enumerate()
                {
                    let mut out_a = vec![0.0f32; m * HY4_D];
                    let mut out_b = vec![0.0f32; m * HY4_D];
                    let mut out_ref = vec![0.0f32; m * HY4_D];
                    pool12.forward_layer_f32(&arena, 0, m, &z, eids, ew, &mut out_a, hi, 2);
                    pool12.forward_layer_f32(&arena, 0, m, &z, eids, ew, &mut out_b, hi, 2);
                    ref_pool.forward_layer(&arena, 0, m, &z, eids, ew, &mut out_ref, hi, 2);
                    let diff_ref = rel_l2_f32(&out_a, &out_ref);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 8) | (m << 4) | (mode_idx << 1) | (hi as usize)) as u64,
                        out_a.iter().all(|v| v.is_finite())
                            && out_a
                                .iter()
                                .zip(&out_b)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                            && diff_ref <= tol_ref,
                        "FastMoePool(12) odd-batch decode is bit-deterministic and matches MoePool",
                        || {
                            format!(
                                "{label} {gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_ref:.3e} tol={tol_ref:.3e}"
                            )
                        },
                    )?;

                    let run_oracle = (mode_idx == 0 && (m == 3 || ci == 0 || !exhaustive))
                        || (mode_idx == 1 && hi && (m == 3 || m == 5) && (ci == 0 || !exhaustive));
                    if run_oracle {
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
                        let diff_o = rel_l2_f32(&out_a, &oracle);
                        let tol_o = if hi { 1e-3 } else { 2.5e-2 };
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            1000 + ((ci << 8) | (m << 4) | (mode_idx << 1) | (hi as usize)) as u64,
                            diff_o <= tol_o,
                            "FastMoePool(12) odd-batch matches independent pure-f64 expert oracle",
                            || {
                                format!(
                                    "{label} {gu:?}/{dn:?} m={m} hi={hi} rel_l2={diff_o:.3e} tol={tol_o:.3e}"
                                )
                            },
                        )?;
                    }
                }
            }
            checks += 2;
        }
    }

    Ok(checks)
}

fn encode_zstd_raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 32);
    out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x50]);
    if payload.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00]);
        return out;
    }
    const MAX_RAW_BLK: usize = 128 * 1024;
    let mut pos = 0usize;
    while pos < payload.len() {
        let end = (pos + MAX_RAW_BLK).min(payload.len());
        let len = end - pos;
        let is_last = end == payload.len();
        let hdr = ((len as u32) << 3) | (if is_last { 1u32 } else { 0u32 });
        out.push((hdr & 0xFF) as u8);
        out.push(((hdr >> 8) & 0xFF) as u8);
        out.push(((hdr >> 16) & 0xFF) as u8);
        out.extend_from_slice(&payload[pos..end]);
        pos = end;
    }
    out
}

fn oracle_rmsnorm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (n as f64) + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

fn oracle_rope64_f64(v: &mut [f64], pos: usize, theta: f64) {
    assert_eq!(v.len(), 64);
    for i in 0..32 {
        let freq = 1.0 / theta.powf((2 * i) as f64 / 64.0);
        let ang = (pos as f64) * freq;
        let sn = ang.sin();
        let cs = ang.cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * cs - x1 * sn;
        v[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

fn oracle_matvec_f64(w: &[f32], n: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for r in 0..n {
        let mut s = 0.0f64;
        for c in 0..k {
            s += (w[r * k + c] as f64) * x[c];
        }
        out[r] = s;
    }
    out
}

struct OracleAttnState {
    kcache: Vec<[f64; 576]>,
    ivg: Vec<Vec<f64>>,
    pooled: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn oracle_hy4_attention_layer_f64(
    tensors: &BTreeMap<String, Vec<f32>>,
    state: &mut OracleAttnState,
    il: usize,
    is_swa: bool,
    window: usize,
    nh: usize,
    hid: usize,
    q_lora: usize,
    kpool: usize,
    index_topk: usize,
    n_idx_head: usize,
    idx_dim: usize,
    p0: usize,
    t: usize,
    x: &mut [f64],
) {
    let nhc = 4usize;
    let rms_eps = 1e-5f64;
    let hc_eps = 1e-6f64;
    let hc_mag = 2.0f64;
    let theta = if is_swa { 1e4f64 } else { 1e7f64 };
    let l_p = format!("model.layers.{il}");
    let pa = format!("{l_p}.self_attn");

    let hfn = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_fn")];
    let hsc = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_scale")];
    let hbs = &tensors[&format!("{l_p}.hc_attn_layer.hc_pre.hc_base")];
    let in_ln: Vec<f64> = tensors[&format!("{l_p}.input_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();

    let mut cur = vec![vec![0.0f64; hid]; t];
    let mut post = vec![[0.0f64; 4]; t];
    let k_hc = nhc * hid;
    for tok in 0..t {
        let xt = &x[tok * k_hc..(tok + 1) * k_hc];
        let ss: f64 = xt.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / (k_hc as f64) + rms_eps).sqrt();
        let mut pre = [0.0f64; 4];
        for h in 0..4 {
            let d1: f64 = (0..k_hc).map(|i| xt[i] * (hfn[h * k_hc + i] as f64)).sum();
            pre[h] = 1.0 / (1.0 + (-(d1 * inv * (hsc[0] as f64) + hbs[h] as f64)).exp()) + hc_eps;
            let d2: f64 = (0..k_hc)
                .map(|i| xt[i] * (hfn[(4 + h) * k_hc + i] as f64))
                .sum();
            post[tok][h] = hc_mag
                / (1.0 + (-(d2 * inv * (hsc[1] as f64) + hbs[4 + h] as f64)).exp())
                + hc_eps;
        }
        let mut mixed = vec![0.0f64; hid];
        for d in 0..hid {
            mixed[d] = (0..4).map(|h| pre[h] * xt[h * hid + d]).sum();
        }
        cur[tok] = oracle_rmsnorm_f64(&mixed, &in_ln, rms_eps);
    }

    let w_qa = &tensors[&format!("{pa}.q_a_proj.weight")];
    let qa_ln: Vec<f64> = tensors[&format!("{pa}.q_a_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let w_qb = &tensors[&format!("{pa}.q_b_proj.weight")];
    let w_gate = &tensors[&format!("{pa}.linear_gate.weight")];
    let w_kva = &tensors[&format!("{pa}.kv_a_proj_with_mqa.weight")];
    let kva_ln: Vec<f64> = tensors[&format!("{pa}.kv_a_layernorm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();
    let w_kvb = &tensors[&format!("{pa}.kv_b_proj.weight")];
    let sinks = &tensors[&format!("{pa}.learnable_sink_param")];
    let w_o = &tensors[&format!("{pa}.o_proj.weight")];
    let post_ln: Vec<f64> = tensors[&format!("{pa}.post_proj_norm.weight")]
        .iter()
        .map(|&v| v as f64)
        .collect();

    let mut qr = Vec::with_capacity(t);
    let mut qa = Vec::with_capacity(t);
    let mut gate = Vec::with_capacity(t);
    for tok in 0..t {
        let pos = p0 + tok;
        let q_a = oracle_matvec_f64(w_qa, q_lora, hid, &cur[tok]);
        let qr_t = oracle_rmsnorm_f64(&q_a, &qa_ln, rms_eps);
        let q_b = oracle_matvec_f64(w_qb, nh * 256, q_lora, &qr_t);
        let gate_t = oracle_matvec_f64(w_gate, nh * 256, hid, &cur[tok]);
        let kv_a = oracle_matvec_f64(w_kva, 576, hid, &cur[tok]);
        let kv_norm = oracle_rmsnorm_f64(&kv_a[..512], &kva_ln, rms_eps);
        let mut k_pe = [0.0f64; 64];
        k_pe.copy_from_slice(&kv_a[512..576]);
        oracle_rope64_f64(&mut k_pe, pos, theta);
        let mut row576 = [0.0f64; 576];
        row576[..512].copy_from_slice(&kv_norm);
        row576[512..576].copy_from_slice(&k_pe);
        if state.kcache.len() <= pos {
            state.kcache.resize(pos + 1, [0.0f64; 576]);
        }
        state.kcache[pos] = row576;

        let mut qa_tok = vec![[0.0f64; 576]; nh];
        for h in 0..nh {
            let qb_h = &q_b[h * 256..(h + 1) * 256];
            let wk_base = h * 448 * 512;
            for k in 0..512 {
                let mut acc = 0.0f64;
                for i in 0..192 {
                    acc += qb_h[i] * (w_kvb[wk_base + i * 512 + k] as f64);
                }
                qa_tok[h][k] = acc;
            }
            let mut qpe = [0.0f64; 64];
            qpe.copy_from_slice(&qb_h[192..256]);
            oracle_rope64_f64(&mut qpe, pos, theta);
            qa_tok[h][512..576].copy_from_slice(&qpe);
        }
        qr.push(qr_t);
        qa.push(qa_tok);
        gate.push(gate_t);
    }

    let mut sparse_keys: Option<Vec<Vec<usize>>> = None;
    if !is_swa {
        let p_idx = format!("{pa}.compressed_indexer");
        let w_tk = &tensors[&format!("{p_idx}.token_key_projection.weight")];
        let tk_nw: Vec<f64> = tensors[&format!("{p_idx}.token_key_norm.weight")]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let w_kv = &tensors[&format!("{p_idx}.key_value_projection.weight")];
        let w_kg = &tensors[&format!("{p_idx}.key_gate_projection.weight")];
        let ape = &tensors[&format!("{p_idx}.intra_group_ape")];
        let knw: Vec<f64> = tensors[&format!("{p_idx}.key_norm.weight")]
            .iter()
            .map(|&v| v as f64)
            .collect();
        for tok in 0..t {
            let pos = p0 + tok;
            let ik_f = oracle_matvec_f64(w_tk, idx_dim, hid, &cur[tok]);
            let ik_h = oracle_rmsnorm_f64(&ik_f, &tk_nw, rms_eps);
            let iv_f = oracle_matvec_f64(w_kv, idx_dim, idx_dim, &ik_h);
            let ig_f = oracle_matvec_f64(w_kg, idx_dim, idx_dim, &ik_h);
            let mut ivg_row = vec![0.0f64; 2 * idx_dim];
            ivg_row[..idx_dim].copy_from_slice(&iv_f);
            ivg_row[idx_dim..].copy_from_slice(&ig_f);
            if state.ivg.len() <= pos {
                state.ivg.resize(pos + 1, vec![0.0f64; 2 * idx_dim]);
            }
            state.ivg[pos] = ivg_row;
        }
        let g_lo = p0 / kpool;
        let n_grp_total = (p0 + t) / kpool;
        if state.pooled.len() < n_grp_total {
            state.pooled.resize(n_grp_total, vec![0.0f64; idx_dim]);
        }
        for g in g_lo..n_grp_total {
            let mut acc = vec![0.0f64; idx_dim];
            for d in 0..idx_dim {
                let mut l = [0.0f64; 4];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..4 {
                    let v = state.ivg[4 * g + j][idx_dim + d] + (ape[j * idx_dim + d] as f64);
                    l[j] = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let mut s = 0.0f64;
                for lv in &mut l {
                    *lv = (*lv - mx).exp();
                    s += *lv;
                }
                let mut wv = 0.0f64;
                for j in 0..4 {
                    wv += (l[j] / s) * state.ivg[4 * g + j][d];
                }
                acc[d] = wv;
            }
            let mut normed = oracle_rmsnorm_f64(&acc, &knw, rms_eps);
            oracle_rope64_f64(&mut normed[64..128], 4 * g, theta);
            state.pooled[g] = normed;
        }

        if p0 + t > index_topk {
            let w_iq = &tensors[&format!("{p_idx}.query_projection.weight")];
            let w_hw = &tensors[&format!("{p_idx}.head_weight_projection.weight")];
            let hscale = 1.0 / ((idx_dim * n_idx_head) as f64).sqrt();
            let n_top = index_topk / kpool - 1;
            let mut per_tok = Vec::with_capacity(t);
            for tok in 0..t {
                let pos = p0 + tok;
                let grp = pos / kpool;
                let mut iq = oracle_matvec_f64(w_iq, n_idx_head * idx_dim, q_lora, &qr[tok]);
                let hw = oracle_matvec_f64(w_hw, n_idx_head, hid, &cur[tok]);
                for h in 0..n_idx_head {
                    oracle_rope64_f64(&mut iq[h * idx_dim + 64..h * idx_dim + 128], pos, theta);
                }
                if grp <= n_top {
                    per_tok.push((0..=pos).collect());
                } else {
                    let mut scored: Vec<(f64, usize)> = (0..grp)
                        .map(|g| {
                            let pk = &state.pooled[g];
                            let mut res = 0.0f64;
                            for h in 0..n_idx_head {
                                let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
                                let dsum: f64 = (0..idx_dim).map(|d| qh[d] * pk[d]).sum();
                                res += dsum.max(0.0) * hw[h] * hscale;
                            }
                            (res, g)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut kl = Vec::new();
                    for &(_, g) in scored.iter().take(n_top) {
                        for j in 0..kpool {
                            kl.push(g * kpool + j);
                        }
                    }
                    for p_own in (grp * kpool)..=pos {
                        kl.push(p_own);
                    }
                    per_tok.push(kl);
                }
            }
            sparse_keys = Some(per_tok);
        }
    }

    for tok in 0..t {
        let pos = p0 + tok;
        let keys: Vec<usize> = if let Some(ref sk) = sparse_keys {
            sk[tok].clone()
        } else if is_swa {
            ((pos + 1).saturating_sub(window)..=pos).collect()
        } else {
            (0..=pos).collect()
        };
        let mut o_buf = vec![0.0f64; nh * 256];
        for h in 0..nh {
            let qa_h = &qa[tok][h];
            let mut max_s = sinks[h] as f64;
            let mut logits = Vec::with_capacity(keys.len());
            for &kp in &keys {
                let kr = &state.kcache[kp];
                let d: f64 = (0..576).map(|i| qa_h[i] * kr[i]).sum();
                let s = d * 0.0625;
                if s > max_s {
                    max_s = s;
                }
                logits.push((kp, s));
            }
            let mut l_sum = (sinks[h] as f64 - max_s).exp();
            let mut ctx = [0.0f64; 512];
            for &(kp, s) in &logits {
                let w_exp = (s - max_s).exp();
                l_sum += w_exp;
                let vr = &state.kcache[kp];
                for d in 0..512 {
                    ctx[d] += w_exp * vr[d];
                }
            }
            for v in &mut ctx {
                *v /= l_sum;
            }
            let wv_base = (h * 448 + 192) * 512;
            for j in 0..256 {
                let mut acc = 0.0f64;
                for d in 0..512 {
                    acc += (w_kvb[wv_base + j * 512 + d] as f64) * ctx[d];
                }
                let sig = 1.0 / (1.0 + (-gate[tok][h * 256 + j]).exp());
                o_buf[h * 256 + j] = acc * sig;
            }
        }
        let o_proj = oracle_matvec_f64(w_o, hid, nh * 256, &o_buf);
        let o_norm = oracle_rmsnorm_f64(&o_proj, &post_ln, rms_eps);
        for h in 0..nhc {
            for d in 0..hid {
                x[(tok * nhc + h) * hid + d] += o_norm[d] * post[tok][h];
            }
        }
    }
}

fn run_hy4_attn_and_engram_layer_f64_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_attn_swa_dsa_and_engram_layer_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0x4748_A77E);
    let mut checks = 0u64;

    const HID: usize = 256;
    const Q_LORA: usize = 256;
    const NH: usize = 2;
    const WINDOW: usize = 4;
    const KPOOL: usize = 4;
    const INDEX_TOPK: usize = 8;
    const N_IDX_HEAD: usize = 2;
    const IDX_DIM: usize = 128;
    const NHC: usize = 4;

    let mut tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut s1_bytes: Vec<u8> = Vec::new();
    let mut manifest_entries: Vec<String> = Vec::new();
    let mut add_tensor = |name: String, shape: &[usize], vals: Vec<f32>| {
        let off = s1_bytes.len();
        let nbytes = vals.len() * 4;
        for &v in &vals {
            s1_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<String>>()
            .join(",");
        manifest_entries.push(format!(
            "{{\"name\":\"{name}\",\"format\":\"F32\",\"shape\":[{shape_s}],\"offset\":{off},\"bytes\":{nbytes}}}"
        ));
        tensors.insert(name, vals);
    };

    let rand_vec = |n: usize, scale: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| r.signed_f32(scale)).collect()
    };
    let pos_vec = |n: usize, lo: f32, span: f32, r: &mut SimRng| -> Vec<f32> {
        (0..n).map(|_| lo + r.next_f32() * span).collect()
    };

    for il in 0..2usize {
        let l_p = format!("model.layers.{il}");
        let pa = format!("{l_p}.self_attn");
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_fn"), &[8, NHC * HID], rand_vec(8 * NHC * HID, 0.12, &mut rng));
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_scale"), &[2], pos_vec(2, 0.4, 0.8, &mut rng));
        add_tensor(format!("{l_p}.hc_attn_layer.hc_pre.hc_base"), &[8], rand_vec(8, 0.3, &mut rng));
        add_tensor(format!("{l_p}.input_layernorm.weight"), &[HID], pos_vec(HID, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.q_a_proj.weight"), &[Q_LORA, HID], rand_vec(Q_LORA * HID, 0.12, &mut rng));
        add_tensor(format!("{pa}.q_a_layernorm.weight"), &[Q_LORA], pos_vec(Q_LORA, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.q_b_proj.weight"), &[NH * 256, Q_LORA], rand_vec(NH * 256 * Q_LORA, 0.10, &mut rng));
        add_tensor(format!("{pa}.linear_gate.weight"), &[NH * 256, HID], rand_vec(NH * 256 * HID, 0.10, &mut rng));
        add_tensor(format!("{pa}.kv_a_proj_with_mqa.weight"), &[576, HID], rand_vec(576 * HID, 0.10, &mut rng));
        add_tensor(format!("{pa}.kv_a_layernorm.weight"), &[512], pos_vec(512, 0.6, 0.8, &mut rng));
        add_tensor(format!("{pa}.kv_b_proj.weight"), &[NH * 448, 512], rand_vec(NH * 448 * 512, 0.08, &mut rng));
        add_tensor(format!("{pa}.learnable_sink_param"), &[NH], rand_vec(NH, 0.5, &mut rng));
        add_tensor(format!("{pa}.o_proj.weight"), &[HID, NH * 256], rand_vec(HID * NH * 256, 0.08, &mut rng));
        add_tensor(format!("{pa}.post_proj_norm.weight"), &[HID], pos_vec(HID, 0.6, 0.8, &mut rng));

        if il == 1 {
            let p_idx = format!("{pa}.compressed_indexer");
            add_tensor(format!("{p_idx}.token_key_projection.weight"), &[IDX_DIM, HID], rand_vec(IDX_DIM * HID, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.token_key_norm.weight"), &[IDX_DIM], pos_vec(IDX_DIM, 0.6, 0.8, &mut rng));
            add_tensor(format!("{p_idx}.key_value_projection.weight"), &[IDX_DIM, IDX_DIM], rand_vec(IDX_DIM * IDX_DIM, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.key_gate_projection.weight"), &[IDX_DIM, IDX_DIM], rand_vec(IDX_DIM * IDX_DIM, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.intra_group_ape"), &[4 * IDX_DIM], rand_vec(4 * IDX_DIM, 0.4, &mut rng));
            add_tensor(format!("{p_idx}.key_norm.weight"), &[IDX_DIM], pos_vec(IDX_DIM, 0.6, 0.8, &mut rng));
            add_tensor(format!("{p_idx}.query_projection.weight"), &[N_IDX_HEAD * IDX_DIM, Q_LORA], rand_vec(N_IDX_HEAD * IDX_DIM * Q_LORA, 0.15, &mut rng));
            add_tensor(format!("{p_idx}.head_weight_projection.weight"), &[N_IDX_HEAD, HID], rand_vec(N_IDX_HEAD * HID, 0.2, &mut rng));

            let pe = format!("{l_p}.engram_layer");
            let er_dim = ENGRAM_COLS * ENGRAM_ROW_DIM;
            for c in 0..ENGRAM_COLS {
                add_tensor(format!("{pe}.lookup_per_head_norms.{c}.weight"), &[ENGRAM_ROW_DIM], pos_vec(ENGRAM_ROW_DIM, 0.6, 0.8, &mut rng));
            }
            for j in 0..NHC {
                add_tensor(format!("{pe}.key_projs.{j}.weight"), &[HID, er_dim], rand_vec(HID * er_dim, 0.08, &mut rng));
                add_tensor(format!("{pe}.key_projs.{j}.bias"), &[HID], rand_vec(HID, 0.2, &mut rng));
                add_tensor(format!("{pe}.norm_key.{j}.weight"), &[HID], pos_vec(HID, 0.5, 0.9, &mut rng));
                add_tensor(format!("{pe}.norm_query.{j}.weight"), &[HID], pos_vec(HID, 0.5, 0.9, &mut rng));
                add_tensor(format!("{pe}.unified_per_hc_scales.{j}"), &[HID], rand_vec(HID, 0.3, &mut rng));
            }
            add_tensor(format!("{pe}.value_proj.weight"), &[HID, er_dim], rand_vec(HID * er_dim, 0.08, &mut rng));
            add_tensor(format!("{pe}.value_proj.bias"), &[HID], rand_vec(HID, 0.2, &mut rng));
            add_tensor(format!("{pe}.unified_pre_gamma"), &[HID], pos_vec(HID, 0.5, 0.8, &mut rng));
        }
    }

    let n_eng_pages = 2u64;
    let n_eng_rows = n_eng_pages * ENGRAM_ROWS_PER_PAGE;
    let mut shard = vec![0u8; (1 + n_eng_pages as usize) * STRATA_PAGE_SIZE];
    shard[0..8].copy_from_slice(&STRATA_MAGIC);
    shard[8..12].copy_from_slice(&1u32.to_le_bytes());
    shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
    shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    let mut eng_scales = vec![0.0f32; n_eng_rows as usize];
    let mut eng_qs = vec![[0i8; ENGRAM_ROW_DIM]; n_eng_rows as usize];
    for r in 0..n_eng_rows as usize {
        let page = r / (ENGRAM_ROWS_PER_PAGE as usize);
        let in_p = r % (ENGRAM_ROWS_PER_PAGE as usize);
        let off = STRATA_PAGE_SIZE + page * STRATA_PAGE_SIZE + in_p * ENGRAM_ROW_BYTES;
        let sc = 0.04f32 + rng.next_f32() * 0.6;
        eng_scales[r] = sc;
        shard[off..off + 4].copy_from_slice(&sc.to_le_bytes());
        for k in 0..ENGRAM_ROW_DIM {
            let q = rng.range_i32(-120, 120) as i8;
            eng_qs[r][k] = q;
            shard[off + 4 + k] = q as u8;
        }
    }
    let shard_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
    let s4_hdr = 0x10 + 4 * 64;
    shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 8..s4_hdr + 16].copy_from_slice(&(n_eng_pages * STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&shard_sha);

    let primes = [7u64; ENGRAM_COLS];
    let offs: [i64; ENGRAM_COLS] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60];
    let token_map: [i32; 8] = [10, 11, 12, 13, 14, 15, -1, 17];
    let mult: [u64; 3] = [3, 5, 7];
    let manifest_json = format!(
        concat!(
            "{{\"config\":{{\"text_config\":{{",
            "\"num_hidden_layers\":2,\"hidden_size\":256,\"hc_mult\":4,\"vocab_size\":64,",
            "\"rms_norm_eps\":1e-5,\"hc_eps\":1e-6,\"hc_magnitude\":2.0,",
            "\"q_lora_rank\":256,\"kv_lora_rank\":512,\"qk_nope_head_dim\":192,\"qk_rope_head_dim\":64,",
            "\"qk_head_dim\":256,\"v_head_dim\":256,\"sliding_window\":4,",
            "\"compressed_indexer_compress_ratio\":4,\"index_topk\":8,",
            "\"compressed_indexer_num_attention_heads\":2,\"compressed_indexer_head_dim\":128,",
            "\"swiglu_limit\":10.0,\"routed_scaling_factor\":3.998,\"n_routed_experts\":512,",
            "\"num_experts_per_tok\":16,\"num_attention_heads\":2,\"swa_num_attention_heads\":2,",
            "\"bos_token_id\":1,\"eos_token_id\":2,",
            "\"rope_parameters\":{{\"deepseek_sparse_attention\":{{\"rope_theta\":10000000.0}},\"sliding_attention\":{{\"rope_theta\":10000.0}}}},",
            "\"layer_types\":[\"sliding_attention\",\"deepseek_sparse_attention\"]",
            "}}}},",
            "\"engram_meta\":{{",
            "\"ple_layers\":[1],\"ple_ngram_size\":3,\"ple_heads_per_ngram\":8,\"engram_pad_id\":1,",
            "\"engram_token_map\":[10,11,12,13,14,15,-1,17],\"ple_layer_multipliers\":[3,5,7],",
            "\"ple_head_vocab_sizes\":[7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7],",
            "\"ple_head_offsets\":[0,4,8,12,16,20,24,28,32,36,40,44,48,52,56,60]",
            "}},",
            "\"trunk_tensors\":[{}]",
            "}}"
        ),
        manifest_entries.join(",")
    );
    let s0_zstd = encode_zstd_raw_frame(manifest_json.as_bytes());
    let s0_off = STRATA_PAGE_SIZE;
    let s1_off = align4k(s0_off + s0_zstd.len());
    let s2_off = align4k(s1_off + s1_bytes.len());
    let s3_off = s2_off + STRATA_PAGE_SIZE;
    let s3_len = HY4_E * 32;
    let total_len = align4k(s3_off + s3_len);

    let mut strata = vec![0u8; total_len];
    strata[0..8].copy_from_slice(&STRATA_MAGIC);
    strata[8..12].copy_from_slice(&1u32.to_le_bytes());
    strata[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
    strata[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    strata[0x190..0x1B0].copy_from_slice(&shard_sha);

    let write_sec = |buf: &mut [u8], idx: usize, off: usize, len: usize| {
        let h = 0x10 + idx * 64;
        buf[h..h + 8].copy_from_slice(&(off as u64).to_le_bytes());
        buf[h + 8..h + 16].copy_from_slice(&(len as u64).to_le_bytes());
    };
    write_sec(&mut strata, 0, s0_off, s0_zstd.len());
    write_sec(&mut strata, 1, s1_off, s1_bytes.len());
    write_sec(&mut strata, 2, s2_off, STRATA_PAGE_SIZE);
    write_sec(&mut strata, 3, s3_off, s3_len);

    strata[s0_off..s0_off + s0_zstd.len()].copy_from_slice(&s0_zstd);
    strata[s1_off..s1_off + s1_bytes.len()].copy_from_slice(&s1_bytes);

    let seeded_row = 3u64;
    let s2 = &mut strata[s2_off..s2_off + STRATA_PAGE_SIZE];
    s2[0..4].copy_from_slice(b"ENGR");
    s2[4..8].copy_from_slice(&8u32.to_le_bytes());
    s2[8..12].copy_from_slice(&1u32.to_le_bytes());
    s2[12..16].copy_from_slice(&(ENGRAM_ROW_BYTES as u32).to_le_bytes());
    s2[16..48].copy_from_slice(&shard_sha);
    s2[64..72].copy_from_slice(&seeded_row.to_le_bytes());
    s2[72..76].copy_from_slice(&0u32.to_le_bytes());
    let seed_off = STRATA_PAGE_SIZE + (seeded_row as usize) * ENGRAM_ROW_BYTES;
    s2[128..128 + ENGRAM_ROW_BYTES].copy_from_slice(&shard[seed_off..seed_off + ENGRAM_ROW_BYTES]);

    for eid in 0..HY4_E {
        let p = s3_off + eid * 32;
        strata[p..p + 2].copy_from_slice(&(eid as u16).to_le_bytes());
        strata[p + 2] = SkCode::S4K as u8;
        strata[p + 3] = SkCode::S4K as u8;
    }

    let strata_guard = TempFileGuard::new("hy4_synth_trunk", seed, "strata");
    let shard_guard = TempFileGuard::new("hy4_synth_engram", seed, "strata");
    std::fs::write(strata_guard.path(), &strata).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synth strata", e.to_string())
    })?;
    std::fs::write(shard_guard.path(), &shard).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write synth engram shard", e.to_string())
    })?;

    let weights = Hy4Weights::open(strata_guard.path(), true, Some(0), 2).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "Hy4Weights::open", e)
    })?;
    let eng_rt = EngramRuntime::open(shard_guard.path(), &weights.sf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "EngramRuntime::open", e)
    })?;

    {
        let t_total = 6usize;
        let x_init: Vec<f32> = rand_vec(t_total * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        let mut x_q8 = x_init.clone();
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let mut cache_f32 = LayerAttnCache::new(true, WINDOW);
        let mut cache_q8 = LayerAttnCache::new(true, WINDOW);
        let mut o_state = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s4 = 4 * NHC * HID;
        let s5 = 5 * NHC * HID;
        attention_layer(&weights, &mut cache_f32, 0, 0, 4, &mut x_got[..s4], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "SWA prefill", e))?;
        attention_layer(&weights, &mut cache_f32, 0, 4, 1, &mut x_got[s4..s5], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "SWA wrap decode 4", e))?;
        attention_layer(&weights, &mut cache_f32, 0, 5, 1, &mut x_got[s5..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "SWA wrap decode 5", e))?;

        let prec_q8 = AttnPrecision { kv_q8: true, fp16_act: true };
        attention_layer(&weights, &mut cache_q8, 0, 0, 4, &mut x_q8[..s4], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "SWA q8 prefill", e))?;
        attention_layer(&weights, &mut cache_q8, 0, 4, 1, &mut x_q8[s4..s5], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "SWA q8 wrap decode 4", e))?;
        attention_layer(&weights, &mut cache_q8, 0, 5, 1, &mut x_q8[s5..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "SWA q8 wrap decode 5", e))?;

        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 4, &mut x_ref[..s4],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 4, 1, &mut x_ref[s4..s5],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 5, 1, &mut x_ref[s5..],
        );
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_swa = rel_l2_f32(&x_got, &x_ref_f32);
        let err_swa_q8 = rel_l2_f32(&x_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            x_got.iter().all(|v| v.is_finite())
                && x_q8.iter().all(|v| v.is_finite())
                && err_swa < 1e-4
                && err_swa_q8 < 5e-2,
            "Hy4 SWA attention_layer (prefill + single-token ring wrap, FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || format!("err_swa={err_swa:.3e} err_swa_q8={err_swa_q8:.3e}"),
        )?;
        checks += 2;

        let mut x_mt = x_init.clone();
        let mut x_mt_q8 = x_init.clone();
        let mut cache_mt = LayerAttnCache::new(true, WINDOW);
        let mut cache_mt_q8 = LayerAttnCache::new(true, WINDOW);
        attention_layer(&weights, &mut cache_mt, 0, 0, 4, &mut x_mt[..s4], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt prefill", e))?;
        attention_layer(&weights, &mut cache_mt, 0, 4, 2, &mut x_mt[s4..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt ring wrap p0=4 t=2", e))?;
        attention_layer(&weights, &mut cache_mt_q8, 0, 0, 4, &mut x_mt_q8[..s4], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt q8 prefill", e))?;
        attention_layer(&weights, &mut cache_mt_q8, 0, 4, 2, &mut x_mt_q8[s4..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "SWA mt q8 ring wrap p0=4 t=2", e))?;
        let err_mt = rel_l2_f32(&x_mt, &x_ref_f32);
        let err_mt_vs_1t = rel_l2_f32(&x_mt, &x_got);
        let err_mt_q8 = rel_l2_f32(&x_mt_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            x_mt.iter().all(|v| v.is_finite())
                && x_mt_q8.iter().all(|v| v.is_finite())
                && err_mt < 1e-4
                && err_mt_vs_1t < 1e-5
                && err_mt_q8 < 5e-2,
            "Hy4 SWA multi-token ring wrap (p0=4, t=2, window=4, FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || format!("err_mt={err_mt:.3e} err_mt_vs_1t={err_mt_vs_1t:.3e} err_mt_q8={err_mt_q8:.3e}"),
        )?;
        checks += 3;

        let t_over = 8usize;
        let x_over_init: Vec<f32> = rand_vec(t_over * NHC * HID, 0.8, &mut rng);
        let mut x_over = x_over_init.clone();
        let mut x_over_q8 = x_over_init.clone();
        let mut x_over_ref: Vec<f64> = x_over_init.iter().map(|&v| v as f64).collect();
        let mut cache_over = LayerAttnCache::new(true, WINDOW);
        let mut cache_over_q8 = LayerAttnCache::new(true, WINDOW);
        let mut o_over = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s6 = 6 * NHC * HID;
        attention_layer(&weights, &mut cache_over, 0, 0, 6, &mut x_over[..s6], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA t>window p0=0 t=6", e))?;
        attention_layer(&weights, &mut cache_over, 0, 6, 2, &mut x_over[s6..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA t>window followup p0=6 t=2", e))?;
        attention_layer(&weights, &mut cache_over_q8, 0, 0, 6, &mut x_over_q8[..s6], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA q8 t>window p0=0 t=6", e))?;
        attention_layer(&weights, &mut cache_over_q8, 0, 6, 2, &mut x_over_q8[s6..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "SWA q8 t>window followup p0=6 t=2", e))?;
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_over, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 6, &mut x_over_ref[..s6],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_over, 0, true, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 6, 2, &mut x_over_ref[s6..],
        );
        let x_over_ref_f32: Vec<f32> = x_over_ref.iter().map(|&v| v as f32).collect();
        let err_over = rel_l2_f32(&x_over, &x_over_ref_f32);
        let err_over_q8 = rel_l2_f32(&x_over_q8, &x_over_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            x_over.iter().all(|v| v.is_finite())
                && x_over_q8.iter().all(|v| v.is_finite())
                && err_over < 1e-4
                && err_over_q8 < 5e-2,
            "Hy4 SWA t>window single-call prefill (p0=0, t=6 > window=4) + multi-token wrap (p0=6, t=2) matches pure-f64 oracle",
            || format!("err_over={err_over:.3e} err_over_q8={err_over_q8:.3e}"),
        )?;
        checks += 2;
    }

    {
        let t_total = 12usize;
        let x_init: Vec<f32> = rand_vec(t_total * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        let mut x_q8 = x_init.clone();
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let mut cache_dsa = LayerAttnCache::new(false, WINDOW);
        let mut cache_dsa_q8 = LayerAttnCache::new(false, WINDOW);
        let mut o_state = OracleAttnState {
            kcache: Vec::new(),
            ivg: Vec::new(),
            pooled: Vec::new(),
        };
        let s10 = 10 * NHC * HID;
        attention_layer(&weights, &mut cache_dsa, 1, 0, 10, &mut x_got[..s10], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "DSA prefill > index_topk", e))?;
        attention_layer(&weights, &mut cache_dsa, 1, 10, 2, &mut x_got[s10..], AttnPrecision::default())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "DSA decode > index_topk", e))?;

        let prec_q8 = AttnPrecision { kv_q8: true, fp16_act: true };
        attention_layer(&weights, &mut cache_dsa_q8, 1, 0, 10, &mut x_q8[..s10], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "DSA q8 prefill", e))?;
        attention_layer(&weights, &mut cache_dsa_q8, 1, 10, 2, &mut x_q8[s10..], prec_q8)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "DSA q8 decode", e))?;

        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 1, false, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 0, 10, &mut x_ref[..s10],
        );
        oracle_hy4_attention_layer_f64(
            &tensors, &mut o_state, 1, false, WINDOW, NH, HID, Q_LORA, KPOOL, INDEX_TOPK, N_IDX_HEAD, IDX_DIM, 10, 2, &mut x_ref[s10..],
        );
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_dsa = rel_l2_f32(&x_got, &x_ref_f32);
        let err_dsa_q8 = rel_l2_f32(&x_q8, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            14,
            x_got.iter().all(|v| v.is_finite())
                && x_q8.iter().all(|v| v.is_finite())
                && cache_dsa.pooled.len() >= 3 * IDX_DIM
                && err_dsa < 2e-4
                && err_dsa_q8 < 5e-2,
            "Hy4 DSA sparse attention_layer (kpool=4 + index_topk=8 indexer + FP32 & KvQ8/FP16) matches pure-f64 oracle",
            || {
                format!(
                    "err_dsa={err_dsa:.3e} err_dsa_q8={err_dsa_q8:.3e} pooled_len={}",
                    cache_dsa.pooled.len()
                )
            },
        )?;
        checks += 2;
    }

    {
        let toks = [0i32, 2, 3, 5, 6];
        let p0 = 2usize;
        let t = 3usize;
        let mut rids = vec![0u64; t * ENGRAM_COLS];
        let mut valid = vec![0u8; t * ENGRAM_COLS];
        engram_hash(&weights.manifest.engram, 0, &toks, p0, p0 + t, &mut rids, &mut valid);
        let mut raw_probe = vec![0u8; t * ENGRAM_COLS * ENGRAM_ROW_BYTES];
        let probe_stats = eng_rt.reader.fetch_raw(&rids, &mut raw_probe).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 19, "EngramReader::fetch_raw probe", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            19,
            eng_rt.reader.seed_rows() == 1
                && probe_stats.seed_hits >= 1
                && probe_stats.fsdax_misses >= 1,
            "EngramRuntime exercises both Section-2 seed hit and FSDAX miss paths",
            || {
                format!(
                    "seed_rows={} hits={} misses={}",
                    eng_rt.reader.seed_rows(),
                    probe_stats.seed_hits,
                    probe_stats.fsdax_misses
                )
            },
        )?;

        let x_init: Vec<f32> = rand_vec(t * NHC * HID, 0.8, &mut rng);
        let mut x_got = x_init.clone();
        apply_engram_layer(&weights, &eng_rt, 0, 1, &toks, p0, t, &mut x_got)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20, "apply_engram_layer", e))?;

        let inv_tok_off = 2 * NHC * HID;
        check_invariant(
            SUITE,
            scenario,
            seed,
            21,
            x_got[inv_tok_off..]
                .iter()
                .zip(&x_init[inv_tok_off..])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "apply_engram_layer leaves unmapped invalid token row bit-identically untouched",
            || "invalid engram token modified output".to_string(),
        )?;

        let pe = "model.layers.1.engram_layer";
        let er_dim = ENGRAM_COLS * ENGRAM_ROW_DIM;
        let eps = 1.1920929e-7f64;
        let mut x_ref: Vec<f64> = x_init.iter().map(|&v| v as f64).collect();
        let w_val = &tensors[&format!("{pe}.value_proj.weight")];
        let b_val = &tensors[&format!("{pe}.value_proj.bias")];
        let pre_gamma = &tensors[&format!("{pe}.unified_pre_gamma")];
        for tok in 0..2usize {
            let pos = p0 + tok;
            let u0 = token_map[toks[pos] as usize] as u64;
            let u1 = token_map[toks[pos - 1] as usize] as u64;
            let u2 = token_map[toks[pos - 2] as usize] as u64;
            let h1 = u0.wrapping_mul(mult[0]) ^ u1.wrapping_mul(mult[1]);
            let h2 = h1 ^ u2.wrapping_mul(mult[2]);
            let mut er = vec![0.0f64; er_dim];
            for c in 0..ENGRAM_COLS {
                let h = if c < 8 { h1 } else { h2 };
                let rid = ((h % primes[c]) + (offs[c] as u64)) as usize;
                let sc = eng_scales[rid] as f64;
                let raw96: Vec<f64> = eng_qs[rid].iter().map(|&q| (q as f64) * sc).collect();
                let nw: Vec<f64> = tensors[&format!("{pe}.lookup_per_head_norms.{c}.weight")]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let normed = oracle_rmsnorm_f64(&raw96, &nw, eps);
                er[c * ENGRAM_ROW_DIM..(c + 1) * ENGRAM_ROW_DIM].copy_from_slice(&normed);
            }
            let val_raw = oracle_matvec_f64(w_val, HID, er_dim, &er);
            let vv: Vec<f64> = (0..HID).map(|d| val_raw[d] + b_val[d] as f64).collect();
            let sv: f64 = vv.iter().map(|&v| v * v).sum();
            let vi = 1.0 / (sv / (HID as f64) + eps).sqrt();
            for j in 0..NHC {
                let w_k = &tensors[&format!("{pe}.key_projs.{j}.weight")];
                let b_k = &tensors[&format!("{pe}.key_projs.{j}.bias")];
                let nk = &tensors[&format!("{pe}.norm_key.{j}.weight")];
                let nq = &tensors[&format!("{pe}.norm_query.{j}.weight")];
                let hc = &tensors[&format!("{pe}.unified_per_hc_scales.{j}")];
                let k_raw = oracle_matvec_f64(w_k, HID, er_dim, &er);
                let kk: Vec<f64> = (0..HID).map(|d| k_raw[d] + b_k[d] as f64).collect();
                let xs = &mut x_ref[(tok * NHC + j) * HID..(tok * NHC + j + 1) * HID];
                let sx: f64 = xs.iter().map(|&v| v * v).sum();
                let sk: f64 = kk.iter().map(|&v| v * v).sum();
                let xi = 1.0 / (sx / (HID as f64) + eps).sqrt();
                let ki = 1.0 / (sk / (HID as f64) + eps).sqrt();
                let mut dot = 0.0f64;
                for d in 0..HID {
                    dot += (xs[d] * xi) * (kk[d] * ki) * ((nk[d] * nq[d]) as f64);
                }
                dot /= (HID as f64).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let gate = 1.0 / (1.0 + (-(if dot < 0.0 { -mag } else { mag })).exp());
                for d in 0..HID {
                    xs[d] += (vv[d] * vi * (pre_gamma[d] as f64)) * (gate + hc[d] as f64);
                }
            }
        }
        let x_ref_f32: Vec<f32> = x_ref.iter().map(|&v| v as f32).collect();
        let err_eng = rel_l2_f32(&x_got, &x_ref_f32);
        check_invariant(
            SUITE,
            scenario,
            seed,
            22,
            x_got.iter().all(|v| v.is_finite()) && err_eng < 1e-4,
            "Hy4 apply_engram_layer (seed hit + FSDAX miss + 4-stream HC gating) matches pure-f64 oracle",
            || format!("err_eng={err_eng:.3e}"),
        )?;
        checks += 3;
    }

    Ok(checks)
}

fn run_hy4_w8_vcache_policy_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w8_vcache_policy_global_seed_age_density_spec_dst";
    let mut rng = SimRng::new(seed ^ 0x4748_00C4);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x8A00_C401;

    const SMALL: usize = 3_121_152;
    const MID: usize = 4_005_888;
    const LARGE: usize = 6_070_272;

    {
        let mut vc = AdaptiveVcache::new_with_slots(
            3,
            vec![8192, 8192 + SMALL, 8192 + SMALL + MID],
            vec![SMALL, MID, LARGE],
            8192,
        );
        vc.enable_wave8_policy();
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            (vc.long_freq_weight() - VCACHE_LONG_FREQ_WEIGHT).abs() < 1e-6
                && vc.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
                && vc.byte_normalized_cross_class()
                && (VCACHE_LONG_DECAY - 0.996).abs() < 1e-6
                && VCACHE_HIT_HALVE_TOKENS == 64,
            "enable_wave8_policy configures long_freq_weight=0.25, min_evict_age=4, byte_normalized_cross_class=true",
            || {
                format!(
                    "lfw={} age={} bnorm={}",
                    vc.long_freq_weight(),
                    vc.min_evict_age(),
                    vc.byte_normalized_cross_class()
                )
            },
        )?;

        let mut res = vec![None; 3 * HY4_E];
        res[0 * HY4_E + 1] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        res[1 * HY4_E + 2] = Some(GpuExpertEntry {
            dev_offset: 8192 + SMALL,
            dn_off: 1024,
            gu_code: SkCode::S5K,
            dn_code: SkCode::S5K,
            vcache_slot: 1,
        });
        vc.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
        vc.slots[1] = VcacheSlotState::Ready { ml: 1, eid: 2 };
        let mut counts = vec![0u64; 3 * HY4_E];
        counts[0 * HY4_E + 1] = 10_000;
        counts[1 * HY4_E + 2] = 1_000;
        vc.seed_profile_global(&counts, &res, 2);
        let eff_hot = vc.effective_score(0, 1);
        let eff_skew = vc.effective_score(1, 2);
        let long_hot = vc.long_score(0, 1);
        let long_skew = vc.long_score(1, 2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            eff_hot > eff_skew
                && long_hot > 3.9
                && long_skew < 0.5
                && (long_hot - 4.0).abs() < 1e-3
                && (long_skew - 0.4).abs() < 1e-3,
            "seed_profile_global preserves cross-layer rank under 10x skew and seeds persistent long_vscore prior",
            || format!("eff=({eff_hot},{eff_skew}) long=({long_hot},{long_skew})"),
        )?;

        let s0_before = vc.score(0, 1);
        let l0_before = vc.long_score(0, 1);
        vc.advance_step_tokens(4);
        let s0_after4 = vc.score(0, 1);
        let l0_after4 = vc.long_score(0, 1);
        let exp_s4 = (s0_before as f64) * VCACHE_DECAY.powi(4);
        let exp_l4 = (l0_before as f64) * VCACHE_LONG_DECAY.powi(4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            vc.token_count() == 4
                && ((s0_after4 as f64) - exp_s4).abs() < 1e-4
                && ((l0_after4 as f64) - exp_l4).abs() < 1e-4,
            "advance_step_tokens(4) applies decay.powi(4) to short and long scores and advances token_count",
            || format!("tok={} s={s0_after4}/{exp_s4} l={l0_after4}/{exp_l4}", vc.token_count()),
        )?;

        vc.advance_step_tokens(8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            vc.token_count() == 12,
            "advance_step_tokens(8) advances token_count cleanly",
            || format!("tok={}", vc.token_count()),
        )?;

        let mut vc_tok = AdaptiveVcache::new(2, 1, SMALL, 8192);
        vc_tok.enable_wave8_policy();
        let mut res_tok = vec![None; 2 * HY4_E];
        vc_tok.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 5 };
        res_tok[5] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        vc_tok.seed_expert(0, 5, 0.05, 2);
        vc_tok.record_access(1, 9, 5.0);
        for _ in 0..8 {
            vc_tok.advance_step_tokens(8);
        }
        let blocked_after_halve = vc_tok.try_promote_eid_with_active(
            1,
            9,
            &mut res_tok,
            SMALL,
            1024,
            SkCode::S4K,
            SkCode::S4K,
            None,
        );
        vc_tok.record_access(1, 9, 5.0);
        vc_tok.record_access(1, 9, 5.0);
        let ok_after_rehit = vc_tok.try_promote_eid_with_active(
            1,
            9,
            &mut res_tok,
            SMALL,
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
            vc_tok.token_count() == VCACHE_HIT_HALVE_TOKENS
                && blocked_after_halve.is_none()
                && ok_after_rehit.is_some(),
            "token-counted access_hits halving fires at VCACHE_HIT_HALVE_TOKENS=64",
            || format!("tok={} blk={blocked_after_halve:?} ok={ok_after_rehit:?}", vc_tok.token_count()),
        )?;
        checks += 4;
    }

    {
        let mut vc = AdaptiveVcache::new_with_slots(2, vec![8192], vec![LARGE], 8192);
        vc.enable_wave8_policy();
        let mut res = vec![None; 2 * HY4_E];
        vc.seed_expert(0, 10, 5.0, 4);
        let cmd0 = vc
            .try_promote_eid_with_active(0, 10, &mut res, SMALL, 1024, SkCode::S4K, SkCode::S4K, None)
            .unwrap();
        vc.complete_promotion(&cmd0, &mut res);
        vc.set_slot_body_bytes(0, SMALL);

        vc.seed_expert(1, 20, 40.0, 6);
        let blocked_age0 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        for _ in 0..3 {
            vc.advance_step();
        }
        let blocked_age3 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        vc.advance_step();
        let reclaimed_age4 = vc.try_promote_eid_with_active(
            1,
            20,
            &mut res,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            blocked_age0.is_none()
                && blocked_age3.is_none()
                && reclaimed_age4
                    .as_ref()
                    .is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 10))),
            "min_evict_age=4 protects freshly promoted decode slot until step_count-ready_step >= 4",
            || format!("age0={blocked_age0:?} age3={blocked_age3:?} age4={reclaimed_age4:?}"),
        )?;

        let mut vc_den = AdaptiveVcache::new_with_slots(2, vec![8192], vec![LARGE], 8192);
        vc_den.enable_wave8_policy();
        vc_den.set_min_evict_age(0);
        let mut res_den = vec![None; 2 * HY4_E];
        vc_den.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
        res_den[1] = Some(GpuExpertEntry {
            dev_offset: 8192,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: 0,
        });
        vc_den.set_slot_body_bytes(0, SMALL);
        vc_den.seed_expert(0, 1, 10.0, 4);
        vc_den.seed_expert(1, 2, 7.5, 4);
        let density_reclaim = vc_den.try_promote_eid_with_active(
            1,
            2,
            &mut res_den,
            LARGE,
            1024,
            SkCode::S8K,
            SkCode::S8K,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            11,
            density_reclaim
                .as_ref()
                .is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1))),
            "byte_normalized_cross_class allows 6 MiB expert (score 7.5) to reclaim large slot from 3 MiB spillover (score 10.0)",
            || format!("reclaim={density_reclaim:?}"),
        )?;

        let mut vc_sp = AdaptiveVcache::new(2, 2, SMALL, 8192);
        vc_sp.enable_wave8_policy();
        let tok0 = vc_sp.token_count();
        vc_sp.begin_spec_verify();
        vc_sp.record_spec_row_access(0, 0, 10, 1.0, None);
        vc_sp.record_spec_row_access(1, 0, 11, 1.0, None);
        vc_sp.record_spec_row_access(2, 0, 12, 1.0, None);
        vc_sp.record_spec_row_access(3, 0, 13, 1.0, None);
        let anchor_immediate = vc_sp.score(0, 10) > 0.5;
        let pending_hidden =
            vc_sp.score(0, 11) == 0.0 && vc_sp.score(0, 12) == 0.0 && vc_sp.score(0, 13) == 0.0;
        vc_sp.commit_spec_verify(1);
        let post_commit_ok = vc_sp.score(0, 11) > 0.5
            && vc_sp.score(0, 12) == 0.0
            && vc_sp.score(0, 13) == 0.0
            && vc_sp.long_score(0, 12) == 0.0
            && vc_sp.token_count() == tok0 + 2;
        vc_sp.begin_spec_verify();
        vc_sp.record_spec_row_access(1, 0, 14, 1.0, None);
        vc_sp.abort_spec_verify();
        let post_abort_ok = vc_sp.score(0, 14) == 0.0 && vc_sp.token_count() == tok0 + 2;
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            anchor_immediate && pending_hidden && post_commit_ok && post_abort_ok,
            "begin/record/commit/abort_spec_verify isolates rejected draft rows from vcache scores and advances by 1+accepted",
            || {
                format!(
                    "imm={anchor_immediate} hid={pending_hidden} com={post_commit_ok} ab={post_abort_ok}"
                )
            },
        )?;
        checks += 3;
    }

    let n_layers = 4usize;
    let layout = [SMALL, SMALL, MID, MID, MID, LARGE, LARGE, LARGE];
    let mut slot_offsets = Vec::with_capacity(layout.len());
    let mut slot_caps = Vec::with_capacity(layout.len());
    let mut cursor = 8192usize;
    for &cap in &layout {
        slot_offsets.push(cursor);
        slot_caps.push(cap);
        cursor += cap;
    }
    let mut exp_bytes = vec![SMALL; n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            exp_bytes[ml * HY4_E + eid] = if eid < 16 {
                SMALL
            } else if eid < 48 {
                MID
            } else {
                LARGE
            };
        }
    }
    let mut vc = AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    vc.enable_wave8_policy();
    let mut res = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let bsz = exp_bytes[ml * HY4_E + eid];
        let c = if bsz == SMALL {
            SkCode::S4K
        } else if bsz == MID {
            SkCode::S5K
        } else {
            SkCode::S8K
        };
        Some((bsz, 1024, c, c))
    };

    let sim_ticks = ticks.clamp(32, 80);
    for t in 0..sim_ticks {
        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 3) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut res);
            vc.set_slot_body_bytes(cmd.vslot, exp_bytes[cmd.ml * HY4_E + cmd.eid]);
        }
        let ml = rng.next_usize(n_layers);
        let mut misses = Vec::new();
        if t % 3 == 0 {
            vc.begin_spec_verify();
            for row in 0..4usize {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.record_spec_row_access(row, ml, eid, 0.7, slot);
                if row == 0 && slot.is_none() {
                    misses.push((eid, 0.7f32));
                }
            }
            let acc = rng.next_usize(4);
            vc.commit_spec_verify(acc);
        } else {
            let bt = if t % 5 == 0 { 4 } else { 8 };
            for _ in 0..6 {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.touch_decode_hit(ml, eid, 0.8, slot);
                if slot.is_none() {
                    misses.push((eid, 0.8f32));
                }
            }
            vc.advance_step_tokens(bt);
        }
        let cmds = vc.plan_layer_promotions_with_active(
            ml,
            &misses,
            &mut res,
            meta_of,
            VPROM_MAX_PER_LAYER,
            None,
        );
        for cmd in cmds {
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((cmd.vslot as u64) << 16)
                ^ ((cmd.ml as u64) << 8)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }
        audit_hy4_vcache_state(
            scenario,
            seed,
            100 + t,
            &vc,
            &res,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            1000.0,
        )?;
    }
    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut res);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &res,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        1000.0,
    )?;
    trace_hash ^= vc.token_count() ^ (vc.promotes_total << 24);
    checks += 2;
    Ok((checks, trace_hash))
}

fn run_hy4_w8_vram_budget_and_scratch_alias_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_vram_budget_and_scratch_alias_disjoint_lifetimes";
    let mut rng = SimRng::new(seed ^ 0x4748_72A1);
    let mut checks = 0u64;

    const MIB: usize = 1024 * 1024;
    let tracks: [(&str, usize, usize, usize); 4] = [
        ("hy4-sq96-off", 5_754 * MIB, 0, VRAM_RESERVE_OFF_BYTES),
        ("hy4-sq96-dfly2", 5_754 * MIB, 423 * MIB, VRAM_RESERVE_DFLY2_BYTES),
        ("hy4-sq128-off", 7_002 * MIB, 0, VRAM_RESERVE_OFF_BYTES),
        ("hy4-sq128-dfly2", 7_002 * MIB, 423 * MIB, VRAM_RESERVE_DFLY2_BYTES),
    ];
    for (ti, &(name, trunk, dfly, reserve)) in tracks.iter().enumerate() {
        let inp = Hy4VramBudgetInput {
            trunk_bytes: trunk,
            dsa_kv_bytes: 768 * MIB,
            swa_kv_bytes: 120 * MIB,
            scratch_bytes: 310 * MIB,
            dfly_bytes: dfly,
            pcie_scratch_bytes: 12 * MIB,
            cuda_runtime_reserve_bytes: reserve,
            requested_experts_mib: 16_000,
            peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
        };
        let plan = plan_hy4_vram_budget(&inp).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, ti as u64, "plan_hy4_vram_budget", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            plan.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                && VRAM_DEFAULT_PEAK_CAP_BYTES == VRAM_SAFE_PEAK_TARGET_BYTES
                && VRAM_DEFAULT_SPLIT_W_F16
                && VRAM_RESERVE_OFF_BYTES == 436 * MIB
                && VRAM_RESERVE_DFLY2_BYTES == 496 * MIB
                && plan.projected_peak_bytes < VRAM_WATCHDOG_CAP_BYTES
                && plan.watchdog_headroom_bytes == VRAM_WATCHDOG_CAP_BYTES - plan.projected_peak_bytes
                && plan.watchdog_headroom_bytes >= 64 * MIB
                && plan.expert_budget_bytes > 10_000 * MIB,
            "plan_hy4_vram_budget caps all 4 Hy4 tracks <= 21,440 MiB safe target with >= 64 MiB watchdog headroom",
            || format!("track={name} plan={plan:?}"),
        )?;
        checks += 1;
    }

    let over_inp = Hy4VramBudgetInput {
        trunk_bytes: 21_200 * MIB,
        dsa_kv_bytes: 512 * MIB,
        swa_kv_bytes: 128 * MIB,
        scratch_bytes: 256 * MIB,
        dfly_bytes: 0,
        pcie_scratch_bytes: 16 * MIB,
        cuda_runtime_reserve_bytes: VRAM_RESERVE_OFF_BYTES,
        requested_experts_mib: 1024,
        peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        plan_hy4_vram_budget(&over_inp).is_err(),
        "plan_hy4_vram_budget rejects fixed VRAM exceeding safe cap",
        || "expected Err on over-budget input".to_string(),
    )?;
    checks += 1;

    for &split_w_f16 in &[false, true] {
        for &pcie_slot in &[4_890_624usize, 6_070_272usize] {
            let layout = Hy4ScratchAliasLayout::new(
                MAX_PREFILL_CHUNK,
                3072,
                64,
                9216,
                131_072,
                28_311_552,
                pcie_slot,
                split_w_f16,
            );
            let verify_res = layout.verify_disjoint_lifetimes();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + (split_w_f16 as u64) * 2 + ((pcie_slot > 5_000_000) as u64),
                verify_res.is_ok()
                    && layout.pcie_aliased_in_qb
                    && layout.saved_bytes >= 50 * MIB
                    && layout.aliased_total_bytes + layout.saved_bytes == layout.unaliased_total_bytes,
                "Hy4ScratchAliasLayout (max_nh=64) aliases PCIe scratch in QB, verifies zero overlap across all 11 phases, and saves >= 50 MiB",
                || format!("split={split_w_f16} pcie={pcie_slot} qb_alias={} res={verify_res:?} saved={}", layout.pcie_aliased_in_qb, layout.saved_bytes),
            )?;
            checks += 1;
        }
    }

    for k in 0..8u64 {
        let split = (k & 1) == 1;
        let max_nh = if rng.chance(1, 2) { 32 } else { 64 };
        let pcie = rng.range_usize(2_000_000, 12_000_000);
        let w_elems = rng.range_usize(12_000_000, 36_000_000);
        let layout = Hy4ScratchAliasLayout::new(
            MAX_PREFILL_CHUNK,
            3072,
            max_nh,
            9216,
            131_072,
            w_elems,
            pcie,
            split,
        );
        let vr = layout.verify_disjoint_lifetimes();
        check_invariant(
            SUITE,
            scenario,
            seed,
            40 + k,
            vr.is_ok()
                && layout.aliased_total_bytes + layout.saved_bytes == layout.unaliased_total_bytes,
            "randomized Hy4ScratchAliasLayout preserves disjoint lifetimes and exact byte accounting",
            || format!("k={k} vr={vr:?}"),
        )?;
    }
    checks += 1;

    Ok(checks)
}

fn run_hy4_w8_dfly_adaptive_controller_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_dfly_adaptive_controller_dst";
    let mut rng = SimRng::new(seed ^ 0x4748_DF12);
    let mut checks = 0u64;

    let mut det = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.55,
        true,
    );
    let act_det = det.plan_pre_draft(0, &[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5], 6, DFLY_KMAX);
    let j1_det = det.decide_after_j1(0.60, 3);
    let j1_det_abort = det.decide_after_j1(0.40, 3);
    let k_det = det.select_post_draft_k(&[0.80, 0.60, 0.40, 0.90]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        act_det == DflyPreDraftAction::RunDfly { k_req: 3, min_conf_j1: 0.55 }
            && !j1_det.abort_all
            && j1_det.lm_head_rows == 3
            && j1_det_abort.abort_all
            && j1_det_abort.lm_head_rows == 0
            && k_det == 2,
        "DflyAdaptiveController deterministic freeze preserves exact legacy threshold behavior",
        || format!("act={act_det:?} j1={j1_det:?} ab={j1_det_abort:?} k={k_det}"),
    )?;
    checks += 1;

    let mut ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.45,
        false,
    );
    let rep_hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40, 50, 60];
    let suf_act = ctrl.plan_pre_draft(1, &rep_hist, 70, DFLY_KMAX);
    let suf_ok = matches!(suf_act, DflyPreDraftAction::SuffixDraft(sm) if sm.len >= 1 && sm.tokens[0] == 80);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        suf_ok && ctrl.suffix_drafts_total == 1,
        "DflyAdaptiveController triggers SuffixDraft cascade on >=6-token repeating suffix",
        || format!("suf_act={suf_act:?} total={}", ctrl.suffix_drafts_total),
    )?;

    ctrl.reset_slot(1);
    for _ in 0..8 {
        ctrl.observe_step(3, 0, &[0.55, 0.50, 0.48], 4, 48.0, 3.0, 3.6, false);
    }
    let skip_act = ctrl.plan_pre_draft(1, &[1, 2, 3, 4], 5, DFLY_KMAX);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        skip_act == DflyPreDraftAction::Skip && ctrl.entropy_skips_total >= 1,
        "DflyAdaptiveController gates off drafting via entropy/zero-accept cooldown",
        || format!("skip_act={skip_act:?} skips={}", ctrl.entropy_skips_total),
    )?;

    let mut ctrl2 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    for _ in 0..6 {
        ctrl2.observe_step(1, 1, &[0.90], 1, 30.0, 2.0, 0.3, false);
        ctrl2.observe_step(1, 1, &[0.90], 2, 42.0, 2.0, 0.3, false);
        ctrl2.observe_step(2, 2, &[0.90, 0.90], 3, 95.0, 2.0, 0.3, false);
    }
    let dec_abort_low = ctrl2.decide_after_j1(0.25, 3);
    let dec_abort_roi = ctrl2.decide_after_j1(0.32, 3);
    let dec_one_row = ctrl2.decide_after_j1(0.85, 3);
    let k_hi = ctrl2.select_post_draft_k(&[0.95, 0.92, 0.90]);
    let k_lo = ctrl2.select_post_draft_k(&[0.20, 0.95]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        dec_abort_low.abort_all
            && dec_abort_roi.abort_all
            && !dec_one_row.abort_all
            && dec_one_row.lm_head_rows == 1
            && k_hi >= 1
            && k_lo == 0,
        "decide_after_j1 enforces threshold abort, ROI abort, and 1-row lm_head cap; select_post_draft_k respects cost curve",
        || format!("low={dec_abort_low:?} roi={dec_abort_roi:?} one={dec_one_row:?} k_hi={k_hi} k_lo={k_lo}"),
    )?;

    for c in 2..=4usize {
        let thr = ctrl2.min_batched_k1_conf(c, 0.8 + rng.next_f32() * 1.5);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + c as u64,
            thr.is_finite() && (0.45..=0.95).contains(&thr),
            "min_batched_k1_conf returns finite clamped threshold in [0.45, 0.95]",
            || format!("c={c} thr={thr}"),
        )?;
    }
    checks += 4;
    Ok(checks)
}

fn run_hy4_w9a_dfly_isolation_and_roi_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w9a_dfly_cost_isolation_and_batched_roi_dst";
    let mut rng = SimRng::new(seed ^ 0x4749_DF12);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_SINGLE_MAX_VERIFY_M == 6
            && (DFLY_J1_SINGLE_ROW_MIN_P1 - 0.45).abs() < 1e-6
            && DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[1] == 1.0
            && DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[8] > DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS[4],
        "Wave-9A DFly2 constants match single-slot M<=6 cap and monotonic batched priors",
        || {
            format!(
                "max_m={DFLY_SINGLE_MAX_VERIFY_M} p1={DFLY_J1_SINGLE_ROW_MIN_P1} priors={DFLY_HY4_BATCHED_VERIFY_PRIOR_RATIOS:?}"
            )
        },
    )?;
    checks += 1;

    let mut ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    let single_ms = [0.0f32, 31.0, 41.0, 50.0, 60.0, 68.0, 76.0];
    for _ in 0..8 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            ctrl.observe_single_verify_ms(m, single_ms[m]);
        }
        ctrl.cost_tracker.observe_draft_ms(3.0);
    }
    let mut single_snap = [0u32; DFLY_SINGLE_MAX_VERIFY_M + 1];
    for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
        single_snap[m] = ctrl.single_cost_tracker().cost_ms(m).to_bits();
    }
    let batched_m4_before = ctrl.batched_cost_tracker().cost_ms(4);
    for _ in 0..12 {
        ctrl.observe_batched_verify_ms(4, 92.0 + rng.next_f32() * 4.0);
        ctrl.observe_batched_verify_ms(6, 124.0 + rng.next_f32() * 4.0);
        ctrl.observe_batched_verify_ms(8, 158.0 + rng.next_f32() * 6.0);
        ctrl.observe_single_verify_ms(7, 210.0);
        ctrl.observe_single_verify_ms(8, 260.0);
    }
    let mut single_isolated = true;
    for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
        if ctrl.single_cost_tracker().cost_ms(m).to_bits() != single_snap[m] {
            single_isolated = false;
        }
    }
    let batched_m4_after = ctrl.batched_cost_tracker().cost_ms(4);
    let k_after_batch = ctrl.select_post_draft_k(&[0.86, 0.84, 0.82, 0.80, 0.78]);
    let single_m1_before = ctrl.single_cost_tracker().cost_ms(1);
    let batched_m1_before = ctrl.batched_cost_tracker().cost_ms(1);
    for _ in 0..6 {
        ctrl.observe_single_verify_ms(1, 28.0);
    }
    let m1_synced = ctrl.single_cost_tracker().cost_ms(1) < single_m1_before
        && ctrl.batched_cost_tracker().cost_ms(1) < batched_m1_before
        && (ctrl.single_cost_tracker().cost_ms(1) - ctrl.batched_cost_tracker().cost_ms(1)).abs()
            < 1e-4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        single_isolated
            && batched_m4_after > batched_m4_before
            && batched_m4_after > ctrl.single_cost_tracker().cost_ms(4) + 15.0
            && k_after_batch >= 3
            && m1_synced,
        "single_cost_tracker is strictly isolated from c>=2 batched verify_ms and m>6 while m=1 anchors both trackers",
        || {
            format!(
                "iso={single_isolated} bm4=({batched_m4_before:.2}->{batched_m4_after:.2}) sm4={:.2} k={k_after_batch} m1_sync={m1_synced}",
                ctrl.single_cost_tracker().cost_ms(4)
            )
        },
    )?;
    checks += 1;

    let mut j1_ctrl = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    for _ in 0..6 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            j1_ctrl.observe_single_verify_ms(m, single_ms[m]);
        }
        j1_ctrl.cost_tracker.observe_draft_ms(3.0);
    }
    let dec_hi = j1_ctrl.decide_after_j1(0.75, 5);
    let dec_top = j1_ctrl.decide_after_j1(0.92, 5);
    let dec_mid = j1_ctrl.decide_after_j1(0.42, 5);
    let mut ab_ok = true;
    for _ in 0..3 {
        let ab = j1_ctrl.decide_after_j1(0.20, 5);
        if !ab.abort_all || ab.lm_head_rows != 0 {
            ab_ok = false;
        }
    }
    let skip1 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4], 5, DFLY_KMAX);
    let skip2 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4, 5], 6, DFLY_KMAX);
    let rec3 = j1_ctrl.plan_pre_draft(7, &[1, 2, 3, 4, 5, 6], 7, DFLY_KMAX);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        !dec_hi.abort_all
            && dec_hi.lm_head_rows >= 2
            && !dec_top.abort_all
            && dec_top.lm_head_rows == 5
            && !dec_mid.abort_all
            && dec_mid.lm_head_rows == 1
            && ab_ok
            && j1_ctrl.j1_aborts_total == 3
            && skip1 == DflyPreDraftAction::Skip
            && skip2 == DflyPreDraftAction::Skip
            && matches!(rec3, DflyPreDraftAction::RunDfly { k_req, .. } if k_req >= 1),
        "decide_after_j1 graduates rows across p1>=0.45..0.92, caps to 1 row when p1<0.45, and 3 consecutive j1 aborts trigger 2-step skip + recovery",
        || {
            format!(
                "hi={dec_hi:?} top={dec_top:?} mid={dec_mid:?} ab_ok={ab_ok} aborts={} s1={skip1:?} s2={skip2:?} r3={rec3:?}",
                j1_ctrl.j1_aborts_total
            )
        },
    )?;
    checks += 1;

    let mut det_ctrl = DflyAdaptiveController::new(3, 5, 0.40, true);
    let det_disallowed = (2..=4).all(|c| !det_ctrl.allow_batched_dfly(c));
    let mut roi_ctrl = DflyAdaptiveController::new(3, 5, 0.40, false);
    let oob_disallowed = !roi_ctrl.allow_batched_dfly(0)
        && !roi_ctrl.allow_batched_dfly(1)
        && !roi_ctrl.allow_batched_dfly(5);
    let init_allowed = (2..=4).all(|c| roi_ctrl.allow_batched_dfly(c));
    for _ in 0..8 {
        roi_ctrl.observe_batched_verify_ms(4, 80.0);
    }
    for _ in 0..5 {
        roi_ctrl.observe_batched_spec_outcome(4, 8, 132.0, 6.0, 4, 1);
    }
    let bad_gain = roi_ctrl.batched_net_gain_ms_per_tok(4);
    let mut cd_skips = 0usize;
    for _ in 0..8 {
        if !roi_ctrl.allow_batched_dfly(4) {
            cd_skips += 1;
        }
    }
    let clean_probe = roi_ctrl.allow_batched_dfly(4);
    for _ in 0..6 {
        roi_ctrl.observe_batched_spec_outcome(4, 7, 90.0, 1.5, 4, 3);
    }
    let good_gain = roi_ctrl.batched_net_gain_ms_per_tok(4);
    let stays_allowed = roi_ctrl.allow_batched_dfly(4);
    let suf_thr_ok = (2..=4).all(|c| {
        let p = roi_ctrl.batched_suffix_min_accept(c);
        p.is_finite() && (0.35..=0.96).contains(&p)
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        det_disallowed
            && oob_disallowed
            && init_allowed
            && bad_gain < -0.05
            && cd_skips == 8
            && roi_ctrl.batched_dfly_roi_skips >= 8
            && clean_probe
            && good_gain > 0.0
            && stays_allowed
            && suf_thr_ok,
        "allow_batched_dfly enforces deterministic/bounds guards, enters 8-step cooldown on negative ROI, resets on clean probe, and stays active on positive ROI",
        || {
            format!(
                "det={det_disallowed} oob={oob_disallowed} init={init_allowed} bad={bad_gain:.3} cd={cd_skips} skips={} probe={clean_probe} good={good_gain:.3} stay={stays_allowed}",
                roi_ctrl.batched_dfly_roi_skips
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn run_hy4_w9a_vcache_policy_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w9a_vcache_batch_decay_budget_early_exit_dst";
    let mut rng = SimRng::new(seed ^ 0x4749_CACE);
    let mut checks = 0u64;
    let mut trace_hash = 0x5A5A_99A1_u64 ^ seed;

    let mut vc_w8 = AdaptiveVcache::new(2, 4, 4096, 4096);
    vc_w8.enable_wave8_policy();
    let mut vc_w9 = AdaptiveVcache::new(2, 4, 4096, 4096);
    vc_w9.enable_wave9_policy();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        (vc_w8.long_decay() - VCACHE_LONG_DECAY).abs() < 1e-12
            && (vc_w8.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
            && vc_w8.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
            && (vc_w9.long_decay() - VCACHE_LONG_DECAY).abs() < 1e-12
            && (vc_w9.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
            && vc_w9.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
            && vc_w9.step_swap_budget() == usize::MAX
            && vc_w9.byte_normalized_cross_class()
            && VCACHE_PREFILL_D2D_MIN_CNT == 8,
        "enable_wave9_policy configures non-starving Wave-9 defaults while enable_wave8_policy preserves legacy Wave-8 defaults",
        || {
            format!(
                "w8=({}, {}, {}) w9=({}, {}, {}, {})",
                vc_w8.long_decay(),
                vc_w8.hyst_steady(),
                vc_w8.min_evict_age(),
                vc_w9.long_decay(),
                vc_w9.hyst_steady(),
                vc_w9.min_evict_age(),
                vc_w9.step_swap_budget()
            )
        },
    )?;
    checks += 1;

    let mut vc_s = AdaptiveVcache::new(1, 4, 4096, 4096);
    let mut vc_t = AdaptiveVcache::new(1, 4, 4096, 4096);
    let mut vc_b = AdaptiveVcache::new(1, 4, 4096, 4096);
    vc_s.enable_wave9_policy();
    vc_t.enable_wave9_policy();
    vc_b.enable_wave9_policy();
    vc_s.seed_expert(0, 1, 10.0, 2);
    vc_t.seed_expert(0, 1, 10.0, 2);
    vc_b.seed_expert(0, 1, 10.0, 2);
    vc_s.seed_expert_long(0, 1, 10.0);
    vc_t.seed_expert_long(0, 1, 10.0);
    vc_b.seed_expert_long(0, 1, 10.0);
    let mut exp_b_short = 10.0f64;
    let mut exp_b_long = 10.0f64;
    let eff_exp8 = (8.0f64 / 8.0f64.sqrt()).clamp(1.0, 4.0);
    for _ in 0..30 {
        vc_s.advance_step_batch(8, 1);
        vc_t.advance_step_tokens(8);
        vc_b.advance_step_batch(8, 8);
        exp_b_short *= VCACHE_DECAY.powf(eff_exp8);
        exp_b_long *= VCACHE_LONG_DECAY.powi(8);
    }
    let single_bit_eq = vc_s.score(0, 1).to_bits() == vc_t.score(0, 1).to_bits()
        && vc_s.long_score(0, 1).to_bits() == vc_t.long_score(0, 1).to_bits();
    let batch_short_err = (vc_b.score(0, 1) as f64 - exp_b_short).abs();
    let batch_long_err = (vc_b.long_score(0, 1) as f64 - exp_b_long).abs();
    let admit_c8 = vc_b.admit_min_hits();
    let halve_u_b = vc_b.hit_halve_units();
    let halve_u_s = vc_s.hit_halve_units();
    let tok_cnt_b = vc_b.token_count();
    vc_b.set_batch_concurrency(1);
    let c1_fast_ok = (vc_b.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_b.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_b.step_swap_budget() == usize::MAX
        && vc_b.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_b.set_batch_concurrency(2);
    let c2_nonstarving_ok = (vc_b.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_b.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_b.step_swap_budget() == usize::MAX
        && vc_b.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    let admit_c2 = vc_b.admit_min_hits();
    vc_b.set_batch_concurrency(4);
    let admit_c4 = vc_b.admit_min_hits();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        single_bit_eq
            && batch_short_err < 1e-4
            && batch_long_err < 1e-4
            && vc_b.score(0, 1) > vc_t.score(0, 1) * 1.5
            && c1_fast_ok
            && c2_nonstarving_ok
            && admit_c8 == VCACHE_ADMIT_MIN_HITS
            && admit_c4 == VCACHE_ADMIT_MIN_HITS
            && admit_c2 == VCACHE_ADMIT_MIN_HITS
            && halve_u_b == 30
            && halve_u_s == 240
            && tok_cnt_b == 240,
        "advance_step_batch matches f64 sqrt-softened decay oracle, keeps non-starving thresholds across c1/c4/c8, and scales hit_halve_units by distinct_seqs",
        || {
            format!(
                "eq={single_bit_eq} err=({batch_short_err:.3e},{batch_long_err:.3e}) sc_b={:.3} sc_t={:.3} c1={c1_fast_ok} c2={c2_nonstarving_ok} admit=({admit_c2},{admit_c4},{admit_c8}) hu=({halve_u_b},{halve_u_s}) tok={tok_cnt_b}",
                vc_b.score(0, 1),
                vc_t.score(0, 1)
            )
        },
    )?;
    checks += 1;

    let caps12: Vec<usize> = (1..=12usize).map(|k| k * 4096).collect();
    let mut offs12 = Vec::with_capacity(12);
    let mut off_cur12 = 4096usize;
    for &c in &caps12 {
        offs12.push(off_cur12);
        off_cur12 += c;
    }
    let mut vc12 = AdaptiveVcache::new_with_slots(2, offs12.clone(), caps12.clone(), 4096);
    vc12.enable_wave9_policy();
    let mut res12: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    for s in 0..12usize {
        vc12.slots[s] = VcacheSlotState::Ready { ml: 0, eid: s };
        res12[s] = Some(GpuExpertEntry {
            dev_offset: offs12[s],
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: s as i32,
        });
        vc12.seed_expert(0, s, 0.05, 2);
        vc12.set_slot_body_bytes(s, caps12[s]);
    }
    vc12.sync_free_slots();
    vc12.seed_expert(1, 9, 40.0, 4);
    let cmds12 = vc12.plan_layer_promotions(
        1,
        &[(9, 1.0)],
        &mut res12,
        |_, _| Some((11 * 4096, 1024, SkCode::S8K, SkCode::S8K)),
        1,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        cmds12.len() == 1 && cmds12[0].vslot == 10 && cmds12[0].dev_offset == offs12[10],
        "12-distinct-size-class vcache selects exact class slot without >8 class overflow",
        || format!("cmds={:?}", cmds12.iter().map(|c| (c.vslot, c.dev_offset)).collect::<Vec<_>>()),
    )?;
    checks += 1;

    let mut vc_reg = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_reg.enable_wave9_policy();
    vc_reg.set_step_regime(1, true);
    let pf_regime_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.advance_step_prefill();
    let pf_after_adv_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX;
    vc_reg.set_step_regime(4, true);
    let pf4_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.set_step_regime(4, false);
    let batch4_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    vc_reg.set_step_regime(1, false);
    let dec_regime_ok = (vc_reg.hyst_steady() - VCACHE_HYST_STEADY).abs() < 1e-6
        && vc_reg.min_evict_age() == VCACHE_DEFAULT_MIN_EVICT_AGE
        && vc_reg.step_swap_budget() == usize::MAX
        && vc_reg.admit_min_hits() == VCACHE_ADMIT_MIN_HITS;
    check_invariant(
        SUITE,
        scenario,
        seed,
        16,
        pf_regime_ok && pf_after_adv_ok && pf4_ok && batch4_ok && dec_regime_ok,
        "set_step_regime keeps non-starving adaptation across prefill, c1, and batched decode",
        || format!("pf={pf_regime_ok} adv={pf_after_adv_ok} pf4={pf4_ok} b4={batch4_ok} dec={dec_regime_ok}"),
    )?;
    checks += 1;

    let mut vc_hot = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_hot.enable_wave9_policy();
    vc_hot.set_step_regime(1, true);
    let mut res_hot: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_hot.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    res_hot[1] = Some(GpuExpertEntry {
        dev_offset: 4096,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S4K,
        vcache_slot: 0,
    });
    vc_hot.sync_free_slots();
    vc_hot.seed_expert(0, 1, 20.0, 4);
    vc_hot.record_prefill_chunk_access(0, 1, 64, Some(0));
    vc_hot.seed_expert(1, 2, 12.0, 4);
    let evicted_hot = vc_hot.try_promote_prefill_eid_with_active(
        1,
        2,
        &mut res_hot,
        4096,
        1024,
        SkCode::S4K,
        SkCode::S4K,
        None,
    );
    let hot_prefill_only = vc_hot.slot_is_prefill_only(0);
    let mut vc_cold = AdaptiveVcache::new(2, 1, 4096, 4096);
    vc_cold.enable_wave9_policy();
    vc_cold.set_step_regime(1, true);
    let mut res_cold: Vec<Option<GpuExpertEntry>> = vec![None; 2 * HY4_E];
    vc_cold.slots[0] = VcacheSlotState::Ready { ml: 0, eid: 1 };
    res_cold[1] = Some(GpuExpertEntry {
        dev_offset: 4096,
        dn_off: 1024,
        gu_code: SkCode::S4K,
        dn_code: SkCode::S4K,
        vcache_slot: 0,
    });
    vc_cold.sync_free_slots();
    vc_cold.seed_expert(0, 1, 20.0, 4);
    vc_cold.record_prefill_chunk_access(0, 1, 4, Some(0));
    vc_cold.seed_expert(1, 2, 12.0, 4);
    let evicted_cold = vc_cold.try_promote_prefill_eid_with_active(
        1,
        2,
        &mut res_cold,
        4096,
        1024,
        SkCode::S4K,
        SkCode::S4K,
        None,
    );
    let cold_prefill_only = vc_cold.slot_is_prefill_only(0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        evicted_hot.is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1)))
            && hot_prefill_only
            && evicted_cold.is_some_and(|c| c.vslot == 0 && c.evicted == Some((0, 1)))
            && cold_prefill_only,
        "decode slots under for_prefill=true uniformly evict at Wave-8 0.10x discount and convert to prefill-only tier",
        || {
            format!(
                "hot=({:?},{hot_prefill_only}) cold=({:?},{cold_prefill_only})",
                evicted_hot.map(|c| c.evicted),
                evicted_cold.map(|c| c.evicted)
            )
        },
    )?;
    checks += 1;

    let mut vc_bud = AdaptiveVcache::new(24, 24, 4096, 4096);
    vc_bud.enable_wave9_policy();
    vc_bud.set_step_swap_budget(VCACHE_STEP_SWAP_BUDGET);
    let mut res_bud: Vec<Option<GpuExpertEntry>> = vec![None; 24 * HY4_E];
    for s in 0..24usize {
        let idx = s * HY4_E;
        vc_bud.slots[s] = VcacheSlotState::Ready { ml: s, eid: 0 };
        res_bud[idx] = Some(GpuExpertEntry {
            dev_offset: 4096 + s * 4096,
            dn_off: 1024,
            gu_code: SkCode::S4K,
            dn_code: SkCode::S4K,
            vcache_slot: s as i32,
        });
        vc_bud.seed_expert(s, 0, 0.1, 2);
    }
    vc_bud.sync_free_slots();
    let free_after_fill = vc_bud.n_free_slots();
    let unadmitted = vc_bud.plan_layer_promotions(
        0,
        &[(5, 1.0)],
        &mut res_bud,
        |_, _| Some((4096, 1024, SkCode::S4K, SkCode::S4K)),
        2,
    );
    let mut total_planned = 0usize;
    let mut post_cap_cmds = 0usize;
    for ml in 0..24usize {
        vc_bud.seed_expert(ml, 7, 50.0, 4);
        let cmds = vc_bud.plan_layer_promotions(
            ml,
            &[(7, 1.0)],
            &mut res_bud,
            |_, _| Some((4096, 1024, SkCode::S4K, SkCode::S4K)),
            1,
        );
        if total_planned >= VCACHE_STEP_SWAP_BUDGET {
            post_cap_cmds += cmds.len();
        }
        total_planned += cmds.len();
    }
    let used_at_cap = vc_bud.step_swaps_used();
    let rem_at_cap = vc_bud.remaining_step_swap_budget();
    vc_bud.reset_step_swap_budget();
    let rem_after_reset = vc_bud.remaining_step_swap_budget();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        free_after_fill == 0
            && unadmitted.is_empty()
            && total_planned == VCACHE_STEP_SWAP_BUDGET
            && used_at_cap == VCACHE_STEP_SWAP_BUDGET
            && rem_at_cap == 0
            && post_cap_cmds == 0
            && rem_after_reset == VCACHE_STEP_SWAP_BUDGET,
        "Wave-9 vcache enforces n_free_slots==0 early exit, global step_swap_budget=16 cap across layers, and clean budget reset",
        || {
            format!(
                "free={free_after_fill} unad={} tot={total_planned} used={used_at_cap} rem={rem_at_cap} post={post_cap_cmds} reset={rem_after_reset}",
                unadmitted.len()
            )
        },
    )?;
    checks += 1;

    let caps = vec![4096usize, 8192, 12288, 16384];
    let offs = vec![4096usize, 8192, 16384, 28672];
    let mut vc_rat = AdaptiveVcache::new_with_slots(1, offs, caps.clone(), 4096);
    let body_cases = [0usize, 3072, 12288, 20000];
    let mut ratio_ok = true;
    for (s, (&cap, &bb)) in caps.iter().zip(body_cases.iter()).enumerate() {
        vc_rat.set_slot_body_bytes(s, bb);
        let exp = (bb.clamp(1, cap) as f32) / (cap as f32);
        if vc_rat.slot_byte_ratio(s).to_bits() != exp.to_bits() {
            ratio_ok = false;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        ratio_ok && vc_rat.slot_byte_ratio(99) == 1.0,
        "precomputed slot_byte_ratio matches exact clamped body_bytes/cap bit-for-bit across edge sizes",
        || format!("ratio_ok={ratio_ok}"),
    )?;
    checks += 1;

    const SMALL: usize = 4096;
    const MID: usize = 8192;
    const LARGE: usize = 12288;
    let n_layers = 4usize;
    let slot_caps = vec![
        SMALL, SMALL, SMALL, SMALL, MID, MID, MID, MID, LARGE, LARGE, LARGE, LARGE,
    ];
    let mut slot_offsets = Vec::with_capacity(slot_caps.len());
    let mut cur = 8192usize;
    for &c in &slot_caps {
        slot_offsets.push(cur);
        cur += c;
    }
    let mut exp_bytes = vec![SMALL; n_layers * HY4_E];
    for ml in 0..n_layers {
        for eid in 0..HY4_E {
            exp_bytes[ml * HY4_E + eid] = if eid < 20 {
                SMALL
            } else if eid < 48 {
                MID
            } else {
                LARGE
            };
        }
    }
    let mut vc =
        AdaptiveVcache::new_with_slots(n_layers, slot_offsets.clone(), slot_caps.clone(), 8192);
    vc.enable_wave9_policy();
    vc.set_step_swap_budget(3);
    let mut res = vec![None; n_layers * HY4_E];
    let mut inflight: Vec<VcachePromoteCmd> = Vec::new();
    let meta_of = |ml: usize, eid: usize| -> Option<(usize, usize, SkCode, SkCode)> {
        let bsz = exp_bytes[ml * HY4_E + eid];
        let c = if bsz == SMALL {
            SkCode::S4K
        } else if bsz == MID {
            SkCode::S5K
        } else {
            SkCode::S8K
        };
        Some((bsz, 1024, c, c))
    };

    let sim_ticks = ticks.clamp(32, 80);
    for t in 0..sim_ticks {
        if !inflight.is_empty() && (t % 2 == 0 || inflight.len() >= 3) {
            let pick = rng.next_usize(inflight.len());
            let cmd = inflight.swap_remove(pick);
            vc.complete_promotion(&cmd, &mut res);
            vc.set_slot_body_bytes(cmd.vslot, exp_bytes[cmd.ml * HY4_E + cmd.eid]);
        }
        let ml = rng.next_usize(n_layers);
        let mut misses = Vec::new();
        if t % 3 == 0 {
            let seqs = 2 + rng.next_usize(3);
            let rows = (seqs * 2).min(8);
            vc.begin_spec_verify();
            for row in 0..rows {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.record_spec_row_access(row, ml, eid, 0.75, slot);
                if row < seqs && slot.is_none() {
                    misses.push((eid, 0.75f32));
                }
            }
            let mask = ((1u32 << seqs) - 1) | ((rng.next_u64() as u32) & ((1u32 << rows) - 1));
            let committed = (mask.count_ones() as usize).max(seqs);
            vc.commit_spec_rows_mask_batch(mask, committed, seqs);
        } else {
            let seqs = match t % 4 {
                0 => 1,
                1 => 4,
                _ => 8,
            };
            for _ in 0..6 {
                let eid = rng.next_usize(80);
                let slot = res[ml * HY4_E + eid].map(|e: GpuExpertEntry| e.vcache_slot as usize);
                vc.touch_decode_hit(ml, eid, 0.8, slot);
                if slot.is_none() {
                    misses.push((eid, 0.8f32));
                }
            }
            vc.advance_step_batch(seqs, seqs);
        }
        let cmds = vc.plan_layer_promotions_with_active(
            ml,
            &misses,
            &mut res,
            meta_of,
            VPROM_MAX_PER_LAYER,
            None,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + t,
            vc.step_swaps_used() <= vc.step_swap_budget(),
            "Wave-9 vcache never exceeds configured step_swap_budget in chaotic mixed-batch DST",
            || format!("t={t} used={} bud={}", vc.step_swaps_used(), vc.step_swap_budget()),
        )?;
        for cmd in cmds {
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((cmd.vslot as u64) << 16)
                ^ ((cmd.ml as u64) << 8)
                ^ (cmd.eid as u64);
            inflight.push(cmd);
        }
        let expected_free = vc
            .slots
            .iter()
            .filter(|st| matches!(st, VcacheSlotState::Free))
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + t,
            vc.n_free_slots() == expected_free,
            "AdaptiveVcache n_free_slots stays exact at every tick",
            || format!("t={t} tracked={} actual={expected_free}", vc.n_free_slots()),
        )?;
        audit_hy4_vcache_state(
            scenario,
            seed,
            300 + t,
            &vc,
            &res,
            &slot_offsets,
            &slot_caps,
            &exp_bytes,
            1000.0,
        )?;
    }
    for cmd in inflight.drain(..) {
        vc.complete_promotion(&cmd, &mut res);
    }
    audit_hy4_vcache_state(
        scenario,
        seed,
        999,
        &vc,
        &res,
        &slot_offsets,
        &slot_caps,
        &exp_bytes,
        1000.0,
    )?;
    trace_hash ^= vc.token_count() ^ (vc.promotes_total << 24) ^ (vc.n_free_slots() as u64);
    checks += 3;
    Ok((checks, trace_hash))
}

fn run_hy4_w8_cpu_moe_prefill_engram_and_rowpool_diff(
    seed: u64,
    exhaustive: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w8_fast_moe_downrow_prefill_engram_pool_rowpool_diff";
    let mut rng = SimRng::new(seed ^ 0x4748_E001);
    let mut checks = 0u64;

    const POP: usize = 40;
    let arena = Hy4ExpertArena::from_synthetic_limit(
        1,
        POP,
        SkCode::S4K,
        SkCode::S6K,
        seed ^ 0x8A12_3456_789A_BCDE,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "synthetic arena", e))?;
    let ref_pool = MoePool::new(4);

    let thread_counts: &[usize] = if exhaustive { &[4, 8, 12] } else { &[8, 12] };
    for &nt in thread_counts {
        let pool = FastMoePool::new(nt);
        let nact_cases: &[usize] = if exhaustive { &[6, 12, 24, 30, 36] } else { &[12, 30, 36] };
        let m_cases: &[usize] = if exhaustive { &[1, 3, 5, 8, 16] } else { &[1, 5, 8] };
        for &nact in nact_cases {
            for &m in m_cases {
                let eff_nact = nact.min(m * HY4_TOPK);
                let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
                let mut eids = vec![-1i32; m * HY4_TOPK];
                let mut ew = vec![0.0f32; m * HY4_TOPK];
                for u in 0..eff_nact {
                    let t = u % m;
                    let s = u / m;
                    eids[t * HY4_TOPK + s] = (u % POP) as i32;
                    ew[t * HY4_TOPK + s] = 0.08 + 0.01 * ((u % 5) as f32);
                }
                for t in 0..m {
                    for s in 0..HY4_TOPK {
                        if eids[t * HY4_TOPK + s] < 0 && s < 4 {
                            eids[t * HY4_TOPK + s] = (s % eff_nact.max(1)) as i32;
                            ew[t * HY4_TOPK + s] = 0.12 + 0.02 * (s as f32);
                        }
                    }
                }
                for &hi in &[true, false] {
                    let mut out_a = vec![0.0f32; m * HY4_D];
                    let mut out_b = vec![0.0f32; m * HY4_D];
                    let mut out_ref = vec![0.0f32; m * HY4_D];
                    pool.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_a, hi, 2);
                    pool.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_b, hi, 2);
                    ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref, hi, 2);
                    let diff = rel_l2_f32(&out_a, &out_ref);
                    let tol = if hi { 1e-4 } else { 5e-4 };
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((nt << 12) | (nact << 6) | (m << 1) | (hi as usize)) as u64,
                        out_a.iter().all(|v| v.is_finite())
                            && out_a
                                .iter()
                                .zip(&out_b)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                            && diff <= tol,
                        "FastMoePool DownRowPlan(128)/LPT/units_per_exp={12,6}/WholeExpert is bit-deterministic and matches MoePool",
                        || format!("nt={nt} nact={eff_nact} m={m} hi={hi} diff={diff:.3e} tol={tol:.3e}"),
                    )?;
                }
            }
        }
        checks += 2;
    }

    let pool12 = FastMoePool::new(12);
    let prefill_ms: &[usize] = if exhaustive { &[257, 516, 1032] } else { &[257, 516] };
    for &m in prefill_ms {
        let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
        let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
        let mut eids = vec![-1i32; m * HY4_TOPK];
        let mut ew = vec![0.0f32; m * HY4_TOPK];
        for t in 0..m {
            for s in 0..4usize {
                eids[t * HY4_TOPK + s] = ((t * 7 + s * 5) % POP) as i32;
                ew[t * HY4_TOPK + s] = 0.25;
            }
        }
        let mut out_f32 = vec![0.0f32; m * HY4_D];
        let mut out_f16 = vec![0.0f32; m * HY4_D];
        let mut out_ref = vec![0.0f32; m * HY4_D];
        pool12.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut out_f32, false, 2);
        pool12.forward_layer_f16(&arena, 0, m, &z_f16, &eids, &ew, &mut out_f16, false, 2);
        ref_pool.forward_layer(&arena, 0, m, &z, &eids, &ew, &mut out_ref, false, 2);
        let diff_f32 = rel_l2_f32(&out_f32, &out_ref);
        let diff_f16 = rel_l2_f32(&out_f16, &out_ref);
        check_invariant(
            SUITE,
            scenario,
            seed,
            500 + m as u64,
            out_f32.iter().all(|v| v.is_finite())
                && out_f16.iter().all(|v| v.is_finite())
                && diff_f32 <= 5e-4
                && diff_f16 <= 1.5e-2,
            "FastMoePool fused prefill (M=4 dot_unpacked_4r_m + single-pass W_down + 2048 lock buckets) matches MoePool",
            || format!("m={m} diff_f32={diff_f32:.3e} diff_f16={diff_f16:.3e}"),
        )?;
        checks += 1;
    }

    {
        let n_pages = 3u64;
        let n_rows = n_pages * ENGRAM_ROWS_PER_PAGE;
        let mut shard = vec![0u8; (1 + n_pages as usize) * STRATA_PAGE_SIZE];
        shard[0..8].copy_from_slice(&STRATA_MAGIC);
        shard[8..12].copy_from_slice(&1u32.to_le_bytes());
        shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
        shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
        for r in 0..n_rows as usize {
            let pg = r / (ENGRAM_ROWS_PER_PAGE as usize);
            let ip = r % (ENGRAM_ROWS_PER_PAGE as usize);
            let off = STRATA_PAGE_SIZE + pg * STRATA_PAGE_SIZE + ip * ENGRAM_ROW_BYTES;
            let sc = 0.05f32 + rng.next_f32() * 0.5;
            shard[off..off + 4].copy_from_slice(&sc.to_le_bytes());
            for k in 0..ENGRAM_ROW_DIM {
                shard[off + 4 + k] = rng.next_u8();
            }
        }
        let sec4_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
        let s4_hdr = 0x10 + 4 * 64;
        shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        shard[s4_hdr + 8..s4_hdr + 16]
            .copy_from_slice(&(n_pages * STRATA_PAGE_SIZE as u64).to_le_bytes());
        shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&sec4_sha);

        let seeded_row = 11u64;
        let mut trunk = vec![0u8; 2 * STRATA_PAGE_SIZE];
        trunk[0..8].copy_from_slice(&STRATA_MAGIC);
        trunk[8..12].copy_from_slice(&1u32.to_le_bytes());
        trunk[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
        trunk[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
        trunk[0x190..0x1B0].copy_from_slice(&sec4_sha);
        let s2_hdr = 0x10 + 2 * 64;
        trunk[s2_hdr..s2_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        trunk[s2_hdr + 8..s2_hdr + 16].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        let s2 = &mut trunk[STRATA_PAGE_SIZE..2 * STRATA_PAGE_SIZE];
        s2[0..4].copy_from_slice(b"ENGR");
        s2[4..8].copy_from_slice(&8u32.to_le_bytes());
        s2[8..12].copy_from_slice(&1u32.to_le_bytes());
        s2[12..16].copy_from_slice(&(ENGRAM_ROW_BYTES as u32).to_le_bytes());
        s2[16..48].copy_from_slice(&sec4_sha);
        s2[64..72].copy_from_slice(&seeded_row.to_le_bytes());
        s2[72..76].copy_from_slice(&0u32.to_le_bytes());
        let seed_off = STRATA_PAGE_SIZE + (seeded_row as usize) * ENGRAM_ROW_BYTES;
        s2[128..128 + ENGRAM_ROW_BYTES]
            .copy_from_slice(&shard[seed_off..seed_off + ENGRAM_ROW_BYTES]);

        let sh_g = TempFileGuard::new("hy4_w8_eng_sh", seed, "strata");
        let tr_g = TempFileGuard::new("hy4_w8_eng_tr", seed, "strata");
        std::fs::write(sh_g.path(), &shard)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "write shard", e.to_string()))?;
        std::fs::write(tr_g.path(), &trunk)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 600, "write trunk", e.to_string()))?;
        let tr_sf = StrataFile::open(tr_g.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 601, "open trunk", e))?;
        let reader = EngramReader::open(sh_g.path(), Some(&tr_sf))
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 602, "open reader", e))?;

        let local_pool = EngramFetchPool::new();
        let n_cases: &[usize] = if exhaustive { &[16, 255, 256, 512, 4096] } else { &[16, 255, 256, 512] };
        for &n in n_cases {
            let rids: Vec<u64> = (0..n)
                .map(|i| {
                    if i % 13 == 0 {
                        seeded_row
                    } else {
                        rng.next_usize(n_rows as usize) as u64
                    }
                })
                .collect();
            let mut ref_out = vec![0u8; n * ENGRAM_ROW_BYTES];
            let ref_st = reader
                .fetch_raw(&rids, &mut ref_out)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 610, "fetch_raw", e))?;
            for &mt in &[1usize, 4, 8] {
                let mut got_a = vec![0u8; n * ENGRAM_ROW_BYTES];
                let mut got_b = vec![0u8; n * ENGRAM_ROW_BYTES];
                let st_a = local_pool
                    .fetch_raw_parallel(&reader, &rids, &mut got_a, mt)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 611, "pool fetch", e))?;
                let st_b = fetch_engram_raw_parallel(&reader, &rids, &mut got_b, mt)
                    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 612, "shared fetch", e))?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((n << 4) | mt) as u64,
                    got_a == ref_out
                        && got_b == ref_out
                        && st_a.lookups == ref_st.lookups
                        && st_a.seed_hits == ref_st.seed_hits
                        && st_a.fsdax_misses == ref_st.fsdax_misses
                        && st_b.seed_hits == ref_st.seed_hits
                        && st_b.fsdax_misses == ref_st.fsdax_misses,
                    "EngramFetchPool and fetch_engram_raw_parallel match fetch_raw bit-exact across n and threads",
                    || format!("n={n} mt={mt} ref={ref_st:?} a={st_a:?} b={st_b:?}"),
                )?;
            }
        }
        let mut bad_rids = vec![seeded_row; 512];
        bad_rids[300] = n_rows + 5;
        let mut bad_out = vec![0u8; 512 * ENGRAM_ROW_BYTES];
        let e1 = fetch_engram_raw_parallel(&reader, &bad_rids, &mut bad_out, 8);
        let e2 = fetch_engram_raw_parallel(&reader, &bad_rids, &mut bad_out, 8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            650,
            e1.is_err() && e1.as_ref().err() == e2.as_ref().err(),
            "fetch_engram_raw_parallel returns deterministic Err on out-of-range row_id",
            || format!("e1={e1:?} e2={e2:?}"),
        )?;
        checks += 3;
    }

    {
        let unused_lazy = RowPool::new(12);
        drop(unused_lazy);
        let pool12 = RowPool::new(12);
        let nrows = 259usize;
        let ncols = 32usize;
        let w: Vec<f32> = (0..nrows * ncols).map(|_| rng.signed_f32(1.0)).collect();
        let x: Vec<f32> = (0..ncols).map(|_| rng.signed_f32(1.0)).collect();
        let got = Mutex::new(vec![0.0f64; nrows]);
        let cov = Mutex::new(vec![0u32; nrows]);
        pool12.par_rows(nrows, |r0, r1| {
            let mut local = Vec::with_capacity(r1 - r0);
            for r in r0..r1 {
                let mut s = 0.0f64;
                for c in 0..ncols {
                    s += (w[r * ncols + c] as f64) * (x[c] as f64);
                }
                local.push(s);
            }
            let mut g = got.lock().unwrap();
            let mut cv = cov.lock().unwrap();
            for (i, v) in local.into_iter().enumerate() {
                g[r0 + i] = v;
                cv[r0 + i] += 1;
            }
        });
        let g = got.into_inner().unwrap();
        let cv = cov.into_inner().unwrap();
        let mut ok = cv.iter().all(|&c| c == 1);
        for r in 0..nrows {
            let mut exp = 0.0f64;
            for c in 0..ncols {
                exp += (w[r * ncols + c] as f64) * (x[c] as f64);
            }
            if (g[r] - exp).abs() > 1e-12 {
                ok = false;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            700,
            ok,
            "lazy OnceLock RowPool::new(12) covers every row exactly once and matches pure-f64 oracle",
            || "RowPool(12) coverage or oracle mismatch".to_string(),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff(
    seed: u64,
    exhaustive: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff";
    let mut rng = SimRng::new(seed ^ 0x4749_F160);
    let mut checks = 0u64;

    const POP: usize = 48;
    let code_pairs: &[(SkCode, SkCode)] = if exhaustive {
        &[
            (SkCode::S4K, SkCode::S6K),
            (SkCode::S3K, SkCode::S8K),
            (SkCode::S1_5, SkCode::S4K),
        ]
    } else {
        &[(SkCode::S4K, SkCode::S6K)]
    };

    let pool1 = FastMoePool::new(1);
    let pool12 = FastMoePool::new(12);
    let ref_pool = MoePool::new(4);

    for (pi, &(gu_code, dn_code)) in code_pairs.iter().enumerate() {
        let arena = Hy4ExpertArena::from_synthetic_limit(
            1,
            POP,
            gu_code,
            dn_code,
            seed ^ 0x9A16_0001u64.wrapping_add((pi as u64) * 0x101),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, pi as u64, "synthetic arena", e))?;

        for &m in &[1usize, 4] {
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
            let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
            let mut eids = vec![-1i32; m * HY4_TOPK];
            let mut ew = vec![0.0f32; m * HY4_TOPK];
            for t in 0..m {
                for s in 0..4usize {
                    eids[t * HY4_TOPK + s] = ((t * 5 + s * 3) % POP) as i32;
                    ew[t * HY4_TOPK + s] = 0.15 + 0.03 * (s as f32);
                }
            }
            for &hi in &[true, false] {
                let mut ref1_f32 = vec![0.0f32; m * HY4_D];
                let mut out1_f32_to_f16 = vec![0xDEADu16; m * HY4_D];
                pool1.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut ref1_f32, hi, 2);
                pool1.forward_layer_f32_out_f16(
                    &arena,
                    0,
                    m,
                    &z,
                    &eids,
                    &ew,
                    &mut out1_f32_to_f16,
                    hi,
                    2,
                );
                let exact_f32_1t = ref1_f32
                    .iter()
                    .zip(&out1_f32_to_f16)
                    .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);

                let mut ref1_f16 = vec![0.0f32; m * HY4_D];
                let mut out1_f16_to_f16 = vec![0xDEADu16; m * HY4_D];
                pool1.forward_layer_f16(&arena, 0, m, &z_f16, &eids, &ew, &mut ref1_f16, hi, 2);
                pool1.forward_layer_f16_out_f16(
                    &arena,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut out1_f16_to_f16,
                    hi,
                    2,
                );
                let exact_f16_1t = ref1_f16
                    .iter()
                    .zip(&out1_f16_to_f16)
                    .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);

                let mut ref12_f32 = vec![0.0f32; m * HY4_D];
                let mut out12_a = vec![0xDEADu16; m * HY4_D];
                let mut out12_b = vec![0xBEEFu16; m * HY4_D];
                pool12.forward_layer_f32(&arena, 0, m, &z, &eids, &ew, &mut ref12_f32, hi, 2);
                pool12.forward_layer_f32_out_f16(&arena, 0, m, &z, &eids, &ew, &mut out12_a, hi, 2);
                pool12.forward_layer_f32_out_f16(&arena, 0, m, &z, &eids, &ew, &mut out12_b, hi, 2);
                let dec12_a: Vec<f32> = out12_a.iter().map(|&h| fp16_to_fp32(h)).collect();
                let diff12 = rel_l2_f32(&dec12_a, &ref12_f32);

                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((pi << 8) | (m << 2) | (hi as usize)) as u64,
                    exact_f32_1t
                        && exact_f16_1t
                        && out12_a == out12_b
                        && dec12_a.iter().all(|v| v.is_finite())
                        && diff12 < 5e-4,
                    "FastMoePool decode forward_layer_{f32,f16}_out_f16 is 0-ULP exact on 1T and deterministic (<5e-4) on 12T",
                    || format!("pi={pi} m={m} hi={hi} ex=({exact_f32_1t},{exact_f16_1t}) det={} diff12={diff12:.3e}", out12_a == out12_b),
                )?;
                checks += 1;
            }
        }

        let m_mask = 4usize;
        let z_mask: Vec<f32> = (0..m_mask * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
        let z_mask_f16: Vec<u16> = z_mask.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
        let eids_mask = vec![-1i32; m_mask * HY4_TOPK];
        let ew_mask = vec![0.0f32; m_mask * HY4_TOPK];
        let mut out_mask_1 = vec![0xDEADu16; m_mask * HY4_D];
        let mut out_mask_12 = vec![0xBEEFu16; m_mask * HY4_D];
        pool1.forward_layer_f32_out_f16(
            &arena,
            0,
            m_mask,
            &z_mask,
            &eids_mask,
            &ew_mask,
            &mut out_mask_1,
            false,
            2,
        );
        pool12.forward_layer_f16_out_f16(
            &arena,
            0,
            m_mask,
            &z_mask_f16,
            &eids_mask,
            &ew_mask,
            &mut out_mask_12,
            false,
            2,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + pi as u64,
            out_mask_1.iter().all(|&h| h == 0) && out_mask_12.iter().all(|&h| h == 0),
            "FastMoePool masked nact=0 zeroes all FP16 outputs on 1T and 12T",
            || format!("pi={pi} non_zero_1={} non_zero_12={}", out_mask_1.iter().filter(|&&h| h != 0).count(), out_mask_12.iter().filter(|&&h| h != 0).count()),
        )?;
        checks += 1;

        let m_pf = 300usize;
        let z_pf: Vec<f32> = (0..m_pf * HY4_D).map(|_| rng.signed_f32(1.0)).collect();
        let z_pf_f16: Vec<u16> = z_pf.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
        let mut eids_pf = vec![-1i32; m_pf * HY4_TOPK];
        let mut ew_pf = vec![0.0f32; m_pf * HY4_TOPK];
        for t in 0..m_pf {
            eids_pf[t * HY4_TOPK] = (t % 4) as i32;
            ew_pf[t * HY4_TOPK] = 0.40;
            if t < 64 {
                eids_pf[t * HY4_TOPK + 1] = (4 + (t % 10)) as i32;
                ew_pf[t * HY4_TOPK + 1] = 0.35;
            }
            if t < 18 {
                eids_pf[t * HY4_TOPK + 2] = (14 + (t % 6)) as i32;
                ew_pf[t * HY4_TOPK + 2] = 0.25;
            }
        }
        let mut pf1_f32 = vec![0.0f32; m_pf * HY4_D];
        let mut pf1_f32_out_f16 = vec![0xDEADu16; m_pf * HY4_D];
        pool1.forward_layer_f32(&arena, 0, m_pf, &z_pf, &eids_pf, &ew_pf, &mut pf1_f32, false, 2);
        pool1.forward_layer_f32_out_f16(
            &arena,
            0,
            m_pf,
            &z_pf,
            &eids_pf,
            &ew_pf,
            &mut pf1_f32_out_f16,
            false,
            2,
        );
        let pf_exact_1t = pf1_f32
            .iter()
            .zip(&pf1_f32_out_f16)
            .all(|(&f, &h)| fp32_to_fp16_bits(f) == h);

        let mut pf12_f32 = vec![0.0f32; m_pf * HY4_D];
        let mut pf12_f16 = vec![0.0f32; m_pf * HY4_D];
        let mut pf12_f32_out_f16 = vec![0xDEADu16; m_pf * HY4_D];
        let mut pf12_f16_out_f16_a = vec![0xDEADu16; m_pf * HY4_D];
        let mut pf12_f16_out_f16_b = vec![0xBEEFu16; m_pf * HY4_D];
        let mut pf_ref = vec![0.0f32; m_pf * HY4_D];
        pool12.forward_layer_f32(&arena, 0, m_pf, &z_pf, &eids_pf, &ew_pf, &mut pf12_f32, false, 2);
        pool12.forward_layer_f16(
            &arena,
            0,
            m_pf,
            &z_pf_f16,
            &eids_pf,
            &ew_pf,
            &mut pf12_f16,
            false,
            2,
        );
        pool12.forward_layer_f32_out_f16(
            &arena,
            0,
            m_pf,
            &z_pf,
            &eids_pf,
            &ew_pf,
            &mut pf12_f32_out_f16,
            false,
            2,
        );
        pool12.forward_layer_f16_out_f16(
            &arena,
            0,
            m_pf,
            &z_pf_f16,
            &eids_pf,
            &ew_pf,
            &mut pf12_f16_out_f16_a,
            false,
            2,
        );
        pool12.forward_layer_f16_out_f16(
            &arena,
            0,
            m_pf,
            &z_pf_f16,
            &eids_pf,
            &ew_pf,
            &mut pf12_f16_out_f16_b,
            false,
            2,
        );
        ref_pool.forward_layer(&arena, 0, m_pf, &z_pf, &eids_pf, &ew_pf, &mut pf_ref, false, 2);

        let dec_f32_out: Vec<f32> = pf12_f32_out_f16.iter().map(|&h| fp16_to_fp32(h)).collect();
        let dec_f16_out: Vec<f32> = pf12_f16_out_f16_a.iter().map(|&h| fp16_to_fp32(h)).collect();
        let diff_f32_ref = rel_l2_f32(&pf12_f32, &pf_ref);
        let diff_f32_out = rel_l2_f32(&dec_f32_out, &pf12_f32);
        let diff_f16_out = rel_l2_f32(&dec_f16_out, &pf12_f16);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + pi as u64,
            pf_exact_1t
                && pf12_f16_out_f16_a == pf12_f16_out_f16_b
                && dec_f32_out.iter().all(|v| v.is_finite())
                && dec_f16_out.iter().all(|v| v.is_finite())
                && diff_f32_ref < 5e-4
                && diff_f32_out < 5e-4
                && diff_f16_out < 5e-4,
            "FastMoePool t=300 tiled prefill (m=3, 6..7, 75 experts) and FP16-out match MoePool and 1T 0-ULP oracle",
            || {
                format!(
                    "pi={pi} ex1t={pf_exact_1t} det={} ref={diff_f32_ref:.3e} f32_out={diff_f32_out:.3e} f16_out={diff_f16_out:.3e}",
                    pf12_f16_out_f16_a == pf12_f16_out_f16_b
                )
            },
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn f32_order_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if (bits >> 31) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

fn oracle_radix22_topk_groups(scores: &[f32], n_top: usize) -> Vec<usize> {
    let n = scores.len();
    if n_top == 0 || n == 0 {
        return Vec::new();
    }
    if n <= n_top {
        return (0..n).collect();
    }
    let keys: Vec<u32> = scores.iter().map(|&s| f32_order_key(s)).collect();
    let mut hist0 = [0usize; 2048];
    for &k in &keys {
        hist0[(k >> 21) as usize] += 1;
    }
    let mut rem = n_top;
    let mut top11 = 0u32;
    for b in (0..2048usize).rev() {
        let c = hist0[b];
        if c >= rem {
            top11 = b as u32;
            break;
        }
        rem -= c;
    }
    let mut hist1 = [0usize; 2048];
    for &k in &keys {
        if (k >> 21) == top11 {
            hist1[((k >> 10) & 0x7FF) as usize] += 1;
        }
    }
    let mut mid11 = 0u32;
    for b in (0..2048usize).rev() {
        let c = hist1[b];
        if c >= rem {
            mid11 = b as u32;
            break;
        }
        rem -= c;
    }
    let pivot22 = (top11 << 11) | mid11;
    let mut selected = Vec::with_capacity(n_top);
    let mut eq_bucket: Vec<(u32, usize)> = Vec::new();
    for (g, &k) in keys.iter().enumerate() {
        let hi22 = k >> 10;
        if hi22 > pivot22 {
            selected.push(g);
        } else if hi22 == pivot22 {
            eq_bucket.push((k, g));
        }
    }
    eq_bucket.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let need = n_top.saturating_sub(selected.len());
    for &(_, g) in eq_bucket.iter().take(need) {
        selected.push(g);
    }
    selected.sort_unstable();
    selected
}

fn oracle_pool_group_f64(
    ivg_rows: &[&[f64]],
    ape: &[f64],
    knw: &[f64],
    g: usize,
    idx_dim: usize,
    rms_eps: f64,
    theta: f64,
) -> Vec<f64> {
    assert_eq!(ivg_rows.len(), 4);
    let mut acc = vec![0.0f64; idx_dim];
    for d in 0..idx_dim {
        let mut l = [0.0f64; 4];
        let mut mx = f64::NEG_INFINITY;
        for j in 0..4 {
            let v = ivg_rows[j][idx_dim + d] + ape[j * idx_dim + d];
            l[j] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut s = 0.0f64;
        for j in 0..4 {
            l[j] = (l[j] - mx).exp();
            s += l[j];
        }
        let mut wv = 0.0f64;
        for j in 0..4 {
            wv += (l[j] / s) * ivg_rows[j][d];
        }
        acc[d] = wv;
    }
    let mut normed = oracle_rmsnorm_f64(&acc, knw, rms_eps);
    if idx_dim >= 128 {
        oracle_rope64_f64(&mut normed[64..128], 4 * g, theta);
    }
    normed
}

fn run_hy4_w9_dsa_indexer_oracle_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w9_dsa_indexer_oracle_dst";
    let mut rng = SimRng::new(seed ^ 0x5739_3141_4453_4131);
    let mut checks = 0u64;
    let mut trace_hash = 0xcbf2_9ce4_8422_2325u64;
    let fold_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };

    let special_vals: [f32; 14] = [
        -1.0e6,
        -2.5,
        -1.0,
        -1.0e-38,
        -0.0,
        0.0,
        1.0e-38,
        0.25,
        1.0,
        1.0 + f32::EPSILON,
        1.0 + 2.0 * f32::EPSILON,
        2.5,
        1.0e3,
        1.0e6,
    ];
    let mut order_bijection_ok = true;
    for i in 0..special_vals.len() {
        for j in 0..special_vals.len() {
            let a = special_vals[i];
            let b = special_vals[j];
            if a.total_cmp(&b) != f32_order_key(a).cmp(&f32_order_key(b)) {
                order_bijection_ok = false;
            }
        }
    }
    let mut adv_scores = vec![0.0f32; 96];
    let tie_val = (rng.next_f64() * 2.0 - 1.0) as f32;
    for (g, s) in adv_scores.iter_mut().enumerate() {
        *s = match g % 7 {
            0 => tie_val,
            1 => f32::from_bits(tie_val.to_bits().wrapping_add((g & 3) as u32)),
            2 => -0.0,
            3 => 0.0,
            _ => (rng.next_f64() * 4.0 - 2.0) as f32,
        };
    }
    let n_top_adv = 17usize;
    let mut ref_scored: Vec<(f32, usize)> = adv_scores
        .iter()
        .enumerate()
        .map(|(g, &s)| (s, g))
        .collect();
    ref_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ref_top: Vec<usize> = ref_scored.iter().take(n_top_adv).map(|&(_, g)| g).collect();
    ref_top.sort_unstable();
    let radix_top = oracle_radix22_topk_groups(&adv_scores, n_top_adv);
    for &g in &radix_top {
        fold_u64(&mut trace_hash, g as u64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        order_bijection_ok && radix_top == ref_top,
        "2-pass 11-bit IEEE-754 radix select matches attn.rs total_cmp + ascending group tie-break across +/-0, ULP neighbors, and boundary ties",
        || format!("bij={order_bijection_ok} radix={radix_top:?} ref={ref_top:?}"),
    )?;
    checks += 1;

    let cases: [(usize, usize, usize, usize, usize); 2] = [
        (4, 8, 4, 3, 16),
        (4, 24, 80 + ((seed as usize) % 4) * 4, 4, 16),
    ];
    let d_k = 16usize;
    let d_v = 12usize;
    let attn_scale = 1.0 / (d_k as f64).sqrt();
    for (ci, &(kpool, index_topk, p0, tile_u, _)) in cases.iter().enumerate() {
        let bq = 32usize;
        let max_pos = p0 + bq - 1;
        let total_kv = max_pos + 1;
        let max_grp = max_pos / kpool;
        let n_top = index_topk / kpool - 1;
        let sink = -0.35 + 0.2 * (ci as f64) + 0.05 * rng.next_f64();

        let mut kv_k = vec![vec![0.0f64; d_k]; total_kv];
        let mut kv_v = vec![vec![0.0f64; d_v]; total_kv];
        for kp in 0..total_kv {
            for d in 0..d_k {
                kv_k[kp][d] = (rng.next_f64() - 0.5) * 0.8;
            }
            for d in 0..d_v {
                kv_v[kp][d] = (rng.next_f64() - 0.5) * 1.2;
            }
        }
        let mut q_vecs = vec![vec![0.0f64; d_k]; bq];
        for q in 0..bq {
            for d in 0..d_k {
                q_vecs[q][d] = (rng.next_f64() - 0.5) * 0.8;
            }
        }
        let needle_grp = if max_grp > 2 { 1usize } else { 0usize };
        let decoy_grp = if max_grp > 3 { 2usize } else { 0usize };
        for d in 0..d_k {
            kv_k[needle_grp * kpool][d] = 2.5;
            kv_k[decoy_grp * kpool][d] = 2.5;
        }
        for d in 0..d_v {
            kv_v[needle_grp * kpool][d] = 9.0;
            kv_v[decoy_grp * kpool][d] = -9.0;
        }
        for d in 0..d_k {
            q_vecs[bq - 1][d] = 1.5;
        }

        let mut per_q_ref_keys: Vec<Vec<usize>> = Vec::with_capacity(bq);
        let mut per_q_selected_grps: Vec<Vec<usize>> = Vec::with_capacity(bq);
        let mut g_bits = vec![0u32; max_grp + 1];
        for q in 0..bq {
            let pos = p0 + q;
            let grp = pos / kpool;
            if grp <= n_top {
                per_q_ref_keys.push((0..=pos).collect());
                let grps: Vec<usize> = (0..=grp).collect();
                for &g in &grps {
                    g_bits[g] |= 1u32 << q;
                }
                per_q_selected_grps.push(grps);
            } else {
                let mut scores = vec![0.0f32; grp];
                let tie_s = 0.75f32;
                for g in 0..grp {
                    scores[g] = if g == needle_grp {
                        4.0
                    } else if g == decoy_grp {
                        -4.0
                    } else if g % 5 == 0 {
                        tie_s
                    } else {
                        (rng.next_f64() * 2.0 - 1.0) as f32
                    };
                }
                let mut scored: Vec<(f32, usize)> =
                    scores.iter().enumerate().map(|(g, &s)| (s, g)).collect();
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut kl = Vec::with_capacity(index_topk);
                let mut grps = oracle_radix22_topk_groups(&scores, n_top);
                let mut ref_grps: Vec<usize> =
                    scored.iter().take(n_top).map(|&(_, g)| g).collect();
                ref_grps.sort_unstable();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    10 + (ci as u64) * 40 + q as u64,
                    grps == ref_grps,
                    "per-query radix top-k matches attn.rs sort_by in 32-query block",
                    || format!("ci={ci} q={q} grps={grps:?} ref={ref_grps:?}"),
                )?;
                checks += 1;
                for &(_, g) in scored.iter().take(n_top) {
                    for j in 0..kpool {
                        kl.push(g * kpool + j);
                    }
                }
                for p_own in (grp * kpool)..=pos {
                    kl.push(p_own);
                }
                grps.push(grp);
                grps.sort_unstable();
                grps.dedup();
                for &g in &grps {
                    g_bits[g] |= 1u32 << q;
                }
                per_q_ref_keys.push(kl);
                per_q_selected_grps.push(grps);
            }
        }

        let mut union_u: Vec<usize> = Vec::new();
        let mut u_masks: Vec<u32> = Vec::new();
        for (g, &mask) in g_bits.iter().enumerate() {
            if mask != 0 {
                union_u.push(g);
                u_masks.push(mask);
            }
        }
        let u_strict_asc = union_u.windows(2).all(|w| w[0] < w[1]);
        fold_u64(&mut trace_hash, union_u.len() as u64);

        let eval_tiled_union = |masks: &[u32]| -> (Vec<Vec<f64>>, Vec<BTreeSet<usize>>) {
            let mut out = vec![vec![0.0f64; d_v]; bq];
            let mut active_sets = vec![BTreeSet::new(); bq];
            for q in 0..bq {
                let pos = p0 + q;
                let mut m_run = sink;
                let mut l_run = 1.0f64;
                let mut acc = vec![0.0f64; d_v];
                let mut u0 = 0usize;
                while u0 < union_u.len() {
                    let u1 = (u0 + tile_u).min(union_u.len());
                    let mut tile_scores = Vec::with_capacity((u1 - u0) * kpool);
                    let mut tile_kps = Vec::with_capacity((u1 - u0) * kpool);
                    let mut tile_max = f64::NEG_INFINITY;
                    for u in u0..u1 {
                        let g = union_u[u];
                        let q_active = ((masks[u] >> q) & 1) != 0;
                        for j in 0..kpool {
                            let kp = g * kpool + j;
                            let sc = if q_active && kp <= pos {
                                active_sets[q].insert(kp);
                                let mut dot = 0.0f64;
                                for d in 0..d_k {
                                    dot += q_vecs[q][d] * kv_k[kp][d];
                                }
                                dot * attn_scale
                            } else {
                                f64::NEG_INFINITY
                            };
                            if sc > tile_max {
                                tile_max = sc;
                            }
                            tile_scores.push(sc);
                            tile_kps.push(kp);
                        }
                    }
                    let m_new = m_run.max(tile_max);
                    let alpha = (m_run - m_new).exp();
                    l_run *= alpha;
                    for v in &mut acc {
                        *v *= alpha;
                    }
                    for (&sc, &kp) in tile_scores.iter().zip(tile_kps.iter()) {
                        if sc.is_finite() {
                            let p = (sc - m_new).exp();
                            l_run += p;
                            for d in 0..d_v {
                                acc[d] += p * kv_v[kp][d];
                            }
                        }
                    }
                    m_run = m_new;
                    u0 = u1;
                }
                for d in 0..d_v {
                    out[q][d] = acc[d] / l_run;
                }
            }
            (out, active_sets)
        };

        let (union_out, union_sets) = eval_tiled_union(&u_masks);
        let mut max_abs_err = 0.0f64;
        let mut exact_sets_ok = true;
        for q in 0..bq {
            let ref_set: BTreeSet<usize> = per_q_ref_keys[q].iter().copied().collect();
            if ref_set != union_sets[q] {
                exact_sets_ok = false;
            }
            let mut max_s = sink;
            let mut logits = Vec::with_capacity(per_q_ref_keys[q].len());
            for &kp in &per_q_ref_keys[q] {
                let mut dot = 0.0f64;
                for d in 0..d_k {
                    dot += q_vecs[q][d] * kv_k[kp][d];
                }
                let s = dot * attn_scale;
                if s > max_s {
                    max_s = s;
                }
                logits.push((kp, s));
            }
            let mut denom = (sink - max_s).exp();
            let mut ref_acc = vec![0.0f64; d_v];
            for &(kp, s) in &logits {
                let p = (s - max_s).exp();
                denom += p;
                for d in 0..d_v {
                    ref_acc[d] += p * kv_v[kp][d];
                }
            }
            for d in 0..d_v {
                let r_val = ref_acc[d] / denom;
                let err = (union_out[q][d] - r_val).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
        }
        let mut neg_path_detected = true;
        if let Some(u_decoy) = union_u.iter().position(|&g| g == decoy_grp) {
            if ((u_masks[u_decoy] >> (bq - 1)) & 1) == 0 {
                let mut bad_masks = u_masks.clone();
                bad_masks[u_decoy] |= 1u32 << (bq - 1);
                let (bad_out, _) = eval_tiled_union(&bad_masks);
                let bad_diff = (0..d_v)
                    .map(|d| (bad_out[bq - 1][d] - union_out[bq - 1][d]).abs())
                    .fold(0.0f64, f64::max);
                neg_path_detected = bad_diff > 1e-2;
            }
        } else if let Some(u_needle) = union_u.iter().position(|&g| g == needle_grp) {
            let mut bad_masks = u_masks.clone();
            bad_masks[u_needle] &= !(1u32 << (bq - 1));
            let (bad_out, _) = eval_tiled_union(&bad_masks);
            let bad_diff = (0..d_v)
                .map(|d| (bad_out[bq - 1][d] - union_out[bq - 1][d]).abs())
                .fold(0.0f64, f64::max);
            neg_path_detected = bad_diff > 1e-2;
        }
        let needle_recalled = per_q_selected_grps[bq - 1].contains(&needle_grp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + ci as u64,
            u_strict_asc && exact_sets_ok && max_abs_err < 1e-12 && needle_recalled && neg_path_detected,
            "32-query block-union + u_masks tiled sparse FA2 is algebraically equivalent to attn.rs:226-374 with 100% needle recall",
            || {
                format!(
                    "ci={ci} asc={u_strict_asc} sets={exact_sets_ok} err={max_abs_err:.3e} needle={needle_recalled} neg={neg_path_detected}"
                )
            },
        )?;
        checks += 1;
    }

    let want_splits = 8usize;
    let split_grps: Vec<usize> = (0..11usize).map(|i| i * 3 + 1).collect();
    let own_grp = 40usize;
    let split_pos = own_grp * 4 + ((seed as usize) & 3);
    let mut split_kps: Vec<usize> = Vec::new();
    for &g in &split_grps {
        for j in 0..4 {
            split_kps.push(g * 4 + j);
        }
    }
    for kp in (own_grp * 4)..=split_pos {
        split_kps.push(kp);
    }
    let sk_max_kp = split_pos + 1;
    let mut sk_k = vec![vec![0.0f64; d_k]; sk_max_kp];
    let mut sk_v = vec![vec![0.0f64; d_v]; sk_max_kp];
    for kp in 0..sk_max_kp {
        for d in 0..d_k {
            sk_k[kp][d] = (rng.next_f64() - 0.5) * 0.9;
        }
        for d in 0..d_v {
            sk_v[kp][d] = (rng.next_f64() - 0.5) * 1.1;
        }
    }
    let sk_q: Vec<f64> = (0..d_k).map(|_| (rng.next_f64() - 0.5) * 0.9).collect();
    let sk_sink = -0.25f64;
    let run_fixed_splits = |kps: &[usize]| -> Vec<f64> {
        let mut part_m = vec![f64::NEG_INFINITY; want_splits];
        let mut part_l = vec![0.0f64; want_splits];
        let mut part_acc = vec![vec![0.0f64; d_v]; want_splits];
        let n_k = kps.len();
        for sp in 0..want_splits {
            let lo = (sp * n_k) / want_splits;
            let hi = ((sp + 1) * n_k) / want_splits;
            if lo >= hi {
                continue;
            }
            let mut ms = f64::NEG_INFINITY;
            let mut scs = Vec::with_capacity(hi - lo);
            for &kp in &kps[lo..hi] {
                let mut dot = 0.0f64;
                for d in 0..d_k {
                    dot += sk_q[d] * sk_k[kp][d];
                }
                let s = dot * attn_scale;
                if s > ms {
                    ms = s;
                }
                scs.push((kp, s));
            }
            let mut ls = 0.0f64;
            let mut acc = vec![0.0f64; d_v];
            for &(kp, s) in &scs {
                let p = (s - ms).exp();
                ls += p;
                for d in 0..d_v {
                    acc[d] += p * sk_v[kp][d];
                }
            }
            part_m[sp] = ms;
            part_l[sp] = ls;
            part_acc[sp] = acc;
        }
        let mut m_all = sk_sink;
        for &ms in &part_m {
            if ms > m_all {
                m_all = ms;
            }
        }
        let mut l_all = (sk_sink - m_all).exp();
        let mut out = vec![0.0f64; d_v];
        for sp in 0..want_splits {
            if part_l[sp] > 0.0 {
                let w = (part_m[sp] - m_all).exp();
                l_all += part_l[sp] * w;
                for d in 0..d_v {
                    out[d] += part_acc[sp][d] * w;
                }
            }
        }
        for d in 0..d_v {
            out[d] /= l_all;
        }
        out
    };
    let sp_out_a = run_fixed_splits(&split_kps);
    let sp_out_b = run_fixed_splits(&split_kps);
    let mut sp_ref_m = sk_sink;
    let mut sp_logits = Vec::with_capacity(split_kps.len());
    for &kp in &split_kps {
        let mut dot = 0.0f64;
        for d in 0..d_k {
            dot += sk_q[d] * sk_k[kp][d];
        }
        let s = dot * attn_scale;
        if s > sp_ref_m {
            sp_ref_m = s;
        }
        sp_logits.push((kp, s));
    }
    let mut sp_ref_l = (sk_sink - sp_ref_m).exp();
    let mut sp_ref = vec![0.0f64; d_v];
    for &(kp, s) in &sp_logits {
        let p = (s - sp_ref_m).exp();
        sp_ref_l += p;
        for d in 0..d_v {
            sp_ref[d] += p * sk_v[kp][d];
        }
    }
    for v in &mut sp_ref {
        *v /= sp_ref_l;
    }
    let sp_err = (0..d_v)
        .map(|d| (sp_out_a[d] - sp_ref[d]).abs())
        .fold(0.0f64, f64::max);
    let sp_bit_eq = sp_out_a
        .iter()
        .zip(sp_out_b.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    check_invariant(
        SUITE,
        scenario,
        seed,
        120,
        sp_err < 1e-12 && sp_bit_eq && sp_out_a.iter().all(|v| v.is_finite()),
        "fixed want_splits=8 sparse split-K merge matches single-pass pure-f64 oracle and is bit-exact deterministic",
        || format!("err={sp_err:.3e} bit_eq={sp_bit_eq}"),
    )?;
    checks += 1;

    let q8_n = 128usize;
    let q8_k = 128usize;
    let q8_bytes = q8_n * 4 + q8_n * q8_k;
    let mut q8_scales = vec![0.0f32; q8_n];
    let mut q8_qs = vec![0i8; q8_n * q8_k];
    for r in 0..q8_n {
        q8_scales[r] = ((rng.next_f64() * 0.04) + 0.002) as f32;
        for c in 0..q8_k {
            q8_qs[r * q8_k + c] = ((rng.next_u64() % 255) as i32 - 127) as i8;
        }
    }
    let mut q8_raw = Vec::with_capacity(q8_bytes);
    for &sc in &q8_scales {
        q8_raw.extend_from_slice(&sc.to_le_bytes());
    }
    for &q in &q8_qs {
        q8_raw.push(q as u8);
    }
    let x_q8: Vec<f64> = (0..q8_k).map(|_| (rng.next_f64() - 0.5) * 1.5).collect();
    let mut q8_max_err = 0.0f64;
    for r in 0..q8_n {
        let sc = f32::from_le_bytes(q8_raw[r * 4..(r + 1) * 4].try_into().unwrap()) as f64;
        let row_off = q8_n * 4 + r * q8_k;
        let mut dot_raw = 0.0f64;
        let mut dot_ref = 0.0f64;
        for c in 0..q8_k {
            let qi = (q8_raw[row_off + c] as i8) as f64;
            dot_raw += qi * x_q8[c];
            dot_ref += (q8_scales[r] as f64) * (q8_qs[r * q8_k + c] as f64) * x_q8[c];
        }
        let err = (dot_raw * sc - dot_ref).abs();
        if err > q8_max_err {
            q8_max_err = err;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        125,
        q8_raw.len() == 16_896 && q8_max_err < 1e-12,
        "Q8_ROW [scales: N*f32][qs: N*K*i8] 16,896-byte layout matches pure-f64 dequantized matvec",
        || format!("len={} err={q8_max_err:.3e}", q8_raw.len()),
    )?;
    checks += 1;

    let idx_dim = 128usize;
    let rms_eps = 1.0e-5f64;
    let theta = 1.0e6f64;
    let ape: Vec<f64> = (0..4 * idx_dim)
        .map(|_| (rng.next_f64() - 0.5) * 0.4)
        .collect();
    let knw: Vec<f64> = (0..idx_dim)
        .map(|_| 0.8 + rng.next_f64() * 0.4)
        .collect();
    let n_phys_blocks = 64usize;
    let mut free_blocks: Vec<usize> = (0..n_phys_blocks).collect();
    for i in (1..n_phys_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        free_blocks.swap(i, j);
    }
    let mut phys_kpool = vec![vec![0.0f64; idx_dim]; n_phys_blocks * 4];
    let mut ref_counts = vec![0usize; n_phys_blocks];

    struct PagedIdxSeq {
        block_table: Vec<usize>,
        len: usize,
        ivg_tail: [[f64; 256]; 4],
        oracle_ivg: Vec<Vec<f64>>,
    }

    let make_ivg_row = |rng: &mut SimRng| -> Vec<f64> {
        (0..2 * idx_dim)
            .map(|_| (rng.next_f64() - 0.5) * 1.5)
            .collect()
    };

    let alloc_block = |free: &mut Vec<usize>, rcs: &mut [usize]| -> usize {
        let b = free.pop().expect("physical KV block available");
        rcs[b] = 1;
        b
    };

    let append_token = |seq: &mut PagedIdxSeq,
                        row: Vec<f64>,
                        free: &mut Vec<usize>,
                        rcs: &mut [usize],
                        kpool_mem: &mut [Vec<f64>]| {
        let pos = seq.len;
        let blk_idx = pos >> 4;
        if blk_idx >= seq.block_table.len() {
            let pb = alloc_block(free, rcs);
            seq.block_table.push(pb);
        } else if rcs[seq.block_table[blk_idx]] > 1 {
            let old_pb = seq.block_table[blk_idx];
            let new_pb = alloc_block(free, rcs);
            for sg in 0..4 {
                let copied = kpool_mem[old_pb * 4 + sg].clone();
                kpool_mem[new_pb * 4 + sg] = copied;
            }
            rcs[old_pb] -= 1;
            seq.block_table[blk_idx] = new_pb;
        }
        let slot = pos & 3;
        seq.ivg_tail[slot].copy_from_slice(&row);
        seq.oracle_ivg.push(row);
        seq.len += 1;
        if (seq.len & 3) == 0 {
            let g = (seq.len >> 2) - 1;
            let phys_grp = (seq.block_table[g >> 2] << 2) + (g & 3);
            let rows_ref: [&[f64]; 4] = [
                &seq.ivg_tail[0],
                &seq.ivg_tail[1],
                &seq.ivg_tail[2],
                &seq.ivg_tail[3],
            ];
            kpool_mem[phys_grp] =
                oracle_pool_group_f64(&rows_ref, &ape, &knw, g, idx_dim, rms_eps, theta);
        }
    };

    let mut seq0 = PagedIdxSeq {
        block_table: Vec::new(),
        len: 0,
        ivg_tail: [[0.0f64; 256]; 4],
        oracle_ivg: Vec::new(),
    };
    let prefill_len = 23 + ((seed as usize) % 13);
    for _ in 0..prefill_len {
        let row = make_ivg_row(&mut rng);
        append_token(&mut seq0, row, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    }

    let fork_seq = |src: &PagedIdxSeq,
                    prefix_len: usize,
                    free: &mut Vec<usize>,
                    rcs: &mut [usize],
                    kpool_mem: &mut [Vec<f64>]|
     -> PagedIdxSeq {
        let n_full_blocks = prefix_len >> 4;
        let rem = prefix_len & 15;
        let mut bt = Vec::with_capacity(n_full_blocks + usize::from(rem > 0));
        for bi in 0..n_full_blocks {
            let pb = src.block_table[bi];
            rcs[pb] += 1;
            bt.push(pb);
        }
        if rem > 0 {
            let old_pb = src.block_table[n_full_blocks];
            let new_pb = alloc_block(free, rcs);
            let full_grps_in_blk = rem >> 2;
            for sg in 0..full_grps_in_blk {
                let copied = kpool_mem[old_pb * 4 + sg].clone();
                kpool_mem[new_pb * 4 + sg] = copied;
            }
            bt.push(new_pb);
        }
        let mut tail = [[0.0f64; 256]; 4];
        let base_tail = prefix_len & !3;
        for j in 0..(prefix_len & 3) {
            tail[j].copy_from_slice(&src.oracle_ivg[base_tail + j]);
        }
        PagedIdxSeq {
            block_table: bt,
            len: prefix_len,
            ivg_tail: tail,
            oracle_ivg: src.oracle_ivg[..prefix_len].to_vec(),
        }
    };

    let mut seq1 = fork_seq(&seq0, 16, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    let mut seq2 = fork_seq(&seq0, 19, &mut free_blocks, &mut ref_counts, &mut phys_kpool);

    for _ in 0..17 {
        let r0 = make_ivg_row(&mut rng);
        let r1 = make_ivg_row(&mut rng);
        let r2 = make_ivg_row(&mut rng);
        append_token(&mut seq0, r0, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        append_token(&mut seq1, r1, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        append_token(&mut seq2, r2, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
    }

    for round in 0..12usize {
        let k_draft = 1 + ((rng.next_u64() as usize) % 5);
        let accepted = (rng.next_u64() as usize) % (k_draft + 1);
        let saved_len = seq2.len;
        let saved_tail = seq2.ivg_tail;
        let saved_oracle_len = seq2.oracle_ivg.len();
        let saved_n_blocks = seq2.block_table.len();
        let mut draft_rows = Vec::with_capacity(k_draft);
        for _ in 0..k_draft {
            let r = make_ivg_row(&mut rng);
            draft_rows.push(r.clone());
            append_token(&mut seq2, r, &mut free_blocks, &mut ref_counts, &mut phys_kpool);
        }
        let committed_len = saved_len + accepted;
        let keep_blocks = (committed_len + 15) >> 4;
        while seq2.block_table.len() > keep_blocks.max(saved_n_blocks) {
            if let Some(pb) = seq2.block_table.pop() {
                ref_counts[pb] -= 1;
                if ref_counts[pb] == 0 {
                    free_blocks.push(pb);
                }
            }
        }
        seq2.len = committed_len;
        seq2.oracle_ivg.truncate(saved_oracle_len + accepted);
        let commit_tail_base = committed_len & !3;
        if commit_tail_base == (saved_len & !3) {
            seq2.ivg_tail = saved_tail;
            for p in saved_len..committed_len {
                seq2.ivg_tail[p & 3].copy_from_slice(&draft_rows[p - saved_len]);
            }
        } else {
            for p in commit_tail_base..committed_len {
                seq2.ivg_tail[p & 3].copy_from_slice(&seq2.oracle_ivg[p]);
            }
        }
        let bonus_row = make_ivg_row(&mut rng);
        append_token(
            &mut seq2,
            bonus_row,
            &mut free_blocks,
            &mut ref_counts,
            &mut phys_kpool,
        );
        fold_u64(&mut trace_hash, ((round as u64) << 16) | (seq2.len as u64));
    }

    let verify_seq = |seq: &PagedIdxSeq, kpool_mem: &[Vec<f64>]| -> (bool, bool) {
        let n_grps = seq.len >> 2;
        let mut pooled_ok = true;
        for g in 0..n_grps {
            let phys_grp = (seq.block_table[g >> 2] << 2) + (g & 3);
            let rows_ref: [&[f64]; 4] = [
                &seq.oracle_ivg[4 * g],
                &seq.oracle_ivg[4 * g + 1],
                &seq.oracle_ivg[4 * g + 2],
                &seq.oracle_ivg[4 * g + 3],
            ];
            let exp = oracle_pool_group_f64(&rows_ref, &ape, &knw, g, idx_dim, rms_eps, theta);
            let got = &kpool_mem[phys_grp];
            if got.len() != exp.len()
                || got
                    .iter()
                    .zip(exp.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                pooled_ok = false;
                break;
            }
        }
        let mut tail_ok = true;
        let base_t = seq.len & !3;
        for j in 0..(seq.len & 3) {
            if seq.ivg_tail[j]
                .iter()
                .zip(seq.oracle_ivg[base_t + j].iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                tail_ok = false;
                break;
            }
        }
        (pooled_ok, tail_ok)
    };

    let (p0_ok, t0_ok) = verify_seq(&seq0, &phys_kpool);
    let (p1_ok, t1_ok) = verify_seq(&seq1, &phys_kpool);
    let (p2_ok, t2_ok) = verify_seq(&seq2, &phys_kpool);
    let shared_blk0_ok = seq0.block_table[0] == seq1.block_table[0]
        && seq0.block_table[0] == seq2.block_table[0]
        && ref_counts[seq0.block_table[0]] == 3;
    let diverged_blk1_ok = seq0.block_table[1] != seq1.block_table[1]
        && seq0.block_table[1] != seq2.block_table[1]
        && seq1.block_table[1] != seq2.block_table[1];
    fold_u64(
        &mut trace_hash,
        phys_kpool[seq2.block_table[0] << 2][0].to_bits(),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        140,
        p0_ok && t0_ok && p1_ok && t1_ok && p2_ok && t2_ok && shared_blk0_ok && diverged_blk1_ok,
        "KV_BLOCK_SIZE=16 -> 4 groups/block phys_grp mapping, radix prefix sharing (aligned & unaligned), and pos&3 d_idx_ivg_tail speculative rollback match unpaged oracle bit-exactly",
        || {
            format!(
                "s0=({p0_ok},{t0_ok}) s1=({p1_ok},{t1_ok}) s2=({p2_ok},{t2_ok}) shared={shared_blk0_ok} div={diverged_blk1_ok}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

fn run_hy4_w10a_dfly_and_vram_alias_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "hy4_w10a_dfly_slope2_graduated_j1_cold_guard_and_vram_alias_dst";
    let mut rng = SimRng::new(seed ^ 0x474A_10A1);
    let mut checks = 0u64;
    let mut trace_hash = 0x5A10_474Au64 ^ seed;
    let fold_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01B3);
    };

    let ctrl_def = DflyLoopCtrl::default();
    let out_def = DflyLoopOut::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DFLY_TOPN_CANDS == 64
            && DFLY_WAVE10_BASE_MAX_K == 3
            && DFLY_LOOP_CTRL_BYTES == 48
            && core::mem::size_of::<DflyLoopCtrl>() == 48
            && DFLY_LOOP_OUT_BYTES == 3680
            && core::mem::size_of::<DflyLoopOut>() == 3680
            && DFLY_LOOP_OUT_GREEDY_BYTES == 64
            && ctrl_def.u_draws.iter().all(|&u| u < 0.0)
            && out_def.stop_flag == 0
            && out_def.draft_n == 0
            && (DFLY_HY4_VERIFY_PRIOR_RATIOS[2] - 1.38).abs() < 1e-6
            && (DFLY_HY4_SHARE_SLOPE_CURVE[2] - 1.00).abs() < 1e-6
            && (2..VERIFY_COST_MAX_M)
                .all(|k| DFLY_HY4_SHARE_SLOPE_CURVE[k + 1] > DFLY_HY4_SHARE_SLOPE_CURVE[k]),
        "Wave-10 DFly2 loop ABI (48 B ctrl / 3680 B out / 64 B greedy prefix) and empirical priors match contract",
        || {
            format!(
                "topn={DFLY_TOPN_CANDS} ctrl={DFLY_LOOP_CTRL_BYTES} out={DFLY_LOOP_OUT_BYTES}"
            )
        },
    )?;
    checks += 1;

    let mut ctrl_96 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    let mut ctrl_128 = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.30,
        false,
    );
    for _ in 0..3 {
        ctrl_96.observe_single_verify_ms(1, 29.64);
        ctrl_96.observe_single_verify_ms(2, 40.014);
        ctrl_128.observe_single_verify_ms(1, 37.65);
        ctrl_128.observe_single_verify_ms(2, 54.216);
    }
    let s2_96 = (ctrl_96.single_cost_tracker().ema_ms[2] / ctrl_96.single_cost_tracker().ema_ms[1]
        - 1.0)
        .clamp(0.22, 0.45);
    let s2_128 = (ctrl_128.single_cost_tracker().ema_ms[2]
        / ctrl_128.single_cost_tracker().ema_ms[1]
        - 1.0)
        .clamp(0.22, 0.45);
    let mut slope_ok = (s2_96 - 0.35).abs() < 1e-4 && (s2_128 - 0.44).abs() < 1e-4;
    for k in 3..=VERIFY_COST_MAX_M {
        let exp96 = 1.0 + s2_96 * DFLY_HY4_SHARE_SLOPE_CURVE[k];
        let exp128 = 1.0 + s2_128 * DFLY_HY4_SHARE_SLOPE_CURVE[k];
        let got96 = ctrl_96.single_cost_tracker().prior_ratios[k];
        let got128 = ctrl_128.single_cost_tracker().prior_ratios[k];
        let ema96 = ctrl_96.single_cost_tracker().ema_ms[k];
        let ema128 = ctrl_128.single_cost_tracker().ema_ms[k];
        if (got96 - exp96).abs() > 1e-5
            || (got128 - exp128).abs() > 1e-5
            || (ema96 - ctrl_96.single_cost_tracker().ema_ms[1] * exp96).abs() > 1e-3
            || (ema128 - ctrl_128.single_cost_tracker().ema_ms[1] * exp128).abs() > 1e-3
            || got128 <= got96
        {
            slope_ok = false;
        }
        fold_u64(&mut trace_hash, got96.to_bits() as u64 ^ ((got128.to_bits() as u64) << 16));
    }
    let sq96_band_ok = (ctrl_96.single_cost_tracker().prior_ratios[6] - 2.55).abs() < 0.02
        && (ctrl_128.single_cost_tracker().prior_ratios[6] - 2.94).abs() < 0.02;

    for _ in 0..3 {
        ctrl_96.observe_single_verify_ms(4, 58.0);
    }
    let p4_locked = ctrl_96.single_cost_tracker().prior_ratios[4];
    let e4_before_nonstale = ctrl_96.single_cost_tracker().ema_ms[4];
    ctrl_96.observe_single_verify_ms(2, 43.0);
    let locked_preserved = (ctrl_96.single_cost_tracker().prior_ratios[4] - p4_locked).abs() < 1e-7
        && (ctrl_96.single_cost_tracker().ema_ms[4] - e4_before_nonstale).abs() < 1e-5;

    let mut ctrl_relax = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..3 {
        ctrl_relax.observe_single_verify_ms(1, 30.0);
        ctrl_relax.observe_single_verify_ms(2, 40.5);
        ctrl_relax.observe_single_verify_ms(3, 72.0);
    }
    let p3_relax_locked = ctrl_relax.single_cost_tracker().prior_ratios[3];
    let e3_stale_before = ctrl_relax.single_cost_tracker().ema_ms[3];
    for _ in 0..4 {
        ctrl_relax.observe_single_verify_ms(1, 30.0);
        ctrl_relax.observe_single_verify_ms(2, 40.5);
    }
    let e3_stale_after = ctrl_relax.single_cost_tracker().ema_ms[3];
    let stale_relax_ok = e3_stale_after < e3_stale_before - 5.0
        && (ctrl_relax.single_cost_tracker().prior_ratios[3] - p3_relax_locked).abs() < 1e-7;

    let mut ctrl_lo = DflyAdaptiveController::new(3, 5, 0.30, false);
    let mut ctrl_hi = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..3 {
        ctrl_lo.observe_single_verify_ms(1, 30.0);
        ctrl_lo.observe_single_verify_ms(2, 31.0);
        ctrl_hi.observe_single_verify_ms(1, 30.0);
        ctrl_hi.observe_single_verify_ms(2, 60.0);
    }
    let clamp_ok = (ctrl_lo.single_cost_tracker().prior_ratios[3] - (1.0 + 0.22 * 1.94)).abs()
        < 1e-4
        && (ctrl_hi.single_cost_tracker().prior_ratios[3] - (1.0 + 0.45 * 1.94)).abs() < 1e-4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        slope_ok && sq96_band_ok && locked_preserved && stale_relax_ok && clamp_ok,
        "DflyAdaptiveController auto-scales unobserved prior_ratios[3..=8] from live slope_2 in [0.22, 0.45], locks observed prior_ratios, and relaxes stale cold ema_ms[k>2] > 1.12*target_k",
        || {
            format!(
                "slope={slope_ok} band={sq96_band_ok} lock={locked_preserved} relax={stale_relax_ok}({e3_stale_before:.1}->{e3_stale_after:.1}) clamp={clamp_ok} s2=({s2_96:.3},{s2_128:.3}) p6=({:.3},{:.3})",
                ctrl_96.single_cost_tracker().prior_ratios[6],
                ctrl_128.single_cost_tracker().prior_ratios[6]
            )
        },
    )?;
    checks += 1;

    let mut ctrl_grad = DflyAdaptiveController::new(
        DFLY_DEFAULT_MAX_K,
        DFLY_WAVE8_EXPAND_MAX_K,
        0.40,
        false,
    );
    let grad_ms = [0.0f32, 30.0, 40.5, 51.0, 60.3, 68.7, 76.2];
    for _ in 0..8 {
        for m in 1..=DFLY_SINGLE_MAX_VERIFY_M {
            ctrl_grad.observe_single_verify_ms(m, grad_ms[m]);
        }
        ctrl_grad.cost_tracker.observe_draft_ms(1.6);
    }
    let pre_act = ctrl_grad.plan_pre_draft(0, &[1, 2, 3, 4], 5, DFLY_KMAX);
    let pre_ok = matches!(
        pre_act,
        DflyPreDraftAction::RunDfly { k_req: 3, min_conf_j1 } if (min_conf_j1 - 0.32).abs() < 1e-6
    );
    let mut ctrl_probe = DflyAdaptiveController::new(3, 5, 0.40, false);
    for _ in 0..8 {
        ctrl_probe.entropy_gate.observe_entropy(0.70);
        ctrl_probe.entropy_gate.observe_spec_outcome(4, 4);
    }
    let probe_act = ctrl_probe.plan_pre_draft(1, &[10, 20, 30, 40], 50, DFLY_KMAX);
    let probe_ok = matches!(probe_act, DflyPreDraftAction::RunDfly { k_req: 5, .. });

    let ab_raw = ctrl_grad.decide_after_j1(0.30, 5);
    let ab_roi = ctrl_grad.decide_after_j1(0.35, 5);
    let warm_unlock = ctrl_grad.decide_after_j1(0.68, 3);
    let mut seen_rows = BTreeSet::new();
    let mut prev_rows = 0usize;
    let mut mono_rows = true;
    for c_i in 40..=95usize {
        let conf = (c_i as f32) / 100.0;
        let dec = ctrl_grad.decide_after_j1(conf, 5);
        if dec.abort_all || dec.lm_head_rows < prev_rows || dec.lm_head_rows > 5 {
            mono_rows = false;
        }
        prev_rows = dec.lm_head_rows;
        seen_rows.insert(dec.lm_head_rows);
        fold_u64(&mut trace_hash, ((c_i as u64) << 8) | (dec.lm_head_rows as u64));
    }
    let all_five_populated = (1..=5usize).all(|k| seen_rows.contains(&k));
    let k_boot = ctrl_grad.select_post_draft_k(&[0.78, 0.68, 0.65]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pre_ok
            && probe_ok
            && ab_raw.abort_all
            && ab_roi.abort_all
            && !warm_unlock.abort_all
            && warm_unlock.lm_head_rows >= 2
            && mono_rows
            && all_five_populated
            && k_boot >= 2,
        "Stage 10F plan_pre_draft keeps base k_req=3 with raw_floor=0.32, expands to 5 at H<0.85, enforces strict raw+ROI j1 abort, unlocks warm lm_head_rows>=2 at p1=0.68, graduates k=1..=5, and bootstraps cold tail",
        || {
            format!(
                "pre={pre_ok} probe={probe_ok} ab=({},{}) warm=({},{}) mono={mono_rows} seen={seen_rows:?} boot={k_boot}",
                ab_raw.abort_all, ab_roi.abort_all, warm_unlock.abort_all, warm_unlock.lm_head_rows
            )
        },
    )?;
    checks += 1;

    let mut ctrl_cold = DflyAdaptiveController::new(3, 5, 0.30, false);
    for step_i in 0..4usize {
        ctrl_cold.observe_batched_spec_outcome(4, 6, 123.0, 1.5, 2, 1);
        if step_i == 1 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                3,
                ctrl_cold.needs_batched_baseline_probe(4),
                "needs_batched_baseline_probe triggers after 2 batched spec outcomes without real M=4 baseline",
                || {
                    format!(
                        "base_s={} spec_s={}",
                        ctrl_cold.batched_cost_tracker().samples[4],
                        ctrl_cold.batched_spec_samples[4]
                    )
                },
            )?;
        }
    }
    let cold_not_tripped = ctrl_cold.batched_cost_tracker().samples[4] == 0
        && ctrl_cold.batched_dfly_cooldown[4] == 0
        && ctrl_cold.allow_batched_dfly(4);

    let mut ctrl_cat = DflyAdaptiveController::new(3, 5, 0.30, false);
    for _ in 0..4 {
        ctrl_cat.observe_batched_spec_outcome(4, 6, 150.0, 2.0, 2, 1);
    }
    let cat_cd = ctrl_cat.batched_dfly_cooldown[4];

    for _ in 0..2 {
        ctrl_cold.observe_batched_verify_ms(4, 92.0);
    }
    let probe_cleared = !ctrl_cold.needs_batched_baseline_probe(4);
    ctrl_cold.observe_batched_spec_outcome(4, 6, 123.0, 1.5, 2, 1);
    let tier1_cd = ctrl_cold.batched_dfly_cooldown[4];
    let mut tier1_skips = 0usize;
    for _ in 0..4 {
        if !ctrl_cold.allow_batched_dfly(4) {
            tier1_skips += 1;
        }
    }
    let tier1_rec = ctrl_cold.allow_batched_dfly(4);

    for _ in 0..6 {
        ctrl_cold.observe_batched_spec_outcome(4, 8, 160.0, 2.0, 4, 1);
    }
    let tier2_cd = ctrl_cold.batched_dfly_cooldown[4];
    ctrl_cold.observe_batched_conf(0.50, true);
    let marg_conf = ctrl_cold.min_batched_k1_marginal_conf(4, 5);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        cold_not_tripped
            && cat_cd == 4
            && probe_cleared
            && tier1_cd == 4
            && tier1_skips == 4
            && tier1_rec
            && tier2_cd == 8
            && marg_conf.is_finite()
            && (0.42..=0.72).contains(&marg_conf),
        "c4 cold-prior baseline guard prevents premature 1.03x trip until samples[4]>=2, enforces 1.18x catastrophic guard and 1.03x->4 / 1.12x->8 tiered cooldown",
        || {
            format!(
                "cold={cold_not_tripped} cat_cd={cat_cd} clr={probe_cleared} t1=({tier1_cd},{tier1_skips},{tier1_rec}) t2={tier2_cd} mc={marg_conf:.3}"
            )
        },
    )?;
    checks += 2;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    let res_96_off = compute_hy4_runtime_reserve_bytes(false, 84 * GIB);
    let res_96_dfly = compute_hy4_runtime_reserve_bytes(true, 84 * GIB);
    let res_128_off = compute_hy4_runtime_reserve_bytes(false, 113 * GIB);
    let res_128_dfly = compute_hy4_runtime_reserve_bytes(true, 113 * GIB);
    let exp_128_extra = (113 - VRAM_PINNED_ARENA_BASE_GIB) * VRAM_PINNED_ARENA_PER_GIB_BYTES;
    let mut res_mono = true;
    let mut prev_r = 0usize;
    for gib in (0..=160usize).step_by(8) {
        let r = compute_hy4_runtime_reserve_bytes(false, gib * GIB);
        if r < prev_r {
            res_mono = false;
        }
        prev_r = r;
    }
    let plan_128_dfly = plan_hy4_vram_budget(&Hy4VramBudgetInput {
        trunk_bytes: 7_002 * MIB,
        dsa_kv_bytes: 768 * MIB,
        swa_kv_bytes: 120 * MIB,
        scratch_bytes: 302 * MIB,
        dfly_bytes: 423 * MIB,
        pcie_scratch_bytes: 12 * MIB,
        cuda_runtime_reserve_bytes: res_128_dfly,
        requested_experts_mib: 16_000,
        peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "plan_128_dfly", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        VRAM_SAFE_PEAK_TARGET_BYTES == 21_432 * MIB
            && res_96_off == VRAM_RESERVE_OFF_BYTES + VRAM_RESERVE_OFF_EXTRA_BYTES
            && res_96_dfly == VRAM_RESERVE_DFLY2_BYTES
            && res_128_off == res_96_off + exp_128_extra
            && res_128_dfly == res_96_dfly + exp_128_extra
            && res_mono
            && plan_128_dfly.projected_peak_bytes <= 21_432 * MIB
            && plan_128_dfly.watchdog_headroom_bytes >= 72 * MIB,
        "compute_hy4_runtime_reserve_bytes scales SQ-96/SQ-128 reserves monotonically and guarantees >= 72 MiB headroom below 21,504 MiB",
        || {
            format!(
                "r96=({res_96_off},{res_96_dfly}) r128=({res_128_off},{res_128_dfly}) plan={plan_128_dfly:?}"
            )
        },
    )?;
    checks += 1;

    let base_layout = Hy4ScratchAliasLayout::new(
        MAX_PREFILL_CHUNK,
        3072,
        64,
        9216,
        131_072,
        28_311_552,
        6_070_272,
        true,
    );
    let idx_max_g = 8192usize + (rng.next_usize(3) * 32);
    let idx_layout = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 512, idx_max_g);
    let idx_saved_delta = idx_layout.saved_bytes.saturating_sub(base_layout.saved_bytes);
    let idx_aligned_ok = idx_layout.idx_top_g.offset == 0
        && (idx_layout.idx_u_groups.offset & 255) == 0
        && (idx_layout.idx_u_masks.offset & 255) == 0
        && idx_layout.idx_u_masks.offset + idx_layout.idx_u_masks.bytes <= idx_layout.z_in_bytes;

    let fallback_layout = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 1024, 32_768);
    let mut overlap_bad = idx_layout;
    overlap_bad.idx_u_groups.offset = overlap_bad.idx_top_g.offset + 256;
    let mut oob_bad = idx_layout;
    oob_bad.idx_u_masks.offset = oob_bad.z_in_bytes;
    fold_u64(
        &mut trace_hash,
        (idx_saved_delta as u64) ^ ((idx_layout.idx_u_masks.offset as u64) << 24),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        idx_layout.idx_aliased_in_zin
            && idx_layout.idx_top_g.pool == Hy4ScratchPoolId::ZIn
            && idx_layout.idx_u_groups.pool == Hy4ScratchPoolId::ZIn
            && idx_layout.idx_u_masks.pool == Hy4ScratchPoolId::ZIn
            && idx_aligned_ok
            && idx_saved_delta >= 8 * MIB
            && idx_layout.aliased_total_bytes == base_layout.aliased_total_bytes
            && idx_layout.aliased_total_bytes + idx_layout.saved_bytes
                == idx_layout.unaliased_total_bytes
            && idx_layout.verify_disjoint_lifetimes().is_ok()
            && !fallback_layout.idx_aliased_in_zin
            && fallback_layout.idx_top_g.pool == Hy4ScratchPoolId::Dedicated
            && fallback_layout.verify_disjoint_lifetimes().is_ok()
            && overlap_bad.verify_disjoint_lifetimes().is_err()
            && oob_bad.verify_disjoint_lifetimes().is_err(),
        "Hy4ScratchAliasLayout::with_indexer_scratch packs >= 8 MiB indexer scratch inside ZIn with disjoint PartA/PartB lifetimes, clean fallback, and overlap/OOB rejection",
        || {
            format!(
                "aliased={} saved_delta={idx_saved_delta} align={idx_aligned_ok} vr={:?} fb={} ov={:?} oob={:?}",
                idx_layout.idx_aliased_in_zin,
                idx_layout.verify_disjoint_lifetimes(),
                fallback_layout.idx_aliased_in_zin,
                overlap_bad.verify_disjoint_lifetimes(),
                oob_bad.verify_disjoint_lifetimes()
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

fn run_hy4_w10a_fast_moe_r4_parity_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "hy4_w10a_fast_moe_and_moe_pool_r4_vs_row_parity_diff";
    let mut rng = SimRng::new(seed ^ 0x474A_4444);
    let mut checks = 0u64;

    let combos: &[(SkCode, SkCode)] = if exhaustive {
        &[
            (SkCode::S2K, SkCode::S3K),
            (SkCode::S4K, SkCode::S5K),
            (SkCode::S6K, SkCode::S8K),
            (SkCode::S1_5, SkCode::S4K),
        ]
    } else {
        &[(SkCode::S4K, SkCode::S6K)]
    };
    let cases: &[(usize, bool)] = if exhaustive {
        &[
            (1, true),
            (2, true),
            (3, true),
            (4, true),
            (5, false),
            (6, true),
            (8, false),
            (16, true),
            (48, false),
            (300, false),
        ]
    } else {
        &[(1, true), (3, true), (5, false), (8, true), (300, false)]
    };

    let pool11 = FastMoePool::new(11);
    let pool1 = FastMoePool::new(1);
    let ref_pool = MoePool::new(4);

    for (ci, &(gu, dn)) in combos.iter().enumerate() {
        let pop = 32usize;
        let a_row = Hy4ExpertArena::from_synthetic_limit_with_layout(
            1,
            pop,
            gu,
            dn,
            seed ^ (0xA100 + ci as u64),
            ExpertArenaLayout::RowMajor,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + ci as u64, "row arena", e))?;
        let a_r4 = Hy4ExpertArena::from_synthetic_limit_with_layout(
            1,
            pop,
            gu,
            dn,
            seed ^ (0xA100 + ci as u64),
            ExpertArenaLayout::InterleavedR4,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + ci as u64, "r4 arena", e))?;

        for &(m, hi) in cases {
            let z: Vec<f32> = (0..m * HY4_D).map(|_| rng.signed_f32(1.05)).collect();
            let z_f16: Vec<u16> = z.iter().map(|&v| fp32_to_fp16_bits(v)).collect();
            let mut eids = vec![-1i32; m * HY4_TOPK];
            let mut ew = vec![0.0f32; m * HY4_TOPK];
            if m > 256 {
                for t in 0..m {
                    eids[t * HY4_TOPK] = ((t + ci) % 4) as i32;
                    ew[t * HY4_TOPK] = 0.40;
                    if t < 64 {
                        eids[t * HY4_TOPK + 1] = (4 + ((t + ci) % 10)) as i32;
                        ew[t * HY4_TOPK + 1] = 0.35;
                    }
                    if t < 18 {
                        eids[t * HY4_TOPK + 2] = (14 + ((t + ci) % 6)) as i32;
                        ew[t * HY4_TOPK + 2] = 0.25;
                    }
                }
            } else {
                let slots_per_tok = if m >= 16 { 4 } else { HY4_TOPK };
                for t in 0..m {
                    for s in 0..slots_per_tok {
                        eids[t * HY4_TOPK + s] = ((t * 5 + s * 3 + ci) % pop) as i32;
                        ew[t * HY4_TOPK + s] = 0.05 + 0.015 * (s as f32);
                    }
                }
            }
            let mut f_row = vec![0.0f32; m * HY4_D];
            let mut f_r4 = vec![0.0f32; m * HY4_D];
            pool11.forward_layer_f32(&a_row, 0, m, &z, &eids, &ew, &mut f_row, hi, 2);
            pool11.forward_layer_f32(&a_r4, 0, m, &z, &eids, &ew, &mut f_r4, hi, 2);

            if m <= 256 {
                let mut m_row = vec![0.0f32; m * HY4_D];
                let mut m_r4 = vec![0.0f32; m * HY4_D];
                ref_pool.forward_layer(&a_row, 0, m, &z, &eids, &ew, &mut m_row, hi, 2);
                ref_pool.forward_layer(&a_r4, 0, m, &z, &eids, &ew, &mut m_r4, hi, 2);

                let mut f16_row = vec![0u16; m * HY4_D];
                let mut f16_r4 = vec![0u16; m * HY4_D];
                pool11.forward_layer_f16_out_f16(
                    &a_row,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut f16_row,
                    hi,
                    2,
                );
                pool11.forward_layer_f16_out_f16(
                    &a_r4,
                    0,
                    m,
                    &z_f16,
                    &eids,
                    &ew,
                    &mut f16_r4,
                    hi,
                    2,
                );

                let f_eq = f_row
                    .iter()
                    .zip(f_r4.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                let m_eq = m_row
                    .iter()
                    .zip(m_r4.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((ci << 10) | (m << 1) | usize::from(hi)) as u64,
                    f_eq && m_eq && f16_row == f16_r4,
                    "FastMoePool(11T) and MoePool InterleavedR4 match RowMajor 0-bit exact across m=1..48",
                    || format!("gu={gu:?} dn={dn:?} m={m} hi={hi} f={f_eq} m={m_eq} f16={}", f16_row == f16_r4),
                )?;
            } else {
                let rel11 = rel_l2_f32(&f_r4, &f_row);
                let mut f1_row = vec![0.0f32; m * HY4_D];
                let mut f1_r4 = vec![0.0f32; m * HY4_D];
                pool1.forward_layer_f32(&a_row, 0, m, &z, &eids, &ew, &mut f1_row, hi, 2);
                pool1.forward_layer_f32(&a_r4, 0, m, &z, &eids, &ew, &mut f1_r4, hi, 2);
                let f1_eq = f1_row
                    .iter()
                    .zip(f1_r4.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    500 + ci as u64,
                    f_r4.iter().all(|v| v.is_finite()) && rel11 < 1e-4 && f1_eq,
                    "FastMoePool fused prefill m=300 InterleavedR4 matches RowMajor within rel_l2<1e-4 on 11T and 0-bit exact on 1T",
                    || format!("gu={gu:?} dn={dn:?} rel11={rel11:.3e} f1_eq={f1_eq}"),
                )?;
            }
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_hy4_w11_long_ctx_vram_alias_and_rope_f64_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hy4_w11_long_ctx_vram_alias_and_rope_f64";
    let mut rng = SimRng::new(seed ^ 0x5711_C0DE);
    let mut checks = 0u64;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    const IDX_KPOOL_Q8_ROW_BYTES: usize = 136;
    const MLA_ROW_Q8_BYTES: usize = 656;

    let base_layout = Hy4ScratchAliasLayout::new(
        MAX_PREFILL_CHUNK,
        3072,
        64,
        9216,
        131_072,
        28_311_552,
        6_070_272,
        true,
    );
    for (step_i, &(max_kv_toks, idx_max_g)) in [
        (262_144usize, 65_536usize),
        (524_288usize, 131_072usize),
        (1_048_576usize, 262_144usize),
    ]
    .iter()
    .enumerate()
    {
        let lay = base_layout.with_indexer_scratch(MAX_PREFILL_CHUNK, 512, idx_max_g);
        let packed_end = lay.idx_u_masks.offset + lay.idx_u_masks.bytes;
        check_invariant(
            SUITE,
            scenario,
            seed,
            step_i as u64,
            lay.idx_u_stride == 16_384
                && lay.idx_aliased_in_zin
                && lay.idx_top_g.pool == Hy4ScratchPoolId::ZIn
                && lay.idx_u_groups.pool == Hy4ScratchPoolId::ZIn
                && lay.idx_u_masks.pool == Hy4ScratchPoolId::ZIn
                && lay.aliased_total_bytes == base_layout.aliased_total_bytes
                && packed_end <= lay.z_in_bytes
                && lay.verify_disjoint_lifetimes().is_ok(),
            "Hy4ScratchAliasLayout::with_indexer_scratch caps u_stride<=16384 with 0 B dedicated VRAM and disjoint lifetimes at 256K/512K/1M",
            || {
                format!(
                    "ctx={max_kv_toks} g={idx_max_g} stride={} aliased={} end={packed_end}/{} vr={:?}",
                    lay.idx_u_stride,
                    lay.idx_aliased_in_zin,
                    lay.z_in_bytes,
                    lay.verify_disjoint_lifetimes()
                )
            },
        )?;
        checks += 1;
    }

    let swa_kv_4slots = 30usize * 4 * 512 * MLA_ROW_Q8_BYTES;
    for (m_i, &(trunk_mib, arena_bytes)) in [
        (6_267usize, 77usize * GIB + 256 * MIB),
        (7_002usize, 98usize * GIB + 512 * MIB),
    ]
    .iter()
    .enumerate()
    {
        let mut prev_vram_exp = usize::MAX;
        for (c_i, &(max_kv_toks, min_reclaim_mib)) in [
            (262_144usize, 1_900usize),
            (524_288usize, 3_800usize),
            (1_048_576usize, 7_700usize),
        ]
        .iter()
        .enumerate()
        {
            let dsa_kv_q8 = 12usize * max_kv_toks * MLA_ROW_Q8_BYTES;
            let kpool_q8 = 12usize * (max_kv_toks / 4) * IDX_KPOOL_Q8_ROW_BYTES;
            let res_vram = compute_hy4_runtime_reserve_bytes(true, arena_bytes);
            let res_host = compute_hy4_runtime_reserve_bytes(true, arena_bytes + dsa_kv_q8);
            let plan_vram = plan_hy4_vram_budget(&Hy4VramBudgetInput {
                trunk_bytes: trunk_mib * MIB,
                dsa_kv_bytes: dsa_kv_q8 + kpool_q8,
                swa_kv_bytes: swa_kv_4slots,
                scratch_bytes: 302 * MIB,
                dfly_bytes: 423 * MIB,
                pcie_scratch_bytes: 12 * MIB,
                cuda_runtime_reserve_bytes: res_vram,
                requested_experts_mib: 16_000,
                peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + (m_i * 4 + c_i) as u64, "plan_vram", e))?;
            let plan_host = plan_hy4_vram_budget(&Hy4VramBudgetInput {
                trunk_bytes: trunk_mib * MIB,
                dsa_kv_bytes: kpool_q8,
                swa_kv_bytes: swa_kv_4slots,
                scratch_bytes: 302 * MIB,
                dfly_bytes: 423 * MIB,
                pcie_scratch_bytes: 12 * MIB,
                cuda_runtime_reserve_bytes: res_host,
                requested_experts_mib: 16_000,
                peak_cap_bytes: VRAM_WATCHDOG_CAP_BYTES,
            })
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + (m_i * 4 + c_i) as u64, "plan_host", e))?;
            let reclaimed = plan_host
                .expert_budget_bytes
                .saturating_sub(plan_vram.expert_budget_bytes);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + (m_i * 4 + c_i) as u64,
                plan_vram.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                    && plan_host.projected_peak_bytes <= VRAM_SAFE_PEAK_TARGET_BYTES
                    && plan_vram.watchdog_headroom_bytes >= 72 * MIB
                    && plan_host.watchdog_headroom_bytes >= 72 * MIB
                    && plan_vram.expert_budget_bytes < prev_vram_exp
                    && res_host >= res_vram
                    && reclaimed >= min_reclaim_mib * MIB,
                "plan_hy4_vram_budget stays <=21,432 MiB at 256K/512K/1M and dsa_kv_host reclaims full DSA KV VRAM for vcache experts",
                || {
                    format!(
                        "m={m_i} ctx={max_kv_toks} vram_exp={}MiB host_exp={}MiB reclaimed={}MiB min={min_reclaim_mib}MiB",
                        plan_vram.expert_budget_bytes / MIB,
                        plan_host.expert_budget_bytes / MIB,
                        reclaimed / MIB
                    )
                },
            )?;
            prev_vram_exp = plan_vram.expert_budget_bytes;
            checks += 1;
        }
    }

    const TWO_PI: f64 = std::f64::consts::TAU;
    const INV_TWO_PI: f64 = 1.0 / TWO_PI;
    let rand_pos = 262_144usize + rng.next_usize(1_048_576 - 262_144);
    let positions = [262_144usize, 524_288, 1_048_576, 10_485_760, rand_pos];
    let mut max_w11_err = 0.0f64;
    let mut max_legacy_f32_1m_err = 0.0f64;
    let mut max_legacy_f32_sfu_1m_err = 0.0f64;
    for &theta in &[10_000.0f64, 10_000_000.0f64] {
        for &pos in &positions {
            for pair in 0..32usize {
                let exp = -(2.0 * (pair as f64)) / 64.0;
                let freq_d = theta.powf(exp);
                let ang_d = (pos as f64) * freq_d;
                let ref_s = ang_d.sin();
                let ref_c = ang_d.cos();
                let ang_red = ang_d - TWO_PI * (ang_d * INV_TWO_PI).round();
                let ang_red_f32 = ang_red as f32;
                let w11_s = ang_red_f32.sin() as f64;
                let w11_c = ang_red_f32.cos() as f64;
                let err = (w11_s - ref_s).abs().max((w11_c - ref_c).abs());
                if err > max_w11_err {
                    max_w11_err = err;
                }
                if pos == 1_048_576 {
                    let leg_ang = (pos as f32) * (freq_d as f32);
                    let leg_e = ((leg_ang.sin() as f64) - ref_s)
                        .abs()
                        .max(((leg_ang.cos() as f64) - ref_c).abs());
                    if leg_e > max_legacy_f32_1m_err {
                        max_legacy_f32_1m_err = leg_e;
                    }
                    let sfu_red =
                        leg_ang - (TWO_PI as f32) * (leg_ang * (INV_TWO_PI as f32)).round();
                    let sfu_e = ((sfu_red.sin() as f64) - ref_s)
                        .abs()
                        .max(((sfu_red.cos() as f64) - ref_c).abs());
                    if sfu_e > max_legacy_f32_sfu_1m_err {
                        max_legacy_f32_sfu_1m_err = sfu_e;
                    }
                }
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        max_w11_err < 1e-6
            && max_legacy_f32_1m_err > 5e-3
            && max_legacy_f32_sfu_1m_err > 0.02,
        "Wave-11 FP64 RoPE 2*pi range reduction holds <1e-6 accuracy across 256K..10M while legacy f32 & f32-SFU drift severely at 1M",
        || {
            format!(
                "max_w11_err={max_w11_err:.3e} legacy_f32_1m={max_legacy_f32_1m_err:.3e} legacy_sfu_1m={max_legacy_f32_sfu_1m_err:.3e}"
            )
        },
    )?;
    checks += 1;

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
    let mut first_w8_vc_hash: Option<(u64, u64)> = None;
    let mut first_w9a_vc_hash: Option<(u64, u64)> = None;
    let mut first_w9_dsa_hash: Option<(u64, u64)> = None;
    let mut first_w10a_dfly_hash: Option<(u64, u64)> = None;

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
        let (w8_vc_checks, w8_vc_hash) = run_hy4_w8_vcache_policy_dst(seed, cfg.ticks)?;
        checks += w8_vc_checks;
        if first_w8_vc_hash.is_none() {
            first_w8_vc_hash = Some((seed, w8_vc_hash));
        }
        checks += run_hy4_w8_vram_budget_and_scratch_alias_diff(seed)?;
        checks += run_hy4_w8_dfly_adaptive_controller_dst(seed)?;
        checks += run_hy4_w9a_dfly_isolation_and_roi_dst(seed)?;
        let (w9a_vc_checks, w9a_vc_hash) = run_hy4_w9a_vcache_policy_dst(seed, cfg.ticks)?;
        checks += w9a_vc_checks;
        if first_w9a_vc_hash.is_none() {
            first_w9a_vc_hash = Some((seed, w9a_vc_hash));
        }
        let (w9_dsa_checks, w9_dsa_hash) = run_hy4_w9_dsa_indexer_oracle_dst(seed)?;
        checks += w9_dsa_checks;
        if first_w9_dsa_hash.is_none() {
            first_w9_dsa_hash = Some((seed, w9_dsa_hash));
        }
        let (w10a_dfly_checks, w10a_dfly_hash) = run_hy4_w10a_dfly_and_vram_alias_dst(seed)?;
        checks += w10a_dfly_checks;
        if first_w10a_dfly_hash.is_none() {
            first_w10a_dfly_hash = Some((seed, w10a_dfly_hash));
        }
        checks += run_hy4_w11_long_ctx_vram_alias_and_rope_f64_dst(seed)?;
        checks += run_hy4_prefill_pcie_and_fp16_boundary_diff(seed)?;
        if is_heavy {
            checks += run_dyn_act_and_row_pool_diff(seed)?;
            checks += run_hy4_w4_row_dot_4r_diff(seed, idx == 0)?;
            checks += run_fast_moe_pool_diff(seed, idx == 0)?;
            checks += run_hy4_w5_c7_fast_moe_schedule_and_prefill_diff(seed, idx == 0)?;
            checks += run_hy4_w8_odd_batch_12t_cpu_moe_diff(seed, idx == 0)?;
            checks += run_hy4_attn_and_engram_layer_f64_diff(seed)?;
            checks += run_hy4_w8_cpu_moe_prefill_engram_and_rowpool_diff(seed, idx == 0)?;
            checks += run_hy4_w9a_fast_moe_f16_out_and_tiled_prefill_diff(seed, idx == 0)?;
            checks += run_hy4_w10a_fast_moe_r4_parity_diff(seed, idx == 0)?;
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
            + cfg.ticks.clamp(32, 80)
            + 16
            + 12
            + 8;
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
    if let Some((seed, exp_hash)) = first_w8_vc_hash {
        let (_, replay_hash) = run_hy4_w8_vcache_policy_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w8_vcache_policy_deterministic_replay",
            seed,
            cfg.ticks.clamp(32, 80),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-8 AdaptiveVcache policy trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w9a_vc_hash {
        let (_, replay_hash) = run_hy4_w9a_vcache_policy_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "hy4_w9a_vcache_policy_deterministic_replay",
            seed,
            cfg.ticks.clamp(32, 80),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-9A AdaptiveVcache batch-decay/budget trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w9_dsa_hash {
        let (_, replay_hash) = run_hy4_w9_dsa_indexer_oracle_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_w9_dsa_indexer_oracle_deterministic_replay",
            seed,
            12,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-9 DSA compressed_indexer block-union and paged-tail trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w10a_dfly_hash {
        let (_, replay_hash) = run_hy4_w10a_dfly_and_vram_alias_dst(seed)?;
        check_invariant(
            SUITE,
            "hy4_w10a_dfly_and_vram_alias_deterministic_replay",
            seed,
            8,
            replay_hash == exp_hash,
            "identical seed produces bit-identical Hy4 Wave-10A DFly2 slope_2, graduated j1, cold-prior guard, and VRAM alias trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
