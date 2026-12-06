use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use ti_format::gguf::GgmlType;
use ti_qwen4::config::{
    align_2mib, plan_qwen4_vram_budget, BackingStoragePolicy, NumaNode0Policy, Qwen4BudgetInput,
    Qwen4Config, Qwen4KvQuant, Qwen4RuntimeConfig, CUDA_SLAB_BYTES, DEFAULT_DFLASH2_MAX_K,
    DEFAULT_PLE_EOS_TOKEN_ID, DEFAULT_PLE_IMAGE_TOKEN_ID, DEFAULT_PLE_MULTIPLIERS,
    DEFAULT_VCACHE_MAX_SWAPS, MAX_DFLASH2_K, VRAM_HARD_CAP_MIB, ZONE_A_HARD_CAP_MIB,
};
use ti_qwen4::dflash2::{
    parse_df2p_header, Dflash2Config, Dflash2Dtype, Dflash2RingLog, DFLASH2_MAGIC,
    DFLASH2_RING_SLOTS, DFLASH2_RING_WINDOW, DFLASH2_VERSION,
};
use ti_qwen4::moe::{expert_quant_support, OwnedCpuMoe};
use ti_qwen4::mtp::argmax_and_top1_prob;
use ti_qwen4::oracle::MiniQwen4State;
use ti_qwen4::ple::PleConvState;
use ti_qwen4::ptx::{audit_ptx_sm75, QWEN4_CUDA_SRC};
use ti_qwen4::state::GdnCheckpointPool;
use ti_qwen4::vcache::{
    adaptive_max_swaps_for_coverage, align256, plan_prefill_hot_promotions,
    recommended_prefill_promote_budget, supports_gpu_soa16, LayerExpertLayout, PcieAutoTracker,
    Qwen4Vcache, MAX_DMA_RING_TOTAL_BYTES, QWEN4_VRAM_HARD_CAP_BYTES,
};

use ti_server::qwen4_runner::plan_prefill_chunk_splits;
use ti_server::tokenizer::{QWEN_IM_START_ID, QWEN_THINK_OPEN_ID};

use crate::diff_qwen4::build_mini_qwen4_model;
use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempFileGuard,
};

const SUITE: &str = "qwen4_dst";

fn qfn_synthetic_config() -> Qwen4Config {
    let n_layer_all = 48usize;
    let is_recr: Vec<bool> = (0..n_layer_all).map(|il| (il + 1) % 4 != 0).collect();
    let compress_ratios: Vec<u32> = is_recr.iter().map(|&r| if r { 0 } else { 4 }).collect();
    Qwen4Config {
        n_layer_all,
        nextn_predict_layers: 0,
        n_layer: n_layer_all,
        n_embd: 4096,
        vocab_size: 248_320,
        context_length: 262_144,
        rms_eps: 1e-6,
        full_attention_interval: 4,
        is_recr,
        hc_mult: 4,
        hc_low_rank: 256,
        ssm_state_size: 128,
        ssm_group_count: 16,
        ssm_time_step_rank: 48,
        ssm_inner_size: 6144,
        ssm_conv_kernel: 4,
        n_head: 32,
        n_head_kv: 2,
        n_embd_head_k: 256,
        n_embd_head_v: 256,
        indexer_head_count: 16,
        indexer_key_length: 128,
        indexer_top_k: 2048,
        compress_ratios,
        n_rot: 64,
        rope_sections: [11, 11, 10, 0],
        rope_freq_base: 10_000_000.0,
        n_expert: 512,
        n_expert_used: 10,
        n_ff_exp: 640,
        n_ff_shexp: 1024,
        ple_layers: vec![2, 6, 10, 14, 18, 22, 26, 30],
        ple_ngram_size: 3,
        ple_heads_per_ngram: 4,
        ple_n_heads: 8,
        ple_head_dim: 512,
        ple_conv_kernel: 4,
        ple_eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
        ple_image_token_id: DEFAULT_PLE_IMAGE_TOKEN_ID,
        ple_layer_multipliers: DEFAULT_PLE_MULTIPLIERS.to_vec(),
        ple_head_offsets: (0..8).map(|i| i * 65_536).collect(),
        ple_head_vocab_sizes: vec![65_536; 8],
        tokenizer_pre: "qwen35".to_string(),
    }
}

fn qwen4_35b_synthetic_config() -> Qwen4Config {
    let n_layer = 40usize;
    let n_layer_all = 41usize;
    let is_recr: Vec<bool> = (0..n_layer_all)
        .map(|il| il < n_layer && ((il + 1) % 4 != 0))
        .collect();
    let compress_ratios: Vec<u32> = is_recr.iter().map(|&r| if r { 0 } else { 4 }).collect();
    Qwen4Config {
        n_layer_all,
        nextn_predict_layers: 1,
        n_layer,
        n_embd: 2048,
        vocab_size: 248_320,
        context_length: 262_144,
        rms_eps: 1e-6,
        full_attention_interval: 4,
        is_recr,
        hc_mult: 4,
        hc_low_rank: 128,
        ssm_state_size: 128,
        ssm_group_count: 16,
        ssm_time_step_rank: 32,
        ssm_inner_size: 4096,
        ssm_conv_kernel: 4,
        n_head: 16,
        n_head_kv: 2,
        n_embd_head_k: 256,
        n_embd_head_v: 256,
        indexer_head_count: 16,
        indexer_key_length: 128,
        indexer_top_k: 2048,
        compress_ratios,
        n_rot: 64,
        rope_sections: [11, 11, 10, 0],
        rope_freq_base: 10_000_000.0,
        n_expert: 256,
        n_expert_used: 8,
        n_ff_exp: 512,
        n_ff_shexp: 512,
        ple_layers: Vec::new(),
        ple_ngram_size: 0,
        ple_heads_per_ngram: 0,
        ple_n_heads: 0,
        ple_head_dim: 0,
        ple_conv_kernel: 0,
        ple_eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
        ple_image_token_id: DEFAULT_PLE_IMAGE_TOKEN_ID,
        ple_layer_multipliers: Vec::new(),
        ple_head_offsets: Vec::new(),
        ple_head_vocab_sizes: Vec::new(),
        tokenizer_pre: "qwen4".to_string(),
    }
}

fn run_vram_budget_and_runtime_config_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "vram_budget_and_runtime_config";
    let mut rng = SimRng::new(seed ^ 0x5200_0001);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let qfn = qfn_synthetic_config();
    let q35 = qwen4_35b_synthetic_config();

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        qfn.n_gdn_trunk() == 36
            && qfn.n_qsa_trunk() == 12
            && qfn.n_qsa_total() == 12
            && !qfn.has_mtp()
            && qfn.mtp_layer().is_none()
            && qfn.hc_dim() == 16_384
            && qfn.gdn_conv_ch() == 10_240
            && qfn.ple_conv_history_len() == 9,
        "QFN 48L derived dimensions match exact spec",
        || format!("gdn={} qsa={} hc_dim={}", qfn.n_gdn_trunk(), qfn.n_qsa_trunk(), qfn.hc_dim()),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        q35.n_gdn_trunk() == 30
            && q35.n_qsa_trunk() == 10
            && q35.n_qsa_total() == 11
            && q35.has_mtp()
            && q35.mtp_layer() == Some(40)
            && q35.is_qsa(40)
            && q35.qsa_slot_index(40) == Some(10)
            && q35.gdn_slot_index(40).is_none()
            && q35.ple_conv_history_len() == 0,
        "Qwen4-35B-A3B 40L+MTP(blk.40) derived dimensions match exact spec",
        || format!("gdn={} qsa_tot={} mtp={:?}", q35.n_gdn_trunk(), q35.n_qsa_total(), q35.mtp_layer()),
    )?;
    checks += 2;

    let hard_vram = VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a = ZONE_A_HARD_CAP_MIB * 1024 * 1024;
    let jitter_dense = rng.range_usize(0, 64) * 1024 * 1024;
    let qfn_dense = (4_600 * 1024 * 1024) + jitter_dense;
    let qfn_routed_total = 78usize * 1024 * 1024 * 1024;
    let qfn_mean_exp = 3_250_000usize;
    let qfn_r4 = 56usize * 1024 * 1024 * 1024;
    let qfn_ple = 52usize * 1024 * 1024 * 1024;

    let plan_qfn_262k = plan_qwen4_vram_budget(
        &qfn,
        &Qwen4BudgetInput {
            dense_vram_bytes: qfn_dense,
            total_routed_bytes: qfn_routed_total,
            mean_expert_bytes: qfn_mean_exp,
            total_r4_bytes: qfn_r4,
            ple_table_bytes: qfn_ple,
            max_context: 262_144,
            max_slots: 1,
            kv_quant: if rng.chance(1, 2) {
                Qwen4KvQuant::Int8
            } else {
                Qwen4KvQuant::Q8_0
            },
            qsa_kv_host: false,
            ple_pin_zone_a: false,
            vram_cap_bytes: hard_vram + 1024 * 1024 * 1024,
            zone_a_cap_bytes: hard_zone_a,
            vcache_override_bytes: None,
            scratch_vram_bytes: 512 * 1024 * 1024,
            cuda_context_overhead_bytes: 384 * 1024 * 1024,
        },
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "QFN 262K VRAM budget must fit", e))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        !plan_qfn_262k.full_resident_moe
            && plan_qfn_262k.total_vram_bytes <= hard_vram
            && plan_qfn_262k.vram_cap_bytes == hard_vram
            && plan_qfn_262k.kv_vram_bytes > 0
            && plan_qfn_262k.kv_host_uva_bytes == 0
            && plan_qfn_262k.vcache_slots > 0
            && plan_qfn_262k.total_zone_a_bytes <= hard_zone_a
            && plan_qfn_262k.ple_zone_a_bytes == 0
            && plan_qfn_262k.total_vram_bytes % CUDA_SLAB_BYTES == 0
            && plan_qfn_262k.vcache_vram_bytes % CUDA_SLAB_BYTES == 0,
        "QFN 262K VRAM respects 21,432 MiB cap, 145 GiB Zone-A cap, and 2 MiB slab alignment",
        || format!("plan={plan_qfn_262k:?}"),
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ (plan_qfn_262k.total_vram_bytes as u64);
    checks += 1;

    for (ci, &ctx_len) in [393_216usize, 524_288, 1_048_576].iter().enumerate() {
        let plan_uva = plan_qwen4_vram_budget(
            &qfn,
            &Qwen4BudgetInput {
                dense_vram_bytes: qfn_dense,
                total_routed_bytes: qfn_routed_total,
                mean_expert_bytes: qfn_mean_exp,
                total_r4_bytes: qfn_r4,
                ple_table_bytes: qfn_ple,
                max_context: ctx_len,
                max_slots: 1,
                kv_quant: Qwen4KvQuant::Q8_0,
                qsa_kv_host: true,
                ple_pin_zone_a: false,
                vram_cap_bytes: hard_vram,
                zone_a_cap_bytes: hard_zone_a,
                vcache_override_bytes: None,
                scratch_vram_bytes: 512 * 1024 * 1024,
                cuda_context_overhead_bytes: 384 * 1024 * 1024,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + ci) as u64, "QFN UVA must fit", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + ci) as u64,
            plan_uva.qsa_kv_host
                && plan_uva.kv_vram_bytes == 0
                && plan_uva.kv_host_uva_bytes > 0
                && plan_uva.vcache_vram_bytes >= plan_qfn_262k.vcache_vram_bytes
                && plan_uva.vcache_slots >= plan_qfn_262k.vcache_slots
                && plan_uva.total_vram_bytes <= hard_vram
                && plan_uva.total_zone_a_bytes <= hard_zone_a,
            "QFN Host-UVA 384K/512K/1M offloads QSA KV without losing VRAM expert slots",
            || format!("ctx={ctx_len} uva={plan_uva:?} base262k={plan_qfn_262k:?}"),
        )?;
        trace = trace.wrapping_mul(0x100000001b3) ^ (plan_uva.kv_host_uva_bytes as u64);
        checks += 1;
    }

    let q35_routed = 11_200usize * 1024 * 1024;
    let q35_dense = 2_400usize * 1024 * 1024 + rng.range_usize(0, 32) * 1024 * 1024;
    for (ci, &(ctx_len, use_uva)) in [(262_144usize, false), (524_288, true), (1_048_576, true)]
        .iter()
        .enumerate()
    {
        let plan_35b = plan_qwen4_vram_budget(
            &q35,
            &Qwen4BudgetInput {
                dense_vram_bytes: q35_dense,
                total_routed_bytes: q35_routed,
                mean_expert_bytes: 1_100_000,
                total_r4_bytes: q35_routed,
                ple_table_bytes: 0,
                max_context: ctx_len,
                max_slots: 1,
                kv_quant: Qwen4KvQuant::Int8,
                qsa_kv_host: use_uva,
                ple_pin_zone_a: false,
                vram_cap_bytes: hard_vram,
                zone_a_cap_bytes: hard_zone_a,
                vcache_override_bytes: None,
                scratch_vram_bytes: 384 * 1024 * 1024,
                cuda_context_overhead_bytes: 384 * 1024 * 1024,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (20 + ci) as u64, "35B full-resident fits", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            (20 + ci) as u64,
            plan_35b.full_resident_moe
                && plan_35b.vcache_slots == q35.n_layer_all * q35.n_expert
                && plan_35b.r4_zone_a_bytes == 0
                && plan_35b.total_zone_a_bytes == 0
                && plan_35b.total_vram_bytes <= hard_vram
                && plan_35b.ple_conv_state_vram_bytes == 0,
            "Qwen4-35B-A3B selects full_resident_moe with zero Zone-A R4 waste and <= 21,432 MiB VRAM",
            || format!("ctx={ctx_len} uva={use_uva} plan={plan_35b:?}"),
        )?;
        trace = trace.wrapping_mul(0x100000001b3) ^ (plan_35b.vcache_vram_bytes as u64);
        checks += 1;
    }

    let oom_vram = plan_qwen4_vram_budget(
        &qfn,
        &Qwen4BudgetInput {
            dense_vram_bytes: hard_vram + CUDA_SLAB_BYTES,
            total_routed_bytes: qfn_routed_total,
            mean_expert_bytes: qfn_mean_exp,
            total_r4_bytes: 0,
            ple_table_bytes: 0,
            max_context: 4096,
            max_slots: 1,
            kv_quant: Qwen4KvQuant::Q8_0,
            qsa_kv_host: false,
            ple_pin_zone_a: false,
            vram_cap_bytes: hard_vram,
            zone_a_cap_bytes: hard_zone_a,
            vcache_override_bytes: None,
            scratch_vram_bytes: 0,
            cuda_context_overhead_bytes: 0,
        },
    );
    let oom_zone_a = plan_qwen4_vram_budget(
        &qfn,
        &Qwen4BudgetInput {
            dense_vram_bytes: qfn_dense,
            total_routed_bytes: qfn_routed_total,
            mean_expert_bytes: qfn_mean_exp,
            total_r4_bytes: 100usize * 1024 * 1024 * 1024,
            ple_table_bytes: 55usize * 1024 * 1024 * 1024,
            max_context: 4096,
            max_slots: 1,
            kv_quant: Qwen4KvQuant::Q8_0,
            qsa_kv_host: false,
            ple_pin_zone_a: true,
            vram_cap_bytes: hard_vram,
            zone_a_cap_bytes: hard_zone_a,
            vcache_override_bytes: None,
            scratch_vram_bytes: 256 * 1024 * 1024,
            cuda_context_overhead_bytes: 256 * 1024 * 1024,
        },
    );
    let zero_ctx = plan_qwen4_vram_budget(
        &qfn,
        &Qwen4BudgetInput {
            dense_vram_bytes: 1024,
            total_routed_bytes: 1024,
            mean_expert_bytes: 1024,
            total_r4_bytes: 0,
            ple_table_bytes: 0,
            max_context: 0,
            max_slots: 1,
            kv_quant: Qwen4KvQuant::Int8,
            qsa_kv_host: false,
            ple_pin_zone_a: false,
            vram_cap_bytes: hard_vram,
            zone_a_cap_bytes: hard_zone_a,
            vcache_override_bytes: None,
            scratch_vram_bytes: 0,
            cuda_context_overhead_bytes: 0,
        },
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        oom_vram.is_err() && oom_zone_a.is_err() && zero_ctx.is_err(),
        "plan_qwen4_vram_budget deterministically rejects VRAM OOM, Zone-A OOM, and zero context",
        || format!("vram={oom_vram:?} zone_a={oom_zone_a:?} zero={zero_ctx:?}"),
    )?;
    checks += 1;

    let mut env_map: BTreeMap<&str, String> = BTreeMap::new();
    env_map.insert("TI_QWEN4_DETERMINISTIC", "true".to_string());
    env_map.insert("TI_QWEN4_THREADS", "12".to_string());
    env_map.insert("TI_QWEN4_VRAM_CAP_MIB", "21432".to_string());
    env_map.insert("TI_QWEN4_ZONE_A_CAP_MIB", "148480".to_string());
    env_map.insert("TI_QWEN4_MAX_CONTEXT", "524288".to_string());
    env_map.insert("TI_QWEN4_MAX_SLOTS", "4".to_string());
    env_map.insert("TI_QWEN4_KV_QUANT", "int8".to_string());
    env_map.insert("TI_QWEN4_QSA_KV_HOST", "1".to_string());
    env_map.insert("TI_QWEN4_MTP_DRAFT_LEN", "3".to_string());
    env_map.insert("TI_QWEN4_PREFILL_PCIE_FRAC", "0.75".to_string());
    env_map.insert("TI_QWEN4_NUMA_NODE0", "preferred".to_string());
    env_map.insert("TI_QWEN4_BACKING_STORAGE", "dax".to_string());
    let parsed = Qwen4RuntimeConfig::parse_from(|k| env_map.get(k).cloned())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 31, "valid runtime config parses", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        31,
        parsed.deterministic
            && parsed.cpu_threads == 12
            && parsed.vram_cap_mib == VRAM_HARD_CAP_MIB
            && parsed.zone_a_cap_mib == ZONE_A_HARD_CAP_MIB
            && parsed.max_context == Some(524_288)
            && parsed.max_slots == 4
            && parsed.kv_quant == Qwen4KvQuant::Int8
            && parsed.qsa_kv_host
            && parsed.numa_node0 == NumaNode0Policy::Preferred
            && parsed.backing_storage == BackingStoragePolicy::Dax,
        "Qwen4RuntimeConfig::parse_from parses all valid keys accurately",
        || format!("parsed={parsed:?}"),
    )?;

    let bad_cases = [
        ("TI_QWEN4_KV_QUANT", "q4_0"),
        ("TI_QWEN4_KV_QUANT", "q2_0"),
        ("TI_QWEN4_THREADS", "0"),
        ("TI_QWEN4_THREADS", "65"),
        ("TI_QWEN4_VRAM_CAP_MIB", "21433"),
        ("TI_QWEN4_ZONE_A_CAP_MIB", "148481"),
        ("TI_QWEN4_MAX_SLOTS", "0"),
        ("TI_QWEN4_MAX_SLOTS", "65"),
        ("TI_QWEN4_PREFILL_PCIE_FRAC", "1.25"),
        ("TI_QWEN4_PREFILL_PCIE_FRAC", "NaN"),
        ("TI_QWEN4_QSA_KV_HOST", "maybe"),
        ("TI_QWEN4_NUMA_NODE0", "node1"),
        ("TI_QWEN4_BACKING_STORAGE", "nvme"),
    ];
    for (bi, &(k, v)) in bad_cases.iter().enumerate() {
        let res = Qwen4RuntimeConfig::parse_from(|key| if key == k { Some(v.to_string()) } else { None });
        check_invariant(
            SUITE,
            scenario,
            seed,
            (40 + bi) as u64,
            res.is_err(),
            "Qwen4RuntimeConfig rejects invalid/sub-8bit/over-cap settings",
            || format!("key={k} val={v} unexpectedly parsed as {res:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        60,
        align_2mib(0) == 0
            && align_2mib(1) == CUDA_SLAB_BYTES
            && align_2mib(CUDA_SLAB_BYTES) == CUDA_SLAB_BYTES
            && align_2mib(CUDA_SLAB_BYTES + 1) == 2 * CUDA_SLAB_BYTES
            && Qwen4KvQuant::Int8.bytes_per_kv_elem(256) == 260
            && Qwen4KvQuant::Q8_0.bytes_per_kv_elem(256) == 272
            && Qwen4KvQuant::F16.bytes_per_kv_elem(256) == 512,
        "2 MiB slab align and >=8-bit KV element byte formulas match exact ABI",
        || "align_2mib or Qwen4KvQuant mismatch".to_string(),
    )?;
    checks += 3;

    Ok((checks, trace))
}

fn run_vcache_layout_sizeclass_and_dma_ring_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "vcache_layout_mixed_quant_sizeclass_dma_ring";
    let mut rng = SimRng::new(seed ^ 0x5200_0002);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        QWEN4_VRAM_HARD_CAP_BYTES == VRAM_HARD_CAP_MIB * 1024 * 1024
            && MAX_DMA_RING_TOTAL_BYTES == 256 * 1024 * 1024,
        "Vcache VRAM hard cap == 21,432 MiB and DMA ring hard cap == 256 MiB",
        || format!("vram={QWEN4_VRAM_HARD_CAP_BYTES} dma={MAX_DMA_RING_TOTAL_BYTES}"),
    )?;

    for i in 0..32usize {
        let v = rng.range_usize(0, 10_000_000);
        let a = align256(v);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (1 + i) as u64,
            a >= v && a % 256 == 0 && a - v < 256,
            "align256 rounds up to exact 256-byte boundary",
            || format!("v={v} a={a}"),
        )?;
    }
    checks += 2;

    let soa_yes = [
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
    ];
    let soa_no = [
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::F32,
    ];
    for &ty in &soa_yes {
        check_invariant(
            SUITE,
            scenario,
            seed,
            40,
            supports_gpu_soa16(ty) && expert_quant_support(ty).gpu_soa16,
            "IQ/Q2_0 quant supports GPU SOA16",
            || format!("{ty:?}"),
        )?;
    }
    for &ty in &soa_no {
        check_invariant(
            SUITE,
            scenario,
            seed,
            41,
            !supports_gpu_soa16(ty),
            "K-quant/dense quant does not advertise IQ SOA16",
            || format!("{ty:?}"),
        )?;
    }
    checks += 2;

    let layer_patterns = [
        (GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ4_NL),
        (GgmlType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::Q2_0),
        (GgmlType::IQ2_XS, GgmlType::IQ3_S, GgmlType::IQ4_NL),
        (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0),
    ];

    let d = 256usize;
    let ff = 640usize;
    let mut size_classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut max_stride = 0usize;

    for il in 0..48usize {
        let (g_ty, u_ty, d_ty) = layer_patterns[(il + rng.next_usize(layer_patterns.len())) % layer_patterns.len()];
        let use_ff = if matches!(d_ty, GgmlType::IQ4_NL | GgmlType::Q2_0 | GgmlType::Q8_0) {
            ff
        } else {
            512
        };
        let g_b = use_ff * g_ty.nbytes(d).unwrap();
        let u_b = use_ff * u_ty.nbytes(d).unwrap();
        let d_b = d * d_ty.nbytes(use_ff).unwrap();
        let moe = OwnedCpuMoe::new_synthetic_layer(
            d,
            use_ff,
            1,
            1,
            g_ty,
            vec![0u8; g_b],
            u_ty,
            vec![0u8; u_b],
            d_ty,
            vec![0u8; d_b],
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (50 + il) as u64, "synthetic layer", e))?;

        let lay_soa = LayerExpertLayout::from_moe_ref(&moe.dispatch.layers[0], true);
        let lay_raw = LayerExpertLayout::from_moe_ref(&moe.dispatch.layers[0], false);

        check_invariant(
            SUITE,
            scenario,
            seed,
            (50 + il) as u64,
            lay_soa.up_off % 256 == 0
                && lay_soa.down_off % 256 == 0
                && lay_soa.slot_stride % 256 == 0
                && lay_soa.up_off >= lay_soa.gate_bytes
                && lay_soa.down_off >= lay_soa.up_off + lay_soa.up_bytes
                && lay_soa.slot_stride >= lay_soa.down_off + lay_soa.down_bytes
                && (lay_soa.same_gu || !lay_soa.gu_soa16)
                && lay_soa.gu_soa16 == (g_ty == u_ty && supports_gpu_soa16(g_ty))
                && lay_soa.down_soa16 == supports_gpu_soa16(d_ty)
                && !lay_raw.gu_soa16
                && !lay_raw.down_soa16,
            "LayerExpertLayout enforces 256B alignment and bans gu_soa16 whenever same_gu == false",
            || format!("L{il} ({g_ty:?}/{u_ty:?}/{d_ty:?}) lay={lay_soa:?}"),
        )?;

        max_stride = max_stride.max(lay_soa.slot_stride);
        size_classes.entry(lay_soa.slot_stride).or_default().push(il);
        trace = trace.wrapping_mul(0x100000001b3) ^ (lay_soa.slot_stride as u64);
    }

    let total_layers_grouped: usize = size_classes.values().map(Vec::len).sum();
    let realistic_max_exp = align256(3_600_000usize);
    let max_by_cap = (MAX_DMA_RING_TOTAL_BYTES / realistic_max_exp).max(2);
    let ring_slots = 6usize.clamp(2, max_by_cap);
    check_invariant(
        SUITE,
        scenario,
        seed,
        120,
        total_layers_grouped == 48
            && size_classes.len() >= 2
            && max_stride > 0
            && ring_slots * realistic_max_exp <= MAX_DMA_RING_TOTAL_BYTES,
        "48-layer QFN mixed-quant partitions cleanly into size classes with DMA ring <= 256 MiB",
        || format!("classes={} total={} ring_bytes={}", size_classes.len(), total_layers_grouped, ring_slots * realistic_max_exp),
    )?;
    checks += 2;

    let tf = TempFileGuard::new("qwen4_prof", seed, "bin");
    let n_entries = 16usize;
    let exp_counts: Vec<u64> = (0..n_entries).map(|_| rng.next_u64() % 10_000).collect();
    {
        let mut f = std::fs::File::create(tf.path())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 121, "create profile", e.to_string()))?;
        for &c in &exp_counts {
            f.write_all(&c.to_le_bytes())
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 121, "write profile", e.to_string()))?;
        }
    }
    let loaded = Qwen4Vcache::load_profile_counts(tf.path(), n_entries);
    let wrong_len = Qwen4Vcache::load_profile_counts(tf.path(), n_entries + 1);
    check_invariant(
        SUITE,
        scenario,
        seed,
        122,
        loaded.as_deref() == Some(exp_counts.as_slice()) && wrong_len.is_none(),
        "Qwen4Vcache::load_profile_counts roundtrips valid counts and rejects wrong length",
        || format!("loaded={loaded:?} wrong_len={wrong_len:?}"),
    )?;
    checks += 1;

    Ok((checks, trace))
}

fn run_checkpoint_ple_and_spec_rollback_dst(
    seed: u64,
    is_heavy: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "gdn_checkpoint_ple_conv_and_mtp_spec_rollback";
    let mut rng = SimRng::new(seed ^ 0x5200_0003);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let mut pool = GdnCheckpointPool::new(16 * 1024 * 1024);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        pool.is_empty() && pool.len() == 0 && pool.total_bytes() == 0,
        "fresh GdnCheckpointPool starts empty with 0 bytes",
        || format!("len={} bytes={}", pool.len(), pool.total_bytes()),
    )?;
    pool.clear();

    let seq_len = rng.range_usize(12, 40);
    let toks: Vec<i32> = (0..seq_len).map(|_| rng.range_i32(1, 248_000)).collect();
    let h0 = GdnCheckpointPool::hash_tokens(&toks);
    let h0_again = GdnCheckpointPool::hash_tokens(&toks);
    let h_short = GdnCheckpointPool::hash_tokens(&toks[..seq_len - 1]);
    let mut flipped = toks.clone();
    let flip_idx = rng.next_usize(seq_len);
    flipped[flip_idx] ^= 1;
    let h_flip = GdnCheckpointPool::hash_tokens(&flipped);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        h0 == h0_again && h0 != h_short && h0 != h_flip,
        "GdnCheckpointPool::hash_tokens is deterministic and sensitive to prefix length and token flips",
        || format!("h0={h0:x} short={h_short:x} flip={h_flip:x}"),
    )?;
    trace ^= h0;
    checks += 2;

    let hc_dim = 32usize;
    let conv_k = 4usize;
    let dil = 3usize;
    let w_conv: Vec<f32> = (0..hc_dim * conv_k).map(|_| rng.signed_f32(0.5)).collect();
    let mut st_live = PleConvState::new(hc_dim, conv_k, dil);
    let mut st_clean = PleConvState::new(hc_dim, conv_k, dil);
    let mut out_a = vec![0.0f32; hc_dim];
    let mut out_b = vec![0.0f32; hc_dim];

    let prefix_steps = rng.range_usize(5, 14);
    for _ in 0..prefix_steps {
        let x: Vec<f32> = (0..hc_dim).map(|_| rng.signed_f32(1.0)).collect();
        st_live.step_dilated_conv_silu(&x, &w_conv, &mut out_a);
        st_clean.step_dilated_conv_silu(&x, &w_conv, &mut out_b);
    }

    let snap = st_live.snapshot();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        st_live.restore(&snap[..snap.len() - 1]).is_err(),
        "PleConvState::restore rejects wrong snapshot length",
        || "expected Err on truncated snapshot".to_string(),
    )?;

    let spec_steps = rng.range_usize(2, 6);
    for _ in 0..spec_steps {
        let bogus: Vec<f32> = (0..hc_dim).map(|_| rng.signed_f32(4.0)).collect();
        st_live.step_dilated_conv_silu(&bogus, &w_conv, &mut out_a);
    }
    st_live
        .restore(&snap)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "PleConvState::restore", e))?;

    for step in 0..10usize {
        let x: Vec<f32> = (0..hc_dim).map(|_| rng.signed_f32(1.0)).collect();
        st_live.step_dilated_conv_silu(&x, &w_conv, &mut out_a);
        st_clean.step_dilated_conv_silu(&x, &w_conv, &mut out_b);
        for c in 0..hc_dim {
            check_invariant(
                SUITE,
                scenario,
                seed,
                (10 + step * hc_dim + c) as u64,
                out_a[c].to_bits() == out_b[c].to_bits(),
                "PleConvState post-restore output is bit-exact vs unpolluted clean path",
                || format!("step={step} c={c} live={} clean={}", out_a[c], out_b[c]),
            )?;
        }
    }
    st_live.reset();
    check_invariant(
        SUITE,
        scenario,
        seed,
        500,
        st_live.ring.iter().all(|&v| v == 0.0),
        "PleConvState::reset zeroes entire history ring",
        || "non-zero element after reset".to_string(),
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ (out_a[0].to_bits() as u64);
    checks += 3;

    if is_heavy {
        let model = build_mini_qwen4_model(&mut rng);
        let mut st_clean = MiniQwen4State::new(&model, false);
        let mut st_spec = MiniQwen4State::new(&model, false);
        let prompt = [2i32, 5, 9, 14, 3];
        for &tok in &prompt {
            let _ = model.forward_token(&mut st_clean, tok);
            let _ = model.forward_token(&mut st_spec, tok);
        }

        let shadow = st_spec.clone();
        let drafts = [11i32, 22, 7];
        for &dtok in &drafts {
            let _ = model.forward_token(&mut st_spec, dtok);
        }
        st_spec = shadow;

        let accepted_then_bonus = [11i32, 18, 25];
        for (si, &tok) in accepted_then_bonus.iter().enumerate() {
            let o_clean = model.forward_token(&mut st_clean, tok);
            let o_spec = model.forward_token(&mut st_spec, tok);
            for v in 0..model.vocab {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (600 + si * model.vocab + v) as u64,
                    o_spec.logits[v].to_bits() == o_clean.logits[v].to_bits(),
                    "MtpSpecShadow rollback restores GDN+PLE+QSA bit-exact post-reject logits",
                    || format!("si={si} v={v} spec={} clean={}", o_spec.logits[v], o_clean.logits[v]),
                )?;
            }
            trace = trace.wrapping_mul(0x100000001b3) ^ o_spec.logits[0].to_bits();
        }
        checks += 1;
    }

    Ok((checks, trace))
}

fn run_ptx_audit_and_argmax_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "ptx_sm75_audit_and_argmax_prob";
    let mut rng = SimRng::new(seed ^ 0x5200_0004);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let valid_ptx = ".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry k() { ret; }\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        audit_ptx_sm75(valid_ptx).is_ok(),
        "audit_ptx_sm75 accepts valid sm_75 PTX",
        || "valid sm_75 PTX rejected".to_string(),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        audit_ptx_sm75(".version 7.0\n.address_size 64\n").is_err(),
        "audit_ptx_sm75 rejects PTX missing .target sm_75",
        || "PTX missing .target sm_75 unexpectedly accepted".to_string(),
    )?;
    for (fi, &bad) in [
        "cp.async",
        "m16n8k16",
        "mma.sync.aligned.m16n8k16",
        ".bf16",
        ".target sm_80",
        ".target sm_86",
        ".target sm_89",
        ".target sm_90",
    ]
    .iter()
    .enumerate()
    {
        let ptx = format!(".version 7.0\n.target sm_75\n{bad}\n");
        check_invariant(
            SUITE,
            scenario,
            seed,
            (2 + fi) as u64,
            audit_ptx_sm75(&ptx).is_err(),
            "audit_ptx_sm75 rejects forbidden sm_80+ opcode/target",
            || format!("forbidden token {bad} unexpectedly accepted"),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        !QWEN4_CUDA_SRC.is_empty()
            && !QWEN4_CUDA_SRC.contains("cp.async")
            && !QWEN4_CUDA_SRC.contains("m16n8k16")
            && !QWEN4_CUDA_SRC.contains(".bf16"),
        "embedded qwen4_sm75.cu source has zero sm_80+ PTX opcodes",
        || "forbidden sm_80+ opcode found in QWEN4_CUDA_SRC".to_string(),
    )?;
    checks += 3;

    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        argmax_and_top1_prob(&[]) == (0, 0.0) && argmax_and_top1_prob(&[42.0]) == (0, 1.0),
        "argmax_and_top1_prob handles empty and singleton logits",
        || format!("empty={:?} single={:?}", argmax_and_top1_prob(&[]), argmax_and_top1_prob(&[42.0])),
    )?;

    let n = rng.range_usize(16, 256);
    let logits: Vec<f32> = (0..n).map(|_| rng.signed_f32(8.0)).collect();
    let shifted: Vec<f32> = logits.iter().map(|&v| v + 1000.0).collect();
    let (id, prob) = argmax_and_top1_prob(&logits);
    let (id_s, prob_s) = argmax_and_top1_prob(&shifted);

    let mut exp_id = 0usize;
    let mut exp_max = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if (v as f64) > exp_max {
            exp_max = v as f64;
            exp_id = i;
        }
    }
    let sum_e: f64 = logits.iter().map(|&v| ((v as f64) - exp_max).exp()).sum();
    let exp_prob = 1.0 / sum_e;

    check_invariant(
        SUITE,
        scenario,
        seed,
        31,
        id as usize == exp_id && id_s == id && prob > 0.0 && prob <= 1.0,
        "argmax_and_top1_prob matches exact argmax and is shift-invariant",
        || format!("id={id} exp_id={exp_id} id_s={id_s} prob={prob}"),
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        32,
        "argmax_and_top1_prob probability vs f64 softmax",
        prob as f64,
        exp_prob,
        1e-5,
        1e-5,
    )?;
    check_close_f64(
        SUITE,
        scenario,
        seed,
        33,
        "argmax_and_top1_prob shift invariance",
        prob_s as f64,
        prob as f64,
        1e-5,
        1e-5,
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ (id as u64) ^ (prob.to_bits() as u64);
    checks += 2;

    Ok((checks, trace))
}

fn build_header_only_qfn_df2p(mat_dt: Dflash2Dtype, cb_dt: Dflash2Dtype) -> Vec<u8> {
    let cfg = Dflash2Config::default();
    let n = cfg.hidden;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let conv_proj_r = cfg.conv_proj_rows();
    let conv_base_r = 2 * cfg.conv_kernel;

    let mut lines: Vec<String> = vec![
        format!("cfg hidden {}", cfg.hidden),
        format!("cfg layers {}", cfg.layers),
        format!("cfg heads {}", cfg.heads),
        format!("cfg kv_heads {}", cfg.kv_heads),
        format!("cfg head_dim {}", cfg.head_dim),
        format!("cfg inter {}", cfg.inter),
        format!("cfg window {}", cfg.window),
        format!("cfg rope_theta {}", cfg.rope_theta),
        format!("cfg eps {}", cfg.eps),
        format!("cfg block {}", cfg.block),
        format!("cfg conv_group {}", cfg.conv_group),
        format!("cfg conv_kernel {}", cfg.conv_kernel),
        format!("cfg mask_token {}", cfg.mask_token),
        format!("cfg rank {}", cfg.rank),
        format!("cfg top_k {}", cfg.top_k),
        "cfg taps 5,15,25,35,45".to_string(),
        format!("cfg vocab {}", cfg.vocab),
    ];

    let mut cur_off = 0u64;
    let mut push_t = |name: String, dt: Dflash2Dtype, rows: usize, cols: usize| {
        let nb = dt.expected_bytes(rows, cols).unwrap();
        cur_off = (cur_off + 255) & !255;
        lines.push(format!("t {name} {} {rows} {cols} {cur_off} {nb}", dt.as_str()));
        cur_off += nb as u64;
    };

    push_t("fc.weight".to_string(), mat_dt, n, cfg.tap_dim());
    push_t("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1);
    push_t("norm.weight".to_string(), Dflash2Dtype::F32, n, 1);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}.");
        push_t(format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n);
        push_t(format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n);
        push_t(format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n);
        push_t(format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim);
        push_t(format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1);
        push_t(format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1);
        push_t(format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n);
        push_t(format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n);
        push_t(format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter);
        push_t(format!("{p}attention_conv.kernel_projection.weight"), mat_dt, conv_proj_r, n);
        push_t(format!("{p}attention_conv.base_kernel"), Dflash2Dtype::F32, conv_base_r, n);
        push_t(format!("{p}mlp_conv.kernel_projection.weight"), mat_dt, conv_proj_r, n);
        push_t(format!("{p}mlp_conv.base_kernel"), Dflash2Dtype::F32, conv_base_r, n);
        push_t(format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1);
        push_t(format!("{p}post_attention_layernorm.weight"), Dflash2Dtype::F32, n, 1);
    }
    push_t("candidate_selector.hidden_projection.weight".to_string(), mat_dt, cfg.rank, n);
    push_t("candidate_selector.predecessor_codebook".to_string(), cb_dt, cfg.vocab, cfg.rank);
    push_t("candidate_selector.successor_codebook".to_string(), cb_dt, cfg.vocab, cfg.rank);
    lines.push("end".to_string());

    let mut idx = (lines.join("\n") + "\n").into_bytes();
    let pad = (4096 - ((12 + idx.len()) % 4096)) % 4096;
    idx.resize(idx.len() + pad, b' ');
    let mut out = Vec::with_capacity(12 + idx.len());
    out.extend_from_slice(DFLASH2_MAGIC);
    out.extend_from_slice(&DFLASH2_VERSION.to_le_bytes());
    out.extend_from_slice(&(idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&idx);
    out
}

fn synth_ring_row(seed: u64, lin_tag: u64, pos: usize, hidden: usize) -> (Vec<i8>, Vec<f32>) {
    let mut r = SimRng::new(seed ^ (lin_tag.wrapping_mul(0x9e37_79b9)) ^ (pos as u64));
    let mut q = Vec::with_capacity(hidden);
    for _ in 0..hidden {
        q.push(r.range_i32(-127, 127) as i8);
    }
    let nb = hidden / 32;
    let mut d = Vec::with_capacity(nb);
    for _ in 0..nb {
        d.push(0.01 + r.next_f32() * 0.5);
    }
    (q, d)
}

fn run_dflash2_ring_config_and_layout_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "dflash2_ring_log_cow_config_and_layout";
    let mut rng = SimRng::new(seed ^ 0x5200_0005);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let valid_k_ok = DEFAULT_DFLASH2_MAX_K == 7
        && MAX_DFLASH2_K == 7
        && (0..=MAX_DFLASH2_K).all(|k| {
            let mut c = Qwen4RuntimeConfig::default();
            c.dflash2_max_k = k;
            c.dflash2_path = Some(PathBuf::from("/tmp/sim-dflash2.pack"));
            c.validate().is_ok()
        });
    let invalid_k_rejected = [8usize, 9, 16, 255].iter().all(|&k| {
        let mut c = Qwen4RuntimeConfig::default();
        c.dflash2_max_k = k;
        c.validate().is_err()
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        valid_k_ok && invalid_k_rejected,
        "Qwen4RuntimeConfig validates dflash2_max_k in 0..=7 and rejects >7",
        || format!("valid_k_ok={valid_k_ok} invalid_k_rejected={invalid_k_rejected}"),
    )?;
    checks += 1;

    for (li, &(mat_dt, cb_dt, max_vram_mib)) in [
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0, 460u64),
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Bf16, 650u64),
    ]
    .iter()
    .enumerate()
    {
        let hdr_bytes = build_header_only_qfn_df2p(mat_dt, cb_dt);
        let hdr = parse_df2p_header(&hdr_bytes)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + li) as u64, "parse QFN DF2P header", e))?;
        let lay = &hdr.layout;
        let mut prev_end = 0u64;
        let mut non_overlap_aligned = hdr.data_offset % 4096 == 0;
        for t in &hdr.tensors {
            if t.offset % 256 != 0 || t.offset < prev_end || t.offset + (t.bytes as u64) > lay.blob_bytes {
                non_overlap_aligned = false;
                break;
            }
            prev_end = t.offset + (t.bytes as u64);
        }
        let exp_ring_kv = 5u64 * 2 * (DFLASH2_RING_SLOTS as u64) * 8 * 128 * 4;
        let est_vram = lay.estimated_vram_bytes();
        let tiled_ok = lay.fc.tiled_on_gpu
            && !lay.hidden_norm.tiled_on_gpu
            && !lay.norm.tiled_on_gpu
            && lay.sel_hidden_proj.tiled_on_gpu
            && !lay.sel_pred_cb.tiled_on_gpu
            && !lay.sel_succ_cb.tiled_on_gpu
            && lay.layers.len() == 5
            && lay
                .layers
                .iter()
                .all(|ld| ld.q_proj.tiled_on_gpu && ld.down_proj.tiled_on_gpu && !ld.input_ln.tiled_on_gpu);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + li) as u64,
            hdr.cfg.is_qfn_flash_next()
                && hdr.tensors.len() == 81
                && non_overlap_aligned
                && tiled_ok
                && lay.ring_kv_bytes == exp_ring_kv
                && est_vram == lay.blob_bytes + lay.ring_kv_bytes + (32u64 << 20)
                && est_vram <= (max_vram_mib << 20),
            "QFN Dflash2GpuLayout has 81 aligned non-overlapping tensors, exact ring KV bytes, and bounded VRAM",
            || {
                format!(
                    "li={li} n={} aligned={non_overlap_aligned} tiled={tiled_ok} ring_kv={} est_mib={}",
                    hdr.tensors.len(),
                    lay.ring_kv_bytes,
                    est_vram >> 20
                )
            },
        )?;
        trace = trace.wrapping_mul(0x100000001b3) ^ est_vram;
        checks += 1;
    }

    let prod_bpp = Dflash2RingLog::new(2560, DFLASH2_RING_WINDOW, 0).bytes_per_pos();
    let hidden = 64usize;
    let window = 128usize;
    let stash_budget = 90_000usize;
    let mut log = Dflash2RingLog::new(hidden, window, stash_budget);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        prod_bpp == 2881 && log.bytes_per_pos() == hidden + (hidden / 32) * 4 + 1,
        "Dflash2RingLog bytes_per_pos matches exact Q8_0 + ok-flag footprint (2881 B/pos at hidden=2560)",
        || format!("prod_bpp={prod_bpp} mini_bpp={}", log.bytes_per_pos()),
    )?;

    let hist_a: Vec<i32> = (0..320)
        .map(|i| 100 + ((i * 13 + (seed as usize)) % 5000) as i32)
        .collect();
    let plan_cold = log.begin_request(&hist_a, 16);
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        plan_cold.cold
            && !plan_cold.swapped
            && plan_cold.lcp == 16
            && plan_cold.missing_count == 16
            && plan_cold.rebuild_positions.is_empty()
            && log.stats().cold_starts == 1,
        "Dflash2RingLog cold start on empty history reports cold=true and exact missing_count",
        || format!("plan={plan_cold:?} stats={:?}", log.stats()),
    )?;

    let plan_zero = log.begin_request(&hist_a, 0);
    log.append_committed_tokens(&hist_a, 0);
    for pos in 0..hist_a.len() {
        let (q, d) = synth_ring_row(seed, 1, pos, hidden);
        log.record_logged_row(pos as i64, &q, &d);
        log.mark_slot_written(pos as i64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        22,
        !plan_zero.cold
            && plan_zero.lcp == 0
            && log.ring_hi() == 320
            && log.have_ctx() == 320
            && log.current_history() == hist_a.as_slice(),
        "Dflash2RingLog appends 320 tokens across 256-row chunk boundary cleanly",
        || format!("hi={} ctx={} len={}", log.ring_hi(), log.have_ctx(), log.current_history().len()),
    )?;

    let ckpt = log.snapshot();
    let _ = log.begin_request(&hist_a, 260);
    let mut div_tail: Vec<i32> = (0..80)
        .map(|i| 9000 + ((i * 7 + (seed as usize)) % 1000) as i32)
        .collect();
    if div_tail[0] == hist_a[260] {
        div_tail[0] += 1;
    }
    log.append_committed_tokens(&div_tail, 260);
    for pos in 260..340usize {
        let (q, d) = synth_ring_row(seed, 99, pos, hidden);
        log.record_logged_row(pos as i64, &q, &d);
        log.mark_slot_written(pos as i64);
    }

    let mut bad_ckpt = ckpt.clone();
    bad_ckpt.slot_pos.truncate(16);
    let bad_restore_err = log.restore(&bad_ckpt).is_err();
    log.restore(&ckpt)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23, "restore valid ckpt", e))?;
    let probe_pos = [0i32, 255, 256, 260, 319];
    let (got_q, got_d) = log
        .gather_rebuild_rows(&probe_pos)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 23, "gather post-restore", e))?;
    let nb = hidden / 32;
    let mut cow_exact = true;
    for (i, &p) in probe_pos.iter().enumerate() {
        let (exp_q, exp_d) = synth_ring_row(seed, 1, p as usize, hidden);
        if got_q[i * hidden..(i + 1) * hidden] != exp_q[..]
            || got_d[i * nb..(i + 1) * nb] != exp_d[..]
        {
            cow_exact = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        23,
        bad_restore_err
            && cow_exact
            && log.current_history() == hist_a.as_slice()
            && log.ring_hi() == 320
            && log.have_ctx() == 320
            && log.gather_rebuild_rows(&[-1]).is_err()
            && log.gather_rebuild_rows(&[320]).is_err(),
        "Dflash2RingLog CoW snapshot/restore isolates chunk mutations bit-exact and rejects invalid checkpoints/positions",
        || format!("bad_err={bad_restore_err} cow_exact={cow_exact} len={}", log.current_history().len()),
    )?;

    let ep_before = log.epoch();
    let plan_rew = log.begin_request(&hist_a[..180], 180);
    let plan_hit = log.begin_request(&hist_a, 320);
    let exp_rebuild: Vec<i32> = ((320 - (window - 1)) as i32..320i32).collect();
    let (reb_q, reb_d) = log
        .gather_rebuild_rows(&plan_hit.rebuild_positions)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 24, "gather stash-hit rebuild", e))?;
    let mut reb_exact = reb_q.len() == exp_rebuild.len() * hidden;
    for (i, &p) in plan_hit.rebuild_positions.iter().enumerate() {
        let (exp_q, exp_d) = synth_ring_row(seed, 1, p as usize, hidden);
        if reb_q[i * hidden..(i + 1) * hidden] != exp_q[..]
            || reb_d[i * nb..(i + 1) * nb] != exp_d[..]
        {
            reb_exact = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        24,
        !plan_rew.cold
            && !plan_rew.swapped
            && plan_rew.lcp == 180
            && plan_hit.swapped
            && !plan_hit.cold
            && plan_hit.lcp == 320
            && plan_hit.missing_count == 0
            && plan_hit.epoch == ep_before.wrapping_add(1)
            && plan_hit.rebuild_positions == exp_rebuild
            && reb_exact
            && log.stats().stash_hits == 1
            && log.stats().stash_stores >= 2,
        "Dflash2RingLog rewind stashes lineage and stash-hit emits exact window-1 rebuild plan with bit-exact rows",
        || format!("rew={plan_rew:?} hit={plan_hit:?} reb_exact={reb_exact} stats={:?}", log.stats()),
    )?;

    log.reset();
    let ep_after_reset = log.epoch();
    let mut lineages: Vec<Vec<i32>> = Vec::with_capacity(6);
    for li in 0..6usize {
        let base_tok = 20_000 + (li as i32) * 500 + (rng.next_usize(100) as i32);
        let hist: Vec<i32> = (0..280)
            .map(|p| base_tok + ((p * 3) as i32) % 400)
            .collect();
        let _ = log.begin_request(&hist, 280);
        for pos in 0..280usize {
            let (q, d) = synth_ring_row(seed, 10 + li as u64, pos, hidden);
            log.record_logged_row(pos as i64, &q, &d);
            log.mark_slot_written(pos as i64);
        }
        lineages.push(hist);
    }
    let stash_bytes_under_cap = log.ring_stash_bytes() <= stash_budget;
    let evicts_after = log.stats().stash_evicts;
    let mru_hit = log.begin_request(&lineages[4], 280);
    let evicted_miss = log.begin_request(&lineages[0], 280);
    log.reset();
    check_invariant(
        SUITE,
        scenario,
        seed,
        25,
        stash_bytes_under_cap
            && evicts_after >= 3
            && mru_hit.swapped
            && !mru_hit.cold
            && mru_hit.missing_count == 0
            && mru_hit.rebuild_positions.len() == window - 1
            && evicted_miss.cold
            && !evicted_miss.swapped
            && log.have_ctx() == 0
            && log.ring_hi() == 0
            && log.current_history().is_empty()
            && log.ring_stash_bytes() == 0
            && log.epoch() != ep_after_reset,
        "Dflash2RingLog enforces tight LRU stash budget, retains MRU lineage, evicts oldest lineage, and resets cleanly",
        || {
            format!(
                "under_cap={stash_bytes_under_cap} evicts={evicts_after} mru={mru_hit:?} old={evicted_miss:?}"
            )
        },
    )?;

    trace = trace
        .wrapping_mul(0x100000001b3)
        ^ (evicts_after << 16)
        ^ (mru_hit.rebuild_positions.len() as u64)
        ^ (log.epoch() as u64);
    checks += 6;

    Ok((checks, trace))
}

fn build_header_only_q35b_df2p(mat_dt: Dflash2Dtype, cb_dt: Dflash2Dtype) -> Vec<u8> {
    let cfg = Dflash2Config {
        hidden: 2048,
        layers: 5,
        heads: 16,
        kv_heads: 2,
        head_dim: 128,
        inter: 6144,
        window: 2048,
        rope_theta: 10_000_000.0,
        eps: 1e-6,
        block: 8,
        conv_group: 16,
        conv_kernel: 2,
        mask_token: 248_077,
        rank: 256,
        top_k: 16,
        taps: vec![19, 23, 27, 31, 35],
        vocab: 248_320,
        causal: true,
        source: Some("RadixArk/Qwen4-35B-A3B-Dflash2".to_string()),
    };
    let mut lines = vec![
        format!("cfg hidden {}", cfg.hidden),
        format!("cfg layers {}", cfg.layers),
        format!("cfg heads {}", cfg.heads),
        format!("cfg kv_heads {}", cfg.kv_heads),
        format!("cfg head_dim {}", cfg.head_dim),
        format!("cfg inter {}", cfg.inter),
        format!("cfg window {}", cfg.window),
        format!("cfg rope_theta {}", cfg.rope_theta),
        format!("cfg eps {}", cfg.eps),
        format!("cfg block {}", cfg.block),
        format!("cfg conv_group {}", cfg.conv_group),
        format!("cfg conv_kernel {}", cfg.conv_kernel),
        format!("cfg mask_token {}", cfg.mask_token),
        format!("cfg rank {}", cfg.rank),
        format!("cfg top_k {}", cfg.top_k),
        format!("cfg vocab {}", cfg.vocab),
        "cfg causal 1".to_string(),
        "cfg taps 19,23,27,31,35".to_string(),
    ];
    let mut off = 0u64;
    let mut push_t = |name: String, dt: Dflash2Dtype, r: usize, c: usize| {
        let nb = dt.expected_bytes(r, c).unwrap();
        off = (off + 255) & !255;
        lines.push(format!("t {name} {} {r} {c} {off} {nb}", dt.as_str()));
        off += nb as u64;
    };
    let n = cfg.hidden;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let conv_proj_r = cfg.conv_proj_rows();
    let conv_base_r = 2 * cfg.conv_kernel;
    push_t("fc.weight".to_string(), mat_dt, n, cfg.tap_dim());
    push_t("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1);
    push_t("norm.weight".to_string(), Dflash2Dtype::F32, n, 1);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}.");
        push_t(format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n);
        push_t(format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n);
        push_t(format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n);
        push_t(format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim);
        push_t(format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1);
        push_t(format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1);
        push_t(format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n);
        push_t(format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n);
        push_t(format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter);
        push_t(format!("{p}attention_conv.kernel_projection.weight"), mat_dt, conv_proj_r, n);
        push_t(format!("{p}attention_conv.base_kernel"), Dflash2Dtype::F32, conv_base_r, n);
        push_t(format!("{p}mlp_conv.kernel_projection.weight"), mat_dt, conv_proj_r, n);
        push_t(format!("{p}mlp_conv.base_kernel"), Dflash2Dtype::F32, conv_base_r, n);
        push_t(format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1);
        push_t(format!("{p}post_attention_layernorm.weight"), Dflash2Dtype::F32, n, 1);
    }
    push_t("candidate_selector.hidden_projection.weight".to_string(), mat_dt, cfg.rank, n);
    push_t("candidate_selector.predecessor_codebook".to_string(), cb_dt, cfg.vocab, cfg.rank);
    push_t("candidate_selector.successor_codebook".to_string(), cb_dt, cfg.vocab, cfg.rank);
    lines.push("end".to_string());
    let mut idx = (lines.join("\n") + "\n").into_bytes();
    let pad = (4096 - ((12 + idx.len()) % 4096)) % 4096;
    idx.resize(idx.len() + pad, b' ');
    let mut out = Vec::with_capacity(12 + idx.len());
    out.extend_from_slice(DFLASH2_MAGIC);
    out.extend_from_slice(&DFLASH2_VERSION.to_le_bytes());
    out.extend_from_slice(&(idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&idx);
    out
}

fn run_wave14_vmm_budget_and_pcie_tracker_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave14_idx_raw_vmm_conservation_pcie_tracker_and_q35b_df2p";
    let mut rng = SimRng::new(seed ^ 0x5200_0014);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let qfn = qfn_synthetic_config();
    let hard_vram = VRAM_HARD_CAP_MIB * 1024 * 1024;
    let hard_zone_a = ZONE_A_HARD_CAP_MIB * 1024 * 1024;
    for (ci, &(ctx, max_slots, kv_q, host)) in [
        (65_536usize, 1usize, Qwen4KvQuant::Int8, false),
        (262_144, 1, Qwen4KvQuant::Int8, false),
        (262_144, 1, Qwen4KvQuant::Q8_0, false),
        (524_288, 4, Qwen4KvQuant::Int8, true),
        (1_048_576, 1, Qwen4KvQuant::Q8_0, true),
    ]
    .iter()
    .enumerate()
    {
        let plan = plan_qwen4_vram_budget(
            &qfn,
            &Qwen4BudgetInput {
                dense_vram_bytes: 4_600 * 1024 * 1024,
                total_routed_bytes: 78usize * 1024 * 1024 * 1024,
                mean_expert_bytes: 3_250_000,
                total_r4_bytes: 56usize * 1024 * 1024 * 1024,
                ple_table_bytes: 52usize * 1024 * 1024 * 1024,
                max_context: ctx,
                max_slots,
                kv_quant: kv_q,
                qsa_kv_host: host,
                ple_pin_zone_a: false,
                vram_cap_bytes: hard_vram,
                zone_a_cap_bytes: hard_zone_a,
                vcache_override_bytes: None,
                scratch_vram_bytes: 512 * 1024 * 1024,
                cuda_context_overhead_bytes: 384 * 1024 * 1024,
            },
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "plan_qwen4_vram_budget", e))?;
        let kv_per_tok = 2 * qfn.n_head_kv * kv_q.bytes_per_kv_elem(qfn.n_embd_head_k);
        let idx_blocks = (ctx + 3) / 4;
        let idx_raw_bytes = 4 * qfn.indexer_key_length * 4;
        let idx_pooled_bytes = idx_blocks * qfn.indexer_key_length * 2;
        let exp_qsa = align_2mib(
            qfn.n_qsa_total() * max_slots * (ctx * kv_per_tok + idx_raw_bytes + idx_pooled_bytes),
        );
        let got_qsa = if host { plan.kv_host_uva_bytes } else { plan.kv_vram_bytes };
        let no_overbill = !(ctx == 262_144 && max_slots == 1 && !host && kv_q == Qwen4KvQuant::Int8)
            || got_qsa < 3_550 * 1024 * 1024;
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            got_qsa == exp_qsa && idx_raw_bytes == 2048 && no_overbill && plan.total_vram_bytes <= hard_vram,
            "plan_qwen4_vram_budget uses fixed idx_raw_bytes (4*idx_k*4=2048 B) without 768 MiB over-billing",
            || format!("ci={ci} got_qsa={got_qsa} exp_qsa={exp_qsa} no_overbill={no_overbill}"),
        )?;
        trace = trace.wrapping_mul(0x100000001b3) ^ (got_qsa as u64);
        checks += 1;
    }

    let n_slots = rng.range_usize(4, 8);
    let gran = CUDA_SLAB_BYTES;
    let class_strides = [1_500_000usize, 1_850_000usize];
    let min_slots_floor = 256usize;
    let class_cap_chunks = [420usize, 380usize];
    let mut class_mapped = class_cap_chunks;
    let init_total_vcache_slots: usize = (0..2)
        .map(|ci| (class_mapped[ci] * gran) / class_strides[ci])
        .sum();
    let fixed_slot_chunks = 64usize;
    let mut slot_fixed_mapped = vec![0usize; n_slots];
    slot_fixed_mapped[0] = fixed_slot_chunks;
    let mut slot_kv_mapped = vec![0usize; n_slots];
    slot_kv_mapped[0] = 8;
    let cap_chunks: usize = class_mapped.iter().sum::<usize>()
        + slot_fixed_mapped.iter().sum::<usize>()
        + slot_kv_mapped.iter().sum::<usize>();
    let mut free_chunks = 0usize;
    let mut conserved = true;
    let mut idle_zero_ok = (1..n_slots).all(|s| slot_fixed_mapped[s] == 0 && slot_kv_mapped[s] == 0);
    let mut floor_ok = true;

    for tick in 0..96u64 {
        let s = rng.next_usize(n_slots);
        let op = rng.next_usize(4);
        if op <= 1 {
            let need_fixed = if slot_fixed_mapped[s] == 0 { fixed_slot_chunks } else { 0 };
            let grow_kv = rng.range_usize(1, 24);
            let need_total = need_fixed + grow_kv;
            let mut avail_shrink = 0usize;
            for ci in 0..2 {
                let min_c = (min_slots_floor * class_strides[ci]).div_ceil(gran).max(1);
                avail_shrink += class_mapped[ci].saturating_sub(min_c);
            }
            if free_chunks + avail_shrink >= need_total {
                let mut pull = need_total.saturating_sub(free_chunks);
                free_chunks = free_chunks.saturating_sub(need_total);
                while pull > 0 {
                    let best_ci = (0..2)
                        .filter_map(|ci| {
                            let min_c = (min_slots_floor * class_strides[ci]).div_ceil(gran).max(1);
                            let slack = class_mapped[ci].saturating_sub(min_c);
                            if slack > 0 { Some((ci, slack)) } else { None }
                        })
                        .max_by_key(|&(_, sl)| sl)
                        .map(|(ci, _)| ci);
                    let Some(ci) = best_ci else { break };
                    class_mapped[ci] -= 1;
                    pull -= 1;
                }
                slot_fixed_mapped[s] += need_fixed;
                slot_kv_mapped[s] += grow_kv;
            }
        } else if op == 2 && slot_kv_mapped[s] > 4 {
            let keep = rng.range_usize(2, slot_kv_mapped[s] - 1);
            let released = slot_kv_mapped[s] - keep;
            slot_kv_mapped[s] = keep;
            free_chunks += released;
        } else if s > 0 && (slot_fixed_mapped[s] > 0 || slot_kv_mapped[s] > 0) {
            free_chunks += slot_fixed_mapped[s] + slot_kv_mapped[s];
            slot_fixed_mapped[s] = 0;
            slot_kv_mapped[s] = 0;
        }

        while free_chunks > 0 {
            let best_ci = (0..2)
                .filter_map(|ci| {
                    let gap = class_cap_chunks[ci].saturating_sub(class_mapped[ci]);
                    if gap > 0 { Some((ci, gap)) } else { None }
                })
                .max_by_key(|&(_, g)| g)
                .map(|(ci, _)| ci);
            let Some(ci) = best_ci else { break };
            class_mapped[ci] += 1;
            free_chunks -= 1;
        }

        let mapped_vcache: usize = class_mapped.iter().sum();
        let mapped_slots: usize =
            slot_fixed_mapped.iter().sum::<usize>() + slot_kv_mapped.iter().sum::<usize>();
        if mapped_vcache + mapped_slots > cap_chunks
            || mapped_vcache + mapped_slots + free_chunks != cap_chunks
        {
            conserved = false;
            break;
        }
        for ci in 0..2 {
            let slots_ci = (class_mapped[ci] * gran) / class_strides[ci];
            if slots_ci < min_slots_floor {
                floor_ok = false;
            }
        }
        if tick % 16 == 15 {
            trace = trace.wrapping_mul(0x100000001b3)
                ^ ((mapped_vcache as u64) << 16)
                ^ (mapped_slots as u64);
        }
    }

    for s in 1..n_slots {
        free_chunks += slot_fixed_mapped[s] + slot_kv_mapped[s];
        slot_fixed_mapped[s] = 0;
        slot_kv_mapped[s] = 0;
    }
    if slot_kv_mapped[0] > 8 {
        free_chunks += slot_kv_mapped[0] - 8;
        slot_kv_mapped[0] = 8;
    } else if slot_kv_mapped[0] < 8 {
        let need = 8 - slot_kv_mapped[0];
        let take = free_chunks.min(need);
        free_chunks -= take;
        slot_kv_mapped[0] += take;
    }
    while free_chunks > 0 {
        let best_ci = (0..2)
            .filter_map(|ci| {
                let gap = class_cap_chunks[ci].saturating_sub(class_mapped[ci]);
                if gap > 0 { Some((ci, gap)) } else { None }
            })
            .max_by_key(|&(_, g)| g)
            .map(|(ci, _)| ci);
        let Some(ci) = best_ci else { break };
        class_mapped[ci] += 1;
        free_chunks -= 1;
    }
    idle_zero_ok &= (1..n_slots).all(|s| slot_fixed_mapped[s] == 0 && slot_kv_mapped[s] == 0);
    let final_vcache_slots: usize = (0..2)
        .map(|ci| (class_mapped[ci] * gran) / class_strides[ci])
        .sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        conserved
            && idle_zero_ok
            && floor_ok
            && free_chunks == 0
            && final_vcache_slots == init_total_vcache_slots,
        "VMM two-way KV<->vcache shrink/regrow preserves mapped_kv + mapped_vcache <= cap, 0 idle slot VRAM, floor >= 256, and 100% regrow recovery",
        || {
            format!(
                "conserved={conserved} idle_zero={idle_zero_ok} floor={floor_ok} free={free_chunks} slots=({final_vcache_slots},{init_total_vcache_slots})"
            )
        },
    )?;
    checks += 1;

    let mut tr = PcieAutoTracker::default();
    let reg_ok = PcieAutoTracker::regime_for_m(1) == 0
        && PcieAutoTracker::regime_for_m(2) == 0
        && PcieAutoTracker::regime_for_m(3) == 1
        && PcieAutoTracker::regime_for_m(8) == 1
        && tr.bus_share[0].abs() < 1e-6
        && (tr.bus_share[1] - 0.16).abs() < 1e-6
        && tr.pcie_miss_count_for_m(1, 10, true) == 0;
    let init_r1 = tr.bus_share[1];
    for _ in 0..100 {
        tr.observe_fetch_race(1, true);
    }
    let r0_clamped_hi = (tr.bus_share[0] - 0.45).abs() < 1e-6 && (tr.bus_share[1] - init_r1).abs() < 1e-6;
    for _ in 0..20 {
        tr.observe_fetch_race(6, false);
    }
    let r1_clamped_zero = tr.bus_share[1].abs() < 1e-6 && (tr.bus_share[0] - 0.45).abs() < 1e-6;
    let mut miss_bounds_ok = tr.pcie_miss_count_for_m(1, 10, false) == 0
        && tr.pcie_miss_count_for_m(1, 1, true) == 0
        && tr.pcie_miss_count_for_m(1, 0, true) == 0;
    for n_miss in 2..=32usize {
        let c0 = tr.pcie_miss_count_for_m(1, n_miss, true);
        let c1 = tr.pcie_miss_count_for_m(7, n_miss, true);
        if c0 < 1 || c0 >= n_miss || c1 != 0 {
            miss_bounds_ok = false;
            break;
        }
    }
    let mut sub_thr = PcieAutoTracker::default();
    sub_thr.bus_share[1] = 0.049;
    let sub_thr_zero = sub_thr.pcie_miss_count_for_m(6, 32, true) == 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        reg_ok && r0_clamped_hi && r1_clamped_zero && miss_bounds_ok && sub_thr_zero,
        "PcieAutoTracker isolates m<=2 vs m>=3 regimes, clamps bus_share to [0.0,0.45], converges to 0 when CPU wins, and keeps pcie_miss_count_for_m in 0..n_miss",
        || format!("reg={reg_ok} hi={r0_clamped_hi} zero={r1_clamped_zero} bounds={miss_bounds_ok} sub={sub_thr_zero} shares={:?}", tr.bus_share),
    )?;
    checks += 1;

    let q35_hdr_bytes = build_header_only_q35b_df2p(Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0);
    let q35_hdr = parse_df2p_header(&q35_hdr_bytes)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 30, "parse Q35B DF2P header", e))?;
    let q35_est = q35_hdr.layout.estimated_vram_bytes();
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        q35_hdr.cfg.causal
            && q35_hdr.cfg.taps == [19, 23, 27, 31, 35]
            && !q35_hdr.cfg.is_qfn_flash_next()
            && q35_hdr.tensors.len() == 81
            && q35_est <= (300u64 << 20),
        "Qwen4-35B-A3B DF2P header parses causal=1, taps=[19,23,27,31,35], 81 tensors, and <=300 MiB VRAM",
        || format!("causal={} taps={:?} est_mib={}", q35_hdr.cfg.causal, q35_hdr.cfg.taps, q35_est >> 20),
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ q35_est;
    checks += 1;

    Ok((checks, trace))
}

fn run_wave15_vcache_promote_and_per_slot_ring_dst(seed: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave15_vcache_promote_and_per_slot_ring";
    let mut rng = SimRng::new(seed ^ 0x57A1_5001);
    let mut checks = 0u64;
    let mut trace = 0xcbf2_9ce4_8422_2325u64;

    let def_cfg = Qwen4RuntimeConfig::default();
    let cov_ok = def_cfg.hc_q8
        && DEFAULT_VCACHE_MAX_SWAPS == 24
        && adaptive_max_swaps_for_coverage(0, 12_288) == 0
        && adaptive_max_swaps_for_coverage(12_288, 0) == 0
        && adaptive_max_swaps_for_coverage(12_288, 12_288) == 0
        && adaptive_max_swaps_for_coverage(1_000, 12_288) == 12
        && adaptive_max_swaps_for_coverage(7_280, 12_288) == 24
        && adaptive_max_swaps_for_coverage(9_000, 12_288) == 16;
    let b0 = recommended_prefill_promote_budget(0);
    let b63 = recommended_prefill_promote_budget(63);
    let b64 = recommended_prefill_promote_budget(64);
    let b511 = recommended_prefill_promote_budget(511);
    let b512 = recommended_prefill_promote_budget(512);
    let b2047 = recommended_prefill_promote_budget(2047);
    let b2048 = recommended_prefill_promote_budget(2048);
    let b16k = recommended_prefill_promote_budget(16_384);
    let budget_ok = b0 == (0, 0)
        && b63 == (0, 0)
        && b64 == (64, 4)
        && b511 == (64, 4)
        && b512 == (128, 12)
        && b2047 == (128, 12)
        && b2048 == (256, 32)
        && b16k == (256, 32);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cov_ok && budget_ok,
        "Wave-15A adaptive_max_swaps_for_coverage, recommended_prefill_promote_budget, and default hc_q8=true match exact tiers",
        || format!("cov_ok={cov_ok} budget_ok={budget_ok} hc_q8={}", def_cfg.hc_q8),
    )?;
    checks += 1;

    let n_layers = 8usize;
    let n_expert = 32usize;
    let total = n_layers * n_expert;
    let mut counts = vec![0u64; total];
    let mut res_mask = vec![false; total];
    for idx in 0..total {
        counts[idx] = if rng.chance(2, 3) {
            (rng.next_u32() % 200) as u64
        } else {
            0
        };
        res_mask[idx] = rng.chance(1, 3);
    }
    let min_hits = (4 + (rng.next_u32() % 24)) as u64;
    let max_promote = 12 + (rng.next_usize(36));
    let plan = plan_prefill_hot_promotions(
        n_layers,
        n_expert,
        &counts,
        |il, eid| res_mask[il * n_expert + eid],
        max_promote,
        min_hits,
    );
    let mut seen = BTreeMap::<(usize, usize), u64>::new();
    let mut plan_ok = plan.len() <= max_promote;
    let mut prev_hits = u64::MAX;
    for c in &plan {
        if c.il >= n_layers
            || c.eid >= n_expert
            || c.hits < min_hits
            || res_mask[c.il * n_expert + c.eid]
            || c.hits != counts[c.il * n_expert + c.eid]
            || c.hits > prev_hits
            || seen.insert((c.il, c.eid), c.hits).is_some()
        {
            plan_ok = false;
            break;
        }
        prev_hits = c.hits;
        trace = trace
            .wrapping_mul(0x100000001b3)
            ^ (((c.il as u64) << 32) | ((c.eid as u64) << 16) ^ c.hits);
    }
    let min_selected = plan.last().map(|c| c.hits).unwrap_or(0);
    let mut eligible_total = 0usize;
    for il in 0..n_layers {
        for eid in 0..n_expert {
            let idx = il * n_expert + eid;
            if !res_mask[idx] && counts[idx] >= min_hits {
                eligible_total += 1;
                if !seen.contains_key(&(il, eid)) && counts[idx] > min_selected {
                    plan_ok = false;
                }
            }
        }
    }
    let count_exact = plan.len() == eligible_total.min(max_promote);
    let edge_empty = plan_prefill_hot_promotions(n_layers, n_expert, &counts, |_, _| false, 0, 1)
        .is_empty()
        && plan_prefill_hot_promotions(n_layers, n_expert, &counts[..10], |_, _| false, 16, 1)
            .is_empty()
        && plan_prefill_hot_promotions(0, n_expert, &[], |_, _| false, 16, 1).is_empty();
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        plan_ok && count_exact && edge_empty,
        "plan_prefill_hot_promotions selects exact top-K non-resident experts >= min_hits sorted descending with zero duplicates",
        || {
            format!(
                "plan_ok={plan_ok} count_exact={count_exact} got={} exp={} edge_empty={edge_empty}",
                plan.len(),
                eligible_total.min(max_promote)
            )
        },
    )?;
    checks += 1;

    let hidden = 64usize;
    let window = 128usize;
    let nb = hidden / 32;
    let prefix_len = 280usize;
    let cp_len = 260usize;
    let shared_prefix: Vec<i32> = (0..prefix_len)
        .map(|i| 200 + ((i * 19 + (seed as usize)) % 4096) as i32)
        .collect();
    let mut slot_logs: Vec<Dflash2RingLog> = (0..4)
        .map(|_| Dflash2RingLog::new(hidden, window, 64_000))
        .collect();
    let _ = slot_logs[0].begin_request(&shared_prefix, 0);
    slot_logs[0].append_committed_tokens(&shared_prefix, 0);
    for pos in 0..prefix_len {
        let (q, d) = synth_ring_row(seed, 10, pos, hidden);
        slot_logs[0].record_logged_row(pos as i64, &q, &d);
        slot_logs[0].mark_slot_written(pos as i64);
    }
    let snap_cp = {
        let mut tmp = Dflash2RingLog::new(hidden, window, 64_000);
        let _ = tmp.begin_request(&shared_prefix[..cp_len], 0);
        tmp.append_committed_tokens(&shared_prefix[..cp_len], 0);
        for pos in 0..cp_len {
            let (q, d) = synth_ring_row(seed, 10, pos, hidden);
            tmp.record_logged_row(pos as i64, &q, &d);
            tmp.mark_slot_written(pos as i64);
        }
        tmp.snapshot()
    };
    for sid in 1..4usize {
        slot_logs[sid]
            .restore(&snap_cp)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 20 + sid as u64, "D2D ring clone", e))?;
    }
    let mut slot_histories: Vec<Vec<i32>> = vec![shared_prefix.clone()];
    for sid in 1..4usize {
        let mut h = shared_prefix[..cp_len].to_vec();
        let extra = 20 + sid * 12;
        for step in 0..extra {
            h.push(10_000 + (sid as i32) * 1000 + step as i32);
        }
        let plan_div = slot_logs[sid].begin_request(&h, cp_len);
        if !plan_div.rebuild_positions.is_empty() || plan_div.cold {
            return Err(SimFailure::new(
                SUITE,
                scenario,
                seed,
                25,
                "cloned per-slot ring must need 0 rebuild on prefix continuation",
                format!("sid={sid} plan={plan_div:?}"),
            ));
        }
        slot_logs[sid].append_committed_tokens(&h[cp_len..], cp_len as i64);
        for pos in cp_len..h.len() {
            let (q, d) = synth_ring_row(seed, 10 + sid as u64, pos, hidden);
            slot_logs[sid].record_logged_row(pos as i64, &q, &d);
            slot_logs[sid].mark_slot_written(pos as i64);
        }
        slot_histories.push(h);
    }
    let mut multi_slot_iso_ok = true;
    for sid in 0..4usize {
        let h = &slot_histories[sid];
        let plan_cont = slot_logs[sid].begin_request(h, h.len());
        if plan_cont.cold || !plan_cont.rebuild_positions.is_empty() {
            multi_slot_iso_ok = false;
            break;
        }
        let probe = [0i32, (cp_len - 1) as i32, cp_len as i32, (h.len() - 1) as i32];
        let (gq, gd) = slot_logs[sid]
            .gather_rebuild_rows(&probe)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 26, "gather per-slot rows", e))?;
        for (pi, &pos) in probe.iter().enumerate() {
            let stream_id = if (pos as usize) < cp_len || sid == 0 {
                10u64
            } else {
                10 + sid as u64
            };
            let (eq, ed) = synth_ring_row(seed, stream_id, pos as usize, hidden);
            if gq[pi * hidden..(pi + 1) * hidden] != eq[..]
                || gd[pi * nb..(pi + 1) * nb] != ed[..]
            {
                multi_slot_iso_ok = false;
                break;
            }
        }
    }
    slot_logs[2].reset();
    let other_slots_intact = slot_logs[0].ring_hi() == slot_histories[0].len() as i64
        && slot_logs[1].ring_hi() == slot_histories[1].len() as i64
        && slot_logs[3].ring_hi() == slot_histories[3].len() as i64
        && slot_logs[2].ring_hi() == 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        29,
        multi_slot_iso_ok && other_slots_intact,
        "Per-slot Dflash2RingLog cloning + concurrent c=4 divergence maintains 0 rebuilds, bit-exact isolation, and independent clear",
        || format!("iso={multi_slot_iso_ok} intact={other_slots_intact}"),
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ ((slot_histories[3].len() as u64) << 8) ^ (plan.len() as u64);
    checks += 1;

    let mut pf16k = vec![42i32; 16_087];
    pf16k[16_073] = QWEN_IM_START_ID;
    pf16k[16_082] = QWEN_IM_START_ID;
    pf16k[16_085] = QWEN_THINK_OPEN_ID;
    let sp_pf16k = plan_prefill_chunk_splits(&pf16k, 0, 0, true);
    let sp_mid = plan_prefill_chunk_splits(&pf16k, 0, 0, false);

    let mut c2_s0 = vec![7i32; 16_167];
    c2_s0[16_141] = QWEN_IM_START_ID;
    c2_s0[16_162] = QWEN_IM_START_ID;
    let sp_c2_s0 = plan_prefill_chunk_splits(&c2_s0, 0, 0, true);
    let sp_c2_s1 = plan_prefill_chunk_splits(&c2_s0[16_141..], 16_141, 16_141, true);

    let mut t1_3k = vec![9i32; 3_324];
    t1_3k[3_285] = QWEN_IM_START_ID;
    t1_3k[3_320] = QWEN_IM_START_ID;
    let sp_t1 = plan_prefill_chunk_splits(&t1_3k, 0, 0, true);
    let sp_t2_short = plan_prefill_chunk_splits(&t1_3k[3_285..], 3_285, 3_285, true);
    let mut t2_long = vec![11i32; 120];
    t2_long[115] = QWEN_IM_START_ID;
    let sp_t2_long = plan_prefill_chunk_splits(&t2_long, 3_285, 3_285, true);

    let mut long_user = vec![13i32; 4_000];
    long_user[3_700] = QWEN_IM_START_ID;
    long_user[3_995] = QWEN_IM_START_ID;
    let sp_long_user = plan_prefill_chunk_splits(&long_user, 0, 0, true);

    let mut short_p = vec![17i32; 80];
    short_p[75] = QWEN_IM_START_ID;
    let sp_short = plan_prefill_chunk_splits(&short_p, 0, 0, true);

    let mut fuzz_ok = true;
    for _ in 0..16usize {
        let len = 64 + rng.next_usize(4_096);
        let base_pos = rng.next_usize(16_384);
        let last_cp = if base_pos > 0 && rng.chance(1, 2) {
            base_pos.saturating_sub(rng.next_usize(512))
        } else {
            0
        };
        let mut toks = vec![100i32; len];
        let tail_len = 2 + rng.next_usize(6);
        if len > tail_len {
            toks[len - tail_len] = QWEN_IM_START_ID;
        }
        if len > tail_len + 20 && rng.chance(2, 3) {
            let b_gap = 4 + rng.next_usize(300);
            if len > tail_len + b_gap {
                toks[len - tail_len - b_gap] = QWEN_IM_START_ID;
            }
        }
        let sp = plan_prefill_chunk_splits(&toks, base_pos, last_cp, true);
        if sp.len() > 2
            || !sp.iter().all(|&x| x > 0 && x < len)
            || (sp.len() == 2 && (sp[1] <= sp[0] || sp[1] - sp[0] < 64))
            || (!sp.is_empty() && base_pos.saturating_add(sp[0]) < last_cp.saturating_add(64))
        {
            fuzz_ok = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        35,
        sp_pf16k == vec![16_073]
            && sp_mid.is_empty()
            && sp_c2_s0 == vec![16_141]
            && sp_c2_s1.is_empty()
            && sp_t1 == vec![3_285]
            && sp_t2_short.is_empty()
            && sp_t2_long == vec![115]
            && sp_long_user == vec![3_700, 3_995]
            && sp_short.is_empty()
            && fuzz_ok,
        "Wave-15D plan_prefill_chunk_splits eliminates <64-tok middle/continuation splits while preserving c=2/c=4 D2D and Turn-2 checkpoints",
        || {
            format!(
                "pf16k={sp_pf16k:?} c2=({sp_c2_s0:?},{sp_c2_s1:?}) turn=({sp_t1:?},{sp_t2_short:?},{sp_t2_long:?}) long={sp_long_user:?} short={sp_short:?} fuzz={fuzz_ok}"
            )
        },
    )?;
    trace = trace.wrapping_mul(0x100000001b3) ^ (sp_pf16k[0] as u64) ^ ((sp_long_user.len() as u64) << 4);
    checks += 1;

    Ok((checks, trace))
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_replay: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let (c1, t1) = run_vram_budget_and_runtime_config_dst(seed)?;
        let (c2, t2) = run_vcache_layout_sizeclass_and_dma_ring_dst(seed)?;
        let (c3, t3) = run_checkpoint_ple_and_spec_rollback_dst(seed, is_heavy)?;
        let (c4, t4) = run_ptx_audit_and_argmax_dst(seed)?;
        let (c5, t5) = run_dflash2_ring_config_and_layout_dst(seed)?;
        let (c6, t6) = run_wave14_vmm_budget_and_pcie_tracker_dst(seed)?;
        let (c7, t7) = run_wave15_vcache_promote_and_per_slot_ring_dst(seed)?;
        let combined_trace = t1
            ^ t2.rotate_left(13)
            ^ t3.rotate_left(29)
            ^ t4.rotate_left(47)
            ^ t5.rotate_left(7)
            ^ t6.rotate_left(19)
            ^ t7.rotate_left(37);
        if first_replay.is_none() {
            first_replay = Some((seed, combined_trace));
        }
        report.seeds_run += 1;
        report.ticks_total += cfg.ticks.min(64);
        report.checks_passed += c1 + c2 + c3 + c4 + c5 + c6 + c7;
    }

    if let Some((seed, exp_trace)) = first_replay {
        let (_, t1) = run_vram_budget_and_runtime_config_dst(seed)?;
        let (_, t2) = run_vcache_layout_sizeclass_and_dma_ring_dst(seed)?;
        let (_, t3) = run_checkpoint_ple_and_spec_rollback_dst(seed, true)?;
        let (_, t4) = run_ptx_audit_and_argmax_dst(seed)?;
        let (_, t5) = run_dflash2_ring_config_and_layout_dst(seed)?;
        let (_, t6) = run_wave14_vmm_budget_and_pcie_tracker_dst(seed)?;
        let (_, t7) = run_wave15_vcache_promote_and_per_slot_ring_dst(seed)?;
        let got_trace = t1
            ^ t2.rotate_left(13)
            ^ t3.rotate_left(29)
            ^ t4.rotate_left(47)
            ^ t5.rotate_left(7)
            ^ t6.rotate_left(19)
            ^ t7.rotate_left(37);
        check_invariant(
            SUITE,
            "qwen4_dst_deterministic_replay",
            seed,
            0,
            got_trace == exp_trace,
            "identical seed produces bit-identical Qwen4 DST trace",
            || format!("first=0x{exp_trace:016x} replay=0x{got_trace:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
