#[cfg(target_arch = "x86_64")]
pub mod avx512_sk;

pub mod moe_pool;
pub mod q8_act;
pub mod sk_formats;

pub use moe_pool::{
    active_cpu_moe_isa, build_pinned_cpu_mask, cpu_mask_contains, current_cpu_in_mask,
    detect_logical_cpus_ordered, detect_physical_cores, effective_cpu_candidates,
    expert_forward_f64_oracle, expert_forward_f64_oracle_layout, has_cascadelake_vnni,
    order_logical_cpus, parse_arena_layout_env, parse_cpu_list, partition_physical_and_smt,
    pin_current_thread_to_free_physical_core, prefer_isolated_first, quantize_act_row,
    quantize_dyn_act_row, repack_expert_body_row_to_r4_inplace,
    restore_pre_pin_affinity_for_helper_thread, rows_gemm_dispatch, rows_gemm_dispatch_layout,
    rows_gemm_dyn_dispatch, select_free_physical_core_for_control, CpuMoeIsa, ExpertMeta,
    Hy4ExpertArena, MoePool, HY4_E, HY4_TOPK,
};
pub use q8_act::{
    fwht64_f32, quantize_q8_1_g64, quantize_q8_1_g64_scalar, residual_blocks_q8_1, ActPtrs,
    ActRow, ActSb, ActSbLo, BlockQ8_1G64, DynActRow, ACT_SB_HI_STRIDE, ACT_SB_LO_STRIDE,
    ACT_SB_XD_OFF, ACT_SB_XDB_OFF, ACT_SB_XJ_OFF, ACT_SB_XJB_OFF, ACT_SB_XS4_OFF, HY4_D, HY4_NB,
};
pub use sk_formats::{
    dequant_sk_r4_row, dequant_sk_row, dot_sk_f64_oracle, dot_sk_q8_1_row_scalar,
    dot_sk_r4_f64_oracle, dot_sk_r4_q8_1_row_scalar, extract_sk_r4_quad_row, extract_sk_r4_row,
    fp16_to_fp32, fp32_to_fp16_bits, repack_sk_matrix_r4_to_row_inplace,
    repack_sk_matrix_row_to_r4_inplace, repack_sk_quad_r4_to_row, repack_sk_quad_row_to_r4,
    repack_sk_r4_to_row, repack_sk_row_to_r4, round_f16, ExpertArenaLayout, SkCode,
};
