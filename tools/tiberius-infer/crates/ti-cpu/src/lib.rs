#[cfg(target_arch = "x86_64")]
pub mod avx512_sk;

pub mod moe_pool;
pub mod q8_act;
pub mod sk_formats;

pub use moe_pool::{
    active_cpu_moe_isa, detect_physical_cores, expert_forward_f64_oracle, has_cascadelake_vnni,
    quantize_act_row, quantize_dyn_act_row, rows_gemm_dispatch, rows_gemm_dyn_dispatch, CpuMoeIsa,
    ExpertMeta, Hy4ExpertArena, MoePool, HY4_E, HY4_TOPK,
};
pub use q8_act::{
    fwht64_f32, quantize_q8_1_g64, quantize_q8_1_g64_scalar, residual_blocks_q8_1, ActPtrs,
    ActRow, BlockQ8_1G64, DynActRow, HY4_D, HY4_NB,
};
pub use sk_formats::{
    dequant_sk_row, dot_sk_f64_oracle, dot_sk_q8_1_row_scalar, fp16_to_fp32, fp32_to_fp16_bits,
    round_f16, SkCode,
};
