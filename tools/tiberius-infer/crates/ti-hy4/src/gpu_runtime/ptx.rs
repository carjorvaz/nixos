use std::path::{Path, PathBuf};
use std::process::Command;

use ti_cuda::{CudaContext, CudaFunction, CudaModule};

pub(super) struct Kernels {
    _mod_sk: CudaModule,
    _mod_mhc: CudaModule,
    _mod_ops: CudaModule,
    pub(super) k_quant: CudaFunction,
    pub(super) k_s3k: CudaFunction,
    pub(super) k_s4k: CudaFunction,
    pub(super) k_s5k: CudaFunction,
    pub(super) k_s6k: CudaFunction,
    pub(super) k_s8k: CudaFunction,
    pub(super) k_s3k_r2: CudaFunction,
    pub(super) k_s4k_r2: CudaFunction,
    pub(super) k_s5k_r2: CudaFunction,
    pub(super) k_s6k_r2: CudaFunction,
    pub(super) k_s8k_r2: CudaFunction,
    pub(super) k_s3k_r4: CudaFunction,
    pub(super) k_s4k_r4: CudaFunction,
    pub(super) k_s5k_r4: CudaFunction,
    pub(super) k_s6k_r4: CudaFunction,
    pub(super) k_s8k_r4: CudaFunction,
    pub(super) k_s3k_4w: CudaFunction,
    pub(super) k_s4k_4w: CudaFunction,
    pub(super) k_s5k_4w: CudaFunction,
    pub(super) k_s6k_4w: CudaFunction,
    pub(super) k_s8k_4w: CudaFunction,
    pub(super) k_s3k_4w_r2: CudaFunction,
    pub(super) k_s4k_4w_r2: CudaFunction,
    pub(super) k_s5k_4w_r2: CudaFunction,
    pub(super) k_s6k_4w_r2: CudaFunction,
    pub(super) k_s8k_4w_r2: CudaFunction,
    pub(super) k_s3k_4w_r4: CudaFunction,
    pub(super) k_s4k_4w_r4: CudaFunction,
    pub(super) k_s5k_4w_r4: CudaFunction,
    pub(super) k_s6k_4w_r4: CudaFunction,
    pub(super) k_s8k_4w_r4: CudaFunction,
    pub(super) k_q8row: CudaFunction,
    pub(super) k_f32_row: CudaFunction,
    pub(super) k_f32_row_4w: CudaFunction,
    pub(super) k_f32_row_4w_r2: CudaFunction,
    pub(super) k_moe_batched_gu: CudaFunction,
    pub(super) k_moe_batched_swiglu_q8: CudaFunction,
    pub(super) k_moe_batched_dn: CudaFunction,
    pub(super) k_repack_sk_soa8_oop: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_repack_sk_soa8_inplace: CudaFunction,
    pub(super) k_repack_expert_soa8_inplace: CudaFunction,
    pub(super) k_repack_sk_r4_to_soa8_oop: CudaFunction,
    pub(super) k_repack_sk_r4_to_soa8_inplace: CudaFunction,
    pub(super) k_repack_expert_r4_to_soa8_inplace: CudaFunction,
    pub(super) k_s3k_soa8_r4: CudaFunction,
    pub(super) k_s4k_soa8_r4: CudaFunction,
    pub(super) k_s5k_soa8_r4: CudaFunction,
    pub(super) k_s6k_soa8_r4: CudaFunction,
    pub(super) k_s8k_soa8_r4: CudaFunction,
    pub(super) k_s3k_soa8_r4_m8: CudaFunction,
    pub(super) k_s4k_soa8_r4_m8: CudaFunction,
    pub(super) k_s5k_soa8_r4_m8: CudaFunction,
    pub(super) k_s6k_soa8_r4_m8: CudaFunction,
    pub(super) k_s8k_soa8_r4_m8: CudaFunction,
    pub(super) k_s3k_soa8_r2: CudaFunction,
    pub(super) k_s4k_soa8_r2: CudaFunction,
    pub(super) k_s5k_soa8_r2: CudaFunction,
    pub(super) k_s6k_soa8_r2: CudaFunction,
    pub(super) k_s8k_soa8_r2: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_s3k_soa8_m1_sk3: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_s4k_soa8_m1_sk3: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_s5k_soa8_m1_sk3: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_s6k_soa8_m1_sk3: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_s8k_soa8_m1_sk3: CudaFunction,
    pub(super) k_s3k_soa8_sk4: CudaFunction,
    pub(super) k_s4k_soa8_sk4: CudaFunction,
    pub(super) k_s5k_soa8_sk4: CudaFunction,
    pub(super) k_s6k_soa8_sk4: CudaFunction,
    pub(super) k_s8k_soa8_sk4: CudaFunction,
    pub(super) k_s3k_soa8_sk4_m8: CudaFunction,
    pub(super) k_s4k_soa8_sk4_m8: CudaFunction,
    pub(super) k_s5k_soa8_sk4_m8: CudaFunction,
    pub(super) k_s6k_soa8_sk4_m8: CudaFunction,
    pub(super) k_s8k_soa8_sk4_m8: CudaFunction,
    pub(super) k_s3k_soa8_sk4_r2: CudaFunction,
    pub(super) k_s4k_soa8_sk4_r2: CudaFunction,
    pub(super) k_s5k_soa8_sk4_r2: CudaFunction,
    pub(super) k_s6k_soa8_sk4_r2: CudaFunction,
    pub(super) k_s8k_soa8_sk4_r2: CudaFunction,
    pub(super) k_attn_qkvg_soa8_m4: CudaFunction,
    pub(super) k_attn_qkvg_soa8_m8: CudaFunction,
    pub(super) k_attn_qkvg_soa8_r4_m8: CudaFunction,
    pub(super) k_mlp_rg_rd_soa8_m4: CudaFunction,
    pub(super) k_mlp_rg_rd_soa8_m8: CudaFunction,
    pub(super) k_mlp_rg_rd_soa8_r4_m8: CudaFunction,
    pub(super) k_sh_gate_up_sk4_part_soa8: CudaFunction,
    pub(super) k_sh_gate_up_sk4_finish_q8: CudaFunction,
    pub(super) k_moe_batched_gu_swiglu_q8_soa8: CudaFunction,
    pub(super) k_moe_batched_dn_soa8: CudaFunction,
    pub(super) k_sh_gate_up_swiglu_q8_soa8: CudaFunction,
    pub(super) k_sh_gate_up_swiglu_q8_soa8_guarded: CudaFunction,
    pub(super) k_sh_gate_up_sk4_part_soa8_guarded: CudaFunction,
    pub(super) k_sh_gate_up_sk4_finish_q8_guarded: CudaFunction,
    pub(super) k_gemv_soa8_m1_r4_guarded: CudaFunction,
    pub(super) k_gemv_soa8_m1_sk4_guarded: CudaFunction,
    pub(super) k_expert_accum_q8: CudaFunction,
    pub(super) k_hc_pre: CudaFunction,
    pub(super) k_hc_pre_dot_split: CudaFunction,
    pub(super) k_hc_pre_finish: CudaFunction,
    pub(super) k_hc_pre_finish_q8: CudaFunction,
    pub(super) k_hc_pre_f16: CudaFunction,
    pub(super) k_hc_post: CudaFunction,
    pub(super) k_embed: CudaFunction,
    pub(super) k_engram_rows: CudaFunction,
    pub(super) k_engram_apply: CudaFunction,
    pub(super) k_rmsnorm: CudaFunction,
    pub(super) k_rmsnorm_f16: CudaFunction,
    pub(super) k_rmsnorm_q8: CudaFunction,
    pub(super) k_kv_write_f16: CudaFunction,
    pub(super) k_kv_write_q8: CudaFunction,
    pub(super) k_dequant_sk: CudaFunction,
    pub(super) k_dequant_sk_f16: CudaFunction,
    pub(super) k_dequant_sk_f16_v4: CudaFunction,
    pub(super) k_dequant_sk_soa8_f16: CudaFunction,
    pub(super) k_dequant_sk_r4_f16: CudaFunction,
    pub(super) k_dequant_q8row_f16: CudaFunction,
    pub(super) k_f32_to_f16: CudaFunction,
    pub(super) k_f32_to_f16_v4: CudaFunction,
    pub(super) k_mla_prep_q: CudaFunction,
    pub(super) k_mla_prep_q_sk: CudaFunction,
    pub(super) k_mla_prep_q_sk_v2: CudaFunction,
    pub(super) k_repack_kvb_oop: CudaFunction,
    pub(super) k_dequant_kvb_repacked_f16: CudaFunction,
    pub(super) k_mla_paged_attn: CudaFunction,
    pub(super) k_mla_paged_attn_tc_split: CudaFunction,
    pub(super) k_mla_paged_attn_tc_reduce: CudaFunction,
    pub(super) k_mla_prefill_fa2_tc: CudaFunction,
    pub(super) k_mla_prefill_fa2_tc_q16: CudaFunction,
    pub(super) k_mla_vup_gate: CudaFunction,
    pub(super) k_mla_vup_gate_sk: CudaFunction,
    pub(super) k_mla_vup_gate_sk_dp4a: CudaFunction,
    pub(super) k_swiglu_unclamped: CudaFunction,
    pub(super) k_swiglu_unclamped_f16: CudaFunction,
    pub(super) k_swiglu_clamp_sq: CudaFunction,
    pub(super) k_swiglu_clamp_gu_f16: CudaFunction,
    pub(super) k_router_topk: CudaFunction,
    pub(super) k_expert_accum: CudaFunction,
    pub(super) k_argmax: CudaFunction,
    pub(super) k_gather_rows: CudaFunction,
    pub(super) k_gather_rows_f16: CudaFunction,
    pub(super) k_mla_pack_q_rope_f16: CudaFunction,
    pub(super) k_mla_pack_q_rope_from_f16: CudaFunction,
    pub(super) k_mla_init_state: CudaFunction,
    pub(super) k_kv_gather_f16: CudaFunction,
    pub(super) k_swa_commit_stage: CudaFunction,
    pub(super) k_zero_f32: CudaFunction,
    pub(super) k_expert_scatter_add: CudaFunction,
    pub(super) k_mla_tile_softmax: CudaFunction,
    pub(super) k_mla_accum_ctx_tile: CudaFunction,
    pub(super) k_mla_finalize_ctx_f16: CudaFunction,
    pub(super) k_mul_sigmoid_gate: CudaFunction,
    pub(super) k_mul_sigmoid_gate_f16: CudaFunction,
    pub(super) k_embed_s8k: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_mtp_add: CudaFunction,
    pub(super) k_dfly_rms_resid: CudaFunction,
    pub(super) k_add_vec: CudaFunction,
    pub(super) k_dfly_conf_score: CudaFunction,
    pub(super) k_dfly_paged_attn: CudaFunction,
    pub(super) k_dfly_paged_attn_tc_split: CudaFunction,
    pub(super) k_swa_snapshot: CudaFunction,
    pub(super) k_swa_restore: CudaFunction,
    pub(super) k_dfly_topn: CudaFunction,
    pub(super) k_dfly_topn_v2_hist: CudaFunction,
    pub(super) k_dfly_topn_v2_prefix: CudaFunction,
    pub(super) k_dfly_topn_v2_gather: CudaFunction,
    pub(super) k_dfly_topn_v2_finish: CudaFunction,
    pub(super) k_dfly_cand_score: CudaFunction,
    pub(super) k_dfly_cand_score_dp4a: CudaFunction,
    pub(super) k_hy4_logits_max_part: CudaFunction,
    pub(super) k_hy4_logits_max_finish: CudaFunction,
    pub(super) k_hy4_logits_compact_filter: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_add_vec_f16_to_f32: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_batch_k1_attn_tc_split: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_mtp_prep_q8_batched: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_mtp_add_batched: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_hc_prep_q8: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_dfly_hcorr_conf: CudaFunction,
    pub(super) k_idx_kvg_pool_write: CudaFunction,
    pub(super) k_idx_ivg_write: CudaFunction,
    pub(super) k_idx_pool_from_tail: CudaFunction,
    pub(super) k_idx_q_rope_f16: CudaFunction,
    pub(super) k_idx_score_tc: CudaFunction,
    pub(super) k_idx_topk511: CudaFunction,
    #[allow(dead_code)]
    pub(super) k_idx_build_union_mask: CudaFunction,
    pub(super) k_kv_gather_sparse_f16: CudaFunction,
    pub(super) k_mla_tile_softmax_sparse_f32_f16: CudaFunction,
    pub(super) k_mla_paged_attn_sparse_tc_split: CudaFunction,
    pub(super) k_dfly_rms_resid_norm_q8: CudaFunction,
    pub(super) k_dfly_add_norm_q8: CudaFunction,
    pub(super) k_dfly_add_final_norm: CudaFunction,
    pub(super) k_dfly_hc_prep_q8_guarded: CudaFunction,
    pub(super) k_dfly_hcorr_conf_guarded: CudaFunction,
    pub(super) k_dfly_cand_score_dp4a_guarded: CudaFunction,
    pub(super) k_dfly_pick_cand_step: CudaFunction,
    pub(super) k_dfly_compact_hcorr_rows: CudaFunction,
    pub(super) k_dfly_gather_topn_scores: CudaFunction,
    pub(super) k_hy4_logits_max_finish_v2: CudaFunction,
    pub(super) k_hy4_logits_compact_filter_v2: CudaFunction,
    pub(super) k_idx_kvg_pool_write_q8: CudaFunction,
    pub(super) k_idx_pool_from_tail_q8: CudaFunction,
    pub(super) k_idx_score_tc_q8: CudaFunction,
    pub(super) k_idx_topk511_part: CudaFunction,
    pub(super) k_idx_topk511_merge: CudaFunction,
    pub(super) k_idx_build_union_mask_v2: CudaFunction,
    pub(super) k_dfly_paged_attn_sparse_tc_split: CudaFunction,
    pub(super) k_dfly_batch_k1_attn_sparse_tc_split: CudaFunction,
}

impl Kernels {
    pub(super) fn load(ctx: &CudaContext) -> Result<Self, String> {
        let ptx_sk = load_or_compile_ptx("sm75_sk_gemv")?;
        let ptx_mhc = load_or_compile_ptx("sm75_mhc_attn")?;
        let ptx_ops = load_or_compile_ptx("sm75_hy4_ops")?;

        let mod_sk = ctx.load_ptx(&ptx_sk)?;
        let mod_mhc = ctx.load_ptx(&ptx_mhc)?;
        let mod_ops = ctx.load_ptx(&ptx_ops)?;

        Ok(Self {
            k_quant: mod_sk.function("k_quantize_q8_1_g64_p")?,
            k_s3k: mod_sk.function("k_gemv_s3k_p_dp4a")?,
            k_s4k: mod_sk.function("k_gemv_s4k_p_dp4a")?,
            k_s5k: mod_sk.function("k_gemv_s5k_p_dp4a")?,
            k_s6k: mod_sk.function("k_gemv_s6k_p_dp4a")?,
            k_s8k: mod_sk.function("k_gemv_s8k_p_dp4a")?,
            k_s3k_r2: mod_sk.function("k_gemv_s3k_p_r2_dp4a")?,
            k_s4k_r2: mod_sk.function("k_gemv_s4k_p_r2_dp4a")?,
            k_s5k_r2: mod_sk.function("k_gemv_s5k_p_r2_dp4a")?,
            k_s6k_r2: mod_sk.function("k_gemv_s6k_p_r2_dp4a")?,
            k_s8k_r2: mod_sk.function("k_gemv_s8k_p_r2_dp4a")?,
            k_s3k_r4: mod_sk.function("k_gemv_s3k_p_r4_dp4a")?,
            k_s4k_r4: mod_sk.function("k_gemv_s4k_p_r4_dp4a")?,
            k_s5k_r4: mod_sk.function("k_gemv_s5k_p_r4_dp4a")?,
            k_s6k_r4: mod_sk.function("k_gemv_s6k_p_r4_dp4a")?,
            k_s8k_r4: mod_sk.function("k_gemv_s8k_p_r4_dp4a")?,
            k_s3k_4w: mod_sk.function("k_gemv_s3k_p_4w_dp4a")?,
            k_s4k_4w: mod_sk.function("k_gemv_s4k_p_4w_dp4a")?,
            k_s5k_4w: mod_sk.function("k_gemv_s5k_p_4w_dp4a")?,
            k_s6k_4w: mod_sk.function("k_gemv_s6k_p_4w_dp4a")?,
            k_s8k_4w: mod_sk.function("k_gemv_s8k_p_4w_dp4a")?,
            k_s3k_4w_r2: mod_sk.function("k_gemv_s3k_p_4w_r2_dp4a")?,
            k_s4k_4w_r2: mod_sk.function("k_gemv_s4k_p_4w_r2_dp4a")?,
            k_s5k_4w_r2: mod_sk.function("k_gemv_s5k_p_4w_r2_dp4a")?,
            k_s6k_4w_r2: mod_sk.function("k_gemv_s6k_p_4w_r2_dp4a")?,
            k_s8k_4w_r2: mod_sk.function("k_gemv_s8k_p_4w_r2_dp4a")?,
            k_s3k_4w_r4: mod_sk.function("k_gemv_s3k_p_4w_r4_dp4a")?,
            k_s4k_4w_r4: mod_sk.function("k_gemv_s4k_p_4w_r4_dp4a")?,
            k_s5k_4w_r4: mod_sk.function("k_gemv_s5k_p_4w_r4_dp4a")?,
            k_s6k_4w_r4: mod_sk.function("k_gemv_s6k_p_4w_r4_dp4a")?,
            k_s8k_4w_r4: mod_sk.function("k_gemv_s8k_p_4w_r4_dp4a")?,
            k_q8row: mod_sk.function("k_gemv_q8row_p_dp4a")?,
            k_f32_row: mod_sk.function("k_gemv_f32_row")?,
            k_f32_row_4w: mod_sk.function("k_gemv_f32_row_4w")?,
            k_f32_row_4w_r2: mod_sk.function("k_gemv_f32_row_4w_r2")?,
            k_moe_batched_gu: mod_sk.function("k_moe_batched_gu_p")?,
            k_moe_batched_swiglu_q8: mod_sk.function("k_moe_batched_swiglu_q8_p")?,
            k_moe_batched_dn: mod_sk.function("k_moe_batched_dn_p")?,
            k_repack_sk_soa8_oop: mod_sk.function("k_repack_sk_soa8_oop")?,
            k_repack_sk_soa8_inplace: mod_sk.function("k_repack_sk_soa8_inplace")?,
            k_repack_expert_soa8_inplace: mod_sk.function("k_repack_expert_soa8_inplace")?,
            k_repack_sk_r4_to_soa8_oop: mod_sk.function("k_repack_sk_r4_to_soa8_oop")?,
            k_repack_sk_r4_to_soa8_inplace: mod_sk.function("k_repack_sk_r4_to_soa8_inplace")?,
            k_repack_expert_r4_to_soa8_inplace: mod_sk
                .function("k_repack_expert_r4_to_soa8_inplace")?,
            k_s3k_soa8_r4: mod_sk.function("k_gemv_s3k_soa8_r4")?,
            k_s4k_soa8_r4: mod_sk.function("k_gemv_s4k_soa8_r4")?,
            k_s5k_soa8_r4: mod_sk.function("k_gemv_s5k_soa8_r4")?,
            k_s6k_soa8_r4: mod_sk.function("k_gemv_s6k_soa8_r4")?,
            k_s8k_soa8_r4: mod_sk.function("k_gemv_s8k_soa8_r4")?,
            k_s3k_soa8_r4_m8: mod_sk.function("k_gemv_s3k_soa8_r4_m8")?,
            k_s4k_soa8_r4_m8: mod_sk.function("k_gemv_s4k_soa8_r4_m8")?,
            k_s5k_soa8_r4_m8: mod_sk.function("k_gemv_s5k_soa8_r4_m8")?,
            k_s6k_soa8_r4_m8: mod_sk.function("k_gemv_s6k_soa8_r4_m8")?,
            k_s8k_soa8_r4_m8: mod_sk.function("k_gemv_s8k_soa8_r4_m8")?,
            k_s3k_soa8_r2: mod_sk.function("k_gemv_s3k_soa8_r2")?,
            k_s4k_soa8_r2: mod_sk.function("k_gemv_s4k_soa8_r2")?,
            k_s5k_soa8_r2: mod_sk.function("k_gemv_s5k_soa8_r2")?,
            k_s6k_soa8_r2: mod_sk.function("k_gemv_s6k_soa8_r2")?,
            k_s8k_soa8_r2: mod_sk.function("k_gemv_s8k_soa8_r2")?,
            k_s3k_soa8_m1_sk3: mod_sk.function("k_gemv_s3k_soa8_m1_sk3")?,
            k_s4k_soa8_m1_sk3: mod_sk.function("k_gemv_s4k_soa8_m1_sk3")?,
            k_s5k_soa8_m1_sk3: mod_sk.function("k_gemv_s5k_soa8_m1_sk3")?,
            k_s6k_soa8_m1_sk3: mod_sk.function("k_gemv_s6k_soa8_m1_sk3")?,
            k_s8k_soa8_m1_sk3: mod_sk.function("k_gemv_s8k_soa8_m1_sk3")?,
            k_s3k_soa8_sk4: mod_sk.function("k_gemv_s3k_soa8_sk4")?,
            k_s4k_soa8_sk4: mod_sk.function("k_gemv_s4k_soa8_sk4")?,
            k_s5k_soa8_sk4: mod_sk.function("k_gemv_s5k_soa8_sk4")?,
            k_s6k_soa8_sk4: mod_sk.function("k_gemv_s6k_soa8_sk4")?,
            k_s8k_soa8_sk4: mod_sk.function("k_gemv_s8k_soa8_sk4")?,
            k_s3k_soa8_sk4_m8: mod_sk.function("k_gemv_s3k_soa8_sk4_m8")?,
            k_s4k_soa8_sk4_m8: mod_sk.function("k_gemv_s4k_soa8_sk4_m8")?,
            k_s5k_soa8_sk4_m8: mod_sk.function("k_gemv_s5k_soa8_sk4_m8")?,
            k_s6k_soa8_sk4_m8: mod_sk.function("k_gemv_s6k_soa8_sk4_m8")?,
            k_s8k_soa8_sk4_m8: mod_sk.function("k_gemv_s8k_soa8_sk4_m8")?,
            k_s3k_soa8_sk4_r2: mod_sk.function("k_gemv_s3k_soa8_sk4_r2")?,
            k_s4k_soa8_sk4_r2: mod_sk.function("k_gemv_s4k_soa8_sk4_r2")?,
            k_s5k_soa8_sk4_r2: mod_sk.function("k_gemv_s5k_soa8_sk4_r2")?,
            k_s6k_soa8_sk4_r2: mod_sk.function("k_gemv_s6k_soa8_sk4_r2")?,
            k_s8k_soa8_sk4_r2: mod_sk.function("k_gemv_s8k_soa8_sk4_r2")?,
            k_attn_qkvg_soa8_m4: mod_sk.function("k_attn_qkvg_soa8_m4")?,
            k_attn_qkvg_soa8_m8: mod_sk.function("k_attn_qkvg_soa8_m8")?,
            k_attn_qkvg_soa8_r4_m8: mod_sk.function("k_attn_qkvg_soa8_r4_m8")?,
            k_mlp_rg_rd_soa8_m4: mod_sk.function("k_mlp_rg_rd_soa8_m4")?,
            k_mlp_rg_rd_soa8_m8: mod_sk.function("k_mlp_rg_rd_soa8_m8")?,
            k_mlp_rg_rd_soa8_r4_m8: mod_sk.function("k_mlp_rg_rd_soa8_r4_m8")?,
            k_sh_gate_up_sk4_part_soa8: mod_sk.function("k_sh_gate_up_sk4_part_soa8")?,
            k_sh_gate_up_sk4_finish_q8: mod_sk.function("k_sh_gate_up_sk4_finish_q8")?,
            k_moe_batched_gu_swiglu_q8_soa8: mod_sk.function("k_moe_batched_gu_swiglu_q8_soa8")?,
            k_moe_batched_dn_soa8: mod_sk.function("k_moe_batched_dn_soa8")?,
            k_sh_gate_up_swiglu_q8_soa8: mod_sk.function("k_sh_gate_up_swiglu_q8_soa8")?,
            k_sh_gate_up_swiglu_q8_soa8_guarded: mod_sk
                .function("k_sh_gate_up_swiglu_q8_soa8_guarded")?,
            k_sh_gate_up_sk4_part_soa8_guarded: mod_sk
                .function("k_sh_gate_up_sk4_part_soa8_guarded")?,
            k_sh_gate_up_sk4_finish_q8_guarded: mod_sk
                .function("k_sh_gate_up_sk4_finish_q8_guarded")?,
            k_gemv_soa8_m1_r4_guarded: mod_sk.function("k_gemv_soa8_m1_r4_guarded")?,
            k_gemv_soa8_m1_sk4_guarded: mod_sk.function("k_gemv_soa8_m1_sk4_guarded")?,
            k_expert_accum_q8: mod_sk.function("k_expert_accum_q8")?,
            k_hc_pre: mod_mhc.function("k_hc_pre_mix_norm_f32")?,
            k_hc_pre_dot_split: mod_mhc.function("k_hc_pre_dot_split")?,
            k_hc_pre_finish: mod_mhc.function("k_hc_pre_finish")?,
            k_hc_pre_finish_q8: mod_mhc.function("k_hc_pre_finish_q8")?,
            k_hc_pre_f16: mod_mhc.function("k_hc_pre_mix_norm_f16")?,
            k_hc_post: mod_mhc.function("k_add_rms_post_f32")?,
            k_embed: mod_ops.function("k_embed_s8k_hc_f32")?,
            k_engram_rows: mod_ops.function("k_engram_rows_f32")?,
            k_engram_apply: mod_ops.function("k_engram_apply_f32")?,
            k_rmsnorm: mod_ops.function("k_rmsnorm_f32")?,
            k_rmsnorm_f16: mod_ops.function("k_rmsnorm_f16")?,
            k_rmsnorm_q8: mod_ops.function("k_rmsnorm_q8")?,
            k_kv_write_f16: mod_ops.function("k_kv_write_paged_f16")?,
            k_kv_write_q8: mod_ops.function("k_kv_write_paged_q8")?,
            k_dequant_sk: mod_ops.function("k_dequant_sk_matrix_f32")?,
            k_dequant_sk_f16: mod_ops.function("k_dequant_sk_matrix_f16")?,
            k_dequant_sk_f16_v4: mod_ops.function("k_dequant_sk_matrix_f16_v4")?,
            k_dequant_sk_soa8_f16: mod_ops.function("k_dequant_sk_soa8_f16")?,
            k_dequant_sk_r4_f16: mod_ops.function("k_dequant_sk_r4_f16")?,
            k_dequant_q8row_f16: mod_ops.function("k_dequant_q8row_f16")?,
            k_f32_to_f16: mod_ops.function("k_f32_to_f16")?,
            k_f32_to_f16_v4: mod_ops.function("k_f32_to_f16_v4")?,
            k_mla_prep_q: mod_ops.function("k_mla_prep_q_f32")?,
            k_mla_prep_q_sk: mod_ops.function("k_mla_prep_q_sk")?,
            k_mla_prep_q_sk_v2: mod_ops.function("k_mla_prep_q_sk_v2")?,
            k_repack_kvb_oop: mod_ops.function("k_repack_kvb_repacked_oop")?,
            k_dequant_kvb_repacked_f16: mod_ops.function("k_dequant_kvb_repacked_f16")?,
            k_mla_paged_attn: mod_ops.function("k_mla_paged_attn_f32")?,
            k_mla_paged_attn_tc_split: mod_ops.function("k_mla_paged_attn_tc_split")?,
            k_mla_paged_attn_tc_reduce: mod_ops.function("k_mla_paged_attn_tc_reduce")?,
            k_mla_prefill_fa2_tc: mod_ops.function("k_mla_prefill_fa2_tc")?,
            k_mla_prefill_fa2_tc_q16: mod_ops.function("k_mla_prefill_fa2_tc_q16")?,
            k_mla_vup_gate: mod_ops.function("k_mla_vup_gate_f32")?,
            k_mla_vup_gate_sk: mod_ops.function("k_mla_vup_gate_sk")?,
            k_mla_vup_gate_sk_dp4a: mod_ops.function("k_mla_vup_gate_sk_dp4a")?,
            k_swiglu_unclamped: mod_ops.function("k_swiglu_unclamped_f32")?,
            k_swiglu_unclamped_f16: mod_ops.function("k_swiglu_unclamped_f16")?,
            k_swiglu_clamp_sq: mod_ops.function("k_swiglu_clamp_div_sq_f32")?,
            k_swiglu_clamp_gu_f16: mod_ops.function("k_swiglu_clamp_div_sq_gu_f16")?,
            k_router_topk: mod_ops.function("k_router_topk16_f32")?,
            k_expert_accum: mod_ops.function("k_gpu_expert_accumulate_f32")?,
            k_argmax: mod_ops.function("k_argmax_f32")?,
            k_gather_rows: mod_ops.function("k_gather_rows_f32")?,
            k_gather_rows_f16: mod_ops.function("k_gather_rows_f16")?,
            k_mla_pack_q_rope_f16: mod_ops.function("k_mla_pack_q_rope_f16")?,
            k_mla_pack_q_rope_from_f16: mod_ops.function("k_mla_pack_q_rope_from_f16")?,
            k_mla_init_state: mod_ops.function("k_mla_init_state_f32")?,
            k_kv_gather_f16: mod_ops.function("k_kv_gather_f16")?,
            k_swa_commit_stage: mod_ops.function("k_swa_commit_stage")?,
            k_zero_f32: mod_ops.function("k_zero_f32")?,
            k_expert_scatter_add: mod_ops.function("k_expert_scatter_add_f32")?,
            k_mla_tile_softmax: mod_ops.function("k_mla_tile_softmax_f32_f16")?,
            k_mla_accum_ctx_tile: mod_ops.function("k_mla_accum_ctx_tile_f32")?,
            k_mla_finalize_ctx_f16: mod_ops.function("k_mla_finalize_ctx_f16")?,
            k_mul_sigmoid_gate: mod_ops.function("k_mul_sigmoid_gate_f32")?,
            k_mul_sigmoid_gate_f16: mod_ops.function("k_mul_sigmoid_gate_f16")?,
            k_embed_s8k: mod_ops.function("k_embed_s8k_f32")?,
            k_dfly_mtp_add: mod_ops.function("k_dfly_mtp_add_f32")?,
            k_dfly_rms_resid: mod_ops.function("k_dfly_rms_resid_f32")?,
            k_add_vec: mod_ops.function("k_add_vec_f32")?,
            k_dfly_conf_score: mod_ops.function("k_dfly_conf_score_f32")?,
            k_dfly_paged_attn: mod_ops.function("k_dfly_paged_attn_f32")?,
            k_dfly_paged_attn_tc_split: mod_ops.function("k_dfly_paged_attn_tc_split")?,
            k_swa_snapshot: mod_ops.function("k_swa_snapshot_slots")?,
            k_swa_restore: mod_ops.function("k_swa_restore_slots")?,
            k_dfly_topn: mod_ops.function("k_dfly_topn_f32")?,
            k_dfly_topn_v2_hist: mod_ops.function("k_dfly_topn_v2_hist")?,
            k_dfly_topn_v2_prefix: mod_ops.function("k_dfly_topn_v2_prefix")?,
            k_dfly_topn_v2_gather: mod_ops.function("k_dfly_topn_v2_gather")?,
            k_dfly_topn_v2_finish: mod_ops.function("k_dfly_topn_v2_finish")?,
            k_dfly_cand_score: mod_ops.function("k_dfly_cand_score_s8k")?,
            k_dfly_cand_score_dp4a: mod_ops.function("k_dfly_cand_score_dp4a")?,
            k_hy4_logits_max_part: mod_ops.function("k_hy4_logits_max_part")?,
            k_hy4_logits_max_finish: mod_ops.function("k_hy4_logits_max_finish")?,
            k_hy4_logits_compact_filter: mod_ops.function("k_hy4_logits_compact_filter")?,
            k_add_vec_f16_to_f32: mod_ops.function("k_add_vec_f16_to_f32")?,
            k_dfly_batch_k1_attn_tc_split: mod_ops.function("k_dfly_batch_k1_attn_tc_split")?,
            k_dfly_mtp_prep_q8_batched: mod_ops.function("k_dfly_mtp_prep_q8_batched")?,
            k_dfly_mtp_add_batched: mod_ops.function("k_dfly_mtp_add_batched")?,
            k_dfly_hc_prep_q8: mod_ops.function("k_dfly_hc_prep_q8")?,
            k_dfly_hcorr_conf: mod_ops.function("k_dfly_hcorr_conf")?,
            k_idx_kvg_pool_write: mod_ops.function("k_idx_kvg_pool_write")?,
            k_idx_ivg_write: mod_ops.function("k_idx_ivg_write")?,
            k_idx_pool_from_tail: mod_ops.function("k_idx_pool_from_tail")?,
            k_idx_q_rope_f16: mod_ops.function("k_idx_q_rope_f16")?,
            k_idx_score_tc: mod_ops.function("k_idx_score_tc")?,
            k_idx_topk511: mod_ops.function("k_idx_topk511")?,
            k_idx_build_union_mask: mod_ops.function("k_idx_build_union_mask")?,
            k_kv_gather_sparse_f16: mod_ops.function("k_kv_gather_sparse_f16")?,
            k_mla_tile_softmax_sparse_f32_f16: mod_ops
                .function("k_mla_tile_softmax_sparse_f32_f16")?,
            k_mla_paged_attn_sparse_tc_split: mod_ops
                .function("k_mla_paged_attn_sparse_tc_split")?,
            k_dfly_rms_resid_norm_q8: mod_ops.function("k_dfly_rms_resid_norm_q8")?,
            k_dfly_add_norm_q8: mod_ops.function("k_dfly_add_norm_q8")?,
            k_dfly_add_final_norm: mod_ops.function("k_dfly_add_final_norm")?,
            k_dfly_hc_prep_q8_guarded: mod_ops.function("k_dfly_hc_prep_q8_guarded")?,
            k_dfly_hcorr_conf_guarded: mod_ops.function("k_dfly_hcorr_conf_guarded")?,
            k_dfly_cand_score_dp4a_guarded: mod_ops.function("k_dfly_cand_score_dp4a_guarded")?,
            k_dfly_pick_cand_step: mod_ops.function("k_dfly_pick_cand_step")?,
            k_dfly_compact_hcorr_rows: mod_ops.function("k_dfly_compact_hcorr_rows")?,
            k_dfly_gather_topn_scores: mod_ops.function("k_dfly_gather_topn_scores")?,
            k_hy4_logits_max_finish_v2: mod_ops.function("k_hy4_logits_max_finish_v2")?,
            k_hy4_logits_compact_filter_v2: mod_ops.function("k_hy4_logits_compact_filter_v2")?,
            k_idx_kvg_pool_write_q8: mod_ops.function("k_idx_kvg_pool_write_q8")?,
            k_idx_pool_from_tail_q8: mod_ops.function("k_idx_pool_from_tail_q8")?,
            k_idx_score_tc_q8: mod_ops.function("k_idx_score_tc_q8")?,
            k_idx_topk511_part: mod_ops.function("k_idx_topk511_part")?,
            k_idx_topk511_merge: mod_ops.function("k_idx_topk511_merge")?,
            k_idx_build_union_mask_v2: mod_ops.function("k_idx_build_union_mask_v2")?,
            k_dfly_paged_attn_sparse_tc_split: mod_ops
                .function("k_dfly_paged_attn_sparse_tc_split")?,
            k_dfly_batch_k1_attn_sparse_tc_split: mod_ops
                .function("k_dfly_batch_k1_attn_sparse_tc_split")?,
            _mod_sk: mod_sk,
            _mod_mhc: mod_mhc,
            _mod_ops: mod_ops,
        })
    }
}

pub fn audit_ptx(stem: &str, ptx: &[u8]) -> Result<(), String> {
    let txt = String::from_utf8_lossy(ptx);
    for forbidden in ["m16n8k16", "cp.async", ".bf16"] {
        if txt.contains(forbidden) {
            return Err(format!("forbidden sm_80+ PTX opcode '{forbidden}' in {stem}"));
        }
    }
    Ok(())
}

fn find_nvcc_hy4() -> PathBuf {
    if let Ok(p) = std::env::var("CUDA_NVCC") {
        if !p.is_empty() && Path::new(&p).exists() {
            return PathBuf::from(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH", "TI_CUDA_HOME"] {
        if let Ok(home) = std::env::var(var) {
            if !home.is_empty() {
                let p = Path::new(&home).join("bin/nvcc");
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from("nvcc")
}

fn compile_and_audit_ptx(cu_path: &Path) -> Result<Vec<u8>, String> {
    let stem = cu_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel");
    let out_ptx = std::env::temp_dir().join(format!("ti_hy4_{stem}_{}.ptx", std::process::id()));
    let nvcc = find_nvcc_hy4();
    let status = Command::new(&nvcc)
        .args(["-O3", "-arch=sm_75", "--use_fast_math", "-ptx"])
        .arg(cu_path)
        .arg("-o")
        .arg(&out_ptx)
        .status()
        .map_err(|e| {
            let _ = std::fs::remove_file(&out_ptx);
            format!(
                "failed invoking nvcc ({}) on {}: {e}",
                nvcc.display(),
                cu_path.display()
            )
        })?;
    if !status.success() {
        let _ = std::fs::remove_file(&out_ptx);
        return Err(format!("nvcc -arch=sm_75 failed on {}", cu_path.display()));
    }
    let ptx = std::fs::read(&out_ptx).map_err(|e| {
        let _ = std::fs::remove_file(&out_ptx);
        format!("read PTX {}: {e}", out_ptx.display())
    })?;
    let _ = std::fs::remove_file(&out_ptx);
    audit_ptx(stem, &ptx)?;
    Ok(ptx)
}

pub fn load_or_compile_ptx(stem: &str) -> Result<Vec<u8>, String> {
    if let Some(dir) = std::env::var_os("TI_PTX_DIR") {
        let cand = PathBuf::from(dir).join(format!("{stem}.ptx"));
        if cand.is_file() {
            let ptx =
                std::fs::read(&cand).map_err(|e| format!("read PTX {}: {e}", cand.display()))?;
            audit_ptx(stem, &ptx)?;
            return Ok(ptx);
        }
    }
    if let Some(cand) = std::env::current_exe().ok().and_then(|p| {
        p.parent()
            .map(|b| b.join("../share/tiberius-infer/ptx").join(format!("{stem}.ptx")))
    }) {
        if cand.is_file() {
            let ptx =
                std::fs::read(&cand).map_err(|e| format!("read PTX {}: {e}", cand.display()))?;
            audit_ptx(stem, &ptx)?;
            return Ok(ptx);
        }
    }
    compile_and_audit_ptx(&cuda_kernels_dir().join(format!("{stem}.cu")))
}

fn cuda_kernels_dir() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("../ti-cuda/kernels")
}
