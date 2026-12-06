use core::f64::consts::TAU;
use std::collections::BTreeSet;

use ti_format::gguf::GgmlType;
use ti_qwen4::config::{DEFAULT_PLE_EOS_TOKEN_ID, DEFAULT_PLE_MULTIPLIERS};
use ti_qwen4::cpu_iq::{
    fmadd_scaled_f32, matmul_q8_1_r4_m1_slice, matmul_q8_1_r4_packed_ptr, matmul_q8_1_raw_m1_slice,
    matmul_q8_1_raw_packed_ptr, matmul_q8k_r4_m1_slice, matmul_q8k_r4_packed_ptr,
    matmul_q8k_raw_m1_slice, matmul_q8k_raw_packed_ptr, scale_copy_f32, Qwen4CpuPool,
};
use ti_qwen4::dflash2::{
    dequant_row_to_f64, dflash2_build_context_f64, dflash2_forward_f64, encode_df2p_pack,
    parse_df2p_header, quant_q4_0_matrix, quant_q8_0_matrix, Dflash2Config, Dflash2DraftVocab,
    Dflash2Dtype, Dflash2Pack, Dflash2VocabMap, DFLASH2_CTX_VOCAB_EXTRA,
};
use ti_qwen4::moe::{
    expert_quant_support, minimax_cpu_take_count, plan_minimax_cpu_prefill_split,
    plan_sparse_cpu_prefill_offload, uses_q8_1_activation, OwnedCpuMoe, PrefillSplitRates,
};
use ti_qwen4::oracle::{
    gdn_chunked_wy_f64, gdn_step_f64, hc_combine_f64, hc_mix_fused_f64, hc_mix_split_f64,
    imrope_fp64_inplace, matvec_f64, ple_step_f64, qsa_step_f64, quantize_q8_f64,
    dequantize_q8_f64, rms_norm_f64, silu_f64, MiniQwen4Model, MiniQwen4State,
    OracleGdnState, OracleGdnWeights, OracleLayerWeights, OracleMixerWeights, OracleMoeWeights,
    OracleMtpWeights, OraclePleState, OraclePleWeights, OracleQsaCache, OracleQsaWeights,
};
use ti_qwen4::ple::{ple_hash_histories, ple_hash_sequence, PleConvState, PleHashConfig, PleTable};
use ti_qwen4::quants::{
    dequantize_row_f32_any, dequantize_row_f64, dot_row_f64, dot_row_q8_1_scalar,
    dot_row_q8_k_scalar, f32_to_bf16, f32_to_f16, quantize_row_q8_1,
    quantize_row_q8_1_scalar, quantize_row_q8_k, quantize_row_q8_k_scalar, BlockQ8K, BlockQ8_1,
    IQ1M_DELTA, QK2_0, QK4_NL, QK8_0, QK8_1, QK_K,
};
use ti_qwen4::repack_r4::{
    matmul_iq1_m_r4_scalar, matmul_iq2_s_r4_scalar, matmul_iq2_xs_r4_scalar,
    matmul_iq2_xxs_r4_scalar, matmul_iq3_s_r4_scalar, matmul_iq3_xxs_r4_scalar,
    matmul_iq4_nl_r4_scalar, matmul_iq4_xs_r4_scalar, matmul_q2_0_r4_scalar, r4_block_bytes,
    r4_matrix_bytes, r4_supported, repack_matrix_to_r4, unrepack_matrix_from_r4, BlockIq1MR4,
    BlockIq2SR4, BlockIq2XsR4, BlockIq2XxsR4, BlockIq3SR4, BlockIq3XxsR4, BlockIq4NlR4,
    BlockIq4XsR4, BlockQ20R4,
};
use ti_qwen4::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

use crate::harness::{check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng};

const SUITE: &str = "diff_qwen4";

fn oracle_f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            sign * 0.0
        } else {
            sign * (frac as f64) * 2.0f64.powi(-24)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

fn oracle_bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

fn rand_f16_scale(rng: &mut SimRng) -> u16 {
    let mag = 0.05f32 + rng.next_f32() * 0.65f32;
    let s = if rng.chance(1, 2) { mag } else { -mag };
    f32_to_f16(s)
}

fn make_quant_matrix(rng: &mut SimRng, ty: GgmlType, n_rows: usize, k_cols: usize) -> Vec<u8> {
    let rb = ty.nbytes(k_cols).expect("valid quant row size");
    let mut buf = vec![0u8; n_rows * rb];
    rng.fill_bytes(&mut buf);
    for r in 0..n_rows {
        let row = &mut buf[r * rb..(r + 1) * rb];
        match ty {
            GgmlType::F32 => {
                for c in 0..k_cols {
                    let v = rng.signed_f32(1.5);
                    row[c * 4..(c + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for c in 0..k_cols {
                    let h = f32_to_f16(rng.signed_f32(1.5));
                    row[c * 2..(c + 1) * 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::BF16 => {
                for c in 0..k_cols {
                    let h = f32_to_bf16(rng.signed_f32(1.5));
                    row[c * 2..(c + 1) * 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            GgmlType::Q8_0 => {
                for blk in row.chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q2_0 | GgmlType::IQ4_NL => {
                for blk in row.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q4_K => {
                for blk in row.chunks_exact_mut(144) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                    blk[2..4].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q5_K => {
                for blk in row.chunks_exact_mut(176) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                    blk[2..4].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::Q6_K => {
                for blk in row.chunks_exact_mut(210) {
                    blk[208..210].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ4_XS => {
                for blk in row.chunks_exact_mut(136) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_S => {
                for blk in row.chunks_exact_mut(110) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ3_XXS => {
                for blk in row.chunks_exact_mut(98) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_S => {
                for blk in row.chunks_exact_mut(82) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XS => {
                for blk in row.chunks_exact_mut(74) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ2_XXS => {
                for blk in row.chunks_exact_mut(66) {
                    blk[0..2].copy_from_slice(&rand_f16_scale(rng).to_le_bytes());
                }
            }
            GgmlType::IQ1_M => {
                for blk in row.chunks_exact_mut(56) {
                    let h = rand_f16_scale(rng);
                    let mut sc = [
                        u16::from_le_bytes([blk[48], blk[49]]) & 0x0fff,
                        u16::from_le_bytes([blk[50], blk[51]]) & 0x0fff,
                        u16::from_le_bytes([blk[52], blk[53]]) & 0x0fff,
                        u16::from_le_bytes([blk[54], blk[55]]) & 0x0fff,
                    ];
                    sc[0] |= (h & 0x000f) << 12;
                    sc[1] |= (h & 0x00f0) << 8;
                    sc[2] |= (h & 0x0f00) << 4;
                    sc[3] |= h & 0xf000;
                    for k in 0..4 {
                        blk[48 + k * 2..50 + k * 2].copy_from_slice(&sc[k].to_le_bytes());
                    }
                }
            }
            other => panic!("unexpected quant type {other:?}"),
        }
    }
    buf
}

fn independent_dequant_f64(ty: GgmlType, raw: &[u8], k_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k_cols];
    match ty {
        GgmlType::F32 => {
            for i in 0..k_cols {
                out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
            }
        }
        GgmlType::F16 => {
            for i in 0..k_cols {
                out[i] = oracle_f16_to_f64(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
        }
        GgmlType::BF16 => {
            for i in 0..k_cols {
                out[i] = oracle_bf16_to_f64(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
        }
        GgmlType::Q8_0 => {
            let nb = k_cols / QK8_0;
            for i in 0..nb {
                let blk = &raw[i * 34..(i + 1) * 34];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..QK8_0 {
                    out[i * QK8_0 + j] = d * (blk[2 + j] as i8 as f64);
                }
            }
        }
        GgmlType::Q2_0 => {
            let nb = k_cols / QK2_0;
            for i in 0..nb {
                let blk = &raw[i * 18..(i + 1) * 18];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for b in 0..16 {
                    let byte = blk[2 + b];
                    for k in 0..4 {
                        let q = (((byte >> (2 * k)) & 3) as i32) - 1;
                        out[i * QK2_0 + b * 4 + k] = d * (q as f64);
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            let nb = k_cols / QK4_NL;
            for i in 0..nb {
                let blk = &raw[i * 18..(i + 1) * 18];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let b = blk[2 + j];
                    out[i * QK4_NL + j] = d * (KVALUES_IQ4NL[(b & 0x0f) as usize] as f64);
                    out[i * QK4_NL + 16 + j] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f64);
                }
            }
        }
        GgmlType::IQ4_XS => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 136..(i + 1) * 136];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16)
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32) - 32) as f64;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        out[i * QK_K + ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f64);
                        out[i * QK_K + ib * 32 + 16 + j] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f64);
                    }
                }
            }
        }
        GgmlType::IQ3_S => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 110..(i + 1) * 110];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let s_nib = if (ib32 & 1) == 0 {
                        scales[ib32 / 2] & 0x0f
                    } else {
                        scales[ib32 / 2] >> 4
                    };
                    let db = d * (1 + 2 * (s_nib as i32)) as f64;
                    let qh_b = qh[ib32] as usize;
                    for l in 0..4 {
                        let idx1 = (qs[8 * ib32 + 2 * l] as usize) | ((qh_b << (8 - 2 * l)) & 256);
                        let idx2 = (qs[8 * ib32 + 2 * l + 1] as usize) | ((qh_b << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[idx1].to_le_bytes();
                        let g2 = IQ3S_GRID[idx2].to_le_bytes();
                        let sb = signs[4 * ib32 + l];
                        for j in 0..4 {
                            let s1 = if (sb & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (sb & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f64) * s1;
                            out[y + j + 4] = db * (g2[j] as f64) * s2;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ3_XXS => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 98..(i + 1) * 98];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let ss = &blk[66..98];
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let aux = u32::from_le_bytes(ss[ib32 * 4..ib32 * 4 + 4].try_into().unwrap());
                    let db = d * (0.5 + ((aux >> 28) as f64)) * 0.5;
                    for l in 0..4 {
                        let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        for j in 0..4 {
                            let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (g1[j] as f64) * s1;
                            out[y + j + 4] = db * (g2[j] as f64) * s2;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ2_S => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 82..(i + 1) * 82];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let signs = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0f) as f64)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f64)) * 0.25;
                    for l in 0..4 {
                        let db = if l < 2 { db0 } else { db1 };
                        let idx = (qs[4 * ib32 + l] as usize) | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sb = signs[4 * ib32 + l];
                        for j in 0..8 {
                            let s = if (sb & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (grid[j] as f64) * s;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ2_XS => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 74..(i + 1) * 74];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let scales = &blk[66..74];
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0f) as f64)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f64)) * 0.25;
                    for l in 0..4 {
                        let db = if l < 2 { db0 } else { db1 };
                        let off = (4 * ib32 + l) * 2;
                        let q = u16::from_le_bytes([qs[off], qs[off + 1]]);
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                        for j in 0..8 {
                            let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (grid[j] as f64) * s;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 66..(i + 1) * 66];
                let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let mut y = i * QK_K;
                for ib32 in 0..8 {
                    let off = 2 + ib32 * 8;
                    let a0 = u32::from_le_bytes(blk[off..off + 4].try_into().unwrap());
                    let a1 = u32::from_le_bytes(blk[off + 4..off + 8].try_into().unwrap());
                    let aux8 = a0.to_le_bytes();
                    let db = d * (0.5 + ((a1 >> 28) as f64)) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                            out[y + j] = db * (grid[j] as f64) * s;
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::IQ1_M => {
            let nb = k_cols / QK_K;
            for i in 0..nb {
                let blk = &raw[i * 56..(i + 1) * 56];
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let sc = [
                    u16::from_le_bytes([blk[48], blk[49]]),
                    u16::from_le_bytes([blk[50], blk[51]]),
                    u16::from_le_bytes([blk[52], blk[53]]),
                    u16::from_le_bytes([blk[54], blk[55]]),
                ];
                let scale_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
                let d = oracle_f16_to_f64(scale_u16);
                let mut y = i * QK_K;
                for ib in 0..8 {
                    let sb = 6 * (ib % 2);
                    let dl0 = d * (2 * ((sc[ib / 2] >> sb) & 7) + 1) as f64;
                    let dl1 = d * (2 * ((sc[ib / 2] >> (sb + 3)) & 7) + 1) as f64;
                    let qh_b = &qh[ib * 2..ib * 2 + 2];
                    let delta = [
                        if (qh_b[0] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                        if (qh_b[0] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                        if (qh_b[1] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                        if (qh_b[1] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl0 } else { dl1 };
                        let idx = (qs[ib * 4 + l] as usize) | (((qh_b[l / 2] as usize) << (8 - 4 * (l % 2))) & 0x700);
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8 {
                            out[y + j] = dl * ((grid[j] as i8 as f64) + delta[l]);
                        }
                        y += 8;
                    }
                }
            }
        }
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
            dequantize_row_f64(ty, raw, &mut out);
        }
        other => panic!("unsupported quant {other:?}"),
    }
    out
}

fn dot_f64_q8k(w: &[f64], y: &[BlockQ8K]) -> (f64, f64) {
    let mut acc = 0.0f64;
    let mut l1 = 0.0f64;
    for (bi, yb) in y.iter().enumerate() {
        let base = bi * QK_K;
        let mut s = 0.0f64;
        let mut s_abs = 0.0f64;
        for j in 0..QK_K {
            let p = w[base + j] * (yb.qs[j] as f64);
            s += p;
            s_abs += p.abs();
        }
        acc += s * (yb.d as f64);
        l1 += s_abs * (yb.d as f64).abs();
    }
    (acc, l1)
}

fn dot_f64_q8_1(w: &[f64], y: &[BlockQ8_1]) -> (f64, f64) {
    let mut acc = 0.0f64;
    let mut l1 = 0.0f64;
    for (bi, yb) in y.iter().enumerate() {
        let base = bi * QK8_1;
        let mut s = 0.0f64;
        let mut s_abs = 0.0f64;
        for j in 0..QK8_1 {
            let p = w[base + j] * (yb.qs[j] as f64);
            s += p;
            s_abs += p.abs();
        }
        acc += s * (yb.d as f64);
        l1 += s_abs * (yb.d as f64).abs();
    }
    (acc, l1)
}

fn run_all_16_quants_and_q8_act_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "all_16_quants_f64_and_q8_act";
    let mut rng = SimRng::new(seed ^ 0x4100_0001);
    let mut checks = 0u64;

    let mut q2_edge = [0u8; 18];
    q2_edge[0..2].copy_from_slice(&f32_to_f16(0.5f32).to_le_bytes());
    for i in 0..16 {
        q2_edge[2 + i] = [0x00u8, 0x55, 0xaa, 0xff][i % 4];
    }
    let mut q2_f32 = [0.0f32; QK2_0];
    let mut q2_f64 = [0.0f64; QK2_0];
    dequantize_row_f32_any(GgmlType::Q2_0, &q2_edge, &mut q2_f32);
    dequantize_row_f64(GgmlType::Q2_0, &q2_edge, &mut q2_f64);
    let exp_vals = [-0.5f64, 0.0, 0.5, 1.0];
    for b in 0..16 {
        let expected = exp_vals[b % 4];
        for k in 0..4 {
            let idx = b * 4 + k;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                idx as u64,
                "Q2_0 [T42] exact {-1,0,+1,+2}*d f32",
                q2_f32[idx] as f64,
                expected,
                1e-6,
                1e-6,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                idx as u64,
                "Q2_0 [T42] exact {-1,0,+1,+2}*d f64",
                q2_f64[idx],
                expected,
                1e-12,
                1e-12,
            )?;
        }
    }
    checks += 1;

    let all_16 = [
        GgmlType::Q2_0,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ1_M,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::F32,
    ];
    let k_cols = 256usize;
    let mut x_f32 = vec![0.0f32; k_cols];
    let mut x_f64 = vec![0.0f64; k_cols];
    for i in 0..k_cols {
        let v = rng.signed_f32(1.25);
        x_f32[i] = v;
        x_f64[i] = v as f64;
    }

    let mut q8k_avx = vec![BlockQ8K::default(); k_cols / QK_K];
    let mut q8k_sca = vec![BlockQ8K::default(); k_cols / QK_K];
    quantize_row_q8_k(&x_f32, &mut q8k_avx);
    quantize_row_q8_k_scalar(&x_f32, &mut q8k_sca);
    for (bi, (a, s)) in q8k_avx.iter().zip(q8k_sca.iter()).enumerate() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_k d avx512 vs scalar",
            a.d as f64,
            s.d as f64,
            1e-6,
            1e-5,
        )?;
        for j in 0..QK_K {
            let diff = (a.qs[j] as i32 - s.qs[j] as i32).abs();
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * QK_K + j) as u64,
                diff <= 1,
                "quantize_row_q8_k qs avx512 matches scalar within 1 tie LSB",
                || format!("bi={bi} j={j} avx={} sca={}", a.qs[j], s.qs[j]),
            )?;
        }
        for sb in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += a.qs[sb * 16 + ii] as i32;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * 16 + sb) as u64,
                a.bsums[sb] as i32 == sum,
                "quantize_row_q8_k bsums exact sum of qs",
                || format!("bsums={} sum={sum}", a.bsums[sb]),
            )?;
        }
    }
    checks += 1;

    let mut q8_1_avx = vec![BlockQ8_1::default(); k_cols / QK8_1];
    let mut q8_1_sca = vec![BlockQ8_1::default(); k_cols / QK8_1];
    quantize_row_q8_1(&x_f32, &mut q8_1_avx);
    quantize_row_q8_1_scalar(&x_f32, &mut q8_1_sca);
    for (bi, (a, s)) in q8_1_avx.iter().zip(q8_1_sca.iter()).enumerate() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_1 d avx512 vs scalar",
            a.d as f64,
            s.d as f64,
            1e-6,
            1e-5,
        )?;
        let mut sum_q = 0i32;
        for j in 0..QK8_1 {
            let diff = (a.qs[j] as i32 - s.qs[j] as i32).abs();
            check_invariant(
                SUITE,
                scenario,
                seed,
                (bi * QK8_1 + j) as u64,
                diff <= 1,
                "quantize_row_q8_1 qs avx512 matches scalar within 1 tie LSB",
                || format!("bi={bi} j={j} avx={} sca={}", a.qs[j], s.qs[j]),
            )?;
            sum_q += a.qs[j] as i32;
        }
        check_close_f64(
            SUITE,
            scenario,
            seed,
            bi as u64,
            "quantize_row_q8_1 hx == d * sum(qs)",
            a.hx as f64,
            (a.d as f64) * (sum_q as f64),
            1e-5,
            1e-5,
        )?;
    }
    checks += 1;

    let mut row_f32 = vec![0.0f32; k_cols];
    let mut row_f64 = vec![0.0f64; k_cols];
    for (ti, &ty) in all_16.iter().enumerate() {
        let sup = expert_quant_support(ty);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            sup.cpu_raw && sup.gpu_raw && (sup.stage1_q8k ^ sup.stage2_q8_1),
            "every supported Qwen4 quant partitions cleanly into stage1_q8k or stage2_q8_1",
            || format!("ty={ty:?} sup={sup:?}"),
        )?;

        let raw = make_quant_matrix(&mut rng, ty, 1, k_cols);
        let oracle = independent_dequant_f64(ty, &raw, k_cols);
        dequantize_row_f32_any(ty, &raw, &mut row_f32);
        dequantize_row_f64(ty, &raw, &mut row_f64);
        for c in 0..k_cols {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 10) | c) as u64,
                &format!("{ty:?} dequant_f32 vs independent f64 oracle"),
                row_f32[c] as f64,
                oracle[c],
                1e-5,
                1e-5,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 10) | c) as u64,
                &format!("{ty:?} dequant_f64 vs independent f64 oracle"),
                row_f64[c],
                oracle[c],
                1e-6,
                1e-6,
            )?;
        }

        let got_dot_f64 = dot_row_f64(ty, &raw, &x_f64);
        let exp_dot_f64: f64 = oracle.iter().zip(x_f64.iter()).map(|(&a, &b)| a * b).sum();
        check_close_f64(
            SUITE,
            scenario,
            seed,
            ti as u64,
            &format!("{ty:?} dot_row_f64 vs oracle"),
            got_dot_f64,
            exp_dot_f64,
            1e-5,
            1e-5,
        )?;

        if uses_q8_1_activation(ty) {
            let got_q8 = dot_row_q8_1_scalar(ty, &raw, &q8_1_avx) as f64;
            let (exp_q8, l1) = dot_f64_q8_1(&oracle, &q8_1_avx);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ti as u64,
                &format!("{ty:?} dot_row_q8_1_scalar vs f64-on-q8_1"),
                got_q8,
                exp_q8,
                1e-4 + 2e-6 * l1,
                1e-4,
            )?;
        } else {
            let got_q8 = dot_row_q8_k_scalar(ty, &raw, &q8k_avx) as f64;
            let (exp_q8, l1) = dot_f64_q8k(&oracle, &q8k_avx);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ti as u64,
                &format!("{ty:?} dot_row_q8_k_scalar vs f64-on-q8k"),
                got_q8,
                exp_q8,
                1e-4 + 2e-6 * l1,
                1e-4,
            )?;
        }
        checks += 1;
    }

    for &len in &[1usize, 15, 16, 31, 32, 64, 128] {
        let src: Vec<f32> = (0..len).map(|_| rng.signed_f32(2.0)).collect();
        let init: Vec<f32> = (0..len).map(|_| rng.signed_f32(2.0)).collect();
        let sc = rng.signed_f32(1.5);
        let mut dst_copy = vec![0.0f32; len];
        scale_copy_f32(&mut dst_copy, &src, sc);
        let mut dst_fma = init.clone();
        fmadd_scaled_f32(&mut dst_fma, &src, sc);
        for i in 0..len {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((len << 8) | i) as u64,
                "scale_copy_f32 vs f64",
                dst_copy[i] as f64,
                (src[i] as f64) * (sc as f64),
                1e-6,
                1e-6,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((len << 8) | i) as u64,
                "fmadd_scaled_f32 vs f64",
                dst_fma[i] as f64,
                (src[i] as f64) * (sc as f64) + (init[i] as f64),
                1e-5,
                1e-5,
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

fn run_r4_vs_raw_and_avx512_vs_scalar_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_vs_raw_avx512_vs_scalar_m1248";
    let mut rng = SimRng::new(seed ^ 0x4100_0002);
    let mut checks = 0u64;

    let expected_sizes = [
        (GgmlType::IQ1_M, 224usize),
        (GgmlType::IQ2_XXS, 264),
        (GgmlType::IQ2_XS, 296),
        (GgmlType::IQ2_S, 328),
        (GgmlType::IQ3_XXS, 408),
        (GgmlType::IQ3_S, 440),
        (GgmlType::IQ4_XS, 552),
        (GgmlType::IQ4_NL, 144),
        (GgmlType::Q2_0, 72),
    ];
    for (idx, &(ty, exp_sz)) in expected_sizes.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            idx as u64,
            r4_supported(ty) && r4_block_bytes(ty) == Some(exp_sz),
            "R4 block layout size matches exact packed ABI",
            || format!("ty={ty:?} got={:?} exp={exp_sz}", r4_block_bytes(ty)),
        )?;
    }
    for &ty in &[
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::F32,
    ] {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            !r4_supported(ty) && r4_block_bytes(ty).is_none(),
            "non-R4 quant returns r4_supported == false",
            || format!("ty={ty:?}"),
        )?;
    }
    checks += 1;

    let n_rows = 16usize;
    let k_512 = 512usize;
    let nb_512 = k_512 / QK_K;
    let q8k_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ];
    for (ti, &ty) in q8k_types.iter().enumerate() {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_512);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_512).expect("valid r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_512, &mut r4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            (r4.as_ptr() as usize) % 2 == 0,
            "R4 buffer alignment >= 2 bytes",
            || format!("ptr={:?}", r4.as_ptr()),
        )?;

        let rb = ty.nbytes(k_512).unwrap();
        let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_512))
            .collect();

        for &m in &[1usize, 2, 3, 4, 6, 8] {
            let mut y_packed = vec![BlockQ8K::default(); m * nb_512];
            for t in 0..m {
                let x: Vec<f32> = (0..k_512).map(|_| rng.signed_f32(1.0)).collect();
                quantize_row_q8_k(&x, &mut y_packed[t * nb_512..(t + 1) * nb_512]);
            }

            let mut out_r4_vnni = vec![0.0f32; m * n_rows];
            let mut out_r4_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];

            matmul_q8k_r4_packed_ptr(
                ty,
                r4.as_ptr(),
                k_512,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_r4_vnni.as_mut_ptr(),
                n_rows,
            );
            matmul_q8k_raw_packed_ptr(
                ty,
                &raw,
                k_512,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_raw.as_mut_ptr(),
                n_rows,
            );
            match ty {
                GgmlType::IQ1_M => matmul_iq1_m_r4_scalar(
                    r4.as_ptr() as *const BlockIq1MR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_XXS => matmul_iq2_xxs_r4_scalar(
                    r4.as_ptr() as *const BlockIq2XxsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_XS => matmul_iq2_xs_r4_scalar(
                    r4.as_ptr() as *const BlockIq2XsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ2_S => matmul_iq2_s_r4_scalar(
                    r4.as_ptr() as *const BlockIq2SR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ3_XXS => matmul_iq3_xxs_r4_scalar(
                    r4.as_ptr() as *const BlockIq3XxsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ3_S => matmul_iq3_s_r4_scalar(
                    r4.as_ptr() as *const BlockIq3SR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::IQ4_XS => matmul_iq4_xs_r4_scalar(
                    r4.as_ptr() as *const BlockIq4XsR4,
                    nb_512,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_sca.as_mut_ptr(),
                    n_rows,
                ),
                _ => unreachable!(),
            }

            if m == 1 {
                let mut out_m1_r4 = vec![0.0f32; n_rows];
                let mut out_m1_raw = vec![0.0f32; n_rows];
                matmul_q8k_r4_m1_slice(ty, r4.as_ptr(), k_512, 0, n_rows, &y_packed[..nb_512], &mut out_m1_r4);
                matmul_q8k_raw_m1_slice(ty, &raw, k_512, 0, n_rows, &y_packed[..nb_512], &mut out_m1_raw);
                for r in 0..n_rows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 8) | r) as u64,
                        out_m1_r4[r].to_bits() == out_r4_vnni[r].to_bits()
                            && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                        "M=1 slice API matches packed_ptr bit-exact",
                        || format!("{ty:?} r={r} m1_r4={} p_r4={}", out_m1_r4[r], out_r4_vnni[r]),
                    )?;
                }
            }

            for t in 0..m {
                let yb = &y_packed[t * nb_512..(t + 1) * nb_512];
                for r in 0..n_rows {
                    let idx = t * n_rows + r;
                    let (exp, l1) = dot_f64_q8k(&oracle_rows[r], yb);
                    let tol = 1e-4 + 2e-6 * l1;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs R4-scalar"),
                        out_r4_vnni[idx] as f64,
                        out_r4_sca[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs raw"),
                        out_r4_vnni[idx] as f64,
                        out_raw[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=512 M={m} R4-AVX512 vs f64 oracle"),
                        out_r4_vnni[idx] as f64,
                        exp,
                        tol,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    let q8_1_types = [GgmlType::IQ4_NL, GgmlType::Q2_0];
    for &k_cols in &[640usize, 512usize] {
        let nb_q8 = k_cols / QK8_1;
        for (ti, &ty) in q8_1_types.iter().enumerate() {
            let raw = make_quant_matrix(&mut rng, ty, n_rows, k_cols);
            let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).expect("valid q8_1 r4 bytes");
            let mut r4 = vec![0u8; r4_bytes];
            repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
            let rb = ty.nbytes(k_cols).unwrap();
            let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
                .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_cols))
                .collect();

            for &m in &[1usize, 2, 3, 4, 5, 8] {
                let mut y_packed = vec![BlockQ8_1::default(); m * nb_q8];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_1(&x, &mut y_packed[t * nb_q8..(t + 1) * nb_q8]);
                }

                let mut out_r4_vnni = vec![0.0f32; m * n_rows];
                let mut out_r4_sca = vec![0.0f32; m * n_rows];
                let mut out_raw = vec![0.0f32; m * n_rows];

                matmul_q8_1_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_r4_vnni.as_mut_ptr(),
                    n_rows,
                );
                matmul_q8_1_raw_packed_ptr(
                    ty,
                    &raw,
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_raw.as_mut_ptr(),
                    n_rows,
                );
                match ty {
                    GgmlType::IQ4_NL => matmul_iq4_nl_r4_scalar(
                        r4.as_ptr() as *const BlockIq4NlR4,
                        k_cols / (QK4_NL * 2),
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_r4_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                        r4.as_ptr() as *const BlockQ20R4,
                        k_cols / QK2_0,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_r4_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }

                if m == 1 {
                    let mut out_m1_r4 = vec![0.0f32; n_rows];
                    let mut out_m1_raw = vec![0.0f32; n_rows];
                    matmul_q8_1_r4_m1_slice(ty, r4.as_ptr(), k_cols, 0, n_rows, &y_packed[..nb_q8], &mut out_m1_r4);
                    matmul_q8_1_raw_m1_slice(ty, &raw, k_cols, 0, n_rows, &y_packed[..nb_q8], &mut out_m1_raw);
                    for r in 0..n_rows {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 8) | r) as u64,
                            out_m1_r4[r].to_bits() == out_r4_vnni[r].to_bits()
                                && out_m1_raw[r].to_bits() == out_raw[r].to_bits(),
                            "Q8_1 M=1 slice matches packed_ptr bit-exact",
                            || format!("{ty:?} k={k_cols} r={r}"),
                        )?;
                    }
                }

                for t in 0..m {
                    let yb = &y_packed[t * nb_q8..(t + 1) * nb_q8];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8_1(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs R4-scalar"),
                            out_r4_vnni[idx] as f64,
                            out_r4_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs raw"),
                            out_r4_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((k_cols << 10) | (ti << 8) | idx) as u64,
                            &format!("{ty:?} ff={k_cols} M={m} R4-AVX512 vs f64 oracle"),
                            out_r4_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                    }
                }
                checks += 1;
            }
        }
    }

    Ok(checks)
}

fn run_cpu_moe_mixed_quant_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "cpu_moe_mixed_same_gu_false_and_ff640_ff512";
    let mut rng = SimRng::new(seed ^ 0x4100_0003);
    let mut checks = 0u64;
    let pool = Qwen4CpuPool::global(4);

    let configs = [
        (512usize, 640usize, 4usize, 2usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0, false),
        (512, 640, 4, 2, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL, false),
        (512, 512, 4, 2, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S, true),
        (256, 512, 2, 2, GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0, false),
    ];

    for (ci, &(d, ff, n_exp, top_k, g_ty, u_ty, d_ty, exp_same_gu)) in configs.iter().enumerate() {
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let d_rb = d_ty.nbytes(ff).unwrap();
        let g_mat = ff * g_rb;
        let u_mat = ff * u_rb;
        let d_mat = d * d_rb;

        let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * d, ff);

        let mut moe_raw = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "new_synthetic_layer raw", e))?;
        let mut moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            top_k,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, ci as u64, "new_synthetic_layer r4", e))?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            moe_r4.dispatch.layers[0].same_gu == exp_same_gu,
            "LayerMoERef::same_gu matches gate_ty == up_ty",
            || format!("ci={ci} got={} exp={exp_same_gu}", moe_r4.dispatch.layers[0].same_gu),
        )?;
        moe_r4.dispatch.finish_bg(pool);

        for &m in &[1usize, 2, 3, 4, 6, 8] {
            let x: Vec<f32> = (0..m * d).map(|_| rng.signed_f32(0.5)).collect();
            let mut jobs: Vec<(usize, usize, f32)> = Vec::with_capacity(m * top_k);
            for t in 0..m {
                let e0 = (t + ci) % n_exp;
                let e1 = (e0 + 1) % n_exp;
                jobs.push((t, e0, 0.625f32));
                jobs.push((t, e1, 0.375f32));
            }

            let mut out_raw = vec![0.0f32; m * d];
            let mut out_r4 = vec![0.0f32; m * d];
            moe_raw.dispatch.eval_layer_batch(pool, 0, &x, m, &jobs, &mut out_raw);
            moe_r4.dispatch.eval_layer_batch(pool, 0, &x, m, &jobs, &mut out_r4);

            let mut tok_ties: Vec<Option<Vec<(usize, Vec<(usize, f64)>)>>> = vec![None; m];
            let down_q8_1 = uses_q8_1_activation(d_ty);
            for t in 0..m {
                for r in 0..d {
                    let i = t * d + r;
                    let got = out_r4[i] as f64;
                    let exp = out_raw[i] as f64;
                    if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 5e-3 + 2e-3 * exp.abs() {
                        continue;
                    }
                    if tok_ties[t].is_none() {
                        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                        quantize_row_q8_k(&x[t * d..(t + 1) * d], &mut x_q8);
                        let mut per_exp = Vec::new();
                        let mut mid_f32 = vec![0.0f32; ff];
                        for &(jt, eid, wt) in &jobs {
                            if jt != t {
                                continue;
                            }
                            let g_exp = &g_buf[eid * g_mat..(eid + 1) * g_mat];
                            let u_exp = &u_buf[eid * u_mat..(eid + 1) * u_mat];
                            for k in 0..ff {
                                let gv = dot_row_q8_k_scalar(g_ty, &g_exp[k * g_rb..(k + 1) * g_rb], &x_q8);
                                let uv = dot_row_q8_k_scalar(u_ty, &u_exp[k * u_rb..(k + 1) * u_rb], &x_q8);
                                mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                            }
                            let mut ties = Vec::new();
                            if down_q8_1 {
                                let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                                quantize_row_q8_1(&mid_f32, &mut mid_q8);
                                for k in 0..ff {
                                    let bd = mid_q8[k / QK8_1].d as f64;
                                    if bd > 0.0 {
                                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                        if (frac - 0.5).abs() < 2e-2 {
                                            ties.push((k, (wt as f64).abs() * bd));
                                        }
                                    }
                                }
                            } else {
                                let mut mid_q8 = vec![BlockQ8K::default(); ff / QK_K];
                                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                                for k in 0..ff {
                                    let bd = mid_q8[k / QK_K].d as f64;
                                    if bd != 0.0 {
                                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                        if (frac - 0.5).abs() < 2e-2 {
                                            ties.push((k, (wt as f64).abs() * bd.abs()));
                                        }
                                    }
                                }
                            }
                            if !ties.is_empty() {
                                per_exp.push((eid, ties));
                            }
                        }
                        tok_ties[t] = Some(per_exp);
                    }
                    let mut tie_slack = 0.0f64;
                    if let Some(ref per_exp) = tok_ties[t] {
                        for (eid, ties) in per_exp {
                            let d_exp = &d_buf[*eid * d_mat..(*eid + 1) * d_mat];
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            for &(k, scale_wt) in ties {
                                tie_slack += scale_wt * dw[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 14) | (m << 10) | i) as u64,
                        &format!("MoE cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) M={m} R4 vs raw"),
                        got,
                        exp,
                        5e-3 + tie_slack,
                        2e-3,
                    )?;
                }
            }

            if m == 1 {
                let dec_jobs: Vec<(usize, f32)> = jobs.iter().map(|&(_, e, w)| (e, w)).collect();
                let mut out_dec = vec![0.0f32; d];
                moe_r4.dispatch.eval_layer_decode(pool, 0, &x, &dec_jobs, &mut out_dec);
                for i in 0..d {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 10) | i) as u64,
                        &format!("MoE cfg{ci} eval_layer_decode vs eval_layer_batch(M=1)"),
                        out_dec[i] as f64,
                        out_r4[i] as f64,
                        1e-4,
                        1e-4,
                    )?;
                }

                let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                quantize_row_q8_k(&x, &mut x_q8);
                let mut oracle_out = vec![0.0f64; d];
                let mut tie_slack = vec![0.0f64; d];
                let down_q8_1 = uses_q8_1_activation(d_ty);

                for &(eid, wt) in &dec_jobs {
                    let g_exp = &g_buf[eid * g_mat..(eid + 1) * g_mat];
                    let u_exp = &u_buf[eid * u_mat..(eid + 1) * u_mat];
                    let d_exp = &d_buf[eid * d_mat..(eid + 1) * d_mat];
                    let mut mid_f32 = vec![0.0f32; ff];
                    for r in 0..ff {
                        let gw = independent_dequant_f64(g_ty, &g_exp[r * g_rb..(r + 1) * g_rb], d);
                        let uw = independent_dequant_f64(u_ty, &u_exp[r * u_rb..(r + 1) * u_rb], d);
                        let (gv, _) = dot_f64_q8k(&gw, &x_q8);
                        let (uv, _) = dot_f64_q8k(&uw, &x_q8);
                        mid_f32[r] = (silu_f64(gv) * uv) as f32;
                    }
                    if down_q8_1 {
                        let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                        quantize_row_q8_1(&mid_f32, &mut mid_q8);
                        for r in 0..d {
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            let (dv, dl1) = dot_f64_q8_1(&dw, &mid_q8);
                            oracle_out[r] += (wt as f64) * dv;
                            tie_slack[r] += (wt as f64) * 2e-6 * dl1;
                            for k in 0..ff {
                                let bd = mid_q8[k / QK8_1].d as f64;
                                if bd > 0.0 {
                                    let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                    if (frac - 0.5).abs() < 2e-2 {
                                        tie_slack[r] += (wt as f64) * bd * dw[k].abs();
                                    }
                                }
                            }
                        }
                    } else {
                        let mut mid_q8 = vec![BlockQ8K::default(); ff / QK_K];
                        quantize_row_q8_k(&mid_f32, &mut mid_q8);
                        for r in 0..d {
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            let (dv, dl1) = dot_f64_q8k(&dw, &mid_q8);
                            oracle_out[r] += (wt as f64) * dv;
                            tie_slack[r] += (wt as f64) * 2e-6 * dl1;
                            for k in 0..ff {
                                let bd = mid_q8[k / QK_K].d as f64;
                                if bd != 0.0 {
                                    let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                    if (frac - 0.5).abs() < 2e-2 {
                                        tie_slack[r] += (wt as f64) * bd.abs() * dw[k].abs();
                                    }
                                }
                            }
                        }
                    }
                }

                for r in 0..d {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 10) | r) as u64,
                        &format!("MoE cfg{ci} M=1 R4 vs independent f64 oracle"),
                        out_dec[r] as f64,
                        oracle_out[r],
                        5e-3 + tie_slack[r],
                        5e-3,
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

fn rand_f64_vec(rng: &mut SimRng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| (rng.next_f64() * 2.0 - 1.0) * scale).collect()
}

fn run_hc_split_vs_fused_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "hc_split_eq_fused_and_combine";
    let mut rng = SimRng::new(seed ^ 0x4100_0004);
    let d = 32usize;
    let hc = 4usize;
    let hc_lr = 16usize;
    let hc_dim = d * hc;
    let eps = 1e-6f64;

    let res_hc = rand_f64_vec(&mut rng, hc_dim, 1.0);
    let w_norm: Vec<f64> = (0..hc_dim).map(|_| 0.8 + rng.next_f64() * 0.4).collect();
    let w_down = rand_f64_vec(&mut rng, hc_lr * hc_dim, 0.25);
    let w_inject = rand_f64_vec(&mut rng, hc * hc_dim, 0.25);
    let mut w_down_inject = Vec::with_capacity((hc_lr + hc) * hc_dim);
    w_down_inject.extend_from_slice(&w_down);
    w_down_inject.extend_from_slice(&w_inject);
    let w_up = rand_f64_vec(&mut rng, hc_dim * hc_lr, 0.25);

    let (m_split, inj_split_opt) =
        hc_mix_split_f64(&res_hc, &w_norm, &w_down, &w_up, Some(&w_inject), d, hc, hc_lr, eps);
    let inj_split = inj_split_opt.expect("inject present");
    let (m_fused, inj_fused) =
        hc_mix_fused_f64(&res_hc, &w_norm, &w_down_inject, &w_up, d, hc, hc_lr, eps);

    for i in 0..d {
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            m_split[i].to_bits() == m_fused[i].to_bits(),
            "HC split mixed == HC fused mixed bit-exact (0.0 diff)",
            || format!("i={i} split={} fused={}", m_split[i], m_fused[i]),
        )?;
    }
    for c in 0..hc {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (d + c) as u64,
            inj_split[c].to_bits() == inj_fused[c].to_bits(),
            "HC split inject == HC fused inject bit-exact (0.0 diff)",
            || format!("c={c} split={} fused={}", inj_split[c], inj_fused[c]),
        )?;
    }

    let block_out = rand_f64_vec(&mut rng, d, 0.8);
    let combined = hc_combine_f64(&res_hc, &block_out, &inj_fused, d, hc);
    for c in 0..hc {
        let w = 2.0 / (1.0 + (-inj_fused[c]).exp());
        for i in 0..d {
            let exp = res_hc[c * d + i] + w * block_out[i];
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (c * d + i) as u64,
                "hc_combine_f64 uses 2*sigmoid(inject)",
                combined[c * d + i],
                exp,
                1e-13,
                1e-13,
            )?;
        }
    }

    Ok(3)
}

fn run_gdn_step_vs_chunked_wy_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "gdn_step_vs_chunked_wy_cs64_sigmoid_cyclic";
    let mut rng = SimRng::new(seed ^ 0x4100_0005);
    let mut checks = 0u64;

    let d = 16usize;
    let s_dim = 8usize;
    let h_k = 2usize;
    let h_v = 6usize;
    let conv_k = 4usize;
    let conv_ch = (2 * h_k + h_v) * s_dim;
    let val_dim = h_v * s_dim;

    let weights = OracleGdnWeights {
        d,
        s_dim,
        h_k,
        h_v,
        conv_k,
        w_qkv: rand_f64_vec(&mut rng, conv_ch * d, 0.2),
        w_gate: rand_f64_vec(&mut rng, val_dim * d, 0.25),
        w_beta: rand_f64_vec(&mut rng, h_v * d, 0.25),
        w_alpha: rand_f64_vec(&mut rng, h_v * d, 0.2),
        ssm_conv1d: rand_f64_vec(&mut rng, conv_ch * conv_k, 0.3),
        ssm_dt_bias: rand_f64_vec(&mut rng, h_v, 0.3),
        ssm_a: (0..h_v).map(|_| -(0.15 + rng.next_f64() * 0.45)).collect(),
        ssm_norm: (0..s_dim).map(|_| 0.8 + rng.next_f64() * 0.4).collect(),
        ssm_out: rand_f64_vec(&mut rng, d * val_dim, 0.2),
        eps: 1e-6,
    };

    let n_tokens = 150usize;
    let x_seq = rand_f64_vec(&mut rng, n_tokens * d, 0.6);

    let mut st_step = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let mut out_step = Vec::with_capacity(n_tokens * d);
    for t in 0..n_tokens {
        let y = gdn_step_f64(&weights, &mut st_step, &x_seq[t * d..(t + 1) * d]);
        out_step.extend_from_slice(&y);
    }

    let mut st_wy = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let out_wy = gdn_chunked_wy_f64(&weights, &mut st_wy, &x_seq, n_tokens, 64);

    for i in 0..out_step.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 output",
            out_wy[i],
            out_step[i],
            1e-11,
            1e-11,
        )?;
    }
    for i in 0..st_step.s_mat.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 final S matrix",
            st_wy.s_mat[i],
            st_step.s_mat[i],
            1e-11,
            1e-11,
        )?;
    }
    for i in 0..st_step.conv_buf.len() {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "GDN step vs chunked WY CS=64 final conv_buf",
            st_wy.conv_buf[i],
            st_step.conv_buf[i],
            1e-13,
            1e-13,
        )?;
    }
    checks += 3;

    let mut w_sig = weights.clone();
    w_sig.w_qkv.fill(0.0);
    for ch in 0..conv_ch {
        w_sig.w_qkv[ch * d] = 1.0;
        w_sig.ssm_conv1d[ch * conv_k + (conv_k - 1)] = 1.0;
    }
    w_sig.w_gate.fill(0.0);
    for r in 0..val_dim {
        w_sig.w_gate[r * d] = -4.0;
    }
    w_sig.ssm_norm.fill(1.0);
    w_sig.ssm_out.fill(0.0);
    for c in 0..val_dim {
        w_sig.ssm_out[c] = 1.0;
    }
    let mut x_pos = vec![0.0f64; d];
    x_pos[0] = 1.0;
    let mut st_sig = OracleGdnState::new(s_dim, h_k, h_v, conv_k);
    let y_sig = gdn_step_f64(&w_sig, &mut st_sig, &x_pos);
    check_invariant(
        SUITE,
        scenario,
        seed,
        999,
        y_sig[0] > 0.0,
        "GDN gate uses positive sigmoid(z) (NOT negative silu(z)) when z = -4.0",
        || format!("y_sig[0]={}", y_sig[0]),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_qsa_imrope_1m_and_indexer_diff(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "qsa_imrope_1m_q8kv_indexer_tail";
    let mut rng = SimRng::new(seed ^ 0x4100_0006);
    let mut checks = 0u64;

    let head_dim = 256usize;
    let n_rot = 64usize;
    let pos = 1_048_576usize;
    let freq_base = 10_000_000.0f64;

    let orig = rand_f64_vec(&mut rng, head_dim, 1.5);
    let mut got = orig.clone();
    imrope_fp64_inplace(&mut got, n_rot, pos, freq_base);

    let half = n_rot / 2;
    let mut norm_in = 0.0f64;
    let mut norm_out = 0.0f64;
    for i in 0..head_dim {
        norm_in += orig[i] * orig[i];
        norm_out += got[i] * got[i];
    }
    check_close_f64(
        SUITE,
        scenario,
        seed,
        0,
        "IMRoPE @ 1,048,576 preserves L2 norm",
        norm_out.sqrt(),
        norm_in.sqrt(),
        1e-12,
        1e-12,
    )?;

    for i in n_rot..head_dim {
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            got[i].to_bits() == orig[i].to_bits(),
            "IMRoPE leaves 75% NoPE dims 64..256 bit-exact untouched",
            || format!("dim={i} got={} orig={}", got[i], orig[i]),
        )?;
    }

    for i in 0..half {
        let inv_f = freq_base.powf(-(2.0 * (i as f64)) / (n_rot as f64));
        let ang = ((pos as f64) * inv_f).rem_euclid(TAU);
        let (s, c) = ang.sin_cos();
        let exp0 = orig[i] * c - orig[i + half] * s;
        let exp1 = orig[i] * s + orig[i + half] * c;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "IMRoPE @ 1M NeoX half-split low lane",
            got[i],
            exp0,
            1e-13,
            1e-13,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            (half + i) as u64,
            "IMRoPE @ 1M NeoX half-split high lane",
            got[i + half],
            exp1,
            1e-13,
            1e-13,
        )?;
    }
    checks += 2;

    let v_sample = rand_f64_vec(&mut rng, head_dim, 2.0);
    let (qs, sc) = quantize_q8_f64(&v_sample);
    let deq = dequantize_q8_f64(&qs, sc);
    let amax = v_sample.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let q_bound = (amax / 127.0) * 0.5001 + 1e-12;
    for i in 0..head_dim {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            i as u64,
            "Q8 KV roundtrip error <= 0.5 LSB",
            deq[i],
            v_sample[i],
            q_bound,
            0.0,
        )?;
    }
    checks += 1;

    if is_heavy {
        let d = 16usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 16usize;
        let nr = 8usize;
        let idx_h = 2usize;
        let idx_dim = 8usize;
        let r = 4usize;
        let top_k = 8usize;

        let qw = OracleQsaWeights {
            d,
            n_head,
            n_head_kv,
            head_dim: hd,
            n_rot: nr,
            rope_freq_base: 10_000_000.0,
            idx_n_head: idx_h,
            idx_dim,
            compress_ratio: r,
            idx_top_k: top_k,
            eps: 1e-6,
            w_q: rand_f64_vec(&mut rng, n_head * hd * 2 * d, 0.2),
            w_k: rand_f64_vec(&mut rng, n_head_kv * hd * d, 0.2),
            w_v: rand_f64_vec(&mut rng, n_head_kv * hd * d, 0.2),
            w_o: rand_f64_vec(&mut rng, d * n_head * hd, 0.2),
            q_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            k_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_q_proj: rand_f64_vec(&mut rng, idx_h * idx_dim * d, 0.25),
            idx_k_proj: rand_f64_vec(&mut rng, idx_dim * d, 0.25),
            idx_q_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_k_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        };

        let mut cache_f64 = OracleQsaCache::new(false);
        let mut cache_q8 = OracleQsaCache::new(true);
        let seq_len = 22usize;
        let mut last_f64 = Vec::new();
        let mut last_q8 = Vec::new();
        for pos_i in 0..seq_len {
            let x = rand_f64_vec(&mut rng, d, 0.7);
            last_f64 = qsa_step_f64(&qw, &mut cache_f64, &x, pos_i);
            last_q8 = qsa_step_f64(&qw, &mut cache_q8, &x, pos_i);
        }
        for i in 0..d {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                i as u64,
                "QSA Q8 KV vs FP64 KV over sparse r=4 indexer (n_kv=22 > top_k+r-1=11)",
                last_q8[i],
                last_f64[i],
                2e-2,
                5e-2,
            )?;
        }

        let mut tail_cache = cache_f64.clone();
        for c in 20..22 {
            for elem in tail_cache.v_cache[c].iter_mut() {
                *elem += 100.0;
            }
        }
        let x_probe = rand_f64_vec(&mut rng, d, 0.7);
        let mut c_base = cache_f64.clone();
        let y_base = qsa_step_f64(&qw, &mut c_base, &x_probe, seq_len);
        let y_tail = qsa_step_f64(&qw, &mut tail_cache, &x_probe, seq_len);
        let tail_delta: f64 = y_base
            .iter()
            .zip(y_tail.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100,
            tail_delta > 1e-2,
            "QSA r=4 indexer (+1e9 local tail) forces incomplete tail tokens into active set",
            || format!("tail_delta={tail_delta:.6e}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn independent_ple_hash_row(
    cfg: &PleHashConfig,
    tokens: &[i32],
    pos: usize,
) -> Vec<u32> {
    let eos = cfg.eos_token_id as u64;
    let eos_i32 = cfg.eos_token_id as i32;
    let mut ctx = vec![eos; cfg.ngram_size];
    ctx[0] = if tokens[pos] < 0 { eos } else { tokens[pos] as u64 };
    for s in 1..cfg.ngram_size {
        if pos < s {
            break;
        }
        let prev = tokens[pos - s];
        if prev < 0 || prev == eos_i32 {
            break;
        }
        ctx[s] = prev as u64;
    }
    let mut out = vec![0u32; cfg.n_heads];
    let mut rolling = ctx[0].wrapping_mul(cfg.multipliers[0]);
    for o in 1..cfg.ngram_size {
        rolling ^= ctx[o].wrapping_mul(cfg.multipliers[o]);
        for h in 0..cfg.heads_per_ngram {
            let col = (o - 1) * cfg.heads_per_ngram + h;
            let b = (rolling % (cfg.head_vocab_sizes[col] as u64)) as u32;
            out[col] = b + cfg.head_offsets[col];
        }
    }
    out
}

fn run_ple_3gram_table_and_dilated_conv_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ple_3gram_eos248044_table_dilated_conv";
    let mut rng = SimRng::new(seed ^ 0x4100_0007);
    let mut checks = 0u64;

    let head_vocab = 64u32;
    let pcfg = PleHashConfig {
        ngram_size: 3,
        heads_per_ngram: 2,
        n_heads: 4,
        head_dim: 32,
        eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
        image_token_id: 248_056,
        multipliers: DEFAULT_PLE_MULTIPLIERS.to_vec(),
        head_offsets: vec![0, head_vocab, 2 * head_vocab, 3 * head_vocab],
        head_vocab_sizes: vec![head_vocab; 4],
    };

    let eos = DEFAULT_PLE_EOS_TOKEN_ID as i32;
    let tokens = vec![
        101,
        202,
        303,
        eos,
        555,
        666,
        777,
        rng.range_i32(1, 240_000),
        rng.range_i32(1, 240_000),
    ];
    let mut got_seq = vec![0u32; tokens.len() * pcfg.n_heads];
    ple_hash_sequence(&pcfg, &tokens, 0, &mut got_seq);

    for pos in 0..tokens.len() {
        let exp = independent_ple_hash_row(&pcfg, &tokens, pos);
        for h in 0..pcfg.n_heads {
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((pos << 4) | h) as u64,
                got_seq[pos * pcfg.n_heads + h] == exp[h],
                "ple_hash_sequence matches independent 3-gram XOR oracle",
                || format!("pos={pos} h={h} got={} exp={}", got_seq[pos * pcfg.n_heads + h], exp[h]),
            )?;
        }
    }

    let fresh = vec![555i32, 666, 777];
    let mut got_fresh = vec![0u32; fresh.len() * pcfg.n_heads];
    ple_hash_sequence(&pcfg, &fresh, 0, &mut got_fresh);
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        got_seq[4 * pcfg.n_heads..7 * pcfg.n_heads] == got_fresh[..],
        "EOS=248044 resets PLE 3-gram window identically to fresh sequence",
        || format!("post_eos={:?} fresh={:?}", &got_seq[4 * pcfg.n_heads..7 * pcfg.n_heads], got_fresh),
    )?;

    let hists: Vec<&[i32]> = (1..=tokens.len()).map(|end| &tokens[..end]).collect();
    let mut got_hist = vec![0u32; tokens.len() * pcfg.n_heads];
    ple_hash_histories(&pcfg, &hists, &mut got_hist);
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        got_hist == got_seq,
        "ple_hash_histories == ple_hash_sequence bit-exact",
        || "ple_hash_histories diverged from ple_hash_sequence".to_string(),
    )?;
    checks += 3;

    let n_rows = (4 * head_vocab) as usize;
    let hd = pcfg.head_dim;
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::BF16, GgmlType::Q8_0, GgmlType::F16, GgmlType::F32]
        .iter()
        .enumerate()
    {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, hd);
        let rb = ty.nbytes(hd).unwrap();
        let tbl = PleTable::from_owned(ty, hd, raw.clone())
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "PleTable::from_owned", e.to_string()))?;
        let sample_ids = &got_seq[..8];
        let mut out_f32 = vec![0.0f32; sample_ids.len() * hd];
        tbl.gather_f32(sample_ids, &mut out_f32, None)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, ti as u64, "PleTable::gather_f32", e.to_string()))?;
        for (ri, &rid) in sample_ids.iter().enumerate() {
            let r_u = rid as usize;
            let exp = independent_dequant_f64(ty, &raw[r_u * rb..(r_u + 1) * rb], hd);
            for c in 0..hd {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((ti << 10) | (ri << 6) | c) as u64,
                    &format!("PleTable {ty:?} gather_f32 vs f64 oracle"),
                    out_f32[ri * hd + c] as f64,
                    exp[c],
                    1e-5,
                    1e-5,
                )?;
            }
        }
        checks += 1;
    }

    let hc_dim = 16usize;
    let conv_k = 4usize;
    let dil = 3usize;
    let n_steps = 16usize;
    let w_conv: Vec<f32> = (0..hc_dim * conv_k).map(|_| rng.signed_f32(0.5)).collect();
    let seq_in: Vec<f32> = (0..n_steps * hc_dim).map(|_| rng.signed_f32(1.0)).collect();

    let mut st = PleConvState::new(hc_dim, conv_k, dil);
    check_invariant(
        SUITE,
        scenario,
        seed,
        200,
        st.history_len == 9,
        "dilated conv1d (k=4, dil=3) has history_len == 9",
        || format!("history_len={}", st.history_len),
    )?;
    let mut got_conv = vec![0.0f32; n_steps * hc_dim];
    st.forward_sequence(&seq_in, n_steps, &w_conv, &mut got_conv);

    for t in 0..n_steps {
        for ch in 0..hc_dim {
            let mut acc = 0.0f64;
            for k in 0..conv_k {
                let lag = (conv_k - 1 - k) * dil;
                let xv = if t >= lag {
                    seq_in[(t - lag) * hc_dim + ch] as f64
                } else {
                    0.0
                };
                acc += (w_conv[ch * conv_k + k] as f64) * xv;
            }
            let exp = silu_f64(acc);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((t << 6) | ch) as u64,
                "PleConvState dilated conv1d (k=4, dil=3) + SiLU vs f64 oracle",
                got_conv[t * hc_dim + ch] as f64,
                exp,
                1e-5,
                1e-5,
            )?;
        }
    }
    checks += 1;

    Ok(checks)
}

fn build_mini_layer(
    rng: &mut SimRng,
    d: usize,
    hc: usize,
    hc_lr: usize,
    is_gdn: bool,
    with_ple: Option<PleHashConfig>,
    ple_table: Option<Vec<f64>>,
) -> OracleLayerWeights {
    let hc_dim = d * hc;
    let s_dim = 4usize;
    let h_k = 2usize;
    let h_v = 4usize;
    let conv_k = 4usize;
    let conv_ch = (2 * h_k + h_v) * s_dim;
    let val_dim = h_v * s_dim;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let hd = 8usize;
    let idx_h = 2usize;
    let idx_dim = 4usize;
    let ff = 8usize;
    let n_exp = 4usize;
    let top_k = 2usize;

    let mixer = if is_gdn {
        OracleMixerWeights::Gdn(OracleGdnWeights {
            d,
            s_dim,
            h_k,
            h_v,
            conv_k,
            w_qkv: rand_f64_vec(rng, conv_ch * d, 0.2),
            w_gate: rand_f64_vec(rng, val_dim * d, 0.2),
            w_beta: rand_f64_vec(rng, h_v * d, 0.2),
            w_alpha: rand_f64_vec(rng, h_v * d, 0.2),
            ssm_conv1d: rand_f64_vec(rng, conv_ch * conv_k, 0.2),
            ssm_dt_bias: rand_f64_vec(rng, h_v, 0.2),
            ssm_a: (0..h_v).map(|_| -(0.2 + rng.next_f64() * 0.3)).collect(),
            ssm_norm: (0..s_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            ssm_out: rand_f64_vec(rng, d * val_dim, 0.2),
            eps: 1e-6,
        })
    } else {
        OracleMixerWeights::Qsa(OracleQsaWeights {
            d,
            n_head,
            n_head_kv,
            head_dim: hd,
            n_rot: 4,
            rope_freq_base: 10_000_000.0,
            idx_n_head: idx_h,
            idx_dim,
            compress_ratio: 4,
            idx_top_k: 8,
            eps: 1e-6,
            w_q: rand_f64_vec(rng, n_head * hd * 2 * d, 0.2),
            w_k: rand_f64_vec(rng, n_head_kv * hd * d, 0.2),
            w_v: rand_f64_vec(rng, n_head_kv * hd * d, 0.2),
            w_o: rand_f64_vec(rng, d * n_head * hd, 0.2),
            q_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            k_norm: (0..hd).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_q_proj: rand_f64_vec(rng, idx_h * idx_dim * d, 0.2),
            idx_k_proj: rand_f64_vec(rng, idx_dim * d, 0.2),
            idx_q_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            idx_k_norm: (0..idx_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        })
    };

    let ple = with_ple.map(|hash| OraclePleWeights {
        d,
        hc,
        conv_k: 4,
        dilation: 3,
        eps: 1e-6,
        hash,
        table: ple_table.unwrap(),
        ple_key: rand_f64_vec(rng, hc_dim * d, 0.2),
        ple_value: rand_f64_vec(rng, d * d, 0.2),
        ple_norm_key: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        ple_norm_query: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        ple_norm_conv: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        ple_conv1d: rand_f64_vec(rng, hc_dim * 4, 0.2),
    });

    OracleLayerWeights {
        hc_attn_norm: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        hc_attn_down: rand_f64_vec(rng, hc_lr * hc_dim, 0.2),
        hc_attn_up: rand_f64_vec(rng, hc_dim * hc_lr, 0.2),
        hc_attn_inject: rand_f64_vec(rng, hc * hc_dim, 0.2),
        hc_ffn_norm: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        hc_ffn_down: rand_f64_vec(rng, hc_lr * hc_dim, 0.2),
        hc_ffn_up: rand_f64_vec(rng, hc_dim * hc_lr, 0.2),
        hc_ffn_inject: rand_f64_vec(rng, hc * hc_dim, 0.2),
        ple,
        mixer,
        moe: OracleMoeWeights {
            d,
            ff,
            ff_shexp: ff,
            n_expert: n_exp,
            top_k,
            w_router: rand_f64_vec(rng, n_exp * d, 0.2),
            w_gate: (0..n_exp).map(|_| rand_f64_vec(rng, ff * d, 0.2)).collect(),
            w_up: (0..n_exp).map(|_| rand_f64_vec(rng, ff * d, 0.2)).collect(),
            w_down: (0..n_exp).map(|_| rand_f64_vec(rng, d * ff, 0.2)).collect(),
            w_shexp_gate_inp: rand_f64_vec(rng, d, 0.2),
            w_shexp_gate: rand_f64_vec(rng, ff * d, 0.2),
            w_shexp_up: rand_f64_vec(rng, ff * d, 0.2),
            w_shexp_down: rand_f64_vec(rng, d * ff, 0.2),
        },
    }
}

pub(crate) fn build_mini_qwen4_model(rng: &mut SimRng) -> MiniQwen4Model {
    let d = 8usize;
    let vocab = 32usize;
    let hc = 4usize;
    let hc_lr = 4usize;
    let hc_dim = d * hc;
    let pcfg = PleHashConfig {
        ngram_size: 3,
        heads_per_ngram: 2,
        n_heads: 4,
        head_dim: 2,
        eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
        image_token_id: 248_056,
        multipliers: DEFAULT_PLE_MULTIPLIERS.to_vec(),
        head_offsets: vec![0, 16, 32, 48],
        head_vocab_sizes: vec![16; 4],
    };
    let ple_table = rand_f64_vec(rng, 64 * 2, 0.3);

    let l0 = build_mini_layer(rng, d, hc, hc_lr, true, Some(pcfg), Some(ple_table));
    let l1 = build_mini_layer(rng, d, hc, hc_lr, true, None, None);
    let l2 = build_mini_layer(rng, d, hc, hc_lr, true, None, None);
    let l3 = build_mini_layer(rng, d, hc, hc_lr, false, None, None);
    let mtp_blk = build_mini_layer(rng, d, hc, hc_lr, false, None, None);

    MiniQwen4Model {
        d,
        vocab,
        hc,
        hc_lr,
        eps: 1e-6,
        tok_embd: rand_f64_vec(rng, vocab * d, 0.4),
        layers: vec![l0, l1, l2, l3],
        output_hc_norm: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
        output_hc_down: rand_f64_vec(rng, hc_lr * hc_dim, 0.2),
        output_hc_up: rand_f64_vec(rng, hc_dim * hc_lr, 0.2),
        output: rand_f64_vec(rng, vocab * d, 0.25),
        mtp: Some(OracleMtpWeights {
            enorm: (0..d).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            hnorm: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            eh_proj: rand_f64_vec(rng, d * 2 * d, 0.2),
            hc_head_norm: (0..hc_dim).map(|_| 0.9 + rng.next_f64() * 0.2).collect(),
            hc_head_down: rand_f64_vec(rng, hc_lr * hc_dim, 0.2),
            hc_head_up: rand_f64_vec(rng, hc_dim * hc_lr, 0.2),
            block: mtp_blk,
        }),
    }
}

fn run_output_hc_and_mtp_oracle_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "output_hc_and_mtp_blk40_end_to_end";
    let mut rng = SimRng::new(seed ^ 0x4100_0008);
    let mut checks = 0u64;

    let model = build_mini_qwen4_model(&mut rng);
    let mut st = MiniQwen4State::new(&model, false);
    let prompt = [1i32, 7, 13, 4, 19, 2];

    let mut last_out = None;
    for (ti, &tok) in prompt.iter().enumerate() {
        let step = model.forward_token(&mut st, tok);
        let (final_h, inj) = hc_mix_split_f64(
            &step.pre_output_hc,
            &model.output_hc_norm,
            &model.output_hc_down,
            &model.output_hc_up,
            None,
            model.d,
            model.hc,
            model.hc_lr,
            model.eps,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            ti as u64,
            inj.is_none(),
            "output_hc has no inject projection and no separate output_norm",
            || "unexpected inject on output_hc".to_string(),
        )?;
        let exp_logits = matvec_f64(&model.output, &final_h, model.vocab, model.d);
        for v in 0..model.vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((ti << 6) | v) as u64,
                "output_hc logits match independent head projection",
                step.logits[v],
                exp_logits[v],
                1e-12,
                1e-12,
            )?;
        }
        last_out = Some(step);
        checks += 1;
    }

    let trunk_step = last_out.unwrap();
    let mut cur_h = trunk_step.pre_output_hc;
    let mut cur_tok = trunk_step
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    let mtp = model.mtp.as_ref().unwrap();

    for step_idx in 0..3usize {
        let pos = prompt.len() - 1 + step_idx;
        let mtp_out = model.forward_mtp_step(&mut st, &cur_h, cur_tok, pos);
        let (head_h, _) = hc_mix_split_f64(
            &mtp_out.pre_output_hc,
            &mtp.hc_head_norm,
            &mtp.hc_head_down,
            &mtp.hc_head_up,
            None,
            model.d,
            model.hc,
            model.hc_lr,
            model.eps,
        );
        let exp_logits = matvec_f64(&model.output, &head_h, model.vocab, model.d);
        for v in 0..model.vocab {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                ((step_idx << 6) | v) as u64,
                "MTP blk.40 hc_head + shared output matches independent projection",
                mtp_out.logits[v],
                exp_logits[v],
                1e-12,
                1e-12,
            )?;
        }

        let h_n = rms_norm_f64(&cur_h, &mtp.hnorm, model.eps);
        let e_n = rms_norm_f64(
            &model.tok_embd[(cur_tok as usize) * model.d..(cur_tok as usize + 1) * model.d],
            &mtp.enorm,
            model.eps,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            (500 + step_idx) as u64,
            h_n.iter().all(|x| x.is_finite())
                && e_n.iter().all(|x| x.is_finite())
                && st.mtp_qsa.as_ref().unwrap().k_cache.len() == step_idx + 1,
            "MTP blk.40 advances its dedicated QSA cache and keeps all activations finite",
            || format!("step={step_idx}"),
        )?;

        cur_h = mtp_out.pre_output_hc;
        cur_tok = mtp_out
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        checks += 1;
    }

    let ple_w = model.layers[0].ple.as_ref().unwrap();
    let mut ple_st_a = OraclePleState::new(model.d * model.hc, ple_w.conv_k, ple_w.dilation);
    let mut ple_st_b = ple_st_a.clone();
    let res_hc = rand_f64_vec(&mut rng, model.d * model.hc, 0.5);
    let out_a = ple_step_f64(ple_w, &mut ple_st_a, &[1, 7, 13], &res_hc);
    let out_b = ple_step_f64(ple_w, &mut ple_st_b, &[1, 7, 13], &res_hc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        600,
        out_a == out_b && ple_st_a.ring == ple_st_b.ring,
        "ple_step_f64 is deterministic bit-exact",
        || "ple_step_f64 mismatch".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_r4_unrepack_roundtrip_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_unrepack_roundtrip_all_9_formats";
    let mut rng = SimRng::new(seed ^ 0x4100_0008);
    let mut checks = 0u64;

    let all_r4_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
    ];
    let n_rows = 8usize;

    for (ti, &ty) in all_r4_types.iter().enumerate() {
        let k_list: &[usize] = if matches!(ty, GgmlType::IQ4_NL | GgmlType::Q2_0) {
            &[512, 640]
        } else {
            &[256, 512]
        };
        for &k_cols in k_list {
            let row_bytes = ty.nbytes(k_cols).unwrap();
            let mut raw = vec![0u8; n_rows * row_bytes];
            rng.fill_bytes(&mut raw);
            let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).unwrap();
            let mut r4 = vec![0x55u8; r4_bytes];
            repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
            let mut back = vec![0xAAu8; raw.len()];
            unrepack_matrix_from_r4(ty, &r4, n_rows, k_cols, &mut back);
            let first_diff = raw.iter().zip(back.iter()).position(|(a, b)| a != b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((ti << 12) | k_cols) as u64,
                first_diff.is_none(),
                &format!("unrepack_matrix_from_r4 bit-exact roundtrip for {ty:?} n={n_rows} k={k_cols}"),
                || {
                    let pos = first_diff.unwrap_or(0);
                    format!("first mismatch at byte {pos}: got=0x{:02x} exp=0x{:02x}", back[pos], raw[pos])
                },
            )?;
            checks += 1;
        }
    }

    let store_cfgs = [
        (256usize, 640usize, 2usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (256, 640, 2, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
        (256, 256, 2, GgmlType::IQ1_M, GgmlType::IQ2_XS, GgmlType::IQ2_XXS),
    ];

    for (ci, &(d, ff, n_exp, g_ty, u_ty, d_ty)) in store_cfgs.iter().enumerate() {
        let g_mat = ff * g_ty.nbytes(d).unwrap();
        let u_mat = ff * u_ty.nbytes(d).unwrap();
        let d_mat = d * d_ty.nbytes(ff).unwrap();
        let mut g_buf = vec![0u8; n_exp * g_mat];
        let mut u_buf = vec![0u8; n_exp * u_mat];
        let mut d_buf = vec![0u8; n_exp * d_mat];
        rng.fill_bytes(&mut g_buf);
        rng.fill_bytes(&mut u_buf);
        rng.fill_bytes(&mut d_buf);

        let moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            2,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + ci) as u64, "new_synthetic_layer r4", e))?;
        let store = moe_r4.dispatch.r4_store().ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                (100 + ci) as u64,
                "r4_store must be Some when use_r4=true for R4 types",
                format!("ci={ci} {g_ty:?}/{u_ty:?}/{d_ty:?}"),
            )
        })?;

        for eid in 0..n_exp {
            let exp_g = &g_buf[eid * g_mat..(eid + 1) * g_mat];
            let exp_u = &u_buf[eid * u_mat..(eid + 1) * u_mat];
            let exp_d = &d_buf[eid * d_mat..(eid + 1) * d_mat];

            let mut dst_g = vec![0xA5u8; g_mat];
            let mut dst_u = vec![0xA5u8; u_mat];
            let mut dst_d = vec![0xA5u8; d_mat];
            let ok_dispatch = moe_r4
                .dispatch
                .unrepack_expert_to_raw(0, eid, &mut dst_g, &mut dst_u, &mut dst_d);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (200 + ci * 16 + eid) as u64,
                ok_dispatch && dst_g == exp_g && dst_u == exp_u && dst_d == exp_d,
                &format!("CpuMoeDispatch::unrepack_expert_to_raw bit-exact cfg{ci} eid={eid}"),
                || {
                    format!(
                        "ok={ok_dispatch} g_eq={} u_eq={} d_eq={}",
                        dst_g == exp_g,
                        dst_u == exp_u,
                        dst_d == exp_d
                    )
                },
            )?;
            checks += 1;

            let mut over_g = vec![0xCCu8; g_mat + 17];
            let mut over_u = vec![0xCCu8; u_mat + 17];
            let mut over_d = vec![0xCCu8; d_mat + 17];
            let ok_store = store.unrepack_expert_to_raw(0, eid, &mut over_g, &mut over_u, &mut over_d);
            let canary_ok = over_g[g_mat..].iter().all(|&b| b == 0xCC)
                && over_u[u_mat..].iter().all(|&b| b == 0xCC)
                && over_d[d_mat..].iter().all(|&b| b == 0xCC);
            check_invariant(
                SUITE,
                scenario,
                seed,
                (300 + ci * 16 + eid) as u64,
                ok_store
                    && over_g[..g_mat] == *exp_g
                    && over_u[..u_mat] == *exp_u
                    && over_d[..d_mat] == *exp_d
                    && canary_ok,
                &format!("R4ExpertStore::unrepack_expert_to_raw bit-exact + trailing canary cfg{ci} eid={eid}"),
                || {
                    format!(
                        "ok={ok_store} g_eq={} u_eq={} d_eq={} canary={canary_ok}",
                        over_g[..g_mat] == *exp_g,
                        over_u[..u_mat] == *exp_u,
                        over_d[..d_mat] == *exp_d
                    )
                },
            )?;
            checks += 1;
        }

        if ci == 0 {
            let mut dst_g = vec![0u8; g_mat];
            let mut dst_u = vec![0u8; u_mat];
            let mut dst_d = vec![0u8; d_mat];
            let oob_il = store.unrepack_expert_to_raw(1, 0, &mut dst_g, &mut dst_u, &mut dst_d);
            let oob_eid = store.unrepack_expert_to_raw(0, n_exp, &mut dst_g, &mut dst_u, &mut dst_d);
            let short_g = store.unrepack_expert_to_raw(0, 0, &mut dst_g[..g_mat - 1], &mut dst_u, &mut dst_d);
            let short_u = store.unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u[..u_mat - 1], &mut dst_d);
            let short_d = store.unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u, &mut dst_d[..d_mat - 1]);
            check_invariant(
                SUITE,
                scenario,
                seed,
                400,
                !oob_il && !oob_eid && !short_g && !short_u && !short_d,
                "unrepack_expert_to_raw rejects OOB layer/expert and undersized buffers",
                || format!("oob_il={oob_il} oob_eid={oob_eid} short=({short_g},{short_u},{short_d})"),
            )?;
            checks += 1;

            let moe_raw = OwnedCpuMoe::new_synthetic_layer(
                d, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, false,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 401, "new_synthetic_layer raw", e))?;
            let raw_no_store = moe_raw.dispatch.r4_store().is_none();
            let raw_unrepack = moe_raw
                .dispatch
                .unrepack_expert_to_raw(0, 0, &mut dst_g, &mut dst_u, &mut dst_d);
            check_invariant(
                SUITE,
                scenario,
                seed,
                402,
                raw_no_store && !raw_unrepack,
                "use_r4=false returns None r4_store and false from unrepack_expert_to_raw",
                || format!("raw_no_store={raw_no_store} raw_unrepack={raw_unrepack}"),
            )?;
            checks += 1;
        }
    }

    let non_r4_g = vec![0u8; 256 * GgmlType::Q4_K.nbytes(256).unwrap()];
    let non_r4_u = vec![0u8; 256 * GgmlType::Q6_K.nbytes(256).unwrap()];
    let non_r4_d = vec![0u8; 256 * GgmlType::Q8_0.nbytes(256).unwrap()];
    let moe_non_r4 = OwnedCpuMoe::new_synthetic_layer(
        256,
        256,
        1,
        1,
        GgmlType::Q4_K,
        non_r4_g.clone(),
        GgmlType::Q6_K,
        non_r4_u.clone(),
        GgmlType::Q8_0,
        non_r4_d.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 403, "new_synthetic_layer non-R4", e))?;
    let mut nr_g = vec![0u8; non_r4_g.len()];
    let mut nr_u = vec![0u8; non_r4_u.len()];
    let mut nr_d = vec![0u8; non_r4_d.len()];
    check_invariant(
        SUITE,
        scenario,
        seed,
        404,
        moe_non_r4.dispatch.r4_store().is_none()
            && !moe_non_r4.dispatch.unrepack_expert_to_raw(0, 0, &mut nr_g, &mut nr_u, &mut nr_d),
        "non-R4 layer types yield None r4_store and false from unrepack_expert_to_raw",
        || "non-R4 unexpectedly enabled r4_store or unrepack".to_string(),
    )?;
    checks += 1;

    Ok(checks)
}

fn encode_dflash2_synth_tensor(
    rng: &mut SimRng,
    dtype: Dflash2Dtype,
    rows: usize,
    cols: usize,
    scale: f32,
    unit_center: bool,
) -> Vec<u8> {
    let n = rows * cols;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        let v = if unit_center {
            1.0 + rng.signed_f32(scale)
        } else {
            rng.signed_f32(scale)
        };
        vals.push(v);
    }
    match dtype {
        Dflash2Dtype::F32 => {
            let mut out = Vec::with_capacity(n * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        Dflash2Dtype::Bf16 => {
            let mut out = Vec::with_capacity(n * 2);
            for v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }
        Dflash2Dtype::Q8_0 => quant_q8_0_matrix(&vals, rows, cols),
        Dflash2Dtype::Q4_0 => quant_q4_0_matrix(&vals, rows, cols),
    }
}

fn build_mini_dflash2_pack(
    rng: &mut SimRng,
    mat_dt: Dflash2Dtype,
    cb_dt: Dflash2Dtype,
    causal: bool,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<(Dflash2Config, Vec<u8>, Vec<(String, Vec<u8>)>), String> {
    let cfg = Dflash2Config {
        hidden: 32,
        layers: 2,
        heads,
        kv_heads,
        head_dim,
        inter: 64,
        window: 16,
        rope_theta,
        eps: 1e-6,
        block: 8,
        conv_group: 8,
        conv_kernel: 2,
        mask_token: 47,
        rank: 256,
        top_k: 16,
        taps: vec![1, 3],
        vocab: 48,
        causal,
        source: Some("ti-sim-mini".to_string()),
    };
    let n = cfg.hidden;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let conv_proj_r = cfg.conv_proj_rows();
    let conv_base_r = 2 * cfg.conv_kernel;

    let mut owned: Vec<(String, Dflash2Dtype, usize, usize, Vec<u8>)> = Vec::new();
    let mut push_t = |name: String, dt: Dflash2Dtype, r: usize, c: usize, sc: f32, unit: bool| {
        let data = encode_dflash2_synth_tensor(rng, dt, r, c, sc, unit);
        owned.push((name, dt, r, c, data));
    };

    push_t("fc.weight".to_string(), mat_dt, n, cfg.tap_dim(), 0.25, false);
    push_t("hidden_norm.weight".to_string(), Dflash2Dtype::F32, n, 1, 0.1, true);
    push_t("norm.weight".to_string(), Dflash2Dtype::F32, n, 1, 0.1, true);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}.");
        push_t(format!("{p}self_attn.q_proj.weight"), mat_dt, q_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.k_proj.weight"), mat_dt, kv_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.v_proj.weight"), mat_dt, kv_dim, n, 0.2, false);
        push_t(format!("{p}self_attn.o_proj.weight"), mat_dt, n, q_dim, 0.2, false);
        push_t(format!("{p}self_attn.q_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, 0.1, true);
        push_t(format!("{p}self_attn.k_norm.weight"), Dflash2Dtype::F32, cfg.head_dim, 1, 0.1, true);
        push_t(format!("{p}mlp.gate_proj.weight"), mat_dt, cfg.inter, n, 0.2, false);
        push_t(format!("{p}mlp.up_proj.weight"), mat_dt, cfg.inter, n, 0.2, false);
        push_t(format!("{p}mlp.down_proj.weight"), mat_dt, n, cfg.inter, 0.2, false);
        push_t(
            format!("{p}attention_conv.kernel_projection.weight"),
            mat_dt,
            conv_proj_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}attention_conv.base_kernel"),
            Dflash2Dtype::F32,
            conv_base_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}mlp_conv.kernel_projection.weight"),
            mat_dt,
            conv_proj_r,
            n,
            0.15,
            false,
        );
        push_t(
            format!("{p}mlp_conv.base_kernel"),
            Dflash2Dtype::F32,
            conv_base_r,
            n,
            0.15,
            false,
        );
        push_t(format!("{p}input_layernorm.weight"), Dflash2Dtype::F32, n, 1, 0.1, true);
        push_t(
            format!("{p}post_attention_layernorm.weight"),
            Dflash2Dtype::F32,
            n,
            1,
            0.1,
            true,
        );
    }
    push_t(
        "candidate_selector.hidden_projection.weight".to_string(),
        mat_dt,
        cfg.rank,
        n,
        0.25,
        false,
    );
    push_t(
        "candidate_selector.predecessor_codebook".to_string(),
        cb_dt,
        cfg.vocab,
        cfg.rank,
        0.3,
        false,
    );
    push_t(
        "candidate_selector.successor_codebook".to_string(),
        cb_dt,
        cfg.vocab,
        cfg.rank,
        0.3,
        false,
    );

    let refs: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = owned
        .iter()
        .map(|(name, dt, r, c, b)| (name.as_str(), *dt, *r, *c, b.as_slice()))
        .collect();
    let encoded = encode_df2p_pack(&cfg, &refs)?;
    let expected: Vec<(String, Vec<u8>)> = owned
        .into_iter()
        .map(|(name, _, _, _, b)| (name, b))
        .collect();
    Ok((cfg, encoded, expected))
}

fn run_wave13_m4_m8_and_dflash2_diff(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "wave13_q8_1_m1_to_m8_dep_dag_and_dflash2_oracle";
    let mut rng = SimRng::new(seed ^ 0x4100_0009);
    let mut checks = 0u64;

    let n_rows = 8usize;
    let k_cols = 640usize;
    let nb_q8 = k_cols / QK8_1;
    for (ti, &ty) in [GgmlType::IQ4_NL, GgmlType::Q2_0].iter().enumerate() {
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_cols);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).expect("valid q8_1 r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
        let rb = ty.nbytes(k_cols).unwrap();
        let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_cols))
            .collect();

        for &m in &[1usize, 2, 3, 4, 5, 8] {
            let mut y_packed = vec![BlockQ8_1::default(); m * nb_q8];
            for t in 0..m {
                let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                quantize_row_q8_1(&x, &mut y_packed[t * nb_q8..(t + 1) * nb_q8]);
            }
            let mut out_vnni = vec![0.0f32; m * n_rows];
            let mut out_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];
            matmul_q8_1_r4_packed_ptr(
                ty,
                r4.as_ptr(),
                k_cols,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_vnni.as_mut_ptr(),
                n_rows,
            );
            matmul_q8_1_raw_packed_ptr(
                ty,
                &raw,
                k_cols,
                0,
                n_rows,
                y_packed.as_ptr(),
                m,
                out_raw.as_mut_ptr(),
                n_rows,
            );
            match ty {
                GgmlType::IQ4_NL => matmul_iq4_nl_r4_scalar(
                    r4.as_ptr() as *const BlockIq4NlR4,
                    k_cols / (QK4_NL * 2),
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_sca.as_mut_ptr(),
                    n_rows,
                ),
                GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                    r4.as_ptr() as *const BlockQ20R4,
                    k_cols / QK2_0,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_sca.as_mut_ptr(),
                    n_rows,
                ),
                _ => unreachable!(),
            }
            for t in 0..m {
                let yb = &y_packed[t * nb_q8..(t + 1) * nb_q8];
                for r in 0..n_rows {
                    let idx = t * n_rows + r;
                    let (exp, l1) = dot_f64_q8_1(&oracle_rows[r], yb);
                    let tol = 1e-4 + 2e-6 * l1;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs R4-scalar"),
                        out_vnni[idx] as f64,
                        out_sca[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs raw"),
                        out_vnni[idx] as f64,
                        out_raw[idx] as f64,
                        tol,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ti << 12) | (m << 8) | idx) as u64,
                        &format!("{ty:?} ff=640 M={m} R4-AVX512 vs f64 oracle"),
                        out_vnni[idx] as f64,
                        exp,
                        tol,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    let dtype_pairs = [
        (Dflash2Dtype::Q4_0, Dflash2Dtype::Q4_0),
        (Dflash2Dtype::Q8_0, Dflash2Dtype::Bf16),
        (Dflash2Dtype::F32, Dflash2Dtype::F32),
    ];
    for (pi, &(mat_dt, cb_dt)) in dtype_pairs.iter().enumerate() {
        let (cfg, encoded, expected_tensors) =
            build_mini_dflash2_pack(&mut rng, mat_dt, cb_dt, false, 4, 2, 8, 10_000.0)
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "encode_df2p_pack", e))?;
        let hdr = parse_df2p_header(&encoded)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "parse_df2p_header", e))?;
        let pack = Dflash2Pack::from_bytes(&encoded)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (100 + pi) as u64, "Dflash2Pack::from_bytes", e))?;

        let all_aligned = hdr.data_offset % 4096 == 0
            && hdr.tensors.iter().all(|t| t.offset % 256 == 0)
            && hdr.layout.matrix_dtype == mat_dt
            && hdr.layout.codebook_dtype == cb_dt
            && hdr.layout.fc.tiled_on_gpu == matches!(mat_dt, Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0)
            && !hdr.layout.sel_pred_cb.tiled_on_gpu
            && !hdr.layout.sel_succ_cb.tiled_on_gpu;
        let bytes_match = expected_tensors.iter().all(|(name, exp_b)| {
            pack.tensor_bytes(name)
                .is_ok_and(|(_, got_b)| got_b == exp_b.as_slice())
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            (100 + pi) as u64,
            hdr.cfg == cfg
                && hdr.tensors.len() == expected_tensors.len()
                && all_aligned
                && bytes_match,
            "DF2P encode/parse/from_bytes roundtrip preserves config, alignment, tiled flags, and bit-exact tensors",
            || format!("pi={pi} aligned={all_aligned} bytes_match={bytes_match}"),
        )?;
        checks += 1;

        if pi == 0 {
            let mut bad_magic = encoded.clone();
            bad_magic[0] = b'X';
            let mut bad_ver = encoded.clone();
            bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
            let truncated = &encoded[..encoded.len() - 1];
            check_invariant(
                SUITE,
                scenario,
                seed,
                110,
                parse_df2p_header(&bad_magic).is_err()
                    && parse_df2p_header(&bad_ver).is_err()
                    && Dflash2Pack::from_bytes(truncated).is_err()
                    && parse_df2p_header(&encoded[..8]).is_err(),
                "DF2P parser rejects bad magic, bad version, truncated payload, and short header",
                || "malformed DF2P unexpectedly accepted".to_string(),
            )?;
            checks += 1;
        }

        let n_ctx = 6usize;
        let taps: Vec<f64> = (0..n_ctx * cfg.tap_dim())
            .map(|_| rng.signed_f32(0.5) as f64)
            .collect();
        let ctx = dflash2_build_context_f64(&pack, &taps, n_ctx)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (120 + pi) as u64, "dflash2_build_context_f64", e))?;
        let ctx_ok = ctx.n_ctx == n_ctx
            && ctx.kc.len() == cfg.layers
            && ctx.vc.len() == cfg.layers
            && ctx.kc.iter().all(|v| v.len() == n_ctx * cfg.kv_heads * cfg.head_dim && v.iter().all(|x| x.is_finite()))
            && ctx.vc.iter().all(|v| v.len() == n_ctx * cfg.kv_heads * cfg.head_dim && v.iter().all(|x| x.is_finite()));

        let emb_table: Vec<Vec<f64>> = (0..cfg.vocab)
            .map(|_| (0..cfg.hidden).map(|_| rng.signed_f32(0.4) as f64).collect())
            .collect();
        let lm_head: Vec<Vec<f64>> = (0..cfg.vocab)
            .map(|_| (0..cfg.hidden).map(|_| rng.signed_f32(0.25) as f64).collect())
            .collect();
        let anchor_tok = rng.next_usize(cfg.vocab - 1) as i32;
        let dv: Vec<i32> = (0..24).map(|i| ((i * 2) % cfg.vocab) as i32).collect();
        let mut dv_bytes = Vec::with_capacity(dv.len() * 4);
        for &id in &dv {
            dv_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let dv_parsed = Dflash2DraftVocab::from_bytes(&dv_bytes, cfg.vocab)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (121 + pi) as u64, "Dflash2DraftVocab::from_bytes", e))?;
        let mut bad_dv = dv_bytes.clone();
        bad_dv[0..4].copy_from_slice(&(cfg.vocab as i32).to_le_bytes());
        let dv_guards_ok = dv_parsed.ids == dv
            && Dflash2DraftVocab::from_bytes(&bad_dv, cfg.vocab).is_err()
            && Dflash2DraftVocab::from_bytes(&[1, 2, 3], cfg.vocab).is_err()
            && Dflash2DraftVocab::from_bytes(&[], cfg.vocab).is_err();

        let full_logits_fn = |h: &[f64]| -> Vec<f64> {
            lm_head
                .iter()
                .map(|row| row.iter().zip(h.iter()).map(|(a, b)| a * b).sum())
                .collect()
        };
        let pruned_logits_fn = |h: &[f64]| -> Vec<f64> {
            dv.iter()
                .map(|&tid| lm_head[tid as usize].iter().zip(h.iter()).map(|(a, b)| a * b).sum())
                .collect()
        };

        let out_full_a = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (122 + pi) as u64, "dflash2_forward_f64 full a", e))?;
        let out_full_b = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            None,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (123 + pi) as u64, "dflash2_forward_f64 full b", e))?;
        let out_pruned_short = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            pruned_logits_fn,
            Some(&dv),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (124 + pi) as u64, "dflash2_forward_f64 pruned short", e))?;
        let out_pruned_full = dflash2_forward_f64(
            &pack,
            &ctx,
            n_ctx,
            anchor_tok,
            cfg.block,
            |tid| emb_table[tid as usize].clone(),
            full_logits_fn,
            Some(&dv),
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (125 + pi) as u64, "dflash2_forward_f64 pruned full", e))?;

        let det_ok = out_full_a.path == out_full_b.path
            && out_full_a.top1 == out_full_b.top1
            && out_full_a.probs == out_full_b.probs
            && out_full_a.final_hidden == out_full_b.final_hidden;
        let pruned_ok = out_pruned_short.path == out_pruned_full.path
            && out_pruned_short.top1 == out_pruned_full.top1
            && out_pruned_short.probs == out_pruned_full.probs
            && out_pruned_short.path.len() == cfg.block - 1
            && out_pruned_short.path.iter().all(|t| dv.contains(t))
            && out_pruned_short.probs.iter().all(|&p| p.is_finite() && p > 0.0 && p <= 1.0);

        let lay = pack.layout();
        let hp_raw = pack.slice_ref(lay.sel_hidden_proj);
        let hp_rb = lay.sel_hidden_proj.dtype.row_bytes(cfg.hidden).unwrap();
        let pred_raw = pack.slice_ref(lay.sel_pred_cb);
        let pred_rb = lay.sel_pred_cb.dtype.row_bytes(cfg.rank).unwrap();
        let succ_raw = pack.slice_ref(lay.sel_succ_cb);
        let succ_rb = lay.sel_succ_cb.dtype.row_bytes(cfg.rank).unwrap();
        let mut hp_row_buf = vec![0.0f64; cfg.hidden];
        let mut a_buf = vec![0.0f64; cfg.rank];
        let mut b_buf = vec![0.0f64; cfg.rank];
        let mut ref_pred = anchor_tok;
        let mut bil_match = true;
        for step_i in 0..(cfg.block - 1) {
            let h_i = &out_full_a.final_hidden[(step_i + 1) * cfg.hidden..(step_i + 2) * cfg.hidden];
            let mut pairs: Vec<(i32, f64)> = full_logits_fn(h_i)
                .into_iter()
                .enumerate()
                .map(|(tid, v)| (tid as i32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(cfg.top_k);
            if pairs[0].0 != out_full_a.top1[step_i] {
                bil_match = false;
                break;
            }
            let pr = ref_pred as usize;
            dequant_row_to_f64(
                lay.sel_pred_cb.dtype,
                &pred_raw[pr * pred_rb..(pr + 1) * pred_rb],
                cfg.rank,
                &mut a_buf,
            );
            let mut q_sel = vec![0.0f64; cfg.rank];
            for r in 0..cfg.rank {
                dequant_row_to_f64(
                    lay.sel_hidden_proj.dtype,
                    &hp_raw[r * hp_rb..(r + 1) * hp_rb],
                    cfg.hidden,
                    &mut hp_row_buf,
                );
                let mut proj = 0.0f64;
                for c in 0..cfg.hidden {
                    proj += hp_row_buf[c] * h_i[c];
                }
                q_sel[r] = a_buf[r] * proj;
            }
            let mut best_tid = pairs[0].0;
            let mut best_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(pairs.len());
            for &(tid, unary) in &pairs {
                let sr = tid as usize;
                dequant_row_to_f64(
                    lay.sel_succ_cb.dtype,
                    &succ_raw[sr * succ_rb..(sr + 1) * succ_rb],
                    cfg.rank,
                    &mut b_buf,
                );
                let bil: f64 = b_buf.iter().zip(q_sel.iter()).map(|(x, y)| x * y).sum();
                let sc = unary + bil;
                scores.push(sc);
                if sc > best_s {
                    best_s = sc;
                    best_tid = tid;
                }
            }
            let z: f64 = scores.iter().map(|&sc| (sc - best_s).exp()).sum();
            let exp_prob = 1.0 / z;
            if best_tid != out_full_a.path[step_i] || (exp_prob - out_full_a.probs[step_i]).abs() > 1e-12 {
                bil_match = false;
                break;
            }
            ref_pred = best_tid;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            (130 + pi) as u64,
            ctx_ok && dv_guards_ok && det_ok && pruned_ok && bil_match,
            "dflash2_build_context_f64 and dflash2_forward_f64 match independent rank-256 bilinear top-16 oracle across full and pruned draft vocab",
            || format!("pi={pi} ctx={ctx_ok} dv={dv_guards_ok} det={det_ok} pruned={pruned_ok} bil={bil_match}"),
        )?;
        checks += 1;
    }

    if !is_heavy {
        return Ok(checks);
    }

    let pool = Qwen4CpuPool::global(4);
    let moe_cfgs = [
        (256usize, 640usize, 4usize, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::Q2_0),
        (256, 640, 4, GgmlType::IQ3_XXS, GgmlType::IQ4_XS, GgmlType::IQ4_NL),
    ];
    for (ci, &(d, ff, n_exp, g_ty, u_ty, d_ty)) in moe_cfgs.iter().enumerate() {
        let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * d, ff);
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let d_rb = d_ty.nbytes(ff).unwrap();
        let g_mat = ff * g_rb;
        let u_mat = ff * u_rb;
        let d_mat = d * d_rb;

        let mut moe_r4 = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            2,
            g_ty,
            g_buf.clone(),
            u_ty,
            u_buf.clone(),
            d_ty,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, (200 + ci) as u64, "new_synthetic_layer dep_dag", e))?;

        for &nt in &[2usize, 3, 4, 5, 8] {
            let x_batch: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(0.4)).collect();
            let mut jobs = Vec::with_capacity(nt * 2);
            for t in 0..nt {
                if nt == 4 && t == 2 {
                    continue;
                }
                let e0 = 0usize;
                let e1 = 1 + ((t + (seed as usize)) % (n_exp - 1));
                jobs.push((t, e0, 0.65f32));
                jobs.push((t, e1, 0.35f32));
            }
            let mut out_batch = vec![99.0f32; nt * d];
            moe_r4
                .dispatch
                .eval_layer_batch(pool, 0, &x_batch, nt, &jobs, &mut out_batch);

            for t in 0..nt {
                let tok_jobs: Vec<(usize, f32)> = jobs
                    .iter()
                    .filter(|&&(jt, _, _)| jt == t)
                    .map(|&(_, e, w)| (e, w))
                    .collect();
                let mut out_m1 = vec![0.0f32; d];
                if !tok_jobs.is_empty() {
                    moe_r4.dispatch.eval_layer_decode(
                        pool,
                        0,
                        &x_batch[t * d..(t + 1) * d],
                        &tok_jobs,
                        &mut out_m1,
                    );
                }
                let mut cached_ties: Option<Vec<(usize, Vec<(usize, f64)>)>> = None;
                for r in 0..d {
                    let got = out_batch[t * d + r] as f64;
                    let exp = out_m1[r] as f64;
                    if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 2e-4 + 1e-4 * exp.abs() {
                        continue;
                    }
                    if cached_ties.is_none() {
                        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                        quantize_row_q8_k(&x_batch[t * d..(t + 1) * d], &mut x_q8);
                        let mut per_exp = Vec::new();
                        let mut mid_f32 = vec![0.0f32; ff];
                        for &(eid, wt) in &tok_jobs {
                            let g_exp = &g_buf[eid * g_mat..(eid + 1) * g_mat];
                            let u_exp = &u_buf[eid * u_mat..(eid + 1) * u_mat];
                            for k in 0..ff {
                                let gv = dot_row_q8_k_scalar(g_ty, &g_exp[k * g_rb..(k + 1) * g_rb], &x_q8);
                                let uv = dot_row_q8_k_scalar(u_ty, &u_exp[k * u_rb..(k + 1) * u_rb], &x_q8);
                                mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                            }
                            let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                            quantize_row_q8_1(&mid_f32, &mut mid_q8);
                            let mut ties = Vec::new();
                            for k in 0..ff {
                                let bd = mid_q8[k / QK8_1].d as f64;
                                if bd > 0.0 {
                                    let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                    if (frac - 0.5).abs() < 2e-2 {
                                        ties.push((k, (wt as f64).abs() * bd));
                                    }
                                }
                            }
                            if !ties.is_empty() {
                                per_exp.push((eid, ties));
                            }
                        }
                        cached_ties = Some(per_exp);
                    }
                    let mut tie_slack = 0.0f64;
                    if let Some(ref per_exp) = cached_ties {
                        for (eid, ties) in per_exp {
                            let d_exp = &d_buf[*eid * d_mat..(*eid + 1) * d_mat];
                            let dw = independent_dequant_f64(d_ty, &d_exp[r * d_rb..(r + 1) * d_rb], ff);
                            for &(k, scale_wt) in ties {
                                tie_slack += scale_wt * dw[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((ci << 14) | (nt << 10) | (t << 8) | r) as u64,
                        &format!("DepExpert DAG T={nt} cfg{ci} ({g_ty:?}/{u_ty:?}/{d_ty:?}) tok={t} vs M=1"),
                        got,
                        exp,
                        2e-4 + tie_slack,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_wave14_dflash2_causal_vocab_m3_m6_minimax_diff(
    seed: u64,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave14_dflash2_causal_vocabmap_r4_m3_m6_minimax_and_router_q4";
    let mut rng = SimRng::new(seed ^ 0x4100_0014);
    let mut checks = 0u64;

    let (cfg_c, enc_c, exp_c) = build_mini_dflash2_pack(
        &mut rng,
        Dflash2Dtype::Q4_0,
        Dflash2Dtype::Q4_0,
        true,
        8,
        1,
        4,
        10_000_000.0,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "encode causal DF2P", e))?;
    let hdr_c = parse_df2p_header(&enc_c)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse causal DF2P", e))?;
    let pack_c = Dflash2Pack::from_bytes(&enc_c)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "load causal DF2P", e))?;
    let mut cfg_nc = cfg_c.clone();
    cfg_nc.causal = false;
    let refs_nc: Vec<(&str, Dflash2Dtype, usize, usize, &[u8])> = hdr_c
        .tensors
        .iter()
        .zip(exp_c.iter())
        .map(|(t, (_, b))| (t.name.as_str(), t.dtype, t.rows, t.cols, b.as_slice()))
        .collect();
    let enc_nc = encode_df2p_pack(&cfg_nc, &refs_nc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "encode non-causal mirror", e))?;
    let pack_nc = Dflash2Pack::from_bytes(&enc_nc)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "load non-causal mirror", e))?;

    let mut bad_causal_hdr = enc_c.clone();
    let hdr_str = String::from_utf8_lossy(&enc_c[12..hdr_c.data_offset as usize]).into_owned();
    let bad_str = hdr_str.replace("cfg causal 1", "cfg causal 2");
    if bad_str.len() == hdr_str.len() {
        bad_causal_hdr[12..hdr_c.data_offset as usize].copy_from_slice(bad_str.as_bytes());
    }
    let bad_causal_err = parse_df2p_header(&bad_causal_hdr).is_err();

    let n_ctx = 5usize;
    let taps: Vec<f64> = (0..n_ctx * cfg_c.tap_dim())
        .map(|_| rng.signed_f32(0.5) as f64)
        .collect();
    let ctx_c = dflash2_build_context_f64(&pack_c, &taps, n_ctx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "build causal ctx", e))?;
    let ctx_nc = dflash2_build_context_f64(&pack_nc, &taps, n_ctx)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "build non-causal ctx", e))?;
    let emb_table: Vec<Vec<f64>> = (0..cfg_c.vocab)
        .map(|_| (0..cfg_c.hidden).map(|_| rng.signed_f32(0.4) as f64).collect())
        .collect();
    let lm_head: Vec<Vec<f64>> = (0..cfg_c.vocab)
        .map(|_| (0..cfg_c.hidden).map(|_| rng.signed_f32(0.25) as f64).collect())
        .collect();
    let anchor_tok = rng.next_usize(cfg_c.vocab - 1) as i32;
    let logits_fn = |h: &[f64]| -> Vec<f64> {
        lm_head
            .iter()
            .map(|row| row.iter().zip(h.iter()).map(|(a, b)| a * b).sum())
            .collect()
    };

    let c_b4 = dflash2_forward_f64(
        &pack_c,
        &ctx_c,
        n_ctx,
        anchor_tok,
        4,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "causal b4", e))?;
    let c_b8 = dflash2_forward_f64(
        &pack_c,
        &ctx_c,
        n_ctx,
        anchor_tok,
        8,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "causal b8", e))?;
    let nc_b4 = dflash2_forward_f64(
        &pack_nc,
        &ctx_nc,
        n_ctx,
        anchor_tok,
        4,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "non-causal b4", e))?;
    let nc_b8 = dflash2_forward_f64(
        &pack_nc,
        &ctx_nc,
        n_ctx,
        anchor_tok,
        8,
        |tid| emb_table[tid as usize].clone(),
        logits_fn,
        None,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "non-causal b8", e))?;

    let prefix_elems = 4 * cfg_c.hidden;
    let causal_prefix_exact = c_b4.final_hidden[..prefix_elems]
        .iter()
        .zip(c_b8.final_hidden[..prefix_elems].iter())
        .all(|(a, b)| (a - b).abs() <= 1e-12)
        && c_b4.path[..3] == c_b8.path[..3]
        && c_b4.top1[..3] == c_b8.top1[..3]
        && c_b4.probs[..3]
            .iter()
            .zip(c_b8.probs[..3].iter())
            .all(|(a, b)| (a - b).abs() <= 1e-12);
    let bidir_diff = nc_b4.final_hidden[..prefix_elems]
        .iter()
        .zip(nc_b8.final_hidden[..prefix_elems].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        hdr_c.cfg == cfg_c
            && hdr_c.cfg.causal
            && !pack_nc.cfg().causal
            && bad_causal_err
            && causal_prefix_exact
            && bidir_diff > 1e-6,
        "DF2P causal=true (8:1 GQA, rope_theta=1e7) enforces strict causal prefix invariance while causal=false attends bidirectionally",
        || {
            format!(
                "causal={} bad_err={bad_causal_err} prefix_exact={causal_prefix_exact} bidir_diff={bidir_diff:.3e}",
                hdr_c.cfg.causal
            )
        },
    )?;
    checks += 1;

    let vm_vocab = 4096usize;
    let vm_extra = 16usize;
    let base_ids: Vec<i32> = (0..32).map(|i| (i * 5) as i32).collect();
    let mut vmap = Dflash2VocabMap::new(&base_ids, vm_vocab, vm_extra);
    let init_dirty = vmap.take_dirty_range();
    let second_dirty = vmap.take_dirty_range();
    let mut base_set: BTreeSet<i32> = base_ids.iter().copied().collect();
    let mut dyn_ring: Vec<i32> = vec![-1; vm_extra];
    let mut cursor = 0usize;
    let mut dyn_len = 0usize;
    let mut vmap_ok = DFLASH2_CTX_VOCAB_EXTRA == 1024
        && vmap.base_len() == base_ids.len()
        && vmap.total_cap() == base_ids.len() + vm_extra
        && vmap.active_len() == base_ids.len()
        && init_dirty == Some((0, base_ids.len() + vm_extra))
        && second_dirty.is_none();

    for round in 0..8usize {
        let mut batch = Vec::with_capacity(10);
        for _ in 0..8 {
            batch.push(rng.range_i32(0, vm_vocab as i32 - 1));
        }
        batch.push(-1);
        batch.push(vm_vocab as i32 + round as i32);
        let mut exp_added = 0usize;
        let mut exp_lo = usize::MAX;
        let mut exp_hi = 0usize;
        for &tok in &batch {
            if tok < 0 || (tok as usize) >= vm_vocab {
                continue;
            }
            if base_set.contains(&tok) || dyn_ring.contains(&tok) {
                continue;
            }
            let slot = base_ids.len() + cursor;
            dyn_ring[cursor] = tok;
            cursor = (cursor + 1) % vm_extra;
            if dyn_len < vm_extra {
                dyn_len += 1;
            }
            exp_lo = exp_lo.min(slot);
            exp_hi = exp_hi.max(slot + 1);
            exp_added += 1;
        }
        let got_added = vmap.observe_tokens(&batch);
        let got_dirty = vmap.take_dirty_range();
        let exp_dirty = if exp_added > 0 { Some((exp_lo, exp_hi)) } else { None };
        let ids_match = vmap.ids()[..base_ids.len()] == base_ids[..]
            && vmap.ids()[base_ids.len()..] == dyn_ring[..];
        let mut contains_match = !vmap.contains(-1) && !vmap.contains(vm_vocab as i32);
        for &b in &base_ids {
            contains_match &= vmap.contains(b);
        }
        for &d in &dyn_ring {
            if d >= 0 {
                contains_match &= vmap.contains(d);
            }
        }
        for _ in 0..24 {
            let t = rng.range_i32(0, vm_vocab as i32 - 1);
            let exp_c = base_set.contains(&t) || dyn_ring.contains(&t);
            if vmap.contains(t) != exp_c {
                contains_match = false;
            }
        }
        if got_added != exp_added
            || got_dirty != exp_dirty
            || vmap.active_len() != base_ids.len() + dyn_len
            || !ids_match
            || !contains_match
        {
            vmap_ok = false;
            break;
        }
    }
    let prev_dyn = vmap.active_len() - vmap.base_len();
    vmap.clear_dynamic();
    let clear_dirty = vmap.take_dirty_range();
    let clear_ok = vmap.active_len() == vmap.base_len()
        && vmap.ids()[vmap.base_len()..].iter().all(|&x| x == -1)
        && base_ids.iter().all(|&b| vmap.contains(b))
        && dyn_ring.iter().filter(|&&d| d >= 0 && !base_set.contains(&d)).all(|&d| !vmap.contains(d))
        && clear_dirty == if prev_dyn > 0 { Some((base_ids.len(), base_ids.len() + prev_dyn)) } else { None };
    let vmap_1024 = Dflash2VocabMap::new(&base_ids, 248_320, DFLASH2_CTX_VOCAB_EXTRA);
    base_set.clear();
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        vmap_ok
            && clear_ok
            && vmap_1024.total_cap() == base_ids.len() + DFLASH2_CTX_VOCAB_EXTRA,
        "Dflash2VocabMap tracks +1024 dynamic ctx rows, ring evictions, dirty ranges, and clear_dynamic exact vs oracle",
        || format!("vmap_ok={vmap_ok} clear_ok={clear_ok} cap={}", vmap_1024.total_cap()),
    )?;
    checks += 1;

    let n_rows = 8usize;
    let k_cols = 256usize;
    let nb_k = k_cols / QK_K;
    let nb_1 = k_cols / QK8_1;
    let all_r4_types = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
        GgmlType::Q2_0,
    ];
    for (ti, &ty) in all_r4_types.iter().enumerate() {
        if !is_heavy && !matches!(ty, GgmlType::IQ1_M | GgmlType::IQ2_S | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::Q2_0) {
            continue;
        }
        let raw = make_quant_matrix(&mut rng, ty, n_rows, k_cols);
        let r4_bytes = r4_matrix_bytes(ty, n_rows, k_cols).expect("valid r4 bytes");
        let mut r4 = vec![0u8; r4_bytes];
        repack_matrix_to_r4(ty, &raw, n_rows, k_cols, &mut r4);
        let rb = ty.nbytes(k_cols).unwrap();
        let oracle_rows: Vec<Vec<f64>> = (0..n_rows)
            .map(|r| independent_dequant_f64(ty, &raw[r * rb..(r + 1) * rb], k_cols))
            .collect();
        for &m in &[3usize, 6usize] {
            let mut out_vnni = vec![0.0f32; m * n_rows];
            let mut out_sca = vec![0.0f32; m * n_rows];
            let mut out_raw = vec![0.0f32; m * n_rows];
            if uses_q8_1_activation(ty) {
                let mut y_packed = vec![BlockQ8_1::default(); m * nb_1];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_1(&x, &mut y_packed[t * nb_1..(t + 1) * nb_1]);
                }
                matmul_q8_1_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_vnni.as_mut_ptr(),
                    n_rows,
                );
                matmul_q8_1_raw_packed_ptr(
                    ty,
                    &raw,
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_raw.as_mut_ptr(),
                    n_rows,
                );
                match ty {
                    GgmlType::IQ4_NL => matmul_iq4_nl_r4_scalar(
                        r4.as_ptr() as *const BlockIq4NlR4,
                        k_cols / (QK4_NL * 2),
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::Q2_0 => matmul_q2_0_r4_scalar(
                        r4.as_ptr() as *const BlockQ20R4,
                        k_cols / QK2_0,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }
                for t in 0..m {
                    let yb = &y_packed[t * nb_1..(t + 1) * nb_1];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8_1(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs R4-scalar"),
                            out_vnni[idx] as f64,
                            out_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw/f64"),
                            out_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw"),
                            out_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                    }
                }
            } else {
                let mut y_packed = vec![BlockQ8K::default(); m * nb_k];
                for t in 0..m {
                    let x: Vec<f32> = (0..k_cols).map(|_| rng.signed_f32(1.0)).collect();
                    quantize_row_q8_k(&x, &mut y_packed[t * nb_k..(t + 1) * nb_k]);
                }
                matmul_q8k_r4_packed_ptr(
                    ty,
                    r4.as_ptr(),
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_vnni.as_mut_ptr(),
                    n_rows,
                );
                matmul_q8k_raw_packed_ptr(
                    ty,
                    &raw,
                    k_cols,
                    0,
                    n_rows,
                    y_packed.as_ptr(),
                    m,
                    out_raw.as_mut_ptr(),
                    n_rows,
                );
                match ty {
                    GgmlType::IQ1_M => matmul_iq1_m_r4_scalar(
                        r4.as_ptr() as *const BlockIq1MR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_XXS => matmul_iq2_xxs_r4_scalar(
                        r4.as_ptr() as *const BlockIq2XxsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_XS => matmul_iq2_xs_r4_scalar(
                        r4.as_ptr() as *const BlockIq2XsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ2_S => matmul_iq2_s_r4_scalar(
                        r4.as_ptr() as *const BlockIq2SR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ3_XXS => matmul_iq3_xxs_r4_scalar(
                        r4.as_ptr() as *const BlockIq3XxsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ3_S => matmul_iq3_s_r4_scalar(
                        r4.as_ptr() as *const BlockIq3SR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    GgmlType::IQ4_XS => matmul_iq4_xs_r4_scalar(
                        r4.as_ptr() as *const BlockIq4XsR4,
                        nb_k,
                        0,
                        n_rows,
                        y_packed.as_ptr(),
                        m,
                        out_sca.as_mut_ptr(),
                        n_rows,
                    ),
                    _ => unreachable!(),
                }
                for t in 0..m {
                    let yb = &y_packed[t * nb_k..(t + 1) * nb_k];
                    for r in 0..n_rows {
                        let idx = t * n_rows + r;
                        let (exp, l1) = dot_f64_q8k(&oracle_rows[r], yb);
                        let tol = 1e-4 + 2e-6 * l1;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs R4-scalar"),
                            out_vnni[idx] as f64,
                            out_sca[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs f64 oracle"),
                            out_vnni[idx] as f64,
                            exp,
                            tol,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((ti << 10) | (m << 6) | idx) as u64,
                            &format!("{ty:?} M={m} R4-AVX512 vs raw"),
                            out_vnni[idx] as f64,
                            out_raw[idx] as f64,
                            tol,
                            1e-4,
                        )?;
                    }
                }
            }
            checks += 1;
        }
    }

    let rates = PrefillSplitRates::for_workers(12, 11.5);
    let edge_rates = PrefillSplitRates::for_workers(0, f64::NAN);
    let n_cold = rng.range_usize(16, 96);
    let blob_bytes = 2_600_000usize;
    let mut cold: Vec<(usize, usize)> = Vec::with_capacity(n_cold);
    for idx in 0..n_cold {
        let rows = if rng.chance(1, 5) {
            rng.range_usize(33, 128)
        } else {
            rng.range_usize(1, 32)
        };
        cold.push((idx * 3 + 1, rows));
    }
    let (cpu_eids, gpu_eids) = plan_minimax_cpu_prefill_split(&cold, blob_bytes, rates);
    let mut seen_eids = BTreeSet::new();
    let mut row_map = std::collections::BTreeMap::new();
    for &(eid, r) in &cold {
        row_map.insert(eid, r);
    }
    let mut disjoint_complete = cpu_eids.len() + gpu_eids.len() == cold.len();
    let mut cpu_rows_sum = 0usize;
    let mut cpu_max_row = 0usize;
    let mut cpu_sorted = true;
    let mut prev_pair = (0usize, 0usize);
    for &eid in &cpu_eids {
        disjoint_complete &= seen_eids.insert(eid);
        let r = *row_map.get(&eid).unwrap_or(&usize::MAX);
        cpu_rows_sum += r;
        cpu_max_row = cpu_max_row.max(r);
        if (r, eid) < prev_pair {
            cpu_sorted = false;
        }
        prev_pair = (r, eid);
    }
    let mut min_elig_gpu_row = usize::MAX;
    for &eid in &gpu_eids {
        disjoint_complete &= seen_eids.insert(eid);
        let r = *row_map.get(&eid).unwrap_or(&usize::MAX);
        if r <= rates.max_rows_per_expert {
            min_elig_gpu_row = min_elig_gpu_row.min(r);
        }
    }
    let mut elig_rows: Vec<usize> = cold
        .iter()
        .filter(|&&(_, r)| r <= rates.max_rows_per_expert)
        .map(|&(_, r)| r)
        .collect();
    elig_rows.sort_unstable();
    let mut oracle_k = 0usize;
    let mut oracle_best = (n_cold as f64) * (blob_bytes as f64) / rates.card_bytes_per_ms;
    let mut cum_r = 0usize;
    for (i, &r) in elig_rows.iter().enumerate() {
        cum_r += r;
        if cum_r > rates.max_total_cpu_rows {
            break;
        }
        let k = i + 1;
        let t_g = ((n_cold - k) as f64) * (blob_bytes as f64) / rates.card_bytes_per_ms;
        let t_c = (k as f64) * (blob_bytes as f64) / rates.cpu_bytes_per_ms
            + (cum_r as f64) * rates.cpu_ms_per_row;
        let ms = t_g.max(t_c);
        if ms < oracle_best {
            oracle_best = ms;
            oracle_k = k;
        }
    }
    let mut faster_cpu = rates;
    faster_cpu.cpu_bytes_per_ms *= 1.5;
    let mut faster_card = rates;
    faster_card.card_bytes_per_ms *= 1.5;
    let k_base = minimax_cpu_take_count(rates, blob_bytes as f64, n_cold, &elig_rows);
    let k_fast_cpu = minimax_cpu_take_count(faster_cpu, blob_bytes as f64, n_cold, &elig_rows);
    let k_fast_card = minimax_cpu_take_count(faster_card, blob_bytes as f64, n_cold, &elig_rows);
    let empty_split = plan_minimax_cpu_prefill_split(&[], blob_bytes, rates);
    let nan_take = minimax_cpu_take_count(rates, f64::NAN, n_cold, &elig_rows);
    check_invariant(
        SUITE,
        scenario,
        seed,
        30,
        edge_rates.cpu_bytes_per_ms > 0.0
            && edge_rates.card_bytes_per_ms > 0.0
            && disjoint_complete
            && seen_eids.len() == cold.len()
            && cpu_sorted
            && cpu_max_row <= rates.max_rows_per_expert
            && cpu_rows_sum <= rates.max_total_cpu_rows
            && cpu_max_row <= min_elig_gpu_row
            && cpu_eids.len() == oracle_k
            && k_base == oracle_k
            && k_fast_cpu >= k_base
            && k_fast_card <= k_base
            && empty_split.0.is_empty()
            && empty_split.1.is_empty()
            && nan_take == 0,
        "plan_minimax_cpu_prefill_split matches pure-f64 minimax oracle, respects row caps, orders fewest-rows-first, and is monotonic in CPU/PCIe BW",
        || {
            format!(
                "disjoint={disjoint_complete} sorted={cpu_sorted} k=({},{oracle_k}) mono=({k_fast_card}<={k_base}<={k_fast_cpu}) rows=({cpu_max_row},{cpu_rows_sum})",
                cpu_eids.len()
            )
        },
    )?;
    checks += 1;

    let r_embd = 256usize;
    let r_nb = r_embd / QK8_1;
    let r_exp = 32usize;
    let r_tok = 3usize;
    let mut w_f32 = vec![0.0f32; r_exp * r_embd];
    for v in &mut w_f32 {
        *v = rng.signed_f32(0.5);
    }
    let mut x_f32 = vec![0.0f32; r_tok * r_embd];
    for v in &mut x_f32 {
        *v = rng.signed_f32(0.8);
    }
    let dom_e = rng.next_usize(r_exp);
    for j in 0..r_embd {
        w_f32[dom_e * r_embd + j] = x_f32[j] * 0.75;
    }
    let mut rq = vec![0u8; r_exp * (r_embd / 2)];
    let mut rs = vec![0.0f32; r_exp * r_nb];
    for e in 0..r_exp {
        let src_row = &w_f32[e * r_embd..(e + 1) * r_embd];
        let q_row = &mut rq[e * (r_embd / 2)..(e + 1) * (r_embd / 2)];
        let s_row = &mut rs[e * r_nb..(e + 1) * r_nb];
        for b in 0..r_nb {
            let src = &src_row[b * QK8_1..(b + 1) * QK8_1];
            let mut amax = 0.0f32;
            for &v in src {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let sc = amax / 7.0f32;
            s_row[b] = sc;
            let isc = if sc > 0.0 { 1.0f32 / sc } else { 0.0 };
            let dst = &mut q_row[b * 16..(b + 1) * 16];
            for j in 0..16 {
                let q0 = ((src[j] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                let q1 = ((src[j + 16] * isc).round_ties_even() as i32 + 8).clamp(0, 15) as u8;
                dst[j] = q0 | (q1 << 4);
            }
        }
    }
    let mut x_q8 = vec![BlockQ8_1::default(); r_tok * r_nb];
    for t in 0..r_tok {
        quantize_row_q8_1(&x_f32[t * r_embd..(t + 1) * r_embd], &mut x_q8[t * r_nb..(t + 1) * r_nb]);
    }
    let mut dot_ab = 0.0f64;
    let mut norm_a2 = 0.0f64;
    let mut norm_b2 = 0.0f64;
    let mut err2 = 0.0f64;
    let mut top1_tok0 = 0usize;
    let mut top1_val = f64::NEG_INFINITY;
    for t in 0..r_tok {
        let xr = &x_q8[t * r_nb..(t + 1) * r_nb];
        let xf = &x_f32[t * r_embd..(t + 1) * r_embd];
        for e in 0..r_exp {
            let r_q = &rq[e * (r_embd / 2)..(e + 1) * (r_embd / 2)];
            let r_s = &rs[e * r_nb..(e + 1) * r_nb];
            let mut q4_sum = 0.0f32;
            for b in 0..r_nb {
                let sw = r_s[b];
                let q16 = &r_q[b * 16..b * 16 + 16];
                let xb = &xr[b];
                let mut isum = 0i32;
                for j in 0..16 {
                    let byte = q16[j];
                    isum += (byte & 0x0f) as i32 * xb.qs[j] as i32;
                    isum += (byte >> 4) as i32 * xb.qs[j + 16] as i32;
                }
                q4_sum += sw * (xb.d * isum as f32 - 8.0 * xb.hx);
            }
            let mut ref_sum = 0.0f64;
            for j in 0..r_embd {
                ref_sum += (w_f32[e * r_embd + j] as f64) * (xf[j] as f64);
            }
            let got = q4_sum as f64;
            dot_ab += got * ref_sum;
            norm_a2 += got * got;
            norm_b2 += ref_sum * ref_sum;
            err2 += (got - ref_sum) * (got - ref_sum);
            if t == 0 && got > top1_val {
                top1_val = got;
                top1_tok0 = e;
            }
        }
    }
    let cos_sim = dot_ab / (norm_a2.sqrt() * norm_b2.sqrt()).max(1e-12);
    let rel_l2 = (err2 / norm_b2.max(1e-12)).sqrt();
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        cos_sim >= 0.985 && rel_l2 <= 0.16 && top1_tok0 == dom_e,
        "RouterWarmTable Q4xQ8_1 dot formula maintains >=0.985 cosine similarity, <=0.16 rel_l2, and exact top-1 expert hit",
        || format!("cos={cos_sim:.5} rel_l2={rel_l2:.5} top1={top1_tok0} dom={dom_e}"),
    )?;
    checks += 1;

    if is_heavy {
        let pool = Qwen4CpuPool::global(4);
        let d = 256usize;
        let ff = 512usize;
        let n_exp = 4usize;
        let g_buf = make_quant_matrix(&mut rng, GgmlType::IQ2_S, n_exp * ff, d);
        let u_buf = make_quant_matrix(&mut rng, GgmlType::IQ3_S, n_exp * ff, d);
        let d_buf = make_quant_matrix(&mut rng, GgmlType::IQ4_NL, n_exp * d, ff);
        let g_rb = GgmlType::IQ2_S.nbytes(d).unwrap();
        let u_rb = GgmlType::IQ3_S.nbytes(d).unwrap();
        let d_rb = GgmlType::IQ4_NL.nbytes(ff).unwrap();
        let g_mat = ff * g_rb;
        let u_mat = ff * u_rb;
        let d_mat = d * d_rb;
        let mut moe = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            n_exp,
            2,
            GgmlType::IQ2_S,
            g_buf.clone(),
            GgmlType::IQ3_S,
            u_buf.clone(),
            GgmlType::IQ4_NL,
            d_buf.clone(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 50, "OwnedCpuMoe m6", e))?;
        moe.dispatch.sync_warm_residency(|_, eid| eid == 0);
        for &nt in &[3usize, 6usize] {
            let x_batch: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(0.4)).collect();
            let mut jobs = Vec::with_capacity(nt * 2);
            for t in 0..nt {
                jobs.push((t, 0usize, 0.6f32));
                jobs.push((t, 1 + (t % (n_exp - 1)), 0.4f32));
            }
            let mut out_batch = vec![0.0f32; nt * d];
            moe.dispatch
                .eval_layer_batch(pool, 0, &x_batch, nt, &jobs, &mut out_batch);
            for t in 0..nt {
                let tok_jobs: Vec<(usize, f32)> = jobs
                    .iter()
                    .filter(|&&(jt, _, _)| jt == t)
                    .map(|&(_, e, w)| (e, w))
                    .collect();
                let mut out_m1 = vec![0.0f32; d];
                moe.dispatch.eval_layer_decode(
                    pool,
                    0,
                    &x_batch[t * d..(t + 1) * d],
                    &tok_jobs,
                    &mut out_m1,
                );
                let mut cached_ties: Option<Vec<(usize, Vec<(usize, f64)>)>> = None;
                for r in 0..d {
                    let got = out_batch[t * d + r] as f64;
                    let exp = out_m1[r] as f64;
                    if got.is_finite() && exp.is_finite() && (got - exp).abs() <= 2e-4 + 1e-4 * exp.abs() {
                        continue;
                    }
                    if cached_ties.is_none() {
                        let mut x_q8 = vec![BlockQ8K::default(); d / QK_K];
                        quantize_row_q8_k(&x_batch[t * d..(t + 1) * d], &mut x_q8);
                        let mut per_exp = Vec::new();
                        let mut mid_f32 = vec![0.0f32; ff];
                        for &(eid, wt) in &tok_jobs {
                            let g_exp = &g_buf[eid * g_mat..(eid + 1) * g_mat];
                            let u_exp = &u_buf[eid * u_mat..(eid + 1) * u_mat];
                            for k in 0..ff {
                                let gv = dot_row_q8_k_scalar(
                                    GgmlType::IQ2_S,
                                    &g_exp[k * g_rb..(k + 1) * g_rb],
                                    &x_q8,
                                );
                                let uv = dot_row_q8_k_scalar(
                                    GgmlType::IQ3_S,
                                    &u_exp[k * u_rb..(k + 1) * u_rb],
                                    &x_q8,
                                );
                                mid_f32[k] = (gv / (1.0f32 + (-gv).exp())) * uv;
                            }
                            let mut mid_q8 = vec![BlockQ8_1::default(); ff / QK8_1];
                            quantize_row_q8_1(&mid_f32, &mut mid_q8);
                            let mut ties = Vec::new();
                            for k in 0..ff {
                                let bd = mid_q8[k / QK8_1].d as f64;
                                if bd > 0.0 {
                                    let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                    if (frac - 0.5).abs() < 2e-2 {
                                        ties.push((k, (wt as f64).abs() * bd));
                                    }
                                }
                            }
                            if !ties.is_empty() {
                                per_exp.push((eid, ties));
                            }
                        }
                        cached_ties = Some(per_exp);
                    }
                    let mut tie_slack = 0.0f64;
                    if let Some(ref per_exp) = cached_ties {
                        for (eid, ties) in per_exp {
                            let d_exp = &d_buf[*eid * d_mat..(*eid + 1) * d_mat];
                            let dw = independent_dequant_f64(
                                GgmlType::IQ4_NL,
                                &d_exp[r * d_rb..(r + 1) * d_rb],
                                ff,
                            );
                            for &(k, scale_wt) in ties {
                                tie_slack += scale_wt * dw[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((50 + nt * 8 + t) << 8 | r) as u64,
                        &format!("OwnedCpuMoe eval_layer_batch nt={nt} tok={t} vs M=1 (4:1 taper)"),
                        got,
                        exp,
                        2e-4 + tie_slack,
                        1e-4,
                    )?;
                }
            }
            checks += 1;
        }
    }

    Ok(checks)
}

fn run_wave15_prefill_split_and_r4_span_diff(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "wave15_prefill_split_and_r4_span_diff";
    let mut rng = SimRng::new(seed ^ 0x57A1_5F02);
    let mut checks = 0u64;

    let d = 4096usize;
    let blob_bytes = 6usize * 1024 * 1024;
    let n_cold = 24 + rng.next_usize(40);
    let cold_counts: Vec<(usize, usize)> = (0..n_cold)
        .map(|i| (i * 2 + 1, 1 + rng.next_usize(64)))
        .collect();

    let mut large_m_zero_cpu = true;
    for &m in &[4096usize, 8192, 16384] {
        for &zc in &[false, true] {
            let rates = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, zc);
            let (cpu_eids, pcie_eids) =
                plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, rates);
            if !rates.disable_cpu
                || rates.max_rows_per_expert != 0
                || rates.max_total_cpu_rows != 0
                || !cpu_eids.is_empty()
                || pcie_eids.len() != cold_counts.len()
            {
                large_m_zero_cpu = false;
                break;
            }
        }
    }

    let mut small_m_ok = true;
    for &m in &[64usize, 256, 1024] {
        let r_copy = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, false);
        let r_zc = PrefillSplitRates::for_prefill_layer(12, 12.26, m, d, true);
        let (c_copy, p_copy) = plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, r_copy);
        let (c_zc, p_zc) = plan_minimax_cpu_prefill_split(&cold_counts, blob_bytes, r_zc);
        let mut union_zc = BTreeSet::new();
        for &eid in p_zc.iter().chain(c_zc.iter()) {
            union_zc.insert(eid);
        }
        if r_copy.disable_cpu
            || r_zc.disable_cpu
            || r_zc.cpu_xfer_d2h_ms <= 0.0
            || r_zc.cpu_xfer_h2d_ms <= 0.0
            || r_zc.card_bytes_per_ms <= r_copy.card_bytes_per_ms
            || p_zc.len() + c_zc.len() != cold_counts.len()
            || union_zc.len() != cold_counts.len()
            || p_copy.len() + c_copy.len() != cold_counts.len()
            || c_zc.len() > c_copy.len()
        {
            small_m_ok = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        large_m_zero_cpu && small_m_ok,
        "PrefillSplitRates::for_prefill_layer routes m>=4096 to 0% CPU MoE and keeps zero-copy R4 <= copy CPU share at small m",
        || format!("large_m_zero_cpu={large_m_zero_cpu} small_m_ok={small_m_ok}"),
    )?;
    checks += 1;

    let sp_m = 4096usize;
    let sp_max_u = 1024usize;
    let sp_stride = 4usize * 1024 * 1024;
    let sp_d = 4096usize;
    let sp_workers = 12usize;
    let sp_pcie = 12.26f64;
    let mut sparse_vecs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    let n_small = 18 + rng.next_usize(12);
    for i in 0..n_small {
        let n_rows = 2 + rng.next_usize(6);
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let tok = rng.next_usize(256);
            let w = 0.05 + rng.next_f32() * 0.9;
            rows.push((tok, w));
        }
        sparse_vecs.push((i * 2, rows));
    }
    for j in 0..48usize {
        let n_rows = 40 + rng.next_usize(40);
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let tok = rng.next_usize(sp_m);
            rows.push((tok, 0.25));
        }
        sparse_vecs.push((200 + j, rows));
    }
    let sparse_refs: Vec<(usize, &[(usize, f32)])> = sparse_vecs
        .iter()
        .map(|(eid, v)| (*eid, v.as_slice()))
        .collect();
    let plan = plan_sparse_cpu_prefill_offload(
        &sparse_refs,
        sp_m,
        sp_max_u,
        sp_stride,
        sp_d,
        sp_workers,
        sp_pcie,
    );
    let idx_sorted = plan.cpu_cold_indices.windows(2).all(|w| w[0] < w[1])
        && plan.cpu_cold_indices.iter().all(|&ci| ci < sparse_refs.len())
        && !plan.cpu_cold_indices.is_empty()
        && plan.cpu_cold_indices.len() < sparse_refs.len();
    let uniq_sorted = plan.unique_tokens.windows(2).all(|w| w[0] < w[1])
        && plan
            .unique_tokens
            .iter()
            .all(|&t| t >= 0 && (t as usize) < sp_m)
        && plan.unique_tokens.len() <= (sp_m / 2).min(sp_max_u);
    let saved_bytes = plan.cpu_cold_indices.len() * sp_stride;
    let u_bytes = plan.unique_tokens.len() * sp_d * 4;
    let net_pcie_ok = saved_bytes > u_bytes * 2;
    let rem_cold = sparse_refs.len() - plan.cpu_cold_indices.len();
    let pcie_b_per_ms = sp_pcie * 1.0e6;
    let rem_dma_ms = (rem_cold as f64) * (sp_stride as f64) / pcie_b_per_ms;
    let d2h_ms = (u_bytes as f64) * 1.15 / pcie_b_per_ms;
    let cpu_b_per_ms = ((sp_workers as f64) * 5.0).min(56.0) * 1.0e6;
    let cpu_ms = (saved_bytes as f64) / cpu_b_per_ms + (plan.remapped_jobs.len() as f64) * 0.015;
    let cpu_budget_ok = d2h_ms + cpu_ms <= 0.85 * rem_dma_ms + 1e-6;

    let mut expected_jobs: Vec<(usize, usize, u32)> = Vec::new();
    for &ci in &plan.cpu_cold_indices {
        let (eid, toks) = sparse_refs[ci];
        for &(t, w) in toks {
            if t < sp_m {
                expected_jobs.push((t, eid, w.to_bits()));
            }
        }
    }
    let mut got_jobs: Vec<(usize, usize, u32)> = Vec::with_capacity(plan.remapped_jobs.len());
    let mut remap_in_bounds = true;
    for &(compact_idx, eid, w) in &plan.remapped_jobs {
        if compact_idx >= plan.unique_tokens.len() {
            remap_in_bounds = false;
            break;
        }
        got_jobs.push((plan.unique_tokens[compact_idx] as usize, eid, w.to_bits()));
    }
    expected_jobs.sort_unstable();
    got_jobs.sort_unstable();
    let remap_exact = remap_in_bounds && got_jobs == expected_jobs;

    let mut dense_vecs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    for i in 0..8usize {
        let rows: Vec<(usize, f32)> = (0..512).map(|t| ((i * 512 + t) % sp_m, 0.5)).collect();
        dense_vecs.push((i, rows));
    }
    let dense_refs: Vec<(usize, &[(usize, f32)])> = dense_vecs
        .iter()
        .map(|(eid, v)| (*eid, v.as_slice()))
        .collect();
    let dense_plan = plan_sparse_cpu_prefill_offload(
        &dense_refs,
        sp_m,
        sp_max_u,
        sp_stride,
        sp_d,
        sp_workers,
        sp_pcie,
    );
    let edge_empty = plan_sparse_cpu_prefill_offload(&sparse_refs[..1], sp_m, sp_max_u, sp_stride, sp_d, sp_workers, sp_pcie)
        .cpu_cold_indices
        .is_empty()
        && plan_sparse_cpu_prefill_offload(&sparse_refs, sp_m, 0, sp_stride, sp_d, sp_workers, sp_pcie)
            .cpu_cold_indices
            .is_empty()
        && plan_sparse_cpu_prefill_offload(&sparse_refs, sp_m, sp_max_u, 0, sp_d, sp_workers, sp_pcie)
            .cpu_cold_indices
            .is_empty()
        && dense_plan.cpu_cold_indices.is_empty();
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        idx_sorted && uniq_sorted && net_pcie_ok && cpu_budget_ok && remap_exact && edge_empty,
        "plan_sparse_cpu_prefill_offload guarantees positive net PCIe margin, <=0.85x CPU budget, exact token remapping, and empty fallback on dense/edge inputs",
        || {
            format!(
                "idx={idx_sorted} uniq={uniq_sorted} pcie={net_pcie_ok} cpu={cpu_budget_ok} remap={remap_exact} edge={edge_empty} k={} u={}",
                plan.cpu_cold_indices.len(),
                plan.unique_tokens.len()
            )
        },
    )?;
    checks += 1;

    if is_heavy {
        let all_9: [(GgmlType, GgmlType, GgmlType); 3] = [
            (GgmlType::IQ3_S, GgmlType::IQ3_XXS, GgmlType::IQ4_XS),
            (GgmlType::IQ2_S, GgmlType::IQ2_XS, GgmlType::IQ2_XXS),
            (GgmlType::IQ1_M, GgmlType::IQ4_NL, GgmlType::Q2_0),
        ];
        let kd = 256usize;
        let ff = 256usize;
        let n_exp = 4usize;
        for (ti, &(g_ty, u_ty, d_ty)) in all_9.iter().enumerate() {
            let g_buf = make_quant_matrix(&mut rng, g_ty, n_exp * ff, kd);
            let u_buf = make_quant_matrix(&mut rng, u_ty, n_exp * ff, kd);
            let d_buf = make_quant_matrix(&mut rng, d_ty, n_exp * kd, ff);
            let moe = OwnedCpuMoe::new_synthetic_layer(
                kd, ff, n_exp, 2, g_ty, g_buf, u_ty, u_buf, d_ty, d_buf, true,
            )
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "build r4 moe", e))?;
            let store = moe.dispatch.r4_store().ok_or_else(|| {
                SimFailure::new(SUITE, scenario, seed, (10 + ti) as u64, "missing r4 store", "none")
            })?;
            let max_span = store.max_expert_r4_span_bytes();
            let g_exp_bytes = r4_matrix_bytes(g_ty, ff, kd).unwrap();
            let u_exp_bytes = r4_matrix_bytes(u_ty, ff, kd).unwrap();
            let d_exp_bytes = r4_matrix_bytes(d_ty, kd, ff).unwrap();
            let mut spans_ok = max_span > 0 && store.expert_r4_ptrs(0, n_exp).is_none();
            for eid in 0..n_exp {
                let Some(sp) = store.expert_r4_ptrs(0, eid) else {
                    spans_ok = false;
                    break;
                };
                let base = sp.base as usize;
                let g_addr = sp.gate as usize;
                let u_addr = sp.up as usize;
                let d_addr = sp.down as usize;
                if base == 0
                    || base % 256 != 0
                    || g_addr != base
                    || sp.up_off % 256 != 0
                    || sp.down_off % 256 != 0
                    || u_addr != base + sp.up_off
                    || d_addr != base + sp.down_off
                    || sp.gate_bytes != g_exp_bytes
                    || sp.up_bytes != u_exp_bytes
                    || sp.down_bytes != d_exp_bytes
                    || sp.up_off < sp.gate_bytes
                    || sp.down_off < sp.up_off + sp.up_bytes
                    || sp.down_off + sp.down_bytes > sp.total_bytes
                    || sp.total_bytes % 256 != 0
                    || sp.total_bytes > max_span
                    || sp.gate_ty != g_ty
                    || sp.up_ty != u_ty
                    || sp.down_ty != d_ty
                    || sp.pinned
                {
                    spans_ok = false;
                    break;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                (10 + ti) as u64,
                spans_ok,
                "R4ExpertStore::expert_r4_ptrs exposes contiguous 256B-aligned (gate,up,down) spans for all 9 R4 quants",
                || format!("triad=({g_ty:?},{u_ty:?},{d_ty:?}) max_span={max_span}"),
            )?;
            checks += 1;
        }
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_all_16_quants_and_q8_act_diff(seed)?;
        checks += run_r4_unrepack_roundtrip_diff(seed)?;
        checks += run_wave13_m4_m8_and_dflash2_diff(seed, is_heavy)?;
        checks += run_wave14_dflash2_causal_vocab_m3_m6_minimax_diff(seed, is_heavy)?;
        checks += run_wave15_prefill_split_and_r4_span_diff(seed, is_heavy)?;
        checks += run_hc_split_vs_fused_diff(seed)?;
        checks += run_qsa_imrope_1m_and_indexer_diff(seed, is_heavy)?;
        checks += run_ple_3gram_table_and_dilated_conv_diff(seed)?;
        if is_heavy {
            checks += run_r4_vs_raw_and_avx512_vs_scalar_diff(seed)?;
            checks += run_cpu_moe_mixed_quant_diff(seed)?;
            checks += run_gdn_step_vs_chunked_wy_diff(seed)?;
            checks += run_output_hc_and_mtp_oracle_diff(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
