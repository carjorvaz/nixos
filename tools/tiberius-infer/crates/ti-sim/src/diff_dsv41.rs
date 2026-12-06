use std::collections::BTreeSet;
use std::io::Write;

use ti_dsv41::config::Dsv41Config;
use ti_dsv41::cpu_iq::repack_r4::{AlignedR4Buf, BlockIq1MR4Nolut, BlockIq2SR4, BlockIq3XxsR4};
use ti_dsv41::cpu_iq::{
    avx512_parity_signs_u64, avx512_r4_gather_vs_scalar, avx512_raw_gather_vs_scalar, dot_row_mt,
    matmul_r4_m1, matmul_r4_m1_ext, matmul_r4_packed, matmul_r4_packed_ext, matmul_r4_scalar,
    matmul_r4_scalar_ext, matmul_rows_m1_slice, matmul_rows_mt, matmul_rows_packed, Dsv41CpuPool,
};
use ti_dsv41::dspark::{
    argmax_f32_fast, build_dspark_block_inputs, decode_markov_row_f32, dequantize_row_q2_k,
    dot_q2_k_q8_k_mt, dot_q2_k_q8_k_mt_scalar, eval_confidence_head,
    eval_dspark_q2_k_layer_raw_and_r4, eval_routed_expert_dspark_mt, f32_to_f16,
    matmul_q2_k_r4_packed_safe, matmul_q2_k_r4_scalar_safe, plan_dspark_kv_injection,
    pool_mhc_mean, repack_q2_k_r4_safe, repack_q8_0_grouped_to_soa_into, repack_q8_0_to_f16_into,
    repack_q8_0_to_soa_into, sample_compact_draft_candidates, BlockQ2KR4,
    DsparkConfidenceScheduler, LiveVerifyCostTracker, PrunedDraftVocab, TargetEntropyGate,
    BLOCK_Q2_K_BYTES, DSPARK_BLOCK_SIZE, DSPARK_KV_RING_BYTES, DSPARK_LOGIT_COMPACT_CAP,
    DSPARK_NOISE_TOKEN_ID,
};
use ti_dsv41::engram::{engram_hash_sequence, gather_engram_rows_f32, gather_engram_rows_pread};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::moe::{CpuMoeExperts, OwnedCpuMoe};
use ti_dsv41::quants::{
    dequantize_row_iq1_m, dequantize_row_iq2_s, dequantize_row_iq2_xs, dequantize_row_iq2_xxs,
    dequantize_row_iq3_xxs, dequantize_row_iq4_nl, dequantize_row_q8_0, dot_iq1_m_q8_k_scalar,
    dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k_scalar,
    dot_iq3_xxs_q8_k_scalar, f16_to_f32, quantize_row_q8_k, quantize_row_q8_k_scalar, BlockQ8K,
    IQ1M_DELTA, QK_K,
};
use ti_dsv41::suffix::{VerifyCostModel, SUFFIX_MAX_K};
use ti_dsv41::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use ti_dsv41::vcache::align_page_range;
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};

use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempFileGuard,
};

const SUITE: &str = "diff_dsv41";

fn oracle_f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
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

fn independent_dequant_iq2_xxs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 66..(i + 1) * 66];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let aux8 = aux0.to_le_bytes();
            let db = d * (0.5 + ((aux1 >> 28) as f64)) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

fn independent_dequant_iq2_xs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 74..(i + 1) * 74];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let db0 = d * (0.5 + ((sc & 0x0f) as f64)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f64)) * 0.25;
            for l in 0..4 {
                let q = u16::from_le_bytes([
                    qs_bytes[ib32 * 8 + l * 2],
                    qs_bytes[ib32 * 8 + l * 2 + 1],
                ]);
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    let s = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

fn independent_dequant_iq1_m_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 56..(i + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = oracle_f16_to_f64(scale_u16);
        let mut y = i * QK_K;
        for ib in 0..8 {
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let qh = &qh_all[ib * 2..ib * 2 + 2];
            let shift_base = 6 * (ib % 2);
            let dl1 = d * (2 * ((sc[ib / 2] >> shift_base) & 0x7) + 1) as f64;
            let dl2 = d * (2 * ((sc[ib / 2] >> (shift_base + 3)) & 0x7) + 1) as f64;
            let idx = [
                (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[0] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[1] & 0x08) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
                if (qh[1] & 0x80) != 0 { -(IQ1M_DELTA as f64) } else { IQ1M_DELTA as f64 },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                for j in 0..8 {
                    out[y + j] = dl * ((grid[j] as i8 as f64) + delta[l]);
                }
                y += 8;
            }
        }
    }
    out
}

fn independent_dequant_iq2_s_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 82..(i + 1) * 82];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let sc = scales[ib32];
            let db0 = d * (0.5 + ((sc & 0x0f) as f64)) * 0.25;
            let db1 = d * (0.5 + ((sc >> 4) as f64)) * 0.25;
            for l in 0..4 {
                let idx = (qs[ib32 * 4 + l] as usize) | ((((qh[ib32] >> (2 * l)) & 3) as usize) << 8);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sgn = signs[ib32 * 4 + l];
                let db = if l < 2 { db0 } else { db1 };
                for j in 0..8 {
                    let s = if (sgn & (1u8 << j)) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (grid[j] as f64) * s;
                }
                y += 8;
            }
        }
    }
    out
}

fn independent_dequant_iq3_xxs_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for i in 0..nb {
        let blk = &raw[i * 98..(i + 1) * 98];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        let aux = &blk[66..98];
        let mut y = i * QK_K;
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                aux[ib32 * 4],
                aux[ib32 * 4 + 1],
                aux[ib32 * 4 + 2],
                aux[ib32 * 4 + 3],
            ]);
            let db = d * (0.5 + ((aux32 >> 28) as f64)) * 0.5;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[ib32 * 8 + l * 2 + 1] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[y + j] = db * (g1[j] as f64) * s1;
                    let s2 = if (signs & KMASK_IQ2XS[4 + j]) != 0 { -1.0 } else { 1.0 };
                    out[y + 4 + j] = db * (g2[j] as f64) * s2;
                }
                y += 8;
            }
        }
    }
    out
}

fn independent_dequant_q2_k_f64(raw: &[u8], nb: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nb * QK_K];
    for b in 0..nb {
        let blk = &raw[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = oracle_f16_to_f64(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = oracle_f16_to_f64(u16::from_le_bytes([blk[82], blk[83]]));
        let dst = &mut out[b * QK_K..(b + 1) * QK_K];
        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in (0..8).step_by(2) {
                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f64);
                let ml0 = dmin * ((sc0 >> 4) as f64);
                for l in 0..16 {
                    dst[y_off + l] = dl0 * (((q[l] >> shift) & 3) as f64) - ml0;
                }
                y_off += 16;
                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f64);
                let ml1 = dmin * ((sc1 >> 4) as f64);
                for l in 0..16 {
                    dst[y_off + l] = dl1 * (((q[16 + l] >> shift) & 3) as f64) - ml1;
                }
                y_off += 16;
            }
        }
    }
    out
}

fn dot_f64_with_q8k(w_f64: &[f64], yq: &[BlockQ8K]) -> f64 {
    let mut acc = 0.0f64;
    for (b, blk) in yq.iter().enumerate() {
        let dy = blk.d as f64;
        for j in 0..QK_K {
            acc += w_f64[b * QK_K + j] * dy * (blk.qs[j] as f64);
        }
    }
    acc
}

fn make_random_iq_row(ty: GgmlType, nb: usize, rng: &mut SimRng) -> Vec<u8> {
    let bsz = match ty {
        GgmlType::IQ2_XXS => 66,
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ1_M => 56,
        _ => unreachable!(),
    };
    let mut raw = vec![0u8; nb * bsz];
    for i in 0..nb {
        let blk = &mut raw[i * bsz..(i + 1) * bsz];
        match ty {
            GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS => {
                let d16 = 0x2200u16.wrapping_add((rng.next_u32() & 0x03FF) as u16);
                blk[0..2].copy_from_slice(&d16.to_le_bytes());
                for b in &mut blk[2..] {
                    *b = rng.next_u8();
                }
            }
            GgmlType::IQ1_M => {
                for b in blk.iter_mut() {
                    *b = rng.next_u8();
                }
                for s in 0..4 {
                    blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x20;
                }
            }
            _ => unreachable!(),
        }
    }
    raw
}

fn run_iq_quants_and_dot_mt_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq_dequant_dot_mt_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0001);
    let mut checks = 0u64;

    let mut x_edge = vec![0.0f32; QK_K * 4];
    for i in 0..QK_K {
        x_edge[i] = rng.signed_f32(2.3);
    }
    for i in 0..QK_K {
        x_edge[2 * QK_K + i] = if i == 17 { -3.5 } else if i == 99 { 3.5 } else { rng.signed_f32(1.0) };
    }
    for i in 0..QK_K {
        x_edge[3 * QK_K + i] = ((i as i32) - 128) as f32 * 0.0125;
    }
    let mut ref_q = vec![BlockQ8K::default(); 4];
    let mut fast_q = vec![BlockQ8K::default(); 4];
    quantize_row_q8_k_scalar(&x_edge, &mut ref_q);
    quantize_row_q8_k(&x_edge, &mut fast_q);
    for b in 0..4 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            b as u64,
            ref_q[b].d.to_bits() == fast_q[b].d.to_bits()
                && ref_q[b].qs == fast_q[b].qs
                && ref_q[b].bsums == fast_q[b].bsums,
            "quantize_row_q8_k matches scalar bit-exact on random/zero/tie/halfway blocks",
            || format!("block={b} d_ref={} d_fast={}", ref_q[b].d, fast_q[b].d),
        )?;
    }
    checks += 4;

    let nb = rng.range_usize(1, 4);
    let n = nb * QK_K;
    let m = rng.range_usize(1, 4);
    let mut y_vecs = Vec::with_capacity(m);
    for _ in 0..m {
        let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.5)).collect();
        let mut q = vec![BlockQ8K::default(); nb];
        quantize_row_q8_k(&x, &mut q);
        y_vecs.push(q);
    }
    let y_refs: Vec<&[BlockQ8K]> = y_vecs.iter().map(|v| v.as_slice()).collect();

    for (t_idx, ty) in [
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ1_M,
    ]
    .iter()
    .copied()
    .enumerate()
    {
        let raw = make_random_iq_row(ty, nb, &mut rng);
        let mut deq_got = vec![0.0f32; n];
        let deq_oracle = match ty {
            GgmlType::IQ2_XXS => {
                dequantize_row_iq2_xxs(&raw, &mut deq_got);
                independent_dequant_iq2_xxs_f64(&raw, nb)
            }
            GgmlType::IQ2_XS => {
                dequantize_row_iq2_xs(&raw, &mut deq_got);
                independent_dequant_iq2_xs_f64(&raw, nb)
            }
            GgmlType::IQ2_S => {
                dequantize_row_iq2_s(&raw, &mut deq_got);
                independent_dequant_iq2_s_f64(&raw, nb)
            }
            GgmlType::IQ3_XXS => {
                dequantize_row_iq3_xxs(&raw, &mut deq_got);
                independent_dequant_iq3_xxs_f64(&raw, nb)
            }
            GgmlType::IQ1_M => {
                dequantize_row_iq1_m(&raw, &mut deq_got);
                independent_dequant_iq1_m_f64(&raw, nb)
            }
            _ => unreachable!(),
        };
        for j in 0..n {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                t_idx as u64,
                &format!("{ty:?} dequant vs independent f64 oracle"),
                deq_got[j] as f64,
                deq_oracle[j],
                1e-6,
                1e-6,
            )?;
        }

        let mut mt_out = vec![0.0f32; m];
        dot_row_mt(ty, &raw, &y_refs, &mut mt_out);
        for t in 0..m {
            let sc = match ty {
                GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(&raw, y_refs[t]),
                GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(&raw, y_refs[t]),
                _ => unreachable!(),
            };
            let oracle_dot = dot_f64_with_q8k(&deq_oracle, y_refs[t]);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (t_idx * 10 + t) as u64,
                &format!("{ty:?} dot_row_mt vs scalar"),
                mt_out[t] as f64,
                sc as f64,
                1e-3,
                1e-4,
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                (t_idx * 10 + t) as u64,
                &format!("{ty:?} dot_row_mt vs independent f64 oracle"),
                mt_out[t] as f64,
                oracle_dot,
                1e-3,
                1e-4,
            )?;
            checks += 2;
        }

        let nrows = [1usize, 3, 5, 13][rng.next_usize(4)];
        let rb = raw.len();
        let mut mat = Vec::with_capacity(nrows * rb);
        for _ in 0..nrows {
            mat.extend_from_slice(&raw);
        }
        let r4 = AlignedR4Buf::from_raw(ty, &mat, nrows, nb);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (t_idx + 50) as u64,
            !r4.is_empty() && (r4.as_ptr() as usize) % 64 == 0,
            "AlignedR4Buf::from_raw produces 64-byte aligned non-empty buffer",
            || format!("{ty:?} nrows={nrows} bytes={}", r4.len()),
        )?;
        checks += 1;
    }

    let mut raw_iq4nl = [0u8; 18];
    let d_bits = 0x3800u16;
    raw_iq4nl[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for j in 0..16 {
        raw_iq4nl[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    let mut f_iq4nl = [0.0f32; 32];
    dequantize_row_iq4_nl(&raw_iq4nl, &mut f_iq4nl);
    for j in 0..16 {
        check_close_f64(
            SUITE,
            scenario,
            seed,
            80,
            "IQ4_NL low nibble dequant",
            f_iq4nl[j] as f64,
            0.5 * (KVALUES_IQ4NL[j] as f64),
            1e-6,
            1e-6,
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            81,
            "IQ4_NL high nibble dequant",
            f_iq4nl[16 + j] as f64,
            0.5 * (KVALUES_IQ4NL[15 - j] as f64),
            1e-6,
            1e-6,
        )?;
    }
    checks += 2;

    Ok(checks)
}

fn run_dspark_math_and_q2_k_diff(seed: u64, run_expert: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_dspark_traps_and_q2_k_vs_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0002);
    let mut checks = 0u64;

    let d_mhc = rng.range_usize(4, 32);
    let hc_streams: Vec<f32> = (0..4 * d_mhc).map(|_| rng.signed_f32(5.0)).collect();
    let mut mean_got = vec![0.0f32; d_mhc];
    pool_mhc_mean(&hc_streams, 4, d_mhc, &mut mean_got);
    for j in 0..d_mhc {
        let exp = (0..4).map(|c| hc_streams[c * d_mhc + j] as f64).sum::<f64>() / 4.0;
        check_close_f64(SUITE, scenario, seed, 0, "pool_mhc_mean", mean_got[j] as f64, exp, 1e-5, 1e-5)?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_dspark_kv_injection(0, 4096, 128) == (3968, 3968, 128)
            && plan_dspark_kv_injection(50, 3, 128) == (0, 50, 3)
            && DSPARK_KV_RING_BYTES == 384 * 1024,
        "DSpark Trap #2 KV injection ring plan and exact 384 KiB budget",
        || "KV injection plan mismatch".to_string(),
    )?;

    let anchor = rng.range_i32(1, 50_000);
    let pos0 = rng.range_usize(0, 2000);
    let p0 = pos0 as i32;
    let (ids, pos) = build_dspark_block_inputs(anchor, pos0, DSPARK_NOISE_TOKEN_ID);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        ids == [anchor, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID, DSPARK_NOISE_TOKEN_ID]
            && pos == [p0, p0 + 1, p0 + 2, p0 + 3, p0 + 4],
        "DSpark Trap #3 block input noise mask layout",
        || format!("ids={ids:?} pos={pos:?}"),
    )?;

    let nh = rng.range_usize(2, 16);
    let ne = rng.range_usize(2, 16);
    let w_conf: Vec<f32> = (0..nh + ne).map(|_| rng.signed_f32(1.0)).collect();
    let h_conf: Vec<f32> = (0..nh).map(|_| rng.signed_f32(1.0)).collect();
    let e_conf: Vec<f32> = (0..ne).map(|_| rng.signed_f32(1.0)).collect();
    let conf_got = eval_confidence_head(&w_conf, &h_conf, &e_conf);
    let dot_ref: f64 = h_conf
        .iter()
        .enumerate()
        .map(|(i, &v)| (w_conf[i] as f64) * (v as f64))
        .sum::<f64>()
        + e_conf
            .iter()
            .enumerate()
            .map(|(i, &v)| (w_conf[nh + i] as f64) * (v as f64))
            .sum::<f64>();
    let conf_ref = 1.0 / (1.0 + (-dot_ref).exp());
    check_close_f64(SUITE, scenario, seed, 3, "eval_confidence_head vs f64 oracle", conf_got as f64, conf_ref, 1e-5, 1e-5)?;

    let mut mk_raw = Vec::new();
    for tok in 0..4usize {
        for r in 0..4usize {
            let v = (tok as f32) * 0.5 - (r as f32) * 0.25;
            mk_raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    }
    let mut mk_row = [0.0f32; 4];
    decode_markov_row_f32(&mk_raw, GgmlType::F16, 4, 4, 2, &mut mk_row).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "decode_markov_row_f32", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        mk_row == [1.0, 0.75, 0.5, 0.25],
        "Markov F16 row decode exact",
        || format!("got={mk_row:?}"),
    )?;
    checks += 5;

    let nb = rng.range_usize(1, 3);
    let k = nb * QK_K;
    let mut raw_row = vec![0u8; nb * BLOCK_Q2_K_BYTES];
    for b in 0..nb {
        let blk = &mut raw_row[b * BLOCK_Q2_K_BYTES..(b + 1) * BLOCK_Q2_K_BYTES];
        for i in 0..80 {
            blk[i] = rng.next_u8();
        }
        let d = f32_to_f16(0.03125 * (b as f32 + 1.0));
        let dmin = f32_to_f16(0.015625 * (b as f32 + 1.0));
        blk[80..82].copy_from_slice(&d.to_le_bytes());
        blk[82..84].copy_from_slice(&dmin.to_le_bytes());
    }
    let mut deq_got = vec![0.0f32; k];
    dequantize_row_q2_k(&raw_row, &mut deq_got);
    let deq_oracle = independent_dequant_q2_k_f64(&raw_row, nb);
    for i in 0..k {
        check_close_f64(SUITE, scenario, seed, 5, "Q2_K dequant vs f64 oracle", deq_got[i] as f64, deq_oracle[i], 1e-6, 1e-6)?;
    }

    let m = rng.range_usize(1, 5);
    let mut ys = vec![vec![BlockQ8K::default(); nb]; m];
    for t in 0..m {
        let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.0)).collect();
        quantize_row_q8_k(&x, &mut ys[t]);
    }
    let y_refs: Vec<&[BlockQ8K]> = ys.iter().map(|v| v.as_slice()).collect();
    let mut got_sc = vec![0.0f32; m];
    let mut got_fast = vec![0.0f32; m];
    dot_q2_k_q8_k_mt_scalar(&raw_row, &y_refs, &mut got_sc);
    dot_q2_k_q8_k_mt(&raw_row, &y_refs, &mut got_fast);
    for t in 0..m {
        let oracle = dot_f64_with_q8k(&deq_oracle, &ys[t]);
        check_close_f64(SUITE, scenario, seed, 6, "Q2_K scalar dot vs f64 oracle", got_sc[t] as f64, oracle, 1e-3, 1e-4)?;
        check_close_f64(SUITE, scenario, seed, 7, "Q2_K fast dot vs scalar", got_fast[t] as f64, got_sc[t] as f64, 1e-4, 1e-5)?;
    }
    checks += 3;

    if run_expert {
        let pool = Dsv41CpuPool::new(2);
        let n_embd = 256usize;
        let n_ff = 256usize;
        let mat_bytes = n_ff * BLOCK_Q2_K_BYTES;
        let gate_zero = vec![0u8; mat_bytes];
        let mut up_mat = vec![0u8; mat_bytes];
        let mut down_mat = vec![0u8; mat_bytes];
        for r in 0..n_ff {
            up_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
                .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
            down_mat[r * BLOCK_Q2_K_BYTES..(r + 1) * BLOCK_Q2_K_BYTES]
                .copy_from_slice(&raw_row[..BLOCK_Q2_K_BYTES]);
        }
        let m_exp = m.min(3);
        let y_sub: Vec<Vec<BlockQ8K>> = ys[..m_exp].iter().map(|v| v[..1].to_vec()).collect();
        let mut out_down = vec![0.0f32; m_exp * n_embd];
        eval_routed_expert_dspark_mt(
            &pool,
            n_embd,
            n_ff,
            GgmlType::Q2_K,
            &gate_zero,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &down_mat,
            10.0,
            &y_sub,
            &mut out_down,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "eval_routed_expert_dspark_mt zero", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            out_down.iter().all(|&v| v.abs() < 1e-6),
            "zero gate yields zero SwiGLU expert output",
            || "non-zero output on zero gate".to_string(),
        )?;

        eval_routed_expert_dspark_mt(
            &pool,
            n_embd,
            n_ff,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &up_mat,
            GgmlType::Q2_K,
            &down_mat,
            10.0,
            &y_sub,
            &mut out_down,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "eval_routed_expert_dspark_mt nonzero", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            out_down.iter().all(|v| v.is_finite()) && out_down.iter().any(|&v| v.abs() > 1e-6),
            "non-zero Q2_K DSpark routed expert produces finite non-zero output",
            || "unexpected non-finite or all-zero output".to_string(),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn dummy_dsv41_engram_cfg(rng: &mut SimRng) -> Dsv41Config {
    let mut token_map = vec![10i32, 11, 2, -1, 40];
    for _ in 0..8 {
        if rng.chance(1, 5) {
            token_map.push(-1);
        } else {
            token_map.push(rng.range_i32(50, 200));
        }
    }
    Dsv41Config {
        block_count: 40,
        n_embd: 5120,
        context_length: 1048576,
        n_head: 64,
        n_head_kv: 1,
        n_embd_head_k: 512,
        n_embd_head_v: 512,
        n_rot: 64,
        n_lora_q: 1280,
        o_lora_rank: 1024,
        o_group_count: 8,
        sliding_window: 128,
        n_expert: 384,
        n_expert_used: 6,
        n_expert_shared: 1,
        n_ff_exp: 2304,
        expert_gating_func: 4,
        expert_weights_scale: 1.5,
        expert_weights_norm: true,
        swiglu_clamp_exp: vec![10.0; 40],
        swiglu_clamp_shexp: vec![10.0; 40],
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0 / 16.0,
        rope_orig_ctx: 65536,
        yarn_beta_fast: 32.0,
        yarn_beta_slow: 1.0,
        rms_eps: 1e-20,
        indexer_head_count: 32,
        indexer_key_length: 128,
        indexer_top_k: 512,
        compress_ratios: vec![0; 43],
        compress_rope_freq_base: 160000.0,
        kv_src: vec![-1; 40],
        topk_src: vec![-1; 40],
        cand_src: 20,
        cand_topk_blocks: 2048,
        cand_block_size: 8,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        ple_layers: vec![1, 14],
        ple_ngram_size: 4,
        ple_heads_per_ngram: 2,
        ple_head_dim: 256,
        ple_n_heads: 6,
        ple_layer_multipliers: vec![101, 203, 307, 409, 503, 607, 709, 809],
        ple_head_offsets: vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
        ple_head_vocab_sizes: vec![97, 89, 83, 79, 73, 71, 67, 61, 59, 53, 47, 43],
        engram_pad_token_id: 2,
        engram_token_map: token_map,
    }
}

fn run_dsv41_engram_diff(seed: u64, run_pread: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_engram_hash_and_iq4_nl_gather";
    let mut rng = SimRng::new(seed ^ 0xD541_0003);
    let cfg = dummy_dsv41_engram_cfg(&mut rng);
    let seq_len = rng.range_usize(6, 20);
    let mut tokens = vec![3i32, 4, 0, 1];
    while tokens.len() < seq_len {
        tokens.push(rng.range_i32(0, cfg.engram_token_map.len() as i32 - 1));
    }

    let mut out = vec![0u32; seq_len * cfg.ple_n_heads];
    engram_hash_sequence(&cfg, 0, &tokens, 0, &mut out);

    let pad_cid = cfg.engram_token_map[cfg.engram_pad_token_id] as u64;
    let mult = &cfg.ple_layer_multipliers[0..cfg.ple_ngram_size];
    for pos in 0..seq_len {
        let mut slots = vec![pad_cid; cfg.ple_ngram_size];
        let mut blocked = false;
        for g in 0..cfg.ple_ngram_size {
            if blocked || pos < g {
                slots[g] = pad_cid;
                continue;
            }
            let tid = tokens[pos - g];
            let cid = if tid >= 0 && (tid as usize) < cfg.engram_token_map.len() {
                cfg.engram_token_map[tid as usize]
            } else {
                -1
            };
            if cid < 0 {
                blocked = true;
                slots[g] = pad_cid;
            } else {
                slots[g] = cid as u64;
            }
        }
        let mut h = slots[0].wrapping_mul(mult[0]);
        for n in 2..=cfg.ple_ngram_size {
            h ^= slots[n - 1].wrapping_mul(mult[n - 1]);
            for k in 0..cfg.ple_heads_per_ngram {
                let h_idx = (n - 2) * cfg.ple_heads_per_ngram + k;
                let exp = (h % (cfg.ple_head_vocab_sizes[h_idx] as u64)) as u32
                    + cfg.ple_head_offsets[h_idx];
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    pos as u64,
                    out[pos * cfg.ple_n_heads + h_idx] == exp,
                    "dsv41 engram_hash_sequence matches independent blocked-propagation oracle",
                    || {
                        format!(
                            "pos={pos} head={h_idx} got={} exp={exp}",
                            out[pos * cfg.ple_n_heads + h_idx]
                        )
                    },
                )?;
            }
        }
    }

    let mut tbl = vec![0u8; 8 * 144];
    for row in 0..8usize {
        let r = &mut tbl[row * 144..(row + 1) * 144];
        for b in 0..8usize {
            let blk = &mut r[b * 18..(b + 1) * 18];
            let d16 = 0x3800u16 + (row as u16) * 16 + (b as u16);
            blk[0..2].copy_from_slice(&d16.to_le_bytes());
            for k in 2..18 {
                blk[k] = rng.next_u8();
            }
        }
    }
    let ids: Vec<u32> = (0..64).map(|_| rng.next_usize(8) as u32).collect();
    let mut gathered = vec![0.0f32; ids.len() * 256];
    gather_engram_rows_f32(&tbl, 256, &ids, &mut gathered);
    for (qi, &rid) in ids.iter().enumerate() {
        let row_bytes = &tbl[(rid as usize) * 144..(rid as usize + 1) * 144];
        for b in 0..8usize {
            let blk = &row_bytes[b * 18..(b + 1) * 18];
            let d = oracle_f16_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..16 {
                let lo = KVALUES_IQ4NL[(blk[2 + j] & 0x0f) as usize] as f64;
                let hi = KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f64;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    qi as u64,
                    "IQ4_NL gather low",
                    gathered[qi * 256 + b * 32 + j] as f64,
                    d * lo,
                    1e-5,
                    1e-5,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    qi as u64,
                    "IQ4_NL gather high",
                    gathered[qi * 256 + b * 32 + 16 + j] as f64,
                    d * hi,
                    1e-5,
                    1e-5,
                )?;
            }
        }
    }
    let mut checks = 2u64;

    if run_pread {
        let guard = TempFileGuard::new("dsv41_eng_pread", seed, "bin");
        let pad = vec![0xA5u8; 64];
        {
            let mut f = std::fs::File::create(guard.path()).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 100, "create pread file", e.to_string())
            })?;
            f.write_all(&pad)
                .and_then(|_| f.write_all(&tbl))
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "write pread file", e.to_string()))?;
        }
        let f = std::fs::File::open(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 101, "open pread file", e.to_string())
        })?;
        let pool = Dsv41CpuPool::new(2);
        let mut pread_out = vec![0.0f32; ids.len() * 256];
        gather_engram_rows_pread(&f, 64, 256, &ids, &mut pread_out, Some(&pool)).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 101, "gather_engram_rows_pread", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            101,
            pread_out == gathered,
            "gather_engram_rows_pread matches gather_engram_rows_f32 bit-exact",
            || "pread vs mmap output mismatch".to_string(),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub(crate) struct MoeRawWeights<'a> {
    pub d: usize,
    pub ff: usize,
    pub gate_ty: GgmlType,
    pub gate_all: &'a [u8],
    pub up_ty: GgmlType,
    pub up_all: &'a [u8],
    pub down_ty: GgmlType,
    pub down_all: &'a [u8],
    pub clamp: f32,
}

fn dot_moe_row_scalar(ty: GgmlType, row: &[u8], y: &[BlockQ8K]) -> f32 {
    match ty {
        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, y),
        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, y),
        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, y),
        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, y),
        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, y),
        GgmlType::Q2_K => {
            let mut out = [0.0f32; 1];
            dot_q2_k_q8_k_mt_scalar(row, &[y], &mut out);
            out[0]
        }
        _ => unreachable!(),
    }
}

fn dequant_moe_row_f64(ty: GgmlType, row: &[u8], nb: usize) -> Vec<f64> {
    match ty {
        GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
        GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
        GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
        GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
        GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
        GgmlType::Q2_K => independent_dequant_q2_k_f64(row, nb),
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_moe_r4_vs_raw_with_tie_slack(
    suite: &'static str,
    scenario: &'static str,
    seed: u64,
    tick: u64,
    label: &str,
    weights: &MoeRawWeights<'_>,
    cur: &[f32],
    nt: usize,
    jobs: &[(usize, Vec<(usize, f32)>)],
    out_r4: &[f32],
    out_raw: &[f32],
    atol: f64,
    rtol: f64,
) -> Result<(), SimFailure> {
    let d = weights.d;
    let ff = weights.ff;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    assert_eq!(cur.len(), nt * d);
    assert_eq!(out_r4.len(), nt * d);
    assert_eq!(out_raw.len(), nt * d);

    let g_rb = weights.gate_ty.nbytes(d).unwrap();
    let u_rb = weights.up_ty.nbytes(d).unwrap();
    let d_rb = weights.down_ty.nbytes(ff).unwrap();
    let mut tok_ties: Vec<Option<Vec<(usize, Vec<(usize, f64)>)>>> = vec![None; nt];

    for t in 0..nt {
        for r in 0..d {
            let idx = t * d + r;
            let got = out_r4[idx] as f64;
            let exp = out_raw[idx] as f64;
            if got.is_finite() && exp.is_finite() && (got - exp).abs() <= atol + rtol * exp.abs() {
                continue;
            }
            if tok_ties[t].is_none() {
                let mut x_q8 = vec![BlockQ8K::default(); nb_x];
                quantize_row_q8_k(&cur[t * d..(t + 1) * d], &mut x_q8);
                let mut per_exp = Vec::new();
                let mut mid_f32 = vec![0.0f32; ff];
                let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
                for (eid, pairs) in jobs {
                    for &(tok, wt) in pairs {
                        if tok != t {
                            continue;
                        }
                        for k in 0..ff {
                            let g_off = (*eid * ff + k) * g_rb;
                            let u_off = (*eid * ff + k) * u_rb;
                            let g = dot_moe_row_scalar(
                                weights.gate_ty,
                                &weights.gate_all[g_off..g_off + g_rb],
                                &x_q8,
                            );
                            let u = dot_moe_row_scalar(
                                weights.up_ty,
                                &weights.up_all[u_off..u_off + u_rb],
                                &x_q8,
                            )
                            .clamp(-weights.clamp, weights.clamp);
                            let silu_g = (g / (1.0f32 + (-g).exp())).min(weights.clamp);
                            mid_f32[k] = silu_g * u;
                        }
                        quantize_row_q8_k(&mid_f32, &mut mid_q8);
                        let mut ties = Vec::new();
                        for k in 0..ff {
                            let bd = mid_q8[k / QK_K].d as f64;
                            if bd != 0.0 {
                                let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                                if (frac - 0.5).abs() < 1e-2 {
                                    ties.push((k, (wt as f64).abs() * bd.abs()));
                                }
                            }
                        }
                        if !ties.is_empty() {
                            per_exp.push((*eid, ties));
                        }
                    }
                }
                tok_ties[t] = Some(per_exp);
            }
            let mut tie_slack = 0.0f64;
            if let Some(ref per_exp) = tok_ties[t] {
                for (eid, ties) in per_exp {
                    let dn_off = (*eid * d + r) * d_rb;
                    let dn_w = dequant_moe_row_f64(
                        weights.down_ty,
                        &weights.down_all[dn_off..dn_off + d_rb],
                        nb_ff,
                    );
                    for &(k, wt_bd) in ties {
                        tie_slack += wt_bd * dn_w[k].abs();
                    }
                }
            }
            check_close_f64(
                suite,
                scenario,
                seed,
                tick,
                label,
                got,
                exp,
                atol + tie_slack,
                rtol,
            )?;
        }
    }
    Ok(())
}

fn run_moe_r4_batch_and_f64_oracle_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_moe_r4_m1_to_m12_vs_raw_and_f64_oracle";
    let mut rng = SimRng::new(seed ^ 0xD541_0004);
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let g_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    let mut g_all = Vec::with_capacity(n_exp * ff * g_rb);
    let mut u_all = Vec::with_capacity(n_exp * ff * u_rb);
    let mut d_all = Vec::with_capacity(n_exp * d * d_rb);
    for _ in 0..n_exp * ff {
        g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
    }
    for _ in 0..n_exp * d {
        d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
    }

    let guard = TempFileGuard::new("dsv41_moe_diff", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 3] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g_all),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u_all),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d_all),
    ];
    let mut offsets = [0usize; 3];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write moe diff gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 1;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0];
    cfg.swiglu_clamp_shexp = vec![7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open moe diff gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    let pool = Dsv41CpuPool::new(2);
    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };
    let mut checks = 0u64;

    for m_tok in [1usize, 2, 3, 4, 6, 8, 12] {
        let cur: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.2)).collect();
        let mut jobs = Vec::new();
        jobs.push((0usize, (0..m_tok).map(|t| (t, 0.25 + 0.03 * (t as f32))).collect()));
        if m_tok >= 2 {
            jobs.push((1usize, (0..m_tok).step_by(2).map(|t| (t, 0.4)).collect()));
            jobs.push((2usize, vec![(m_tok - 1, 0.35)]));
        }
        let mut out_raw = vec![0.0f32; m_tok * d];
        let mut out_r4 = vec![0.0f32; m_tok * d];
        let mut out_r4_bg = vec![0.0f32; m_tok * d];
        moe_raw.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_raw, &pool);
        moe_r4.eval_cpu_jobs(0, &cur, m_tok, &jobs, 7.0, &mut out_r4, &pool);
        moe_r4.eval_cpu_jobs_bg_sync(0, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, &pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            m_tok as u64,
            &format!("M={m_tok} raw vs R4 MoE"),
            &weights,
            &cur,
            m_tok,
            &jobs,
            &out_r4,
            &out_raw,
            1e-4,
            1e-4,
        )?;
        for i in 0..out_raw.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                m_tok as u64,
                out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                "MoE R4 bg_sync matches fg bit-exact",
                || format!("M={m_tok} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
            )?;
        }

        if m_tok == 1 {
            let mut x_q8 = vec![BlockQ8K::default(); nb_x];
            quantize_row_q8_k(&cur, &mut x_q8);
            let mut mid_f32 = vec![0.0f32; ff];
            for r in 0..ff {
                let g_w = independent_dequant_iq2_xxs_f64(&g_all[r * g_rb..(r + 1) * g_rb], nb_x);
                let u_w = independent_dequant_iq2_xs_f64(&u_all[r * u_rb..(r + 1) * u_rb], nb_x);
                let g = dot_f64_with_q8k(&g_w, &x_q8);
                let u = dot_f64_with_q8k(&u_w, &x_q8).clamp(-7.0, 7.0);
                let silu_g = (g / (1.0 + (-g).exp())).min(7.0);
                mid_f32[r] = (silu_g * u) as f32;
            }
            let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
            quantize_row_q8_k(&mid_f32, &mut mid_q8);
            for r in 0..d {
                let dn_w = independent_dequant_iq1_m_f64(&d_all[r * d_rb..(r + 1) * d_rb], nb_ff);
                let exp_v = 0.25 * dot_f64_with_q8k(&dn_w, &mid_q8);
                let mut tie_slack = 0.0f64;
                for k in 0..ff {
                    let bd = mid_q8[k / QK_K].d as f64;
                    if bd != 0.0 {
                        let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                        if (frac - 0.5).abs() < 1e-2 {
                            tie_slack += 0.25 * bd.abs() * dn_w[k].abs();
                        }
                    }
                }
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    r as u64,
                    "M=1 R4 MoE vs independent f64 IQ SwiGLU oracle",
                    out_r4[r] as f64,
                    exp_v,
                    5e-3 + tie_slack,
                    5e-3,
                )?;
            }
        }
        checks += 1;
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

fn make_random_iq_mat(ty: GgmlType, nrows: usize, nb: usize, rng: &mut SimRng) -> (Vec<u8>, usize) {
    let rb = ty.nbytes(nb * QK_K).unwrap();
    let mut mat = Vec::with_capacity(nrows * rb);
    for _ in 0..nrows {
        mat.extend_from_slice(&make_random_iq_row(ty, nb, rng));
    }
    (mat, rb)
}

fn run_cpu_iq_r4_nolut_and_pool_diff(seed: u64, exhaustive: bool, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "cpu_iq_packed_r4_nolut_gather_and_pool_diff";
    let mut rng = SimRng::new(seed ^ 0x4400_0005);
    let mut checks = 0u64;

    for base in (0..128usize).step_by(8) {
        let mut lo7 = 0u64;
        for j in 0..8 {
            lo7 |= ((base + j) as u64) << (j * 8);
        }
        if let Some(got_u64) = avx512_parity_signs_u64(lo7) {
            let got = got_u64.to_le_bytes();
            for j in 0..8 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (base + j) as u64,
                    got[j] == KSIGNS_IQ2XS[base + j],
                    "SWAR avx512_parity_signs_u64 matches KSIGNS_IQ2XS",
                    || format!("idx={} got={} exp={}", base + j, got[j], KSIGNS_IQ2XS[base + j]),
                )?;
            }
        }
    }
    checks += 1;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        core::mem::size_of::<BlockIq1MR4Nolut>() == 312
            && core::mem::size_of::<BlockIq2SR4>() == 328
            && core::mem::size_of::<BlockIq3XxsR4>() == 408,
        "R4 block layout sizes exact (IQ1M_NOLUT=312, IQ2S=328, IQ3XXS=408)",
        || {
            format!(
                "iq1m_nl={} iq2s={} iq3xxs={}",
                core::mem::size_of::<BlockIq1MR4Nolut>(),
                core::mem::size_of::<BlockIq2SR4>(),
                core::mem::size_of::<BlockIq3XxsR4>()
            )
        },
    )?;
    checks += 1;

    if is_heavy {
        let nb = 4usize;
        let n = nb * QK_K;
        let m_pack = 7usize;
        let mut y_pvecs = Vec::with_capacity(m_pack);
        for _ in 0..m_pack {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_pvecs.push(q);
        }
        let mut packed7 = vec![BlockQ8K::default(); nb * m_pack];
        for i in 0..nb {
            for t in 0..m_pack {
                packed7[i * m_pack + t] = y_pvecs[t][i];
            }
        }
        let y_prefs: Vec<&[BlockQ8K]> = y_pvecs.iter().map(|v| v.as_slice()).collect();

        for ty in [
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ1_M,
        ] {
            let (mat, rb) = make_random_iq_mat(ty, 3, nb, &mut rng);
            let mut out_ref = vec![0.0f32; m_pack * 3];
            let mut out_pack = vec![0.0f32; m_pack * 3];
            matmul_rows_mt(ty, &mat, rb, 0, 3, &y_prefs, &mut out_ref, 3);
            matmul_rows_packed(ty, &mat, rb, 0, 3, &packed7, nb, m_pack, &mut out_pack, 3);
            for i in 0..out_ref.len() {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    i as u64,
                    &format!("{ty:?} matmul_rows_mt vs matmul_rows_packed"),
                    out_pack[i] as f64,
                    out_ref[i] as f64,
                    1e-4,
                    1e-5,
                )?;
            }
            if let Some((out_g1, out_s1, out_gp)) =
                avx512_raw_gather_vs_scalar(ty, &mat, rb, 3, &y_pvecs[0], &packed7, nb, m_pack)
            {
                for r in 0..3 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        out_g1[r].to_bits() == out_s1[r].to_bits(),
                        "AVX-512 raw gather vs scalar LUT m1 bit-exact",
                        || format!("{ty:?} r={r} g={} s={}", out_g1[r], out_s1[r]),
                    )?;
                }
                for i in 0..out_ref.len() {
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        i as u64,
                        &format!("{ty:?} raw gather packed vs mt"),
                        out_gp[i] as f64,
                        out_ref[i] as f64,
                        1e-4,
                        1e-5,
                    )?;
                }
            }
            checks += 2;
        }

        let pool = Dsv41CpuPool::new(4);
        let len = rng.range_usize(32, 96);
        let (after_bg, after_fg) = pool.run_bg_and_fg_iota_test(len);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            after_bg.len() == len
                && after_fg.len() == len
                && (0..len).all(|i| after_bg[i] == i * 3 + 7 && after_fg[i] == i * 3 + 8),
            "Dsv41CpuPool bg workers + fg parallel_for exact iota",
            || format!("len={len}"),
        )?;
        checks += 1;

        let max_m = 16usize;
        let mut y_vecs = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.35)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        let nrows_list: &[usize] = if exhaustive { &[1, 3, 5, 13, 16] } else { &[3, 13] };
        for ty in [
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
        ] {
            for &nrows in nrows_list {
                let (raw, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                let r4 = AlignedR4Buf::from_raw(ty, &raw, nrows, nb);

                let mut ref_all = vec![0.0f32; max_m * nrows];
                for t in 0..max_m {
                    for r in 0..nrows {
                        let row = &raw[r * rb..(r + 1) * rb];
                        ref_all[t * nrows + r] = match ty {
                            GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                            GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                            _ => unreachable!(),
                        };
                    }
                }

                let mut out_m1 = vec![99.0f32; nrows];
                let mut out_m1_sc = vec![0.0f32; nrows];
                matmul_r4_m1(ty, &r4, nb, 0, nrows, &y_vecs[0], &mut out_m1);
                matmul_r4_scalar(ty, &r4, nb, 0, nrows, &y_vecs[0], 1, &mut out_m1_sc, nrows);
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        out_m1[r].to_bits() == out_m1_sc[r].to_bits(),
                        "matmul_r4_m1 matches matmul_r4_scalar bit-exact",
                        || format!("{ty:?} nrows={nrows} r={r} got={} sc={}", out_m1[r], out_m1_sc[r]),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        r as u64,
                        &format!("{ty:?} R4 m1 vs scalar"),
                        out_m1[r] as f64,
                        ref_all[r] as f64,
                        1e-5,
                        1e-5,
                    )?;
                }

                if nrows >= 5 {
                    let r0 = 1usize;
                    let r1 = nrows - 1;
                    let mut sub = vec![-77.0f32; r1 - r0];
                    matmul_r4_m1(ty, &r4, nb, r0, r1, &y_vecs[0], &mut sub);
                    for r in r0..r1 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            r as u64,
                            sub[r - r0].to_bits() == out_m1_sc[r].to_bits(),
                            "matmul_r4_m1 subrange matches full slice bit-exact",
                            || format!("{ty:?} nrows={nrows} r={r}"),
                        )?;
                    }
                }

                let ms: &[usize] = if exhaustive && nrows == 13 {
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
                } else if exhaustive {
                    &[1, 2, 3, 4, 6, 8]
                } else {
                    &[1, 4, 9, 16]
                };
                for &m in ms {
                    let mut packed = vec![BlockQ8K::default(); nb * m];
                    for i in 0..nb {
                        for t in 0..m {
                            packed[i * m + t] = y_vecs[t][i];
                        }
                    }
                    let mut out = vec![-123.0f32; m * nrows];
                    let mut out_sc = vec![0.0f32; m * nrows];
                    matmul_r4_packed(ty, &r4, nb, 0, nrows, &packed, m, &mut out, nrows);
                    matmul_r4_scalar(ty, &r4, nb, 0, nrows, &packed, m, &mut out_sc, nrows);
                    for t in 0..m {
                        for r in 0..nrows {
                            let got = out[t * nrows + r];
                            let sc = out_sc[t * nrows + r];
                            let exp = ref_all[t * nrows + r];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                (t * nrows + r) as u64,
                                got.to_bits() == sc.to_bits(),
                                "matmul_r4_packed matches matmul_r4_scalar bit-exact",
                                || format!("{ty:?} nrows={nrows} M={m} t={t} r={r} got={got} sc={sc}"),
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                (t * nrows + r) as u64,
                                &format!("{ty:?} R4 packed M={m} vs raw scalar"),
                                got as f64,
                                exp as f64,
                                1e-5,
                                1e-5,
                            )?;
                        }
                    }

                    if nrows == 13 && (m == 1 || m == 4 || m == 6 || m == 12) {
                        let mut out_sub = vec![-999.0f32; m * nrows];
                        matmul_r4_packed(ty, &r4, nb, 3, 11, &packed, m, &mut out_sub, nrows);
                        for t in 0..m {
                            for r in 0..nrows {
                                if (3..11).contains(&r) {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        (t * nrows + r) as u64,
                                        out_sub[t * nrows + r].to_bits()
                                            == out[t * nrows + r].to_bits(),
                                        "matmul_r4_packed subrange [3..11] bit-exact",
                                        || format!("{ty:?} M={m} t={t} r={r}"),
                                    )?;
                                } else {
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        (t * nrows + r) as u64,
                                        out_sub[t * nrows + r] == -999.0,
                                        "matmul_r4_packed subrange zero out-of-range clobber",
                                        || format!("{ty:?} M={m} t={t} r={r} got={}", out_sub[t * nrows + r]),
                                    )?;
                                }
                            }
                        }
                    }

                    if nrows == 13 {
                        if let Some((out_g, out_s)) =
                            avx512_r4_gather_vs_scalar(ty, &r4, nb, nrows, &packed, m)
                        {
                            for i in 0..out_g.len() {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    i as u64,
                                    out_g[i].to_bits() == out_s[i].to_bits(),
                                    "AVX-512 R4 gather vs scalar LUT bit-exact",
                                    || format!("{ty:?} M={m} i={i} g={} s={}", out_g[i], out_s[i]),
                                )?;
                            }
                        }
                    }
                }

                if ty == GgmlType::IQ1_M {
                    let r4_cmp = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, false);
                    let r4_nl = AlignedR4Buf::from_raw_ext(GgmlType::IQ1_M, &raw, nrows, nb, true);
                    let nl_ms: &[usize] = if exhaustive {
                        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
                    } else {
                        &[1, 3, 8, 13, 16]
                    };
                    for &m in nl_ms {
                        let mut packed = vec![BlockQ8K::default(); nb * m];
                        for i in 0..nb {
                            for t in 0..m {
                                packed[i * m + t] = y_vecs[t][i];
                            }
                        }
                        let mut out_cmp = vec![0.0f32; m * nrows];
                        let mut out_nl = vec![0.0f32; m * nrows];
                        let mut out_nl_sc = vec![0.0f32; m * nrows];
                        matmul_r4_packed_ext(
                            GgmlType::IQ1_M,
                            &r4_cmp,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_cmp,
                            nrows,
                            false,
                        );
                        matmul_r4_packed_ext(
                            GgmlType::IQ1_M,
                            &r4_nl,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_nl,
                            nrows,
                            true,
                        );
                        matmul_r4_scalar_ext(
                            GgmlType::IQ1_M,
                            &r4_nl,
                            nb,
                            0,
                            nrows,
                            &packed,
                            m,
                            &mut out_nl_sc,
                            nrows,
                            true,
                        );
                        for t in 0..m {
                            for r in 0..nrows {
                                let idx = t * nrows + r;
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    idx as u64,
                                    out_nl[idx].to_bits() == out_cmp[idx].to_bits()
                                        && out_nl[idx].to_bits() == out_nl_sc[idx].to_bits(),
                                    "IQ1_M_R4_NOLUT bit-exact vs COMPACT and NOLUT scalar",
                                    || {
                                        format!(
                                            "nrows={nrows} M={m} t={t} r={r} nl={} cmp={} sc={}",
                                            out_nl[idx], out_cmp[idx], out_nl_sc[idx]
                                        )
                                    },
                                )?;
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    idx as u64,
                                    "IQ1_M_R4_NOLUT vs raw scalar",
                                    out_nl[idx] as f64,
                                    ref_all[idx] as f64,
                                    1e-5,
                                    1e-5,
                                )?;
                            }
                        }
                        if m == 1 {
                            let mut out_m1 = vec![0.0f32; nrows];
                            matmul_r4_m1_ext(
                                GgmlType::IQ1_M,
                                &r4_nl,
                                nb,
                                0,
                                nrows,
                                &y_vecs[0],
                                &mut out_m1,
                                true,
                            );
                            for r in 0..nrows {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    r as u64,
                                    out_m1[r].to_bits() == out_nl[r].to_bits(),
                                    "IQ1_M_R4_NOLUT m1_ext matches packed bit-exact",
                                    || format!("nrows={nrows} r={r}"),
                                )?;
                            }
                        }
                        if nrows == 13 && (m == 1 || m == 4 || m == 13 || m == 16) {
                            let mut out_sub = vec![-999.0f32; m * nrows];
                            matmul_r4_packed_ext(
                                GgmlType::IQ1_M,
                                &r4_nl,
                                nb,
                                3,
                                11,
                                &packed,
                                m,
                                &mut out_sub,
                                nrows,
                                true,
                            );
                            for t in 0..m {
                                for r in 0..nrows {
                                    let idx = t * nrows + r;
                                    if (3..11).contains(&r) {
                                        check_invariant(
                                            SUITE,
                                            scenario,
                                            seed,
                                            idx as u64,
                                            out_sub[idx].to_bits() == out_nl[idx].to_bits(),
                                            "IQ1_M_R4_NOLUT subrange [3..11] bit-exact",
                                            || format!("M={m} t={t} r={r}"),
                                        )?;
                                    } else {
                                        check_invariant(
                                            SUITE,
                                            scenario,
                                            seed,
                                            idx as u64,
                                            out_sub[idx] == -999.0,
                                            "IQ1_M_R4_NOLUT subrange zero out-of-range clobber",
                                            || format!("M={m} t={t} r={r}"),
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
                checks += 3;
            }
        }
    }

    Ok(checks)
}

fn run_moe_fused_m1_and_nolut_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "moe_fused_m1_general_bg_and_r4_nolut_diff";
    let mut rng = SimRng::new(seed ^ 0x40E0_0006);
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let (g_all, _) = make_random_iq_mat(GgmlType::IQ2_XXS, n_exp * ff, nb_x, &mut rng);
    let (u_all, _) = make_random_iq_mat(GgmlType::IQ2_XS, n_exp * ff, nb_x, &mut rng);
    let (d_all, _) = make_random_iq_mat(GgmlType::IQ1_M, n_exp * d, nb_ff, &mut rng);

    let mut own_raw = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        false,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe raw", e))?;
    let mut own_r4 = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe r4", e))?;
    let mut own_nl = OwnedCpuMoe::new_synthetic_layer(
        d,
        ff,
        n_exp,
        GgmlType::IQ2_XXS,
        g_all.clone(),
        GgmlType::IQ2_XS,
        u_all.clone(),
        GgmlType::IQ1_M,
        d_all.clone(),
        true,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "OwnedCpuMoe nolut", e))?;
    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };

    own_r4.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, false);
    own_nl.moe.set_r4_limits_mode_ext(usize::MAX, 1, 8, false, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        !own_r4.moe.r4_iq1m_nolut()
            && own_nl.moe.r4_iq1m_nolut()
            && own_r4.moe.r4_repacked_experts() == 0
            && own_r4.moe.r4_arena_bytes() == 0,
        "OwnedCpuMoe compact vs nolut mode flags and clean initial state",
        || format!("cmp_nl={} nl={}", own_r4.moe.r4_iq1m_nolut(), own_nl.moe.r4_iq1m_nolut()),
    )?;

    let pool = Dsv41CpuPool::new(4);
    let cur: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.4)).collect();
    let mut checks = 1u64;

    for n_cpu in [1usize, 2, 3, 4, 5, 6] {
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_cpu)
            .map(|j| (j, vec![(0usize, 0.1 + 0.07 * (j as f32))]))
            .collect();
        let mut out_fused_raw = vec![999.0f32; d];
        own_raw.moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_fused_raw, &pool);

        let mut out_fused_r4 = vec![888.0f32; d];
        own_r4.moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_fused_r4, &pool);
        check_invariant(
            SUITE,
            scenario,
            seed,
            n_cpu as u64,
            own_r4.moe.r4_repacked_experts() == n_cpu,
            "fused M=1 repacks exact count of touched experts",
            || format!("n_cpu={n_cpu} repacked={}", own_r4.moe.r4_repacked_experts()),
        )?;

        let mut out_bg_r4 = vec![777.0f32; d];
        own_r4.moe.eval_cpu_jobs_bg_sync(0, &cur, 1, &jobs, 7.0, &mut out_bg_r4, &pool);

        let mut cur2 = Vec::with_capacity(2 * d);
        cur2.extend_from_slice(&cur);
        cur2.extend_from_slice(&cur);
        let mut out_gen = vec![0.0f32; 2 * d];
        own_raw.moe.eval_cpu_jobs(0, &cur2, 2, &jobs, 7.0, &mut out_gen, &pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            n_cpu as u64,
            "fused M=1 R4 vs general path",
            &weights,
            &cur,
            1,
            &jobs,
            &out_fused_r4,
            &out_gen[..d],
            1e-5,
            1e-5,
        )?;
        for i in 0..d {
            check_close_f64(
                SUITE,
                scenario,
                seed,
                n_cpu as u64,
                "fused M=1 raw vs general path",
                out_fused_raw[i] as f64,
                out_gen[i] as f64,
                1e-5,
                1e-5,
            )?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                n_cpu as u64,
                out_bg_r4[i].to_bits() == out_fused_r4[i].to_bits(),
                "fused M=1 bg_sync matches fg bit-exact",
                || format!("n_cpu={n_cpu} i={i} bg={} fg={}", out_bg_r4[i], out_fused_r4[i]),
            )?;
        }
        checks += 3;
    }

    for m_tok in [1usize, 2, 4, 8] {
        let cur_m: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.25)).collect();
        let jobs: Vec<(usize, Vec<(usize, f32)>)> = if m_tok == 1 {
            vec![(0, vec![(0, 0.6)]), (1, vec![(0, 0.4)])]
        } else {
            vec![
                (0, (0..m_tok).map(|t| (t, 0.3 + 0.02 * (t as f32))).collect()),
                (1, (0..m_tok).step_by(2).map(|t| (t, 0.5)).collect()),
            ]
        };
        let mut out_raw = vec![0.0f32; m_tok * d];
        let mut out_cmp = vec![0.0f32; m_tok * d];
        let mut out_nl = vec![0.0f32; m_tok * d];
        let mut out_nl_bg = vec![0.0f32; m_tok * d];
        own_raw.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_raw, &pool);
        own_r4.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_cmp, &pool);
        own_nl.moe.eval_cpu_jobs(0, &cur_m, m_tok, &jobs, 7.0, &mut out_nl, &pool);
        own_nl.moe.eval_cpu_jobs_bg_sync(0, &cur_m, m_tok, &jobs, 7.0, &mut out_nl_bg, &pool);

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            m_tok as u64,
            "MoE R4 NOLUT vs raw",
            &weights,
            &cur_m,
            m_tok,
            &jobs,
            &out_nl,
            &out_raw,
            1e-5,
            1e-5,
        )?;
        for i in 0..out_raw.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                m_tok as u64,
                out_cmp[i].to_bits() == out_nl[i].to_bits()
                    && out_nl[i].to_bits() == out_nl_bg[i].to_bits(),
                "MoE R4 NOLUT matches compact and bg_sync bit-exact",
                || {
                    format!(
                        "M={m_tok} i={i} cmp={} nl={} bg={}",
                        out_cmp[i], out_nl[i], out_nl_bg[i]
                    )
                },
            )?;
        }
        checks += 2;
    }

    Ok(checks)
}

fn make_random_q2_k_bytes(nrows: usize, nb: usize, rng: &mut SimRng) -> Vec<u8> {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let mut raw = vec![0u8; nrows * row_bytes];
    for r in 0..nrows {
        for b in 0..nb {
            let blk = &mut raw[r * row_bytes + b * BLOCK_Q2_K_BYTES
                ..r * row_bytes + (b + 1) * BLOCK_Q2_K_BYTES];
            rng.fill_bytes(&mut blk[0..80]);
            let d = f32_to_f16(0.02 + 0.005 * (rng.next_usize(7) as f32));
            let dmin = f32_to_f16(0.01 + 0.003 * (rng.next_usize(5) as f32));
            blk[80..82].copy_from_slice(&d.to_le_bytes());
            blk[82..84].copy_from_slice(&dmin.to_le_bytes());
        }
    }
    raw
}

fn run_dspark_q2k_r4_and_q8_soa_diff(seed: u64, exhaustive: bool, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "dspark_q2k_r4_q8_soa_argmax_entropy_diff";
    let mut rng = SimRng::new(seed ^ 0xD594_0007);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        core::mem::size_of::<BlockQ2KR4>() == 336,
        "BlockQ2KR4 exact layout size 336 bytes",
        || format!("got={}", core::mem::size_of::<BlockQ2KR4>()),
    )?;
    checks += 1;

    let n_groups = rng.range_usize(2, 6);
    let blks_per_g = rng.range_usize(2, 5);
    let total_b = n_groups * blks_per_g;
    let mut raw_q8 = vec![0u8; total_b * 34];
    for b in 0..total_b {
        let off = b * 34;
        let d_h = f32_to_f16(0.05 + rng.next_f32() * 1.5);
        raw_q8[off..off + 2].copy_from_slice(&d_h.to_le_bytes());
        rng.fill_bytes(&mut raw_q8[off + 2..off + 34]);
    }
    let mut soa_all = Vec::new();
    repack_q8_0_to_soa_into(&raw_q8, &mut soa_all);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        soa_all.len() == raw_q8.len()
            && (0..total_b).all(|b| {
                soa_all[b * 32..(b + 1) * 32] == raw_q8[b * 34 + 2..(b + 1) * 34]
                    && soa_all[total_b * 32 + b * 2..total_b * 32 + b * 2 + 2]
                        == raw_q8[b * 34..b * 34 + 2]
            }),
        "repack_q8_0_to_soa_into matches exact SoA byte bijection",
        || format!("total_b={total_b}"),
    )?;

    let mut soa_grp = Vec::new();
    repack_q8_0_grouped_to_soa_into(&raw_q8, n_groups, &mut soa_grp);
    let grp_bytes = blks_per_g * 34;
    let mut grp_ok = soa_grp.len() == raw_q8.len();
    for g in 0..n_groups {
        let sub = &soa_grp[g * grp_bytes..(g + 1) * grp_bytes];
        for b in 0..blks_per_g {
            let src = &raw_q8[(g * blks_per_g + b) * 34..(g * blks_per_g + b + 1) * 34];
            if sub[b * 32..(b + 1) * 32] != src[2..34]
                || sub[blks_per_g * 32 + b * 2..blks_per_g * 32 + b * 2 + 2] != src[0..2]
            {
                grp_ok = false;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        grp_ok,
        "repack_q8_0_grouped_to_soa_into matches per-group SoA layout",
        || format!("n_groups={n_groups} blks_per_g={blks_per_g}"),
    )?;

    let mut f16_buf = Vec::new();
    repack_q8_0_to_f16_into(&raw_q8[..blks_per_g * 34], &mut f16_buf);
    let mut deq_ref = vec![0.0f32; blks_per_g * 32];
    dequantize_row_q8_0(&raw_q8[..blks_per_g * 34], &mut deq_ref);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        f16_buf.len() == blks_per_g * 64,
        "repack_q8_0_to_f16_into output byte length exact",
        || format!("got={} exp={}", f16_buf.len(), blks_per_g * 64),
    )?;
    for i in 0..deq_ref.len() {
        let h = u16::from_le_bytes([f16_buf[2 * i], f16_buf[2 * i + 1]]);
        let got = f16_to_f32(h);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            3,
            "repack_q8_0_to_f16_into vs dequantize_row_q8_0",
            got as f64,
            deq_ref[i] as f64,
            2e-3,
            2e-3,
        )?;
    }
    checks += 3;

    for len in [1usize, 7, 31, 32, 33, 64, 129, 1025] {
        let mut v: Vec<f32> = (0..len).map(|_| rng.signed_f32(10.0)).collect();
        if len > 40 {
            let p1 = rng.range_usize(1, 20);
            let p2 = len - rng.range_usize(1, 10);
            v[p1] = 42.5;
            v[p2] = 42.5;
        }
        let got = argmax_f32_fast(&v);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            len as u64,
            got == best_i,
            "argmax_f32_fast matches exact scalar first-max oracle including ties",
            || format!("len={len} got={got} exp={best_i}"),
        )?;
    }
    checks += 1;

    let big_n = 2048usize;
    let mut big = vec![-10.0f32; big_n];
    for v in &mut big {
        *v += rng.next_f32() * 1.3;
    }
    let idx0 = rng.next_usize(big_n);
    let idx1 = (idx0 + 777) % big_n;
    let idx2 = (idx0 + 1555) % big_n;
    big[idx0] = 12.0;
    big[idx1] = 11.5 - rng.next_f32();
    big[idx2] = 10.2 - rng.next_f32();
    let temp = 0.5 + rng.next_f32() * 0.8;
    let h = TargetEntropyGate::logits_entropy_nats(&big, temp);
    let inv_t = 1.0f32 / temp;
    let max_l = big.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let cutoff = max_l - 16.0 / inv_t;
    let mut z = 0.0f64;
    let mut wx = 0.0f64;
    for &v in &big {
        if v >= cutoff {
            let x = ((v - max_l) * inv_t) as f64;
            let e = x.exp();
            z += e;
            wx += e * x;
        }
    }
    let h_ref = (z.ln() - wx / z).max(0.0);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "AVX2 large-vocab logits_entropy_nats vs independent f64 oracle",
        h as f64,
        h_ref,
        1e-5,
        1e-5,
    )?;
    checks += 1;

    if is_heavy {
        let nb = 4usize;
        let k = nb * QK_K;
        let mut ys = vec![vec![BlockQ8K::default(); nb]; 8];
        for t in 0..8 {
            let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.4)).collect();
            quantize_row_q8_k(&x, &mut ys[t]);
        }

        let nrows_list: &[usize] = if exhaustive { &[1, 3, 5, 13, 16] } else { &[3, 13] };
        let ms_list: &[usize] = if exhaustive { &[1, 2, 3, 4, 5, 6, 7, 8] } else { &[1, 2, 3, 4, 5, 8] };
        for &nrows in nrows_list {
            let row_bytes = nb * BLOCK_Q2_K_BYTES;
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);

            for &m in ms_list {
                let mut y_packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        y_packed[i * m + t] = ys[t][i];
                    }
                }
                let y_refs: Vec<&[BlockQ8K]> = ys[..m].iter().map(|v| v.as_slice()).collect();

                let mut out_r4 = vec![0.0f32; m * nrows];
                let mut out_r4_sc = vec![0.0f32; m * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4, nrows);
                matmul_q2_k_r4_scalar_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4_sc, nrows);

                for r in 0..nrows {
                    let mut ref_row = [0.0f32; 8];
                    let mut fast_raw = [0.0f32; 8];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut ref_row[..m],
                    );
                    dot_q2_k_q8_k_mt(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut fast_raw[..m],
                    );
                    for t in 0..m {
                        let got = out_r4[t * nrows + r];
                        let sc_r4 = out_r4_sc[t * nrows + r];
                        let sc = ref_row[t];
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K_R4 scalar vs raw scalar",
                            sc_r4 as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K_R4 packed vs raw scalar",
                            got as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            (t * nrows + r) as u64,
                            "Q2_K raw fast vs scalar",
                            fast_raw[t] as f64,
                            sc as f64,
                            1e-4,
                            1e-4,
                        )?;
                    }
                }

                if nrows == 13 {
                    let mut out_sub = vec![-777.0f32; m * 8];
                    matmul_q2_k_r4_packed_safe(&r4, nb, 3, 11, &y_packed, m, &mut out_sub, 8);
                    for t in 0..m {
                        for local_r in 0..8 {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                (t * 8 + local_r) as u64,
                                out_sub[t * 8 + local_r].to_bits()
                                    == out_r4[t * nrows + (3 + local_r)].to_bits(),
                                "Q2_K_R4 subrange [3..11] matches full output bit-exact",
                                || format!("M={m} t={t} local_r={local_r}"),
                            )?;
                        }
                    }
                }
            }
            checks += 2;
        }

        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let b = 5usize;
        let top_k = 3usize;
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
        let up_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
        let down_all = make_random_q2_k_bytes(n_exp * d, nb_ff, &mut rng);
        let host_cur: Vec<f32> = (0..b * d).map(|_| rng.signed_f32(1.1)).collect();
        let mut host_ids = Vec::with_capacity(b * top_k);
        let mut host_wts = Vec::with_capacity(b * top_k);
        let mut uniq_set = BTreeSet::new();
        for _ in 0..b {
            let mut chosen = BTreeSet::new();
            while chosen.len() < top_k {
                chosen.insert(rng.next_usize(n_exp) as u32);
            }
            let mut ws = Vec::with_capacity(top_k);
            let mut wsum = 0.0f32;
            for &eid in &chosen {
                host_ids.push(eid);
                uniq_set.insert(eid);
                let w = 0.1 + rng.next_f32();
                ws.push(w);
                wsum += w;
            }
            for w in ws {
                host_wts.push(w / wsum);
            }
        }
        let pool = Dsv41CpuPool::new(4);
        let (uniq, out_raw, out_r4) = eval_dspark_q2_k_layer_raw_and_r4(
            d,
            ff,
            n_exp,
            b,
            top_k,
            10.0,
            &gate_all,
            &up_all,
            &down_all,
            &host_cur,
            &host_ids,
            &host_wts,
            &pool,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "eval_dspark_q2_k_layer_raw_and_r4", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            uniq == uniq_set.len() && out_raw.len() == b * d && out_r4.len() == b * d,
            "DSpark Q2_K_R4 layer MoE unique expert count and output length exact",
            || format!("uniq={uniq} exp={}", uniq_set.len()),
        )?;
        let mut q2k_jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
        for eid in 0..n_exp {
            let mut pairs = Vec::new();
            for t in 0..b {
                for k in 0..top_k {
                    if host_ids[t * top_k + k] as usize == eid {
                        pairs.push((t, host_wts[t * top_k + k]));
                    }
                }
            }
            if !pairs.is_empty() {
                q2k_jobs.push((eid, pairs));
            }
        }
        let q2k_weights = MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::Q2_K,
            gate_all: &gate_all,
            up_ty: GgmlType::Q2_K,
            up_all: &up_all,
            down_ty: GgmlType::Q2_K,
            down_all: &down_all,
            clamp: 10.0,
        };
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            5,
            "DSpark Q2_K_R4 layer MoE vs raw Q2_K layer MoE",
            &q2k_weights,
            &host_cur,
            b,
            &q2k_jobs,
            &out_r4,
            &out_raw,
            1e-4,
            1e-4,
        )?;
        checks += 2;
    }

    Ok(checks)
}

pub(crate) fn inward_align_4k_range(offset: u64, len: usize) -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let raw_end = offset.checked_add(len as u64)?;
    let start = offset.checked_add(PAGE - 1)? & !(PAGE - 1);
    let end = raw_end & !(PAGE - 1);
    if end > start {
        Some((start, end - start))
    } else {
        None
    }
}

fn oracle_inward_4k_pages(offset: u64, len: usize) -> Option<(u64, u64)> {
    const PAGE: u64 = 4096;
    let raw_end = offset.checked_add(len as u64)?;
    let first_page = offset / PAGE;
    let mut start_page: Option<u64> = None;
    let mut end_page: u64 = 0;
    let max_pages = (len as u64) / PAGE + 2;
    for step in 0..=max_pages {
        let Some(p) = first_page.checked_add(step) else {
            break;
        };
        let Some(p_start) = p.checked_mul(PAGE) else {
            break;
        };
        let Some(p_end) = p_start.checked_add(PAGE) else {
            break;
        };
        if p_start >= raw_end {
            break;
        }
        if p_start >= offset && p_end <= raw_end {
            if start_page.is_none() {
                start_page = Some(p_start);
            }
            end_page = p_end;
        }
    }
    start_page.map(|s| (s, end_page - s))
}

fn oracle_expected_tokens_f64(p_hats: &[f32], k: usize) -> f64 {
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for &p in p_hats.iter().take(k) {
        survival *= (p.clamp(0.0, 1.0)) as f64;
        expected += survival;
    }
    expected
}

fn oracle_optimal_k_f64(
    cm: &VerifyCostModel,
    p_hats: &[f32],
    draft_overhead_ms: f32,
    min_speedup: f32,
) -> (usize, f64, f64) {
    let t1 = cm.cost_ms(1) as f64;
    let max_k = p_hats.len().min(SUFFIX_MAX_K);
    if max_k == 0 {
        return (0, 1.0, 1.0);
    }
    let mut best_k = 0usize;
    let mut best_sp = 1.0f64;
    let mut second_sp = 1.0f64;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    let d_ms = draft_overhead_ms.max(0.0) as f64;
    for k in 1..=max_k {
        survival *= (p_hats[k - 1].clamp(0.0, 1.0)) as f64;
        expected += survival;
        let total_ms = d_ms + cm.cost_ms(k + 1) as f64;
        let sp = (expected / total_ms) * t1;
        if sp > best_sp {
            second_sp = best_sp;
            best_sp = sp;
            best_k = k;
        } else if sp > second_sp {
            second_sp = sp;
        }
    }
    let margin = (best_sp - second_sp).abs().min((best_sp - min_speedup as f64).abs());
    if best_sp >= min_speedup as f64 {
        (best_k, best_sp, margin)
    } else {
        (0, 1.0, margin)
    }
}

fn oracle_select_post_draft_k_f64(
    sched: &DsparkConfidenceScheduler,
    raw_confs: &[f32],
) -> (usize, f64, f64) {
    let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
    if n == 0 {
        return (0, 1.0, 1.0);
    }
    let mut cal = [0.0f64; DSPARK_BLOCK_SIZE];
    for i in 0..n {
        cal[i] = ((raw_confs[i] * sched.conf_calib).clamp(0.0, 1.0)) as f64;
    }
    let t1 = sched.cost_model.cost_ms(1) as f64;
    let draft_ms = sched.draft_ms.max(0.0) as f64;
    let mut best_k = 0usize;
    let mut best_amort = 0.0f64;
    let mut second_amort = 0.0f64;
    let mut best_sunk = 1.0f64;
    let mut min_gate_margin = 1.0f64;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for k in 1..=n {
        survival *= cal[k - 1];
        expected += survival;
        let v_ms = sched.cost_model.cost_ms(k + 1) as f64;
        let sunk_sp = (expected / v_ms) * t1;
        min_gate_margin = min_gate_margin.min((sunk_sp - 1.0).abs());
        if sunk_sp >= 1.0 {
            let amort = expected / (draft_ms + v_ms);
            if amort > best_amort {
                second_amort = best_amort;
                best_amort = amort;
                best_k = k;
                best_sunk = sunk_sp;
            } else if amort > second_amort {
                second_amort = amort;
            }
        }
    }
    if best_k > 0 {
        let margin = min_gate_margin.min((best_amort - second_amort).abs());
        (best_k, best_sunk, margin)
    } else if n >= 2 && cal[0] >= (0.65f32 as f64) && cal[1] >= (0.55f32 as f64) {
        let exp = 1.0 + cal[0] + cal[0] * cal[1];
        let fb_margin = min_gate_margin
            .min((cal[0] - 0.65f32 as f64).abs())
            .min((cal[1] - 0.55f32 as f64).abs());
        (2, exp * t1 / sched.cost_model.cost_ms(3) as f64, fb_margin)
    } else if cal[0] >= (0.55f32 as f64) {
        let fb_margin = min_gate_margin
            .min((cal[0] - 0.65f32 as f64).abs())
            .min((cal[0] - 0.55f32 as f64).abs());
        (1, (1.0 + cal[0]) * t1 / sched.cost_model.cost_ms(2) as f64, fb_margin)
    } else {
        let fb_margin = min_gate_margin.min((cal[0] - 0.55f32 as f64).abs());
        (0, 1.0, fb_margin)
    }
}

fn run_dsv41_spec_k_selection_and_page_align_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_spec_k_selection_and_page_align_diff";
    let mut rng = SimRng::new(seed ^ 0xD541_0007);
    let mut checks = 0u64;

    let mut spiked_cm = VerifyCostModel::tiberius_regime_b();
    for m in 2..=DSV41_MAX_SPEC_M {
        for _ in 0..8 {
            spiked_cm.observe_ms(m, 521.0);
        }
    }
    let models = [
        VerifyCostModel::tiberius_regime_a(),
        VerifyCostModel::tiberius_regime_b(),
        spiked_cm,
        VerifyCostModel {
            costs_ms: [0.0, 20.0, 25.0, 30.0, 36.0, 42.0, 49.0, 56.0, 64.0],
            ema_alpha: 0.10,
        },
        VerifyCostModel {
            costs_ms: [0.0, 120.0, 198.0, 276.0, 354.0, 432.0, 510.0, 588.0, 666.0],
            ema_alpha: 0.10,
        },
    ];

    let extreme_inputs: [&[f32]; 7] = [
        &[],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[-1.0, -0.5, 0.0, 2.5, 100.0],
        &[f32::NAN, 0.9, 0.9, 0.9, 0.9],
        &[0.8, f32::NAN, 0.9, 0.9, 0.9],
        &[f32::INFINITY, f32::NEG_INFINITY, 0.8, 0.7],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ];
    let extreme_drafts: [f32; 7] = [0.0, -5.0, 8.5, 521.0, 1.0e5, f32::NAN, f32::INFINITY];

    for (mi, cm) in models.iter().enumerate() {
        for &d_ms in &extreme_drafts {
            let sched = DsparkConfidenceScheduler {
                cost_model: cm.clone(),
                draft_ms: d_ms,
                min_speedup: 1.02,
                p_min_early_stop: 0.30,
                conf_calib: 1.0,
            };
            for (ei, &confs) in extreme_inputs.iter().enumerate() {
                let (k_post, sp_post) = sched.select_post_draft_k(confs);
                let max_k = confs.len().min(DSPARK_BLOCK_SIZE);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (mi * 64 + ei) as u64,
                    k_post <= max_k && sp_post.is_finite() && sp_post > 0.0,
                    "select_post_draft_k never produces NaN/Inf/out-of-bounds under extreme inputs",
                    || format!("mi={mi} d_ms={d_ms} ei={ei} k={k_post}/{max_k} sp={sp_post}"),
                )?;
                if confs.is_empty() || confs.iter().all(|&c| c == 0.0) {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        (mi * 64 + ei) as u64,
                        k_post == 0 && (sp_post - 1.0).abs() < 1e-6,
                        "empty or zero-confidence input returns (0, 1.0)",
                        || format!("k={k_post} sp={sp_post}"),
                    )?;
                }
                let (k_opt, sp_opt) = cm.optimal_k(confs, d_ms, 1.02);
                let max_opt = confs.len().min(SUFFIX_MAX_K);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    (mi * 64 + ei) as u64,
                    k_opt <= max_opt && sp_opt.is_finite() && sp_opt >= 1.0,
                    "VerifyCostModel::optimal_k stays bounded and finite >= 1.0 under extreme inputs",
                    || format!("mi={mi} d_ms={d_ms} ei={ei} k_opt={k_opt}/{max_opt} sp_opt={sp_opt}"),
                )?;
            }
        }
    }
    checks += 1;

    let probe_sched = DsparkConfidenceScheduler {
        cost_model: VerifyCostModel {
            costs_ms: [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
            ema_alpha: 0.10,
        },
        draft_ms: 12.0,
        min_speedup: 1.02,
        p_min_early_stop: 0.30,
        conf_calib: 1.0,
    };
    let (kp2, sp2) = probe_sched.select_post_draft_k(&[0.68, 0.60, 0.20, 0.10]);
    let (kp1, sp1) = probe_sched.select_post_draft_k(&[0.58, 0.20, 0.10, 0.10]);
    let (kp0, sp0) = probe_sched.select_post_draft_k(&[0.54, 0.99, 0.99, 0.99]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        kp2 == 2
            && sp2.is_finite()
            && sp2 > 0.0
            && kp1 == 1
            && sp1.is_finite()
            && sp1 > 0.0
            && kp0 == 0
            && (sp0 - 1.0).abs() < 1e-6,
        "select_post_draft_k probe fallback prevents 0-verify deadlock at high conf and gates low conf",
        || format!("kp2=({kp2},{sp2}) kp1=({kp1},{sp1}) kp0=({kp0},{sp0})"),
    )?;
    checks += 1;

    const DRAFT_GRID: [f32; 8] = [0.0, 1.0, 4.0, 8.5, 12.5, 25.0, 60.0, 200.0];
    for case_idx in 0..32u64 {
        let cm = &models[rng.next_usize(models.len())];
        let n_confs = rng.range_usize(1, 7);
        let mut confs: Vec<f32> = (0..n_confs).map(|_| rng.next_f32()).collect();
        if rng.chance(1, 2) {
            confs.sort_by(|a, b| b.total_cmp(a));
        }
        let conf_calib = 0.65 + rng.next_f32() * 0.50;
        let draft_ms = DRAFT_GRID[rng.next_usize(DRAFT_GRID.len())];
        let min_sp = 1.0 + rng.next_f32() * 0.35;

        let (k_opt, sp_opt) = cm.optimal_k(&confs, draft_ms, min_sp);
        let (ok_ref, osp_ref, omargin) = oracle_optimal_k_f64(cm, &confs, draft_ms, min_sp);
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + case_idx,
            k_opt <= confs.len().min(SUFFIX_MAX_K)
                && sp_opt.is_finite()
                && sp_opt >= 1.0
                && (k_opt == 0 || sp_opt + 1e-6 >= min_sp),
            "optimal_k output satisfies range and min_speedup contract",
            || format!("k={k_opt} sp={sp_opt} min_sp={min_sp}"),
        )?;
        if omargin > 1e-4 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + case_idx,
                k_opt == ok_ref && ((sp_opt as f64) - osp_ref).abs() <= 1e-4,
                "optimal_k matches independent f64 oracle",
                || format!("got=({k_opt},{sp_opt}) ref=({ok_ref},{osp_ref}) margin={omargin}"),
            )?;
        }

        let confs_hi: Vec<f32> = confs
            .iter()
            .map(|&c| (c + rng.next_f32() * 0.35).min(1.0))
            .collect();
        let (_, sp_hi) = cm.optimal_k(&confs_hi, draft_ms, min_sp);
        let (k_hi_draft, sp_hi_draft) = cm.optimal_k(&confs, draft_ms + 25.0, min_sp);
        let (k_hi_minsp, _) = cm.optimal_k(&confs, draft_ms, min_sp + 0.25);
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + case_idx,
            sp_hi + 1e-5 >= sp_opt
                && sp_hi_draft <= sp_opt + 1e-5
                && (k_opt > 0 || k_hi_draft == 0)
                && (k_hi_minsp == 0 || k_hi_minsp == k_opt),
            "optimal_k monotonicity in confidences, draft_ms, and min_speedup",
            || {
                format!(
                    "sp_opt={sp_opt} sp_hi={sp_hi} sp_hi_draft={sp_hi_draft} k_opt={k_opt} k_hi_draft={k_hi_draft} k_hi_minsp={k_hi_minsp}"
                )
            },
        )?;

        let mut prev_k = 0usize;
        let mut prev_had_main = false;
        for &dm in &DRAFT_GRID {
            let sched = DsparkConfidenceScheduler {
                cost_model: cm.clone(),
                draft_ms: dm,
                min_speedup: min_sp,
                p_min_early_stop: 0.30,
                conf_calib,
            };
            let (kp, sp) = sched.select_post_draft_k(&confs);
            let (ko, _) = sched.select_optimal_k(&confs);
            let (pk_ref, psp_ref, pmargin) = oracle_select_post_draft_k_f64(&sched, &confs);
            let n_eff = confs.len().min(DSPARK_BLOCK_SIZE);
            let cal_f32: Vec<f32> = confs
                .iter()
                .take(n_eff)
                .map(|&c| (c * conf_calib).clamp(0.0, 1.0))
                .collect();
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + case_idx,
                kp <= n_eff && sp.is_finite() && sp > 0.0 && (ko == 0 || kp >= 1),
                "select_post_draft_k stays in 0..=max_k, finite > 0, and dominates select_optimal_k activation",
                || format!("dm={dm} kp={kp} sp={sp} ko={ko} n_eff={n_eff}"),
            )?;
            if kp >= 1 {
                let exp_tok = oracle_expected_tokens_f64(&cal_f32, kp);
                let amort_tps = exp_tok / (dm as f64 + cm.cost_ms(kp + 1) as f64);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    amort_tps.is_finite() && amort_tps > 0.0 && exp_tok >= 1.0,
                    "select_post_draft_k yields strictly positive finite amortized throughput when k >= 1",
                    || format!("dm={dm} kp={kp} exp_tok={exp_tok} amort_tps={amort_tps}"),
                )?;
            }
            if pmargin > 1e-4 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    kp == pk_ref && ((sp as f64) - psp_ref).abs() <= 1e-4,
                    "select_post_draft_k matches independent f64 oracle",
                    || format!("dm={dm} got=({kp},{sp}) ref=({pk_ref},{psp_ref}) margin={pmargin}"),
                )?;
            }
            let in_main = kp >= 1 && sp >= 1.0 - 1e-6;
            if in_main && prev_had_main {
                let amort_cur =
                    oracle_expected_tokens_f64(&cal_f32, kp) / (dm as f64 + cm.cost_ms(kp + 1) as f64);
                let amort_prev = oracle_expected_tokens_f64(&cal_f32, prev_k)
                    / (dm as f64 + cm.cost_ms(prev_k + 1) as f64);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + case_idx,
                    kp >= prev_k || (amort_cur - amort_prev).abs() <= 1e-6,
                    "select_post_draft_k k is monotonically non-decreasing in draft_ms amortization",
                    || format!("dm={dm} prev_k={prev_k} kp={kp} amort_prev={amort_prev} amort_cur={amort_cur}"),
                )?;
            }
            if in_main {
                prev_k = kp;
                prev_had_main = true;
            }
        }
        checks += 1;
    }

    let boundary_cases: [(u64, usize, Option<(u64, u64)>); 14] = [
        (0, 0, None),
        (0, 1, None),
        (0, 4095, None),
        (0, 4096, Some((0, 4096))),
        (1, 4095, None),
        (1, 4096, None),
        (4095, 4096, None),
        (1, 8190, None),
        (1, 8191, Some((4096, 4096))),
        (4096, 8192, Some((4096, 8192))),
        (4097, 8192, Some((8192, 4096))),
        (u64::MAX - 100, 200, None),
        (u64::MAX - 10, 5, None),
        (u64::MAX, 0, None),
    ];
    for (bi, &(off, len, exp)) in boundary_cases.iter().enumerate() {
        let got = inward_align_4k_range(off, len);
        let ore = oracle_inward_4k_pages(off, len);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + bi as u64,
            got == exp && got == ore,
            "inward 4 KiB page-cache range exact boundary cases",
            || format!("off={off} len={len} got={got:?} exp={exp:?} oracle={ore:?}"),
        )?;
    }

    for i in 0..256u64 {
        let off = if i < 64 {
            rng.range_usize(0, 16_384) as u64
        } else if i < 128 {
            ((rng.range_usize(0, 64) as u64) << 30) + rng.range_usize(0, 8192) as u64
        } else {
            (rng.range_usize(1, 1024) as u64) * 4096 + rng.range_usize(0, 4095) as u64
        };
        let len = if i % 4 == 0 {
            rng.range_usize(0, 4095)
        } else if i % 4 == 1 {
            rng.range_usize(4096, 12_288)
        } else {
            rng.range_usize(0, 262_144)
        };
        let got = inward_align_4k_range(off, len);
        let ore = oracle_inward_4k_pages(off, len);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + i,
            got == ore,
            "inward 4 KiB alignment matches brute-force page-set oracle",
            || format!("off={off} len={len} got={got:?} oracle={ore:?}"),
        )?;
        if len < 4096 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i,
                got.is_none(),
                "spans < 4096 bytes always produce empty inward 4 KiB drop range",
                || format!("off={off} len={len} got={got:?}"),
            )?;
        }
        if let Some((start, alen)) = got {
            let end = start + alen;
            let raw_end = off + len as u64;
            let prev_ok = start < 4096 || (start - 4096) < off;
            let next_ok = end.saturating_add(4096) > raw_end;
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i,
                (start & 4095) == 0
                    && (alen & 4095) == 0
                    && alen >= 4096
                    && start >= off
                    && end <= raw_end
                    && prev_ok
                    && next_ok,
                "inward 4 KiB drop range is strictly aligned, contained inside [off, off+len), and maximal",
                || format!("off={off} len={len} start={start} alen={alen} raw_end={raw_end}"),
            )?;
            if off > 0 && off <= (usize::MAX / 2) as u64 {
                let out_rng = align_page_range(off as usize, len);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + i,
                    out_rng.map_or(false, |(os, olen)| {
                        (os as u64) <= off
                            && ((os + olen) as u64) >= raw_end
                            && (os as u64) <= start
                            && ((os + olen) as u64) >= end
                    }),
                    "inward fadvise range is strictly nested inside [off, off+len) inside outward align_page_range",
                    || format!("off={off} len={len} in=({start},{alen}) out={out_rng:?}"),
                )?;
            }
        }
    }
    checks += 2;

    Ok(checks)
}

fn oracle_repack_q2_k_r4(raw: &[u8], nrows: usize, nb: usize) -> Vec<BlockQ2KR4> {
    let row_bytes = nb * BLOCK_Q2_K_BYTES;
    let n_groups = (nrows + 3) / 4;
    let mut out = vec![BlockQ2KR4::default(); n_groups * nb];
    for rg in 0..n_groups {
        let r_base = rg * 4;
        let valid_k = nrows.saturating_sub(r_base).min(4);
        for i in 0..nb {
            let mut b = BlockQ2KR4::default();
            for k in 0..valid_k {
                let off = (r_base + k) * row_bytes + i * BLOCK_Q2_K_BYTES;
                b.scales[k].copy_from_slice(&raw[off..off + 16]);
                let qs = &raw[off + 16..off + 80];
                for l in 0..32 {
                    let a = qs[l];
                    let c = qs[32 + l];
                    b.q2[k][l] =
                        (a & 0x03) | ((a & 0x30) >> 2) | ((c & 0x03) << 4) | ((c & 0x30) << 2);
                    b.q2[k][32 + l] =
                        ((a & 0x0C) >> 2) | ((a & 0xC0) >> 4) | ((c & 0x0C) << 2) | (c & 0xC0);
                }
                b.d[k] = u16::from_le_bytes([raw[off + 80], raw[off + 81]]);
                b.dmin[k] = u16::from_le_bytes([raw[off + 82], raw[off + 83]]);
            }
            out[rg * nb + i] = b;
        }
    }
    out
}

fn run_dsv41_w3_fused_2row_and_q2k_r4_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w3_fused_2row_and_q2k_r4_avx2_diff";
    let mut rng = SimRng::new(seed ^ 0xD543_000B);
    let mut checks = 0u64;

    let q2_nrows_list: &[usize] = if exhaustive {
        &[1, 3, 4, 5, 7, 8, 12, 16]
    } else {
        &[1, 3, 5, 8]
    };
    let q2_nb_list: &[usize] = if exhaustive { &[1, 2, 4, 8] } else { &[1, 4] };
    for &nrows in q2_nrows_list {
        for &nb in q2_nb_list {
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let got = repack_q2_k_r4_safe(&raw, nrows, nb);
            let exp = oracle_repack_q2_k_r4(&raw, nrows, nb);
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((nrows << 8) | nb) as u64,
                got.len() == exp.len()
                    && got.iter().zip(&exp).all(|(g, e)| {
                        g.q2 == e.q2 && g.scales == e.scales && g.d == e.d && g.dmin == e.dmin
                    }),
                "AVX2 repack_q2_k_r4_safe matches independent scalar BlockQ2KR4 oracle bit-for-bit including zeroed tail lanes",
                || format!("nrows={nrows} nb={nb} got_len={} exp_len={}", got.len(), exp.len()),
            )?;
        }
    }
    checks += 1;

    if is_heavy {
        for &nb in &[1usize, 2, 8] {
            let k = nb * QK_K;
            let mut ys = vec![vec![BlockQ8K::default(); nb]; 5];
            for t in 0..5 {
                let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.1)).collect();
                quantize_row_q8_k(&x, &mut ys[t]);
            }
            let y_refs: Vec<&[BlockQ8K]> = ys.iter().map(|v| v.as_slice()).collect();
            let mut y_packed = vec![BlockQ8K::default(); nb * 5];
            for i in 0..nb {
                for t in 0..5 {
                    y_packed[i * 5 + t] = ys[t][i];
                }
            }
            for &nrows in &[1usize, 4, 7] {
                let row_bytes = nb * BLOCK_Q2_K_BYTES;
                let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
                let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);
                let mut out_r4 = vec![0.0f32; 5 * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, 5, &mut out_r4, nrows);
                for r in 0..nrows {
                    let mut ref_row = [0.0f32; 5];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut ref_row,
                    );
                    for t in 0..5 {
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 12) | (nrows << 6) | (t * nrows + r)) as u64,
                            "Q2_K_R4 AVX2-repacked matmul vs scalar across short and long nb",
                            out_r4[t * nrows + r] as f64,
                            ref_row[t] as f64,
                            1e-4,
                            1e-4,
                        )?;
                    }
                }
            }
        }
        checks += 1;

        let nb = 4usize;
        let n = nb * QK_K;
        let max_m = 12usize;
        let mut y_vecs = Vec::with_capacity(max_m);
        for _ in 0..max_m {
            let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
            let mut q = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k(&x, &mut q);
            y_vecs.push(q);
        }

        let nrows = 9usize;
        let m_list: &[usize] = if exhaustive {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12]
        } else {
            &[1, 2, 3, 5, 8, 9]
        };
        let ranges: [(usize, usize); 7] = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 6),
            (2, 9),
            (0, 9),
        ];

        for ty in [
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ1_M,
        ] {
            let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
            let mut scalar_ref = vec![0.0f32; max_m * nrows];
            for t in 0..max_m {
                for r in 0..nrows {
                    let row = &mat[r * rb..(r + 1) * rb];
                    scalar_ref[t * nrows + r] = match ty {
                        GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                        GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                        _ => unreachable!(),
                    };
                }
            }

            for &m in m_list {
                let mut packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        packed[i * m + t] = y_vecs[t][i];
                    }
                }
                let y_refs: Vec<&[BlockQ8K]> = y_vecs[..m].iter().map(|v| v.as_slice()).collect();
                let mut out_mt = vec![0.0f32; m * nrows];
                matmul_rows_mt(ty, &mat, rb, 0, nrows, &y_refs, &mut out_mt, nrows);

                for &(r0, r1) in &ranges {
                    let mut out_pack = vec![-777.0f32; m * nrows];
                    matmul_rows_packed(ty, &mat, rb, r0, r1, &packed, nb, m, &mut out_pack, nrows);
                    for t in 0..m {
                        for r in 0..nrows {
                            let idx = t * nrows + r;
                            if (r0..r1).contains(&r) {
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | (r0 << 6) | (r1 << 3) | r) as u64,
                                    &format!("{ty:?} 2-row fused matmul_rows_packed vs scalar"),
                                    out_pack[idx] as f64,
                                    scalar_ref[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | (r0 << 6) | (r1 << 3) | r) as u64,
                                    &format!("{ty:?} 2-row fused matmul_rows_packed vs matmul_rows_mt"),
                                    out_pack[idx] as f64,
                                    out_mt[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                            } else {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    ((m << 10) | idx) as u64,
                                    out_pack[idx] == -777.0,
                                    "2-row fused matmul_rows_packed never clobbers rows outside [row_start..row_end)",
                                    || format!("{ty:?} m={m} range={r0}..{r1} t={t} r={r} got={}", out_pack[idx]),
                                )?;
                            }
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    Ok(checks)
}

fn oracle_sample_draft_logits_slice(
    logits: &[f32],
    pruned: Option<&PrunedDraftVocab>,
    temperature: f32,
    top_k: usize,
    top_n_qdist: usize,
    rng_u01: f64,
) -> (i32, Vec<(i32, f32)>) {
    let map_id = |idx: usize| -> i32 {
        match pruned {
            Some(pv) => pv.to_full_id(idx),
            None => idx as i32,
        }
    };
    let is_greedy = temperature <= 0.0 || top_k == 1;
    if is_greedy {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (map_id(best_i), Vec::new());
    }
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let k_keep = if top_k > 0 {
        top_k.min(top_n_qdist.max(1)).min(logits.len())
    } else {
        top_n_qdist.max(1).min(logits.len())
    };
    let mut pairs: Vec<(usize, f32)> = if logits.len() >= 1024 && k_keep < logits.len() {
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        if max_l.is_finite() {
            let cutoff = max_l - 20.0 / inv_t;
            let filtered: Vec<(usize, f32)> = logits
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v >= cutoff)
                .collect();
            if !filtered.is_empty() && (top_k == 0 || filtered.len() >= k_keep) {
                filtered
            } else {
                logits.iter().copied().enumerate().collect()
            }
        } else {
            logits.iter().copied().enumerate().collect()
        }
    } else {
        logits.iter().copied().enumerate().collect()
    };
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k_keep);
    let max_l = pairs[0].1;
    let mut probs = Vec::with_capacity(pairs.len());
    let mut psum = 0.0f64;
    for &(idx, lg) in &pairs {
        let p = (((lg - max_l) * inv_t) as f64).exp();
        probs.push((map_id(idx), p));
        psum += p;
    }
    if psum <= 0.0 {
        let tid = probs[0].0;
        return (tid, vec![(tid, 1.0)]);
    }
    let target_u = rng_u01.clamp(0.0, 1.0 - 1e-12) * psum;
    let mut acc = 0.0f64;
    let mut chosen = probs[probs.len() - 1].0;
    let mut picked = false;
    let mut q_dist = Vec::with_capacity(probs.len());
    for &(fid, p) in &probs {
        acc += p;
        if !picked && acc >= target_u {
            chosen = fid;
            picked = true;
        }
        q_dist.push((fid, (p / psum) as f32));
    }
    (chosen, q_dist)
}

#[allow(clippy::too_many_arguments)]
fn check_compact_sample_bounds(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    chosen: i32,
    q_dist: &[(i32, f32)],
    is_greedy: bool,
    k_keep: usize,
    compact_len: usize,
    full_vocab: usize,
) -> Result<(), SimFailure> {
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        chosen >= 0 && (chosen as usize) < full_vocab,
        "sample_compact_draft_candidates chosen token stays in 0..full_vocab",
        || format!("chosen={chosen} full_vocab={full_vocab}"),
    )?;
    if is_greedy {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            q_dist.is_empty(),
            "sample_compact_draft_candidates greedy mode emits empty q_dist",
            || format!("q_dist_len={}", q_dist.len()),
        )?;
        return Ok(());
    }
    let max_len = k_keep.min(compact_len);
    let mut seen = BTreeSet::new();
    let mut sum_p = 0.0f64;
    let mut chosen_in_dist = false;
    let mut prev_p = f32::INFINITY;
    let mut ok = !q_dist.is_empty() && q_dist.len() <= max_len;
    for &(fid, p) in q_dist {
        if fid < 0 || (fid as usize) >= full_vocab || !p.is_finite() || p < 0.0 || p > 1.0 + 1e-6 {
            ok = false;
        }
        if p > prev_p + 1e-7 {
            ok = false;
        }
        prev_p = p;
        if !seen.insert(fid) {
            ok = false;
        }
        if fid == chosen {
            chosen_in_dist = true;
        }
        sum_p += p as f64;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        ok && chosen_in_dist && (sum_p - 1.0).abs() <= 1e-5,
        "sample_compact_draft_candidates q_dist probabilities are normalized, sorted, distinct, and contain chosen",
        || {
            format!(
                "len={}/{} sum_p={sum_p:.8} chosen={chosen} in_dist={chosen_in_dist} ok={ok}",
                q_dist.len(),
                max_len
            )
        },
    )
}

fn oracle_select_live_post_draft_k_f64(
    sched: &DsparkConfidenceScheduler,
    raw_confs: &[f32],
    live_costs: &LiveVerifyCostTracker,
) -> (usize, f64, f64) {
    let n = raw_confs.len().min(DSPARK_BLOCK_SIZE);
    if n == 0 {
        return (0, 1.0, 1.0);
    }
    let mut cal = [0.0f64; DSPARK_BLOCK_SIZE];
    for i in 0..n {
        cal[i] = ((raw_confs[i] as f64) * (sched.conf_calib as f64)).clamp(0.0, 1.0);
    }
    let t1 = live_costs.cost_ms(1) as f64;
    let draft_ms = (sched.draft_ms.max(0.0)) as f64;
    let mut best_k = 0usize;
    let mut best_amort_tps = 0.0f64;
    let mut best_sunk_sp = 1.0f64;
    let mut runner_up_tps = 0.0f64;
    let mut min_thresh_dist = f64::INFINITY;
    let mut expected = 1.0f64;
    let mut survival = 1.0f64;
    for k in 1..=n {
        survival *= cal[k - 1];
        expected += survival;
        let v_ms = live_costs.cost_ms(k + 1) as f64;
        let sunk_sp = (expected / v_ms) * t1;
        min_thresh_dist = min_thresh_dist.min((sunk_sp - 1.02).abs());
        if sunk_sp >= 1.02 {
            let amort_tps = expected / (draft_ms + v_ms);
            if amort_tps > best_amort_tps {
                runner_up_tps = best_amort_tps;
                best_amort_tps = amort_tps;
                best_k = k;
                best_sunk_sp = sunk_sp;
            } else if amort_tps > runner_up_tps {
                runner_up_tps = amort_tps;
            }
        }
    }
    let tps_margin = if best_k > 0 && runner_up_tps > 0.0 {
        (best_amort_tps - runner_up_tps) / best_amort_tps.max(1e-12)
    } else {
        1.0
    };
    let margin = min_thresh_dist.min(tps_margin);
    if best_k > 0 {
        (best_k, best_sunk_sp, margin)
    } else {
        (0, 1.0, margin)
    }
}

fn run_dsv41_w4_compact_sampler_and_live_roi_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_compact_sampler_and_live_roi_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_000C);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DSPARK_LOGIT_COMPACT_CAP == 1024,
        "DSPARK_LOGIT_COMPACT_CAP equals 1024",
        || format!("got={DSPARK_LOGIT_COMPACT_CAP}"),
    )?;
    checks += 1;

    let full_vocab_small = 256usize;
    let pruned_small = 96usize;
    let scores_small: Vec<f32> = (0..full_vocab_small).map(|_| rng.next_f32()).collect();
    let pv_small = PrunedDraftVocab::build(
        full_vocab_small,
        pruned_small,
        &[0, 1, 7, 42, 128],
        Some(&scores_small),
    );

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sample_compact_draft_candidates(&[0], &[1.0], 0, None, 0.7, 8, 32, 0.5).is_none()
            && sample_compact_draft_candidates(&[], &[], pruned_small, None, 0.7, 8, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(&[], &[], pruned_small, Some(&pv_small), 0.0, 0, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(&[0, 1], &[1.0], pruned_small, None, 0.7, 0, 32, 0.5)
                .is_none()
            && sample_compact_draft_candidates(
                &[0, pruned_small as u32],
                &[1.0, 2.0],
                pruned_small,
                None,
                0.0,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, pruned_small as u32],
                &[1.0, 2.0],
                pruned_small,
                Some(&pv_small),
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1, 2, 3],
                &[4.0, 3.0, 2.0, 1.0],
                pruned_small,
                None,
                0.8,
                8,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NAN, 1.0],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::INFINITY, 1.0],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                pruned_small,
                None,
                0.8,
                0,
                32,
                0.5,
            )
            .is_none()
            && sample_compact_draft_candidates(
                &[0, 1],
                &[f32::NAN, f32::NAN],
                pruned_small,
                None,
                0.0,
                0,
                32,
                0.5,
            )
            .is_none(),
        "sample_compact_draft_candidates returns None on empty, mismatch, OOB id, strict top_k shortage, and non-finite max",
        || "expected None fallback on malformed compact candidate input".to_string(),
    )?;
    let no_topk_short = sample_compact_draft_candidates(
        &[3, 1, 5],
        &[2.0, 2.5, 1.0],
        pruned_small,
        Some(&pv_small),
        0.8,
        0,
        32,
        0.25,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        no_topk_short.as_ref().is_some_and(|(_, qd)| qd.len() == 3),
        "sample_compact_draft_candidates with top_k=0 accepts compact subsets smaller than top_n_qdist",
        || format!("res={no_topk_short:?}"),
    )?;
    let overflow_cnt = DSPARK_LOGIT_COMPACT_CAP + 1;
    let compact_fast_allowed = |cnt: usize, max_l: f32| -> bool {
        max_l.is_finite() && cnt > 0 && cnt <= DSPARK_LOGIT_COMPACT_CAP
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        !compact_fast_allowed(0, 1.0)
            && compact_fast_allowed(1, 1.0)
            && compact_fast_allowed(DSPARK_LOGIT_COMPACT_CAP, 1.0)
            && !compact_fast_allowed(overflow_cnt, 1.0)
            && !compact_fast_allowed(16, f32::NAN),
        "compact buffer overflow (> DSPARK_LOGIT_COMPACT_CAP), empty (0), or non-finite max triggers full-D2H fallback",
        || format!("cap={DSPARK_LOGIT_COMPACT_CAP} overflow_cnt={overflow_cnt}"),
    )?;
    checks += 3;

    let greedy_cases: [(f32, usize); 3] = [(0.0, 0), (-0.5, 16), (0.85, 1)];
    for (gi, &(temp, top_k)) in greedy_cases.iter().enumerate() {
        let mut full = vec![-25.0f32; pruned_small];
        for v in &mut full {
            *v = rng.signed_f32(4.0);
        }
        let t0 = rng.range_usize(1, 20);
        let t1 = rng.range_usize(25, 55);
        let t2 = rng.range_usize(60, pruned_small - 1);
        full[t0] = 9.25;
        full[t1] = 9.25;
        full[t2] = 9.25;

        let mut subset_idx: Vec<usize> = vec![t2, t1, t0];
        let mut used = BTreeSet::from([t0, t1, t2]);
        let extra_n = rng.range_usize(4, 24);
        for _ in 0..extra_n {
            let idx = rng.next_usize(pruned_small);
            if used.insert(idx) {
                subset_idx.push(idx);
            }
        }
        rng.shuffle(&mut subset_idx);
        let c_ids: Vec<u32> = subset_idx.iter().map(|&i| i as u32).collect();
        let c_vals: Vec<f32> = subset_idx.iter().map(|&i| full[i]).collect();

        let got_unpruned = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            pruned_small,
            None,
            temp,
            top_k,
            32,
            0.42,
        );
        let ref_unpruned = oracle_sample_draft_logits_slice(&full, None, temp, top_k, 32, 0.42);
        let argmax_fast = argmax_f32_fast(&full) as i32;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + gi as u64,
            got_unpruned.as_ref() == Some(&ref_unpruned)
                && ref_unpruned.0 == t0 as i32
                && argmax_fast == t0 as i32
                && ref_unpruned.1.is_empty(),
            "greedy compact sampler matches argmax_f32_fast and breaks ties to lowest id regardless of shuffle order",
            || {
                format!(
                    "temp={temp} top_k={top_k} got={got_unpruned:?} ref={ref_unpruned:?} t0={t0}"
                )
            },
        )?;

        let got_pruned = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            pruned_small,
            Some(&pv_small),
            temp,
            top_k,
            32,
            0.42,
        );
        let ref_pruned = pv_small.sample_pruned_draft(&full, temp, top_k, 32, 0.42);
        check_invariant(
            SUITE,
            scenario,
            seed,
            15 + gi as u64,
            got_pruned.as_ref() == Some(&ref_pruned) && ref_pruned.0 == pv_small.to_full_id(t0),
            "greedy compact sampler with PrunedDraftVocab matches sample_pruned_draft bit-exact",
            || format!("got={got_pruned:?} ref={ref_pruned:?}"),
        )?;
    }
    checks += 2;

    let full_vocab_big = 2048usize;
    let eff_vocab_big = 1536usize;
    let scores_big: Vec<f32> = (0..full_vocab_big).map(|_| rng.next_f32()).collect();
    let pv_big = PrunedDraftVocab::build(
        full_vocab_big,
        eff_vocab_big,
        &[0, 1, 2, 17, 1024],
        Some(&scores_big),
    );

    let stoch_configs: [(f32, usize, usize, usize); 8] = [
        (0.7, 0, 32, 12),
        (0.7, 16, 32, 24),
        (0.85, 24, 16, 8),
        (1.2, 8, 64, 48),
        (0.25, 0, 16, 5),
        (0.6, 5, 5, 10),
        (1.0, 0, 1, 9),
        (0.9, 32, 64, 64),
    ];
    for (ci, &(temp, top_k, top_n, peak_cnt)) in stoch_configs.iter().enumerate() {
        let mut full = vec![-120.0f32; eff_vocab_big];
        let mut peak_ids: Vec<usize> = Vec::with_capacity(peak_cnt);
        let mut chosen_set = BTreeSet::new();
        while peak_ids.len() < peak_cnt {
            let idx = rng.next_usize(eff_vocab_big);
            if chosen_set.insert(idx) {
                peak_ids.push(idx);
            }
        }
        let tie_val = 11.5f32;
        for (pi, &idx) in peak_ids.iter().enumerate() {
            full[idx] = if pi < 3 {
                tie_val
            } else {
                tie_val - 0.15 * (pi as f32) - rng.next_f32() * 0.25
            };
        }
        let inv_t = 1.0f32 / temp.max(1e-5);
        let max_l = full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_l - 20.0 / inv_t;
        let mut comp: Vec<(u32, f32)> = full
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v >= cutoff)
            .map(|(i, v)| (i as u32, v))
            .collect();
        rng.shuffle(&mut comp);
        let c_ids: Vec<u32> = comp.iter().map(|&(i, _)| i).collect();
        let c_vals: Vec<f32> = comp.iter().map(|&(_, v)| v).collect();

        let k_keep = if top_k > 0 {
            top_k.min(top_n.max(1)).min(eff_vocab_big)
        } else {
            top_n.max(1).min(eff_vocab_big)
        };
        let u_draw = match ci % 4 {
            0 => 0.0,
            1 => 1.0 - 1e-12,
            2 => -0.5,
            _ => rng.next_f64(),
        };

        let got_un = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            eff_vocab_big,
            None,
            temp,
            top_k,
            top_n,
            u_draw,
        );
        let got_pr = sample_compact_draft_candidates(
            &c_ids,
            &c_vals,
            eff_vocab_big,
            Some(&pv_big),
            temp,
            top_k,
            top_n,
            u_draw,
        );

        if top_k > 0 && c_ids.len() < k_keep {
            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + ci as u64,
                got_un.is_none() && got_pr.is_none(),
                "strict top_k compact subset smaller than k_keep returns None for fallback",
                || format!("ci={ci} len={} k_keep={k_keep}", c_ids.len()),
            )?;
        } else {
            let ref_un = oracle_sample_draft_logits_slice(&full, None, temp, top_k, top_n, u_draw);
            let ref_pr = pv_big.sample_pruned_draft(&full, temp, top_k, top_n, u_draw);
            let ref_pr_oracle = oracle_sample_draft_logits_slice(
                &full,
                Some(&pv_big),
                temp,
                top_k,
                top_n,
                u_draw,
            );

            let (u_tok, u_qd) = got_un.ok_or_else(|| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    30 + ci as u64,
                    "unpruned compact sampler returned Some",
                    format!("ci={ci} unexpected None"),
                )
            })?;
            let (p_tok, p_qd) = got_pr.ok_or_else(|| {
                SimFailure::new(
                    SUITE,
                    scenario,
                    seed,
                    30 + ci as u64,
                    "pruned compact sampler returned Some",
                    format!("ci={ci} unexpected None"),
                )
            })?;

            check_compact_sample_bounds(
                scenario,
                seed,
                30 + ci as u64,
                u_tok,
                &u_qd,
                false,
                k_keep,
                c_ids.len(),
                eff_vocab_big,
            )?;
            check_compact_sample_bounds(
                scenario,
                seed,
                30 + ci as u64,
                p_tok,
                &p_qd,
                false,
                k_keep,
                c_ids.len(),
                full_vocab_big,
            )?;

            let un_exact = u_tok == ref_un.0
                && u_qd.len() == ref_un.1.len()
                && u_qd
                    .iter()
                    .zip(&ref_un.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
            let pr_exact = p_tok == ref_pr.0
                && p_qd.len() == ref_pr.1.len()
                && p_qd
                    .iter()
                    .zip(&ref_pr.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
                && ref_pr.0 == ref_pr_oracle.0
                && ref_pr.1.len() == ref_pr_oracle.1.len()
                && ref_pr
                    .1
                    .iter()
                    .zip(&ref_pr_oracle.1)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());

            check_invariant(
                SUITE,
                scenario,
                seed,
                30 + ci as u64,
                un_exact && pr_exact,
                "sample_compact_draft_candidates matches sample_draft_logits_slice and PrunedDraftVocab::sample_pruned_draft bit-exact",
                || format!("ci={ci} temp={temp} top_k={top_k} top_n={top_n} un_exact={un_exact} pr_exact={pr_exact}"),
            )?;

            let mut perm_ids = comp.clone();
            rng.shuffle(&mut perm_ids);
            let p2_ids: Vec<u32> = perm_ids.iter().map(|&(i, _)| i).collect();
            let p2_vals: Vec<f32> = perm_ids.iter().map(|&(_, v)| v).collect();
            let got_perm = sample_compact_draft_candidates(
                &p2_ids,
                &p2_vals,
                eff_vocab_big,
                Some(&pv_big),
                temp,
                top_k,
                top_n,
                u_draw,
            );
            check_invariant(
                SUITE,
                scenario,
                seed,
                40 + ci as u64,
                got_perm.as_ref().is_some_and(|(t2, q2)| {
                    *t2 == p_tok
                        && q2.len() == p_qd.len()
                        && q2
                            .iter()
                            .zip(&p_qd)
                            .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
                }),
                "sample_compact_draft_candidates is bit-identical across arbitrary candidate permutations",
                || format!("ci={ci} permutation changed result"),
            )?;
        }
    }
    checks += 4;

    let eq_ids: Vec<u32> = vec![15, 3, 27, 9, 0, 21];
    let eq_vals: Vec<f32> = vec![4.25; 6];
    let (eq_tok0, eq_qd) = sample_compact_draft_candidates(
        &eq_ids,
        &eq_vals,
        pruned_small,
        None,
        0.75,
        4,
        16,
        0.0,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 50, "all-equal logits returned Some", "None")
    })?;
    let (eq_tok1, _) = sample_compact_draft_candidates(
        &eq_ids,
        &eq_vals,
        pruned_small,
        None,
        0.75,
        4,
        16,
        1.5,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 50, "all-equal logits clamped rng returned Some", "None")
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        eq_qd.len() == 4
            && eq_qd.iter().map(|&(id, _)| id).collect::<Vec<_>>() == vec![0, 3, 9, 15]
            && eq_qd.iter().all(|&(_, p)| (p - 0.25).abs() < 1e-6)
            && eq_tok0 == 0
            && eq_tok1 == 15,
        "all-equal compact logits break ties ascending by id with exact uniform 1/k probabilities and clamped CDF bounds",
        || format!("eq_tok0={eq_tok0} eq_tok1={eq_tok1} eq_qd={eq_qd:?}"),
    )?;

    let extreme_ids = [2u32, 9, 4];
    let extreme_vals = [-5000.0f32, 5000.0, -4999.0];
    let (ext_tok, ext_qd) = sample_compact_draft_candidates(
        &extreme_ids,
        &extreme_vals,
        pruned_small,
        None,
        1e-6,
        0,
        16,
        0.5,
    )
    .ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 51, "tiny temperature extreme spread returned Some", "None")
    })?;
    check_compact_sample_bounds(
        scenario,
        seed,
        51,
        ext_tok,
        &ext_qd,
        false,
        16,
        extreme_ids.len(),
        pruned_small,
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        ext_tok == 9 && ext_qd[0].0 == 9 && (ext_qd[0].1 - 1.0).abs() < 1e-6,
        "tiny temperature with extreme logit spread stays finite and concentrates mass on max",
        || format!("ext_tok={ext_tok} ext_qd={ext_qd:?}"),
    )?;
    checks += 2;

    let mut lc_init_zero = LiveVerifyCostTracker::new(0.0);
    let lc_init_neg = LiveVerifyCostTracker::new(-12.0);
    let lc_init_nan = LiveVerifyCostTracker::new(f32::NAN);
    for (ti, lc_i) in [&lc_init_zero, &lc_init_neg, &lc_init_nan].iter().enumerate() {
        for m in 1..=DSV41_MAX_SPEC_M {
            let exp = 1.0 + 0.50 * ((m - 1) as f32);
            check_close_f64(
                SUITE,
                scenario,
                seed,
                60 + ti as u64,
                "LiveVerifyCostTracker::new clamps non-positive/NaN base to 1.0",
                lc_i.cost_ms(m) as f64,
                exp as f64,
                1e-5,
                1e-5,
            )?;
        }
    }
    lc_init_zero.observe_ms(3, 120.0);
    lc_init_zero.observe_ms(1, 40.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        63,
        (lc_init_zero.cost_ms(1) - 40.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(2) - 60.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(3) - 120.0).abs() < 1e-4
            && (lc_init_zero.cost_ms(4) - 100.0).abs() < 1e-4
            && lc_init_zero.samples[1] == 1
            && lc_init_zero.samples[2] == 0
            && lc_init_zero.samples[3] == 1,
        "first m=1 observation rescales unobserved M>=2 without clobbering already-observed M",
        || format!("ema={:?} samples={:?}", lc_init_zero.ema_ms, lc_init_zero.samples),
    )?;
    checks += 2;

    let t1_base = 30.0 + rng.next_f32() * 15.0;
    let mut lc = LiveVerifyCostTracker::new(t1_base);
    let mut oracle_ema = [0.0f64; DSV41_MAX_SPEC_M + 1];
    let mut oracle_samples = [0u32; DSV41_MAX_SPEC_M + 1];
    for m in 1..=DSV41_MAX_SPEC_M {
        oracle_ema[m] = (t1_base.max(1.0) as f64) * (1.0 + 0.50 * ((m - 1) as f64));
    }
    for step in 0..48u64 {
        let (m, val) = match step % 12 {
            0 => (0usize, 50.0f32),
            1 => (DSV41_MAX_SPEC_M + 1, 50.0f32),
            2 => (2, f32::NAN),
            3 => (3, f32::INFINITY),
            4 => (4, f32::NEG_INFINITY),
            5 => (2, 0.05),
            6 => (2, -10.0),
            _ => {
                let m = rng.range_usize(1, DSV41_MAX_SPEC_M);
                let v = if m == 1 {
                    32.0 + rng.next_f32() * 12.0
                } else {
                    20.0 + rng.next_f32() * 220.0
                };
                (m, v)
            }
        };
        lc.observe_ms(m, val);
        if m >= 1 && m <= DSV41_MAX_SPEC_M && val.is_finite() && val > 0.1 {
            let n = oracle_samples[m];
            if n == 0 {
                oracle_ema[m] = val as f64;
                if m == 1 {
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_samples[k] == 0 {
                            oracle_ema[k] = (val as f64) * (1.0 + 0.50 * ((k - 1) as f64));
                        }
                    }
                }
            } else {
                let alpha = if n < 4 { 0.35 } else { 0.15 };
                oracle_ema[m] = (1.0 - alpha) * oracle_ema[m] + alpha * (val as f64);
            }
            oracle_samples[m] = n.saturating_add(1);
        }
        for k in 1..=DSV41_MAX_SPEC_M {
            check_invariant(
                SUITE,
                scenario,
                seed,
                70 + step,
                lc.samples[k] == oracle_samples[k] && lc.cost_ms(k).is_finite(),
                "LiveVerifyCostTracker samples match oracle and cost_ms stays finite",
                || format!("step={step} k={k} samples={}/{}", lc.samples[k], oracle_samples[k]),
            )?;
            check_close_f64(
                SUITE,
                scenario,
                seed,
                70 + step,
                "LiveVerifyCostTracker unclamped EMA vs f64 oracle",
                lc.cost_ms(k) as f64,
                oracle_ema[k].max(1.0),
                1e-3,
                1e-4,
            )?;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        125,
        lc.cost_ms(0).to_bits() == lc.cost_ms(1).to_bits()
            && lc.cost_ms(DSV41_MAX_SPEC_M + 9).to_bits()
                == lc.cost_ms(DSV41_MAX_SPEC_M).to_bits(),
        "LiveVerifyCostTracker::cost_ms clamps out-of-range m to [1..=DSV41_MAX_SPEC_M]",
        || format!("c0={} c1={}", lc.cost_ms(0), lc.cost_ms(1)),
    )?;
    checks += 2;

    let mut unclamped_steep = LiveVerifyCostTracker::new(40.0);
    unclamped_steep.observe_ms(1, 40.0);
    unclamped_steep.observe_ms(2, 84.0);
    unclamped_steep.observe_ms(3, 136.0);
    unclamped_steep.observe_ms(4, 192.0);
    unclamped_steep.observe_ms(5, 250.0);
    unclamped_steep.observe_ms(6, 310.0);
    let mut old_clamped_cm = VerifyCostModel::tiberius_regime_b();
    old_clamped_cm.observe_ms(1, 40.0);
    for _ in 0..24 {
        old_clamped_cm.observe_ms(2, 84.0);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        130,
        (unclamped_steep.cost_ms(2) - 84.0).abs() < 1e-4
            && unclamped_steep.cost_ms(2) > 2.0 * unclamped_steep.cost_ms(1)
            && old_clamped_cm.cost_ms(2) <= 1.65 * old_clamped_cm.cost_ms(1) + 0.05,
        "LiveVerifyCostTracker tracks unclamped >2x M=2 cost without 1.65x ceiling distortion",
        || {
            format!(
                "live_t1={} live_t2={} old_t1={} old_t2={}",
                unclamped_steep.cost_ms(1),
                unclamped_steep.cost_ms(2),
                old_clamped_cm.cost_ms(1),
                old_clamped_cm.cost_ms(2)
            )
        },
    )?;

    let mut unclamped_flat = LiveVerifyCostTracker::new(40.0);
    unclamped_flat.observe_ms(1, 40.0);
    unclamped_flat.observe_ms(2, 42.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        131,
        (unclamped_flat.cost_ms(2) - 42.0).abs() < 1e-4
            && unclamped_flat.cost_ms(2) < 1.15 * unclamped_flat.cost_ms(1),
        "LiveVerifyCostTracker tracks sub-1.15x M=2 cost without floor distortion",
        || format!("flat_t1={} flat_t2={}", unclamped_flat.cost_ms(1), unclamped_flat.cost_ms(2)),
    )?;

    let sched_roi = DsparkConfidenceScheduler::regime_b();
    let (k_neg_perfect, sp_neg_perfect) =
        sched_roi.select_live_post_draft_k(&[1.0], &unclamped_steep);
    let (k_neg_hi, sp_neg_hi) =
        sched_roi.select_live_post_draft_k(&[0.98, 0.90, 0.85, 0.80, 0.75], &unclamped_steep);
    let (k_old_forced, _) = sched_roi.select_post_draft_k(&[0.98, 0.0, 0.0, 0.0, 0.0]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        132,
        k_neg_perfect == 0
            && (sp_neg_perfect - 1.0).abs() < 1e-6
            && k_neg_hi == 0
            && (sp_neg_hi - 1.0).abs() < 1e-6
            && !sched_roi.can_reach_live_roi_from_step0(1.0, 5, &unclamped_steep)
            && k_old_forced >= 1,
        "select_live_post_draft_k strictly skips net-negative k=1 when M=2 is slower per token than M=1",
        || {
            format!(
                "k_neg_perfect=({k_neg_perfect},{sp_neg_perfect}) k_neg_hi=({k_neg_hi},{sp_neg_hi}) k_old={k_old_forced}"
            )
        },
    )?;

    let mut skip_k1_pick_k3 = LiveVerifyCostTracker::new(40.0);
    skip_k1_pick_k3.observe_ms(1, 40.0);
    skip_k1_pick_k3.observe_ms(2, 82.0);
    skip_k1_pick_k3.observe_ms(3, 98.0);
    skip_k1_pick_k3.observe_ms(4, 110.0);
    skip_k1_pick_k3.observe_ms(5, 130.0);
    let (k_skip1, sp_skip1) =
        sched_roi.select_live_post_draft_k(&[0.95, 0.93, 0.91, 0.10], &skip_k1_pick_k3);
    let (k_only1, _) = sched_roi.select_live_post_draft_k(&[0.95], &skip_k1_pick_k3);
    check_invariant(
        SUITE,
        scenario,
        seed,
        133,
        k_only1 == 0
            && !sched_roi.can_reach_live_roi_from_step0(0.95, 1, &skip_k1_pick_k3)
            && sched_roi.can_reach_live_roi_from_step0(0.95, 4, &skip_k1_pick_k3)
            && k_skip1 >= 2
            && sp_skip1 >= 1.02,
        "select_live_post_draft_k skips net-negative k=1 while selecting positive-ROI k>=2",
        || format!("k_only1={k_only1} k_skip1={k_skip1} sp_skip1={sp_skip1}"),
    )?;
    checks += 4;

    let live_curves = [
        unclamped_steep.clone(),
        unclamped_flat.clone(),
        skip_k1_pick_k3.clone(),
        LiveVerifyCostTracker::new(34.0),
        lc.clone(),
    ];
    let extreme_live_confs: [&[f32]; 7] = [
        &[],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[f32::NAN, 0.99, 0.99, 0.99, 0.99],
        &[0.95, f32::NAN, 0.95, 0.95],
        &[f32::INFINITY, f32::NEG_INFINITY, 0.9, 0.9],
        &[-2.0, 5.0, 0.8, 0.7],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ];
    let extreme_live_drafts: [f32; 5] = [0.0, -5.0, 8.5, f32::NAN, f32::INFINITY];
    for (ci, curve) in live_curves.iter().enumerate() {
        for &d_ms in &extreme_live_drafts {
            let s = DsparkConfidenceScheduler {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                draft_ms: d_ms,
                min_speedup: 1.02,
                p_min_early_stop: 0.30,
                conf_calib: 1.0,
            };
            for (ei, &confs) in extreme_live_confs.iter().enumerate() {
                let (kl, spl) = s.select_live_post_draft_k(confs, curve);
                let lim = confs.len().min(DSPARK_BLOCK_SIZE);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    140 + (ci * 16 + ei) as u64,
                    kl <= lim && spl.is_finite() && spl >= 1.0 && (kl == 0 || spl >= 1.02 - 1e-6),
                    "select_live_post_draft_k stays finite, in-bounds, and >= 1.02 when k > 0 under extreme inputs",
                    || format!("ci={ci} d_ms={d_ms} ei={ei} kl={kl}/{lim} spl={spl}"),
                )?;
                if !confs.is_empty() {
                    let can0 = s.can_reach_live_roi_from_step0(confs[0], lim, curve);
                    if confs[0].is_nan() {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            140 + (ci * 16 + ei) as u64,
                            !can0 && kl == 0,
                            "NaN conf0 always prunes step 0 and emits k=0",
                            || format!("can0={can0} kl={kl}"),
                        )?;
                    } else if !can0 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            140 + (ci * 16 + ei) as u64,
                            kl == 0 || spl < 1.02 + 1e-5,
                            "can_reach_live_roi_from_step0 == false precludes positive-ROI k",
                            || format!("ci={ci} ei={ei} kl={kl} spl={spl}"),
                        )?;
                    }
                }
            }
        }
    }
    checks += 2;

    for case_idx in 0..32u64 {
        let curve = &live_curves[rng.next_usize(live_curves.len())];
        let n_confs = rng.range_usize(1, 7);
        let confs: Vec<f32> = (0..n_confs).map(|_| rng.next_f32()).collect();
        let conf_calib = 0.60 + rng.next_f32() * 0.55;
        let draft_ms = [0.0f32, 3.5, 8.5, 18.0, 80.0][rng.next_usize(5)];
        let s = DsparkConfidenceScheduler {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            draft_ms,
            min_speedup: 1.02,
            p_min_early_stop: 0.30,
            conf_calib,
        };
        let (kl, spl) = s.select_live_post_draft_k(&confs, curve);
        let (rk, rsp, margin) = oracle_select_live_post_draft_k_f64(&s, &confs, curve);
        let lim = n_confs.min(DSPARK_BLOCK_SIZE);
        check_invariant(
            SUITE,
            scenario,
            seed,
            240 + case_idx,
            kl <= lim && spl.is_finite() && spl >= 1.0 && (kl == 0 || spl >= 1.02 - 1e-6),
            "select_live_post_draft_k randomized contract",
            || format!("kl={kl}/{lim} spl={spl}"),
        )?;
        if margin > 1e-4 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                240 + case_idx,
                kl == rk && ((spl as f64) - rsp).abs() <= 1e-4,
                "select_live_post_draft_k matches independent f64 oracle",
                || format!("got=({kl},{spl}) ref=({rk},{rsp}) margin={margin}"),
            )?;
        }

        let can0 = s.can_reach_live_roi_from_step0(confs[0], lim, curve);
        let can_zero = s.can_reach_live_roi_from_step0(confs[0], 0, curve);
        let can_big = s.can_reach_live_roi_from_step0(confs[0], DSPARK_BLOCK_SIZE + 5, curve);
        let can_cap = s.can_reach_live_roi_from_step0(confs[0], DSPARK_BLOCK_SIZE, curve);
        let can_hi = s.can_reach_live_roi_from_step0((confs[0] + 0.25).min(1.0), lim, curve);
        let c0_f64 = ((confs[0] as f64) * (conf_calib as f64)).clamp(0.0, 1.0);
        let t1_f64 = curve.cost_ms(1) as f64;
        let mut max_opt_sp = 0.0f64;
        for k in 1..=lim {
            let opt_sp = ((1.0 + c0_f64 * (k as f64)) / (curve.cost_ms(k + 1) as f64)) * t1_f64;
            max_opt_sp = max_opt_sp.max(opt_sp);
        }
        let mut optimistic_confs = vec![2.0f32; lim];
        optimistic_confs[0] = confs[0];
        let (k_opt_tail, _) = s.select_live_post_draft_k(&optimistic_confs, curve);

        check_invariant(
            SUITE,
            scenario,
            seed,
            280 + case_idx,
            !can_zero
                && can_big == can_cap
                && (!can0 || can_hi)
                && (can0 || kl == 0 || spl < 1.02 + 1e-5)
                && ((max_opt_sp - 1.02).abs() <= 1e-4 || (can0 == (k_opt_tail > 0))),
            "can_reach_live_roi_from_step0 satisfies zero-bound, cap, monotonicity, soundness, and tightness",
            || {
                format!(
                    "can0={can0} can_hi={can_hi} kl={kl} spl={spl} k_opt_tail={k_opt_tail} max_opt_sp={max_opt_sp}"
                )
            },
        )?;
    }
    checks += 2;

    let mut lc_r = LiveVerifyCostTracker::new(80.0);
    lc_r.observe_ms(1, 80.0);
    lc_r.observe_ms(2, 120.0);
    lc_r.observe_ms(3, 176.0);
    lc_r.observe_ms(5, 240.0);
    let snap_ema = lc_r.ema_ms;
    let snap_samples = lc_r.samples;
    for (bi, bad_prev) in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        0.1,
        -10.0,
    ]
    .into_iter()
    .enumerate()
    {
        lc_r.rescale_ratios_after_t1_update(bad_prev);
        check_invariant(
            SUITE,
            scenario,
            seed,
            320 + bi as u64,
            lc_r.samples == snap_samples
                && lc_r
                    .ema_ms
                    .iter()
                    .zip(&snap_ema)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "rescale_ratios_after_t1_update is a bit-exact no-op on non-finite or <=0.1 prev_t1",
            || format!("bad_prev={bad_prev} ema={:?}", lc_r.ema_ms),
        )?;
    }

    let prev_t1_drop = lc_r.ema_ms[1];
    lc_r.ema_ms[1] = 20.0;
    lc_r.rescale_ratios_after_t1_update(prev_t1_drop);
    check_invariant(
        SUITE,
        scenario,
        seed,
        330,
        lc_r.samples == snap_samples
            && (lc_r.ema_ms[2] - 60.0).abs() < 1e-4
            && (lc_r.ema_ms[3] - 88.0).abs() < 1e-4
            && (lc_r.ema_ms[4] - 50.0).abs() < 1e-4
            && (lc_r.ema_ms[5] - 120.0).abs() < 1e-4
            && (lc_r.ema_ms[6] - 70.0).abs() < 1e-4,
        "rescale_ratios_after_t1_update clamps extreme downward ratio at 0.5 and refreshes unobserved M",
        || format!("ema={:?}", lc_r.ema_ms),
    )?;

    let prev_t1_jump = lc_r.ema_ms[1];
    lc_r.ema_ms[1] = 150.0;
    lc_r.rescale_ratios_after_t1_update(prev_t1_jump);
    check_invariant(
        SUITE,
        scenario,
        seed,
        331,
        lc_r.samples == snap_samples
            && (lc_r.ema_ms[2] - 150.0).abs() < 1e-4
            && (lc_r.ema_ms[3] - 176.0).abs() < 1e-4
            && (lc_r.ema_ms[4] - 375.0).abs() < 1e-4
            && (lc_r.ema_ms[5] - 240.0).abs() < 1e-4,
        "rescale_ratios_after_t1_update clamps extreme upward ratio at 2.0 and enforces >= new_t1 floor",
        || format!("ema={:?}", lc_r.ema_ms),
    )?;

    for rcase in 0..16u64 {
        let init_t1 = 25.0 + rng.next_f32() * 90.0;
        let mut lc_rand = LiveVerifyCostTracker::new(init_t1);
        lc_rand.observe_ms(1, init_t1);
        for k in 2..=DSV41_MAX_SPEC_M {
            if rng.chance(2, 3) {
                lc_rand.observe_ms(k, init_t1 * (0.9 + rng.next_f32() * 3.0));
            }
        }
        let before_ema = lc_rand.ema_ms;
        let before_samples = lc_rand.samples;
        let prev_t1 = before_ema[1];
        let new_t1 = 10.0 + rng.next_f32() * 140.0;
        lc_rand.ema_ms[1] = new_t1;
        lc_rand.rescale_ratios_after_t1_update(prev_t1);
        let scale_f64 = ((new_t1 as f64) / (prev_t1 as f64)).clamp(0.5, 2.0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            340 + rcase,
            lc_rand.samples == before_samples,
            "rescale_ratios_after_t1_update never mutates sample counts",
            || format!("got={:?} exp={:?}", lc_rand.samples, before_samples),
        )?;
        for k in 2..=DSV41_MAX_SPEC_M {
            let exp_k = if before_samples[k] > 0 {
                ((before_ema[k] as f64) * scale_f64).max(new_t1 as f64)
            } else {
                (new_t1 as f64) * (1.0 + 0.50 * ((k - 1) as f64))
            };
            check_close_f64(
                SUITE,
                scenario,
                seed,
                340 + rcase,
                "rescale_ratios_after_t1_update vs independent f64 oracle",
                lc_rand.ema_ms[k] as f64,
                exp_k,
                1e-3,
                1e-4,
            )?;
        }
    }
    checks += 3;

    Ok(checks)
}

fn run_dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_000D);
    let mut checks = 0u64;

    const IQ_ALL: [GgmlType; 5] = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
    ];
    let iq_types: &[GgmlType] = if is_heavy {
        &IQ_ALL
    } else {
        let idx = (seed as usize) % IQ_ALL.len();
        &IQ_ALL[idx..idx + 1]
    };
    let nb = if is_heavy { 3usize } else { 1usize };
    let n = nb * QK_K;
    let nrows = if is_heavy { 13usize } else { 5usize };
    let m_list: &[usize] = if is_heavy {
        &[1, 2, 3, 4, 8]
    } else {
        &[1, 2]
    };
    let max_m = *m_list.iter().max().unwrap();

    let mut y_vecs = Vec::with_capacity(max_m);
    for _ in 0..max_m {
        let x: Vec<f32> = (0..n).map(|_| rng.signed_f32(1.4)).collect();
        let mut q = vec![BlockQ8K::default(); nb];
        quantize_row_q8_k(&x, &mut q);
        y_vecs.push(q);
    }

    let ranges: &[(usize, usize)] = if is_heavy {
        &[
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (0, 7),
            (0, 8),
            (1, 9),
            (2, 13),
            (0, 13),
        ]
    } else {
        &[(0, 4), (0, 5)]
    };

    for &ty in iq_types {
        let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
        let mut f64_oracle = vec![0.0f64; max_m * nrows];
        let mut scalar_ref = vec![0.0f32; max_m * nrows];
        for r in 0..nrows {
            let row = &mat[r * rb..(r + 1) * rb];
            let w_f64 = match ty {
                GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                _ => unreachable!(),
            };
            for t in 0..max_m {
                f64_oracle[t * nrows + r] = dot_f64_with_q8k(&w_f64, &y_vecs[t]);
                scalar_ref[t * nrows + r] = match ty {
                    GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                    GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                    _ => unreachable!(),
                };
            }
        }

        for &(r0, r1) in ranges {
            let mut out_m1 = vec![-555.0f32; r1 - r0];
            matmul_rows_m1_slice(ty, &mat, rb, r0, r1, &y_vecs[0], &mut out_m1);
            for r in r0..r1 {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((r0 << 8) | (r1 << 4) | r) as u64,
                    &format!("{ty:?} 4-row matmul_rows_m1_slice vs independent f64 oracle"),
                    out_m1[r - r0] as f64,
                    f64_oracle[r],
                    1e-3,
                    1e-4,
                )?;
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    ((r0 << 8) | (r1 << 4) | r) as u64,
                    &format!("{ty:?} 4-row matmul_rows_m1_slice vs scalar Q8K"),
                    out_m1[r - r0] as f64,
                    scalar_ref[r] as f64,
                    1e-4,
                    1e-4,
                )?;
            }
        }

        for &m in m_list {
            let mut packed = vec![BlockQ8K::default(); nb * m];
            for i in 0..nb {
                for t in 0..m {
                    packed[i * m + t] = y_vecs[t][i];
                }
            }
            let y_refs: Vec<&[BlockQ8K]> = y_vecs[..m].iter().map(|v| v.as_slice()).collect();
            let mut out_mt = vec![0.0f32; m * nrows];
            let mut out_pk = vec![0.0f32; m * nrows];
            matmul_rows_mt(ty, &mat, rb, 0, nrows, &y_refs, &mut out_mt, nrows);
            matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed, nb, m, &mut out_pk, nrows);
            for t in 0..m {
                for r in 0..nrows {
                    let idx = t * nrows + r;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 10) | idx) as u64,
                        &format!("{ty:?} 4-row matmul_rows_mt vs independent f64 oracle"),
                        out_mt[idx] as f64,
                        f64_oracle[idx],
                        1e-3,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 10) | idx) as u64,
                        &format!("{ty:?} 4-row matmul_rows_packed vs independent f64 oracle"),
                        out_pk[idx] as f64,
                        f64_oracle[idx],
                        1e-3,
                        1e-4,
                    )?;
                }
            }

            if let Some((out_g1, out_s1, out_gp)) =
                avx512_raw_gather_vs_scalar(ty, &mat, rb, nrows, &y_vecs[0], &packed, nb, m)
            {
                for r in 0..nrows {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 8) | r) as u64,
                        out_g1[r].to_bits() == out_s1[r].to_bits(),
                        "4-row zero-vpmulld AVX-512 raw gather vs scalar-LUT m1 bit-exact",
                        || format!("{ty:?} nrows={nrows} r={r} g={} s={}", out_g1[r], out_s1[r]),
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((m << 8) | r) as u64,
                        &format!("{ty:?} 4-row raw gather m1 vs f64 oracle"),
                        out_g1[r] as f64,
                        f64_oracle[r],
                        1e-3,
                        1e-4,
                    )?;
                }
                for t in 0..m {
                    for r in 0..nrows {
                        let idx = t * nrows + r;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((m << 10) | idx) as u64,
                            &format!("{ty:?} raw gather packed vs f64 oracle"),
                            out_gp[idx] as f64,
                            f64_oracle[idx],
                            1e-3,
                            1e-4,
                        )?;
                    }
                }
            }
        }
        checks += 2;
    }

    let q2_nrows: &[usize] = if is_heavy && exhaustive {
        &[1, 2, 3, 4, 5, 7, 13]
    } else if is_heavy {
        &[2, 5, 13]
    } else {
        &[5]
    };
    let q2_ms: &[usize] = if is_heavy {
        &[1, 2, 3, 4, 8]
    } else {
        &[2, 3]
    };
    let q2_nb = if is_heavy { 3usize } else { 1usize };
    let q2_k = q2_nb * QK_K;
    let q2_max_m = *q2_ms.iter().max().unwrap();
    let mut q2_ys = Vec::with_capacity(q2_max_m);
    for _ in 0..q2_max_m {
        let x: Vec<f32> = (0..q2_k).map(|_| rng.signed_f32(2.0)).collect();
        let mut q = vec![BlockQ8K::default(); q2_nb];
        quantize_row_q8_k(&x, &mut q);
        q2_ys.push(q);
    }

    for &nr in q2_nrows {
        let row_bytes = q2_nb * BLOCK_Q2_K_BYTES;
        let raw = make_random_q2_k_bytes(nr, q2_nb, &mut rng);
        let r4 = repack_q2_k_r4_safe(&raw, nr, q2_nb);
        let mut f64_ref = vec![0.0f64; q2_max_m * nr];
        for r in 0..nr {
            let w_f64 =
                independent_dequant_q2_k_f64(&raw[r * row_bytes..(r + 1) * row_bytes], q2_nb);
            for t in 0..q2_max_m {
                f64_ref[t * nr + r] = dot_f64_with_q8k(&w_f64, &q2_ys[t]);
            }
        }
        for &m in q2_ms {
            let mut y_packed = vec![BlockQ8K::default(); q2_nb * m];
            for i in 0..q2_nb {
                for t in 0..m {
                    y_packed[i * m + t] = q2_ys[t][i];
                }
            }
            let mut out_r4 = vec![0.0f32; m * nr];
            let mut out_sc = vec![0.0f32; m * nr];
            matmul_q2_k_r4_packed_safe(&r4, q2_nb, 0, nr, &y_packed, m, &mut out_r4, nr);
            matmul_q2_k_r4_scalar_safe(&r4, q2_nb, 0, nr, &y_packed, m, &mut out_sc, nr);
            for t in 0..m {
                for r in 0..nr {
                    let idx = t * nr + r;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((nr << 10) | (m << 6) | idx) as u64,
                        "dspark matmul_q2_k_r4 packed vs independent f64 oracle",
                        out_r4[idx] as f64,
                        f64_ref[idx],
                        1e-3,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((nr << 10) | (m << 6) | idx) as u64,
                        "dspark matmul_q2_k_r4 packed vs r4 scalar",
                        out_r4[idx] as f64,
                        out_sc[idx] as f64,
                        1e-4,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 1;
    }

    Ok(checks)
}

fn oracle_eval_moe_jobs_scalar(
    weights: &MoeRawWeights<'_>,
    cur: &[f32],
    nt: usize,
    jobs: &[(usize, Vec<(usize, f32)>)],
) -> Vec<f32> {
    let d = weights.d;
    let ff = weights.ff;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_rb = weights.gate_ty.nbytes(d).unwrap();
    let u_rb = weights.up_ty.nbytes(d).unwrap();
    let d_rb = weights.down_ty.nbytes(ff).unwrap();
    let mut x_q8_all = vec![vec![BlockQ8K::default(); nb_x]; nt];
    for t in 0..nt {
        quantize_row_q8_k(&cur[t * d..(t + 1) * d], &mut x_q8_all[t]);
    }
    let mut out = vec![0.0f32; nt * d];
    let mut mid_f32 = vec![0.0f32; ff];
    let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
    for (eid, pairs) in jobs {
        for &(t, wt) in pairs {
            for k in 0..ff {
                let g_off = (*eid * ff + k) * g_rb;
                let u_off = (*eid * ff + k) * u_rb;
                let g = dot_moe_row_scalar(
                    weights.gate_ty,
                    &weights.gate_all[g_off..g_off + g_rb],
                    &x_q8_all[t],
                );
                let u = dot_moe_row_scalar(
                    weights.up_ty,
                    &weights.up_all[u_off..u_off + u_rb],
                    &x_q8_all[t],
                )
                .clamp(-weights.clamp, weights.clamp);
                let silu_g = (g / (1.0f32 + (-g).exp())).min(weights.clamp);
                mid_f32[k] = silu_g * u;
            }
            quantize_row_q8_k(&mid_f32, &mut mid_q8);
            for r in 0..d {
                let dn_off = (*eid * d + r) * d_rb;
                let dv = dot_moe_row_scalar(
                    weights.down_ty,
                    &weights.down_all[dn_off..dn_off + d_rb],
                    &mid_q8,
                );
                out[t * d + r] += wt * dv;
            }
        }
    }
    out
}

fn run_dsv41_w4_moe_lpt_scatter_diff(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w4_moe_lpt_sort_and_scatter_nt_gt8_diff";
    let mut rng = SimRng::new(seed ^ 0xD544_1690);
    let d = 256usize;
    let ff = 256usize;
    let n_exp = 8usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let g0_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u0_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let d0_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();
    let g1_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u1_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d1_rb = GgmlType::IQ2_XS.nbytes(ff).unwrap();

    let mut g0_all = Vec::with_capacity(n_exp * ff * g0_rb);
    let mut u0_all = Vec::with_capacity(n_exp * ff * u0_rb);
    let mut d0_all = Vec::with_capacity(n_exp * d * d0_rb);
    let mut g1_all = Vec::with_capacity(n_exp * ff * g1_rb);
    let mut u1_all = Vec::with_capacity(n_exp * ff * u1_rb);
    let mut d1_all = Vec::with_capacity(n_exp * d * d1_rb);
    for _ in 0..n_exp * ff {
        g0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        g1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
    }
    for _ in 0..n_exp * d {
        d0_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
        d1_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_ff, &mut rng));
    }

    let guard = TempFileGuard::new("dsv41_lpt_scatter", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &g0_all,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &u0_all,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            GgmlType::IQ1_M as u32,
            &d0_all,
        ),
        (
            "blk.1.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XXS as u32,
            &g1_all,
        ),
        (
            "blk.1.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            GgmlType::IQ2_XS as u32,
            &u1_all,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            GgmlType::IQ2_XS as u32,
            &d1_all,
        ),
    ];
    let mut offsets = [0usize; 6];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write lpt scatter gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 2;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 4;
    cfg.swiglu_clamp_exp = vec![7.0, 7.0];
    cfg.swiglu_clamp_shexp = vec![7.0, 7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open lpt scatter gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    let pool = Dsv41CpuPool::new(4);
    let layer_weights = [
        MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g0_all,
            up_ty: GgmlType::IQ2_XXS,
            up_all: &u0_all,
            down_ty: GgmlType::IQ1_M,
            down_all: &d0_all,
            clamp: 7.0,
        },
        MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g1_all,
            up_ty: GgmlType::IQ2_XS,
            up_all: &u1_all,
            down_ty: GgmlType::IQ2_XS,
            down_all: &d1_all,
            clamp: 7.0,
        },
    ];

    let nt_list: &[usize] = if exhaustive {
        &[5, 8, 11, 13, 20]
    } else {
        &[8, 11, 13, 20]
    };
    let mut checks = 0u64;

    for (il, weights) in layer_weights.iter().enumerate() {
        for &nt in nt_list {
            let cur: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(1.3)).collect();
            let counts: [usize; 8] = if nt >= 20 {
                [1, 2, 1, 3, 2, 4, 1, 10]
            } else if nt >= 11 {
                [1, 2, 1, 3, 2, 4, 1, 3]
            } else {
                [1, 2, 1, 3, 2, 4, 1, 2]
            };
            let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
            for eid in 0..n_exp {
                let m = counts[eid].min(nt);
                let mut pairs = Vec::with_capacity(m);
                let mut used_t = BTreeSet::new();
                for j in 0..m {
                    let mut tok = (eid * 3 + j * 5 + (seed as usize)) % nt;
                    while !used_t.insert(tok) {
                        tok = (tok + 1) % nt;
                    }
                    let wt = 0.15 + 0.07 * ((eid + j) % 5) as f32;
                    pairs.push((tok, wt));
                }
                jobs.push((eid, pairs));
            }
            let oracle_out = oracle_eval_moe_jobs_scalar(weights, &cur, nt, &jobs);
            let mut out_raw = vec![0.0f32; nt * d];
            let mut out_r4 = vec![0.0f32; nt * d];
            let mut out_r4_bg = vec![0.0f32; nt * d];
            moe_raw.eval_cpu_jobs(il, &cur, nt, &jobs, 7.0, &mut out_raw, &pool);
            moe_r4.eval_cpu_jobs(il, &cur, nt, &jobs, 7.0, &mut out_r4, &pool);
            moe_r4.eval_cpu_jobs_bg_sync(il, &cur, nt, &jobs, 7.0, &mut out_r4_bg, &pool);

            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt) as u64,
                &format!("layer={il} nt={nt} raw heterogeneous-m LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs,
                &out_raw,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt) as u64,
                &format!("layer={il} nt={nt} R4 heterogeneous-m LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs,
                &out_r4,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            for i in 0..out_r4.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((il << 8) | nt) as u64,
                    out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                    "heterogeneous-m LPT R4 bg_sync matches fg bit-exact",
                    || format!("layer={il} nt={nt} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
                )?;
            }

            let mut jobs_rev = jobs.clone();
            jobs_rev.reverse();
            let mut out_rev = vec![0.0f32; nt * d];
            moe_raw.eval_cpu_jobs(il, &cur, nt, &jobs_rev, 7.0, &mut out_rev, &pool);
            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 8) | nt | 0x80) as u64,
                &format!("layer={il} nt={nt} reversed-job-order LPT scatter vs independent scalar oracle"),
                weights,
                &cur,
                nt,
                &jobs_rev,
                &out_rev,
                &oracle_out,
                5e-4,
                5e-4,
            )?;
            checks += 3;
        }
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

#[derive(Clone, Copy)]
struct OracleDownRowPlan {
    n_chunks: usize,
    q_rg: usize,
    rem_rg: usize,
    fixed_chunk: usize,
    d: usize,
}

impl OracleDownRowPlan {
    fn new(d: usize, n_workers: usize, max_chunk: usize) -> Self {
        if d.is_multiple_of(4) && n_workers > 1 && max_chunk >= 4 {
            let ng = d / 4;
            let min_chunks = d.div_ceil(max_chunk);
            let aligned = min_chunks.div_ceil(n_workers) * n_workers;
            if aligned > 0 && aligned <= ng {
                let q_rg = ng / aligned;
                let rem_rg = ng % aligned;
                let max_rows = (q_rg + usize::from(rem_rg > 0)) * 4;
                if max_rows <= max_chunk {
                    return Self {
                        n_chunks: aligned,
                        q_rg,
                        rem_rg,
                        fixed_chunk: 0,
                        d,
                    };
                }
            }
        }
        Self {
            n_chunks: d.div_ceil(max_chunk),
            q_rg: 0,
            rem_rg: 0,
            fixed_chunk: max_chunk,
            d,
        }
    }

    fn range(&self, ci: usize) -> (usize, usize) {
        if self.fixed_chunk > 0 {
            let r0 = ci * self.fixed_chunk;
            (r0, (r0 + self.fixed_chunk).min(self.d))
        } else {
            let (rg0, rg1) = if ci < self.rem_rg {
                (ci * (self.q_rg + 1), (ci + 1) * (self.q_rg + 1))
            } else {
                let base = self.rem_rg * (self.q_rg + 1) + (ci - self.rem_rg) * self.q_rg;
                (base, base + self.q_rg)
            };
            (rg0 * 4, rg1 * 4)
        }
    }
}

fn check_down_row_plan_invariants(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    d: usize,
    n_workers: usize,
    max_chunk: usize,
) -> Result<OracleDownRowPlan, SimFailure> {
    let plan = OracleDownRowPlan::new(d, n_workers, max_chunk);
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        plan.n_chunks >= 1 && plan.n_chunks <= d,
        "DownRowPlan chunk count stays within [1, d]",
        || format!("d={d} nw={n_workers} max_chunk={max_chunk} n_chunks={}", plan.n_chunks),
    )?;
    let mut prev_r1 = 0usize;
    let mut min_len = usize::MAX;
    let mut max_len = 0usize;
    for ci in 0..plan.n_chunks {
        let (r0, r1) = plan.range(ci);
        let len = r1.saturating_sub(r0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            r0 == prev_r1 && r0 < r1 && r1 <= d && len <= max_chunk,
            "DownRowPlan chunks are contiguous, non-empty, <= max_chunk, with zero gaps or overlaps",
            || format!("d={d} nw={n_workers} max_chunk={max_chunk} ci={ci} prev={prev_r1} r=({r0},{r1})"),
        )?;
        if plan.fixed_chunk == 0 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                r0.is_multiple_of(4) && len.is_multiple_of(4),
                "balanced DownRowPlan chunks stay aligned to 4-row R4 groups",
                || format!("d={d} nw={n_workers} ci={ci} r=({r0},{r1})"),
            )?;
        }
        min_len = min_len.min(len);
        max_len = max_len.max(len);
        prev_r1 = r1;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        prev_r1 == d
            && (plan.fixed_chunk > 0
                || (plan.n_chunks.is_multiple_of(n_workers) && max_len - min_len <= 4)),
        "DownRowPlan covers exact [0..d) and balances row-groups within <=4 rows across worker-aligned chunks",
        || {
            format!(
                "d={d} nw={n_workers} max_chunk={max_chunk} prev_r1={prev_r1} n_chunks={} min={min_len} max={max_len}",
                plan.n_chunks
            )
        },
    )?;
    Ok(plan)
}

fn write_single_layer_moe_gguf(
    guard: &TempFileGuard,
    scenario: &'static str,
    seed: u64,
    n_exp: usize,
    weights: &MoeRawWeights<'_>,
) -> Result<(), SimFailure> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 3] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [weights.d as u64, weights.ff as u64, n_exp as u64],
            weights.gate_ty as u32,
            weights.gate_all,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [weights.d as u64, weights.ff as u64, n_exp as u64],
            weights.up_ty as u32,
            weights.up_all,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [weights.ff as u64, weights.d as u64, n_exp as u64],
            weights.down_ty as u32,
            weights.down_all,
        ),
    ];
    let mut offsets = [0usize; 3];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "write w5 moe gguf", e.to_string()))
}

fn run_dsv41_w5_down_row_plan_and_stage1_order_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w5_down_row_plan_and_stage1_order_diff";
    let mut rng = SimRng::new(seed ^ 0xD545_1680);
    let mut checks = 0u64;

    let prod_plan = check_down_row_plan_invariants(scenario, seed, 0, 5120, 12, 32)?;
    let mut cnt_32 = 0usize;
    let mut cnt_28 = 0usize;
    for ci in 0..prod_plan.n_chunks {
        let (r0, r1) = prod_plan.range(ci);
        let len = r1 - r0;
        if len == 32 {
            cnt_32 += 1;
        } else if len == 28 {
            cnt_28 += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        prod_plan.n_chunks == 168
            && prod_plan.fixed_chunk == 0
            && prod_plan.q_rg == 7
            && prod_plan.rem_rg == 104
            && cnt_32 == 104
            && cnt_28 == 64
            && cnt_32 * 32 + cnt_28 * 28 == 5120,
        "DSv4.1 production DownRowPlan(5120, 12, 32) yields exact 168 balanced chunks (104x32 + 64x28)",
        || {
            format!(
                "n_chunks={} q={} rem={} cnt32={cnt_32} cnt28={cnt_28}",
                prod_plan.n_chunks, prod_plan.q_rg, prod_plan.rem_rg
            )
        },
    )?;
    checks += 1;

    let grid_d = [4usize, 16, 32, 34, 63, 256, 512, 768, 1024, 1536, 5120, 7168];
    let grid_nw = [1usize, 2, 3, 4, 6, 8, 12, 16];
    let grid_mc = [1usize, 3, 4, 16, 32, 64];
    for (di, &d) in grid_d.iter().enumerate() {
        for &nw in &grid_nw {
            let mc = grid_mc[(di + nw + (seed as usize)) % grid_mc.len()];
            let _ = check_down_row_plan_invariants(scenario, seed, 10 + di as u64, d, nw, mc)?;
        }
    }
    for r in 0..32u64 {
        let d = if rng.chance(3, 4) {
            rng.range_usize(1, 2048) * 4
        } else {
            rng.range_usize(1, 4096)
        };
        let nw = rng.range_usize(1, 24);
        let mc = rng.range_usize(1, 64);
        let _ = check_down_row_plan_invariants(scenario, seed, 50 + r, d, nw, mc)?;
    }
    checks += 2;

    for case in 0..16u64 {
        let n_sb = rng.range_usize(2, 24);
        let r4_flags: Vec<bool> = (0..n_sb).map(|_| rng.chance(1, 2)).collect();
        let ms: Vec<usize> = (0..n_sb).map(|_| rng.range_usize(1, 16)).collect();
        let mut ord: Vec<usize> = (0..n_sb).collect();
        ord.sort_unstable_by(|&a, &b| {
            r4_flags[a]
                .cmp(&r4_flags[b])
                .then_with(|| ms[b].cmp(&ms[a]))
                .then_with(|| a.cmp(&b))
        });
        let seen: BTreeSet<usize> = ord.iter().copied().collect();
        let mut seen_r4 = false;
        let mut ordered_ok = seen.len() == n_sb;
        for w in ord.windows(2) {
            let a = w[0];
            let b = w[1];
            if r4_flags[a] {
                seen_r4 = true;
            }
            if seen_r4 && !r4_flags[b] {
                ordered_ok = false;
            }
            if r4_flags[a] == r4_flags[b] && (ms[a] < ms[b] || (ms[a] == ms[b] && a >= b)) {
                ordered_ok = false;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + case,
            ordered_ok,
            "raw-first LPT stage1_order forms an exact bijection with raw strictly before R4 and descending m",
            || format!("case={case} n_sb={n_sb} ord={ord:?}"),
        )?;
    }
    checks += 1;

    if !is_heavy {
        return Ok(checks);
    }

    let d = 512usize;
    let ff = 256usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;
    let g_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();

    let mut g_all = Vec::with_capacity(n_exp * ff * g_rb);
    let mut u_all = Vec::with_capacity(n_exp * ff * u_rb);
    let mut d_all = Vec::with_capacity(n_exp * d * d_rb);
    for _ in 0..n_exp * ff {
        g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_x, &mut rng));
        u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_x, &mut rng));
    }
    for _ in 0..n_exp * d {
        d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ff, &mut rng));
    }

    let weights = MoeRawWeights {
        d,
        ff,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_all,
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_all,
        down_ty: GgmlType::IQ1_M,
        down_all: &d_all,
        clamp: 7.0,
    };
    let guard = TempFileGuard::new("dsv41_w5_stage1_order", seed, "gguf");
    write_single_layer_moe_gguf(&guard, scenario, seed, n_exp, &weights)?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 1;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0];
    cfg.swiglu_clamp_shexp = vec![7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 200, "open w5 stage1 gguf", e.to_string())
    })?;
    let mut moe_mixed = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 200, "from_gguf mixed", e.to_string())
    })?;
    moe_mixed.set_use_r4(true);
    let exp_bytes = moe_mixed.r4_expert_bytes(0).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 200, "r4_expert_bytes", "None".to_string())
    })?;
    let half_cap = exp_bytes * 3;
    moe_mixed.set_r4_evict_policy(16_000, 200);
    moe_mixed.set_r4_limits_mode_ext(half_cap, 1, 16, true, false);

    let pool4 = Dsv41CpuPool::new(4);
    let pool3 = Dsv41CpuPool::new(3);
    let profile_even = [100u64, 0, 90, 0, 80, 0];
    let vram_mask = [false; 6];
    let (pw_cnt, _) =
        moe_mixed.prewarm_r4_from_profile(&profile_even, &vram_mask, half_cap, 2_000, 0, &pool4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        201,
        pw_cnt == 3
            && moe_mixed.r4_repacked_experts() == 3
            && moe_mixed.r4_arena_bytes() == half_cap,
        "mixed raw+R4 setup prewarms exact 3 even experts (0,2,4) leaving (1,3,5) raw",
        || {
            format!(
                "pw_cnt={pw_cnt} repacked={} arena={}/{half_cap}",
                moe_mixed.r4_repacked_experts(),
                moe_mixed.r4_arena_bytes()
            )
        },
    )?;

    for &nt in &[1usize, 2, 4, 6, 8] {
        let cur: Vec<f32> = (0..nt * d).map(|_| rng.signed_f32(1.25)).collect();
        let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_exp);
        for eid in 0..n_exp {
            let m = if nt == 1 {
                1
            } else {
                ((eid % 3) + 1).min(nt)
            };
            let mut pairs = Vec::with_capacity(m);
            let mut used_t = BTreeSet::new();
            for j in 0..m {
                let mut tok = (eid * 2 + j * 3 + (seed as usize)) % nt;
                while !used_t.insert(tok) {
                    tok = (tok + 1) % nt;
                }
                let wt = 0.14 + 0.05 * ((eid + j) % 5) as f32;
                pairs.push((tok, wt));
            }
            jobs.push((eid, pairs));
        }

        let oracle_out = oracle_eval_moe_jobs_scalar(&weights, &cur, nt, &jobs);
        let mut out_fg4 = vec![0.0f32; nt * d];
        let mut out_bg4 = vec![0.0f32; nt * d];
        let mut out_fg3 = vec![0.0f32; nt * d];
        let mut out_bg3 = vec![0.0f32; nt * d];
        moe_mixed.eval_cpu_jobs(0, &cur, nt, &jobs, 7.0, &mut out_fg4, &pool4);
        moe_mixed.eval_cpu_jobs_bg_sync(0, &cur, nt, &jobs, 7.0, &mut out_bg4, &pool4);
        moe_mixed.eval_cpu_jobs(0, &cur, nt, &jobs, 7.0, &mut out_fg3, &pool3);
        moe_mixed.eval_cpu_jobs_bg_sync(0, &cur, nt, &jobs, 7.0, &mut out_bg3, &pool3);

        for i in 0..out_fg4.len() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                210 + nt as u64,
                out_fg4[i].to_bits() == out_bg4[i].to_bits()
                    && out_fg3[i].to_bits() == out_bg3[i].to_bits()
                    && out_fg4[i].to_bits() == out_fg3[i].to_bits(),
                "mixed raw+R4 raw-first stage1_order preserves bit-exact fg == bg_sync across 3/4-worker DownRowPlan and sub64 paths",
                || {
                    format!(
                        "nt={nt} i={i} fg4={} bg4={} fg3={} bg3={}",
                        out_fg4[i], out_bg4[i], out_fg3[i], out_bg3[i]
                    )
                },
            )?;
        }

        if nt == 1 {
            let mut out_m1 = vec![0.0f32; d];
            moe_mixed.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_m1, &pool4);
            for i in 0..d {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    220,
                    out_m1[i].to_bits() == out_fg4[i].to_bits(),
                    "eval_cpu_jobs_m1_fused_fg matches eval_cpu_jobs bit-exact under mixed raw+R4 stage1_order",
                    || format!("i={i} m1={} fg={}", out_m1[i], out_fg4[i]),
                )?;
            }
        }

        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            230 + nt as u64,
            &format!("nt={nt} mixed raw+R4 raw-first LPT matches independent scalar oracle"),
            &weights,
            &cur,
            nt,
            &jobs,
            &out_fg4,
            &oracle_out,
            5e-4,
            5e-4,
        )?;
        checks += 2;
    }

    drop(moe_mixed);
    drop(gm);

    if exhaustive {
        let d_prod = 5120usize;
        let ff_prod = 256usize;
        let ne_prod = 4usize;
        let nb_xp = d_prod / QK_K;
        let nb_ffp = ff_prod / QK_K;
        let g_rbp = GgmlType::IQ2_XXS.nbytes(d_prod).unwrap();
        let u_rbp = GgmlType::IQ2_XS.nbytes(d_prod).unwrap();
        let d_rbp = GgmlType::IQ1_M.nbytes(ff_prod).unwrap();

        let mut gp_all = Vec::with_capacity(ne_prod * ff_prod * g_rbp);
        let mut up_all = Vec::with_capacity(ne_prod * ff_prod * u_rbp);
        let mut dp_all = Vec::with_capacity(ne_prod * d_prod * d_rbp);
        for _ in 0..ne_prod * ff_prod {
            gp_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_xp, &mut rng));
            up_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_xp, &mut rng));
        }
        for _ in 0..ne_prod * d_prod {
            dp_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_ffp, &mut rng));
        }

        let wp = MoeRawWeights {
            d: d_prod,
            ff: ff_prod,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &gp_all,
            up_ty: GgmlType::IQ2_XS,
            up_all: &up_all,
            down_ty: GgmlType::IQ1_M,
            down_all: &dp_all,
            clamp: 7.0,
        };
        let guard_p = TempFileGuard::new("dsv41_w5_down168", seed, "gguf");
        write_single_layer_moe_gguf(&guard_p, scenario, seed, ne_prod, &wp)?;
        let mut cfg_p = dummy_dsv41_engram_cfg(&mut rng);
        cfg_p.block_count = 1;
        cfg_p.n_embd = d_prod;
        cfg_p.n_ff_exp = ff_prod;
        cfg_p.n_expert = ne_prod;
        cfg_p.n_expert_used = 4;
        cfg_p.swiglu_clamp_exp = vec![7.0];
        cfg_p.swiglu_clamp_shexp = vec![7.0];

        let gm_p = GgufModel::open(guard_p.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 300, "open 5120 gguf", e.to_string())
        })?;
        let mut moe_p = CpuMoeExperts::from_gguf(&gm_p, &cfg_p, 8).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 300, "from_gguf 5120", e.to_string())
        })?;
        moe_p.set_use_r4(true);
        let eb_p = moe_p.r4_expert_bytes(0).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 300, "r4_expert_bytes 5120", "None".to_string())
        })?;
        let cap_p = eb_p * 2;
        moe_p.set_r4_evict_policy(16_000, 200);
        moe_p.set_r4_limits_mode_ext(cap_p, 1, 8, true, false);

        let pool12 = Dsv41CpuPool::new(12);
        let (pw_p, _) = moe_p.prewarm_r4_from_profile(
            &[100, 0, 80, 0],
            &[false; 4],
            cap_p,
            4_000,
            0,
            &pool12,
        );
        check_invariant(
            SUITE,
            scenario,
            seed,
            301,
            pw_p == 2 && moe_p.r4_repacked_experts() == 2,
            "5120-wide 12-worker test prewarms exact (0,2) leaving (1,3) raw",
            || format!("pw_p={pw_p} repacked={}", moe_p.r4_repacked_experts()),
        )?;

        for &nt in &[1usize, 4] {
            let cur_p: Vec<f32> = (0..nt * d_prod).map(|_| rng.signed_f32(1.2)).collect();
            let jobs_p: Vec<(usize, Vec<(usize, f32)>)> = if nt == 1 {
                vec![
                    (0, vec![(0, 0.30)]),
                    (1, vec![(0, 0.25)]),
                    (2, vec![(0, 0.20)]),
                    (3, vec![(0, 0.25)]),
                ]
            } else {
                vec![
                    (0, vec![(0, 0.30), (2, 0.22)]),
                    (1, vec![(0, 0.25), (1, 0.40), (3, 0.18)]),
                    (2, vec![(1, 0.35)]),
                    (3, vec![(2, 0.28), (3, 0.32)]),
                ]
            };
            let oracle_p = oracle_eval_moe_jobs_scalar(&wp, &cur_p, nt, &jobs_p);
            let mut out_fg = vec![0.0f32; nt * d_prod];
            let mut out_bg = vec![0.0f32; nt * d_prod];
            moe_p.eval_cpu_jobs(0, &cur_p, nt, &jobs_p, 7.0, &mut out_fg, &pool12);
            moe_p.eval_cpu_jobs_bg_sync(0, &cur_p, nt, &jobs_p, 7.0, &mut out_bg, &pool12);
            for i in 0..out_fg.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    310 + nt as u64,
                    out_fg[i].to_bits() == out_bg[i].to_bits(),
                    "5120-wide 12-worker 168-chunk DownRowPlan matches fg == bg_sync bit-exact under mixed raw+R4 stage1_order",
                    || format!("nt={nt} i={i} fg={} bg={}", out_fg[i], out_bg[i]),
                )?;
            }
            if nt == 1 {
                let mut out_m1 = vec![0.0f32; d_prod];
                moe_p.eval_cpu_jobs_m1_fused_fg(0, &cur_p, &jobs_p, 7.0, &mut out_m1, &pool12);
                for i in 0..d_prod {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        315,
                        out_m1[i].to_bits() == out_fg[i].to_bits(),
                        "5120-wide 12-worker m1_fused_fg matches eval_cpu_jobs bit-exact",
                        || format!("i={i} m1={} fg={}", out_m1[i], out_fg[i]),
                    )?;
                }
            }
            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                320 + nt as u64,
                &format!("5120-wide 12-worker nt={nt} matches scalar oracle across all 168 chunks"),
                &wp,
                &cur_p,
                nt,
                &jobs_p,
                &out_fg,
                &oracle_p,
                5e-4,
                5e-4,
            )?;
            checks += 2;
        }
        drop(moe_p);
        drop(gm_p);
    }

    Ok(checks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dsv41Mt2RowKernel {
    SplitK,
    Mt1Row,
    Mt2Rows,
    M1Only,
}

fn oracle_dsv41_target_q5k_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if m == 1 {
        (Dsv41Mt2RowKernel::M1Only, ((n_out + 7) / 8) as u32)
    } else if n_out <= 2048 {
        (Dsv41Mt2RowKernel::SplitK, n_out as u32)
    } else if (2..=5).contains(&m) {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn oracle_dsv41_q8_soa_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if m == 1 {
        (Dsv41Mt2RowKernel::M1Only, ((n_out + 7) / 8) as u32)
    } else if (2..=5).contains(&m) && n_out >= 2048 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn oracle_dsv41_grouped_q5k_dispatch(
    sub_m: usize,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if sub_m == 1 {
        (
            Dsv41Mt2RowKernel::M1Only,
            ((ng * ((out_g + 1) / 2) + 3) / 4) as u32,
        )
    } else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((total + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((total + 3) / 4) as u32)
    }
}

fn oracle_dspark_q5k_dispatch(m: usize, n_out: usize) -> (Dsv41Mt2RowKernel, u32) {
    if (2..=5).contains(&m) && n_out >= 2048 {
        (Dsv41Mt2RowKernel::Mt2Rows, ((n_out + 7) / 8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, ((n_out + 3) / 4) as u32)
    }
}

fn parse_const_u64_from_src(src: &str, const_name: &str) -> Option<u64> {
    let pat = format!("const {const_name}: u64 = ");
    let pos = src.find(&pat)?;
    let tail = &src[pos + pat.len()..];
    let end = tail.find(';')?;
    let digits: String = tail[..end].chars().filter(|&c| c != '_').collect();
    digits.trim().parse::<u64>().ok()
}

fn make_extreme_q8k_block(mode: usize, d: f32) -> BlockQ8K {
    let mut blk = BlockQ8K::default();
    blk.d = d;
    for i in 0..QK_K {
        let v: i8 = match mode % 4 {
            0 => 127,
            1 => -128,
            2 => if (i & 1) == 0 { 127 } else { -128 },
            _ => if (i & 3) < 2 { 127 } else { -127 },
        };
        blk.qs[i] = v;
    }
    for j in 0..(QK_K / 16) {
        let mut s = 0i16;
        for l in 0..16 {
            s += blk.qs[j * 16 + l] as i16;
        }
        blk.bsums[j] = s;
    }
    blk
}

fn run_dsv41_w6_dspark_lut4_and_2row_dispatch_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w6_dspark_lut4_direct2bit_m5_and_2row_dispatch_diff";
    let mut rng = SimRng::new(seed ^ 0xD546_C402);
    let mut checks = 0u64;

    if exhaustive {
        let dspark_src = include_str!("../../ti-dsv41/src/dspark.rs");
        let decode_src = include_str!("../../ti-dsv41/src/runtime/decode.rs");
        let init_src = include_str!("../../ti-dsv41/src/runtime/init.rs");
        let mod_src = include_str!("../../ti-dsv41/src/runtime/mod.rs");
        let cu_src = include_str!("../../ti-dsv41/kernels/dsv41_sm75.cu");

        let parsed_budget = parse_const_u64_from_src(dspark_src, "DSPARK_PRELOAD_SYNC_BUDGET_MS");
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            parsed_budget == Some(8_750)
                && parsed_budget.unwrap_or(u64::MAX) < 9_000,
            "DSPARK_PRELOAD_SYNC_BUDGET_MS equals exact 8750 ms (< 9000 ms startup gate)",
            || format!("parsed_budget={parsed_budget:?}"),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            dspark_src.contains("static LANE_OFF_LUT4: Align64")
                && dspark_src.contains("fn eval_q2k_r4_row_mt_m2")
                && dspark_src.contains("fn eval_q2k_r4_row_mt_lut4")
                && dspark_src.contains("fn hsum1_ymm_i32")
                && dspark_src.contains("if M == 5 {")
                && dspark_src.contains("0x0302_0100u32 as i32")
                && dspark_src.contains("_mm512_ternarylogic_epi32::<0xEA>")
                && dspark_src.contains("else if (2..=5).contains(&m) && n >= 2048")
                && dspark_src.contains("if (2..=5).contains(&m) && n >= 2048")
                && dspark_src.contains("gemv_q8_0_soa_q8_1_mt_2rows")
                && dspark_src.contains("gemv_q5_k_q8_1_mt_2rows"),
            "dspark.rs contains AVX-512 LUT4, direct-2bit M=1/2, fast M==5, and M=2..5 2-row dispatch paths",
            || "missing Wave-6 dspark.rs kernel or dispatch markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            decode_src.contains("else if (2..=5).contains(&m) {\n                    (&self.kernels.gemv_q5_k_q8_1_mt_2rows, div_ceil(w.n_out, 8))")
                && decode_src.contains("if (2..=5).contains(&m) && w.n_out >= 2048 {\n                        (&self.kernels.gemv_q8_0_soa_q8_1_mt_2rows, div_ceil(w.n_out, 8))")
                && decode_src.contains("else if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {\n                    self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch(\n                        (div_ceil(ng * out_g, 8), 1, 1),")
                && init_src.contains("m.function(\"k_gemv_q5_k_q8_1_mt_2rows\")?")
                && init_src.contains("m.function(\"k_gemv_q8_0_soa_q8_1_mt_2rows\")?")
                && init_src.contains("m.function(\"k_grouped_gemv_q5_k_q8_1_mt_2rows\")?")
                && mod_src.contains("gemv_q5_k_q8_1_mt_2rows: CudaFunction,")
                && mod_src.contains("gemv_q8_0_soa_q8_1_mt_2rows: CudaFunction,")
                && mod_src.contains("grouped_gemv_q5_k_q8_1_mt_2rows: CudaFunction,")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_gemv_q5_k_q8_1_mt_2rows(")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_gemv_q8_0_soa_q8_1_mt_2rows(")
                && cu_src.contains("__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q5_k_q8_1_mt_2rows("),
            "target DSv4.1 runtime and dsv41_sm75.cu pin all 3 M=2..5 2-row kernels with __launch_bounds__(128, 4)",
            || "missing Wave-6 target 2-row kernel or launch_bounds contract".to_string(),
        )?;
        checks += 3;
    }

    {
        let mut lut4_algebra_ok = true;
        for sc in 0u32..16 {
            let word = sc.wrapping_mul(0x0302_0100u32);
            let bytes = word.to_le_bytes();
            for q in 0u32..4 {
                if bytes[q as usize] as u32 != q * sc {
                    lut4_algebra_ok = false;
                }
            }
        }
        let mut ternlog_ok = true;
        for a in 0u8..2 {
            for b in 0u8..2 {
                for c in 0u8..2 {
                    let bit_idx = (a << 2) | (b << 1) | c;
                    let got = (0xEAu8 >> bit_idx) & 1;
                    let exp = (a & b) | c;
                    if got != exp {
                        ternlog_ok = false;
                    }
                }
            }
        }
        let max_direct2b_dp = 4i32 * 3 * 128;
        let max_lut4_lane = 4i32 * (3 * 15) * 128;
        let max_lut4_sum = max_lut4_lane * 4;
        let non_sat_ok = max_direct2b_dp <= i16::MAX as i32
            && -max_direct2b_dp >= i16::MIN as i32
            && max_lut4_sum < i32::MAX / 256;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            lut4_algebra_ok && ternlog_ok && non_sat_ok,
            "AVX-512 LUT4 byte-mul, vpternlogd 0xEA=(a&b)|c, and direct-2bit i16 non-saturation bounds hold exactly",
            || format!("lut4={lut4_algebra_ok} ternlog={ternlog_ok} nonsat={non_sat_ok}"),
        )?;
        checks += 1;
    }

    let nb_list: &[usize] = if exhaustive {
        &[1, 2, 5, 6]
    } else if is_heavy {
        &[1, 5]
    } else {
        &[2]
    };
    let nrows_list: &[usize] = if exhaustive {
        &[1, 2, 3, 4, 5, 7, 9, 13]
    } else if is_heavy {
        &[3, 5, 13]
    } else {
        &[5]
    };

    for &nb in nb_list {
        let k = nb * QK_K;
        let mut ys = vec![vec![BlockQ8K::default(); nb]; 8];
        for t in 0..8 {
            let x: Vec<f32> = (0..k).map(|_| rng.signed_f32(2.3)).collect();
            quantize_row_q8_k(&x, &mut ys[t]);
        }

        for &nrows in nrows_list {
            let row_bytes = nb * BLOCK_Q2_K_BYTES;
            let raw = make_random_q2_k_bytes(nrows, nb, &mut rng);
            let r4 = repack_q2_k_r4_safe(&raw, nrows, nb);
            let mut f64_ref = vec![0.0f64; 8 * nrows];
            for r in 0..nrows {
                let w_f64 =
                    independent_dequant_q2_k_f64(&raw[r * row_bytes..(r + 1) * row_bytes], nb);
                for t in 0..8 {
                    f64_ref[t * nrows + r] = dot_f64_with_q8k(&w_f64, &ys[t]);
                }
            }

            let mut out_m1_t4 = vec![0.0f32; nrows];
            matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &ys[4], 1, &mut out_m1_t4, nrows);
            let mut out_m5_saved = vec![0.0f32; nrows];

            for m in 1usize..=8 {
                let mut y_packed = vec![BlockQ8K::default(); nb * m];
                for i in 0..nb {
                    for t in 0..m {
                        y_packed[i * m + t] = ys[t][i];
                    }
                }
                let y_refs: Vec<&[BlockQ8K]> = ys[..m].iter().map(|v| v.as_slice()).collect();
                let mut out_r4 = vec![0.0f32; m * nrows];
                let mut out_sc = vec![0.0f32; m * nrows];
                matmul_q2_k_r4_packed_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_r4, nrows);
                matmul_q2_k_r4_scalar_safe(&r4, nb, 0, nrows, &y_packed, m, &mut out_sc, nrows);

                for r in 0..nrows {
                    let mut raw_sc = [0.0f32; 8];
                    dot_q2_k_q8_k_mt_scalar(
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &y_refs,
                        &mut raw_sc[..m],
                    );
                    for t in 0..m {
                        let idx = t * nrows + r;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 (M=1,2 direct2b / M=3..8 LUT4 / M=5 fast) vs R4 scalar",
                            out_r4[idx] as f64,
                            out_sc[idx] as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 vs raw Q2_K scalar",
                            out_r4[idx] as f64,
                            raw_sc[t] as f64,
                            1e-4,
                            1e-4,
                        )?;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            ((nb << 14) | (nrows << 10) | (m << 6) | idx) as u64,
                            "Wave-6 Q2_K_R4 AVX-512 vs independent f64 oracle",
                            out_r4[idx] as f64,
                            f64_ref[idx],
                            1e-3,
                            1e-4,
                        )?;
                    }
                }

                if m == 5 {
                    for r in 0..nrows {
                        let v5 = out_r4[4 * nrows + r];
                        out_m5_saved[r] = v5;
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            2000 + r as u64,
                            "fast M==5 hsum1_ymm_i32 token-4 matches direct-2bit M==1 path",
                            v5 as f64,
                            out_m1_t4[r] as f64,
                            1e-4,
                            1e-5,
                        )?;
                    }
                } else if m == 6 {
                    for r in 0..nrows {
                        let v6 = out_r4[4 * nrows + r];
                        check_close_f64(
                            SUITE,
                            scenario,
                            seed,
                            2100 + r as u64,
                            "fast M==5 token-4 matches M==6 SIMD sum_hi token-4",
                            out_m5_saved[r] as f64,
                            v6 as f64,
                            1e-5,
                            1e-5,
                        )?;
                    }
                }

                if nrows >= 5 {
                    let r0 = 1usize;
                    let r1 = nrows - 1;
                    let sub_len = r1 - r0;
                    let stride = sub_len + 3;
                    let sentinel = f32::from_bits(0xDEAD_BEEFu32);
                    let mut out_sub = vec![sentinel; m * stride];
                    matmul_q2_k_r4_packed_safe(&r4, nb, r0, r1, &y_packed, m, &mut out_sub, stride);
                    for t in 0..m {
                        for lr in 0..sub_len {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                3000 + ((m << 8) | (t << 4) | lr) as u64,
                                out_sub[t * stride + lr].to_bits()
                                    == out_r4[t * nrows + (r0 + lr)].to_bits(),
                                "Q2_K_R4 unaligned [r0..r1) subrange matches full matmul bit-exact across M=1..=8",
                                || format!("M={m} r0={r0} r1={r1} t={t} lr={lr}"),
                            )?;
                        }
                        for pad in sub_len..stride {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                3500 + ((m << 8) | (t << 4) | pad) as u64,
                                out_sub[t * stride + pad].to_bits() == sentinel.to_bits(),
                                "Q2_K_R4 store_group4 preserves out_stride padding sentinels with zero OOB writes",
                                || format!("M={m} t={t} pad={pad}"),
                            )?;
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    {
        let nb_ext = 2usize;
        let nrows_ext = 6usize;
        let row_bytes = nb_ext * BLOCK_Q2_K_BYTES;
        let mut raw_ext = vec![0u8; nrows_ext * row_bytes];
        let q_pats: [u8; 4] = [0xFF, 0x00, 0xAA, 0x55];
        for r in 0..nrows_ext {
            for b in 0..nb_ext {
                let blk = &mut raw_ext[r * row_bytes + b * BLOCK_Q2_K_BYTES
                    ..r * row_bytes + (b + 1) * BLOCK_Q2_K_BYTES];
                blk[0..16].fill(if (r & 1) == 0 { 0xFF } else { 0xF0 | ((r as u8) & 0x0F) });
                blk[16..80].fill(q_pats[(r + b) % 4]);
                blk[80..82].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
                blk[82..84].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
            }
        }
        let r4_ext = repack_q2_k_r4_safe(&raw_ext, nrows_ext, nb_ext);
        let ys_ext: Vec<Vec<BlockQ8K>> = (0..8)
            .map(|t| {
                (0..nb_ext)
                    .map(|b| make_extreme_q8k_block(t + b, if (t & 1) == 0 { 0.04 } else { -0.03 }))
                    .collect()
            })
            .collect();
        for m in 1usize..=8 {
            let mut y_packed = vec![BlockQ8K::default(); nb_ext * m];
            for i in 0..nb_ext {
                for t in 0..m {
                    y_packed[i * m + t] = ys_ext[t][i];
                }
            }
            let mut out_r4 = vec![0.0f32; m * nrows_ext];
            let mut out_sc = vec![0.0f32; m * nrows_ext];
            matmul_q2_k_r4_packed_safe(&r4_ext, nb_ext, 0, nrows_ext, &y_packed, m, &mut out_r4, nrows_ext);
            matmul_q2_k_r4_scalar_safe(&r4_ext, nb_ext, 0, nrows_ext, &y_packed, m, &mut out_sc, nrows_ext);
            for t in 0..m {
                for r in 0..nrows_ext {
                    let idx = t * nrows_ext + r;
                    let w_f64 = independent_dequant_q2_k_f64(
                        &raw_ext[r * row_bytes..(r + 1) * row_bytes],
                        nb_ext,
                    );
                    let f64_exp = dot_f64_with_q8k(&w_f64, &ys_ext[t]);
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        4000 + ((m << 8) | idx) as u64,
                        "extreme max-scale/max-q2/+-128 Q8K stress test has zero i16/u8 saturation across M=1..=8",
                        out_r4[idx] as f64,
                        out_sc[idx] as f64,
                        1e-4,
                        1e-4,
                    )?;
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        4500 + ((m << 8) | idx) as u64,
                        "extreme Q2_K_R4 stress test matches f64 oracle",
                        out_r4[idx] as f64,
                        f64_exp,
                        1e-3,
                        1e-4,
                    )?;
                }
            }
        }
        checks += 2;
    }

    if is_heavy {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 8usize;
        let nb_d = d / QK_K;
        let nb_ff = ff / QK_K;
        let gate_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
        let up_all = make_random_q2_k_bytes(n_exp * ff, nb_d, &mut rng);
        let down_all = make_random_q2_k_bytes(n_exp * d, nb_ff, &mut rng);
        let pool = Dsv41CpuPool::new(4);
        let q2k_w = MoeRawWeights {
            d,
            ff,
            gate_ty: GgmlType::Q2_K,
            gate_all: &gate_all,
            up_ty: GgmlType::Q2_K,
            up_all: &up_all,
            down_ty: GgmlType::Q2_K,
            down_all: &down_all,
            clamp: 10.0,
        };

        let host_cur_b5: Vec<f32> = (0..5 * d).map(|_| rng.signed_f32(1.1)).collect();
        let host_ids_b5: Vec<u32> = vec![
            0, 1, 2,
            0, 1, 3,
            0, 4, 5,
            0, 4, 6,
            0, 7, 1,
        ];
        let host_wts_b5: Vec<f32> = vec![
            0.5, 0.3, 0.2,
            0.4, 0.4, 0.2,
            0.6, 0.25, 0.15,
            0.45, 0.35, 0.2,
            0.5, 0.3, 0.2,
        ];
        let (uniq5, out_raw5, out_r45) = eval_dspark_q2_k_layer_raw_and_r4(
            d, ff, n_exp, 5, 3, 10.0,
            &gate_all, &up_all, &down_all,
            &host_cur_b5, &host_ids_b5, &host_wts_b5,
            &pool,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5000, "dspark mixed M=1,2,3,5 layer", e))?;
        let mut jobs5: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        for eid in 0..n_exp {
            let mut pairs = Vec::new();
            for t in 0..5usize {
                for k in 0..3usize {
                    if host_ids_b5[t * 3 + k] as usize == eid {
                        pairs.push((t, host_wts_b5[t * 3 + k]));
                    }
                }
            }
            if !pairs.is_empty() {
                jobs5.push((eid, pairs));
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            5000,
            uniq5 == 8 && out_raw5.len() == 5 * d && out_r45.len() == 5 * d,
            "mixed DSpark MoE batch covers g.m in {1 (tok 0..4), 2, 3, 5} simultaneously",
            || format!("uniq5={uniq5}"),
        )?;
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            5001,
            "DSpark Q2_K_R4 mixed g.m={1,2,3,5} with M=1 q8_packed_x skip & MaybeUninit acc_u vs raw",
            &q2k_w,
            &host_cur_b5,
            5,
            &jobs5,
            &out_r45,
            &out_raw5,
            1e-4,
            1e-4,
        )?;
        checks += 2;
    }

    const M_GRID: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 16];
    const N_GRID: [usize; 19] = [
        1, 2, 7, 8, 9, 512, 1024, 1536, 2047, 2048, 2049, 2560, 3072, 4096, 5120, 7168, 16384,
        32768, 129280,
    ];
    for &m in &M_GRID {
        for &n in &N_GRID {
            let (tq5_k, tq5_g) = oracle_dsv41_target_q5k_dispatch(m, n);
            let (q8_k, q8_g) = oracle_dsv41_q8_soa_dispatch(m, n);
            let (dq5_k, dq5_g) = oracle_dspark_q5k_dispatch(m, n);

            let m1_safe = m != 1
                || (tq5_k != Dsv41Mt2RowKernel::Mt2Rows
                    && q8_k != Dsv41Mt2RowKernel::Mt2Rows
                    && dq5_k != Dsv41Mt2RowKernel::Mt2Rows);
            let m_gt5_safe = m <= 5
                || (tq5_k != Dsv41Mt2RowKernel::Mt2Rows
                    && q8_k != Dsv41Mt2RowKernel::Mt2Rows
                    && dq5_k != Dsv41Mt2RowKernel::Mt2Rows);
            let tq5_bound = if m >= 2 {
                if n <= 2048 {
                    tq5_k == Dsv41Mt2RowKernel::SplitK && tq5_g == n as u32
                } else if m <= 5 {
                    tq5_k == Dsv41Mt2RowKernel::Mt2Rows && tq5_g == ((n + 7) / 8) as u32
                } else {
                    tq5_k == Dsv41Mt2RowKernel::Mt1Row && tq5_g == ((n + 3) / 4) as u32
                }
            } else {
                true
            };
            let q8_bound = if m >= 2 {
                if m <= 5 && n >= 2048 {
                    q8_k == Dsv41Mt2RowKernel::Mt2Rows && q8_g == ((n + 7) / 8) as u32
                } else {
                    q8_k == Dsv41Mt2RowKernel::Mt1Row && q8_g == ((n + 3) / 4) as u32
                }
            } else {
                true
            };
            let dq5_bound = if (2..=5).contains(&m) && n >= 2048 {
                dq5_k == Dsv41Mt2RowKernel::Mt2Rows && dq5_g == ((n + 7) / 8) as u32
            } else {
                dq5_k == Dsv41Mt2RowKernel::Mt1Row && dq5_g == ((n + 3) / 4) as u32
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                6000 + ((m << 8) ^ (n & 0xFF)) as u64,
                m1_safe && m_gt5_safe && tq5_bound && q8_bound && dq5_bound,
                "DSv4.1 target & DSpark M=2..5 2-row GPU GEMV dispatch thresholds exact",
                || {
                    format!(
                        "m={m} n={n} tq5=({tq5_k:?},{tq5_g}) q8=({q8_k:?},{q8_g}) dq5=({dq5_k:?},{dq5_g})"
                    )
                },
            )?;
        }
    }

    for &n in &[1usize, 2, 7, 8, 9, 2047, 2048, 2049, 5120] {
        let grid_x = (n + 7) / 8;
        let mut seen = vec![0u8; n];
        for bx in 0..grid_x {
            for warp in 0..4usize {
                let n0 = (bx * 4 + warp) * 2;
                if n0 >= n {
                    continue;
                }
                seen[n0] += 1;
                if n0 + 1 < n {
                    seen[n0 + 1] += 1;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            6500 + n as u64,
            seen.iter().all(|&c| c == 1),
            "k_gemv_*_mt_2rows grid=(div_ceil(N,8)) covers every row 0..N exactly once including odd N",
            || format!("n={n} grid_x={grid_x}"),
        )?;
    }

    for &sub_m in &M_GRID {
        for &(ng, out_g) in &[(1usize, 1usize), (4, 3), (8, 64), (16, 128), (128, 128), (32, 127), (64, 256)] {
            let (gk, gg) = oracle_dsv41_grouped_q5k_dispatch(sub_m, ng, out_g);
            let total = ng * out_g;
            let odd_blocked = (out_g & 1) == 0 || gk != Dsv41Mt2RowKernel::Mt2Rows;
            let even_2row_ok = if (2..=5).contains(&sub_m) && (out_g & 1) == 0 {
                gk == Dsv41Mt2RowKernel::Mt2Rows && gg == ((total + 7) / 8) as u32
            } else {
                gk != Dsv41Mt2RowKernel::Mt2Rows
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                7000 + ((sub_m << 8) | out_g) as u64,
                odd_blocked && even_2row_ok,
                "grouped_gemv_q5_k_q8_1_mt_2rows requires sub_m in 2..=5 and even out_g",
                || format!("sub_m={sub_m} ng={ng} out_g={out_g} got=({gk:?},{gg})"),
            )?;
            if gk == Dsv41Mt2RowKernel::Mt2Rows && total <= 4096 {
                let mut seen = vec![0u8; total];
                let mut same_group_ok = true;
                for bx in 0..(gg as usize) {
                    for warp in 0..4usize {
                        let out0 = (bx * 4 + warp) * 2;
                        if out0 >= total {
                            continue;
                        }
                        if out0 + 1 >= total || (out0 / out_g) != ((out0 + 1) / out_g) {
                            same_group_ok = false;
                        } else {
                            seen[out0] += 1;
                            seen[out0 + 1] += 1;
                        }
                    }
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    7500 + ((ng << 8) | out_g) as u64,
                    same_group_ok && seen.iter().all(|&c| c == 1),
                    "grouped_gemv_q5_k_q8_1_mt_2rows never straddles group boundary and bijects 0..ng*out_g",
                    || format!("ng={ng} out_g={out_g} same_group={same_group_ok}"),
                )?;
            }
        }
    }
    checks += 3;

    Ok(checks)
}

fn make_extreme_iq_q8k_block(mode: usize, d: f32) -> BlockQ8K {
    let mut blk = BlockQ8K::default();
    blk.d = d;
    for i in 0..QK_K {
        let v: i8 = match mode % 4 {
            0 => 127,
            1 => -127,
            2 => if (i & 1) == 0 { 127 } else { -127 },
            _ => if (i & 3) < 2 { 127 } else { -127 },
        };
        blk.qs[i] = v;
    }
    for j in 0..(QK_K / 16) {
        let mut s = 0i16;
        for l in 0..16 {
            s += blk.qs[j * 16 + l] as i16;
        }
        blk.bsums[j] = s;
    }
    blk
}

fn make_extreme_iq_mat(
    ty: GgmlType,
    nrows: usize,
    nb: usize,
    rng: &mut SimRng,
) -> (Vec<u8>, usize) {
    let bsz = match ty {
        GgmlType::IQ2_XXS => 66,
        GgmlType::IQ2_XS => 74,
        GgmlType::IQ2_S => 82,
        GgmlType::IQ3_XXS => 98,
        GgmlType::IQ1_M => 56,
        _ => unreachable!(),
    };
    let rb = nb * bsz;
    let mut mat = vec![0u8; nrows * rb];
    let scales: [f32; 6] = [0.5, -0.5, 1.5, -1.25, 0.0625, 0.0];
    let byte_pats: [u8; 5] = [0xFF, 0x00, 0xAA, 0x55, 0xF0];
    for r in 0..nrows {
        for i in 0..nb {
            let blk = &mut mat[r * rb + i * bsz..r * rb + (i + 1) * bsz];
            let mode = (r + i) % 6;
            let d16 = f32_to_f16(scales[(r * 3 + i) % scales.len()]);
            match ty {
                GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS => {
                    blk[0..2].copy_from_slice(&d16.to_le_bytes());
                    if mode < byte_pats.len() {
                        blk[2..].fill(byte_pats[mode]);
                    } else {
                        for b in &mut blk[2..] {
                            *b = if rng.chance(1, 2) { 0xFF } else { rng.next_u8() };
                        }
                    }
                }
                GgmlType::IQ1_M => {
                    if mode < byte_pats.len() {
                        blk[0..48].fill(byte_pats[mode]);
                    } else {
                        for b in &mut blk[0..48] {
                            *b = if rng.chance(1, 2) { 0xFF } else { rng.next_u8() };
                        }
                    }
                    let lo12_base: u16 = match mode {
                        0 => 0x0FFF,
                        1 => 0x0000,
                        2 => 0x0AAA,
                        3 => 0x0555,
                        4 => 0x0777,
                        _ => (rng.next_u32() as u16) & 0x0FFF,
                    };
                    let sc0 = lo12_base | ((d16 & 0x000F) << 12);
                    let sc1 = lo12_base | ((d16 & 0x00F0) << 8);
                    let sc2 = lo12_base | ((d16 & 0x0F00) << 4);
                    let sc3 = lo12_base | (d16 & 0xF000);
                    blk[48..50].copy_from_slice(&sc0.to_le_bytes());
                    blk[50..52].copy_from_slice(&sc1.to_le_bytes());
                    blk[52..54].copy_from_slice(&sc2.to_le_bytes());
                    blk[54..56].copy_from_slice(&sc3.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
    }
    (mat, rb)
}

fn verify_w7_prefetch_bounds(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    row_start: usize,
    row_end: usize,
    nb: usize,
    blk_bytes: usize,
) -> Result<(usize, usize, usize, usize), SimFailure> {
    let row_bytes = nb * blk_bytes;
    let total_bytes = row_end * row_bytes;
    let mut raw_pf_hits = 0usize;
    let mut raw_pf_total = 0usize;

    let mut r = row_start;
    while r + 3 < row_end {
        for i in 0..nb {
            raw_pf_total += 1;
            if i + 4 < nb {
                let off = (i + 4) * blk_bytes;
                for dr in 0..4 {
                    let addr = (r + dr) * row_bytes + off;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "4-row m1_2rows intra-row prefetch stays strictly in-bounds",
                        || format!("r={r} dr={dr} i={i} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
                raw_pf_hits += 1;
            } else if r + 7 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let off = ni * blk_bytes;
                    for dr in 0..4 {
                        let addr = (r + 4 + dr) * row_bytes + off;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            addr + blk_bytes <= total_bytes,
                            "4-row m1_2rows cross-row prefetch stays strictly in-bounds",
                            || format!("r={r} dr={dr} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                        )?;
                    }
                    raw_pf_hits += 1;
                }
            }
        }
        r += 4;
    }

    let mut r2 = row_start;
    while r2 + 1 < row_end {
        for i in 0..nb {
            if i + 4 < nb {
                let off = (i + 4) * blk_bytes;
                for dr in 0..2 {
                    let addr = (r2 + dr) * row_bytes + off;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "2-row raw_mt/packed_impl intra-row prefetch stays strictly in-bounds",
                        || format!("r2={r2} dr={dr} i={i} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
            } else if r2 + 3 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let off = ni * blk_bytes;
                    for dr in 0..2 {
                        let addr = (r2 + 2 + dr) * row_bytes + off;
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            addr + blk_bytes <= total_bytes,
                            "2-row raw_mt/packed_impl cross-row prefetch stays strictly in-bounds",
                            || format!("r2={r2} dr={dr} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                        )?;
                    }
                }
            }
        }
        r2 += 2;
    }

    for r1 in row_start..row_end {
        for i in 0..nb {
            if i + 4 < nb {
                let addr = r1 * row_bytes + (i + 4) * blk_bytes;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    addr + blk_bytes <= total_bytes,
                    "1-row raw_mt intra-row prefetch stays strictly in-bounds",
                    || format!("r1={r1} i={i} nb={nb} addr={addr} total={total_bytes}"),
                )?;
            } else if r1 + 1 < row_end {
                let ni = i + 4 - nb;
                if ni < nb {
                    let addr = (r1 + 1) * row_bytes + ni * blk_bytes;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        addr + blk_bytes <= total_bytes,
                        "1-row raw_mt cross-row prefetch stays strictly in-bounds",
                        || format!("r1={r1} i={i} ni={ni} nb={nb} addr={addr} total={total_bytes}"),
                    )?;
                }
            }
        }
    }

    let rg_start = row_start / 4;
    let rg_end = row_end.div_ceil(4);
    let total_blks = rg_end * nb;
    let mut r4_pf_hits = 0usize;
    let mut r4_pf_total = 0usize;
    for rg in rg_start..rg_end {
        for i in 0..nb {
            r4_pf_total += 1;
            let blk_idx = rg * nb + i;
            if blk_idx + 3 < total_blks {
                let target_blk = blk_idx + 3;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    target_blk < total_blks,
                    "R4 cross-rg prefetch blk_idx + 3 stays strictly < rg_end * nb",
                    || format!("rg={rg} i={i} nb={nb} target={target_blk} total={total_blks}"),
                )?;
                for &r4_sz in &[232usize, 280, 312] {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        target_blk * r4_sz + 128 < total_blks * r4_sz,
                        "R4 cross-rg +0/+64/+128 byte prefetch offsets stay strictly inside allocated R4 matrix",
                        || format!("target={target_blk} r4_sz={r4_sz} total={total_blks}"),
                    )?;
                }
                r4_pf_hits += 1;
            }
        }
    }

    Ok((raw_pf_hits, raw_pf_total, r4_pf_hits, r4_pf_total))
}

fn oracle_dspark_grouped_q8_soa_dispatch(
    b: usize,
    is_q8_0_soa: bool,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if !is_q8_0_soa || b > 8 {
        (Dsv41Mt2RowKernel::M1Only, 0)
    } else if (2..=5).contains(&b) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, total.div_ceil(8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, total.div_ceil(4) as u32)
    }
}

fn oracle_dspark_grouped_q5k_woa_dispatch(
    b: usize,
    ng: usize,
    out_g: usize,
) -> (Dsv41Mt2RowKernel, u32) {
    let total = ng * out_g;
    if (2..=5).contains(&b) && (out_g & 1) == 0 {
        (Dsv41Mt2RowKernel::Mt2Rows, total.div_ceil(8) as u32)
    } else {
        (Dsv41Mt2RowKernel::Mt1Row, total.div_ceil(4) as u32)
    }
}

fn sim_grouped_gemv_q8_0_soa_mt_2rows(
    soa_w: &[u8],
    x_q8_qs: &[i8],
    x_q8_d: &[f32],
    m: usize,
    n_groups: usize,
    out_per_group: usize,
    in_per_group: usize,
    scenario: &'static str,
    seed: u64,
    tick: u64,
) -> Result<(Vec<f32>, Vec<f32>), SimFailure> {
    let total_out = n_groups * out_per_group;
    let nb = in_per_group >> 5;
    let n_blks_g = out_per_group * nb;
    let grp_bytes = n_blks_g * 34;
    let grid_x = total_out.div_ceil(8);
    let mut y_2row = vec![f32::from_bits(0xDEAD_BEEFu32); m * total_out];
    let mut y_1row = vec![f32::from_bits(0xDEAD_BEEFu32); m * total_out];
    let mut seen_out = vec![0u8; total_out];

    for bx in 0..grid_x {
        for warp in 0..4usize {
            let out0 = (bx * 4 + warp) * 2;
            if out0 >= total_out {
                continue;
            }
            let g = out0 / out_per_group;
            let row0 = out0 - g * out_per_group;
            let row1 = row0 + 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                row1 < out_per_group && g < n_groups,
                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows row pair never straddles group boundary",
                || format!("out0={out0} g={g} row0={row0} row1={row1} out_g={out_per_group}"),
            )?;
            let wg_off = g * grp_bytes;
            let d_base_off = wg_off + n_blks_g * 32;

            let mut half_seen = vec![0u8; nb * 2];
            let mut lane_acc0 = vec![vec![0.0f32; 32]; m];
            let mut lane_acc1 = vec![vec![0.0f32; 32]; m];
            for lane in 0..32usize {
                let b_off = lane >> 1;
                let half_b = lane & 1;
                let mut b = b_off;
                while b < nb {
                    half_seen[b * 2 + half_b] += 1;
                    let qs0_off = wg_off + (row0 * nb + b) * 32 + half_b * 16;
                    let qs1_off = wg_off + (row1 * nb + b) * 32 + half_b * 16;
                    let d0_off = d_base_off + (row0 * nb + b) * 2;
                    let d1_off = d_base_off + (row1 * nb + b) * 2;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        qs0_off + 16 <= wg_off + n_blks_g * 32
                            && qs1_off + 16 <= wg_off + n_blks_g * 32
                            && d0_off + 2 <= wg_off + grp_bytes
                            && d1_off + 2 <= wg_off + grp_bytes
                            && wg_off + grp_bytes <= soa_w.len(),
                        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows qs and d SoA offsets stay in-bounds",
                        || format!("g={g} row0={row0} row1={row1} b={b} half_b={half_b}"),
                    )?;
                    let dw0 = f16_to_f32(u16::from_le_bytes([soa_w[d0_off], soa_w[d0_off + 1]]));
                    let dw1 = f16_to_f32(u16::from_le_bytes([soa_w[d1_off], soa_w[d1_off + 1]]));
                    for tok in 0..m {
                        let blk_y = (tok * n_groups + g) * nb + b;
                        let dy = x_q8_d[blk_y];
                        let y_off = blk_y * 32 + half_b * 16;
                        let mut dp0 = 0i32;
                        let mut dp1 = 0i32;
                        for k in 0..16 {
                            let yv = x_q8_qs[y_off + k] as i32;
                            dp0 += (soa_w[qs0_off + k] as i8 as i32) * yv;
                            dp1 += (soa_w[qs1_off + k] as i8 as i32) * yv;
                        }
                        lane_acc0[tok][lane] = (dw0 * dy).mul_add(dp0 as f32, lane_acc0[tok][lane]);
                        lane_acc1[tok][lane] = (dw1 * dy).mul_add(dp1 as f32, lane_acc1[tok][lane]);
                    }
                    b += 16;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                half_seen.iter().all(|&c| c == 1),
                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows warp lanes cover every (b, half_b) exact once",
                || format!("nb={nb} half_seen={half_seen:?}"),
            )?;
            for tok in 0..m {
                let mut red0 = lane_acc0[tok].clone();
                let mut red1 = lane_acc1[tok].clone();
                for off in [16usize, 8, 4, 2, 1] {
                    for l in 0..off {
                        red0[l] += red0[l + off];
                        red1[l] += red1[l + off];
                    }
                }
                y_2row[tok * total_out + out0] = red0[0];
                y_2row[tok * total_out + out0 + 1] = red1[0];
            }
            seen_out[out0] += 1;
            seen_out[out0 + 1] += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        seen_out.iter().all(|&c| c == 1),
        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows bijects 0..ng*out_g exact once",
        || format!("ng={n_groups} out_g={out_per_group} grid_x={grid_x}"),
    )?;

    for out_idx in 0..total_out {
        let g = out_idx / out_per_group;
        let row = out_idx - g * out_per_group;
        let wg_off = g * grp_bytes;
        let d_base_off = wg_off + n_blks_g * 32;
        let mut lane_acc = vec![vec![0.0f32; 32]; m];
        for lane in 0..32usize {
            let b_off = lane >> 1;
            let half_b = lane & 1;
            let mut b = b_off;
            while b < nb {
                let qs_off = wg_off + (row * nb + b) * 32 + half_b * 16;
                let d_off = d_base_off + (row * nb + b) * 2;
                let dw = f16_to_f32(u16::from_le_bytes([soa_w[d_off], soa_w[d_off + 1]]));
                for tok in 0..m {
                    let blk_y = (tok * n_groups + g) * nb + b;
                    let dy = x_q8_d[blk_y];
                    let y_off = blk_y * 32 + half_b * 16;
                    let mut dp = 0i32;
                    for k in 0..16 {
                        dp += (soa_w[qs_off + k] as i8 as i32) * (x_q8_qs[y_off + k] as i32);
                    }
                    lane_acc[tok][lane] = (dw * dy).mul_add(dp as f32, lane_acc[tok][lane]);
                }
                b += 16;
            }
        }
        for tok in 0..m {
            let mut red = lane_acc[tok].clone();
            for off in [16usize, 8, 4, 2, 1] {
                for l in 0..off {
                    red[l] += red[l + off];
                }
            }
            y_1row[tok * total_out + out_idx] = red[0];
        }
    }

    Ok((y_2row, y_1row))
}

fn run_dsv41_w7_c3_cpu_iq_moe_and_2row_diff(
    seed: u64,
    exhaustive: bool,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w7_c3_cpu_iq_moe_and_2row_diff";
    let mut rng = SimRng::new(seed ^ 0xD547_C301);
    let mut checks = 0u64;

    if exhaustive {
        let cpu_iq_src = include_str!("../../ti-dsv41/src/cpu_iq.rs");
        let moe_src = include_str!("../../ti-dsv41/src/moe.rs");
        let dspark_src = include_str!("../../ti-dsv41/src/dspark.rs");
        let cu_src = include_str!("../../ti-dsv41/kernels/dsv41_sm75.cu");

        let m2_count = cpu_iq_src.matches("if M == 2 {").count();
        let ni_guard_count = cpu_iq_src.matches("if ni < nb {").count();
        let r4_total_blks_count = cpu_iq_src.matches("let total_blks = rg_end * nb;").count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            m2_count == 5
                && ni_guard_count == 20
                && r4_total_blks_count == 18
                && cpu_iq_src.contains("fence_row_ptr!(a0_1, blk1)"),
            "cpu_iq.rs pins M==2 2-row raw_mt across all 5 IQ types and cross-row/cross-rg prefetch across all 33 AVX-512 kernels",
            || format!("m2={m2_count} ni={ni_guard_count} r4={r4_total_blks_count}"),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            moe_src.contains("const DN_CHUNK: usize = 128;")
                && moe_src.contains("const DN_CHUNK_M1: usize = 128;")
                && moe_src.contains("MaybeUninit::<[[f32; DN_CHUNK]; 8]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; 8 * DN_CHUNK]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; 8 * CHUNK_GU]>::uninit()")
                && moe_src.contains("MaybeUninit::<[f32; DN_CHUNK_M1]>::uninit()")
                && moe_src.contains("_MM_HINT_T1"),
            "moe.rs pins DN_CHUNK=128, MaybeUninit Stage-1/Stage-2 buffers, and next-expert _MM_HINT_T1 prefetch",
            || "missing Wave-7 C3 moe.rs markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            cu_src.contains("__global__ void __launch_bounds__(128, 4) k_grouped_gemv_q8_0_soa_q8_1_mt_2rows(")
                && cu_src.contains("grouped_gemv_q8_0_soa_q8_1_mt_2rows_impl<5>")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q8_0_soa_q8_1_mt_2rows\")?")
                && dspark_src.contains("m.function(\"k_grouped_gemv_q5_k_q8_1_mt_2rows\")?")
                && dspark_src.contains("if (2..=5).contains(&b) && (out_g & 1) == 0")
                && dspark_src.contains("self.kernels.grouped_gemv_q8_0_soa_q8_1_mt_2rows.launch(")
                && dspark_src.contains("self.kernels.grouped_gemv_q5_k_q8_1_mt_2rows.launch("),
            "dsv41_sm75.cu and dspark.rs pin k_grouped_gemv_q8_0_soa_q8_1_mt_2rows and Q5_K 2-row wo_a dispatch (M=2..5, even out_g)",
            || "missing Wave-7 C3 grouped 2-row wo_a kernel or dispatch markers".to_string(),
        )?;
        checks += 3;
    }

    {
        if exhaustive {
            for &nb in &[1usize, 2, 3, 4, 5, 6, 9, 20] {
                for &bsz in &[56usize, 66, 74, 82, 98] {
                    for &r0 in &[0usize, 1, 2, 3, 4] {
                        for len in 1usize..=16 {
                            let _ = verify_w7_prefetch_bounds(
                                scenario,
                                seed,
                                10 + ((nb << 8) | len) as u64,
                                r0,
                                r0 + len,
                                nb,
                                bsz,
                            )?;
                        }
                    }
                }
            }
            let (raw_h6, raw_t6, r4_h6, r4_t6) =
                verify_w7_prefetch_bounds(scenario, seed, 20, 0, 128, 6, 56)?;
            let (raw_h20, raw_t20, r4_h20, r4_t20) =
                verify_w7_prefetch_bounds(scenario, seed, 21, 0, 64, 20, 66)?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                22,
                raw_t6 == 32 * 6
                    && raw_h6 == 31 * 6 + 2
                    && r4_t6 == 32 * 6
                    && r4_h6 == 32 * 6 - 3
                    && raw_t20 == 16 * 20
                    && raw_h20 == 15 * 20 + 16
                    && r4_t20 == 16 * 20
                    && r4_h20 == 16 * 20 - 3,
                "cross-row/cross-rg prefetch eliminates blind spots on nb=6 (down) and nb=20 (gate/up) while staying strictly in-bounds",
                || format!("nb6=({raw_h6}/{raw_t6},{r4_h6}/{r4_t6}) nb20=({raw_h20}/{raw_t20},{r4_h20}/{r4_t20})"),
            )?;
        } else {
            for k in 0..12u64 {
                let nb = [1usize, 2, 3, 4, 6, 9, 20][rng.next_usize(7)];
                let bsz = [56usize, 66, 74][rng.next_usize(3)];
                let r0 = rng.range_usize(0, 8);
                let len = rng.range_usize(1, 16);
                let _ = verify_w7_prefetch_bounds(scenario, seed, 10 + k, r0, r0 + len, nb, bsz)?;
            }
        }
        checks += 2;
    }

    {
        const IQ_ALL: [GgmlType; 5] = [
            GgmlType::IQ1_M,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
        ];
        const NB_PROD: [usize; 3] = [6, 9, 20];
        let iq_types: &[GgmlType] = if is_heavy {
            &IQ_ALL
        } else {
            let idx = (seed as usize) % IQ_ALL.len();
            &IQ_ALL[idx..idx + 1]
        };
        let nb_list: &[usize] = if exhaustive {
            &[1, 3, 6, 9, 20]
        } else if is_heavy {
            &NB_PROD
        } else {
            let idx = ((seed as usize) / IQ_ALL.len()) % NB_PROD.len();
            &NB_PROD[idx..idx + 1]
        };
        let nrows_list: &[usize] = if is_heavy {
            &[1, 2, 3, 4, 5, 7, 8, 9, 13]
        } else {
            const LIGHT_ROWS: [[usize; 2]; 3] = [[3, 6], [5, 8], [7, 4]];
            &LIGHT_ROWS[((seed as usize) / (IQ_ALL.len() * NB_PROD.len())) % 3]
        };

        for &nb in nb_list {
            let k_dim = nb * QK_K;
            let mut y_vecs = Vec::with_capacity(3);
            for _ in 0..3 {
                let x: Vec<f32> = (0..k_dim).map(|_| rng.signed_f32(1.35)).collect();
                let mut q = vec![BlockQ8K::default(); nb];
                quantize_row_q8_k(&x, &mut q);
                y_vecs.push(q);
            }
            let mut packed2 = vec![BlockQ8K::default(); nb * 2];
            let mut packed3 = vec![BlockQ8K::default(); nb * 3];
            for i in 0..nb {
                packed2[i * 2] = y_vecs[0][i];
                packed2[i * 2 + 1] = y_vecs[1][i];
                packed3[i * 3] = y_vecs[0][i];
                packed3[i * 3 + 1] = y_vecs[1][i];
                packed3[i * 3 + 2] = y_vecs[2][i];
            }

            for &ty in iq_types {
                for &nrows in nrows_list {
                    let (mat, rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                    let stride = nrows + 3;
                    let sentinel = f32::from_bits(0xDEAD_BEEFu32);
                    let mut out_m2 = vec![sentinel; 2 * stride];
                    let mut out_1row = vec![sentinel; 2 * stride];
                    let mut out_m3 = vec![sentinel; 3 * stride];

                    matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed2, nb, 2, &mut out_m2, stride);
                    for r in 0..nrows {
                        matmul_rows_packed(
                            ty,
                            &mat,
                            rb,
                            r,
                            r + 1,
                            &packed2,
                            nb,
                            2,
                            &mut out_1row,
                            stride,
                        );
                    }
                    matmul_rows_packed(ty, &mat, rb, 0, nrows, &packed3, nb, 3, &mut out_m3, stride);

                    for t in 0..2usize {
                        for pad in nrows..stride {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                100 + ((nb << 8) | (nrows << 4) | pad) as u64,
                                out_m2[t * stride + pad].to_bits() == sentinel.to_bits(),
                                "M==2 2-row raw_mt preserves out_stride padding sentinels with zero OOB writes",
                                || format!("{ty:?} nb={nb} nrows={nrows} t={t} pad={pad}"),
                            )?;
                        }
                    }

                    for r in 0..nrows {
                        let row = &mat[r * rb..(r + 1) * rb];
                        let w_f64 = match ty {
                            GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                            GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                            GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                            GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                            GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                            _ => unreachable!(),
                        };
                        for t in 0..2usize {
                            let idx = t * stride + r;
                            let got = out_m2[idx];
                            let exp_1row = out_1row[idx];
                            let exp_m3 = out_m3[idx];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                200 + ((nb << 8) | (nrows << 4) | (t << 3) | (r & 7)) as u64,
                                got.to_bits() == exp_1row.to_bits()
                                    && got.to_bits() == exp_m3.to_bits(),
                                "M==2 2-row unrolled raw_mt is bit-exact with 1-row tail loop and M==3 1-row loop",
                                || {
                                    format!(
                                        "{ty:?} nb={nb} nrows={nrows} r={r} t={t} m2={got} (0x{:08x}) 1row={exp_1row} (0x{:08x}) m3={exp_m3} (0x{:08x})",
                                        got.to_bits(),
                                        exp_1row.to_bits(),
                                        exp_m3.to_bits(),
                                    )
                                },
                            )?;
                            let sc = match ty {
                                GgmlType::IQ1_M => dot_iq1_m_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_XXS => dot_iq2_xxs_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_XS => dot_iq2_xs_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ2_S => dot_iq2_s_q8_k_scalar(row, &y_vecs[t]),
                                GgmlType::IQ3_XXS => dot_iq3_xxs_q8_k_scalar(row, &y_vecs[t]),
                                _ => unreachable!(),
                            };
                            let f64_val = dot_f64_with_q8k(&w_f64, &y_vecs[t]);
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                300 + ((nb << 8) | (nrows << 4) | r) as u64,
                                &format!("{ty:?} M==2 2-row raw_mt vs scalar oracle"),
                                got as f64,
                                sc as f64,
                                1e-4,
                                1e-4,
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                400 + ((nb << 8) | (nrows << 4) | r) as u64,
                                &format!("{ty:?} M==2 2-row raw_mt vs independent f64 oracle"),
                                got as f64,
                                f64_val,
                                1e-3,
                                1e-4,
                            )?;
                        }
                    }

                    if nrows >= 5 {
                        for &(r0, r1) in &[(1usize, 4usize), (1, nrows), (2, nrows - 1)] {
                            if r0 >= r1 || r1 > nrows {
                                continue;
                            }
                            let mut out_sub = vec![sentinel; 2 * stride];
                            matmul_rows_packed(
                                ty,
                                &mat,
                                rb,
                                r0,
                                r1,
                                &packed2,
                                nb,
                                2,
                                &mut out_sub,
                                stride,
                            );
                            for t in 0..2usize {
                                for r in 0..stride {
                                    let expected_bits = if r >= r0 && r < r1 {
                                        out_m2[t * stride + r].to_bits()
                                    } else {
                                        sentinel.to_bits()
                                    };
                                    check_invariant(
                                        SUITE,
                                        scenario,
                                        seed,
                                        500 + ((r0 << 6) | (r1 << 3) | (r & 7)) as u64,
                                        out_sub[t * stride + r].to_bits() == expected_bits,
                                        "M==2 2-row raw_mt unaligned [r0..r1) subrange matches full bit-exact with zero OOB writes",
                                        || format!("{ty:?} nb={nb} [{r0}..{r1}) t={t} r={r}"),
                                    )?;
                                }
                            }
                        }
                    }
                }

                let ext_rows_list: &[usize] = if is_heavy { &[5, 6] } else { &[5] };
                for &ext_rows in ext_rows_list {
                    let (ext_mat, ext_rb) = make_extreme_iq_mat(ty, ext_rows, nb, &mut rng);
                    let mut y_ext = Vec::with_capacity(3);
                    for t in 0..3usize {
                        let d_sign = if (t & 1) == 0 { 0.045 } else { -0.035 };
                        let row_q: Vec<BlockQ8K> = (0..nb)
                            .map(|b| make_extreme_iq_q8k_block(t + b + (seed as usize), d_sign))
                            .collect();
                        y_ext.push(row_q);
                    }
                    let mut p2_ext = vec![BlockQ8K::default(); nb * 2];
                    let mut p3_ext = vec![BlockQ8K::default(); nb * 3];
                    for i in 0..nb {
                        p2_ext[i * 2] = y_ext[0][i];
                        p2_ext[i * 2 + 1] = y_ext[1][i];
                        p3_ext[i * 3] = y_ext[0][i];
                        p3_ext[i * 3 + 1] = y_ext[1][i];
                        p3_ext[i * 3 + 2] = y_ext[2][i];
                    }
                    let mut out_e2 = vec![0.0f32; 2 * ext_rows];
                    let mut out_e1 = vec![0.0f32; 2 * ext_rows];
                    let mut out_e3 = vec![0.0f32; 3 * ext_rows];
                    matmul_rows_packed(ty, &ext_mat, ext_rb, 0, ext_rows, &p2_ext, nb, 2, &mut out_e2, ext_rows);
                    for r in 0..ext_rows {
                        matmul_rows_packed(ty, &ext_mat, ext_rb, r, r + 1, &p2_ext, nb, 2, &mut out_e1, ext_rows);
                    }
                    matmul_rows_packed(ty, &ext_mat, ext_rb, 0, ext_rows, &p3_ext, nb, 3, &mut out_e3, ext_rows);

                    for r in 0..ext_rows {
                        let row = &ext_mat[r * ext_rb..(r + 1) * ext_rb];
                        let w_f64 = match ty {
                            GgmlType::IQ1_M => independent_dequant_iq1_m_f64(row, nb),
                            GgmlType::IQ2_XXS => independent_dequant_iq2_xxs_f64(row, nb),
                            GgmlType::IQ2_XS => independent_dequant_iq2_xs_f64(row, nb),
                            GgmlType::IQ2_S => independent_dequant_iq2_s_f64(row, nb),
                            GgmlType::IQ3_XXS => independent_dequant_iq3_xxs_f64(row, nb),
                            _ => unreachable!(),
                        };
                        for t in 0..2usize {
                            let idx = t * ext_rows + r;
                            let got = out_e2[idx];
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                600 + ((nb << 6) | idx) as u64,
                                got.is_finite()
                                    && got.to_bits() == out_e1[idx].to_bits()
                                    && got.to_bits() == out_e3[idx].to_bits(),
                                "extreme IQ + +-127 Q8K blocks preserve bit-exact M==2 2-row vs 1-row raw_mt parity with zero NaN/Inf",
                                || format!("{ty:?} nb={nb} rows={ext_rows} r={r} t={t} got={got} e1={} e3={}", out_e1[idx], out_e3[idx]),
                            )?;
                            let f64_val = dot_f64_with_q8k(&w_f64, &y_ext[t]);
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                700 + ((nb << 6) | idx) as u64,
                                &format!("{ty:?} extreme M==2 2-row raw_mt vs f64 oracle"),
                                got as f64,
                                f64_val,
                                1e-2,
                                1e-4,
                            )?;
                        }
                    }
                }
            }
            checks += 3;
        }

        if is_heavy {
            let r4_nbs: &[usize] = if exhaustive { &[1, 2, 3, 6, 9, 20] } else { &[2, 6, 20] };
            for &nb in r4_nbs {
                let k_dim = nb * QK_K;
                let max_m = 9usize;
                let mut ys = Vec::with_capacity(max_m);
                for _ in 0..max_m {
                    let x: Vec<f32> = (0..k_dim).map(|_| rng.signed_f32(1.2)).collect();
                    let mut q = vec![BlockQ8K::default(); nb];
                    quantize_row_q8_k(&x, &mut q);
                    ys.push(q);
                }
                for &(ty, nolut) in &[
                    (GgmlType::IQ1_M, false),
                    (GgmlType::IQ1_M, true),
                    (GgmlType::IQ2_XXS, false),
                    (GgmlType::IQ2_XS, false),
                    (GgmlType::IQ2_S, false),
                    (GgmlType::IQ3_XXS, false),
                ] {
                    for &nrows in &[1usize, 4, 5, 9] {
                        let (mat, _rb) = make_random_iq_mat(ty, nrows, nb, &mut rng);
                        let r4 = AlignedR4Buf::from_raw_ext(ty, &mat, nrows, nb, nolut);
                        let mut out_m1 = vec![0.0f32; nrows];
                        let mut out_m1_sc = vec![0.0f32; nrows];
                        matmul_r4_m1_ext(ty, &r4, nb, 0, nrows, &ys[0], &mut out_m1, nolut);
                        matmul_r4_scalar_ext(ty, &r4, nb, 0, nrows, &ys[0], 1, &mut out_m1_sc, nrows, nolut);
                        for r in 0..nrows {
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                800 + ((nb << 6) | r) as u64,
                                &format!("{ty:?} nolut={nolut} R4 m1 cross-rg prefetch vs R4 scalar"),
                                out_m1[r] as f64,
                                out_m1_sc[r] as f64,
                                1e-4,
                                1e-4,
                            )?;
                        }
                        for &m in &[2usize, 4, 8, 9] {
                            let mut packed = vec![BlockQ8K::default(); nb * m];
                            for i in 0..nb {
                                for t in 0..m {
                                    packed[i * m + t] = ys[t][i];
                                }
                            }
                            let mut out_p = vec![0.0f32; m * nrows];
                            let mut out_s = vec![0.0f32; m * nrows];
                            matmul_r4_packed_ext(ty, &r4, nb, 0, nrows, &packed, m, &mut out_p, nrows, nolut);
                            matmul_r4_scalar_ext(ty, &r4, nb, 0, nrows, &packed, m, &mut out_s, nrows, nolut);
                            for idx in 0..m * nrows {
                                check_close_f64(
                                    SUITE,
                                    scenario,
                                    seed,
                                    900 + ((m << 6) | (idx & 63)) as u64,
                                    &format!("{ty:?} nolut={nolut} R4 mt/general cross-rg prefetch vs R4 scalar"),
                                    out_p[idx] as f64,
                                    out_s[idx] as f64,
                                    1e-4,
                                    1e-4,
                                )?;
                            }
                        }
                    }
                }
            }
            checks += 2;
        }
    }

    {
        let plan12 = check_down_row_plan_invariants(scenario, seed, 1000, 5120, 12, 128)?;
        let mut cnt_108 = 0usize;
        let mut cnt_104 = 0usize;
        for ci in 0..plan12.n_chunks {
            let (r0, r1) = plan12.range(ci);
            match r1 - r0 {
                108 => cnt_108 += 1,
                104 => cnt_104 += 1,
                _ => {}
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1001,
            plan12.n_chunks == 48
                && plan12.fixed_chunk == 0
                && plan12.q_rg == 26
                && plan12.rem_rg == 32
                && cnt_108 == 32
                && cnt_104 == 16
                && cnt_108 * 108 + cnt_104 * 104 == 5120,
            "Wave-7 DN_CHUNK=128 DownRowPlan(5120, 12, 128) yields exact 48 chunks (32x108 + 16x104 = 5120, 4/worker)",
            || {
                format!(
                    "n_chunks={} q={} rem={} cnt108={cnt_108} cnt104={cnt_104}",
                    plan12.n_chunks, plan12.q_rg, plan12.rem_rg
                )
            },
        )?;

        let plan11 = check_down_row_plan_invariants(scenario, seed, 1002, 5120, 11, 128)?;
        let mut cnt_120 = 0usize;
        let mut cnt_116 = 0usize;
        for ci in 0..plan11.n_chunks {
            let (r0, r1) = plan11.range(ci);
            match r1 - r0 {
                120 => cnt_120 += 1,
                116 => cnt_116 += 1,
                _ => {}
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1003,
            plan11.n_chunks == 44
                && plan11.fixed_chunk == 0
                && plan11.q_rg == 29
                && plan11.rem_rg == 4
                && cnt_120 == 4
                && cnt_116 == 40
                && cnt_120 * 120 + cnt_116 * 116 == 5120,
            "Wave-7 DN_CHUNK=128 DownRowPlan(5120, 11, 128) yields exact 44 chunks (4x120 + 40x116 = 5120, 4/worker)",
            || {
                format!(
                    "n_chunks={} q={} rem={} cnt120={cnt_120} cnt116={cnt_116}",
                    plan11.n_chunks, plan11.q_rg, plan11.rem_rg
                )
            },
        )?;

        for &d in &[4usize, 12, 63, 128, 132, 256, 512, 640, 1024, 1536, 4096, 5120, 7168] {
            for &nw in &[1usize, 2, 3, 4, 6, 8, 11, 12, 16] {
                let p = check_down_row_plan_invariants(scenario, seed, 1010, d, nw, 128)?;
                let nb_ff = 6usize;
                let r4_blk = 232usize;
                let total_r4_bytes = d.div_ceil(4) * nb_ff * r4_blk;
                let rb_down = nb_ff * 56;
                for ci in 0..p.n_chunks {
                    let (r0, r1) = p.range(ci);
                    let len = r1 - r0;
                    let rg0 = r0 / 4;
                    let n_pf_r4 = (nb_ff * r4_blk).min(256);
                    let n_pf_raw = len.min(4);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        1011,
                        rg0 * nb_ff * r4_blk + n_pf_r4 <= total_r4_bytes
                            && (n_pf_raw == 0 || (r0 + n_pf_raw - 1) * rb_down + rb_down <= d * rb_down),
                        "FusedDown next-expert _MM_HINT_T1 prefetch stays strictly in-bounds for every DownRowPlan(d, nw, 128) chunk",
                        || format!("d={d} nw={nw} ci={ci} r=({r0},{r1})"),
                    )?;
                }
            }
        }
        for r in 0..32u64 {
            let d = if rng.chance(3, 4) {
                rng.range_usize(1, 2048) * 4
            } else {
                rng.range_usize(1, 4096)
            };
            let nw = rng.range_usize(1, 24);
            let _ = check_down_row_plan_invariants(scenario, seed, 1020 + r, d, nw, 128)?;
        }
        checks += 3;

        if is_heavy {
            for &(d_test, is_prod_pass) in if exhaustive {
                &[(768usize, false), (5120usize, true)][..]
            } else {
                &[(768usize, false)][..]
            } {
                let ff_t = 256usize;
                let ne_t = if is_prod_pass { 4usize } else { 6usize };
                let nb_xt = d_test / QK_K;
                let nb_fft = ff_t / QK_K;
                let g_rb = GgmlType::IQ2_XXS.nbytes(d_test).unwrap();
                let u_rb = GgmlType::IQ2_XS.nbytes(d_test).unwrap();
                let d_rb = GgmlType::IQ1_M.nbytes(ff_t).unwrap();

                let mut g_all = Vec::with_capacity(ne_t * ff_t * g_rb);
                let mut u_all = Vec::with_capacity(ne_t * ff_t * u_rb);
                let mut d_all = Vec::with_capacity(ne_t * d_test * d_rb);
                for _ in 0..ne_t * ff_t {
                    g_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XXS, nb_xt, &mut rng));
                    u_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ2_XS, nb_xt, &mut rng));
                }
                for _ in 0..ne_t * d_test {
                    d_all.extend_from_slice(&make_random_iq_row(GgmlType::IQ1_M, nb_fft, &mut rng));
                }
                let wt = MoeRawWeights {
                    d: d_test,
                    ff: ff_t,
                    gate_ty: GgmlType::IQ2_XXS,
                    gate_all: &g_all,
                    up_ty: GgmlType::IQ2_XS,
                    up_all: &u_all,
                    down_ty: GgmlType::IQ1_M,
                    down_all: &d_all,
                    clamp: 7.0,
                };
                let guard = TempFileGuard::new("dsv41_w7_dn128", seed ^ (d_test as u64), "gguf");
                write_single_layer_moe_gguf(&guard, scenario, seed, ne_t, &wt)?;
                let mut cfg_t = dummy_dsv41_engram_cfg(&mut rng);
                cfg_t.block_count = 1;
                cfg_t.n_embd = d_test;
                cfg_t.n_ff_exp = ff_t;
                cfg_t.n_expert = ne_t;
                cfg_t.n_expert_used = ne_t;
                cfg_t.swiglu_clamp_exp = vec![7.0];
                cfg_t.swiglu_clamp_shexp = vec![7.0];
                let gm_t = GgufModel::open(guard.path()).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 1100, "open w7 dn128 gguf", e.to_string())
                })?;

                let nolut_modes: &[bool] = if is_prod_pass { &[false] } else { &[false, true] };
                let pool12 = Dsv41CpuPool::new(12);
                let pool11 = Dsv41CpuPool::new(11);
                let pool3 = Dsv41CpuPool::new(3);
                let poison = f32::from_bits(0x7FC0_1234u32);

                for &nolut in nolut_modes {
                    let mut moe = CpuMoeExperts::from_gguf(&gm_t, &cfg_t, 16).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 1101, "from_gguf w7", e.to_string())
                    })?;
                    moe.set_use_r4(true);
                    let eb = moe.r4_expert_bytes(0).ok_or_else(|| {
                        SimFailure::new(SUITE, scenario, seed, 1101, "r4_expert_bytes", "None".to_string())
                    })?;
                    let half_n = ne_t / 2;
                    let cap = eb * half_n;
                    moe.set_r4_evict_policy(16_000, 200);
                    moe.set_r4_limits_mode_ext(cap, 1, 16, true, nolut);
                    let prof: Vec<u64> = (0..ne_t)
                        .map(|e| if e % 2 == 0 { 100 - (e as u64) * 5 } else { 0 })
                        .collect();
                    let vram_mask = vec![false; ne_t];
                    let _ = moe.prewarm_r4_from_profile(&prof, &vram_mask, cap, 4_000, 0, &pool12);

                    for &nt in &[1usize, 2, 4, 6, 8] {
                        let cur: Vec<f32> = (0..nt * d_test).map(|_| rng.signed_f32(1.2)).collect();
                        let mut jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(ne_t);
                        for eid in 0..ne_t {
                            let m = if nt == 1 {
                                1
                            } else {
                                ((eid % 4) + 1).min(nt)
                            };
                            let mut pairs = Vec::with_capacity(m);
                            let mut used = BTreeSet::new();
                            for j in 0..m {
                                let mut tok = (eid * 3 + j * 2 + (seed as usize)) % nt;
                                while !used.insert(tok) {
                                    tok = (tok + 1) % nt;
                                }
                                pairs.push((tok, 0.12 + 0.04 * ((eid + j) % 5) as f32));
                            }
                            jobs.push((eid, pairs));
                        }
                        let oracle = oracle_eval_moe_jobs_scalar(&wt, &cur, nt, &jobs);
                        let mut out_fg12 = vec![poison; nt * d_test];
                        let mut out_bg12 = vec![poison; nt * d_test];
                        let mut out_fg11 = vec![poison; nt * d_test];
                        let mut out_bg11 = vec![poison; nt * d_test];
                        let mut out_fg3 = vec![poison; nt * d_test];

                        moe.eval_cpu_jobs(0, &cur, nt, &jobs, 7.0, &mut out_fg12, &pool12);
                        moe.eval_cpu_jobs_bg_sync(0, &cur, nt, &jobs, 7.0, &mut out_bg12, &pool12);
                        moe.eval_cpu_jobs(0, &cur, nt, &jobs, 7.0, &mut out_fg11, &pool11);
                        moe.eval_cpu_jobs_bg_sync(0, &cur, nt, &jobs, 7.0, &mut out_bg11, &pool11);
                        moe.eval_cpu_jobs(0, &cur, nt, &jobs, 7.0, &mut out_fg3, &pool3);

                        for i in 0..out_fg12.len() {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                1110 + nt as u64,
                                out_fg12[i].is_finite()
                                    && out_fg12[i].to_bits() == out_bg12[i].to_bits()
                                    && out_fg12[i].to_bits() == out_fg11[i].to_bits()
                                    && out_fg11[i].to_bits() == out_bg11[i].to_bits()
                                    && out_fg12[i].to_bits() == out_fg3[i].to_bits(),
                                "DN_CHUNK=128 MaybeUninit tmp/acc/g_tmp/u_tmp preserves bit-exact fg == bg_sync across 12/11/3 workers and nt in {1,2,4,6,8}",
                                || {
                                    format!(
                                        "d={d_test} nolut={nolut} nt={nt} i={i} fg12={} bg12={} fg11={} bg11={} fg3={}",
                                        out_fg12[i], out_bg12[i], out_fg11[i], out_bg11[i], out_fg3[i]
                                    )
                                },
                            )?;
                        }
                        if nt == 1 {
                            let mut out_m1_12 = vec![poison; d_test];
                            let mut out_m1_11 = vec![poison; d_test];
                            moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_m1_12, &pool12);
                            moe.eval_cpu_jobs_m1_fused_fg(0, &cur, &jobs, 7.0, &mut out_m1_11, &pool11);
                            for i in 0..d_test {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    1120,
                                    out_m1_12[i].is_finite()
                                        && out_m1_12[i].to_bits() == out_fg12[i].to_bits()
                                        && out_m1_11[i].to_bits() == out_fg12[i].to_bits(),
                                    "DN_CHUNK_M1=128 MaybeUninit m1_fused_fg matches eval_cpu_jobs bit-exact across 12/11 workers",
                                    || format!("d={d_test} nolut={nolut} i={i} m1_12={} m1_11={} fg={}", out_m1_12[i], out_m1_11[i], out_fg12[i]),
                                )?;
                            }
                        }
                        check_moe_r4_vs_raw_with_tie_slack(
                            SUITE,
                            scenario,
                            seed,
                            1130 + nt as u64,
                            &format!("DN_CHUNK=128 d={d_test} nolut={nolut} nt={nt} matches independent scalar oracle"),
                            &wt,
                            &cur,
                            nt,
                            &jobs,
                            &out_fg12,
                            &oracle,
                            5e-4,
                            5e-4,
                        )?;
                    }
                    drop(moe);
                    checks += 2;
                }
                drop(gm_t);
            }
        }
    }

    {
        for &b in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9] {
            for &is_soa in &[false, true] {
                for &(ng, out_g) in &[
                    (1usize, 1usize),
                    (1, 2),
                    (2, 3),
                    (4, 4),
                    (4, 6),
                    (8, 64),
                    (16, 128),
                    (32, 127),
                    (32, 128),
                    (64, 64),
                    (128, 128),
                ] {
                    let (qk, qg) = oracle_dspark_grouped_q8_soa_dispatch(b, is_soa, ng, out_g);
                    let (pk, pg) = oracle_dspark_grouped_q5k_woa_dispatch(b, ng, out_g);
                    let total = ng * out_g;
                    let expect_q8_2row = is_soa && (2..=5).contains(&b) && (out_g & 1) == 0;
                    let expect_q5_2row = (2..=5).contains(&b) && (out_g & 1) == 0;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        1200 + ((b << 8) | out_g) as u64,
                        (qk == Dsv41Mt2RowKernel::Mt2Rows) == expect_q8_2row
                            && (!expect_q8_2row || qg == total.div_ceil(8) as u32)
                            && (pk == Dsv41Mt2RowKernel::Mt2Rows) == expect_q5_2row
                            && (!expect_q5_2row || pg == total.div_ceil(8) as u32),
                        "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows & Q5_K wo_a dispatch exact on M=2..5 & even out_g",
                        || format!("b={b} soa={is_soa} ng={ng} out_g={out_g} q8=({qk:?},{qg}) q5=({pk:?},{pg})"),
                    )?;

                    if expect_q8_2row && total <= 4096 {
                        let mut seen = vec![0u8; total];
                        let mut same_grp = true;
                        for bx in 0..(qg as usize) {
                            for warp in 0..4usize {
                                let out0 = (bx * 4 + warp) * 2;
                                if out0 >= total {
                                    continue;
                                }
                                if out0 + 1 >= total || (out0 / out_g) != ((out0 + 1) / out_g) {
                                    same_grp = false;
                                } else {
                                    seen[out0] += 1;
                                    seen[out0 + 1] += 1;
                                }
                            }
                        }
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            1250 + ((ng << 8) | out_g) as u64,
                            same_grp && seen.iter().all(|&c| c == 1),
                            "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows never straddles group boundary and bijects 0..ng*out_g",
                            || format!("ng={ng} out_g={out_g} same_grp={same_grp}"),
                        )?;
                    }
                }
            }
        }
        checks += 2;

        let sim_shapes: &[(usize, usize, usize)] = if is_heavy {
            &[(1, 2, 32), (3, 4, 64), (4, 6, 512), (4, 8, 640)]
        } else {
            const LIGHT_SHAPES: [(usize, usize, usize); 4] = [
                (1, 2, 32),
                (2, 4, 64),
                (3, 6, 512),
                (2, 4, 576),
            ];
            let idx = (seed as usize) % LIGHT_SHAPES.len();
            &LIGHT_SHAPES[idx..idx + 1]
        };
        let sim_ms: &[usize] = if is_heavy {
            &[2, 3, 4, 5]
        } else {
            const LIGHT_MS: [usize; 4] = [2, 3, 4, 5];
            let idx = ((seed as usize) / 4) % LIGHT_MS.len();
            &LIGHT_MS[idx..idx + 1]
        };

        for &(ng, out_g, in_g) in sim_shapes {
            let nb = in_g >> 5;
            let total_out = ng * out_g;
            let row_bytes = nb * 34;
            let mut raw_w = vec![0u8; total_out * row_bytes];
            for r in 0..total_out {
                for b in 0..nb {
                    let off = r * row_bytes + b * 34;
                    let d16 = f32_to_f16(rng.signed_f32(0.15));
                    raw_w[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                    for k in 0..32 {
                        raw_w[off + 2 + k] = (rng.range_i32(-127, 127) as i8) as u8;
                    }
                }
            }
            let mut soa_w = Vec::new();
            repack_q8_0_grouped_to_soa_into(&raw_w, ng, &mut soa_w);

            for &m in sim_ms {
                let mut x_qs = vec![0i8; m * ng * nb * 32];
                let mut x_d = vec![0.0f32; m * ng * nb];
                for blk in 0..m * ng * nb {
                    x_d[blk] = rng.signed_f32(0.12);
                    for k in 0..32 {
                        x_qs[blk * 32 + k] = rng.range_i32(-127, 127) as i8;
                    }
                }
                let (y_2row, y_1row) = sim_grouped_gemv_q8_0_soa_mt_2rows(
                    &soa_w,
                    &x_qs,
                    &x_d,
                    m,
                    ng,
                    out_g,
                    in_g,
                    scenario,
                    seed,
                    1300 + ((m << 8) | in_g) as u64,
                )?;

                for tok in 0..m {
                    for g in 0..ng {
                        let mut x_f64 = vec![0.0f64; in_g];
                        for b in 0..nb {
                            let blk = (tok * ng + g) * nb + b;
                            let dy = x_d[blk] as f64;
                            for k in 0..32 {
                                x_f64[b * 32 + k] = dy * (x_qs[blk * 32 + k] as f64);
                            }
                        }
                        for row in 0..out_g {
                            let out_idx = g * out_g + row;
                            let mut w_deq = vec![0.0f32; in_g];
                            dequantize_row_q8_0(
                                &raw_w[out_idx * row_bytes..(out_idx + 1) * row_bytes],
                                &mut w_deq,
                            );
                            let mut dot_f64 = 0.0f64;
                            for j in 0..in_g {
                                dot_f64 += (w_deq[j] as f64) * x_f64[j];
                            }
                            let idx = tok * total_out + out_idx;
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                1350 + idx as u64,
                                y_2row[idx].is_finite()
                                    && y_2row[idx].to_bits() == y_1row[idx].to_bits(),
                                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows matches 1-row grouped Q8_0 SoA bit-exact",
                                || format!("m={m} ng={ng} out_g={out_g} in_g={in_g} idx={idx} r2={} r1={}", y_2row[idx], y_1row[idx]),
                            )?;
                            check_close_f64(
                                SUITE,
                                scenario,
                                seed,
                                1400 + idx as u64,
                                "k_grouped_gemv_q8_0_soa_q8_1_mt_2rows vs independent dequantize_row_q8_0 f64 oracle",
                                y_2row[idx] as f64,
                                dot_f64,
                                1e-4,
                                1e-4,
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

fn run_dsv41_iq2s_iq3xxs_mixed_moe_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq2s_iq3xxs_grid_bounds_and_mixed_layer_moe_f64_diff";
    let mut rng = SimRng::new(seed ^ 0xD541_2533);
    let mut checks = 0u64;

    let mut max_iq2s_4sum = 0u32;
    let mut iq2s_vals_ok = true;
    for &entry in &IQ2S_GRID {
        let bs = entry.to_le_bytes();
        for &b in &bs {
            if b != 8 && b != 25 && b != 43 {
                iq2s_vals_ok = false;
            }
        }
        let s0 = (bs[0] as u32) + (bs[1] as u32) + (bs[2] as u32) + (bs[3] as u32);
        let s1 = (bs[4] as u32) + (bs[5] as u32) + (bs[6] as u32) + (bs[7] as u32);
        max_iq2s_4sum = max_iq2s_4sum.max(s0).max(s1);
    }
    let mut max_iq3_4sum = 0u32;
    let mut iq3_vals_ok = true;
    for &entry in &IQ3XXS_GRID {
        let bs = entry.to_le_bytes();
        for &b in &bs {
            if !matches!(b, 4 | 12 | 20 | 28 | 36 | 44 | 52 | 62) {
                iq3_vals_ok = false;
            }
        }
        let s = (bs[0] as u32) + (bs[1] as u32) + (bs[2] as u32) + (bs[3] as u32);
        max_iq3_4sum = max_iq3_4sum.max(s);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        iq2s_vals_ok
            && max_iq2s_4sum <= 172
            && max_iq2s_4sum * 128 <= i16::MAX as u32
            && iq3_vals_ok
            && max_iq3_4sum <= 162
            && max_iq3_4sum * 128 <= i16::MAX as u32,
        "IQ2S_GRID and IQ3XXS_GRID entries satisfy exact ggml value sets and lossless VNNI i16 saturation bounds",
        || format!("iq2s=({iq2s_vals_ok},{max_iq2s_4sum}) iq3=({iq3_vals_ok},{max_iq3_4sum})"),
    )?;
    checks += 1;

    let d = 512usize;
    let ff = 256usize;
    let n_exp = 6usize;
    let nb_x = d / QK_K;
    let nb_ff = ff / QK_K;

    let layer_types: [(GgmlType, GgmlType, GgmlType); 2] = [
        (GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::IQ2_S),
        (GgmlType::IQ2_XXS, GgmlType::IQ2_S, GgmlType::IQ3_XXS),
    ];
    let mut layer_data: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(2);
    for &(g_ty, u_ty, dn_ty) in &layer_types {
        let (g_all, _) = make_random_iq_mat(g_ty, n_exp * ff, nb_x, &mut rng);
        let (u_all, _) = make_random_iq_mat(u_ty, n_exp * ff, nb_x, &mut rng);
        let (dn_all, _) = make_random_iq_mat(dn_ty, n_exp * d, nb_ff, &mut rng);
        layer_data.push((g_all, u_all, dn_all));
    }

    let guard = TempFileGuard::new("dsv41_iq2s_iq3xxs_mixed", seed, "gguf");
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        (
            "blk.0.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[0].0 as u32,
            &layer_data[0].0,
        ),
        (
            "blk.0.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[0].1 as u32,
            &layer_data[0].1,
        ),
        (
            "blk.0.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            layer_types[0].2 as u32,
            &layer_data[0].2,
        ),
        (
            "blk.1.ffn_gate_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[1].0 as u32,
            &layer_data[1].0,
        ),
        (
            "blk.1.ffn_up_exps.weight",
            [d as u64, ff as u64, n_exp as u64],
            layer_types[1].1 as u32,
            &layer_data[1].1,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            [ff as u64, d as u64, n_exp as u64],
            layer_types[1].2 as u32,
            &layer_data[1].2,
        ),
    ];
    let mut offsets = [0usize; 6];
    let mut cur_off = 0usize;
    for (idx, (name, dims, ty, data)) in specs.iter().enumerate() {
        offsets[idx] = cur_off;
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&3u32.to_le_bytes());
        for &dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off = (cur_off + data.len() + 31) & !31;
    }
    let hdr_pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + hdr_pad, 0u8);
    let data_start = buf.len();
    buf.resize(data_start + cur_off, 0u8);
    for (idx, (_, _, _, data)) in specs.iter().enumerate() {
        let start = data_start + offsets[idx];
        buf[start..start + data.len()].copy_from_slice(data);
    }
    std::fs::write(guard.path(), &buf).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "write mixed IQ2_S/IQ3_XXS gguf", e.to_string())
    })?;

    let mut cfg = dummy_dsv41_engram_cfg(&mut rng);
    cfg.block_count = 2;
    cfg.n_embd = d;
    cfg.n_ff_exp = ff;
    cfg.n_expert = n_exp;
    cfg.n_expert_used = 6;
    cfg.swiglu_clamp_exp = vec![7.0, 7.0];
    cfg.swiglu_clamp_shexp = vec![7.0, 7.0];

    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "open mixed IQ2_S/IQ3_XXS gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf raw mixed", e.to_string())
    })?;
    moe_raw.set_use_r4(false);
    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "from_gguf r4 mixed", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 16);

    let pool = Dsv41CpuPool::new(2);
    for (il, &(g_ty, u_ty, dn_ty)) in layer_types.iter().enumerate() {
        let weights = MoeRawWeights {
            d,
            ff,
            gate_ty: g_ty,
            gate_all: &layer_data[il].0,
            up_ty: u_ty,
            up_all: &layer_data[il].1,
            down_ty: dn_ty,
            down_all: &layer_data[il].2,
            clamp: 7.0,
        };
        let g_rb = g_ty.nbytes(d).unwrap();
        let u_rb = u_ty.nbytes(d).unwrap();
        let dn_rb = dn_ty.nbytes(ff).unwrap();

        for m_tok in [1usize, 2, 4, 6, 8, 12] {
            let cur: Vec<f32> = (0..m_tok * d).map(|_| rng.signed_f32(1.15)).collect();
            let mut jobs = Vec::new();
            jobs.push((0usize, (0..m_tok).map(|t| (t, 0.30 + 0.02 * (t as f32))).collect()));
            if m_tok >= 2 {
                jobs.push((2usize, (0..m_tok).step_by(2).map(|t| (t, 0.45)).collect()));
                jobs.push((4usize, vec![(m_tok - 1, 0.25)]));
            }
            let mut out_raw = vec![0.0f32; m_tok * d];
            let mut out_r4 = vec![0.0f32; m_tok * d];
            let mut out_r4_bg = vec![0.0f32; m_tok * d];
            moe_raw.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_raw, &pool);
            moe_r4.eval_cpu_jobs(il, &cur, m_tok, &jobs, 7.0, &mut out_r4, &pool);
            moe_r4.eval_cpu_jobs_bg_sync(il, &cur, m_tok, &jobs, 7.0, &mut out_r4_bg, &pool);

            check_moe_r4_vs_raw_with_tie_slack(
                SUITE,
                scenario,
                seed,
                ((il << 6) | m_tok) as u64,
                &format!("L{il} ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M={m_tok} raw vs R4"),
                &weights,
                &cur,
                m_tok,
                &jobs,
                &out_r4,
                &out_raw,
                1e-4,
                1e-4,
            )?;
            for i in 0..out_raw.len() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    ((il << 6) | m_tok) as u64,
                    out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
                    "mixed IQ2_S/IQ3_XXS MoE R4 bg_sync matches fg bit-exact",
                    || format!("L{il} M={m_tok} i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
                )?;
            }

            if m_tok == 1 {
                let mut x_q8 = vec![BlockQ8K::default(); nb_x];
                quantize_row_q8_k(&cur, &mut x_q8);
                let mut mid_f32 = vec![0.0f32; ff];
                for r in 0..ff {
                    let g_w = dequant_moe_row_f64(g_ty, &layer_data[il].0[r * g_rb..(r + 1) * g_rb], nb_x);
                    let u_w = dequant_moe_row_f64(u_ty, &layer_data[il].1[r * u_rb..(r + 1) * u_rb], nb_x);
                    let g = dot_f64_with_q8k(&g_w, &x_q8);
                    let u = dot_f64_with_q8k(&u_w, &x_q8).clamp(-7.0, 7.0);
                    let silu_g = (g / (1.0 + (-g).exp())).min(7.0);
                    mid_f32[r] = (silu_g * u) as f32;
                }
                let mut mid_q8 = vec![BlockQ8K::default(); nb_ff];
                quantize_row_q8_k(&mid_f32, &mut mid_q8);
                for r in 0..d {
                    let dn_w = dequant_moe_row_f64(dn_ty, &layer_data[il].2[r * dn_rb..(r + 1) * dn_rb], nb_ff);
                    let exp_v = 0.30 * dot_f64_with_q8k(&dn_w, &mid_q8);
                    let mut tie_slack = 0.0f64;
                    for k in 0..ff {
                        let bd = mid_q8[k / QK_K].d as f64;
                        if bd != 0.0 {
                            let frac = ((mid_f32[k] as f64) / bd).fract().abs();
                            if (frac - 0.5).abs() < 1e-2 {
                                tie_slack += 0.30 * bd.abs() * dn_w[k].abs();
                            }
                        }
                    }
                    check_close_f64(
                        SUITE,
                        scenario,
                        seed,
                        ((il << 10) | r) as u64,
                        &format!("L{il} mixed ({g_ty:?}/{u_ty:?}/{dn_ty:?}) M=1 R4 vs f64 oracle"),
                        out_r4[r] as f64,
                        exp_v,
                        5e-3 + tie_slack,
                        5e-3,
                    )?;
                }
            }
            checks += 1;
        }
    }

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let exhaustive = idx == 0;
        let mut checks = 0u64;
        checks += run_iq_quants_and_dot_mt_diff(seed)?;
        checks += run_cpu_iq_r4_nolut_and_pool_diff(seed, exhaustive, is_heavy)?;
        checks += run_dspark_math_and_q2_k_diff(seed, is_heavy)?;
        checks += run_dspark_q2k_r4_and_q8_soa_diff(seed, exhaustive, is_heavy)?;
        checks += run_dsv41_engram_diff(seed, is_heavy)?;
        checks += run_dsv41_spec_k_selection_and_page_align_diff(seed)?;
        checks += run_dsv41_w3_fused_2row_and_q2k_r4_diff(seed, exhaustive, is_heavy)?;
        checks += run_dsv41_w4_compact_sampler_and_live_roi_diff(seed)?;
        checks += run_dsv41_w4_4row_raw_iq_and_q2k_r4_f64_diff(seed, exhaustive, is_heavy)?;
        checks += run_dsv41_w5_down_row_plan_and_stage1_order_diff(seed, exhaustive, is_heavy)?;
        checks += run_dsv41_w6_dspark_lut4_and_2row_dispatch_diff(seed, exhaustive, is_heavy)?;
        checks += run_dsv41_w7_c3_cpu_iq_moe_and_2row_diff(seed, exhaustive, is_heavy)?;
        if is_heavy {
            checks += run_moe_r4_batch_and_f64_oracle_diff(seed)?;
            checks += run_dsv41_iq2s_iq3xxs_mixed_moe_diff(seed)?;
            checks += run_moe_fused_m1_and_nolut_diff(seed)?;
            checks += run_dsv41_w4_moe_lpt_scatter_diff(seed, exhaustive)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
