//! Zero-copy `fsdax` Optane Engram gather + bit-exact `deepseek41` n-gram hashing.
//!
//! Matches `llama_model_deepseek41::engram_hash` (`deepseek41.cpp:254-292`) and gathers
//! `24 × 144`-byte `IQ4_NL` (`256`-dim) rows directly from `per_layer_token_embd.weight`
//! mapped over `/optane-pool` with 3-cacheline hardware prefetching (`_mm_prefetch`).

use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::Dsv41Config;
use crate::cpu_iq::Dsv41CpuPool;
use crate::quants::dequantize_row_iq4_nl;

const ENGRAM_DEAD: i64 = -1;

#[inline]
fn prefetch_144(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch(ptr as *const i8, _MM_HINT_T0);
        _mm_prefetch(ptr.add(64) as *const i8, _MM_HINT_T0);
        _mm_prefetch(ptr.add(128) as *const i8, _MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Bit-exact replica of `llama_model_deepseek41::engram_hash`.
///
/// For token at `pos` with history `history[0..=pos]` (`history.last() == current token`),
/// pass `&history[start..]` so at least `ple_ngram_size - 1` previous tokens before `pos`
/// are available when `pos > 0`.
/// For batched prefill over a contiguous token stream `tokens` starting at sequence position `pos0`,
/// `history_tokens` contains the full prefix up to `pos0 + n_tokens`.
pub fn engram_hash_sequence(
    cfg: &Dsv41Config,
    engram_idx: usize,
    tokens: &[i32],
    start_pos: usize,
    out_ids: &mut [u32],
) {
    let n_gram = cfg.ple_ngram_size;
    let n_head = cfg.ple_heads_per_ngram;
    let n_cols = cfg.ple_n_heads;
    assert!(engram_idx < cfg.ple_layers.len());
    assert!(n_gram >= 2);
    assert!(start_pos <= tokens.len());
    let n_tok = tokens.len() - start_pos;
    assert_eq!(out_ids.len(), n_tok * n_cols);

    let mult = &cfg.ple_layer_multipliers[engram_idx * n_gram..(engram_idx + 1) * n_gram];
    let primes = &cfg.ple_head_vocab_sizes[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let offs = &cfg.ple_head_offsets[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let tm = &cfg.engram_token_map;
    let pad = (tm[cfg.engram_pad_token_id] as i64) as u64;

    let cid = |t: i32| -> i64 {
        if t < 0 || (t as usize) >= tm.len() {
            ENGRAM_DEAD
        } else {
            tm[t as usize] as i64
        }
    };

    let mut slots = [0u64; 8];
    debug_assert!(n_gram <= slots.len());

    for i in 0..n_tok {
        let p = start_pos + i;
        let mut c = cid(tokens[p]);
        let mut blocked = c == ENGRAM_DEAD;
        slots[0] = if blocked { pad } else { c as u64 };
        for s in 1..n_gram {
            c = if p < s { ENGRAM_DEAD } else { cid(tokens[p - s]) };
            blocked = blocked || c == ENGRAM_DEAD;
            slots[s] = if blocked { pad } else { c as u64 };
        }

        let mut rolling = slots[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= slots[o].wrapping_mul(mult[o]);
            for h in 0..n_head {
                let col = (o - 1) * n_head + h;
                let bucket = (rolling % (primes[col] as u64)) as u32;
                out_ids[i * n_cols + col] = bucket + offs[col];
            }
        }
    }
}

/// Gather `row_ids.len()` `IQ4_NL` rows (each `256` dims = `144 B`) from zero-copy mmap `table_bytes`
/// directly into `out_f32` (`row_ids.len() * 256` elements).
pub fn gather_engram_rows_f32(table_bytes: &[u8], head_dim: usize, row_ids: &[u32], out_f32: &mut [f32]) {
    assert_eq!(head_dim, 256);
    let row_bytes = (head_dim / 32) * 18; // 144 B
    assert_eq!(out_f32.len(), row_ids.len() * head_dim);

    const PREFETCH_AHEAD: usize = 8;
    let base = table_bytes.as_ptr();
    let total = row_ids.len();

    for i in 0..total.min(PREFETCH_AHEAD) {
        let off = (row_ids[i] as usize) * row_bytes;
        debug_assert!(off + row_bytes <= table_bytes.len());
        prefetch_144(unsafe { base.add(off) });
    }

    for (i, &rid) in row_ids.iter().enumerate() {
        if i + PREFETCH_AHEAD < total {
            let pf_off = (row_ids[i + PREFETCH_AHEAD] as usize) * row_bytes;
            debug_assert!(pf_off + row_bytes <= table_bytes.len());
            prefetch_144(unsafe { base.add(pf_off) });
        }
        let off = (rid as usize) * row_bytes;
        let src = &table_bytes[off..off + row_bytes];
        let dst = &mut out_f32[i * head_dim..(i + 1) * head_dim];
        dequantize_row_iq4_nl(src, dst);
    }
}

/// Gather `row_ids.len()` `IQ4_NL` rows (`144 B` each) via `pread` (`FileExt::read_exact_at`)
/// so DAX Optane shard pages never enter `VmRSS`.
pub fn gather_engram_rows_pread(
    file: &File,
    base_off: u64,
    head_dim: usize,
    row_ids: &[u32],
    out_f32: &mut [f32],
    pool: Option<&Dsv41CpuPool>,
) -> io::Result<()> {
    assert_eq!(head_dim, 256);
    const ROW_BYTES: usize = 144; // (256 / 32) * 18
    assert_eq!(out_f32.len(), row_ids.len() * head_dim);

    if row_ids.is_empty() {
        return Ok(());
    }

    if let Some(p) = pool.filter(|_| row_ids.len() >= 128) {
        const CHUNK: usize = 32;
        let n_chunks = (row_ids.len() + CHUNK - 1) / CHUNK;
        let had_err = AtomicBool::new(false);
        struct PreadCtx<'a> {
            file: &'a File,
            base_off: u64,
            head_dim: usize,
            row_ids: &'a [u32],
            out_ptr: usize,
            had_err: &'a AtomicBool,
        }
        let ctx = PreadCtx {
            file,
            base_off,
            head_dim,
            row_ids,
            out_ptr: out_f32.as_mut_ptr() as usize,
            had_err: &had_err,
        };
        p.parallel_for(n_chunks, &ctx, |c, ci| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(c.row_ids.len());
            let mut raw = [0u8; ROW_BYTES];
            for idx in start..end {
                if c.had_err.load(Ordering::Relaxed) {
                    return;
                }
                let off = c.base_off + (c.row_ids[idx] as u64) * (ROW_BYTES as u64);
                #[cfg(unix)]
                let res = c.file.read_exact_at(&mut raw, off);
                #[cfg(not(unix))]
                let res: io::Result<()> = Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "pread requires unix",
                ));
                if res.is_err() {
                    c.had_err.store(true, Ordering::Relaxed);
                    return;
                }
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (c.out_ptr as *mut f32).add(idx * c.head_dim),
                        c.head_dim,
                    )
                };
                dequantize_row_iq4_nl(&raw, dst);
            }
        });
        if had_err.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "parallel engram read_exact_at failed",
            ));
        }
        return Ok(());
    }

    let mut raw = [0u8; ROW_BYTES];
    for (i, &rid) in row_ids.iter().enumerate() {
        let off = base_off + (rid as u64) * (ROW_BYTES as u64);
        #[cfg(unix)]
        file.read_exact_at(&mut raw, off)?;
        #[cfg(not(unix))]
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "pread requires unix",
        ));
        dequantize_row_iq4_nl(&raw, &mut out_f32[i * head_dim..(i + 1) * head_dim]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::KVALUES_IQ4NL;
    use ti_format::gguf::GgufModel;

    fn dummy_cfg() -> Dsv41Config {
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
            engram_token_map: vec![10, 11, 2, -1, 40],
        }
    }

    #[test]
    fn engram_hash_blocked_propagation() {
        let cfg = dummy_cfg();
        // token[0] = 3 (DEAD -> -1), so at pos=1 token[1]=4 sees slot[1] blocked and slot[2,3] also forced to pad!
        let tokens = [3i32, 4, 0, 1];
        let mut out = vec![0u32; 4 * cfg.ple_n_heads];
        engram_hash_sequence(&cfg, 0, &tokens, 0, &mut out);

        // Manually check pos=1: tok[1]=4 -> cid=40; tok[0]=3 -> DEAD (blocked -> pad=2), so slots=[40, 2, 2, 2].
        let mult = &cfg.ple_layer_multipliers[0..4];
        let mut r1 = 40u64.wrapping_mul(mult[0]) ^ 2u64.wrapping_mul(mult[1]);
        assert_eq!(out[cfg.ple_n_heads + 0], (r1 % 97) as u32 + 0);
        assert_eq!(out[cfg.ple_n_heads + 1], (r1 % 89) as u32 + 100);
        r1 ^= 2u64.wrapping_mul(mult[2]);
        assert_eq!(out[cfg.ple_n_heads + 2], (r1 % 83) as u32 + 200);
        r1 ^= 2u64.wrapping_mul(mult[3]);
        assert_eq!(out[cfg.ple_n_heads + 4], (r1 % 73) as u32 + 400);
        let _ = GgufModel::meta;
    }

    #[test]
    fn engram_gather_iq4_nl() {
        let mut tbl = vec![0u8; 4 * 144];
        // Populate row 2 block 0 with f16 1.0 (0x3c00) and nibble indices 0 / 15.
        let r2 = &mut tbl[2 * 144..3 * 144];
        r2[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        r2[2] = 0xf0; // low=0 (-127), high=15 (+113)
        let mut out = vec![0.0f32; 256];
        gather_engram_rows_f32(&tbl, 256, &[2], &mut out);
        assert_eq!(out[0], crate::tables::KVALUES_IQ4NL[0] as f32);
        assert_eq!(out[16], crate::tables::KVALUES_IQ4NL[15] as f32);
        let _ = KVALUES_IQ4NL;
    }

    #[test]
    fn engram_gather_pread_matches_mmap() {
        use std::io::Write;
        let mut tbl = vec![0u8; 8 * 144];
        for row in 0..8usize {
            let r = &mut tbl[row * 144..(row + 1) * 144];
            for b in 0..8usize {
                let blk = &mut r[b * 18..(b + 1) * 18];
                blk[0..2].copy_from_slice(&((0x3800u16 + (row as u16) * 16 + b as u16).to_le_bytes()));
                for k in 2..18 {
                    blk[k] = ((row * 17 + b * 11 + k * 7) & 0xff) as u8;
                }
            }
        }
        let mut header_pad = vec![0xA5u8; 64];
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ti_dsv41_eng_pread_{pid}.bin"));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&header_pad).unwrap();
            f.write_all(&tbl).unwrap();
        }
        let ids: Vec<u32> = (0..160).map(|i| ((i * 5 + 3) % 8) as u32).collect();
        let mut ref_out = vec![0.0f32; ids.len() * 256];
        gather_engram_rows_f32(&tbl, 256, &ids, &mut ref_out);

        let f = std::fs::File::open(&path).unwrap();
        let pool = Dsv41CpuPool::new(2);
        let mut pread_out = vec![0.0f32; ids.len() * 256];
        gather_engram_rows_pread(&f, 64, 256, &ids, &mut pread_out, Some(&pool)).unwrap();
        assert_eq!(ref_out, pread_out);
        let _ = std::fs::remove_file(&path);
        let _ = &mut header_pad;
    }
}
