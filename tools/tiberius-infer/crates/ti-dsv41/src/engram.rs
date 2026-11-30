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

pub fn engram_hash_histories(
    cfg: &Dsv41Config,
    engram_idx: usize,
    tok_histories: &[&[i32]],
    out_ids: &mut [u32],
) {
    let n_gram = cfg.ple_ngram_size;
    let n_head = cfg.ple_heads_per_ngram;
    let n_cols = cfg.ple_n_heads;
    assert!(engram_idx < cfg.ple_layers.len());
    assert!(n_gram >= 2);
    let n_tok = tok_histories.len();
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

    for (i, hist) in tok_histories.iter().enumerate() {
        assert!(!hist.is_empty());
        let p = hist.len() - 1;
        let mut c = cid(hist[p]);
        let mut blocked = c == ENGRAM_DEAD;
        slots[0] = if blocked { pad } else { c as u64 };
        for s in 1..n_gram {
            c = if p < s { ENGRAM_DEAD } else { cid(hist[p - s]) };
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

pub fn gather_engram_rows_f32(table_bytes: &[u8], head_dim: usize, row_ids: &[u32], out_f32: &mut [f32]) {
    assert_eq!(head_dim, 256);
    let row_bytes = (head_dim / 32) * 18;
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

pub fn gather_engram_rows_pread(
    file: &File,
    base_off: u64,
    head_dim: usize,
    row_ids: &[u32],
    out_f32: &mut [f32],
    pool: Option<&Dsv41CpuPool>,
) -> io::Result<()> {
    assert_eq!(head_dim, 256);
    const ROW_BYTES: usize = 144;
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
