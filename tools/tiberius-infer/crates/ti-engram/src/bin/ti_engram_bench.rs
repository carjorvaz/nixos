//! `ti-engram-bench`: Real-shard Engram hash + MAP_SHARED fsdax gather + Q8 dequant benchmark.
//!
//! Usage:
//!   ti-engram-bench --trunk /optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata \
//!                   --engram /optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata \
//!                   --tokens 1024 --reps 7
//!   ti-engram-bench --synthetic

use std::path::PathBuf;
use std::time::Instant;
use ti_engram::{
    engram_hash, EngramReader, ENGRAM_COLS, ENGRAM_MODULES, ENGRAM_PAGE, ENGRAM_ROW_BYTES,
    ENGRAM_ROW_DIM, ENGRAM_ROWS_PER_PAGE,
};
use ti_format::{
    parse_engram_cfg_json,
    sha256::{format_hex, sha256},
    EngramCfg, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE,
};

fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn build_synthetic_pair(dir: &std::path::Path) -> (PathBuf, PathBuf, EngramCfg) {
    let total_pages = 256usize;
    let total_rows = total_pages * ENGRAM_ROWS_PER_PAGE as usize;
    let mut shard = vec![0u8; (1 + total_pages) * STRATA_PAGE_SIZE];
    shard[0..8].copy_from_slice(&STRATA_MAGIC);
    shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
    shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());

    for row in 0..total_rows {
        let page = row / ENGRAM_ROWS_PER_PAGE as usize;
        let in_page = row % ENGRAM_ROWS_PER_PAGE as usize;
        let off = STRATA_PAGE_SIZE + page * STRATA_PAGE_SIZE + in_page * ENGRAM_ROW_BYTES;
        let scale = 0.05f32 + ((row % 31) as f32) * 0.01;
        shard[off..off + 4].copy_from_slice(&scale.to_le_bytes());
        for k in 0..ENGRAM_ROW_DIM {
            shard[off + 4 + k] = (((row + k) % 127) as i8 - 63) as u8;
        }
    }
    let sec4_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
    let s4_hdr = 0x10 + 4 * 64;
    shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 8..s4_hdr + 16].copy_from_slice(&(total_pages as u64).to_le_bytes());
    shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&sec4_sha);

    let mut trunk = vec![0u8; 2 * STRATA_PAGE_SIZE];
    trunk[0..8].copy_from_slice(&STRATA_MAGIC);
    trunk[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
    trunk[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
    trunk[0x190..0x1B0].copy_from_slice(&sec4_sha);

    let pid = std::process::id();
    let shard_path = dir.join(format!("ti_engram_bench_shard_{pid}.strata"));
    let trunk_path = dir.join(format!("ti_engram_bench_trunk_{pid}.strata"));
    std::fs::write(&shard_path, &shard).unwrap();
    std::fs::write(&trunk_path, &trunk).unwrap();

    let cfg = EngramCfg {
        n_mod: ENGRAM_MODULES,
        n_cols: ENGRAM_COLS,
        n_head: 8,
        n_gram: 3,
        pad_id: 2,
        pad_cid: 2,
        token_map: (0..256).collect(),
        layers: vec![1, 11, 21, 31],
        mult: vec![
            6364136223846793005,
            1442695040888963407,
            2685821657736338717,
            11400714819323198485,
            14029467366897019727,
            1609587929392839161,
            9650029242287828579,
            2870177450012600261,
            3935559000370003845,
            4768777513237032717,
            845897321,
            1234567891,
        ],
        primes: vec![251; 64],
        offs: (0..64)
            .map(|i| ((i / 16) * (total_rows / 4)) as i64)
            .collect(),
        total_rows: Some(total_rows as i64),
        total_pages: Some(total_pages as i64),
        module_row_counts: vec![(total_rows / 4) as i64; 4],
    };
    (trunk_path, shard_path, cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut trunk_path: Option<PathBuf> = None;
    let mut engram_path: Option<PathBuf> = None;
    let mut n_tokens = 1024usize;
    let mut reps = 7usize;
    let mut synthetic = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trunk" => {
                i += 1;
                trunk_path = Some(PathBuf::from(&args[i]));
            }
            "--engram" => {
                i += 1;
                engram_path = Some(PathBuf::from(&args[i]));
            }
            "--tokens" => {
                i += 1;
                n_tokens = args[i].parse().expect("valid --tokens");
            }
            "--reps" => {
                i += 1;
                reps = args[i].parse().expect("valid --reps");
            }
            "--synthetic" => synthetic = true,
            "-h" | "--help" => {
                println!("Usage: ti-engram-bench --trunk SQ128.strata --engram Engram-Q8.strata [--tokens 1024] [--reps 7]");
                println!("       ti-engram-bench --synthetic [--tokens 1024] [--reps 7]");
                return;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let (t_path, e_path, trunk_sf, cfg, cleanup) = if synthetic {
        let dir = std::env::temp_dir();
        let (tp, ep, c) = build_synthetic_pair(&dir);
        let tsf = StrataFile::open(&tp).expect("open synthetic trunk .strata");
        (tp, ep, tsf, c, true)
    } else {
        let tp = trunk_path.expect("--trunk is required (or pass --synthetic)");
        let ep = engram_path.expect("--engram is required (or pass --synthetic)");
        let tsf = StrataFile::open(&tp).expect("open trunk .strata");
        let c = if !tsf.manifest_json().is_empty() {
            parse_engram_cfg_json(tsf.manifest_json()).expect("parse trunk engram_meta")
        } else {
            let esf = StrataFile::open(&ep).expect("open engram .strata");
            esf.parse_engram_cfg().expect("parse engram shard meta")
        };
        (tp, ep, tsf, c, false)
    };

    let reader = EngramReader::open(&e_path, Some(&trunk_sf)).expect("open EngramReader");
    println!(
        "Engram pairing VERIFIED: engram_shard_sha256 == sections[4].sha256 = {}",
        format_hex(reader.shard_sec4_sha256())
    );
    println!(
        "Engram shard mapped: {} pages ({:.2} GiB) | max_row={} | Section-2 seed rows={}",
        reader.total_pages(),
        (reader.total_pages() * ENGRAM_PAGE) as f64 / (1024.0 * 1024.0 * 1024.0),
        reader.max_row(),
        reader.seed_rows()
    );

    // Build deterministic active token sequence using valid entries in token_map.
    let valid_tokens: Vec<i32> = cfg
        .token_map
        .iter()
        .enumerate()
        .filter_map(|(id, &cid)| if cid >= 0 { Some(id as i32) } else { None })
        .take(4096)
        .collect();
    assert!(!valid_tokens.is_empty(), "no valid tokens in token_map");
    let mut tokens = Vec::with_capacity(n_tokens);
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..n_tokens {
        prng = prng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let idx = ((prng >> 32) as usize) % valid_tokens.len();
        tokens.push(valid_tokens[idx]);
    }

    // Pre-hash all 4 modules once to separate hashing cost, and also measure end-to-end (hash + gather + dequant).
    let lookups_per_tok = cfg.n_mod * cfg.n_cols; // 64
    let total_lookups = n_tokens * lookups_per_tok;
    let mut all_row_ids = vec![0u64; total_lookups];
    let mut all_valid = vec![0u8; total_lookups];
    let mut out_f32 = vec![0.0f32; total_lookups * ENGRAM_ROW_DIM];

    for m in 0..cfg.n_mod {
        let base = m * n_tokens * cfg.n_cols;
        engram_hash(
            &cfg,
            m,
            &tokens,
            0,
            n_tokens,
            &mut all_row_ids[base..base + n_tokens * cfg.n_cols],
            &mut all_valid[base..base + n_tokens * cfg.n_cols],
        );
    }

    // Warmup
    let stats = reader
        .fetch_and_dequant_f32(&all_row_ids, &all_valid, &mut out_f32)
        .expect("warmup fetch_and_dequant_f32");

    // 1. Batch / prefill-style (n_tokens x 64 lookups)
    let mut e2e_ms = Vec::with_capacity(reps);
    let mut gather_ms = Vec::with_capacity(reps);
    let mut checksum = 0.0f64;
    for _ in 0..reps {
        let t0 = Instant::now();
        for m in 0..cfg.n_mod {
            let base = m * n_tokens * cfg.n_cols;
            engram_hash(
                &cfg,
                m,
                &tokens,
                0,
                n_tokens,
                &mut all_row_ids[base..base + n_tokens * cfg.n_cols],
                &mut all_valid[base..base + n_tokens * cfg.n_cols],
            );
        }
        let t1 = Instant::now();
        reader
            .fetch_and_dequant_f32(&all_row_ids, &all_valid, &mut out_f32)
            .expect("bench fetch_and_dequant_f32");
        let t2 = Instant::now();
        gather_ms.push((t2 - t1).as_secs_f64() * 1000.0);
        e2e_ms.push((t2 - t0).as_secs_f64() * 1000.0);
        checksum += out_f32[0] as f64 + out_f32[out_f32.len() - 1] as f64;
    }

    let med_gather_ms = median_f64(gather_ms);
    let med_e2e_ms = median_f64(e2e_ms);
    println!(
        "Batch ({n_tokens} tokens, {total_lookups} lookups, seed_hits={} misses={}):",
        stats.seed_hits, stats.fsdax_misses
    );
    println!(
        "  Gather+Dequant (MAP_SHARED fsdax): {:.3} ms ({:.2} us/tok, {:.2} M rows/s)",
        med_gather_ms,
        (med_gather_ms * 1000.0) / n_tokens as f64,
        (total_lookups as f64 / 1e6) / (med_gather_ms * 1e-3)
    );
    println!(
        "  End-to-End (Hash+Gather+Dequant):  {:.3} ms ({:.2} us/tok, checksum={:.3e})",
        med_e2e_ms,
        (med_e2e_ms * 1000.0) / n_tokens as f64,
        checksum
    );

    // 2. Single-token decode step simulation (1 token = 4 modules x 16 = 64 lookups across rotating positions)
    let mut step_us = Vec::with_capacity(256);
    let mut step_rids = vec![0u64; cfg.n_cols];
    let mut step_valid = vec![0u8; cfg.n_cols];
    let mut step_out = vec![0.0f32; cfg.n_cols * ENGRAM_ROW_DIM];
    for pos in 2..(2 + 256).min(n_tokens) {
        let t0 = Instant::now();
        for m in 0..cfg.n_mod {
            engram_hash(&cfg, m, &tokens, pos, pos + 1, &mut step_rids, &mut step_valid);
            reader
                .fetch_and_dequant_f32(&step_rids, &step_valid, &mut step_out)
                .expect("decode step gather");
        }
        step_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let med_step_us = median_f64(step_us);
    println!("c=1 Decode step (64 lookups across 4 modules): median {med_step_us:.2} us/tok");

    if cleanup {
        let _ = std::fs::remove_file(&t_path);
        let _ = std::fs::remove_file(&e_path);
    }
}
