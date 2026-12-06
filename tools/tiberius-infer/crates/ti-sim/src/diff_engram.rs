use ti_engram::{
    dequant_engram_row_scalar, engram_hash, engram_hash_batch, engram_hash_tree,
    engram_partition_range, EngramReader, ENGRAM_MAX_WORKERS, ENGRAM_PARALLEL_MIN_ROWS,
    ENGRAM_ROWS_PER_PAGE, ENGRAM_ROW_BYTES, ENGRAM_ROW_DIM,
};
use ti_format::sha256::sha256;
use ti_format::{EngramCfg, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS, STRATA_PAGE_SIZE};

use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempFileGuard,
};

const SUITE: &str = "diff_engram";

fn independent_engram_hash_oracle(
    cfg: &EngramCfg,
    mod_idx: usize,
    tok: &[i32],
    p0: usize,
    n_pos: usize,
) -> (Vec<u64>, Vec<u8>) {
    let n_cols = cfg.n_cols;
    let n_head = cfg.n_head;
    let n_gram = cfg.n_gram;
    let mut rids = vec![0u64; n_pos * n_cols];
    let mut valid = vec![0u8; n_pos * n_cols];
    let mult = &cfg.mult[mod_idx * n_gram..(mod_idx + 1) * n_gram];
    let primes = &cfg.primes[mod_idx * n_cols..(mod_idx + 1) * n_cols];
    let offs = &cfg.offs[mod_idx * n_cols..(mod_idx + 1) * n_cols];

    let map_cid = |t: i32| -> i32 {
        if t >= 0 && (t as usize) < cfg.token_map.len() {
            cfg.token_map[t as usize]
        } else {
            -1
        }
    };

    for i in 0..n_pos {
        let pos = p0 + i;
        let u0 = map_cid(tok[pos]);
        if u0 < 0 {
            continue;
        }
        let mut cids = vec![cfg.pad_cid as u64; n_gram];
        cids[0] = u0 as u64;
        for g in 1..n_gram {
            if pos < g {
                break;
            }
            let c = map_cid(tok[pos - g]);
            if c < 0 {
                continue;
            }
            cids[g] = c as u64;
        }
        let mut h = cids[0].wrapping_mul(mult[0]);
        for k in 1..n_gram {
            h ^= cids[k].wrapping_mul(mult[k]);
            let col_base = (k - 1) * n_head;
            for head in 0..n_head {
                let c = col_base + head;
                let p = primes[c];
                let off = offs[c] as u64;
                rids[i * n_cols + c] = (h % p) + off;
                valid[i * n_cols + c] = 1;
            }
        }
    }
    (rids, valid)
}

fn make_random_engram_cfg(rng: &mut SimRng) -> EngramCfg {
    let n_mod = 4usize;
    let n_head = 8usize;
    let n_gram = 3usize;
    let n_cols = (n_gram - 1) * n_head;
    let vocab = rng.range_usize(16, 48);
    let pad_id = 2i64;
    let pad_cid = 99i32;
    let mut token_map = Vec::with_capacity(vocab);
    for i in 0..vocab {
        if i == pad_id as usize {
            token_map.push(pad_cid);
        } else if rng.chance(1, 6) {
            token_map.push(-1);
        } else {
            token_map.push(rng.range_i32(10, 500));
        }
    }
    let mult: Vec<u64> = (0..n_mod * n_gram)
        .map(|i| (rng.range_usize(3, 997) as u64) | 1u64 ^ ((i as u64) << 1))
        .collect();
    let prime_pool = [17u64, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79];
    let primes: Vec<u64> = (0..n_mod * n_cols)
        .map(|_| prime_pool[rng.next_usize(prime_pool.len())])
        .collect();
    let mut offs = Vec::with_capacity(n_mod * n_cols);
    let mut cur = 0i64;
    for &p in &primes {
        offs.push(cur);
        cur += (p as i64) + 3;
    }
    EngramCfg {
        n_mod,
        n_cols,
        n_head,
        n_gram,
        pad_id,
        pad_cid,
        token_map,
        layers: vec![1, 11, 21, 31],
        mult,
        primes,
        offs,
        total_rows: Some(cur),
        total_pages: Some((cur as u64).div_ceil(ENGRAM_ROWS_PER_PAGE) as i64),
        module_row_counts: vec![cur / (n_mod as i64); n_mod],
    }
}

fn run_engram_hash_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "engram_hash_and_tree_vs_oracle";
    let mut rng = SimRng::new(seed ^ 0xE116_0001);
    let cfg = make_random_engram_cfg(&mut rng);
    let seq_len = rng.range_usize(6, 24);
    let toks: Vec<i32> = (0..seq_len)
        .map(|_| rng.range_i32(0, cfg.token_map.len() as i32 - 1))
        .collect();
    let mut checks = 0u64;

    for mod_idx in 0..cfg.n_mod {
        let p0 = rng.range_usize(0, seq_len / 2);
        let n_pos = seq_len - p0;
        let mut got_rids = vec![0u64; n_pos * cfg.n_cols];
        let mut got_valid = vec![0u8; n_pos * cfg.n_cols];
        engram_hash(&cfg, mod_idx, &toks, p0, p0 + n_pos, &mut got_rids, &mut got_valid);
        let (exp_rids, exp_valid) = independent_engram_hash_oracle(&cfg, mod_idx, &toks, p0, n_pos);

        check_invariant(
            SUITE,
            scenario,
            seed,
            mod_idx as u64,
            got_valid == exp_valid,
            "engram_hash valid mask matches independent oracle",
            || format!("mod={mod_idx} got={got_valid:?} exp={exp_valid:?}"),
        )?;
        for idx in 0..got_rids.len() {
            if exp_valid[idx] == 1 {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    mod_idx as u64,
                    got_rids[idx] == exp_rids[idx],
                    "engram_hash row id matches independent oracle",
                    || format!("mod={mod_idx} idx={idx} got={} exp={}", got_rids[idx], exp_rids[idx]),
                )?;
            }
        }
        checks += 2;

        if seq_len >= 4 {
            let split = rng.range_usize(2, seq_len - 2);
            let branch_len = (seq_len - split).min(4);
            let tree_toks = &toks[split..split + branch_len];
            let parents: Vec<i8> = (0..branch_len).map(|j| j as i8 - 1).collect();
            let mut t_rids = vec![0u64; branch_len * cfg.n_cols];
            let mut t_valid = vec![0u8; branch_len * cfg.n_cols];
            engram_hash_tree(
                &cfg,
                mod_idx,
                &toks[..split],
                split,
                tree_toks,
                &parents,
                &mut t_rids,
                &mut t_valid,
            );
            let mut lin_rids = vec![0u64; branch_len * cfg.n_cols];
            let mut lin_valid = vec![0u8; branch_len * cfg.n_cols];
            engram_hash(&cfg, mod_idx, &toks, split, split + branch_len, &mut lin_rids, &mut lin_valid);
            check_invariant(
                SUITE,
                scenario,
                seed,
                mod_idx as u64 + 10,
                t_valid == lin_valid && t_rids == lin_rids,
                "engram_hash_tree matches linear engram_hash along chain",
                || format!("mod={mod_idx} split={split} branch_len={branch_len}"),
            )?;
            checks += 1;
        }
    }
    Ok(checks)
}

fn run_engram_reader_parity(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "engram_reader_seed_hit_and_fsdax_dequant_parity";
    let mut rng = SimRng::new(seed ^ 0xE116_0002);
    let n_pages = 2u64;
    let n_rows = n_pages * ENGRAM_ROWS_PER_PAGE;
    let mut shard = vec![0u8; (1 + n_pages as usize) * STRATA_PAGE_SIZE];
    shard[0..8].copy_from_slice(&STRATA_MAGIC);
    shard[12..14].copy_from_slice(&(StrataProfile::EngramShard as u16).to_le_bytes());
    shard[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());

    let mut row_scales = Vec::with_capacity(n_rows as usize);
    let mut row_quants = Vec::with_capacity(n_rows as usize);
    for row in 0..n_rows {
        let page = row / ENGRAM_ROWS_PER_PAGE;
        let in_page = row % ENGRAM_ROWS_PER_PAGE;
        let off = STRATA_PAGE_SIZE
            + (page as usize) * STRATA_PAGE_SIZE
            + (in_page as usize) * ENGRAM_ROW_BYTES;
        let scale = 0.05f32 + rng.next_f32() * 1.5;
        shard[off..off + 4].copy_from_slice(&scale.to_le_bytes());
        let mut qs = [0i8; ENGRAM_ROW_DIM];
        for k in 0..ENGRAM_ROW_DIM {
            let q = rng.range_i32(-127, 127) as i8;
            qs[k] = q;
            shard[off + 4 + k] = q as u8;
        }
        row_scales.push(scale);
        row_quants.push(qs);
    }

    let sec4_sha = sha256(&shard[STRATA_PAGE_SIZE..]);
    let s4_hdr = 0x10 + 4 * 64;
    shard[s4_hdr..s4_hdr + 8].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 8..s4_hdr + 16].copy_from_slice(&(n_pages * STRATA_PAGE_SIZE as u64).to_le_bytes());
    shard[s4_hdr + 16..s4_hdr + 48].copy_from_slice(&sec4_sha);

    let seeded_row = rng.next_usize(n_rows as usize) as u64;
    let miss_row = (seeded_row + 7) % n_rows;
    let dead_row = (seeded_row + 13) % n_rows;

    let mut trunk = vec![0u8; 2 * STRATA_PAGE_SIZE];
    trunk[0..8].copy_from_slice(&STRATA_MAGIC);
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
    let data_off = 128usize;
    let seed_page = (seeded_row / ENGRAM_ROWS_PER_PAGE) as usize;
    let seed_in_page = (seeded_row % ENGRAM_ROWS_PER_PAGE) as usize;
    let seed_off = STRATA_PAGE_SIZE + seed_page * STRATA_PAGE_SIZE + seed_in_page * ENGRAM_ROW_BYTES;
    let seed_bytes = shard[seed_off..seed_off + ENGRAM_ROW_BYTES].to_vec();
    s2[data_off..data_off + ENGRAM_ROW_BYTES].copy_from_slice(&seed_bytes);

    let shard_guard = TempFileGuard::new("engram_shard", seed, "strata");
    let trunk_guard = TempFileGuard::new("engram_trunk", seed, "strata");
    std::fs::write(shard_guard.path(), &shard).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write shard", e.to_string())
    })?;
    std::fs::write(trunk_guard.path(), &trunk).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "write trunk", e.to_string())
    })?;

    let trunk_sf = StrataFile::open(trunk_guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "open synthetic trunk", e.to_string())
    })?;
    let reader = EngramReader::open(shard_guard.path(), Some(&trunk_sf)).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "open EngramReader", e.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        reader.total_pages() == n_pages && reader.seed_rows() == 1,
        "EngramReader page count and seed count match",
        || format!("pages={} seed_rows={}", reader.total_pages(), reader.seed_rows()),
    )?;

    let query_ids = [seeded_row, miss_row, dead_row];
    let valid = [1u8, 1u8, 0u8];
    let mut out_f32 = vec![0.0f32; 3 * ENGRAM_ROW_DIM];
    let stats = reader
        .fetch_and_dequant_f32(&query_ids, &valid, &mut out_f32)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "fetch_and_dequant_f32", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        stats.seed_hits == 1 && stats.fsdax_misses == 1,
        "EngramReader tracks exact seed hit and fsdax miss",
        || format!("hits={} misses={}", stats.seed_hits, stats.fsdax_misses),
    )?;

    let mut scalar_ref = vec![0.0f32; ENGRAM_ROW_DIM];
    dequant_engram_row_scalar(&seed_bytes, &mut scalar_ref);
    for k in 0..ENGRAM_ROW_DIM {
        let exp_seed = (row_scales[seeded_row as usize] as f64) * (row_quants[seeded_row as usize][k] as f64);
        let exp_miss = (row_scales[miss_row as usize] as f64) * (row_quants[miss_row as usize][k] as f64);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            4,
            "seeded row dequant vs f64 oracle",
            out_f32[k] as f64,
            exp_seed,
            1e-5,
            1e-6,
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            out_f32[k].to_bits() == scalar_ref[k].to_bits(),
            "seeded row matches dequant_engram_row_scalar bit-exact",
            || format!("k={k} got={} scalar={}", out_f32[k], scalar_ref[k]),
        )?;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            5,
            "fsdax miss row dequant vs f64 oracle",
            out_f32[ENGRAM_ROW_DIM + k] as f64,
            exp_miss,
            1e-5,
            1e-6,
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            out_f32[2 * ENGRAM_ROW_DIM + k] == 0.0,
            "invalid mask zeroes output row",
            || format!("k={k} got={}", out_f32[2 * ENGRAM_ROW_DIM + k]),
        )?;
    }

    for &n_q in &[3usize, 17, 64] {
        let mut rids = Vec::with_capacity(n_q);
        for i in 0..n_q {
            rids.push(if i % 7 == 0 {
                seeded_row
            } else {
                rng.next_usize(n_rows as usize) as u64
            });
        }
        let mut raw_full = vec![0u8; n_q * ENGRAM_ROW_BYTES];
        let full_stats = reader
            .fetch_raw(&rids, &mut raw_full)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + n_q as u64, "fetch_raw", e))?;
        let mut raw_part = vec![0u8; n_q * ENGRAM_ROW_BYTES];
        let mut sum_hits = 0usize;
        let mut sum_misses = 0usize;
        let mut sum_lookups = 0usize;
        let n_workers = 4usize;
        for tid in 0..n_workers {
            let (st, en) = engram_partition_range(n_q, tid, n_workers);
            let ps = reader
                .fetch_raw_range(&rids, &mut raw_part, st, en)
                .map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 20 + tid as u64, "fetch_raw_range", e)
                })?;
            sum_hits += ps.seed_hits;
            sum_misses += ps.fsdax_misses;
            sum_lookups += ps.lookups;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            30 + n_q as u64,
            raw_part == raw_full
                && sum_hits == full_stats.seed_hits
                && sum_misses == full_stats.fsdax_misses
                && sum_lookups == full_stats.lookups,
            "fetch_raw_range across engram_partition_range matches fetch_raw bit-exact",
            || {
                format!(
                    "n_q={n_q} hits={sum_hits}/{} misses={sum_misses}/{}",
                    full_stats.seed_hits, full_stats.fsdax_misses
                )
            },
        )?;
    }
    let bad_ids = [seeded_row, n_rows];
    let mut bad_buf = vec![0u8; bad_ids.len() * ENGRAM_ROW_BYTES];
    check_invariant(
        SUITE,
        scenario,
        seed,
        99,
        reader.fetch_raw(&bad_ids, &mut bad_buf).is_err()
            && reader.fetch_raw_range(&bad_ids, &mut bad_buf, 1, 2).is_err(),
        "out-of-range engram row id returns deterministic Err on fetch_raw and fetch_raw_range",
        || format!("n_rows={n_rows} did not error"),
    )?;

    Ok(9)
}

fn run_engram_batch_and_partition_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "engram_hash_batch_and_partition_range_diff";
    let mut rng = SimRng::new(seed ^ 0xE116_8A7C);
    let cfg = make_random_engram_cfg(&mut rng);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        ENGRAM_PARALLEL_MIN_ROWS == 4096 && ENGRAM_MAX_WORKERS == 8,
        "Wave-8B Engram parallel constants match contract",
        || format!("min={} max_w={}", ENGRAM_PARALLEL_MIN_ROWS, ENGRAM_MAX_WORKERS),
    )?;
    checks += 1;

    for &n_rows in &[0usize, 1, 7, 16, 255, 256, 257, 512, 4095, 4096, 4097] {
        for n_w in 1..=ENGRAM_MAX_WORKERS {
            let mut prev_end = 0usize;
            let mut min_len = usize::MAX;
            let mut max_len = 0usize;
            let mut ok = true;
            for tid in 0..n_w {
                let (st, en) = engram_partition_range(n_rows, tid, n_w);
                if st != prev_end || en < st || en > n_rows {
                    ok = false;
                }
                let len = en - st;
                min_len = min_len.min(len);
                max_len = max_len.max(len);
                prev_end = en;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                ((n_rows << 4) | n_w) as u64,
                ok && prev_end == n_rows && max_len - min_len <= 1,
                "engram_partition_range forms exact balanced disjoint cover of 0..n_rows",
                || format!("n_rows={n_rows} n_w={n_w} prev_end={prev_end} min={min_len} max={max_len}"),
            )?;
        }
    }
    checks += 2;

    let batch_m = rng.range_usize(4, 16);
    let mut hists: Vec<Vec<i32>> = Vec::with_capacity(batch_m);
    let mut positions: Vec<u32> = Vec::with_capacity(batch_m);
    for i in 0..batch_m {
        let len = rng.range_usize(1, 20);
        let mut h = Vec::with_capacity(len);
        for _ in 0..len {
            if rng.chance(1, 7) {
                h.push(-5);
            } else if rng.chance(1, 7) {
                h.push(cfg.token_map.len() as i32 + 9);
            } else {
                h.push(rng.range_i32(0, cfg.token_map.len() as i32 - 1));
            }
        }
        let pos = match i {
            0 => 0usize,
            1 if len >= 2 => 1usize,
            _ => rng.next_usize(len),
        };
        hists.push(h);
        positions.push(pos as u32);
    }
    let hist_refs: Vec<&[i32]> = hists.iter().map(|v| v.as_slice()).collect();

    for mod_idx in 0..cfg.n_mod {
        let mut batch_rids = vec![0u64; batch_m * cfg.n_cols];
        let mut batch_valid = vec![0u8; batch_m * cfg.n_cols];
        engram_hash_batch(
            &cfg,
            mod_idx,
            &hist_refs,
            &positions,
            &mut batch_rids,
            &mut batch_valid,
        );
        let mut ref_rids = vec![0u64; batch_m * cfg.n_cols];
        let mut ref_valid = vec![0u8; batch_m * cfg.n_cols];
        for i in 0..batch_m {
            let p = positions[i] as usize;
            let base = i * cfg.n_cols;
            engram_hash(
                &cfg,
                mod_idx,
                hist_refs[i],
                p,
                p + 1,
                &mut ref_rids[base..base + cfg.n_cols],
                &mut ref_valid[base..base + cfg.n_cols],
            );
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + mod_idx as u64,
            batch_rids == ref_rids && batch_valid == ref_valid,
            "engram_hash_batch matches looped single-position engram_hash bit-exact",
            || format!("mod={mod_idx} batch_m={batch_m}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let mut checks = 0u64;
        checks += run_engram_hash_diff(seed)?;
        checks += run_engram_batch_and_partition_diff(seed)?;
        if idx < cfg.heavy_seeds().len() {
            checks += run_engram_reader_parity(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 8;
        report.checks_passed += checks;
    }

    Ok(report)
}
