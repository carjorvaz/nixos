use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use ti_kv::{
    KvDtype, PagedKvPool, SeqKvState, DEFAULT_MAX_SWA_CACHE_BYTES, KV_BLOCK_SIZE,
    MLA_ROW_F16_BYTES, MLA_ROW_Q8_BYTES,
};

use crate::harness::{check_invariant, FaultConfig, SimClock, SimConfig, SimFailure, SimReport, SimRng};

const SUITE: &str = "kv_dst";

fn hy4_is_swa_layout() -> Vec<bool> {
    let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
    (0..42).map(|l| !sparse.contains(&l)).collect()
}

struct SimSeq {
    seq: SeqKvState,
    tokens: Vec<i32>,
}

fn audit_pool_invariants(
    pool: &PagedKvPool,
    active: &[SimSeq],
    scenario: &'static str,
    seed: u64,
    tick: u64,
) -> Result<(), SimFailure> {
    let max_b = pool.max_dsa_blocks;
    let free_ids = pool.free_dsa_block_ids();
    let cached_ids = pool.radix.cached_block_ids();
    let refs = pool.ref_counts();

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        refs.len() == max_b,
        "ref_counts length matches max_dsa_blocks",
        || format!("refs.len()={} max_dsa_blocks={max_b}", refs.len()),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        free_ids.len() == pool.free_dsa_blocks(),
        "free_dsa_block_ids length matches free_dsa_blocks()",
        || format!("free_ids.len()={} free_dsa_blocks={}", free_ids.len(), pool.free_dsa_blocks()),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        cached_ids.len() == pool.radix.num_cached_blocks(),
        "cached_block_ids length matches num_cached_blocks()",
        || format!("cached_ids.len()={} num_cached={}", cached_ids.len(), pool.radix.num_cached_blocks()),
    )?;

    let mut free_set = BTreeSet::new();
    for &bid in &free_ids {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            (bid as usize) < max_b && free_set.insert(bid),
            "free block id in range and unique",
            || format!("duplicate or out-of-range free bid={bid} max={max_b}"),
        )?;
    }

    let mut cached_set = BTreeSet::new();
    for &bid in &cached_ids {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            (bid as usize) < max_b && cached_set.insert(bid),
            "cached block id in range and unique",
            || format!("duplicate or out-of-range cached bid={bid} max={max_b}"),
        )?;
    }

    let mut expected_refs = vec![0u32; max_b];
    let mut active_rings = BTreeSet::new();
    for s in active {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            s.seq.swa_ring_id < pool.max_swa_rings && active_rings.insert(s.seq.swa_ring_id),
            "active swa_ring_id in range and unique",
            || format!("swa_ring_id={} max={}", s.seq.swa_ring_id, pool.max_swa_rings),
        )?;
        let expected_blocks = s.seq.seq_len.div_ceil(KV_BLOCK_SIZE);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            s.seq.block_table.len() == expected_blocks,
            "seq block_table length equals ceil(seq_len / KV_BLOCK_SIZE)",
            || format!("block_table.len()={} expected={expected_blocks} seq_len={}", s.seq.block_table.len(), s.seq.seq_len),
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            s.seq.cached_tokens <= s.seq.seq_len && s.seq.cached_tokens % KV_BLOCK_SIZE == 0,
            "seq cached_tokens aligned and bounded by seq_len",
            || format!("cached_tokens={} seq_len={}", s.seq.cached_tokens, s.seq.seq_len),
        )?;
        let mut seq_seen = BTreeSet::new();
        for &bid in &s.seq.block_table {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                (bid as usize) < max_b && seq_seen.insert(bid),
                "seq block id in range and non-duplicated within sequence",
                || format!("bid={bid} max={max_b}"),
            )?;
            expected_refs[bid as usize] += 1;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        pool.free_swa_rings() + active.len() == pool.max_swa_rings,
        "SWA ring conservation",
        || format!("free_swa={} active={} max_swa={}", pool.free_swa_rings(), active.len(), pool.max_swa_rings),
    )?;

    let mut live_or_cached = 0usize;
    for bid in 0..max_b {
        let b32 = bid as u32;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            refs[bid] == expected_refs[bid],
            "exact block refcount integrity",
            || format!("bid={bid} actual_ref={} expected_ref={}", refs[bid], expected_refs[bid]),
        )?;
        let is_free = free_set.contains(&b32);
        let is_cached = cached_set.contains(&b32);
        let is_active = refs[bid] > 0;
        if is_free {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                !is_active && !is_cached,
                "free block must have refcount==0 and not be in radix",
                || format!("bid={bid} is_free=true ref={} is_cached={is_cached}", refs[bid]),
            )?;
        } else {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                is_active || is_cached,
                "non-free block must be active or cached (zero block leaks)",
                || format!("leaked bid={bid} ref={} is_cached={is_cached}", refs[bid]),
            )?;
            live_or_cached += 1;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        free_set.len() + live_or_cached == max_b,
        "exact page conservation (allocated_or_cached + free == total)",
        || format!("free={} live_or_cached={} total={max_b}", free_set.len(), live_or_cached),
    )?;

    if let Err(err) = pool.check_invariants() {
        return Err(SimFailure::new(
            SUITE,
            scenario,
            seed,
            tick,
            "PagedKvPool::check_invariants",
            err,
        ));
    }

    if let Err(err) = pool.radix.check_invariants(refs) {
        return Err(SimFailure::new(
            SUITE,
            scenario,
            seed,
            tick,
            "radix prefix tree consistency",
            err,
        ));
    }

    Ok(())
}

fn check_dtype_and_vram_layout(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dtype_and_vram_layout";
    let is_swa = hy4_is_swa_layout();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        KvDtype::Fp16.slot_bytes() == MLA_ROW_F16_BYTES && !KvDtype::Fp16.is_q8(),
        "Fp16 dtype properties",
        || format!("slot_bytes={}", KvDtype::Fp16.slot_bytes()),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        KvDtype::Q8.slot_bytes() == MLA_ROW_Q8_BYTES && KvDtype::Q8.is_q8(),
        "Q8 dtype properties",
        || format!("slot_bytes={}", KvDtype::Q8.slot_bytes()),
    )?;
    let pool_q8 = PagedKvPool::new(is_swa.clone(), 512, KvDtype::Q8, 16, 4);
    let pool_f16 = PagedKvPool::new(is_swa, 512, KvDtype::Fp16, 16, 4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        pool_q8.n_dsa_layers == 12 && pool_q8.n_swa_layers == 30,
        "Hy4 12 DSA / 30 SWA layer split",
        || format!("dsa={} swa={}", pool_q8.n_dsa_layers, pool_q8.n_swa_layers),
    )?;
    let exp_q8 = (12 * 16 * KV_BLOCK_SIZE + 30 * 4 * 512) * MLA_ROW_Q8_BYTES;
    let exp_f16 = (12 * 16 * KV_BLOCK_SIZE + 30 * 4 * 512) * MLA_ROW_F16_BYTES;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pool_q8.total_vram_bytes() == exp_q8 && pool_f16.total_vram_bytes() == exp_f16,
        "total_vram_bytes exact calculation",
        || format!("q8={} exp_q8={exp_q8} f16={} exp_f16={exp_f16}", pool_q8.total_vram_bytes(), pool_f16.total_vram_bytes()),
    )?;
    Ok(4)
}

fn run_swa_snapshot_guard_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "swa_snapshot_guard_and_partial_hit";
    let mut rng = SimRng::new(seed ^ 0xA11C_0001);
    let is_swa = hy4_is_swa_layout();
    let max_blocks = rng.range_usize(12, 32);
    let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, max_blocks, 4);
    pool.set_require_swa_snapshots(true);

    let n_blocks = rng.range_usize(3, 6);
    let prompt_len = n_blocks * KV_BLOCK_SIZE;
    let base_tok = rng.range_i32(10, 5000);
    let prompt_a: Vec<i32> = (0..prompt_len).map(|i| base_tok + i as i32).collect();

    let (mut seq_a, swa_init) = pool.allocate_seq(&prompt_a).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "cold allocate_seq", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        seq_a.cached_tokens == 0 && swa_init.is_empty(),
        "cold prefix has zero cached tokens and zero SWA blobs",
        || format!("cached={} swa={}", seq_a.cached_tokens, swa_init.len()),
    )?;
    pool.reserve_positions(&mut seq_a, prompt_len).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "reserve prompt_a", e)
    })?;

    let valid_prefix_blocks = rng.range_usize(1, n_blocks - 1);
    let mut snaps = Vec::new();
    for b in 0..valid_prefix_blocks {
        snaps.push((b, Arc::new(vec![((b + 1) ^ (seed as usize & 0xFF)) as u8; 32])));
    }
    pool.commit_prefix(&seq_a, &prompt_a, &snaps);
    pool.free_seq(seq_a);
    audit_pool_invariants(&pool, &[], scenario, seed, 2)?;

    let short_blocks = rng.range_usize(1, valid_prefix_blocks);
    let mut short_follow = prompt_a[..short_blocks * KV_BLOCK_SIZE + 3].to_vec();
    short_follow.push(999_999);
    let (seq_b, swa_b) = pool.allocate_seq(&short_follow).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 3, "short follow allocate", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        seq_b.cached_tokens == short_blocks * KV_BLOCK_SIZE && swa_b.len() == short_blocks,
        "partial prefix hit returns exact per-block SWA snapshots",
        || format!("cached={} exp={} swa_len={}", seq_b.cached_tokens, short_blocks * KV_BLOCK_SIZE, swa_b.len()),
    )?;
    for b in 0..short_blocks {
        let exp_byte = ((b + 1) ^ (seed as usize & 0xFF)) as u8;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            swa_b[b].0 == b && swa_b[b].1[0] == exp_byte,
            "SWA snapshot blob index and payload integrity",
            || format!("b={b} got_idx={} got_byte={} exp_byte={exp_byte}", swa_b[b].0, swa_b[b].1[0]),
        )?;
    }
    pool.free_seq(seq_b);

    let mut long_follow = prompt_a.clone();
    long_follow.push(777_777);
    let (seq_c, swa_c) = pool.allocate_seq(&long_follow).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "long follow allocate", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        seq_c.cached_tokens == valid_prefix_blocks * KV_BLOCK_SIZE && swa_c.len() == valid_prefix_blocks,
        "missing SWA snapshot clamps prefix hit safely",
        || format!("cached={} exp={} swa_len={}", seq_c.cached_tokens, valid_prefix_blocks * KV_BLOCK_SIZE, swa_c.len()),
    )?;
    pool.free_seq(seq_c);
    audit_pool_invariants(&pool, &[], scenario, seed, 5)?;

    let missing = pool.radix.missing_swa_blocks(&prompt_a);
    let expected_missing: Vec<usize> = (valid_prefix_blocks..n_blocks).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        missing == expected_missing,
        "missing_swa_blocks identifies exact unpopulated blocks",
        || format!("missing={missing:?} expected={expected_missing:?}"),
    )?;

    Ok(7)
}

fn run_duplicate_commit_and_oom_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "duplicate_prefix_commit_evict_and_atomic_oom";
    let mut rng = SimRng::new(seed ^ 0xD00D_0002);
    let is_swa = hy4_is_swa_layout();
    let dup_blocks = rng.range_usize(2, 4);
    let max_blocks = dup_blocks * 3;
    let mut pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, max_blocks, 4);
    let prompt: Vec<i32> = (0..dup_blocks * KV_BLOCK_SIZE)
        .map(|i| (seed as i32 & 0x7FFF) + i as i32 + 1)
        .collect();

    let (mut seq1, _) = pool.allocate_seq(&prompt).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "allocate seq1", e)
    })?;
    let (mut seq2, _) = pool.allocate_seq(&prompt).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "allocate seq2", e)
    })?;
    pool.reserve_positions(&mut seq1, prompt.len()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "reserve seq1", e)
    })?;
    pool.reserve_positions(&mut seq2, prompt.len()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "reserve seq2", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        pool.free_dsa_blocks() == max_blocks - 2 * dup_blocks,
        "concurrent cold duplicates allocate disjoint blocks",
        || format!("free={} exp={}", pool.free_dsa_blocks(), max_blocks - 2 * dup_blocks),
    )?;

    pool.commit_prefix(&seq1, &prompt, &[]);
    pool.commit_prefix(&seq2, &prompt, &[]);
    pool.free_seq(seq1);
    pool.free_seq(seq2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pool.free_dsa_blocks() == max_blocks - dup_blocks && pool.radix.num_cached_blocks() == dup_blocks,
        "duplicate commit returns unindexed copy without ghost leak",
        || format!("free={} cached={} max={max_blocks}", pool.free_dsa_blocks(), pool.radix.num_cached_blocks()),
    )?;
    audit_pool_invariants(&pool, &[], scenario, seed, 2)?;

    let fresh_len = max_blocks * KV_BLOCK_SIZE;
    let fresh: Vec<i32> = (0..fresh_len).map(|i| 500_000 + i as i32).collect();
    let (mut seq3, _) = pool.allocate_seq(&fresh).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 3, "allocate seq3", e)
    })?;
    let slots = pool.reserve_positions(&mut seq3, fresh_len).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 3, "reserve full pool", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        slots.len() == fresh_len && pool.free_dsa_blocks() == 0 && pool.radix.num_cached_blocks() == 0,
        "full pool reservation evicts all cached radix blocks cleanly",
        || format!("slots={} free={} cached={}", slots.len(), pool.free_dsa_blocks(), pool.radix.num_cached_blocks()),
    )?;

    let before_len = seq3.seq_len;
    let before_tbl = seq3.block_table.clone();
    let overflow = pool.reserve_positions(&mut seq3, KV_BLOCK_SIZE);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        overflow.is_err() && seq3.seq_len == before_len && seq3.block_table == before_tbl,
        "OOM reservation fails atomically with no partial mutation",
        || format!("overflow={overflow:?} len_after={} tbl_len={}", seq3.seq_len, seq3.block_table.len()),
    )?;
    pool.free_seq(seq3);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        pool.free_dsa_blocks() == max_blocks && pool.free_swa_rings() == 4,
        "100% block and SWA ring reclamation after free",
        || format!("free_dsa={} free_swa={}", pool.free_dsa_blocks(), pool.free_swa_rings()),
    )?;
    audit_pool_invariants(&pool, &[], scenario, seed, 5)?;
    Ok(6)
}

fn run_chaotic_kv_sim(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "chaotic_paged_kv_dst";
    let mut rng = SimRng::new(seed);
    let faults = FaultConfig::for_seed(seed);
    let mut clock = SimClock::new();

    let is_swa = hy4_is_swa_layout();
    let max_dsa_blocks = rng.range_usize(6, 20);
    let max_swa_rings = rng.range_usize(2, 6);
    let require_swa = rng.chance(1, 2);
    let dtype = if rng.chance(1, 2) { KvDtype::Q8 } else { KvDtype::Fp16 };
    let mut pool = PagedKvPool::new(is_swa, 512, dtype, max_dsa_blocks, max_swa_rings);
    pool.set_require_swa_snapshots(require_swa);

    let n_prefixes = rng.range_usize(3, 8);
    let mut shared_prefixes: Vec<Vec<i32>> = Vec::with_capacity(n_prefixes);
    for p in 0..n_prefixes {
        let len = rng.range_usize(1, 4) * KV_BLOCK_SIZE;
        let base = (p as i32 + 1) * 10_000;
        shared_prefixes.push((0..len).map(|i| base + i as i32).collect());
    }

    let mut committed_swa: BTreeMap<Vec<i32>, u8> = BTreeMap::new();
    let mut active: Vec<SimSeq> = Vec::new();
    let mut trace_hash = seed;
    let mut checks = 0u64;

    for _ in 0..ticks {
        let tick = clock.step();
        let op = rng.next_usize(100);

        if (active.is_empty() && op < 80) || (active.len() < max_swa_rings && op < 30) {
            let mut prompt = if rng.chance(7, 10) {
                let p = &shared_prefixes[rng.next_usize(shared_prefixes.len())];
                let take_blocks = rng.range_usize(1, p.len() / KV_BLOCK_SIZE);
                let mut v = p[..take_blocks * KV_BLOCK_SIZE].to_vec();
                let tail = rng.range_usize(1, KV_BLOCK_SIZE + 5);
                for _ in 0..tail {
                    v.push(rng.range_i32(1, 200));
                }
                v
            } else {
                let len = rng.range_usize(1, 3 * KV_BLOCK_SIZE + 7);
                (0..len).map(|_| rng.range_i32(1, 500)).collect()
            };
            if prompt.is_empty() {
                prompt.push(1);
            }

            match pool.allocate_seq(&prompt) {
                Ok((mut seq, swa_blobs)) => {
                    if require_swa {
                        let win_blocks = (pool.window / KV_BLOCK_SIZE).max(1);
                        let matched_b = seq.cached_tokens / KV_BLOCK_SIZE;
                        let exp_blobs = matched_b.min(win_blocks);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            swa_blobs.len() == exp_blobs,
                            "allocated SWA blobs match trailing matched blocks",
                            || format!("swa_blobs.len()={} exp={exp_blobs} cached={}", swa_blobs.len(), seq.cached_tokens),
                        )?;
                        for (b_idx, blob) in &swa_blobs {
                            let prefix_key = prompt[..(*b_idx + 1) * KV_BLOCK_SIZE].to_vec();
                            if let Some(&exp_tag) = committed_swa.get(&prefix_key) {
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    tick,
                                    blob[0] == exp_tag,
                                    "restored SWA blob tag matches original committed prefix",
                                    || format!("b_idx={b_idx} got={} exp={exp_tag}", blob[0]),
                                )?;
                            }
                        }
                    }

                    let rem = prompt.len() - seq.cached_tokens;
                    let pre_len = seq.seq_len;
                    let pre_tbl = seq.block_table.clone();
                    match pool.reserve_positions(&mut seq, rem) {
                        Ok(slots) => {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                tick,
                                slots.len() == rem && seq.seq_len == prompt.len(),
                                "prefill reserve advances seq_len to prompt.len()",
                                || format!("slots={} rem={rem} seq_len={} prompt={}", slots.len(), seq.seq_len, prompt.len()),
                            )?;
                            for (i, &(dsa_slot, swa_slot)) in slots.iter().enumerate() {
                                let pos = pre_len + i;
                                let expected_swa = seq.swa_ring_id * pool.window + (pos % pool.window);
                                check_invariant(
                                    SUITE,
                                    scenario,
                                    seed,
                                    tick,
                                    dsa_slot < max_dsa_blocks * KV_BLOCK_SIZE && swa_slot == expected_swa,
                                    "reserved physical DSA and SWA slot bounds",
                                    || format!("dsa={dsa_slot} swa={swa_slot} exp_swa={expected_swa}"),
                                )?;
                            }
                            active.push(SimSeq {
                                seq,
                                tokens: prompt,
                            });
                            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(1 + tick);
                        }
                        Err(_) => {
                            check_invariant(
                                SUITE,
                                scenario,
                                seed,
                                tick,
                                seq.seq_len == pre_len && seq.block_table == pre_tbl,
                                "failed prefill reserve leaves SeqKvState untouched",
                                || format!("seq_len={} pre_len={pre_len}", seq.seq_len),
                            )?;
                            pool.free_seq(seq);
                            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(2);
                        }
                    }
                }
                Err(_) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        pool.free_swa_rings() == 0,
                        "allocate_seq fails only when SWA rings exhausted",
                        || format!("free_swa_rings={}", pool.free_swa_rings()),
                    )?;
                }
            }
        } else if !active.is_empty() && op < 58 {
            let idx = rng.next_usize(active.len());
            let spec_k = rng.range_usize(1, 8);
            let before_len = active[idx].seq.seq_len;
            let before_tbl = active[idx].seq.block_table.clone();

            match pool.reserve_positions(&mut active[idx].seq, spec_k) {
                Ok(slots) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        slots.len() == spec_k && active[idx].seq.seq_len == before_len + spec_k,
                        "speculative reserve length matches",
                        || format!("slots={} spec_k={spec_k}", slots.len()),
                    )?;
                    let draft_toks: Vec<i32> = (0..spec_k).map(|_| rng.range_i32(1, 500)).collect();
                    active[idx].tokens.extend_from_slice(&draft_toks);

                    let accept = if rng.chance(faults.reject_draft_pct as u64, 100) {
                        rng.range_usize(0, spec_k)
                    } else {
                        spec_k
                    };
                    let new_len = before_len + accept;
                    if accept < spec_k {
                        pool.rollback_seq(&mut active[idx].seq, new_len);
                        active[idx].tokens.truncate(new_len);
                        let keep_blocks = new_len.div_ceil(KV_BLOCK_SIZE);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            active[idx].seq.seq_len == new_len
                                && active[idx].seq.block_table.len() == keep_blocks
                                && active[idx].seq.block_table[..before_tbl.len().min(keep_blocks)]
                                    == before_tbl[..before_tbl.len().min(keep_blocks)],
                            "rollback_seq restores seq_len, block_table count, and surviving prefix blocks",
                            || format!("new_len={new_len} got_len={} tbl={:?}", active[idx].seq.seq_len, active[idx].seq.block_table),
                        )?;
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(3 + accept as u64);
                    } else {
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(4 + spec_k as u64);
                    }
                }
                Err(_) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        active[idx].seq.seq_len == before_len && active[idx].seq.block_table == before_tbl,
                        "atomic OOM on speculative reserve",
                        || format!("before_len={before_len} after_len={}", active[idx].seq.seq_len),
                    )?;
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(5);
                }
            }
        } else if !active.is_empty() && op < 80 {
            let idx = rng.next_usize(active.len());
            let s = &active[idx];
            let n_full = (s.tokens.len() / KV_BLOCK_SIZE).min(s.seq.block_table.len());
            let mut snaps = Vec::new();
            for b in 0..n_full {
                if !rng.chance(faults.missing_swa_snap_pct as u64, 100) {
                    let prefix_key = s.tokens[..(b + 1) * KV_BLOCK_SIZE].to_vec();
                    let tag = *committed_swa
                        .entry(prefix_key)
                        .or_insert_with(|| ((b as u8).wrapping_mul(17)).wrapping_add(1));
                    snaps.push((b, Arc::new(vec![tag; 16])));
                }
            }
            pool.commit_prefix(&s.seq, &s.tokens, &snaps);
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(6 + n_full as u64);
        } else if !active.is_empty() {
            let idx = rng.next_usize(active.len());
            let s = active.swap_remove(idx);
            if rng.chance(6, 10) {
                let n_full = (s.tokens.len() / KV_BLOCK_SIZE).min(s.seq.block_table.len());
                let mut snaps = Vec::new();
                for b in 0..n_full {
                    let prefix_key = s.tokens[..(b + 1) * KV_BLOCK_SIZE].to_vec();
                    let tag = *committed_swa
                        .entry(prefix_key)
                        .or_insert_with(|| ((b as u8).wrapping_mul(17)).wrapping_add(1));
                    snaps.push((b, Arc::new(vec![tag; 16])));
                }
                pool.commit_prefix(&s.seq, &s.tokens, &snaps);
            }
            pool.free_seq(s.seq);
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(7);
        }

        audit_pool_invariants(&pool, &active, scenario, seed, tick)?;
        checks += 1;
    }

    for s in active.drain(..) {
        pool.free_seq(s.seq);
    }
    let end_tick = clock.step();
    audit_pool_invariants(&pool, &[], scenario, seed, end_tick)?;

    let drain_prompt: Vec<i32> = (0..max_dsa_blocks * KV_BLOCK_SIZE)
        .map(|i| 9_000_000 + i as i32)
        .collect();
    let (mut drain_seq, _) = pool.allocate_seq(&drain_prompt).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, end_tick, "post-sim drain allocate", e)
    })?;
    pool.reserve_positions(&mut drain_seq, drain_prompt.len()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, end_tick, "post-sim full capacity eviction", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        pool.free_dsa_blocks() == 0 && pool.radix.num_cached_blocks() == 0,
        "post-sim eviction reclaims 100% of cached blocks",
        || format!("free={} cached={}", pool.free_dsa_blocks(), pool.radix.num_cached_blocks()),
    )?;
    pool.free_seq(drain_seq);
    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        pool.free_dsa_blocks() == max_dsa_blocks && pool.free_swa_rings() == max_swa_rings,
        "post-sim full reclamation of DSA blocks and SWA rings",
        || format!("free_dsa={} max_dsa={max_dsa_blocks} free_swa={} max_swa={max_swa_rings}", pool.free_dsa_blocks(), pool.free_swa_rings()),
    )?;
    audit_pool_invariants(&pool, &[], scenario, seed, end_tick + 1)?;

    trace_hash = trace_hash
        .wrapping_mul(31)
        .wrapping_add(pool.free_dsa_blocks() as u64);
    Ok((checks + 3, trace_hash))
}

fn run_wave11_long_ctx_radix_and_swa_budget_dst(
    seed: u64,
    is_heavy: bool,
    is_first: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave11_radix_cursor_swa_budget_and_ologn_evict";
    let is_swa = hy4_is_swa_layout();
    let mut checks = 0u64;

    let mut pool = PagedKvPool::new(is_swa.clone(), 512, KvDtype::Q8, 128, 4);
    pool.set_require_swa_snapshots(true);
    let base = ((seed & 0xFFFF) as i32) * 3 + 100;
    let toks64: Vec<i32> = (0..64 * KV_BLOCK_SIZE).map(|i| base + i as i32).collect();

    let (mut seq, init_swa) = pool
        .allocate_seq(&toks64)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "cold allocate 64-blk", e))?;
    let cur0 = pool.cursor_for_ring(seq.swa_ring_id);
    pool.reserve_positions(&mut seq, 40 * KV_BLOCK_SIZE)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "reserve 40 blks", e))?;
    pool.commit_prefix(&seq, &toks64[..40 * KV_BLOCK_SIZE], &[]);
    let cur40 = pool.cursor_for_ring(seq.swa_ring_id);
    let miss_win_40 = pool.missing_swa_blocks_in_window(&seq, &toks64[..40 * KV_BLOCK_SIZE]);
    let exp_win_40: Vec<usize> = (8..40).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        init_swa.is_empty()
            && cur0 == (0, 0)
            && cur40.0 == 40
            && cur40.1 > 0
            && miss_win_40 == exp_win_40,
        "O(delta) ring_cursor advances on DSA-only commit and missing_swa_blocks_in_window isolates active 512-tok window",
        || format!("cur0={cur0:?} cur40={cur40:?} miss={miss_win_40:?}"),
    )?;

    let snaps_40: Vec<(usize, Arc<Vec<u8>>)> = miss_win_40
        .iter()
        .map(|&b| (b, Arc::new(vec![(b & 0xFF) as u8; 64])))
        .collect();
    pool.commit_prefix(&seq, &toks64[..40 * KV_BLOCK_SIZE], &snaps_40);
    let miss_win_40_post = pool.missing_swa_blocks_in_window(&seq, &toks64[..40 * KV_BLOCK_SIZE]);

    pool.reserve_positions(&mut seq, 24 * KV_BLOCK_SIZE)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "reserve +24 blks", e))?;
    pool.commit_prefix(&seq, &toks64, &[]);
    let cur64 = pool.cursor_for_ring(seq.swa_ring_id);
    let miss_win_64 = pool.missing_swa_blocks_in_window(&seq, &toks64);
    let exp_win_64: Vec<usize> = (40..64).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        miss_win_40_post.is_empty()
            && cur64.0 == 64
            && cur64.1 > 0
            && cur64.1 != cur40.1
            && miss_win_64 == exp_win_64,
        "incremental cursor commit preserves prior window SWA blobs and only reports newly crossed window blocks",
        || {
            format!(
                "post40={miss_win_40_post:?} cur64={cur64:?} miss64={miss_win_64:?}"
            )
        },
    )?;

    let ring_id = seq.swa_ring_id;
    pool.rollback_seq(&mut seq, 48 * KV_BLOCK_SIZE);
    let cur_after_rb = pool.cursor_for_ring(ring_id);
    pool.commit_prefix(&seq, &toks64[..48 * KV_BLOCK_SIZE], &[]);
    let cur_after_recommit = pool.cursor_for_ring(ring_id);
    pool.free_seq(seq);
    let cur_after_free = pool.cursor_for_ring(ring_id);

    let mut follow = toks64[..40 * KV_BLOCK_SIZE].to_vec();
    follow.push(base + 999_999);
    let (seq_hit, swa_hit) = pool
        .allocate_seq(&follow)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "allocate prefix hit", e))?;
    let cur_hit = pool.cursor_for_ring(seq_hit.swa_ring_id);
    pool.free_seq(seq_hit);
    audit_pool_invariants(&pool, &[], scenario, seed, 3)?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        cur_after_rb == (0, 0)
            && cur_after_recommit.0 == 48
            && cur_after_free == (0, 0)
            && cur_hit.0 == 40
            && cur_hit.1 > 0
            && swa_hit.len() == 32,
        "rollback_seq and free_seq reset ring_cursors cleanly while prefix hit initializes cursor and 32 window SWA blobs",
        || {
            format!(
                "rb={cur_after_rb:?} recom={cur_after_recommit:?} free={cur_after_free:?} hit={cur_hit:?} swa={}",
                swa_hit.len()
            )
        },
    )?;
    checks += 3;

    let mut budget_pool = PagedKvPool::new(is_swa.clone(), 512, KvDtype::Q8, 64, 2);
    let def_budget_ok = budget_pool.radix.max_swa_cache_bytes() == DEFAULT_MAX_SWA_CACHE_BYTES
        && DEFAULT_MAX_SWA_CACHE_BYTES == 512 * 1024 * 1024;
    let blob_sz = 1024usize;
    let budget_blks = 8usize;
    budget_pool
        .radix
        .set_max_swa_cache_bytes(budget_blks * blob_sz);
    let b_toks: Vec<i32> = (0..20 * KV_BLOCK_SIZE).map(|i| 200_000 + i as i32).collect();
    let (mut b_seq, _) = budget_pool
        .allocate_seq(&b_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "budget allocate", e))?;
    budget_pool
        .reserve_positions(&mut b_seq, b_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "budget reserve", e))?;
    for b in 0..20usize {
        let upto = (b + 1) * KV_BLOCK_SIZE;
        let snap = [(b, Arc::new(vec![(b & 0xFF) as u8; blob_sz]))];
        budget_pool.commit_prefix(&b_seq, &b_toks[..upto], &snap);
    }
    let bytes_after_20 = budget_pool.radix.swa_cache_bytes();
    let dsa_cached_20 = budget_pool.radix.num_cached_blocks();
    let miss_after_20 = budget_pool.radix.missing_swa_blocks(&b_toks);
    let exp_miss_20: Vec<usize> = (0..12).collect();
    budget_pool.radix.set_max_swa_cache_bytes(3 * blob_sz);
    let bytes_after_shrink = budget_pool.radix.swa_cache_bytes();
    let dsa_cached_shrink = budget_pool.radix.num_cached_blocks();
    budget_pool.free_seq(b_seq);
    audit_pool_invariants(&budget_pool, &[], scenario, seed, 4)?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        def_budget_ok
            && bytes_after_20 == budget_blks * blob_sz
            && dsa_cached_20 == 20
            && miss_after_20 == exp_miss_20
            && bytes_after_shrink == 3 * blob_sz
            && dsa_cached_shrink == 20,
        "SWA LRU cache enforces max_swa_cache_bytes by pruning oldest SWA blobs while preserving 100% of DSA prefix blocks",
        || {
            format!(
                "def={def_budget_ok} b20={bytes_after_20} dsa20={dsa_cached_20} miss={miss_after_20:?} bsh={bytes_after_shrink} dsash={dsa_cached_shrink}"
            )
        },
    )?;
    checks += 1;

    let scale_blocks = if is_first {
        65_536usize
    } else if is_heavy {
        16_384usize
    } else {
        256usize
    };
    let mut big_pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, scale_blocks, 2);
    let s1_toks: Vec<i32> = (0..scale_blocks * KV_BLOCK_SIZE)
        .map(|i| 1_000_000 + i as i32)
        .collect();
    let (mut s1, _) = big_pool
        .allocate_seq(&s1_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "scale allocate s1", e))?;
    big_pool
        .reserve_positions(&mut s1, s1_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "scale reserve s1", e))?;
    big_pool.commit_prefix(&s1, &s1_toks, &[]);
    big_pool.free_seq(s1);
    let slots_after_s1 = big_pool.radix.total_node_slots();
    let free_after_s1 = big_pool.radix.free_node_count();

    let s2_toks: Vec<i32> = (0..scale_blocks * KV_BLOCK_SIZE)
        .map(|i| 50_000_000 + i as i32)
        .collect();
    let (mut s2, _) = big_pool
        .allocate_seq(&s2_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "scale allocate s2", e))?;
    big_pool
        .reserve_positions(&mut s2, s2_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "scale reserve s2 (full O(log N) evict)", e))?;
    let free_mid = big_pool.radix.free_node_count();
    big_pool.commit_prefix(&s2, &s2_toks, &[]);
    big_pool.free_seq(s2);
    let slots_after_s2 = big_pool.radix.total_node_slots();
    let free_after_s2 = big_pool.radix.free_node_count();
    let inv_s2 = big_pool.check_invariants();

    let half_blocks = scale_blocks / 2;
    let s3_toks: Vec<i32> = (0..half_blocks * KV_BLOCK_SIZE)
        .map(|i| 90_000_000 + i as i32)
        .collect();
    let (mut s3, _) = big_pool
        .allocate_seq(&s3_toks)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "scale allocate s3", e))?;
    big_pool
        .reserve_positions(&mut s3, s3_toks.len())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "scale reserve s3", e))?;
    let free_half = big_pool.radix.free_node_count();
    let slots_half = big_pool.radix.total_node_slots();
    let inv_half = big_pool.check_invariants();
    big_pool.free_seq(s3);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        slots_after_s1 == scale_blocks + 1
            && free_after_s1 == 0
            && free_mid == scale_blocks
            && slots_after_s2 == scale_blocks + 1
            && free_after_s2 == 0
            && inv_s2.is_ok()
            && free_half == half_blocks
            && slots_half == scale_blocks + 1
            && inv_half.is_ok(),
        "O(log N) evict_lru_leaf and free_nodes freelist recycle 100% of radix slots with zero Vec leak up to 65K blocks",
        || {
            format!(
                "n={scale_blocks} slots=({slots_after_s1},{slots_after_s2},{slots_half}) free=({free_after_s1},{free_mid},{free_after_s2},{free_half}) inv=({inv_s2:?},{inv_half:?})"
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += check_dtype_and_vram_layout(seed)?;
        checks += run_swa_snapshot_guard_scenario(seed)?;
        checks += run_duplicate_commit_and_oom_scenario(seed)?;
        checks += run_wave11_long_ctx_radix_and_swa_budget_dst(seed, is_heavy, idx == 0)?;
        let (sim_checks, trace_hash) = run_chaotic_kv_sim(seed, cfg.ticks)?;
        checks += sim_checks;

        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, trace_hash));
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks + 22;
        report.checks_passed += checks;
    }

    if let Some((seed, expected_hash)) = first_seed_hash {
        let (_, replay_hash) = run_chaotic_kv_sim(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == expected_hash,
            "identical seed produces bit-identical KV DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
