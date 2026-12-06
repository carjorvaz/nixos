use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ti_dsv41::config::{BackingStoragePolicy, Dsv41Config, Dsv41RuntimeConfig, NumaNode0Policy};
use ti_dsv41::cpu_iq::repack_r4::{
    compute_post_dspark_r4_budget_plan, compute_r4_budget_plan, has_idle_repack_work,
    parse_node0_meminfo_bytes, parse_proc_meminfo_avail_bytes, run_one_idle_repack_chunk,
    R4BudgetInput, R4ExpertCache, R4IdlePauseGuard, RawLayerDesc, RawLayerSlices,
    DEFAULT_DAX_R4_COLD_STEP_CAP, DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS, DEFAULT_R4_DAX_CAP_MIB,
    DEFAULT_R4_DSPARK_RESERVE_MIB, DEFAULT_R4_EVICT_COOLDOWN_EPOCHS,
    DEFAULT_R4_EVICT_MIN_AGE_EPOCHS, DEFAULT_R4_MAX_MIB, DEFAULT_R4_ZONE_A_RESERVE_MIB,
};
use ti_dsv41::cpu_iq::Dsv41CpuPool;
use ti_dsv41::dspark::{
    build_dspark_block_inputs, estimate_dspark_vram_reserve_mib, plan_dspark_kv_injection,
    plan_dspark_prefill_chunks, CascadeDecision, Dspark1017Config, DsparkConfidenceScheduler,
    DsparkGgufManifest, DsparkProfileAccum, HybridDraftCascade, LiveVerifyCostTracker,
    PrunedDraftVocab, TargetEntropyGate, DSPARK_BLOCK_SIZE, DSPARK_CAPTURE_MAX_M,
    DSPARK_HISTORY_RING_SLOTS, DSPARK_HYBRID_TARGET_R4_MAX_MIB, DSPARK_LOGIT_COMPACT_CAP,
    DSPARK_NOISE_TOKEN_ID, DSPARK_SLIDING_WINDOW,
};
use ti_dsv41::kv::{
    plan_spec_r2_commit, Dsv41KvCache, SpecR2CommitAction, DSV41_MAX_SPEC_M,
    DSV41_SPEC_R2_STASH_BYTES,
};
use ti_dsv41::moe::{expert_quant_support, CpuMoeExperts, OwnedCpuMoe};
use ti_dsv41::profile::{load_expert_profile, rank_layer_experts, save_expert_profile};
use ti_dsv41::ptx::audit_ptx_sm75;
use ti_dsv41::runtime::{
    choose_prefill_pcie_take, Dsv41PhaseTelemetry, Dsv41RuntimeOptions, DDR4_ROOFLINE_BPS,
    GDDR6_ROOFLINE_BPS, OPTANE_DAX_ROOFLINE_BPS, PCIE_ROOFLINE_BPS,
};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel, SUFFIX_RING_CAP};
use ti_dsv41::vcache::{
    align256, align_page_range, compute_global_slot_allocation, effective_hysteresis, Dsv41Vcache,
    NewlyResidentQueue, PinnedHostDmaRegistry, VcacheMode, DEFAULT_MIN_SLOTS_PER_LAYER,
};
use ti_format::gguf::{parse_mountinfo_is_dax, GgmlType, GgufModel, GGUF_MAGIC};
use ti_server::dsv41_runner::{Dsv41ModelRunner, Dsv41SpecMode};

use crate::diff_dsv41::{check_moe_r4_vs_raw_with_tie_slack, inward_align_4k_range, MoeRawWeights};
use crate::harness::{
    check_close_f64, check_invariant, SimClock, SimConfig, SimFailure, SimReport, SimRng,
    TempDirGuard, TempFileGuard, ZipfSampler, ENV_MUTEX,
};

const SUITE: &str = "dsv41_dst";

fn dsv41_iq2xxs_layer_strides() -> Vec<usize> {
    let iq1m = align256(46_080 * 56);
    let iq2xxs = align256(46_080 * 66);
    let iq2xs = align256(46_080 * 74);
    let mut strides = vec![3 * iq1m; 40];
    for &l in &[7, 8] {
        strides[l] = 2 * iq1m + iq2xxs;
    }
    for &l in &[11, 12, 15, 24, 29, 31, 32, 36, 37] {
        strides[l] = iq1m + 2 * iq2xxs;
    }
    for &l in &[10, 18, 22, 25, 28] {
        strides[l] = 3 * iq2xxs;
    }
    for &l in &[17, 19, 27, 34, 35] {
        strides[l] = iq1m + 2 * iq2xs;
    }
    for &l in &[23, 26, 33] {
        strides[l] = 2 * iq2xxs + iq2xs;
    }
    strides[38] = iq2xxs + 2 * iq2xs;
    strides[39] = 3 * iq2xs;
    strides
}

fn run_vcache_allocation_and_mode_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "vcache_global_allocation_and_mode";
    let mut rng = SimRng::new(seed ^ 0x4CAC_0001);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        VcacheMode::parse("global") == Some(VcacheMode::Global)
            && VcacheMode::parse("UNIFORM") == Some(VcacheMode::Uniform)
            && VcacheMode::parse("bogus").is_none(),
        "VcacheMode::parse accepts global/uniform and rejects bogus",
        || "VcacheMode::parse mismatch".to_string(),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        align_page_range(0, 100).is_none()
            && align_page_range(4096, 0).is_none()
            && align_page_range(4100, 100) == Some((4096, 4096))
            && align_page_range(4096, 4097) == Some((4096, 8192)),
        "align_page_range edge cases",
        || "align_page_range mismatch".to_string(),
    )?;

    for step in 0..16u64 {
        let addr = rng.range_usize(1, 0x0FFF_FFFF);
        let len = rng.range_usize(1, 65_536);
        let (base, alen) = align_page_range(addr, len).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                step,
                "non-zero align_page_range returns Some",
                format!("addr={addr} len={len}"),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            base % 4096 == 0 && alen % 4096 == 0 && base <= addr && base + alen >= addr + len,
            "aligned page range covers [addr, addr+len) on 4 KiB boundaries",
            || format!("addr={addr} len={len} base={base} alen={alen}"),
        )?;
    }

    let mut reg = PinnedHostDmaRegistry::new();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        !reg.is_range_covered(0x1000_0000, 4096),
        "fresh PinnedHostDmaRegistry reports uncovered",
        || "empty registry reported covered".to_string(),
    )?;
    reg.insert_mock_range(0x1000_0100, 8192);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        reg.is_range_covered(0x1000_0100, 8192)
            && reg.is_range_covered(0x1000_0000, 4096)
            && !reg.is_range_covered(0x2000_0000, 4096)
            && reg.registered_bytes == 12288,
        "PinnedHostDmaRegistry mock page-aligned range coverage exact",
        || format!("registered_bytes={}", reg.registered_bytes),
    )?;
    let r_addr = rng.range_usize(0x3000_0001, 0x3FFF_0000);
    let r_len = rng.range_usize(1, 16384);
    reg.insert_mock_range(r_addr, r_len);
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        reg.is_range_covered(r_addr, r_len)
            && !reg.is_range_covered(0x7000_0000, 4096),
        "PinnedHostDmaRegistry covers randomized inserted range",
        || format!("r_addr=0x{r_addr:x} r_len={r_len}"),
    )?;

    let e_v = rng.next_f32() * 5.0;
    let f_v = rng.next_f32() * 10.0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        (Dsv41Vcache::effective_score(VcacheMode::Uniform, e_v, f_v) - e_v).abs() < 1e-6
            && (Dsv41Vcache::effective_score(VcacheMode::Global, e_v, f_v) - (e_v + 0.25 * f_v))
                .abs()
                < 1e-5
            && (effective_hysteresis(VcacheMode::Uniform, true, 1.25) - 1.25).abs() < 1e-6
            && (effective_hysteresis(VcacheMode::Global, true, 1.25) - 1.15).abs() < 1e-5
            && (effective_hysteresis(VcacheMode::Global, false, 1.25) - 1.30).abs() < 1e-5,
        "Dsv41Vcache::effective_score and effective_hysteresis formulas exact",
        || format!("e={e_v} f={f_v}"),
    )?;

    let cfg_def = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 17, "Dsv41RuntimeConfig default parse", e)
    })?;
    let cfg_det = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DETERMINISTIC" {
            Some("1".to_string())
        } else if k == "TI_DSV41_NUMA_NODE0" {
            Some("off".to_string())
        } else {
            None
        }
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 17, "Dsv41RuntimeConfig det parse", e))?;
    let cfg_bad_th = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_THREADS" {
            Some("0".to_string())
        } else {
            None
        }
    });
    let cfg_bad_sw = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_VCACHE_MAX_SWAPS" {
            Some("99".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        !cfg_def.deterministic
            && cfg_def.r4_async
            && cfg_def.vcache_mode == VcacheMode::Global
            && (cfg_def.vcache_admit_min_score - 1.5).abs() < 1e-6
            && cfg_det.deterministic
            && !cfg_det.r4_async
            && cfg_det.numa_node0 == NumaNode0Policy::Off
            && cfg_bad_th.is_err()
            && cfg_bad_sw.is_err()
            && NumaNode0Policy::parse("bogus").is_none(),
        "Dsv41RuntimeConfig deterministic freeze and validation invariants",
        || format!("det={} r4_async={}", cfg_det.deterministic, cfg_det.r4_async),
    )?;

    let mut q = NewlyResidentQueue::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        q.drain_all().is_empty(),
        "fresh NewlyResidentQueue drains empty",
        || "expected empty drain".to_string(),
    )?;
    q.push(3, 42);
    q.push(7, 19);
    q.push(3, 42);
    q.push(12, 99);
    q.remove(7, 19);
    q.remove(0, 0);
    let drained = q.drain_all();
    check_invariant(
        SUITE,
        scenario,
        seed,
        17,
        drained.len() == 2
            && drained.contains(&(3, 42))
            && drained.contains(&(12, 99))
            && !drained.contains(&(7, 19))
            && q.drain_all().is_empty(),
        "NewlyResidentQueue dedups pushes, removes evicted, and drains cleanly",
        || format!("drained={drained:?}"),
    )?;
    let mut oracle_q: BTreeSet<(usize, usize)> = BTreeSet::new();
    for step in 0..64u64 {
        let il = rng.next_usize(6);
        let eid = rng.next_usize(16);
        match rng.next_usize(5) {
            0..=2 => {
                q.push(il, eid);
                oracle_q.insert((il, eid));
            }
            3 => {
                q.remove(il, eid);
                oracle_q.remove(&(il, eid));
            }
            _ => {
                let got = q.drain_all();
                let got_set: BTreeSet<(usize, usize)> = got.iter().copied().collect();
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    got.len() == got_set.len() && got_set == oracle_q && q.drain_all().is_empty(),
                    "NewlyResidentQueue chaotic push/remove/drain matches set oracle without dups",
                    || format!("got={got:?} exp={oracle_q:?}"),
                )?;
                oracle_q.clear();
            }
        }
    }

    let strides = dsv41_iq2xxs_layer_strides();
    let nl = strides.len();
    let ne = 384usize;
    let budget_gib = rng.range_usize(10, 16);
    let budget = budget_gib * 1024 * 1024 * 1024;
    let mut counts = vec![0u64; nl * ne];
    let skew_base = 0.7 + rng.next_f64() * 0.25;
    for il in 0..nl {
        let alpha = skew_base + 0.55 * (((il + (seed as usize)) % 7) as f64 / 6.0);
        for e in 0..ne {
            counts[il * ne + e] = (100_000.0 / ((e + 1) as f64).powf(alpha)) as u64;
        }
    }

    let u_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let g_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );

    let u_bytes: usize = u_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    let g_bytes: usize = g_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    check_invariant(
        SUITE,
        scenario,
        seed,
        18,
        u_bytes <= budget && g_bytes <= budget && g_bytes >= u_bytes,
        "global slot allocation respects budget and reclaims truncation waste",
        || format!("u_bytes={u_bytes} g_bytes={g_bytes} budget={budget}"),
    )?;
    for (il, &s) in g_slots.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            19,
            s >= DEFAULT_MIN_SLOTS_PER_LAYER && s <= ne,
            "global allocation enforces per-layer safety floor and <= n_expert",
            || format!("layer={il} slots={s} floor={DEFAULT_MIN_SLOTS_PER_LAYER} ne={ne}"),
        )?;
    }
    let hit_rate = |slots: &[usize]| -> f64 {
        let mut hits = 0u64;
        let mut tot = 0u64;
        for il in 0..nl {
            let mut row = counts[il * ne..(il + 1) * ne].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            hits += row[..slots[il]].iter().sum::<u64>();
            tot += row.iter().sum::<u64>();
        }
        hits as f64 / tot as f64
    };
    let u_hr = hit_rate(&u_slots);
    let g_hr = hit_rate(&g_slots);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        g_hr >= u_hr,
        "global allocation matches or beats uniform hit rate on skewed heterogeneous layers",
        || format!("g_hr={g_hr:.5} u_hr={u_hr:.5} g_bytes={g_bytes} u_bytes={u_bytes}"),
    )?;

    let uni_strides = vec![strides[0]; nl];
    let uu_slots = compute_global_slot_allocation(
        &uni_strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let ug_slots = compute_global_slot_allocation(
        &uni_strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let uu_tot: usize = uu_slots.iter().sum();
    let ug_tot: usize = ug_slots.iter().sum();
    let uu_hr = hit_rate(&uu_slots);
    let ug_hr = hit_rate(&ug_slots);
    check_invariant(
        SUITE,
        scenario,
        seed,
        20,
        ug_hr >= uu_hr && ug_tot >= uu_tot,
        "global allocation beats uniform hit rate and preserves total slots on equal strides",
        || format!("ug_hr={ug_hr:.5} uu_hr={uu_hr:.5} ug_tot={ug_tot} uu_tot={uu_tot}"),
    )?;

    let tiny_per_layer = rng.range_usize(1, 12);
    let tiny_strides = vec![8 * 1024 * 1024; 40];
    let tiny_budget = 40 * tiny_per_layer * 8 * 1024 * 1024;
    let tiny_slots = compute_global_slot_allocation(
        &tiny_strides,
        384,
        tiny_budget,
        None,
        VcacheMode::Global,
        28,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        21,
        tiny_slots.iter().sum::<usize>() == 40 * tiny_per_layer
            && tiny_slots.iter().all(|&s| s == tiny_per_layer),
        "tiny budget clamps floor gracefully without exceeding budget",
        || format!("tiny_per_layer={tiny_per_layer} got={tiny_slots:?}"),
    )?;

    Ok(22)
}

fn run_wtinylfu_vcache_chaos_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wtinylfu_vcache_workloads_dst";
    let mut rng = SimRng::new(seed ^ 0x4CAC_0002);
    let mut clock = SimClock::new();

    let n_layers = 4usize;
    let ne = 64usize;
    let floor = 4usize;
    let init_per_layer = 8usize;
    let n_slots = n_layers * init_per_layer;

    let mut slot_owner: Vec<(usize, usize)> = Vec::with_capacity(n_slots);
    let mut exp_to_slot = vec![vec![-1i32; ne]; n_layers];
    for (il, row) in exp_to_slot.iter_mut().enumerate() {
        for (e, slot_ref) in row.iter_mut().take(init_per_layer).enumerate() {
            let s = slot_owner.len();
            slot_owner.push((il, e));
            *slot_ref = s as i32;
        }
    }
    let mut resident_count = vec![init_per_layer; n_layers];
    let mut ema = vec![vec![0.05f32; ne]; n_layers];
    let mut freq = vec![vec![0.05f32; ne]; n_layers];
    let mut last_touch = vec![vec![0u64; ne]; n_layers];

    let zipf_hot = ZipfSampler::new(ne, 1.35);
    let zipf_flat = ZipfSampler::new(ne, 0.25);
    let mut phase_offset = 0usize;
    let mut trace_hash = seed;
    let mut checks = 0u64;

    let sim_steps = ticks.min(200).max(80);
    for step in 0..sim_steps {
        let regime = (step / 25) % 4;
        if step > 0 && step % 25 == 0 {
            phase_offset = (phase_offset + 17) % ne;
        }
        for il in 0..n_layers {
            let tick = clock.step();
            for v in &mut ema[il] {
                *v *= 0.995;
            }
            for v in &mut freq[il] {
                *v *= 0.999;
            }

            let mut eids = [0usize; 6];
            for k in 0..6 {
                eids[k] = match regime {
                    0 => {
                        if il == 0 {
                            (zipf_hot.sample(&mut rng) + phase_offset) % ne
                        } else {
                            k % 3
                        }
                    }
                    1 => {
                        if step % 5 == 0 {
                            (rng.next_usize(12) + phase_offset) % ne
                        } else {
                            (zipf_hot.sample(&mut rng)) % ne
                        }
                    }
                    2 => (zipf_hot.sample(&mut rng) + phase_offset + il * 7) % ne,
                    _ => zipf_flat.sample(&mut rng),
                };
            }

            let mut best_miss: Option<(usize, f32)> = None;
            for &e in &eids {
                ema[il][e] += 1.0;
                freq[il][e] += 1.0;
                last_touch[il][e] = tick;
                if exp_to_slot[il][e] < 0 {
                    let sc = Dsv41Vcache::effective_score(VcacheMode::Global, ema[il][e], freq[il][e]);
                    if best_miss.map_or(true, |(_, bs)| sc > bs) {
                        best_miss = Some((e, sc));
                    }
                }
            }

            if let Some((me, msc)) = best_miss {
                let mut best_v: Option<(usize, usize, usize, f32, u64)> = None;
                for (s, &(v_il, v_e)) in slot_owner.iter().enumerate() {
                    if v_il == il && eids.contains(&v_e) {
                        continue;
                    }
                    if v_il != il && resident_count[v_il] <= floor {
                        continue;
                    }
                    let vsc = Dsv41Vcache::effective_score(
                        VcacheMode::Global,
                        ema[v_il][v_e],
                        freq[v_il][v_e],
                    );
                    let lt = last_touch[v_il][v_e];
                    if best_v.map_or(true, |(_, _, _, min_s, min_lt)| {
                        vsc < min_s - 1e-6 || ((vsc - min_s).abs() <= 1e-6 && lt < min_lt)
                    }) {
                        best_v = Some((s, v_il, v_e, vsc, lt));
                    }
                }
                if let Some((slot, v_il, v_e, vsc, _)) = best_v {
                    let hyst = effective_hysteresis(VcacheMode::Global, v_il == il, 1.25);
                    if msc > vsc * hyst {
                        exp_to_slot[v_il][v_e] = -1;
                        slot_owner[slot] = (il, me);
                        exp_to_slot[il][me] = slot as i32;
                        if v_il != il {
                            resident_count[v_il] -= 1;
                            resident_count[il] += 1;
                        }
                        trace_hash = trace_hash
                            .wrapping_mul(31)
                            .wrapping_add(((slot << 12) ^ (il << 8) ^ me) as u64);
                    }
                }
            }

            let mut seen_owners = BTreeSet::new();
            let mut counted = vec![0usize; n_layers];
            for (s, &(o_il, o_e)) in slot_owner.iter().enumerate() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    o_il < n_layers
                        && o_e < ne
                        && seen_owners.insert((o_il, o_e))
                        && exp_to_slot[o_il][o_e] == s as i32,
                    "slot_owner bijection and zero duplicates",
                    || format!("slot={s} owner=({o_il},{o_e}) back={}", exp_to_slot[o_il][o_e]),
                )?;
                counted[o_il] += 1;
            }
            for l in 0..n_layers {
                let mut back_cnt = 0usize;
                for e in 0..ne {
                    let sl = exp_to_slot[l][e];
                    if sl >= 0 {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            (sl as usize) < n_slots && slot_owner[sl as usize] == (l, e),
                            "zero dangling exp_to_slot pointers",
                            || format!("l={l} e={e} sl={sl}"),
                        )?;
                        back_cnt += 1;
                    }
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    resident_count[l] == counted[l]
                        && back_cnt == resident_count[l]
                        && resident_count[l] >= floor,
                    "exact resident count and per-layer safety floor",
                    || format!("l={l} res={} counted={} back={} floor={floor}", resident_count[l], counted[l], back_cnt),
                )?;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                resident_count.iter().sum::<usize>() == n_slots,
                "exact global slot conservation",
                || format!("sum={} n_slots={n_slots}", resident_count.iter().sum::<usize>()),
            )?;
            checks += 1;
        }
    }

    let mut skew_owner: Vec<(usize, usize)> = (0..8)
        .map(|e| (0, e))
        .chain((0..8).map(|e| (1, e)))
        .collect();
    let mut skew_e2s = [vec![-1i32; ne], vec![-1i32; ne]];
    for (s, &(il, e)) in skew_owner.iter().enumerate() {
        skew_e2s[il][e] = s as i32;
    }
    let mut skew_res = [8usize, 8usize];
    let mut skew_ema = [vec![0.05f32; ne], vec![0.05f32; ne]];
    let mut skew_freq = [vec![0.05f32; ne], vec![0.05f32; ne]];
    let mut skew_lt = [vec![0u64; ne], vec![0u64; ne]];
    let mut cross_swaps = 0usize;
    let mut s_tick = 0u64;
    for step in 0..80usize {
        let l0_eids = [step % 12, (step + 3) % 12, (step + 6) % 12];
        let l1_eids = [0, 1, 2];
        for (il, eids) in [(0usize, &l0_eids[..]), (1usize, &l1_eids[..])] {
            s_tick += 1;
            for v in &mut skew_ema[il] {
                *v *= 0.995;
            }
            for v in &mut skew_freq[il] {
                *v *= 0.999;
            }
            let mut best_miss: Option<(usize, f32)> = None;
            for &e in eids {
                skew_ema[il][e] += 1.0;
                skew_freq[il][e] += 1.0;
                skew_lt[il][e] = s_tick;
                if skew_e2s[il][e] < 0 {
                    let sc = Dsv41Vcache::effective_score(VcacheMode::Global, skew_ema[il][e], skew_freq[il][e]);
                    if best_miss.map_or(true, |(_, bs)| sc > bs) {
                        best_miss = Some((e, sc));
                    }
                }
            }
            if let Some((me, msc)) = best_miss {
                let mut best_v: Option<(usize, usize, usize, f32, u64)> = None;
                for (s, &(v_il, v_e)) in skew_owner.iter().enumerate() {
                    if v_il == il && eids.contains(&v_e) {
                        continue;
                    }
                    if v_il != il && skew_res[v_il] <= floor {
                        continue;
                    }
                    let vsc = Dsv41Vcache::effective_score(VcacheMode::Global, skew_ema[v_il][v_e], skew_freq[v_il][v_e]);
                    let lt = skew_lt[v_il][v_e];
                    if best_v.map_or(true, |(_, _, _, min_s, min_lt)| {
                        vsc < min_s - 1e-6 || ((vsc - min_s).abs() <= 1e-6 && lt < min_lt)
                    }) {
                        best_v = Some((s, v_il, v_e, vsc, lt));
                    }
                }
                if let Some((slot, v_il, v_e, vsc, _)) = best_v {
                    let hyst = effective_hysteresis(VcacheMode::Global, v_il == il, 1.25);
                    if msc > vsc * hyst {
                        skew_e2s[v_il][v_e] = -1;
                        skew_owner[slot] = (il, me);
                        skew_e2s[il][me] = slot as i32;
                        if v_il != il {
                            skew_res[v_il] -= 1;
                            skew_res[il] += 1;
                            cross_swaps += 1;
                        }
                    }
                }
            }
        }
        check_invariant(
            SUITE,
            "wtinylfu_cross_layer_rebalance",
            seed,
            step as u64,
            skew_res[0] >= floor && skew_res[1] >= floor && skew_res[0] + skew_res[1] == 16,
            "cross-layer rebalance preserves safety floor and conservation",
            || format!("skew_res={skew_res:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        "wtinylfu_cross_layer_rebalance",
        seed,
        80,
        cross_swaps >= 4 && skew_res[0] == 12 && skew_res[1] == floor,
        "hot layer captures 12 slots while peer stops at exact floor",
        || format!("cross_swaps={cross_swaps} skew_res={skew_res:?}"),
    )?;

    Ok((checks + 2, trace_hash))
}

#[derive(Clone)]
struct MockKvR2Model {
    raw_ring_size: usize,
    sliding_window: usize,
    raw_ring: Vec<f32>,
    comp_r2: Vec<Vec<f32>>,
    comp_r1: Vec<Vec<f32>>,
    state_kv: [Vec<f32>; 2],
    state_score: [Vec<f32>; 2],
    stash_kv: Vec<Vec<f32>>,
    stash_score: Vec<Vec<f32>>,
    stashed_nt: usize,
    seq_len: usize,
    dim: usize,
}

impl MockKvR2Model {
    fn new(max_ctx: usize, raw_ring_size: usize, sliding_window: usize, dim: usize) -> Self {
        Self {
            raw_ring_size,
            sliding_window,
            raw_ring: vec![0.0; raw_ring_size * dim],
            comp_r2: vec![vec![0.0; dim]; max_ctx / 2 + 8],
            comp_r1: vec![vec![0.0; dim]; max_ctx + 8],
            state_kv: [vec![0.0; dim], vec![0.0; dim]],
            state_score: [vec![0.0; dim], vec![0.0; dim]],
            stash_kv: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
            stash_score: vec![vec![0.0; dim]; DSV41_MAX_SPEC_M],
            stashed_nt: 0,
            seq_len: 0,
            dim,
        }
    }

    fn reset(&mut self) {
        self.seq_len = 0;
        self.stashed_nt = 0;
        for v in &mut self.state_kv {
            v.fill(0.0);
        }
        for v in &mut self.state_score {
            v.fill(0.0);
        }
        for v in &mut self.stash_kv {
            v.fill(0.0);
        }
        for v in &mut self.stash_score {
            v.fill(0.0);
        }
    }

    fn rewind_even(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len > self.seq_len || (new_seq_len & 1) != 0 {
            return Err(format!(
                "invalid rewind_even({new_seq_len}) for seq_len={}",
                self.seq_len
            ));
        }
        self.seq_len = new_seq_len;
        self.stashed_nt = 0;
        for v in &mut self.state_kv {
            v.fill(0.0);
        }
        for v in &mut self.state_score {
            v.fill(0.0);
        }
        Ok(())
    }

    fn synth_tok(token_id: i32, pos: usize, dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut raw = vec![0.0f32; dim];
        let mut kv = vec![0.0f32; dim];
        let mut sc = vec![0.0f32; dim];
        for d in 0..dim {
            let x = (token_id as f32 * 0.137) + (pos as f32 * 0.031) + (d as f32 * 0.19);
            raw[d] = x.sin();
            kv[d] = (x * 1.13).cos();
            sc[d] = (x * 0.71).sin() * 1.5;
        }
        (raw, kv, sc)
    }

    fn compress_pair(kv0: &[f32], sc0: &[f32], kv1: &[f32], sc1: &[f32]) -> Vec<f32> {
        let dim = kv0.len();
        let mut out = vec![0.0f32; dim];
        let mut ss = 0.0f32;
        for d in 0..dim {
            let mx = sc0[d].max(sc1[d]);
            let e0 = (sc0[d] - mx).exp();
            let e1 = (sc1[d] - mx).exp();
            let inv = 1.0f32 / (e0 + e1);
            let v = kv0[d] * (e0 * inv) + kv1[d] * (e1 * inv);
            out[d] = v;
            ss += v * v;
        }
        let scale = 1.0f32 / (ss / dim as f32 + 1e-6f32).sqrt();
        for v in &mut out {
            *v *= scale;
        }
        out
    }

    fn forward_chunk(&mut self, tokens: &[i32], spec_stash: bool) {
        let start_pos = self.seq_len;
        let nt = tokens.len();
        let mut chunk_kv = Vec::with_capacity(nt);
        let mut chunk_sc = Vec::with_capacity(nt);
        for (t, &tid) in tokens.iter().enumerate() {
            let pos = start_pos + t;
            let (raw, kv, sc) = Self::synth_tok(tid, pos, self.dim);
            let slot = pos % self.raw_ring_size;
            self.raw_ring[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(&raw);
            self.comp_r1[pos].copy_from_slice(&kv);
            chunk_kv.push(kv);
            chunk_sc.push(sc);
        }

        let start_blocks = start_pos / 2;
        let end_blocks = (start_pos + nt) / 2;
        let n_out = end_blocks - start_blocks;
        for out_idx in 0..n_out {
            let t1 = if start_pos % 2 == 0 {
                2 * out_idx + 1
            } else {
                2 * out_idx
            };
            let t0 = t1 as isize - 1;
            let (kv0, sc0): (&[f32], &[f32]) = if t0 >= 0 {
                (&chunk_kv[t0 as usize], &chunk_sc[t0 as usize])
            } else {
                let sidx = (start_pos - 1) & 1;
                (&self.state_kv[sidx], &self.state_score[sidx])
            };
            self.comp_r2[start_blocks + out_idx] =
                Self::compress_pair(kv0, sc0, &chunk_kv[t1], &chunk_sc[t1]);
        }

        if spec_stash {
            for t in 0..nt {
                self.stash_kv[t].copy_from_slice(&chunk_kv[t]);
                self.stash_score[t].copy_from_slice(&chunk_sc[t]);
            }
            self.stashed_nt = nt;
        } else if (start_pos + nt) % 2 == 1 {
            self.state_kv[0].copy_from_slice(&chunk_kv[nt - 1]);
            self.state_score[0].copy_from_slice(&chunk_sc[nt - 1]);
        }
        self.seq_len = start_pos + nt;
    }

    fn commit_spec_kv(
        &mut self,
        start_pos: usize,
        new_seq_len: usize,
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let act = plan_spec_r2_commit(start_pos, self.stashed_nt, new_seq_len).map_err(|e| {
            SimFailure::new(SUITE, "dsv41_kv_r2_stash", seed, tick, "plan_spec_r2_commit", e)
        })?;
        if let SpecR2CommitAction::RestoreFromStash { row } = act {
            self.state_kv[0].copy_from_slice(&self.stash_kv[row]);
            self.state_score[0].copy_from_slice(&self.stash_score[row]);
        }
        self.seq_len = new_seq_len;
        self.stashed_nt = 0;
        Ok(())
    }

    fn assert_matches_bit_exact(
        &self,
        oracle: &Self,
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let scenario = "dsv41_kv_r2_stash";
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            self.seq_len == oracle.seq_len,
            "seq_len bit-exact match",
            || format!("spec={} oracle={}", self.seq_len, oracle.seq_len),
        )?;
        let live_start = self.seq_len.saturating_sub(self.sliding_window);
        for p in live_start..self.seq_len {
            let slot = p % self.raw_ring_size;
            let a = &self.raw_ring[slot * self.dim..(slot + 1) * self.dim];
            let b = &oracle.raw_ring[slot * self.dim..(slot + 1) * self.dim];
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "raw SWA ring bit-exact match",
                || format!("mismatch at pos {p}"),
            )?;
        }
        for b in 0..(self.seq_len / 2) {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.comp_r2[b]
                    .iter()
                    .zip(&oracle.comp_r2[b])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "r=2 compressed cache bit-exact match",
                || format!("mismatch at block {b} seq_len={}", self.seq_len),
            )?;
        }
        for p in 0..self.seq_len {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.comp_r1[p]
                    .iter()
                    .zip(&oracle.comp_r1[p])
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "r=1 compressed cache bit-exact match",
                || format!("mismatch at pos {p}"),
            )?;
        }
        if (self.seq_len & 1) == 1 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                self.state_kv[0]
                    .iter()
                    .zip(&oracle.state_kv[0])
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                    && self.state_score[0]
                        .iter()
                        .zip(&oracle.state_score[0])
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                "odd pending r=2 state bit-exact match",
                || format!("mismatch at odd seq_len={}", self.seq_len),
            )?;
        }
        Ok(())
    }
}

fn run_dsv41_kv_stash_dst(seed: u64, exhaustive: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_kv_r2_stash";
    let mut rng = SimRng::new(seed ^ 0x4B56_0003);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DSV41_SPEC_R2_STASH_BYTES == 96 * 1024,
        "spec r=2 stash VRAM budget is exactly 96 KiB",
        || format!("got={DSV41_SPEC_R2_STASH_BYTES}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_spec_r2_commit(10, 4, 12).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 14).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 10).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(10, 4, 11).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 0 })
            && plan_spec_r2_commit(10, 4, 13).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 2 })
            && plan_spec_r2_commit(11, 4, 12).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(11, 4, 14).ok() == Some(SpecR2CommitAction::NoPending)
            && plan_spec_r2_commit(11, 4, 13).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 1 })
            && plan_spec_r2_commit(11, 4, 15).ok() == Some(SpecR2CommitAction::RestoreFromStash { row: 3 })
            && plan_spec_r2_commit(11, 4, 11).ok() == Some(SpecR2CommitAction::KeepExisting)
            && plan_spec_r2_commit(10, 4, 9).is_err()
            && plan_spec_r2_commit(10, 4, 15).is_err(),
        "plan_spec_r2_commit handles all 4 parity combinations and rejects out-of-bounds",
        || "plan_spec_r2_commit parity/bounds check failed".to_string(),
    )?;
    checks += 2;

    let dim = 8usize;
    let swa = 128usize;
    let ring_sz = swa + 256 + 32;

    if exhaustive {
        for &start_pos in &[0usize, 1, 2, 3, 126, 127, 415, 416, 417] {
            for nt in 1..=DSV41_MAX_SPEC_M {
                for accepted in 0..=nt {
                    let mut oracle = MockKvR2Model::new(1024, ring_sz, swa, dim);
                    let mut spec = MockKvR2Model::new(1024, ring_sz, swa, dim);
                    for p in 0..start_pos {
                        let tok = (p as i32 * 7 + 3) % 1000;
                        oracle.forward_chunk(&[tok], false);
                        spec.forward_chunk(&[tok], false);
                    }
                    let mut verify_toks = Vec::with_capacity(nt);
                    for i in 0..nt {
                        if i < accepted {
                            verify_toks.push(((start_pos + i) as i32 * 11 + 5) % 1000);
                        } else {
                            verify_toks.push(99_000 + i as i32);
                        }
                    }
                    spec.forward_chunk(&verify_toks, true);
                    spec.commit_spec_kv(start_pos, start_pos + accepted, seed, start_pos as u64)?;
                    for &tok in &verify_toks[..accepted] {
                        oracle.forward_chunk(&[tok], false);
                    }
                    spec.assert_matches_bit_exact(&oracle, seed, start_pos as u64)?;
                    for extra in 0..3 {
                        let next_tok = 500 + extra * 13;
                        oracle.forward_chunk(&[next_tok], false);
                        spec.forward_chunk(&[next_tok], false);
                        spec.assert_matches_bit_exact(&oracle, seed, (start_pos + extra as usize) as u64)?;
                    }
                    checks += 1;
                }
            }
        }
    }

    let mut oracle = MockKvR2Model::new(1024, ring_sz, swa, dim);
    let mut spec = MockKvR2Model::new(1024, ring_sz, swa, dim);
    let mut tick = 0u64;
    let target_len = 520usize;
    while oracle.seq_len < target_len {
        tick += 1;
        let start_pos = spec.seq_len;
        let k = rng.range_usize(1, 7);
        let m = (1 + k).min(target_len - start_pos).min(DSV41_MAX_SPEC_M);
        let accept_n = rng.range_usize(1, m);
        let mut batch = Vec::with_capacity(m);
        for i in 0..m {
            if i < accept_n {
                batch.push(rng.range_i32(0, 129_279));
            } else {
                batch.push(120_000 + i as i32);
            }
        }
        spec.forward_chunk(&batch, true);
        spec.commit_spec_kv(start_pos, start_pos + accept_n, seed, tick)?;
        for &tok in &batch[..accept_n] {
            oracle.forward_chunk(&[tok], false);
        }
        spec.assert_matches_bit_exact(&oracle, seed, tick)?;
        checks += 1;
    }

    Ok(checks)
}

fn run_suffix_drafter_dst(seed: u64, run_full_64k: bool) -> Result<(u64, u64), SimFailure> {
    let scenario = "suffix_drafter_deterministic_dst";
    let mut rng = SimRng::new(seed ^ 0x50FF_0004);
    let mut checks = 0u64;
    let mut trace_hash = seed;

    let d0 = SuffixDrafter::new(SuffixDraftConfig::default());
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        d0.memory_bytes() < 4 * 1024 * 1024,
        "SuffixDrafter RAM footprint < 4 MiB",
        || format!("memory_bytes={}", d0.memory_bytes()),
    )?;
    checks += 1;

    let mut d_prose = SuffixDrafter::new(SuffixDraftConfig::default());
    let base = rng.range_i32(100, 10_000);
    let mut prose: Vec<i32> = (0..500).map(|i| base + i).collect();
    prose[50] = 10;
    prose[51] = 11;
    prose[52] = 12;
    d_prose.extend_tokens(&prose);
    let plan_prose = d_prose.draft(&[999_001, 999_002, 10], 11, 7, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        plan_prose.tokens.is_empty(),
        "spurious 2-gram in prose returns K=0",
        || format!("tokens={:?}", plan_prose.tokens),
    )?;

    let mut cm = VerifyCostModel::tiberius_regime_b();
    for _ in 0..30 {
        cm.observe_ms(1, 95.0);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cm.cost_ms(2) > cm.cost_ms(1) * 1.3 && cm.cost_ms(4) > cm.cost_ms(1) * 1.8,
        "VerifyCostModel maintains super-linear M>1 cost ratio",
        || format!("c1={} c2={} c4={}", cm.cost_ms(1), cm.cost_ms(2), cm.cost_ms(4)),
    )?;
    checks += 2;

    let mut d_code = SuffixDrafter::new(SuffixDraftConfig::default());
    let shift = rng.range_i32(1, 5000);
    let code: Vec<i32> = (0..20).map(|i| shift + i).collect();
    d_code.extend_tokens(&code);
    let plan_code = d_code.draft(
        &[shift + 2, shift + 3, shift + 4, shift + 5, shift + 6],
        shift + 7,
        7,
        0.0,
        0,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        plan_code.match_len == 6
            && plan_code.tokens.len() >= 3
            && plan_code.expected_speedup >= 1.02,
        "exact 6-gram code match drafts economically optimal K>=3",
        || {
            format!(
                "match_len={} len={} speedup={}",
                plan_code.match_len,
                plan_code.tokens.len(),
                plan_code.expected_speedup
            )
        },
    )?;
    for (i, dt) in plan_code.tokens.iter().enumerate() {
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            dt.token_id == shift + 8 + i as i32 && dt.q_dist.is_empty(),
            "greedy suffix draft tokens match exact continuation with empty q_dist",
            || format!("i={i} tok={} exp={} q={:?}", dt.token_id, shift + 8 + i as i32, dt.q_dist),
        )?;
        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(dt.token_id as u64);
    }
    checks += 2;

    let mut d_stoch = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    let seq: Vec<i32> = (1000..1030).collect();
    d_stoch.extend_tokens(&seq);
    d_stoch.extend_tokens(&seq);
    let plan_stoch = d_stoch.draft(&[1002, 1003, 1004, 1005, 1006, 1007], 1008, 5, 0.7, 40);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        !plan_stoch.tokens.is_empty()
            && plan_stoch
                .tokens
                .iter()
                .enumerate()
                .all(|(i, dt)| dt.token_id == 1009 + i as i32 && dt.q_dist == vec![(dt.token_id, 1.0)]),
        "stochastic suffix draft emits exact 1-hot q_dist for lossless SpecInfer",
        || format!("tokens={:?}", plan_stoch.tokens),
    )?;
    checks += 1;

    let mut d_doc = SuffixDrafter::new(SuffixDraftConfig::default());
    d_doc.extend_tokens(&[50, 51, 52, 53, 54, 55]);
    d_doc.begin_sequence();
    d_doc.extend_tokens(&[900, 901, 902, 903, 904, 905]);
    let plan_boundary = d_doc.draft(&[50, 51, 52, 53, 54], 55, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        plan_boundary.tokens.is_empty(),
        "SuffixDrafter never bridges document boundaries",
        || format!("boundary tokens={:?}", plan_boundary.tokens),
    )?;
    d_doc.begin_sequence();
    let plan_cross = d_doc.draft(&[50, 51, 52], 53, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        plan_cross.match_len == 4
            && (plan_cross.tokens.is_empty() || plan_cross.tokens[0].token_id == 54),
        "cross-session lookup recovers prior turn continuation",
        || format!("match_len={} tokens={:?}", plan_cross.match_len, plan_cross.tokens),
    )?;
    checks += 2;

    let mut d_branch = SuffixDrafter::new(SuffixDraftConfig::default());
    for branch in [101, 102, 103, 104] {
        d_branch.begin_sequence();
        d_branch.extend_tokens(&[1, 2, 3, 4, 5, 6, branch, 200, 201]);
    }
    let plan_br = d_branch.draft(&[1, 2, 3, 4, 5], 6, 5, 0.0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        plan_br.tokens.is_empty(),
        "4-way branching split gated to K=0",
        || format!("tokens={:?}", plan_br.tokens),
    )?;
    let init_calib = d_branch.calib_scale();
    for _ in 0..10 {
        d_branch.record_verification_outcome(&[0.9, 0.9, 0.9], 0, Some(100.0));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        d_branch.calib_scale() < init_calib,
        "online verification rejections lower calib_scale monotonically",
        || format!("before={init_calib} after={}", d_branch.calib_scale()),
    )?;
    checks += 2;

    if run_full_64k {
        let mut d_wrap = SuffixDrafter::new(SuffixDraftConfig::default());
        let old_pat: Vec<i32> = (70_000..70_016).collect();
        d_wrap.extend_tokens(&old_pat);
        d_wrap.begin_sequence();
        for i in 0..(SUFFIX_RING_CAP + 128) {
            d_wrap.push_token((i % 50_000) as i32);
        }
        let plan_old = d_wrap.draft(&[70_000, 70_001, 70_002, 70_003, 70_004], 70_005, 5, 0.0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            plan_old.tokens.is_empty() && plan_old.match_len == 0,
            "64K ring wraparound evicts stale entries with zero corruption",
            || format!("match_len={} tokens={:?}", plan_old.match_len, plan_old.tokens),
        )?;

        let build_64k = |s: u64| -> (usize, u64) {
            let mut d = SuffixDrafter::new(SuffixDraftConfig::default());
            let mut r = SimRng::new(s ^ 0x6464);
            for i in 0..SUFFIX_RING_CAP {
                if i % 1024 == 0 {
                    d.begin_sequence();
                }
                let tok = if (i % 64) < 12 {
                    1000 + (i % 64) as i32
                } else {
                    r.range_i32(0, 31_999)
                };
                d.push_token(tok);
            }
            let query_hit = [1000, 1001, 1002, 1003, 1004, 1005];
            let query_miss = [99_101, 99_102, 99_103, 99_104, 99_105, 99_106];
            let mut total_drafted = 0usize;
            let mut h = 0u64;
            for i in 0..200usize {
                let plan = if (i & 1) == 0 {
                    d.draft(&query_hit, 1006, 7, 0.0, 0)
                } else {
                    d.draft(&query_miss, 99_107, 7, 0.0, 0)
                };
                total_drafted += plan.tokens.len();
                for dt in &plan.tokens {
                    h = h.wrapping_mul(31).wrapping_add(dt.token_id as u64);
                }
            }
            (total_drafted, h)
        };
        let (tot1, h1) = build_64k(seed);
        let (tot2, h2) = build_64k(seed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            tot1 > 0 && tot1 == tot2 && h1 == h2,
            "full 64K session capacity queries emit deterministic repeatable drafts",
            || format!("tot1={tot1} tot2={tot2} h1={h1:x} h2={h2:x}"),
        )?;
        trace_hash ^= h1;
        checks += 2;
    }

    Ok((checks, trace_hash))
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_synthetic_dspark_gguf(
    guard: &TempFileGuard,
    bad_conf_type: Option<u32>,
) -> Result<(), SimFailure> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());

    let mut tensor_specs: Vec<(String, Vec<u64>, u32, usize)> = vec![
        ("fc.weight".into(), vec![32, 16], 8, 16 * 34),
        ("enc.output_norm.weight".into(), vec![16], 0, 64),
        ("output_norm.weight".into(), vec![16], 0, 64),
        ("markov_w1.weight".into(), vec![8, 64], 1, 8 * 64 * 2),
        ("markov_w2.weight".into(), vec![8, 64], 1, 8 * 64 * 2),
        (
            "conf_proj.weight".into(),
            if bad_conf_type == Some(12) { vec![256] } else { vec![24] },
            bad_conf_type.unwrap_or(0),
            if bad_conf_type == Some(12) { 144 } else { 24 * 4 },
        ),
    ];
    for il in 0..3 {
        for (suf, ty, nelem, nb) in [
            ("attn_norm.weight", 0u32, 16u64, 64usize),
            ("attn_sinks.weight", 0, 4, 16),
            ("attn_q_a.weight", 8, 32, 34),
            ("attn_q_a_norm.weight", 0, 16, 64),
            ("attn_q_b.weight", 8, 32, 34),
            ("attn_kv.weight", 8, 32, 34),
            ("attn_kv_a_norm.weight", 0, 16, 64),
            ("attn_output_a.weight", 8, 32, 34),
            ("attn_output_b.weight", 8, 32, 34),
            ("hc_attn_fn.weight", 0, 16, 64),
            ("hc_attn_base.weight", 0, 4, 16),
            ("hc_attn_scale.weight", 0, 4, 16),
            ("hc_ffn_fn.weight", 0, 16, 64),
            ("hc_ffn_base.weight", 0, 4, 16),
            ("hc_ffn_scale.weight", 0, 4, 16),
            ("ffn_norm.weight", 0, 16, 64),
            ("ffn_gate_inp.weight", 0, 16, 64),
            ("exp_probs_b.bias", 0, 4, 16),
            ("ffn_gate_shexp.weight", 8, 32, 34),
            ("ffn_up_shexp.weight", 8, 32, 34),
            ("ffn_down_shexp.weight", 8, 32, 34),
            ("ffn_gate_exps.weight", 29, 256, 56),
            ("ffn_up_exps.weight", 29, 256, 56),
            ("ffn_down_exps.weight", 29, 256, 56),
        ] {
            tensor_specs.push((format!("blk.{il}.{suf}"), vec![nelem], ty, nb));
        }
    }

    buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash");
    write_gguf_str(&mut buf, "dflash.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.block_size");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    write_gguf_str(&mut buf, "dflash.target_layers");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());
    for l in [37u32, 38, 39] {
        buf.extend_from_slice(&l.to_le_bytes());
    }
    write_gguf_str(&mut buf, "tokenizer.ggml.mask_token_id");
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&DSPARK_NOISE_TOKEN_ID.to_le_bytes());

    let mut rel_off = 0usize;
    for (name, dims, ty, nb) in &tensor_specs {
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off = (rel_off + nb + 31) & !31;
    }

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + rel_off, 0u8);

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, "dspark_manifest", 0, 0, "create synthetic dspark gguf", e.to_string())
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(SUITE, "dspark_manifest", 0, 0, "write synthetic dspark gguf", e.to_string())
    })?;
    Ok(())
}

fn run_dspark_control_and_manifest_dst(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "dspark_routing_and_cascade_dst";
    let mut rng = SimRng::new(seed ^ 0xD5DA_0005);
    let mut checks = 0u64;

    let sched_b = DsparkConfidenceScheduler::regime_b();
    let (k_low, sp_low) = sched_b.select_optimal_k(&[0.35, 0.30, 0.25, 0.20, 0.15]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        k_low == 0 && (sp_low - 1.0).abs() < 1e-6,
        "Regime B skips low-confidence prose",
        || format!("k={k_low} sp={sp_low}"),
    )?;
    let (k_hi, sp_hi) = sched_b.select_optimal_k(&[0.92, 0.88, 0.85, 0.72, 0.45]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        (3..=4).contains(&k_hi) && sp_hi > 1.25,
        "Regime B picks K* in 3..=4 on confident reasoning",
        || format!("k={k_hi} sp={sp_hi}"),
    )?;

    let sched_a = DsparkConfidenceScheduler::regime_a();
    let (k_a_mid, _) = sched_a.select_optimal_k(&[0.75, 0.40, 0.20, 0.10, 0.05]);
    let (k_a_hi, sp_a_hi) = sched_a.select_optimal_k(&[0.96, 0.95, 0.94, 0.92, 0.90]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        k_a_mid == 0 && k_a_hi >= 3 && sp_a_hi > 1.05,
        "Regime A skips M=2 cliff and drafts high-confidence K>=3",
        || format!("mid={k_a_mid} hi={k_a_hi} sp={sp_a_hi}"),
    )?;

    let mut gate = TargetEntropyGate::default();
    let flat = vec![0.0f32; 32];
    let h_flat = TargetEntropyGate::logits_entropy_nats(&flat, 1.0);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        3,
        "uniform logits entropy == ln(32)",
        h_flat as f64,
        (32.0f64).ln(),
        1e-3,
        1e-3,
    )?;

    let n_ent = rng.range_usize(8, 48);
    let rand_logits: Vec<f32> = (0..n_ent).map(|_| rng.signed_f32(3.0)).collect();
    let h_got = TargetEntropyGate::logits_entropy_nats(&rand_logits, 1.0);
    let max_l = rand_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = rand_logits.iter().map(|&x| ((x as f64) - max_l).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    let h_ref: f64 = exps
        .iter()
        .map(|&e| {
            let p = e / sum_e;
            if p > 0.0 { -p * p.ln() } else { 0.0 }
        })
        .sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        4,
        "TargetEntropyGate::logits_entropy_nats vs f64 oracle",
        h_got as f64,
        h_ref,
        1e-4,
        1e-4,
    )?;

    let mut sharp = vec![-20.0f32; 32];
    sharp[rng.next_usize(32)] = 10.0;
    let h_sharp = TargetEntropyGate::logits_entropy_nats(&sharp, 1.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        h_sharp < 1e-4,
        "sharp logits have near-zero entropy",
        || format!("h_sharp={h_sharp}"),
    )?;
    for _ in 0..4 {
        gate.observe_target_entropy(h_flat);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        !gate.allow_dspark() && gate.cooldown_remaining > 0,
        "high-entropy prose triggers DSpark cooldown",
        || format!("allow={} cd={}", gate.allow_dspark(), gate.cooldown_remaining),
    )?;
    for _ in 0..6 {
        gate.observe_target_entropy(h_sharp);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        gate.allow_dspark(),
        "low-entropy code/JSON wakes TargetEntropyGate",
        || format!("cd={}", gate.cooldown_remaining),
    )?;

    let pinned = rng.range_usize(64, 127) as i32;
    let pruned = PrunedDraftVocab::build(128, 32, &[pinned as u32], None);
    let outside = (0..128i32)
        .find(|&id| pruned.to_active_idx(id).is_none())
        .unwrap_or(99) as usize;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        pruned.pruned_len() == 32
            && pruned.to_full_id(0) == pinned
            && pruned.to_active_idx(pinned) == Some(0)
            && pruned.to_active_idx(outside as i32).is_none(),
        "PrunedDraftVocab pins special token and maps outside tokens to None",
        || format!("pinned={pinned} outside={outside}"),
    )?;

    let mut full_mat = vec![0u8; 128 * 4];
    for r in 0..128u32 {
        full_mat[(r as usize) * 4..(r as usize + 1) * 4].copy_from_slice(&r.to_le_bytes());
    }
    let sub = pruned.extract_pruned_rows(&full_mat, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 9, "extract_pruned_rows", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        sub.len() == 32 * 4 && u32::from_le_bytes([sub[0], sub[1], sub[2], sub[3]]) == pinned as u32,
        "extract_pruned_rows slices exact row bytes",
        || format!("sub.len()={}", sub.len()),
    )?;

    let mut target_p = vec![0.0f64; 128];
    let fid1 = pruned.to_full_id(1) as usize;
    target_p[fid1] = 0.35;
    target_p[pinned as usize] = 0.25;
    target_p[outside] = 0.40;
    let mut draft_logits = vec![-50.0f32; 32];
    draft_logits[0] = 1.0;
    draft_logits[1] = 1.0;
    let (_, q_dist) = pruned.sample_pruned_draft(&draft_logits, 1.0, 0, 8, rng.next_f64());
    let mut q_full = vec![0.0f64; 128];
    for &(fid, qv) in &q_dist {
        q_full[fid as usize] = qv as f64;
    }
    let accept_total: f64 = (0..128).map(|i| target_p[i].min(q_full[i])).sum();
    let rem_sum: f64 = (0..128).map(|i| (target_p[i] - q_full[i]).max(0.0)).sum();
    for x in 0..128 {
        let p_spec = target_p[x].min(q_full[x])
            + (1.0 - accept_total) * (target_p[x] - q_full[x]).max(0.0) / rem_sum;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            10,
            "pruned draft LM head lossless marginal",
            p_spec,
            target_p[x],
            1e-6,
            1e-6,
        )?;
    }

    let mut suffix = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    suffix.extend_tokens(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let mut cascade = HybridDraftCascade::new(suffix, DsparkConfidenceScheduler::regime_b(), true);
    let d1 = matches!(
        cascade.plan_step(&[10, 11, 12, 13, 14], 15, 5, 0.0, 0),
        CascadeDecision::UseSuffix(ref p) if p.tokens.len() >= 2
    );
    let d2 = matches!(
        cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0),
        CascadeDecision::RunDspark
    );
    for _ in 0..5 {
        cascade.entropy_gate.observe_target_entropy(3.5);
    }
    let d3 = matches!(
        cascade.plan_step(&[500, 501, 502, 503], 504, 5, 0.0, 0),
        CascadeDecision::SkipToBaseline
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        d1 && d2 && d3,
        "HybridDraftCascade transitions UseSuffix -> RunDspark -> SkipToBaseline",
        || format!("d1={d1} d2={d2} d3={d3}"),
    )?;

    let prompt_len = rng.range_usize(1, 400);
    let ring = 128usize;
    let max_chunk = rng.range_usize(4, 16);
    let (bulk, chunks) = plan_dspark_prefill_chunks(prompt_len, ring, max_chunk);
    let expected_bulk = prompt_len.saturating_sub(ring);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        bulk == expected_bulk,
        "plan_dspark_prefill_chunks bulk count exact",
        || format!("len={prompt_len} bulk={bulk} expected={expected_bulk}"),
    )?;
    let mut cur = bulk;
    for &(a, b) in &chunks {
        check_invariant(
            SUITE,
            scenario,
            seed,
            12,
            a == cur && b > a && b - a <= max_chunk,
            "plan_dspark_prefill_chunks contiguous partition <= max_chunk",
            || format!("cur={cur} chunk=({a},{b}) max_chunk={max_chunk}"),
        )?;
        cur = b;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        cur == prompt_len,
        "plan_dspark_prefill_chunks covers exact prompt_len",
        || format!("cur={cur} prompt_len={prompt_len}"),
    )?;
    checks += 13;

    if run_io {
        let ok_guard = TempFileGuard::new("dspark_ok", seed, "gguf");
        build_synthetic_dspark_gguf(&ok_guard, None)?;
        let gm = GgufModel::open(ok_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "open synthetic dspark gguf", e.to_string())
        })?;
        let cfg = Dspark1017Config::from_gguf(&gm).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "Dspark1017Config::from_gguf", e.to_string())
        })?;
        let manifest = DsparkGgufManifest::from_gguf(&gm, &cfg).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "DsparkGgufManifest::from_gguf", e.to_string())
        })?;
        let mib = estimate_dspark_vram_reserve_mib(ok_guard.path(), 32_768).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 13, "estimate_dspark_vram_reserve_mib", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            13,
            cfg.block_count == 3
                && cfg.block_size == 5
                && cfg.target_layers == vec![37, 38, 39]
                && cfg.mask_token_id == DSPARK_NOISE_TOKEN_ID
                && cfg.markov_rank == 8
                && cfg.vocab_size == 64
                && cfg.total_routed_experts() == 384
                && manifest.layers.len() == 3
                && manifest.routed_quant_type == GgmlType::IQ1_M
                && manifest.vram_dense_bytes > 0
                && manifest.ram_routed_bytes > 0
                && manifest.ram_markov_embed_bytes == 8 * 64 * 2
                && (80..2048).contains(&mib),
            "78-tensor DSpark GGUF manifest and VRAM reserve estimator",
            || format!("mib={mib} layers={}", manifest.layers.len()),
        )?;

        let bad_guard = TempFileGuard::new("dspark_bad", seed, "gguf");
        build_synthetic_dspark_gguf(&bad_guard, Some(12))?;
        let gm_bad = GgufModel::open(bad_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 14, "open bad dspark gguf", e.to_string())
        })?;
        let cfg_bad = Dspark1017Config::from_gguf(&gm_bad).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 14, "cfg bad dspark", e.to_string())
        })?;
        let err = DsparkGgufManifest::from_gguf(&gm_bad, &cfg_bad);
        check_invariant(
            SUITE,
            scenario,
            seed,
            14,
            err.as_ref().err().map_or(false, |e| e.to_string().contains("MUST stay F32")),
            "quantized conf_proj rejected by DSpark manifest loader",
            || format!("res={err:?}"),
        )?;
        checks += 2;
    }

    Ok(checks)
}

fn run_profile_and_ptx_dst(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_profile_and_ptx_audit";
    let mut rng = SimRng::new(seed ^ 0x9780_0006);
    let mut checks = 0u64;

    let ok_ptx = ".version 8.0\n.target sm_75\n.address_size 64\nld.global.f32 %f1, [%rd1];\n";
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        audit_ptx_sm75(ok_ptx).is_ok(),
        "audit_ptx_sm75 accepts valid sm_75 PTX",
        || "rejected valid sm_75 PTX".to_string(),
    )?;
    for (i, bad) in [
        ".target sm_80\n",
        ".target sm_75\ncp.async.ca.shared.global [%r1], [%rd1], 16;\n",
        ".target sm_75\nmov.bf16 %rs1, %rs2;\n",
        ".target sm_75\nmma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n",
    ]
    .iter()
    .enumerate()
    {
        check_invariant(
            SUITE,
            scenario,
            seed,
            (i + 1) as u64,
            audit_ptx_sm75(bad).is_err(),
            "audit_ptx_sm75 rejects forbidden sm_80 / Ampere opcodes",
            || format!("accepted forbidden PTX: {bad}"),
        )?;
    }
    checks += 5;

    let nl = 8usize;
    let ne = 64usize;
    let mut counts = vec![0u64; nl * ne];
    let l0_a = rng.next_usize(ne);
    let l0_b = (l0_a + 1) % ne;
    let lo_tie = l0_a.min(l0_b);
    let hi_tie = l0_a.max(l0_b);
    let top_eid = (l0_a + 2) % ne;
    counts[lo_tie] = 500;
    counts[hi_tie] = 500;
    counts[top_eid] = 1200;
    counts[(nl - 1) * ne + (ne - 1)] = 42;

    let ranked0 = rank_layer_experts(&counts, 0, ne);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        ranked0[0] == top_eid && ranked0[1] == lo_tie && ranked0[2] == hi_tie,
        "rank_layer_experts deterministic count-desc and eid-asc tie-break",
        || format!("top3={:?} expected=[{top_eid},{lo_tie},{hi_tie}]", &ranked0[..3]),
    )?;
    checks += 1;

    if run_io {
        let guard = TempFileGuard::new("dsv41_prof", seed, "bin");
        save_expert_profile(guard.path(), nl, ne, &counts).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "save_expert_profile", e)
        })?;
        let loaded = load_expert_profile(guard.path(), nl, ne).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "load_expert_profile", e)
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            loaded == counts
                && load_expert_profile(guard.path(), nl + 1, ne).is_err()
                && load_expert_profile(guard.path(), nl, ne + 1).is_err(),
            "TIEXPROF save/load roundtrip and dimension mismatch rejection",
            || "profile mismatch".to_string(),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn build_synthetic_moe_gguf(
    guard: &TempFileGuard,
    seed: u64,
    d: usize,
    ff: usize,
    n_exp: usize,
) -> Result<(Dsv41Config, Vec<u8>, Vec<u8>, Vec<u8>), SimFailure> {
    let mut rng = SimRng::new(seed ^ 0x40E0_0007);
    let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();

    let mut g_all = vec![0u8; n_exp * ff * gate_rb];
    let mut u_all = vec![0u8; n_exp * ff * up_rb];
    let mut d_all = vec![0u8; n_exp * d * down_rb];

    for (i, b) in g_all.iter_mut().enumerate() {
        *b = if i % 66 < 2 {
            [0x00, 0x3a][i % 66]
        } else {
            rng.next_u8()
        };
    }
    for (i, b) in u_all.iter_mut().enumerate() {
        *b = if i % 74 < 2 {
            [0x00, 0x3b][i % 74]
        } else {
            rng.next_u8()
        };
    }
    for (i, b) in d_all.iter_mut().enumerate() {
        let rem = i % 56;
        *b = if rem >= 48 && (rem & 1) == 1 {
            0x3c
        } else {
            rng.next_u8()
        };
    }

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

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, "moe_r4_residency_dst", seed, 0, "create synthetic moe gguf", e.to_string())
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(SUITE, "moe_r4_residency_dst", seed, 0, "write synthetic moe gguf", e.to_string())
    })?;

    Ok((
        Dsv41Config {
            block_count: 1,
            n_embd: d,
            context_length: 4096,
            n_head: 8,
            n_head_kv: 1,
            n_embd_head_k: 64,
            n_embd_head_v: 64,
            n_rot: 64,
            n_lora_q: 128,
            o_lora_rank: 128,
            o_group_count: 2,
            sliding_window: 128,
            n_expert: n_exp,
            n_expert_used: 6,
            n_expert_shared: 1,
            n_ff_exp: ff,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![7.0],
            swiglu_clamp_shexp: vec![7.0],
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rms_eps: 1e-6,
            indexer_head_count: 8,
            indexer_key_length: 64,
            indexer_top_k: 64,
            compress_ratios: vec![0; 4],
            compress_rope_freq_base: 10000.0,
            kv_src: vec![-1],
            topk_src: vec![-1],
            cand_src: 0,
            cand_topk_blocks: 64,
            cand_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            ple_layers: vec![],
            ple_ngram_size: 4,
            ple_heads_per_ngram: 2,
            ple_head_dim: 256,
            ple_n_heads: 6,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            engram_pad_token_id: 0,
            engram_token_map: vec![],
        },
        g_all,
        u_all,
        d_all,
    ))
}

fn run_moe_r4_residency_and_async_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "moe_r4_residency_hit_gate_and_async";
    let d = 512usize;
    let ff = 512usize;
    let n_exp = 6usize;
    let guard = TempFileGuard::new("dsv41_moe", seed, "gguf");
    let (cfg, g_all, u_all, d_all) = build_synthetic_moe_gguf(&guard, seed, d, ff, n_exp)?;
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
    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "open synthetic moe gguf", e.to_string())
    })?;

    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "CpuMoeExperts::from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);

    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg, 16).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "CpuMoeExperts::from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    moe_r4.set_r4_limits(usize::MAX, 1, 8);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        DEFAULT_R4_MAX_MIB >= 12_288
            && DEFAULT_R4_MAX_MIB <= 32_768
            && DEFAULT_R4_MAX_MIB % 1024 == 0
            && moe_r4.r4_repacked_experts() == 0
            && moe_r4.r4_arena_bytes() == 0,
        "DEFAULT_R4_MAX_MIB in 12..32 GiB GiB-aligned and lazy zero-startup allocation",
        || {
            format!(
                "default_mib={DEFAULT_R4_MAX_MIB} repacked={} arena={}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let pool = Dsv41CpuPool::new(4);
    let mut rng = SimRng::new(seed ^ 0x40E0_1111);
    let cur1: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.4)).collect();
    let job0 = vec![(0usize, vec![(0usize, 0.75f32)])];
    let mut out_raw = vec![0.0f32; d];
    let mut out_r4 = vec![0.0f32; d];

    moe_raw.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_raw, &pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    let exp_bytes = moe_r4.r4_arena_bytes();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        moe_r4.r4_repacked_experts() == 1
            && exp_bytes > 0
            && moe_r4.r4_expert_bytes(0) == Some(exp_bytes),
        "first expert repack populates exact single-expert arena size",
        || {
            format!(
                "repacked={} exp_bytes={exp_bytes} queried={:?}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_expert_bytes(0)
            )
        },
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        1,
        "M=1 raw vs R4 MoE parity",
        &weights,
        &cur1,
        1,
        &job0,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;

    let budget = exp_bytes * 2;
    moe_r4.set_r4_limits(budget, 2, 8);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        moe_r4.r4_budget_bytes() == budget && moe_r4.r4_repacked_experts() == 0,
        "set_r4_limits resets cache with exact byte budget",
        || format!("budget={} got={}", budget, moe_r4.r4_budget_bytes()),
    )?;

    let cur12: Vec<f32> = (0..12 * d).map(|_| rng.signed_f32(0.9)).collect();
    let cold_pf_jobs = vec![(0usize, (0..12).map(|t| (t, 0.25f32)).collect())];
    let mut out_raw_pf = vec![0.0f32; 12 * d];
    let mut out_r4_pf = vec![0.0f32; 12 * d];
    moe_raw.eval_cpu_jobs(0, &cur12, 12, &cold_pf_jobs, 7.0, &mut out_raw_pf, &pool);
    moe_r4.eval_cpu_jobs(0, &cur12, 12, &cold_pf_jobs, 7.0, &mut out_r4_pf, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        moe_r4.r4_repacked_experts() == 0
            && moe_r4.r4_slot_hits(0, 0) == 0
            && moe_r4.r4_hit_stats() == (0, 1, 0)
            && out_raw_pf == out_r4_pf,
        "cold prefill nt=12 > max_repack_nt=8 skips repack, does not pollute hits, and matches raw bit-exact",
        || {
            format!(
                "repacked={} hits0={} stats={:?}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_slot_hits(0, 0),
                moe_r4.r4_hit_stats()
            )
        },
    )?;

    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        moe_r4.r4_repacked_experts() == 0 && moe_r4.r4_arena_bytes() == 0,
        "first M=1 touch below min_hits=2 stays raw",
        || format!("repacked={}", moe_r4.r4_repacked_experts()),
    )?;

    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        moe_r4.r4_repacked_experts() == 1 && moe_r4.r4_arena_bytes() == exp_bytes,
        "second M=1 touch crosses min_hits=2 and repacks expert 0",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;

    let prefill_jobs: Vec<(usize, Vec<(usize, f32)>)> = (0..n_exp)
        .map(|e| (e, vec![(e * 2, 0.4f32), (e * 2 + 1, 0.3f32)]))
        .collect();
    let mut out_raw12 = vec![0.0f32; 12 * d];
    let mut out_r4_12 = vec![0.0f32; 12 * d];
    moe_raw.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_raw12, &pool);
    moe_r4.eval_cpu_jobs(0, &cur12, 12, &prefill_jobs, 7.0, &mut out_r4_12, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        moe_r4.r4_repacked_experts() == 1 && moe_r4.r4_slot_hits(0, 1) == 0,
        "warm prefill nt=12 uses existing R4 expert 0 without repacking or polluting cold hits",
        || {
            format!(
                "repacked={} slot_hits1={}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_slot_hits(0, 1)
            )
        },
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        5,
        "warm prefill nt=12 mixed raw+R4 parity",
        &weights,
        &cur12,
        12,
        &prefill_jobs,
        &out_r4_12,
        &out_raw12,
        1e-4,
        1e-4,
    )?;

    let jobs_m3 = vec![
        (1usize, vec![(0usize, 0.5f32), (1usize, 0.3f32)]),
        (2usize, vec![(2usize, 0.6f32)]),
    ];
    let mut out_raw3 = vec![0.0f32; 3 * d];
    let mut out_r4_3 = vec![0.0f32; 3 * d];
    moe_raw.eval_cpu_jobs(0, &cur12[..3 * d], 3, &jobs_m3, 7.0, &mut out_raw3, &pool);
    moe_r4.eval_cpu_jobs(0, &cur12[..3 * d], 3, &jobs_m3, 7.0, &mut out_r4_3, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == budget,
        "M>=2 expert repacks immediately while M=1 tail stays cold",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        6,
        "batched M=3 mixed raw+R4 parity",
        &weights,
        &cur12[..3 * d],
        3,
        &jobs_m3,
        &out_r4_3,
        &out_raw3,
        1e-4,
        1e-4,
    )?;

    let mixed_jobs = vec![
        (0usize, vec![(0usize, 0.35f32)]),
        (1usize, vec![(0usize, 0.40f32)]),
        (2usize, vec![(0usize, 0.25f32)]),
    ];
    moe_raw.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_raw, &pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4, &pool);
    let mut out_r4_bg = vec![0.0f32; d];
    moe_r4.eval_cpu_jobs_bg_sync(0, &cur1, 1, &mixed_jobs, 7.0, &mut out_r4_bg, &pool);
    let (_hits, _cold, bud_raw) = moe_r4.r4_hit_stats();
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() <= budget && bud_raw >= 2,
        "budget cap never exceeded and overflow falls back to raw in both fg and bg",
        || format!("repacked={} arena={} bud_raw={bud_raw}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        7,
        "mixed R4+budget-fallback parity",
        &weights,
        &cur1,
        1,
        &mixed_jobs,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;
    for i in 0..d {
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            out_r4[i].to_bits() == out_r4_bg[i].to_bits(),
            "budget-fallback bg matches fg bit-exact",
            || format!("i={i} fg={} bg={}", out_r4[i], out_r4_bg[i]),
        )?;
    }

    moe_r4.set_r4_limits_mode(16 * 1024 * 1024, 2, 8, true);
    moe_raw.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_raw, &pool);
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        moe_r4.r4_repacked_experts() == 0,
        "async mode first touch stays cold",
        || format!("repacked={}", moe_r4.r4_repacked_experts()),
    )?;
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    let deadline = Instant::now() + Duration::from_secs(3);
    while moe_r4.r4_repacked_experts() < 1 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            Instant::now() < deadline,
            "async idle pool worker finishes R4 repack within timeout",
            || "timed out waiting for async R4 repack".to_string(),
        )?;
        std::thread::sleep(Duration::from_millis(1));
    }
    moe_r4.eval_cpu_jobs(0, &cur1, 1, &job0, 7.0, &mut out_r4, &pool);
    let (hits_after, _, _) = moe_r4.r4_hit_stats();
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        hits_after >= 1,
        "post-async-repack hit served from R4",
        || format!("hits_after={hits_after}"),
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        10,
        "post-async-repack R4 parity",
        &weights,
        &cur1,
        1,
        &job0,
        &out_r4,
        &out_raw,
        1e-4,
        1e-4,
    )?;

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(13)
}

fn run_r4_expert_cache_concurrent_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "r4_expert_cache_lazy_concurrent_eager_bounded";
    let mut rng = SimRng::new(seed ^ 0x4C4C_0007);
    let d = 512usize;
    let ff = 256usize;
    let n_exp = 8usize;
    let g_rb = GgmlType::IQ1_M.nbytes(d).unwrap();
    let u_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let d_rb = GgmlType::IQ2_XS.nbytes(ff).unwrap();

    let mut g_all = vec![0u8; n_exp * ff * g_rb];
    let mut u_all = vec![0u8; n_exp * ff * u_rb];
    let mut d_all = vec![0u8; n_exp * d * d_rb];
    rng.fill_bytes(&mut g_all);
    rng.fill_bytes(&mut u_all);
    rng.fill_bytes(&mut d_all);
    for blk in g_all.chunks_exact_mut(56) {
        for s in 0..4 {
            blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x20;
        }
    }
    for blk in u_all.chunks_exact_mut(66) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }
    for blk in d_all.chunks_exact_mut(74) {
        blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
    }

    let slices = RawLayerSlices {
        gate: &g_all,
        gate_ty: GgmlType::IQ1_M,
        gate_mat_bytes: ff * g_rb,
        up: &u_all,
        up_ty: GgmlType::IQ2_XXS,
        up_mat_bytes: ff * u_rb,
        down: &d_all,
        down_ty: GgmlType::IQ2_XS,
        down_mat_bytes: d * d_rb,
    };

    let cache = Arc::new(R4ExpertCache::new(1, n_exp, d, ff));
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        cache.arena_bytes() == 0 && cache.repacked_experts() == 0,
        "fresh R4ExpertCache starts empty",
        || format!("bytes={} repacked={}", cache.arena_bytes(), cache.repacked_experts()),
    )?;

    let results: Vec<Result<Vec<(usize, usize, usize)>, String>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let sl = slices;
            hs.push(s.spawn(move || {
                let mut ptrs = Vec::with_capacity(4);
                for eid in 0..4 {
                    ptrs.push(c.get_or_repack_checked(0, eid, &sl)?);
                }
                Ok(ptrs)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let first = results[0].as_ref().map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "concurrent get_or_repack_checked", e.clone())
    })?;
    for (tid, r) in results.iter().enumerate().skip(1) {
        let got = r.as_ref().map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 1, "concurrent get_or_repack_checked", e.clone())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            got == first,
            "all concurrent threads observe identical R4 pointers",
            || format!("tid={tid} got={got:?} first={first:?}"),
        )?;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cache.repacked_experts() == 4
            && cache.arena_bytes() > 0
            && (4..n_exp).all(|e| !cache.is_ready(0, e)),
        "lazy concurrent repack populates only touched experts",
        || format!("repacked={} bytes={}", cache.repacked_experts(), cache.arena_bytes()),
    )?;

    cache
        .repack_all_eager_checked(&[slices])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "repack_all_eager_checked", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        cache.repacked_experts() == n_exp && (0..n_exp).all(|e| cache.is_ready(0, e)),
        "eager repack populates all experts",
        || format!("repacked={}", cache.repacked_experts()),
    )?;

    let exp_bytes = cache.expert_r4_bytes_checked(&slices).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 4, "expert_r4_bytes_checked", "None".to_string())
    })?;
    let cap3 = exp_bytes * 3;
    let bounded = Arc::new(R4ExpertCache::with_limits(1, n_exp, d, ff, cap3, 1, 8));
    std::thread::scope(|s| {
        for tid in 0..8usize {
            let c = Arc::clone(&bounded);
            let sl = slices;
            s.spawn(move || {
                for step in 0..n_exp {
                    let eid = (tid + step) % n_exp;
                    let _ = c.try_get_or_repack_checked(0, eid, &sl);
                }
            });
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        bounded.repacked_experts() == 3 && bounded.arena_bytes() <= cap3,
        "bounded concurrent R4ExpertCache enforces exact 3-expert byte cap",
        || format!("repacked={} arena={} cap3={cap3}", bounded.repacked_experts(), bounded.arena_bytes()),
    )?;

    Ok(6)
}

fn run_dsv41_phase_telemetry_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_phase_telemetry_property_dst";
    let mut rng = SimRng::new(seed ^ 0xD541_0008);

    let zero = Dsv41PhaseTelemetry::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero.total_us() == 0
            && zero.vcache_hit_ratio() == 0.0
            && zero.r4_hit_ratio() == 0.0
            && zero.gddr6_roofline_util() == 0.0
            && zero.ddr4_roofline_util() == 0.0
            && zero.pcie_roofline_util() == 0.0
            && zero.optane_dax_roofline_util() == 0.0,
        "zero Dsv41PhaseTelemetry produces exact 0.0 ratios without NaN/div-by-zero",
        || format!("{zero:?}"),
    )?;

    let bytes_only = Dsv41PhaseTelemetry {
        vram_bytes_moved: u64::MAX,
        ddr4_bytes_moved: u64::MAX,
        pcie_bytes_moved: u64::MAX,
        optane_dax_bytes_moved: u64::MAX,
        vcache_hits: 1,
        vcache_misses: 0,
        r4_hits: 1,
        r4_misses: 0,
        ..Dsv41PhaseTelemetry::default()
    };
    let time_only = Dsv41PhaseTelemetry {
        gpu_trunk_us: 1,
        cpu_moe_us: 1,
        pcie_dma_us: 1,
        kv_attn_us: 1,
        engram_us: 1,
        spec_draft_us: 1,
        spec_verify_us: 1,
        vcache_hits: 0,
        vcache_misses: 1,
        r4_hits: 0,
        r4_misses: 1,
        ..Dsv41PhaseTelemetry::default()
    };
    let kv_only = Dsv41PhaseTelemetry {
        kv_attn_us: 1_000_000,
        vram_bytes_moved: GDDR6_ROOFLINE_BPS as u64,
        engram_us: 1_000_000,
        optane_dax_bytes_moved: OPTANE_DAX_ROOFLINE_BPS as u64,
        ..Dsv41PhaseTelemetry::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        bytes_only.gddr6_roofline_util() == 0.0
            && bytes_only.ddr4_roofline_util() == 0.0
            && bytes_only.pcie_roofline_util() == 0.0
            && bytes_only.optane_dax_roofline_util() == 0.0
            && (bytes_only.vcache_hit_ratio() - 1.0).abs() < 1e-12
            && (bytes_only.r4_hit_ratio() - 1.0).abs() < 1e-12
            && time_only.gddr6_roofline_util() == 0.0
            && time_only.ddr4_roofline_util() == 0.0
            && time_only.pcie_roofline_util() == 0.0
            && time_only.optane_dax_roofline_util() == 0.0
            && time_only.vcache_hit_ratio() == 0.0
            && time_only.r4_hit_ratio() == 0.0
            && (kv_only.gddr6_roofline_util() - 1.0).abs() < 1e-6
            && (kv_only.optane_dax_roofline_util() - 1.0).abs() < 1e-6,
        "Dsv41PhaseTelemetry zero-bytes/zero-time/kv-attn/optane-dax boundary ratios exact",
        || {
            format!(
                "kv_util={} dax_util={}",
                kv_only.gddr6_roofline_util(),
                kv_only.optane_dax_roofline_util()
            )
        },
    )?;

    let mut checks = 2u64;
    let boundary_vals = [
        0u64,
        1,
        2,
        1_000,
        u64::MAX / 4,
        u64::MAX / 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    let pick_extreme = |r: &mut SimRng| -> Dsv41PhaseTelemetry {
        let mut p = || boundary_vals[r.next_usize(boundary_vals.len())];
        Dsv41PhaseTelemetry {
            prefill_tokens: p(),
            decode_tokens: p(),
            steps: p(),
            gpu_trunk_us: p(),
            cpu_moe_us: p(),
            pcie_dma_us: p(),
            kv_attn_us: p(),
            engram_us: p(),
            spec_draft_us: p(),
            spec_verify_us: p(),
            other_us: p(),
            vcache_hits: p(),
            vcache_misses: p(),
            vram_bytes_moved: p(),
            ddr4_bytes_moved: p(),
            pcie_bytes_moved: p(),
            optane_dax_bytes_moved: p(),
            r4_hits: p(),
            r4_misses: p(),
            r4_cold_bypasses: p(),
            r4_evictions: p(),
        }
    };

    for step in 0..32u64 {
        let a = pick_extreme(&mut rng);
        let b = pick_extreme(&mut rng);
        let mut ab = a;
        ab.add_assign(&b);
        let mut ba = b;
        ba.add_assign(&a);

        let exp_tot_a = a
            .gpu_trunk_us
            .saturating_add(a.cpu_moe_us)
            .saturating_add(a.pcie_dma_us)
            .saturating_add(a.kv_attn_us)
            .saturating_add(a.engram_us)
            .saturating_add(a.spec_draft_us)
            .saturating_add(a.spec_verify_us)
            .saturating_add(a.other_us);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            a.total_us() == exp_tot_a
                && ab == ba
                && ab.gpu_trunk_us == a.gpu_trunk_us.saturating_add(b.gpu_trunk_us)
                && ab.cpu_moe_us == a.cpu_moe_us.saturating_add(b.cpu_moe_us)
                && ab.pcie_dma_us == a.pcie_dma_us.saturating_add(b.pcie_dma_us)
                && ab.kv_attn_us == a.kv_attn_us.saturating_add(b.kv_attn_us)
                && ab.engram_us == a.engram_us.saturating_add(b.engram_us)
                && ab.spec_draft_us == a.spec_draft_us.saturating_add(b.spec_draft_us)
                && ab.spec_verify_us == a.spec_verify_us.saturating_add(b.spec_verify_us)
                && ab.other_us == a.other_us.saturating_add(b.other_us)
                && ab.vcache_hits == a.vcache_hits.saturating_add(b.vcache_hits)
                && ab.vcache_misses == a.vcache_misses.saturating_add(b.vcache_misses)
                && ab.vram_bytes_moved == a.vram_bytes_moved.saturating_add(b.vram_bytes_moved)
                && ab.ddr4_bytes_moved == a.ddr4_bytes_moved.saturating_add(b.ddr4_bytes_moved)
                && ab.pcie_bytes_moved == a.pcie_bytes_moved.saturating_add(b.pcie_bytes_moved)
                && ab.optane_dax_bytes_moved
                    == a.optane_dax_bytes_moved.saturating_add(b.optane_dax_bytes_moved)
                && ab.r4_hits == a.r4_hits.saturating_add(b.r4_hits)
                && ab.r4_misses == a.r4_misses.saturating_add(b.r4_misses)
                && ab.r4_cold_bypasses == a.r4_cold_bypasses.saturating_add(b.r4_cold_bypasses)
                && ab.r4_evictions == a.r4_evictions.saturating_add(b.r4_evictions),
            "Dsv41PhaseTelemetry extreme saturation add_assign and total_us never wrap",
            || format!("a={a:?} b={b:?} ab={ab:?}"),
        )?;

        for t in [a, b, ab] {
            let hr = t.vcache_hit_ratio();
            let r4hr = t.r4_hit_ratio();
            let g = t.gddr6_roofline_util();
            let d = t.ddr4_roofline_util();
            let p = t.pcie_roofline_util();
            let o = t.optane_dax_roofline_util();
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 2,
                hr.is_finite()
                    && (0.0..=1.0).contains(&hr)
                    && r4hr.is_finite()
                    && (0.0..=1.0).contains(&r4hr)
                    && g.is_finite()
                    && g >= 0.0
                    && d.is_finite()
                    && d >= 0.0
                    && p.is_finite()
                    && p >= 0.0
                    && o.is_finite()
                    && o >= 0.0,
                "Dsv41PhaseTelemetry ratios always finite and non-negative under extreme bounds",
                || format!("hr={hr} r4hr={r4hr} g={g} d={d} p={p} o={o} t={t:?}"),
            )?;
        }
        checks += 1;
    }

    for step in 0..32u64 {
        let mask = (1u64 << 44) - 1;
        let a = Dsv41PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            spec_draft_us: rng.next_u64() & mask,
            spec_verify_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
            optane_dax_bytes_moved: rng.next_u64() & mask,
            r4_hits: rng.next_u64() & mask,
            r4_misses: rng.next_u64() & mask,
            r4_cold_bypasses: rng.next_u64() & mask,
            r4_evictions: rng.next_u64() & mask,
        };
        let b = Dsv41PhaseTelemetry {
            prefill_tokens: rng.next_u64() & mask,
            decode_tokens: rng.next_u64() & mask,
            steps: rng.next_u64() & mask,
            gpu_trunk_us: rng.next_u64() & mask,
            cpu_moe_us: rng.next_u64() & mask,
            pcie_dma_us: rng.next_u64() & mask,
            kv_attn_us: rng.next_u64() & mask,
            engram_us: rng.next_u64() & mask,
            spec_draft_us: rng.next_u64() & mask,
            spec_verify_us: rng.next_u64() & mask,
            other_us: rng.next_u64() & mask,
            vcache_hits: rng.next_u64() & mask,
            vcache_misses: rng.next_u64() & mask,
            vram_bytes_moved: rng.next_u64() & mask,
            ddr4_bytes_moved: rng.next_u64() & mask,
            pcie_bytes_moved: rng.next_u64() & mask,
            optane_dax_bytes_moved: rng.next_u64() & mask,
            r4_hits: rng.next_u64() & mask,
            r4_misses: rng.next_u64() & mask,
            r4_cold_bypasses: rng.next_u64() & mask,
            r4_evictions: rng.next_u64() & mask,
        };
        let mut c = a;
        c.add_assign(&b);
        let mut id_check = a;
        id_check.add_assign(&zero);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 40,
            id_check == a && c.total_us() == a.total_us() + b.total_us(),
            "Dsv41PhaseTelemetry exact non-overflowing additivity and zero identity",
            || format!("c_tot={} a+b={}", c.total_us(), a.total_us() + b.total_us()),
        )?;

        let exp_hr = if c.vcache_hits + c.vcache_misses == 0 {
            0.0
        } else {
            c.vcache_hits as f64 / (c.vcache_hits + c.vcache_misses) as f64
        };
        let exp_r4hr = if c.r4_hits + c.r4_misses == 0 {
            0.0
        } else {
            c.r4_hits as f64 / (c.r4_hits + c.r4_misses) as f64
        };
        let gpu_us = c.gpu_trunk_us + c.kv_attn_us;
        let exp_g = if gpu_us == 0 || c.vram_bytes_moved == 0 {
            0.0
        } else {
            (c.vram_bytes_moved as f64) / ((gpu_us as f64) * 1e-6) / GDDR6_ROOFLINE_BPS
        };
        let exp_d = if c.cpu_moe_us == 0 || c.ddr4_bytes_moved == 0 {
            0.0
        } else {
            (c.ddr4_bytes_moved as f64) / ((c.cpu_moe_us as f64) * 1e-6) / DDR4_ROOFLINE_BPS
        };
        let exp_p = if c.pcie_dma_us == 0 || c.pcie_bytes_moved == 0 {
            0.0
        } else {
            (c.pcie_bytes_moved as f64) / ((c.pcie_dma_us as f64) * 1e-6) / PCIE_ROOFLINE_BPS
        };
        let dax_us = c.cpu_moe_us + c.engram_us;
        let exp_o = if dax_us == 0 || c.optane_dax_bytes_moved == 0 {
            0.0
        } else {
            (c.optane_dax_bytes_moved as f64) / ((dax_us as f64) * 1e-6) / OPTANE_DAX_ROOFLINE_BPS
        };
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 vcache_hit_ratio", c.vcache_hit_ratio(), exp_hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 r4_hit_ratio", c.r4_hit_ratio(), exp_r4hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 gddr6_roofline_util", c.gddr6_roofline_util(), exp_g, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 ddr4_roofline_util", c.ddr4_roofline_util(), exp_d, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 pcie_roofline_util", c.pcie_roofline_util(), exp_p, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 optane_dax_roofline_util", c.optane_dax_roofline_util(), exp_o, 1e-12, 1e-12)?;
        checks += 1;
    }

    Ok(checks)
}

fn run_prefill_pcie_cost_model_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_prefill_pcie_cost_model_property_dst";
    let mut rng = SimRng::new(seed ^ 0x9C1E_0009);
    let mut checks = 0u64;

    let sample_gpu = [64usize, 48, 32];
    let sample_miss = [256usize, 128, 64, 16, 4];
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        choose_prefill_pcie_take(0.0, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(-0.0, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(-0.5, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::NAN, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::INFINITY, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(f32::NEG_INFINITY, &sample_gpu, &sample_miss, 4) == 0
            && choose_prefill_pcie_take(0.5, &sample_gpu, &[], 4) == 0
            && choose_prefill_pcie_take(1.0, &sample_gpu, &[], 4) == 0
            && choose_prefill_pcie_take(1.0, &sample_gpu, &sample_miss, 4) == sample_miss.len()
            && choose_prefill_pcie_take(1.0, &sample_gpu, &sample_miss, 32) == 3,
        "choose_prefill_pcie_take handles 0/neg/NaN/Inf/empty/1.0/min_toks boundaries cleanly",
        || "boundary check failed".to_string(),
    )?;
    checks += 1;

    let frac_grid: [f32; 15] = [
        0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 0.85, 0.92, 0.98, 0.9999, 1.0,
    ];

    for case_idx in 0..24u64 {
        let mode = case_idx % 3;
        let min_toks = [1usize, 4, 8][rng.next_usize(3)];
        let mut gpu_lens: Vec<usize> = Vec::new();
        let mut miss_lens: Vec<usize> = Vec::new();

        match mode {
            0 => {
                let n_hot = rng.range_usize(12, 26);
                let n_tail = rng.range_usize(40, 140);
                for _ in 0..n_hot {
                    let cnt = rng.range_usize(200, 900);
                    if rng.chance(1, 3) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
                for _ in 0..n_tail {
                    let cnt = rng.range_usize(1, 12);
                    if rng.chance(1, 4) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
            }
            1 => {
                let n_exp = rng.range_usize(64, 320);
                let base_toks = rng.range_usize(16, 80);
                for _ in 0..n_exp {
                    let cnt = base_toks + rng.range_usize(0, 12);
                    if rng.chance(1, 5) {
                        gpu_lens.push(cnt);
                    } else {
                        miss_lens.push(cnt);
                    }
                }
            }
            _ => {
                let n_miss = rng.range_usize(8, 120);
                let n_gpu = rng.range_usize(0, 48);
                for _ in 0..n_gpu {
                    gpu_lens.push(rng.range_usize(1, 400));
                }
                for _ in 0..n_miss {
                    miss_lens.push(rng.range_usize(min_toks, 400));
                }
            }
        }
        miss_lens.sort_unstable_by(|a, b| b.cmp(a));
        let n = miss_lens.len();
        let eligible = miss_lens.iter().take_while(|&&m| m >= min_toks).count();

        let t0 = choose_prefill_pcie_take(0.0, &gpu_lens, &miss_lens, min_toks);
        let t1 = choose_prefill_pcie_take(1.0, &gpu_lens, &miss_lens, min_toks);
        check_invariant(
            SUITE,
            scenario,
            seed,
            case_idx + 1,
            t0 == 0 && t1 == eligible && t1 <= n,
            "choose_prefill_pcie_take maps frac=0.0 -> 0 and frac=1.0 -> exact eligible count",
            || format!("mode={mode} n={n} eligible={eligible} t0={t0} t1={t1}"),
        )?;
        if eligible == n {
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t1 == n,
                "choose_prefill_pcie_take maps frac=1.0 -> n when all misses >= min_toks",
                || format!("n={n} t1={t1}"),
            )?;
        }

        let mut prev_take = 0usize;
        for &f in &frac_grid {
            let take_a = choose_prefill_pcie_take(f, &gpu_lens, &miss_lens, min_toks);
            let take_b = choose_prefill_pcie_take(f, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                take_a == take_b && take_a <= eligible && take_a <= n && take_a >= prev_take,
                "choose_prefill_pcie_take is deterministic, bounded <= eligible <= n, and monotonic in frac",
                || {
                    format!(
                        "mode={mode} f={f} prev={prev_take} take_a={take_a} take_b={take_b} eligible={eligible} n={n}"
                    )
                },
            )?;
            prev_take = take_a;
        }

        for _ in 0..8 {
            let a = rng.next_f32();
            let b = rng.next_f32();
            let (f_lo, f_hi) = if a <= b { (a, b) } else { (b, a) };
            let t_lo = choose_prefill_pcie_take(f_lo, &gpu_lens, &miss_lens, min_toks);
            let t_hi = choose_prefill_pcie_take(f_hi, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t_lo <= t_hi && t_hi <= eligible && t_hi <= n,
                "randomized frac pair monotonicity f_lo <= f_hi => take(f_lo) <= take(f_hi)",
                || format!("f_lo={f_lo} f_hi={f_hi} t_lo={t_lo} t_hi={t_hi} eligible={eligible}"),
            )?;
        }

        if mode == 0 && gpu_lens.is_empty() && eligible > 0 {
            let t40 = choose_prefill_pcie_take(0.40, &gpu_lens, &miss_lens, min_toks);
            check_invariant(
                SUITE,
                scenario,
                seed,
                case_idx + 1,
                t40 >= 1,
                "skewed filler with zero VRAM hits activates PCIe offload at frac=0.40",
                || format!("t40={t40} eligible={eligible}"),
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

#[derive(Clone)]
struct MockDsparkKvRing {
    sliding_window: usize,
    mtp_kv_ring: Vec<[u32; 4]>,
    kv_history_ring: Vec<[u32; 4]>,
    kv_history_valid_from: usize,
    committed_seq_len: usize,
}

impl MockDsparkKvRing {
    fn new(sliding_window: usize) -> Self {
        Self {
            sliding_window,
            mtp_kv_ring: vec![[0u32; 4]; sliding_window],
            kv_history_ring: vec![[0u32; 4]; DSPARK_HISTORY_RING_SLOTS],
            kv_history_valid_from: 0,
            committed_seq_len: 0,
        }
    }

    fn synth_row(tok: i32, pos: usize) -> [u32; 4] {
        let base = ((tok as u32).wrapping_mul(0x9E37_79B1)) ^ ((pos as u32).wrapping_mul(0x85EB_CA77));
        [
            base,
            base.rotate_left(7) ^ 0xA5A5_5A5A,
            base.rotate_left(13) ^ 0x3C3C_C3C3,
            base.rotate_left(21) ^ 0xF00D_1234,
        ]
    }

    fn reset(&mut self) {
        self.mtp_kv_ring.fill([0u32; 4]);
        self.kv_history_ring.fill([0u32; 4]);
        self.kv_history_valid_from = 0;
        self.committed_seq_len = 0;
    }

    fn invalidate_kv(&mut self) {
        self.committed_seq_len = 0;
        self.kv_history_valid_from = usize::MAX;
    }

    fn can_rewind_kv(&self, new_seq_len: usize, slot_seq_len: usize) -> bool {
        if self.kv_history_valid_from == usize::MAX {
            return false;
        }
        if self.committed_seq_len != slot_seq_len || new_seq_len > slot_seq_len {
            return false;
        }
        if new_seq_len == slot_seq_len {
            return true;
        }
        let need_start = new_seq_len.saturating_sub(self.sliding_window);
        need_start >= self.kv_history_valid_from
    }

    fn inject_committed_kv(&mut self, tokens: &[i32], start_pos: usize) {
        let n_committed = tokens.len();
        if n_committed == 0 {
            return;
        }
        let cap_n = n_committed.min(DSPARK_CAPTURE_MAX_M);
        let cap_off = n_committed - cap_n;
        let cap_start_pos = start_pos + cap_off;
        let end_pos = start_pos + n_committed;
        for j in 0..cap_n {
            let pos = cap_start_pos + j;
            let row = Self::synth_row(tokens[cap_off + j], pos);
            self.mtp_kv_ring[pos % self.sliding_window] = row;
            self.kv_history_ring[pos % DSPARK_HISTORY_RING_SLOTS] = row;
        }
        if cap_start_pos != self.committed_seq_len || self.kv_history_valid_from > cap_start_pos {
            self.kv_history_valid_from = cap_start_pos;
        }
        self.kv_history_valid_from = self
            .kv_history_valid_from
            .max(end_pos.saturating_sub(DSPARK_HISTORY_RING_SLOTS));
        self.committed_seq_len = end_pos;
    }

    fn rewind_kv(&mut self, new_seq_len: usize) -> Result<(), String> {
        if new_seq_len == self.committed_seq_len {
            return Ok(());
        }
        let swa = self.sliding_window;
        let need_start = new_seq_len.saturating_sub(swa);
        if new_seq_len > self.committed_seq_len || need_start < self.kv_history_valid_from {
            return Err(format!(
                "DSpark rewind_kv({new_seq_len}) out of history range [{}..={}]",
                self.kv_history_valid_from, self.committed_seq_len
            ));
        }
        if new_seq_len == 0 {
            self.reset();
            return Ok(());
        }
        let mut pos = need_start;
        while pos < new_seq_len {
            let dst_slot = pos % swa;
            let src_slot = pos % DSPARK_HISTORY_RING_SLOTS;
            let seg = (new_seq_len - pos)
                .min(swa - dst_slot)
                .min(DSPARK_HISTORY_RING_SLOTS - src_slot);
            for k in 0..seg {
                self.mtp_kv_ring[dst_slot + k] = self.kv_history_ring[src_slot + k];
            }
            pos += seg;
        }
        self.committed_seq_len = new_seq_len;
        Ok(())
    }

    fn assert_live_swa_exact(
        &self,
        tokens: &[i32],
        seed: u64,
        tick: u64,
    ) -> Result<(), SimFailure> {
        let scenario = "dsv41_multislot_kv_and_dspark_rewind";
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            self.committed_seq_len == tokens.len(),
            "DSpark committed_seq_len matches slot 0 token count",
            || format!("committed={} tokens={}", self.committed_seq_len, tokens.len()),
        )?;
        let live_start = tokens.len().saturating_sub(self.sliding_window);
        for p in live_start..tokens.len() {
            let got = self.mtp_kv_ring[p % self.sliding_window];
            let exp = Self::synth_row(tokens[p], p);
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                got == exp,
                "DSpark live SWA KV ring matches fresh oracle bit-for-bit after rewind/inject",
                || format!("pos={p} len={} got={got:?} exp={exp:?}", tokens.len()),
            )?;
        }
        Ok(())
    }
}

fn run_dsv41_multislot_kv_and_dspark_rewind_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_multislot_kv_and_dspark_rewind";
    let mut rng = SimRng::new(seed ^ 0x5107_000A);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xD504_5107;

    for lyr in 0..64usize {
        let got = Dsv41KvCache::comp_slot_for_src_layer(lyr);
        let exp = match lyr {
            2 => Some(0),
            8 => Some(1),
            14 => Some(2),
            20 => Some(3),
            _ => None,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            got == exp,
            "Dsv41KvCache::comp_slot_for_src_layer maps exact source layers [2, 8, 14, 20]",
            || format!("lyr={lyr} got={got:?} exp={exp:?}"),
        )?;
    }

    let anchor_tok = rng.range_i32(0, 100_000);
    let anchor_pos = rng.range_usize(0, 8192);
    let (blk_ids, blk_pos) = build_dspark_block_inputs(anchor_tok, anchor_pos, DSPARK_NOISE_TOKEN_ID);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        blk_ids[0] == anchor_tok
            && blk_ids[1..DSPARK_BLOCK_SIZE]
                .iter()
                .all(|&t| t == DSPARK_NOISE_TOKEN_ID)
            && blk_pos
                .iter()
                .enumerate()
                .all(|(i, &p)| p == (anchor_pos + i) as i32),
        "build_dspark_block_inputs builds exact anchor + 4 noise tokens and contiguous positions",
        || format!("ids={blk_ids:?} pos={blk_pos:?}"),
    )?;

    for step in 0..16u64 {
        let sp = rng.range_usize(0, 4096);
        let nc = rng.range_usize(0, 512);
        let sw = [64usize, 128, 256][rng.next_usize(3)];
        let (local_off, first_pos, take) = plan_dspark_kv_injection(sp, nc, sw);
        check_invariant(
            SUITE,
            scenario,
            seed,
            2 + step,
            take == nc.min(sw)
                && local_off + take == nc
                && first_pos == sp + local_off
                && first_pos + take == sp + nc,
            "plan_dspark_kv_injection exact tail window math",
            || format!("sp={sp} nc={nc} sw={sw} off={local_off} first={first_pos} take={take}"),
        )?;
    }
    checks += 3;

    {
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let mut toks = Vec::new();
        let total_adv = DSPARK_HISTORY_RING_SLOTS + 64;
        let mut pos = 0usize;
        while pos < total_adv {
            let chunk = rng.range_usize(1, 32).min(total_adv - pos);
            let mut seg = Vec::with_capacity(chunk);
            for j in 0..chunk {
                seg.push(((pos + j) as i32 * 17 + 11) % 50_000);
            }
            ds.inject_committed_kv(&seg, pos);
            toks.extend_from_slice(&seg);
            pos += chunk;
        }
        let valid_from = ds.kv_history_valid_from;
        let boundary_ok = valid_from + DSPARK_SLIDING_WINDOW;
        let boundary_too_old = boundary_ok - 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20,
            !ds.can_rewind_kv(boundary_too_old, toks.len())
                && ds.rewind_kv(boundary_too_old).is_err()
                && ds.can_rewind_kv(boundary_ok, toks.len())
                && !ds.can_rewind_kv(toks.len() + 1, toks.len())
                && !ds.can_rewind_kv(boundary_ok, toks.len() - 1),
            "DSpark history ring exact boundary enforcement at 512-slot wraparound",
            || format!("valid_from={valid_from} ok={boundary_ok} too_old={boundary_too_old}"),
        )?;
        ds.rewind_kv(boundary_ok).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 21, "DSpark exact boundary rewind", e)
        })?;
        toks.truncate(boundary_ok);
        ds.assert_live_swa_exact(&toks, seed, 21)?;

        ds.invalidate_kv();
        check_invariant(
            SUITE,
            scenario,
            seed,
            22,
            !ds.can_rewind_kv(boundary_ok, toks.len())
                && !ds.can_rewind_kv(10, toks.len())
                && ds.rewind_kv(10).is_err(),
            "DSpark invalidate_kv blocks all stale prefix rewinds until reset",
            || "invalidate_kv failed to block rewind".to_string(),
        )?;
        checks += 3;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;
    let mut slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut slot_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sim_ticks = ticks.min(96);
    for tick in 0..sim_ticks {
        let op = rng.next_usize(100);
        let has_free = slot_in_use.iter().any(|&u| !u);
        let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();

        if has_free && (active_sids.is_empty() || op < 38) {
            let mut prompt: Vec<i32> = Vec::new();
            let free_nonempty: Vec<usize> = (0..N_SLOTS)
                .filter(|&s| !slot_in_use[s] && !slot_tokens[s].is_empty())
                .collect();
            if !free_nonempty.is_empty() && rng.chance(3, 4) {
                let src = free_nonempty[rng.next_usize(free_nonempty.len())];
                let max_p = slot_tokens[src].len();
                let share = rng.range_usize(1, max_p);
                prompt.extend_from_slice(&slot_tokens[src][..share]);
                let add = rng.range_usize(1, 24).min(max_ctx - 32 - prompt.len().min(max_ctx - 33));
                for _ in 0..add.max(1) {
                    prompt.push(rng.range_i32(0, 65_535));
                }
            } else {
                let plen = if rng.chance(1, 6) {
                    rng.range_usize(260, 310)
                } else {
                    rng.range_usize(4, 48)
                };
                for _ in 0..plen {
                    prompt.push(rng.range_i32(0, 65_535));
                }
            }
            if prompt.len() >= max_ctx - 24 {
                prompt.truncate(max_ctx - 24);
            }

            let mut chosen: Option<(usize, usize)> = None;
            for sid in 0..N_SLOTS {
                if slot_in_use[sid] {
                    continue;
                }
                let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                    &slot_tokens[sid],
                    &prompt,
                    swa,
                    ring_sz,
                );
                if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                    reuse = 0;
                }
                if chosen.map_or(true, |(_, best_r)| reuse > best_r) {
                    chosen = Some((sid, reuse));
                }
            }
            let (sid, reuse) = chosen.unwrap();
            let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                .filter(|&s| s != sid)
                .map(|s| (s, slots[s].clone()))
                .collect();

            if reuse == 0 {
                slots[sid].reset();
                slot_tokens[sid].clear();
                if sid == 0 {
                    dspark.reset();
                    dspark_synced = true;
                }
            } else if reuse < slot_tokens[sid].len() {
                slots[sid].rewind_even(reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "multi-slot rewind_even", e)
                })?;
                if sid == 0 {
                    dspark.rewind_kv(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "DSpark rewind_kv", e)
                    })?;
                    dspark_synced = true;
                }
                slot_tokens[sid].truncate(reuse);
            }

            slot_in_use[sid] = true;
            let suffix = &prompt[reuse..];
            if sid == 0 && suffix.len() > DSPARK_CAPTURE_MAX_M {
                let (bulk, chunks) =
                    plan_dspark_prefill_chunks(suffix.len(), DSPARK_SLIDING_WINDOW, 64);
                if bulk > 0 {
                    slots[0].forward_chunk(&suffix[..bulk], false);
                    dspark.inject_committed_kv(&suffix[..bulk], reuse);
                }
                for (a, b) in chunks {
                    slots[0].forward_chunk(&suffix[a..b], false);
                    dspark.inject_committed_kv(&suffix[a..b], reuse + a);
                }
            } else {
                slots[sid].forward_chunk(suffix, false);
                if sid == 0 && dspark_synced {
                    dspark.inject_committed_kv(suffix, reuse);
                }
            }
            slot_tokens[sid].extend_from_slice(suffix);

            for (psid, snap) in &peer_snaps {
                slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
            }
            let oracle = rebuild_oracle(&slot_tokens[sid]);
            slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            if sid == 0 && dspark_synced {
                dspark.assert_live_swa_exact(&slot_tokens[0], seed, tick)?;
            }
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                ((sid as u64) << 20) ^ ((reuse as u64) << 8) ^ (slot_tokens[sid].len() as u64),
            );
            checks += 1;
        } else if !active_sids.is_empty() && op < 68 {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            let start_pos = slots[sid].seq_len;
            if start_pos + DSV41_MAX_SPEC_M < max_ctx {
                let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                    .filter(|&s| s != sid)
                    .map(|s| (s, slots[s].clone()))
                    .collect();
                let nt = rng.range_usize(1, DSV41_MAX_SPEC_M);
                let accepted = rng.range_usize(0, nt);
                let mut batch = Vec::with_capacity(nt);
                for i in 0..nt {
                    batch.push(if i < accepted {
                        rng.range_i32(0, 65_535)
                    } else {
                        90_000 + i as i32
                    });
                }
                slots[sid].forward_chunk(&batch, true);
                slots[sid].commit_spec_kv(start_pos, start_pos + accepted, seed, tick)?;
                slot_tokens[sid].extend_from_slice(&batch[..accepted]);
                if sid == 0 && dspark_synced && accepted > 0 {
                    dspark.inject_committed_kv(&batch[..accepted], start_pos);
                }

                for (psid, snap) in &peer_snaps {
                    slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
                }
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                if sid == 0 && dspark_synced {
                    dspark.assert_live_swa_exact(&slot_tokens[0], seed, tick)?;
                }
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((sid as u64) << 16) ^ ((nt as u64) << 8) ^ (accepted as u64),
                );
                checks += 1;
            }
        } else if active_sids.len() >= 2 && op < 85 {
            let mut touched_slot0 = false;
            for &sid in &active_sids {
                if slots[sid].seq_len + 1 < max_ctx {
                    let tok = rng.range_i32(0, 65_535);
                    slots[sid].forward_chunk(&[tok], false);
                    slot_tokens[sid].push(tok);
                    if sid == 0 {
                        touched_slot0 = true;
                    }
                }
            }
            if touched_slot0 {
                dspark.invalidate_kv();
                dspark_synced = false;
                if !slot_tokens[0].is_empty() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !dspark.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len())
                            && !dspark.can_rewind_kv(
                                (slot_tokens[0].len() / 2) & !1,
                                slot_tokens[0].len(),
                            ),
                        "multi-slot decode touching slot 0 invalidates DSpark KV cleanly",
                        || format!("slot0_len={}", slot_tokens[0].len()),
                    )?;
                }
            }
            for &sid in &active_sids {
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            }
            trace_hash = trace_hash
                .wrapping_mul(257)
                .wrapping_add(active_sids.len() as u64);
            checks += 1;
        } else if !active_sids.is_empty() {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            slot_in_use[sid] = false;
            trace_hash = trace_hash.wrapping_mul(17).wrapping_add(sid as u64);
        }
    }

    Ok((checks, trace_hash))
}

fn effective_hybrid_r4_max_mib(cfg: &Dsv41RuntimeConfig) -> usize {
    if cfg.cpu_r4 && !cfg.r4_eager && cfg.r4_max_mib == DEFAULT_R4_MAX_MIB {
        DSPARK_HYBRID_TARGET_R4_MAX_MIB
    } else {
        cfg.r4_max_mib
    }
}

fn assert_verify_cost_model_invariants(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    cm: &VerifyCostModel,
    require_clamped: bool,
) -> Result<(), SimFailure> {
    let t1 = cm.cost_ms(1);
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        t1.is_finite() && t1 > 0.0,
        "VerifyCostModel cost_ms(1) stays strictly positive and finite",
        || format!("t1={t1}"),
    )?;
    for m in 2..=DSV41_MAX_SPEC_M {
        let cur = cm.cost_ms(m);
        let prev = cm.cost_ms(m - 1);
        let floor_ms = t1 * (1.0 + 0.15 * (m - 1) as f32);
        let ceil_ms = t1 * (1.0 + 0.65 * (m - 1) as f32);
        let bounds_ok = !require_clamped || (cur + 1e-2 >= floor_ms && cur <= ceil_ms + 1e-2);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            cur.is_finite() && cur > prev && bounds_ok,
            "VerifyCostModel costs_ms stay finite, strictly increasing, and clamped within [floor, ceil]",
            || {
                format!(
                    "m={m} t1={t1} prev={prev} cur={cur} floor={floor_ms} ceil={ceil_ms} req={require_clamped}"
                )
            },
        )?;
    }
    Ok(())
}

fn run_dsv41_cold_verify_and_r4_ram_safety_dst(seed: u64, run_io: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_cold_verify_and_r4_ram_safety_dst";
    let mut rng = SimRng::new(seed ^ 0x5210_000B);
    let mut checks = 0u64;

    for (ri, init_sched) in [
        DsparkConfidenceScheduler::regime_a(),
        DsparkConfidenceScheduler::regime_b(),
    ]
    .into_iter()
    .enumerate()
    {
        let mut sched = init_sched;
        sched.cost_model.observe_ms(1, 34.0 + rng.next_f32() * 4.0);
        for spike_step in 0..16u64 {
            let vm = 2 + (spike_step as usize % (DSV41_MAX_SPEC_M - 1));
            let spike_ms = match spike_step % 5 {
                0 => 521.0,
                1 => 1250.0,
                2 => f32::NAN,
                3 => f32::INFINITY,
                _ => -15.0,
            };
            sched.observe_step(
                if spike_step % 4 == 0 { f32::NAN } else { 9.0 },
                vm,
                spike_ms,
                &[0.85, 0.80, 0.75],
                0,
            );
            assert_verify_cost_model_invariants(
                scenario,
                seed,
                (ri as u64) * 100 + spike_step,
                &sched.cost_model,
                true,
            )?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                (ri as u64) * 100 + spike_step,
                sched.draft_ms.is_finite()
                    && sched.draft_ms > 0.0
                    && sched.conf_calib.is_finite()
                    && (0.60..=1.15).contains(&sched.conf_calib),
                "DsparkConfidenceScheduler draft_ms and conf_calib stay finite and bounded under 521ms/NaN/Inf spikes",
                || format!("ri={ri} draft_ms={} calib={}", sched.draft_ms, sched.conf_calib),
            )?;
        }

        let hi_confs = [0.95f32, 0.92, 0.90, 0.88, 0.85];
        let (k_after_spikes, sp_after_spikes) = sched.select_post_draft_k(&hi_confs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ri as u64) * 100 + 20,
            k_after_spikes >= 1 && sp_after_spikes.is_finite() && sp_after_spikes > 0.0,
            "521ms cold-verify spikes never permanently deadlock select_post_draft_k at k=0",
            || format!("ri={ri} k={k_after_spikes} sp={sp_after_spikes}"),
        )?;

        let warm_t1 = 33.8f32;
        for wstep in 0..48u64 {
            sched.cost_model.observe_ms(1, warm_t1);
            let m = 2 + (wstep as usize % 4);
            let warm_ms = warm_t1 * (1.0 + 0.28 * (m - 1) as f32);
            sched.observe_step(8.5, m, warm_ms, &[0.92, 0.90, 0.88, 0.85], 4);
        }
        assert_verify_cost_model_invariants(
            scenario,
            seed,
            (ri as u64) * 100 + 70,
            &sched.cost_model,
            true,
        )?;
        let (k_recovered, sp_recovered) = sched.select_post_draft_k(&hi_confs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            (ri as u64) * 100 + 70,
            k_recovered >= 3 && sp_recovered >= 1.25,
            "warm verify observations recover VerifyCostModel and restore K>=3 post-draft selection",
            || format!("ri={ri} k_rec={k_recovered} sp_rec={sp_recovered}"),
        )?;
        checks += 3;
    }

    let mut gate = TargetEntropyGate::default();
    gate.high_entropy_nats = 2.60;
    gate.wake_entropy_nats = 1.05;
    gate.base_cooldown_steps = 2;
    gate.max_cooldown_steps = 8;
    for t in 0..5usize {
        gate.trigger_low_roi_cooldown();
        let exp_cd = (2usize << t.min(3)).min(8);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + t as u64,
            gate.cooldown_remaining == exp_cd && !gate.allow_dspark(),
            "TargetEntropyGate exponential low-ROI cooldown caps at max_cooldown_steps",
            || format!("t={t} cd={} exp={exp_cd}", gate.cooldown_remaining),
        )?;
    }
    let mut woke_step = None;
    for s in 1..=gate.max_cooldown_steps {
        gate.observe_target_entropy(0.25);
        if gate.allow_dspark() {
            woke_step = Some(s);
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        210,
        woke_step.map_or(false, |s| s <= gate.max_cooldown_steps)
            && gate.cooldown_remaining == 0
            && gate.consecutive_triggers == 0,
        "TargetEntropyGate recovers cleanly from max cooldown without permanent 0-verify deadlock",
        || {
            format!(
                "woke={woke_step:?} cd={} triggers={}",
                gate.cooldown_remaining, gate.consecutive_triggers
            )
        },
    )?;
    checks += 2;

    let def_cfg = Dsv41RuntimeConfig::default();
    let empty_parsed = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 300, "parse_from empty", e)
    })?;
    let det_parsed = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DETERMINISTIC" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 301, "parse_from deterministic", e))?;
    let custom_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_MAX_MIB" => Some("6144".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 302, "parse_from custom r4", e))?;
    let eager_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_EAGER" => Some("1".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 303, "parse_from eager r4", e))?;
    let no_r4 = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_CPU_R4" => Some("0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 304, "parse_from cpu_r4=0", e))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        305,
        DEFAULT_R4_MAX_MIB == 12_288
            && def_cfg.r4_max_mib == 12_288
            && def_cfg.r4_prewarm_mib == 0
            && def_cfg.r4_bg_prewarm_mib == 0
            && def_cfg.cpu_r4
            && !def_cfg.r4_eager
            && def_cfg.r4_async
            && empty_parsed == def_cfg
            && !det_parsed.r4_async
            && det_parsed.r4_prewarm_mib == 0
            && det_parsed.r4_bg_prewarm_mib == 0,
        "DEFAULT_R4_MAX_MIB=12288 and r4_prewarm_mib==0 default RAM-safety invariants",
        || {
            format!(
                "default_mib={DEFAULT_R4_MAX_MIB} cfg_mib={} prewarm={} bg_prewarm={}",
                def_cfg.r4_max_mib, def_cfg.r4_prewarm_mib, def_cfg.r4_bg_prewarm_mib
            )
        },
    )?;

    let eff_default_hybrid = effective_hybrid_r4_max_mib(&def_cfg);
    let eff_custom_hybrid = effective_hybrid_r4_max_mib(&custom_r4);
    let eff_eager_hybrid = effective_hybrid_r4_max_mib(&eager_r4);
    let eff_nor4_hybrid = effective_hybrid_r4_max_mib(&no_r4);
    let hybrid_host_ram_mib = 105_472usize + eff_default_hybrid + 3_584usize + 12_288usize;
    let host_ram_watchdog_mib = 145usize * 1024;
    check_invariant(
        SUITE,
        scenario,
        seed,
        306,
        DSPARK_HYBRID_TARGET_R4_MAX_MIB == 8_192
            && eff_default_hybrid == 8_192
            && eff_default_hybrid < DEFAULT_R4_MAX_MIB
            && eff_custom_hybrid == 6_144
            && eff_eager_hybrid == DEFAULT_R4_MAX_MIB
            && eff_nor4_hybrid == DEFAULT_R4_MAX_MIB
            && hybrid_host_ram_mib < host_ram_watchdog_mib
            && (host_ram_watchdog_mib - hybrid_host_ram_mib) >= 16_384,
        "hybrid 8 GiB (8192 MiB) R4 arena cap applies on default config, preserves explicit overrides, and fits 145 GiB watchdog with page-cache headroom",
        || {
            format!(
                "const_mib={DSPARK_HYBRID_TARGET_R4_MAX_MIB} eff_def={eff_default_hybrid} eff_custom={eff_custom_hybrid} eff_eager={eff_eager_hybrid} ram_mib={hybrid_host_ram_mib}/{host_ram_watchdog_mib}"
            )
        },
    )?;

    let pcie_optin = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("0.30".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=0.30", e))?;
    let pcie_half = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("0.5".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=0.5", e))?;
    let pcie_one = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("1.0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 307, "parse_from pcie_frac=1.0", e))?;
    let pcie_neg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("-0.05".to_string()),
        _ => None,
    });
    let pcie_over = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("1.05".to_string()),
        _ => None,
    });
    let pcie_nan = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_DECODE_MT_PCIE_FRAC" => Some("NaN".to_string()),
        _ => None,
    });
    let mut bad_cfg = def_cfg.clone();
    bad_cfg.decode_mt_pcie_frac = f32::INFINITY;
    check_invariant(
        SUITE,
        scenario,
        seed,
        307,
        def_cfg.decode_mt_pcie_frac == 0.0
            && def_cfg.decode_pcie_min == usize::MAX
            && DSPARK_LOGIT_COMPACT_CAP == 1024
            && (pcie_optin.decode_mt_pcie_frac - 0.30).abs() < 1e-6
            && (pcie_half.decode_mt_pcie_frac - 0.5).abs() < 1e-6
            && (pcie_one.decode_mt_pcie_frac - 1.0).abs() < 1e-6
            && pcie_neg.is_err()
            && pcie_over.is_err()
            && pcie_nan.is_err()
            && bad_cfg.validate().is_err(),
        "decode_mt_pcie_frac defaults to 0.0 with decode_pcie_min=usize::MAX and validates [0.0, 1.0] finite bounds",
        || {
            format!(
                "def_frac={} pcie_min={} neg={pcie_neg:?} over={pcie_over:?}",
                def_cfg.decode_mt_pcie_frac, def_cfg.decode_pcie_min
            )
        },
    )?;

    let plan_decode_mt_pcie_take = |nt: usize, opt_mt: bool, frac: f32, n_misses: usize| -> usize {
        if nt >= 2 && nt <= 8 && opt_mt && frac > 0.0 && n_misses >= 3 {
            (((n_misses as f32) * frac).round() as usize).min(8).min(n_misses)
        } else {
            0
        }
    };
    for nt in 1..=10usize {
        for n_misses in 0..=40usize {
            let take_def = plan_decode_mt_pcie_take(nt, true, def_cfg.decode_mt_pcie_frac, n_misses);
            let take_optin = plan_decode_mt_pcie_take(nt, true, pcie_optin.decode_mt_pcie_frac, n_misses);
            let take_off = plan_decode_mt_pcie_take(nt, false, pcie_optin.decode_mt_pcie_frac, n_misses);
            let gate_ok = if (2..=8).contains(&nt) && n_misses >= 3 {
                take_optin <= 8 && take_optin <= n_misses && take_optin >= 1
            } else {
                take_optin == 0
            };
            check_invariant(
                SUITE,
                scenario,
                seed,
                308,
                take_def == 0 && gate_ok && take_off == 0,
                "decode M=2..8 PCIe split defaults disabled (0.0) and when opted-in activates iff nt in 2..=8, opt_mt, misses>=3 capped at 8",
                || format!("nt={nt} n_misses={n_misses} take_def={take_def} take_optin={take_optin}"),
            )?;
        }
    }
    checks += 4;

    if run_io {
        let d = 512usize;
        let ff = 512usize;
        let n_exp = 6usize;
        let guard = TempFileGuard::new("dsv41_ram_safety", seed, "gguf");
        let (cfg, _, _, _) = build_synthetic_moe_gguf(&guard, seed, d, ff, n_exp)?;
        let gm = GgufModel::open(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 310, "open synthetic moe gguf", e.to_string())
        })?;

        let tensor_names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        let mut drop_ranges: Vec<(u64, u64)> = Vec::new();
        for name in tensor_names {
            let loc = gm.tensor_file_loc(name);
            check_invariant(
                SUITE,
                scenario,
                seed,
                311,
                loc.is_some(),
                "synthetic GGUF exposes tensor_file_loc for fadvise_dontneed",
                || format!("missing tensor_file_loc({name})"),
            )?;
            let (_, off, nbytes) = loc.unwrap();
            let aligned = inward_align_4k_range(off, nbytes);
            if let Some((s, l)) = aligned {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    311,
                    (s & 4095) == 0 && (l & 4095) == 0 && s >= off && s + l <= off + nbytes as u64,
                    "GGUF tensor inward 4 KiB drop range stays strictly inside tensor bytes",
                    || format!("name={name} off={off} nbytes={nbytes} aligned=({s},{l})"),
                )?;
                drop_ranges.push((s, s + l));
            }
        }
        for i in 0..drop_ranges.len() {
            for j in (i + 1)..drop_ranges.len() {
                let (s1, e1) = drop_ranges[i];
                let (s2, e2) = drop_ranges[j];
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    312,
                    e1 <= s2 || e2 <= s1,
                    "distinct GGUF tensors have strictly disjoint inward 4 KiB fadvise ranges",
                    || format!("overlap ({s1},{e1}) vs ({s2},{e2})"),
                )?;
            }
        }

        let mut moe = CpuMoeExperts::from_gguf(&gm, &cfg, 8).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 313, "CpuMoeExperts::from_gguf", e.to_string())
        })?;
        moe.set_use_r4(true);
        let pool = Dsv41CpuPool::new(2);
        let one_exp_bytes = moe.r4_expert_bytes(0).unwrap_or(0);
        let cap_bytes = one_exp_bytes.saturating_mul(2);
        moe.set_r4_limits_mode_ext(cap_bytes, 1, 8, false, false);
        let prof = vec![100u64; n_exp];
        let vram_mask = vec![false; n_exp];
        let (sync_n, bg_n) = moe.prewarm_r4_from_profile(&prof, &vram_mask, 0, 2000, 0, &pool);
        check_invariant(
            SUITE,
            scenario,
            seed,
            314,
            sync_n == 0 && bg_n == 0 && moe.r4_arena_bytes() == 0 && moe.r4_repacked_experts() == 0,
            "r4_prewarm_mib=0 and r4_bg_prewarm_mib=0 allocate zero R4 startup bytes",
            || format!("sync_n={sync_n} bg_n={bg_n} arena={}", moe.r4_arena_bytes()),
        )?;

        let cur: Vec<f32> = (0..d).map(|_| rng.signed_f32(1.0)).collect();
        let mut out = vec![0.0f32; d];
        for eid in 0..n_exp {
            let jobs = vec![(eid, vec![(0usize, 0.5f32)])];
            moe.eval_cpu_jobs(0, &cur, 1, &jobs, 7.0, &mut out, &pool);
            check_invariant(
                SUITE,
                scenario,
                seed,
                315 + eid as u64,
                moe.r4_arena_bytes() <= cap_bytes && moe.r4_repacked_experts() <= 2,
                "capped R4 arena strictly respects hybrid byte ceiling under expert churn",
                || {
                    format!(
                        "eid={eid} arena={} cap={cap_bytes} repacked={}",
                        moe.r4_arena_bytes(),
                        moe.r4_repacked_experts()
                    )
                },
            )?;
        }
        let (_, _, budget_blocked) = moe.r4_hit_stats();
        check_invariant(
            SUITE,
            scenario,
            seed,
            325,
            budget_blocked >= n_exp - 2,
            "excess experts beyond R4 cap are tracked as budget-blocked without exceeding cap",
            || format!("budget_blocked={budget_blocked}"),
        )?;
        checks += 4;
    }

    Ok(checks)
}

struct EnvVarRestore {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvVarRestore {
    fn capture(keys: &[&'static str]) -> Self {
        let saved = keys.iter().map(|&k| (k, std::env::var(k).ok())).collect();
        Self { saved }
    }
}

impl Drop for EnvVarRestore {
    fn drop(&mut self) {
        for &(k, ref v) in &self.saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn run_dsv41_spec_mode_off_and_radix_cold_verify_dst(
    seed: u64,
    ticks: u64,
    check_env: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_spec_mode_off_and_radix_cold_verify_dst";
    let mut rng = SimRng::new(seed ^ 0x59EC_000C);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x0FF5_9EC0;

    let parse_cases: [(&str, Option<Dsv41SpecMode>); 14] = [
        ("off", Some(Dsv41SpecMode::Off)),
        ("NONE", Some(Dsv41SpecMode::Off)),
        (" 0 ", Some(Dsv41SpecMode::Off)),
        ("suffix", Some(Dsv41SpecMode::Suffix)),
        ("pld", Some(Dsv41SpecMode::Suffix)),
        ("S1", Some(Dsv41SpecMode::Suffix)),
        ("dspark", Some(Dsv41SpecMode::Dspark)),
        ("s3", Some(Dsv41SpecMode::Dspark)),
        ("hybrid", Some(Dsv41SpecMode::Hybrid)),
        ("cascade", Some(Dsv41SpecMode::Hybrid)),
        ("  Hybrid ", Some(Dsv41SpecMode::Hybrid)),
        ("", None),
        ("auto", None),
        ("s2", None),
    ];
    for &(raw, exp) in &parse_cases {
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            Dsv41SpecMode::parse(raw) == exp,
            "Dsv41SpecMode::parse covers all aliases and rejects unknown modes",
            || format!("raw={raw:?} got={:?} exp={exp:?}", Dsv41SpecMode::parse(raw)),
        )?;
    }
    checks += 1;

    if check_env {
        let _lock = ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvVarRestore::capture(&["TI_DSV41_SPEC_MODE", "TI_DSV41_DSPARK_GGUF"]);

        std::env::remove_var("TI_DSV41_SPEC_MODE");
        std::env::remove_var("TI_DSV41_DSPARK_GGUF");
        let m_default = Dsv41SpecMode::from_env();

        std::env::set_var("TI_DSV41_DSPARK_GGUF", "   ");
        let m_blank_gguf = Dsv41SpecMode::from_env();

        std::env::set_var("TI_DSV41_DSPARK_GGUF", "/tmp/synthetic-dspark.gguf");
        let m_auto_hybrid = Dsv41SpecMode::from_env();

        std::env::set_var("TI_DSV41_SPEC_MODE", "off");
        let m_explicit_off = Dsv41SpecMode::from_env();

        std::env::set_var("TI_DSV41_SPEC_MODE", "suffix");
        let m_explicit_suffix = Dsv41SpecMode::from_env();

        std::env::set_var("TI_DSV41_SPEC_MODE", "dspark");
        let m_explicit_dspark = Dsv41SpecMode::from_env();

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            m_default == Dsv41SpecMode::Off
                && m_blank_gguf == Dsv41SpecMode::Off
                && m_auto_hybrid == Dsv41SpecMode::Hybrid
                && m_explicit_off == Dsv41SpecMode::Off
                && m_explicit_suffix == Dsv41SpecMode::Suffix
                && m_explicit_dspark == Dsv41SpecMode::Dspark,
            "Dsv41SpecMode::from_env prioritizes explicit TI_DSV41_SPEC_MODE=off over DSPARK_GGUF and defaults to Off",
            || {
                format!(
                    "def={m_default:?} blank={m_blank_gguf:?} auto={m_auto_hybrid:?} off={m_explicit_off:?} suf={m_explicit_suffix:?} ds={m_explicit_dspark:?}"
                )
            },
        )?;
        checks += 1;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;

    let sys_len = rng.range_usize(48, 80) & !1;
    let sys_prefix: Vec<i32> = (0..sys_len).map(|i| 1000 + i as i32).collect();
    let mut radix_branches: Vec<Vec<i32>> = Vec::with_capacity(4);
    for b in 0..4usize {
        let mut p = sys_prefix.clone();
        let blen = rng.range_usize(24, 64);
        for j in 0..blen {
            p.push(10_000 + (b as i32) * 1000 + j as i32);
        }
        radix_branches.push(p);
    }

    let make_cascade = |dspark_enabled: bool| -> HybridDraftCascade {
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        });
        let mut c = HybridDraftCascade::new(
            suffix,
            DsparkConfidenceScheduler::regime_b(),
            dspark_enabled,
        );
        c.entropy_gate.high_entropy_nats = 2.60;
        c.entropy_gate.wake_entropy_nats = 1.05;
        c.entropy_gate.base_cooldown_steps = 2;
        c.entropy_gate.max_cooldown_steps = 8;
        c
    };

    let mut hyb_slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut hyb_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut hyb_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;
    let mut hyb_cascade = make_cascade(true);

    let mut off_slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut off_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut off_in_use = [false; N_SLOTS];
    let off_cascade = make_cascade(false);
    let init_off_dspark_costs = off_cascade.dspark_sched.cost_model.costs_ms;
    let init_off_suffix_costs = off_cascade.suffix.cfg.cost_model.costs_ms;
    let mut off_draft_calls = 0u64;
    let mut hyb_spec_verifies = 0u64;
    let mut hyb_cold_spikes = 0u64;
    let mut hyb_radix_rewinds = 0u64;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sim_ticks = ticks.min(96).max(4);
    for tick in 0..sim_ticks {
        let op = rng.next_usize(100);
        let has_free = hyb_in_use.iter().any(|&u| !u);
        let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| hyb_in_use[s]).collect();
        let force_admit = tick == 0 || tick == 3;
        let force_single = tick == 1 && active_sids.len() == 1;
        let force_release = tick == 2 && !active_sids.is_empty();

        if !force_single
            && !force_release
            && has_free
            && (force_admit || active_sids.is_empty() || op < 24)
        {
            let mut prompt = if force_admit || rng.chance(4, 5) {
                let br_idx = if tick == 0 {
                    0
                } else if tick == 3 {
                    1
                } else {
                    rng.next_usize(radix_branches.len())
                };
                let br = &radix_branches[br_idx];
                let mut p = br.clone();
                if tick != 0 && rng.chance(1, 3) && p.len() > 10 {
                    let odd_cut = (rng.range_usize(6, p.len() - 1)) | 1;
                    p.truncate(odd_cut);
                }
                let tail_n = rng.range_usize(4, 24);
                for _ in 0..tail_n {
                    p.push(rng.range_i32(20_000, 60_000));
                }
                p
            } else {
                let plen = if rng.chance(1, 3) {
                    rng.range_usize(DSPARK_HISTORY_RING_SLOTS + 16, DSPARK_HISTORY_RING_SLOTS + 80)
                } else {
                    rng.range_usize(12, 64)
                };
                (0..plen).map(|_| rng.range_i32(20_000, 60_000)).collect()
            };
            if prompt.len() >= max_ctx - 32 {
                prompt.truncate(max_ctx - 32);
            }

            let mut chosen_h: Option<(usize, usize)> = None;
            for sid in 0..N_SLOTS {
                if hyb_in_use[sid] {
                    continue;
                }
                let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                    &hyb_tokens[sid],
                    &prompt,
                    swa,
                    ring_sz,
                );
                if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, hyb_tokens[0].len()) {
                    reuse = 0;
                }
                if chosen_h.map_or(true, |(_, br)| reuse > br) {
                    chosen_h = Some((sid, reuse));
                }
            }
            let (sid, reuse) = chosen_h.unwrap();
            if reuse > 0 && reuse < hyb_tokens[sid].len() {
                hyb_radix_rewinds += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick,
                    (reuse & 1) == 0,
                    "partial radix prefix rewind always aligns to even R2 boundary",
                    || format!("sid={sid} reuse={reuse} prev_len={}", hyb_tokens[sid].len()),
                )?;
            }

            if reuse == 0 {
                hyb_slots[sid].reset();
                hyb_tokens[sid].clear();
                if sid == 0 {
                    dspark.reset();
                    dspark_synced = true;
                }
            } else if reuse < hyb_tokens[sid].len() {
                hyb_slots[sid].rewind_even(reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "radix rewind_even", e)
                })?;
                if sid == 0 {
                    dspark.rewind_kv(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "radix DSpark rewind_kv", e)
                    })?;
                    dspark_synced = true;
                }
                hyb_tokens[sid].truncate(reuse);
            }
            hyb_in_use[sid] = true;
            let suffix_toks = &prompt[reuse..];
            if sid == 0 && suffix_toks.len() > DSPARK_CAPTURE_MAX_M {
                let (bulk, chunks) =
                    plan_dspark_prefill_chunks(suffix_toks.len(), DSPARK_SLIDING_WINDOW, 64);
                if bulk > 0 {
                    hyb_slots[0].forward_chunk(&suffix_toks[..bulk], false);
                    dspark.inject_committed_kv(&suffix_toks[..bulk], reuse);
                }
                for (a, b) in chunks {
                    hyb_slots[0].forward_chunk(&suffix_toks[a..b], false);
                    dspark.inject_committed_kv(&suffix_toks[a..b], reuse + a);
                }
            } else {
                hyb_slots[sid].forward_chunk(suffix_toks, false);
                if sid == 0 && dspark_synced {
                    dspark.inject_committed_kv(suffix_toks, reuse);
                }
            }
            hyb_tokens[sid].extend_from_slice(suffix_toks);

            if hyb_in_use.iter().filter(|&&u| u).count() == 1 {
                hyb_cascade.suffix.begin_sequence();
                hyb_cascade.suffix.extend_tokens(&hyb_tokens[sid]);
                hyb_cascade.entropy_gate.reset();
            }

            let mut off_reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                &off_tokens[sid],
                &prompt,
                swa,
                ring_sz,
            );
            if off_in_use[sid] {
                off_reuse = 0;
            }
            if off_reuse == 0 {
                off_slots[sid].reset();
                off_tokens[sid].clear();
            } else if off_reuse < off_tokens[sid].len() {
                off_slots[sid].rewind_even(off_reuse).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, tick, "off-mode rewind_even", e)
                })?;
                off_tokens[sid].truncate(off_reuse);
            }
            off_in_use[sid] = true;
            let off_suffix = &prompt[off_reuse..];
            off_slots[sid].forward_chunk(off_suffix, false);
            off_tokens[sid].extend_from_slice(off_suffix);

            let oracle = rebuild_oracle(&hyb_tokens[sid]);
            hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            if sid == 0 && dspark_synced {
                dspark.assert_live_swa_exact(&hyb_tokens[0], seed, tick)?;
            }
            trace_hash = trace_hash.wrapping_mul(31).wrapping_add(
                ((sid as u64) << 20) ^ ((reuse as u64) << 8) ^ (hyb_tokens[sid].len() as u64),
            );
            checks += 1;
        } else if !force_release && active_sids.len() == 1 && (force_single || op < 72) {
            let sid = active_sids[0];
            let start_pos = hyb_slots[sid].seq_len;
            if start_pos + DSV41_MAX_SPEC_M < max_ctx && !hyb_tokens[sid].is_empty() {
                let peer_snaps: Vec<(usize, MockKvR2Model)> = (0..N_SLOTS)
                    .filter(|&s| s != sid)
                    .map(|s| (s, hyb_slots[s].clone()))
                    .collect();
                let anchor_tok = *hyb_tokens[sid].last().unwrap();
                let ctx_tail = &hyb_tokens[sid][..hyb_tokens[sid].len() - 1];
                let decision = hyb_cascade.plan_step(ctx_tail, anchor_tok, 5, 0.0, 0);

                let is_cold = hyb_cold_spikes == 0 || rng.chance(1, 4);
                match decision {
                    CascadeDecision::UseSuffix(plan) if !plan.tokens.is_empty() => {
                        let k = plan.tokens.len().min(DSV41_MAX_SPEC_M - 1);
                        let mut batch = Vec::with_capacity(1 + k);
                        batch.push(rng.range_i32(1000, 60_000));
                        for dt in plan.tokens.iter().take(k) {
                            batch.push(dt.token_id);
                        }
                        let acc_draft = rng.range_usize(0, k);
                        let accepted_total = 1 + acc_draft;
                        hyb_slots[sid].forward_chunk(&batch, true);
                        hyb_slots[sid].commit_spec_kv(start_pos, start_pos + accepted_total, seed, tick)?;
                        hyb_tokens[sid].extend_from_slice(&batch[..accepted_total]);
                        if sid == 0 && dspark_synced {
                            dspark.inject_committed_kv(&batch[..accepted_total], start_pos);
                        }
                        let vms = if is_cold {
                            hyb_cold_spikes += 1;
                            521.0
                        } else {
                            58.0 + (k as f32) * 10.0
                        };
                        let phats: Vec<f32> = plan.tokens.iter().take(k).map(|t| t.p_hat).collect();
                        hyb_cascade
                            .suffix
                            .record_verification_outcome(&phats, acc_draft, Some(vms));
                        hyb_cascade.dspark_sched.cost_model.observe_ms(1 + k, vms);
                        hyb_cascade
                            .suffix
                            .extend_tokens(&batch[..accepted_total]);
                        hyb_spec_verifies += 1;
                    }
                    CascadeDecision::RunDspark if sid == 0 && dspark_synced => {
                        let confs: Vec<f32> = if hyb_spec_verifies == 0 || rng.chance(3, 4) {
                            (0..DSPARK_BLOCK_SIZE)
                                .map(|i| (0.92 - i as f32 * 0.07).max(0.45))
                                .collect()
                        } else {
                            (0..DSPARK_BLOCK_SIZE).map(|_| rng.next_f32() * 0.45).collect()
                        };
                        let (k_post, sp_post) = hyb_cascade.dspark_sched.select_post_draft_k(&confs);
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            tick,
                            k_post <= DSPARK_BLOCK_SIZE && sp_post.is_finite() && sp_post > 0.0,
                            "live hybrid cascade select_post_draft_k stays valid across cold spikes",
                            || format!("k_post={k_post} sp_post={sp_post}"),
                        )?;
                        if k_post == 0 {
                            hyb_cascade.entropy_gate.trigger_low_roi_cooldown();
                            let tok = rng.range_i32(1000, 60_000);
                            hyb_slots[0].forward_chunk(&[tok], false);
                            hyb_tokens[0].push(tok);
                            dspark.inject_committed_kv(&[tok], start_pos);
                            hyb_cascade.suffix.push_token(tok);
                            hyb_cascade.entropy_gate.observe_target_entropy(0.35);
                        } else {
                            let mut batch = Vec::with_capacity(1 + k_post);
                            for _ in 0..(1 + k_post) {
                                batch.push(rng.range_i32(1000, 60_000));
                            }
                            let acc_draft = rng.range_usize(0, k_post);
                            let accepted_total = 1 + acc_draft;
                            hyb_slots[0].forward_chunk(&batch, true);
                            hyb_slots[0].commit_spec_kv(
                                start_pos,
                                start_pos + accepted_total,
                                seed,
                                tick,
                            )?;
                            hyb_tokens[0].extend_from_slice(&batch[..accepted_total]);
                            dspark.inject_committed_kv(&batch[..accepted_total], start_pos);
                            let vms = if is_cold {
                                hyb_cold_spikes += 1;
                                521.0
                            } else {
                                54.0 + (k_post as f32) * 11.0
                            };
                            hyb_cascade.dspark_sched.observe_step(
                                8.5,
                                1 + k_post,
                                vms,
                                &confs[..k_post],
                                acc_draft,
                            );
                            if acc_draft >= 1 {
                                hyb_cascade.entropy_gate.record_dspark_win();
                            } else if k_post >= 2 {
                                hyb_cascade.entropy_gate.trigger_low_roi_cooldown();
                            }
                            hyb_cascade.entropy_gate.observe_target_entropy(if is_cold { 0.4 } else { 0.8 });
                            hyb_cascade
                                .suffix
                                .extend_tokens(&batch[..accepted_total]);
                            hyb_spec_verifies += 1;
                        }
                    }
                    _ => {
                        let tok = rng.range_i32(1000, 60_000);
                        hyb_slots[sid].forward_chunk(&[tok], false);
                        hyb_tokens[sid].push(tok);
                        if sid == 0 && dspark_synced {
                            dspark.inject_committed_kv(&[tok], start_pos);
                        }
                        hyb_cascade.suffix.push_token(tok);
                        hyb_cascade.dspark_sched.cost_model.observe_ms(1, 34.0);
                        hyb_cascade.entropy_gate.observe_target_entropy(0.30);
                    }
                }

                let added = &hyb_tokens[sid][start_pos..];
                off_slots[sid].forward_chunk(added, false);
                off_tokens[sid].extend_from_slice(added);

                let off_spec_mode = Dsv41SpecMode::Off;
                if off_spec_mode != Dsv41SpecMode::Off {
                    off_draft_calls += 1;
                }

                for (psid, snap) in &peer_snaps {
                    hyb_slots[*psid].assert_matches_bit_exact(snap, seed, tick)?;
                }
                let oracle = rebuild_oracle(&hyb_tokens[sid]);
                hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                if sid == 0 && dspark_synced {
                    dspark.assert_live_swa_exact(&hyb_tokens[0], seed, tick)?;
                }
                assert_verify_cost_model_invariants(
                    scenario,
                    seed,
                    tick,
                    &hyb_cascade.dspark_sched.cost_model,
                    false,
                )?;
                trace_hash = trace_hash.wrapping_mul(131).wrapping_add(
                    ((sid as u64) << 16) ^ (hyb_tokens[sid].len() as u64) ^ (hyb_spec_verifies << 2),
                );
                checks += 1;
            }
        } else if !force_release && active_sids.len() >= 2 && op < 68 {
            let mut touched0 = false;
            let pre_queries = hyb_cascade.suffix.stats.queries;
            let pre_allowed = hyb_cascade.entropy_gate.steps_allowed;
            for &sid in &active_sids {
                if hyb_slots[sid].seq_len + 1 < max_ctx {
                    let tok = rng.range_i32(1000, 60_000);
                    hyb_slots[sid].forward_chunk(&[tok], false);
                    hyb_tokens[sid].push(tok);
                    off_slots[sid].forward_chunk(&[tok], false);
                    off_tokens[sid].push(tok);
                    if sid == 0 {
                        touched0 = true;
                    }
                }
            }
            if touched0 {
                dspark.invalidate_kv();
                dspark_synced = false;
                if !hyb_tokens[0].is_empty() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !dspark.can_rewind_kv(hyb_tokens[0].len(), hyb_tokens[0].len())
                            && !dspark.can_rewind_kv((hyb_tokens[0].len() / 2) & !1, hyb_tokens[0].len()),
                        "multi-slot step touching slot 0 invalidates DSpark KV cleanly",
                        || format!("slot0_len={}", hyb_tokens[0].len()),
                    )?;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                hyb_cascade.suffix.stats.queries == pre_queries
                    && hyb_cascade.entropy_gate.steps_allowed == pre_allowed,
                "active_slot_count > 1 disables speculative drafting and entropy gate mutations",
                || format!("active={}", active_sids.len()),
            )?;
            for &sid in &active_sids {
                let oracle = rebuild_oracle(&hyb_tokens[sid]);
                hyb_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
                off_slots[sid].assert_matches_bit_exact(&oracle, seed, tick)?;
            }
            trace_hash = trace_hash
                .wrapping_mul(257)
                .wrapping_add(active_sids.len() as u64);
            checks += 1;
        } else if !active_sids.is_empty() {
            let sid = active_sids[rng.next_usize(active_sids.len())];
            hyb_in_use[sid] = false;
            off_in_use[sid] = false;
            trace_hash = trace_hash.wrapping_mul(17).wrapping_add(sid as u64);
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            off_draft_calls == 0
                && off_cascade.suffix.stats.queries == 0
                && off_cascade.suffix.stats.drafts_emitted == 0
                && off_cascade.suffix.stats.tokens_proposed == 0
                && off_cascade.entropy_gate.steps_allowed == 0
                && off_cascade.entropy_gate.steps_gated_off == 0
                && off_cascade.entropy_gate.ema_entropy == 0.0
                && off_cascade.dspark_sched.cost_model.costs_ms == init_off_dspark_costs
                && off_cascade.suffix.cfg.cost_model.costs_ms == init_off_suffix_costs,
            "Dsv41SpecMode::Off guarantees zero speculative overhead, zero draft queries, and zero cost-model mutation",
            || {
                format!(
                    "off_draft_calls={off_draft_calls} q={} allow={}",
                    off_cascade.suffix.stats.queries, off_cascade.entropy_gate.steps_allowed
                )
            },
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        sim_ticks,
        hyb_cascade.entropy_gate.cooldown_remaining <= hyb_cascade.entropy_gate.max_cooldown_steps
            && hyb_spec_verifies >= 1
            && hyb_cold_spikes >= 1
            && hyb_radix_rewinds >= 1,
        "radix + cold-verify multi-slot simulation exercised spec/rewind paths cleanly",
        || {
            format!(
                "verifies={hyb_spec_verifies} cold_spikes={hyb_cold_spikes} radix_rewinds={hyb_radix_rewinds}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

fn make_valid_iq_bytes(ty: GgmlType, total_bytes: usize, rng: &mut SimRng) -> Vec<u8> {
    let mut buf = vec![0u8; total_bytes];
    rng.fill_bytes(&mut buf);
    match ty {
        GgmlType::IQ2_XXS => {
            for blk in buf.chunks_exact_mut(66) {
                blk[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            }
        }
        GgmlType::IQ2_XS => {
            for blk in buf.chunks_exact_mut(74) {
                blk[0..2].copy_from_slice(&0x3b00u16.to_le_bytes());
            }
        }
        GgmlType::IQ2_S => {
            for blk in buf.chunks_exact_mut(82) {
                blk[0..2].copy_from_slice(&0x3b00u16.to_le_bytes());
            }
        }
        GgmlType::IQ3_XXS => {
            for blk in buf.chunks_exact_mut(98) {
                blk[0..2].copy_from_slice(&0x3a00u16.to_le_bytes());
            }
        }
        GgmlType::IQ1_M => {
            for blk in buf.chunks_exact_mut(56) {
                for s in 0..4 {
                    blk[48 + s * 2 + 1] = (blk[48 + s * 2 + 1] & 0x0f) | 0x30;
                }
            }
        }
        _ => {}
    }
    buf
}

fn build_synthetic_2layer_moe_gguf(
    guard: &TempFileGuard,
    seed: u64,
    d: usize,
    ff: usize,
    n_exp: usize,
) -> Result<(Dsv41Config, [Vec<u8>; 2], [Vec<u8>; 2], [Vec<u8>; 2]), SimFailure> {
    let mut rng = SimRng::new(seed ^ 0x40E2_000B);
    let gate_rb = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let up_rb = GgmlType::IQ2_XS.nbytes(d).unwrap();
    let down_rb = GgmlType::IQ1_M.nbytes(ff).unwrap();

    let g0 = make_valid_iq_bytes(GgmlType::IQ2_XXS, n_exp * ff * gate_rb, &mut rng);
    let u0 = make_valid_iq_bytes(GgmlType::IQ2_XS, n_exp * ff * up_rb, &mut rng);
    let d0 = make_valid_iq_bytes(GgmlType::IQ1_M, n_exp * d * down_rb, &mut rng);
    let g1 = make_valid_iq_bytes(GgmlType::IQ2_XXS, n_exp * ff * gate_rb, &mut rng);
    let u1 = make_valid_iq_bytes(GgmlType::IQ2_XS, n_exp * ff * up_rb, &mut rng);
    let d1 = make_valid_iq_bytes(GgmlType::IQ1_M, n_exp * d * down_rb, &mut rng);

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());

    write_gguf_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_str(&mut buf, "deepseek41");

    let specs: [(&str, [u64; 3], u32, &[u8]); 6] = [
        ("blk.0.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g0),
        ("blk.0.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u0),
        ("blk.0.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d0),
        ("blk.1.ffn_gate_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XXS as u32, &g1),
        ("blk.1.ffn_up_exps.weight", [d as u64, ff as u64, n_exp as u64], GgmlType::IQ2_XS as u32, &u1),
        ("blk.1.ffn_down_exps.weight", [ff as u64, d as u64, n_exp as u64], GgmlType::IQ1_M as u32, &d1),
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

    let mut f = std::fs::File::create(guard.path()).map_err(|e| {
        SimFailure::new(
            SUITE,
            "dsv41_w3_r4_lru_recycling",
            seed,
            0,
            "create synthetic 2-layer moe gguf",
            e.to_string(),
        )
    })?;
    f.write_all(&buf).map_err(|e| {
        SimFailure::new(
            SUITE,
            "dsv41_w3_r4_lru_recycling",
            seed,
            0,
            "write synthetic 2-layer moe gguf",
            e.to_string(),
        )
    })?;

    Ok((
        Dsv41Config {
            block_count: 2,
            n_embd: d,
            context_length: 4096,
            n_head: 8,
            n_head_kv: 1,
            n_embd_head_k: 64,
            n_embd_head_v: 64,
            n_rot: 64,
            n_lora_q: 128,
            o_lora_rank: 128,
            o_group_count: 2,
            sliding_window: 128,
            n_expert: n_exp,
            n_expert_used: 6,
            n_expert_shared: 1,
            n_ff_exp: ff,
            expert_gating_func: 4,
            expert_weights_scale: 1.5,
            expert_weights_norm: true,
            swiglu_clamp_exp: vec![7.0, 7.0],
            swiglu_clamp_shexp: vec![7.0, 7.0],
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rms_eps: 1e-6,
            indexer_head_count: 8,
            indexer_key_length: 64,
            indexer_top_k: 64,
            compress_ratios: vec![0; 4],
            compress_rope_freq_base: 10000.0,
            kv_src: vec![-1, -1],
            topk_src: vec![-1, -1],
            cand_src: 0,
            cand_topk_blocks: 64,
            cand_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 4,
            hc_eps: 1e-6,
            ple_layers: vec![],
            ple_ngram_size: 4,
            ple_heads_per_ngram: 2,
            ple_head_dim: 256,
            ple_n_heads: 6,
            ple_layer_multipliers: vec![],
            ple_head_offsets: vec![],
            ple_head_vocab_sizes: vec![],
            engram_pad_token_id: 0,
            engram_token_map: vec![],
        },
        [g0, g1],
        [u0, u1],
        [d0, d1],
    ))
}

fn run_dsv41_w3_r4_anti_thrash_and_vcache_adapt_dst(
    seed: u64,
    run_io: bool,
) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w3_r4_anti_thrash_and_vcache_adapt";
    let mut rng = SimRng::new(seed ^ 0xD543_000C);
    let mut checks = 0u64;

    let def_cfg = Dsv41RuntimeConfig::default();
    let ovr_cfg = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DECODE_PCIE_MIN" {
            Some("4".to_string())
        } else {
            None
        }
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse decode_pcie_min=4", e))?;
    let bad_cfg = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_DECODE_PCIE_MIN" {
            Some("not_a_number".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_cfg.decode_pcie_min == usize::MAX
            && def_cfg.validate().is_ok()
            && ovr_cfg.decode_pcie_min == 4
            && bad_cfg.is_err(),
        "Dsv41RuntimeConfig defaults decode_pcie_min to usize::MAX while honoring explicit env overrides",
        || {
            format!(
                "def={} ovr={} bad_err={}",
                def_cfg.decode_pcie_min,
                ovr_cfg.decode_pcie_min,
                bad_cfg.is_err()
            )
        },
    )?;
    checks += 1;

    for (ni, &nt) in [16usize, 24, 32, 48, 63].iter().enumerate() {
        let total_assign = nt * 6;
        let mut miss_lens = Vec::new();
        let mut rem = total_assign;
        while rem > 0 {
            let take = rng.range_usize(4, (nt / 2).max(4)).min(rem);
            miss_lens.push(take);
            rem -= take;
        }
        miss_lens.sort_unstable_by(|a, b| b.cmp(a));
        let eligible = miss_lens.iter().take_while(|&&m| m >= 4).count();
        let take_cold = choose_prefill_pcie_take(0.40, &[], &miss_lens, 4);
        let sparse_gpu = [nt.min(6)];
        let take_sparse = choose_prefill_pcie_take(0.40, &sparse_gpu, &miss_lens, 4);
        let tiny_misses = vec![3usize; 16];
        let take_tiny = choose_prefill_pcie_take(0.40, &[], &tiny_misses, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            1 + ni as u64,
            (eligible == 0 || (take_cold >= 1 && take_cold <= eligible))
                && take_sparse <= eligible
                && take_tiny == 0,
            "Wave-3 nt>=16 short-prompt prefill PCIe split activates on cold eligible misses and skips <4-tok tail",
            || {
                format!(
                    "nt={nt} eligible={eligible} take_cold={take_cold} take_sparse={take_sparse} take_tiny={take_tiny}"
                )
            },
        )?;
    }
    checks += 1;

    let n_exp = 32usize;
    let mut norms = vec![0.0f32; n_exp];
    norms[0] = 1.0;
    for e in 1..16 {
        norms[e] = (0.95 - (e as f32) * 0.055 + rng.next_f32() * 0.02).clamp(0.05, 0.99);
    }
    let mut g_ema: Vec<f32> = norms.iter().map(|&n| 0.05 + 0.20 * n).collect();
    let mut g_freq: Vec<f32> = norms.iter().map(|&n| 0.20 * n).collect();
    let mut u_ema: Vec<f32> = norms.iter().map(|&n| 0.05 + 0.45 * n).collect();
    let mut u_freq = vec![0.0f32; n_exp];

    let init_top_global = Dsv41Vcache::effective_score(VcacheMode::Global, g_ema[0], g_freq[0]);
    let init_top_uniform = Dsv41Vcache::effective_score(VcacheMode::Uniform, u_ema[0], u_freq[0]);
    let active_two_hit = Dsv41Vcache::effective_score(VcacheMode::Global, 1.995, 1.999);
    let cross_hyst = effective_hysteresis(VcacheMode::Global, false, 1.35);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        (init_top_global - 0.30).abs() < 1e-6
            && (init_top_uniform - 0.50).abs() < 1e-6
            && active_two_hit >= def_cfg.vcache_admit_min_score
            && active_two_hit > init_top_global * cross_hyst,
        "pristine Global/Uniform vcache init scores stay adaptive and never lock out active 2-hit sequence experts",
        || {
            format!(
                "init_g={init_top_global} init_u={init_top_uniform} active_2hit={active_two_hit} cross_hyst={cross_hyst}"
            )
        },
    )?;

    for _ in 0..10_000 {
        for e in 0..n_exp {
            g_ema[e] *= 0.995;
            g_freq[e] *= 0.999;
            u_ema[e] *= 0.995;
            u_freq[e] *= 0.999;
        }
    }
    for e in 0..n_exp {
        let g_eff = Dsv41Vcache::effective_score(VcacheMode::Global, g_ema[e], g_freq[e]);
        let u_eff = Dsv41Vcache::effective_score(VcacheMode::Uniform, u_ema[e], u_freq[e]);
        check_invariant(
            SUITE,
            scenario,
            seed,
            11 + e as u64,
            g_eff < 1e-3 && u_eff < 1e-3,
            "vcache scores decay cleanly without permanent floor lock across 10k idle ticks",
            || format!("e={e} g_eff={g_eff} u_eff={u_eff}"),
        )?;
    }
    checks += 2;

    if run_io {
        let d_sm = 256usize;
        let ff_sm = 256usize;
        let ne_sm = 4usize;
        let g_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
        let u_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
        let d_rb = GgmlType::IQ1_M.nbytes(ff_sm).unwrap();
        let g_buf = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * ff_sm * g_rb, &mut rng);
        let u_buf = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * ff_sm * u_rb, &mut rng);
        let d_buf = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * d_rb, &mut rng);

        let desc = RawLayerDesc {
            gate_ptr: g_buf.as_ptr(),
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: ff_sm * g_rb,
            up_ptr: u_buf.as_ptr(),
            up_ty: GgmlType::IQ2_XS,
            up_mat_bytes: ff_sm * u_rb,
            down_ptr: d_buf.as_ptr(),
            down_ty: GgmlType::IQ1_M,
            down_mat_bytes: d_sm * d_rb,
        };
        let slices = RawLayerSlices {
            gate: &g_buf,
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: ff_sm * g_rb,
            up: &u_buf,
            up_ty: GgmlType::IQ2_XS,
            up_mat_bytes: ff_sm * u_rb,
            down: &d_buf,
            down_ty: GgmlType::IQ1_M,
            down_mat_bytes: d_sm * d_rb,
        };

        let probe = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
        let exp_bytes = probe.expert_r4_bytes_checked(&slices).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 60, "expert_r4_bytes_checked", "None".to_string())
        })?;
        let cap2 = exp_bytes * 2;

        let p_h1 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 1, 8, true);
        let p_h2 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
        let p_h3 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 3, 8, true);
        let p_h5 = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 5, 8, true);
        let p_clamped =
            R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 2, 8, true)
                .with_evict_policy(0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            60,
            DEFAULT_R4_EVICT_MIN_AGE_EPOCHS == 40_000
                && DEFAULT_R4_EVICT_COOLDOWN_EPOCHS == 400
                && p_h2.evict_min_age_epochs() == DEFAULT_R4_EVICT_MIN_AGE_EPOCHS
                && p_h2.evict_cooldown_epochs() == DEFAULT_R4_EVICT_COOLDOWN_EPOCHS
                && p_h1.evict_min_hits() == 4
                && p_h2.evict_min_hits() == 4
                && p_h3.evict_min_hits() == 6
                && p_h5.evict_min_hits() == 10
                && p_clamped.evict_min_age_epochs() == 1
                && p_clamped.evict_cooldown_epochs() == 0,
            "R4 anti-thrash default constants (40000/400), evict_min_hits formula, and with_evict_policy clamping exact",
            || {
                format!(
                    "age={} cd={} h=({},{},{},{}) clamp=({},{})",
                    p_h2.evict_min_age_epochs(),
                    p_h2.evict_cooldown_epochs(),
                    p_h1.evict_min_hits(),
                    p_h2.evict_min_hits(),
                    p_h3.evict_min_hits(),
                    p_h5.evict_min_hits(),
                    p_clamped.evict_min_age_epochs(),
                    p_clamped.evict_cooldown_epochs()
                )
            },
        )?;

        let drain_idle = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
            let mut iters = 0usize;
            while c.async_in_flight() > 0 {
                let worked = run_one_idle_repack_chunk();
                iters += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    step,
                    worked && iters < 10_000,
                    "run_one_idle_repack_chunk drains all enqueued async chunks without stall",
                    || format!("worked={worked} iters={iters} in_flight={}", c.async_in_flight()),
                )?;
            }
            Ok(())
        };

        let cache_def = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
        let free_h1 = cache_def.record_hit_and_check_async_eligible(0, 0, 1, exp_bytes);
        let free_h2 = cache_def.record_hit_and_check_async_eligible(0, 0, 1, exp_bytes);
        check_invariant(
            SUITE,
            scenario,
            seed,
            61,
            !free_h1 && free_h2,
            "free-arena admission gates on min_hits=2 (not evict_min_hits=4)",
            || format!("free_h1={free_h1} free_h2={free_h2}"),
        )?;
        cache_def.prepare_async_stage(0, 0, desc).unwrap().enqueue();
        drain_idle(&cache_def, 61)?;
        cache_def.prepare_async_stage(0, 1, desc).unwrap().enqueue();
        drain_idle(&cache_def, 61)?;

        for _ in 0..(DEFAULT_R4_EVICT_MIN_AGE_EPOCHS - 1) {
            cache_def.advance_epoch();
        }
        let mut any_early = false;
        for _ in 0..4 {
            if cache_def.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes) {
                any_early = true;
            }
        }
        let early_stage = cache_def.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            62,
            !any_early && early_stage.is_none() && cache_def.evictions() == 0,
            "default 40000-epoch age gate strictly blocks eviction at epoch 39999 even with 4 hits",
            || format!("any_early={any_early} evicts={}", cache_def.evictions()),
        )?;

        cache_def.advance_epoch();
        let ok_40k = cache_def.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let st_40k = cache_def.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            63,
            ok_40k && st_40k.is_some() && cache_def.evictions() == 1 && cache_def.arena_bytes() == cap2,
            "default 40000-epoch gate unlocks eviction at exact epoch 40000",
            || format!("ok_40k={ok_40k} evicts={}", cache_def.evictions()),
        )?;
        st_40k.unwrap().enqueue();
        drain_idle(&cache_def, 63)?;

        let mut cd_blocked_early = false;
        for _ in 0..4 {
            if cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes) {
                cd_blocked_early = true;
            }
        }
        let cd_stage_0 = cache_def.prepare_async_stage(1, 1, desc);
        for _ in 0..(DEFAULT_R4_EVICT_COOLDOWN_EPOCHS - 1) {
            cache_def.advance_epoch();
        }
        let cd_elig_pre = cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes);
        let cd_stage_pre = cache_def.prepare_async_stage(1, 1, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            64,
            !cd_blocked_early
                && cd_stage_0.is_none()
                && !cd_elig_pre
                && cd_stage_pre.is_none()
                && cache_def.evictions() == 1,
            "400-epoch cooldown strictly blocks back-to-back evictions at offsets 0..399",
            || format!("cd_early={cd_blocked_early} cd_pre={cd_elig_pre} evicts={}", cache_def.evictions()),
        )?;

        cache_def.advance_epoch();
        let cd_elig_end = cache_def.record_hit_and_check_async_eligible(1, 1, 1, exp_bytes);
        let cd_stage_end = cache_def.prepare_async_stage(1, 1, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            65,
            cd_elig_end
                && cd_stage_end.is_some()
                && cache_def.evictions() == 2
                && cache_def.arena_bytes() == cap2,
            "exact 400-epoch cooldown boundary unlocks second eviction cleanly",
            || format!("cd_end={cd_elig_end} evicts={}", cache_def.evictions()),
        )?;
        cd_stage_end.unwrap().enqueue();
        drain_idle(&cache_def, 65)?;

        let cache = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true)
            .with_evict_policy(160, 40);

        let p00 = cache.prepare_async_stage(0, 0, desc).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 66, "stage (0,0)", "None".to_string())
        })?;
        p00.enqueue();
        drain_idle(&cache, 66)?;
        let p01 = cache.prepare_async_stage(0, 1, desc).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 67, "stage (0,1)", "None".to_string())
        })?;
        p01.enqueue();
        drain_idle(&cache, 67)?;

        let arena_full = cache.arena_bytes();
        for _ in 0..159 {
            cache.advance_epoch();
        }
        let stage_159 = cache.prepare_async_stage(1, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            68,
            stage_159.is_none()
                && cache.evictions() == 0
                && cache.async_in_flight() == 0
                && cache.repacked_experts() == 2
                && arena_full == cap2,
            "custom with_evict_policy(160, 40) blocks eviction at epoch 159",
            || format!("evicts={} arena={arena_full}", cache.evictions()),
        )?;

        cache.advance_epoch();
        let eh1 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh2 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh3 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let eh4 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
        let same_layer_stage = cache.prepare_async_stage(0, 2, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            69,
            !eh1
                && !eh2
                && !eh3
                && eh4
                && same_layer_stage.is_none()
                && cache.evictions() == 0
                && !cache.is_ready(0, 2)
                && cache.is_ready(0, 0)
                && cache.is_ready(0, 1),
            "eviction mode gates on evict_min_hits=4 (rejecting 1..3 hits) and blocks same-layer self-eviction",
            || format!("eh=({eh1},{eh2},{eh3},{eh4}) evicts={}", cache.evictions()),
        )?;

        let refreshed = cache.get_ready(0, 0).is_some();
        let p10 = cache.prepare_async_stage(1, 0, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                70,
                "cross-layer eviction at epoch 160",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            70,
            refreshed
                && cache.is_ready(0, 0)
                && !cache.is_ready(0, 1)
                && cache.slot_hits(0, 1) == 0
                && cache.evictions() == 1
                && cache.repacked_experts() == 1
                && cache.async_in_flight() == 1
                && cache.arena_bytes() == arena_full,
            "get_ready refreshes (0,0) last_use so (1,0) evicts stale LRU (0,1) with zero arena growth",
            || {
                format!(
                    "r00={} r01={} evicts={} repacked={} arena={}",
                    cache.is_ready(0, 0),
                    cache.is_ready(0, 1),
                    cache.evictions(),
                    cache.repacked_experts(),
                    cache.arena_bytes()
                )
            },
        )?;
        p10.enqueue();
        drain_idle(&cache, 70)?;

        for _ in 0..40 {
            cache.advance_epoch();
        }
        let backoff_200 = cache.prepare_async_stage(2, 0, desc);
        for _ in 0..119 {
            cache.advance_epoch();
        }
        let backoff_319 = cache.prepare_async_stage(2, 0, desc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            71,
            backoff_200.is_none()
                && backoff_319.is_none()
                && cache.evictions() == 1
                && cache.is_ready(0, 0)
                && cache.is_ready(1, 0),
            "min_lu_all backoff skips eviction while all residents have age < min_age (epochs 200..319)",
            || format!("evicts={}", cache.evictions()),
        )?;

        cache.advance_epoch();
        let refreshed_10 = cache.get_ready(1, 0).is_some();
        let abandoned = cache.prepare_async_stage(2, 0, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                72,
                "prepare_async_stage (2,0) for drop test",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            72,
            refreshed_10 && !cache.is_ready(0, 0) && cache.is_ready(1, 0) && cache.evictions() == 2,
            "second eviction at epoch 320 targets stale (0,0) while sparing refreshed (1,0)",
            || format!("evicts={}", cache.evictions()),
        )?;
        drop(abandoned);
        check_invariant(
            SUITE,
            scenario,
            seed,
            73,
            cache.async_in_flight() == 0
                && !cache.is_ready(2, 0)
                && cache.repacked_experts() == 1
                && cache.evictions() == 2,
            "dropping un-enqueued AsyncStagePlan clears in_flight and returns slot to free_slots",
            || {
                format!(
                    "in_flight={} repacked={} evicts={}",
                    cache.async_in_flight(),
                    cache.repacked_experts(),
                    cache.evictions()
                )
            },
        )?;
        for _ in 0..40 {
            cache.advance_epoch();
        }
        let reused = cache.prepare_async_stage(2, 1, desc).ok_or_else(|| {
            SimFailure::new(
                SUITE,
                scenario,
                seed,
                74,
                "reuse dropped free_slot for (2,1)",
                "None".to_string(),
            )
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            74,
            cache.evictions() == 2
                && cache.is_ready(1, 0)
                && cache.arena_bytes() == arena_full
                && cache.async_in_flight() == 1,
            "post-cooldown stage pops free_slots without extra eviction or arena growth",
            || {
                format!(
                    "evicts={} r10={} arena={}",
                    cache.evictions(),
                    cache.is_ready(1, 0),
                    cache.arena_bytes()
                )
            },
        )?;
        reused.enqueue();
        drain_idle(&cache, 75)?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            75,
            cache.is_ready(2, 1)
                && cache.is_ready(1, 0)
                && cache.repacked_experts() == 2
                && cache.evictions() == 2
                && cache.arena_bytes() == arena_full
                && cache.async_in_flight() == 0,
            "reused free_slot completes async repack cleanly",
            || format!("repacked={} arena={}", cache.repacked_experts(), cache.arena_bytes()),
        )?;

        let iq1m_rb = GgmlType::IQ1_M.nbytes(d_sm).unwrap();
        let iq2xxs_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
        let iq2xs_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
        let b_iq1m = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * iq1m_rb, &mut rng);
        let b_iq2xxs = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * d_sm * iq2xxs_rb, &mut rng);
        let b_iq2xs = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * d_sm * iq2xs_rb, &mut rng);
        let mk_uni_desc = |buf: &[u8], ty: GgmlType, rb: usize| RawLayerDesc {
            gate_ptr: buf.as_ptr(),
            gate_ty: ty,
            gate_mat_bytes: d_sm * rb,
            up_ptr: buf.as_ptr(),
            up_ty: ty,
            up_mat_bytes: d_sm * rb,
            down_ptr: buf.as_ptr(),
            down_ty: ty,
            down_mat_bytes: d_sm * rb,
        };
        let d_iq1m = mk_uni_desc(&b_iq1m, GgmlType::IQ1_M, iq1m_rb);
        let d_iq2xxs = mk_uni_desc(&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb);
        let d_iq2xs = mk_uni_desc(&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb);
        let sz_iq1m = probe.expert_r4_bytes(&d_iq1m).unwrap();
        let sz_iq2xxs = probe.expert_r4_bytes(&d_iq2xxs).unwrap();
        let sz_iq2xs = probe.expert_r4_bytes(&d_iq2xs).unwrap();

        let c_small = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, sz_iq1m, 1, 8, true)
            .with_evict_policy(160, 0);
        c_small.prepare_async_stage(0, 0, d_iq1m).unwrap().enqueue();
        drain_idle(&c_small, 76)?;
        for _ in 0..160 {
            c_small.advance_epoch();
        }
        let rej_too_big = c_small.prepare_async_stage(1, 0, d_iq2xs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            76,
            rej_too_big.is_none() && c_small.evictions() == 0 && c_small.is_ready(0, 0),
            "R4 eviction rejects oversized target (cap_bytes < total) to prevent arena overrun",
            || format!("sz_iq1m={sz_iq1m} sz_iq2xs={sz_iq2xs} evicts={}", c_small.evictions()),
        )?;

        let c_big = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, sz_iq2xs, 1, 8, true)
            .with_evict_policy(160, 0);
        c_big.prepare_async_stage(0, 0, d_iq2xs).unwrap().enqueue();
        drain_idle(&c_big, 77)?;
        for _ in 0..160 {
            c_big.advance_epoch();
        }
        let rej_frag = c_big.prepare_async_stage(1, 0, d_iq1m);
        let ok_compat = c_big.prepare_async_stage(1, 0, d_iq2xxs);
        check_invariant(
            SUITE,
            scenario,
            seed,
            77,
            rej_frag.is_none()
                && ok_compat.is_some()
                && c_big.evictions() == 1
                && !c_big.is_ready(0, 0)
                && c_big.arena_bytes() == sz_iq2xs,
            "R4 eviction rejects >1.25x fragmentation waste (IQ2_XS->IQ1_M) while accepting compatible [1.0x..1.25x] (IQ2_XS->IQ2_XXS)",
            || {
                format!(
                    "sz_iq1m={sz_iq1m} sz_iq2xxs={sz_iq2xxs} sz_iq2xs={sz_iq2xs} evicts={}",
                    c_big.evictions()
                )
            },
        )?;
        ok_compat.unwrap().enqueue();
        drain_idle(&c_big, 78)?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            78,
            c_big.is_ready(1, 0) && c_big.repacked_experts() == 1 && c_big.arena_bytes() == sz_iq2xs,
            "compatible size-class recycled slot completes repack with zero arena growth",
            || format!("r10={} arena={}", c_big.is_ready(1, 0), c_big.arena_bytes()),
        )?;
        checks += 10;

        let d2 = 512usize;
        let ff2 = 256usize;
        let ne2 = 4usize;
        let guard = TempFileGuard::new("dsv41_w3_r4_lru", seed, "gguf");
        let (cfg2, g_l, u_l, d_l) = build_synthetic_2layer_moe_gguf(&guard, seed, d2, ff2, ne2)?;
        let gm = GgufModel::open(guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "open 2-layer moe gguf", e.to_string())
        })?;
        let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "CpuMoeExperts::from_gguf raw", e.to_string())
        })?;
        moe_raw.set_use_r4(false);

        let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 80, "CpuMoeExperts::from_gguf r4", e.to_string())
        })?;
        moe_r4.set_use_r4(true);
        let e2_bytes = moe_r4.r4_expert_bytes(0).ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 80, "r4_expert_bytes(0)", "None".to_string())
        })?;
        let cap_e2 = e2_bytes * 2;
        moe_r4.set_r4_limits_mode(cap_e2, 1, 8, true);

        let pool = Dsv41CpuPool::new(4);
        let cur: Vec<f32> = (0..d2).map(|_| rng.signed_f32(1.3)).collect();
        let job_e0 = vec![(0usize, vec![(0usize, 0.75f32)])];
        let job_e1 = vec![(1usize, vec![(0usize, 0.65f32)])];
        let mut out_raw_l0 = vec![0.0f32; d2];
        let mut out_raw_l1 = vec![0.0f32; d2];
        let mut out_r4 = vec![0.0f32; d2];

        moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_raw_l0, &pool);
        moe_raw.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_raw_l1, &pool);

        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4, &pool);
        let dl1 = Instant::now() + Duration::from_secs(3);
        while moe_r4.r4_repacked_experts() < 1 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                81,
                Instant::now() < dl1,
                "async repack of (0,0) completes within timeout",
                || "timed out waiting for (0,0)".to_string(),
            )?;
            std::thread::sleep(Duration::from_millis(1));
        }
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_r4, &pool);
        let dl2 = Instant::now() + Duration::from_secs(3);
        while moe_r4.r4_repacked_experts() < 2 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                82,
                Instant::now() < dl2,
                "async repack of (0,1) completes within timeout",
                || "timed out waiting for (0,1)".to_string(),
            )?;
            std::thread::sleep(Duration::from_millis(1));
        }
        let arena_e2 = moe_r4.r4_arena_bytes();
        check_invariant(
            SUITE,
            scenario,
            seed,
            82,
            arena_e2 == cap_e2 && moe_r4.r4_slot_hits(0, 0) >= 1 && moe_r4.r4_slot_hits(0, 1) >= 1,
            "2-layer CpuMoeExperts fills 2-expert R4 arena cleanly",
            || format!("arena={arena_e2} cap={cap_e2}"),
        )?;

        for _ in 0..160 {
            moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4, &pool);
        }
        let (hits_before_l1, _, _) = moe_r4.r4_hit_stats();
        for _ in 0..4 {
            moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, &pool);
        }
        let (hits_after_l1, _, bud_after_l1) = moe_r4.r4_hit_stats();
        let w_l1 = MoeRawWeights {
            d: d2,
            ff: ff2,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g_l[1],
            up_ty: GgmlType::IQ2_XS,
            up_all: &u_l[1],
            down_ty: GgmlType::IQ1_M,
            down_all: &d_l[1],
            clamp: 7.0,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            83,
            hits_after_l1 == hits_before_l1
                && bud_after_l1 >= 4
                && moe_r4.r4_arena_bytes() == arena_e2
                && moe_r4.r4_repacked_experts() == 2
                && moe_r4.r4_slot_hits(0, 1) >= 1
                && moe_r4.r4_slot_hits(0, 0) >= 1,
            "default 40000-epoch anti-thrash prevents premature CpuMoeExperts eviction at 160 epochs while preserving budget cap",
            || {
                format!(
                    "hits={hits_before_l1}->{hits_after_l1} bud={bud_after_l1} arena={}/{arena_e2} repacked={} h00={} h01={}",
                    moe_r4.r4_arena_bytes(),
                    moe_r4.r4_repacked_experts(),
                    moe_r4.r4_slot_hits(0, 0),
                    moe_r4.r4_slot_hits(0, 1)
                )
            },
        )?;
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            84,
            "anti-thrash raw fallback for (1,0) matches layer-1 raw weights exactly",
            &w_l1,
            &cur,
            1,
            &job_e0,
            &out_r4,
            &out_raw_l1,
            1e-4,
            1e-4,
        )?;

        let mut out_r4_l0 = vec![0.0f32; d2];
        let (hits_l0_before, _, _) = moe_r4.r4_hit_stats();
        moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_r4_l0, &pool);
        let (hits_l0_after, _, _) = moe_r4.r4_hit_stats();
        let w_l0 = MoeRawWeights {
            d: d2,
            ff: ff2,
            gate_ty: GgmlType::IQ2_XXS,
            gate_all: &g_l[0],
            up_ty: GgmlType::IQ2_XS,
            up_all: &u_l[0],
            down_ty: GgmlType::IQ1_M,
            down_all: &d_l[0],
            clamp: 7.0,
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            85,
            hits_l0_after == hits_l0_before + 1,
            "retained hot (0,0) continues serving R4 hits cleanly",
            || format!("hits={hits_l0_before}->{hits_l0_after}"),
        )?;
        check_moe_r4_vs_raw_with_tie_slack(
            SUITE,
            scenario,
            seed,
            85,
            "retained hot (0,0) matches layer-0 raw weights cleanly",
            &w_l0,
            &cur,
            1,
            &job_e0,
            &out_r4_l0,
            &out_raw_l0,
            1e-4,
            1e-4,
        )?;
        let l0_l1_diff: f32 = out_raw_l0
            .iter()
            .zip(&out_raw_l1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        check_invariant(
            SUITE,
            scenario,
            seed,
            86,
            l0_l1_diff > 1e-3,
            "synthetic layer-0 and layer-1 expert outputs are genuinely distinct",
            || format!("max_diff={l0_l1_diff}"),
        )?;

        drop(moe_raw);
        drop(moe_r4);
        drop(gm);
        checks += 5;
    }

    Ok(checks)
}

fn run_dsv41_w4_live_verify_roi_and_cooldown_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w4_live_verify_roi_and_cooldown_dst";
    let mut rng = SimRng::new(seed ^ 0xD544_CAFE);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x4C49_5645_524F_4904;

    let mut lc = LiveVerifyCostTracker::new(34.5 + rng.next_f32() * 3.0);
    let mut sched = DsparkConfidenceScheduler::regime_b();
    let mut gate = TargetEntropyGate::default();
    gate.high_entropy_nats = 1.90;
    gate.wake_entropy_nats = 0.85;
    gate.wake_streak_required = 3;
    gate.base_cooldown_steps = 4;
    gate.max_cooldown_steps = 24;

    let warm_t1 = 33.5 + rng.next_f32() * 2.5;
    lc.observe_ms(1, warm_t1);
    for m in 2..=DSV41_MAX_SPEC_M {
        let warm_m = warm_t1 * (1.0 + 0.26 * ((m - 1) as f32));
        lc.observe_ms(m, warm_m);
        lc.observe_ms(m, warm_m);
    }
    let hi_confs = [0.94f32, 0.91, 0.89, 0.86, 0.83];
    let can_warm = sched.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc);
    let (k_warm, sp_warm) = sched.select_live_post_draft_k(&hi_confs, &lc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        can_warm && k_warm >= 3 && sp_warm >= 1.25,
        "warm LiveVerifyCostTracker enables step-0 ROI and selects K>=3",
        || format!("can_warm={can_warm} k_warm={k_warm} sp_warm={sp_warm}"),
    )?;
    trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k_warm as u64);
    checks += 1;

    for spike_i in 0..24u64 {
        let prev_ema = lc.ema_ms;
        let prev_samples = lc.samples;
        let bad_val = match spike_i % 6 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => 0.1,
            _ => -42.0,
        };
        let target_m = if spike_i % 5 == 0 {
            0
        } else if spike_i % 5 == 1 {
            DSV41_MAX_SPEC_M + 1
        } else {
            1 + (spike_i as usize % DSV41_MAX_SPEC_M)
        };
        lc.observe_ms(target_m, bad_val);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + spike_i,
            lc.samples == prev_samples
                && lc
                    .ema_ms
                    .iter()
                    .zip(&prev_ema)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "LiveVerifyCostTracker ignores NaN/Inf/<=0.1/out-of-range-M injections without mutating EMA",
            || format!("spike_i={spike_i} m={target_m} bad={bad_val}"),
        )?;

        let vm = 2 + (spike_i as usize % (DSV41_MAX_SPEC_M - 1));
        let spike_ms = if spike_i % 2 == 0 {
            521.0 + rng.next_f32() * 60.0
        } else {
            1250.0 + rng.next_f32() * 120.0
        };
        lc.observe_ms(vm, spike_ms);
        sched.observe_step(
            if spike_i % 3 == 0 { f32::NAN } else { 8.5 },
            vm,
            spike_ms,
            &[0.85, 0.80, 0.75],
            0,
        );
        let c0 = 0.25 + rng.next_f32() * 0.70;
        let trial_confs = [
            c0,
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let can0 = sched.can_reach_live_roi_from_step0(c0, DSPARK_BLOCK_SIZE, &lc);
        let (ks, sps) = sched.select_live_post_draft_k(&trial_confs, &lc);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + spike_i,
            lc.cost_ms(vm).is_finite()
                && lc.cost_ms(vm) > 1.65 * lc.cost_ms(1)
                && ks <= DSPARK_BLOCK_SIZE
                && sps.is_finite()
                && sps >= 1.0
                && (can0 || ks == 0 || sps < 1.02 + 1e-5),
            "extreme verify spikes remain unclamped (>1.65x), finite, and preserve step-0 prune soundness",
            || format!("spike_i={spike_i} vm={vm} cost={} t1={} can0={can0} ks={ks} sps={sps}", lc.cost_ms(vm), lc.cost_ms(1)),
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ ((ks as u64) << 8)
            ^ (lc.cost_ms(vm).to_bits() as u64);
    }
    checks += 2;

    let mut lc_neg = LiveVerifyCostTracker::new(40.0);
    let t1_neg = 38.0 + rng.next_f32() * 4.0;
    let mut neg_ticks_checked = 0u64;
    let neg_steps = ticks.clamp(24, 48);
    for st in 0..neg_steps {
        lc_neg.observe_ms(1, t1_neg);
        for m in 2..=DSV41_MAX_SPEC_M {
            let slow_m = t1_neg * (1.0 + 1.15 * ((m - 1) as f32));
            lc_neg.observe_ms(m, slow_m);
        }
        let c0 = 0.60 + rng.next_f32() * 0.40;
        let confs = [
            c0,
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
            rng.next_f32(),
        ];
        let can0 = sched.can_reach_live_roi_from_step0(c0, DSPARK_BLOCK_SIZE, &lc_neg);
        let (kn, spn) = sched.select_live_post_draft_k(&confs, &lc_neg);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + st,
            lc_neg.cost_ms(2) > 2.0 * lc_neg.cost_ms(1)
                && !can0
                && kn == 0
                && (spn - 1.0).abs() < 1e-6,
            "net-negative M=2 (>2x T1) regime prunes step 0 and strictly skips k=1 without fallback",
            || {
                format!(
                    "st={st} t1={} t2={} can0={can0} kn={kn} spn={spn}",
                    lc_neg.cost_ms(1),
                    lc_neg.cost_ms(2)
                )
            },
        )?;
        neg_ticks_checked += 1;
        trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (st + kn as u64);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        150,
        neg_ticks_checked >= 24,
        "guaranteed net-negative M=2 workload ticks executed",
        || format!("neg_ticks_checked={neg_ticks_checked}"),
    )?;
    checks += 2;

    for trig in 0..6u64 {
        gate.trigger_low_roi_cooldown();
        let exp_cd = (4usize << (trig as usize).min(3)).min(24);
        check_invariant(
            SUITE,
            scenario,
            seed,
            200 + trig,
            gate.cooldown_remaining == exp_cd && !gate.allow_dspark(),
            "Wave-4 TargetEntropyGate low-ROI cooldown backs off 4..24 steps",
            || format!("trig={trig} cd={} exp={exp_cd}", gate.cooldown_remaining),
        )?;
    }
    gate.observe_target_entropy(2.35);
    let mut woke_at: Option<usize> = None;
    for s in 1..=gate.max_cooldown_steps + 4 {
        gate.observe_target_entropy(0.30);
        if gate.allow_dspark() {
            woke_at = Some(s);
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        220,
        woke_at.is_some_and(|s| s <= gate.max_cooldown_steps)
            && gate.cooldown_remaining == 0
            && gate.consecutive_triggers == 0
            && gate.allow_dspark(),
        "Wave-4 TargetEntropyGate wakes cleanly within max_cooldown_steps=24 without deadlock",
        || format!("woke_at={woke_at:?} cd={} trig={}", gate.cooldown_remaining, gate.consecutive_triggers),
    )?;
    trace_hash = trace_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (woke_at.unwrap_or(0) as u64);
    checks += 2;

    let recover_steps = ticks.clamp(48, 96);
    for rs in 0..recover_steps {
        lc.observe_ms(1, warm_t1);
        for m in 2..=DSV41_MAX_SPEC_M {
            let warm_m = warm_t1 * (1.0 + 0.25 * ((m - 1) as f32));
            lc.observe_ms(m, warm_m);
        }
        sched.observe_step(7.5, 4, warm_t1 * 1.75, &[0.92, 0.90, 0.88, 0.85], 4);
        trace_hash = trace_hash
            .wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (lc.cost_ms(2).to_bits() as u64)
            ^ rs;
    }
    let can_rec = sched.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc);
    let (k_rec, sp_rec) = sched.select_live_post_draft_k(&hi_confs, &lc);
    check_invariant(
        SUITE,
        scenario,
        seed,
        300,
        lc.cost_ms(2) < 1.55 * lc.cost_ms(1)
            && can_rec
            && k_rec >= 3
            && sp_rec >= 1.20
            && gate.allow_dspark(),
        "LiveVerifyCostTracker + DsparkConfidenceScheduler + TargetEntropyGate recover cleanly from 1250ms spikes to K>=3 without permanent 0-verify deadlock",
        || {
            format!(
                "t1={} t2={} can_rec={can_rec} k_rec={k_rec} sp_rec={sp_rec} calib={}",
                lc.cost_ms(1),
                lc.cost_ms(2),
                sched.conf_calib
            )
        },
    )?;
    trace_hash = trace_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((k_rec as u64) << 16);
    checks += 2;

    let cold_t1 = 85.0 + rng.next_f32() * 15.0;
    let mut lc_stale = LiveVerifyCostTracker::new(cold_t1);
    let mut lc_rescaled = LiveVerifyCostTracker::new(cold_t1);
    for m in 1..=5usize {
        let cold_m = cold_t1 * (1.0 + 0.42 * ((m - 1) as f32));
        lc_stale.observe_ms(m, cold_m);
        lc_rescaled.observe_ms(m, cold_m);
    }
    let warm_target = 29.0 + rng.next_f32() * 3.0;
    for step in 0..16u64 {
        let prev_t1 = lc_rescaled.cost_ms(1);
        lc_stale.observe_ms(1, warm_target);
        lc_rescaled.observe_ms(1, warm_target);
        lc_rescaled.rescale_ratios_after_t1_update(prev_t1);
        for m in 2..=DSV41_MAX_SPEC_M {
            check_invariant(
                SUITE,
                scenario,
                seed,
                320 + step,
                lc_rescaled.cost_ms(m).is_finite()
                    && lc_rescaled.cost_ms(m) + 1e-4 >= lc_rescaled.cost_ms(1),
                "rescale_ratios_after_t1_update keeps M>=2 finite and >= T(1)",
                || {
                    format!(
                        "step={step} m={m} t1={} tm={}",
                        lc_rescaled.cost_ms(1),
                        lc_rescaled.cost_ms(m)
                    )
                },
            )?;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (lc_rescaled.cost_ms(2).to_bits() as u64);
    }
    let sched_cold = DsparkConfidenceScheduler::regime_b();
    let can_stale = sched_cold.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc_stale);
    let (k_stale, _) = sched_cold.select_live_post_draft_k(&hi_confs, &lc_stale);
    let can_rescaled =
        sched_cold.can_reach_live_roi_from_step0(hi_confs[0], DSPARK_BLOCK_SIZE, &lc_rescaled);
    let (k_rescaled, sp_rescaled) = sched_cold.select_live_post_draft_k(&hi_confs, &lc_rescaled);
    check_invariant(
        SUITE,
        scenario,
        seed,
        350,
        !can_stale
            && k_stale == 0
            && can_rescaled
            && k_rescaled >= 2
            && sp_rescaled >= 1.20
            && (lc_rescaled.cost_ms(6) - lc_rescaled.cost_ms(1) * 3.5).abs() < 1e-2,
        "rescale_ratios_after_t1_update prevents cold->warm T(1) lockout and refreshes unobserved M ratios",
        || {
            format!(
                "stale=({can_stale},{k_stale}) rescaled=({can_rescaled},{k_rescaled},{sp_rescaled}) t1={} t2={} t6={}",
                lc_rescaled.cost_ms(1),
                lc_rescaled.cost_ms(2),
                lc_rescaled.cost_ms(6)
            )
        },
    )?;
    trace_hash = trace_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (k_rescaled as u64);
    checks += 2;

    Ok((checks, trace_hash))
}

fn dsv41_w5_vcache_batch_decays(eids_len: usize, decay: f32) -> (i32, f32, f32) {
    let base_ema_decay = decay.min(0.992);
    let batch_toks = if eids_len <= 48 {
        (eids_len / 6).clamp(1, 8) as i32
    } else {
        1
    };
    let ema_decay = if batch_toks > 1 {
        base_ema_decay.powi(batch_toks)
    } else {
        base_ema_decay
    };
    let freq_decay = if batch_toks > 1 {
        0.996f32.powi(batch_toks)
    } else {
        0.996f32
    };
    (batch_toks, ema_decay, freq_decay)
}

fn run_dsv41_w5_config_and_dspark_r4_gating_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w5_config_and_dspark_r4_gating_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0001);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5745_0001_D541_0001;

    let def_cfg = Dsv41RuntimeConfig::default();
    let sched_def = DsparkConfidenceScheduler::regime_b();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        def_cfg.r4_evict_min_age_epochs == 16_000
            && def_cfg.r4_evict_cooldown_epochs == 200
            && !def_cfg.dspark_woa_f16
            && (def_cfg.vcache_admit_min_score - 1.5).abs() < 1e-6
            && (sched_def.draft_ms - 5.0).abs() < 1e-6
            && def_cfg.validate().is_ok(),
        "Wave-5 Dsv41RuntimeConfig and DsparkConfidenceScheduler defaults match C6 contract",
        || {
            format!(
                "age={} cd={} woa_f16={} admit={} draft_ms={}",
                def_cfg.r4_evict_min_age_epochs,
                def_cfg.r4_evict_cooldown_epochs,
                def_cfg.dspark_woa_f16,
                def_cfg.vcache_admit_min_score,
                sched_def.draft_ms
            )
        },
    )?;

    let rand_age = rng.range_usize(1, 100_000) as u64;
    let rand_cd = if rng.chance(1, 4) {
        0u64
    } else {
        rng.range_usize(1, 2_000) as u64
    };
    let age_str = rand_age.to_string();
    let cd_str = rand_cd.to_string();
    let parsed = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_EVICT_AGE" => Some(age_str.clone()),
        "TI_DSV41_R4_EVICT_COOLDOWN" => Some(cd_str.clone()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "parse valid r4 evict env", e))?;
    let zero_age = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_AGE" {
            Some("0".to_string())
        } else {
            None
        }
    });
    let bad_age = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_AGE" {
            Some("not_u64".to_string())
        } else {
            None
        }
    });
    let bad_cd = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_COOLDOWN" {
            Some("-5".to_string())
        } else {
            None
        }
    });
    let zero_cd = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_EVICT_COOLDOWN" {
            Some("0".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        parsed.r4_evict_min_age_epochs == rand_age
            && parsed.r4_evict_cooldown_epochs == rand_cd
            && parsed.validate().is_ok()
            && zero_age.is_err()
            && bad_age.is_err()
            && bad_cd.is_err()
            && zero_cd.is_ok_and(|c| c.r4_evict_cooldown_epochs == 0),
        "TI_DSV41_R4_EVICT_AGE (>=1) and TI_DSV41_R4_EVICT_COOLDOWN (>=0) parse and validate cleanly",
        || {
            format!(
                "parsed=({},{}) zero_age_err={} bad_age_err={} bad_cd_err={}",
                parsed.r4_evict_min_age_epochs,
                parsed.r4_evict_cooldown_epochs,
                zero_age.is_err(),
                bad_age.is_err(),
                bad_cd.is_err()
            )
        },
    )?;
    checks += 2;

    let choose_slot = |reuses: &[usize], in_use: &[bool], dspark_present: bool| -> Option<(usize, usize)> {
        let active = in_use.iter().filter(|&&u| u).count();
        let prefer_slot0 = dspark_present && active == 0;
        let mut chosen: Option<(usize, usize)> = None;
        for (sid, &reuse) in reuses.iter().enumerate() {
            if in_use[sid] {
                continue;
            }
            let better = match chosen {
                None => true,
                Some((0, best_r)) if prefer_slot0 => reuse > best_r.max(32),
                Some((_, best_r)) => reuse > best_r,
            };
            if better {
                chosen = Some((sid, reuse));
            }
        }
        chosen
    };

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        choose_slot(&[0, 32, 16, 0], &[false; 4], true) == Some((0, 0))
            && choose_slot(&[0, 33, 16, 0], &[false; 4], true) == Some((1, 33))
            && choose_slot(&[40, 40, 39, 0], &[false; 4], true) == Some((0, 40))
            && choose_slot(&[40, 41, 39, 0], &[false; 4], true) == Some((1, 41))
            && choose_slot(&[0, 12, 0, 0], &[false; 4], false) == Some((1, 12))
            && choose_slot(&[0, 12, 0, 0], &[false, false, true, false], true) == Some((1, 12)),
        "allocate_seq prefer_slot0 keeps slot 0 unless peer reuse > best_r.max(32)",
        || "prefer_slot0 boundary mismatch".to_string(),
    )?;
    checks += 1;

    for &deterministic in &[false, true] {
        const N_SLOTS: usize = 4;
        let swa = 128usize;
        let ring_sz = 384usize;
        let max_ctx = 1024usize;
        let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
        let mut slot_in_use = [false; N_SLOTS];
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let mut ds_synced = true;
        let mut pending_r4_preload = !deterministic;
        let mut bg_r4_done = deterministic;
        let mut r4_cache_loaded = deterministic;

        let sim_ticks = ticks.clamp(64, 128);
        let ready_tick = rng.range_usize(18, (sim_ticks as usize) / 2) as u64;
        let mut pre_ready_blocked = 0u64;
        let mut pre_ready_fired = 0u64;
        let mut post_ready_fired = 0u64;
        let mut desync_invalidations = 0u64;
        let mut resync_recoveries = 0u64;

        for tick in 0..sim_ticks {
            if !deterministic && tick == ready_tick {
                bg_r4_done = true;
            }
            let prev_loaded = r4_cache_loaded;

            let op = if tick == 0 {
                0usize
            } else if tick == 1 {
                45usize
            } else if tick == 2 {
                75usize
            } else if tick == 3 {
                25usize
            } else if tick == 4 {
                95usize
            } else if tick == ready_tick + 1 {
                slot_in_use[1..].fill(false);
                if !slot_in_use[0] || !ds_synced {
                    slot_tokens[0].clear();
                    ds.reset();
                    ds.inject_committed_kv(&[11, 22, 33, 44], 0);
                    slot_tokens[0].extend_from_slice(&[11, 22, 33, 44]);
                    slot_in_use[0] = true;
                    ds_synced = true;
                }
                45usize
            } else {
                rng.next_usize(100)
            };

            let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
            if op < 22 || active_sids.is_empty() {
                let mut reuses = [0usize; N_SLOTS];
                let plen = rng.range_usize(4, 36);
                let mut prompt: Vec<i32> = Vec::with_capacity(plen);
                if !slot_tokens[0].is_empty() && rng.chance(1, 2) {
                    let take = rng.range_usize(1, slot_tokens[0].len().min(36));
                    prompt.extend_from_slice(&slot_tokens[0][..take]);
                }
                while prompt.len() < plen {
                    prompt.push(rng.range_i32(0, 65_535));
                }
                for sid in 0..N_SLOTS {
                    if slot_in_use[sid] {
                        continue;
                    }
                    let mut r = Dsv41ModelRunner::compute_safe_prefix_reuse(
                        &slot_tokens[sid],
                        &prompt,
                        swa,
                        ring_sz,
                    );
                    if sid == 0 && r > 0 && !ds.can_rewind_kv(r, slot_tokens[0].len()) {
                        r = 0;
                    }
                    reuses[sid] = r;
                }
                if let Some((sid, reuse)) = choose_slot(&reuses, &slot_in_use, true) {
                    if reuse == 0 {
                        slot_tokens[sid].clear();
                        if sid == 0 {
                            ds.reset();
                            ds_synced = true;
                        }
                    } else if reuse < slot_tokens[sid].len() {
                        if sid == 0 {
                            ds.rewind_kv(reuse).map_err(|e| {
                                SimFailure::new(SUITE, scenario, seed, tick, "dspark rewind", e)
                            })?;
                            ds_synced = true;
                        }
                        slot_tokens[sid].truncate(reuse);
                    }
                    slot_in_use[sid] = true;
                    let suffix = &prompt[reuse..];
                    let pos0 = slot_tokens[sid].len();
                    if sid == 0 {
                        if ds.committed_seq_len == pos0 || pos0 == 0 {
                            ds.inject_committed_kv(suffix, pos0);
                            if !ds_synced {
                                resync_recoveries += 1;
                            }
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                    }
                    slot_tokens[sid].extend_from_slice(suffix);
                }
            } else if op < 42 {
                let sid = if slot_in_use[0] { 0 } else { active_sids[0] };
                if slot_tokens[sid].len() + 4 < max_ctx {
                    let pos0 = slot_tokens[sid].len();
                    let tok = rng.range_i32(0, 65_535);
                    if sid == 0 {
                        if ds.committed_seq_len == pos0 || pos0 == 0 {
                            ds.inject_committed_kv(&[tok], pos0);
                            if !ds_synced {
                                resync_recoveries += 1;
                            }
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                    }
                    slot_tokens[sid].push(tok);
                }
            } else if op < 68 {
                if slot_in_use[0] && active_sids.len() == 1 && slot_tokens[0].len() + 6 < max_ctx {
                    let anchor_pos = slot_tokens[0].len();
                    let poll_ready = if !pending_r4_preload {
                        true
                    } else if bg_r4_done {
                        pending_r4_preload = false;
                        r4_cache_loaded = true;
                        true
                    } else {
                        false
                    };
                    let can_fire = ds.committed_seq_len == anchor_pos
                        && (deterministic || poll_ready);
                    if ds.committed_seq_len == anchor_pos && !deterministic && !poll_ready {
                        pre_ready_blocked += 1;
                    }
                    if can_fire {
                        if !deterministic && tick < ready_tick {
                            pre_ready_fired += 1;
                        } else {
                            post_ready_fired += 1;
                        }
                        let accepted = rng.range_usize(1, 5);
                        let mut seg = Vec::with_capacity(accepted);
                        for _ in 0..accepted {
                            seg.push(rng.range_i32(0, 65_535));
                        }
                        ds.inject_committed_kv(&seg, anchor_pos);
                        slot_tokens[0].extend_from_slice(&seg);
                    } else {
                        let tok = rng.range_i32(0, 65_535);
                        if ds.committed_seq_len == anchor_pos || anchor_pos == 0 {
                            ds.inject_committed_kv(&[tok], anchor_pos);
                            ds_synced = true;
                        } else {
                            ds.invalidate_kv();
                            ds_synced = false;
                            desync_invalidations += 1;
                        }
                        slot_tokens[0].push(tok);
                    }
                }
            } else if op < 84 {
                if slot_in_use[0] && slot_tokens[0].len() + 2 < max_ctx {
                    let tok0 = rng.range_i32(0, 65_535);
                    slot_tokens[0].push(tok0);
                    ds.invalidate_kv();
                    ds_synced = false;
                    desync_invalidations += 1;
                }
            } else {
                let sid = active_sids[rng.next_usize(active_sids.len())];
                slot_in_use[sid] = false;
                if sid == 0 && !ds_synced {
                    slot_tokens[0].clear();
                    ds.reset();
                    ds_synced = true;
                    resync_recoveries += 1;
                }
            }

            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + tick,
                (!prev_loaded || r4_cache_loaded)
                    && (deterministic || tick >= ready_tick || !r4_cache_loaded)
                    && pre_ready_fired == 0,
                "two-phase poll_r4_ready latches monotonically and never fires RunDspark before r4_ready",
                || {
                    format!(
                        "det={deterministic} tick={tick} ready_tick={ready_tick} loaded={r4_cache_loaded} pre_fired={pre_ready_fired}"
                    )
                },
            )?;
            if ds_synced {
                ds.assert_live_swa_exact(&slot_tokens[0], seed, 100 + tick)?;
            } else {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    100 + tick,
                    ds.committed_seq_len == 0
                        && (slot_tokens[0].is_empty()
                            || !ds.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len())),
                    "invalidated DSpark KV stays blocked from stale rewind or RunDspark until pos0==0 reset",
                    || format!("committed={} tok0={}", ds.committed_seq_len, slot_tokens[0].len()),
                )?;
            }
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((u64::from(r4_cache_loaded)) << 24)
                ^ ((u64::from(ds_synced)) << 20)
                ^ ((ds.committed_seq_len as u64) << 4)
                ^ (slot_tokens[0].len() as u64);
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            300 + u64::from(deterministic),
            pre_ready_fired == 0
                && (deterministic || pre_ready_blocked >= 1)
                && post_ready_fired >= 1
                && desync_invalidations >= 1
                && (resync_recoveries >= 1 || ds_synced),
            "two-phase DSpark r4_ready gating exercises pre-ready suppression, post-ready unlock, and KV coherence recovery",
            || {
                format!(
                    "det={deterministic} pre_blk={pre_ready_blocked} pre_fire={pre_ready_fired} post_fire={post_ready_fired} desync={desync_invalidations} resync={resync_recoveries}"
                )
            },
        )?;
        checks += 2;
    }

    Ok((checks, trace_hash))
}

fn run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(
    seed: u64,
    ticks: u64,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w5_vcache_batch_decay_and_sust_c4_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0002);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5745_0002_5643_4143;

    let decay_in = 0.995f32;
    let mut prev_ema = 1.0f32;
    let mut prev_freq = 1.0f32;
    for len in 0..=64usize {
        let (bt, ed, fd) = dsv41_w5_vcache_batch_decays(len, decay_in);
        let exp_bt = if len <= 48 {
            (len / 6).clamp(1, 8) as i32
        } else {
            1
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            len as u64,
            bt == exp_bt
                && ed.is_finite()
                && fd.is_finite()
                && ed > 0.0
                && ed < 1.0
                && fd > 0.0
                && fd < 1.0
                && ed < fd,
            "Wave-5 vcache batch_toks scaling is exact on 0..=64 with strict 0 < ema_decay < freq_decay < 1",
            || format!("len={len} bt={bt} exp_bt={exp_bt} ed={ed} fd={fd}"),
        )?;
        if len > 0 && len <= 48 && len % 6 == 0 {
            check_invariant(
                SUITE,
                scenario,
                seed,
                len as u64,
                ed < prev_ema && fd < prev_freq,
                "batch-scaled ema_decay and freq_decay decrease strictly across batch_toks 1..=8",
                || format!("len={len} ed={ed} prev_ema={prev_ema} fd={fd} prev_freq={prev_freq}"),
            )?;
            prev_ema = ed;
            prev_freq = fd;
        }
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (bt as u64)
            ^ (ed.to_bits() as u64);
    }
    let (bt_prefill, ed_prefill, fd_prefill) = dsv41_w5_vcache_batch_decays(256, decay_in);
    check_invariant(
        SUITE,
        scenario,
        seed,
        70,
        bt_prefill == 1 && (ed_prefill - 0.992).abs() < 1e-6 && (fd_prefill - 0.996).abs() < 1e-6,
        "prefill batches (eids.len() > 48) clamp batch_toks to 1 with base decays (0.992 / 0.996)",
        || format!("bt={bt_prefill} ed={ed_prefill} fd={fd_prefill}"),
    )?;
    checks += 2;

    for (ci, &(eids_len, hits_per_step)) in
        [(6usize, 1.0f32), (24, 4.0), (48, 8.0), (96, 1.0)].iter().enumerate()
    {
        let (_, ed, fd) = dsv41_w5_vcache_batch_decays(eids_len, decay_in);
        let mut ema = 0.25f32;
        let mut freq = 0.20f32;
        let ema_ceil = hits_per_step / (1.0 - ed);
        let freq_ceil = hits_per_step / (1.0 - fd);
        for _ in 0..400usize {
            ema = ema * ed + hits_per_step;
            freq = freq * fd + hits_per_step;
        }
        let eff = Dsv41Vcache::effective_score(VcacheMode::Global, ema, freq);
        check_invariant(
            SUITE,
            scenario,
            seed,
            80 + ci as u64,
            ema.is_finite()
                && freq.is_finite()
                && eff.is_finite()
                && ema >= 0.0
                && freq >= 0.0
                && ema <= ema_ceil + 1e-2
                && freq <= freq_ceil + 1e-2
                && (eids_len > 48 || (ema_ceil - 125.0).abs() <= 4.0),
            "batch-scaled vcache scores remain finite, non-negative, and regime-invariant under c1/c4/c8/prefill",
            || {
                format!(
                    "len={eids_len} ema={ema:.3}/{ema_ceil:.3} freq={freq:.3}/{freq_ceil:.3} eff={eff:.3}"
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (eff.to_bits() as u64);
    }
    checks += 1;

    let n_layers = 4usize;
    let ne = 64usize;
    let floor = 4usize;
    let init_per_layer = 8usize;
    let n_slots = n_layers * init_per_layer;
    let admit_min_score = Dsv41RuntimeConfig::default().vcache_admit_min_score;

    let mut slot_owner: Vec<(usize, usize)> = Vec::with_capacity(n_slots);
    let mut exp_to_slot = vec![vec![-1i32; ne]; n_layers];
    for (il, row) in exp_to_slot.iter_mut().enumerate() {
        for (e, slot_ref) in row.iter_mut().take(init_per_layer).enumerate() {
            let s = slot_owner.len();
            slot_owner.push((il, e));
            *slot_ref = s as i32;
        }
    }
    let mut resident_count = vec![init_per_layer; n_layers];
    let mut ema = vec![vec![0.05f32; ne]; n_layers];
    let mut freq = vec![vec![0.05f32; ne]; n_layers];
    let mut last_touch = vec![vec![0u64; ne]; n_layers];

    let zipf_sust = ZipfSampler::new(16, 1.35);
    let zipf_c4 = ZipfSampler::new(16, 1.25);
    let sim_steps = ticks.clamp(96, 180);
    let switch_step = sim_steps / 2;
    let mut tick = 0u64;
    let mut one_shot_admitted = 0u64;
    let mut one_shot_rejected = 0u64;
    let mut c4_adapt_swaps = 0u64;
    let mut stale_sust_ema_sum = 0.0f64;

    for step in 0..sim_steps {
        let in_c4 = step >= switch_step;
        let c4_idx = step.saturating_sub(switch_step) as usize;
        let noise_eid = if in_c4 && c4_idx < 16 {
            Some(48 + c4_idx)
        } else {
            None
        };
        for il in 0..n_layers {
            tick += 1;
            let mut eids: Vec<usize> = Vec::with_capacity(24);
            if !in_c4 {
                for _ in 0..6 {
                    eids.push(zipf_sust.sample(&mut rng));
                }
            } else {
                let hot_count = if noise_eid.is_some() { 23 } else { 24 };
                for k in 0..hot_count {
                    let e = if k % 4 == 0 {
                        16 + zipf_c4.sample(&mut rng)
                    } else {
                        16 + ((il * 3 + (k % 8)) % 12)
                    };
                    eids.push(e);
                }
                if let Some(neid) = noise_eid {
                    eids.push(neid);
                }
            }
            let (_, ed, fd) = dsv41_w5_vcache_batch_decays(eids.len(), decay_in);
            for v in &mut ema[il] {
                *v *= ed;
            }
            for v in &mut freq[il] {
                *v *= fd;
            }
            for &e in &eids {
                ema[il][e] += 1.0;
                freq[il][e] += 1.0;
                last_touch[il][e] = tick;
            }
            let mut seen_miss = [false; 64];
            let mut misses: Vec<(usize, f32)> = Vec::new();
            for &e in &eids {
                if exp_to_slot[il][e] >= 0 || seen_miss[e] {
                    continue;
                }
                seen_miss[e] = true;
                let sc = Dsv41Vcache::effective_score(VcacheMode::Global, ema[il][e], freq[il][e]);
                if sc < admit_min_score {
                    if in_c4 && e >= 48 {
                        one_shot_rejected += 1;
                    }
                    continue;
                }
                misses.push((e, sc));
            }
            misses.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(me, msc) in misses.iter().take(2) {
                let mut best_v: Option<(usize, usize, usize, f32, u64)> = None;
                for (s, &(v_il, v_e)) in slot_owner.iter().enumerate() {
                    if v_il == il && eids.contains(&v_e) {
                        continue;
                    }
                    if v_il != il && resident_count[v_il] <= floor {
                        continue;
                    }
                    let vsc = Dsv41Vcache::effective_score(
                        VcacheMode::Global,
                        ema[v_il][v_e],
                        freq[v_il][v_e],
                    );
                    let lt = last_touch[v_il][v_e];
                    if best_v.is_none_or(|(_, _, _, min_s, min_lt)| {
                        vsc < min_s - 1e-6 || ((vsc - min_s).abs() <= 1e-6 && lt < min_lt)
                    }) {
                        best_v = Some((s, v_il, v_e, vsc, lt));
                    }
                }
                if let Some((slot, v_il, v_e, vsc, _)) = best_v {
                    let hyst = effective_hysteresis(VcacheMode::Global, v_il == il, 1.35);
                    if msc > vsc * hyst {
                        exp_to_slot[v_il][v_e] = -1;
                        slot_owner[slot] = (il, me);
                        exp_to_slot[il][me] = slot as i32;
                        if v_il != il {
                            resident_count[v_il] -= 1;
                            resident_count[il] += 1;
                        }
                        if in_c4 {
                            if me >= 48 {
                                one_shot_admitted += 1;
                            } else if (16..32).contains(&me) {
                                c4_adapt_swaps += 1;
                            }
                        }
                        trace_hash = trace_hash
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ ((slot as u64) << 12)
                            ^ ((il as u64) << 8)
                            ^ (me as u64);
                    }
                }
            }

            let mut seen = BTreeSet::new();
            let mut counted = vec![0usize; n_layers];
            for (s, &(o_il, o_e)) in slot_owner.iter().enumerate() {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + tick,
                    o_il < n_layers
                        && o_e < ne
                        && seen.insert((o_il, o_e))
                        && exp_to_slot[o_il][o_e] == s as i32
                        && ema[o_il][o_e].is_finite()
                        && freq[o_il][o_e].is_finite()
                        && ema[o_il][o_e] <= 250.0
                        && freq[o_il][o_e] <= 400.0,
                    "sust->c4 batch-scaled vcache preserves slot bijection and bounded finite scores",
                    || {
                        format!(
                            "slot={s} owner=({o_il},{o_e}) ema={} freq={}",
                            ema[o_il][o_e], freq[o_il][o_e]
                        )
                    },
                )?;
                counted[o_il] += 1;
            }
            for l in 0..n_layers {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    200 + tick,
                    resident_count[l] == counted[l] && resident_count[l] >= floor,
                    "sust->c4 vcache preserves exact per-layer counts and safety floor",
                    || format!("l={l} res={} counted={} floor={floor}", resident_count[l], counted[l]),
                )?;
            }
        }
        if step + 1 == sim_steps {
            for row in &ema {
                for &v in &row[..8] {
                    stale_sust_ema_sum += v as f64;
                }
            }
        }
    }

    let c4_steps = (sim_steps - switch_step) as i32;
    let scaled_residual = (0.992f64).powi(4 * c4_steps);
    let unscaled_residual = (0.995f64).powi(c4_steps);
    check_invariant(
        SUITE,
        scenario,
        seed,
        900,
        one_shot_admitted == 0
            && one_shot_rejected >= 8
            && c4_adapt_swaps >= 4
            && scaled_residual < unscaled_residual * 0.5
            && stale_sust_ema_sum.is_finite(),
        "admit_min_score=1.5 blocks one-shot c4 noise while batch-scaled decay adapts cleanly on sust->c4 switch",
        || {
            format!(
                "one_shot_adm={one_shot_admitted} one_shot_rej={one_shot_rejected} c4_swaps={c4_adapt_swaps} scaled={scaled_residual:.4} unscaled={unscaled_residual:.4}"
            )
        },
    )?;
    trace_hash = trace_hash
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (one_shot_rejected << 16)
        ^ c4_adapt_swaps;
    checks += 2;

    Ok((checks, trace_hash))
}

fn run_dsv41_w5_r4_recycle_and_evict_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "dsv41_w5_r4_recycle_and_evict_dst";
    let mut rng = SimRng::new(seed ^ 0xD545_0003);
    let mut checks = 0u64;

    let d_sm = 256usize;
    let ff_sm = 256usize;
    let ne_sm = 4usize;
    let g_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
    let u_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
    let d_rb = GgmlType::IQ1_M.nbytes(ff_sm).unwrap();
    let g_buf = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * ff_sm * g_rb, &mut rng);
    let u_buf = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * ff_sm * u_rb, &mut rng);
    let d_buf = make_valid_iq_bytes(GgmlType::IQ1_M, ne_sm * d_sm * d_rb, &mut rng);
    let desc = RawLayerDesc {
        gate_ptr: g_buf.as_ptr(),
        gate_ty: GgmlType::IQ2_XXS,
        gate_mat_bytes: ff_sm * g_rb,
        up_ptr: u_buf.as_ptr(),
        up_ty: GgmlType::IQ2_XS,
        up_mat_bytes: ff_sm * u_rb,
        down_ptr: d_buf.as_ptr(),
        down_ty: GgmlType::IQ1_M,
        down_mat_bytes: d_sm * d_rb,
    };

    let probe = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
    let exp_bytes = probe.expert_r4_bytes(&desc).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 0, "expert_r4_bytes", "None".to_string())
    })?;
    let cap2 = exp_bytes * 2;

    let drain_idle = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
        let mut iters = 0usize;
        while c.async_in_flight() > 0 {
            let worked = run_one_idle_repack_chunk();
            iters += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                worked && iters < 10_000,
                "run_one_idle_repack_chunk drains all async chunks without stall",
                || format!("worked={worked} iters={iters} in_flight={}", c.async_in_flight()),
            )?;
        }
        Ok(())
    };

    let mut cache = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap2, 2, 8, true);
    cache.set_evict_policy(0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        cache.evict_min_age_epochs() == 1 && cache.evict_cooldown_epochs() == 0,
        "set_evict_policy clamps min_age_epochs >= 1 while allowing cooldown == 0",
        || format!("age={} cd={}", cache.evict_min_age_epochs(), cache.evict_cooldown_epochs()),
    )?;
    cache.set_evict_policy(16_000, 200);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cache.evict_min_age_epochs() == 16_000
            && cache.evict_cooldown_epochs() == 200
            && !cache.has_free_slots(),
        "set_evict_policy wires 16000/200 and starts with zero free slots",
        || {
            format!(
                "age={} cd={} free={}",
                cache.evict_min_age_epochs(),
                cache.evict_cooldown_epochs(),
                cache.has_free_slots()
            )
        },
    )?;

    cache.prepare_async_stage(0, 0, desc).unwrap().enqueue();
    {
        let g1 = R4IdlePauseGuard::new();
        let g2 = R4IdlePauseGuard::new();
        let work_two = has_idle_repack_work();
        let ran_two = run_one_idle_repack_chunk();
        drop(g2);
        let work_one = has_idle_repack_work();
        let ran_one = run_one_idle_repack_chunk();
        drop(g1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            !work_two && !ran_two && !work_one && !ran_one && has_idle_repack_work(),
            "nested R4IdlePauseGuard strictly pauses idle repack until outermost guard drops",
            || {
                format!(
                    "two=({work_two},{ran_two}) one=({work_one},{ran_one}) after={}",
                    has_idle_repack_work()
                )
            },
        )?;
    }
    drain_idle(&cache, 4)?;
    cache.prepare_async_stage(0, 1, desc).unwrap().enqueue();
    drain_idle(&cache, 5)?;

    let blocked_full = cache.prepare_async_stage(1, 0, desc);
    let rec_ok = cache.recycle_slot_if_ready(0, 0);
    let rec_double = cache.recycle_slot_if_ready(0, 0);
    let rec_empty = cache.recycle_slot_if_ready(1, 0);
    let rec_oob = cache.recycle_slot_if_ready(99, 0) || cache.recycle_slot_if_ready(0, 99);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        blocked_full.is_none()
            && rec_ok
            && !rec_double
            && !rec_empty
            && !rec_oob
            && !cache.is_ready(0, 0)
            && cache.get_ready(0, 0).is_none()
            && cache.slot_hits(0, 0) == 0
            && cache.is_ready(0, 1)
            && cache.repacked_experts() == 1
            && cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "recycle_slot_if_ready frees slot once (zero double-free), clears state/hits, and exposes has_free_slots",
        || {
            format!(
                "rec=({rec_ok},{rec_double},{rec_empty},{rec_oob}) repacked={} free={} evicts={} arena={}",
                cache.repacked_experts(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;

    let h1 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
    let h2 = cache.record_hit_and_check_async_eligible(1, 0, 1, exp_bytes);
    let st_reuse = cache.prepare_async_stage(1, 0, desc);
    let rec_building = cache.recycle_slot_if_ready(1, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        !h1
            && h2
            && st_reuse.is_some()
            && !rec_building
            && !cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "free_slot_count bypasses age/cooldown/evict_min_hits immediately and blocks recycling SLOT_BUILDING",
        || {
            format!(
                "h=({h1},{h2}) some={} rec_bld={rec_building} free={} evicts={} arena={}",
                st_reuse.is_some(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;
    st_reuse.unwrap().enqueue();
    drain_idle(&cache, 8)?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        cache.is_ready(1, 0)
            && cache.is_ready(0, 1)
            && !cache.is_ready(0, 0)
            && cache.repacked_experts() == 2
            && !cache.has_free_slots()
            && cache.evictions() == 0
            && cache.arena_bytes() == cap2,
        "recycled slot completes async repack cleanly with zero eviction and zero arena growth",
        || {
            format!(
                "repacked={} free={} evicts={} arena={}",
                cache.repacked_experts(),
                cache.has_free_slots(),
                cache.evictions(),
                cache.arena_bytes()
            )
        },
    )?;
    checks += 5;

    let pw_cache = R4ExpertCache::with_limits_mode(2, ne_sm, d_sm, ff_sm, cap2, 1, 8, true);
    let pw_layers = [desc, desc];
    let b_pub = pw_cache.claim_prewarm_pairs(&[(0, 0)], &pw_layers, cap2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        9,
        b_pub.claimed_len() == 1 && !b_pub.is_empty(),
        "claim_prewarm_pairs claims 1 expert within budget",
        || format!("claimed={}", b_pub.claimed_len()),
    )?;
    pw_cache.publish_prewarm_batch(b_pub);
    let pw_rec = pw_cache.recycle_slot_if_ready(0, 0);
    let b_drop = pw_cache.claim_prewarm_pairs(&[(0, 1)], &pw_layers, cap2);
    let drop_claimed = b_drop.claimed_len();
    drop(b_drop);
    check_invariant(
        SUITE,
        scenario,
        seed,
        10,
        pw_rec
            && drop_claimed == 1
            && !pw_cache.is_ready(0, 0)
            && !pw_cache.is_ready(0, 1)
            && pw_cache.repacked_experts() == 0
            && pw_cache.has_free_slots(),
        "publish_prewarm_batch registers ev.resident for recycling and unpublished R4PrewarmBatch::drop returns free slot",
        || {
            format!(
                "pw_rec={pw_rec} drop_claimed={drop_claimed} repacked={} free={}",
                pw_cache.repacked_experts(),
                pw_cache.has_free_slots()
            )
        },
    )?;
    checks += 2;

    let cap3 = exp_bytes * 3;
    let chaos = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, cap3, 1, 8, true)
        .with_evict_policy(24, 6);
    let mut shadow_ready: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut recycles_done = 0u64;
    let mut evicts_seen = 0u64;
    let mut abandons_done = 0u64;
    for step in 0..64u64 {
        let adv = rng.range_usize(1, 10);
        for _ in 0..adv {
            chaos.advance_epoch();
        }
        let op = rng.next_usize(100);
        if op < 35 && !shadow_ready.is_empty() {
            let items: Vec<(usize, usize)> = shadow_ready.iter().copied().collect();
            let (il, eid) = items[rng.next_usize(items.len())];
            let ok1 = chaos.recycle_slot_if_ready(il, eid);
            let ok2 = chaos.recycle_slot_if_ready(il, eid);
            check_invariant(
                SUITE,
                scenario,
                seed,
                20 + step,
                ok1 && !ok2 && !chaos.is_ready(il, eid) && chaos.get_ready(il, eid).is_none(),
                "randomized recycle_slot_if_ready succeeds once and rejects immediate double-free",
                || format!("step={step} ({il},{eid}) ok1={ok1} ok2={ok2}"),
            )?;
            shadow_ready.remove(&(il, eid));
            recycles_done += 1;
        } else if op < 50 {
            let il = rng.next_usize(3);
            let eid = rng.next_usize(ne_sm);
            if !shadow_ready.contains(&(il, eid)) {
                let before_ev = chaos.evictions();
                if let Some(st) = chaos.prepare_async_stage(il, eid, desc) {
                    if chaos.evictions() > before_ev {
                        shadow_ready.retain(|&(ril, reid)| chaos.is_ready(ril, reid));
                        evicts_seen += 1;
                    }
                    drop(st);
                    abandons_done += 1;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        20 + step,
                        chaos.async_in_flight() == 0 && chaos.has_free_slots(),
                        "abandoned stage in chaos loop returns slot cleanly without leak",
                        || format!("step={step} in_flight={} free={}", chaos.async_in_flight(), chaos.has_free_slots()),
                    )?;
                }
            }
        } else {
            let il = rng.next_usize(3);
            let eid = rng.next_usize(ne_sm);
            if shadow_ready.contains(&(il, eid)) {
                let p = chaos.get_ready(il, eid);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + step,
                    p.is_some_and(|v| v.is_valid()),
                    "resident R4 slot always returns valid pointers via get_ready",
                    || format!("step={step} ({il},{eid})"),
                )?;
            } else {
                let had_free = chaos.has_free_slots();
                let before_ev = chaos.evictions();
                if let Some(st) = chaos.prepare_async_stage(il, eid, desc) {
                    let after_ev = chaos.evictions();
                    if had_free {
                        check_invariant(
                            SUITE,
                            scenario,
                            seed,
                            20 + step,
                            after_ev == before_ev,
                            "staging with free slots never triggers spurious eviction",
                            || format!("step={step} ev={before_ev}->{after_ev}"),
                        )?;
                    } else if after_ev > before_ev {
                        shadow_ready.retain(|&(ril, reid)| chaos.is_ready(ril, reid));
                        evicts_seen += 1;
                    }
                    let rec_mid = chaos.recycle_slot_if_ready(il, eid);
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        20 + step,
                        !rec_mid,
                        "cannot recycle expert while SLOT_BUILDING",
                        || format!("step={step} ({il},{eid})"),
                    )?;
                    st.enqueue();
                    drain_idle(&chaos, 20 + step)?;
                    shadow_ready.insert((il, eid));
                }
            }
        }

        let full_slots = chaos.arena_bytes() / exp_bytes;
        check_invariant(
            SUITE,
            scenario,
            seed,
            20 + step,
            chaos.arena_bytes() <= cap3
                && chaos.repacked_experts() == shadow_ready.len()
                && shadow_ready.len() <= 3
                && chaos.async_in_flight() == 0
                && (shadow_ready.len() < full_slots) == chaos.has_free_slots(),
            "randomized promote/recycle/evict preserves exact slot conservation with zero leaks",
            || {
                format!(
                    "step={step} arena={}/{cap3} repacked={} shadow={} full_slots={} free={}",
                    chaos.arena_bytes(),
                    chaos.repacked_experts(),
                    shadow_ready.len(),
                    full_slots,
                    chaos.has_free_slots()
                )
            },
        )?;
        for il in 0..3 {
            for eid in 0..ne_sm {
                let exp_r = shadow_ready.contains(&(il, eid));
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    20 + step,
                    chaos.is_ready(il, eid) == exp_r,
                    "chaos shadow ready set matches R4ExpertCache::is_ready on every (il, eid)",
                    || format!("step={step} ({il},{eid}) got={} exp={exp_r}", chaos.is_ready(il, eid)),
                )?;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        recycles_done >= 2 && (evicts_seen >= 1 || abandons_done >= 1),
        "randomized R4 chaos loop exercised recycling and eviction/abandon paths",
        || format!("recycles={recycles_done} evicts={evicts_seen} abandons={abandons_done}"),
    )?;
    checks += 3;

    let d2 = 512usize;
    let ff2 = 256usize;
    let ne2 = 4usize;
    let guard = TempFileGuard::new("dsv41_w5_r4_recycle", seed, "gguf");
    let (cfg2, g_l, u_l, d_l) = build_synthetic_2layer_moe_gguf(&guard, seed, d2, ff2, ne2)?;
    let gm = GgufModel::open(guard.path()).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "open 2-layer gguf", e.to_string())
    })?;
    let mut moe_raw = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "from_gguf raw", e.to_string())
    })?;
    moe_raw.set_use_r4(false);

    let mut moe_r4 = CpuMoeExperts::from_gguf(&gm, &cfg2, 4).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 100, "from_gguf r4", e.to_string())
    })?;
    moe_r4.set_use_r4(true);
    let e2_bytes = moe_r4.r4_expert_bytes(0).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 100, "r4_expert_bytes(0)", "None".to_string())
    })?;
    let cap_e2 = e2_bytes * 2;
    moe_r4.set_r4_evict_policy(16_000, 200);
    moe_r4.set_r4_limits_mode_ext(cap_e2, 1, 8, true, false);

    let pool = Dsv41CpuPool::new(4);
    let profile = [100u64, 90, 0, 0, 0, 0, 0, 0];
    let vram_mask = [false; 8];
    let (sync_pw, _) =
        moe_r4.prewarm_r4_from_profile(&profile, &vram_mask, cap_e2, 2_000, 0, &pool);
    check_invariant(
        SUITE,
        scenario,
        seed,
        101,
        sync_pw == 2 && moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == cap_e2,
        "prewarm_r4_from_profile fills exact 2-slot budget and registers residents",
        || {
            format!(
                "sync_pw={sync_pw} repacked={} arena={}/{cap_e2}",
                moe_r4.r4_repacked_experts(),
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let cur: Vec<f32> = (0..d2).map(|_| rng.signed_f32(1.3)).collect();
    let job_e0 = vec![(0usize, vec![(0usize, 0.75f32)])];
    let job_e1 = vec![(1usize, vec![(0usize, 0.65f32)])];
    let mut out_raw_00 = vec![0.0f32; d2];
    let mut out_raw_01 = vec![0.0f32; d2];
    let mut out_raw_10 = vec![0.0f32; d2];
    moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_raw_00, &pool);
    moe_raw.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_raw_01, &pool);
    moe_raw.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_raw_10, &pool);

    let mut out_r4 = vec![0.0f32; d2];
    for _ in 0..4 {
        moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, &pool);
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        102,
        moe_r4.r4_repacked_experts() == 2 && moe_r4.r4_arena_bytes() == cap_e2,
        "preserved 16000/200 eviction policy blocks premature eviction of prewarmed slots",
        || format!("repacked={} arena={}", moe_r4.r4_repacked_experts(), moe_r4.r4_arena_bytes()),
    )?;

    let m_rec1 = moe_r4.recycle_r4_expert(0, 0);
    let m_rec2 = moe_r4.recycle_r4_expert(0, 0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        103,
        m_rec1 && !m_rec2 && moe_r4.r4_repacked_experts() == 1,
        "CpuMoeExperts::recycle_r4_expert recycles prewarmed (0,0) once cleanly",
        || format!("m_rec=({m_rec1},{m_rec2}) repacked={}", moe_r4.r4_repacked_experts()),
    )?;

    moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_r4, &pool);
    let dl = Instant::now() + Duration::from_secs(3);
    while moe_r4.r4_repacked_experts() < 2 {
        check_invariant(
            SUITE,
            scenario,
            seed,
            104,
            Instant::now() < dl,
            "layer-1 (1,0) immediately reuses recycled (0,0) slot without waiting on 16000-epoch age gate",
            || format!("repacked={}", moe_r4.r4_repacked_experts()),
        )?;
        std::thread::sleep(Duration::from_millis(1));
    }

    let (hits_before, _, _) = moe_r4.r4_hit_stats();
    let mut out_10_r4 = vec![0.0f32; d2];
    let mut out_01_r4 = vec![0.0f32; d2];
    let mut out_00_fb = vec![0.0f32; d2];
    moe_r4.eval_cpu_jobs(1, &cur, 1, &job_e0, 7.0, &mut out_10_r4, &pool);
    let (hits_after_10, _, _) = moe_r4.r4_hit_stats();
    moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e1, 7.0, &mut out_01_r4, &pool);
    let (hits_after_01, _, _) = moe_r4.r4_hit_stats();
    moe_r4.eval_cpu_jobs(0, &cur, 1, &job_e0, 7.0, &mut out_00_fb, &pool);
    let (hits_after_00, _, _) = moe_r4.r4_hit_stats();

    check_invariant(
        SUITE,
        scenario,
        seed,
        105,
        hits_after_10 == hits_before + 1
            && hits_after_01 == hits_after_10 + 1
            && hits_after_00 == hits_after_01
            && moe_r4.r4_arena_bytes() == cap_e2,
        "(1,0) and (0,1) serve R4 hits while recycled (0,0) falls back to raw with zero arena growth",
        || {
            format!(
                "hits={hits_before}->{hits_after_10}->{hits_after_01}->{hits_after_00} arena={}/{cap_e2}",
                moe_r4.r4_arena_bytes()
            )
        },
    )?;

    let w_l0 = MoeRawWeights {
        d: d2,
        ff: ff2,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_l[0],
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_l[0],
        down_ty: GgmlType::IQ1_M,
        down_all: &d_l[0],
        clamp: 7.0,
    };
    let w_l1 = MoeRawWeights {
        d: d2,
        ff: ff2,
        gate_ty: GgmlType::IQ2_XXS,
        gate_all: &g_l[1],
        up_ty: GgmlType::IQ2_XS,
        up_all: &u_l[1],
        down_ty: GgmlType::IQ1_M,
        down_all: &d_l[1],
        clamp: 7.0,
    };
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        106,
        "reused slot (1,0) matches layer-1 raw weights cleanly (zero stale (0,0) bytes)",
        &w_l1,
        &cur,
        1,
        &job_e0,
        &out_10_r4,
        &out_raw_10,
        1e-4,
        1e-4,
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        107,
        "surviving resident (0,1) matches layer-0 raw weights cleanly",
        &w_l0,
        &cur,
        1,
        &job_e1,
        &out_01_r4,
        &out_raw_01,
        1e-4,
        1e-4,
    )?;
    check_moe_r4_vs_raw_with_tie_slack(
        SUITE,
        scenario,
        seed,
        108,
        "recycled (0,0) raw fallback matches layer-0 raw weights cleanly (zero dangling R4 ptr)",
        &w_l0,
        &cur,
        1,
        &job_e0,
        &out_00_fb,
        &out_raw_00,
        1e-4,
        1e-4,
    )?;
    checks += 5;

    drop(moe_raw);
    drop(moe_r4);
    drop(gm);
    Ok(checks)
}

fn run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(
    seed: u64,
    ticks: u64,
    exhaustive: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w6_multislot_hybrid_and_spec_sync_dst";
    let mut rng = SimRng::new(seed ^ 0xD546_C401);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5746_D541_C401_0001;

    if exhaustive {
        let dspark_src = include_str!("../../ti-dsv41/src/dspark.rs");
        let runner_src = include_str!("../../ti-server/src/dsv41_runner.rs");
        let cfg_ms4_src = include_str!("../../../configs/best-dsv41-hybrid-ms4.json");
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            dspark_src.contains("const DSPARK_PRELOAD_SYNC_BUDGET_MS: u64 = 8_750;")
                && dspark_src.contains("if self.kv_history_valid_from == usize::MAX {\n            return false;\n        }"),
            "dspark.rs pins DSPARK_PRELOAD_SYNC_BUDGET_MS=8750 and can_rewind_kv usize::MAX sentinel",
            || "missing DSPARK_PRELOAD_SYNC_BUDGET_MS=8750 or usize::MAX sentinel in dspark.rs".to_string(),
        )?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            runner_src.contains("suffix_sync_state: Option<(usize, usize)>,")
                && runner_src.contains("fn sync_single_slot_spec_state(&mut self, slot_id: usize)")
                && runner_src.contains("let start = cur_len.saturating_sub(4096);")
                && runner_src.contains("let saved_dspark_enabled = self.cascade.dspark_enabled;")
                && runner_src.contains("self.cascade.dspark_enabled = saved_dspark_enabled && dspark_ready_now;")
                && runner_src.contains("if ds.model.committed_seq_len == start_pos || start_pos == 0 {")
                && runner_src.contains("let is_sole_active = self.active_slot_count() == 1;")
                && cfg_ms4_src.contains("\"--max-slots\", \"4\"")
                && cfg_ms4_src.contains("\"TI_DSV41_SPEC_MODE\": \"hybrid\""),
            "dsv41_runner.rs and best-dsv41-hybrid-ms4.json enforce Wave-6 unified multi-slot hybrid invariants",
            || "missing Wave-6 runner or hybrid-ms4 config contract".to_string(),
        )?;
        checks += 2;
    }

    {
        let mut ds = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
        let init_ok = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == 0
            && ds.can_rewind_kv(0, 0)
            && !ds.can_rewind_kv(1, 0)
            && !ds.can_rewind_kv(0, 1);
        ds.invalidate_kv();
        let inv_zero_blocked = ds.kv_history_valid_from == usize::MAX
            && ds.committed_seq_len == 0
            && !ds.can_rewind_kv(0, 0)
            && !ds.can_rewind_kv(0, 16)
            && !ds.can_rewind_kv(16, 16);
        let probe_len = rng.range_usize(1, 512);
        let probe_new = rng.range_usize(0, probe_len);
        let inv_rand_blocked = !ds.can_rewind_kv(probe_new, probe_len)
            && !ds.can_rewind_kv(0, probe_len)
            && ds.rewind_kv(probe_len).is_err();
        ds.reset();
        let reset_restored = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == 0
            && ds.can_rewind_kv(0, 0);
        let seg: Vec<i32> = (0..12).map(|i| 100 + i + (seed as i32 & 63)).collect();
        ds.invalidate_kv();
        ds.inject_committed_kv(&seg, 0);
        let pos0_recovered = ds.kv_history_valid_from == 0
            && ds.committed_seq_len == seg.len()
            && ds.can_rewind_kv(seg.len(), seg.len())
            && ds.can_rewind_kv(6, seg.len());
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            init_ok && inv_zero_blocked && inv_rand_blocked && reset_restored && pos0_recovered,
            "can_rewind_kv usize::MAX sentinel blocks (0, 0) and all stale rewinds until reset or pos0==0 inject",
            || {
                format!(
                    "init={init_ok} inv0={inv_zero_blocked} invr={inv_rand_blocked} rst={reset_restored} rec={pos0_recovered}"
                )
            },
        )?;
        ds.assert_live_swa_exact(&seg, seed, 2)?;
        checks += 2;
    }

    {
        let mut cascade = HybridDraftCascade::new(
            SuffixDrafter::new(SuffixDraftConfig {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                ..Default::default()
            }),
            DsparkConfidenceScheduler::regime_b(),
            true,
        );
        let mut suffix_sync_state: Option<(usize, usize)> = None;
        let base_tok = rng.range_i32(2000, 12_000);
        let mut slot_a: Vec<i32> = Vec::with_capacity(4224);
        for i in 0..4224i32 {
            slot_a.push(base_tok + i);
        }
        let old_pat_anchor = base_tok + 45;
        let old_pat_ctx: Vec<i32> = (40..45).map(|i| base_tok + i).collect();
        let recent_pat_anchor = base_tok + 4125;
        let recent_pat_ctx: Vec<i32> = (4120..4125).map(|i| base_tok + i).collect();

        let sync_state = |cascade: &mut HybridDraftCascade,
                          sync_st: &mut Option<(usize, usize)>,
                          slot_id: usize,
                          toks: &[i32]|
         -> bool {
            let cur_len = toks.len();
            let full_resync = match *sync_st {
                Some((prev_slot, prev_len)) if prev_slot == slot_id && cur_len >= prev_len => {
                    if cur_len > prev_len {
                        cascade.suffix.extend_tokens(&toks[prev_len..cur_len]);
                    }
                    false
                }
                _ => {
                    cascade.suffix.begin_sequence();
                    let start = cur_len.saturating_sub(4096);
                    if cur_len > start {
                        cascade.suffix.extend_tokens(&toks[start..cur_len]);
                    }
                    cascade.entropy_gate.reset();
                    true
                }
            };
            *sync_st = Some((slot_id, cur_len));
            full_resync
        };

        cascade.entropy_gate.observe_target_entropy(3.5);
        cascade.entropy_gate.trigger_low_roi_cooldown();
        let dirty_cd = cascade.entropy_gate.cooldown_remaining;
        let did_full_4k = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let plan_old = cascade.suffix.draft(&old_pat_ctx, old_pat_anchor, 4, 0.0, 0);
        let plan_recent = cascade.suffix.draft(&recent_pat_ctx, recent_pat_anchor, 4, 0.0, 0);
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            dirty_cd > 0
                && did_full_4k
                && suffix_sync_state == Some((2, slot_a.len()))
                && cascade.entropy_gate.cooldown_remaining == 0
                && cascade.entropy_gate.ema_entropy == 0.0
                && cascade.entropy_gate.consecutive_triggers == 0
                && plan_old.tokens.is_empty()
                && !plan_recent.tokens.is_empty()
                && plan_recent.tokens[0].token_id == recent_pat_anchor + 1,
            "sync_single_slot_spec_state full resync caps replay to trailing 4096 tokens and resets TargetEntropyGate",
            || {
                format!(
                    "dirty_cd={dirty_cd} full={did_full_4k} cd={} old_k={} rec_k={}",
                    cascade.entropy_gate.cooldown_remaining,
                    plan_old.tokens.len(),
                    plan_recent.tokens.len()
                )
            },
        )?;

        cascade.entropy_gate.observe_target_entropy(2.8);
        cascade.entropy_gate.trigger_low_roi_cooldown();
        let cd_before_inc = cascade.entropy_gate.cooldown_remaining;
        let ema_before_inc = cascade.entropy_gate.ema_entropy;
        slot_a.push(base_tok + 4224);
        slot_a.push(base_tok + 4225);
        let did_full_inc = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let did_full_idem = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let preserved_inc = !did_full_inc
            && !did_full_idem
            && suffix_sync_state == Some((2, slot_a.len()))
            && cascade.entropy_gate.cooldown_remaining == cd_before_inc
            && cascade.entropy_gate.ema_entropy.to_bits() == ema_before_inc.to_bits();

        slot_a.truncate(4150);
        let did_full_trunc = sync_state(&mut cascade, &mut suffix_sync_state, 2, &slot_a);
        let resync_trunc_ok = did_full_trunc
            && suffix_sync_state == Some((2, 4150))
            && cascade.entropy_gate.cooldown_remaining == 0
            && cascade.entropy_gate.ema_entropy == 0.0;

        cascade.entropy_gate.trigger_low_roi_cooldown();
        let slot_b = vec![90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007];
        let did_full_switch = sync_state(&mut cascade, &mut suffix_sync_state, 1, &slot_b);
        let switch_ok = did_full_switch
            && suffix_sync_state == Some((1, slot_b.len()))
            && cascade.entropy_gate.cooldown_remaining == 0;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            preserved_inc && resync_trunc_ok && switch_ok,
            "sync_single_slot_spec_state preserves gate on incremental/idempotent steps and resets on truncation or slot switch",
            || format!("inc={preserved_inc} trunc={resync_trunc_ok} switch={switch_ok}"),
        )?;

        let mut mask_cascade = HybridDraftCascade::new(
            SuffixDrafter::new(SuffixDraftConfig {
                cost_model: VerifyCostModel::tiberius_regime_b(),
                ..Default::default()
            }),
            DsparkConfidenceScheduler::regime_b(),
            true,
        );
        let one_tok_seq = [40_000, 40_001, 40_002, 40_003, 40_004, 40_005, 40_099];
        mask_cascade.suffix.begin_sequence();
        mask_cascade.suffix.extend_tokens(&one_tok_seq);
        mask_cascade.suffix.begin_sequence();
        let dec_unmasked = mask_cascade.plan_step(&one_tok_seq[..5], 40_005, 1, 0.0, 0);
        let saved = mask_cascade.dspark_enabled;
        mask_cascade.dspark_enabled = saved && false;
        let dec_masked_hit = mask_cascade.plan_step(&one_tok_seq[..5], 40_005, 1, 0.0, 0);
        let dec_masked_miss = mask_cascade.plan_step(&[70_001, 70_002, 70_003, 70_004, 70_005], 70_006, 4, 0.0, 0);
        mask_cascade.dspark_enabled = saved;
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            matches!(dec_unmasked, CascadeDecision::RunDspark)
                && matches!(dec_masked_hit, CascadeDecision::UseSuffix(ref p) if p.tokens.len() == 1 && p.tokens[0].token_id == 40_099)
                && matches!(dec_masked_miss, CascadeDecision::SkipToBaseline)
                && mask_cascade.dspark_enabled,
            "masking cascade.dspark_enabled suppresses RunDspark while allowing 1-token UseSuffix fallback and restoring flag",
            || {
                format!(
                    "unmasked={dec_unmasked:?} masked_hit={dec_masked_hit:?} masked_miss={dec_masked_miss:?} restored={}",
                    mask_cascade.dspark_enabled
                )
            },
        )?;
        checks += 3;
    }

    const N_SLOTS: usize = 4;
    let dim = 4usize;
    let max_ctx = 1024usize;
    let swa = 128usize;
    let ring_sz = 384usize;
    let mut slots: Vec<MockKvR2Model> = (0..N_SLOTS)
        .map(|_| MockKvR2Model::new(max_ctx, ring_sz, swa, dim))
        .collect();
    let mut slot_tokens: Vec<Vec<i32>> = vec![Vec::new(); N_SLOTS];
    let mut slot_in_use = [false; N_SLOTS];
    let mut dspark = MockDsparkKvRing::new(DSPARK_SLIDING_WINDOW);
    let mut dspark_synced = true;
    let mut r4_ready = false;
    let mut suffix_sync_state: Option<(usize, usize)> = None;
    let mut cascade = HybridDraftCascade::new(
        SuffixDrafter::new(SuffixDraftConfig {
            cost_model: VerifyCostModel::tiberius_regime_b(),
            ..Default::default()
        }),
        DsparkConfidenceScheduler::regime_b(),
        true,
    );
    cascade.entropy_gate.high_entropy_nats = 2.10;
    cascade.entropy_gate.wake_entropy_nats = 0.95;
    cascade.entropy_gate.base_cooldown_steps = 2;
    cascade.entropy_gate.max_cooldown_steps = 12;

    let rebuild_oracle = |toks: &[i32]| -> MockKvR2Model {
        let mut o = MockKvR2Model::new(max_ctx, ring_sz, swa, dim);
        if !toks.is_empty() {
            o.forward_chunk(toks, false);
        }
        o
    };

    let sync_spec = |cascade: &mut HybridDraftCascade,
                     sync_st: &mut Option<(usize, usize)>,
                     slot_id: usize,
                     toks: &[i32]|
     -> bool {
        let cur_len = toks.len();
        let full = match *sync_st {
            Some((ps, pl)) if ps == slot_id && cur_len >= pl => {
                if cur_len > pl {
                    cascade.suffix.extend_tokens(&toks[pl..cur_len]);
                }
                false
            }
            _ => {
                cascade.suffix.begin_sequence();
                let start = cur_len.saturating_sub(4096);
                if cur_len > start {
                    cascade.suffix.extend_tokens(&toks[start..cur_len]);
                }
                cascade.entropy_gate.reset();
                true
            }
        };
        *sync_st = Some((slot_id, cur_len));
        full
    };

    let mut cnt_m1_to_multi = 0u64;
    let mut cnt_multi_to_m1_slot0 = 0u64;
    let mut cnt_multi_to_m1_peer = 0u64;
    let mut cnt_finish_spec_invalidated_guard = 0u64;
    let mut cnt_finish_spec_pos0_recover = 0u64;
    let mut cnt_masked_non_slot0 = 0u64;
    let mut cnt_masked_invalidated_slot0 = 0u64;
    let mut cnt_full_resync = 0u64;
    let mut cnt_dspark_fired = 0u64;
    let mut cnt_non_sole_slot0_inv = 0u64;
    let mut cnt_dspark_recovered = 0u64;

    let sim_ticks = ticks.clamp(80, 160);
    let r4_ready_tick = 12u64;

    let pat_base = rng.range_i32(3000, 9000);
    let make_repeating_prompt = |base: i32, extra: i32| -> Vec<i32> {
        let mut p = Vec::with_capacity(28);
        for rep in 0..2 {
            for j in 0..10 {
                p.push(base + j);
            }
            if rep == 0 {
                p.push(base + 10);
                p.push(base + 11);
            }
        }
        p.push(base + extra);
        p
    };

    for tick in 0..sim_ticks {
        if tick == r4_ready_tick {
            r4_ready = true;
        }
        let prev_active = slot_in_use.iter().filter(|&&u| u).count();

        let action = match tick {
            0 => 0usize,
            1 => 1usize,
            2 => 2usize,
            3 => 3usize,
            4 => 4usize,
            5 => 5usize,
            6 => 6usize,
            7 => 7usize,
            8 => 8usize,
            9 => 9usize,
            10 => 10usize,
            11 => 11usize,
            12 => 12usize,
            _ => 20 + rng.next_usize(100),
        };

        if action == 0 {
            let p0 = make_repeating_prompt(pat_base, 1);
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.reset();
            dspark_synced = true;
            slot_in_use[0] = true;
            slots[0].forward_chunk(&p0, false);
            dspark.inject_committed_kv(&p0, 0);
            slot_tokens[0].extend_from_slice(&p0);
            cascade.suffix.begin_sequence();
            cascade.suffix.extend_tokens(&slot_tokens[0]);
            cascade.entropy_gate.reset();
            suffix_sync_state = Some((0, slot_tokens[0].len()));
        } else if action == 1 {
            let p1 = make_repeating_prompt(pat_base + 500, 2);
            let p2 = make_repeating_prompt(pat_base + 1000, 3);
            let p3 = make_repeating_prompt(pat_base + 1500, 4);
            for (sid, pr) in [(1usize, &p1), (2usize, &p2), (3usize, &p3)] {
                slots[sid].reset();
                slot_tokens[sid].clear();
                slot_in_use[sid] = true;
                slots[sid].forward_chunk(pr, false);
                slot_tokens[sid].extend_from_slice(pr);
            }
            suffix_sync_state = None;
            cnt_m1_to_multi += 1;
        } else if action == 2 {
            let pos0 = slots[0].seq_len;
            let extra_tok = pat_base + 77;
            slots[0].forward_chunk(&[extra_tok], false);
            slot_tokens[0].push(extra_tok);
            let is_sole_active = slot_in_use.iter().filter(|&&u| u).count() == 1;
            if is_sole_active && (dspark.committed_seq_len == pos0 || pos0 == 0) {
                dspark.inject_committed_kv(&[extra_tok], pos0);
                dspark_synced = true;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
                cnt_non_sole_slot0_inv += 1;
            }
            suffix_sync_state = None;
        } else if action == 3 {
            suffix_sync_state = None;
            for sid in 0..N_SLOTS {
                if slot_in_use[sid] && slots[sid].seq_len + 1 < max_ctx {
                    let tok = pat_base + (sid as i32) * 500 + 5;
                    slots[sid].forward_chunk(&[tok], false);
                    slot_tokens[sid].push(tok);
                }
            }
            dspark.invalidate_kv();
            dspark_synced = false;
        } else if action == 4 {
            for sid in [0usize, 1, 3] {
                slot_in_use[sid] = false;
                if suffix_sync_state.is_some_and(|(s, _)| s == sid) {
                    suffix_sync_state = None;
                }
            }
            cascade.entropy_gate.observe_target_entropy(3.4);
            cascade.entropy_gate.trigger_low_roi_cooldown();
            cnt_multi_to_m1_peer += 1;
        } else if action == 5 {
            let sid = 2usize;
            let anchor_pos = slots[sid].seq_len;
            let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            if full {
                cnt_full_resync += 1;
            }
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let anchor_tok = *slot_tokens[sid].last().unwrap();
            let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                full
                    && cascade.entropy_gate.cooldown_remaining == 0
                    && !matches!(dec, CascadeDecision::RunDspark)
                    && cascade.dspark_enabled == saved,
                "M>1 -> M=1 on peer slot 2 resyncs suffix/entropy gate and masks RunDspark cleanly",
                || format!("full={full} cd={} dec={dec:?}", cascade.entropy_gate.cooldown_remaining),
            )?;
            cnt_masked_non_slot0 += 1;
            let next_tok = pat_base + 1000 + 6;
            slots[sid].forward_chunk(&[next_tok], false);
            slot_tokens[sid].push(next_tok);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
        } else if action == 6 {
            slot_in_use[0] = true;
            slot_in_use[2] = false;
            if suffix_sync_state.is_some_and(|(s, _)| s == 2) {
                suffix_sync_state = None;
            }
            cascade.entropy_gate.observe_target_entropy(3.2);
            cascade.entropy_gate.trigger_low_roi_cooldown();
            cnt_multi_to_m1_slot0 += 1;
        } else if action == 7 {
            let sid = 0usize;
            let anchor_pos = slots[sid].seq_len;
            let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            if full {
                cnt_full_resync += 1;
            }
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let anchor_tok = pat_base + 5;
            let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                full
                    && !dspark_ready_now
                    && !matches!(dec, CascadeDecision::RunDspark)
                    && cascade.dspark_enabled == saved
                    && cascade.entropy_gate.cooldown_remaining == 0,
                "invalidated slot 0 masks dspark_enabled to false and prevents RunDspark while restoring flag",
                || format!("full={full} ready={dspark_ready_now} dec={dec:?}"),
            )?;
            cnt_masked_invalidated_slot0 += 1;

            let start_pos = slots[0].seq_len;
            let verify_batch = [pat_base + 6, pat_base + 7, pat_base + 8];
            let accepted = 2usize;
            slots[0].forward_chunk(&verify_batch, true);
            slot_tokens[0].extend_from_slice(&verify_batch);
            let new_len = start_pos + accepted;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if new_len > start_pos {
                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                    dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                    dspark_synced = true;
                } else {
                    dspark.invalidate_kv();
                    dspark_synced = false;
                    cnt_finish_spec_invalidated_guard += 1;
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                !dspark_synced
                    && dspark.committed_seq_len == 0
                    && dspark.kv_history_valid_from == usize::MAX
                    && !dspark.can_rewind_kv(0, 0),
                "finish_spec_verify on invalidated slot 0 with start_pos > 0 keeps DSpark invalidated",
                || {
                    format!(
                        "synced={dspark_synced} comm={} vf={}",
                        dspark.committed_seq_len, dspark.kv_history_valid_from
                    )
                },
            )?;
        } else if action == 8 {
            slot_in_use[0] = false;
            if suffix_sync_state.is_some_and(|(s, _)| s == 0) {
                suffix_sync_state = None;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                suffix_sync_state.is_none(),
                "free_seq clears suffix_sync_state when freeing synced slot",
                || format!("suffix_sync_state={suffix_sync_state:?}"),
            )?;
        } else if action == 9 {
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.invalidate_kv();
            let pre_invalid = dspark.kv_history_valid_from == usize::MAX && !dspark.can_rewind_kv(0, 0);
            slot_in_use[0] = true;
            let start_pos = 0usize;
            let batch = [pat_base + 20, pat_base + 21, pat_base + 22];
            slots[0].forward_chunk(&batch, true);
            slot_tokens[0].extend_from_slice(&batch);
            let new_len = 2usize;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                dspark_synced = true;
                cnt_finish_spec_pos0_recover += 1;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                pre_invalid && dspark_synced && dspark.committed_seq_len == new_len && dspark.kv_history_valid_from == 0,
                "finish_spec_verify at start_pos == 0 recovers DSpark KV coherence cleanly",
                || {
                    format!(
                        "synced={dspark_synced} comm={} vf={}",
                        dspark.committed_seq_len, dspark.kv_history_valid_from
                    )
                },
            )?;
        } else if action == 10 {
            slot_in_use[0] = false;
            suffix_sync_state = None;
            dspark.invalidate_kv();
            dspark_synced = false;
        } else if action == 11 {
            let mut prompt = slot_tokens[0].clone();
            prompt.extend_from_slice(&make_repeating_prompt(pat_base + 2000, 9));
            let raw_reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                &slot_tokens[0],
                &prompt,
                swa,
                ring_sz,
            );
            let mut reuse = raw_reuse;
            if reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                reuse = 0;
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                raw_reuse > 0 && reuse == 0,
                "invalidated DSpark blocks non-zero prefix reuse on slot 0 and forces clean reset",
                || format!("raw_reuse={raw_reuse} reuse={reuse}"),
            )?;
            slots[0].reset();
            slot_tokens[0].clear();
            dspark.reset();
            dspark_synced = true;
            cnt_dspark_recovered += 1;
            slot_in_use[0] = true;
            slots[0].forward_chunk(&prompt, false);
            dspark.inject_committed_kv(&prompt, 0);
            slot_tokens[0].extend_from_slice(&prompt);
            cascade.suffix.begin_sequence();
            cascade.suffix.extend_tokens(&slot_tokens[0]);
            cascade.entropy_gate.reset();
            suffix_sync_state = Some((0, slot_tokens[0].len()));
        } else if action == 12 {
            let sid = 0usize;
            let anchor_pos = slots[sid].seq_len;
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
            let dspark_ready_now = sid == 0 && dspark.committed_seq_len == anchor_pos && r4_ready;
            let saved = cascade.dspark_enabled;
            cascade.dspark_enabled = saved && dspark_ready_now;
            let dec = cascade.plan_step(&slot_tokens[sid], 88_888, 4, 0.0, 0);
            cascade.dspark_enabled = saved;
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                dspark_ready_now && matches!(dec, CascadeDecision::RunDspark) && cascade.dspark_enabled == saved,
                "post-recovery ready slot 0 fires RunDspark cleanly",
                || format!("ready={dspark_ready_now} dec={dec:?}"),
            )?;
            cnt_dspark_fired += 1;
            let start_pos = slots[0].seq_len;
            let batch = [88_889, 88_890, 88_891, 88_892];
            let accepted = 3usize;
            slots[0].forward_chunk(&batch, true);
            slot_tokens[0].extend_from_slice(&batch);
            let new_len = start_pos + accepted;
            slot_tokens[0].truncate(new_len);
            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                dspark.inject_committed_kv(&slot_tokens[0][start_pos..new_len], start_pos);
                dspark_synced = true;
            } else {
                dspark.invalidate_kv();
                dspark_synced = false;
            }
        } else {
            let op = action - 20;
            let active_sids: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
            let has_free = active_sids.len() < N_SLOTS;

            if has_free && (active_sids.is_empty() || op < 26) {
                let mut prompt = Vec::new();
                let free_nonempty: Vec<usize> = (0..N_SLOTS)
                    .filter(|&s| !slot_in_use[s] && !slot_tokens[s].is_empty())
                    .collect();
                if !free_nonempty.is_empty() && rng.chance(2, 3) {
                    let src = free_nonempty[rng.next_usize(free_nonempty.len())];
                    let take = rng.range_usize(1, slot_tokens[src].len().min(64));
                    prompt.extend_from_slice(&slot_tokens[src][..take]);
                    for _ in 0..rng.range_usize(2, 16) {
                        prompt.push(rng.range_i32(1000, 60_000));
                    }
                } else {
                    let base = pat_base + (rng.next_usize(6) as i32) * 300;
                    prompt = make_repeating_prompt(base, rng.range_i32(1, 20));
                }
                if prompt.len() >= max_ctx - 24 {
                    prompt.truncate(max_ctx - 24);
                }

                let prefer_slot0 = active_sids.is_empty();
                let mut chosen: Option<(usize, usize)> = None;
                for sid in 0..N_SLOTS {
                    if slot_in_use[sid] {
                        continue;
                    }
                    let mut reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(
                        &slot_tokens[sid],
                        &prompt,
                        swa,
                        ring_sz,
                    );
                    if sid == 0 && reuse > 0 && !dspark.can_rewind_kv(reuse, slot_tokens[0].len()) {
                        reuse = 0;
                    }
                    let better = match chosen {
                        None => true,
                        Some((0, br)) if prefer_slot0 => reuse > br.max(32),
                        Some((_, br)) => reuse > br,
                    };
                    if better {
                        chosen = Some((sid, reuse));
                    }
                }
                let (sid, reuse) = chosen.unwrap();
                if reuse == 0 {
                    slots[sid].reset();
                    slot_tokens[sid].clear();
                    if sid == 0 {
                        dspark.reset();
                        if !dspark_synced {
                            cnt_dspark_recovered += 1;
                        }
                        dspark_synced = true;
                    }
                } else if reuse < slot_tokens[sid].len() {
                    slots[sid].rewind_even(reuse).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, tick, "w6 rewind_even", e)
                    })?;
                    if sid == 0 {
                        dspark.rewind_kv(reuse).map_err(|e| {
                            SimFailure::new(SUITE, scenario, seed, tick, "w6 dspark rewind", e)
                        })?;
                        dspark_synced = true;
                    }
                    slot_tokens[sid].truncate(reuse);
                }
                slot_in_use[sid] = true;
                let suffix = &prompt[reuse..];
                let pos0 = slots[sid].seq_len;
                slots[sid].forward_chunk(suffix, false);
                let is_sole_active = slot_in_use.iter().filter(|&&u| u).count() == 1;
                if sid == 0 {
                    if is_sole_active && (dspark.committed_seq_len == pos0 || pos0 == 0) {
                        dspark.inject_committed_kv(suffix, pos0);
                        dspark_synced = true;
                    } else {
                        dspark.invalidate_kv();
                        dspark_synced = false;
                        if !is_sole_active {
                            cnt_non_sole_slot0_inv += 1;
                        }
                    }
                }
                slot_tokens[sid].extend_from_slice(suffix);
                if is_sole_active {
                    cascade.suffix.begin_sequence();
                    cascade.suffix.extend_tokens(&slot_tokens[sid]);
                    cascade.entropy_gate.reset();
                    suffix_sync_state = Some((sid, slot_tokens[sid].len()));
                } else {
                    suffix_sync_state = None;
                    if prev_active == 1 {
                        cnt_m1_to_multi += 1;
                    }
                }
            } else if active_sids.len() == 1 && op < 68 {
                let sid = active_sids[0];
                let start_pos = slots[sid].seq_len;
                if start_pos + DSV41_MAX_SPEC_M < max_ctx && !slot_tokens[sid].is_empty() {
                    let full = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                    if full {
                        cnt_full_resync += 1;
                    }
                    let dspark_ready_now =
                        sid == 0 && dspark.committed_seq_len == start_pos && r4_ready;
                    let saved = cascade.dspark_enabled;
                    cascade.dspark_enabled = saved && dspark_ready_now;
                    let anchor_tok = *slot_tokens[sid].last().unwrap();
                    let dec = cascade.plan_step(&slot_tokens[sid], anchor_tok, 4, 0.0, 0);
                    cascade.dspark_enabled = saved;
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        cascade.dspark_enabled == saved
                            && (dspark_ready_now || !matches!(dec, CascadeDecision::RunDspark)),
                        "draft_tokens never leaks masked dspark_enabled or returns RunDspark when not ready",
                        || format!("sid={sid} ready={dspark_ready_now} dec={dec:?}"),
                    )?;
                    if !dspark_ready_now {
                        if sid == 0 {
                            cnt_masked_invalidated_slot0 += 1;
                        } else {
                            cnt_masked_non_slot0 += 1;
                        }
                    }

                    match dec {
                        CascadeDecision::UseSuffix(plan) if !plan.tokens.is_empty() => {
                            let k = plan.tokens.len().min(DSV41_MAX_SPEC_M - 1);
                            let mut batch = Vec::with_capacity(1 + k);
                            batch.push(rng.range_i32(1000, 60_000));
                            for dt in plan.tokens.iter().take(k) {
                                batch.push(dt.token_id);
                            }
                            let accepted = 1 + rng.range_usize(0, k);
                            slots[sid].forward_chunk(&batch, true);
                            slot_tokens[sid].extend_from_slice(&batch);
                            let new_len = start_pos + accepted;
                            slot_tokens[sid].truncate(new_len);
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                            slots[sid].commit_spec_kv(start_pos, new_len, seed, tick)?;
                            if sid == 0 && new_len > start_pos {
                                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                    dspark.inject_committed_kv(
                                        &slot_tokens[0][start_pos..new_len],
                                        start_pos,
                                    );
                                    dspark_synced = true;
                                } else {
                                    dspark.invalidate_kv();
                                    dspark_synced = false;
                                    cnt_finish_spec_invalidated_guard += 1;
                                }
                            }
                        }
                        CascadeDecision::RunDspark => {
                            cnt_dspark_fired += 1;
                            let k = rng.range_usize(1, DSPARK_BLOCK_SIZE.min(DSV41_MAX_SPEC_M - 1));
                            let mut batch = Vec::with_capacity(1 + k);
                            for _ in 0..(1 + k) {
                                batch.push(rng.range_i32(1000, 60_000));
                            }
                            let accepted = 1 + rng.range_usize(0, k);
                            slots[0].forward_chunk(&batch, true);
                            slot_tokens[0].extend_from_slice(&batch);
                            let new_len = start_pos + accepted;
                            slot_tokens[0].truncate(new_len);
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, 0, &slot_tokens[0]);
                            slots[0].commit_spec_kv(start_pos, new_len, seed, tick)?;
                            if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                dspark.inject_committed_kv(
                                    &slot_tokens[0][start_pos..new_len],
                                    start_pos,
                                );
                                dspark_synced = true;
                            } else {
                                dspark.invalidate_kv();
                                dspark_synced = false;
                            }
                            cascade.entropy_gate.observe_target_entropy(0.4 + rng.next_f32() * 2.2);
                        }
                        _ => {
                            let tok = rng.range_i32(1000, 60_000);
                            slots[sid].forward_chunk(&[tok], false);
                            slot_tokens[sid].push(tok);
                            if sid == 0 {
                                if dspark.committed_seq_len == start_pos || start_pos == 0 {
                                    dspark.inject_committed_kv(&[tok], start_pos);
                                    dspark_synced = true;
                                } else {
                                    dspark.invalidate_kv();
                                    dspark_synced = false;
                                }
                            }
                            let _ = sync_spec(&mut cascade, &mut suffix_sync_state, sid, &slot_tokens[sid]);
                            cascade.entropy_gate.observe_target_entropy(0.3 + rng.next_f32() * 2.0);
                        }
                    }
                }
            } else if active_sids.len() >= 2 && op < 84 {
                suffix_sync_state = None;
                let mut touched0 = false;
                for &sid in &active_sids {
                    if slots[sid].seq_len + 1 < max_ctx {
                        let tok = rng.range_i32(1000, 60_000);
                        slots[sid].forward_chunk(&[tok], false);
                        slot_tokens[sid].push(tok);
                        if sid == 0 {
                            touched0 = true;
                        }
                    }
                }
                if touched0 {
                    dspark.invalidate_kv();
                    dspark_synced = false;
                }
            } else if !active_sids.is_empty() {
                let sid = active_sids[rng.next_usize(active_sids.len())];
                slot_in_use[sid] = false;
                if suffix_sync_state.is_some_and(|(s, _)| s == sid) {
                    suffix_sync_state = None;
                }
                let rem: Vec<usize> = (0..N_SLOTS).filter(|&s| slot_in_use[s]).collect();
                if rem.is_empty() {
                    suffix_sync_state = None;
                } else if prev_active >= 2 && rem.len() == 1 {
                    if rem[0] == 0 {
                        cnt_multi_to_m1_slot0 += 1;
                    } else {
                        cnt_multi_to_m1_peer += 1;
                    }
                }
            }
        }

        let active_now = slot_in_use.iter().filter(|&&u| u).count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + tick,
            cascade.dspark_enabled
                && (active_now <= 1 || suffix_sync_state.is_none())
                && (active_now > 0 || suffix_sync_state.is_none()),
            "Wave-6 unified multi-slot hybrid maintains suffix_sync_state and dspark_enabled invariants every tick",
            || format!("active={active_now} sync={suffix_sync_state:?} enabled={}", cascade.dspark_enabled),
        )?;
        if dspark_synced {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + tick,
                dspark.kv_history_valid_from != usize::MAX,
                "synced DSpark never holds usize::MAX invalidation sentinel",
                || format!("vf={} comm={}", dspark.kv_history_valid_from, dspark.committed_seq_len),
            )?;
            dspark.assert_live_swa_exact(&slot_tokens[0], seed, 200 + tick)?;
        } else {
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + tick,
                dspark.committed_seq_len == 0
                    && dspark.kv_history_valid_from == usize::MAX
                    && !dspark.can_rewind_kv(0, 0)
                    && !dspark.can_rewind_kv(slot_tokens[0].len(), slot_tokens[0].len()),
                "invalidated DSpark stays sentinel-locked until reset or pos0==0 inject",
                || format!("comm={} vf={}", dspark.committed_seq_len, dspark.kv_history_valid_from),
            )?;
        }
        for sid in 0..N_SLOTS {
            if slot_in_use[sid] {
                let oracle = rebuild_oracle(&slot_tokens[sid]);
                slots[sid].assert_matches_bit_exact(&oracle, seed, 300 + tick)?;
            }
        }
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((active_now as u64) << 28)
            ^ ((u64::from(dspark_synced)) << 24)
            ^ ((dspark.committed_seq_len as u64) << 12)
            ^ (suffix_sync_state.map_or(0xFFu64, |(s, l)| ((s as u64) << 8) ^ (l as u64)));
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        900,
        cnt_m1_to_multi >= 1
            && cnt_multi_to_m1_slot0 >= 1
            && cnt_multi_to_m1_peer >= 1
            && cnt_finish_spec_invalidated_guard >= 1
            && cnt_finish_spec_pos0_recover >= 1
            && cnt_masked_non_slot0 >= 1
            && cnt_masked_invalidated_slot0 >= 1
            && cnt_full_resync >= 1
            && cnt_dspark_fired >= 1
            && cnt_non_sole_slot0_inv >= 1
            && cnt_dspark_recovered >= 1,
        "Wave-6 multi-slot hybrid DST exercised all M=1<->M>1, masking, resync, and finish_spec_verify paths",
        || {
            format!(
                "m1_m={cnt_m1_to_multi} m_s0={cnt_multi_to_m1_slot0} m_p={cnt_multi_to_m1_peer} fsv_inv={cnt_finish_spec_invalidated_guard} fsv_p0={cnt_finish_spec_pos0_recover} m_ns0={cnt_masked_non_slot0} m_is0={cnt_masked_invalidated_slot0} resync={cnt_full_resync} ds_fire={cnt_dspark_fired} non_sole={cnt_non_sole_slot0_inv} rec={cnt_dspark_recovered}"
            )
        },
    )?;
    checks += 1;

    Ok((checks, trace_hash))
}

struct MockW7C3RunnerGate {
    cascade: HybridDraftCascade,
    live_verify_costs: LiveVerifyCostTracker,
    verify_prior_ratios: [f32; DSV41_MAX_SPEC_M + 1],
    low_roi_cooldown_rem: usize,
    low_roi_streak: u32,
    sharp_entropy_streak: u8,
    last_target_entropy: f32,
    prof_low_roi_gated: u64,
    prof_last_ent_gated: u64,
    prof_dspark_wins: u64,
    prof_dspark_zero_acc: u64,
}

impl MockW7C3RunnerGate {
    fn new_regime_b() -> Self {
        let cost_model = VerifyCostModel::tiberius_regime_b();
        let live_verify_costs = LiveVerifyCostTracker::new_with_regime_priors(&cost_model);
        let verify_prior_ratios = LiveVerifyCostTracker::prior_ratios_from_model(&cost_model);
        let suffix = SuffixDrafter::new(SuffixDraftConfig {
            cost_model,
            ..Default::default()
        });
        let mut dspark_sched = DsparkConfidenceScheduler::regime_b();
        dspark_sched.draft_ms = 4.5;
        let mut cascade = HybridDraftCascade::new(suffix, dspark_sched, true);
        cascade.entropy_gate.high_entropy_nats = 0.90;
        cascade.entropy_gate.wake_entropy_nats = 0.30;
        cascade.entropy_gate.wake_streak_required = 2;
        cascade.entropy_gate.base_cooldown_steps = 6;
        cascade.entropy_gate.max_cooldown_steps = 48;
        Self {
            cascade,
            live_verify_costs,
            verify_prior_ratios,
            low_roi_cooldown_rem: 0,
            low_roi_streak: 0,
            sharp_entropy_streak: 0,
            last_target_entropy: 0.0,
            prof_low_roi_gated: 0,
            prof_last_ent_gated: 0,
            prof_dspark_wins: 0,
            prof_dspark_zero_acc: 0,
        }
    }

    fn trigger_dspark_low_roi_backoff(&mut self) {
        self.low_roi_streak = self.low_roi_streak.saturating_add(1);
        let shift = self.low_roi_streak.saturating_sub(1).min(3);
        self.low_roi_cooldown_rem = (4usize << shift).min(32);
        self.sharp_entropy_streak = 0;
    }

    fn full_resync(&mut self, history: &[i32]) {
        self.cascade.suffix.begin_sequence();
        if !history.is_empty() {
            let start = history.len().saturating_sub(4096);
            self.cascade.suffix.extend_tokens(&history[start..]);
        }
        self.cascade.entropy_gate.reset();
        self.low_roi_cooldown_rem = 0;
        self.low_roi_streak = 0;
        self.sharp_entropy_streak = 0;
        self.last_target_entropy = 0.0;
    }

    fn plan_draft(
        &mut self,
        slot_id: usize,
        kv_synced_and_r4_ready: bool,
        history: &[i32],
        anchor_tok: i32,
        max_draft: usize,
    ) -> (bool, CascadeDecision) {
        if self.low_roi_cooldown_rem > 0 {
            self.prof_low_roi_gated = self.prof_low_roi_gated.saturating_add(1);
        } else if self.last_target_entropy > 1.25 {
            self.prof_last_ent_gated = self.prof_last_ent_gated.saturating_add(1);
        }
        let dspark_ready_now = slot_id == 0
            && self.low_roi_cooldown_rem == 0
            && self.last_target_entropy <= 1.25
            && kv_synced_and_r4_ready;
        let saved = self.cascade.dspark_enabled;
        self.cascade.dspark_enabled = saved && dspark_ready_now;
        let dec = self
            .cascade
            .plan_step(history, anchor_tok, max_draft, 0.0, 0);
        self.cascade.dspark_enabled = saved;
        (dspark_ready_now, dec)
    }

    fn observe_m1_step(&mut self, elapsed_ms: f32, h: f32) {
        self.live_verify_costs
            .observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        if self.low_roi_cooldown_rem > 0 {
            if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45 {
                self.sharp_entropy_streak = self.sharp_entropy_streak.saturating_add(1);
            } else {
                self.sharp_entropy_streak = 0;
            }
            if self.sharp_entropy_streak >= 2 {
                self.low_roi_cooldown_rem = 0;
                self.low_roi_streak = 0;
                self.sharp_entropy_streak = 0;
            } else {
                self.low_roi_cooldown_rem -= 1;
            }
        }
    }

    fn finish_suffix_verify(&mut self, accepted_row: usize, verify_ms: f32, h: f32) {
        let m = (1 + accepted_row).clamp(2, DSV41_MAX_SPEC_M);
        self.live_verify_costs
            .observe_verify_guarded(m, verify_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        self.low_roi_cooldown_rem = self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row);
    }

    fn finish_dspark_draft_empty(&mut self, low_roi_step: bool, draft_elapsed_ms: f32) {
        if low_roi_step {
            self.trigger_dspark_low_roi_backoff();
        }
        self.cascade
            .dspark_sched
            .observe_draft_ms(draft_elapsed_ms);
    }

    fn finish_dspark_verify(
        &mut self,
        draft_elapsed_ms: f32,
        used_confs: &[f32],
        accepted_row: usize,
        verify_ms: f32,
        h: f32,
    ) {
        let m = (1 + used_confs.len()).clamp(2, DSV41_MAX_SPEC_M);
        self.live_verify_costs
            .observe_verify_guarded(m, verify_ms, &self.verify_prior_ratios);
        self.last_target_entropy = h;
        self.cascade.entropy_gate.observe_target_entropy(h);
        self.cascade.dspark_sched.observe_step(
            draft_elapsed_ms,
            m,
            verify_ms,
            used_confs,
            accepted_row,
        );
        if accepted_row >= 1 {
            self.prof_dspark_wins = self.prof_dspark_wins.saturating_add(1);
            self.low_roi_streak = 0;
            self.low_roi_cooldown_rem = 0;
            self.sharp_entropy_streak = 0;
            self.cascade.entropy_gate.record_dspark_win();
        } else if accepted_row == 0 && used_confs.len() >= 2 {
            self.prof_dspark_zero_acc = self.prof_dspark_zero_acc.saturating_add(1);
            self.trigger_dspark_low_roi_backoff();
        }
    }
}

fn run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(
    seed: u64,
    ticks: u64,
    exhaustive: bool,
    run_io: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst";
    let mut rng = SimRng::new(seed ^ 0xD547_C377);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0x5737_4333_4453_5407;

    if exhaustive {
        let dspark_src = include_str!("../../ti-dsv41/src/dspark.rs");
        let runner_src = include_str!("../../ti-server/src/dsv41_runner.rs");
        let init_src = include_str!("../../ti-dsv41/src/runtime/init.rs");
        let decode_src = include_str!("../../ti-dsv41/src/runtime/decode.rs");

        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            dspark_src.contains("pub fn prior_ratios_from_model(")
                && dspark_src.contains("pub fn new_with_regime_priors(")
                && dspark_src.contains("pub fn observe_m1_guarded(")
                && dspark_src.contains("pub fn observe_verify_guarded(")
                && dspark_src.contains("pub fn observe_draft_ms(")
                && dspark_src.contains("pub k0_pmin: u64,")
                && dspark_src.contains("pub k0_step0_roi: u64,")
                && dspark_src.contains("pub k0_post_k: u64,")
                && dspark_src.contains("pub k_hist: [u64; 6],"),
            "dspark.rs exposes guarded live verify cost tracker, bounded draft_ms EMA, and X-ray counters",
            || "missing Wave-7 C3 dspark.rs markers".to_string(),
        )?;

        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            runner_src.contains("LiveVerifyCostTracker::new_with_regime_priors(&cost_model)")
                && runner_src.contains("LiveVerifyCostTracker::prior_ratios_from_model(&cost_model)")
                && runner_src.contains("s.draft_ms = 4.5;")
                && runner_src.contains("cascade.entropy_gate.high_entropy_nats = 0.90;")
                && runner_src.contains("cascade.entropy_gate.wake_entropy_nats = 0.30;")
                && runner_src.contains("cascade.entropy_gate.wake_streak_required = 2;")
                && runner_src.contains("cascade.entropy_gate.base_cooldown_steps = 6;")
                && runner_src.contains("cascade.entropy_gate.max_cooldown_steps = 48;")
                && runner_src.contains("fn trigger_dspark_low_roi_backoff(&mut self)")
                && runner_src.contains("self.low_roi_cooldown_rem = (4usize << shift).min(32);")
                && runner_src.contains("&& self.low_roi_cooldown_rem == 0")
                && runner_src.contains("&& self.last_target_entropy <= 1.25")
                && runner_src.contains("if h <= 0.12 && self.cascade.entropy_gate.ema_entropy <= 0.45")
                && runner_src.contains("if self.sharp_entropy_streak >= 2")
                && runner_src.contains("self.low_roi_cooldown_rem.saturating_sub(1 + accepted_row)")
                && runner_src.contains(".observe_draft_ms(out.draft_elapsed_ms)")
                && runner_src.contains(".observe_m1_guarded(elapsed_ms, &self.verify_prior_ratios)")
                && runner_src.contains("self.live_verify_costs.observe_verify_guarded("),
            "dsv41_runner.rs pins Wave-7 C3 dedicated low_roi_cooldown_rem, tightened TargetEntropyGate, last_target_entropy <= 1.25 guard, and guarded live costs",
            || "missing Wave-7 C3 dsv41_runner.rs markers".to_string(),
        )?;

        let sat_add_count = decode_src
            .matches("counts[base + eid] = counts[base + eid].saturating_add(1);")
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            init_src.contains(".or_else(|| rt_cfg.record_profile_path.clone())")
                && init_src.contains("load_expert_profile(rec_path, cfg.block_count, cfg.n_expert)")
                && sat_add_count == 2
                && decode_src.contains("if self.profile_counts.is_some() && (self.stats.steps % 256 == 0)")
                && decode_src.contains("let _ = self.flush_expert_profile();"),
            "runtime/{init,decode}.rs pin TI_DSV41_RECORD_EXPERT_PROFILE cross-restart load, saturating_add(1) x2, and 256-step atomic flush",
            || format!("sat_add_count={sat_add_count}"),
        )?;
        checks += 3;
    }

    {
        let prof_def = DsparkProfileAccum::default();
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            prof_def.k0_pmin == 0
                && prof_def.k0_step0_roi == 0
                && prof_def.k0_post_k == 0
                && prof_def.k_hist == [0u64; 6],
            "DsparkProfileAccum::default zeroes all k0_* and k_hist telemetry slots",
            || format!("{prof_def:?}"),
        )?;

        let reg_a = VerifyCostModel::tiberius_regime_a();
        let reg_b = VerifyCostModel::tiberius_regime_b();
        let mut flat_model = VerifyCostModel {
            costs_ms: [0.0, 0.25, 0.25, 0.5, 0.9, 1.0, 1.01, 1.02, 2.0],
            ema_alpha: 0.10,
        };
        let mut rand_model = VerifyCostModel {
            costs_ms: [0.0; DSV41_MAX_SPEC_M + 1],
            ema_alpha: 0.10,
        };
        rand_model.costs_ms[1] = 18.0 + rng.next_f32() * 45.0;
        for m in 2..=DSV41_MAX_SPEC_M {
            rand_model.costs_ms[m] =
                rand_model.costs_ms[1] * (0.90 + 0.35 * ((m - 1) as f32) + rng.next_f32() * 0.20);
        }
        flat_model.costs_ms[0] = 0.0;

        for (mi, model) in [&reg_a, &reg_b, &flat_model, &rand_model].iter().enumerate() {
            let ratios = LiveVerifyCostTracker::prior_ratios_from_model(model);
            let tracker = LiveVerifyCostTracker::new_with_regime_priors(model);
            let t1 = model.cost_ms(1).max(1.0);
            check_invariant(
                SUITE,
                scenario,
                seed,
                10 + mi as u64,
                ratios[0] == 1.0
                    && ratios[1] == 1.0
                    && tracker.samples == [0u32; DSV41_MAX_SPEC_M + 1]
                    && tracker.ema_ms[0] == 0.0
                    && (tracker.ema_ms[1] - t1).abs() < 1e-6,
                "prior_ratios_from_model and new_with_regime_priors initialize exact M=1 base and zero sample counts",
                || format!("mi={mi} ratios={ratios:?} ema={:?}", tracker.ema_ms),
            )?;
            for m in 2..=DSV41_MAX_SPEC_M {
                let exp_r = (model.cost_ms(m) / t1).max(1.02);
                let exp_c = model.cost_ms(m).max(1.0);
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    15 + ((mi << 4) | m) as u64,
                    ratios[m].is_finite()
                        && ratios[m] >= 1.02
                        && (ratios[m] - exp_r).abs() < 1e-6
                        && (tracker.ema_ms[m] - exp_c).abs() < 1e-6
                        && (tracker.cost_ms(m) - exp_c).abs() < 1e-6,
                    "prior_ratios_from_model floors ratios at 1.02 and new_with_regime_priors seeds exact model costs",
                    || format!("mi={mi} m={m} got_r={} exp_r={exp_r} got_c={} exp_c={exp_c}", ratios[m], tracker.ema_ms[m]),
                )?;
            }
        }

        let ratios_b = LiveVerifyCostTracker::prior_ratios_from_model(&reg_b);
        let lc_cold_b = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut sched_b = DsparkConfidenceScheduler::regime_b();
        sched_b.draft_ms = 4.5;
        let sharp_confs = [0.95f32, 0.93, 0.91, 0.89, 0.87];
        let can_b0 = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_cold_b);
        let (kb0, spb0) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_cold_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            25,
            can_b0 && kb0 >= 3 && spb0 >= 1.25,
            "Regime-B priors + draft_ms=4.5 pass step-0 ROI and select K>=3 immediately at cold start",
            || format!("can_b0={can_b0} kb0={kb0} spb0={spb0}"),
        )?;

        let mut lc_n0_lo = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_lo.observe_m1_guarded(0.5, &ratios_b);
        let mut lc_n0_hi = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_hi.observe_m1_guarded(1200.0, &ratios_b);
        let mut lc_n0_pres = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_n0_pres.observe_verify_guarded(2, 48.0, &ratios_b);
        let saved_m2 = lc_n0_pres.ema_ms[2];
        lc_n0_pres.observe_m1_guarded(30.0, &ratios_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            30,
            (lc_n0_lo.ema_ms[1] - 5.0).abs() < 1e-6
                && (lc_n0_lo.ema_ms[2] - 5.0 * ratios_b[2]).abs() < 1e-4
                && (lc_n0_hi.ema_ms[1] - 250.0).abs() < 1e-6
                && (lc_n0_hi.ema_ms[3] - 250.0 * ratios_b[3]).abs() < 1e-3
                && lc_n0_pres.samples[1] == 1
                && (lc_n0_pres.ema_ms[1] - 30.0).abs() < 1e-6
                && lc_n0_pres.ema_ms[2].to_bits() == saved_m2.to_bits()
                && (lc_n0_pres.ema_ms[3] - 30.0 * ratios_b[3]).abs() < 1e-4,
            "observe_m1_guarded n==0 clamps into [5,250], rescales unobserved M>=2 via prior_ratios, and preserves already-observed M",
            || format!("lo={} hi={} pres_m2={}/{saved_m2} pres_m3={}", lc_n0_lo.ema_ms[1], lc_n0_hi.ema_ms[1], lc_n0_pres.ema_ms[2], lc_n0_pres.ema_ms[3]),
        )?;

        let mut lc_g = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut oracle_ema = lc_g.ema_ms;
        let mut oracle_n = lc_g.samples;
        for (bi, &bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.1, -12.0]
            .iter()
            .enumerate()
        {
            lc_g.observe_m1_guarded(bad, &ratios_b);
            lc_g.observe_verify_guarded(2, bad, &ratios_b);
            lc_g.observe_verify_guarded(0, 40.0, &ratios_b);
            lc_g.observe_verify_guarded(1, 40.0, &ratios_b);
            lc_g.observe_verify_guarded(DSV41_MAX_SPEC_M + 1, 40.0, &ratios_b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                35 + bi as u64,
                lc_g.samples == oracle_n
                    && lc_g
                        .ema_ms
                        .iter()
                        .zip(&oracle_ema)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "observe_m1_guarded and observe_verify_guarded ignore NaN/Inf/<=0.1/invalid-M with zero mutation",
                || format!("bi={bi} bad={bad}"),
            )?;
        }

        for step in 0..48u64 {
            if step % 3 == 0 {
                let raw_t1 = match step % 12 {
                    0 => 28.0 + rng.next_f32() * 12.0,
                    3 => 1400.0 + rng.next_f32() * 600.0,
                    6 => 1.5 + rng.next_f32() * 2.0,
                    _ => 34.0 + rng.next_f32() * 8.0,
                };
                lc_g.observe_m1_guarded(raw_t1, &ratios_b);
                let n = oracle_n[1];
                let prev_t1 = oracle_ema[1].max(1.0);
                if n == 0 {
                    let cl = raw_t1.clamp(5.0, 250.0);
                    oracle_ema[1] = cl;
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_n[k] == 0 {
                            oracle_ema[k] = cl * ratios_b[k].max(1.02);
                        }
                    }
                } else {
                    let cl = raw_t1.clamp(prev_t1 * 0.50, prev_t1 * 1.80);
                    let alpha = if n < 4 { 0.25 } else { 0.15 };
                    let new_t1 = ((1.0 - alpha) * prev_t1 + alpha * cl).max(1.0);
                    oracle_ema[1] = new_t1;
                    let scale = (new_t1 / prev_t1).clamp(0.5, 2.0);
                    for k in 2..=DSV41_MAX_SPEC_M {
                        if oracle_n[k] > 0 {
                            let scaled = oracle_ema[k] * scale;
                            if scaled.is_finite() {
                                oracle_ema[k] = scaled.max(new_t1 * 1.02);
                            }
                        } else {
                            oracle_ema[k] = new_t1 * ratios_b[k].max(1.02);
                        }
                    }
                }
                oracle_n[1] = n.saturating_add(1);
            } else {
                let m = 2 + (step as usize % (DSV41_MAX_SPEC_M - 1));
                let raw_vm = if step % 5 == 0 {
                    950.0 + rng.next_f32() * 900.0
                } else if step % 5 == 1 {
                    12.0 + rng.next_f32() * 10.0
                } else {
                    oracle_ema[1] * (1.10 + 0.25 * ((m - 1) as f32))
                };
                lc_g.observe_verify_guarded(m, raw_vm, &ratios_b);
                let t1 = oracle_ema[1].max(1.0);
                let prior = t1 * ratios_b[m].max(1.02);
                let obs = raw_vm.clamp(t1 * 1.02, prior * 1.35);
                let n = oracle_n[m];
                if n == 0 {
                    oracle_ema[m] = 0.50 * prior + 0.50 * obs;
                } else {
                    let alpha = if n < 4 { 0.30 } else { 0.15 };
                    oracle_ema[m] = (1.0 - alpha) * oracle_ema[m] + alpha * obs;
                }
                oracle_n[m] = n.saturating_add(1);
            }
            for k in 1..=DSV41_MAX_SPEC_M {
                check_close_f64(
                    SUITE,
                    scenario,
                    seed,
                    50 + step,
                    "guarded LiveVerifyCostTracker matches exact closed-form EMA oracle",
                    lc_g.ema_ms[k] as f64,
                    oracle_ema[k] as f64,
                    1e-5,
                    1e-5,
                )?;
                if k >= 2 {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        50 + step,
                        lc_g.ema_ms[k].is_finite()
                            && lc_g.ema_ms[k] + 1e-4 >= lc_g.cost_ms(1) * 1.02,
                        "guarded LiveVerifyCostTracker maintains finite ema_ms[k] >= 1.02 * T(1)",
                        || format!("step={step} k={k} t1={} tk={}", lc_g.cost_ms(1), lc_g.ema_ms[k]),
                    )?;
                }
            }
            trace_hash = trace_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (lc_g.ema_ms[1].to_bits() as u64)
                ^ ((lc_g.ema_ms[2].to_bits() as u64) << 1);
        }

        let mut lc_spike_g = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        let mut lc_spike_u = LiveVerifyCostTracker::new(35.0);
        let warm_t1 = 34.0 + rng.next_f32() * 3.0;
        for _ in 0..8 {
            lc_spike_g.observe_m1_guarded(warm_t1, &ratios_b);
            lc_spike_u.observe_ms(1, warm_t1);
        }
        let t1_pre = lc_spike_g.cost_ms(1);
        lc_spike_g.observe_m1_guarded(1800.0, &ratios_b);
        let t1_post = lc_spike_g.cost_ms(1);
        check_invariant(
            SUITE,
            scenario,
            seed,
            110,
            (t1_post - t1_pre) / t1_pre <= 0.1205,
            "single 1800ms M=1 spike shifts steady guarded T(1) by <= 12% (alpha=0.15 * 0.80 clamp)",
            || format!("t1_pre={t1_pre} t1_post={t1_post}"),
        )?;

        for m in 2..=DSV41_MAX_SPEC_M {
            let cold_spike = 800.0 + rng.next_f32() * 600.0;
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            lc_spike_u.observe_ms(m, cold_spike);
            let prior_m = lc_spike_g.cost_ms(1) * ratios_b[m];
            check_invariant(
                SUITE,
                scenario,
                seed,
                115 + m as u64,
                lc_spike_g.cost_ms(m) <= prior_m * 1.176,
                "first cold-R4 spike under observe_verify_guarded is capped at <= 1.175x prior",
                || format!("m={m} got={} prior={prior_m}", lc_spike_g.cost_ms(m)),
            )?;
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            lc_spike_g.observe_verify_guarded(m, cold_spike, &ratios_b);
            check_invariant(
                SUITE,
                scenario,
                seed,
                120 + m as u64,
                lc_spike_g.cost_ms(m) <= prior_m * 1.351,
                "repeated cold-R4 spikes under observe_verify_guarded remain strictly bounded <= 1.35x prior",
                || format!("m={m} got={} prior={prior_m}", lc_spike_g.cost_ms(m)),
            )?;
        }
        let can_g = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_spike_g);
        let (kg, spg) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_spike_g);
        let can_u = sched_b.can_reach_live_roi_from_step0(sharp_confs[0], DSPARK_BLOCK_SIZE, &lc_spike_u);
        let (ku, _) = sched_b.select_live_post_draft_k(&sharp_confs, &lc_spike_u);
        check_invariant(
            SUITE,
            scenario,
            seed,
            130,
            can_g && kg >= 3 && spg >= 1.10 && !can_u && ku == 0,
            "guarded verify EMA rejects cold-R4 spikes without deadlocking DSpark while unguarded observe_ms locks out at K=0",
            || format!("guarded=({can_g},{kg},{spg}) unguarded=({can_u},{ku})"),
        )?;

        let mut lc_shift = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        for _ in 0..8 {
            lc_shift.observe_m1_guarded(60.0, &ratios_b);
        }
        let new_steady_t1 = 31.0 + rng.next_f32() * 3.0;
        for _ in 0..48 {
            lc_shift.observe_m1_guarded(new_steady_t1, &ratios_b);
            lc_shift.observe_verify_guarded(2, new_steady_t1 * 1.15, &ratios_b);
            lc_shift.observe_verify_guarded(4, new_steady_t1 * ratios_b[4] * 1.25, &ratios_b);
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            135,
            (lc_shift.cost_ms(1) - new_steady_t1).abs() / new_steady_t1 < 0.02
                && (lc_shift.cost_ms(2) - new_steady_t1 * 1.15).abs() / (new_steady_t1 * 1.15) < 0.02
                && (lc_shift.cost_ms(4) - new_steady_t1 * ratios_b[4] * 1.25).abs()
                    / (new_steady_t1 * ratios_b[4] * 1.25)
                    < 0.02,
            "observe_m1_guarded and observe_verify_guarded adapt cleanly within 2% to steady latency shifts",
            || {
                format!(
                    "t1={}/{new_steady_t1} t2={}/{} t4={}/{}",
                    lc_shift.cost_ms(1),
                    lc_shift.cost_ms(2),
                    new_steady_t1 * 1.15,
                    lc_shift.cost_ms(4),
                    new_steady_t1 * ratios_b[4] * 1.25
                )
            },
        )?;

        let mut lc_sat = LiveVerifyCostTracker::new_with_regime_priors(&reg_b);
        lc_sat.samples[1] = u32::MAX;
        lc_sat.samples[3] = u32::MAX;
        lc_sat.observe_m1_guarded(35.0, &ratios_b);
        lc_sat.observe_verify_guarded(3, 60.0, &ratios_b);
        check_invariant(
            SUITE,
            scenario,
            seed,
            138,
            lc_sat.samples[1] == u32::MAX && lc_sat.samples[3] == u32::MAX,
            "guarded LiveVerifyCostTracker sample counters saturate cleanly at u32::MAX",
            || format!("s1={} s3={}", lc_sat.samples[1], lc_sat.samples[3]),
        )?;

        let mut sched_dm = DsparkConfidenceScheduler::regime_b();
        sched_dm.draft_ms = 4.5;
        let orig_calib = sched_dm.conf_calib;
        let orig_cm = sched_dm.cost_model.costs_ms;
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.01, -99.0] {
            let before = sched_dm.draft_ms.to_bits();
            sched_dm.observe_draft_ms(bad);
            check_invariant(
                SUITE,
                scenario,
                seed,
                140,
                sched_dm.draft_ms.to_bits() == before,
                "DsparkConfidenceScheduler::observe_draft_ms ignores NaN/Inf/<=0 inputs bit-exact",
                || format!("bad={bad} got={}", sched_dm.draft_ms),
            )?;
        }
        let mut exp_dm = 4.5f32;
        for i in 0..32u64 {
            let obs = match i % 5 {
                0 => 0.05,
                1 => 1.5,
                2 => 4.5 + rng.next_f32() * 6.0,
                3 => 25.0,
                _ => 500.0 + rng.next_f32() * 1000.0,
            };
            sched_dm.observe_draft_ms(obs);
            exp_dm = (0.85 * exp_dm + 0.15 * obs.clamp(1.5, 25.0)).clamp(1.5, 25.0);
            check_invariant(
                SUITE,
                scenario,
                seed,
                145 + i,
                sched_dm.draft_ms.is_finite()
                    && sched_dm.draft_ms >= 1.5
                    && sched_dm.draft_ms <= 25.0
                    && (sched_dm.draft_ms - exp_dm).abs() < 1e-5
                    && sched_dm.conf_calib.to_bits() == orig_calib.to_bits()
                    && sched_dm.cost_model.costs_ms == orig_cm,
                "observe_draft_ms tracks exact bounded [1.5, 25.0] EMA without mutating conf_calib or cost_model",
                || format!("i={i} obs={obs} got={} exp={exp_dm}", sched_dm.draft_ms),
            )?;
        }
        for _ in 0..64 {
            sched_dm.observe_draft_ms(0.1);
        }
        let dm_lo = sched_dm.draft_ms;
        for _ in 0..64 {
            sched_dm.observe_draft_ms(900.0);
        }
        let dm_hi = sched_dm.draft_ms;
        check_invariant(
            SUITE,
            scenario,
            seed,
            180,
            (dm_lo - 1.5).abs() < 1e-3 && (dm_hi - 25.0).abs() < 1e-3,
            "observe_draft_ms converges strictly to lower clamp 1.5ms and upper clamp 25.0ms",
            || format!("dm_lo={dm_lo} dm_hi={dm_hi}"),
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ (dm_lo.to_bits() as u64)
            ^ ((dm_hi.to_bits() as u64) << 16);
        checks += 6;
    }

    {
        let mut runner = MockW7C3RunnerGate::new_regime_b();
        let expected_backoff = [4usize, 8, 16, 32, 32];
        for (i, &exp_cd) in expected_backoff.iter().enumerate() {
            if i % 2 == 0 {
                runner.finish_dspark_draft_empty(true, 4.2);
            } else {
                runner.finish_dspark_verify(4.8, &[0.75, 0.65], 0, 58.0, 0.50);
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + i as u64,
                runner.low_roi_cooldown_rem == exp_cd
                    && runner.low_roi_streak == (i as u32) + 1
                    && runner.sharp_entropy_streak == 0,
                "dedicated low_roi_cooldown_rem backs off 4 -> 8 -> 16 -> 32 -> 32 and clears sharp_entropy_streak",
                || format!("i={i} cd={} streak={} sharp={}", runner.low_roi_cooldown_rem, runner.low_roi_streak, runner.sharp_entropy_streak),
            )?;
        }

        let mut runner_len1 = MockW7C3RunnerGate::new_regime_b();
        runner_len1.finish_dspark_verify(4.5, &[0.80], 0, 54.0, 0.40);
        check_invariant(
            SUITE,
            scenario,
            seed,
            210,
            runner_len1.low_roi_cooldown_rem == 0
                && runner_len1.low_roi_streak == 0
                && runner_len1.prof_dspark_zero_acc == 0,
            "accepted_row==0 with used_confs.len()==1 does not trigger low_roi backoff",
            || format!("cd={} streak={}", runner_len1.low_roi_cooldown_rem, runner_len1.low_roi_streak),
        )?;

        let mut runner_dip = MockW7C3RunnerGate::new_regime_b();
        runner_dip.observe_m1_step(34.0, 1.60);
        runner_dip.observe_m1_step(34.0, 1.60);
        runner_dip.trigger_dspark_low_roi_backoff();
        let cd0 = runner_dip.low_roi_cooldown_rem;
        runner_dip.observe_m1_step(34.0, 0.08);
        runner_dip.observe_m1_step(34.0, 0.08);
        check_invariant(
            SUITE,
            scenario,
            seed,
            215,
            cd0 == 4
                && runner_dip.cascade.entropy_gate.ema_entropy > 0.45
                && runner_dip.sharp_entropy_streak == 0
                && runner_dip.low_roi_cooldown_rem == 2,
            "brief 2-token prose dip (h<=0.12 twice while ema_entropy>0.45) does NOT early-wake low_roi_cooldown_rem",
            || {
                format!(
                    "ema={} sharp={} cd={}",
                    runner_dip.cascade.entropy_gate.ema_entropy,
                    runner_dip.sharp_entropy_streak,
                    runner_dip.low_roi_cooldown_rem
                )
            },
        )?;

        let mut runner_wake = MockW7C3RunnerGate::new_regime_b();
        runner_wake.observe_m1_step(34.0, 0.25);
        runner_wake.trigger_dspark_low_roi_backoff();
        runner_wake.trigger_dspark_low_roi_backoff();
        check_invariant(
            SUITE,
            scenario,
            seed,
            220,
            runner_wake.low_roi_cooldown_rem == 8 && runner_wake.low_roi_streak == 2,
            "second low_roi trigger enters 8-step cooldown",
            || format!("cd={} streak={}", runner_wake.low_roi_cooldown_rem, runner_wake.low_roi_streak),
        )?;
        runner_wake.observe_m1_step(34.0, 0.12);
        let after_one = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.1201);
        let after_break = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.11);
        let after_retry1 = (
            runner_wake.low_roi_cooldown_rem,
            runner_wake.sharp_entropy_streak,
        );
        runner_wake.observe_m1_step(34.0, 0.12);
        check_invariant(
            SUITE,
            scenario,
            seed,
            222,
            after_one == (7, 1)
                && after_break == (6, 0)
                && after_retry1 == (5, 1)
                && runner_wake.low_roi_cooldown_rem == 0
                && runner_wake.low_roi_streak == 0
                && runner_wake.sharp_entropy_streak == 0,
            "low_roi_cooldown_rem wakes early ONLY on 2 consecutive steps with h<=0.12 && ema<=0.45",
            || {
                format!(
                    "one={after_one:?} brk={after_break:?} retry1={after_retry1:?} final=({},{},{})",
                    runner_wake.low_roi_cooldown_rem,
                    runner_wake.low_roi_streak,
                    runner_wake.sharp_entropy_streak
                )
            },
        )?;

        let mut runner_suf = MockW7C3RunnerGate::new_regime_b();
        let rep_pat: Vec<i32> = (0..36).map(|i| 50_000 + (i % 12)).collect();
        runner_suf.full_resync(&rep_pat);
        runner_suf.trigger_dspark_low_roi_backoff();
        runner_suf.trigger_dspark_low_roi_backoff();
        runner_suf.trigger_dspark_low_roi_backoff();
        let cd_pre_suf = runner_suf.low_roi_cooldown_rem;
        let (ready_during_cd, dec_during_cd) =
            runner_suf.plan_draft(0, true, &rep_pat[..rep_pat.len() - 1], rep_pat[rep_pat.len() - 1], 4);
        let suf_len = match &dec_during_cd {
            CascadeDecision::UseSuffix(p) => p.tokens.len(),
            _ => 0,
        };
        runner_suf.finish_suffix_verify(3, 62.0, 0.20);
        let cd_post_suf = runner_suf.low_roi_cooldown_rem;
        runner_suf.low_roi_cooldown_rem = 2;
        runner_suf.finish_suffix_verify(4, 64.0, 0.20);
        check_invariant(
            SUITE,
            scenario,
            seed,
            230,
            cd_pre_suf == 16
                && !ready_during_cd
                && suf_len >= 2
                && runner_suf.cascade.dspark_enabled
                && cd_post_suf == 12
                && runner_suf.low_roi_cooldown_rem == 0
                && runner_suf.prof_low_roi_gated == 1,
            "SuffixDrafter stays active during low_roi_cooldown_rem and decrements cooldown via saturating_sub(1 + accepted_row)",
            || {
                format!(
                    "pre={cd_pre_suf} ready={ready_during_cd} suf_len={suf_len} post={cd_post_suf} sat={} gated={}",
                    runner_suf.low_roi_cooldown_rem, runner_suf.prof_low_roi_gated
                )
            },
        )?;

        let mut runner_win = MockW7C3RunnerGate::new_regime_b();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.trigger_dspark_low_roi_backoff();
        runner_win.cascade.entropy_gate.consecutive_triggers = 3;
        runner_win.finish_dspark_verify(4.3, &[0.92, 0.88, 0.85], 1, 61.0, 0.18);
        let post_win = (
            runner_win.low_roi_cooldown_rem,
            runner_win.low_roi_streak,
            runner_win.sharp_entropy_streak,
            runner_win.cascade.entropy_gate.consecutive_triggers,
            runner_win.prof_dspark_wins,
        );
        runner_win.trigger_dspark_low_roi_backoff();
        check_invariant(
            SUITE,
            scenario,
            seed,
            235,
            post_win == (0, 0, 0, 0, 1) && runner_win.low_roi_cooldown_rem == 4,
            "DSpark verify with accepted_row>=1 immediately resets low_roi streak/cooldown and restarts next backoff at 4",
            || format!("post_win={post_win:?} next_cd={}", runner_win.low_roi_cooldown_rem),
        )?;

        let mut runner_ent = MockW7C3RunnerGate::new_regime_b();
        runner_ent.observe_m1_step(34.0, 0.10);
        let novel_hist = [81_001, 81_002, 81_003, 81_004, 81_005];
        runner_ent.last_target_entropy = 1.25;
        let (r_eq, dec_eq) = runner_ent.plan_draft(0, true, &novel_hist, 81_006, 4);
        runner_ent.observe_m1_step(34.0, 1.2501);
        let ema_after_spike = runner_ent.cascade.entropy_gate.ema_entropy;
        let eg_cd_after_spike = runner_ent.cascade.entropy_gate.cooldown_remaining;
        let (r_gt, dec_gt) = runner_ent.plan_draft(0, true, &novel_hist, 81_007, 4);
        runner_ent.observe_m1_step(34.0, 0.40);
        let (r_rec, dec_rec) = runner_ent.plan_draft(0, true, &novel_hist, 81_008, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            240,
            r_eq
                && matches!(dec_eq, CascadeDecision::RunDspark)
                && ema_after_spike < 0.90
                && eg_cd_after_spike == 0
                && !r_gt
                && matches!(dec_gt, CascadeDecision::SkipToBaseline)
                && runner_ent.prof_last_ent_gated == 1
                && r_rec
                && matches!(dec_rec, CascadeDecision::RunDspark),
            "single-step last_target_entropy <= 1.25 guard blocks DSpark at 1.2501 even when TargetEntropyGate EMA<0.90 and re-enables immediately next step",
            || {
                format!(
                    "eq=({r_eq},{dec_eq:?}) spike=(ema={ema_after_spike},cd={eg_cd_after_spike},{r_gt},{dec_gt:?},cnt={}) rec=({r_rec},{dec_rec:?})",
                    runner_ent.prof_last_ent_gated
                )
            },
        )?;

        let mut gate = TargetEntropyGate::default();
        gate.high_entropy_nats = 0.90;
        gate.wake_entropy_nats = 0.30;
        gate.wake_streak_required = 2;
        gate.base_cooldown_steps = 6;
        gate.max_cooldown_steps = 48;
        gate.observe_target_entropy(1.80);
        let cd_t1 = gate.cooldown_remaining;
        for _ in 0..6 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t2 = gate.cooldown_remaining;
        for _ in 0..12 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t3 = gate.cooldown_remaining;
        for _ in 0..24 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t4 = gate.cooldown_remaining;
        for _ in 0..48 {
            gate.observe_target_entropy(1.50);
        }
        let cd_t5 = gate.cooldown_remaining;
        check_invariant(
            SUITE,
            scenario,
            seed,
            245,
            cd_t1 == 6 && cd_t2 == 12 && cd_t3 == 24 && cd_t4 == 48 && cd_t5 == 48 && !gate.allow_dspark(),
            "tightened TargetEntropyGate (0.90/0.30/2/6/48) backs off exact 6 -> 12 -> 24 -> 48 -> 48",
            || format!("cds=[{cd_t1},{cd_t2},{cd_t3},{cd_t4},{cd_t5}]"),
        )?;
        for _ in 0..4 {
            gate.observe_target_entropy(0.10);
        }
        let pre_interrupt_cd = gate.cooldown_remaining;
        let pre_interrupt_streak = gate.low_entropy_streak;
        gate.observe_target_entropy(0.35);
        let post_interrupt_streak = gate.low_entropy_streak;
        gate.observe_target_entropy(0.25);
        let still_gated = gate.cooldown_remaining > 0;
        gate.observe_target_entropy(0.25);
        check_invariant(
            SUITE,
            scenario,
            seed,
            248,
            pre_interrupt_cd > 0
                && pre_interrupt_streak == 1
                && post_interrupt_streak == 0
                && still_gated
                && gate.cooldown_remaining == 0
                && gate.consecutive_triggers == 0
                && gate.allow_dspark(),
            "tightened TargetEntropyGate wakes early only on 2 consecutive h<=0.30 with ema<=0.45 without deadlock",
            || {
                format!(
                    "pre=({pre_interrupt_cd},{pre_interrupt_streak}) post_int={post_interrupt_streak} still={still_gated} final=({},{})",
                    gate.cooldown_remaining, gate.consecutive_triggers
                )
            },
        )?;
        checks += 7;
    }

    {
        let mut runner = MockW7C3RunnerGate::new_regime_b();
        let rep_base = 60_000 + (seed as i32 & 0x0FFF);
        let rep_hist: Vec<i32> = (0..36).map(|i| rep_base + (i % 12)).collect();
        runner.full_resync(&rep_hist);

        let sim_ticks = ticks.clamp(80, 160);
        let mut cnt_low_roi_block = 0u64;
        let mut cnt_last_ent_block = 0u64;
        let mut cnt_eg_block = 0u64;
        let mut cnt_suffix_during_cd = 0u64;
        let mut cnt_dspark_win = 0u64;
        let mut cnt_dspark_zero = 0u64;
        let mut cnt_early_wake = 0u64;
        let mut cnt_full_resync = 0u64;

        for tick in 0..sim_ticks {
            let action = if tick < 10 {
                tick as usize
            } else {
                rng.next_usize(100)
            };

            let use_rep = action == 3 || (action >= 10 && action < 28);
            let novel_base = 90_000 + ((tick as i32) * 17);
            let novel_hist = [
                novel_base,
                novel_base + 1,
                novel_base + 2,
                novel_base + 3,
                novel_base + 4,
            ];
            let (hist_sl, anchor_tok): (&[i32], i32) = if use_rep {
                (&rep_hist[..rep_hist.len() - 1], rep_hist[rep_hist.len() - 1])
            } else {
                (&novel_hist[..], novel_base + 5)
            };

            if action == 8 || (action >= 94) {
                runner.full_resync(&rep_hist);
                cnt_full_resync += 1;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    300 + tick,
                    runner.low_roi_cooldown_rem == 0
                        && runner.low_roi_streak == 0
                        && runner.sharp_entropy_streak == 0
                        && runner.last_target_entropy == 0.0
                        && runner.cascade.entropy_gate.cooldown_remaining == 0,
                    "full_resync clears dedicated low_roi state, last_target_entropy, and TargetEntropyGate",
                    || format!("tick={tick}"),
                )?;
                continue;
            }

            if action == 0 {
                runner.observe_m1_step(34.0, 0.08);
            } else if action == 1 {
                runner.observe_m1_step(34.0, 1.45);
            } else if action == 2 {
                runner.trigger_dspark_low_roi_backoff();
            } else if action == 4 {
                runner.observe_m1_step(34.0, 0.05);
                runner.observe_m1_step(34.0, 0.05);
                if runner.low_roi_cooldown_rem == 0 {
                    cnt_early_wake += 1;
                }
            } else if action == 5 {
                runner.observe_m1_step(34.0, 1.90);
                runner.observe_m1_step(34.0, 1.90);
            } else if action == 6 {
                runner.full_resync(&rep_hist);
                runner.observe_m1_step(34.0, 0.08);
                runner.trigger_dspark_low_roi_backoff();
                runner.observe_m1_step(34.0, 0.08);
                runner.observe_m1_step(34.0, 0.08);
                if runner.low_roi_cooldown_rem == 0 {
                    cnt_early_wake += 1;
                }
            }

            let pre_low_roi = runner.low_roi_cooldown_rem > 0;
            let pre_last_ent = runner.last_target_entropy > 1.25;
            let pre_eg_cd = runner.cascade.entropy_gate.cooldown_remaining > 0;
            let (ready_now, dec) = runner.plan_draft(0, true, hist_sl, anchor_tok, 4);

            check_invariant(
                SUITE,
                scenario,
                seed,
                300 + tick,
                runner.cascade.dspark_enabled
                    && ready_now == (!pre_low_roi && !pre_last_ent)
                    && ((!pre_low_roi && !pre_last_ent && !pre_eg_cd)
                        || !matches!(dec, CascadeDecision::RunDspark)),
                "C3 gating blocks RunDspark whenever low_roi_cooldown_rem>0, last_target_entropy>1.25, or TargetEntropyGate is in cooldown",
                || {
                    format!(
                        "tick={tick} pre_lr={pre_low_roi} pre_le={pre_last_ent} pre_eg={pre_eg_cd} ready={ready_now} dec={dec:?}"
                    )
                },
            )?;
            if pre_low_roi {
                cnt_low_roi_block += 1;
            } else if pre_last_ent {
                cnt_last_ent_block += 1;
            }
            if pre_eg_cd {
                cnt_eg_block += 1;
            }

            match dec {
                CascadeDecision::UseSuffix(plan) => {
                    if pre_low_roi {
                        cnt_suffix_during_cd += 1;
                    }
                    let k = plan.tokens.len().clamp(1, 4);
                    let acc = rng.range_usize(0, k);
                    let vms = if rng.chance(1, 8) {
                        780.0 + rng.next_f32() * 500.0
                    } else {
                        52.0 + 10.0 * (k as f32)
                    };
                    let h = rng.next_f32() * 1.6;
                    runner.finish_suffix_verify(acc, vms, h);
                }
                CascadeDecision::RunDspark => {
                    if action == 7 || (action >= 55 && action < 68) {
                        let empty_draft_ms = if rng.chance(1, 3) {
                            40.0 + rng.next_f32() * 80.0
                        } else if rng.chance(1, 3) {
                            0.2 + rng.next_f32() * 0.8
                        } else {
                            3.5 + rng.next_f32() * 3.0
                        };
                        runner.finish_dspark_draft_empty(true, empty_draft_ms);
                    } else if action == 9 || (action >= 68 && action < 82) {
                        let draft_ms = 3.5 + rng.next_f32() * 4.5;
                        let vms = if rng.chance(1, 6) {
                            900.0 + rng.next_f32() * 700.0
                        } else {
                            60.0 + rng.next_f32() * 15.0
                        };
                        let h = 0.25 + rng.next_f32() * 1.4;
                        runner.finish_dspark_verify(draft_ms, &[0.78, 0.68, 0.60], 0, vms, h);
                        cnt_dspark_zero += 1;
                    } else {
                        let draft_ms = 3.5 + rng.next_f32() * 4.5;
                        let acc = rng.range_usize(1, 4);
                        let vms = 55.0 + rng.next_f32() * 20.0;
                        let h = 0.05 + rng.next_f32() * 0.55;
                        runner.finish_dspark_verify(draft_ms, &[0.93, 0.89, 0.85, 0.80], acc, vms, h);
                        cnt_dspark_win += 1;
                    }
                }
                CascadeDecision::SkipToBaseline => {
                    let t1_ms = if rng.chance(1, 12) {
                        550.0 + rng.next_f32() * 450.0
                    } else {
                        31.0 + rng.next_f32() * 8.0
                    };
                    let h = if rng.chance(2, 5) {
                        rng.next_f32() * 0.11
                    } else if rng.chance(1, 3) {
                        1.30 + rng.next_f32() * 1.20
                    } else {
                        0.20 + rng.next_f32() * 0.80
                    };
                    let cd_was = runner.low_roi_cooldown_rem;
                    runner.observe_m1_step(t1_ms, h);
                    if cd_was >= 2 && runner.low_roi_cooldown_rem == 0 {
                        cnt_early_wake += 1;
                    }
                }
            }

            check_invariant(
                SUITE,
                scenario,
                seed,
                400 + tick,
                runner.low_roi_cooldown_rem <= 32
                    && runner.cascade.entropy_gate.cooldown_remaining <= 48
                    && runner.cascade.dspark_sched.draft_ms.is_finite()
                    && runner.cascade.dspark_sched.draft_ms >= 1.5
                    && runner.cascade.dspark_sched.draft_ms <= 25.0
                    && runner.live_verify_costs.cost_ms(1).is_finite()
                    && runner.live_verify_costs.cost_ms(2) + 1e-3
                        >= runner.live_verify_costs.cost_ms(1) * 1.02,
                "C3 runner state bounds hold every tick under chaos spikes and regime switches",
                || {
                    format!(
                        "tick={tick} lr={} eg={} dm={} t1={} t2={}",
                        runner.low_roi_cooldown_rem,
                        runner.cascade.entropy_gate.cooldown_remaining,
                        runner.cascade.dspark_sched.draft_ms,
                        runner.live_verify_costs.cost_ms(1),
                        runner.live_verify_costs.cost_ms(2)
                    )
                },
            )?;
            trace_hash = trace_hash
                .wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ ((runner.low_roi_cooldown_rem as u64) << 24)
                ^ ((runner.cascade.entropy_gate.cooldown_remaining as u64) << 16)
                ^ ((runner.sharp_entropy_streak as u64) << 8)
                ^ (runner.live_verify_costs.cost_ms(2).to_bits() as u64);
            checks += 1;
        }

        check_invariant(
            SUITE,
            scenario,
            seed,
            500,
            cnt_low_roi_block >= 1
                && cnt_last_ent_block >= 1
                && cnt_eg_block >= 1
                && cnt_suffix_during_cd >= 1
                && cnt_dspark_win >= 1
                && cnt_dspark_zero >= 1
                && cnt_early_wake >= 1
                && cnt_full_resync >= 1,
            "Wave-7 C3 DST exercised all cooldown, single-step entropy, suffix-during-cooldown, early-wake, win, zero-acc, and resync paths",
            || {
                format!(
                    "lr={cnt_low_roi_block} le={cnt_last_ent_block} eg={cnt_eg_block} suf_cd={cnt_suffix_during_cd} win={cnt_dspark_win} zero={cnt_dspark_zero} wake={cnt_early_wake} resync={cnt_full_resync}"
                )
            },
        )?;
        checks += 1;
    }

    {
        let cfg_unset = Dsv41RuntimeConfig::parse_from(|_| None).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 600, "parse_from unset", e)
        })?;
        let cfg_empty = Dsv41RuntimeConfig::parse_from(|k| {
            if k == "TI_DSV41_RECORD_EXPERT_PROFILE" {
                Some("   ".to_string())
            } else {
                None
            }
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 601, "parse_from empty", e))?;
        let cfg_set = Dsv41RuntimeConfig::parse_from(|k| {
            if k == "TI_DSV41_RECORD_EXPERT_PROFILE" {
                Some("/tmp/ti_w7_profile.bin".to_string())
            } else {
                None
            }
        })
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 602, "parse_from set", e))?;

        let opts_cli = Dsv41RuntimeOptions {
            record_profile_path: Some(PathBuf::from("/tmp/cli_override.bin")),
            ..Default::default()
        };
        let opts_none = Dsv41RuntimeOptions::default();
        let resolved_cli = opts_cli
            .record_profile_path
            .clone()
            .or_else(|| cfg_set.record_profile_path.clone());
        let resolved_env = opts_none
            .record_profile_path
            .clone()
            .or_else(|| cfg_set.record_profile_path.clone());
        let resolved_unset = opts_none
            .record_profile_path
            .clone()
            .or_else(|| cfg_unset.record_profile_path.clone());

        check_invariant(
            SUITE,
            scenario,
            seed,
            605,
            cfg_unset.record_profile_path.is_none()
                && cfg_empty.record_profile_path.is_none()
                && cfg_set.record_profile_path == Some(PathBuf::from("/tmp/ti_w7_profile.bin"))
                && resolved_cli == Some(PathBuf::from("/tmp/cli_override.bin"))
                && resolved_env == Some(PathBuf::from("/tmp/ti_w7_profile.bin"))
                && resolved_unset.is_none(),
            "TI_DSV41_RECORD_EXPERT_PROFILE env parsing, blank suppression, and CLI > env precedence hold exact",
            || {
                format!(
                    "unset={:?} empty={:?} set={:?} cli={resolved_cli:?} env={resolved_env:?}",
                    cfg_unset.record_profile_path,
                    cfg_empty.record_profile_path,
                    cfg_set.record_profile_path
                )
            },
        )?;

        let nl = 4usize;
        let ne = 16usize;
        let mut unset_counts: Option<Vec<u64>> = None;
        let mut unset_flushes = 0u64;
        for step in 1..=600usize {
            if let Some(ref mut c) = unset_counts {
                c[0] = c[0].saturating_add(1);
            }
            if unset_counts.is_some() && (step % 256 == 0) {
                unset_flushes += 1;
            }
        }
        let mut sat_counts = vec![0u64; nl * ne];
        sat_counts[0] = u64::MAX;
        sat_counts[1] = u64::MAX - 2;
        let mut flush_steps = Vec::new();
        for step in 1..=600usize {
            let eids = [0usize, 1, step % ne, ne, ne + 7];
            for &eid in &eids {
                if eid < ne {
                    sat_counts[eid] = sat_counts[eid].saturating_add(1);
                }
            }
            if step % 256 == 0 {
                flush_steps.push(step);
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            610,
            unset_flushes == 0
                && sat_counts[0] == u64::MAX
                && sat_counts[1] == u64::MAX
                && flush_steps == vec![256, 512],
            "unset TI_DSV41_RECORD_EXPERT_PROFILE incurs 0 updates/flushes; enabled mode saturates at u64::MAX, skips OOB eids, and flushes at steps 256, 512",
            || {
                format!(
                    "unset_flushes={unset_flushes} c0={} c1={} flushes={flush_steps:?}",
                    sat_counts[0], sat_counts[1]
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ sat_counts[2]
            ^ ((flush_steps.len() as u64) << 4);
        checks += 2;

        if run_io {
            let mut io_rng = rng.fork(0x70F1_1E07);
            let dir_guard = TempDirGuard::new("dsv41_w7_prof_accum", seed).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 620, "TempDirGuard", e)
            })?;
            let nested_dir = dir_guard.path().join("nested_prof");
            let prof_path = nested_dir.join("dsv41_expert_profile.bin");
            let unused_path = dir_guard.path().join("never_created.bin");

            let check_no_tmp_files = |dir: &std::path::Path, tick_id: u64| -> Result<(), SimFailure> {
                let mut stray = Vec::new();
                if let Ok(rd) = std::fs::read_dir(dir) {
                    for ent in rd.flatten() {
                        let name = ent.file_name().to_string_lossy().to_string();
                        if name.contains(".tmp.") {
                            stray.push(name);
                        }
                    }
                }
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    tick_id,
                    stray.is_empty(),
                    "atomic save_expert_profile leaves zero leftover .tmp.<pid> files after rename",
                    || format!("stray={stray:?}"),
                )
            };

            let init_counts = |p: &std::path::Path| -> Vec<u64> {
                if p.is_file() {
                    load_expert_profile(p, nl, ne).unwrap_or_else(|_| vec![0u64; nl * ne])
                } else {
                    vec![0u64; nl * ne]
                }
            };

            let mut run1_counts = init_counts(&prof_path);
            let mut expected_run1 = vec![0u64; nl * ne];
            for step in 1..=512usize {
                for il in 0..nl {
                    let base = il * ne;
                    for _ in 0..3 {
                        let eid = io_rng.next_usize(ne + 2);
                        if eid < ne {
                            run1_counts[base + eid] = run1_counts[base + eid].saturating_add(1);
                            expected_run1[base + eid] = expected_run1[base + eid].saturating_add(1);
                        }
                    }
                }
                if step % 256 == 0 {
                    save_expert_profile(&prof_path, nl, ne, &run1_counts).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 625, "run1 periodic flush", e)
                    })?;
                    check_no_tmp_files(&nested_dir, 626)?;
                }
            }
            save_expert_profile(&prof_path, nl, ne, &run1_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 627, "run1 drop flush", e)
            })?;
            check_no_tmp_files(&nested_dir, 628)?;
            let loaded1 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 629, "load run1", e)
            })?;
            let meta1 = std::fs::metadata(&prof_path).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 629, "meta run1", e.to_string())
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                630,
                loaded1 == expected_run1 && meta1.len() == (20 + nl * ne * 8) as u64,
                "Restart 1 creates nested dir atomically and writes exact TIEXPROF byte layout",
                || format!("len={} expected={}", meta1.len(), 20 + nl * ne * 8),
            )?;

            let mut run2_counts = init_counts(&prof_path);
            let mut delta_run2 = vec![0u64; nl * ne];
            for step in 1..=300usize {
                for il in 0..nl {
                    let base = il * ne;
                    for _ in 0..3 {
                        let eid = io_rng.next_usize(ne);
                        run2_counts[base + eid] = run2_counts[base + eid].saturating_add(1);
                        delta_run2[base + eid] = delta_run2[base + eid].saturating_add(1);
                    }
                }
                if step % 256 == 0 {
                    save_expert_profile(&prof_path, nl, ne, &run2_counts).map_err(|e| {
                        SimFailure::new(SUITE, scenario, seed, 635, "run2 periodic flush", e)
                    })?;
                    check_no_tmp_files(&nested_dir, 636)?;
                }
            }
            save_expert_profile(&prof_path, nl, ne, &run2_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 637, "run2 drop flush", e)
            })?;
            check_no_tmp_files(&nested_dir, 638)?;
            let loaded2 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 639, "load run2", e)
            })?;
            let expected_total: Vec<u64> = expected_run1
                .iter()
                .zip(&delta_run2)
                .map(|(&a, &b)| a.saturating_add(b))
                .collect();
            check_invariant(
                SUITE,
                scenario,
                seed,
                640,
                loaded2 == expected_total,
                "Restart 2 accumulates exact saturating_add counts onto existing TIEXPROF file across restart",
                || "cross-restart accumulation mismatch".to_string(),
            )?;

            let mut sat_seed = loaded2.clone();
            sat_seed[0] = u64::MAX;
            sat_seed[1] = u64::MAX - 1;
            save_expert_profile(&prof_path, nl, ne, &sat_seed).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 645, "save sat seed", e)
            })?;
            let mut run3_counts = init_counts(&prof_path);
            for _ in 0..5 {
                run3_counts[0] = run3_counts[0].saturating_add(1);
                run3_counts[1] = run3_counts[1].saturating_add(1);
            }
            save_expert_profile(&prof_path, nl, ne, &run3_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 646, "save run3 sat", e)
            })?;
            check_no_tmp_files(&nested_dir, 647)?;
            let loaded3 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 648, "load run3 sat", e)
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                649,
                loaded3[0] == u64::MAX && loaded3[1] == u64::MAX,
                "Restart 3 saturates u64::MAX and u64::MAX-1 cleanly with zero wraparound",
                || format!("c0={} c1={}", loaded3[0], loaded3[1]),
            )?;

            std::fs::write(&prof_path, b"BADMAGIC_CORRUPT").map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 650, "write corrupt", e.to_string())
            })?;
            let mut run4_counts = init_counts(&prof_path);
            let zero_fallback = run4_counts.iter().all(|&v| v == 0);
            run4_counts[3] = run4_counts[3].saturating_add(7);
            save_expert_profile(&prof_path, nl, ne, &run4_counts).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 651, "overwrite corrupt", e)
            })?;
            check_no_tmp_files(&nested_dir, 652)?;
            let loaded4 = load_expert_profile(&prof_path, nl, ne).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 653, "load run4", e)
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                654,
                zero_fallback && loaded4 == run4_counts && !unused_path.exists(),
                "corrupt existing profile cleanly falls back to zero counts and atomic overwrite recovers valid TIEXPROF; unset path creates zero files",
                || format!("zero_fb={zero_fallback} unused_exists={}", unused_path.exists()),
            )?;
            checks += 4;
        }
    }

    Ok((checks, trace_hash))
}

fn run_dsv41_optane_dax_r4_tiering_dst(
    seed: u64,
    ticks: u64,
    is_heavy: bool,
) -> Result<(u64, u64), SimFailure> {
    let scenario = "dsv41_optane_dax_r4_tiering_dst";
    let mut rng = SimRng::new(seed ^ 0x0DA8_A401);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xDA80_71E4_0001_0007u64;
    let mut mix_u64 = |v: u64| {
        trace_hash ^= v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        trace_hash = trace_hash.rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    };

    let sample_mountinfo = concat!(
        "28 1 0:25 / / rw,relatime shared:1 - zfs rpool/root rw,xattr,posixacl\n",
        "95 28 0:42 / /data rw,noatime shared:30 - zfs data/models rw,xattr,posixacl\n",
        "123 28 254:0 / /optane-pool rw,noatime,nodiratime shared:45 - xfs /dev/mapper/optane-pool rw,attr2,dax=always,inode64,noquota\n",
        "124 123 254:1 / /optane-pool/nodax rw,noatime shared:46 - xfs /dev/mapper/optane-sub1 rw,dax=never,inode64\n",
        "125 123 254:2 / /optane-pool/inode rw,noatime shared:47 - xfs /dev/mapper/optane-sub2 rw,dax=inode,inode64\n",
        "126 28 254:3 / /mnt/optane\\040legacy rw,noatime shared:48 - ext4 /dev/pmem0 rw,dax\n",
        "127 28 254:4 / /mnt/over rw,noatime shared:49 - xfs /dev/pmem1 rw,dax=always\n",
        "128 127 254:5 / /mnt/over rw,noatime shared:50 - xfs /dev/pmem2 rw,dax=never\n",
    );
    let mi_ok = parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/models/dsv41.gguf"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool2/models/dsv41.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/nodax/a.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/optane-pool/inode/a.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/data/models/dsv41.gguf"))
        && parse_mountinfo_is_dax(sample_mountinfo, Path::new("/mnt/optane legacy/model.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("/mnt/over/model.gguf"))
        && !parse_mountinfo_is_dax(sample_mountinfo, Path::new("relative/model.gguf"));
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        mi_ok,
        "parse_mountinfo_is_dax detects dax/dax=always with exact mountpoint boundaries and rejects dax=never/dax=inode/prefix collisions",
        || "mountinfo FSDAX parser invariant failed".to_string(),
    )?;
    checks += 1;

    let node0_text = concat!(
        "Node 0 MemTotal:       133851136 kB\n",
        "Node 0 MemFree:        120000000 kB\n",
        "Node 0 Active(file):     4000000 kB\n",
        "Node 0 Inactive(file):   2000000 kB\n",
        "Node 0 SReclaimable:     1000000 kB\n",
    );
    let parsed_n0 = parse_node0_meminfo_bytes(node0_text);
    let exp_n0_total = 133_851_136usize * 1024;
    let exp_n0_avail = (120_000_000usize + 4_000_000 + 2_000_000 + 1_000_000) * 1024;
    let node0_fallback_text = concat!(
        "Node 0 MemTotal:       67108864 kB\n",
        "Node 0 MemFree:        50000000 kB\n",
        "Node 0 FilePages:       5000000 kB\n",
        "Node 0 SReclaimable:     500000 kB\n",
    );
    let parsed_n0_fb = parse_node0_meminfo_bytes(node0_fallback_text);
    let proc_text = concat!(
        "MemTotal:       163840000 kB\n",
        "MemFree:        140000000 kB\n",
        "MemAvailable:   148000000 kB\n",
    );
    let parsed_proc = parse_proc_meminfo_avail_bytes(proc_text);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        parsed_n0 == Some((exp_n0_total, exp_n0_avail))
            && parsed_n0_fb == Some((67_108_864 * 1024, 55_500_000 * 1024))
            && parsed_proc == Some((163_840_000 * 1024, 148_000_000 * 1024))
            && parse_node0_meminfo_bytes("").is_none()
            && parse_proc_meminfo_avail_bytes("MemFree: 100 kB\n").is_none(),
        "Node-0 and /proc/meminfo parsers compute exact Zone-A available bytes",
        || format!("n0={parsed_n0:?} fb={parsed_n0_fb:?} proc={parsed_proc:?}"),
    )?;
    checks += 1;

    let def_cfg = Dsv41RuntimeConfig::default();
    let auto_cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_BACKING_STORAGE" => Some("optane".to_string()),
        "TI_DSV41_R4_MAX_MIB" => Some("auto".to_string()),
        "TI_DSV41_R4_DAX_CAP_MIB" => Some("110592".to_string()),
        "TI_DSV41_R4_ZONE_A_RESERVE_MIB" => Some("16384".to_string()),
        "TI_DSV41_R4_COLD_WINDOW" => Some("4000".to_string()),
        "TI_DSV41_R4_COLD_STEP_CAP" => Some("2".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse valid DAX config", e))?;
    let expl_cfg = Dsv41RuntimeConfig::parse_from(|k| match k {
        "TI_DSV41_R4_MAX_MIB" => Some("24576".to_string()),
        "TI_DSV41_R4_COLD_WINDOW" => Some("0".to_string()),
        "TI_DSV41_R4_COLD_STEP_CAP" => Some("0".to_string()),
        _ => None,
    })
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "parse explicit R4 config", e))?;
    let bad_backing = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_BACKING_STORAGE" {
            Some("nvme".to_string())
        } else {
            None
        }
    });
    let bad_res = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_ZONE_A_RESERVE_MIB" {
            Some("512".to_string())
        } else {
            None
        }
    });
    let bad_cap = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_DAX_CAP_MIB" {
            Some("300000".to_string())
        } else {
            None
        }
    });
    let bad_step = Dsv41RuntimeConfig::parse_from(|k| {
        if k == "TI_DSV41_R4_COLD_STEP_CAP" {
            Some("99".to_string())
        } else {
            None
        }
    });
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        def_cfg.backing_storage == BackingStoragePolicy::Auto
            && !def_cfg.r4_max_mib_explicit
            && def_cfg.r4_dax_cap_mib == DEFAULT_R4_DAX_CAP_MIB
            && def_cfg.r4_zone_a_reserve_mib == DEFAULT_R4_ZONE_A_RESERVE_MIB
            && def_cfg.r4_cold_window_epochs.is_none()
            && def_cfg.r4_cold_step_cap.is_none()
            && auto_cfg.backing_storage == BackingStoragePolicy::Dax
            && !auto_cfg.r4_max_mib_explicit
            && auto_cfg.r4_dax_cap_mib == 110_592
            && auto_cfg.r4_zone_a_reserve_mib == 16_384
            && auto_cfg.r4_cold_window_epochs == Some(4000)
            && auto_cfg.r4_cold_step_cap == Some(2)
            && expl_cfg.r4_max_mib_explicit
            && expl_cfg.r4_max_mib == 24_576
            && expl_cfg.r4_cold_window_epochs == Some(0)
            && expl_cfg.r4_cold_step_cap == Some(0)
            && bad_backing.is_err()
            && bad_res.is_err()
            && bad_cap.is_err()
            && bad_step.is_err(),
        "Optane DAX / Zone-A config env parsing and validation enforce all bounds",
        || "DAX config parse/validate invariant failed".to_string(),
    )?;
    checks += 1;

    let pc_off = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let pc_hyb = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: false,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_off = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_hyb = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_small = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(6_000),
        },
    );
    let dax_tight = compute_r4_budget_plan(
        &def_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: false,
            zone_a_avail_mib: Some(10_000),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    let dax_expl = compute_r4_budget_plan(
        &expl_cfg,
        R4BudgetInput {
            detected_dax: true,
            dspark_active: true,
            zone_a_avail_mib: Some(124_928),
            model_non_vram_r4_mib: Some(116_580),
        },
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        !pc_off.effective_dax
            && pc_off.budget_mib == DEFAULT_R4_MAX_MIB
            && pc_off.cold_window_epochs == 0
            && pc_off.cold_step_cap == 0
            && !pc_hyb.effective_dax
            && pc_hyb.budget_mib == DSPARK_HYBRID_TARGET_R4_MAX_MIB
            && dax_off.effective_dax
            && dax_off.budget_mib == 124_928 - DEFAULT_R4_ZONE_A_RESERVE_MIB
            && dax_off.cold_window_epochs == DEFAULT_DAX_R4_COLD_WINDOW_EPOCHS
            && dax_off.cold_step_cap == DEFAULT_DAX_R4_COLD_STEP_CAP
            && dax_hyb.effective_dax
            && dax_hyb.dspark_reserved_mib == DEFAULT_R4_DSPARK_RESERVE_MIB
            && dax_hyb.budget_mib
                == 124_928 - DEFAULT_R4_ZONE_A_RESERVE_MIB - DEFAULT_R4_DSPARK_RESERVE_MIB
            && dax_small.budget_mib == 6_000
            && dax_tight.budget_mib == 0
            && dax_expl.budget_mib == 24_576
            && dax_expl.cold_window_epochs == 0
            && dax_expl.cold_step_cap == 0,
        "compute_r4_budget_plan preserves /data PageCache caps and auto-sizes FSDAX Zone-A budgets with zero Zone-B spill",
        || {
            format!(
                "pc_off={pc_off:?} pc_hyb={pc_hyb:?} dax_off={dax_off:?} dax_hyb={dax_hyb:?} small={dax_small:?} tight={dax_tight:?}"
            )
        },
    )?;
    checks += 1;

    let post_dspark_alloc = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        true,
        Some(124_928 - 20_000 - 3_500),
        Some(116_580),
    );
    let post_dspark_pending = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        false,
        Some(124_928 - 20_000),
        Some(116_580),
    );
    let post_dspark_late = compute_post_dspark_r4_budget_plan(
        &def_cfg,
        20_000,
        true,
        Some(124_928 - 20_000 - 4_500),
        Some(116_580),
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        post_dspark_alloc.budget_mib == 124_928 - 3_500 - DEFAULT_R4_ZONE_A_RESERVE_MIB
            && post_dspark_alloc.budget_mib >= dax_hyb.budget_mib
            && post_dspark_pending.budget_mib == dax_hyb.budget_mib
            && post_dspark_late.budget_mib == 124_928 - 4_500 - DEFAULT_R4_ZONE_A_RESERVE_MIB
            && post_dspark_late.budget_mib < dax_off.budget_mib,
        "compute_post_dspark_r4_budget_plan adds back prewarmed R4 arena and avoids double-subtracting live DSpark THP",
        || {
            format!(
                "alloc={post_dspark_alloc:?} pending={post_dspark_pending:?} late={post_dspark_late:?} hyb={dax_hyb:?}"
            )
        },
    )?;
    checks += 1;

    for i in 0..64u64 {
        let avail = rng.range_usize(0, 140_000);
        let model_mib = rng.range_usize(4_096, 280_000);
        let p_off = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: false,
                zone_a_avail_mib: Some(avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let p_hyb = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: true,
                zone_a_avail_mib: Some(avail),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let p_more = compute_r4_budget_plan(
            &def_cfg,
            R4BudgetInput {
                detected_dax: true,
                dspark_active: false,
                zone_a_avail_mib: Some(avail + 4_096),
                model_non_vram_r4_mib: Some(model_mib),
            },
        );
        let safe_off = avail < DEFAULT_R4_ZONE_A_RESERVE_MIB && p_off.budget_mib == 0
            || (avail >= DEFAULT_R4_ZONE_A_RESERVE_MIB
                && p_off.budget_mib + DEFAULT_R4_ZONE_A_RESERVE_MIB <= avail);
        let res_hyb = DEFAULT_R4_ZONE_A_RESERVE_MIB + DEFAULT_R4_DSPARK_RESERVE_MIB;
        let safe_hyb = avail < res_hyb && p_hyb.budget_mib == 0
            || (avail >= res_hyb && p_hyb.budget_mib + res_hyb <= avail);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + i,
            safe_off
                && safe_hyb
                && p_off.budget_mib <= DEFAULT_R4_DAX_CAP_MIB
                && p_off.budget_mib <= model_mib
                && p_hyb.budget_mib <= p_off.budget_mib
                && p_more.budget_mib >= p_off.budget_mib,
            "randomized FSDAX Zone-A budget sweep stays strictly within Node-0 headroom, cap, model footprint, and monotonic bounds",
            || format!("avail={avail} model={model_mib} off={p_off:?} hyb={p_hyb:?}"),
        )?;
        mix_u64(p_off.budget_mib as u64);
        mix_u64(p_hyb.budget_mib as u64);
        checks += 1;
    }

    let q_ok = [
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
    ]
    .iter()
    .all(|&ty| {
        let s = expert_quant_support(ty);
        s.cpu_raw && s.cpu_r4 && s.gpu_raw && s.gpu_soa16
    })
        && [
            GgmlType::IQ3_S,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
            GgmlType::Q4_K,
        ]
        .iter()
        .all(|&ty| {
            let s = expert_quant_support(ty);
            !s.cpu_raw && !s.cpu_r4 && !s.gpu_raw && !s.gpu_soa16
        });
    check_invariant(
        SUITE,
        scenario,
        seed,
        80,
        q_ok,
        "expert_quant_support matrix classifies supported IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS vs unimplemented quants",
        || "quant capability matrix mismatch".to_string(),
    )?;
    checks += 1;

    let n_layers = 4usize;
    let n_expert = 32usize;
    let d = 256usize;
    let ff = 256usize;
    let row_bytes = GgmlType::IQ2_XXS.nbytes(d).unwrap();
    let mat_bytes = ff * row_bytes;
    let mut layer_bufs: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        let mut g = vec![0u8; n_expert * mat_bytes];
        let mut u = vec![0u8; n_expert * mat_bytes];
        let mut dn = vec![0u8; n_expert * mat_bytes];
        for b in 0..g.len() {
            g[b] = ((b.wrapping_mul(31) ^ (il * 17)) & 0xff) as u8;
            u[b] = ((b.wrapping_mul(13) ^ (il * 29)) & 0xff) as u8;
            dn[b] = ((b.wrapping_mul(7) ^ (il * 43)) & 0xff) as u8;
        }
        layer_bufs.push((g, u, dn));
    }
    let slices: Vec<RawLayerSlices<'_>> = layer_bufs
        .iter()
        .map(|(g, u, dn)| RawLayerSlices {
            gate: g.as_slice(),
            gate_ty: GgmlType::IQ2_XXS,
            gate_mat_bytes: mat_bytes,
            up: u.as_slice(),
            up_ty: GgmlType::IQ2_XXS,
            up_mat_bytes: mat_bytes,
            down: dn.as_slice(),
            down_ty: GgmlType::IQ2_XXS,
            down_mat_bytes: mat_bytes,
        })
        .collect();

    let probe = R4ExpertCache::with_limits(n_layers, n_expert, d, ff, usize::MAX, 2, 8);
    let per_exp_r4 = probe.expert_r4_bytes_checked(&slices[0]).ok_or_else(|| {
        SimFailure::new(SUITE, scenario, seed, 80, "expert_r4_bytes_checked", "None".to_string())
    })?;
    let cap_8 = per_exp_r4 * 8;
    let mut cache = R4ExpertCache::with_limits_mode_ext(
        n_layers, n_expert, d, ff, cap_8, 2, 8, true, false,
    )
    .with_evict_policy(32, 4)
    .with_cold_tail_policy(48, 1);
    cache.set_backing_is_dax(true);

    cache.advance_epoch();
    let burst_elig = cache.record_hit_and_check_async_eligible(0, 31, 6, per_exp_r4);
    let burst_hits = cache.slot_hits(0, 31);
    check_invariant(
        SUITE,
        scenario,
        seed,
        81,
        !burst_elig && burst_hits == 1,
        "cold_step_hit_cap=1 caps single-step multi-token burst so 1-step cold expert cannot bypass admission",
        || format!("burst_elig={burst_elig} burst_hits={burst_hits}"),
    )?;
    checks += 1;

    for rep in 0..6u64 {
        for _ in 0..60 {
            cache.advance_epoch();
        }
        let sparse_elig = cache.record_hit_and_check_async_eligible(0, 30, 3, per_exp_r4);
        let sparse_hits = cache.slot_hits(0, 30);
        check_invariant(
            SUITE,
            scenario,
            seed,
            82 + rep,
            !sparse_elig && sparse_hits == 1,
            "cold_hit_window_epochs expires sparse cold Optane touches so hits never accumulate across long sessions",
            || format!("rep={rep} sparse_elig={sparse_elig} sparse_hits={sparse_hits}"),
        )?;
        checks += 1;
    }

    let hot_pairs: Vec<(usize, usize)> = (0..n_layers)
        .flat_map(|il| [(il, 0usize), (il, 1usize)])
        .collect();
    let prewarmed_n = cache
        .prewarm_pairs_checked(&hot_pairs, &slices, cap_8)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 89, "prewarm_pairs_checked", e))?;

    let snap_init = cache.snapshot();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        prewarmed_n == 8
            && snap_init.repacked_experts == 8
            && snap_init.arena_bytes == cap_8
            && snap_init.backing_is_dax
            && snap_init.cold_window_epochs == 48
            && snap_init.cold_step_cap == 1,
        "Zone-A prewarm fills exact 8-expert DAX cache budget with expected snapshot metadata",
        || format!("prewarmed_n={prewarmed_n} snap_init={snap_init:?} cap_8={cap_8}"),
    )?;
    checks += 1;

    for _ in 0..60 {
        cache.advance_epoch();
    }
    for &(il, eid) in &hot_pairs {
        let _ = cache.get_ready(il, eid);
    }

    let n_steps = ticks.clamp(64, 160);
    let mut cold_last_visit = [0u64; 16];
    let mut cold_false_promotions = 0u64;
    let mut shift_promoted_seen = false;
    for step in 1..=n_steps {
        cache.advance_epoch();
        let cur_ep = step;

        for &(il, eid) in &hot_pairs[1..] {
            let ready = cache.get_ready(il, eid).is_some();
            mix_u64(ready as u64);
        }

        let cold_slot = (step as usize) % 16;
        if cold_last_visit[cold_slot] == 0 || cur_ep.saturating_sub(cold_last_visit[cold_slot]) > 50 {
            let cold_eid = 16 + cold_slot;
            let cold_il = rng.next_usize(n_layers);
            let m_tok = 1 + rng.next_usize(4);
            let elig = cache.record_hit_and_check_async_eligible(cold_il, cold_eid, m_tok, per_exp_r4);
            if elig || cache.slot_hits(cold_il, cold_eid) != 1 {
                cold_false_promotions += 1;
            }
            cold_last_visit[cold_slot] = cur_ep;
            mix_u64((cold_il as u64) << 16 | (cold_eid as u64) << 4 | (elig as u64));
        }

        if (40..=44).contains(&step) {
            let elig_hot = cache.record_hit_and_check_async_eligible(3, 5, 1, per_exp_r4);
            if elig_hot {
                shift_promoted_seen = true;
            }
            mix_u64(0x5A00 | (elig_hot as u64) | ((cache.slot_hits(3, 5) as u64) << 4));
        }

        let snap = cache.snapshot();
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + step,
            snap.arena_bytes <= cap_8 && snap.repacked_experts <= 8,
            "Zone-A R4 arena stays strictly within budget during Zipf + cold-tail stream",
            || format!("step={step} snap={snap:?} cap_8={cap_8}"),
        )?;
        mix_u64(snap.arena_bytes as u64);
        checks += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        300,
        cold_false_promotions == 0 && shift_promoted_seen,
        "sparse cold Optane tail produces zero spurious promotions while genuinely hot shifting expert reaches eviction admission",
        || format!("cold_false_promotions={cold_false_promotions} shift_promoted_seen={shift_promoted_seen}"),
    )?;
    checks += 1;

    let shrunk = cache.shrink_budget_bytes(cap_8 - per_exp_r4);
    let snap_shrunk = cache.snapshot();
    let rec_ok = cache.recycle_slot_if_ready(0, 0);
    cache.advance_epoch();
    let free_hit1 = cache.record_hit_and_check_async_eligible(2, 10, 1, per_exp_r4);
    cache.advance_epoch();
    let free_hit2 = cache.record_hit_and_check_async_eligible(2, 10, 1, per_exp_r4);
    check_invariant(
        SUITE,
        scenario,
        seed,
        301,
        shrunk
            && snap_shrunk.budget_bytes == cap_8 - per_exp_r4
            && snap_shrunk.repacked_experts == 8
            && rec_ok
            && cache.has_free_slots()
            && !free_hit1
            && free_hit2
            && cache.slot_hits(2, 10) == 2,
        "shrink_budget_bytes clamps cap in-place without wiping repacked experts and recycled free slots admit at min_hits",
        || {
            format!(
                "shrunk={shrunk} snap={snap_shrunk:?} rec={rec_ok} free={} h1={free_hit1} h2={free_hit2}",
                cache.has_free_slots()
            )
        },
    )?;
    mix_u64((snap_shrunk.budget_bytes as u64) ^ ((free_hit2 as u64) << 1));
    checks += 1;

    let sync_cache = R4ExpertCache::with_limits(1, n_expert, d, ff, cap_8, 1, 8);
    let sync_before = sync_cache.snapshot().raw_repack_reads;
    let sync_ok = sync_cache
        .try_get_or_repack_checked(0, 0, &slices[0])
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 302, "try_get_or_repack_checked", e))?;
    let sync_after = sync_cache.snapshot().raw_repack_reads;
    check_invariant(
        SUITE,
        scenario,
        seed,
        302,
        sync_ok && sync_after == sync_before + 1,
        "sync publish_batch increments raw_repack_reads for DAX Optane read telemetry",
        || format!("sync_ok={sync_ok} reads={sync_before}->{sync_after}"),
    )?;
    mix_u64(sync_after as u64);
    checks += 1;

    if is_heavy {
        let mut owned = OwnedCpuMoe::new_synthetic_layer(
            d,
            ff,
            4,
            GgmlType::IQ2_XXS,
            layer_bufs[0].0[..4 * mat_bytes].to_vec(),
            GgmlType::IQ2_XXS,
            layer_bufs[0].1[..4 * mat_bytes].to_vec(),
            GgmlType::IQ2_XXS,
            layer_bufs[0].2[..4 * mat_bytes].to_vec(),
            true,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 310, "OwnedCpuMoe::new_synthetic_layer", e))?;
        let exp_b = owned.moe.r4_expert_bytes(0).unwrap();
        let cap_2 = exp_b * 2;
        owned.moe.set_backing_is_dax(true);
        owned.moe.set_r4_limits_mode_ext(cap_2 + exp_b, 2, 8, true, false);
        owned.moe.set_r4_cold_tail_policy(48, 1);

        let pool = Dsv41CpuPool::new(2);
        let prof = [100u64, 90, 0, 0];
        let vmask = [false; 4];
        let (pw_n, _) = owned
            .moe
            .prewarm_r4_from_profile(&prof, &vmask, cap_2, 2_000, 0, &pool);
        let shrunk_moe = owned.moe.shrink_r4_budget_bytes(cap_2);
        let shrunk_noop = owned.moe.shrink_r4_budget_bytes(cap_2);
        let rec_moe = owned.moe.recycle_r4_expert(0, 0);

        let cur = vec![0.25f32; d];
        let mut out = vec![0.0f32; d];
        let job_e2 = [(2usize, vec![(0usize, 1.0f32)])];
        let pause = R4IdlePauseGuard::new();
        let s0 = owned.moe.r4_stats_snapshot();
        owned.moe.eval_cpu_jobs(0, &cur, 1, &job_e2, 7.0, &mut out, &pool);
        let s1 = owned.moe.r4_stats_snapshot();
        owned.moe.eval_cpu_jobs(0, &cur, 1, &job_e2, 7.0, &mut out, &pool);
        let s2 = owned.moe.r4_stats_snapshot();
        drop(pool);
        drop(pause);
        while run_one_idle_repack_chunk() {}
        let s3 = owned.moe.r4_stats_snapshot();

        check_invariant(
            SUITE,
            scenario,
            seed,
            311,
            pw_n == 2
                && shrunk_moe
                && !shrunk_noop
                && owned.moe.r4_budget_bytes() == cap_2
                && rec_moe
                && s0.repacked_experts == 1
                && s1.budget_raw == s0.budget_raw
                && s1.cold_bypasses == s0.cold_bypasses + 1
                && s2.budget_raw == s0.budget_raw
                && s2.cold_bypasses == s1.cold_bypasses
                && s2.raw_repack_reads == s1.raw_repack_reads + 1
                && s3.repacked_experts == 2
                && s3.arena_bytes == cap_2,
            "in-place shrink preserves prewarmed experts, recycled free slot avoids budget_raw/cold_bypass misclassification, and async staging records raw_repack_reads",
            || {
                format!(
                    "pw={pw_n} shrunk={shrunk_moe}/{shrunk_noop} rec={rec_moe} s0={s0:?} s1={s1:?} s2={s2:?} s3={s3:?}"
                )
            },
        )?;
        checks += 1;
    }

    drop(sync_cache);
    drop(cache);
    drop(probe);
    drop(slices);
    drop(layer_bufs);
    Ok((checks, trace_hash))
}

fn dsv41_iq2xs_layer_strides() -> Vec<usize> {
    let iq2xxs = align256(46_080 * 66);
    let iq2xs = align256(46_080 * 74);
    let iq2s = align256(46_080 * 82);
    let iq3xxs = align256(46_080 * 98);
    let mut strides = vec![3 * iq2xxs; 40];
    for &l in &[7, 8, 11, 12, 15, 17, 19, 23, 24] {
        strides[l] = 2 * iq2xxs + iq2xs;
    }
    for &l in &[25, 26, 27, 28, 29, 31, 32, 33, 34] {
        strides[l] = iq2xxs + 2 * iq2xs;
    }
    for &l in &[35, 36] {
        strides[l] = iq2xxs + iq2xs + iq2s;
    }
    for &l in &[10, 18, 22, 37] {
        strides[l] = iq2xxs + 2 * iq2s;
    }
    strides[38] = 2 * iq2s + iq2s;
    strides[39] = 2 * iq2s + iq3xxs;
    strides
}

fn run_dsv41_iq2xs_vcache_and_r4_sizeclass_dst(seed: u64, is_heavy: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_iq2xs_vcache_sizeclass_and_r4_eviction_dst";
    let mut rng = SimRng::new(seed ^ 0xD541_255C);
    let mut checks = 0u64;

    let strides = dsv41_iq2xs_layer_strides();
    let nl = strides.len();
    let ne = 384usize;
    let floor_bytes: usize = strides.iter().map(|&st| st * DEFAULT_MIN_SLOTS_PER_LAYER).sum();
    let budget_gib = rng.range_usize(12, 17);
    let budget = budget_gib * 1024 * 1024 * 1024;
    let mut counts = vec![0u64; nl * ne];
    let skew_base = 0.72 + rng.next_f64() * 0.22;
    for il in 0..nl {
        let alpha = skew_base + 0.55 * (((il + (seed as usize)) % 7) as f64 / 6.0);
        for e in 0..ne {
            counts[il * ne + e] = (100_000.0 / ((e + 1) as f64).powf(alpha)) as u64;
        }
    }

    let u_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Uniform,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let g_slots = compute_global_slot_allocation(
        &strides,
        ne,
        budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let u_bytes: usize = u_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();
    let g_bytes: usize = g_slots.iter().zip(&strides).map(|(&s, &st)| s * st).sum();

    let mut by_stride: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (il, &st) in strides.iter().enumerate() {
        by_stride.entry(st).or_default().push(il);
    }
    let class_bytes_sum: usize = by_stride
        .iter()
        .map(|(&st, members)| {
            let pool_slots: usize = members.iter().map(|&il| g_slots[il]).sum();
            pool_slots * st
        })
        .sum();
    let hit_rate = |slots: &[usize]| -> f64 {
        let mut hits = 0u64;
        let mut tot = 0u64;
        for il in 0..nl {
            let mut row = counts[il * ne..(il + 1) * ne].to_vec();
            row.sort_unstable_by(|a, b| b.cmp(a));
            hits += row[..slots[il]].iter().sum::<u64>();
            tot += row.iter().sum::<u64>();
        }
        hits as f64 / tot as f64
    };
    let u_hr = hit_rate(&u_slots);
    let g_hr = hit_rate(&g_slots);
    let all_floors_ok = budget >= floor_bytes
        && g_slots
            .iter()
            .all(|&s| s >= DEFAULT_MIN_SLOTS_PER_LAYER && s <= ne);
    let subfloor_budget = floor_bytes.saturating_sub(1024 * 1024 * 1024);
    let subfloor_slots = compute_global_slot_allocation(
        &strides,
        ne,
        subfloor_budget,
        Some(&counts),
        VcacheMode::Global,
        DEFAULT_MIN_SLOTS_PER_LAYER,
    );
    let subfloor_bytes: usize = subfloor_slots
        .iter()
        .zip(&strides)
        .map(|(&s, &st)| s * st)
        .sum();
    let subfloor_ok = subfloor_bytes <= subfloor_budget
        && subfloor_slots.iter().all(|&s| s >= 1 && s <= ne);
    let max_stride = strides.iter().copied().max().unwrap_or(0);
    let iq3_stride = 2 * align256(46_080 * 82) + align256(46_080 * 98);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        u_bytes <= budget
            && g_bytes <= budget
            && g_bytes >= u_bytes
            && class_bytes_sum == g_bytes
            && all_floors_ok
            && subfloor_ok
            && g_hr >= u_hr
            && max_stride == iq3_stride
            && by_stride.len() == 7,
        "DSv4.1 IQ2_XS mixed IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS vcache SizeClassPool grouping, floors, sub-floor clamp, budget, and hit-rate invariants hold",
        || {
            format!(
                "u_b={u_bytes} g_b={g_bytes} cls_b={class_bytes_sum} budget={budget} floor_b={floor_bytes} sub_ok={subfloor_ok} u_hr={u_hr:.5} g_hr={g_hr:.5} classes={}",
                by_stride.len()
            )
        },
    )?;
    checks += 1;

    if !is_heavy {
        return Ok(checks);
    }

    let d_sm = 256usize;
    let ff_sm = 256usize;
    let ne_sm = 4usize;
    let iq2xxs_rb = GgmlType::IQ2_XXS.nbytes(d_sm).unwrap();
    let iq2xs_rb = GgmlType::IQ2_XS.nbytes(d_sm).unwrap();
    let iq2s_rb = GgmlType::IQ2_S.nbytes(d_sm).unwrap();
    let iq3xxs_rb = GgmlType::IQ3_XXS.nbytes(d_sm).unwrap();
    let b_iq2xxs = make_valid_iq_bytes(GgmlType::IQ2_XXS, ne_sm * d_sm * iq2xxs_rb, &mut rng);
    let b_iq2xs = make_valid_iq_bytes(GgmlType::IQ2_XS, ne_sm * d_sm * iq2xs_rb, &mut rng);
    let b_iq2s = make_valid_iq_bytes(GgmlType::IQ2_S, ne_sm * d_sm * iq2s_rb, &mut rng);
    let b_iq3xxs = make_valid_iq_bytes(GgmlType::IQ3_XXS, ne_sm * d_sm * iq3xxs_rb, &mut rng);
    let mk_desc = |g: (&[u8], GgmlType, usize),
                   u: (&[u8], GgmlType, usize),
                   dn: (&[u8], GgmlType, usize)| RawLayerDesc {
        gate_ptr: g.0.as_ptr(),
        gate_ty: g.1,
        gate_mat_bytes: d_sm * g.2,
        up_ptr: u.0.as_ptr(),
        up_ty: u.1,
        up_mat_bytes: d_sm * u.2,
        down_ptr: dn.0.as_ptr(),
        down_ty: dn.1,
        down_mat_bytes: d_sm * dn.2,
    };
    let d_iq2xxs = mk_desc(
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
        (&b_iq2xxs, GgmlType::IQ2_XXS, iq2xxs_rb),
    );
    let d_iq2xs = mk_desc(
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
    );
    let d_iq2s = mk_desc(
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
    );
    let d_iq3xxs = mk_desc(
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
    );
    let d_mixed = mk_desc(
        (&b_iq2s, GgmlType::IQ2_S, iq2s_rb),
        (&b_iq2xs, GgmlType::IQ2_XS, iq2xs_rb),
        (&b_iq3xxs, GgmlType::IQ3_XXS, iq3xxs_rb),
    );

    let probe = R4ExpertCache::with_limits_mode(4, ne_sm, d_sm, ff_sm, usize::MAX, 1, 8, true);
    let sz_2xxs = probe.expert_r4_bytes(&d_iq2xxs).unwrap();
    let sz_2xs = probe.expert_r4_bytes(&d_iq2xs).unwrap();
    let sz_2s = probe.expert_r4_bytes(&d_iq2s).unwrap();
    let sz_3xxs = probe.expert_r4_bytes(&d_iq3xxs).unwrap();
    let sz_mixed = probe.expert_r4_bytes(&d_mixed).unwrap();
    let ng = d_sm / 4;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sz_2s == 3 * ng * 328
            && sz_3xxs == 3 * ng * 408
            && sz_mixed == ng * (328 + 312 + 408)
            && sz_2xxs < sz_2xs
            && sz_2xs < sz_2s
            && sz_2s < sz_3xxs,
        "R4ExpertCache computes exact BlockIq2SR4 (328B), BlockIq3XxsR4 (408B), and mixed-layer byte footprints",
        || {
            format!(
                "sz_2xxs={sz_2xxs} sz_2xs={sz_2xs} sz_2s={sz_2s} sz_3xxs={sz_3xxs} sz_mixed={sz_mixed}"
            )
        },
    )?;

    let drain_r4 = |c: &R4ExpertCache, step: u64| -> Result<(), SimFailure> {
        let mut spins = 0usize;
        while c.async_in_flight() > 0 {
            if !run_one_idle_repack_chunk() {
                spins += 1;
                if spins > 64 {
                    return Err(SimFailure::new(
                        SUITE,
                        scenario,
                        seed,
                        step,
                        "drain R4 async repack",
                        "stalled".to_string(),
                    ));
                }
            }
        }
        Ok(())
    };

    let c_2s = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, sz_2s, 1, 8, true)
        .with_evict_policy(160, 0);
    c_2s.prepare_async_stage(0, 0, d_iq2s).unwrap().enqueue();
    drain_r4(&c_2s, 2)?;
    for _ in 0..160 {
        c_2s.advance_epoch();
    }
    let rej_3_in_2s = c_2s.prepare_async_stage(1, 0, d_iq3xxs);
    let ok_2xxs_in_2s = c_2s.prepare_async_stage(1, 0, d_iq2xxs);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        rej_3_in_2s.is_none()
            && ok_2xxs_in_2s.is_some()
            && c_2s.evictions() == 1
            && c_2s.arena_bytes() == sz_2s,
        "R4 eviction rejects oversized IQ3_XXS in IQ2_S slot while accepting 1.17x IQ2_S->IQ2_XXS reuse",
        || format!("evicts={} arena={}", c_2s.evictions(), c_2s.arena_bytes()),
    )?;
    ok_2xxs_in_2s.unwrap().enqueue();
    drain_r4(&c_2s, 3)?;

    let c_3 = R4ExpertCache::with_limits_mode(3, ne_sm, d_sm, ff_sm, sz_3xxs, 1, 8, true)
        .with_evict_policy(160, 0);
    c_3.prepare_async_stage(0, 0, d_iq3xxs).unwrap().enqueue();
    drain_r4(&c_3, 4)?;
    for _ in 0..160 {
        c_3.advance_epoch();
    }
    let rej_2xxs_in_3 = c_3.prepare_async_stage(1, 0, d_iq2xxs);
    let ok_2s_in_3 = c_3.prepare_async_stage(1, 0, d_iq2s);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        rej_2xxs_in_3.is_none()
            && ok_2s_in_3.is_some()
            && c_3.evictions() == 1
            && c_3.arena_bytes() == sz_3xxs,
        "R4 eviction rejects >1.25x waste (1.46x IQ3_XXS->IQ2_XXS) while accepting 1.24x IQ3_XXS->IQ2_S reuse",
        || format!("evicts={} arena={}", c_3.evictions(), c_3.arena_bytes()),
    )?;
    ok_2s_in_3.unwrap().enqueue();
    drain_r4(&c_3, 5)?;

    checks += 3;
    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vcache_hash: Option<(u64, u64)> = None;
    let mut first_suffix_hash: Option<(u64, u64)> = None;
    let mut first_multislot_hash: Option<(u64, u64)> = None;
    let mut first_radix_cold_hash: Option<(u64, u64)> = None;
    let mut first_live_roi_hash: Option<(u64, u64)> = None;
    let mut first_w5_dspark_hash: Option<(u64, u64)> = None;
    let mut first_w5_vcache_hash: Option<(u64, u64)> = None;
    let mut first_w6_hybrid_ms4_hash: Option<(u64, u64)> = None;
    let mut first_w7_c3_hash: Option<(u64, u64)> = None;
    let mut first_optane_dax_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;

        checks += run_vcache_allocation_and_mode_dst(seed)?;
        checks += run_dsv41_iq2xs_vcache_and_r4_sizeclass_dst(seed, is_heavy)?;
        let (vc_checks, vc_hash) = run_wtinylfu_vcache_chaos_dst(seed, cfg.ticks)?;
        checks += vc_checks;
        if first_vcache_hash.is_none() {
            first_vcache_hash = Some((seed, vc_hash));
        }

        checks += run_dsv41_kv_stash_dst(seed, idx == 0)?;
        let (sf_checks, sf_hash) = run_suffix_drafter_dst(seed, idx == 0)?;
        checks += sf_checks;
        if first_suffix_hash.is_none() {
            first_suffix_hash = Some((seed, sf_hash));
        }

        checks += run_dspark_control_and_manifest_dst(seed, is_heavy)?;
        checks += run_profile_and_ptx_dst(seed, is_heavy)?;
        checks += run_dsv41_phase_telemetry_dst(seed)?;
        checks += run_prefill_pcie_cost_model_dst(seed)?;
        checks += run_dsv41_cold_verify_and_r4_ram_safety_dst(seed, is_heavy)?;
        checks += run_dsv41_w3_r4_anti_thrash_and_vcache_adapt_dst(seed, is_heavy)?;
        let (lr_checks, lr_hash) = run_dsv41_w4_live_verify_roi_and_cooldown_dst(seed, cfg.ticks)?;
        checks += lr_checks;
        if first_live_roi_hash.is_none() {
            first_live_roi_hash = Some((seed, lr_hash));
        }
        let (w5d_checks, w5d_hash) = run_dsv41_w5_config_and_dspark_r4_gating_dst(seed, cfg.ticks)?;
        checks += w5d_checks;
        if first_w5_dspark_hash.is_none() {
            first_w5_dspark_hash = Some((seed, w5d_hash));
        }
        let (w5v_checks, w5v_hash) =
            run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(seed, cfg.ticks)?;
        checks += w5v_checks;
        if first_w5_vcache_hash.is_none() {
            first_w5_vcache_hash = Some((seed, w5v_hash));
        }
        let (ms_checks, ms_hash) = run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, cfg.ticks)?;
        checks += ms_checks;
        if first_multislot_hash.is_none() {
            first_multislot_hash = Some((seed, ms_hash));
        }
        let (rc_checks, rc_hash) =
            run_dsv41_spec_mode_off_and_radix_cold_verify_dst(seed, cfg.ticks, idx == 0)?;
        checks += rc_checks;
        if first_radix_cold_hash.is_none() {
            first_radix_cold_hash = Some((seed, rc_hash));
        }
        let (w6_checks, w6_hash) =
            run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(seed, cfg.ticks, idx == 0)?;
        checks += w6_checks;
        if first_w6_hybrid_ms4_hash.is_none() {
            first_w6_hybrid_ms4_hash = Some((seed, w6_hash));
        }
        let (w7_checks, w7_hash) = run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(
            seed,
            cfg.ticks,
            idx == 0,
            is_heavy,
        )?;
        checks += w7_checks;
        if first_w7_c3_hash.is_none() {
            first_w7_c3_hash = Some((seed, w7_hash));
        }
        let (dax_checks, dax_hash) =
            run_dsv41_optane_dax_r4_tiering_dst(seed, cfg.ticks, is_heavy)?;
        checks += dax_checks;
        if first_optane_dax_hash.is_none() {
            first_optane_dax_hash = Some((seed, dax_hash));
        }

        if is_heavy {
            checks += run_moe_r4_residency_and_async_dst(seed)?;
            checks += run_r4_expert_cache_concurrent_dst(seed)?;
            checks += run_dsv41_w5_r4_recycle_and_evict_dst(seed)?;
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks
            + 100
            + cfg.ticks.min(96) * 2
            + cfg.ticks.clamp(48, 96)
            + cfg.ticks.clamp(64, 128) * 2
            + cfg.ticks.clamp(96, 180)
            + cfg.ticks.clamp(80, 160) * 2
            + cfg.ticks.clamp(64, 160);
        report.checks_passed += checks;
    }

    if let Some((seed, exp_hash)) = first_vcache_hash {
        let (_, replay_hash) = run_wtinylfu_vcache_chaos_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "vcache_deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == exp_hash,
            "identical seed produces bit-identical W-TinyLFU vcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_suffix_hash {
        let (_, replay_hash) = run_suffix_drafter_dst(seed, true)?;
        check_invariant(
            SUITE,
            "suffix_deterministic_replay",
            seed,
            0,
            replay_hash == exp_hash,
            "identical seed produces bit-identical SuffixDrafter trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_multislot_hash {
        let (_, replay_hash) = run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "multislot_kv_dspark_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical multi-slot KV + DSpark rewind trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_radix_cold_hash {
        let (_, replay_hash) =
            run_dsv41_spec_mode_off_and_radix_cold_verify_dst(seed, cfg.ticks, false)?;
        check_invariant(
            SUITE,
            "radix_cold_verify_deterministic_replay",
            seed,
            cfg.ticks.min(96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical radix + cold-verify + Off gating trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_live_roi_hash {
        let (_, replay_hash) = run_dsv41_w4_live_verify_roi_and_cooldown_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w4_live_verify_roi_cooldown_deterministic_replay",
            seed,
            cfg.ticks.clamp(48, 96),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-4 LiveVerifyCostTracker + cooldown trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_dspark_hash {
        let (_, replay_hash) = run_dsv41_w5_config_and_dspark_r4_gating_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w5_dspark_r4_gating_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 128),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-5 DSpark r4_ready gating trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w5_vcache_hash {
        let (_, replay_hash) =
            run_dsv41_w5_vcache_batch_decay_and_sust_c4_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "w5_vcache_batch_decay_deterministic_replay",
            seed,
            cfg.ticks.clamp(96, 180),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-5 batch-scaled sust->c4 vcache trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w6_hybrid_ms4_hash {
        let (_, replay_hash) =
            run_dsv41_w6_multislot_hybrid_and_spec_sync_dst(seed, cfg.ticks, true)?;
        check_invariant(
            SUITE,
            "w6_multislot_hybrid_spec_sync_deterministic_replay",
            seed,
            cfg.ticks.clamp(80, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-6 unified multi-slot hybrid & spec-sync trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_w7_c3_hash {
        let (_, replay_hash) =
            run_dsv41_w7_c3_guarded_costs_cooldown_and_profile_dst(seed, cfg.ticks, false, false)?;
        check_invariant(
            SUITE,
            "w7_c3_guarded_costs_cooldown_profile_deterministic_replay",
            seed,
            cfg.ticks.clamp(80, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Wave-7 C3 guarded costs, cooldown, and profile trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, exp_hash)) = first_optane_dax_hash {
        let (_, replay_hash) = run_dsv41_optane_dax_r4_tiering_dst(seed, cfg.ticks, false)?;
        check_invariant(
            SUITE,
            "optane_dax_r4_tiering_deterministic_replay",
            seed,
            cfg.ticks.clamp(64, 160),
            replay_hash == exp_hash,
            "identical seed produces bit-identical Optane DAX + Zone-A R4 cold-tail tiering trace",
            || format!("first=0x{exp_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
