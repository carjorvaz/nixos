use std::collections::BTreeSet;
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ti_dsv41::config::{Dsv41Config, Dsv41RuntimeConfig, NumaNode0Policy};
use ti_dsv41::cpu_iq::repack_r4::{R4ExpertCache, RawLayerSlices, DEFAULT_R4_MAX_MIB};
use ti_dsv41::cpu_iq::Dsv41CpuPool;
use ti_dsv41::dspark::{
    build_dspark_block_inputs, estimate_dspark_vram_reserve_mib, plan_dspark_kv_injection,
    plan_dspark_prefill_chunks, CascadeDecision, Dspark1017Config, DsparkConfidenceScheduler,
    DsparkGgufManifest, HybridDraftCascade, PrunedDraftVocab, TargetEntropyGate,
    DSPARK_BLOCK_SIZE, DSPARK_CAPTURE_MAX_M, DSPARK_HISTORY_RING_SLOTS, DSPARK_NOISE_TOKEN_ID,
    DSPARK_SLIDING_WINDOW,
};
use ti_dsv41::kv::{
    plan_spec_r2_commit, Dsv41KvCache, SpecR2CommitAction, DSV41_MAX_SPEC_M,
    DSV41_SPEC_R2_STASH_BYTES,
};
use ti_dsv41::moe::CpuMoeExperts;
use ti_dsv41::profile::{load_expert_profile, rank_layer_experts, save_expert_profile};
use ti_dsv41::ptx::audit_ptx_sm75;
use ti_dsv41::runtime::{
    choose_prefill_pcie_take, Dsv41PhaseTelemetry, DDR4_ROOFLINE_BPS, GDDR6_ROOFLINE_BPS,
    PCIE_ROOFLINE_BPS,
};
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel, SUFFIX_RING_CAP};
use ti_dsv41::vcache::{
    align256, align_page_range, compute_global_slot_allocation, effective_hysteresis, Dsv41Vcache,
    NewlyResidentQueue, PinnedHostDmaRegistry, VcacheMode, DEFAULT_MIN_SLOTS_PER_LAYER,
};
use ti_format::gguf::{GgmlType, GgufModel, GGUF_MAGIC};
use ti_server::dsv41_runner::Dsv41ModelRunner;

use crate::diff_dsv41::{check_moe_r4_vs_raw_with_tie_slack, MoeRawWeights};
use crate::harness::{
    check_close_f64, check_invariant, SimClock, SimConfig, SimFailure, SimReport, SimRng,
    TempFileGuard, ZipfSampler,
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
    for il in 0..n_layers {
        for e in 0..init_per_layer {
            let s = slot_owner.len();
            slot_owner.push((il, e));
            exp_to_slot[il][e] = s as i32;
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
        DEFAULT_R4_MAX_MIB >= 16_384
            && DEFAULT_R4_MAX_MIB <= 32_768
            && DEFAULT_R4_MAX_MIB % 1024 == 0
            && moe_r4.r4_repacked_experts() == 0
            && moe_r4.r4_arena_bytes() == 0,
        "DEFAULT_R4_MAX_MIB in 16..32 GiB GiB-aligned and lazy zero-startup allocation",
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
            && zero.gddr6_roofline_util() == 0.0
            && zero.ddr4_roofline_util() == 0.0
            && zero.pcie_roofline_util() == 0.0,
        "zero Dsv41PhaseTelemetry produces exact 0.0 ratios without NaN/div-by-zero",
        || format!("{zero:?}"),
    )?;

    let bytes_only = Dsv41PhaseTelemetry {
        vram_bytes_moved: u64::MAX,
        ddr4_bytes_moved: u64::MAX,
        pcie_bytes_moved: u64::MAX,
        vcache_hits: 1,
        vcache_misses: 0,
        ..Dsv41PhaseTelemetry::default()
    };
    let time_only = Dsv41PhaseTelemetry {
        gpu_trunk_us: 1,
        cpu_moe_us: 1,
        pcie_dma_us: 1,
        kv_attn_us: 1,
        spec_draft_us: 1,
        spec_verify_us: 1,
        vcache_hits: 0,
        vcache_misses: 1,
        ..Dsv41PhaseTelemetry::default()
    };
    let kv_only = Dsv41PhaseTelemetry {
        kv_attn_us: 1_000_000,
        vram_bytes_moved: GDDR6_ROOFLINE_BPS as u64,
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
            && (bytes_only.vcache_hit_ratio() - 1.0).abs() < 1e-12
            && time_only.gddr6_roofline_util() == 0.0
            && time_only.ddr4_roofline_util() == 0.0
            && time_only.pcie_roofline_util() == 0.0
            && time_only.vcache_hit_ratio() == 0.0
            && (kv_only.gddr6_roofline_util() - 1.0).abs() < 1e-6,
        "Dsv41PhaseTelemetry zero-bytes/zero-time/kv-attn boundary ratios exact",
        || format!("kv_util={}", kv_only.gddr6_roofline_util()),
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
                && ab.pcie_bytes_moved == a.pcie_bytes_moved.saturating_add(b.pcie_bytes_moved),
            "Dsv41PhaseTelemetry extreme saturation add_assign and total_us never wrap",
            || format!("a={a:?} b={b:?} ab={ab:?}"),
        )?;

        for t in [a, b, ab] {
            let hr = t.vcache_hit_ratio();
            let g = t.gddr6_roofline_util();
            let d = t.ddr4_roofline_util();
            let p = t.pcie_roofline_util();
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 2,
                hr.is_finite()
                    && (0.0..=1.0).contains(&hr)
                    && g.is_finite()
                    && g >= 0.0
                    && d.is_finite()
                    && d >= 0.0
                    && p.is_finite()
                    && p >= 0.0,
                "Dsv41PhaseTelemetry ratios always finite and non-negative under extreme bounds",
                || format!("hr={hr} g={g} d={d} p={p} t={t:?}"),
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
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 vcache_hit_ratio", c.vcache_hit_ratio(), exp_hr, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 gddr6_roofline_util", c.gddr6_roofline_util(), exp_g, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 ddr4_roofline_util", c.ddr4_roofline_util(), exp_d, 1e-12, 1e-12)?;
        check_close_f64(SUITE, scenario, seed, step + 40, "dsv41 pcie_roofline_util", c.pcie_roofline_util(), exp_p, 1e-12, 1e-12)?;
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

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_vcache_hash: Option<(u64, u64)> = None;
    let mut first_suffix_hash: Option<(u64, u64)> = None;
    let mut first_multislot_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;

        checks += run_vcache_allocation_and_mode_dst(seed)?;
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
        let (ms_checks, ms_hash) = run_dsv41_multislot_kv_and_dspark_rewind_dst(seed, cfg.ticks)?;
        checks += ms_checks;
        if first_multislot_hash.is_none() {
            first_multislot_hash = Some((seed, ms_hash));
        }

        if is_heavy {
            checks += run_moe_r4_residency_and_async_dst(seed)?;
            checks += run_r4_expert_cache_concurrent_dst(seed)?;
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks + 100 + cfg.ticks.min(96);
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

    Ok(report)
}
