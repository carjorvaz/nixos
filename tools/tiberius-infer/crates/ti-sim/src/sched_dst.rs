use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_kv::{KvDtype, PagedKvPool, SeqKvState, KV_BLOCK_SIZE};
use ti_server::qwen4_runner::{
    compute_batched_per_slot_k, select_optimal_spec_k, BayesianDraftPolicy, MoEDraftCostModel,
    MultiSlotSpecBandit, QWEN4_DFLASH2_BUCKETS,
};
use ti_sched::{
    compact_row_covers_top_p, compute_target_probs, compute_target_probs_compact,
    compute_target_probs_compact_with_z, detect_think_passage_loop, detect_think_repetition_loop,
    logit_row_margin_with_z, probs_entropy_nats, sample_token, sample_token_compact,
    sample_token_compact_with_entropy_and_z, sample_token_with_entropy, specinfer_verify_step,
    specinfer_verify_step_probs, BatchedSpecDraftReq, DraftCandidate, EngineMetrics, FinishReason,
    LiveVerifyCostTracker, LogitRow, MockModelRunner, ModelRunner, OnlineConfCalibrator, Priority,
    RequestSubmission, SamplingParams, Scheduler, SchedulerConfig, SplitConfCalibrator, StepDelta,
    SuffixDrafter, TargetEntropyGate, ThinkGuardConfig, BATCHED_SPEC_MAX_PER_REQ_K,
    COMPACT_LOGITS_DEFAULT_CAP, COMPACT_LOGITS_WITH_Z_MARGIN_SCALE, CONF_CAL_MAX_FACTOR,
    CONF_CAL_MIN_FACTOR, DEFAULT_THINK_WRAP_FRAC, SPLIT_CONF_CAL_MAX_FACTOR,
    SPLIT_CONF_CAL_MIN_FACTOR, SUFFIX_HASH_BUCKETS, SUFFIX_MAX_DRAFT, SUFFIX_MAX_MATCH_LEN,
    SUFFIX_RING_CAP, THINK_LOOP_MAX_SPAN, THINK_LOOP_MIN_SPAN, THINK_LOOP_REPEAT_THRESHOLD,
    THINK_PASSAGE_CHECK_STRIDE, THINK_PASSAGE_COVERAGE_THRESHOLD, THINK_PASSAGE_HISTORY_CAP,
    THINK_PASSAGE_MIN_OCCURRENCES, THINK_PASSAGE_NGRAM, THINK_PASSAGE_WINDOW,
    THINK_SINGLE_TOK_RUN_THRESHOLD, THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS,
    THINK_WRAP_LARGE_CAP_THRESHOLD, THINK_WRAP_MAX_RESERVE_TOKENS, THINK_WRAP_MIN_MAX_TOKENS,
    VERIFY_COST_MAX_M,
};

use crate::harness::{
    check_close_f64, check_invariant, FaultConfig, SimClock, SimConfig, SimFailure, SimReport,
    SimRng,
};

const SUITE: &str = "sched_dst";

fn oracle_target_probs_f64(logits: &[f32], params: &SamplingParams) -> Vec<(usize, f64)> {
    let temp = if params.temperature <= 0.0 {
        1.0f64
    } else {
        params.temperature as f64
    };
    let mut scaled: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v as f64) / temp))
        .collect();
    scaled.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if params.top_k > 0 && params.top_k < scaled.len() {
        scaled.truncate(params.top_k);
    }
    let max_l = scaled[0].1;
    let mut exps: Vec<(usize, f64)> = scaled
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f64 = exps.iter().map(|&(_, e)| e).sum();
    for (_, p) in &mut exps {
        *p /= sum;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &exps {
            cum += p;
            keep += 1;
            if cum >= params.top_p as f64 {
                break;
            }
        }
        exps.truncate(keep.max(1));
        let renorm: f64 = exps.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut exps {
            *p /= renorm;
        }
    }
    exps
}

fn run_sampler_and_specinfer_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "sampler_and_lossless_specinfer";
    let mut rng = SimRng::new(seed ^ 0x5A11_0001);
    let mut checks = 0u64;

    let vocab = rng.range_usize(12, 64);
    let mut logits = vec![0.0f32; vocab];
    for v in &mut logits {
        *v = rng.signed_f32(3.0);
    }
    let best_a = rng.next_usize(vocab);
    let best_b = (best_a + 1 + rng.next_usize(vocab - 1)) % vocab;
    logits[best_a] = 10.0;
    logits[best_b] = 9.5;

    let mut s_rng = rng.next_u64() | 1;
    let greedy_tok = sample_token(&logits, &SamplingParams::default(), &mut s_rng);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        greedy_tok == best_a as i32,
        "greedy sampler selects exact argmax",
        || format!("got={greedy_tok} expected={best_a}"),
    )?;
    checks += 1;

    let topk_params = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 2,
        ..Default::default()
    };
    for step in 0..24u64 {
        let tok = sample_token(&logits, &topk_params, &mut s_rng);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 1,
            tok == best_a as i32 || tok == best_b as i32,
            "top_k=2 samples strictly within top 2 tokens",
            || format!("got={tok} allowed=[{best_a}, {best_b}]"),
        )?;
    }
    checks += 24;

    let prob_params = SamplingParams {
        temperature: 0.5 + rng.next_f32() * 1.2,
        top_p: if rng.chance(1, 2) { 1.0 } else { 0.85 },
        top_k: if rng.chance(1, 2) { 0 } else { 8 },
        max_tokens: 1,
        seed,
        stop_tokens: Vec::new(),
    };
    let got_probs = compute_target_probs(&logits, &prob_params);
    let ref_probs = oracle_target_probs_f64(&logits, &prob_params);
    let got_sum: f64 = got_probs.iter().map(|&(_, p)| p).sum();
    check_close_f64(
        SUITE,
        scenario,
        seed,
        25,
        "compute_target_probs normalization",
        got_sum,
        1.0,
        1e-6,
        1e-6,
    )?;
    let mut got_map = BTreeMap::new();
    for &(id, p) in &got_probs {
        got_map.insert(id, p);
    }
    for &(id, p_ref) in &ref_probs {
        let p_got = got_map.get(&id).copied().unwrap_or(0.0);
        check_close_f64(
            SUITE,
            scenario,
            seed,
            26,
            "compute_target_probs vs f64 oracle",
            p_got,
            p_ref,
            1e-5,
            1e-5,
        )?;
    }
    checks += 2;

    let target_logits = [
        1.5 + rng.next_f32(),
        0.5 + rng.next_f32(),
        rng.signed_f32(0.5),
        -0.5 + rng.signed_f32(0.4),
    ];
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        max_tokens: 1,
        seed,
        stop_tokens: Vec::new(),
    };
    let p_ref = compute_target_probs(&target_logits, &params);
    let mut p_full = [0.0f64; 4];
    for &(id, p) in &p_ref {
        p_full[id] = p;
    }
    let q_full = [0.20f64, 0.50, 0.30, 0.0];
    let accept_mass: f64 = (0..4).map(|i| p_full[i].min(q_full[i])).sum();
    let rem_mass: f64 = (0..4).map(|i| (p_full[i] - q_full[i]).max(0.0)).sum();
    for x in 0..4 {
        let exact = p_full[x].min(q_full[x])
            + if rem_mass > 0.0 {
                (1.0 - accept_mass) * (p_full[x] - q_full[x]).max(0.0) / rem_mass
            } else {
                0.0
            };
        check_close_f64(
            SUITE,
            scenario,
            seed,
            30,
            "analytical lossless SpecInfer marginal",
            exact,
            p_full[x],
            1e-12,
            1e-12,
        )?;
    }
    checks += 4;

    Ok(checks)
}

fn run_specinfer_monte_carlo(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "specinfer_stochastic_monte_carlo";
    let mut rng = SimRng::new(seed ^ 0x5DEC_7777);
    let target_logits = [2.0f32, 1.0, 0.2, -0.5];
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        max_tokens: 1,
        seed,
        stop_tokens: Vec::new(),
    };
    let p_ref = compute_target_probs(&target_logits, &params);
    let q_dist = vec![(0i32, 0.20f32), (1i32, 0.50f32), (2i32, 0.30f32)];

    let mut verify_rng = rng.next_u64() | 1;
    let mut counts = [0usize; 4];
    let trials = 24_000usize;
    for _ in 0..trials {
        let u = rng.next_f64();
        let mut acc = 0.0f64;
        let mut ytok = 2i32;
        for &(id, q) in &q_dist {
            acc += q as f64;
            if acc >= u {
                ytok = id;
                break;
            }
        }
        let cand = DraftCandidate {
            token_id: ytok,
            q_dist: q_dist.clone(),
        };
        let (_, out_tok) = specinfer_verify_step(&target_logits, &cand, &params, &mut verify_rng);
        check_invariant(
            SUITE,
            scenario,
            seed,
            0,
            (0..4).contains(&out_tok),
            "specinfer output token in vocab range",
            || format!("out_tok={out_tok}"),
        )?;
        counts[out_tok as usize] += 1;
    }
    for &(id, p_exp) in &p_ref {
        let p_emp = counts[id] as f64 / trials as f64;
        check_close_f64(
            SUITE,
            scenario,
            seed,
            1,
            &format!("specinfer empirical prob token {id}"),
            p_emp,
            p_exp,
            0.02,
            0.0,
        )?;
    }
    Ok(4)
}

struct SpyRunner {
    inner: MockModelRunner,
    seen_batches: Vec<Vec<(i32, usize)>>,
    commits: Vec<usize>,
}

impl ModelRunner for SpyRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn allocate_seq(&mut self, p: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(p)
    }
    fn reserve_positions(&mut self, s: &mut SeqKvState, n: usize) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(s, n)
    }
    fn commit_prefix(&mut self, s: &SeqKvState, full: &[i32]) {
        self.commits.push(full.len());
        self.inner.commit_prefix(s, full);
    }
    fn free_seq(&mut self, s: SeqKvState) {
        self.inner.free_seq(s);
    }
    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.seen_batches.push(
            positions
                .iter()
                .zip(seq_states.iter())
                .map(|(&p, s)| (p, s.swa_ring_id))
                .collect(),
        );
        self.inner
            .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
    }
}

fn run_chunked_prefill_swa_invariant(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "chunked_prefill_swa_window_guard";
    let mut rng = SimRng::new(seed ^ 0xC40C_0002);
    let len_a = rng.range_usize(540, 640);
    let len_b = rng.range_usize(520, 600);
    let max_a = rng.range_usize(5, 7);
    let req_b_prio = if (seed & 1) == 0 {
        Priority::Interactive
    } else {
        Priority::Batch
    };

    let spy = SpyRunner {
        inner: MockModelRunner::new(256, vec![10, 11, 12, 13, 14, 15], 99),
        seen_batches: Vec::new(),
        commits: Vec::new(),
    };
    let mut sched = Scheduler::new(
        spy,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 1024,
            prefill_chunk_size: 1024,
            interactive_batch_prefill_cap: 16,
        },
        Arc::new(EngineMetrics::default()),
    );

    let (tx_a, rx_a) = mpsc::channel();
    sched.submit(RequestSubmission {
        req_id: 1,
        priority: Priority::Interactive,
        prompt_tokens: (0..len_a as i32).collect(),
        sampling: SamplingParams {
            max_tokens: max_a,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_a,
    });
    sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "pure prefill step", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        sched.runner.seen_batches[0].len() == len_a,
        "pure single-seq prefill >512 runs in one contiguous batch",
        || format!("got={} expected={len_a}", sched.runner.seen_batches[0].len()),
    )?;
    let ring_a = sched.runner.seen_batches[0][0].1;

    let (tx_b, rx_b) = mpsc::channel();
    sched.submit(RequestSubmission {
        req_id: 2,
        priority: req_b_prio,
        prompt_tokens: (1000..1000 + len_b as i32).collect(),
        sampling: SamplingParams {
            max_tokens: 2,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_b,
    });
    let mut tick = 1u64;
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "mixed prefill step", e))?;
        tick += 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            tick < 1000,
            "bounded scheduler progress",
            || "exceeded 1000 steps in chunked prefill scenario".to_string(),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        rx_a.try_iter().count() == max_a && rx_b.try_iter().count() == 2,
        "exact output token count for mixed decode+prefill",
        || format!("max_a={max_a}"),
    )?;

    let mut mixed_batches = 0usize;
    for (bi, batch) in sched.runner.seen_batches[1..].iter().enumerate() {
        let has_req1 = batch.iter().any(|&(_, r)| r == ring_a);
        let prefill_pos: Vec<i32> = batch
            .iter()
            .filter(|&&(_, r)| r != ring_a)
            .map(|&(p, _)| p)
            .collect();
        if has_req1 && !prefill_pos.is_empty() {
            mixed_batches += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                bi as u64 + 1,
                batch.len() <= 256,
                "mixed decode+prefill batch stays <= 256",
                || format!("batch.len()={}", batch.len()),
            )?;
            if req_b_prio == Priority::Batch {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    bi as u64 + 1,
                    prefill_pos.len() <= 16,
                    "mixed batch enforces interactive_batch_prefill_cap",
                    || format!("prefill_len={}", prefill_pos.len()),
                )?;
            }
            let has_below = prefill_pos.iter().any(|&p| p < 512);
            let has_above = prefill_pos.iter().any(|&p| p >= 512);
            check_invariant(
                SUITE,
                scenario,
                seed,
                bi as u64 + 1,
                !(has_below && has_above),
                "mixed batch never wraps SWA window=512 boundary",
                || format!("prefill_pos={prefill_pos:?}"),
            )?;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        mixed_batches >= 1,
        "mixed decode+prefill batches were exercised",
        || format!("mixed_batches={mixed_batches}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        !sched.runner.commits.is_empty(),
        "prefix commit invoked",
        || "no prefix commits recorded".to_string(),
    )?;

    let pack_n = rng.range_usize(2, 5);
    let pack_len = rng.range_usize(24, 48);
    let mut s2 = Scheduler::new(
        SpyRunner {
            inner: MockModelRunner::new(256, vec![10], 99),
            seen_batches: Vec::new(),
            commits: Vec::new(),
        },
        SchedulerConfig {
            max_slots: 8,
            max_batch_tokens: 1024,
            prefill_chunk_size: 1024,
            interactive_batch_prefill_cap: 16,
        },
        Arc::new(EngineMetrics::default()),
    );
    let mut rxs = Vec::new();
    for rid in 1..=(pack_n as u64) {
        let (tx, rx) = mpsc::channel();
        rxs.push(rx);
        s2.submit(RequestSubmission {
            req_id: rid,
            priority: Priority::Interactive,
            prompt_tokens: vec![rid as i32; pack_len],
            sampling: SamplingParams {
                max_tokens: 1,
                stop_tokens: vec![99],
                ..Default::default()
            },
            tx,
        });
    }
    s2.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, tick + 1, "packed prefill step", e))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick + 1,
        s2.runner.seen_batches[0].len() == pack_n * pack_len,
        "concurrent short prompts pack into one batch",
        || format!("got={} expected={}", s2.runner.seen_batches[0].len(), pack_n * pack_len),
    )?;
    Ok(6)
}

struct ChaosSpecRunner {
    inner: MockModelRunner,
    rng: SimRng,
    reply: Vec<i32>,
    reject_pct: u8,
    rollbacks: Vec<(usize, usize)>,
}

impl ModelRunner for ChaosSpecRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(prompt_tokens)
    }
    fn reserve_positions(&mut self, seq: &mut SeqKvState, add_tokens: usize) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(seq, add_tokens)
    }
    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }
    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }
    fn draft_tokens(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        let k = self.rng.range_usize(1, max_draft.clamp(1, 6));
        let start_idx = self
            .reply
            .iter()
            .position(|&t| t == anchor_tok)
            .map(|i| i + 1)
            .unwrap_or(0);
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let correct_tok = self
                .reply
                .get(start_idx + i)
                .copied()
                .unwrap_or(self.inner.eos_token);
            let tok = if self.rng.chance(self.reject_pct as u64, 100) {
                (correct_tok + 137) % (self.inner.vocab as i32)
            } else {
                correct_tok
            };
            out.push(DraftCandidate {
                token_id: tok,
                q_dist: Vec::new(),
            });
        }
        Ok(out)
    }
    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        all_swa_slots: &[usize],
        rollback_from: usize,
    ) -> Result<(), String> {
        self.rollbacks.push((new_len, all_swa_slots.len() - rollback_from));
        self.inner.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }
    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.inner
            .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
    }
}

fn run_speculative_rollback_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "speculative_verify_and_rollback_oracle";
    let mut rng = SimRng::new(seed ^ 0x5DEC_0003);
    let faults = FaultConfig::for_seed(seed);

    let reply_len = rng.range_usize(6, 20);
    let eos = 250i32;
    let reply: Vec<i32> = (0..reply_len).map(|i| 10 + (i as i32 * 3) % 200).collect();
    let prompt_len = rng.range_usize(3, 35);
    let prompt: Vec<i32> = (0..prompt_len).map(|i| 1 + (i as i32 % 50)).collect();
    let max_tokens = rng.range_usize(4, reply_len + 2);

    let mut oracle_sched = Scheduler::new(
        MockModelRunner::new(256, reply.clone(), eos),
        SchedulerConfig::default(),
        Arc::new(EngineMetrics::default()),
    );
    let (tx_o, rx_o) = mpsc::channel();
    oracle_sched.submit(RequestSubmission {
        req_id: 1,
        priority: Priority::Interactive,
        prompt_tokens: prompt.clone(),
        sampling: SamplingParams {
            max_tokens,
            stop_tokens: vec![eos],
            ..Default::default()
        },
        tx: tx_o,
    });
    while oracle_sched.has_work() {
        oracle_sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "oracle step", e))?;
    }
    let oracle_toks: Vec<i32> = rx_o.try_iter().filter_map(|d| d.token_id).collect();

    let spec_runner = ChaosSpecRunner {
        inner: MockModelRunner::new(256, reply.clone(), eos),
        rng: rng.fork(0xBB),
        reply,
        reject_pct: faults.reject_draft_pct,
        rollbacks: Vec::new(),
    };
    let metrics = Arc::new(EngineMetrics::default());
    let mut spec_sched = Scheduler::new(spec_runner, SchedulerConfig::default(), Arc::clone(&metrics));
    let (tx_s, rx_s) = mpsc::channel();
    spec_sched.submit(RequestSubmission {
        req_id: 2,
        priority: Priority::Interactive,
        prompt_tokens: prompt,
        sampling: SamplingParams {
            max_tokens,
            stop_tokens: vec![eos],
            ..Default::default()
        },
        tx: tx_s,
    });
    let mut tick = 0u64;
    while spec_sched.has_work() {
        spec_sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, tick, "spec step", e))?;
        tick += 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            tick < 500,
            "bounded spec progress",
            || "spec scheduler exceeded 500 steps".to_string(),
        )?;
    }
    let spec_toks: Vec<i32> = rx_s.try_iter().filter_map(|d| d.token_id).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        spec_toks == oracle_toks,
        "speculative decode output is bit-identical to non-speculative oracle",
        || format!("spec={spec_toks:?} oracle={oracle_toks:?}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        spec_sched.runner.inner.kv_pool.free_dsa_blocks()
            + spec_sched.runner.inner.kv_pool.radix.num_cached_blocks()
            == spec_sched.runner.inner.kv_pool.max_dsa_blocks
            && spec_sched.runner.inner.kv_pool.free_swa_rings()
                == spec_sched.runner.inner.kv_pool.max_swa_rings,
        "zero DSA/SWA leaks after speculative verify and rollback",
        || {
            format!(
                "free_dsa={} cached={} max_dsa={} free_swa={}",
                spec_sched.runner.inner.kv_pool.free_dsa_blocks(),
                spec_sched.runner.inner.kv_pool.radix.num_cached_blocks(),
                spec_sched.runner.inner.kv_pool.max_dsa_blocks,
                spec_sched.runner.inner.kv_pool.free_swa_rings(),
            )
        },
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        metrics.spec_accepted_tokens_total.load(Ordering::Relaxed)
            <= metrics.spec_draft_tokens_total.load(Ordering::Relaxed),
        "accepted draft tokens <= proposed draft tokens",
        || {
            format!(
                "accepted={} drafted={}",
                metrics.spec_accepted_tokens_total.load(Ordering::Relaxed),
                metrics.spec_draft_tokens_total.load(Ordering::Relaxed),
            )
        },
    )?;
    Ok(4)
}

fn run_oom_abort_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "kv_oom_clean_abort_no_spin_no_leak";
    let mut rng = SimRng::new(seed ^ 0x0011_0004);
    let pool_blocks = rng.range_usize(2, 6);
    let max_rings = rng.range_usize(2, 4);
    let mut runner = MockModelRunner::new(256, vec![11, 12], 99);
    runner.kv_pool = PagedKvPool::new(
        runner.kv_pool.is_swa.clone(),
        512,
        KvDtype::Q8,
        pool_blocks,
        max_rings,
    );
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig::default(),
        Arc::new(EngineMetrics::default()),
    );
    let oversized_len = (pool_blocks + rng.range_usize(2, 6)) * 16;
    let (tx, rx) = mpsc::channel();
    sched.submit(RequestSubmission {
        req_id: 42,
        priority: Priority::Interactive,
        prompt_tokens: (1..=oversized_len as i32).collect(),
        sampling: SamplingParams {
            max_tokens: 4,
            ..Default::default()
        },
        tx,
    });
    let res = sched.step();
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        res.as_ref().err().map_or(false, |e| e.contains("PagedKvPool")),
        "oversized prompt fails cleanly with PagedKvPool OOM error",
        || format!("res={res:?}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        !sched.has_work(),
        "aborted OOM request does not spin in scheduler",
        || "sched.has_work() remained true after OOM".to_string(),
    )?;
    let deltas: Vec<StepDelta> = rx.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        deltas.len() == 1 && deltas[0].finished && deltas[0].finish_reason == Some(FinishReason::Length),
        "OOM emits terminal FinishReason::Length delta",
        || format!("deltas={deltas:?}"),
    )?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        sched.runner.kv_pool.free_dsa_blocks() == pool_blocks
            && sched.runner.kv_pool.free_swa_rings() == max_rings,
        "OOM abort leaks zero DSA blocks or SWA rings",
        || {
            format!(
                "free_dsa={} exp={pool_blocks} free_swa={} exp={max_rings}",
                sched.runner.kv_pool.free_dsa_blocks(),
                sched.runner.kv_pool.free_swa_rings(),
            )
        },
    )?;
    Ok(4)
}

struct TrackedReq {
    req_id: u64,
    priority: Priority,
    max_tokens: usize,
    stop_tokens: Vec<i32>,
    rx: Option<Receiver<StepDelta>>,
    emitted: Vec<i32>,
    finished: bool,
    finish_reason: Option<FinishReason>,
    cached_tokens: usize,
    oom_aborted: bool,
}

fn run_chaotic_continuous_batching_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "chaotic_continuous_batching_dst";
    let mut rng = SimRng::new(seed);
    let faults = FaultConfig::for_seed(seed);
    let mut clock = SimClock::new();

    let max_slots = rng.range_usize(2, 6);
    let pool_blocks = rng.range_usize(12, 48);
    let mut runner = MockModelRunner::new(512, vec![10, 11, 12, 13, 14, 15, 16, 17], 99);
    runner.kv_pool = PagedKvPool::new(
        runner.kv_pool.is_swa.clone(),
        512,
        KvDtype::Q8,
        pool_blocks,
        max_slots + 2,
    );
    let metrics = Arc::new(EngineMetrics::default());
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots,
            max_batch_tokens: rng.range_usize(8, 64),
            prefill_chunk_size: rng.range_usize(8, 32),
            interactive_batch_prefill_cap: rng.range_usize(2, 8),
        },
        Arc::clone(&metrics),
    );

    let shared_prefix: Vec<i32> = (1..=32).collect();
    let mut next_req_id = 1u64;
    let mut tracked: BTreeMap<u64, TrackedReq> = BTreeMap::new();
    let mut saw_interactive_priority = false;
    let mut prev_cached_total = 0u64;
    let mut checks = 0u64;
    let mut trace_hash = seed;

    let arrival_ticks = (ticks / 2).max(16);
    for _ in 0..arrival_ticks {
        let tick = clock.step();

        if tracked.len() < 48 && (tracked.is_empty() || rng.chance(3, 5)) {
            let rid = next_req_id;
            next_req_id += 1;
            let priority = if rng.chance(1, 2) {
                Priority::Interactive
            } else {
                Priority::Batch
            };
            let prompt = if rng.chance(1, 2) {
                let mut p = shared_prefix.clone();
                let tail = rng.range_usize(1, 20);
                for _ in 0..tail {
                    p.push(rng.range_i32(200, 450));
                }
                p
            } else {
                let len = rng.range_usize(3, 56);
                (0..len).map(|_| rng.range_i32(1, 450)).collect()
            };
            let max_tokens = rng.range_usize(1, 8);
            let stop_tokens = if rng.chance(1, 3) { vec![99, 13] } else { vec![99] };
            let (tx, rx) = mpsc::channel();
            sched.submit(RequestSubmission {
                req_id: rid,
                priority,
                prompt_tokens: prompt,
                sampling: SamplingParams {
                    max_tokens,
                    stop_tokens: stop_tokens.clone(),
                    seed: seed ^ rid,
                    ..Default::default()
                },
                tx,
            });
            tracked.insert(
                rid,
                TrackedReq {
                    req_id: rid,
                    priority,
                    max_tokens,
                    stop_tokens,
                    rx: Some(rx),
                    emitted: Vec::new(),
                    finished: false,
                    finish_reason: None,
                    cached_tokens: 0,
                    oom_aborted: false,
                },
            );
        }

        if rng.chance(faults.cancel_pct as u64, 200) {
            let live_ids: Vec<u64> = tracked
                .values()
                .filter(|r| !r.finished && r.rx.is_some())
                .map(|r| r.req_id)
                .collect();
            if !live_ids.is_empty() {
                let victim = live_ids[rng.next_usize(live_ids.len())];
                if let Some(tr) = tracked.get_mut(&victim) {
                    tr.rx = None;
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(victim);
                }
            }
        }

        if sched.has_work() {
            match sched.step() {
                Ok(n_tok) => {
                    trace_hash = trace_hash.wrapping_mul(31).wrapping_add(n_tok as u64);
                }
                Err(e) => {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        e.contains("PagedKvPool"),
                        "only expected step error under pressure is PagedKvPool OOM",
                        || format!("unexpected step error: {e}"),
                    )?;
                    for tr in tracked.values_mut() {
                        if let Some(ref rx) = tr.rx {
                            for d in rx.try_iter() {
                                if let Some(tok) = d.token_id {
                                    tr.emitted.push(tok);
                                }
                                if d.finished {
                                    tr.finished = true;
                                    tr.finish_reason = d.finish_reason;
                                    if tr.emitted.len() < tr.max_tokens {
                                        tr.oom_aborted = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for tr in tracked.values_mut() {
            if let Some(ref rx) = tr.rx {
                for d in rx.try_iter() {
                    check_invariant(
                        SUITE,
                        scenario,
                        seed,
                        tick,
                        !tr.finished,
                        "no deltas delivered after finished==true",
                        || format!("req_id={} extra delta={d:?}", tr.req_id),
                    )?;
                    if tr.emitted.is_empty() {
                        tr.cached_tokens = d.cached_tokens;
                    }
                    if let Some(tok) = d.token_id {
                        tr.emitted.push(tok);
                        trace_hash = trace_hash.wrapping_mul(31).wrapping_add(tok as u64);
                    }
                    if d.finished {
                        tr.finished = true;
                        tr.finish_reason = d.finish_reason;
                        if d.token_id.is_none() && tr.emitted.len() < tr.max_tokens {
                            tr.oom_aborted = true;
                        }
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                tr.emitted.len() <= tr.max_tokens,
                "emitted tokens never exceed max_tokens",
                || format!("req={} emitted={} max={}", tr.req_id, tr.emitted.len(), tr.max_tokens),
            )?;
        }

        if metrics.interactive_steps_total.load(Ordering::Relaxed) > 0 {
            saw_interactive_priority = true;
        }
        let cur_cached = metrics.cached_tokens_total.load(Ordering::Relaxed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            cur_cached >= prev_cached_total,
            "cached_tokens_total metric is monotonic",
            || format!("cur={cur_cached} prev={prev_cached_total}"),
        )?;
        prev_cached_total = cur_cached;
        checks += 1;
    }

    let mut drain_steps = 0u64;
    while sched.has_work() {
        let tick = clock.step();
        drain_steps += 1;
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            drain_steps <= 2000,
            "scheduler drains within bounded steps (no deadlock/starvation)",
            || format!("still has_work after {drain_steps} drain steps"),
        )?;
        if let Err(e) = sched.step() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                tick,
                e.contains("PagedKvPool"),
                "drain error must be PagedKvPool OOM",
                || format!("unexpected drain error: {e}"),
            )?;
        }
        for tr in tracked.values_mut() {
            if let Some(ref rx) = tr.rx {
                for d in rx.try_iter() {
                    if tr.emitted.is_empty() {
                        tr.cached_tokens = d.cached_tokens;
                    }
                    if let Some(tok) = d.token_id {
                        tr.emitted.push(tok);
                    }
                    if d.finished {
                        tr.finished = true;
                        tr.finish_reason = d.finish_reason;
                        if d.token_id.is_none() && tr.emitted.len() < tr.max_tokens {
                            tr.oom_aborted = true;
                        }
                    }
                }
            }
        }
    }

    let end_tick = clock.now();
    let mut completed_set = BTreeSet::new();
    for tr in tracked.values() {
        if tr.rx.is_some() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                end_tick,
                tr.finished,
                "every non-cancelled request terminates cleanly",
                || format!("req_id={} priority={:?} did not finish", tr.req_id, tr.priority),
            )?;
            if !tr.oom_aborted && tr.finish_reason == Some(FinishReason::Length) {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    end_tick,
                    tr.emitted.len() == tr.max_tokens,
                    "non-OOM Length completion produces exact max_tokens",
                    || format!("req={} emitted={} max={}", tr.req_id, tr.emitted.len(), tr.max_tokens),
                )?;
            }
            if tr.finish_reason == Some(FinishReason::Stop) {
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    end_tick,
                    tr.emitted
                        .last()
                        .map_or(true, |last| tr.stop_tokens.contains(last) || *last == 99),
                    "Stop finish reason corresponds to stop token",
                    || format!("req={} emitted={:?} stops={:?}", tr.req_id, tr.emitted, tr.stop_tokens),
                )?;
            }
            completed_set.insert(tr.req_id);
        }
    }

    let any_interactive = tracked.values().any(|r| r.priority == Priority::Interactive);
    if any_interactive {
        check_invariant(
            SUITE,
            scenario,
            seed,
            end_tick,
            saw_interactive_priority,
            "interactive steps counter advances when interactive requests run",
            || "interactive_steps_total remained 0".to_string(),
        )?;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        sched.runner.kv_pool.free_dsa_blocks() + sched.runner.kv_pool.radix.num_cached_blocks()
            == sched.runner.kv_pool.max_dsa_blocks
            && sched.runner.kv_pool.free_swa_rings() == sched.runner.kv_pool.max_swa_rings,
        "zero DSA/SWA leaks after full scheduler drain",
        || {
            format!(
                "free_dsa={} cached={} max_dsa={} free_swa={} max_swa={}",
                sched.runner.kv_pool.free_dsa_blocks(),
                sched.runner.kv_pool.radix.num_cached_blocks(),
                sched.runner.kv_pool.max_dsa_blocks,
                sched.runner.kv_pool.free_swa_rings(),
                sched.runner.kv_pool.max_swa_rings,
            )
        },
    )?;

    let prom = metrics.render_prometheus();
    check_invariant(
        SUITE,
        scenario,
        seed,
        end_tick,
        prom.contains("ti_requests_total") && prom.contains("ti_generation_tokens_total"),
        "prometheus metrics rendering contains core counters",
        || format!("prom len={}", prom.len()),
    )?;

    let (tx_follow, rx_follow) = mpsc::channel();
    let mut follow_prompt = shared_prefix.clone();
    follow_prompt.extend([500, 501, 502]);
    let had_cached_shared = sched
        .runner
        .kv_pool
        .radix
        .missing_swa_blocks(&shared_prefix)
        .len()
        < 2
        || sched.runner.kv_pool.radix.num_cached_blocks() > 0;
    sched.submit(RequestSubmission {
        req_id: next_req_id,
        priority: Priority::Interactive,
        prompt_tokens: follow_prompt,
        sampling: SamplingParams {
            max_tokens: 2,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_follow,
    });
    while sched.has_work() {
        let _ = sched.step();
    }
    let follow_deltas: Vec<StepDelta> = rx_follow.try_iter().collect();
    if had_cached_shared && !follow_deltas.is_empty() {
        trace_hash = trace_hash
            .wrapping_mul(31)
            .wrapping_add(follow_deltas[0].cached_tokens as u64);
    }

    checks += completed_set.len() as u64 + 4;
    Ok((checks, trace_hash))
}

fn run_exact_priority_and_radix_scenario(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "priority_overtake_and_exact_radix_reuse";
    let runner = MockModelRunner::new(1024, vec![10, 11, 12], 99);
    let metrics = Arc::new(EngineMetrics::default());
    let mut sched = Scheduler::new(
        runner,
        SchedulerConfig {
            max_slots: 4,
            max_batch_tokens: 8,
            prefill_chunk_size: 8,
            interactive_batch_prefill_cap: 2,
        },
        Arc::clone(&metrics),
    );

    let (tx_b, rx_b) = mpsc::channel();
    sched.submit(RequestSubmission {
        req_id: 1,
        priority: Priority::Batch,
        prompt_tokens: (1..41).collect(),
        sampling: SamplingParams {
            max_tokens: 4,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_b,
    });
    let (tx_i, rx_i) = mpsc::channel();
    sched.submit(RequestSubmission {
        req_id: 2,
        priority: Priority::Interactive,
        prompt_tokens: vec![5, 6, 7],
        sampling: SamplingParams {
            max_tokens: 3,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_i,
    });
    let mut interactive_finish_step = None;
    let mut batch_finish_step = None;
    let mut step = 0u64;
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "step", e))?;
        step += 1;
        if interactive_finish_step.is_none()
            && rx_i.try_iter().any(|d| d.finished)
        {
            interactive_finish_step = Some(step);
        }
        if batch_finish_step.is_none()
            && rx_b.try_iter().any(|d| d.finished)
        {
            batch_finish_step = Some(step);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        step,
        interactive_finish_step.is_some()
            && batch_finish_step.is_some()
            && interactive_finish_step <= batch_finish_step,
        "Interactive request overtakes Batch prefill and completes first",
        || format!("i_step={interactive_finish_step:?} b_step={batch_finish_step:?}"),
    )?;

    let (tx_c, rx_c) = mpsc::channel();
    let mut prompt_c: Vec<i32> = (1..33).collect();
    prompt_c.extend([500, 501, 502]);
    sched.submit(RequestSubmission {
        req_id: 3,
        priority: Priority::Interactive,
        prompt_tokens: prompt_c,
        sampling: SamplingParams {
            max_tokens: 2,
            stop_tokens: vec![99],
            ..Default::default()
        },
        tx: tx_c,
    });
    while sched.has_work() {
        sched.step().map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "follow step", e))?;
    }
    let c_events: Vec<StepDelta> = rx_c.try_iter().collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        step + 1,
        c_events.len() == 2
            && c_events[0].cached_tokens == 32
            && metrics.cached_tokens_total.load(Ordering::Relaxed) >= 32,
        "follow-up request hits exact 32-token radix cache",
        || format!("c_events={c_events:?}"),
    )?;
    Ok(3)
}

fn run_wave8a_compact_logits_and_controllers_diff(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "wave8a_compact_logits_entropy_and_spec_controllers";
    let mut rng = SimRng::new(seed ^ 0x5A8A_0001);
    let mut checks = 0u64;

    let vocab = rng.range_usize(32, 128);
    let mut logits = vec![0.0f32; vocab];
    for v in &mut logits {
        *v = rng.signed_f32(4.0);
    }
    let hot = rng.next_usize(vocab);
    logits[hot] = 8.5;

    let configs = [
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 16,
            ..Default::default()
        },
        SamplingParams {
            temperature: 1.2,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 1,
            ..Default::default()
        },
    ];
    let compact_all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();

    for (ci, params) in configs.iter().enumerate() {
        let mut r1 = seed ^ ((ci as u64 + 1) * 0x9E37_79B9);
        let mut r2 = r1;
        let mut r3 = r1;
        let t_full = sample_token(&logits, params, &mut r1);
        let (t_ent, ent) = sample_token_with_entropy(&logits, params, &mut r2);
        let t_cmp = sample_token_compact(&compact_all, params, &mut r3);
        let p_full = compute_target_probs(&logits, params);
        let p_cmp = compute_target_probs_compact(&compact_all, params);

        let probs_match = p_full.len() == p_cmp.len()
            && p_full
                .iter()
                .zip(p_cmp.iter())
                .all(|(&(i1, v1), &(i2, v2))| i1 == i2 && (v1 - v2).abs() <= 1e-12);
        let ent_ok = if params.temperature <= 0.0 || params.top_k == 1 {
            ent < 0.0
        } else {
            let ref_ent = probs_entropy_nats(&p_full);
            ent.is_finite() && (ent - ref_ent).abs() <= 1e-4
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            ci as u64,
            t_full == t_ent && t_full == t_cmp && r1 == r2 && probs_match && ent_ok,
            "sample_token_with_entropy and compact logit helpers match full-vocab reference bit-for-bit",
            || format!("ci={ci} t=({t_full},{t_ent},{t_cmp}) pm={probs_match} ent={ent} ent_ok={ent_ok}"),
        )?;
        checks += 1;
    }

    let full_ent = TargetEntropyGate::logits_entropy_nats(&logits, 0.9);
    let p_full_all = compute_target_probs(
        &logits,
        &SamplingParams {
            temperature: 0.9,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        },
    );
    let p_ent = probs_entropy_nats(&p_full_all);
    check_close_f64(
        SUITE,
        scenario,
        seed,
        10,
        "logits_entropy_nats matches probs_entropy_nats",
        full_ent as f64,
        p_ent as f64,
        1e-4,
        1e-4,
    )?;

    let priors: [f32; VERIFY_COST_MAX_M + 1] = [0.0, 1.0, 1.32, 1.58, 1.85, 2.10, 2.35, 2.60, 2.85];
    let mut tracker = LiveVerifyCostTracker::new(33.5, priors, 3.0);
    for _ in 0..5 {
        tracker.observe_verify_ms(1, 32.0 + rng.next_f32() * 2.0);
        tracker.observe_verify_ms(2, 42.0 + rng.next_f32() * 2.0);
        tracker.observe_verify_ms(4, 60.0 + rng.next_f32() * 3.0);
        tracker.observe_draft_ms(2.2 + rng.next_f32() * 0.5);
    }
    let mut mono_ok = true;
    for m in 2..=VERIFY_COST_MAX_M {
        if tracker.cost_ms(m) + 1e-4 < tracker.cost_ms(m - 1) * 1.02 {
            mono_ok = false;
        }
    }
    let be = tracker.j1_break_even_prob(false);
    let best_k_hi = tracker.choose_post_draft_k(&[0.92, 0.88, 0.84, 0.10], 1.0);
    let best_k_lo = tracker.choose_post_draft_k(&[0.05, 0.95], 1.0);
    let pre_yes = tracker.should_draft_pre_check(0.85, 3, true);
    let pre_no = tracker.should_draft_pre_check(0.05, 3, true);
    let b_min = tracker.batched_k1_min_accept(4, 1.2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        11,
        mono_ok
            && (0.05..=0.98).contains(&be)
            && best_k_hi >= 2
            && best_k_hi <= 3
            && best_k_lo == 0
            && pre_yes
            && !pre_no
            && (0.35..=0.96).contains(&b_min),
        "LiveVerifyCostTracker preserves strict cost monotonicity and ROI-optimal k decisions",
        || format!("mono={mono_ok} be={be} k_hi={best_k_hi} k_lo={best_k_lo} b_min={b_min}"),
    )?;

    let mut cal = OnlineConfCalibrator::default();
    for _ in 0..10 {
        cal.observe(&[0.9, 0.8], 0);
    }
    let f_lo = cal.factor();
    let mut cal_hi = OnlineConfCalibrator::default();
    for _ in 0..10 {
        cal_hi.observe(&[0.4, 0.4], 2);
    }
    let f_hi = cal_hi.factor();
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        (0.65..=1.15).contains(&f_lo)
            && (0.65..=1.15).contains(&f_hi)
            && f_lo < 0.9
            && f_hi > 1.05,
        "OnlineConfCalibrator adapts downward on overconfidence, upward on underconfidence, clamped [0.65, 1.15]",
        || format!("f_lo={f_lo} f_hi={f_hi}"),
    )?;
    checks += 3;
    Ok(checks)
}

fn oracle_post_draft_k_f64(
    tracker: &LiveVerifyCostTracker,
    confs: &[f32],
    cal: f32,
    draft_ms: f32,
    sunk_ms: f32,
) -> (usize, [f64; VERIFY_COST_MAX_M]) {
    let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
    let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
        draft_ms as f64
    } else {
        0.0
    };
    let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
        sunk_ms as f64
    } else {
        0.0
    };
    let mut rates = [0.0f64; VERIFY_COST_MAX_M];
    rates[0] = 1.0f64 / (tracker.cost_ms(1) as f64 + s_ms);
    let mut best_k = 0usize;
    let mut best_rate = rates[0];
    let mut surv = 1.0f64;
    let mut etok = 1.0f64;
    for (i, &raw) in confs.iter().take(k_max).enumerate() {
        let p = if raw.is_finite() {
            ((raw * cal).clamp(0.0, 0.99)) as f64
        } else {
            0.0
        };
        surv *= p;
        etok += surv;
        let k = i + 1;
        let rate = etok / (tracker.cost_ms(1 + k) as f64 + d_ms);
        rates[k] = rate;
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    (best_k, rates)
}

fn run_wave9a_spec_controllers_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "wave9a_renewal_reward_j1_abort_and_conf_cal_floor_dst";
    let mut rng = SimRng::new(seed ^ 0x5A9A_C0DE);
    let mut checks = 0u64;

    let priors: [f32; VERIFY_COST_MAX_M + 1] = [0.0, 1.0, 1.32, 1.58, 1.85, 2.10, 2.35, 2.60, 2.85];
    let mut tracker = LiveVerifyCostTracker::new(31.0, priors, 3.0);
    let live_ms = [0.0f32, 31.0, 41.0, 50.0, 60.0, 68.0, 76.0];
    for _ in 0..8 {
        for m in 1..=6 {
            tracker.observe_verify_ms(m, live_ms[m]);
        }
        tracker.observe_draft_ms(3.0);
    }

    let confs_mid = [0.78f32, 0.78, 0.78, 0.75, 0.72];
    let k_sunk = tracker.choose_post_draft_k_with_draft_ms(&confs_mid, 1.0, 3.0, 3.0);
    let k_unsunk = tracker.choose_post_draft_k_with_draft_ms(&confs_mid, 1.0, 3.0, 0.0);
    let k_nan = tracker.choose_post_draft_k_with_draft_ms(
        &[0.85, f32::NAN, 0.95],
        1.0,
        f32::NAN,
        -2.0,
    );
    let k_empty = tracker.choose_post_draft_k_with_draft_ms(&[], 1.0, 3.0, 3.0);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        k_sunk >= 2 && k_sunk >= k_unsunk && k_nan == 1 && k_empty == 0,
        "choose_post_draft_k_with_draft_ms preserves multi-token spec under sunk draft_ms and handles NaN/neg/empty inputs",
        || format!("k_sunk={k_sunk} k_unsunk={k_unsunk} k_nan={k_nan} k_empty={k_empty}"),
    )?;
    checks += 1;

    for case_i in 0..24u64 {
        let len = rng.range_usize(1, 8);
        let mut confs = Vec::with_capacity(len);
        for _ in 0..len {
            let v = if rng.chance(1, 16) {
                f32::NAN
            } else {
                rng.next_f32() * 1.05
            };
            confs.push(v);
        }
        let cal = CONF_CAL_MIN_FACTOR + rng.next_f32() * (CONF_CAL_MAX_FACTOR - CONF_CAL_MIN_FACTOR);
        let draft_ms = rng.next_f32() * 6.0;
        let sunk_ms = rng.next_f32() * draft_ms;
        let got = tracker.choose_post_draft_k_with_draft_ms(&confs, cal, draft_ms, sunk_ms);
        let (exp, rates) = oracle_post_draft_k_f64(&tracker, &confs, cal, draft_ms, sunk_ms);
        let legacy = tracker.choose_post_draft_k(&confs, cal);
        let zero_d = tracker.choose_post_draft_k_with_draft_ms(&confs, cal, 0.0, 0.0);
        let k_s = tracker.choose_post_draft_k_with_draft_ms(&confs, cal, draft_ms, draft_ms);
        let k_u = tracker.choose_post_draft_k_with_draft_ms(&confs, cal, draft_ms, 0.0);
        let rate_ok = got <= confs.len().min(VERIFY_COST_MAX_M - 1)
            && (got == exp || (rates[exp] - rates[got]).abs() < 1e-6);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + case_i,
            rate_ok && legacy == zero_d && k_s >= k_u,
            "choose_post_draft_k_with_draft_ms matches pure-f64 renewal-reward oracle and is non-decreasing in sunk_ms",
            || format!("case={case_i} got={got} exp={exp} rg={:.6} re={:.6} leg={legacy} z={zero_d} ks={k_s} ku={k_u}", rates[got], rates[exp]),
        )?;
    }
    checks += 1;

    let mut eg1 = TargetEntropyGate::default();
    for _ in 0..3 {
        eg1.observe_j1_abort();
    }
    let c_ab = eg1.consecutive_j1_aborts;
    let ema_ab = eg1.j1_abort_ema;
    let r1 = eg1.recommend_k_req(3, 5);
    let cd1 = eg1.cooldown_rem;
    let r2 = eg1.recommend_k_req(3, 5);
    let cd2 = eg1.cooldown_rem;
    let r3 = eg1.recommend_k_req(3, 5);
    eg1.observe_j1_abort();
    eg1.observe_j1_pass();
    let pass_cleared = eg1.consecutive_j1_aborts == 0;
    eg1.observe_j1_abort();
    eg1.observe_spec_outcome(2, 1);
    let spec_cleared = eg1.consecutive_j1_aborts == 0;
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        c_ab == 3
            && ema_ab > 0.50
            && r1 == 0
            && cd1 == 1
            && r2 == 0
            && cd2 == 0
            && r3 >= 1
            && pass_cleared
            && spec_cleared,
        "TargetEntropyGate::observe_j1_abort triggers exact 2-step 0-ms skip on 3 consecutive aborts and recovers automatically",
        || format!("c_ab={c_ab} ema={ema_ab:.3} r=({r1},{r2},{r3}) cd=({cd1},{cd2}) clr=({pass_cleared},{spec_cleared})"),
    )?;

    let mut eg2 = TargetEntropyGate::default();
    for _ in 0..4 {
        eg2.observe_entropy(2.40);
    }
    eg2.observe_j1_abort();
    eg2.observe_j1_abort();
    eg2.observe_j1_pass();
    eg2.observe_j1_abort();
    eg2.observe_j1_abort();
    let pre_ema = eg2.j1_abort_ema;
    let h1 = eg2.recommend_k_req(3, 5);
    let h2 = eg2.recommend_k_req(3, 5);
    let post_ema = eg2.j1_abort_ema;
    let h3 = eg2.recommend_k_req(3, 5);
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        pre_ema > 0.55 && h1 == 0 && h2 == 0 && post_ema < pre_ema && h3 >= 1,
        "TargetEntropyGate skips 2 steps when ema_entropy>2.2 and j1_abort_ema>0.55, decays abort EMA, and recovers",
        || format!("pre={pre_ema:.3} post={post_ema:.3} h=({h1},{h2},{h3})"),
    )?;
    checks += 2;

    let mut cal_over = OnlineConfCalibrator::default();
    for _ in 0..32 {
        cal_over.observe(&[0.98, 0.98], 0);
    }
    let mut cal_under = OnlineConfCalibrator::default();
    for _ in 0..32 {
        cal_under.observe(&[0.25, 0.25], 2);
    }
    let f_min = cal_over.factor();
    let f_max = cal_under.factor();
    check_invariant(
        SUITE,
        scenario,
        seed,
        42,
        (CONF_CAL_MIN_FACTOR - 0.80).abs() < 1e-6
            && (CONF_CAL_MAX_FACTOR - 1.15).abs() < 1e-6
            && (f_min - CONF_CAL_MIN_FACTOR).abs() < 1e-6
            && (f_max - CONF_CAL_MAX_FACTOR).abs() < 1e-6,
        "OnlineConfCalibrator clamps strictly to Wave-9 [0.80, 1.15] bounds under extreme over/under-confidence",
        || format!("f_min={f_min} f_max={f_max}"),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave8a_suffix_drafter_and_lossless_mc_dst(
    seed: u64,
    is_heavy: bool,
    is_first: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave8a_suffix_drafter_and_lossless_onehot_mc";
    let mut rng = SimRng::new(seed ^ 0x5A8A_50FF);
    let mut checks = 0u64;

    let mut sd = SuffixDrafter::new(64);
    let mut hist: Vec<i32> = Vec::new();
    let motif = [101i32, 102, 103, 104, 105, 106, 107, 108];
    for step in 0..110usize {
        let tok = if step % 17 < motif.len() {
            motif[step % 17]
        } else {
            rng.range_i32(1, 20)
        };
        if step % 9 == 0 {
            sd.sync_with_anchor(&hist, tok);
        } else {
            sd.sync_from_slice(&hist);
            sd.push_token(tok);
        }
        hist.push(tok);
        if let Some(sm) = sd.draft(4, 3) {
            let ok = sm.len >= 1
                && sm.len <= 4
                && sm.match_len >= 3
                && sm.match_len <= SUFFIX_MAX_MATCH_LEN;
            let tail = hist.len() - 1;
            let mut found_match = false;
            if tail >= sm.match_len {
                for p in (sm.match_len - 1)..tail {
                    let mut eq = true;
                    for d in 0..sm.match_len {
                        if hist[p - d] != hist[tail - d] {
                            eq = false;
                            break;
                        }
                    }
                    if eq && p + sm.len <= tail {
                        let mut toks_eq = true;
                        for i in 0..sm.len {
                            if hist[p + 1 + i] != sm.tokens[i] {
                                toks_eq = false;
                                break;
                            }
                        }
                        if toks_eq {
                            found_match = true;
                            break;
                        }
                    }
                }
            }
            check_invariant(
                SUITE,
                scenario,
                seed,
                step as u64,
                ok && found_match,
                "SuffixDrafter match and drafted continuation exist verbatim in history across ring compaction",
                || format!("step={step} sm={sm:?} found={found_match}"),
            )?;
            let cands = sm.to_draft_candidates();
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + step as u64,
                cands.len() == sm.len
                    && cands
                        .iter()
                        .enumerate()
                        .all(|(i, c)| c.token_id == sm.tokens[i] && c.q_dist == vec![(sm.tokens[i], 1.0)]),
                "SuffixMatch::to_draft_candidates emits exact one-hot q_dist=[(tok, 1.0)]",
                || format!("cands={cands:?}"),
            )?;
        }
    }
    checks += 2;

    if is_first {
        let mut big = SuffixDrafter::new(SUFFIX_RING_CAP);
        let mut long_hist: Vec<i32> = (0..33_400i32).map(|i| (i * 37 + 13) % 997).collect();
        let pattern = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008];
        long_hist.extend_from_slice(&pattern);
        for i in 0..40i32 {
            long_hist.push(8000 + i);
        }
        long_hist.extend_from_slice(&pattern[..5]);
        big.sync_from_slice(&long_hist);
        let big_len_ok = big.len() <= SUFFIX_RING_CAP;
        big.sync_with_anchor(&long_hist, pattern[5]);
        let sm_big = big.draft(SUFFIX_MAX_DRAFT, 4);
        check_invariant(
            SUITE,
            scenario,
            seed,
            500,
            big_len_ok
                && sm_big.is_some_and(|m| {
                    m.len >= 2 && m.match_len >= 6 && m.tokens[0] == 7007 && m.tokens[1] == 7008
                }),
            "SuffixDrafter handles >32K history compaction and O(1) incremental sync_with_anchor",
            || format!("len={} sm_big={sm_big:?}", big.len()),
        )?;
        checks += 1;
    }

    if is_heavy {
        let vocab = 10usize;
        let logits: Vec<f32> = (0..vocab).map(|_| rng.signed_f32(2.2)).collect();
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        };
        let p_vec = compute_target_probs(&logits, &params);
        let mut p_map = vec![0.0f64; vocab];
        for &(id, p) in &p_vec {
            p_map[id] = p;
        }
        let draft_tok = rng.next_usize(vocab) as i32;
        let draft = DraftCandidate {
            token_id: draft_tok,
            q_dist: vec![(draft_tok, 1.0)],
        };
        let trials = 30_000usize;
        let mut counts = vec![0usize; vocab];
        let mut s_rng = seed ^ 0x50FF_1E55;
        for _ in 0..trials {
            let (_, tok) = specinfer_verify_step_probs(&p_vec, &draft, &mut s_rng);
            counts[tok as usize] += 1;
        }
        let tv: f64 = (0..vocab)
            .map(|i| ((counts[i] as f64) / (trials as f64) - p_map[i]).abs())
            .sum::<f64>()
            * 0.5;
        check_invariant(
            SUITE,
            scenario,
            seed,
            600,
            tv < 0.03,
            "one-hot SuffixMatch draft verified via specinfer_verify_step_probs is distributionally lossless",
            || format!("tv={tv:.4}"),
        )?;
        checks += 1;
    }

    Ok(checks)
}

struct BatchedSpecMockRunner {
    inner: MockModelRunner,
    rng: SimRng,
    swa_slots: BTreeMap<usize, i32>,
    swa_backup: Vec<(usize, Option<i32>)>,
    force_oom_countdown: usize,
    in_batched_spec_reserve: bool,
    reserved_in_step: usize,
    oom_triggered: usize,
    batched_draft_calls: usize,
    rollback_calls: usize,
    wrong_pct: u64,
    skip_pct: u64,
}

impl BatchedSpecMockRunner {
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        pool_blocks: usize,
        max_rings: usize,
        seed: u64,
        wrong_pct: u64,
        skip_pct: u64,
        force_oom_countdown: usize,
    ) -> Self {
        let mut inner = MockModelRunner::new(vocab, reply_tokens, eos_token);
        inner.kv_pool = PagedKvPool::new(
            inner.kv_pool.is_swa.clone(),
            64,
            KvDtype::Q8,
            pool_blocks,
            max_rings,
        );
        Self {
            inner,
            rng: SimRng::new(seed ^ 0xBA7C_59EC),
            swa_slots: BTreeMap::new(),
            swa_backup: Vec::new(),
            force_oom_countdown,
            in_batched_spec_reserve: false,
            reserved_in_step: 0,
            oom_triggered: 0,
            batched_draft_calls: 0,
            rollback_calls: 0,
            wrong_pct,
            skip_pct,
        }
    }

    fn oracle_next_tok(&self, hist: &[i32]) -> i32 {
        let mut matched = 0usize;
        for k in (1..=self.inner.reply_tokens.len()).rev() {
            if hist.ends_with(&self.inner.reply_tokens[..k]) {
                matched = k;
                break;
            }
        }
        if matched < self.inner.reply_tokens.len() {
            self.inner.reply_tokens[matched]
        } else {
            self.inner.eos_token
        }
    }
}

impl ModelRunner for BatchedSpecMockRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(prompt_tokens)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.in_batched_spec_reserve
            && self.reserved_in_step >= 1
            && self.force_oom_countdown > 0
        {
            self.force_oom_countdown -= 1;
            if self.force_oom_countdown == 0 {
                self.oom_triggered += 1;
                self.in_batched_spec_reserve = false;
                return Err("PagedKvPool injected batched spec OOM".to_string());
            }
        }
        let res = self.inner.reserve_positions(seq, add_tokens);
        if res.is_ok() && self.in_batched_spec_reserve {
            self.reserved_in_step += 1;
        }
        res
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.rollback_calls += 1;
        self.inner.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }

    fn supports_batched_spec(&self) -> bool {
        true
    }

    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        self.batched_draft_calls += 1;
        self.reserved_in_step = 0;
        let mut out = Vec::with_capacity(reqs.len());
        let mut used = 0usize;
        for r in reqs {
            if !r.eligible || used >= max_drafted_slots || self.rng.chance(self.skip_pct, 100) {
                out.push((None, r.rng_state));
                continue;
            }
            let mut full = r.history.to_vec();
            full.push(r.anchor_tok);
            let true_tok = self.oracle_next_tok(&full);
            let chosen = if self.rng.chance(self.wrong_pct, 100) {
                ((true_tok + 3) as usize % self.inner.vocab) as i32
            } else {
                true_tok
            };
            used += 1;
            out.push((
                Some(DraftCandidate {
                    token_id: chosen,
                    q_dist: vec![(chosen, 1.0)],
                }),
                r.rng_state,
            ));
        }
        self.in_batched_spec_reserve = used > 0;
        Ok(out)
    }

    fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        self.in_batched_spec_reserve = false;
        self.swa_backup.clear();
        for &slot in swa_slots {
            self.swa_backup.push((slot, self.swa_slots.get(&slot).copied()));
        }
        Ok(())
    }

    fn finish_batched_spec_slot(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        swa_slot: usize,
        backup_idx: usize,
        rejected: bool,
    ) -> Result<(), String> {
        if rejected {
            self.inner.kv_pool.rollback_seq(seq, new_len);
            if let Some(&(bslot, prev)) = self.swa_backup.get(backup_idx) {
                assert_eq!(bslot, swa_slot);
                match prev {
                    Some(v) => {
                        self.swa_slots.insert(swa_slot, v);
                    }
                    None => {
                        self.swa_slots.remove(&swa_slot);
                    }
                }
            }
        }
        Ok(())
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.in_batched_spec_reserve = false;
        for (i, &(_, swa_slot)) in phys_slots.iter().enumerate() {
            self.swa_slots.insert(swa_slot, tokens[i]);
        }
        self.inner.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )
    }
}

fn run_wave8a_batched_spec_c2_to_c4_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave8a_batched_spec_c2_to_c4_parity_and_conservation_dst";
    let mut rng = SimRng::new(seed ^ 0xBA7C_0008);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xBA7C_8801;

    let reply = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
    let eos = 99i32;

    {
        let c = 2 + (seed as usize % 3);
        let prompts: Vec<Vec<i32>> = (0..c)
            .map(|i| (1..=(10 + i * 3) as i32).map(|v| v + (i as i32) * 30).collect())
            .collect();
        let max_toks: Vec<usize> = (0..c).map(|i| 4 + ((seed as usize + i) % 7)).collect();

        let mut ref_sched = Scheduler::new(
            MockModelRunner::new(256, reply.clone(), eos),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::new(EngineMetrics::default()),
        );
        let mut ref_rxs = Vec::with_capacity(c);
        for i in 0..c {
            let (tx, rx) = mpsc::channel();
            ref_sched.submit(RequestSubmission {
                req_id: (i + 1) as u64,
                priority: Priority::Interactive,
                prompt_tokens: prompts[i].clone(),
                sampling: SamplingParams {
                    max_tokens: max_toks[i],
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx,
            });
            ref_rxs.push(rx);
        }
        while ref_sched.has_work() {
            ref_sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "ref step", e))?;
        }
        let ref_outs: Vec<Vec<i32>> = ref_rxs
            .into_iter()
            .map(|rx| rx.try_iter().filter_map(|d| d.token_id).collect())
            .collect();

        let metrics = Arc::new(EngineMetrics::default());
        let mut spec_sched = Scheduler::new(
            BatchedSpecMockRunner::new(256, reply.clone(), eos, 64, 8, seed, 45, 20, 3),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::clone(&metrics),
        );
        let mut spec_rxs = Vec::with_capacity(c);
        for i in 0..c {
            let (tx, rx) = mpsc::channel();
            spec_sched.submit(RequestSubmission {
                req_id: (i + 1) as u64,
                priority: Priority::Interactive,
                prompt_tokens: prompts[i].clone(),
                sampling: SamplingParams {
                    max_tokens: max_toks[i],
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx,
            });
            spec_rxs.push(rx);
        }
        let mut step = 0u64;
        while spec_sched.has_work() {
            spec_sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "batched spec step", e))?;
            step += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                step < 400,
                "batched spec greedy parity completes in bounded steps",
                || format!("step={step}"),
            )?;
        }
        let spec_outs: Vec<Vec<i32>> = spec_rxs
            .into_iter()
            .map(|rx| rx.try_iter().filter_map(|d| d.token_id).collect())
            .collect();
        let pool = &spec_sched.runner.inner.kv_pool;
        let conserved = pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        let drafted = metrics.spec_draft_tokens_total.load(Ordering::Relaxed);
        let accepted = metrics.spec_accepted_tokens_total.load(Ordering::Relaxed);
        let vsteps = metrics.spec_verify_steps_total.load(Ordering::Relaxed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step,
            spec_outs == ref_outs
                && conserved
                && vsteps >= 1
                && accepted <= drafted
                && spec_sched.runner.batched_draft_calls >= 1,
            "multi-slot c=2..4 try_step_batched_spec matches non-spec greedy oracle bit-for-bit with zero KV/SWA leaks",
            || {
                format!(
                    "c={c} outs_eq={} conserved={conserved} vsteps={vsteps} acc={accepted}/{drafted} oom={} rb={}",
                    spec_outs == ref_outs,
                    spec_sched.runner.oom_triggered,
                    spec_sched.runner.rollback_calls
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ drafted
            ^ (accepted << 12)
            ^ (vsteps << 24);
        checks += 2;
    }

    {
        let pool_blocks = 32usize;
        let max_rings = 6usize;
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            BatchedSpecMockRunner::new(256, reply, eos, pool_blocks, max_rings, seed ^ 7, 50, 25, 2),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::clone(&metrics),
        );
        let mut rxs: Vec<(u64, usize, Vec<i32>, Option<Receiver<StepDelta>>)> = Vec::new();
        let mut next_id = 100u64;
        let sim_ticks = ticks.clamp(24, 64);
        for t in 0..sim_ticks {
            if rxs.len() < 16 && (rxs.len() < 3 || rng.chance(1, 2)) {
                let id = next_id;
                next_id += 1;
                let plen = rng.range_usize(4, 18);
                let prompt: Vec<i32> = (0..plen).map(|_| rng.range_i32(1, 200)).collect();
                let mt = rng.range_usize(2, 8);
                let stops = if rng.chance(1, 2) { vec![eos, 13] } else { vec![eos] };
                let temp = if rng.chance(1, 3) { 0.8 } else { 0.0 };
                let (tx, rx) = mpsc::channel();
                sched.submit(RequestSubmission {
                    req_id: id,
                    priority: Priority::Interactive,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        temperature: temp,
                        top_p: 0.9,
                        top_k: if temp > 0.0 { 16 } else { 0 },
                        max_tokens: mt,
                        seed: seed ^ id,
                        stop_tokens: stops.clone(),
                    },
                    tx,
                });
                rxs.push((id, mt, stops, Some(rx)));
            }
            if t == 12 && rxs.len() >= 4 {
                rxs[2].3 = None;
            }
            let _ = sched.step();
            check_invariant(
                SUITE,
                scenario,
                seed,
                100 + t,
                sched.runner.inner.kv_pool.check_invariants().is_ok(),
                "PagedKvPool invariants hold at every tick under chaotic batched spec + cancel + OOM",
                || format!("tick={t} inv={:?}", sched.runner.inner.kv_pool.check_invariants()),
            )?;
        }
        let mut drain_steps = 0u64;
        while sched.has_work() && drain_steps < 400 {
            let _ = sched.step();
            drain_steps += 1;
        }
        let pool = &sched.runner.inner.kv_pool;
        let conserved = !sched.has_work()
            && pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        let mut bounds_ok = true;
        for &(_, mt, _, ref rx_opt) in &rxs {
            if let Some(ref rx) = rx_opt {
                let deltas: Vec<StepDelta> = rx.try_iter().collect();
                if deltas.len() > mt {
                    bounds_ok = false;
                }
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            500,
            conserved && bounds_ok && sched.runner.oom_triggered >= 1 && sched.runner.rollback_calls >= 1,
            "chaotic batched spec DST exercises OOM rollback, cancel, stop, and finishes with zero leaks",
            || {
                format!(
                    "conserved={conserved} bounds={bounds_ok} oom={} rb={}",
                    sched.runner.oom_triggered, sched.runner.rollback_calls
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ metrics.generation_tokens_total.load(Ordering::Relaxed)
            ^ ((sched.runner.rollback_calls as u64) << 16);
        checks += 2;
    }

    Ok((checks, trace_hash))
}

fn oracle_post_draft_k_per_pos_f64(
    tracker: &LiveVerifyCostTracker,
    confs: &[f32],
    cals: &[f32],
    draft_ms: f32,
    sunk_ms: f32,
) -> (usize, [f64; VERIFY_COST_MAX_M]) {
    let k_max = confs.len().min(VERIFY_COST_MAX_M - 1);
    let d_ms = if draft_ms.is_finite() && draft_ms > 0.0 {
        draft_ms as f64
    } else {
        0.0
    };
    let s_ms = if sunk_ms.is_finite() && sunk_ms > 0.0 {
        sunk_ms as f64
    } else {
        0.0
    };
    let fallback_cal = cals.last().copied().unwrap_or(1.0);
    let mut rates = [0.0f64; VERIFY_COST_MAX_M];
    rates[0] = 1.0f64 / (tracker.cost_ms(1) as f64 + s_ms);
    let mut best_k = 0usize;
    let mut best_rate = rates[0];
    let mut surv = 1.0f64;
    let mut etok = 1.0f64;
    for (i, &raw) in confs.iter().take(k_max).enumerate() {
        let cal = cals.get(i).copied().unwrap_or(fallback_cal);
        let p = if raw.is_finite() && cal.is_finite() {
            ((raw * cal).clamp(0.0, 0.99)) as f64
        } else {
            0.0
        };
        surv *= p;
        etok += surv;
        let k = i + 1;
        let rate = etok / (tracker.cost_ms(1 + k) as f64 + d_ms);
        rates[k] = rate;
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    (best_k, rates)
}

fn build_compact_with_z(
    logits: &[f32],
    params: &SamplingParams,
    cap: usize,
) -> (Vec<(usize, f32)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let margin = logit_row_margin_with_z(params);
    let thr = max_l - margin;
    let mut sum_exp_all = 0.0f64;
    let mut pairs = Vec::new();
    for (i, &v) in logits.iter().enumerate() {
        sum_exp_all += (((v - max_l) * inv_t) as f64).exp();
        if v >= thr && pairs.len() < cap {
            pairs.push((i, v));
        }
    }
    (pairs, sum_exp_all)
}

fn run_wave10a_sched_controllers_and_compact_z_dst(
    seed: u64,
    is_heavy: bool,
    is_first: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave10a_split_cal_marginal_entropy_and_compact_z_dst";
    let mut rng = SimRng::new(seed ^ 0x5A10_C0DE);
    let mut checks = 0u64;

    let mut sc = SplitConfCalibrator::default();
    let init_ok = (sc.factor_j1() - 1.0).abs() < 1e-6
        && (sc.factor_tail() - 1.0).abs() < 1e-6
        && (sc.factor_batched() - 1.0).abs() < 1e-6
        && sc.factors_array().iter().all(|&f| (f - 1.0).abs() < 1e-6);
    for _ in 0..10 {
        sc.observe_single(&[0.50, 0.40, 0.40], 0);
    }
    let j1_only_ok = sc.j1.samples == 10
        && sc.tail.samples == 0
        && sc.batched.samples == 0
        && (sc.factor_j1() - SPLIT_CONF_CAL_MIN_FACTOR).abs() < 1e-6
        && (sc.factor_tail() - 1.0).abs() < 1e-6
        && (sc.factor_batched() - 1.0).abs() < 1e-6;

    let mut sc2 = SplitConfCalibrator::default();
    for _ in 0..24 {
        sc2.observe_single(&[0.90, 0.40, 0.40], 3);
        sc2.observe_batched(0.95, false);
    }
    let arr = sc2.factors_array();
    let split_ok = (SPLIT_CONF_CAL_MIN_FACTOR - 0.75).abs() < 1e-6
        && (SPLIT_CONF_CAL_MAX_FACTOR - 1.80).abs() < 1e-6
        && sc2.factor_j1() > 1.02
        && sc2.factor_j1() < 1.25
        && (sc2.factor_tail() - SPLIT_CONF_CAL_MAX_FACTOR).abs() < 1e-6
        && (sc2.factor_batched() - SPLIT_CONF_CAL_MIN_FACTOR).abs() < 1e-6
        && (sc2.factor_at(0) - sc2.factor_j1()).abs() < 1e-6
        && (1..VERIFY_COST_MAX_M).all(|p| {
            (sc2.factor_at(p) - sc2.factor_tail()).abs() < 1e-6
                && (arr[p] - sc2.factor_tail()).abs() < 1e-6
        })
        && (arr[0] - sc2.factor_j1()).abs() < 1e-6;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        init_ok && j1_only_ok && split_ok,
        "SplitConfCalibrator isolates j1/tail/batched channels and clamps strictly to [0.75, 1.80]",
        || {
            format!(
                "init={init_ok} j1o={j1_only_ok} split={split_ok} f=({:.3},{:.3},{:.3})",
                sc2.factor_j1(),
                sc2.factor_tail(),
                sc2.factor_batched()
            )
        },
    )?;
    checks += 1;

    let priors: [f32; VERIFY_COST_MAX_M + 1] =
        [0.0, 1.00, 1.38, 1.74, 2.08, 2.40, 2.68, 2.95, 3.20];
    let mut tracker = LiveVerifyCostTracker::new(30.0, priors, 2.0);
    let live_ms = [0.0f32, 30.0, 40.5, 51.0, 60.5, 69.0, 76.5, 84.0, 91.5];
    for _ in 0..8 {
        for m in 1..=VERIFY_COST_MAX_M {
            tracker.observe_verify_ms(m, live_ms[m]);
        }
        tracker.observe_draft_ms(2.0);
    }

    for case_i in 0..24u64 {
        let len = rng.range_usize(1, 8);
        let mut confs = Vec::with_capacity(len);
        for _ in 0..len {
            confs.push(if rng.chance(1, 16) {
                f32::NAN
            } else {
                rng.next_f32() * 1.02
            });
        }
        let cals_len = match case_i % 4 {
            0 => 0,
            1 => 2,
            _ => len,
        };
        let mut cals = Vec::with_capacity(cals_len);
        for _ in 0..cals_len {
            cals.push(if rng.chance(1, 20) {
                f32::NAN
            } else {
                SPLIT_CONF_CAL_MIN_FACTOR
                    + rng.next_f32() * (SPLIT_CONF_CAL_MAX_FACTOR - SPLIT_CONF_CAL_MIN_FACTOR)
            });
        }
        let d_ms = rng.next_f32() * 5.0;
        let s_ms = rng.next_f32() * d_ms;
        let got = tracker.choose_post_draft_k_per_pos_with_draft_ms(&confs, &cals, d_ms, s_ms);
        let (exp, rates) = oracle_post_draft_k_per_pos_f64(&tracker, &confs, &cals, d_ms, s_ms);
        let ucal = 0.85 + rng.next_f32() * 0.30;
        let uni_cals = [ucal; VERIFY_COST_MAX_M];
        let k_uni_per =
            tracker.choose_post_draft_k_per_pos_with_draft_ms(&confs, &uni_cals, d_ms, s_ms);
        let k_uni_leg = tracker.choose_post_draft_k_with_draft_ms(&confs, ucal, d_ms, s_ms);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + case_i,
            got <= confs.len().min(VERIFY_COST_MAX_M - 1)
                && (got == exp || (rates[exp] - rates[got]).abs() < 1e-6)
                && k_uni_per == k_uni_leg,
            "choose_post_draft_k_per_pos_with_draft_ms matches pure-f64 oracle and equals single-cal on uniform cals",
            || format!("case={case_i} got={got} exp={exp} uni=({k_uni_per},{k_uni_leg})"),
        )?;
    }

    let k_split_gain = tracker.choose_post_draft_k_per_pos_with_draft_ms(
        &[0.75, 0.52, 0.52, 0.52],
        &[1.0, 1.65, 1.65, 1.65],
        2.0,
        2.0,
    );
    let k_flat = tracker.choose_post_draft_k_with_draft_ms(&[0.75, 0.52, 0.52, 0.52], 1.0, 2.0, 2.0);
    let mut marg_ok = true;
    for batch_c in 2..=4usize {
        for cur_m in batch_c..VERIFY_COST_MAX_M {
            let got = tracker.batched_k1_marginal_min_accept(batch_c, cur_m);
            let tc = tracker.cost_ms(batch_c) as f64;
            let base = (tc / (batch_c as f64)).max(0.1);
            let marg = ((tracker.cost_ms(cur_m + 1) as f64) - (tracker.cost_ms(cur_m) as f64)).max(0.0);
            let exp = (marg / base + 0.02).clamp(0.35, 0.90);
            if !got.is_finite() || ((got as f64) - exp).abs() > 1e-5 {
                marg_ok = false;
            }
        }
    }
    let marg_oob = tracker.batched_k1_marginal_min_accept(0, 0);
    let marg_hi = tracker.batched_k1_marginal_min_accept(99, 99);
    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
        k_split_gain > k_flat
            && marg_ok
            && (0.35..=0.90).contains(&marg_oob)
            && (0.35..=0.90).contains(&marg_hi),
        "per-pos tail calibration unlocks deeper k and batched_k1_marginal_min_accept matches pure-f64 formula",
        || format!("k=({k_split_gain},{k_flat}) marg={marg_ok} oob=({marg_oob},{marg_hi})"),
    )?;
    checks += 2;

    let mut eg_exp = TargetEntropyGate::default();
    let eg_def_ok = (eg_exp.high_entropy_thr - 2.55).abs() < 1e-6
        && (eg_exp.low_entropy_thr - 0.85).abs() < 1e-6;
    for _ in 0..6 {
        eg_exp.observe_entropy(0.70);
        eg_exp.observe_spec_outcome(4, 4);
    }
    let k_expand = eg_exp.recommend_k_req(3, 5);
    let mut eg_noexp_h = TargetEntropyGate::default();
    for _ in 0..6 {
        eg_noexp_h.observe_entropy(0.95);
        eg_noexp_h.observe_spec_outcome(4, 4);
    }
    let k_noexp_h = eg_noexp_h.recommend_k_req(3, 5);
    let mut eg_noexp_acc = TargetEntropyGate::default();
    for _ in 0..6 {
        eg_noexp_acc.observe_entropy(0.70);
        eg_noexp_acc.observe_spec_outcome(4, 3);
    }
    let k_noexp_acc = eg_noexp_acc.recommend_k_req(3, 5);
    let mut eg_mid = TargetEntropyGate::default();
    for _ in 0..6 {
        eg_mid.observe_entropy(1.95);
        eg_mid.observe_spec_outcome(4, 2);
    }
    let k_mid = eg_mid.recommend_k_req(3, 5);
    let mut eg_down = TargetEntropyGate::default();
    for _ in 0..6 {
        eg_down.observe_entropy(2.30);
        eg_down.observe_spec_outcome(4, 2);
    }
    let k_down = eg_down.recommend_k_req(3, 5);
    let mut eg_off = TargetEntropyGate::default();
    for _ in 0..6 {
        eg_off.observe_entropy(2.70);
        eg_off.observe_spec_outcome(4, 0);
    }
    let k_off = eg_off.recommend_k_req(3, 5);
    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        eg_def_ok
            && k_expand == 5
            && k_noexp_h == 3
            && k_noexp_acc == 3
            && k_mid == 3
            && k_down == 2
            && k_off == 0,
        "TargetEntropyGate Stage 10F thresholds expand strictly at H<0.85 & acc>0.78, keep base at H=0.95 or acc=0.75 or H=1.95, downgrade at H>2.20, and gate off at H>2.55",
        || {
            format!(
                "def={eg_def_ok} k=({k_expand},{k_noexp_h},{k_noexp_acc},{k_mid},{k_down},{k_off})"
            )
        },
    )?;
    checks += 1;

    let p_greedy = SamplingParams::default();
    let p_topp = SamplingParams {
        temperature: 0.7,
        top_p: 0.90,
        top_k: 0,
        ..Default::default()
    };
    let p_fullp = SamplingParams {
        temperature: 0.7,
        top_p: 1.0,
        top_k: 0,
        ..Default::default()
    };
    let p_topk = SamplingParams {
        temperature: 0.7,
        top_p: 0.90,
        top_k: 40,
        ..Default::default()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        60,
        COMPACT_LOGITS_DEFAULT_CAP == 4096
            && (COMPACT_LOGITS_WITH_Z_MARGIN_SCALE - 12.0).abs() < 1e-6
            && logit_row_margin_with_z(&p_greedy) == 0.0
            && (logit_row_margin_with_z(&p_topp) - (12.0 * 0.7 + 1e-3)).abs() < 1e-5
            && (logit_row_margin_with_z(&p_fullp) - (25.0 * 0.7 + 1e-3)).abs() < 1e-5
            && (logit_row_margin_with_z(&p_topk) - (25.0 * 0.7 + 1e-3)).abs() < 1e-5,
        "Wave-10 compact logits cap=4096 and logit_row_margin_with_z exact scale rules",
        || {
            format!(
                "cap={COMPACT_LOGITS_DEFAULT_CAP} m=({},{},{},{})",
                logit_row_margin_with_z(&p_greedy),
                logit_row_margin_with_z(&p_topp),
                logit_row_margin_with_z(&p_fullp),
                logit_row_margin_with_z(&p_topk)
            )
        },
    )?;
    checks += 1;

    let vocab = if is_first {
        131_072usize
    } else if is_heavy {
        8_192usize
    } else {
        1_024usize
    };
    let mut full_logits = vec![-28.0f32; vocab];
    for (i, v) in full_logits.iter_mut().enumerate() {
        let h = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed) >> 40;
        *v = -28.0 + (h as f32) / ((1u32 << 24) as f32) * 4.0;
    }
    let n_warm = 120usize.min(vocab);
    for k in 0..n_warm {
        let idx = (k.wrapping_mul(997).wrapping_add((seed as usize).wrapping_mul(19)).wrapping_add(7))
            % vocab;
        full_logits[idx] = -5.0 - (k as f32) * 0.025;
    }
    let n_hot = 48usize.min(vocab);
    for k in 0..n_hot {
        let idx = (k.wrapping_mul(1973).wrapping_add((seed as usize).wrapping_mul(31))) % vocab;
        full_logits[idx] = 6.0 - (k as f32) * 0.22 + rng.signed_f32(0.05);
    }
    let test_params = [
        SamplingParams::default(),
        SamplingParams {
            temperature: 0.6,
            top_p: 0.90,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            ..Default::default()
        },
        SamplingParams {
            temperature: 0.7,
            top_p: 0.90,
            top_k: 40,
            ..Default::default()
        },
    ];
    for (pi, params) in test_params.iter().enumerate() {
        let (pairs, z_all) = build_compact_with_z(&full_logits, params, COMPACT_LOGITS_DEFAULT_CAP);
        let covers = compact_row_covers_top_p(&pairs, params, z_all);
        let p_full = compute_target_probs(&full_logits, params);
        let p_z = compute_target_probs_compact_with_z(&pairs, params, z_all);
        let probs_exact = p_full.len() == p_z.len()
            && p_full
                .iter()
                .zip(p_z.iter())
                .all(|(&(i1, v1), &(i2, v2))| i1 == i2 && (v1 - v2).abs() <= 1e-11);
        let mut r_full = seed ^ (pi as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut r_z = r_full;
        let (tok_full, ent_full) = sample_token_with_entropy(&full_logits, params, &mut r_full);
        let (tok_z, ent_z) =
            sample_token_compact_with_entropy_and_z(&pairs, params, z_all, &mut r_z);
        let ent_ok = if params.temperature <= 0.0 || params.top_k == 1 {
            ent_full < 0.0 && ent_z < 0.0
        } else {
            (ent_full - ent_z).abs() <= 1e-4
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            70 + pi as u64,
            covers && probs_exact && tok_full == tok_z && r_full == r_z && ent_ok,
            "compact_row_covers_top_p and sample_token_compact_with_entropy_and_z match full-vocab softmax bit-exactly",
            || {
                format!(
                    "vocab={vocab} pi={pi} cov={covers} peq={probs_exact} tok=({tok_full},{tok_z}) ent=({ent_full:.5},{ent_z:.5}) pairs={}",
                    pairs.len()
                )
            },
        )?;
    }
    checks += 2;

    let mut tail_logits = vec![-5.0f32; 2048];
    tail_logits[0] = 3.0;
    tail_logits[1] = 2.6;
    tail_logits[2] = 2.0;
    tail_logits[3] = 1.5;
    let tail_params = SamplingParams {
        temperature: 1.0,
        top_p: 0.75,
        top_k: 0,
        ..Default::default()
    };
    let max_tl = 3.0f32;
    let z_tail: f64 = tail_logits
        .iter()
        .map(|&v| ((v - max_tl) as f64).exp())
        .sum();
    let kept_top4: Vec<(usize, f32)> = (0..4).map(|i| (i, tail_logits[i])).collect();
    let kept_top1: Vec<(usize, f32)> = vec![(0, tail_logits[0])];
    let p_tail_full = compute_target_probs(&tail_logits, &tail_params);
    let p_tail_z = compute_target_probs_compact_with_z(&kept_top4, &tail_params, z_tail);
    let p_tail_noz = compute_target_probs_compact(&kept_top4, &tail_params);
    let tail_z_exact = p_tail_full.len() == p_tail_z.len()
        && p_tail_full
            .iter()
            .zip(p_tail_z.iter())
            .all(|(&(i1, v1), &(i2, v2))| i1 == i2 && (v1 - v2).abs() <= 1e-12);
    let neg_covers_false = !compact_row_covers_top_p(&kept_top1, &tail_params, z_tail)
        && !compact_row_covers_top_p(&[], &tail_params, z_tail)
        && !compact_row_covers_top_p(&kept_top4, &tail_params, 0.0)
        && !compact_row_covers_top_p(&kept_top4, &tail_params, f64::NAN)
        && !compact_row_covers_top_p(
            &kept_top4,
            &SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 16,
                ..Default::default()
            },
            z_tail,
        );
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        compact_row_covers_top_p(&kept_top4, &tail_params, z_tail)
            && tail_z_exact
            && p_tail_noz.len() < p_tail_full.len()
            && neg_covers_false,
        "sum_exp_all fixes top-p truncation drift under heavy tail and compact_row_covers_top_p rejects insufficient coverage",
        || {
            format!(
                "z_ex={tail_z_exact} lens=({},{},{}) neg={neg_covers_false}",
                p_tail_full.len(),
                p_tail_z.len(),
                p_tail_noz.len()
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

struct MultiKBatchedSpecMockRunner {
    inner: MockModelRunner,
    rng: SimRng,
    swa_slots: BTreeMap<usize, i32>,
    swa_backup: Vec<(usize, Option<i32>)>,
    force_oom_countdown: usize,
    in_reserve: bool,
    reserved_in_step: usize,
    oom_triggered: usize,
    multi_k_calls: usize,
    k2_drafts_issued: usize,
    k2_partial_accepts: usize,
    compact_z_calls: usize,
    rollback_calls: usize,
    wrong_pct: u64,
    skip_pct: u64,
    overdraft_probe: bool,
}

impl MultiKBatchedSpecMockRunner {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        pool_blocks: usize,
        max_rings: usize,
        seed: u64,
        wrong_pct: u64,
        skip_pct: u64,
        force_oom_countdown: usize,
        overdraft_probe: bool,
    ) -> Self {
        let mut inner = MockModelRunner::new(vocab, reply_tokens, eos_token);
        inner.kv_pool = PagedKvPool::new(
            inner.kv_pool.is_swa.clone(),
            64,
            KvDtype::Q8,
            pool_blocks,
            max_rings,
        );
        Self {
            inner,
            rng: SimRng::new(seed ^ 0xBA10_2222),
            swa_slots: BTreeMap::new(),
            swa_backup: Vec::new(),
            force_oom_countdown,
            in_reserve: false,
            reserved_in_step: 0,
            oom_triggered: 0,
            multi_k_calls: 0,
            k2_drafts_issued: 0,
            k2_partial_accepts: 0,
            compact_z_calls: 0,
            rollback_calls: 0,
            wrong_pct,
            skip_pct,
            overdraft_probe,
        }
    }

    fn oracle_next_tok(&self, hist: &[i32]) -> i32 {
        let mut matched = 0usize;
        for k in (1..=self.inner.reply_tokens.len()).rev() {
            if hist.ends_with(&self.inner.reply_tokens[..k]) {
                matched = k;
                break;
            }
        }
        if matched < self.inner.reply_tokens.len() {
            self.inner.reply_tokens[matched]
        } else {
            self.inner.eos_token
        }
    }
}

impl ModelRunner for MultiKBatchedSpecMockRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(prompt_tokens)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if self.in_reserve && self.reserved_in_step >= 1 && self.force_oom_countdown > 0 {
            self.force_oom_countdown -= 1;
            if self.force_oom_countdown == 0 {
                self.oom_triggered += 1;
                self.in_reserve = false;
                return Err("PagedKvPool injected multi-k batched spec OOM".to_string());
            }
        }
        let res = self.inner.reserve_positions(seq, add_tokens);
        if res.is_ok() && self.in_reserve {
            self.reserved_in_step += 1;
        }
        res
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.rollback_calls += 1;
        self.inner.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }

    fn supports_batched_spec(&self) -> bool {
        true
    }

    fn supports_compact_logits_with_z(&self) -> bool {
        true
    }

    fn draft_batch_multi_k(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        max_drafted_slots: usize,
    ) -> Result<Vec<(Vec<DraftCandidate>, u64)>, String> {
        self.multi_k_calls += 1;
        self.reserved_in_step = 0;
        let mut out = Vec::with_capacity(reqs.len());
        let mut used = 0usize;
        for (ri, r) in reqs.iter().enumerate() {
            if !r.eligible || r.max_k == 0 || self.rng.chance(self.skip_pct, 100) {
                out.push((Vec::new(), r.rng_state));
                continue;
            }
            let rem = max_drafted_slots.saturating_sub(used);
            if rem == 0 {
                out.push((Vec::new(), r.rng_state));
                continue;
            }
            let want_k = if self.overdraft_probe && ri == 0 && r.max_k >= 1 {
                r.max_k + 1
            } else if r.max_k >= BATCHED_SPEC_MAX_PER_REQ_K && rem >= 3 && self.rng.chance(2, 3) {
                BATCHED_SPEC_MAX_PER_REQ_K
            } else if r.max_k >= 2 && rem >= 2 && self.rng.chance(3, 4) {
                2
            } else {
                1.min(r.max_k).min(rem)
            };
            let mut full = r.history.to_vec();
            full.push(r.anchor_tok);
            let mut cands = Vec::with_capacity(want_k);
            for _ in 0..want_k {
                let true_tok = self.oracle_next_tok(&full);
                let chosen = if self.rng.chance(self.wrong_pct, 100) {
                    ((true_tok + 5) as usize % self.inner.vocab) as i32
                } else {
                    true_tok
                };
                full.push(chosen);
                cands.push(DraftCandidate {
                    token_id: chosen,
                    q_dist: vec![(chosen, 1.0)],
                });
            }
            let eff_k = cands.len().min(r.max_k).min(rem);
            if eff_k >= 2 {
                self.k2_drafts_issued += 1;
            }
            used += eff_k;
            out.push((cands, r.rng_state));
        }
        self.in_reserve = used > 0;
        Ok(out)
    }

    fn snapshot_swa_for_spec(&mut self, swa_slots: &[usize]) -> Result<(), String> {
        self.in_reserve = false;
        self.swa_backup.clear();
        for &slot in swa_slots {
            self.swa_backup.push((slot, self.swa_slots.get(&slot).copied()));
        }
        Ok(())
    }

    fn finish_batched_spec_slot_multi(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        swa_slots: &[usize],
        backup_start: usize,
        accepted_k: usize,
        drafted_k: usize,
    ) -> Result<(), String> {
        assert_eq!(swa_slots.len(), drafted_k);
        assert!(accepted_k <= drafted_k);
        if drafted_k >= 2 && accepted_k == 1 {
            self.k2_partial_accepts += 1;
        }
        if accepted_k < drafted_k {
            self.inner.kv_pool.rollback_seq(seq, new_len);
            for j in accepted_k..drafted_k {
                let bidx = backup_start + j;
                let (bslot, prev) = self.swa_backup[bidx];
                assert_eq!(bslot, swa_slots[j]);
                match prev {
                    Some(v) => {
                        self.swa_slots.insert(bslot, v);
                    }
                    None => {
                        self.swa_slots.remove(&bslot);
                    }
                }
            }
        }
        Ok(())
    }

    fn step_batch_compact_with_z(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
        _row_margins: &[f32],
        _row_min_counts: &[usize],
        row_sampling: &[&SamplingParams],
    ) -> Result<Vec<LogitRow>, String> {
        self.compact_z_calls += 1;
        let flat = self.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )?;
        let vocab = self.inner.vocab;
        let mut rows = Vec::with_capacity(logit_rows.len());
        for i in 0..logit_rows.len() {
            let slice = &flat[i * vocab..(i + 1) * vocab];
            let (pairs, sum_exp_all) =
                build_compact_with_z(slice, row_sampling[i], COMPACT_LOGITS_DEFAULT_CAP);
            rows.push(LogitRow::CompactWithZ { pairs, sum_exp_all });
        }
        Ok(rows)
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.in_reserve = false;
        assert!(tokens.len() <= VERIFY_COST_MAX_M || logit_rows.len() <= tokens.len());
        for (i, &(_, swa_slot)) in phys_slots.iter().enumerate() {
            self.swa_slots.insert(swa_slot, tokens[i]);
        }
        self.inner.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )
    }
}

fn run_wave10a_batched_spec_multi_k_dst(seed: u64, ticks: u64) -> Result<(u64, u64), SimFailure> {
    let scenario = "wave10a_batched_spec_multi_k_0_to_2_and_compact_z_dst";
    let mut rng = SimRng::new(seed ^ 0xBA10_0002);
    let mut checks = 0u64;
    let mut trace_hash = seed ^ 0xBA10_9911;

    let reply = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    let eos = 99i32;

    for c in 2..=4usize {
        let prompts: Vec<Vec<i32>> = (0..c)
            .map(|i| {
                let len = if i == 0 && c == 3 { 60 } else { 10 + i * 3 };
                (1..=len as i32).map(|v| v + (i as i32) * 30).collect()
            })
            .collect();
        let max_toks: Vec<usize> = (0..c).map(|i| 8 + ((seed as usize + i) % 5)).collect();

        let mut ref_sched = Scheduler::new(
            MockModelRunner::new(256, reply.clone(), eos),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::new(EngineMetrics::default()),
        );
        let mut ref_rxs = Vec::with_capacity(c);
        for i in 0..c {
            let (tx, rx) = mpsc::channel();
            ref_sched.submit(RequestSubmission {
                req_id: (i + 1) as u64,
                priority: Priority::Interactive,
                prompt_tokens: prompts[i].clone(),
                sampling: SamplingParams {
                    max_tokens: max_toks[i],
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx,
            });
            ref_rxs.push(rx);
        }
        while ref_sched.has_work() {
            ref_sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, c as u64, "ref step", e))?;
        }
        let ref_outs: Vec<Vec<i32>> = ref_rxs
            .into_iter()
            .map(|rx| rx.try_iter().filter_map(|d| d.token_id).collect())
            .collect();

        let metrics = Arc::new(EngineMetrics::default());
        let mut spec_sched = Scheduler::new(
            MultiKBatchedSpecMockRunner::new(
                256,
                reply.clone(),
                eos,
                96,
                8,
                seed ^ (c as u64 * 17),
                40,
                15,
                0,
                c == 4,
            ),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::clone(&metrics),
        );
        let mut spec_rxs = Vec::with_capacity(c);
        for i in 0..c {
            let (tx, rx) = mpsc::channel();
            spec_sched.submit(RequestSubmission {
                req_id: (i + 1) as u64,
                priority: Priority::Interactive,
                prompt_tokens: prompts[i].clone(),
                sampling: SamplingParams {
                    max_tokens: max_toks[i],
                    stop_tokens: vec![eos],
                    ..Default::default()
                },
                tx,
            });
            spec_rxs.push(rx);
        }
        let mut step = 0u64;
        while spec_sched.has_work() {
            spec_sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, step, "multi_k step", e))?;
            step += 1;
            check_invariant(
                SUITE,
                scenario,
                seed,
                step,
                step < 400,
                "multi-k batched spec completes in bounded steps",
                || format!("c={c} step={step}"),
            )?;
        }
        let spec_outs: Vec<Vec<i32>> = spec_rxs
            .into_iter()
            .map(|rx| rx.try_iter().filter_map(|d| d.token_id).collect())
            .collect();
        let pool = &spec_sched.runner.inner.kv_pool;
        let conserved = pool.free_dsa_blocks() + pool.radix.num_cached_blocks()
            == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        let drafted = metrics.spec_draft_tokens_total.load(Ordering::Relaxed);
        let accepted = metrics.spec_accepted_tokens_total.load(Ordering::Relaxed);
        check_invariant(
            SUITE,
            scenario,
            seed,
            100 + c as u64,
            BATCHED_SPEC_MAX_PER_REQ_K == 3
                && spec_outs == ref_outs
                && conserved
                && spec_sched.runner.multi_k_calls >= 1
                && spec_sched.runner.k2_drafts_issued >= 1
                && spec_sched.runner.compact_z_calls >= 1
                && accepted <= drafted,
            "try_step_batched_spec per-req k in 0..=3 with CompactWithZ matches non-spec greedy oracle bit-exactly with zero leaks",
            || {
                format!(
                    "c={c} eq={} cons={conserved} calls={} k2={} part={} cz={} acc={accepted}/{drafted}",
                    spec_outs == ref_outs,
                    spec_sched.runner.multi_k_calls,
                    spec_sched.runner.k2_drafts_issued,
                    spec_sched.runner.k2_partial_accepts,
                    spec_sched.runner.compact_z_calls
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ drafted
            ^ (accepted << 10)
            ^ ((spec_sched.runner.k2_drafts_issued as u64) << 20)
            ^ ((spec_sched.runner.k2_partial_accepts as u64) << 28);
        checks += 1;
    }

    {
        let pool_blocks = 36usize;
        let max_rings = 6usize;
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            MultiKBatchedSpecMockRunner::new(
                256,
                reply,
                eos,
                pool_blocks,
                max_rings,
                seed ^ 0x77,
                45,
                20,
                2,
                true,
            ),
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 16,
                prefill_chunk_size: 16,
                interactive_batch_prefill_cap: 8,
            },
            Arc::clone(&metrics),
        );
        let mut rxs: Vec<(u64, usize, Option<Receiver<StepDelta>>)> = Vec::new();
        let mut next_id = 500u64;
        let sim_ticks = ticks.clamp(24, 64);
        for t in 0..sim_ticks {
            if rxs.len() < 16 && (rxs.len() < 3 || rng.chance(1, 2)) {
                let id = next_id;
                next_id += 1;
                let plen = rng.range_usize(4, 18);
                let prompt: Vec<i32> = (0..plen).map(|_| rng.range_i32(1, 200)).collect();
                let mt = rng.range_usize(3, 10);
                let stops = if rng.chance(1, 2) { vec![eos, 14] } else { vec![eos] };
                let temp = if rng.chance(1, 2) { 0.8 } else { 0.0 };
                let (tx, rx) = mpsc::channel();
                sched.submit(RequestSubmission {
                    req_id: id,
                    priority: Priority::Interactive,
                    prompt_tokens: prompt,
                    sampling: SamplingParams {
                        temperature: temp,
                        top_p: 0.9,
                        top_k: if temp > 0.0 { 16 } else { 0 },
                        max_tokens: mt,
                        seed: seed ^ id,
                        stop_tokens: stops,
                    },
                    tx,
                });
                rxs.push((id, mt, Some(rx)));
            }
            if t == 14 && rxs.len() >= 4 {
                rxs[2].2 = None;
            }
            let _ = sched.step();
            check_invariant(
                SUITE,
                scenario,
                seed,
                200 + t,
                sched.runner.inner.kv_pool.check_invariants().is_ok(),
                "PagedKvPool invariants hold every tick under chaotic multi-k batched spec + OOM + cancel",
                || format!("tick={t} inv={:?}", sched.runner.inner.kv_pool.check_invariants()),
            )?;
        }
        let mut drain = 0u64;
        while sched.has_work() && drain < 400 {
            let _ = sched.step();
            drain += 1;
        }
        let pool = &sched.runner.inner.kv_pool;
        let conserved = !sched.has_work()
            && pool.free_dsa_blocks() + pool.radix.num_cached_blocks() == pool.max_dsa_blocks
            && pool.free_swa_rings() == pool.max_swa_rings
            && pool.check_invariants().is_ok();
        let bounds_ok = rxs.iter().all(|&(_, mt, ref rx_opt)| {
            rx_opt
                .as_ref()
                .map_or(true, |rx| rx.try_iter().count() <= mt)
        });
        check_invariant(
            SUITE,
            scenario,
            seed,
            500,
            conserved
                && bounds_ok
                && sched.runner.oom_triggered >= 1
                && sched.runner.rollback_calls >= 1
                && sched.runner.k2_drafts_issued >= 1,
            "chaotic multi-k batched spec DST exercises OOM rollback, overdraft clamp, cancel, and drains with zero leaks",
            || {
                format!(
                    "cons={conserved} bounds={bounds_ok} oom={} rb={} k2={}",
                    sched.runner.oom_triggered,
                    sched.runner.rollback_calls,
                    sched.runner.k2_drafts_issued
                )
            },
        )?;
        trace_hash = trace_hash
            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ metrics.generation_tokens_total.load(Ordering::Relaxed)
            ^ ((sched.runner.rollback_calls as u64) << 12);
        checks += 2;
    }

    Ok((checks, trace_hash))
}

struct CommitCountingRunner {
    inner: MockModelRunner,
    enable_single_spec: bool,
    enable_batched_spec: bool,
    full_commits: usize,
    dsa_only_commits: usize,
    full_commit_lens: Vec<usize>,
    dsa_only_commit_lens: Vec<usize>,
}

impl CommitCountingRunner {
    fn new(
        vocab: usize,
        reply_tokens: Vec<i32>,
        eos_token: i32,
        enable_single_spec: bool,
        enable_batched_spec: bool,
    ) -> Self {
        Self {
            inner: MockModelRunner::new(vocab, reply_tokens, eos_token),
            enable_single_spec,
            enable_batched_spec,
            full_commits: 0,
            dsa_only_commits: 0,
            full_commit_lens: Vec::new(),
            dsa_only_commit_lens: Vec::new(),
        }
    }

    fn oracle_next(&self, hist: &[i32]) -> i32 {
        let mut matched = 0usize;
        for k in (1..=self.inner.reply_tokens.len()).rev() {
            if hist.ends_with(&self.inner.reply_tokens[..k]) {
                matched = k;
                break;
            }
        }
        if matched < self.inner.reply_tokens.len() {
            self.inner.reply_tokens[matched]
        } else {
            self.inner.eos_token
        }
    }
}

impl ModelRunner for CommitCountingRunner {
    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        self.inner.allocate_seq(prompt_tokens)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.inner.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.inner.rollback_reserved_positions(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.full_commits += 1;
        self.full_commit_lens.push(full_tokens.len());
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.dsa_only_commits += 1;
        self.dsa_only_commit_lens.push(full_tokens.len());
        self.inner.commit_prefix_dsa_only(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
    }

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if !self.enable_single_spec || max_draft == 0 {
            return Ok(Vec::new());
        }
        let mut h = history.to_vec();
        h.push(anchor_tok);
        let k = max_draft.min(2);
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let t = self.oracle_next(&h);
            out.push(DraftCandidate {
                token_id: t,
                q_dist: vec![(t, 1.0)],
            });
            h.push(t);
        }
        Ok(out)
    }

    fn supports_batched_spec(&self) -> bool {
        self.enable_batched_spec
    }

    fn draft_batch_k1(
        &mut self,
        reqs: &[BatchedSpecDraftReq<'_>],
        _max_drafted_slots: usize,
    ) -> Result<Vec<(Option<DraftCandidate>, u64)>, String> {
        let mut out = Vec::with_capacity(reqs.len());
        for r in reqs {
            let mut h = r.history.to_vec();
            h.push(r.anchor_tok);
            let t = self.oracle_next(&h);
            out.push((
                Some(DraftCandidate {
                    token_id: t,
                    q_dist: vec![(t, 1.0)],
                }),
                r.rng_state,
            ));
        }
        Ok(out)
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.inner.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        tok_histories: &[&[i32]],
        seq_states: &[&SeqKvState],
        phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        self.inner.step_batch(
            tokens,
            positions,
            tok_histories,
            seq_states,
            phys_slots,
            logit_rows,
        )
    }
}

fn run_wave11_long_suffix_and_dsa_only_commit_dst(
    seed: u64,
    is_heavy: bool,
    is_first: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave11_256k_suffix_and_dsa_only_decode_commit";
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        SUFFIX_RING_CAP == 262_144 && SUFFIX_HASH_BUCKETS == 65_536,
        "Wave-11 SuffixDrafter constants lifted to SUFFIX_RING_CAP=262_144 and SUFFIX_HASH_BUCKETS=65_536",
        || format!("cap={SUFFIX_RING_CAP} buckets={SUFFIX_HASH_BUCKETS}"),
    )?;
    checks += 1;

    if is_first || is_heavy {
        let span = if is_first { 196_608usize } else { 72_000usize };
        let sig = [90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007, 90_008];
        let cont = [91_001, 91_002, 91_003, 91_004, 91_005, 91_006];
        let mut hist = Vec::with_capacity(span + 160);
        for i in 0..96i32 {
            hist.push(10_000 + i);
        }
        hist.extend_from_slice(&sig);
        hist.extend_from_slice(&cont);
        for i in 0..span {
            hist.push(20_000 + ((i.wrapping_mul(131) ^ (i >> 3)) % 59_999) as i32);
        }
        hist.extend_from_slice(&sig);
        let mut sd = SuffixDrafter::new(SUFFIX_RING_CAP);
        sd.sync_from_slice(&hist);
        let sm = sd.draft(4, 4);
        let matched_long = sm.is_some_and(|m| {
            m.len == 4
                && m.match_len >= sig.len()
                && m.tokens[0] == cont[0]
                && m.tokens[1] == cont[1]
                && m.tokens[2] == cont[2]
                && m.tokens[3] == cont[3]
        });
        let mut wrap_ok = true;
        if is_first {
            let mut wrapped = hist;
            for i in 0..100_000usize {
                wrapped.push(20_000 + (((i + span).wrapping_mul(137) ^ (i >> 2)) % 59_999) as i32);
            }
            sd.sync_from_slice(&wrapped);
            let sm_wrap = sd.draft(4, 6);
            wrap_ok = sd.len() <= SUFFIX_RING_CAP && sm_wrap.is_none();
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            matched_long && wrap_ok,
            "SuffixDrafter matches and drafts exact continuation across >64K..196K span and wraps cleanly past 262K",
            || format!("span={span} matched={matched_long} wrap_ok={wrap_ok} sm={sm:?}"),
        )?;
        checks += 1;
    }

    let reply: Vec<i32> = (0..44i32).map(|i| 500 + i).collect();
    let eos = 999i32;

    for mode in 0..3usize {
        let (single_spec, batched_spec, n_reqs) = match mode {
            0 => (false, false, 1usize),
            1 => (true, false, 1usize),
            _ => (false, true, 2usize),
        };
        let runner = CommitCountingRunner::new(1024, reply.clone(), eos, single_spec, batched_spec);
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(
            runner,
            SchedulerConfig {
                max_slots: 4,
                max_batch_tokens: 256,
                prefill_chunk_size: 256,
                interactive_batch_prefill_cap: 64,
            },
            Arc::clone(&metrics),
        );
        let mut rxs = Vec::with_capacity(n_reqs);
        for r in 0..n_reqs {
            let prompt: Vec<i32> = (0..48i32)
                .map(|i| 10 + (r as i32) * 200 + i)
                .collect();
            let (tx, rx) = mpsc::channel();
            sched.submit(RequestSubmission {
                req_id: (mode as u64) * 10 + (r as u64) + 1,
                priority: Priority::Interactive,
                prompt_tokens: prompt,
                sampling: SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    max_tokens: 38,
                    seed,
                    stop_tokens: vec![eos],
                },
                tx,
            });
            rxs.push(rx);
        }

        let mut decode_steps_seen = 0usize;
        let mut mid_decode_full_commits = 0usize;
        let mut steps = 0usize;
        while steps < 256 {
            let prev_full = sched.runner.full_commits;
            let active_before = metrics.requests_active.load(Ordering::Relaxed) as usize;
            let ran = sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10 + mode as u64, "step", e))?;
            if ran == 0 {
                break;
            }
            steps += 1;
            let active_after = metrics.requests_active.load(Ordering::Relaxed) as usize;
            let full_delta = sched.runner.full_commits - prev_full;
            if active_before == n_reqs && active_after == n_reqs && steps > n_reqs {
                decode_steps_seen += 1;
                mid_decode_full_commits += full_delta;
            }
        }
        let mut total_emitted = 0usize;
        for rx in rxs {
            while let Ok(ev) = rx.try_recv() {
                if ev.token_id.is_some() {
                    total_emitted += 1;
                }
            }
        }
        let expected_full = 3 * n_reqs;
        let spec_steps = metrics.spec_verify_steps_total.load(Ordering::Relaxed);
        let spec_ok = if mode == 0 {
            spec_steps == 0
        } else {
            spec_steps > 0
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + mode as u64,
            mid_decode_full_commits == n_reqs
                && decode_steps_seen > 0
                && spec_ok
                && sched.runner.full_commits == expected_full
                && sched.runner.dsa_only_commits >= n_reqs
                && total_emitted == 38 * n_reqs
                && sched.runner.inner.kv_pool.check_invariants().is_ok(),
            "Scheduler closes 31->32 SWA gap once on first post-prefill block, uses DSA-only within swa_stride, and commits full SWA at prefill completion & finish",
            || {
                format!(
                    "mode={mode} mid_full={mid_decode_full_commits} dsteps={decode_steps_seen} spec_steps={spec_steps} full={}/{expected_full} dsa_only={} emitted={} full_lens={:?} dsa_lens={:?}",
                    sched.runner.full_commits,
                    sched.runner.dsa_only_commits,
                    total_emitted,
                    sched.runner.full_commit_lens,
                    sched.runner.dsa_only_commit_lens
                )
            },
        )?;
        checks += 1;
    }

    Ok(checks)
}

struct HermesGuardAndSwaRunner {
    kv_pool: PagedKvPool,
    vocab: usize,
    think_close_id: i32,
    think_seq: Vec<i32>,
    answer_seq: Vec<i32>,
    eos_token: i32,
    full_commits: usize,
    dsa_only_commits: usize,
}

impl HermesGuardAndSwaRunner {
    fn new(
        vocab: usize,
        kv_blocks: usize,
        think_close_id: i32,
        think_seq: Vec<i32>,
        answer_seq: Vec<i32>,
        eos_token: i32,
    ) -> Self {
        let sparse = [0usize, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
        let is_swa: Vec<bool> = (0..42).map(|l| !sparse.contains(&l)).collect();
        let kv_pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, kv_blocks, KV_BLOCK_SIZE);
        Self {
            kv_pool,
            vocab,
            think_close_id,
            think_seq,
            answer_seq,
            eos_token,
            full_commits: 0,
            dsa_only_commits: 0,
        }
    }
}

impl ModelRunner for HermesGuardAndSwaRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.full_commits += 1;
        let seq_len = full_tokens.len();
        let n_full = seq_len / KV_BLOCK_SIZE;
        let min_b = seq_len
            .saturating_sub(self.kv_pool.window)
            .div_ceil(KV_BLOCK_SIZE);
        let snaps: Vec<(usize, Arc<Vec<u8>>)> = (min_b..n_full)
            .map(|b| (b, Arc::new(vec![0xA5u8; 4])))
            .collect();
        self.kv_pool.commit_prefix(seq, full_tokens, &snaps);
    }

    fn commit_prefix_dsa_only(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.dsa_only_commits += 1;
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let chosen = if let Some(close_pos) = hist.iter().rposition(|&t| t == self.think_close_id) {
                let ans_seen = hist.len().saturating_sub(close_pos + 1);
                if ans_seen < self.answer_seq.len() {
                    self.answer_seq[ans_seen]
                } else {
                    self.eos_token
                }
            } else {
                let idx = hist.len() % self.think_seq.len().max(1);
                if self.think_seq.is_empty() {
                    self.eos_token
                } else {
                    self.think_seq[idx]
                }
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

fn run_hermes_polish_swa_gap_and_think_guard_dst(
    seed: u64,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "hermes_polish_swa_gap_and_think_guard_dst";
    let mut rng = SimRng::new(seed ^ 0x4E8E_5A01);
    let mut checks = 0u64;

    let tg_def = ThinkGuardConfig {
        think_open_id: Some(900),
        think_close_id: Some(901),
        wrap_tokens: vec![910, 911, 912, 901],
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let tg_off = ThinkGuardConfig {
        wrap_frac: 0.0,
        ..tg_def.clone()
    };
    let tg_nan = ThinkGuardConfig {
        wrap_frac: f32::NAN,
        ..tg_def.clone()
    };
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        THINK_WRAP_MIN_MAX_TOKENS == 2048
            && THINK_WRAP_LARGE_CAP_THRESHOLD == 4096
            && THINK_WRAP_LARGE_CAP_MIN_RESERVE_TOKENS == 1536
            && THINK_WRAP_MAX_RESERVE_TOKENS == 4096
            && THINK_LOOP_MIN_SPAN == 8
            && THINK_LOOP_MAX_SPAN == 64
            && THINK_LOOP_REPEAT_THRESHOLD == 5
            && tg_def.think_budget_for_max_tokens(24_576) == Some(20_480)
            && tg_def.think_budget_for_max_tokens(8_192) == Some(6_553)
            && tg_def.think_budget_for_max_tokens(4_096) == Some(2_560)
            && tg_def.think_budget_for_max_tokens(2_048) == Some(1_638)
            && tg_def.think_budget_for_max_tokens(2_047).is_none()
            && tg_off.think_budget_for_max_tokens(24_576).is_none()
            && tg_nan.think_budget_for_max_tokens(24_576).is_none(),
        "ThinkGuardConfig budget calculation reserves max(1536, min(ceil((1-frac)*max_tokens), 4096)) for >=4096, preserves 2048->1638, and disables cleanly at <2048 or frac=0/NaN",
        || {
            format!(
                "24k={:?} 8k={:?} 4k={:?} 2k={:?} 2047={:?}",
                tg_def.think_budget_for_max_tokens(24_576),
                tg_def.think_budget_for_max_tokens(8_192),
                tg_def.think_budget_for_max_tokens(4_096),
                tg_def.think_budget_for_max_tokens(2_048),
                tg_def.think_budget_for_max_tokens(2_047)
            )
        },
    )?;
    checks += 1;

    for &period in &[1usize, 2, 3, 4, 8, 12, 16, 29, 32, 64] {
        let pat: Vec<i32> = (0..period).map(|i| 100 + ((i * 7 + (seed as usize)) % 400) as i32).collect();
        let reps = (THINK_LOOP_MIN_SPAN.div_ceil(period) * THINK_LOOP_REPEAT_THRESHOLD).max(THINK_LOOP_REPEAT_THRESHOLD);
        let mut seq: Vec<i32> = (0..7).map(|i| 700 + i).collect();
        for _ in 0..reps {
            seq.extend_from_slice(&pat);
        }
        let det = detect_think_repetition_loop(&seq);
        let mut mutated = seq.clone();
        if let Some(last) = mutated.last_mut() {
            *last ^= 0x1FF;
        }
        let det_mut = detect_think_repetition_loop(&mutated);
        check_invariant(
            SUITE,
            scenario,
            seed,
            10 + period as u64,
            det.is_some() && det_mut.is_none(),
            "detect_think_repetition_loop fires on >=5x repeats for periods 1..=64 and rejects 1-token divergence",
            || format!("period={period} det={det:?} det_mut={det_mut:?}"),
        )?;
    }

    let span_short = rng.range_usize(8, 32);
    let pat_short: Vec<i32> = (0..span_short).map(|i| 200 + i as i32).collect();
    let mut only_4x = Vec::with_capacity(span_short * 4);
    for _ in 0..4 {
        only_4x.extend_from_slice(&pat_short);
    }
    let pat_65: Vec<i32> = (0..65).map(|i| 300 + i as i32).collect();
    let mut five_65 = Vec::with_capacity(65 * 5);
    for _ in 0..5 {
        five_65.extend_from_slice(&pat_65);
    }
    let rand_nonrep: Vec<i32> = (0..400).map(|i| 1000 + i * 3 + (rng.next_u32() % 2) as i32).collect();
    check_invariant(
        SUITE,
        scenario,
        seed,
        90,
        detect_think_repetition_loop(&only_4x).is_none()
            && detect_think_repetition_loop(&five_65).is_none()
            && detect_think_repetition_loop(&rand_nonrep).is_none(),
        "detect_think_repetition_loop has zero false positives on 4x repeats, L=65 repeats, and varied reasoning streams",
        || {
            format!(
                "4x={:?} 65={:?} rand={:?}",
                detect_think_repetition_loop(&only_4x),
                detect_think_repetition_loop(&five_65),
                detect_think_repetition_loop(&rand_nonrep)
            )
        },
    )?;
    checks += 2;

    let (qfn_vocab, qfn_open, qfn_close, qfn_eos, qfn_nl, qfn_wrap) = if seed == (crate::harness::BASE_SEED_OFFSET + 1) {
        (
            248_320usize,
            248_068i32,
            248_069i32,
            248_046i32,
            198i32,
            vec![198, 200, 201, 248_069],
        )
    } else {
        (1024usize, 900i32, 901i32, 999i32, 198i32, vec![910, 911, 912, 901])
    };
    let tg_qfn = ThinkGuardConfig {
        think_open_id: Some(qfn_open),
        think_close_id: Some(qfn_close),
        wrap_tokens: qfn_wrap.clone(),
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let qfn_loop_pat: Vec<i32> = (0..10)
        .map(|i| 40 + ((i * 3 + (seed as usize)) % 120) as i32)
        .collect();
    let qfn_ans = vec![501i32, 502, 503];
    let mut qfn_ans_eos = qfn_ans.clone();
    qfn_ans_eos.push(qfn_eos);

    let mut p_qfn_think: Vec<i32> = (0..14).map(|i| 10 + i).collect();
    p_qfn_think.push(qfn_open);
    p_qfn_think.push(qfn_nl);
    let runner_qfn_on = HermesGuardAndSwaRunner::new(
        qfn_vocab,
        128,
        qfn_close,
        qfn_loop_pat.clone(),
        qfn_ans.clone(),
        qfn_eos,
    );
    let m_qfn_on = Arc::new(EngineMetrics::default());
    let mut sched_qfn_on = Scheduler::new(
        runner_qfn_on,
        SchedulerConfig::default(),
        Arc::clone(&m_qfn_on),
    )
    .with_think_guard(tg_qfn.clone());
    let (tx_qo, rx_qo) = mpsc::channel();
    sched_qfn_on.submit(RequestSubmission {
        req_id: 40,
        priority: Priority::Interactive,
        prompt_tokens: p_qfn_think,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 128,
            seed,
            stop_tokens: vec![qfn_eos],
        },
        tx: tx_qo,
    });
    for _ in 0..256 {
        if sched_qfn_on
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 95, "qfn think-nl step", e))?
            == 0
        {
            break;
        }
    }
    let mut qo_toks = Vec::new();
    let mut qo_fr = None;
    while let Ok(ev) = rx_qo.try_recv() {
        if let Some(tid) = ev.token_id {
            qo_toks.push(tid);
        }
        if ev.finished {
            qo_fr = ev.finish_reason;
        }
    }
    let qo_has_wrap = qo_toks
        .windows(qfn_wrap.len())
        .any(|w| w == qfn_wrap.as_slice());
    check_invariant(
        SUITE,
        scenario,
        seed,
        96,
        m_qfn_on.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && qo_has_wrap
            && qo_toks.ends_with(&qfn_ans_eos)
            && qo_fr == Some(FinishReason::Stop),
        "QFN prompt ending [..., think_open_id (248068), 198 (\\n)] activates ThinkGuard on admit_pending",
        || {
            format!(
                "lb={} has_wrap={qo_has_wrap} len={} fr={qo_fr:?}",
                m_qfn_on.think_loop_broken_total.load(Ordering::Relaxed),
                qo_toks.len()
            )
        },
    )?;

    let nothink_prompts = [
        vec![10, 11, 12, 13, qfn_open, qfn_close],
        vec![10, 11, 12, 13, qfn_open, qfn_nl, qfn_nl, qfn_close],
        vec![10, 11, 12, 13, qfn_open, qfn_nl, qfn_nl, qfn_close, qfn_nl, qfn_nl],
    ];
    for (ni, nt_prompt) in nothink_prompts.iter().enumerate() {
        let runner_nt = HermesGuardAndSwaRunner::new(
            qfn_vocab,
            128,
            -1,
            qfn_loop_pat.clone(),
            qfn_ans.clone(),
            qfn_eos,
        );
        let m_nt = Arc::new(EngineMetrics::default());
        let mut sched_nt = Scheduler::new(
            runner_nt,
            SchedulerConfig::default(),
            Arc::clone(&m_nt),
        )
        .with_think_guard(tg_qfn.clone());
        let (tx_nt, rx_nt) = mpsc::channel();
        sched_nt.submit(RequestSubmission {
            req_id: 50 + ni as u64,
            priority: Priority::Interactive,
            prompt_tokens: nt_prompt.clone(),
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 96,
                seed,
                stop_tokens: vec![qfn_eos],
            },
            tx: tx_nt,
        });
        for _ in 0..160 {
            if sched_nt
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (97 + ni) as u64, "nothink step", e))?
                == 0
            {
                break;
            }
        }
        let mut nt_toks = Vec::new();
        while let Ok(ev) = rx_nt.try_recv() {
            if let Some(tid) = ev.token_id {
                nt_toks.push(tid);
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            (97 + ni) as u64,
            m_nt.think_loop_broken_total.load(Ordering::Relaxed) == 0
                && m_nt.think_soft_closed_total.load(Ordering::Relaxed) == 0
                && nt_toks.len() == 96
                && !nt_toks.contains(&qfn_close),
            "NoThink prompts ([..., open, close] and [..., open, \\n, \\n, close]) do NOT activate ThinkGuard",
            || {
                format!(
                    "ni={ni} lb={} sc={} len={}",
                    m_nt.think_loop_broken_total.load(Ordering::Relaxed),
                    m_nt.think_soft_closed_total.load(Ordering::Relaxed),
                    nt_toks.len()
                )
            },
        )?;
    }
    checks += 4;

    if !is_heavy {
        return Ok(checks);
    }

    let swa_rem = 1 + (seed as usize % 15);
    let p1_len = 512 + 32 + swa_rem;
    let decode1_len = 640usize;
    let prompt1: Vec<i32> = (0..p1_len).map(|i| 20 + ((i * 13 + 7) % 600) as i32).collect();
    let nonrep_think: Vec<i32> = (0..700).map(|i| 100 + (i % 650) as i32).collect();
    let runner_swa = HermesGuardAndSwaRunner::new(1024, 256, 901, nonrep_think, vec![], 999);
    let m_swa = Arc::new(EngineMetrics::default());
    let mut sched_swa = Scheduler::new(
        runner_swa,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
        },
        Arc::clone(&m_swa),
    );
    let (tx1, rx1) = mpsc::channel();
    sched_swa.submit(RequestSubmission {
        req_id: 1,
        priority: Priority::Interactive,
        prompt_tokens: prompt1.clone(),
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: decode1_len,
            seed,
            stop_tokens: vec![999],
        },
        tx: tx1,
    });
    let mut turn1_out = Vec::with_capacity(decode1_len);
    for _ in 0..2048 {
        if sched_swa
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 100, "swa turn1 step", e))?
            == 0
        {
            break;
        }
    }
    while let Ok(ev) = rx1.try_recv() {
        if let Some(tid) = ev.token_id {
            turn1_out.push(tid);
        }
    }
    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&turn1_out);
    let expected_cached = (prompt2.len() / KV_BLOCK_SIZE) * KV_BLOCK_SIZE;
    for i in 0..37i32 {
        prompt2.push(750 + i);
    }
    let (tx2, rx2) = mpsc::channel();
    sched_swa.submit(RequestSubmission {
        req_id: 2,
        priority: Priority::Interactive,
        prompt_tokens: prompt2,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 4,
            seed,
            stop_tokens: vec![999],
        },
        tx: tx2,
    });
    for _ in 0..256 {
        if sched_swa
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 101, "swa turn2 step", e))?
            == 0
        {
            break;
        }
    }
    let mut turn2_cached = 0usize;
    while let Ok(ev) = rx2.try_recv() {
        turn2_cached = ev.cached_tokens;
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        102,
        turn1_out.len() == decode1_len
            && turn2_cached == expected_cached
            && sched_swa.runner.full_commits >= 4
            && sched_swa.runner.dsa_only_commits > 0
            && sched_swa.runner.kv_pool.check_invariants().is_ok(),
        "31-vs-32 SWA stride commits close gap on unaligned seq_len%16!=0 with >=512 decode so Turn 2 hits 100% of full blocks",
        || {
            format!(
                "p1_len={p1_len} dec1={} cached={turn2_cached}/{expected_cached} full={} dsa={}",
                turn1_out.len(),
                sched_swa.runner.full_commits,
                sched_swa.runner.dsa_only_commits
            )
        },
    )?;
    checks += 1;

    let loop_pat: Vec<i32> = (0..12).map(|i| 50 + i).collect();
    let ans_toks = vec![701, 702, 703];
    let runner_lb = HermesGuardAndSwaRunner::new(1024, 128, 901, loop_pat, ans_toks.clone(), 999);
    let m_lb = Arc::new(EngineMetrics::default());
    let mut sched_lb = Scheduler::new(
        runner_lb,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
        },
        Arc::clone(&m_lb),
    )
    .with_think_guard(tg_def.clone());
    let mut p_lb: Vec<i32> = (0..450).map(|i| 10 + (i % 30) as i32).collect();
    p_lb.push(900);
    let (tx_lb, rx_lb) = mpsc::channel();
    sched_lb.submit(RequestSubmission {
        req_id: 10,
        priority: Priority::Interactive,
        prompt_tokens: p_lb,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 256,
            seed,
            stop_tokens: vec![999],
        },
        tx: tx_lb,
    });
    for _ in 0..512 {
        if sched_lb
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 110, "loop-break step", e))?
            == 0
        {
            break;
        }
    }
    let mut lb_toks = Vec::new();
    let mut lb_fr = None;
    while let Ok(ev) = rx_lb.try_recv() {
        if let Some(tid) = ev.token_id {
            lb_toks.push(tid);
        }
        if ev.finished {
            lb_fr = ev.finish_reason;
        }
    }
    let mut ans_plus_eos = ans_toks.clone();
    ans_plus_eos.push(999);
    let has_wrap = lb_toks
        .windows(tg_def.wrap_tokens.len())
        .any(|w| w == tg_def.wrap_tokens.as_slice());
    let ends_with_ans = lb_toks.ends_with(&ans_plus_eos);
    check_invariant(
        SUITE,
        scenario,
        seed,
        111,
        m_lb.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && m_lb.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && has_wrap
            && ends_with_ans
            && lb_fr == Some(FinishReason::Stop)
            && m_lb.render_prometheus().contains("ti_think_loop_broken_total 1")
            && sched_lb.runner.kv_pool.check_invariants().is_ok(),
        "RequestPhase::Inject breaks degenerate think loop across SWA window boundary, emits exact wrap+</think>+answer, and increments ti_think_loop_broken_total",
        || {
            format!(
                "lb={} sc={} len={} has_wrap={has_wrap} ends_ans={ends_with_ans} fr={lb_fr:?}",
                m_lb.think_loop_broken_total.load(Ordering::Relaxed),
                m_lb.think_soft_closed_total.load(Ordering::Relaxed),
                lb_toks.len()
            )
        },
    )?;
    checks += 1;

    let mut nonrep_long = Vec::with_capacity(2200);
    for i in 0..2200usize {
        let v = 10 + ((i.wrapping_mul(37) ^ (i >> 2) ^ (i * i % 7919)) % 800) as i32;
        nonrep_long.push(v);
    }
    let runner_sc =
        HermesGuardAndSwaRunner::new(1024, 256, 901, nonrep_long.clone(), ans_toks.clone(), 999);
    let m_sc = Arc::new(EngineMetrics::default());
    let mut sched_sc = Scheduler::new(
        runner_sc,
        SchedulerConfig {
            max_slots: 2,
            max_batch_tokens: 512,
            prefill_chunk_size: 256,
            interactive_batch_prefill_cap: 64,
        },
        Arc::clone(&m_sc),
    )
    .with_think_guard(tg_def.clone());
    let mut p_sc: Vec<i32> = (0..15).map(|i| 1 + i).collect();
    p_sc.push(900);
    let (tx_sc, rx_sc) = mpsc::channel();
    sched_sc.submit(RequestSubmission {
        req_id: 20,
        priority: Priority::Interactive,
        prompt_tokens: p_sc.clone(),
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 2048,
            seed,
            stop_tokens: vec![999],
        },
        tx: tx_sc,
    });
    for _ in 0..2400 {
        if sched_sc
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 120, "soft-close step", e))?
            == 0
        {
            break;
        }
    }
    let mut sc_toks = Vec::new();
    let mut sc_fr = None;
    while let Ok(ev) = rx_sc.try_recv() {
        if let Some(tid) = ev.token_id {
            sc_toks.push(tid);
        }
        if ev.finished {
            sc_fr = ev.finish_reason;
        }
    }
    let sc_wrap_pos = sc_toks
        .windows(tg_def.wrap_tokens.len())
        .position(|w| w == tg_def.wrap_tokens.as_slice());
    check_invariant(
        SUITE,
        scenario,
        seed,
        121,
        m_sc.think_soft_closed_total.load(Ordering::Relaxed) == 1
            && m_sc.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && sc_wrap_pos == Some(1638)
            && sc_toks.ends_with(&ans_plus_eos)
            && sc_fr == Some(FinishReason::Stop)
            && m_sc.render_prometheus().contains("ti_think_soft_closed_total 1")
            && sched_sc.runner.kv_pool.check_invariants().is_ok(),
        "RequestPhase::Inject triggers near-cap soft-close at exact budget 1638 (max_tokens=2048, wrap_frac=0.80), emits wrap+</think>+answer, and preserves KV invariants",
        || {
            format!(
                "sc={} lb={} wrap_pos={sc_wrap_pos:?} len={} fr={sc_fr:?}",
                m_sc.think_soft_closed_total.load(Ordering::Relaxed),
                m_sc.think_loop_broken_total.load(Ordering::Relaxed),
                sc_toks.len()
            )
        },
    )?;

    let runner_noop = HermesGuardAndSwaRunner::new(1024, 128, 901, nonrep_long, ans_toks, 999);
    let m_noop = Arc::new(EngineMetrics::default());
    let mut sched_noop = Scheduler::new(
        runner_noop,
        SchedulerConfig::default(),
        Arc::clone(&m_noop),
    )
    .with_think_guard(tg_def);
    let (tx_np, rx_np) = mpsc::channel();
    sched_noop.submit(RequestSubmission {
        req_id: 30,
        priority: Priority::Interactive,
        prompt_tokens: p_sc,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 256,
            seed,
            stop_tokens: vec![999],
        },
        tx: tx_np,
    });
    for _ in 0..400 {
        if sched_noop
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 122, "noop step", e))?
            == 0
        {
            break;
        }
    }
    let mut np_toks = Vec::new();
    while let Ok(ev) = rx_np.try_recv() {
        if let Some(tid) = ev.token_id {
            np_toks.push(tid);
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        123,
        m_noop.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && m_noop.think_loop_broken_total.load(Ordering::Relaxed) == 0
            && np_toks.len() == 256
            && !np_toks.contains(&901),
        "ThinkGuard soft-close stays strictly no-op when max_tokens < 2048",
        || format!("len={} sc={}", np_toks.len(), m_noop.think_soft_closed_total.load(Ordering::Relaxed)),
    )?;
    checks += 2;

    Ok(checks)
}

struct ThinkEosRetryRunner {
    kv_pool: PagedKvPool,
    vocab: usize,
    prompt_len: usize,
    think_close_id: i32,
    think_body: Vec<i32>,
    answer_seq: Vec<i32>,
    eos_token: i32,
    spec_draft_in_think: bool,
}

impl ThinkEosRetryRunner {
    fn new(
        vocab: usize,
        prompt_len: usize,
        think_close_id: i32,
        think_body: Vec<i32>,
        answer_seq: Vec<i32>,
        eos_token: i32,
        spec_draft_in_think: bool,
    ) -> Self {
        let is_swa = vec![false; 4];
        let kv_pool = PagedKvPool::new(is_swa, 512, KvDtype::Q8, 64, KV_BLOCK_SIZE);
        Self {
            kv_pool,
            vocab,
            prompt_len,
            think_close_id,
            think_body,
            answer_seq,
            eos_token,
            spec_draft_in_think,
        }
    }
}

impl ModelRunner for ThinkEosRetryRunner {
    fn kv_window(&self) -> usize {
        self.kv_pool.window
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn allocate_seq(&mut self, prompt_tokens: &[i32]) -> Result<SeqKvState, String> {
        Ok(self.kv_pool.allocate_seq(prompt_tokens)?.0)
    }

    fn reserve_positions(
        &mut self,
        seq: &mut SeqKvState,
        add_tokens: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        self.kv_pool.reserve_positions(seq, add_tokens)
    }

    fn rollback_reserved_positions(&mut self, seq: &mut SeqKvState, orig_len: usize) {
        self.kv_pool.rollback_seq(seq, orig_len);
    }

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.kv_pool.commit_prefix(seq, full_tokens, &[]);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.kv_pool.free_seq(seq);
    }

    fn draft_tokens_with_history(
        &mut self,
        anchor_tok: i32,
        _anchor_pos: usize,
        _seq: &SeqKvState,
        history: &[i32],
        max_draft: usize,
        _sampling: &SamplingParams,
        _rng_state: &mut u64,
    ) -> Result<Vec<DraftCandidate>, String> {
        if !self.spec_draft_in_think
            || max_draft < 2
            || self.think_body.len() < 3
            || history.contains(&self.think_close_id)
            || anchor_tok != self.think_body[0]
        {
            return Ok(Vec::new());
        }
        Ok(vec![
            DraftCandidate {
                token_id: self.think_body[1],
                q_dist: vec![(self.think_body[1], 1.0)],
            },
            DraftCandidate {
                token_id: self.think_body[2],
                q_dist: vec![(self.think_body[2], 1.0)],
            },
        ])
    }

    fn finish_spec_verify(
        &mut self,
        seq: &mut SeqKvState,
        new_len: usize,
        _accepted_row: usize,
        _all_swa_slots: &[usize],
        _rollback_from: usize,
    ) -> Result<(), String> {
        self.kv_pool.rollback_seq(seq, new_len);
        Ok(())
    }

    fn step_batch(
        &mut self,
        _tokens: &[i32],
        _positions: &[i32],
        tok_histories: &[&[i32]],
        _seq_states: &[&SeqKvState],
        _phys_slots: &[(usize, usize)],
        logit_rows: &[usize],
    ) -> Result<Vec<f32>, String> {
        if logit_rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut logits = vec![-10.0f32; logit_rows.len() * self.vocab];
        for (out_i, &bi) in logit_rows.iter().enumerate() {
            let hist = tok_histories[bi];
            let chosen = if let Some(close_pos) = hist.iter().rposition(|&t| t == self.think_close_id) {
                let ans_seen = hist.len().saturating_sub(close_pos + 1);
                if ans_seen < self.answer_seq.len() {
                    self.answer_seq[ans_seen]
                } else {
                    self.eos_token
                }
            } else {
                let think_seen = hist.len().saturating_sub(self.prompt_len);
                if think_seen < self.think_body.len() {
                    self.think_body[think_seen]
                } else {
                    self.eos_token
                }
            };
            let cid = (chosen as usize).min(self.vocab - 1);
            logits[out_i * self.vocab + cid] = 20.0;
        }
        Ok(logits)
    }
}

fn run_wave12_passage_loop_and_think_eos_retry_dst(
    seed: u64,
    is_heavy: bool,
) -> Result<u64, SimFailure> {
    let scenario = "wave12_passage_loop_and_think_eos_retry_dst";
    let mut rng = SimRng::new(seed ^ 0x57A1_2E05);
    let mut checks = 0u64;

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        THINK_PASSAGE_NGRAM == 16
            && THINK_PASSAGE_WINDOW == 2000
            && THINK_PASSAGE_HISTORY_CAP == 8192
            && THINK_PASSAGE_CHECK_STRIDE == 256
            && THINK_PASSAGE_MIN_OCCURRENCES == 3
            && (THINK_PASSAGE_COVERAGE_THRESHOLD - 0.30).abs() < 1e-6
            && THINK_SINGLE_TOK_RUN_THRESHOLD == 64,
        "Wave-12 passage loop constants match spec (16-gram, 2000 win, >=3x, >=30%, 64x single-tok run)",
        || {
            format!(
                "ng={THINK_PASSAGE_NGRAM} win={THINK_PASSAGE_WINDOW} min={THINK_PASSAGE_MIN_OCCURRENCES} thr={THINK_PASSAGE_COVERAGE_THRESHOLD} run={THINK_SINGLE_TOK_RUN_THRESHOLD}"
            )
        },
    )?;
    checks += 1;

    let run_tok = 50 + rng.next_usize(400) as i32;
    let mut short_run: Vec<i32> = (0..32).map(|i| 600 + (i as i32)).collect();
    short_run.extend(core::iter::repeat_n(run_tok, THINK_SINGLE_TOK_RUN_THRESHOLD - 1));
    let mut exact_run = short_run.clone();
    exact_run.push(run_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        detect_think_passage_loop(&short_run).is_none()
            && detect_think_passage_loop(&exact_run) == Some(1.0),
        "detect_think_passage_loop ignores 63x run and triggers Some(1.0) at 64x single-token run",
        || {
            format!(
                "short={:?} exact={:?}",
                detect_think_passage_loop(&short_run),
                detect_think_passage_loop(&exact_run)
            )
        },
    )?;
    checks += 1;

    let passage_len = 240usize;
    let passage: Vec<i32> = (0..passage_len)
        .map(|i| 10_000 + ((i * 31 + (seed as usize)) % 20_000) as i32)
        .collect();
    let mut pos_seq = Vec::with_capacity(THINK_PASSAGE_WINDOW + 32);
    for r in 0..3usize {
        pos_seq.extend_from_slice(&passage);
        let gap = 420 + (r * 17);
        for g in 0..gap {
            pos_seq.push(40_000 + (r as i32) * 2000 + (g as i32) + ((seed & 0xff) as i32));
        }
    }
    let pos_cov = detect_think_passage_loop(&pos_seq);
    let pos_short = detect_think_passage_loop(&pos_seq[..THINK_PASSAGE_WINDOW - 1]);
    let pos_exact_period = detect_think_repetition_loop(&pos_seq);

    let mut two_occ = Vec::with_capacity(THINK_PASSAGE_WINDOW + 32);
    for r in 0..2usize {
        two_occ.extend_from_slice(&passage);
        for g in 0..800usize {
            two_occ.push(70_000 + (r as i32) * 3000 + (g as i32));
        }
    }
    let two_res = detect_think_passage_loop(&two_occ);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        pos_exact_period.is_none()
            && pos_short.is_none()
            && pos_cov.is_some_and(|c| c >= THINK_PASSAGE_COVERAGE_THRESHOLD && c <= 1.0)
            && two_res.is_none(),
        "detect_think_passage_loop catches 16-tok >=3x >=30% passage loops missed by <=64 periodic detector and rejects <3x or <2000-tok windows",
        || format!("pos={pos_cov:?} short={pos_short:?} rep={pos_exact_period:?} two={two_res:?}"),
    )?;
    checks += 1;

    let mut varied = Vec::with_capacity(4096);
    let mut prev = -1i32;
    for i in 0..4096usize {
        let mut t = if i % 29 < 4 {
            100 + ((i % 29) as i32)
        } else {
            1000 + rng.next_usize(16_000) as i32
        };
        if t == prev {
            t += 1;
        }
        prev = t;
        varied.push(t);
    }
    let varied_res = detect_think_passage_loop(&varied);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        varied_res.is_none(),
        "detect_think_passage_loop has 0 false positives on 4096 tokens of varied reasoning across all seeds",
        || format!("varied_res={varied_res:?}"),
    )?;
    checks += 1;

    let tg = ThinkGuardConfig {
        think_open_id: Some(900),
        think_close_id: Some(901),
        wrap_tokens: vec![910, 911, 901],
        wrap_frac: DEFAULT_THINK_WRAP_FRAC,
        enable_loop_break: true,
    };
    let think_body = vec![
        100 + rng.next_usize(50) as i32,
        160 + rng.next_usize(50) as i32,
        220 + rng.next_usize(50) as i32,
    ];
    let ans_seq = vec![300 + rng.next_usize(40) as i32, 350 + rng.next_usize(40) as i32];
    let eos_tok = 999i32;
    let prompt_open = vec![10, 11, 12, 900];

    for (mode_i, &use_spec) in [false, true].iter().enumerate() {
        let runner = ThinkEosRetryRunner::new(
            1024,
            prompt_open.len(),
            901,
            think_body.clone(),
            ans_seq.clone(),
            eos_tok,
            use_spec,
        );
        let metrics = Arc::new(EngineMetrics::default());
        let mut sched = Scheduler::new(runner, SchedulerConfig::default(), Arc::clone(&metrics))
            .with_think_guard(tg.clone());
        let (tx, rx) = mpsc::channel();
        sched.submit(RequestSubmission {
            req_id: 100 + mode_i as u64,
            priority: Priority::Interactive,
            prompt_tokens: prompt_open.clone(),
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_tokens: 64,
                seed,
                stop_tokens: vec![eos_tok],
            },
            tx,
        });
        for _ in 0..80 {
            if sched
                .step()
                .map_err(|e| SimFailure::new(SUITE, scenario, seed, (10 + mode_i) as u64, "eos retry step", e))?
                == 0
            {
                break;
            }
        }
        let mut toks = Vec::new();
        let mut fr = None;
        while let Ok(ev) = rx.try_recv() {
            if let Some(tid) = ev.token_id {
                toks.push(tid);
            }
            if ev.finished {
                fr = ev.finish_reason;
            }
        }
        let mut expected = think_body.clone();
        expected.push(901);
        expected.extend_from_slice(&ans_seq);
        expected.push(eos_tok);
        let spec_ok = if use_spec {
            metrics.spec_verify_steps_total.load(Ordering::Relaxed) >= 1
                && metrics.spec_accepted_tokens_total.load(Ordering::Relaxed) >= 2
        } else {
            metrics.spec_verify_steps_total.load(Ordering::Relaxed) == 0
        };
        check_invariant(
            SUITE,
            scenario,
            seed,
            (10 + mode_i) as u64,
            toks == expected
                && fr == Some(FinishReason::Stop)
                && metrics.think_close_retried_total.load(Ordering::Relaxed) == 1
                && metrics.render_prometheus().contains("ti_think_close_retried_total 1")
                && spec_ok
                && sched.runner.kv_pool.check_invariants().is_ok(),
            "try_intercept_think_eos injects single </think> on premature think EOS, preserves committed spec drafts, resumes answer, and increments ti_think_close_retried_total",
            || {
                format!(
                    "use_spec={use_spec} toks={toks:?} exp={expected:?} fr={fr:?} retried={} spec_steps={} spec_acc={}",
                    metrics.think_close_retried_total.load(Ordering::Relaxed),
                    metrics.spec_verify_steps_total.load(Ordering::Relaxed),
                    metrics.spec_accepted_tokens_total.load(Ordering::Relaxed)
                )
            },
        )?;
        checks += 1;
    }

    let runner_2eos = ThinkEosRetryRunner::new(
        1024,
        prompt_open.len(),
        901,
        think_body.clone(),
        Vec::new(),
        eos_tok,
        false,
    );
    let m_2eos = Arc::new(EngineMetrics::default());
    let mut sched_2eos = Scheduler::new(runner_2eos, SchedulerConfig::default(), Arc::clone(&m_2eos))
        .with_think_guard(tg.clone());
    let (tx2, rx2) = mpsc::channel();
    sched_2eos.submit(RequestSubmission {
        req_id: 102,
        priority: Priority::Interactive,
        prompt_tokens: prompt_open.clone(),
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 32,
            seed,
            stop_tokens: vec![eos_tok],
        },
        tx: tx2,
    });
    for _ in 0..40 {
        if sched_2eos
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 12, "second eos step", e))?
            == 0
        {
            break;
        }
    }
    let mut toks_2eos = Vec::new();
    let mut fr_2eos = None;
    while let Ok(ev) = rx2.try_recv() {
        if let Some(tid) = ev.token_id {
            toks_2eos.push(tid);
        }
        if ev.finished {
            fr_2eos = ev.finish_reason;
        }
    }
    let mut exp_2eos = think_body.clone();
    exp_2eos.push(901);
    exp_2eos.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        toks_2eos == exp_2eos
            && fr_2eos == Some(FinishReason::Stop)
            && m_2eos.think_close_retried_total.load(Ordering::Relaxed) == 1,
        "try_intercept_think_eos is single-shot: immediate second EOS after </think> terminates cleanly",
        || format!("toks={toks_2eos:?} fr={fr_2eos:?} retried={}", m_2eos.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    let runner_tight = ThinkEosRetryRunner::new(
        1024,
        prompt_open.len(),
        901,
        think_body.clone(),
        ans_seq.clone(),
        eos_tok,
        false,
    );
    let m_tight = Arc::new(EngineMetrics::default());
    let mut sched_tight = Scheduler::new(runner_tight, SchedulerConfig::default(), Arc::clone(&m_tight))
        .with_think_guard(tg.clone());
    let (tx3, rx3) = mpsc::channel();
    sched_tight.submit(RequestSubmission {
        req_id: 103,
        priority: Priority::Interactive,
        prompt_tokens: prompt_open,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: think_body.len() + 1,
            seed,
            stop_tokens: vec![eos_tok],
        },
        tx: tx3,
    });
    for _ in 0..20 {
        if sched_tight
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 13, "tight cap step", e))?
            == 0
        {
            break;
        }
    }
    let mut toks_tight = Vec::new();
    let mut fr_tight = None;
    while let Ok(ev) = rx3.try_recv() {
        if let Some(tid) = ev.token_id {
            toks_tight.push(tid);
        }
        if ev.finished {
            fr_tight = ev.finish_reason;
        }
    }
    let mut exp_tight = think_body.clone();
    exp_tight.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        13,
        toks_tight == exp_tight
            && fr_tight == Some(FinishReason::Stop)
            && m_tight.think_close_retried_total.load(Ordering::Relaxed) == 0,
        "try_intercept_think_eos skips retry when remaining max_tokens < 2",
        || format!("toks={toks_tight:?} fr={fr_tight:?} retried={}", m_tight.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    let prompt_nothink = vec![10, 11, 900, 901];
    let runner_nt = ThinkEosRetryRunner::new(
        1024,
        prompt_nothink.len(),
        -1,
        think_body,
        Vec::new(),
        eos_tok,
        false,
    );
    let m_nt = Arc::new(EngineMetrics::default());
    let mut sched_nt = Scheduler::new(runner_nt, SchedulerConfig::default(), Arc::clone(&m_nt))
        .with_think_guard(tg.clone());
    let (tx4, rx4) = mpsc::channel();
    sched_nt.submit(RequestSubmission {
        req_id: 104,
        priority: Priority::Interactive,
        prompt_tokens: prompt_nothink,
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 32,
            seed,
            stop_tokens: vec![eos_tok],
        },
        tx: tx4,
    });
    for _ in 0..20 {
        if sched_nt
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 14, "nothink eos step", e))?
            == 0
        {
            break;
        }
    }
    let mut nt_fr = None;
    while let Ok(ev) = rx4.try_recv() {
        if ev.finished {
            nt_fr = ev.finish_reason;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        14,
        nt_fr == Some(FinishReason::Stop)
            && m_nt.think_close_retried_total.load(Ordering::Relaxed) == 0,
        "try_intercept_think_eos does not fire when prompt starts outside think (NoThink)",
        || format!("fr={nt_fr:?} retried={}", m_nt.think_close_retried_total.load(Ordering::Relaxed)),
    )?;
    checks += 1;

    if !is_heavy {
        return Ok(checks);
    }

    let para: Vec<i32> = (0..240)
        .map(|i| 100 + ((i * 19 + (seed as usize)) % 700) as i32)
        .collect();
    let mut sched_para_seq = Vec::with_capacity(2400);
    for r in 0..4usize {
        sched_para_seq.extend_from_slice(&para);
        for g in 0..(360 + r * 23) {
            sched_para_seq.push(50 + ((r * 37 + g * 13 + (seed as usize)) % 800) as i32);
        }
    }
    let runner_pl = HermesGuardAndSwaRunner::new(1024, 128, 901, sched_para_seq, ans_seq.clone(), eos_tok);
    let m_pl = Arc::new(EngineMetrics::default());
    let mut sched_pl = Scheduler::new(runner_pl, SchedulerConfig::default(), Arc::clone(&m_pl))
        .with_think_guard(tg);
    let (tx_pl, rx_pl) = mpsc::channel();
    sched_pl.submit(RequestSubmission {
        req_id: 105,
        priority: Priority::Interactive,
        prompt_tokens: vec![10, 11, 12, 900],
        sampling: SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 4096,
            seed,
            stop_tokens: vec![eos_tok],
        },
        tx: tx_pl,
    });
    for _ in 0..3000 {
        if sched_pl
            .step()
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 15, "passage loop sched step", e))?
            == 0
        {
            break;
        }
    }
    let mut pl_toks = Vec::new();
    let mut pl_fr = None;
    while let Ok(ev) = rx_pl.try_recv() {
        if let Some(tid) = ev.token_id {
            pl_toks.push(tid);
        }
        if ev.finished {
            pl_fr = ev.finish_reason;
        }
    }
    let mut ans_plus_eos = ans_seq;
    ans_plus_eos.push(eos_tok);
    check_invariant(
        SUITE,
        scenario,
        seed,
        15,
        m_pl.think_loop_broken_total.load(Ordering::Relaxed) == 1
            && m_pl.think_soft_closed_total.load(Ordering::Relaxed) == 0
            && pl_toks.len() < 2560
            && pl_toks.ends_with(&ans_plus_eos)
            && pl_fr == Some(FinishReason::Stop)
            && sched_pl.runner.kv_pool.check_invariants().is_ok(),
        "Scheduler breaks non-periodic 240-token passage loop via detect_think_passage_loop before soft-close budget and resumes clean answer",
        || {
            format!(
                "lb={} sc={} len={} fr={pl_fr:?}",
                m_pl.think_loop_broken_total.load(Ordering::Relaxed),
                m_pl.think_soft_closed_total.load(Ordering::Relaxed),
                pl_toks.len()
            )
        },
    )?;
    checks += 1;

    Ok(checks)
}

fn run_wave14_bayesian_draft_moe_cost_and_bandit_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "wave14_bayesian_draft_policy_moe_cost_and_bandit";
    let mut rng = SimRng::new(seed ^ 0x5A14_B001);
    let mut checks = 0u64;

    let d_buckets = [2usize, 5, 7];
    let m_buckets = [1usize, 2, 3, 4, 5, 6, 7];
    let edge_ok = select_optimal_spec_k(&[], 0.48, &d_buckets) == 0
        && select_optimal_spec_k(&[0.9, 0.9, 0.9], 0.0, &d_buckets) == 3
        && select_optimal_spec_k(&[0.9, 0.9, 0.9], -0.5, &d_buckets) == 3
        && select_optimal_spec_k(&[0.9, 0.9, 0.9], f32::NAN, &d_buckets) == 3
        && select_optimal_spec_k(&[f32::NAN, 0.9, 0.9], 0.48, &d_buckets) == 0
        && select_optimal_spec_k(&[0.48], 0.48, &m_buckets) == 0
        && select_optimal_spec_k(&[0.99, 0.99, 0.99], 0.48, &d_buckets) == 3;
    let mut sel_oracle_ok = true;
    for case_i in 0..16usize {
        let len = rng.range_usize(1, 7);
        let probs: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
        let alpha = 0.2 + rng.next_f32() * 0.7;
        let buckets: &[usize] = if case_i % 2 == 0 { &d_buckets } else { &m_buckets };
        let got = select_optimal_spec_k(&probs, alpha, buckets);
        let mut cands: Vec<usize> = buckets
            .iter()
            .copied()
            .filter(|&b| b >= 1 && b <= len)
            .collect();
        cands.sort_unstable();
        cands.dedup();
        if cands.len() < 3 && !cands.contains(&len) {
            cands.push(len);
            cands.sort_unstable();
        }
        let mut e_tok = [0.0f64; 8];
        e_tok[0] = 1.0;
        let mut surv = 1.0f64;
        for (i, &p) in probs.iter().enumerate() {
            surv *= (p.clamp(0.0, 1.0)) as f64;
            e_tok[i + 1] = e_tok[i] + surv;
        }
        let mut exp_k = 0usize;
        let mut best_s = 1.0f64;
        let mut got_s = 1.0f64;
        for &k in &cands {
            let s = e_tok[k] / (1.0 + (alpha as f64) * (k as f64));
            if k == got {
                got_s = s;
            }
            if s > best_s {
                best_s = s;
                exp_k = k;
            }
        }
        if got != exp_k && (best_s - got_s).abs() > 1e-5 {
            sel_oracle_ok = false;
            break;
        }
        if got != 0 && !cands.contains(&got) {
            sel_oracle_ok = false;
            break;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        edge_ok && sel_oracle_ok,
        "select_optimal_spec_k matches pure-f64 oracle, enforces bucket filters, and handles alpha/NaN/tie edges",
        || format!("edge_ok={edge_ok} sel_oracle_ok={sel_oracle_ok}"),
    )?;
    checks += 1;

    let mut pol = BayesianDraftPolicy::new(0.48);
    let bin_probes = [0.10f32, 0.35, 0.55, 0.72, 0.85, 0.92, 0.96, 0.985, 0.998];
    let prior_rates: Vec<f64> = bin_probes.iter().map(|&p| pol.chance_rate(p)).collect();
    let prior_mono = prior_rates.windows(2).all(|w| w[0] <= w[1])
        && prior_rates.iter().all(|&r| (0.01..=0.999).contains(&r))
        && pol.lookup_rate(0) == 0.0
        && pol.lookup_rate(2) <= pol.lookup_rate(8)
        && pol.lookup_rate(8) <= pol.lookup_rate(20);
    let mid_before = pol.chance_rate(0.72);
    for _ in 0..40 {
        pol.observe_chances(&[0.998], 0);
    }
    let hi_after_miss = pol.chance_rate(0.998);
    let mid_unchanged = (pol.chance_rate(0.72) - mid_before).abs() < 1e-12;
    for _ in 0..40 {
        pol.observe_chances(&[0.35], 1);
    }
    let lo_after_hit = pol.chance_rate(0.35);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        prior_mono
            && hi_after_miss < prior_rates[8] - 0.35
            && mid_unchanged
            && lo_after_hit > prior_rates[1] + 0.25,
        "BayesianDraftPolicy 9-bin priors are monotonic, isolate per-bin updates, and converge under misses/hits",
        || {
            format!(
                "mono={prior_mono} hi=({:.3}->{hi_after_miss:.3}) lo=({:.3}->{lo_after_hit:.3}) mid_ok={mid_unchanged}",
                prior_rates[8], prior_rates[1]
            )
        },
    )?;
    checks += 1;

    let mut cpol = BayesianDraftPolicy::new(0.48);
    cpol.observe_cost(0, 10.0);
    cpol.observe_cost(99, 10.0);
    cpol.observe_cost(1, f64::NAN);
    cpol.observe_cost(1, -5.0);
    cpol.observe_draft_ms(f64::NAN);
    cpol.observe_draft_ms(-2.0);
    cpol.observe_draft_ms(2.5);
    for _ in 0..20 {
        cpol.observe_cost(1, 28.0);
        cpol.observe_cost(3, 48.0);
        cpol.observe_cost(6, 78.0);
        cpol.observe_cost(8, 98.0);
    }
    let c1 = cpol.cost_ms(1);
    let c3 = cpol.cost_ms(3);
    let c4_interp = cpol.cost_ms(4);
    let c6 = cpol.cost_ms(6);
    let c8 = cpol.cost_ms(8);
    let cost_ok = c1.is_finite()
        && c8.is_finite()
        && (c1 - 28.0).abs() < 4.0
        && (c6 - 78.0).abs() < 10.0
        && c3 < c4_interp
        && c4_interp < c6
        && (cpol.draft_ms() - 2.5).abs() < 1e-6;
    let k_fixed = cpol.select_neural_k(&[0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95], &d_buckets, 0.0);
    let k_high = cpol.select_neural_k(&[0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99], &d_buckets, 0.48);
    let k_low = cpol.select_neural_k(&[0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10], &d_buckets, 0.48);
    let mut stale_pol = cpol.clone();
    for _ in 0..70 {
        stale_pol.observe_cost(1, 28.0);
    }
    let k_probe = stale_pol.select_neural_k(&[0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92], &d_buckets, 0.48);
    let mut sfx_pol = cpol.clone();
    for _ in 0..16 {
        sfx_pol.observe_lookup(16, 5, 0);
    }
    let preskip_after_miss = sfx_pol.should_preskip_for_suffix(16, 5);
    for _ in 0..40 {
        cpol.observe_lookup(16, 5, 5);
    }
    let preskip_after = cpol.should_preskip_for_suffix(16, 5);
    let preskip_short = cpol.should_preskip_for_suffix(8, 5);
    let preskip_low_k = cpol.should_preskip_for_suffix(16, 3);
    let override_weak_nn = cpol.should_override_with_suffix(&[0.50, 0.50, 0.50, 0.50, 0.50], 0, false, 16, 5);
    let override_strong_nn = cpol.should_override_with_suffix(&[0.998, 0.998, 0.998, 0.998, 0.998, 0.998, 0.998], 7, false, 10, 2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        cost_ok
            && k_fixed == 7
            && k_high >= 5
            && k_low == 0
            && d_buckets.contains(&k_probe)
            && !preskip_after_miss
            && preskip_after
            && !preskip_short
            && !preskip_low_k
            && override_weak_nn
            && !override_strong_nn,
        "BayesianDraftPolicy factored cost_ms, stale probing, and 3-way Neural+Suffix arbitration behave monotonically",
        || {
            format!(
                "cost_ok={cost_ok} c=({c1:.1},{c3:.1},{c4_interp:.1},{c6:.1},{c8:.1}) k=({k_fixed},{k_high},{k_low},{k_probe}) pre=({preskip_after_miss},{preskip_after},{preskip_short},{preskip_low_k}) ov=({override_weak_nn},{override_strong_nn})"
            )
        },
    )?;
    checks += 1;

    let mut moe_cost = MoEDraftCostModel::new(256, 10);
    let u0 = moe_cost.uniq(0);
    let u1 = moe_cost.uniq(1);
    let mut uniq_ok = u0 == 0.0 && (u1 - 10.0).abs() < 1e-9;
    let mut prev_u = u1;
    let mut prev_delta = u1 - u0;
    for r in 2..=12usize {
        let ur = moe_cost.uniq(r);
        let delta = ur - prev_u;
        if !(ur > prev_u && ur <= 256.0 && delta <= prev_delta + 1e-9) {
            uniq_ok = false;
            break;
        }
        prev_u = ur;
        prev_delta = delta;
    }
    let true_p = [8.0f64, 1.2f64, 0.45f64];
    for i in 0..48usize {
        let r = 1 + ((i + (seed as usize)) % 8);
        let jitter = 1.0 + (rng.signed_f32(0.02) as f64);
        let ms = (true_p[0] + true_p[1] * (r as f64) + true_p[2] * moe_cost.uniq(r)) * jitter;
        moe_cost.observe_window(r, ms);
    }
    moe_cost.observe_draft(2.0);
    let mut pred_mono = moe_cost.ready();
    let mut pred_err_ok = true;
    let mut prev_pred = 0.0f64;
    for r in 1..=8usize {
        let pr = moe_cost.predict(r);
        let tr = true_p[0] + true_p[1] * (r as f64) + true_p[2] * moe_cost.uniq(r);
        if !pr.is_finite() || pr <= 0.0 || pr + 1e-9 < prev_pred {
            pred_mono = false;
        }
        if ((pr - tr).abs() / tr) > 0.15 {
            pred_err_ok = false;
        }
        prev_pred = pr;
    }

    let joint = vec![
        vec![0.95, 0.90, 0.85, 0.78],
        vec![0.40, 0.20, 0.10, 0.05],
    ];
    let shares_qfn = moe_cost.allocate_shares(&joint, 5, 8);
    let mut flat_cost = MoEDraftCostModel::new(256, 8);
    for i in 0..48usize {
        let r = 1 + ((i + (seed as usize)) % 8);
        let ms = 10.0 + 0.15 * (r as f64);
        flat_cost.observe_window(r, ms);
    }
    flat_cost.observe_draft(0.5);
    let shares_q35 = flat_cost.allocate_shares(&joint, 5, 8);
    let mut steep_cost = MoEDraftCostModel::new(256, 10);
    for i in 0..48usize {
        let r = 1 + ((i + (seed as usize)) % 8);
        let ms = 5.0 + 18.0 * (r as f64) + 1.5 * steep_cost.uniq(r);
        steep_cost.observe_window(r, ms);
    }
    let med_joint = vec![vec![0.50, 0.30, 0.15], vec![0.45, 0.25, 0.10]];
    let shares_steep = steep_cost.allocate_shares(&med_joint, 4, 8);
    let shares_ok = shares_qfn.len() == 2
        && shares_qfn.iter().all(|&s| (1..=5).contains(&s))
        && shares_qfn.iter().sum::<usize>() <= 8
        && shares_qfn[0] >= shares_qfn[1]
        && shares_q35.iter().sum::<usize>() >= shares_qfn.iter().sum::<usize>()
        && shares_q35[0] >= shares_q35[1]
        && shares_steep == vec![1, 1];
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        uniq_ok && pred_mono && pred_err_ok && shares_ok,
        "MoEDraftCostModel uniq is concave, NNLS predict is monotonic & accurate, and allocate_shares prioritizes high-prob slots while throttling steep MoE cost",
        || {
            format!(
                "uniq={uniq_ok} mono={pred_mono} err={pred_err_ok} qfn={shares_qfn:?} q35={shares_q35:?} steep={shares_steep:?}"
            )
        },
    )?;
    checks += 1;

    let mut b_on = MultiSlotSpecBandit::new(true);
    let mut b_off = MultiSlotSpecBandit::new(false);
    let init_tie_ok = b_on.choose_enable_spec() && !b_off.choose_enable_spec();
    for _ in 0..4 {
        b_on.observe(true, 12, 50.0);
        b_on.observe(false, 4, 50.0);
        b_off.observe(true, 4, 120.0);
        b_off.observe(false, 4, 40.0);
    }
    let mut on_votes = 0usize;
    let mut off_votes = 0usize;
    for _ in 0..32 {
        if b_on.choose_enable_spec() {
            on_votes += 1;
        }
        if !b_off.choose_enable_spec() {
            off_votes += 1;
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        init_tie_ok && on_votes == 31 && off_votes == 31,
        "MultiSlotSpecBandit respects prefer_on tie-break, converges to faster arm, and keeps 1/32 periodic exploration probe",
        || format!("init_tie={init_tie_ok} on_votes={on_votes} off_votes={off_votes}"),
    )?;
    checks += 1;

    let buckets_ok = QWEN4_DFLASH2_BUCKETS == [1, 2, 3, 5, 7];
    let mut t5_pol = BayesianDraftPolicy::new(0.30);
    t5_pol.observe_draft_ms(3.5);
    for _ in 0..12 {
        t5_pol.observe_cost(1, 26.5);
        t5_pol.observe_cost(2, 34.5);
        t5_pol.observe_cost(3, 42.5);
        t5_pol.observe_cost(4, 50.5);
        t5_pol.observe_cost(6, 66.5);
        t5_pol.observe_cost(8, 82.5);
    }
    let k_t5_mid = t5_pol.select_neural_k(
        &[0.60, 0.35, 0.20, 0.15, 0.10, 0.10, 0.10],
        QWEN4_DFLASH2_BUCKETS,
        0.30,
    );
    let k_t5_med3 = t5_pol.select_neural_k(
        &[0.85, 0.80, 0.72, 0.20, 0.15, 0.10, 0.10],
        QWEN4_DFLASH2_BUCKETS,
        0.30,
    );
    let k_t5_dead = t5_pol.select_neural_k(
        &[0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        QWEN4_DFLASH2_BUCKETS,
        0.30,
    );
    let mut drift_pol = BayesianDraftPolicy::new(0.30);
    drift_pol.observe_draft_ms(3.0);
    for _ in 0..6 {
        drift_pol.observe_cost(8, 110.0);
    }
    for _ in 0..26 {
        drift_pol.observe_cost(1, 24.0);
    }
    drift_pol.observe_cost(6, 56.0);
    let mut mono_costs_ok = true;
    let mut prev_c = 0.0f64;
    for t in 1..=8usize {
        let ct = drift_pol.cost_ms(t);
        if !ct.is_finite() || ct + 1e-6 < prev_c {
            mono_costs_ok = false;
            break;
        }
        prev_c = ct;
    }
    let k_recover = drift_pol.select_neural_k(
        &[0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45],
        QWEN4_DFLASH2_BUCKETS,
        0.30,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        buckets_ok
            && (1..=2).contains(&k_t5_mid)
            && (2..=3).contains(&k_t5_med3)
            && k_t5_dead == 0
            && mono_costs_ok
            && k_recover >= 1,
        "Wave-15A BayesianDraftPolicy expands buckets to [1,2,3,5,7], avoids post-draft raw_m1 over-skipping, keeps costs monotonic, and recovers within 24 steps",
        || {
            format!(
                "buckets={buckets_ok} mid={k_t5_mid} med3={k_t5_med3} dead={k_t5_dead} mono={mono_costs_ok} rec={k_recover}"
            )
        },
    )?;
    checks += 1;

    let cap_ok = compute_batched_per_slot_k(2, 6, 3) == 3
        && compute_batched_per_slot_k(3, 5, 3) == 2
        && compute_batched_per_slot_k(4, 4, 3) == 1
        && compute_batched_per_slot_k(1, 6, 3) == 3
        && compute_batched_per_slot_k(4, 4, 7) == 1
        && compute_batched_per_slot_k(0, 4, 3) == 0
        && compute_batched_per_slot_k(4, 0, 3) == 0
        && compute_batched_per_slot_k(4, 4, 0) == 0;
    let mut fast_on = MultiSlotSpecBandit::new(false);
    let mut fast_off = MultiSlotSpecBandit::new(true);
    let mut fast_on_votes = 0usize;
    let mut fast_off_votes = 0usize;
    for step in 0..16usize {
        let pick_on = fast_on.choose_enable_spec();
        if pick_on {
            fast_on.observe(true, 10, 40.0);
        } else {
            fast_on.observe(false, 4, 40.0);
        }
        let pick_off = fast_off.choose_enable_spec();
        if pick_off {
            fast_off.observe(true, 4, 90.0);
        } else {
            fast_off.observe(false, 4, 35.0);
        }
        if step >= 4 {
            if pick_on {
                fast_on_votes += 1;
            }
            if !pick_off {
                fast_off_votes += 1;
            }
        }
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        cap_ok && fast_on_votes == 12 && fast_off_votes == 12,
        "Wave-15A compute_batched_per_slot_k caps c=4 to k=1 and MultiSlotSpecBandit converges within 4 warmup steps from opposite priors",
        || format!("cap_ok={cap_ok} fast_on={fast_on_votes}/12 fast_off={fast_off_votes}/12"),
    )?;
    checks += 1;

    Ok(checks)
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_hash: Option<(u64, u64)> = None;
    let mut first_bspec_hash: Option<(u64, u64)> = None;
    let mut first_w10_bspec_hash: Option<(u64, u64)> = None;

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_exact_priority_and_radix_scenario(seed)?;
        checks += run_sampler_and_specinfer_diff(seed)?;
        checks += run_chunked_prefill_swa_invariant(seed)?;
        checks += run_speculative_rollback_dst(seed)?;
        checks += run_oom_abort_scenario(seed)?;
        checks += run_wave8a_compact_logits_and_controllers_diff(seed)?;
        checks += run_wave9a_spec_controllers_dst(seed)?;
        checks += run_wave10a_sched_controllers_and_compact_z_dst(seed, is_heavy, idx == 0)?;
        checks += run_wave8a_suffix_drafter_and_lossless_mc_dst(seed, is_heavy, idx == 0)?;
        checks += run_wave11_long_suffix_and_dsa_only_commit_dst(seed, is_heavy, idx == 0)?;
        checks += run_hermes_polish_swa_gap_and_think_guard_dst(seed, is_heavy)?;
        checks += run_wave12_passage_loop_and_think_eos_retry_dst(seed, is_heavy)?;
        checks += run_wave14_bayesian_draft_moe_cost_and_bandit_dst(seed)?;
        let (bspec_checks, bspec_hash) = run_wave8a_batched_spec_c2_to_c4_dst(seed, cfg.ticks)?;
        checks += bspec_checks;
        if first_bspec_hash.is_none() {
            first_bspec_hash = Some((seed, bspec_hash));
        }
        let (w10_b_checks, w10_b_hash) = run_wave10a_batched_spec_multi_k_dst(seed, cfg.ticks)?;
        checks += w10_b_checks;
        if first_w10_bspec_hash.is_none() {
            first_w10_bspec_hash = Some((seed, w10_b_hash));
        }
        let (batch_checks, trace_hash) = run_chaotic_continuous_batching_dst(seed, cfg.ticks)?;
        checks += batch_checks;

        if first_seed_hash.is_none() {
            first_seed_hash = Some((seed, trace_hash));
        }

        report.seeds_run += 1;
        report.ticks_total += cfg.ticks + 40;
        report.checks_passed += checks;
    }

    for &seed in cfg.heavy_seeds() {
        report.checks_passed += run_specinfer_monte_carlo(seed)?;
    }

    if let Some((seed, expected_hash)) = first_seed_hash {
        let (_, replay_hash) = run_chaotic_continuous_batching_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "deterministic_replay",
            seed,
            cfg.ticks,
            replay_hash == expected_hash,
            "identical seed produces bit-identical scheduler DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, expected_hash)) = first_bspec_hash {
        let (_, replay_hash) = run_wave8a_batched_spec_c2_to_c4_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "batched_spec_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 64),
            replay_hash == expected_hash,
            "identical seed produces bit-identical batched spec c=2..4 DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }
    if let Some((seed, expected_hash)) = first_w10_bspec_hash {
        let (_, replay_hash) = run_wave10a_batched_spec_multi_k_dst(seed, cfg.ticks)?;
        check_invariant(
            SUITE,
            "wave10a_batched_spec_multi_k_deterministic_replay",
            seed,
            cfg.ticks.clamp(24, 64),
            replay_hash == expected_hash,
            "identical seed produces bit-identical Wave-10 multi-k batched spec DST trace",
            || format!("first=0x{expected_hash:016x} replay=0x{replay_hash:016x}"),
        )?;
        report.checks_passed += 1;
    }

    Ok(report)
}
