use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use ti_kv::{KvDtype, PagedKvPool, SeqKvState};
use ti_sched::{
    compute_target_probs, sample_token, specinfer_verify_step, DraftCandidate, EngineMetrics,
    FinishReason, MockModelRunner, ModelRunner, Priority, RequestSubmission, SamplingParams,
    Scheduler, SchedulerConfig, StepDelta,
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

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);
    let mut first_seed_hash: Option<(u64, u64)> = None;

    for &seed in &cfg.seeds {
        let mut checks = 0u64;
        checks += run_exact_priority_and_radix_scenario(seed)?;
        checks += run_sampler_and_specinfer_diff(seed)?;
        checks += run_chunked_prefill_swa_invariant(seed)?;
        checks += run_speculative_rollback_dst(seed)?;
        checks += run_oom_abort_scenario(seed)?;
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

    Ok(report)
}
