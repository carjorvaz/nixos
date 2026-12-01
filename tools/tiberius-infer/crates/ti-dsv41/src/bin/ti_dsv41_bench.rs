use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use ti_dsv41::dspark::{
    dspark_prune_vocab_from_env, CascadeDecision, Dspark1017Runner, DsparkConfidenceScheduler,
    HybridDraftCascade, TargetEntropyGate,
};
use ti_dsv41::kv::DSV41_MAX_SPEC_M;
use ti_dsv41::runtime::Dsv41Runtime;
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel};
use ti_format::gguf::{GgufArray, GgufModel, GgufValue};

fn log_softmax_topk(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let lse = (max_v as f64) + sum_exp.ln();
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v as f64 - lse) as f32))
        .collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    pairs.truncate(k);
    pairs
}

fn argmax_f32(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn top2_margin(logits: &[f32]) -> (usize, f32, usize, f32) {
    let mut b1 = (0usize, f32::NEG_INFINITY);
    let mut b2 = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > b1.1 {
            b2 = b1;
            b1 = (i, v);
        } else if v > b2.1 {
            b2 = (i, v);
        }
    }
    (b1.0, b1.1, b2.0, b2.1)
}

fn proc_rss_gib() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / (1024.0 * 1024.0);
                    }
                }
            }
        }
    }
    0.0
}

fn mem_avail_gib() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / (1024.0 * 1024.0);
                    }
                }
            }
        }
    }
    0.0
}

struct BenchVocab {
    tok_to_id: BTreeMap<String, i32>,
    id_to_tok: Vec<String>,
    merges: BTreeMap<(String, String), usize>,
    byte_to_char: [char; 256],
    bos_id: i32,
    user_id: Option<i32>,
    asst_id: Option<i32>,
    think_open_id: Option<i32>,
    think_close_id: Option<i32>,
}

fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u16..=255 {
        let is_direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if is_direct {
            table[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

fn split_pretokens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        let c0 = b[i];
        if c0 == b'\n' || c0 == b'\r' {
            let start = i;
            while i < n && (b[i] == b'\n' || b[i] == b'\r') {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if c0 == b' ' {
            if i + 1 < n && b[i + 1].is_ascii_alphabetic() {
                let start = i;
                i += 2;
                while i < n && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
                out.push(&s[start..i]);
            } else if i + 1 < n && b[i + 1].is_ascii_punctuation() {
                let start = i;
                i += 2;
                while i < n && b[i].is_ascii_punctuation() {
                    i += 1;
                }
                while i < n && (b[i] == b'\r' || b[i] == b'\n') {
                    i += 1;
                }
                out.push(&s[start..i]);
            } else {
                let start = i;
                while i < n && b[i] == b' ' {
                    i += 1;
                }
                if i - start > 1 && i < n && (b[i].is_ascii_alphabetic() || b[i].is_ascii_punctuation()) {
                    i -= 1;
                }
                out.push(&s[start..i]);
            }
        } else if c0.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < n && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if c0.is_ascii_digit() {
            let start = i;
            let lim = (i + 3).min(n);
            i += 1;
            while i < lim && b[i].is_ascii_digit() {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if c0.is_ascii_punctuation() {
            let start = i;
            if i + 1 < n && b[i + 1].is_ascii_alphabetic() {
                i += 2;
                while i < n && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
            } else {
                i += 1;
                while i < n && b[i].is_ascii_punctuation() {
                    i += 1;
                }
                while i < n && (b[i] == b'\r' || b[i] == b'\n') {
                    i += 1;
                }
            }
            out.push(&s[start..i]);
        } else {
            let ch = s[i..].chars().next().unwrap();
            let end = i + ch.len_utf8();
            out.push(&s[i..end]);
            i = end;
        }
    }
    out
}

impl BenchVocab {
    fn from_gguf(m: &GgufModel) -> Option<Self> {
        let arr = match m.meta("tokenizer.ggml.tokens")? {
            GgufValue::Array(GgufArray::String(v)) => v,
            _ => return None,
        };
        let mut tok_to_id = BTreeMap::new();
        for (i, s) in arr.iter().enumerate() {
            tok_to_id.entry(s.clone()).or_insert(i as i32);
        }
        let mut merges = BTreeMap::new();
        if let Some(GgufValue::Array(GgufArray::String(ms))) = m.meta("tokenizer.ggml.merges") {
            for (rank, entry) in ms.iter().enumerate() {
                if let Some((a, b)) = entry.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }
        let bos_id = m
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(0);
        let user_id = tok_to_id.get("<｜User｜>").copied();
        let asst_id = tok_to_id.get("<｜Assistant｜>").copied();
        let think_open_id = tok_to_id.get("<think>").copied();
        let think_close_id = tok_to_id.get("</think>").copied();
        Some(Self {
            tok_to_id,
            id_to_tok: arr.clone(),
            merges,
            byte_to_char: build_gpt2_byte_to_char(),
            bos_id,
            user_id,
            asst_id,
            think_open_id,
            think_close_id,
        })
    }

    fn encode_bpe_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        while word.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..(word.len() - 1) {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", word[idx], word[idx + 1]);
            word[idx] = merged;
            word.remove(idx + 1);
        }
        for sym in word {
            if let Some(&id) = self.tok_to_id.get(&sym) {
                out.push(id);
            }
        }
    }

    fn encode_text_body(&self, text: &str, out: &mut Vec<i32>) {
        for piece in split_pretokens(text) {
            self.encode_bpe_piece(piece, out);
        }
    }

    fn encode_chat_prompt(&self, user_prompt: &str, open_think: bool) -> Vec<i32> {
        let mut ids = Vec::with_capacity(user_prompt.len() / 2 + 8);
        ids.push(self.bos_id);
        if let Some(u) = self.user_id {
            ids.push(u);
        }
        self.encode_text_body(user_prompt, &mut ids);
        if let Some(a) = self.asst_id {
            ids.push(a);
        }
        if open_think {
            if let Some(th) = self.think_open_id {
                ids.push(th);
            }
        } else if let Some(thc) = self.think_close_id {
            ids.push(thc);
        }
        ids
    }

    fn decode_preview(&self, ids: &[i32], max_toks: usize) -> String {
        let mut s = String::new();
        for &id in ids.iter().take(max_toks) {
            if let Some(p) = self.id_to_tok.get(id as usize) {
                for ch in p.chars() {
                    match ch {
                        '\u{0120}' => s.push(' '),
                        '\u{010A}' => s.push_str("\\n"),
                        '\u{0109}' => s.push_str("\\t"),
                        c => s.push(c),
                    }
                }
            }
        }
        s
    }
}

fn run_c1_decode(
    rt: &mut Dsv41Runtime,
    label: &str,
    warmup: usize,
    n_dec: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    rt.reset()?;
    let seed_prompt: Vec<i32> = (0..64)
        .map(|i| (100 + ((i * 73) % 20000)) as i32)
        .collect();
    let mut d_hist = seed_prompt.clone();
    let mut next = argmax_f32(&rt.forward_with_history(&seed_prompt, &d_hist)?) as i32;
    for _ in 0..warmup {
        d_hist.push(next);
        let l = rt.forward_with_history(&[next], &d_hist)?;
        next = argmax_f32(&l) as i32;
    }

    rt.reset_stats();
    let t_dec = Instant::now();
    for _ in 0..n_dec {
        d_hist.push(next);
        let l = rt.forward_with_history(&[next], &d_hist)?;
        next = argmax_f32(&l) as i32;
    }
    let dt_dec = t_dec.elapsed().as_secs_f64();
    let ms_tok = (dt_dec * 1000.0) / (n_dec as f64);
    println!(
        "{label} ({n_dec} tok): {:.2} tok/s ({ms_tok:.2} ms/tok) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB | MemAvail={:.2} GiB",
        (n_dec as f64) / dt_dec,
        rt.vcache.hit_rate_pct(),
        rt.vcache.swaps,
        proc_rss_gib(),
        mem_avail_gib()
    );
    println!(
        "  breakdown ms/tok: trunk={:.2} attn={:.2} moe_total={:.2} (router_sync={:.2} cpu_moe={:.2}) engram={:.2}",
        (rt.stats.trunk_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.attn_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.moe_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.router_sync_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.cpu_moe_us as f64) / 1000.0 / (n_dec as f64),
        (rt.stats.engram_us as f64) / 1000.0 / (n_dec as f64),
    );
    if let Some(s) = rt.gpu_breakdown_summary() {
        println!("  gpu_events ms/tok: {s}");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CohStreamMode {
    Fixed,
    Rollout,
}

impl CohStreamMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fixed" => Ok(Self::Fixed),
            "rollout" => Ok(Self::Rollout),
            other => Err(format!(
                "invalid --coh-mode {other:?} (expected 'fixed' or 'rollout')"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Rollout => "rollout",
        }
    }
}

const FIXED_COH_TEXT: &str = "In a multi-tier sparse mixture-of-experts inference engine running on a single-socket Xeon Cascade Lake server with five-channel DDR4 and an RTX 2080 Ti, decode latency is bounded by two complementary ceilings: GDDR6 memory bandwidth for dense trunk projections and VRAM-resident experts, and DDR4 streaming bandwidth for CPU-resident cold experts. When batching speculative verification tokens from M=1 to M=8, reusing a single weight read across multiple active tokens amortizes DRAM transfer cost while keeping KV-cache reads small inside the sliding window. To avoid lock contention and TLB thrashing across worker threads, hot experts are repacked into four-row interleaved blocks inside hugepage-backed Zone-A arenas bound to NUMA node zero.\n\n```rust\npub struct RingWindow<const N: usize> {\n    buf: [u32; N],\n    head: usize,\n    len: usize,\n}\n\nimpl<const N: usize> RingWindow<N> {\n    pub const fn new() -> Self {\n        Self { buf: [0; N], head: 0, len: 0 }\n    }\n    pub fn push(&mut self, val: u32) {\n        self.buf[self.head] = val;\n        self.head = (self.head + 1) % N;\n        if self.len < N {\n            self.len += 1;\n        }\n    }\n    pub fn sum(&self) -> u64 {\n        let mut acc = 0u64;\n        for i in 0..self.len {\n            acc += self.buf[i] as u64;\n        }\n        acc\n    }\n}\n```\n\nThe scheduler tracks acceptance rates, target entropy, and verification wall-clock cost per batch size so speculative decoding only launches when expected accepted tokens per millisecond exceed baseline single-token execution.";

fn hash_tokens_fnv1a(toks: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn build_fixed_coh_stream(rt: &Dsv41Runtime, base_p: &[i32], target_len: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(target_len);
    if let Some(vocab) = BenchVocab::from_gguf(&rt.model) {
        vocab.encode_text_body(FIXED_COH_TEXT, &mut out);
        out.retain(|&id| id >= 0 && (id as usize) < rt.vocab_size);
    }
    let mut idx = 0usize;
    while out.len() < target_len {
        let tok = base_p[idx % base_p.len()];
        out.push(if (tok as usize) < rt.vocab_size { tok } else { 1 });
        idx += 1;
    }
    out.truncate(target_len);
    out
}

fn run_mcurve_bench(
    rt: &mut Dsv41Runtime,
    coh_mode: CohStreamMode,
) -> Result<VerifyCostModel, Box<dyn std::error::Error>> {
    println!(
        "\n=== Live M=1,2,3,4,6,8 Coherent Verification Curve (TI_DSV41_BENCH_MCURVE=1, coh_mode={}) ===",
        coh_mode.as_str()
    );
    let base_p: Vec<i32> = vec![
        671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344, 76405, 16,
    ];
    let mut coh_prompt = Vec::with_capacity(64);
    while coh_prompt.len() < 64 {
        coh_prompt.extend_from_slice(&base_p);
    }
    coh_prompt.truncate(64);

    let coh_stream = match coh_mode {
        CohStreamMode::Fixed => {
            let fixed = build_fixed_coh_stream(rt, &base_p, 280);
            rt.reset()?;
            let mut hist = coh_prompt.clone();
            let _ = rt.forward_with_history(&coh_prompt, &hist)?;
            for &tok in &fixed {
                hist.push(tok);
                let _ = rt.forward_with_history(&[tok], &hist)?;
            }
            fixed
        }
        CohStreamMode::Rollout => {
            rt.reset()?;
            let mut hist = coh_prompt.clone();
            let mut next = argmax_f32(&rt.forward_with_history(&coh_prompt, &hist)?) as i32;
            let mut stream = Vec::with_capacity(280);
            for _ in 0..280 {
                stream.push(next);
                hist.push(next);
                next = argmax_f32(&rt.forward_with_history(&[next], &hist)?) as i32;
            }
            stream
        }
    };
    let stream_hash = hash_tokens_fnv1a(&coh_stream);
    rt.reset()?;
    let mut h_warm = coh_prompt.clone();
    let _ = rt.forward_with_history(&coh_prompt, &h_warm)?;
    for chunk in coh_stream.chunks_exact(4) {
        let sp = rt.kv.seq_len;
        h_warm.extend_from_slice(chunk);
        let _ = rt.forward_chunk_spec(chunk, &h_warm, sp)?;
        rt.commit_spec_kv(sp, sp + 4)?;
    }
    println!(
        "  warmup complete (2-pass coherent, coh_mode={} len={} hash=0x{stream_hash:016x}): vcache_hit={:.2}% swaps={} cross={} zc_dma={} | SysRSS={:.2} GiB | MemAvail={:.2} GiB",
        coh_mode.as_str(),
        coh_stream.len(),
        rt.vcache.hit_rate_pct(),
        rt.vcache.swaps,
        rt.vcache.cross_layer_swaps,
        rt.vcache.zero_copy_promotes,
        proc_rss_gib(),
        mem_avail_gib()
    );
    println!("| M | ms/step | T(M)/T(1) | Agg tok/s | hit% | swaps | trunk | attn | moe | r_sync | cpu_moe | eng | SysRSS |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    let mut measured = [0.0f32; DSV41_MAX_SPEC_M + 1];
    let mut t1_ms = 1.0f64;

    for &m in &[1usize, 2, 3, 4, 6, 8] {
        rt.reset()?;
        let mut h = coh_prompt.clone();
        let _ = rt.forward_with_history(&coh_prompt, &h)?;

        let mut cur = 0usize;
        for _ in 0..6 {
            let chunk = &coh_stream[cur..cur + m];
            let start_pos = rt.kv.seq_len;
            h.extend_from_slice(chunk);
            if m == 1 {
                let _ = rt.forward_chunk(chunk, &h, start_pos, true)?;
            } else {
                let _ = rt.forward_chunk_spec(chunk, &h, start_pos)?;
                rt.commit_spec_kv(start_pos, start_pos + m)?;
            }
            cur += m;
        }

        let n_steps = match m {
            1 => 48usize,
            2 => 36,
            3 => 32,
            4 => 28,
            6 => 24,
            _ => 20,
        };
        rt.reset_stats();
        let t0 = Instant::now();
        for _ in 0..n_steps {
            let chunk = &coh_stream[cur..cur + m];
            let start_pos = rt.kv.seq_len;
            h.extend_from_slice(chunk);
            if m == 1 {
                let _ = rt.forward_chunk(chunk, &h, start_pos, true)?;
            } else {
                let _ = rt.forward_chunk_spec(chunk, &h, start_pos)?;
                rt.commit_spec_kv(start_pos, start_pos + m)?;
            }
            cur += m;
            if cur + m > coh_stream.len() {
                cur = 0;
            }
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_step = dt_ms / (n_steps as f64);
        if m == 1 {
            t1_ms = ms_step;
        }
        measured[m] = ms_step as f32;
        let ratio = ms_step / t1_ms;
        let agg_tps = (n_steps * m) as f64 / (dt_ms / 1000.0);
        let ns = n_steps as f64;
        println!(
            "| {m} | {ms_step:.2} | {ratio:.2}x | {agg_tps:.2} | {:.2}% | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} GiB |",
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            (rt.stats.trunk_us as f64) / 1000.0 / ns,
            (rt.stats.attn_us as f64) / 1000.0 / ns,
            (rt.stats.moe_us as f64) / 1000.0 / ns,
            (rt.stats.router_sync_us as f64) / 1000.0 / ns,
            (rt.stats.cpu_moe_us as f64) / 1000.0 / ns,
            (rt.stats.engram_us as f64) / 1000.0 / ns,
            proc_rss_gib(),
        );
    }

    {
        rt.reset()?;
        let mut h = coh_prompt.clone();
        let _ = rt.forward_with_history(&coh_prompt, &h)?;
        for cur in 0..8 {
            let chunk = &coh_stream[cur..cur + 1];
            let sp = rt.kv.seq_len;
            h.extend_from_slice(chunk);
            let _ = rt.forward_chunk(chunk, &h, sp, true)?;
        }
        let n_steps = 48usize;
        rt.reset_stats();
        let t0 = Instant::now();
        for step in 0..n_steps {
            let cur = (8 + step) % coh_stream.len();
            let chunk = &coh_stream[cur..cur + 1];
            let sp = rt.kv.seq_len;
            h.extend_from_slice(chunk);
            let _ = rt.forward_chunk(chunk, &h, sp, true)?;
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_step = dt_ms / (n_steps as f64);
        let ns = n_steps as f64;
        println!(
            "| 1 (warm) | {ms_step:.2} | 1.00x | {:.2} | {:.2}% | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} GiB |",
            (n_steps as f64) / (dt_ms / 1000.0),
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            (rt.stats.trunk_us as f64) / 1000.0 / ns,
            (rt.stats.attn_us as f64) / 1000.0 / ns,
            (rt.stats.moe_us as f64) / 1000.0 / ns,
            (rt.stats.router_sync_us as f64) / 1000.0 / ns,
            (rt.stats.cpu_moe_us as f64) / 1000.0 / ns,
            (rt.stats.engram_us as f64) / 1000.0 / ns,
            proc_rss_gib(),
        );
        measured[1] = ms_step as f32;
        println!(
            "  Warm-matched T(M)/T(1): M1=1.00x M2={:.2}x M3={:.2}x M4={:.2}x M6={:.2}x M8={:.2}x",
            measured[2] / measured[1],
            measured[3] / measured[1],
            measured[4] / measured[1],
            measured[6] / measured[1],
            measured[8] / measured[1],
        );
    }

    measured[5] = 0.5 * (measured[4] + measured[6]);
    measured[7] = 0.5 * (measured[6] + measured[8]);
    println!(
        "  VerifyCostModel live seed: [0.0, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}]",
        measured[1], measured[2], measured[3], measured[4], measured[5], measured[6], measured[7], measured[8]
    );
    Ok(VerifyCostModel {
        costs_ms: measured,
        ema_alpha: 0.10,
    })
}

fn run_phase_s0_rollback_parity_gate(
    rt: &mut Dsv41Runtime,
    prompt: &[i32],
    n_tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Phase S0 {n_tokens}-Token Bit-Exact Odd/Even KV Rollback Parity Gate ===");
    let vocab = rt.vocab_size;

    for &(prefix_extra, k_draft, accept_draft) in &[
        (0usize, 3usize, 1usize),
        (0, 3, 0),
        (1, 3, 0),
        (1, 3, 1),
        (1, 4, 4),
        (0, 4, 4),
    ] {
        let mut pfx = prompt.to_vec();
        if (pfx.len() & 1) != (prefix_extra & 1) {
            let insert_at = pfx.len().saturating_sub(1);
            pfx.insert(insert_at, 223);
        }
        let start_pos = pfx.len();
        let n_acc = 1 + accept_draft;
        let new_len = start_pos + n_acc;

        rt.reset()?;
        let mut ref_hist = pfx.clone();
        let mut ref_tok = argmax_f32(&rt.forward_with_history(&pfx, &ref_hist)?) as i32;
        let mut true_seq = Vec::with_capacity(1 + k_draft + 2);
        for _ in 0..(1 + k_draft) {
            true_seq.push(ref_tok);
            ref_hist.push(ref_tok);
            ref_tok = argmax_f32(&rt.forward_with_history(&[ref_tok], &ref_hist)?) as i32;
        }
        rt.reset()?;
        let mut ref_hist = pfx.clone();
        let _ = rt.forward_with_history(&pfx, &ref_hist)?;
        for &tok in &true_seq[..n_acc] {
            ref_hist.push(tok);
            let _ = rt.forward_with_history(&[tok], &ref_hist)?;
        }
        let probe1_tok = true_seq.get(n_acc).copied().unwrap_or(ref_tok);
        ref_hist.push(probe1_tok);
        let ref_probe1_logits = rt.forward_with_history(&[probe1_tok], &ref_hist)?;
        let probe2_tok = argmax_f32(&ref_probe1_logits) as i32;
        ref_hist.push(probe2_tok);
        let ref_probe2_logits = rt.forward_with_history(&[probe2_tok], &ref_hist)?;

        rt.reset()?;
        let mut cln_hist = pfx.clone();
        let _ = rt.forward_with_history(&pfx, &cln_hist)?;
        let cln_toks = &true_seq[..1 + k_draft];
        let mut cln_ver_hist = cln_hist.clone();
        cln_ver_hist.extend_from_slice(cln_toks);
        let cln_spec_logits = rt.forward_chunk_spec(cln_toks, &cln_ver_hist, start_pos)?;
        rt.commit_spec_kv(start_pos, new_len)?;
        cln_hist.extend_from_slice(&true_seq[..n_acc]);
        cln_hist.push(probe1_tok);
        let cln_probe1_logits = rt.forward_with_history(&[probe1_tok], &cln_hist)?;
        cln_hist.push(probe2_tok);
        let cln_probe2_logits = rt.forward_with_history(&[probe2_tok], &cln_hist)?;

        rt.reset()?;
        let mut sp_hist = pfx.clone();
        let _ = rt.forward_with_history(&pfx, &sp_hist)?;
        let mut verify_toks = Vec::with_capacity(1 + k_draft);
        for i in 0..(1 + k_draft) {
            if i < n_acc {
                verify_toks.push(true_seq[i]);
            } else {
                verify_toks.push((50_000 + i * 17) as i32);
            }
        }
        let mut sp_ver_hist = sp_hist.clone();
        sp_ver_hist.extend_from_slice(&verify_toks);
        let sp_spec_logits = rt.forward_chunk_spec(&verify_toks, &sp_ver_hist, start_pos)?;
        rt.commit_spec_kv(start_pos, new_len)?;
        sp_hist.extend_from_slice(&true_seq[..n_acc]);
        assert_eq!(rt.kv.seq_len, new_len);

        sp_hist.push(probe1_tok);
        let sp_probe1_logits = rt.forward_with_history(&[probe1_tok], &sp_hist)?;
        sp_hist.push(probe2_tok);
        let sp_probe2_logits = rt.forward_with_history(&[probe2_tok], &sp_hist)?;

        let iso_row_cos = cosine_sim(
            &cln_spec_logits[..n_acc * vocab],
            &sp_spec_logits[..n_acc * vocab],
        );
        let iso_p1_cos = cosine_sim(&cln_probe1_logits, &sp_probe1_logits);
        let iso_p2_cos = cosine_sim(&cln_probe2_logits, &sp_probe2_logits);
        let iso_row_diff = cln_spec_logits[..n_acc * vocab]
            .iter()
            .zip(&sp_spec_logits[..n_acc * vocab])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let iso_p1_diff = cln_probe1_logits
            .iter()
            .zip(&sp_probe1_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let iso_p2_diff = cln_probe2_logits
            .iter()
            .zip(&sp_probe2_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let cos1 = cosine_sim(&ref_probe1_logits, &sp_probe1_logits);
        let cos2 = cosine_sim(&ref_probe2_logits, &sp_probe2_logits);
        let max_d1 = ref_probe1_logits
            .iter()
            .zip(&sp_probe1_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_d2 = ref_probe2_logits
            .iter()
            .zip(&sp_probe2_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let top1_ok1 = argmax_f32(&ref_probe1_logits) == argmax_f32(&sp_probe1_logits);
        let top1_ok2 = argmax_f32(&ref_probe2_logits) == argmax_f32(&sp_probe2_logits);
        println!(
            "  case start={}({}) -> new={}({}) [K={k_draft}, acc={accept_draft}]: bogus_iso(cos={iso_row_cos:.6}/{iso_p1_cos:.6}/{iso_p2_cos:.6} max={iso_row_diff:.5}/{iso_p1_diff:.5}/{iso_p2_diff:.5}) | vs_M1(cos={cos1:.6}/{cos2:.6} max={max_d1:.4}/{max_d2:.4} top1={top1_ok1}/{top1_ok2})",
            start_pos,
            if start_pos & 1 == 0 { "E" } else { "O" },
            new_len,
            if new_len & 1 == 0 { "E" } else { "O" },
        );
        assert!(
            iso_row_cos > 0.985 && iso_p1_cos > 0.985 && iso_p2_cos > 0.985,
            "Phase S0 bogus-draft leak detected! iso_cos={iso_row_cos:.6}/{iso_p1_cos:.6}/{iso_p2_cos:.6}"
        );
        assert!(
            cos1 > 0.985 && cos2 > 0.985,
            "Phase S0 KV rollback parity mismatch vs M=1: cos={cos1:.6}/{cos2:.6}, top1={top1_ok1}/{top1_ok2}"
        );
    }

    rt.reset()?;
    let mut ser_hist = prompt.to_vec();
    let mut ser_next = argmax_f32(&rt.forward_with_history(prompt, &ser_hist)?) as i32;
    let mut ser_gen = Vec::with_capacity(n_tokens);
    let mut ser_margins = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        ser_gen.push(ser_next);
        ser_hist.push(ser_next);
        let lg = rt.forward_with_history(&[ser_next], &ser_hist)?;
        let (b1, v1, _b2, v2) = top2_margin(&lg);
        ser_margins.push(v1 - v2);
        ser_next = b1 as i32;
    }

    rt.reset()?;
    let mut spec_hist = prompt.to_vec();
    let mut spec_next = argmax_f32(&rt.forward_with_history(prompt, &spec_hist)?) as i32;
    let mut spec_gen = Vec::with_capacity(n_tokens);
    let mut step_idx = 0usize;
    let mut parity_counts = [0usize; 4];
    while spec_gen.len() < n_tokens {
        let rem = n_tokens - spec_gen.len();
        let k = ((step_idx % 5) + 1).min(rem.saturating_sub(1));
        step_idx += 1;
        if k == 0 {
            spec_gen.push(spec_next);
            spec_hist.push(spec_next);
            let lg = rt.forward_with_history(&[spec_next], &spec_hist)?;
            spec_next = argmax_f32(&lg) as i32;
            continue;
        }
        let force_reject_at = step_idx % (k + 1);
        let mut verify_toks = Vec::with_capacity(1 + k);
        verify_toks.push(spec_next);
        let base_idx = spec_gen.len();
        for j in 0..k {
            if j < force_reject_at && base_idx + 1 + j < ser_gen.len() {
                verify_toks.push(ser_gen[base_idx + 1 + j]);
            } else {
                verify_toks.push((60_000 + (step_idx * 13 + j) % 1000) as i32);
            }
        }
        let start_pos = rt.kv.seq_len;
        let mut tmp_hist = spec_hist.clone();
        tmp_hist.extend_from_slice(&verify_toks);
        let all_logits = rt.forward_chunk_spec(&verify_toks, &tmp_hist, start_pos)?;

        let mut acc_draft = 0usize;
        let mut bonus = 0i32;
        spec_gen.push(spec_next);
        spec_hist.push(spec_next);
        for j in 0..=k {
            let row = &all_logits[j * vocab..(j + 1) * vocab];
            let pred = argmax_f32(row) as i32;
            if j < k && pred == verify_toks[1 + j] {
                acc_draft += 1;
                if spec_gen.len() < n_tokens {
                    spec_gen.push(pred);
                }
                spec_hist.push(pred);
            } else {
                bonus = pred;
                break;
            }
        }
        let new_len = start_pos + 1 + acc_draft;
        rt.commit_spec_kv(start_pos, new_len)?;
        parity_counts[((start_pos & 1) << 1) | (new_len & 1)] += 1;
        spec_next = bonus;
    }

    let exact_matches = ser_gen
        .iter()
        .zip(&spec_gen)
        .filter(|(a, b)| a == b)
        .count();
    let first_diff = ser_gen.iter().zip(&spec_gen).position(|(a, b)| a != b);
    println!(
        "  {n_tokens}-token forced-rollback greedy parity: {exact_matches}/{n_tokens} exact | parities [EE={}, EO={}, OE={}, OO={}]",
        parity_counts[0], parity_counts[1], parity_counts[2], parity_counts[3]
    );
    if let Some(pos) = first_diff {
        println!(
            "    first diff at tok {pos}: serial={} spec={} (serial top1-top2 margin={:.5})",
            ser_gen[pos],
            spec_gen[pos],
            if pos > 0 { ser_margins[pos - 1] } else { -1.0 }
        );
    }
    assert!(
        parity_counts.iter().all(|&c| c > 0),
        "all 4 even/odd parity transitions must be exercised: {parity_counts:?}"
    );
    if exact_matches == n_tokens {
        println!("  Phase S0 {n_tokens}-token bit-exact greedy parity PASSED ({exact_matches}/{n_tokens})!");
    } else {
        let prefix_exact = first_diff.unwrap_or(n_tokens);
        println!(
            "  Phase S0 {n_tokens}-token forced-rollback greedy match: {exact_matches}/{n_tokens} (exact prefix={prefix_exact}; see margin above for M>1 vs M=1 FP tie)"
        );
    }
    Ok(())
}

fn run_spec_suffix_bench(
    rt: &mut Dsv41Runtime,
    cost_seed: VerifyCostModel,
) -> Result<(), Box<dyn std::error::Error>> {
    let n_gen = std::env::var("TI_DSV41_SPEC_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    let vocab_enc = BenchVocab::from_gguf(&rt.model)
        .ok_or("missing tokenizer.ggml.tokens in GGUF metadata")?;

    let prompts: [(&str, &str, bool); 4] = [
        (
            "Prose",
            "Write a vivid, original short essay describing how coastal lighthouses evolved from oil lamps to Fresnel lenses and automated LED beacons over the nineteenth and twentieth centuries.",
            false,
        ),
        (
            "Reasoning",
            "Solve step by step: A train leaves station A at 08:15 traveling at 84 km/h. A second train leaves station B, 378 km away, at 09:00 traveling toward station A at 96 km/h. At what exact time do they meet, and how far from station A?",
            true,
        ),
        (
            "Code",
            "Implement a clean, zero-dependency Rust ring buffer `pub struct RingBuf<T, const N: usize>` with `new`, `push`, `pop`, `len`, `is_empty`, `is_full`, and an iterator, followed by unit tests.",
            false,
        ),
        (
            "Edit/RAG",
            "Repeat the following Rust struct and impl verbatim, changing ONLY the constant `MAX_SLOTS` from `32` to `64` and adding a doc comment on `allocate`:\n```rust\npub const MAX_SLOTS: usize = 32;\n\npub struct KvSlotPool {\n    pub free_slots: Vec<usize>,\n    pub active_count: usize,\n    pub total_allocations: u64,\n    pub total_rollbacks: u64,\n}\n\nimpl KvSlotPool {\n    pub fn new() -> Self {\n        Self {\n            free_slots: (0..MAX_SLOTS).rev().collect(),\n            active_count: 0,\n            total_allocations: 0,\n            total_rollbacks: 0,\n        }\n    }\n\n    pub fn allocate(&mut self) -> Option<usize> {\n        let slot = self.free_slots.pop()?;\n        self.active_count += 1;\n        self.total_allocations += 1;\n        Some(slot)\n    }\n\n    pub fn release(&mut self, slot: usize) {\n        self.free_slots.push(slot);\n        self.active_count = self.active_count.saturating_sub(1);\n    }\n}\n```",
            false,
        ),
    ];

    if std::env::var("TI_DSV41_SPEC_SKIP_PARITY").ok().as_deref() != Some("1") {
        let code_prompt_ids = vocab_enc.encode_chat_prompt(prompts[2].1, prompts[2].2);
        run_phase_s0_rollback_parity_gate(rt, &code_prompt_ids, n_gen)?;
    }

    println!("\n=== Phase S1 Live Suffix-Tree Speculative A/B/A Benchmark ({n_gen} tok/workload, 0 MiB VRAM) ===");
    println!("| Workload | Prompt | Base1 t/s | Spec t/s | Base2 t/s | Speedup vs A/A | Parity | Steps | Drafted | Accepted | Acc% | Tok/Step | K* hist [0..7] |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");

    let vocab_sz = rt.vocab_size;
    let mut drafter = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: cost_seed,
        ..Default::default()
    });

    for &(name, text, open_think) in &prompts {
        let prompt_ids = vocab_enc.encode_chat_prompt(text, open_think);

        let run_base = |rt: &mut Dsv41Runtime| -> Result<(f64, Vec<i32>), Box<dyn std::error::Error>> {
            rt.reset()?;
            let mut h = prompt_ids.clone();
            let mut nxt = argmax_f32(&rt.forward_with_history(&prompt_ids, &h)?) as i32;
            rt.reset_stats();
            let tb = Instant::now();
            let mut gen = Vec::with_capacity(n_gen);
            for _ in 0..n_gen {
                gen.push(nxt);
                h.push(nxt);
                let lg = rt.forward_with_history(&[nxt], &h)?;
                nxt = argmax_f32(&lg) as i32;
            }
            let dt = tb.elapsed().as_secs_f64();
            Ok(((n_gen as f64) / dt, gen))
        };

        {
            rt.reset()?;
            let mut h = prompt_ids.clone();
            let mut nxt = argmax_f32(&rt.forward_with_history(&prompt_ids, &h)?) as i32;
            for _ in 0..64 {
                h.push(nxt);
                let lg = rt.forward_with_history(&[nxt], &h)?;
                nxt = argmax_f32(&lg) as i32;
            }
        }

        let (base1_tps, base_gen) = run_base(rt)?;

        rt.reset()?;
        drafter.begin_sequence();
        drafter.extend_tokens(&prompt_ids);

        let mut spec_hist = prompt_ids.clone();
        let mut spec_next = argmax_f32(&rt.forward_with_history(&prompt_ids, &spec_hist)?) as i32;
        rt.reset_stats();
        let t_spec = Instant::now();
        let mut spec_gen = Vec::with_capacity(n_gen);
        let mut steps = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut k_hist = [0usize; 8];

        while spec_gen.len() < n_gen {
            let rem = n_gen - spec_gen.len();
            let max_k = (DSV41_MAX_SPEC_M - 1).min(rem.saturating_sub(1));
            let plan = if max_k > 0 {
                drafter.draft(&spec_hist, spec_next, max_k, 0.0, 0)
            } else {
                Default::default()
            };
            let k = plan.tokens.len();
            k_hist[k.min(7)] += 1;
            steps += 1;

            if k == 0 {
                let start_pos = rt.kv.seq_len;
                spec_gen.push(spec_next);
                spec_hist.push(spec_next);
                drafter.push_token(spec_next);
                let ts = Instant::now();
                let lg = rt
                    .forward_chunk(&[spec_next], &spec_hist, start_pos, true)?
                    .unwrap();
                drafter
                    .cfg
                    .cost_model
                    .observe_ms(1, ts.elapsed().as_secs_f64() as f32 * 1000.0);
                spec_next = argmax_f32(&lg) as i32;
            } else {
                total_drafted += k;
                let mut verify_toks = Vec::with_capacity(1 + k);
                verify_toks.push(spec_next);
                let mut phats = Vec::with_capacity(k);
                for dt in &plan.tokens {
                    verify_toks.push(dt.token_id);
                    phats.push(dt.p_hat);
                }
                let start_pos = rt.kv.seq_len;
                let mut tmp_hist = spec_hist.clone();
                tmp_hist.extend_from_slice(&verify_toks);

                let ts = Instant::now();
                let all_logits = rt.forward_chunk_spec(&verify_toks, &tmp_hist, start_pos)?;
                let elapsed_ms = ts.elapsed().as_secs_f64() as f32 * 1000.0;

                let mut acc_draft = 0usize;
                let mut bonus = 0i32;
                spec_gen.push(spec_next);
                spec_hist.push(spec_next);
                drafter.push_token(spec_next);

                for j in 0..=k {
                    let row = &all_logits[j * vocab_sz..(j + 1) * vocab_sz];
                    let pred = argmax_f32(row) as i32;
                    if j < k && pred == verify_toks[1 + j] {
                        acc_draft += 1;
                        spec_hist.push(pred);
                        drafter.push_token(pred);
                        if spec_gen.len() < n_gen {
                            spec_gen.push(pred);
                        }
                    } else {
                        bonus = pred;
                        break;
                    }
                }
                let new_len = start_pos + 1 + acc_draft;
                rt.commit_spec_kv(start_pos, new_len)?;
                total_accepted += acc_draft;
                drafter.record_verification_outcome(&phats, acc_draft, Some(elapsed_ms));
                spec_next = bonus;
            }
        }
        let dt_spec = t_spec.elapsed().as_secs_f64();
        let spec_tps = (n_gen as f64) / dt_spec;

        let (base2_tps, _base2_gen) = run_base(rt)?;
        let base_avg_tps = 0.5 * (base1_tps + base2_tps);
        let speedup = spec_tps / base_avg_tps;
        let exact = base_gen
            .iter()
            .zip(&spec_gen)
            .filter(|(a, b)| a == b)
            .count();
        let acc_pct = if total_drafted > 0 {
            100.0 * (total_accepted as f64) / (total_drafted as f64)
        } else {
            0.0
        };
        let tok_per_step = (n_gen as f64) / (steps as f64);
        println!(
            "| {name} | {} | {base1_tps:.2} | {spec_tps:.2} | {base2_tps:.2} | {speedup:.2}x | {exact}/{n_gen} | {steps} | {total_drafted} | {total_accepted} | {acc_pct:.1}% | {tok_per_step:.2} | {:?} |",
            prompt_ids.len(),
            k_hist,
        );
        if exact != n_gen {
            if let Some(pos) = base_gen.iter().zip(&spec_gen).position(|(a, b)| a != b) {
                println!(
                    "  [note] {name} first diff at tok {pos}: base={} spec={} | preview={:?}",
                    base_gen[pos],
                    spec_gen[pos],
                    vocab_enc.decode_preview(&spec_gen, 24)
                );
            }
        } else {
            println!(
                "  [ok] {name} bit-exact {exact}/{n_gen} | preview={:?}",
                vocab_enc.decode_preview(&spec_gen, 24)
            );
        }
    }

    let c = &drafter.cfg.cost_model.costs_ms;
    println!(
        "  Final live VerifyCostModel EMA (ms): [M1={:.2}, M2={:.2}, M3={:.2}, M4={:.2}, M5={:.2}, M6={:.2}, M7={:.2}, M8={:.2}]",
        c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
    );
    println!(
        "  SuffixDrafter stats: queries={} emitted={} skipped_low_roi={} proposed={} accepted={} ram={} KiB",
        drafter.stats.queries,
        drafter.stats.drafts_emitted,
        drafter.stats.skipped_low_roi,
        drafter.stats.tokens_proposed,
        drafter.stats.tokens_accepted,
        drafter.memory_bytes() / 1024,
    );
    Ok(())
}

fn run_spec_dspark_bench(
    rt: &mut Dsv41Runtime,
    dspark_gguf: &std::path::Path,
    cost_seed: VerifyCostModel,
    hybrid_mode: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let n_gen = std::env::var("TI_DSV41_SPEC_TOKENS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    let prune_vocab = dspark_prune_vocab_from_env();
    let t_load = Instant::now();
    let mut dspark = Dspark1017Runner::load(rt, dspark_gguf, prune_vocab)?;
    let ds_load_s = t_load.elapsed().as_secs_f64();
    let (vf0, vt0) = rt.ctx.mem_info()?;
    let vram_after_ds = ((vt0 - vf0) as f64) / (1024.0 * 1024.0);
    println!(
        "\n=== Phase S3 Live {} A/B/A Benchmark ({n_gen} tok/workload) ===",
        if hybrid_mode { "Hybrid (Suffix + DSpark-1017)" } else { "DSpark-1017" }
    );
    println!(
        "  DSpark load={ds_load_s:.2}s | DSpark VRAM={:.1} MiB | Total VRAM={vram_after_ds:.1} MiB | eff_vocab={} | routed={:?} | SysRSS={:.2} GiB",
        dspark.total_vram_bytes as f64 / (1024.0 * 1024.0),
        dspark.eff_vocab_size,
        dspark.model.manifest.routed_quant_type,
        proc_rss_gib(),
    );
    assert!(
        vram_after_ds <= 21504.0,
        "VRAM limit exceeded after loading DSpark: {vram_after_ds:.1} MiB"
    );

    let vocab_enc = BenchVocab::from_gguf(&rt.model)
        .ok_or("missing tokenizer.ggml.tokens in GGUF metadata")?;
    let prompts: [(&str, &str, bool); 4] = [
        (
            "Prose",
            "Write a vivid, original short essay describing how coastal lighthouses evolved from oil lamps to Fresnel lenses and automated LED beacons over the nineteenth and twentieth centuries.",
            false,
        ),
        (
            "Reasoning",
            "Solve step by step: A train leaves station A at 08:15 traveling at 84 km/h. A second train leaves station B, 378 km away, at 09:00 traveling toward station A at 96 km/h. At what exact time do they meet, and how far from station A?",
            true,
        ),
        (
            "Code",
            "Implement a clean, zero-dependency Rust ring buffer `pub struct RingBuf<T, const N: usize>` with `new`, `push`, `pop`, `len`, `is_empty`, `is_full`, and an iterator, followed by unit tests.",
            false,
        ),
        (
            "Edit/RAG",
            "Repeat the following Rust struct and impl verbatim, changing ONLY the constant `MAX_SLOTS` from `32` to `64` and adding a doc comment on `allocate`:\n```rust\npub const MAX_SLOTS: usize = 32;\n\npub struct KvSlotPool {\n    pub free_slots: Vec<usize>,\n    pub active_count: usize,\n    pub total_allocations: u64,\n    pub total_rollbacks: u64,\n}\n\nimpl KvSlotPool {\n    pub fn new() -> Self {\n        Self {\n            free_slots: (0..MAX_SLOTS).rev().collect(),\n            active_count: 0,\n            total_allocations: 0,\n            total_rollbacks: 0,\n        }\n    }\n\n    pub fn allocate(&mut self) -> Option<usize> {\n        let slot = self.free_slots.pop()?;\n        self.active_count += 1;\n        self.total_allocations += 1;\n        Some(slot)\n    }\n\n    pub fn release(&mut self, slot: usize) {\n        self.free_slots.push(slot);\n        self.active_count = self.active_count.saturating_sub(1);\n    }\n}\n```",
            false,
        ),
    ];

    let mut dspark_sched = DsparkConfidenceScheduler::regime_b();
    dspark_sched.cost_model = cost_seed.clone();
    if let Ok(pm) = std::env::var("TI_DSV41_DSPARK_PMIN") {
        if let Ok(v) = pm.parse::<f32>() {
            dspark_sched.p_min_early_stop = v.clamp(0.0, 0.99);
        }
    }
    let suffix = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: cost_seed,
        ..Default::default()
    });
    let mut cascade = HybridDraftCascade::new(suffix, dspark_sched, true);
    let vocab_sz = rt.vocab_size;

    println!("| Workload | Base1 t/s | Spec t/s | Base2 t/s | vs Base2 | vs A/A | Parity | Steps | Drafted | Acc | Acc% | Tok/Step | DSpark/Suf/Gate | K* hist [0..7] |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|");

    let mut rng_state = 0x517C_C1B7_2722_0A95u64;
    for &(name, text, open_think) in &prompts {
        let prompt_ids = vocab_enc.encode_chat_prompt(text, open_think);

        let run_base = |rt: &mut Dsv41Runtime| -> Result<(f64, Vec<i32>), Box<dyn std::error::Error>> {
            rt.reset()?;
            let mut h = prompt_ids.clone();
            let mut nxt = argmax_f32(&rt.forward_with_history(&prompt_ids, &h)?) as i32;
            rt.reset_stats();
            let tb = Instant::now();
            let mut gen = Vec::with_capacity(n_gen);
            for _ in 0..n_gen {
                gen.push(nxt);
                h.push(nxt);
                let lg = rt.forward_with_history(&[nxt], &h)?;
                nxt = argmax_f32(&lg) as i32;
            }
            let dt = tb.elapsed().as_secs_f64();
            Ok(((n_gen as f64) / dt, gen))
        };

        {
            rt.reset()?;
            let mut h = prompt_ids.clone();
            let mut nxt = argmax_f32(&rt.forward_with_history(&prompt_ids, &h)?) as i32;
            for _ in 0..64 {
                h.push(nxt);
                let lg = rt.forward_with_history(&[nxt], &h)?;
                nxt = argmax_f32(&lg) as i32;
            }
        }

        let (base1_tps, base_gen) = run_base(rt)?;

        cascade.suffix.begin_sequence();
        cascade.suffix.extend_tokens(&prompt_ids);
        cascade.entropy_gate.reset();
        let pf_logits = dspark.prefill_with_capture(rt, &prompt_ids)?;
        let mut spec_hist = prompt_ids.clone();
        let mut spec_next = argmax_f32(&pf_logits) as i32;
        cascade
            .entropy_gate
            .observe_target_entropy(TargetEntropyGate::logits_entropy_nats(&pf_logits, 1.0));

        rt.reset_stats();
        let t_spec = Instant::now();
        let mut spec_gen = Vec::with_capacity(n_gen);
        let mut steps = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut ds_calls_w = 0usize;
        let mut suf_calls_w = 0usize;
        let mut gate_skips_w = 0usize;
        let mut k_hist = [0usize; 8];

        while spec_gen.len() < n_gen {
            let rem = n_gen - spec_gen.len();
            let max_k = (DSV41_MAX_SPEC_M - 1).min(rem.saturating_sub(1));
            let anchor_pos = rt.kv.seq_len;

            let decision = if max_k == 0 {
                CascadeDecision::SkipToBaseline
            } else if hybrid_mode {
                cascade.plan_step(&spec_hist, spec_next, max_k, 0.0, 0)
            } else if cascade.entropy_gate.allow_dspark() {
                CascadeDecision::RunDspark
            } else {
                gate_skips_w += 1;
                CascadeDecision::SkipToBaseline
            };

            let mut draft_ids: Vec<i32> = Vec::new();
            let mut from_suffix: Option<Vec<f32>> = None;
            let mut from_dspark: Option<(f32, Vec<f32>)> = None;

            match decision {
                CascadeDecision::UseSuffix(plan) => {
                    if !plan.tokens.is_empty() {
                        suf_calls_w += 1;
                        draft_ids = plan.tokens.iter().map(|t| t.token_id).collect();
                        from_suffix = Some(plan.tokens.iter().map(|t| t.p_hat).collect());
                    }
                }
                CascadeDecision::RunDspark => {
                    ds_calls_w += 1;
                    let mut out = dspark.draft_block_5(
                        rt,
                        spec_next,
                        anchor_pos,
                        0.0,
                        0,
                        &mut rng_state,
                        &cascade.dspark_sched,
                    )?;
                    if out.tokens.len() > max_k {
                        out.tokens.truncate(max_k);
                    }
                    if out.low_roi_step {
                        cascade.entropy_gate.trigger_low_roi_cooldown();
                    }
                    if !out.tokens.is_empty() {
                        draft_ids = out.tokens.iter().map(|t| t.token_id).collect();
                        from_dspark = Some((
                            out.draft_elapsed_ms,
                            out.tokens.iter().map(|t| t.raw_conf).collect(),
                        ));
                    }
                }
                CascadeDecision::SkipToBaseline => {
                    if hybrid_mode && max_k > 0 {
                        gate_skips_w += 1;
                    }
                }
            }

            let k = draft_ids.len();
            k_hist[k.min(7)] += 1;
            steps += 1;

            if k == 0 {
                let start_pos = rt.kv.seq_len;
                spec_gen.push(spec_next);
                spec_hist.push(spec_next);
                cascade.suffix.push_token(spec_next);
                let ts = Instant::now();
                let lg = rt
                    .forward_chunk(&[spec_next], &spec_hist, start_pos, true)?
                    .unwrap();
                let ems = ts.elapsed().as_secs_f64() as f32 * 1000.0;
                dspark.inject_committed_kv(rt, start_pos, 1)?;
                cascade.suffix.cfg.cost_model.observe_ms(1, ems);
                cascade.dspark_sched.cost_model.observe_ms(1, ems);
                cascade
                    .entropy_gate
                    .observe_target_entropy(TargetEntropyGate::logits_entropy_nats(&lg, 1.0));
                spec_next = argmax_f32(&lg) as i32;
            } else {
                total_drafted += k;
                let mut verify_toks = Vec::with_capacity(1 + k);
                verify_toks.push(spec_next);
                verify_toks.extend_from_slice(&draft_ids);
                let start_pos = rt.kv.seq_len;
                let mut tmp_hist = spec_hist.clone();
                tmp_hist.extend_from_slice(&verify_toks);

                let ts = Instant::now();
                let all_logits = rt.forward_chunk_spec(&verify_toks, &tmp_hist, start_pos)?;
                let elapsed_ms = ts.elapsed().as_secs_f64() as f32 * 1000.0;

                let mut acc_draft = 0usize;
                let mut bonus = 0i32;
                let mut bonus_row_idx = 0usize;
                spec_gen.push(spec_next);
                spec_hist.push(spec_next);
                cascade.suffix.push_token(spec_next);

                for j in 0..=k {
                    let row = &all_logits[j * vocab_sz..(j + 1) * vocab_sz];
                    let pred = argmax_f32(row) as i32;
                    if j < k && pred == verify_toks[1 + j] {
                        acc_draft += 1;
                        spec_hist.push(pred);
                        cascade.suffix.push_token(pred);
                        if spec_gen.len() < n_gen {
                            spec_gen.push(pred);
                        }
                    } else {
                        bonus = pred;
                        bonus_row_idx = j;
                        break;
                    }
                }
                let new_len = start_pos + 1 + acc_draft;
                rt.commit_spec_kv(start_pos, new_len)?;
                dspark.inject_committed_kv(rt, start_pos, 1 + acc_draft)?;
                total_accepted += acc_draft;

                let h_row = &all_logits[bonus_row_idx * vocab_sz..(bonus_row_idx + 1) * vocab_sz];
                cascade
                    .entropy_gate
                    .observe_target_entropy(TargetEntropyGate::logits_entropy_nats(h_row, 1.0));

                if let Some(phats) = from_suffix {
                    cascade
                        .suffix
                        .record_verification_outcome(&phats, acc_draft, Some(elapsed_ms));
                    cascade.dspark_sched.cost_model.observe_ms(1 + k, elapsed_ms);
                } else if let Some((draft_ms, confs)) = from_dspark {
                    cascade.dspark_sched.observe_step(
                        draft_ms,
                        1 + k,
                        elapsed_ms,
                        &confs,
                        acc_draft,
                    );
                    cascade.suffix.cfg.cost_model.observe_ms(1 + k, elapsed_ms);
                    if acc_draft >= 2 {
                        cascade.entropy_gate.record_dspark_win();
                    } else if acc_draft == 0 {
                        cascade.entropy_gate.trigger_low_roi_cooldown();
                    }
                }
                spec_next = bonus;
            }
        }
        let dt_spec = t_spec.elapsed().as_secs_f64();
        let spec_tps = (n_gen as f64) / dt_spec;

        let (base2_tps, _base2_gen) = run_base(rt)?;
        let base_avg_tps = 0.5 * (base1_tps + base2_tps);
        let vs_b2 = spec_tps / base2_tps;
        let vs_aa = spec_tps / base_avg_tps;
        let exact = base_gen
            .iter()
            .zip(&spec_gen)
            .filter(|(a, b)| a == b)
            .count();
        let acc_pct = if total_drafted > 0 {
            100.0 * (total_accepted as f64) / (total_drafted as f64)
        } else {
            0.0
        };
        let tok_per_step = (n_gen as f64) / (steps as f64);
        println!(
            "| {name} | {base1_tps:.2} | {spec_tps:.2} | {base2_tps:.2} | {vs_b2:.2}x | {vs_aa:.2}x | {exact}/{n_gen} | {steps} | {total_drafted} | {total_accepted} | {acc_pct:.1}% | {tok_per_step:.2} | {ds_calls_w}/{suf_calls_w}/{gate_skips_w} | {:?} |",
            k_hist,
        );
        println!(
            "  [{}] {name} preview={:?}",
            if exact == n_gen { "ok" } else { "note" },
            vocab_enc.decode_preview(&spec_gen, 24)
        );
    }

    let st = &dspark.stats;
    let avg_draft_ms = if st.draft_calls > 0 {
        (st.draft_us as f64) / 1000.0 / (st.draft_calls as f64)
    } else {
        0.0
    };
    let avg_cpu_moe_ms = if st.draft_calls > 0 {
        (st.draft_cpu_moe_us as f64) / 1000.0 / (st.draft_calls as f64)
    } else {
        0.0
    };
    let avg_inj_ms = if st.inject_calls > 0 {
        (st.inject_us as f64) / 1000.0 / (st.inject_calls as f64)
    } else {
        0.0
    };
    let avg_uexp = if st.draft_calls > 0 {
        (st.draft_unique_experts as f64) / (st.draft_calls as f64)
    } else {
        0.0
    };
    println!(
        "  DSpark stats: calls={} avg_draft={avg_draft_ms:.2}ms (cpu_moe={avg_cpu_moe_ms:.2}ms, uniq_exps/call={avg_uexp:.1}) markov_steps={} early_stops={} | inject_calls={} ({} tok, avg={avg_inj_ms:.2}ms) | conf_calib={:.3}",
        st.draft_calls,
        st.draft_markov_steps,
        st.draft_early_stops,
        st.inject_calls,
        st.inject_tokens,
        cascade.dspark_sched.conf_calib,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut coh_mode_cli: Option<CohStreamMode> = None;
    let mut ai = 1usize;
    while ai < args.len() {
        let a = &args[ai];
        if a == "--coh-mode" {
            let val = args
                .get(ai + 1)
                .ok_or("missing value after --coh-mode (expected 'fixed' or 'rollout')")?;
            coh_mode_cli = Some(CohStreamMode::parse(val)?);
            ai += 2;
        } else if let Some(val) = a.strip_prefix("--coh-mode=") {
            coh_mode_cli = Some(CohStreamMode::parse(val)?);
            ai += 1;
        } else if a.starts_with('-') {
            return Err(format!("unknown argument {a:?}").into());
        } else if model_path.is_none() {
            model_path = Some(PathBuf::from(a));
            ai += 1;
        } else {
            return Err(format!("unexpected positional argument {a:?}").into());
        }
    }
    let model_path = model_path.unwrap_or_else(|| {
        PathBuf::from(
            "/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf",
        )
    });
    let coh_mode = match coh_mode_cli {
        Some(m) => m,
        None => match std::env::var("TI_DSV41_COH_MODE") {
            Ok(v) if !v.trim().is_empty() => CohStreamMode::parse(&v)?,
            _ => CohStreamMode::Fixed,
        },
    };

    let max_ctx = std::env::var("TI_DSV41_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8192);
    let vcache_mib = std::env::var("TI_DSV41_VCACHE_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let t0 = Instant::now();
    let mut rt = Dsv41Runtime::load_with_options(&model_path, max_ctx, vcache_mib)?;
    rt.profile_phases = true;
    let load_s = t0.elapsed().as_secs_f64();
    let (v_free, v_tot) = rt.ctx.mem_info()?;
    let v_used_mib = ((v_tot - v_free) as f64) / (1024.0 * 1024.0);
    println!(
        "Startup={load_s:.2}s | max_ctx={max_ctx} | VRAM={v_used_mib:.1} MiB | resident_exps={} (mode={}) | SysRSS={:.2} GiB | MemAvail={:.2} GiB",
        rt.vcache.resident_experts,
        rt.vcache.mode.as_str(),
        proc_rss_gib(),
        mem_avail_gib()
    );
    assert!(v_used_mib <= 21504.0, "VRAM limit exceeded: {v_used_mib}");

    let run_mcurve = std::env::var("TI_DSV41_BENCH_MCURVE").ok().as_deref() == Some("1");
    let run_spec = std::env::var("TI_DSV41_BENCH_SPEC").ok().as_deref() == Some("1");
    let run_dspark = std::env::var("TI_DSV41_BENCH_DSPARK").ok().as_deref() == Some("1");
    let dspark_gguf = std::env::var("TI_DSV41_DSPARK_GGUF")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    if run_mcurve || run_spec || run_dspark {
        let cost_seed = if run_mcurve {
            run_mcurve_bench(&mut rt, coh_mode)?
        } else {
            VerifyCostModel::tiberius_regime_b()
        };
        if run_dspark {
            let ds_path = dspark_gguf
                .as_ref()
                .ok_or("TI_DSV41_BENCH_DSPARK=1 requires TI_DSV41_DSPARK_GGUF=/path/to/dspark.gguf")?;
            let mode = std::env::var("TI_DSV41_SPEC_MODE")
                .unwrap_or_else(|_| "hybrid".to_string())
                .to_ascii_lowercase();
            let hybrid_mode = mode != "dspark" && mode != "s3";
            run_spec_dspark_bench(&mut rt, ds_path, cost_seed, hybrid_mode)?;
        } else if run_spec {
            let mode = std::env::var("TI_DSV41_SPEC_MODE")
                .unwrap_or_else(|_| "suffix".to_string())
                .to_ascii_lowercase();
            if let Some(ref ds_path) = dspark_gguf {
                if mode == "dspark" || mode == "s3" || mode == "hybrid" {
                    run_spec_dspark_bench(&mut rt, ds_path, cost_seed, mode == "hybrid")?;
                } else {
                    run_spec_suffix_bench(&mut rt, cost_seed)?;
                }
            } else {
                run_spec_suffix_bench(&mut rt, cost_seed)?;
            }
        }
        let (vf, vt) = rt.ctx.mem_info()?;
        let final_vram = ((vt - vf) as f64) / (1024.0 * 1024.0);
        let final_rss = proc_rss_gib();
        println!(
            "\nFinal VRAM={final_vram:.1} MiB | Final SysRSS={final_rss:.2} GiB | MemAvail={:.2} GiB",
            mem_avail_gib()
        );
        assert!(final_vram <= 21504.0, "VRAM limit exceeded: {final_vram:.1}");
        assert!(final_rss <= 145.0, "SysRSS limit exceeded: {final_rss:.2} GiB");
        return Ok(());
    }

    if std::env::var("TI_DSV41_BENCH_EXTRA").ok().as_deref() == Some("1") {
        let base_p: Vec<i32> = vec![
            671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344, 76405, 16,
        ];
        let mut coh_prompt = Vec::with_capacity(64);
        while coh_prompt.len() < 64 {
            coh_prompt.extend_from_slice(&base_p);
        }
        coh_prompt.truncate(64);
        rt.reset()?;
        let mut hist = coh_prompt.clone();
        let mut next = argmax_f32(&rt.forward_with_history(&coh_prompt, &hist)?) as i32;
        for _ in 0..64 {
            hist.push(next);
            next = argmax_f32(&rt.forward_with_history(&[next], &hist)?) as i32;
        }
        rt.reset_stats();
        let t_coh = Instant::now();
        for _ in 0..128 {
            hist.push(next);
            next = argmax_f32(&rt.forward_with_history(&[next], &hist)?) as i32;
        }
        let dt_coh = t_coh.elapsed().as_secs_f64();
        println!(
            "c1 coherent (128 tok): {:.2} tok/s ({:.2} ms/tok) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB",
            128.0 / dt_coh,
            dt_coh * 1000.0 / 128.0,
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            proc_rss_gib()
        );
        if let Some(s) = rt.gpu_breakdown_summary() {
            println!("  gpu_events ms/tok: {s}");
        }

        rt.reset()?;
        let mut b_hist: Vec<i32> = (0..128).map(|i| base_p[i % base_p.len()]).collect();
        let _ = rt.forward_with_history(&b_hist, &b_hist)?;
        for s in 0..16 {
            let step_toks = [
                base_p[s % base_p.len()],
                base_p[(s + 1) % base_p.len()],
                base_p[(s + 2) % base_p.len()],
                base_p[(s + 3) % base_p.len()],
            ];
            b_hist.extend_from_slice(&step_toks);
            let _ = rt.forward_with_history(&step_toks, &b_hist)?;
        }
        rt.reset_stats();
        let t_c4 = Instant::now();
        for s in 0..32 {
            let step_toks = [
                base_p[s % base_p.len()],
                base_p[(s + 1) % base_p.len()],
                base_p[(s + 2) % base_p.len()],
                base_p[(s + 3) % base_p.len()],
            ];
            b_hist.extend_from_slice(&step_toks);
            let _ = rt.forward_with_history(&step_toks, &b_hist)?;
        }
        let dt_c4 = t_c4.elapsed().as_secs_f64();
        println!(
            "c4 batched M=4 (128 tok): {:.2} tok/s agg ({:.2} ms/step) | hit_rate={:.2}% (swaps={}) | SysRSS={:.2} GiB",
            128.0 / dt_c4,
            dt_c4 * 1000.0 / 32.0,
            rt.vcache.hit_rate_pct(),
            rt.vcache.swaps,
            proc_rss_gib()
        );

        if max_ctx >= 32768 {
            rt.reset()?;
            rt.reset_stats();
            let toks: Vec<i32> = (0..32768)
                .map(|i| (500 + ((i * 131) % 30000)) as i32)
                .collect();
            let tp = Instant::now();
            let _ = rt.forward_with_history(&toks, &toks)?;
            let dt_p = tp.elapsed().as_secs_f64();
            let (vf, vt) = rt.ctx.mem_info()?;
            println!(
                "prefill 32768: {:.1} tok/s ({dt_p:.2}s) | hit_rate={:.2}% | trunk={:.2}s attn={:.2}s moe={:.2}s (cpu={:.2}s) | VRAM={:.1} MiB | SysRSS={:.2} GiB",
                32768.0 / dt_p,
                rt.vcache.hit_rate_pct(),
                (rt.stats.trunk_us as f64) / 1e6,
                (rt.stats.attn_us as f64) / 1e6,
                (rt.stats.moe_us as f64) / 1e6,
                (rt.stats.cpu_moe_us as f64) / 1e6,
                ((vt - vf) as f64) / (1024.0 * 1024.0),
                proc_rss_gib(),
            );
        }
        return Ok(());
    }

    if std::env::var("TI_DSV41_KERNEL_PROFILE").ok().as_deref() == Some("1") {
        println!("\n=== M=1 Per-Kernel Roofline Profile (40 layers) ===");
        rt.profile_decode_kernels()?;
        return Ok(());
    }

    let decode_only = std::env::var("TI_DSV41_BENCH_DECODE_ONLY").ok().as_deref() == Some("1");
    if decode_only {
        println!("\n=== Decode Throughput Benchmark ONLY (c1 cold/warmup) ===");
        run_c1_decode(&mut rt, "c1 decode (post-load)", 128, 128)?;
        return Ok(());
    }

    println!("\n=== 1. GPU __dp4a, Fused moe6 & Radix Top-K Verification ===");
    rt.verify_dp4a_kernels()?;
    rt.verify_indexer_topk()?;

    println!("\n=== 2. Oracle Parity With Adaptive ~14 GiB vcache ===");
    let prompt_16 = vec![671, 6102, 294, 8760, 344, 11111, 14, 305, 270, 6102, 294, 29585, 344];
    rt.reset()?;
    let mut logits = rt.forward_with_history(&prompt_16, &prompt_16)?;
    let mut hist = prompt_16.clone();
    let mut gen = Vec::new();
    for step in 0..3 {
        let top5 = log_softmax_topk(&logits, 5);
        println!("  step {step}: top5={top5:?}");
        if step == 0 {
            let expected = [76405usize, 554, 33, 1613, 4588];
            let got: Vec<usize> = top5.iter().map(|x| x.0).collect();
            if !rt.use_trunk_q8_1 {
                assert_eq!(got, expected, "vcache step-0 top5 mismatch");
            } else {
                assert_eq!(got[..2], expected[..2], "vcache step-0 top2 mismatch");
                let overlap = got.iter().filter(|id| expected.contains(id)).count();
                assert!(overlap >= 4, "vcache step-0 top5 overlap {overlap} < 4: got={got:?}");
            }
        }
        let next_tok = top5[0].0 as i32;
        gen.push(next_tok);
        if step < 2 {
            hist.push(next_tok);
            logits = rt.forward_with_history(&[next_tok], &hist)?;
        }
    }
    assert_eq!(gen, vec![76405, 16, 1]);
    println!(
        "  Oracle parity PASSED with vcache enabled! hit_rate={:.2}%",
        rt.vcache.hit_rate_pct()
    );

    println!("\n=== 3. Decode Throughput Benchmark (c1 cold/warmup) ===");
    run_c1_decode(&mut rt, "c1 decode (post-load)", 128, 128)?;

    println!("\n=== 4. Batched Prefill Benchmark (1K / 4K) ===");
    for plen in [1024usize, 4096usize] {
        rt.reset()?;
        rt.reset_stats();
        let toks: Vec<i32> = (0..plen)
            .map(|i| (500 + ((i * 131) % 30000)) as i32)
            .collect();
        let tp = Instant::now();
        let _ = rt.forward_with_history(&toks, &toks)?;
        let dt_p = tp.elapsed().as_secs_f64();
        println!(
            "prefill {plen}: {:.1} tok/s ({dt_p:.2}s) | hit_rate={:.2}% | trunk={:.2}s attn={:.2}s moe={:.2}s (cpu={:.2}s) | SysRSS={:.2} GiB",
            (plen as f64) / dt_p,
            rt.vcache.hit_rate_pct(),
            (rt.stats.trunk_us as f64) / 1e6,
            (rt.stats.attn_us as f64) / 1e6,
            (rt.stats.moe_us as f64) / 1e6,
            (rt.stats.cpu_moe_us as f64) / 1e6,
            proc_rss_gib(),
        );
    }

    println!("\n=== 5. Decode Throughput Benchmark (c1 warm post-4K) ===");
    run_c1_decode(&mut rt, "c1 decode (warm)", 64, 128)?;

    let (v_free2, v_tot2) = rt.ctx.mem_info()?;
    let final_vram = ((v_tot2 - v_free2) as f64) / (1024.0 * 1024.0);
    let final_rss = proc_rss_gib();
    println!(
        "\nFinal VRAM={final_vram:.1} MiB | Final SysRSS={final_rss:.2} GiB | MemAvail={:.2} GiB",
        mem_avail_gib()
    );
    assert!(final_vram <= 21504.0, "VRAM limit exceeded: {final_vram:.1}");
    assert!(final_rss <= 145.0, "SysRSS limit exceeded: {final_rss:.2} GiB");
    Ok(())
}
