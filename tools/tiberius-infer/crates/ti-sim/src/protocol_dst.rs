use std::collections::BTreeSet;
use std::io::{self, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ti_dsv41::dspark::{DsparkBlockOutput, DsparkDraftToken, PrunedDraftVocab};
use ti_dsv41::runtime::Dsv41PhaseTelemetry;
use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel};
use ti_format::gguf::{resolve_split_shards, GgufModel, GGUF_MAGIC};
use ti_format::json::parse_json;
use ti_format::sha256::{format_hex, sha256, Sha256};
use ti_format::zstd_dec::{decompress_via_cli, decompress_zstd};
use ti_format::{
    parse_hy4_manifest_json, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS,
    STRATA_PAGE_SIZE,
};
use ti_hy4::gpu_runtime::Hy4PhaseTelemetry;
use ti_kv::SeqKvState;
use ti_sched::{
    specinfer_verify_step, MockModelRunner, ModelRunner, Priority, RunnerStepMetrics,
    SamplingParams, SchedulerConfig,
};
use ti_server::dsv41_runner::{Dsv41ModelRunner, Dsv41SpecMode};
use ti_server::http::{
    bind_and_run_background, bind_and_run_background_with_limit, read_http_request,
    read_http_request_with_limits, EngineHandle, HttpParseError, ServerConfig, SubmitError,
};
use ti_server::telemetry::{
    append_prometheus_roofline, sanitize_ratio, AtomicPhaseTelemetry, EngineKind,
    PhaseMetricsSnapshot, PhaseTelemetryData,
};
use ti_server::tokenizer::{
    format_dsv41_prompt, format_hy4_prompt, jval_to_json, parse_assistant_completion,
    parse_dsv41_completion, split_cjk_kana, split_numbers_1_to_3, ChatMessage, Hy4Tokenizer,
    ReasoningEffort, StreamUtf8Decoder, ToolSpec, HY4_BOS_ID, HY4_EOS_ID, HY4_THINK_CLOSE_ID,
    HY4_THINK_OPEN_ID,
};

use crate::harness::{
    check_close_f64, check_invariant, SimConfig, SimFailure, SimReport, SimRng, TempDirGuard,
    TempFileGuard,
};

const SUITE: &str = "protocol_dst";

const TEST_ZSTD_FRAME: &[u8] = &[
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x91, 0x00, 0x00, 0x7b, 0x22, 0x68, 0x65, 0x6c, 0x6c,
    0x6f, 0x22, 0x3a, 0x22, 0x73, 0x74, 0x72, 0x61, 0x74, 0x61, 0x22, 0x7d, 0x9e, 0x99, 0xa6,
    0x87,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn reference_sha256(msg: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = msg.to_vec();
    let bit_len = (msg.len() as u64) * 8;
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let delta = [a, b, c, d, e, f, g, hh];
        for i in 0..8 {
            h[i] = h[i].wrapping_add(delta[i]);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

fn run_sha256_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "sha256_fips_and_random_chunk_splits";
    let mut rng = SimRng::new(seed ^ 0x54A2_0001);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        format_hex(&sha256(b""))
            == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            && format_hex(&sha256(b"abc"))
                == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "NIST FIPS 180-4 empty and abc vectors",
        || "FIPS vector mismatch".to_string(),
    )?;
    let long_msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    let mut h_inc = Sha256::new();
    h_inc.update(&long_msg[..17]);
    h_inc.update(&long_msg[17..]);
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        format_hex(&h_inc.finalize())
            == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "NIST 56-byte chunked vector",
        || "NIST chunked vector mismatch".to_string(),
    )?;

    for step in 0..8u64 {
        let len = match step {
            0 => 0,
            1 => 55,
            2 => 56,
            3 => 63,
            4 => 64,
            5 => 65,
            _ => rng.range_usize(1, 300),
        };
        let mut data = vec![0u8; len];
        rng.fill_bytes(&mut data);
        let exp = reference_sha256(&data);
        let oneshot = sha256(&data);
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            oneshot == exp,
            "sha256 oneshot matches independent reference oracle",
            || format!("len={len} got={} exp={}", format_hex(&oneshot), format_hex(&exp)),
        )?;

        let mut h1 = Sha256::new();
        for b in &data {
            h1.update(std::slice::from_ref(b));
        }
        let mut hr = Sha256::new();
        let mut off = 0usize;
        while off < data.len() {
            let take = rng.range_usize(1, (data.len() - off).min(29));
            hr.update(&data[off..off + take]);
            off += take;
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 2,
            h1.finalize() == exp && hr.finalize() == exp,
            "sha256 1-byte and random-chunk incremental updates match reference",
            || format!("len={len}"),
        )?;
    }
    Ok(18)
}

fn run_json_and_canonical_fuzz(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "json_parser_and_canonical_serializer_chaos";
    let mut rng = SimRng::new(seed ^ 0x4501_0002);

    let schema_variants = [
        br#"{"required":["key"],"properties":{"key":{"type":"string"}},"type":"object"}"#.as_slice(),
        br#"{"type":"object","required":["key"],"properties":{"key":{"type":"string"}}}"#.as_slice(),
        br#"{"properties":{"key":{"type":"string"}},"type":"object","required":["key"]}"#.as_slice(),
    ];
    let expected = r#"{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}"#;
    for (i, raw) in schema_variants.iter().enumerate() {
        let val = parse_json(raw, true).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, i as u64, "parse canonical schema", e)
        })?;
        let out = jval_to_json(&val);
        check_invariant(
            SUITE,
            scenario,
            seed,
            i as u64,
            out == expected,
            "jval_to_json produces exact deterministic canonical schema order",
            || format!("got={out} expected={expected}"),
        )?;
    }

    let keys: Vec<String> = (0..8).map(|i| format!("k_{}_{}", i, rng.next_u32() % 97)).collect();
    let mut pairs: Vec<(String, i64)> = keys
        .iter()
        .map(|k| (k.clone(), rng.range_i32(-5000, 5000) as i64))
        .collect();
    let mut s1 = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s1.push(',');
        }
        s1.push_str(&format!("\"{k}\":{v}"));
    }
    s1.push('}');
    rng.shuffle(&mut pairs);
    let mut s2 = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            s2.push(',');
        }
        s2.push_str(&format!("\"{k}\":{v}"));
    }
    s2.push('}');
    let v1 = parse_json(s1.as_bytes(), true).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "parse shuffled json 1", e)
    })?;
    let v2 = parse_json(s2.as_bytes(), true).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 4, "parse shuffled json 2", e)
    })?;
    let c1 = jval_to_json(&v1);
    let c2 = jval_to_json(&v2);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        c1 == c2,
        "jval_to_json is invariant to input JSON object key ordering",
        || format!("c1={c1} c2={c2}"),
    )?;

    let mut checks = 4u64;
    for step in 0..24u64 {
        let mut junk = vec![0u8; rng.range_usize(0, 96)];
        let mode = rng.next_usize(4);
        match mode {
            0 => rng.fill_bytes(&mut junk),
            1 => {
                let alphabet = b"{}[]:,\"\\0123456789truefalsenull-.eE \n\t\r";
                for b in &mut junk {
                    *b = alphabet[rng.next_usize(alphabet.len())];
                }
            }
            2 => {
                let mut mutated = s1.as_bytes().to_vec();
                let cut = rng.range_usize(0, mutated.len());
                mutated.truncate(cut);
                if !mutated.is_empty() {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= rng.next_u8() | 1;
                }
                junk = mutated;
            }
            _ => {
                let depth = rng.range_usize(1, 32);
                junk.clear();
                for _ in 0..depth {
                    junk.push(b'[');
                }
                junk.push(b'1');
                for _ in 0..depth.saturating_sub(1) {
                    junk.push(b']');
                }
            }
        }
        let keep = rng.chance(1, 2);
        if let Ok(parsed) = parse_json(&junk, keep) {
            let reser = jval_to_json(&parsed);
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 5,
                !reser.is_empty(),
                "any accepted JSON serializes cleanly without panic",
                || "empty canonical output".to_string(),
            )?;
        }
        checks += 1;
    }

    Ok(checks)
}

fn run_strata_zstd_gguf_dst(seed: u64, run_heavy_io: bool) -> Result<u64, SimFailure> {
    let scenario = "strata_zstd_gguf_roundtrip_and_corrupt_rejection";
    let mut rng = SimRng::new(seed ^ 0x57FA_0003);
    let mut checks = 0u64;

    let manifest_json = br#"{
        "config": {
            "text_config": {
                "num_hidden_layers": 2,
                "hidden_size": 3072,
                "hc_mult": 4,
                "vocab_size": 120832,
                "rms_norm_eps": 1e-5,
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "q_lora_rank": 1024,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "qk_head_dim": 256,
                "v_head_dim": 256,
                "sliding_window": 512,
                "compressed_indexer_compress_ratio": 4,
                "index_topk": 2048,
                "compressed_indexer_num_attention_heads": 16,
                "compressed_indexer_head_dim": 128,
                "swiglu_limit": 10.0,
                "routed_scaling_factor": 3.998,
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "num_attention_heads": 32,
                "swa_num_attention_heads": 64,
                "bos_token_id": 120000,
                "eos_token_id": 120025,
                "rope_parameters": {
                    "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                    "sliding_attention": { "rope_theta": 10000.0 }
                },
                "layer_types": ["sliding_attention", "deepseek_sparse_attention"]
            }
        },
        "engram_meta": {
            "ple_layers": [1],
            "ple_ngram_size": 3,
            "ple_heads_per_ngram": 8,
            "engram_pad_id": 1,
            "engram_token_map": [10, 11],
            "ple_layer_multipliers": [3, 5, 7],
            "ple_head_vocab_sizes": [17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17],
            "ple_head_offsets": [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
        },
        "trunk_tensors": [
            { "name": "model.embed_tokens.weight", "format": "Q8_ROW", "shape": [120832, 3072], "offset": 0, "bytes": 4096 }
        ],
        "chat_template": "ignored-when-false",
        "tokenizer_json": "{\"huge\":\"skipped\"}"
    }"#;
    let m_fast = parse_hy4_manifest_json(manifest_json, false).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "parse_hy4_manifest_json(false)", e)
    })?;
    let m_full = parse_hy4_manifest_json(manifest_json, true).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "parse_hy4_manifest_json(true)", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        m_fast.config.n_layers == 2
            && m_fast.config.is_swa == vec![true, false]
            && m_fast.engram.pad_cid == 11
            && m_fast.trunk_tensors.len() == 1
            && m_fast.tokenizer_json.is_none()
            && m_full.tokenizer_json.as_deref() == Some("{\"huge\":\"skipped\"}")
            && parse_hy4_manifest_json(b"{}", false).is_err(),
        "Hy4 manifest parser honors keep_tokenizer and rejects incomplete JSON",
        || "manifest parser mismatch".to_string(),
    )?;

    let dec = decompress_zstd(TEST_ZSTD_FRAME).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "decompress_zstd", e)
    })?;
    let j = parse_json(&dec, false).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 1, "parse decompressed json", e)
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        dec == br#"{"hello":"strata"}"#
            && j.req("hello").and_then(|v| v.as_str()).ok() == Some("strata")
            && decompress_zstd(&[0xDE, 0xAD, 0xBE, 0xEF]).is_err(),
        "zstd decompress + json roundtrip and corrupt frame rejection",
        || "zstd roundtrip failed".to_string(),
    )?;

    let n_shards = rng.range_usize(2, 8);
    let split_path = format!("/data/models/DeepSeek-V4.1-IQ2_XXS-00001-of-{n_shards:05}.gguf");
    let shards = resolve_split_shards(Path::new(&split_path)).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "resolve_split_shards", e.to_string())
    })?;
    let single = resolve_split_shards(Path::new("/tmp/single_model.gguf")).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 2, "resolve_split_shards single", e.to_string())
    })?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        shards.len() == n_shards
            && shards[0]
                .to_string_lossy()
                .ends_with(&format!("00001-of-{n_shards:05}.gguf"))
            && shards[n_shards - 1]
                .to_string_lossy()
                .ends_with(&format!("{n_shards:05}-of-{n_shards:05}.gguf"))
            && single.len() == 1,
        "GGUF multi-shard split filename detection",
        || format!("shards.len()={} exp={n_shards}", shards.len()),
    )?;
    checks += 3;

    if run_heavy_io {
        let mut img = vec![0u8; 3 * STRATA_PAGE_SIZE];
        img[0..8].copy_from_slice(&STRATA_MAGIC);
        img[8..12].copy_from_slice(&1u32.to_le_bytes());
        img[12..14].copy_from_slice(&(StrataProfile::Tiered as u16).to_le_bytes());
        img[14..16].copy_from_slice(&(STRATA_NUM_SECTIONS as u16).to_le_bytes());
        let s0_len = TEST_ZSTD_FRAME.len();
        img[STRATA_PAGE_SIZE..STRATA_PAGE_SIZE + s0_len].copy_from_slice(TEST_ZSTD_FRAME);
        img[0x10..0x18].copy_from_slice(&(STRATA_PAGE_SIZE as u64).to_le_bytes());
        img[0x18..0x20].copy_from_slice(&(s0_len as u64).to_le_bytes());
        let s3_off = 0x10 + 3 * 64;
        img[s3_off..s3_off + 8].copy_from_slice(&((2 * STRATA_PAGE_SIZE) as u64).to_le_bytes());
        img[s3_off + 8..s3_off + 16].copy_from_slice(&34u64.to_le_bytes());
        img[s3_off + 52..s3_off + 56].copy_from_slice(&1u32.to_le_bytes());
        let p2 = 2 * STRATA_PAGE_SIZE;
        let eid = (rng.next_usize(512)) as u16;
        let load_ord = (rng.next_usize(512)) as u16;
        img[p2..p2 + 2].copy_from_slice(&eid.to_le_bytes());
        img[p2 + 2] = 4;
        img[p2 + 3] = 4;
        img[p2 + 8..p2 + 16].copy_from_slice(&4096u64.to_le_bytes());
        img[p2 + 16..p2 + 20].copy_from_slice(&1024u32.to_le_bytes());
        img[p2 + 32..p2 + 34].copy_from_slice(&load_ord.to_le_bytes());
        let mut engram_sha = [0u8; 32];
        rng.fill_bytes(&mut engram_sha);
        img[0x190..0x1B0].copy_from_slice(&engram_sha);

        let st_guard = TempFileGuard::new("strata_ok", seed, "strata");
        std::fs::write(st_guard.path(), &img).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 3, "write synthetic strata", e.to_string())
        })?;
        let sf = StrataFile::open(st_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 3, "open synthetic strata", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            sf.header().format_minor() == 1
                && sf.header().profile == StrataProfile::Tiered
                && sf.header().engram_shard_sha256 == engram_sha
                && sf.manifest_json() == br#"{"hello":"strata"}"#
                && sf.experts().len() == 1
                && sf.experts()[0].expert_id == eid
                && sf.experts()[0].body_bytes == 1024
                && sf.vram_load_order() == &[load_ord],
            "synthetic .strata v1.1 header, manifest, expert directory, and vram_load_order roundtrip",
            || "strata roundtrip mismatch".to_string(),
        )?;

        let bad_st = TempFileGuard::new("strata_bad", seed, "strata");
        let mut bad_img = img[..512].to_vec();
        bad_img[0] ^= 0xFF;
        std::fs::write(bad_st.path(), &bad_img).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 4, "write bad strata", e.to_string())
        })?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            StrataFile::open(bad_st.path()).is_err(),
            "corrupt/truncated .strata cleanly rejected",
            || "bad strata unexpectedly opened".to_string(),
        )?;

        let build_gguf_bytes = |arch: &str, tname: &str, vals: &[f32]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&2u64.to_le_bytes());
            let k0 = b"general.architecture";
            buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
            buf.extend_from_slice(k0);
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
            buf.extend_from_slice(arch.as_bytes());
            let k1 = b"test.arr";
            buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
            buf.extend_from_slice(k1);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&3u64.to_le_bytes());
            for x in [3i32, 7, 11] {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            buf.extend_from_slice(tname.as_bytes());
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        };

        let vals = [1.5f32, -2.0, 3.25, 4.5];
        let g_buf = build_gguf_bytes("deepseek41", "blk.0.w", &vals);
        let gg_guard = TempFileGuard::new("gguf_ok", seed, "gguf");
        std::fs::write(gg_guard.path(), &g_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 5, "write synthetic gguf", e.to_string())
        })?;
        let gm = GgufModel::open(gg_guard.path()).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 5, "open synthetic gguf", e.to_string())
        })?;
        let got_f32: Vec<f32> = gm
            .tensor_bytes("blk.0.w")
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            gm.meta("general.architecture").and_then(|m| m.as_str()) == Some("deepseek41")
                && gm.meta("test.arr").and_then(|m| m.as_i32_slice()) == Some(&[3i32, 7, 11][..])
                && got_f32 == vals,
            "synthetic GGUF v3 mmap roundtrip exact",
            || format!("got={got_f32:?}"),
        )?;

        let gm_nommap = GgufModel::open_with_mmap_limit(gg_guard.path(), 0).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 6, "open_with_mmap_limit(0)", e.to_string())
        })?;
        let (file, off, nbytes) = gm_nommap.tensor_file_loc("blk.0.w").ok_or_else(|| {
            SimFailure::new(SUITE, scenario, seed, 6, "tensor_file_loc present", "None".to_string())
        })?;
        let mut raw = vec![0u8; nbytes];
        file.read_exact_at(&mut raw, off).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 6, "read_exact_at", e.to_string())
        })?;
        let nommap_f32: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            gm_nommap.tensor_bytes("blk.0.w").is_none() && nbytes == 16 && nommap_f32 == vals,
            "non-mmap GGUF tensor_file_loc read_exact_at parity",
            || format!("nbytes={nbytes} got={nommap_f32:?}"),
        )?;

        let shard_dir = TempDirGuard::new("gguf_multi", seed).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "create multi-shard dir", e)
        })?;
        let s1_path = shard_dir.path().join("model-00001-of-00002.gguf");
        let s2_path = shard_dir.path().join("model-00002-of-00002.gguf");
        let vals2 = [-7.5f32, 0.25, 9.0, -1.25];
        std::fs::write(&s1_path, &g_buf).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "write shard 1", e.to_string())
        })?;
        std::fs::write(&s2_path, build_gguf_bytes("deepseek41", "blk.1.w", &vals2)).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "write shard 2", e.to_string())
        })?;
        let multi = GgufModel::open(&s1_path).map_err(|e| {
            SimFailure::new(SUITE, scenario, seed, 7, "open 2-shard gguf", e.to_string())
        })?;
        let got2: Vec<f32> = multi
            .tensor_bytes("blk.1.w")
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            multi.tensor_bytes("blk.0.w").is_some() && got2 == vals2,
            "multi-shard GGUF resolves tensors across both shards",
            || format!("got2={got2:?}"),
        )?;

        let bad_gg = TempFileGuard::new("gguf_bad", seed, "gguf");
        for trunc in [0usize, 3, 12, 28, g_buf.len() - 4] {
            std::fs::write(bad_gg.path(), &g_buf[..trunc]).map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 8, "write trunc gguf", e.to_string())
            })?;
            check_invariant(
                SUITE,
                scenario,
                seed,
                8,
                GgufModel::open(bad_gg.path()).is_err(),
                "truncated GGUF cleanly rejected without panic",
                || format!("trunc={trunc} unexpectedly opened"),
            )?;
        }

        if let Some(mut child) = Command::new("zstd")
            .args(["-1", "-c"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .ok()
            .or_else(|| {
                Command::new("/opt/homebrew/bin/zstd")
                    .args(["-1", "-c"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .ok()
            })
        {
            let mut raw_big = vec![0u8; 512 * 1024];
            let mut r_big = SimRng::new(seed ^ 0x257D);
            for chunk in raw_big.chunks_exact_mut(8) {
                chunk.copy_from_slice(&r_big.next_u64().to_le_bytes());
            }
            let mut sin = child.stdin.take();
            let mut sout = child.stdout.take();
            let mut compressed = Vec::new();
            std::thread::scope(|s| {
                let w = s.spawn(|| {
                    if let Some(mut p) = sin.take() {
                        let _ = p.write_all(&raw_big);
                    }
                });
                if let Some(mut p) = sout.take() {
                    let _ = p.read_to_end(&mut compressed);
                }
                let _ = w.join();
            });
            let status_ok = child.wait().map(|st| st.success()).unwrap_or(false);
            if status_ok && compressed.len() > 128 * 1024 {
                let got = decompress_via_cli(&compressed).map_err(|e| {
                    SimFailure::new(SUITE, scenario, seed, 9, "decompress_via_cli large", e)
                })?;
                check_invariant(
                    SUITE,
                    scenario,
                    seed,
                    9,
                    got == raw_big,
                    "zstd CLI decompress >128 KiB avoids pipe deadlock and matches bit-exact",
                    || format!("got_len={} exp_len={}", got.len(), raw_big.len()),
                )?;
            }
        }
        checks += 7;
    }

    Ok(checks)
}

fn run_tokenizer_and_chat_parser_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "bpe_utf8_streaming_and_chat_tool_parsers";
    let mut rng = SimRng::new(seed ^ 0x70CE_0004);

    let mini_json = r#"{
        "added_tokens": [
            {"id": 120000, "content": "<｜hy_start:opensource｜>", "special": true},
            {"id": 120025, "content": "<｜hy_end:opensource｜>", "special": true},
            {"id": 120029, "content": "<think:opensource>", "special": false},
            {"id": 120030, "content": "</think:opensource>", "special": false}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
                "he": 8, "ll": 9, "hel": 10, "hell": 11, "hello": 12,
                "Ġw": 13, "or": 14, "ld": 15, "Ġwor": 16, "Ġworld": 17,
                "1": 18, "2": 19, "3": 20, "4": 21,
                "å": 22, "¥": 23, "½": 24, "ç": 25, "¨": 26, "ĭ": 27,
                "123": 28
            },
            "merges": [
                ["h", "e"], ["l", "l"], ["he", "l"], ["hel", "l"], ["hell", "o"],
                ["Ġ", "w"], ["o", "r"], ["l", "d"], ["Ġw", "or"], ["Ġwor", "ld"]
            ]
        }
    }"#;
    let tok = Hy4Tokenizer::from_tokenizer_json(mini_json).map_err(|e| {
        SimFailure::new(SUITE, scenario, seed, 0, "Hy4Tokenizer::from_tokenizer_json", e)
    })?;
    let ids = tok.encode("<think:opensource>hello world", true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        ids == vec![HY4_BOS_ID, HY4_THINK_OPEN_ID, 12, 17]
            && tok.decode(&ids, false) == "<｜hy_start:opensource｜><think:opensource>hello world"
            && tok.decode(&ids, true) == "<think:opensource>hello world"
            && split_numbers_1_to_3("abc1234xyz") == vec!["abc", "123", "4", "xyz"]
            && split_cjk_kana("好的，hello") == vec!["好的", "，hello"],
        "BPE encode/decode and pretokenizer splits exact",
        || format!("ids={ids:?}"),
    )?;

    let mut dec_cjk = StreamUtf8Decoder::default();
    let c0 = dec_cjk.push_token(&tok, 22, false);
    let c1 = dec_cjk.push_token(&tok, 23, false);
    let c2 = dec_cjk.push_token(&tok, 24, false);
    let cf = dec_cjk.flush();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        c0.is_empty() && c1.is_empty() && c2 == "好" && cf.is_empty(),
        "StreamUtf8Decoder holds partial 3-byte CJK sequence until complete",
        || format!("c0={c0:?} c1={c1:?} c2={c2:?} cf={cf:?}"),
    )?;

    let mock_tok = Hy4Tokenizer::mock_tokenizer();
    let utf8_samples = [
        "hello world 42!",
        "café résumé naïve — λx.x",
        "好的，测试中文UTF-8边界！",
        "mix 🚀🔥⚡ + 日本語 + ASCII 12345",
    ];
    let sample_str = utf8_samples[rng.next_usize(utf8_samples.len())];
    let mut dec_1b = StreamUtf8Decoder::default();
    let mut out_1b = String::new();
    for &b in sample_str.as_bytes() {
        out_1b.push_str(&dec_1b.push_token(&mock_tok, b as i32, false));
    }
    out_1b.push_str(&dec_1b.flush());
    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        out_1b == sample_str,
        "1-byte UTF-8 boundary streaming reconstructs exact multi-byte string",
        || format!("got={out_1b:?} exp={sample_str:?}"),
    )?;

    let mut dec_junk = StreamUtf8Decoder::default();
    for _ in 0..32 {
        let _ = dec_junk.push_token(&mock_tok, rng.next_u8() as i32, false);
    }
    let _ = dec_junk.flush();

    let hy4_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "What is the secret?".to_string(),
        reasoning_content: None,
        tool_calls: vec![],
    }];
    let hy4_tools = vec![ToolSpec {
        name: "lookup_secret".to_string(),
        description: "Lookup a secret key".to_string(),
        parameters_json: r#"{"type":"object"}"#.to_string(),
    }];
    let hy4_prompt = format_hy4_prompt(&hy4_msgs, &hy4_tools, ReasoningEffort::High, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        hy4_prompt.contains("reasoning_effort:high")
            && hy4_prompt.contains("lookup_secret")
            && hy4_prompt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"),
        "format_hy4_prompt includes effort, tools, and open think suffix",
        || format!("prompt={hy4_prompt}"),
    )?;

    let arg_val = format!("val_{}", rng.next_u32() % 1000);
    let raw_hy4 = format!(
        "checking...</think:opensource><tool_call:opensource>lookup_secret<arg_key:opensource>key</arg_key:opensource><arg_value:opensource>{arg_val}</arg_value:opensource></tool_call:opensource>"
    );
    let parsed_hy4 = parse_assistant_completion(&raw_hy4, true);
    let mut dec_hy4 = StreamUtf8Decoder::default();
    let mut streamed_hy4 = String::new();
    for &b in raw_hy4.as_bytes() {
        streamed_hy4.push_str(&dec_hy4.push_token(&mock_tok, b as i32, false));
    }
    streamed_hy4.push_str(&dec_hy4.flush());
    let parsed_hy4_stream = parse_assistant_completion(&streamed_hy4, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        4,
        parsed_hy4.reasoning_content == "checking..."
            && parsed_hy4.tool_calls.len() == 1
            && parsed_hy4.tool_calls[0].name == "lookup_secret"
            && parsed_hy4.tool_calls[0].arguments_json == format!(r#"{{"key":"{arg_val}"}}"#)
            && parsed_hy4_stream.reasoning_content == parsed_hy4.reasoning_content
            && parsed_hy4_stream.content == parsed_hy4.content
            && parsed_hy4_stream.tool_calls.len() == parsed_hy4.tool_calls.len()
            && parsed_hy4_stream.tool_calls[0].arguments_json == parsed_hy4.tool_calls[0].arguments_json,
        "Hy4 completion parser exact and invariant under 1-byte UTF-8 streaming",
        || format!("parsed={parsed_hy4:?}"),
    )?;

    let dsv_msgs = vec![
        ChatMessage {
            role: "system".to_string(),
            content: "Be concise.".to_string(),
            reasoning_content: None,
            tool_calls: vec![],
        },
        ChatMessage {
            role: "user".to_string(),
            content: "Check weather in Lisbon".to_string(),
            reasoning_content: None,
            tool_calls: vec![],
        },
    ];
    let dsv_tools = vec![ToolSpec {
        name: "get_weather".to_string(),
        description: "Fetch weather".to_string(),
        parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_string(),
    }];
    let p_think = format_dsv41_prompt(&dsv_msgs, &dsv_tools, ReasoningEffort::High, true);
    let p_chat = format_dsv41_prompt(&dsv_msgs, &[], ReasoningEffort::NoThink, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        p_think.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75")
            && p_think.contains("<｜DSML｜ calls>")
            && p_think.contains("<｜User｜>Check weather in Lisbon")
            && p_think.ends_with("<｜Assistant｜><think>")
            && p_chat.ends_with("<｜Assistant｜></think>")
            && !p_chat.contains("Reasoning Effort:"),
        "DSV41 chat template handles High think vs NoThink cleanly",
        || "dsv41 prompt mismatch".to_string(),
    )?;

    let days = rng.range_usize(1, 14);
    let raw_dsml = format!(
        "Need Lisbon weather.</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Lisbon</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">{days}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    let parsed_dsml = parse_dsv41_completion(&raw_dsml, true);
    let mut dec_dsml = StreamUtf8Decoder::default();
    let mut streamed_dsml = String::new();
    for &b in raw_dsml.as_bytes() {
        streamed_dsml.push_str(&dec_dsml.push_token(&mock_tok, b as i32, false));
    }
    streamed_dsml.push_str(&dec_dsml.flush());
    let parsed_dsml_stream = parse_dsv41_completion(&streamed_dsml, true);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        parsed_dsml.reasoning_content == "Need Lisbon weather."
            && parsed_dsml.content.is_empty()
            && parsed_dsml.tool_calls.len() == 1
            && parsed_dsml.tool_calls[0].name == "get_weather"
            && parsed_dsml.tool_calls[0].arguments_json
                == format!(r#"{{"city":"Lisbon","days":{days}}}"#)
            && parsed_dsml_stream.reasoning_content == parsed_dsml.reasoning_content
            && parsed_dsml_stream.tool_calls.len() == 1
            && parsed_dsml_stream.tool_calls[0].arguments_json
                == parsed_dsml.tool_calls[0].arguments_json,
        "DSML completion parser exact and invariant under 1-byte UTF-8 streaming",
        || format!("parsed={parsed_dsml:?}"),
    )?;

    let tag_frags = [
        "<think:opensource>",
        "</think:opensource>",
        "<tool_call:opensource>",
        "</tool_call:opensource>",
        "<arg_key:opensource>",
        "</arg_key:opensource>",
        "<arg_value:opensource>",
        "</arg_value:opensource>",
        "<think>",
        "</think>",
        "<｜DSML｜ calls>",
        "</｜DSML｜ calls>",
        "<｜DSML｜ invoke name=\"fn\">",
        "</｜DSML｜ invoke>",
        "<｜DSML｜ parameter name=\"x\" string=\"true\">",
        "</｜DSML｜ parameter>",
        "abc",
        "123",
        "\"",
        "<",
        ">",
    ];
    for _ in 0..16 {
        let mut s = String::new();
        let n_frags = rng.range_usize(1, 10);
        for _ in 0..n_frags {
            let frag = tag_frags[rng.next_usize(tag_frags.len())];
            if rng.chance(1, 4) && frag.len() > 2 {
                let mut cut = rng.range_usize(1, frag.len() - 1);
                while cut > 0 && !frag.is_char_boundary(cut) {
                    cut -= 1;
                }
                s.push_str(&frag[..cut]);
            } else {
                s.push_str(frag);
            }
        }
        let _ = parse_assistant_completion(&s, rng.chance(1, 2));
        let _ = parse_dsv41_completion(&s, rng.chance(1, 2));
    }

    Ok(10)
}

fn run_dsv41_server_runner_invariants(seed: u64, run_mc: bool) -> Result<u64, SimFailure> {
    let scenario = "dsv41_runner_prefix_reuse_and_suffix_specinfer";
    let mut rng = SimRng::new(seed ^ 0xD547_0005);

    let kv100: Vec<i32> = (0..100).collect();
    let mut p45: Vec<i32> = (0..45).collect();
    p45.push(999);
    let kv_long: Vec<i32> = (0..2050).collect();
    let mut p_long: Vec<i32> = (0..2001).collect();
    p_long.push(9999);
    let kv_wrap: Vec<i32> = (0..2400).collect();
    let mut p_wrap: Vec<i32> = (0..2001).collect();
    p_wrap.push(9999);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3, 4], 512, 800) == 3
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&[1, 2, 3], &[1, 2, 3], 512, 800) == 2
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv100, &p45, 512, 800) == 44
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_long, &p_long, 512, 800) == 2000
            && Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_wrap, &p_wrap, 512, 800) == 0,
        "compute_safe_prefix_reuse exact edge rules",
        || "exact prefix reuse edge rule failed".to_string(),
    )?;

    for step in 0..48u64 {
        let swa = [64usize, 128, 256, 512][rng.next_usize(4)];
        let ring = swa + rng.range_usize(16, 600);
        let kv_len = rng.range_usize(0, ring + swa + 400);
        let kv: Vec<i32> = (0..kv_len as i32).collect();
        let share = if kv_len == 0 { 0 } else { rng.range_usize(0, kv_len) };
        let tail = rng.range_usize(0, 20);
        let mut prompt: Vec<i32> = kv[..share].to_vec();
        for t in 0..tail {
            prompt.push(1_000_000 + t as i32);
        }
        let reuse = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv, &prompt, swa, ring);
        let lcp = kv
            .iter()
            .zip(&prompt)
            .take_while(|(a, b)| a == b)
            .count();
        check_invariant(
            SUITE,
            scenario,
            seed,
            step + 1,
            reuse <= lcp && (prompt.is_empty() || reuse < prompt.len()),
            "safe prefix reuse <= lcp and always leaves >= 1 trailing token",
            || format!("kv_len={kv_len} prompt_len={} lcp={lcp} reuse={reuse}", prompt.len()),
        )?;
        if prompt.len() <= 1 || kv.is_empty() {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse == 0,
                "empty kv or <=1 token prompt forces reuse == 0",
                || format!("kv_len={kv_len} prompt_len={} reuse={reuse}", prompt.len()),
            )?;
        }
        if reuse > 0 && reuse < kv_len {
            let q_min = reuse.saturating_sub(swa + 2);
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse % 2 == 0 && reuse >= 2 && kv_len <= q_min + ring,
                "rewind prefix reuse must be even >= 2 and within un-overwritten SWA ring",
                || format!("kv_len={kv_len} reuse={reuse} swa={swa} ring={ring} q_min={q_min}"),
            )?;
        }
        if lcp == kv_len && kv_len > 0 && prompt.len() > kv_len {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse == kv_len,
                "pure prefix extension preserves full kv_len even when odd",
                || format!("kv_len={kv_len} prompt_len={} reuse={reuse}", prompt.len()),
            )?;
        }
    }

    let b_swa = [128usize, 256, 512][rng.next_usize(3)];
    let b_ring = b_swa + rng.range_usize(64, 512);
    let target_even = (b_swa + rng.range_usize(10, 200)) & !1;
    let q_min_exact = target_even.saturating_sub(b_swa + 2);
    let exact_ok_len = q_min_exact + b_ring;
    let exact_fail_len = exact_ok_len + 1;
    let kv_ok: Vec<i32> = (0..exact_ok_len as i32).collect();
    let kv_fail: Vec<i32> = (0..exact_fail_len as i32).collect();
    let mut p_bound: Vec<i32> = (0..target_even as i32).collect();
    p_bound.push(9_999_999);
    let r_ok = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_ok, &p_bound, b_swa, b_ring);
    let r_fail = Dsv41ModelRunner::compute_safe_prefix_reuse(&kv_fail, &p_bound, b_swa, b_ring);
    check_invariant(
        SUITE,
        scenario,
        seed,
        49,
        r_ok == target_even && r_fail == 0,
        "compute_safe_prefix_reuse exact wraparound boundary (q_min + ring vs +1)",
        || format!("target_even={target_even} r_ok={r_ok} r_fail={r_fail} swa={b_swa} ring={b_ring}"),
    )?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        50,
        Dsv41SpecMode::parse("off") == Some(Dsv41SpecMode::Off)
            && Dsv41SpecMode::parse("suffix") == Some(Dsv41SpecMode::Suffix)
            && Dsv41SpecMode::parse("dspark") == Some(Dsv41SpecMode::Dspark)
            && Dsv41SpecMode::parse("hybrid") == Some(Dsv41SpecMode::Hybrid)
            && Dsv41SpecMode::parse("bogus").is_none(),
        "Dsv41SpecMode::parse exact variants",
        || "Dsv41SpecMode::parse mismatch".to_string(),
    )?;

    let mut drafter = SuffixDrafter::new(SuffixDraftConfig {
        cost_model: VerifyCostModel::tiberius_regime_b(),
        ..Default::default()
    });
    let base_tok = rng.range_i32(0, 200);
    let seq: Vec<i32> = (0..24).map(|i| base_tok + i).collect();
    drafter.extend_tokens(&seq);
    drafter.extend_tokens(&seq);
    let ctx: Vec<i32> = (1..6).map(|i| base_tok + i).collect();
    let plan_stoch = drafter.draft(&ctx, base_tok + 6, 5, 0.8, 16);
    let cands_stoch = Dsv41ModelRunner::suffix_plan_to_candidates(&plan_stoch);
    check_invariant(
        SUITE,
        scenario,
        seed,
        51,
        cands_stoch.len() == plan_stoch.tokens.len()
            && !cands_stoch.is_empty()
            && cands_stoch[0].token_id == base_tok + 7
            && cands_stoch[0].q_dist == vec![(base_tok + 7, 1.0)],
        "suffix_plan_to_candidates preserves 1-hot q_dist for stochastic plans",
        || format!("cands={cands_stoch:?}"),
    )?;
    let plan_greedy = drafter.draft(&ctx, base_tok + 6, 5, 0.0, 0);
    let cands_greedy = Dsv41ModelRunner::suffix_plan_to_candidates(&plan_greedy);
    check_invariant(
        SUITE,
        scenario,
        seed,
        52,
        cands_greedy.len() == plan_greedy.tokens.len()
            && !cands_greedy.is_empty()
            && cands_greedy
                .iter()
                .zip(&plan_greedy.tokens)
                .all(|(c, t)| c.token_id == t.token_id && c.q_dist.is_empty()),
        "suffix_plan_to_candidates preserves exact token_ids and empty q_dist for greedy plans",
        || format!("cands={cands_greedy:?}"),
    )?;

    let empty_ds = DsparkBlockOutput::default();
    check_invariant(
        SUITE,
        scenario,
        seed,
        53,
        Dsv41ModelRunner::dspark_output_to_candidates(&empty_ds).is_empty(),
        "dspark_output_to_candidates handles empty block cleanly",
        || "expected empty candidates".to_string(),
    )?;

    let pruned = PrunedDraftVocab::build(64, 16, &[0, 1, 2], None);
    let n_ds = rng.range_usize(1, 5);
    let mut ds_tokens = Vec::with_capacity(n_ds);
    let mut raw_confs = Vec::with_capacity(n_ds);
    for pos in 0..n_ds {
        let mut draft_logits = vec![-25.0f32; 16];
        let a = rng.next_usize(16);
        let b = (a + 1 + rng.next_usize(15)) % 16;
        draft_logits[a] = 0.5 + rng.next_f32() * 2.0;
        draft_logits[b] = 0.5 + rng.next_f32() * 2.0;
        let (tok_id, q_dist) = if pos % 2 == 0 {
            pruned.sample_pruned_draft(&draft_logits, 1.0, 0, 8, rng.next_f64())
        } else {
            (pruned.to_full_id(a), Vec::new())
        };
        let conf = rng.next_f32();
        raw_confs.push(conf);
        ds_tokens.push(DsparkDraftToken {
            token_id: tok_id,
            raw_conf: conf,
            q_dist,
        });
    }
    let ds_out = DsparkBlockOutput {
        tokens: ds_tokens.clone(),
        raw_confs,
        low_roi_step: rng.chance(1, 2),
        draft_elapsed_ms: 1.5,
    };
    let ds_cands = Dsv41ModelRunner::dspark_output_to_candidates(&ds_out);
    check_invariant(
        SUITE,
        scenario,
        seed,
        54,
        ds_cands.len() == ds_tokens.len()
            && ds_cands.iter().zip(&ds_tokens).all(|(c, t)| {
                c.token_id == t.token_id
                    && c.q_dist.len() == t.q_dist.len()
                    && c.q_dist
                        .iter()
                        .zip(&t.q_dist)
                        .all(|((id1, p1), (id2, p2))| id1 == id2 && p1.to_bits() == p2.to_bits())
            }),
        "dspark_output_to_candidates preserves exact token_id and bit-identical sparse q_dist",
        || format!("ds_cands={ds_cands:?}"),
    )?;

    if run_mc {
        let mut logits = vec![-20.0f32; 16];
        let tok_a = (base_tok + 7) as usize % 16;
        let tok_b = (tok_a + 2) % 16;
        logits[tok_a] = 0.0;
        logits[tok_b] = 0.0;
        let cand_1hot = ti_sched::DraftCandidate {
            token_id: tok_a as i32,
            q_dist: vec![(tok_a as i32, 1.0)],
        };
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            seed,
            stop_tokens: Vec::new(),
        };
        let mut verify_rng = rng.next_u64() | 1;
        let mut ca = 0usize;
        let mut cb = 0usize;
        let trials = 4000usize;
        for _ in 0..trials {
            let (_, tok) = specinfer_verify_step(&logits, &cand_1hot, &params, &mut verify_rng);
            if tok == tok_a as i32 {
                ca += 1;
            } else if tok == tok_b as i32 {
                cb += 1;
            }
        }
        check_close_f64(SUITE, scenario, seed, 55, "1-hot suffix SpecInfer p(a)", ca as f64 / trials as f64, 0.5, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 55, "1-hot suffix SpecInfer p(b)", cb as f64 / trials as f64, 0.5, 0.035, 0.0)?;

        let mut target_logits = vec![-30.0f32; 64];
        let id0 = pruned.to_full_id(0) as usize;
        let id1 = pruned.to_full_id(1) as usize;
        let id_out = (0..64i32)
            .find(|&id| pruned.to_active_idx(id).is_none())
            .unwrap_or(63) as usize;
        target_logits[id0] = 0.0;
        target_logits[id1] = 0.0;
        target_logits[id_out] = 0.0;
        let mut dlogits = vec![-40.0f32; 16];
        dlogits[0] = 1.0;
        dlogits[1] = 0.0;
        let mut ds_c0 = 0usize;
        let mut ds_c1 = 0usize;
        let mut ds_cout = 0usize;
        for _ in 0..trials {
            let (tid, qd) = pruned.sample_pruned_draft(&dlogits, 1.0, 0, 8, rng.next_f64());
            let blk = DsparkBlockOutput {
                tokens: vec![DsparkDraftToken {
                    token_id: tid,
                    raw_conf: 0.9,
                    q_dist: qd,
                }],
                raw_confs: vec![0.9],
                low_roi_step: false,
                draft_elapsed_ms: 1.0,
            };
            let converted = Dsv41ModelRunner::dspark_output_to_candidates(&blk);
            let (_, tok) = specinfer_verify_step(&target_logits, &converted[0], &params, &mut verify_rng);
            if tok == id0 as i32 {
                ds_c0 += 1;
            } else if tok == id1 as i32 {
                ds_c1 += 1;
            } else if tok == id_out as i32 {
                ds_cout += 1;
            }
        }
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(id0)", ds_c0 as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(id1)", ds_c1 as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 56, "dspark_output_to_candidates SpecInfer p(out)", ds_cout as f64 / trials as f64, 1.0 / 3.0, 0.035, 0.0)?;
    }

    Ok(56)
}

struct ChunkedSliceReader<'a> {
    data: &'a [u8],
    pos: usize,
    rng: SimRng,
    fixed_chunk: Option<usize>,
}

impl<'a> Read for ChunkedSliceReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let rem = self.data.len() - self.pos;
        let max_take = match self.fixed_chunk {
            Some(c) => c,
            None => self.rng.range_usize(1, 13),
        };
        let n = rem.min(buf.len()).min(max_take);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn run_http_framing_chunk_split_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "http_framing_arbitrary_chunk_splits";
    let mut rng = SimRng::new(seed ^ 0x4770_0006);

    let body = format!(r#"{{"model":"hy4-flash","seed":{seed},"msg":"héllo 🚀"}}"#);
    let raw_cl = format!(
        "POST /v1/chat/completions?foo=bar HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
        body.len(),
        body
    );

    let mut whole_r = BufReader::new(raw_cl.as_bytes());
    let ref_req = read_http_request(&mut whole_r)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "parse whole HTTP request", format!("{e:?}")))?
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 0, "expected Some(HttpRequest)", "None".to_string()))?;

    for (mode_idx, fixed) in [Some(1usize), Some(2), None].iter().copied().enumerate() {
        let mut r = BufReader::with_capacity(
            4,
            ChunkedSliceReader {
                data: raw_cl.as_bytes(),
                pos: 0,
                rng: rng.fork(mode_idx as u64),
                fixed_chunk: fixed,
            },
        );
        let got = read_http_request(&mut r)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, mode_idx as u64, "parse chunked HTTP request", format!("{e:?}")))?
            .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, mode_idx as u64, "expected Some", "None".to_string()))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            mode_idx as u64,
            got.method == ref_req.method
                && got.path == ref_req.path
                && got.body == ref_req.body
                && got.close_conn == ref_req.close_conn
                && got.headers == ref_req.headers,
            "HTTP/1.1 parse is invariant across 1-byte, 2-byte, and random chunk splits",
            || format!("mode={mode_idx} got_path={} got_body_len={}", got.path, got.body.len()),
        )?;
    }

    let c1 = &body.as_bytes()[..body.len() / 2];
    let c2 = &body.as_bytes()[body.len() / 2..];
    let mut raw_te = Vec::new();
    raw_te.extend_from_slice(
        b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    );
    raw_te.extend_from_slice(format!("{:x}\r\n", c1.len()).as_bytes());
    raw_te.extend_from_slice(c1);
    raw_te.extend_from_slice(b"\r\n");
    raw_te.extend_from_slice(format!("{:x}\r\n", c2.len()).as_bytes());
    raw_te.extend_from_slice(c2);
    raw_te.extend_from_slice(b"\r\n0\r\n\r\n");

    let mut r_te = BufReader::with_capacity(
        3,
        ChunkedSliceReader {
            data: &raw_te,
            pos: 0,
            rng: rng.fork(99),
            fixed_chunk: Some(1),
        },
    );
    let te_req = read_http_request(&mut r_te)
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "parse TE chunked 1-byte", format!("{e:?}")))?
        .ok_or_else(|| SimFailure::new(SUITE, scenario, seed, 5, "expected Some TE", "None".to_string()))?;
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        te_req.path == "/v1/messages" && te_req.body == body.as_bytes() && te_req.close_conn,
        "Transfer-Encoding: chunked under 1-byte splits matches exact body",
        || format!("got_len={} exp_len={}", te_req.body.len(), body.len()),
    )?;

    let mut r_hdr_big = BufReader::new(raw_cl.as_bytes());
    let hdr_err = read_http_request_with_limits(&mut r_hdr_big, 32, 4096);
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        hdr_err == Err(HttpParseError::HeadersTooLarge),
        "oversized HTTP headers cleanly fail with HeadersTooLarge (431)",
        || format!("hdr_err={hdr_err:?}"),
    )?;

    let mut r_body_big = BufReader::new(raw_cl.as_bytes());
    let body_err = read_http_request_with_limits(&mut r_body_big, 4096, 8);
    check_invariant(
        SUITE,
        scenario,
        seed,
        7,
        body_err == Err(HttpParseError::PayloadTooLarge),
        "oversized HTTP body cleanly fails with PayloadTooLarge (413)",
        || format!("body_err={body_err:?}"),
    )?;

    for step in 0..16u64 {
        let mut fuzz_bytes = vec![0u8; rng.range_usize(0, 128)];
        rng.fill_bytes(&mut fuzz_bytes);
        let mut r_fuzz = BufReader::new(ChunkedSliceReader {
            data: &fuzz_bytes,
            pos: 0,
            rng: rng.fork(1000 + step),
            fixed_chunk: None,
        });
        let _ = read_http_request(&mut r_fuzz);
    }

    Ok(20)
}

fn http_send_raw(addr: std::net::SocketAddr, req: &[u8], split_one_byte: bool) -> Result<String, String> {
    let mut s = TcpStream::connect(addr).map_err(|e| format!("connect: {e}"))?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
    if split_one_byte {
        for b in req {
            s.write_all(std::slice::from_ref(b))
                .map_err(|e| format!("write 1b: {e}"))?;
        }
    } else if !req.is_empty() {
        s.write_all(req).map_err(|e| format!("write: {e}"))?;
    }
    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::ConnectionReset && !raw.is_empty() => break,
            Err(e) => return Err(format!("read: {e}")),
        }
    }
    String::from_utf8(raw).map_err(|e| format!("utf8: {e}"))
}

struct StepGate {
    state: Mutex<(bool, usize)>,
    cv: Condvar,
}

impl StepGate {
    fn new(released: bool) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((released, 0)),
            cv: Condvar::new(),
        })
    }

    fn on_step_enter(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = g.1.saturating_add(1);
        self.cv.notify_all();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !g.0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (ng, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
    }

    fn wait_entered(&self, min_entered: usize) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(2);
        while g.1 < min_entered {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, _) = self
                .cv
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
        true
    }

    fn release(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.0 = true;
        self.cv.notify_all();
    }
}

struct GatedMockRunner {
    inner: MockModelRunner,
    gate: Arc<StepGate>,
    kind: EngineKind,
    telemetry: PhaseTelemetryData,
}

impl ModelRunner for GatedMockRunner {
    fn on_worker_start(&mut self) -> Result<(), String> {
        self.inner.on_worker_start()
    }

    fn kv_window(&self) -> usize {
        self.inner.kv_window()
    }

    fn take_step_metrics(&mut self) -> RunnerStepMetrics {
        self.inner.take_step_metrics()
    }

    fn flush_profile(&self) {
        self.inner.flush_profile();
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

    fn commit_prefix(&mut self, seq: &SeqKvState, full_tokens: &[i32]) {
        self.inner.commit_prefix(seq, full_tokens);
    }

    fn free_seq(&mut self, seq: SeqKvState) {
        self.inner.free_seq(seq);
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
        self.gate.on_step_enter();
        self.inner
            .step_batch(tokens, positions, tok_histories, seq_states, phys_slots, logit_rows)
    }
}

impl PhaseMetricsSnapshot for GatedMockRunner {
    fn engine_kind(&self) -> EngineKind {
        self.kind
    }

    fn phase_metrics_snapshot(&self) -> PhaseTelemetryData {
        self.telemetry
    }
}

fn validate_prometheus_roofline_body(
    scenario: &'static str,
    seed: u64,
    tick: u64,
    body: &str,
    engine_kind: EngineKind,
    exp_cap: usize,
    exp_rej: u64,
    exp_depth: Option<usize>,
) -> Result<u64, SimFailure> {
    let eng = engine_kind.as_str();
    let mut required: Vec<String> = vec![
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"gpu_trunk\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"cpu_moe\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"pcie_dma\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"kv_attn\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"engram\"}} "),
        format!("tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"other\"}} "),
        format!("tiberius_infer_vcache_hit_ratio{{engine=\"{eng}\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"gddr6\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"ddr4\"}} "),
        format!("tiberius_infer_roofline_util_ratio{{engine=\"{eng}\",resource=\"pcie\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"gddr6\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"ddr4\"}} "),
        format!("tiberius_infer_bytes_moved_total{{engine=\"{eng}\",resource=\"pcie\"}} "),
        "tiberius_infer_actor_queue_depth ".to_string(),
        format!("tiberius_infer_actor_queue_capacity {exp_cap}"),
        format!("tiberius_infer_actor_rejected_total {exp_rej}"),
    ];
    match engine_kind {
        EngineKind::Hy4 => {
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"dfly2\"}} "
            ));
        }
        EngineKind::Dsv41 => {
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_draft\"}} "
            ));
            required.push(format!(
                "tiberius_infer_phase_us_total{{engine=\"{eng}\",phase=\"spec_verify\"}} "
            ));
        }
        EngineKind::Mock => {}
    }
    if let Some(d) = exp_depth {
        required.push(format!("tiberius_infer_actor_queue_depth {d}"));
    }

    for needle in &required {
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            body.contains(needle.as_str()),
            "Prometheus /metrics contains required Phase-2 roofline series",
            || format!("missing={needle} body={body}"),
        )?;
    }

    let mut parsed_samples = 0u64;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let val_str = line.split_whitespace().last().unwrap_or("");
        let parsed = val_str.parse::<f64>();
        let ok = matches!(parsed, Ok(v) if v.is_finite() && v >= 0.0)
            && !val_str.eq_ignore_ascii_case("nan")
            && !val_str.eq_ignore_ascii_case("inf")
            && !val_str.eq_ignore_ascii_case("+inf")
            && !val_str.eq_ignore_ascii_case("-inf");
        check_invariant(
            SUITE,
            scenario,
            seed,
            tick,
            ok,
            "every Prometheus sample value is finite non-negative with zero NaN/Inf",
            || format!("bad line={line}"),
        )?;
        parsed_samples += 1;
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        tick,
        parsed_samples >= 16,
        "Prometheus /metrics emits full roofline sample set",
        || format!("parsed_samples={parsed_samples}"),
    )?;

    Ok(2)
}

fn run_atomic_phase_telemetry_and_prometheus_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "atomic_phase_telemetry_and_prometheus_roofline";
    let mut rng = SimRng::new(seed ^ 0xAE0F_0007);

    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        sanitize_ratio(0.0) == 0.0
            && sanitize_ratio(-0.0) == 0.0
            && sanitize_ratio(-1.5) == 0.0
            && sanitize_ratio(f64::NAN) == 0.0
            && sanitize_ratio(f64::INFINITY) == 0.0
            && sanitize_ratio(f64::NEG_INFINITY) == 0.0
            && (sanitize_ratio(0.75) - 0.75).abs() < 1e-12
            && EngineKind::from_u64(EngineKind::Mock.as_u64()) == EngineKind::Mock
            && EngineKind::from_u64(EngineKind::Hy4.as_u64()) == EngineKind::Hy4
            && EngineKind::from_u64(EngineKind::Dsv41.as_u64()) == EngineKind::Dsv41
            && EngineKind::from_u64(99) == EngineKind::Mock,
        "sanitize_ratio strips NaN/Inf/negatives and EngineKind u64 roundtrip exact",
        || "sanitize_ratio or EngineKind invariant failed".to_string(),
    )?;

    let hy4_t = Hy4PhaseTelemetry {
        prefill_tokens: rng.range_usize(1, 4096) as u64,
        decode_tokens: rng.range_usize(1, 512) as u64,
        steps: rng.range_usize(1, 256) as u64,
        gpu_trunk_us: rng.range_usize(10, 500_000) as u64,
        cpu_moe_us: rng.range_usize(10, 500_000) as u64,
        pcie_dma_us: rng.range_usize(10, 200_000) as u64,
        kv_attn_us: rng.range_usize(10, 400_000) as u64,
        engram_us: rng.range_usize(0, 50_000) as u64,
        dfly2_us: rng.range_usize(0, 100_000) as u64,
        other_us: rng.range_usize(0, 50_000) as u64,
        vcache_hits: rng.range_usize(0, 10_000) as u64,
        vcache_misses: rng.range_usize(0, 10_000) as u64,
        vram_bytes_moved: rng.next_u64() & 0x00FF_FFFF_FFFF,
        ddr4_bytes_moved: rng.next_u64() & 0x000F_FFFF_FFFF,
        pcie_bytes_moved: rng.next_u64() & 0x0003_FFFF_FFFF,
    };
    let dsv_t = Dsv41PhaseTelemetry {
        prefill_tokens: rng.range_usize(1, 4096) as u64,
        decode_tokens: rng.range_usize(1, 512) as u64,
        steps: rng.range_usize(1, 256) as u64,
        gpu_trunk_us: rng.range_usize(10, 500_000) as u64,
        cpu_moe_us: rng.range_usize(10, 500_000) as u64,
        pcie_dma_us: rng.range_usize(10, 200_000) as u64,
        kv_attn_us: rng.range_usize(10, 400_000) as u64,
        engram_us: rng.range_usize(0, 50_000) as u64,
        spec_draft_us: rng.range_usize(0, 100_000) as u64,
        spec_verify_us: rng.range_usize(0, 100_000) as u64,
        other_us: rng.range_usize(0, 50_000) as u64,
        vcache_hits: rng.range_usize(0, 10_000) as u64,
        vcache_misses: rng.range_usize(0, 10_000) as u64,
        vram_bytes_moved: rng.next_u64() & 0x00FF_FFFF_FFFF,
        ddr4_bytes_moved: rng.next_u64() & 0x000F_FFFF_FFFF,
        pcie_bytes_moved: rng.next_u64() & 0x0003_FFFF_FFFF,
    };

    let toxic_mock = PhaseTelemetryData {
        engine: EngineKind::Mock,
        steps: 7,
        other_us: 1234,
        vcache_hit_ratio: f64::NAN,
        gddr6_roofline_util: f64::INFINITY,
        ddr4_roofline_util: f64::NEG_INFINITY,
        pcie_roofline_util: -3.25,
        ..PhaseTelemetryData::default()
    };
    let atom_mock = AtomicPhaseTelemetry::new(EngineKind::Mock);
    atom_mock.publish(&toxic_mock);
    let loaded_mock = atom_mock.load();
    check_invariant(
        SUITE,
        scenario,
        seed,
        1,
        loaded_mock.engine == EngineKind::Mock
            && loaded_mock.steps == 7
            && loaded_mock.other_us == 1234
            && loaded_mock.vcache_hit_ratio == 0.0
            && loaded_mock.gddr6_roofline_util == 0.0
            && loaded_mock.ddr4_roofline_util == 0.0
            && loaded_mock.pcie_roofline_util == 0.0,
        "AtomicPhaseTelemetry sanitizes NaN/Inf/negative ratios on publish/load",
        || format!("loaded_mock={loaded_mock:?}"),
    )?;

    let mut checks = 2u64;
    for (i, snap) in [
        loaded_mock,
        PhaseTelemetryData::from_hy4(hy4_t),
        PhaseTelemetryData::from_dsv41(dsv_t),
    ]
    .iter()
    .enumerate()
    {
        let atom = AtomicPhaseTelemetry::new(snap.engine);
        atom.publish(snap);
        let got = atom.load();
        check_invariant(
            SUITE,
            scenario,
            seed,
            2 + i as u64,
            got == *snap,
            "AtomicPhaseTelemetry seqlock publish/load roundtrips exact snapshot",
            || format!("got={got:?} exp={snap:?}"),
        )?;
        let cap = rng.range_usize(1, 128);
        let depth = rng.range_usize(0, cap);
        let rej = rng.range_usize(0, 500) as u64;
        let mut prom = String::new();
        append_prometheus_roofline(&mut prom, &got, depth, cap, rej);
        checks += validate_prometheus_roofline_body(
            scenario,
            seed,
            2 + i as u64,
            &prom,
            snap.engine,
            cap,
            rej,
            Some(depth),
        )?;
        checks += 1;
    }

    Ok(checks)
}

fn run_bounded_actor_burst_dst(seed: u64, cap: usize) -> Result<u64, SimFailure> {
    let scenario = "ti_server_bounded_actor_concurrent_burst";
    let mut rng = SimRng::new(seed ^ 0xAC70_0008 ^ (cap as u64));

    let tok_zero = Hy4Tokenizer::mock_tokenizer();
    let zero_runner = MockModelRunner::new(tok_zero.vocab_size(), vec![b'x' as i32], HY4_EOS_ID);
    let zero_res = EngineHandle::try_spawn_with_queue_cap(
        zero_runner,
        SchedulerConfig::default(),
        tok_zero,
        ServerConfig {
            model_id: "mock-cap0".to_string(),
            max_context: 1024,
            vram_experts_loaded: 0,
            total_vram_bytes: 0,
        },
        0,
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        0,
        zero_res.is_err(),
        "try_spawn_with_queue_cap(0) returns Err",
        || "expected Err for max_queue == 0".to_string(),
    )?;

    let gate = StepGate::new(false);
    let tok = Hy4Tokenizer::mock_tokenizer();
    let reply = vec![b'o' as i32, b'k' as i32];
    let inner = MockModelRunner::new(tok.vocab_size(), reply, HY4_EOS_ID);
    let runner = GatedMockRunner {
        inner,
        gate: Arc::clone(&gate),
        kind: EngineKind::Dsv41,
        telemetry: PhaseTelemetryData::from_dsv41(Dsv41PhaseTelemetry {
            prefill_tokens: 16,
            decode_tokens: 4,
            steps: 2,
            gpu_trunk_us: 1200,
            cpu_moe_us: 800,
            pcie_dma_us: 300,
            kv_attn_us: 400,
            engram_us: 100,
            spec_draft_us: 50,
            spec_verify_us: 75,
            other_us: 25,
            vcache_hits: 90,
            vcache_misses: 10,
            vram_bytes_moved: 100_000_000,
            ddr4_bytes_moved: 20_000_000,
            pcie_bytes_moved: 1_000_000,
        }),
    };
    let sched_cfg = SchedulerConfig {
        max_slots: 1,
        max_batch_tokens: 64,
        ..SchedulerConfig::default()
    };
    let engine = EngineHandle::try_spawn_with_queue_cap(
        runner,
        sched_cfg,
        tok,
        ServerConfig {
            model_id: "dsv41-burst".to_string(),
            max_context: 2048,
            vram_experts_loaded: 0,
            total_vram_bytes: 0,
        },
        cap,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "try_spawn_with_queue_cap", e))?;

    let sampling = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        max_tokens: 4,
        seed,
        stop_tokens: vec![HY4_EOS_ID],
    };

    let (first_id, first_rx) = engine
        .try_submit(Priority::Interactive, vec![10, 11, 12], sampling.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "submit trigger req", e.to_string()))?;

    check_invariant(
        SUITE,
        scenario,
        seed,
        2,
        gate.wait_entered(1),
        "worker entered gated step_batch for trigger request",
        || format!("cap={cap}"),
    )?;

    let n_threads = rng.range_usize(2, 5);
    let per_thread = (cap / n_threads) + rng.range_usize(2, 5);
    let total_burst = n_threads * per_thread;
    let exp_accepted = cap - 1;
    let exp_rejected = total_burst - exp_accepted;

    let mut thread_results = Vec::with_capacity(n_threads);
    thread::scope(|s| {
        let mut hs = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let eng = Arc::clone(&engine);
            let samp = sampling.clone();
            hs.push(s.spawn(move || {
                let mut ok_list = Vec::new();
                let mut qfull = 0usize;
                let mut other_err = 0usize;
                for j in 0..per_thread {
                    let prio = if (tid + j) % 2 == 0 {
                        Priority::Interactive
                    } else {
                        Priority::Batch
                    };
                    let prompt = vec![20 + tid as i32, 30 + j as i32, 40];
                    match eng.try_submit(prio, prompt, samp.clone()) {
                        Ok(pair) => ok_list.push(pair),
                        Err(SubmitError::QueueFull) => qfull += 1,
                        Err(SubmitError::Shutdown) => other_err += 1,
                    }
                }
                (ok_list, qfull, other_err)
            }));
        }
        for h in hs {
            thread_results.push(h.join().unwrap());
        }
    });

    let mut accepted_rxs = Vec::with_capacity(cap);
    let mut seen_ids = BTreeSet::new();
    seen_ids.insert(first_id);
    accepted_rxs.push(first_rx);
    let mut burst_accepted = 0usize;
    let mut burst_qfull = 0usize;
    let mut burst_other = 0usize;
    for (oks, qf, oe) in thread_results {
        burst_accepted += oks.len();
        burst_qfull += qf;
        burst_other += oe;
        for (rid, rx) in oks {
            check_invariant(
                SUITE,
                scenario,
                seed,
                3,
                seen_ids.insert(rid),
                "every accepted try_submit receives a unique req_id",
                || format!("duplicate req_id={rid}"),
            )?;
            accepted_rxs.push(rx);
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        3,
        burst_accepted == exp_accepted
            && burst_qfull == exp_rejected
            && burst_other == 0
            && engine.actor_rejected_total() == exp_rejected as u64
            && engine.actor_queue_depth() == cap
            && engine.actor_queue_capacity() == cap,
        "exact QueueFull accounting and bounded queue depth under concurrent burst",
        || {
            format!(
                "cap={cap} burst={total_burst} acc={burst_accepted}/{exp_accepted} qf={burst_qfull}/{exp_rejected} other={burst_other} rej_tot={} depth={}",
                engine.actor_rejected_total(),
                engine.actor_queue_depth()
            )
        },
    )?;

    gate.release();

    for (idx, rx) in accepted_rxs.into_iter().enumerate() {
        let mut finished = false;
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(3)) {
            if ev.finished {
                finished = true;
                break;
            }
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            finished,
            "every accepted request drains to finished=true after gate release",
            || format!("cap={cap} idx={idx} did not finish"),
        )?;
    }

    let drain_deadline = Instant::now() + Duration::from_secs(2);
    while engine.actor_queue_depth() != 0 && Instant::now() < drain_deadline {
        thread::sleep(Duration::from_millis(1));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        5,
        engine.actor_queue_depth() == 0 && engine.actor_rejected_total() == exp_rejected as u64,
        "zero leaked QueuePermits after full drain (actor_queue_depth == 0)",
        || {
            format!(
                "cap={cap} depth={} rej={}",
                engine.actor_queue_depth(),
                engine.actor_rejected_total()
            )
        },
    )?;

    let (_post_id, post_rx) = engine
        .try_submit(Priority::Interactive, vec![50, 51], sampling.clone())
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "post-drain submit", e.to_string()))?;
    let mut post_done = false;
    while let Ok(ev) = post_rx.recv_timeout(Duration::from_secs(3)) {
        if ev.finished {
            post_done = true;
            break;
        }
    }
    let post_deadline = Instant::now() + Duration::from_secs(2);
    while engine.actor_queue_depth() != 0 && Instant::now() < post_deadline {
        thread::sleep(Duration::from_millis(1));
    }
    check_invariant(
        SUITE,
        scenario,
        seed,
        6,
        post_done && engine.actor_queue_depth() == 0,
        "queue recovers full usability and drains back to depth 0 after saturation",
        || format!("post_done={post_done} depth={}", engine.actor_queue_depth()),
    )?;

    let prom_rendered = engine.render_metrics();
    validate_prometheus_roofline_body(
        scenario,
        seed,
        7,
        &prom_rendered,
        EngineKind::Dsv41,
        cap,
        exp_rejected as u64,
        Some(0),
    )?;

    engine.shutdown();
    let shut_err = engine.try_submit(Priority::Interactive, vec![60, 61], sampling);
    check_invariant(
        SUITE,
        scenario,
        seed,
        8,
        engine.is_shutting_down()
            && matches!(shut_err, Err(SubmitError::Shutdown))
            && engine.actor_queue_depth() == 0
            && engine.actor_rejected_total() == exp_rejected as u64,
        "clean shutdown returns SubmitError::Shutdown without leaking permits or mutating rejected_total",
        || format!("is_shut={} err_is_shut={} depth={}", engine.is_shutting_down(), matches!(shut_err, Err(SubmitError::Shutdown)), engine.actor_queue_depth()),
    )?;

    Ok(10)
}

fn run_server_saturation_and_roofline_metrics_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "ti_server_http_503_saturation_and_roofline_metrics";
    let mut rng = SimRng::new(seed ^ 0x5030_0009);
    let mut checks = 0u64;

    let hy4_telem = Hy4PhaseTelemetry {
        prefill_tokens: 512,
        decode_tokens: 64,
        steps: 16,
        gpu_trunk_us: 15_000 + rng.range_usize(1, 5000) as u64,
        cpu_moe_us: 12_000 + rng.range_usize(1, 5000) as u64,
        pcie_dma_us: 2_500 + rng.range_usize(1, 1000) as u64,
        kv_attn_us: 8_000 + rng.range_usize(1, 2000) as u64,
        engram_us: 900,
        dfly2_us: 1_200,
        other_us: 400,
        vcache_hits: 750,
        vcache_misses: 250,
        vram_bytes_moved: 4_000_000_000,
        ddr4_bytes_moved: 400_000_000,
        pcie_bytes_moved: 16_000_000,
    };
    let gate_a = StepGate::new(false);
    let tok_a = Hy4Tokenizer::mock_tokenizer();
    let runner_a = GatedMockRunner {
        inner: MockModelRunner::new(tok_a.vocab_size(), vec![b'h' as i32, b'i' as i32], HY4_EOS_ID),
        gate: Arc::clone(&gate_a),
        kind: EngineKind::Hy4,
        telemetry: PhaseTelemetryData::from_hy4(hy4_telem),
    };
    let eng_a = EngineHandle::try_spawn_with_queue_cap(
        runner_a,
        SchedulerConfig {
            max_slots: 1,
            max_batch_tokens: 64,
            ..SchedulerConfig::default()
        },
        tok_a,
        ServerConfig {
            model_id: "hy4-sat".to_string(),
            max_context: 4096,
            vram_experts_loaded: 128,
            total_vram_bytes: 1024 * 1024,
        },
        4,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 0, "spawn conn-limit engine", e))?;
    let stop_a = Arc::new(AtomicBool::new(false));
    let (addr_a, handle_a) =
        bind_and_run_background_with_limit("127.0.0.1:0", Arc::clone(&eng_a), Arc::clone(&stop_a), 2)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 0, "bind_and_run_background_with_limit(2)", e)
            })?;

    let chat_body = r#"{"model":"hy4-sat","messages":[{"role":"user","content":"Hi"}],"stream":false}"#;
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{chat_body}",
        chat_body.len()
    );
    let req_bytes_a1 = chat_req.as_bytes().to_vec();
    let req_bytes_a2 = chat_req.as_bytes().to_vec();

    let res_a = (|| -> Result<u64, SimFailure> {
        let t1 = thread::spawn(move || http_send_raw(addr_a, &req_bytes_a1, false));
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            gate_a.wait_entered(1),
            "first HTTP client entered gated runner",
            || "timeout waiting for client 1".to_string(),
        )?;
        let t2 = thread::spawn(move || http_send_raw(addr_a, &req_bytes_a2, false));
        let sat_deadline = Instant::now() + Duration::from_secs(2);
        while eng_a.actor_queue_depth() < 2 && Instant::now() < sat_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            eng_a.actor_queue_depth() == 2,
            "two concurrent HTTP connections occupy ConnectionLimiter(2)",
            || format!("depth={}", eng_a.actor_queue_depth()),
        )?;

        let r503 = http_send_raw(addr_a, b"", false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "GET /health under conn saturation", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            r503.starts_with("HTTP/1.1 503 Service Unavailable")
                && r503.contains("max concurrent connections reached"),
            "ConnectionLimiter saturation returns live HTTP 503 Service Unavailable",
            || r503.clone(),
        )?;

        gate_a.release();
        let resp1 = t1
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 3, "join client 1", "panic".to_string()))?
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "client 1 http", e))?;
        let resp2 = t2
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 3, "join client 2", "panic".to_string()))?
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "client 2 http", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            resp1.starts_with("HTTP/1.1 200 OK") && resp2.starts_with("HTTP/1.1 200 OK"),
            "held connections complete with 200 OK after release",
            || format!("r1={resp1} r2={resp2}"),
        )?;

        let rec_deadline = Instant::now() + Duration::from_secs(2);
        let mut recovered = false;
        while Instant::now() < rec_deadline {
            if let Ok(h) = http_send_raw(
                addr_a,
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                false,
            ) {
                if h.starts_with("HTTP/1.1 200 OK") && eng_a.actor_queue_depth() == 0 {
                    recovered = true;
                    break;
                }
            }
            thread::sleep(Duration::from_millis(5));
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            recovered,
            "ConnectionLimiter permits release cleanly and /health returns 200 OK",
            || format!("depth={}", eng_a.actor_queue_depth()),
        )?;

        let met_a = http_send_raw(
            addr_a,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "GET /metrics hy4", e))?;
        let body_a = met_a.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        validate_prometheus_roofline_body(scenario, seed, 5, body_a, EngineKind::Hy4, 4, 0, Some(0))?;
        Ok(6)
    })();
    gate_a.release();
    stop_a.store(true, Ordering::SeqCst);
    let _ = handle_a.join();
    checks += res_a?;

    let dsv_telem = Dsv41PhaseTelemetry {
        prefill_tokens: 1024,
        decode_tokens: 96,
        steps: 24,
        gpu_trunk_us: 22_000 + rng.range_usize(1, 5000) as u64,
        cpu_moe_us: 18_000 + rng.range_usize(1, 5000) as u64,
        pcie_dma_us: 4_000 + rng.range_usize(1, 1000) as u64,
        kv_attn_us: 9_000 + rng.range_usize(1, 2000) as u64,
        engram_us: 1_500,
        spec_draft_us: 2_000,
        spec_verify_us: 3_000,
        other_us: 600,
        vcache_hits: 820,
        vcache_misses: 180,
        vram_bytes_moved: 6_000_000_000,
        ddr4_bytes_moved: 550_000_000,
        pcie_bytes_moved: 24_000_000,
    };
    let gate_b = StepGate::new(false);
    let tok_b = Hy4Tokenizer::mock_tokenizer();
    let runner_b = GatedMockRunner {
        inner: MockModelRunner::new(tok_b.vocab_size(), vec![b'o' as i32, b'k' as i32], HY4_EOS_ID),
        gate: Arc::clone(&gate_b),
        kind: EngineKind::Dsv41,
        telemetry: PhaseTelemetryData::from_dsv41(dsv_telem),
    };
    let eng_b = EngineHandle::try_spawn_with_queue_cap(
        runner_b,
        SchedulerConfig {
            max_slots: 1,
            max_batch_tokens: 64,
            ..SchedulerConfig::default()
        },
        tok_b,
        ServerConfig {
            model_id: "dsv41-sat".to_string(),
            max_context: 4096,
            vram_experts_loaded: 64,
            total_vram_bytes: 2 * 1024 * 1024,
        },
        2,
    )
    .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "spawn queue-limit engine", e))?;
    let stop_b = Arc::new(AtomicBool::new(false));
    let (addr_b, handle_b) =
        bind_and_run_background_with_limit("127.0.0.1:0", Arc::clone(&eng_b), Arc::clone(&stop_b), 8)
            .map_err(|e| {
                SimFailure::new(SUITE, scenario, seed, 6, "bind_and_run_background_with_limit(8)", e)
            })?;

    let oai_body = r#"{"model":"dsv41-sat","messages":[{"role":"user","content":"Hi"}],"stream":false}"#;
    let oai_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{oai_body}",
        oai_body.len()
    );
    let anth_body = r#"{"model":"dsv41-sat","max_tokens":16,"messages":[{"role":"user","content":"Hi"}],"stream":false}"#;
    let anth_req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{anth_body}",
        anth_body.len()
    );
    let b1 = oai_req.as_bytes().to_vec();
    let b2 = oai_req.as_bytes().to_vec();

    let res_b = (|| -> Result<u64, SimFailure> {
        let t1 = thread::spawn(move || http_send_raw(addr_b, &b1, false));
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            gate_b.wait_entered(1),
            "first queue-sat client entered gated runner",
            || "timeout waiting for queue-sat client 1".to_string(),
        )?;
        let t2 = thread::spawn(move || http_send_raw(addr_b, &b2, false));
        let sat_deadline = Instant::now() + Duration::from_secs(2);
        while eng_b.actor_queue_depth() < 2 && Instant::now() < sat_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            eng_b.actor_queue_depth() == 2,
            "two HTTP requests saturate max_queue=2 while ConnectionLimiter(8) stays open",
            || format!("depth={}", eng_b.actor_queue_depth()),
        )?;

        let q503_oai = http_send_raw(addr_b, oai_req.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "OpenAI queue 503", e))?;
        let q503_anth = http_send_raw(addr_b, anth_req.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 8, "Anthropic queue 503", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            8,
            q503_oai.starts_with("HTTP/1.1 503 Service Unavailable")
                && q503_oai.contains("engine queue saturated")
                && q503_anth.starts_with("HTTP/1.1 503 Service Unavailable")
                && q503_anth.contains("engine queue saturated"),
            "both OpenAI and Anthropic endpoints return live HTTP 503 on queue saturation",
            || format!("oai={q503_oai} anth={q503_anth}"),
        )?;

        let met_sat = http_send_raw(
            addr_b,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 9, "GET /metrics while saturated", e))?;
        let body_sat = met_sat.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        check_invariant(
            SUITE,
            scenario,
            seed,
            9,
            met_sat.starts_with("HTTP/1.1 200 OK"),
            "/metrics stays 200 OK during actor queue saturation",
            || met_sat.clone(),
        )?;
        validate_prometheus_roofline_body(
            scenario,
            seed,
            9,
            body_sat,
            EngineKind::Dsv41,
            2,
            2,
            Some(2),
        )?;

        gate_b.release();
        let resp1 = t1
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 10, "join q1", "panic".to_string()))?
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "q1 http", e))?;
        let resp2 = t2
            .join()
            .map_err(|_| SimFailure::new(SUITE, scenario, seed, 10, "join q2", "panic".to_string()))?
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 10, "q2 http", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            10,
            resp1.starts_with("HTTP/1.1 200 OK") && resp2.starts_with("HTTP/1.1 200 OK"),
            "queued HTTP requests finish 200 OK after release",
            || format!("r1={resp1} r2={resp2}"),
        )?;

        let drain_deadline = Instant::now() + Duration::from_secs(2);
        while eng_b.actor_queue_depth() != 0 && Instant::now() < drain_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        let met_post = http_send_raw(
            addr_b,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 11, "GET /metrics post-drain", e))?;
        let body_post = met_post.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        validate_prometheus_roofline_body(
            scenario,
            seed,
            11,
            body_post,
            EngineKind::Dsv41,
            2,
            2,
            Some(0),
        )?;
        Ok(7)
    })();
    gate_b.release();
    stop_b.store(true, Ordering::SeqCst);
    let _ = handle_b.join();
    checks += res_b?;

    let post_stop_err = eng_b.try_submit(
        Priority::Interactive,
        vec![1, 2],
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 4,
            seed,
            stop_tokens: vec![HY4_EOS_ID],
        },
    );
    check_invariant(
        SUITE,
        scenario,
        seed,
        12,
        eng_b.is_shutting_down() && matches!(post_stop_err, Err(SubmitError::Shutdown)),
        "server exit cleanly shuts down EngineHandle so subsequent try_submit yields Shutdown",
        || format!("is_shut={}", eng_b.is_shutting_down()),
    )?;
    checks += 1;

    Ok(checks)
}

fn run_mock_server_e2e_dst(seed: u64) -> Result<u64, SimFailure> {
    let scenario = "mock_ti_server_e2e_http_and_sse";
    let tok = Hy4Tokenizer::mock_tokenizer();
    let reply = vec![
        b'a' as i32,
        HY4_THINK_CLOSE_ID,
        b'4' as i32,
        b'2' as i32,
    ];
    let runner = MockModelRunner::new(tok.vocab_size(), reply, HY4_EOS_ID);
    let engine = EngineHandle::spawn(
        runner,
        SchedulerConfig::default(),
        tok,
        ServerConfig {
            model_id: "hy4-flash".to_string(),
            max_context: 32768,
            vram_experts_loaded: 0,
            total_vram_bytes: 0,
        },
    );
    let stop = Arc::new(AtomicBool::new(false));
    let (addr, handle) =
        bind_and_run_background("127.0.0.1:0", Arc::clone(&engine), Arc::clone(&stop)).map_err(
            |e| SimFailure::new(SUITE, scenario, seed, 0, "bind_and_run_background", e),
        )?;

    let run_checks = || -> Result<u64, SimFailure> {
        let health = http_send_raw(
            addr,
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 1, "GET /health", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            1,
            health.starts_with("HTTP/1.1 200 OK") && health.contains("\"status\":\"ok\""),
            "/health returns 200 ok",
            || health.clone(),
        )?;

        let models = http_send_raw(
            addr,
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 2, "GET /v1/models", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            2,
            models.contains("\"id\":\"hy4-flash\""),
            "/v1/models lists hy4-flash",
            || models.clone(),
        )?;

        let body_sync = r#"{"model":"hy4-flash","messages":[{"role":"system","content":"You are a concise assistant for testing cached prefixes."},{"role":"user","content":"Say 42"}],"stream":false}"#;
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_sync}",
            body_sync.len()
        );
        let r1 = http_send_raw(addr, req1.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 3, "POST chat sync", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            3,
            r1.contains("\"content\":\"42\"") && r1.contains("\"reasoning_content\":\"a\""),
            "OpenAI sync chat returns reasoning and content cleanly",
            || r1.clone(),
        )?;

        let body_stream = r#"{"model":"hy4-flash","messages":[{"role":"system","content":"You are a concise assistant for testing cached prefixes."},{"role":"user","content":"Now 43"}],"stream":true}"#;
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_stream}",
            body_stream.len()
        );
        let r2 = http_send_raw(addr, req2.as_bytes(), true)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 4, "POST chat stream 1-byte", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            4,
            r2.contains("data: [DONE]")
                && r2.contains("\"reasoning_content\":\"a\"")
                && r2.contains("\"content\":\"4\""),
            "OpenAI SSE streaming under 1-byte TCP splits emits reasoning, content, and [DONE]",
            || r2.clone(),
        )?;

        let body_anth = r#"{"model":"hy4-flash","max_tokens":32,"messages":[{"role":"user","content":"Hi"}],"stream":true}"#;
        let req3 = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_anth}",
            body_anth.len()
        );
        let anth = http_send_raw(addr, req3.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 5, "POST /v1/messages", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            5,
            anth.contains("event: message_start")
                && anth.contains("event: content_block_start")
                && anth.contains("event: message_stop"),
            "Anthropic SSE endpoint emits message_start, content_block_start, message_stop",
            || anth.clone(),
        )?;

        let bad_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 7\r\nConnection: close\r\n\r\n{bad!!!";
        let bad_resp = http_send_raw(addr, bad_req.as_bytes(), false)
            .map_err(|e| SimFailure::new(SUITE, scenario, seed, 6, "POST malformed json", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            6,
            bad_resp.starts_with("HTTP/1.1 400"),
            "malformed JSON returns HTTP 400 without crashing server",
            || bad_resp.clone(),
        )?;

        let met = http_send_raw(
            addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            false,
        )
        .map_err(|e| SimFailure::new(SUITE, scenario, seed, 7, "GET /metrics", e))?;
        check_invariant(
            SUITE,
            scenario,
            seed,
            7,
            met.contains("ti_requests_total 3"),
            "/metrics reports exact request count after 3 valid completions",
            || met.clone(),
        )?;
        let met_body = met.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        validate_prometheus_roofline_body(
            scenario,
            seed,
            7,
            met_body,
            EngineKind::Mock,
            engine.actor_queue_capacity(),
            0,
            None,
        )?;

        Ok(9)
    };

    let res = run_checks();
    stop.store(true, Ordering::SeqCst);
    let _ = handle.join();
    res
}

pub fn run(cfg: &SimConfig) -> Result<SimReport, SimFailure> {
    let mut report = SimReport::new(SUITE);

    for (idx, &seed) in cfg.seeds.iter().enumerate() {
        let is_heavy = idx < cfg.heavy_seeds().len();
        let mut checks = 0u64;
        checks += run_sha256_dst(seed)?;
        checks += run_json_and_canonical_fuzz(seed)?;
        checks += run_strata_zstd_gguf_dst(seed, is_heavy)?;
        checks += run_tokenizer_and_chat_parser_dst(seed)?;
        checks += run_dsv41_server_runner_invariants(seed, is_heavy)?;
        checks += run_http_framing_chunk_split_dst(seed)?;
        checks += run_atomic_phase_telemetry_and_prometheus_dst(seed)?;
        if idx < 16 || is_heavy {
            let cap = (idx % 8) + 1;
            checks += run_bounded_actor_burst_dst(seed, cap)?;
        }
        if idx == 0 {
            checks += run_mock_server_e2e_dst(seed)?;
        }
        if is_heavy {
            checks += run_server_saturation_and_roofline_metrics_dst(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
