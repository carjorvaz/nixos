use std::io::{self, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ti_dsv41::suffix::{SuffixDraftConfig, SuffixDrafter, VerifyCostModel};
use ti_format::gguf::{resolve_split_shards, GgufModel, GGUF_MAGIC};
use ti_format::json::parse_json;
use ti_format::sha256::{format_hex, sha256, Sha256};
use ti_format::zstd_dec::{decompress_via_cli, decompress_zstd};
use ti_format::{
    parse_hy4_manifest_json, StrataFile, StrataProfile, STRATA_MAGIC, STRATA_NUM_SECTIONS,
    STRATA_PAGE_SIZE,
};
use ti_sched::{specinfer_verify_step, MockModelRunner, SamplingParams, SchedulerConfig};
use ti_server::dsv41_runner::{Dsv41ModelRunner, Dsv41SpecMode};
use ti_server::http::{
    bind_and_run_background, read_http_request, read_http_request_with_limits, EngineHandle,
    HttpParseError, ServerConfig,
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

    for step in 0..32u64 {
        let kv_len = rng.range_usize(0, 2600);
        let swa = 512usize;
        let ring = 800usize;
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
        if reuse < kv_len {
            check_invariant(
                SUITE,
                scenario,
                seed,
                step + 1,
                reuse % 2 == 0,
                "any rewind prefix reuse must be even to preserve r=2 state",
                || format!("kv_len={kv_len} reuse={reuse}"),
            )?;
        }
    }

    check_invariant(
        SUITE,
        scenario,
        seed,
        40,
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
    let seq: Vec<i32> = (0..20).collect();
    drafter.extend_tokens(&seq);
    drafter.extend_tokens(&seq);
    let plan = drafter.draft(&[1, 2, 3, 4, 5], 6, 5, 0.8, 16);
    let cands = Dsv41ModelRunner::suffix_plan_to_candidates(&plan);
    check_invariant(
        SUITE,
        scenario,
        seed,
        41,
        !cands.is_empty() && cands[0].token_id == 7 && cands[0].q_dist == vec![(7, 1.0)],
        "suffix_plan_to_candidates preserves 1-hot q_dist",
        || format!("cands={cands:?}"),
    )?;

    if run_mc {
        let mut logits = vec![-20.0f32; 16];
        logits[7] = 0.0;
        logits[9] = 0.0;
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 16,
            seed,
            stop_tokens: Vec::new(),
        };
        let mut verify_rng = rng.next_u64() | 1;
        let mut c7 = 0usize;
        let mut c9 = 0usize;
        let trials = 4000usize;
        for _ in 0..trials {
            let (_, tok) = specinfer_verify_step(&logits, &cands[0], &params, &mut verify_rng);
            if tok == 7 {
                c7 += 1;
            } else if tok == 9 {
                c9 += 1;
            }
        }
        check_close_f64(SUITE, scenario, seed, 42, "1-hot suffix SpecInfer p(7)", c7 as f64 / trials as f64, 0.5, 0.035, 0.0)?;
        check_close_f64(SUITE, scenario, seed, 42, "1-hot suffix SpecInfer p(9)", c9 as f64 / trials as f64, 0.5, 0.035, 0.0)?;
    }

    Ok(36)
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
    if split_one_byte {
        for b in req {
            s.write_all(std::slice::from_ref(b))
                .map_err(|e| format!("write 1b: {e}"))?;
        }
    } else {
        s.write_all(req).map_err(|e| format!("write: {e}"))?;
    }
    let mut resp = String::new();
    s.read_to_string(&mut resp)
        .map_err(|e| format!("read: {e}"))?;
    Ok(resp)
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

        Ok(7)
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
        if idx == 0 {
            checks += run_mock_server_e2e_dst(seed)?;
        }
        report.seeds_run += 1;
        report.ticks_total += 64;
        report.checks_passed += checks;
    }

    Ok(report)
}
