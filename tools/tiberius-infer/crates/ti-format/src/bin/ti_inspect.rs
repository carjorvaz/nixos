use std::path::PathBuf;
use ti_format::{sha256::format_hex, StrataFile, StrataProfile, STRATA_NUM_SECTIONS};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" {
        eprintln!("Usage: ti-inspect <path.strata> [--verify-sec4]");
        std::process::exit(if args.len() < 2 { 2 } else { 0 });
    }
    let path = PathBuf::from(&args[1]);
    let verify_sec4 = args.iter().any(|a| a == "--verify-sec4");

    let sf = StrataFile::open(&path).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let h = sf.header();
    println!(
        "File: {} ({:.2} GiB / {} bytes)",
        path.display(),
        sf.file_len() as f64 / (1024.0 * 1024.0 * 1024.0),
        sf.file_len()
    );
    println!(
        "Header: .strata v1.{} | profile={:?} | flags={:#x} | sections={}",
        h.format_minor(),
        h.profile,
        h.flags,
        h.num_sections
    );
    println!(
        "Engram shard SHA-256 (hdr[0x190]): {}",
        format_hex(&h.engram_shard_sha256)
    );
    println!("Sections:");
    for i in 0..STRATA_NUM_SECTIONS {
        let s = h.sections[i];
        println!(
            "  [{i}] off={:#012x} len={:>12} flags={:#x} sha256={}",
            s.file_offset,
            s.byte_length,
            s.flags,
            format_hex(&s.sha256)
        );
    }

    if let Ok(s2) = sf.section_slice(2) {
        if s2.len() >= 64 && &s2[0..4] == b"ENGR" {
            let fmt = u32::from_le_bytes([s2[4], s2[5], s2[6], s2[7]]);
            let n_rows = u32::from_le_bytes([s2[8], s2[9], s2[10], s2[11]]);
            let row_bytes = u32::from_le_bytes([s2[12], s2[13], s2[14], s2[15]]);
            let mut sha = [0u8; 32];
            sha.copy_from_slice(&s2[16..48]);
            println!(
                "Section 2 ENGR seed: format_id={fmt}, rows={n_rows}, row_bytes={row_bytes}, shard_sha256={}",
                format_hex(&sha)
            );
        }
    }

    println!(
        "Expert directory: {} entries (vram_load_order: {})",
        sf.experts().len(),
        sf.vram_load_order().len()
    );

    if h.profile == StrataProfile::EngramShard {
        match sf.parse_engram_cfg() {
            Ok(ec) => {
                let total_pages = (sf.file_len() as u64 - h.sections[4].file_offset) / 4096;
                println!(
                    "EngramShard meta: modules={} layers={:?} ngram={} heads/ngram={} cols={} pad_id={} (cid={}) total_rows={:?} mapped_pages={}",
                    ec.n_mod, ec.layers, ec.n_gram, ec.n_head, ec.n_cols, ec.pad_id, ec.pad_cid, ec.total_rows, total_pages
                );
            }
            Err(e) => eprintln!("Warning: could not parse EngramShard manifest: {e}"),
        }
    } else if !sf.manifest_json().is_empty() {
        match sf.parse_hy4_manifest(false) {
            Ok(m) => {
                let c = &m.config;
                let trunk_bytes: u64 = m.trunk_tensors.values().map(|t| t.bytes).sum();
                let swa_layers = c.is_swa.iter().filter(|&&b| b).count();
                let sparse_layers = c.n_layers - swa_layers;
                println!(
                    "Hy4Manifest: layers={} ({} SWA win={}, {} sparse topk={}), hidden={}, vocab={}, experts={}x{} (top_k={})",
                    c.n_layers,
                    swa_layers,
                    c.window,
                    sparse_layers,
                    c.index_topk,
                    c.hidden,
                    c.vocab,
                    c.n_layers.saturating_sub(1),
                    c.n_experts,
                    c.top_k
                );
                println!(
                    "Trunk tensors: {} tensors ({:.2} GiB) | Engram modules: {} layers={:?}",
                    m.trunk_tensors.len(),
                    trunk_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    m.engram.n_mod,
                    m.engram.layers
                );
            }
            Err(e) => eprintln!(
                "Manifest JSON size={} B (non-Hy4 or parse note: {e})",
                sf.manifest_json().len()
            ),
        }
    }

    if verify_sec4 {
        let (digest, ok) = sf.verify_section_sha256(4).unwrap_or_else(|e| {
            eprintln!("error: verify section 4 failed: {e}");
            std::process::exit(1);
        });
        println!(
            "Section 4 SHA-256 verify: {} ({})",
            if ok { "PASS" } else { "MISMATCH" },
            format_hex(&digest)
        );
        if !ok {
            std::process::exit(1);
        }
    }
}
