//! Inspect a (possibly sharded) GGUF v3 model and summarize tensor byte groups.

use std::path::PathBuf;
use ti_format::gguf::GgufModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: ti-gguf-inspect <model-00001-of-0000N.gguf>")?;
    let m = GgufModel::open(&path)?;
    let arch = m.meta("general.architecture").and_then(|v| v.as_str()).unwrap_or("?");
    let name = m.meta("general.name").and_then(|v| v.as_str()).unwrap_or("?");
    println!("model={name} arch={arch} shards={} kvs={} tensors={}", m.shards.len(), m.metadata.len(), m.tensors.len());
    for (i, s) in m.shards.iter().enumerate() {
        println!(
            "  shard[{i}] {} size={:.4} GiB tensors={} data_start={}",
            s.path.display(),
            s.mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0),
            s.tensor_count,
            s.data_start
        );
    }

    let mut embed_out = 0usize;
    let mut trunk = 0usize;
    let mut routed = 0usize;
    let mut engram = 0usize;
    for info in m.tensors.values() {
        if info.name.contains("_exps.") {
            routed += info.nbytes;
        } else if info.name.contains("per_layer_token_embd") {
            engram += info.nbytes;
        } else if info.name.starts_with("token_embd") || info.name.starts_with("output") {
            embed_out += info.nbytes;
        } else {
            trunk += info.nbytes;
        }
    }
    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "groups: embed_output={embed_out} ({:.4} GiB) trunk={trunk} ({:.4} GiB) dense_gpu={} ({:.4} GiB) routed={routed} ({:.4} GiB) engram={engram} ({:.4} GiB)",
        embed_out as f64 / gib,
        trunk as f64 / gib,
        embed_out + trunk,
        (embed_out + trunk) as f64 / gib,
        routed as f64 / gib,
        engram as f64 / gib,
    );
    Ok(())
}
