use std::path::PathBuf;
use ti_format::gguf::GgufModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dump_tok = args.iter().any(|a| a == "--tokenizer");
    let path = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .ok_or("usage: ti-gguf-inspect <model-00001-of-0000N.gguf> [--tokenizer]")?;
    let m = GgufModel::open(&path)?;
    let arch = m
        .meta("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let name = m
        .meta("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    println!(
        "model={name} arch={arch} shards={} kvs={} tensors={}",
        m.shards.len(),
        m.metadata.len(),
        m.tensors.len()
    );
    if dump_tok {
        println!(
            "tokenizer: model={:?} pre={:?} bos={:?} eos={:?} pad={:?} add_bos={:?} add_eos={:?}",
            m.meta("tokenizer.ggml.model").and_then(|v| v.as_str()),
            m.meta("tokenizer.ggml.pre").and_then(|v| v.as_str()),
            m.meta("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_u32()),
            m.meta("tokenizer.ggml.eos_token_id")
                .and_then(|v| v.as_u32()),
            m.meta("tokenizer.ggml.padding_token_id")
                .and_then(|v| v.as_u32()),
            m.meta("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool()),
            m.meta("tokenizer.ggml.add_eos_token")
                .and_then(|v| v.as_bool()),
        );
        if let Some(toks) = m
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
        {
            let types = m
                .meta("tokenizer.ggml.token_type")
                .and_then(|v| v.as_i32_slice());
            let merges = m
                .meta("tokenizer.ggml.merges")
                .and_then(|v| v.as_str_slice());
            println!(
                "vocab_len={} merges_len={}",
                toks.len(),
                merges.map_or(0, |x| x.len())
            );
            for (id, t) in toks.iter().enumerate() {
                let tt = types.and_then(|a| a.get(id).copied()).unwrap_or(1);
                if tt == 3
                    || tt == 4
                    || id <= 5
                    || t.contains("think")
                    || t.contains("User")
                    || t.contains("Assistant")
                    || t.contains("DSML")
                {
                    if !t.starts_with("<|place_holder_") {
                        println!("  tok[{id}] type={tt} = {t:?}");
                    }
                }
            }
        }
        if let Some(ct) = m.meta("tokenizer.chat_template").and_then(|v| v.as_str()) {
            println!("=== chat_template ({} bytes) ===", ct.len());
            for line in ct.lines() {
                if line.contains("<｜")
                    || line.contains("think")
                    || line.contains("DSML")
                    || line.contains("Reasoning Effort")
                {
                    println!("  {line}");
                }
            }
        }
        return Ok(());
    }
    for (i, s) in m.shards.iter().enumerate() {
        println!(
            "  shard[{i}] {} size={:.4} GiB tensors={} data_start={}",
            s.path.display(),
            s.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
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
