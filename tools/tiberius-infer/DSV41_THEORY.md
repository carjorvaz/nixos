# `DeepSeek-V4.1-Flash` Theoretical Ceilings & Architecture Inventory (`DSV41_THEORY.md`)

> Follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`ceilings.md`).
> Target quant: [`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (`IQ2_XXS`, commit `65d53bc8be65123e255ff02f3ded958b6dbf54fd`, Oct-27 6-shard `llama.cpp` layout).

---

## 1. Exact Model Geometry (from Shard 1 GGUF v3 Header `[M]`)

- **Architecture (`general.architecture`)**: `deepseek41` (`384x212B` / `763.2B` total parameters incl. `196.6B` Engram + `551.9B` backbone).
- **Layers & Dimensions**:
  - `deepseek41.block_count = 40` MoE transformer layers (`0..39`).
  - `deepseek41.embedding_length = 5120`, `deepseek41.context_length = 1048576` (`YaRN`, `factor = 16.0`, `orig = 65536`, `freq_base = 10000.0`).
  - `deepseek41.hyper_connection.count = 4`, `sinkhorn_iterations = 20`, `eps = 1e-6`.
- **Attention / MLA / Sparse Indexer / KV Compression**:
  - `head_count = 64`, `head_count_kv = 1`, `key_length = 512`, `value_length = 512`, `q_lora_rank = 1280`, `output_lora_rank = 1024`, `output_group_count = 8`, `rope.dimension_count = 64`, `sliding_window = 128`.
  - Sparse indexer: `indexer.head_count = 32`, `key_length = 128`, `top_k = 512`, `candidate_top_k_blocks = 2048`, `candidate_block_size = 8`, `candidate_source_layer = 20`.
  - KV/Indexer layer sharing: `kv_source_layers = [2, 8, 14, 20]`, `indexer.source_layers = [2, 8, 14, 20, 24, 28, 32, 36]`, `compress_ratios` array length `43`.
- **Mixture-of-Experts (`blk.0..39`)**:
  - `expert_count = 384`, `expert_used_count = 6` (`top_k = 6`, `240` routed expert evals/tok), `expert_feed_forward_length = 2304`, `expert_shared_count = 1`, `expert_weights_scale = 1.5`, `expert_weights_norm = true`, `swiglu_clamp_{exp,shexp} = 10.0`.
- **Engram (`per_layer_token_embd.weight`, Shard 6 `IQ4_NL`)**:
  - `ple.layers = [1, 14]` (2 Engram layers × 8 n-gram heads × `embedding_length_per_layer_input = 256`, `ngram_size = 4`, 48 head vocab tables `~16M` rows each).
- **Tokenizer**: GPT-2 BPE (`joyai-llm` pre-tokenizer), `vocab = 129,280`, `merges = 127,741`, `bos = 0`, `eos = 1`, `add_bos = false`.

---

## 2. File & Quantization Inventory (`IQ2_XXS`, `2.0038 bpw` Measured Backbone)

| File | Location on `tiberius` | Payload Bytes | Role |
|---|---|---:|---|
| `...-IQ2_XXS-00001-of-00006.gguf` | `/data/models/dsv41-iq2xxs/` | `5.78 MB` (metadata) | Metadata + tokenizer (`77` KVs, `1,043` total tensors) |
| `...-IQ2_XXS-00002..00005-of-00006.gguf` | `/data/models/dsv41-iq2xxs/` | `138,233,119,168 B` (`128.74 GiB` tensor payload; `128.75 GiB` files) | Dense trunk (`5.7367 GiB`) + 40L routed experts (`123.0029 GiB`) |
| `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | `/optane-pool/models/dsv41-iq2xxs/` | `110,595,290,400 B` (`103.00 GiB` `IQ4_NL`) | `per_layer_token_embd.weight` `dims=(256, 768022850)` (symlinked as shard `00006-of-00006`) |

- **Exact Tensor Byte Breakdown Across All 6 Shards (Measured via GGUF v3 Headers)**:
  - **Embedding + LM Head (`embed_output`)**: `910,151,680 B` = **`0.8476 GiB`** (`token_embd.weight` `Q5_K` `433.98 MiB`, `output.weight` `Q5_K` `433.98 MiB`, `output_norm.weight` `F32` `0.02 MiB`).
  - **Attention + Shared Experts + Indexer + HC + Engram Proj (`trunk_attn_shared`)**: `5,249,577,408 B` = **`4.8890 GiB`** (`F32=531`, `BF16=67`, `Q5_K=244`, `Q8_0=80`; includes `ffn_{gate,up,down}_shexp` `Q5_K` `309.38 MiB` each, `attn_q_b`/`attn_output_b` `1,100 MiB` each, `attn_output_a` `880 MiB`, `attn_q_a` `265.62 MiB`, `engram_kv` `Q5_K` `206.25 MiB`, `ffn_gate_inp` `BF16` `150 MiB`, `hc_{attn,ffn}_fn` `75 MiB` each).
  - **Combined Dense GPU Trunk**: `6,159,729,088 B` = **`5.7367 GiB`** (`5,874.38 MiB`).
  - **Routed Experts (`40 layers × 384 = 15,360` experts, `120` tensors)**: `132,073,390,080 B` = **`123.0029 GiB`** (`125,955.00 MiB`), ranging **`2,835.0–3,746.25 MiB/layer`** (`7,560–9,990 KiB/expert`, mean **`8.200 MiB/expert`**). RCO breakdown (`IQ1_M=60`, `IQ2_XXS=42`, `IQ2_XS=18`):
    - `ffn_down_exps`: `IQ1_M` `25.8398 GiB`, `IQ2_XXS` `8.7012 GiB`, `IQ2_XS` `4.8779 GiB`
    - `ffn_gate_exps`: `IQ1_M` `14.7656 GiB`, `IQ2_XXS` `18.4900 GiB`, `IQ2_XS` `8.5364 GiB`
    - `ffn_up_exps`: `IQ1_M` `14.7656 GiB`, `IQ2_XXS` `18.4900 GiB`, `IQ2_XS` `8.5364 GiB`
  - **Engram Table (Shard 6, `/optane-pool` `fsdax`)**: `110,595,290,400 B` = **`102.9999 GiB`** (`1` tensor, `IQ4_NL`, `4.50 bpw`).

---

## 3. Hardware Fit & Ceiling Arithmetic on `tiberius` (`[D]`)

- **Memory Hierarchy Fit**:
  - Total backbone = **`128.75 GiB`** (`5.7367 GiB` dense GPU trunk + `123.0029 GiB` routed experts, averaging **`8.200 MiB`** per 3-matrix routed expert across `15,360` experts).
  - **GPU VRAM (`22,528 MiB`, `21,504 MiB` cap, `~19.5–20.5 GiB` usable after CUDA context & `--moe-cache-margin-mib 1536`)**: Dense trunk (`5.74 GiB`) + shared KV (`~0.8–1.2 GiB` for `c=36864` thanks to `kv_source_layers=[2,8,14,20]`) + compute buffers (`~1.0–1.5 GiB`) leave **`~12.0–13.5 GiB`** (`~1,460–1,640` routed experts, **`~9.5–10.7%` static slots**) for GPU expert caching (`--moe-cache-mib auto`).
  - **Host DDR4 (`156.86 GiB` physical, `~144 GiB` idle free, `145.0 GiB` watchdog cap)**: With exclusive RAM store (`LLAMA_MOE_ARENA_MIB=auto`, `LLAMA_MOE_ARENA_EXCL=1`), GPU holds dense + `~12.5–13.5 GiB` cached experts while host RAM holds only the remaining **`~109.5–110.5 GiB`** routed experts — fitting **100% in 5-channel DDR4** below the `145.0 GiB` SysRAM cap with zero Optane/NVMe reads for routed experts once warmed!
  - **Optane `/optane-pool` (`fsdax`, `17.53 GB/s` seq, `427.5 ns` 64 B random)**: Holds the `103.00 GiB` `IQ4_NL` Engram shard zero-copy via `mmap` (never pass `-lm none`, which would read `103 GiB` into RAM and OOM). Only `2 layers × 8 heads = 16` Engram lookups/tok (`~16 × 144 B ≈ 2.3 KiB/tok`) touch `/optane-pool` (`< 10 µs/tok`).

- **Single-Stream Decode Bandwidth Ceiling (`c=1`, `240` expert evals/tok)**:
  - Average active routed weight/token = `240 × 8.200 MiB =` **`1,968 MiB/tok`** (`2.06 GB/tok` SI / `1.92 GiB/tok`; `37%` lighter than `Hy4-Flash SQ-128`'s `3.25 GB/tok`, `18%` lighter than `SQ-96`'s `2.50 GB/tok`).
  - With `5`-channel DDR4 `70.70 GB/s` (realistic Cascade Lake `IQ1_M`/`IQ2_XXS`/`IQ2_XS` dequant throughput `~40–48 GB/s`) + `sm_75` GPU cache (`585.8 GB/s`) + PCIe Gen3 x16 upload (`12.26 GB/s`):

| Scenario (`c=1`) | VRAM Hit `h` | CPU+PCIe Miss Bytes / tok | Pure Memory / PCIe Floor | Expected End-to-End Band `[D/E]` |
|---|---:|---:|---|---|
| Cold static placement | `0.40` | `1.24 GB` | `~27 ms` DDR4 @ `46 GB/s` | **`14–20 tok/s`** |
| Warm adaptive + locality (`tandem.cpp` split) | `0.55` | `0.93 GB` | `~20 ms` DDR4 / overlapped PCIe | **`18–26 tok/s`** |
| High locality (`h = 0.70`) | `0.70` | `0.62 GB` | `~13.5 ms` DDR4 | **`24–35 tok/s`** |

- **Long-Context Prefill Ceiling (`sm_75` `106 TFLOPS` FP16->FP32 vs `~110 GiB` CPU/PCIe expert sweep)**:
  - Full prefill batch touches nearly all `15,360` experts across `40` layers (`~110 GiB` non-VRAM experts per pass).
  - At `chunk = 2048..8192` with layer-streamed PCIe (`12.26 GB/s` H2D) overlapped with CPU `AVX-512` (`46 GB/s`): `1` pass across `40` layers costs `~1.8–2.3 s` -> **`~850–1,600 tok/s` prefill ceiling** if overlapped at large chunks (and bounded lower if `chunk < 2048` or compute-bound).
