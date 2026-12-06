use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::quants::f16_to_f32;

pub const DFLASH2_MAGIC: &[u8; 4] = b"DF2P";
pub const DFLASH2_VERSION: u32 = 1;
pub const DFLASH2_BLOCK_ROWS: usize = 8;
pub const DFLASH2_MAX_DRAFTS: usize = DFLASH2_BLOCK_ROWS - 1;
pub const DFLASH2_RING_WINDOW: usize = 2048;
pub const DFLASH2_RING_SLOTS: usize = 2064;
pub const DFLASH2_LOG_CHUNK: usize = 256;
pub const DFLASH2_DEFAULT_STASH_BYTES: usize = 256 * 1024 * 1024;
pub const DFLASH2_MIN_STASH_LEN: usize = 128;
pub const DFLASH2_CTX_VOCAB_EXTRA: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dflash2Dtype {
    F32,
    Bf16,
    Q8_0,
    Q4_0,
}

impl Dflash2Dtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "q8_0" => Some(Self::Q8_0),
            "q4_0" => Some(Self::Q4_0),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize, String> {
        match self {
            Self::F32 => cols
                .checked_mul(4)
                .ok_or_else(|| format!("f32 row_bytes overflow for cols={cols}")),
            Self::Bf16 => cols
                .checked_mul(2)
                .ok_or_else(|| format!("bf16 row_bytes overflow for cols={cols}")),
            Self::Q8_0 => {
                if cols == 0 || cols % 32 != 0 {
                    return Err(format!("q8_0 cols={cols} must be a non-zero multiple of 32"));
                }
                (cols / 32)
                    .checked_mul(34)
                    .ok_or_else(|| format!("q8_0 row_bytes overflow for cols={cols}"))
            }
            Self::Q4_0 => {
                if cols == 0 || cols % 32 != 0 {
                    return Err(format!("q4_0 cols={cols} must be a non-zero multiple of 32"));
                }
                (cols / 32)
                    .checked_mul(18)
                    .ok_or_else(|| format!("q4_0 row_bytes overflow for cols={cols}"))
            }
        }
    }

    pub fn expected_bytes(self, rows: usize, cols: usize) -> Result<usize, String> {
        let rb = self.row_bytes(cols)?;
        rows.checked_mul(rb)
            .ok_or_else(|| format!("tensor size overflow rows={rows} cols={cols}"))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dflash2Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub window: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub block: usize,
    pub conv_group: usize,
    pub conv_kernel: usize,
    pub mask_token: i32,
    pub rank: usize,
    pub top_k: usize,
    pub taps: Vec<usize>,
    pub vocab: usize,
    pub causal: bool,
    pub source: Option<String>,
}

impl Default for Dflash2Config {
    fn default() -> Self {
        Self {
            hidden: 2560,
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 7680,
            window: DFLASH2_RING_WINDOW,
            rope_theta: 10000.0,
            eps: 1e-6,
            block: DFLASH2_BLOCK_ROWS,
            conv_group: 16,
            conv_kernel: 2,
            mask_token: 248077,
            rank: 256,
            top_k: 16,
            taps: vec![5, 15, 25, 35, 45],
            vocab: 248320,
            causal: false,
            source: None,
        }
    }
}

impl Dflash2Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.hidden % 32 != 0 {
            return Err(format!("dflash2: invalid hidden={}", self.hidden));
        }
        if self.layers == 0 || self.layers > 8 {
            return Err(format!("dflash2: invalid layers={}", self.layers));
        }
        if self.heads == 0 || self.kv_heads == 0 || self.heads % self.kv_heads != 0 {
            return Err(format!(
                "dflash2: invalid heads={} kv_heads={}",
                self.heads, self.kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 {
            return Err(format!("dflash2: invalid head_dim={}", self.head_dim));
        }
        if self.inter == 0 || self.inter % 32 != 0 {
            return Err(format!("dflash2: invalid inter={}", self.inter));
        }
        if self.window == 0 || self.window + 16 > DFLASH2_RING_SLOTS {
            return Err(format!("dflash2: invalid window={}", self.window));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("dflash2: invalid rope_theta={}", self.rope_theta));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(format!("dflash2: invalid eps={}", self.eps));
        }
        if self.block < 2 || self.block > DFLASH2_BLOCK_ROWS {
            return Err(format!("dflash2: invalid block={}", self.block));
        }
        if self.conv_group == 0 || self.hidden % self.conv_group != 0 {
            return Err(format!(
                "dflash2: invalid conv_group={} for hidden={}",
                self.conv_group, self.hidden
            ));
        }
        if self.conv_kernel == 0 || self.conv_kernel > 8 {
            return Err(format!("dflash2: invalid conv_kernel={}", self.conv_kernel));
        }
        if self.rank == 0 || self.rank % 32 != 0 {
            return Err(format!("dflash2: invalid rank={}", self.rank));
        }
        if self.top_k == 0 {
            return Err("dflash2: top_k must be > 0".to_string());
        }
        if self.taps.is_empty() {
            return Err("dflash2: taps must be non-empty".to_string());
        }
        if self.vocab == 0 {
            return Err("dflash2: vocab must be > 0".to_string());
        }
        if self.mask_token < 0 || (self.mask_token as usize) >= self.vocab {
            return Err(format!(
                "dflash2: mask_token={} out of vocab={}",
                self.mask_token, self.vocab
            ));
        }
        Ok(())
    }

    pub fn is_qfn_flash_next(&self) -> bool {
        self.hidden == 2560
            && self.layers == 5
            && self.heads == 32
            && self.kv_heads == 8
            && self.head_dim == 128
            && self.inter == 7680
            && self.window == 2048
            && self.conv_group == 16
            && self.conv_kernel == 2
            && self.rank == 256
            && self.top_k == 16
            && self.taps == [5, 15, 25, 35, 45]
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group
    }

    pub fn conv_proj_rows(&self) -> usize {
        2 * self.conv_kernel * self.conv_groups()
    }

    pub fn tap_dim(&self) -> usize {
        self.taps.len() * self.hidden
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2TensorMeta {
    pub name: String,
    pub dtype: Dflash2Dtype,
    pub rows: usize,
    pub cols: usize,
    pub offset: u64,
    pub bytes: usize,
    pub tiled_on_gpu: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dflash2TensorRef {
    pub dtype: Dflash2Dtype,
    pub rows: usize,
    pub cols: usize,
    pub offset: u64,
    pub bytes: usize,
    pub tiled_on_gpu: bool,
}

impl From<&Dflash2TensorMeta> for Dflash2TensorRef {
    fn from(m: &Dflash2TensorMeta) -> Self {
        Self {
            dtype: m.dtype,
            rows: m.rows,
            cols: m.cols,
            offset: m.offset,
            bytes: m.bytes,
            tiled_on_gpu: m.tiled_on_gpu,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dflash2LayerGpuDesc {
    pub q_proj: Dflash2TensorRef,
    pub k_proj: Dflash2TensorRef,
    pub v_proj: Dflash2TensorRef,
    pub o_proj: Dflash2TensorRef,
    pub q_norm: Dflash2TensorRef,
    pub k_norm: Dflash2TensorRef,
    pub gate_proj: Dflash2TensorRef,
    pub up_proj: Dflash2TensorRef,
    pub down_proj: Dflash2TensorRef,
    pub attn_conv_proj: Dflash2TensorRef,
    pub attn_conv_base: Dflash2TensorRef,
    pub mlp_conv_proj: Dflash2TensorRef,
    pub mlp_conv_base: Dflash2TensorRef,
    pub input_ln: Dflash2TensorRef,
    pub post_attn_ln: Dflash2TensorRef,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2GpuLayout {
    pub blob_bytes: u64,
    pub ring_kv_bytes: u64,
    pub matrix_dtype: Dflash2Dtype,
    pub codebook_dtype: Dflash2Dtype,
    pub fc: Dflash2TensorRef,
    pub hidden_norm: Dflash2TensorRef,
    pub norm: Dflash2TensorRef,
    pub layers: Vec<Dflash2LayerGpuDesc>,
    pub sel_hidden_proj: Dflash2TensorRef,
    pub sel_pred_cb: Dflash2TensorRef,
    pub sel_succ_cb: Dflash2TensorRef,
}

impl Dflash2GpuLayout {
    pub fn estimated_vram_bytes(&self) -> u64 {
        self.blob_bytes + self.ring_kv_bytes + (32u64 << 20)
    }
}

#[derive(Clone, Debug)]
pub struct Dflash2PackHeader {
    pub cfg: Dflash2Config,
    pub tensors: Vec<Dflash2TensorMeta>,
    pub layout: Dflash2GpuLayout,
    pub data_offset: u64,
    pub min_file_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Dflash2Pack {
    pub header: Dflash2PackHeader,
    pub blob: Vec<u8>,
    index: BTreeMap<String, usize>,
}

fn require_tensor<'a>(
    map: &BTreeMap<&str, &'a Dflash2TensorMeta>,
    name: &str,
    want_rows: usize,
    want_cols: usize,
    allowed_dtypes: &[Dflash2Dtype],
) -> Result<Dflash2TensorRef, String> {
    let meta = map
        .get(name)
        .copied()
        .ok_or_else(|| format!("dflash2: missing required tensor {name}"))?;
    if meta.rows != want_rows || meta.cols != want_cols {
        return Err(format!(
            "dflash2: tensor {name} shape [{}, {}] != expected [{want_rows}, {want_cols}]",
            meta.rows, meta.cols
        ));
    }
    if !allowed_dtypes.contains(&meta.dtype) {
        return Err(format!(
            "dflash2: tensor {name} has unsupported dtype {}",
            meta.dtype.as_str()
        ));
    }
    Ok(Dflash2TensorRef::from(meta))
}

pub fn parse_df2p_header(bytes: &[u8]) -> Result<Dflash2PackHeader, String> {
    if bytes.len() < 12 {
        return Err(format!(
            "dflash2: pack too short ({} bytes < 12)",
            bytes.len()
        ));
    }
    if &bytes[0..4] != DFLASH2_MAGIC {
        return Err("dflash2: invalid magic (expected DF2P)".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != DFLASH2_VERSION {
        return Err(format!("dflash2: unsupported DF2P version {version}"));
    }
    let index_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let data_offset = 12usize
        .checked_add(index_len)
        .ok_or_else(|| "dflash2: index_len overflow".to_string())?;
    if bytes.len() < data_offset {
        return Err(format!(
            "dflash2: truncated index ({} < {data_offset})",
            bytes.len()
        ));
    }
    let idx_str = std::str::from_utf8(&bytes[12..data_offset])
        .map_err(|e| format!("dflash2: non-utf8 index: {e}"))?;

    let mut cfg = Dflash2Config::default();
    let mut tensors: Vec<Dflash2TensorMeta> = Vec::new();
    let mut blob_bytes = 0u64;
    let mut saw_end = false;

    for raw_line in idx_str.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "end" {
            saw_end = true;
            break;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "cfg" => {
                let key = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: malformed cfg line: {line}"))?;
                let val = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing cfg value for {key}"))?;
                let parse_usize = |k: &str, v: &str| {
                    v.parse::<usize>()
                        .map_err(|e| format!("dflash2: invalid cfg {k}={v:?}: {e}"))
                };
                match key {
                    "hidden" => cfg.hidden = parse_usize(key, val)?,
                    "layers" => cfg.layers = parse_usize(key, val)?,
                    "heads" => cfg.heads = parse_usize(key, val)?,
                    "kv_heads" => cfg.kv_heads = parse_usize(key, val)?,
                    "head_dim" => cfg.head_dim = parse_usize(key, val)?,
                    "inter" => cfg.inter = parse_usize(key, val)?,
                    "window" => cfg.window = parse_usize(key, val)?,
                    "rope_theta" => {
                        cfg.rope_theta = val
                            .parse::<f64>()
                            .map_err(|e| format!("dflash2: invalid rope_theta={val:?}: {e}"))?;
                    }
                    "eps" => {
                        cfg.eps = val
                            .parse::<f64>()
                            .map_err(|e| format!("dflash2: invalid eps={val:?}: {e}"))?;
                    }
                    "block" => cfg.block = parse_usize(key, val)?,
                    "conv_group" => cfg.conv_group = parse_usize(key, val)?,
                    "conv_kernel" => cfg.conv_kernel = parse_usize(key, val)?,
                    "mask_token" => {
                        cfg.mask_token = val
                            .parse::<i32>()
                            .map_err(|e| format!("dflash2: invalid mask_token={val:?}: {e}"))?;
                    }
                    "rank" => cfg.rank = parse_usize(key, val)?,
                    "top_k" => cfg.top_k = parse_usize(key, val)?,
                    "vocab" => cfg.vocab = parse_usize(key, val)?,
                    "causal" => {
                        cfg.causal = match val {
                            "0" | "false" | "False" => false,
                            "1" | "true" | "True" => true,
                            _ => {
                                return Err(format!("dflash2: invalid cfg causal={val:?}"));
                            }
                        };
                    }
                    "taps" => {
                        cfg.taps.clear();
                        for tok in val.split(',') {
                            if !tok.is_empty() {
                                cfg.taps.push(parse_usize("taps", tok)?);
                            }
                        }
                    }
                    "source" => cfg.source = Some(val.to_string()),
                    _ => {}
                }
            }
            "t" => {
                let name = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing tensor name: {line}"))?;
                let dt_s = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing dtype for {name}"))?;
                let dtype = Dflash2Dtype::parse(dt_s)
                    .ok_or_else(|| format!("dflash2: unknown dtype {dt_s:?} for {name}"))?;
                let rows: usize = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing rows for {name}"))?
                    .parse()
                    .map_err(|e| format!("dflash2: bad rows for {name}: {e}"))?;
                let cols: usize = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing cols for {name}"))?
                    .parse()
                    .map_err(|e| format!("dflash2: bad cols for {name}: {e}"))?;
                let offset: u64 = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing offset for {name}"))?
                    .parse()
                    .map_err(|e| format!("dflash2: bad offset for {name}: {e}"))?;
                let nbytes: usize = parts
                    .next()
                    .ok_or_else(|| format!("dflash2: missing bytes for {name}"))?
                    .parse()
                    .map_err(|e| format!("dflash2: bad bytes for {name}: {e}"))?;
                let expect = dtype.expected_bytes(rows, cols)?;
                if nbytes != expect {
                    return Err(format!(
                        "dflash2: tensor {name} bytes={nbytes} != expected {expect} for {} [{rows}, {cols}]",
                        dtype.as_str()
                    ));
                }
                let end_off = offset
                    .checked_add(nbytes as u64)
                    .ok_or_else(|| format!("dflash2: offset overflow for {name}"))?;
                blob_bytes = blob_bytes.max(end_off);
                let is_cb = name.contains("_codebook");
                let tiled_on_gpu =
                    matches!(dtype, Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0) && !is_cb;
                tensors.push(Dflash2TensorMeta {
                    name: name.to_string(),
                    dtype,
                    rows,
                    cols,
                    offset,
                    bytes: nbytes,
                    tiled_on_gpu,
                });
            }
            _ => {}
        }
    }

    if !saw_end {
        return Err("dflash2: pack index missing terminal 'end' marker".to_string());
    }
    cfg.validate()?;
    if tensors.is_empty() {
        return Err("dflash2: pack contains zero tensors".to_string());
    }

    let mut tmap: BTreeMap<&str, &Dflash2TensorMeta> = BTreeMap::new();
    for t in &tensors {
        if tmap.insert(t.name.as_str(), t).is_some() {
            return Err(format!("dflash2: duplicate tensor entry {}", t.name));
        }
    }

    let mat_dtypes = [Dflash2Dtype::Q4_0, Dflash2Dtype::Q8_0, Dflash2Dtype::F32];
    let vec_dtypes = [Dflash2Dtype::F32];
    let cb_dtypes = [
        Dflash2Dtype::Q4_0,
        Dflash2Dtype::Q8_0,
        Dflash2Dtype::Bf16,
        Dflash2Dtype::F32,
    ];

    let n = cfg.hidden;
    let q_dim = cfg.heads * cfg.head_dim;
    let kv_dim = cfg.kv_heads * cfg.head_dim;
    let conv_proj_r = cfg.conv_proj_rows();
    let conv_base_r = 2 * cfg.conv_kernel;

    let fc = require_tensor(&tmap, "fc.weight", n, cfg.tap_dim(), &mat_dtypes)?;
    let hidden_norm = require_tensor(&tmap, "hidden_norm.weight", n, 1, &vec_dtypes)?;
    let norm = require_tensor(&tmap, "norm.weight", n, 1, &vec_dtypes)?;

    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("layers.{l}.");
        let q_proj = require_tensor(&tmap, &format!("{p}self_attn.q_proj.weight"), q_dim, n, &mat_dtypes)?;
        let k_proj = require_tensor(&tmap, &format!("{p}self_attn.k_proj.weight"), kv_dim, n, &mat_dtypes)?;
        let v_proj = require_tensor(&tmap, &format!("{p}self_attn.v_proj.weight"), kv_dim, n, &mat_dtypes)?;
        let o_proj = require_tensor(&tmap, &format!("{p}self_attn.o_proj.weight"), n, q_dim, &mat_dtypes)?;
        let q_norm = require_tensor(&tmap, &format!("{p}self_attn.q_norm.weight"), cfg.head_dim, 1, &vec_dtypes)?;
        let k_norm = require_tensor(&tmap, &format!("{p}self_attn.k_norm.weight"), cfg.head_dim, 1, &vec_dtypes)?;
        let gate_proj = require_tensor(&tmap, &format!("{p}mlp.gate_proj.weight"), cfg.inter, n, &mat_dtypes)?;
        let up_proj = require_tensor(&tmap, &format!("{p}mlp.up_proj.weight"), cfg.inter, n, &mat_dtypes)?;
        let down_proj = require_tensor(&tmap, &format!("{p}mlp.down_proj.weight"), n, cfg.inter, &mat_dtypes)?;
        let attn_conv_proj = require_tensor(
            &tmap,
            &format!("{p}attention_conv.kernel_projection.weight"),
            conv_proj_r,
            n,
            &mat_dtypes,
        )?;
        let attn_conv_base = require_tensor(
            &tmap,
            &format!("{p}attention_conv.base_kernel"),
            conv_base_r,
            n,
            &vec_dtypes,
        )?;
        let mlp_conv_proj = require_tensor(
            &tmap,
            &format!("{p}mlp_conv.kernel_projection.weight"),
            conv_proj_r,
            n,
            &mat_dtypes,
        )?;
        let mlp_conv_base = require_tensor(
            &tmap,
            &format!("{p}mlp_conv.base_kernel"),
            conv_base_r,
            n,
            &vec_dtypes,
        )?;
        let input_ln = require_tensor(&tmap, &format!("{p}input_layernorm.weight"), n, 1, &vec_dtypes)?;
        let post_attn_ln = require_tensor(
            &tmap,
            &format!("{p}post_attention_layernorm.weight"),
            n,
            1,
            &vec_dtypes,
        )?;
        layers.push(Dflash2LayerGpuDesc {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            up_proj,
            down_proj,
            attn_conv_proj,
            attn_conv_base,
            mlp_conv_proj,
            mlp_conv_base,
            input_ln,
            post_attn_ln,
        });
    }

    let sel_hidden_proj = require_tensor(
        &tmap,
        "candidate_selector.hidden_projection.weight",
        cfg.rank,
        n,
        &mat_dtypes,
    )?;
    let sel_pred_cb = require_tensor(
        &tmap,
        "candidate_selector.predecessor_codebook",
        cfg.vocab,
        cfg.rank,
        &cb_dtypes,
    )?;
    let sel_succ_cb = require_tensor(
        &tmap,
        "candidate_selector.successor_codebook",
        cfg.vocab,
        cfg.rank,
        &cb_dtypes,
    )?;

    let ring_kv_bytes = (cfg.layers as u64)
        * 2
        * (DFLASH2_RING_SLOTS as u64)
        * (cfg.kv_heads as u64)
        * (cfg.head_dim as u64)
        * 4;
    let layout = Dflash2GpuLayout {
        blob_bytes,
        ring_kv_bytes,
        matrix_dtype: fc.dtype,
        codebook_dtype: sel_pred_cb.dtype,
        fc,
        hidden_norm,
        norm,
        layers,
        sel_hidden_proj,
        sel_pred_cb,
        sel_succ_cb,
    };

    let data_offset_u64 = data_offset as u64;
    let min_file_bytes = data_offset_u64
        .checked_add(blob_bytes)
        .ok_or_else(|| "dflash2: file size overflow".to_string())?;

    Ok(Dflash2PackHeader {
        cfg,
        tensors,
        layout,
        data_offset: data_offset_u64,
        min_file_bytes,
    })
}

impl Dflash2PackHeader {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path)
            .map_err(|e| format!("dflash2: failed to open {}: {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("dflash2: failed to stat {}: {e}", path.display()))?
            .len();
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("dflash2: failed reading header {}: {e}", path.display()))?;
        if &hdr[0..4] != DFLASH2_MAGIC {
            return Err(format!("dflash2: {} is not a DF2P pack", path.display()));
        }
        let index_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        if index_len > (16 << 20) {
            return Err(format!("dflash2: unreasonable index_len={index_len}"));
        }
        let mut buf = vec![0u8; 12 + index_len];
        buf[..12].copy_from_slice(&hdr);
        f.read_exact(&mut buf[12..])
            .map_err(|e| format!("dflash2: failed reading index {}: {e}", path.display()))?;
        let parsed = parse_df2p_header(&buf)?;
        if file_len < parsed.min_file_bytes {
            return Err(format!(
                "dflash2: {} truncated ({file_len} < {})",
                path.display(),
                parsed.min_file_bytes
            ));
        }
        Ok(parsed)
    }
}

impl Dflash2Pack {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let header = parse_df2p_header(bytes)?;
        if (bytes.len() as u64) < header.min_file_bytes {
            return Err(format!(
                "dflash2: pack buffer truncated ({} < {})",
                bytes.len(),
                header.min_file_bytes
            ));
        }
        let start = header.data_offset as usize;
        let end = header.min_file_bytes as usize;
        let blob = bytes[start..end].to_vec();
        let mut index = BTreeMap::new();
        for (i, t) in header.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            header,
            blob,
            index,
        })
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let header = Dflash2PackHeader::load_file(path)?;
        let mut f = File::open(path)
            .map_err(|e| format!("dflash2: failed to open {}: {e}", path.display()))?;
        f.seek(SeekFrom::Start(header.data_offset))
            .map_err(|e| format!("dflash2: seek failed on {}: {e}", path.display()))?;
        let blob_len = header.layout.blob_bytes as usize;
        let mut blob = vec![0u8; blob_len];
        f.read_exact(&mut blob)
            .map_err(|e| format!("dflash2: read payload failed on {}: {e}", path.display()))?;
        let mut index = BTreeMap::new();
        for (i, t) in header.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            header,
            blob,
            index,
        })
    }

    #[inline]
    pub fn cfg(&self) -> &Dflash2Config {
        &self.header.cfg
    }

    #[inline]
    pub fn layout(&self) -> &Dflash2GpuLayout {
        &self.header.layout
    }

    #[inline]
    pub fn slice_ref(&self, r: Dflash2TensorRef) -> &[u8] {
        let off = r.offset as usize;
        &self.blob[off..off + r.bytes]
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&Dflash2TensorMeta, &[u8]), String> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| format!("dflash2: unknown tensor {name}"))?;
        let meta = &self.header.tensors[idx];
        let off = meta.offset as usize;
        Ok((meta, &self.blob[off..off + meta.bytes]))
    }
}

pub fn encode_df2p_pack(
    cfg: &Dflash2Config,
    tensors: &[(&str, Dflash2Dtype, usize, usize, &[u8])],
) -> Result<Vec<u8>, String> {
    cfg.validate()?;
    let mut lines: Vec<String> = Vec::with_capacity(tensors.len() + 20);
    lines.push(format!("cfg hidden {}", cfg.hidden));
    lines.push(format!("cfg layers {}", cfg.layers));
    lines.push(format!("cfg heads {}", cfg.heads));
    lines.push(format!("cfg kv_heads {}", cfg.kv_heads));
    lines.push(format!("cfg head_dim {}", cfg.head_dim));
    lines.push(format!("cfg inter {}", cfg.inter));
    lines.push(format!("cfg window {}", cfg.window));
    lines.push(format!("cfg rope_theta {}", cfg.rope_theta));
    lines.push(format!("cfg eps {}", cfg.eps));
    lines.push(format!("cfg block {}", cfg.block));
    lines.push(format!("cfg conv_group {}", cfg.conv_group));
    lines.push(format!("cfg conv_kernel {}", cfg.conv_kernel));
    lines.push(format!("cfg mask_token {}", cfg.mask_token));
    lines.push(format!("cfg rank {}", cfg.rank));
    lines.push(format!("cfg top_k {}", cfg.top_k));
    let taps_s = cfg
        .taps
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");
    lines.push(format!("cfg taps {taps_s}"));
    lines.push(format!("cfg vocab {}", cfg.vocab));
    if cfg.causal {
        lines.push("cfg causal 1".to_string());
    }
    if let Some(src) = &cfg.source {
        lines.push(format!("cfg source {src}"));
    }

    let mut offsets: Vec<usize> = Vec::with_capacity(tensors.len());
    let mut cur_off = 0usize;
    for &(name, dtype, rows, cols, data) in tensors {
        let expect = dtype.expected_bytes(rows, cols)?;
        if data.len() != expect {
            return Err(format!(
                "dflash2: encode tensor {name} len={} != expected {expect}",
                data.len()
            ));
        }
        cur_off = (cur_off + 255) & !255;
        offsets.push(cur_off);
        lines.push(format!(
            "t {name} {} {rows} {cols} {cur_off} {}",
            dtype.as_str(),
            data.len()
        ));
        cur_off += data.len();
    }
    lines.push("end".to_string());

    let mut idx_bytes = (lines.join("\n") + "\n").into_bytes();
    let pad = (4096 - ((12 + idx_bytes.len()) % 4096)) % 4096;
    idx_bytes.resize(idx_bytes.len() + pad, b' ');

    let data_base = 12 + idx_bytes.len();
    let mut out = vec![0u8; data_base + cur_off];
    out[0..4].copy_from_slice(DFLASH2_MAGIC);
    out[4..8].copy_from_slice(&DFLASH2_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&(idx_bytes.len() as u32).to_le_bytes());
    out[12..data_base].copy_from_slice(&idx_bytes);
    for (i, &(_, _, _, _, data)) in tensors.iter().enumerate() {
        let off = data_base + offsets[i];
        out[off..off + data.len()].copy_from_slice(data);
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2DraftVocab {
    pub ids: Vec<i32>,
}

impl Dflash2DraftVocab {
    pub fn from_bytes(bytes: &[u8], vocab_size: usize) -> Result<Self, String> {
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return Err(format!(
                "dflash2: draft_vocab byte length {} must be a non-zero multiple of 4",
                bytes.len()
            ));
        }
        let n = bytes.len() / 4;
        let mut ids = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(4) {
            let id = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if id < 0 || (id as usize) >= vocab_size {
                return Err(format!(
                    "dflash2: draft_vocab id {id} out of range 0..{vocab_size}"
                ));
            }
            ids.push(id);
        }
        Ok(Self { ids })
    }

    pub fn load_file(path: &Path, vocab_size: usize) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("dflash2: failed reading {}: {e}", path.display()))?;
        Self::from_bytes(&bytes, vocab_size)
    }

    pub fn discover_for_pack(pack_path: &Path, vocab_size: usize) -> Result<Option<(PathBuf, Self)>, String> {
        let Some(dir) = pack_path.parent() else {
            return Ok(None);
        };
        let candidate = dir.join("draft_vocab.bin");
        if !candidate.is_file() {
            return Ok(None);
        }
        let vocab = Self::load_file(&candidate, vocab_size)?;
        Ok(Some((candidate, vocab)))
    }
}

#[derive(Clone, Debug)]
pub struct Dflash2LogChunk {
    pub hidden: usize,
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub ok: Vec<u8>,
}

impl Dflash2LogChunk {
    fn new(hidden: usize) -> Self {
        let nb = hidden / 32;
        Self {
            hidden,
            q: vec![0i8; DFLASH2_LOG_CHUNK * hidden],
            d: vec![0.0f32; DFLASH2_LOG_CHUNK * nb],
            ok: vec![0u8; DFLASH2_LOG_CHUNK],
        }
    }

    fn bytes(&self) -> usize {
        self.q.len() + self.d.len() * 4 + self.ok.len()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Dflash2Lineage {
    pub hist: Vec<i32>,
    pub chunks: Vec<Option<Arc<Dflash2LogChunk>>>,
}

impl Dflash2Lineage {
    pub fn logged(&self, pos: i64) -> bool {
        if pos < 0 {
            return false;
        }
        let c = (pos as usize) / DFLASH2_LOG_CHUNK;
        let r = (pos as usize) % DFLASH2_LOG_CHUNK;
        self.chunks
            .get(c)
            .and_then(|o| o.as_ref())
            .map(|ch| ch.ok[r] != 0)
            .unwrap_or(false)
    }

    pub fn bytes(&self) -> usize {
        let mut b = self.hist.capacity() * 4;
        for ch in self.chunks.iter().flatten() {
            b += ch.bytes();
        }
        b
    }

    fn writable(&mut self, chunk: usize, hidden: usize) -> &mut Dflash2LogChunk {
        if self.chunks.len() <= chunk {
            self.chunks.resize_with(chunk + 1, || None);
        }
        if self.chunks[chunk].is_none() {
            self.chunks[chunk] = Some(Arc::new(Dflash2LogChunk::new(hidden)));
        }
        Arc::make_mut(self.chunks[chunk].as_mut().unwrap())
    }

    pub fn truncate(&mut self, keep: i64, hidden: usize) {
        let keep = keep.max(0) as usize;
        let c0 = keep / DFLASH2_LOG_CHUNK;
        let rem = keep % DFLASH2_LOG_CHUNK;
        if self.chunks.len() > c0 + 1 {
            self.chunks.truncate(c0 + 1);
        }
        if c0 < self.chunks.len() && self.chunks[c0].is_some() {
            if rem == 0 {
                self.chunks[c0] = None;
            } else {
                let ch = self.writable(c0, hidden);
                for slot in &mut ch.ok[rem..DFLASH2_LOG_CHUNK] {
                    *slot = 0;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dflash2RingStats {
    pub requests: u64,
    pub stash_stores: u64,
    pub stash_hits: u64,
    pub stash_evicts: u64,
    pub cold_starts: u64,
    pub rebuilt_rows: u64,
    pub missing_rows: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2ResumePlan {
    pub lcp: usize,
    pub epoch: i32,
    pub cold: bool,
    pub swapped: bool,
    pub rebuild_positions: Vec<i32>,
    pub missing_count: usize,
}

#[derive(Clone, Debug)]
pub struct Dflash2RingCheckpoint {
    pub cur: Dflash2Lineage,
    pub slot_pos: Vec<i64>,
    pub epoch: i32,
    pub ring_hi: i64,
    pub have_ctx: i64,
}

#[derive(Clone, Debug)]
pub struct Dflash2RingLog {
    hidden: usize,
    window: usize,
    stash_budget: usize,
    cur: Dflash2Lineage,
    stash: VecDeque<Dflash2Lineage>,
    slot_pos: Vec<i64>,
    epoch: i32,
    ring_hi: i64,
    have_ctx: i64,
    stats: Dflash2RingStats,
}

impl Dflash2RingLog {
    pub fn new(hidden: usize, window: usize, stash_budget: usize) -> Self {
        assert!(hidden > 0 && hidden % 32 == 0);
        assert!(window > 0 && window + 16 <= DFLASH2_RING_SLOTS);
        Self {
            hidden,
            window,
            stash_budget,
            cur: Dflash2Lineage::default(),
            stash: VecDeque::new(),
            slot_pos: vec![-1i64; DFLASH2_RING_SLOTS],
            epoch: 1,
            ring_hi: 0,
            have_ctx: 0,
            stats: Dflash2RingStats::default(),
        }
    }

    pub fn bytes_per_pos(&self) -> usize {
        self.hidden + (self.hidden / 32) * 4 + 1
    }

    pub fn epoch(&self) -> i32 {
        self.epoch
    }

    pub fn ring_hi(&self) -> i64 {
        self.ring_hi
    }

    pub fn have_ctx(&self) -> i64 {
        self.have_ctx
    }

    pub fn stats(&self) -> Dflash2RingStats {
        self.stats
    }

    pub fn ring_log_bytes(&self) -> usize {
        self.cur.bytes()
    }

    pub fn ring_stash_bytes(&self) -> usize {
        self.stash.iter().map(Dflash2Lineage::bytes).sum()
    }

    pub fn current_history(&self) -> &[i32] {
        &self.cur.hist
    }

    pub fn reset(&mut self) {
        self.have_ctx = 0;
        self.cur = Dflash2Lineage::default();
        self.stash.clear();
        self.invalidate_ring();
    }

    pub fn invalidate_ring(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.ring_hi = 0;
        self.slot_pos.fill(-1);
    }

    #[inline]
    fn slot_tag(&self, pos: i64) -> i64 {
        ((self.epoch as i64) << 32) | (pos & 0xffff_ffff)
    }

    pub fn mark_slot_written(&mut self, pos: i64) {
        if pos < 0 {
            return;
        }
        let slot = (pos as usize) % DFLASH2_RING_SLOTS;
        self.slot_pos[slot] = self.slot_tag(pos);
        self.ring_hi = self.ring_hi.max(pos + 1);
        self.have_ctx = self.have_ctx.max(pos + 1);
    }

    pub fn record_logged_row(&mut self, pos: i64, q_row: &[i8], d_row: &[f32]) {
        let nb = self.hidden / 32;
        assert_eq!(q_row.len(), self.hidden);
        assert_eq!(d_row.len(), nb);
        if pos < 0 {
            return;
        }
        let p = pos as usize;
        let c = p / DFLASH2_LOG_CHUNK;
        let r = p % DFLASH2_LOG_CHUNK;
        let ch = self.cur.writable(c, self.hidden);
        ch.q[r * self.hidden..(r + 1) * self.hidden].copy_from_slice(q_row);
        ch.d[r * nb..(r + 1) * nb].copy_from_slice(d_row);
        ch.ok[r] = 1;
    }

    pub fn append_committed_tokens(&mut self, toks: &[i32], pos0: i64) {
        if pos0 < 0 {
            return;
        }
        let p0 = pos0 as usize;
        if self.cur.hist.len() > p0 {
            self.cur.hist.truncate(p0);
            self.cur.truncate(pos0, self.hidden);
        }
        if self.cur.hist.len() < p0 {
            return;
        }
        self.cur.hist.extend_from_slice(toks);
    }

    fn stash_push(&mut self, lineage: Dflash2Lineage) {
        if self.stash_budget == 0
            || lineage.hist.len() < DFLASH2_MIN_STASH_LEN
            || lineage.chunks.is_empty()
        {
            return;
        }
        self.stash.push_back(lineage);
        self.stats.stash_stores += 1;
        while self.ring_stash_bytes() > self.stash_budget && self.stash.len() > 1 {
            self.stash.pop_front();
            self.stats.stash_evicts += 1;
        }
    }

    fn lcp(hist: &[i32], ids: &[i32], lim: usize) -> usize {
        let n = hist.len().min(ids.len()).min(lim);
        let mut i = 0usize;
        while i < n && hist[i] == ids[i] {
            i += 1;
        }
        i
    }

    pub fn begin_request(&mut self, ids: &[i32], resume: usize) -> Dflash2ResumePlan {
        let resume = resume.min(ids.len());
        self.stats.requests += 1;
        let cur_lcp = Self::lcp(&self.cur.hist, ids, resume);
        let mut covered = cur_lcp >= resume;
        let mut swapped = false;
        let mut cold = false;

        if !covered {
            let mut found = None;
            for i in (0..self.stash.len()).rev() {
                if Self::lcp(&self.stash[i].hist, ids, resume) >= resume {
                    found = Some(i);
                    break;
                }
            }
            if let Some(idx) = found {
                let got = self.stash.remove(idx).unwrap();
                let old = core::mem::take(&mut self.cur);
                self.stash_push(old);
                self.cur = got;
                self.invalidate_ring();
                covered = true;
                swapped = true;
                self.stats.stash_hits += 1;
            }
        }

        if !covered {
            let old = core::mem::take(&mut self.cur);
            self.stash_push(old);
            self.cur = Dflash2Lineage::default();
            self.invalidate_ring();
            cold = true;
            self.stats.cold_starts += 1;
        } else if self.cur.hist.len() >= resume + DFLASH2_MIN_STASH_LEN {
            let saved = self.cur.clone();
            self.stash_push(saved);
        }

        if self.cur.hist.len() > resume {
            self.cur.hist.truncate(resume);
            self.cur.truncate(resume as i64, self.hidden);
        } else if self.cur.hist.len() < resume {
            self.cur.hist.clear();
            self.cur.hist.extend_from_slice(&ids[..resume]);
        }

        let lo = resume.saturating_sub(self.window.saturating_sub(1));
        let mut rebuild_positions = Vec::new();
        let mut missing_count = 0usize;
        for pos in lo..resume {
            let p64 = pos as i64;
            let slot = pos % DFLASH2_RING_SLOTS;
            if self.slot_pos[slot] == self.slot_tag(p64) {
                continue;
            }
            if self.cur.logged(p64) {
                rebuild_positions.push(pos as i32);
            } else {
                missing_count += 1;
            }
        }
        self.stats.rebuilt_rows += rebuild_positions.len() as u64;
        self.stats.missing_rows += missing_count as u64;

        let lcp = Self::lcp(&self.cur.hist, ids, resume);
        Dflash2ResumePlan {
            lcp,
            epoch: self.epoch,
            cold,
            swapped,
            rebuild_positions,
            missing_count,
        }
    }

    pub fn gather_rebuild_rows(&self, positions: &[i32]) -> Result<(Vec<i8>, Vec<f32>), String> {
        let nb = self.hidden / 32;
        let mut q = vec![0i8; positions.len() * self.hidden];
        let mut d = vec![0.0f32; positions.len() * nb];
        for (i, &pos) in positions.iter().enumerate() {
            if pos < 0 {
                return Err(format!("dflash2: negative rebuild position {pos}"));
            }
            let p = pos as usize;
            let c = p / DFLASH2_LOG_CHUNK;
            let r = p % DFLASH2_LOG_CHUNK;
            let ch = self
                .cur
                .chunks
                .get(c)
                .and_then(|o| o.as_ref())
                .ok_or_else(|| format!("dflash2: missing log chunk for pos={pos}"))?;
            if ch.ok[r] == 0 {
                return Err(format!("dflash2: unlogged row at pos={pos}"));
            }
            q[i * self.hidden..(i + 1) * self.hidden]
                .copy_from_slice(&ch.q[r * self.hidden..(r + 1) * self.hidden]);
            d[i * nb..(i + 1) * nb].copy_from_slice(&ch.d[r * nb..(r + 1) * nb]);
        }
        Ok((q, d))
    }

    pub fn snapshot(&self) -> Dflash2RingCheckpoint {
        Dflash2RingCheckpoint {
            cur: self.cur.clone(),
            slot_pos: self.slot_pos.clone(),
            epoch: self.epoch,
            ring_hi: self.ring_hi,
            have_ctx: self.have_ctx,
        }
    }

    pub fn restore(&mut self, ckpt: &Dflash2RingCheckpoint) -> Result<(), String> {
        if ckpt.slot_pos.len() != DFLASH2_RING_SLOTS {
            return Err(format!(
                "dflash2: checkpoint slot_pos len {} != {DFLASH2_RING_SLOTS}",
                ckpt.slot_pos.len()
            ));
        }
        self.cur = ckpt.cur.clone();
        self.slot_pos.copy_from_slice(&ckpt.slot_pos);
        self.epoch = ckpt.epoch;
        self.ring_hi = ckpt.ring_hi;
        self.have_ctx = ckpt.have_ctx;
        Ok(())
    }
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - unbiased);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if rounded >= 0x0080_0000 {
        let e2 = unbiased + 1;
        if e2 >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((unbiased as u16) << 10) | ((rounded >> 13) as u16)
}

pub fn quant_q8_0_matrix(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols > 0 && cols % 32 == 0);
    assert_eq!(w.len(), rows * cols);
    let nb = cols / 32;
    let mut out = vec![0u8; rows * nb * 34];
    for r in 0..rows {
        for b in 0..nb {
            let src = &w[r * cols + b * 32..r * cols + (b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0f32;
            let inv = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
            let off = (r * nb + b) * 34;
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for j in 0..32 {
                let q = (src[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                out[off + 2 + j] = q as u8;
            }
        }
    }
    out
}

pub fn quant_q4_0_matrix(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols > 0 && cols % 32 == 0);
    assert_eq!(w.len(), rows * cols);
    let nb = cols / 32;
    let mut out = vec![0u8; rows * nb * 18];
    for r in 0..rows {
        for b in 0..nb {
            let src = &w[r * cols + b * 32..r * cols + (b + 1) * 32];
            let mut mx = 0.0f32;
            let mut amax = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > amax {
                    amax = a;
                    mx = v;
                }
            }
            let d = mx / -8.0f32;
            let inv = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
            let off = (r * nb + b) * 18;
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for j in 0..16 {
                let q0 = ((src[j] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
                let q1 = ((src[j + 16] * inv + 8.5f32) as i32).clamp(0, 15) as u8;
                out[off + 2 + j] = q0 | (q1 << 4);
            }
        }
    }
    out
}

pub fn dequant_row_to_f64(dtype: Dflash2Dtype, row: &[u8], cols: usize, dst: &mut [f64]) {
    assert_eq!(dst.len(), cols);
    match dtype {
        Dflash2Dtype::F32 => {
            assert_eq!(row.len(), cols * 4);
            for j in 0..cols {
                let b = &row[j * 4..j * 4 + 4];
                dst[j] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
            }
        }
        Dflash2Dtype::Bf16 => {
            assert_eq!(row.len(), cols * 2);
            for j in 0..cols {
                let u = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]) as u32;
                dst[j] = f32::from_bits(u << 16) as f64;
            }
        }
        Dflash2Dtype::Q8_0 => {
            assert!(cols % 32 == 0);
            let nb = cols / 32;
            assert_eq!(row.len(), nb * 34);
            for b in 0..nb {
                let off = b * 34;
                let d = f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]])) as f64;
                for j in 0..32 {
                    dst[b * 32 + j] = d * (row[off + 2 + j] as i8 as f64);
                }
            }
        }
        Dflash2Dtype::Q4_0 => {
            assert!(cols % 32 == 0);
            let nb = cols / 32;
            assert_eq!(row.len(), nb * 18);
            for b in 0..nb {
                let off = b * 18;
                let d = f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]])) as f64;
                for j in 0..16 {
                    let byte = row[off + 2 + j];
                    let lo = ((byte & 0x0f) as i32) - 8;
                    let hi = ((byte >> 4) as i32) - 8;
                    dst[b * 32 + j] = d * (lo as f64);
                    dst[b * 32 + j + 16] = d * (hi as f64);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dflash2OracleMode {
    ExactF64,
    GpuQ8_1 {
        log_roundtrip_prefix: usize,
        quantize_head_act: bool,
    },
}

fn q8_1_roundtrip_f64(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert!(cols > 0 && cols % 32 == 0);
    assert_eq!(x.len(), rows * cols);
    let nb = cols / 32;
    let mut out = vec![0.0f64; x.len()];
    for r in 0..rows {
        for b in 0..nb {
            let off = r * cols + b * 32;
            let mut amax = 0.0f32;
            for j in 0..32 {
                let a = (x[off + j] as f32).abs();
                if a > amax {
                    amax = a;
                }
            }
            let dq = amax / 127.0f32;
            let id = if dq > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
            for j in 0..32 {
                let q = ((x[off + j] as f32) * id)
                    .round_ties_even()
                    .clamp(-127.0f32, 127.0f32) as i32;
                out[off + j] = (dq * (q as f32)) as f64;
            }
        }
    }
    out
}

fn matmul_pack_mode_f64(
    pack: &Dflash2Pack,
    wref: Dflash2TensorRef,
    x: &[f64],
    m: usize,
    q8_act: bool,
) -> Vec<f64> {
    if q8_act && matches!(wref.dtype, Dflash2Dtype::Q4_0 | Dflash2Dtype::Q8_0) {
        let xq = q8_1_roundtrip_f64(x, m, wref.cols);
        matmul_pack_f64(pack, wref, &xq, m)
    } else {
        matmul_pack_f64(pack, wref, x, m)
    }
}

fn matmul_pack_f64(pack: &Dflash2Pack, wref: Dflash2TensorRef, x: &[f64], m: usize) -> Vec<f64> {
    let rows = wref.rows;
    let cols = wref.cols;
    assert_eq!(x.len(), m * cols);
    let raw = pack.slice_ref(wref);
    let rb = wref.dtype.row_bytes(cols).unwrap();
    let mut w_row = vec![0.0f64; cols];
    let mut out = vec![0.0f64; m * rows];
    for r in 0..rows {
        dequant_row_to_f64(wref.dtype, &raw[r * rb..(r + 1) * rb], cols, &mut w_row);
        for t in 0..m {
            let xt = &x[t * cols..(t + 1) * cols];
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += xt[c] * w_row[c];
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

fn read_f32_vec_f64(pack: &Dflash2Pack, wref: Dflash2TensorRef) -> Vec<f64> {
    let n = wref.rows * wref.cols;
    let mut out = vec![0.0f64; n];
    dequant_row_to_f64(Dflash2Dtype::F32, pack.slice_ref(wref), n, &mut out);
    out
}

fn rms_norm_rows_f64(x: &[f64], w: &[f64], n_rows: usize, dim: usize, eps: f64) -> Vec<f64> {
    assert_eq!(x.len(), n_rows * dim);
    assert_eq!(w.len(), dim);
    let mut out = vec![0.0f64; n_rows * dim];
    for r in 0..n_rows {
        let src = &x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in src {
            ss += v * v;
        }
        let inv = 1.0f64 / (ss / (dim as f64) + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = src[c] * inv * w[c];
        }
    }
    out
}

fn apply_neox_rope_f64(
    x: &mut [f64],
    n_tok: usize,
    n_head: usize,
    hd: usize,
    positions: &[usize],
    theta: f64,
) {
    assert_eq!(x.len(), n_tok * n_head * hd);
    assert_eq!(positions.len(), n_tok);
    let half = hd / 2;
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..half {
        inv_freq[i] = 1.0f64 / theta.powf((2 * i) as f64 / (hd as f64));
    }
    for t in 0..n_tok {
        let p = positions[t] as f64;
        for h in 0..n_head {
            let base = (t * n_head + h) * hd;
            for i in 0..half {
                let ang = p * inv_freq[i];
                let (s, c) = ang.sin_cos();
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                x[base + i] = x0 * c - x1 * s;
                x[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
}

fn dynamic_conv_f64(
    x: &[f64],
    dyn_w: &[f64],
    base_k: &[f64],
    b: usize,
    hidden: usize,
    ks: usize,
    gs: usize,
) -> Vec<f64> {
    let groups = hidden / gs;
    assert_eq!(x.len(), b * hidden);
    assert_eq!(dyn_w.len(), b * ks * groups);
    assert_eq!(base_k.len(), ks * hidden);
    let mut out = vec![0.0f64; b * hidden];
    for t in 0..b {
        for o in 0..ks {
            if t < o {
                continue;
            }
            let src_t = t - o;
            for g in 0..groups {
                let dw = dyn_w[(t * ks + o) * groups + g];
                let g_off = g * gs;
                for j in 0..gs {
                    let col = g_off + j;
                    let v = x[src_t * hidden + col];
                    out[t * hidden + col] += (base_k[o * hidden + col] + dw) * v;
                }
            }
        }
    }
    out
}

fn conv_prepare_f64(
    pack: &Dflash2Pack,
    proj_ref: Dflash2TensorRef,
    base_ref: Dflash2TensorRef,
    x: &[f64],
    b: usize,
    cfg: &Dflash2Config,
    q8_act: bool,
) -> (Vec<f64>, Vec<f64>) {
    let ks = cfg.conv_kernel;
    let groups = cfg.conv_groups();
    let per_half = ks * groups;
    let dyn_all = matmul_pack_mode_f64(pack, proj_ref, x, b, q8_act);
    let mut d0 = vec![0.0f64; b * per_half];
    let mut d1 = vec![0.0f64; b * per_half];
    for t in 0..b {
        let row = &dyn_all[t * (2 * per_half)..(t + 1) * (2 * per_half)];
        d0[t * per_half..(t + 1) * per_half].copy_from_slice(&row[..per_half]);
        d1[t * per_half..(t + 1) * per_half].copy_from_slice(&row[per_half..]);
    }
    let base_all = read_f32_vec_f64(pack, base_ref);
    let base0 = &base_all[..ks * cfg.hidden];
    let y = dynamic_conv_f64(x, &d0, base0, b, cfg.hidden, ks, cfg.conv_group);
    (y, d1)
}

fn conv_finish_f64(
    pack: &Dflash2Pack,
    base_ref: Dflash2TensorRef,
    x: &[f64],
    d1: &[f64],
    b: usize,
    cfg: &Dflash2Config,
) -> Vec<f64> {
    let ks = cfg.conv_kernel;
    let base_all = read_f32_vec_f64(pack, base_ref);
    let base1 = &base_all[ks * cfg.hidden..2 * ks * cfg.hidden];
    dynamic_conv_f64(x, d1, base1, b, cfg.hidden, ks, cfg.conv_group)
}

#[derive(Clone, Debug)]
pub struct Dflash2ContextF64 {
    pub n_ctx: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kc: Vec<Vec<f64>>,
    pub vc: Vec<Vec<f64>>,
}

pub fn dflash2_build_context_f64(
    pack: &Dflash2Pack,
    taps: &[f64],
    n_ctx: usize,
) -> Result<Dflash2ContextF64, String> {
    dflash2_build_context_with_mode(pack, taps, n_ctx, Dflash2OracleMode::ExactF64)
}

pub fn dflash2_build_context_with_mode(
    pack: &Dflash2Pack,
    taps: &[f64],
    n_ctx: usize,
    mode: Dflash2OracleMode,
) -> Result<Dflash2ContextF64, String> {
    let cfg = pack.cfg();
    let lay = pack.layout();
    let tap_dim = cfg.tap_dim();
    if taps.len() != n_ctx * tap_dim {
        return Err(format!(
            "dflash2: taps len {} != n_ctx({n_ctx}) * tap_dim({tap_dim})",
            taps.len()
        ));
    }
    let (q8_act, log_prefix, f16_ring) = match mode {
        Dflash2OracleMode::ExactF64 => (false, 0usize, false),
        Dflash2OracleMode::GpuQ8_1 {
            log_roundtrip_prefix,
            ..
        } => (true, log_roundtrip_prefix.min(n_ctx), true),
    };
    let fc_out = matmul_pack_mode_f64(pack, lay.fc, taps, n_ctx, q8_act);
    let hn_w = read_f32_vec_f64(pack, lay.hidden_norm);
    let mut h = rms_norm_rows_f64(&fc_out, &hn_w, n_ctx, cfg.hidden, cfg.eps);
    if log_prefix > 0 {
        let n_elem = log_prefix * cfg.hidden;
        let logged = q8_1_roundtrip_f64(&h[..n_elem], log_prefix, cfg.hidden);
        h[..n_elem].copy_from_slice(&logged);
    }
    let positions: Vec<usize> = (0..n_ctx).collect();
    let mut kc = Vec::with_capacity(cfg.layers);
    let mut vc = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let ld = &lay.layers[l];
        let k_raw = matmul_pack_mode_f64(pack, ld.k_proj, &h, n_ctx, q8_act);
        let mut v_raw = matmul_pack_mode_f64(pack, ld.v_proj, &h, n_ctx, q8_act);
        let kn_w = read_f32_vec_f64(pack, ld.k_norm);
        let mut k = rms_norm_rows_f64(&k_raw, &kn_w, n_ctx * cfg.kv_heads, cfg.head_dim, cfg.eps);
        apply_neox_rope_f64(&mut k, n_ctx, cfg.kv_heads, cfg.head_dim, &positions, cfg.rope_theta);
        if f16_ring {
            for val in &mut k {
                *val = f16_to_f32(f32_to_f16_bits(*val as f32)) as f64;
            }
            for val in &mut v_raw {
                *val = f16_to_f32(f32_to_f16_bits(*val as f32)) as f64;
            }
        }
        kc.push(k);
        vc.push(v_raw);
    }
    Ok(Dflash2ContextF64 {
        n_ctx,
        kv_heads: cfg.kv_heads,
        head_dim: cfg.head_dim,
        kc,
        vc,
    })
}

#[derive(Clone, Debug)]
pub struct Dflash2DraftOutput {
    pub path: Vec<i32>,
    pub top1: Vec<i32>,
    pub probs: Vec<f64>,
    pub final_hidden: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_forward_f64<E, H>(
    pack: &Dflash2Pack,
    ctx: &Dflash2ContextF64,
    start_pos: usize,
    anchor_tok: i32,
    block_size: usize,
    embed_row: E,
    head_logits: H,
    draft_vocab: Option<&[i32]>,
) -> Result<Dflash2DraftOutput, String>
where
    E: FnMut(i32) -> Vec<f64>,
    H: FnMut(&[f64]) -> Vec<f64>,
{
    dflash2_forward_with_mode(
        pack,
        ctx,
        start_pos,
        anchor_tok,
        block_size,
        embed_row,
        head_logits,
        draft_vocab,
        Dflash2OracleMode::ExactF64,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_forward_with_mode<E, H>(
    pack: &Dflash2Pack,
    ctx: &Dflash2ContextF64,
    start_pos: usize,
    anchor_tok: i32,
    block_size: usize,
    mut embed_row: E,
    mut head_logits: H,
    draft_vocab: Option<&[i32]>,
    mode: Dflash2OracleMode,
) -> Result<Dflash2DraftOutput, String>
where
    E: FnMut(i32) -> Vec<f64>,
    H: FnMut(&[f64]) -> Vec<f64>,
{
    let (q8_act, quantize_head_act) = match mode {
        Dflash2OracleMode::ExactF64 => (false, false),
        Dflash2OracleMode::GpuQ8_1 {
            quantize_head_act, ..
        } => (true, quantize_head_act),
    };
    let cfg = pack.cfg();
    let lay = pack.layout();
    if block_size < 2 || block_size > cfg.block {
        return Err(format!(
            "dflash2: block_size={block_size} out of 2..={}",
            cfg.block
        ));
    }
    if start_pos > ctx.n_ctx {
        return Err(format!(
            "dflash2: start_pos={start_pos} exceeds context len {}",
            ctx.n_ctx
        ));
    }
    let n = cfg.hidden;
    let nh = cfg.heads;
    let nkv = cfg.kv_heads;
    let hd = cfg.head_dim;
    let rep = nh / nkv;
    let b = block_size;

    let mut h = Vec::with_capacity(b * n);
    for i in 0..b {
        let tok = if i == 0 { anchor_tok } else { cfg.mask_token };
        let row = embed_row(tok);
        if row.len() != n {
            return Err(format!("dflash2: embed_row len {} != {n}", row.len()));
        }
        h.extend_from_slice(&row);
    }

    let pos: Vec<usize> = (start_pos..start_pos + b).collect();
    let lo = start_pos.saturating_sub(cfg.window.saturating_sub(1));
    let c_len = start_pos - lo;
    let total_k = c_len + b;
    let mut kpos = Vec::with_capacity(total_k);
    for p in lo..start_pos {
        kpos.push(p);
    }
    kpos.extend_from_slice(&pos);
    let attn_scale = 1.0f64 / (hd as f64).sqrt();

    for l in 0..cfg.layers {
        let ld = &lay.layers[l];
        let res = h.clone();
        let in_ln = read_f32_vec_f64(pack, ld.input_ln);
        let x0 = rms_norm_rows_f64(&h, &in_ln, b, n, cfg.eps);
        let (xc, kdyn) = conv_prepare_f64(
            pack,
            ld.attn_conv_proj,
            ld.attn_conv_base,
            &x0,
            b,
            cfg,
            q8_act,
        );

        let q_raw = matmul_pack_mode_f64(pack, ld.q_proj, &xc, b, q8_act);
        let k_raw = matmul_pack_mode_f64(pack, ld.k_proj, &xc, b, q8_act);
        let v_blk = matmul_pack_mode_f64(pack, ld.v_proj, &xc, b, q8_act);
        let qn_w = read_f32_vec_f64(pack, ld.q_norm);
        let kn_w = read_f32_vec_f64(pack, ld.k_norm);
        let mut q = rms_norm_rows_f64(&q_raw, &qn_w, b * nh, hd, cfg.eps);
        let mut k_blk = rms_norm_rows_f64(&k_raw, &kn_w, b * nkv, hd, cfg.eps);
        apply_neox_rope_f64(&mut q, b, nh, hd, &pos, cfg.rope_theta);
        apply_neox_rope_f64(&mut k_blk, b, nkv, hd, &pos, cfg.rope_theta);

        let mut attn_out = vec![0.0f64; b * nh * hd];
        let mut scores = vec![0.0f64; total_k];
        for t in 0..b {
            let qp_t = pos[t];
            for head in 0..nh {
                let kvh = head / rep;
                let q_vec = &q[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..total_k {
                    let kp = kpos[ki];
                    if (cfg.causal && kp > qp_t) || qp_t.abs_diff(kp) >= cfg.window {
                        scores[ki] = f64::NEG_INFINITY;
                        continue;
                    }
                    let k_vec = if ki < c_len {
                        let cp = lo + ki;
                        &ctx.kc[l][(cp * nkv + kvh) * hd..(cp * nkv + kvh + 1) * hd]
                    } else {
                        let bt = ki - c_len;
                        &k_blk[(bt * nkv + kvh) * hd..(bt * nkv + kvh + 1) * hd]
                    };
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let s = dot * attn_scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f64;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let dst = &mut attn_out[(t * nh + head) * hd..(t * nh + head + 1) * hd];
                for ki in 0..total_k {
                    let w = scores[ki] * inv_sum;
                    if w == 0.0 {
                        continue;
                    }
                    let v_vec = if ki < c_len {
                        let cp = lo + ki;
                        &ctx.vc[l][(cp * nkv + kvh) * hd..(cp * nkv + kvh + 1) * hd]
                    } else {
                        let bt = ki - c_len;
                        &v_blk[(bt * nkv + kvh) * hd..(bt * nkv + kvh + 1) * hd]
                    };
                    for d in 0..hd {
                        dst[d] += w * v_vec[d];
                    }
                }
            }
        }

        let o_proj = matmul_pack_mode_f64(pack, ld.o_proj, &attn_out, b, q8_act);
        let o_fin = conv_finish_f64(pack, ld.attn_conv_base, &o_proj, &kdyn, b, cfg);
        for i in 0..b * n {
            h[i] = res[i] + o_fin[i];
        }

        let res2 = h.clone();
        let pa_ln = read_f32_vec_f64(pack, ld.post_attn_ln);
        let xm0 = rms_norm_rows_f64(&h, &pa_ln, b, n, cfg.eps);
        let (xmc, mdyn) = conv_prepare_f64(
            pack,
            ld.mlp_conv_proj,
            ld.mlp_conv_base,
            &xm0,
            b,
            cfg,
            q8_act,
        );
        let mut gate = matmul_pack_mode_f64(pack, ld.gate_proj, &xmc, b, q8_act);
        let up = matmul_pack_mode_f64(pack, ld.up_proj, &xmc, b, q8_act);
        for i in 0..b * cfg.inter {
            let g = gate[i];
            gate[i] = (g / (1.0f64 + (-g).exp())) * up[i];
        }
        let dn = matmul_pack_mode_f64(pack, ld.down_proj, &gate, b, q8_act);
        let m_fin = conv_finish_f64(pack, ld.mlp_conv_base, &dn, &mdyn, b, cfg);
        for i in 0..b * n {
            h[i] = res2[i] + m_fin[i];
        }
    }

    let final_ln = read_f32_vec_f64(pack, lay.norm);
    let final_hidden = rms_norm_rows_f64(&h, &final_ln, b, n, cfg.eps);
    let draft_rows = b - 1;
    let out_h = &final_hidden[n..];

    let hp = matmul_pack_mode_f64(pack, lay.sel_hidden_proj, out_h, draft_rows, q8_act);
    let head_in = if quantize_head_act {
        q8_1_roundtrip_f64(out_h, draft_rows, n)
    } else {
        out_h.to_vec()
    };
    let pred_cb_raw = pack.slice_ref(lay.sel_pred_cb);
    let succ_cb_raw = pack.slice_ref(lay.sel_succ_cb);
    let pred_rb = lay.sel_pred_cb.dtype.row_bytes(cfg.rank)?;
    let succ_rb = lay.sel_succ_cb.dtype.row_bytes(cfg.rank)?;
    let mut a_row = vec![0.0f64; cfg.rank];
    let mut b_row = vec![0.0f64; cfg.rank];

    let mut path = Vec::with_capacity(draft_rows);
    let mut top1 = Vec::with_capacity(draft_rows);
    let mut probs = Vec::with_capacity(draft_rows);
    let mut pred = anchor_tok;

    for i in 0..draft_rows {
        let logits = head_logits(&head_in[i * n..(i + 1) * n]);
        let mut pairs: Vec<(i32, f64)> = if let Some(dv) = draft_vocab {
            if logits.len() == dv.len() {
                dv.iter().copied().zip(logits.into_iter()).collect()
            } else if logits.len() == cfg.vocab {
                dv.iter().map(|&tid| (tid, logits[tid as usize])).collect()
            } else {
                return Err(format!(
                    "dflash2: head_logits len {} matches neither draft_vocab ({}) nor vocab ({})",
                    logits.len(),
                    dv.len(),
                    cfg.vocab
                ));
            }
        } else {
            if logits.len() != cfg.vocab {
                return Err(format!(
                    "dflash2: head_logits len {} != vocab {}",
                    logits.len(),
                    cfg.vocab
                ));
            }
            logits
                .into_iter()
                .enumerate()
                .map(|(tid, v)| (tid as i32, v))
                .collect()
        };

        let k_sel = cfg.top_k.min(pairs.len());
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs.truncate(k_sel);
        top1.push(pairs[0].0);

        if pred < 0 || (pred as usize) >= cfg.vocab {
            return Err(format!("dflash2: predecessor token {pred} out of vocab"));
        }
        let pr = pred as usize;
        dequant_row_to_f64(
            lay.sel_pred_cb.dtype,
            &pred_cb_raw[pr * pred_rb..(pr + 1) * pred_rb],
            cfg.rank,
            &mut a_row,
        );
        let hp_i = &hp[i * cfg.rank..(i + 1) * cfg.rank];
        let mut q_sel = vec![0.0f64; cfg.rank];
        for c in 0..cfg.rank {
            q_sel[c] = a_row[c] * hp_i[c];
        }

        let mut cand_scores = Vec::with_capacity(k_sel);
        let mut best_j = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (j, &(tid, unary)) in pairs.iter().enumerate() {
            let sr = tid as usize;
            dequant_row_to_f64(
                lay.sel_succ_cb.dtype,
                &succ_cb_raw[sr * succ_rb..(sr + 1) * succ_rb],
                cfg.rank,
                &mut b_row,
            );
            let mut bil = 0.0f64;
            for c in 0..cfg.rank {
                bil += b_row[c] * q_sel[c];
            }
            let sc = unary + bil;
            cand_scores.push(sc);
            if sc > best_s {
                best_s = sc;
                best_j = j;
            }
        }
        let mut z = 0.0f64;
        for &sc in &cand_scores {
            z += (sc - best_s).exp();
        }
        probs.push(if z > 0.0 { 1.0f64 / z } else { 0.0 });
        pred = pairs[best_j].0;
        path.push(pred);
    }

    Ok(Dflash2DraftOutput {
        path,
        top1,
        probs,
        final_hidden,
    })
}

pub struct Dflash2VocabMap {
    vocab_size: usize,
    base_len: usize,
    extra_cap: usize,
    ids: Vec<i32>,
    in_base: Vec<u64>,
    in_dyn: Vec<u64>,
    dyn_cursor: usize,
    dyn_len: usize,
    dirty_lo: usize,
    dirty_hi: usize,
}

impl Dflash2VocabMap {
    pub fn new(base_ids: &[i32], vocab_size: usize, extra_cap: usize) -> Self {
        let words = (vocab_size + 63) / 64;
        let mut in_base = vec![0u64; words];
        let mut ids = Vec::with_capacity(base_ids.len() + extra_cap);
        for &tok in base_ids {
            if tok >= 0 && (tok as usize) < vocab_size {
                let u = tok as usize;
                in_base[u >> 6] |= 1u64 << (u & 63);
            }
            ids.push(tok);
        }
        let base_len = ids.len();
        ids.resize(base_len + extra_cap, -1);
        Self {
            vocab_size,
            base_len,
            extra_cap,
            ids,
            in_base,
            in_dyn: vec![0u64; words],
            dyn_cursor: 0,
            dyn_len: 0,
            dirty_lo: 0,
            dirty_hi: base_len + extra_cap,
        }
    }

    #[inline]
    pub fn total_cap(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn base_len(&self) -> usize {
        self.base_len
    }

    #[inline]
    pub fn active_len(&self) -> usize {
        self.base_len + self.dyn_len
    }

    #[inline]
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    #[inline]
    pub fn contains(&self, tok: i32) -> bool {
        if tok < 0 || (tok as usize) >= self.vocab_size {
            return false;
        }
        let u = tok as usize;
        let w = u >> 6;
        let bit = 1u64 << (u & 63);
        ((self.in_base[w] | self.in_dyn[w]) & bit) != 0
    }

    pub fn clear_dynamic(&mut self) {
        if self.dyn_len == 0 {
            return;
        }
        for i in 0..self.dyn_len {
            let slot = self.base_len + i;
            let old = self.ids[slot];
            if old >= 0 && (old as usize) < self.vocab_size {
                let u = old as usize;
                self.in_dyn[u >> 6] &= !(1u64 << (u & 63));
            }
            self.ids[slot] = -1;
        }
        let lo = self.base_len;
        let hi = self.base_len + self.dyn_len;
        self.mark_dirty(lo, hi);
        self.dyn_cursor = 0;
        self.dyn_len = 0;
    }

    #[inline]
    fn mark_dirty(&mut self, lo: usize, hi: usize) {
        if self.dirty_lo >= self.dirty_hi {
            self.dirty_lo = lo;
            self.dirty_hi = hi;
        } else {
            self.dirty_lo = self.dirty_lo.min(lo);
            self.dirty_hi = self.dirty_hi.max(hi);
        }
    }

    pub fn observe_tokens(&mut self, tokens: &[i32]) -> usize {
        if self.extra_cap == 0 {
            return 0;
        }
        let mut added = 0usize;
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= self.vocab_size {
                continue;
            }
            let u = tok as usize;
            let w = u >> 6;
            let bit = 1u64 << (u & 63);
            if ((self.in_base[w] | self.in_dyn[w]) & bit) != 0 {
                continue;
            }
            let slot = self.base_len + self.dyn_cursor;
            let prev = self.ids[slot];
            if prev >= 0 && (prev as usize) < self.vocab_size {
                let pu = prev as usize;
                self.in_dyn[pu >> 6] &= !(1u64 << (pu & 63));
            }
            self.ids[slot] = tok;
            self.in_dyn[w] |= bit;
            self.dyn_cursor = (self.dyn_cursor + 1) % self.extra_cap;
            if self.dyn_len < self.extra_cap {
                self.dyn_len += 1;
            }
            self.mark_dirty(slot, slot + 1);
            added += 1;
        }
        added
    }

    pub fn take_dirty_range(&mut self) -> Option<(usize, usize)> {
        if self.dirty_lo < self.dirty_hi {
            let r = (self.dirty_lo, self.dirty_hi);
            self.dirty_lo = 0;
            self.dirty_hi = 0;
            Some(r)
        } else {
            None
        }
    }
}
