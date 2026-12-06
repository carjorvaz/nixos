use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};

use ti_format::gguf::{GgmlType, GgufModel};

use crate::config::Qwen4Config;
use crate::cpu_iq::Qwen4CpuPool;
use crate::quants::{
    dequantize_row_bf16, dequantize_row_f16, dequantize_row_f32, dequantize_row_iq4_nl,
    dequantize_row_q8_0,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHashConfig {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub eos_token_id: u32,
    pub image_token_id: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

impl PleHashConfig {
    pub fn from_config(cfg: &Qwen4Config) -> Option<Self> {
        if cfg.ple_layers.is_empty() || cfg.ple_n_heads == 0 {
            return None;
        }
        Some(Self {
            ngram_size: cfg.ple_ngram_size,
            heads_per_ngram: cfg.ple_heads_per_ngram,
            n_heads: cfg.ple_n_heads,
            head_dim: cfg.ple_head_dim,
            eos_token_id: cfg.ple_eos_token_id,
            image_token_id: cfg.ple_image_token_id,
            multipliers: cfg.ple_layer_multipliers.clone(),
            head_offsets: cfg.ple_head_offsets.clone(),
            head_vocab_sizes: cfg.ple_head_vocab_sizes.clone(),
        })
    }
}

#[inline]
fn hash_one_token_window(cfg: &PleHashConfig, ctx: &[u64], out: &mut [u32]) {
    let ng = cfg.ngram_size;
    let hpn = cfg.heads_per_ngram;
    let mut rolling = ctx[0].wrapping_mul(cfg.multipliers[0]);
    for o in 1..ng {
        rolling ^= ctx[o].wrapping_mul(cfg.multipliers[o]);
        for h in 0..hpn {
            let col = (o - 1) * hpn + h;
            let bucket = (rolling % (cfg.head_vocab_sizes[col] as u64)) as u32;
            out[col] = bucket + cfg.head_offsets[col];
        }
    }
}

pub fn ple_hash_sequence(
    cfg: &PleHashConfig,
    tokens: &[i32],
    start_pos: usize,
    out_ids: &mut [u32],
) {
    let ng = cfg.ngram_size;
    let n_cols = cfg.n_heads;
    assert!(ng >= 2 && ng <= 8);
    assert!(start_pos <= tokens.len());
    let n_tok = tokens.len() - start_pos;
    assert_eq!(out_ids.len(), n_tok * n_cols);

    let eos_i32 = cfg.eos_token_id as i32;
    let eos_u64 = cfg.eos_token_id as u64;
    let mut ctx = [0u64; 8];

    for i in 0..n_tok {
        let p = start_pos + i;
        let t0 = tokens[p];
        ctx[0] = if t0 < 0 { eos_u64 } else { t0 as u64 };
        let mut cut = false;
        for s in 1..ng {
            if cut || p < s {
                cut = true;
                ctx[s] = eos_u64;
            } else {
                let prev = tokens[p - s];
                if prev < 0 || prev == eos_i32 {
                    cut = true;
                    ctx[s] = eos_u64;
                } else {
                    ctx[s] = prev as u64;
                }
            }
        }
        hash_one_token_window(cfg, &ctx[..ng], &mut out_ids[i * n_cols..(i + 1) * n_cols]);
    }
}

pub fn ple_hash_histories(
    cfg: &PleHashConfig,
    tok_histories: &[&[i32]],
    out_ids: &mut [u32],
) {
    let ng = cfg.ngram_size;
    let n_cols = cfg.n_heads;
    assert!(ng >= 2 && ng <= 8);
    assert_eq!(out_ids.len(), tok_histories.len() * n_cols);

    let eos_i32 = cfg.eos_token_id as i32;
    let eos_u64 = cfg.eos_token_id as u64;
    let mut ctx = [0u64; 8];

    for (i, hist) in tok_histories.iter().enumerate() {
        assert!(!hist.is_empty());
        let p = hist.len() - 1;
        let t0 = hist[p];
        ctx[0] = if t0 < 0 { eos_u64 } else { t0 as u64 };
        let mut cut = false;
        for s in 1..ng {
            if cut || p < s {
                cut = true;
                ctx[s] = eos_u64;
            } else {
                let prev = hist[p - s];
                if prev < 0 || prev == eos_i32 {
                    cut = true;
                    ctx[s] = eos_u64;
                } else {
                    ctx[s] = prev as u64;
                }
            }
        }
        hash_one_token_window(cfg, &ctx[..ng], &mut out_ids[i * n_cols..(i + 1) * n_cols]);
    }
}

#[inline]
fn prefetch_row(ptr: *const u8, row_bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let mut off = 0usize;
        while off < row_bytes {
            // SAFETY: ptr..ptr+row_bytes lies inside the live PLE table mapping.
            unsafe {
                _mm_prefetch(ptr.add(off) as *const i8, _MM_HINT_T0);
            }
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (ptr, row_bytes);
}

#[inline]
pub fn decode_ple_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> io::Result<()> {
    match ty {
        GgmlType::IQ4_NL => {
            dequantize_row_iq4_nl(src, dst);
            Ok(())
        }
        GgmlType::BF16 => {
            dequantize_row_bf16(src, dst);
            Ok(())
        }
        GgmlType::Q8_0 => {
            dequantize_row_q8_0(src, dst);
            Ok(())
        }
        GgmlType::F16 => {
            dequantize_row_f16(src, dst);
            Ok(())
        }
        GgmlType::F32 => {
            dequantize_row_f32(src, dst);
            Ok(())
        }
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("unsupported PLE table quant type {other:?}"),
        )),
    }
}

pub enum PleBacking {
    Mmap { ptr: *const u8, len: usize },
    Pread { file: File, base_off: u64, len: usize },
    Owned(Box<[u8]>),
}

// SAFETY: PleBacking holds immutable mmap/file/owned storage whose backing lifetime outlives PleTable.
unsafe impl Send for PleBacking {}
// SAFETY: PleBacking performs strictly read-only loads or positional pread calls safe across threads.
unsafe impl Sync for PleBacking {}

pub struct PleTable {
    pub ty: GgmlType,
    pub head_dim: usize,
    pub row_bytes: usize,
    pub n_rows: usize,
    backing: PleBacking,
}

impl PleTable {
    pub fn from_gguf(m: &GgufModel, cfg: &Qwen4Config) -> io::Result<Option<Self>> {
        if cfg.ple_layers.is_empty() || cfg.ple_n_heads == 0 {
            return Ok(None);
        }
        let name = "per_layer_token_embd.weight";
        let info = m.tensor_info(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing {name}"))
        })?;
        let head_dim = cfg.ple_head_dim;
        let row_bytes = info.ggml_type.nbytes(head_dim)?;
        if !matches!(
            info.ggml_type,
            GgmlType::IQ4_NL | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::F16 | GgmlType::F32
        ) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{name} uses unsupported PLE type {:?}", info.ggml_type),
            ));
        }
        let bytes = m.tensor_bytes(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad bytes {name}"))
        })?;
        let n_rows = bytes.len() / row_bytes;
        Ok(Some(Self {
            ty: info.ggml_type,
            head_dim,
            row_bytes,
            n_rows,
            backing: PleBacking::Mmap {
                ptr: bytes.as_ptr(),
                len: bytes.len(),
            },
        }))
    }

    pub fn from_owned(ty: GgmlType, head_dim: usize, data: Vec<u8>) -> io::Result<Self> {
        let row_bytes = ty.nbytes(head_dim)?;
        if data.len() % row_bytes != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("PLE owned len {} not divisible by row_bytes {row_bytes}", data.len()),
            ));
        }
        let n_rows = data.len() / row_bytes;
        Ok(Self {
            ty,
            head_dim,
            row_bytes,
            n_rows,
            backing: PleBacking::Owned(data.into_boxed_slice()),
        })
    }

    pub fn from_pread(
        ty: GgmlType,
        head_dim: usize,
        file: File,
        base_off: u64,
        len: usize,
    ) -> io::Result<Self> {
        let row_bytes = ty.nbytes(head_dim)?;
        let n_rows = len / row_bytes;
        Ok(Self {
            ty,
            head_dim,
            row_bytes,
            n_rows,
            backing: PleBacking::Pread {
                file,
                base_off,
                len,
            },
        })
    }

    pub fn gather_f32(
        &self,
        row_ids: &[u32],
        out_f32: &mut [f32],
        pool: Option<&Qwen4CpuPool>,
    ) -> io::Result<()> {
        assert_eq!(out_f32.len(), row_ids.len() * self.head_dim);
        if row_ids.is_empty() {
            return Ok(());
        }
        match &self.backing {
            PleBacking::Mmap { ptr, len } => {
                // SAFETY: Mmap backing outlives PleTable and len is the validated byte length.
                let slice = unsafe { core::slice::from_raw_parts(*ptr, *len) };
                gather_ple_slice_parallel(
                    self.ty,
                    slice,
                    self.head_dim,
                    self.row_bytes,
                    row_ids,
                    out_f32,
                    pool,
                )
            }
            PleBacking::Owned(buf) => gather_ple_slice_parallel(
                self.ty,
                buf,
                self.head_dim,
                self.row_bytes,
                row_ids,
                out_f32,
                pool,
            ),
            PleBacking::Pread {
                file,
                base_off,
                len,
            } => gather_ple_pread(
                self.ty,
                file,
                *base_off,
                *len,
                self.head_dim,
                self.row_bytes,
                row_ids,
                out_f32,
                pool,
            ),
        }
    }
}

pub fn gather_ple_slice(
    ty: GgmlType,
    table_bytes: &[u8],
    head_dim: usize,
    row_bytes: usize,
    row_ids: &[u32],
    out_f32: &mut [f32],
) -> io::Result<()> {
    assert_eq!(out_f32.len(), row_ids.len() * head_dim);
    const PREFETCH_AHEAD: usize = 16;
    let base = table_bytes.as_ptr();
    let total = row_ids.len();

    for &rid in row_ids.iter().take(PREFETCH_AHEAD) {
        let off = (rid as usize) * row_bytes;
        if off + row_bytes <= table_bytes.len() {
            // SAFETY: off + row_bytes <= table_bytes.len() is checked above.
            prefetch_row(unsafe { base.add(off) }, row_bytes);
        }
    }

    for (i, &rid) in row_ids.iter().enumerate() {
        if i + PREFETCH_AHEAD < total {
            let pf_off = (row_ids[i + PREFETCH_AHEAD] as usize) * row_bytes;
            if pf_off + row_bytes <= table_bytes.len() {
                // SAFETY: pf_off + row_bytes <= table_bytes.len() is checked above.
                prefetch_row(unsafe { base.add(pf_off) }, row_bytes);
            }
        }
        let off = (rid as usize) * row_bytes;
        if off + row_bytes > table_bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("PLE row {rid} out of bounds (off={off} row_bytes={row_bytes} len={})", table_bytes.len()),
            ));
        }
        let src = &table_bytes[off..off + row_bytes];
        let dst = &mut out_f32[i * head_dim..(i + 1) * head_dim];
        decode_ple_row(ty, src, dst)?;
    }
    Ok(())
}

fn gather_ple_slice_parallel(
    ty: GgmlType,
    table_bytes: &[u8],
    head_dim: usize,
    row_bytes: usize,
    row_ids: &[u32],
    out_f32: &mut [f32],
    pool: Option<&Qwen4CpuPool>,
) -> io::Result<()> {
    let Some(p) = pool.filter(|p| row_ids.len() >= 128 && p.n_threads() > 1) else {
        return gather_ple_slice(ty, table_bytes, head_dim, row_bytes, row_ids, out_f32);
    };
    const CHUNK: usize = 64;
    let n_chunks = (row_ids.len() + CHUNK - 1) / CHUNK;
    let had_err = AtomicBool::new(false);
    struct SliceCtx<'a> {
        ty: GgmlType,
        table_bytes: &'a [u8],
        head_dim: usize,
        row_bytes: usize,
        row_ids: &'a [u32],
        out_ptr: usize,
        had_err: &'a AtomicBool,
    }
    let ctx = SliceCtx {
        ty,
        table_bytes,
        head_dim,
        row_bytes,
        row_ids,
        out_ptr: out_f32.as_mut_ptr() as usize,
        had_err: &had_err,
    };
    p.parallel_for(n_chunks, &ctx, |c, ci| {
        if c.had_err.load(Ordering::Relaxed) {
            return;
        }
        let start = ci * CHUNK;
        let end = (start + CHUNK).min(c.row_ids.len());
        let len = end - start;
        // SAFETY: Chunk [start..end) owns disjoint output floats inside out_f32.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                (c.out_ptr as *mut f32).add(start * c.head_dim),
                len * c.head_dim,
            )
        };
        if gather_ple_slice(
            c.ty,
            c.table_bytes,
            c.head_dim,
            c.row_bytes,
            &c.row_ids[start..end],
            dst,
        )
        .is_err()
        {
            c.had_err.store(true, Ordering::Relaxed);
        }
    });
    if had_err.load(Ordering::Relaxed) {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "parallel PLE gather out of bounds or unsupported type",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gather_ple_pread(
    ty: GgmlType,
    file: &File,
    base_off: u64,
    table_len: usize,
    head_dim: usize,
    row_bytes: usize,
    row_ids: &[u32],
    out_f32: &mut [f32],
    pool: Option<&Qwen4CpuPool>,
) -> io::Result<()> {
    if let Some(p) = pool.filter(|_| row_ids.len() >= 128) {
        const CHUNK: usize = 32;
        let n_chunks = (row_ids.len() + CHUNK - 1) / CHUNK;
        let had_err = AtomicBool::new(false);
        struct PreadCtx<'a> {
            ty: GgmlType,
            file: &'a File,
            base_off: u64,
            table_len: usize,
            head_dim: usize,
            row_bytes: usize,
            row_ids: &'a [u32],
            out_ptr: usize,
            had_err: &'a AtomicBool,
        }
        let ctx = PreadCtx {
            ty,
            file,
            base_off,
            table_len,
            head_dim,
            row_bytes,
            row_ids,
            out_ptr: out_f32.as_mut_ptr() as usize,
            had_err: &had_err,
        };
        p.parallel_for(n_chunks, &ctx, |c, ci| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(c.row_ids.len());
            let mut raw = vec![0u8; c.row_bytes];
            for idx in start..end {
                if c.had_err.load(Ordering::Relaxed) {
                    return;
                }
                let rel = (c.row_ids[idx] as usize) * c.row_bytes;
                if rel + c.row_bytes > c.table_len {
                    c.had_err.store(true, Ordering::Relaxed);
                    return;
                }
                let off = c.base_off + rel as u64;
                #[cfg(unix)]
                let res = c.file.read_exact_at(&mut raw, off);
                #[cfg(not(unix))]
                let res: io::Result<()> = Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "pread requires unix",
                ));
                if res.is_err() {
                    c.had_err.store(true, Ordering::Relaxed);
                    return;
                }
                // SAFETY: idx slices are disjoint across workers and out_ptr covers row_ids.len() * head_dim.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (c.out_ptr as *mut f32).add(idx * c.head_dim),
                        c.head_dim,
                    )
                };
                if decode_ple_row(c.ty, &raw, dst).is_err() {
                    c.had_err.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
        if had_err.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "parallel PLE read_exact_at failed",
            ));
        }
        return Ok(());
    }

    let mut raw = vec![0u8; row_bytes];
    for (i, &rid) in row_ids.iter().enumerate() {
        let rel = (rid as usize) * row_bytes;
        if rel + row_bytes > table_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("PLE pread row {rid} out of bounds"),
            ));
        }
        let off = base_off + rel as u64;
        #[cfg(unix)]
        file.read_exact_at(&mut raw, off)?;
        #[cfg(not(unix))]
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "pread requires unix",
        ));
        decode_ple_row(ty, &raw, &mut out_f32[i * head_dim..(i + 1) * head_dim])?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct PleConvState {
    pub hc_dim: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub history_len: usize,
    pub ring: Vec<f32>,
}

impl PleConvState {
    pub fn new(hc_dim: usize, conv_kernel: usize, dilation: usize) -> Self {
        let history_len = if conv_kernel > 1 {
            (conv_kernel - 1) * dilation
        } else {
            0
        };
        Self {
            hc_dim,
            conv_kernel,
            dilation,
            history_len,
            ring: vec![0.0f32; history_len * hc_dim],
        }
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
    }

    pub fn snapshot(&self) -> Vec<f32> {
        self.ring.clone()
    }

    pub fn restore(&mut self, snap: &[f32]) -> Result<(), String> {
        if snap.len() != self.ring.len() {
            return Err(format!(
                "PleConvState restore len {} != expected {}",
                snap.len(),
                self.ring.len()
            ));
        }
        self.ring.copy_from_slice(snap);
        Ok(())
    }

    pub fn step_dilated_conv_silu(&mut self, normed_in: &[f32], weight: &[f32], out: &mut [f32]) {
        let d = self.hc_dim;
        let k_len = self.conv_kernel;
        let dil = self.dilation;
        let hist = self.history_len;
        assert_eq!(normed_in.len(), d);
        assert_eq!(out.len(), d);
        assert_eq!(weight.len(), k_len * d);

        for ch in 0..d {
            let mut acc = 0.0f32;
            for k in 0..k_len {
                let w = weight[ch * k_len + k];
                let x = if k + 1 == k_len {
                    normed_in[ch]
                } else {
                    let lag = (k_len - 1 - k) * dil;
                    let slot = hist - lag;
                    self.ring[slot * d + ch]
                };
                acc += w * x;
            }
            out[ch] = acc / (1.0 + (-acc).exp());
        }

        if hist > 0 {
            if hist > 1 {
                self.ring.copy_within(d..hist * d, 0);
            }
            self.ring[(hist - 1) * d..hist * d].copy_from_slice(normed_in);
        }
    }

    pub fn forward_sequence(
        &mut self,
        normed_seq: &[f32],
        n_tokens: usize,
        weight: &[f32],
        out_seq: &mut [f32],
    ) {
        let d = self.hc_dim;
        assert_eq!(normed_seq.len(), n_tokens * d);
        assert_eq!(out_seq.len(), n_tokens * d);
        for t in 0..n_tokens {
            self.step_dilated_conv_silu(
                &normed_seq[t * d..(t + 1) * d],
                weight,
                &mut out_seq[t * d..(t + 1) * d],
            );
        }
    }
}
