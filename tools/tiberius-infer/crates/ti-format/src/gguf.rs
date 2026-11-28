//! Zero-copy multi-shard GGUF v3 reader over `MmapFile` (`MAP_SHARED`).
//!
//! Automatically resolves split `-00001-of-0000N.gguf` shards (following symlinks
//! such as shard 6 on `/optane-pool` `fsdax`) and validates every tensor slice
//! against its shard bounds and `general.alignment`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::MmapFile;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

#[repr(u32)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ggml_type id {v}"),
            )),
        }
    }

    #[inline]
    pub const fn block_info(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Q8_K => (256, 292),
            Self::IQ2_XXS => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ3_XXS => (256, 98),
            Self::IQ1_S => (256, 50),
            Self::IQ4_NL => (32, 18),
            Self::IQ3_S => (256, 110),
            Self::IQ2_S => (256, 82),
            Self::IQ4_XS => (256, 136),
            Self::IQ1_M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::MXFP4 => (32, 17),
        }
    }

    #[inline]
    pub fn nbytes(self, nelems: usize) -> io::Result<usize> {
        let (bs, bsz) = self.block_info();
        if nelems % bs != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{self:?} nelems={nelems} is not divisible by block_size={bs}"),
            ));
        }
        (nelems / bs)
            .checked_mul(bsz)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor nbytes overflow"))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Nested(Vec<GgufValue>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::U8(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::I32(v) => Some(v),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::I64(v) => i32::try_from(v).ok(),
            Self::U64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::U32(v) => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            Self::Array(GgufArray::U32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::Array(GgufArray::I32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match self {
            Self::Array(GgufArray::U64(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Array(GgufArray::F32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub file_offset: usize,
    pub nbytes: usize,
}

impl GgufTensorInfo {
    #[inline]
    pub fn nelems(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc * (d as usize))
    }
}

pub struct GgufShard {
    pub path: PathBuf,
    pub file: File,
    pub file_len: usize,
    pub mmap: Option<MmapFile>,
    pub alignment: usize,
    pub data_start: usize,
    pub kv_count: u64,
    pub tensor_count: u64,
}

pub struct GgufModel {
    pub shards: Vec<GgufShard>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "cursor overflow"))?;
        if end > self.buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("unexpected EOF reading {n} bytes at {}", self.pos),
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> io::Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> io::Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "string length overflow"))?;
        let raw = self.take(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn value(&mut self, ty: u32, read_arr_body: bool) -> io::Result<GgufValue> {
        match ty {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::String(self.str()?)),
            9 => {
                let elem_ty = self.u32()?;
                let n = usize::try_from(self.u64()?)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "array length overflow"))?;
                if !read_arr_body {
                    match elem_ty {
                        0 | 1 | 7 => { let _ = self.take(n)?; }
                        2 | 3 => { let _ = self.take(n * 2)?; }
                        4 | 5 | 6 => { let _ = self.take(n * 4)?; }
                        10 | 11 | 12 => { let _ = self.take(n * 8)?; }
                        8 => { for _ in 0..n { let _ = self.str()?; } }
                        _ => { for _ in 0..n { let _ = self.value(elem_ty, false)?; } }
                    }
                    return Ok(GgufValue::Array(GgufArray::Nested(Vec::new())));
                }
                let arr = match elem_ty {
                    0 => GgufArray::U8(self.take(n)?.to_vec()),
                    1 => GgufArray::I8(self.take(n)?.iter().map(|&b| b as i8).collect()),
                    2 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.u16()?); }
                        GgufArray::U16(v)
                    }
                    3 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.i16()?); }
                        GgufArray::I16(v)
                    }
                    4 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.u32()?); }
                        GgufArray::U32(v)
                    }
                    5 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.i32()?); }
                        GgufArray::I32(v)
                    }
                    6 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.f32()?); }
                        GgufArray::F32(v)
                    }
                    7 => GgufArray::Bool(self.take(n)?.iter().map(|&b| b != 0).collect()),
                    8 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.str()?); }
                        GgufArray::String(v)
                    }
                    10 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.u64()?); }
                        GgufArray::U64(v)
                    }
                    11 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.i64()?); }
                        GgufArray::I64(v)
                    }
                    12 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.f64()?); }
                        GgufArray::F64(v)
                    }
                    _ => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.value(elem_ty, true)?); }
                        GgufArray::Nested(v)
                    }
                };
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown gguf value type {ty}"),
            )),
        }
    }
}

/// Detect split GGUF shard filenames (`*-00001-of-0000N.gguf`) in directory order.
pub fn resolve_split_shards(first_path: &Path) -> io::Result<Vec<PathBuf>> {
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid GGUF filename"))?;
    if let Some(stem) = fname.strip_suffix(".gguf") {
        // Expect suffix `-NNNNN-of-MMMMM` (15 bytes).
        if stem.len() > 15 {
            let suffix = &stem[stem.len() - 15..];
            let b = suffix.as_bytes();
            if b[0] == b'-'
                && &b[6..10] == b"-of-"
                && b[1..6].iter().all(|c| c.is_ascii_digit())
                && b[10..15].iter().all(|c| c.is_ascii_digit())
            {
                let prefix = &stem[..stem.len() - 15];
                let total: usize = std::str::from_utf8(&b[10..15])
                    .unwrap()
                    .parse()
                    .unwrap_or(1);
                let dir = first_path.parent().unwrap_or_else(|| Path::new("."));
                let mut paths = Vec::with_capacity(total);
                for idx in 1..=total {
                    paths.push(dir.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf")));
                }
                return Ok(paths);
            }
        }
    }
    Ok(vec![first_path.to_path_buf()])
}

#[inline]
fn align_up(pos: usize, align: usize) -> usize {
    if align <= 1 {
        pos
    } else {
        (pos + align - 1) & !(align - 1)
    }
}

fn default_no_mmap_limit_bytes() -> usize {
    const DEFAULT_LIMIT: usize = 64usize << 30;
    std::env::var("TI_GGUF_NO_MMAP_GIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|gib| gib.saturating_mul(1usize << 30))
        .unwrap_or(DEFAULT_LIMIT)
}

#[allow(clippy::type_complexity)]
fn parse_shard_header(
    buf: &[u8],
    spath: &Path,
    shard_idx: usize,
    file_len: usize,
) -> io::Result<(
    HashMap<String, GgufValue>,
    usize,
    usize,
    u64,
    u64,
    Vec<(String, Vec<u64>, GgmlType, usize, usize)>,
)> {
    let mut cur = Cursor::new(buf);
    if cur.take(4)? != GGUF_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: invalid GGUF magic", spath.display()),
        ));
    }
    let version = cur.u32()?;
    if version != GGUF_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: unsupported GGUF version {version}", spath.display()),
        ));
    }
    let tensor_count = cur.u64()?;
    let kv_count = cur.u64()?;

    let mut local_meta = HashMap::new();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = cur.str()?;
        let vty = cur.u32()?;
        let keep_full = shard_idx == 0 || key == "general.alignment";
        let val = cur.value(vty, keep_full)?;
        if key == "general.alignment" {
            if let Some(a) = val.as_u64() {
                alignment = usize::try_from(a).unwrap_or(GGUF_DEFAULT_ALIGNMENT);
            }
        }
        if shard_idx == 0 {
            local_meta.insert(key, val);
        }
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = cur.str()?;
        let n_dims = cur.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()?);
        }
        let ggml_type = GgmlType::from_u32(cur.u32()?)?;
        let rel_off = usize::try_from(cur.u64()?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor offset overflow")
        })?;
        let nelems = dims.iter().fold(1usize, |acc, &d| acc * (d as usize));
        let nbytes = ggml_type.nbytes(nelems)?;
        raw_tensors.push((name, dims, ggml_type, rel_off, nbytes));
    }

    let data_start = align_up(cur.pos, alignment);
    if data_start > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "{}: header end {data_start} exceeds file len {file_len}",
                spath.display()
            ),
        ));
    }
    Ok((
        local_meta,
        alignment,
        data_start,
        kv_count,
        tensor_count,
        raw_tensors,
    ))
}

impl GgufModel {
    pub fn open(first_shard_path: &Path) -> io::Result<Self> {
        Self::open_with_mmap_limit(first_shard_path, default_no_mmap_limit_bytes())
    }

    pub fn open_with_mmap_limit(first_shard_path: &Path, max_mmap_bytes: usize) -> io::Result<Self> {
        let shard_paths = resolve_split_shards(first_shard_path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let mut tensor_order = Vec::new();

        for (shard_idx, spath) in shard_paths.into_iter().enumerate() {
            let mut file = File::open(&spath)?;
            let len_u64 = file.metadata()?.len();
            let file_len = usize::try_from(len_u64).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "GGUF shard exceeds addressable usize range",
                )
            })?;
            if file_len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("{}: empty GGUF file", spath.display()),
                ));
            }

            let (mmap, parsed) = if file_len <= max_mmap_bytes {
                let mmap = MmapFile::open(&spath)?;
                let parsed = parse_shard_header(mmap.as_bytes(), &spath, shard_idx, file_len)?;
                (Some(mmap), parsed)
            } else {
                const MIN_HDR_CAP: usize = 4usize << 20;
                const MAX_HDR_CAP: usize = 64usize << 20;
                let mut cap = MIN_HDR_CAP;
                let mut hdr_buf = Vec::new();
                let parsed = loop {
                    let read_len = file_len.min(cap);
                    hdr_buf.resize(read_len, 0);
                    file.seek(SeekFrom::Start(0))?;
                    file.read_exact(&mut hdr_buf)?;
                    match parse_shard_header(&hdr_buf, &spath, shard_idx, file_len) {
                        Ok(ok) => break ok,
                        Err(e)
                            if e.kind() == io::ErrorKind::UnexpectedEof
                                && cap < MAX_HDR_CAP
                                && read_len < file_len =>
                        {
                            cap = (cap * 2).min(MAX_HDR_CAP);
                        }
                        Err(e) => return Err(e),
                    }
                };
                (None, parsed)
            };

            let (local_meta, alignment, data_start, kv_count, tensor_count, raw_tensors) = parsed;
            if shard_idx == 0 {
                metadata.extend(local_meta);
            }

            for (name, dims, ggml_type, rel_off, nbytes) in raw_tensors {
                let file_offset = data_start.checked_add(rel_off).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "tensor file_offset overflow")
                })?;
                let end = file_offset.checked_add(nbytes).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "tensor end overflow")
                })?;
                if end > file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "{}: tensor {name} [{file_offset}..{end}] exceeds shard len {file_len}",
                            spath.display(),
                        ),
                    ));
                }
                let info = GgufTensorInfo {
                    name: name.clone(),
                    dims,
                    ggml_type,
                    shard_idx,
                    file_offset,
                    nbytes,
                };
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("duplicate GGUF tensor {name}"),
                    ));
                }
                tensor_order.push(name);
            }

            shards.push(GgufShard {
                path: spath,
                file,
                file_len,
                mmap,
                alignment,
                data_start,
                kv_count,
                tensor_count,
            });
        }

        if let Some(sc) = metadata.get("split.count").and_then(|v| v.as_u64()) {
            if sc as usize != shards.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("split.count={sc} != loaded shard count {}", shards.len()),
                ));
            }
        }
        if let Some(stc) = metadata.get("split.tensors.count").and_then(|v| v.as_u64()) {
            if stc as usize != tensors.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "split.tensors.count={stc} != loaded tensor count {}",
                        tensors.len()
                    ),
                ));
            }
        }

        Ok(Self {
            shards,
            metadata,
            tensors,
            tensor_order,
        })
    }

    #[inline]
    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        let shard = &self.shards[info.shard_idx];
        let mmap = shard.mmap.as_ref()?;
        Some(&mmap.as_bytes()[info.file_offset..info.file_offset + info.nbytes])
    }

    #[inline]
    pub fn tensor_file_loc(&self, name: &str) -> Option<(&File, u64, usize)> {
        let info = self.tensors.get(name)?;
        let shard = &self.shards[info.shard_idx];
        Some((&shard.file, info.file_offset as u64, info.nbytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("ti_gguf_test_{tag}_{}_{n}.gguf", std::process::id()))
    }

    #[test]
    fn split_filename_detection() {
        let p = Path::new("/data/models/DeepSeek-V4.1-IQ2_XXS-00001-of-00006.gguf");
        let shards = resolve_split_shards(p).unwrap();
        assert_eq!(shards.len(), 6);
        assert!(shards[0].ends_with("DeepSeek-V4.1-IQ2_XXS-00001-of-00006.gguf"));
        assert!(shards[5].ends_with("DeepSeek-V4.1-IQ2_XXS-00006-of-00006.gguf"));

        let single = Path::new("/tmp/single_model.gguf");
        assert_eq!(resolve_split_shards(single).unwrap().len(), 1);
    }

    #[test]
    fn parse_synthetic_gguf_v3() {
        let path = temp_path("synth");
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count

        // KV 0: general.architecture = "deepseek41"
        let k0 = b"general.architecture";
        let v0 = b"deepseek41";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0);
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
        buf.extend_from_slice(v0);

        // KV 1: test.arr = i32[3, 7, 11]
        let k1 = b"test.arr";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&9u32.to_le_bytes()); // Array
        buf.extend_from_slice(&5u32.to_le_bytes()); // I32
        buf.extend_from_slice(&3u64.to_le_bytes());
        for x in [3i32, 7, 11] {
            buf.extend_from_slice(&x.to_le_bytes());
        }

        // Tensor 0: "blk.0.w" [4] F32 at offset 0
        let tn = b"blk.0.w";
        buf.extend_from_slice(&(tn.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for val in [1.5f32, -2.0, 3.25, 4.5] {
            buf.extend_from_slice(&val.to_le_bytes());
        }

        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let model = GgufModel::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(model.meta("general.architecture").unwrap().as_str(), Some("deepseek41"));
        assert_eq!(model.meta("test.arr").unwrap().as_i32_slice(), Some(&[3i32, 7, 11][..]));
        let bytes = model.tensor_bytes("blk.0.w").unwrap();
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, vec![1.5, -2.0, 3.25, 4.5]);
    }

    #[test]
    fn non_mmap_header_and_tensor_file_loc() {
        use std::os::unix::fs::FileExt;
        let path = temp_path("nommap");
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());

        let k0 = b"general.architecture";
        let v0 = b"deepseek41";
        buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        buf.extend_from_slice(k0);
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
        buf.extend_from_slice(v0);

        let tn = b"blk.0.engram";
        buf.extend_from_slice(&(tn.len() as u64).to_le_bytes());
        buf.extend_from_slice(tn);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let expected = [2.25f32, -0.5, 4.0, -8.75];
        for val in expected {
            buf.extend_from_slice(&val.to_le_bytes());
        }

        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let model = GgufModel::open_with_mmap_limit(&path, 0).unwrap();
        assert!(model.tensor_bytes("blk.0.engram").is_none());
        let (file, off, nbytes) = model.tensor_file_loc("blk.0.engram").unwrap();
        assert_eq!(nbytes, 16);
        let mut raw = [0u8; 16];
        file.read_exact_at(&mut raw, off).unwrap();
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected);
        drop(model);
        let _ = std::fs::remove_file(&path);
    }
}
