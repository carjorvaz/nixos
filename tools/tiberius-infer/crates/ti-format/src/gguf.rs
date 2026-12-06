use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::MmapFile;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;
const MAX_GGUF_DEPTH: usize = 32;
const MAX_GGUF_DIMS: usize = 16;
const MAX_GGUF_SHARDS: usize = 4096;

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
    Q2_0 = 42,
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
            42 => Ok(Self::Q2_0),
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
            Self::Q2_0 => (64, 18),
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
        self.dims
            .iter()
            .fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
    }
}

pub struct GgufShard {
    pub path: PathBuf,
    pub file: File,
    pub file_len: usize,
    pub mmap: Option<MmapFile>,
    pub is_dax: bool,
    pub alignment: usize,
    pub data_start: usize,
    pub kv_count: u64,
    pub tensor_count: u64,
}

pub struct GgufModel {
    pub shards: Vec<GgufShard>,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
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

    fn check_min_bytes(&self, count: usize, min_elem_bytes: usize) -> io::Result<()> {
        let need = count
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "array byte size overflow"))?;
        if need > self.remaining() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "unexpected EOF: need >= {need} bytes, remaining {}",
                    self.remaining()
                ),
            ));
        }
        Ok(())
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> io::Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> io::Result<i16> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> io::Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> io::Result<i64> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn f64(&mut self) -> io::Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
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
                if self.depth >= MAX_GGUF_DEPTH {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "gguf array nesting depth exceeded",
                    ));
                }
                self.depth += 1;
                let res = self.read_array(read_arr_body);
                self.depth -= 1;
                res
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

    fn read_array(&mut self, read_arr_body: bool) -> io::Result<GgufValue> {
        let elem_ty = self.u32()?;
        let n = usize::try_from(self.u64()?)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "array length overflow"))?;
        if !read_arr_body {
            match elem_ty {
                0 | 1 | 7 => {
                    let _ = self.take(n)?;
                }
                2 | 3 => {
                    self.check_min_bytes(n, 2)?;
                    let _ = self.take(n * 2)?;
                }
                4 | 5 | 6 => {
                    self.check_min_bytes(n, 4)?;
                    let _ = self.take(n * 4)?;
                }
                10 | 11 | 12 => {
                    self.check_min_bytes(n, 8)?;
                    let _ = self.take(n * 8)?;
                }
                8 => {
                    self.check_min_bytes(n, 8)?;
                    for _ in 0..n {
                        let _ = self.str()?;
                    }
                }
                9 => {
                    self.check_min_bytes(n, 12)?;
                    for _ in 0..n {
                        let _ = self.value(9, false)?;
                    }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown gguf array element type {elem_ty}"),
                    ));
                }
            }
            return Ok(GgufValue::Array(GgufArray::Nested(Vec::new())));
        }
        let arr = match elem_ty {
            0 => GgufArray::U8(self.take(n)?.to_vec()),
            1 => GgufArray::I8(self.take(n)?.iter().map(|&b| b as i8).collect()),
            2 => {
                self.check_min_bytes(n, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.u16()?);
                }
                GgufArray::U16(v)
            }
            3 => {
                self.check_min_bytes(n, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.i16()?);
                }
                GgufArray::I16(v)
            }
            4 => {
                self.check_min_bytes(n, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.u32()?);
                }
                GgufArray::U32(v)
            }
            5 => {
                self.check_min_bytes(n, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.i32()?);
                }
                GgufArray::I32(v)
            }
            6 => {
                self.check_min_bytes(n, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.f32()?);
                }
                GgufArray::F32(v)
            }
            7 => GgufArray::Bool(self.take(n)?.iter().map(|&b| b != 0).collect()),
            8 => {
                self.check_min_bytes(n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.str()?);
                }
                GgufArray::String(v)
            }
            9 => {
                self.check_min_bytes(n, 12)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(9, true)?);
                }
                GgufArray::Nested(v)
            }
            10 => {
                self.check_min_bytes(n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.u64()?);
                }
                GgufArray::U64(v)
            }
            11 => {
                self.check_min_bytes(n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.i64()?);
                }
                GgufArray::I64(v)
            }
            12 => {
                self.check_min_bytes(n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.f64()?);
                }
                GgufArray::F64(v)
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown gguf array element type {elem_ty}"),
                ));
            }
        };
        Ok(GgufValue::Array(arr))
    }
}

pub fn resolve_split_shards(first_path: &Path) -> io::Result<Vec<PathBuf>> {
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid GGUF filename"))?;
    if let Some(stem) = fname.strip_suffix(".gguf") {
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
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if total == 0 || total > MAX_GGUF_SHARDS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("invalid GGUF split shard count {total}"),
                    ));
                }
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
fn align_up(pos: usize, align: usize) -> io::Result<usize> {
    if align == 0 || !align.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GGUF alignment {align} (must be power of two)"),
        ));
    }
    if align == 1 {
        Ok(pos)
    } else {
        pos.checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "align_up overflow"))
    }
}

const DEFAULT_NO_MMAP_LIMIT_BYTES: usize = 64usize << 30;

fn env_no_mmap_limit_bytes() -> Option<usize> {
    std::env::var("TI_GGUF_NO_MMAP_GIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|gib| gib.saturating_mul(1usize << 30))
}

fn unescape_mountinfo_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let d0 = bytes[i + 1];
            let d1 = bytes[i + 2];
            let d2 = bytes[i + 3];
            if (b'0'..=b'3').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let val = ((d0 - b'0') * 64) + ((d1 - b'0') * 8) + (d2 - b'0');
                out.push(val);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn mount_opts_is_dax(mount_opts: &str, super_opts: &str) -> bool {
    let mut has_always = false;
    for opt in mount_opts.split(',').chain(super_opts.split(',')) {
        match opt {
            "dax=never" | "dax=inode" => return false,
            "dax" | "dax=always" => has_always = true,
            _ => {}
        }
    }
    has_always
}

pub fn parse_mountinfo_is_dax(mountinfo: &str, path: &Path) -> bool {
    let Some(raw_target) = path.to_str() else {
        return false;
    };
    if !raw_target.starts_with('/') {
        return false;
    }
    let trimmed = raw_target.trim_end_matches('/');
    let target = if trimmed.is_empty() { "/" } else { trimmed };

    let mut best_len = 0usize;
    let mut best_is_dax = false;
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let mut lfields = left.split_ascii_whitespace();
        let _mount_id = lfields.next();
        let _parent_id = lfields.next();
        let _dev = lfields.next();
        let _root = lfields.next();
        let Some(mp_raw) = lfields.next() else {
            continue;
        };
        let Some(mount_opts) = lfields.next() else {
            continue;
        };
        let mut rfields = right.split_ascii_whitespace();
        let _fs_type = rfields.next();
        let _source = rfields.next();
        let super_opts = rfields.next().unwrap_or("");

        let mp_unescaped = unescape_mountinfo_field(mp_raw);
        let mp_trimmed = mp_unescaped.trim_end_matches('/');
        let mp = if mp_trimmed.is_empty() {
            "/"
        } else {
            mp_trimmed
        };
        let matched_len = if mp == "/" {
            1usize
        } else if target == mp {
            mp.len()
        } else if target.len() > mp.len()
            && target.starts_with(mp)
            && target.as_bytes()[mp.len()] == b'/'
        {
            mp.len()
        } else {
            continue;
        };
        if matched_len >= best_len {
            best_len = matched_len;
            best_is_dax = mount_opts_is_dax(mount_opts, super_opts);
        }
    }
    best_is_dax
}

pub fn path_is_fsdax(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| {
            if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
                if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                    return canon_parent.join(name);
                }
            }
            path.to_path_buf()
        });
        match std::fs::read_to_string("/proc/self/mountinfo") {
            Ok(text) => parse_mountinfo_is_dax(&text, &resolved),
            Err(_) => false,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

#[allow(clippy::type_complexity)]
fn parse_shard_header(
    buf: &[u8],
    spath: &Path,
    shard_idx: usize,
    file_len: usize,
) -> io::Result<(
    BTreeMap<String, GgufValue>,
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
    let kv_count_usize = usize::try_from(kv_count)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "kv_count overflow"))?;
    let tensor_count_usize = usize::try_from(tensor_count)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "tensor_count overflow"))?;
    cur.check_min_bytes(kv_count_usize, 12)?;

    let mut local_meta = BTreeMap::new();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..kv_count_usize {
        let key = cur.str()?;
        let vty = cur.u32()?;
        let keep_full = shard_idx == 0 || key == "general.alignment";
        let val = cur.value(vty, keep_full)?;
        if key == "general.alignment" {
            if let Some(a) = val.as_u64() {
                let parsed = usize::try_from(a).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "general.alignment overflow")
                })?;
                if parsed == 0 || !parsed.is_power_of_two() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid general.alignment {parsed}"),
                    ));
                }
                alignment = parsed;
            }
        }
        if shard_idx == 0 {
            local_meta.insert(key, val);
        }
    }

    cur.check_min_bytes(tensor_count_usize, 24)?;
    let mut raw_tensors = Vec::with_capacity(tensor_count_usize);
    for _ in 0..tensor_count_usize {
        let name = cur.str()?;
        let n_dims = cur.u32()? as usize;
        if n_dims > MAX_GGUF_DIMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} has {n_dims} dims > max {MAX_GGUF_DIMS}"),
            ));
        }
        cur.check_min_bytes(n_dims, 8)?;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()?);
        }
        let ggml_type = GgmlType::from_u32(cur.u32()?)?;
        let rel_off = usize::try_from(cur.u64()?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor offset overflow")
        })?;
        let nelems = dims.iter().try_fold(1usize, |acc, &d| {
            let du = usize::try_from(d).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "tensor dim exceeds usize")
            })?;
            acc.checked_mul(du)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor nelems overflow"))
        })?;
        let nbytes = ggml_type.nbytes(nelems)?;
        raw_tensors.push((name, dims, ggml_type, rel_off, nbytes));
    }

    let data_start = align_up(cur.pos, alignment)?;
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
        match env_no_mmap_limit_bytes() {
            Some(limit) => Self::open_impl(first_shard_path, limit, false),
            None => Self::open_impl(first_shard_path, DEFAULT_NO_MMAP_LIMIT_BYTES, true),
        }
    }

    pub fn open_with_mmap_limit(first_shard_path: &Path, max_mmap_bytes: usize) -> io::Result<Self> {
        Self::open_impl(first_shard_path, max_mmap_bytes, false)
    }

    fn open_impl(
        first_shard_path: &Path,
        max_mmap_bytes: usize,
        allow_dax_bypass: bool,
    ) -> io::Result<Self> {
        let shard_paths = resolve_split_shards(first_shard_path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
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

            let is_dax = path_is_fsdax(&spath);
            let should_mmap = file_len <= max_mmap_bytes || (allow_dax_bypass && is_dax);
            let (mmap, parsed) = if should_mmap {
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
                is_dax,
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

    #[inline]
    pub fn shard_is_dax(&self, shard_idx: usize) -> bool {
        self.shards.get(shard_idx).is_some_and(|s| s.is_dax)
    }

    #[inline]
    pub fn all_shards_dax(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().all(|s| s.is_dax)
    }

    #[inline]
    pub fn any_shard_dax(&self) -> bool {
        self.shards.iter().any(|s| s.is_dax)
    }

    #[inline]
    pub fn tensor_is_dax(&self, name: &str) -> bool {
        self.tensors
            .get(name)
            .is_some_and(|info| self.shard_is_dax(info.shard_idx))
    }
}
