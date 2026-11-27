//! Minimal zero-dependency NumPy `.npy` v1.0/v2.0 FP32 reader and oracle comparison metrics.

use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct NpyTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ErrorStats {
    pub max_abs: f64,
    pub rel_l2: f64,
    pub cosine: f64,
    pub rms_ref: f64,
}

pub fn read_npy_f32(path: &Path) -> Result<NpyTensor, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    parse_npy_f32(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_npy_f32(bytes: &[u8]) -> Result<NpyTensor, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid .npy magic".to_string());
    }
    let major = bytes[6];
    let (hdr_len, hdr_off) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated v2/v3 .npy header".to_string());
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => return Err(format!("unsupported .npy version {other}")),
    };
    let data_off = hdr_off
        .checked_add(hdr_len)
        .ok_or_else(|| ".npy header len overflow".to_string())?;
    if data_off > bytes.len() {
        return Err("truncated .npy header".to_string());
    }
    let hdr = core::str::from_utf8(&bytes[hdr_off..data_off])
        .map_err(|e| format!("non-utf8 .npy header: {e}"))?;

    if !(hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'f4'") || hdr.contains("\"f4\"")) {
        return Err(format!("expected <f4 dtype in .npy header: {hdr}"));
    }
    if hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True") {
        return Err("Fortran-order .npy not supported".to_string());
    }

    let shape = parse_shape_tuple(hdr)?;
    let numel: usize = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or_else(|| "shape overflow".to_string())?;
    let expected_bytes = numel
        .checked_mul(4)
        .ok_or_else(|| "byte len overflow".to_string())?;
    let raw = &bytes[data_off..];
    if raw.len() < expected_bytes {
        return Err(format!(
            ".npy data truncated: have {} bytes, need {expected_bytes} for shape {shape:?}",
            raw.len()
        ));
    }

    let mut data = Vec::with_capacity(numel);
    for chunk in raw[..expected_bytes].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(NpyTensor { shape, data })
}

fn parse_shape_tuple(hdr: &str) -> Result<Vec<usize>, String> {
    let key_pos = hdr
        .find("'shape'")
        .or_else(|| hdr.find("\"shape\""))
        .ok_or_else(|| format!("missing 'shape' in .npy header: {hdr}"))?;
    let rest = &hdr[key_pos..];
    let open = rest.find('(').ok_or_else(|| "missing '(' in shape".to_string())?;
    let close = rest[open..]
        .find(')')
        .ok_or_else(|| "missing ')' in shape".to_string())?;
    let inner = rest[open + 1..open + close].trim();
    if inner.is_empty() {
        return Ok(vec![1]);
    }
    let mut shape = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let dim = t
            .parse::<usize>()
            .map_err(|e| format!("invalid shape dim '{t}': {e}"))?;
        shape.push(dim);
    }
    Ok(shape)
}

pub fn compare_f32(got: &[f32], reference: &[f32]) -> ErrorStats {
    assert_eq!(got.len(), reference.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut got_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        let gf = g as f64;
        let rf = r as f64;
        let d = (gf - rf).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += (gf - rf) * (gf - rf);
        ref_sq += rf * rf;
        got_sq += gf * gf;
        dot += gf * rf;
    }
    let rel_l2 = (diff_sq / (ref_sq + 1e-18)).sqrt();
    let denom = (ref_sq * got_sq).sqrt();
    let cosine = if denom > 0.0 { dot / denom } else { 1.0 };
    let rms_ref = if reference.is_empty() {
        0.0
    } else {
        (ref_sq / (reference.len() as f64)).sqrt()
    };
    ErrorStats {
        max_abs,
        rel_l2,
        cosine,
        rms_ref,
    }
}

pub fn argmax_f32(logits: &[f32]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_idx, best_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_f32_roundtrip_and_metrics() {
        let mut dict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }".to_vec();
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(b' ');
        }
        dict.push(b'\n');

        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY\x01\x00");
        buf.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        buf.extend_from_slice(&dict);
        let vals = [1.5f32, -2.25, 0.0, 42.0, 0.125, -0.5];
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let t = parse_npy_f32(&buf).unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.data, vals);

        let st = compare_f32(&t.data, &vals);
        assert_eq!(st.max_abs, 0.0);
        assert_eq!(st.rel_l2, 0.0);
        assert!((st.cosine - 1.0).abs() < 1e-12);
        assert_eq!(argmax_f32(&vals).0, 3);
    }
}
