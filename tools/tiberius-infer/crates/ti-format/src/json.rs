use std::collections::BTreeMap;

const MAX_JSON_DEPTH: usize = 128;

#[derive(Clone, Debug)]
pub enum JVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(map) => map.get(key),
            _ => None,
        }
    }

    pub fn req(&self, key: &str) -> Result<&JVal, String> {
        self.get(key)
            .ok_or_else(|| format!("manifest json: missing key '{key}'"))
    }

    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            JVal::Int(v) => Ok(*v),
            JVal::Float(v) => Ok(*v as i64),
            _ => Err("manifest json: expected integer".to_string()),
        }
    }

    pub fn as_u64(&self) -> Result<u64, String> {
        match self {
            JVal::Int(v) if *v >= 0 => Ok(*v as u64),
            JVal::Int(v) => Ok(*v as u64),
            JVal::Float(v) => Ok(*v as u64),
            _ => Err("manifest json: expected u64".to_string()),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            JVal::Float(v) => Ok(*v),
            JVal::Int(v) => Ok(*v as f64),
            _ => Err("manifest json: expected number".to_string()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            JVal::Str(s) => Ok(s.as_str()),
            _ => Err("manifest json: expected string".to_string()),
        }
    }

    pub fn as_arr(&self) -> Result<&[JVal], String> {
        match self {
            JVal::Arr(v) => Ok(v.as_slice()),
            _ => Err("manifest json: expected array".to_string()),
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
    keep_tokenizer: bool,
}

impl<'a> Parser<'a> {
    fn new(b: &'a [u8], keep_tokenizer: bool) -> Self {
        Self {
            b,
            i: 0,
            depth: 0,
            keep_tokenizer,
        }
    }

    #[inline]
    fn ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\n' | b'\r' | b'\t' => self.i += 1,
                _ => break,
            }
        }
    }

    fn value(&mut self) -> Result<JVal, String> {
        self.ws();
        if self.i >= self.b.len() {
            return Err("json: unexpected eof".to_string());
        }
        match self.b[self.i] {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(JVal::Str(self.string()?)),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(JVal::Bool(true))
                } else {
                    Err("json: bad literal".to_string())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(JVal::Bool(false))
                } else {
                    Err("json: bad literal".to_string())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(JVal::Null)
                } else {
                    Err("json: bad literal".to_string())
                }
            }
            _ => self.number(),
        }
    }

    fn skip_string(&mut self) -> Result<(), String> {
        self.i += 1;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(());
            }
            if c == b'\\' {
                self.i += 2;
                continue;
            }
            self.i += 1;
        }
        Err("json: unterminated string".to_string())
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let start = self.i;
        let mut has_escape = false;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let raw = &self.b[start..self.i];
                self.i += 1;
                if !has_escape {
                    return String::from_utf8(raw.to_vec())
                        .map_err(|e| format!("json utf8 error: {e}"));
                }
                return unescape_json_str(raw);
            }
            if c == b'\\' {
                has_escape = true;
                self.i += 2;
                continue;
            }
            self.i += 1;
        }
        Err("json: unterminated string".to_string())
    }

    fn number(&mut self) -> Result<JVal, String> {
        let start = self.i;
        let mut is_float = false;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'0'..=b'9' => self.i += 1,
                b'.' | b'e' | b'E' => {
                    is_float = true;
                    self.i += 1;
                }
                b'+' | b'-' if self.i > start => self.i += 1,
                _ => break,
            }
        }
        if self.i == start {
            return Err("json: invalid number".to_string());
        }
        let s = core::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| "json: non-utf8 number".to_string())?;
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(JVal::Int(iv));
            }
        }
        let fv = s
            .parse::<f64>()
            .map_err(|e| format!("json: bad float '{s}': {e}"))?;
        if !fv.is_finite() {
            return Err(format!("json: non-finite float '{s}'"));
        }
        Ok(JVal::Float(fv))
    }

    fn array(&mut self) -> Result<JVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("json: nesting depth limit exceeded".to_string());
        }
        self.depth += 1;
        self.i += 1;
        let mut arr = Vec::new();
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == b']' {
            self.i += 1;
            self.depth -= 1;
            return Ok(JVal::Arr(arr));
        }
        let res = loop {
            match self.value() {
                Ok(v) => arr.push(v),
                Err(e) => break Err(e),
            }
            self.ws();
            if self.i >= self.b.len() {
                break Err("json: unterminated array".to_string());
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    break Ok(JVal::Arr(arr));
                }
                _ => break Err("json: expected ',' or ']'".to_string()),
            }
        };
        self.depth -= 1;
        res
    }

    fn object(&mut self) -> Result<JVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("json: nesting depth limit exceeded".to_string());
        }
        self.depth += 1;
        self.i += 1;
        let mut map = BTreeMap::new();
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == b'}' {
            self.i += 1;
            self.depth -= 1;
            return Ok(JVal::Obj(map));
        }
        let res = loop {
            self.ws();
            if self.i >= self.b.len() || self.b[self.i] != b'"' {
                break Err("json: expected object key".to_string());
            }
            let key = match self.string() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            self.ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                break Err("json: expected ':'".to_string());
            }
            self.i += 1;
            self.ws();
            if !self.keep_tokenizer
                && (key == "tokenizer_json" || key == "chat_template")
                && self.i < self.b.len()
                && self.b[self.i] == b'"'
            {
                if let Err(e) = self.skip_string() {
                    break Err(e);
                }
            } else {
                let val = match self.value() {
                    Ok(v) => v,
                    Err(e) => break Err(e),
                };
                map.insert(key, val);
            }
            self.ws();
            if self.i >= self.b.len() {
                break Err("json: unterminated object".to_string());
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    break Ok(JVal::Obj(map));
                }
                _ => break Err("json: expected ',' or '}'".to_string()),
            }
        };
        self.depth -= 1;
        res
    }
}

fn unescape_json_str(raw: &[u8]) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] != b'\\' {
            let start = i;
            while i < raw.len() && raw[i] != b'\\' {
                i += 1;
            }
            let chunk = core::str::from_utf8(&raw[start..i])
                .map_err(|e| format!("json utf8 error: {e}"))?;
            out.push_str(chunk);
            continue;
        }
        i += 1;
        if i >= raw.len() {
            return Err("json: trailing backslash".to_string());
        }
        match raw[i] {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\x08'),
            b'f' => out.push('\x0c'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                if i + 4 >= raw.len() {
                    return Err("json: truncated \\u escape".to_string());
                }
                let hex = core::str::from_utf8(&raw[i + 1..i + 5])
                    .map_err(|_| "json: bad \\u escape".to_string())?;
                let cp = u32::from_str_radix(hex, 16)
                    .map_err(|_| "json: bad \\u hex".to_string())?;
                i += 4;
                if (0xD800..=0xDBFF).contains(&cp)
                    && i + 6 < raw.len()
                    && raw[i + 1] == b'\\'
                    && raw[i + 2] == b'u'
                {
                    let hex2 = core::str::from_utf8(&raw[i + 3..i + 7])
                        .map_err(|_| "json: bad surrogate".to_string())?;
                    let lo = u32::from_str_radix(hex2, 16)
                        .map_err(|_| "json: bad surrogate hex".to_string())?;
                    if (0xDC00..=0xDFFF).contains(&lo) {
                        i += 6;
                        let combined = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        if let Some(ch) = char::from_u32(combined) {
                            out.push(ch);
                        }
                    } else {
                        return Err("json: invalid low surrogate".to_string());
                    }
                } else if let Some(ch) = char::from_u32(cp) {
                    out.push(ch);
                }
            }
            other => return Err(format!("json: unknown escape \\{}", other as char)),
        }
        i += 1;
    }
    Ok(out)
}

pub fn parse_json(bytes: &[u8], keep_tokenizer: bool) -> Result<JVal, String> {
    let mut p = Parser::new(bytes, keep_tokenizer);
    p.value()
}
