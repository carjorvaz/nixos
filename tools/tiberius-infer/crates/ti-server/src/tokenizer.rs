//! Pure-Rust Hy4-Flash Section-0 BPE tokenizer, GPT-2 `ByteLevel` codec,
//! streaming UTF-8 decoder, and `chat_template` formatter/output parser.
//!
//! Matches `Hy4-Flash-SQ-128.strata` Section-0 `tokenizer_json` (`vocab_size = 120832`,
//! `120000..120831` `added_tokens`, `119744` `merges`, 4-step pre-tokenizer:
//! `\p{N}{1,3}`, CJK/Kana isolation, GPT-2/DeepSeek3 regex, `ByteLevel`).

use std::collections::HashMap;
use std::sync::RwLock;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};
use ti_format::StrataFile;

pub const HY4_BOS_ID: i32 = 120_000; // <｜hy_start:opensource｜>
pub const HY4_MID_ID: i32 = 120_001; // <｜hy_middle:opensource｜>
pub const HY4_PAD_ID: i32 = 120_002; // <｜hy_pad:opensource｜>
pub const HY4_EOT_ID: i32 = 120_008; // <｜hy_EOT｜>
pub const HY4_EOS_ID: i32 = 120_025; // <｜hy_end:opensource｜>
pub const HY4_THINK_OPEN_ID: i32 = 120_029;
pub const HY4_THINK_CLOSE_ID: i32 = 120_030;

pub const DSV41_BOS_ID: i32 = 0; // <｜begin▁of▁sentence｜>
pub const DSV41_EOS_ID: i32 = 1; // <｜end▁of▁sentence｜>

pub const TOK_BOS: &str = "<｜hy_start:opensource｜>";
pub const TOK_MID: &str = "<｜hy_middle:opensource｜>";
pub const TOK_EOS: &str = "<｜hy_end:opensource｜>";
pub const TOK_REASON_MODE: &str = "<｜reasoning_mode:opensource｜>";
pub const TOK_THINK_OPEN: &str = "<think:opensource>";
pub const TOK_THINK_CLOSE: &str = "</think:opensource>";
pub const TOK_TOOL_CALL_OPEN: &str = "<tool_call:opensource>";
pub const TOK_TOOL_CALL_CLOSE: &str = "</tool_call:opensource>";
pub const TOK_TOOL_CALLS_OPEN: &str = "<tool_calls:opensource>";
pub const TOK_TOOL_CALLS_CLOSE: &str = "</tool_calls:opensource>";
pub const TOK_TOOL_RESP_OPEN: &str = "<tool_response:opensource>";
pub const TOK_TOOL_RESP_CLOSE: &str = "</tool_response:opensource>";
pub const TOK_ARG_KEY_OPEN: &str = "<arg_key:opensource>";
pub const TOK_ARG_KEY_CLOSE: &str = "</arg_key:opensource>";
pub const TOK_ARG_VAL_OPEN: &str = "<arg_value:opensource>";
pub const TOK_ARG_VAL_CLOSE: &str = "</arg_value:opensource>";

pub const DSV41_TOK_BOS: &str = "<｜begin▁of▁sentence｜>";
pub const DSV41_TOK_EOS: &str = "<｜end▁of▁sentence｜>";
pub const DSV41_TOK_SYS: &str = "<｜System｜>";
pub const DSV41_TOK_USER: &str = "<｜User｜>";
pub const DSV41_TOK_ASST: &str = "<｜Assistant｜>";
pub const DSV41_THINK_OPEN: &str = "<think>";
pub const DSV41_THINK_CLOSE: &str = "</think>";
pub const DSV41_DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const DSV41_DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub const DSV41_DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke";
pub const DSV41_DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub const DSV41_DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter";
pub const DSV41_DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatDialect {
    Hy4,
    DeepSeekV41,
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    High,
    Max,
    NoThink,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::High => "high",
            ReasoningEffort::Max => "max",
            ReasoningEffort::NoThink => "no_think",
        }
    }
}

#[derive(Clone, Debug)]
struct AddedToken {
    content: String,
    id: i32,
    special: bool,
}

pub struct Hy4Tokenizer {
    id_to_piece: Vec<String>,
    is_special: Vec<bool>,
    is_added: Vec<bool>,
    piece_to_id: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
    added_by_first_byte: [Vec<AddedToken>; 256],
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    bpe_cache: RwLock<HashMap<String, Vec<i32>>>,
    pub dialect: ChatDialect,
    pub bos_id: Option<i32>,
    pub eos_id: i32,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub think_open_str: &'static str,
    pub think_close_str: &'static str,
    pub stop_tokens: Vec<i32>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut keep = [false; 256];
    for b in 33u8..=126 {
        keep[b as usize] = true;
    }
    for b in 161u8..=172 {
        keep[b as usize] = true;
    }
    for b in 174u8..=255 {
        keep[b as usize] = true;
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 0u32;
    for b in 0..=255u16 {
        let bu = b as u8;
        let ch = if keep[b as usize] {
            char::from(bu)
        } else {
            let c = char::from_u32(256 + next_extra).unwrap();
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, bu);
    }
    (byte_to_char, char_to_byte)
}

impl Hy4Tokenizer {
    pub fn from_strata(sf: &StrataFile) -> Result<Self, String> {
        let man = ti_format::parse_hy4_manifest_json(sf.manifest_json(), true)?;
        let tj = man
            .tokenizer_json
            .ok_or_else(|| "Section-0 manifest missing tokenizer_json".to_string())?;
        Self::from_tokenizer_json(&tj)
    }

    pub fn from_tokenizer_json(tok_json: &str) -> Result<Self, String> {
        let root = parse_json(tok_json.as_bytes(), true)?;
        let model = root.req("model")?;
        let vocab_obj = match model.req("vocab")? {
            JVal::Obj(m) => m,
            _ => return Err("tokenizer_json model.vocab is not an object".to_string()),
        };

        let mut max_id = 0usize;
        for v in vocab_obj.values() {
            let id = v.as_i64()?;
            if id >= 0 {
                max_id = max_id.max(id as usize);
            }
        }

        let mut added_list: Vec<AddedToken> = Vec::new();
        if let Some(JVal::Arr(arr)) = root.get("added_tokens") {
            for item in arr {
                let id = item.req("id")?.as_i64()? as i32;
                let content = item.req("content")?.as_str()?.to_string();
                let special = item
                    .get("special")
                    .and_then(|v| match v {
                        JVal::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false);
                if id >= 0 {
                    max_id = max_id.max(id as usize);
                }
                added_list.push(AddedToken {
                    content,
                    id,
                    special,
                });
            }
        }

        let n_vocab = max_id + 1;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = HashMap::with_capacity(n_vocab);

        for (k, v) in vocab_obj {
            let id = v.as_i64()? as i32;
            if id >= 0 && (id as usize) < n_vocab {
                id_to_piece[id as usize] = k.clone();
                piece_to_id.insert(k.clone(), id);
            }
        }

        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        for at in added_list {
            if at.id >= 0 && (at.id as usize) < n_vocab {
                let idx = at.id as usize;
                id_to_piece[idx] = at.content.clone();
                is_special[idx] = at.special;
                is_added[idx] = true;
                piece_to_id.insert(at.content.clone(), at.id);
            }
            if let Some(&b0) = at.content.as_bytes().first() {
                added_by_first_byte[b0 as usize].push(at);
            }
        }
        for bucket in &mut added_by_first_byte {
            bucket.sort_by(|a, b| b.content.len().cmp(&a.content.len()));
        }

        let merges_arr = model.req("merges")?.as_arr()?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            match entry {
                JVal::Arr(pair) if pair.len() == 2 => {
                    let a = pair[0].as_str()?.to_string();
                    let b = pair[1].as_str()?.to_string();
                    merges.insert((a, b), rank);
                }
                JVal::Str(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut stop_tokens = Vec::new();
        for &cand in &[HY4_EOS_ID, HY4_EOT_ID] {
            if (cand as usize) < n_vocab && !id_to_piece[cand as usize].is_empty() {
                stop_tokens.push(cand);
            }
        }
        if stop_tokens.is_empty() {
            stop_tokens.push(HY4_EOS_ID);
        }

        Ok(Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(HashMap::new()),
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens,
        })
    }

    /// Load a GPT-2 ByteLevel BPE tokenizer directly from GGUF v3 metadata
    /// (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`).
    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let tokens = model
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens string array".to_string())?;
        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err("GGUF tokenizer.ggml.tokens is empty".to_string());
        }

        let token_types: Vec<i32> = match model.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => vec![1i32; n_vocab],
        };

        let mut id_to_piece = Vec::with_capacity(n_vocab);
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = HashMap::with_capacity(n_vocab);
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());

        for (idx, piece) in tokens.iter().enumerate() {
            let id = idx as i32;
            let ty = token_types.get(idx).copied().unwrap_or(1);
            id_to_piece.push(piece.clone());
            piece_to_id.insert(piece.clone(), id);
            // GGUF token_type: 1=normal, 2=unknown, 3=control(special), 4=user_defined(added non-special)
            if (ty == 3 || ty == 4) && !piece.is_empty() {
                let special = ty == 3;
                is_special[idx] = special;
                is_added[idx] = true;
                if let Some(&b0) = piece.as_bytes().first() {
                    added_by_first_byte[b0 as usize].push(AddedToken {
                        content: piece.clone(),
                        id,
                        special,
                    });
                }
            }
        }
        for bucket in &mut added_by_first_byte {
            bucket.sort_by(|a, b| b.content.len().cmp(&a.content.len()));
        }

        let merges_slice = model
            .meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice())
            .unwrap_or(&[]);
        let mut merges = HashMap::with_capacity(merges_slice.len());
        for (rank, entry) in merges_slice.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let bos_id = model
            .meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_i32())
            .or(Some(DSV41_BOS_ID));
        let eos_id = model
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(DSV41_EOS_ID);
        let think_open_id = piece_to_id.get(DSV41_THINK_OPEN).copied();
        let think_close_id = piece_to_id.get(DSV41_THINK_CLOSE).copied();

        let mut stop_tokens = vec![eos_id];
        if let Some(&eot) = piece_to_id.get("<|EOT|>") {
            if !stop_tokens.contains(&eot) {
                stop_tokens.push(eot);
            }
        }

        Ok(Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(HashMap::new()),
            dialect: ChatDialect::DeepSeekV41,
            bos_id,
            eos_id,
            think_open_id,
            think_close_id,
            think_open_str: DSV41_THINK_OPEN,
            think_close_str: DSV41_THINK_CLOSE,
            stop_tokens,
        })
    }

    /// Minimal synthetic tokenizer for `--mock` mode & tests when no `.strata` file is open.
    pub fn mock_tokenizer() -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = 120_832usize;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = HashMap::new();
        for b in 0u8..=255 {
            let s: String = core::iter::once(byte_to_char[b as usize]).collect();
            id_to_piece[b as usize] = s.clone();
            piece_to_id.insert(s, b as i32);
        }
        let specials = [
            (HY4_BOS_ID, TOK_BOS, true),
            (HY4_MID_ID, TOK_MID, true),
            (HY4_PAD_ID, "<｜hy_pad:opensource｜>", true),
            (HY4_EOT_ID, "<｜hy_EOT｜>", true),
            (HY4_EOS_ID, TOK_EOS, true),
            (HY4_THINK_OPEN_ID, TOK_THINK_OPEN, false),
            (HY4_THINK_CLOSE_ID, TOK_THINK_CLOSE, false),
            (120_033, TOK_TOOL_CALL_OPEN, false),
            (120_034, TOK_TOOL_CALL_CLOSE, false),
            (120_039, TOK_REASON_MODE, false),
        ];
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());
        for (id, txt, sp) in specials {
            id_to_piece[id as usize] = txt.to_string();
            is_special[id as usize] = sp;
            is_added[id as usize] = true;
            piece_to_id.insert(txt.to_string(), id);
            let b0 = txt.as_bytes()[0] as usize;
            added_by_first_byte[b0].push(AddedToken {
                content: txt.to_string(),
                id,
                special: sp,
            });
        }
        for b in &mut added_by_first_byte {
            b.sort_by(|x, y| y.content.len().cmp(&x.content.len()));
        }
        Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges: HashMap::new(),
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(HashMap::new()),
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens: vec![HY4_EOS_ID, HY4_EOT_ID],
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn format_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> String {
        match self.dialect {
            ChatDialect::Hy4 => format_hy4_prompt(messages, tools, effort, add_generation_prompt),
            ChatDialect::DeepSeekV41 => {
                format_dsv41_prompt(messages, tools, effort, add_generation_prompt)
            }
        }
    }

    pub fn parse_completion(&self, raw: &str, started_in_think: bool) -> ParsedCompletion {
        match self.dialect {
            ChatDialect::Hy4 => parse_assistant_completion(raw, started_in_think),
            ChatDialect::DeepSeekV41 => parse_dsv41_completion(raw, started_in_think),
        }
    }

    pub fn is_tool_call_marker(&self, piece: &str, raw_full: &str) -> bool {
        match self.dialect {
            ChatDialect::Hy4 => piece.contains(TOK_TOOL_CALL_OPEN),
            ChatDialect::DeepSeekV41 => {
                piece.contains(DSV41_DSML_CALLS_OPEN) || raw_full.contains(DSV41_DSML_CALLS_OPEN)
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                if bos >= 0 && (bos as usize) < self.id_to_piece.len() {
                    out.push(bos);
                }
            }
        }
        let b = text.as_bytes();
        let mut i = 0usize;
        let mut plain_start = 0usize;
        while i < b.len() {
            let bucket = &self.added_by_first_byte[b[i] as usize];
            let mut matched: Option<&AddedToken> = None;
            for cand in bucket {
                if b[i..].starts_with(cand.content.as_bytes()) {
                    matched = Some(cand);
                    break;
                }
            }
            if let Some(at) = matched {
                if i > plain_start {
                    self.encode_plain(&text[plain_start..i], &mut out);
                }
                out.push(at.id);
                i += at.content.len();
                plain_start = i;
            } else {
                let ch_len = utf8_char_len(b[i]);
                i = (i + ch_len).min(b.len());
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    fn encode_plain(&self, s: &str, out: &mut Vec<i32>) {
        // Step 1: Split \p{N}{1,3} (Isolated)
        // Step 2: Split [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+ (Isolated)
        // Step 3: Split DeepSeek/GPT-2 regex (Isolated)
        // Step 4: ByteLevel + BPE
        for seg1 in split_numbers_1_to_3(s) {
            for seg2 in split_cjk_kana(seg1) {
                for piece in split_step3_regex(seg2) {
                    if piece.is_empty() {
                        continue;
                    }
                    let mut byte_level = String::with_capacity(piece.len() * 2);
                    for &byte in piece.as_bytes() {
                        byte_level.push(self.byte_to_char[byte as usize]);
                    }
                    if let Some(cached) = self.bpe_cache.read().ok().and_then(|g| g.get(&byte_level).cloned()) {
                        out.extend_from_slice(&cached);
                        continue;
                    }
                    let ids = self.bpe_encode_word(&byte_level);
                    if byte_level.len() <= 128 {
                        if let Ok(mut g) = self.bpe_cache.write() {
                            if g.len() < 65_536 {
                                g.insert(byte_level, ids.clone());
                            }
                        }
                    }
                    out.extend_from_slice(&ids);
                }
            }
        }
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<i32> {
        if let Some(&id) = self.piece_to_id.get(word) {
            return vec![id];
        }
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if parts.is_empty() {
            return Vec::new();
        }
        while parts.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(parts.len() - 1) {
                if let Some(&rank) = self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((parts[i].clone(), parts[i + 1].clone()));
                    }
                }
            }
            let Some((la, lb)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == la && parts[i + 1] == lb {
                    let mut merged = String::with_capacity(la.len() + lb.len());
                    merged.push_str(&la);
                    merged.push_str(&lb);
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(parts[i].clone());
                    i += 1;
                }
            }
            parts = next;
        }
        let mut out = Vec::with_capacity(parts.len());
        for p in parts {
            if let Some(&id) = self.piece_to_id.get(&p) {
                out.push(id);
            } else {
                for ch in p.chars() {
                    let single = ch.to_string();
                    if let Some(&id) = self.piece_to_id.get(&single) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub fn token_bytes(&self, id: i32, skip_special_tokens: bool) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return Vec::new();
        }
        let idx = id as usize;
        if skip_special_tokens && self.is_special[idx] {
            return Vec::new();
        }
        let piece = &self.id_to_piece[idx];
        if self.is_added[idx] {
            return piece.as_bytes().to_vec();
        }
        let mut raw = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                raw.push(b);
            } else {
                let mut tmp = [0u8; 4];
                raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        raw
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            bytes.extend_from_slice(&self.token_bytes(id, skip_special_tokens));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental UTF-8 safe streaming decoder across token boundaries (prevents U+FFFD splits on CJK).
#[derive(Default)]
pub struct StreamUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamUtf8Decoder {
    pub fn push_token(&mut self, tok: &Hy4Tokenizer, id: i32, skip_special: bool) -> String {
        let mut bytes = tok.token_bytes(id, skip_special);
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.append(&mut bytes);
        match core::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let out = core::str::from_utf8(&self.pending[..valid])
                    .unwrap_or("")
                    .to_string();
                if e.error_len().is_some() {
                    // Invalid sequence: emit replacement & drop bad byte
                    let mut res = out;
                    res.push('\u{FFFD}');
                    self.pending.drain(..=valid);
                    res
                } else {
                    self.pending.drain(..valid);
                    out
                }
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[inline]
fn utf8_char_len(b0: u8) -> usize {
    if b0 < 0x80 {
        1
    } else if b0 & 0xE0 == 0xC0 {
        2
    } else if b0 & 0xF0 == 0xE0 {
        3
    } else {
        4
    }
}

fn split_numbers_1_to_3(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut text_start = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some(&(idx, ch)) = iter.peek() {
        if ch.is_numeric() {
            if idx > text_start {
                out.push(&s[text_start..idx]);
            }
            let num_start = idx;
            let mut end = idx;
            for _ in 0..3 {
                if let Some(&(ci, c)) = iter.peek() {
                    if c.is_numeric() {
                        end = ci + c.len_utf8();
                        iter.next();
                        continue;
                    }
                }
                break;
            }
            out.push(&s[num_start..end]);
            text_start = end;
        } else {
            iter.next();
        }
    }
    if text_start < s.len() {
        out.push(&s[text_start..]);
    }
    out
}

#[inline]
fn is_cjk_or_kana(c: char) -> bool {
    ('\u{4e00}'..='\u{9fa5}').contains(&c)
        || ('\u{3040}'..='\u{309f}').contains(&c)
        || ('\u{30a0}'..='\u{30ff}').contains(&c)
}

fn split_cjk_kana(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_cjk = false;
    for (idx, ch) in s.char_indices() {
        let c = is_cjk_or_kana(ch);
        if idx == 0 {
            in_cjk = c;
        } else if c != in_cjk {
            out.push(&s[start..idx]);
            start = idx;
            in_cjk = c;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

#[inline]
fn is_ascii_punct_branch1(c: char) -> bool {
    matches!(
        c,
        '!' | '"' | '#' | '$' | '%' | '&' | '\'' | '(' | ')' | '*' | '+' | ',' | '-' | '.' | '/'
            | ':' | ';' | '<' | '=' | '>' | '?' | '@' | '[' | '\\' | ']' | '^' | '_' | '`' | '{'
            | '|' | '}' | '~'
    )
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    ('\u{0300}'..='\u{036f}').contains(&c)
        || ('\u{1ab0}'..='\u{1aff}').contains(&c)
        || ('\u{1dc0}'..='\u{1dff}').contains(&c)
        || ('\u{20d0}'..='\u{20ff}').contains(&c)
        || ('\u{fe20}'..='\u{fe2f}').contains(&c)
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

#[inline]
fn is_punct_or_sym(c: char) -> bool {
    c.is_ascii_punctuation()
        || (!c.is_alphanumeric() && !c.is_whitespace() && !c.is_control() && !is_combining_mark(c))
}

fn split_step3_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut gap_start = 0usize;

    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let (_, c0) = chars.next().unwrap();
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));

        // 1. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        let mut matched_end: Option<usize> = None;
        if is_ascii_punct_branch1(c0) {
            if let Some((p1, c1)) = c1_opt {
                if c1.is_ascii_alphabetic() {
                    let mut e = p1 + c1.len_utf8();
                    while e < bytes.len() && bytes[e].is_ascii_alphabetic() {
                        e += 1;
                    }
                    matched_end = Some(e);
                }
            }
        }

        // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if matched_end.is_none() {
            if is_letter_or_mark(c0) {
                let mut e = i + c0.len_utf8();
                for (off, ch) in s[e..].char_indices() {
                    if !is_letter_or_mark(ch) {
                        e += off;
                        break;
                    }
                    if e + off + ch.len_utf8() == s.len() {
                        e = s.len();
                    }
                }
                matched_end = Some(e);
            } else if c0 != '\r' && c0 != '\n' && !is_punct_or_sym(c0) {
                if let Some((p1, c1)) = c1_opt {
                    if is_letter_or_mark(c1) {
                        let mut e = p1 + c1.len_utf8();
                        for (off, ch) in s[e..].char_indices() {
                            if !is_letter_or_mark(ch) {
                                e += off;
                                break;
                            }
                            if e + off + ch.len_utf8() == s.len() {
                                e = s.len();
                            }
                        }
                        matched_end = Some(e);
                    }
                }
            }
        }

        // 3.  ?[\p{P}\p{S}]+[\r\n]*
        if matched_end.is_none() {
            let p_start = if c0 == ' ' {
                c1_opt.filter(|(_, c1)| is_punct_or_sym(*c1)).map(|(p1, _)| p1)
            } else if is_punct_or_sym(c0) {
                Some(i)
            } else {
                None
            };
            if let Some(ps) = p_start {
                let mut e = s.len();
                for (off, ch) in s[ps..].char_indices() {
                    if !is_punct_or_sym(ch) {
                        e = ps + off;
                        break;
                    }
                }
                while e < bytes.len() && (bytes[e] == b'\r' || bytes[e] == b'\n') {
                    e += 1;
                }
                matched_end = Some(e);
            }
        }

        // 4. \s*[\r\n]+ | 5. \s+(?!\S) | 6. \s+
        if matched_end.is_none() && c0.is_whitespace() {
            let mut ws_end = s.len();
            let mut last_nl_end: Option<usize> = None;
            let mut last_ws_start = i;
            for (off, ch) in rem.char_indices() {
                if !ch.is_whitespace() {
                    ws_end = i + off;
                    break;
                }
                last_ws_start = i + off;
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(i + off + ch.len_utf8());
                }
            }
            if let Some(nle) = last_nl_end {
                matched_end = Some(nle);
            } else if ws_end == s.len() {
                matched_end = Some(ws_end);
            } else if last_ws_start > i {
                // \s+(?!\S) leaves trailing single space for next token
                matched_end = Some(last_ws_start);
            } else {
                matched_end = Some(ws_end);
            }
        }

        if let Some(end) = matched_end {
            if i > gap_start {
                out.push(&s[gap_start..i]);
            }
            out.push(&s[i..end]);
            i = end;
            gap_start = end;
        } else {
            i += c0.len_utf8();
        }
    }
    if gap_start < s.len() {
        out.push(&s[gap_start..]);
    }
    out
}

/// Format OpenAI/Anthropic chat messages into Hy4 prompt string + tokenize.
pub fn format_hy4_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    let mut idx = 0usize;
    let mut sys_body = String::new();
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_body.push_str(&first.content);
            idx = 1;
        }
    }
    if !tools.is_empty() {
        if !sys_body.is_empty() {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            sys_body.push_str(&format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}\n",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() { "{}" } else { &t.parameters_json },
            ));
        }
        sys_body.push_str("</tools>\n\nFor each function call, return a json object or XML tag with function name and arguments within <tool_call:opensource>...</tool_call:opensource> tags:\n<tool_call:opensource>fn_name<arg_key:opensource>arg</arg_key:opensource><arg_value:opensource>val</arg_value:opensource></tool_call:opensource>");
    }
    if !sys_body.is_empty() {
        sys_body.push('\n');
    }
    sys_body.push_str(TOK_REASON_MODE);
    sys_body.push_str("reasoning_effort:");
    sys_body.push_str(effort.as_str());

    out.push_str(TOK_BOS);
    out.push_str("system");
    out.push_str(TOK_MID);
    out.push_str(&sys_body);
    out.push_str(TOK_EOS);

    let last_user_idx = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
    while idx < messages.len() {
        let m = &messages[idx];
        match m.role.as_str() {
            "user" => {
                out.push_str(TOK_BOS);
                out.push_str("user");
                out.push_str(TOK_MID);
                out.push_str(&m.content);
                out.push_str(TOK_EOS);
            }
            "assistant" => {
                out.push_str(TOK_BOS);
                out.push_str("assistant");
                out.push_str(TOK_MID);
                out.push_str(TOK_THINK_OPEN);
                if idx > last_user_idx {
                    if let Some(rc) = &m.reasoning_content {
                        out.push_str(rc);
                    }
                }
                out.push_str(TOK_THINK_CLOSE);
                out.push_str(&m.content);
                if !m.tool_calls.is_empty() {
                    if m.tool_calls.len() > 1 {
                        out.push_str(TOK_TOOL_CALLS_OPEN);
                    }
                    for tc in &m.tool_calls {
                        out.push_str(TOK_TOOL_CALL_OPEN);
                        out.push_str(&tc.name);
                        if let Ok(JVal::Obj(args)) = parse_json(tc.arguments_json.as_bytes(), true) {
                            let mut sorted_args: Vec<(String, JVal)> = args.into_iter().collect();
                            sorted_args.sort_by(|a, b| a.0.cmp(&b.0));
                            for (k, v) in sorted_args {
                                out.push_str(TOK_ARG_KEY_OPEN);
                                out.push_str(&k);
                                out.push_str(TOK_ARG_KEY_CLOSE);
                                out.push_str(TOK_ARG_VAL_OPEN);
                                match v {
                                    JVal::Str(s) => out.push_str(&s),
                                    JVal::Int(n) => out.push_str(&n.to_string()),
                                    JVal::Float(f) => out.push_str(&f.to_string()),
                                    JVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                                    JVal::Null => out.push_str("null"),
                                    _ => out.push_str(&tc.arguments_json),
                                }
                                out.push_str(TOK_ARG_VAL_CLOSE);
                            }
                        } else if !tc.arguments_json.is_empty() {
                            out.push_str(&tc.arguments_json);
                        }
                        out.push_str(TOK_TOOL_CALL_CLOSE);
                    }
                    if m.tool_calls.len() > 1 {
                        out.push_str(TOK_TOOL_CALLS_CLOSE);
                    }
                }
                out.push_str(TOK_EOS);
            }
            "tool" => {
                out.push_str(TOK_BOS);
                out.push_str("user");
                out.push_str(TOK_MID);
                out.push_str(TOK_TOOL_RESP_OPEN);
                out.push_str(&m.content);
                out.push_str(TOK_TOOL_RESP_CLOSE);
                out.push_str(TOK_EOS);
            }
            other => {
                out.push_str(TOK_BOS);
                out.push_str(other);
                out.push_str(TOK_MID);
                out.push_str(&m.content);
                out.push_str(TOK_EOS);
            }
        }
        idx += 1;
    }

    if add_generation_prompt {
        out.push_str(TOK_BOS);
        out.push_str("assistant");
        out.push_str(TOK_MID);
        out.push_str(TOK_THINK_OPEN);
        if effort == ReasoningEffort::NoThink {
            out.push_str(TOK_THINK_CLOSE);
        }
    }
    out
}

/// Format OpenAI/Anthropic chat messages into the DeepSeek-V4.1 GGUF chat template.
pub fn format_dsv41_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let is_thinking = effort != ReasoningEffort::NoThink;
    let budget = match effort {
        ReasoningEffort::Max => 100,
        ReasoningEffort::High => 75,
        ReasoningEffort::NoThink => 0,
    };

    let mut out = String::new();
    out.push_str(DSV41_TOK_BOS);

    let mut idx = 0usize;
    let mut sys_body = String::new();
    if is_thinking {
        sys_body.push_str(&format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ));
    }
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_body.push_str(&first.content);
            idx = 1;
        }
    }
    if !tools.is_empty() {
        if !sys_body.is_empty() && !sys_body.ends_with("\n\n") {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str(
            "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n\
             <｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"$TOOL_NAME\">\n\
             <｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n\
             ...\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>\n\n\
             String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
             If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
             Otherwise, output directly after </think> with tool calls or final response.\n\n\
             ### Available Tool Schemas\n\n",
        );
        for t in tools {
            sys_body.push_str(&format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}\n",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            ));
        }
    }
    if !sys_body.is_empty() {
        out.push_str(DSV41_TOK_SYS);
        out.push_str(&sys_body);
    }

    let last_user_idx = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let keep_prev_thinking = !tools.is_empty();
    while idx < messages.len() {
        let m = &messages[idx];
        match m.role.as_str() {
            "system" => {
                out.push_str(DSV41_TOK_SYS);
                out.push_str(&m.content);
            }
            "user" => {
                out.push_str(DSV41_TOK_USER);
                out.push_str(&m.content);
            }
            "assistant" => {
                out.push_str(DSV41_TOK_ASST);
                if is_thinking && (keep_prev_thinking || idx > last_user_idx) {
                    out.push_str(DSV41_THINK_OPEN);
                    if let Some(rc) = &m.reasoning_content {
                        out.push_str(rc);
                    }
                    out.push_str(DSV41_THINK_CLOSE);
                } else {
                    out.push_str(DSV41_THINK_CLOSE);
                }
                out.push_str(&m.content);
                if !m.tool_calls.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(DSV41_DSML_CALLS_OPEN);
                    out.push('\n');
                    for tc in &m.tool_calls {
                        out.push_str("<｜DSML｜ invoke name=\"");
                        out.push_str(&tc.name);
                        out.push_str("\">\n");
                        if let Ok(JVal::Obj(args)) = parse_json(tc.arguments_json.as_bytes(), true)
                        {
                            let mut sorted_args: Vec<(String, JVal)> = args.into_iter().collect();
                            sorted_args.sort_by(|a, b| a.0.cmp(&b.0));
                            for (k, v) in sorted_args {
                                let (is_str, val_s) = match v {
                                    JVal::Str(s) => (true, s),
                                    other => (false, jval_to_json(&other)),
                                };
                                out.push_str("<｜DSML｜ parameter name=\"");
                                out.push_str(&k);
                                out.push_str("\" string=\"");
                                out.push_str(if is_str { "true" } else { "false" });
                                out.push_str("\">");
                                out.push_str(&val_s);
                                out.push_str(DSV41_DSML_PARAM_CLOSE);
                                out.push('\n');
                            }
                        }
                        out.push_str(DSV41_DSML_INVOKE_CLOSE);
                        out.push('\n');
                    }
                    out.push_str(DSV41_DSML_CALLS_CLOSE);
                }
                out.push_str(DSV41_TOK_EOS);
            }
            "tool" => {
                out.push_str(DSV41_TOK_USER);
                out.push_str("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>");
                out.push_str(&m.content);
                out.push_str("<｜tool▁output▁end｜><｜tool▁outputs▁end｜>");
            }
            _ => {
                out.push_str(DSV41_TOK_USER);
                out.push_str(&m.content);
            }
        }
        idx += 1;
    }

    if add_generation_prompt {
        out.push_str(DSV41_TOK_ASST);
        if is_thinking {
            out.push_str(DSV41_THINK_OPEN);
        } else {
            out.push_str(DSV41_THINK_CLOSE);
        }
    }
    out
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

/// Parse `<think>...</think>` and `<｜DSML｜ calls>` blocks from DeepSeek-V4.1 assistant output.
pub fn parse_dsv41_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = raw.strip_prefix(DSV41_THINK_OPEN).unwrap_or(raw);
    let after_think = if started_in_think || raw.contains(DSV41_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(DSV41_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.to_string();
            ""
        }
    } else {
        work.strip_prefix(DSV41_THINK_CLOSE).unwrap_or(work)
    };

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = after_think[pos..].find(DSV41_DSML_CALLS_OPEN) {
        text_buf.push_str(&after_think[pos..pos + rel]);
        let calls_start = pos + rel + DSV41_DSML_CALLS_OPEN.len();
        let Some(calls_end_rel) = after_think[calls_start..].find(DSV41_DSML_CALLS_CLOSE) else {
            text_buf.push_str(&after_think[pos + rel..]);
            pos = after_think.len();
            break;
        };
        let calls_body = &after_think[calls_start..calls_start + calls_end_rel];
        let mut ipos = 0usize;
        while let Some(irel) = calls_body[ipos..].find(DSV41_DSML_INVOKE_PREFIX) {
            let tag_start = ipos + irel;
            let Some(gt) = calls_body[tag_start..].find('>') else {
                break;
            };
            let open_tag = &calls_body[tag_start..tag_start + gt];
            let name = extract_xml_attr(open_tag, "name")
                .unwrap_or("unknown")
                .to_string();
            let body_start = tag_start + gt + 1;
            let Some(end_rel) = calls_body[body_start..].find(DSV41_DSML_INVOKE_CLOSE) else {
                break;
            };
            let inv_body = &calls_body[body_start..body_start + end_rel];
            let mut args = Vec::new();
            let mut ppos = 0usize;
            while let Some(prel) = inv_body[ppos..].find(DSV41_DSML_PARAM_PREFIX) {
                let pt_start = ppos + prel;
                let Some(pgt) = inv_body[pt_start..].find('>') else {
                    break;
                };
                let ptag = &inv_body[pt_start..pt_start + pgt];
                let pname = extract_xml_attr(ptag, "name").unwrap_or("arg");
                let is_str = extract_xml_attr(ptag, "string").unwrap_or("true") == "true";
                let pv_start = pt_start + pgt + 1;
                let Some(pv_end) = inv_body[pv_start..].find(DSV41_DSML_PARAM_CLOSE) else {
                    break;
                };
                let raw_val = &inv_body[pv_start..pv_start + pv_end];
                let val_json = if is_str {
                    json_escape(raw_val)
                } else {
                    let tr = raw_val.trim();
                    if tr.is_empty() {
                        "null".to_string()
                    } else {
                        tr.to_string()
                    }
                };
                args.push(format!("{}:{}", json_escape(pname), val_json));
                ppos = pv_start + pv_end + DSV41_DSML_PARAM_CLOSE.len();
            }
            call_seq += 1;
            out.tool_calls.push(ToolCall {
                id: format!("call_{call_seq}"),
                name,
                arguments_json: format!("{{{}}}", args.join(",")),
            });
            ipos = body_start + end_rel + DSV41_DSML_INVOKE_CLOSE.len();
        }
        pos = calls_start + calls_end_rel + DSV41_DSML_CALLS_CLOSE.len();
    }
    text_buf.push_str(&after_think[pos..]);
    out.content = text_buf.trim().to_string();
    out
}

#[derive(Clone, Debug, Default)]
pub struct ParsedCompletion {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Parse `<think:opensource>...</think:opensource>` and `<tool_call:opensource>` blocks from
/// raw assistant output (remembering generation prompt often starts *inside* `<think:opensource>`).
pub fn parse_assistant_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = if let Some(rest) = raw.strip_prefix(TOK_THINK_OPEN) {
        rest
    } else {
        raw
    };
    let after_think = if started_in_think || raw.contains(TOK_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(TOK_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.to_string();
            ""
        }
    } else {
        work
    };

    // Strip any wrapping <tool_calls:opensource>...</tool_calls:opensource>
    let cleaned = after_think
        .replace(TOK_TOOL_CALLS_OPEN, "")
        .replace(TOK_TOOL_CALLS_CLOSE, "");

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = cleaned[pos..].find(TOK_TOOL_CALL_OPEN) {
        text_buf.push_str(&cleaned[pos..pos + rel]);
        let call_start = pos + rel + TOK_TOOL_CALL_OPEN.len();
        if let Some(end_rel) = cleaned[call_start..].find(TOK_TOOL_CALL_CLOSE) {
            let block = &cleaned[call_start..call_start + end_rel];
            call_seq += 1;
            out.tool_calls.push(parse_tool_call_block(block, call_seq));
            pos = call_start + end_rel + TOK_TOOL_CALL_CLOSE.len();
        } else {
            text_buf.push_str(&cleaned[pos + rel..]);
            pos = cleaned.len();
            break;
        }
    }
    text_buf.push_str(&cleaned[pos..]);
    let trimmed = text_buf.trim().to_string();
    out.content = trimmed;
    out
}

fn parse_tool_call_block(block: &str, seq: usize) -> ToolCall {
    let b = block.trim();
    // Format A: JSON `{"name":"...","arguments":{...}}`
    if b.starts_with('{') {
        if let Ok(JVal::Obj(obj)) = parse_json(b.as_bytes(), true) {
            let name = obj
                .get("name")
                .and_then(|v| v.as_str().ok())
                .unwrap_or("unknown")
                .to_string();
            let args_json = match obj.get("arguments") {
                Some(JVal::Str(s)) => s.clone(),
                Some(v) => jval_to_json(v),
                None => "{}".to_string(),
            };
            return ToolCall {
                id: format!("call_{seq}"),
                name,
                arguments_json: args_json,
            };
        }
    }
    // Format B: Hy4 XML `fn_name<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource>`
    let first_key = b.find(TOK_ARG_KEY_OPEN).unwrap_or(b.len());
    let name = b[..first_key].trim().to_string();
    let mut args = Vec::new();
    let mut cur = first_key;
    while let Some(ks) = b[cur..].find(TOK_ARG_KEY_OPEN) {
        let k_start = cur + ks + TOK_ARG_KEY_OPEN.len();
        let Some(ke) = b[k_start..].find(TOK_ARG_KEY_CLOSE) else {
            break;
        };
        let key = b[k_start..k_start + ke].trim();
        let after_k = k_start + ke + TOK_ARG_KEY_CLOSE.len();
        let Some(vs) = b[after_k..].find(TOK_ARG_VAL_OPEN) else {
            break;
        };
        let v_start = after_k + vs + TOK_ARG_VAL_OPEN.len();
        let Some(ve) = b[v_start..].find(TOK_ARG_VAL_CLOSE) else {
            break;
        };
        let val_raw = b[v_start..v_start + ve].trim();
        let val_json = if val_raw.starts_with('{')
            || val_raw.starts_with('[')
            || val_raw == "true"
            || val_raw == "false"
            || val_raw == "null"
            || val_raw.parse::<f64>().is_ok()
        {
            val_raw.to_string()
        } else {
            json_escape(val_raw)
        };
        args.push(format!("{}:{}", json_escape(key), val_json));
        cur = v_start + ve + TOK_ARG_VAL_CLOSE.len();
    }
    ToolCall {
        id: format!("call_{seq}"),
        name: if name.is_empty() {
            "unknown".to_string()
        } else {
            name
        },
        arguments_json: format!("{{{}}}", args.join(",")),
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_schema_key_rank(k: &str) -> u8 {
    match k {
        "type" => 0,
        "name" => 1,
        "description" => 2,
        "properties" => 3,
        "items" => 4,
        "enum" => 5,
        "required" => 6,
        _ => 7,
    }
}

pub fn jval_to_json(v: &JVal) -> String {
    match v {
        JVal::Null => "null".to_string(),
        JVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JVal::Int(n) => n.to_string(),
        JVal::Float(f) => format!("{f}"),
        JVal::Str(s) => json_escape(s),
        JVal::Arr(arr) => {
            let items: Vec<String> = arr.iter().map(jval_to_json).collect();
            format!("[{}]", items.join(","))
        }
        JVal::Obj(map) => {
            let mut entries: Vec<(&String, &JVal)> = map.iter().collect();
            entries.sort_by(|(ka, _), (kb, _)| {
                json_schema_key_rank(ka)
                    .cmp(&json_schema_key_rank(kb))
                    .then_with(|| ka.cmp(kb))
            });
            let items: Vec<String> = entries
                .into_iter()
                .map(|(k, val)| format!("{}:{}", json_escape(k), jval_to_json(val)))
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_pretokenizer_and_utf8_streaming_roundtrip() {
        let mini_json = r#"{
            "added_tokens": [
                {"id": 120000, "content": "<｜hy_start:opensource｜>", "special": true},
                {"id": 120025, "content": "<｜hy_end:opensource｜>", "special": true},
                {"id": 120029, "content": "<think:opensource>", "special": false},
                {"id": 120030, "content": "</think:opensource>", "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
                    "he": 8, "ll": 9, "hel": 10, "hell": 11, "hello": 12,
                    "Ġw": 13, "or": 14, "ld": 15, "Ġwor": 16, "Ġworld": 17,
                    "1": 18, "2": 19, "3": 20, "4": 21,
                    "å": 22, "¥": 23, "½": 24, "ç": 25, "¨": 26, "ĭ": 27,
                    "123": 28
                },
                "merges": [
                    ["h", "e"], ["l", "l"], ["he", "l"], ["hel", "l"], ["hell", "o"],
                    ["Ġ", "w"], ["o", "r"], ["l", "d"], ["Ġw", "or"], ["Ġwor", "ld"]
                ]
            }
        }"#;
        let tok = Hy4Tokenizer::from_tokenizer_json(mini_json).unwrap();
        let ids = tok.encode("<think:opensource>hello world", true);
        assert_eq!(ids, vec![HY4_BOS_ID, HY4_THINK_OPEN_ID, 12, 17]);
        assert_eq!(tok.decode(&ids, false), "<｜hy_start:opensource｜><think:opensource>hello world");
        assert_eq!(tok.decode(&ids, true), "<think:opensource>hello world");

        // Numbers split 1..3
        assert_eq!(split_numbers_1_to_3("abc1234xyz"), vec!["abc", "123", "4", "xyz"]);
        // CJK split isolated
        assert_eq!(split_cjk_kana("好的，hello"), vec!["好的", "，hello"]);

        // Streaming UTF-8 decoder must hold partial 3-byte char '好' ([0xE5, 0xA5, 0xBD] -> 22,23,24)
        let mut dec = StreamUtf8Decoder::default();
        assert_eq!(dec.push_token(&tok, 22, false), "");
        assert_eq!(dec.push_token(&tok, 23, false), "");
        assert_eq!(dec.push_token(&tok, 24, false), "好");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn chat_template_and_tool_call_parsing() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "What is the secret?".to_string(),
            reasoning_content: None,
            tool_calls: vec![],
        }];
        let tools = vec![ToolSpec {
            name: "lookup_secret".to_string(),
            description: "Lookup a secret key".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];
        let prompt = format_hy4_prompt(&msgs, &tools, ReasoningEffort::High, true);
        assert!(prompt.contains("reasoning_effort:high"));
        assert!(prompt.contains("lookup_secret"));
        assert!(prompt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"));

        let raw = "checking...</think:opensource><tool_call:opensource>lookup_secret<arg_key:opensource>key</arg_key:opensource><arg_value:opensource>alpha</arg_value:opensource></tool_call:opensource>";
        let parsed = parse_assistant_completion(raw, true);
        assert_eq!(parsed.reasoning_content, "checking...");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "lookup_secret");
        assert_eq!(parsed.tool_calls[0].arguments_json, r#"{"key":"alpha"}"#);
    }

    #[test]
    fn jval_to_json_is_deterministic_canonical_schema_order() {
        let input = br#"{"required":["key"],"properties":{"key":{"type":"string"}},"type":"object"}"#;
        let expected = r#"{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}"#;
        for _ in 0..50 {
            let val = parse_json(input, true).unwrap();
            assert_eq!(jval_to_json(&val), expected);
        }
    }

    #[test]
    fn dsv41_chat_template_and_dsml_tool_call_parsing() {
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
                reasoning_content: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Check weather in Lisbon".to_string(),
                reasoning_content: None,
                tool_calls: vec![],
            },
        ];
        let tools = vec![ToolSpec {
            name: "get_weather".to_string(),
            description: "Fetch weather".to_string(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_string(),
        }];
        let p_think = format_dsv41_prompt(&msgs, &tools, ReasoningEffort::High, true);
        assert!(p_think.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75"));
        assert!(p_think.contains("<｜DSML｜ calls>"));
        assert!(p_think.contains("<｜User｜>Check weather in Lisbon"));
        assert!(p_think.ends_with("<｜Assistant｜><think>"));

        let p_chat = format_dsv41_prompt(&msgs, &[], ReasoningEffort::NoThink, true);
        assert!(p_chat.ends_with("<｜Assistant｜></think>"));
        assert!(!p_chat.contains("Reasoning Effort:"));

        let raw = "Need Lisbon weather.</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Lisbon</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let parsed = parse_dsv41_completion(raw, true);
        assert_eq!(parsed.reasoning_content, "Need Lisbon weather.");
        assert!(parsed.content.is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments_json, r#"{"city":"Lisbon","days":3}"#);
    }
}
