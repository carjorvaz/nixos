use std::collections::BTreeMap;
use std::sync::RwLock;

use ti_format::gguf::{GgufArray, GgufModel, GgufValue};
use ti_format::json::{parse_json, JVal};
use ti_format::StrataFile;

pub const HY4_BOS_ID: i32 = 120_000;
pub const HY4_MID_ID: i32 = 120_001;
pub const HY4_PAD_ID: i32 = 120_002;
pub const HY4_EOT_ID: i32 = 120_008;
pub const HY4_EOS_ID: i32 = 120_025;
pub const HY4_THINK_OPEN_ID: i32 = 120_029;
pub const HY4_THINK_CLOSE_ID: i32 = 120_030;

pub const DSV41_BOS_ID: i32 = 0;
pub const DSV41_EOS_ID: i32 = 1;

pub const QWEN_ENDOFTEXT_ID: i32 = 248_044;
pub const QWEN_IM_START_ID: i32 = 248_045;
pub const QWEN_IM_END_ID: i32 = 248_046;
pub const QWEN_IMAGE_PAD_ID: i32 = 248_056;
pub const QWEN_VIDEO_PAD_ID: i32 = 248_057;
pub const QWEN_TOOL_CALL_OPEN_ID: i32 = 248_058;
pub const QWEN_TOOL_CALL_CLOSE_ID: i32 = 248_059;
pub const QWEN_TOOL_RESP_OPEN_ID: i32 = 248_066;
pub const QWEN_TOOL_RESP_CLOSE_ID: i32 = 248_067;
pub const QWEN_THINK_OPEN_ID: i32 = 248_068;
pub const QWEN_THINK_CLOSE_ID: i32 = 248_069;
pub const QWEN_VOCAB_SIZE: usize = 248_320;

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

pub const QWEN_ENDOFTEXT: &str = "<|endoftext|>";
pub const QWEN_IM_START: &str = "<|im_start|>";
pub const QWEN_IM_END: &str = "<|im_end|>";
pub const QWEN_THINK_OPEN: &str = "<think>";
pub const QWEN_THINK_CLOSE: &str = "</think>";
pub const QWEN_TOOL_CALL_OPEN: &str = "<tool_call>";
pub const QWEN_TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const QWEN_TOOL_RESP_OPEN: &str = "<tool_response>";
pub const QWEN_TOOL_RESP_CLOSE: &str = "</tool_response>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatDialect {
    Hy4,
    DeepSeekV41,
    Qwen35,
    Qwen4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    Hy4OrDeepSeek,
    Qwen35,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Segment {
    pub text: String,
    pub allow_special: bool,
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
    Low,
    Medium,
    High,
    Max,
    NoThink,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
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
    piece_to_id: BTreeMap<String, i32>,
    merges: BTreeMap<(String, String), usize>,
    added_by_first_byte: [Vec<AddedToken>; 256],
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    bpe_cache: RwLock<BTreeMap<String, Vec<i32>>>,
    pre_tokenizer: PreTokenizerKind,
    ignore_merges: bool,
    pub dialect: ChatDialect,
    pub bos_id: Option<i32>,
    pub eos_id: i32,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
    pub tool_call_open_id: Option<i32>,
    pub tool_call_close_id: Option<i32>,
    pub think_open_str: &'static str,
    pub think_close_str: &'static str,
    pub stop_tokens: Vec<i32>,
}

fn build_gpt2_byte_tables() -> ([char; 256], BTreeMap<char, u8>) {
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
    let mut char_to_byte = BTreeMap::new();
    let mut next_extra = 0u32;
    for b in 0..=255u16 {
        let bu = b as u8;
        let ch = if keep[b as usize] {
            char::from(bu)
        } else {
            let c = match char::from_u32(256 + next_extra) {
                Some(ch) => ch,
                None => unreachable!(),
            };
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
        let mut piece_to_id = BTreeMap::new();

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
            bucket.sort_by(|a, b| {
                b.content
                    .len()
                    .cmp(&a.content.len())
                    .then_with(|| a.content.cmp(&b.content))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }

        let merges_arr = model.req("merges")?.as_arr()?;
        let mut merges = BTreeMap::new();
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

        let tool_call_open_id = piece_to_id.get(TOK_TOOL_CALL_OPEN).copied();
        let tool_call_close_id = piece_to_id.get(TOK_TOOL_CALL_CLOSE).copied();
        Ok(Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges,
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BTreeMap::new()),
            pre_tokenizer: PreTokenizerKind::Hy4OrDeepSeek,
            ignore_merges: true,
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            tool_call_open_id,
            tool_call_close_id,
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens,
        })
    }

    pub fn from_gguf(model: &GgufModel) -> Result<Self, String> {
        let tokens = model
            .meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens string array".to_string())?;
        let n_vocab = tokens.len();
        if n_vocab == 0 {
            return Err("GGUF tokenizer.ggml.tokens is empty".to_string());
        }

        let arch = model
            .meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pre = model
            .meta("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let (dialect, pre_tokenizer, ignore_merges) = if pre == "qwen4" {
            (ChatDialect::Qwen4, PreTokenizerKind::Qwen35, true)
        } else if matches!(pre, "qwen35" | "qwen2")
            || matches!(
                arch,
                "qwen4exp" | "qwen35" | "qwen35moe" | "qwen2" | "qwen3" | "qwen3moe"
            )
        {
            (ChatDialect::Qwen35, PreTokenizerKind::Qwen35, false)
        } else {
            (ChatDialect::DeepSeekV41, PreTokenizerKind::Hy4OrDeepSeek, true)
        };
        let is_qwen = matches!(dialect, ChatDialect::Qwen35 | ChatDialect::Qwen4);

        let token_types: Vec<i32> = match model.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => vec![1i32; n_vocab],
        };

        let mut id_to_piece = Vec::with_capacity(n_vocab);
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        let mut added_by_first_byte: [Vec<AddedToken>; 256] =
            core::array::from_fn(|_| Vec::new());

        for (idx, piece) in tokens.iter().enumerate() {
            let id = idx as i32;
            let ty = token_types.get(idx).copied().unwrap_or(1);
            id_to_piece.push(piece.clone());
            if ty != 5 {
                piece_to_id.entry(piece.clone()).or_insert(id);
            }
            let is_qwen_markup = is_qwen
                && matches!(
                    piece.as_str(),
                    QWEN_THINK_OPEN
                        | QWEN_THINK_CLOSE
                        | QWEN_TOOL_CALL_OPEN
                        | QWEN_TOOL_CALL_CLOSE
                        | QWEN_TOOL_RESP_OPEN
                        | QWEN_TOOL_RESP_CLOSE
                );
            if (ty == 3 || ty == 4 || is_qwen_markup) && !piece.is_empty() {
                let special = ty == 3 && !is_qwen_markup;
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
            bucket.sort_by(|a, b| {
                b.content
                    .len()
                    .cmp(&a.content.len())
                    .then_with(|| a.content.cmp(&b.content))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }

        let merges_slice = model
            .meta("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice())
            .unwrap_or(&[]);
        let mut merges = BTreeMap::new();
        for (rank, entry) in merges_slice.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let add_bos = model.meta("tokenizer.ggml.add_bos_token").and_then(|v| match v {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        });
        let bos_id = if add_bos == Some(false) || (is_qwen && add_bos != Some(true)) {
            None
        } else {
            model
                .meta("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_i32())
                .or(Some(DSV41_BOS_ID))
        };
        let eos_id = model
            .meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_i32())
            .unwrap_or(if is_qwen {
                QWEN_IM_END_ID
            } else {
                DSV41_EOS_ID
            });
        let think_open_str = if is_qwen {
            QWEN_THINK_OPEN
        } else {
            DSV41_THINK_OPEN
        };
        let think_close_str = if is_qwen {
            QWEN_THINK_CLOSE
        } else {
            DSV41_THINK_CLOSE
        };
        let think_open_id = piece_to_id.get(think_open_str).copied();
        let think_close_id = piece_to_id.get(think_close_str).copied();
        let tool_call_open_id = if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_OPEN).copied()
        } else {
            None
        };
        let tool_call_close_id = if is_qwen {
            piece_to_id.get(QWEN_TOOL_CALL_CLOSE).copied()
        } else {
            None
        };

        let mut stop_tokens = vec![eos_id];
        if is_qwen {
            for tok_str in [QWEN_IM_END, QWEN_ENDOFTEXT] {
                if let Some(&sid) = piece_to_id.get(tok_str) {
                    if !stop_tokens.contains(&sid) {
                        stop_tokens.push(sid);
                    }
                }
            }
        } else if let Some(&eot) = piece_to_id.get("<|EOT|>") {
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
            bpe_cache: RwLock::new(BTreeMap::new()),
            pre_tokenizer,
            ignore_merges,
            dialect,
            bos_id,
            eos_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
            think_open_str,
            think_close_str,
            stop_tokens,
        })
    }

    pub fn mock_tokenizer() -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = 120_832usize;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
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
            b.sort_by(|x, y| {
                y.content
                    .len()
                    .cmp(&x.content.len())
                    .then_with(|| x.content.cmp(&y.content))
                    .then_with(|| x.id.cmp(&y.id))
            });
        }
        Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges: BTreeMap::new(),
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BTreeMap::new()),
            pre_tokenizer: PreTokenizerKind::Hy4OrDeepSeek,
            ignore_merges: true,
            dialect: ChatDialect::Hy4,
            bos_id: Some(HY4_BOS_ID),
            eos_id: HY4_EOS_ID,
            think_open_id: Some(HY4_THINK_OPEN_ID),
            think_close_id: Some(HY4_THINK_CLOSE_ID),
            tool_call_open_id: Some(120_033),
            tool_call_close_id: Some(120_034),
            think_open_str: TOK_THINK_OPEN,
            think_close_str: TOK_THINK_CLOSE,
            stop_tokens: vec![HY4_EOS_ID, HY4_EOT_ID],
        }
    }

    pub fn mock_qwen_tokenizer(dialect: ChatDialect) -> Self {
        let resolved = match dialect {
            ChatDialect::Qwen4 => ChatDialect::Qwen4,
            _ => ChatDialect::Qwen35,
        };
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let n_vocab = QWEN_VOCAB_SIZE;
        let mut id_to_piece = vec![String::new(); n_vocab];
        let mut is_special = vec![false; n_vocab];
        let mut is_added = vec![false; n_vocab];
        let mut piece_to_id = BTreeMap::new();
        for b in 0u8..=255 {
            let s: String = core::iter::once(byte_to_char[b as usize]).collect();
            id_to_piece[b as usize] = s.clone();
            piece_to_id.insert(s, b as i32);
        }
        let specials = [
            (QWEN_ENDOFTEXT_ID, QWEN_ENDOFTEXT, true),
            (QWEN_IM_START_ID, QWEN_IM_START, true),
            (QWEN_IM_END_ID, QWEN_IM_END, true),
            (QWEN_IMAGE_PAD_ID, "<|image_pad|>", true),
            (QWEN_VIDEO_PAD_ID, "<|video_pad|>", true),
            (QWEN_TOOL_CALL_OPEN_ID, QWEN_TOOL_CALL_OPEN, false),
            (QWEN_TOOL_CALL_CLOSE_ID, QWEN_TOOL_CALL_CLOSE, false),
            (QWEN_TOOL_RESP_OPEN_ID, QWEN_TOOL_RESP_OPEN, false),
            (QWEN_TOOL_RESP_CLOSE_ID, QWEN_TOOL_RESP_CLOSE, false),
            (QWEN_THINK_OPEN_ID, QWEN_THINK_OPEN, false),
            (QWEN_THINK_CLOSE_ID, QWEN_THINK_CLOSE, false),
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
            b.sort_by(|x, y| {
                y.content
                    .len()
                    .cmp(&x.content.len())
                    .then_with(|| x.content.cmp(&y.content))
                    .then_with(|| x.id.cmp(&y.id))
            });
        }
        Self {
            id_to_piece,
            is_special,
            is_added,
            piece_to_id,
            merges: BTreeMap::new(),
            added_by_first_byte,
            byte_to_char,
            char_to_byte,
            bpe_cache: RwLock::new(BTreeMap::new()),
            pre_tokenizer: PreTokenizerKind::Qwen35,
            ignore_merges: resolved == ChatDialect::Qwen4,
            dialect: resolved,
            bos_id: None,
            eos_id: QWEN_IM_END_ID,
            think_open_id: Some(QWEN_THINK_OPEN_ID),
            think_close_id: Some(QWEN_THINK_CLOSE_ID),
            tool_call_open_id: Some(QWEN_TOOL_CALL_OPEN_ID),
            tool_call_close_id: Some(QWEN_TOOL_CALL_CLOSE_ID),
            think_open_str: QWEN_THINK_OPEN,
            think_close_str: QWEN_THINK_CLOSE,
            stop_tokens: vec![QWEN_IM_END_ID, QWEN_ENDOFTEXT_ID],
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn pre_tokenizer(&self) -> PreTokenizerKind {
        self.pre_tokenizer
    }

    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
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
            ChatDialect::Qwen35 => {
                format_qwen35_prompt(messages, tools, effort, add_generation_prompt)
            }
            ChatDialect::Qwen4 => {
                format_qwen4_prompt(messages, tools, effort, add_generation_prompt)
            }
        }
    }

    pub fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        match self.dialect {
            ChatDialect::Qwen35 => {
                let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Qwen4 => {
                let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
                let mut out = Vec::new();
                for seg in segs {
                    if seg.allow_special {
                        out.extend_from_slice(&self.encode(&seg.text, false));
                    } else {
                        self.encode_plain(&seg.text, &mut out);
                    }
                }
                out
            }
            ChatDialect::Hy4 | ChatDialect::DeepSeekV41 => {
                let prompt = self.format_prompt(messages, tools, effort, add_generation_prompt);
                self.encode(&prompt, false)
            }
        }
    }

    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        if allow_special {
            self.encode(text, false)
        } else {
            let mut out = Vec::new();
            self.encode_plain(text, &mut out);
            out
        }
    }

    pub fn parse_completion(&self, raw: &str, started_in_think: bool) -> ParsedCompletion {
        self.parse_completion_with_tools(raw, started_in_think, &[])
    }

    pub fn parse_completion_with_tools(
        &self,
        raw: &str,
        started_in_think: bool,
        tools: &[ToolSpec],
    ) -> ParsedCompletion {
        match self.dialect {
            ChatDialect::Hy4 => parse_assistant_completion(raw, started_in_think),
            ChatDialect::DeepSeekV41 => parse_dsv41_completion(raw, started_in_think),
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => {
                parse_qwen_completion_with_tools(raw, started_in_think, tools)
            }
        }
    }

    pub fn uses_token_id_tool_markup(&self) -> bool {
        matches!(self.dialect, ChatDialect::Qwen35 | ChatDialect::Qwen4)
            && self.tool_call_open_id.is_some()
            && self.tool_call_close_id.is_some()
    }

    pub fn parse_completion_tokens_with_tools(
        &self,
        token_ids: &[i32],
        started_in_think: bool,
        tools: &[ToolSpec],
    ) -> ParsedCompletion {
        if !self.uses_token_id_tool_markup() {
            let mut dec = StreamUtf8Decoder::default();
            let mut raw = String::new();
            for &tid in token_ids {
                if self.stop_tokens.contains(&tid) {
                    continue;
                }
                if self.think_open_id == Some(tid) {
                    raw.push_str(&dec.flush());
                    raw.push_str(self.think_open_str);
                } else if self.think_close_id == Some(tid) {
                    raw.push_str(&dec.flush());
                    raw.push_str(self.think_close_str);
                } else {
                    raw.push_str(&dec.push_token(self, tid, true));
                }
            }
            raw.push_str(&dec.flush());
            return self.parse_completion_with_tools(&raw, started_in_think, tools);
        }
        let open_tool = self.tool_call_open_id.unwrap();
        let close_tool = self.tool_call_close_id.unwrap();
        let mut in_think = started_in_think;
        let mut seen_think_close = false;
        let mut in_tool = false;
        let mut think_ids: Vec<i32> = Vec::new();
        let mut content_ids: Vec<i32> = Vec::new();
        let mut cur_tool_ids: Vec<i32> = Vec::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut call_seq = 0usize;

        for &tid in token_ids {
            if self.stop_tokens.contains(&tid) {
                continue;
            }
            if in_tool {
                if tid == close_tool {
                    let block = self.decode(&cur_tool_ids, true);
                    call_seq += 1;
                    tool_calls.push(parse_qwen_tool_call_block_with_tools(&block, call_seq, tools));
                    cur_tool_ids.clear();
                    in_tool = false;
                } else if tid == open_tool {
                    content_ids.push(open_tool);
                    content_ids.extend_from_slice(&cur_tool_ids);
                    cur_tool_ids.clear();
                } else {
                    cur_tool_ids.push(tid);
                }
            } else if in_think {
                if self.think_close_id == Some(tid) {
                    in_think = false;
                    seen_think_close = true;
                } else if self.think_open_id == Some(tid) && think_ids.is_empty() {
                    continue;
                } else {
                    think_ids.push(tid);
                }
            } else if self.think_open_id == Some(tid)
                && !seen_think_close
                && content_ids.is_empty()
                && tool_calls.is_empty()
            {
                in_think = true;
            } else if self.think_close_id == Some(tid)
                && content_ids.is_empty()
                && tool_calls.is_empty()
            {
                seen_think_close = true;
            } else if tid == open_tool {
                in_tool = true;
                cur_tool_ids.clear();
            } else {
                content_ids.push(tid);
            }
        }

        if in_tool {
            content_ids.push(open_tool);
            content_ids.extend_from_slice(&cur_tool_ids);
        }

        ParsedCompletion {
            reasoning_content: self.decode(&think_ids, true).trim_matches('\n').to_string(),
            content: self.decode(&content_ids, true).trim().to_string(),
            tool_calls,
        }
    }

    pub fn is_special_or_added_control(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.id_to_piece.len() {
            return true;
        }
        let idx = id as usize;
        self.is_special[idx] || self.is_added[idx]
    }

    pub fn is_tool_call_marker(&self, piece: &str, raw_full: &str) -> bool {
        match self.dialect {
            ChatDialect::Hy4 => piece.contains(TOK_TOOL_CALL_OPEN),
            ChatDialect::DeepSeekV41 => {
                piece.contains(DSV41_DSML_CALLS_OPEN) || raw_full.contains(DSV41_DSML_CALLS_OPEN)
            }
            ChatDialect::Qwen35 | ChatDialect::Qwen4 => {
                piece.contains(QWEN_TOOL_CALL_OPEN) || raw_full.contains(QWEN_TOOL_CALL_OPEN)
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
        let (ids, _) = self.encode_marked(text);
        out.extend_from_slice(&ids);
        out
    }

    pub fn encode_marked(&self, text: &str) -> (Vec<i32>, Vec<(usize, usize)>) {
        let mut out = Vec::new();
        let mut resume_points = Vec::new();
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
                let has_longer_ext = bucket.iter().any(|cand| {
                    cand.content.len() > at.content.len()
                        && cand.content.as_bytes().starts_with(at.content.as_bytes())
                });
                i += at.content.len();
                if !has_longer_ext {
                    resume_points.push((i, out.len()));
                }
                plain_start = i;
            } else {
                let ch_len = utf8_char_len(b[i]);
                i = (i + ch_len).min(b.len());
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        (out, resume_points)
    }

    fn encode_plain(&self, s: &str, out: &mut Vec<i32>) {
        match self.pre_tokenizer {
            PreTokenizerKind::Hy4OrDeepSeek => {
                for seg1 in split_numbers_1_to_3(s) {
                    for seg2 in split_cjk_kana(seg1) {
                        for piece in split_step3_regex(seg2) {
                            self.encode_plain_piece(piece, out);
                        }
                    }
                }
            }
            PreTokenizerKind::Qwen35 => {
                for piece in split_qwen35_regex(s) {
                    self.encode_plain_piece(piece, out);
                }
            }
        }
    }

    fn encode_plain_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        let mut byte_level = String::with_capacity(piece.len() * 2);
        for &byte in piece.as_bytes() {
            byte_level.push(self.byte_to_char[byte as usize]);
        }
        let cached = match self.bpe_cache.read() {
            Ok(g) => g.get(&byte_level).cloned(),
            Err(p) => p.into_inner().get(&byte_level).cloned(),
        };
        if let Some(cached) = cached {
            out.extend_from_slice(&cached);
            return;
        }
        let ids = self.bpe_encode_word(&byte_level);
        if byte_level.len() <= 128 {
            let mut g = match self.bpe_cache.write() {
                Ok(guard) => guard,
                Err(p) => p.into_inner(),
            };
            if g.len() < 65_536 {
                g.insert(byte_level, ids.clone());
            }
        }
        out.extend_from_slice(&ids);
    }

    fn bpe_encode_word(&self, word: &str) -> Vec<i32> {
        if self.ignore_merges {
            if let Some(&id) = self.piece_to_id.get(word) {
                if !self.is_added[id as usize] {
                    return vec![id];
                }
            }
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
                if !self.is_added[id as usize] {
                    out.push(id);
                    continue;
                }
            }
            for ch in p.chars() {
                let single = ch.to_string();
                if let Some(&id) = self.piece_to_id.get(&single) {
                    if !self.is_added[id as usize] {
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
        let mut out = String::new();
        loop {
            match core::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = core::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(s);
                        }
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid + err_len);
                    } else {
                        self.pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        out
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

pub fn split_numbers_1_to_3(s: &str) -> Vec<&str> {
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

pub fn split_cjk_kana(s: &str) -> Vec<&str> {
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
        '!' | '"'
            | '#'
            | '$'
            | '%'
            | '&'
            | '\''
            | '('
            | ')'
            | '*'
            | '+'
            | ','
            | '-'
            | '.'
            | '/'
            | ':'
            | ';'
            | '<'
            | '='
            | '>'
            | '?'
            | '@'
            | '['
            | '\\'
            | ']'
            | '^'
            | '_'
            | '`'
            | '{'
            | '|'
            | '}'
            | '~'
    )
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036f}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05bd}'
            | '\u{05bf}'
            | '\u{05c1}'..='\u{05c2}'
            | '\u{05c4}'..='\u{05c5}'
            | '\u{05c7}'
            | '\u{0610}'..='\u{061a}'
            | '\u{064b}'..='\u{065f}'
            | '\u{0670}'
            | '\u{06d6}'..='\u{06dc}'
            | '\u{06df}'..='\u{06e4}'
            | '\u{06e7}'..='\u{06e8}'
            | '\u{06ea}'..='\u{06ed}'
            | '\u{0900}'..='\u{0903}'
            | '\u{093a}'..='\u{094f}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{0e31}'
            | '\u{0e34}'..='\u{0e3a}'
            | '\u{0e47}'..='\u{0e4e}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{3099}'..='\u{309a}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{fe20}'..='\u{fe2f}'
            | '\u{e0100}'..='\u{e01ef}'
    )
}

#[inline]
fn is_unicode_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_qwen_letter_or_mark(c: char) -> bool {
    is_unicode_letter(c) || is_combining_mark(c)
}

#[inline]
fn is_qwen_non_ws_non_alnum_mark(c: char) -> bool {
    !c.is_whitespace() && !is_unicode_letter(c) && !is_combining_mark(c) && !c.is_numeric()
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

pub fn split_step3_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut gap_start = 0usize;

    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));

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

pub fn split_qwen35_regex(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < s.len() {
        let rem = &s[i..];
        let mut chars = rem.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };
        let c1_opt = chars.next().map(|(off, c)| (i + off, c));
        let mut matched_end: Option<usize> = None;

        if c0 == '\'' && i + 1 < bytes.len() {
            match bytes[i + 1].to_ascii_lowercase() {
                b's' | b't' | b'm' | b'd' => matched_end = Some(i + 2),
                b'r' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'v' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'e') => {
                    matched_end = Some(i + 3);
                }
                b'l' if i + 2 < bytes.len() && bytes[i + 2].eq_ignore_ascii_case(&b'l') => {
                    matched_end = Some(i + 3);
                }
                _ => {}
            }
        }

        if matched_end.is_none() {
            if is_qwen_letter_or_mark(c0) {
                let mut e = i + c0.len_utf8();
                for (off, ch) in s[e..].char_indices() {
                    if !is_qwen_letter_or_mark(ch) {
                        e += off;
                        break;
                    }
                    if e + off + ch.len_utf8() == s.len() {
                        e = s.len();
                    }
                }
                matched_end = Some(e);
            } else if c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !c0.is_numeric() {
                if let Some((p1, c1)) = c1_opt {
                    if is_qwen_letter_or_mark(c1) {
                        let mut e = p1 + c1.len_utf8();
                        for (off, ch) in s[e..].char_indices() {
                            if !is_qwen_letter_or_mark(ch) {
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

        if matched_end.is_none() && c0.is_numeric() {
            matched_end = Some(i + c0.len_utf8());
        }

        if matched_end.is_none() {
            let p_start = if c0 == ' ' {
                c1_opt
                    .filter(|(_, c1)| is_qwen_non_ws_non_alnum_mark(*c1))
                    .map(|(p1, _)| p1)
            } else if is_qwen_non_ws_non_alnum_mark(c0) {
                Some(i)
            } else {
                None
            };
            if let Some(ps) = p_start {
                let mut e = s.len();
                for (off, ch) in s[ps..].char_indices() {
                    if !is_qwen_non_ws_non_alnum_mark(ch) {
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
                matched_end = Some(last_ws_start);
            } else {
                matched_end = Some(ws_end);
            }
        }

        let end = matched_end.unwrap_or(i + c0.len_utf8());
        out.push(&s[i..end]);
        i = end;
    }
    out
}

fn skip_ws_bytes(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn scan_json_string_end(b: &[u8], start: usize) -> Option<usize> {
    if start >= b.len() || b[start] != b'"' {
        return None;
    }
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => {
                i += 2;
            }
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn scan_json_value_end(b: &[u8], start: usize) -> Option<usize> {
    if start >= b.len() {
        return None;
    }
    match b[start] {
        b'"' => scan_json_string_end(b, start),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = start;
            while i < b.len() {
                match b[i] {
                    b'"' => {
                        i = scan_json_string_end(b, i)?;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
            if i > start {
                Some(i)
            } else {
                None
            }
        }
    }
}

pub fn parse_json_object_ordered_raw(raw: &str) -> Option<Vec<(String, String)>> {
    let b = raw.as_bytes();
    let mut i = skip_ws_bytes(b, 0);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i = skip_ws_bytes(b, i + 1);
    let mut out = Vec::new();
    if i < b.len() && b[i] == b'}' {
        i = skip_ws_bytes(b, i + 1);
        return if i == b.len() { Some(out) } else { None };
    }
    loop {
        i = skip_ws_bytes(b, i);
        let k_end = scan_json_string_end(b, i)?;
        let JVal::Str(key) = parse_json(&b[i..k_end], true).ok()? else {
            return None;
        };
        i = skip_ws_bytes(b, k_end);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = skip_ws_bytes(b, i + 1);
        let v_end = scan_json_value_end(b, i)?;
        let val_raw = raw[i..v_end].trim().to_string();
        out.push((key, val_raw));
        i = skip_ws_bytes(b, v_end);
        if i >= b.len() {
            return None;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            i = skip_ws_bytes(b, i + 1);
            return if i == b.len() { Some(out) } else { None };
        }
        return None;
    }
}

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
        sys_body.push_str("</tools>\n\nFor function call returns, you should first print <tool_calls:opensource>\nFor each function call, you should return object like:\n<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>\nAt the end of function call returns, you should print </tool_calls:opensource>");
    }
    if !sys_body.is_empty() {
        sys_body.push('\n');
    }
    sys_body.push_str(TOK_REASON_MODE);
    sys_body.push_str("reasoning_effort:");
    let hy4_effort = match effort {
        ReasoningEffort::Max => "max",
        ReasoningEffort::NoThink => "no_think",
        ReasoningEffort::Low | ReasoningEffort::Medium | ReasoningEffort::High => "high",
    };
    sys_body.push_str(hy4_effort);

    out.push_str(TOK_BOS);
    out.push_str("system");
    out.push_str(TOK_MID);
    out.push_str(&sys_body);
    out.push_str(TOK_EOS);

    let last_user_idx = messages.iter().rposition(|m| m.role == "user").unwrap_or(0);
    let keep_prev_thinking = !tools.is_empty();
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
                if keep_prev_thinking || idx > last_user_idx {
                    if let Some(rc) = &m.reasoning_content {
                        out.push_str(rc);
                    }
                }
                out.push_str(TOK_THINK_CLOSE);
                out.push_str(&m.content);
                if !m.tool_calls.is_empty() {
                    out.push_str(TOK_TOOL_CALLS_OPEN);
                    for tc in &m.tool_calls {
                        out.push_str(TOK_TOOL_CALL_OPEN);
                        out.push_str(&tc.name);
                        if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
                            for (k, raw_v) in ordered {
                                out.push_str(TOK_ARG_KEY_OPEN);
                                out.push_str(&k);
                                out.push_str(TOK_ARG_KEY_CLOSE);
                                out.push_str(TOK_ARG_VAL_OPEN);
                                if raw_v.starts_with('"') {
                                    if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                                        out.push_str(&s);
                                    } else {
                                        out.push_str(&raw_v);
                                    }
                                } else {
                                    out.push_str(&raw_v);
                                }
                                out.push_str(TOK_ARG_VAL_CLOSE);
                            }
                        } else if let Ok(JVal::Obj(args)) =
                            parse_json(tc.arguments_json.as_bytes(), true)
                        {
                            for (k, v) in args {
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
                                    other => out.push_str(&jval_to_json(&other)),
                                }
                                out.push_str(TOK_ARG_VAL_CLOSE);
                            }
                        } else if !tc.arguments_json.is_empty() {
                            out.push_str(&tc.arguments_json);
                        }
                        out.push_str(TOK_TOOL_CALL_CLOSE);
                    }
                    out.push_str(TOK_TOOL_CALLS_CLOSE);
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
        ReasoningEffort::Medium => 50,
        ReasoningEffort::Low => 25,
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
                        if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
                            for (k, raw_v) in ordered {
                                let (is_str, val_s) = if raw_v.starts_with('"') {
                                    if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                                        (true, s)
                                    } else {
                                        (false, raw_v)
                                    }
                                } else {
                                    (false, raw_v)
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
                        } else if let Ok(JVal::Obj(args)) =
                            parse_json(tc.arguments_json.as_bytes(), true)
                        {
                            for (k, v) in args {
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

fn push_qwen_tool_call_body(out: &mut String, tc: &ToolCall) {
    out.push_str("<function=");
    out.push_str(&tc.name);
    out.push_str(">\n");
    if let Some(ordered) = parse_json_object_ordered_raw(&tc.arguments_json) {
        for (k, raw_v) in ordered {
            out.push_str("<parameter=");
            out.push_str(&k);
            out.push_str(">\n");
            if raw_v.starts_with('"') {
                if let Ok(JVal::Str(s)) = parse_json(raw_v.as_bytes(), true) {
                    out.push_str(&s);
                } else {
                    out.push_str(&raw_v);
                }
            } else {
                out.push_str(&raw_v);
            }
            out.push_str("\n</parameter>\n");
        }
    } else if let Ok(JVal::Obj(args)) = parse_json(tc.arguments_json.as_bytes(), true) {
        for (k, v) in args {
            out.push_str("<parameter=");
            out.push_str(&k);
            out.push_str(">\n");
            match v {
                JVal::Str(s) => out.push_str(&s),
                JVal::Int(n) => out.push_str(&n.to_string()),
                JVal::Float(f) => out.push_str(&f.to_string()),
                JVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                JVal::Null => out.push_str("null"),
                other => out.push_str(&jval_to_json(&other)),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n");
}

pub const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";
const PROMPT_ENCODER_CAP: usize = 8;
const TOOL_ORDER_CAP: usize = 64;

pub fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER_PREFIX) {
        return system.to_string();
    }
    let mut bytes = system.as_bytes().to_vec();
    let mut scan_end = system.len().min(160);
    while scan_end > 0 && !system.is_char_boundary(scan_end) {
        scan_end -= 1;
    }
    let head = &system[..scan_end];
    if let Some(rel) = head[BILLING_HEADER_PREFIX.len()..].find("cch=") {
        let v_start = BILLING_HEADER_PREFIX.len() + rel + 4;
        let end_rel = system[v_start..]
            .find(|c: char| matches!(c, ';' | '\n' | '\r' | ' '))
            .unwrap_or(system.len() - v_start);
        let v_end = v_start + end_rel;
        if v_end > v_start && v_end - v_start <= 16 && system[v_start..v_end].is_ascii() {
            for b in &mut bytes[v_start..v_end] {
                *b = b'f';
            }
        }
    }
    if let Some(cv) = head.find("cc_version=") {
        let v_start = cv + "cc_version=".len();
        let end_rel = system[v_start..]
            .find(|c: char| matches!(c, ';' | '\n' | '\r' | ' '))
            .unwrap_or(system.len() - v_start);
        let v_end = v_start + end_rel;
        if v_end > v_start && v_end - v_start <= 64 && system[v_start..v_end].is_ascii() {
            let ver = &system[v_start..v_end];
            let mut dots = 0usize;
            let mut fourth_off = None;
            for (off, ch) in ver.char_indices() {
                if ch == '.' {
                    dots += 1;
                    if dots == 3 {
                        fourth_off = Some(off + 1);
                        break;
                    }
                }
            }
            if let Some(off) = fourth_off {
                let tail_start = v_start + off;
                if tail_start < v_end {
                    for b in &mut bytes[tail_start..v_end] {
                        *b = b'f';
                    }
                }
            }
        }
    }
    String::from_utf8(bytes).unwrap_or_else(|_| system.to_string())
}

#[derive(Default)]
pub struct ToolOrderStabilizer {
    orders: BTreeMap<Vec<String>, (Vec<String>, u64)>,
    tick: u64,
}

impl ToolOrderStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stabilize(&mut self, tools: Vec<ToolSpec>) -> Vec<ToolSpec> {
        if tools.len() < 2 {
            return tools;
        }
        let mut sorted: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        sorted.sort();
        for w in sorted.windows(2) {
            if w[0] == w[1] {
                return tools;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some((canonical, last_tick)) = self.orders.get_mut(&sorted) {
            *last_tick = tick;
            let mut by_name: BTreeMap<String, ToolSpec> = BTreeMap::new();
            for t in tools {
                by_name.insert(t.name.clone(), t);
            }
            let mut out = Vec::with_capacity(canonical.len());
            for name in canonical.iter() {
                if let Some(spec) = by_name.remove(name) {
                    out.push(spec);
                }
            }
            return out;
        }
        if self.orders.len() >= TOOL_ORDER_CAP {
            if let Some(evict_key) = self
                .orders
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.orders.remove(&evict_key);
            }
        }
        let first_order: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        self.orders.insert(sorted, (first_order, tick));
        tools
    }
}

struct CachedFlatPrompt {
    text: String,
    ids: Vec<i32>,
    resume_points: Vec<(usize, usize)>,
    last_tick: u64,
}

struct CachedSegPrompt {
    segs: Vec<Qwen4Segment>,
    seg_tok_ends: Vec<usize>,
    ids: Vec<i32>,
    last_tick: u64,
}

#[derive(Default)]
pub struct PromptEncoder {
    flat_cache: Vec<CachedFlatPrompt>,
    seg_cache: Vec<CachedSegPrompt>,
    tick: u64,
}

impl PromptEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn common_byte_prefix(a: &[u8], b: &[u8]) -> usize {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        while i < n && a[i] == b[i] {
            i += 1;
        }
        i
    }

    fn encode_segments_cached(&mut self, tok: &Hy4Tokenizer, segs: Vec<Qwen4Segment>) -> Vec<i32> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let mut best_idx: Option<usize> = None;
        let mut best_shared_segs = 0usize;
        let mut best_shared_toks = 0usize;
        for (idx, entry) in self.seg_cache.iter().enumerate() {
            let max_n = entry.segs.len().min(segs.len());
            let mut shared = 0usize;
            while shared < max_n
                && entry.segs[shared].allow_special == segs[shared].allow_special
                && entry.segs[shared].text == segs[shared].text
            {
                shared += 1;
            }
            if shared > 0 {
                let toks = entry.seg_tok_ends[shared - 1];
                if toks > best_shared_toks
                    || (toks == best_shared_toks && shared > best_shared_segs)
                {
                    best_idx = Some(idx);
                    best_shared_segs = shared;
                    best_shared_toks = toks;
                }
            }
        }

        if let Some(idx) = best_idx {
            if best_shared_segs == segs.len() && best_shared_segs == self.seg_cache[idx].segs.len()
            {
                self.seg_cache[idx].last_tick = tick;
                return self.seg_cache[idx].ids.clone();
            }
        }

        let mut ids = Vec::with_capacity(best_shared_toks + 256);
        let mut seg_tok_ends = Vec::with_capacity(segs.len());
        if let Some(idx) = best_idx {
            let entry = &self.seg_cache[idx];
            ids.extend_from_slice(&entry.ids[..best_shared_toks]);
            seg_tok_ends.extend_from_slice(&entry.seg_tok_ends[..best_shared_segs]);
        }
        for seg in &segs[best_shared_segs..] {
            if seg.allow_special {
                ids.extend_from_slice(&tok.encode(&seg.text, false));
            } else {
                tok.encode_plain(&seg.text, &mut ids);
            }
            seg_tok_ends.push(ids.len());
        }

        let result = ids.clone();
        if self.seg_cache.len() >= PROMPT_ENCODER_CAP {
            if let Some((evict_i, _)) = self
                .seg_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_tick)
            {
                self.seg_cache.remove(evict_i);
            }
        }
        self.seg_cache.push(CachedSegPrompt {
            segs,
            seg_tok_ends,
            ids,
            last_tick: tick,
        });
        result
    }

    fn encode_flat_cached(&mut self, tok: &Hy4Tokenizer, prompt: String) -> Vec<i32> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let p_bytes = prompt.as_bytes();
        let mut best: Option<(usize, usize, usize)> = None;
        for (idx, entry) in self.flat_cache.iter().enumerate() {
            if entry.text == prompt {
                self.flat_cache[idx].last_tick = tick;
                return self.flat_cache[idx].ids.clone();
            }
            let lcp = Self::common_byte_prefix(entry.text.as_bytes(), p_bytes);
            if lcp == 0 {
                continue;
            }
            let pos = entry.resume_points.partition_point(|&(bo, _)| bo <= lcp);
            if pos > 0 {
                let (byte_off, tok_off) = entry.resume_points[pos - 1];
                if best.is_none_or(|(_, _, bt)| tok_off > bt) {
                    best = Some((idx, byte_off, tok_off));
                }
            }
        }

        let (ids, resume_points) = if let Some((idx, byte_off, tok_off)) = best {
            let entry = &self.flat_cache[idx];
            let mut ids = Vec::with_capacity(tok_off + 256);
            ids.extend_from_slice(&entry.ids[..tok_off]);
            let mut rps: Vec<(usize, usize)> = entry
                .resume_points
                .iter()
                .copied()
                .take_while(|&(bo, _)| bo <= byte_off)
                .collect();
            let (tail_ids, tail_rps) = tok.encode_marked(&prompt[byte_off..]);
            ids.extend_from_slice(&tail_ids);
            for (bo, to) in tail_rps {
                rps.push((byte_off + bo, tok_off + to));
            }
            (ids, rps)
        } else {
            tok.encode_marked(&prompt)
        };

        let result = ids.clone();
        if self.flat_cache.len() >= PROMPT_ENCODER_CAP {
            if let Some((evict_i, _)) = self
                .flat_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_tick)
            {
                self.flat_cache.remove(evict_i);
            }
        }
        self.flat_cache.push(CachedFlatPrompt {
            text: prompt,
            ids,
            resume_points,
            last_tick: tick,
        });
        result
    }

    pub fn encode_chat_prompt(
        &mut self,
        tok: &Hy4Tokenizer,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) -> Vec<i32> {
        match tok.dialect {
            ChatDialect::Qwen35 => {
                let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Qwen4 => {
                let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
                self.encode_segments_cached(tok, segs)
            }
            ChatDialect::Hy4 | ChatDialect::DeepSeekV41 => {
                let prompt = tok.format_prompt(messages, tools, effort, add_generation_prompt);
                self.encode_flat_cached(tok, prompt)
            }
        }
    }
}

fn push_qwen_seg_coalesced(
    segs: &mut Vec<Qwen4Segment>,
    text: impl Into<String>,
    allow_special: bool,
) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    if allow_special {
        if let Some(last) = segs.last_mut() {
            if last.allow_special {
                last.text.push_str(&text);
                return;
            }
        }
    }
    segs.push(Qwen4Segment {
        text,
        allow_special,
    });
}

pub fn build_qwen35_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let mut segs = Vec::new();
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let trimmed = m.content.trim();
            if !trimmed.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(trimmed);
            }
            num_sys += 1;
        } else {
            break;
        }
    }

    let reasoning_instructions = match effort {
        ReasoningEffort::High | ReasoningEffort::Max => {
            "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
        }
        ReasoningEffort::Low => {
            "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
        }
        ReasoningEffort::Medium | ReasoningEffort::NoThink => "",
    };

    if !tools.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        if !reasoning_instructions.is_empty() {
            push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
        }
        push_qwen_seg_coalesced(
            &mut segs,
            "# Tools\n\nYou have access to the following functions:\n\n<tools>",
            true,
        );
        for t in tools {
            push_qwen_seg_coalesced(&mut segs, "\n", true);
            let schema = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            );
            push_qwen_seg_coalesced(&mut segs, schema, false);
        }
        push_qwen_seg_coalesced(
            &mut segs,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
            true,
        );
        if !merged_system.is_empty() {
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
            push_qwen_seg_coalesced(&mut segs, merged_system, false);
        }
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    } else if !merged_system.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        if !reasoning_instructions.is_empty() {
            push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
        }
        push_qwen_seg_coalesced(&mut segs, merged_system, false);
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    } else if !reasoning_instructions.is_empty() {
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}system\n"), true);
        push_qwen_seg_coalesced(&mut segs, reasoning_instructions, true);
        push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
    }

    let body = &messages[num_sys..];
    for (i, m) in body.iter().enumerate() {
        let content = m.content.trim();
        match m.role.as_str() {
            "user" => {
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}user\n"), true);
                push_qwen_seg_coalesced(&mut segs, content, false);
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "assistant" => {
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
                if rc.is_empty() {
                    push_qwen_seg_coalesced(
                        &mut segs,
                        format!("{QWEN_THINK_OPEN}\n\n{QWEN_THINK_CLOSE}\n\n"),
                        true,
                    );
                } else {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_THINK_OPEN}\n"), true);
                    push_qwen_seg_coalesced(&mut segs, rc, false);
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_THINK_CLOSE}\n\n"), true);
                }
                push_qwen_seg_coalesced(&mut segs, content, false);
                for (tc_i, tc) in m.tool_calls.iter().enumerate() {
                    if tc_i == 0 {
                        if !content.is_empty() {
                            push_qwen_seg_coalesced(&mut segs, "\n\n", true);
                        }
                    } else {
                        push_qwen_seg_coalesced(&mut segs, "\n", true);
                    }
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
                    let mut tc_body = String::new();
                    push_qwen_tool_call_body(&mut tc_body, tc);
                    push_qwen_seg_coalesced(&mut segs, tc_body, false);
                    push_qwen_seg_coalesced(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
                }
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "tool" => {
                let prev_is_tool = i > 0 && body[i - 1].role == "tool";
                let next_is_tool = i + 1 < body.len() && body[i + 1].role == "tool";
                if !prev_is_tool {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}user"), true);
                }
                if content.is_empty() {
                    push_qwen_seg_coalesced(
                        &mut segs,
                        format!("\n{QWEN_TOOL_RESP_OPEN}\n\n{QWEN_TOOL_RESP_CLOSE}"),
                        true,
                    );
                } else {
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_TOOL_RESP_OPEN}\n"), true);
                    push_qwen_seg_coalesced(&mut segs, content, false);
                    push_qwen_seg_coalesced(&mut segs, format!("\n{QWEN_TOOL_RESP_CLOSE}"), true);
                }
                if !next_is_tool {
                    push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
                }
            }
            other => {
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_START}{other}\n"), true);
                push_qwen_seg_coalesced(&mut segs, content, false);
                push_qwen_seg_coalesced(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
        }
    }

    if add_generation_prompt {
        if effort == ReasoningEffort::NoThink {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{QWEN_IM_START}assistant\n{QWEN_THINK_OPEN}\n\n{QWEN_THINK_CLOSE}\n\n"),
                true,
            );
        } else {
            push_qwen_seg_coalesced(
                &mut segs,
                format!("{QWEN_IM_START}assistant\n{QWEN_THINK_OPEN}\n"),
                true,
            );
        }
    }
    segs
}

pub fn format_qwen35_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let segs = build_qwen35_segments(messages, tools, effort, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

fn push_qwen4_seg(segs: &mut Vec<Qwen4Segment>, text: impl Into<String>, allow_special: bool) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(Qwen4Segment {
            text,
            allow_special,
        });
    }
}

pub fn build_qwen4_segments(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Qwen4Segment> {
    let mut segs = Vec::new();
    let effort_str = match effort {
        ReasoningEffort::Max => "xhigh",
        ReasoningEffort::High | ReasoningEffort::Medium => "high",
        ReasoningEffort::Low => "low",
        ReasoningEffort::NoThink => "off",
    };
    let effort_msg = format!("Reasoning effort is set to {effort_str}.");
    push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}system\n"), true);
    push_qwen4_seg(&mut segs, effort_msg, false);
    if !tools.is_empty() {
        push_qwen4_seg(&mut segs, "\n\n", true);
        push_qwen4_seg(
            &mut segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            true,
        );
        for t in tools {
            let schema = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{}}}}}",
                json_escape(&t.name),
                json_escape(&t.description),
                if t.parameters_json.is_empty() {
                    "{}"
                } else {
                    &t.parameters_json
                },
            );
            push_qwen4_seg(&mut segs, schema, false);
            push_qwen4_seg(&mut segs, "\n", true);
        }
        push_qwen4_seg(
            &mut segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            true,
        );
        push_qwen4_seg(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
        push_qwen4_seg(
            &mut segs,
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            false,
        );
        push_qwen4_seg(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
    }
    push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}system\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "user" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}user\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            "tool" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}tool\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("\n{QWEN_IM_END}\n"), true);
            }
            "assistant" => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                push_qwen4_seg(&mut segs, QWEN_THINK_OPEN, true);
                push_qwen4_seg(&mut segs, rc, false);
                push_qwen4_seg(&mut segs, QWEN_THINK_CLOSE, true);
                let content = m.content.trim();
                push_qwen4_seg(&mut segs, content, false);
                for tc in &m.tool_calls {
                    push_qwen4_seg(&mut segs, format!("{QWEN_TOOL_CALL_OPEN}\n"), true);
                    let mut body = String::new();
                    push_qwen_tool_call_body(&mut body, tc);
                    push_qwen4_seg(&mut segs, body, false);
                    push_qwen4_seg(&mut segs, QWEN_TOOL_CALL_CLOSE, true);
                }
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
            other => {
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}{other}\n"), true);
                push_qwen4_seg(&mut segs, m.content.as_str(), false);
                push_qwen4_seg(&mut segs, format!("{QWEN_IM_END}\n"), true);
            }
        }
    }

    if add_generation_prompt {
        push_qwen4_seg(&mut segs, format!("{QWEN_IM_START}assistant\n"), true);
        push_qwen4_seg(&mut segs, QWEN_THINK_OPEN, true);
        if effort == ReasoningEffort::NoThink {
            push_qwen4_seg(&mut segs, QWEN_THINK_CLOSE, true);
        }
    }
    segs
}

pub fn format_qwen4_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let segs = build_qwen4_segments(messages, tools, effort, add_generation_prompt);
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut out = String::with_capacity(total_len);
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

fn strip_single_leading_eol(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_prefix('\n') {
        rest
    } else {
        s
    }
}

fn strip_single_trailing_eol(s: &str) -> &str {
    if let Some(rest) = s.strip_suffix("\r\n") {
        rest
    } else if let Some(rest) = s.strip_suffix('\n') {
        rest
    } else {
        s
    }
}

const SCHEMA_TYPE_STRING: u8 = 1 << 0;
const SCHEMA_TYPE_INTEGER: u8 = 1 << 1;
const SCHEMA_TYPE_NUMBER: u8 = 1 << 2;
const SCHEMA_TYPE_BOOLEAN: u8 = 1 << 3;
const SCHEMA_TYPE_ARRAY: u8 = 1 << 4;
const SCHEMA_TYPE_OBJECT: u8 = 1 << 5;
const SCHEMA_TYPE_NULL: u8 = 1 << 6;

fn schema_type_bit(name: &str) -> u8 {
    match name {
        "string" => SCHEMA_TYPE_STRING,
        "integer" => SCHEMA_TYPE_INTEGER,
        "number" => SCHEMA_TYPE_NUMBER,
        "boolean" => SCHEMA_TYPE_BOOLEAN,
        "array" => SCHEMA_TYPE_ARRAY,
        "object" => SCHEMA_TYPE_OBJECT,
        "null" => SCHEMA_TYPE_NULL,
        _ => 0,
    }
}

fn declared_schema_type_mask(prop: &JVal, depth: usize) -> u8 {
    if depth >= 4 {
        return 0;
    }
    let mut mask = 0u8;
    if let Some(ty) = prop.get("type") {
        match ty {
            JVal::Str(s) => mask |= schema_type_bit(s),
            JVal::Arr(arr) => {
                for item in arr {
                    if let Ok(s) = item.as_str() {
                        mask |= schema_type_bit(s);
                    }
                }
            }
            _ => {}
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(JVal::Arr(variants)) = prop.get(key) {
            for v in variants {
                mask |= declared_schema_type_mask(v, depth + 1);
            }
        }
    }
    mask
}

fn tool_declared_properties(tools: &[ToolSpec], name: &str) -> BTreeMap<String, u8> {
    let mut out = BTreeMap::new();
    let Some(spec) = tools.iter().find(|t| t.name == name) else {
        return out;
    };
    let Ok(root) = parse_json(spec.parameters_json.as_bytes(), true) else {
        return out;
    };
    let Some(JVal::Obj(props)) = root.get("properties") else {
        return out;
    };
    for (k, v) in props {
        out.insert(k.clone(), declared_schema_type_mask(v, 0));
    }
    out
}

fn coerce_xml_param_value(val_raw: &str, type_mask: u8) -> String {
    if type_mask == 0 {
        let is_valid_json_non_str = !val_raw.is_empty()
            && !val_raw.starts_with('"')
            && (val_raw.starts_with('{')
                || val_raw.starts_with('[')
                || val_raw == "true"
                || val_raw == "false"
                || val_raw == "null"
                || val_raw.parse::<f64>().is_ok())
            && parse_json(val_raw.as_bytes(), true).is_ok();
        return if is_valid_json_non_str {
            val_raw.to_string()
        } else {
            json_escape(val_raw)
        };
    }
    let trimmed = val_raw.trim();
    if (type_mask & SCHEMA_TYPE_NULL) != 0 && trimmed.eq_ignore_ascii_case("null") {
        return "null".to_string();
    }
    if (type_mask & SCHEMA_TYPE_BOOLEAN) != 0 {
        let pure_bool =
            (type_mask & (SCHEMA_TYPE_INTEGER | SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_STRING)) == 0;
        if trimmed.eq_ignore_ascii_case("true") || (pure_bool && trimmed == "1") {
            return "true".to_string();
        }
        if trimmed.eq_ignore_ascii_case("false") || (pure_bool && trimmed == "0") {
            return "false".to_string();
        }
    }
    if (type_mask & SCHEMA_TYPE_INTEGER) != 0 {
        if let Ok(n) = trimmed.parse::<i64>() {
            return n.to_string();
        }
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64)
            {
                return (f as i64).to_string();
            }
        }
    }
    if (type_mask & SCHEMA_TYPE_NUMBER) != 0 {
        if let Ok(f) = trimmed.parse::<f64>() {
            if f.is_finite() {
                if parse_json(trimmed.as_bytes(), true).is_ok() {
                    return trimmed.to_string();
                }
                return format!("{f}");
            }
        }
    }
    if (type_mask & (SCHEMA_TYPE_ARRAY | SCHEMA_TYPE_OBJECT)) != 0 {
        if let Ok(parsed) = parse_json(trimmed.as_bytes(), true) {
            let matches_arr =
                (type_mask & SCHEMA_TYPE_ARRAY) != 0 && matches!(parsed, JVal::Arr(_));
            let matches_obj =
                (type_mask & SCHEMA_TYPE_OBJECT) != 0 && matches!(parsed, JVal::Obj(_));
            if matches_arr || matches_obj {
                return trimmed.to_string();
            }
        }
    }
    json_escape(val_raw)
}

fn parse_qwen_tool_call_block_with_tools(block: &str, seq: usize, tools: &[ToolSpec]) -> ToolCall {
    let trimmed = block.trim();
    if trimmed.starts_with('{') {
        if let Ok(JVal::Obj(obj)) = parse_json(trimmed.as_bytes(), true) {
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
    let Some(fn_rel) = block.find("<function=") else {
        return ToolCall {
            id: format!("call_{seq}"),
            name: "unknown".to_string(),
            arguments_json: "{}".to_string(),
        };
    };
    let fn_name_start = fn_rel + "<function=".len();
    let Some(fn_gt_rel) = block[fn_name_start..].find('>') else {
        return ToolCall {
            id: format!("call_{seq}"),
            name: "unknown".to_string(),
            arguments_json: "{}".to_string(),
        };
    };
    let name = block[fn_name_start..fn_name_start + fn_gt_rel]
        .trim()
        .to_string();
    let body_start = fn_name_start + fn_gt_rel + 1;
    let body_end = block[body_start..]
        .find("</function>")
        .map(|rel| body_start + rel)
        .unwrap_or(block.len());
    let fn_body = &block[body_start..body_end];
    let declared_props = tool_declared_properties(tools, &name);

    let body_trimmed = fn_body.trim();
    if !fn_body.contains("<parameter=") && body_trimmed.starts_with('{') {
        if let Ok(JVal::Obj(_)) = parse_json(body_trimmed.as_bytes(), true) {
            return ToolCall {
                id: format!("call_{seq}"),
                name: if name.is_empty() {
                    "unknown".to_string()
                } else {
                    name
                },
                arguments_json: body_trimmed.to_string(),
            };
        }
    }

    let mut parsed_pairs: Vec<(String, String)> = Vec::new();
    let mut cur = 0usize;
    while let Some(p_rel) = fn_body[cur..].find("<parameter=") {
        let k_start = cur + p_rel + "<parameter=".len();
        let Some(k_gt_rel) = fn_body[k_start..].find('>') else {
            break;
        };
        let key = fn_body[k_start..k_start + k_gt_rel].trim();
        let v_start = k_start + k_gt_rel + 1;
        let (raw_inner, next_cur) = if let Some(v_end_rel) = fn_body[v_start..].find("</parameter>")
        {
            (
                &fn_body[v_start..v_start + v_end_rel],
                v_start + v_end_rel + "</parameter>".len(),
            )
        } else if let Some(next_p) = fn_body[v_start..].find("<parameter=") {
            (&fn_body[v_start..v_start + next_p], v_start + next_p)
        } else {
            (&fn_body[v_start..], fn_body.len())
        };
        let val_raw = strip_single_trailing_eol(strip_single_leading_eol(raw_inner));
        let type_mask = declared_props.get(key).copied().unwrap_or(0);
        let val_json = coerce_xml_param_value(val_raw, type_mask);
        parsed_pairs.push((key.to_string(), val_json));
        cur = next_cur;
    }

    if parsed_pairs.len() == 1
        && parsed_pairs[0].0 == "arguments"
        && !declared_props.contains_key("arguments")
    {
        let inner = parsed_pairs[0].1.trim();
        if inner.starts_with('{') {
            if let Ok(JVal::Obj(_)) = parse_json(inner.as_bytes(), true) {
                return ToolCall {
                    id: format!("call_{seq}"),
                    name: if name.is_empty() {
                        "unknown".to_string()
                    } else {
                        name
                    },
                    arguments_json: inner.to_string(),
                };
            }
        }
    }

    let args: Vec<String> = parsed_pairs
        .into_iter()
        .map(|(k, v)| format!("{}:{v}", json_escape(&k)))
        .collect();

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

pub fn parse_qwen_completion(raw: &str, started_in_think: bool) -> ParsedCompletion {
    parse_qwen_completion_with_tools(raw, started_in_think, &[])
}

pub fn parse_qwen_completion_with_tools(
    raw: &str,
    started_in_think: bool,
    tools: &[ToolSpec],
) -> ParsedCompletion {
    let mut out = ParsedCompletion::default();
    let work = raw.strip_prefix(QWEN_THINK_OPEN).unwrap_or(raw);
    let after_think = if started_in_think || raw.contains(QWEN_THINK_OPEN) {
        if let Some((think, rest)) = work.split_once(QWEN_THINK_CLOSE) {
            out.reasoning_content = think.trim_matches('\n').to_string();
            rest
        } else {
            out.reasoning_content = work.trim_matches('\n').to_string();
            ""
        }
    } else {
        work.strip_prefix(QWEN_THINK_CLOSE).unwrap_or(work)
    };

    let mut pos = 0usize;
    let mut text_buf = String::new();
    let mut call_seq = 0usize;
    while let Some(rel) = after_think[pos..].find(QWEN_TOOL_CALL_OPEN) {
        text_buf.push_str(&after_think[pos..pos + rel]);
        let call_start = pos + rel + QWEN_TOOL_CALL_OPEN.len();
        if let Some(end_rel) = after_think[call_start..].find(QWEN_TOOL_CALL_CLOSE) {
            let block = &after_think[call_start..call_start + end_rel];
            call_seq += 1;
            out.tool_calls
                .push(parse_qwen_tool_call_block_with_tools(block, call_seq, tools));
            pos = call_start + end_rel + QWEN_TOOL_CALL_CLOSE.len();
        } else {
            text_buf.push_str(&after_think[pos + rel..]);
            pos = after_think.len();
            break;
        }
    }
    text_buf.push_str(&after_think[pos..]);
    out.content = text_buf.trim().to_string();
    out
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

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

pub fn meet_held_prefix(tok: &Hy4Tokenizer, prompt: &[i32], held: &[i32]) -> (usize, usize) {
    let max_p = prompt.len().saturating_sub(1);
    let max_h = held.len();
    let mut pi = 0usize;
    let mut hi = 0usize;
    while pi < max_p && hi < max_h && prompt[pi] == held[hi] {
        pi += 1;
        hi += 1;
    }
    let mut best_p = pi;
    let mut best_h = hi;
    if pi >= max_p || hi >= max_h {
        return (best_p, best_h);
    }

    let mut p_buf: Vec<u8> = Vec::new();
    let mut h_buf: Vec<u8> = Vec::new();
    let mut p_off = 0usize;
    let mut h_off = 0usize;
    let mut p_loaded = false;
    let mut h_loaded = false;

    while pi < max_p && hi < max_h {
        if !p_loaded && !h_loaded {
            if prompt[pi] == held[hi] {
                pi += 1;
                hi += 1;
                best_p = pi;
                best_h = hi;
                continue;
            }
            if tok.is_special_or_added_control(prompt[pi])
                || tok.is_special_or_added_control(held[hi])
            {
                break;
            }
        }
        if !p_loaded {
            if tok.is_special_or_added_control(prompt[pi]) {
                break;
            }
            p_buf = tok.token_bytes(prompt[pi], false);
            p_off = 0;
            if p_buf.is_empty() {
                break;
            }
            p_loaded = true;
        }
        if !h_loaded {
            if tok.is_special_or_added_control(held[hi]) {
                break;
            }
            h_buf = tok.token_bytes(held[hi], false);
            h_off = 0;
            if h_buf.is_empty() {
                break;
            }
            h_loaded = true;
        }
        let step = (p_buf.len() - p_off).min(h_buf.len() - h_off);
        if p_buf[p_off..p_off + step] != h_buf[h_off..h_off + step] {
            break;
        }
        p_off += step;
        h_off += step;
        if p_off == p_buf.len() {
            pi += 1;
            p_loaded = false;
        }
        if h_off == h_buf.len() {
            hi += 1;
            h_loaded = false;
        }
        if !p_loaded && !h_loaded {
            best_p = pi;
            best_h = hi;
        }
    }
    (best_p, best_h)
}

pub fn splice_held_prefix(tok: &Hy4Tokenizer, prompt: &[i32], held: &[i32]) -> Option<Vec<i32>> {
    if prompt.len() <= 1 || held.is_empty() {
        return None;
    }
    let max_p = prompt.len() - 1;
    let mut exact_lcp = 0usize;
    while exact_lcp < max_p && exact_lcp < held.len() && prompt[exact_lcp] == held[exact_lcp] {
        exact_lcp += 1;
    }
    let (best_p, best_h) = meet_held_prefix(tok, prompt, held);
    if best_h <= exact_lcp || best_p >= prompt.len() {
        return None;
    }
    let mut out = Vec::with_capacity(best_h + (prompt.len() - best_p));
    out.extend_from_slice(&held[..best_h]);
    out.extend_from_slice(&prompt[best_p..]);
    Some(out)
}

pub fn reorder_tool_messages(messages: &mut Vec<ChatMessage>, tool_call_ids: &[Option<String>]) {
    if messages.len() != tool_call_ids.len() || messages.len() < 3 {
        return;
    }
    let mut i = 0usize;
    while i < messages.len() {
        if messages[i].role == "assistant" && messages[i].tool_calls.len() >= 2 {
            let run_start = i + 1;
            let mut run_end = run_start;
            while run_end < messages.len() && messages[run_end].role == "tool" {
                run_end += 1;
            }
            let run_len = run_end - run_start;
            if run_len >= 2 {
                let mut order: Vec<usize> = Vec::with_capacity(run_len);
                let mut used = vec![false; run_len];
                for tc in &messages[i].tool_calls {
                    if tc.id.is_empty() {
                        continue;
                    }
                    for rel in 0..run_len {
                        if !used[rel]
                            && tool_call_ids[run_start + rel].as_deref() == Some(tc.id.as_str())
                        {
                            order.push(rel);
                            used[rel] = true;
                            break;
                        }
                    }
                }
                let matched_any = !order.is_empty();
                if matched_any {
                    for (rel, &u) in used.iter().enumerate() {
                        if !u {
                            order.push(rel);
                        }
                    }
                    let already_sorted = order.iter().enumerate().all(|(idx, &rel)| idx == rel);
                    if !already_sorted {
                        let orig: Vec<ChatMessage> = messages[run_start..run_end].to_vec();
                        for (dst_rel, &src_rel) in order.iter().enumerate() {
                            messages[run_start + dst_rel] = orig[src_rel].clone();
                        }
                    }
                }
            }
            i = run_end;
        } else {
            i += 1;
        }
    }
}
