use crate::gguf::GgufFile;
use crate::types::{ModelArch, Result, SiliexError};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::Range;

/// SentencePiece BPE + GPT-2 byte/char-level BPE tokenizer backed entirely by
/// GGUF metadata. Token pieces are bytes because GGUF does not require valid UTF-8.
pub struct Tokenizer {
    vocab: Vec<Vec<u8>>,
    token_to_id: HashMap<Vec<u8>, u32>,
    scores: Vec<f32>,
    merge_ranks: HashMap<Vec<u8>, u32>,
    max_merge_key_len: usize,
    max_piece_chars: usize,
    model_type: String,
    is_gpt2_bpe: bool,
    qwen_pretokenizer: bool,
    add_bos: bool,
    bos_id: u32,
    eos_id: u32,
    stop_ids: HashSet<u32>,
    chat_template: ChatTemplate,
    byte_to_gpt2: Vec<Vec<u8>>,
    gpt2_to_byte: HashMap<Vec<u8>, u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens_kv = gguf
            .get_kv("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_array())
            .ok_or_else(|| SiliexError("missing tokenizer.ggml.tokens in GGUF".into()))?;
        let vocab = tokens_kv.to_vec();
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let mut scores = Vec::new();
        if let Some(v) = gguf.get_kv("tokenizer.ggml.scores") {
            if let Some(arr) = v.as_f32_array() {
                scores = arr.to_vec();
            }
        }

        let mut merge_ranks = HashMap::new();
        if let Some(v) = gguf.get_kv("tokenizer.ggml.merges") {
            if let Some(arr) = v.as_str_array() {
                for (i, m) in arr.iter().enumerate() {
                    merge_ranks.insert(m.clone(), i as u32);
                }
            }
        }

        let max_merge_key_len = merge_ranks.keys().map(Vec::len).max().unwrap_or(0);
        let model_type = gguf
            .get_kv("tokenizer.ggml.model")
            .map(|v| v.as_str("llama"))
            .unwrap_or_else(|| "llama".to_string());
        let max_piece_chars = if matches!(model_type.as_str(), "plamo2" | "plamo3") {
            vocab
                .iter()
                .map(|p| String::from_utf8_lossy(p).chars().count())
                .max()
                .unwrap_or(1)
        } else {
            0
        };
        let is_gpt2_bpe = model_type == "gpt2" || !merge_ranks.is_empty();

        let token_id = |key| {
            gguf.get_kv(key)
                .and_then(|v| u32::try_from(v.as_u64(u64::MAX)).ok())
                .filter(|&id| (id as usize) < vocab.len())
        };
        let bos_id = token_id("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos_id = token_id("tokenizer.ggml.eos_token_id")
            .or_else(|| {
                EOT_PIECES
                    .iter()
                    .find_map(|piece| token_to_id.get(*piece).copied())
            })
            .unwrap_or(2);
        let add_bos = gguf
            .get_kv("tokenizer.ggml.add_bos_token")
            .map(|v| v.as_bool(true))
            .unwrap_or(!is_gpt2_bpe);

        let config = gguf.extract_config();
        let qwen_pretokenizer = config.arch == ModelArch::Qwen35;
        let template = gguf
            .get_kv("tokenizer.chat_template")
            .and_then(|v| v.as_bytes())
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .unwrap_or("");
        let chat_template =
            ChatTemplate::detect(template, config.arch, &config.model_name, &token_to_id);
        let mut stop_ids = stop_token_ids(eos_id, &vocab);
        stop_ids.extend(token_id("tokenizer.ggml.eot_token_id"));
        if chat_template == ChatTemplate::PlamoTranslate {
            stop_ids.extend(token_id("tokenizer.ggml.eom_token_id"));
            stop_ids.extend(
                [
                    "<|plamo:tag|>",
                    "<|plamo:bos|>",
                    "<|plamo:eos|>",
                    "<|plamo:file_separator|>",
                ]
                .into_iter()
                .filter_map(|piece| token_to_id.get(piece.as_bytes()).copied()),
            );
        }

        if chat_template == ChatTemplate::GptOss {
            // Harmony closes analysis with <|end|> before opening the final response.
            if let Some(id) = token_to_id.get(b"<|end|>".as_slice()) {
                stop_ids.remove(id);
            }
        }

        let (byte_to_gpt2, gpt2_to_byte) = Self::init_gpt2_byte_tables();
        Ok(Self {
            vocab,
            token_to_id,
            scores,
            merge_ranks,
            max_merge_key_len,
            max_piece_chars,
            model_type,
            is_gpt2_bpe,
            qwen_pretokenizer,
            add_bos,
            bos_id,
            eos_id,
            stop_ids,
            chat_template,
            byte_to_gpt2,
            gpt2_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
    pub fn shares_token_ids_with(&self, other: &Self) -> bool {
        self.is_gpt2_bpe == other.is_gpt2_bpe && self.vocab == other.vocab
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }
    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }
    pub fn model_type(&self) -> &str {
        &self.model_type
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos && (self.bos_id as usize) < self.vocab.len() {
            out.push(self.bos_id);
        }
        self.encode_text(text, true, &mut out);
        out
    }

    /// CLI completions are raw unless a system message or a translation
    /// template requires a structured prompt.
    pub fn encode_prompt(&self, text: &str, system: &str) -> Vec<u32> {
        let user = ChatMessage {
            role: ChatRole::User,
            content: text,
        };
        if !system.is_empty() {
            self.encode_chat(&[
                ChatMessage {
                    role: ChatRole::System,
                    content: system,
                },
                user,
            ])
        } else if self.chat_template == ChatTemplate::PlamoTranslate {
            self.encode_chat(&[user])
        } else {
            self.encode(text, true)
        }
    }

    pub fn encode_chat(&self, messages: &[ChatMessage<'_>]) -> Vec<u32> {
        let prompt = self.chat_template.render(messages);
        if self.chat_template == ChatTemplate::Generic {
            return self.encode(&prompt.text, true);
        }

        // Scan only the markers inserted by the template. Text supplied by a
        // client goes through regular BPE, even if it spells a marker.
        let mut out = Vec::new();
        if matches!(
            self.chat_template,
            ChatTemplate::ChatMl
                | ChatTemplate::Qwen35
                | ChatTemplate::Phi3
                | ChatTemplate::Olmo
                | ChatTemplate::CommandR
                | ChatTemplate::PlamoTranslate
                | ChatTemplate::DeepSeek2
                | ChatTemplate::DeepSeek3
        ) && self.add_bos
            && (self.bos_id as usize) < self.vocab.len()
        {
            out.push(self.bos_id);
        }
        let mut start = 0;
        let inst = matches!(
            self.chat_template,
            ChatTemplate::Mistral | ChatTemplate::Llama2
        );
        let mut add_space_prefix = inst;
        for range in prompt.markers {
            let marker = &prompt.text[range.clone()];
            if let Some(&id) = self.token_to_id.get(marker.as_bytes()) {
                self.encode_text(&prompt.text[start..range.start], add_space_prefix, &mut out);
                out.push(id);
                start = range.end;
                add_space_prefix = inst && marker == "<s>";
            }
        }
        self.encode_text(&prompt.text[start..], add_space_prefix, &mut out);
        out
    }

    fn encode_text(&self, text: &str, add_space_prefix: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if self.max_piece_chars != 0 {
            self.encode_plamo(text, out);
        } else if self.qwen_pretokenizer && self.is_gpt2_bpe {
            for piece in qwen_pieces(text) {
                self.encode_gpt2(piece.as_bytes(), out);
            }
        } else if self.is_gpt2_bpe {
            self.encode_gpt2(text.as_bytes(), out);
        } else {
            self.encode_spm(text.as_bytes(), add_space_prefix, out);
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.vocab.get(id as usize) else {
            return Vec::new();
        };

        if piece.len() == 6
            && piece[0] == b'<'
            && piece[1] == b'0'
            && piece[2] == b'x'
            && piece[5] == b'>'
        {
            let hex_val = |c: u8| -> i32 {
                match c {
                    b'0'..=b'9' => (c - b'0') as i32,
                    b'a'..=b'f' => (c - b'a' + 10) as i32,
                    b'A'..=b'F' => (c - b'A' + 10) as i32,
                    _ => -1,
                }
            };
            let hi = hex_val(piece[3]);
            let lo = hex_val(piece[4]);
            if hi >= 0 && lo >= 0 {
                return vec![((hi << 4) | lo) as u8];
            }
        }

        if self.is_gpt2_bpe {
            return self.decode_gpt2_bytes(piece);
        }

        if self.max_piece_chars != 0 {
            return piece.clone();
        }
        let mut res = Vec::with_capacity(piece.len());
        let mut i = 0usize;
        while i < piece.len() {
            if i + 2 < piece.len()
                && piece[i] == 0xe2
                && piece[i + 1] == 0x96
                && piece[i + 2] == 0x81
            {
                res.push(b' ');
                i += 3;
            } else {
                res.push(piece[i]);
                i += 1;
            }
        }
        res
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(id)).into_owned()
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(&self.decode_token_bytes(id));
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    fn init_gpt2_byte_tables() -> (Vec<Vec<u8>>, HashMap<Vec<u8>, u8>) {
        let mut bs: Vec<i32> = Vec::new();
        bs.extend(b'!' as i32..=b'~' as i32);
        bs.extend(0xa1..=0xac);
        bs.extend(0xae..=0xff);
        let mut cs = bs.clone();
        let mut n = 0i32;
        for b in 0..256 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_gpt2 = vec![Vec::<u8>::new(); 256];
        let mut gpt2_to_byte = HashMap::new();
        for i in 0..bs.len() {
            let utf8 = cp_to_utf8(cs[i] as u32);
            byte_to_gpt2[bs[i] as usize] = utf8.clone();
            gpt2_to_byte.insert(utf8, bs[i] as u8);
        }
        (byte_to_gpt2, gpt2_to_byte)
    }

    fn decode_gpt2_bytes(&self, piece: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(piece.len());
        let mut i = 0usize;
        while i < piece.len() {
            let mut cl = utf8_char_len(piece[i]);
            if i + cl > piece.len() {
                cl = piece.len() - i;
            }
            let ch = &piece[i..i + cl];
            if let Some(&b) = self.gpt2_to_byte.get(ch) {
                out.push(b);
            } else {
                out.extend_from_slice(ch);
            }
            i += cl;
        }
        out
    }

    fn encode_spm(&self, text: &[u8], add_space_prefix: bool, out: &mut Vec<u32>) {
        let mut norm = Vec::with_capacity(text.len());
        if add_space_prefix {
            norm.extend_from_slice(&[0xe2, 0x96, 0x81]);
        }
        for &c in text {
            if c == b' ' {
                norm.extend_from_slice(&[0xe2, 0x96, 0x81]);
            } else {
                norm.push(c);
            }
        }

        let mut offsets = Vec::new();
        let mut i = 0;
        while i < norm.len() {
            offsets.push(i);
            i += utf8_char_len(norm[i]).min(norm.len() - i);
        }
        offsets.push(norm.len());
        merge_bpe(
            &offsets,
            |left, _, end| {
                let id = *self.token_to_id.get(&norm[left..end])?;
                let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                (score > -1e30).then(|| {
                    // Map floats to increasing integer priorities. Equal scores,
                    // including either signed zero, keep the leftmost merge first.
                    let bits = if score == 0.0 { 0 } else { score.to_bits() };
                    if bits >> 31 == 0 {
                        bits ^ (1 << 31)
                    } else {
                        !bits
                    }
                })
            },
            |start, end| {
                let piece = &norm[start..end];
                if let Some(&id) = self.token_to_id.get(piece) {
                    out.push(id);
                } else {
                    const HEX: &[u8; 16] = b"0123456789ABCDEF";
                    for &b in piece {
                        let key = [
                            b'<',
                            b'0',
                            b'x',
                            HEX[(b >> 4) as usize],
                            HEX[(b & 15) as usize],
                            b'>',
                        ];
                        if let Some(&id) = self.token_to_id.get(key.as_slice()) {
                            out.push(id);
                        }
                    }
                }
            },
        );
    }

    fn encode_plamo(&self, text: &str, out: &mut Vec<u32>) {
        if self.model_type == "plamo2" {
            self.encode_plamo_segment(text.strip_prefix('\u{feff}').unwrap_or(text), out);
            return;
        }

        let chars: Vec<_> = text.char_indices().collect();
        let mut cuts = vec![false; chars.len() + 1];
        for (i, &(start, _)) in chars.iter().enumerate() {
            if let Some(tail) = text[start..].strip_prefix("<|plamo:") {
                if let Some((body, _)) = tail.split_once("|>") {
                    if body.chars().count() <= 64
                        && !body
                            .chars()
                            .any(|c| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}' | '|'))
                    {
                        cuts[i] = true;
                        cuts[i + 10 + body.chars().count()] = true;
                    }
                }
            }
        }
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i].1;
            let mut end = i + 1;
            while end < chars.len() && chars[end].1 == c && !cuts[end] {
                end += 1;
            }
            if (c == ' ' && end - i >= 2) || (c != '\n' && end - i >= 4) {
                cuts[i] = true;
                cuts[end] = true;
            }
            i = end;
        }
        let mut start = 0;
        for (i, &(end, c)) in chars.iter().enumerate() {
            if cuts[i] || c == '\u{ee00}' {
                self.encode_plamo_segment(&text[start..end], out);
                start = end + if c == '\u{ee00}' { c.len_utf8() } else { 0 };
            }
        }
        self.encode_plamo_segment(&text[start..], out);
    }

    fn encode_plamo_segment(&self, text: &str, out: &mut Vec<u32>) {
        let mut bounds: Vec<_> = text.char_indices().map(|(i, _)| i).collect();
        bounds.push(text.len());
        let n = bounds.len() - 1;
        let mut score = vec![0_i64; n + 1];
        let mut path = vec![(0, None); n];
        for i in (0..n).rev() {
            let mut best = i64::MIN;
            let mut chosen = (i + 1, None);
            let last = (i + self.max_piece_chars).min(n);
            for end in (i + 1..=last).rev() {
                let piece = &text.as_bytes()[bounds[i]..bounds[end]];
                if let Some(&id) = self.token_to_id.get(piece) {
                    if let Some(&weight) = self.scores.get(id as usize) {
                        if !weight.is_finite() || weight <= -2000.0 {
                            continue;
                        }
                        let candidate = score[end] + (weight * 1e4).round() as i64;
                        if candidate > best {
                            (best, chosen) = (candidate, (end, Some(id)));
                        }
                    }
                }
            }
            let fallback = score[i + 1] - 10_000_000;
            if fallback > best {
                (best, chosen) = (fallback, (i + 1, None));
            }
            score[i] = best;
            path[i] = chosen;
        }
        let mut i = 0;
        while i < n {
            let (end, token) = path[i];
            if let Some(token) = token {
                out.push(token);
            } else {
                for b in &text.as_bytes()[bounds[i]..bounds[end]] {
                    let key = format!("<0x{b:02X}>");
                    out.push(self.token_to_id.get(key.as_bytes()).copied().unwrap_or(0));
                }
            }
            i = end;
        }
    }

    fn encode_gpt2(&self, text: &[u8], out: &mut Vec<u32>) {
        let mut bytes = Vec::with_capacity(text.len());
        let mut offsets = Vec::with_capacity(text.len() + 1);
        let mut i = 0;
        while i < text.len() {
            let len = utf8_char_len(text[i]).min(text.len() - i);
            let ch = &text[i..i + len];
            if !self.qwen_pretokenizer && self.token_to_id.contains_key(ch) {
                offsets.push(bytes.len());
                bytes.extend_from_slice(ch);
            } else {
                for &b in ch {
                    offsets.push(bytes.len());
                    bytes.extend_from_slice(&self.byte_to_gpt2[b as usize]);
                }
            }
            i += len;
        }
        offsets.push(bytes.len());

        let mut pair = Vec::with_capacity(self.max_merge_key_len);
        merge_bpe(
            &offsets,
            |left, middle, end| {
                if end - left + 1 > self.max_merge_key_len {
                    return None;
                }
                pair.clear();
                pair.extend_from_slice(&bytes[left..middle]);
                pair.push(b' ');
                pair.extend_from_slice(&bytes[middle..end]);
                let rank = *self.merge_ranks.get(&pair)?;
                (rank != u32::MAX).then_some(u32::MAX - rank)
            },
            |start, end| {
                if let Some(&id) = self.token_to_id.get(&bytes[start..end]) {
                    out.push(id);
                }
            },
        );
    }
}

/// Qwen's byte BPE restarts at a contraction, word, digit, punctuation or
/// whitespace boundary. Its punctuation and blank runs can include newlines.
fn qwen_pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let newline = |c| matches!(c, '\r' | '\n');
        let letter = |c: char| {
            c.is_alphabetic()
                || matches!(c, '\u{0300}'..='\u{036f}' | '\u{1ab0}'..='\u{1aff}'
                    | '\u{1dc0}'..='\u{1dff}' | '\u{20d0}'..='\u{20ff}' | '\u{fe20}'..='\u{fe2f}')
        };
        let punctuation = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
        let first = rest.chars().next().expect("nonempty text");
        let end = first.len_utf8();
        let tail = &rest[end..];
        let second = tail.chars().next();
        let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|c| {
                rest.get(..c.len())
                    .is_some_and(|head| head.eq_ignore_ascii_case(c))
            });
        let n = if let Some(c) = contraction {
            c.len()
        } else if letter(first)
            || (!first.is_numeric() && !newline(first) && second.is_some_and(letter))
        {
            end + tail
                .chars()
                .take_while(|&c| letter(c))
                .map(char::len_utf8)
                .sum::<usize>()
        } else if first.is_numeric() {
            end
        } else if punctuation(first) || first == ' ' && second.is_some_and(punctuation) {
            let width = end
                + tail
                    .chars()
                    .take_while(|&c| punctuation(c))
                    .map(char::len_utf8)
                    .sum::<usize>();
            width
                + rest[width..]
                    .chars()
                    .take_while(|&c| newline(c))
                    .map(char::len_utf8)
                    .sum::<usize>()
        } else {
            let mut last_newline = 0;
            let mut last_start = 0;
            let mut total = 0;
            for (i, c) in rest.char_indices().take_while(|&(_, c)| c.is_whitespace()) {
                last_start = i;
                total = i + c.len_utf8();
                if newline(c) {
                    last_newline = total;
                }
            }
            if last_newline != 0 {
                last_newline
            } else if last_start != 0 && total < rest.len() {
                last_start
            } else {
                total
            }
        };
        let (piece, next) = rest.split_at(n);
        rest = next;
        Some(piece)
    })
}

/// Each symbol is a span of the original byte buffer. A merge retains the
/// left index and removes the right, so only the two neighboring pairs change.
fn merge_bpe(
    offsets: &[usize],
    mut priority: impl FnMut(usize, usize, usize) -> Option<u32>,
    mut emit: impl FnMut(usize, usize),
) {
    let end = offsets.len() - 1;
    let mut prev: Vec<_> = (0..=end).map(|i| i.checked_sub(1)).collect();
    let mut next: Vec<_> = (1..=end).collect();
    let mut queue = BinaryHeap::new();
    let mut push_pair = |left: usize, next: &[usize], queue: &mut BinaryHeap<_>| {
        let right = next[left];
        if right < end {
            let after = next[right];
            if let Some(rank) = priority(offsets[left], offsets[right], offsets[after]) {
                queue.push((rank, Reverse(left), right, after));
            }
        }
    };

    for left in 0..end.saturating_sub(1) {
        push_pair(left, &next, &mut queue);
    }
    while let Some((_, Reverse(left), right, after)) = queue.pop() {
        if next[left] != right || next[right] != after {
            continue;
        }
        next[left] = after;
        prev[after] = Some(left);
        next[right] = usize::MAX;
        if let Some(before) = prev[left] {
            push_pair(before, &next, &mut queue);
        }
        push_pair(left, &next, &mut queue);
    }

    let mut left = 0;
    while left < end {
        let right = next[left];
        emit(offsets[left], offsets[right]);
        left = right;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    pub fn parse(role: &str) -> Option<Self> {
        match role {
            "system" => Some(Self::System),
            "user" => Some(Self::User),
            "assistant" => Some(Self::Assistant),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Debug)]
pub struct ChatMessage<'a> {
    pub role: ChatRole,
    pub content: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatTemplate {
    ChatMl,
    Llama3,
    Gemma,
    Phi3,
    Mistral,
    Llama2,
    CommandR,
    DeepSeek2,
    DeepSeek3,
    Glm4,
    Olmo,
    Granite,
    GptOss,
    PlamoTranslate,
    Qwen35,
    Generic,
}

#[derive(Default)]
struct ChatPrompt {
    text: String,
    markers: Vec<Range<usize>>,
}

impl ChatPrompt {
    fn marker(&mut self, marker: &str) {
        let start = self.text.len();
        self.text.push_str(marker);
        self.markers.push(start..self.text.len());
    }
}

impl ChatTemplate {
    fn detect(
        template: &str,
        arch: ModelArch,
        model_name: &str,
        vocab: &HashMap<Vec<u8>, u32>,
    ) -> Self {
        // GGUF templates can be Jinja programs. Identify the supported family
        // by its control tokens, then use the matching renderer.
        if template.contains("<|plamo:tag|>")
            || arch == ModelArch::Plamo3 && model_name.to_ascii_lowercase().contains("translate")
        {
            return Self::PlamoTranslate;
        }
        if template.contains("<|START_OF_TURN_TOKEN|>") {
            return Self::CommandR;
        }
        if template.contains("<｜User｜>") || template.contains("<｜Assistant｜>") {
            return Self::DeepSeek3;
        }
        if template.contains("<｜end▁of▁sentence｜>") {
            return Self::DeepSeek2;
        }
        if template.contains("<|start_of_role|>") {
            return Self::Granite;
        }
        if template.contains("<|channel|>") && template.contains("<|message|>") {
            return Self::GptOss;
        }
        if arch == ModelArch::ChatGlm || template.contains("[gMASK]") && template.contains("<sop>")
        {
            return Self::Glm4;
        }
        if template.contains("<|im_start|>") {
            return if arch == ModelArch::Qwen35 && template.contains("<think>") {
                Self::Qwen35
            } else {
                Self::ChatMl
            };
        }
        if template.contains("<|start_header_id|>") {
            return Self::Llama3;
        }
        if template.contains("<start_of_turn>") {
            return Self::Gemma;
        }
        if template.contains("<|user|>") && template.contains("<|end|>") {
            return Self::Phi3;
        }

        let model_name = model_name.to_ascii_lowercase();
        let llama2 = template.contains("<<SYS>>")
            || ["llama-2", "llama 2", "llama2"]
                .iter()
                .any(|name| model_name.contains(name));
        if template.contains("[INST]") {
            return if llama2 { Self::Llama2 } else { Self::Mistral };
        }

        let has = |s: &str| vocab.contains_key(s.as_bytes());
        match arch {
            ModelArch::Qwen2 | ModelArch::Qwen3 | ModelArch::Qwen3Moe | ModelArch::Qwen35 => {
                Self::ChatMl
            }
            ModelArch::CommandR => Self::CommandR,
            ModelArch::DeepSeek2 if has("<｜User｜>") => Self::DeepSeek3,
            ModelArch::DeepSeek2 => Self::DeepSeek2,
            ModelArch::Granite if has("<|start_of_role|>") => Self::Granite,
            ModelArch::Olmo | ModelArch::Olmo2 if has("<|user|>") => Self::Olmo,
            ModelArch::GptOss => Self::GptOss,
            ModelArch::Gemma | ModelArch::Gemma3 | ModelArch::Gemma4 => Self::Gemma,
            ModelArch::Phi3 => Self::Phi3,
            ModelArch::Mistral | ModelArch::Mixtral => Self::Mistral,
            _ if has("<|im_start|>") => Self::ChatMl,
            _ if has("<|start_header_id|>") => Self::Llama3,
            _ if has("<start_of_turn>") => Self::Gemma,
            _ if has("<|user|>") && has("<|end|>") => Self::Phi3,
            ModelArch::Llama if llama2 => Self::Llama2,
            ModelArch::Llama if model_name.contains("mistral") || has("[INST]") => Self::Mistral,
            _ => Self::Generic,
        }
    }

    fn render(self, messages: &[ChatMessage<'_>]) -> ChatPrompt {
        if self == Self::PlamoTranslate {
            return render_plamo_translation(messages);
        }
        let mut prompt = ChatPrompt::default();
        match self {
            Self::Llama3 => prompt.marker("<|begin_of_text|>"),
            Self::Gemma => prompt.marker("<bos>"),
            Self::Mistral => prompt.marker("<s>"),
            Self::Glm4 => {
                prompt.marker("[gMASK]");
                prompt.marker("<sop>");
            }
            Self::GptOss => {
                prompt.marker("<|start|>");
                prompt.text.push_str("system");
                prompt.marker("<|message|>");
                prompt.text.push_str(concat!(
                    "You are ChatGPT, a large language model trained by OpenAI.\n",
                    "Knowledge cutoff: 2024-06\n\nReasoning: medium\n\n",
                    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
                ));
                prompt.marker("<|end|>");
            }
            _ => {}
        }
        let folds_system = matches!(self, Self::Gemma | Self::Mistral | Self::Llama2);
        let mut system = String::new();
        for message in messages {
            let content = if folds_system || self == Self::Llama3 {
                message.content.trim()
            } else {
                message.content
            };
            if folds_system && message.role == ChatRole::System {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str(content);
                continue;
            }

            if message.role == ChatRole::User {
                self.user_turn(&mut prompt, &system, content);
                system.clear();
            } else {
                self.start_turn(&mut prompt, message.role);
                prompt.text.push_str(content);
                self.end_turn(&mut prompt, message.role);
            }
        }
        if !system.is_empty() {
            self.user_turn(&mut prompt, &system, "");
        }
        if !matches!(self, Self::Mistral | Self::Llama2) {
            if self == Self::GptOss {
                prompt.marker("<|start|>");
                prompt.text.push_str("assistant");
            } else {
                self.start_turn(&mut prompt, ChatRole::Assistant);
                if self == Self::Qwen35 {
                    prompt.marker("<think>");
                    prompt.text.push('\n');
                }
            }
        }
        prompt
    }

    fn user_turn(self, prompt: &mut ChatPrompt, system: &str, content: &str) {
        self.start_turn(prompt, ChatRole::User);
        if !system.is_empty() {
            if self == Self::Llama2 {
                prompt.text.push_str("<<SYS>>\n");
            }
            prompt.text.push_str(system);
            if self == Self::Llama2 {
                prompt.text.push_str("\n<</SYS>>");
            }
            if !content.is_empty() {
                prompt.text.push_str("\n\n");
            }
        }
        prompt.text.push_str(content);
        self.end_turn(prompt, ChatRole::User);
    }

    fn start_turn(self, prompt: &mut ChatPrompt, role: ChatRole) {
        match self {
            Self::ChatMl | Self::Qwen35 => {
                prompt.marker("<|im_start|>");
                prompt.text.push_str(role.name());
                prompt.text.push('\n');
            }
            Self::Llama3 => {
                prompt.marker("<|start_header_id|>");
                prompt.text.push_str(role.name());
                prompt.marker("<|end_header_id|>");
                prompt.text.push_str("\n\n");
            }
            Self::Gemma => {
                prompt.marker("<start_of_turn>");
                prompt.text.push_str(if role == ChatRole::Assistant {
                    "model\n"
                } else {
                    "user\n"
                });
            }
            Self::Phi3 | Self::Olmo | Self::Glm4 => {
                prompt.marker(match role {
                    ChatRole::System => "<|system|>",
                    ChatRole::User => "<|user|>",
                    ChatRole::Assistant => "<|assistant|>",
                });
                prompt.text.push('\n');
            }
            Self::CommandR => {
                prompt.marker("<|START_OF_TURN_TOKEN|>");
                prompt.marker(match role {
                    ChatRole::System => "<|SYSTEM_TOKEN|>",
                    ChatRole::User => "<|USER_TOKEN|>",
                    ChatRole::Assistant => "<|CHATBOT_TOKEN|>",
                });
            }
            Self::DeepSeek2 => prompt.text.push_str(match role {
                ChatRole::System => "",
                ChatRole::User => "User: ",
                ChatRole::Assistant => "Assistant: ",
            }),
            Self::DeepSeek3 => match role {
                ChatRole::System => {}
                ChatRole::User => prompt.marker("<｜User｜>"),
                ChatRole::Assistant => prompt.marker("<｜Assistant｜>"),
            },
            Self::Granite => {
                prompt.marker("<|start_of_role|>");
                prompt.text.push_str(role.name());
                prompt.marker("<|end_of_role|>");
            }
            Self::GptOss => {
                prompt.marker("<|start|>");
                if role == ChatRole::System {
                    prompt.text.push_str("developer");
                } else {
                    prompt.text.push_str(role.name());
                }
                if role == ChatRole::Assistant {
                    prompt.marker("<|channel|>");
                    prompt.text.push_str("final");
                }
                prompt.marker("<|message|>");
                if role == ChatRole::System {
                    prompt.text.push_str("# Instructions\n\n");
                }
            }
            Self::PlamoTranslate => unreachable!("PFML3 uses its own renderer"),
            Self::Mistral | Self::Llama2 => {
                if role == ChatRole::User {
                    if self == Self::Llama2 {
                        prompt.marker("<s>");
                    }
                    prompt.marker("[INST]");
                }
                prompt.text.push(' ');
            }
            Self::Generic => {
                prompt.text.push_str(match role {
                    ChatRole::System => "System: ",
                    ChatRole::User => "User: ",
                    ChatRole::Assistant => "Assistant: ",
                });
            }
        }
    }

    fn end_turn(self, prompt: &mut ChatPrompt, role: ChatRole) {
        match self {
            Self::ChatMl | Self::Qwen35 => {
                prompt.marker("<|im_end|>");
                prompt.text.push('\n');
            }
            Self::Llama3 => prompt.marker("<|eot_id|>"),
            Self::Gemma => {
                prompt.marker("<end_of_turn>");
                prompt.text.push('\n');
            }
            Self::CommandR => prompt.marker("<|END_OF_TURN_TOKEN|>"),
            Self::DeepSeek2 | Self::DeepSeek3 if role == ChatRole::Assistant => {
                prompt.marker("<｜end▁of▁sentence｜>")
            }
            Self::DeepSeek2 | Self::DeepSeek3
                if role == ChatRole::System || self == Self::DeepSeek2 =>
            {
                prompt.text.push_str("\n\n")
            }
            Self::DeepSeek3 | Self::DeepSeek2 | Self::Glm4 => {}
            Self::Olmo => {
                if role == ChatRole::Assistant {
                    prompt.marker("<|endoftext|>");
                }
                prompt.text.push('\n');
            }
            Self::Granite => {
                prompt.marker("<|end_of_text|>");
                prompt.text.push('\n');
            }
            Self::GptOss => prompt.marker("<|end|>"),
            Self::PlamoTranslate => unreachable!("PFML3 uses its own renderer"),
            Self::Phi3 => {
                prompt.marker("<|end|>");
                prompt.text.push('\n');
            }
            Self::Mistral | Self::Llama2 if role == ChatRole::User => {
                prompt.text.push(' ');
                prompt.marker("[/INST]");
            }
            Self::Mistral | Self::Llama2 => prompt.marker("</s>"),
            Self::Generic => prompt.text.push('\n'),
        }
    }
}

fn render_plamo_translation(messages: &[ChatMessage<'_>]) -> ChatPrompt {
    const PREFIX: &str = "<|plamo:tag|>dataset<|plamo:msg|>translation";
    const TAG: &str = "<|plamo:tag|>";
    const MSG: &str = "<|plamo:msg|>";
    const KEY: &str = "<|plamo:key|>";
    const VAL: &str = "<|plamo:val|>";
    let mut prompt = ChatPrompt::default();
    let latest = messages.iter().rfind(|m| m.role == ChatRole::User);
    if let Some(raw) = latest
        .map(|m| m.content.strip_prefix("<|plamo:bos|>").unwrap_or(m.content))
        .filter(|m| m.starts_with(PREFIX))
    {
        prompt.text.push_str(raw);
        for marker in [TAG, MSG, KEY, VAL, "<|plamo:index|>", "<|plamo:item|>"] {
            prompt
                .markers
                .extend(raw.match_indices(marker).map(|(i, s)| i..i + s.len()));
        }
        prompt.markers.sort_unstable_by_key(|r| r.start);
        return prompt;
    }
    let mut target = None;
    let mut context = Vec::new();
    for message in messages.iter().filter(|m| m.role == ChatRole::System) {
        if let Some(settings) = message.content.strip_prefix("[plamo-translate]") {
            let (options, note) = settings.split_once("\n---\n").unwrap_or((settings, ""));
            target = options
                .split_whitespace()
                .find_map(|entry| {
                    entry.strip_prefix("target_lang=").filter(|value| {
                        (2..=3).contains(&value.len())
                            && value.bytes().all(|b| b.is_ascii_lowercase())
                            && *value != "auto"
                    })
                })
                .or(target);
            if !note.is_empty() {
                context.push(note);
            }
        } else {
            context.push(message.content);
        }
    }
    // PFML auto mode labels the input language pair and leaves the
    // output language to the model, including for mixed-language text.
    let field = |p: &mut ChatPrompt, name: &str, lang: Option<&str>| {
        p.marker(TAG);
        p.text.push_str(name);
        if let Some(lang) = lang {
            p.marker(KEY);
            p.text.push_str("lang");
            p.marker(VAL);
            p.text.push_str(lang);
        }
        p.marker(MSG);
    };
    prompt.marker(TAG);
    prompt.text.push_str("dataset");
    prompt.marker(MSG);
    prompt.text.push_str("translation");
    if !context.is_empty() {
        prompt.marker(TAG);
        prompt.text.push_str("context");
        prompt.marker(MSG);
        prompt.text.push_str(&context.join("\n\n"));
    }
    let mut awaiting_output = false;
    for message in messages {
        match message.role {
            ChatRole::User => {
                field(&mut prompt, "input", target.is_none().then_some("ja/en"));
                prompt.text.push_str(message.content);
                awaiting_output = true;
            }
            ChatRole::Assistant if awaiting_output => {
                field(&mut prompt, "output", target);
                prompt.text.push_str(message.content);
                awaiting_output = false;
            }
            ChatRole::System | ChatRole::Assistant => {}
        }
    }
    if awaiting_output {
        field(&mut prompt, "output", target);
    }
    prompt
}

const EOT_PIECES: &[&[u8]] = &[
    b"</s>",
    b"<|endoftext|>",
    b"<|eot_id|>",
    b"<|im_end|>",
    b"<end_of_turn>",
    b"<|end|>",
    b"<|return|>",
    b"<|end_of_text|>",
    b"<|END_OF_TURN_TOKEN|>",
    "<｜end▁of▁sentence｜>".as_bytes(),
];

fn stop_token_ids(eos_id: u32, vocab: &[Vec<u8>]) -> HashSet<u32> {
    let mut ids = HashSet::new();
    if (eos_id as usize) < vocab.len() {
        ids.insert(eos_id);
    }
    ids.extend(
        vocab
            .iter()
            .enumerate()
            .filter_map(|(id, piece)| EOT_PIECES.contains(&piece.as_slice()).then_some(id as u32)),
    );
    ids
}

fn cp_to_utf8(cp: u32) -> Vec<u8> {
    let mut s = Vec::new();
    if cp < 0x80 {
        s.push(cp as u8);
    } else if cp < 0x800 {
        s.push((0xc0 | (cp >> 6)) as u8);
        s.push((0x80 | (cp & 0x3f)) as u8);
    } else {
        s.push((0xe0 | (cp >> 12)) as u8);
        s.push((0x80 | ((cp >> 6) & 0x3f)) as u8);
        s.push((0x80 | (cp & 0x3f)) as u8);
    }
    s
}

fn utf8_char_len(b: u8) -> usize {
    if (b & 0x80) == 0 {
        1
    } else if (b & 0xe0) == 0xc0 {
        2
    } else if (b & 0xf0) == 0xe0 {
        3
    } else if (b & 0xf8) == 0xf0 {
        4
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_heap_uses_leftmost_ties_and_discards_stale_pairs() {
        let mut pieces = Vec::new();
        merge_bpe(
            &[0, 1, 2, 3, 4, 5],
            |left, middle, end| match (left, middle, end) {
                (3, 4, 5) => Some(30),
                (0, 1, 2) | (1, 2, 3) => Some(20),
                (2, 3, 4) => Some(15),
                (0, 2, 3) => Some(10),
                _ => None,
            },
            |start, end| pieces.push(start..end),
        );
        assert_eq!(pieces, [0..3, 3..5]);
    }

    #[test]
    fn formats_model_chat_templates_with_all_roles() {
        let messages = [
            ChatMessage {
                role: ChatRole::System,
                content: "Be brief.",
            },
            ChatMessage {
                role: ChatRole::User,
                content: "First?",
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "Yes.",
            },
            ChatMessage {
                role: ChatRole::User,
                content: "Again?",
            },
        ];
        for (template, expected) in [
            (ChatTemplate::ChatMl, concat!(
                "<|im_start|>system\nBe brief.<|im_end|>\n",
                "<|im_start|>user\nFirst?<|im_end|>\n",
                "<|im_start|>assistant\nYes.<|im_end|>\n",
                "<|im_start|>user\nAgain?<|im_end|>\n<|im_start|>assistant\n",
            )),
            (ChatTemplate::Llama3, concat!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>",
                "<|start_header_id|>user<|end_header_id|>\n\nFirst?<|eot_id|>",
                "<|start_header_id|>assistant<|end_header_id|>\n\nYes.<|eot_id|>",
                "<|start_header_id|>user<|end_header_id|>\n\nAgain?<|eot_id|>",
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
            )),
            (ChatTemplate::Gemma, concat!(
                "<bos><start_of_turn>user\nBe brief.\n\nFirst?<end_of_turn>\n",
                "<start_of_turn>model\nYes.<end_of_turn>\n",
                "<start_of_turn>user\nAgain?<end_of_turn>\n<start_of_turn>model\n",
            )),
            (ChatTemplate::Phi3, concat!(
                "<|system|>\nBe brief.<|end|>\n",
                "<|user|>\nFirst?<|end|>\n",
                "<|assistant|>\nYes.<|end|>\n",
                "<|user|>\nAgain?<|end|>\n<|assistant|>\n",
            )),
            (ChatTemplate::Mistral, "<s>[INST] Be brief.\n\nFirst? [/INST] Yes.</s>[INST] Again? [/INST]"),
            (ChatTemplate::Llama2, "<s>[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nFirst? [/INST] Yes.</s><s>[INST] Again? [/INST]"),
            (ChatTemplate::Generic, "System: Be brief.\nUser: First?\nAssistant: Yes.\nUser: Again?\nAssistant: "),
        ] {
            let prompt = template.render(&messages);
            assert_eq!(prompt.text, expected, "{template:?}");
        }
    }

    #[test]
    fn selects_chat_family_from_metadata_architecture_and_vocab() {
        let vocab = HashMap::new();
        for (marker, template) in [
            ("<|im_start|>", ChatTemplate::ChatMl),
            ("<|start_header_id|>", ChatTemplate::Llama3),
            ("<start_of_turn>", ChatTemplate::Gemma),
            ("<|user|><|end|>", ChatTemplate::Phi3),
            ("[INST]", ChatTemplate::Mistral),
            ("[INST] <<SYS>>", ChatTemplate::Llama2),
            ("<|START_OF_TURN_TOKEN|>", ChatTemplate::CommandR),
            ("<｜User｜>", ChatTemplate::DeepSeek3),
            ("<｜Assistant｜>", ChatTemplate::DeepSeek3),
            ("<｜end▁of▁sentence｜>", ChatTemplate::DeepSeek2),
            ("<|start_of_role|>", ChatTemplate::Granite),
        ] {
            assert_eq!(
                ChatTemplate::detect(marker, ModelArch::Gpt2, "", &vocab),
                template,
            );
        }
        for (arch, template) in [
            (ModelArch::Qwen2, ChatTemplate::ChatMl),
            (ModelArch::Qwen3, ChatTemplate::ChatMl),
            (ModelArch::Qwen3Moe, ChatTemplate::ChatMl),
            (ModelArch::Gemma, ChatTemplate::Gemma),
            (ModelArch::Phi3, ChatTemplate::Phi3),
            (ModelArch::Mistral, ChatTemplate::Mistral),
            (ModelArch::Mixtral, ChatTemplate::Mistral),
            (ModelArch::Gpt2, ChatTemplate::Generic),
        ] {
            assert_eq!(ChatTemplate::detect("", arch, "", &vocab), template);
        }
        let vocab = HashMap::from([(b"<|start_header_id|>".to_vec(), 12)]);
        assert_eq!(
            ChatTemplate::detect("", ModelArch::Llama, "", &vocab),
            ChatTemplate::Llama3,
        );
        assert_eq!(
            ChatTemplate::detect("", ModelArch::Llama, "Llama-2-7b-chat", &HashMap::new()),
            ChatTemplate::Llama2,
        );
    }

    #[test]
    fn qwen35_splits_byte_bpe_at_pre_tokenizer_boundaries() {
        let text = "We're at 123!\n  cafe\u{301} and 東京.";
        assert_eq!(
            qwen_pieces(text).collect::<Vec<_>>(),
            [
                "We",
                "'re",
                " at",
                " ",
                "1",
                "2",
                "3",
                "!\n",
                " ",
                " cafe\u{301}",
                " and",
                " 東京",
                "."
            ],
        );
    }

    #[test]
    fn recognizes_specialized_chat_templates() {
        let messages = [ChatMessage {
            role: ChatRole::User,
            content: "東京は雨です。",
        }];
        let vocab = HashMap::new();
        for (arch, marker, template, suffix) in [
            (
                ModelArch::CommandR,
                "<|START_OF_TURN_TOKEN|>",
                ChatTemplate::CommandR,
                "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
            ),
            (
                ModelArch::DeepSeek2,
                "<｜User｜>",
                ChatTemplate::DeepSeek3,
                "<｜Assistant｜>",
            ),
            (
                ModelArch::ChatGlm,
                "",
                ChatTemplate::Glm4,
                "<|assistant|>\n",
            ),
            (
                ModelArch::Granite,
                "<|start_of_role|>",
                ChatTemplate::Granite,
                "<|start_of_role|>assistant<|end_of_role|>",
            ),
            (
                ModelArch::GptOss,
                "",
                ChatTemplate::GptOss,
                "<|start|>assistant",
            ),
            (
                ModelArch::Plamo3,
                "<|plamo:tag|>",
                ChatTemplate::PlamoTranslate,
                "output<|plamo:msg|>",
            ),
            (
                ModelArch::Qwen35,
                "<|im_start|><think>",
                ChatTemplate::Qwen35,
                "<|im_start|>assistant\n<think>\n",
            ),
        ] {
            assert_eq!(ChatTemplate::detect(marker, arch, "", &vocab), template);
            let prompt = template.render(&messages);
            assert!(
                prompt.text.ends_with(suffix),
                "{template:?}: {}",
                prompt.text
            );
        }
    }

    #[test]
    fn plamo3_translation_uses_native_language_switch_and_one_bos() {
        let pieces = [
            "?",
            "<|plamo:bos|>",
            "<|plamo:tag|>",
            "<|plamo:msg|>",
            "<|plamo:key|>",
            "<|plamo:val|>",
            "dataset",
            "translation",
            "input",
            "lang",
            "ja",
            "/",
            "en",
            "Hello",
            "output",
        ];
        let vocab: Vec<_> = pieces.iter().map(|s| s.as_bytes().to_vec()).collect();
        let (byte_to_gpt2, gpt2_to_byte) = Tokenizer::init_gpt2_byte_tables();
        let tok = Tokenizer {
            token_to_id: vocab.iter().cloned().zip(0..).collect(),
            scores: vec![-1.0; vocab.len()],
            vocab,
            merge_ranks: HashMap::new(),
            max_merge_key_len: 0,
            max_piece_chars: 16,
            model_type: "plamo3".into(),
            is_gpt2_bpe: false,
            qwen_pretokenizer: false,
            add_bos: true,
            bos_id: 1,
            eos_id: 1,
            stop_ids: HashSet::from([1, 2]),
            chat_template: ChatTemplate::PlamoTranslate,
            byte_to_gpt2,
            gpt2_to_byte,
        };
        let auto = tok.encode_prompt("Hello", "");
        assert_eq!(
            auto,
            [1, 2, 6, 3, 7, 2, 8, 4, 9, 5, 10, 11, 12, 3, 13, 2, 14, 3]
        );
        let formatted: String = auto[1..].iter().map(|&id| pieces[id as usize]).collect();
        assert_eq!(tok.encode_prompt(&formatted, ""), auto);
        assert_eq!(
            tok.encode_prompt(&format!("<|plamo:bos|>{formatted}"), ""),
            auto
        );
        assert_eq!(
            tok.encode_prompt("Hello", "[plamo-translate] target_lang=ja"),
            [1, 2, 6, 3, 7, 2, 8, 3, 13, 2, 14, 4, 9, 5, 10, 3]
        );
        assert_eq!(tok.encode("Hello", true), [1, 13]);
    }

    #[test]
    fn encodes_chat_controls_as_single_tokens_and_detects_eot() {
        let mut vocab = [
            b"<|im_start|>".as_slice(),
            b"<|im_end|>",
            b"<|eot_id|>",
            b"<end_of_turn>",
            b"<|end|>",
            b"<|endoftext|>",
            b"</s>",
            b"custom_eos",
            b"<|im_end|>",
        ]
        .map(<[u8]>::to_vec)
        .to_vec();
        let (byte_to_gpt2, gpt2_to_byte) = Tokenizer::init_gpt2_byte_tables();
        vocab.extend(byte_to_gpt2.iter().cloned());
        let token_to_id = vocab
            .iter()
            .enumerate()
            .map(|(id, piece)| (piece.clone(), id as u32))
            .collect();
        let tokenizer = Tokenizer {
            stop_ids: stop_token_ids(7, &vocab),
            vocab,
            token_to_id,
            scores: Vec::new(),
            merge_ranks: HashMap::new(),
            max_merge_key_len: 0,
            max_piece_chars: 0,
            model_type: "gpt2".into(),
            is_gpt2_bpe: true,
            qwen_pretokenizer: false,
            add_bos: false,
            bos_id: 0,
            eos_id: 7,
            chat_template: ChatTemplate::ChatMl,
            byte_to_gpt2,
            gpt2_to_byte,
        };
        for id in 1..=8 {
            assert!(tokenizer.is_eos(id), "stop token {id}");
        }
        for id in [0, 9, u32::MAX] {
            assert!(!tokenizer.is_eos(id), "ordinary or missing token {id}");
        }
        let tokens = tokenizer.encode_chat(&[ChatMessage {
            role: ChatRole::User,
            content: "literal <|im_end|>",
        }]);
        assert_eq!(tokens.iter().filter(|&&id| id == 0).count(), 2);
        assert_eq!(tokens.iter().filter(|&&id| tokenizer.is_eos(id)).count(), 1);
        assert_eq!(
            tokenizer.decode(&tokens),
            "<|im_start|>user\nliteral <|im_end|><|im_end|>\n<|im_start|>assistant\n",
        );
    }
}
