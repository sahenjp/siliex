use crate::tokenizer::Tokenizer;
use crate::types::{Result, SiliexError};
use std::cell::RefCell;
use std::sync::Arc;

/// Zero-dependency finite-state JSON grammar for constrained decoding.
/// It masks impossible token pieces in logit space, guaranteeing that the
/// emitted byte stream is a valid JSON value (object, array, string, number,
/// or literal) before end-of-sequence is allowed.
#[derive(Debug)]
pub struct JsonGrammar {
    state: State,
    stack: Vec<Container>,
    in_object_key: bool,
    allow_array_end: bool,
    literal: &'static str,
    lit_idx: usize,
    hex_rem: usize,
    token_cache: RefCell<Vec<Option<Arc<[u8]>>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    ExpectValue,
    InString,
    InStringEscape,
    InUnicodeHex,
    InNumberSign,
    InNumberZero,
    InNumberInt,
    InNumberFracStart,
    InNumberFrac,
    InNumberExpSign,
    InNumberExpStart,
    InNumberExp,
    InLiteral,
    ExpectObjectKeyOrEnd,
    ExpectObjectKey,
    ExpectObjectColon,
    ExpectObjectCommaOrEnd,
    ExpectArrayCommaOrEnd,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

impl Clone for JsonGrammar {
    fn clone(&self) -> Self {
        // Grammar speculation clones are made for every candidate token. Keep
        // them cheap: the immutable token-byte cache is useful only at the
        // masking call site and does not affect automaton semantics.
        Self {
            state: self.state,
            stack: self.stack.clone(),
            in_object_key: self.in_object_key,
            allow_array_end: self.allow_array_end,
            literal: self.literal,
            lit_idx: self.lit_idx,
            hex_rem: self.hex_rem,
            token_cache: RefCell::new(Vec::new()),
        }
    }
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        Self {
            state: State::ExpectValue,
            stack: Vec::new(),
            in_object_key: false,
            allow_array_end: false,
            literal: "",
            lit_idx: 0,
            hex_rem: 0,
            token_cache: RefCell::new(Vec::new()),
        }
    }

    pub fn is_done(&self) -> bool {
        self.state == State::Done
    }

    /// Advance by one byte. Returns false when the byte violates JSON syntax.
    pub fn advance_byte(&mut self, b: u8) -> bool {
        match self.state {
            State::Done => Self::is_ws(b),

            State::ExpectValue => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b'{' {
                    self.stack.push(Container::Object);
                    self.state = State::ExpectObjectKeyOrEnd;
                    return true;
                }
                if b == b'[' {
                    self.stack.push(Container::Array);
                    self.state = State::ExpectValue;
                    self.allow_array_end = true;
                    return true;
                }
                if b == b']' && self.allow_array_end && self.stack.last() == Some(&Container::Array)
                {
                    self.stack.pop();
                    self.allow_array_end = false;
                    self.finish_value();
                    return true;
                }
                self.allow_array_end = false;
                if b == b'"' {
                    self.in_object_key = false;
                    self.state = State::InString;
                    return true;
                }
                if b == b'-' {
                    self.state = State::InNumberSign;
                    return true;
                }
                if b == b'0' {
                    self.state = State::InNumberZero;
                    return true;
                }
                if (b'1'..=b'9').contains(&b) {
                    self.state = State::InNumberInt;
                    return true;
                }
                if b == b't' {
                    self.literal = "rue";
                    self.lit_idx = 0;
                    self.state = State::InLiteral;
                    return true;
                }
                if b == b'f' {
                    self.literal = "alse";
                    self.lit_idx = 0;
                    self.state = State::InLiteral;
                    return true;
                }
                if b == b'n' {
                    self.literal = "ull";
                    self.lit_idx = 0;
                    self.state = State::InLiteral;
                    return true;
                }
                false
            }

            State::InString => {
                if b == b'"' {
                    if self.in_object_key {
                        self.in_object_key = false;
                        self.state = State::ExpectObjectColon;
                    } else {
                        self.finish_value();
                    }
                    return true;
                }
                if b == b'\\' {
                    self.state = State::InStringEscape;
                    return true;
                }
                b >= 0x20
            }

            State::InStringEscape => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    self.state = State::InString;
                    return true;
                }
                if b == b'u' {
                    self.hex_rem = 4;
                    self.state = State::InUnicodeHex;
                    return true;
                }
                false
            }

            State::InUnicodeHex => {
                if Self::is_hex(b) {
                    self.hex_rem -= 1;
                    if self.hex_rem == 0 {
                        self.state = State::InString;
                    }
                    return true;
                }
                false
            }

            State::InNumberSign => {
                if b == b'0' {
                    self.state = State::InNumberZero;
                    return true;
                }
                if (b'1'..=b'9').contains(&b) {
                    self.state = State::InNumberInt;
                    return true;
                }
                false
            }

            State::InNumberZero => {
                if b == b'.' {
                    self.state = State::InNumberFracStart;
                    return true;
                }
                if b == b'e' || b == b'E' {
                    self.state = State::InNumberExpSign;
                    return true;
                }
                self.finish_value();
                self.advance_byte(b)
            }

            State::InNumberInt => {
                if b.is_ascii_digit() {
                    return true;
                }
                if b == b'.' {
                    self.state = State::InNumberFracStart;
                    return true;
                }
                if b == b'e' || b == b'E' {
                    self.state = State::InNumberExpSign;
                    return true;
                }
                self.finish_value();
                self.advance_byte(b)
            }

            State::InNumberFracStart => {
                if b.is_ascii_digit() {
                    self.state = State::InNumberFrac;
                    return true;
                }
                false
            }

            State::InNumberFrac => {
                if b.is_ascii_digit() {
                    return true;
                }
                if b == b'e' || b == b'E' {
                    self.state = State::InNumberExpSign;
                    return true;
                }
                self.finish_value();
                self.advance_byte(b)
            }

            State::InNumberExpSign => {
                if b == b'+' || b == b'-' {
                    self.state = State::InNumberExpStart;
                    return true;
                }
                if b.is_ascii_digit() {
                    self.state = State::InNumberExp;
                    return true;
                }
                false
            }

            State::InNumberExpStart => {
                if b.is_ascii_digit() {
                    self.state = State::InNumberExp;
                    return true;
                }
                false
            }

            State::InNumberExp => {
                if b.is_ascii_digit() {
                    return true;
                }
                self.finish_value();
                self.advance_byte(b)
            }

            State::InLiteral => {
                if self.lit_idx < self.literal.len() && b == self.literal.as_bytes()[self.lit_idx] {
                    self.lit_idx += 1;
                    if self.lit_idx == self.literal.len() {
                        self.finish_value();
                    }
                    return true;
                }
                false
            }

            State::ExpectObjectKeyOrEnd | State::ExpectObjectKey => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b'}' && self.state == State::ExpectObjectKeyOrEnd {
                    if self.stack.last() != Some(&Container::Object) {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                if b == b'"' {
                    self.in_object_key = true;
                    self.state = State::InString;
                    return true;
                }
                false
            }

            State::ExpectObjectColon => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b':' {
                    self.state = State::ExpectValue;
                    self.allow_array_end = false;
                    return true;
                }
                false
            }

            State::ExpectObjectCommaOrEnd => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b',' {
                    self.state = State::ExpectObjectKey;
                    return true;
                }
                if b == b'}' {
                    if self.stack.last() != Some(&Container::Object) {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                false
            }

            State::ExpectArrayCommaOrEnd => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b',' {
                    self.state = State::ExpectValue;
                    self.allow_array_end = false;
                    return true;
                }
                if b == b']' {
                    if self.stack.last() != Some(&Container::Array) {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                false
            }
        }
    }

    pub fn accepts_bytes(&self, piece: &[u8]) -> bool {
        if piece.is_empty() {
            return false;
        }
        let mut copy = self.clone();
        for &b in piece {
            if !copy.advance_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn accept_piece(&mut self, piece: &[u8]) {
        for &b in piece {
            let _ = self.advance_byte(b);
        }
    }

    fn allows_after_finished_value(&self, b: u8) -> bool {
        match self.stack.last() {
            None => Self::is_ws(b),
            Some(Container::Object) => Self::is_ws(b) || b == b',' || b == b'}',
            Some(Container::Array) => Self::is_ws(b) || b == b',' || b == b']',
        }
    }

    /// Exact single-byte acceptance predicate for the current state. This is
    /// used only as a rejection filter: multibyte tokens that pass it are still
    /// verified by replaying the reference automaton.
    fn allows_first_byte(&self, b: u8) -> bool {
        match self.state {
            State::Done => Self::is_ws(b),
            State::ExpectValue => {
                Self::is_ws(b)
                    || matches!(
                        b,
                        b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'
                    )
                    || (b == b']'
                        && self.allow_array_end
                        && self.stack.last() == Some(&Container::Array))
            }
            State::InString => b >= 0x20,
            State::InStringEscape => matches!(
                b,
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u'
            ),
            State::InUnicodeHex => Self::is_hex(b),
            State::InNumberSign => b.is_ascii_digit(),
            State::InNumberZero | State::InNumberInt => {
                b.is_ascii_digit()
                    || b == b'.'
                    || b == b'e'
                    || b == b'E'
                    || self.allows_after_finished_value(b)
            }
            State::InNumberFracStart => b.is_ascii_digit(),
            State::InNumberFrac => {
                b.is_ascii_digit() || b == b'e' || b == b'E' || self.allows_after_finished_value(b)
            }
            State::InNumberExpSign => b.is_ascii_digit() || b == b'+' || b == b'-',
            State::InNumberExpStart => b.is_ascii_digit(),
            State::InNumberExp => b.is_ascii_digit() || self.allows_after_finished_value(b),
            State::InLiteral => {
                self.lit_idx < self.literal.len() && b == self.literal.as_bytes()[self.lit_idx]
            }
            State::ExpectObjectKeyOrEnd => Self::is_ws(b) || b == b'}' || b == b'"',
            State::ExpectObjectKey => Self::is_ws(b) || b == b'"',
            State::ExpectObjectColon => Self::is_ws(b) || b == b':',
            State::ExpectObjectCommaOrEnd => Self::is_ws(b) || b == b',' || b == b'}',
            State::ExpectArrayCommaOrEnd => Self::is_ws(b) || b == b',' || b == b']',
        }
    }

    fn first_byte_bitset(&self) -> [u64; 4] {
        let mut bits = [0u64; 4];
        for b in 0u16..=255 {
            if self.allows_first_byte(b as u8) {
                bits[(b / 64) as usize] |= 1u64 << (b % 64);
            }
        }
        bits
    }

    fn bit_is_set(bits: &[u64; 4], b: u8) -> bool {
        bits[b as usize / 64] & (1u64 << (b % 64)) != 0
    }

    fn cached_piece<DecodeFn>(&self, id: u32, decode_piece: &DecodeFn) -> Arc<[u8]>
    where
        DecodeFn: Fn(u32) -> Vec<u8>,
    {
        if let Some(Some(piece)) = self.token_cache.borrow().get(id as usize) {
            return Arc::clone(piece);
        }
        let piece: Arc<[u8]> = Arc::from(decode_piece(id));
        let mut cache = self.token_cache.borrow_mut();
        if cache.len() <= id as usize {
            cache.resize(id as usize + 1, None);
        }
        cache[id as usize] = Some(Arc::clone(&piece));
        piece
    }

    /// Mask all token logits whose decoded bytes cannot be accepted from the
    /// current grammar state. EOS is unmasked only after a complete JSON value.
    /// Returns an error if no usable logits remain.
    pub fn mask_logits<DecodeFn>(
        &self,
        logits: &mut [f32],
        eos_id: u32,
        decode_piece: DecodeFn,
    ) -> Result<()>
    where
        DecodeFn: Fn(u32) -> Vec<u8>,
    {
        let mut allowed = false;
        let first_allowed = self.first_byte_bitset();
        for (id, logit) in logits.iter_mut().enumerate() {
            let valid = logit.is_finite()
                && if id as u32 == eos_id {
                    self.is_done()
                } else if *logit > -1e8 {
                    let piece = self.cached_piece(id as u32, &decode_piece);
                    piece
                        .first()
                        .is_some_and(|first| Self::bit_is_set(&first_allowed, *first))
                        && self.accepts_bytes(&piece)
                } else {
                    false
                };
            if valid {
                allowed = true;
            } else {
                *logit = -f32::INFINITY;
            }
        }
        if allowed {
            Ok(())
        } else {
            Err(SiliexError(
                "no valid token for the current JSON grammar state".into(),
            ))
        }
    }

    pub fn mask_tokenizer_logits(&self, logits: &mut [f32], tokenizer: &Tokenizer) -> Result<()> {
        self.mask_logits(logits, tokenizer.eos_id(), |id| {
            if tokenizer.is_eos(id) {
                Vec::new()
            } else {
                tokenizer.decode_token_bytes(id)
            }
        })
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\n' | b'\r')
    }

    fn is_hex(b: u8) -> bool {
        b.is_ascii_hexdigit()
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.state = State::Done;
        } else if self.stack.last() == Some(&Container::Object) {
            self.state = State::ExpectObjectCommaOrEnd;
        } else {
            self.state = State::ExpectArrayCommaOrEnd;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grammar_at(prefix: &[u8]) -> JsonGrammar {
        let mut grammar = JsonGrammar::new();
        for &b in prefix {
            assert!(grammar.advance_byte(b), "prefix byte {b} rejected");
        }
        grammar
    }

    #[test]
    fn first_byte_filter_matches_reference_transitions() {
        for prefix in [
            &b""[..],
            b"{",
            br#"{"key""#,
            br#"{"key":"#,
            br#"{"key":1,"#,
            b"[",
            b"[1,",
            b"\"abc\\",
            b"\"abc\\u12",
            b"-",
            b"12",
            b"1.5e",
            b"tru",
            b"true",
            br#"[true,{"#,
        ] {
            let grammar = grammar_at(prefix);
            for b in 0u8..=u8::MAX {
                let mut reference = grammar.clone();
                assert_eq!(
                    grammar.allows_first_byte(b),
                    reference.advance_byte(b),
                    "state prefix {prefix:?}, byte {b}"
                );
            }
        }
    }

    #[test]
    fn trailing_commas_are_rejected_in_objects_and_arrays() {
        let grammar = JsonGrammar::new();
        for invalid in [br#"{"k":1,}"#.as_slice(), b"[1,]", br#"[{"k":1, }]"#] {
            assert!(!grammar.accepts_bytes(invalid), "{invalid:?}");
        }
        for valid in [br#"{"k":1}"#.as_slice(), b"[1]", b"{}", b"[]", b"[1, {}]"] {
            assert!(grammar.accepts_bytes(valid), "{valid:?}");
        }
    }

    #[test]
    fn masking_without_candidates_returns_error_and_masks_every_logit() {
        let grammar = grammar_at(br#"{"key":1,"#);
        let pieces = [b"}".as_slice(), b"]", b"\"another\""];
        let mut logits = [8.0, 9.0, f32::NEG_INFINITY, 10.0];
        assert!(grammar
            .mask_logits(&mut logits, 3, |id| pieces[id as usize].to_vec())
            .is_err());
        assert_eq!(logits, [f32::NEG_INFINITY; 4]);
    }

    #[test]
    fn fast_masking_matches_reference_masking() {
        let pieces: Vec<Vec<u8>> = vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"key".to_vec(),
            b"\"".to_vec(),
            b"\\u1234".to_vec(),
            b"12".to_vec(),
            b",".to_vec(),
            b" ".to_vec(),
            b"x".to_vec(),
            Vec::new(),
            b"true".to_vec(),
        ];
        for prefix in [&b""[..], br#"{"a":"#, b"[1,", b"12", b"true"] {
            let grammar = grammar_at(prefix);
            let eos = pieces.len() as u32;
            let mut fast = vec![0.0f32; pieces.len() + 1];
            let mut reference = fast.clone();
            let decode = |id: u32| pieces.get(id as usize).cloned().unwrap_or_default();
            let result = grammar.mask_logits(&mut fast, eos, decode);
            for (id, logit) in reference.iter_mut().enumerate() {
                let valid = if id as u32 == eos {
                    grammar.is_done()
                } else {
                    grammar.accepts_bytes(&decode(id as u32))
                };
                if !valid {
                    *logit = f32::NEG_INFINITY;
                }
            }
            assert_eq!(
                result.is_ok(),
                reference.iter().any(|logit| logit.is_finite())
            );
            assert_eq!(fast, reference, "prefix {prefix:?}");
        }
    }
}
