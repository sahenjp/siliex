use std::borrow::Cow;
use std::collections::HashMap;

const MAX_DEPTH: usize = 32;
const MAX_VALUES: usize = 65_536;

pub(super) enum Value<'a> {
    Object(HashMap<Cow<'a, str>, Value<'a>>),
    Array(Vec<Value<'a>>),
    String(Cow<'a, str>),
    Number(&'a str),
    Bool(bool),
    Null,
}

impl Value<'_> {
    pub(super) fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(fields) => fields.get(key),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

pub(super) fn parse(input: &str) -> Option<Value<'_>> {
    let mut parser = Parser {
        rest: input,
        values_left: MAX_VALUES,
    };
    let value = parser.value(0)?;
    parser.whitespace();
    parser.rest.is_empty().then_some(value)
}

struct Parser<'a> {
    rest: &'a str,
    values_left: usize,
}

impl<'a> Parser<'a> {
    fn whitespace(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn take(&mut self, text: &str) -> bool {
        if let Some(rest) = self.rest.strip_prefix(text) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Option<Value<'a>> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.values_left = self.values_left.checked_sub(1)?;
        self.whitespace();
        match *self.rest.as_bytes().first()? {
            b'{' => self.object(depth + 1).map(Value::Object),
            b'[' => self.array(depth + 1).map(Value::Array),
            b'"' => self.string().map(Value::String),
            b't' if self.take("true") => Some(Value::Bool(true)),
            b'f' if self.take("false") => Some(Value::Bool(false)),
            b'n' if self.take("null") => Some(Value::Null),
            b'-' | b'0'..=b'9' => self.number().map(Value::Number),
            _ => None,
        }
    }

    fn object(&mut self, depth: usize) -> Option<HashMap<Cow<'a, str>, Value<'a>>> {
        self.take("{");
        self.whitespace();
        let mut fields = HashMap::new();
        if self.take("}") {
            return Some(fields);
        }
        loop {
            let key = self.string()?;
            self.whitespace();
            if !self.take(":") {
                return None;
            }
            if fields.insert(key, self.value(depth)?).is_some() {
                return None;
            }
            self.whitespace();
            if self.take("}") {
                return Some(fields);
            }
            if !self.take(",") {
                return None;
            }
            self.whitespace();
        }
    }

    fn array(&mut self, depth: usize) -> Option<Vec<Value<'a>>> {
        self.take("[");
        self.whitespace();
        let mut values = Vec::new();
        if self.take("]") {
            return Some(values);
        }
        loop {
            values.push(self.value(depth)?);
            self.whitespace();
            if self.take("]") {
                return Some(values);
            }
            if !self.take(",") {
                return None;
            }
        }
    }

    fn string(&mut self) -> Option<Cow<'a, str>> {
        if !self.take("\"") {
            return None;
        }
        let mut decoded = None::<String>;
        loop {
            let end = self
                .rest
                .bytes()
                .position(|b| matches!(b, b'"' | b'\\' | 0..=31))?;
            let (literal, rest) = self.rest.split_at(end);
            match rest.as_bytes().first()? {
                b'"' => {
                    self.rest = &rest[1..];
                    return Some(match decoded {
                        Some(mut decoded) => {
                            decoded.push_str(literal);
                            Cow::Owned(decoded)
                        }
                        None => Cow::Borrowed(literal),
                    });
                }
                b'\\' => {
                    let escape = *rest.as_bytes().get(1)?;
                    // A non-ASCII escape code is invalid and has no byte boundary at 2.
                    self.rest = rest.get(2..)?;
                    let ch = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{08}',
                        b'f' => '\u{0c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode_escape()?,
                        _ => return None,
                    };
                    let decoded = decoded.get_or_insert_with(String::new);
                    decoded.push_str(literal);
                    decoded.push(ch);
                }
                _ => return None,
            }
        }
    }

    fn hex_quad(&mut self) -> Option<u32> {
        let hex = self.rest.get(..4)?;
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.rest = &self.rest[4..];
        u32::from_str_radix(hex, 16).ok()
    }

    fn unicode_escape(&mut self) -> Option<char> {
        let first = self.hex_quad()?;
        if (0xd800..=0xdbff).contains(&first) {
            if !self.take("\\u") {
                return None;
            }
            let second = self.hex_quad()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return None;
            }
            char::from_u32(0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00))
        } else {
            char::from_u32(first)
        }
    }

    fn digits(&mut self) -> bool {
        let count = self.rest.bytes().take_while(u8::is_ascii_digit).count();
        self.rest = &self.rest[count..];
        count > 0
    }

    fn number(&mut self) -> Option<&'a str> {
        let start = self.rest;
        self.take("-");
        if !self.take("0") && !self.digits() {
            return None;
        }
        if self.take(".") && !self.digits() {
            return None;
        }
        if self.take("e") || self.take("E") {
            if !self.take("+") {
                self.take("-");
            }
            if !self.digits() {
                return None;
            }
        }
        Some(&start[..start.len() - self.rest.len()])
    }
}
