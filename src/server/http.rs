use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: usize = 16 * 1024;
pub(super) const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const CLOSE_TIMEOUT: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub(super) enum RequestError {
    BadRequest,
    TooLarge,
    Io(io::Error),
}

pub(super) struct Request {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) body: String,
}

impl Request {
    pub(super) fn read(stream: &mut TcpStream) -> Result<Option<Self>, RequestError> {
        let deadline = Instant::now() + READ_TIMEOUT;
        let mut raw = Vec::with_capacity(4096);
        let mut buf = [0; 4096];
        let header_end = loop {
            let n = read_before(stream, &mut buf, deadline)?;
            if n == 0 {
                return if raw.is_empty() {
                    Ok(None)
                } else {
                    Err(RequestError::BadRequest)
                };
            }
            let search_start = raw.len().saturating_sub(3);
            raw.extend_from_slice(&buf[..n]);
            if let Some(offset) = raw[search_start..]
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
            {
                let end = search_start + offset;
                if end + 4 > MAX_HEADER_BYTES {
                    return Err(RequestError::TooLarge);
                }
                break end;
            }
            if raw.len() >= MAX_HEADER_BYTES {
                return Err(RequestError::TooLarge);
            }
        };

        let head = std::str::from_utf8(&raw[..header_end]).map_err(|_| RequestError::BadRequest)?;
        let headers = Headers::parse(head)?;
        let mut body = raw.split_off(header_end + 4);
        if headers.expect_continue && body.len() < headers.content_length {
            stream
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .map_err(RequestError::Io)?;
        }
        body.truncate(headers.content_length);
        while body.len() < headers.content_length {
            let needed = (headers.content_length - body.len()).min(buf.len());
            let n = read_before(stream, &mut buf[..needed], deadline)?;
            if n == 0 {
                return Err(RequestError::BadRequest);
            }
            body.extend_from_slice(&buf[..n]);
        }
        Ok(Some(Self {
            method: headers.method,
            path: headers.path,
            body: String::from_utf8(body).map_err(|_| RequestError::BadRequest)?,
        }))
    }
}

struct Headers {
    method: String,
    path: String,
    content_length: usize,
    expect_continue: bool,
}

impl Headers {
    fn parse(head: &str) -> Result<Self, RequestError> {
        let mut lines = head.split("\r\n");
        let mut request_line = lines.next().ok_or(RequestError::BadRequest)?.split(' ');
        let method = request_line.next().ok_or(RequestError::BadRequest)?;
        let target = request_line.next().ok_or(RequestError::BadRequest)?;
        let version = request_line.next().ok_or(RequestError::BadRequest)?;
        if !is_token(method)
            || !target.starts_with('/')
            || !target.bytes().all(|b| b.is_ascii_graphic() && b != b'#')
            || !matches!(version, "HTTP/1.0" | "HTTP/1.1")
            || request_line.next().is_some()
        {
            return Err(RequestError::BadRequest);
        }

        let mut content_length = None;
        let mut host = false;
        let mut expect_continue = false;
        for line in lines {
            let (name, value) = line.split_once(':').ok_or(RequestError::BadRequest)?;
            let value = value.trim_matches([' ', '\t']);
            if !is_token(name) || value.bytes().any(|b| (b < 32 && b != b'\t') || b == 127) {
                return Err(RequestError::BadRequest);
            }
            if name.eq_ignore_ascii_case("transfer-encoding") {
                return Err(RequestError::BadRequest);
            }
            if name.eq_ignore_ascii_case("content-length") {
                if content_length.is_some()
                    || value.is_empty()
                    || !value.bytes().all(|b| b.is_ascii_digit())
                {
                    return Err(RequestError::BadRequest);
                }
                let len = value.parse::<usize>().map_err(|_| RequestError::TooLarge)?;
                if len > MAX_BODY_BYTES {
                    return Err(RequestError::TooLarge);
                }
                content_length = Some(len);
            }
            if name.eq_ignore_ascii_case("host") {
                if host
                    || value.is_empty()
                    || value.bytes().any(|b| b.is_ascii_whitespace() || b == b',')
                {
                    return Err(RequestError::BadRequest);
                }
                host = true;
            }
            if name.eq_ignore_ascii_case("expect") {
                if expect_continue
                    || version != "HTTP/1.1"
                    || !value.eq_ignore_ascii_case("100-continue")
                {
                    return Err(RequestError::BadRequest);
                }
                expect_continue = true;
            }
        }
        if version == "HTTP/1.1" && !host {
            return Err(RequestError::BadRequest);
        }
        let path = target.split_once('?').map_or(target, |(path, _)| path);
        Ok(Self {
            method: method.into(),
            path: path.into(),
            content_length: content_length.unwrap_or(0),
            expect_continue,
        })
    }
}

fn is_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_~|`".contains(&b))
}

pub(super) fn finish_rejected_request(stream: &mut TcpStream) {
    // Send a FIN before dropping a socket that may still contain unread data.
    // A bounded drain lets the peer receive the error response before close.
    if stream.shutdown(Shutdown::Write).is_err() {
        return;
    }
    let deadline = Instant::now() + CLOSE_TIMEOUT;
    let mut buf = [0; 4096];
    let mut remaining = MAX_HEADER_BYTES;
    while remaining > 0 {
        let n = remaining.min(buf.len());
        match read_before(stream, &mut buf[..n], deadline) {
            Ok(0) | Err(_) => break,
            Ok(n) => remaining -= n,
        }
    }
}

fn read_before(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<usize, RequestError> {
    loop {
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(RequestError::BadRequest);
        }
        stream
            .set_read_timeout(Some(timeout))
            .map_err(RequestError::Io)?;
        match stream.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(RequestError::BadRequest);
            }
            Err(e) => return Err(RequestError::Io(e)),
        }
    }
}
