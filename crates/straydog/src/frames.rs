//! Frames that carry bytes between the server and its worker: a JSON header line, as every frame is,
//! that says how many bytes follow in its `bytes`, then exactly that many raw bytes, no line end
//! after them. A system block's or kept conversation's state (hundreds of megabytes to gigabytes)
//! goes this way, never as text.
//!
//! Large binary payloads are transferred in bounded [`CHUNK_BYTES`] (4 MiB) chunks in both
//! directions, carrying `seq` (0-based monotonic sequence), `eof` (final chunk), and optional
//! `abort` (cancels an in-flight transfer and frees its assembly buffer immediately). Between any
//! two 4 MiB chunks, high-priority JSON frames (`cancel`, `delta`, `heartbeat`, etc.) can be
//! interleaved without stalling for the duration of a multi-hundred-megabyte transfer.
//!
//! Legacy single-frame binary messages (without `seq`/`eof`/`abort`) remain accepted as a single
//! `seq = 0, eof = true` chunk.
//!
//! The count is the header's word and is bounded before anything is read: [`BODY_LIMIT`]. A body
//! that ends short leaves the two sides out of step, which neither can mend: the reader reports it
//! and its caller ends the worker.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

use straydog_engine::pyjson;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// The most bytes a complete frame body (single-shot or reassembled from chunks) may be: a system
/// block's state is about 50 KB a token, and no block of a hundred thousand tokens is one a prompt
/// starts with.
pub const BODY_LIMIT: u64 = 4 << 30;

/// Maximum raw binary bytes per chunk on the wire (4 MiB). Ensures `cancel` and `delta` frames are
/// never blocked behind a large state transfer for more than a few milliseconds.
pub const CHUNK_BYTES: usize = 4 << 20;

/// The frame's body length when its header gave `bytes`, refused above [`BODY_LIMIT`].
pub fn body_length(bytes: u64) -> Result<usize, String> {
    if bytes > BODY_LIMIT {
        return Err(format!("Straydog frame body of {bytes} bytes exceeds its limit of {BODY_LIMIT}"));
    }
    Ok(bytes as usize)
}

/// Parsed chunk metadata from a frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkHeader {
    pub seq: u64,
    pub eof: bool,
    pub abort: bool,
    pub bytes: u64,
    pub total_bytes: Option<u64>,
}

impl ChunkHeader {
    /// Parse from a `serde_json::Value` header. If `seq`/`eof`/`abort` are omitted, treats the
    /// frame as a legacy single-shot body (`seq = 0, eof = true, abort = false`).
    pub fn from_json(header: &serde_json::Value) -> Result<Self, String> {
        let bytes = match header.get("bytes") {
            None => 0,
            Some(v) => v.as_u64().ok_or_else(|| "Straydog frame has invalid byte count".to_string())?,
        };
        let _ = body_length(bytes)?;
        let total_bytes = match header.get("total_bytes") {
            None => None,
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| "Straydog frame has invalid total_bytes".to_string())?;
                let _ = body_length(n)?;
                Some(n)
            }
        };
        let abort = header.get("abort").and_then(serde_json::Value::as_bool).unwrap_or(false);
        let has_seq = header.get("seq").is_some();
        let seq = match header.get("seq") {
            None => 0,
            Some(v) => v.as_u64().ok_or_else(|| "invalid Straydog chunk seq".to_string())?,
        };
        let eof = match header.get("eof") {
            None => !has_seq || abort,
            Some(v) => v.as_bool().ok_or_else(|| "invalid Straydog chunk eof".to_string())?,
        };
        Ok(Self { seq, eof, abort, bytes, total_bytes })
    }

    /// Parse from a `pyjson::Value` header (worker stdin side).
    pub fn from_pyjson(header: &pyjson::Value) -> Result<Self, String> {
        let bytes = match header.get("bytes") {
            None => 0,
            Some(pyjson::Value::Int(n)) if *n >= 0 => *n as u64,
            _ => return Err("Straydog frame has invalid byte count".into()),
        };
        let _ = body_length(bytes)?;
        let total_bytes = match header.get("total_bytes") {
            None => None,
            Some(pyjson::Value::Int(n)) if *n >= 0 => {
                let n = *n as u64;
                let _ = body_length(n)?;
                Some(n)
            }
            _ => return Err("Straydog frame has invalid total_bytes".into()),
        };
        let abort = matches!(header.get("abort"), Some(pyjson::Value::Bool(true)));
        let has_seq = header.get("seq").is_some();
        let seq = match header.get("seq") {
            None => 0,
            Some(pyjson::Value::Int(n)) if *n >= 0 => *n as u64,
            _ => return Err("invalid Straydog chunk seq".into()),
        };
        let eof = match header.get("eof") {
            None => !has_seq || abort,
            Some(pyjson::Value::Bool(b)) => *b,
            _ => return Err("invalid Straydog chunk eof".into()),
        };
        Ok(Self { seq, eof, abort, bytes, total_bytes })
    }
}

/// Completed outcome returned by [`ChunkAssembler::push`].
#[derive(Debug, PartialEq, Eq)]
pub enum Assembled {
    Complete { data: Vec<u8>, started: Instant },
    Aborted { reason: Option<String> },
}

struct InFlight {
    next_seq: u64,
    data: Vec<u8>,
    started: Instant,
    last_chunk: Instant,
}

/// Reassembles bidirectional chunked binary transfers keyed by transfer ID, enforcing monotonic
/// `seq`, cumulative [`BODY_LIMIT`], immediate release on `abort`, and inter-chunk timeouts.
#[derive(Default)]
pub struct ChunkAssembler {
    transfers: HashMap<String, InFlight>,
}

impl ChunkAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a transfer with `key` currently has chunks buffered.
    pub fn is_active(&self, key: &str) -> bool {
        self.transfers.contains_key(key)
    }

    /// Push one received chunk for `key`. Returns `Ok(None)` while waiting for more chunks,
    /// `Ok(Some(Assembled::Complete { .. }))` when `eof` arrives, `Ok(Some(Assembled::Aborted { .. }))`
    /// when `abort` arrives, or `Err` on protocol / sequence / size violation (clearing the buffer).
    pub fn push(
        &mut self,
        key: &str,
        chunk: ChunkHeader,
        body: Vec<u8>,
        reason: Option<String>,
        now: Instant,
    ) -> Result<Option<Assembled>, String> {
        if chunk.abort {
            self.transfers.remove(key);
            return Ok(Some(Assembled::Aborted { reason }));
        }
        if chunk.seq == 0 && chunk.eof {
            if self.transfers.contains_key(key) {
                self.transfers.remove(key);
                return Err(format!("duplicate Straydog chunk seq 0 while transfer {key} is active"));
            }
            // Fast path: single-chunk or empty payload needs no intermediate map allocation.
            if body.len() as u64 > BODY_LIMIT {
                return Err(format!("Straydog frame body of {} bytes exceeds its limit of {BODY_LIMIT}", body.len()));
            }
            return Ok(Some(Assembled::Complete { data: body, started: now }));
        }
        if chunk.seq == 0 {
            if self.transfers.contains_key(key) {
                self.transfers.remove(key);
                return Err(format!("duplicate Straydog chunk seq 0 while transfer {key} is active"));
            }
            if body.len() as u64 > BODY_LIMIT {
                return Err(format!("Straydog frame body of {} bytes exceeds its limit of {BODY_LIMIT}", body.len()));
            }
            let mut data = body;
            if let Some(total) = chunk.total_bytes {
                let total = body_length(total)?;
                if total < data.len() {
                    return Err(format!("Straydog chunk total_bytes {total} smaller than initial chunk {}", data.len()));
                }
                let additional = total - data.len();
                if additional > 0 && data.try_reserve_exact(additional).is_err() {
                    return Err(format!("no memory for a chunked frame body of {} MB", total >> 20));
                }
            }
            self.transfers.insert(
                key.to_string(),
                InFlight { next_seq: 1, data, started: now, last_chunk: now },
            );
            return Ok(None);
        }
        let Some(entry) = self.transfers.get_mut(key) else {
            return Err(format!("unexpected Straydog chunk seq {} without seq 0 for {key}", chunk.seq));
        };
        if chunk.seq != entry.next_seq {
            let expected = entry.next_seq;
            self.transfers.remove(key);
            return Err(format!("out-of-order Straydog chunk seq {} (expected {expected}) for {key}", chunk.seq));
        }
        let new_len = (entry.data.len() as u64).saturating_add(body.len() as u64);
        if new_len > BODY_LIMIT {
            self.transfers.remove(key);
            return Err(format!("Straydog chunked body of {new_len} bytes exceeds its limit of {BODY_LIMIT}"));
        }
        if entry.data.try_reserve(body.len()).is_err() {
            self.transfers.remove(key);
            return Err(format!("no memory for a chunked frame body of {} MB", new_len >> 20));
        }
        entry.data.extend_from_slice(&body);
        entry.next_seq += 1;
        entry.last_chunk = now;
        if chunk.eof {
            let finished = self.transfers.remove(key).expect("in-flight transfer exists");
            Ok(Some(Assembled::Complete { data: finished.data, started: finished.started }))
        } else {
            Ok(None)
        }
    }

    /// Immediately discard and free any buffered chunks for `key`.
    pub fn cancel(&mut self, key: &str) -> bool {
        self.transfers.remove(key).is_some()
    }

    /// Drop any in-flight transfers whose last chunk arrived longer than `inter_chunk_timeout` ago
    /// and return their keys so callers can fail or resume waiting sessions.
    pub fn expire_stale(&mut self, now: Instant, inter_chunk_timeout: Duration) -> Vec<String> {
        let mut expired = Vec::new();
        self.transfers.retain(|key, entry| {
            if now.saturating_duration_since(entry.last_chunk) > inter_chunk_timeout {
                expired.push(key.clone());
                false
            } else {
                true
            }
        });
        expired
    }
}

/// A buffer for `count` bytes that reports a lack of memory instead of aborting.
fn buffer(count: usize) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    body.try_reserve_exact(count).map_err(|_| format!("no memory for a frame body of {} MB", count >> 20))?;
    Ok(body)
}

/// The size of the reads a body is taken in. A pipe holds 4 KiB, and `read_to_end` sizes its reads
/// by what the last one returned: it never asks for more than a page or two, and a gigabyte then
/// crosses in a quarter of a million reads (7.5 s, for a kept conversation's 1084 MB). A read that
/// asks for megabytes is answered by the writer's write at once.
const READ_CHUNK: usize = CHUNK_BYTES;

/// Exactly `count` bytes from `reader` (blocking), an error if it ends before them.
pub fn read_body(reader: &mut impl Read, count: u64) -> Result<Vec<u8>, String> {
    let count = body_length(count)?;
    let mut body = buffer(count)?;
    let mut chunk = vec![0u8; count.min(READ_CHUNK)];
    while body.len() < count {
        let wanted = (count - body.len()).min(chunk.len());
        match reader.read(&mut chunk[..wanted]) {
            Ok(0) => return Err(format!("Straydog frame body ended after {} of {count} bytes", body.len())),
            Ok(read) => body.extend_from_slice(&chunk[..read]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(body)
}

/// [`read_body`] from an asynchronous reader.
pub async fn read_body_async(reader: &mut (impl AsyncRead + Unpin), count: u64) -> Result<Vec<u8>, String> {
    let count = body_length(count)?;
    let mut body = buffer(count)?;
    let read = (&mut *reader).take(count as u64).read_to_end(&mut body).await.map_err(|error| error.to_string())?;
    if read != count {
        return Err(format!("Straydog frame body ended after {read} of {count} bytes"));
    }
    Ok(body)
}

/// `header` (its `bytes` set to `body`'s length) as a line, then `body`, written to `out` and flushed.
pub fn write_with_body(out: &mut impl Write, header: &serde_json::Value, body: &[u8]) -> std::io::Result<()> {
    let mut header = header.clone();
    header["bytes"] = body.len().into();
    let mut line = serde_json::to_vec(&header).expect("frames serialize");
    line.push(b'\n');
    out.write_all(&line)?;
    out.write_all(body)?;
    out.flush()
}

/// Write a single chunk frame (`seq`, `eof`, `bytes`, optional `total_bytes`) followed by raw `chunk` bytes.
pub fn write_chunk_with_total(
    out: &mut impl Write,
    header: &serde_json::Value,
    seq: u64,
    eof: bool,
    chunk: &[u8],
    total_bytes: Option<u64>,
) -> std::io::Result<()> {
    let mut header = header.clone();
    header["seq"] = seq.into();
    header["eof"] = eof.into();
    header["bytes"] = chunk.len().into();
    if let Some(total) = total_bytes {
        header["total_bytes"] = total.into();
    }
    let mut line = serde_json::to_vec(&header).expect("frames serialize");
    line.push(b'\n');
    out.write_all(&line)?;
    if !chunk.is_empty() {
        out.write_all(chunk)?;
    }
    out.flush()
}

/// Write a single chunk frame (`seq`, `eof`, `bytes`) followed by raw `chunk` bytes.
pub fn write_chunk(
    out: &mut impl Write,
    header: &serde_json::Value,
    seq: u64,
    eof: bool,
    chunk: &[u8],
) -> std::io::Result<()> {
    write_chunk_with_total(out, header, seq, eof, chunk, None)
}

/// Write a full payload as one or more [`CHUNK_BYTES`] chunks.
pub fn write_chunked(out: &mut impl Write, header: &serde_json::Value, body: &[u8]) -> std::io::Result<()> {
    if body.is_empty() {
        return write_chunk_with_total(out, header, 0, true, &[], Some(0));
    }
    let total = body.len() as u64;
    let total_chunks = body.len().div_ceil(CHUNK_BYTES);
    for (seq, chunk) in body.chunks(CHUNK_BYTES).enumerate() {
        let eof = seq + 1 == total_chunks;
        let hint = if seq == 0 { Some(total) } else { None };
        write_chunk_with_total(out, header, seq as u64, eof, chunk, hint)?;
    }
    Ok(())
}

/// Write an abort frame (`abort: true, eof: true, bytes: 0`) to cancel an in-flight chunked transfer.
pub fn write_abort(out: &mut impl Write, header: &serde_json::Value, reason: &str) -> std::io::Result<()> {
    let mut header = header.clone();
    header["abort"] = true.into();
    header["eof"] = true.into();
    header["bytes"] = 0u64.into();
    if !reason.is_empty() {
        header["reason"] = reason.into();
    }
    let mut line = serde_json::to_vec(&header).expect("frames serialize");
    line.push(b'\n');
    out.write_all(&line)?;
    out.flush()
}

/// Async helper to write one chunk frame with a `pyjson::Value` header (runtime -> worker),
/// optionally carrying `total_bytes` on chunk 0 so the receiver can `try_reserve_exact`.
pub async fn write_chunk_with_total_async(
    out: &mut (impl AsyncWrite + Unpin),
    header: &pyjson::Value,
    seq: u64,
    eof: bool,
    chunk: &[u8],
    total_bytes: Option<u64>,
) -> Result<(), String> {
    let mut header = header.clone();
    if let pyjson::Value::Object(entries) = &mut header {
        entries.retain(|(key, _)| !matches!(key.as_str(), "bytes" | "seq" | "eof" | "abort" | "total_bytes"));
        entries.push(("seq".to_string(), pyjson::Value::Int(i128::from(seq))));
        entries.push(("eof".to_string(), pyjson::Value::Bool(eof)));
        entries.push(("bytes".to_string(), pyjson::Value::Int(chunk.len() as i128)));
        if let Some(total) = total_bytes {
            entries.push(("total_bytes".to_string(), pyjson::Value::Int(i128::from(total))));
        }
    }
    let mut line = pyjson::dumps(&header).into_bytes();
    line.push(b'\n');
    out.write_all(&line).await.map_err(|exc| exc.to_string())?;
    if !chunk.is_empty() {
        out.write_all(chunk).await.map_err(|exc| exc.to_string())?;
    }
    out.flush().await.map_err(|exc| exc.to_string())
}

/// Async helper to write one chunk frame with a `pyjson::Value` header (runtime -> worker).
pub async fn write_chunk_async(
    out: &mut (impl AsyncWrite + Unpin),
    header: &pyjson::Value,
    seq: u64,
    eof: bool,
    chunk: &[u8],
) -> Result<(), String> {
    write_chunk_with_total_async(out, header, seq, eof, chunk, None).await
}

/// Async helper to write an abort frame with a `pyjson::Value` header (runtime -> worker).
pub async fn write_abort_async(
    out: &mut (impl AsyncWrite + Unpin),
    header: &pyjson::Value,
    reason: &str,
) -> Result<(), String> {
    let mut header = header.clone();
    if let pyjson::Value::Object(entries) = &mut header {
        entries.retain(|(key, _)| !matches!(key.as_str(), "bytes" | "seq" | "eof" | "abort" | "reason"));
        entries.push(("abort".to_string(), pyjson::Value::Bool(true)));
        entries.push(("eof".to_string(), pyjson::Value::Bool(true)));
        entries.push(("bytes".to_string(), pyjson::Value::Int(0)));
        if !reason.is_empty() {
            entries.push(("reason".to_string(), pyjson::Value::Str(reason.to_string())));
        }
    }
    let mut line = pyjson::dumps(&header).into_bytes();
    line.push(b'\n');
    out.write_all(&line).await.map_err(|exc| exc.to_string())?;
    out.flush().await.map_err(|exc| exc.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{BufRead, Cursor};

    /// A frame with a body reads back as it was written, and the frame after it is where it should be.
    #[test]
    fn a_body_follows_its_header_exactly() {
        let body: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
        let mut wire = Vec::new();
        write_with_body(&mut wire, &json!({"id": "a", "event": "prefix_state"}), &body).unwrap();
        wire.extend_from_slice(b"{\"id\":\"b\"}\n");
        let mut reader = Cursor::new(wire);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let header: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!((header["id"].as_str(), header["bytes"].as_u64()), (Some("a"), Some(100_000)));
        assert_eq!(read_body(&mut reader, header["bytes"].as_u64().unwrap()).unwrap(), body);
        let mut next = String::new();
        reader.read_line(&mut next).unwrap();
        assert_eq!(next, "{\"id\":\"b\"}\n", "the frame after the body is read whole");
    }

    /// A body arrives whole from a reader that gives a few bytes a read, as a pipe does, and one that is interrupted goes on.
    #[test]
    fn a_body_is_taken_from_a_reader_that_gives_a_little_at_a_time() {
        struct Dribble<'a> {
            data: &'a [u8],
            calls: usize,
        }
        impl Read for Dribble<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                self.calls += 1;
                if self.calls % 5 == 0 {
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let n = out.len().min(self.data.len()).min(1 + self.calls % 4093);
                out[..n].copy_from_slice(&self.data[..n]);
                self.data = &self.data[n..];
                Ok(n)
            }
        }
        let body: Vec<u8> = (0..=255u8).cycle().take(300_000).collect();
        let mut reader = Dribble { data: &body, calls: 0 };
        assert_eq!(read_body(&mut reader, 300_000).unwrap(), body);
        // (a body longer than one read's chunk, from a reader that gives it all at once)
        let long: Vec<u8> = (0..=255u8).cycle().take(READ_CHUNK * 2 + 17).collect();
        assert_eq!(read_body(&mut Cursor::new(long.clone()), long.len() as u64).unwrap(), long);
        assert_eq!(read_body(&mut Dribble { data: &body[..10], calls: 0 }, 11).unwrap_err(), "Straydog frame body ended after 10 of 11 bytes");
    }

    /// A body that ends before its count is an error naming how far it got, and a count over the limit is refused before a byte is read or a
    /// buffer is made.
    #[test]
    fn a_short_body_and_an_oversized_count_are_refused() {
        let mut reader = Cursor::new(vec![7u8; 10]);
        let short = read_body(&mut reader, 25).unwrap_err();
        assert!(short.contains("ended after 10 of 25 bytes"), "{short}");
        let mut untouched = Cursor::new(vec![7u8; 10]);
        let over = read_body(&mut untouched, BODY_LIMIT + 1).unwrap_err();
        assert!(over.contains("exceeds its limit"), "{over}");
        assert_eq!(untouched.position(), 0, "nothing was read");
        assert_eq!(read_body(&mut Cursor::new(Vec::new()), 0).unwrap(), Vec::<u8>::new());
        assert_eq!(body_length(BODY_LIMIT).unwrap() as u64, BODY_LIMIT);
    }

    /// The same, for the server's side of the pipe: a body written in pieces is read whole, a short one is an error, an oversized count refused.
    #[tokio::test]
    async fn the_server_reads_a_body_whole_or_says_why_not() {
        let (mut worker, server) = tokio::io::duplex(1024);
        let body: Vec<u8> = (0..=255u8).cycle().take(50_000).collect();
        let sent = body.clone();
        let writing = tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            for piece in sent.chunks(777) {
                worker.write_all(piece).await.unwrap();
            }
            worker
        });
        let mut reader = tokio::io::BufReader::new(server);
        assert_eq!(read_body_async(&mut reader, 50_000).await.unwrap(), body);
        drop(writing.await.unwrap());
        // (the worker ended before the rest)
        let short = read_body_async(&mut reader, 10).await.unwrap_err();
        assert!(short.contains("ended after 0 of 10 bytes"), "{short}");
        assert!(read_body_async(&mut reader, BODY_LIMIT + 1).await.unwrap_err().contains("exceeds its limit"));
    }

    /// Multi-chunk (> 4 MiB) payload roundtrips with interleaved JSON control frames between chunks.
    #[test]
    fn chunked_payload_roundtrips_with_interleaved_frames() {
        let payload: Vec<u8> = (0..=255u8).cycle().take(CHUNK_BYTES * 2 + 1234).collect();
        let mut wire = Vec::new();
        let base = json!({"id": "prefix-state", "event": "prefix_state"});
        let chunks: Vec<&[u8]> = payload.chunks(CHUNK_BYTES).collect();
        assert_eq!(chunks.len(), 3);
        write_chunk(&mut wire, &base, 0, false, chunks[0]).unwrap();
        wire.extend_from_slice(b"{\"id\":\"job-1\",\"event\":\"delta\",\"content\":\"hi\"}\n");
        write_chunk(&mut wire, &base, 1, false, chunks[1]).unwrap();
        wire.extend_from_slice(b"{\"id\":\"job-2\",\"event\":\"heartbeat\"}\n");
        write_chunk(&mut wire, &base, 2, true, chunks[2]).unwrap();

        let mut reader = Cursor::new(wire);
        let mut assembler = ChunkAssembler::new();
        let mut interleaved = Vec::new();
        let mut assembled = None;
        let now = Instant::now();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let header: serde_json::Value = serde_json::from_str(&line).unwrap();
            if header["event"] == "prefix_state" {
                let ch = ChunkHeader::from_json(&header).unwrap();
                let data = read_body(&mut reader, ch.bytes).unwrap();
                if let Some(done) = assembler.push("prefix-state", ch, data, None, now).unwrap() {
                    assembled = Some(done);
                }
            } else {
                interleaved.push(header);
            }
        }
        assert_eq!(interleaved.len(), 2);
        assert_eq!(interleaved[0]["event"], "delta");
        assert_eq!(interleaved[1]["event"], "heartbeat");
        match assembled {
            Some(Assembled::Complete { data, .. }) => assert_eq!(data, payload),
            other => panic!("expected complete assembly, got {other:?}"),
        }
        assert!(!assembler.is_active("prefix-state"));
    }

    /// Abort releases buffered chunks immediately; out-of-order seq and inter-chunk timeout are caught.
    #[test]
    fn chunk_assembler_abort_order_and_expiry() {
        let mut assembler = ChunkAssembler::new();
        let t0 = Instant::now();
        // Start transfer, then abort -> frees immediately.
        assert_eq!(
            assembler.push("k1", ChunkHeader { seq: 0, eof: false, abort: false, bytes: 4, total_bytes: Some(8) }, vec![1, 2, 3, 4], None, t0).unwrap(),
            None
        );
        assert!(assembler.is_active("k1"));
        assert_eq!(
            assembler.push("k1", ChunkHeader { seq: 1, eof: true, abort: true, bytes: 0, total_bytes: None }, Vec::new(), Some("cancelled".into()), t0).unwrap(),
            Some(Assembled::Aborted { reason: Some("cancelled".into()) })
        );
        assert!(!assembler.is_active("k1"));

        // Out-of-order sequence errors and drops buffer.
        assembler.push("k2", ChunkHeader { seq: 0, eof: false, abort: false, bytes: 2, total_bytes: None }, vec![9, 8], None, t0).unwrap();
        let err = assembler.push("k2", ChunkHeader { seq: 2, eof: true, abort: false, bytes: 2, total_bytes: None }, vec![7, 6], None, t0).unwrap_err();
        assert!(err.contains("out-of-order"), "{err}");
        assert!(!assembler.is_active("k2"));

        // Duplicate seq 0 on active transfer errors and drops buffer.
        assembler.push("kdup", ChunkHeader { seq: 0, eof: false, abort: false, bytes: 2, total_bytes: None }, vec![1, 2], None, t0).unwrap();
        let dup_err = assembler.push("kdup", ChunkHeader { seq: 0, eof: false, abort: false, bytes: 2, total_bytes: None }, vec![3, 4], None, t0).unwrap_err();
        assert!(dup_err.contains("duplicate"), "{dup_err}");
        assert!(!assembler.is_active("kdup"));

        // Invalid bytes field in JSON header is rejected.
        assert!(ChunkHeader::from_json(&json!({"bytes": -5})).is_err());
        assert!(ChunkHeader::from_json(&json!({"bytes": "bad"})).is_err());
        assert!(ChunkHeader::from_json(&json!({"total_bytes": -1})).is_err());

        // Inter-chunk timeout expires stale transfers.
        assembler.push("k3", ChunkHeader { seq: 0, eof: false, abort: false, bytes: 2, total_bytes: None }, vec![1, 2], None, t0).unwrap();
        assert!(assembler.expire_stale(t0 + Duration::from_secs(29), Duration::from_secs(30)).is_empty());
        assert_eq!(assembler.expire_stale(t0 + Duration::from_secs(31), Duration::from_secs(30)), vec!["k3".to_string()]);
        assert!(!assembler.is_active("k3"));
    }
}
