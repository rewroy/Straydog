//! A request's images, for a model that reads them (DeepSeek-V4.1 and Qwen3.8 beside their vision encoders).
//!
//! Each image part of a message (`image_url` with a `data:` URL, or a base64 `image` source)
//! leaves the messages as a text part holding a marker of its own. The template renders a text
//! part where it would an image (joined to its neighbors alike), but it reorders tool results, so
//! the markers say which image each place takes. The prompt's ids then come a piece at a time: the
//! text between markers encoded, and in each marker's place its image's span of positions (each
//! with its own id: [`straydog_engine::arch::deepseek41::engine::IMAGE_TOKEN`] and up). Qwen3.8's template
//! writes `<|vision_start|><|image_pad|><|vision_end|>` where an image is: a marker's place takes those tokens,
//! the pad grown to the image's merged grid.

use sha2::{Digest, Sha256};
use straydog_engine::arch::deepseek41::engine::IMAGE_TOKEN;
use straydog_engine::pyjson::Value;
use straydog_engine::qwen_vision::{self, Prepared, VISION_END, VISION_START};
use straydog_engine::text::{Text, TextError};
use straydog_engine::vision::{self, Patches, Plan, VisionConfig};

const MARK: char = '\u{f8ff}';
const MARKER: &str = "\u{f8ff}straydog-image-";

fn marker(index: usize) -> String {
    format!("{MARKER}{index}{MARK}")
}

/// An image of the request: its encoded bytes' digest and what its encoder takes.
pub struct Image {
    pub digest: [u8; 32],
    /// Its size for the encoder, which says how long its span is.
    pub shape: Shape,
    /// What the encoder takes. None for an image whose rows are kept from an earlier request ([`known`]), which is not decoded again.
    pub input: Option<Input>,
}

/// An image's size for its model's encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// DeepSeek-V4.1's plan.
    DeepSeek(Plan),
    /// Inkling-2-Mini's token grid (40x40 pixels a token).
    Inkling { rows: usize, columns: usize },
    /// Muse-Glimmer-1.5's merged token grid (28x28 pixels a token).
    Muse { rows: usize, columns: usize },
    /// NemoChonk's merged token grid (28x28 pixels a token; emits `rows - 1` `[IMG_BREAK]` rows between rows).
    Nemo { rows: usize, columns: usize },
}

impl Shape {
    /// The positions its span takes.
    pub fn tokens(&self) -> usize {
        match self {
            Shape::DeepSeek(plan) => plan.tokens(),
            Shape::Inkling { rows, columns } | Shape::Muse { rows, columns } => rows * columns,
            Shape::Nemo { rows, columns } => rows * columns + rows.saturating_sub(1),
        }
    }
}

/// What an image's encoder takes.
pub enum Input {
    DeepSeek(Patches),
    Inkling(straydog_engine::inkling_vision::Prepared),
    Muse(straydog_engine::muse_vision::Prepared),
    Nemo(straydog_engine::nemo_vision::Prepared),
}

impl Input {
    /// Borrow this prepared image as the architecture-agnostic [`straydog_engine::arch::served::VisionInput`].
    pub fn as_vision_input(&self) -> straydog_engine::arch::served::VisionInput<'_> {
        use straydog_engine::arch::served::VisionInput;
        match self {
            Input::DeepSeek(p) => VisionInput::DeepSeek(p),
            Input::Inkling(p) => VisionInput::Inkling(p),
            Input::Muse(p) => VisionInput::Muse(p),
            Input::Nemo(p) => VisionInput::Nemo(p),
        }
    }
}

impl Image {
    /// The ids of its span: from its digest, consecutive.
    fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        span_ids(&self.digest, self.shape.tokens())
    }
}

/// The digest an image is known by: its encoded bytes'.
pub fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// An image sent again, whose encoder rows are kept, with its plan from when it was first prepared: a conversation sends all its images with every
/// request, and decoding each again was ~15 ms an image of every request's first token (0.37 s of 2 s at the 24 screenshots of an agent's page checks).
pub fn known(digest: [u8; 32], shape: Shape) -> Image {
    Image { digest, shape, input: None }
}

/// An image part as the request gave it: its encoded bytes, or the digest of an image sent before whose rows the worker keeps ([`HELD`]).
#[derive(Debug, PartialEq, Eq)]
pub enum Taken {
    Bytes(Vec<u8>),
    Held([u8; 32]),
}

/// An `image_url` that names an image sent before by the SHA-256 of its encoded bytes, `sha256:` and 64 lowercase hex digits: a conversation
/// sends all its images with every request, 97% of an agent's 4.3 GB over a day's 308 requests (30 MB a request at 38 screenshots). A worker
/// that no longer keeps it refuses the request as [`NOT_HELD`], and the client sends the bytes again.
pub const HELD: &str = "sha256:";

/// The kind of the error a request whose image references the worker does not keep fails with (the API's error `type`).
pub const NOT_HELD: &str = straydog_api::IMAGE_NOT_HELD;

/// The messages with each image part replaced by its marker, and the images in marker order. Text holding a marker's prefix is refused.
pub fn take(messages: &Value) -> Result<(Value, Vec<Taken>), String> {
    take_for(messages, false)
}

/// Like [`take`]; when `media_marker` is true (NemoChonk), emits `{"type": "media_marker", "text": marker}`
/// so the chat template preserves native image ordering and separator rules.
pub fn take_for(messages: &Value, media_marker: bool) -> Result<(Value, Vec<Taken>), String> {
    let mut images = Vec::new();
    let Value::Array(list) = messages else { return Ok((messages.clone(), images)) };
    let mut out = Vec::with_capacity(list.len());
    for message in list {
        let Value::Object(fields) = message else {
            out.push(message.clone());
            continue;
        };
        let mut kept = Vec::with_capacity(fields.len());
        for (key, value) in fields {
            let value = match (key.as_str(), value) {
                ("content", Value::Array(parts)) => {
                    Value::Array(parts.iter().map(|part| part_of(part, &mut images, media_marker)).collect::<Result<_, _>>()?)
                }
                ("content", Value::Str(text)) if text.contains(MARKER) => return Err("message text holds Straydog's image marker".into()),
                _ => value.clone(),
            };
            kept.push((key.clone(), value));
        }
        out.push(Value::Object(kept));
    }
    Ok((Value::Array(out), images))
}

fn part_of(part: &Value, images: &mut Vec<Taken>, media_marker: bool) -> Result<Value, String> {
    let kind = if media_marker { "media_marker" } else { "text" };
    let marker_part = |text: String| Value::Object(vec![("type".into(), Value::Str(kind.into())), ("text".into(), Value::Str(text))]);
    let image = match part.get("type").and_then(Value::as_str) {
        Some("image_url") => {
            let url = match part.get("image_url") {
                Some(Value::Str(url)) => url.as_str(),
                Some(object) => object.get("url").and_then(Value::as_str).ok_or("an image_url part without a url")?,
                None => return Err("an image_url part without a url".into()),
            };
            match url.strip_prefix(HELD) {
                Some(hex) => Taken::Held(held_digest(hex).ok_or("an image named by its digest must be sha256: and 64 lowercase hex digits")?),
                None => Taken::Bytes(data_url(url)?),
            }
        }
        Some("image") => {
            let source = part.get("source").ok_or("an image part without a source")?;
            match (source.get("type").and_then(Value::as_str), source.get("data").and_then(Value::as_str)) {
                (Some("base64"), Some(data)) => Taken::Bytes(base64(data)?),
                (Some("url"), _) => Taken::Bytes(data_url(source.get("url").and_then(Value::as_str).unwrap_or_default())?),
                _ => return Err("an image source must be base64 data or a data URL".into()),
            }
        }
        Some("text") if part.get("text").and_then(Value::as_str).is_some_and(|text| text.contains(MARKER)) => {
            return Err("message text holds Straydog's image marker".into());
        }
        _ => return Ok(part.clone()),
    };
    images.push(image);
    Ok(marker_part(marker(images.len() - 1)))
}

/// The digest `hex` spells: 64 lowercase hex digits, as [`hex_digest`] writes them.
pub fn held_digest(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut digest = [0u8; 32];
    for (at, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[at * 2..at * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

/// A digest as an image part names it, after [`HELD`].
pub fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A request's failure for images it names by digest that the worker does not keep (their rows went, or the worker started again): the client
/// sends the request again with their bytes. The message names the first.
pub fn not_held(digests: &[[u8; 32]]) -> String {
    format!("Straydog does not hold {} of the images named by digest ({HELD}{}{}); send their bytes", digests.len(),
            hex_digest(&digests[0]), if digests.len() > 1 { " and others" } else { "" })
}

/// A `data:` URL's bytes (base64); the server fetches no other URL.
fn data_url(url: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("an image URL must be a data: URL (Straydog fetches nothing)".into());
    };
    let (header, payload) = rest.split_once(',').ok_or("a malformed data URL")?;
    if !header.ends_with(";base64") {
        return Err("an image data URL must be base64".into());
    }
    base64(payload)
}

/// What each byte is to [`base64`]: its six bits, [`SKIPPED`] or [`INVALID`].
const BASE64: [u8; 256] = {
    let mut table = [INVALID; 256];
    let mut at = 0;
    while at < 26 {
        table[b'A' as usize + at] = at as u8;
        table[b'a' as usize + at] = 26 + at as u8;
        at += 1;
    }
    let mut digit = 0;
    while digit < 10 {
        table[b'0' as usize + digit] = 52 + digit as u8;
        digit += 1;
    }
    (table[b'+' as usize], table[b'-' as usize], table[b'/' as usize], table[b'_' as usize]) = (62, 62, 63, 63);
    (table[b'=' as usize], table[b'\n' as usize], table[b'\r' as usize], table[b' ' as usize]) = (SKIPPED, SKIPPED, SKIPPED, SKIPPED);
    table
};
const SKIPPED: u8 = 64;
const INVALID: u8 = 128;

/// Either alphabet, padding and line breaks left out. Four characters at a time where they are all data: a conversation sends all its
/// images with every request, and a character at a time took 63 ms of a request with 26 screenshots of 400 KB.
fn base64(text: &str) -> Result<Vec<u8>, String> {
    let too_large = || format!("an image of more than {} MB", vision::MAX_BYTES >> 20);
    let input = text.as_bytes();
    let mut out = Vec::with_capacity((input.len() / 4 * 3).min(vision::MAX_BYTES + 3));
    let (mut bits, mut count, mut at) = (0u32, 0u32, 0);
    while at < input.len() {
        if count == 0 && at + 4 <= input.len() {
            let [a, b, c, d] = [0, 1, 2, 3].map(|offset| BASE64[input[at + offset] as usize]);
            if (a | b | c | d) < SKIPPED {
                let group = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
                out.extend_from_slice(&[(group >> 16) as u8, (group >> 8) as u8, group as u8]);
                if out.len() > vision::MAX_BYTES {
                    return Err(too_large());
                }
                at += 4;
                continue;
            }
        }
        let value = BASE64[input[at] as usize];
        at += 1;
        match value {
            SKIPPED => continue,
            INVALID => return Err("invalid base64 image data".into()),
            _ => {}
        }
        bits = (bits << 6) | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
        if out.len() > vision::MAX_BYTES {
            return Err(too_large());
        }
    }
    Ok(out)
}

/// Decode an image and cut it into the encoder's patches.
pub fn prepare(bytes: &[u8]) -> Result<Image, String> {
    let rgb = vision::decode(bytes)?;
    let patches = vision::patches(&rgb, &VisionConfig::DEEPSEEK41);
    Ok(Image { digest: digest(bytes), shape: Shape::DeepSeek(patches.plan), input: Some(Input::DeepSeek(patches)) })
}

/// An Inkling-2-Mini request's image: decoded (upright, any transparency laid over the processor's checkerboard) and ready for its
/// tower, one token a 40x40 square.
pub fn prepare_inkling(bytes: &[u8]) -> Result<Image, String> {
    let prepared = straydog_engine::inkling_vision::prepare(vision::decode_composited(bytes)?)?;
    Ok(Image { digest: digest(bytes), shape: Shape::Inkling { rows: prepared.rows, columns: prepared.columns },
               input: Some(Input::Inkling(prepared)) })
}

/// A Muse-Glimmer-1.5 request's image: decoded upright and Lanczos-3 resized to a 28px cell grid (<= 1024 tokens).
pub fn prepare_muse(bytes: &[u8]) -> Result<Image, String> {
    let rgb = vision::decode_upright(bytes)?;
    let prepared = straydog_engine::muse_vision::prepare(&rgb)?;
    Ok(Image {
        digest: digest(bytes),
        shape: Shape::Muse { rows: prepared.rows, columns: prepared.columns },
        input: Some(Input::Muse(prepared)),
    })
}

/// A NemoChonk request's image: decoded upright and OpenCV-bicubic resized to a 28px cell grid (longest edge <= 1540px).
pub fn prepare_nemo(bytes: &[u8]) -> Result<Image, String> {
    let rgb = vision::decode_upright(bytes)?;
    let prepared = straydog_engine::nemo_vision::prepare(&rgb)?;
    Ok(Image {
        digest: digest(bytes),
        shape: Shape::Nemo { rows: prepared.rows, columns: prepared.columns },
        input: Some(Input::Nemo(prepared)),
    })
}

/// Wrap every image marker in `prompt` with `prefix` before and `suffix` after.
fn wrap_markers(prompt: &str, prefix: &str, suffix: &str) -> String {
    let mut out = String::with_capacity(prompt.len() + 64);
    let mut rest = prompt;
    while let Some(at) = rest.find(MARKER) {
        out.push_str(&rest[..at]);
        let after = &rest[at + MARKER.len()..];
        let Some(end) = after.find(MARK) else {
            out.push_str(&rest[at..]);
            return out;
        };
        let marker_end = at + MARKER.len() + end + MARK.len_utf8();
        out.push_str(prefix);
        out.push_str(&rest[at..marker_end]);
        out.push_str(suffix);
        rest = &rest[marker_end..];
    }
    out.push_str(rest);
    out
}

/// NemoChonk's rendered prompt with `[IMG_END]` appended immediately after each image marker.
pub fn nemo_prompt(prompt: &str) -> String {
    wrap_markers(prompt, "", straydog_engine::nemo_vision::IMG_END_STR)
}

/// Muse-Glimmer's rendered prompt with each image marker wrapped in `<|image_start|>` and `<|image_end|>`.
pub fn muse_prompt(prompt: &str) -> String {
    use straydog_engine::muse_vision::{IMAGE_END_STR, IMAGE_START_STR};
    wrap_markers(prompt, IMAGE_START_STR, IMAGE_END_STR)
}

/// Inkling-2-Mini's rendered prompt with each image's part opened as an image: its template writes the text part an image's marker
/// stands in as `<|content_text|>` and the marker, and an image's part is `<|content_image|>` and its tokens. Err where a marker is not
/// a part's whole text.
pub fn inkling_prompt(prompt: &str) -> Result<String, String> {
    use straydog_engine::inkling_vision::{CONTENT_IMAGE, CONTENT_TEXT};
    let opened = prompt.replace(&format!("{CONTENT_TEXT}{MARKER}"), &format!("{CONTENT_IMAGE}{MARKER}"));
    // (each marker now opens an image part and closes it: `<|content_image|>`, the marker, `<|end_message|>`)
    let mut rest = opened.as_str();
    while let Some(at) = rest.find(MARKER) {
        let after = &rest[at + MARKER.len()..];
        let end = after.find(MARK).ok_or("a malformed image marker in the prompt")?;
        if !rest[..at].ends_with(CONTENT_IMAGE) || !after[end + MARK.len_utf8()..].starts_with("<|end_message|>") {
            return Err("an image inside a text part: Inkling-2-Mini reads an image only as a part of its own".into());
        }
        rest = &after[end + MARK.len_utf8()..];
    }
    Ok(opened)
}

/// A Qwen3.8 request's image: its encoded bytes' digest and what its encoder takes.
pub struct QwenImage {
    pub digest: [u8; 32],
    /// Its grid of merged tokens (rows, columns), which its positions are of.
    pub grid: (usize, usize),
    /// What its encoder takes. None for an image whose rows are kept from an earlier request ([`known_qwen`]), which is not decoded again.
    pub prepared: Option<Prepared>,
}

impl QwenImage {
    /// How long its span is.
    pub fn tokens(&self) -> usize {
        self.grid.0 * self.grid.1
    }
}

/// [`known`], for Qwen3.8: an image sent again, whose rows are kept, with the grid it had when it was first prepared.
pub fn known_qwen(digest: [u8; 32], grid: (usize, usize)) -> QwenImage {
    QwenImage { digest, grid, prepared: None }
}

/// Decode an image and size it for Qwen3.8's encoder.
pub fn prepare_qwen(bytes: &[u8]) -> Result<QwenImage, String> {
    let rgb = vision::decode_upright(bytes)?;
    let prepared = qwen_vision::prepare(&rgb)?;
    Ok(QwenImage { digest: digest(bytes), grid: prepared.grid(), prepared: Some(prepared) })
}

/// The ids of a span of `count` positions: from its image's digest, consecutive, past the vocabulary.
fn span_ids(digest: &[u8; 32], count: usize) -> impl Iterator<Item = u32> {
    let first = u32::from_le_bytes(digest[..4].try_into().unwrap());
    (0..count as u32).map(move |offset| IMAGE_TOKEN | (first.wrapping_add(offset) & !IMAGE_TOKEN))
}

/// Qwen3.8's prompt ids, `<|vision_start|>`, an image's span and `<|vision_end|>` in each marker's place, and where each placed
/// image's span starts.
pub fn qwen_ids(text: &Text, pieces: &[Piece<'_>], images: &[QwenImage]) -> Result<(Vec<u32>, Spans), TextError> {
    let (mut ids, mut spans) = (Vec::new(), Vec::new());
    for piece in pieces {
        match *piece {
            Piece::Text(part) => ids.extend(text.encode(part)?),
            Piece::Image(index) => {
                ids.push(VISION_START);
                spans.push((index, ids.len()));
                ids.extend(span_ids(&images[index].digest, images[index].tokens()));
                ids.push(VISION_END);
            }
        }
    }
    Ok((ids, spans))
}

/// Where each placed image's span of `ids` starts in `agreed`: the same ids where a reply read back has its held tokens over its
/// text ([`straydog_engine::model::Model::agree_with_held`]), which may be more or fewer. None if a span is not there, in order.
pub fn spans_in(spans: &[(usize, usize)], ids: &[u32], agreed: &[u32]) -> Option<Spans> {
    let mut from = 0;
    spans.iter().map(|&(index, start)| {
        let at = from + agreed[from..].iter().position(|id| *id == ids[start])?;
        from = at + 1;
        Some((index, at))
    }).collect()
}

/// A piece of a rendered prompt.
#[derive(Debug, PartialEq, Eq)]
pub enum Piece<'a> {
    Text(&'a str),
    Image(usize),
}

/// The rendered prompt cut at its markers: each of `count` images at most once.
pub fn pieces(prompt: &str, count: usize) -> Result<Vec<Piece<'_>>, String> {
    let mut pieces = Vec::new();
    let mut seen = vec![false; count];
    let mut rest = prompt;
    while let Some(at) = rest.find(MARKER) {
        let after = &rest[at + MARKER.len()..];
        let end = after.find(MARK).ok_or("a malformed image marker in the prompt")?;
        let index: usize = after[..end].parse().map_err(|_| "a malformed image marker in the prompt")?;
        if index >= count || std::mem::replace(&mut seen[index], true) {
            return Err("an image placed twice in the prompt".into());
        }
        if at > 0 {
            pieces.push(Piece::Text(&rest[..at]));
        }
        pieces.push(Piece::Image(index));
        rest = &after[end + MARK.len_utf8()..];
    }
    if !rest.is_empty() {
        pieces.push(Piece::Text(rest));
    }
    Ok(pieces)
}

/// Each placed image's index and its span's first position.
pub type Spans = Vec<(usize, usize)>;

/// The prompt's ids, each image's span in its place, and where each placed image's span starts.
pub fn ids(text: &Text, pieces: &[Piece<'_>], images: &[Image]) -> Result<(Vec<u32>, Spans), TextError> {
    let (mut ids, mut spans) = (Vec::new(), Vec::new());
    for piece in pieces {
        match *piece {
            Piece::Text(part) => ids.extend(text.encode(part)?),
            Piece::Image(index) => {
                spans.push((index, ids.len()));
                ids.extend(images[index].ids());
            }
        }
    }
    Ok((ids, spans))
}

#[cfg(test)]
mod tests {
    use super::*;
    use straydog_engine::pyjson;

    /// The four-at-a-time decoder gives what one character at a time gave, for either alphabet, with padding and line breaks anywhere,
    /// and refuses what it refused.
    #[test]
    fn base64_decodes_as_one_character_at_a_time() {
        fn one_at_a_time(text: &str) -> Result<Vec<u8>, String> {
            let mut out = Vec::new();
            let (mut bits, mut count) = (0u32, 0u32);
            for byte in text.bytes() {
                let value = match byte {
                    b'A'..=b'Z' => byte - b'A',
                    b'a'..=b'z' => byte - b'a' + 26,
                    b'0'..=b'9' => byte - b'0' + 52,
                    b'+' | b'-' => 62,
                    b'/' | b'_' => 63,
                    b'=' | b'\n' | b'\r' | b' ' => continue,
                    _ => return Err("invalid base64 image data".into()),
                };
                bits = (bits << 6) | u32::from(value);
                count += 6;
                if count >= 8 {
                    count -= 8;
                    out.push((bits >> count) as u8);
                }
            }
            Ok(out)
        }
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/-_= \r\n";
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for length in 0..300 {
            for _ in 0..8 {
                let text: String = (0..length).map(|_| alphabet[(next() % alphabet.len() as u64) as usize] as char).collect();
                assert_eq!(base64(&text), one_at_a_time(&text), "{text:?}");
                let mut bad = text.clone();
                bad.insert((next() % (length as u64 + 1)) as usize, ['!', '.', '\t', '\u{e9}'][(next() % 4) as usize]);
                assert_eq!(base64(&bad), one_at_a_time(&bad), "{bad:?}");
            }
        }
        assert_eq!(base64("AAEC").unwrap(), [0, 1, 2]);
        assert_eq!(base64("/w==").unwrap(), [255]);
        assert!(base64(&"A".repeat((vision::MAX_BYTES + 3) / 3 * 4 + 8)).unwrap_err().contains("more than"));
    }

    /// An image named by its digest is taken as that digest, in its place among the others; a malformed digest is refused.
    #[test]
    fn an_image_named_by_its_digest_is_taken_as_held() {
        let hex = "0123456789abcdef".repeat(4);
        let messages = pyjson::parse(&format!(r#"[{{"role": "user", "content": [{{"type": "image_url", "image_url": {{"url": "data:image/png;base64,AAEC"}}}},
            {{"type": "image_url", "image_url": {{"url": "sha256:{hex}"}}}}, {{"type": "image_url", "image_url": "sha256:{hex}"}}]}}]"#)).unwrap();
        let (_, images) = take(&messages).unwrap();
        let digest = held_digest(&hex).unwrap();
        assert_eq!(images, [Taken::Bytes(vec![0, 1, 2]), Taken::Held(digest), Taken::Held(digest)]);
        assert_eq!(hex_digest(&digest), hex);
        assert_eq!(&digest[..4], &[0x01, 0x23, 0x45, 0x67]);
        for bad in ["sha256:", "sha256:0123", &format!("sha256:{}", hex.to_uppercase()), &format!("sha256:{hex}0"), &format!("sha256:{}g", &hex[1..])] {
            let messages = pyjson::parse(&format!(r#"[{{"role": "user", "content": [{{"type": "image_url", "image_url": {{"url": "{bad}"}}}}]}}]"#)).unwrap();
            assert!(take(&messages).unwrap_err().contains("64 lowercase hex digits"), "{bad}");
        }
        assert_eq!(not_held(&[digest]), format!("Straydog does not hold 1 of the images named by digest (sha256:{hex}); send their bytes"));
    }

    #[test]
    fn image_parts_become_markers() {
        let messages = pyjson::parse(r#"[{"role": "user", "content": [{"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAEC"}}]},
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "image", "source": {"type": "base64", "data": "/w=="}}]}]"#).unwrap();
        let (taken, images) = take(&messages).unwrap();
        assert_eq!(images, [Taken::Bytes(vec![0, 1, 2]), Taken::Bytes(vec![255])]);
        let Value::Array(list) = &taken else { panic!("messages") };
        let Some(Value::Array(parts)) = list[0].get("content") else { panic!("content") };
        assert_eq!(parts[1].get("text").and_then(Value::as_str), Some(marker(0).as_str()));
        assert!(take(&pyjson::parse(r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]"#)
            .unwrap()).unwrap_err().contains("data: URL"));
    }

    /// Decides: Inkling-2-Mini's template writes an image's marker as a text part; its part is opened as an image's instead, and a marker
    /// inside a longer text part is refused.
    #[test]
    fn an_inkling_image_part_is_opened_as_an_image() {
        let prompt = format!("<|message_user|><|content_text|>{}<|end_message|><|message_user|><|content_text|>look<|end_message|>", marker(0));
        let opened = inkling_prompt(&prompt).unwrap();
        assert_eq!(opened, format!("<|message_user|><|content_image|>{}<|end_message|><|message_user|><|content_text|>look<|end_message|>", marker(0)));
        assert_eq!(pieces(&opened, 1).unwrap()[1], Piece::Image(0));
        let inside = format!("<|message_user|><|content_text|>see {} here<|end_message|>", marker(0));
        assert!(inkling_prompt(&inside).is_err());
    }

    #[test]
    fn a_prompt_is_cut_at_its_markers() {
        let prompt = format!("a{}b{}", marker(1), marker(0));
        assert_eq!(pieces(&prompt, 2).unwrap(), [Piece::Text("a"), Piece::Image(1), Piece::Text("b"), Piece::Image(0)]);
        assert!(pieces(&format!("{}{}", marker(0), marker(0)), 1).is_err());
    }

    /// A marker's place takes `<|vision_start|>`, one id a merged token and `<|vision_end|>`, the same ids for the same bytes.
    #[test]
    fn a_qwen_image_is_its_span_between_the_vision_tokens() {
        let text = Text::new(br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}"#).unwrap();
        // 512x256: 16 merged columns by 8 rows
        let image = qwen_vision::prepare(&vision::Rgb { width: 512, height: 256, pixels: vec![9; 512 * 256 * 3] }).unwrap();
        assert_eq!((image.grid(), image.tokens()), ((8, 16), 128));
        assert_eq!(image.grid().0 * image.grid().1, image.tokens());
        let images = [QwenImage { digest: [7; 32], grid: image.grid(), prepared: Some(image) }];
        let prompt = format!("a{}a", marker(0));
        let pieces = pieces(&prompt, 1).unwrap();
        let (ids, spans) = qwen_ids(&text, &pieces, &images).unwrap();
        assert_eq!(spans, [(0, 2)]);
        assert_eq!(ids.len(), 1 + 1 + 128 + 1 + 1);
        assert_eq!((ids[1], ids[130]), (VISION_START, VISION_END));
        assert!(ids[2..130].iter().all(|id| *id >= IMAGE_TOKEN));
        assert_eq!(ids[3], ids[2] + 1);
        assert_eq!(qwen_ids(&text, &pieces, &images).unwrap().0, ids);
        // (sent again, with its rows kept: the same span from its digest and grid alone)
        assert_eq!(qwen_ids(&text, &pieces, &[known_qwen([7; 32], (8, 16))]).unwrap().0, ids);
    }

    /// A reply read back in other tokens than the tokenizer's moves what follows it, the images too.
    #[test]
    fn spans_follow_the_ids_that_agree_with_what_is_held() {
        let image = |offset: u32| IMAGE_TOKEN | (900 + offset);
        let ids = [1, 2, image(0), image(1), 3, 4, image(0), image(1), 5];
        let spans = [(0, 2), (1, 6)];
        assert_eq!(spans_in(&spans, &ids, &ids).unwrap(), spans);
        // (a token before the first image became two; the same image twice stays apart)
        let longer = [1, 7, 8, image(0), image(1), 3, 4, image(0), image(1), 5];
        assert_eq!(spans_in(&spans, &ids, &longer).unwrap(), [(0, 3), (1, 7)]);
        let shorter = [9, image(0), image(1), 3, image(0), image(1), 5];
        assert_eq!(spans_in(&spans, &ids, &shorter).unwrap(), [(0, 1), (1, 4)]);
        assert!(spans_in(&spans, &ids, &[1, 2, 3]).is_none());
    }

    /// An image sent again is known by its digest and its plan, without its pixels, and has the span that preparing it gave.
    #[test]
    fn a_known_image_has_the_span_its_preparing_gave() {
        // (a white pixel, as a GIF)
        const GIF: &[u8] = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;";
        let text = Text::new(br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}"#).unwrap();
        let prepared = prepare(GIF).unwrap();
        assert!(prepared.input.is_some() && prepared.shape.tokens() > 0);
        let again = known(digest(GIF), prepared.shape);
        assert!(again.input.is_none());
        let prompt = format!("a{}a", marker(0));
        let pieces = pieces(&prompt, 1).unwrap();
        assert_eq!(ids(&text, &pieces, &[again]).unwrap(), ids(&text, &pieces, &[prepared]).unwrap());
    }

    #[test]
    fn base64_decodes() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
        assert!(base64("a*b").is_err());
    }
}
