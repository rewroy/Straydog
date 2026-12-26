//! Prefix-aware FIFO scheduler with bounded overtaking (Design §7.1).
//!
//! Queued requests are normally served in arrival (FIFO) order, except a waiting request whose
//! prompt shares a longer prefix with a warm/recently-served conversation may overtake earlier
//! unrelated requests to maximize KV/checkpoint reuse. To prevent starvation, any queued request
//! may be overtaken at most [`MAX_OVERTAKES`] (3) times before it is guaranteed the next slot.

use std::collections::VecDeque;

use sha2::{Digest, Sha256};
use straydog_engine::pyjson;

/// Maximum number of times the front queued request may be overtaken by a better prefix match.
pub const MAX_OVERTAKES: u8 = 3;

/// Minimum extra shared prefix bytes required for a partial-message overlap to overtake the front
/// queued entry (prevents incidental JSON framing like `{"role":"user","content":"` from causing
/// spurious overtakes between unrelated requests).
pub const MIN_OVERTAKE_GAIN_BYTES: usize = 4096;

/// Maximum leading bytes retained per message for intra-message prefix overlap scoring.
const MESSAGE_HEAD_BYTES: usize = 8192;

/// Compact prefix fingerprint extracted from a request body (`tools`, `thinking`, `reasoning_effort`,
/// and each message in `messages`) without touching the worker tokenizer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefixKey {
    /// Hash of request-level template parameters (`tools`, `thinking`, `reasoning_effort`).
    header_hash: [u8; 32],
    /// Per-message `(sha256, byte_len, head_bytes)` in conversation order.
    messages: Vec<([u8; 32], usize, Vec<u8>)>,
}

impl PrefixKey {
    /// Extract a deterministic prefix key from a worker request body.
    pub fn from_body(body: &pyjson::Value) -> Self {
        let mut h = Sha256::new();
        for key in ["tools", "thinking", "reasoning_effort"] {
            h.update(key.as_bytes());
            h.update(b":");
            if let Some(val) = body.get(key) {
                h.update(pyjson::dumps(val).as_bytes());
            }
            h.update(b"\n");
        }
        let header_hash: [u8; 32] = h.finalize().into();

        let mut messages = Vec::new();
        if let Some(pyjson::Value::Array(items)) = body.get("messages") {
            messages.reserve(items.len());
            for item in items {
                let serialized = pyjson::dumps(item);
                let bytes = serialized.as_bytes();
                let digest: [u8; 32] = Sha256::digest(bytes).into();
                let head_len = bytes.len().min(MESSAGE_HEAD_BYTES);
                messages.push((digest, bytes.len(), bytes[..head_len].to_vec()));
            }
        }
        Self { header_hash, messages }
    }

    /// Construct directly from message strings (unit tests).
    #[cfg(test)]
    pub fn from_texts(texts: &[&str]) -> Self {
        let header_hash = [0u8; 32];
        let messages = texts
            .iter()
            .map(|t| {
                let b = t.as_bytes();
                let digest: [u8; 32] = Sha256::digest(b).into();
                (digest, b.len(), b[..b.len().min(MESSAGE_HEAD_BYTES)].to_vec())
            })
            .collect();
        Self { header_hash, messages }
    }

    /// Shared prefix score with `other`: `(exact_matching_messages, shared_bytes)`.
    /// Returns `(0, 0)` if template-level headers differ (changing the rendered system block).
    pub fn shared_score(&self, other: &Self) -> (usize, usize) {
        if self.header_hash != other.header_hash {
            return (0, 0);
        }
        let mut exact_messages = 0usize;
        let mut matched = 0usize;
        for (a, b) in self.messages.iter().zip(other.messages.iter()) {
            if a.0 == b.0 && a.1 == b.1 {
                exact_messages += 1;
                matched = matched.saturating_add(a.1);
            } else {
                let common = a.2.iter().zip(b.2.iter()).take_while(|(x, y)| x == y).count();
                matched = matched.saturating_add(common);
                break;
            }
        }
        (exact_messages, matched)
    }

    /// Approximate shared prefix length (in bytes) with `other`.
    /// Returns 0 if template-level headers differ (changing the rendered system block).
    pub fn shared_bytes(&self, other: &Self) -> usize {
        self.shared_score(other).1
    }
}

struct Queued<T> {
    id: String,
    prefix: Option<PrefixKey>,
    overtakes: u8,
    item: T,
}

/// Prefix-aware FIFO queue with a hard overtake ceiling ([`MAX_OVERTAKES`]).
pub struct PendingQueue<T> {
    entries: VecDeque<Queued<T>>,
}

impl<T> Default for PendingQueue<T> {
    fn default() -> Self {
        Self { entries: VecDeque::new() }
    }
}

impl<T> PendingQueue<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn push(&mut self, id: String, prefix: PrefixKey, item: T) {
        self.entries.push_back(Queued { id, prefix: Some(prefix), overtakes: 0, item });
    }

    /// Enqueue without eagerly computing a [`PrefixKey`]; the key is computed lazily only if the
    /// queue actually experiences contention (`len > 1` with warm prefixes available), keeping
    /// single-request (`N=1`) dispatch overhead strictly zero.
    pub fn push_lazy(&mut self, id: String, item: T) {
        self.entries.push_back(Queued { id, prefix: None, overtakes: 0, item });
    }

    /// Immediately cancel and remove a queued item by `id`.
    pub fn remove(&mut self, id: &str) -> Option<T> {
        let pos = self.entries.iter().position(|entry| entry.id == id)?;
        self.entries.remove(pos).map(|entry| entry.item)
    }

    /// Pop the next item to dispatch given the currently warm/recent conversation prefixes,
    /// computing missing [`PrefixKey`]s lazily via `key_of` only when contention occurs.
    ///
    /// - If the oldest waiting request has already been overtaken `>= MAX_OVERTAKES` times, it is
    ///   selected unconditionally (anti-starvation).
    /// - Otherwise, a later entry overtakes the front only if it matches strictly more complete
    ///   messages OR exceeds the front entry's shared prefix by at least [`MIN_OVERTAKE_GAIN_BYTES`],
    ///   preventing incidental JSON boilerplate overlap from reordering unrelated requests.
    pub fn pop_next_with(
        &mut self,
        warm_prefixes: &[PrefixKey],
        mut key_of: impl FnMut(&T) -> PrefixKey,
    ) -> Option<(String, Option<PrefixKey>, T)> {
        if self.entries.is_empty() {
            return None;
        }
        let chosen = if self.entries.len() == 1
            || self.entries[0].overtakes >= MAX_OVERTAKES
            || warm_prefixes.is_empty()
        {
            0
        } else {
            for entry in &mut self.entries {
                if entry.prefix.is_none() {
                    entry.prefix = Some(key_of(&entry.item));
                }
            }
            let score = |entry: &Queued<T>| -> (usize, usize) {
                let key = entry.prefix.as_ref().expect("prefix computed");
                warm_prefixes
                    .iter()
                    .map(|warm| key.shared_score(warm))
                    .max()
                    .unwrap_or((0, 0))
            };
            let front_score = score(&self.entries[0]);
            let mut best_idx = 0usize;
            let mut best_score = front_score;
            for (idx, entry) in self.entries.iter().enumerate().skip(1) {
                let s = score(entry);
                let qualifies = s.0 > front_score.0
                    || s.1 >= front_score.1.saturating_add(MIN_OVERTAKE_GAIN_BYTES);
                if qualifies && s > best_score {
                    best_score = s;
                    best_idx = idx;
                }
            }
            best_idx
        };
        for entry in self.entries.iter_mut().take(chosen) {
            entry.overtakes = entry.overtakes.saturating_add(1);
        }
        self.entries
            .remove(chosen)
            .map(|entry| (entry.id, entry.prefix, entry.item))
    }

    /// Pop the next item when every entry was pushed with a precomputed [`PrefixKey`].
    #[cfg(test)]
    pub fn pop_next(&mut self, warm_prefixes: &[PrefixKey]) -> Option<(String, PrefixKey, T)> {
        self.pop_next_with(warm_prefixes, |_| PrefixKey::default())
            .map(|(id, key, item)| (id, key.unwrap_or_default(), item))
    }

    /// Drain all remaining items in FIFO order (e.g. when failing queued jobs on shutdown).
    pub fn drain_all(&mut self) -> Vec<T> {
        self.entries.drain(..).map(|entry| entry.item).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unrelated_requests_follow_strict_fifo() {
        let mut q = PendingQueue::new();
        q.push("a".into(), PrefixKey::from_texts(&["sys-a", "u1"]), "A");
        q.push("b".into(), PrefixKey::from_texts(&["sys-b", "u2"]), "B");
        q.push("c".into(), PrefixKey::from_texts(&["sys-c", "u3"]), "C");
        let warm = [PrefixKey::from_texts(&["sys-other"])];
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("A"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("B"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("C"));
        assert!(q.is_empty());
    }

    #[test]
    fn longest_prefix_match_overtakes_up_to_three_times_then_starvation_guard_fires() {
        let mut q = PendingQueue::new();
        let warm = [PrefixKey::from_texts(&["system-prompt-alpha", "turn-1", "reply-1"])];

        // "old" does not match warm prefix; four matching requests arrive behind it.
        q.push("old".into(), PrefixKey::from_texts(&["system-prompt-beta", "q"]), "OLD");
        q.push("m1".into(), PrefixKey::from_texts(&["system-prompt-alpha", "turn-1", "reply-1", "t2"]), "M1");
        q.push("m2".into(), PrefixKey::from_texts(&["system-prompt-alpha", "turn-1", "reply-1", "t3"]), "M2");
        q.push("m3".into(), PrefixKey::from_texts(&["system-prompt-alpha", "turn-1", "reply-1", "t4"]), "M3");
        q.push("m4".into(), PrefixKey::from_texts(&["system-prompt-alpha", "turn-1", "reply-1", "t5"]), "M4");

        // Overtakes 1, 2, 3 succeed for M1, M2, M3.
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("M1"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("M2"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("M3"));
        // 4th overtake blocked: OLD must now be dispatched before M4!
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("OLD"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("M4"));
    }

    #[test]
    fn longer_shared_prefix_beats_shorter_shared_prefix() {
        let mut q = PendingQueue::new();
        let warm = [PrefixKey::from_texts(&["sys-shared", "u1", "a1", "u2"])];
        q.push("short".into(), PrefixKey::from_texts(&["sys-shared", "different"]), "SHORT");
        q.push("deep".into(), PrefixKey::from_texts(&["sys-shared", "u1", "a1", "u2", "a2"]), "DEEP");
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("DEEP"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("SHORT"));
    }

    #[test]
    fn small_json_boilerplate_overlap_does_not_overtake_unrelated_front() {
        let mut q = PendingQueue::new();
        let warm = [PrefixKey::from_texts(&[r#"{"role":"user","content":"alpha question"}"#])];
        // Front shares `{"role":"user","content":"` (26 bytes); second shares 1 extra byte (`a`).
        q.push("first".into(), PrefixKey::from_texts(&[r#"{"role":"user","content":"beta question"}"#]), "FIRST");
        q.push("second".into(), PrefixKey::from_texts(&[r#"{"role":"user","content":"another unrelated"}"#]), "SECOND");
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("FIRST"));
        assert_eq!(q.pop_next(&warm).map(|x| x.2), Some("SECOND"));

        // A large >= 4096-byte shared partial prefix DOES qualify to overtake.
        let big = "x".repeat(MIN_OVERTAKE_GAIN_BYTES + 128);
        let warm_big = [PrefixKey::from_texts(&[&format!("{big}-end-warm")])];
        q.push("unrelated".into(), PrefixKey::from_texts(&["short-other"]), "UNRELATED");
        q.push("bigmatch".into(), PrefixKey::from_texts(&[&format!("{big}-end-new")]), "BIGMATCH");
        assert_eq!(q.pop_next(&warm_big).map(|x| x.2), Some("BIGMATCH"));
        assert_eq!(q.pop_next(&warm_big).map(|x| x.2), Some("UNRELATED"));
    }

    #[test]
    fn lazy_queue_avoids_hashing_when_uncontended() {
        let mut q = PendingQueue::new();
        q.push_lazy("solo".into(), "SOLO");
        let warm = [PrefixKey::from_texts(&["sys"])];
        let mut hashed = 0usize;
        let out = q.pop_next_with(&warm, |_| {
            hashed += 1;
            PrefixKey::from_texts(&["sys"])
        });
        assert_eq!(out.map(|x| x.2), Some("SOLO"));
        assert_eq!(hashed, 0, "uncontended N=1 pop must not hash messages");
    }

    #[test]
    fn cancel_removes_queued_item_immediately() {
        let mut q = PendingQueue::new();
        q.push("j1".into(), PrefixKey::from_texts(&["a"]), 1);
        q.push("j2".into(), PrefixKey::from_texts(&["b"]), 2);
        assert_eq!(q.remove("j1"), Some(1));
        assert_eq!(q.len(), 1);
        assert_eq!(q.remove("j1"), None);
        assert_eq!(q.pop_next(&[]).map(|x| x.2), Some(2));
    }
}
