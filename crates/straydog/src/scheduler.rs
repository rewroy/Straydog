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

/// Maximum leading bytes retained per message for intra-message prefix overlap scoring.
const MESSAGE_HEAD_BYTES: usize = 4096;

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

    /// Approximate shared prefix length (in bytes) with `other`.
    /// Returns 0 if template-level headers differ (changing the rendered system block).
    pub fn shared_bytes(&self, other: &Self) -> usize {
        if self.header_hash != other.header_hash {
            return 0;
        }
        let mut matched = 0usize;
        for (a, b) in self.messages.iter().zip(other.messages.iter()) {
            if a.0 == b.0 && a.1 == b.1 {
                matched = matched.saturating_add(a.1);
            } else {
                let common = a.2.iter().zip(b.2.iter()).take_while(|(x, y)| x == y).count();
                matched = matched.saturating_add(common);
                break;
            }
        }
        matched
    }
}

struct Queued<T> {
    id: String,
    prefix: PrefixKey,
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
        self.entries.push_back(Queued { id, prefix, overtakes: 0, item });
    }

    /// Immediately cancel and remove a queued item by `id`.
    pub fn remove(&mut self, id: &str) -> Option<T> {
        let pos = self.entries.iter().position(|entry| entry.id == id)?;
        self.entries.remove(pos).map(|entry| entry.item)
    }

    /// Pop the next item to dispatch given the currently warm/recent conversation prefixes.
    ///
    /// - If the oldest waiting request has already been overtaken `>= MAX_OVERTAKES` times, it is
    ///   selected unconditionally (anti-starvation).
    /// - Otherwise, the earliest request achieving the strictly highest prefix match score above
    ///   the front entry is chosen, incrementing `overtakes` on every skipped entry ahead of it.
    pub fn pop_next(&mut self, warm_prefixes: &[PrefixKey]) -> Option<(String, PrefixKey, T)> {
        if self.entries.is_empty() {
            return None;
        }
        let chosen = if self.entries[0].overtakes >= MAX_OVERTAKES || warm_prefixes.is_empty() {
            0
        } else {
            let score = |entry: &Queued<T>| -> usize {
                warm_prefixes.iter().map(|warm| entry.prefix.shared_bytes(warm)).max().unwrap_or(0)
            };
            let mut best_idx = 0usize;
            let mut best_score = score(&self.entries[0]);
            for (idx, entry) in self.entries.iter().enumerate().skip(1) {
                let s = score(entry);
                if s > best_score {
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
