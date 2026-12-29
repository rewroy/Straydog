//! Drafts for speculative decoding from the sequence itself: where the last few tokens occurred
//! before, the tokens that followed them then are proposed to follow now (prompt lookup). Code
//! being edited, a document quoted back or a tool's output repeated make long matches; prose rarely
//! does, and without a match nothing is proposed, so a reply that repeats nothing is decoded as
//! without drafts.

use std::collections::HashMap;

use crate::vision::IMAGE_TOKEN;

/// The fewest tokens a match takes before it proposes anything.
const SHORTEST: usize = 3;
/// How far back a match is measured.
const LONGEST: usize = 32;

/// A match of this many tokens (the policy's widest) is verified without asking a drafter.
pub const LONG_MATCH: usize = 8;

/// Qwen4-specific medium-match threshold (4..=7 tokens) evaluated by the `ms/token` copy gate
/// against DFlash2's online EMA; kept separate from shared [`LONG_MATCH`].
pub const QWEN_MEDIUM_MATCH: usize = 4;
/// Qwen4-specific long-match threshold (always copies without asking DFlash2).
pub const QWEN_LONG_MATCH: usize = 8;

/// How many recent positions each 3-gram keeps so common delimiters do not evict earlier long matches.
const HISTORY_SLOTS: usize = 8;

/// The sequence's tokens and, for every three in a row, the latest [`HISTORY_SLOTS`] positions
/// where they ended (newest first; 0 means empty since a 3-gram ends at index >= 2).
#[derive(Default)]
pub struct Ngrams {
    tokens: Vec<u32>,
    ends: HashMap<u64, [u32; HISTORY_SLOTS]>,
}

fn key(three: &[u32]) -> u64 {
    // (a vocabulary below 2^21 keeps the three apart)
    (u64::from(three[0]) << 42) ^ (u64::from(three[1]) << 21) ^ u64::from(three[2])
}

impl Ngrams {
    pub fn new() -> Ngrams {
        Ngrams::default()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let end = self.tokens.len();
        if end >= SHORTEST {
            let at = (end - 1) as u32;
            self.ends
                .entry(key(&self.tokens[end - SHORTEST..]))
                .and_modify(|slots| {
                    slots.copy_within(0..HISTORY_SLOTS - 1, 1);
                    slots[0] = at;
                })
                .or_insert_with(|| {
                    let mut slots = [0u32; HISTORY_SLOTS];
                    slots[0] = at;
                    slots
                });
        }
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.push(token);
        }
    }

    /// Drop the tokens after the first `keep` (as the sequence was then).
    pub fn truncate(&mut self, keep: usize) {
        if keep >= self.tokens.len() {
            return;
        }
        let tokens = std::mem::take(&mut self.tokens);
        self.ends.clear();
        self.extend(&tokens[..keep]);
    }

    /// The tokens that followed the longest earlier occurrence (breaking ties in favor of the
    /// latest) of the sequence's last tokens (at most `most`), and how many tokens that occurrence
    /// matched; none below three.
    pub fn propose(&self, most: usize) -> (Vec<u32>, usize) {
        let end = self.tokens.len();
        if most == 0 || end < SHORTEST + 1 {
            return (Vec::new(), 0);
        }
        let Some(slots) = self.ends.get(&key(&self.tokens[end - SHORTEST..])) else {
            return (Vec::new(), 0);
        };
        let current = end - 1;
        let mut best_earlier: Option<usize> = None;
        let mut best_matched = 0usize;
        for &at in slots {
            if at == 0 {
                break;
            }
            let earlier = at as usize;
            if earlier >= current {
                continue;
            }
            let matched = (0..LONGEST.min(earlier + 1))
                .take_while(|&back| self.tokens[earlier - back] == self.tokens[current - back])
                .count();
            if matched > best_matched {
                best_matched = matched;
                best_earlier = Some(earlier);
                if matched == LONGEST {
                    break;
                }
            }
        }
        let Some(earlier) = best_earlier.filter(|_| best_matched >= SHORTEST) else {
            return (Vec::new(), 0);
        };
        // (an image's positions hold ids past the vocabulary, which only that position's rows give meaning: a copy stops before one)
        let drafts = self.tokens[earlier + 1..]
            .iter()
            .take(most)
            .take_while(|&&token| token < IMAGE_TOKEN)
            .copied()
            .collect();
        (drafts, best_matched)
    }
}

/// How many drafts a verification pass takes: more for longer matches, none while recent ones
/// were mostly rejected (a pass of several rows costs more than one, so drafts pay only when most
/// are accepted).
pub struct Policy {
    /// The most tokens a verification takes (the engines' verify_rows), the fed token among them.
    rows: usize,
    /// Accepted drafts over proposed ones, recently (an exponential average).
    rate: f64,
    /// Passes left without drafts after the rate fell low.
    resting: usize,
    /// Exponential average acceptance rate for Qwen4 medium-length (4..=7) copy proposals.
    medium_rate: f64,
    /// Countdown to next probe when the Qwen4 medium-match gate is closed (`0` = probe now).
    medium_probe_left: usize,
}

/// Below this acceptance rate, drafts rest for [`REST`] passes.
const LOW_RATE: f64 = 0.35;
const REST: usize = 32;
/// How often a closed Qwen4 medium-match gate probes again to adapt to phase transitions.
const MEDIUM_PROBE_INTERVAL: usize = 32;

impl Policy {
    pub fn new(rows: usize) -> Policy {
        Policy {
            rows,
            rate: 0.6,
            resting: 0,
            medium_rate: 0.65,
            medium_probe_left: 0,
        }
    }

    /// How many of a match's drafts to verify, given how many tokens it matched.
    pub fn width(&mut self, matched: usize) -> usize {
        if self.rows < 2 || matched < SHORTEST {
            return 0;
        }
        if self.resting > 0 {
            self.resting -= 1;
            return 0;
        }
        let wanted = match matched {
            0..=3 => 1,
            4..=7 => 2,
            8..=15 => 3,
            // (a reply repeating its source, two R9700s, 20K, sampled: 210 tok/s at three from a match of eight, 234 at seven from
            // eight, 247 from sixteen, 224 from 32; a reply of its own unchanged)
            _ => 7,
        };
        wanted.min(self.rows - 1)
    }

    /// Qwen4-specific copy width scaling with match length up to `max_drafts` (releasing the
    /// hardcoded 2/3/7 caps used by [`Policy::width`] for other models).
    pub fn width_qwen(&mut self, matched: usize, max_drafts: usize) -> usize {
        if self.rows < 2 || max_drafts == 0 || matched < SHORTEST {
            return 0;
        }
        if self.resting > 0 {
            self.resting -= 1;
            return 0;
        }
        let wanted = match matched {
            0..=3 => 1,
            4..=7 => 4,
            8..=15 => 5,
            _ => max_drafts,
        };
        wanted.min(max_drafts).min(self.rows - 1)
    }

    /// Decide whether a Qwen4 medium-length copy match (`4..=7`) should bypass DFlash2 by
    /// comparing expected zero-draft-cost `ms/token` (`verify_ms / (1 + E[acc])`) directly
    /// against DFlash2's observed `dflash_ms_per_tok`. When closed, periodically probes every
    /// [`MEDIUM_PROBE_INTERVAL`] opportunities so phase shifts (prose -> code/edit) recover.
    pub fn should_copy_medium(&mut self, width: usize, verify_ms: f64, dflash_ms_per_tok: f64) -> bool {
        if width == 0 || !verify_ms.is_finite() || verify_ms <= 0.0 {
            return false;
        }
        if !dflash_ms_per_tok.is_finite() || dflash_ms_per_tok <= 0.0 {
            return true;
        }
        let r = self.medium_rate.clamp(0.05, 0.99);
        let mut chain = 1.0f64;
        let mut expected_acc = 0.0f64;
        for _ in 0..width {
            chain *= r;
            expected_acc += chain;
        }
        let copy_ms_per_tok = verify_ms / (1.0 + expected_acc);
        if copy_ms_per_tok < dflash_ms_per_tok {
            self.medium_probe_left = MEDIUM_PROBE_INTERVAL;
            return true;
        }
        if self.medium_probe_left == 0 {
            self.medium_probe_left = MEDIUM_PROBE_INTERVAL;
            return true;
        }
        self.medium_probe_left -= 1;
        false
    }

    /// Update the Qwen4 medium-match acceptance rate EMA after verifying a medium copy pass.
    pub fn record_medium(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let frac = (accepted as f64 / proposed as f64).clamp(0.0, 1.0);
        self.medium_rate = 0.75 * self.medium_rate + 0.25 * frac;
    }

    /// The most tokens a verification takes is now `rows`.
    pub fn set_rows(&mut self, rows: usize) {
        self.rows = rows;
    }

    /// A pass verified `proposed` drafts and accepted `accepted`.
    pub fn record(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.rate = 0.8 * self.rate + 0.2 * accepted as f64 / proposed as f64;
        if self.rate < LOW_RATE {
            self.resting = REST;
            self.rate = 0.5;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_run_proposes_what_followed_it() {
        let mut ngrams = Ngrams::new();
        ngrams.extend(&[1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3]);
        assert_eq!(ngrams.propose(3), (vec![4, 5, 6], 3));
        ngrams.push(4);
        assert_eq!(ngrams.propose(2), (vec![5, 6], 4));
        // the latest earlier occurrence wins
        ngrams.extend(&[7, 2, 3, 4]);
        assert_eq!(ngrams.propose(1), (vec![7], 3));
    }

    #[test]
    fn longest_earlier_match_beats_recent_short_collisions() {
        let mut ngrams = Ngrams::new();
        // Long context ending in [10, 11, 12] followed by [99, 98, 97]
        ngrams.extend(&[1, 2, 3, 4, 5, 10, 11, 12, 99, 98, 97]);
        // Three later short collisions of [10, 11, 12] with different prefixes
        ngrams.extend(&[20, 10, 11, 12, 30, 21, 10, 11, 12, 31, 22, 10, 11, 12, 32]);
        // Now repeat the long prefix ending in [10, 11, 12]: must pick the 8-token match!
        ngrams.extend(&[1, 2, 3, 4, 5, 10, 11, 12]);
        assert_eq!(ngrams.propose(3), (vec![99, 98, 97], 8));
    }

    #[test]
    fn a_copy_stops_before_an_image_position() {
        let mut ngrams = Ngrams::new();
        ngrams.extend(&[1, 2, 3, 4, IMAGE_TOKEN, IMAGE_TOKEN + 1, 5, 9, 1, 2, 3]);
        let (drafts, matched) = ngrams.propose(4);
        assert_eq!((drafts, matched), (vec![4], 3));
        ngrams.push(4);
        let (drafts, matched) = ngrams.propose(4);
        assert_eq!((drafts, matched), (Vec::new(), 4), "the next position is an image's");
    }

    #[test]
    fn nothing_is_proposed_without_a_match_of_three() {
        let mut ngrams = Ngrams::new();
        ngrams.extend(&[1, 2, 3, 4, 1, 2]);
        assert_eq!(ngrams.propose(3), (vec![], 0));
        ngrams.extend(&[8]);
        assert_eq!(ngrams.propose(3), (vec![], 0));
        assert_eq!(Ngrams::new().propose(3), (vec![], 0));
    }

    #[test]
    fn a_match_running_into_itself_proposes_the_repetition() {
        let mut ngrams = Ngrams::new();
        ngrams.extend(&[5, 5, 5, 5]);
        assert_eq!(ngrams.propose(3), (vec![5], 3));
    }

    #[test]
    fn truncating_forgets_the_dropped_tokens() {
        let mut ngrams = Ngrams::new();
        ngrams.extend(&[1, 2, 3, 4, 1, 2, 3]);
        ngrams.truncate(4);
        ngrams.extend(&[9, 2, 3]);
        assert_eq!(ngrams.propose(3), (vec![], 0));
        assert_eq!(ngrams.len(), 7);
    }

    #[test]
    fn a_long_match_takes_the_rows_there_are() {
        let mut policy = Policy::new(8);
        assert_eq!([3, 7, 8, 15, 16, 32].map(|matched| policy.width(matched)), [1, 2, 3, 3, 7, 7]);
        // (DeepSeek's four rows)
        let mut policy = Policy::new(4);
        assert_eq!(policy.width(32), 3);
    }

    #[test]
    fn the_rows_follow_the_drafts_a_model_offers() {
        let mut policy = Policy::new(2);
        assert_eq!(policy.width(12), 1);
        policy.set_rows(4);
        assert_eq!(policy.width(12), 3);
        policy.set_rows(1);
        assert_eq!(policy.width(12), 0);
    }

    #[test]
    fn the_policy_widens_with_the_match_and_rests_after_rejections() {
        let mut policy = Policy::new(4);
        assert_eq!((policy.width(2), policy.width(3), policy.width(5), policy.width(12)), (0, 1, 2, 3));
        for _ in 0..8 {
            policy.record(3, 0);
        }
        assert_eq!(policy.width(12), 0);
        assert_eq!(Policy::new(1).width(12), 0);
        assert_eq!(Policy::new(2).width(12), 1);
    }

    #[test]
    fn qwen_width_and_medium_copy_gate_adapt_and_probe() {
        let mut policy = Policy::new(16);
        assert_eq!(policy.width_qwen(4, 13), 4);
        assert_eq!(policy.width_qwen(8, 13), 5);
        assert_eq!(policy.width_qwen(16, 13), 13);
        // High medium acceptance -> beats DFlash2 4.0 ms/tok (verify 8ms / (1 + 1.49) = 3.21 ms/tok)
        assert!(policy.should_copy_medium(4, 8.0, 4.0));
        // Drive medium_rate down -> gate closes, then probes every MEDIUM_PROBE_INTERVAL opportunities.
        for _ in 0..10 {
            policy.record_medium(4, 0);
        }
        let mut opened = 0usize;
        for _ in 0..=MEDIUM_PROBE_INTERVAL {
            if policy.should_copy_medium(4, 10.0, 2.5) {
                opened += 1;
            }
        }
        assert_eq!(opened, 1, "closed gate must probe exactly once per interval");
    }
}
