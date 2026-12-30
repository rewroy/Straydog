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

/// Qwen4 medium-match threshold (`4..=7` matched tokens): skips DFlash2 only when measured
/// `medium_copy_ms_per_tok < dflash_ms_per_tok` (with a periodic 32-match probe).
pub const QWEN_MEDIUM_MATCH: usize = 4;

/// Qwen4 long-match threshold (`>= 8` matched tokens): copies immediately without running DFlash2.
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
    /// Decayed sum of pure pass ms and emitted tokens on Solo Qwen medium-match (`4..=7`) copy passes
    /// (`ms_sum / tok_sum` avoids Jensen's inequality bias from averaging per-pass ratios).
    medium_ms_sum: f64,
    medium_tok_sum: f64,
    medium_mpt_samples: u32,
    medium_seen: u64,
    /// Decayed sum of per-seat pure pass ms and emitted tokens on E2 Qwen medium-match (`4..=7`) copy passes.
    e2_medium_ms_sum: f64,
    e2_medium_tok_sum: f64,
    e2_medium_mpt_samples: u32,
    e2_medium_seen: u64,
}

/// Below this acceptance rate, drafts rest for [`REST`] passes.
const LOW_RATE: f64 = 0.35;
const REST: usize = 32;
const MEDIUM_PROBE_PERIOD: u64 = 32;

impl Policy {
    pub fn new(rows: usize) -> Policy {
        Policy {
            rows,
            rate: 0.6,
            resting: 0,
            medium_ms_sum: 0.0,
            medium_tok_sum: 0.0,
            medium_mpt_samples: 0,
            medium_seen: 0,
            e2_medium_ms_sum: 0.0,
            e2_medium_tok_sum: 0.0,
            e2_medium_mpt_samples: 0,
            e2_medium_seen: 0,
        }
    }

    /// Whether long-match copy drafting is currently resting after sustained rejections.
    #[inline]
    pub fn is_resting(&self) -> bool {
        self.resting > 0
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

    /// Qwen4 full-residency copy width scaling (`4..=7 => 4, 8..=15 => 7, 16+ => max_drafts`).
    pub fn width_qwen(&mut self, matched: usize, max_drafts: usize) -> usize {
        self.width_qwen_dflash(matched, max_drafts, true)
    }

    /// Qwen DFlash2 copy width scaling: preserves HEAD (`8..=15 => 5`) on Qwen3.8 / partial residency
    /// while unlocking `4..=7 => 4` and `8..=15 => 7` on Qwen4 full residency.
    pub fn width_qwen_dflash(&mut self, matched: usize, max_drafts: usize, is_qwen4_full: bool) -> usize {
        if self.rows < 2 || max_drafts == 0 || matched < SHORTEST {
            return 0;
        }
        if self.resting > 0 {
            self.resting -= 1;
            return 0;
        }
        let wanted = match matched {
            0..=3 => 1,
            4..=7 => if is_qwen4_full { 4 } else { 2 },
            8..=15 => if is_qwen4_full { 7 } else { 5 },
            _ => max_drafts,
        };
        wanted.min(max_drafts).min(self.rows - 1)
    }

    /// Whether a Solo Qwen medium match (`4..=7` tokens) should bypass DFlash2 in favor of 0-ms copy.
    pub fn should_copy_qwen_medium(&mut self, matched: usize, dflash_ms_per_tok: Option<f64>) -> bool {
        self.should_copy_qwen_medium_for(matched, dflash_ms_per_tok, false)
    }

    /// Mode-aware (`is_e2`) medium-match (`4..=7` tokens) copy gate: compares Solo `ms/tok` strictly
    /// against Solo `dflash_ms_per_tok` and E2 per-seat `ms/tok` strictly against E2 `dflash_ms_per_tok_per_seat`.
    pub fn should_copy_qwen_medium_for(
        &mut self,
        matched: usize,
        dflash_ms_per_tok: Option<f64>,
        is_e2: bool,
    ) -> bool {
        if !(QWEN_MEDIUM_MATCH..QWEN_LONG_MATCH).contains(&matched) || self.rows < 2 || self.resting > 0 {
            return false;
        }
        let (seen, samples, ms_sum, tok_sum) = if is_e2 {
            (&mut self.e2_medium_seen, self.e2_medium_mpt_samples, self.e2_medium_ms_sum, self.e2_medium_tok_sum)
        } else {
            (&mut self.medium_seen, self.medium_mpt_samples, self.medium_ms_sum, self.medium_tok_sum)
        };
        let idx = *seen;
        *seen = seen.saturating_add(1);
        if samples < 1 || idx % MEDIUM_PROBE_PERIOD == 0 {
            return true;
        }
        let ratio = if tok_sum > 0.0 { ms_sum / tok_sum } else { f64::INFINITY };
        // Selection-bias discount (0.72x): 4..7-token n-gram hits occur on locally predictable spans
        // where DFlash2 also outperforms its global request-average `ms/tok`.
        dflash_ms_per_tok.is_some_and(|dm| ratio < 0.72 * dm)
    }

    /// Record pure verify `ms` and accepted count for a Solo Qwen medium-match (`4..=7`) copy pass.
    pub fn record_medium_copy_pass(&mut self, accepted: usize, pure_pass_ms: f64) {
        self.record_medium_copy_pass_for(accepted, pure_pass_ms, false);
    }

    /// Mode-aware (`is_e2`) medium-match (`4..=7`) copy `ms/token` recorder.
    pub fn record_medium_copy_pass_for(&mut self, accepted: usize, pure_pass_ms: f64, is_e2: bool) {
        if !pure_pass_ms.is_finite() || pure_pass_ms <= 0.1 || pure_pass_ms >= 500.0 {
            return;
        }
        let toks = (1 + accepted) as f64;
        let (ms_sum, tok_sum, samples) = if is_e2 {
            (&mut self.e2_medium_ms_sum, &mut self.e2_medium_tok_sum, &mut self.e2_medium_mpt_samples)
        } else {
            (&mut self.medium_ms_sum, &mut self.medium_tok_sum, &mut self.medium_mpt_samples)
        };
        const DECAY: f64 = 0.80;
        *ms_sum = *ms_sum * DECAY + pure_pass_ms;
        *tok_sum = *tok_sum * DECAY + toks;
        *samples = samples.saturating_add(1);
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
    fn qwen_width_scales_past_legacy_caps() {
        let mut policy = Policy::new(16);
        assert_eq!(policy.width_qwen(5, 13), 4);
        assert_eq!(policy.width_qwen(8, 13), 7);
        assert_eq!(policy.width_qwen(16, 13), 13);
        assert_eq!(policy.width_qwen(16, 7), 7);
    }

    #[test]
    fn qwen_medium_copy_gate_compares_ms_per_token_and_reprobes_every_32() {
        let mut policy = Policy::new(16);
        // First medium match probes unconditionally (`idx = 0`).
        assert!(policy.should_copy_qwen_medium(5, Some(2.6)));
        policy.record_medium_copy_pass(0, 7.5); // 7.5 ms/tok (bad delimiter copy)
        // Now medium_mpt_ema (7.5) >= 0.72 * dflash_mpt (1.872): must decline until periodic probe at idx=32!
        for step in 1..32 {
            assert!(
                !policy.should_copy_qwen_medium(5, Some(2.6)),
                "must skip unprofitable medium copy at step {step}"
            );
        }
        // Step 32 triggers periodic re-probe:
        assert!(policy.should_copy_qwen_medium(5, Some(2.6)));
        // When medium copy becomes fast (4 accepted in 8.0 ms = 1.6 ms/tok < 0.72 * 2.6 = 1.872 ms/tok), gate opens:
        for _ in 0..10 {
            policy.record_medium_copy_pass(4, 8.0);
        }
        assert!(policy.should_copy_qwen_medium(6, Some(2.6)));
    }

    #[test]
    fn qwen_medium_copy_rejections_do_not_rest_long_match_copy() {
        let mut policy = Policy::new(16);
        assert!(policy.should_copy_qwen_medium(5, Some(2.5)));
        policy.record_medium_copy_pass(0, 8.5);
        assert!(!policy.should_copy_qwen_medium(5, Some(2.5)));
        // Long-match (8+) copy stays completely active (`resting == 0`) because medium probes do not touch `Policy::record`.
        assert_eq!(policy.width_qwen(12, 7), 7);
        // Qwen3.8 / partial DFlash2 preserves HEAD width (8..=15 => 5).
        assert_eq!(policy.width_qwen_dflash(12, 7, false), 5);
    }
}
