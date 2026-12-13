//! A reply that has fallen into a loop: the same block of tokens written again and again, back to back, until the reply's
//! length. Qwen4-35B-A3B does it in Japanese now and then ("…装置を置くherehereherehere…" for 3,000 to 10,000 tokens: about 1
//! Japanese answer in 20 to 40, 0.1.26 and 0.1.27 alike, 2026-12-13), and a reply that loops costs the reader its whole length.
//!
//! [`LoopGuard`] reads the reply's tokens as they come. Each period p (1 to [`LONGEST`] tokens) keeps how many tokens in a row
//! now equal the one p before them: one comparison a period a token. Where a run spans enough copies of its block and enough
//! tokens it is a loop ([`Seen::Loop`]); while some run already holds a second copy it may become one ([`Seen::Repeating`]), and
//! the caller holds those tokens back rather than send them, so that a loop's copies never reach the reader. Nothing else changes
//! what is generated: until a loop is seen the guard only reads.

/// The longest block a loop is looked for in: a paragraph written again.
pub const LONGEST: usize = 1024;

/// What a reply that loops must hold to be called one: copies of the block back to back (more of a short one), and tokens
/// together. A reasoning drafts a plan again now and then: it needs more of both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    pub short_copies: usize,
    pub long_copies: usize,
    pub span: usize,
}

/// The answer's bounds: four copies of a block under 32 tokens, three of a longer one, 64 tokens in all.
pub const ANSWER: Bounds = Bounds { short_copies: 4, long_copies: 3, span: 64 };
/// The reasoning's.
pub const REASONING: Bounds = Bounds { short_copies: 5, long_copies: 4, span: 128 };
/// A block shorter than this needs `short_copies`.
const SHORT: usize = 32;
/// A run that holds back the tokens after it: a block's second copy whole, over this many tokens at least (a phrase said twice is no
/// loop); one token, six times running (rarely prose, and a run that breaks has only waited that long).
const HOLD_FROM: usize = 12;
const HOLD_ONE: usize = 6;
/// A word token (Latin letters, two at least: " here", "able") the same six times running is a loop wherever it comes: Japanese prose
/// never writes that, and Qwen4's word runs were 19 to 25 of "here" and " able" that ended by themselves in 88 replies, besides the
/// thousands (2026-12-13). Its run waits from its second copy.
const WORD_COPIES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// No run near a loop: the token goes out.
    Clear,
    /// A run that may become a loop: the token waits.
    Repeating,
    /// A loop: the reply's tokens from `keep` on are its copies after the first, `period` long each.
    Loop { keep: usize, period: usize },
}

pub struct LoopGuard {
    tokens: Vec<u32>,
    /// runs[p - 1]: how many tokens in a row, up to the last, equal the one p before them.
    runs: Vec<usize>,
}

impl Default for LoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopGuard {
    pub fn new() -> LoopGuard {
        LoopGuard { tokens: Vec::new(), runs: vec![0; LONGEST] }
    }

    /// The reply's tokens so far.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The reply's tokens `0..keep` only, as when a reply goes on from there again: the runs are read again over them.
    pub fn truncate(&mut self, keep: usize) {
        let tokens: Vec<u32> = self.tokens[..keep.min(self.tokens.len())].to_vec();
        *self = LoopGuard::new();
        for token in tokens {
            self.read(token);
        }
    }

    fn read(&mut self, token: u32) {
        let at = self.tokens.len();
        for period in 1..=LONGEST.min(at) {
            let run = &mut self.runs[period - 1];
            *run = if self.tokens[at - period] == token { *run + 1 } else { 0 };
        }
        self.tokens.push(token);
    }

    /// Take the reply's next token, held to `bounds`; `word`: the token is one of Latin letters ([`word`]).
    pub fn push(&mut self, token: u32, bounds: Bounds, word: bool) -> Seen {
        self.read(token);
        let mut repeating = false;
        for period in 1..=LONGEST.min(self.tokens.len()) {
            let run = self.runs[period - 1];
            if run < period {
                continue;
            }
            // (the block once, then `run` tokens each the one a period before: run / period more copies)
            let copies = 1 + run / period;
            let needed = if period < SHORT { bounds.short_copies } else { bounds.long_copies };
            let one_word = period == 1 && word;
            if (one_word && copies >= WORD_COPIES) || (copies >= needed && run + period >= bounds.span) {
                let start = self.tokens.len() - run - period;
                return Seen::Loop { keep: start + period, period };
            }
            if one_word || run + period >= if period == 1 { HOLD_ONE } else { HOLD_FROM } {
                repeating = true;
            }
        }
        if repeating { Seen::Repeating } else { Seen::Clear }
    }
}

/// Whether a token's text is a word of Latin letters, two at least, after a space at most.
pub fn word(text: &[u8]) -> bool {
    let letters = text.strip_prefix(b" ").unwrap_or(text);
    letters.len() >= 2 && letters.iter().all(u8::is_ascii_alphabetic)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(guard: &mut LoopGuard, tokens: &[u32], bounds: Bounds) -> Vec<Seen> {
        tokens.iter().map(|&token| guard.push(token, bounds, false)).collect()
    }

    #[test]
    fn one_token_again_and_again_is_a_loop_at_the_span() {
        // "…を置く" then "here" 100 times: a loop once 64 tokens of it run, its copies from the second "here" on.
        let mut guard = LoopGuard::new();
        let text: Vec<u32> = (0..20).collect();
        assert!(feed(&mut guard, &text, ANSWER).iter().all(|seen| *seen == Seen::Clear));
        let seen = feed(&mut guard, &[7777; 100], ANSWER);
        let first = seen.iter().position(|seen| matches!(seen, Seen::Loop { .. })).unwrap();
        assert_eq!(first, 63, "the 64th here");
        assert_eq!(seen[first], Seen::Loop { keep: 21, period: 1 });
        // (held from the 6th on, before the loop is called one)
        assert_eq!(seen.iter().position(|seen| *seen == Seen::Repeating), Some(5));
    }

    #[test]
    fn a_block_again_and_again_is_a_loop_its_first_copy_kept() {
        let mut guard = LoopGuard::new();
        feed(&mut guard, &[1, 2, 3], ANSWER);
        let block: Vec<u32> = (100..120).collect();
        let mut seen = Vec::new();
        for _ in 0..4 {
            seen.extend(feed(&mut guard, &block, ANSWER));
        }
        // (a 20-token block: four copies, 80 tokens, at the last one's end)
        assert_eq!(seen.last(), Some(&Seen::Loop { keep: 3 + 20, period: 20 }));
        assert!(seen[..79].iter().all(|seen| !matches!(seen, Seen::Loop { .. })));
    }

    #[test]
    fn prose_and_a_word_said_twice_go_out_at_once() {
        let mut guard = LoopGuard::new();
        // (a varied text with a repeated pair and a short repeated phrase in it)
        let mut text: Vec<u32> = (0..200).map(|index| (index * 7919 % 5003) as u32).collect();
        text.splice(50..50, [9, 9, 9]);
        text.splice(120..120, [4, 5, 6, 4, 5, 6]);
        assert!(feed(&mut guard, &text, ANSWER).iter().all(|seen| *seen == Seen::Clear));
    }

    #[test]
    fn a_reasoning_needs_more_of_a_loop_than_an_answer() {
        let block: Vec<u32> = (500..540).collect();
        let (mut answer, mut reasoning) = (LoopGuard::new(), LoopGuard::new());
        let (mut in_answer, mut in_reasoning) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            in_answer.extend(feed(&mut answer, &block, ANSWER));
            in_reasoning.extend(feed(&mut reasoning, &block, REASONING));
        }
        // (three copies of 40 tokens make the answer's loop; the reasoning's needs four, 160 tokens)
        assert_eq!(in_answer.iter().position(|seen| matches!(seen, Seen::Loop { .. })), Some(119));
        assert_eq!(in_reasoning.iter().position(|seen| matches!(seen, Seen::Loop { .. })), Some(159));
    }

    #[test]
    fn an_english_word_six_times_running_is_a_loop_and_waits_from_its_second() {
        let mut guard = LoopGuard::new();
        feed(&mut guard, &[1, 2, 3], ANSWER);
        let seen: Vec<Seen> = (0..6).map(|_| guard.push(6527, ANSWER, true)).collect();
        assert_eq!(seen[..5], [Seen::Clear, Seen::Repeating, Seen::Repeating, Seen::Repeating, Seen::Repeating]);
        assert_eq!(seen[5], Seen::Loop { keep: 4, period: 1 });
        // A word said twice, a digit six times: no loop.
        let mut guard = LoopGuard::new();
        assert_eq!([guard.push(9, ANSWER, true), guard.push(9, ANSWER, true), guard.push(1, ANSWER, false)],
                   [Seen::Clear, Seen::Repeating, Seen::Clear]);
        let digits: Vec<Seen> = (0..6).map(|_| guard.push(15, ANSWER, false)).collect();
        assert!(digits.iter().all(|seen| !matches!(seen, Seen::Loop { .. })), "{digits:?}");
        assert!(word(b" here") && word(b"able") && !word(b"a") && !word(b" 2025") && !word("所".as_bytes()) && !word(b"MRI-"));
    }

    #[test]
    fn the_runs_are_read_again_after_a_truncation() {
        let mut guard = LoopGuard::new();
        feed(&mut guard, &[1, 2, 3], ANSWER);
        feed(&mut guard, &[8; 40], ANSWER);
        guard.truncate(4);
        assert_eq!(guard.len(), 4);
        // (one 8 kept: 63 more make the 64-token span)
        let seen = feed(&mut guard, &[8; 70], ANSWER);
        assert_eq!(seen.iter().position(|seen| matches!(seen, Seen::Loop { .. })), Some(62));
    }
}
