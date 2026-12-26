//! Lock-free monotonic progress clock updated by inference engines at pass boundaries,
//! long-pass layer boundaries, vision encodes, and checkpoint copies.
//!
//! The worker's heartbeat thread watches [`seq`] and emits periodic heartbeat frames to the
//! runtime whenever real forward progress is occurring, allowing the runtime to distinguish a
//! genuinely long cold-drive pass from a hung GPU kernel (60 s warn / 300 s restart).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static EPOCH: OnceLock<Instant> = OnceLock::new();
static PROGRESS_SEQ: AtomicU64 = AtomicU64::new(0);
static LAST_TOUCH_MS: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Record forward progress in the engine or worker. Lock-free and safe on hot paths.
#[inline]
pub fn touch() {
    LAST_TOUCH_MS.store(now_ms(), Ordering::Relaxed);
    PROGRESS_SEQ.fetch_add(1, Ordering::Relaxed);
}

/// Monotonic sequence number incremented by every [`touch`] call.
#[inline]
pub fn seq() -> u64 {
    PROGRESS_SEQ.load(Ordering::Relaxed)
}

/// Milliseconds elapsed since the last [`touch`], or `0` if [`touch`] has never been called.
#[inline]
pub fn idle_ms() -> u64 {
    if PROGRESS_SEQ.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    now_ms().saturating_sub(LAST_TOUCH_MS.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touch_advances_sequence() {
        let before = seq();
        touch();
        let after = seq();
        assert!(after > before);
        assert!(idle_ms() < 5_000);
    }
}
