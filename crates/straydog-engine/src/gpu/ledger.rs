//! What a device's memory holds, by part, for the dashboard. It is read from the library's count of the bytes allocated, which the CUDA
//! and the HIP build keep in the same code; nothing here waits for the GPU.

use std::collections::BTreeMap;

use super::*;

/// The model's dense weights.
pub const WEIGHTS: &str = "weights";
/// Routed experts, resident or in slots: those made for them, and those of buffers lent to the expert store meanwhile ([`Held::lend`]).
pub const EXPERTS: &str = "experts";
/// The drafter: its weights, its K/V and its work buffers.
pub const DRAFTER: &str = "drafter";
/// The sequence: K/V, recurrent states and their checkpoints.
pub const STATE: &str = "kv";
/// Everything else: the buffers a pass works in.
pub const WORK: &str = "work";

/// Bytes by part.
pub type Parts = BTreeMap<&'static str, u64>;

/// What the load attributed so far ([`Backend::charge`]).
#[derive(Default)]
pub struct Ledger {
    device: Parts,
    host: Parts,
    /// The device's allocated bytes at the last charge.
    device_at: u64,
    /// Page-locked host bytes made by [`Backend::host_buffer`], and how many were charged.
    host_bytes: u64,
    host_at: u64,
}

/// A device's memory and the host memory it keeps beside it, by part.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Held {
    pub used: u64,
    pub budget: u64,
    pub device: Parts,
    pub host: Parts,
}

impl Held {
    /// Count `bytes` of the device's `part` as its experts': the expert store has them as slots now.
    pub fn lend(&mut self, part: &'static str, bytes: u64) {
        let Some(held) = self.device.get_mut(part) else { return };
        let lent = bytes.min(*held);
        *held -= lent;
        *self.device.entry(EXPERTS).or_default() += lent;
        self.device.retain(|_, bytes| *bytes > 0);
    }
}

/// The part a tensor or a state of the resident models' table is of, by its key ("blk.3.attn_qkv.weight:None", "@norm:blk.3.hc_attn",
/// "@qsa:blk.3."); `mtp` is the drafter's layer.
fn part_of(key: &str, mtp: usize) -> &'static str {
    let starts = |kinds: &[&str]| kinds.iter().any(|kind| key.starts_with(kind));
    if starts(&["@qsa:", "@indexer:", "@delta:", "@conv:", "@ple:"]) {
        return STATE;
    }
    if starts(&["@moe:", "@scratch:", "@mtp:", "@kv:"]) {
        return WORK;
    }
    let key = key.strip_prefix("@norm:").unwrap_or(key);
    if key.starts_with(&format!("blk.{mtp}.")) || key.starts_with("dflash.") {
        DRAFTER
    } else if key.contains("_exps") {
        EXPERTS
    } else {
        WEIGHTS
    }
}

impl Backend {
    /// Count the device and page-locked host memory allocated since the last charge (less what was released) as `part`'s.
    pub fn charge(&mut self, part: &'static str) {
        let Ok((used, _)) = self.memory() else { return };
        let ledger = &mut self.ledger;
        let held = ledger.device.entry(part).or_default();
        *held = (*held + used).saturating_sub(ledger.device_at);
        ledger.device_at = used;
        *ledger.host.entry(part).or_default() += ledger.host_bytes - ledger.host_at;
        ledger.host_at = ledger.host_bytes;
    }

    /// Count `bytes` of device memory as `part`'s, whatever was charged before.
    pub(super) fn charge_bytes(&mut self, part: &'static str, bytes: u64) {
        *self.ledger.device.entry(part).or_default() += bytes;
    }

    /// Page-locked host memory made for this device.
    pub(crate) fn count_host(&mut self, bytes: u64) {
        self.ledger.host_bytes += bytes;
    }

    /// The device's memory by part now: what the load charged, the tensors, states and expert slots of a resident or partially resident
    /// model as they are, and the rest as work buffers. A K/V that grew and slots placed again count as they are.
    pub fn held(&self) -> Result<Held> {
        let (used, budget) = self.memory()?;
        let (mut device, mut host) = (self.ledger.device.clone(), self.ledger.host.clone());
        let mtp = self.shape.mtp_layer();
        for (key, entry) in &self.cache {
            let bytes = formats::matrix_bytes(entry.kind as u32, entry.rows as usize, entry.cols as usize).unwrap_or(0);
            *device.entry(part_of(key, mtp)).or_default() += bytes as u64;
        }
        for (key, entry) in self.states.iter().filter(|(key, _)| !self.cache.contains_key(*key)) {
            *host.entry(part_of(key, mtp)).or_default() += entry.rows * entry.cols * 4;
        }
        *host.entry(STATE).or_default() += self.checkpoint_bytes * (self.checkpoints.len() + self.captures.len()) as u64;
        *device.entry(EXPERTS).or_default() += self.expert_cache_bytes()?;
        let known: u64 = device.values().sum();
        *device.entry(WORK).or_default() += used.saturating_sub(known);
        device.retain(|_, bytes| *bytes > 0);
        host.retain(|_, bytes| *bytes > 0);
        Ok(Held { used, budget, device, host })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lent_buffer_counts_as_experts() {
        let mut held = Held { used: 100, budget: 120, device: Parts::from([(EXPERTS, 20), (STATE, 5), (WORK, 60), (WEIGHTS, 15)]), host: Parts::new() };
        held.lend(WORK, 40);
        held.lend(STATE, 9);      // (no more than the part has)
        held.lend(DRAFTER, 7);    // (nothing of it is here)
        assert_eq!(held.device, Parts::from([(EXPERTS, 65), (WORK, 20), (WEIGHTS, 15)]));
        assert_eq!(held.device.values().sum::<u64>(), held.used);
    }

    #[test]
    fn a_key_names_its_part() {
        for (key, part) in [("blk.3.attn_qkv.weight:None", WEIGHTS), ("output.weight:None", WEIGHTS), ("blk.3.ffn_up_exps.weight:None", EXPERTS),
                            ("blk.48.ffn_up_exps.weight:None", DRAFTER), ("blk.48.attn_qkv.weight:q8", DRAFTER), ("blk.4.attn_qkv.weight", WEIGHTS),
                            ("@qsa:blk.3.", STATE), ("@delta:blk.0.", STATE), ("@moe:workspace", WORK), ("@scratch:qsa", WORK), ("@mtp:rows", WORK),
                            ("@norm:blk.3.hc_attn", WEIGHTS), ("@norm:blk.48.hc_attn", DRAFTER), ("dflash.fc.weight:None", DRAFTER)] {
            assert_eq!(part_of(key, 48), part, "{key}");
        }
    }
}
