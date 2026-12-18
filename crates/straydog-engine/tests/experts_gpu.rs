//! The expert store (src/experts.rs) on a GPU: experts of a generated file at unaligned offsets,
//! through few VRAM slots and a small host tier, so that drive reads, host hits of both layouts,
//! write-backs, prefetches and staging-only operation all occur; every acquired slot is read back
//! and compared with the file's bytes, and every drive read with the file.
//!
//! cargo test --release -p straydog-engine --features hip --test experts_gpu, under the GPU lock.
#![cfg(any(feature = "hip", feature = "cuda"))]

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use straydog_engine::experts::{DeviceExperts, Layout, Reader, Role, Verifier};
use straydog_engine::gpu::Backend;

/// The file's byte at `offset`.
fn byte(offset: u64) -> u8 {
    let mut x = offset.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 29;
    (x.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 56) as u8
}

const EXPERTS: usize = 40;
const STRIDES: [u64; 3] = [70_001, 70_001, 50_003];

/// Layers 0 and 2 have experts (layer 1 none), each role's tensor at an unaligned base.
fn roles() -> Vec<Option<Vec<Role>>> {
    sized_roles(STRIDES, STRIDES)
}

/// As [`roles`], layer 2's experts of other sizes (the store keeps a class of slots per size).
fn sized_roles(first: [u64; 3], third: [u64; 3]) -> Vec<Option<Vec<Role>>> {
    let mut base = 1234u64;
    let mut layer = |strides: [u64; 3]| {
        Some(strides.iter().map(|&stride| {
            let role = Role { file: 0, base, stride, bytes: stride };
            base += stride * EXPERTS as u64 + 777;
            role
        }).collect::<Vec<_>>())
    };
    let first = layer(first);
    let third = layer(third);
    vec![first, None, third]
}

fn expected(roles: &[Role], expert: usize) -> Vec<u8> {
    roles.iter().flat_map(|role| {
        let start = role.base + expert as u64 * role.stride;
        (start..start + role.stride).map(byte)
    }).collect()
}

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn run(host_budget_slots: u64, steps: usize) -> straydog_engine::experts::Counts {
    run_with(roles(), 16, host_budget_slots, steps)
}

/// A store over a generated file of `layers`' experts: its file (removed by the caller), the
/// GPU, the store, and the count of verified drive reads.
fn open(layers: &[Option<Vec<Role>>], slots: usize, host_budget_slots: u64) -> (std::path::PathBuf, Backend, DeviceExperts, Arc<AtomicU64>) {
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    // A file of its own per run: tests run in parallel, and some share a capacity.
    static RUNS: AtomicU64 = AtomicU64::new(0);
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-run{run}", std::process::id()));
    {
        let mut file = File::create(&path).unwrap();
        let bytes: Vec<u8> = (0..end + 333).map(byte).collect();
        file.write_all(&bytes).unwrap();
    }
    let file = File::open(&path).unwrap();
    let reads = Arc::new(AtomicU64::new(0));
    let counted = reads.clone();
    let verifier: Verifier = Arc::new(move |file, offset, data: &[u8]| {
        assert_eq!(file, 0);
        assert!(offset.is_multiple_of(4096) && data.len().is_multiple_of(4096), "a read of partial blocks");
        for (index, &value) in data.iter().enumerate() {
            let at = offset + index as u64;
            if at < end + 333 && value != byte(at) {
                return Err(format!("byte {at} read wrong"));
            }
        }
        counted.fetch_add(1, Ordering::Relaxed);
        Ok(())
    });
    let layout = Arc::new(Layout::new(&[file], layers.to_vec(), Some(verifier)).unwrap());
    let host_budget = host_budget_slots * (STRIDES.iter().sum::<u64>() + 4 * 4096).next_multiple_of(4096);
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), slots, host_budget).unwrap();
    (path, gpu, store, reads)
}

/// Read every slot back and compare it with the file's bytes of its expert.
fn check_slots(gpu: &mut Backend, roles: &[Role], experts: &[usize], slots: &[straydog_engine::ops::Buffer], what: &str) {
    for (&expert, slot) in experts.iter().zip(slots) {
        let want = expected(roles, expert);
        let mut got = vec![0u8; want.len()];
        gpu.read_buffer(slot, 0, &mut got).unwrap();
        assert!(got == want, "{what}: expert {expert} differs from the file");
    }
}

fn run_with(layers: Vec<Option<Vec<Role>>>, slots: usize, host_budget_slots: u64, steps: usize) -> straydog_engine::experts::Counts {
    let (path, mut gpu, mut store, reads) = open(&layers, slots, host_budget_slots);
    let mut random = Random(0x1234_5678);
    for step in 0..steps {
        let layer = if step % 2 == 0 { 0 } else { 2 };
        let mut experts: Vec<usize> = (0..1 + random.below(6)).map(|_| random.below(EXPERTS)).collect();
        experts.sort_unstable();
        experts.dedup();
        if step % 3 == 0 {
            let next: Vec<usize> = (0..3).map(|_| random.below(EXPERTS)).collect();
            store.prefetch(&mut gpu, 2 - layer, &next, true).unwrap();
        }
        let slots = store.acquire(&mut gpu, layer, &experts).unwrap();
        check_slots(&mut gpu, layers[layer].as_ref().unwrap(), &experts, &slots, &format!("step {step}: layer {layer}"));
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    let counts = store.counts();
    drop(store);
    std::fs::remove_file(&path).unwrap();
    assert!(reads.load(Ordering::Relaxed) > 0);
    counts
}

#[test]
fn experts_through_a_host_tier() {
    let counts = run(30, 400);
    eprintln!("{counts:?}");
    assert!(counts.drive_reads > 0 && counts.host_hits > 0 && counts.writebacks > 0 && counts.prefetched > 0);
}

/// A release's write-backs wait for the compute stream to pass the release; a fill that takes a
/// slot so freed (the free slots having run out) waits for the write-back before its upload, or
/// it would overwrite the expert being written back. Here the compute stream is kept busy past
/// the release, so the write-backs start well after the next fills are queued.
#[test]
fn a_fill_waits_for_a_write_back_behind_the_pass() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    // 16 slots and a reserve of 4; a host tier of 12. The tier keeps a copy of each expert it uploads, and an expert whose copy is still
    // there leaves VRAM with no write-back. With room for the first twelve alone, the next four reads take the oldest copies (0 to 3),
    // so those are in VRAM alone when they are evicted, and their write-backs go to the next oldest copies, where they stay until they
    // come back. (With 8 the later reads take the written-back ones too; with a slot for every expert nothing is written back.)
    let (path, mut gpu, mut store, _) = open(&layers, 16, 12);
    // (plain LRU order: what leaves VRAM is the oldest, not the newly filled)
    store.set_probation(0);
    let first: Vec<usize> = (0..12).collect();
    let slots = store.acquire(&mut gpu, 0, &first).unwrap();
    check_slots(&mut gpu, &roles, &first, &slots, "the first twelve");
    store.release(&mut gpu).unwrap();
    // Work on the compute stream (a few ms of GEMVs over a 64 MB matrix), then four more experts:
    // they take the four free slots, and their release writes the four oldest back behind it.
    let (rows, cols) = (4096u64, 4096u64);
    let matrix = gpu.buffer(rows * cols * 4).unwrap();
    gpu.write_buffer(&matrix, 0, &vec![0.001f32; (rows * cols) as usize]).unwrap();
    let (input, output, scratch) = (gpu.buffer(cols * 4).unwrap(), gpu.buffer(rows * 4).unwrap(), gpu.buffer(1 << 20).unwrap());
    for _ in 0..200 {
        gpu.linear(&matrix, 0, rows, cols, 0, input.base(), 0, 1, output.base(), 0, &scratch).unwrap();
    }
    let second: Vec<usize> = (12..16).collect();
    store.acquire(&mut gpu, 0, &second).unwrap();
    store.release(&mut gpu).unwrap();
    // No free slot is left but those four: these fills wait for their write-backs.
    let third: Vec<usize> = (16..20).collect();
    let slots = store.acquire(&mut gpu, 0, &third).unwrap();
    check_slots(&mut gpu, &roles, &third, &slots, "fills of slots being written back");
    store.release(&mut gpu).unwrap();
    // The four written back come from the host tier as they were.
    let back: Vec<usize> = (0..4).collect();
    let slots = store.acquire(&mut gpu, 0, &back).unwrap();
    check_slots(&mut gpu, &roles, &back, &slots, "experts written back");
    store.release(&mut gpu).unwrap();
    store.settle(&mut gpu).unwrap();
    let counts = store.counts();
    assert!(counts.writebacks >= 4 && counts.host_hits >= 4, "{counts:?}");
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// In LRU order (STRAYDOG_EXPERT_LRFU=0), a newly filled expert goes in near the cold end and is given up before the experts a later pass used again.
#[test]
fn a_new_expert_leaves_before_the_ones_a_later_pass_used_again() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    // 16 slots and a reserve of 4; a host tier for every expert
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    store.set_lrfu(None);
    store.set_probation(100);
    let pass = |store: &mut DeviceExperts, gpu: &mut Backend, experts: std::ops::Range<usize>, what: &str| {
        let experts: Vec<usize> = experts.collect();
        let slots = store.acquire(gpu, 0, &experts).unwrap();
        check_slots(gpu, &roles, &experts, &slots, what);
        store.release(gpu).unwrap();
    };
    // Eight experts, used again by a second pass; four more, used once; then four more, for which four must leave.
    pass(&mut store, &mut gpu, 0..8, "the first eight");
    pass(&mut store, &mut gpu, 0..8, "the first eight again");
    pass(&mut store, &mut gpu, 8..12, "four used once");
    pass(&mut store, &mut gpu, 12..16, "four more");
    store.settle(&mut gpu).unwrap();
    let held = |store: &DeviceExperts, experts: std::ops::Range<usize>| experts.filter(|&expert| store.in_vram(0, expert)).count();
    // (a tenth of 16 slots is one deep: one or two of the oldest go with the new ones, as slots of the same place fall)
    assert_eq!(held(&store, 2..8), 6, "the experts used again stay");
    assert!(held(&store, 8..16) <= 6, "the experts used once leave first");
    assert_eq!(held(&store, 0..16), 12);
    // Plain LRU order gives up the four oldest instead.
    drop(store);
    std::fs::remove_file(&path).unwrap();
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    store.set_lrfu(None);
    store.set_probation(0);
    pass(&mut store, &mut gpu, 0..8, "the first eight");
    pass(&mut store, &mut gpu, 0..8, "the first eight again");
    pass(&mut store, &mut gpu, 8..12, "four used once");
    pass(&mut store, &mut gpu, 12..16, "four more");
    store.settle(&mut gpu).unwrap();
    assert_eq!((held(&store, 0..4), held(&store, 4..16)), (0, 12));
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// In LRFU order (the default), experts used by two passes outlast newer ones used by one, with no probation: the four that must leave
/// are of those used once.
#[test]
fn lrfu_keeps_the_experts_used_more_often() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    store.set_lrfu(Some(straydog_engine::experts::LRFU_HALF_LIFE));
    store.set_probation(0);
    let pass = |store: &mut DeviceExperts, gpu: &mut Backend, experts: std::ops::Range<usize>, what: &str| {
        let experts: Vec<usize> = experts.collect();
        let slots = store.acquire(gpu, 0, &experts).unwrap();
        check_slots(gpu, &roles, &experts, &slots, what);
        store.release(gpu).unwrap();
    };
    pass(&mut store, &mut gpu, 0..8, "the first eight");
    pass(&mut store, &mut gpu, 0..8, "the first eight again");
    pass(&mut store, &mut gpu, 8..12, "four used once");
    pass(&mut store, &mut gpu, 12..16, "four more");
    store.settle(&mut gpu).unwrap();
    let held = |store: &DeviceExperts, experts: std::ops::Range<usize>| experts.filter(|&expert| store.in_vram(0, expert)).count();
    assert_eq!(held(&store, 0..8), 8, "the experts used twice stay");
    assert_eq!(held(&store, 8..16), 4, "four of those used once leave");
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn experts_with_staging_only() {
    let counts = run(0, 200);
    eprintln!("{counts:?}");
    assert!(counts.drive_reads > 0 && counts.host_hits == 0 && counts.writebacks == 0);
}

/// A read that fails (here: a block that does not verify) puts nothing in either tier and fails
/// only a pass holding its expert: a failed prefetch no pass took fails nothing (counted), one a
/// pass took fails that pass, as does the pass's own read; the expert is read again on its next
/// use, and the store stays usable.
#[test]
fn a_failed_read_leaves_both_tiers() {
    let layers = roles();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-failing", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();
    let role = layers[0].as_ref().unwrap()[1];
    // A block in the middle of expert 5's up rows (an edge block is shared with a neighbour).
    let bad = (role.base + 5 * role.stride + role.stride / 2) & !4095;
    let failures = Arc::new(AtomicU64::new(0));
    let left = failures.clone();
    // A failing read takes 100 ms: a pass issued right after a prefetch finds it still in flight.
    let verifier: Verifier = Arc::new(move |_, offset, data: &[u8]| {
        let covers = (offset..offset + data.len() as u64).contains(&bad);
        if covers && left.load(Ordering::Relaxed) > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            left.fetch_sub(1, Ordering::Relaxed);
            return Err(format!("block {bad} does not verify"));
        }
        Ok(())
    });
    let layout = Arc::new(Layout::new(&[File::open(&path).unwrap()], layers.clone(), Some(verifier)).unwrap());
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, 1 << 26).unwrap();
    // A prefetch whose read fails, taken by no pass.
    failures.store(1, Ordering::Relaxed);
    store.prefetch(&mut gpu, 0, &[5], true).unwrap();
    store.settle(&mut gpu).unwrap();
    assert_eq!(store.counts().failed_unwaited, 1);
    // A prefetch a pass takes before its read fails, then the pass's own read of it.
    failures.store(1, Ordering::Relaxed);
    store.prefetch(&mut gpu, 0, &[5], true).unwrap();
    assert!(store.acquire(&mut gpu, 0, &[4, 5, 6]).unwrap_err().contains("does not verify"), "the taken prefetch");
    store.release(&mut gpu).unwrap();
    failures.store(1, Ordering::Relaxed);
    assert!(store.acquire(&mut gpu, 0, &[4, 5, 6]).unwrap_err().contains("does not verify"), "the pass's own read");
    store.release(&mut gpu).unwrap();
    let slots = store.acquire(&mut gpu, 0, &[4, 5, 6]).unwrap();
    for (expert, slot) in [4, 5, 6].into_iter().zip(&slots) {
        let want = expected(layers[0].as_ref().unwrap(), expert);
        let mut got = vec![0u8; want.len()];
        gpu.read_buffer(slot, 0, &mut got).unwrap();
        assert!(got == want, "expert {expert} differs after the failed reads");
    }
    store.release(&mut gpu).unwrap();
    store.settle(&mut gpu).unwrap();
    assert_eq!(store.counts().failed_unwaited, 1);
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// Experts of two sizes (a class of slots each): every acquired slot still matches the file,
/// through drive reads, host hits, write-backs and prefetches in both classes.
#[test]
fn experts_of_two_sizes() {
    let counts = run_with(sized_roles(STRIDES, [90_001, 30_011, 120_007]), 16, 30, 400);
    eprintln!("{counts:?}");
    assert!(counts.drive_reads > 0 && counts.host_hits > 0 && counts.writebacks > 0 && counts.prefetched > 0);
}

/// From the fewest slots a store takes to more than every expert, with no host tier, a host tier
/// of one slot, and one that holds every expert: each pass gets the file's bytes (checked in
/// `run_with`), and with room for every expert in either tier an expert leaves the drive once
/// (again only when a prefetch of it was cancelled before its read landed).
#[test]
fn experts_at_several_capacities() {
    for (slots, host) in [(16, 0), (16, 1), (16, 7), (40, 7), (40, 100), (100, 0), (100, 100)] {
        let counts = run_with(roles(), slots, host, 300);
        eprintln!("{slots} slots, {host} host slots: {counts:?}");
        let experts = 2 * EXPERTS as u64;
        if slots >= 2 * EXPERTS + 4 || host >= 2 * EXPERTS as u64 {
            assert!(counts.drive_reads <= experts + counts.prefetch_unused, "{slots}/{host}: {counts:?}");
        }
        if slots >= 2 * EXPERTS + 4 {
            assert_eq!(counts.writebacks, 0, "{slots}/{host}: every expert fits in VRAM");
        }
        if host == 0 {
            assert_eq!(counts.host_hits + counts.writebacks, 0, "{slots}/{host}: no host tier");
        }
    }
}

/// A verifier that panics fails its read like a refused block: the pass gets an error, the
/// store stays usable.
#[test]
fn a_panicking_verifier_fails_its_read() {
    let layers = roles();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-panicking", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();
    let role = layers[0].as_ref().unwrap()[0];
    let bad = (role.base + 7 * role.stride + role.stride / 2) & !4095;
    let left = Arc::new(AtomicU64::new(1));
    let remaining = left.clone();
    let verifier: Verifier = Arc::new(move |_, offset, data: &[u8]| {
        if (offset..offset + data.len() as u64).contains(&bad) && remaining.fetch_sub(1, Ordering::Relaxed) == 1 {
            panic!("a verifier bug");
        }
        Ok(())
    });
    let layout = Arc::new(Layout::new(&[File::open(&path).unwrap()], layers.clone(), Some(verifier)).unwrap());
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, 1 << 26).unwrap();
    assert!(store.acquire(&mut gpu, 0, &[7]).unwrap_err().contains("panicked"));
    store.release(&mut gpu).unwrap();
    let slots = store.acquire(&mut gpu, 0, &[7, 8]).unwrap();
    for (expert, slot) in [7, 8].into_iter().zip(&slots) {
        let want = expected(layers[0].as_ref().unwrap(), expert);
        let mut got = vec![0u8; want.len()];
        gpu.read_buffer(slot, 0, &mut got).unwrap();
        assert!(got == want, "expert {expert} differs after the panicked read");
    }
    store.release(&mut gpu).unwrap();
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// A prefetch an earlier pass of its layer cancelled, taken by a later pass before its read
/// lands: the pass still gets the expert (read again), with the file's bytes.
#[test]
fn a_cancelled_prefetch_taken_before_it_lands() {
    let layers = roles();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-cancelled", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();
    // Slow reads on one reader thread: the prefetch's later chunks are still queued when its
    // layer's next pass cancels it.
    let verifier: Verifier = Arc::new(|_, _, _: &[u8]| {
        std::thread::sleep(std::time::Duration::from_millis(100));
        Ok(())
    });
    let layout = Arc::new(Layout::new(&[File::open(&path).unwrap()], layers.clone(), Some(verifier)).unwrap());
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(1)), 16, 1 << 26).unwrap();
    // Expert 3 resident first, so the pass that cancels the prefetch waits for no read of its own.
    drop(store.acquire(&mut gpu, 0, &[3]).unwrap());
    store.release(&mut gpu).unwrap();
    store.settle(&mut gpu).unwrap();
    store.prefetch(&mut gpu, 0, &[9], true).unwrap();
    // This pass of layer 0 does not take expert 9: its read is cancelled midway.
    drop(store.acquire(&mut gpu, 0, &[3]).unwrap());
    store.release(&mut gpu).unwrap();
    // The next pass takes it at once, before the cancelled read lands.
    let slots = store.acquire(&mut gpu, 0, &[9, 3]).unwrap();
    for (expert, slot) in [9, 3].into_iter().zip(&slots) {
        let want = expected(layers[0].as_ref().unwrap(), expert);
        let mut got = vec![0u8; want.len()];
        gpu.read_buffer(slot, 0, &mut got).unwrap();
        assert!(got == want, "expert {expert} differs after the cancelled prefetch");
    }
    store.release(&mut gpu).unwrap();
    assert!(store.counts().prefetch_unused >= 1);
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// Page-locks a host buffer until dropped, so a panic still unregisters it.
struct Pinned {
    pointer: *mut u8,
}

impl Pinned {
    fn new(buffer: &mut straydog_engine::storage::Buffer) -> Pinned {
        let pointer = buffer.as_mut_slice().as_mut_ptr();
        // SAFETY: `buffer` outlives the guard, and the guard unpins before `buffer` is dropped.
        unsafe { straydog_engine::transfer::pin_host(pointer, buffer.capacity()).unwrap() };
        Pinned { pointer }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: pinned in `new`. Copies into the range have been waited for by the time it drops,
        // or the test is unwinding and the device is about to go with it.
        unsafe { straydog_engine::transfer::unpin_host(self.pointer).unwrap() };
    }
}

/// A pipelined decode step's use of the store: experts the table does not show found on the host
/// (either layout) or read there from the drive, VRAM experts copied out, experts moved between the
/// tiers (promote, demote); every byte the host or a slot holds is the file's.
#[test]
fn experts_moved_for_a_decode_table() {
    use straydog_engine::experts::HostSource;
    use straydog_engine::transfer::Stream;
    let layers = roles();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-decode", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();
    let layout = Arc::new(Layout::new(&[File::open(&path).unwrap()], layers.clone(), None).unwrap());
    let host_budget = 24 * (STRIDES.iter().sum::<u64>() + 4 * 4096).next_multiple_of(4096);
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, host_budget).unwrap();
    let slot_bytes = store.slot_size(0).unwrap() as usize;
    let mut copy = straydog_engine::storage::Buffer::new(slot_bytes);
    let _pinned = Pinned::new(&mut copy);
    let mut random = Random(0x5eed_1234);
    let (mut from_host, mut from_drive, mut from_vram, mut promoted, mut demoted) = (0, 0, 0, 0, 0);
    for step in 0..400 {
        let layer = if step % 2 == 0 { 0 } else { 2 };
        let roles = layers[layer].as_ref().unwrap();
        let expert = random.below(EXPERTS);
        let want = expected(roles, expert);
        let generation = store.vram_generation();
        if store.vram_ready(&mut gpu, layer, expert).unwrap().is_some() || store.in_vram(layer, expert) {
            // SAFETY: page-locked, of a slot's bytes.
            assert!(unsafe { store.copy_out(&mut gpu, layer, expert, copy.as_mut_slice().as_mut_ptr()).unwrap() });
            assert!(copy.as_slice()[..want.len()] == want[..], "step {step}: a VRAM copy differs from the file");
            from_vram += 1;
            // Now and then it goes back to the host tier, its slot reused only after this point.
            if random.below(3) == 0 {
                let after = gpu.mark(Stream::Compute).unwrap();
                assert!(store.demote(&mut gpu, layer, expert, after).unwrap());
                assert!(store.vram_generation() != generation);
                demoted += 1;
            }
            continue;
        }
        let mut source = store.host_source(&mut gpu, layer, expert).unwrap();
        if matches!(source, HostSource::Absent) {
            store.fetch_host(&mut gpu, layer, expert, random.below(2) == 0).unwrap();
            from_drive += 1;
        } else {
            from_host += 1;
        }
        // (a read that failed leaves the expert in neither tier, which is a failure of the test, not a reason to look again for ever)
        let mut looks = 0;
        while matches!(source, HostSource::Absent | HostSource::Reading) {
            looks += 1;
            assert!(looks < 10_000, "step {step}: the expert is in neither tier after {looks} looks (a failed read?)");
            if matches!(source, HostSource::Reading) {
                store.wait_reads(&mut gpu).unwrap();
            }
            source = store.host_source(&mut gpu, layer, expert).unwrap();
        }
        let HostSource::Ready(pointers) = source else { panic!("step {step}: neither tier nor VRAM holds the expert") };
        let mut at = 0;
        for (role, pointer) in roles.iter().zip(pointers) {
            // SAFETY: the role's bytes in the host tier, untouched until the store's next change.
            let got = unsafe { std::slice::from_raw_parts(pointer, role.bytes as usize) };
            assert!(got == &want[at..at + role.bytes as usize], "step {step}: a host copy differs from the file");
            at += role.bytes as usize;
        }
        // Now and then it moves into a free slot (once its upload lands, the slot holds it).
        if random.below(2) == 0 {
            if let Some((_, mark)) = store.promote(&mut gpu, layer, expert).unwrap() {
                assert!(gpu.mark_done(mark, true).unwrap());
                assert!(store.vram_ready(&mut gpu, layer, expert).unwrap().is_some());
                assert!(!store.in_host(layer, expert));
                promoted += 1;
            }
        }
    }
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
    assert!(from_host > 0 && from_drive > 0 && from_vram > 0 && promoted > 0 && demoted > 0,
            "host {from_host}, drive {from_drive}, VRAM {from_vram}, promoted {promoted}, demoted {demoted}");
}

/// A tier still growing ([`DeviceExperts::give_back`] before the store has taken its arenas): what it gives back first is what holds no
/// expert, the arenas its pinner made, and only as much as is asked while the pinner has them ready; the store then fills and reads every
/// expert back as the file has it with what is left.
#[test]
fn a_growing_host_tier_gives_back_what_it_has_not_taken() {
    let layers = roles();
    let host_slot = (STRIDES.iter().sum::<u64>() + 4 * 4096).next_multiple_of(4096);
    straydog_engine::experts::set_arena_limit((8 * host_slot) as usize);
    let (path, mut gpu, mut store, _) = open(&layers, 16, 2 * EXPERTS as u64);
    // (the pinner hands its arenas over within a moment: page-locking ten small ones is quick)
    std::thread::sleep(std::time::Duration::from_millis(1000));
    let taken = store.host_tier_bytes();
    let freed = store.give_back(&mut gpu, 1).unwrap();
    assert!(freed > 0 && freed <= 8 * host_slot * 2, "one arena it had not taken, not the whole plan: {freed}");
    assert_eq!(store.host_tier_bytes(), taken, "no arena that holds experts went");
    for layer in [0, 2] {
        let roles = layers[layer].clone().unwrap();
        for batch in (0..EXPERTS).collect::<Vec<usize>>().chunks(8) {
            let slots = store.acquire(&mut gpu, layer, batch).unwrap();
            check_slots(&mut gpu, &roles, batch, &slots, "after a growing tier gave an arena back");
            store.release(&mut gpu).unwrap();
        }
    }
    assert!(store.host_tier_bytes() > taken, "it went on growing with the arenas left");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// The host tier given back to the machine ([`DeviceExperts::give_back`]): its newest arenas go and the first stays, whatever they held;
/// every expert then reads back as the file has it (those the arenas given back held come from the drive again), and the store goes on
/// filling and evicting with the arena it has left.
#[test]
fn a_host_tier_gives_its_newest_arenas_back() {
    let layers = roles();
    // (arenas of eight host slots: the tier of every expert of both layers has ten)
    let host_slot = (STRIDES.iter().sum::<u64>() + 4 * 4096).next_multiple_of(4096);
    straydog_engine::experts::set_arena_limit((8 * host_slot) as usize);
    let (path, mut gpu, mut store, reads) = open(&layers, 16, 2 * EXPERTS as u64);
    let every = |store: &mut DeviceExperts, gpu: &mut Backend, what: &str| {
        for layer in [0, 2] {
            let roles = layers[layer].clone().unwrap();
            for batch in (0..EXPERTS).collect::<Vec<usize>>().chunks(8) {
                let slots = store.acquire(gpu, layer, batch).unwrap();
                check_slots(gpu, &roles, batch, &slots, what);
                store.release(gpu).unwrap();
            }
        }
    };
    // Twice through all 80 experts in 16 VRAM slots: the second time, most of them come from the host tier.
    every(&mut store, &mut gpu, "filling the tier");
    every(&mut store, &mut gpu, "from the tier");
    let before = store.host_tier_bytes();
    assert!(before >= 8 * host_slot * 4, "the tier took {before} bytes");
    let freed = store.give_back(&mut gpu, before / 2).unwrap();
    // (what is given back may include arenas the pinner made that the store had not taken yet: they held no expert)
    let after = store.host_tier_bytes();
    assert!(freed >= before / 2 && after < before && after >= before.saturating_sub(freed), "{freed} given back, {before} -> {after} held");
    let drive = reads.load(Ordering::Relaxed);
    every(&mut store, &mut gpu, "after half the tier went back");
    assert!(reads.load(Ordering::Relaxed) > drive, "the experts given back are read from the drive again");
    // All of it: the first arena stays, and nothing more goes.
    store.give_back(&mut gpu, u64::MAX).unwrap();
    let kept = store.host_tier_bytes();
    assert!(kept > 0 && kept <= after, "{kept} kept");
    assert_eq!(store.give_back(&mut gpu, u64::MAX).unwrap(), 0);
    every(&mut store, &mut gpu, "with one arena left");
    every(&mut store, &mut gpu, "with one arena left, again");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// A region lent to the store ([`DeviceExperts::lend`]) holds experts like the store's own slots;
/// the lender takes the region's start back between passes (the experts there go to the host
/// tier, the compute stream waiting for their copies) and overwrites it on the compute stream;
/// given back, its slots fill after that work. Every expert reads back as the file has it.
#[test]
fn a_lent_region_holds_experts_and_goes_back_to_its_lender() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    // 16 slots and a reserve of 4; a host tier for every expert
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    // (plain LRU order: which experts are still in VRAM below follows from the oldest leaving first)
    store.set_probation(0);
    let slot_bytes = store.slot_size(0).unwrap();
    let region = gpu.buffer(slot_bytes * 12 + 1000).unwrap();
    assert_eq!(store.lend(region).unwrap(), 12);
    assert_eq!(store.lent_slots(), (12, 12));
    // 24 experts: more than the store's own slots hold beside their reserve
    for batch in [(0..8).collect::<Vec<usize>>(), (8..16).collect(), (16..24).collect()] {
        let slots = store.acquire(&mut gpu, 0, &batch).unwrap();
        check_slots(&mut gpu, &roles, &batch, &slots, "into own and lent slots");
        store.release(&mut gpu).unwrap();
    }
    // The lender takes back the region's first half (six slots) and overwrites it on the compute
    // stream.
    let half = slot_bytes * 6;
    store.reclaim(&mut gpu, half).unwrap();
    assert_eq!(store.lent_slots(), (6, 12));
    // The experts the six slots held went to the host tier: every one of the 24 is in VRAM or there, and at least six only there. (Where
    // the fills keep the host tier's copy, as a build that page-locks the banks as copies does, nothing is written back: the copy stays.)
    // (no settle here: the lender's work below must wait for the write-backs by itself)
    let lost: Vec<usize> = (0..24).filter(|&expert| !store.in_vram(0, expert) && !store.in_host(0, expert)).collect();
    assert!(lost.is_empty(), "experts in neither VRAM nor the host tier after the reclaim: {lost:?}");
    let host_only = (0..24).filter(|&expert| store.in_host(0, expert) && !store.in_vram(0, expert)).count();
    assert!(host_only >= 6, "{host_only} experts in the host tier alone after six slots went back");
    let before = store.counts();
    let floats = half / 4;
    let (gate, up) = (gpu.buffer(floats * 4).unwrap(), gpu.buffer(floats * 4).unwrap());
    gpu.write_buffer(&gate, 0, &vec![1.5f32; floats as usize]).unwrap();
    gpu.write_buffer(&up, 0, &vec![2.0f32; floats as usize]).unwrap();
    for _ in 0..20 {
        gpu.swiglu(gate.base(), up.base(), 1, floats, 0.0, None, region.base()).unwrap();
    }
    // Every expert, wherever it went, reads back intact (those taken back from the host tier).
    for batch in [(0..8).collect::<Vec<usize>>(), (8..16).collect(), (16..24).collect()] {
        let slots = store.acquire(&mut gpu, 0, &batch).unwrap();
        check_slots(&mut gpu, &roles, &batch, &slots, "after the region's start was taken back");
        for slot in &slots {
            let start = slot.base() as u64;
            assert!(start < region.base() as u64 || start >= region.base() as u64 + half, "an expert in a slot taken back");
        }
        store.release(&mut gpu).unwrap();
    }
    // (those taken back came from VRAM and the host tier, none from the drive)
    let taken = store.counts();
    assert_eq!(taken.drive_reads, before.drive_reads, "{taken:?}");
    assert!(taken.host_hits > before.host_hits, "{taken:?}");
    // Given back after more work on its bytes: fills into it wait for that work.
    for _ in 0..20 {
        gpu.swiglu(gate.base(), up.base(), 1, floats, 0.0, None, region.base()).unwrap();
    }
    let after = gpu.mark(straydog_engine::transfer::Stream::Compute).unwrap();
    store.restore(after);
    assert_eq!(store.lent_slots(), (12, 12));
    for batch in [(24..32).collect::<Vec<usize>>(), (32..40).collect(), (0..8).collect()] {
        let slots = store.acquire(&mut gpu, 0, &batch).unwrap();
        check_slots(&mut gpu, &roles, &batch, &slots, "after the region came back");
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// Several regions lent to the store (DeepSeek-V4.1's arena and its kv source buffers): each goes
/// back by its own reclaim, the others' slots untouched; a region given back past a point keeps the
/// bytes before it, and no expert lands in bytes its lender holds. Every expert reads back as the
/// file has it.
#[test]
fn lent_regions_go_back_each_on_its_own() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    let slot_bytes = store.slot_size(0).unwrap();
    let (first, second) = (gpu.buffer(slot_bytes * 4).unwrap(), gpu.buffer(slot_bytes * 8 + 500).unwrap());
    assert_eq!(store.lend_region(first).unwrap(), (0, 4));
    assert_eq!(store.lend_region(second).unwrap(), (1, 8));
    assert_eq!(store.lent_slots(), (12, 12));
    let fill = |gpu: &mut Backend, store: &mut DeviceExperts, batches: &[std::ops::Range<usize>], held: &[(u64, u64)], what: &str| {
        for batch in batches {
            let batch: Vec<usize> = batch.clone().collect();
            let slots = store.acquire(gpu, 0, &batch).unwrap();
            check_slots(gpu, &roles, &batch, &slots, what);
            for slot in &slots {
                let start = slot.base() as u64;
                assert!(held.iter().all(|&(from, to)| start + slot_bytes <= from || start >= to), "{what}: an expert in bytes a lender holds");
            }
            store.release(gpu).unwrap();
        }
    };
    fill(&mut gpu, &mut store, &[0..8, 8..16, 16..24], &[], "into own and both regions' slots");
    // The second region's first five slots back: the first region's four stay lent.
    let (base, five) = (second.base() as u64, slot_bytes * 5);
    store.reclaim_region(&mut gpu, 1, five).unwrap();
    assert_eq!(store.lent_slots(), (7, 12));
    let floats = five / 4;
    let ones = gpu.buffer(floats * 4).unwrap();
    gpu.write_buffer(&ones, 0, &vec![1.0f32; floats as usize]).unwrap();
    for _ in 0..10 {
        gpu.copy(ones.base().cast_const(), second.base(), five).unwrap();
    }
    fill(&mut gpu, &mut store, &[24..32, 0..8, 32..40], &[(base, base + five)], "after the second region's start went back");
    // Given back from its third slot on: the first two stay with the lender.
    let after = gpu.mark(straydog_engine::transfer::Stream::Compute).unwrap();
    store.restore_region(1, after, slot_bytes * 2);
    assert_eq!(store.lent_slots(), (10, 12));
    fill(&mut gpu, &mut store, &[40..48, 8..16, 16..24], &[(base, base + slot_bytes * 2)], "after part of it came back");
    // The first region back whole, and given back whole (the region the arena's reclaim and restore take).
    store.reclaim(&mut gpu, slot_bytes * 4).unwrap();
    assert_eq!(store.lent_slots(), (6, 12));
    let after = gpu.mark(straydog_engine::transfer::Stream::Compute).unwrap();
    store.restore(after);
    assert_eq!(store.lent_slots(), (10, 12));
    fill(&mut gpu, &mut store, &[0..8, 24..32], &[(base, base + slot_bytes * 2)], "after the first region came back");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// Fills taken by [`DeviceExperts::acquire_gate_up`] read back whole once [`await_rest`] waited for
/// their downs, and a release before that wait fails.
#[test]
fn a_fill_taken_at_its_gate_and_up_is_whole_after_the_rest() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    let mut random = Random(0x9876_5432);
    for step in 0..60 {
        let mut experts: Vec<usize> = (0..1 + random.below(6)).map(|_| random.below(EXPERTS)).collect();
        experts.sort_unstable();
        experts.dedup();
        let slots = store.acquire_gate_up(&mut gpu, 0, &experts).unwrap();
        if step == 0 {
            assert!(store.release(&mut gpu).is_err(), "a release before the downs were waited for");
        }
        store.await_rest(&mut gpu).unwrap();
        check_slots(&mut gpu, &roles, &experts, &slots, &format!("step {step}"));
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    assert!(store.counts().host_hits > 0, "{:?}", store.counts());
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// A request queues every miss's gate and up before any of their downs (so a pass waiting for
/// the gates and ups does not wait behind another expert's down); the slots still hold every
/// byte once the rest is awaited, from the host tier as from the drive.
#[test]
fn a_request_uploads_the_gates_and_ups_before_the_downs() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    let mut random = Random(0x5eed_1234);
    for step in 0..60 {
        let mut experts: Vec<usize> = (0..2 + random.below(5)).map(|_| random.below(EXPERTS)).collect();
        experts.sort_unstable();
        experts.dedup();
        store.request(&mut gpu, 0, &experts).unwrap();
        let slots = store.acquire_gate_up(&mut gpu, 0, &experts).unwrap();
        store.await_rest(&mut gpu).unwrap();
        check_slots(&mut gpu, &roles, &experts, &slots, &format!("step {step}"));
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    assert!(store.counts().host_hits > 0, "{:?}", store.counts());
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// A request filled an expert at a time (as the engine does across devices) is a request of them
/// all at once: the gates and ups are whole once [`DeviceExperts::acquire_gate_up`] returns (one
/// mark behind all of them, not one for each expert), the downs once the rest is awaited.
#[test]
fn a_request_filled_an_expert_at_a_time_holds_every_byte() {
    let layers = roles();
    let roles = layers[0].clone().unwrap();
    let head = roles[..2].iter().map(|role| role.bytes).sum::<u64>() as usize;
    let (path, mut gpu, mut store, _) = open(&layers, 16, EXPERTS as u64);
    let mut random = Random(0x7a11_c0de);
    for step in 0..60 {
        let mut experts: Vec<usize> = (0..2 + random.below(5)).map(|_| random.below(EXPERTS)).collect();
        experts.sort_unstable();
        experts.dedup();
        store.request_begin(&mut gpu, 0, &experts).unwrap();
        while store.request_step(&mut gpu).unwrap() {}
        store.request_end(&mut gpu).unwrap();
        let slots = store.acquire_gate_up(&mut gpu, 0, &experts).unwrap();
        for (&expert, slot) in experts.iter().zip(&slots) {
            let want = expected(&roles, expert);
            let mut got = vec![0u8; head];
            gpu.read_buffer(slot, 0, &mut got).unwrap();
            assert!(got == want[..head], "step {step}: expert {expert}'s gate and up differ from the file");
        }
        store.await_rest(&mut gpu).unwrap();
        check_slots(&mut gpu, &roles, &experts, &slots, &format!("step {step}"));
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    assert!(store.counts().host_hits > 0, "{:?}", store.counts());
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// A pass's fill of experts whose roles take several read chunks uploads each chunk as it lands:
/// [`DeviceExperts::acquire_gate_up`] gives the slots once their gate and up are in (read back
/// right then), [`await_rest`] once their downs are too. A chunk that fails fails the pass that
/// waits for it, the down's in await_rest and the gate's or up's in the acquire, and the expert
/// is read again whole on its next use.
#[test]
fn a_streamed_fill_lands_chunk_by_chunk() {
    let layers = sized_roles([600_001, 600_001, 400_003], STRIDES);
    let roles = layers[0].clone().unwrap();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-{}-streamed", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();
    // The block a failing read covers (none: u64::MAX), and how many more reads of it fail.
    let bad = Arc::new(AtomicU64::new(u64::MAX));
    let failures = Arc::new(AtomicU64::new(0));
    let (block, left) = (bad.clone(), failures.clone());
    // A failing chunk takes 100 ms: the expert's other chunks land long before it.
    let verifier: Verifier = Arc::new(move |_, offset, data: &[u8]| {
        for (index, &value) in data.iter().enumerate() {
            let at = offset + index as u64;
            if at < end + 333 && value != byte(at) {
                return Err(format!("byte {at} read wrong"));
            }
        }
        let covers = (offset..offset + data.len() as u64).contains(&block.load(Ordering::Relaxed));
        if covers && left.load(Ordering::Relaxed) > 0 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            left.fetch_sub(1, Ordering::Relaxed);
            return Err("a block does not verify".to_string());
        }
        Ok(())
    });
    let layout = Arc::new(Layout::new(&[File::open(&path).unwrap()], layers.clone(), Some(verifier)).unwrap());
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, 1 << 24).unwrap();
    let head = (roles[0].bytes + roles[1].bytes) as usize;
    let check_heads = |gpu: &mut Backend, experts: &[usize], slots: &[straydog_engine::ops::Buffer], what: &str| {
        for (&expert, slot) in experts.iter().zip(slots) {
            let want = expected(&roles, expert);
            let mut got = vec![0u8; head];
            gpu.read_buffer(slot, 0, &mut got).unwrap();
            assert!(got == want[..head], "{what}: expert {expert}'s gate and up differ from the file");
        }
    };
    let mut random = Random(0x2468_ace0);
    for step in 0..30 {
        let mut experts: Vec<usize> = (0..1 + random.below(5)).map(|_| random.below(EXPERTS)).collect();
        experts.sort_unstable();
        experts.dedup();
        let slots = store.acquire_gate_up(&mut gpu, 0, &experts).unwrap();
        check_heads(&mut gpu, &experts, &slots, &format!("step {step}"));
        store.await_rest(&mut gpu).unwrap();
        check_slots(&mut gpu, &roles, &experts, &slots, &format!("step {step}"));
        store.release(&mut gpu).unwrap();
    }
    // A failing chunk of a down, then of a gate (each in the middle of its rows, of an expert no
    // slot holds now).
    let gone = |store: &DeviceExperts| (0..EXPERTS).find(|&expert| !store.in_vram(0, expert) && !store.in_host(0, expert)).unwrap();
    for (role, what) in [(2, "a down's chunk"), (0, "a gate's chunk")] {
        let expert = gone(&store);
        bad.store((roles[role].base + expert as u64 * roles[role].stride + roles[role].stride / 2) & !4095, Ordering::Relaxed);
        failures.store(1, Ordering::Relaxed);
        if role == 2 {
            let slots = store.acquire_gate_up(&mut gpu, 0, &[expert]).unwrap();
            check_heads(&mut gpu, &[expert], &slots, what);
            assert!(store.await_rest(&mut gpu).unwrap_err().contains("does not verify"), "{what}");
        } else {
            assert!(store.acquire_gate_up(&mut gpu, 0, &[expert]).unwrap_err().contains("does not verify"), "{what}");
        }
        store.release(&mut gpu).unwrap();
        assert!(!store.in_vram(0, expert) && !store.in_host(0, expert), "{what}: the expert stays in neither tier");
        let slots = store.acquire_gate_up(&mut gpu, 0, &[expert]).unwrap();
        store.await_rest(&mut gpu).unwrap();
        check_slots(&mut gpu, &roles, &[expert], &slots, &format!("after {what}"));
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    assert!(store.counts().drive_bytes > 0);
    drop(store);
    std::fs::remove_file(&path).unwrap();
}

/// Bulk uses one read per role here, while decode keeps its 256KiB pieces; both return
/// exactly the same authenticated payload, including every role's streamed head/tail.
#[test]
fn bulk_reads_and_decode_reads_preserve_expert_bytes() {
    let strides = [384 << 10, 384 << 10, 256 << 10];
    let mut base = 0;
    let roles: Vec<Role> = strides.into_iter().map(|stride| {
        let role = Role { file: 0, base, stride, bytes: stride };
        base += stride * EXPERTS as u64;
        role
    }).collect();
    let (path, mut gpu, mut store, reads) = open(&[Some(roles.clone())], 16, 24);
    store.request_bulk(&mut gpu, 0, &[0]).unwrap();
    let bulk = store.acquire(&mut gpu, 0, &[0]).unwrap();
    check_slots(&mut gpu, &roles, &[0], &bulk, "bulk");
    assert_eq!(reads.load(Ordering::Relaxed), 3);
    store.release(&mut gpu).unwrap();
    store.request(&mut gpu, 0, &[1]).unwrap();
    let decode = store.acquire(&mut gpu, 0, &[1]).unwrap();
    check_slots(&mut gpu, &roles, &[1], &decode, "decode");
    assert_eq!(reads.load(Ordering::Relaxed), 8);
    store.release(&mut gpu).unwrap();
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// A prefill streaming through VRAM and a host tier that hold far fewer experts than the file: no streamed expert is written back. A
/// write-back while streaming takes no host slot whose expert a streamed slot holds (else that expert's release wrote it back too, waiting
/// for its upload, and so on for every wave after); what VRAM lets go of instead comes back from the drive whole.
#[test]
fn a_prefill_through_a_full_store_writes_no_streamed_expert_back() {
    let layers = roles();
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 8);
    let mut random = Random(0x0bad_cafe);
    // Decoding over both layers' 80 experts fills VRAM and the host tier with what it last used.
    for step in 0..60 {
        let layer = if step % 2 == 0 { 0 } else { 2 };
        let expert = random.below(EXPERTS);
        let slots = store.acquire(&mut gpu, layer, &[expert]).unwrap();
        check_slots(&mut gpu, layers[layer].as_ref().unwrap(), &[expert], &slots, "decode");
        store.release(&mut gpu).unwrap();
    }
    let before = store.counts();
    // A prefill's two layers, every expert of each in waves of 6, the next wave prefetched beside each.
    for layer in [0, 2] {
        store.set_streaming(&mut gpu, true).unwrap();
        let experts: Vec<usize> = (0..EXPERTS).collect();
        let waves: Vec<&[usize]> = experts.chunks(6).collect();
        for (index, wave) in waves.iter().enumerate() {
            let slots = store.acquire(&mut gpu, layer, wave).unwrap();
            check_slots(&mut gpu, layers[layer].as_ref().unwrap(), wave, &slots, &format!("layer {layer} wave {index}"));
            if let Some(next) = waves.get(index + 1) {
                store.prefetch_bulk(&mut gpu, layer, next, true).unwrap();
            }
            store.release(&mut gpu).unwrap();
        }
        store.set_streaming(&mut gpu, false).unwrap();
    }
    let after = store.counts();
    // (each of the 16 residents is written back once at most as the waves take its slot; a streamed expert never is)
    let written = after.writebacks - before.writebacks;
    assert!(written <= 16, "{written} write-backs while 80 experts streamed through 16 slots");
    // What left both tiers is read again whole.
    for (layer, expert) in [(0, 3), (2, 17), (0, 39), (2, 0)] {
        let slots = store.acquire(&mut gpu, layer, &[expert]).unwrap();
        check_slots(&mut gpu, layers[layer].as_ref().unwrap(), &[expert], &slots, "after the prefill");
        store.release(&mut gpu).unwrap();
    }
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_prefill_streams_through_and_room_is_made_between_requests() {
    let layers = roles();
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 24);
    let check = |gpu: &mut Backend, store: &mut DeviceExperts, layer: usize, experts: &[usize], what: &str| {
        let slots = store.acquire(gpu, layer, experts).unwrap();
        check_slots(gpu, layers[layer].as_ref().unwrap(), experts, &slots, what);
        store.release(gpu).unwrap();
    };
    // Decoding fills every slot (one class: both layers' experts take the same bytes).
    for expert in 0..16 {
        check(&mut gpu, &mut store, if expert % 2 == 0 { 0 } else { 2 }, &[20 + expert], "decode");
    }
    // A prefill's layer 0 in waves of 6, the next prefetched beside each, then a guess at layer 2's
    // first wave (experts 0-5), of which its wave takes 1, 3 and 5.
    store.set_streaming(&mut gpu, true).unwrap();
    let waves: [&[usize]; 3] = [&[0, 1, 2, 3, 4, 5], &[6, 7, 8, 9, 10, 11], &[12, 13]];
    for (index, wave) in waves.iter().enumerate() {
        let slots = store.acquire(&mut gpu, 0, wave).unwrap();
        check_slots(&mut gpu, layers[0].as_ref().unwrap(), wave, &slots, "layer 0 wave");
        match waves.get(index + 1) {
            Some(next) => store.prefetch_bulk(&mut gpu, 0, next, true).unwrap(),
            None => store.prefetch_bulk(&mut gpu, 2, &[0, 1, 2, 3, 4, 5], true).unwrap(),
        }
        store.release(&mut gpu).unwrap();
    }
    // (the guesses land through layer 2's attention)
    store.wait_reads(&mut gpu).unwrap();
    store.set_streaming(&mut gpu, false).unwrap();
    // (the guesses at layer 2 stay for it; layer 0's streamed experts left)
    assert!(store.vram_keys().iter().all(|&(layer, expert)| layer == 2 || expert >= 20), "{:?}", store.vram_keys());
    store.set_streaming(&mut gpu, true).unwrap();
    check(&mut gpu, &mut store, 2, &[1, 3, 5, 30], "layer 2 wave");
    store.set_streaming(&mut gpu, false).unwrap();
    // Neither the guesses its wave took nor those it did not stay: only decoding's experts do.
    assert!(store.vram_keys().iter().all(|&(layer, expert)| expert >= 20 && (layer, expert) != (2, 30)), "{:?}", store.vram_keys());
    let free = store.free_slots(0);
    assert!(free >= 12, "{free} slots free after the prefill");
    // Decoding takes the free slots again; between requests the room comes back, a step at a time.
    for expert in 0..10 {
        check(&mut gpu, &mut store, 0, &[expert], "decode after");
    }
    assert!(!store.make_room(&mut gpu, 8, 1).unwrap());
    while !store.make_room(&mut gpu, 8, 2).unwrap() {}
    let free = store.free_slots(0);
    assert!(free >= 12, "{free} slots free after making room");
    // What went back to the host tier comes up whole.
    for expert in 0..10 {
        check(&mut gpu, &mut store, 0, &[expert], "after making room");
    }
    check(&mut gpu, &mut store, 2, &[21, 23, 25, 27, 29, 31, 33, 35], "decode's experts");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// A warm-up reads the most recent first and still leaves the LRU order the earlier run had; the
/// fill is offered only the room the stores have beside what they hold, and placing it evicts
/// nothing the warm-up put there.
#[test]
fn a_warm_up_keeps_the_places_it_is_given_and_a_fill_takes_only_the_room_left() {
    let layers = roles();
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 30);
    let (_, host_capacity) = store.capacity();
    // (the host tier's arena pinned, as a served model has it before any warm-up)
    store.prepare_staging().unwrap();
    // read 8, 7, 6, 5 (the most recent first), given the places 3, 2, 1, 0
    store.rank_warm(&[((0, 8), 3), ((0, 7), 2), ((0, 6), 1), ((0, 5), 0)]);
    let (_, _, hosted) = store.warm(&mut gpu, &[], &[(0, 8), (0, 7), (0, 6), (0, 5)]).unwrap();
    assert_eq!(hosted, 4);
    store.settle(&mut gpu).unwrap();
    let (vram, host) = store.contents();
    assert!(vram.is_empty());
    assert_eq!(host, vec![(0, 5), (0, 6), (0, 7), (0, 8)], "least recently used first, whatever the reads' order");
    // the same into VRAM slots (a free one each): the places hold there too
    store.rank_warm(&[((2, 9), 11), ((2, 4), 10)]);
    store.warm(&mut gpu, &[(2, 9), (2, 4)], &[]).unwrap();
    store.settle(&mut gpu).unwrap();
    assert_eq!(store.contents().0, vec![(2, 4), (2, 9)]);
    // the fill: VRAM's 16 slots are all reserve and a prefill's first waves, so nothing there; the host
    // tier's room is its capacity less what it holds and a reserve of 4, and nothing held is planned
    let all: Vec<(usize, usize)> = (0..EXPERTS).flat_map(|expert| [(0, expert), (2, expert)]).collect();
    let (plan_vram, plan_host) = store.fill_plan(&all);
    assert!(plan_vram.is_empty());
    assert_eq!(plan_host.len(), host_capacity - 4 - 4);
    assert!(plan_host.iter().all(|key| !host.contains(key) && !store.contents().0.contains(key)));
    let mut left = plan_host.as_slice();
    for _ in 0..1000 {
        let (_, _, placed) = store.warm(&mut gpu, &[], left).unwrap();
        left = &left[placed..];
        if left.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(left.is_empty());
    store.settle(&mut gpu).unwrap();
    let (_, now) = store.contents();
    assert_eq!(now.len(), host_capacity - 4);
    assert!(host.iter().all(|key| now.contains(key)), "the fill evicted what the warm-up had placed");
    assert!(store.fill_plan(&all).1.is_empty(), "no room left");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Decode passes count the experts they use; a prefill's streamed layers (nearly every expert, whatever
/// the prompt) do not.
#[test]
fn passes_count_their_experts_but_a_prefills_streamed_layers_do_not() {
    let layers = roles();
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 24);
    for experts in [vec![1, 2], vec![2, 5]] {
        store.acquire(&mut gpu, 0, &experts).unwrap();
        store.release(&mut gpu).unwrap();
    }
    store.set_streaming(&mut gpu, true).unwrap();
    store.acquire(&mut gpu, 2, &[3, 4]).unwrap();
    store.release(&mut gpu).unwrap();
    store.set_streaming(&mut gpu, false).unwrap();
    let mut uses = store.uses();
    uses.sort_unstable();
    assert_eq!(uses, vec![(0, 1, 1), (0, 2, 2), (0, 5, 1)]);
    store.clear_uses();
    assert!(store.uses().is_empty());
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Prefetching the next wave of a streaming layer before acquiring the current wave must not
/// cancel or double-read the next wave's experts.
#[test]
fn streaming_prefetch_wave_is_not_cancelled_by_current_wave_acquire() {
    let layers = roles();
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 48);
    store.set_streaming(&mut gpu, true).unwrap();
    let experts: Vec<usize> = (0..18).collect();
    let waves: Vec<&[usize]> = experts.chunks(6).collect();
    store.request_bulk(&mut gpu, 0, waves[0]).unwrap();
    for (index, wave) in waves.iter().enumerate() {
        if index > 0 {
            store.request_bulk(&mut gpu, 0, wave).unwrap();
        }
        if let Some(next) = waves.get(index + 1) {
            store.prefetch_wave(&mut gpu, 0, next, true).unwrap();
        }
        let slots = store.acquire(&mut gpu, 0, wave).unwrap();
        check_slots(&mut gpu, layers[0].as_ref().unwrap(), wave, &slots, &format!("wave {index}"));
        store.release(&mut gpu).unwrap();
    }
    store.set_streaming(&mut gpu, false).unwrap();
    let counts = store.counts();
    assert_eq!(counts.drive_reads, 18, "each expert must be read from the drive once, got {counts:?}");
    assert_eq!(counts.prefetch_unused, 0, "known next-wave prefetches must not be cancelled as unused");
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Soft-penalized (`!allowed`) experts recalled from the drive on critical tokens must compute with exact bytes,
/// count under `pruned_accesses`, reuse a bounded cold host sub-LRU so repeated recalls hit host RAM instead of
/// the drive after VRAM eviction, never evict resident hot experts, and never appear in saved warm-up `contents()`.
#[test]
fn cold_penalized_experts_never_pollute_host_tier_or_warm_contents() {
    let layers = roles();
    // 16 VRAM slots + 24 host slots hold all 20 hot experts (0..20) of layer 0 across VRAM + host RAM,
    // leaving surplus host copy room for a bounded cold_lru (host_capacity / 8 = 3 slots).
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 24);
    store.set_allowed(Arc::new(|_layer, expert| expert < 20), false);
    let layer0 = layers[0].as_ref().unwrap();
    let touch_hot = |store: &mut DeviceExperts, gpu: &mut Backend, label: &str| {
        for batch in (0..20usize).collect::<Vec<_>>().chunks(4) {
            let slots = store.acquire(gpu, 0, batch).unwrap();
            check_slots(gpu, layer0, batch, &slots, label);
            store.release(gpu).unwrap();
        }
    };
    // Warm all 20 hot experts into VRAM + host tier.
    touch_hot(&mut store, &mut gpu, "warm hot set");
    let reads_after_warm = store.counts().drive_reads;
    touch_hot(&mut store, &mut gpu, "confirm hot set resident");
    assert_eq!(store.counts().drive_reads, reads_after_warm, "hot set must be 100% VRAM+host resident");

    // Recall 18 cold (!allowed) experts (more than total VRAM slots and far more than cold_capacity).
    for cold in 22..40usize {
        let slots = store.acquire(&mut gpu, 0, &[cold]).unwrap();
        check_slots(&mut gpu, layer0, &[cold], &slots, &format!("cold {cold}"));
        store.release(&mut gpu).unwrap();
    }
    let after_cold = store.counts();
    assert_eq!(after_cold.pruned_accesses, 18, "each cold recall must be counted under pruned_accesses");
    assert_eq!(after_cold.drive_reads, reads_after_warm + 18);
    let (vram_mid, host_mid) = store.contents();
    assert!(vram_mid.iter().all(|&(_, e)| e < 20), "contents() VRAM list must exclude cold experts: {vram_mid:?}");
    assert!(host_mid.iter().all(|&(_, e)| e < 20), "contents() host list must exclude cold experts: {host_mid:?}");

    // Every one of the 20 hot experts must still be resident in VRAM or host RAM (zero drive reads),
    // and touching all 20 hot experts flushes cold experts out of VRAM while leaving the bounded
    // cold_lru entries (<= 3) cached in host RAM.
    let reads_before_recheck = store.counts().drive_reads;
    touch_hot(&mut store, &mut gpu, "hot set after cold recalls");
    assert_eq!(
        store.counts().drive_reads,
        reads_before_recheck,
        "cold recalls must not evict any hot resident expert to disk"
    );
    let cold_in_host: Vec<usize> = (22..40usize).filter(|&e| store.in_host(0, e)).collect();
    assert!(
        !cold_in_host.is_empty() && cold_in_host.len() <= 3,
        "cold host cache must stay bounded by cold_capacity (<= 3), got {cold_in_host:?}"
    );
    assert!(!store.in_vram(0, 39), "cold expert 39 should have been evicted from VRAM by the 20 hot experts");
    assert!(cold_in_host.contains(&39), "most recently recalled cold expert must remain in cold_lru: {cold_in_host:?}");
    let (vram_after, host_after) = store.contents();
    assert!(vram_after.iter().all(|&(_, e)| e < 20), "contents() VRAM list must exclude cold experts: {vram_after:?}");
    assert!(host_after.iter().all(|&(_, e)| e < 20), "contents() host list must exclude cold experts: {host_after:?}");

    // Re-acquiring cold expert 39 must now hit host RAM (zero drive read, +1 host_hit, exact bytes).
    let before_reacquire = store.counts();
    let slots = store.acquire(&mut gpu, 0, &[39]).unwrap();
    check_slots(&mut gpu, layer0, &[39], &slots, "reacquire cold 39 from cold_lru");
    store.release(&mut gpu).unwrap();
    let after_reacquire = store.counts();
    assert_eq!(after_reacquire.drive_reads, before_reacquire.drive_reads, "cached cold expert must hit host RAM, not drive");
    assert_eq!(after_reacquire.host_hits, before_reacquire.host_hits + 1, "cached cold expert must record a host hit");

    // Hot set remains 100% resident with zero drive reads even after repeated cold recall.
    let reads_final = store.counts().drive_reads;
    touch_hot(&mut store, &mut gpu, "hot set final check");
    assert_eq!(store.counts().drive_reads, reads_final, "hot set must stay 100% resident");

    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// During a streaming prefill, concurrent cold (`!allowed`) expert waves must recycle `cold_lru` /
/// emptied bounce slots instead of evicting hot-only `host_lru` residents, and hot writes must
/// reclaim `cold_lru` before dropping any hot expert.
#[test]
fn cold_experts_during_streaming_prefill_do_not_drop_hot_tier() {
    let layers = roles();
    // 16 VRAM + 24 host slots hold all 20 hot experts (0..20) with room for cold_lru (cap 3).
    let (path, mut gpu, mut store, _reads) = open(&layers, 16, 24);
    store.set_allowed(Arc::new(|_layer, expert| expert < 20), false);
    let layer0 = layers[0].as_ref().unwrap();
    for batch in (0..20usize).collect::<Vec<_>>().chunks(4) {
        let slots = store.acquire(&mut gpu, 0, batch).unwrap();
        check_slots(&mut gpu, layer0, batch, &slots, "warm hot");
        store.release(&mut gpu).unwrap();
    }
    let drops_before = store.counts().host_drops;
    store.set_streaming(&mut gpu, true).unwrap();
    // Stream waves mixing hot and cold experts (each wave up to 6 experts, more than cold_capacity=3).
    let stream_experts: Vec<usize> = (0..20usize).chain(22..38usize).collect();
    let waves: Vec<&[usize]> = stream_experts.chunks(6).collect();
    for (index, wave) in waves.iter().enumerate() {
        store.request_bulk(&mut gpu, 0, wave).unwrap();
        if let Some(next) = waves.get(index + 1) {
            store.prefetch_wave(&mut gpu, 0, next, true).unwrap();
        }
        let slots = store.acquire(&mut gpu, 0, wave).unwrap();
        check_slots(&mut gpu, layer0, wave, &slots, &format!("stream wave {index}"));
        store.release(&mut gpu).unwrap();
    }
    store.set_streaming(&mut gpu, false).unwrap();
    assert_eq!(
        store.counts().host_drops,
        drops_before,
        "streaming prefill with cold experts must not drop hot host-tier residents"
    );
    let reads_after_stream = store.counts().drive_reads;
    for batch in (0..20usize).collect::<Vec<_>>().chunks(4) {
        let slots = store.acquire(&mut gpu, 0, batch).unwrap();
        check_slots(&mut gpu, layer0, batch, &slots, "hot after stream");
        store.release(&mut gpu).unwrap();
    }
    assert_eq!(
        store.counts().drive_reads,
        reads_after_stream,
        "all 20 hot experts must remain resident after streaming prefill with cold experts"
    );
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Adaptive `cold_capacity` expands when spare VRAM is lent, actually populates and trims `cold_lru`
/// when lent VRAM is reclaimed (with zero hot host-tier drops and zero hot drive re-reads), serves
/// surviving cold entries from host and trimmed cold entries from drive with exact bytes, and
/// expands again on `restore`.
#[test]
fn adaptive_cold_capacity_expands_on_lend_and_shrinks_on_reclaim() {
    let layers = roles();
    // Two expert layers (0 and 2): 80 total experts, 60 active hot (0..30/layer), 20 cold (30..40/layer).
    // Base: 16 VRAM + 80 host -> surplus = 36 -> before_lend = 18.
    // Lent: +48 VRAM (64 total, 60 usable after reserve=4) -> surplus = 84 -> after_lend = min(42, 80/4=20) = 20.
    // Post-reclaim: 60 hot + 18 surviving cold = 78 <= 80 host slots (zero hot drops or re-reads).
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-adaptive-{}", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();

    let layout = Arc::new(
        Layout::new(&[File::open(&path).unwrap()], layers.clone(), None).unwrap()
            .with_experts(EXPERTS)
            .with_active_experts(30),
    );
    let host_slot = (STRIDES.iter().sum::<u64>() + 6 * 4096).next_multiple_of(4096);
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, 80 * host_slot).unwrap();
    store.set_allowed(Arc::new(|_layer, expert| expert < 30), false);

    let before_lend = store.cold_capacity();
    let region_bytes = 48 * (STRIDES.iter().sum::<u64>().next_multiple_of(256));
    let lent = store.lend(gpu.buffer(region_bytes).unwrap()).unwrap();
    assert_eq!(lent, 48);
    let after_lend = store.cold_capacity();
    assert!(after_lend > before_lend, "lending VRAM must expand cold_capacity ({before_lend} -> {after_lend})");

    // Populate cold_lru up to after_lend by acquiring all 20 cold experts across both layers.
    for layer in [0usize, 2] {
        let layer_roles = layers[layer].as_ref().unwrap();
        for cold in 30..40usize {
            let slots = store.acquire(&mut gpu, layer, &[cold]).unwrap();
            check_slots(&mut gpu, layer_roles, &[cold], &slots, &format!("fill cold ({layer}, {cold})"));
            store.release(&mut gpu).unwrap();
        }
    }
    // Load all 60 active hot experts into the 60 usable VRAM slots (base + lent), evicting all cold
    // experts out of VRAM so all after_lend cold entries actually reside in cold_lru (host-only).
    for layer in [0usize, 2] {
        let layer_roles = layers[layer].as_ref().unwrap();
        for hot in 0..30usize {
            let slots = store.acquire(&mut gpu, layer, &[hot]).unwrap();
            check_slots(&mut gpu, layer_roles, &[hot], &slots, &format!("fill hot ({layer}, {hot})"));
            store.release(&mut gpu).unwrap();
        }
    }
    let cold_before: Vec<(usize, usize)> = [0usize, 2].into_iter()
        .flat_map(|layer| (30..40usize).map(move |e| (layer, e)))
        .filter(|&(layer, e)| store.in_host(layer, e))
        .collect();
    assert_eq!(
        cold_before.len(), after_lend,
        "cold_lru must actually hold {after_lend} host-only cold experts before reclaim, got {}", cold_before.len()
    );

    // Reclaim all lent VRAM slots: cold_capacity must shrink to before_lend, trim cold_lru immediately,
    // and write back reclaimed hot experts with zero hot host-tier drops.
    let counts_before = store.counts();
    store.reset_cold_capacity_min();
    assert_eq!(store.cold_capacity_min(), after_lend);
    store.reclaim(&mut gpu, region_bytes).unwrap();
    assert_eq!(store.cold_capacity(), before_lend, "reclaim must shrink cold_capacity back to {before_lend}");
    assert_eq!(store.cold_capacity_min(), before_lend, "cold_capacity_min must record the reclaimed floor");
    assert_eq!(
        store.counts().host_drops, counts_before.host_drops,
        "reclaim must not drop hot experts from the host tier"
    );
    let cold_after: Vec<(usize, usize)> = [0usize, 2].into_iter()
        .flat_map(|layer| (30..40usize).map(move |e| (layer, e)))
        .filter(|&(layer, e)| store.in_host(layer, e))
        .collect();
    assert_eq!(
        cold_after.len(), before_lend,
        "reclaim must trim cold_lru from {after_lend} down to {before_lend}, got {}", cold_after.len()
    );
    let trimmed_cold: Vec<(usize, usize)> = cold_before.iter().copied().filter(|k| !cold_after.contains(k)).collect();
    assert_eq!(trimmed_cold.len(), after_lend - before_lend);

    // All 60 hot experts must re-acquire from VRAM/host with zero drive reads and exact bytes.
    let hot_reads_before = store.counts().drive_reads;
    let hot_bytes_before = store.counts().drive_bytes;
    for layer in [0usize, 2] {
        let layer_roles = layers[layer].as_ref().unwrap();
        for hot in 0..30usize {
            let slots = store.acquire(&mut gpu, layer, &[hot]).unwrap();
            check_slots(&mut gpu, layer_roles, &[hot], &slots, &format!("post-reclaim hot ({layer}, {hot})"));
            store.release(&mut gpu).unwrap();
        }
    }
    assert_eq!(store.counts().drive_reads, hot_reads_before, "reclaimed hot experts must not re-read from drive");
    assert_eq!(store.counts().drive_bytes, hot_bytes_before);

    // Surviving cold entries must serve from host with zero drive reads and exact bytes.
    let surviving_reads_before = store.counts().drive_reads;
    for &(layer, cold) in &cold_after {
        let layer_roles = layers[layer].as_ref().unwrap();
        let slots = store.acquire(&mut gpu, layer, &[cold]).unwrap();
        check_slots(&mut gpu, layer_roles, &[cold], &slots, &format!("surviving cold ({layer}, {cold})"));
        store.release(&mut gpu).unwrap();
    }
    assert_eq!(store.counts().drive_reads, surviving_reads_before, "surviving cold entries must hit host tier");

    // Trimmed cold entries must re-read cleanly from drive with exact bytes (counted as cold_drive_reads).
    let trimmed_reads_before = store.counts().drive_reads;
    let trimmed_cold_reads_before = store.counts().cold_drive_reads;
    for &(layer, cold) in &trimmed_cold {
        let layer_roles = layers[layer].as_ref().unwrap();
        let slots = store.acquire(&mut gpu, layer, &[cold]).unwrap();
        check_slots(&mut gpu, layer_roles, &[cold], &slots, &format!("trimmed cold ({layer}, {cold})"));
        store.release(&mut gpu).unwrap();
    }
    assert_eq!(store.counts().drive_reads, trimmed_reads_before + trimmed_cold.len() as u64);
    assert_eq!(store.counts().cold_drive_reads, trimmed_cold_reads_before + trimmed_cold.len() as u64);

    // Restoring lent VRAM expands cold_capacity back to after_lend while preserving cold_capacity_min.
    let mark = gpu.mark(straydog_engine::transfer::Stream::Compute).unwrap();
    store.restore(mark);
    assert_eq!(store.cold_capacity(), after_lend, "restore must re-expand cold_capacity to {after_lend}");
    assert_eq!(store.cold_capacity_min(), before_lend, "cold_capacity_min stays at prefill floor until reset");
    assert_eq!(store.cold_capacity_base(), before_lend);

    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Reclaiming lent VRAM immediately after a cold prefetch (while reads and GPU uploads are still
/// in flight) trims `cold_lru` safely without overwriting live transfers: subsequent reads that
/// reuse the freed host slots verify byte-for-byte against the file.
#[test]
fn reclaim_after_inflight_cold_prefetch_preserves_host_slot_bytes() {
    let layers = roles();
    let end = layers.iter().flatten().flatten().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-cold-prefetch-reclaim-{}", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();

    // Slow verifier on a single reader thread keeps cold prefetch reads in flight when reclaim runs.
    let verifier: Verifier = Arc::new(|_, _, _: &[u8]| {
        std::thread::sleep(std::time::Duration::from_millis(15));
        Ok(())
    });
    // 29 active/layer (58 total hot) + 11 cold/layer (22 total cold).
    // Base 16 VRAM + 80 host -> surplus 38 -> before_lend = 19; lent +48 -> after_lend = 20.
    let layout = Arc::new(
        Layout::new(&[File::open(&path).unwrap()], layers.clone(), Some(verifier)).unwrap()
            .with_experts(EXPERTS)
            .with_active_experts(29),
    );
    let host_slot = (STRIDES.iter().sum::<u64>() + 6 * 4096).next_multiple_of(4096);
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(1)), 16, 80 * host_slot).unwrap();
    store.set_allowed(Arc::new(|_layer, expert| expert < 29), false);

    let before_lend = store.cold_capacity();
    let region_bytes = 46 * (STRIDES.iter().sum::<u64>().next_multiple_of(256));
    let lent = store.lend(gpu.buffer(region_bytes).unwrap()).unwrap();
    assert_eq!(lent, 46);
    let after_lend = store.cold_capacity();
    assert!(after_lend > before_lend);

    // Fill cold_lru up to after_lend (20: layer 0 has 11, layer 2 has 9), leaving (2, 38) and (2, 39) on drive.
    for cold in 29..40usize {
        let slots = store.acquire(&mut gpu, 0, &[cold]).unwrap();
        check_slots(&mut gpu, layers[0].as_ref().unwrap(), &[cold], &slots, &format!("seed cold (0, {cold})"));
        store.release(&mut gpu).unwrap();
    }
    for cold in 29..38usize {
        let slots = store.acquire(&mut gpu, 2, &[cold]).unwrap();
        check_slots(&mut gpu, layers[2].as_ref().unwrap(), &[cold], &slots, &format!("seed cold (2, {cold})"));
        store.release(&mut gpu).unwrap();
    }
    for layer in [0usize, 2] {
        let layer_roles = layers[layer].as_ref().unwrap();
        for hot in 0..29usize {
            let slots = store.acquire(&mut gpu, layer, &[hot]).unwrap();
            check_slots(&mut gpu, layer_roles, &[hot], &slots, &format!("seed hot ({layer}, {hot})"));
            store.release(&mut gpu).unwrap();
        }
    }
    let cold_before = [0usize, 2].into_iter()
        .flat_map(|layer| (29..40usize).map(move |e| (layer, e)))
        .filter(|&(layer, e)| store.in_host(layer, e))
        .count();
    assert_eq!(cold_before, after_lend);

    // Launch speculative cold prefetches (drive reads + H2D upload in flight), then immediately reclaim.
    store.prefetch(&mut gpu, 2, &[38, 39], true).unwrap();
    store.reclaim(&mut gpu, region_bytes).unwrap();
    assert_eq!(store.cold_capacity(), before_lend);

    // Immediately acquire experts that reuse the host slots freed by trim_cold_lru and verify every byte.
    for (layer, expert) in [(2, 38), (2, 39), (0, 29), (0, 30), (0, 0), (2, 0), (2, 28)] {
        let slots = store.acquire(&mut gpu, layer, &[expert]).unwrap();
        check_slots(&mut gpu, layers[layer].as_ref().unwrap(), &[expert], &slots, &format!("after inflight reclaim ({layer}, {expert})"));
        store.release(&mut gpu).unwrap();
    }

    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}

/// Calling [`DeviceExperts::give_back`] on a class with `cold_lru` entries (both while the pinner
/// still holds untaken arenas and after arenas holding `cold_lru` entries are dropped) shrinks
/// `cold_capacity` immediately and preserves exact bytes on subsequent reads.
#[test]
fn give_back_with_cold_lru_updates_cold_capacity_and_preserves_bytes() {
    let layers = roles();
    let single = vec![layers[0].clone()];
    let layer0 = single[0].as_ref().unwrap();
    let end = layer0.iter().map(|role| role.base + role.stride * EXPERTS as u64).max().unwrap();
    let path = std::env::temp_dir().join(format!("straydog-experts-cold-giveback-{}", std::process::id()));
    std::fs::write(&path, (0..end + 333).map(byte).collect::<Vec<u8>>()).unwrap();

    // Small arenas of 8 host slots each -> 4 arenas (32 host slots total).
    let slot_bytes = (STRIDES.iter().sum::<u64>() + 6 * 4096).next_multiple_of(4096);
    straydog_engine::experts::set_arena_limit((8 * slot_bytes) as usize);
    let layout = Arc::new(
        Layout::new(&[File::open(&path).unwrap()], single.clone(), None).unwrap()
            .with_experts(EXPERTS)
            .with_active_experts(24),
    );
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut store = DeviceExperts::new(&mut gpu, layout, Arc::new(Reader::new(4)), 16, 32 * slot_bytes).unwrap();
    store.set_allowed(Arc::new(|_layer, expert| expert < 24), false);

    // Give the pinner a moment to prepare untaken arenas, then give back one untaken arena.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let cap_initial = store.cold_capacity();
    assert!(cap_initial >= 6, "initial cold_capacity should be >= 6, got {cap_initial}");
    let freed_untaken = store.give_back(&mut gpu, 1).unwrap();
    assert!(freed_untaken > 0);
    let cap_after_untaken = store.cold_capacity();
    assert!(
        cap_after_untaken < cap_initial,
        "give_back of untaken pinner arena must shrink cold_capacity immediately ({cap_initial} -> {cap_after_untaken})"
    );

    // Populate cold_lru and all hot experts across the remaining taken arenas.
    for cold in 24..34usize {
        let slots = store.acquire(&mut gpu, 0, &[cold]).unwrap();
        check_slots(&mut gpu, layer0, &[cold], &slots, &format!("give_back cold {cold}"));
        store.release(&mut gpu).unwrap();
    }
    for hot in 0..24usize {
        let slots = store.acquire(&mut gpu, 0, &[hot]).unwrap();
        check_slots(&mut gpu, layer0, &[hot], &slots, &format!("give_back hot {hot}"));
        store.release(&mut gpu).unwrap();
    }
    let cold_before = (24..34usize).filter(|&e| store.in_host(0, e)).count();
    assert!(cold_before > 0, "cold_lru must hold cold entries before arena give_back");

    // Give back all arenas past the first one (including arenas holding cold_lru entries).
    let freed_taken = store.give_back(&mut gpu, u64::MAX).unwrap();
    assert!(freed_taken > 0);
    let cap_final = store.cold_capacity();
    assert!(
        cap_final < cap_after_untaken,
        "dropping host arenas must shrink cold_capacity further ({cap_after_untaken} -> {cap_final})"
    );
    let cold_after = (24..34usize).filter(|&e| store.in_host(0, e)).count();
    assert!(cold_after <= cap_final, "cold_lru must stay within shrunk cap {cap_final}, got {cold_after}");

    // Every hot and cold expert must still read back byte-for-byte intact with one arena left.
    for expert in 0..EXPERTS {
        let slots = store.acquire(&mut gpu, 0, &[expert]).unwrap();
        check_slots(&mut gpu, layer0, &[expert], &slots, &format!("post-give_back expert {expert}"));
        store.release(&mut gpu).unwrap();
    }

    // Restore default arena limit for any subsequent tests on this thread.
    straydog_engine::experts::set_arena_limit(256 << 20);
    store.settle(&mut gpu).unwrap();
    drop(store);
    std::fs::remove_file(path).unwrap();
}
