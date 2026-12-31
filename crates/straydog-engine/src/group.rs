//! Layer placement across the selected GPUs: one engine, one sequence state.
//!
//! Each device owns a contiguous range of decoder layers, executed in sequence. With two
//! GPUs holding the whole model, every layer's routed experts are split between them
//! instead (expert parallelism): both evaluate their half of each layer's routes at once.
//! With their layers in parts (Group::enable_parts, gpu/qwen_parts.hpp), both run every layer but
//! the MTP layer, each its half of the heads and experts.

use crate::gpu::{Backend, Head, Operand, Result, StatePart};
use crate::shape::Shape;
use crate::weights::layer_of;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    Layer,
    Experts,
}

/// Positional state copied out of every device from position `from` (see [`Group::save_positions`]).
pub struct Positions {
    pub from: u64,
    parts: Vec<Vec<StatePart>>,
}

impl Positions {
    /// A saved history's place after the K/V grew to `capacity` positions (see [`Backend::move_history`]).
    pub fn move_history(&mut self, capacity: u64) {
        self.parts.iter_mut().for_each(|parts| Backend::move_history(parts, capacity));
    }

    /// Clone a host-backed positions snapshot (returns `None` if any part owns a VRAM buffer).
    pub fn clone_host(&self) -> Option<Self> {
        let mut parts = Vec::with_capacity(self.parts.len());
        for device in &self.parts {
            let mut cloned = Vec::with_capacity(device.len());
            for part in device {
                cloned.push(part.clone_host()?);
            }
            parts.push(cloned);
        }
        Some(Self { from: self.from, parts })
    }
}

/// The thread that queues the first device's share of a pass beside the caller's queueing of the second's ([`Group::on_both`]), kept from
/// one call to the next: a thread made for each call started its queueing some tens of microseconds after the caller's, and the second
/// device's first sum of the pass waited that long for the first's part. After a job, or a call of [`Queuer::wake`], it looks for the next
/// one for [`Queuer::SPIN`] without sleeping (a pass's calls follow each other within that), then parks.
struct Queuer {
    shared: std::sync::Arc<QueuerShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// A job as the queueing thread takes it: a call on the caller's stack, which the caller keeps until `done`.
struct QueuerJob {
    run: *mut (dyn FnMut() + Send),
}

struct QueuerShared {
    job: std::sync::atomic::AtomicPtr<QueuerJob>,
    done: std::sync::atomic::AtomicBool,
    panicked: std::sync::atomic::AtomicBool,
    parked: std::sync::atomic::AtomicBool,
    closing: std::sync::atomic::AtomicBool,
}

impl Queuer {
    const SPIN: std::time::Duration = std::time::Duration::from_millis(1);

    fn new() -> Result<Queuer> {
        use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
        let shared = std::sync::Arc::new(QueuerShared {
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            closing: AtomicBool::new(false),
        });
        let theirs = shared.clone();
        let thread = std::thread::Builder::new()
            .name("straydog-queue".into())
            .spawn(move || {
                let mut idle = std::time::Instant::now();
                loop {
                    let job = theirs.job.swap(std::ptr::null_mut(), Ordering::AcqRel);
                    if !job.is_null() {
                        // SAFETY: the caller keeps the job and what it borrows until `done` (Queuer::both).
                        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*(*job).run)() }));
                        if ran.is_err() {
                            theirs.panicked.store(true, Ordering::Release);
                        }
                        theirs.done.store(true, Ordering::Release);
                        idle = std::time::Instant::now();
                        continue;
                    }
                    if theirs.closing.load(Ordering::Acquire) {
                        return;
                    }
                    if idle.elapsed() < Queuer::SPIN {
                        std::hint::spin_loop();
                        continue;
                    }
                    theirs.parked.store(true, Ordering::SeqCst);
                    if theirs.job.load(Ordering::SeqCst).is_null() && !theirs.closing.load(Ordering::SeqCst) {
                        std::thread::park();
                    }
                    theirs.parked.store(false, Ordering::SeqCst);
                    idle = std::time::Instant::now();
                }
            })
            .map_err(|error| format!("Straydog could not start its queueing thread: {error}"))?;
        Ok(Queuer { shared, thread: Some(thread) })
    }

    /// The parked thread awake and looking for a job (a pass's first call follows shortly).
    fn wake(&self) {
        if self.shared.parked.load(std::sync::atomic::Ordering::SeqCst) {
            if let Some(thread) = &self.thread {
                thread.thread().unpark();
            }
        }
    }

    /// `first` on the queueing thread while the caller runs `second`; returns once both are done.
    fn both<T>(&self, first: impl FnOnce() -> Result<()> + Send, second: impl FnOnce() -> Result<T>) -> Result<T> {
        use std::sync::atomic::Ordering;
        /// Waits for the job even when the caller's own work unwinds: the job borrows the caller's stack.
        struct Finished<'a>(&'a QueuerShared);
        impl Drop for Finished<'_> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while !self.0.done.load(Ordering::Acquire) {
                    spins = spins.saturating_add(1);
                    if spins < 20_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
                }
            }
        }
        let mut outcome: Option<Result<()>> = None;
        let mut first = Some(first);
        let mut call = || outcome = first.take().map(|first| first());
        let run: &mut (dyn FnMut() + Send) = &mut call;
        // SAFETY: the lifetime is erased for the pointer's type only; `Finished` keeps this frame until the thread is done with it.
        let mut job = QueuerJob { run: unsafe { std::mem::transmute::<&mut (dyn FnMut() + Send), *mut (dyn FnMut() + Send)>(run) } };
        self.shared.done.store(false, Ordering::Release);
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.job.store(&mut job, Ordering::SeqCst);
        self.wake();
        let result = {
            let _finished = Finished(&self.shared);
            second()
        };
        if self.shared.panicked.load(Ordering::Acquire) {
            return Err("a Straydog queueing thread panicked".into());
        }
        outcome.ok_or("a Straydog queueing thread ran no job")??;
        result
    }
}

impl Drop for Queuer {
    fn drop(&mut self) {
        self.shared.closing.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

pub struct Group {
    pub backends: Vec<Backend>,
    /// First layer owned by each device.
    starts: Vec<usize>,
    baseline: Vec<u64>,
    split_mode: SplitMode,
    linked: bool,
    /// Every layer but the MTP layer split across the two devices (see [`Group::enable_parts`]).
    parts: bool,
    /// The MTP layer split as well: a draft step on both devices.
    mtp_parts: bool,
    /// With parts: every routed expert and the whole shared expert on both devices (see [`Group::set_experts_both`]).
    experts_both: bool,
    /// Staging slots beyond the chunks' two buffers, on each device, for the experts of a wide read's layer asked for ahead (see
    /// `crate::model::PRESTAGE_SLOTS`).
    prestage: u64,
    /// The model's sizes: its layers (the MTP layer after them), its experts and their width.
    shape: Shape,
    /// Whether INT8-activation decode projections (`STRAYDOG_Q8 != 0`) are enabled on this group.
    q8_enabled: bool,
    /// The thread beside the caller's in [`Group::on_both`], made at its first call.
    queuer: Option<Queuer>,
}

/// Where a layer tensor goes when the layers are in parts: halves (rows or columns of its heads, of the shared expert's width), or
/// whole on both devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    Halves,
    Both,
}

impl Share {
    /// The share of a layer's tensor `name` (blk.L.suffix).
    pub fn of(name: &str) -> Share {
        const HALVES: [&str; 12] = ["attn_qkv.", "attn_gate.", "ssm_beta.", "ssm_alpha.", "ssm_out.", "ssm_conv1d.", "ssm_dt.", "ssm_a",
                                    "attn_q.", "attn_k.", "attn_v.", "attn_output."];
        let suffix = name.splitn(3, '.').nth(2).unwrap_or("");
        if HALVES.iter().any(|prefix| suffix.starts_with(prefix)) {
            Share::Halves
        } else if suffix.contains("_shexp.weight") && !suffix.starts_with("ffn_gate_inp") {
            // (the shared expert by width: gpu/qwen_parts.hpp, ResidentMoe::half)
            Share::Halves
        } else {
            Share::Both
        }
    }
}

impl Group {
    /// One backend per device, each with its own VRAM budget (`budgets`, in `devices` order), for a model of `shape`.
    pub fn new(devices: &[usize], budgets: &[u64], split_mode: SplitMode, shape: Shape) -> Result<Group> {
        let mut distinct = devices.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        if devices.is_empty() || devices.len() > 4 || distinct.len() != devices.len() {
            return Err("Straydog requires one to four distinct GPU ordinals".into());
        }
        if budgets.len() != devices.len() {
            return Err("Straydog needs one VRAM budget per GPU".into());
        }
        let mut backends = devices.iter().zip(budgets).map(|(&device, &budget)| Backend::new(device, budget)).collect::<Result<Vec<_>>>()?;
        // (each device learns the model's sizes before anything of it is made: its parts, its layers)
        for backend in &mut backends {
            backend.set_shape(shape)?;
        }
        // A decode row's projections take INT8 activations + bitwise-exact lanes-wave INT8 WMMA
        // for 5..=16-vector verify/head GEMVs (STRAYDOG_Q8=0 keeps them F32; STRAYDOG_Q8_WMMA=0 disables WMMA).
        let q8_enabled = std::env::var("STRAYDOG_Q8").map_or(true, |value| value != "0");
        if q8_enabled {
            let wmma = std::env::var("STRAYDOG_Q8_WMMA").map_or(true, |value| value != "0");
            for backend in &backends {
                if wmma {
                    backend.wide_q8_wmma_decode()?;
                } else {
                    backend.wide_q8_decode()?;
                }
            }
        }
        let baseline = backends.iter().map(|backend| backend.memory().map(|(used, _)| used)).collect::<Result<_>>()?;
        // An even split until the weights are balanced.
        let starts = (0..devices.len()).map(|index| (index * shape.layers).div_ceil(devices.len())).collect();
        let mut group = Group { backends, starts, baseline, split_mode, linked: false, parts: false, mtp_parts: false, experts_both: false, prestage: 0, shape, q8_enabled, queuer: None };
        group.assign_roles()?;
        Ok(group)
    }

    /// With two devices, what each plans for: help in a workspace of its own under expert
    /// parallelism (which needs the GEMM options), and the second's kept MTP rows. Qwen4 on one RDNA4 device keeps them too: its
    /// deferred prompt then runs each batch's MTP pairs behind the batch, where they went to the host and back ([`Group::keeps_mtp_rows`]).
    fn assign_roles(&mut self) -> Result<()> {
        if self.backends.len() == 2 {
            let parallel = self.expert_parallel()?;
            for backend in &mut self.backends {
                backend.expert_parallel = parallel;
            }
            self.backends[1].keeps_mtp_rows = true;
        } else if self.backends.len() == 1
            && cfg!(feature = "hip")
            && matches!(self.shape.model, crate::bundle::QWEN4 | crate::bundle::MODEL)
        {
            self.backends[0].keeps_mtp_rows = true;
            self.backends[0].keeps_mtp_rows_alone = true;
        }
        Ok(())
    }

    /// Whether a fully resident model splits every layer's routed experts across the two
    /// GPUs. It needs the grouped FP16 prefill path on both (RDNA4 or CUDA tensor cores).
    pub fn expert_parallel(&self) -> Result<bool> {
        if self.backends.len() != 2 || self.split_mode != SplitMode::Experts {
            return Ok(false);
        }
        for backend in &self.backends {
            if !backend.hybrid_supported()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Split every layer across the two devices (gpu/qwen_parts.hpp): both run each layer, each its half of the heads and
    /// routed experts. Under expert parallelism of two RDNA4 GPUs that write each other's VRAM; before anything is placed.
    pub fn enable_parts(&mut self) -> Result<bool> {
        if !self.expert_parallel()? {
            return Ok(false);
        }
        for part in 0..self.backends.len() {
            if self.backends[part].set_parts(2, part as u64).is_err() {
                // (a build without them: the layers stay whole)
                self.disable_parts()?;
                return Ok(false);
            }
        }
        self.parts = true;
        self.mtp_parts = true;
        for backend in &mut self.backends {
            backend.mtp_parts = true;
        }
        // (each device then keeps a deferred prompt's MTP rows: both run its pairs)
        self.backends[0].keeps_mtp_rows = true;
        Ok(true)
    }

    /// The layers whole again (before anything is placed).
    pub fn disable_parts(&mut self) -> Result<()> {
        for backend in &mut self.backends {
            backend.set_parts(1, 0)?;
            backend.mtp_parts = false;
        }
        self.backends[0].keeps_mtp_rows = false;
        self.parts = false;
        self.mtp_parts = false;
        self.set_experts_both(false);
        Ok(())
    }

    /// Whether the layers are in parts (see [`Group::enable_parts`]).
    pub fn parts(&self) -> bool {
        self.parts
    }

    /// Whether the MTP layer is in parts as well (see [`Group::enable_parts`]).
    pub fn mtp_parts(&self) -> bool {
        self.mtp_parts
    }

    /// The model's sizes.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// With the layers in parts, every routed expert and the whole shared expert on both devices as well as each one's half (before
    /// anything is placed): a prompt batch's experts of each device's own rows run there with no gather before them and no sum of
    /// parts after (the layer's rows plan, gpu/qwen_parts.hpp); every other path reads the halves as before.
    pub fn set_experts_both(&mut self, both: bool) {
        self.experts_both = both && self.parts;
        for backend in &mut self.backends {
            backend.experts_both = self.experts_both;
        }
    }

    /// Whether every routed expert is on both devices (see [`Group::set_experts_both`]).
    pub fn experts_both(&self) -> bool {
        self.experts_both
    }

    /// Whether `key`'s tensor belongs to a layer in parts.
    fn parted(&self, key: &str) -> bool {
        let mtp = self.shape.mtp_layer();
        self.parts && (layer_of(key) < mtp || (self.mtp_parts && layer_of(key) == mtp))
    }

    /// Routed experts [first, first + count) device `index` holds under expert parallelism.
    fn expert_half(index: usize, experts: u64) -> (u64, u64) {
        let half = experts / 2;
        if index == 0 { (0, half) } else { (half, experts - half) }
    }

    /// Split the model's layers into contiguous ranges with the smallest largest weight share; the
    /// last device also holds `tail` (head, MTP layer). Decided before anything is placed.
    pub fn balance_layers(&mut self, layer_bytes: &[u64], tail: u64) -> Result<()> {
        let count = self.backends.len();
        let layers = self.shape.layers;
        if layer_bytes.len() != layers {
            return Err("invalid Straydog layer sizes".into());
        }
        for (backend, baseline) in self.backends.iter().zip(&self.baseline) {
            if backend.memory()?.0 != *baseline {
                return Err("Straydog layers must be balanced before placement".into());
            }
        }
        let mut prefix = vec![0u64];
        for bytes in layer_bytes {
            prefix.push(prefix.last().unwrap() + bytes);
        }
        let budgets = self.backends.iter().map(|backend| backend.memory().map(|(_, budget)| budget.max(1))).collect::<Result<Vec<_>>>()?;
        let mut best: Option<u128> = None;
        let mut starts = self.starts.clone();
        // Every choice of count - 1 split points in lexicographic order; the first minimum of the
        // fullest device (its bytes over its budget) wins.
        #[allow(clippy::too_many_arguments)]
        fn search(first: usize, chosen: &mut Vec<usize>, count: usize, prefix: &[u64], tail: u64, budgets: &[u64],
                  best: &mut Option<u128>, starts: &mut Vec<usize>) {
            let layers = prefix.len() - 1;
            if chosen.len() == count - 1 {
                let bounds: Vec<usize> = std::iter::once(0).chain(chosen.iter().copied()).chain([layers]).collect();
                let mut loads: Vec<u64> = (0..count).map(|i| prefix[bounds[i + 1]] - prefix[bounds[i]]).collect();
                *loads.last_mut().unwrap() += tail;
                let fullest = loads.iter().zip(budgets).map(|(&load, &budget)| ((load as u128) << 64) / budget as u128).max().unwrap();
                if best.is_none_or(|best| fullest < best) {
                    *best = Some(fullest);
                    *starts = std::iter::once(0).chain(chosen.iter().copied()).collect();
                }
                return;
            }
            for split in first..layers - (count - 2 - chosen.len()) {
                chosen.push(split);
                search(split + 1, chosen, count, prefix, tail, budgets, best, starts);
                chosen.pop();
            }
        }
        search(1, &mut Vec::new(), count, &prefix, tail, &budgets, &mut best, &mut starts);
        self.starts = starts;
        Ok(())
    }

    /// The second device's first layer, with two devices.
    pub fn split(&self) -> Option<usize> {
        (self.backends.len() == 2).then(|| self.starts[1])
    }

    /// Move the boundary between two devices' layers; only before anything is placed.
    pub fn set_split(&mut self, first: usize) -> Result<()> {
        if self.backends.len() != 2 || !(1..self.shape.layers).contains(&first) {
            return Err("invalid Straydog layer split".into());
        }
        for (backend, baseline) in self.backends.iter().zip(&self.baseline) {
            if backend.memory()?.0 != *baseline {
                return Err("Straydog layers must be split before placement".into());
            }
        }
        self.starts = vec![0, first];
        Ok(())
    }

    pub fn batch_capacity(&self) -> usize {
        self.backends.iter().map(|backend| backend.batch_capacity).min().unwrap()
    }

    pub fn output_capacity(&self) -> u64 {
        self.backends.iter().map(|backend| backend.output_capacity).min().unwrap()
    }

    pub fn logical_capacity(&self) -> usize {
        self.backends.iter().map(|backend| backend.logical_capacity).min().unwrap()
    }

    /// [`Backend::prompt_scan`] on every device: the same on all, so a pair of parts sum alike.
    pub fn prompt_scan(&self, chunked: bool, hc_fused: bool) -> Result<()> {
        self.backends.iter().try_for_each(|backend| backend.prompt_scan(chunked, hc_fused))
    }

    pub fn phase_report(&self) -> Result<()> {
        self.backends.iter().try_for_each(|backend| backend.phase_report())
    }

    pub fn configure_gemm(&mut self, minimum_batch: u64, half: bool) -> Result<()> {
        self.backends.iter().try_for_each(|backend| backend.configure_gemm(minimum_batch, half))?;
        // (FP16 gives back half of the expanded buffer: nothing has been placed yet, and this is what that looks like now)
        self.baseline = self.backends.iter().map(|backend| backend.memory().map(|memory| memory.0)).collect::<Result<Vec<_>>>()?;
        self.assign_roles()
    }

    /// The device owning a layer's tensors (or a key naming one); the head, embeddings and
    /// the MTP layer go with the last.
    pub fn index(&self, name: &str) -> usize {
        let layer = layer_of(name);
        if layer >= self.shape.layers {
            return self.backends.len() - 1;
        }
        self.starts.iter().rposition(|start| layer >= *start).unwrap()
    }

    pub fn owner(&self, layer: usize) -> usize {
        self.index(&format!("blk.{layer}."))
    }

    fn owner_of_span(&self, begin: usize, end: usize) -> Result<usize> {
        let owner = self.owner(begin);
        if (begin..end).any(|layer| self.owner(layer) != owner) {
            return Err("Straydog decoder span crosses devices".into());
        }
        Ok(owner)
    }

    /// Whether these weights fit each device, beside `reserved` VRAM per device (a
    /// placement's planned state) or by default the decoder workspace.
    pub fn can_pin_model(&self, requirements: &[(String, u64)], reserved: Option<&[u64]>) -> Result<bool> {
        Ok(self.pin_lack_model(requirements, reserved)? == 0)
    }

    pub fn can_pin_model_for(&self, requirements: &[(String, u64)], reserved: Option<&[u64]>, active_experts: Option<u64>) -> Result<bool> {
        Ok(self.pin_lack_model_for(requirements, reserved, active_experts)? == 0)
    }

    /// The VRAM the device shortest of it lacks for [`can_pin_model`](Self::can_pin_model) (zero: the model fits).
    pub fn pin_lack_model(&self, requirements: &[(String, u64)], reserved: Option<&[u64]>) -> Result<u64> {
        self.pin_lack_model_for(requirements, reserved, None)
    }

    /// Like [`pin_lack_model`](Self::pin_lack_model), accounting for compacted routed expert counts (`active_experts`) on
    /// decoder layers `0..shape.layers` so odd counts (e.g. `321` -> `160` + `161`) size each GPU's half accurately.
    pub fn pin_lack_model_for(&self, requirements: &[(String, u64)], reserved: Option<&[u64]>, active_experts: Option<u64>) -> Result<u64> {
        let mut groups = vec![0u64; self.backends.len()];
        let parallel = self.expert_parallel()?;
        for (key, size) in requirements {
            let layer = layer_of(key);
            if parallel && (layer < self.shape.layers || self.parted(key)) && key.ends_with("_exps.weight") {
                let experts = if layer < self.shape.layers {
                    active_experts.unwrap_or(self.shape.experts as u64)
                } else {
                    self.shape.experts as u64
                };
                for (index, group) in groups.iter_mut().enumerate() {
                    // (experts on both devices: every one on each)
                    let (_, count) = Self::expert_half(index, experts);
                    *group += if self.experts_both && self.parted(key) {
                        *size
                    } else if experts > 0 && size % experts == 0 {
                        size / experts * count
                    } else {
                        size.saturating_mul(count).div_ceil(experts.max(1))
                    };
                }
                continue;
            }
            if self.experts_both && self.parted(key) && key.contains("_shexp.weight") && !key.contains("ffn_gate_inp") {
                // (the shared expert's halves and the whole of it on each: three halves' worth)
                groups.iter_mut().for_each(|group| *group += size / 2 + *size);
                continue;
            }
            if self.parted(key) {
                match Share::of(key) {
                    Share::Halves => groups.iter_mut().for_each(|group| *group += size / 2),
                    Share::Both => groups.iter_mut().for_each(|group| *group += size),
                }
                continue;
            }
            groups[self.index(key)] += size;
            if parallel && key == "output.weight" {
                groups[0] += size / 2;   // the lower vocabulary half the first GPU evaluates
            } else if parallel && key == "@head_lora:b" {
                groups[0] += size / 2;   // the lower vocabulary half of B_T on GPU 0
            } else if parallel && key == "@head_lora:at" {
                groups[0] += size;       // A_scaled and scratch t on GPU 0
            }
        }
        let mut lack = 0;
        for (index, (backend, required)) in self.backends.iter().zip(groups).enumerate() {
            lack = lack.max(backend.pin_lack(required, reserved.map(|reserved| reserved[index]))?);
        }
        Ok(lack)
    }

    /// Build a dense `Data::Gather` operand for the sorted subset `ids` of a full routed expert bank (`total_experts`),
    /// merging only strictly adjacent expert IDs (zero skipped holes) so pruned experts are never read or allocated.
    fn gather_kept_bank<'a>(bank: &Operand<'a>, total_experts: u64, ids: &[usize], suffix: &str) -> Result<Operand<'a>> {
        let crate::gpu::Data::Bytes(bytes) = bank.data else {
            return Err(format!("Straydog resident expert bank {} is not raw bytes", bank.key));
        };
        if total_experts == 0 || bytes.len() as u64 % total_experts != 0 || bank.rows % total_experts != 0 {
            return Err(format!("Straydog resident expert bank {} does not divide by {total_experts}", bank.key));
        }
        let per_expert = bytes.len() as u64 / total_experts;
        let rows_per_expert = bank.rows / total_experts;
        let mut pieces = Vec::new();
        let mut at = 0u64;
        let mut i = 0usize;
        while i < ids.len() {
            let start = ids[i];
            if start as u64 >= total_experts {
                return Err(format!("Straydog kept expert {start} out of range 0..{total_experts}"));
            }
            let mut run = 1usize;
            while i + run < ids.len() {
                if ids[i + run] <= ids[i + run - 1] {
                    return Err("Straydog kept expert IDs must be strictly ascending".into());
                }
                if ids[i + run] != start + run {
                    break;
                }
                if (start + run) as u64 >= total_experts {
                    return Err(format!("Straydog kept expert {} out of range 0..{total_experts}", start + run));
                }
                run += 1;
            }
            let src_start = (start as u64 * per_expert) as usize;
            let src_len = (run as u64 * per_expert) as usize;
            pieces.push(crate::gpu::Piece {
                source: &bytes[src_start..src_start + src_len],
                at,
                columns: None,
            });
            at += src_len as u64;
            i += run;
        }
        Ok(Operand {
            key: format!("{}:{suffix}", bank.key),
            data: crate::gpu::Data::Gather(pieces),
            kind: bank.kind,
            rows: rows_per_expert * ids.len() as u64,
            cols: bank.cols,
        })
    }

    /// Pin each layer's expert banks on its owner, or half of them on each GPU. The MTP
    /// layer keeps its experts whole unless it is in parts.
    pub fn register_resident_moe(&mut self, prefix: &str, operands: &[Operand], experts: u64) -> Result<()> {
        self.register_resident_moe_kept(prefix, operands, experts, None)
    }

    /// Like [`register_resident_moe`](Self::register_resident_moe), optionally compacting each routed expert bank to
    /// the strictly ascending `kept_ids` subset (with `kept_ids.len() == experts as usize`, skipping pruned experts).
    pub fn register_resident_moe_kept(&mut self, prefix: &str, operands: &[Operand], experts: u64, kept_ids: Option<&[usize]>) -> Result<()> {
        if let Some(ids) = kept_ids {
            if ids.len() as u64 != experts {
                return Err(format!("Straydog kept_ids length {} does not match experts {experts}", ids.len()));
            }
        }
        let total_experts = self.shape.experts as u64;
        let owner = self.index(prefix);
        if !self.expert_parallel()? || (layer_of(prefix) >= self.shape.layers && !self.parted(prefix)) {
            if let Some(ids) = kept_ids {
                let mut compact: Vec<Operand> = operands[..3]
                    .iter()
                    .map(|bank| Self::gather_kept_bank(bank, total_experts, ids, &format!("keep{experts}")))
                    .collect::<Result<_>>()?;
                compact.extend(operands[3..].iter().cloned());
                return self.backends[owner].register_resident_moe(prefix, &compact, experts, 0, experts, true, false);
            }
            return self.backends[owner].register_resident_moe(prefix, operands, experts, 0, experts, true, false);
        }
        if !self.linked {
            return Err("Straydog expert parallelism needs linked GPUs (reserve_model_state)".into());
        }
        for index in 0..self.backends.len() {
            let (first, count) = Self::expert_half(index, experts);
            if self.experts_both && self.parted(prefix) {
                // (every routed expert's banks on each device, its half the part's plan; half the shared expert's width as below; and the
                // layer's rows plan over the same banks with the whole shared expert)
                let mut every: Vec<Operand> = if let Some(ids) = kept_ids {
                    operands[..3]
                        .iter()
                        .map(|bank| Self::gather_kept_bank(bank, total_experts, ids, &format!("keep{experts}:0+{experts}")))
                        .collect::<Result<_>>()?
                } else {
                    operands[..3].iter().map(|bank| Operand { key: format!("{}:0+{experts}", bank.key), ..bank.clone() }).collect()
                };
                every.extend(operands[3..].iter().cloned());
                self.backends[index].register_resident_moe_both(prefix, &every, experts, (first, count))?;
                self.backends[index].attach_shared_half(prefix, &Self::shared_half(&operands[3..6], index as u64, self.shape.expert_width as u64)?)?;
                self.backends[index].register_moe_rows(prefix, &every, experts)?;
                continue;
            }
            // (parts: each device half the shared expert's width, below; no helper)
            let (shared, helper) = if self.parts { (false, false) } else { (index == owner, index != owner) };
            let mut parts: Vec<Operand> = if let Some(ids) = kept_ids {
                let slice = &ids[first as usize..(first + count) as usize];
                operands[..3]
                    .iter()
                    .map(|bank| Self::gather_kept_bank(bank, total_experts, slice, &format!("keep{experts}:{first}+{count}")))
                    .collect::<Result<_>>()?
            } else {
                operands[..3]
                    .iter()
                    .map(|bank| {
                        let per_expert = match &bank.data {
                            crate::gpu::Data::Bytes(bytes) => bytes.len() as u64 / experts,
                            _ => 0,
                        };
                        let data = match &bank.data {
                            crate::gpu::Data::Bytes(bytes) => crate::gpu::Data::Bytes(
                                &bytes[(first * per_expert) as usize..((first + count) * per_expert) as usize]),
                            other => other.clone(),
                        };
                        Operand { key: format!("{}:{first}+{count}", bank.key), data, kind: bank.kind,
                                  rows: bank.rows * count / experts, cols: bank.cols }
                    })
                    .collect()
            };
            parts.extend(operands[3..].iter().cloned());
            self.backends[index].register_resident_moe(prefix, &parts, experts, first, count, shared, helper)?;
            if self.parts {
                self.backends[index].attach_shared_half(prefix, &Self::shared_half(&operands[3..6], index as u64, self.shape.expert_width as u64)?)?;
            }
        }
        Ok(())
    }

    /// Part `part`'s half of a shared expert's width (gate, up, down): rows [320 part, +320) of gate and up, those columns of
    /// down.
    fn shared_half<'a>(operands: &[Operand<'a>], part: u64, width: u64) -> Result<Vec<Operand<'a>>> {
        let half_width = width / 2;
        let mut half = Vec::with_capacity(3);
        for (role, operand) in operands.iter().enumerate() {
            // (the MTP layer's float matrices quantized as they upload, Model::q8_projection: halves of their own bytes)
            let (bytes, source) = match operand.data {
                crate::gpu::Data::Bytes(bytes) => (bytes, None),
                crate::gpu::Data::Quantize(bytes, kind) => (bytes, Some(kind)),
                _ => return Err("invalid Straydog shared expert".into()),
            };
            let kind = source.unwrap_or(operand.kind);
            let pitch = bytes.len() as u64 / operand.rows;
            let key = format!("{}:half{part}", operand.key);
            if role < 2 {
                if operand.rows != width {
                    return Err("invalid Straydog shared expert".into());
                }
                let rows = &bytes[(half_width * part * pitch) as usize..(half_width * (part + 1) * pitch) as usize];
                let data = source.map_or(crate::gpu::Data::Bytes(rows), |kind| crate::gpu::Data::Quantize(rows, kind));
                half.push(Operand { key, data, kind: operand.kind, rows: half_width, cols: operand.cols });
            } else {
                let width_bytes = crate::formats::matrix_bytes(kind, 1, half_width as usize).ok_or("Straydog shared expert columns do not fill blocks")? as u64;
                if operand.cols != width || pitch != 2 * width_bytes {
                    return Err("invalid Straydog shared expert".into());
                }
                let columns = crate::gpu::Columns { pitch, first: part * width_bytes, width: width_bytes, to_pitch: width_bytes };
                let pieces = vec![crate::gpu::Piece { source: bytes, at: 0, columns: Some(columns) }];
                let data = match source {
                    None => crate::gpu::Data::Gather(pieces),
                    Some(kind) => crate::gpu::Data::QuantizeGather(pieces, kind),
                };
                half.push(Operand { key, data, kind: operand.kind, rows: operand.rows, cols: half_width });
            }
        }
        Ok(half)
    }

    pub fn register_decoder_layer(&mut self, layer: usize, operands: &[Operand], context: u64) -> Result<()> {
        let owner = self.owner(layer);
        self.backends[owner].register_decoder_layer(layer, operands, context)
    }

    /// A layer's part on device `part` (its operands: Model's parts), when the layers are in parts.
    pub fn register_decoder_part(&mut self, layer: usize, part: usize, operands: &[Operand], context: u64) -> Result<()> {
        self.backends[part].register_decoder_layer(layer, operands, context)
    }

    /// Pin a layer part's operands on its device ahead of [`Group::register_decoder_part`].
    pub fn pin_part(&mut self, part: usize, operands: &[Operand]) -> Result<()> {
        self.backends[part].pin(operands)
    }

    /// Pin a decoder layer's operands on its owner ahead of [`Group::register_decoder_layer`].
    pub fn pin_layer(&mut self, layer: usize, operands: &[Operand]) -> Result<()> {
        let owner = self.owner(layer);
        self.backends[owner].pin(operands)
    }

    /// The remaining layers partitioned at the device boundaries.
    pub fn decoder_spans(&self, start: usize) -> Vec<(usize, usize)> {
        let layers = self.shape.layers;
        if self.parts {
            return vec![(start, layers)];
        }
        let mut spans = Vec::new();
        let mut begin = start;
        for layer in start + 1..layers {
            if self.owner(layer) != self.owner(begin) {
                spans.push((begin, layer));
                begin = layer;
            }
        }
        spans.push((begin, layers));
        spans
    }

    /// Whether [begin, end) are layers in parts, run on both devices.
    fn in_parts(&self, begin: usize, end: usize) -> bool {
        let mtp = self.shape.mtp_layer();
        self.parts && begin < end && (end <= mtp || (self.mtp_parts && (begin, end) == (mtp, mtp + 1)))
    }

    /// The two devices of a pair, each as a `&mut` of its own (the Vec split once, so that two threads take one each, with nothing but the
    /// Group's other fields left to the caller).
    pub fn backend_pair(&mut self) -> Result<(&mut Backend, &mut Backend)> {
        if self.backends.len() != 2 {
            return Err("Straydog: the layers are not on two devices".into());
        }
        let (first, second) = self.backends.split_at_mut(1);
        Ok((&mut first[0], &mut second[0]))
    }

    /// `first` on the first device and `second` on the second at once, from two threads: queueing a pass's span takes the host
    /// up to a millisecond a device (graph launch, K/V mirror copies), which the other device's first sum would otherwise
    /// wait (a pass at 20K took ~1 ms longer queued one device after the other). The first's thread is the group's own ([`Queuer`]).
    fn on_both<T: Send>(&mut self, first: impl FnOnce(&mut Backend) -> Result<()> + Send,
                        second: impl FnOnce(&mut Backend) -> Result<T> + Send) -> Result<T> {
        if self.queuer.is_none() {
            self.queuer = Some(Queuer::new()?);
        }
        let (low, high) = self.backends.split_at_mut(1);
        let (low, high) = (&mut low[0], &mut high[0]);
        match &self.queuer {
            Some(queuer) => queuer.both(move || first(low), move || second(high)),
            None => Err("Straydog has no queueing thread".into()),
        }
    }

    pub fn decode_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        if self.in_parts(begin, end) {
            // A verification of the one row, kept.
            let hidden = self.verify_span(begin, end, values, position)?;
            self.verify_commit(begin, end, 1)?;
            return Ok(hidden);
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].decode_span(begin, end, values, position)
    }

    pub fn decode_span_queue(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64) -> Result<()> {
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].decode_span_queue(begin, end, values, position)
    }

    pub fn verify_span(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<Vec<f32>> {
        if self.in_parts(begin, end) {
            // (the first queued while the second waits: each one's sums wait for the other's parts)
            let hidden = self.on_both(|backend| backend.verify_queue(begin, end, values, position),
                                      |backend| backend.verify_span(begin, end, values, position))?;
            crate::gpu::parts_settle(&self.backends[0], &self.backends[1])?;
            return Ok(hidden);
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].verify_span(begin, end, values, position)
    }

    /// [`Group::verify_span`] over the rows the first layer and the PLE layer left in the span's device's workspace (see [`Group::front_chained`]).
    pub fn verify_span_in_place(&mut self, begin: usize, end: usize, steps: usize, position: u64) -> Result<Vec<f32>> {
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].verify_span_in_place(begin, end, steps, position)
    }

    pub fn verify_reserve(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::verify_reserve)
    }

    pub fn verify_commit(&mut self, begin: usize, end: usize, kept: u64) -> Result<()> {
        if self.in_parts(begin, end) {
            return self.backends.iter_mut().try_for_each(|backend| backend.verify_commit(begin, end, kept));
        }
        let owner = self.owner(begin);
        self.backends[owner].verify_commit(begin, end, kept)
    }

    /// Per-GPU VRAM bytes needed by one additional full-context VRAM slot (max across GPUs).
    pub fn one_vram_slot_bytes(&self) -> u64 {
        self.backends.iter().map(Backend::one_vram_slot_bytes).max().unwrap_or(0)
    }

    /// Configure `total_slots` (`>= 2`) independent VRAM slots across all GPUs with atomic rollback on error.
    pub fn configure_vram_slots(&mut self, total_slots: usize) -> Result<()> {
        if total_slots <= 1 {
            return Ok(());
        }
        // Pre-allocate slot 0's DeltaNet snapshots/projections and PLE buffers BEFORE registering slots!
        self.verify_reserve()?;
        for index in self.ple_devices("blk.1.") {
            self.backends[index].ensure_ple_slot0_buffers("blk.1.")?;
        }
        let mut configured = 0usize;
        for backend in &mut self.backends {
            if let Err(err) = backend.configure_vram_slots(total_slots) {
                for prev in &mut self.backends[..configured] {
                    prev.rollback_vram_slots();
                }
                return Err(err);
            }
            configured += 1;
        }
        Ok(())
    }

    /// Exact per-GPU VRAM bytes `verify_reserve()` will allocate for slot 0's DeltaNet layers
    /// (max across GPUs), for measuring post-slot0-fixed free VRAM before sizing `SharedPaged`.
    pub fn slot0_verify_reserve_bytes(&self, drafter: bool) -> u64 {
        (0..self.backends.len())
            .map(|i| {
                let layers = self.owned_layers(i, drafter);
                self.backends[i].slot0_verify_reserve_bytes(&layers)
            })
            .max()
            .unwrap_or(0)
    }

    /// Pre-allocate slot 0 PLE buffers on PLE-owning GPUs before measuring post-slot0-fixed VRAM.
    pub fn ensure_ple_slot0_buffers(&mut self) -> Result<()> {
        for index in self.ple_devices("blk.1.") {
            self.backends[index].ensure_ple_slot0_buffers("blk.1.")?;
        }
        Ok(())
    }

    /// Create the shared 256-token Paged KV pool across all GPUs with atomic rollback on error.
    pub fn create_paged_kv(
        &mut self,
        context: u64,
        drafter: bool,
        total_pages: u32,
        max_slots: u32,
    ) -> Result<()> {
        let mut created = 0usize;
        for index in 0..self.backends.len() {
            let layers = self.owned_layers(index, drafter);
            if let Err(err) = self.backends[index].create_paged_kv(context, &layers, total_pages, max_slots) {
                for prev in &mut self.backends[..created] {
                    let _ = prev.destroy_paged_kv();
                }
                return Err(err);
            }
            created += 1;
        }
        Ok(())
    }

    /// Destroy the shared Paged KV pool on all GPUs.
    pub fn destroy_paged_kv(&mut self) -> Result<()> {
        for backend in &mut self.backends {
            backend.destroy_paged_kv()?;
        }
        Ok(())
    }

    /// Configure `total_slots` (`>= 2`) fixed non-KV VRAM slots sharing the active `PagedKvPool`
    /// across all GPUs with atomic rollback on error.
    pub fn configure_paged_vram_slots(&mut self, total_slots: usize) -> Result<()> {
        if total_slots <= 1 {
            return Ok(());
        }
        self.verify_reserve()?;
        self.ensure_ple_slot0_buffers()?;
        let mut configured = 0usize;
        for backend in &mut self.backends {
            if let Err(err) = backend.configure_paged_vram_slots(total_slots) {
                for prev in &mut self.backends[..configured] {
                    prev.rollback_vram_slots();
                }
                return Err(err);
            }
            configured += 1;
        }
        Ok(())
    }

    /// Apply a `PageTablePatch` across all GPUs with two-phase TP=2 rollback if a peer GPU fails.
    /// Surfaces any peer restore failure in the returned error rather than silently discarding it
    /// (callers also raise sticky `slot_table_dirty` on any error).
    pub fn paged_kv_apply_patch(
        &mut self,
        patch: &crate::paged_kv::PageTablePatch,
        prev_table: &[i32],
    ) -> Result<()> {
        let backends = &mut self.backends;
        apply_patch_with(backends.len(), patch, prev_table, |gpu, slot, first_page, pages| {
            backends[gpu].paged_kv_set_table(slot, first_page, pages)
        })
    }

    /// Execute a [`WritePlan`](crate::paged_kv::WritePlan) (CoW D2D prefix copies followed by
    /// page-table patches) across all GPUs with two-phase rollback on any GPU failure.
    ///
    /// If any CoW D2D copy was submitted before an error occurs (on a peer GPU copy or subsequent
    /// page-table upload), synchronizes every GPU's primary stream (`Backend::stream_synchronize`,
    /// i.e. host-blocking `hipStreamSynchronize` / `cudaStreamSynchronize`) before returning `Err`
    /// so no async kernel is still writing `dst_phys` when the caller rolls back the allocator.
    pub fn paged_kv_apply_write_plan(
        &mut self,
        plan: &crate::paged_kv::WritePlan,
        prev_tables: &[Vec<i32>],
    ) -> Result<()> {
        let n = self.backends.len();
        apply_write_plan_with(
            &mut self.backends,
            n,
            plan,
            prev_tables,
            |backends, gpu, src, dst, prefix| backends[gpu].paged_kv_cow_copy(src, dst, prefix),
            |backends, gpu, slot, first_page, pages| backends[gpu].paged_kv_set_table(slot, first_page, pages),
            |backends, gpu| backends[gpu].stream_synchronize(),
        )
    }

    /// Check the latched Paged KV OOB sentinel across all GPUs (`0` = clean).
    pub fn paged_kv_oob_check(&self) -> Result<u32> {
        let mut flag = 0u32;
        for backend in &self.backends {
            flag |= backend.paged_kv_oob_check()?;
        }
        Ok(flag)
    }

    /// Park an active `SharedPaged` VRAM slot across all GPUs into a caller-owned Host Park slab.
    pub fn paged_kv_park_slot(
        &mut self,
        slot: usize,
        phys_pages: &[i32],
        slab_words: &mut [u32],
    ) -> Result<Vec<crate::gpu::BackendParkedSlotMeta>> {
        let mut metas = Vec::with_capacity(self.backends.len());
        let mut offset = 0usize;
        for backend in &mut self.backends {
            let meta = backend.paged_kv_park_slot(slot, phys_pages, &mut slab_words[offset..])?;
            offset = offset.saturating_add(meta.used_words);
            metas.push(meta);
        }
        Ok(metas)
    }

    /// Restore a Host-Parked `SharedPaged` VRAM slot across all GPUs onto `slot` with `phys_pages`.
    pub fn paged_kv_unpark_slot(
        &mut self,
        slot: usize,
        phys_pages: &[i32],
        metas: &[crate::gpu::BackendParkedSlotMeta],
        slab_words: &mut [u32],
    ) -> Result<()> {
        if metas.len() != self.backends.len() {
            return Err(format!(
                "Straydog Host Park GPU count mismatch (metas {}, backends {})",
                metas.len(),
                self.backends.len()
            ));
        }
        let mut offset = 0usize;
        for (backend, meta) in self.backends.iter_mut().zip(metas.iter()) {
            let end = offset
                .checked_add(meta.used_words)
                .ok_or("Straydog Host Park slab offset overflow")?;
            if end > slab_words.len() {
                return Err("Straydog Host Park slab truncated on restore".into());
            }
            backend.paged_kv_unpark_slot(slot, phys_pages, meta, &mut slab_words[offset..end])?;
            offset = end;
        }
        Ok(())
    }

    /// Whether all GPUs have an active shared Paged KV pool.
    pub fn paged_kv_active(&self) -> bool {
        !self.backends.is_empty() && self.backends.iter().all(|b| b.paged_kv.is_some())
    }

    /// Switch all GPUs to VRAM slot `slot` in O(1), rolling back earlier GPUs on peer error.
    pub fn select_vram_slot(&mut self, slot: usize) -> Result<()> {
        let prev = self.backends.first().map_or(0, |b| b.active_vram_slot);
        let mut switched = 0usize;
        for backend in &mut self.backends {
            if let Err(err) = backend.select_vram_slot(slot) {
                for done in &mut self.backends[..switched] {
                    let _ = done.select_vram_slot(prev);
                }
                return Err(err);
            }
            switched += 1;
        }
        Ok(())
    }

    /// Reset ONLY VRAM slot `slot`'s recurrent states and DFlash2 ring cursors across all GPUs.
    pub fn reset_vram_slot(&mut self, slot: usize) -> Result<()> {
        self.backends.iter_mut().try_for_each(|b| b.reset_vram_slot(slot))
    }

    /// E2 continuous-batched verification span queue across 1 GPU or 2-GPU `parts`.
    pub fn verify_batch_queue(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[crate::gpu::BatchSlot],
        values: Option<&[f32]>,
    ) -> Result<()> {
        if self.in_parts(begin, end) {
            return self.on_both(
                |b| b.verify_batch_queue(begin, end, slots, values),
                |b| b.verify_batch_queue(begin, end, slots, values),
            );
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].verify_batch_queue(begin, end, slots, values)
    }

    /// E2 continuous-batched PLE front over layer 0's workspace.
    pub fn ple_front_batch(
        &mut self,
        prefix: &str,
        slots: &[crate::gpu::BatchSlot],
        embeddings: &[f32],
        operands: &[Operand],
    ) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].ple_front_batch(prefix, 0, slots, embeddings, operands)?;
        }
        Ok(())
    }

    /// E2 offset-aware partial-accept PLE replay for one slot.
    pub fn ple_replay_batch(
        &mut self,
        prefix: &str,
        slot: usize,
        row_off: usize,
        kept_rows: usize,
        embeddings: &[f32],
        operands: &[Operand],
    ) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].ple_replay_batch(prefix, slot, row_off, kept_rows, embeddings, operands)?;
        }
        Ok(())
    }

    /// Commit one slot across `(0..L)` on all GPUs after an E2 batch pass.
    pub fn verify_batch_commit(
        &mut self,
        begin: usize,
        end: usize,
        slot: usize,
        row_off: usize,
        rows_fed: usize,
        kept: usize,
    ) -> Result<()> {
        if self.in_parts(begin, end) {
            return self
                .backends
                .iter_mut()
                .try_for_each(|b| b.verify_batch_commit(begin, end, slot, row_off, rows_fed, kept));
        }
        let owner = self.owner(begin);
        self.backends[owner].verify_batch_commit(begin, end, slot, row_off, rows_fed, kept)
    }

    /// Commit multiple slots across `(0..L)` in one batched DeltaNet replay kernel on all GPUs.
    pub fn verify_batch_commit_many(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[crate::gpu::VerifyCommitSlot],
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        if self.in_parts(begin, end) {
            return self
                .backends
                .iter_mut()
                .try_for_each(|b| b.verify_batch_commit_many(begin, end, slots));
        }
        let owner = self.owner(begin);
        self.backends[owner].verify_batch_commit_many(begin, end, slots)
    }

    /// Abort one slot from the pending E2 batch mask across all GPUs.
    pub fn verify_batch_abort(&mut self, begin: usize, end: usize, slot: usize) -> Result<()> {
        if self.in_parts(begin, end) {
            return self
                .backends
                .iter_mut()
                .try_for_each(|b| b.verify_batch_abort(begin, end, slot));
        }
        let owner = self.owner(begin);
        self.backends[owner].verify_batch_abort(begin, end, slot)
    }

    /// A sequence with images: its decode and verification rows' rope positions, on every device ([`Backend::rope_delta`]).
    pub fn rope_delta(&mut self, delta: u32) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.rope_delta(delta))
    }

    /// A sequence with images: the rope positions of the next prefill spans, on every device ([`Backend::rope_rows`]).
    pub fn rope_rows(&mut self, first: u64, axes: &[u32]) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.rope_rows(first, axes))
    }

    pub fn prefill_layers(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                          output_rows: u64) -> Result<Vec<f32>> {
        if self.in_parts(begin, end) {
            if !(2..=crate::gpu::PREFILL_ROWS_MAX).contains(&steps) {
                return Err("invalid Straydog prefill span of parts".into());
            }
            return crate::gpu::prefill_parts(&self.backends[0], &self.backends[1], begin, end, position, steps, values, output_rows);
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].prefill_layers(begin, end, values, position, steps, output_rows)
    }

    /// Multi-request batched prefill span across 2..=8 VRAM-resident slots (Phase 4C).
    pub fn prefill_layers_multi(
        &mut self,
        begin: usize,
        end: usize,
        slots: &[crate::gpu::PrefillSlot],
        values: Option<&[f32]>,
        output_rows: u64,
    ) -> Result<Vec<f32>> {
        let total_steps: u64 = slots.iter().map(|s| u64::from(s.rows)).sum();
        if self.in_parts(begin, end) {
            if !(2..=crate::gpu::PREFILL_ROWS_MAX).contains(&total_steps) {
                return Err("invalid Straydog multi-slot prefill span of parts".into());
            }
            return crate::gpu::prefill_parts_multi(
                &self.backends[0],
                &self.backends[1],
                begin,
                end,
                slots,
                values,
                output_rows,
            );
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].prefill_layers_multi(begin, end, slots, values, output_rows)
    }

    /// [`Group::prefill_layers`] with every row written into `output` (`steps` rows of the model's width) rather than a new vector
    /// ([`Backend::prefill_layers_into`]); a span of parts goes through [`Group::prefill_layers`] and is copied.
    pub fn prefill_layers_into(&mut self, begin: usize, end: usize, values: Option<&[f32]>, position: u64, steps: u64,
                               output: &mut [f32]) -> Result<()> {
        if self.in_parts(begin, end) {
            let rows = self.prefill_layers(begin, end, values, position, steps, steps)?;
            if rows.len() != output.len() { return Err("invalid Straydog prefill output rows".into()); }
            output.copy_from_slice(&rows);
            return Ok(());
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].prefill_layers_into(begin, end, values, position, steps, output)
    }

    pub fn prefill_embed(&mut self, layer: usize, embeddings: &[f32]) -> Result<()> {
        // (a layer in parts: the first device takes the rows from the host, the second from it, device to device)
        if self.in_parts(layer, layer + 1) && self.backends.len() == 2 {
            self.backends[0].prefill_embed(layer, embeddings)?;
            let steps = (embeddings.len() / self.shape.hidden) as u64;
            return crate::gpu::prefill_embed_peer(&self.backends[0], &self.backends[1], layer, steps);
        }
        if self.in_parts(layer, layer + 1) {
            return self.backends.iter_mut().try_for_each(|backend| backend.prefill_embed(layer, embeddings));
        }
        let owner = self.owner(layer);
        self.backends[owner].prefill_embed(layer, embeddings)
    }

    /// Whether a prompt's rows can wait on another device than the MTP layer's (the first
    /// layer's) while the MTP layer reads them: two devices, the MTP prologue's and the MTP
    /// layer's being the last.
    pub fn mtp_stash(&self) -> bool {
        let mtp = self.owner(self.shape.mtp_layer());
        !self.mtp_parts && mtp == self.backends.len() - 1 && self.owner(0) != mtp
    }

    /// One batch of prompt pairs for the MTP layer, the rows waiting in the first layer's
    /// workspace (see [`Group::mtp_stash`]).
    pub fn mtp_prompt_rows(&mut self, operands: &[Operand], first: usize, count: usize, previous: Option<&[f32]>,
                           embeddings: &[f32], position: u64) -> Result<()> {
        let (mtp, stash) = (self.owner(self.shape.mtp_layer()), self.owner(0));
        if !self.mtp_stash() {
            return Err("Straydog has no device to keep MTP prompt rows on".into());
        }
        let (low, high) = self.backends.split_at_mut(mtp);
        high[0].mtp_prompt_rows(&low[stash], operands, 0, first, count, previous, embeddings, position, self.shape.mtp_layer())
    }

    /// Move prompt rows from the device of layer `from` to the device of layer `to`, GPU to GPU;
    /// false when both layers are on one device (nothing to move).
    pub fn prefill_handoff(&mut self, from: usize, to: usize, steps: u64) -> Result<bool> {
        // (layers in parts leave their rows on both devices: those of the last layer are already where the first's are,
        // the MTP layer's stash)
        let layers = self.shape.layers;
        if self.parts && from < layers && to < layers {
            return Ok(from == layers - 1 && to == 0);
        }
        let (source, target) = (self.owner(from), self.owner(to));
        if source == target {
            return Ok(false);
        }
        crate::gpu::prefill_handoff(&self.backends[source], &self.backends[target], from, to, steps)?;
        Ok(true)
    }

    /// Whether a deferred prompt's MTP pairs stay on the MTP layer's device (see [`Backend::mtp_keep`]).
    pub fn keeps_mtp_rows(&self) -> bool {
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].keeps_mtp_rows && self.owner(self.shape.layers - 1) == mtp && (self.owner(0) != mtp || self.backends.len() == 1)
    }

    pub fn mtp_keep(&mut self, steps: u64, previous: u64, host: Option<&[f32]>) -> Result<()> {
        if self.mtp_parts {
            return self.backends.iter_mut().try_for_each(|backend| backend.mtp_keep(steps, previous, host));
        }
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].mtp_keep(steps, previous, host)
    }

    /// Row `index` of the rows the MTP layer's device keeps (see [`Backend::mtp_keep`]).
    pub fn mtp_kept_row(&mut self, index: u64) -> Result<Vec<f32>> {
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].mtp_kept_row(index)
    }

    pub fn mtp_embed(&mut self, embeddings: &[f32]) -> Result<()> {
        if self.mtp_parts {
            return self.backends.iter_mut().try_for_each(|backend| backend.mtp_embed(embeddings));
        }
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].mtp_embed(embeddings)
    }

    /// [`Group::mtp_embed`] from the token table's rows as the file holds them.
    pub fn mtp_embed_table(&mut self, rows: &crate::weights::TableRows) -> Result<()> {
        if self.mtp_parts {
            return self.backends.iter_mut().try_for_each(|backend| backend.mtp_embed_table(rows));
        }
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].mtp_embed_table(rows)
    }

    /// With the MTP layer in parts, only the prologue: each device leaves the pairs in its part's workspace at `offset`, and
    /// [`Group::mtp_prompt_layer`] runs the layer once over the batch's pairs.
    pub fn mtp_prompt_kept(&mut self, operands: &[Operand], row: u64, offset: u64, count: u64, position: u64)
                           -> Result<()> {
        if self.mtp_parts {
            for backend in &mut self.backends {
                backend.mtp_prompt_kept(operands, row, offset, count, position)?;
            }
            return Ok(());
        }
        let mtp = self.owner(self.shape.mtp_layer());
        self.backends[mtp].mtp_prompt_kept(operands, row, offset, count, position)
    }

    /// The MTP layer in parts over a batch's `count` pairs from `position`, which [`Group::mtp_prompt_kept`]'s prologues left in
    /// the workspaces: the layer reads the prompt in its batches, not in the prologue's pieces of 512 rows.
    pub fn mtp_prompt_layer(&mut self, position: u64, count: u64) -> Result<()> {
        let mtp = self.shape.mtp_layer();
        if count > 1 {
            return self.prefill_layers(mtp, mtp + 1, None, position, count, 0).map(drop);
        }
        self.on_both(|backend| backend.verify_queue_rows(mtp, mtp + 1, None, 1, position),
                     |backend| backend.verify_queue_rows(mtp, mtp + 1, None, 1, position))?;
        crate::gpu::parts_settle(&self.backends[0], &self.backends[1])
    }

    /// Deferred prefill on every device (see [`Backend::prefill_defer`]).
    pub fn prefill_defer(&mut self, on: bool) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.prefill_defer(on))
    }

    /// Settle every device, the first failure winning.
    pub fn prefill_settle(&mut self) -> Result<()> {
        let mut result = Ok(());
        for backend in &mut self.backends {
            let settled = backend.prefill_settle();
            if result.is_ok() {
                result = settled;
            }
        }
        result
    }

    /// The devices running the PLE layer `prefix`: its owner's, or with the layers in parts both (each has the rows).
    fn ple_devices(&self, prefix: &str) -> std::ops::Range<usize> {
        if self.parts { 0..self.backends.len() } else { let owner = self.index(prefix); owner..owner + 1 }
    }

    /// [`Group::prefill_embed`] from the token table's rows as the file holds them ([`crate::weights::TableRows`]).
    pub fn prefill_embed_table(&mut self, layer: usize, rows: &crate::weights::TableRows) -> Result<()> {
        if self.in_parts(layer, layer + 1) && self.backends.len() == 2 {
            self.backends[0].prefill_embed_table(layer, rows)?;
            let steps = (rows.bytes.len() / rows.row_bytes.max(1)) as u64;
            return crate::gpu::prefill_embed_peer(&self.backends[0], &self.backends[1], layer, steps);
        }
        if self.in_parts(layer, layer + 1) {
            return self.backends.iter_mut().try_for_each(|backend| backend.prefill_embed_table(layer, rows));
        }
        let owner = self.owner(layer);
        self.backends[owner].prefill_embed_table(layer, rows)
    }

    /// [`Group::prefill_ple`] from the PLE table's rows as the file holds them.
    pub fn prefill_ple_table(&mut self, prefix: &str, rows: &crate::weights::TableRows, operands: &[Operand]) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].prefill_ple_table(prefix, rows, operands, 1)?;
        }
        Ok(())
    }

    pub fn prefill_ple(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].prefill_ple(prefix, embeddings, operands, 1)?;
        }
        Ok(())
    }

    pub fn prefill_ple_multi(
        &mut self,
        prefix: &str,
        slots: &[crate::gpu::PrefillSlot],
        embeddings: &[f32],
        operands: &[Operand],
    ) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].prefill_ple_multi(prefix, slots, embeddings, operands, 1)?;
        }
        Ok(())
    }

    pub fn ple(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand]) -> Result<Vec<f32>> {
        let mut output = Vec::new();
        for index in self.ple_devices(prefix) {
            output = self.backends[index].ple(prefix, values, embeddings, operands)?;
        }
        Ok(output)
    }

    pub fn ple_rows(&mut self, prefix: &str, values: &[f32], embeddings: &[f32], operands: &[Operand])
                    -> Result<Vec<f32>> {
        let mut output = Vec::new();
        for index in self.ple_devices(prefix) {
            output = self.backends[index].ple_rows(prefix, values, embeddings, operands)?;
        }
        Ok(output)
    }

    /// Whether a verification's first layer and the PLE layer after it can run in sequence on the device with no wait
    /// between them: the same device owns both (or, the layers in parts, both run both).
    pub fn front_chained(&self) -> bool {
        self.parts || self.owner(0) == self.index("blk.1.")
    }

    /// The first layer of a verification queued on its owner, nothing waited for (see [`Group::ple_front`]).
    pub fn verify_queue(&mut self, begin: usize, end: usize, values: &[f32], position: u64) -> Result<()> {
        if self.in_parts(begin, end) {
            return self.on_both(|backend| backend.verify_queue(begin, end, values, position),
                                |backend| backend.verify_queue(begin, end, values, position));
        }
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].verify_queue(begin, end, values, position)
    }

    /// The PLE layer over the rows [`Group::verify_queue`] left on its device: the first layer's rows and the PLE layer's.
    pub fn ple_front(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<(Vec<f32>, Vec<f32>)> {
        let devices = self.ple_devices(prefix);
        for index in devices.start..devices.end - 1 {
            self.backends[index].ple_front_queue(prefix, 0, embeddings, operands)?;
        }
        self.backends[devices.end - 1].ple_front(prefix, 0, embeddings, operands)
    }

    /// [`Group::ple_front`] queued, nothing read back: the next span continues from its device's workspace.
    pub fn ple_front_queue(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].ple_front_queue(prefix, 0, embeddings, operands)?;
        }
        Ok(())
    }

    /// Plain-decode PLE queued in-place over layer 0's workspace (no snapshot, no wait).
    pub fn ple_decode_queue(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].ple_decode_queue(prefix, 0, embeddings, operands)?;
        }
        Ok(())
    }

    /// Whether a verification's spans and head can follow each other on the devices with no wait on the host: the
    /// first layer and the PLE layer on one device, the last layer on the head's.
    pub fn chains_verification(&self) -> bool {
        self.front_chained() && (self.parts || self.owner(self.shape.layers - 1) == self.backends.len() - 1)
    }

    /// Span [begin, end) of a chained verification, queued over the rows the span before it (ending at `after`) left: moved
    /// GPU to GPU first when that span ran on another device.
    pub fn verify_chain(&mut self, after: usize, begin: usize, end: usize, steps: usize, position: u64) -> Result<()> {
        if self.in_parts(begin, end) {
            return self.on_both(|backend| backend.verify_queue_rows(begin, end, None, steps, position),
                                |backend| backend.verify_queue_rows(begin, end, None, steps, position));
        }
        self.prefill_handoff(after - 1, begin, steps as u64)?;
        let owner = self.owner_of_span(begin, end)?;
        self.backends[owner].verify_queue_rows(begin, end, None, steps, position)
    }

    /// The head over the rows a chained verification's last span left in layer `layer`'s workspace, those rows handed back
    /// with the head's in its one wait.
    #[allow(clippy::too_many_arguments)]
    pub fn output_head_chained(&mut self, operands: &[Operand], layer: usize, steps: usize, logits: bool, top: usize,
                               confidence: bool, inv_temp: Option<f32>) -> Result<(Head, Vec<f32>)> {
        let last = self.backends.len() - 1;
        if self.owner(layer) != last && !self.parts {
            return Err("Straydog chained head is not on the last layer's device".into());
        }
        let lower = self.pin_head(&operands[3])?;
        // (the layers in parts, the head split: the head's HyperConnection on the first GPU as well, whose half of the head then mixes the
        // rows it holds itself instead of waiting for the second's to come over the link -- the same weights on the same rows)
        let peer_hc = match lower {
            Some(_) if self.parts => {
                let mut pointers = [std::ptr::null_mut(); 3];
                let mut same = true;
                for (i, operand) in operands[..3].iter().enumerate() {
                    self.backends[0].pin(std::slice::from_ref(operand))?;
                    let (first, second) = (self.backends[0].prepare(operand)?, self.backends[last].prepare(operand)?);
                    pointers[i] = first.pointer;
                    same &= first.kind == second.kind;
                }
                same.then_some(pointers)
            }
            _ => None,
        };
        let head = self.backends[last].output_head_rows(operands, crate::gpu::Rows::Layer(layer), steps, logits, top, confidence, lower, peer_hc, inv_temp)?;
        // (the next pass's drafting step is queued on both shortly)
        if let Some(queuer) = &self.queuer {
            queuer.wake();
        }
        if self.parts && lower.is_none() {
            // (the head waited for both devices: a wait for a part that gave up voids the pass; a head split between them has read
            // that with its own counters)
            crate::gpu::parts_settle(&self.backends[0], &self.backends[1])?;
        }
        Ok(head)
    }

    /// [`Group::output_head_chained`] with the head's rows read on the last device alone (as [`Group::output_head_alone`]).
    #[allow(clippy::too_many_arguments)]
    pub fn output_head_chained_alone(&mut self, operands: &[Operand], layer: usize, steps: usize, logits: bool, top: usize,
                                     confidence: bool, inv_temp: Option<f32>) -> Result<(Head, Vec<f32>)> {
        let last = self.backends.len() - 1;
        if self.owner(layer) != last {
            return Err("Straydog chained head is not on the last layer's device".into());
        }
        self.backends[last].pin(std::slice::from_ref(&operands[3]))?;
        self.backends[last].output_head_rows(operands, crate::gpu::Rows::Layer(layer), steps, logits, top, confidence, None, None, inv_temp)
    }

    /// The PLE layer replayed over the first rows [`Group::ple_front`] kept, after a partial acceptance (queued).
    pub fn ple_replay(&mut self, prefix: &str, embeddings: &[f32], operands: &[Operand]) -> Result<()> {
        for index in self.ple_devices(prefix) {
            self.backends[index].ple_replay(prefix, embeddings, operands)?;
        }
        Ok(())
    }

    pub fn copy_state(&mut self, target: &str, source: &str, owner: &str) -> Result<()> {
        for index in self.ple_devices(owner) {
            self.backends[index].copy_state(target, source)?;
        }
        Ok(())
    }

    pub fn hyperconnection(&mut self, prefix: &str, values: &[f32], norm: Operand, matrices: &[Operand])
                           -> Result<Vec<f32>> {
        let owner = self.index(prefix);
        self.backends[owner].hyperconnection(prefix, values, norm, matrices)
    }

    /// [`Backend::decode_head`] on the last device, where the head's mix and matrix live; false (nothing run) where they are
    /// not on one device.
    pub fn decode_head(&mut self, operands: &[Operand], values: &[f32], logits: &mut Vec<f32>) -> Result<bool> {
        let last = self.backends.len() - 1;
        if operands.len() != 4 || self.index("output_hc") != last || self.index(&operands[3].key) != last {
            return Ok(false);
        }
        self.backends[last].decode_head(operands, values, logits).map(|()| true)
    }

    /// Projections on the devices owning their weights, in the callers' order.
    pub fn project_many(&mut self, requests: &[(Operand, &[f32])]) -> Result<Vec<Vec<f32>>> {
        let mut results: Vec<Option<Vec<f32>>> = vec![None; requests.len()];
        for device in 0..self.backends.len() {
            let members: Vec<usize> = (0..requests.len()).filter(|i| self.index(&requests[*i].0.key) == device).collect();
            if members.is_empty() {
                continue;
            }
            let batch: Vec<(Operand, &[f32])> = members.iter().map(|i| requests[*i].clone()).collect();
            for (position, output) in members.into_iter().zip(self.backends[device].project_many(&batch)?) {
                results[position] = Some(output);
            }
        }
        Ok(results.into_iter().map(Option::unwrap).collect())
    }

    /// The vocabulary head and its mixing on the last GPU. In the two-GPU mode the first GPU
    /// evaluates the lower half of the vocabulary rows from its own copy at the same time.
    pub fn output_head(&mut self, operands: &[Operand], values: &[f32], logits: bool, top: usize, confidence: bool,
                       inv_temp: Option<f32>) -> Result<Head> {
        let last = self.backends.len() - 1;
        let lower = self.pin_head(&operands[3])?;
        self.backends[last].output_head(operands, values, logits, top, confidence, lower, inv_temp)
    }

    /// Every device's expert slots held as they are (no swaps at the end of a span), or let swap (pipelined verification, whose passes are run
    /// ahead only while the gate is open).
    pub fn hold_slots(&mut self, held: bool) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.hold_slots(held))
    }

    /// [`Group::output_head`] on the last GPU alone (its whole vocabulary, nothing on the first: pipelined verification, whose first device is
    /// busy with the next pass).
    pub fn output_head_alone(&mut self, operands: &[Operand], values: &[f32], logits: bool, top: usize, confidence: bool,
                             inv_temp: Option<f32>) -> Result<Head> {
        let last = self.backends.len() - 1;
        self.backends[last].pin(std::slice::from_ref(&operands[3]))?;
        self.backends[last].output_head(operands, values, logits, top, confidence, None, inv_temp)
    }

    /// Pin the vocabulary head on the last GPU and, in the two-GPU mode, its lower half of the
    /// rows on the first; that half's row count and copy.
    pub fn pin_head(&mut self, head: &Operand) -> Result<Option<(u64, *mut std::ffi::c_void)>> {
        let last = self.backends.len() - 1;
        self.backends[last].pin(std::slice::from_ref(head))?;
        if !(self.expert_parallel()? && self.linked) {
            return Ok(None);
        }
        let split = head.rows / 2;
        let crate::gpu::Data::Bytes(bytes) = &head.data else { return Err("invalid Straydog output head".into()) };
        let per_row = bytes.len() as u64 / head.rows;
        let lower = Operand::bytes(format!("{}:rows0", head.key), &bytes[..(split * per_row) as usize], head.kind,
                                   split, head.cols);
        self.backends[0].pin(std::slice::from_ref(&lower))?;
        Ok(Some((split, self.backends[0].prepare(&lower)?.pointer)))
    }

    /// Upload merged output-head LoRA factors to the head-owning GPU (full `B_T`) and, when two-GPU
    /// split head is active, the lower half `B_T[:, 0..split)` to GPU 0. Middle GPUs in 3..=4-GPU
    /// groups allocate zero LoRA bytes.
    pub fn attach_head_lora(&mut self, lora: &crate::head_lora::HeadLora, vocab: u64) -> Result<()> {
        if vocab as usize != lora.vocab {
            return Err(format!("head LoRA vocabulary {} does not match head rows {vocab}", lora.vocab));
        }
        let last = self.backends.len() - 1;
        let full_b = lora.b_slice_bytes(lora.vocab)?;
        self.backends[last].set_head_lora(
            &lora.a_scaled,
            &full_b,
            lora.b_t.is_f16(),
            lora.rank,
            lora.hidden,
            lora.vocab,
            lora.vocab,
        )?;
        if self.backends.len() >= 2 && self.expert_parallel()? && self.linked {
            let split = (vocab / 2) as usize;
            let low_b = lora.b_slice_bytes(split)?;
            self.backends[0].set_head_lora(
                &lora.a_scaled,
                &low_b,
                lora.b_t.is_f16(),
                lora.rank,
                lora.hidden,
                lora.vocab,
                split,
            )?;
        }
        Ok(())
    }

    /// In-place 16-row SoA repack of `Q8_0` (kind 8) and `Q6_K` (kind 14, Marlin-K16) vocabulary heads
    /// (`head_key` on the last GPU and, in two-GPU split mode, `{head_key}:rows0` on GPU 0) on both RDNA4 and CUDA.
    pub fn repack_head_q8_soa(&mut self, head_key: &str, head_kind: u32) -> Result<()> {
        if !self.q8_enabled || !matches!(head_kind, 8 | 14) {
            return Ok(());
        }
        let repack_key = |backend: &mut Backend, key: &str| -> Result<Option<bool>> {
            if head_kind == 8 {
                backend.repack_q8_soa_key(key)
            } else {
                backend.repack_kquant_soa_key(key)
            }
        };
        let label = if head_kind == 8 { "Q8_0 SoA" } else { "Q6_K Marlin-K16 SoA" };
        let k16_disabled = head_kind != 8 && std::env::var("STRAYDOG_DENSE_K16").as_deref() == Ok("0");
        let last = self.backends.len() - 1;
        let repacked_main = repack_key(&mut self.backends[last], head_key)?;
        if !matches!(repacked_main, Some(true))
            && !k16_disabled
            && (cfg!(feature = "cuda") || self.backends[last].hybrid_supported().unwrap_or(false))
        {
            eprintln!("Straydog warning: {head_key} {label} repack was not applied ({repacked_main:?}) on GPU {last}");
        }
        if self.backends.len() >= 2 && self.expert_parallel()? && self.linked {
            let low_key = format!("{head_key}:rows0");
            let repacked_low = repack_key(&mut self.backends[0], &low_key)?;
            if !matches!(repacked_low, Some(true))
                && !k16_disabled
                && (cfg!(feature = "cuda") || self.backends[0].hybrid_supported().unwrap_or(false))
            {
                eprintln!("Straydog warning: {low_key} {label} repack was not applied ({repacked_low:?}) on GPU 0");
            }
        }
        Ok(())
    }

    /// The MTP layer's K/V and indexer gone with a dropped drafter (see [`Backend::drop_mtp_layer_state`]).
    pub fn drop_mtp_layer_state(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::drop_mtp_layer_state)
    }

    /// Each device's host K/V planned for `capacity` positions (see [`Backend::start_kv`]).
    pub fn start_kv(&mut self, capacity: u64) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.start_kv(capacity))
    }

    /// Each device's host K/V grown to `capacity` positions, `valid` kept (see [`Backend::grow_kv`]).
    /// A long prompt's batch size is limited by the device with the least room after lending
    /// its expert slots. If one device cannot lend them, put back every device's slots.
    pub fn begin_long_prefill(&mut self, batch: u64) -> Result<Option<u64>> {
        let mut rows: Option<u64> = None;
        let keep_cache = self.backends.len() > 1;
        // Borrowing can grow a batch only as far as 4096 rows. Leave devices alone if the
        // request already uses that many (or more), regardless of their current workspace sizes.
        if batch >= crate::gpu::LONG_PREFILL_ROWS {
            return Ok(None);
        }
        for index in 0..self.backends.len() {
            match self.backends[index].begin_long_prefill(keep_cache) {
                Ok(capacity) => rows = Some(rows.map_or(capacity, |rows| rows.min(capacity))),
                Err(error) => {
                    if let Err(restore) = self.end_long_prefill() {
                        return Err(format!("{error}; restoring expert slots failed: {restore}"));
                    }
                    return Err(error);
                }
            }
        }
        if keep_cache && rows.is_some_and(|rows| rows <= batch) {
            self.end_long_prefill()?;
            return Ok(None);
        }
        Ok(rows)
    }

    pub fn ensure_slots(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::ensure_slots)
    }

    /// Stage-one layer ordering is single-device only.
    pub fn lend_prefill_head(&mut self) -> Result<()> {
        if self.backends.len() != 1 || self.parts { return Err("layer prefill requires one device".into()); }
        self.backends[0].lend_prefill_head()
    }

    /// The rows [`Group::begin_layer_prefill`] would take for a bank pool of `bytes` once the head is lent (0: it would refuse).
    pub fn layer_prefill_rows(&self, bytes: u64, staging: bool) -> Result<u64> {
        if self.backends.len() != 1 || self.parts { return Ok(0); }
        self.backends[0].layer_prefill_rows(bytes, staging)
    }

    pub fn begin_layer_prefill(&mut self, bytes: u64, staging: bool, rows: u64, ring: bool, held: bool, most: u64) -> Result<Option<u64>> {
        if self.backends.len() != 1 || self.parts { return Ok(None); }
        self.backends[0].begin_layer_prefill(bytes, staging, rows, ring, held, most)
    }

    pub fn load_layer_bank(&mut self, layer: usize, ahead: bool) -> Result<()> { self.backends[0].load_layer_bank(layer, ahead) }
    pub(crate) fn load_layer_bank_from(&mut self, layer: usize, sources: [&[u8]; 3], ahead: bool) -> Result<()> {
        self.backends[0].load_layer_bank_from(layer, sources, ahead)
    }
    pub fn commit_layer_bank(&mut self, layer: usize) -> Result<()> { self.backends[0].commit_layer_bank(layer) }
    pub fn layer_bank_halves(&self, layer: usize) -> Result<bool> { self.backends[0].layer_bank_halves(layer) }
    pub fn layer_bank_ahead_ready(&self) -> Result<bool> { self.backends[0].layer_bank_ahead_ready() }
    pub fn layer_bank_half_free(&self) -> Result<bool> { self.backends[0].layer_bank_half_free() }
    pub fn bank_load_times(&self) -> Result<[u64; 4]> { self.backends[0].bank_load_times() }
    pub fn clear_layer_bank(&mut self) -> Result<()> { self.backends[0].clear_layer_bank() }
    pub fn finish_layer_prefill(&mut self) -> Result<()> { self.backends[0].finish_layer_prefill() }
    pub fn prefill_rows(&mut self, layer: usize, rows: &[f32]) -> Result<()> { self.backends[0].prefill_rows(layer, rows) }
    pub fn prefill_row_transfers(&self) -> Result<[u64; 4]> { self.backends[0].prefill_row_transfers() }
    pub fn hold_layer_rows(&mut self, rows: u64) -> Result<Option<String>> { self.backends[0].hold_layer_rows(rows) }
    pub fn put_layer_rows(&mut self, first: u64, rows: &[f32]) -> Result<()> { self.backends[0].put_layer_rows(first, rows) }
    pub fn get_layer_rows(&mut self, first: u64, rows: &mut [f32]) -> Result<()> { self.backends[0].get_layer_rows(first, rows) }
    pub fn prefill_rows_held(&mut self, layer: usize, first: u64, steps: u64) -> Result<()> { self.backends[0].prefill_rows_held(layer, first, steps) }
    pub fn prefill_span_held(&mut self, layer: usize, first: u64, position: u64, steps: u64) -> Result<()> {
        self.backends[0].prefill_span_held(layer, first, position, steps)
    }
    /// A pass's hidden rows on the host, moving to and from a ring in VRAM beside the compute ([`Backend::overlap_layer_rows`]).
    pub fn overlap_layer_rows(&mut self, host: &mut [f32], batch: u64, locked: bool) -> Result<crate::gpu::RowsOverlapBegin> {
        self.backends[0].overlap_layer_rows(host, batch, locked)
    }
    pub fn rows_overlap_up(&mut self, chunk: u64, row: u64, steps: u64) -> Result<()> { self.backends[0].rows_overlap_up(chunk, row, steps) }
    pub fn rows_overlap_load(&mut self, layer: usize, chunk: u64, steps: u64) -> Result<()> { self.backends[0].rows_overlap_load(layer, chunk, steps) }
    pub fn rows_overlap_span(&mut self, layer: usize, chunk: u64, row: u64, position: u64, steps: u64) -> Result<()> {
        self.backends[0].rows_overlap_span(layer, chunk, row, position, steps)
    }
    pub fn rows_overlap_wait(&mut self) -> Result<()> { self.backends[0].rows_overlap_wait() }
    pub fn rows_overlap_times(&self) -> Result<[u64; 2]> { self.backends[0].rows_overlap_times() }

    pub fn end_long_prefill(&mut self) -> Result<()> {
        if self.backends.len() == 2 {
            return self.on_both(Backend::end_long_prefill, Backend::end_long_prefill);
        }
        let mut failure = None;
        for backend in &mut self.backends {
            if let Err(error) = backend.end_long_prefill() {
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }

    /// [`Group::end_long_prefill`] with the slot pools back empty, for [`Group::refresh_ahead`] to fill ([`Backend::end_long_prefill_empty`]).
    pub fn end_long_prefill_empty(&mut self) -> Result<()> {
        if self.backends.len() == 2 {
            return self.on_both(Backend::end_long_prefill_empty, Backend::end_long_prefill_empty);
        }
        let mut failure = None;
        for backend in &mut self.backends {
            if let Err(error) = backend.end_long_prefill_empty() {
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }

    pub fn grow_kv(&mut self, capacity: u64, valid: u64) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.grow_kv(capacity, valid))
    }

    pub fn migrate_kv_to_host(&mut self, capacity: u64, valid: u64, context: u64) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.migrate_kv_to_host(capacity, valid, context))
    }

    /// Sum each device's cumulative counters for retained expert-cache growth.
    pub fn kv_cache_retain_stats(&self) -> Result<[u64; 16]> {
        let mut total = [0u64; 16];
        for backend in &self.backends {
            for (sum, value) in total.iter_mut().zip(backend.kv_cache_retain_stats()?) {
                *sum = sum.saturating_add(value);
            }
        }
        Ok(total)
    }

    /// Each device's K/V stage grown into the VRAM its placement left (see [`Backend::grow_kv_stage`]).
    pub fn grow_kv_stages(&mut self, context: u64) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.grow_kv_stage(context))
    }

    /// Allocate mapped weights instead of uploading them (see [`Backend::defer_uploads`]).
    pub fn defer_uploads(&mut self) {
        self.backends.iter_mut().for_each(Backend::defer_uploads);
    }

    /// Each device's uploads allocated since [`Group::defer_uploads`].
    pub fn take_pending(&mut self) -> Vec<Vec<crate::gpu::Pending>> {
        self.backends.iter_mut().map(Backend::take_pending).collect()
    }

    /// Fix the resident banks' layouts once every backend's verified uploads have completed.
    pub fn experts_finalize(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::experts_finalize)
    }

    pub fn mtp_prologue(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        let last = self.backends.len() - 1;
        self.backends[last].mtp_prologue(operands, embeddings, hidden)
    }

    /// The MTP layer's prologue and then the layer on its rows in one call, the rows staying on the device, where the layer is whole on the
    /// prologue's device ([`Backend::mtp_prologue_span`]); elsewhere nothing is done (false) and the caller takes the two steps.
    pub fn mtp_prologue_span(&mut self, operands: &[Operand], embeddings: &[f32], hidden: &[f32], position: u64) -> Result<bool> {
        let (last, mtp) = (self.backends.len() - 1, self.shape.mtp_layer());
        if self.in_parts(mtp, mtp + 1) || self.owner_of_span(mtp, mtp + 1)? != last {
            return Ok(false);
        }
        self.backends[last].mtp_prologue_span(operands, embeddings, hidden, mtp, position).map(|()| true)
    }

    /// One drafting step on the MTP layer's device, or on both when it is in parts (see [`Backend::draft_step`],
    /// [`Backend::draft_queue`]): the prologue's four operands, then the head's four when a token is wanted. The head's lower
    /// half of the vocabulary runs on the first GPU, as in [`Group::output_head`].
    pub fn draft_step(&mut self, operands: &[Operand], position: u64, embeddings: &[f32], hidden: Option<&[f32]>, previous: u64, top: usize)
                      -> Result<Option<crate::gpu::Draft>> {
        let (last, mtp, width) = (self.backends.len() - 1, self.shape.mtp_layer(), self.shape.hc_width());
        let lower = if operands.len() == 8 { self.pin_head(&operands[7])? } else { None };
        if self.mtp_parts {
            // The layer's parts queued on both, then the head on the second's rows.
            let prologue = &operands[..4];
            self.on_both(|backend| backend.draft_queue(prologue, mtp, position, embeddings, hidden, previous),
                         |backend| backend.draft_queue(prologue, mtp, position, embeddings, hidden, previous))?;
            if operands.len() == 8 {
                let steps = hidden.map_or(1, |hidden| hidden.len() / width) as u64;
                // (the head's HyperConnection on the first GPU as well: its half of the head mixes the rows it holds itself)
                let peer_hc = match lower {
                    Some(_) => {
                        let mut pointers = [std::ptr::null_mut(); 3];
                        let mut same = true;
                        for (i, operand) in operands[4..7].iter().enumerate() {
                            self.backends[0].pin(std::slice::from_ref(operand))?;
                            let (first, second) = (self.backends[0].prepare(operand)?, self.backends[last].prepare(operand)?);
                            pointers[i] = first.pointer;
                            same &= first.kind == second.kind;
                        }
                        same.then_some(pointers)
                    }
                    None => None,
                };
                return self.backends[last].draft_head(&operands[4..], mtp, steps - 1, lower, top, peer_hc).map(Some);
            }
            crate::gpu::parts_settle(&self.backends[0], &self.backends[1])?;
            return Ok(None);
        }
        self.backends[last].draft_step(operands, mtp, position, embeddings, hidden, previous, lower, top)
    }

    /// A draft's vocabulary on the MTP layer's device when the head is split across the GPUs (see
    /// [`Backend::draft_vocabulary`]); false (nothing done) when it is not.
    pub fn draft_vocabulary(&mut self, head: &Operand, rows: u64, tokens: &[u32], reset: bool) -> Result<bool> {
        // (Qwen4 alone on one device: its MTP drafts read the head's first rows and the noted/seeded tokens' on that device,
        // where they otherwise read all 248,320 rows, 417 MB of Q6_K.)
        if self.backends.len() == 1 && self.shape.model == crate::bundle::QWEN4 {
            if cfg!(feature = "hip") {
                if reset && tokens.is_empty() {
                    self.backends[0].pipeline_setup(false, false, true)?;
                }
                self.backends[0].draft_vocabulary(head, rows, tokens, reset)?;
                return Ok(true);
            }
            if cfg!(feature = "cuda") {
                self.backends[0].draft_vocabulary(head, rows, tokens, reset)?;
                return Ok(true);
            }
        }
        if !(self.expert_parallel()? && self.linked) {
            return Ok(false);
        }
        let last = self.backends.len() - 1;
        self.backends[last].draft_vocabulary(head, rows, tokens, reset)?;
        Ok(true)
    }

    /// Enable single-device reduced draft vocabulary reading while preserving `frozen` slot status.
    pub fn enable_single_draft_vocab(&mut self, frozen: bool) -> Result<()> {
        if self.backends.len() == 1 {
            self.backends[0].pipeline_setup(false, frozen, true)?;
        }
        Ok(())
    }

    /// Whether [`Group::draft_vocabulary`] or [`Group::draft_vocabulary_dflash2`] is active on this placement.
    pub(crate) fn supports_draft_vocabulary(&self, dflash2: bool) -> Result<bool> {
        if dflash2 {
            return Ok(true);
        }
        if self.backends.len() == 1 && self.shape.model == crate::bundle::QWEN4 {
            return Ok(cfg!(feature = "hip") || cfg!(feature = "cuda"));
        }
        Ok(self.expert_parallel()? && self.linked)
    }

    /// Enable or update a draft's reduced vocabulary on the head device (works on both single-GPU
    /// and 2-GPU split-head placements; used by DFlash2's shared `lm_head`).
    pub fn draft_vocabulary_dflash2(&mut self, head: &Operand, rows: u64, tokens: &[u32], reset: bool) -> Result<bool> {
        let last = self.backends.len() - 1;
        self.backends[last].draft_vocabulary(head, rows, tokens, reset)?;
        Ok(true)
    }

    /// Bitmask over the drafter's 5 DFlash2 target tap layers (Qwen3.8's `[5, 15, 25, 35, 45]`, Qwen4's `[19, 23, 27, 31, 35]`)
    /// owned by device `index`.
    fn dflash2_slot_mask(&self, index: usize) -> u32 {
        if self.parts || self.backends.len() == 1 {
            return 0x1f;
        }
        let drafter = crate::dflash2::for_model(self.shape.model);
        let layers = drafter.map_or(crate::dflash2::TARGET_LAYERS, |drafter| drafter.target_layers);
        // (a feature that is the next layer's attention input is written where that layer runs)
        let next = usize::from(drafter.is_some_and(|drafter| drafter.next_input));
        let mut mask = 0u32;
        for (slot, &layer) in layers.iter().enumerate() {
            if self.owner(layer + next) == index {
                mask |= 1u32 << slot;
            }
        }
        mask
    }

    /// Allocate DFlash2 target-layer tap buffers on every device that executes a tap layer.
    pub fn dflash2_enable_taps(&self, prefill_rows: usize) -> Result<()> {
        let last = self.backends.len() - 1;
        for (index, backend) in self.backends.iter().enumerate() {
            if index == last || self.dflash2_slot_mask(index) != 0 {
                backend.dflash2_enable_tap(prefill_rows)?;
            }
        }
        Ok(())
    }

    /// Arm (or disarm with `tap_count == 0`) DFlash2 prefill tapping on every tap device.
    pub fn dflash2_arm_prefill(&self, tap_begin: u64, tap_count: u64) -> Result<()> {
        let last = self.backends.len() - 1;
        for (index, backend) in self.backends.iter().enumerate() {
            if index == last || self.dflash2_slot_mask(index) != 0 {
                backend.dflash2_arm_prefill(tap_begin, tap_count)?;
            }
        }
        Ok(())
    }

    /// Whether DFlash2 runs tensor-parallel across both GPUs (RDNA4 layer-parts mode,
    /// enabled by default unless `STRAYDOG_DFLASH2_TP=0`).
    pub fn dflash2_parts(&self) -> bool {
        self.parts && self.backends.len() == 2 && std::env::var("STRAYDOG_DFLASH2_TP").map_or(true, |v| v != "0")
    }

    /// Pin all 79 GPU-resident DFlash2 operands on the head device (`last`).
    pub fn dflash2_pin(&mut self, operands: &[Operand]) -> Result<()> {
        let last = self.backends.len() - 1;
        self.backends[last].pin(operands)
    }

    /// Pin one TP=2 part (`part` in `0..2`) of the DFlash2 operands on device `part`.
    pub fn dflash2_pin_part(&mut self, part: usize, operands: &[Operand]) -> Result<()> {
        self.backends[part].pin(operands)
    }

    /// Initialize DFlash2 GPU state (KV ring + scratch + validated weight pointers) on the head device.
    pub fn dflash2_create(&mut self, operands: &[Operand]) -> Result<()> {
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_create(operands)
    }

    /// Initialize one TP=2 part (`part` in `0..2`) of DFlash2 GPU state on device `part`.
    pub fn dflash2_create_part(&mut self, part: usize, operands: &[Operand]) -> Result<()> {
        self.backends[part].dflash2_create_part(operands, 2, part)
    }

    /// Reset the DFlash2 sliding KV ring to empty starting at `floor_pos`.
    pub fn dflash2_reset(&self, floor_pos: u64) -> Result<()> {
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_reset(floor_pos)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_reset(floor_pos)
    }

    /// Rewind the DFlash2 sliding KV ring along the same sequence prefix to `pos`, preserving
    /// valid `[ring_begin, pos)` entries across multi-turn checkpoint resumes.
    pub fn dflash2_rewind(&self, pos: u64) -> Result<()> {
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_rewind(pos)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_rewind(pos)
    }

    /// Save the active DFlash2 KV ring from the device(s) hosting DFlash2 (parallelized across 2 GPUs in TP=2).
    pub fn dflash2_save_ring(&mut self) -> Result<Vec<crate::gpu::DFlash2RingSnapshot>> {
        if self.dflash2_parts() && self.backends.len() == 2 {
            let mut first = None;
            let second = self.on_both(
                |backend| {
                    first = Some(backend.dflash2_save_ring()?);
                    Ok(())
                },
                |backend| backend.dflash2_save_ring(),
            )?;
            return Ok(vec![first.unwrap(), second]);
        }
        if self.dflash2_parts() {
            return self.backends.iter().map(Backend::dflash2_save_ring).collect();
        }
        let last = self.backends.len() - 1;
        Ok(vec![self.backends[last].dflash2_save_ring()?])
    }

    /// Restore previously saved DFlash2 KV ring snapshot(s) onto the device(s) hosting DFlash2.
    pub fn dflash2_restore_ring(&mut self, snaps: &[crate::gpu::DFlash2RingSnapshot]) -> Result<()> {
        if self.dflash2_parts() && self.backends.len() == 2 {
            if snaps.len() != 2 {
                return Err("DFlash2 TP=2 ring snapshot count mismatch".into());
            }
            return self.on_both(
                |backend| backend.dflash2_restore_ring(&snaps[0]),
                |backend| backend.dflash2_restore_ring(&snaps[1]),
            );
        }
        if self.dflash2_parts() {
            if snaps.len() != self.backends.len() {
                return Err("DFlash2 ring snapshot count mismatch".into());
            }
            for (backend, snap) in self.backends.iter().zip(snaps) {
                backend.dflash2_restore_ring(snap)?;
            }
            return Ok(());
        }
        let Some(snap) = snaps.first() else {
            return Err("empty DFlash2 ring snapshot".into());
        };
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_restore_ring(snap)
    }

    /// Ingest `rows` (`1..=8`) committed verify-pass target features into DFlash2's sliding KV ring.
    pub fn dflash2_ingest_verify(&self, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_ingest_verify(base_pos, rows)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        if !self.parts && self.backends.len() > 1 {
            for index in 0..last {
                let mask = self.dflash2_slot_mask(index);
                if mask != 0 {
                    crate::gpu::dflash2_copy_tap(&self.backends[last], &self.backends[index], false, 0, 0, rows, mask)?;
                }
            }
        }
        self.backends[last].dflash2_ingest_verify(base_pos, rows)
    }

    /// Ingest `rows` (`1..=8`) committed verify-pass target features from verify tap rows
    /// `[row_off .. row_off + rows)` into VRAM slot `slot`'s DFlash2 sliding KV ring.
    pub fn dflash2_ingest_verify_slot(&self, slot: usize, row_off: usize, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_ingest_verify_slot(slot, row_off, base_pos, rows)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_ingest_verify_slot(slot, row_off, base_pos, rows)
    }

    /// Single batched verify-tap ingest across `1..=8` committed E2 slots.
    pub fn dflash2_ingest_verify_batch(&self, slots: &[crate::gpu::DFlash2IngestSlot]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_ingest_verify_batch(slots)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        self.backends[last].dflash2_ingest_verify_batch(slots)
    }

    /// For 2-GPU RDNA4 layer-parts prefill: gather each device's half of rows that overlapped
    /// `[tap_begin, tap_begin + tap_count)` so the head device (and device 0 in TP=2 mode) has all rows.
    pub fn dflash2_gather_prefill_parts(
        &self,
        tap_begin: usize,
        tap_count: usize,
        batch_position: usize,
        batch_steps: usize,
    ) -> Result<()> {
        if !self.parts || self.backends.len() != 2 || tap_count == 0 || batch_steps == 0 {
            return Ok(());
        }
        let own0_count = batch_steps.div_ceil(2);
        let row0_lo = batch_position;
        let row0_hi = batch_position + own0_count;
        let lo0 = row0_lo.max(tap_begin);
        let hi0 = row0_hi.min(tap_begin + tap_count);
        if lo0 < hi0 {
            let dst_row = lo0 - tap_begin;
            crate::gpu::dflash2_copy_tap(&self.backends[1], &self.backends[0], true, dst_row, dst_row, hi0 - lo0, 0x1f)?;
        }
        if self.dflash2_parts() {
            let row1_lo = batch_position + own0_count;
            let row1_hi = batch_position + batch_steps;
            let lo1 = row1_lo.max(tap_begin);
            let hi1 = row1_hi.min(tap_begin + tap_count);
            if lo1 < hi1 {
                let dst_row = lo1 - tap_begin;
                crate::gpu::dflash2_copy_tap(&self.backends[0], &self.backends[1], true, dst_row, dst_row, hi1 - lo1, 0x1f)?;
            }
        }
        Ok(())
    }

    /// Multi-slot counterpart of [`Self::dflash2_gather_prefill_parts`] for `prefill_span_parts_multi`.
    pub fn dflash2_gather_prefill_parts_multi(
        &self,
        slots: &[crate::gpu::PrefillSlot],
        total_steps: usize,
    ) -> Result<()> {
        if !self.parts || self.backends.len() != 2 || total_steps == 0 {
            return Ok(());
        }
        let own0_count = total_steps.div_ceil(2);
        for s in slots {
            let tap_rows = s.tap_rows as usize;
            if tap_rows == 0 {
                continue;
            }
            let tap_src_lo = (s.row_off + s.rows) as usize - tap_rows;
            let tap_src_hi = tap_src_lo + tap_rows;
            // Device 0 rows [0, own0_count) -> Device 1
            let lo0 = tap_src_lo.max(0);
            let hi0 = tap_src_hi.min(own0_count);
            if lo0 < hi0 {
                let dst = s.tap_off as usize + (lo0 - tap_src_lo);
                crate::gpu::dflash2_copy_tap(&self.backends[1], &self.backends[0], true, dst, dst, hi0 - lo0, 0x1f)?;
            }
            // Device 1 rows [own0_count, total_steps) -> Device 0 (when DFlash2 is TP=2)
            if self.dflash2_parts() {
                let lo1 = tap_src_lo.max(own0_count);
                let hi1 = tap_src_hi.min(total_steps);
                if lo1 < hi1 {
                    let dst = s.tap_off as usize + (lo1 - tap_src_lo);
                    crate::gpu::dflash2_copy_tap(&self.backends[0], &self.backends[1], true, dst, dst, hi1 - lo1, 0x1f)?;
                }
            }
        }
        Ok(())
    }

    /// Ingest `rows` prefill target features from `dflash_prefill_tap + tap_off * feat` into `slot`'s DFlash2 ring.
    pub fn dflash2_ingest_prefill_slot(&self, slot: usize, tap_off: usize, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_ingest_prefill_slot(slot, tap_off, base_pos, rows)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        if !self.parts && self.backends.len() > 1 {
            for index in 0..last {
                let mask = self.dflash2_slot_mask(index);
                if mask != 0 {
                    crate::gpu::dflash2_copy_tap(&self.backends[last], &self.backends[index], true, tap_off, tap_off, rows, mask)?;
                }
            }
        }
        self.backends[last].dflash2_ingest_prefill_slot(slot, tap_off, base_pos, rows)
    }

    /// Ingest `rows` (`1..=2048`) prefill target features into DFlash2's sliding KV ring.
    pub fn dflash2_ingest_prefill(&self, base_pos: u64, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.dflash2_parts() {
            for backend in &self.backends {
                backend.dflash2_ingest_prefill(base_pos, rows)?;
            }
            return Ok(());
        }
        let last = self.backends.len() - 1;
        if !self.parts && self.backends.len() > 1 {
            for index in 0..last {
                let mask = self.dflash2_slot_mask(index);
                if mask != 0 {
                    crate::gpu::dflash2_copy_tap(&self.backends[last], &self.backends[index], true, 0, 0, rows, mask)?;
                }
            }
        }
        self.backends[last].dflash2_ingest_prefill(base_pos, rows)
    }

    /// Run DFlash2 draft + shared target `lm_head` back-to-back with a single GPU-to-host sync,
    /// returning `(h_proj [(block_size - 1) * 256], top_k [block_size - 1][top])`.
    /// In TP=2 mode, pre-validates draft shape and initialization state on both ranks, launches
    /// both GPUs concurrently via `on_both` to eliminate launch skew at the first SumLink barrier,
    /// and settles SumLink if either launch or head projection fails.
    pub fn dflash2_draft_and_head(
        &mut self,
        start_pos: u64,
        block_size: usize,
        noise_embeddings: &[f32],
        head: &Operand,
        top: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<(f32, u32)>>)> {
        let last = self.backends.len() - 1;
        let split = self.pin_head(head)?;
        let tp2 = self.dflash2_parts();
        if tp2 {
            self.backends[0].dflash2_validate_draft(block_size, noise_embeddings)?;
            self.backends[last].dflash2_validate_draft(block_size, noise_embeddings)?;
            let launched = self.on_both(
                |backend| backend.dflash2_draft_async(start_pos, block_size, noise_embeddings),
                |backend| backend.dflash2_draft_async(start_pos, block_size, noise_embeddings),
            );
            if let Err(err) = launched {
                if let Err(settle_err) = crate::gpu::parts_settle(&self.backends[0], &self.backends[1]) {
                    eprintln!("straydog: DFlash2 TP=2 parts_settle after draft launch error failed: {settle_err}");
                }
                return Err(err);
            }
        } else {
            self.backends[last].dflash2_draft_async(start_pos, block_size, noise_embeddings)?;
        }
        let head_res = self.backends[last].dflash2_head_with_proj(head, block_size - 1, top, split);
        let (top_k, h_proj) = match head_res {
            Ok(out) => out,
            Err(err) => {
                if tp2 {
                    if let Err(settle_err) = crate::gpu::parts_settle(&self.backends[0], &self.backends[1]) {
                        eprintln!("straydog: DFlash2 TP=2 parts_settle after head error failed: {settle_err}");
                    }
                }
                return Err(err);
            }
        };
        Ok((h_proj, top_k))
    }

    /// Run one multi-slot E2 batched DFlash2 draft + shared target `lm_head` pass with a single
    /// GPU-to-host sync, returning packed `(h_proj [total_gamma * 256], top_k [total_gamma][top])`.
    /// In TP=2 mode, pre-validates slots and noise length on both devices before launching both
    /// concurrently via `on_both`, and settles SumLink if launch or head projection fails.
    pub fn dflash2_draft_and_head_batch(
        &mut self,
        slots: &[crate::gpu::DFlash2BatchSlot],
        noise_embeddings: &[f32],
        head: &Operand,
        top: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<(f32, u32)>>)> {
        if slots.len() < 2 {
            return Err("invalid Straydog DFlash2 batch slot count".into());
        }
        let total_rows: usize = slots.iter().map(|s| s.block_size as usize).sum();
        let total_gamma = total_rows.saturating_sub(slots.len());
        let last = self.backends.len() - 1;
        let split = self.pin_head(head)?;
        let tp2 = self.dflash2_parts();
        if tp2 {
            self.backends[0].dflash2_validate_batch_with_noise(slots, noise_embeddings)?;
            self.backends[last].dflash2_validate_batch_with_noise(slots, noise_embeddings)?;
            let launched = self.on_both(
                |backend| backend.dflash2_draft_batch_async(slots, noise_embeddings),
                |backend| backend.dflash2_draft_batch_async(slots, noise_embeddings),
            );
            if let Err(err) = launched {
                if let Err(settle_err) = crate::gpu::parts_settle(&self.backends[0], &self.backends[1]) {
                    eprintln!("straydog: DFlash2 TP=2 batch parts_settle after draft launch error failed: {settle_err}");
                }
                return Err(err);
            }
        } else {
            self.backends[last].dflash2_validate_batch_with_noise(slots, noise_embeddings)?;
            self.backends[last].dflash2_draft_batch_async(slots, noise_embeddings)?;
        }
        let head_res = self.backends[last].dflash2_head_with_proj(head, total_gamma, top, split);
        let (top_k, h_proj) = match head_res {
            Ok(out) => out,
            Err(err) => {
                if tp2 {
                    if let Err(settle_err) = crate::gpu::parts_settle(&self.backends[0], &self.backends[1]) {
                        eprintln!("straydog: DFlash2 TP=2 batch parts_settle after head error failed: {settle_err}");
                    }
                }
                return Err(err);
            }
        };
        Ok((h_proj, top_k))
    }

    /// Run one DFlash2 draft pass on the head device (or across both GPUs in TP=2 mode),
    /// returning `hidden_proj` (`(block_size - 1) * 256`).
    pub fn dflash2_draft(&self, start_pos: u64, block_size: usize, noise_embeddings: &[f32]) -> Result<Vec<f32>> {
        let last = self.backends.len() - 1;
        if self.dflash2_parts() {
            self.backends[0].dflash2_draft_async(start_pos, block_size, noise_embeddings)?;
            let (h_proj, _) = self.backends[last].dflash2_draft(start_pos, block_size, noise_embeddings, false)?;
            crate::gpu::parts_settle(&self.backends[0], &self.backends[1])?;
            return Ok(h_proj);
        }
        let (h_proj, _) = self.backends[last].dflash2_draft(start_pos, block_size, noise_embeddings, false)?;
        Ok(h_proj)
    }

    /// Project the trailing `rows` normalized hidden vectors left on the head device by
    /// [`Group::dflash2_draft`] through the shared target `lm_head` (single-GPU or split-head),
    /// returning each row's `top` greatest `(logit, token_id)` pairs.
    pub fn dflash2_head(&mut self, head: &Operand, rows: usize, top: usize) -> Result<Vec<Vec<(f32, u32)>>> {
        let last = self.backends.len() - 1;
        let split = self.pin_head(head)?;
        self.backends[last].dflash2_head(head, rows, top, split)
    }

    /// `operands` on every device (each reads them, a layer in parts).
    pub fn pin_everywhere(&mut self, operands: &[Operand]) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.pin(operands))
    }

    /// Pin dense operands, each on the device owning its layer.
    pub fn pin(&mut self, operands: &[Operand]) -> Result<()> {
        for device in 0..self.backends.len() {
            let mine: Vec<Operand> =
                operands.iter().filter(|operand| self.index(&operand.key) == device).cloned().collect();
            if !mine.is_empty() {
                self.backends[device].pin(&mine)?;
            }
        }
        Ok(())
    }

    pub fn register_hybrid_moe(&mut self, prefix: &str, operands: &[Operand], banks: [&[u8]; 3], experts: u64,
                               kinds: [u32; 3]) -> Result<()> {
        let owner = self.index(prefix);
        self.backends[owner].register_hybrid_moe(prefix, operands, banks, experts, kinds)
    }

    /// Attach a per-expert F32 selection-only router bias to every backend that holds an MoE plan for `prefix`.
    /// Fails closed if no backend has a registered plan for `prefix`.
    pub fn set_moe_router_bias(&mut self, prefix: &str, bias: &[f32]) -> Result<usize> {
        let mut attached = 0usize;
        for backend in &mut self.backends {
            attached += backend.set_moe_router_bias(prefix, bias)?;
        }
        if attached == 0 {
            return Err(format!("no MoE plan registered for {prefix} when attaching router bias"));
        }
        Ok(attached)
    }

    /// Attach a per-expert uint8 hard-exclusion active mask to every backend that holds an MoE plan for `prefix`.
    /// Fails closed if no backend has a registered plan for `prefix`.
    pub fn set_moe_active_mask(&mut self, prefix: &str, mask: &[u8]) -> Result<usize> {
        let mut attached = 0usize;
        for backend in &mut self.backends {
            attached += backend.set_moe_active_mask(prefix, mask)?;
        }
        if attached == 0 {
            return Err(format!("no MoE plan registered for {prefix} when attaching active mask"));
        }
        Ok(attached)
    }

    pub fn create_expert_slots(&mut self) -> Result<u64> {
        let mut cache = 0;
        for index in 0..self.backends.len() {
            let stage = crate::model::STAGING_SLOTS + self.prestage_for(index)?;
            cache += self.backends[index].create_expert_slots(stage, crate::model::SLOTS_MARGIN)?;
        }
        Ok(cache)
    }

    /// The staging slots device `index` adds for a wide read's prestaged experts: up to the count asked for ([`Group::set_prestage`]), and for a
    /// device whose layers have fewer experts beyond the slots than that, what they have (a quarter more, from 32): its VRAM goes to the cache.
    fn prestage_for(&self, index: usize) -> Result<u64> {
        if self.prestage == 0 {
            return Ok(0);
        }
        let end = self.starts.get(index + 1).copied().unwrap_or(self.shape.layers);
        let layers = (end - self.starts[index]) as u64;
        let beyond = self.backends[index].experts_beyond_slots(layers, crate::model::STAGING_SLOTS, crate::model::SLOTS_MARGIN)?;
        Ok(if beyond == 0 { 0 } else { ((beyond * 5 / 4).max(32).min(self.prestage) + 1) & !1 })
    }

    /// Before the slots are made: this many staging slots a device adds for a wide read's prestaged experts.
    pub fn set_prestage(&mut self, slots: u64) {
        self.prestage = slots;
    }

    pub fn prestage_slots(&self) -> u64 {
        self.prestage
    }

    /// Every device's expert pool has the page-locked staging mirror. Layer order gathers through it.
    pub fn expert_slot_mirrors(&self) -> bool {
        self.backends.iter().all(|backend| backend.expert_slot_mirror())
    }

    pub fn hybrid_supported(&self) -> Result<bool> {
        for backend in &self.backends {
            if !backend.hybrid_supported()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn attach_cpu(&mut self, engine: &crate::gpu::CpuExperts) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.attach_cpu(engine))
    }

    /// [`Group::attach_cpu`] for device `index` alone (pipelined verification: each device's host thread has an engine of its own).
    pub fn attach_cpu_for(&mut self, index: usize, engine: &crate::gpu::CpuExperts) -> Result<()> {
        self.backends[index].attach_cpu(engine)
    }

    /// Pipelined verification (two devices, CUDA's partially resident layers; before [`Group::verify_reserve`]): the first device
    /// keeps a second window of DeltaNet snapshots; with `freeze`, no device swaps its expert slots at the end of a pass.
    pub fn pipeline_setup(&mut self, windows: bool, freeze: bool) -> Result<()> {
        let last = self.backends.len() - 1;
        for (index, backend) in self.backends.iter_mut().enumerate() {
            // (the second device's drafter reads the draft's vocabulary alone while the first runs the next pass)
            backend.pipeline_setup(windows && index == 0, freeze, windows && index == last)?;
        }
        Ok(())
    }

    pub fn route_floor(&mut self, floor: f32) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.route_floor(floor))
    }

    pub fn prompt_share(&mut self, on: bool) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.prompt_share(on))
    }

    pub fn rebalance(&mut self, max_swaps: u64) -> Result<()> {
        if cfg!(feature = "cuda") && max_swaps == 0 && self.backends.len() > 1 {
            // Finish earlier swaps so each nonblocking refresh can pick the whole cache.
            for backend in &mut self.backends {
                backend.drain_slot_copies()?;
            }
            // Issue every device's refresh before the blocking pass settles their copies.
            self.refresh_slots(u64::MAX)?;
        }
        self.backends.iter_mut().try_for_each(|backend| backend.rebalance(max_swaps))
    }

    /// Every device's slots re-picked by their scores, at most `max_swaps` swaps each, without waiting for the copies: those in flight from an
    /// earlier refresh are finished first, so that each device picks from its whole cache.
    pub fn refresh_ahead(&mut self, max_swaps: u64) -> Result<()> {
        for backend in &mut self.backends {
            backend.drain_slot_copies()?;
        }
        self.refresh_slots(max_swaps).map(drop)
    }

    /// Refill every device's empty expert slots plus at most `extra_evictions` live-resident swaps without waiting for the copies:
    /// after a layer-order pass that kept most residents, filling the vacant slots without mass upfront eviction avoids starving
    /// the start of the reply and lets decode's 4-token refresh follow the reply's routing sooner.
    pub fn refresh_ahead_refill(&mut self, extra_evictions: u64) -> Result<()> {
        for backend in &mut self.backends {
            backend.drain_slot_copies()?;
        }
        for backend in &mut self.backends {
            let (slots, held) = backend.slots()?;
            let budget = slots.saturating_sub(held).saturating_add(extra_evictions);
            if budget > 0 {
                backend.refresh_slots(budget)?;
            }
        }
        Ok(())
    }

    pub fn enable_assist(&mut self, routes: u32) -> Result<u64> {
        self.backends.iter_mut().map(|backend| backend.enable_assist(routes)).sum()
    }

    /// The decode and verification rows each partially resident layer routed to each expert since the last clear, on the devices and on the host
    /// ([`Backend::route_counts`]).
    pub fn route_counts(&self, clear: bool) -> Result<Vec<(usize, Vec<u32>, Vec<u32>)>> {
        let mut counted = Vec::new();
        for backend in &self.backends {
            counted.extend(backend.route_counts(clear)?);
        }
        Ok(counted)
    }

    /// Where each partially resident layer's experts are now ([`Backend::expert_places`]), on whichever device has the layer.
    pub fn expert_places(&self) -> Result<Vec<(usize, Vec<u8>)>> {
        let mut placed = Vec::new();
        for backend in &self.backends {
            placed.extend(backend.expert_places()?);
        }
        Ok(placed)
    }

    /// Every device's memory by part ([`Backend::held`]).
    pub fn held(&self) -> Result<Vec<crate::gpu::Held>> {
        self.backends.iter().map(Backend::held).collect()
    }

    /// Set a layer's experts' scores from the routes a token each takes ([`Backend::seed_scores`]), on the device that has the layer.
    pub fn seed_scores(&mut self, layer: usize, rates: &[f64]) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.seed_scores(layer, rates).map(drop))
    }

    /// One bounded refresh of every device's expert slots by their scores, never waiting for its copies: the swaps still on their way, the slots
    /// and what they hold, in all.
    pub fn refresh_slots(&mut self, max_swaps: u64) -> Result<(u64, u64, u64)> {
        let mut total = (0, 0, 0);
        for backend in &mut self.backends {
            let (pending, slots, held) = backend.refresh_slots(max_swaps)?;
            total = (total.0 + pending, total.1 + slots, total.2 + held);
        }
        Ok(total)
    }

    /// The bytes every device's expert slots hold, apart from the staging slots.
    pub fn expert_cache_bytes(&self) -> Result<u64> {
        self.backends.iter().map(|backend| backend.expert_cache_bytes()).sum()
    }

    /// The expert slots, and what they hold, in all.
    pub fn slots(&self) -> Result<(u64, u64)> {
        let mut total = (0, 0);
        for backend in &self.backends {
            let (slots, held) = backend.slots()?;
            total = (total.0 + slots, total.1 + held);
        }
        Ok(total)
    }

    /// The experts swapped into the slots since the start.
    pub fn swapped_experts(&self) -> Result<u64> {
        self.backends.iter().map(|backend| backend.hybrid_counts().map(|counts| counts[6])).sum()
    }

    /// Run every device's layers at this assist level (see [`Backend::set_assist_level`]).
    pub fn set_assist_level(&mut self, level: u32) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.set_assist_level(level))
    }

    /// Run every device's verifications with their rows interleaved, or not (see [`Backend::set_interleave`]).
    pub fn set_interleave(&mut self, on: bool) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.set_interleave(on))
    }

    /// Page locks are process-wide; one backend holds them: the device whose context a thread that makes them uses ([`crate::gpu::lock_host_range`]).
    pub fn host_ordinal(&self) -> usize {
        self.backends[0].ordinal
    }

    /// The largest expert slot of the group's devices ([`crate::gpu::Backend::slot_bytes`]).
    pub fn slot_bytes(&self) -> u64 {
        self.backends.iter().map(crate::gpu::Backend::slot_bytes).max().unwrap_or(0)
    }

    /// The ordinals of the group's devices, in the group's order.
    pub fn ordinals(&self) -> Vec<usize> {
        self.backends.iter().map(|backend| backend.ordinal).collect()
    }

    /// Take the page lock of a range made by [`crate::gpu::lock_host_range`], as the backend's that holds them.
    pub fn adopt_host(&mut self, range: &[u8]) {
        self.backends[0].adopt_host(range)
    }

    /// Give back the page locks of a layer's three banks that [`Group::adopt_host`] took: every device stops reading them in place first (the layer is
    /// on one of them), then the locks are given up. The banks are the system's to page again, and what they held of the commit is given back.
    pub fn release_host(&mut self, banks: [&[u8]; 3]) -> Result<()> {
        let mut held = false;
        for backend in &mut self.backends {
            held |= backend.unmap_banks(banks[0])?;
        }
        if !held {
            return Err("no device holds the layer whose banks are given back".into());
        }
        for bank in banks {
            self.backends[0].release_host(bank)?;
        }
        Ok(())
    }

    fn owned_layers(&self, index: usize, drafter: bool) -> Vec<usize> {
        (0..self.shape.layers + usize::from(drafter)).filter(|layer| self.owner(*layer) == index || self.parted(&format!("blk.{layer}."))).collect()
    }

    /// Reserve each layer's state on its owner (and the MTP layer's) before accepting
    /// requests; under expert parallelism, link the GPUs with inboxes for a prefill batch.
    pub fn reserve_model_state(&mut self, context: u64, prefill: u64, drafter: bool, host_attention: bool) -> Result<()> {
        self.reserve_model_state_ex(context, prefill, drafter, host_attention, false)
    }

    pub fn reserve_model_state_ex(&mut self, context: u64, prefill: u64, drafter: bool, host_attention: bool, skip_qsa_kv: bool) -> Result<()> {
        for index in 0..self.backends.len() {
            let layers = self.owned_layers(index, drafter);
            self.backends[index].reserve_model_state_ex(context, &layers, prefill, host_attention, skip_qsa_kv)?;
        }
        if self.expert_parallel()? && !self.linked {
            let (first, second) = self.backends.split_at_mut(1);
            first[0].link_peer(&mut second[0], peer_rows(context, prefill, self.parts))?;
            if self.parts {
                // The parts' sums: a prefill batch's rows.
                Backend::link_sums(&mut first[0], &mut second[0], sums_capacity(context, prefill))?;
            }
            self.linked = true;
        }
        Ok(())
    }

    /// Allocate continuous `@qsa:` and `@indexer:` states across all GPUs (fallback when deferred
    /// `SharedPaged` planning declines).
    pub fn reserve_continuous_qsa_kv(&mut self, context: u64, drafter: bool) -> Result<()> {
        for index in 0..self.backends.len() {
            let layers = self.owned_layers(index, drafter);
            self.backends[index].reserve_continuous_qsa_kv(context, &layers)?;
        }
        Ok(())
    }

    /// Start page-locking every device's row stagings of batches of `rows` rows (see [`Backend::prefetch_row_staging`]).
    pub fn prefetch_row_staging(&self, rows: u64) -> Result<()> {
        self.backends.iter().try_for_each(|backend| backend.prefetch_row_staging(rows))
    }

    /// Start page-locking every device's planned host states (see [`Backend::prefetch_host_states`]).
    pub fn prefetch_host_states(&self) -> Result<()> {
        self.backends.iter().try_for_each(Backend::prefetch_host_states)
    }

    /// Take every device's host states once their page-locking (beside reading the weights) is done.
    pub fn finish_model_state(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::finish_model_state)
    }

    /// Per device, the VRAM a placement would still allocate.
    pub fn planned_state_bytes(&self, context: u64, prefill: u64, drafter: bool, host_attention: bool)
                               -> Result<Vec<u64>> {
        let inbox = self.inbox_bytes(context, prefill)?;
        (0..self.backends.len())
            .map(|index| {
                let layers = self.owned_layers(index, drafter);
                Ok(self.backends[index].planned_state_bytes(context, &layers, prefill, host_attention)? + inbox)
            })
            .collect()
    }

    /// Per device, the VRAM of the links' inboxes for batches of up to `prefill` rows: expert parallelism links the GPUs with an inbox of the batch's
    /// rows each (peer VRAM); the parts' sums have three slots of a batch's halves more (two the sums alternate between, and the one a prompt's gather
    /// copy goes to).
    fn inbox_bytes(&self, context: u64, prefill: u64) -> Result<u64> {
        let mut inbox = if self.expert_parallel()? { peer_rows(context, prefill, self.parts) * (2560 * 2 + 21) * 4 + 256 } else { 0 };
        if self.parts {
            inbox += sums_capacity(context, prefill) * 3 * 4 + 256;
        }
        Ok(inbox)
    }

    pub fn host_state_supported(&self) -> Result<bool> {
        for backend in &self.backends {
            if !backend.host_state_supported()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn reset_state(&mut self) -> Result<()> {
        self.backends.iter_mut().try_for_each(Backend::reset_state)
    }

    pub fn reserve_checkpoints(&mut self, count: usize) -> Result<u64> {
        self.backends.iter_mut().map(|backend| backend.reserve_checkpoints(count)).sum()
    }

    pub fn checkpoint(&mut self, slot: usize, save: bool) -> Result<()> {
        if self.backends.len() == 2 {
            return self.on_both(|backend| backend.checkpoint(slot, save), |backend| backend.checkpoint(slot, save));
        }
        self.backends.iter_mut().try_for_each(|backend| backend.checkpoint(slot, save))
    }

    /// Every device's next prompt batch also leaves its recurrent states after its row `row` in its spare checkpoint buffer
    /// ([`Backend::capture_at`]); 0 takes it back.
    pub fn capture_at(&mut self, row: u64) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.capture_at(row))
    }

    /// Ensure at least `count` spare capture buffers on the layer-order device ([`Backend::ensure_captures`]).
    pub fn ensure_captures(&mut self, count: usize) -> bool {
        self.backends.len() == 1 && self.backends[0].ensure_captures(count)
    }

    /// A layer-order pass's capture: `layer`'s recurrent states now into spare capture buffer `capture_slot`
    /// ([`Backend::capture_layer_into`]; a layer-order pass runs on one device).
    pub fn capture_layer_into(&mut self, capture_slot: usize, layer: usize) -> Result<usize> {
        self.backends[0].capture_layer_into(capture_slot, layer)
    }

    /// Number of recurrent states a complete capture copies on the layer-order device.
    pub fn capture_state_count(&self) -> usize {
        self.backends[0].capture_state_count()
    }

    /// Whether every device's capture copied every state it was to ([`Backend::capture_complete`]).
    pub fn capture_complete(&self) -> bool {
        self.backends.iter().all(Backend::capture_complete)
    }

    /// Whether every device can take a checkpoint inside a prompt batch ([`Backend::can_capture`]).
    pub fn can_capture(&self) -> bool {
        self.backends.iter().all(Backend::can_capture)
    }

    /// What capture buffer `capture_slot` filled becomes checkpoint `slot` on every device ([`Backend::adopt_capture`]).
    pub fn adopt_capture(&mut self, capture_slot: usize, slot: usize) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.adopt_capture(capture_slot, slot))
    }

    /// Checkpoint `to` holds what checkpoint `from` holds, on every device ([`Backend::clone_checkpoint`]).
    pub fn clone_checkpoint(&mut self, from: usize, to: usize) -> Result<()> {
        self.backends.iter_mut().try_for_each(|backend| backend.clone_checkpoint(from, to))
    }

    /// Host bytes [`save_positions`](Self::save_positions) takes per position.
    pub fn position_bytes(&self) -> u64 {
        self.backends.iter().map(Backend::position_bytes).sum()
    }

    /// Every device's positional state over positions `from..to` (see [`Backend::save_positions`]).
    pub fn save_positions(&mut self, from: u64, to: u64, history: bool) -> Result<Positions> {
        let mut parts = Vec::with_capacity(self.backends.len());
        for index in 0..self.backends.len() {
            match self.backends[index].save_positions(from, to, history) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    // The devices before it free what they kept in VRAM.
                    for (backend, saved) in self.backends.iter_mut().zip(parts) {
                        let _ = backend.release_positions(saved);
                    }
                    return Err(error);
                }
            }
        }
        Ok(Positions { from, parts })
    }

    /// Every device's indexer history alone (see [`Backend::save_history`]; one `layer`'s with
    /// it), as positions from `from` (the parked sequence's lowest).
    pub fn save_history(&mut self, from: u64, layer: Option<&str>) -> Result<Positions> {
        let mut parts = Vec::with_capacity(self.backends.len());
        for index in 0..self.backends.len() {
            match self.backends[index].save_history(layer) {
                Ok(part) => parts.push(part),
                Err(error) => {
                    for (backend, saved) in self.backends.iter_mut().zip(parts) {
                        let _ = backend.release_positions(saved);
                    }
                    return Err(error);
                }
            }
        }
        Ok(Positions { from, parts })
    }

    /// Diagnostics: a digest of every device's sequence state valid below `to` (see
    /// [`Backend::state_digest`]).
    pub fn state_digest(&mut self, to: u64) -> Result<Vec<String>> {
        let mut digests = Vec::new();
        for (index, backend) in self.backends.iter_mut().enumerate() {
            digests.extend(backend.state_digest(to)?.into_iter().map(|digest| format!("GPU {index} {digest}")));
        }
        Ok(digests)
    }

    pub fn restore_positions(&mut self, positions: &mut Positions) -> Result<()> {
        self.backends.iter_mut().zip(&mut positions.parts).try_for_each(|(backend, parts)| backend.restore_positions(parts))
    }

    /// Every device's sections of a prefix of `tokens` positions, device after device (see [`Backend::prefix_sections`]).
    pub fn prefix_sections(&self, tokens: u64, history: bool) -> Vec<(u64, u64)> {
        self.backends.iter().enumerate().flat_map(|(device, backend)| backend.prefix_sections(device, tokens, history)).collect()
    }

    /// Append every device's sections of a prefix to `out` (see [`Backend::export_prefix`]): the recurrent state in checkpoint `slot`, the
    /// positions `0..tokens`, and the history `kept` (that of a checkpoint's saving).
    pub fn export_prefix(&mut self, slot: usize, tokens: u64, kept: Option<&Positions>, out: &mut Vec<u8>) -> Result<()> {
        for (device, backend) in self.backends.iter_mut().enumerate() {
            let kept = match kept {
                Some(kept) => kept.parts.get(device).ok_or("a Straydog checkpoint's history is of other devices")?.as_slice(),
                None => &[],
            };
            backend.export_prefix(slot, tokens, kept, out)?;
        }
        Ok(())
    }

    /// Every device's parts of a prefix of `tokens` positions with no data yet (see [`Backend::prefix_templates`]): the K/V and the indexer's blocks,
    /// and with `history` the MTP layer's indexer history. Their places depend on the K/V's capacity now.
    pub fn prefix_templates(&self, tokens: u64, history: bool) -> (Positions, Option<Positions>) {
        let (mut saved, mut kept) = (Vec::new(), Vec::new());
        for backend in &self.backends {
            let (positions, held) = backend.prefix_templates(tokens, history);
            saved.push(positions);
            kept.push(held);
        }
        (Positions { from: 0, parts: saved }, history.then_some(Positions { from: tokens, parts: kept }))
    }

    /// Every device's recurrent bytes in a prefix.
    pub fn recurrent_sections(&self) -> Vec<u64> {
        self.backends.iter().map(Backend::recurrent_section).collect()
    }

    /// Fill templates from `input`, which holds device after device its recurrent state, its positions' parts and its history's parts (the sections of
    /// [`export_prefix`](Self::export_prefix) after the tokens and the hidden state): the parts get their data, and the places of the recurrent states in
    /// `input` come back, a device each. Needs no device: it is the work of an import that holds nothing up.
    pub fn fill_prefix(saved: &mut Positions, mut kept: Option<&mut Positions>, recurrent: &[u64], input: &[u8])
                       -> Result<Vec<std::ops::Range<usize>>> {
        let mut at = 0usize;
        let mut places = Vec::with_capacity(recurrent.len());
        for (device, bytes) in recurrent.iter().enumerate() {
            let end = usize::try_from(*bytes).ok().and_then(|bytes| at.checked_add(bytes)).filter(|end| *end <= input.len())
                .ok_or("a Straydog prefix state is short")?;
            places.push(at..end);
            let mut rest = &input[end..];
            Backend::fill_parts(saved.parts.get_mut(device).ok_or("a Straydog prefix state is of other devices")?, &mut rest)?;
            if let Some(kept) = kept.as_deref_mut() {
                Backend::fill_parts(kept.parts.get_mut(device).ok_or("a Straydog prefix state is of other devices")?, &mut rest)?;
            }
            at = input.len() - rest.len();
        }
        if at != input.len() {
            return Err("a Straydog prefix state is longer than its layout".into());
        }
        Ok(places)
    }

    /// Put every device's recurrent bytes of a prefix (`places` in `input`, from [`fill_prefix`](Self::fill_prefix)) into checkpoint `slot`.
    pub fn write_recurrent(&mut self, slot: usize, input: &[u8], places: &[std::ops::Range<usize>]) -> Result<()> {
        if places.len() != self.backends.len() {
            return Err("a Straydog prefix state is of other devices".into());
        }
        for (backend, place) in self.backends.iter_mut().zip(places) {
            backend.write_recurrent(slot, input.get(place.clone()).ok_or("a Straydog prefix state is short")?)?;
        }
        Ok(())
    }

    /// Free what [`save_positions`](Self::save_positions) kept in VRAM, once nothing restores it.
    pub fn release_positions(&mut self, positions: Positions) -> Result<()> {
        // Every device's, a failed one too (the first error returned).
        let mut result = Ok(());
        for (backend, parts) in self.backends.iter_mut().zip(positions.parts) {
            let released = backend.release_positions(parts);
            if result.is_ok() {
                result = released;
            }
        }
        result
    }

    /// Allocated bytes and budgets summed over the devices.
    pub fn memory(&self) -> Result<(u64, u64)> {
        let mut total = (0, 0);
        for backend in &self.backends {
            let (used, budget) = backend.memory()?;
            total = (total.0 + used, total.1 + budget);
        }
        Ok(total)
    }

    /// Aggregate telemetry with each device's record.
    pub fn info(&self) -> Result<serde_json::Value> {
        let devices = self.backends.iter().map(Backend::info).collect::<Result<Vec<_>>>()?;
        let names: Vec<&str> = devices.iter().map(|device| device["name"].as_str().unwrap_or("")).collect();
        let mut info = serde_json::json!({"name": names.join(" + "), "device": devices[0]["device"]});
        for key in ["free_bytes", "total_bytes", "allocated_bytes", "budget_bytes", "gemm_calls", "gemm_vectors"]
            .into_iter()
            .chain(crate::gpu::HYBRID_COUNTERS)
        {
            info[key] = devices.iter().map(|device| device[key].as_u64().unwrap_or(0)).sum::<u64>().into();
        }
        info["devices"] = devices.into();
        Ok(info)
    }
}

/// The rows of a prefill batch the linked devices' inboxes hold at once (the native peer link takes at most 4096). The layer split's helper takes a
/// batch's rows through it, in pieces of its own; the layers in parts take only a decode pass's few rows (a split output head's half of the vocabulary
/// for each of at most 8 rows of a pass is 388 rows of the inbox's 2560 floats), their prefill batches go through the sums' inbox: 1024 rows,
/// 21 MB where 4096 were 84 MB on each device.
fn peer_rows(context: u64, prefill: u64, parts: bool) -> u64 {
    context.min(prefill).min(if parts { PARTS_PEER_ROWS } else { crate::gpu::MOE_CHUNK_ROWS })
}

/// The rows of the peer link the layers in parts keep (see `peer_rows`).
const PARTS_PEER_ROWS: u64 = 1024;
/// The floats of a sums inbox slot a span of 2048 rows' selected blocks need when the devices share the attention indexer (512 blocks a row as FP16:
/// `span_rows * qsa_share_blocks * 2 <= capacity * 4`).
const SHARED_BLOCKS_FLOATS: u64 = 2048 * 512 / 2;

/// The floats of one slot of the parts' sums inbox for a batch of up to `prefill` rows: a batch's rows halved between the devices, 2568 values a row, in FP16
/// (two to a float) and whole 32 bytes (`qwen_gather_mixed`), and not less than what the shared indexer's blocks of a span take. A row's 2560 floats were
/// allocated up to 4096 rows, four times what the halves take: 84 MB on each device, 21 MB now.
fn sums_capacity(context: u64, prefill: u64) -> u64 {
    let rows = context.min(prefill);
    ((rows.div_ceil(2) * 2568).div_ceil(2)).max(SHARED_BLOCKS_FLOATS).next_multiple_of(8)
}

impl crate::banks::HostPointers for Group {
    /// Every device that holds the layer reads it from `to` from now on, so two devices that both read a layer read one copy of it. A device that fails
    /// after others have moved puts them back, and the error says whether every one of them is back on `from` (`restored`: nothing reads `to`) or some
    /// device could not be put back (it may still read `to`, which the caller then keeps). The failing device itself has not moved: the native call
    /// changes a plan only after its waits succeeded.
    fn repoint(&mut self, from: crate::banks::Banks, to: crate::banks::Banks, copy: bool) -> std::result::Result<bool, crate::banks::MoveFailed> {
        let mut moved = Vec::new();
        for index in 0..self.backends.len() {
            match self.backends[index].repoint_banks(from.start[0], to, copy) {
                Ok(true) => moved.push(index),
                Ok(false) => {}
                Err(error) => {
                    // (a device that does not find its plan where it moved it is not known to be back either)
                    let stuck = moved.iter().filter(|&&done| !matches!(self.backends[done].repoint_banks(to.start[0], from, !copy), Ok(true))).count();
                    return Err(if stuck == 0 {
                        crate::banks::MoveFailed { error, restored: true }
                    } else {
                        crate::banks::MoveFailed { error: format!("{error}; {stuck} device(s) could not be put back"), restored: false }
                    });
                }
            }
        }
        Ok(!moved.is_empty())
    }
}

#[cfg(test)]
mod wide_batch_link_tests {
    use super::*;
    use crate::gpu::{MOE_CHUNK_ROWS, PREFILL_ROWS_MAX};

    #[test]
    fn the_peer_link_of_the_parts_keeps_the_rows_a_decode_pass_needs_and_the_layer_splits_the_batch() {
        assert_eq!((peer_rows(262144, 4096, false), peer_rows(262144, 4096, true)), (4096, 1024));
        assert_eq!((peer_rows(262144, 8192, false), peer_rows(262144, 8192, true)), (MOE_CHUNK_ROWS, 1024));
        // (a context or a batch shorter than the rows bounds both; what a split output head's half of the vocabulary takes of a 16-row chunk plus 256-float metadata fits)
        assert_eq!((peer_rows(1000, 4096, true), peer_rows(262144, 256, true)), (1000, 256));
        assert!(16 * 124_160 + 256 <= PARTS_PEER_ROWS * 2560);
    }

    #[test]
    fn the_sums_inbox_holds_the_halves_of_a_batch_and_a_spans_shared_blocks_as_the_native_checks_ask() {
        for rows in (2..=PREFILL_ROWS_MAX).step_by(3).chain([PREFILL_ROWS_MAX]) {
            let capacity = sums_capacity(262144, rows);
            let own = rows.div_ceil(2);
            // (qwen_scatter_prefill: a row's 2560 halves; qwen_gather_mixed: with its four mixes; a slot of `capacity` floats holds twice as many halves;
            // qsa_prefill's shared selections: a span of 2048 rows' 512 blocks of 16 bits)
            assert!(own * 2560 <= capacity * 2 && own * 2568 <= capacity * 2 && capacity % 8 == 0, "{rows} rows");
            assert!(2048.min(rows) * 512 * 2 <= capacity * 4, "{rows} rows");
        }
        // (4096 rows' sums were 84 MB on each device, now 21 MB; 8192 rows' are 42)
        assert_eq!(sums_capacity(262144, 4096) * 8 >> 20, 20);
        assert_eq!(sums_capacity(262144, 8192) * 8 >> 20, 40);
    }

    #[test]
    fn gather_kept_bank_packs_adjacent_runs_densely_and_handles_odd_keep() {
        let total_experts = 512u64;
        let per_expert = 64usize;
        let mut raw = vec![0u8; total_experts as usize * per_expert];
        for e in 0..total_experts as usize {
            raw[e * per_expert..(e + 1) * per_expert].fill((e & 0xff) as u8);
        }
        let bank = Operand::bytes("blk.0.ffn_gate_exps.weight:bank", &raw, 8, total_experts * 2, 32);

        // Adjacent runs [2,3,4], [10,11], [20] -> exactly 3 dense pieces with zero holes.
        let gathered = Group::gather_kept_bank(&bank, total_experts, &[2, 3, 4, 10, 11, 20], "keep6").unwrap();
        assert_eq!(gathered.rows, 6 * 2);
        let crate::gpu::Data::Gather(pieces) = gathered.data else { panic!("expected Data::Gather") };
        assert_eq!(pieces.len(), 3);
        assert_eq!((pieces[0].at, pieces[0].source.len()), (0, 3 * per_expert));
        assert_eq!((pieces[1].at, pieces[1].source.len()), (3 * per_expert as u64, 2 * per_expert));
        assert_eq!((pieces[2].at, pieces[2].source.len()), (5 * per_expert as u64, per_expert));
        assert!(pieces[0].source[..per_expert].iter().all(|&b| b == 2));
        assert!(pieces[1].source[..per_expert].iter().all(|&b| b == 10));
        assert!(pieces[2].source.iter().all(|&b| b == 20));

        // Non-ascending / duplicate / out-of-range IDs must be rejected.
        assert!(Group::gather_kept_bank(&bank, total_experts, &[5, 5], "dup").is_err());
        assert!(Group::gather_kept_bank(&bank, total_experts, &[10, 9], "desc").is_err());
        assert!(Group::gather_kept_bank(&bank, total_experts, &[512], "oob").is_err());

        // Odd keep=321 TP=2 split: rank 0 gets 160, rank 1 gets 161, covering all 321 IDs cleanly.
        let keep321 = crate::model::ranking_qwen38::ExpertKeep::new(321).unwrap();
        let ids = keep321.kept_ids(0).unwrap();
        let (f0, c0) = Group::expert_half(0, 321);
        let (f1, c1) = Group::expert_half(1, 321);
        assert_eq!((f0, c0, f1, c1), (0, 160, 160, 161));
        let p0 = Group::gather_kept_bank(&bank, total_experts, &ids[f0 as usize..(f0 + c0) as usize], "r0").unwrap();
        let p1 = Group::gather_kept_bank(&bank, total_experts, &ids[f1 as usize..(f1 + c1) as usize], "r1").unwrap();
        assert_eq!(p0.rows + p1.rows, 321 * 2);
    }

    #[cfg(any(feature = "hip", feature = "cuda"))]
    #[test]
    fn group_attach_head_lora_and_pin_lack_account_for_lora_vram() {
        let Ok(mut group) = Group::new(&[0], &[512 << 20], SplitMode::Experts, crate::shape::QWEN4) else {
            eprintln!("SKIPPED: group_attach_head_lora requires a CUDA/HIP GPU");
            return;
        };
        let hidden = crate::shape::QWEN4.hidden;
        let vocab = 1024usize;
        let mut pairs = std::collections::BTreeMap::new();
        pairs.insert(
            crate::head_lora::SITE.to_string(),
            crate::lora::Pair {
                rank: 2,
                a: vec![0.125; 2 * hidden],
                a_dims: [hidden, 2],
                b: vec![0.25; vocab * 2],
                b_dims: [2, vocab],
                b_quant_type: 1,
                scale: 1.0,
            },
        );
        let adapter = crate::lora::Adapter {
            name: "test.gguf".into(),
            sha256: "00".into(),
            alpha: 2.0,
            strength: 1.0,
            pairs,
        };
        let hl = crate::head_lora::HeadLora::from_adapters(&[adapter], "Qwen4-35B-A3B", hidden, vocab).unwrap();

        // Vocab mismatch must fail closed.
        assert!(group.attach_head_lora(&hl, vocab as u64 + 1).is_err());
        // Valid attach succeeds and consumes device VRAM.
        let used_before = group.info().unwrap()["allocated_bytes"].as_u64().unwrap();
        group.attach_head_lora(&hl, vocab as u64).unwrap();
        let used_after = group.info().unwrap()["allocated_bytes"].as_u64().unwrap();
        assert!(used_after > used_before, "attach_head_lora must allocate device memory");

        // Verify `pin_lack_model_for` counts `@head_lora:b` and `@head_lora:at` against the remaining budget.
        let big = 1u64 << 30; // 1 GiB > 512 MiB budget
        let lack_b = group.pin_lack_model_for(&[("@head_lora:b".to_string(), big)], None, None).unwrap();
        assert!(lack_b > 0, "@head_lora:b must be counted in pin_lack_model_for");
        let lack_at = group.pin_lack_model_for(&[("@head_lora:at".to_string(), big)], None, None).unwrap();
        assert!(lack_at > 0, "@head_lora:at must be counted in pin_lack_model_for");

        // On 2-GPU systems, link GPU 0 & GPU 1 and use an asymmetric budget (GPU 0 small, GPU 1 large)
        // so that both `attach_head_lora`'s GPU 0 upload and `pin_lack_model_for`'s GPU 0 accounting
        // are exercised independently of GPU 1.
        if straydog_gpu::device_count().unwrap_or(0) >= 2 {
            let Ok(mut g2) = Group::new(&[0, 1], &[512 << 20, 2048 << 20], SplitMode::Experts, crate::shape::QWEN4) else {
                eprintln!("SKIPPED: 2-GPU Group::new failed");
                return;
            };
            g2.configure_gemm(2, true).unwrap();
            assert!(g2.expert_parallel().unwrap(), "2-GPU RDNA4 Experts group with half GEMM must enable expert_parallel");
            {
                let (left, right) = g2.backends.split_at_mut(1);
                right[0].link_peer(&mut left[0], 256).unwrap();
            }
            g2.linked = true;
            let gpu0_before = g2.backends[0].info().unwrap()["allocated_bytes"].as_u64().unwrap();
            let gpu1_before = g2.backends[1].info().unwrap()["allocated_bytes"].as_u64().unwrap();
            g2.attach_head_lora(&hl, vocab as u64).unwrap();
            let gpu0_after = g2.backends[0].info().unwrap()["allocated_bytes"].as_u64().unwrap();
            let gpu1_after = g2.backends[1].info().unwrap()["allocated_bytes"].as_u64().unwrap();
            assert!(gpu0_after > gpu0_before, "2-GPU attach_head_lora must upload lower B_T slice to GPU 0");
            assert!(gpu1_after > gpu1_before, "2-GPU attach_head_lora must upload full B_T to GPU 1");

            // GPU 1 has 2048 MiB (easily holds 1200 MiB and 600 MiB), while GPU 0 has 512 MiB:
            // `@head_lora:b` = 1200 MiB -> GPU 0 needs 600 MiB > 512 MiB => lack > 0 ONLY via GPU 0 half-accounting.
            // `@head_lora:at` = 600 MiB -> GPU 0 needs 600 MiB > 512 MiB => lack > 0 ONLY via GPU 0 replication.
            let lack2_b = g2.pin_lack_model_for(&[("@head_lora:b".to_string(), 1200 << 20)], None, None).unwrap();
            let lack2_at = g2.pin_lack_model_for(&[("@head_lora:at".to_string(), 600 << 20)], None, None).unwrap();
            assert!(lack2_b > 0, "2-GPU pin_lack_model_for must account for @head_lora:b half on GPU 0");
            assert!(lack2_at > 0, "2-GPU pin_lack_model_for must account for @head_lora:at on GPU 0");
        }
    }

    #[test]
    fn tp2_write_plan_fault_injection_syncs_streams_and_surfaces_restore_errors() {
        use crate::paged_kv::{CowCopy, EvictionPlan, PageTablePatch, WritePlan};

        let plan = WritePlan {
            cow_copies: vec![CowCopy {
                slot: 0,
                logical_page: 1,
                src_phys: 2,
                dst_phys: 5,
                prefix_tokens: 64,
            }],
            table_patches: vec![
                PageTablePatch { slot: 0, first_page: 0, phys_pages: vec![1, 5] },
                PageTablePatch { slot: 1, first_page: 0, phys_pages: vec![3] },
            ],
            evictions: EvictionPlan::default(),
        };
        let prev = vec![vec![1, 2], vec![-1]];

        // Case 1: GPU 0 CoW copy succeeds, GPU 1 CoW copy fails -> BOTH GPUs must stream-synchronize.
        let mut synced = Vec::new();
        let err = apply_write_plan_with(
            &mut synced,
            2,
            &plan,
            &prev,
            |_s, gpu, _src, _dst, _p| if gpu == 1 { Err("gpu1 cow fault".into()) } else { Ok(()) },
            |_s, _gpu, _slot, _fp, _pages| Ok(()),
            |synced, gpu| {
                synced.push(gpu);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.contains("gpu1 cow fault"), "unexpected err: {err}");
        assert_eq!(synced, vec![0, 1], "both GPUs must host-sync after partial CoW launch");

        // Case 2: Both CoW copies succeed, patch 0 succeeds on both GPUs, patch 1 fails on GPU 1 ->
        // patch 1 GPU 0 restored, patch 0 GPU 0+1 restored, AND both GPUs host-synced!
        let mut state2 = (vec![prev.clone(), prev.clone()], Vec::new());
        let err2 = apply_write_plan_with(
            &mut state2,
            2,
            &plan,
            &prev,
            |_st, _gpu, _s, _d, _p| Ok(()),
            |(gpu_tables, _), gpu, slot, fp, pages| {
                if slot == 1 && gpu == 1 && pages[0] == 3 {
                    return Err("gpu1 table upload fault".into());
                }
                gpu_tables[gpu][slot][fp..fp + pages.len()].copy_from_slice(pages);
                Ok(())
            },
            |(_, synced2), gpu| {
                synced2.push(gpu);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err2.contains("gpu1 table upload fault"), "unexpected err: {err2}");
        assert_eq!(state2.0[0], prev, "GPU 0 tables must be restored on rollback");
        assert_eq!(state2.0[1], prev, "GPU 1 tables must be restored on rollback");
        assert_eq!(state2.1, vec![0, 1], "both GPUs must host-sync after CoW + table rollback");

        // Case 3: Peer GPU 0 restore ALSO fails -> restore error is surfaced (never swallowed).
        let err3 = apply_patch_with(2, &plan.table_patches[0], &prev[0], |gpu, _slot, _fp, pages| {
            if gpu == 1 {
                return Err("gpu1 set failed".into());
            }
            if pages == prev[0].as_slice() {
                return Err("gpu0 restore failed".into());
            }
            Ok(())
        })
        .unwrap_err();
        assert!(err3.contains("gpu1 set failed") && err3.contains("gpu0 restore failed"), "err3={err3}");
    }
}

fn apply_patch_with<G>(
    num_gpus: usize,
    patch: &crate::paged_kv::PageTablePatch,
    prev_table: &[i32],
    mut set_table: G,
) -> Result<()>
where
    G: FnMut(usize, usize, usize, &[i32]) -> Result<()>,
{
    for gpu in 0..num_gpus {
        if let Err(err) = set_table(gpu, patch.slot, patch.first_page, &patch.phys_pages) {
            let mut restore_errs = Vec::new();
            let end = (patch.first_page + patch.phys_pages.len()).min(prev_table.len());
            if patch.first_page < end {
                let restore = &prev_table[patch.first_page..end];
                for prev_gpu in 0..gpu {
                    if let Err(rerr) = set_table(prev_gpu, patch.slot, patch.first_page, restore) {
                        restore_errs.push(format!("gpu{prev_gpu}: {rerr}"));
                    }
                }
            }
            if restore_errs.is_empty() {
                return Err(err);
            }
            return Err(format!("{err} (peer page-table restore failed: {})", restore_errs.join("; ")));
        }
    }
    Ok(())
}

fn apply_write_plan_with<C, F, G, S>(
    ctx: &mut C,
    num_gpus: usize,
    plan: &crate::paged_kv::WritePlan,
    prev_tables: &[Vec<i32>],
    mut cow_copy: F,
    mut set_table: G,
    mut sync_gpu: S,
) -> Result<()>
where
    F: FnMut(&mut C, usize, u32, u32, u32) -> Result<()>,
    G: FnMut(&mut C, usize, usize, usize, &[i32]) -> Result<()>,
    S: FnMut(&mut C, usize) -> Result<()>,
{
    let mut launched_cow = false;
    for cow in &plan.cow_copies {
        for gpu in 0..num_gpus {
            if let Err(err) = cow_copy(ctx, gpu, cow.src_phys, cow.dst_phys, cow.prefix_tokens as u32) {
                // Always host-sync all GPUs on any CoW failure (even GPU 0, in case a kernel was
                // queued before `hipGetLastError` surfaced an error).
                let mut sync_errs = Vec::new();
                for g in 0..num_gpus {
                    if let Err(serr) = sync_gpu(ctx, g) {
                        sync_errs.push(format!("gpu{g}: {serr}"));
                    }
                }
                if !sync_errs.is_empty() {
                    return Err(format!("{err} (stream sync failed: {})", sync_errs.join("; ")));
                }
                return Err(err);
            }
            launched_cow = true;
        }
    }
    let mut applied_patches: Vec<&crate::paged_kv::PageTablePatch> = Vec::with_capacity(plan.table_patches.len());
    for patch in &plan.table_patches {
        let prev = prev_tables.get(patch.slot).map(Vec::as_slice).unwrap_or(&[]);
        if let Err(err) = apply_patch_with(num_gpus, patch, prev, |gpu, slot, fp, pages| {
            set_table(ctx, gpu, slot, fp, pages)
        }) {
            let mut rollback_errs = Vec::new();
            for done in applied_patches.into_iter().rev() {
                let p = prev_tables.get(done.slot).map(Vec::as_slice).unwrap_or(&[]);
                let end = (done.first_page + done.phys_pages.len()).min(p.len());
                if done.first_page < end {
                    let restore = &p[done.first_page..end];
                    for gpu in 0..num_gpus {
                        if let Err(rerr) = set_table(ctx, gpu, done.slot, done.first_page, restore) {
                            rollback_errs.push(format!("slot{} gpu{gpu}: {rerr}", done.slot));
                        }
                    }
                }
            }
            if launched_cow {
                for gpu in 0..num_gpus {
                    if let Err(serr) = sync_gpu(ctx, gpu) {
                        rollback_errs.push(format!("stream sync gpu{gpu}: {serr}"));
                    }
                }
            }
            if rollback_errs.is_empty() {
                return Err(err);
            }
            return Err(format!("{err} (write-plan rollback issues: {})", rollback_errs.join("; ")));
        }
        applied_patches.push(patch);
    }
    Ok(())
}
