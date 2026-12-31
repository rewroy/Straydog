use super::*;

impl Model {
    /// What a later start warms up with: the decode and verification rows routed to each expert of each layer, on the GPU and on the host, since the model
    /// started or its counts were last cleared ([`routes`](crate::routes)). Empty of counts for a model that holds all its experts.
    pub fn route_counts(&self) -> Result<Routes> {
        let (layers, experts) = routed(self.weights.shape);
        let mut routes = Routes::new(layers, experts);
        for (layer, gpu, host) in self.group.route_counts(false)? {
            routes.set_layer(layer, &gpu, &host);
        }
        Ok(routes)
    }

    /// Forget the routes counted so far (the start-up's own passes say nothing of a later run's).
    pub fn clear_route_counts(&mut self) -> Result<()> {
        self.group.route_counts(true).map(drop)
    }

    /// The first step of a warm start of a partially resident model from an earlier run's counts, before its first request: the scores the slots are ranked
    /// by are set from them (so that the slots fill with the experts used most, and a request's own routes then weigh in on top), and the bank pages of the
    /// likeliest experts of layers that are not page-locked are planned for the OS, as far as the physical memory available allows less
    /// [`crate::host::left_free`]. The slots fill by [`Model::warm_fill`] and the pages are asked for by [`crate::host::prefetch`], both in the background.
    /// The pages begin at the likeliest expert, those the slots will take too: a slot is copied from its bank's pages, and a prompt streams every expert
    /// the slots do not hold yet, so the likeliest are the first that are read, by the fill or the prompt, whichever comes first.
    pub fn warm_start(&mut self, prior: &Routes) -> Result<WarmStart> {
        if !self.partial {
            return Err("a model that holds all its experts has no slots to warm up".into());
        }
        let (layers, experts) = routed(self.weights.shape);
        let hard_keep = self.expert_keep.as_ref().filter(|k| k.is_hard());
        if prior.total() > 0 {
            for layer in 0..layers {
                let mut rates = prior.rates(layer);
                if let Some(keep) = hard_keep {
                    if layer < ranking_qwen38::LAYERS {
                        for (expert, rate) in rates.iter_mut().enumerate() {
                            if !keep.allows(layer, expert) {
                                *rate = 0.0;
                            }
                        }
                    }
                }
                if rates.iter().any(|&rate| rate > 0.0) {
                    self.group.seed_scores(layer, &rates)?;
                }
            }
        }
        let (slots, held) = self.group.slots()?;
        let banks = |layer: usize| -> Option<Banks> {
            // (a layer to be locked has its pages read by the locking, which a hint would only compete with)
            if self.locked_layers.contains(&layer) || self.lock_pending.contains(&layer) || (layer >= self.weights.shape.layers && !self.weights.drafter) {
                return None;
            }
            let banks = Self::host_banks(&self.weights, layer).ok()?;
            if banks.iter().any(|bank| bank.is_empty() || bank.len() % experts != 0) {
                return None;
            }
            Some(Banks { start: banks.map(|bank| bank.as_ptr() as usize), bytes: banks.map(|bank| bank.len() / experts) })
        };
        let memory = self.weights.host_memory_bytes;
        let budget = crate::host::within_free(u64::MAX, 0, crate::host::prefetch_available_bytes(), memory);
        let ranked: Vec<(usize, usize)> = match hard_keep {
            Some(keep) => prior
                .ranked()
                .into_iter()
                .filter(|&(layer, expert)| layer >= ranking_qwen38::LAYERS || keep.allows(layer, expert))
                .collect(),
            None => prior.ranked(),
        };
        let hints = routes::plan_hints(&ranked, 0, budget, &banks);
        Ok(WarmStart { slots, held, swapped: self.group.swapped_experts()?, hints })
    }

    /// One bounded step of filling the expert slots by the scores a warm start set, never waiting for its copies.
    pub fn warm_fill(&mut self, max_swaps: u64) -> Result<WarmFill> {
        let (pending, slots, held) = self.group.refresh_slots(max_swaps)?;
        Ok(WarmFill { pending, slots, held, swapped: self.group.swapped_experts()? })
    }

    /// Let the GPU assist from the page-locked banks: CUDA starts at zero, HIP at the cap, unless a level is held explicitly. The plans mapped
    /// (none, and nothing is tuned, when no bank is page-locked). Called again as layers are locked, it maps those that are new at the level in force.
    pub(super) fn start_assist(&mut self) -> Result<u64> {
        let cap = crate::gpu::Backend::assist_cap();
        // On CUDA the level is the most distinct experts a layer's pass may miss for the GPU to take them all over the bus (with more, the CPU
        // takes them all: staging costs the GPU about 95 us an expert, in series, where the CPU computes a layer's misses in parallel). CUDA
        // starts at CUDA_ASSIST and requires two consecutive rounds' confirmed 3% saving before adopting another level.
        // STRAYDOG_ASSIST=N holds the level at N on any build (0: every missed route to the CPU; the cap, 8, is the most). A CUDA build's MTP draft
        // layer takes none of it (hybrid_level in gpu/resident_moe.hpp).
        // (STRAYDOG_PIPELINE_ASSIST: the level the pipeline and `freeze` hold, which no tuner chooses there)
        let held = if self.pipeline.frozen_slots() { self.pipeline.assist() } else { None };
        let named = std::env::var("STRAYDOG_ASSIST").ok();
        let forced = held.or_else(|| named.as_deref().and_then(|value| value.parse::<u32>().ok())).map(|value| value.min(cap));
        // An unset STRAYDOG_ASSIST leaves the level to the tuner on an AMD build and on two NVIDIA GPUs; one NVIDIA GPU holds CUDA_ASSIST
        // unless STRAYDOG_ASSIST=tune asks for the tuner ([`assist_tuned`]).
        let devices = if self.group.split().is_some() { 2 } else { 1 };
        let fixed = forced.or_else(|| (!assist_tuned(cfg!(feature = "cuda"), devices, named.as_deref())).then_some(CUDA_ASSIST.min(cap)));
        let first = fixed.unwrap_or(if cfg!(feature = "cuda") { CUDA_ASSIST.min(cap) } else { cap });
        let level = self.assist.as_ref().map_or(first, assist::Tuner::level);
        let mapped = self.group.enable_assist(level)?;
        if mapped > 0 && self.assist.is_none() {
            let levels = if fixed.is_some() { Vec::new() } else { assist::levels(cap) };
            self.assist = Some(if cfg!(feature = "cuda") { assist::Tuner::new_cuda(levels, first) } else { assist::Tuner::new(levels, first) });
        }
        self.assist_mapped = mapped;
        Ok(mapped)
    }

    /// The page locks for `layers`, to be taken one layer at a time ([`BankLocks::lock_next`]).
    pub(super) fn lock_job(&self, layers: &[usize]) -> Result<BankLocks> {
        self.lock_job_reading(layers, self.lock_mode == LockMode::Copy)
    }

    /// [`Model::lock_job`] whose banks can be read from their files (`reading`: the copy mode's turns and the host tier's read them).
    pub(super) fn lock_job_reading(&self, layers: &[usize], reading: bool) -> Result<BankLocks> {
        self.refresh_kv_ahead();
        let mut planned = Vec::with_capacity(layers.len());
        for &layer in layers {
            let bank = |role: &str| -> Result<crate::banks::Bank> {
                let name = format!("blk.{layer}.ffn_{role}_exps.weight");
                let bank = self.weights.mapped_bank(&name)?;
                // (the copy mode reads each bank's copy from its file, as the host tier does its experts')
                Ok(if reading { bank.reading(self.weights.bank_file(&name)?) } else { bank })
            };
            planned.push((layer, [bank("gate")?, bank("up")?, bank("down")?]));
        }
        let job = BankLocks::new(planned, self.group.host_ordinal(), crate::host::lock_kept_free(self.weights.host_memory_bytes))
            .tied_to(self.lock_halt.clone(), self.kv_ahead.clone()).remembering(self.lock_refusal.clone()).marking(self.registered.clone());
        // (a GPU that cannot register the read-only mapping is not asked to: each layer's turn copies its banks, and checks the copies)
        Ok(match self.lock_mode {
            LockMode::Register => job,
            LockMode::Copy => job.copying(std::sync::Arc::new(PinnedMemory { ordinal: self.group.host_ordinal() })),
        })
    }

    /// The layers a start planned to page-lock, as a plan to take layer by layer behind "ready" ([`BankLocks::lock_next`], then
    /// [`Model::banks_locked`] for each, then [`Model::banks_lock_ended`]): none for a model that has none to lock. With an earlier run's counts
    /// (`prior`) the layers the host ran most routes of come first, since locking a layer lets the GPU take some of its absent routes from the CPU;
    /// without, they keep the order the plan had (from the last layer).
    pub fn bank_locks(&mut self, prior: Option<&Routes>) -> Option<BankLocks> {
        self.locks_planned = true;
        if self.lock_pending.is_empty() || self.locking {
            return None;
        }
        if let Some(prior) = prior.filter(|prior| prior.total() > 0) {
            crate::banks::order_by_host_routes(&mut self.lock_pending, |layer| prior.host_routes(layer));
            // The host tier: where the budget holds fewer than every layer, the most routed experts of every layer in its place ([`host_tier_on`]).
            if host_tier_on() && self.tier_sizes.len() == self.weights.shape.layers && self.tier_expert.len() == self.weights.shape.layers {
                // (each expert at what its tier copy takes, the blocks around it with it: the tier stays within the budget it was given)
                let expert_bytes = self.tier_expert.clone();
                // (ranked by the routes that went to the host, not all of them: an expert VRAM's slots hold is neither the CPU's to read in a
                // decode nor a prompt's to move, and a tier of the most routed overall held copies of those; the two tiers apart, as the
                // expert store keeps them, experts.rs)
                let hard_keep = self.expert_keep.as_ref().filter(|k| k.is_hard());
                if let Some(chosen) = crate::banks::tier_within(&self.tier_sizes, &expert_bytes, self.weights.shape.experts, self.tier_budget,
                                                                &|layer, expert| {
                                                                    if hard_keep.is_some_and(|k| layer < ranking_qwen38::LAYERS && !k.allows(layer, expert)) {
                                                                        0
                                                                    } else {
                                                                        prior.host_used(layer, expert)
                                                                    }
                                                                }) {
                    let mut layers: Vec<usize> = (0..self.weights.shape.layers).filter(|layer| !chosen[*layer].is_empty()).collect();
                    crate::banks::order_by_host_routes(&mut layers, |layer| prior.host_routes(layer));
                    let experts: usize = chosen.iter().map(Vec::len).sum();
                    eprintln!("Straydog host tier: {experts} experts of {} layers to copy behind ready, {:.1} GiB, in place of {} whole layers",
                              self.weights.shape.layers, chosen.iter().zip(&expert_bytes).map(|(list, bytes)| list.len() as u64 * bytes).sum::<u64>() as f64 / (1u64 << 30) as f64,
                              self.lock_pending.len());
                    let memory: std::sync::Arc<dyn crate::banks::HostMemory> = std::sync::Arc::new(PinnedMemory { ordinal: self.group.host_ordinal() });
                    match self.lock_job_reading(&layers, true) {
                        Ok(job) => {
                            self.lock_pending = layers;
                            self.locking = true;
                            self.tier_chosen = Some(chosen.clone());
                            return Some(job.tiering(memory, chosen, self.weights.shape.experts));
                        }
                        Err(error) => eprintln!("WARN Straydog host tier: none made ({error}); whole layers instead"),
                    }
                }
            }
        }
        match self.lock_job(&self.lock_pending) {
            Ok(job) => {
                self.locking = true;
                Some(job)
            }
            Err(error) => {
                eprintln!("WARN Straydog host banks: no layer is page-locked ({error})");
                self.lock_pending.clear();
                None
            }
        }
    }

    /// Each GPU's ordinal, allocated bytes and budget, in the group's order.
    pub fn vram_budgets(&self) -> Result<Vec<(usize, u64, u64)>> {
        self.group.backends.iter().map(|backend| backend.memory().map(|(used, budget)| (backend.ordinal, used, budget))).collect()
    }

    /// The free memory of the group's `index`th GPU, other programs' share counted out.
    pub fn vram_free(&self, index: usize) -> Result<u64> {
        self.group.backends.get(index).ok_or("no such Straydog GPU")?.free_bytes()
    }

    /// Under STRAYDOG_VRAM_DIAGNOSTIC=1: the group's `index`th GPU's allocations by what holds them ([`crate::gpu::Backend::memory_items`]).
    pub fn vram_items(&self, index: usize) -> Result<Vec<(String, u64, u64)>> {
        self.group.backends.get(index).ok_or("no such Straydog GPU")?.memory_items()
    }

    /// The free memory or signed Windows process-budget headroom of this GPU.
    pub fn vram_headroom(&self, index: usize) -> Result<(i64, bool)> {
        self.group.backends.get(index).ok_or("no such Straydog GPU")?.headroom()
    }

    /// Raise the group's `index`th GPU's budget to `budget`, its expert slots placed again at what fits ([`crate::gpu::Backend::raise_budget`]):
    /// the slots before and after.
    pub fn raise_vram(&mut self, index: usize, budget: u64) -> Result<(u64, u64)> {
        self.group.backends.get_mut(index).ok_or("no such Straydog GPU")?.raise_budget(budget)
    }

    /// Resize this GPU's expert pool between requests, preserving the fixed model state.
    pub fn resize_vram(&mut self, index: usize, budget: u64) -> Result<(u64, u64)> {
        self.group.backends.get_mut(index).ok_or("no such Straydog GPU")?.resize_budget(budget)
    }

    /// The layers that memory freed since the start's plan ([`Model::plan_host_banks`]) has room for: a program that let go of its memory, or a
    /// previous worker that still held its banks when the start looked (RTX 4060, 63.6 GiB: 38 of 48 layers planned with 33.1 GiB available).
    /// Planned as the start's are, within the lock budget and what the commit left allows (`host::lockable`), each layer leaving the margin and
    /// the K/V still to grow ([`crate::banks::locking_room`]) of the memory available now; taken the same way, behind the requests. The layers
    /// the host ran most routes of (`prior`, asked only when a layer fits) come first. None while a plan is out, before the start's was, and while
    /// not one more layer fits; a line in the log says what was planned and why.
    pub fn more_bank_locks(&mut self, prior: impl FnOnce(&Model) -> Option<Routes>) -> Option<BankLocks> {
        if !self.partial || !self.locks_planned || self.locking || self.bank_failure.is_some() || self.locked_layers.len() >= self.weights.shape.layers {
            return None;
        }
        // (the runtime refused the first layer of a plan with nothing locked: it would refuse the first of this one, and again after every request)
        match self.lock_refusal.blocks_more(self.locked_layers.len(), crate::host::available_bytes()) {
            Some(why) => {
                if !std::mem::replace(&mut self.refusal_told, true) {
                    eprintln!("Straydog host banks: no more layers are planned to be page-locked: the first layer's turn was refused with none locked ({why})");
                }
                return None;
            }
            // (the memory has grown by a layer's banks since, or nothing was refused: a refusal that comes later is told as its own)
            None => self.refusal_told = false,
        }
        // (what a layer-order pass gave back comes back first, by its own measure: the plan below keeps far more free than a pass leaves)
        if let Some(job) = self.pass_relock() {
            return Some(job);
        }
        // (a host tier's layers are not locked whole behind the requests: the tier holds what the budget did, and a whole lock beside it
        // would hold its experts twice; what its locking left of it is made behind the requests instead)
        if self.tier_chosen.is_some() {
            return self.tier_more(prior);
        }
        let sizes = (0..self.weights.shape.layers)
            .map(|layer| Self::host_banks(&self.weights, layer).map(|banks| banks.iter().map(|bank| bank.len() as u64).sum::<u64>()))
            .collect::<Result<Vec<_>>>().ok()?;
        let memory = self.weights.host_memory_bytes;
        let locked = self.locked_layers.iter().map(|&layer| sizes[layer]).sum::<u64>();
        let pinned = self.pinned_now.load(std::sync::atomic::Ordering::Relaxed);
        let by_memory = lock_budget(memory, sizes.iter().sum(), pinned).saturating_sub(locked);
        // (and within the GPUs' view of host memory the start planned for: banks::visible_lock_cap)
        let mut budget = by_memory.min(crate::host::lockable(memory, 0)).min(self.visible_cap.saturating_sub(locked));
        let mut left: Vec<usize> = (0..self.weights.shape.layers).rev().filter(|layer| sizes[*layer] > 0 && !self.locked_layers.contains(layer)).collect();
        self.refresh_kv_ahead();
        let (margin, kv_ahead) = (crate::host::lock_kept_free(memory), self.kv_ahead.load(std::sync::atomic::Ordering::Relaxed));
        let available = crate::host::available_bytes();
        // (the least of them first: on most requests' ends nothing fits, and the routes are not asked for)
        let least = left.iter().map(|&layer| sizes[layer]).min()?;
        if least > budget || crate::banks::locking_room(available, least, margin, kv_ahead).is_err() {
            return None;
        }
        if let Some(prior) = prior(self).filter(|prior| prior.total() > 0) {
            crate::banks::order_by_host_routes(&mut left, |layer| prior.host_routes(layer));
        }
        let mut room = available;
        let mut layers = Vec::new();
        for layer in left {
            if sizes[layer] > budget || crate::banks::locking_room(room, sizes[layer], margin, kv_ahead).is_err() {
                break;
            }
            budget -= sizes[layer];
            room -= sizes[layer];
            layers.push(layer);
        }
        if layers.is_empty() {
            return None;
        }
        let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
        eprintln!("Straydog host banks: {} more of {} layers planned to be page-locked behind the requests, {}, with {} available ({} kept free, K/V to \
                   grow {}); {} locked already", layers.len(), self.weights.shape.layers, gib(available - room), gib(available), gib(margin), gib(kv_ahead), self.locked_layers.len());
        // (a give-back's halt was for the plan it stopped)
        self.lock_halt = Default::default();
        let job = match self.lock_job(&layers) {
            Ok(job) => job,
            Err(error) => {
                eprintln!("WARN Straydog host banks: no more layers are page-locked ({error})");
                return None;
            }
        };
        self.lock_pending = layers;
        self.locking = true;
        Some(job)
    }

    /// Behind a request, with a host tier: the layers of it the start chose that no locking has made (it stopped short, with too little memory
    /// available then), made now as far as the memory available leaves room beside what is kept free and the K/V still to grow, and the GPUs'
    /// view of host memory beside what is tiered and locked ([`crate::banks::tier_more_within`]). What a layer-order pass gave back is
    /// [`Model::pass_relock`]'s. None where nothing is left or nothing fits: the next request's end asks again. Before, a tier that stopped
    /// short stayed so for the run (an RTX 4060 PC with 63.5 GiB, 0.1.14: 9 of the 29 layers planned, 4.4 of 19.7 GiB).
    pub(super) fn tier_more(&mut self, prior: impl FnOnce(&Model) -> Option<Routes>) -> Option<BankLocks> {
        let chosen = self.tier_chosen.clone()?;
        let made: HashSet<usize> = self.tiers.iter().map(crate::banks::ExpertTier::layer).collect();
        let mut layers: Vec<usize> = (0..chosen.len())
            .filter(|layer| !chosen[*layer].is_empty() && !made.contains(layer) && !self.pass_given.contains(layer) && !self.lock_pending.contains(layer))
            .collect();
        if layers.is_empty() {
            return None;
        }
        if let Some(prior) = prior(self).filter(|prior| prior.total() > 0) {
            crate::banks::order_by_host_routes(&mut layers, |layer| prior.host_routes(layer));
        }
        let left = layers.iter().map(|&layer| self.relock_bytes(layer).map(|bytes| (layer, bytes))).collect::<Result<Vec<_>>>().ok()?;
        let memory = self.weights.host_memory_bytes;
        let held = self.locked_layers.iter()
            .map(|&layer| Self::host_banks(&self.weights, layer).map(|banks| banks.iter().map(|bank| bank.len() as u64).sum::<u64>()).unwrap_or(0))
            .sum::<u64>() + self.tiers.iter().map(crate::banks::ExpertTier::bytes).sum::<u64>();
        // (within the GPUs' view of host memory the start planned for, banks::visible_lock_cap, and what the commit left allows)
        let visible = self.visible_cap.saturating_sub(held).min(crate::host::lockable(memory, 0));
        self.refresh_kv_ahead();
        let (margin, kv_ahead) = (crate::host::lock_kept_free(memory), self.kv_ahead.load(std::sync::atomic::Ordering::Relaxed));
        let available = crate::host::available_bytes();
        let layers = crate::banks::tier_more_within(&left, visible, available, margin, kv_ahead);
        if layers.is_empty() {
            return None;
        }
        let bytes = left.iter().filter(|(layer, _)| layers.contains(layer)).map(|(_, bytes)| bytes).sum::<u64>();
        let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
        eprintln!("Straydog host tier: {} of its {} layers not made yet planned behind the requests, {}, with {} available ({} kept free, K/V to grow {}); \
                   {} made already", layers.len(), left.len(), gib(bytes), gib(available), gib(margin), gib(kv_ahead), made.len());
        // (a give-back's halt was for the plan it stopped)
        self.lock_halt = Default::default();
        let job = match self.lock_job_reading(&layers, true) {
            Ok(job) => job.tiering(std::sync::Arc::new(PinnedMemory { ordinal: self.group.host_ordinal() }), chosen, self.weights.shape.experts),
            Err(error) => {
                eprintln!("WARN Straydog host tier: its layers not made yet are not made ({error})");
                return None;
            }
        };
        self.lock_pending = layers;
        self.locking = true;
        Some(job)
    }

    /// A layer whose banks were page-locked and checked against the file's tree ([`BankLocks::lock_next`]), taken under the model's lock: its locks
    /// are the device's from here (released when the model ends), its banks are mapped for the GPU's assist, which the tuner then times anew,
    /// and a warm start no longer plans the OS's reads of its pages. The plans the GPU can read now.
    pub fn banks_locked(&mut self, mut locked: Locked) -> Result<u64> {
        if self.lock_halt.load(std::sync::atomic::Ordering::SeqCst) {
            // (its locks were given back to a request while this layer's turn ran: the layer is let go, not taken)
            // SAFETY: the model keeps its weights mapped.
            unsafe { locked.unlock() };
            return Err("its page locks were given back to a K/V growth".into());
        }
        let layer = locked.layer;
        if let Some(tier) = locked.take_tier() {
            // A layer's tier (the host tier): its most routed experts' checked copies, which every device's plan of the layer reads in place of
            // the mapping for those experts. The layer is not locked: the assist, the give-back and the early launches take it as unlocked.
            let (pointers, held) = (tier.pointers(self.weights.shape.experts), tier.held(self.weights.shape.experts));
            let gate = locked.gate_address();
            // (held before any device reads it: a device that took it before another refused keeps reading it, so it is never freed here)
            self.tiers.push(tier);
            for backend in &mut self.group.backends {
                backend.set_tier(gate, Some(&pointers))?;
            }
            self.lock_pending.retain(|pending| *pending != layer);
            self.pass_given.retain(|given| *given != layer);
            // Nothing reads the mapping's pages of the tier's experts from here (the devices read the tier): out of the working set, where they
            // held those experts a second time and kept the memory the tier's next layers need from being available. An RTX 4060 PC with 63.5 GiB
            // (0.1.14, the tier made behind three requests): the CPU's routes took every bank's pages into a working set of 24.2, then 38.0 GiB,
            // and the locking stopped at 9 of the 29 layers planned, 4.4 of 19.7 GiB, with 7.5 GiB available (7.9 kept free).
            let ranges = crate::banks::tiered_ranges(&Self::host_banks(&self.weights, layer)?, self.weights.shape.experts, &held);
            let asked = ranges.iter().map(|(_, bytes)| *bytes as u64).sum::<u64>();
            let fell = crate::host::leave_working_set(&ranges);
            self.tier_left = (self.tier_left.0 + asked, self.tier_left.1 + fell);
            return Ok(self.assist_mapped);
        }
        let copied = locked.is_copy();
        if let Some(copy) = locked.take_copy() {
            // The layer's banks are page-locked copies, checked: every device's plan of the layer reads them (one copy for all) from here, and the assist
            // below maps them. The mapping is registered nowhere.
            let banks = Self::host_banks(&self.weights, layer)?;
            self.copies.take_over(&mut self.group, banks, copy)?;
        } else {
            for bank in Self::host_banks(&self.weights, layer)? {
                self.group.adopt_host(bank);
            }
        }
        self.lock_pending.retain(|pending| *pending != layer);
        self.pass_given.retain(|given| *given != layer);
        self.locked_layers.push(layer);
        self.count_in_place();
        let before = self.assist_mapped;
        let mapped = self.start_assist()?;
        // (a copy the runtime would not map for the GPU is a locked layer that assists nothing, and its prompts gather it through the CPU: say so for that
        // layer alone, the one whose turn did not add a mapped plan, since nothing else shows it)
        if copied && mapped <= before {
            eprintln!("WARN Straydog host banks: layer {layer}'s page-locked copy could not be mapped for the GPU's assist ({mapped} of {} locked layers are mapped); \
                       the GPU takes no routes from it and the CPU gathers its experts for a prompt", self.locked_layers.len());
        }
        // (what a round measured was of the layers locked then)
        if self.assist_tuning() {
            self.assist_restart("banks_locked", Some((before, mapped)))?;
        }
        Ok(mapped)
    }

    /// How many layers' banks are page-locked and mapped for the GPU's assist now.
    pub fn locked_layers(&self) -> usize {
        self.locked_layers.len()
    }

    /// The locking behind "ready" is over, with every layer taken or not (`failure`: a bank did not match the file's tree, which ends the model's
    /// service): what is left is left to the page cache, and the working set's limit, which follows what is free, is kept from here on.
    pub fn banks_lock_ended(&mut self, failure: Option<String>) {
        self.lock_pending.clear();
        self.locking = false;
        if failure.is_some() {
            self.bank_failure = failure;
        }
        let (asked, fell) = std::mem::take(&mut self.tier_left);
        if asked > 0 && cfg!(windows) {
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            eprintln!("Straydog host tier: the mapping's pages of its new layers' experts left the working set, {:.1} GiB asked, the working set {:.1} GiB \
                       less; {} of its layers made", gib(asked), gib(fell), self.tiers.len());
        }
        self.hold_banks();
        if let Some(view) = self.host_view() {
            eprintln!("Straydog host banks: the locking over, {view}");
        }
        // (the layers left unlocked are read into memory behind the requests, before their faults would read them one at a time)
        self.read_back_banks("after the locking");
    }

    /// What the GPUs' view of host memory holds now (Windows, CUDA: DXGI's NON_LOCAL group, which page-locked memory the GPU reads is charged
    /// to): the page-locked bytes the process holds of it, against what it may reserve and the cap the plan locked within
    /// ([`crate::banks::visible_lock_cap`]), of the device with the least room. None where Windows gives no such figure. For the log, at the end
    /// of the locking and with a failure: past what may be reserved, the GPU's work fails as an illegal memory access.
    pub fn host_view(&self) -> Option<String> {
        let gib = |bytes: u64| format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64);
        let (ordinal, (usage, budget, reservable)) = self.group.ordinals().into_iter()
            .filter_map(|ordinal| crate::gpu::host_visible(ordinal).map(|view| (ordinal, view)))
            .filter(|(_, (_, _, reservable))| *reservable > 0)
            .min_by_key(|(_, (usage, _, reservable))| reservable.saturating_sub(*usage))?;
        let cap = if self.visible_cap == u64::MAX { "none".to_string() } else { gib(self.visible_cap) };
        Some(format!("the GPU's view of host memory (GPU {ordinal}) holds {} page-locked of {} reservable (budget {}); the banks' cap {cap}",
                     gib(usage), gib(reservable), gib(budget)))
    }

    /// Count the bytes of the banks page-locked in place (the locked layers that are not held as copies) for the working set's limit.
    pub(super) fn count_in_place(&mut self) {
        let bytes: u64 = self.locked_layers.iter().filter(|layer| !self.copies.holds(**layer))
            .filter_map(|&layer| Self::host_banks(&self.weights, layer).ok()).map(|banks| banks.iter().map(|bank| bank.len() as u64).sum::<u64>()).sum();
        self.in_place_now.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Keep the working set's limit ([`crate::host::keep_resident`]) from here on, now and as memory moves. It comes once the banks that are to be
    /// locked are: locked pages are not trimmed, but the mapped pages around them are, and a limit that came first would have trimmed what
    /// the locking reads next.
    pub(super) fn hold_banks(&mut self) {
        let pinned = self.pinned_now.load(std::sync::atomic::Ordering::Relaxed);
        crate::host::keep_resident(self.weights.host_memory_bytes, pinned, self.banks_bytes, self.in_place_now.load(std::sync::atomic::Ordering::Relaxed));
        self.memory_watch.allow_quota();
    }

    /// The working set's limit for what is pinned now, at once, once it is kept at all ([`Self::hold_banks`]); before that the locking's own
    /// limit comes when it ends.
    pub(super) fn keep_working_set(&self) {
        if self.memory_watch.quota_allowed() {
            let pinned = self.pinned_now.load(std::sync::atomic::Ordering::Relaxed);
            crate::host::keep_resident(self.weights.host_memory_bytes, pinned, self.banks_bytes, self.in_place_now.load(std::sync::atomic::Ordering::Relaxed));
        }
    }

    /// Page-lock every layer the start planned, here and now, as the worker does behind "ready" (for what is not served: examples and tools).
    pub fn lock_banks_now(&mut self) -> Result<()> {
        let Some(mut job) = self.bank_locks(None) else { return Ok(()) };
        let mut failure = None;
        // SAFETY: the plan is of this model's own weights, which it keeps mapped.
        while let Some(next) = unsafe { job.lock_next() } {
            match next {
                Ok(locked) => {
                    self.banks_locked(locked)?;
                }
                Err(stop) => {
                    eprintln!("Straydog host banks: locking stopped because {}", stop.message());
                    failure = matches!(stop, crate::banks::Stop::Unverified { .. }).then(|| stop.message());
                    break;
                }
            }
        }
        self.banks_lock_ended(failure.clone());
        failure.map_or(Ok(()), Err)
    }

    /// Whether a prompt batch's experts beyond the slots with the fewest rows go to the CPU (on unless STRAYDOG_PROMPT_CPU=0). Off, a
    /// partially resident prompt is computed alike from run to run; on, which experts go to the CPU depends on timing.
    pub fn prompt_share(&mut self, on: bool) -> Result<()> {
        self.group.prompt_share(on)
    }

    /// Tests only: page-lock the banks of `layers` whatever the commit left says (as the start does for the layers it can) and let the GPU
    /// assist from them. The plans mapped.
    #[doc(hidden)]
    pub fn lock_layers_for_test(&mut self, layers: &[usize]) -> Result<u64> {
        // (a layer already locked: registering its banks again would fail)
        let wanted: Vec<usize> = layers.iter().copied().filter(|layer| !self.locked_layers.contains(layer)).collect();
        let mut job = self.lock_job(&wanted)?;
        // SAFETY: the plan is of this model's own weights, which it keeps mapped.
        while let Some(next) = unsafe { job.lock_next() } {
            self.banks_locked(next.map_err(|stop| stop.message())?)?;
        }
        self.start_assist()
    }

    /// Tests only: a plan for `layers` to lock the way the worker does, off the model's thread ([`BankLocks::lock_next`], then
    /// [`Model::banks_locked`]).
    #[doc(hidden)]
    pub fn lock_job_for_test(&self, layers: &[usize]) -> Result<BankLocks> {
        self.lock_job(layers)
    }

    /// Tests only: the assist level of each next decode pass of one row, the last going on, in place of the tuner's rounds. The first is in
    /// force now.
    #[doc(hidden)]
    pub fn assist_script(&mut self, levels: &[u32]) -> Result<()> {
        let (first, rest) = levels.split_first().ok_or("an empty assist script")?;
        let tuner = self.assist.as_mut().ok_or("no layer is page-locked: there is no assist to script")?;
        self.group.set_assist_level(*first)?;
        tuner.set(*first);
        let routed = self.route_totals();
        self.assist_script = Some(AssistScript { next: rest.iter().copied().collect(), level: *first, routed, trace: Vec::new() });
        Ok(())
    }

    /// Tests only: the level each scripted pass ran at, its routes that the GPU assisted, that were on the GPU, and that the CPU ran, and the
    /// seconds of its layers.
    #[doc(hidden)]
    pub fn assist_trace(&self) -> Vec<(u32, [u64; 3], f64)> {
        self.assist_script.as_ref().map_or_else(Vec::new, |script| script.trace.clone())
    }

    /// The routes the GPUs have assisted, run themselves and left to the CPU so far.
    pub(super) fn route_totals(&self) -> [u64; 3] {
        let info = self.group.info().unwrap_or_default();
        ["assisted_experts", "gpu_experts", "cpu_experts"].map(|key| info[key].as_u64().unwrap_or(0))
    }

    /// A layer's mapped gate, up and down expert banks.
    pub(super) fn host_banks(weights: &Weights, layer: usize) -> Result<[&[u8]; 3]> {
        let bank = |role: &str| weights.raw(&format!("blk.{layer}.ffn_{role}_exps.weight"), 0, None).map(|raw| raw.0);
        Ok([bank("gate")?, bank("up")?, bank("down")?])
    }

    /// Partial residency, once the banks are authenticated: plan which whole layers to page-lock within the lock budget, and hand absent experts to
    /// the CPU engine. The locking is not done here: it reads the banks from the drive, a third of a start on a machine that locks most of them, and
    /// the worker does it behind "ready" ([`Model::bank_locks`]). The plan is made at the point it always was, before the expert slots are placed,
    /// so that what it leaves of the commit for the locks is out of what the slots' VRAM will take.
    pub(super) fn plan_host_banks(&mut self, pinned_state: u64) -> Result<()> {
        let sizes = (0..self.weights.shape.layers)
            .map(|layer| Self::host_banks(&self.weights, layer).map(|banks| banks.iter().map(|bank| bank.len() as u64).sum::<u64>()))
            .collect::<Result<Vec<_>>>()?;
        let tier_expert = (0..self.weights.shape.layers)
            .map(|layer| Self::host_banks(&self.weights, layer).map(|banks| crate::banks::tier_expert_bytes(banks.map(|bank| bank.len() as u64 / self.weights.shape.experts as u64))))
            .collect::<Result<Vec<_>>>()?;
        let banks_total = sizes.iter().sum();
        let (vram_used, vram_budget) = self.group.memory()?;
        let vram_room = vram_budget.saturating_sub(vram_used);
        let (by_memory, by_free) = (lock_budget(self.weights.host_memory_bytes, banks_total, pinned_state),
                                    crate::host::lockable(self.weights.host_memory_bytes, vram_room));
        // (Windows: what the GPUs may see of host memory beside the sequence state, the least of the GPUs')
        let reservable = if cfg!(windows) {
            self.group.ordinals().into_iter().filter_map(crate::gpu::host_visible).map(|(_, _, reservable)| reservable).min()
        } else {
            None
        };
        // (and beside what the devices page-lock after the start: the staging slots' mirror and the gather ahead's, at their largest)
        let besides = if reservable.is_some() { crate::banks::visible_besides(self.group.slot_bytes(), self.weights.shape.experts as u64, crate::gpu::gather_ahead_on()) } else { 0 };
        let by_visible = crate::banks::visible_lock_cap(reservable, pinned_state.saturating_add(besides));
        self.visible_cap = by_visible;
        let budget = by_memory.min(by_free).min(by_visible);
        // Whole layers from the last: reading went through those most recently, so they are the likeliest to be cached.
        let layers = crate::banks::layers_within(&sizes, budget);
        // What the start planned and why it planned no more, for a log that says where the CPU's experts are read from.
        let gib = |bytes: u64| if bytes == u64::MAX { "no bound".to_string() } else { format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64) };
        let planned = layers.iter().map(|layer| sizes[*layer]).sum::<u64>();
        // (what the plan kept free: host::lockable heeds STRAYDOG_KEEP_FREE)
        let free = crate::host::lock_kept_free(self.weights.host_memory_bytes);
        // (on Windows the commit, which locked memory and VRAM are charged to 1 to 1, can bind before the physical memory does)
        let commit = crate::host::commit_left();
        let why = if layers.len() == self.weights.shape.layers {
            "none left".to_string()
        } else if by_visible < by_memory.min(by_free) {
            format!("the GPUs' view of host memory allows {} (banks::visible_lock_cap: {} reservable less {} of sequence state, {} of the slots' \
                     and the gather ahead's mirrors and {} kept)",
                    gib(by_visible), gib(reservable.unwrap_or(0)), gib(pinned_state), gib(besides), gib(crate::banks::VISIBLE_KEPT))
        } else if by_memory <= by_free {
            format!("the lock budget of {} was used", gib(by_memory))
        } else if commit.is_some_and(|(available, commit)| commit < available) {
            format!("the commit left allows {} (host::lockable: less the VRAM slots to come and {} kept free)", gib(by_free), gib(free))
        } else {
            format!("the available memory allows {} (host::lockable: less {} kept free)", gib(by_free), gib(free))
        };
        let (available, commit) = match commit {
            Some((available, commit)) => (gib(available), format!(", commit left {}", gib(commit))),
            None => (crate::host::memory_note().map_or("unknown".to_string(), |(_, available, _)| gib(available)), String::new()),
        };
        // A GPU that cannot register host memory read-only cannot page-lock the read-only mapping in place (two RTX 3090s on Windows 10: every layer's lock
        // failed and none was ever locked): its layers are copied, once, into page-locked memory and the copies are checked. Decided here for every plan.
        let devices: Vec<(usize, Option<bool>)> = self.group.ordinals().into_iter().map(|ordinal| (ordinal, crate::gpu::host_registers_read_only(ordinal))).collect();
        let (mode, copy_why) = crate::banks::lock_mode(std::env::var(crate::banks::READ_ONLY_REGISTRATION_ENV).ok().as_deref(), &devices);
        self.lock_mode = mode;
        if let Some(copy_why) = copy_why {
            eprintln!("Straydog host banks: {copy_why}, so each layer's banks are page-locked as one verified copy in portable host memory, not in the model's mapping");
        }
        eprintln!("Straydog host banks: {} of {} layers planned to be page-locked behind ready, {} of {}; no more planned because {why}; lock_budget {}, \
                   lockable {}, visible {}, host memory {}, available {available}{commit}, VRAM slots to come {}", layers.len(), self.weights.shape.layers, gib(planned), gib(banks_total),
                  gib(by_memory), gib(by_free), gib(by_visible), gib(self.weights.host_memory_bytes), gib(vram_room));
        self.banks_bytes = banks_total;
        self.tier_budget = budget;
        self.tier_sizes = sizes.clone();
        self.tier_expert = tier_expert;
        self.lock_pending = layers;
        self.pinned_now.store(pinned_state, std::sync::atomic::Ordering::Relaxed);
        // Paging must be observed even while a request holds up bank locking. The quota alone waits for the locks.
        crate::host::watch_working_set(self.weights.host_memory_bytes, self.pinned_now.clone(), self.banks_bytes, self.in_place_now.clone(), &self.memory_watch);
        // (with nothing to lock the limit comes now; else when the locking is over: `Model::banks_lock_ended`)
        if self.lock_pending.is_empty() {
            self.hold_banks();
        }
        // The GPU reads a few absent experts per layer over PCIe while the CPU computes the rest, up to 5 of every 12 (expert_source), from the
        // banks that are page-locked, as they are locked ([`Model::banks_locked`]). On an R9700 at 6 GiB beside a Ryzen 5 7500F: 1 route
        // a layer 30.7 tokens/s, 2 33.7, 3 35.7, 4 36.7; a higher share than 5 in 12 holds the layers up (7 in 12: 33.7). CUDA takes two,
        // staged (sd_hybrid_assist). That is the most a layer is given: how many it is worth on this machine, the engine measures in decode
        // (crate::assist), from the most at the first layer locked.
        // Speed first (STRAYDOG_EXPERT_FLOOR, a router weight from 0 to 1): the CPU's routes below it are left out.
        if let Some(floor) = expert_floor()? {
            self.group.route_floor(floor)?;
            eprintln!("Straydog speed first: the CPU's routes below a router weight of {floor} are left out");
        }
        // A prompt batch's experts beyond the slots with the fewest rows go to the CPU while the bus streams the rest (resident_moe.hpp,
        // prompt_cpu_share). STRAYDOG_PROMPT_CPU=0 streams them all (a comparison's other side).
        if std::env::var("STRAYDOG_PROMPT_CPU").is_ok_and(|value| value == "0") {
            self.group.prompt_share(false)?;
            eprintln!("Straydog prompt batches: every expert beyond the slots streams over the bus (STRAYDOG_PROMPT_CPU=0)");
        }
        let cpu = self.cpu.as_ref().ok_or("Straydog partial residency has no CPU engine")?;
        cpu.watch_paging(&crate::host::PAGING)?;
        if let Some(second) = self.cpu_second.as_ref() {
            second.watch_paging(&crate::host::PAGING)?;
            self.group.attach_cpu_for(0, cpu)?;
            return self.group.attach_cpu_for(1, second);
        }
        self.group.attach_cpu(cpu)
    }

    /// Pin each complete decoder layer's operands after the residency preflight; with
    /// `register`, once the sequence state exists, also create the layers' native plans.
    pub(super) fn prepare_decoder(&mut self, context: u64, register: bool) -> Result<()> {
        for layer in self.weights.layers() {
            if self.group.parts() && (layer < self.weights.shape.layers || self.group.mtp_parts()) {
                for part in 0..2 {
                    // SAFETY of the borrow: operands point into the weights, which outlive the group.
                    let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(self.part_operands(layer, part)?) };
                    if register {
                        self.group.register_decoder_part(layer, part, &operands, context)?;
                    } else {
                        self.group.pin_part(part, &operands)?;
                    }
                }
                continue;
            }
            let prefix = format!("blk.{layer}.");
            let mut operands = self.hc_operands(&format!("{prefix}hc_attn"))?;
            let (names, norms): (&[&str], &[&str]) = if layer % 4 != 3 && layer < self.weights.shape.layers {
                (&["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_out.weight"],
                 &["ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight"])
            } else {
                (&["attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
                   "attn_output.weight"],
                 &["attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"])
            };
            for name in names {
                operands.push(self.q8_projection(&format!("{prefix}{name}"))?);
            }
            for name in norms {
                operands.push(self.vector(&format!("{prefix}{name}"), None)?);
            }
            operands.extend(self.hc_operands(&format!("{prefix}hc_ffn"))?);
            // SAFETY of the borrow: operands point into the weights, which outlive the group.
            let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(operands) };
            if register {
                self.group.register_decoder_layer(layer, &operands, context)?;
            } else {
                self.group.pin_layer(layer, &operands)?;
            }
        }
        Ok(())
    }

    // ---- state ----

    pub fn reset(&mut self) -> Result<()> {
        if let Some(failure) = &self.recovery_failure { return Err(failure.clone()); }
        if let Some(failure) = &self.layer_prefill_restore_failure { return Err(failure.clone()); }
        self.history.clear();
        self.final_hidden = None;
        if let Some(meta) = self.slots.get_mut(self.active_slot) {
            meta.planned_tokens = 0;
        }
        if self.paged_kv.is_some() {
            let active = self.active_slot;
            let slot_is_served_active = self
                .slots
                .get(active)
                .is_some_and(|m| m.status == SlotStatus::Active);
            let (snap, prev_table, patch) = {
                let alloc = self.paged_kv.as_mut().unwrap();
                let snap = alloc.snapshot();
                let prev_table = alloc.slot_table(active).to_vec();
                let patch = alloc.clear_slot_pages(active);
                if !slot_is_served_active && alloc.is_slot_active(active) {
                    // Warm-up or direct CLI call auto-admitted `active` outside `acquire_slot`;
                    // release its active flag & reservation on reset so subsequent `acquire_slot` succeeds.
                    alloc.cancel_active_slot(active);
                }
                (snap, prev_table, patch)
            };
            if let Some(patch) = patch {
                if let Err(err) = self.group.paged_kv_apply_patch(&patch, &prev_table) {
                    let alloc = self.paged_kv.as_mut().unwrap();
                    alloc.rollback(snap);
                    alloc.mark_slot_table_dirty(active);
                    return Err(err);
                }
            }
        }
        self.reset_dflash2(0)?;
        self.group.reset_state()
    }

    /// After a pass whose native wait was recovered. Past where the request resumed, the live sequence's state may be anything, and so may every
    /// checkpoint the request took and the parked sequence's copies: those are discarded. The checkpoints it found at or below where it resumed
    /// are as it found them (a request's passes write the K/V from where it resumed on, and a checkpoint's slot only when they take it), so they
    /// stay, and the longest is the live sequence again: the next request reads from there, not from its first token. On an RTX 4060 (8 GB), each
    /// timeout's next request read its whole conversation again, 22,452 to 65,379 tokens in 199 to 512 s.
    pub(super) fn recover_hybrid_wait(&mut self) -> Result<()> {
        let (reused, slots) = std::mem::take(&mut self.recoverable);
        let mut recovered = Ok(());
        let mut kept = IndexMap::new();
        for (kind, checkpoint) in std::mem::take(&mut self.checkpoints) {
            if checkpoint.tokens.len() <= reused && slots.contains(&checkpoint.slot) {
                kept.insert(kind, checkpoint);
                continue;
            }
            let released = self.release_checkpoint(checkpoint);
            recovered = recovered.and(released);
        }
        if let Some(parked) = self.parked.take() {
            let released = self.discard(parked);
            recovered = recovered.and(released);
        }
        self.mtp_kept = 0;
        // These vocabulary rows may not have reached the GPU. Let a later sequence
        // note them again instead of mistaking them for rows already installed.
        for token in self.draft_pending.drain(..) { self.draft_extras.remove(&token); }
        let reset = self.reset();
        recovered = recovered.and(reset);
        let longest = kept.iter().max_by_key(|(_, checkpoint)| checkpoint.tokens.len()).map(|(kind, _)| *kind);
        self.checkpoints = kept;
        if let (Ok(()), Some(kind)) = (&recovered, longest) {
            match self.resume_checkpoint(kind) {
                Ok(length) => eprintln!("Straydog: after the GPU wait timed out, the conversation is kept up to {length} tokens (its {kind} checkpoint)"),
                Err(error) => {
                    eprintln!("WARN Straydog: after the GPU wait timed out, the {kind} checkpoint could not be resumed ({error}); nothing is kept");
                    let reset = self.reset();
                    recovered = recovered.and(reset);
                }
            }
        }
        if recovered.is_err() || self.history.is_empty() {
            for (_, checkpoint) in std::mem::take(&mut self.checkpoints) {
                let released = self.release_checkpoint(checkpoint);
                recovered = recovered.and(released);
            }
        }
        if let Err(error) = recovered {
            let failure = format!("could not reset the GPU after its wait timed out: {error}; model state is unusable");
            self.recovery_failure = Some(failure.clone());
            return Err(failure);
        }
        Ok(())
    }
}
