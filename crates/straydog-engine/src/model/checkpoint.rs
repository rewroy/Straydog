use super::*;

/// Host-side metadata for a `SharedPaged` slot parked out of VRAM into a task-owned `Box<[u32]>` slab.
#[derive(Clone, Debug)]
pub struct ParkedSlotRecord {
    pub ticket: crate::paged_kv::ParkTicket,
    pub num_pages: usize,
    pub history: Vec<u32>,
    pub images: Vec<ImageSpan>,
    pub final_hidden: Option<Vec<f32>>,
    pub planned_tokens: usize,
    pub gpu_metas: Vec<crate::gpu::BackendParkedSlotMeta>,
}

impl Model {
    /// Let the warm-up behind "ready" be stopped in the middle of a pass: while `stop` is set and true, a prompt batch ends between two layers
    /// with [`WARM_STOPPED`] (and runs in spans of one layer for it to be seen, not four), instead of at its end. A request's own prefill
    /// never does (it is read between batches, [`Model::prefill_batches`]: a stopped batch would take the held sequence's state with it), so
    /// the warm-up sets this for its passes alone and clears it (`None`) before its [`Model::reset`], which takes back what a pass stopped
    /// half way leaves: the recurrent state (zeroed), `history` (not yet extended by the batch) and the K/V rows past it (read only at positions
    /// a sequence has written, as after any reset). Experts that reached the slots stay.
    pub fn set_warm_stop(&mut self, stop: Option<&'static std::sync::atomic::AtomicBool>) {
        self.warm_stop = stop;
    }

    /// Whether a prompt's last checkpoint may be taken inside a batch (for tests: the two ways side by side in one process).
    pub fn set_capture(&mut self, on: bool) {
        self.capture = on;
    }

    pub(super) fn save_checkpoint(&mut self, kind: &'static str) -> Result<()> {
        self.save_checkpoint_from(kind, self.history.len(), Saved::Device, None, None).map(|_| ())
    }

    /// [`Model::save_checkpoint`] of the sequence's first `length` tokens, its recurrent states from `saved` ([`Saved`]; `hidden`: a capture's
    /// last row before `length`, the row a prompt resuming there pairs its first token with; `captured_history`: a pre-captured MTP indexer
    /// rolling history taken at `length`, or `None` to sample it now). The slot it took.
    pub(super) fn save_checkpoint_from(&mut self, kind: &'static str, length: usize, saved: Saved, hidden: Option<Vec<f32>>,
                                       captured_history: Option<crate::group::Positions>) -> Result<usize> {
        let tokens = self.history[..length].to_vec();
        if kind == "root" {
            let had_different_root = self
                .checkpoints
                .get("root")
                .is_some_and(|root| root.tokens[..] != tokens[..]);
            if let Some(given_up) = keep_root_before(&mut self.checkpoints, |checkpoint| &checkpoint.tokens, &tokens) {
                self.release_checkpoint(given_up)?;
            }
            if had_different_root {
                if let Some(alloc) = self.paged_kv.as_mut() {
                    alloc.rename_checkpoint("root", ROOT_BEFORE);
                }
            }
        }
        if kind == "turn" {
            if let Some(turn) = self.checkpoints.shift_remove("turn") {
                if let Some(prior) = self.checkpoints.shift_remove("prior") {
                    self.release_checkpoint(prior)?;
                }
                self.checkpoints.insert("prior", turn);
                if let Some(alloc) = self.paged_kv.as_mut() {
                    alloc.rename_checkpoint("turn", "prior");
                }
            }
        }
        if kind == "mark" {
            // (the last mark becomes the one before it where the sequence still goes on from it; one the sequence has left is given up)
            if let Some(mark) = self.checkpoints.shift_remove("mark") {
                let before = self.checkpoints.shift_remove(MARK_BEFORE);
                let extends_mark = tokens.starts_with(&mark.tokens);
                let (kept, given_up) = if extends_mark { (Some(mark), before) } else { (before, Some(mark)) };
                if let Some(given_up) = given_up {
                    self.release_checkpoint(given_up)?;
                }
                if let Some(kept) = kept {
                    self.checkpoints.insert(MARK_BEFORE, kept);
                }
                if let Some(alloc) = self.paged_kv.as_mut() {
                    if extends_mark {
                        alloc.rename_checkpoint("mark", MARK_BEFORE);
                    } else {
                        alloc.unregister_checkpoint("mark");
                    }
                }
            }
        }
        let used: Vec<usize> =
            self.checkpoints.iter().filter(|(name, _)| **name != kind).map(|(_, checkpoint)| checkpoint.slot).collect();
        let slot = (0..CHECKPOINTS.len()).find(|slot| !used.contains(slot)).unwrap();
        let final_hidden = match saved {
            Saved::Device => {
                self.group.checkpoint(slot, true)?;
                // (inside a pipelined prompt, the row its last batch kept: a prompt resuming here pairs
                // its first token with it)
                match self.final_hidden.clone() {
                    None => self.kept_hidden()?,
                    hidden => hidden,
                }
            }
            Saved::Capture(capture_slot) => {
                self.group.adopt_capture(capture_slot, slot)?;
                hidden
            }
            Saved::Slot(from) => {
                self.group.clone_checkpoint(from, slot)?;
                hidden
            }
        };
        // (the MTP layer's alone: the target's layers resume at a block boundary and read none; after a capture its ring still holds the
        // inputs a resume at `length` reads, CAPTURE_TAIL, or was saved at the chunk boundary during a layer-order pass)
        let mtp = format!("blk.{}.", self.weights.shape.mtp_layer());
        let history = match captured_history {
            Some(history) => Some(history),
            None if self.mtp_active() => Some(self.group.save_history(length as u64, Some(&mtp))?),
            None => None,
        };
        if let Some(replaced) = self.checkpoints.insert(kind, Checkpoint { slot, tokens, final_hidden, history }) {
            self.release_checkpoint(replaced)?;
        }
        if let Some(alloc) = self.paged_kv.as_mut() {
            let num_pages = length.div_ceil(crate::paged_kv::PAGE_TOKENS);
            if num_pages > 0 {
                // Keep allocator checkpoint references aligned with live `self.checkpoints`.
                let live_names: Vec<String> = self.checkpoints.keys().map(|k| (*k).to_string()).collect();
                for stale in ["root", ROOT_BEFORE, "turn", "prior", "step", "mark", MARK_BEFORE] {
                    if !live_names.iter().any(|n| n == stale) {
                        alloc.unregister_checkpoint(stale);
                    }
                }
                if alloc.is_slot_active(self.active_slot)
                    && alloc.allocated_phys_pages(self.active_slot, length).len() >= num_pages
                {
                    alloc.register_checkpoint(kind, self.active_slot, num_pages)?;
                }
            }
        }
        Ok(slot)
    }

    /// Between two passes of a reply: a mark of the sequence where it has grown [`MARK_EVERY`] tokens past the last (or past the prompt),
    /// at the next position that is a multiple of four.
    pub(super) fn mark_reply(&mut self) -> Result<()> {
        if self.history.len() < self.mark_at || self.history.len() % 4 != 0 {
            return Ok(());
        }
        let started = Instant::now();
        self.mark_at = self.history.len() + MARK_EVERY;
        self.save_checkpoint("mark")?;
        self.metric_count("marks", 1);
        self.metric_add("mark_seconds", started.elapsed().as_secs_f64());
        let mut marked = self.last_metrics.get("marked_tokens").and_then(Value::as_array).cloned().unwrap_or_default();
        marked.push(json!(self.history.len()));
        self.last_metrics.insert("marked_tokens".into(), marked.into());
        Ok(())
    }

    /// Tests only: whether replies are marked as they grow.
    #[doc(hidden)]
    pub fn set_reply_marks(&mut self, on: bool) {
        self.reply_marks = on;
    }

    /// Free what a checkpoint holds besides its slot.
    pub(super) fn release_checkpoint(&mut self, checkpoint: Checkpoint) -> Result<()> {
        checkpoint.history.map_or(Ok(()), |history| self.group.release_positions(history))
    }

    /// Inside a pipelined prompt with the MTP layer: its last batch's last row, which only the
    /// MTP layer's device kept (None outside one or before its first batch).
    pub(super) fn kept_hidden(&mut self) -> Result<Option<Vec<f32>>> {
        if !self.mtp_active() || !self.deferred || self.mtp_kept == 0 {
            return Ok(None);
        }
        self.group.mtp_kept_row(self.mtp_kept).map(Some)
    }

    /// Park the live sequence whole: its positions from `from` (with the indexers' history) and
    /// its recurrent state (in `slot`). For the live sequence a restored one replaces, whose
    /// positions the restore overwrites at once.
    pub(super) fn park(&mut self, from: usize, slot: usize) -> Result<Parked> {
        let positions = self.save_positions(from, self.history.len(), true)?;
        if let Err(error) = self.group.checkpoint(slot, true) {
            let _ = self.group.release_positions(positions);
            return Err(error);
        }
        Ok(Parked { tokens: self.history.clone(), final_hidden: self.final_hidden.clone(), slot, history: None,
                    saved: vec![positions], covered: Some((from, self.history.len())), root: false, kept: false })
    }

    /// `group.save_positions` of `from..to`, with the room for the copy asked first: host memory (pageable, charged to the commit) for hundreds of MB to
    /// some GB. Where the system charges the commit (Windows) and what it has left is less than the copy and [`COPY_COMMIT_MARGIN`], or where it refuses the
    /// copy's memory ([`HOST_NO_MEMORY`]), locked layers are given back for it, newest first ([`Model::give_back`]), as for a K/V growth; with none left the
    /// error is [`HOST_NO_MEMORY`], which the caller survives by going without the copy.
    pub(super) fn save_positions(&mut self, from: usize, to: usize, history: bool) -> Result<Positions> {
        let wanted = to.saturating_sub(from) as u64 * self.group.position_bytes() + COPY_COMMIT_MARGIN;
        loop {
            let short = crate::host::commit_left().is_some_and(|(_, left)| left < wanted);
            let refused = if short {
                HOST_NO_MEMORY.to_string()
            } else {
                match self.group.save_positions(from as u64, to as u64, history) {
                    Err(error) if error.ends_with(HOST_NO_MEMORY) => error,
                    other => return other,
                }
            };
            if self.give_back(wanted, "a copy of the earlier conversation")?.is_none() {
                return Err(refused);
            }
        }
    }

    /// Park the live sequence as a prompt departs from it: its recurrent state (in `slot`) and its
    /// indexers' history now, while they are still its own; its positions only as the prompt
    /// (and later ones) would overwrite them ([`Model::protect`]).
    pub(super) fn depart(&mut self, slot: usize) -> Result<Parked> {
        let history = self.group.save_history(self.history.len() as u64, None)?;
        if let Err(error) = self.group.checkpoint(slot, true) {
            let _ = self.group.release_positions(history);
            return Err(error);
        }
        Ok(Parked { tokens: self.history.clone(), final_hidden: self.final_hidden.clone(), slot, history: Some(history),
                    saved: Vec::new(), covered: None, root: false, kept: false })
    }

    /// Free what a parked sequence holds (once nothing restores it).
    pub(super) fn discard(&mut self, parked: Parked) -> Result<()> {
        let mut result = Ok(());
        for positions in parked.saved.into_iter().chain(parked.history) {
            let released = self.group.release_positions(positions);
            if result.is_ok() {
                result = released;
            }
        }
        result
    }

    /// Put `parked` back as the live sequence's state: its copies lowest first (a pooled block two
    /// of them hold ends as the higher one has it; above the copies its positions are where it
    /// left them), then its indexers' history, its recurrent state.
    pub(super) fn restore(&mut self, parked: &mut Parked) -> Result<()> {
        if self.paged_kv.is_some() && !parked.tokens.is_empty() {
            self.ensure_paged_slot_writable(self.active_slot, 0, parked.tokens.len().min(self.context))
                .map_err(|e| e.to_string())?;
        }
        parked.saved.sort_by_key(|positions| positions.from);
        for positions in parked.saved.iter_mut().chain(parked.history.as_mut()) {
            self.group.restore_positions(positions)?;
        }
        self.group.checkpoint(parked.slot, false)
    }

    /// Before positions `from..to` are written: the parked sequence's state there copied out,
    /// what of it its coverage lacks (extended to multiples of four, but at its end), so the
    /// coverage stays one run. Every writer of positional state asks first: a prompt's whole
    /// range when it starts (from where it resumes, the MTP layer's pair before that, to its
    /// last possible output), then each prefill, decode, verification and draft its own.
    pub(super) fn protect(&mut self, from: usize, to: usize) -> Result<()> {
        let Some(parked) = &self.parked else { return Ok(()) };
        let end = parked.tokens.len();
        let (from, to) = (from / 4 * 4, to.min(end));
        if from >= to {
            return Ok(());
        }
        let to = to.next_multiple_of(4).min(end);
        let pieces = match parked.covered {
            None => vec![(from, to)],
            Some((low, high)) => [(from, low), (high, to)].into_iter().filter(|(a, b)| a < b).collect(),
        };
        if pieces.is_empty() {
            return Ok(());
        }
        let grown = parked.covered.map_or((from, to), |(low, high)| (low.min(from), high.max(to)));
        if (grown.1 - grown.0) as u64 * self.group.position_bytes() > self.park_budget {
            // Its copies would outgrow the budget: the parked sequence is dropped, overwritten.
            let parked = self.parked.take().unwrap();
            return self.discard(parked);
        }
        let started = Instant::now();
        let mut saved = Vec::new();
        for (low, high) in &pieces {
            match self.save_positions(*low, *high, false) {
                Ok(positions) => saved.push(positions),
                Err(error) => {
                    // (the coverage stays as it was: nothing writes past it)
                    for positions in saved {
                        let _ = self.group.release_positions(positions);
                    }
                    if error.ends_with(HOST_NO_MEMORY) {
                        // No memory to keep the parked sequence's positions that the prompt overwrites: it is dropped, as when its copies would outgrow the budget.
                        eprintln!("Straydog: the earlier conversation is dropped, there is no host memory to keep the part of it that this request overwrites");
                        let parked = self.parked.take().unwrap();
                        return self.discard(parked);
                    }
                    return Err(error);
                }
            }
        }
        let parked = self.parked.as_mut().unwrap();
        parked.covered = Some(grown);
        parked.saved.extend(saved);
        let copied: usize = pieces.iter().map(|(low, high)| high - low).sum();
        self.metric_count("park_copied_positions", copied as u64);
        self.metric_add("park_seconds", started.elapsed().as_secs_f64());
        Ok(())
    }

    /// Whether parking the live sequence from `from` fits the host budget.
    /// Disabled under `SharedPaged` KV (B3): multi-slot VRAM + CoW refcounted checkpoints already
    /// preserve concurrent conversations and prefixes, whereas legacy continuous-KV `depart`/`park`
    /// would snapshot newly overwritten tail pages after `acquire_slot` released the old tail.
    pub(super) fn parkable(&self, from: usize) -> bool {
        if self.paged_kv.is_some() {
            return false;
        }
        let count = self.history.len().saturating_sub(from);
        count >= PARK_MINIMUM && count as u64 * self.group.position_bytes() <= self.park_budget
    }

    /// Before `tokens` overwrite the live sequence. A parked sequence the prompt resumes further
    /// than the live one (it continues the parked sequence, or one of its checkpoints, past what
    /// it shares with the live one) becomes the live sequence again, the live one parked in its
    /// place when long. Otherwise a long live sequence the prompt departs from is parked; or the
    /// parked one takes the positions the prompt will overwrite below its own.
    pub(super) fn park_or_restore(&mut self, tokens: &[u32]) -> Result<Option<&'static str>> {
        let limit = tokens.len() - 1;
        let live = shared(&self.history, &tokens[..limit]);
        if let Some(parked) = &self.parked {
            let back = shared(&parked.tokens, &tokens[..limit]);
            let resumable = back == parked.tokens.len()
                || self.checkpoints.values().any(|checkpoint| {
                    let position = checkpoint.tokens.len();
                    position > live && position <= back && checkpoint.tokens[..] == tokens[..position]
                });
            // Below its lowest saved position the live sequence must hold the parked tokens.
            let common = shared(&self.history, &parked.tokens);
            if back > live && resumable && common >= parked.from() {
                let mut parked = self.parked.take().unwrap();
                let (root, kept) = (parked.root, parked.kept);
                let slot = if parked.slot == PARK_SLOTS[0] { PARK_SLOTS[1] } else { PARK_SLOTS[0] };
                // The live sequence whole over what the restore overwrites: from the lowest copy too
                // (the same tokens below `common`, but perhaps not the same bits once rewritten), or
                // not at all when that does not fit the budget.
                let from = common.min(parked.from());
                let swapped = if self.parkable(common) && self.parkable(from) {
                    match self.park(from, slot) {
                        Ok(swapped) => Some(swapped),
                        Err(error) if error.ends_with(HOST_NO_MEMORY) => {
                            // (no memory to keep the live sequence beside the parked one it gives way to: it is overwritten, as when it does not fit the budget)
                            eprintln!("Straydog: the live conversation is not kept, there is no host memory for a copy of it");
                            None
                        }
                        Err(error) => {
                            // (nothing overwritten yet: the parked sequence stays parked)
                            self.parked = Some(parked);
                            return Err(error);
                        }
                    }
                } else {
                    None
                };
                if let Err(error) = self.restore(&mut parked) {
                    // Neither sequence whole any more: both copies freed, the live one reset.
                    let _ = self.discard(parked);
                    if let Some(swapped) = swapped {
                        let _ = self.discard(swapped);
                    }
                    let _ = self.reset();
                    return Err(error);
                }
                let (tokens, final_hidden) = (std::mem::take(&mut parked.tokens), parked.final_hidden.take());
                self.draft_note(&tokens);
                self.history = tokens;
                self.final_hidden = final_hidden;
                self.reset_dflash2(self.history.len())?;
                self.parked = swapped;
                self.discard(parked)?;
                if root {
                    // (the sequence is a system block at its root again: its checkpoint, which the prompt that made the state would have left)
                    self.save_checkpoint("root")?;
                } else if kept {
                    // (and a conversation at the place its reply began: the checkpoint the request that made the state would have left)
                    self.save_checkpoint("turn")?;
                }
                return Ok(Some(if root { "prefix" } else if kept { "kept" } else { "restored" }));
            }
        }
        // A system block's imported state that this prompt does not begin with is of no use to it, and holds its host memory until something
        // takes its place.
        if self.parked.as_ref().is_some_and(|parked| (parked.root || parked.kept) && shared(&parked.tokens, &tokens[..limit]) < parked.tokens.len()) {
            let parked = self.parked.take().unwrap();
            self.discard(parked)?;
        }
        if live < self.history.len() && self.parkable(live) {
            let slot = match self.parked.take() {
                Some(parked) => {
                    let slot = parked.slot;
                    self.discard(parked)?;
                    slot
                }
                None => PARK_SLOTS[0],
            };
            let parked = if self.park_whole { self.park(0, slot) } else { self.depart(slot) };
            match parked {
                Ok(parked) => self.parked = Some(parked),
                Err(error) if error.ends_with(HOST_NO_MEMORY) => {
                    // (no memory to keep what the prompt leaves of the live sequence: the prompt overwrites it, and no copy of it is kept)
                    eprintln!("Straydog: the live conversation is not kept, there is no host memory for a copy of it");
                    return Ok(None);
                }
                Err(error) => return Err(error),
            }
            return Ok(Some("saved"));
        }
        // (a parked sequence keeps the positions this prompt overwrites below its copies: the
        // request protects its range once it knows where it resumes)
        Ok(None)
    }

    /// Prompt tokens already held, after restoring the state they need; at least one token is
    /// left to run. K/V below the restored position comes from the live sequence, which
    /// matches the prompt there; the checkpoint restores the recurrent state.
    pub(super) fn resume(&mut self, tokens: &[u32]) -> Result<(usize, &'static str)> {
        let limit = tokens.len() - 1;
        let held = &self.history;
        if held.len() <= limit && held[..] == tokens[..held.len()] {
            return Ok((held.len(), "live"));
        }
        let span = held.len().min(limit);
        let common = (0..span).find(|index| held[*index] != tokens[*index]).unwrap_or(span);
        let mut best: Option<&'static str> = None;
        for (kind, checkpoint) in &self.checkpoints {
            let position = checkpoint.tokens.len();
            if position <= common
                && best.is_none_or(|best| position > self.checkpoints[best].tokens.len())
                && checkpoint.tokens[..] == tokens[..position]
            {
                best = Some(kind);
            }
        }
        let Some(kind) = best else {
            self.reset()?;
            return Ok((0, "none"));
        };
        Ok((self.resume_checkpoint(kind)?, kind))
    }

    /// Make the checkpoint `kind` the live sequence: its recurrent state, its indexers' history, its tokens. The length it resumes at.
    pub(super) fn resume_checkpoint(&mut self, kind: &'static str) -> Result<usize> {
        let checkpoint = self.checkpoints.get_mut(kind).ok_or_else(|| format!("no {kind} checkpoint to resume"))?;
        let (slot, saved, hidden) = (checkpoint.slot, checkpoint.tokens.clone(), checkpoint.final_hidden.clone());
        let target_len = saved.len();
        if let Some(phys_pages) = self
            .paged_kv
            .as_ref()
            .and_then(|alloc| alloc.checkpoint_pages(kind).map(|p| p.to_vec()))
        {
            let active = self.active_slot;
            let same_pages = self
                .paged_kv
                .as_ref()
                .is_some_and(|a| a.allocated_phys_pages(active, target_len) == phys_pages);
            if !same_pages {
                let (snap, prev_table, patch) = {
                    let alloc = self.paged_kv.as_mut().unwrap();
                    if !alloc.is_slot_active(active) {
                        match alloc.try_admit(active, target_len, 0, self.drafts.max(self.copy_drafts), &[])? {
                            crate::paged_kv::AdmitOutcome::Admitted { .. } => {}
                            crate::paged_kv::AdmitOutcome::Deferred { reason } => {
                                return Err(format!("Straydog SharedPaged KV checkpoint resume deferred: {reason}"));
                            }
                        }
                    }
                    let snap = alloc.snapshot();
                    let prev_table = alloc.slot_table(active).to_vec();
                    let patch = alloc.rebind_slot_pages(active, &phys_pages);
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
        }
        self.group.checkpoint(slot, false)?;
        if let Some(history) = checkpoint.history.as_mut() {
            self.group.restore_positions(history)?;
        }
        self.final_hidden = hidden;
        let same_prefix = saved.len() <= self.history.len() && self.history.starts_with(&saved);
        self.draft_note(&saved);
        self.history = saved;
        if same_prefix {
            self.rewind_dflash2(self.history.len())?;
        } else {
            self.reset_dflash2(self.history.len())?;
        }
        root_resumed(&mut self.checkpoints, kind);
        if kind == ROOT_BEFORE {
            if let Some(alloc) = self.paged_kv.as_mut() {
                alloc.swap_checkpoints("root", ROOT_BEFORE);
            }
        }
        Ok(self.history.len())
    }

    /// Positions (multiples of four) this prefill checkpoints at, with their kinds. A request
    /// no later one continues (`keep` false) saves only the system-prompt root.
    pub(super) fn checkpoint_plan(&self, tokens: &[u32], reused: usize, agreed: usize, turn: bool, keep: bool) -> Vec<(usize, Vec<&'static str>)> {
        let mut plan: Vec<(usize, Vec<&'static str>)> = Vec::new();
        let mut add = |position: usize, kind: &'static str| match plan.iter_mut().find(|(at, _)| *at == position) {
            Some((_, kinds)) => kinds.push(kind),
            None => plan.push((position, vec![kind])),
        };
        // (the place this prompt's system block ends, and whether a root is held there: a stem, which is a root that ends before it, is
        // not this system prompt's root)
        let root_at = root_checkpoint_position(tokens);
        let root_held = root_at.is_some_and(|root| ["root", ROOT_BEFORE].iter().filter_map(|kind| self.checkpoints.get(*kind)).any(|held| {
            held.tokens.len() == root && held.tokens[..] == tokens[..root]
        }));
        if !root_held {
            if let Some(root) = root_at {
                if root >= ROOT_MINIMUM && reused < root && root < tokens.len() {
                    // Its stem first, where this system prompt shares its beginning with one read before and ends otherwise (a client
                    // that writes the folder or the date into it): a root of its own, which the next conversation starts from. The system
                    // prompt's own root after it makes the stem the root before, and a conversation that starts from the root before
                    // makes it the root again ([`root_resumed`]), so the stem stays while the conversations' own roots come and go.
                    if let Some(stem) = stem_of(agreed, reused, root) {
                        add(stem, "root");
                    }
                    add(root, "root");
                }
            }
        }
        if keep {
            // The reply starts at the prompt's last <|im_start|> (the generation prompt).
            let lowest = tokens.len().saturating_sub(63);
            if let Some(index) = (lowest..tokens.len()).rev().find(|index| tokens[*index] == IM_START) {
                let start = index / 4 * 4;
                if reused < start {
                    add(start, if turn { "turn" } else { "step" });
                }
            }
        }
        plan.sort_by_key(|(position, _)| *position);
        plan
    }

    // ---- forward ----

    /// The PLE table rows of `tokens`, which follow `before` (its last two tokens count). An image's positions hash as
    /// `<|image_pad|>`, as the reference's PLE reads the ids before their rows are put in.
    pub(super) fn ple_indices(&self, before: &[u32], tokens: &[u32]) -> Result<Vec<i64>> {
        ple_indices_of(&self.weights, before, tokens)
    }

    /// Decode a text batch's PLE rows (and its token rows, with `token_rows`) on threads of their own, `tokens` after `before`: the next
    /// batch's while this one runs, or this batch's PLE rows while its token rows and first layer go (each decode its own pool of threads).
    pub(super) fn prepare_rows(&self, before: &[u32], tokens: &[u32], token_rows: bool) -> Result<PreparedRows> {
        let indices = self.ple_indices(before, tokens)?;
        let weights = Arc::clone(&self.weights);
        let ple = std::thread::spawn(move || BatchRows::of(&weights, PLE_TABLE, &indices));
        let rows = token_rows.then(|| {
            let ids: Vec<i64> = tokens.iter().map(|token| *token as i64).collect();
            let weights = Arc::clone(&self.weights);
            std::thread::spawn(move || BatchRows::of(&weights, "token_embd.weight", &ids))
        });
        Ok(PreparedRows { before: before[before.len().saturating_sub(2)..].to_vec(), tokens: tokens.to_vec(), rows, ple })
    }

    /// A prepared batch's PLE rows ([`Model::prepare_rows`]), counted as the time waited for them.
    pub(super) fn prepared_ple(&mut self, ple: std::thread::JoinHandle<Result<BatchRows>>) -> Result<BatchRows> {
        let started = Instant::now();
        let rows = ple.join().map_err(|_| "Straydog PLE rows could not be decoded".to_string())?;
        self.ple_wait += started.elapsed().as_secs_f64();
        rows
    }

    pub(super) fn ple_embeddings(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let started = Instant::now();
        let rows = self.weights.rows(PLE_TABLE, &self.ple_indices(&self.history, tokens)?);
        self.ple_wait += started.elapsed().as_secs_f64();
        rows
    }

    /// Add the time since `clock` to the profile's `name` and restart the clock (with DS41_PROFILE; a partially resident model's
    /// profile without it keeps the [`decode_part`]s alone, but the clock restarts at every phase all the same).
    pub(super) fn phase(&mut self, name: &'static str, clock: &mut Instant) {
        if let Some(profile) = self.profile.as_mut() {
            profile.add(name, lap(clock));
        }
    }

    /// Start reading the PLE rows of `tokens` (after `before`) as soon as they are known: the
    /// pass that decodes them then waits only for rows still on their way.
    pub(super) fn prefetch_ple(&self, before: &[u32], tokens: &[u32]) -> Result<()> {
        // The PLE rows are read 4096 tokens at a time: a wider batch's go in pieces.
        for start in (0..tokens.len()).step_by(4096) {
            let before = if start == 0 { before } else { &tokens[..start] };
            let part = &tokens[start..(start + 4096).min(tokens.len())];
            self.weights.prefetch_rows(PLE_TABLE, &self.ple_indices(before, part)?)?;
        }
        Ok(())
    }

    pub(super) fn token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let ids: Vec<i64> = tokens.iter().map(|token| *token as i64).collect();
        self.weights.rows("token_embd.weight", &ids)
    }

    /// The rows the first layer reads for `tokens` from `position`: the token table's, an image's own where its span is.
    pub(super) fn rows_at(&self, position: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        if !tokens.iter().any(|token| *token >= IMAGE_TOKEN) {
            return self.token_embeddings(tokens);
        }
        let ids: Vec<u32> = tokens.iter().map(|token| if *token >= IMAGE_TOKEN { IMAGE_PAD } else { *token }).collect();
        let mut rows = self.token_embeddings(&ids)?;
        for span in &self.images {
            let (from, to) = (span.start.max(position), (span.start + span.grid.0 * span.grid.1).min(position + tokens.len()));
            if from < to {
                let source = span.rows.get((from - span.start) * self.weights.shape.hidden..(to - span.start) * self.weights.shape.hidden)
                    .ok_or_else(|| format!("Straydog image rows are short {IMAGE_REFUSED}"))?;
                rows[(from - position) * self.weights.shape.hidden..(to - position) * self.weights.shape.hidden].copy_from_slice(source);
            }
        }
        Ok(rows)
    }

    /// The next request's images (none for a prompt without any).
    pub fn set_images(&mut self, images: Vec<ImageSpan>) {
        self.images = images;
    }

    /// The devices' rope positions for a pass over `tokens` from `start`: as the sequence's images say, or, as ever, the rows' own.
    /// Whether the rows or the block the first of them is in touch an image: only a batch's table has their positions then.
    pub(super) fn set_rope(&mut self, start: usize, tokens: usize) -> Result<bool> {
        let end = start + tokens;
        if self.images.first().is_none_or(|first| first.start >= end) {
            if self.rope_delta != 0 {
                self.rope_delta = 0;
                self.group.rope_delta(0)?;
            }
            if std::mem::take(&mut self.rope_table) {
                self.group.rope_rows(0, &[])?;
            }
            return Ok(false);
        }
        // (the table reaches back to the block of the MTP layer's pair before these rows, which is at the row before them)
        let block = start.saturating_sub(1) / 4 * 4;
        let touched = self.images.iter().any(|span| span.start < end && span.start + span.grid.0 * span.grid.1 > block);
        if touched && tokens < 2 {
            return Err(format!("an image in a pass of one row {IMAGE_REFUSED}"));
        }
        self.set_rope_delta(start)?;
        if tokens > 1 {
            let axes: Vec<u32> = (block..end).flat_map(|position| qwen_vision::rope_of(&self.images, position)).collect();
            self.group.rope_rows(block as u64, &axes).map_err(|error| format!("{error} {IMAGE_REFUSED}"))?;
            self.rope_table = true;
        }
        Ok(touched)
    }

    /// The devices' delta of the decode and verification rows at `position`, as the images before it say.
    pub(super) fn set_rope_delta(&mut self, position: usize) -> Result<()> {
        let delta = qwen_vision::rope_delta(&self.images, position);
        if delta != self.rope_delta {
            self.rope_delta = delta;
            self.group.rope_delta(delta)?;
        }
        Ok(())
    }

    pub(super) fn with_operands<T>(&mut self, build: impl FnOnce(&Model) -> Result<Vec<Operand<'_>>>,
                        run: impl FnOnce(&mut Group, &[Operand]) -> Result<T>) -> Result<T> {
        let operands = build(self)?;
        // SAFETY of the borrow: operands point into the weights, which the group never frees.
        let operands: Vec<Operand<'static>> = unsafe { std::mem::transmute(operands) };
        run(&mut self.group, &operands)
    }

    /// The working set's limit, which follows what is free ([`crate::host::watch_working_set`]), after what a K/V growth has just locked.
    pub(super) fn hold_memory(&self) {
        if self.partial {
            let pinned = self.pinned_other + self.bank_buffers_locked.load(std::sync::atomic::Ordering::Relaxed)
                + attention_layers(self.weights.drafter, self.weights.shape) * self.kv_capacity as u64 * kv_position_bytes();
            self.pinned_now.store(pinned, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// What the locking behind "ready" leaves room for: the host K/V of the context's first 64K tokens ([`crate::banks::KV_ROOM_POSITIONS`], all of the context
    /// if it is smaller) that is not yet grown, in bytes. Kept up for the locking's thread as the K/V grows; none where the K/V is in the VRAM.
    pub(super) fn refresh_kv_ahead(&self) {
        let ahead = if self.host_kv {
            let reach = self.context.min(crate::banks::KV_ROOM_POSITIONS);
            attention_layers(self.weights.drafter, self.weights.shape) * reach.saturating_sub(self.kv_capacity) as u64 * kv_position_bytes()
        } else {
            0
        };
        self.kv_ahead.store(ahead, std::sync::atomic::Ordering::Relaxed);
    }

    /// The least the K/V grows to for `positions`: what the sequence needs and a little more, whole thousands of positions.
    pub(super) fn kv_least(&self, positions: usize) -> usize {
        (positions + 4096).div_ceil(4096).saturating_mul(4096).min(self.context)
    }

    /// The bytes a growth of the K/V to `capacity` positions asks of the memory: the layers' new positions, a layer's old K/V and new one both held while
    /// it is copied, and the margin the commit keeps.
    pub(super) fn kv_growth_cost(&self, capacity: usize) -> u64 {
        let position = attention_layers(self.weights.drafter, self.weights.shape) * kv_position_bytes();
        (capacity - self.kv_capacity) as u64 * position + capacity as u64 * kv_position_bytes() + KV_COMMIT_MARGIN
    }

    /// Host commit bytes required to migrate all attention layers' K/V from VRAM to mapped host memory at `capacity` positions.
    pub(super) fn kv_migration_cost(&self, capacity: usize) -> u64 {
        let position = attention_layers(self.weights.drafter, self.weights.shape) * kv_position_bytes();
        capacity as u64 * position + KV_COMMIT_MARGIN
    }

    /// A request found no memory for `wanted` bytes of what it asks (`asked_by` says what): the page locks of the expert banks give way. The locking
    /// behind "ready" ends first if it is under way (it must not lock again what is given back, and a layer its thread has locked meanwhile is let go by
    /// [`Model::banks_locked`]); then locked layers are taken back, newest first, as many as their bytes cover what the memory available now lacks
    /// ([`crate::banks::give_back_count`]) and at least one. Each is taken out of the GPU's assist (its plan reads the bank in place no more, and the layers'
    /// graphs that held the view are captured again), its banks unregistered, and it is counted no more in [`Model::locked_layers`]: the CPU's experts and
    /// the slots read it as they read any layer that is not locked. One line in the log says what was given. None when there is nothing left to give back
    /// (no layer is locked and the locking was ended already): the request is refused as before.
    pub(super) fn give_back(&mut self, wanted: u64, asked_by: &str) -> Result<Option<GaveBack>> {
        if self.locked_layers.is_empty() && self.lock_pending.is_empty() && self.tiers.is_empty() {
            return Ok(None);
        }
        self.lock_halt.store(true, std::sync::atomic::Ordering::SeqCst);
        self.lock_pending.clear();
        let available = crate::host::room_now();
        let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
        let mut gave = GaveBack { layers: Vec::new(), bytes: 0, left: 0, left_bytes: 0, asked_by: asked_by.into(), wanted, available };
        if self.locked_layers.is_empty() && !self.tiers.is_empty() {
            // A host tier's layers, the last made first, until what the memory available lacks is given (all of them where that is not known),
            // and at least one, as give_back_count gives whole layers (the allocation was refused whatever the system says is available, and a
            // caller that is given nothing would ask again): every device's plan reads the mapping again for those experts (set_tier waits for
            // its readers), and only then is the copy freed.
            let shortfall = available.map_or(u64::MAX, |available| wanted.saturating_sub(available));
            while gave.layers.is_empty() || gave.bytes < shortfall {
                // (the tier stays held until every device has let it go: one whose clearing failed may still read it, so it is not freed then)
                let Some((layer, bytes)) = self.tiers.last().map(|tier| (tier.layer(), tier.bytes())) else { break };
                let gate = Self::host_banks(&self.weights, layer)?[0].as_ptr();
                for backend in &mut self.group.backends {
                    backend.set_tier(gate, None)?;
                }
                drop(self.tiers.pop());
                gave.layers.push(layer);
                gave.bytes += bytes;
            }
            gave.left = self.tiers.len();
            gave.left_bytes = self.tiers.iter().map(crate::banks::ExpertTier::bytes).sum();
            eprintln!("Straydog host tier: {} of its layers given back, {}, for {asked_by} (it asked for {}, {} available); {} left, {}",
                      gave.layers.len(), gib(gave.bytes), gib(wanted), available.map_or("not known".to_string(), gib), gave.left, gib(gave.left_bytes));
            return Ok(Some(gave));
        }
        if self.locked_layers.is_empty() {
            // (the locking was under way and the model had taken no layer of it: ending it is all there is to give, once)
            eprintln!("Straydog host banks: the locking behind ready ended with no layer taken, for {asked_by} (it asked for {}, {} available)",
                      gib(wanted), available.map_or("not known".to_string(), gib));
            return Ok(Some(gave));
        }
        let mut sizes = Vec::with_capacity(self.locked_layers.len());
        for &layer in &self.locked_layers {
            sizes.push((layer, Self::host_banks(&self.weights, layer)?.iter().map(|bank| bank.len() as u64).sum::<u64>()));
        }
        // (what the memory available lacks of what is asked; where it is not known, all of it)
        let shortfall = available.map_or(wanted, |available| wanted.saturating_sub(available));
        let count = crate::banks::give_back_count(&sizes, shortfall);
        for &(layer, bytes) in sizes.iter().rev().take(count) {
            let banks = Self::host_banks(&self.weights, layer)?;
            // (a layer held as copies: its plans read the mapping again first, which waits for everything that reads the copies, and only then are they let
            // go: nothing reads them, by the engine's lock that this runs under and the device's waits)
            // (the mark first, and a read under way waited for: then the locks; a layer held as copies has none)
            self.registered.release(layer);
            if !self.copies.give_back(&mut self.group, layer, banks)? {
                self.group.release_host(banks)?;
            }
            self.locked_layers.retain(|locked| *locked != layer);
            gave.layers.push(layer);
            gave.bytes += bytes;
        }
        // (each layer given back took its mapped plan with it, if it had one: a count kept too high would make the next copy's turn look unmapped)
        self.assist_mapped = if self.locked_layers.is_empty() { 0 } else { self.assist_mapped.saturating_sub(gave.layers.len() as u64) };
        self.count_in_place();
        gave.left = self.locked_layers.len();
        gave.left_bytes = sizes.iter().filter(|(layer, _)| self.locked_layers.contains(layer)).map(|(_, bytes)| bytes).sum();
        if self.locked_layers.is_empty() {
            // (no bank is mapped: nothing is assisted or tuned, as before the first layer was locked)
            self.assist = None;
        } else if self.assist_tuning() {
            // (what a round measured was of the layers locked then)
            self.assist_restart("give_back", None)?;
        }
        eprintln!("{}", crate::banks::give_back_line(&gave));
        self.gave_back.push(gave.clone());
        Ok(Some(gave))
    }

    /// Tests only: room in the K/V for `positions`, as a request asks for it.
    #[doc(hidden)]
    pub fn ensure_kv_for_test(&mut self, positions: usize) -> Result<()> {
        self.ensure_kv(positions)
    }

    /// Tests only: the positions the K/V holds now.
    #[doc(hidden)]
    pub fn kv_positions(&self) -> usize {
        self.kv_capacity
    }

    /// Tests and measurements: the expert slots the devices have, and the experts they hold (0, 0 where there are none).
    #[doc(hidden)]
    pub fn slot_counts(&self) -> (u64, u64) {
        self.group.slots().unwrap_or((0, 0))
    }

    /// Tests only: each device's settled expert-cache images, including their stored-byte hashes.
    #[doc(hidden)]
    pub fn expert_cache_residency_for_test(&mut self) -> Result<Vec<(usize, Vec<[u64; 8]>)>> {
        self.group.backends.iter_mut().enumerate()
            .map(|(device, backend)| backend.expert_cache_residency().map(|rows| (device, rows))).collect()
    }

    /// Tests only: each device's cumulative retained-growth counters.
    #[doc(hidden)]
    pub fn kv_cache_retain_stats_for_test(&self) -> Result<Vec<(usize, [u64; 16])>> {
        self.group.backends.iter().enumerate()
            .map(|(device, backend)| backend.kv_cache_retain_stats().map(|stats| (device, stats))).collect()
    }

    /// Tests only: each GPU's requested bytes and independently charged allocation reserve.
    #[doc(hidden)]
    pub fn memory_accounting_for_test(&self) -> Result<Vec<(usize, crate::gpu::MemoryAccounting)>> {
        self.group.backends.iter().map(|backend| backend.memory_accounting().map(|value| (backend.ordinal, value))).collect()
    }

    /// The K/V's next size for `positions`: twice over where the commit and the memory have room for that, else a quarter more, else what the
    /// sequence needs, which only the commit can refuse: a sequence at 66K locked 6 GiB for 131072 positions. The commit is read
    /// with the slots' VRAM still charged to it: they give it up for the growth and take it back after, so what the growth takes of it
    /// beyond this they would not find (IQ3_XXS at auto: an hour's conversation past 65536 ended the worker).
    pub(super) fn kv_capacity_for(&self, positions: usize) -> Result<usize> {
        let doubled = (positions + 4096).next_power_of_two().min(self.context);
        let Some((free, left)) = crate::host::commit_left() else { return Ok(doubled) };
        let position = attention_layers(self.weights.drafter, self.weights.shape) * kv_position_bytes();
        let cost = |capacity: usize| self.kv_growth_cost(capacity);
        let least = self.kv_least(positions);
        let quarter = least.max((self.kv_capacity + self.kv_capacity / 4).div_ceil(4096) * 4096).min(self.context);
        let spare = free.saturating_sub(crate::host::left_free(self.weights.host_memory_bytes));
        for capacity in [doubled, quarter] {
            let locked = (capacity - self.kv_capacity) as u64 * position;
            if cost(capacity) <= left && locked <= spare {
                return Ok(capacity);
            }
        }
        if cost(least) <= left {
            return Ok(least);
        }
        Err(KV_NO_MEMORY.into())
    }

    /// Target mapped-host K/V capacity when migrating a partially resident model's K/V out of VRAM for `positions`.
    pub(super) fn kv_capacity_for_migration(&self, positions: usize) -> Result<usize> {
        let doubled = (positions + 4096).next_power_of_two().min(self.context);
        let Some((free, left)) = crate::host::commit_left() else { return Ok(doubled) };
        let position = attention_layers(self.weights.drafter, self.weights.shape) * kv_position_bytes();
        let cost = |capacity: usize| self.kv_migration_cost(capacity);
        let least = self.kv_least(positions);
        let quarter = least.max((self.kv_capacity + self.kv_capacity / 4).div_ceil(4096) * 4096).min(self.context);
        let spare = free.saturating_sub(crate::host::left_free(self.weights.host_memory_bytes));
        for capacity in [doubled, quarter] {
            let locked = capacity as u64 * position;
            if cost(capacity) <= left && locked <= spare {
                return Ok(capacity);
            }
        }
        if cost(least) <= left {
            return Ok(least);
        }
        Err(KV_NO_MEMORY.into())
    }

    /// Target VRAM K/V capacity for `positions`, or `None` when growing would exceed `kv_vram_limit`
    /// and the K/V should migrate to mapped host memory instead.
    pub(super) fn vram_kv_target(&self, positions: usize) -> Option<usize> {
        vram_kv_target_with(self.partial, self.kv_capacity, positions, self.context, self.weights.drafter,
                            crate::gpu::KvFormat::selected(), self.kv_vram_limit.min(self.kv_pool_limit()), self.weights.shape)
    }

    /// The most VRAM a partly resident K/V takes beside the expert slots: half of what the two share (the K/V's bytes now and the slots'),
    /// so that a growth leaves the slots at least as much as it takes. A budget's quarter ([`kv_vram_limit_bytes`]) alone let Qwen3.8-Flash-Next
    /// UD-IQ1_S at --vram 5.5 on an RTX 5070 Ti, whose dense weights leave the K/V and the slots some 1.1 GiB, grow its K/V in VRAM to 69,632
    /// positions and the slots 598 -> 0, its prompts read 4-5 times slower until the K/V moved to host memory at 90,112. No bound where the
    /// K/V does not grow in VRAM.
    fn kv_pool_limit(&self) -> u64 {
        if !self.partial || self.host_kv || self.kv_vram_limit == u64::MAX {
            return u64::MAX;
        }
        let kv = kv_bytes_for(self.kv_capacity as u64, self.weights.drafter, crate::gpu::KvFormat::selected(), self.weights.shape);
        let cache = self.group.expert_cache_bytes().unwrap_or(0);
        ((u128::from(cache) + kv) / 2).min(u128::from(u64::MAX)) as u64
    }

    /// `tokens`, with the tokens of the sequence it goes on from wherever both spell the same text. A reply read back is tokenized anew, and a
    /// model does not always write the tokens the tokenizer would: one such place in a long reply cost all of it, read again from the last
    /// checkpoint (25000 tokens, 139 s, for a reply with two files in it).
    pub fn agree_with_held(&self, tokens: &[u32], text: &crate::constraint::TokenBytes) -> Vec<u32> {
        let parked = self.parked.as_ref().map_or(&[][..], |parked| &parked.tokens[..]);
        let held = if shared(parked, tokens) > shared(&self.history, tokens) { parked } else { &self.history[..] };
        same_text(tokens, held, &|token| text.text_of(token))
    }

    /// `tokens`, aligned to `reference` wherever both spell the same text (e.g. a kept conversation from an earlier run).
    pub fn agree_with(&self, tokens: &[u32], reference: &[u32], text: &crate::constraint::TokenBytes) -> Vec<u32> {
        same_text(tokens, reference, &|token| text.text_of(token))
    }

    /// `tokens`, aligned to what S1 slot `slot` holds (live or parked).
    pub fn agree_with_held_slot(&self, slot: usize, tokens: &[u32], text: &crate::constraint::TokenBytes) -> Vec<u32> {
        let held = self.held_slot(slot);
        same_text(tokens, held, &|token| text.text_of(token))
    }

    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    pub fn slot_layout(&self) -> SlotLayout {
        self.slot_layout
    }

    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    pub fn last_switch_seconds(&self) -> f64 {
        self.last_switch_seconds
    }

    /// Read back the latched GPU Paged KV out-of-bounds flag (`0` = clean, `1` = OOB hit).
    pub fn paged_kv_oob_check(&self) -> Result<u32> {
        self.group.paged_kv_oob_check()
    }

    /// Atomically invalidate every `Kept` slot and `Checkpoint` whose physical pages were evicted
    /// from the `SharedPaged` LRU cache.
    pub(super) fn apply_paged_evictions(&mut self, evictions: &crate::paged_kv::EvictionPlan) -> Result<()> {
        let mut first_err: Option<String> = None;
        for &slot in &evictions.evicted_kept_slots {
            if slot < self.slots.len() {
                self.slots[slot].status = SlotStatus::Free;
                self.slots[slot].planned_tokens = 0;
                if self.last_kept_slot == Some(slot) {
                    self.last_kept_slot = None;
                }
                if slot == self.active_slot {
                    self.history.clear();
                    self.images.clear();
                    self.final_hidden = None;
                    let _ = self.sync_rope();
                } else if let Some(meta) = self.slot_meta.get_mut(slot) {
                    *meta = VramSlotMeta::default();
                }
                let _ = self.group.reset_vram_slot(slot);
                let clear_info = self.paged_kv.as_ref().map(|alloc| {
                    let prev_len = alloc.max_pages_per_slot();
                    let patch = crate::paged_kv::PageTablePatch {
                        slot,
                        first_page: 0,
                        phys_pages: vec![crate::paged_kv::UNALLOCATED_PAGE; prev_len],
                    };
                    (patch, alloc.slot_table(slot).to_vec())
                });
                if let Some((patch, prev_table)) = clear_info {
                    if self.group.paged_kv_apply_patch(&patch, &prev_table).is_err() {
                        // Do not fail an already-committed active request due to an unrelated
                        // evicted Kept slot's GPU table wipe: sticky `slot_table_dirty[slot]`
                        // guarantees full-slot resync before `slot` is ever accessed again.
                        if let Some(alloc) = self.paged_kv.as_mut() {
                            alloc.mark_slot_table_dirty(slot);
                        }
                    }
                }
            }
        }
        for name in &evictions.evicted_checkpoints {
            if let Some(removed) = self.checkpoints.shift_remove(name.as_str()) {
                if let Err(err) = self.release_checkpoint(removed) {
                    first_err.get_or_insert(err);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    /// Resynchronize `slot`'s full GPU page table across all shards if a previous patch or
    /// rollback failed (sticky `slot_table_dirty`). Strict no-op when clean.
    pub(super) fn sync_dirty_paged_table(&mut self, slot: usize) -> Result<()> {
        let patch = match self.paged_kv.as_ref() {
            Some(alloc) if alloc.is_slot_table_dirty(slot) => alloc.full_slot_table_patch(slot),
            _ => return Ok(()),
        };
        self.group.paged_kv_apply_patch(&patch, &patch.phys_pages)?;
        if let Some(alloc) = self.paged_kv.as_mut() {
            alloc.clear_slot_table_dirty(slot);
        }
        Ok(())
    }

    /// Ensure active `SharedPaged` slot `slot` has physical pages allocated for `[0..needed_end)`
    /// and exclusively writable (with stream-ordered CoW prefix copy if shared) for
    /// `[write_from..needed_end)`. Two-phase TP=2 atomic: rolls back allocator and GPU tables on error.
    ///
    /// Returns typed [`crate::paged_kv::PagedWriteError`] so callers trigger Host Park preemption
    /// ONLY on `PagedWriteError::Exhausted` and never mask invariant/context/GPU errors.
    pub(super) fn ensure_paged_slot_writable(
        &mut self,
        slot: usize,
        write_from: usize,
        needed_end: usize,
    ) -> std::result::Result<(), crate::paged_kv::PagedWriteError> {
        use crate::paged_kv::PagedWriteError;
        if self.paged_kv.is_none() {
            return Ok(());
        }
        let needed_end = needed_end.min(self.context);
        let max_drafts = self.drafts.max(self.copy_drafts);
        // Auto-admit solo/CLI/test calls where `acquire_slot` was not invoked by a server scheduler.
        {
            let alloc = self.paged_kv.as_mut().unwrap();
            if !alloc.is_slot_active(slot) {
                let prev_alloc_len = alloc
                    .slot_table(slot)
                    .iter()
                    .rposition(|&p| p >= 0)
                    .map(|i| i + 1)
                    .unwrap_or(0);
                let reused = if alloc.is_slot_kept(slot) && write_from > 0 {
                    alloc.allocated_phys_pages(slot, write_from)
                } else {
                    Vec::new()
                };
                match alloc
                    .try_admit(slot, needed_end, 0, max_drafts, &reused)
                    .map_err(PagedWriteError::Invalid)?
                {
                    crate::paged_kv::AdmitOutcome::Admitted { .. } => {
                        if prev_alloc_len > reused.len() {
                            alloc.mark_slot_table_dirty(slot);
                        }
                    }
                    crate::paged_kv::AdmitOutcome::Deferred { reason } => {
                        return Err(PagedWriteError::Invalid(format!(
                            "Straydog SharedPaged KV admission deferred: {reason}"
                        )));
                    }
                }
            }
        }
        self.sync_dirty_paged_table(slot)
            .map_err(PagedWriteError::Invalid)?;
        let (snap, prev_tables, plan) = {
            let alloc = self.paged_kv.as_mut().unwrap();
            let snap = alloc.snapshot();
            let prev_tables: Vec<Vec<i32>> = (0..alloc.max_slots())
                .map(|s| alloc.slot_table(s).to_vec())
                .collect();
            match alloc.ensure_slot_writable(slot, write_from, needed_end) {
                Ok(plan) => (snap, prev_tables, plan),
                Err(err) => {
                    alloc.rollback(snap);
                    return Err(err);
                }
            }
        };
        if let Err(err) = self.group.paged_kv_apply_write_plan(&plan, &prev_tables) {
            let alloc = self.paged_kv.as_mut().unwrap();
            alloc.rollback(snap);
            for p in &plan.table_patches {
                alloc.mark_slot_table_dirty(p.slot);
            }
            if !plan.cow_copies.is_empty()
                && (!plan.evictions.evicted_kept_slots.is_empty()
                    || !plan.evictions.evicted_checkpoints.is_empty())
            {
                // Fail-closed: GPU 0 may have executed a CoW D2D copy into an evicted `dst_phys`
                // before a peer GPU or page-table upload failed. Never revive evicted Kept slots
                // or checkpoints whose KV contents may have been overwritten.
                alloc.apply_fail_closed_evictions(&plan.evictions);
                let _ = self.apply_paged_evictions(&plan.evictions);
            }
            return Err(PagedWriteError::Invalid(err));
        }
        self.apply_paged_evictions(&plan.evictions)
            .map_err(PagedWriteError::Invalid)?;
        Ok(())
    }

    /// Read-only query returning the Host Park slab size (in bytes) required to admit a new
    /// request of `(prompt_len, max_new)` (`0` when no overcommit occurs or not `SharedPaged`).
    pub fn required_park_slab_bytes(&self, prompt_len: usize, max_new: usize) -> u64 {
        let Some(alloc) = self.paged_kv.as_ref() else {
            return 0;
        };
        let max_drafts = self.drafts.max(self.copy_drafts);
        alloc.required_park_slab_for_new_admission(prompt_len, max_new, max_drafts)
    }

    /// Query `(admit_seq, park_ticket)` for an active `SharedPaged` slot.
    pub fn slot_admit_info(&self, slot: usize) -> (u64, Option<crate::paged_kv::ParkTicket>) {
        let Some(alloc) = self.paged_kv.as_ref() else {
            return (0, None);
        };
        (alloc.slot_admit_seq(slot), alloc.slot_ticket(slot))
    }

    /// Choose the youngest non-Pinned active slot holding a `ParkTicket` for Host Park preemption.
    pub fn choose_paged_preempt_victim(&self) -> Option<usize> {
        self.paged_kv.as_ref().and_then(|a| a.choose_preempt_victim())
    }

    /// Release a parked task's persistent `ParkTicket` when cancelled while parked or on shutdown.
    pub fn release_preempted_ticket(&mut self, ticket_id: u64) {
        if let Some(alloc) = self.paged_kv.as_mut() {
            alloc.release_preempted_ticket(ticket_id);
        }
    }

    /// Test helper: restrict the host-side `PagedKvAllocator` pool to `total_pages` (`<=` real GPU
    /// pool capacity) with `host_park_budget_bytes` while all slots are idle, so tiny-pool
    /// overcommit, Host Park preemption, and restore can be tested end-to-end on real GPUs.
    #[doc(hidden)]
    pub fn shrink_paged_kv_pool_for_test(
        &mut self,
        total_pages: usize,
        host_park_budget_bytes: u64,
    ) -> Result<()> {
        for s in 0..self.slots.len() {
            self.release_slot(s)?;
        }
        let alloc = self
            .paged_kv
            .as_ref()
            .ok_or("Straydog SharedPaged KV is not active")?;
        if total_pages == 0 || total_pages > alloc.total_pages() {
            return Err(format!(
                "invalid test pool size {total_pages} (allocated {})",
                alloc.total_pages()
            ));
        }
        let new_alloc = crate::paged_kv::PagedKvAllocator::new(
            total_pages,
            alloc.max_slots(),
            self.context,
            alloc.page_bytes_all_gpus(),
            alloc.fixed_slot_bytes_all_gpus(),
            host_park_budget_bytes,
        );
        self.paged_kv = Some(new_alloc);
        Ok(())
    }

    /// Read current Host Park bytes reserved across active + preempted slots (for tests/diagnostics).
    #[doc(hidden)]
    pub fn paged_kv_host_park_used_bytes(&self) -> u64 {
        self.paged_kv.as_ref().map_or(0, |a| a.host_park_used_bytes())
    }

    /// Park an active, ticket-holding `SharedPaged` slot D2H into its task-owned Host Park slab
    /// (`slab_words`), freeing all of its physical VRAM pages immediately while retaining its
    /// persistent `ParkTicket` and `admit_seq` for priority restoration.
    pub fn park_slot_to_host(&mut self, slot: usize, slab_words: &mut [u32]) -> Result<ParkedSlotRecord> {
        if self.vram_slots < 2 || slot >= self.slots.len() {
            return Err(format!("invalid SharedPaged slot {slot} for Host Park"));
        }
        let history_len = self.held_slot(slot).len();
        let num_pages = history_len.div_ceil(crate::paged_kv::PAGE_TOKENS);
        let (phys_pages, prev_table, prev_alloc_len) = {
            let alloc = self
                .paged_kv
                .as_ref()
                .ok_or("Straydog SharedPaged KV is not active")?;
            if !alloc.is_slot_active(slot) || !alloc.slot_has_ticket(slot) {
                return Err(format!(
                    "Straydog SharedPaged slot {slot} is not an active ticket-holding slot"
                ));
            }
            let table = alloc.slot_table(slot);
            let mut phys = Vec::with_capacity(num_pages);
            for (lp, &p) in table[..num_pages].iter().enumerate() {
                if p < 0 {
                    return Err(format!(
                        "Straydog SharedPaged slot {slot} missing logical page {lp} during Host Park"
                    ));
                }
                phys.push(p);
            }
            let prev_alloc_len = table.iter().rposition(|&p| p >= 0).map(|i| i + 1).unwrap_or(0);
            (phys, table.to_vec(), prev_alloc_len)
        };

        // 1. D2H copy all KV + Indexer pages, QSA rolling history, DeltaNet, PLE, and DFlash2 ring.
        let gpu_metas = self.group.paged_kv_park_slot(slot, &phys_pages, slab_words)?;

        // 2. Commit preemption in allocator (moves ticket to `preempted_tickets` and releases VRAM pages).
        let (snap, ticket) = {
            let alloc = self.paged_kv.as_mut().unwrap();
            let snap = alloc.snapshot();
            let (_released, ticket) = alloc.finish_preempt_slot(slot)?;
            (snap, ticket)
        };

        // 3. Clear GPU page table entries for `slot` (two-phase atomic with allocator rollback).
        if prev_alloc_len > 0 {
            let patch = crate::paged_kv::PageTablePatch {
                slot,
                first_page: 0,
                phys_pages: vec![crate::paged_kv::UNALLOCATED_PAGE; prev_alloc_len],
            };
            if let Err(err) = self.group.paged_kv_apply_patch(&patch, &prev_table) {
                let alloc = self.paged_kv.as_mut().unwrap();
                alloc.rollback(snap);
                alloc.mark_slot_table_dirty(slot);
                return Err(err);
            }
        }
        let _ = self.group.reset_vram_slot(slot);

        // 4. Extract host-side slot metadata and mark slot `Free` for reuse.
        let (history, images, final_hidden) = if slot == self.active_slot {
            let h = std::mem::take(&mut self.history);
            let imgs = std::mem::take(&mut self.images);
            let fh = self.final_hidden.take();
            let _ = self.sync_rope();
            (h, imgs, fh)
        } else {
            let meta = std::mem::take(&mut self.slot_meta[slot]);
            (meta.history, meta.images, meta.final_hidden)
        };
        let planned_tokens = self.slots[slot].planned_tokens;
        self.slots[slot].status = SlotStatus::Free;
        self.slots[slot].planned_tokens = 0;
        if self.last_kept_slot == Some(slot) {
            self.last_kept_slot = None;
        }

        Ok(ParkedSlotRecord {
            ticket,
            num_pages,
            history,
            images,
            final_hidden,
            planned_tokens,
            gpu_metas,
        })
    }

    /// Restore a Host-Parked slot (`record`, `slab_words`) H2D onto any free or LRU `Kept` VRAM
    /// slot, preserving its persistent `ParkTicket` and `admit_seq` priority.
    /// Returns `Ok(Some(new_slot))` on success, `Ok(None)` if physical pages or slots are not yet
    /// available (leaving `record.ticket` intact in `preempted_tickets`), or `Err` on GPU error.
    pub fn restore_parked_slot(
        &mut self,
        record: &ParkedSlotRecord,
        slab_words: &mut [u32],
    ) -> Result<Option<usize>> {
        if self.paged_kv.is_none() || self.vram_slots < 2 {
            return Err("Straydog SharedPaged KV is not active for Host Park restore".into());
        }
        // Pick a Free slot first, else oldest Kept slot (never Active).
        let new_slot = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, m)| m.status == SlotStatus::Free)
            .map(|(i, _)| i)
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.status == SlotStatus::Kept)
                    .min_by_key(|(_, m)| m.last_used)
                    .map(|(i, _)| i)
            });
        let Some(new_slot) = new_slot else {
            return Ok(None);
        };

        let (snap, prev_tables, mut write_plan, new_phys) = {
            let alloc = self.paged_kv.as_mut().unwrap();
            let snap = alloc.snapshot();
            let prev_tables: Vec<Vec<i32>> = (0..alloc.max_slots())
                .map(|s| alloc.slot_table(s).to_vec())
                .collect();
            let prev_alloc_len = prev_tables[new_slot]
                .iter()
                .rposition(|&p| p >= 0)
                .map(|i| i + 1)
                .unwrap_or(0);
            if alloc.is_slot_active(new_slot) {
                alloc.cancel_active_slot(new_slot);
            }
            match alloc.try_admit_restoring(new_slot, record.ticket.id, record.num_pages)? {
                crate::paged_kv::AdmitOutcome::Deferred { .. } => {
                    alloc.rollback(snap);
                    return Ok(None);
                }
                crate::paged_kv::AdmitOutcome::Admitted { .. } => {}
            }
            let write_plan = match alloc.ensure_slot_writable(
                new_slot,
                0,
                record.num_pages * crate::paged_kv::PAGE_TOKENS,
            ) {
                Ok(plan) => plan,
                Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                    alloc.rollback(snap);
                    return Ok(None);
                }
                Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => {
                    alloc.rollback(snap);
                    return Err(msg);
                }
            };
            let new_phys: Vec<i32> = alloc.slot_table(new_slot)[..record.num_pages].to_vec();
            let mut write_plan = write_plan;
            if prev_alloc_len > record.num_pages {
                write_plan.table_patches.push(crate::paged_kv::PageTablePatch {
                    slot: new_slot,
                    first_page: record.num_pages,
                    phys_pages: vec![crate::paged_kv::UNALLOCATED_PAGE; prev_alloc_len - record.num_pages],
                });
            }
            (snap, prev_tables, write_plan, new_phys)
        };

        // Two-phase GPU page table update + H2D data restore with fail-closed cleanup on error:
        // once `paged_kv_unpark_slot` begins overwriting `new_slot`'s pages/recurrent states,
        // any failure must release `new_slot` (and any evicted Kept owners) to `Free` rather than
        // reviving a partially overwritten `Kept` slot (LOW-1).
        if let Err(err) = self.group.paged_kv_apply_write_plan(&write_plan, &prev_tables) {
            let alloc = self.paged_kv.as_mut().unwrap();
            alloc.rollback(snap);
            for p in &write_plan.table_patches {
                alloc.mark_slot_table_dirty(p.slot);
            }
            if !write_plan.cow_copies.is_empty()
                && (!write_plan.evictions.evicted_kept_slots.is_empty()
                    || !write_plan.evictions.evicted_checkpoints.is_empty())
            {
                alloc.apply_fail_closed_evictions(&write_plan.evictions);
                let _ = self.apply_paged_evictions(&write_plan.evictions);
            }
            return Err(err);
        }
        let fail_close_restore = |this: &mut Self, snap: crate::paged_kv::AllocatorSnapshot, evicted: &crate::paged_kv::EvictionPlan| {
            // LOW-A: Explicitly wipe `new_slot`'s GPU page table to `UNALLOCATED_PAGE` before
            // rolling back `alloc` so stale mappings never linger on GPU after a partial restore.
            let clear_len = prev_tables[new_slot]
                .iter()
                .rposition(|&p| p >= 0)
                .map(|i| i + 1)
                .unwrap_or(0)
                .max(record.num_pages);
            if clear_len > 0 {
                let clear_patch = crate::paged_kv::PageTablePatch {
                    slot: new_slot,
                    first_page: 0,
                    phys_pages: vec![crate::paged_kv::UNALLOCATED_PAGE; clear_len],
                };
                if this
                    .group
                    .paged_kv_apply_patch(&clear_patch, &prev_tables[new_slot])
                    .is_err()
                {
                    if let Some(alloc) = this.paged_kv.as_mut() {
                        alloc.mark_slot_table_dirty(new_slot);
                    }
                }
            }
            this.paged_kv.as_mut().unwrap().rollback(snap);
            if let Some(alloc) = this.paged_kv.as_mut() {
                if alloc.is_slot_kept(new_slot) {
                    alloc.release_kept_slot(new_slot);
                }
                alloc.apply_fail_closed_evictions(evicted);
            }
            let _ = this.release_slot(new_slot);
            let _ = this.apply_paged_evictions(evicted);
        };
        if let Err(err) = self
            .group
            .paged_kv_unpark_slot(new_slot, &new_phys, &record.gpu_metas, slab_words)
        {
            fail_close_restore(self, snap, &write_plan.evictions);
            return Err(err);
        }
        // Evict any Kept slot / checkpoint invalidated when allocating restore pages.
        write_plan.evictions.evicted_kept_slots.retain(|&s| s != new_slot);
        if let Err(err) = self.apply_paged_evictions(&write_plan.evictions) {
            fail_close_restore(self, snap, &write_plan.evictions);
            return Err(err);
        }

        // Install restored host metadata onto `new_slot`.
        if new_slot == self.active_slot {
            let prev_history = std::mem::replace(&mut self.history, record.history.clone());
            let prev_images = std::mem::replace(&mut self.images, record.images.clone());
            let prev_hidden = std::mem::replace(&mut self.final_hidden, record.final_hidden.clone());
            if let Err(err) = self.sync_rope() {
                self.history = prev_history;
                self.images = prev_images;
                self.final_hidden = prev_hidden;
                fail_close_restore(self, snap, &write_plan.evictions);
                return Err(err);
            }
        } else {
            self.slot_meta[new_slot] = VramSlotMeta {
                history: record.history.clone(),
                images: record.images.clone(),
                final_hidden: record.final_hidden.clone(),
            };
        }
        self.slots[new_slot].status = SlotStatus::Active;
        self.slots[new_slot].planned_tokens = record.planned_tokens;
        self.slots[new_slot].last_used = Instant::now();
        if self.last_kept_slot == Some(new_slot) {
            self.last_kept_slot = None;
        }
        Ok(Some(new_slot))
    }

    /// Synchronize device RoPE delta and table with `self.images` and `self.history.len()`
    /// without zeroing host-side mirrors (`self.rope_delta`/`self.rope_table`), so transitioning
    /// from an image slot to a text slot always pushes the cleared delta/table to GPU (P0-2).
    fn sync_rope(&mut self) -> Result<()> {
        self.set_rope_delta(self.history.len())?;
        if self.images.is_empty() && std::mem::take(&mut self.rope_table) {
            self.group.rope_rows(0, &[])?;
        }
        Ok(())
    }

    /// Tokens held by S1 slot `slot` without switching GPU state.
    pub fn held_slot(&self, slot: usize) -> &[u32] {
        if slot == self.active_slot {
            &self.history
        } else if self.vram_slots >= 2 {
            self.slot_meta
                .get(slot)
                .map_or(&[], |meta| meta.history.as_slice())
        } else {
            self.slots
                .get(slot)
                .and_then(|m| m.state.as_ref())
                .map_or(&[], |st| st.tokens.as_slice())
        }
    }

    /// Reset ONLY VRAM slot `slot`'s metadata and GPU recurrent/DFlash2 states without disturbing other slots.
    pub fn reset_vram_slot(&mut self, slot: usize) -> Result<()> {
        if self.vram_slots < 2 {
            return if slot == self.active_slot { self.reset() } else { Ok(()) };
        }
        if slot >= self.vram_slots {
            return Err(format!("invalid qwen4exp VRAM slot {slot} (total {})", self.vram_slots));
        }
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.planned_tokens = 0;
        }
        if slot == self.active_slot {
            self.history.clear();
            self.images.clear();
            self.final_hidden = None;
            // Sync GPU RoPE shadow cache (NEVER zero `self.rope_delta` directly).
            self.sync_rope()?;
        } else {
            self.slot_meta[slot] = VramSlotMeta::default();
        }
        if let Some(alloc) = self.paged_kv.as_mut() {
            let prev_table = alloc.slot_table(slot).to_vec();
            let had_pages = prev_table.iter().rposition(|&p| p >= 0).map(|i| i + 1).unwrap_or(0);
            if alloc.is_slot_active(slot) {
                alloc.cancel_active_slot(slot);
            } else if alloc.is_slot_kept(slot) {
                alloc.release_kept_slot(slot);
            }
            if had_pages > 0 {
                let patch = crate::paged_kv::PageTablePatch {
                    slot,
                    first_page: 0,
                    phys_pages: vec![crate::paged_kv::UNALLOCATED_PAGE; had_pages],
                };
                if let Err(err) = self.group.paged_kv_apply_patch(&patch, &prev_table) {
                    if let Some(alloc) = self.paged_kv.as_mut() {
                        alloc.mark_slot_table_dirty(slot);
                    }
                    return Err(err);
                }
            }
        }
        self.group.reset_vram_slot(slot)
    }

    /// Switch the live GPU sequence state to S1 slot `target`, saving the outgoing slot's
    /// positional K/V + indexer + recurrent state and restoring `target`'s state.
    /// Strict no-op when `target == self.active_slot` (`N == 1` fast path pays zero overhead).
    pub fn switch_slot(&mut self, target: usize) -> Result<()> {
        if target >= self.slots.len() {
            return Err(format!("invalid qwen4exp S1 slot {target} (total {})", self.slots.len()));
        }
        if target == self.active_slot {
            self.sync_dirty_paged_table(target)?;
            return Ok(());
        }
        if self.vram_slots >= 2 {
            let started = Instant::now();
            if let Some(parked) = self.parked.take() {
                self.discard(parked)?;
            }
            let prev = self.active_slot;
            self.slot_meta[prev] = VramSlotMeta {
                history: std::mem::take(&mut self.history),
                images: std::mem::take(&mut self.images),
                final_hidden: self.final_hidden.take(),
            };
            if let Err(err) = self.group.select_vram_slot(target) {
                let back = std::mem::take(&mut self.slot_meta[prev]);
                self.history = back.history;
                self.images = back.images;
                self.final_hidden = back.final_hidden;
                return Err(err);
            }
            self.active_slot = target;
            let next = std::mem::take(&mut self.slot_meta[target]);
            self.history = next.history;
            self.images = next.images;
            self.final_hidden = next.final_hidden;
            // `self.rope_delta` still holds the GPU's previous slot value; `sync_rope()` diffs and updates GPU.
            self.sync_rope()?;
            self.sync_dirty_paged_table(target)?;
            self.last_switch_seconds = started.elapsed().as_secs_f64();
            return Ok(());
        }
        let started = Instant::now();
        // Multi-slot concurrent state supersedes single-slot `self.parked`.
        if let Some(parked) = self.parked.take() {
            self.discard(parked)?;
        }
        let prev = self.active_slot;
        // 1. Save outgoing active slot `prev` (only when non-empty).
        if !self.history.is_empty() {
            let len = self.history.len();
            match self.save_positions(0, len, true) {
                Ok(positions) => {
                    if let Err(err) = self.group.checkpoint(CONCURRENT_SLOT_BASE + prev, true) {
                        let _ = self.group.release_positions(positions);
                        return Err(err);
                    }
                    let dflash2_ring = if self.dflash2_active() {
                        match self.group.dflash2_save_ring() {
                            Ok(ring) => Some(ring),
                            Err(err) if err.ends_with(HOST_NO_MEMORY) => None,
                            Err(err) => {
                                eprintln!("WARN Straydog: DFlash2 ring save failed ({err}); will reset on resume");
                                None
                            }
                        }
                    } else {
                        None
                    };
                    self.slots[prev].state = Some(SlotState {
                        tokens: std::mem::take(&mut self.history),
                        final_hidden: self.final_hidden.take(),
                        positions: Some(positions),
                        images: std::mem::take(&mut self.images),
                        has_recurrent: true,
                        dflash2_ring,
                    });
                }
                Err(err) if err.ends_with(HOST_NO_MEMORY) && self.slots[prev].status != SlotStatus::Active => {
                    // Outgoing slot is Kept/Free, not Active: drop it gracefully so the incoming
                    // request is never killed by an unrelated kept conversation (P1-4).
                    eprintln!("Straydog: dropping kept S1 slot {prev} due to host memory pressure");
                    self.history.clear();
                    self.final_hidden = None;
                    self.images.clear();
                    self.slots[prev].state = None;
                    self.slots[prev].status = SlotStatus::Free;
                    self.slots[prev].planned_tokens = 0;
                    if self.last_kept_slot == Some(prev) {
                        self.last_kept_slot = None;
                    }
                }
                Err(err) => return Err(err),
            }
        } else {
            self.slots[prev].state = None;
            self.final_hidden = None;
            self.images.clear();
        }
        // 2. Restore incoming slot `target`.
        self.active_slot = target;
        match self.slots[target].state.take() {
            Some(mut st) if !st.tokens.is_empty() => {
                let restore_res: Result<()> = (|| {
                    self.ensure_kv(st.tokens.len())?;
                    if let Some(mut pos) = st.positions.take() {
                        let r = self.group.restore_positions(&mut pos);
                        let rel = self.group.release_positions(pos);
                        r?;
                        rel?;
                    }
                    if st.has_recurrent {
                        self.group.checkpoint(CONCURRENT_SLOT_BASE + target, false)?;
                    }
                    self.history = st.tokens;
                    self.final_hidden = st.final_hidden;
                    self.images = st.images;
                    let hist_len = self.history.len();
                    self.sync_rope()?;
                    if self.dflash2_active() {
                        let ring_matches = |ring: &[crate::gpu::DFlash2RingSnapshot]| -> bool {
                            let Some(first) = ring.first() else { return false };
                            first.ring_end == hist_len as u64
                                && ring.iter().all(|s| s.ring_begin == first.ring_begin && s.ring_end == first.ring_end)
                        };
                        if let Some(ring) = st.dflash2_ring.take().filter(|r| ring_matches(r)) {
                            if let Err(err) = self.group.dflash2_restore_ring(&ring) {
                                eprintln!("WARN Straydog: DFlash2 ring restore failed ({err}); resetting ring");
                                self.reset_dflash2(hist_len)?;
                            }
                        } else {
                            self.reset_dflash2(hist_len)?;
                        }
                    } else {
                        self.reset_dflash2(hist_len)?;
                    }
                    let noted = self.history.clone();
                    self.draft_note(&noted);
                    Ok(())
                })();
                if let Err(err) = restore_res {
                    if let Some(pos) = st.positions.take() {
                        let _ = self.group.release_positions(pos);
                    }
                    self.images.clear();
                    let _ = self.reset();
                    let _ = self.sync_rope();
                    return Err(err);
                }
            }
            other => {
                if let Some(mut st) = other {
                    if let Some(pos) = st.positions.take() {
                        let _ = self.group.release_positions(pos);
                    }
                }
                self.images.clear();
                self.reset()?;
                self.sync_rope()?;
            }
        }
        self.last_switch_seconds = started.elapsed().as_secs_f64();
        Ok(())
    }

    /// Non-destructively pick the best available S1 slot for `prompt` (prefers genuine
    /// continuation `Kept` slot, then `Free` slot, then longest-prefix / LRU `Kept` slot, never `Active`).
    pub fn peek_slot_for_prompt(&self, prompt: &[u32]) -> Option<usize> {
        let views: Vec<(SlotStatus, &[u32], Instant)> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, m)| (m.status, self.held_slot(i), m.last_used))
            .collect();
        pick_qwen_slot_candidate(&views, self.last_kept_slot, prompt)
    }

    /// Acquire an S1 slot (`Free` / `Kept` -> `Active`), returning `Ok(None)` when all slots are
    /// `Active` or Paged KV admission is temporarily deferred for `prompt + max_new`.
    pub fn acquire_slot(&mut self, prompt: &[u32], max_new: usize) -> Result<Option<usize>> {
        let Some(slot) = self.peek_slot_for_prompt(prompt) else {
            return Ok(None);
        };
        if self.slots[slot].status == SlotStatus::Active {
            return Ok(None);
        }
        let mut reused_paged_phys = Vec::new();
        if self.slots[slot].status == SlotStatus::Kept {
            let held = self.held_slot(slot);
            let common = shared(held, prompt);
            if common == 0 {
                self.release_slot(slot)?;
            } else if let Some(alloc) = self.paged_kv.as_ref() {
                reused_paged_phys = alloc.allocated_phys_pages(slot, common);
            }
        }
        if self.paged_kv.is_some() {
            let max_drafts = self.drafts.max(self.copy_drafts);
            let (snap, prev_table, outcome, clear_tail) = {
                let alloc = self.paged_kv.as_mut().unwrap();
                let snap = alloc.snapshot();
                let prev_table = alloc.slot_table(slot).to_vec();
                let prev_alloc_len = prev_table.iter().rposition(|&p| p >= 0).map(|i| i + 1).unwrap_or(0);
                // Slot is guaranteed `Free` or `Kept` in `self.slots`; clear any stale out-of-band
                // auto-admission (e.g. cut-short startup warm-up) before admitting cleanly.
                if alloc.is_slot_active(slot) {
                    alloc.cancel_active_slot(slot);
                }
                let outcome = alloc.try_admit(slot, prompt.len(), max_new, max_drafts, &reused_paged_phys)?;
                let clear_tail = if matches!(outcome, crate::paged_kv::AdmitOutcome::Admitted { .. })
                    && prev_alloc_len > reused_paged_phys.len()
                {
                    Some(crate::paged_kv::PageTablePatch {
                        slot,
                        first_page: reused_paged_phys.len(),
                        phys_pages: vec![
                            crate::paged_kv::UNALLOCATED_PAGE;
                            prev_alloc_len - reused_paged_phys.len()
                        ],
                    })
                } else {
                    None
                };
                (snap, prev_table, outcome, clear_tail)
            };
            if matches!(outcome, crate::paged_kv::AdmitOutcome::Deferred { .. }) {
                self.paged_kv.as_mut().unwrap().rollback(snap);
                return Ok(None);
            }
            if let Some(patch) = clear_tail {
                if let Err(err) = self.group.paged_kv_apply_patch(&patch, &prev_table) {
                    let alloc = self.paged_kv.as_mut().unwrap();
                    alloc.rollback(snap);
                    alloc.mark_slot_table_dirty(slot);
                    return Err(err);
                }
            }
        }
        self.slots[slot].status = SlotStatus::Active;
        self.slots[slot].last_used = Instant::now();
        Ok(Some(slot))
    }

    /// Release an S1 slot (`keep = true` -> `Kept`, `false` -> `Free` with parked buffers freed).
    pub fn finish_slot(&mut self, slot: usize, keep: bool) -> Result<()> {
        if slot >= self.slots.len() {
            return Ok(());
        }
        self.slots[slot].planned_tokens = 0;
        let mut keep = keep;
        if self.paged_kv.is_some() {
            match self.group.paged_kv_oob_check() {
                Ok(0) => {}
                Ok(flag) => {
                    eprintln!("ERROR Straydog SharedPaged KV detected out-of-bounds page access (flag={flag:#x}) on slot {slot}; forcing release");
                    keep = false;
                }
                Err(err) => {
                    eprintln!("WARN Straydog SharedPaged KV OOB check failed on slot {slot}: {err}");
                }
            }
        }
        if keep {
            if let Some(alloc) = self.paged_kv.as_mut() {
                alloc.complete_slot_to_kept(slot);
            }
            self.slots[slot].status = SlotStatus::Kept;
            self.slots[slot].last_used = Instant::now();
            self.last_kept_slot = Some(slot);
            Ok(())
        } else {
            self.release_slot(slot)
        }
    }

    /// Reset and release S1 slot `slot` to `Free`, freeing any parked VRAM/host position copies
    /// without disturbing other active or kept slots.
    pub fn release_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Ok(());
        }
        self.slots[slot].status = SlotStatus::Free;
        self.slots[slot].planned_tokens = 0;
        if self.last_kept_slot == Some(slot) {
            self.last_kept_slot = None;
        }
        if self.vram_slots >= 2 {
            // Always reset DeltaNet / PLE / DFlash2 on VRAM slot release even if history was empty (Design §3.1).
            return self.reset_vram_slot(slot);
        }
        if let Some(mut st) = self.slots[slot].state.take() {
            if let Some(pos) = st.positions.take() {
                self.group.release_positions(pos)?;
            }
        }
        if slot == self.active_slot {
            self.reset()?;
        }
        Ok(())
    }

    /// Runtime RAM / parked-KV admission check for `qwen4exp` S1 concurrent slots.
    /// Clamps `effective_parallel` to `1` (`pressure = "ram"`) when available host RAM drops
    /// below `TEND_FLOOR_BYTES` (3 GiB) or total active+kept+expected positional copies exceed `park_budget`.
    pub fn admission_check(&mut self, expected_new_tokens: usize) -> AdmissionState {
        if self.total_slots <= 1 {
            return AdmissionState {
                effective_parallel: 1,
                pressure: "none",
                evict_kept_slot: None,
            };
        }
        if self.vram_slots >= 2 {
            let avail = crate::host::available_bytes();
            let ram_low = avail > 0 && avail < crate::host::TEND_FLOOR_BYTES;
            if ram_low {
                return AdmissionState {
                    effective_parallel: 1,
                    pressure: "ram",
                    evict_kept_slot: None,
                };
            }
            if let Some(alloc) = self.paged_kv.as_ref() {
                if expected_new_tokens > 0
                    && !alloc.can_admit_additional(expected_new_tokens, self.drafts.max(self.copy_drafts))
                {
                    return AdmissionState {
                        effective_parallel: alloc.active_slot_count().max(1),
                        pressure: "vram",
                        evict_kept_slot: None,
                    };
                }
            }
            return AdmissionState {
                effective_parallel: self.vram_slots,
                pressure: "none",
                evict_kept_slot: None,
            };
        }
        let avail = crate::host::available_bytes();
        let ram_low = avail > 0 && avail < crate::host::TEND_FLOOR_BYTES;
        let pos_bytes = self.group.position_bytes();
        let held_tokens: usize = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, m)| m.status != SlotStatus::Free)
            .map(|(i, m)| self.held_slot(i).len().max(m.planned_tokens))
            .sum();
        let projected_bytes = (held_tokens.saturating_add(expected_new_tokens) as u64).saturating_mul(pos_bytes);
        let budget_pressured = self.park_budget > 0 && projected_bytes > self.park_budget;
        if ram_low || budget_pressured {
            // Release oldest Kept slot (preferring unprotected first, falling back to `last_kept_slot`
            // if pressured with no other Kept candidate — P1-5).
            let mut kept: Vec<(usize, usize, Instant)> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, m)| m.status == SlotStatus::Kept)
                .map(|(i, m)| (usize::from(Some(i) == self.last_kept_slot), i, m.last_used))
                .collect();
            kept.sort_by_key(|&(prot, _, ts)| (prot, ts));
            if let Some((_, evict, _)) = kept.first().copied() {
                let _ = self.release_slot(evict);
            }
            return AdmissionState {
                effective_parallel: 1,
                pressure: "ram",
                evict_kept_slot: None,
            };
        }
        AdmissionState {
            effective_parallel: self.total_slots,
            pressure: "none",
            evict_kept_slot: None,
        }
    }

    /// Room in the K/V for `positions`. A parked sequence's copies have the old pitches and go; the
    /// live sequence and the checkpoints below it stay.
    ///
    /// A growth that finds no memory gives locked layers back and asks again ([`Model::give_back`]): the page locks are an optimisation of the CPU's
    /// experts and the K/V of a conversation is not. Only with no layer left to give back does the request fail, with [`KV_NO_MEMORY`].
    ///
    /// A K/V in VRAM grows the same way and takes its bytes from the expert slots for good ([`Model::grow_vram_kv`]).
    /// Between requests: where the held sequence has come within `headroom` positions of the K/V's capacity, grow the K/V now (in VRAM, by
    /// its own rule, to hold the sequence and `headroom` more), so that the next request, an agent's follow-up most often, does not wait for
    /// the growth at its start. Nothing where the K/V is in host memory or would move there (that is the next request's to decide). The
    /// capacities before and after and the seconds it took, where it grew. (A partly resident Qwen4-35B-A3B on an RTX 5070 Ti, context 262,144:
    /// a four-turn agent job grew its K/V two or three times, 0.26-0.35 s each, at the start of a request.)
    pub fn grow_kv_ahead(&mut self, headroom: usize) -> Result<Option<(usize, usize, f64)>> {
        let wanted = self.history.len().saturating_add(headroom).min(self.context);
        if !self.partial || self.host_kv || self.history.is_empty() || wanted <= self.kv_capacity || self.vram_kv_target(wanted).is_none() {
            return Ok(None);
        }
        let (before, began) = (self.kv_capacity, std::time::Instant::now());
        self.ensure_kv(wanted)?;
        Ok(Some((before, self.kv_capacity, began.elapsed().as_secs_f64())))
    }

    /// At a partly resident model's first request: where the K/V it started with in VRAM is more than a tenth of what it shares with the
    /// expert slots, it moves to host memory, empty, and the slots take its VRAM. There the slots it would cost are worth more than reading
    /// the K/V in VRAM: Qwen4-35B-A3B at --vram 5.5 on an RTX 5070 Ti (0.37 GiB of K/V beside 1,081 slots, 14%), an agent's four-turn job
    /// at context 262,144, alternated twice: decode 100.8/99.8 -> 104.0/105.2 tok/s with the K/V in host memory and 1,218 slots, replies of
    /// 1,000 tokens or more as fast or faster at 15-56K; Qwen3.8-Flash-Next UD-IQ1_S there (24%) the same or faster. Where the K/V is a small
    /// part of it (that GPU at VRAM auto: 0.37 GiB beside 7.4 GB, 5%) it stays: replies past 30K 154.1 against 140.6 tok/s in host memory.
    fn kv_to_host_if_crowding(&mut self) -> Result<()> {
        if !self.partial || self.host_kv || self.kv_vram_limit == u64::MAX {
            return Ok(());
        }
        let kv = kv_bytes_for(self.kv_capacity as u64, self.weights.drafter, crate::gpu::KvFormat::selected(), self.weights.shape);
        let cache = u128::from(self.group.expert_cache_bytes()?);
        if kv * KV_CROWDING_SHARE <= kv + cache {
            return Ok(());
        }
        eprintln!("Straydog K/V: {:.2} GiB beside {:.2} GiB of expert slots, more than a tenth of them: the K/V goes to host memory",
                  kv as f64 / (1u64 << 30) as f64, cache as f64 / (1u64 << 30) as f64);
        let growing = Instant::now();
        let cache_before = crate::gpu::kv_cache_retention_requested().then(|| self.group.kv_cache_retain_stats()).transpose()?;
        self.migrate_vram_kv_to_host(self.kv_capacity, growing, cache_before)
    }

    pub(super) fn ensure_kv(&mut self, positions: usize) -> Result<()> {
        if std::mem::take(&mut self.kv_place_pending) {
            self.kv_to_host_if_crowding()?;
        }
        if self.paged_kv.is_some() {
            if positions > self.kv_capacity {
                return Err("Straydog prompt plus output exceeds the allocated context".into());
            }
            let write_from = self.history.len();
            return self
                .ensure_paged_slot_writable(self.active_slot, write_from, positions.min(self.context))
                .map_err(|e| e.to_string());
        }
        if positions <= self.kv_capacity {
            return Ok(());
        }
        if self.vram_slots >= 2 {
            // Design §2.1: full-context VRAM slots never grow K/V dynamically.
            return Err("Straydog prompt plus output exceeds the allocated context".into());
        }
        // (the K/V's growth asks memory and commit: kept read-ahead buffers go first where the memory available would not hold them and 2 GiB
        // more, and where the commit left would not hold the growth beside them they go here and now, so that the growth counts the commit they
        // held: on an RTX 5070 Ti PC a 35,910-token request 10 s after a 2,076-token one found 2.11 GiB of commit left, where its growth asked
        // 2.15 (its margin among them), with two buffers of 1.1 GB kept, and failed)
        let will_migrate = !self.host_kv && self.vram_kv_target(positions).is_none();
        let host_commit_needed = if self.host_kv {
            self.kv_growth_cost(self.kv_least(positions))
        } else {
            self.kv_migration_cost(self.kv_least(positions))
        };
        let pooled: u64 = self.bank_pool.iter().map(|buffer| buffer.capacity() as u64).sum();
        if pooled > 0 {
            let short = (self.host_kv || will_migrate) && crate::host::commit_left().is_some_and(|(_, left)| host_commit_needed > left);
            if short {
                drop(std::mem::take(&mut self.bank_pool));
            } else if crate::host::prefetch_available_bytes() < pooled + (2 << 30) {
                let pool = std::mem::take(&mut self.bank_pool);
                self.bank_freeing.extend(std::thread::Builder::new().name("straydog-bank-free".into()).spawn(move || drop(pool)).ok());
            }
        }
        // (and the rows a pass kept, as the buffers: here and now where the commit left would not hold the growth beside them, so that it
        // counts the commit they held; on a thread where the memory available would not hold them and 2 GiB more)
        if let Some((rows, bytes)) = self.kept_rows.take() {
            let short = (self.host_kv || will_migrate) && crate::host::commit_left().is_some_and(|(_, left)| host_commit_needed > left);
            if short {
                self.let_go_of_rows_now(rows, bytes);
            } else if crate::host::prefetch_available_bytes() < rows.bytes() + (2 << 30) {
                self.let_go_of_rows(rows, bytes);
            } else {
                self.kept_rows = Some((rows, bytes));
            }
        }
        let growing = Instant::now();
        let cache_before = crate::gpu::kv_cache_retention_requested()
            .then(|| self.group.kv_cache_retain_stats()).transpose()?;
        if let Some(parked) = self.parked.take() {
            self.discard(parked)?;
        }
        if !self.host_kv {
            if let Some(target) = self.vram_kv_target(positions) {
                match self.grow_vram_kv(target, growing) {
                    Ok(()) => {
                        self.record_kv_cache_growth(cache_before)?;
                        self.after_kv_growth();
                        return Ok(());
                    }
                    Err(error) if error.ends_with(KV_NO_VRAM) && self.partial && self.kv_vram_limit < u64::MAX => {
                        eprintln!("Straydog K/V VRAM growth to {target} positions ran out of VRAM; migrating to host memory");
                    }
                    Err(error) => return Err(error),
                }
            }
            return self.migrate_vram_kv_to_host(positions, growing, cache_before);
        }
        // The size a growth that has begun is for: a layer is grown or it is not, and asking again finishes what was begun (a layer grown is skipped,
        // and layers of two sizes would be left if the size were chosen anew).
        let mut begun: Option<usize> = None;
        let capacity = loop {
            let attempt = begun.map_or_else(|| self.kv_capacity_for(positions), Ok).and_then(|capacity| {
                let pinned = self.pinned_other + self.bank_buffers_locked.load(std::sync::atomic::Ordering::Relaxed)
                    + attention_layers(self.weights.drafter, self.weights.shape) * capacity as u64 * kv_position_bytes();
                // (the limit waits for the locking behind "ready", whose reads it would cut short)
                if self.lock_pending.is_empty() {
                    crate::host::keep_resident(self.weights.host_memory_bytes, pinned, self.banks_bytes, self.in_place_now.load(std::sync::atomic::Ordering::Relaxed));
                }
                begun = Some(capacity);
                self.group.grow_kv(capacity as u64, self.history.len() as u64).map(|()| capacity)
            });
            let refused = match attempt {
                Ok(capacity) => break capacity,
                Err(error) if error.ends_with(KV_NO_MEMORY) => error,
                Err(error) => return Err(error),
            };
            let capacity = begun.unwrap_or_else(|| self.kv_least(positions));
            // (kept read-ahead buffers go before any locked layer: they are a pass's copies of the banks, not the CPU's experts)
            if !self.bank_pool.is_empty() {
                drop(std::mem::take(&mut self.bank_pool));
                continue;
            }
            // (and the rows a pass kept, before any locked layer)
            if let Some((rows, bytes)) = self.kept_rows.take() {
                self.let_go_of_rows_now(rows, bytes);
                continue;
            }
            if self.give_back(self.kv_growth_cost(capacity), &format!("a K/V growth to {capacity} positions"))?.is_none() {
                return Err(refused);
            }
        };
        self.kv_capacity = capacity;
        self.hold_memory();
        self.refresh_kv_ahead();
        // (what a growth costs a request: the case for growing by less than doubling)
        self.metric_add("kv_growth_seconds", growing.elapsed().as_secs_f64());
        self.record_kv_cache_growth(cache_before)?;
        self.after_kv_growth();
        Ok(())
    }

    pub(super) fn record_kv_cache_growth(&mut self, before: Option<[u64; 16]>) -> Result<()> {
        if let Some(before) = before {
            let after = self.group.kv_cache_retain_stats()?;
            for ((key, after), before) in crate::gpu::KV_CACHE_RETAIN_COUNTERS.iter().zip(after).zip(before) {
                self.metric_count(key, after.saturating_sub(before));
            }
        }
        Ok(())
    }

    /// What follows a growth of the K/V to [`Model::kv_capacity`], in host memory or in VRAM: the capacity as a request's metric, and the checkpoints'
    /// histories of the MTP layer's indexer, which keeps it after its blocks, moved to where the blocks end now.
    pub(super) fn after_kv_growth(&mut self) {
        self.last_metrics.insert("kv_capacity".into(), json!(self.kv_capacity));
        for checkpoint in self.checkpoints.values_mut() {
            if let Some(history) = checkpoint.history.as_mut() {
                history.move_history(self.kv_capacity as u64);
            }
        }
    }

    /// The K/V in VRAM grown for `positions`: twice over (to the context at most), as the host K/V is where the memory allows. Every device's
    /// expert slots give up their VRAM for the layers' longer K/V and take what is left after ([`crate::gpu::Backend::grow_kv`]), so the K/V takes
    /// its bytes from the slots for good, a slot for each 1.95 MiB of IQ3_S experts, and the pool is filled again from the experts' scores
    /// (a read of the slots' experts from host memory, whose time is the growth's, the line below says it). A device with no VRAM for the longer
    /// K/V refuses the request ([`KV_NO_VRAM`]) with every state as it was: what had grown stays at its size, and a later request asks again.
    pub(super) fn grow_vram_kv(&mut self, capacity: usize, began: Instant) -> Result<()> {
        let slots_before = self.group.slots().map_or(0, |(slots, _)| slots);
        self.group.grow_kv(capacity as u64, self.history.len() as u64)?;
        let (from, seconds) = (self.kv_capacity, began.elapsed().as_secs_f64());
        self.kv_capacity = capacity;
        self.metric_add("kv_growth_seconds", seconds);
        let slots_after = self.group.slots().map_or(0, |(slots, _)| slots);
        self.last_metrics.insert("kv_growth_slots".into(), json!([slots_before, slots_after]));
        eprintln!("Straydog K/V growth: {from} -> {capacity} positions in {seconds:.2} s, {slots_before} -> {slots_after} expert slots");
        Ok(())
    }

    /// Migrate a partially resident model's K/V from VRAM to mapped host memory for `positions`, preserving the live sequence,
    /// allocating `@kv:stage`, and reclaiming the old VRAM K/V into the expert slot pool. Retries with `give_back` on host commit refusal.
    pub(super) fn migrate_vram_kv_to_host(&mut self, positions: usize, growing: Instant, cache_before: Option<[u64; 16]>) -> Result<()> {
        let slots_before = self.group.slots().map_or(0, |(slots, _)| slots);
        let mut begun: Option<usize> = None;
        let capacity = loop {
            let attempt = begun.map_or_else(|| self.kv_capacity_for_migration(positions), Ok).and_then(|capacity| {
                let pinned = self.pinned_other + self.bank_buffers_locked.load(std::sync::atomic::Ordering::Relaxed)
                    + attention_layers(self.weights.drafter, self.weights.shape) * capacity as u64 * kv_position_bytes();
                if self.lock_pending.is_empty() {
                    crate::host::keep_resident(self.weights.host_memory_bytes, pinned, self.banks_bytes,
                                               self.in_place_now.load(std::sync::atomic::Ordering::Relaxed));
                }
                begun = Some(capacity);
                self.group.migrate_kv_to_host(capacity as u64, self.history.len() as u64, self.context as u64).map(|()| capacity)
            });
            let refused = match attempt {
                Ok(capacity) => break capacity,
                Err(error) if error.ends_with(KV_NO_MEMORY) => error,
                Err(error) => return Err(error),
            };
            let capacity = begun.unwrap_or_else(|| self.kv_least(positions));
            if !self.bank_pool.is_empty() {
                drop(std::mem::take(&mut self.bank_pool));
                continue;
            }
            if let Some((rows, bytes)) = self.kept_rows.take() {
                self.let_go_of_rows_now(rows, bytes);
                continue;
            }
            if self.give_back(self.kv_migration_cost(capacity), &format!("a K/V migration to host ({capacity} positions)"))?.is_none() {
                return Err(refused);
            }
        };
        let from = self.kv_capacity;
        self.host_kv = true;
        self.kv_capacity = capacity;
        self.hold_memory();
        self.refresh_kv_ahead();
        let seconds = growing.elapsed().as_secs_f64();
        self.metric_add("kv_growth_seconds", seconds);
        let slots_after = self.group.slots().map_or(0, |(slots, _)| slots);
        self.last_metrics.insert("kv_growth_slots".into(), json!([slots_before, slots_after]));
        self.last_metrics.insert("kv_migrated_to_host".into(), json!(true));
        eprintln!("Straydog K/V migration VRAM -> host: {from} -> {capacity} positions in {seconds:.2} s, {slots_before} -> {slots_after} expert slots");
        self.record_kv_cache_growth(cache_before)?;
        self.after_kv_growth();
        Ok(())
    }
}

/// Target VRAM K/V capacity for `positions`, or `None` when a partially resident model's minimum growth
/// (`(positions + 4096)` rounded up to 4096) exceeds `limit` bytes and should spill to mapped host memory.
pub(super) fn vram_kv_target_with(partial: bool, capacity: usize, positions: usize, context: usize, drafting: bool,
                                  format: crate::gpu::KvFormat, limit: u64, shape: Shape) -> Option<usize> {
    let next = vram_kv_capacity(partial, capacity, positions, context);
    if !partial || limit == u64::MAX {
        return Some(next);
    }
    if kv_fits_limit(next as u64, drafting, format, limit, shape) {
        return Some(next);
    }
    let least = (positions + 4096).div_ceil(4096).saturating_mul(4096).min(context);
    if kv_fits_limit(least as u64, drafting, format, limit, shape) {
        let cap = kv_max_positions_for_limit(drafting, format, limit, shape).min(context);
        return Some(next.min(cap).max(least));
    }
    None
}

/// The positions a K/V in VRAM grows to for `positions`, from `capacity`, in a context of `context`. A whole model in VRAM doubles (the fewest
/// growths: its K/V takes from nothing else). A partially resident one takes what it grows by from the expert slots, so it grows by a quarter, or
/// to what the sequence needs where that is more, in whole multiples of 4096 positions: doubling gave a 62.7K-token conversation 131,072
/// positions, 1.46 GiB, some 650 slots of an RTX 5070 Ti, where it needed half.
pub(super) fn vram_kv_capacity(partial: bool, capacity: usize, positions: usize, context: usize) -> usize {
    if !partial {
        return (positions + 4096).next_power_of_two().min(context);
    }
    let least = (positions + 4096).div_ceil(4096) * 4096;
    let quarter = (capacity + capacity / 4).div_ceil(4096) * 4096;
    least.max(quarter).min(context)
}

#[cfg(test)]
mod vram_kv_tests {
    use super::vram_kv_capacity;

    #[test]
    fn a_partially_resident_kv_grows_by_what_it_needs_or_a_quarter() {
        // (the 62.7K-token conversation that doubling gave 131,072 positions)
        assert_eq!(vram_kv_capacity(true, 32_768, 62_700, 262_144), 69_632);
        assert_eq!(vram_kv_capacity(true, 32_768, 33_000, 262_144), 40_960);
        assert_eq!(vram_kv_capacity(true, 69_632, 70_000, 262_144), 90_112);
        assert_eq!(vram_kv_capacity(true, 200_704, 250_000, 262_144), 258_048);
        assert_eq!(vram_kv_capacity(true, 258_048, 260_000, 262_144), 262_144);
        // (every size a whole number of 4096 positions, and never short of what is asked)
        for positions in [1, 4_095, 4_096, 40_001, 131_071] {
            let grown = vram_kv_capacity(true, 32_768, positions.max(32_769), 262_144);
            assert_eq!(grown % 4096, 0);
            assert!(grown >= positions.max(32_769));
        }
    }

    #[test]
    fn a_whole_model_in_vram_still_doubles() {
        assert_eq!(vram_kv_capacity(false, 32_768, 62_700, 262_144), 131_072);
        assert_eq!(vram_kv_capacity(false, 131_072, 200_000, 262_144), 262_144);
    }

    #[test]
    fn vram_kv_share_parsing_and_spill_thresholds() {
        use super::{kv_fits_limit, kv_max_positions_for_limit, kv_vram_limit_from_str, vram_kv_target_with};
        use crate::gpu::KvFormat;

        let budget = 12u64 << 30;
        assert_eq!(kv_vram_limit_from_str(None, budget).unwrap(), Some(budget / 4));
        assert_eq!(kv_vram_limit_from_str(Some(""), budget).unwrap(), Some(budget / 4));
        assert_eq!(kv_vram_limit_from_str(Some("0"), budget).unwrap(), None);
        assert_eq!(kv_vram_limit_from_str(Some("off"), budget).unwrap(), None);
        assert_eq!(kv_vram_limit_from_str(Some("1/8"), budget).unwrap(), Some(budget / 8));
        assert_eq!(kv_vram_limit_from_str(Some("1/6"), budget).unwrap(), Some(budget / 6));
        assert_eq!(kv_vram_limit_from_str(Some("0.25"), budget).unwrap(), Some(budget / 4));
        assert!(kv_vram_limit_from_str(Some("0.6"), budget).is_err());
        assert!(kv_vram_limit_from_str(Some("2/3"), budget).is_err());
        assert!(kv_vram_limit_from_str(Some("abc"), budget).is_err());

        // Qwen4 + MTP (11 attention layers, Q8): 1/8 of 12 GiB = 1.5 GiB holds ~131,072 positions.
        let limit_eighth = budget / 8;
        let cap = kv_max_positions_for_limit(true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4);
        assert_eq!(cap % 4096, 0);
        assert!(kv_fits_limit(cap as u64, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4));
        assert!(!kv_fits_limit((cap + 4096) as u64, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4));
        // Growing inside limit stays in VRAM (62.7K -> 69,632).
        assert_eq!(vram_kv_target_with(true, 32_768, 62_700, 262_144, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4), Some(69_632));
        // When the 1.25x quarter jump crosses the limit but `least` still fits, clamp to `cap` in VRAM.
        let near = cap - 8192;
        assert_eq!(vram_kv_target_with(true, near, near + 100, 262_144, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4), Some(cap));
        // Once `least` itself crosses the limit, return None to spill to host memory.
        assert_eq!(vram_kv_target_with(true, cap, cap + 1, 262_144, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4), None);
        // Full residency or u64::MAX limit never spills.
        assert_eq!(vram_kv_target_with(false, cap, cap + 1, 262_144, true, KvFormat::Q8, limit_eighth, crate::shape::QWEN4), Some(262_144));
        assert_eq!(vram_kv_target_with(true, cap, cap + 1, 262_144, true, KvFormat::Q8, u64::MAX, crate::shape::QWEN4), Some((cap + cap / 4).div_ceil(4096) * 4096));
    }
}

/// 4-aligned end of the prompt's leading system block (including its closing `<|im_end|>`):
/// Qwen3.8 emits one `<|im_start|>system\n...<|im_end|>\n` block; Qwen4 always emits a short
/// `<|im_start|>system\nReasoning effort is set to ...<|im_end|>\n` preamble (plus any tools)
/// followed by each `system`/`developer` message as a separate `<|im_start|>system\n...<|im_end|>\n`
/// block. Advancing across all consecutive leading `<|im_start|>system` blocks ensures Qwen4
/// checkpoints and caches both its preamble/tools and its full system prompt rather than stopping
/// at the ~10-token preamble.
pub(super) fn root_checkpoint_position(tokens: &[u32]) -> Option<usize> {
    let mut end = tokens.iter().position(|&token| token == IM_END)?;
    if tokens.get(..2) == Some(&[IM_START, SYSTEM_ROLE]) {
        loop {
            let mut next = end + 1;
            // Skip the template's single newline token between `<|im_end|>` and `<|im_start|>`.
            if tokens.get(next).is_some_and(|&token| token != IM_START) && tokens.get(next + 1) == Some(&IM_START) {
                next += 1;
            }
            if tokens.get(next..next + 2) != Some(&[IM_START, SYSTEM_ROLE]) {
                break;
            }
            match tokens[next + 2..].iter().position(|&token| token == IM_END) {
                Some(rel) => end = next + 2 + rel,
                None => break,
            }
        }
    }
    Some((end + 1) / 4 * 4)
}

/// Pure S1 slot candidate selection shared by `Model::peek_slot_for_prompt` and unit tests.
fn pick_qwen_slot_candidate(
    slots: &[(SlotStatus, &[u32], Instant)],
    last_kept_slot: Option<usize>,
    prompt: &[u32],
) -> Option<usize> {
    let mut best_cont: Option<(usize, usize)> = None;
    for (idx, &(status, held, _)) in slots.iter().enumerate() {
        if status == SlotStatus::Kept && !held.is_empty() {
            let common = shared(held, prompt);
            let genuine = common == held.len() || (common >= 64 && common.saturating_mul(2) >= held.len());
            if genuine && best_cont.is_none_or(|(_, best)| common > best) {
                best_cont = Some((idx, common));
            }
        }
    }
    if let Some((slot, _)) = best_cont {
        return Some(slot);
    }
    if let Some((slot, _)) = slots.iter().enumerate().find(|(_, (s, _, _))| *s == SlotStatus::Free) {
        return Some(slot);
    }
    let mut best_kept: Option<(usize, usize, usize, Instant)> = None;
    for (idx, &(status, held, ts)) in slots.iter().enumerate() {
        if status == SlotStatus::Kept && !held.is_empty() {
            let common = shared(held, prompt);
            let prot = usize::from(last_kept_slot == Some(idx));
            if common > 0
                && best_kept.is_none_or(|(_, best_c, best_p, best_ts)| {
                    common > best_c || (common == best_c && (prot, ts) < (best_p, best_ts))
                })
            {
                best_kept = Some((idx, common, prot, ts));
            }
        }
    }
    if let Some((slot, _, _, _)) = best_kept {
        return Some(slot);
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, (s, _, _))| *s == SlotStatus::Kept)
        .min_by_key(|(idx, (_, _, ts))| (usize::from(last_kept_slot == Some(*idx)), *ts))
        .map(|(idx, _)| idx)
}

#[cfg(test)]
mod root_tests {
    use super::*;

    #[test]
    fn plan_qwen_parallel_adapts_to_host_ram_and_state_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let rec = 50 * MIB;
        assert_eq!(plan_qwen_parallel(ParallelMode::Single, 100 * GIB, 14 * GIB, rec), (1, SlotLayout::Single, None));
        assert_eq!(plan_qwen_parallel(ParallelMode::Auto, 100 * GIB, 14 * GIB, rec), (2, SlotLayout::IndependentFull, None));
        // Low available RAM (< 11 GiB) clamps Auto to Single.
        assert_eq!(plan_qwen_parallel(ParallelMode::Auto, 8 * GIB, 14 * GIB, rec), (1, SlotLayout::Single, None));
        // Tight state budget (< 512 MiB) clamps Auto to Single.
        assert_eq!(plan_qwen_parallel(ParallelMode::Auto, 100 * GIB, 256 * MIB, rec), (1, SlotLayout::Single, None));
        // Explicit Fixed(2) works on ample RAM and clamps if RAM is exhausted.
        assert_eq!(plan_qwen_parallel(ParallelMode::Fixed(2), 100 * GIB, 14 * GIB, rec), (2, SlotLayout::IndependentFull, None));
        let (n_low, layout_low, warn_low) = plan_qwen_parallel(ParallelMode::Fixed(4), 6 * GIB, 14 * GIB, rec);
        assert_eq!((n_low, layout_low), (1, SlotLayout::Single));
        assert!(warn_low.is_some());
    }

    #[test]
    fn qwen_slot_selection_prefers_free_over_weak_prefix_and_never_picks_active() {
        let t0 = Instant::now();
        let t1 = t0 + std::time::Duration::from_secs(1);
        let held = [1u32, 2, 3, 4, 5, 6];
        let slots = [(SlotStatus::Kept, &held[..], t0), (SlotStatus::Free, &[][..], t1)];
        assert_eq!(pick_qwen_slot_candidate(&slots, Some(0), &[1, 99, 100]), Some(1));
        assert_eq!(pick_qwen_slot_candidate(&slots, Some(0), &[1, 2, 3, 4, 5, 6, 7]), Some(0));
        let all_active = [(SlotStatus::Active, &held[..], t0), (SlotStatus::Active, &[][..], t1)];
        assert_eq!(pick_qwen_slot_candidate(&all_active, None, &[1, 2, 3, 4, 5, 6, 7]), None);
    }

    #[test]
    fn qwen4_root_checkpoint_spans_preamble_and_system_messages() {
        const NL: u32 = 198;
        const USER: u32 = 846;
        // Qwen4 layout: ~10-token reasoning-effort preamble + 3000-token system prompt + user turn.
        let mut qwen4 = vec![IM_START, SYSTEM_ROLE, NL, 1, 2, 3, 4, 5, 6, IM_END, NL];
        qwen4.extend([IM_START, SYSTEM_ROLE, NL]);
        qwen4.extend(std::iter::repeat_n(42u32, 3000));
        qwen4.push(IM_END);
        let second_end = qwen4.len() - 1;
        qwen4.extend([NL, IM_START, USER, NL, 99, IM_END]);
        let root = root_checkpoint_position(&qwen4).unwrap();
        assert_eq!(root, (second_end + 1) / 4 * 4);
        assert!(root >= ROOT_MINIMUM);

        // Qwen3.8 single system block stops at the first <|im_end|>.
        let mut qwen38 = vec![IM_START, SYSTEM_ROLE, NL];
        qwen38.extend(std::iter::repeat_n(7u32, 2500));
        qwen38.push(IM_END);
        let first_end = qwen38.len() - 1;
        qwen38.extend([NL, IM_START, USER, NL, 99, IM_END]);
        assert_eq!(root_checkpoint_position(&qwen38), Some((first_end + 1) / 4 * 4));

        // Consecutive non-system (user) blocks are never merged.
        let mut users = vec![IM_START, USER, NL, 1, 2, 3, 4, IM_END, NL];
        let user1_end = 7;
        users.extend([IM_START, USER, NL, 5, 6, 7, 8, IM_END]);
        assert_eq!(root_checkpoint_position(&users), Some((user1_end + 1) / 4 * 4));
    }
}
