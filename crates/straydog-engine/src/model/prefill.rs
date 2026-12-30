use super::*;

impl Model {
    /// Advance the model over `tokens`; the logits after the last one when asked. It runs whole: a request's cancellation is read
    /// between its batches ([`Model::prefill_batches`]), so the held sequence ends where a whole batch ended, and the next request that
    /// shares it goes on from there. (Stopped between a batch's spans, the recurrent state the batch had begun could only be reset, with
    /// everything the batches before it read: a 90K prompt read for 17 minutes on an 8 GB GPU went whole, and its next request read it all
    /// again.)
    pub(super) fn forward(&mut self, tokens: &[u32], logits: bool) -> Result<(Option<Vec<f32>>, Option<f64>)> {
        // A partially resident model's batch that would be read as passes: its first pass says whether the slots hold this prompt's experts.
        // Where they do not (a new subject), every pass leaves routes to the CPU that a batch would stream to the GPU at once: 105 tokens of
        // a subject the slots had none of took 3.5 s as passes on two RTX 3090 (a slow host, a millisecond a CPU route) and 0.73 s as batches,
        // where a prompt the slots knew took 0.11 s as passes and 0.44 s as batches. The rest is then read as a batch.
        if self.partial && self.prompt_cold.is_none() && tokens.len() > 2 * PROMPT_ROWS && self.images.is_empty()
            && tokens.len() <= prompt_passes(self.prompt_passes_overlap())
        {
            let before = self.route_totals()[2];
            self.prompt_cold = Some(false);
            let first = self.forward(&tokens[..PROMPT_ROWS], false);
            let cold = first.is_ok() && self.route_totals()[2].saturating_sub(before) > (PROMPT_ROWS * COLD_PROMPT_ROUTES) as u64;
            self.prompt_cold = Some(cold);
            let rest = first.and_then(|_| self.forward(&tokens[PROMPT_ROWS..], logits));
            self.prompt_cold = None;
            if cold {
                self.metric_count("prefill_cold_batches", 1);
            }
            return rest;
        }
        let mut assist_layers = None;
        if self.history.len() + tokens.len() > self.context
            || tokens.iter().any(|token| *token as usize >= VOCABULARY && (*token < IMAGE_TOKEN || self.images.is_empty()))
        {
            return Err("Straydog token or context is out of range".into());
        }
        // Every write below lies in these positions: the layers' rows of the tokens, and the MTP
        // layer's pairs (from the row before them), whichever path they take (a verified short
        // prefill, a resident or pipelined one with the MTP rows on the host, stashed or kept, a
        // decode step), all from here.
        let start = self.history.len();
        let touches_image = self.set_rope(start, tokens.len())?;
        self.ensure_kv(start + tokens.len())?;
        self.protect(start.saturating_sub(usize::from(self.mtp_active())), start + tokens.len())?;
        self.prefetch_ple(&self.history, tokens)?;
        let passes = if self.resident { VERIFIED_PREFILL }
                     else if self.partial && self.prompt_cold != Some(true) { prompt_passes(self.prompt_passes_overlap()) }
                     else { 0 };
        let verified = tokens.len() > 1 && tokens.len() <= passes && !touches_image;
        // A text batch a fully resident model reads on the devices takes the rows the batch before it decoded ahead (prefill_batches), or
        // decodes its PLE rows on threads of their own while its token rows are decoded here and its first layer runs: the PLE layer then
        // waits only for what is left of them (an 8K read on two R9700: its PLE layer queued 23 ms sooner, the read 0-6 ms shorter).
        let ahead = tokens.len() > 1 && !verified && self.resident && self.images.is_empty();
        let prepared = self.prepared.take().filter(|prepared| ahead && prepared.of(&self.history, tokens));
        let mut prepared = match prepared {
            Some(prepared) => Some(prepared),
            None if ahead => Some(self.prepare_rows(&self.history, tokens, false)?),
            None => None,
        };
        if !ahead {
            self.prepare_next = None;
        }
        let embeddings = match prepared.as_mut().and_then(|prepared| prepared.rows.take()) {
            Some(rows) => rows.join().map_err(|_| "Straydog token rows could not be decoded".to_string())??,
            None if ahead => BatchRows::of(&self.weights, "token_embd.weight", &tokens.iter().map(|token| *token as i64).collect::<Vec<_>>())?,
            None => BatchRows::Floats(self.rows_at(start, tokens)?),
        };
        let previous = self.final_hidden.clone();
        let position = self.history.len() as u64;
        // Inside a pipelined prompt the last batch's rows stayed on the GPUs: a batch on the
        // verified or the one-token path pairs its first token with that batch's last row, read
        // back from where the MTP layer's device kept it (the next batch pairs from this one's).
        let previous = match previous {
            None if verified || tokens.len() == 1 => {
                let kept = self.kept_hidden()?;
                self.mtp_kept = 0;
                kept
            }
            previous => previous,
        };
        let hidden = if verified {
            let start = self.history.len();
            let rows = if self.prompt_passes_overlap() { self.prefill_passes_overlapped(tokens)? } else { self.prefill_verified(tokens)? };
            // forward records the tokens below, after the MTP layer has read the prompt.
            self.history.truncate(start);
            if self.mtp_active() {
                self.mtp_prompt(tokens, &rows, previous)?;
            }
            rows
        } else if tokens.len() > 1 {
            // With another device to keep them on, the prompt's rows never leave the GPUs.
            let stash = self.mtp_active() && !self.deferred && self.group.mtp_stash();
            let (tap_begin, tap_count) = self.arm_dflash2_prefill(start, start + tokens.len())?;
            let rows = self.resident_prefill(&embeddings, tokens, stash, logits || !self.deferred, prepared.map(|prepared| prepared.ple));
            if tap_count > 0 {
                if rows.is_ok() {
                    if self.group.parts() {
                        self.group.dflash2_gather_prefill_parts(tap_begin, tap_count, start, tokens.len())?;
                    }
                    self.finish_dflash2_prefill(tap_begin, tap_count)?;
                } else {
                    let _ = self.group.dflash2_arm_prefill(0, 0);
                }
            }
            let rows = rows?;
            if self.mtp_active() {
                if self.deferred || self.group.mtp_parts() {
                    // (the MTP layer in parts reads the rows both devices kept, deferred or not)
                    self.mtp_prompt_kept(tokens, previous)?;
                    if !self.deferred {
                        self.mtp_kept = 0;
                    }
                } else if stash {
                    self.mtp_prompt_resident(tokens, previous)?;
                } else {
                    self.mtp_prompt(tokens, &rows, previous)?;
                }
            }
            rows
        } else {
            let mut clock = Instant::now();
            let mut hidden = self.group.decode_span(0, 1, &tile(embeddings.floats()?, self.weights.shape), position)?;
            self.phase("step: first layer", &mut clock);
            let embeddings = self.ple_embeddings(tokens)?;
            self.phase("step: PLE rows wait", &mut clock);
            hidden = self.with_operands(Model::ple_operands, |group, operands| {
                group.ple("blk.1.", &hidden, &embeddings, operands)
            })?;
            self.phase("step: PLE layer", &mut clock);
            let layers = Instant::now();
            for (index, (begin, end)) in self.group.decoder_spans(1).into_iter().enumerate() {
                hidden = self.group.decode_span(begin, end, &hidden, position)?;
                self.phase(["step: layers (first device)", "step: layers (second device)"][index.min(1)], &mut clock);
            }
            let seconds = layers.elapsed().as_secs_f64();
            if !cfg!(feature = "cuda") || self.assist_script.is_some() {
                self.assist_pass(seconds)?;
            } else if self.assist_probing() {
                // Only a decode caller consumes this sample; prefill callers discard it.
                assist_layers = Some(seconds);
            }
            if self.dflash2_active() {
                self.group.dflash2_ingest_verify(position, 1)?;
            }
            if self.mtp_active() {
                // The MTP layer's pair of the row before, its token now known (the longer
                // prompts' paths write theirs from there too).
                self.mtp_prompt(tokens, &hidden, previous)?;
            }
            hidden
        };
        self.history.extend_from_slice(tokens);
        self.draft_note(tokens);
        self.final_hidden = (!hidden.is_empty()).then(|| last_row(&hidden, self.weights.shape).to_vec());
        if self.capture_back > 0 {
            // (the row before a checkpoint this batch took inside itself, capture_back rows before its last)
            let rows = self.row_count(&hidden);
            self.captured_hidden = (rows > self.capture_back).then(|| hidden[(rows - 1 - self.capture_back) * self.weights.shape.hc_width()..(rows - self.capture_back) * self.weights.shape.hc_width()].to_vec());
        }
        if !logits {
            return Ok((None, assist_layers));
        }
        self.head_logits(last_row(&hidden, self.weights.shape), tokens.len() == 1).map(|logits| (Some(logits), assist_layers))
    }

    pub(super) fn head_logits(&mut self, row: &[f32], step: bool) -> Result<Vec<f32>> {
        let mut clock = Instant::now();
        // (the head's mix and projection in one wait, into the last step's allocation, where both are on the last device; else a wait
        // and a copy to the host between them)
        let mut logits = std::mem::take(&mut self.logits_spare);
        let fused = self.with_operands(Model::head_operands, |group, operands| group.decode_head(operands, row, &mut logits))?;
        if !fused {
            if self.head_lora.is_some() {
                return Err("Straydog head LoRA requires fused GPU decode_head (output.weight and output_hc on the last device)".into());
            }
            let mixed = self.with_operands(
                |model| Ok(model.head_operands()?[..3].to_vec()),
                |group, operands| group.hyperconnection("output_hc", row, operands[0].clone(), &operands[1..]),
            )?;
            let output = self.with_operands(|model| Ok(vec![model.projection("output.weight")?]), |group, operands| {
                group.project_many(&[(operands[0].clone(), &mixed[..])])
            })?;
            logits = output.into_iter().next().unwrap();
        }
        if step {
            self.phase("step: head", &mut clock);
            if let Some(profile) = self.profile.as_mut() {
                profile.end_pass(1, 0.0);
            }
        }
        if let Some(digests) = self.logits_digests.as_mut() {
            let bytes: Vec<u8> = logits.iter().flat_map(|value| value.to_le_bytes()).collect();
            digests.push(format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&bytes)));
        }
        if let Some(capture) = self.logits_capture.as_mut() {
            capture.push(logits.clone());
        }
        Ok(logits)
    }

    /// The last processed token's four-stream hidden state.
    pub fn final_hidden(&self) -> Option<&[f32]> {
        self.final_hidden.as_deref()
    }

    /// Diagnostics: a digest of the live sequence's state that is valid (its positions' K/V and
    /// complete pooled blocks, the indexers' history, the recurrent state).
    pub fn state_digest(&mut self) -> Result<Vec<String>> {
        self.group.state_digest(self.history.len() as u64)
    }

    /// Tests only: let parked sequences hold at most `positions` positions, to run the paths of a
    /// budget too low for a swap or for a copy (model_gpu's parking scenarios).
    #[doc(hidden)]
    pub fn limit_parking(&mut self, positions: usize) {
        self.park_budget = positions as u64 * self.group.position_bytes();
    }

    /// Tests only: park each departing sequence whole at once, every position copied before any
    /// later prompt runs and all of them restored: the reference that parking only what later
    /// prompts overwrite must equal bit for bit (model_gpu's parking scenarios).
    #[doc(hidden)]
    pub fn park_whole(&mut self) {
        self.park_whole = true;
    }

    /// Diagnostics: the parked sequence's positions copied out (`from..to`, if any) and its length.
    pub fn parked_coverage(&self) -> Option<(Option<(usize, usize)>, usize)> {
        self.parked.as_ref().map(|parked| (parked.covered, parked.tokens.len()))
    }

    // ---- a system block's state, handed from one start of the engine to the next ----

    /// What a state of `tokens` tokens and a `hidden`-float hidden state is made of, section by section ([`crate::prefix`]).
    pub(super) fn prefix_sections(&self, tokens: usize, hidden: usize) -> Vec<(u64, u64)> {
        let mut plan = vec![(crate::gpu::section_tag("tokens"), 4 * tokens as u64), (crate::gpu::section_tag("hidden"), 4 * hidden as u64)];
        plan.extend(self.group.prefix_sections(tokens as u64, self.mtp_active()));
        plan
    }

    /// A digest of the layout of this model's prefix states: the same for models that read each other's, whatever decided it (the devices and
    /// how the layers are split, the K/V's placement, the drafter's layer).
    pub fn prefix_layout(&self) -> String {
        crate::prefix::layout_digest(&self.prefix_sections(4, 0))
    }

    /// The state of the system block this model holds the root of, as bytes ([`crate::prefix`]): the tokens, the last token's hidden state,
    /// and for every device the recurrent state the root checkpoint saved, the K/V and the indexer's blocks of its positions (which the held
    /// sequence still has as the root left them), and the MTP layer's indexer history. None unless the root exists and the held sequence still
    /// begins with its tokens.
    pub fn export_prefix(&mut self) -> Result<Option<Prefix>> {
        self.export_checkpoint("root")
    }

    /// The state a checkpoint of the held sequence is, as bytes: [`export_prefix`](Self::export_prefix)'s, of the checkpoint `kind`.
    /// The state of checkpoint `kind` ([`Model::export_conversation`]'s form), where the held sequence still begins with its tokens.
    pub fn export_checkpoint(&mut self, kind: &str) -> Result<Option<Prefix>> {
        let Some(root) = self.checkpoints.get(kind) else { return Ok(None) };
        let tokens = root.tokens.len();
        if tokens == 0 || tokens % 4 != 0 || shared(&self.history, &root.tokens) < tokens || self.mtp_active() != root.history.is_some() {
            return Ok(None);
        }
        let hidden = root.final_hidden.as_deref().unwrap_or(&[]);
        let plan = self.prefix_sections(tokens, hidden.len());
        let header = crate::prefix::header(tokens, hidden.len(), &plan);
        let size = header.len() as u64 + plan.iter().map(|(_, bytes)| *bytes).sum::<u64>();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size as usize).map_err(|_| format!("not enough host memory for {} MB of prefix state", size >> 20))?;
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&crate::prefix::token_bytes(&root.tokens));
        bytes.extend(hidden.iter().flat_map(|value| value.to_le_bytes()));
        self.group.export_prefix(root.slot, tokens as u64, root.history.as_ref(), &mut bytes)?;
        if bytes.len() as u64 != size {
            return Err(format!("Straydog prefix state is {} bytes where its layout has {size}", bytes.len()));
        }
        Ok(Some(Prefix { tokens, digest: crate::prefix::tokens_digest(&root.tokens), bytes }))
    }

    /// The checkpoint of the held conversation that is worth keeping for the next start: the deepest of the places a reply began (the last user
    /// message's, the one before's, the last tool result's) that the held sequence still begins with, at least [`PARK_MINIMUM`] tokens in. The
    /// next prompt of the same conversation begins with it, whatever the reply was.
    pub(super) fn conversation_checkpoint(&self) -> Option<&'static str> {
        ["turn", "step", "prior"].into_iter()
            .filter_map(|kind| self.checkpoints.get(kind).map(|checkpoint| (kind, checkpoint)))
            .filter(|(_, checkpoint)| checkpoint.tokens.len() >= PARK_MINIMUM && shared(&self.history, &checkpoint.tokens) == checkpoint.tokens.len())
            // (a conversation with an image in it is not kept: the rows of the image are not among the tokens, and a state read back could not tell them)
            .filter(|(_, checkpoint)| checkpoint.tokens.iter().all(|token| (*token as usize) < VOCABULARY))
            .max_by_key(|(_, checkpoint)| checkpoint.tokens.len())
            .map(|(kind, _)| kind)
    }

    /// The tokens, and the bytes, of the state [`export_conversation`](Self::export_conversation) would give: None when the held conversation has
    /// no checkpoint worth keeping. For a caller that decides, before the copy is made, whether the room for it is there.
    pub fn conversation_size(&self) -> Option<(usize, u64)> {
        let checkpoint = self.checkpoints.get(self.conversation_checkpoint()?)?;
        Some((checkpoint.tokens.len(), self.state_size(checkpoint.tokens.len(), checkpoint.final_hidden.as_ref().map_or(0, Vec::len))))
    }

    /// The bytes of a state of `tokens` tokens and a `hidden`-float hidden state: its header and sections.
    pub fn state_size(&self, tokens: usize, hidden: usize) -> u64 {
        let plan = self.prefix_sections(tokens, hidden);
        crate::prefix::header(tokens, hidden, &plan).len() as u64 + plan.iter().map(|(_, bytes)| *bytes).sum::<u64>()
    }

    /// The state of the conversation the model holds, at its last checkpoint ([`crate::prefix`], the same bytes as a system block's): the tokens
    /// up to the place the last reply began, and the sequence's recurrent state, K/V and indexer's blocks there. A later start that is handed it
    /// ([`import_conversation`](Self::import_conversation)) takes the next request of the conversation from there, whatever the reply was. None
    /// when the model holds no conversation with such a checkpoint.
    pub fn export_conversation(&mut self) -> Result<Option<Prefix>> {
        match self.conversation_checkpoint() {
            Some(kind) => self.export_checkpoint(kind),
            None => Ok(None),
        }
    }

    /// What an import of a state of `tokens` tokens and a `hidden`-float hidden state needs of this model, to be taken at once, under the lock that
    /// guards the model: the layout its sections must match, the parts to fill, the K/V's capacity they are made for. The state's bytes are then
    /// decoded ([`PrefixPlan::decode`]) without the model, and [`install_prefix`](Self::install_prefix) takes the result in another moment: a request
    /// is held up by neither for more than a few milliseconds.
    pub fn prefix_plan(&self, tokens: usize, hidden: usize) -> Result<PrefixPlan> {
        let refused = |why: &str| Err(format!("Straydog prefix state refused: {why}"));
        if tokens == 0 || tokens % 4 != 0 || tokens > self.kv_capacity || tokens + 1 >= self.context {
            return refused(&format!("{tokens} tokens do not fit this model's K/V and context"));
        }
        if hidden != 0 && hidden != self.weights.shape.hc_width() {
            return refused(&format!("a hidden state of {hidden} floats"));
        }
        let (saved, kept) = self.group.prefix_templates(tokens as u64, self.speculative > 0);
        Ok(PrefixPlan { tokens, hidden, sections: self.prefix_sections(tokens, hidden), saved, kept, recurrent: self.group.recurrent_sections(),
                        capacity: self.kv_capacity })
    }

    /// Take a decoded state ([`PrefixPlan::decode`] of `bytes`) as a parked sequence: a prompt that begins with its tokens resumes from them (the
    /// request's `resumed_from` is `prefix`), and one that does not drops it. Refused, with nothing changed, if the K/V grew since the plan was made
    /// (the places of its parts changed with it). The tokens held.
    pub fn install_prefix(&mut self, image: PrefixImage, bytes: &[u8]) -> Result<usize> {
        self.install_state(image, bytes, false)
    }

    pub(super) fn install_state(&mut self, image: PrefixImage, bytes: &[u8], kept: bool) -> Result<usize> {
        if image.capacity != self.kv_capacity {
            return Err("Straydog prefix state refused: the K/V grew while it was read".into());
        }
        let tokens = image.ids.len();
        // (what is parked gives way: it is a copy of a sequence this one is no longer than)
        if let Some(parked) = self.parked.take() {
            self.discard(parked)?;
        }
        self.group.write_recurrent(PARK_SLOTS[0], bytes, &image.recurrent)?;
        self.parked = Some(Parked { tokens: image.ids, final_hidden: image.final_hidden, slot: PARK_SLOTS[0], history: image.kept, saved: vec![image.saved],
                                    covered: Some((0, tokens)), root: !kept, kept });
        Ok(tokens)
    }

    /// Take a state [`export_prefix`](Self::export_prefix) made as a parked sequence, whole: [`prefix_plan`](Self::prefix_plan), decoding and
    /// [`install_prefix`](Self::install_prefix) in a row. Every size is checked against this model's own layout first, and anything that differs by a
    /// byte is refused with nothing changed.
    pub fn import_prefix(&mut self, bytes: &[u8]) -> Result<usize> {
        let parsed = crate::prefix::parse(bytes)?;
        if parsed.tokens == 0 || parsed.tokens % 4 != 0 || parsed.tokens + 1 >= self.context {
            return Err(format!("Straydog prefix state refused: {} tokens do not fit this model's context", parsed.tokens));
        }
        let image = self.prefix_plan_for(parsed.tokens, parsed.hidden, parsed.tokens)?.decode(&parsed)?;
        self.install_prefix(image, bytes)
    }

    /// Take a state [`export_conversation`](Self::export_conversation) made, as the sequence the next request that begins with its tokens
    /// continues (its `resumed_from` is `kept`): checked against this model's own layout to the byte, and refused with nothing changed if it
    /// differs by one. The K/V first has room for the state and for `positions` (the prompt that is to go on from it), so that the request does not
    /// grow it again and drop the state with its old places. The tokens held. Whatever the model held is parked, as for any request.
    pub fn import_conversation(&mut self, bytes: &[u8], positions: usize) -> Result<usize> {
        let parsed = crate::prefix::parse(bytes)?;
        if parsed.tokens == 0 || parsed.tokens % 4 != 0 || parsed.tokens + 1 >= self.context || positions > self.context {
            return Err(format!("Straydog prefix state refused: {} tokens do not fit this model's context", parsed.tokens));
        }
        let plan = self.prefix_plan_for(parsed.tokens, parsed.hidden, positions)?;
        let image = plan.decode(&parsed)?;
        self.install_state(image, bytes, true)
    }

    /// [`prefix_plan`](Self::prefix_plan) with the K/V grown to `positions` first, where it is short of them.
    pub(super) fn prefix_plan_for(&mut self, tokens: usize, hidden: usize, positions: usize) -> Result<PrefixPlan> {
        if tokens <= self.kv_capacity && positions <= self.kv_capacity {
            return self.prefix_plan(tokens, hidden);
        }
        // (a check of what the K/V's size does not decide, before it is grown for the state)
        if hidden != 0 && hidden != self.weights.shape.hc_width() {
            return Err(format!("Straydog prefix state refused: a hidden state of {hidden} floats"));
        }
        self.ensure_kv(tokens.max(positions))?;
        self.prefix_plan(tokens, hidden)
    }

    /// The tokens the model holds, in order: the last request's prompt and what its reply fed.
    pub fn held(&self) -> &[u32] {
        &self.history
    }

    /// Of `tokens`, how many the model holds already, in the live sequence or the parked one.
    pub fn held_prefix(&self, tokens: &[u32]) -> usize {
        let parked = self.parked.as_ref().map_or(&[][..], |parked| &parked.tokens[..]);
        shared(&self.history, tokens).max(shared(parked, tokens))
    }

    /// The error of a warm-up pass stopped between two spans ([`WARM_STOPPED`]). A span is waited for at its end, except where it is only
    /// queued (the layers in parts on two devices, a deferred prompt): with more than one device what they queued is waited for here, so that
    /// the reset after it finds every stream idle.
    pub(super) fn warm_stopped(&mut self) -> String {
        if self.group.backends.len() > 1 {
            let _ = self.group.prefill_settle();
        }
        WARM_STOPPED.to_string()
    }

    /// Keep prompt rows on each GPU between spans of at most four layers (one while the warm-up can be stopped, [`Model::set_warm_stop`]);
    /// rows cross the host only at device boundaries.
    /// `stash`: the MTP layer reads every final row from the first layer's workspace, so only
    /// the last comes back; otherwise speculation takes them all.
    /// `keep_rows`: whether the last span returns rows (a deferred batch before the last does not).
    /// `ple`: the batch's PLE rows on their way ([`Model::prepare_rows`]); else they are decoded when the PLE layer is queued.
    pub(super) fn resident_prefill(&mut self, embeddings: &BatchRows, tokens: &[u32], stash: bool, keep_rows: bool,
                                   mut ple: Option<std::thread::JoinHandle<Result<BatchRows>>>) -> Result<Vec<f32>> {
        let (steps, position) = (tokens.len() as u64, self.history.len() as u64);
        // (the warm-up's pass is thrown away, and a request that comes meanwhile is seen at every layer; any other pass runs in spans of four)
        let stop = self.warm_stop;
        let stopped = || stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::SeqCst));
        let spans = prefill_spans(&self.group.decoder_spans(1), if stop.is_some() { 1 } else { 4 });
        // (the decoder's last layer, whose span returns the rows kept)
        let layers = self.weights.shape.layers;
        if stopped() {
            return Err(self.warm_stopped());
        }
        // The prompt's embeddings start the first span; later spans continue on the device, and
        // rows move GPU to GPU where the next span is on the other device.
        match embeddings {
            BatchRows::Floats(rows) => self.group.prefill_embed(0, rows)?,
            BatchRows::Table(rows) => self.group.prefill_embed_table(0, rows)?,
        }
        let mut rows_out = Vec::new();
        let mut previous: Option<usize> = None;
        for (index, (first, last)) in spans.into_iter().enumerate() {
            // (before the rows are handed to the next device and the PLE layer is queued, so that no half of a step is left on a stream)
            if index > 0 && stopped() {
                return Err(self.warm_stopped());
            }
            if let Some(previous) = previous {
                self.group.prefill_handoff(previous, first, steps)?;
            }
            previous = Some(last - 1);
            if index == 1 {
                let embeddings = match ple.take() {
                    Some(ple) => self.prepared_ple(ple)?,
                    None => BatchRows::Floats(self.ple_embeddings(tokens)?),
                };
                self.with_operands(Model::ple_operands, |group, operands| match &embeddings {
                    BatchRows::Floats(rows) => group.prefill_ple("blk.1.", rows, operands),
                    BatchRows::Table(rows) => group.prefill_ple_table("blk.1.", rows, operands),
                })?;
                // (this batch's rows are on the devices: the next batch's decode begins, beside its layers)
                if let Some((before, next)) = self.prepare_next.take() {
                    self.prepared = Some(self.prepare_rows(&before, &next, true)?);
                }
            }
            // Speculation keeps every final row: the MTP layer reads the prompt's hidden states.
            let rows = match last {
                last if last != layers => 0,
                _ if !keep_rows => 0,
                // (a batch that takes a checkpoint inside itself also keeps its row before the checkpoint: the last capture_back + 1)
                _ => if self.mtp_active() && !stash && !self.deferred && !self.group.mtp_parts() { steps } else { (self.capture_back as u64 + 1).min(steps) },
            };
            let output = self.group.prefill_layers(first, last, None, position, steps, rows)?;
            if rows > 0 {
                rows_out = output;
            }
        }
        if stash && !self.group.prefill_handoff(self.weights.shape.layers - 1, 0, steps)? {
            return Err("Straydog could not keep the prompt rows for the MTP layer".into());
        }
        Ok(rows_out)
    }

    /// Advance the MTP layer's K/V over prologue rows starting at `position`.
    pub(super) fn mtp_layer(&mut self, rows: &[f32], position: u64) -> Result<()> {
        let steps = self.row_count(rows) as u64;
        if steps == 1 {
            self.group.verify_span(self.weights.shape.layers, self.weights.shape.layers + 1, rows, position)?;
        } else {
            self.group.prefill_layers(self.weights.shape.layers, self.weights.shape.layers + 1, Some(rows), position, steps, 0)?;
        }
        Ok(())
    }

    pub(super) fn mtp_operands(&self) -> Result<Vec<Operand<'_>>> {
        mtp_operands_of(&self.weights)
    }

    pub(super) fn mtp_prologue(&mut self, embeddings: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        self.with_operands(Model::mtp_operands, |group, operands| group.mtp_prologue(operands, embeddings, hidden))
    }

    /// A drafting step's operands: the MTP layer's prologue, then the head's mixer and the shared vocabulary head.
    pub(super) fn draft_operands(&self, head: bool) -> Result<Vec<Operand<'_>>> {
        let mut operands = self.mtp_operands()?;
        if head {
            operands.extend(self.mtp_head_operands()?);
        }
        Ok(operands)
    }

    /// One drafting step with the host out of its middle: the prologue over `embeddings` and `hidden` (`None`: the last row
    /// the layer's last step left on the device, of `previous` rows), the MTP layer, and the drafter's token for the last
    /// row through the layer's own mixer and the shared vocabulary head with its probability under the drafter.
    pub(super) fn draft_step(&mut self, embeddings: &[f32], hidden: Option<&[f32]>, previous: u64, position: u64, head: bool, top: usize)
                  -> Result<Option<crate::gpu::Draft>> {
        self.with_operands(|model| model.draft_operands(head), |group, operands| {
            group.draft_step(operands, position, embeddings, hidden, previous, top)
        })
    }

    /// [`Model::mtp_prompt`] with the prompt's rows kept on the GPUs (see [`Group::mtp_stash`]):
    /// the same pairs, in the same batches of 512.
    pub(super) fn mtp_prompt_resident(&mut self, tokens: &[u32], previous: Option<Vec<f32>>) -> Result<()> {
        let start = self.history.len();
        let previous = previous.filter(|_| start > 0);
        let (following, first) = if previous.is_some() { (tokens, start - 1) } else { (&tokens[1..], start) };
        for offset in (0..following.len()).step_by(512) {
            let end = (offset + 512).min(following.len());
            let embedded = self.rows_at(first + 1 + offset, &following[offset..end])?;
            // Pair j's hidden row is the prompt's row j, or row j - 1 after the previous row.
            let (row, earlier) = match previous.as_deref() {
                Some(row) if offset == 0 => (0, Some(row)),
                Some(_) => (offset - 1, None),
                None => (offset, None),
            };
            self.with_operands(Model::mtp_operands, |group, operands| {
                group.mtp_prompt_rows(operands, row, end - offset, earlier, &embedded, (first + offset) as u64)
            })?;
        }
        Ok(())
    }

    /// [`Model::mtp_prompt_resident`] inside a pipelined prefill: the batch's rows stay on the
    /// MTP layer's device after the row before them (carried there from the last batch, else
    /// `previous` from the host), and its pairs run on that device's stream with no host wait.
    pub(super) fn mtp_prompt_kept(&mut self, tokens: &[u32], previous: Option<Vec<f32>>) -> Result<()> {
        let start = self.history.len();
        let host = if self.mtp_kept == 0 { previous.filter(|_| start > 0) } else { None };
        let before = self.mtp_kept > 0 || host.is_some();
        self.group.mtp_keep(tokens.len() as u64, self.mtp_kept, host.as_deref())?;
        self.mtp_kept = tokens.len() as u64;
        let (following, first, row) = if before { (tokens, start - 1, 0) } else { (&tokens[1..], start, 1) };
        if following.is_empty() {
            return Ok(());
        }
        // (text: the token table's rows as the file holds them, expanded on the devices, where its format allows: BatchRows)
        let table = if self.images.is_empty() {
            self.weights.table_rows("token_embd.weight", &following.iter().map(|token| *token as i64).collect::<Vec<_>>())?
        } else { None };
        match table {
            Some(rows) => self.group.mtp_embed_table(&rows)?,
            None => self.group.mtp_embed(&self.rows_at(first + 1, following)?)?,
        }
        for offset in (0..following.len()).step_by(512) {
            let count = (following.len() - offset).min(512) as u64;
            self.with_operands(Model::mtp_operands, |group, operands| {
                group.mtp_prompt_kept(operands, (row + offset) as u64, offset as u64, count, (first + offset) as u64)
            })?;
        }
        if self.group.mtp_parts() {
            self.group.mtp_prompt_layer(first as u64, following.len() as u64)?;
        }
        Ok(())
    }

    /// Fill the MTP layer's K/V for a prompt batch: pair (hidden_t, token_t+1) sits at position t. The token's row at an image's
    /// position is the image's own (llama.cpp's MTP graph takes `inp->embd` there), through the layer's prologue as any.
    pub(super) fn mtp_prompt(&mut self, tokens: &[u32], rows: &[f32], previous: Option<Vec<f32>>) -> Result<()> {
        self.mtp_prompt_batched(tokens, rows, previous, 512, self.history.len())
    }

    pub(super) fn mtp_prompt_batched(&mut self, tokens: &[u32], rows: &[f32], previous: Option<Vec<f32>>, batch: usize, start: usize) -> Result<()> {
        let mut hidden: Vec<&[f32]> = rows.chunks_exact(self.weights.shape.hc_width()).take(self.row_count(rows) - 1).collect();
        let mut following: Vec<u32> = tokens[1..].to_vec();
        let mut first = start;
        if start > 0 {
            if let Some(previous) = previous.as_deref() {
                hidden.insert(0, previous);
                following.insert(0, tokens[0]);
                first = start - 1;
            }
        }
        let mut offset = 0;
        while offset < hidden.len() {
            let mut end = (offset + batch).min(hidden.len());
            // (a last pass of one row reads the delta alone: in a sequence with images it stays in the table's)
            if !self.images.is_empty() && hidden.len() - end == 1 {
                end -= 1;
            }
            let chunk: Vec<f32> = hidden[offset..end].concat();
            let embedded = self.rows_at(first + 1 + offset, &following[offset..end])?;
            let position = (first + offset) as u64;
            // (the prologue's rows straight into the layer on the device, not to the host and back: 2 x 85 MB of a 2,076-token prompt)
            let spanned = self.mtp_prologue_span && end - offset >= 2
                && self.with_operands(Model::mtp_operands, |group, operands| group.mtp_prologue_span(operands, &embedded, &chunk, position))?;
            if !spanned {
                let prologue = self.mtp_prologue(&embedded, &chunk)?;
                self.mtp_layer(&prologue, position)?;
            }
            offset = end;
        }
        Ok(())
    }

    pub(crate) fn draft_rows(&self) -> u64 {
        draft_rows_for(self.weights.shape.model, self.group.backends.len())
    }

    /// Note the tokens past draft_rows() among `tokens` (entering the history) for the draft's vocabulary.
    pub(super) fn draft_note(&mut self, tokens: &[u32]) {
        let rows = self.draft_rows();
        if self.draft_vocabulary {
            for &token in tokens {
                if u64::from(token) >= rows && (token as usize) < VOCABULARY && self.draft_extras.insert(token) {
                    self.draft_pending.push(token);
                }
            }
        }
    }

    /// The noted tokens' rows into the draft's vocabulary; when it is full, the history's tokens alone (the latest first).
    pub(super) fn draft_vocabulary_update(&mut self) -> Result<()> {
        let Some((pending, reset)) = self.draft_vocabulary_pending() else { return Ok(()) };
        let dflash2 = self.weights.dflash2;
        let rows = self.draft_rows();
        self.with_operands(|model| Ok(vec![model.projection("output.weight")?]), |group, operands| {
            if dflash2 {
                group.draft_vocabulary_dflash2(&operands[0], rows, &pending, reset)
            } else {
                group.draft_vocabulary(&operands[0], rows, &pending, reset)
            }
        })?;
        Ok(())
    }

    /// Initialize reduced draft vocabulary seeded with Japanese kana/punctuation, single-character CJK
    /// ideographs, and lowest-ID multi-character CJK tokens from `tokenizer.json` (used across both
    /// Qwen4-35B-A3B and Qwen3.8-Flash-Next, MTP and DFlash2, HIP and CUDA, single-GPU and multi-GPU).
    /// Falls back cleanly to full-vocabulary drafting if VRAM budget cannot fit the extra buffer.
    pub(super) fn init_seeded_draft_vocabulary(&mut self, head: &Operand, draft_rows: u64, dflash2: bool) -> Result<()> {
        if !self.group.supports_draft_vocabulary(dflash2)? {
            self.draft_vocabulary = false;
            return Ok(());
        }
        // Opt-in `STRAYDOG_PIPELINE_HEAD_SHARE=1` requires `extras == 0` on MTP head sharing.
        let skip_seed = !dflash2 && self.pipeline.head_share();
        let seed = if skip_seed {
            Vec::new()
        } else {
            self.weights.resources.get("tokenizer.json")
                .and_then(|json| crate::text::Text::new(json).ok())
                .map(|text| select_draft_seed_tokens(&text.token_bytes(), draft_rows, DRAFT_SEED_LIMIT))
                .unwrap_or_default()
        };
        let res = if dflash2 {
            self.group.draft_vocabulary_dflash2(head, draft_rows, &seed, true)
        } else {
            self.group.draft_vocabulary(head, draft_rows, &seed, true)
        };
        match res {
            Ok(true) => {
                if !dflash2 && self.group.backends.len() == 1 && self.weights.shape.model == crate::bundle::QWEN4 {
                    self.group.enable_single_draft_vocab(self.pipeline.frozen_slots())?;
                }
                self.draft_vocabulary = true;
                self.draft_extras.clear();
                self.draft_extras.extend(seed.iter().copied());
                self.draft_seed = seed;
                if self.group.backends.len() == 1 && self.weights.shape.model == crate::bundle::QWEN4 && !self.draft_seed.is_empty() {
                    eprintln!("Straydog draft vocabulary: {draft_rows} base + {} seeded extras (cap {DRAFT_EXTRAS})", self.draft_seed.len());
                }
                Ok(())
            }
            Ok(false) => {
                self.draft_vocabulary = false;
                Ok(())
            }
            Err(error) if error.contains("exceeds the VRAM budget") => {
                eprintln!("Straydog draft vocabulary skipped ({error}); using full vocabulary");
                self.draft_vocabulary = false;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// The tokens noted since the last update and whether the vocabulary starts again from the history's (taken: noted no more), or none.
    pub(super) fn draft_vocabulary_pending(&mut self) -> Option<(Vec<u32>, bool)> {
        if self.draft_pending.is_empty() {
            return None;
        }
        let rows = self.draft_rows();
        let reset = self.draft_extras.len() > DRAFT_EXTRAS;
        if reset {
            let (rebuilt, extras) = rebuild_draft_extras(&self.draft_seed, &self.history, rows, DRAFT_EXTRAS);
            self.draft_extras = extras;
            self.draft_pending = rebuilt;
        }
        Some((std::mem::take(&mut self.draft_pending), reset))
    }

    /// The cut of a partially resident model's drawn draft at position `at` (1 the first), from what the row it adds costs this machine at
    /// this budget, measured: for the first, one pass with a draft costs c passes without. A draft is kept with the overlap of the two
    /// distributions, which 2319 rows of a served run put near 0.45 + 0.4 * the drawn distribution's greatest probability (0.95 past 0.9).
    /// Weighing that overlap against c - 1 at the rate a pass already earns gives the line below, and the sweeps agree, tok/s by cut (0, 0.3,
    /// 0.45, 0.6): R9700 at --vram 8, c 1.36: 67.4, 67.1, 65.6, 64.4; at --vram 5, c 1.5: 52.1, 53.4, 52.9, 52.2; RTX 5070 Ti at --vram 12,
    /// c 1.65: 66.6, 68.1 at 0.4, 69.1 at 0.6. A later draft's row costs what the pass of one row more costs over the one before it, in
    /// passes of one row (c - 1 is that for the first); until that is known it is cut as the draft before it.
    pub(super) fn partial_drawn_cut(&self, at: usize) -> f32 {
        drawn_cut(&self.pass_seconds, at)
    }

    /// The cut of the draft at position `at` (1 the first): the chain of drafts ends before one whose product of probabilities falls below it.
    pub(super) fn draft_cut(&self, drawn: bool, at: usize) -> f32 {
        match (drawn, self.partial) {
            (true, true) => self.partial_drawn_cut(at),
            (true, false) => DRAWN_DRAFT_CUT,
            (false, true) => PARTIAL_DRAFT_CUT,
            (false, false) => if self.weights.shape.model == crate::shape::QWEN4.model { QWEN4_DRAFT_CUT } else { DRAFT_CUT },
        }
    }

    /// Catch the MTP layer up on the accepted pairs, then chain up to `limit` greedy drafts
    /// while the product of their probabilities under the drafter stays at the cut.
    /// Each step is one call: a draft's row stays on the device for the next step to read.
    ///
    /// A sampled request whose draw reads a row's greatest logits ([`Sampling::top_candidates`]) has its drafts drawn from the
    /// drafter's own: they come back with those rows, for [`sampling::accept_top_drawn`], and the probability is that of the drawn
    /// distribution's most likely token.
    ///
    /// With `suppression` a drafter's row is that distribution without what it refuses, and a chain ends where nothing is left of
    /// it, or where its most likely token is refused: a draft that could only be rejected takes no row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft(&mut self, hidden: &[f32], tokens: &[u32], position: u64, limit: usize, sampling: &Sampling, rng: &mut Rng,
             mut suppression: Option<Suppression>) -> Result<(Vec<u32>, Vec<Vec<(f32, u32)>>)> {
        // (the catch-up's pairs, then a row for each draft tried, a failed one too)
        let mut clock = Instant::now();
        self.ensure_kv(position as usize + tokens.len() + limit + 1)?;
        self.protect(position as usize, position as usize + tokens.len() + limit)?;
        self.draft_vocabulary_update()?;
        let embedded = self.token_embeddings(tokens)?;
        self.phase("draft: embeddings", &mut clock);
        // (while a pipelined request holds what the pipeline holds, its drafts are point proposals and its tokens the target's draws keyed
        // by position, here as in its pipelined passes. A stretch handed over to the ordinary loop with the hold released draws its drafts
        // and its tokens with the request's own generator again, as a request that was never pipelined does: either way a token is a draw
        // from the target's distribution at its position.)
        let top = if self.frozen_now() { 0 } else { sampling.top_candidates().unwrap_or(0) };
        let mut proposed = Vec::new();
        let mut take = |mut draft: crate::gpu::Draft, rng: &mut Rng| -> Result<Option<(u32, f32)>> {
            if let Some(suppression) = &suppression {
                draft.top.retain(|&(_, token)| suppression.allows(token));
            }
            let taken = if top == 0 {
                (u32::try_from(draft.token).map_err(|_| "Straydog drafter head returned no token")?, draft.confidence)
            } else if draft.top.is_empty() {
                return Ok(None);
            } else {
                let drawn = sampling::draw_top(&draft.top, sampling, rng);
                proposed.push(draft.top);
                drawn
            };
            if let Some(suppression) = &mut suppression {
                if !suppression.allows(taken.0) {
                    return Ok(None);
                }
                suppression.advance(taken.0);
            }
            Ok(Some(taken))
        };
        let step = self.draft_step(&embedded, Some(hidden), 0, position, limit > 0, top)?;
        self.phase("draft: catch-up and first draft", &mut clock);
        let Some(step) = step else { return Ok((Vec::new(), Vec::new())) };
        let Some((token, mut chain)) = take(step, rng)? else { return Ok((Vec::new(), Vec::new())) };
        let cut = self.draft_cut(top > 0, 1);
        // (at a cut of 0 no pass would run alone, and what a lone row costs would never be measured again)
        if chain < cut || (self.partial && self.passes_with_draft >= PASSES_BETWEEN_LONE_ROWS && !self.pipeline.no_copy()) {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut drafts = vec![token];
        let (mut rows, mut position) = (tokens.len() as u64, position + tokens.len() as u64);
        while drafts.len() < limit {
            let embedded = self.token_embeddings(&drafts[drafts.len() - 1..])?;
            self.phase("draft: embeddings", &mut clock);
            let step = self.draft_step(&embedded, None, rows, position, true, top)?
                .ok_or("Straydog drafter head returned no probability")?;
            let Some((token, probability)) = take(step, rng)? else { break };
            self.phase("draft: next draft", &mut clock);
            chain *= probability;
            if chain < self.draft_cut(top > 0, drafts.len() + 1) {
                break;
            }
            drafts.push(token);
            (rows, position) = (1, position + 1);
        }
        proposed.truncate(drafts.len());
        Ok((drafts, proposed))
    }

    /// The next token and its drafts through every layer with the one-token arithmetic.
    #[allow(clippy::type_complexity)]
    /// The prompt's batches from `position`, with the checkpoints of `plan`: the last batch's
    /// logits, or None when cancelled. A read of [`CHUNKED_SCAN_READ`] new tokens or more (Qwen4 on RDNA4: any read) runs its DeltaNet layers'
    /// recurrence in chunks of tokens on every device (the same sums in another order), a shorter read token by token.
    pub(super) fn prefill(&mut self, tokens: &[u32], position: usize, plan: &[(usize, Vec<&'static str>)],
               cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Option<Vec<f32>>>> {
        self.prefill_preemptible(tokens, position, plan, cancelled, None, progress)
    }

    /// Same as [`Model::prefill`], with an optional `preempt` predicate checked between batches
    /// (after at least one batch has committed and any checkpoint at that boundary has been saved).
    /// When `preempt` returns `true` before the final batch, returns `Ok(None)` cleanly with
    /// `self.history.len()` advanced to the last completed batch boundary.
    pub(super) fn prefill_preemptible(&mut self, tokens: &[u32], position: usize, plan: &[(usize, Vec<&'static str>)],
               cancelled: &dyn Fn() -> bool, preempt: Option<&dyn Fn() -> bool>, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Option<Vec<f32>>>> {
        let new_tokens = tokens.len().saturating_sub(position);
        self.group.prompt_scan(new_tokens >= self.chunked_scan_from, new_tokens >= self.hc_fused_from)?;
        // (Windows: a read's experts are copied from the mapping where the banks' pages may stay in the working set: layer_bank::mapped_copies)
        let mapped = self.partial && cfg!(windows) && {
            use std::sync::atomic::Ordering::Relaxed;
            let on = crate::layer_bank::mapped_copies(self.banks_bytes, crate::host::available_bytes(), crate::layer_bank::WARM.load(Relaxed));
            crate::layer_bank::MAPPED_COPIES.store(on, Relaxed);
            for cpu in self.cpu.iter().chain(self.cpu_second.iter()) { cpu.gather_mapped(on)?; }
            on
        };
        let output = self.prefill_read(tokens, position, plan, cancelled, preempt, progress);
        if self.partial && new_tokens >= crate::layer_bank::WARMING_TOKENS && output.is_ok() {
            crate::layer_bank::WARM.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.last_metrics.insert("bank_copies_mapped".into(), json!(mapped));
        let cleared = self.group.prompt_scan(false, false);
        // (STRAYDOG_PREFILL_PHASES: the prompt's phases, which a served worker would never print otherwise)
        let reported = self.group.phase_report();
        let output = output?;
        cleared?;
        reported?;
        Ok(output)
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn prefill_read(&mut self, tokens: &[u32], position: usize, plan: &[(usize, Vec<&'static str>)],
                    cancelled: &dyn Fn() -> bool, preempt: Option<&dyn Fn() -> bool>, progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Option<Vec<f32>>>> {
        // A long prompt's batches take the slots' VRAM until its end, however it ends.
        let mut batch = self.prefill_batch_size;
        // (a pass over an image's rows is one of at least two)
        if !self.images.is_empty() {
            batch = batch.max(2);
        }
        // A long read's batches are as wide as the workspaces were made (the batch asked for is the default's: a short read, an image, the warm-up
        // pass and a batch given are not widened).
        if self.wide_batch_size > batch && tokens.len() - position >= wide_read_tokens() && self.images.is_empty() && self.warm_stop.is_none() {
            batch = self.wide_batch_size;
        }
        // (a batch that rests narrow widens as soon as a read takes more than one of it, besides the last token's own: putting the slots back
        // costs less than a second batch's streaming. One R9700 at --vram 5.5, 256-row batches, Qwen3.8 UD-IQ2_XS: a 390-token read 1.29 ->
        // 0.96 s, two batches for three, 9.3K experts streamed for 13.6K; reads of one batch kept theirs, which borrowing slowed by 0.06 s)
        let threshold = if self.group.backends.len() > 1 { MULTI_GPU_LONG_PREFILL } else { LONG_PREFILL.min(self.prefill_batch_size + 2) };
        let long = self.partial && tokens.len() - position >= threshold;
        let eligible = long && self.layer_prefill && self.group.backends.len() == 1 && self.images.is_empty() && self.warm_stop.is_none();
        let layer_order = eligible && {
            self.ensure_kv(tokens.len())?;
            let ordinary = self.group.backends[0].ordinary_prefill_rows(batch as u64)? as usize;
            let (_, staging) = layer_prefill_split(position, tokens.len(), plan, layer_prefill_rows(self.weights.shape));
            let rows = self.group.layer_prefill_rows(self.layer_bank_bytes()?, staging)?;
            let pinned = self.pinned_now.load(std::sync::atomic::Ordering::Relaxed);
            let memory = self.weights.host_memory_bytes;
            // (the banks share the memory with the hidden rows a pass holds)
            let hidden = ((tokens.len() - position).min(layer_prefill_rows(self.weights.shape)) * self.weights.shape.hc_width() * 4) as u64;
            let room = layer_prefill_room(memory, pinned, crate::host::bank_room_now(pinned, self.locked_bank_bytes()?))
                .map(|room| room.saturating_sub(hidden));
            // (a short follow-up where the slots hold little of the banks: layer_prefill_scarce)
            let (slots, _) = self.group.slots()?;
            let experts = (self.weights.shape.layers * self.weights.shape.experts) as u64;
            let scarce = layer_prefill_scarce(tokens.len() - position, slots, experts, rows, cfg!(windows));
            let selected = self.layer_prefill_forced || scarce
                || layer_prefill_needed(tokens.len() - position, batch, ordinary, self.banks_bytes, room, rows,
                                        layer_prefill_fit_halves(self.layer_rows_overlap));
            self.last_metrics.insert("layer_prefill_policy".into(), json!({"ordinary_batch_rows": ordinary, "layer_batch_rows": rows,
                                     "staging_kept": staging, "bank_bytes": self.banks_bytes, "bank_room": room, "slots": slots,
                                     "scarce": scarce, "selected": selected}));
            selected
        };
        let mut position = position;
        let mut long = long;
        let mut layer_rows = None;
        let tail_plan: Vec<(usize, Vec<&'static str>)>;
        let mut plan = plan;
        if layer_order {
            match self.try_layer_prefill(tokens, position, plan, cancelled, progress)? {
                LayerPrefill::Fallback => {},
                LayerPrefill::Cancelled => return Ok(None),
                LayerPrefill::Ready(logits) => return Ok(Some(Some(logits))),
                // (the short last segment, the ordinary way: only the checkpoints past the layer order's are left to save)
                LayerPrefill::Continue(at) => {
                    position = at;
                    long = self.partial && tokens.len() - position >= threshold;
                    layer_rows = self.last_metrics.get("prefill_batch_rows").cloned();
                    tail_plan = plan.iter().filter(|(stop, _)| *stop > at).cloned().collect();
                    plan = &tail_plan;
                }
            }
        }
        let preparing = Instant::now();
        let empty_before_prepare = long && {
            let (slots, held) = self.group.slots()?;
            slots > 0 && held == 0
        };
        if long {
            self.ensure_kv(tokens.len())?;
            if let Some(rows) = self.group.begin_long_prefill(batch as u64)? {
                batch = batch.max(rows as usize);
            }
        }
        self.metric_add("prefill_prepare_seconds", preparing.elapsed().as_secs_f64());
        match layer_rows {
            Some(rows) => {
                self.last_metrics.insert("prefill_batch_rows".into(), rows);
                self.last_metrics.insert("prefill_tail_tokens".into(), json!(tokens.len() - position));
            }
            None => { self.last_metrics.insert("prefill_batch_rows".into(), json!(batch)); }
        }
        let output = self.prefill_batches(tokens, position, plan, batch, empty_before_prepare, cancelled, preempt, progress);
        (self.prepared, self.prepare_next) = (None, None);
        let restoring = Instant::now();
        let restored = if long { self.end_long_prefill() } else { Ok(()) };
        self.metric_add("prefill_restore_seconds", restoring.elapsed().as_secs_f64());
        match (output, restored) {
            (Err(error), Err(restore)) => Err(format!("{error}; restoring expert slots failed: {restore}")),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(output), Ok(())) => Ok(output),
        }
    }

    /// Development/validation: force the traversal order for identical-prompt comparisons, bypassing the automatic cost guard.
    #[doc(hidden)]
    pub fn layer_prefill(&mut self, enabled: bool) {
        self.layer_prefill = enabled;
        self.layer_prefill_forced = enabled;
    }

    /// Whether a layer-order pass holds its hidden rows in VRAM where they fit (a test compares the two ways).
    pub fn layer_rows_in_vram(&mut self, held: bool) {
        self.layer_rows_vram = held;
    }

    /// Whether a layer-order pass whose rows stay on the host moves them beside the compute where it can (a test compares the two ways).
    pub fn layer_rows_overlapped(&mut self, overlapped: bool) {
        self.layer_rows_overlap = overlapped;
    }

    /// Layer-order passes take batches of at most `rows` rows (u64::MAX: as wide as fits): a test's, to compare two ways of a pass at one
    /// width, where the room they leave beside the batch differs.
    #[doc(hidden)]
    pub fn layer_batch_at_most(&mut self, rows: u64) {
        self.layer_batch_most = rows;
    }

    /// Whether the prompt's MTP prologue hands its rows to the MTP layer on the device (a test compares the two ways).
    pub fn mtp_prologue_on_device(&mut self, on: bool) {
        self.mtp_prologue_span = on;
    }

    /// The read length (new tokens) from which the DeltaNet layers scan in chunks: `usize::MAX` for never, 0 for always (a test compares
    /// the two scans on a prompt shorter than the rule's).
    #[doc(hidden)]
    pub fn chunked_scan_from(&mut self, tokens: usize) {
        self.chunked_scan_from = tokens;
    }

    /// The read length (new tokens) from which the HyperConnections' up projection and finish are one kernel: `usize::MAX` for never, 0 for always.
    #[doc(hidden)]
    pub fn hc_fused_from(&mut self, tokens: usize) {
        self.hc_fused_from = tokens;
    }

    #[allow(clippy::too_many_arguments)]
    /// The bytes of the banks page-locked so far.
    pub(super) fn locked_bank_bytes(&self) -> Result<u64> {
        let mut bytes = 0;
        for &layer in &self.locked_layers {
            bytes += Self::host_banks(&self.weights, layer)?.iter().map(|bank| bank.len() as u64).sum::<u64>();
        }
        Ok(bytes)
    }

    /// The layer-order bank pool: the largest layer's three routed banks (the drafter's included).
    /// Under hard `--expert-keep`, pruned layers (`0..48`) only require `keep` experts in VRAM, while the MTP layer (if active) keeps all 512.
    pub(super) fn layer_bank_bytes(&self) -> Result<u64> {
        let mut bank_bytes = 0;
        let experts = self.weights.shape.experts as u64;
        let hard_keep = self.expert_keep.as_ref().filter(|k| k.is_hard());
        for layer in 0..self.weights.shape.layers + usize::from(self.mtp_active()) {
            let full: u64 = Self::host_banks(&self.weights, layer)?.iter().map(|bank| bank.len() as u64).sum();
            let bytes = if let Some(keep) = hard_keep.filter(|_| layer < ranking_qwen38::LAYERS && experts > 0) {
                (full / experts) * keep.keep() as u64
            } else {
                full
            };
            bank_bytes = bank_bytes.max(bytes);
        }
        Ok(bank_bytes)
    }

    /// The banks of the layers that are not page-locked read back whole into memory, layer by layer, on a thread of its own at the background's
    /// CPU and I/O priority ([`crate::host::prefetch`]): after a layer-order pass (`when` says which, for the log), which reads them around the
    /// page cache and leaves nothing of them in memory, and after the banks' locking at a start, which leaves the rest to the first requests'
    /// faults. Either way a reply's first tokens otherwise read their CPU experts from the drive one fault at a time: on an RTX 5070 Ti PC, a 99K
    /// prompt read first after a start replied at 20.9 tok/s where the same reply decodes at 37.7 once the pages are in memory, its first 64
    /// tokens touching some 125 experts of each such layer, spread over every rank of their scores (so no ranking of experts picks them: the
    /// layer goes whole); and a 2K chat turn, the first after a start, replied at 22.0 tok/s with 7.35 GB read from the drive, the same turn
    /// later at 32.9-36.4 with 0.8-0.9 GB. The layers the host ran most routes of go first (this run's counts; without any, in order), as many
    /// whole layers as the memory available keeps [`crate::host::left_free`] beside, planned once [`READ_BACK_WAIT`] at most has let a pass's
    /// memory go, at [`READ_BACK_RATE`] at most. The next layer-order pass stops it.
    pub(super) fn read_back_banks(&mut self, when: &'static str) {
        if !self.partial {
            return;
        }
        let counts = self.route_counts().ok().filter(|routes| routes.total() > 0);
        let mut layers: Vec<usize> = (0..self.weights.shape.layers).filter(|layer| !self.locked_layers.contains(layer)).collect();
        if let Some(counts) = &counts {
            crate::banks::order_by_host_routes(&mut layers, |layer| counts.host_routes(layer));
        }
        let mut banks = Vec::with_capacity(layers.len());
        // (a layer with a host tier: its experts the tier does not hold, whose pages a prompt's experts and the CPU's routes still read; the
        // tier's pages in the mapping are read by nothing)
        let experts = self.weights.shape.experts;
        let hard_keep = self.expert_keep.as_ref().filter(|k| k.is_hard());
        let mut held: std::collections::HashMap<usize, Vec<bool>> = self.tiers.iter().map(|tier| (tier.layer(), tier.held(experts))).collect();
        if let Some(keep) = hard_keep {
            for &layer in &layers {
                if layer < ranking_qwen38::LAYERS {
                    let entry = held.entry(layer).or_insert_with(|| vec![false; experts]);
                    for (expert, skip) in entry.iter_mut().enumerate() {
                        if !keep.allows(layer, expert) {
                            *skip = true;
                        }
                    }
                }
            }
        }
        for layer in layers {
            let Ok(three) = Self::host_banks(&self.weights, layer) else { continue };
            let ranges: Vec<(usize, usize)> = match held.get(&layer) {
                Some(held) => crate::banks::untiered_ranges(&three, experts, held),
                None => three.iter().filter(|bank| !bank.is_empty()).map(|bank| (bank.as_ptr() as usize, bank.len())).collect(),
            };
            if ranges.is_empty() {
                continue;
            }
            banks.push((layer, ranges.iter().map(|&(_, length)| length as u64).sum::<u64>(), ranges));
        }
        if banks.is_empty() {
            return;
        }
        let kept = crate::host::left_free(self.weights.host_memory_bytes);
        let ordered = if counts.is_some() { ", the most host routes first" } else { "" };
        // (an earlier read back stops: this one plans from what memory holds now)
        let generation = self.read_back_generation.clone();
        let mine = generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let freeing = std::mem::take(&mut self.bank_freeing);
        // (the mapping outlives the thread's reads: the weights stay mapped while the model lives, and a read of a range let go only fails)
        let spawned = std::thread::Builder::new().name("bank read back".into()).spawn(move || {
            // (the CPU and the drive at the background's priority, the pages read at the normal memory priority: they wait in memory for the
            // reply's faults)
            let _lowered = crate::host::Lowered::begin_reading(crate::host::Priority::Background);
            let started = Instant::now();
            // (the pass's read-ahead buffers freed first: the memory available counts them back)
            for freeing in freeing { let _ = freeing.join(); }
            let sizes: Vec<(usize, u64)> = banks.iter().map(|(layer, bytes, _)| (*layer, *bytes)).collect();
            let mut available = crate::host::prefetch_available_bytes();
            while available.saturating_sub(kept) < sizes[0].1 && started.elapsed() < READ_BACK_WAIT
                && generation.load(std::sync::atomic::Ordering::SeqCst) == mine {
                std::thread::sleep(std::time::Duration::from_millis(100));
                available = crate::host::prefetch_available_bytes();
            }
            let planned = crate::banks::read_back_plan(&sizes, available.saturating_sub(kept)).len();
            let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
            let bytes: u64 = sizes[..planned].iter().map(|(_, bytes)| bytes).sum();
            eprintln!("Straydog host banks: {planned} of {} unlocked layers to be read back {when}, {} ({} available after {:.1} s, {} kept free){ordered}",
                      sizes.len(), gib(bytes), gib(available), started.elapsed().as_secs_f64(), gib(kept));
            let (mut layers, mut read) = (0usize, 0u64);
            for (_, bytes, ranges) in &banks[..planned] {
                if generation.load(std::sync::atomic::Ordering::SeqCst) != mine {
                    break;
                }
                let asked = Instant::now();
                if crate::host::prefetch(ranges).is_err() {
                    break;
                }
                layers += 1;
                read += bytes;
                std::thread::sleep(crate::banks::read_back_pause(*bytes, asked.elapsed(), READ_BACK_RATE));
            }
            if planned > 0 {
                eprintln!("Straydog host banks: read back {when}: {layers} layers, {} in {:.1} s", gib(read), started.elapsed().as_secs_f64());
            }
        });
        if let Err(error) = spawned {
            eprintln!("WARN Straydog cannot read back the unlocked layers' banks {when}: {error}");
        }
    }

    /// Room in the commit for a layer-order pass of `rows` rows whose largest layer's banks are `bank_bytes`, before it takes any of it (Windows,
    /// which charges an allocation to the commit as it is made; elsewhere nothing to do): the rows, their lock and two read-ahead copies
    /// ([`crate::host::pass_commit`]). The start's plan leaves the commit the margin it keeps for the rest of the system, and a long pass took
    /// nearly all of it: where the commit left lacks what the pass asks, locked layers are given back for it ([`Model::give_back`]) as for a K/V
    /// growth, and the worker locks them again behind a request as the memory available allows ([`Model::more_bank_locks`], whose room
    /// is the physical memory's: served on that PC with 6.9 GiB available after the request, it had not within two minutes); the request's
    /// own reply decodes with them unlocked, which cost nothing that showed (99K tokens served: 20.8 tok/s with 4 layers given back, 19.5
    /// with 1, the replies after 34-38 either way). On an RTX 5070 Ti PC with 64 GB (UD-IQ2_XS, --vram 9, a 90,000-token prompt), with 22
    /// and 23 layers locked the pass asked for 7.2 GiB with 4.2 and 4.0 left, gave 4 layers back (3.5 and 3.8 GiB), took two copies and kept
    /// 2.59 and 2.13 GiB of the commit at the least (33.6 and 34.6 s), where with only the read-ahead's room ([`crate::host::read_ahead_room`])
    /// it kept 0.76 with 22, and before that 0.26 with 22 and ran out with 23; with the 19 the start planned it gave none back and kept 2.22
    /// (35.2 s); the logits the same in all three.
    /// The bytes locking `layer` again takes: its tier's experts where the host tier made one ([`Model::tier_chosen`]), its banks otherwise.
    pub(super) fn relock_bytes(&self, layer: usize) -> Result<u64> {
        match &self.tier_chosen {
            Some(chosen) => Ok(self.tier_expert.get(layer).copied().unwrap_or(0) * chosen.get(layer).map_or(0, Vec::len) as u64),
            None => Ok(Self::host_banks(&self.weights, layer)?.iter().map(|bank| bank.len() as u64).sum::<u64>()),
        }
    }

    pub(super) fn make_pass_room(&mut self, rows: usize, bank_bytes: u64) -> Result<()> {
        let copies = 2 * bank_bytes + crate::layer_bank::FIRST_COPIES_MARGIN;
        let Some((wanted, left)) = crate::host::pass_commit(rows as u64 * self.weights.shape.hc_width() as u64 * 4, copies) else { return Ok(()) };
        // (what the commit would be with every layer the passes gave back locked again: what they go back within after this pass; measured
        // anew at each pass, so that what other programs took meanwhile is theirs)
        if !self.pass_given.is_empty() || left < wanted {
            let out = self.pass_given.iter().map(|&layer| self.relock_bytes(layer)).sum::<Result<u64>>()?;
            self.pass_floor = left.saturating_sub(out);
        }
        if left >= wanted {
            return Ok(());
        }
        if let Some(gave) = self.give_back(wanted, &format!("a layer-order pass of {rows} rows"))? {
            self.last_metrics.insert("prefill_pass_gave_back_layers".into(), json!(gave.layers.len()));
            self.pass_given.extend(gave.layers.iter().copied());
        }
        Ok(())
    }

    /// Behind a request: the layers layer-order passes gave back ([`Model::make_pass_room`]) locked again, as many as leave the commit at least
    /// where the last pass found it with them all locked ([`crate::banks::relock_within`]). The pass's rows and copies are let go by then, so
    /// what it gave back is there again; what other programs took meanwhile is not taken back. None where there is nothing to lock again or no
    /// room for one layer: the next request's end asks again. Served on an RTX 5070 Ti PC with 64 GB (UD-IQ2_XS, --vram 9, 22 layers locked at
    /// the start), new conversations of 32K, 32K, 99K, 95K, 32K and 32K tokens gave back 2, 1, 5, 7, 2 and 2 layers and had 1, 1, 6, 7, 2 and 2
    /// locked again 0.2-1.2 s after each request, 22 locked at the end; without this they stayed given back, 16 locked after the 95K.
    pub(super) fn pass_relock(&mut self) -> Option<BankLocks> {
        if self.pass_given.is_empty() {
            return None;
        }
        let (_, left) = crate::host::commit_left()?;
        let given = self.pass_given.iter().filter(|layer| !self.lock_pending.contains(layer))
            .map(|&layer| self.relock_bytes(layer).map(|bytes| (layer, bytes)))
            .collect::<Result<Vec<_>>>().ok()?;
        let layers = crate::banks::relock_within(&given, left, self.pass_floor);
        // (no more than the GPUs' view of host memory the start planned for leaves beside the layers locked now: banks::visible_lock_cap)
        let size = |layer: usize| given.iter().find(|(given, _)| *given == layer).map_or(0, |(_, bytes)| *bytes);
        let locked = self.locked_layers.iter()
            .map(|&layer| Self::host_banks(&self.weights, layer).map(|banks| banks.iter().map(|bank| bank.len() as u64).sum::<u64>()).unwrap_or(0))
            .sum::<u64>() + self.tiers.iter().map(crate::banks::ExpertTier::bytes).sum::<u64>();
        let layers = crate::banks::layers_fitting(&layers, size, self.visible_cap.saturating_sub(locked));
        if layers.is_empty() {
            return None;
        }
        let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64);
        let bytes = given.iter().filter(|(layer, _)| layers.contains(layer)).map(|(_, bytes)| bytes).sum::<u64>();
        eprintln!("Straydog host banks: {} of the {} layers layer-order passes gave back are locked again behind the requests, {}, with {} of the commit \
                   left ({} where the last pass began, with them all locked); {} locked already", layers.len(), given.len(), gib(bytes), gib(left),
                  gib(self.pass_floor), self.locked_layers.len());
        // (a give-back's halt was for the plan it stopped)
        self.lock_halt = Default::default();
        // (a host tier's layers are made again from the experts they had)
        let job = match &self.tier_chosen {
            Some(chosen) => self.lock_job_reading(&layers, true).map(|job| {
                job.tiering(std::sync::Arc::new(PinnedMemory { ordinal: self.group.host_ordinal() }), chosen.clone(), self.weights.shape.experts)
            }),
            None => self.lock_job(&layers),
        };
        let job = match job {
            Ok(job) => job,
            Err(error) => {
                eprintln!("WARN Straydog host banks: the layers a pass gave back are not locked again ({error})");
                return None;
            }
        };
        self.lock_pending = layers;
        self.locking = true;
        Some(job)
    }

    /// Bytes of a layer-order pass's rows that may be page-locked now: what the memory and the commit leave ([`crate::host::rows_lockable`]), and on
    /// Windows no more than the banks' lock left of the GPUs' view of host memory ([`crate::banks::rows_visible_room`]).
    pub(super) fn rows_lockable(&self) -> u64 {
        crate::host::rows_lockable().min(crate::banks::rows_visible_room(self.visible_cap))
    }

    /// A layer-order pass's hidden rows (`hidden`) are on the host, not held in VRAM whole: move them beside the compute, to and from a ring of two
    /// chunk slots of `batch` rows in VRAM ([`crate::gpu::Backend::overlap_layer_rows`]), if STRAYDOG_LAYER_ROWS_OVERLAP allows, the page-locked rows
    /// are within what [`crate::host::rows_lockable`] leaves, and the ring fits in the VRAM beside what layer order holds. The guard (None where the rows
    /// stay as before, with `prefill_rows_overlap_reason` in the metrics) and the bytes page-locked, which count in `pinned_other` (for the K/V's
    /// growth and the working set's limit) until the caller gives them back with the guard's end. What the lock took of the commit is in the
    /// metrics (`prefill_rows_lock_commit_bytes`, on Windows): whether it charges rows that were charged when they were allocated is what it says.
    /// Whether a copied layer's read-ahead buffer is page-locked, locking it here where it is not and the memory available leaves
    /// [`KV_COMMIT_MARGIN`] beside it (the kept host rows' rule): its bank then goes to the VRAM straight from it, where the staging's CPU gather
    /// took it there in two parts. With one bank in the VRAM, as an RTX 5070 Ti PC at --vram 5.5 has, a layer's bank goes over only once the
    /// layer before has computed, and the gather (53 ms of a layer's 1.04 GiB, some 12 GB/s on a Ryzen 7 9700X) was the GPU's wait at every
    /// layer's turn, where the page-locked rows of the same pass go over at 50 GB/s. The lock stays with the buffer, from pass to pass, and goes
    /// first when it does (STRAYDOG_BANK_BUFFER_LOCK=0: the gather as before).
    pub(super) fn lock_bank_buffer(&mut self, copy: &mut crate::layer_bank::Copy) -> bool {
        let buffer = copy.buffer_mut();
        if buffer.held() { return true; }
        let bytes = buffer.capacity() as u64;
        if crate::host::prefetch_available_bytes() < bytes + KV_COMMIT_MARGIN { return false; }
        // (the pages' lock is the whole allocation's: `as_slice` is the buffer's length, which the allocation holds)
        // SAFETY: the buffer's own pages, which the lock it holds gives back before they are freed.
        let range = unsafe { std::slice::from_raw_parts(buffer.as_slice().as_ptr(), buffer.capacity()) };
        match crate::gpu::PageLock::new(range) {
            Ok(lock) => {
                self.bank_buffers_locked.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                buffer.hold(Box::new(BankBufferLock { _lock: lock, bytes, counted: self.bank_buffers_locked.clone() }));
                self.hold_memory();
                self.keep_working_set();
                true
            }
            Err(error) => {
                self.last_metrics.insert("prefill_bank_lock_refused".into(), json!(error.to_string()));
                false
            }
        }
    }

    /// Let go of host rows a pass had (their lock, then their memory) on a thread of its own, the next pass joining it, and take the bytes of
    /// their lock off `pinned_other`.
    /// [`Self::let_go_of_rows`] here and now, for a request whose sizing must count the commit they held.
    pub(super) fn let_go_of_rows_now(&mut self, rows: crate::gpu::HostRows, locked: u64) {
        drop(rows);
        if locked > 0 {
            self.pinned_other = self.pinned_other.saturating_sub(locked);
            self.hold_memory();
        }
    }

    pub(super) fn let_go_of_rows(&mut self, rows: crate::gpu::HostRows, locked: u64) {
        if locked > 0 {
            self.pinned_other = self.pinned_other.saturating_sub(locked);
            self.hold_memory();
        }
        let row_bytes = rows.bytes();
        self.bank_freeing.extend(std::thread::Builder::new().name("straydog-rows-free".into()).spawn(move || {
            let _trace = crate::layer_trace::Span::new("rows_free", None, 0, 0, row_bytes);
            drop(rows)
        }).ok());
    }

    pub(super) fn begin_rows_overlap(&mut self, hidden: &mut [f32], batch: u64, locked: bool) -> Result<(Option<crate::gpu::RowsOverlap>, u64)> {
        let bytes = hidden.len() as u64 * 4;
        // (`locked`: rows a pass before kept page-locked, counted already, locked again by nothing: rows_keep)
        let refusal = if !self.layer_rows_overlap {
            Some("rows overlap disabled".to_string())
        } else if locked {
            None
        } else {
            crate::gpu::rows_lock_refusal(bytes, self.rows_lockable())
        };
        let commit_before = crate::host::commit_left().map(|(_, commit)| commit);
        let refusal = match refusal {
            Some(reason) => reason,
            None => {
                // (the rows count in the working set's limit before they are locked, not at the watcher's next look: locked pages stay in the
                // working set, and under a limit that left them out the pass's own expert reads were refused by the quota, Windows' error 1453, on
                // an RTX 5070 Ti at 5.5 GiB with 21.6 GiB of banks locked)
                let counted = if locked { 0 } else { bytes };
                self.pinned_other += counted;
                self.hold_memory();
                self.keep_working_set();
                let begun = self.group.overlap_layer_rows(hidden, batch, locked);
                if !matches!(begun, Ok(crate::gpu::RowsOverlapBegin::Begun(_))) {
                    self.pinned_other = self.pinned_other.saturating_sub(counted);
                    self.hold_memory();
                    self.keep_working_set();
                }
                match begun? {
                    crate::gpu::RowsOverlapBegin::Begun(guard) => {
                        if let (Some(before), Some((_, after))) = (commit_before, crate::host::commit_left()) {
                            self.last_metrics.insert("prefill_rows_lock_commit_bytes".into(), json!(before.saturating_sub(after)));
                        }
                        self.last_metrics.insert("prefill_rows_overlap".into(), json!(true));
                        return Ok((Some(guard), counted));
                    }
                    crate::gpu::RowsOverlapBegin::Refused(reason) => reason,
                }
            }
        };
        self.last_metrics.insert("prefill_rows_overlap_reason".into(), json!(refusal));
        Ok((None, 0))
    }

    pub(super) fn try_layer_prefill(&mut self, tokens: &[u32], position: usize, plan: &[(usize, Vec<&'static str>)],
                         cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize)) -> Result<LayerPrefill> {
        if tokens.iter().any(|token| *token as usize >= VOCABULARY) { return Err("Straydog token or context is out of range".into()); }
        let _trace_total = crate::layer_trace::Span::new("total", None, position, tokens.len(), 0);
        // (a read back of the banks after an earlier pass stops: this pass reads them itself)
        self.read_back_generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // (an earlier pass's read-ahead buffers freed before this pass counts the memory for its own)
        for freeing in std::mem::take(&mut self.bank_freeing) { let _ = freeing.join(); }
        // (the K/V grown to the prompt first: its growth asks the commit that the hidden rows would take, more of it at more rows a pass)
        self.ensure_kv(tokens.len())?;
        let mut segment = layer_prefill_rows(self.weights.shape);
        let count = (tokens.len() - position).min(segment);
        let bank_bytes = self.layer_bank_bytes()?;
        self.make_pass_room(count, bank_bytes)?;
        // (page-aligned: the pass may page-lock the rows to move them beside the compute)
        // (the rows a pass before kept, page-locked where they moved beside the compute, where they hold this pass's: rows_keep)
        let (mut kept_lock, mut kept_bytes) = (None::<crate::gpu::RowsLock>, 0u64);
        let reused = match self.kept_rows.take() {
            Some((rows, bytes)) => match rows.take(count * self.weights.shape.hc_width()) {
                Ok((hidden, lock)) => {
                    kept_bytes = if lock.is_some() { bytes } else { 0 };
                    kept_lock = lock;
                    self.metric_count("prefill_rows_kept", 1);
                    Some(hidden)
                }
                Err(rows) => {
                    self.let_go_of_rows(rows, bytes);
                    None
                }
            },
            None => None,
        };
        let Some(mut hidden) = reused.or_else(|| crate::gpu::PageAlignedFloats::zeroed(count * self.weights.shape.hc_width())) else { return Ok(LayerPrefill::Fallback) };
        // (the rows' page lock left by the pass, let go of behind it with the rows, or kept with them for the next)
        let mut rows_lock: Option<crate::gpu::RowsLock> = None;
        let (mut layer_end, staging) = layer_prefill_split(position, tokens.len(), plan, segment);
        // (the pass's bank reads begin now, beside the device's preparation for it (the head lent, the slots let go, the buffers made: 55-78
        // ms of an RTX 5070 Ti PC's first request at 5.5 GiB), not after it)
        let kept = std::mem::take(&mut self.bank_pool);
        let total_layers = self.weights.shape.layers + usize::from(self.mtp_active());
        let allowed_per_layer: Option<Vec<Option<Vec<bool>>>> = self.expert_keep.as_ref().filter(|k| k.is_hard()).map(|keep| {
            (0..total_layers)
                .map(|layer| {
                    (layer < ranking_qwen38::LAYERS).then(|| (0..ranking_qwen38::EXPERTS).map(|e| keep.allows(layer, e)).collect())
                })
                .collect()
        });
        let mut bank_reader = crate::layer_bank::Prefetch::new(
            &self.weights,
            total_layers,
            self.registered.clone(),
            kept,
            allowed_per_layer.as_deref(),
        );
        if let Some(reader) = &mut bank_reader { reader.start(0); }
        let preparing = Instant::now();
        let trace_prepare = crate::layer_trace::Span::new("prepare", None, position, tokens.len(), 0);
        self.group.lend_prefill_head()?;
        let output: Result<Option<bool>> = (|| {
            // (rows that may move beside the compute keep their ring's room in the batch's choice where they cannot be held whole)
            let ring = self.layer_rows_overlap && crate::gpu::rows_lock_refusal(count as u64 * self.weights.shape.hc_width() as u64 * 4, self.rows_lockable()).is_none();
            let Some(rows) = self.group.begin_layer_prefill(bank_bytes, staging, count as u64, ring, self.layer_rows_vram, self.layer_batch_most)? else { return Ok(None) };
            self.last_metrics.insert("prefill_order".into(), json!("layer"));
            self.last_metrics.insert("prefill_batch_rows".into(), json!(rows));
            // (the experts the slots kept through the pass, where the pool lent it only what it takes: 0 where it all went)
            self.last_metrics.insert("prefill_slots_kept".into(), json!(self.group.slots()?.1));
            self.last_metrics.insert("prefill_layer_rows".into(), json!(segment));
            self.last_metrics.insert("prefill_layer_bank_bytes".into(), json!(bank_bytes));
            self.metric_add("prefill_prepare_seconds", preparing.elapsed().as_secs_f64());
            drop(trace_prepare);
            // (the pass's hidden rows in VRAM where they fit beside what layer order holds; else on the host, and the line says why)
            let host = if self.layer_rows_vram { self.group.hold_layer_rows(count as u64)? } else { Some("rows in VRAM disabled".to_string()) };
            match &host {
                Some(reason) => { self.last_metrics.insert("prefill_rows_host_reason".into(), json!(reason)); }
                None => { self.last_metrics.insert("prefill_rows_vram".into(), json!(true)); }
            }
            // (not held whole, and more rows than may be page-locked now: the passes take as many as may, in whole 16,384s, so that they move
            // beside the compute; the logits are the same to the bit. A 95K prompt's 3.46 GiB of rows met 2.53 GiB lockable on an RTX 5070 Ti PC
            // with 64 GB after an 8K and a 32K prompt, and went to the GPU and back at each layer apart from the compute, 9.4-10.7 s each way:
            // 66.0 s where two passes beside the compute take some 42. A layer's compute at such rows is far longer than its bank's load, which a
            // second pass reads again beside it)
            // (rows kept locked need no lock of their own: they are not narrowed)
            if host.is_some() && self.layer_rows_overlap && kept_lock.is_none() {
                let narrowed = layer_prefill_rows_lockable(count, self.rows_lockable(), self.weights.shape);
                if narrowed < count {
                    let (end, needs_staging) = layer_prefill_split(position, tokens.len(), plan, narrowed);
                    if !needs_staging || staging {
                        if let Some(fewer) = crate::gpu::PageAlignedFloats::zeroed(narrowed * self.weights.shape.hc_width()) {
                            hidden = fewer;
                            self.last_metrics.insert("prefill_layer_rows_narrowed_from".into(), json!(segment));
                            segment = narrowed;
                            layer_end = end;
                            self.last_metrics.insert("prefill_layer_rows".into(), json!(segment));
                        }
                    }
                }
            }
            // (the short tail after layer_end, which the split leaves to the ordinary path, read in this pass with the banks
            // still loaded, one or more checkpoints taken inside it where they can be: Model::layer_tail_captures)
            let tail_captures = if layer_end < tokens.len() {
                if let Some(range) = self.layer_tail_captures(position, tokens.len(), layer_end, plan, segment) {
                    if self.group.ensure_captures(range.len()) {
                        layer_end = tokens.len();
                        self.metric_count("prefill_layer_tail_in_pass", 1);
                        &plan[range]
                    } else {
                        &[]
                    }
                } else {
                    &[]
                }
            } else {
                &[]
            };
            // (not held whole: on the host, moving beside the compute where it can, the rows page-locked until the segments end)
            let trace_lock = crate::layer_trace::Span::new("rows_lock", None, position, tokens.len(), (hidden.len() * 4) as u64);
            let (overlap, locked) = if host.is_none() { (None, 0) } else { self.begin_rows_overlap(&mut hidden, rows, kept_lock.is_some())? };
            drop(trace_lock);
            let rows_in = if host.is_none() { PassRows::Held } else if overlap.is_some() { PassRows::Overlapped } else { PassRows::Host };
            let moved = self.group.prefill_row_transfers().ok();
            let waited = self.group.rows_overlap_times().ok();
            let done = self.layer_prefill_segments(tokens, position, layer_end, segment, staging, plan, tail_captures, rows as usize, &mut hidden, rows_in,
                                                   bank_reader.take(), cancelled, progress);
            // (however the segments ended, the copies are waited for; the pages are let go of before the rows are freed, behind the pass)
            let trace_finish = crate::layer_trace::Span::new("rows_finish", None, position, tokens.len(), 0);
            let ended = match overlap.map(crate::gpu::RowsOverlap::finish_locked) {
                Some(Ok(lock)) => { rows_lock = lock; None }
                Some(Err(error)) => Some(Err::<(), String>(error)),
                None => None,
            };
            drop(trace_finish);
            // (rows taken locked come back with the lock they were taken with: the one kept is it)
            if let (Some(kept), Some(again)) = (&kept_lock, &rows_lock) {
                if kept.same(again) { std::mem::forget(rows_lock.take()); }
            }
            // (the lock's bytes stay counted while the rows are kept: let_go_of_rows takes them off)
            kept_bytes += locked;
            // (the hidden rows to the GPU and back, every layer of every pass: what holding them in VRAM would save; moving beside the compute,
            // the copies' own times on their streams)
            if let (Some(before), Ok(after)) = (moved, self.group.prefill_row_transfers()) {
                self.metric_add("prefill_rows_up_seconds", after[0].saturating_sub(before[0]) as f64 / 1e9);
                self.metric_add("prefill_rows_up_bytes", after[1].saturating_sub(before[1]) as f64);
                self.metric_add("prefill_rows_down_seconds", after[2].saturating_sub(before[2]) as f64 / 1e9);
                self.metric_add("prefill_rows_down_bytes", after[3].saturating_sub(before[3]) as f64);
            }
            // (and what the compute still waited for: the device stream for rows to come up, the host for the last rows to go down)
            if let (PassRows::Overlapped, Some(before), Ok(after)) = (rows_in, waited, self.group.rows_overlap_times()) {
                self.metric_add("prefill_rows_overlap_stream_wait_seconds", after[0].saturating_sub(before[0]) as f64 / 1e9);
                self.metric_add("prefill_rows_overlap_host_wait_seconds", after[1].saturating_sub(before[1]) as f64 / 1e9);
            }
            let done = match (done, ended) {
                (Ok(_), Some(Err(error))) => Err(error),
                (done, _) => done,
            };
            done.map(Some)
        })();
        // (a pass that ended before its segments: its reads ahead let go behind it, as the segments' end lets go of them)
        self.bank_freeing.extend(bank_reader.take().and_then(crate::layer_bank::Prefetch::let_go));
        // (the host rows let go of and freed on a thread of their own, as the read ahead's buffers are; where no thread is made, here)
        let row_bytes = (hidden.len() * 4) as u64;
        let lock = kept_lock.take().or(rows_lock.take());
        let rows = crate::gpu::HostRows::new(hidden, lock);
        if crate::host::prefetch_available_bytes() >= row_bytes + KV_COMMIT_MARGIN {
            self.kept_rows = Some((rows, kept_bytes));
        } else {
            self.let_go_of_rows(rows, kept_bytes);
        }
        let restoring = Instant::now();
        let trace_restore = crate::layer_trace::Span::new("restore", None, position, tokens.len(), 0);
        // Always attempt every restoration step. The head must be back before the cache takes the remaining VRAM.
        let bank = self.group.finish_layer_prefill();
        // (the bank's clearing waited for every copy: the registrations the last loads read from go, and a copy loaded ahead and never
        // pointed at)
        self.bank_held.clear();
        // Keep the prefetched bank buffer for the next pass.
        if let Some(copy) = self.bank_copy_ahead.take() {
            self.bank_pool.push(copy.into_buffer());
        }
        // (the touches of the head's pages are done, or nearly: the upload's copies read pages that are in the working set)
        if let Some(touch) = self.head_touch.take() { let _ = touch.join(); }
        let head = self.with_operands(Model::head_operands, Group::pin).and_then(|()| {
            let op = self.projection("output.weight")?;
            let (key, kind) = (op.key.clone(), op.kind);
            self.group.repack_head_q8_soa(&key, kind)
        });
        let cache = self.end_long_prefill();
        self.metric_add("prefill_restore_seconds", restoring.elapsed().as_secs_f64());
        drop(trace_restore);
        let errors: Vec<String> = [bank, head, cache].into_iter().filter_map(Result::err).collect();
        if !errors.is_empty() {
            let restore = errors.join("; ");
            let failure = match output { Err(error) => format!("{error}; restoring layer prefill failed: {restore}"),
                                         _ => format!("restoring layer prefill failed: {restore}") };
            self.layer_prefill_restore_failure = Some(failure.clone());
            return Err(failure);
        }
        match output? {
            None => Ok(LayerPrefill::Fallback),
            Some(false) => Ok(LayerPrefill::Cancelled),
            Some(true) => {
                // (the pass is over whether the prompt ends with it or a short last segment follows the ordinary way, as a 99K one's does)
                self.read_back_banks("behind the reply");
                if layer_end < tokens.len() {
                    return Ok(LayerPrefill::Continue(layer_end));
                }
                let row = self.final_hidden.clone().ok_or("layer prefill returned no final hidden row")?;
                self.head_logits(&row, false).map(LayerPrefill::Ready)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// The segments of `position..end` ([`layer_prefill_split`]'s end); without `staging` the pool has none, and a segment that would run
    /// the ordinary way is refused.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_prefill_segments(&mut self, tokens: &[u32], position: usize, end: usize, segment: usize, staging: bool, plan: &[(usize, Vec<&'static str>)],
                              tail_captures: &[(usize, Vec<&'static str>)], batch: usize, hidden: &mut [f32], rows_in: PassRows,
                              bank_reader: Option<crate::layer_bank::Prefetch>, cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize)) -> Result<bool> {
        // (short tail checkpoints before the end, e.g. root + turn before the generation prompt, are taken inside the pass that reads on
        // to the end, each layer's recurrent states copied into its spare capture buffer as that chunk ends there: leaving those rows to
        // the ordinary path with empty slots streamed thousands of experts again)
        let checkpoints: Vec<usize> = plan.iter().map(|(at, _)| *at)
            .filter(|at| !tail_captures.iter().any(|(taken, _)| taken == at)).collect();
        let layers = self.weights.shape.layers + usize::from(self.mtp_active());
        let mut bank_reader = bank_reader;
        let cached_before = crate::layer_bank::CACHED_LAYERS.load(std::sync::atomic::Ordering::Relaxed);
        let cached_bytes_before = crate::layer_bank::CACHED_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        if let Some((buffers, direct, reread, available)) = bank_reader.as_ref().map(crate::layer_bank::Prefetch::shape) {
            self.last_metrics.insert("prefill_bank_buffers".into(), json!(buffers));
            self.last_metrics.insert("prefill_bank_direct".into(), json!(direct));
            self.last_metrics.insert("prefill_bank_reread_bytes".into(), json!(reread));
            self.last_metrics.insert("prefill_bank_available_bytes".into(), json!(available));
        }
        for stop in layer_prefill_stops(position, end, &checkpoints, segment) {
            if cancelled() { return Ok(false); }
            let begin = self.history.len();
            let count = stop - begin;
            let _trace_segment = crate::layer_trace::Span::new("segment", None, begin, stop, 0);
            self.group.clear_layer_bank()?;
            if count < LAYER_PREFILL_MIN && !staging {
                return Err(format!("a layer-order segment of {count} tokens has no staging slots to run the ordinary way"));
            }
            if count < LAYER_PREFILL_MIN {
                let _trace_tail = crate::layer_trace::Span::new("ordinary_tail", None, begin, stop, 0);
                for first in (begin..stop).step_by(batch) {
                    self.forward(&tokens[first..(first + batch).min(stop)], false)?;
                }
            } else {
                // (a pass through every layer, reading each one's banks)
                self.metric_count("prefill_layer_passes", 1);
                self.set_rope(begin, count)?;
                let rows = &mut hidden[..count * self.weights.shape.hc_width()];
                if let Some(reader) = &mut bank_reader { reader.start(0); }
                let trace_embedding = crate::layer_trace::Span::new("embedding", None, begin, stop, 0);
                for first in (begin..stop).step_by(batch) {
                    let end = (first + batch).min(stop);
                    let embedded = self.rows_at(first, &tokens[first..end])?;
                    for (row, embedded) in rows[(first - begin) * self.weights.shape.hc_width()..(end - begin) * self.weights.shape.hc_width()].chunks_exact_mut(self.weights.shape.hc_width())
                        .zip(embedded.chunks_exact(self.weights.shape.hidden)) {
                        for stream in row.chunks_exact_mut(self.weights.shape.hidden) { stream.copy_from_slice(embedded); }
                    }
                }
                drop(trace_embedding);
                // (held in VRAM: the pass's rows go up once, and come back once after its last layer)
                if rows_in == PassRows::Held {
                    self.group.put_layer_rows(0, rows)?;
                }
                let (dflash_tap_begin, dflash_tap_count) = self.arm_dflash2_prefill(begin, stop)?;
                // Avoid a final prefill call of one row; the existing one-row path is a different API.
                // (each captured checkpoint ends a chunk: the chunks before the first are those of a segment that ended there)
                let captured: Vec<(usize, usize, Vec<&'static str>)> = tail_captures.iter().enumerate()
                    .filter(|(_, (at, _))| begin < *at && *at < stop)
                    .map(|(slot, (at, kinds))| (slot, *at, kinds.clone()))
                    .collect();
                let chunks = if captured.is_empty() {
                    layer_prefill_chunks(begin, stop, batch)
                } else {
                    let mut chunks = Vec::new();
                    let mut cursor = begin;
                    for &(_, at, _) in &captured {
                        chunks.extend(layer_prefill_chunks(cursor, at, batch));
                        cursor = at;
                    }
                    chunks.extend(layer_prefill_chunks(cursor, stop, batch));
                    chunks
                };
                // (a row no batch reaches: the states are copied by layer, at each captured chunk's end, not inside a batch)
                if !captured.is_empty() { self.group.capture_at(1 << 40)?; }
                let mut captured_done = vec![0usize; captured.len()];
                let previous = self.final_hidden.clone();
                // (the spans' check of their rows is deferred to the pass's end, where it is waited for once: checked at each span, it kept the host
                // behind the GPU, so the next layer's bank began loading only once the layer's last chunk had computed. An 8000-token prompt on an
                // RTX 5070 Ti PC, UD-IQ2_XS at --vram 9: the host's compute of a layer took 70 ms beside the GPU's 80, and its bank 105 after it)
                let defer = !self.deferred;
                if defer { self.group.prefill_defer(true)?; }
                // (a pool of two banks for every layer: the next layer's bank loads once the layer's first chunks are queued, into the half the
                // layer does not use, and is pointed at at its turn; its copies, and the gather of a copied layer before them, have the rest of the
                // layer's compute to finish in. A 90,000-token prompt on an RTX 5070 Ti PC queues 44 chunks a layer, of which the host keeps a
                // few ahead of the GPU: loaded at its turn, a bank's gather and copies left the GPU waiting 50-150 ms at each layer's start, 3.2 s)
                // (CUDA only: an R9700 read a 95K prompt 2.3 s slower so, 45.5 s against 43.1-43.2, and a 32K one in the same time)
                let bank_ahead = cfg!(feature = "cuda")
                    && (0..layers).map(|layer| self.group.layer_bank_halves(layer)).collect::<Result<Vec<bool>>>()?.into_iter().all(|halves| halves);
                // (as many chunks' PLE rows ahead as half the row cache keeps, a token's 16 rows each at most: rows read ahead and evicted before
                // their use are read again one at a time)
                // (CUDA only: an R9700 with a host's worth of row cache read a 95K prompt 0.8 s slower so, 44.5 s against 43.0-43.7, its rows
                // all asked for while layer 0 computed; a chunk ahead, as before)
                let ple_ahead = if cfg!(feature = "cuda") {
                    layer_ple_ahead(self.weights.row_table(PLE_TABLE).map_or(0, crate::rows::RowTable::capacity), batch)
                } else {
                    1
                };
                let loads_before = self.group.bank_load_times().ok();
                let layers_run = (|| -> Result<()> {
                    if bank_ahead { self.load_prefill_bank_copy(0, layers, &mut bank_reader, true)?; }
                    for layer in 0..self.weights.shape.layers {
                        // (moving beside the compute: the layer's first chunks' rows come up while its banks load, the ring's two slots being free)
                        if rows_in == PassRows::Overlapped {
                            for chunk in rows_overlap_prime(chunks.len()) {
                                let (first, end) = chunks[chunk];
                                self.group.rows_overlap_up(chunk as u64, (first - begin) as u64, (end - first) as u64)?;
                            }
                        }
                        // (two layers before the end, the head's pages start faulting back in beside the compute)
                        let touch_at = self.weights.shape.layers.saturating_sub(2);
                        if layer == touch_at && self.head_touch.is_none() { self.touch_head_behind(); }
                        let bank_bytes = if cfg!(feature = "prefill-observer") { Self::host_banks(&self.weights, layer)?.iter().map(|b| b.len() as u64).sum() } else { 0 };
                        let trace_bank = crate::layer_trace::Span::new("bank", Some(layer), begin, stop, bank_bytes);
                        if bank_ahead {
                            self.commit_prefill_bank(layer, &mut bank_reader)?;
                        } else {
                            self.load_prefill_bank_copy(layer, layers, &mut bank_reader, false)?;
                        }
                        drop(trace_bank);
                        let _trace_compute = crate::layer_trace::Span::new("compute", Some(layer), begin, stop, 0);
                        let mut loaded_ahead = false;
                        for (chunk, &(first, end)) in chunks.iter().enumerate() {
                            let low = (first - begin) * self.weights.shape.hc_width();
                            let high = (end - begin) * self.weights.shape.hc_width();
                            match rows_in {
                                PassRows::Held => self.group.prefill_rows_held(layer, (first - begin) as u64, (end - first) as u64)?,
                                PassRows::Host => self.group.prefill_rows(layer, &rows[low..high])?,
                                // (the device stream waits for this chunk's rows to arrive in its slot, which it then copies into the workspace)
                                PassRows::Overlapped => self.group.rows_overlap_load(layer, chunk as u64, (end - first) as u64)?,
                            }
                            // (layer 1's PLE rows are asked for ple_ahead chunks ahead, its first ones while layer 0 computes: read a chunk ahead,
                            // a 90,000-token prompt's 44 chunks waited 13-42 ms each for theirs on an RTX 5070 Ti PC, 1.2 s, a chunk's read taking
                            // twice its compute; two ahead, 1.0 s)
                            if layer == 0 && chunk < ple_ahead && cfg!(feature = "cuda") {
                                self.prefetch_ple(&tokens[..first], &tokens[first..end])?;
                            }
                            if layer == 1 {
                                let _trace_ple = crate::layer_trace::Span::new("ple", Some(layer), first, end, 0);
                                if let Some(&(ahead, after)) = chunks.get(chunk + ple_ahead) {
                                    self.prefetch_ple(&tokens[..ahead], &tokens[ahead..after])?;
                                }
                                self.prefetch_ple(&tokens[..first], &tokens[first..end])?;
                                let reading = Instant::now();
                                let embeddings = self.weights.rows(PLE_TABLE, &self.ple_indices(&tokens[..first], &tokens[first..end])?)?;
                                self.ple_wait += reading.elapsed().as_secs_f64();
                                self.with_operands(Model::ple_operands, |group, operands| group.prefill_ple("blk.1.", &embeddings, operands))?;
                            }
                            match rows_in {
                                PassRows::Held => self.group.prefill_span_held(layer, (first - begin) as u64, first as u64, (end - first) as u64)?,
                                // (in place: a new vector a chunk faulted every row's pages in again for each layer)
                                PassRows::Host => self.group.prefill_layers_into(layer, layer + 1, None, first as u64, (end - first) as u64, &mut rows[low..high])?,
                                PassRows::Overlapped => {
                                    // (the span, then its rows down to the host behind it)
                                    self.group.rows_overlap_span(layer, chunk as u64, (first - begin) as u64, first as u64, (end - first) as u64)?;
                                    // (the slot is the next chunk but one's once these rows have gone down: they come up while the next is computed)
                                    if let Some(ahead) = rows_overlap_after_span(chunks.len(), chunk) {
                                        let (next, last) = chunks[ahead];
                                        self.group.rows_overlap_up(ahead as u64, (next - begin) as u64, (last - next) as u64)?;
                                    }
                                }
                            }
                            if let Some(index) = captured.iter().position(|&(_, at, _)| at == end) {
                                captured_done[index] += self.group.capture_layer_into(captured[index].0, layer)?;
                            }
                            // (from the layer's fourth chunk on, once the half the next bank takes is free, the layer before it having computed,
                            // and after its last chunk at the latest: loaded while that layer still computed, its copies waited for it, and its
                            // gather, through a staging of two parts, for them, 540 ms of each copied layer of a 90,000-token prompt on an RTX
                            // 5070 Ti PC, its copy kept from the reader until the layer's turn)
                            if bank_ahead && !loaded_ahead && layer + 1 < layers && chunk >= LAYER_BANK_AHEAD_AFTER.min(chunks.len() - 1)
                                && (chunk + 1 == chunks.len() || self.group.layer_bank_half_free()?) {
                                self.load_prefill_bank_copy(layer + 1, layers, &mut bank_reader, true)?;
                                loaded_ahead = true;
                            }
                            // (the copy the bank loaded ahead was gathered from goes back to the reader once its gather is done, and the reads
                            // go on into it: with one buffer, which a 95K prompt served after an 8K and a 32K one got from the memory left in
                            // three of seven requests on an RTX 5070 Ti PC, its next read began only at the layer's turn, and its 25 copied
                            // layers each came late, 4.4 s in all)
                            if self.bank_copy_ahead.is_some() && self.group.layer_bank_ahead_ready()? {
                                if let (Some(reader), Some(copy)) = (bank_reader.as_mut(), self.bank_copy_ahead.take()) {
                                    reader.recycle(Some(copy));
                                    if layer + 2 < layers { reader.start(layer + 2); }
                                    self.metric_add("prefill_bank_returned_early", 1.0);
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                // (settled whether the layers ran or not: a pass that failed leaves no span deferred, and its own error goes first)
                let settled = if defer { self.group.prefill_settle() } else { Ok(()) };
                // (the pass's bank loads, where they ran: their time, their waits for the staging's copies, their gathers)
                if let (Some(before), Ok(after)) = (loads_before, self.group.bank_load_times()) {
                    self.metric_add("prefill_bank_loads", after[0].saturating_sub(before[0]) as f64);
                    self.metric_add("prefill_bank_load_seconds", after[1].saturating_sub(before[1]) as f64 / 1e9);
                    self.metric_add("prefill_bank_staging_wait_seconds", after[2].saturating_sub(before[2]) as f64 / 1e9);
                    self.metric_add("prefill_bank_gather_seconds", after[3].saturating_sub(before[3]) as f64 / 1e9);
                }
                if dflash_tap_count > 0 {
                    if layers_run.is_ok() && settled.is_ok() {
                        self.finish_dflash2_prefill(dflash_tap_begin, dflash_tap_count)?;
                    } else {
                        let _ = self.group.dflash2_arm_prefill(0, 0);
                    }
                }
                if !captured.is_empty() { let _ = self.group.capture_at(0); }
                layers_run?;
                settled?;
                match rows_in {
                    PassRows::Held => self.group.get_layer_rows(0, rows)?,
                    // (the last layer's rows are on the host before anything reads them: the MTP layer, the last row, the checkpoints, the next pass)
                    PassRows::Overlapped => self.group.rows_overlap_wait()?,
                    PassRows::Host => {}
                }
                let mut captured_histories: Vec<Option<crate::group::Positions>> = (0..captured.len()).map(|_| None).collect();
                if self.mtp_active() {
                    let bank_bytes = if cfg!(feature = "prefill-observer") { Self::host_banks(&self.weights, self.weights.shape.layers)?.iter().map(|b| b.len() as u64).sum() } else { 0 };
                    let trace_bank = crate::layer_trace::Span::new("bank", Some(self.weights.shape.layers), begin, stop, bank_bytes);
                    if bank_ahead {
                        self.commit_prefill_bank(self.weights.shape.layers, &mut bank_reader)?;
                    } else {
                        self.load_prefill_bank_copy(self.weights.shape.layers, layers, &mut bank_reader, false)?;
                    }
                    drop(trace_bank);
                    let _trace_compute = crate::layer_trace::Span::new("compute", Some(self.weights.shape.layers), begin, stop, 0);
                    // Preserve the ordinary chunk order's pair positions and prologue batch shapes. The bank stays loaded once.
                    // Save each captured checkpoint's MTP indexer ring right as its chunk finishes, before later chunks overwrite the ring.
                    let mtp = format!("blk.{}.", self.weights.shape.mtp_layer());
                    let mtp_run = (|| -> Result<()> {
                        let mut previous = previous;
                        for &(first, end) in &chunks {
                            let chunk = &rows[(first - begin) * self.weights.shape.hc_width()..(end - begin) * self.weights.shape.hc_width()];
                            self.mtp_prompt_batched(&tokens[first..end], chunk, previous, batch.min(512), first)?;
                            previous = Some(last_row(chunk, self.weights.shape).to_vec());
                            if let Some(index) = captured.iter().position(|&(_, at, _)| at == end) {
                                captured_histories[index] = Some(self.group.save_history(end as u64, Some(&mtp))?);
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = mtp_run {
                        for history in captured_histories.into_iter().flatten() {
                            let _ = self.group.release_positions(history);
                        }
                        return Err(error);
                    }
                }
                self.final_hidden = Some(last_row(rows, self.weights.shape).to_vec());
                self.history.extend_from_slice(&tokens[begin..stop]);
                self.draft_note(&tokens[begin..stop]);
                if !captured.is_empty() {
                    let expected = self.group.capture_state_count();
                    for (index, &(capture_slot, at, ref kinds)) in captured.iter().enumerate() {
                        let complete = captured_done[index] == expected;
                        let mut history = captured_histories[index].take();
                        if complete {
                            let _trace_checkpoint = crate::layer_trace::Span::new("checkpoint", None, begin, at, 0);
                            let hidden = Some(rows[(at - 1 - begin) * self.weights.shape.hc_width()..(at - begin) * self.weights.shape.hc_width()].to_vec());
                            let mut first = None;
                            let saved_all = (|| -> Result<()> {
                                for (kind_idx, &kind) in kinds.iter().enumerate() {
                                    let saved = first.map_or(Saved::Capture(capture_slot), Saved::Slot);
                                    let kind_history = if kind_idx + 1 == kinds.len() {
                                        history.take()
                                    } else {
                                        history.as_ref().and_then(crate::group::Positions::clone_host)
                                    };
                                    first = Some(self.save_checkpoint_from(kind, at, saved, hidden.clone(), kind_history)?);
                                }
                                Ok(())
                            })();
                            if let Some(leftover) = history.take() {
                                let _ = self.group.release_positions(leftover);
                            }
                            if let Err(error) = saved_all {
                                for remaining in captured_histories[index + 1..].iter_mut().filter_map(Option::take) {
                                    let _ = self.group.release_positions(remaining);
                                }
                                return Err(error);
                            }
                            self.metric_count("prefill_captured_checkpoints", 1);
                        } else {
                            if let Some(leftover) = history.take() {
                                let _ = self.group.release_positions(leftover);
                            }
                            self.metric_count("prefill_capture_missed", 1);
                        }
                    }
                }
            }
            self.group.clear_layer_bank()?;
            if let Some((_, kinds)) = plan.iter().find(|(at, _)| *at == stop) {
                let _trace_checkpoint = crate::layer_trace::Span::new("checkpoint", None, begin, stop, 0);
                for kind in kinds.clone() { self.save_checkpoint(kind)?; }
            }
            progress(stop, tokens.len());
            if cancelled() { return Ok(false); }
        }
        // (the read ahead's buffers freed behind the pass, the bank read back joining it before it counts the memory)
        // (layers this pass found chunks of in memory and copied from the mapping though it reads around the cache, and those bytes)
        let cached = crate::layer_bank::CACHED_LAYERS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(cached_before);
        if cached > 0 {
            self.last_metrics.insert("prefill_bank_cached_layers".into(), json!(cached));
            let bytes = crate::layer_bank::CACHED_BYTES.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(cached_bytes_before);
            self.last_metrics.insert("prefill_bank_cached_bytes".into(), json!(bytes));
        }
        if let Some(reader) = bank_reader {
            self.bank_pool.extend(reader.into_buffers());
        }
        Ok(true)
    }

    /// The end of a long prefill: the slot pool comes back empty and the reply's re-pick fills it while the reply begins.
    pub(super) fn end_long_prefill(&mut self) -> Result<()> {
        self.slots_refill_ahead = true;
        self.group.end_long_prefill_empty()
    }

    /// `ahead`: into the half the computing layer does not use, pointed at by [`Group::commit_layer_bank`] at the layer's turn.
    pub(super) fn load_prefill_bank_copy(&mut self, layer: usize, layers: usize, reader: &mut Option<crate::layer_bank::Prefetch>, ahead: bool) -> Result<()> {
        if injected_bank_failure() {
            return Err(format!("layer {layer}'s bank for a layer-order pass: an injected failure"));
        }
        let waiting = Instant::now();
        let mut copy = reader.as_mut().map(|reader| reader.take(layer)).transpose()?.flatten();
        self.metric_add("prefill_bank_wait_seconds", waiting.elapsed().as_secs_f64());
        // (a layer registered in place: the read holds the registration until the load's copies are done: the next load waits for them, or the
        // bank's clearing at the pass's end, so the hold goes then, in `bank_held`)
        let held = if copy.is_none() { self.registered.read(layer) } else { None };
        let loaded = (|| -> Result<()> {
            match bank_source(copy.is_some(), held.is_some(), reader.is_some()) {
                BankSource::Copy => {}
                // (the mapping's pages, which its locks keep checked, not the file's again)
                BankSource::Registered => {
                    self.metric_add("prefill_bank_registered_layers", 1.0);
                    self.group.load_layer_bank(layer, ahead)?;
                }
                // (passed by while it was registered, and given up since: its pages are no longer kept checked, so a checked copy now)
                BankSource::ReadNow => {
                    if !self.last_metrics.contains_key("prefill_bank_first_late") {
                        if let Some(reader) = reader.as_ref() {
                            self.last_metrics.insert("prefill_bank_first_late".into(), json!(reader.missed(layer)));
                        }
                    }
                    let reading = Instant::now();
                    copy = reader.as_mut().map(|reader| reader.read_now(layer)).transpose()?.flatten();
                    self.metric_add("prefill_bank_wait_seconds", reading.elapsed().as_secs_f64());
                    self.metric_add("prefill_bank_read_late_layers", 1.0);
                    if copy.is_none() {
                        self.group.load_layer_bank(layer, ahead)?;
                    }
                }
                BankSource::Mapping => self.group.load_layer_bank(layer, ahead)?,
            }
            if let Some(copy) = &mut copy {
                if self.lock_bank_buffer(copy) { self.metric_add("prefill_bank_locked_copies", 1.0); }
                self.group.load_layer_bank_from(layer, copy.sources(), ahead)?;
                self.metric_add("prefill_bank_copied_layers", 1.0);
            }
            Ok(())
        })();
        // (a load that went through waited for the copies of the one before: the holds before it go; a failed one may not have, and they stay
        // until the pass's end, where the bank's clearing waits for every copy)
        if loaded.is_ok() { self.bank_held.clear(); }
        self.bank_held.extend(held);
        loaded?;
        if let Some(reader) = reader {
            // The GPU now owns the entire bank: the same host buffer can receive the
            // next layer while this layer computes, without keeping two host copies.
            // (loaded ahead, the copy is gathered on a thread of its own: its buffer is kept until the layer's turn, whose commit waits for it)
            if ahead && copy.is_some() {
                self.bank_copy_ahead = copy;
            } else {
                reader.recycle(copy);
            }
            if layer + 1 < layers { reader.start(layer + 1); }
        }
        Ok(())
    }

    /// `layer`'s turn in a pass that loads its banks ahead: the bank loaded for it is pointed at, and the copy it was gathered from goes back to the
    /// reader.
    pub(super) fn commit_prefill_bank(&mut self, layer: usize, reader: &mut Option<crate::layer_bank::Prefetch>) -> Result<()> {
        self.group.commit_layer_bank(layer)?;
        if let (Some(reader), Some(copy)) = (reader.as_mut(), self.bank_copy_ahead.take()) {
            reader.recycle(Some(copy));
            // (the next read goes into it now: the load ahead started what reads it could, with this buffer still held)
            reader.start(layer + 1);
            self.metric_add("prefill_bank_returned_at_turn", 1.0);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_batches(&mut self, tokens: &[u32], mut position: usize, plan: &[(usize, Vec<&'static str>)], batch: usize,
                       empty_before_prepare: bool, cancelled: &dyn Fn() -> bool, preempt: Option<&dyn Fn() -> bool>,
                       progress: &mut dyn FnMut(usize, usize)) -> Result<Option<Option<Vec<f32>>>> {
        let mut output = None;
        let beginning = position;
        let mut fill_empty_slots = if self.partial && !self.deferred && tokens.len() - position > batch {
            let (slots, held) = self.group.slots()?;
            slots > 0 && held < slots && (held == 0 || empty_before_prepare)
        } else { false };
        // The plan's last checkpoint, where it stands a few rows before the end (a turn's, before the generation prompt), is taken inside the
        // batch that reaches it, not by ending a batch there: a second batch of those rows streamed their experts again (a partially resident
        // model, read serially; CAPTURE_TAIL).
        let capture = plan
            .last()
            .filter(|(at, _)| {
                let seg_start = plan
                    .iter()
                    .rev()
                    .skip(1)
                    .map(|(p, _)| *p)
                    .find(|&p| p > position)
                    .unwrap_or(position);
                self.capture_possible(*at, position, seg_start, tokens.len(), batch)
            })
            .map(|(at, kinds)| (*at, kinds.clone()));
        let stops: Vec<usize> = plan.iter().map(|(at, _)| *at).filter(|at| capture.as_ref().is_none_or(|(taken, _)| taken != at))
            .chain([tokens.len()]).collect();
        for stop in stops {
            // (Both devices at once where the segment has batches to overlap: the checkpoints between segments, and the end of the read, drain it. A read
            // that fills empty slots takes its first batch alone and fills them (below), and the batches after it overlap: the cold first request of a
            // process was read serially to its end.)
            let mut declined = false;
            let eligible = self.overlap_possible();
            while position < stop {
                if cancelled() {
                    return Ok(None);
                }
                if position > beginning && preempt.is_some_and(|p| p()) {
                    return Ok(None);
                }
                if !fill_empty_slots && !declined && self.history.len() == position {
                    // (eligibility first: where the overlap cannot be taken the list of what remains is not built at each step)
                    if let Some(overlapped) = overlap_segment(eligible, position, stop, batch) {
                        match self.prefill_overlapped(tokens, &overlapped, batch, cancelled, preempt, progress)? {
                            Overlapped::Cancelled => return Ok(None),
                            Overlapped::Declined => declined = true,
                            Overlapped::Read(logits) => {
                                position = overlapped.last().map_or(position, |(_, end)| *end);
                                if logits.is_some() {
                                    output = logits;
                                }
                            }
                        }
                        if cancelled() {
                            return Ok(None);
                        }
                        continue;
                    }
                }
                let mut end = (position + batch).min(stop);
                // (none is left to a batch of one row, which may be an image's or end a block begun in one)
                if !self.images.is_empty() && stop - end == 1 && end - position > 2 {
                    end -= 1;
                }
                // The next batch's PLE rows arrive while this one runs (a fully resident model's next text batch, its rows decoded too:
                // forward takes them).
                let next = (end + batch).min(tokens.len());
                self.prefetch_ple(&tokens[..end], &tokens[end..next])?;
                self.prepare_next = (self.resident && self.images.is_empty() && next - end > VERIFIED_PREFILL)
                    .then(|| (tokens[end.saturating_sub(2)..end].to_vec(), tokens[end..next].to_vec()));
                let inside = capture.as_ref().map(|(at, _)| *at).filter(|at| *at > position && *at < end);
                if let Some(at) = inside {
                    self.group.capture_at((at - position) as u64)?;
                    self.capture_back = end - at;
                    self.captured_hidden = None;
                }
                let forwarded = self.forward(&tokens[position..end], end == tokens.len());
                let complete = inside.is_some() && self.group.capture_complete();
                if inside.is_some() {
                    self.capture_back = 0;
                    self.group.capture_at(0)?;
                }
                output = forwarded?.0;
                self.metric_count("prefill_batches", 1);
                if inside.is_some() && !complete {
                    // (a batch read another way, as passes, took no capture: the checkpoint is not taken, and the next request that would
                    // have resumed there reads from an earlier one)
                    self.metric_count("prefill_capture_missed", 1);
                } else if let (Some(at), Some((_, kinds))) = (inside, capture.as_ref()) {
                    let hidden = self.captured_hidden.take();
                    let mut first = None;
                    for kind in kinds.clone() {
                        let saved = first.map_or(Saved::Capture(0), Saved::Slot);
                        first = Some(self.save_checkpoint_from(kind, at, saved, hidden.clone(), None)?);
                    }
                    self.metric_count("prefill_captured_checkpoints", 1);
                } else if let Some((at, kinds)) = capture.as_ref().filter(|(at, _)| *at == end) {
                    // (a batch that happened to end there: the checkpoint as before)
                    let _ = at;
                    for kind in kinds.clone() {
                        self.save_checkpoint(kind)?;
                    }
                }
                if cancelled() {
                    return Ok(None);
                }
                position = end;
                progress(end, tokens.len());
                if fill_empty_slots && position < tokens.len() && position - beginning >= batch && !cancelled() {
                    // Borrowing may refill only some slots from an interrupted warm-up
                    // although the request began with an empty cache. Learn from a batch before
                    // filling the rest. A cache already populated before preparation, or filled
                    // completely by it, keeps its existing policy.
                    let filling = Instant::now();
                    self.group.rebalance(0)?;
                    self.metric_add("prefill_cache_fill_seconds", filling.elapsed().as_secs_f64());
                    fill_empty_slots = false;
                }
            }
            if let Some((_, kinds)) = plan.iter().find(|(at, _)| *at == stop) {
                for kind in kinds.clone() {
                    self.save_checkpoint(kind)?;
                }
            }
        }
        Ok(Some(output))
    }

    /// Range in `plan` of trailing checkpoints from `layer_end` to `end` that a layer-order pass can capture inside itself
    /// ([`Model::layer_prefill_segments`]): fewer than [`LAYER_PREFILL_MIN`] rows in total after `layer_end` (with at least two rows
    /// between adjacent checkpoints and after the last), the prefix before `layer_end` at least [`LAYER_PREFILL_MIN`] rows in the same
    /// segment, a text prompt on one device with capture enabled. STRAYDOG_CAPTURE=0 (development) leaves them to the ordinary path.
    pub(super) fn layer_tail_captures(&self, position: usize, end: usize, layer_end: usize, plan: &[(usize, Vec<&'static str>)], segment: usize) -> Option<std::ops::Range<usize>> {
        if !(self.capture && self.partial && !self.deferred && self.images.is_empty() && self.group.backends.len() == 1
             && self.group.can_capture() && !self.group.mtp_parts()) {
            return None;
        }
        layer_tail_capture_range(position, end, layer_end, plan, segment)
    }

    /// Whether a read from `position` (`seg_start` for the final segment) to `end` in batches of `batch` rows takes its last checkpoint
    /// at `at` inside a batch ([`Model::prefill_batches`]): the actual batch containing `at` runs through `prefill_layers`
    /// (`batch_end - batch_start > VERIFIED_PREFILL`), `at` stands at most [`CAPTURE_TAIL`] rows before `end`, every device has a spare
    /// capture buffer, and on fully resident placements the read does not enter `pipelined_prefill` (keeping identical batch boundaries
    /// across undrafted, MTP, and DFlash2 runs). STRAYDOG_CAPTURE=0 (development) ends a batch there as before.
    pub(super) fn capture_possible(&self, at: usize, position: usize, seg_start: usize, end: usize, batch: usize) -> bool {
        let could_pipeline = self.resident
            && end.saturating_sub(position) > self.prefill_batch_size
            && (self.group.backends.len() == 2
                || (self.group.backends.len() == 1 && self.group.keeps_mtp_rows()));
        if !(self.capture
            && at > seg_start
            && at < end
            && end - at <= CAPTURE_TAIL
            && batch > 0
            && self.images.is_empty()
            && !self.deferred
            && !could_pipeline
            && !self.overlap_possible()
            && self.warm_stop.is_none()
            && self.group.can_capture())
        {
            return false;
        }
        let batch_start = seg_start + ((at - 1 - seg_start) / batch) * batch;
        let batch_end = (batch_start + batch).min(end);
        batch_end - batch_start > VERIFIED_PREFILL
    }

    /// Whether a partially resident read may take both devices' layers at once (see [`Model::prefill_overlapped`]): two NVIDIA GPUs, a text prompt,
    /// no warm-up that a request may stop, no deferred pass, and STRAYDOG_PREFILL_OVERLAP not 0.
    pub(super) fn overlap_possible(&self) -> bool {
        prefill_overlap() && self.partial && !self.group.parts() && !self.dflash2_active()
            && self.group.backends.len() == 2 && self.images.is_empty()
            && self.warm_stop.is_none() && !self.deferred && overlap_split_ok(self.group.split())
    }

    /// A read of `batches` through both devices at the same time: the first device runs the first layers of a batch and hands its rows to the
    /// second through host memory, which runs the rest (and the MTP layer's pairs) while the first device already has the next batch. Each device
    /// still runs its own layers in order, one batch at a time, with the kernels, rows and sums of the serial path; only which batch a device
    /// holds meanwhile differs. The caller drains it (this returns after the second device has finished every batch) where the serial code must
    /// run: a checkpoint, the end of the read, a cancellation. The rows between the devices travel in two buffers made once for the segment and
    /// handed back and forth. Where the buffers cannot be had the read is declined and the caller reads serially.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn prefill_overlapped(&mut self, tokens: &[u32], batches: &[(usize, usize)], batch: usize, cancelled: &dyn Fn() -> bool,
                          preempt: Option<&dyn Fn() -> bool>, progress: &mut dyn FnMut(usize, usize)) -> Result<Overlapped> {
        let (position, stop) = (batches[0].0, batches[batches.len() - 1].1);
        if stop > self.context || tokens[position..stop].iter().any(|token| *token as usize >= VOCABULARY) {
            return Err("Straydog token or context is out of range".into());
        }
        let speculative = self.speculative > 0;
        let widest = batches.iter().map(|(first, end)| end - first).max().unwrap_or(0);
        let (width, layers) = (self.weights.shape.hc_width(), self.weights.shape.layers);
        let (Some(first_buffer), Some(second_buffer)) = (crate::gpu::zeroed_floats(widest * width), crate::gpu::zeroed_floats(widest * width)) else {
            return Ok(Overlapped::Declined);
        };
        let began = Instant::now();
        // Everything the batches write lies in `position..stop` (see `forward`): asked for once, before the second thread starts.
        self.set_rope(position, stop - position)?;
        self.ensure_kv(stop)?;
        self.protect(position.saturating_sub(usize::from(speculative)), stop)?;
        let split = self.group.split().ok_or("Straydog overlapped read: no layer split")?;
        let spans = prefill_spans(&self.group.decoder_spans(1), 4);
        let (spans_a, spans_b): (Vec<(usize, (usize, usize))>, Vec<(usize, (usize, usize))>) =
            spans.iter().copied().enumerate().partition(|(_, (first, _))| *first < split);
        if spans_a.is_empty() || spans_b.is_empty() || spans_a.iter().any(|(_, (_, last))| *last > split) {
            return Err("Straydog overlapped read: the spans do not follow the split".into());
        }
        let completed = std::sync::atomic::AtomicUsize::new(position);
        let before = self.final_hidden.clone();
        // The borrows are split before the threads start, each part by itself: the weights shared (the second device's thread decodes the MTP pairs'
        // token rows and a third reads each batch's rows ahead, both with `&Weights`, and the operands of the PLE layer and the MTP layer are
        // borrowed from them: they live no longer than the borrow, as the compiler sees), the two devices each as a `&mut` of its own (this thread
        // takes the first, the second's thread the second), and nothing of the Model else is touched until the scope has ended: what the first
        // thread would have noted in it (the history, the draft vocabulary's tokens, the metrics) it keeps by the way and notes after.
        let weights: &Weights = &self.weights;
        let mtp_operands = if speculative { mtp_operands_of(weights)? } else { Vec::new() };
        let ple_operands = ple_operands_of(weights)?;
        let (first_device, second_device) = self.group.backend_pair()?;
        let mut cut = false;
        let mut failure: Option<String> = None;
        let mut first_half = StageSeconds::default();
        let mut dispatched = position;
        let outcome: Result<(Option<Vec<f32>>, StageSeconds)> = std::thread::scope(|scope| {
            let (sender, receiver) = std::sync::mpsc::sync_channel::<(usize, usize, Vec<f32>, Arc<Vec<f32>>)>(1);
            let (give, take) = std::sync::mpsc::channel::<Vec<f32>>();
            let _ = give.send(first_buffer);
            let _ = give.send(second_buffer);
            let (spans_b, mtp_operands, completed, ple_operands, spans_a) = (&spans_b, &mtp_operands, &completed, &ple_operands, &spans_a);
            let worker = scope.spawn(move || -> Result<(Option<Vec<f32>>, StageSeconds)> {
                let backend = second_device;
                let mut previous = before;
                // (the rows the MTP layer's device has kept from the batch before, for the pair that crosses two batches)
                let mut carried = 0u64;
                let mut times = StageSeconds::default();
                let mut idle = Instant::now();
                for (start, end, rows, token_rows) in receiver {
                    times.idle += idle.elapsed().as_secs_f64();
                    let busy = Instant::now();
                    let batch_tokens = &tokens[start..end];
                    let steps = batch_tokens.len();
                    // The rows go up and their buffer goes back to the first device's thread at once: the upload has copied them out.
                    backend.prefill_rows(spans_b[0].1 .0, &rows[..steps * width])?;
                    let _ = give.send(rows);
                    let mut final_row = Vec::new();
                    for (_, (first, last)) in spans_b.iter() {
                        // (the last row of the last span back: the MTP layer reads the rows from the device)
                        let wanted = u64::from(*last == layers);
                        let output = backend.prefill_layers(*first, *last, None, start as u64, steps as u64, wanted)?;
                        if wanted > 0 {
                            final_row = output;
                        }
                    }
                    times.second += busy.elapsed().as_secs_f64();
                    if speculative {
                        let pairing = Instant::now();
                        let host = if carried == 0 { previous.as_deref().filter(|_| start > 0) } else { None };
                        mtp_prompt_pairs(backend, mtp_operands, &token_rows, batch_tokens, start, host, carried)?;
                        carried = steps as u64;
                        times.mtp += pairing.elapsed().as_secs_f64();
                    }
                    previous = Some(final_row);
                    completed.store(end, std::sync::atomic::Ordering::Release);
                    idle = Instant::now();
                }
                Ok((previous, times))
            });
            // A thread reads each batch's first-layer rows and PLE rows ahead (one batch queued), where the first device's thread read them between
            // its batches: the device waited for them, and for the batch's PLE rows beside the first layer.
            let (prepared_send, prepared) = std::sync::mpsc::sync_channel::<Result<(Arc<Vec<f32>>, Vec<f32>)>>(1);
            scope.spawn(move || {
                for &(start, end) in batches {
                    let next = (end + batch).min(tokens.len());
                    if prepared_send.send(prepare_batch(weights, tokens, start, end, next)).is_err() {
                        break;
                    }
                }
            });
            for &(start, end) in batches {
                if cancelled() || (dispatched > position && preempt.is_some_and(|p| p())) {
                    cut = true;
                    break;
                }
                let waiting = Instant::now();
                let Ok(mut rows) = take.recv() else { break };
                first_half.blocked += waiting.elapsed().as_secs_f64();
                let busy = Instant::now();
                let mut token_rows = None;
                let reading = Instant::now();
                let read = prepared.recv().map_err(|_| "the overlapped read's batch preparation ended early".to_string()).and_then(|read| read);
                first_half.rows_wait += reading.elapsed().as_secs_f64();
                let staged = read
                    .and_then(|read| {
                        token_rows = Some(read.0.clone());
                        overlap_first_half(first_device, ple_operands, tokens, start, end, spans_a, &mut rows[..(end - start) * width], read, &mut first_half)
                    });
                first_half.first += busy.elapsed().as_secs_f64();
                match staged {
                    Ok(()) => {
                        dispatched = end;
                        let waiting = Instant::now();
                        let Some(token_rows) = token_rows else { break };
                        if sender.send((start, end, rows, token_rows)).is_err() {
                            break;
                        }
                        first_half.blocked += waiting.elapsed().as_secs_f64();
                        progress(completed.load(std::sync::atomic::Ordering::Acquire), tokens.len());
                    }
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            drop(sender);
            drop(prepared);
            worker.join().unwrap_or_else(|_| Err("a Straydog stage thread panicked".into()))
        });
        // (the batches the first device took are in the history, whatever became of the rest: as the serial path has them after each batch)
        self.history.extend_from_slice(&tokens[position..dispatched]);
        self.draft_note(&tokens[position..dispatched]);
        self.metric_count("prefill_batches", batches.iter().filter(|(_, end)| *end <= dispatched).count() as u64);
        let (row, second_half) = finish_device_work(outcome, failure.map_or(Ok(()), Err))?;
        self.metric_count("prefill_overlap_batches", batches.len() as u64);
        self.metric_add("prefill_overlap_seconds", began.elapsed().as_secs_f64());
        self.metric_add("prefill_overlap_first_seconds", first_half.first);
        self.metric_add("prefill_overlap_first_blocked_seconds", first_half.blocked);
        self.metric_add("prefill_overlap_first_prep_seconds", first_half.prep);
        self.metric_add("prefill_overlap_first_rows_wait_seconds", first_half.rows_wait);
        self.metric_add("prefill_overlap_first_ple_seconds", first_half.ple);
        self.metric_add("prefill_overlap_first_span_calls_seconds", first_half.span_calls);
        self.metric_add("prefill_overlap_first_last_span_seconds", first_half.last_span);
        self.metric_add("prefill_overlap_second_seconds", second_half.second);
        self.metric_add("prefill_overlap_second_mtp_seconds", second_half.mtp);
        self.metric_add("prefill_overlap_second_idle_seconds", second_half.idle);
        if row.is_some() {
            self.final_hidden = row.clone();
        }
        // (a cancel that came while the second device drained the last batches and its MTP pairs is the request's: the serial path looks right after each batch)
        if overlap_stopped(cut, cancelled) {
            return Ok(Overlapped::Cancelled);
        }
        progress(completed.load(std::sync::atomic::Ordering::Acquire), tokens.len());
        match row {
            Some(row) if stop == tokens.len() => Ok(Overlapped::Read(Some(self.head_logits(&row, false)?))),
            _ => Ok(Overlapped::Read(None)),
        }
    }

    /// Whether a prompt's batches overlap on two GPUs: the first device starts batch n+1 on its
    /// layers while the second finishes batch n on its own, nothing waiting on the host between
    /// (with experts split, each also helps the other's batch on its helper stream). On one device that keeps the MTP rows, each
    /// batch's MTP pairs follow it on the stream, where its rows went to the host and back with every 512 pairs.
    pub(super) fn pipelined_prefill(&self, tokens: usize) -> Result<bool> {
        // (one device: only where it keeps the MTP rows, Qwen4 on RDNA4 with MTP, see Group::assign_roles)
        let devices = match self.group.backends.len() { 2 => true, 1 => self.speculative > 0 && self.group.keeps_mtp_rows(), _ => false };
        Ok(self.images.is_empty() && self.resident && !self.dflash2_active()
           && (self.speculative == 0 || self.group.keeps_mtp_rows()) && devices
           && tokens > self.prefill_batch_size)
    }
}

fn is_kana_or_jp_punct(c: char) -> bool {
    ('\u{3040}'..='\u{30FF}').contains(&c)
        || ('\u{FF65}'..='\u{FF9F}').contains(&c)
        || matches!(
            c,
            '、' | '。' | '「' | '」' | '『' | '』' | '（' | '）' | '・' | 'ー'
                | '〜' | '！' | '？' | '：' | '；' | '【' | '】' | '《' | '》'
                | '〈' | '〉' | '〔' | '〕' | '…' | '‥'
        )
}

fn is_cjk_ideograph(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// Select up to `limit` token IDs at or past `base_rows` for single-GPU CUDA reduced draft vocabulary:
/// 1. All Japanese kana and punctuation tokens (which sit high in Qwen4's byte-level BPE IDs: ~153K..248K).
/// 2. All single-character CJK ideograph tokens.
/// 3. Lowest-ID (most frequent BPE merge) multi-character CJK tokens up to `limit`.
pub(super) fn select_draft_seed_tokens(token_bytes: &crate::constraint::TokenBytes, base_rows: u64, limit: usize) -> Vec<u32> {
    if limit == 0 {
        return Vec::new();
    }
    let upper = token_bytes.len().min(VOCABULARY);
    let start = (base_rows as usize).min(upper);
    let mut kana = Vec::new();
    let mut single_kanji = Vec::new();
    let mut multi_kanji = Vec::new();
    for id in start..upper {
        let Some(bytes) = token_bytes.text_of(id as u32) else { continue };
        let Ok(text) = std::str::from_utf8(bytes) else { continue };
        if text.is_empty() {
            continue;
        }
        if text.chars().any(is_kana_or_jp_punct) {
            kana.push(id as u32);
        } else if text.chars().any(is_cjk_ideograph) {
            if text.chars().count() == 1 {
                single_kanji.push(id as u32);
            } else {
                multi_kanji.push(id as u32);
            }
        }
    }
    let mut out = Vec::with_capacity(limit.min(kana.len() + single_kanji.len() + multi_kanji.len()));
    for bucket in [&kana, &single_kanji, &multi_kanji] {
        let take = limit.saturating_sub(out.len());
        if take == 0 {
            break;
        }
        out.extend_from_slice(&bucket[..bucket.len().min(take)]);
    }
    out
}

/// Base draft vocabulary rows by target model and device count.
pub(super) fn draft_rows_for(model: &str, devices: usize) -> u64 {
    if model == crate::shape::QWEN4.model {
        if devices == 1 { QWEN4_SINGLE_DRAFT_ROWS } else { QWEN4_DRAFT_ROWS }
    } else {
        DRAFT_ROWS
    }
}

/// Rebuild the draft vocabulary extras after overflow: restore all `seed` tokens first, then backfill
/// the most recent dynamic tokens from `history` up to `cap - dynamic_headroom` (leaving half the
/// non-seed dynamic capacity free so long multilingual contexts do not reset on every new token).
pub(super) fn rebuild_draft_extras(seed: &[u32], history: &[u32], rows: u64, cap: usize) -> (Vec<u32>, HashSet<u32>) {
    let mut extras = HashSet::with_capacity(cap);
    let mut pending = Vec::with_capacity(cap);
    for &token in seed {
        if extras.insert(token) {
            pending.push(token);
            if pending.len() == cap {
                break;
            }
        }
    }
    let dynamic_budget = cap.saturating_sub(pending.len());
    let refill_target = pending.len() + dynamic_budget / 2;
    if pending.len() < refill_target {
        for &token in history.iter().rev() {
            if u64::from(token) >= rows && (token as usize) < VOCABULARY && extras.insert(token) {
                pending.push(token);
                if pending.len() == refill_target {
                    break;
                }
            }
        }
    }
    (pending, extras)
}

#[cfg(test)]
mod draft_seed_tests {
    use super::{draft_rows_for, rebuild_draft_extras, select_draft_seed_tokens, DRAFT_ROWS, QWEN4_DRAFT_ROWS, QWEN4_SINGLE_DRAFT_ROWS};

    #[test]
    fn draft_rows_match_model_and_device_count() {
        assert_eq!(draft_rows_for(crate::shape::QWEN4.model, 1), QWEN4_SINGLE_DRAFT_ROWS);
        assert_eq!(draft_rows_for(crate::shape::QWEN4.model, 2), QWEN4_DRAFT_ROWS);
        assert_eq!(draft_rows_for(crate::shape::QWEN38.model, 1), DRAFT_ROWS);
        assert_eq!(draft_rows_for(crate::shape::QWEN38.model, 2), DRAFT_ROWS);
    }

    #[test]
    fn draft_reset_preserves_seeds_and_leaves_dynamic_headroom() {
        let seed = vec![100_000, 100_001, 100_002, 100_003];
        let history: Vec<u32> = (110_000..110_020).collect();
        // cap = 12, seed = 4 -> dynamic_budget = 8 -> refills 4 latest history tokens (total 8, leaving 4 free slots!).
        let (pending, extras) = rebuild_draft_extras(&seed, &history, 65_536, 12);
        assert_eq!(pending.len(), 8);
        assert_eq!(extras.len(), 8);
        for &s in &seed {
            assert!(extras.contains(&s), "seed token {s} must survive reset");
        }
        // Most recent history tokens come first after seeds.
        assert_eq!(&pending[4..], &[110_019, 110_018, 110_017, 110_016]);
    }

    #[test]
    fn seed_tokens_prioritize_kana_then_single_kanji_then_low_id_multi_kanji() {
        let mut bytes = vec![b"x".to_vec(); 40];
        let special = vec![false; 40];
        // Below base_rows (10): must never be included.
        bytes[3] = "あ".as_bytes().to_vec();
        bytes[5] = "漢".as_bytes().to_vec();
        // Multi-char kanji at low IDs (12, 14).
        bytes[12] = "日本語".as_bytes().to_vec();
        bytes[14] = "計算".as_bytes().to_vec();
        // Single-char kanji at mid ID (20).
        bytes[20] = "字".as_bytes().to_vec();
        // Kana & JP punctuation at high IDs (30, 35) — as in Qwen4 BPE.
        bytes[30] = "です".as_bytes().to_vec();
        bytes[35] = "。".as_bytes().to_vec();
        // ASCII / invalid UTF-8 above base_rows: ignored.
        bytes[25] = b"hello".to_vec();
        bytes[26] = vec![0xff, 0xfe];

        let table = crate::constraint::TokenBytes::new(bytes, special);
        assert_eq!(select_draft_seed_tokens(&table, 10, 10), vec![30, 35, 20, 12, 14]);
        // Tight limit keeps all kana + single kanji before multi-char kanji.
        assert_eq!(select_draft_seed_tokens(&table, 10, 4), vec![30, 35, 20, 12]);
        assert_eq!(select_draft_seed_tokens(&table, 10, 0), Vec::<u32>::new());
    }
}
