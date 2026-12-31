use super::*;

/// Outcome of [`Model::generate_speculative_with_state`].
pub(super) enum SpeculativeStep {
    Yield(pipeline::Hand),
    NeedPagedPreempt(pipeline::Hand),
    Done,
}

impl Model {
    /// The rows through every layer and the head: with `sampling`, each row's logits for the draw, or its `top` greatest
    /// when the draw can use those (Sampling::target_read_top / target_read_top_p: penalty or top_p candidates still need a
    /// host-side completeness proof).
    pub(super) fn verify(&mut self, tokens: &[u32], sampling: bool, top: usize, inv_temp: Option<f32>) -> Result<Verified> {
        let last = self.weights.shape.layers - 1;
        if !self.partial && self.group.chains_verification() {
            let embeddings = self.verify_chained(tokens)?;
            let mut clock = Instant::now();
            let ((targets, scores, _), hidden) = self.with_operands(Model::head_operands, |group, operands| {
                group.output_head_chained(operands, last, tokens.len(), sampling, top, false, inv_temp)
            })?;
            self.phase("verify: head", &mut clock);
            return Ok((Vec::new(), embeddings, hidden, targets, scores, None));
        }
        let (first, embeddings, rows, assist_layers) = self.verify_rows(tokens, true)?;
        let mut clock = Instant::now();
        // (STRAYDOG_PIPELINE: the head on the second GPU alone, as the pipelined passes run it, so that two runs are the same arithmetic)
        let alone = self.frozen_now() && self.group.backends.len() == 2;
        let (targets, scores, hidden) = match rows {
            Some(hidden) => {
                let (targets, scores, _) = self.with_operands(Model::head_operands, |group, operands| {
                    if alone { group.output_head_alone(operands, &hidden, sampling, top, false, inv_temp) }
                    else { group.output_head(operands, &hidden, sampling, top, false, inv_temp) }
                })?;
                (targets, scores, hidden)
            }
            // (the last span left its rows in its device's workspace: the head reads them there, and hands them back with its answer)
            None => {
                let ((targets, scores, _), hidden) = self.with_operands(Model::head_operands, |group, operands| {
                    if alone {
                        group.output_head_chained_alone(operands, last, tokens.len(), sampling, top, false, inv_temp)
                    } else {
                        group.output_head_chained(operands, last, tokens.len(), sampling, top, false, inv_temp)
                    }
                })?;
                (targets, scores, hidden)
            }
        };
        self.phase("verify: head", &mut clock);
        Ok((first, embeddings, hidden, targets, scores, assist_layers))
    }

    /// Re-read only the verification head from the retained, unmodified hidden rows.
    /// Keep the same split/single-device arithmetic as the head in `verify`; no decoder layer runs again.
    pub(super) fn verified_full_scores(&mut self, hidden: &[f32]) -> Result<Scores> {
        let chained = !self.partial && self.group.chains_verification();
        let alone = !chained && self.frozen_now() && self.group.backends.len() == 2;
        let (_, scores, _) = self.with_operands(Model::head_operands, |group, operands| {
            if alone { group.output_head_alone(operands, hidden, true, 0, false, None) }
            else { group.output_head(operands, hidden, true, 0, false, None) }
        })?;
        match scores {
            Some(scores @ Scores::Logits(_)) => Ok(scores),
            _ => Err("Straydog verification head returned no full logits".into()),
        }
    }

    /// A short prompt through the verification spans, every row kept: its fixed cost is that of a few decode steps rather than of a batched
    /// prefill. A partially resident model's passes take up to [`PROMPT_ROWS`] rows (four cost it less per row than a wider pass); a fully
    /// resident one's as many as a verification takes, so a turn's tail after its checkpoint (the generation prompt, five or six tokens)
    /// is one pass, not two.
    pub(super) fn prefill_verified(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(tokens.len() * self.weights.shape.hc_width());
        for chunk in tokens.chunks(if self.partial { PROMPT_ROWS } else { VERIFY_ROWS }) {
            crate::progress::touch();
            let (first, embeddings, hidden, _) = self.verify_rows(chunk, false)?;
            let hidden = hidden.ok_or("Straydog verification has no rows")?;
            self.commit(chunk, chunk.len(), &first, &embeddings)?;
            rows.extend_from_slice(&hidden);
        }
        Ok(rows)
    }

    /// Whether a prompt batch's passes can run on both devices at once ([`Model::prefill_passes_overlapped`]): the layers split between two
    /// devices that each have a CPU engine of their own (the pipeline's configuration), a text batch.
    pub(super) fn prompt_passes_overlap(&self) -> bool {
        self.partial && !self.dflash2_active() && self.cpu_second.is_some() && self.group.backends.len() == 2 && !self.group.parts() && self.images.is_empty()
            && self.rope_delta == 0 && !self.rope_table && self.warm_stop.is_none() && !self.deferred
            && self.group.split().is_some_and(|split| split >= 2)
    }

    /// [`Model::prefill_verified`] with the two devices on different passes at once: the first device runs a pass's layers up to the split and
    /// hands its rows to the second through host memory, which runs the rest while the first has the next pass. Every row of a prompt is known
    /// before its pass, so no pass waits for the one before it to be decided: each device runs its own layers in order, a pass at a time, with
    /// the kernels, rows and sums of the serial passes (a pass's rows go through the host between the first layer, the PLE layer and the spans,
    /// as the pipelined decoding's do). The rows after the last layer come back in order.
    pub(super) fn prefill_passes_overlapped(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let position = self.history.len();
        let split = self.group.split().ok_or("Straydog overlapped passes: no layer split")?;
        let mut context: Vec<u32> = self.history[position.saturating_sub(2)..].to_vec();
        let kept = context.len();
        context.extend_from_slice(tokens);
        let weights: &Weights = &self.weights;
        let (width, layers) = (weights.shape.hc_width(), weights.shape.layers);
        let ple_operands = ple_operands_of(weights)?;
        let (first_device, second_device) = self.group.backend_pair()?;
        let mut failure: Option<String> = None;
        let outcome: Result<Vec<f32>> = std::thread::scope(|scope| {
            let (sender, receiver) = std::sync::mpsc::sync_channel::<(usize, Vec<f32>)>(1);
            let total = tokens.len();
            let worker = scope.spawn(move || -> Result<Vec<f32>> {
                let mut rows = Vec::with_capacity(total * width);
                for (start, hidden) in receiver {
                    let steps = (hidden.len() / width) as u64;
                    let hidden = second_device.verify_span(split, layers, &hidden, (position + start) as u64)?;
                    second_device.verify_commit(split, layers, steps)?;
                    rows.extend_from_slice(&hidden);
                }
                Ok(rows)
            });
            for start in (0..tokens.len()).step_by(PROMPT_ROWS) {
                crate::progress::touch();
                let end = (start + PROMPT_ROWS).min(tokens.len());
                let pass = (|| -> Result<Vec<f32>> {
                    let ids: Vec<i64> = tokens[start..end].iter().map(|token| i64::from(*token)).collect();
                    let hidden = tile(&weights.rows("token_embd.weight", &ids)?, weights.shape);
                    let embeddings = weights.rows(PLE_TABLE, &ple_indices_of(weights, &context[..kept + start], &tokens[start..end])?)?;
                    let at = (position + start) as u64;
                    let first = first_device.verify_span(0, 1, &hidden, at)?;
                    first_device.copy_state("@ple-snapshot:blk.1.", "@ple:blk.1.")?;
                    let hidden = first_device.ple_rows("blk.1.", &first, &embeddings, &ple_operands)?;
                    let hidden = first_device.verify_span(1, split, &hidden, at)?;
                    first_device.verify_commit(0, 1, (end - start) as u64)?;
                    first_device.verify_commit(1, split, (end - start) as u64)?;
                    Ok(hidden)
                })();
                match pass {
                    Ok(hidden) => {
                        if sender.send((start, hidden)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            drop(sender);
            worker.join().unwrap_or_else(|_| Err("a Straydog stage thread panicked".into()))
        });
        let rows = finish_device_work(outcome, failure.map_or(Ok(()), Err))?;
        if rows.len() / width != tokens.len() {
            return Err("Straydog overlapped passes lost rows".into());
        }
        self.metric_count("prefill_overlapped_passes", tokens.len().div_ceil(PROMPT_ROWS) as u64);
        Ok(rows)
    }

    /// [`Model::verify_rows`] with the host out of the pass (Group::chains_verification): the first layer, the PLE layer and
    /// every span queued on their devices one after the other, the rows handed GPU to GPU between them, for the head to read
    /// where the last span left them. The PLE rows' embeddings come back (a partial acceptance replays them).
    pub(super) fn verify_chained(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut clock = Instant::now();
        crate::progress::touch();
        self.ensure_kv((self.history.len() + tokens.len()).min(self.context))?;
        self.protect(self.history.len(), self.history.len() + tokens.len())?;
        let position = self.history.len() as u64;
        let ple_pre = Instant::now();
        self.prefetch_ple(&self.history, tokens)?;
        self.ple_wait += ple_pre.elapsed().as_secs_f64();
        let hidden = tile(&self.token_embeddings(tokens)?, self.weights.shape);
        self.phase("verify: protect, PLE prefetch, embeddings", &mut clock);
        self.group.verify_queue(0, 1, &hidden, position)?;
        self.phase("verify: first layer", &mut clock);
        let embeddings = self.ple_embeddings(tokens)?;
        self.phase("verify: PLE rows wait", &mut clock);
        self.with_operands(Model::ple_operands, |group, operands| group.ple_front_queue("blk.1.", &embeddings, operands))?;
        self.phase("verify: PLE layer", &mut clock);
        let mut after = 1;
        for (begin, end) in self.group.decoder_spans(1) {
            self.group.verify_chain(after, begin, end, tokens.len(), position)?;
            after = end;
        }
        self.phase("verify: layers (queued)", &mut clock);
        Ok(embeddings)
    }

    /// Whether a verification's first layer and its PLE layer follow each other on the device (see [`Group::front_chained`]).
    pub(super) fn front_chained(&self) -> bool {
        self.group.front_chained()
    }

    /// The rows through the first layer, the PLE layer and the spans. With `keep`, a partially resident model's rows may stay on the device
    /// after the last span (`None`: in its workspace, for [`Group::output_head_chained`]).
    pub(super) fn verify_rows(&mut self, tokens: &[u32], keep: bool) -> Result<(Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<f64>)> {
        // (every row verified is written, kept or not)
        let mut clock = Instant::now();
        crate::progress::touch();
        self.ensure_kv((self.history.len() + tokens.len()).min(self.context))?;
        self.protect(self.history.len(), self.history.len() + tokens.len())?;
        let position = self.history.len() as u64;
        let ple_pre = Instant::now();
        self.prefetch_ple(&self.history, tokens)?;
        self.ple_wait += ple_pre.elapsed().as_secs_f64();
        let hidden = tile(&self.token_embeddings(tokens)?, self.weights.shape);
        self.phase("verify: protect, PLE prefetch, embeddings", &mut clock);
        let chained = self.front_chained();
        // (`None`: the PLE layer's rows are in the first span's workspace, which continues from them)
        let (first, embeddings, mut hidden) = if chained {
            // The first layer runs on the device while the host waits for the PLE rows; the PLE layer then follows it
            // there, and one wait reads back both layers' rows. (A partially resident model's: the first layer's rows are
            // not read back, the PLE layer follows them in place, and the first span continues from the workspace.)
            self.group.verify_queue(0, 1, &hidden, position)?;
            self.phase("verify: first layer", &mut clock);
            let embeddings = self.ple_embeddings(tokens)?;
            self.phase("verify: PLE rows wait", &mut clock);
            if self.partial {
                self.with_operands(Model::ple_operands, |group, operands| group.ple_front_queue("blk.1.", &embeddings, operands))?;
                self.phase("verify: PLE layer", &mut clock);
                (Vec::new(), embeddings, None)
            } else {
                let (first, hidden) = self.with_operands(Model::ple_operands, |group, operands| {
                    group.ple_front("blk.1.", &embeddings, operands)
                })?;
                self.phase("verify: PLE layer", &mut clock);
                (first, embeddings, Some(hidden))
            }
        } else {
            let first = self.group.verify_span(0, 1, &hidden, position)?;
            self.phase("verify: first layer", &mut clock);
            let embeddings = self.ple_embeddings(tokens)?;
            self.phase("verify: PLE rows wait", &mut clock);
            self.group.copy_state("@ple-snapshot:blk.1.", "@ple:blk.1.", "blk.1.")?;
            let hidden = self.with_operands(Model::ple_operands, |group, operands| {
                group.ple_rows("blk.1.", &first, &embeddings, operands)
            })?;
            self.phase("verify: PLE layer", &mut clock);
            (first, embeddings, Some(hidden))
        };
        let layers = Instant::now();
        // The spans chained: each continues from its device's workspace, the rows crossing from the first device to the second GPU to GPU
        // (the fully resident model's route), and the rows after the last span staying there for the head (a partially resident model's
        // spans end in a wait, their layers' hand-off with the host being a host loop, but read nothing back).
        let chain = keep && hidden.is_none() && self.group.chains_verification();
        let mut after = 1;
        for (index, (begin, end)) in self.group.decoder_spans(1).into_iter().enumerate() {
            if chain {
                self.group.verify_chain(after, begin, end, tokens.len(), position)?;
                after = end;
            } else {
                hidden = Some(match hidden.take() {
                    Some(rows) => self.group.verify_span(begin, end, &rows, position)?,
                    None if index == 0 => self.group.verify_span_in_place(begin, end, tokens.len(), position)?,
                    None => return Err("Straydog verification lost its rows".into()),
                });
            }
            self.phase(["verify: layers (first device)", "verify: layers (second device)"][index.min(1)], &mut clock);
        }
        if !chain && hidden.is_none() {
            return Err("Straydog verification has no rows".into());
        }
        let seconds = layers.elapsed().as_secs_f64();
        let assist_layers = (cfg!(feature = "cuda") && keep && self.assist_probing()).then_some(seconds);
        if tokens.len() == 1 && (!cfg!(feature = "cuda") || self.assist_script.is_some()) {
            self.assist_pass(seconds)?;
        }
        Ok((first, embeddings, if chain { None } else { hidden }, assist_layers))
    }

    /// Keep the first `kept` verified tokens; replay DeltaNet and PLE state for the rest.
    pub(super) fn commit(&mut self, tokens: &[u32], kept: usize, first: &[f32], embeddings: &[f32]) -> Result<()> {
        let mut clock = Instant::now();
        for (begin, end) in std::iter::once((0, 1)).chain(self.group.decoder_spans(1)) {
            self.group.verify_commit(begin, end, kept as u64)?;
        }
        self.phase("commit: DeltaNet replay", &mut clock);
        if kept < tokens.len() {
            let embeddings = &embeddings[..kept * self.weights.shape.hidden];
            if self.front_chained() {
                self.with_operands(Model::ple_operands, |group, operands| group.ple_replay("blk.1.", embeddings, operands))?;
            } else {
                self.group.copy_state("@ple:blk.1.", "@ple-snapshot:blk.1.", "blk.1.")?;
                let first = &first[..kept * self.weights.shape.hc_width()];
                self.with_operands(Model::ple_operands, |group, operands| {
                    group.ple_rows("blk.1.", first, embeddings, operands)
                })?;
            }
            self.phase("commit: PLE replay", &mut clock);
        }
        if self.dflash2_active() {
            let position = self.history.len() as u64;
            self.group.dflash2_ingest_verify(position, kept)?;
            self.phase("commit: dflash2 ingest", &mut clock);
        }
        self.history.extend_from_slice(&tokens[..kept]);
        self.draft_note(&tokens[..kept]);
        Ok(())
    }

    /// Accepted draft count and the next token: a match with the GPU's argmax when greedy,
    /// else decided on the rows' logits (see [`sampling::accept`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accept(drafts: &[u32], proposed: &[Vec<(f32, u32)>], targets: &[i32], scores: Option<&Scores>, sampling: &Sampling, generated: &mut Generated,
              rng: &mut Rng) -> (usize, u32) {
        let scores = match scores.filter(|_| sampling.needs_logits()) {
            Some(Scores::Top(top)) if proposed.len() == drafts.len() => return sampling::accept_top_drawn(drafts, proposed, top, sampling, generated, rng),
            Some(Scores::Top(top)) => return sampling::accept_top(drafts, top, sampling, generated, rng),
            Some(Scores::TopZ { .. }) => unreachable!("Scores::TopZ is resolved via try_accept_top_p before Model::accept"),
            Some(Scores::Logits(logits)) => Some(logits.as_slice()),
            None => None,
        };
        let Some(scores) = scores else {
            let accepted = drafts.iter().zip(targets).take_while(|(draft, target)| **draft == **target as u32).count();
            for draft in &drafts[..accepted] {
                generated.insert(*draft);
            }
            return (accepted, targets[accepted] as u32);
        };
        if !drafts.is_empty() && proposed.len() == drafts.len() {
            if let Some(sparse) = proposed
                .iter()
                .map(|p| sampling::sparse_proposal(p, sampling))
                .collect::<Option<Vec<_>>>()
            {
                return sampling::accept_sparse(drafts, &sparse, scores, VOCABULARY, sampling, generated, rng);
            }
        }
        sampling::accept(drafts, scores, VOCABULARY, sampling, generated, rng)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_penalty_top(&mut self, drafts: &[u32], proposed: &[Vec<(f32, u32)>], top: &[Vec<(f32, u32)>], sampling: &Sampling,
                       generated: &mut Generated, rng: &mut Rng, position: u64, keyed: bool) -> Option<(usize, u32)> {
        self.metric_count("penalty_top_passes", 1);
        // Sampling proves every reachable accepted prefix before touching the real Generated/RNG.
        // None preserves their complete pre-pass state, so a full-logit retry needs no second snapshot.
        let accepted = if !proposed.is_empty() {
            None // This optimization preserves the existing point-draft policy for penalized requests.
        } else if keyed {
            let seed = self.sample_seed;
            sampling::try_accept_top_keyed(drafts, top, VOCABULARY, sampling, generated,
                                           &|index| Rng::keyed(seed, position + index as u64))
        } else {
            sampling::try_accept_top(drafts, top, VOCABULARY, sampling, generated, rng)
        };
        if accepted.is_none() {
            self.metric_count("penalty_top_fallback_passes", 1);
        }
        accepted
    }

    pub(super) fn metric_add(&mut self, key: &str, amount: f64) {
        let value = self.last_metrics.get(key).and_then(Value::as_f64).unwrap_or(0.0) + amount;
        self.last_metrics.insert(key.into(), json!(value));
    }

    pub(super) fn metric_count(&mut self, key: &str, amount: u64) {
        let value = self.last_metrics.get(key).and_then(Value::as_u64).unwrap_or(0) + amount;
        self.last_metrics.insert(key.into(), json!(value));
    }

    /// Invalidate measurements after the mapped layers change. A CUDA probe must be restored
    /// on the GPU before the tuner acknowledges the held level.
    pub(super) fn assist_restart(&mut self, reason: &str, mapped: Option<(u64, u64)>) -> Result<()> {
        let profile = self.assist.as_ref().is_some_and(assist::Tuner::profiling);
        if profile { eprintln!("Straydog assist profile: restart reason={reason} mapped_before_after={mapped:?}"); }
        if let Some(tuner) = self.assist.as_mut() {
            if let Some(level) = tuner.restart() {
                if let Err(error) = self.group.set_assist_level(level) {
                    let failure = format!("Straydog assist: could not restore held level {level}: {error}");
                    self.recovery_failure = Some(failure.clone());
                    return Err(failure);
                }
                tuner.set(level);
            }
        }
        Ok(())
    }

    /// Put in force the assist level a round of [`crate::assist`] asks for and say what it
    /// found. CUDA invalidates a failed round and restores its held level; HIP tries the next best.
    pub(super) fn assist_apply(&mut self, mut next: Option<u32>) -> Result<()> {
        let profile = self.assist.as_ref().is_some_and(assist::Tuner::profiling);
        let routes = (profile && next.is_some()).then(|| self.route_totals());
        let Some(tuner) = self.assist.as_mut() else { return Ok(()) };
        if routes.is_some() { tuner.profile_state("window_routes", routes); }
        while let Some(level) = next.take() {
            match self.group.set_assist_level(level) {
                Ok(()) => tuner.set(level),
                Err(error) if tuner.restoring(level) => {
                    let failure = format!("Straydog assist: could not restore held level {level}: {error}");
                    self.recovery_failure = Some(failure.clone());
                    return Err(failure);
                }
                Err(error) => {
                    eprintln!("Straydog assist: level {level} cannot be set ({error}); it is left out");
                    next = tuner.cannot_set(level);
                }
            }
        }
        if let Some(outcome) = tuner.outcome().filter(assist::Outcome::worth_saying) {
            eprintln!("{}", if cfg!(feature = "cuda") { outcome.line_per_token() } else { outcome.line() });
        }
        Ok(())
    }

    /// A decode pass of one row took `seconds` over its layers: a window of a round, if one is under way.
    pub(super) fn assist_pass(&mut self, seconds: f64) -> Result<()> {
        // (STRAYDOG_PIPELINE: the assist level and the slots stay as they are, so that two runs are the same arithmetic)
        if self.frozen_now() {
            return Ok(());
        }
        // (a request whose passes the assist's round timed: decode rates of such a request are no other's, its drafts left out)
        if self.assist_probing() {
            self.metric_count("assist_round_passes", 1);
        }
        if self.assist_script.is_some() {
            self.assist_scripted(seconds);
            return Ok(());
        }
        if let Some(next) = self.assist.as_mut().map(|tuner| tuner.pass(seconds)) {
            self.assist_apply(next)?;
        }
        Ok(())
    }

    /// CUDA consumes each decode measurement only after its useful output is known and
    /// committed. A pass measured inside a round does not also tick the interval outside it,
    /// even if this feedback completes the round. HIP retains its existing pass/token calls.
    pub(super) fn assist_complete(&mut self, layers: Option<f64>, useful_tokens: u64) -> Result<()> {
        if let Some(seconds) = layers {
            if self.assist_probing() && useful_tokens > 0 {
                self.metric_count("assist_round_passes", 1);
                self.metric_count("assist_round_tokens", useful_tokens);
                if let Some(next) = self.assist.as_mut().map(|tuner| tuner.pass_tokens(seconds, useful_tokens)) {
                    self.assist_apply(next)?;
                }
            }
        } else {
            self.assist_tokens(useful_tokens);
        }
        Ok(())
    }

    /// A scripted pass ended: what it assisted, and the next level of the script.
    pub(super) fn assist_scripted(&mut self, seconds: f64) {
        let totals = self.route_totals();
        let Some(script) = self.assist_script.as_mut() else { return };
        script.trace.push((script.level, [0, 1, 2].map(|at| totals[at] - script.routed[at]), seconds));
        script.routed = totals;
        if let Some(level) = script.next.pop_front() {
            match self.group.set_assist_level(level) {
                Ok(()) => {
                    script.level = level;
                    if let Some(tuner) = self.assist.as_mut() {
                        tuner.set(level);
                    }
                }
                Err(error) => eprintln!("Straydog assist: the scripted level {level} cannot be set ({error})"),
            }
        }
    }

    /// Whether the tuner has the passes: not a model that verifies known rows, nor one whose levels a test scripts.
    pub(super) fn assist_tuning(&self) -> bool {
        self.forced_rows.is_none() && self.assist_script.is_none() && !self.frozen_now()
    }

    /// Whether a round is measuring, at the current draft width on CUDA.
    pub(super) fn assist_probing(&self) -> bool {
        self.assist_tuning() && self.assist.as_ref().is_some_and(assist::Tuner::probing)
    }

    pub(super) fn assist_force_single_row(&self) -> bool {
        self.assist_tuning() && self.assist.as_ref().is_some_and(assist::Tuner::force_single_row)
    }

    /// `count` decode tokens were generated.
    pub(super) fn assist_tokens(&mut self, count: u64) {
        if self.assist_tuning() {
            if let Some(tuner) = self.assist.as_mut() {
                tuner.tokens(count);
            }
        }
    }

    /// A request begins to decode.
    pub(super) fn assist_request(&mut self) {
        if self.assist_tuning() {
            let routes = self.assist.as_ref().is_some_and(assist::Tuner::profiling).then(|| self.route_totals());
            if let Some(tuner) = self.assist.as_mut() {
                tuner.request();
                tuner.profile_state("request", routes);
            }
        }
    }

    pub(super) fn update_rate(&mut self) {
        let forwards = self.last_metrics["decode_forward_tokens"].as_u64().unwrap_or(0) as f64;
        let seconds = self.last_metrics["decode_seconds"].as_f64().unwrap_or(0.0);
        self.last_metrics.insert("decode_tokens_per_second".into(), json!(forwards / seconds));
    }

    /// `held` (a constraint that only suppresses): the head gives every row's whole logits, even greedy, whatever the sampling
    /// would otherwise read of them on the GPU (its argmax, its top k), for the mask on the host: 1 MB a row. (IQ3_XXS at --vram 8.5 with
    /// the drafter on CUDA, each order once: 0.7 ms a token more at the card's sampling, 2.8%; 1.3 ms greedy, 5%.)
    #[allow(clippy::too_many_arguments)]
    /// `resume`: the request taken over from the pipelined loop where it stands (the token chosen and its pairs for the drafter, the tokens
    /// produced so far), and `stretch`: the produced count at which to hand it back at a pass's end, with its state, instead of ending it.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_speculative(&mut self, logits: &[f32], max_new: usize, sampling: &Sampling, rng: &mut Rng,
                            cancelled: &dyn Fn() -> bool, started: Instant, emit: &mut dyn FnMut(u32), mut held: Option<&mut Constraint>,
                            resume: Option<pipeline::Hand>, stretch: Option<usize>) -> Result<Option<pipeline::Hand>> {
        let mut local_ngrams: Option<Ngrams> = None;
        let mut local_policy: Option<Policy> = None;
        match self.generate_speculative_with_state(
            logits, max_new, sampling, rng, cancelled, started, emit, held.as_deref_mut(),
            resume, stretch, &mut local_ngrams, &mut local_policy, &|| false,
        )? {
            SpeculativeStep::Yield(hand) => Ok(Some(hand)),
            SpeculativeStep::Done => Ok(None),
            SpeculativeStep::NeedPagedPreempt(_) => Err(crate::paged_kv::PagedWriteError::Exhausted.to_string()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_speculative_with_state(&mut self, logits: &[f32], max_new: usize, sampling: &Sampling, rng: &mut Rng,
                            cancelled: &dyn Fn() -> bool, started: Instant, emit: &mut dyn FnMut(u32), mut held: Option<&mut Constraint>,
                            resume: Option<pipeline::Hand>, stretch: Option<usize>,
                            task_ngrams: &mut Option<Ngrams>, task_policy: &mut Option<Policy>,
                            should_yield_pass: &dyn Fn() -> bool) -> Result<SpeculativeStep> {
        let resumed = resume.is_some();
        let (mut generated, mut token, mut produced, mut mtp_hidden, mut mtp_tokens, mut mtp_position);
        if let Some(hand) = resume {
            (generated, token, produced) = (hand.generated, hand.token, hand.produced);
            (mtp_hidden, mtp_tokens, mtp_position) = (hand.mtp_hidden, hand.mtp_tokens, hand.mtp_position);
        } else {
            generated = Generated::new(VOCABULARY);
            token = constraint::pick(logits, sampling, &generated, rng, &mut held)?;
            if let Some(first) = self.forced_rows.as_ref().filter(|forced| forced.teacher).and_then(|forced| forced.tokens.first()) {
                token = *first;
            }
            generated.insert(token);
            if END_TOKENS.contains(&token) {
                return Ok(SpeculativeStep::Done);
            }
            self.last_metrics.insert("ttft_seconds".into(), json!(started.elapsed().as_secs_f64()));
            for (key, value) in [("generated_tokens", 1), ("speculative_passes", 0), ("drafted_tokens", 0), ("accepted_tokens", 0)] {
                self.last_metrics.insert(key.into(), json!(value));
            }
            emit(token);
            produced = 1usize;
            // The MTP layer pairs each hidden state with the token after it, at the hidden's position.
            mtp_hidden = self.final_hidden.clone().ok_or("Straydog has no hidden state to draft from")?;
            mtp_tokens = vec![token];
            mtp_position = self.history.len() as u64 - 1;
        }
        // A long match with the sequence so far is copied rather than drafted (an edit repeats its source): those drafts are
        // accepted nearly always, and the drafter's steps are saved. The MTP layer still takes the kept rows' pairs.
        let ngrams = task_ngrams.get_or_insert_with(|| {
            let mut ng = Ngrams::new();
            ng.extend(&self.history);
            ng
        });
        // (the copy's drafts are cut to what each pass may take by its copy_limit)
        let pass_rows = self.pass_rows();
        let policy = task_policy.get_or_insert_with(|| Policy::new(pass_rows));
        if let Some(chooser) = self.width.as_mut().filter(|_| !resumed) {
            chooser.begin_request();
        }
        if !resumed {
            self.dflash2_policy.begin_request();
        }
        let start_produced = if resumed { produced } else { 0 };
        while produced < max_new {
            if cancelled() {
                break;
            }
            if stretch.is_some_and(|stop| produced >= stop) || (produced > start_produced && should_yield_pass()) {
                // (handed back at a pass's end: the pairs the drafter has not caught up on go with it)
                return Ok(SpeculativeStep::Yield(pipeline::Hand { generated, token, produced, mtp_hidden, mtp_tokens, mtp_position }));
            }
            // Phase D: Pre-allocate / CoW all physical pages needed for this speculative pass
            // BEFORE mutating `ngrams` or launching any GPU kernel. On `PagedWriteError::Exhausted`,
            // pause cleanly with an untouched `Hand` so the worker preempts the youngest victim.
            if self.paged_kv.is_some() {
                let max_span = self
                    .drafts
                    .max(self.copy_drafts)
                    .max(self.speculative)
                    .min(max_new.saturating_sub(produced + 1));
                let needed_end = (self.history.len() + 1 + max_span).min(self.context);
                match self.ensure_paged_slot_writable(self.active_slot, self.history.len(), needed_end) {
                    Ok(()) => {}
                    Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                        return Ok(SpeculativeStep::NeedPagedPreempt(pipeline::Hand {
                            generated,
                            token,
                            produced,
                            mtp_hidden,
                            mtp_tokens,
                            mtp_position,
                        }));
                    }
                    Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => return Err(msg),
                }
            }
            let pass_started = Instant::now();
            let ple_wait_before = self.ple_wait;
            // The assist round holds the width chooser, while CUDA keeps the width already in force.
            let measuring = self.assist_probing();
            let force_single_row = self.assist_force_single_row();
            // How many drafts this pass offers: the width in force, or a stretch of a probe that keeps what the windows hold of the others
            // current. The passes of a verified known sequence and of an assist round are not the chooser's.
            let plan = match self.width.as_mut() {
                Some(chooser) if !measuring && self.forced_rows.is_none() => chooser.plan(),
                _ => width::Plan { drafts: self.drafts, probe: false },
            };
            // (a pass of a probe at a width not in force: the request's decode rate is not the width's in force)
            if plan.probe {
                self.metric_count("drafts_probe_passes", 1);
            }
            // (a reply held to alternatives drafts only where it may take any token: Constraint::takes_drafts)
            let open = held.as_deref().is_none_or(Constraint::takes_drafts);
            let limit = if force_single_row || !open { 0 } else { plan.drafts.min(self.speculative).min(max_new - produced - 1).min(self.context.saturating_sub(self.history.len() + 1)) };
            // The token's PLE rows read while the drafter runs; the drafts' while layer 0 does.
            let mut clock = Instant::now();
            self.prefetch_ple(&self.history, &[token])?;
            self.ple_wait += clock.elapsed().as_secs_f64();
            self.phase("PLE prefetch", &mut clock);
            ngrams.push(token);
            // (a partially resident model's copies take one draft or the most a pass takes by what they cost a token, unless the drafts
            // are held)
            let copy_most = match self.copy_width.as_ref() {
                Some(copies) if !self.drafts_held => copies.drafts(),
                _ => self.copy_drafts,
            };
            let copy_limit = if force_single_row || !open || plan.probe || self.pipeline.no_copy() { 0 } else { copy_most.min(max_new - produced - 1).min(self.context.saturating_sub(self.history.len() + 1)) };
            let (copy, matched) = ngrams.propose(copy_limit);
            let mut medium_copied = false;
            let qwen4_full = self.dflash2_active()
                && self.weights.shape.model == crate::bundle::QWEN4
                && !self.partial;
            let width = if self.dflash2_active() {
                if matched >= crate::drafts::QWEN_LONG_MATCH {
                    policy.width_qwen_dflash(matched, copy_limit, qwen4_full).min(copy.len())
                } else if qwen4_full
                    && matched >= crate::drafts::QWEN_MEDIUM_MATCH
                    && !policy.is_resting()
                    && self
                        .medium_copy_policy
                        .should_copy_qwen_medium(matched, self.dflash2_policy.dflash_ms_per_tok())
                {
                    let w = policy.width_qwen(matched, copy_limit).min(copy.len());
                    medium_copied = w > 0;
                    w
                } else {
                    0
                }
            } else if matched >= LONG_MATCH {
                policy.width(matched).min(copy.len())
            } else {
                0
            };
            // (a copied token the request refuses could only be rejected: no row is spent on it)
            let width = held.as_deref().map_or(width, |held| held.allowed_prefix(&copy[..width]));
            let copied = width > 0 && self.forced_rows.is_none();
            if !copied {
                medium_copied = false;
            }
            let suppression = held.as_deref().and_then(Constraint::suppression).cloned();
            let mut dflash2_draft_seconds = 0.0f64;
            let (drafts, proposed) = if let Some(forced) = self.forced_rows.as_ref() {
                let (pass, width) = (forced.passes.len(), forced.widths[forced.passes.len() % forced.widths.len()]);
                let most = (width - 1).min(max_new - produced - 1).min(self.context.saturating_sub(self.history.len() + 1));
                let mut drafts: Vec<u32> = forced.tokens.iter().skip(produced).take(most).copied().collect();
                if forced.reject > 0 && pass % forced.reject == 0 && !drafts.is_empty() {
                    let at = (pass / forced.reject) % drafts.len();
                    drafts[at] = (drafts[at] + 1) % VOCABULARY as u32;
                }
                self.ensure_kv((self.history.len() + most + 1).min(self.context))?;
                (drafts, Vec::new())
            } else if copied {
                if !self.dflash2_active() {
                    self.draft(&mtp_hidden, &mtp_tokens, mtp_position, 0, sampling, rng, suppression)?;
                }
                self.ensure_kv((self.history.len() + 1 + width).min(self.context))?;
                self.protect(self.history.len(), self.history.len() + 1 + width)?;
                (copy[..width].to_vec(), Vec::new())
            } else if self.dflash2_active() {
                if limit > 0 && (self.partial || self.dflash2_policy.should_draft()) {
                    let pos = self.history.len() as u64;
                    let draft_started = Instant::now();
                    let res = self.draft_dflash2(token, limit, sampling, rng, &generated, pos, suppression)?;
                    dflash2_draft_seconds = draft_started.elapsed().as_secs_f64();
                    res
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                self.draft(&mtp_hidden, &mtp_tokens, mtp_position, limit, sampling, rng, suppression)?
            };
            let pre_constraint_drafts = drafts.len();
            // (nor past where it stops taking them, nor a point draft it refuses; a drawn one it refuses is left to its masked row)
            let (drafts, proposed) = match held.as_deref().filter(|_| !copied && self.forced_rows.is_none()) {
                Some(held) => {
                    let taken = if proposed.is_empty() { held.allowed_prefix(&drafts) } else { held.open_prefix(&drafts) };
                    (drafts[..taken].to_vec(), proposed[..taken.min(proposed.len())].to_vec())
                }
                None => (drafts, proposed),
            };
            let constraint_truncated = drafts.len() < pre_constraint_drafts;
            let rows: Vec<u32> = std::iter::once(token).chain(drafts.iter().copied()).collect();
            let mut clock = Instant::now();
            self.prefetch_ple(&self.history, &rows)?;
            self.ple_wait += clock.elapsed().as_secs_f64();
            self.phase("PLE prefetch", &mut clock);
            if self.history.len() + rows.len() > self.context {
                return Err("Straydog prompt plus output exceeds the allocated context".into());
            }
            let position = self.history.len() as u64;
            let read_logits = self.forced_rows.as_ref().is_some_and(|forced| forced.read_logits);
            let top_p_req = || -> Option<(usize, f32)> {
                let k = sampling.target_read_top_p().filter(|_| !self.frozen_now())?;
                let inv = (1.0 / sampling.temperature) as f32;
                (inv > 0.0 && inv.is_finite()).then_some((k, inv))
            };
            let (top, inv_temp) = if read_logits {
                if held.is_some() || sampling.presence_penalty != 0.0 {
                    (0, None)
                } else if let Some(k) = sampling.target_read_top() {
                    (k, None)
                } else if let Some((k, inv)) = top_p_req() {
                    (k, Some(inv))
                } else {
                    (0, None)
                }
            } else if let Some(held) = held.as_deref() {
                if held.takes_drafts() { (sampling.constrained_read_top().unwrap_or(0), None) } else { (0, None) }
            } else if let Some(k) = sampling.target_read_top() {
                (k, None)
            } else if let Some((k, inv)) = top_p_req() {
                (k, Some(inv))
            } else {
                (0, None)
            };
            let (first, embeddings, hidden, targets, mut scores, assist_layers) = self.verify(&rows, sampling.needs_logits() || held.is_some() || read_logits, top, inv_temp)?;
            let mut clock = Instant::now();
            let held_top = held.is_some() && matches!(scores.as_ref(), Some(Scores::Top(_)));
            let top_p_z = !held_top && matches!(scores.as_ref(), Some(Scores::TopZ { .. }));
            let penalty_top = !held_top
                && !top_p_z
                && (sampling.presence_penalty != 0.0 || (self.frozen_now() && proposed.is_empty()))
                && matches!(scores.as_ref(), Some(Scores::Top(_)));
            let certified = if let Some(Scores::Top(top)) = scores.as_ref().filter(|_| held_top) {
                held.as_deref_mut().and_then(|held| held.try_accept_top(&drafts, &proposed, top, VOCABULARY, sampling, &mut generated, rng))
            } else if let Some(Scores::TopZ { rows: top_rows, totals }) = scores.as_ref().filter(|_| top_p_z) {
                if !drafts.is_empty() && proposed.len() == drafts.len() {
                    proposed
                        .iter()
                        .map(|p| sampling::sparse_proposal(p, sampling))
                        .collect::<Option<Vec<_>>>()
                        .and_then(|sparse| {
                            sampling::try_accept_top_p_sparse(&drafts, &sparse, top_rows, totals, VOCABULARY, sampling, &mut generated, rng)
                        })
                } else {
                    sampling::try_accept_top_p(&drafts, top_rows, totals, VOCABULARY, sampling, &mut generated, rng)
                }
            } else if let Some(Scores::Top(top)) = scores.as_ref().filter(|_| penalty_top) {
                let keyed = self.frozen_now() && proposed.is_empty();
                self.try_penalty_top(&drafts, &proposed, top, sampling, &mut generated, rng, position, keyed)
            } else { None };
            if (held_top || top_p_z || penalty_top) && certified.is_none() {
                self.phase("accept", &mut clock);
                scores = Some(self.verified_full_scores(&hidden)?);
                self.phase("verify: head", &mut clock);
            }
            let (accepted, following) = match certified {
                Some(accepted) => accepted,
                None => match (held.as_deref_mut(), scores.as_mut()) {
                    (Some(held), Some(Scores::Logits(logits))) => held.accept_rows(&drafts, &proposed, logits, VOCABULARY, sampling, &mut generated, rng)?,
                    // (STRAYDOG_PIPELINE: the tokens are the target's draws keyed by position, the scheme the pipelined passes use too)
                    (None, Some(Scores::Logits(logits))) if self.frozen_now() && proposed.is_empty() => {
                        let seed = self.sample_seed;
                        sampling::accept_keyed(&drafts, logits, VOCABULARY, sampling, &mut generated, &|index| Rng::keyed(seed, position + index as u64))
                    }
                    _ => Self::accept(&drafts, &proposed, &targets, scores.as_ref(), sampling, &mut generated, rng),
                },
            };
            // (a known text fed whatever the model chooses: every draft is kept, and the next token is the text's)
            let (accepted, following) = match self.forced_rows.as_ref().filter(|forced| forced.teacher) {
                Some(forced) => (drafts.len(), forced.tokens.get(produced + drafts.len()).copied().unwrap_or(following)),
                None => (accepted, following),
            };
            self.phase("accept", &mut clock);
            if self.pipeline.pass_log() {
                eprintln!("Straydog pass: position {position} rows {rows:?} accepted {accepted} following {following}");
            }
            generated.insert(following);
            if copied && !medium_copied {
                policy.record(drafts.len(), accepted);
            }
            ngrams.extend(&drafts[..accepted]);
            let mut emitted: Vec<u32> = drafts[..accepted].iter().copied().chain([following]).collect();
            let mut kept = accepted + 1;
            if let Some(index) = emitted.iter().position(|value| END_TOKENS.contains(value)) {
                kept = kept.min(index + 1);
                emitted.truncate(index);
            }
            self.commit(&rows, kept, &first, &embeddings)?;
            let width = self.weights.shape.hc_width();
            if let Some(forced) = self.forced_rows.as_mut() {
                let bytes = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|value| value.to_le_bytes()).collect() };
                sha2::Digest::update(&mut forced.digest, bytes(&hidden[..kept * width]));
                if let Some(Scores::Logits(logits)) = scores.as_ref() {
                    sha2::Digest::update(&mut forced.logits_digest, bytes(&logits[..kept * VOCABULARY]));
                    if forced.keep_logits {
                        forced.kept_logits.extend_from_slice(&logits[..kept * VOCABULARY]);
                    }
                }
                forced.rejected += usize::from(accepted < drafts.len());
                forced.passes.push((rows.len(), 1e3 * pass_started.elapsed().as_secs_f64()));
            }
            self.final_hidden = Some(hidden[(kept - 1) * self.weights.shape.hc_width()..kept * self.weights.shape.hc_width()].to_vec());
            if self.forced_rows.is_none() {
                self.mark_reply()?;
            }
            let assist_measured = assist_layers.is_some();
            if assist_measured {
                self.assist_complete(assist_layers, emitted.len() as u64)?;
            }
            self.metric_count("speculative_passes", 1);
            self.metric_count("drafted_tokens", drafts.len() as u64);
            self.metric_count("accepted_tokens", accepted as u64);
            self.metric_add("decode_seconds", pass_started.elapsed().as_secs_f64());
            let seconds = pass_started.elapsed().as_secs_f64();
            let pass_ple_wait = (self.ple_wait - ple_wait_before).max(0.0);
            if medium_copied && self.forced_rows.is_none() {
                self.medium_copy_policy
                    .record_medium_copy_pass(accepted, (seconds - pass_ple_wait).max(0.0) * 1e3);
            }
            let seconds = self.pass_clock.as_ref().map_or(seconds, |clock| clock(rows.len()));
            if let Some(mean) = self.pass_seconds.get_mut(rows.len().wrapping_sub(1)) {
                // (a pass that waited for the drive says nothing of a row's cost)
                *mean = if *mean > 0.0 { *mean + (seconds.min(3.0 * *mean) - *mean) / 16.0 } else { seconds };
            }
            self.passes_with_draft = if rows.len() == 1 { 0 } else { self.passes_with_draft + 1 };
            // What the pass cost and kept goes to the windows the drafts are chosen by; the end of a probe may change them.
            if !measuring && !copied && open && self.forced_rows.is_none() {
                if !constraint_truncated {
                    self.dflash2_record(drafts.len(), accepted, seconds, dflash2_draft_seconds, pass_ple_wait);
                }
                let outcome = self.width.as_mut().and_then(|chooser| chooser.record(plan, limit, rows.len(), accepted, seconds));
                if let Some(outcome) = outcome {
                    if outcome.worth_saying() {
                        eprintln!("{}", outcome.line());
                    }
                    if outcome.chosen != self.drafts {
                        self.drafts = outcome.chosen;
                        self.copy_drafts = outcome.chosen;
                    }
                }
            }
            // (and what a whole copy cost a token goes to the copies' own windows)
            if copied && !medium_copied && !self.drafts_held && self.forced_rows.is_none() {
                if let Some(line) = self.copy_width.as_mut().and_then(|copies| copies.record(copy_most, drafts.len(), accepted, seconds)) {
                    eprintln!("{line}");
                }
            }
            if !assist_measured {
                self.assist_complete(None, emitted.len() as u64)?;
            }
            if let Some(count) = self.pass_counts.get_mut(rows.len().wrapping_sub(1)) {
                *count += 1;
            }
            let hybrid = if self.partial && self.profile.as_ref().is_some_and(|profile| profile.every) {
                let info = self.group.info().unwrap_or_default();
                Some((info["wait_ns"].as_u64().unwrap_or(0) as f64 / 1e9, info["cpu_ns"].as_u64().unwrap_or(0) as f64 / 1e9))
            } else {
                None
            };
            if let Some(profile) = self.profile.as_mut() {
                if let Some((wait, cpu)) = hybrid {
                    let (last_wait, last_cpu) = std::mem::replace(&mut profile.hybrid, (wait, cpu));
                    if last_wait > 0.0 {
                        profile.pass.insert("export wait", wait - last_wait);
                        profile.pass.insert("CPU", cpu - last_cpu);
                    }
                }
                profile.end_pass(rows.len(), seconds);
            }
            for value in &emitted {
                produced += 1;
                self.metric_count("generated_tokens", 1);
                self.metric_count("decode_forward_tokens", 1);
                self.update_rate();
                emit(*value);
            }
            // The kept rows' pairs, for the next pass to catch up on (but an end token's row:
            // the next prompt pairs it, from the row before its own).
            let ended = emitted.len() < accepted + 1;
            token = following;
            mtp_hidden = hidden[..emitted.len().min(kept) * self.weights.shape.hc_width()].to_vec();
            mtp_tokens = emitted;
            mtp_position = position;
            if ended {
                break;
            }
        }
        // The pairs no pass caught up on, now: else the MTP layer's rows from the last pass up
        // to the sequence's last would keep what was there before (another sequence's, or a
        // draft's), which every later draft attends to. (The draft does nothing more at 0.)
        if !self.dflash2_active() && !mtp_tokens.is_empty() && self.forced_rows.is_none() {
            self.draft(&mtp_hidden, &mtp_tokens, mtp_position, 0, sampling, rng, None)?;
        }
        Ok(SpeculativeStep::Done)
    }

    /// Generate without truncation or hidden retry, resuming from the longest prefix already
    /// held. `turn`: the prompt ends with a user message rather than a tool result;
    /// `checkpoint` false marks a one-off request whose reply no later request continues.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64,
                    cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize), turn: bool, checkpoint: bool,
                    emit: &mut dyn FnMut(u32)) -> Result<()> {
        self.generate_constrained(tokens, max_new, sampling, seed, cancelled, progress, turn, checkpoint, emit, None)
    }

    /// [`Model::generate`] with the reply held to `constraint` ([`crate::constraint`]): every token
    /// chosen against it, so without MTP drafts, unless it only suppresses.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_constrained(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64,
                                cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize), turn: bool,
                                checkpoint: bool, emit: &mut dyn FnMut(u32), constraint: Option<&mut Constraint>)
                                -> Result<()> {
        if let Some(failure) = &self.recovery_failure { return Err(failure.clone()); }
        if let Some(profile) = self.profile.as_mut() {
            *profile = Profile::new(profile.every);
        }
        self.ple_counts = self.weights.row_counts(PLE_TABLE).unwrap_or_default();
        self.ple_wait = 0.0;
        if self.partial {
            self.hybrid_counts = self.group.info().unwrap_or_default();
            self.pass_counts = [0; PARTIAL_ROWS];
            self.memory_before = crate::host::memory_note();
            self.fault_reads_before = crate::host::fault_reads();
            self.fault_reads_prompt_end = None;
            self.read_aheads_before = self.cpu_read_aheads();
            self.cpu_phases_before = self.cpu_phase_ns();
        }
        let result = self.generate_request(tokens, max_new, sampling, seed, cancelled, progress, turn, checkpoint, emit, constraint);
        self.report_profile();
        if result.is_ok() && self.partial {
            self.report_state_digest();
        }
        if result.as_ref().is_err_and(|error| error.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED)) {
            self.recover_hybrid_wait()?;
        }
        result
    }

    /// The weights for a change (the drafter dropped, a table's row cache, the load): where nothing else holds them, which is everywhere but
    /// while a pipelined request runs (its relay thread holds a counted reference to read the embeddings).
    pub(super) fn weights_mut(&mut self) -> &mut Weights {
        std::sync::Arc::get_mut(&mut self.weights).expect("the weights are shared only while a pipelined request runs")
    }

    /// The read-aheads taken and left, and the phase times, of the CPU engines: the second device's engine (pipelined verification) adds its own.
    pub(super) fn cpu_read_aheads(&self) -> (u64, u64) {
        [self.cpu.as_ref(), self.cpu_second.as_ref()].into_iter().flatten().map(CpuExperts::read_aheads).fold((0, 0), |sum, own| (sum.0 + own.0, sum.1 + own.1))
    }

    pub(super) fn cpu_phase_ns(&self) -> [u64; 3] {
        [self.cpu.as_ref(), self.cpu_second.as_ref()].into_iter().flatten().map(CpuExperts::phase_ns)
            .fold([0; 3], |sum, own| [sum[0] + own[0], sum[1] + own[1], sum[2] + own[2]])
    }

    /// Update automatic 2-row verification interleaving from accurate per-request step deltas
    /// (skipped when `STRAYDOG_INTERLEAVE` is explicitly configured or fewer than 64 tokens were generated).
    fn maybe_update_interleave(&mut self, generated: f64, cpu_ns: u64, layer_ns: u64, gpu_experts_ns: u64) {
        if generated < 64.0 || std::env::var_os("STRAYDOG_INTERLEAVE").is_some() {
            return;
        }
        let cpu = cpu_ns as f64 / 1e6 / generated;
        let layer = layer_ns as f64 / 1e6 / generated;
        let experts = gpu_experts_ns as f64 / 1e6 / generated;
        let was = self.interleave.on;
        let wanted = self.interleave.observe(cpu, layer, experts);
        if wanted != was {
            if self.group.set_interleave(wanted).is_err() {
                self.interleave.on = was;
            } else {
                eprintln!(
                    "Straydog interleaved 2-row verifications: {} (ms a token: CPU experts {cpu:.1}, the GPU's layer work {layer:.1} and experts {experts:.1})",
                    if wanted { "on" } else { "off" }
                );
            }
        }
    }

    /// Record pure profile metrics (`ple_rows`, `partial_detail`, `decode_profile`, `decode_pass_rows`)
    /// into `self.last_metrics` with zero side effects on engine execution mode.
    fn record_profile_metrics(
        &mut self,
        ple: (u64, u64, u64),
        ple_wait: f64,
        profile: Option<&Profile>,
        partial: Option<&TaskPartialAcc>,
    ) {
        self.last_metrics.insert(
            "ple_rows".into(),
            json!({"used": ple.0, "read": ple.1, "blocks": ple.2, "wait_seconds": ple_wait}),
        );
        let generated = self.last_metrics.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0).max(1) as f64;
        let info = if self.partial { Some(self.group.info().unwrap_or_default()) } else { None };
        if let (Some(acc), Some(info)) = (partial.filter(|_| self.partial), info.as_ref()) {
            let memory = crate::host::memory_note();
            let faults = memory.zip(acc.memory_before).map_or(0, |(now, before)| now.2.saturating_sub(before.2));
            let read_back = crate::host::fault_reads().zip(acc.fault_reads_before).map(|(now, before)| now.since(before));
            let reply_read_back = crate::host::fault_reads().zip(acc.fault_reads_prompt_end).map(|(now, before)| now.since(before).0);
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            let kv_bytes = attention_layers(self.weights.drafter, self.weights.shape) * self.kv_capacity as u64 * kv_position_bytes();
            let cpu_phases: Vec<f64> = (0..3).map(|i| acc.cpu_phases_ns[i] as f64 / 1e6 / generated).collect();
            let steps = profile.map(|p| decode_steps(&p.phases, generated)).unwrap_or_default();
            let slot_counts = self.group.slots().ok();
            self.last_metrics.insert("partial_detail".into(), json!({
                "steps_ms": steps,
                "wait_ms": acc.wait_ns as f64 / 1e6 / generated,
                "cpu_ms": acc.cpu_ns as f64 / 1e6 / generated,
                "cpu_phases_ms": cpu_phases,
                "layer_ms": acc.layer_ns as f64 / 1e6 / generated,
                "gpu_experts_ms": acc.gpu_experts_ns as f64 / 1e6 / generated,
                "gpu_routes": acc.gpu_experts as f64 / generated,
                "cpu_routes": acc.cpu_experts as f64 / generated,
                "assisted_routes": acc.assisted_experts as f64 / generated,
                "swaps": acc.swapped_experts as f64 / generated,
                "assist": self.assist.as_ref().map(assist::Tuner::level),
                "locked_layers": self.locked_layers.len(),
                "slots": info["cached_experts"],
                "slot_capacity": slot_counts.map(|(capacity, _)| capacity),
                "slots_held": slot_counts.map(|(_, held)| held),
                "streamed": acc.streamed_experts as f64,
                "prompt_cpu_routes": acc.prompt_cpu_routes as f64,
                "passes": acc.pass_counts,
                "pass_ms": self.pass_seconds.map(|seconds| 1e3 * seconds),
                "drafts": (self.speculative > 0).then_some(self.drafts),
                "resident_gib": memory.map(|note| note.0 as f64 / (1u64 << 30) as f64),
                "available_gib": memory.map(|note| note.1 as f64 / (1u64 << 30) as f64),
                "page_faults": faults,
                "fault_read_pages": read_back.map(|(pages, _)| pages),
                "fault_reads_system": read_back.map(|(_, system)| system),
                "fault_read_pages_reply": reply_read_back,
                "working_set_limit_gib": crate::host::working_set_limit_now().map(gib),
                "kv_positions": self.kv_capacity,
                "kv_gib": gib(kv_bytes),
                "kv_host": self.host_kv,
                "read_aheads": [acc.read_aheads.0, acc.read_aheads.1],
                "graphs": info["devices"][0]["cached_graphs"],
                "replays": acc.graph_replays,
            }));
        }
        let Some(profile) = profile.filter(|p| p.every) else { return };
        let mut phases: Map<String, Value> = profile.phases.iter().map(|(name, seconds)| ((*name).to_string(), json!(1e3 * seconds / generated))).collect();
        if let (Some(acc), Some(info)) = (partial.filter(|_| self.partial), info.as_ref()) {
            for (name, count) in [
                ("GPU routes", acc.gpu_experts),
                ("CPU routes", acc.cpu_experts),
                ("assisted routes", acc.assisted_experts),
                ("swaps", acc.swapped_experts),
            ] {
                phases.insert(format!("hybrid: {name} (count)"), json!(count as f64 / generated));
            }
            phases.insert("hybrid: slots (count)".into(), info["cached_experts"].clone());
            phases.insert("of step: layers: export wait".into(), json!(acc.wait_ns as f64 / 1e6 / generated));
            phases.insert("of step: layers: CPU".into(), json!(acc.cpu_ns as f64 / 1e6 / generated));
        }
        let rows: Map<String, Value> = profile.rows.iter().enumerate().filter(|(_, (passes, _, _))| *passes > 0)
            .map(|(rows, (passes, seconds, phases))| {
                let phases: Map<String, Value> = phases.iter().map(|(name, spent)| ((*name).to_string(), json!(1e3 * spent / *passes as f64))).collect();
                (rows.to_string(), json!({"passes": passes, "ms": 1e3 * seconds / *passes as f64, "phases": phases}))
            })
            .collect();
        self.last_metrics.insert("decode_profile".into(), Value::Object(phases));
        self.last_metrics.insert("decode_pass_rows".into(), Value::Object(rows));
    }

    /// The request's PLE row counts and wait, and a partially resident model's decode step (milliseconds a generated token, its
    /// layers, head and PLE work apart), and with DS41_PROFILE all its decode phases and its passes by rows, into the metrics.
    pub(super) fn report_profile(&mut self) {
        let ple = self.weights.row_counts(PLE_TABLE).map_or((0, 0, 0), |now| {
            (
                now.0.saturating_sub(self.ple_counts.0),
                now.1.saturating_sub(self.ple_counts.1),
                now.2.saturating_sub(self.ple_counts.2),
            )
        });
        let generated = self.last_metrics.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0).max(1) as f64;
        let partial = if self.partial {
            let info = self.group.info().unwrap_or_default();
            let mut acc = TaskPartialAcc {
                pass_counts: self.pass_counts,
                memory_before: self.memory_before,
                fault_reads_before: self.fault_reads_before,
                fault_reads_prompt_end: self.fault_reads_prompt_end,
                ..Default::default()
            };
            acc.accumulate_info(&self.hybrid_counts, &info);
            let phases = self.cpu_phase_ns();
            for i in 0..3 {
                acc.cpu_phases_ns[i] = phases[i].saturating_sub(self.cpu_phases_before[i]);
            }
            let ra = self.cpu_read_aheads();
            acc.read_aheads = (
                ra.0.saturating_sub(self.read_aheads_before.0),
                ra.1.saturating_sub(self.read_aheads_before.1),
            );
            self.maybe_update_interleave(generated, acc.cpu_ns, acc.layer_ns, acc.gpu_experts_ns);
            Some(acc)
        } else {
            None
        };
        let profile = self.profile.take();
        self.record_profile_metrics(ple, self.ple_wait, profile.as_ref(), partial.as_ref());
        self.profile = profile;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_request(&mut self, tokens: &[u32], max_new: usize, sampling: &Sampling, seed: u64,
                        cancelled: &dyn Fn() -> bool, progress: &mut dyn FnMut(usize, usize), turn: bool,
                        checkpoint: bool, emit: &mut dyn FnMut(u32), mut constraint: Option<&mut Constraint>)
                        -> Result<()> {
        let started = Instant::now();
        self.last_metrics = Map::new();
        self.recoverable = (0, Vec::new());
        if tokens.is_empty() || max_new == 0 || max_new > self.context || tokens.len() + max_new > self.context {
            return Err("Straydog prompt plus output exceeds the allocated context".into());
        }
        sampling.check()?;
        self.weights.check_unchanged()?;
        if let Some(failure) = &self.layer_prefill_restore_failure { return Err(failure.clone()); }
        // (banks locked behind "ready" that did not match the file's tree: nothing more is served from these bytes)
        if let Some(failure) = &self.bank_failure {
            return Err(failure.clone());
        }
        self.group.ensure_slots()?;
        let parking = Instant::now();
        // (how far the prompt agrees with what is held, parked or checkpointed: where a client changed it, for the request's line)
        let agreed = [&self.history[..]].into_iter().chain(self.parked.iter().map(|parked| &parked.tokens[..]))
            .chain(self.checkpoints.values().map(|checkpoint| &checkpoint.tokens[..]))
            .map(|held| shared(held, &tokens[..tokens.len() - 1])).max().unwrap_or(0);
        let parked = self.park_or_restore(tokens)?;
        let park_seconds = parking.elapsed().as_secs_f64();
        let (reused, resumed) = self.resume(tokens)?;
        self.recoverable = (reused, self.checkpoints.values()
            .filter(|checkpoint| checkpoint.tokens.len() <= reused && checkpoint.tokens[..] == tokens[..checkpoint.tokens.len()])
            .map(|checkpoint| checkpoint.slot).collect());
        // The PLE rows of the first two batches are asked for as soon as the new tokens are known: their reads run behind what comes
        // before the first layer (the parked positions' copies, a K/V growth), where the first batch waited for them after it.
        if reused < tokens.len() {
            self.prefetch_ple(&tokens[..reused], &tokens[reused..(reused + 2 * 4096).min(tokens.len())])?;
        }
        // (the sequence a start was handed, and this prompt began with)
        let resumed = match parked {
            Some(origin @ ("prefix" | "kept")) => origin,
            _ => resumed,
        };
        self.last_metrics = json!({
            "cached_tokens": reused, "resumed_from": resumed, "agreed_tokens": agreed.max(reused), "prefill_tokens": tokens.len() - reused,
            "parked": parked, "park_seconds": park_seconds, "park_copied_positions": 0,
            "decode_forward_tokens": 0, "decode_seconds": 0.0, "decode_tokens_per_second": null,
            "generated_tokens": 0, "ttft_seconds": null,
        })
        .as_object()
        .unwrap()
        .clone();
        if sampling.presence_penalty != 0.0 && sampling.target_read_top().is_some() {
            self.metric_count("penalty_top_passes", 0);
            self.metric_count("penalty_top_fallback_passes", 0);
        }
        // The parked sequence's positions this request may write, copied out before anything
        // runs: from where it resumes (the MTP layer's pair before that) to its last possible
        // output (the rows of a verification later rejected among them).
        self.protect(reused.saturating_sub(usize::from(self.mtp_active())), tokens.len() + max_new - 1)?;
        if let Some(parked) = &self.parked {
            let borrowed = parked.covered.map_or(0, |(_, high)| parked.tokens.len() - high);
            self.last_metrics.insert("park_borrowed_positions".into(), json!(borrowed));
        }
        let prefill_started = Instant::now();
        let plan = self.checkpoint_plan(tokens, reused, agreed, turn, checkpoint);
        let pipelined = self.pipelined_prefill(tokens.len() - reused)?;
        if pipelined {
            self.group.prefill_defer(true)?;
            self.deferred = true;
            self.mtp_kept = 0;
        }
        let prefilled = self.prefill(tokens, reused, &plan, cancelled, progress);
        if pipelined {
            // A prompt stopped between batches: its last batch's last row, which only the MTP layer's device kept, is the held
            // sequence's final hidden state, and the next request's first MTP pair starts from it (taken before the batch flags go).
            let kept = if matches!(prefilled, Ok(None)) { self.kept_hidden() } else { Ok(None) };
            self.deferred = false;
            self.mtp_kept = 0;
            let settled = self.group.prefill_settle();
            if prefilled.is_ok() {
                settled?;
            }
            if let Some(row) = kept? {
                self.final_hidden = Some(row);
            }
        }
        let Some(output) = prefilled? else { return Ok(()) };
        // (a root this prompt made: the tokens it holds, and a digest that names it)
        // (the last of the plan's: a stem saved before it is a root too, and not the system prompt's own)
        if let Some((root, _)) = plan.iter().rev().find(|(_, kinds)| kinds.contains(&"root")) {
            self.last_metrics.insert("root_checkpoint".into(), json!(root));
            self.last_metrics.insert("root_digest".into(), json!(crate::prefix::tokens_digest(&tokens[..*root])));
        }
        let elapsed = prefill_started.elapsed().as_secs_f64();
        self.last_metrics.insert("prefill_seconds".into(), json!(elapsed));
        self.last_metrics.insert("prefill_tokens_per_second".into(), json!((tokens.len() - reused) as f64 / elapsed));
        if self.partial {
            // (the drive's reads for faults so far: the reply's are counted from here, apart from the prompt's)
            self.fault_reads_prompt_end = crate::host::fault_reads();
            // Re-pick cached experts from this prompt's routing before decoding.
            let rebalance = Instant::now();
            if std::mem::take(&mut self.slots_refill_ahead) {
                // (a long prefill lent part or all of the pool: refill every vacant slot without mass upfront eviction of kept residents)
                self.group.refresh_ahead_refill(REFRESH_AHEAD_REFILL_EVICTIONS)?;
            } else if tokens.len() - reused <= REFRESH_AHEAD_PROMPT {
                // (a short prompt's swaps land while the reply begins: fill any vacant slots and cap upfront evictions so the cache
                // stays warm and decode's 4-token refresh can follow the reply's routing immediately)
                self.group.refresh_ahead_refill(REFRESH_AHEAD_SHORT_SWAPS)?;
            } else {
                self.group.rebalance(0)?;
            }
            self.last_metrics.insert("rebalance_seconds".into(), json!(rebalance.elapsed().as_secs_f64()));
        }
        // (the last batch's delta was of where it began: the reply is past all of its images)
        self.set_rope_delta(self.history.len())?;
        let mut rng = Rng::new(seed);
        self.sample_seed = seed;
        let Some(mut logits) = output else { return Ok(()) };
        self.assist_request();
        let applies = self.mtp_active() && self.pipeline_applies(sampling, constraint.as_deref());
        // The reply is marked as it grows, where a later request may continue it. (Not a pipelined one: its passes overlap, and
        // the state between two of them is not the sequence's.)
        self.mark_at = if checkpoint && self.reply_marks && !applies { self.history.len() + MARK_EVERY } else { usize::MAX };
        self.pipeline_live_for(applies)?;
        // (a constrained reply too: its passes draft where it may take any token, Constraint::takes_drafts. It took none before, and
        // Dogmind asks for a call, tool_choice required, right after it stops a reasoning that writes out a program: the request
        // that writes it)
        if self.speculative > 0 {
            // (greedy requests of a partially resident model on two GPUs, STRAYDOG_PIPELINE=1: the first GPU runs the next pass's
            // layers while the second finishes this one's; any other takes the ordinary loop)
            if applies {
                return self.generate_pipelined(&logits, max_new, sampling, &mut rng, cancelled, started, emit);
            }
            return self.generate_speculative(&logits, max_new, sampling, &mut rng, cancelled, started, emit, constraint, None, None).map(|_| ());
        }
        let mut generated = Generated::new(VOCABULARY);
        // CUDA credits the previous forward only after its next token is emitted.
        // Some(None) is an outside-round token; None is the initial prefill token.
        let mut pending_assist: Option<Option<f64>> = None;
        let can_chain = self.group.chains_verification()
            && ((self.group.backends.len() == 1 && !self.group.parts())
                || (!self.partial && self.group.parts()))
            && !self.dflash2_active()
            && !self.mtp_active()
            && self.images.is_empty()
            && self.capture_back == 0
            && constraint.is_none();
        let mut next_token: Option<u32> = None;
        for index in 0..max_new {
            if cancelled() {
                return Ok(());
            }
            let token = match next_token.take() {
                Some(token) => token,
                None => constraint::pick(&logits, sampling, &generated, &mut rng, &mut constraint)?,
            };
            generated.insert(token);
            if END_TOKENS.contains(&token) {
                return Ok(());
            }
            if self.last_metrics["ttft_seconds"].is_null() {
                self.last_metrics.insert("ttft_seconds".into(), json!(started.elapsed().as_secs_f64()));
            }
            self.metric_count("generated_tokens", 1);
            emit(token);
            if cfg!(feature = "cuda") {
                if let Some(layers) = pending_assist.take() {
                    let applying = Instant::now();
                    let applied = self.assist_complete(layers, 1);
                    // The setter moved past forward's timer; keep its full wall cost in
                    // the request's decode time even when restoration returns an error.
                    let seconds = applying.elapsed().as_secs_f64();
                    self.metric_add("decode_seconds", seconds);
                    if let Some(profile) = self.profile.as_mut() {
                        profile.rows[1].1 += seconds;
                    }
                    self.update_rate();
                    applied?;
                }
            }
            if index + 1 < max_new {
                let decode_started = Instant::now();
                let assist_layers = if can_chain {
                    let (picked, assist_layers) = self.decode_step_chained(token, sampling, &mut generated, &mut rng)?;
                    next_token = Some(picked);
                    assist_layers
                } else {
                    let (next, assist_layers) = self.forward(&[token], true)?;
                    let next = next.ok_or("Straydog decode step returned no logits")?;
                    self.logits_spare = std::mem::replace(&mut logits, next);
                    assist_layers
                };
                if cfg!(feature = "cuda") {
                    pending_assist = Some(assist_layers);
                }
                let seconds = decode_started.elapsed().as_secs_f64();
                self.metric_add("decode_seconds", seconds);
                if let Some(profile) = self.profile.as_mut() {
                    profile.rows[1].1 += seconds;
                }
                // (for the request's line: a pass without drafts is a lone row)
                self.pass_counts[0] += 1;
                self.pass_seconds[0] = if self.pass_seconds[0] > 0.0 { self.pass_seconds[0] + (seconds.min(3.0 * self.pass_seconds[0]) - self.pass_seconds[0]) / 16.0 } else { seconds };
                self.metric_count("decode_forward_tokens", 1);
                if !cfg!(feature = "cuda") {
                    self.assist_complete(None, 1)?;
                }
                self.update_rate();
                self.mark_reply()?;
            }
        }
        Ok(())
    }

    /// Plain single-token decode chained on one device (or TP=2 resident parts):
    /// layer 0 -> PLE -> layers 1..N -> output_head_chained, avoiding host round-trips
    /// and full-vocabulary logit download when argmax, top-k, or top-p+Z suffices.
    fn decode_step_chained(&mut self, token: u32, sampling: &Sampling, generated: &mut Generated,
                           rng: &mut Rng) -> Result<(u32, Option<f64>)> {
        let mut assist_layers = None;
        crate::progress::touch();
        let start = self.history.len();
        if start + 1 > self.context || token as usize >= VOCABULARY {
            return Err("Straydog token or context is out of range".into());
        }
        self.set_rope(start, 1)?;
        self.ensure_kv((start + 1).min(self.context))?;
        self.protect(start, start + 1)?;
        let position = start as u64;
        let record_logits = self.logits_digests.is_some() || self.logits_capture.is_some();
        let (top, inv_temp) = if record_logits {
            (0, None)
        } else if let Some(k) = sampling.target_read_top() {
            (k, None)
        } else if let Some(k) = sampling.target_read_top_p() {
            let inv = (1.0 / sampling.temperature) as f32;
            if inv > 0.0 && inv.is_finite() {
                (k, Some(inv))
            } else {
                (0, None)
            }
        } else {
            (0, None)
        };
        let mut clock = Instant::now();
        let (targets, scores, hidden) = if self.group.parts() {
            let (first, embeddings, hidden, targets, scores, _) =
                self.verify(&[token], sampling.needs_logits() || record_logits, top, inv_temp)?;
            self.commit(&[token], 1, &first, &embeddings)?;
            (targets, scores, hidden)
        } else {
            self.prefetch_ple(&self.history, &[token])?;
            let token_rows = self.rows_at(start, &[token])?;
            self.group.decode_span_queue(0, 1, Some(&tile(&token_rows, self.weights.shape)), position)?;
            self.phase("step: first layer", &mut clock);
            let embeddings = self.ple_embeddings(&[token])?;
            self.phase("step: PLE rows wait", &mut clock);
            self.with_operands(Model::ple_operands, |group, operands| {
                group.ple_decode_queue("blk.1.", &embeddings, operands)
            })?;
            self.phase("step: PLE layer", &mut clock);
            let layers = Instant::now();
            for (index, (begin, end)) in self.group.decoder_spans(1).into_iter().enumerate() {
                self.group.decode_span_queue(begin, end, None, position)?;
                self.phase(["step: layers (first device)", "step: layers (second device)"][index.min(1)], &mut clock);
            }
            let seconds = layers.elapsed().as_secs_f64();
            if !cfg!(feature = "cuda") || self.assist_script.is_some() {
                self.assist_pass(seconds)?;
            } else if self.assist_probing() {
                assist_layers = Some(seconds);
            }
            self.history.push(token);
            self.draft_note(&[token]);
            let last = self.weights.shape.layers - 1;
            let ((targets, scores, _), hidden) = self.with_operands(Model::head_operands, |group, operands| {
                group.output_head_chained(operands, last, 1, sampling.needs_logits() || record_logits, top, false, inv_temp)
            })?;
            self.phase("step: head", &mut clock);
            (targets, scores, hidden)
        };
        if let Some(profile) = self.profile.as_mut() {
            profile.end_pass(1, 0.0);
        }
        if record_logits {
            if let Some(Scores::Logits(full_logits)) = scores.as_ref() {
                if let Some(digests) = self.logits_digests.as_mut() {
                    let bytes: Vec<u8> = full_logits.iter().flat_map(|value| value.to_le_bytes()).collect();
                    digests.push(format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&bytes)));
                }
                if let Some(capture) = self.logits_capture.as_mut() {
                    capture.push(full_logits.clone());
                }
            }
        }
        let picked = if let Some(Scores::TopZ { rows: top_rows, totals }) = scores.as_ref() {
            match sampling::try_accept_top_p(&[], top_rows, totals, VOCABULARY, sampling, generated, rng) {
                Some((_, picked)) => picked,
                None => {
                    let full = self.verified_full_scores(&hidden)?;
                    let Scores::Logits(full_logits) = full else {
                        return Err("Straydog decode head returned no full logits".into());
                    };
                    constraint::pick(&full_logits, sampling, generated, rng, &mut None)?
                }
            }
        } else if sampling.presence_penalty != 0.0 {
            if let Some(Scores::Top(top_rows)) = scores.as_ref() {
                match self.try_penalty_top(&[], &[], top_rows, sampling, generated, rng, position + 1, false) {
                    Some((_, picked)) => picked,
                    None => {
                        let full = self.verified_full_scores(&hidden)?;
                        let Scores::Logits(full_logits) = full else {
                            return Err("Straydog decode head returned no full logits".into());
                        };
                        constraint::pick(&full_logits, sampling, generated, rng, &mut None)?
                    }
                }
            } else {
                Self::accept(&[], &[], &targets, scores.as_ref(), sampling, generated, rng).1
            }
        } else {
            Self::accept(&[], &[], &targets, scores.as_ref(), sampling, generated, rng).1
        };
        self.final_hidden = Some(hidden);
        Ok((picked, assist_layers))
    }

    /// Prepare a resumable [`QwenTask`] bound to S1 slot `slot` (validates bounds, resumes from
    /// the best held/checkpointed prefix on `slot`, and plans prefill checkpoints without running
    /// any GPU pass yet).
    #[allow(clippy::too_many_arguments)]
    pub fn start_task_on_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        max_new: usize,
        sampling: &Sampling,
        seed: u64,
        turn: bool,
        checkpoint: bool,
    ) -> Result<QwenTask> {
        if let Some(failure) = &self.recovery_failure {
            return Err(failure.clone());
        }
        if let Some(failure) = &self.layer_prefill_restore_failure {
            return Err(failure.clone());
        }
        if let Some(failure) = &self.bank_failure {
            return Err(failure.clone());
        }
        if tokens.is_empty() || max_new == 0 || max_new > self.context || tokens.len() + max_new > self.context {
            return Err("Straydog prompt plus output exceeds the allocated context".into());
        }
        sampling.check()?;
        self.weights.check_unchanged()?;
        self.switch_slot(slot)?;
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.status = SlotStatus::Active;
            meta.last_used = Instant::now();
        }
        if let Some(alloc) = self.paged_kv.as_mut() {
            let max_drafts = self.drafts.max(self.copy_drafts);
            if !alloc.is_slot_active(slot) {
                let reused = if alloc.is_slot_kept(slot) && !self.history.is_empty() {
                    alloc.allocated_phys_pages(slot, self.history.len())
                } else {
                    Vec::new()
                };
                match alloc.try_admit(slot, tokens.len(), max_new, max_drafts, &reused)? {
                    crate::paged_kv::AdmitOutcome::Admitted { .. } => {}
                    crate::paged_kv::AdmitOutcome::Deferred { reason } => {
                        return Err(format!("Straydog SharedPaged KV admission deferred: {reason}"));
                    }
                }
            } else {
                alloc.update_slot_reservation(slot, tokens.len(), max_new, max_drafts)?;
            }
        }
        let started = Instant::now();
        self.group.ensure_slots()?;
        let parking = Instant::now();
        // Include any imported `prefix` / `kept` state in `self.parked` (P1-2).
        let agreed = [&self.history[..]]
            .into_iter()
            .chain(self.parked.iter().map(|p| &p.tokens[..]))
            .chain(self.checkpoints.values().map(|c| &c.tokens[..]))
            .map(|held| shared(held, &tokens[..tokens.len() - 1]))
            .max()
            .unwrap_or(0);
        let parked_origin = self.park_or_restore(tokens)?;
        let park_seconds = parking.elapsed().as_secs_f64();
        let (reused, resumed) = self.resume(tokens)?;
        let resumed = match parked_origin {
            Some(origin @ ("prefix" | "kept")) => origin,
            _ => resumed,
        };
        let recoverable = (
            reused,
            self.checkpoints
                .values()
                .filter(|c| c.tokens.len() <= reused && c.tokens[..] == tokens[..c.tokens.len()])
                .map(|c| c.slot)
                .collect(),
        );
        if let Some(meta) = self.slots.get_mut(slot) {
            meta.planned_tokens = tokens.len();
        }
        let plan = self.checkpoint_plan(tokens, reused, agreed, turn, checkpoint);
        let mut metrics = json!({
            "cached_tokens": reused,
            "resumed_from": resumed,
            "agreed_tokens": agreed.max(reused),
            "prefill_tokens": tokens.len() - reused,
            "parked": parked_origin,
            "park_seconds": park_seconds,
            "park_copied_positions": 0,
            "decode_forward_tokens": 0,
            "decode_seconds": 0.0,
            "decode_tokens_per_second": Value::Null,
            "generated_tokens": 0,
            "ttft_seconds": Value::Null,
        })
        .as_object()
        .unwrap()
        .clone();
        if sampling.presence_penalty != 0.0 && sampling.target_read_top().is_some() {
            metrics.insert("penalty_top_passes".into(), json!(0));
            metrics.insert("penalty_top_fallback_passes".into(), json!(0));
        }
        let profile_state = TaskProfileState::new(self);
        Ok(QwenTask {
            slot,
            started,
            max_new,
            sampling: sampling.clone(),
            seed,
            rng: Rng::new(seed),
            checkpoint,
            mark_at: usize::MAX,
            recoverable,
            metrics,
            profile_state,
            stage: QwenTaskStage::Prefill(QwenPrefillState {
                tokens: tokens.to_vec(),
                reused,
                fed: reused,
                plan,
                prefill_seconds: 0.0,
            }),
        })
    }
}

/// Per-task accumulated partial-residency counters (step-by-step deltas so interleaved tasks do not cross-contaminate).
/// Note: `memory_before`, `fault_reads_before`, and `fault_reads_prompt_end` observe process-wide OS counters and
/// therefore represent whole-process fault activity while this task was live.
#[derive(Default)]
struct TaskPartialAcc {
    wait_ns: u64,
    cpu_ns: u64,
    layer_ns: u64,
    gpu_experts_ns: u64,
    gpu_experts: u64,
    cpu_experts: u64,
    assisted_experts: u64,
    swapped_experts: u64,
    streamed_experts: u64,
    prompt_cpu_routes: u64,
    graph_replays: u64,
    pass_counts: [u64; PARTIAL_ROWS],
    cpu_phases_ns: [u64; 3],
    read_aheads: (u64, u64),
    memory_before: Option<(u64, u64, u64)>,
    fault_reads_before: Option<crate::host::FaultReads>,
    fault_reads_prompt_end: Option<crate::host::FaultReads>,
}

impl TaskPartialAcc {
    fn accumulate_info(&mut self, before: &Value, after: &Value) {
        let delta = |key: &str| after[key].as_u64().unwrap_or(0).saturating_sub(before[key].as_u64().unwrap_or(0));
        self.wait_ns = self.wait_ns.saturating_add(delta("wait_ns"));
        self.cpu_ns = self.cpu_ns.saturating_add(delta("cpu_ns"));
        self.layer_ns = self.layer_ns.saturating_add(delta("layer_ns"));
        self.gpu_experts_ns = self.gpu_experts_ns.saturating_add(delta("gpu_experts_ns"));
        self.gpu_experts = self.gpu_experts.saturating_add(delta("gpu_experts"));
        self.cpu_experts = self.cpu_experts.saturating_add(delta("cpu_experts"));
        self.assisted_experts = self.assisted_experts.saturating_add(delta("assisted_experts"));
        self.swapped_experts = self.swapped_experts.saturating_add(delta("swapped_experts"));
        self.streamed_experts = self.streamed_experts.saturating_add(delta("streamed_experts"));
        self.prompt_cpu_routes = self.prompt_cpu_routes.saturating_add(delta("prompt_cpu_routes"));
        let replays_after = after["devices"][0]["graph_replays"].as_u64().unwrap_or(0);
        let replays_before = before["devices"][0]["graph_replays"].as_u64().unwrap_or(0);
        self.graph_replays = self.graph_replays.saturating_add(replays_after.saturating_sub(replays_before));
    }
}

/// Per-task profile state isolated across S1 slot switches and E2 batched passes.
struct TaskProfileState {
    profile: Option<Profile>,
    ple_acc: (u64, u64, u64),
    ple_wait: f64,
    partial: TaskPartialAcc,
    reported: bool,
}

impl TaskProfileState {
    fn new(model: &Model) -> Self {
        let partial = if model.partial {
            TaskPartialAcc {
                memory_before: crate::host::memory_note(),
                fault_reads_before: crate::host::fault_reads(),
                ..Default::default()
            }
        } else {
            TaskPartialAcc::default()
        };
        Self {
            profile: model.profile.as_ref().map(|p| Profile::new(p.every)),
            ple_acc: (0, 0, 0),
            ple_wait: 0.0,
            partial,
            reported: false,
        }
    }
}

struct QwenPrefillState {
    tokens: Vec<u32>,
    reused: usize,
    fed: usize,
    plan: Vec<(usize, Vec<&'static str>)>,
    prefill_seconds: f64,
}

struct QwenPlainDecodeState {
    generated: Generated,
    logits: Vec<f32>,
    next_token: Option<u32>,
    /// True when `next_token` was already emitted/counted during an E2 batch pre-emit phase
    /// that fell back to E1 before running forward (Design §4 P1-A); always `false` in `N == 1`.
    pending_emitted: bool,
    produced: usize,
    pending_assist: Option<Option<f64>>,
}

enum QwenDecodeInner {
    Speculative {
        logits: Option<Vec<f32>>,
        hand: Option<pipeline::Hand>,
        ngrams: Option<Ngrams>,
        copy_policy: Option<Policy>,
    },
    Plain(QwenPlainDecodeState),
}

enum QwenTaskStage {
    Prefill(QwenPrefillState),
    Decode(QwenDecodeInner),
    Done,
}

/// Resumable multi-slot generation task for `qwen4exp` (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`).
/// Yields cleanly at prefill slice boundaries and speculative/plain decode pass boundaries,
/// isolating per-task metrics (`last_metrics`), RNG, and MTP `Hand` across S1 slot switches.
pub struct QwenTask {
    slot: usize,
    started: Instant,
    max_new: usize,
    sampling: Sampling,
    seed: u64,
    rng: Rng,
    checkpoint: bool,
    mark_at: usize,
    recoverable: (usize, Vec<usize>),
    metrics: Map<String, Value>,
    profile_state: TaskProfileState,
    stage: QwenTaskStage,
}

impl QwenTask {
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Rebind this task to `slot` after a Host Park restore onto a different physical VRAM slot.
    pub fn set_slot(&mut self, slot: usize) {
        self.slot = slot;
    }

    /// Number of cached/reused prompt tokens already held before prefill begins on this task.
    pub fn prefill_cached(&self) -> usize {
        match &self.stage {
            QwenTaskStage::Prefill(prefill) => prefill.reused,
            _ => self.metrics.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0) as usize,
        }
    }

    pub fn phase(&self) -> Option<StepPhase> {
        match self.stage {
            QwenTaskStage::Prefill(_) => Some(StepPhase::Prefill),
            QwenTaskStage::Decode(_) => Some(StepPhase::Decode),
            QwenTaskStage::Done => None,
        }
    }

    pub fn take_metrics(&mut self) -> Map<String, Value> {
        std::mem::take(&mut self.metrics)
    }

    /// Record profile metrics once when a task terminates outside `step` (e.g. cancelled before
    /// stepping or completed inside `step_batch_tasks`). Must be called while `model.last_metrics`
    /// is NOT swapped with `self.metrics`.
    pub fn finalize_profile(&mut self, model: &mut Model, ok: bool) {
        if self.profile_state.reported {
            return;
        }
        std::mem::swap(&mut model.last_metrics, &mut self.metrics);
        self.finalize_profile_swapped(model, ok);
        std::mem::swap(&mut model.last_metrics, &mut self.metrics);
    }

    /// Finalize profile metrics while `model.last_metrics` is already swapped with `self.metrics`.
    fn finalize_profile_swapped(&mut self, model: &mut Model, ok: bool) {
        if self.profile_state.reported {
            return;
        }
        self.profile_state.reported = true;
        let generated = model.last_metrics.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0).max(1) as f64;
        if ok && model.partial {
            model.maybe_update_interleave(
                generated,
                self.profile_state.partial.cpu_ns,
                self.profile_state.partial.layer_ns,
                self.profile_state.partial.gpu_experts_ns,
            );
        }
        model.record_profile_metrics(
            self.profile_state.ple_acc,
            self.profile_state.ple_wait,
            self.profile_state.profile.as_ref(),
            model.partial.then_some(&self.profile_state.partial),
        );
        if ok && model.partial {
            model.report_state_digest();
        }
    }

    /// Advance this task by at most `budget`, switching GPU state to `self.slot` first.
    /// `has_waiters` is checked between prefill batches so a solo long prefill stays 100%
    /// pipelined when no other request is waiting, yet yields at the very next batch boundary
    /// as soon as another request arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        model: &mut Model,
        budget: StepBudget,
        cancelled: &dyn Fn() -> bool,
        has_waiters: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(u32),
        constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome> {
        self.step_with_prefill_cap(model, budget, None, cancelled, has_waiters, progress, emit, constraint)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_prefill_cap(
        &mut self,
        model: &mut Model,
        budget: StepBudget,
        prefill_cap: Option<usize>,
        cancelled: &dyn Fn() -> bool,
        has_waiters: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(u32),
        constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome> {
        self.step_with_prefill_cap_and_decode_yield(
            model, budget, prefill_cap, cancelled, has_waiters, &|| false, progress, emit, constraint,
        )
    }

    /// Advance this task with both prefill-boundary waiter checks (`has_waiters`) and E2-only
    /// decode pass-boundary yielding (`should_yield_pass`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_prefill_cap_and_decode_yield(
        &mut self,
        model: &mut Model,
        budget: StepBudget,
        prefill_cap: Option<usize>,
        cancelled: &dyn Fn() -> bool,
        has_waiters: &dyn Fn() -> bool,
        should_yield_pass: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(u32),
        mut constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome> {
        if let Some(failure) = &model.recovery_failure {
            return Err(failure.clone());
        }
        model.switch_slot(self.slot)?;
        model.sample_seed = self.seed;
        // Concurrent S1 timeslicing runs on the standard loop (pipeline stays exclusive to --parallel 1).
        model.pipeline_live_for(false)?;

        let saved_batch = model.prefill_batch_size;
        let saved_wide = model.wide_batch_size;
        if let Some(cap) = prefill_cap {
            let narrowed = saved_batch.min(cap).max(2);
            model.prefill_batch_size = narrowed;
            model.wide_batch_size = saved_wide.min(narrowed);
        }

        let prefill_pass_limit = match budget {
            StepBudget::Passes(limit) => Some(limit.max(1)),
            StepBudget::Slice { prefill_passes, .. } => Some(prefill_passes.max(1)),
            _ => None,
        };
        let token_limit = match budget {
            StepBudget::Tokens(limit) => Some(limit.max(1)),
            StepBudget::Slice { decode_tokens, .. } => (decode_tokens > 0).then_some(decode_tokens),
            _ => None,
        };
        let yield_before_decode = matches!(budget, StepBudget::Slice { decode_tokens: 0, .. });

        let ple_before = model.weights.row_counts(PLE_TABLE).unwrap_or_default();
        let partial_before = if model.partial {
            Some((
                model.group.info().unwrap_or_default(),
                model.cpu_phase_ns(),
                model.cpu_read_aheads(),
            ))
        } else {
            None
        };

        std::mem::swap(&mut model.last_metrics, &mut self.metrics);
        std::mem::swap(&mut model.mark_at, &mut self.mark_at);
        std::mem::swap(&mut model.recoverable, &mut self.recoverable);
        std::mem::swap(&mut model.profile, &mut self.profile_state.profile);
        std::mem::swap(&mut model.ple_wait, &mut self.profile_state.ple_wait);
        std::mem::swap(&mut model.pass_counts, &mut self.profile_state.partial.pass_counts);
        let result = self.step_inner(
            model,
            prefill_pass_limit,
            token_limit,
            yield_before_decode,
            cancelled,
            has_waiters,
            should_yield_pass,
            progress,
            emit,
            constraint.as_deref_mut(),
        );
        std::mem::swap(&mut model.pass_counts, &mut self.profile_state.partial.pass_counts);
        std::mem::swap(&mut model.ple_wait, &mut self.profile_state.ple_wait);
        std::mem::swap(&mut model.profile, &mut self.profile_state.profile);
        model.prefill_batch_size = saved_batch;
        model.wide_batch_size = saved_wide;

        let ple_after = model.weights.row_counts(PLE_TABLE).unwrap_or_default();
        self.profile_state.ple_acc.0 = self.profile_state.ple_acc.0.saturating_add(ple_after.0.saturating_sub(ple_before.0));
        self.profile_state.ple_acc.1 = self.profile_state.ple_acc.1.saturating_add(ple_after.1.saturating_sub(ple_before.1));
        self.profile_state.ple_acc.2 = self.profile_state.ple_acc.2.saturating_add(ple_after.2.saturating_sub(ple_before.2));
        if let Some((info_before, phases_before, ra_before)) = partial_before {
            let info_after = model.group.info().unwrap_or_default();
            self.profile_state.partial.accumulate_info(&info_before, &info_after);
            let phases_after = model.cpu_phase_ns();
            for i in 0..3 {
                self.profile_state.partial.cpu_phases_ns[i] = self.profile_state.partial.cpu_phases_ns[i]
                    .saturating_add(phases_after[i].saturating_sub(phases_before[i]));
            }
            let ra_after = model.cpu_read_aheads();
            self.profile_state.partial.read_aheads.0 = self.profile_state.partial.read_aheads.0
                .saturating_add(ra_after.0.saturating_sub(ra_before.0));
            self.profile_state.partial.read_aheads.1 = self.profile_state.partial.read_aheads.1
                .saturating_add(ra_after.1.saturating_sub(ra_before.1));
        }

        if matches!(result, Ok(StepOutcome::Done)) || result.is_err() {
            self.finalize_profile_swapped(model, result.is_ok());
        }

        std::mem::swap(&mut model.recoverable, &mut self.recoverable);
        std::mem::swap(&mut model.mark_at, &mut self.mark_at);
        std::mem::swap(&mut model.last_metrics, &mut self.metrics);
        if result.as_ref().is_err_and(|error| error.ends_with(crate::gpu::HYBRID_WAIT_RECOVERED)) {
            // Propagate recovery failure instead of swallowing it (P1-8).
            std::mem::swap(&mut model.recoverable, &mut self.recoverable);
            let rec = model.recover_hybrid_wait();
            std::mem::swap(&mut model.recoverable, &mut self.recoverable);
            rec?;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inner(
        &mut self,
        model: &mut Model,
        prefill_pass_limit: Option<usize>,
        token_limit: Option<usize>,
        yield_before_decode: bool,
        cancelled: &dyn Fn() -> bool,
        has_waiters: &dyn Fn() -> bool,
        should_yield_pass: &dyn Fn() -> bool,
        progress: &mut dyn FnMut(usize, usize),
        emit: &mut dyn FnMut(u32),
        mut constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome> {
        loop {
            match std::mem::replace(&mut self.stage, QwenTaskStage::Done) {
                QwenTaskStage::Prefill(mut prefill) => {
                    if cancelled() {
                        self.stage = QwenTaskStage::Done;
                        return Ok(StepOutcome::Done);
                    }
                    if model.paged_kv.is_some() && prefill.fed < prefill.tokens.len() {
                        // Match `prefill_read` wide-batch sizing (MEDIUM-3) so both `captured_last`
                        // and pre-allocation agree with the exact batch `prefill_preemptible` runs.
                        let mut batch_cap = model.prefill_batch_size.max(1);
                        if !model.images.is_empty() {
                            batch_cap = batch_cap.max(2);
                        }
                        if model.wide_batch_size > batch_cap
                            && prefill.tokens.len().saturating_sub(prefill.fed) >= wide_read_tokens()
                            && model.images.is_empty()
                            && model.warm_stop.is_none()
                        {
                            batch_cap = model.wide_batch_size;
                        }
                        let captured_last = prefill
                            .plan
                            .last()
                            .filter(|(at, _)| {
                                let seg_start = prefill
                                    .plan
                                    .iter()
                                    .rev()
                                    .skip(1)
                                    .map(|(p, _)| *p)
                                    .find(|&p| p > prefill.fed)
                                    .unwrap_or(prefill.fed);
                                model.capture_possible(*at, prefill.fed, seg_start, prefill.tokens.len(), batch_cap)
                            })
                            .map(|(at, _)| *at);
                        let next_stop = prefill
                            .plan
                            .iter()
                            .map(|(at, _)| *at)
                            .find(|&at| at > prefill.fed && captured_last != Some(at))
                            .unwrap_or(prefill.tokens.len())
                            .min(prefill.tokens.len());
                        let batch_take = (next_stop - prefill.fed).min(batch_cap);
                        let needed_end = (prefill.fed + batch_take).min(model.context);
                        match model.ensure_paged_slot_writable(self.slot, prefill.fed, needed_end) {
                            Ok(()) => {}
                            Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                                self.stage = QwenTaskStage::Prefill(prefill);
                                return Ok(StepOutcome::NeedPagedPreempt);
                            }
                            Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => return Err(msg),
                        }
                    }
                    let remaining = prefill.tokens.len().saturating_sub(prefill.fed);
                    let began = Instant::now();
                    if prefill.fed < prefill.tokens.len() {
                        model.prefetch_ple(
                            &prefill.tokens[..prefill.fed],
                            &prefill.tokens[prefill.fed..(prefill.fed + 2 * 4096).min(prefill.tokens.len())],
                        )?;
                    }
                    let total_tokens = prefill.tokens.len();
                    let mut scaled_progress = |done: usize, _slice_total: usize| {
                        progress(done.min(total_tokens), total_tokens);
                    };
                    // Preempt between batches whenever another slot/waiter needs the GPU:
                    // - When `prefill_pass_limit` is `Some` (concurrent mode), yield after 1 batch (~0.5s).
                    // - When solo (`prefill_pass_limit` is `None`), keep 100% continuous pipelined
                    //   prefill unless `has_waiters()` flips true mid-prefill.
                    let preempt = || prefill_pass_limit.is_some() || has_waiters();
                    let pipelined = model.pipelined_prefill(remaining)?;
                    if pipelined {
                        model.group.prefill_defer(true)?;
                        model.deferred = true;
                        model.mtp_kept = 0;
                    }
                    let prefilled = model.prefill_preemptible(
                        &prefill.tokens,
                        prefill.fed,
                        &prefill.plan,
                        cancelled,
                        Some(&preempt),
                        &mut scaled_progress,
                    );
                    if pipelined {
                        let kept = if matches!(prefilled, Ok(None)) { model.kept_hidden() } else { Ok(None) };
                        model.deferred = false;
                        model.mtp_kept = 0;
                        let settled = model.group.prefill_settle();
                        if prefilled.is_ok() {
                            settled?;
                        }
                        if let Some(row) = kept? {
                            model.final_hidden = Some(row);
                        }
                    }
                    let out = prefilled?;
                    prefill.prefill_seconds += began.elapsed().as_secs_f64();
                    prefill.fed = model.history.len();

                    let Some(maybe_logits) = out else {
                        if cancelled() || prefill.fed >= prefill.tokens.len() {
                            self.stage = QwenTaskStage::Done;
                            return Ok(StepOutcome::Done);
                        }
                        // Drop already-executed checkpoints before resuming on the next slice (P2-1).
                        prefill.plan.retain(|(pos, _)| *pos > prefill.fed);
                        self.stage = QwenTaskStage::Prefill(prefill);
                        return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
                    };
                    if let Some((root, _)) = prefill.plan.iter().rev().find(|(_, kinds)| kinds.contains(&"root")) {
                        model.last_metrics.insert("root_checkpoint".into(), json!(root));
                        model.last_metrics.insert("root_digest".into(), json!(crate::prefix::tokens_digest(&prefill.tokens[..*root])));
                    }
                    let elapsed = prefill.prefill_seconds.max(1e-9);
                    model.last_metrics.insert("prefill_seconds".into(), json!(prefill.prefill_seconds));
                    model.last_metrics.insert("prefill_tokens_per_second".into(), json!((prefill.tokens.len() - prefill.reused) as f64 / elapsed));
                    if model.partial {
                        let rebalance = Instant::now();
                        if std::mem::take(&mut model.slots_refill_ahead) {
                            model.group.refresh_ahead_refill(REFRESH_AHEAD_REFILL_EVICTIONS)?;
                        } else if prefill.tokens.len() - prefill.reused <= REFRESH_AHEAD_PROMPT {
                            model.group.refresh_ahead_refill(REFRESH_AHEAD_SHORT_SWAPS)?;
                        } else {
                            model.group.rebalance(0)?;
                        }
                        model.last_metrics.insert("rebalance_seconds".into(), json!(rebalance.elapsed().as_secs_f64()));
                    }
                    model.set_rope_delta(model.history.len())?;
                    let Some(logits) = maybe_logits else {
                        self.stage = QwenTaskStage::Done;
                        return Ok(StepOutcome::Done);
                    };
                    if model.partial {
                        self.profile_state.partial.fault_reads_prompt_end = crate::host::fault_reads();
                    }
                    model.assist_request();
                    model.mark_at = if self.checkpoint && model.reply_marks {
                        model.history.len() + MARK_EVERY
                    } else {
                        usize::MAX
                    };
                    self.stage = if model.speculative > 0 {
                        QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                            logits: Some(logits),
                            hand: None,
                            ngrams: None,
                            copy_policy: None,
                        })
                    } else {
                        QwenTaskStage::Decode(QwenDecodeInner::Plain(QwenPlainDecodeState {
                            generated: Generated::new(VOCABULARY),
                            logits,
                            next_token: None,
                            pending_emitted: false,
                            produced: 0,
                            pending_assist: None,
                        }))
                    };
                    if yield_before_decode {
                        return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Prefill });
                    }
                }
                QwenTaskStage::Decode(inner) => {
                    if yield_before_decode {
                        self.stage = QwenTaskStage::Decode(inner);
                        return Ok(StepOutcome::Yield { emitted_tokens: 0, phase: StepPhase::Decode });
                    }
                    match inner {
                        QwenDecodeInner::Speculative { logits, hand, mut ngrams, mut copy_policy } => {
                            let produced_before = hand.as_ref().map_or(0, |h| h.produced);
                            let stretch = token_limit.map(|lim| produced_before.saturating_add(lim));
                            let empty_logits = Vec::new();
                            let logits_ref = logits.as_deref().unwrap_or(&empty_logits);
                            let mut emitted_now = 0usize;
                            let next_hand = model.generate_speculative_with_state(
                                logits_ref,
                                self.max_new,
                                &self.sampling,
                                &mut self.rng,
                                cancelled,
                                self.started,
                                &mut |tok| {
                                    emitted_now += 1;
                                    emit(tok);
                                },
                                constraint.as_deref_mut(),
                                hand,
                                stretch,
                                &mut ngrams,
                                &mut copy_policy,
                                should_yield_pass,
                            )?;
                            match next_hand {
                                SpeculativeStep::Yield(hand) => {
                                    self.stage = QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                                        logits: None,
                                        hand: Some(hand),
                                        ngrams,
                                        copy_policy,
                                    });
                                    return Ok(StepOutcome::Yield {
                                        emitted_tokens: emitted_now,
                                        phase: StepPhase::Decode,
                                    });
                                }
                                SpeculativeStep::NeedPagedPreempt(hand) => {
                                    self.stage = QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                                        logits: None,
                                        hand: Some(hand),
                                        ngrams,
                                        copy_policy,
                                    });
                                    return Ok(StepOutcome::NeedPagedPreempt);
                                }
                                SpeculativeStep::Done => {
                                    self.stage = QwenTaskStage::Done;
                                    return Ok(StepOutcome::Done);
                                }
                            }
                        }
                        QwenDecodeInner::Plain(mut st) => {
                            let can_chain = model.group.chains_verification()
                                && ((model.group.backends.len() == 1 && !model.group.parts())
                                    || (!model.partial && model.group.parts()))
                                && !model.dflash2_active()
                                && !model.mtp_active()
                                && model.images.is_empty()
                                && model.capture_back == 0
                                && constraint.is_none();
                            let mut emitted_now = 0usize;
                            while st.produced < self.max_new {
                                if cancelled() {
                                    self.stage = QwenTaskStage::Done;
                                    return Ok(StepOutcome::Done);
                                }
                                let token = if st.pending_emitted {
                                    // Token was already inserted/counted/emitted before an E2 -> E1 fallback;
                                    // execute only the forward pass and clear `pending_emitted`.
                                    st.next_token.take().ok_or("Straydog plain decode missing pre-emitted token")?
                                } else {
                                    let token = match st.next_token.take() {
                                        Some(tok) => tok,
                                        None => constraint::pick(&st.logits, &self.sampling, &st.generated, &mut self.rng, &mut constraint)?,
                                    };
                                    st.generated.insert(token);
                                    if END_TOKENS.contains(&token) {
                                        self.stage = QwenTaskStage::Done;
                                        return Ok(StepOutcome::Done);
                                    }
                                    if model.last_metrics["ttft_seconds"].is_null() {
                                        model.last_metrics.insert("ttft_seconds".into(), json!(self.started.elapsed().as_secs_f64()));
                                    }
                                    model.metric_count("generated_tokens", 1);
                                    st.produced += 1;
                                    emitted_now += 1;
                                    emit(token);
                                    token
                                };
                                st.pending_emitted = false;
                                if cfg!(feature = "cuda") {
                                    if let Some(layers) = st.pending_assist.take() {
                                        let applying = Instant::now();
                                        let applied = model.assist_complete(layers, 1);
                                        let seconds = applying.elapsed().as_secs_f64();
                                        model.metric_add("decode_seconds", seconds);
                                        model.update_rate();
                                        applied?;
                                    }
                                }
                                if st.produced < self.max_new {
                                    if model.paged_kv.is_some() {
                                        let needed_end = (model.history.len() + 1).min(model.context);
                                        match model.ensure_paged_slot_writable(self.slot, model.history.len(), needed_end) {
                                            Ok(()) => {}
                                            Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                                                st.next_token = Some(token);
                                                st.pending_emitted = true;
                                                self.stage = QwenTaskStage::Decode(QwenDecodeInner::Plain(st));
                                                return Ok(StepOutcome::NeedPagedPreempt);
                                            }
                                            Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => return Err(msg),
                                        }
                                    }
                                    let decode_started = Instant::now();
                                    let assist_layers = if can_chain {
                                        let (picked, assist_layers) = model.decode_step_chained(token, &self.sampling, &mut st.generated, &mut self.rng)?;
                                        st.next_token = Some(picked);
                                        assist_layers
                                    } else {
                                        let (next, assist_layers) = model.forward(&[token], true)?;
                                        let next = next.ok_or("Straydog decode step returned no logits")?;
                                        model.logits_spare = std::mem::replace(&mut st.logits, next);
                                        assist_layers
                                    };
                                    if cfg!(feature = "cuda") {
                                        st.pending_assist = Some(assist_layers);
                                    }
                                    let seconds = decode_started.elapsed().as_secs_f64();
                                    model.metric_add("decode_seconds", seconds);
                                    model.pass_counts[0] += 1;
                                    model.pass_seconds[0] = if model.pass_seconds[0] > 0.0 {
                                        model.pass_seconds[0] + (seconds.min(3.0 * model.pass_seconds[0]) - model.pass_seconds[0]) / 16.0
                                    } else {
                                        seconds
                                    };
                                    model.metric_count("decode_forward_tokens", 1);
                                    if !cfg!(feature = "cuda") {
                                        model.assist_complete(None, 1)?;
                                    }
                                    model.update_rate();
                                    model.mark_reply()?;
                                    if token_limit.is_some_and(|lim| emitted_now >= lim) || (emitted_now > 0 && should_yield_pass()) {
                                        self.stage = QwenTaskStage::Decode(QwenDecodeInner::Plain(st));
                                        return Ok(StepOutcome::Yield {
                                            emitted_tokens: emitted_now,
                                            phase: StepPhase::Decode,
                                        });
                                    }
                                }
                            }
                            self.stage = QwenTaskStage::Done;
                            return Ok(StepOutcome::Done);
                        }
                    }
                }
                QwenTaskStage::Done => return Ok(StepOutcome::Done),
            }
        }
    }
}

/// Development / test hook: force the next E2 batch PLE lookup (after `verify_batch_queue(0, 1)`)
/// to fail with [`crate::rows::ROW_READ_REFUSED`] so full-batch abort + `batch_pending_mask == 0`
/// recovery can be exercised deterministically on real GPUs.
static FAIL_NEXT_E2_PLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn fail_next_e2_ple_for_test(arm: bool) {
    FAIL_NEXT_E2_PLE.store(arm, std::sync::atomic::Ordering::SeqCst);
}

/// Per-task input/callback bundle passed into [`Model::step_batch_tasks`].
pub struct QwenBatchEntry<'a> {
    pub task: &'a mut QwenTask,
    pub constraint: Option<&'a mut Constraint>,
    pub cancelled: &'a dyn Fn() -> bool,
    pub on_token: &'a mut dyn FnMut(u32),
}

/// Per-task outcome returned by [`Model::step_batch_tasks`].
#[derive(Debug)]
pub enum QwenBatchTaskOutcome {
    /// Task was not part of the E2 batch (or batch fell back to E1 before executing).
    Skipped,
    /// Task made progress in the E2 batch and remains active.
    Continue,
    /// Task completed normally (`END_TOKENS`, `max_new`, or cancelled/loop-stopped).
    Done,
    /// Task failed with an error; its VRAM slot was aborted & cleanly reset when participating.
    Failed(String),
}

/// Outcome of one [`Model::step_batch_tasks`] invocation.
pub struct QwenBatchResult {
    /// Whether an E2 GPU batch pass actually executed (`false` = clean fallback to E1).
    pub ran_batch: bool,
    /// Outcomes aligned 1:1 with the input `entries` slice.
    pub outcomes: Vec<QwenBatchTaskOutcome>,
    /// True when `SharedPaged` physical pages were exhausted (`PagedWriteError::Exhausted`) and a
    /// ticket-holding victim exists to preempt before retrying.
    pub need_paged_preempt: bool,
}

/// Pure fair round-robin participant selector and row-cap allocator for E2.
/// Rotates `eligible` starting at the first index `>= rr_cursor` (wrapping around) and caps to
/// `VERIFY_ROWS` (8) participants.
/// - For `max_rows >= QWEN_VERIFY_MAX` (Qwen4 full-resident 64-row E2):
///   - `A = 2..=8` -> `8` rows per seat (`total = 16..=64` rows, full DFlash2 7-draft burst on every seat).
/// - For `max_rows == 8` (default): distributes `8` fairly (`base + 1` to the first `rem` participants).
pub(crate) fn select_e2_participants(
    eligible: &[usize],
    rr_cursor: usize,
    max_rows: usize,
) -> Vec<(usize, usize)> {
    if eligible.len() < 2 {
        return Vec::new();
    }
    let start = eligible.iter().position(|&idx| idx >= rr_cursor).unwrap_or(0);
    let max_participants = VERIFY_ROWS.min(max_rows);
    let mut ordered = Vec::with_capacity(eligible.len().min(max_participants));
    for offset in 0..eligible.len().min(max_participants) {
        ordered.push(eligible[(start + offset) % eligible.len()]);
    }
    let k = ordered.len();
    if max_rows >= QWEN_VERIFY_MAX {
        return ordered.into_iter().map(|idx| (idx, VERIFY_ROWS)).collect();
    }
    // Cap per-seat allocation to `VERIFY_ROWS` (8, strictly <= `qwen_per_slot_max = 14` so
    // `qwen_per_slot_max + 2 <= qsa_history (16)` is never violated for intermediate buckets like 32 with k=2).
    let base = max_rows / k;
    let rem = max_rows % k;
    ordered
        .into_iter()
        .enumerate()
        .map(|(i, idx)| (idx, (base + usize::from(i < rem)).min(VERIFY_ROWS)))
        .collect()
}

/// Decide shared `output_head_chained` read parameters `(needs_logits, top, inv_temp)` across
/// heterogeneous participating slots (Design §3.2 #5):
/// - Any constrained slot or unconstrained full-vocab sampler -> `(true, 0, None)` (full logits).
/// - All greedy -> `(false, 0, None)` (argmax targets only).
/// - Same-temperature `top_p` mixed with `top_k` / greedy -> `(true, max_k, Some(inv_temp))` (`TopZ`).
/// - Different temperatures with `top_p` -> `(true, 0, None)` (full logits).
/// - Otherwise (`top_k` / greedy mix) -> `(true, max_k, None)` (`Top`).
pub(crate) fn plan_batch_head_read(specs: &[(&Sampling, bool)]) -> (bool, usize, Option<f32>) {
    let mut need_logits = false;
    let mut need_full = false;
    let mut top_k_max = 0usize;
    let mut top_p_inv: Option<f32> = None;
    let mut top_p_k_max = 0usize;

    for &(sampling, has_constraint) in specs {
        if has_constraint {
            return (true, 0, None);
        }
        if !sampling.needs_logits() {
            continue;
        }
        need_logits = true;
        if let Some(k) = sampling.target_read_top() {
            top_k_max = top_k_max.max(k);
        } else if let Some(k) = sampling.target_read_top_p() {
            let inv = (1.0 / sampling.temperature) as f32;
            if inv > 0.0 && inv.is_finite() {
                if let Some(prev_inv) = top_p_inv {
                    if prev_inv.to_bits() != inv.to_bits() {
                        need_full = true;
                    }
                } else {
                    top_p_inv = Some(inv);
                }
                top_p_k_max = top_p_k_max.max(k);
            } else {
                need_full = true;
            }
        } else {
            need_full = true;
        }
    }
    if !need_logits {
        (false, 0, None)
    } else if need_full {
        (true, 0, None)
    } else if let Some(inv) = top_p_inv {
        (true, top_p_k_max.max(top_k_max), Some(inv))
    } else if top_k_max > 0 {
        (true, top_k_max, None)
    } else {
        (true, 0, None)
    }
}

impl QwenTask {
    /// Whether this task is currently in an E2-eligible Decode state (independent of slot images).
    /// Plain tasks with constraints are excluded (Design §2.2 & §4); Speculative tasks must have
    /// already selected their first token (`hand.is_some()`).
    pub fn e2_eligible(&self, has_images: bool, has_constraint: bool) -> bool {
        if has_images {
            return false;
        }
        match &self.stage {
            QwenTaskStage::Decode(QwenDecodeInner::Speculative { hand: Some(_), .. }) => true,
            QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) => !has_constraint && st.next_token.is_some(),
            _ => false,
        }
    }

    /// True if this task has already computed its first-token logits after prefill and only needs
    /// a zero-GPU CPU sample + SSE emission (`StepBudget::Tokens(1)`) to emit token 0 and become
    /// E2-eligible (`hand: Some` / `next_token: Some`).
    pub fn needs_first_token_flush(&self) -> bool {
        match &self.stage {
            QwenTaskStage::Decode(QwenDecodeInner::Speculative { logits: Some(_), hand: None, .. }) => true,
            QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) => st.next_token.is_none(),
            _ => false,
        }
    }

    /// True if this task can participate in Phase 4C multi-request batched prefill (`prefill_span_multi`).
    /// Vision prompts (3D M-RoPE) stay on single-slot prefill.
    pub fn prefill_batch_eligible(&self, has_images: bool) -> bool {
        if has_images {
            return false;
        }
        matches!(&self.stage, QwenTaskStage::Prefill(p) if p.fed < p.tokens.len())
    }
}

/// Outcome of [`Model::step_prefill_batch_tasks`] with per-entry post-processing error isolation (M4).
pub struct QwenPrefillBatchOutcome {
    pub ran_batch: bool,
    pub failed_entries: Vec<(usize, String)>,
    pub need_paged_preempt: bool,
}

/// One active prefill task entry passed to [`Model::step_prefill_batch_tasks`] (Phase 4C).
pub struct QwenPrefillBatchEntry<'a> {
    pub task: &'a mut QwenTask,
    pub cancelled: &'a dyn Fn() -> bool,
    pub on_progress: &'a mut dyn FnMut(usize, usize),
}

/// Per-slot slice plan produced by [`plan_prefill_batch_slices`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillSliceChoice {
    pub entry_idx: usize,
    pub take: usize,
    pub tap_rows: usize,
    pub tap_off: usize,
}

/// Pure multi-request prefill batch planner (Phase 4C):
/// - Caps participants to at most 8 slots (`candidates` holds `(entry_idx, fed, seg_end, total_len)`).
/// - Enforces `sum(take) <= prefill_cap` and `sum(tap_rows) <= tap_cap` (when `dflash2` is active)
///   with zero extra VRAM while packing short segments whole before proportionally capping longer ones.
pub(crate) fn plan_prefill_batch_slices(
    candidates: &[(usize, usize, usize, usize)],
    prefill_cap: usize,
    dflash2: bool,
    tap_cap: usize,
) -> Vec<PrefillSliceChoice> {
    if candidates.len() < 2 || prefill_cap < 2 {
        return Vec::new();
    }
    let k = candidates.len().min(8);
    let chosen = &candidates[..k];
    let seg_lens: Vec<usize> = chosen
        .iter()
        .map(|&(_, fed, seg_end, _)| seg_end.saturating_sub(fed))
        .collect();
    let mut takes = vec![0usize; k];
    let mut rem_budget = prefill_cap;
    let mut active: Vec<usize> = (0..k).filter(|&i| seg_lens[i] > 0).collect();
    while !active.is_empty() && rem_budget > 0 {
        let share = (rem_budget / active.len()).max(1);
        let mut progressed = false;
        let mut next_active = Vec::with_capacity(active.len());
        for &i in &active {
            if rem_budget == 0 {
                break;
            }
            let left = seg_lens[i] - takes[i];
            let add = left.min(share).min(rem_budget);
            takes[i] += add;
            rem_budget -= add;
            if add > 0 {
                progressed = true;
            }
            if takes[i] < seg_lens[i] {
                next_active.push(i);
            }
        }
        if !progressed {
            break;
        }
        active = next_active;
    }

    let tap_for = |fed: usize, take: usize, total_len: usize| -> usize {
        if !dflash2 || take == 0 {
            return 0;
        }
        let win_start = total_len.saturating_sub(crate::dflash2::SLIDING_WINDOW);
        let end = fed + take;
        end.saturating_sub(fed.max(win_start))
    };
    if dflash2 {
        let mut tap_used = 0usize;
        for (i, &(_, fed, _, total_len)) in chosen.iter().enumerate() {
            let t = tap_for(fed, takes[i], total_len);
            if tap_used + t > tap_cap {
                let allowed_tap = tap_cap.saturating_sub(tap_used);
                let win_start = total_len.saturating_sub(crate::dflash2::SLIDING_WINDOW);
                let pre_win = win_start.saturating_sub(fed);
                takes[i] = takes[i].min(pre_win.saturating_add(allowed_tap));
            }
            tap_used += tap_for(fed, takes[i], total_len);
        }
    }

    let mut out = Vec::with_capacity(k);
    let mut tap_off = 0usize;
    for (i, &(entry_idx, fed, _, total_len)) in chosen.iter().enumerate() {
        let take = takes[i];
        if take == 0 {
            continue;
        }
        let tap_rows = tap_for(fed, take, total_len);
        out.push(PrefillSliceChoice { entry_idx, take, tap_rows, tap_off });
        tap_off += tap_rows;
    }
    if out.len() < 2 {
        return Vec::new();
    }
    out
}

struct PreparedE2Slot {
    entry_idx: usize,
    slot: usize,
    position: usize,
    rope_delta: u32,
    row_off: usize,
    rows: Vec<u32>,
    drafts: Vec<u32>,
    proposed: Vec<Vec<(f32, u32)>>,
    kept_pre_probs: Vec<f32>,
    copied: bool,
    medium_copied: bool,
    dflash_ran: bool,
    is_plain: bool,
}

impl Model {
    fn append_slot_commit(&mut self, slot: usize, tokens: &[u32], last_hidden: Vec<f32>) {
        if slot == self.active_slot {
            self.history.extend_from_slice(tokens);
            self.final_hidden = Some(last_hidden);
        } else {
            let meta = &mut self.slot_meta[slot];
            meta.history.extend_from_slice(tokens);
            meta.final_hidden = Some(last_hidden);
        }
        self.draft_note(tokens);
    }

    fn slot_images_empty(&self, slot: usize) -> bool {
        if slot == self.active_slot {
            self.images.is_empty()
        } else {
            self.slot_meta.get(slot).is_none_or(|m| m.images.is_empty())
        }
    }

    fn slot_rope_delta(&self, slot: usize, position: usize) -> u32 {
        let images = if slot == self.active_slot {
            &self.images[..]
        } else {
            self.slot_meta.get(slot).map_or(&[][..], |m| &m.images[..])
        };
        qwen_vision::rope_delta(images, position)
    }

    /// Whether this model supports Phase 4C multi-request batched prefill (`prefill_span_multi`).
    pub fn supports_prefill_batch(&self) -> bool {
        self.supports_e2_batch() && !self.mtp_active()
    }

    /// Phase 4C: Execute one multi-request batched prefill pass across 2..=8 VRAM-resident slots.
    /// Shares HC, dense projections, and Grouped MoE weights once across participating prompts while
    /// updating each slot's own DeltaNet/PLE/Paged-KV/DFlash2 states.
    /// Returns `Ok(QwenPrefillBatchOutcome)` indicating whether a batched pass executed and any
    /// per-slot post-processing errors (isolated so healthy sibling slots continue undisturbed).
    pub fn step_prefill_batch_tasks(
        &mut self,
        entries: &mut [QwenPrefillBatchEntry<'_>],
        active_decode_count: usize,
    ) -> Result<QwenPrefillBatchOutcome> {
        if !self.supports_prefill_batch() || entries.len() < 2 {
            return Ok(QwenPrefillBatchOutcome { ran_batch: false, failed_entries: Vec::new(), need_paged_preempt: false });
        }
        if let Some(failure) = &self.recovery_failure {
            return Err(failure.clone());
        }
        if let Some(failure) = &self.bank_failure {
            return Err(failure.clone());
        }
        self.pipeline_live_for(false)?;

        let prefill_cap = if active_decode_count > 0 {
            self.prefill_batch_size.min(1024).max(2)
        } else {
            self.prefill_batch_size.max(2)
        };
        let dflash2 = self.dflash2_active();
        let tap_cap = crate::dflash2::SLIDING_WINDOW;

        let mut raw_cands: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut seen_slots = HashSet::new();
        for (idx, entry) in entries.iter().enumerate() {
            if (entry.cancelled)() {
                continue;
            }
            let slot = entry.task.slot;
            if !self.slot_images_empty(slot) || !seen_slots.insert(slot) {
                continue;
            }
            if let QwenTaskStage::Prefill(p) = &entry.task.stage {
                if p.fed < p.tokens.len() {
                    // In multi-slot batched prefill (`>= 2` concurrent prompts), skip tiny trailing
                    // `turn`/`step` checkpoints (`at < 256` within `CAPTURE_TAIL` of prompt end) so
                    // short prompts finish in 1 batched prefill pass instead of 2 full 40-layer passes
                    // just to overwrite each other's shared `turn` checkpoint. All `root` checkpoints
                    // and all `>= 256`-token multi-turn checkpoints are preserved intact.
                    let next_stop = p
                        .plan
                        .iter()
                        .find(|(at, kinds)| {
                            *at > p.fed
                                && !(*at < 256
                                    && p.tokens.len().saturating_sub(*at) <= CAPTURE_TAIL
                                    && !kinds.contains(&"root"))
                        })
                        .map(|(at, _)| *at)
                        .unwrap_or(p.tokens.len())
                        .min(p.tokens.len());
                    raw_cands.push((idx, p.fed, next_stop, p.tokens.len()));
                }
            }
        }
        if raw_cands.len() < 2 {
            return Ok(QwenPrefillBatchOutcome { ran_batch: false, failed_entries: Vec::new(), need_paged_preempt: false });
        }

        let mut pre_failed_entries: Vec<(usize, String)> = Vec::new();
        let choices = loop {
            let planned = plan_prefill_batch_slices(&raw_cands, prefill_cap, dflash2, tap_cap);
            if planned.len() < 2 {
                return Ok(QwenPrefillBatchOutcome {
                    ran_batch: false,
                    failed_entries: pre_failed_entries,
                    need_paged_preempt: false,
                });
            }
            if self.paged_kv.is_none() {
                break planned;
            }
            let mut failed_entry = None;
            for ch in &planned {
                let slot = entries[ch.entry_idx].task.slot;
                let QwenTaskStage::Prefill(p) = &entries[ch.entry_idx].task.stage else { continue };
                let needed_end = (p.fed + ch.take).min(self.context);
                match self.ensure_paged_slot_writable(slot, p.fed, needed_end) {
                    Ok(()) => {}
                    Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                        if self.choose_paged_preempt_victim().is_some() {
                            return Ok(QwenPrefillBatchOutcome {
                                ran_batch: false,
                                failed_entries: pre_failed_entries,
                                need_paged_preempt: true,
                            });
                        }
                        failed_entry = Some(ch.entry_idx);
                        break;
                    }
                    Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => {
                        pre_failed_entries.push((ch.entry_idx, msg));
                        failed_entry = Some(ch.entry_idx);
                        break;
                    }
                }
            }
            if let Some(drop_idx) = failed_entry {
                raw_cands.retain(|&(eidx, _, _, _)| eidx != drop_idx);
                if raw_cands.len() < 2 {
                    return Ok(QwenPrefillBatchOutcome {
                        ran_batch: false,
                        failed_entries: pre_failed_entries,
                        need_paged_preempt: false,
                    });
                }
                continue;
            }
            break planned;
        };

        let began = Instant::now();
        let total_steps: usize = choices.iter().map(|c| c.take).sum();
        let hidden = self.weights.shape.hidden;
        let width = self.weights.shape.hc_width();

        let mut all_tokens = Vec::with_capacity(total_steps);
        let mut all_ple = Vec::with_capacity(total_steps * hidden);
        let mut prefill_slots = Vec::with_capacity(choices.len());
        let mut wanted_outputs = 0u64;
        let mut row_off = 0usize;

        for ch in &choices {
            let slot = entries[ch.entry_idx].task.slot;
            self.switch_slot(slot)?;
            let QwenTaskStage::Prefill(p) = &entries[ch.entry_idx].task.stage else {
                return Err("Straydog prefill batch entry left Prefill stage unexpectedly".into());
            };
            let slice = &p.tokens[p.fed..p.fed + ch.take];
            self.prefetch_ple(&p.tokens[..p.fed], slice)?;
            let ple_emb = self.ple_embeddings(slice)?;
            all_tokens.extend_from_slice(slice);
            all_ple.extend_from_slice(&ple_emb);
            let finishes = p.fed + ch.take == p.tokens.len();
            if finishes {
                wanted_outputs += 1;
            }
            prefill_slots.push(crate::gpu::PrefillSlot {
                slot: slot as u32,
                row_off: row_off as u32,
                rows: ch.take as u32,
                position: p.fed as u32,
                tap_off: ch.tap_off as u32,
                tap_rows: ch.tap_rows as u32,
                want_output: u32::from(finishes),
                reserved: 0,
            });
            row_off += ch.take;
        }

        let all_embeds = self.token_embeddings(&all_tokens)?;
        let spans = prefill_spans(&self.group.decoder_spans(1), 4);
        let layers = self.weights.shape.layers;

        self.group
            .prompt_scan(total_steps >= self.chunked_scan_from, total_steps >= self.hc_fused_from)?;
        let run_res: Result<Vec<f32>> = (|| {
            self.group.prefill_embed(0, &all_embeds)?;
            let mut rows_out = Vec::new();
            let mut previous: Option<usize> = None;
            for (index, (first, last)) in spans.into_iter().enumerate() {
                if let Some(prev) = previous {
                    self.group.prefill_handoff(prev, first, total_steps as u64)?;
                }
                previous = Some(last - 1);
                if index == 1 {
                    self.with_operands(Model::ple_operands, |group, operands| {
                        group.prefill_ple_multi("blk.1.", &prefill_slots, &all_ple, operands)
                    })?;
                }
                let out_rows = if last == layers { wanted_outputs } else { 0 };
                let out = self
                    .group
                    .prefill_layers_multi(first, last, &prefill_slots, None, out_rows)?;
                if out_rows > 0 {
                    rows_out = out;
                }
            }
            if dflash2 && choices.iter().any(|c| c.tap_rows > 0) {
                if self.group.parts() {
                    self.group.dflash2_gather_prefill_parts_multi(&prefill_slots, total_steps)?;
                }
                for (ch, ps) in choices.iter().zip(&prefill_slots) {
                    if ch.tap_rows > 0 {
                        let base_pos = u64::from(ps.position) + u64::from(ps.rows) - (ch.tap_rows as u64);
                        self.group
                            .dflash2_ingest_prefill_slot(ps.slot as usize, ch.tap_off, base_pos, ch.tap_rows)?;
                    }
                }
            }
            Ok(rows_out)
        })();
        let clear_res = self.group.prompt_scan(false, false);
        let final_rows = run_res?;
        clear_res?;

        let elapsed_secs = began.elapsed().as_secs_f64();

        let mut out_idx = 0usize;
        let mut failed_entries = pre_failed_entries;
        for ch in &choices {
            let entry = &mut entries[ch.entry_idx];
            let slot = entry.task.slot;
            let finished_row = if let QwenTaskStage::Prefill(p) = &entry.task.stage {
                if p.fed + ch.take == p.tokens.len() {
                    let slice = &final_rows[out_idx * width..(out_idx + 1) * width];
                    out_idx += 1;
                    Some(slice)
                } else {
                    None
                }
            } else {
                None
            };
            if let Err(err) = self.switch_slot(slot) {
                entry.task.stage = QwenTaskStage::Done;
                failed_entries.push((ch.entry_idx, err));
                continue;
            }
            let is_cancelled = (entry.cancelled)();
            if is_cancelled {
                entry.task.stage = QwenTaskStage::Done;
                continue;
            }
            let QwenTaskStage::Prefill(mut prefill) = std::mem::replace(&mut entry.task.stage, QwenTaskStage::Done) else {
                continue;
            };
            let slice_tokens = &prefill.tokens[prefill.fed..prefill.fed + ch.take];
            self.history.extend_from_slice(slice_tokens);
            self.draft_note(slice_tokens);
            prefill.fed += ch.take;
            prefill.prefill_seconds += elapsed_secs;
            (entry.on_progress)(prefill.fed.min(prefill.tokens.len()), prefill.tokens.len());

            let reached_ckpts: Vec<&'static str> = prefill
                .plan
                .iter()
                .filter(|(at, _)| *at == prefill.fed)
                .flat_map(|(_, kinds)| kinds.iter().copied())
                .collect();
            if !reached_ckpts.is_empty() {
                if let Some(row) = finished_row {
                    self.final_hidden = Some(row.to_vec());
                }
                let mut ckpt_err = None;
                for kind in reached_ckpts {
                    if let Err(err) = self.save_checkpoint(kind) {
                        ckpt_err = Some(err);
                        break;
                    }
                }
                if let Some(err) = ckpt_err {
                    failed_entries.push((ch.entry_idx, err));
                    continue;
                }
            }

            if prefill.fed < prefill.tokens.len() {
                prefill.plan.retain(|(pos, _)| *pos > prefill.fed);
                entry.task.stage = QwenTaskStage::Prefill(prefill);
                continue;
            }

            let Some(row) = finished_row else {
                failed_entries.push((ch.entry_idx, "Straydog prefill batch missing final hidden row".into()));
                continue;
            };
            self.final_hidden = Some(row.to_vec());
            std::mem::swap(&mut self.last_metrics, &mut entry.task.metrics);
            std::mem::swap(&mut self.mark_at, &mut entry.task.mark_at);
            let transition_res: Result<()> = (|| {
                if let Some((root, _)) = prefill.plan.iter().rev().find(|(_, kinds)| kinds.contains(&"root")) {
                    self.last_metrics.insert("root_checkpoint".into(), json!(root));
                    self.last_metrics
                        .insert("root_digest".into(), json!(crate::prefix::tokens_digest(&prefill.tokens[..*root])));
                }
                let elapsed = prefill.prefill_seconds.max(1e-9);
                self.last_metrics.insert("prefill_seconds".into(), json!(prefill.prefill_seconds));
                self.last_metrics.insert(
                    "prefill_tokens_per_second".into(),
                    json!((prefill.tokens.len() - prefill.reused) as f64 / elapsed),
                );
                self.set_rope_delta(self.history.len())?;
                let logits = self.head_logits(row, false)?;
                self.assist_request();
                self.mark_at = if entry.task.checkpoint && self.reply_marks {
                    self.history.len() + MARK_EVERY
                } else {
                    usize::MAX
                };
                entry.task.stage = if self.speculative > 0 {
                    QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                        logits: Some(logits),
                        hand: None,
                        ngrams: None,
                        copy_policy: None,
                    })
                } else {
                    QwenTaskStage::Decode(QwenDecodeInner::Plain(QwenPlainDecodeState {
                        generated: Generated::new(VOCABULARY),
                        logits,
                        next_token: None,
                        pending_emitted: false,
                        produced: 0,
                        pending_assist: None,
                    }))
                };
                Ok(())
            })();
            std::mem::swap(&mut self.mark_at, &mut entry.task.mark_at);
            std::mem::swap(&mut self.last_metrics, &mut entry.task.metrics);
            if let Err(err) = transition_res {
                entry.task.stage = QwenTaskStage::Done;
                failed_entries.push((ch.entry_idx, err));
            }
        }

        Ok(QwenPrefillBatchOutcome { ran_batch: true, failed_entries, need_paged_preempt: false })
    }

    /// Execute one E2 Continuous Slot Batching decode round across up to `VERIFY_ROWS` (= 8)
    /// eligible concurrent `QwenTask`s on VRAM-resident slots (`self.supports_e2_batch()`).
    ///
    /// Guarantees:
    /// - Plain `END_TOKENS` pre-checked BEFORE emitting any token; `< 2` survivors cleanly fall
    ///   back to E1 (`ran_batch == false`) with zero double-emits and zero dropped tokens.
    /// - Per-slot `sample_seed`, `last_metrics`, and `mark_at` swapped BEFORE drafting & sampling.
    /// - Participants sorted canonically by ascending `slot` ID before GPU batch submission.
    /// - Full-batch abort + clean VRAM slot reset on any failure between `verify_batch_queue(0, 1)`
    ///   and first commit; single-slot abort + reset on per-slot non-fatal sampling failure without
    ///   disturbing sibling slots.
    /// - Never pollutes `self.dflash2_policy` or `self.pass_seconds` (preserves `N == 1` purity).
    pub fn step_batch_tasks(
        &mut self,
        entries: &mut [QwenBatchEntry<'_>],
        rr_cursor: usize,
    ) -> Result<QwenBatchResult> {
        let batch_started = Instant::now();
        let ple_before = self.weights.row_counts(PLE_TABLE).unwrap_or_default();
        let saved_profile = self.profile.take();
        self.profile = saved_profile.as_ref().map(|p| Profile::new(p.every));
        let saved_ple_wait = std::mem::replace(&mut self.ple_wait, 0.0);

        let res = self.step_batch_tasks_inner(entries, rr_cursor);

        let batch_profile = std::mem::replace(&mut self.profile, saved_profile);
        let batch_ple_wait = std::mem::replace(&mut self.ple_wait, saved_ple_wait);
        let batch_elapsed = batch_started.elapsed().as_secs_f64();
        let ple_after = self.weights.row_counts(PLE_TABLE).unwrap_or_default();
        let ple_delta = (
            ple_after.0.saturating_sub(ple_before.0),
            ple_after.1.saturating_sub(ple_before.1),
            ple_after.2.saturating_sub(ple_before.2),
        );

        match res {
            Ok((batch, participant_rows)) => {
                if batch.ran_batch && !participant_rows.is_empty() {
                    let total_rows: usize = participant_rows.iter().map(|&(_, r)| r).sum();
                    if total_rows > 0 {
                        let (mut rem0, mut rem1, mut rem2) = ple_delta;
                        let last_pos = participant_rows.len() - 1;
                        for (pos, &(idx, rows_fed)) in participant_rows.iter().enumerate() {
                            let share = rows_fed as f64 / total_rows as f64;
                            let state = &mut entries[idx].task.profile_state;
                            let (p0, p1, p2) = if pos == last_pos {
                                (rem0, rem1, rem2)
                            } else {
                                let d0 = (((ple_delta.0 as f64) * share).round() as u64).min(rem0);
                                let d1 = (((ple_delta.1 as f64) * share).round() as u64).min(rem1);
                                let d2 = (((ple_delta.2 as f64) * share).round() as u64).min(rem2);
                                rem0 -= d0;
                                rem1 -= d1;
                                rem2 -= d2;
                                (d0, d1, d2)
                            };
                            state.ple_acc.0 = state.ple_acc.0.saturating_add(p0);
                            state.ple_acc.1 = state.ple_acc.1.saturating_add(p1);
                            state.ple_acc.2 = state.ple_acc.2.saturating_add(p2);
                            state.ple_wait += batch_ple_wait * share;
                            if let (Some(dst), Some(src)) = (state.profile.as_mut(), batch_profile.as_ref()) {
                                dst.merge_scaled(src, rows_fed, batch_elapsed, share);
                            }
                        }
                    }
                }
                for (entry, outcome) in entries.iter_mut().zip(&batch.outcomes) {
                    match outcome {
                        QwenBatchTaskOutcome::Done => entry.task.finalize_profile(self, true),
                        QwenBatchTaskOutcome::Failed(_) => entry.task.finalize_profile(self, false),
                        QwenBatchTaskOutcome::Skipped | QwenBatchTaskOutcome::Continue => {}
                    }
                }
                Ok(batch)
            }
            Err(err) => {
                for entry in entries.iter_mut() {
                    if matches!(entry.task.stage, QwenTaskStage::Done) {
                        entry.task.finalize_profile(self, false);
                    }
                }
                Err(err)
            }
        }
    }

    fn step_batch_tasks_inner(
        &mut self,
        entries: &mut [QwenBatchEntry<'_>],
        rr_cursor: usize,
    ) -> Result<(QwenBatchResult, Vec<(usize, usize)>)> {
        let mut outcomes: Vec<QwenBatchTaskOutcome> = (0..entries.len())
            .map(|_| QwenBatchTaskOutcome::Skipped)
            .collect();
        if !self.supports_e2_batch() || entries.len() < 2 {
            return Ok((QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: false }, Vec::new()));
        }
        if let Some(failure) = &self.recovery_failure {
            return Err(failure.clone());
        }
        if let Some(failure) = &self.bank_failure {
            return Err(failure.clone());
        }
        // Phase 0: Filter eligible tasks and pre-check Plain `END_TOKENS` BEFORE any emit (Design §4 P1-A).
        let mut eligible = Vec::with_capacity(entries.len());
        let mut seen_slots = HashSet::with_capacity(entries.len());
        for (idx, entry) in entries.iter_mut().enumerate() {
            if (entry.cancelled)() {
                continue;
            }
            let slot = entry.task.slot;
            if !self.slot_images_empty(slot) || seen_slots.contains(&slot) {
                continue;
            }
            match &mut entry.task.stage {
                QwenTaskStage::Decode(QwenDecodeInner::Speculative { hand: Some(hand), .. }) => {
                    if hand.produced >= entry.task.max_new {
                        entry.task.stage = QwenTaskStage::Done;
                        outcomes[idx] = QwenBatchTaskOutcome::Done;
                        continue;
                    }
                    seen_slots.insert(slot);
                    eligible.push(idx);
                }
                QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) => {
                    if entry.constraint.is_some() || st.next_token.is_none() {
                        continue;
                    }
                    if !st.pending_emitted {
                        let tok = st.next_token.unwrap();
                        if END_TOKENS.contains(&tok) || st.produced >= entry.task.max_new {
                            entry.task.stage = QwenTaskStage::Done;
                            outcomes[idx] = QwenBatchTaskOutcome::Done;
                            continue;
                        }
                    } else if st.produced >= entry.task.max_new {
                        entry.task.stage = QwenTaskStage::Done;
                        outcomes[idx] = QwenBatchTaskOutcome::Done;
                        continue;
                    }
                    seen_slots.insert(slot);
                    eligible.push(idx);
                }
                _ => {}
            }
        }
        if eligible.len() < 2 {
            return Ok((QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: false }, Vec::new()));
        }

        let e2_max_rows = self.e2_verify_rows();

        // Phase 1: Select up to 8 participants, emit pending Plain tokens, and re-verify `>= 2`.
        let initial_selected = select_e2_participants(&eligible, rr_cursor, e2_max_rows);
        let mut surviving_indices = Vec::with_capacity(initial_selected.len());
        for &(idx, _) in &initial_selected {
            let entry = &mut entries[idx];
            if let QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) = &mut entry.task.stage {
                if !st.pending_emitted {
                    let tok = st.next_token.unwrap();
                    // Claude Note #6: insert into `generated` for presence_penalty parity with Solo.
                    st.generated.insert(tok);
                    if entry.task.metrics.get("ttft_seconds").is_none_or(Value::is_null) {
                        entry.task.metrics.insert(
                            "ttft_seconds".into(),
                            json!(entry.task.started.elapsed().as_secs_f64()),
                        );
                    }
                    let gen = entry.task.metrics.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0) + 1;
                    entry.task.metrics.insert("generated_tokens".into(), json!(gen));
                    st.produced += 1;
                    st.pending_emitted = true;
                    (entry.on_token)(tok);
                }
                if st.produced >= entry.task.max_new || (entry.cancelled)() {
                    entry.task.stage = QwenTaskStage::Done;
                    outcomes[idx] = QwenBatchTaskOutcome::Done;
                    continue;
                }
            }
            // Context bound pre-check (before drafting) so Phase 2 cannot drop below 2 mid-draft.
            let held_len = self.held_slot(entry.task.slot).len();
            if held_len + 1 > self.context {
                entry.task.stage = QwenTaskStage::Done;
                outcomes[idx] = QwenBatchTaskOutcome::Failed(
                    "Straydog prompt plus output exceeds the allocated context".into(),
                );
                continue;
            }
            surviving_indices.push(idx);
        }
        if surviving_indices.len() < 2 {
            // Any surviving Plain task keeps `pending_emitted = true` so E1 runs forward without re-emitting.
            return Ok((QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: false }, Vec::new()));
        }
        // Convergent per-slot Paged KV pre-check: dropping a slot can increase surviving slots'
        // `slot_cap` on re-selection, so loop until every selected participant's CoW & page
        // allocation succeeds. On `PagedWriteError::Exhausted`, request Host Park preemption.
        let selected = loop {
            let candidate = select_e2_participants(&surviving_indices, rr_cursor, e2_max_rows);
            if candidate.len() < 2 {
                return Ok((QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: false }, Vec::new()));
            }
            if self.paged_kv.is_none() {
                break candidate;
            }
            let mut failed_idx = None;
            for &(idx, slot_cap) in &candidate {
                let slot = entries[idx].task.slot;
                let held_len = self.held_slot(slot).len();
                let needed_end = held_len.saturating_add(slot_cap).min(self.context);
                match self.ensure_paged_slot_writable(slot, held_len, needed_end) {
                    Ok(()) => {}
                    Err(crate::paged_kv::PagedWriteError::Exhausted) => {
                        if self.choose_paged_preempt_victim().is_some() {
                            return Ok((
                                QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: true },
                                Vec::new(),
                            ));
                        }
                        failed_idx = Some(idx);
                        break;
                    }
                    Err(crate::paged_kv::PagedWriteError::Invalid(msg)) => {
                        entries[idx].task.stage = QwenTaskStage::Done;
                        outcomes[idx] = QwenBatchTaskOutcome::Failed(msg);
                        failed_idx = Some(idx);
                        break;
                    }
                }
            }
            if let Some(drop_idx) = failed_idx {
                surviving_indices.retain(|&i| i != drop_idx);
                if surviving_indices.len() < 2 {
                    return Ok((QwenBatchResult { ran_batch: false, outcomes, need_paged_preempt: false }, Vec::new()));
                }
                continue;
            }
            break candidate;
        };

        // Start timing BEFORE per-slot drafting so `decode_seconds` matches E1 apples-to-apples.
        let batch_started = Instant::now();

        // Phase 2: Two-stage drafting:
        //   Stage 1: Switch per slot, handle Plain / n-gram copy / MTP / paused DFlash2 directly,
        //            and collect active DFlash2 requests (`ensure_kv` + `protect` + `noise` in slot context).
        //   Stage 2: If >= 2 DFlash2 slots fit within `VERIFY_ROWS` (<= 8), execute a single batched
        //            GPU denoiser + lm_head pass (`draft_dflash2_batch_gpu`), then distribute & select
        //            per slot with full slot-context isolation; otherwise run serial `draft_dflash2_readonly`.
        struct DFlash2BatchReq {
            entry_idx: usize,
            slot: usize,
            position: usize,
            rope_delta: u32,
            token: u32,
            block_size: usize,
            limit: usize,
            suppression: Option<Suppression>,
        }
        enum Stage1Outcome {
            Ready(PreparedE2Slot),
            DFlash2(DFlash2BatchReq),
        }

        // Fast path when VRAM slots + DFlash2 are active and no legacy `parked` / pending KV
        // migration exists: Stage 1 reads `held_slot(slot)` directly with ZERO GPU `switch_slot`
        // round-trips (eliminating 8x `sd_qwen_select_slot` + HashMap rebuilds per E2 round).
        let fast_no_switch =
            self.vram_slots >= 2 && self.dflash2_active() && self.parked.is_none() && !self.kv_place_pending;
        let mut participants: Vec<PreparedE2Slot> = Vec::with_capacity(selected.len());
        let mut dflash_reqs: Vec<DFlash2BatchReq> = Vec::new();
        for &(idx, slot_cap) in &selected {
            let slot = entries[idx].task.slot;
            if !fast_no_switch {
                self.switch_slot(slot)?;
            }
            let saved_seed = self.sample_seed;
            self.sample_seed = entries[idx].task.seed;
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);

            let stage1_res: Result<Stage1Outcome> = (|| {
                let entry = &mut entries[idx];
                let position = self.held_slot(slot).len();
                let rope_delta = self.slot_rope_delta(slot, position);
                match &mut entry.task.stage {
                    QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) => {
                        let token = st.next_token.ok_or("Straydog plain E2 missing pending token")?;
                        Ok(Stage1Outcome::Ready(PreparedE2Slot {
                            entry_idx: idx,
                            slot,
                            position,
                            rope_delta,
                            row_off: 0,
                            rows: vec![token],
                            drafts: Vec::new(),
                            proposed: Vec::new(),
                            kept_pre_probs: Vec::new(),
                            copied: false,
                            medium_copied: false,
                            dflash_ran: false,
                            is_plain: true,
                        }))
                    }
                    QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                        hand: Some(hand),
                        ngrams,
                        copy_policy,
                        ..
                    }) => {
                        let ng = ngrams.get_or_insert_with(|| {
                            let mut n = Ngrams::new();
                            n.extend(self.held_slot(slot));
                            n
                        });
                        let pass_rows = self.pass_rows();
                        let pol = copy_policy.get_or_insert_with(|| Policy::new(pass_rows));
                        let token = hand.token;
                        ng.push(token);

                        let open = entry.constraint.as_deref().is_none_or(Constraint::takes_drafts);
                        let rem_gen = entry.task.max_new.saturating_sub(hand.produced + 1);
                        let rem_ctx = self.context.saturating_sub(position + 1);
                        let cap_drafts = slot_cap.saturating_sub(1);
                        let limit = if !open {
                            0
                        } else {
                            self.drafts.min(self.speculative).min(rem_gen).min(rem_ctx).min(cap_drafts)
                        };
                        let copy_limit = if !open || self.pipeline.no_copy() {
                            0
                        } else {
                            self.copy_drafts.min(rem_gen).min(rem_ctx).min(cap_drafts)
                        };
                        let (copy, matched) = ng.propose(copy_limit);
                        let mut medium_copied = false;
                        let qwen4_full = self.dflash2_active()
                            && self.weights.shape.model == crate::bundle::QWEN4
                            && !self.partial;
                        let width = if self.dflash2_active() {
                            if matched >= crate::drafts::QWEN_LONG_MATCH {
                                pol.width_qwen_dflash(matched, copy_limit, qwen4_full).min(copy.len())
                            } else if qwen4_full
                                && matched >= crate::drafts::QWEN_MEDIUM_MATCH
                                && !pol.is_resting()
                                && self.medium_copy_policy.should_copy_qwen_medium_for(
                                    matched,
                                    self.e2_dflash2_policy.dflash_ms_per_tok_per_seat(),
                                    true,
                                )
                            {
                                let w = pol.width_qwen(matched, copy_limit).min(copy.len());
                                medium_copied = w > 0;
                                w
                            } else {
                                0
                            }
                        } else if matched >= LONG_MATCH {
                            pol.width(matched).min(copy.len())
                        } else {
                            0
                        };
                        let width = entry.constraint.as_deref().map_or(width, |h| h.allowed_prefix(&copy[..width]));
                        let copied = width > 0;
                        if !copied {
                            medium_copied = false;
                        }
                        let suppression = entry.constraint.as_deref().and_then(Constraint::suppression).cloned();

                        if !copied && self.dflash2_active() {
                            if limit > 0 && self.dflash2_policy.should_draft_readonly() {
                                let block_size = (limit + 1).min(crate::dflash2::BLOCK_SIZE);
                                let target_end = (position + block_size).min(self.context);
                                if fast_no_switch {
                                    // Phase 1 already called `ensure_paged_slot_writable(slot, position, position + slot_cap)`
                                    // and `block_size <= slot_cap`; verify allocated `kv_capacity` bound directly.
                                    if target_end > self.kv_capacity {
                                        return Err("Straydog prompt plus output exceeds the allocated context".into());
                                    }
                                } else {
                                    self.ensure_kv(target_end)?;
                                    self.protect(position, position + block_size)?;
                                }
                                return Ok(Stage1Outcome::DFlash2(DFlash2BatchReq {
                                    entry_idx: idx,
                                    slot,
                                    position,
                                    rope_delta,
                                    token,
                                    block_size,
                                    limit,
                                    suppression,
                                }));
                            }
                            let rows = vec![token];
                            return Ok(Stage1Outcome::Ready(PreparedE2Slot {
                                entry_idx: idx,
                                slot,
                                position,
                                rope_delta,
                                row_off: 0,
                                rows,
                                drafts: Vec::new(),
                                proposed: Vec::new(),
                                kept_pre_probs: Vec::new(),
                                copied: false,
                                medium_copied: false,
                                dflash_ran: false,
                                is_plain: false,
                            }));
                        }

                        // Claude Note #1: ALWAYS call MTP `draft(limit=0)` when `copied` or `limit == 0`
                        // so MTP KV stays caught up across rounds.
                        let (drafts, proposed) = if copied {
                            if !self.dflash2_active() {
                                self.draft(
                                    &hand.mtp_hidden,
                                    &hand.mtp_tokens,
                                    hand.mtp_position,
                                    0,
                                    &entry.task.sampling,
                                    &mut entry.task.rng,
                                    suppression,
                                )?;
                            }
                            (copy[..width].to_vec(), Vec::new())
                        } else {
                            self.draft(
                                &hand.mtp_hidden,
                                &hand.mtp_tokens,
                                hand.mtp_position,
                                limit,
                                &entry.task.sampling,
                                &mut entry.task.rng,
                                suppression,
                            )?
                        };
                        let (drafts, proposed) = match entry.constraint.as_deref().filter(|_| !copied) {
                            Some(held) => {
                                let taken = if proposed.is_empty() {
                                    held.allowed_prefix(&drafts)
                                } else {
                                    held.open_prefix(&drafts)
                                };
                                (drafts[..taken].to_vec(), proposed[..taken.min(proposed.len())].to_vec())
                            }
                            None => (drafts, proposed),
                        };
                        let rows: Vec<u32> = std::iter::once(token).chain(drafts.iter().copied()).collect();
                        Ok(Stage1Outcome::Ready(PreparedE2Slot {
                            entry_idx: idx,
                            slot,
                            position,
                            rope_delta,
                            row_off: 0,
                            rows,
                            drafts,
                            proposed,
                            kept_pre_probs: Vec::new(),
                            copied,
                            medium_copied,
                            dflash_ran: false,
                            is_plain: false,
                        }))
                    }
                    _ => Err("Straydog E2 participant left Decode stage unexpectedly".into()),
                }
            })();

            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            self.sample_seed = saved_seed;
            match stage1_res? {
                Stage1Outcome::Ready(p) => participants.push(p),
                Stage1Outcome::DFlash2(req) => dflash_reqs.push(req),
            }
        }

        // Stage 2: Execute collected DFlash2 requests (batched when 2..=8 slots fit in VERIFY_ROWS, else serial).
        let active_seats_total = selected.len();
        let dflash_slots_executed = dflash_reqs.len();
        let mut e2_dflash_seconds = 0.0f64;
        if !dflash_reqs.is_empty() {
            let dflash_started = Instant::now();
            let dflash_total_rows: usize = dflash_reqs.iter().map(|r| r.block_size).sum();
            let dflash_total_pairs: usize = dflash_reqs.iter().map(|r| r.block_size.div_ceil(2)).sum();
            if dflash_reqs.len() >= 2
                && dflash_reqs.len() <= crate::gpu::DFLASH2_BATCH_MAX_SLOTS
                && dflash_total_rows <= self.e2_verify_rows()
                && dflash_total_pairs <= crate::gpu::DFLASH2_BATCH_MAX_PAIRS
            {
                let hidden_dim = self.weights.shape.hidden;
                let anchors: Vec<u32> = dflash_reqs.iter().map(|r| r.token).collect();
                let anchor_embs = self.token_embeddings(&anchors)?;
                let mask_emb = self.dflash2_mask_embedding()?;
                let mut batch_descs = Vec::with_capacity(dflash_reqs.len());
                let mut noise_all = Vec::with_capacity(dflash_total_rows * hidden_dim);
                for (i, req) in dflash_reqs.iter().enumerate() {
                    batch_descs.push(crate::gpu::DFlash2BatchSlot {
                        slot: req.slot as u64,
                        start_pos: req.position as u64,
                        block_size: req.block_size as u64,
                    });
                    noise_all.extend_from_slice(&anchor_embs[i * hidden_dim..(i + 1) * hidden_dim]);
                    for _ in 1..req.block_size {
                        noise_all.extend_from_slice(mask_emb);
                    }
                }
                let mut gpu_clock = Instant::now();
                let (all_h_proj, all_top_k) = self.draft_dflash2_batch_gpu(&batch_descs, &noise_all)?;
                self.phase("draft: dflash2", &mut gpu_clock);

                let seat_stopper = (!self.partial).then(|| self.e2_dflash2_policy.step_stopper(active_seats_total));

                // Build disjoint mutable borrows into `entries` (all `req.entry_idx` are unique via `seen_slots`).
                let mut sel_clock = Instant::now();
                let mut entry_slots: Vec<Option<&mut QwenBatchEntry<'_>>> =
                    entries.iter_mut().map(Some).collect();
                let mut gamma_off = 0usize;
                let mut seat_inputs = Vec::with_capacity(dflash_reqs.len());
                for req in &mut dflash_reqs {
                    let gamma = req.block_size - 1;
                    let h_slice = &all_h_proj
                        [gamma_off * crate::dflash2::SELECTOR_RANK..(gamma_off + gamma) * crate::dflash2::SELECTOR_RANK];
                    let top_slice = &all_top_k[gamma_off..gamma_off + gamma];
                    gamma_off += gamma;
                    let entry = entry_slots[req.entry_idx]
                        .take()
                        .ok_or("Straydog E2 DFlash2 duplicate entry index")?;
                    let QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                        hand: Some(hand),
                        ..
                    }) = &entry.task.stage
                    else {
                        return Err("Straydog E2 DFlash2 participant left Decode stage unexpectedly".into());
                    };
                    seat_inputs.push(super::dflash2::E2DFlash2SelectSeat {
                        anchor: req.token,
                        h_proj: h_slice,
                        top_k: top_slice,
                        sampling: &entry.task.sampling,
                        rng: &mut entry.task.rng,
                        generated: &hand.generated,
                        seed: entry.task.seed,
                        position: req.position as u64,
                        suppression: req.suppression.take(),
                    });
                }
                let selected_drafts = self.select_dflash2_drafts_batch(&mut seat_inputs, seat_stopper)?;
                drop(seat_inputs);
                drop(entry_slots);
                self.phase("draft: selector", &mut sel_clock);

                for (req, (drafts, proposed, mut kept_pre_probs)) in dflash_reqs.into_iter().zip(selected_drafts) {
                    let idx = req.entry_idx;
                    let pre_constraint_len = drafts.len();
                    let (drafts, proposed) = match entries[idx].constraint.as_deref() {
                        Some(held) => {
                            let taken = if proposed.is_empty() {
                                held.allowed_prefix(&drafts)
                            } else {
                                held.open_prefix(&drafts)
                            };
                            (drafts[..taken].to_vec(), proposed[..taken.min(proposed.len())].to_vec())
                        }
                        None => (drafts, proposed),
                    };
                    if drafts.len() < pre_constraint_len {
                        kept_pre_probs.clear();
                    } else {
                        kept_pre_probs.truncate(drafts.len());
                    }
                    let rows: Vec<u32> = std::iter::once(req.token).chain(drafts.iter().copied()).collect();
                    participants.push(PreparedE2Slot {
                        entry_idx: idx,
                        slot: req.slot,
                        position: req.position,
                        rope_delta: req.rope_delta,
                        row_off: 0,
                        rows,
                        drafts,
                        proposed,
                        kept_pre_probs,
                        copied: false,
                        medium_copied: false,
                        dflash_ran: true,
                        is_plain: false,
                    });
                }
            } else {
                // Serial fallback (1 DFlash2 slot or total_rows > VERIFY_ROWS):
                // MUST switch_slot(req.slot) + swap per-slot context before draft_dflash2_readonly.
                for req in dflash_reqs {
                    let idx = req.entry_idx;
                    self.switch_slot(req.slot)?;
                    let saved_seed = self.sample_seed;
                    self.sample_seed = entries[idx].task.seed;
                    std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
                    std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);

                    let seat_stopper = (!self.partial).then(|| self.e2_dflash2_policy.step_stopper(active_seats_total));
                    let serial_res: Result<PreparedE2Slot> = (|| {
                        let entry = &mut entries[idx];
                        let QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                            hand: Some(hand),
                            ..
                        }) = &entry.task.stage
                        else {
                            return Err("Straydog E2 DFlash2 participant left Decode stage unexpectedly".into());
                        };
                        let (drafts, proposed, mut kept_pre_probs) = self.draft_dflash2_readonly(
                            req.token,
                            req.limit,
                            &entry.task.sampling,
                            &mut entry.task.rng,
                            &hand.generated,
                            req.position as u64,
                            req.suppression,
                            seat_stopper,
                        )?;
                        let pre_constraint_len = drafts.len();
                        let (drafts, proposed) = match entry.constraint.as_deref() {
                            Some(held) => {
                                let taken = if proposed.is_empty() {
                                    held.allowed_prefix(&drafts)
                                } else {
                                    held.open_prefix(&drafts)
                                };
                                (drafts[..taken].to_vec(), proposed[..taken.min(proposed.len())].to_vec())
                            }
                            None => (drafts, proposed),
                        };
                        if drafts.len() < pre_constraint_len {
                            kept_pre_probs.clear();
                        } else {
                            kept_pre_probs.truncate(drafts.len());
                        }
                        let rows: Vec<u32> = std::iter::once(req.token).chain(drafts.iter().copied()).collect();
                        Ok(PreparedE2Slot {
                            entry_idx: idx,
                            slot: req.slot,
                            position: req.position,
                            rope_delta: req.rope_delta,
                            row_off: 0,
                            rows,
                            drafts,
                            proposed,
                            kept_pre_probs,
                            copied: false,
                            medium_copied: false,
                            dflash_ran: true,
                            is_plain: false,
                        })
                    })();

                    std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);
                    std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
                    self.sample_seed = saved_seed;
                    participants.push(serial_res?);
                }
            }
            e2_dflash_seconds = dflash_started.elapsed().as_secs_f64();
        }

        // Phase 3: Canonical ascending `slot` sort + shared E2 GPU forward pass (Design §3.2).
        participants.sort_by_key(|p| p.slot);
        let mut total_rows = 0usize;
        let mut batch_slots = Vec::with_capacity(participants.len());
        let mut all_tokens = Vec::with_capacity(e2_max_rows);
        let mut all_ple_indices = Vec::with_capacity(e2_max_rows);
        for p in &mut participants {
            p.row_off = total_rows;
            batch_slots.push(crate::gpu::BatchSlot {
                slot: p.slot as u32,
                row_off: p.row_off as u32,
                rows: p.rows.len() as u32,
                position: p.position as u32,
                rope_delta: p.rope_delta,
            });
            all_tokens.extend_from_slice(&p.rows);
            // Slot-specific trigram PLE indices using ONLY the 2-token history tail (zero history clone!).
            let hist = self.held_slot(p.slot);
            let tail = &hist[hist.len().saturating_sub(2)..];
            all_ple_indices.extend(self.ple_indices(tail, &p.rows)?);
            total_rows += p.rows.len();
        }
        // Single batched PLE prefetch overlaps with `token_embeddings` and layer 0 GPU execution.
        self.weights.prefetch_rows(PLE_TABLE, &all_ple_indices)?;
        let head_specs: Vec<(&Sampling, bool)> = participants
            .iter()
            .map(|p| (&entries[p.entry_idx].task.sampling, entries[p.entry_idx].constraint.is_some()))
            .collect();
        let (head_sampling, head_top, head_inv_temp) = plan_batch_head_read(&head_specs);
        let hidden_in = tile(&self.token_embeddings(&all_tokens)?, self.weights.shape);

        crate::progress::touch();
        let layers = self.weights.shape.layers;
        let last = layers - 1;

        let e2_ple_before = self.ple_wait;
        // Any failure from `verify_batch_queue(0, 1)` through `output_head_chained` MUST abort every
        // participating slot so `d.batch_pending_mask` returns to 0 cleanly even on partial TP=2 failure (Design §3.2 #4).
        let forward_res: Result<(Vec<i32>, Option<Scores>, Vec<f32>, Vec<f32>)> = (|| {
            let mut ph_clock = Instant::now();
            // Layer 0 (`begin == 0` arms `d.batch_pending_mask` on GPUs).
            self.group.verify_batch_queue(0, 1, &batch_slots, Some(&hidden_in))?;
            self.phase("verify: first layer", &mut ph_clock);
            if FAIL_NEXT_E2_PLE.swap(false, std::sync::atomic::Ordering::SeqCst) {
                return Err(format!("injected E2 PLE failure {}", crate::rows::ROW_READ_REFUSED));
            }
            let ple_started = Instant::now();
            let all_ple = self.weights.rows(PLE_TABLE, &all_ple_indices)?;
            self.ple_wait += ple_started.elapsed().as_secs_f64();
            self.phase("verify: PLE rows wait", &mut ph_clock);
            self.with_operands(Model::ple_operands, |group, operands| {
                group.ple_front_batch("blk.1.", &batch_slots, &all_ple, operands)
            })?;
            self.phase("verify: PLE layer", &mut ph_clock);
            self.group.verify_batch_queue(1, layers, &batch_slots, None)?;
            self.phase("verify: layers (queued)", &mut ph_clock);
            let ((targets, scores, _), hidden) = self.with_operands(Model::head_operands, |group, operands| {
                group.output_head_chained(operands, last, total_rows, head_sampling, head_top, false, head_inv_temp)
            })?;
            self.phase("verify: head", &mut ph_clock);
            Ok((targets, scores, hidden, all_ple))
        })();

        let (targets, mut scores, hidden, all_ple) = match forward_res {
            Ok(res) => res,
            Err(err) => {
                for p in &participants {
                    let _ = self.group.verify_batch_abort(0, layers, p.slot);
                    if let Err(reset_err) = self.reset_vram_slot(p.slot) {
                        return Err(format!(
                            "E2 batch reset failed for slot {}: {reset_err} (after: {err})",
                            p.slot
                        ));
                    }
                    entries[p.entry_idx].task.stage = QwenTaskStage::Done;
                    outcomes[p.entry_idx] = QwenBatchTaskOutcome::Failed(err.clone());
                }
                let participant_rows: Vec<(usize, usize)> = participants.iter().map(|p| (p.entry_idx, p.rows.len())).collect();
                return Ok((QwenBatchResult { ran_batch: true, outcomes, need_paged_preempt: false }, participant_rows));
            }
        };
        let batch_seconds = batch_started.elapsed().as_secs_f64();
        let e2_ple_wait = (self.ple_wait - e2_ple_before).max(0.0);
        let participant_rows: Vec<(usize, usize)> = participants.iter().map(|p| (p.entry_idx, p.rows.len())).collect();
        let mut e2_seat_obs: Vec<(usize, usize)> = Vec::with_capacity(participants.len());
        let mut e2_dflash_emitted = 0usize;

        // Phase 4: Step 4a per-slot sampling (isolated abort on error), Step 4b single batched GPU
        // commit (`verify_batch_commit_many` + 0-recompute `ple_replay_batch` + `dflash2_ingest_verify_batch`),
        // Step 4c per-slot authoritative host metadata & token emission.
        struct SampledE2Slot {
            p_idx: usize,
            accepted: usize,
            following: u32,
            kept: usize,
            emitted: Vec<u32>,
            ended: bool,
        }
        let hc_w = self.weights.shape.hc_width();
        let mut p4_clock = Instant::now();
        let mut sampled: Vec<SampledE2Slot> = Vec::with_capacity(participants.len());
        for (p_idx, p) in participants.iter().enumerate() {
            let idx = p.entry_idx;
            let row_off = p.row_off;
            let rows_fed = p.rows.len();
            let slot_targets = &targets[row_off..row_off + rows_fed];
            let slot_hidden = &hidden[row_off * hc_w..(row_off + rows_fed) * hc_w];

            let saved_seed = self.sample_seed;
            self.sample_seed = entries[idx].task.seed;
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);

            let sample_res: Result<(usize, u32)> = (|| {
                let entry = &mut entries[idx];
                let sampling = &entry.task.sampling;
                let rng = &mut entry.task.rng;
                let generated: &mut Generated = match &mut entry.task.stage {
                    QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) => &mut st.generated,
                    QwenTaskStage::Decode(QwenDecodeInner::Speculative { hand: Some(hand), .. }) => {
                        &mut hand.generated
                    }
                    _ => return Err("Straydog E2 participant stage mismatch during sampling".into()),
                };
                if !sampling.needs_logits() && entry.constraint.is_none() {
                    return Ok(Self::accept(
                        &p.drafts,
                        &p.proposed,
                        slot_targets,
                        None,
                        sampling,
                        generated,
                        rng,
                    ));
                }
                if let Some(held) = entry.constraint.as_deref_mut() {
                    if let Some(Scores::Logits(all_logits)) = scores.as_mut() {
                        let slice = &mut all_logits[row_off * VOCABULARY..(row_off + rows_fed) * VOCABULARY];
                        return held.accept_rows(&p.drafts, &p.proposed, slice, VOCABULARY, sampling, generated, rng);
                    }
                    let full = self.verified_full_scores(slot_hidden)?;
                    let Scores::Logits(mut full_logits) = full else {
                        return Err("Straydog verification head returned no full logits".into());
                    };
                    return held.accept_rows(&p.drafts, &p.proposed, &mut full_logits, VOCABULARY, sampling, generated, rng);
                }
                // Unconstrained sampling path (`TopZ` / `Top` / `Logits`).
                if let Some(read_p) = sampling.target_read_top_p() {
                    if let Some(Scores::TopZ { rows: top_rows, totals }) = scores.as_ref() {
                        let sliced_rows: Vec<Vec<(f32, u32)>> = top_rows[row_off..row_off + rows_fed]
                            .iter()
                            .map(|r| r[..r.len().min(read_p)].to_vec())
                            .collect();
                        let sliced_totals = &totals[row_off..row_off + rows_fed];
                        let certified = if !p.drafts.is_empty() && p.proposed.len() == p.drafts.len() {
                            p.proposed
                                .iter()
                                .map(|pr| sampling::sparse_proposal(pr, sampling))
                                .collect::<Option<Vec<_>>>()
                                .and_then(|sparse| {
                                    sampling::try_accept_top_p_sparse(
                                        &p.drafts,
                                        &sparse,
                                        &sliced_rows,
                                        sliced_totals,
                                        VOCABULARY,
                                        sampling,
                                        generated,
                                        rng,
                                    )
                                })
                        } else {
                            sampling::try_accept_top_p(
                                &p.drafts,
                                &sliced_rows,
                                sliced_totals,
                                VOCABULARY,
                                sampling,
                                generated,
                                rng,
                            )
                        };
                        if let Some(accepted) = certified {
                            return Ok(accepted);
                        }
                        let full = self.verified_full_scores(slot_hidden)?;
                        return Ok(Self::accept(
                            &p.drafts,
                            &p.proposed,
                            slot_targets,
                            Some(&full),
                            sampling,
                            generated,
                            rng,
                        ));
                    }
                }
                let maybe_top: Option<&[Vec<(f32, u32)>]> = match scores.as_ref() {
                    Some(Scores::Top(rows)) | Some(Scores::TopZ { rows, .. }) => {
                        Some(&rows[row_off..row_off + rows_fed])
                    }
                    _ => None,
                };
                if sampling.presence_penalty != 0.0 {
                    if let (Some(top_rows), Some(read_k)) = (maybe_top, sampling.target_read_top()) {
                        let sliced: Vec<Vec<(f32, u32)>> = top_rows
                            .iter()
                            .map(|r| r[..r.len().min(read_k)].to_vec())
                            .collect();
                        if let Some(accepted) = self.try_penalty_top(
                            &p.drafts,
                            &p.proposed,
                            &sliced,
                            sampling,
                            generated,
                            rng,
                            p.position as u64,
                            false,
                        ) {
                            return Ok(accepted);
                        }
                        let full = self.verified_full_scores(slot_hidden)?;
                        return Ok(Self::accept(
                            &p.drafts,
                            &p.proposed,
                            slot_targets,
                            Some(&full),
                            sampling,
                            generated,
                            rng,
                        ));
                    }
                }
                if let Some(top_rows) = maybe_top {
                    if p.proposed.len() == p.drafts.len() && !p.drafts.is_empty() {
                        return Ok(sampling::accept_top_drawn(
                            &p.drafts,
                            &p.proposed,
                            top_rows,
                            sampling,
                            generated,
                            rng,
                        ));
                    }
                    return Ok(sampling::accept_top(&p.drafts, top_rows, sampling, generated, rng));
                }
                if let Some(Scores::Logits(all_logits)) = scores.as_ref() {
                    let slice = &all_logits[row_off * VOCABULARY..(row_off + rows_fed) * VOCABULARY];
                    if !p.drafts.is_empty() && p.proposed.len() == p.drafts.len() {
                        if let Some(sparse) = p
                            .proposed
                            .iter()
                            .map(|pr| sampling::sparse_proposal(pr, sampling))
                            .collect::<Option<Vec<_>>>()
                        {
                            return Ok(sampling::accept_sparse(
                                &p.drafts,
                                &sparse,
                                slice,
                                VOCABULARY,
                                sampling,
                                generated,
                                rng,
                            ));
                        }
                    }
                    return Ok(sampling::accept(&p.drafts, slice, VOCABULARY, sampling, generated, rng));
                }
                Ok(Self::accept(
                    &p.drafts,
                    &p.proposed,
                    slot_targets,
                    None,
                    sampling,
                    generated,
                    rng,
                ))
            })();

            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            self.sample_seed = saved_seed;

            let (accepted, following) = match sample_res {
                Ok(pair) => pair,
                Err(err) => {
                    // Isolated single-slot abort + reset (sibling slots continue unaffected!).
                    // If abort/reset itself fails (device error), best-effort abort+reset ALL
                    // remaining participants before returning Err so `batch_pending_mask` never leaks.
                    let cleanup_res = self
                        .group
                        .verify_batch_abort(0, layers, p.slot)
                        .and_then(|()| self.reset_vram_slot(p.slot));
                    if let Err(cleanup_err) = cleanup_res {
                        for other in &participants {
                            let _ = self.group.verify_batch_abort(0, layers, other.slot);
                            let _ = self.reset_vram_slot(other.slot);
                        }
                        return Err(cleanup_err);
                    }
                    entries[idx].task.stage = QwenTaskStage::Done;
                    outcomes[idx] = QwenBatchTaskOutcome::Failed(err);
                    continue;
                }
            };

            let (kept, emitted, ended) = if p.is_plain {
                (1usize, Vec::new(), false)
            } else {
                let mut em: Vec<u32> = p.drafts[..accepted].iter().copied().chain([following]).collect();
                let mut k = accepted + 1;
                if let Some(end_idx) = em.iter().position(|v| END_TOKENS.contains(v)) {
                    k = k.min(end_idx + 1);
                    em.truncate(end_idx);
                }
                let did_end = em.len() < accepted + 1;
                (k, em, did_end)
            };
            sampled.push(SampledE2Slot {
                p_idx,
                accepted,
                following,
                kept,
                emitted,
                ended,
            });
        }
        self.phase("accept", &mut p4_clock);

        // Step 4b: Batched GPU commit across all surviving participants (`verify_batch_commit_many` +
        // 0-recompute `ple_replay_batch` + single batched `dflash2_ingest_verify_batch`).
        if !sampled.is_empty() {
            let commit_slots: Vec<crate::gpu::VerifyCommitSlot> = sampled
                .iter()
                .map(|s| {
                    let p = &participants[s.p_idx];
                    crate::gpu::VerifyCommitSlot {
                        slot: p.slot as u64,
                        row_off: p.row_off as u64,
                        rows_fed: p.rows.len() as u64,
                        kept: s.kept as u64,
                    }
                })
                .collect();
            let gdn_res = self.group.verify_batch_commit_many(0, layers, &commit_slots);
            self.phase("commit: DeltaNet replay", &mut p4_clock);
            let ple_res = gdn_res.and_then(|()| {
                let any_ple_replay = sampled.iter().any(|s| s.kept < participants[s.p_idx].rows.len());
                if any_ple_replay {
                    let hidden_dim = self.weights.shape.hidden;
                    self.with_operands(Model::ple_operands, |group, operands| {
                        for s in &sampled {
                            let p = &participants[s.p_idx];
                            if s.kept < p.rows.len() {
                                let ple_kept = &all_ple[p.row_off * hidden_dim..(p.row_off + s.kept) * hidden_dim];
                                group.ple_replay_batch("blk.1.", p.slot, p.row_off, s.kept, ple_kept, operands)?;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            });
            self.phase("commit: PLE replay", &mut p4_clock);
            let gpu_commit_res = ple_res.and_then(|()| {
                if self.dflash2_active() {
                    let ingest_slots: Vec<crate::gpu::DFlash2IngestSlot> = sampled
                        .iter()
                        .map(|s| {
                            let p = &participants[s.p_idx];
                            crate::gpu::DFlash2IngestSlot {
                                slot: p.slot as u64,
                                row_off: p.row_off as u64,
                                base_pos: p.position as u64,
                                rows: s.kept as u64,
                            }
                        })
                        .collect();
                    self.group.dflash2_ingest_verify_batch(&ingest_slots)?;
                }
                Ok(())
            });
            self.phase("commit: dflash2 ingest", &mut p4_clock);
            if let Err(err) = gpu_commit_res {
                for s in &sampled {
                    let p = &participants[s.p_idx];
                    let _ = self.group.verify_batch_abort(0, layers, p.slot);
                    let _ = self.reset_vram_slot(p.slot);
                    entries[p.entry_idx].task.stage = QwenTaskStage::Done;
                    outcomes[p.entry_idx] = QwenBatchTaskOutcome::Failed(err.clone());
                }
                return Ok((QwenBatchResult { ran_batch: true, outcomes, need_paged_preempt: false }, Vec::new()));
            }
        }

        // Step 4c: Authoritative host metadata + post-commit work (`mark_reply`, token emit, final MTP catch-up).
        // GPU commit already succeeded (`batch_pending_mask` cleared), so any non-fatal post-commit error
        // (e.g. `HOST_NO_MEMORY` in `mark_reply` -> `save_history`) isolates strictly to `p.slot` (Claude P1-2).
        for s in sampled {
            let p = &participants[s.p_idx];
            let idx = p.entry_idx;
            let row_off = p.row_off;
            let rows_fed = p.rows.len();
            let slot_hidden = &hidden[row_off * hc_w..(row_off + rows_fed) * hc_w];
            let accepted = s.accepted;
            let following = s.following;
            let kept = s.kept;
            let emitted = s.emitted;
            let ended = s.ended;

            let use_direct_vram_meta = self.vram_slots >= 2;
            if !use_direct_vram_meta {
                if let Err(err) = self.switch_slot(p.slot) {
                    let _ = self.reset_vram_slot(p.slot);
                    entries[idx].task.stage = QwenTaskStage::Done;
                    outcomes[idx] = QwenBatchTaskOutcome::Failed(err);
                    continue;
                }
            }
            let saved_seed = self.sample_seed;
            self.sample_seed = entries[idx].task.seed;
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);

            let post_commit_res: Result<QwenBatchTaskOutcome> = (|| {
                // Claude Note #4: update authoritative slot `history`, `draft_note`, `final_hidden`, `mark_reply`.
                // When `vram_slots >= 2`, update slot metadata directly with ZERO GPU `switch_slot` calls,
                // switching GPU slot only on the ~0.4% of rounds where `mark_reply` or MTP catch-up fires.
                if use_direct_vram_meta {
                    self.append_slot_commit(
                        p.slot,
                        &p.rows[..kept],
                        slot_hidden[(kept - 1) * hc_w..kept * hc_w].to_vec(),
                    );
                    let new_len = self.held_slot(p.slot).len();
                    if new_len >= self.mark_at && new_len % 4 == 0 {
                        self.switch_slot(p.slot)?;
                        self.mark_reply()?;
                    }
                } else {
                    self.history.extend_from_slice(&p.rows[..kept]);
                    self.draft_note(&p.rows[..kept]);
                    self.final_hidden = Some(slot_hidden[(kept - 1) * hc_w..kept * hc_w].to_vec());
                    self.mark_reply()?;
                }

                let entry = &mut entries[idx];
                if p.is_plain {
                    if let QwenTaskStage::Decode(QwenDecodeInner::Plain(st)) = &mut entry.task.stage {
                        st.next_token = Some(following);
                        st.pending_emitted = false;
                    }
                    self.metric_add("decode_seconds", batch_seconds);
                    self.metric_count("decode_forward_tokens", 1);
                    self.update_rate();
                    return Ok(QwenBatchTaskOutcome::Continue);
                }

                let (is_done, mtp_catchup) = match &mut entry.task.stage {
                    QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                        hand: Some(hand),
                        ngrams,
                        copy_policy,
                        ..
                    }) => {
                        hand.generated.insert(following);
                        if p.copied {
                            if p.medium_copied {
                                if !participants.is_empty() {
                                    let pure_seat_ms = ((batch_seconds - e2_dflash_seconds - e2_ple_wait).max(0.0) * 1e3)
                                        / participants.len() as f64;
                                    self.medium_copy_policy
                                        .record_medium_copy_pass_for(accepted, pure_seat_ms, true);
                                }
                            } else if let Some(pol) = copy_policy.as_mut() {
                                pol.record(p.drafts.len(), accepted);
                            }
                        }
                        if let Some(ng) = ngrams.as_mut() {
                            ng.extend(&p.drafts[..accepted]);
                        }
                        self.metric_count("speculative_passes", 1);
                        self.metric_count("drafted_tokens", p.drafts.len() as u64);
                        self.metric_count("accepted_tokens", accepted as u64);
                        self.metric_add("decode_seconds", batch_seconds);
                        for &tok in &emitted {
                            hand.produced += 1;
                            self.metric_count("generated_tokens", 1);
                            self.metric_count("decode_forward_tokens", 1);
                            self.update_rate();
                            (entry.on_token)(tok);
                        }
                        if p.dflash_ran {
                            e2_dflash_emitted += emitted.len();
                        }
                        if !p.copied && !p.kept_pre_probs.is_empty() {
                            e2_seat_obs.push((p.entry_idx, accepted));
                        }
                        // Claude Note #2: `emitted.len().min(kept)` rows for MTP `Hand` hidden.
                        let mtp_rows = emitted.len().min(kept);
                        hand.token = following;
                        hand.mtp_hidden = slot_hidden[..mtp_rows * hc_w].to_vec();
                        hand.mtp_tokens = emitted;
                        hand.mtp_position = p.position as u64;
                        let finished = ended || hand.produced >= entry.task.max_new || (entry.cancelled)();
                        let catchup = if finished && !self.dflash2_active() && !hand.mtp_tokens.is_empty() {
                            Some((hand.mtp_hidden.clone(), hand.mtp_tokens.clone(), hand.mtp_position))
                        } else {
                            None
                        };
                        (finished, catchup)
                    }
                    _ => return Err("Straydog E2 speculative stage missing on commit".into()),
                };
                if let Some((mtp_h, mtp_t, mtp_pos)) = mtp_catchup {
                    if use_direct_vram_meta {
                        self.switch_slot(p.slot)?;
                    }
                    self.draft(
                        &mtp_h,
                        &mtp_t,
                        mtp_pos,
                        0,
                        &entry.task.sampling,
                        &mut entry.task.rng,
                        None,
                    )?;
                }
                if is_done {
                    entry.task.stage = QwenTaskStage::Done;
                    Ok(QwenBatchTaskOutcome::Done)
                } else {
                    Ok(QwenBatchTaskOutcome::Continue)
                }
            })();

            std::mem::swap(&mut self.mark_at, &mut entries[idx].task.mark_at);
            std::mem::swap(&mut self.last_metrics, &mut entries[idx].task.metrics);
            self.sample_seed = saved_seed;

            match post_commit_res {
                Ok(out) => outcomes[idx] = out,
                Err(err) => {
                    // Isolate post-commit error to this slot only: reset this slot cleanly and let siblings finish.
                    let final_err = match self.reset_vram_slot(p.slot) {
                        Ok(()) => err,
                        Err(reset_err) => format!("{err}; slot reset failed: {reset_err}"),
                    };
                    entries[idx].task.stage = QwenTaskStage::Done;
                    outcomes[idx] = QwenBatchTaskOutcome::Failed(final_err);
                }
            }
        }
        self.phase("commit: post", &mut p4_clock);

        if self.dflash2_active() && !self.partial {
            let obs_refs: Vec<(&[f32], usize)> = participants
                .iter()
                .filter(|p| !p.copied && !p.is_plain && !p.kept_pre_probs.is_empty())
                .filter_map(|p| {
                    e2_seat_obs
                        .iter()
                        .find(|&&(eidx, _)| eidx == p.entry_idx)
                        .map(|&(_, acc)| (p.kept_pre_probs.as_slice(), acc))
                })
                .collect();
            self.e2_dflash2_policy.record_batch(
                total_rows,
                participants.len(),
                dflash_slots_executed,
                batch_seconds,
                e2_dflash_seconds,
                e2_ple_wait,
                &obs_refs,
                e2_dflash_emitted,
            );
        }

        Ok((QwenBatchResult { ran_batch: true, outcomes, need_paged_preempt: false }, participant_rows))
    }
}

#[cfg(test)]
mod e2_unit_tests {
    use super::*;

    #[test]
    fn task_partial_acc_accumulates_step_deltas_without_cross_talk() {
        let mut a = TaskPartialAcc::default();
        let mut b = TaskPartialAcc::default();
        let t0 = json!({"wait_ns": 100, "cpu_ns": 200, "layer_ns": 300, "gpu_experts_ns": 400,
                        "gpu_experts": 10, "cpu_experts": 2, "assisted_experts": 1, "swapped_experts": 3,
                        "streamed_experts": 5, "prompt_cpu_routes": 7, "devices": [{"graph_replays": 11}]});
        let t1 = json!({"wait_ns": 140, "cpu_ns": 260, "layer_ns": 390, "gpu_experts_ns": 520,
                        "gpu_experts": 18, "cpu_experts": 5, "assisted_experts": 3, "swapped_experts": 4,
                        "streamed_experts": 5, "prompt_cpu_routes": 7, "devices": [{"graph_replays": 15}]});
        let t2 = json!({"wait_ns": 240, "cpu_ns": 460, "layer_ns": 490, "gpu_experts_ns": 720,
                        "gpu_experts": 30, "cpu_experts": 9, "assisted_experts": 4, "swapped_experts": 6,
                        "streamed_experts": 8, "prompt_cpu_routes": 10, "devices": [{"graph_replays": 25}]});
        let t3 = json!({"wait_ns": 260, "cpu_ns": 490, "layer_ns": 510, "gpu_experts_ns": 750,
                        "gpu_experts": 34, "cpu_experts": 10, "assisted_experts": 4, "swapped_experts": 7,
                        "streamed_experts": 8, "prompt_cpu_routes": 10, "devices": [{"graph_replays": 28}]});
        // Task A runs [t0..t1], Task B runs [t1..t2], Task A resumes [t2..t3].
        a.accumulate_info(&t0, &t1);
        b.accumulate_info(&t1, &t2);
        a.accumulate_info(&t2, &t3);
        assert_eq!((a.wait_ns, a.cpu_ns, a.layer_ns, a.gpu_experts_ns), (60, 90, 110, 150));
        assert_eq!((a.gpu_experts, a.cpu_experts, a.assisted_experts, a.swapped_experts), (12, 4, 2, 2));

        // Verify E2 batch profile scaling splits phases and pass duration cleanly across participants.
        let mut batch = Profile::new(true);
        batch.add("verify: head", 0.010);
        batch.add("draft: dflash2", 0.002);
        let mut t_a = Profile::new(true);
        let mut t_b = Profile::new(true);
        t_a.merge_scaled(&batch, 3, 0.020, 0.75);
        t_b.merge_scaled(&batch, 1, 0.020, 0.25);
        assert!((t_a.phases["verify: head"] - 0.0075).abs() < 1e-9);
        assert!((t_b.phases["verify: head"] - 0.0025).abs() < 1e-9);
        assert_eq!((t_a.rows[3].0, t_b.rows[1].0), (1, 1));
        assert!((t_a.rows[3].1 + t_b.rows[1].1 - 0.020).abs() < 1e-9);
        assert_eq!(a.graph_replays, 7);
        assert_eq!((b.wait_ns, b.cpu_ns, b.layer_ns, b.gpu_experts_ns), (100, 200, 100, 200));
        assert_eq!((b.streamed_experts, b.prompt_cpu_routes, b.graph_replays), (3, 3, 10));
    }

    #[test]
    fn select_e2_participants_fair_cap_and_rr_rotation() {
        assert!(select_e2_participants(&[0], 0, VERIFY_ROWS).is_empty());
        assert_eq!(select_e2_participants(&[0, 1], 0, VERIFY_ROWS), vec![(0, 4), (1, 4)]);
        assert_eq!(select_e2_participants(&[0, 1], 1, VERIFY_ROWS), vec![(1, 4), (0, 4)]);
        // 3 participants -> 3 + 3 + 2 = 8, rotating who gets 2.
        assert_eq!(select_e2_participants(&[0, 1, 2], 0, VERIFY_ROWS), vec![(0, 3), (1, 3), (2, 2)]);
        assert_eq!(select_e2_participants(&[0, 1, 2], 1, VERIFY_ROWS), vec![(1, 3), (2, 3), (0, 2)]);
        assert_eq!(select_e2_participants(&[0, 1, 2], 2, VERIFY_ROWS), vec![(2, 3), (0, 3), (1, 2)]);
        // > 8 participants -> cap at 8, each gets 1, starting from rr_cursor.
        let ten: Vec<usize> = (0..10).collect();
        let chosen = select_e2_participants(&ten, 7, VERIFY_ROWS);
        assert_eq!(chosen.len(), VERIFY_ROWS);
        assert_eq!(chosen, vec![(7, 1), (8, 1), (9, 1), (0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);

        // 64-row Qwen4 E2 caps: A=2..=8 -> 8 rows per seat (16..=64 total rows).
        assert_eq!(select_e2_participants(&[0, 1], 0, QWEN_VERIFY_MAX), vec![(0, 8), (1, 8)]);
        assert_eq!(select_e2_participants(&[0, 1, 2], 1, QWEN_VERIFY_MAX), vec![(1, 8), (2, 8), (0, 8)]);
        assert_eq!(select_e2_participants(&[0, 1, 2, 3], 0, QWEN_VERIFY_MAX), vec![(0, 8), (1, 8), (2, 8), (3, 8)]);
        assert_eq!(
            select_e2_participants(&ten, 6, QWEN_VERIFY_MAX),
            vec![(6, 8), (7, 8), (8, 8), (9, 8), (0, 8), (1, 8), (2, 8), (3, 8)]
        );
        // Intermediate E2 buckets (16, 24, 32, 48) MUST keep every slot <= 8 rows (<= qwen_per_slot_max=14).
        for max_rows in [16usize, 24, 32, 48] {
            for k in 2..=8 {
                let ids: Vec<usize> = (0..k).collect();
                let res = select_e2_participants(&ids, 0, max_rows);
                assert_eq!(res.len(), k);
                assert!(res.iter().all(|&(_, rows)| rows <= VERIFY_ROWS && rows >= 1), "max_rows={max_rows}, k={k}, res={res:?}");
                assert!(res.iter().map(|&(_, rows)| rows).sum::<usize>() <= max_rows);
            }
        }

        // `e2_verify_rows_for` workspace-fit boundary checks (prevents silent `together=false` / `down_q8` drop on TP=2).
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 16, false, true), 8);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 19, false, true), 8);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 20, false, true), 16);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 39, false, true), 16);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 40, false, true), 32);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 64, false, true), 32);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 121, false, true), 32);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 122, false, true), 64);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 256, false, true), 64);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 64, false, false), 64);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN38, 256, true, true), 8);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN4, 16, false, true), 16);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN4, 24, false, true), 16);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN4, 32, false, true), 32);
        assert_eq!(super::e2_verify_rows_for(crate::shape::QWEN4, 64, false, true), 64);

        // `e2_batch_supported_for` rejects `--batch-size < 8` (falls back cleanly to E1 instead of failing E2).
        assert!(!super::e2_batch_supported_for(false, false, 1, false, 4096, 4096, 2, 4));
        assert!(!super::e2_batch_supported_for(false, false, 1, false, 4096, 4096, 2, 7));
        assert!(super::e2_batch_supported_for(false, false, 1, false, 4096, 4096, 2, 8));
        assert!(!super::e2_batch_supported_for(false, false, 2, true, 4096, 4096, 2, 7));
        assert!(super::e2_batch_supported_for(false, false, 2, true, 4096, 4096, 2, 8));
    }

    #[test]
    fn plan_prefill_batch_slices_respects_row_and_dflash2_tap_caps() {
        let short8: Vec<(usize, usize, usize, usize)> = (0..8).map(|i| (i, 0, 150, 150)).collect();
        let planned = plan_prefill_batch_slices(&short8, 4096, true, 2048);
        assert_eq!(planned.len(), 8);
        assert_eq!(planned.iter().map(|c| c.take).sum::<usize>(), 1200);
        assert_eq!(planned.iter().map(|c| c.tap_rows).sum::<usize>(), 1200);
        assert_eq!(planned[7].tap_off, 1050);

        let long4: Vec<(usize, usize, usize, usize)> = (0..4).map(|i| (i, 0, 1000, 1000)).collect();
        let capped = plan_prefill_batch_slices(&long4, 4096, true, 2048);
        assert!(capped.iter().map(|c| c.tap_rows).sum::<usize>() <= 2048);
        assert!(capped.len() >= 2);

        let mixed = vec![(0, 0, 100, 100), (1, 0, 3000, 3000), (2, 0, 200, 200)];
        let m = plan_prefill_batch_slices(&mixed, 1024, true, 2048);
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].take, 100);
        assert_eq!(m[2].take, 200);
        assert_eq!(m[1].take, 724);
        assert_eq!(m.iter().map(|c| c.take).sum::<usize>(), 1024);
    }

    #[test]
    fn plan_batch_head_read_handles_heterogeneous_samplers() {
        let greedy = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let topk20 = Sampling { temperature: 0.7, top_k: 20, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let topk50 = Sampling { temperature: 0.7, top_k: 50, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let topp_a = Sampling { temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
        let topp_b = Sampling { temperature: 0.9, top_k: 0, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };

        // All greedy -> targets only.
        assert_eq!(plan_batch_head_read(&[(&greedy, false), (&greedy, false)]), (false, 0, None));
        // Greedy + top_k -> Top(max k).
        assert_eq!(plan_batch_head_read(&[(&greedy, false), (&topk20, false)]), (true, 20, None));
        assert_eq!(plan_batch_head_read(&[(&topk20, false), (&topk50, false)]), (true, 50, None));
        // Same-temp top_p + top_k + greedy -> TopZ(max k, inv_temp).
        let (need, k, inv) = plan_batch_head_read(&[(&greedy, false), (&topk50, false), (&topp_a, false)]);
        assert!(need);
        assert!(k >= 50);
        assert!(inv.is_some());
        // Different-temp top_p -> full logits.
        assert_eq!(plan_batch_head_read(&[(&topp_a, false), (&topp_b, false)]), (true, 0, None));
        // Any constraint -> full logits.
        assert_eq!(plan_batch_head_read(&[(&greedy, false), (&greedy, true)]), (true, 0, None));
    }

    #[test]
    fn vram_slot_accounting_auto_and_fixed_for_qwen38_and_qwen4() {
        use crate::gpu::KvFormat;
        const GIB: u64 = 1 << 30;
        let q38_tp2_128k = vram_slot_bytes_per_gpu(crate::shape::QWEN38, 131_072, true, KvFormat::F16, false, true);
        let q4_tp2_128k = vram_slot_bytes_per_gpu(crate::shape::QWEN4, 131_072, true, KvFormat::F16, false, true);
        // Qwen3.8 TP=2 128K FP16: ~1.84 GiB/GPU (DeltaNet ~118 MiB + QSA ~1.69 GiB + DFlash2 ~20 MiB + pad).
        assert!(q38_tp2_128k > (15 * GIB) / 10 && q38_tp2_128k < 3 * GIB, "q38_tp2_128k={q38_tp2_128k}");
        // Qwen4 TP=2 128K FP16: ~1.50 GiB/GPU (DeltaNet ~66 MiB + QSA ~1.41 GiB + DFlash2 ~5 MiB + pad).
        assert!(q4_tp2_128k > GIB && q4_tp2_128k < 25 * GIB / 10, "q4_tp2_128k={q4_tp2_128k}");
        // Single GPU doubles KV + DeltaNet compared to TP=2.
        let q4_1gpu_128k = vram_slot_bytes_per_gpu(crate::shape::QWEN4, 131_072, false, KvFormat::F16, false, true);
        assert!(q4_1gpu_128k > q4_tp2_128k * 18 / 10);
        // Planner respects headroom (Fixed vs Auto with Vision+park reserve) and falls back to 1 when < 2 fit.
        assert_eq!(plan_qwen_vram_slots(4, 5 * GIB, q4_tp2_128k), 3);
        assert_eq!(plan_qwen_vram_slots(2, 5 * GIB, q4_tp2_128k), 2);
        assert_eq!(plan_qwen_vram_slots(2, 1 * GIB, q4_tp2_128k), 1);
        // Under Auto, Vision resident weights + max workspace + PARK_MARGIN (~2.9 GiB) must be preserved:
        // 5.2 GiB free on Qwen4 TP=2 128K still fits 2 slots; 3.5 GiB free falls back to 1 so Vision never degrades.
        let auto_hr = vram_slot_headroom(ParallelMode::Auto, crate::shape::QWEN4, 30 * GIB);
        let fixed_hr = vram_slot_headroom(ParallelMode::Fixed(2), crate::shape::QWEN4, 30 * GIB);
        assert!(auto_hr > fixed_hr + 2 * GIB, "Auto headroom must protect Vision+park (auto={auto_hr}, fixed={fixed_hr})");
        assert_eq!(plan_qwen_vram_slots_with_headroom(2, 52 * GIB / 10, q4_tp2_128k, auto_hr), 2);
        assert_eq!(plan_qwen_vram_slots_with_headroom(2, 35 * GIB / 10, q4_tp2_128k, auto_hr), 1);
    }
}
