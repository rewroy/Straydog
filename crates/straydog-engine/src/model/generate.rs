use super::*;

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
        self.protect(self.history.len(), self.history.len() + tokens.len())?;
        let position = self.history.len() as u64;
        self.prefetch_ple(&self.history, tokens)?;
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
        self.ensure_kv(self.history.len() + tokens.len())?;
        self.protect(self.history.len(), self.history.len() + tokens.len())?;
        let position = self.history.len() as u64;
        self.prefetch_ple(&self.history, tokens)?;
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
    pub(super) fn generate_speculative(&mut self, logits: &[f32], max_new: usize, sampling: &Sampling, rng: &mut Rng,
                            cancelled: &dyn Fn() -> bool, started: Instant, emit: &mut dyn FnMut(u32), mut held: Option<&mut Constraint>,
                            resume: Option<pipeline::Hand>, stretch: Option<usize>) -> Result<Option<pipeline::Hand>> {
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
                return Ok(None);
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
        let mut ngrams = Ngrams::new();
        ngrams.extend(&self.history);
        // (the copy's drafts are cut to what each pass may take by its copy_limit)
        let mut policy = Policy::new(self.pass_rows());
        if let Some(chooser) = self.width.as_mut().filter(|_| !resumed) {
            chooser.begin_request();
        }
        if !resumed {
            self.dflash2_policy.begin_request();
        }
        while produced < max_new {
            if cancelled() {
                break;
            }
            if stretch.is_some_and(|stop| produced >= stop) {
                // (handed back at a pass's end: the pairs the drafter has not caught up on go with it)
                return Ok(Some(pipeline::Hand { generated, token, produced, mtp_hidden, mtp_tokens, mtp_position }));
            }
            let pass_started = Instant::now();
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
            let width = if matched >= LONG_MATCH { policy.width(matched).min(copy.len()) } else { 0 };
            // (a copied token the request refuses could only be rejected: no row is spent on it)
            let width = held.as_deref().map_or(width, |held| held.allowed_prefix(&copy[..width]));
            let copied = width > 0 && self.forced_rows.is_none();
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
                self.ensure_kv(self.history.len() + most + 1)?;
                (drafts, Vec::new())
            } else if copied {
                if !self.dflash2_active() {
                    self.draft(&mtp_hidden, &mtp_tokens, mtp_position, 0, sampling, rng, suppression)?;
                }
                self.ensure_kv(self.history.len() + 1 + width)?;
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
            // (nor past where it stops taking them, nor a point draft it refuses; a drawn one it refuses is left to its masked row)
            let (drafts, proposed) = match held.as_deref().filter(|_| !copied && self.forced_rows.is_none()) {
                Some(held) => {
                    let taken = if proposed.is_empty() { held.allowed_prefix(&drafts) } else { held.open_prefix(&drafts) };
                    (drafts[..taken].to_vec(), proposed[..taken.min(proposed.len())].to_vec())
                }
                None => (drafts, proposed),
            };
            let rows: Vec<u32> = std::iter::once(token).chain(drafts.iter().copied()).collect();
            let mut clock = Instant::now();
            self.prefetch_ple(&self.history, &rows)?;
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
            if copied {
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
            let seconds = self.pass_clock.as_ref().map_or(seconds, |clock| clock(rows.len()));
            if let Some(mean) = self.pass_seconds.get_mut(rows.len().wrapping_sub(1)) {
                // (a pass that waited for the drive says nothing of a row's cost)
                *mean = if *mean > 0.0 { *mean + (seconds.min(3.0 * *mean) - *mean) / 16.0 } else { seconds };
            }
            self.passes_with_draft = if rows.len() == 1 { 0 } else { self.passes_with_draft + 1 };
            // What the pass cost and kept goes to the windows the drafts are chosen by; the end of a probe may change them.
            if !measuring && !copied && open && self.forced_rows.is_none() {
                self.dflash2_record(drafts.len(), accepted, seconds, dflash2_draft_seconds);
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
            if copied && !self.drafts_held && self.forced_rows.is_none() {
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
        Ok(None)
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

    /// The request's PLE row counts and wait, and a partially resident model's decode step (milliseconds a generated token, its
    /// layers, head and PLE work apart), and with DS41_PROFILE all its decode phases and its passes by rows, into the metrics.
    pub(super) fn report_profile(&mut self) {
        let (asked, read, blocks) = self.weights.row_counts(PLE_TABLE).map_or((0, 0, 0), |now| {
            (now.0 - self.ple_counts.0, now.1 - self.ple_counts.1, now.2 - self.ple_counts.2)
        });
        self.last_metrics.insert("ple_rows".into(), json!({"used": asked, "read": read, "blocks": blocks,
                                                            "wait_seconds": self.ple_wait}));
        let generated = self.last_metrics.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0).max(1) as f64;
        if self.partial {
            // Where a partially resident model's request went, on every request: the log alone must say what held it up.
            let info = self.group.info().unwrap_or_default();
            let spent = |key: &str| (info[key].as_u64().unwrap_or(0) - self.hybrid_counts[key].as_u64().unwrap_or(0)) as f64;
            // Whether the next requests interleave their verifications' rows (STRAYDOG_INTERLEAVE unset): [`InterleaveChoice`].
            if generated >= 64.0 && std::env::var_os("STRAYDOG_INTERLEAVE").is_none() {
                let ms = |key: &str| spent(key) / 1e6 / generated;
                let (cpu, layer, experts) = (ms("cpu_ns"), ms("layer_ns"), ms("gpu_experts_ns"));
                let was = self.interleave.on;
                let wanted = self.interleave.observe(cpu, layer, experts);
                if wanted != was {
                    if self.group.set_interleave(wanted).is_err() {
                        self.interleave.on = was;
                    } else {
                        eprintln!("Straydog interleaved 2-row verifications: {} (ms a token: CPU experts {cpu:.1}, the GPU's layer work {layer:.1} and \
                                   experts {experts:.1})", if wanted { "on" } else { "off" });
                    }
                }
            }
            let memory = crate::host::memory_note();
            let faults = memory.zip(self.memory_before).map_or(0, |(now, before)| now.2.saturating_sub(before.2));
            // (the pages the drive gave back for faults while it ran, the working set's limit and the K/V's capacity: what the memory line
            // needs to say why a request waited on the drive)
            let read_back = crate::host::fault_reads().zip(self.fault_reads_before).map(|(now, before)| now.since(before));
            // (of them the reply's: a decode whose CPU experts fault their pages in waits on the drive, which its time a token alone does not say)
            let reply_read_back = crate::host::fault_reads().zip(self.fault_reads_prompt_end).map(|(now, before)| now.since(before).0);
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            let kv_bytes = attention_layers(self.weights.drafter, self.weights.shape) * self.kv_capacity as u64 * kv_position_bytes();
            let (taken, left) = self.cpu_read_aheads();
            // (the CPU's time a token by the engine's phases: where a faster kernel shows, or does not)
            let phases = self.cpu_phase_ns();
            let cpu_phases: Vec<f64> = (0..3).map(|i| phases[i].saturating_sub(self.cpu_phases_before[i]) as f64 / 1e6 / generated).collect();
            // What the host spent outside the layers' routes in a decode step (the line's "other" is made of it and the layers' own time), on
            // every request, DS41_PROFILE or not, including a pass that verified drafts. The clocks were already taken; this only folds them.
            let steps = self.profile.as_ref().map(|profile| decode_steps(&profile.phases, generated)).unwrap_or_default();
            let slot_counts = self.group.slots().ok();
            self.last_metrics.insert("partial_detail".into(), json!({
                "steps_ms": steps,
                "wait_ms": spent("wait_ns") / 1e6 / generated, "cpu_ms": spent("cpu_ns") / 1e6 / generated, "cpu_phases_ms": cpu_phases,
                "layer_ms": spent("layer_ns") / 1e6 / generated, "gpu_experts_ms": spent("gpu_experts_ns") / 1e6 / generated,
                "gpu_routes": spent("gpu_experts") / generated, "cpu_routes": spent("cpu_experts") / generated,
                "assisted_routes": spent("assisted_experts") / generated, "swaps": spent("swapped_experts") / generated,
                "assist": self.assist.as_ref().map(assist::Tuner::level), "locked_layers": self.locked_layers.len(),
                "slots": info["cached_experts"], "slot_capacity": slot_counts.map(|(capacity, _)| capacity),
                "slots_held": slot_counts.map(|(_, held)| held),
                "streamed": spent("streamed_experts"), "prompt_cpu_routes": spent("prompt_cpu_routes"),
                "passes": self.pass_counts, "pass_ms": self.pass_seconds.map(|seconds| 1e3 * seconds),
                "drafts": (self.speculative > 0).then_some(self.drafts),
                "resident_gib": memory.map(|note| note.0 as f64 / (1u64 << 30) as f64),
                "available_gib": memory.map(|note| note.1 as f64 / (1u64 << 30) as f64),
                "page_faults": faults,
                "fault_read_pages": read_back.map(|(pages, _)| pages), "fault_reads_system": read_back.map(|(_, system)| system),
                "fault_read_pages_reply": reply_read_back,
                "working_set_limit_gib": crate::host::working_set_limit_now().map(gib),
                "kv_positions": self.kv_capacity, "kv_gib": gib(kv_bytes), "kv_host": self.host_kv,
                "read_aheads": [taken - self.read_aheads_before.0, left - self.read_aheads_before.1],
                "graphs": info["devices"][0]["cached_graphs"], "replays": info["devices"][0]["graph_replays"].as_u64().unwrap_or(0)
                    .saturating_sub(self.hybrid_counts["devices"][0]["graph_replays"].as_u64().unwrap_or(0)),
            }));
        }
        let Some(profile) = self.profile.as_ref().filter(|profile| profile.every) else { return };
        let mut phases: Map<String, Value> = profile.phases.iter().map(|(name, seconds)| ((*name).to_string(), json!(1e3 * seconds / generated))).collect();
        if self.partial {
            // A generated token's routes by where they ran and its swaps, the slots they ran in, and
            // what of "step: layers" the host spent waiting for the routes and computing them.
            let info = self.group.info().unwrap_or_default();
            let spent = |key: &str| (info[key].as_u64().unwrap_or(0) - self.hybrid_counts[key].as_u64().unwrap_or(0)) as f64;
            for (name, key) in [("GPU routes", "gpu_experts"), ("CPU routes", "cpu_experts"), ("assisted routes", "assisted_experts"), ("swaps", "swapped_experts")] {
                phases.insert(format!("hybrid: {name} (count)"), json!(spent(key) / generated));
            }
            phases.insert("hybrid: slots (count)".into(), info["cached_experts"].clone());
            phases.insert("of step: layers: export wait".into(), json!(spent("wait_ns") / 1e6 / generated));
            phases.insert("of step: layers: CPU".into(), json!(spent("cpu_ns") / 1e6 / generated));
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
        self.ensure_kv(start + 1)?;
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
    produced: usize,
    pending_assist: Option<Option<f64>>,
}

enum QwenDecodeInner {
    Speculative {
        logits: Option<Vec<f32>>,
        hand: Option<pipeline::Hand>,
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
    stage: QwenTaskStage,
}

impl QwenTask {
    pub fn slot(&self) -> usize {
        self.slot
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
        mut constraint: Option<&mut Constraint>,
    ) -> Result<StepOutcome> {
        if let Some(failure) = &model.recovery_failure {
            return Err(failure.clone());
        }
        model.switch_slot(self.slot)?;
        model.sample_seed = self.seed;
        // Concurrent S1 timeslicing runs on the standard loop (pipeline stays exclusive to --parallel 1).
        model.pipeline_live_for(false)?;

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

        std::mem::swap(&mut model.last_metrics, &mut self.metrics);
        std::mem::swap(&mut model.mark_at, &mut self.mark_at);
        std::mem::swap(&mut model.recoverable, &mut self.recoverable);
        let result = self.step_inner(
            model,
            prefill_pass_limit,
            token_limit,
            yield_before_decode,
            cancelled,
            has_waiters,
            progress,
            emit,
            constraint.as_deref_mut(),
        );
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
                    model.assist_request();
                    model.mark_at = if self.checkpoint && model.reply_marks {
                        model.history.len() + MARK_EVERY
                    } else {
                        usize::MAX
                    };
                    self.stage = if model.speculative > 0 {
                        QwenTaskStage::Decode(QwenDecodeInner::Speculative { logits: Some(logits), hand: None })
                    } else {
                        QwenTaskStage::Decode(QwenDecodeInner::Plain(QwenPlainDecodeState {
                            generated: Generated::new(VOCABULARY),
                            logits,
                            next_token: None,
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
                        QwenDecodeInner::Speculative { logits, hand } => {
                            let produced_before = hand.as_ref().map_or(0, |h| h.produced);
                            let stretch = token_limit.map(|lim| produced_before.saturating_add(lim));
                            let empty_logits = Vec::new();
                            let logits_ref = logits.as_deref().unwrap_or(&empty_logits);
                            let mut emitted_now = 0usize;
                            let next_hand = model.generate_speculative(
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
                            )?;
                            match next_hand {
                                Some(hand) => {
                                    self.stage = QwenTaskStage::Decode(QwenDecodeInner::Speculative {
                                        logits: None,
                                        hand: Some(hand),
                                    });
                                    return Ok(StepOutcome::Yield {
                                        emitted_tokens: emitted_now,
                                        phase: StepPhase::Decode,
                                    });
                                }
                                None => {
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
                                    if token_limit.is_some_and(|lim| emitted_now >= lim) {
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
