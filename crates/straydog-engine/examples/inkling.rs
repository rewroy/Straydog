//! Inkling-2-Mini (inkling2_loop) on one GPU from its GGUF, for checking the engine's arithmetic: a prompt's last logits, the
//! greedy continuation, and the logits written out for a comparison with a reference.
//!
//! cargo run --release --features hip -p straydog-engine --example inkling -- MODEL.gguf [--prompt TEXT | --tokens FILE]
//!     [--generate N] [--context N] [--rows N] [--vram GIB] [--experts-gib GIB] [--dump FILE] [--gpus 2 [--split STEP]]
//! --gpus 2: the pass's layer slots [0, STEP) on device 0 and the rest on device 1, a prompt's batches overlapping.
//! --gpus 2 --tp: each device a tensor-parallel half of every layer slot (heads, experts' rows, vocabulary).
//! --experts-gib: partial residency, the routed experts' bytes on a device at most (each layer the same share of its experts, the
//! rest computed on the CPU from the mapped file). --counts FILE: each layer's most chosen experts on the device, by the choices
//! --counts-out FILE wrote after an earlier run (u32 LE, layers x experts), else each layer's first ones.
//! TOKENS FILE: a JSON array of token ids. --dump writes the prompt's last row's logits (the unpadded vocabulary, F32 LE).
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;

use straydog_engine::gpu::Backend;
use straydog_gguf::Metadata;
use straydog_gpu::ffi;

fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut option = |name: &str| -> Option<String> {
        let at = args.iter().position(|arg| arg == name)?;
        args.remove(at);
        (at < args.len()).then(|| args.remove(at))
    };
    let prompt = option("--prompt");
    let tokens_file = option("--tokens");
    let generate: usize = option("--generate").map_or(16, |value| value.parse().unwrap());
    let context: usize = option("--context").map_or(8192, |value| value.parse().unwrap());
    let max_rows: usize = option("--rows").map_or(256, |value| value.parse().unwrap());
    // (the device's budget: the most VRAM the weights, the state and the pass buffers may take)
    let vram: f64 = option("--vram").map_or(30.0, |value| value.parse().unwrap());
    let experts_gib: Option<f64> = option("--experts-gib").map(|value| value.parse().unwrap());
    let counts_in = option("--counts").map(PathBuf::from);
    let counts_out = option("--counts-out").map(PathBuf::from);
    let dump = option("--dump").map(PathBuf::from);
    let dspark_path = option("--dspark").map(PathBuf::from);
    let gpus: usize = option("--gpus").map_or(1, |value| value.parse().unwrap());
    let split: Option<u64> = option("--split").map(|value| value.parse().unwrap());
    let tensor_parallel = args.iter().position(|arg| arg == "--tp").map(|at| { args.remove(at); }).is_some();
    let path = PathBuf::from(args.first().ok_or("usage: inkling MODEL.gguf [--prompt TEXT | --tokens FILE]")?);
    let file = std::fs::File::open(&path).map_err(|exc| exc.to_string())?;
    let header = straydog_gguf::inspect(&mut std::io::BufReader::new(&file)).map_err(|exc| exc.to_string())?;
    if header.architecture != "inkling2_loop" {
        return Err(format!("{} is {}, not inkling2_loop", path.display(), header.architecture));
    }
    // SAFETY: a read-only mapping of a file this process does not write.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|exc| exc.to_string())?;
    let started = std::time::Instant::now();
    let mut devices = Vec::new();
    let mut uploads = Vec::new();
    let mut info = HashMap::new();
    // (partial residency: prioritize looped layers (executed `passes` times per token) or global --counts frequency within experts_gib)
    let routed = |name: &str| name.ends_with("ffn_gate_up_exps.weight") || name.ends_with("ffn_down_exps.weight");
    let expert_count = header.metadata.get("inkling2_loop.expert_count").and_then(Metadata::integer).ok_or("no expert count")? as usize;
    let layer_count = header.metadata.get("inkling2_loop.block_count").and_then(Metadata::integer).ok_or("no block count")? as usize;
    let loop_start = header.metadata.get("inkling2_loop.loop.start").and_then(Metadata::integer).unwrap_or(0) as usize;
    let loop_end = header.metadata.get("inkling2_loop.loop.end").and_then(Metadata::integer).unwrap_or(0) as usize;
    let loop_passes = header.metadata.get("inkling2_loop.loop.count").and_then(Metadata::integer).unwrap_or(1) as usize;
    let routed_bytes: u64 = header.tensors.iter().filter(|tensor| routed(&tensor.name)).map(|tensor| tensor.bytes).sum();
    let layer_of = |name: &str| name.strip_prefix("blk.").and_then(|rest| rest.split('.').next()).and_then(|il| il.parse::<usize>().ok());
    let mut layer_routed_bytes = vec![0u64; layer_count];
    for tensor in &header.tensors {
        if let Some(il) = layer_of(&tensor.name) {
            if routed(&tensor.name) && il < layer_count {
                layer_routed_bytes[il] += tensor.bytes;
            }
        }
    }
    let counts: Option<Vec<u32>> = match &counts_in {
        Some(file) => Some(std::fs::read(file).map_err(|exc| exc.to_string())?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()),
        None => None,
    };
    let partial_mode = experts_gib.is_some();
    let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); layer_count];
    let mut placed_bytes: u64 = 0;
    if let Some(gib) = experts_gib {
        let budget = (gib * f64::from(1u32 << 30)) as u64;
        if let Some(counts) = &counts {
            // Global greedy by choice count (counts already accumulates across loop passes, so count == expected CPU bytes saved / VRAM byte)
            let mut all: Vec<(u32, usize, usize, u64)> = Vec::with_capacity(layer_count * expert_count);
            for il in 0..layer_count {
                let per_exp = layer_routed_bytes[il] / expert_count as u64;
                for e in 0..expert_count {
                    all.push((counts.get(il * expert_count + e).copied().unwrap_or(0), il, e, per_exp));
                }
            }
            all.sort_by_key(|&(c, il, e, _)| (std::cmp::Reverse(c), !(loop_start..loop_end).contains(&il), il, e));
            for (_, il, e, per_exp) in all {
                if placed_bytes + per_exp <= budget {
                    chosen[il].push(e);
                    placed_bytes += per_exp;
                }
            }
            for list in &mut chosen { list.sort_unstable(); }
        } else {
            // Without counts: fill looped layers (executed `loop_passes` times/tok) completely first, then outer layers whole-layer-first
            let mut layer_order: Vec<usize> = (0..layer_count).collect();
            layer_order.sort_by_key(|&il| {
                let mult = if (loop_start..loop_end).contains(&il) { loop_passes } else { 1 };
                (std::cmp::Reverse(mult), layer_routed_bytes[il], il)
            });
            for il in layer_order {
                let per_exp = (layer_routed_bytes[il] / expert_count as u64).max(1);
                let rem = budget.saturating_sub(placed_bytes);
                let take = ((rem / per_exp) as usize).min(expert_count);
                chosen[il] = (0..take).collect();
                placed_bytes += take as u64 * per_exp;
            }
        }
    } else {
        for il in 0..layer_count { chosen[il] = (0..expert_count).collect(); }
        placed_bytes = routed_bytes;
    }
    let layer_is_partial = |il: usize| partial_mode && chosen[il].len() < expert_count;
    for ordinal in 0..gpus {
        let mut gpu = Backend::new(ordinal, (vram * f64::from(1u32 << 30)) as u64)?;
        // (a batch's dense projections as GEMMs, and decode projections on the wide Q8/DP4A kernels)
        gpu.configure_gemm(16, false)?;
        gpu.wide_q8_decode()?;
        let mut buffers = HashMap::new();
        for tensor in &header.tensors {
            let bytes = &map[tensor.offset as usize..(tensor.offset + tensor.bytes) as usize];
            info.insert(tensor.name.clone(), (tensor.quant_type, tensor.dimensions.clone()));
            match layer_of(&tensor.name) {
                Some(il) if partial_mode && routed(&tensor.name) && chosen[il].len() < expert_count => {
                    // (the layer's chosen experts, one after another)
                    let per_expert = bytes.len() / expert_count;
                    let packed: Vec<u8> = chosen[il].iter().flat_map(|&e| bytes[e * per_expert..(e + 1) * per_expert].iter().copied()).collect();
                    if !packed.is_empty() {
                        buffers.insert(tensor.name.clone(), gpu.upload_bytes(&packed)?);
                    }
                }
                _ => { buffers.insert(tensor.name.clone(), gpu.upload_bytes(bytes)?); }
            }
        }
        devices.push(gpu);
        uploads.push(buffers);
    }
    eprintln!("uploaded {} tensors to {gpus} device(s) in {:.1} s", header.tensors.len(), started.elapsed().as_secs_f64());
    if partial_mode {
        let full_layers = (0..layer_count).filter(|&il| chosen[il].len() == expert_count).count();
        let part_layers = layer_count - full_layers;
        eprintln!("partial residency: {full_layers} full + {part_layers} partial layers ({:.2} of {:.2} GiB)",
                  placed_bytes as f64 / f64::from(1u32 << 30), routed_bytes as f64 / f64::from(1u32 << 30));
    }
    let mapped = |name: &str| -> *const c_void {
        header.tensors.iter().find(|tensor| tensor.name == name).map_or(std::ptr::null(), |tensor| map[tensor.offset as usize..].as_ptr() as *const c_void)
    };
    let mut tables: Vec<Vec<*const c_void>> = Vec::new();
    let mut engines = Vec::new();
    let mut described = Vec::new();
    let mut split_at = 0;
    for (index, buffers) in uploads.iter().enumerate() {
    let pointer = |name: &str| -> *const c_void { buffers.get(name).map_or(std::ptr::null(), |buffer| buffer.base() as *const c_void) };
    let floats = |name: &str| pointer(name) as *const f32;
    let matrix = |name: &str| -> ffi::sd_ink_matrix {
        match info.get(name) {
            Some((kind, dims)) => ffi::sd_ink_matrix { data: pointer(name), rows: dims[1], cols: dims[0], kind: *kind as i32 },
            None => ffi::sd_ink_matrix { data: std::ptr::null(), rows: 0, cols: 0, kind: 0 },
        }
    };
    let key = |name: &str| -> Result<&Metadata, String> {
        header.metadata.get(&format!("inkling2_loop.{name}")).ok_or_else(|| format!("no inkling2_loop.{name}"))
    };
    let integer = |name: &str| -> Result<u64, String> { key(name)?.integer().map(|value| value as u64).ok_or_else(|| format!("{name} is not an integer")) };
    let float = |name: &str| -> Result<f32, String> { key(name)?.float().map(|value| value as f32).ok_or_else(|| format!("{name} is not a number")) };
    let layers = integer("block_count")? as usize;
    let swa: Vec<bool> = key("attention.sliding_window_pattern")?.array().ok_or("no window pattern")?.iter()
        .map(|value| matches!(value, Metadata::Bool(true))).collect();
    let (loop_start, loop_end) = (integer("loop.start")?, integer("loop.end")?);
    let mut plan = Vec::new();
    for il in 0..layers {
        let t = |suffix: &str| format!("blk.{il}.{suffix}");
        let res_queries = info.get(&t("attn_res_query.weight")).map_or(0, |(_, dims)| dims.get(1).copied().unwrap_or(1));
        // SAFETY: plain data, every field set below or zero.
        let mut layer: ffi::sd_ink_layer = unsafe { std::mem::zeroed() };
        layer.q = matrix(&t("attn_q.weight"));
        layer.k = matrix(&t("attn_k.weight"));
        layer.v = matrix(&t("attn_v.weight"));
        layer.gate = matrix(&t("attn_gate.weight"));
        layer.out = matrix(&t("attn_output.weight"));
        layer.rel = matrix(&t("attn_rel.weight"));
        layer.sink = matrix(&t("attn_sink_proj.weight"));
        layer.k_dyn = matrix(&t("attn_k_conv_proj.weight"));
        layer.v_dyn = matrix(&t("attn_v_conv_proj.weight"));
        layer.router = matrix(&t("ffn_gate_inp.weight"));
        layer.attn_norm = floats(&t("attn_norm.weight"));
        layer.q_norm = floats(&t("attn_q_inp_norm.weight"));
        layer.k_norm = floats(&t("attn_k_inp_norm.weight"));
        layer.v_norm = floats(&t("attn_v_inp_norm.weight"));
        layer.q_clip = floats(&t("attn_q_clip.weight"));
        layer.rel_clip = floats(&t("attn_rel_clip.weight"));
        layer.rel_bias = floats(&t("attn_rel_bias.weight"));
        layer.k_conv = floats(&t("attn_k_conv.weight"));
        layer.v_conv = floats(&t("attn_v_conv.weight"));
        layer.attn_post_conv = floats(&t("attn_post_conv.weight"));
        layer.ffn_post_conv = floats(&t("ffn_post_conv.weight"));
        layer.attn_res_query = floats(&t("attn_res_query.weight"));
        layer.attn_res_queries = res_queries;
        layer.ffn_res_query = floats(&t("ffn_res_query.weight"));
        layer.ffn_norm = floats(&t("ffn_norm.weight"));
        layer.probs_bias = floats(&t("exp_probs_b.bias"));
        layer.gate_up = pointer(&t("ffn_gate_up_exps.weight"));
        layer.down = pointer(&t("ffn_down_exps.weight"));
        layer.gate_up_scale = floats(&t("ffn_gate_up_exps.scale"));
        layer.down_scale = floats(&t("ffn_down_exps.scale"));
        layer.expert_kind = info.get(&t("ffn_gate_up_exps.weight")).map_or(0, |(kind, _)| *kind as i32);
        layer.down_kind = info.get(&t("ffn_down_exps.weight")).map_or(0, |(kind, _)| *kind as i32);
        if layer_is_partial(il) {
            for (name, host) in [("ffn_gate_up_exps", &mut layer.gate_up_host), ("ffn_down_exps", &mut layer.down_host)] {
                let tensor = header.tensors.iter().find(|tensor| tensor.name == t(&format!("{name}.weight"))).ok_or("no routed experts")?;
                let per_expert = tensor.bytes as usize / expert_count;
                let base = pointer(&t(&format!("{name}.weight"))) as *const u8;
                let mut table = vec![std::ptr::null::<c_void>(); expert_count];
                for (slot, &e) in chosen[il].iter().enumerate() {
                    table[e] = base.wrapping_add(slot * per_expert) as *const c_void;
                }
                tables.push(table);
                *host = mapped(&t(&format!("{name}.weight")));
            }
            layer.gate_up_experts = tables[tables.len() - 2].as_ptr();
            layer.down_experts = tables[tables.len() - 1].as_ptr();
            layer.gate_up_scale_host = mapped(&t("ffn_gate_up_exps.scale")) as *const f32;
            layer.down_scale_host = mapped(&t("ffn_down_exps.scale")) as *const f32;
        }
        layer.swa = i32::from(swa[il]);
        if (loop_start..loop_end).contains(&(il as u64)) {
            layer.msg_query = floats(&t("loop_msg_query.weight"));
            for (c, role) in ["q", "k", "v", "ffn"].iter().enumerate() {
                layer.ctrl_down[c] = matrix(&t(&format!("loop_{role}_ctrl_down.weight")));
                layer.ctrl_gain[c] = matrix(&t(&format!("loop_{role}_ctrl_gain.weight")));
                layer.ctrl_forget[c] = matrix(&t(&format!("loop_{role}_ctrl_forget.weight")));
            }
        }
        plan.push(layer);
    }
    let heads = key("attention.head_count")?.array().and_then(|items| items.first()).and_then(Metadata::integer).ok_or("no head count")? as u64;
    let kv_heads = key("attention.head_count_kv")?.array().and_then(|items| items.first()).and_then(Metadata::integer).ok_or("no kv heads")? as u64;
    let vocab = info.get("output.weight").ok_or("no output")?.1[1];
    // SAFETY: plain data, every field set below.
    let mut model: ffi::sd_ink_model = unsafe { std::mem::zeroed() };
    model.hidden = integer("embedding_length")?;
    model.heads = heads;
    model.kv_heads = kv_heads;
    model.head_dim = integer("attention.key_length")?;
    model.rel = integer("attention.relative_length")?;
    model.rel_extent = integer("attention.relative_extent")?;
    model.window = integer("attention.sliding_window")?;
    model.conv = integer("shortconv.l_cache")?;
    model.block = integer("attn_res.block_size")?;
    model.experts = integer("expert_count")?;
    model.used = integer("expert_used_count")?;
    model.ffn = integer("expert_feed_forward_length")?;
    model.vocab = vocab;
    model.vocab_unpadded = integer("vocab_size_unpadded")?;
    model.loop_start = loop_start;
    model.loop_end = loop_end;
    model.passes = integer("loop.count")?;
    model.rank = integer("loop.gate_rank")?;
    model.layers = layers as u64;
    model.log_floor = integer("attention.log_scale_floor")?;
    model.eps = float("attention.layer_norm_rms_epsilon")?;
    model.qk_clip = float("attention.qk_clip")?;
    model.rel_clip = float("attention.relative_clip")?;
    model.log_alpha = float("attention.log_scale_alpha")?;
    model.situ_beta = float("activation.situ_beta")?;
    model.situ_linear_beta = float("activation.situ_linear_beta")?;
    model.expert_scale = float("expert_weights_scale")?;
    model.softcap = float("final_logit_softcapping")?;
    model.embed = matrix("token_embd.weight");
    model.head = matrix("output.weight");
    model.embed_norm = floats("token_embd_norm.weight");
    model.output_norm = floats("output_norm.weight");
    model.output_res_query = floats("output_res_query.weight");
    model.layer = plan.as_ptr();
    // (two devices: the first takes the slots before the split; by default the split that evens their time out)
    let steps = model.layers + (model.passes - 1) * (model.loop_end - model.loop_start);
    let at = split.unwrap_or(steps / 2 + 2);
    split_at = at;
    let (begin, end) = match (gpus, index) { (1, _) => (0, u64::MAX), _ if tensor_parallel => (0, u64::MAX), (_, 0) => (0, at), _ => (at, u64::MAX) };
    let (part, parts) = if tensor_parallel && gpus > 1 { (index as u64, gpus as u64) } else { (0, 1) };
    let mut engine: *mut c_void = std::ptr::null_mut();
    // SAFETY: the model's pointers are this device's uploads, alive while `uploads` is.
    if unsafe { ffi::sd_ink_create_tp(devices[index].handle(), &model, context as u64, max_rows as u64, begin, end, part, parts, &mut engine) } != 0 {
        return Err(straydog_gpu::last_error().to_string());
    }
    engines.push(engine);
    described.push((model, plan));
    }
    if gpus > 1 && !tensor_parallel { eprintln!("the pass split at step {split_at}"); }
    if gpus > 1 && tensor_parallel {
        eprintln!("tensor-parallel halves on {gpus} devices");
        // SAFETY: the two live parts on their devices.
        if unsafe { ffi::sd_ink_link_tp(devices[0].handle(), engines[0], devices[1].handle(), engines[1]) } != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
    }
    let model = described[0].0;
    let mut drafter = match &dspark_path {
        Some(path) => {
            if gpus > 1 && !tensor_parallel {
                return Err("--dspark requires 1 GPU or --gpus 2 --tp".into());
            }
            let d = straydog_engine::arch::inkling2::dspark::InkDsparkDrafter::from_file(
                &mut devices[0], engines[0], path, &header, context)?;
            eprintln!("attached DSpark drafter {} (max {} draft tokens)", path.display(), d.max_draft());
            Some(d)
        }
        None => None,
    };
    let text = straydog_engine::text::Text::from_gguf(&header).map_err(|exc| exc.to_string())?;
    let tokens: Vec<u32> = match (&prompt, &tokens_file) {
        (_, Some(file)) => serde_json::from_slice(&std::fs::read(file).map_err(|exc| exc.to_string())?).map_err(|exc| exc.to_string())?,
        (Some(prompt), None) => text.encode(prompt).map_err(|exc| exc.to_string())?,
        (None, None) => return Err("give --prompt or --tokens".into()),
    };
    eprintln!("{} prompt tokens", tokens.len());
    let vocabulary = model.vocab_unpadded as usize;
    let mut logits = vec![0f32; vocabulary];
    let forward = |rows: &[u32], position: usize, logits: Option<&mut Vec<f32>>| -> Result<(), String> {
        let out = logits.map_or(std::ptr::null_mut(), |logits| logits.as_mut_ptr());
        // SAFETY: live engines on their devices, tokens and logits of the sizes given (or no logits).
        let status = unsafe {
            if engines.len() == 1 {
                ffi::sd_ink_forward(devices[0].handle(), engines[0], rows.as_ptr(), rows.len() as u64, position as u64, out)
            } else if tensor_parallel {
                ffi::sd_ink_forward_tp(devices[0].handle(), engines[0], devices[1].handle(), engines[1], rows.as_ptr(), rows.len() as u64,
                                       position as u64, out)
            } else {
                ffi::sd_ink_forward_pair(devices[0].handle(), engines[0], devices[1].handle(), engines[1], rows.as_ptr(), rows.len() as u64,
                                         position as u64, out)
            }
        };
        if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        Ok(())
    };
    let verify = |rows: &[u32], position: usize, out: &mut Vec<f32>| -> Result<(), String> {
        out.resize(rows.len() * vocabulary, 0.0);
        // SAFETY: live engines on their devices, tokens (<= 8) and logits buffer of rows.len() * vocabulary.
        let status = unsafe {
            if engines.len() == 1 {
                ffi::sd_ink_verify(devices[0].handle(), engines[0], rows.as_ptr(), rows.len() as u64, position as u64, out.as_mut_ptr())
            } else {
                ffi::sd_ink_verify_tp(devices[0].handle(), engines[0], devices[1].handle(), engines[1], rows.as_ptr(), rows.len() as u64,
                                      position as u64, out.as_mut_ptr())
            }
        };
        if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        Ok(())
    };
    let rewind = |keep: usize| -> Result<(), String> {
        for (gpu, &eng) in devices.iter().zip(&engines) {
            // SAFETY: live engine on its device.
            let status = unsafe { ffi::sd_ink_rewind(gpu.handle(), eng, keep as u64) };
            if status != 0 { return Err(straydog_gpu::last_error().to_string()); }
        }
        Ok(())
    };
    let read = std::time::Instant::now();
    let chunks = tokens.len().div_ceil(max_rows);
    for (index, chunk) in tokens.chunks(max_rows).enumerate() {
        // (the last batch's logits only: the earlier ones go on without waiting)
        let chunk_pos = index * max_rows;
        forward(chunk, chunk_pos, (index + 1 == chunks).then_some(&mut logits))?;
        if let Some(ds) = drafter.as_mut() {
            ds.inject(engines[0], chunk_pos, chunk.len())?;
        }
    }
    eprintln!("prompt read in {:.2} s", read.elapsed().as_secs_f64());
    if let Some(dump) = &dump {
        let bytes: Vec<u8> = logits.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(dump, bytes).map_err(|exc| exc.to_string())?;
    }
    let mut order: Vec<usize> = (0..vocabulary).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    for &token in &order[..5] {
        println!("top {token} {:.3} {:?}", logits[token], text.decode(&[token as u32]).unwrap_or_default());
    }
    let mut generated = Vec::new();
    let mut position = tokens.len();
    let mut next = order[0] as u32;
    let argmax = |slice: &[f32]| -> u32 {
        (0..slice.len()).max_by(|a, b| slice[*a].total_cmp(&slice[*b])).unwrap() as u32
    };
    let decode = std::time::Instant::now();
    if let Some(ds) = drafter.as_mut() {
        let peer = (engines.len() > 1).then(|| (devices[1].handle(), engines[1]));
        let mut vlogits = Vec::new();
        let mut steps = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut verify_ms = 0.0f64;
        let mut rewind_ms = 0.0f64;
        let mut inject_ms = 0.0f64;
        let mut argmax_ms = 0.0f64;
        while generated.len() < generate {
            generated.push(next);
            if generated.len() == generate {
                break;
            }
            let rem = generate - generated.len();
            let max_d = ds.max_draft().min(rem);
            let proposal = ds.draft(engines[0], peer, next, position, max_d, None)?;
            let drafts = proposal.map(|p| p.tokens).unwrap_or_default();
            if drafts.is_empty() {
                forward(&[next], position, Some(&mut logits))?;
                ds.inject(engines[0], position, 1)?;
                position += 1;
                next = argmax(&logits);
                steps += 1;
                continue;
            }
            let mut fed = Vec::with_capacity(1 + drafts.len());
            fed.push(next);
            fed.extend_from_slice(&drafts);
            let tv = std::time::Instant::now();
            verify(&fed, position, &mut vlogits)?;
            let step_verify_ms = 1e3 * tv.elapsed().as_secs_f64();
            verify_ms += step_verify_ms;
            let ta = std::time::Instant::now();
            let mut accepted = 0usize;
            let mut bonus = 0u32;
            let mut targets = Vec::with_capacity(drafts.len() + 1);
            for (i, &d_tok) in drafts.iter().enumerate() {
                let row = &vlogits[i * vocabulary..(i + 1) * vocabulary];
                let t_tok = argmax(row);
                targets.push(t_tok);
                if t_tok == d_tok {
                    accepted += 1;
                } else {
                    bonus = t_tok;
                    break;
                }
            }
            if accepted == drafts.len() {
                let last_row = &vlogits[drafts.len() * vocabulary..(drafts.len() + 1) * vocabulary];
                bonus = argmax(last_row);
                targets.push(bonus);
            }
            argmax_ms += 1e3 * ta.elapsed().as_secs_f64();
            if std::env::var_os("INK_DSPARK_DEBUG").is_some() && steps < 8 {
                eprintln!(
                    "  step={steps} pos={position} anchor={next:?}({:?}) drafts={drafts:?}({:?}) targets={targets:?}({:?}) acc={accepted}",
                    text.decode(&[next]).unwrap_or_default(),
                    drafts.iter().map(|&t| text.decode(&[t]).unwrap_or_default()).collect::<Vec<_>>(),
                    targets.iter().map(|&t| text.decode(&[t]).unwrap_or_default()).collect::<Vec<_>>(),
                );
            }
            let keep = 1 + accepted;
            let tr = std::time::Instant::now();
            rewind(keep)?;
            let step_rewind_ms = 1e3 * tr.elapsed().as_secs_f64();
            rewind_ms += step_rewind_ms;
            let ti = std::time::Instant::now();
            ds.inject(engines[0], position, keep)?;
            inject_ms += 1e3 * ti.elapsed().as_secs_f64();
            ds.record_verified(accepted, step_verify_ms + step_rewind_ms);
            position += keep;
            for &d_tok in &drafts[..accepted] {
                if generated.len() < generate {
                    generated.push(d_tok);
                }
            }
            next = bonus;
            steps += 1;
            total_drafted += drafts.len();
            total_accepted += accepted;
        }
        let seconds = decode.elapsed().as_secs_f64();
        let (runs, widths, draft_ms) = ds.take_stats();
        let avg_emit = generated.len() as f64 / steps.max(1) as f64;
        let accept_pct = if total_drafted > 0 { 100.0 * total_accepted as f64 / total_drafted as f64 } else { 0.0 };
        eprintln!("dspark: steps={steps} runs={runs} drafted={total_drafted} accepted={total_accepted} ({accept_pct:.1}%) avg_emit={avg_emit:.2} tok/step draft_ms={draft_ms:.1}ms ({:.2}ms) verify_ms={verify_ms:.1}ms ({:.2}ms) rewind_ms={rewind_ms:.1}ms inject_ms={inject_ms:.1}ms argmax_ms={argmax_ms:.1}ms hist={widths:?}",
                  draft_ms / runs.max(1) as f64, verify_ms / steps.max(1) as f64);
        println!("generated {} tokens in {seconds:.2} s ({:.1} tok/s): {:?}", generated.len(), generated.len() as f64 / seconds,
                 text.decode(&generated).unwrap_or_default());
    } else {
        for _ in 0..generate {
            generated.push(next);
            forward(&[next], position, Some(&mut logits))?;
            position += 1;
            next = argmax(&logits);
        }
        let seconds = decode.elapsed().as_secs_f64();
        println!("generated {} tokens in {seconds:.2} s ({:.1} tok/s): {:?}", generated.len(), generated.len() as f64 / seconds,
                 text.decode(&generated).unwrap_or_default());
    }
    if let Some(file) = &counts_out {
        let mut counts = vec![0u32; layer_count * expert_count];
        // SAFETY: a live engine on its device and room for its layers' counts.
        if unsafe { ffi::sd_ink_counts(devices[0].handle(), engines[0], counts.as_mut_ptr()) } != 0 {
            return Err(straydog_gpu::last_error().to_string());
        }
        std::fs::write(file, counts.iter().flat_map(|count| count.to_le_bytes()).collect::<Vec<u8>>()).map_err(|exc| exc.to_string())?;
        eprintln!("expert choices written to {}", file.display());
    }
    drop(drafter);
    for (gpu, &eng) in devices.iter().zip(&engines) {
        // SAFETY: live engine destroyed once before GPU drops.
        unsafe { ffi::sd_ink_destroy(gpu.handle(), eng) };
    }
    Ok(())
}
