//! The state of a system block (the system prompt with its tools), kept for the next start of the engine.
//!
//! The first request of an app that starts the engine carries the same block every time, a few thousand tokens that a small card reads in
//! twenty seconds. The engine saves its state at the end of that block (its root checkpoint). On Windows and Linux the server asks the worker
//! for that state once per run, after the reply, seals it for the user ([`crate::prefix_store`]: DPAPI, or a key the kernel's keyring holds
//! for the boot) in `<data dir>/prefix`, and at the next start, after the worker is ready, opens the file that start's settings key and hands
//! the state to the worker: behind ready, or ahead of a first request that came while it was read (runtime.rs serve), which takes it where
//! its prompt begins with the block. An on-demand bundle's worker (DeepSeek-V4.1) takes it as a root checkpoint. Elsewhere none of this is done.
//!
//! Which file a start takes is decided by a key: SHA-256 of the bundle, the engine's version and build, everything the worker's placement
//! decided that changes the state's layout or its numbers, and the tokens the state is held at ([`description`] lists them but the tokens).

#[cfg(any(windows, target_os = "linux"))]
use std::path::PathBuf;
#[cfg(any(windows, target_os = "linux"))]
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::config::Settings;

/// What a key depends on (but the tokens), as text: every line a fact, in this order.
#[cfg(any(windows, target_os = "linux", test))]
struct Facts<'a> {
    bundle: String,
    version: &'a str,
    build: &'a str,
    /// The worker's digest of the layout of its states.
    layout: &'a str,
    context: String,
    placement: String,
    devices: String,
    drafts: String,
    numerics: String,
}

#[cfg(any(windows, target_os = "linux", test))]
impl Facts<'_> {
    /// The facts without the engine's version and build ([`lasting_description`]).
    fn lasting(self) -> Self {
        Facts { version: "", build: "", ..self }
    }

    fn description(&self) -> String {
        format!("bundle {}\nversion {}\nbuild {}\nlayout {}\ncontext {}\nplacement {}\ndevices {}\ndrafts {}\nnumerics {}\n",
                self.bundle, self.version, self.build, self.layout, self.context, self.placement, self.devices, self.drafts, self.numerics)
    }
}

/// The LoRA adapters the worker attached, as the states they change depend on them: each one's SHA-256 and strength, in order; nothing
/// where there are none, so that a start without adapters keys its states as before.
#[cfg(any(windows, target_os = "linux", test))]
fn lora_facts(placement: &Value) -> String {
    placement["lora"]
        .as_array()
        .map(|adapters| {
            adapters.iter().map(|adapter| format!(" lora {}@{}", adapter["sha256"].as_str().unwrap_or("?"), adapter["strength"])).collect()
        })
        .unwrap_or_default()
}

/// The facts of this start: the settings it was given and what its worker said it placed (`ready`).
#[cfg(any(windows, target_os = "linux", test))]
fn facts<'a>(settings: &Settings, ready: &'a Value, build: &'a str) -> Option<Facts<'a>> {
    let placement = &ready["placement"];
    let layout = ready["prefix"]["layout"].as_str()?;
    // Serialized sequence states across Inkling-2-Mini, DeepSeek-V4.1, and Qwen store exact `0..position` rows independent
    // of the allocated context capacity (checking `position <= context` on restore), so small free-VRAM swings under
    // `--vram auto` that shift `ready["context"]` must not invalidate sealed prefix caches or kept conversations.
    let context = "any".to_string();
    Some(Facts {
        bundle: format!("{}/{}/{}", settings.bundle.model, settings.bundle.provider, settings.bundle.quant),
        version: env!("CARGO_PKG_VERSION"),
        build,
        layout,
        context,
        // (what the worker chose, which the settings leave to it: the budget, the batch, where the K/V is, how much is resident)
        placement: format!("resident {} partial {} kv-on-host {} prefill-batch {}", placement["resident"], placement["partial"], placement["host_kv"],
                           placement["prefill_batch_size"]),
        devices: format!("{} split {}", settings.gpu.iter().map(usize::to_string).collect::<Vec<_>>().join(","), placement["split_mode"]),
        drafts: ready["speculative_drafts"].to_string(),
        // (these change the numbers a state holds, not its layout; expert-keep appended only where the worker left experts out,
        // with the table it reports, the penalty included: states made under one table and penalty never mix with another's)
        numerics: match (placement["expert_keep"]["keep"].as_u64(), placement["expert_keep"]["table"].as_str()) {
            (Some(keep), Some(table)) => {
                let compact = if placement["expert_keep"]["compact"] == true { "+compact" } else { "" };
                format!(
                    "gemm {:?} min-batch {} expert-floor {:?} engram {:?} expert-keep {keep}@{table}{compact}",
                    settings.gemm, settings.gemm_min_batch, settings.expert_floor, settings.engram,
                )
            }
            _ => format!("gemm {:?} min-batch {} expert-floor {:?} engram {:?}", settings.gemm, settings.gemm_min_batch, settings.expert_floor, settings.engram),
        } + &lora_facts(placement),
    })
}

/// The text a key's prefix is made of ([`crate::prefix_store::key_prefix`]), or None when the worker offers no states (it is not a model that
/// keeps them).
#[cfg(any(windows, target_os = "linux", test))]
pub fn description(settings: &Settings, ready: &Value, build: &str) -> Option<String> {
    facts(settings, ready, build).map(|facts| facts.description())
}

/// [`description`] for a conversation kept across a stop: without the engine's version and build, which every deploy changes. What the
/// state's bytes must fit stays in it (the layout, the context, the placement, the numerics), and a state that does not fit the engines
/// to the byte is refused at import all the same. On a served machine, every start after a deploy deleted the kept conversation as another build's.
#[cfg(any(windows, target_os = "linux", test))]
pub fn lasting_description(settings: &Settings, ready: &Value) -> Option<String> {
    facts(settings, ready, "").map(|facts| facts.lasting().description())
}

/// A state saved, opened: what the worker is to be handed.
pub struct Restored {
    #[cfg(any(windows, target_os = "linux"))]
    opened: crate::prefix_store::Opened,
    /// What reading and opening it took, in seconds.
    pub seconds: f64,
}

impl Restored {
    pub fn state(&self) -> &[u8] {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.opened.state()
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            &[]
        }
    }
}

/// What the server keeps of a run's system block: where it saves the state and how it is keyed, and what the run has done about it.
pub struct Cache {
    #[cfg(any(windows, target_os = "linux"))]
    on: Option<Arc<On>>,
}

#[cfg(any(windows, target_os = "linux"))]
struct On {
    settings: Settings,
    directory: PathBuf,
    /// The executable's hash, made by a thread of its own.
    build: Arc<crate::prefix_store::Build>,
    state: Mutex<State>,
}

#[cfg(any(windows, target_os = "linux"))]
#[derive(Default)]
struct State {
    /// The root the last request made: its tokens, and their digest.
    root: Option<(u64, [u8; 32])>,
    /// This run has saved its state, or looked and found it saved, or tried.
    attempted: bool,
}

/// What a start's state is keyed on, and where it is kept.
#[cfg(any(windows, target_os = "linux"))]
struct Identity {
    store: crate::prefix_store::Store,
    prefix: [u8; 32],
}

/// A state the server is to ask its worker for and save.
pub struct Due {
    /// The tokens the state is held at, and their digest, as the worker says them.
    pub tokens: u64,
    pub digest: String,
    #[cfg(any(windows, target_os = "linux"))]
    identity: Identity,
    #[cfg(any(windows, target_os = "linux"))]
    digest_bytes: [u8; 32],
}

#[cfg(any(windows, target_os = "linux"))]
impl On {
    /// The identity of this start: its store, and the prefix of its keys. None when the worker offers no states, or the executable could not
    /// be read.
    fn identity(&self, ready: &Value) -> Option<Identity> {
        let build = match self.build.get() {
            Ok(build) => *build,
            Err(message) => {
                tracing::debug!("Straydog prefix: no state kept, the executable cannot be read ({message})");
                return None;
            }
        };
        let text: String = build.iter().map(|byte| format!("{byte:02x}")).collect();
        let description = description(&self.settings, ready, &text)?;
        let bundle = format!("{}-{}-{}", self.settings.bundle.model, self.settings.bundle.provider, self.settings.bundle.quant);
        Some(Identity { store: crate::prefix_store::Store::new(self.directory.clone(), &bundle, &build), prefix: crate::prefix_store::key_prefix(&description) })
    }

    /// The newest state this start may be handed, opened ([`crate::prefix_store::Store::take_newest`]).
    fn open_newest(&self, ready: &Value) -> Option<Restored> {
        let started = std::time::Instant::now();
        let identity = self.identity(ready)?;
        for deleted in identity.store.prune(None) {
            tracing::debug!("Straydog prefix: deleted {}", deleted.display());
        }
        let opened = identity.store.take_newest(crate::prefix_store::user_wrap(), &identity.prefix, straydog_engine::prefix::VERSION)?;
        Some(Restored { opened, seconds: started.elapsed().as_secs_f64() })
    }
}

impl Cache {
    #[cfg(any(windows, target_os = "linux"))]
    pub fn new(settings: &Settings) -> Cache {
        // (an on-demand bundle's worker takes a system block's state as a root checkpoint, `Session::import_root`)
        let on = settings.prefix_cache.then(|| {
            // (where the runtime directory and the home are not the server's to write, as under a service, the keyring's lock goes in the
            // folder the kept conversation's goes in, made for the user alone: the place is set once, by whichever store comes first, and
            // a served DeepSeek's prefix folder made with the umask's mode held neither store's lock)
            #[cfg(target_os = "linux")]
            crate::prefix_store::keyring_lock_beside(&settings.data_dir.join("conversation"));
            Arc::new(On {
                settings: settings.clone(),
                directory: settings.data_dir.join("prefix"),
                build: crate::prefix_store::shared_build(),
                state: Mutex::new(State::default()),
            })
        });
        Cache { on }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub fn new(_settings: &Settings) -> Cache {
        Cache {}
    }

    /// Start opening the state this start may be handed (the newest file whose key prefix is this start's), on a thread of its own. The server
    /// hands the result to the worker unless a request has begun by then. The files that no start of this build can use are deleted first.
    pub fn restore(&self, ready: &Value) -> Option<tokio::task::JoinHandle<Option<Restored>>> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            let (on, ready) = (self.on.clone()?, ready.clone());
            Some(tokio::task::spawn_blocking(move || on.open_newest(&ready)))
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = ready;
            None
        }
    }

    /// A request ended with this event: note the root it made, if it made one.
    pub fn note_done(&self, event: &Value) {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(on) = &self.on {
            let timings = &event["timings"];
            let digest = timings["root_digest"].as_str().and_then(crate::prefix_store::digest_from_hex);
            if let (Some(tokens), Some(digest)) = (timings["root_checkpoint"].as_u64(), digest) {
                let mut state = on.state.lock().unwrap();
                if !state.attempted {
                    state.root = Some((tokens, digest));
                }
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = event;
    }

    /// The state to ask the worker for now, if the last request made a root and this run has not saved a state, and no file holds it already.
    /// At most once a run: whatever comes of it, it is not asked for again.
    pub fn due(&self, ready: &Value) -> Option<Due> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            let on = self.on.as_ref()?;
            let (tokens, digest) = {
                let mut state = on.state.lock().unwrap();
                if state.attempted {
                    return None;
                }
                state.root.take()?
            };
            let identity = on.identity(ready)?;
            on.state.lock().unwrap().attempted = true;
            if identity.store.has(&identity.prefix, &crate::prefix_store::key_of(&identity.prefix, &digest)) {
                tracing::debug!("Straydog prefix: a file holds this block's state already");
                return None;
            }
            let hex = digest.iter().map(|byte| format!("{byte:02x}")).collect();
            Some(Due { tokens, digest: hex, identity, digest_bytes: digest })
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = ready;
            None
        }
    }
}

impl Due {
    /// Seal `state` and write its file, on a thread of its own, then prune the store; the log says how it went.
    pub fn save(self, state: Vec<u8>) -> tokio::task::JoinHandle<()> {
        tokio::task::spawn_blocking(move || {
            #[cfg(any(windows, target_os = "linux"))]
            {
                let started = std::time::Instant::now();
                let Due { tokens, identity, digest_bytes, .. } = self;
                match identity.store.save(crate::prefix_store::user_wrap(), straydog_engine::prefix::VERSION, &identity.prefix, &digest_bytes, state) {
                    Ok((path, bytes)) => {
                        tracing::info!("Straydog prefix: saved {tokens} tokens ({} MB) in {:.1} s", bytes >> 20, started.elapsed().as_secs_f64());
                        for deleted in identity.store.prune(Some(&path)) {
                            tracing::debug!("Straydog prefix: deleted {}", deleted.display());
                        }
                    }
                    Err(message) => tracing::warn!("Straydog prefix: not saved ({message})"),
                }
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            drop((self, state));
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn facts_of(change: impl Fn(&mut Value)) -> String {
        let mut ready = json!({"context": 262144, "speculative_drafts": 0, "prefix": {"version": 1, "layout": "aa"},
                               "placement": {"resident": false, "partial": true, "host_kv": true, "prefill_batch_size": 256,
                                             "vram_budgets": [5905580032u64], "split_mode": "experts"}});
        change(&mut ready);
        let bundle = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::MODEL), None, "UD-IQ1_S").unwrap();
        let facts = Facts { bundle: bundle.to_string(), version: "0.1.4", build: "b", layout: ready["prefix"]["layout"].as_str().unwrap(),
                            context: ready["context"].to_string(),
                            placement: format!("resident {} partial {} kv-on-host {} prefill-batch {}", ready["placement"]["resident"], ready["placement"]["partial"],
                                               ready["placement"]["host_kv"], ready["placement"]["prefill_batch_size"]),
                            devices: format!("0 split {}", ready["placement"]["split_mode"]), drafts: ready["speculative_drafts"].to_string(),
                            numerics: "gemm Fp16".into() };
        facts.description()
    }

    /// Every fact that changes what a state holds or how it is laid out changes the key's text: the layout, the context, the batch, where the K/V
    /// is, how much is resident, the split, the drafts. And what a start's budget leaves open, the VRAM it was given, does not: a card whose free
    /// memory moves a little between starts keeps its file.
    #[test]
    fn the_key_follows_what_changes_a_state() {
        let base = facts_of(|_| {});
        assert_eq!(base, facts_of(|_| {}));
        for (name, change) in [
            ("layout", Box::new(|ready: &mut Value| ready["prefix"]["layout"] = json!("bb")) as Box<dyn Fn(&mut Value)>),
            ("context", Box::new(|ready| ready["context"] = json!(131072))),
            ("batch", Box::new(|ready| ready["placement"]["prefill_batch_size"] = json!(1024))),
            ("K/V placement", Box::new(|ready| ready["placement"]["host_kv"] = json!(false))),
            ("residency", Box::new(|ready| ready["placement"]["resident"] = json!(true))),
            ("split", Box::new(|ready| ready["placement"]["split_mode"] = json!("layer"))),
            ("speculation", Box::new(|ready| ready["speculative_drafts"] = json!(3))),
        ] {
            assert_ne!(base, facts_of(change), "{name} does not change the key's text");
        }
        assert_eq!(base, facts_of(|ready| ready["placement"]["vram_budgets"] = json!([4_000_000_000u64])), "the budget a start was given is not a fact");
    }

    /// A kept conversation's key leaves out the version and the build, which a deploy changes, and keeps every fact of the state's own.
    #[test]
    fn a_kept_conversations_key_outlasts_a_deploy() {
        let facts = |version: &'static str, build: &'static str, context: &str| Facts {
            bundle: "deepseek41/unsloth/UD-IQ2_XXS".into(), version, build, layout: "aa", context: context.into(), placement: "p".into(),
            devices: "0,1 split experts".into(), drafts: "0".into(), numerics: "gemm Fp16".into() };
        assert_ne!(facts("0.1.15", "b", "262144").description(), facts("0.1.16", "c", "262144").description());
        let lasting = facts("0.1.15", "b", "262144").lasting().description();
        assert_eq!(lasting, facts("0.1.16", "c", "262144").lasting().description());
        assert!(lasting.contains("\nversion \nbuild \n"), "{lasting}");
        assert_ne!(lasting, facts("0.1.15", "b", "131072").lasting().description());
    }

    /// Inkling-2-Mini's sequence snapshot is independent of allocated context capacity (`position <= context` is checked at restore),
    /// so shifting `ready["context"]` between starts (e.g. from free-VRAM jitter under `--vram auto`) keeps the same cache key,
    /// while other architectures keep `context` in their key.
    #[test]
    fn inkling_prefix_key_ignores_context_capacity_shifts() {
        let settings = Settings {
            model: std::path::PathBuf::from("."),
            bundle: straydog_engine::bundle::Id {
                model: straydog_engine::bundle::INKLING,
                provider: straydog_engine::bundle::UNSLOTH,
                quant: "UD-Q8_K_XL",
            },
            engram: None,
            expert_floor: None,
            expert_keep: None,
            model_draft: None,
            model_vision: None,
            lora: Vec::new(),
            draft_max: 0,
            no_drafts: false,
            ctx_size: 262_144,
            batch_size: None,
            batch_derived: true,
            gpu: vec![0],
            split_mode: crate::config::SplitMode::Experts,
            vram: crate::config::Vram::Auto,
            state_ram: 0.0,
            row_cache: None,
            gemm: crate::config::Gemm::Fp16,
            gemm_min_batch: 2,
            host: "127.0.0.1".into(),
            port: 8080,
            api_key: None,
            api_key_file: None,
            alias: "Inkling".into(),
            temp: None,
            top_k: None,
            top_p: None,
            min_p: None,
            presence_penalty: None,
            seed: None,
            reasoning_effort: crate::config::Effort::High,
            startup_timeout: 180.0,
            log_file: None,
            verbose: false,
            data_dir: std::path::PathBuf::from("."),
            expert_ram: None,
            prefix_cache: true,
            keep_conversation: false,
            stop_on_stdin: false,
            parallel: straydog_engine::arch::served::ParallelMode::Single,
        };
        let ready_at = |arch: &str, ctx: u64, layout: &str| json!({
            "architecture": arch,
            "context": ctx,
            "speculative_drafts": 0,
            "prefix": {"version": 1, "layout": layout},
            "placement": {"partial": true, "devices": [0], "tensor parallel": false, "dspark": false},
        });
        let a = description(&settings, &ready_at(straydog_engine::arch::inkling2::ARCHITECTURE, 26_435, "inkling2_loop checkpoint 1"), "b").unwrap();
        let b = description(&settings, &ready_at(straydog_engine::arch::inkling2::ARCHITECTURE, 18_000, "inkling2_loop checkpoint 1"), "b").unwrap();
        assert_eq!(a, b, "Inkling key must stay identical across context shifts");
        let c = description(&settings, &ready_at("deepseek41", 262_144, "deepseek41 checkpoint 1"), "b").unwrap();
        let d = description(&settings, &ready_at("deepseek41", 131_072, "deepseek41 checkpoint 1"), "b").unwrap();
        assert_eq!(c, d, "DeepSeek-V4.1 key must also stay identical across context shifts");
        let e = description(&settings, &ready_at("qwen4exp", 262_144, "qwen4exp layout"), "b").unwrap();
        let f = description(&settings, &ready_at("qwen4exp", 131_072, "qwen4exp layout"), "b").unwrap();
        assert_eq!(e, f, "Qwen key must also stay identical across context shifts");
    }

    #[test]
    fn expert_keep_appends_to_numerics_only_when_active() {
        let mut settings = Settings {
            model: std::path::PathBuf::from("."),
            bundle: straydog_engine::bundle::BUNDLES[0],
            engram: None,
            expert_floor: None,
            expert_keep: None,
            model_draft: None,
            model_vision: None,
            lora: Vec::new(),
            draft_max: 0,
            no_drafts: false,
            ctx_size: 262_144,
            batch_size: None,
            batch_derived: true,
            gpu: vec![0, 1],
            split_mode: crate::config::SplitMode::Experts,
            vram: crate::config::Vram::Auto,
            state_ram: 0.0,
            row_cache: None,
            gemm: crate::config::Gemm::Fp16,
            gemm_min_batch: 2,
            host: "127.0.0.1".into(),
            port: 8080,
            api_key: None,
            api_key_file: None,
            alias: "DS".into(),
            temp: None,
            top_k: None,
            top_p: None,
            min_p: None,
            presence_penalty: None,
            seed: None,
            reasoning_effort: crate::config::Effort::High,
            startup_timeout: 180.0,
            log_file: None,
            verbose: false,
            data_dir: std::path::PathBuf::from("."),
            expert_ram: None,
            prefix_cache: true,
            keep_conversation: false,
            stop_on_stdin: false,
            parallel: straydog_engine::arch::served::ParallelMode::Single,
        };
        let ready = json!({
            "architecture": "deepseek41",
            "context": 262_144,
            "speculative_drafts": 3,
            "prefix": {"version": 1, "layout": "deepseek41 checkpoint 1"},
            "placement": {"resident": false, "partial": true, "host_kv": false, "prefill_batch_size": 32768, "split_mode": "experts"},
        });
        let base = lasting_description(&settings, &ready).unwrap();
        assert!(!base.contains("expert-keep"), "default None must not alter existing lasting keys: {base}");
        // (asked for, but the worker ran every expert: the keys of a start never asked)
        settings.expert_keep = Some(320);
        assert_eq!(lasting_description(&settings, &ready).unwrap(), base);
        let left_out = |keep: u64, table: &str| {
            let mut ready = ready.clone();
            ready["placement"]["expert_keep"] = json!({"keep": keep, "table": table});
            lasting_description(&settings, &ready).unwrap()
        };
        let kept320 = left_out(320, straydog_engine::arch::deepseek41::ranking_1214::RANKING_1214_ID);
        assert!(kept320.contains(&format!("expert-keep 320@{}", straydog_engine::arch::deepseek41::ranking_1214::RANKING_1214_ID)), "{kept320}");
        assert_ne!(base, kept320);
        assert_ne!(kept320, left_out(256, straydog_engine::arch::deepseek41::ranking_1214::RANKING_1214_ID));
        assert_ne!(kept320, left_out(320, "0badc0de"), "another table, other states");
        // Qwen3.8-Flash-Next hard vs soft penalty vs keep count must all produce distinct prefix keys.
        let qwen_hard_320 = left_out(320, straydog_engine::model::ranking_qwen38::RANKING_QWEN38_ID);
        let qwen_hard_256 = left_out(256, straydog_engine::model::ranking_qwen38::RANKING_QWEN38_ID);
        let soft_table = straydog_engine::model::ranking_qwen38::ExpertKeep::new(320)
            .unwrap()
            .with_penalty(Some(1.5))
            .unwrap()
            .table_id()
            .to_string();
        let qwen_soft_320 = left_out(320, &soft_table);
        assert_ne!(base, qwen_hard_320);
        assert_ne!(qwen_hard_320, qwen_hard_256);
        assert_ne!(qwen_hard_320, qwen_soft_320);
        assert_ne!(qwen_hard_320, kept320);
        // Physically compacted resident expert_keep must separate prefix keys from bias-masked expert_keep.
        let mut ready_compact = ready.clone();
        ready_compact["placement"]["expert_keep"] = json!({"keep": 320, "table": straydog_engine::model::ranking_qwen38::RANKING_QWEN38_ID, "compact": true});
        let qwen_compact_320 = lasting_description(&settings, &ready_compact).unwrap();
        assert!(qwen_compact_320.contains("+compact"), "{qwen_compact_320}");
        assert_ne!(qwen_compact_320, qwen_hard_320);
        ready_compact["placement"]["expert_keep"]["compact"] = json!(false);
        assert_eq!(lasting_description(&settings, &ready_compact).unwrap(), qwen_hard_320);
        // (a start with LoRA adapters keys its states apart, by each adapter's file and strength; one without keeps its keys as before)
        let adapted = |adapters: Value| {
            let mut ready = ready.clone();
            ready["placement"]["lora"] = adapters;
            lasting_description(&settings, &ready).unwrap()
        };
        assert_eq!(adapted(json!([])), base);
        let one = adapted(json!([{"file": "a.gguf", "sha256": "1afe", "strength": 1.0, "rank": 1, "weights": 105}]));
        assert!(one.contains(" lora 1afe@1.0"), "{one}");
        assert_ne!(one, base);
        assert_ne!(one, adapted(json!([{"file": "a.gguf", "sha256": "1afe", "strength": 1.1, "rank": 1, "weights": 105}])), "another strength");
        assert_ne!(one, adapted(json!([{"file": "a.gguf", "sha256": "2bcd", "strength": 1.0, "rank": 1, "weights": 105}])), "another file");
    }
}
