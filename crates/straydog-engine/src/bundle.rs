//! The pinned model bundles: every shard, resource and the drafter by size and SHA-256.

use serde_json::Value;

/// Qwen3.8-Flash-Next's manifest, compiled in: a binary authenticates exactly the bundles it was tested with.
pub const MANIFEST: &str = include_str!("assets.json");
/// Qwen4-35B-A3B's manifest, as Qwen3.8's ([`whole_manifest`]).
pub const QWEN4_MANIFEST: &str = include_str!("assets_qwen4.json");
/// The chunk digests of pinned files (see `digest::CHUNK_BYTES`), by whole-file SHA-256:
/// taken from files that matched their pins, compiled in like the manifest.
pub const CHUNKS: &str = include_str!("asset_chunks.json");
/// The fs-verity digests of pinned files (`crate::verity`), by whole-file SHA-256: taken from
/// files that matched their pins, compiled in like the chunk digests. A file's tree, built into
/// Straydog's data directory ([`tree_path`]), lets what is read again after loading be checked
/// block by block.
pub const VERITY: &str = include_str!("asset_verity.json");
pub const MODEL: &str = "Qwen3.8-Flash-Next";
/// Qwen4-35B-A3B: Qwen3.8-Flash-Next's architecture at a smaller size ([`crate::shape`]).
pub const QWEN4: &str = "Qwen4-35B-A3B";
/// DeepSeek-V4.1-Flash-1017: pinned for the installations that have it, set up no more ([`RETIRED`]).
pub const DEEPSEEK: &str = "DeepSeek-V4.1-Flash-1017";
/// DeepSeek-V4.1-Flash-1214: the DeepSeek-V4.1 that setup offers, on the same `deepseek41` architecture.
pub const DEEPSEEK_1214: &str = "DeepSeek-V4.1-Flash-1214";
/// Models whose bundles stay pinned, so that an installation that has one starts checked as before (its DSpark drafter and
/// vision encoder too), but that setup no longer offers or recommends, nor sets up unless the model is named: a later release
/// replaced them, and they are tested and measured no more.
/// Models whose bundles stay pinned for installations that have them, but which `straydog setup` no longer offers or recommends.
pub const RETIRED: [&str; 2] = [DEEPSEEK, INKLING];
/// Inkling-2-Mini, read on demand from its one GGUF (crate::arch::inkling2).
pub const INKLING: &str = "Inkling-2-Mini";
/// NemoChonk-Nano-95B-A7B-Preview, read on demand from its GGUF shards (crate::arch::nemochonk).
pub const NEMOCHONK: &str = "NemoChonk-Nano-95B-A7B-Preview";
/// Muse-Glimmer-1.5-30B, read on demand from its GGUF (crate::arch::muse_glimmer).
pub const MUSE_GLIMMER: &str = "Muse-Glimmer-1.5-30B";
/// The bundles' providers: who quantized the model.
pub const ISTA: &str = "ISTA-DASLab";
pub const UNSLOTH: &str = "Unsloth";

/// Every pinned bundle: Qwen3.8's, DeepSeek-V4.1's, Qwen4's, Inkling-2-Mini's, Muse-Glimmer-1.5-30B's, and NemoChonk's.
pub const BUNDLES: [Id; 20] = [
    Id { model: MODEL, provider: ISTA, quant: "Q2_0" },
    Id { model: MODEL, provider: ISTA, quant: "IQ2_XS" },
    Id { model: MODEL, provider: ISTA, quant: "IQ3_XXS" },
    Id { model: MODEL, provider: ISTA, quant: "IQ3_S" },
    Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ1_M" },
    Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ1_S" },
    Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ2_XS" },
    Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ3_XXS" },
    Id { model: DEEPSEEK_1214, provider: UNSLOTH, quant: "UD-IQ1_M" },
    Id { model: DEEPSEEK_1214, provider: UNSLOTH, quant: "UD-IQ2_XXS" },
    Id { model: DEEPSEEK, provider: UNSLOTH, quant: "UD-IQ2_XXS" },
    Id { model: DEEPSEEK, provider: ISTA, quant: "IQ2_XS" },
    Id { model: DEEPSEEK, provider: ISTA, quant: "IQ2_XXS" },
    Id { model: DEEPSEEK, provider: UNSLOTH, quant: "UD-IQ1_M" },
    Id { model: QWEN4, provider: UNSLOTH, quant: "UD-Q4_K_XL" },
    Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q4_K_XL" },
    Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q8_K_XL" },
    Id { model: MUSE_GLIMMER, provider: UNSLOTH, quant: "UD-Q4_K_XL" },
    Id { model: MUSE_GLIMMER, provider: UNSLOTH, quant: "Q8_0" },
    Id { model: NEMOCHONK, provider: UNSLOTH, quant: "UD-Q4_K_XL" },
];

/// The provider label of a bundle no release pins: the GGUF files of a directory given as the model, read as they are, with no pinned
/// size or SHA-256, no chunk hashes and no verity Merkle tree, and not watched for changes while served (a file changed under a running
/// server is the user's doing). Only for a model the engine computes: Qwen3.8's or Qwen4's architecture (qwen4exp) at a size
/// [`crate::shape`] knows, or DeepSeek-V4.1's (deepseek41).
pub const LOCAL: &str = "local";

/// A bundle no release pins ([`LOCAL`]): what [`register_local`] read of its directory.
#[derive(Debug, Clone)]
pub struct Local {
    pub id: Id,
    pub root: std::path::PathBuf,
    /// The GGUF `general.architecture` its shards declare: qwen4exp (loaded whole) or deepseek41 (read on demand).
    pub architecture: String,
    pub bundle: Bundle,
    pub footprint: Footprint,
    /// A DeepSeek-V4.1 bundle's shards and sidecars as [`on_demand`] gives them, every verity digest empty.
    pub on_demand: Option<OnDemand>,
}

/// The unpinned bundles this process registered (a server and its worker each register theirs from the same directory).
static LOCALS: std::sync::Mutex<Vec<Local>> = std::sync::Mutex::new(Vec::new());

/// The unpinned bundle `id`, if this process registered it.
pub fn local(id: Id) -> Option<Local> {
    LOCALS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).iter().find(|local| local.id == id).cloned()
}

/// Register the GGUF files of `root` that no release pins as a bundle of their own ([`LOCAL`]), and name it: the model the header
/// declares (any of the five supported architectures: `qwen4exp` for Qwen3.8/Qwen4 via [`crate::shape::Shape::of`], `deepseek41`,
/// `inkling2_loop`, `nemochonk`, or `muse-glimmer`), provider `local`, and the directory's name as its
/// quantization. The files of the model's architecture are its shards (one file, or the parts of a split one, in their order); a
/// DeepSeek-V4.1 bundle's Engram files there are its sidecars; other GGUFs there (a projector, a drafter) are not its files. A Qwen
/// model's resources the engine reads beside it (tokenizer.json, chat_template.jinja, config.json) must be there too, read as they are.
pub fn register_local(root: &std::path::Path) -> Result<Id, String> {
    let root = root.canonicalize().map_err(|exc| format!("model {}: {exc}", root.display()))?;
    if let Some(found) = LOCALS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).iter().find(|local| local.root == root) {
        return Ok(found.id);
    }
    let mut names: Vec<String> = std::fs::read_dir(&root).map_err(|exc| format!("model {}: {exc}", root.display()))?
        .flatten().filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.ends_with(".gguf")).collect();
    names.sort();
    // A file named as a pinned bundle's is that bundle's, which no fallback runs unchecked: one that does not match its pin (another size,
    // a split missing a part) is a damaged or partial download of it, to fetch again.
    for id in bundles() {
        let pinned: Vec<String> = shards(id).unwrap_or_default().into_iter().map(|asset| asset.name).collect();
        if let Some(name) = names.iter().find(|name| pinned.contains(name)) {
            return Err(format!("{}: {name} is a file of the pinned bundle {id} that does not match its pins: fetch it again                                 (`straydog fetch`); a file of one's own runs unchecked under another name", root.display()));
        }
    }
    // Every GGUF there, its header read whole as a GGUF (straydog_gguf::inspect: magic and version 3, the metadata, the architecture's
    // name, the alignment, the split numbering, every tensor's name, shape, whole quantization blocks and type, its data inside the file
    // and not overlapping another's): a file that is not a well-formed GGUF stops the start, whatever it is.
    let mut headers = Vec::new();
    for name in names {
        let file = std::fs::File::open(root.join(&name)).map_err(|exc| format!("{name}: {exc}"))?;
        let bytes = file.metadata().map_err(|exc| format!("{name}: {exc}"))?.len();
        let header = straydog_gguf::inspect(&mut std::io::BufReader::new(file)).map_err(|exc| format!("{name}: not a valid GGUF: {exc}"))?;
        headers.push((Asset { name, bytes, sha256: String::new() }, header));
    }
    // The model: the first part of the one GGUF (or split GGUF) of an architecture the engine computes; its parts by their split
    // numbers, every one there.
    const COMPUTED: [&str; 5] = [
        "qwen4exp",
        "deepseek41",
        crate::arch::inkling2::ARCHITECTURE,
        crate::arch::nemochonk::ARCHITECTURE,
        crate::arch::muse_glimmer::ARCHITECTURE,
    ];
    // (an adapter, `general.type = adapter`, names its model's architecture and is not a model: a LoRA beside the shards is not one)
    let adapter = |header: &straydog_gguf::ModelHeader| header.metadata.get("general.type").and_then(|value| value.text()) == Some("adapter");
    let mtp_sidecar = |header: &straydog_gguf::ModelHeader| {
        !header.tensors.iter().any(|t| t.name.starts_with("blk.0."))
            && header.tensors.iter().any(|t| t.name.starts_with("mtp.") || t.name.contains(".nextn."))
    };
    let firsts: Vec<usize> = (0..headers.len())
        .filter(|&at| {
            COMPUTED.contains(&headers[at].1.architecture.as_str())
                && headers[at].1.shard_index == 0
                && !adapter(&headers[at].1)
                && !mtp_sidecar(&headers[at].1)
        })
        .collect();
    let first = match firsts[..] {
        [at] => at,
        [] => return Err(format!("{} holds no GGUF of a model Straydog computes (Qwen3.8's or Qwen4's, qwen4exp; DeepSeek-V4.1's, deepseek41; \
                                  Inkling-2-Mini's, inkling2_loop; NemoChonk's, nemochonk; Muse-Glimmer's, muse-glimmer)",
                                 root.display())),
        _ => return Err(format!("{} holds more than one model: {}", root.display(),
                                firsts.iter().map(|&at| headers[at].0.name.as_str()).collect::<Vec<_>>().join(", "))),
    };
    let architecture = headers[first].1.architecture.clone();
    let count = headers[first].1.shard_count;
    let mut shards = vec![headers[first].clone()];
    if count > 1 {
        // (llama.cpp's split names: NAME-0000k-of-0000N.gguf)
        let name = &headers[first].0.name;
        let suffix = format!("-00001-of-{count:05}.gguf");
        let stem = name.strip_suffix(&suffix)
            .ok_or_else(|| format!("{name}: the first of {count} parts is not named …{suffix}"))?;
        for index in 1..count {
            let part = format!("{stem}-{:05}-of-{count:05}.gguf", index + 1);
            let (asset, header) = headers.iter().find(|(asset, _)| asset.name == part)
                .ok_or_else(|| format!("{}: part {} of {count} of {name} is missing ({part})", root.display(), index + 1))?;
            // (a DeepSeek-V4.1 split's last part may be the Engram file made before the split layout, a GGUF of its own: as pinned ones are)
            let engram_last = architecture == "deepseek41" && index + 1 == count && header.architecture == ENGRAM_ARCHITECTURE
                && header.shard_index == 0 && header.shard_count == 1;
            if !engram_last && (header.shard_count != count || header.shard_index != index
                || !(header.architecture.is_empty() || header.architecture == architecture)) {
                return Err(format!("{part}: its split numbering ({} of {}) or architecture ({}) is not part {} of {count} of {name}",
                                   header.shard_index + 1, header.shard_count, header.architecture, index + 1));
            }
            shards.push((asset.clone(), header.clone()));
        }
    }
    let first = shards[0].1.clone();
    let deepseek = architecture == "deepseek41";
    // (Inkling-2-Mini and NemoChonk: read on demand from their GGUFs alone, as DeepSeek-V4.1 is)
    let inkling = architecture == crate::arch::inkling2::ARCHITECTURE;
    let nemochonk = architecture == crate::arch::nemochonk::ARCHITECTURE;
    let muse = architecture == crate::arch::muse_glimmer::ARCHITECTURE;
    let on_demand_arch = deepseek || inkling || nemochonk || muse;
    // (Qwen's shape by its declared sizes; DeepSeek-V4.1's hyperparameters are read again when the model is placed, where a bundle that keeps
    // Engram's in tensors gives them)
    let shape = if on_demand_arch { None } else { Some(crate::shape::Shape::of(&first)?) };
    let is_1214 = deepseek
        && (first.metadata.get("general.version").and_then(|value| value.text()) == Some("1214")
            || first.metadata.get("general.name").and_then(|value| value.text()).is_some_and(|name| name.contains("1214")));
    let model = if muse {
        MUSE_GLIMMER
    } else if nemochonk {
        NEMOCHONK
    } else if inkling {
        INKLING
    } else if is_1214 {
        DEEPSEEK_1214
    } else {
        shape.map_or(DEEPSEEK, |shape| shape.model)
    };
    // A DeepSeek-V4.1 bundle's Engram files beside it, read on demand as its shards are.
    let sidecars: Vec<Sidecar> = if deepseek {
        headers.iter().filter(|(asset, header)| header.architecture == ENGRAM_ARCHITECTURE
                && !shards.iter().any(|(shard, _)| shard.name == asset.name))
            .map(|(asset, header)| Sidecar { asset: asset.clone(), verity: String::new(), architecture: header.architecture.clone() }).collect()
    } else {
        Vec::new()
    };
    let resources = if on_demand_arch { Vec::new() } else {
        ["tokenizer.json", "chat_template.jinja", "config.json"].map(|name| {
            let bytes = std::fs::metadata(root.join(name)).map_err(|exc| format!("{}: {name} is needed beside the model: {exc}", root.display()))?.len();
            Ok::<_, String>(Asset { name: name.to_string(), bytes, sha256: String::new() })
        }).into_iter().collect::<Result<Vec<_>, _>>()?
    };
    // (what each tensor is by how the engine places it, as examples/asset_footprint.rs sums a pinned bundle's)
    let (mut dense, mut experts, mut tables) = (0u64, 0u64, 0u64);
    let sidecar_headers = headers.iter().filter(|(asset, _)| sidecars.iter().any(|sidecar| sidecar.asset.name == asset.name)).map(|(_, header)| header);
    for header in shards.iter().map(|(_, header)| header).chain(sidecar_headers) {
        for tensor in &header.tensors {
            let sum = if tensor.name.ends_with("_exps.weight") {
                &mut experts
            } else if crate::pinned::gathered(&tensor.name) {
                &mut tables
            } else {
                &mut dense
            };
            *sum += tensor.bytes;
        }
    }
    // (DeepSeek-V4.1's state a token by its compressed layers, as a pinned bundle's; one whose metadata does not give them takes a pinned one's)
    let state_per_token = match shape {
        Some(shape) => crate::model::state_per_token(true, shape),
        // (Inkling-2-Mini: the K and V rows of its 8 full-attention layer slots in FP16; the 40 sliding-window slots keep rings of the
        // window and a batch whatever the context)
        None if inkling => 8 * 2 * 1024 * 2,
        None if nemochonk => crate::arch::nemochonk::Hparams::from_header(&first)
            .map(|hp| hp.kv_bytes_per_token())
            .unwrap_or(10_240),
        None if muse => crate::arch::muse_glimmer::Hparams::from_header(&first)
            .map(|hp| hp.full_kv_bytes_per_position())
            .unwrap_or(13 * 2 * 256 * 2),
        None => match crate::arch::deepseek41::Hparams::from_header(&first) {
            Ok(hp) => hp.layers.iter().enumerate()
                .filter_map(|(layer, plan)| plan.compressed.filter(|compressed| compressed.kv_source == layer))
                .map(|compressed| 2 * (hp.head_dim + hp.index_dim) as u64 / compressed.ratio as u64)
                .sum(),
            Err(_) => footprint(BUNDLES.into_iter().find(|id| id.model == DEEPSEEK).ok_or("no pinned DeepSeek-V4.1 bundle")?)?.state_per_token,
        },
    };
    let footprint = Footprint { dense, experts, tables, state_per_token };
    // (Qwen3.8's MTP drafter is a file of its own, pinned: an unpinned bundle of it reads the pinned drafter as a pinned one does)
    let drafter = if on_demand_arch { None } else {
        BUNDLES.into_iter().find(|id| id.model == model && !id.is_on_demand()).map(bundle).transpose()?.and_then(|pinned| pinned.drafter)
    };
    let label = root.file_name().and_then(|name| name.to_str()).filter(|name| !name.is_empty()).unwrap_or("unpinned");
    let id = Id { model, provider: LOCAL, quant: Box::leak(label.to_string().into_boxed_str()) };
    let shard_assets: Vec<Asset> = shards.into_iter().map(|(asset, _)| asset).collect();
    let on_demand = on_demand_arch.then(|| OnDemand {
        model: model.to_string(), architecture: architecture.clone(), quantization: id.quant.to_string(), shards: shard_assets.clone(),
        verity: vec![String::new(); shard_assets.len()], resources: Vec::new(), sidecars,
    });
    let bundle = Bundle { quantization: id.quant.to_string(), shards: shard_assets, resources, drafter };
    LOCALS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(Local { id, root, architecture, bundle, footprint, on_demand });
    Ok(id)
}

/// An unpinned bundle's own table (its engram/PLE rows, gathered by row): the shard that holds a gathered tensor, at that tensor's
/// precision (the names [`TABLE_PRECISIONS`] has; another type by its number). None where no shard holds one.
fn local_table(id: Id) -> Result<Option<Table>, String> {
    let local = local(id).ok_or_else(|| format!("{id} is not registered"))?;
    for asset in &local.bundle.shards {
        let file = std::fs::File::open(local.root.join(&asset.name)).map_err(|exc| format!("{}: {exc}", asset.name))?;
        let header = straydog_gguf::inspect(&mut std::io::BufReader::new(file)).map_err(|exc| format!("{}: {exc}", asset.name))?;
        if let Some(tensor) = header.tensors.iter().find(|tensor| crate::pinned::gathered(&tensor.name)) {
            let precision = match tensor.quant_type {
                30 => "BF16".to_string(),
                8 => "Q8_0".to_string(),
                7 => "Q5_1".to_string(),
                20 => "IQ4_NL".to_string(),
                other => format!("type {other}"),
            };
            return Ok(Some(Table { precision, asset: asset.clone(), bundled: true }));
        }
    }
    Ok(None)
}

/// Names earlier releases gave a bundle (their settings files hold them): DeepSeek-V4.1's ISTA-DASLab
/// bundles by their files' GSQ-RCO names, the model without its release.
const FORMER_QUANTS: [(&str, Id); 2] = [
    ("GSQ-RCO-IQ2_XS", Id { model: DEEPSEEK, provider: ISTA, quant: "IQ2_XS" }),
    ("GSQ-RCO-IQ2_XXS", Id { model: DEEPSEEK, provider: ISTA, quant: "IQ2_XXS" }),
];
const FORMER_MODELS: [(&str, &str); 1] = [("DeepSeek-V4.1-Flash", DEEPSEEK)];

/// Whether `quant` is a name an earlier release gave a bundle ([`FORMER_QUANTS`]): it names its bundle's model too.
pub fn is_former_quant(quant: &str) -> bool {
    FORMER_QUANTS.iter().any(|(former, _)| *former == quant)
}

/// A model with pinned bundles: who made it and the license its weights are under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Model {
    pub name: &'static str,
    pub creator: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
}

pub const MODELS: [Model; 7] = [
    Model { name: MODEL, creator: "Qwen", license: "Qwen Community License 1.0",
            license_url: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE" },
    Model { name: DEEPSEEK_1214, creator: "DeepSeek", license: "MIT",
            license_url: "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214" },
    Model { name: DEEPSEEK, creator: "DeepSeek", license: "MIT",
            license_url: "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017" },
    Model { name: QWEN4, creator: "Qwen", license: "Apache-2.0",
            license_url: "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE" },
    Model { name: INKLING, creator: "Thinking Machines", license: "Apache-2.0",
            license_url: "https://huggingface.co/thinkingmachines/Inkling-2-Mini" },
    Model { name: MUSE_GLIMMER, creator: "Meta", license: "Apache-2.0",
            license_url: "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B" },
    Model { name: NEMOCHONK, creator: "Mistral AI", license: "Mistral-5 Ecosystem Open-Weight License",
            license_url: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md" },
];

/// The model `name` (as [`MODELS`] has it).
pub fn model(name: &str) -> Option<Model> {
    MODELS.into_iter().find(|model| model.name == name)
}
/// What each bundle's tensors are by how the engine places them ([`Footprint`]), summed from the
/// pinned shards' headers (examples/asset_footprint.rs).
pub const FOOTPRINTS: &str = include_str!("asset_footprint.json");

/// A pinned bundle, named by three labels: the model, the provider who quantized it and the quantization.
/// Providers name their quantizations alike (IQ2_XS of ISTA-DASLab for both models, Unsloth's UD-IQ1_M
/// for both), so no one label names a bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id {
    pub model: &'static str,
    pub provider: &'static str,
    pub quant: &'static str,
}

impl Id {
    /// The pinned bundle these labels name (model and provider in any case, a label left out matching
    /// any): an error when they name none, or more than one.
    pub fn find(model: Option<&str>, provider: Option<&str>, quant: &str) -> Result<Id, String> {
        if provider.is_some_and(|provider| provider.eq_ignore_ascii_case(LOCAL)) {
            let fits = |id: &Id| model.is_none_or(|model| id.model.eq_ignore_ascii_case(model)) && id.quant == quant;
            return LOCALS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).iter().map(|local| local.id).find(fits)
                .ok_or_else(|| format!("no unpinned bundle {quant} is registered: give its directory as the model"));
        }
        if let Some(model) = model.filter(|model| matching(Some(model), None, None).is_empty()) {
            return Err(format!("unknown model {model}: {}", models().join(", ")));
        }
        match matching(model, provider, Some(quant))[..] {
            [id] => Ok(id),
            [] => {
                let known: Vec<String> = matching(model, provider, None).iter().map(Id::to_string).collect();
                Err(format!("unknown bundle {quant}: {}", known.join(", ")))
            }
            ref found => Err(format!("{quant} names {}: give the model and provider too",
                                     found.iter().map(Id::to_string).collect::<Vec<_>>().join(" and "))),
        }
    }

    /// Whether its shards are read on demand (DeepSeek-V4.1's) rather than loaded whole (Qwen3.8's).
    pub fn is_on_demand(self) -> bool {
        self.model == DEEPSEEK || self.model == DEEPSEEK_1214 || self.model == INKLING || self.model == NEMOCHONK || self.model == MUSE_GLIMMER
    }

    /// Whether no release pins it ([`LOCAL`]): its files are read as they are.
    pub fn is_local(self) -> bool {
        self.provider == LOCAL
    }
}

impl std::fmt::Display for Id {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} / {} / {}", self.model, self.provider, self.quant)
    }
}

/// The pinned bundles these labels fit (model and provider in any case, a label left out fitting any;
/// earlier releases' names fit the bundles they named).
pub fn matching(model: Option<&str>, provider: Option<&str>, quant: Option<&str>) -> Vec<Id> {
    let model = model.map(|name| FORMER_MODELS.iter().find(|(former, _)| former.eq_ignore_ascii_case(name)).map_or(name, |(_, now)| now));
    // (a former name is its bundle's three labels)
    let former = quant.and_then(|name| FORMER_QUANTS.iter().find(|(former, _)| *former == name)).map(|(_, id)| *id);
    let fits = |given: Option<&str>, label: &str| given.is_none_or(|given| label.eq_ignore_ascii_case(given));
    BUNDLES.into_iter()
        .filter(|id| fits(model, id.model) && fits(provider, id.provider))
        .filter(|id| match former {
            Some(former) => *id == former,
            None => quant.is_none_or(|quant| id.quant == quant),
        })
        .collect()
}

/// Every pinned bundle ([`BUNDLES`]).
pub fn bundles() -> impl Iterator<Item = Id> {
    BUNDLES.into_iter()
}

/// The models with pinned bundles, in [`BUNDLES`]' order.
pub fn models() -> Vec<&'static str> {
    let mut models: Vec<&'static str> = Vec::new();
    for id in BUNDLES {
        if !models.contains(&id.model) {
            models.push(id.model);
        }
    }
    models
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct Bundle {
    pub quantization: String,
    pub shards: Vec<Asset>,
    pub resources: Vec<Asset>,
    /// The MTP drafter's file of its own (Qwen3.8's); None where the model's GGUF holds its MTP layer (Qwen4's).
    pub drafter: Option<Asset>,
}

/// The manifest pinning a model's bundles that are loaded whole (the `qwen4exp` models'), parsed and checked.
fn whole_manifest(id: Id) -> Result<Value, String> {
    let text = match id.model {
        MODEL => MANIFEST,
        QWEN4 => QWEN4_MANIFEST,
        _ => return Err(format!("{id} is not a bundle loaded whole")),
    };
    let manifest: Value = serde_json::from_str(text).map_err(|exc| exc.to_string())?;
    if manifest["schema"] != 1 || manifest["model"] != id.model {
        return Err("unsupported Straydog model manifest".into());
    }
    if !BUNDLES.contains(&id) {
        return Err(format!("{id} is not a bundle loaded whole"));
    }
    Ok(manifest)
}

/// A bundle's list of shards in its manifest: its entry's, or the manifest's own for its first quantization.
fn listed_shards<'a>(manifest: &'a Value, id: Id) -> Result<&'a Value, String> {
    let entry = &manifest["bundles"][id.quant]["assets"];
    if entry.is_array() {
        Ok(entry)
    } else if manifest["quantization"] == id.quant {
        Ok(&manifest["assets"])
    } else {
        Err(format!("unsupported Straydog bundle: {id}"))
    }
}

fn asset(value: &Value) -> Result<Asset, String> {
    let name = value["name"].as_str().ok_or("manifest asset without a name")?;
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\']) {
        return Err("invalid Straydog asset name".into());
    }
    Ok(Asset {
        name: name.to_string(),
        bytes: value["bytes"].as_u64().ok_or("manifest asset without a size")?,
        sha256: value["sha256"].as_str().ok_or("manifest asset without a digest")?.to_string(),
    })
}

/// One of the bundles loaded whole (Qwen3.8's, Qwen4's): its shards with the model's resources and drafter.
pub fn bundle(id: Id) -> Result<Bundle, String> {
    if id.is_local() {
        return local(id).map(|local| local.bundle).ok_or_else(|| format!("{id} is not registered"));
    }
    let manifest = whole_manifest(id)?;
    let list = |value: &Value| -> Result<Vec<Asset>, String> {
        value.as_array().ok_or("manifest list missing")?.iter().map(asset).collect()
    };
    let drafter = match &manifest["drafter"] {
        Value::Null => None,
        drafter if drafter["kind"] == "mtp" => Some(asset(drafter)?),
        _ => return Err("Straydog drafter is not pinned in the model manifest".into()),
    };
    Ok(Bundle {
        quantization: id.quant.to_string(),
        shards: list(listed_shards(&manifest, id)?)?,
        resources: list(&manifest["resources"])?,
        drafter,
    })
}

/// What a bundle's tensors come to by how the engine places them: the `dense` weights every token
/// reads (they live in VRAM), the routed `experts` (VRAM slots over a host tier over the drive),
/// and the `tables` read by row from the drive (Qwen3.8's PLE table, DeepSeek-V4.1's Engram).
/// Headers and alignment are the little that is left of the shards' sizes. The sequence state grows
/// with the context by `state_per_token` bytes a token (K/V and the like, from the model's
/// hyperparameters: DeepSeek-V4.1's from the table, Qwen3.8's from the engine's own count, [`crate::model::state_per_token`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footprint {
    pub dense: u64,
    pub experts: u64,
    pub tables: u64,
    pub state_per_token: u64,
}

/// The footprint pinned for a bundle (the table's bundles by model, provider and quantization).
pub fn footprint(id: Id) -> Result<Footprint, String> {
    if id.is_local() {
        return local(id).map(|local| local.footprint).ok_or_else(|| format!("{id} is not registered"));
    }
    let table: Value = serde_json::from_str(FOOTPRINTS).map_err(|exc| exc.to_string())?;
    let entry = table["bundles"].get(id.model).and_then(|providers| providers.get(id.provider)).and_then(|bundles| bundles.get(id.quant))
        .ok_or_else(|| format!("no footprint pinned for {id}"))?;
    let bytes = |key: &str| entry[key].as_u64().ok_or_else(|| format!("footprint of {id} without {key}"));
    if table["schema"] != 3 {
        return Err("unsupported Straydog footprint table".into());
    }
    // (Qwen3.8's state is the engine's: the table's copy of it, 54,912 bytes, was made when the K/V was F32 and outlived it)
    let state_per_token = if architecture_of(id).as_deref() == Ok("qwen4exp") {
        crate::model::state_per_token(true, crate::shape::of_model(id.model).ok_or_else(|| format!("no shape for {id}"))?)
    } else {
        bytes("state_per_token")?
    };
    Ok(Footprint { dense: bytes("dense")?, experts: bytes("experts")?, tables: bytes("tables")?, state_per_token })
}

/// The pinned chunk digests of the file whose whole SHA-256 is `sha256`, if any.
pub fn chunk_digests(sha256: &str) -> Result<Option<Vec<String>>, String> {
    let chunks: Value = serde_json::from_str(CHUNKS).map_err(|exc| exc.to_string())?;
    if chunks["chunk_bytes"].as_u64() != Some(crate::digest::CHUNK_BYTES) {
        return Err("unsupported Straydog chunk digests".into());
    }
    let Some(list) = chunks["files"].get(sha256) else { return Ok(None) };
    let list = list.as_array().ok_or("invalid Straydog chunk digests")?;
    list.iter()
        .map(|digest| digest.as_str().map(str::to_string).ok_or_else(|| "invalid Straydog chunk digests".to_string()))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The pinned fs-verity digest (hex) of the file whose whole SHA-256 is `sha256`, if any.
pub fn verity_digest(sha256: &str) -> Result<Option<String>, String> {
    let table: Value = serde_json::from_str(VERITY).map_err(|exc| exc.to_string())?;
    if table["block_bytes"].as_u64() != Some(crate::verity::BLOCK as u64) {
        return Err("unsupported Straydog verity digests".into());
    }
    match table["files"].get(sha256) {
        None => Ok(None),
        Some(Value::String(digest)) if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) => {
            Ok(Some(digest.clone()))
        }
        Some(_) => Err("invalid Straydog verity digests".into()),
    }
}

/// A quantization's shards that have a pinned fs-verity digest, with it (hex): every shard of a
/// bundle read on demand, and of the others those pinned in [`VERITY`].
pub fn verity_pins(id: Id) -> Result<Vec<(Asset, String)>, String> {
    // (an unpinned bundle's files are read as they are: no Merkle tree)
    if id.is_local() {
        return Ok(Vec::new());
    }
    if id.is_on_demand() {
        let pins = on_demand(id)?;
        let sidecars = pins.sidecars.into_iter().map(|sidecar| (sidecar.asset, sidecar.verity));
        return Ok(pins.shards.into_iter().zip(pins.verity).chain(sidecars).collect());
    }
    let mut pins = Vec::new();
    for asset in bundle(id)?.shards {
        if let Some(digest) = verity_digest(&asset.sha256)? {
            pins.push((asset, digest));
        }
    }
    Ok(pins)
}

/// The directory beside (or inside) a Qwen3.8 bundle's that holds engram tables any of the model's bundles may read.
pub const ENGRAM_DIRECTORY: &str = "engram";

/// Table precisions from the most exact: a bundle reads the most exact table there is ([`table_in`]).
pub const TABLE_PRECISIONS: [&str; 4] = ["BF16", "Q8_0", "Q5_1", "IQ4_NL"];

/// A table a bundle may read its engram (PLE) rows from: its own last shard (`bundled`), or one of Unsloth's engram files,
/// the same rows at another precision, one tensor in a file of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub precision: String,
    pub asset: Asset,
    pub bundled: bool,
}

/// The tables a bundle may read: its own shard's first, then the engram files of the model's manifest; none for a bundle
/// whose last shard is not a table of its own.
pub fn tables(id: Id) -> Result<Vec<Table>, String> {
    if id.is_on_demand() {
        return Ok(Vec::new());
    }
    if id.is_local() {
        return local_table(id).map(|table| table.into_iter().collect());
    }
    let manifest = whole_manifest(id)?;
    let Some(precision) = manifest["bundles"][id.quant]["table"].as_str() else { return Ok(Vec::new()) };
    let shard = bundle(id)?.shards.last().cloned().ok_or("Straydog bundle without shards")?;
    let mut tables = vec![Table { precision: precision.to_string(), asset: shard, bundled: true }];
    // (a model may pin no tables of other precisions)
    for item in manifest["tables"]["assets"].as_array().into_iter().flatten() {
        let precision = item["precision"].as_str().ok_or("manifest table without a precision")?;
        tables.push(Table { precision: precision.to_string(), asset: asset(item)?, bundled: false });
    }
    Ok(tables)
}

/// Where a bundle in `root` may keep an engram table: in `root`, in `root/engram`, or in an `engram` directory beside
/// `root` (the model's bundles side by side share one).
pub fn engram_directories(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    [Some(root.to_path_buf()), Some(root.join(ENGRAM_DIRECTORY)), root.parent().map(|parent| parent.join(ENGRAM_DIRECTORY))]
        .into_iter().flatten().collect()
}

/// The table a bundle in `root` reads, and where: the one `STRAYDOG_ENGRAM` names ([`table_in_with`]).
pub fn table_in(root: &std::path::Path, id: Id) -> Result<Option<(Table, std::path::PathBuf)>, String> {
    let named = std::env::var("STRAYDOG_ENGRAM").ok().filter(|precision| !precision.is_empty());
    table_in_with(root, id, named.as_deref())
}

/// The table a bundle in `root` reads, and where: the one of `precision` when one is named (an error when it is not
/// there), else its own last shard, else the most exact of the model's engram files there ([`TABLE_PRECISIONS`]: a bundle
/// set up with one in its own shard's place). A larger table is read by choice alone: on a machine short of memory its rows
/// cost the experts' banks room (Q5_1 decoded a tenth slower than the shard's IQ4_NL on 62 GiB with 30 held by other
/// programs). None for a bundle without a table of its own, or when none is there.
pub fn table_in_with(root: &std::path::Path, id: Id, precision: Option<&str>) -> Result<Option<(Table, std::path::PathBuf)>, String> {
    let tables = tables(id)?;
    if tables.is_empty() {
        return Ok(None);
    }
    let rank = |table: &Table| TABLE_PRECISIONS.iter().position(|precision| *precision == table.precision).unwrap_or(TABLE_PRECISIONS.len());
    let mut found: Vec<(Table, std::path::PathBuf)> = Vec::new();
    for table in tables {
        let directories = if table.bundled { vec![root.to_path_buf()] } else { engram_directories(root) };
        if let Some(path) = directories.into_iter().map(|directory| directory.join(&table.asset.name)).find(|path| path.is_file()) {
            found.push((table, path));
        }
    }
    if let Some(precision) = precision {
        return found.into_iter().find(|(table, _)| table.precision.eq_ignore_ascii_case(precision)).map(Some)
            .ok_or_else(|| format!("engram {precision}: no such table for {id} in {} or its engram directories", root.display()));
    }
    found.sort_by_key(|(table, _)| (!table.bundled, rank(table)));
    Ok(found.into_iter().next())
}

/// Where the pinned engram tables come from (provisioning only).
pub fn table_source(table: &Table) -> Result<Source, String> {
    let manifest: Value = serde_json::from_str(MANIFEST).map_err(|exc| exc.to_string())?;
    let tables = &manifest["tables"];
    let item = tables["assets"].as_array().into_iter().flatten().find(|item| item["name"] == table.asset.name.as_str())
        .ok_or_else(|| format!("{} is not a pinned engram table", table.asset.name))?;
    let text = |value: &Value| value.as_str().map(str::to_string).ok_or("manifest tables incomplete");
    Ok(Source { asset: table.asset.clone(), repository: text(&tables["repository"])?, revision: text(&tables["revision"])?,
                path: text(&item["source_path"])? })
}

/// An earlier version of a shard that a bundle still opens: its provider re-published the shard under the same name (Qwen4-35B-A3B's
/// first shard, its MTP layer updated on 2026-12-07), and a model fetched before keeps its file until a fetch brings the current one. The
/// versions are told apart by one block of [`PROBE_BYTES`] at `probe_offset`, where they differ; the file is then checked against the
/// version told, block by block, as ever.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Earlier {
    pub asset: Asset,
    pub probe_offset: u64,
    pub probe_sha256: String,
}

/// The block a version is told by.
pub const PROBE_BYTES: usize = 4096;

/// The earlier versions of a bundle's shards (the manifest's `previous` of the bundle): none for most bundles.
pub fn earlier_shards(id: Id) -> Result<Vec<Earlier>, String> {
    if id.is_on_demand() || id.is_local() {
        return Ok(Vec::new());
    }
    let manifest = whole_manifest(id)?;
    let items = match &manifest["bundles"][id.quant]["previous"] {
        Value::Null => return Ok(Vec::new()),
        Value::Array(items) => items,
        _ => return Err("invalid Straydog earlier shards".into()),
    };
    items.iter().map(|item| {
        let hex = |text: &str| text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit());
        Ok(Earlier {
            asset: asset(item)?,
            probe_offset: item["probe_offset"].as_u64().filter(|offset| offset % PROBE_BYTES as u64 == 0)
                .ok_or("an earlier Straydog shard without its probe")?,
            probe_sha256: item["probe_sha256"].as_str().filter(|text| hex(text)).ok_or("an earlier Straydog shard without its probe")?.to_string(),
        })
    }).collect()
}

/// `pins` (a bundle's shards with their fs-verity digests) as the versions a model has: a shard whose block at an earlier version's probe
/// (`probe(name, offset)`) hashes to that version's is that version, with its digest; the others (and a shard whose file is not there) are
/// the current ones.
pub fn installed_pins(id: Id, pins: Vec<(Asset, String)>, probe: impl Fn(&str, u64) -> Option<Vec<u8>>) -> Result<Vec<(Asset, String)>, String> {
    let earlier = earlier_shards(id)?;
    pins.into_iter().map(|(current, digest)| match told(&earlier, &current, |offset| probe(&current.name, offset)) {
        Some(version) => {
            let digest = verity_digest(&version.asset.sha256)?
                .ok_or_else(|| format!("{} (an earlier version) has no pinned verity digest", version.asset.name))?;
            Ok((version.asset.clone(), digest))
        }
        None => Ok((current, digest)),
    }).collect()
}

/// `shards` (a bundle's, as [`bundle`] pins them) as the versions the files in `root` are ([`installed_pins`]'s choice): what their chunks
/// are checked against when they are read.
pub fn installed_shards(id: Id, root: &std::path::Path, shards: Vec<Asset>) -> Result<Vec<Asset>, String> {
    let earlier = earlier_shards(id)?;
    Ok(shards.into_iter().map(|current| {
        let probe = |offset| std::fs::File::open(root.join(&current.name)).ok().and_then(|file| probe_block(&file, offset));
        told(&earlier, &current, probe).map_or(current.clone(), |version| version.asset.clone())
    }).collect())
}

/// The earlier version of `current` its block at that version's probe tells, if any.
fn told<'a>(earlier: &'a [Earlier], current: &Asset, probe: impl Fn(u64) -> Option<Vec<u8>>) -> Option<&'a Earlier> {
    use sha2::{Digest, Sha256};
    earlier.iter().filter(|version| version.asset.name == current.name && version.asset.bytes == current.bytes).find(|version| {
        probe(version.probe_offset).is_some_and(|block| format!("{:x}", Sha256::digest(&block)) == version.probe_sha256)
    })
}

/// The [`PROBE_BYTES`] of `file` at `offset`, if the file has them.
pub fn probe_block(file: &std::fs::File, offset: u64) -> Option<Vec<u8>> {
    let mut block = vec![0u8; PROBE_BYTES];
    let mut done = 0;
    while done < PROBE_BYTES {
        match crate::storage::read_partial(file, &mut block[done..], offset + done as u64) {
            Ok(0) | Err(_) => return None,
            Ok(count) => done += count,
        }
    }
    Some(block)
}

/// [`verity_pins`] of the files a model in `root` has: with its vision encoder and its DSpark
/// drafter when pinned and there ([`vision_source`], [`dspark_in`]).
pub fn verity_pins_in(root: &std::path::Path, id: Id) -> Result<Vec<(Asset, String)>, String> {
    Ok(verity_files_in(root, id)?.into_iter().map(|(_, asset, digest)| (asset, digest)).collect())
}

/// [`verity_pins_in`] with where each file lies: the shards, sidecars and vision encoder in `root`,
/// the DSpark drafter where [`dspark_in`] finds it.
pub fn verity_files_in(root: &std::path::Path, id: Id) -> Result<Vec<(std::path::PathBuf, Asset, String)>, String> {
    if id.is_local() {
        return Ok(Vec::new());
    }
    // (each shard as the version there: an earlier one a provider has since re-published, [`installed_pins`])
    let shards = installed_pins(id, verity_pins(id)?, |name, offset| {
        std::fs::File::open(root.join(name)).ok().and_then(|file| probe_block(&file, offset))
    })?;
    let mut files: Vec<_> = shards.into_iter().map(|(asset, digest)| (root.join(&asset.name), asset, digest)).collect();
    // (the table the bundle reads, when it is an engram file rather than its own last shard: in the shard's place)
    if let Some((table, path)) = table_in(root, id)?.filter(|(table, _)| !table.bundled) {
        let shard = bundle(id)?.shards.last().cloned().ok_or("Straydog bundle without shards")?;
        files.retain(|(_, asset, _)| *asset != shard);
        let digest = verity_digest(&table.asset.sha256)?.ok_or_else(|| format!("{} has no pinned verity digest", table.asset.name))?;
        files.push((path, table.asset, digest));
    }
    if let Some(vision) = vision_source(id)?.filter(|vision| root.join(&vision.asset.name).is_file()) {
        files.push((root.join(&vision.asset.name), vision.asset, vision.verity));
    }
    if let Some((dspark, path)) = dspark_in(root, id)? {
        files.push((path, dspark.asset, dspark.verity));
    }
    if let Some((dflash, path)) = dflash_gguf_in(root, id)? {
        files.push((path, dflash.asset, dflash.verity));
    }
    if let Some((mtp, path)) = mtp_gguf_in(root, id)? {
        files.push((path, mtp.asset, mtp.verity));
    }
    if let Some((mmproj, path)) = mmproj_in(root, id)? {
        files.push((path, mmproj.asset, mmproj.verity));
    }
    Ok(files)
}

/// The GGUF `general.architecture` of DeepSeek-V4.1's vision encoder file.
pub const VISION_ARCHITECTURE: &str = "deepseek41-vision";

/// The GGUF `general.architecture` of DeepSeek-V4.1's separate Engram tables file.
pub const ENGRAM_ARCHITECTURE: &str = "deepseek41-engram";

/// The pins of DeepSeek-V4.1's vision encoder: the official checkpoint's vision tower, aligner,
/// image span embeddings and image routing biases, which provisioning range-fetches (each
/// tensor's SHA-256 pinned) into one GGUF beside the bundle, itself pinned by size, SHA-256 and
/// fs-verity digest. Optional: a model without the file reads no images.
#[derive(Debug, Clone)]
pub struct VisionSource {
    pub asset: Asset,
    pub verity: String,
    pub repository: String,
    pub revision: String,
    /// In name order.
    pub tensors: Vec<SourceTensor>,
}

const VISION_MANIFESTS: &[&str] = &[
    include_str!("assets_deepseek41_1214_vision.json"),
    include_str!("assets_deepseek41_vision.json"),
];

/// The vision encoder pinned for an on-demand bundle's model, if it has one.
pub fn vision_source(id: Id) -> Result<Option<VisionSource>, String> {
    if !id.is_on_demand() || id.is_local() {
        return Ok(None);
    }
    let pins = on_demand(id)?;
    for raw in VISION_MANIFESTS {
        let manifest: Value = serde_json::from_str(raw).map_err(|exc| exc.to_string())?;
        if manifest["model"] != pins.model.as_str() || manifest["architecture"] != pins.architecture.as_str() {
            continue;
        }
        let vision = &manifest["vision"];
        if manifest["schema"] != 1 || vision["kind"] != "vision" {
            return Err("unsupported Straydog vision manifest".into());
        }
        let incomplete = "manifest vision source incomplete";
        let text = |value: &Value| value.as_str().map(str::to_string).ok_or(incomplete);
        let mut tensors = Vec::new();
        for (name, pin) in vision["source_tensors"].as_object().ok_or(incomplete)? {
            tensors.push(SourceTensor {
                name: name.clone(),
                shard: text(&pin["shard"])?,
                bytes: pin["bytes"].as_u64().ok_or(incomplete)?,
                sha256: text(&pin["sha256"])?,
            });
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        return Ok(Some(VisionSource {
            asset: asset(vision)?,
            verity: verity_of(vision)?,
            repository: text(&vision["repository"])?,
            revision: text(&vision["revision"])?,
            tensors,
        }));
    }
    Ok(None)
}

/// The GGUF `general.architecture` of DeepSeek-V4.1's DSpark drafter file.
pub const DSPARK_ARCHITECTURE: &str = "dflash";

/// The directory beside (or inside) a model's directory that holds its DSpark drafter.
pub const DSPARK_DIRECTORY: &str = "dspark";

/// The pins of DeepSeek-V4.1's DSpark drafter: Unsloth's Q8_0 GGUF of the three-stage block drafter
/// (`mtp.0..2`) of the official checkpoint, pinned by size, SHA-256 (the repository's LFS oid) and
/// fs-verity digest. A file of its own with tensor names of its own, so it opens apart from the
/// shards ([`DsparkSource::pins`]). Optional: a model without the file drafts from its own text.
#[derive(Debug, Clone)]
pub struct DsparkSource {
    pub model: String,
    pub asset: Asset,
    pub verity: String,
    pub repository: String,
    pub revision: String,
    /// The file's path in the repository.
    pub path: String,
}

const DSPARK_MANIFESTS: &[&str] = &[
    include_str!("assets_deepseek41_1214_dspark.json"),
    include_str!("assets_deepseek41_dspark.json"),
    include_str!("assets_inkling2_dspark.json"),
];

impl DsparkSource {
    /// The drafter as a bundle of one shard, to open ([`crate::pinned::Pinned::open`]) from the
    /// directory it lies in.
    pub fn pins(&self) -> OnDemand {
        OnDemand {
            model: self.model.clone(), architecture: DSPARK_ARCHITECTURE.into(), quantization: "DSpark".into(),
            shards: vec![self.asset.clone()], verity: vec![self.verity.clone()], resources: Vec::new(), sidecars: Vec::new(),
        }
    }
}

/// The DSpark drafter pinned for an on-demand bundle, if it has one.
pub fn dspark_source(id: Id) -> Result<Option<DsparkSource>, String> {
    if !id.is_on_demand() || id.is_local() {
        return Ok(None);
    }
    let pins = on_demand(id)?;
    for raw in DSPARK_MANIFESTS {
        let manifest: Value = serde_json::from_str(raw).map_err(|exc| exc.to_string())?;
        // (the model's drafter, whatever the bundle's provider and quantization: it only proposes, and every draft is verified)
        if manifest["model"] != pins.model.as_str() || manifest["architecture"] != pins.architecture.as_str() {
            continue;
        }
        let dspark = &manifest["dspark"];
        let incomplete = "manifest DSpark source incomplete";
        if manifest["schema"] != 1 || dspark["kind"] != "dspark" || dspark["architecture"] != DSPARK_ARCHITECTURE {
            return Err("unsupported Straydog DSpark manifest".into());
        }
        let text = |value: &Value| value.as_str().map(str::to_string).ok_or(incomplete);
        return Ok(Some(DsparkSource {
            model: text(&manifest["model"])?,
            asset: asset(dspark)?,
            verity: verity_of(dspark)?,
            repository: text(&dspark["repository"])?,
            revision: text(&dspark["revision"])?,
            path: text(&dspark["source_path"])?,
        }));
    }
    Ok(None)
}

/// Where a model in `root` keeps its DSpark drafter file: in `root/dspark`, else in a `dspark`
/// directory beside `root` (a drafter belongs to the model, not to a quantization, so the
/// directories of one model's quantizations share one).
pub fn dspark_directories(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    [Some(root.join(DSPARK_DIRECTORY)), root.parent().map(|parent| parent.join(DSPARK_DIRECTORY))].into_iter().flatten().collect()
}

/// The DSpark drafter of the model in `root` and the file's path, when one is pinned for the
/// bundle and there.
pub fn dspark_in(root: &std::path::Path, id: Id) -> Result<Option<(DsparkSource, std::path::PathBuf)>, String> {
    let Some(source) = dspark_source(id)? else { return Ok(None) };
    let found = dspark_directories(root).into_iter().map(|directory| directory.join(&source.asset.name)).find(|path| path.is_file());
    Ok(found.map(|path| (source, path)))
}

/// The GGUF `general.architecture` of a vision projector fetched as it is (Inkling-2-Mini's mmproj).
pub const MMPROJ_ARCHITECTURE: &str = "clip";

/// The directory beside (or inside) a model's directory that holds its vision projector, as [`DSPARK_DIRECTORY`] its drafter.
pub const MMPROJ_DIRECTORY: &str = "mmproj";

/// The pins of a model's vision projector file, fetched as it is from its repository: Inkling-2-Mini's is Unsloth's mmproj-F16.gguf (the
/// checkpoint's vision tower and merger, its BF16 values as F16). Optional: a model without the file reads no images.
#[derive(Debug, Clone)]
pub struct MmprojSource {
    pub model: String,
    pub asset: Asset,
    pub verity: String,
    pub repository: String,
    pub revision: String,
    /// The file's path in the repository.
    pub path: String,
}

const MMPROJ_MANIFESTS: &[&str] = &[
    include_str!("assets_inkling2_mmproj.json"),
    include_str!("assets_muse_glimmer_mmproj.json"),
    include_str!("assets_nemochonk_mmproj.json"),
];

impl MmprojSource {
    /// The projector as a bundle of one shard, to open ([`crate::pinned::Pinned::open`]) from the directory it lies in.
    pub fn pins(&self) -> OnDemand {
        OnDemand {
            model: self.model.clone(), architecture: MMPROJ_ARCHITECTURE.into(), quantization: "mmproj".into(),
            shards: vec![self.asset.clone()], verity: vec![self.verity.clone()], resources: Vec::new(), sidecars: Vec::new(),
        }
    }
}

/// The vision projector pinned for an on-demand bundle's model, if it has one (whatever the bundle's quantization).
pub fn mmproj_source(id: Id) -> Result<Option<MmprojSource>, String> {
    if !id.is_on_demand() || id.is_local() {
        return Ok(None);
    }
    let pins = on_demand(id)?;
    for raw in MMPROJ_MANIFESTS {
        let manifest: Value = serde_json::from_str(raw).map_err(|exc| exc.to_string())?;
        if manifest["architecture"] != pins.architecture.as_str() {
            continue;
        }
        let mmproj = &manifest["mmproj"];
        let incomplete = "manifest vision projector source incomplete";
        if manifest["schema"] != 1 || mmproj["kind"] != "mmproj" || mmproj["architecture"] != MMPROJ_ARCHITECTURE {
            return Err("unsupported Straydog vision projector manifest".into());
        }
        let text = |value: &Value| value.as_str().map(str::to_string).ok_or(incomplete);
        return Ok(Some(MmprojSource {
            model: text(&manifest["model"])?,
            asset: asset(mmproj)?,
            verity: verity_of(mmproj)?,
            repository: text(&mmproj["repository"])?,
            revision: text(&mmproj["revision"])?,
            path: text(&mmproj["source_path"])?,
        }));
    }
    Ok(None)
}

/// Where a model in `root` keeps its vision projector: in `root/mmproj` (where a fetch puts it), in an `mmproj` directory beside `root`
/// (one projector for all of a model's quantizations), or beside the model's GGUF in `root` or the directory above it, where one
/// downloaded by hand lies (each pinned all the same). The same places as setup's and the app's.
pub fn mmproj_directories(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    [Some(root.join(MMPROJ_DIRECTORY)), root.parent().map(|parent| parent.join(MMPROJ_DIRECTORY)), Some(root.to_path_buf()),
     root.parent().map(std::path::Path::to_path_buf)].into_iter().flatten().collect()
}

/// The vision projector of the model in `root` and the file's path, when one is pinned for the bundle and there.
pub fn mmproj_in(root: &std::path::Path, id: Id) -> Result<Option<(MmprojSource, std::path::PathBuf)>, String> {
    let Some(source) = mmproj_source(id)? else { return Ok(None) };
    let found = mmproj_directories(root).into_iter().map(|directory| directory.join(&source.asset.name)).find(|path| path.is_file());
    Ok(found.map(|path| (source, path)))
}

/// The directory beside (or inside) a model's directory that holds its prebuilt DFlash2 GGUF drafter.
pub const DFLASH_DIRECTORY: &str = "dflash";

/// The pins of a prebuilt DFlash2 drafter GGUF fetched as it is from its repository (Muse-Glimmer-1.5-30B's).
#[derive(Debug, Clone)]
pub struct DflashGgufSource {
    pub model: String,
    pub asset: Asset,
    pub verity: String,
    pub repository: String,
    pub revision: String,
    /// The file's path in the repository.
    pub path: String,
}

const DFLASH_GGUF_MANIFESTS: &[&str] = &[include_str!("assets_muse_glimmer_dflash.json")];

impl DflashGgufSource {
    /// The drafter as a bundle of one shard, to open ([`crate::pinned::Pinned::open`]) from the
    /// directory it lies in.
    pub fn pins(&self) -> OnDemand {
        OnDemand {
            model: self.model.clone(),
            architecture: DSPARK_ARCHITECTURE.into(),
            quantization: "DFlash2".into(),
            shards: vec![self.asset.clone()],
            verity: vec![self.verity.clone()],
            resources: Vec::new(),
            sidecars: Vec::new(),
        }
    }
}

/// The prebuilt DFlash2 GGUF drafter pinned for an on-demand bundle, if it has one.
pub fn dflash_gguf_source(id: Id) -> Result<Option<DflashGgufSource>, String> {
    if !id.is_on_demand() || id.is_local() {
        return Ok(None);
    }
    let pins = on_demand(id)?;
    for raw in DFLASH_GGUF_MANIFESTS {
        let manifest: Value = serde_json::from_str(raw).map_err(|exc| exc.to_string())?;
        if manifest["model"] != pins.model.as_str() || manifest["architecture"] != pins.architecture.as_str() {
            continue;
        }
        let item = &manifest["bundles"][id.quant];
        if !item.is_object() {
            continue;
        }
        let incomplete = "manifest DFlash2 GGUF source incomplete";
        if manifest["schema"] != 1 || item["kind"] != "dflash" || item["architecture"] != DSPARK_ARCHITECTURE {
            return Err("unsupported Straydog DFlash2 GGUF manifest".into());
        }
        let text = |value: &Value| value.as_str().map(str::to_string).ok_or(incomplete);
        let repository = if item["repository"].is_string() { text(&item["repository"])? } else { text(&manifest["repository"])? };
        let revision = if item["revision"].is_string() { text(&item["revision"])? } else { text(&manifest["revision"])? };
        return Ok(Some(DflashGgufSource {
            model: text(&manifest["model"])?,
            asset: asset(item)?,
            verity: verity_of(item)?,
            repository,
            revision,
            path: text(&item["source_path"])?,
        }));
    }
    Ok(None)
}

/// Where a model in `root` keeps its prebuilt DFlash2 GGUF drafter: `root/dflash`, beside `root`, or in `root` itself.
pub fn dflash_gguf_directories(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    [Some(root.join(DFLASH_DIRECTORY)), root.parent().map(|parent| parent.join(DFLASH_DIRECTORY)), Some(root.to_path_buf()),
     root.parent().map(std::path::Path::to_path_buf)].into_iter().flatten().collect()
}

/// The prebuilt DFlash2 GGUF drafter of the model in `root` and the file's path, when one is pinned and present.
pub fn dflash_gguf_in(root: &std::path::Path, id: Id) -> Result<Option<(DflashGgufSource, std::path::PathBuf)>, String> {
    let Some(source) = dflash_gguf_source(id)? else { return Ok(None) };
    let found = dflash_gguf_directories(root).into_iter().map(|directory| directory.join(&source.asset.name)).find(|path| path.is_file());
    Ok(found.map(|path| (source, path)))
}

/// The directory beside (or inside) a model's directory that holds its prebuilt MTP GGUF drafter.
pub const MTP_DIRECTORY: &str = "mtp";

/// Quantization label of a pinned prebuilt MTP drafter opened via [`crate::pinned::Pinned::open`].
pub const MTP_QUANTIZATION: &str = "MTP";

/// The pins of a prebuilt MTP drafter GGUF fetched as it is from its repository (NemoChonk's).
/// Authenticated by size, SHA-256 and fs-verity digest before any tensor reaches the GPU.
#[derive(Debug, Clone)]
pub struct MtpGgufSource {
    pub model: String,
    pub architecture: String,
    pub asset: Asset,
    pub verity: String,
    pub repository: String,
    pub revision: String,
    /// The file's path in the repository.
    pub path: String,
}

const MTP_GGUF_MANIFESTS: &[&str] = &[include_str!("assets_nemochonk_mtp.json")];

impl MtpGgufSource {
    /// The drafter as a bundle of one shard, to open ([`crate::pinned::Pinned::open`]) from the
    /// directory it lies in.
    pub fn pins(&self) -> OnDemand {
        OnDemand {
            model: self.model.clone(),
            architecture: self.architecture.clone(),
            quantization: MTP_QUANTIZATION.into(),
            shards: vec![self.asset.clone()],
            verity: vec![self.verity.clone()],
            resources: Vec::new(),
            sidecars: Vec::new(),
        }
    }
}

/// The prebuilt MTP GGUF drafter pinned for an on-demand bundle's model, if it has one.
pub fn mtp_gguf_source(id: Id) -> Result<Option<MtpGgufSource>, String> {
    if !id.is_on_demand() || id.is_local() {
        return Ok(None);
    }
    let pins = on_demand(id)?;
    for raw in MTP_GGUF_MANIFESTS {
        let manifest: Value = serde_json::from_str(raw).map_err(|exc| exc.to_string())?;
        if manifest["model"] != pins.model.as_str() || manifest["architecture"] != pins.architecture.as_str() {
            continue;
        }
        let mtp = &manifest["mtp"];
        let incomplete = "manifest MTP GGUF source incomplete";
        if manifest["schema"] != 1 || mtp["kind"] != "mtp" {
            return Err("unsupported Straydog MTP GGUF manifest".into());
        }
        let text = |value: &Value| value.as_str().map(str::to_string).ok_or(incomplete);
        return Ok(Some(MtpGgufSource {
            model: text(&manifest["model"])?,
            architecture: text(&mtp["architecture"])?,
            asset: asset(mtp)?,
            verity: verity_of(mtp)?,
            repository: text(&mtp["repository"])?,
            revision: text(&mtp["revision"])?,
            path: text(&mtp["source_path"])?,
        }));
    }
    Ok(None)
}

/// Where a model in `root` keeps its prebuilt MTP GGUF drafter: `root/mtp`, beside `root`, or in `root` / `root/..`.
pub fn mtp_gguf_directories(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    [Some(root.join(MTP_DIRECTORY)), root.parent().map(|parent| parent.join(MTP_DIRECTORY)), Some(root.to_path_buf()),
     root.parent().map(std::path::Path::to_path_buf)].into_iter().flatten().collect()
}

/// The prebuilt MTP GGUF drafter of the model in `root` and the file's path, when one is pinned and present.
pub fn mtp_gguf_in(root: &std::path::Path, id: Id) -> Result<Option<(MtpGgufSource, std::path::PathBuf)>, String> {
    let Some(source) = mtp_gguf_source(id)? else { return Ok(None) };
    let found = mtp_gguf_directories(root).into_iter().map(|directory| directory.join(&source.asset.name)).find(|path| path.is_file());
    Ok(found.map(|path| (source, path)))
}

/// The repository Qwen3.8's resources (tokenizer, template, config) come from, at the manifest's tokenizer revision: the
/// official model's. A manifest naming its own (`resource_repository`, Qwen4's) takes the resources from there, each from its
/// `source_path` in it.
pub const RESOURCE_REPOSITORY: &str = "Qwen/Qwen3.8-Flash-Next";

/// Where a pinned file comes from: a Hugging Face repository, a revision and a path in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub asset: Asset,
    pub repository: String,
    pub revision: String,
    pub path: String,
}

/// Where every pinned file of one of the bundles loaded whole comes from: its shards, then the resources.
/// Provisioning only; the engine needs the pins alone.
pub fn sources(id: Id) -> Result<Vec<Source>, String> {
    // (an unpinned bundle is the files there: nothing to fetch)
    if id.is_local() {
        return Ok(Vec::new());
    }
    let pins = bundle(id)?;
    let quantization = id.quant;
    let manifest = whole_manifest(id)?;
    let listed = listed_shards(&manifest, id)?;
    let text = |value: &Value, what: &str| -> Result<String, String> {
        value.as_str().map(str::to_string).ok_or_else(|| format!("manifest without {what}"))
    };
    // (a bundle another repository publishes names it and its revision: Unsloth's)
    let entry = &manifest["bundles"][quantization];
    let repository = text(if entry["repository"].is_string() { &entry["repository"] } else { &manifest["repository"] }, "a repository")?;
    let revision = text(if entry["revision"].is_string() { &entry["revision"] } else { &manifest["revision"] }, "a revision")?;
    let tokenizer_revision = text(&manifest["tokenizer_revision"], "a tokenizer revision")?;
    let mut sources = Vec::new();
    for (asset, item) in pins.shards.into_iter().zip(listed.as_array().ok_or("manifest list missing")?) {
        let path = text(&item["source_path"], "a source path")?;
        sources.push(Source { asset, repository: repository.clone(), revision: revision.clone(), path });
    }
    let resource_repository = manifest["resource_repository"].as_str().unwrap_or(RESOURCE_REPOSITORY);
    for (asset, item) in pins.resources.into_iter().zip(manifest["resources"].as_array().ok_or("manifest list missing")?) {
        let path = item["source_path"].as_str().map_or_else(|| asset.name.clone(), str::to_string);
        sources.push(Source { asset, repository: resource_repository.into(), revision: tokenizer_revision.clone(), path });
    }
    Ok(sources)
}

/// One official tensor the drafter is built from, pinned by size and SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTensor {
    pub name: String,
    /// The safetensors shard of the official checkpoint that holds it.
    pub shard: String,
    pub bytes: u64,
    pub sha256: String,
}

/// The drafter's pin and what it is built from: the official checkpoint's repository,
/// revision and MTP tensors (in name order).
#[derive(Debug, Clone)]
pub struct DrafterSource {
    pub asset: Asset,
    pub repository: String,
    pub revision: String,
    pub tensors: Vec<SourceTensor>,
}

pub fn drafter_source() -> Result<DrafterSource, String> {
    let manifest: Value = serde_json::from_str(MANIFEST).map_err(|exc| exc.to_string())?;
    let drafter = &manifest["drafter"];
    if manifest["schema"] != 1 || manifest["model"] != MODEL || drafter["kind"] != "mtp" {
        return Err("Straydog drafter is not pinned in the model manifest".into());
    }
    let text = |value: &Value| value.as_str().map(str::to_string).ok_or("manifest drafter source incomplete");
    let mut tensors = Vec::new();
    for (name, pin) in drafter["source_tensors"].as_object().ok_or("manifest drafter source incomplete")? {
        tensors.push(SourceTensor {
            name: name.clone(),
            shard: text(&pin["shard"])?,
            bytes: pin["bytes"].as_u64().ok_or("manifest drafter source incomplete")?,
            sha256: text(&pin["sha256"])?,
        });
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(DrafterSource {
        asset: asset(drafter)?,
        repository: text(&drafter["repository"])?,
        revision: text(&drafter["revision"])?,
        tensors,
    })
}

/// A `qwen4exp` model's vision encoder and projector, one file for every quantization (Qwen3.8's, Qwen4's): the GGUF repository's
/// own, pinned by size and SHA-256 (its LFS oid). Optional: a model without the file reads no images.
pub fn qwen_vision_source(model: &str) -> Result<Source, String> {
    let text = match model {
        MODEL => MANIFEST,
        QWEN4 => QWEN4_MANIFEST,
        _ => return Err(format!("{model} has no Qwen vision encoder")),
    };
    let manifest: Value = serde_json::from_str(text).map_err(|exc| exc.to_string())?;
    let vision = &manifest["vision"];
    if manifest["schema"] != 1 || manifest["model"] != model || vision["kind"] != "mmproj" {
        return Err("Straydog vision encoder is not pinned in the model manifest".into());
    }
    let text = |value: &Value| value.as_str().map(str::to_string).ok_or("manifest vision encoder incomplete");
    Ok(Source { asset: asset(vision)?, repository: text(&vision["repository"])?, revision: text(&vision["revision"])?, path: text(&vision["source_path"])? })
}

/// Where a `qwen4exp` model in `root` keeps its projector, when nothing names it: the pinned file, else another
/// `mmproj-*.gguf` (found to be the wrong one when it is opened, with a reason a request is told), in `root` or beside it.
pub fn qwen_vision_in(root: &std::path::Path, model: &str) -> Option<std::path::PathBuf> {
    let pinned = qwen_vision_source(model).ok().map(|source| source.asset.name);
    let dirs: Vec<&std::path::Path> = [Some(root), root.parent()].into_iter().flatten().collect();
    // Always prefer the model's exact pinned projector across every search directory before falling back to any other `mmproj-*.gguf`.
    if let Some(name) = pinned.as_ref() {
        for directory in &dirs {
            let candidate = directory.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for directory in &dirs {
        let mut others: Vec<_> = std::fs::read_dir(directory).into_iter().flatten().flatten().map(|entry| entry.path())
            .filter(|path| path.is_file() && path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("mmproj-") && name.ends_with(".gguf")))
            .collect();
        others.sort();
        if let Some(found) = others.into_iter().next() {
            return Some(found);
        }
    }
    None
}

/// Bundles read on demand (docs/DESIGN.md §10): too large to hash whole at each start, each shard
/// is pinned by size, SHA-256 and the fs-verity digest of its Merkle tree (`crate::verity`). The
/// trees are built once from the files into Straydog's data directory ([`tree_path`]), and the
/// worker checks every block it uses against them. A model whose official repository gives its
/// tokenizer and chat template has them pinned too, as resources (read whole and hashed).
/// The manifest pinning a model's on-demand bundles of a provider: DeepSeek-V4.1's (Unsloth's, ISTA-DASLab's GSQ-RCO), Inkling-2-Mini's
/// (Unsloth's).
fn on_demand_manifest_text(model: &str, provider: &str) -> Option<&'static str> {
    match (model, provider) {
        (DEEPSEEK_1214, UNSLOTH) => Some(include_str!("assets_deepseek41_1214.json")),
        (DEEPSEEK, UNSLOTH) => Some(include_str!("assets_deepseek41.json")),
        (DEEPSEEK, ISTA) => Some(include_str!("assets_deepseek41_gsq.json")),
        (INKLING, UNSLOTH) => Some(include_str!("assets_inkling2.json")),
        (MUSE_GLIMMER, UNSLOTH) => Some(include_str!("assets_muse_glimmer.json")),
        (NEMOCHONK, UNSLOTH) => Some(include_str!("assets_nemochonk.json")),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct OnDemand {
    pub model: String,
    /// The GGUF `general.architecture` the shards declare.
    pub architecture: String,
    pub quantization: String,
    pub shards: Vec<Asset>,
    /// Each shard's fs-verity digest, hex.
    pub verity: Vec<String>,
    /// Official files beside the shards (tokenizer, chat template, generation config), if any.
    pub resources: Vec<Asset>,
    /// GGUFs beside the shards that the model reads but that are not its shards (a separate
    /// Engram's tables), read on demand as the shards are.
    pub sidecars: Vec<Sidecar>,
}

/// A GGUF beside a bundle's shards: pinned as they are, with the architecture it declares.
#[derive(Debug, Clone)]
pub struct Sidecar {
    pub asset: Asset,
    pub verity: String,
    pub architecture: String,
}

/// A manifest asset's fs-verity digest.
fn verity_of(item: &Value) -> Result<String, String> {
    match item["verity"].as_str() {
        Some(digest) if digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) => Ok(digest.to_string()),
        _ => Err("manifest asset without a verity digest".to_string()),
    }
}

/// The manifest pinning an on-demand bundle.
fn on_demand_manifest(id: Id) -> Result<Value, String> {
    let quantization = id.quant;
    let text = on_demand_manifest_text(id.model, id.provider).filter(|_| id.is_on_demand() && BUNDLES.contains(&id))
        .ok_or_else(|| format!("{id} is not a bundle read on demand"))?;
    let manifest: Value = serde_json::from_str(text).map_err(|exc| exc.to_string())?;
    if manifest["schema"] != 1 || manifest["model"] != id.model || manifest["provider"] != id.provider || !manifest["architecture"].is_string()
        || !manifest["bundles"][quantization].is_object() {
        return Err("unsupported Straydog on-demand manifest".into());
    }
    Ok(manifest)
}

/// One on-demand bundle's shards, their digests and the model's resources.
pub fn on_demand(id: Id) -> Result<OnDemand, String> {
    if id.is_local() {
        return local(id).and_then(|local| local.on_demand).ok_or_else(|| format!("{id} is not a registered bundle read on demand"));
    }
    let manifest = on_demand_manifest(id)?;
    let quantization = id.quant;
    let listed = manifest["bundles"][quantization]["assets"].as_array().ok_or("manifest list missing")?;
    let shards = listed.iter().map(asset).collect::<Result<Vec<_>, _>>()?;
    let verity = listed.iter().map(verity_of).collect::<Result<Vec<_>, _>>()?;
    let resources = match manifest["resources"]["assets"].as_array() {
        Some(items) => items.iter().map(asset).collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let mut sidecars = Vec::new();
    for item in manifest["bundles"][quantization]["sidecars"].as_array().into_iter().flatten() {
        let architecture = item["architecture"].as_str().ok_or("manifest sidecar without an architecture")?;
        sidecars.push(Sidecar { asset: asset(item)?, verity: verity_of(item)?, architecture: architecture.to_string() });
    }
    Ok(OnDemand {
        model: manifest["model"].as_str().unwrap().to_string(),
        architecture: manifest["architecture"].as_str().unwrap().to_string(),
        quantization: quantization.to_string(),
        shards,
        verity,
        resources,
        sidecars,
    })
}

/// Where every file of an on-demand bundle comes from: its shards, then the resources
/// (provisioning only).
pub fn on_demand_sources(id: Id) -> Result<Vec<Source>, String> {
    let pins = on_demand(id)?;
    let manifest = on_demand_manifest(id)?;
    let quantization = id.quant;
    let text = |value: &Value, what: &str| -> Result<String, String> {
        value.as_str().map(str::to_string).ok_or_else(|| format!("manifest without {what}"))
    };
    let repository = text(&manifest["repository"], "a repository")?;
    // (a bundle may come from another revision than the manifest's, and a file of it from another still:
    // the Engram file a later revision of the repository rewrote, which the bundle keeps as it was made)
    let entry = &manifest["bundles"][quantization];
    let revision = text(if entry["revision"].is_string() { &entry["revision"] } else { &manifest["revision"] }, "a revision")?;
    let listed = entry["assets"].as_array().ok_or("manifest list missing")?;
    let sidecars = entry["sidecars"].as_array().map_or(&[][..], Vec::as_slice);
    let assets = pins.shards.into_iter().chain(pins.sidecars.into_iter().map(|sidecar| sidecar.asset));
    let mut sources = assets
        .zip(listed.iter().chain(sidecars))
        .map(|(asset, item)| {
            let revision = if item["revision"].is_string() { text(&item["revision"], "a revision")? } else { revision.clone() };
            // (a file another repository holds the same tables in, as UD-IQ1_M's Engram)
            let repository = if item["repository"].is_string() { text(&item["repository"], "a repository")? } else { repository.clone() };
            Ok(Source { asset, repository, revision, path: text(&item["source_path"], "a source path")? })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if !pins.resources.is_empty() {
        let resources = &manifest["resources"];
        let (repository, revision) = (text(&resources["repository"], "a resource repository")?, text(&resources["revision"], "a resource revision")?);
        for asset in pins.resources {
            let path = asset.name.clone();
            sources.push(Source { asset, repository: repository.clone(), revision: revision.clone(), path });
        }
    }
    Ok(sources)
}

/// The GGUF architecture of a pinned bundle's model.
pub fn architecture_of(id: Id) -> Result<String, String> {
    if id.is_local() {
        return local(id).map(|local| local.architecture).ok_or_else(|| format!("{id} is not registered"));
    }
    if id.is_on_demand() {
        Ok(on_demand(id)?.architecture)
    } else if whole_manifest(id).is_ok() {
        Ok("qwen4exp".into())
    } else {
        Err(format!("unsupported Straydog bundle: {id}"))
    }
}

/// The most tokens of context a pinned bundle's model is served with: the context its GGUFs
/// declare, which the model's loader holds it to (Qwen3.8's 262144, DeepSeek-V4.1's 1048576), held to what the
/// GPU library addresses ([`crate::shape::CONTEXT_LIMIT`]: Qwen4 declares 1048576 and is served 262144).
pub fn context_limit(id: Id) -> Result<usize, String> {
    match architecture_of(id)?.as_str() {
        "deepseek41" => Ok(crate::arch::deepseek41::CONTEXT_LIMIT),
        crate::arch::inkling2::ARCHITECTURE => Ok(crate::arch::inkling2::CONTEXT_LIMIT),
        crate::arch::nemochonk::ARCHITECTURE => Ok(crate::arch::nemochonk::CONTEXT_LIMIT),
        crate::arch::muse_glimmer::ARCHITECTURE => Ok(crate::arch::muse_glimmer::CONTEXT_LIMIT),
        _ => crate::shape::of_model(id.model).map(|shape| shape.context).ok_or_else(|| format!("unsupported Straydog bundle: {id}")),
    }
}

/// Where every pinned file of a bundle comes from (either kind): provisioning only.
pub fn sources_of(id: Id) -> Result<Vec<Source>, String> {
    // (an unpinned bundle is the files there: nothing to fetch)
    if id.is_local() {
        return Ok(Vec::new());
    }
    if id.is_on_demand() { on_demand_sources(id) } else { sources(id) }
}

/// The shards a bundle pins (either kind).
pub fn shards(id: Id) -> Result<Vec<Asset>, String> {
    if id.is_on_demand() { Ok(on_demand(id)?.shards) } else { Ok(bundle(id)?.shards) }
}

/// Where Straydog keeps what it makes for a model (its shards' verity trees, the expert store's
/// warm-up state) unless told otherwise: this directory in the model's.
pub const DATA_DIRECTORY: &str = ".straydog";

/// The data directory of the model in `model` when none is given: [`DATA_DIRECTORY`] there.
pub fn default_data_dir(model: &std::path::Path) -> std::path::PathBuf {
    model.join(DATA_DIRECTORY)
}

/// The verity tree of a pinned shard in Straydog's data directory: built there from the file (at
/// the server's first start, or by `straydog verify`) by the server, never by its worker, and
/// checked against the pinned digest when opened.
pub fn tree_path(data_dir: &std::path::Path, shard: &Asset) -> std::path::PathBuf {
    data_dir.join("verity").join(format!("{}.verity", shard.name))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decides: Inkling-2-Mini's projector is found in its mmproj folder first, and beside the GGUF where one was put there by hand.
    #[test]
    fn the_projector_is_found_in_its_folder_or_beside_the_gguf() {
        let id = Id::find(Some(INKLING), None, "UD-Q4_K_XL").unwrap();
        let name = mmproj_source(id).unwrap().unwrap().asset.name;
        let base = std::env::temp_dir().join(format!("straydog-mmproj-places-{}", std::process::id()));
        let root = base.join("UD-Q4_K_XL");
        std::fs::create_dir_all(root.join(MMPROJ_DIRECTORY)).unwrap();
        assert!(mmproj_in(&root, id).unwrap().is_none());
        std::fs::write(root.join(&name), b"x").unwrap();
        assert_eq!(mmproj_in(&root, id).unwrap().unwrap().1, root.join(&name));
        std::fs::write(root.join(MMPROJ_DIRECTORY).join(&name), b"x").unwrap();
        assert_eq!(mmproj_in(&root, id).unwrap().unwrap().1, root.join(MMPROJ_DIRECTORY).join(&name));
        std::fs::remove_dir_all(&base).unwrap();
    }


    /// A symbolic link to a file (on Windows, where making one takes developer mode or the right to make links).
    fn link_file(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(from, to);
        #[cfg(windows)]
        return std::os::windows::fs::symlink_file(from, to);
    }

    /// A DeepSeek-V4.1 split no release pins (STRAYDOG_UNLISTED_DS_SOURCE: the directory of a pinned DeepSeek-V4.1 bundle, whose shards are
    /// linked here under other names) is a bundle read on demand of its own: its shards in their order, no verity digests, nothing to fetch,
    /// its footprint the pinned bundle's. Skipped where the source is not given.
    #[test]
    fn a_deepseek_split_no_release_pins_is_read_on_demand_unchecked() {
        let Some(source) = std::env::var_os("STRAYDOG_UNLISTED_DS_SOURCE").map(std::path::PathBuf::from) else { return };
        let quant = source.file_name().unwrap().to_str().unwrap().to_string();
        let pinned = Id::find(Some(DEEPSEEK), None, &quant).unwrap();
        let shards = on_demand(pinned).unwrap().shards;
        let temp = std::env::temp_dir().join(format!("straydog-unlisted-ds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        let mine = temp.join("DS-mine");
        std::fs::create_dir_all(&mine).unwrap();
        for (index, shard) in shards.iter().enumerate() {
            link_file(&source.join(&shard.name), &mine.join(format!("Mine-{:05}-of-{:05}.gguf", index + 1, shards.len()))).unwrap();
        }
        let id = register_local(&mine).unwrap();
        assert_eq!((id.model, id.provider, id.quant, id.is_on_demand()), (DEEPSEEK, LOCAL, "DS-mine", true));
        assert_eq!(architecture_of(id).unwrap(), "deepseek41");
        let pins = on_demand(id).unwrap();
        assert_eq!(pins.shards.iter().map(|asset| asset.bytes).collect::<Vec<_>>(), shards.iter().map(|asset| asset.bytes).collect::<Vec<_>>());
        assert!(pins.verity.iter().all(String::is_empty) && pins.resources.is_empty());
        assert!(verity_pins(id).unwrap().is_empty() && sources_of(id).unwrap().is_empty());
        let (mine_footprint, pinned_footprint) = (footprint(id).unwrap(), footprint(pinned).unwrap());
        assert_eq!((mine_footprint.dense, mine_footprint.experts), (pinned_footprint.dense, pinned_footprint.experts));
        assert_eq!(mine_footprint.state_per_token, pinned_footprint.state_per_token);
        std::fs::remove_dir_all(&temp).unwrap();
    }

    /// A directory of files no release pins (STRAYDOG_UNLISTED_SOURCE: a directory with Qwen4-35B-A3B's two shards and resources, whose
    /// files are linked here under other names) is a bundle of its own, `local`, named by the directory, its files' sizes as they are
    /// and no SHA-256; what is not a well-formed model there is refused with its reason. Skipped where the source is not given.
    #[test]
    fn files_no_release_pins_are_a_bundle_of_their_own_and_ill_formed_ones_are_refused() {
        let temp = std::env::temp_dir().join(format!("straydog-unlisted-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        // (whatever the source: these are refused before any model file is read)
        let broken = temp.join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join("x.gguf"), vec![7u8; 4096]).unwrap();
        assert!(register_local(&broken).unwrap_err().contains("not a valid GGUF"));
        let empty = temp.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(register_local(&empty).unwrap_err().contains("holds no GGUF of a model Straydog computes"));
        // (a LoRA adapter names its model's architecture but is not a model: alone it is no model, and beside one it is not a second)
        let adapter = temp.join("adapter");
        std::fs::create_dir_all(&adapter).unwrap();
        let bytes = crate::arch::muse_glimmer::lora::testing::gguf(
            &[("general.architecture", "muse-glimmer"), ("general.type", "adapter"), ("adapter.type", "lora")],
            Some(1.0),
            &[("blk.0.ffn_down.weight.lora_a", [8, 1], vec![0.5; 8]), ("blk.0.ffn_down.weight.lora_b", [1, 4], vec![0.25; 4])],
        );
        std::fs::write(adapter.join("Muse-Glimmer-LoRA.gguf"), bytes).unwrap();
        assert!(register_local(&adapter).unwrap_err().contains("holds no GGUF of a model Straydog computes"));
        let Some(source) = std::env::var_os("STRAYDOG_UNLISTED_SOURCE").map(std::path::PathBuf::from) else {
            std::fs::remove_dir_all(&temp).unwrap();
            return;
        };
        let link = |from: &str, to: &std::path::Path| link_file(&source.join(from), to).unwrap();
        let shards: Vec<String> = bundle(Id::find(Some(QWEN4), None, "UD-Q4_K_XL").unwrap()).unwrap().shards.into_iter().map(|asset| asset.name).collect();
        let mine = temp.join("Q4-mine");
        std::fs::create_dir_all(&mine).unwrap();
        for (index, name) in shards.iter().enumerate() {
            link(name, &mine.join(format!("Mine-{:05}-of-{:05}.gguf", index + 1, shards.len())));
        }
        for name in ["tokenizer.json", "chat_template.jinja", "config.json"] {
            link(name, &mine.join(name));
        }
        let id = register_local(&mine).unwrap();
        assert_eq!((id.model, id.provider, id.quant), (QWEN4, LOCAL, "Q4-mine"));
        // (a pinned file's name: that bundle's, damaged or partial, never run unchecked)
        let damaged = temp.join("damaged");
        std::fs::create_dir_all(&damaged).unwrap();
        link(&shards[0], &damaged.join(&shards[0]));
        assert!(register_local(&damaged).unwrap_err().contains("does not match its pins"));
        assert_eq!(register_local(&mine).unwrap(), id, "a directory is registered once");
        assert_eq!(Id::find(Some(QWEN4), Some("local"), "Q4-mine").unwrap(), id);
        let pins = bundle(id).unwrap();
        assert_eq!(pins.shards.len(), shards.len());
        assert!(pins.shards.iter().chain(&pins.resources).all(|asset| asset.sha256.is_empty() && asset.bytes > 0));
        assert!(verity_pins(id).unwrap().is_empty() && earlier_shards(id).unwrap().is_empty());
        assert_eq!(footprint(id).unwrap().dense, footprint(Id::find(Some(QWEN4), None, "UD-Q4_K_XL").unwrap()).unwrap().dense);
        // a part missing, and a resource missing
        let missing = temp.join("missing");
        std::fs::create_dir_all(&missing).unwrap();
        link(&shards[0], &missing.join(format!("Mine-00001-of-{:05}.gguf", shards.len())));
        assert!(register_local(&missing).unwrap_err().contains("is missing"));
        let bare = temp.join("bare");
        std::fs::create_dir_all(&bare).unwrap();
        for (index, name) in shards.iter().enumerate() {
            link(name, &bare.join(format!("Mine-{:05}-of-{:05}.gguf", index + 1, shards.len())));
        }
        assert!(register_local(&bare).unwrap_err().contains("tokenizer.json is needed beside the model"));
        std::fs::remove_dir_all(&temp).unwrap();
    }

    /// Decides: a file whose block at the earlier version's probe is that version's (copied from the 12-04 file, STRAYDOG_QWEN4_EARLIER: its
    /// path) into a sparse file of the shard's size is opened as the earlier version, its chunks and its tree checked against that version's
    /// pins; the same file with that block changed by one byte is the current one. Skipped where the 12-04 file is not given.
    #[test]
    fn a_file_is_told_the_earlier_version_by_its_probe_block_alone() {
        let Some(source) = std::env::var_os("STRAYDOG_QWEN4_EARLIER") else {
            eprintln!("skipped: STRAYDOG_QWEN4_EARLIER (the 12-04 first shard) is not set");
            return;
        };
        let id = Id { model: QWEN4, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
        let earlier = earlier_shards(id).unwrap().remove(0);
        let block = probe_block(&std::fs::File::open(source).unwrap(), earlier.probe_offset).unwrap();
        let root = std::env::temp_dir().join(format!("straydog-earlier-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join(&earlier.asset.name);
        let write = |block: &[u8]| {
            use std::io::{Seek, SeekFrom, Write};
            let mut file = std::fs::File::create(&path).unwrap();
            file.set_len(earlier.asset.bytes).unwrap();
            file.seek(SeekFrom::Start(earlier.probe_offset)).unwrap();
            file.write_all(block).unwrap();
        };
        write(&block);
        let shards = installed_shards(id, &root, bundle(id).unwrap().shards).unwrap();
        assert_eq!(shards[0], earlier.asset);
        let pins = installed_pins(id, verity_pins(id).unwrap(), |name, offset| {
            std::fs::File::open(root.join(name)).ok().and_then(|file| probe_block(&file, offset))
        }).unwrap();
        assert_eq!((&pins[0].0, Some(&pins[0].1)), (&earlier.asset, verity_digest(&earlier.asset.sha256).unwrap().as_ref()));
        let mut changed = block.clone();
        changed[100] ^= 1;
        write(&changed);
        assert_eq!(installed_shards(id, &root, bundle(id).unwrap().shards).unwrap(), bundle(id).unwrap().shards);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Decides: Qwen4-35B-A3B's first shard, re-published with its MTP layer updated (2026-12-07), keeps its earlier version openable: the
    /// earlier version's size, chunk and verity pins are there beside the current one's, and a file is told the earlier version only by its
    /// probe; a file not there, short of the probe, or whose block hashes otherwise is the current one.
    #[test]
    fn qwen4_s_first_shard_keeps_its_earlier_version_and_tells_it_only_by_its_probe() {
        let id = Id { model: QWEN4, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
        let earlier = earlier_shards(id).unwrap();
        assert_eq!(earlier.len(), 1);
        let current = bundle(id).unwrap().shards;
        let first = &current[0];
        assert_eq!((earlier[0].asset.name.as_str(), earlier[0].asset.bytes), (first.name.as_str(), first.bytes));
        assert_ne!(earlier[0].asset.sha256, first.sha256);
        for asset in [&earlier[0].asset, first] {
            assert!(verity_digest(&asset.sha256).unwrap().is_some(), "{}", asset.sha256);
            assert_eq!(chunk_digests(&asset.sha256).unwrap().map(|list| list.len()), Some(93));
        }
        assert!(earlier[0].probe_offset < first.bytes && earlier[0].probe_offset % PROBE_BYTES as u64 == 0);
        let pins = verity_pins(id).unwrap();
        // (no file, a short one, another block: the current version)
        for probe in [None, Some(vec![0u8; PROBE_BYTES])] {
            let chosen = installed_pins(id, pins.clone(), |_, _| probe.clone()).unwrap();
            assert_eq!(chosen, pins);
        }
        // (bundles without earlier versions are left as they are, whatever the probe says)
        let other = Id::find(Some(MODEL), None, "IQ3_S").unwrap();
        assert!(earlier_shards(other).unwrap().is_empty());
        let pins = verity_pins(other).unwrap();
        assert_eq!(installed_pins(other, pins.clone(), |_, _| Some(vec![1u8; PROBE_BYTES])).unwrap(), pins);
    }

    fn qw(quant: &str) -> Id {
        Id::find(Some(MODEL), None, quant).unwrap()
    }

    fn ds(quant: &str) -> Id {
        Id::find(Some(DEEPSEEK), None, quant).unwrap()
    }

    /// Every on-demand quantization has its manifest: a model, an architecture, verity digests for
    /// every shard, and its official resources from their own repository.
    #[test]
    fn on_demand_bundles_pin_their_shards_and_resources() {
        for id in bundles().filter(|id| id.is_on_demand()) {
            let pins = on_demand(id).unwrap();
            assert_eq!(pins.verity.len(), pins.shards.len(), "{id}");
            assert!(!pins.shards.is_empty() && pins.shards.iter().all(|asset| asset.sha256.len() == 64), "{id}");
            let sources = on_demand_sources(id).unwrap();
            assert_eq!(sources.len(), pins.shards.len() + pins.resources.len() + pins.sidecars.len(), "{id}");
            assert_eq!(pins.model, id.model);
        }
        // Inkling-2-Mini: one GGUF a bundle, from Unsloth's repository at its revision, nothing beside it
        let inkling = on_demand(Id { model: INKLING, provider: UNSLOTH, quant: "UD-Q8_K_XL" }).unwrap();
        assert_eq!((inkling.architecture.as_str(), inkling.shards.len(), inkling.resources.len()), (crate::arch::inkling2::ARCHITECTURE, 1, 0));
        assert!(on_demand(ds("UD-IQ2_XXS")).unwrap().resources.is_empty());
        // ISTA's GSQ-RCO DeepSeek-V4.1: four shards and the Engram tables beside them, apart from
        // Qwen3.8's IQ2_XS
        let gsq = on_demand(ds("IQ2_XS")).unwrap();
        assert_eq!((gsq.model.as_str(), gsq.architecture.as_str(), gsq.shards.len()), (DEEPSEEK, "deepseek41", 4));
        assert_eq!(gsq.sidecars.iter().map(|sidecar| sidecar.architecture.as_str()).collect::<Vec<_>>(), ["deepseek41-engram"]);
        assert_eq!(verity_pins(ds("IQ2_XS")).unwrap().len(), 5);
        // its IQ2_XXS (the repository's Oct-27 split layout): six shards at their own revision, the sixth
        // the Engram file as the IQ2_XS bundle has it (made before that layout, from the earlier
        // revision, under the sixth shard's name), and no sidecars
        let xxs = on_demand(ds("IQ2_XXS")).unwrap();
        assert_eq!((xxs.model.as_str(), xxs.architecture.as_str(), xxs.shards.len(), xxs.sidecars.len()), (DEEPSEEK, "deepseek41", 6, 0));
        assert_eq!((xxs.shards[5].sha256.as_str(), xxs.verity[5].as_str(), xxs.shards[5].bytes),
                   (gsq.sidecars[0].asset.sha256.as_str(), gsq.sidecars[0].verity.as_str(), gsq.sidecars[0].asset.bytes));
        assert_eq!(xxs.shards[5].name, "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00006-of-00006.gguf");
        assert_eq!(verity_pins(ds("IQ2_XXS")).unwrap().len(), 6);
        // Unsloth's UD-IQ1_M: four shards of its own, and its Engram the same file, from ISTA's repository
        let ud = on_demand(ds("UD-IQ1_M")).unwrap();
        assert_eq!((ud.shards.len(), ud.sidecars.len()), (5, 0));
        assert_eq!((ud.shards[4].sha256.as_str(), ud.verity[4].as_str()), (gsq.sidecars[0].asset.sha256.as_str(), gsq.sidecars[0].verity.as_str()));
        let sources = on_demand_sources(ds("UD-IQ1_M")).unwrap();
        assert_eq!((sources[0].repository.as_str(), sources[4].repository.as_str()),
                   ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"));
        assert!(xxs.verity.iter().all(|digest| digest.bytes().any(|digit| digit != b'0')));
        let (first, engram) = (on_demand_sources(ds("IQ2_XXS")).unwrap(), on_demand_sources(ds("IQ2_XS")).unwrap());
        assert!(first[..5].iter().all(|source| source.revision == "a419d74cd28d5b9f8c5e2b9077d11a609c17bc32"));
        assert_eq!((first[5].revision.as_str(), first[5].path.as_str()),
                   ("cb02422c900df489cea5833e8a92171224059b3c", "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"));
        assert!(engram.iter().all(|source| source.revision == "cb02422c900df489cea5833e8a92171224059b3c"));
        assert!(on_demand(qw("IQ3_S")).is_err() && on_demand(qw("UD-IQ1_M")).is_err() && bundle(ds("UD-IQ1_M")).is_err());
        // a provider's manifest pins only its own bundles
        assert!(on_demand(Id { model: DEEPSEEK, provider: ISTA, quant: "UD-IQ1_M" }).is_err());
    }

    /// A model's context limit is its own: every DeepSeek-V4.1 bundle's 1048576, every Qwen3.8 bundle's 262144, Qwen4's 262144 (its
    /// GGUF declares 1048576, past what the GPU library addresses), Inkling-2-Mini's 1048576.
    #[test]
    fn a_bundles_context_limit_is_its_models() {
        for id in bundles() {
            let expected = if matches!(id.model, DEEPSEEK | DEEPSEEK_1214 | INKLING | MUSE_GLIMMER | NEMOCHONK) {
                1_048_576
            } else {
                262_144
            };
            assert_eq!(context_limit(id).unwrap(), expected, "{id}");
        }
        assert_eq!((context_limit(ds("IQ2_XS")).unwrap(), context_limit(qw("IQ3_S")).unwrap()), (1 << 20, 1 << 18));
    }

    /// Unsloth's Qwen3.8 UD-IQ1_M is a resident bundle fetched from its own repository and revision, with the official
    /// resources and the drafter every Qwen3.8 bundle shares; GSQ-RCO's still come from ISTA's.
    #[test]
    fn unsloths_qwen_bundle_comes_from_its_own_repository() {
        let pins = bundle(qw("UD-IQ1_M")).unwrap();
        assert_eq!(pins.shards.len(), 3);
        assert_eq!(architecture_of(qw("UD-IQ1_M")).unwrap(), "qwen4exp");
        assert_eq!(pins.drafter, bundle(qw("IQ2_XS")).unwrap().drafter);
        let unsloth = sources(qw("UD-IQ1_M")).unwrap();
        for source in &unsloth[..3] {
            assert_eq!((source.repository.as_str(), source.revision.as_str()), ("unsloth/Qwen3.8-Flash-Next-GGUF", "d96201194f103c906994f283f504209dc8d2a10c"));
            assert_eq!(source.path, format!("UD-IQ1_M/{}", source.asset.name));
        }
        assert!(unsloth[3..].iter().all(|source| source.repository == RESOURCE_REPOSITORY));
        assert!(sources(qw("IQ2_XS")).unwrap()[..2].iter().all(|source| source.repository == "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"));
        assert!(!qw("UD-IQ1_M").is_on_demand() && ds("UD-IQ1_M").is_on_demand());
        assert_ne!(shards(qw("UD-IQ1_M")).unwrap(), shards(ds("UD-IQ1_M")).unwrap());
    }

    /// A bundle is named by its model, provider and quantization; labels that leave one out name it when only one
    /// bundle has the rest. Earlier releases' names still name theirs.
    #[test]
    fn a_bundle_is_found_by_its_labels() {
        let unsloth_qwen = Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ1_M" };
        assert_eq!(Id::find(Some("qwen3.8-flash-next"), Some("unsloth"), "UD-IQ1_M"), Ok(unsloth_qwen));
        assert_eq!(Id::find(Some("Qwen3.8-Flash-Next"), None, "UD-IQ1_M"), Ok(unsloth_qwen));
        assert_eq!(Id::find(Some("DeepSeek-V4.1-Flash-1214"), None, "UD-IQ1_M").map(|id| id.provider), Ok(UNSLOTH));
        assert_eq!(Id::find(Some("DeepSeek-V4.1-Flash-1017"), None, "UD-IQ1_M").map(|id| id.provider), Ok(UNSLOTH));
        // IQ2_XS: ISTA-DASLab's, of both models; UD-IQ1_M: Unsloth's, of Qwen3.8 and DeepSeek-V4.1
        for (quant, provider) in [("IQ2_XS", Some("ISTA-DASLab")), ("UD-IQ1_M", None), ("UD-IQ1_M", Some("Unsloth"))] {
            let both = Id::find(None, provider, quant).unwrap_err();
            assert!(both.contains("Qwen3.8-Flash-Next") && both.contains("DeepSeek-V4.1-Flash-1017") && both.contains("give the model"), "{both}");
        }
        // (UD-IQ2_XXS: Unsloth's, of both DeepSeek-V4.1 releases)
        assert!(Id::find(None, None, "UD-IQ2_XXS").unwrap_err().contains("give the model"));
        assert_eq!(Id::find(Some(DEEPSEEK_1214), None, "UD-IQ2_XXS"), Ok(Id { model: DEEPSEEK_1214, provider: UNSLOTH, quant: "UD-IQ2_XXS" }));
        assert!(Id::find(Some("Qwen3.8-Flash-Next"), Some("ISTA-DASLab"), "UD-IQ1_M").unwrap_err().contains("unknown bundle UD-IQ1_M"));
        assert!(Id::find(Some("Qwen3.6-35B-A3B"), None, "Q4_K_M").unwrap_err().contains("unknown model"));
        // 0.1.3's names: the GSQ-RCO files' quantizations, the model without its release
        assert_eq!(Id::find(None, None, "GSQ-RCO-IQ2_XXS"), Ok(Id { model: DEEPSEEK, provider: ISTA, quant: "IQ2_XXS" }));
        assert_eq!(Id::find(Some("DeepSeek-V4.1-Flash"), None, "UD-IQ1_M"), Id::find(Some(DEEPSEEK), None, "UD-IQ1_M"));
        assert_eq!(models(), [MODEL, DEEPSEEK_1214, DEEPSEEK, QWEN4, INKLING, MUSE_GLIMMER, NEMOCHONK]);
        assert!(models().iter().all(|name| model(name).is_some()));
        assert_eq!(unsloth_qwen.to_string(), "Qwen3.8-Flash-Next / Unsloth / UD-IQ1_M");
        // a bundle's three labels name it alone
        for (index, id) in BUNDLES.iter().enumerate() {
            assert!(!BUNDLES[..index].contains(id), "{id}");
            assert_eq!(Id::find(Some(id.model), Some(id.provider), id.quant).as_ref(), Ok(id));
        }
    }

    /// Unsloth's Qwen3.8 bundles read their own table shard unless another table is named; without the shard, the most exact
    /// of the model's engram files in the bundle's directory, its engram directory or the one beside it. Bundles without a table
    /// shard of their own have none.
    #[test]
    fn a_bundle_reads_its_own_table_or_the_one_named() {
        let id = Id { model: MODEL, provider: UNSLOTH, quant: "UD-IQ1_M" };
        let offered: Vec<(String, bool)> = tables(id).unwrap().into_iter().map(|table| (table.precision, table.bundled)).collect();
        assert_eq!(offered, [("IQ4_NL".into(), true), ("BF16".into(), false), ("Q8_0".into(), false), ("Q5_1".into(), false)]);
        assert!(tables(qw("IQ2_XS")).unwrap().is_empty() && tables(ds("UD-IQ1_M")).unwrap().is_empty());
        let family = std::env::temp_dir().join(format!("straydog-bundle-engram-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&family);
        let root = family.join("Unsloth-UD-IQ1_M");
        std::fs::create_dir_all(family.join(ENGRAM_DIRECTORY)).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let read = |named: Option<&str>| table_in_with(&root, id, named).map(|found| found.map(|(table, path)| (table.precision, path)));
        assert_eq!(read(None), Ok(None));
        // without its shard (set up with another table), the most exact file there: the model's engram directory, or its own
        let q5 = family.join(ENGRAM_DIRECTORY).join("Qwen3.8-Flash-Next-engram-Q5_1.gguf_file");
        std::fs::write(&q5, b"").unwrap();
        assert_eq!(read(None), Ok(Some(("Q5_1".into(), q5.clone()))));
        let q8 = root.join("Qwen3.8-Flash-Next-engram-Q8_0.gguf_file");
        std::fs::write(&q8, b"").unwrap();
        assert_eq!(read(None), Ok(Some(("Q8_0".into(), q8.clone()))));
        // its own shard, there, unless another is named
        let shard = bundle(id).unwrap().shards[2].name.clone();
        std::fs::write(root.join(&shard), b"").unwrap();
        assert_eq!(read(None), Ok(Some(("IQ4_NL".into(), root.join(&shard)))));
        assert_eq!(read(Some("q5_1")), Ok(Some(("Q5_1".into(), q5))));
        assert!(read(Some("BF16")).unwrap_err().contains("engram BF16: no such table"));
        // the files whose trees the server builds: the table read, in the last shard's place
        let files = verity_files_in(&root, id).unwrap();
        assert!(files.iter().any(|(path, ..)| path.ends_with(&shard)) && !files.iter().any(|(path, ..)| *path == q8), "{files:?}");
        std::fs::remove_dir_all(family).unwrap();
    }

    /// Every bundle's footprint is the tensors of its files: what the three kinds add up to is the
    /// files' bytes but for their headers and alignment, and the kinds are those the models have.
    #[test]
    fn every_bundle_has_a_footprint_that_adds_up_to_its_files() {
        for id in bundles() {
            let footprint = footprint(id).unwrap();
            let mut files: u64 = shards(id).unwrap().iter().map(|asset| asset.bytes).sum();
            if id.is_on_demand() {
                files += on_demand(id).unwrap().sidecars.iter().map(|sidecar| sidecar.asset.bytes).sum::<u64>();
            }
            let tensors = footprint.dense + footprint.experts + footprint.tables;
            assert!(tensors <= files && files - tensors < files / 500, "{id}: {tensors} of {files}");
            if id.model == MUSE_GLIMMER {
                assert!(footprint.dense > 0 && footprint.experts == 0, "{id}");
            } else {
                assert!(footprint.dense > 0 && footprint.experts > footprint.dense, "{id}");
            }
        }
        // the state a token of context takes, which a model's bundles share: Qwen3.8's, the engine's own count (FP16 K/V and
        // the indexer keys of thirteen layers, 6.91 GiB at 262144, in host memory), DeepSeek-V4.1's compressed rows
        assert_eq!(footprint(qw("Q2_0")).unwrap().state_per_token, 28_288);
        assert_eq!(crate::model::state_per_token(true, crate::shape::QWEN38), 28_288);
        assert_eq!(crate::model::state_per_token(false, crate::shape::QWEN38), 26_112);
        assert_eq!(format!("{:.2}", (28_288u64 * 262_144) as f64 / (1u64 << 30) as f64), "6.91");
        // (Qwen4's: eleven such layers, its ten and its MTP layer's)
        assert!(bundles().into_iter().filter(|id| id.model == MODEL).all(|id| footprint(id).unwrap().state_per_token == 28_288));
        assert_eq!(footprint(Id { model: QWEN4, provider: UNSLOTH, quant: "UD-Q4_K_XL" }).unwrap().state_per_token, 23_936);
        assert_eq!(crate::model::state_per_token(true, crate::shape::QWEN4), 23_936);
        assert!((3000..3500).contains(&footprint(ds("IQ2_XXS")).unwrap().state_per_token));
        assert_eq!(footprint(ds("IQ2_XXS")).unwrap().state_per_token, footprint(ds("UD-IQ2_XXS")).unwrap().state_per_token);
        // the tables read from the drive: Engram (DeepSeek-V4.1's own file), the PLE table (Qwen3.8's)
        let engram = on_demand(ds("IQ2_XXS")).unwrap().shards[5].bytes;
        assert!(footprint(ds("IQ2_XXS")).unwrap().tables > engram / 100 * 99 && footprint(ds("IQ2_XXS")).unwrap().tables <= engram);
        assert_eq!(footprint(qw("Q2_0")).unwrap().tables, footprint(qw("IQ3_S")).unwrap().tables);
        assert!(footprint(Id { model: MODEL, provider: ISTA, quant: "Q8_0" }).unwrap_err().contains("no footprint"));
    }

    /// DSpark's drafter is pinned for every DeepSeek-V4.1 bundle, as Unsloth's file of a repository at a revision,
    /// and found in its directory or beside it; when found, its verity tree is among the bundle's (from the
    /// directory it lies in).
    #[test]
    fn the_dspark_drafter_is_pinned_for_every_deepseek_bundle_and_found_in_its_directories() {
        let source = dspark_source(ds("IQ2_XS")).unwrap().expect("a pinned DSpark");
        assert_eq!((source.asset.sha256.len(), source.verity.len(), source.revision.len()), (64, 64, 40));
        assert_eq!((source.repository.as_str(), source.asset.name.as_str()), ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", source.path.as_str()));
        assert!(!source.asset.name.contains('/') && source.asset.bytes > 7_000_000_000);
        assert!(dspark_source(qw("IQ2_XS")).unwrap().is_none());
        for quant in ["IQ2_XXS", "UD-IQ1_M", "UD-IQ2_XXS"] {
            assert_eq!(dspark_source(ds(quant)).unwrap().unwrap().asset, source.asset, "{quant}");
        }
        let pins = source.pins();
        assert_eq!((pins.architecture.as_str(), pins.shards.len(), pins.verity.len(), pins.sidecars.len()), ("dflash", 1, 1, 0));

        let family = std::env::temp_dir().join(format!("straydog-bundle-dspark-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&family);
        let root = family.join("GSQ-RCO-IQ2_XS");
        std::fs::create_dir_all(&root).unwrap();
        assert!(dspark_in(&root, ds("IQ2_XS")).unwrap().is_none());
        assert_eq!(verity_pins_in(&root, ds("IQ2_XS")).unwrap().len(), 5);
        // beside the model's directory (the quantizations' shared one)...
        std::fs::create_dir_all(family.join("dspark")).unwrap();
        std::fs::write(family.join("dspark").join(&source.asset.name), b"").unwrap();
        let (found, path) = dspark_in(&root, ds("IQ2_XS")).unwrap().unwrap();
        assert_eq!((found.asset, path.as_path()), (source.asset.clone(), family.join("dspark").join(&source.asset.name).as_path()));
        let files = verity_files_in(&root, ds("IQ2_XS")).unwrap();
        assert_eq!(files.len(), 6);
        assert_eq!(files[5].0, path);
        assert_eq!(files[5].1.name, source.asset.name);
        assert_eq!(files[0].0, root.join(&files[0].1.name));
        // ... or inside it, which comes first
        std::fs::create_dir_all(root.join("dspark")).unwrap();
        std::fs::write(root.join("dspark").join(&source.asset.name), b"").unwrap();
        assert_eq!(dspark_in(&root, ds("IQ2_XS")).unwrap().unwrap().1, root.join("dspark").join(&source.asset.name));
        // another quantization of the model finds the same file; no other model has one
        assert_eq!(dspark_in(&root, ds("UD-IQ2_XXS")).unwrap().unwrap().1, root.join("dspark").join(&source.asset.name));
        assert!(dspark_in(&root, qw("IQ2_XS")).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&family);
    }

    /// DSpark's drafter is pinned for every Inkling-2-Mini bundle and discovered in `dspark/` inside or beside the bundle directory.
    #[test]
    fn the_dspark_drafter_is_pinned_for_every_inkling_bundle() {
        let ink = |quant: &'static str| Id { model: INKLING, provider: UNSLOTH, quant };
        let source = dspark_source(ink("UD-Q4_K_XL")).unwrap().expect("a pinned Inkling DSpark");
        assert_eq!((source.asset.sha256.len(), source.verity.len(), source.revision.len()), (64, 64, 40));
        assert_eq!(source.asset.name.as_str(), "dspark-Inkling-2-Mini-Q8_0.gguf");
        assert_eq!(source.asset.bytes, 503_889_952);
        for id in bundles().into_iter().filter(|id| id.model == INKLING) {
            assert_eq!(dspark_source(id).unwrap().unwrap().asset, source.asset, "{id}");
        }
        let pins = source.pins();
        assert_eq!((pins.architecture.as_str(), pins.shards.len(), pins.verity.len(), pins.sidecars.len()), ("dflash", 1, 1, 0));
    }

    /// DeepSeek-V4.1-Flash-1214 has its own DSpark drafter and vision encoder manifests, distinct from 1017's.
    #[test]
    fn deepseek_1214_uses_its_own_dspark_and_vision_manifests() {
        let id_1214 = Id { model: DEEPSEEK_1214, provider: UNSLOTH, quant: "UD-IQ1_M" };
        let id_1017 = ds("UD-IQ1_M");
        let dspark_1214 = dspark_source(id_1214).unwrap().expect("1214 DSpark");
        let dspark_1017 = dspark_source(id_1017).unwrap().expect("1017 DSpark");
        assert_eq!(dspark_1214.asset.name, "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
        assert_eq!(dspark_1214.repository, "unsloth/DeepSeek-V4.1-Flash-1214-GGUF");
        assert_ne!(dspark_1214.asset.sha256, dspark_1017.asset.sha256);
        let vision_1214 = vision_source(id_1214).unwrap().expect("1214 vision");
        let vision_1017 = vision_source(id_1017).unwrap().expect("1017 vision");
        assert_eq!(vision_1214.asset.name, "DeepSeek-V4.1-Flash-1214-Vision-BF16.gguf");
        assert_eq!(vision_1214.repository, "deepseek-ai/DeepSeek-V4.1-Flash-1214");
        assert_eq!(vision_1214.tensors.len(), 306);
        assert_ne!(vision_1214.asset.sha256, vision_1017.asset.sha256);
    }

    #[test]
    fn muse_glimmer_and_nemochonk_bundles_and_sidecars_are_pinned() {
        let muse_q4 = Id { model: MUSE_GLIMMER, provider: UNSLOTH, quant: "UD-Q4_K_XL" };
        let muse_q8 = Id { model: MUSE_GLIMMER, provider: UNSLOTH, quant: "Q8_0" };
        let nemo_q4 = Id { model: NEMOCHONK, provider: UNSLOTH, quant: "UD-Q4_K_XL" };

        assert_eq!(on_demand(muse_q4).unwrap().shards.len(), 1);
        assert_eq!(on_demand(muse_q8).unwrap().shards.len(), 1);
        assert_eq!(on_demand(nemo_q4).unwrap().shards.len(), 2);

        let df_q4 = dflash_gguf_source(muse_q4).unwrap().expect("Muse UD-Q4_K_XL DFlash2");
        let df_q8 = dflash_gguf_source(muse_q8).unwrap().expect("Muse Q8_0 DFlash2");
        assert_eq!(df_q4.asset.name, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        assert_eq!(df_q8.asset.name, "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        assert!(dflash_gguf_source(nemo_q4).unwrap().is_none());

        let mm = mmproj_source(muse_q4).unwrap().expect("Muse mmproj");
        assert_eq!(mm.asset.name, "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        assert_eq!(mmproj_source(muse_q8).unwrap().unwrap().asset, mm.asset);
        let nemo_mm = mmproj_source(nemo_q4).unwrap().expect("NemoChonk mmproj");
        assert_eq!(nemo_mm.asset.name, "mmproj-F16.gguf");
        assert_eq!(nemo_mm.asset.bytes, 3_339_516_384);
        assert_eq!(nemo_mm.repository, "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF");
        let nemo_mtp = mtp_gguf_source(nemo_q4).unwrap().expect("NemoChonk MTP");
        assert_eq!(nemo_mtp.asset.name, "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
        assert_eq!(nemo_mtp.asset.bytes, 3_530_492_736);
        assert_eq!(nemo_mtp.repository, "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF");
        assert_eq!(nemo_mtp.pins().quantization, MTP_QUANTIZATION);
        assert_eq!(df_q4.pins().architecture, DSPARK_ARCHITECTURE);
        assert!(mtp_gguf_source(muse_q4).unwrap().is_none());
        assert!(RETIRED.contains(&INKLING));
        assert!(RETIRED.contains(&DEEPSEEK));

        // Local bundles must never inherit pinned sidecars or verity files.
        let local_muse = Id { model: MUSE_GLIMMER, provider: LOCAL, quant: "local" };
        let local_nemo = Id { model: NEMOCHONK, provider: LOCAL, quant: "local" };
        assert!(dflash_gguf_source(local_muse).unwrap().is_none());
        assert!(mmproj_source(local_muse).unwrap().is_none());
        assert!(mtp_gguf_source(local_nemo).unwrap().is_none());
        assert!(mmproj_source(local_nemo).unwrap().is_none());
        assert!(verity_files_in(std::path::Path::new("."), local_muse).unwrap().is_empty());
        assert!(verity_files_in(std::path::Path::new("."), local_nemo).unwrap().is_empty());
    }
}
