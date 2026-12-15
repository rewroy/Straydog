//! What the tests that need model files share.

/// The pinned Qwen3.8 generations the GPU tests compare against: those of the engine's default numerics (tests/golden/model.json), or
/// with STRAYDOG_EXPERT_Q8=0 and STRAYDOG_MOE_DOWN_Q8=0 the F32 experts' (pinned before the INT8 expert kernels became the default): the
/// INT8 activations change the logits, and the F32 reference stays checkable on its own. tests/golden/model_f32.json holds only the F32
/// requests' fields that differ from model.json's (placement, request name, field), laid over model.json's.
#[allow(dead_code)]
pub fn golden_model() -> serde_json::Value {
    let mut golden = golden_file("model.json");
    if f32_experts() {
        let overlay = golden_file("model_f32.json");
        for (placement, requests) in overlay["placements"].as_object().unwrap() {
            for (name, fields) in requests["requests"].as_object().unwrap() {
                let request = golden["placements"][placement]["requests"].as_array_mut().unwrap().iter_mut()
                    .find(|request| request["name"] == name.as_str()).unwrap();
                for (field, value) in fields.as_object().unwrap() {
                    request[field] = value.clone();
                }
            }
        }
    }
    golden
}

/// Re-pins `golden` (STRAYDOG_GOLDEN_UPDATE): model.json whole, or in F32 mode model_f32.json's fields that differ from model.json's.
#[allow(dead_code)]
pub fn golden_model_write(golden: &serde_json::Value) {
    let (file, value) = if f32_experts() {
        let base = golden_file("model.json");
        let mut placements = serde_json::Map::new();
        for (placement, expected) in golden["placements"].as_object().unwrap() {
            let mut requests = serde_json::Map::new();
            for request in expected["requests"].as_array().unwrap() {
                let name = request["name"].as_str().unwrap();
                let pinned = base["placements"][placement]["requests"].as_array().unwrap().iter()
                    .find(|other| other["name"] == name).unwrap();
                let fields: serde_json::Map<String, serde_json::Value> = request.as_object().unwrap().iter()
                    .filter(|(field, value)| pinned.get(field.as_str()) != Some(*value))
                    .map(|(field, value)| (field.clone(), value.clone()))
                    .collect();
                if !fields.is_empty() {
                    requests.insert(name.to_string(), fields.into());
                }
            }
            if !requests.is_empty() {
                placements.insert(placement.clone(), serde_json::json!({ "requests": requests }));
            }
        }
        ("model_f32.json", serde_json::json!({ "placements": placements }))
    } else {
        ("model.json", golden.clone())
    };
    // The files' layout: one space per level (to_string_pretty indents by two).
    let text: String = serde_json::to_string_pretty(&value).unwrap().lines()
        .map(|line| {
            let depth = line.len() - line.trim_start_matches(' ').len();
            format!("{}{}\n", " ".repeat(depth / 2), &line[depth..])
        })
        .collect();
    std::fs::write(golden_dir().join(file), text).unwrap();
}

fn f32_experts() -> bool {
    let off = |name: &str| std::env::var(name).is_ok_and(|value| value == "0");
    off("STRAYDOG_EXPERT_Q8") && off("STRAYDOG_MOE_DOWN_Q8")
}

fn golden_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn golden_file(name: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(golden_dir().join(name)).unwrap()).unwrap()
}

/// The environment variable `name` naming a model's files, or None: the test is skipped and
/// says so. With STRAYDOG_REQUIRE_MODEL set (a job that must check the models) a missing one
/// fails the test instead of passing it unchecked.
#[allow(dead_code)]
pub fn model_env(name: &str, what: &str) -> Option<std::ffi::OsString> {
    let value = std::env::var_os(name);
    if value.is_none() {
        assert!(std::env::var_os("STRAYDOG_REQUIRE_MODEL").is_none(),
                "{name} is not set but STRAYDOG_REQUIRE_MODEL is: set {name} to {what}");
        eprintln!("skipped: set {name} to {what}");
    }
    value
}

/// The quantization of the pinned DeepSeek-V4.1 bundle in STRAYDOG_DS41: STRAYDOG_DS41_QUANT, else UD-IQ1_M
/// (DeepSeek-V4.1-Flash-1214's, the one setup offers; GSQ-RCO-IQ2_XS names DeepSeek-V4.1-Flash-1017's, which
/// installations keep).
#[allow(dead_code)]
pub fn deepseek41_quantization() -> String {
    std::env::var("STRAYDOG_DS41_QUANT").unwrap_or_else(|_| "UD-IQ1_M".into())
}

/// The DeepSeek-V4.1 bundle of [`deepseek41_quantization`]: DeepSeek-V4.1-Flash-1214's where it has one, else
/// DeepSeek-V4.1-Flash-1017's.
#[allow(dead_code)]
pub fn deepseek41_bundle() -> straydog_engine::bundle::Id {
    use straydog_engine::bundle::{Id, DEEPSEEK, DEEPSEEK_1214};
    let quant = deepseek41_quantization();
    Id::find(Some(DEEPSEEK_1214), None, &quant).or_else(|_| Id::find(Some(DEEPSEEK), None, &quant)).expect("a pinned DeepSeek-V4.1 bundle")
}
