//! What the tests that need model files share.

/// The environment variable `name` naming a model's files, or None: the test is skipped and
/// says so. With STRAYDOG_REQUIRE_MODEL set (a job that must check the models) a missing one
/// fails the test instead of passing it unchecked.
#[allow(dead_code)]
/// The pinned Qwen3.8 generations the GPU tests compare against: those of the engine's default numerics (tests/golden/model.json), or
/// with STRAYDOG_EXPERT_Q8=0 and STRAYDOG_MOE_DOWN_Q8=0 the F32 experts' (tests/golden/model_f32.json, pinned before the INT8 expert
/// kernels became the default): the INT8 activations change the logits, and the F32 reference stays checkable on its own.
#[allow(dead_code)]
pub fn golden_model_path() -> std::path::PathBuf {
    let off = |name: &str| std::env::var(name).is_ok_and(|value| value == "0");
    let file = if off("STRAYDOG_EXPERT_Q8") && off("STRAYDOG_MOE_DOWN_Q8") { "model_f32.json" } else { "model.json" };
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden").join(file)
}

pub fn model_env(name: &str, what: &str) -> Option<std::ffi::OsString> {
    let value = std::env::var_os(name);
    if value.is_none() {
        assert!(std::env::var_os("STRAYDOG_REQUIRE_MODEL").is_none(),
                "{name} is not set but STRAYDOG_REQUIRE_MODEL is: set {name} to {what}");
        eprintln!("skipped: set {name} to {what}");
    }
    value
}

/// The quantization of the DeepSeek-V4.1 GSQ-RCO bundle in STRAYDOG_DS41: STRAYDOG_DS41_QUANT, else
/// IQ2_XS (GSQ-RCO-IQ2_XXS for the six-shard bundle).
#[allow(dead_code)]
pub fn deepseek41_quantization() -> String {
    std::env::var("STRAYDOG_DS41_QUANT").unwrap_or_else(|_| "IQ2_XS".into())
}

/// The DeepSeek-V4.1 bundle of [`deepseek41_quantization`].
#[allow(dead_code)]
pub fn deepseek41_bundle() -> straydog_engine::bundle::Id {
    let bundle = straydog_engine::bundle::Id::find(Some(straydog_engine::bundle::DEEPSEEK), None, &deepseek41_quantization());
    bundle.expect("a pinned DeepSeek-V4.1 bundle")
}
