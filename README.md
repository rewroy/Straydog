<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-wordmark-dark.png">
    <img src="assets/logo-wordmark.png" alt="Straydog" width="240">
  </picture>
</p>

# Straydog

A local inference engine with an OpenAI-compatible server, packaged as one executable per GPU
backend. It serves pinned GGUF bundles of **DeepSeek-V4.1-Flash-1214**, **Qwen3.8-Flash-Next**,
**Qwen4-35B-A3B**, **Muse-Glimmer-1.5-30B**, and **NemoChonk-Nano-95B-A7B-Preview** (plus unpinned
local GGUF files of those architectures).

Supported platforms:
- **Linux + AMD GPUs (ROCm)** — primary ROCm/HIP target (RDNA4 by default).
- **Windows + NVIDIA GPUs (CUDA 13)** — RTX 20/30/40/50 by default.
- **Linux + NVIDIA GPUs (CUDA 13)** — verified under WSL2; not yet tested on native Linux.
- AMD GPUs on Windows are not supported.

Core principles:
- **Every rounding named.** Weights run in their original GGUF quantization decoded exactly, and
  every routed expert a token selects is computed by default. Every precision shortcut taken for
  speed — and every opt-in expert-skipping switch (`--expert-floor`, `--expert-keep`) — is listed
  under [Numerics](#numerics). Speculative verification matches token-by-token decode within each
  engine's tested exactness scope (see [Numerics](#numerics)).
- **Isolated.** The engine runs in a worker process with no network access (`bubblewrap` on Linux,
  a dedicated `AppContainer` on Windows). Every model, vision, and drafter file a release lists is
  pinned by SHA-256 and authenticated on download (files it does not list run as they are:
  [Models](#models)).
- **Fast on one or several GPUs.** Uses full GPU residency when a model fits; otherwise overflows
  experts to host RAM (computed on CPU for Qwen3.8, streamed on demand into VRAM for
  DeepSeek-V4.1). Single GPU (`0`) is the default; pass multiple GPUs with `-gpu 0,1` to split
  every layer across cards (or `-sm layer` to split by layer ranges).

Architecture and detailed measurements: [docs/DESIGN.md](docs/DESIGN.md).

---

## Quick Start

```bash
# Guided setup: inspect GPUs/RAM, pick a model, download & verify it, and write config.toml
straydog setup

# Start the server (http://127.0.0.1:8080)
straydog
```

`straydog setup` lists the pinned bundles that can run on your machine, recommends one, checks free
disk space, resumes or verifies existing files, fetches optional extras (DSpark and vision for
DeepSeek-V4.1; MTP or DFlash2 and vision for Qwen3.8; DFlash2 and vision for Qwen4 and
Muse-Glimmer-1.5-30B), and writes `config.toml` in the platform's config directory.

Every interactive prompt also has a CLI flag for scripting:

```bash
# Non-interactive setup for DeepSeek-V4.1
straydog setup --yes --model-name DeepSeek-V4.1-Flash-1214 --provider Unsloth --quant UD-IQ1_M --dir ~/models

# Non-interactive setup for Qwen3.8 with the DFlash2 drafter (~1.2 GB download)
straydog setup --yes --model-name Qwen3.8-Flash-Next --dflash --dir ~/models

# Other useful setup flags:
#   --mtp / --no-mtp     explicitly include or omit the Qwen3.8 MTP drafter
#   --engram Q8_0        choose an alternate Unsloth Qwen3.8 engram table (BF16, Q8_0, Q5_1, IQ4_NL)
#   --vision-only        fetch only the vision encoder for an already-installed model
#   --offline            authenticate local files without downloading
#   --config FILE        write settings to a custom TOML file
#   --list               print machine info and bundle catalog as JSON
```

### Manual Fetch and Serve

```bash
# DeepSeek-V4.1-Flash-1214 (fetches bundle, DSpark drafter, and vision encoder)
straydog fetch -m ~/models/ds41 --model-name DeepSeek-V4.1-Flash-1214 --provider Unsloth --quant UD-IQ1_M
straydog -m ~/models/ds41 -gpu 0,1 --api-key-file ~/.straydog-key

# Qwen3.8-Flash-Next with an optional drafter (MTP or DFlash2)
straydog fetch -m ~/models/IQ3_S --model-name Qwen3.8-Flash-Next --provider ISTA-DASLab --quant IQ3_S
straydog fetch-dflash --model-draft ~/models/dflash2   # DFlash2 drafter (~1.2 GB download, up to 7 drafts/pass)
straydog fetch-mtp --model-draft ~/models/mtp          # or MTP drafter (~5.2 GB download, up to 3 drafts/pass)
straydog -m ~/models/IQ3_S -md ~/models/dflash2 -gpu 0,1 --api-key-file ~/.straydog-key

# Qwen4-35B-A3B (its GGUF holds its MTP layer: it drafts with it, nothing more to fetch)
straydog fetch -m ~/models/qwen4 --model-name Qwen4-35B-A3B --quant UD-Q4_K_XL
straydog -m ~/models/qwen4 -gpu 0,1 --api-key-file ~/.straydog-key
# or with its DFlash2 drafter (~0.8 GB download)
straydog fetch-dflash --model-draft ~/models/qwen4-dflash2 --model-name Qwen4-35B-A3B
straydog -m ~/models/qwen4 -md ~/models/qwen4-dflash2 -gpu 0,1 --api-key-file ~/.straydog-key

# Muse-Glimmer-1.5-30B (fetches bundle, DFlash2 drafter, and vision projector)
straydog fetch -m ~/models/muse --model-name Muse-Glimmer-1.5-30B --quant UD-Q4_K_XL
straydog -m ~/models/muse -gpu 0,1 --api-key-file ~/.straydog-key

# NemoChonk-Nano-95B-A7B-Preview (53.4 GB, two shards)
straydog fetch -m ~/models/nemochonk --model-name NemoChonk-Nano-95B-A7B-Preview --quant UD-Q4_K_XL
straydog -m ~/models/nemochonk -gpu 0,1 --api-key-file ~/.straydog-key
```

Before they download, `straydog setup` and the `fetch` commands read one small file from this repository's
[v0.1.0 release](https://github.com/rewroy/Straydog/releases/tag/v0.1.0), `pins.signed`: where pinned files
are now when their repository took away the revision a release pinned, signed with the release key. It
changes only where a file is downloaded from; the file must still match the release's SHA-256. It is kept
in Straydog's data folder (`~/.local/share/straydog`, `%LOCALAPPDATA%\Straydog`); `--offline` reads nothing.

Like `llama-server`, running `straydog` with no subcommand starts the HTTP server on
`http://127.0.0.1:8080`. `-m` accepts a bundle directory or its first shard, and `-md` accepts a
drafter directory or its GGUF file (DFlash2 vs. MTP is detected automatically). Most CLI flags have
a corresponding `STRAYDOG_*` environment variable (e.g. `STRAYDOG_CTX_SIZE`) and TOML key via
`--config FILE` (defaulting to the file written by `straydog setup`). Exceptions: `--lora`,
`--lora-scaled`, `--no-prefix-cache`, `--keep-conversation`, and `--stop-on-stdin` have no
environment variable; in TOML, use `prefix_cache = false` instead of `--no-prefix-cache`, and
`--stop-on-stdin` is CLI-only. Precedence is:
**CLI flags > environment variables > config file**. Run `straydog --print-config` to inspect the
effective settings and their sources.

---

## Models

Bundles are identified by three labels: `--model-name`, `--provider`, and `--quant` (any
unambiguous subset is accepted, and the server infers them from `-m`). Unsloth bundles are
recommended ahead of ISTA-DASLab bundles by `straydog setup`.

| Model | Provider | Quantization | Size | Notes |
| --- | --- | --- | ---: | --- |
| DeepSeek-V4.1-Flash-1214 | Unsloth | `UD-IQ1_M` | 250.4 GB | recommended |
| | Unsloth | `UD-IQ2_XXS` | 300.5 GB | |
| Qwen3.8-Flash-Next | Unsloth | `UD-IQ3_XXS` | 83.6 GB | Dynamic V3.1 |
| | Unsloth | `UD-IQ2_XS` | 75.8 GB | |
| | Unsloth | `UD-IQ1_M` | 68.0 GB | |
| | Unsloth | `UD-IQ1_S` | 66.4 GB | |
| | ISTA-DASLab | `IQ3_S` | 83.6 GB | GSQ-RCO; closest to BF16 |
| | ISTA-DASLab | `IQ3_XXS` | 75.8 GB | |
| | ISTA-DASLab | `IQ2_XS` | 68.0 GB | |
| | ISTA-DASLab | `Q2_0` | 66.4 GB | fastest |
| Qwen4-35B-A3B | Unsloth | `UD-Q4_K_XL` | 36.6 GB | Dynamic 3.5; Apache-2.0; MTP layer in the model's GGUF (+0.9 GB vision projector) + LoRA |
| | Unsloth | `UD-IQ2_XS` | 24.5 GB | Dynamic 3.5; low-VRAM (~4.2 GiB incl. margin, full VRAM on 16 GB Linux); shares Engram shard + LoRA |
| Muse-Glimmer-1.5-30B | Unsloth | `UD-Q4_K_XL` | 15.7 GB | Apache-2.0; DFlash2 (11 drafts default) + Vision + LoRA |
| | Unsloth | `Q8_0` | 29.6 GB | Apache-2.0; DFlash2 (`Q8_0`) + Vision + LoRA |
| NemoChonk-Nano-95B-A7B-Preview | Unsloth | `UD-Q4_K_XL` | 53.4 GB | 2 shards; reasoning (`[THINK]`) + tool calls + MTP (`Q8_0`) + Vision (`mmproj-F16.gguf`); up to 1M ctx |

For **Muse-Glimmer-1.5-30B**, `straydog setup` and `straydog fetch` fetch the pinned companion
DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` or `Q8_0.gguf`, up to 11 drafts a pass by
default via `--draft-max`, up to 15; `--no-dflash` to skip) and vision projector
(`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`) alongside the model (`--ctx-size` up to 1,048,576).
A LoRA adapter for it (a GGUF file of `general.type = adapter`) is added with `--lora FILE`, or `--lora-scaled FILE SCALE`
at another strength; either can be repeated. Its terms on `attn_output`, `ffn_down` and the token embedding are added to those
weights' outputs, and the model's own files are left as they are; an adapter that changes any other weight is refused. Saved
prompts and kept conversations of a start with adapters are kept apart from those without.

For **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next** (`qwen4exp`), `--lora FILE` and `--lora-scaled FILE SCALE` (repeatable)
attach `output.weight` LoRA adapters (total merged rank up to 64, F32 or F16 `lora_b`, e.g. language-leak fixes) across
single-GPU, two-GPU split-head, MTP, and DFlash2 paths without modifying model shards; an adapter targeting any weight
other than `output.weight` is refused, and prefix/conversation caches are isolated from runs without adapters.

For **NemoChonk-Nano-95B-A7B-Preview**, `straydog setup` and `straydog fetch` fetch both the pinned
MTP drafter (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.53 GB into `mtp/`, SHA-256 and
fs-verity authenticated before any tensor reaches the GPU; `--no-mtp` to skip) and the pinned
vision projector (`mmproj-F16.gguf`, 3.34 GB into `mmproj/`; `--no-vision` to skip, or
`--vision-only` to add later) alongside the model. The vision encoder streams layer-by-layer on
GPU 0 with 0 permanent VRAM. Reasoning (`[THINK]`) and tool calls come back as OpenAI reasoning and
tool calls, `reasoning_effort` takes `low`, `high` (the default) or `max`, and `--ctx-size` goes up
to 1,048,576 (K/V in host memory where VRAM cannot hold it). MTP runs speculative decoding with
confidence-gated adaptive 1–3 drafts per pass by default via `--draft-max` /
`STRAYDOG_NEMO_MTP_DRAFTS` and `STRAYDOG_NEMO_MTP_ADAPTIVE` (`--draft-max 0` to disable, with up to
4-row prompt-lookup verification).

Retired models — **DeepSeek-V4.1-Flash-1017** (Unsloth `UD-IQ1_M` and `UD-IQ2_XXS`, ISTA-DASLab
`IQ2_XXS` and `IQ2_XS`) and **Inkling-2-Mini** (Unsloth `UD-Q4_K_XL` 17.6 GB and `UD-Q8_K_XL`
22.9 GB) — stay pinned so existing installations continue to start checked as before. `straydog setup`
no longer offers or recommends them, and sets one up only when its model is named. Settings written
by `0.1.3` and earlier (`GSQ-RCO-IQ2_XXS`, `GSQ-RCO-IQ2_XS`, `DeepSeek-V4.1-Flash`) continue to map
to the corresponding ISTA-DASLab bundles automatically.

GGUF files of these models that no release pins (another quantization, a file you made) start too:
give their directory (or one of their files) as `-m`. They must be the model's architecture at a size
Straydog computes (Qwen3.8-Flash-Next's or Qwen4-35B-A3B's `qwen4exp`, DeepSeek-V4.1's `deepseek41`, Inkling-2-Mini's
`inkling2_loop`, NemoChonk-Nano-95B-A7B-Preview's `nemochonk`, Muse-Glimmer-1.5-30B's `muse-glimmer`),
well-formed GGUFs with every part of a split there, and a Qwen model needs `tokenizer.json`,
`chat_template.jinja` and `config.json` beside them. The bundle is named `local`, its quantization
being the directory's name. Such files are read as they are: no SHA-256, no verity tree, and no check
that they are unchanged while served.

### Drafters and Vision Encoders

- **Qwen3.8 DFlash2 (`--dflash` / `straydog fetch-dflash`)**: Five-layer block-diffusion drafter
  converted deterministically on CPU from `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, ~1.2 GB
  download) into `Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` (760 MB). Proposes up to 7 drafts per pass
  (`--draft-max`, default `7`) with ~506 MB GPU weights and host-resident BF16 selector codebooks.
- **Qwen3.8 MTP (`--mtp` / `straydog fetch-mtp`)**: Official MTP drafter (~5.2 GB source download,
  quantized to Q2_0 GGUF). Default drafter in `straydog setup`; proposes up to 3 drafts per pass
  (`--draft-max`, default `3`).
- **Qwen4 MTP**: The model's own GGUF holds its MTP layer, so it drafts without `-md` or a
  download (up to 3 drafts per pass; `--draft-max 0` turns drafting off).
- **Qwen4 DFlash2 (`--dflash` / `straydog fetch-dflash --model-name Qwen4-35B-A3B`)**: Five-layer
  causal block-diffusion drafter converted on CPU from `RadixArk/Qwen4-35B-A3B-Dflash2` (the
  repository states no license; ~0.8 GB download) into `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (539 MB),
  up to 7 drafts per pass. Served on two R9700 without a temperature it decodes code at 363 tok/s
  against MTP's 290 and math at 435 against 351, but agent sessions at 257 against 283 and Japanese at
  260 against 307, so MTP stays the default.
- **Muse-Glimmer DFlash2 & Vision (`dflash/` and `mmproj/`)**: Prebuilt pinned GGUF companion
  drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 1.88 GB for `UD-Q4_K_XL`, or `Q8_0.gguf`
  2.96 GB for `Q8_0`; 11 drafts per pass by default via `--draft-max`, up to 15) and vision
  projector (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.06 GB), fetched automatically by
  `straydog setup` and `straydog fetch`.
- **DeepSeek-V4.1 DSpark**: 8.0 GB three-stage block drafter downloaded into `dspark/` by `setup`
  and `fetch` and picked up automatically (`DS41_DSPARK=0` disables it).
- **NemoChonk MTP (`mtp/`)**: Pinned companion single-layer MTP GGUF
  (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, 3.53 GB), fetched automatically by
  `straydog setup` and `straydog fetch` and authenticated via `Pinned::open` (SHA-256 and fs-verity)
  for pinned bundles (`--no-mtp` skips in setup; `--draft-max` / `STRAYDOG_NEMO_MTP_DRAFTS` sets the
  max draft count, default `3` with confidence-gated adaptive 1–3 drafting;
  `STRAYDOG_NEMO_MTP_ADAPTIVE=0` disables gating; `--draft-max 0` disables it).
- **Vision**: `fetch` / `setup` builds DeepSeek-V4.1's vision encoder from the official checkpoint
  tensors and downloads Qwen3.8's `mmproj-Qwen3.8-Flash-Next-BF16.gguf` and Qwen4's
  `mmproj-BF16.gguf` into the shared model directory (also selectable via `--mmproj`).

### Engram / PLE Tables

- **Unsloth Qwen3.8**: Bundles share the last shard (the 51.2B-value PLE/engram table, `IQ4_NL`,
  28.8 GB). Higher-precision shared tables (`BF16` 102.4 GB, `Q8_0` 54.4 GB, `Q5_1` 38.4 GB) can
  be selected via `straydog setup --engram Q8_0` or `--engram` (`STRAYDOG_ENGRAM`) and are stored
  in a shared `engram/` folder beside the bundles.
- **Unsloth Qwen4**: The bundle's second shard is its PLE table (`IQ4_NL`, 11.5 GB), included in
  the size above.
- **DeepSeek-V4.1**: Bundle sizes above include the 110.6 GB Engram tables, which remain on SSD
  and are read a few rows per token.

---

## Placement and Persistence

### VRAM Budgets and Automatic Placement

By default each GPU's budget is its free VRAM minus a safety margin (512 MiB or 3% on Linux; an
eighth of a small card + 256 MiB, or 2 GiB on 16 GB+ cards, on Windows). Override with `--vram 28`
(per GPU) or `--vram 30,10` (explicit per-card budgets).

- **Qwen3.8 placement cascade**: Full residency with K/V in VRAM → full residency with K/V in host
  memory (prefill batches 4096 down to 1024, with drafter then without) → partial residency (hot
  experts in VRAM slots, remaining experts computed on CPU). The startup `ready` line reports the
  chosen placement and, when falling back, how much additional VRAM the next tier would need.
- **Prefill & decode tuning switches** (all auto-configured by default):
  - `STRAYDOG_PREFILL_WIDE=off` — disable wider-than-4096 prefill batches on long reads (8K+ new
    tokens) when spare VRAM allows.
  - `STRAYDOG_PRESTAGE=0` — disable expert pre-staging over PCIe on partially resident dual-GPU
    NVIDIA setups.
  - `STRAYDOG_INTERLEAVE=0|1` — override automatic CPU/GPU row interleaving during low-VRAM
    single-GPU verification.
  - `STRAYDOG_HOST_TIER=0|1` — control page-locked hot-expert host tier vs. whole-layer locking
    when host lock budgets are tight.
  - `STRAYDOG_CHECKPOINTS` / `STRAYDOG_CHECKPOINT_GIB` — adjust the in-memory conversation
    checkpoint pool for on-demand engines (DeepSeek-V4.1, Inkling-2-Mini, Muse-Glimmer, NemoChonk;
    default: 4 conversations in 2 GiB).
  - `STRAYDOG_LOOP_GUARD=0` — disable the automatic repetition loop guard (enabled by default across
    all workers; holds repeating runs before streaming, rewinds with the loop-opening token banned,
    and exempts tool-call bodies).
  - `--expert-keep N` (`STRAYDOG_EXPERT_KEEP` / `expert_keep` in `config.toml`; default `all` / `384`) —
    opt-in routed-expert pruning for **DeepSeek-V4.1-Flash-1214** (`256..=384`; `320` is the setting
    measured, the one whose 12,800 experts fit 2x 32 GiB VRAM and 128 GiB RAM together), in effect from
    the first start. In every layer the `384 - N` experts lowest in the built-in ranking are left out of
    residency, and their router bias is lowered by 0.5 (`STRAYDOG_EXPERT_KEEP_PENALTY`, or `hard` to
    exclude them outright): the router still takes one where it wants it by more than that, read from
    the drive and cached apart from the kept experts. No GGUF is modified; standard exact routing when
    unset. Measured on 2x R9700 with 128 GiB RAM (`UD-IQ2_XXS`, context 262,144): agent requests
    decoded 83–95 tok/s at 320 against 72 with every expert and written code stayed clean, but a reply
    asked to reconsider its answer wrote that answer again in other words 3 times in 25, never in 19
    with every expert. With the host tier held to 40 GiB, as on a machine of about 64 GB RAM, 320 still
    decoded faster than every expert in 4 of 5 requests. Not measured on a single GPU of 16 GB or less
    (see `docs/DESIGN.md`). Rejected on other models and on GGUFs whose router biases do not match the
    1214 fingerprint.

### Keeping a Conversation Across Starts

Enable `--keep-conversation` (`keep_conversation = true` in `config.toml`) to preserve active
conversation state across planned restarts (off by default):

- **What and when**: Saves the latest conversation state (tokens, recurrent state, K/V, and
  indexer blocks; minimum 1,024 tokens, text-only) once on graceful shutdown (Ctrl+C, console/session
  close, or `stop` on stdin with `--stop-on-stdin`). Nothing is written per request.
- **Capacity & storage**: Up to four sealed files per bundle under `<data dir>/conversation`
  (~28 KB/token; ~1.0 GB for 36K tokens). Sealed with AES-256-GCM under a per-user key wrapped by
  Windows DPAPI or the Linux kernel keyring (cleared on Linux reboot).
- **Lazy reload**: On the next start, only token prefixes are read; the full state loads only when
  a matching prompt arrives. Stale files from another bundle, context, or placement are removed
  automatically, as are all kept files if started without `--keep-conversation`.

---

## API

OpenAI-compatible endpoints on `http://127.0.0.1:8080`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.straydog-key)" \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

- Responses include `reasoning_content`, structured `tool_calls`, `usage` (with
  `prompt_tokens_details.cached_tokens`), and engine `timings` (see
  [timing and cache fields](docs/DESIGN.md#101-timing-and-cache-fields)).
- Sampling defaults follow the model card unless overridden by the server or request (`temperature: 0`
  is greedy). Unsupported sampling parameters are rejected with `400`, never silently ignored.
  Returning assistant `reasoning_content` in follow-up turns keeps the conversation cache warm.
- Utility endpoints: `GET /props` (`default_generation_settings.n_ctx`), `GET /slots`, and
  `GET /health` (loading progress).

---

## Dashboard

Open `http://127.0.0.1:8080/dashboard`:

- **Overview:** decode and prefill speed, the running request, what VRAM and host memory hold, and
  GPU/CPU/memory/drive telemetry (last two minutes).
- **Model:** structure, weight formats, where each layer or expert is (VRAM, host memory, drive), how
  often each expert is used, and what its decode steps wait for.
- **Requests:** the latest 120 with their time by phase, cache reuse, and speed over context length.
- **Environment**, **Log**, and a built-in chat drawer.

Hardware sensors are polled only while a dashboard tab is open. When an API key is configured, the
page prompts for it per tab. Supports English and Japanese (toggle in the top bar or open
`/dashboard?lang=ja`).

---

## Numerics

Straydog gets its speed primarily by avoiding redundant work (K/V reuse, conversation checkpoints,
row and expert caches, overlapped copies, fused kernels, and multi-GPU execution) rather than
silent quantization.

What Straydog **never** does:
- Silently re-quantize target model weights (each GGUF tensor is decoded to exact `ggml` semantics
  and accumulated in F32; the only weight-format changes are listed below).
- Skip routed experts by default (opt-in `--expert-floor` and `--expert-keep` are listed below),
  approximate attention replay, or replace the model's output head.
- Let speculative decoding diverge from greedy token-by-token decode within its tested exactness
  scope (bit-for-bit identical on fully resident Qwen3.8; see verification note below for multi-row
  floating-point accumulation-order differences on partially resident and DeepSeek runs).
- Silently convert unsupported tensor types (unsupported types return an error).

### Where Rounding Occurs and How to Turn It Off

Full KL-divergence and accuracy measurements for each row are recorded in
[docs/DESIGN.md](docs/DESIGN.md).

| Path | Default | Exact / Opt-out |
| --- | --- | --- |
| Qwen3.8 prompt GEMM (2+ rows) | FP16 operands, F32 accumulation (`--gemm fp16`) | `--gemm fp32` |
| Qwen3.8 wide prompt batches (>4096 rows on 8K+ new tokens) | Same FP16/F32 math with wider tiling | `STRAYDOG_PREFILL_WIDE=off` |
| Qwen3.8 prompt attention (RDNA4 / CUDA `sm_80+`) | FP16 tensor/matrix-core products, F32 softmax & sums | `--gemm fp32` (RDNA4) / `STRAYDOG_QSA_MMA=0` (CUDA) |
| Qwen3.8 prompt routed experts (CUDA `sm_80+`, IQ2/IQ3/IQ4/type-42) | Per-32 INT8 activations with F32 scale, INT32 dots, F32 accumulation | `STRAYDOG_PROMPT_Q8=0` |
| Qwen3.8 long-prompt DeltaNet scan (16K+ new tokens) | 16-token chunked scan, FP16 operands on the matrix cores with F32 sums (RDNA4, CUDA `sm_80+`) | `STRAYDOG_GDN_SCAN=fp32` (RDNA4: BF16-split, about F32's bits) |
| Qwen3.8 long-prompt HyperConnections (RDNA4, FP16) | Fused up-projection + finish on matrix cores | `--gemm fp32` |
| Qwen4 prompt DeltaNet scan and HyperConnections (every read) | The same chunked scan and fused finish as Qwen3.8's long prompts (RDNA4) | `STRAYDOG_GDN_SCAN=fp32` (the scan) |
| Qwen4 prompt experts on two GPUs (where VRAM holds every expert on both) | Each GPU sums its own rows' routes and shared expert in F32 (no FP16 parts exchanged) | `STRAYDOG_EXPERTS_BOTH=0` |
| Qwen4 decode/verify routed and shared experts (RDNA4, one GPU or two) | Per-32 INT8 inputs with F32 scale, exact INT32 dots over the K-quant rows | `STRAYDOG_EXPERT_Q8=0`, `STRAYDOG_MOE_DOWN_Q8=0` |
| Qwen3.8 decode/verify dense projections (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0`) | Per-32 INT8 inputs with F32 scale, exact INT32 dots | `STRAYDOG_Q8=0` |
| Qwen3.8 decode/verify experts gate+up (CUDA default) | Per-32 INT8 inputs (`STRAYDOG_EXPERT_Q8=2` on CUDA; opt-in on HIP) | `STRAYDOG_EXPERT_Q8=0` |
| Qwen3.8 K/V cache | Q8_0 (int8 per 32 values + FP16 scale), dequantized into F32 sums | `STRAYDOG_KV=f16` |
| Qwen3.8 partial residency (CPU experts) | INT8 activations on AVX-512 VBMI / AVX2 (F32 elsewhere); slot residency depends on timing | Full residency |
| DeepSeek-V4.1 prompt GEMM (≥8 rows) & decode attention/indexer | FP16 operands, F32 sums and outputs | `--gemm fp32` |
| DeepSeek-V4.1 decode/verify (`Q8_0`/`Q5_K`, `IQ2`/`IQ3_XXS` gate/up, `IQ2_S`/`IQ3_XXS`/`Q8_0` down) | Per-32 INT8 inputs, exact INT32 dots, F32 scale | `DS41_Q8=0` |
| DeepSeek-V4.1 compressed K/V, index keys, device HC weights | BF16 on device (window rows stay F32) | none |
| Inkling-2-Mini prompt products (dense, router, loop controllers, attention) | FP16 operands on the matrix cores (Q8_0 matrices expanded, F32 router and controllers cast), F32 sums | none |
| Inkling-2-Mini prompt experts | FP16 activations; NVFP4 weights exact in FP16 times their scale; F32 sums | none |
| Inkling-2-Mini decode activations | Q8_0 (int8 per 32 values + F32 scale) into exact INT32 dots with the NVFP4 experts and Q8_0 projections, F32 sums | none |
| Inkling-2-Mini K/V cache | FP16 | none |
| Muse-Glimmer prompt GEMM & attention (RDNA4 / CUDA `sm_80+`) | FP16 / W4A8 INT8 matrix-core products (Q4_K/Q8_0/F16), F32 softmax & sums | `--gemm fp32` (disables half/WMMA GEMM) |
| Muse-Glimmer decode/verify projections (`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0`) | Per-32 INT8 inputs with F32 scale, exact INT32 dots (plus RDNA4 fused WMMA on 2..=12 rows) | `--gemm fp32` (disables half/WMMA path) |
| Muse-Glimmer K/V cache | Full-attention layers in Q8_0 (144 B/head, per-32 INT8 + FP16 scale, always on); SWA ring layers in FP16 | none |
| NemoChonk prompt dense GEMM (RDNA4 / CUDA `sm_80+`) | FP16 operands, F32 accumulation (`--gemm fp16`) | `--gemm fp32` |
| NemoChonk prompt GDP chunk scan, MQA attention & grouped MXFP4 MoE (RDNA4 HIP) | FP16 WMMA with F32 deterministic accumulation | none |
| NemoChonk decode/verify projections & MXFP4 experts | Per-32 INT8 (`Q8_1`) inputs with exact INT32 / DP4A dots, F32 sums | none (Q8 decode GEMV has no switch) |
| NemoChonk K/V & Lightning Indexer cache | FP16 MQA K/V, BF16 Lightning Indexer keys | none |
| Partially resident CPU expert pruning (`--expert-floor W`) | Off (`0`, every route computed) | Opt-in (`--expert-floor` / `STRAYDOG_EXPERT_FLOOR` drops CPU-routed experts below router weight `W`; `0` or unset restores exact routing) |
| DeepSeek-V4.1-Flash-1214 expert pruning (`--expert-keep N`) | Off (`all` / `384`, exact routing) | Opt-in (`--expert-keep 320` keeps 320 experts a layer resident and lowers the other 64's router bias by 0.5, `STRAYDOG_EXPERT_KEEP_PENALTY=hard` excludes them; `--expert-keep all` or unset restores exact routing) |
| Speculative drafters (Qwen MTP Q2_0, DFlash2 Q8_0 / Q4_K_M, DSpark expert cap, NemoChonk MTP + Q4_0 SoA shadow draft head) | Proposals only — affects acceptance rate, never target weights | Run without `-md` / `--draft-max 0` / `DS41_DSPARK=0` / `DS41_DSPARK_RESIDENT=all` |

Numerical verification: full-residency Qwen3.8 GPU tests (`model_gpu`) pin greedy tokens, logits,
and final hidden states bit-for-bit per placement; partially resident Qwen3.8 (`drafts_gpu`) and
DeepSeek-V4.1 served tests (`deepseek41_dspark_served`) verify first-24-token draft/no-draft parity
(multi-row verification accumulates in a different order than single-row decode and can diverge on
close ties); deliberate precision changes are validated by KL divergence and top-1 agreement against
F32 (and `examples/ds41_quality` / `examples/ds41_reference` for DeepSeek-V4.1).

---

## Build

The build produces `target/release/straydog` (or `straydog.exe` on Windows).

### Linux — AMD GPUs (ROCm 10, RDNA4 by default)

Requires ROCm (`libamdhip64`, `libhipblas`) and `bubblewrap`.

```bash
ROCM_PATH=/opt/rocm/core-10.0 cargo build --release --features hip
# Other AMD architectures: STRAYDOG_GPU_ARCHITECTURES="gfx1100;gfx1201"
```

### Linux — NVIDIA GPUs (CUDA 13, verified under WSL2)

Requires the NVIDIA driver, CUDA 13 Toolkit (`libcublas.so.13`, `libcublasLt.so.13`), CMake,
make/Ninja, and `bubblewrap` (see [gpu/README.md](gpu/README.md) for WSL2 notes).

```bash
CUDA_PATH=/usr/local/cuda-13.3 PATH=/usr/local/cuda-13.3/bin:$PATH cargo build --release --features cuda
# Other architectures (default: 75-real;86-real;89-real;120): STRAYDOG_GPU_ARCHITECTURES=89-real
```

### Windows — NVIDIA GPUs (CUDA 13)

Build from an **x64 Native Tools Command Prompt** with Ninja and the CUDA 13 Toolkit installed. At
runtime `cublas64_13.dll` must be next to `straydog.exe` or on `PATH`.

```bat
cargo build --release --features cuda
rem Other architectures (default: 75-real;86-real;89-real;120): set STRAYDOG_GPU_ARCHITECTURES=89-real
```

Prebuilt Linux release binaries are built on Ubuntu 24.04 (glibc 2.39+); build from source on older
distributions.

---

## Development

```bash
# Workspace unit tests (ROCm example; use --features straydog/cuda,straydog-provision/cuda on CUDA)
ROCM_PATH=/opt/rocm/core-10.0 cargo test --workspace --features straydog/hip,straydog-provision/hip

# GPU tests (run one at a time)
STRAYDOG_MODEL=DIR STRAYDOG_DRAFTER=DIR cargo test -p straydog-engine --features hip --test model_gpu
STRAYDOG_MODEL=DIR cargo test -p straydog --features hip --test runtime_gpu
cargo test -p straydog-engine --features hip --test gemm_gpu
cargo test -p straydog-engine --features cuda --test dflash2_gpu

# DeepSeek-V4.1 end-to-end tests (with and without DSpark)
STRAYDOG_DS41=DIR STRAYDOG_DS41_QUANT=IQ2_XXS cargo test -p straydog-engine --features hip --test deepseek41_served
STRAYDOG_DS41=DIR STRAYDOG_DS41_QUANT=IQ2_XXS cargo test -p straydog-engine --features hip --test deepseek41_dspark_served

# A/B benchmark against a baseline executable
cargo run --release --features hip --example ab -- --baseline BIN --model DIR --drafter DIR --output ab.json

# Simulated dashboard (no GPU or model required): http://127.0.0.1:18090/dashboard
cargo run --release --features hip --example dashboard
```

---

## Acknowledgements

Parts of Straydog were written with the implementations of these open-source projects as the reference:
[ggml](https://github.com/ggml-org/ggml) and [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT),
[Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache-2.0) and
[vLLM](https://github.com/vllm-project/vllm) (Apache-2.0).

## License

MIT. Third-party code, data, and licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights are included in this repository;
each bundle is downloaded from its publisher under that publisher's license.
