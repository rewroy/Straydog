# Straydog — design

Straydog is a local inference engine and a server with an OpenAI-compatible API, shipped as one
executable per GPU backend (HIP on Linux, CUDA on Windows and on Linux). It serves pinned GGUF
bundles of six models across five architectures, and other GGUFs of their architectures as they are (§2):

- **DeepSeek-V4.1-Flash** (748B total, 16B active), the main one;
- **Qwen3.8-Flash-Next**, with its MTP or DFlash2 drafter, also the model for a small GPU (5-6 GB
  of VRAM) and 32 GB of RAM;
- **Qwen4-35B-A3B**, the same architecture at smaller sizes, its MTP layer in its own GGUF (§8.2);
- **Inkling-2-Mini** (retired in `setup`), whole in VRAM on one GPU, tensor-parallel halves on two, or partial residency with CPU experts (§13);
- **Muse-Glimmer-1.5-30B**, dense 52-layer multimodal model with a DFlash2 block-diffusion drafter (§14);
- **NemoChonk-Nano-95B-A7B-Preview**, hybrid Gated DeltaProduct + sparse MQA + latent MoE model with optional companion MTP drafter (§7a).

This document describes what the code does now. It does not keep the project's history; git
does. The roundings are listed in the README's Numerics, which this document does not repeat.

Updated: 2026-12-23. These models run on Linux with ROCm (two R9700). Qwen3.8, Qwen4-35B-A3B,
Inkling-2-Mini and `straydog setup` have run on Windows with CUDA (RTX 4060, RTX 5070 Ti). Linux
with CUDA has run under WSL2, isolated by bubblewrap, and not yet on native Linux.

## 1. Goals

- **One long-lived server keeps the model loaded.** Clients start, update and restart without
  reloading it.
- **Any OpenAI-compatible client works.** Nothing in the server is specific to one client.
- **One executable.** It holds the server, the engine, the isolated worker and provisioning. The
  only outside pieces are the GPU vendor's runtime and driver.
- **Native code on every per-token and per-pass host step.**
- **Speed judged where users feel it:** the wait before the first token, prefill, and decode in
  real conversations (long agent sessions with tools), reported in tokens/s.

## 2. Contracts

- **No client logic.** Straydog serves the OpenAI-compatible API and nothing shaped for one
  client. The conversation cache, the reasoning replay and the tool-call split are not client
  logic: they follow from the official chat template and the OpenAI message format.
  Client integrations, client-shaped benchmarks and a client's secrets belong to the client.
- **Exactness.**
  - Weights are decoded exactly as ggml defines each GGUF type, and products accumulate in F32.
  - Every routed expert a token selects is computed by default (opt-in `--expert-floor` and
    `--expert-keep` are listed in the README's Numerics).
  - Every rounding that buys speed is named in the README's Numerics, with its switch where it
    has one.
  - Speculative verification is tested bit-for-bit identical to token-by-token decode on fully
    resident Qwen3.8 (`tests/model_gpu.rs`). On partially resident Qwen3.8 (`tests/drafts_gpu.rs`)
    and DeepSeek-V4.1 (`tests/deepseek41_dspark_served.rs`), tests require parity over the first
    24 tokens because multi-row verification accumulates in a different order than single-row
    decode and can diverge on near-ties.
  - An unsupported tensor type is an error, never a silent conversion.
- **Isolation.**
  - The engine runs in a worker process without network access: bubblewrap on Linux, an
    AppContainer of its own on Windows. The worker is the same executable.
  - Every model and drafter file a release lists is pinned by size, SHA-256 and fs-verity digest (GGUFs of a supported architecture
    that no release lists start as a bundle of their own, `local`, read as they are: `bundle::register_local`). The pins are
    compiled into the executable, and every file is authenticated whole when it is downloaded. A start that reads a
    file through and checks it keeps a mark beside its tree (its size, times and file id); a later start reads what it
    places without hashing it again only while the file is as marked. The server reads the marks and passes them to the
    worker (`--file-mark`): on Windows the worker's AppContainer could not read a mark written after its grants. A worker
    started again after it failed is given the marks as they are then, its first one's among them.
  - Bytes read from the drive after loading (table rows, experts outside RAM, banks left to the
    page cache) are checked block by block against the file's Merkle tree before use.
  - The trees live in the data directory (`.straydog` in the model's by default). Only the
    server writes them, never the worker, and they are checked against the compiled-in digests
    whenever they are opened.
  - The drive is read-only to the engine: no swap, weight or K/V files.
    - The worker never writes.
    - On Windows and Linux the runtime writes two things derived from conversations: the state of
      the system block (its tools included), sealed for the user (DPAPI on Windows, the kernel
      keyring on Linux, and AES-256-GCM), at most once per run and two per bundle (section 6.4);
      and, only when the person turns on `keep_conversation`, the state of the conversation held
      last, sealed the same way, once, at a stop on purpose, up to four files a bundle (section 6.5).
  - Straydog's own secret, its API key, never reaches the worker.
- **Measurement.**
  - A performance change is judged by alternating A/B runs (base, new, new, base) on the same
    machine, under a GPU lock, from the same warm state.
  - A change that alters the generated text is judged on its p10 as well as its median.
  - A numerical change is compared with an F32 run (for DeepSeek-V4.1 also with llama.cpp's
    logits) by KL divergence and top-1 agreement.

## 3. Processes and source layout

```
straydog ──HTTP──▶ clients
   │  runtime: one worker, a bounded queue (64), cancellation
   │  stdio, JSON lines (one frame per event; ~8 µs per token)
   ▼
straydog worker   (same executable, isolated; never opens a socket)
   tokenizer, template, weights, placement, generation loop
   │  C ABI (sd_*)
   ▼
GPU library (C++ / HIP / CUDA, linked statically)
```

The server never loads the model, and a worker failure never takes the server down. The worker
sees only what isolation exposes:
- the executable and the GPU runtime;
- the pinned model and drafter files;
- the GPU device nodes;
- a list of environment variables: the system's and the GPU runtime's, and the engine's switches, one list for bubblewrap and
  the AppContainer (`straydog_isolation::ENGINE_VARIABLES`): the configuration's (`STRAYDOG_ENGRAM`, `STRAYDOG_EXPERT_FLOOR`, the
  `DS41_*` controls named below), the runtime's memory and placement controls, and the engine's development switches. A test
  checks that every variable the engine's code reads is on it, or is a test's own.

```
crates/
  straydog/            the executable: CLI, config, setup, server, runtime, dashboard
  straydog-engine/     tokenizer, template, GGUF, weights, formats, ops, architectures,
                       expert store, row tables, sampling, constraints, worker
  straydog-gpu/        bindings to the C ABI; build.rs compiles gpu/ with CMake (HIP or CUDA)
  straydog-gguf/       GGUF structure checks
  straydog-api/        the OpenAI-compatible API over an Engine trait
  straydog-isolation/  bubblewrap and AppContainer containment of the worker
  straydog-provision/  fetch, verify, bundles and their pins, the MTP drafter build
gpu/                   C++/HIP/CUDA kernels; straydog_gpu.h is the C ABI
bench/                 the A/B harness's cases (examples/ab.rs)
```

## 4. The engine

One engine serves every model. The GGUF's `general.architecture` selects the architecture, and
dimensions, layer kinds, routers, attention and table parameters come from the file's metadata.
The engine is built in layers:

1. **Runtime.** Devices, streams, links between GPUs, page-locked arenas, recorded graphs, the
   storage reader, digests. There is no architecture in it.
2. **Formats.** Every GGUF block type has a decoder plus GEMV and GEMM kernels on the GPU (and
   on the CPU where a model computes experts there), each tested against the format's
   definition. Architectures never branch on formats.
3. **Ops.** Building blocks that take their parameters from metadata:
   - norms, rotary embeddings (with YaRN), linear layers, SwiGLU (with clamping);
   - MoE routers (softmax, sigmoid, square-root softplus; bias, normalization, scale), and
     expert execution over the expert store;
   - attention kinds: grouped-query, latent, sliding-window, sparse with an indexer, compressed;
   - recurrent kinds: Gated DeltaNet with its convolution;
   - hyper-connections (n streams, Sinkhorn);
   - embedding tables: token embeddings, and per-layer n-gram tables gathered by row;
   - output heads.
4. **Architectures** (`arch/deepseek41`, `arch/inkling2`, `arch/nemochonk`, `arch/muse_glimmer`, and
   the `qwen4exp` engine of Qwen3.8 and Qwen4). An architecture
   reads its hyperparameters and tensor names, gives every tensor a role (dense per layer,
   routed experts, a gathered table, the head, a drafter) and composes its layers from the ops.
   `arch/served.rs` holds what every served model shares: continuing the held sequence,
   checkpoints, sampling, metrics, the warm-up of expert stores.
   Cross-architecture runtime helpers live in neutral modules: `lora.rs` (GGUF LoRA adapter
   parsing shared by `head_lora.rs` and `arch/muse_glimmer/lora.rs`), `arch/graph_cache.rs`
   (symmetric LRU `E2GraphCache<K>` with warmup gating, persistent per-key `disabled` set, and
   bit-disjoint backend namespaces), `dflash2::selector_pool()` (shared resident rayon pool for
   parallel host-side `CandidateSelector` scoring), `paged_kv_pool.rs` (thin shared physical page
   ledger `PhysicalPagePool` and DMA coalescer `PhysicalRun`, keeping Qwen's Host-Park overcommit
   policy in `paged_kv.rs` and Muse-Glimmer's strict unique-page policy in
   `arch/muse_glimmer/paged_kv.rs` strictly separate, with sticky `slot_table_dirty`,
   host-blocking `Backend::stream_synchronize()`, and fail-closed CoW-rollback eviction
   invalidation), and `gpu/peer_common.hpp::cooperative_allreduce_max_blocks` (shared multi-GPU
   cooperative AllReduce grid sizing).
5. **Placement.** Roles go to tiers by their sizes and access patterns: VRAM per device,
   page-locked host memory, the drive (§5). The architecture never chooses between splitting
   by layers and splitting every layer across the GPUs; placement does.
6. **Serving.** The tokenizer (from `tokenizer.json` or the GGUF's metadata), the chat template,
   the family's reasoning and tool-call parsers, its drafter, sampling and constrained
   decoding (§6).

### 4.1 Loading

- **Reading and authenticating.**
  - Each pinned file is authenticated in 256 MiB chunks against digests compiled in beside its
    SHA-256.
  - Opening verifies each file's first chunk and parses the GGUF header from it. Placement runs
    on the header alone.
  - Then every core reads chunks into page-locked memory, hashes them there, and copies a chunk
    whose digest matched to the GPU allocations and the host copies. The bytes hashed are the
    bytes used.
  - A cached chunk is read from the page cache. When the files fit in three quarters of host
    memory, an uncached one is read through the page cache, so a restart finds it; otherwise it
    is read around it (direct reads).
  - On Windows the I/O manager runs the reads issued on a synchronous handle one at a time, however many
    threads issue them. The handles that threads read through at once (the direct ones, and a
    second one per file for the page cache) are opened for overlapped I/O, and each read waits for
    itself alone.
- **A model read on demand** (DeepSeek-V4.1) opens its shards against their verity
  trees. The routed experts are not read whole at the start: the expert store fills from the
  files as tokens route to them, and the drive blocks they come from are checked against the
  trees.
- **Startup times.** DeepSeek-V4.1's server is ready in 14 s with its dense weights in the page
  cache. Qwen3.8's IQ3_S with its drafter takes 22-23 s from a cold start and 13-14 s cached.
- **Behind "ready"** (Qwen3.8, the worker `behind.rs`). The app starts the engine when it opens and its person then types for a while, so
  two steps of a partially resident start come after ready and give way to a request. The ready frame's `plans` and `warm` are what they cost
  before it; the log says what came after.
  - **The GPU code's warm-up** (two greedy runs of a made-up prompt, 10.6 s on a machine with nothing locked and cold banks) holds the engine for
    its passes. A request, or any command that takes the engine, ends it at the next pass boundary: the model is reset as at its end and
    the request's first pass loads what it needs, as after any reset. The longest it can keep a request waiting is its longest pass: the
    first, which loads the GPU code and streams the banks cold, took 5.8 s here. A warm start asked for meanwhile begins, and the locking below is
    planned, under the lock the warm-up holds as it ends, so that no request has the engine first. One line: done or cut short, its seconds, and
    seconds after ready.
  - **The banks' page locks.** The start plans which whole layers to lock (from the last, within the lock budget) at the point it always did, before
    the expert slots are placed, so what it leaves of the commit for the locks is out of what the slots' VRAM takes; it locks none.
    After the warm-up a thread locks the planned layers one at a time (25.9 GiB of 40 layers took 7.5 s of an 18 s start on an RTX 4060 PC,
    nearly all of it reading the banks from the drive), the layers whose experts the host ran most routes of in the warm-up state first, else
    from the last layer. A layer's turn holds nothing of the engine: it page-locks the three banks, then checks them against the file's tree
    (a locked page cannot change under the check; an unlocked bank's pages may be read from the drive again after the load verified them), and
    a layer that cannot be locked ends the locking where it is, its reason in the log, the layers before it kept. Only then does it take the
    engine's lock, for the moment it takes to register the layers it has locked with the device and map their banks for the GPU's assist (the
    one way the GPU reads a bank in place). A request never waits for a layer's turn, and a turn is not begun while a request has the engine: the
    reads, the hashing and the registration take the cores and the memory bandwidth that a generating request's CPU experts need (on the Linux
    machine, 17.6 s of locking while a request generated took it from 47.6 to 29.8 tok/s, its CPU from 9.7 to 17.9 ms a token). So before each
    turn the thread looks every 5 ms for a request that has the engine, and waits while there is one, for 20 s at the most since its last layer;
    after that it takes the turn as it did before it waited at all. The gap between the requests of an agent (a tool runs) holds a turn, so the wait
    is for the engine to be free, not idle (a locking that waited for the engine to be idle never finished under requests that follow one another).
    A turn that has begun is not stopped. The thread and the threads that check the banks work at a lower priority (Windows: the thread's
    background mode, for the turn only; Linux: nice 19 and the idle I/O class, kept), and the check uses at most a quarter of the cores (one at
    least) where the load's check uses all. The layers locked while a request had the engine are registered together at the first moment the
    engine is free after a turn, or when the last is locked, which waits for a request that has it. A layer
    whose bytes do not match the tree is unlocked, never registered, and every later request fails with the error. The assist and its
    tuner turn on with the first layer, take each one as it comes (the layers' captured graphs are dropped and made again), and time their levels
    anew with each. The working set's limit comes when the locking ends, as it did after the locks. One line: layers, GiB, seconds, seconds
    after ready, whether a request ran meanwhile, how long the turns waited for requests in all and whether the 20 s guard fired, and why it
    stopped if it did.
  - **Copies where the GPU cannot lock the mapping.** A GPU that cannot register host memory read-only (CUDA's
    `cudaDevAttrHostRegisterReadOnlySupported` 0: two RTX 3090s on Windows 10, whose every layer's lock failed, so that none of 48 was ever locked and
    the slots and the prompt read pageable memory) cannot page-lock the model's read-only mapping in place. The start asks each GPU, or takes
    `STRAYDOG_HOST_REGISTER_READ_ONLY=0` as the answer (a test of this on any machine), says in one line which and why, and from then on every plan is
    in the copy mode (`LockMode::Copy`), the mapping never offered to the runtime again. A layer's turn then allocates ONE page-locked copy of each of
    its banks (`hipHostMalloc`, portable and mapped, so every device reads the one copy), copies the bank's bytes from the mapping into it, and
    checks THE COPY against the file's tree, over the whole blocks around the bank at its file offset (`verity::verify_copy_at`): a page-locked copy
    cannot change after the check, so the bytes the GPU and the CPU's experts read are the bytes that were checked, which keeps the rule of section 2.
    A copy that does not match is freed and ends the locking, and the model's service, as a bank that does not match does. Under the engine's lock the
    plans' host pointers are moved to the copies (`sd_hybrid_repoint`; the one place a bank's bytes are read from: the slots' copies, the prompt's
    streaming, the CPU experts' gather and routes, the assist's mapping, which then maps the copy), and the layer counts as locked, in the budget,
    the assist and the give-back. No read-ahead hint is made for a layer held as copies. A give-back moves the plans back to the mapping first, which waits for the
    device's copy thread and streams and for the CPU's workers, and only then lets the copy go. What makes that safe is the engine's lock (every CPU
    read of a bank is a synchronous call made under it, so none runs during a give-back) and the device's waits, `bank_readers` among them, which is an
    error if it does not drain. The model's end does not point the plans back: `Model` has no `Drop`, and its fields drop in their order, the devices
    (which drain their copy thread and destroy their plans) and the CPU engine before the copies, which is why the copies are declared after them. A
    failed give-back keeps the copy; a take-over that failed frees it at once if every device is back on the mapping, and keeps it until the model
    ends if some device could not be put back. The assist maps a copy by the start of its allocation (`host_base`), since a bank begins inside the
    whole blocks that the copy holds and the runtime maps an allocation by its start; a copy it cannot map is a locked layer that assists nothing, and
    the log says so (`WARN Straydog host banks: layer N's page-locked copy could not be mapped`). A turn refused with nothing locked is kept by the
    model (`Refusal`) until the memory available has grown by a layer's banks since, so that no plan of the remaining layers is made after each
    request to fail at its first layer again.
  - **The read-ahead of the banks to lock.** A layer's turn reads its banks itself, so a request that comes before the locking is done finds the
    layers not locked yet out of memory when the page cache is cold, and reads them by faulting, one fault after another (Linux, 125 GB, UD-IQ1_S: the
    first request at 28 to 31 tok/s with 218,547 page faults, against 49.4 after the locking; Windows, 62 GiB with the cache emptied by a 46 GiB read: 33.2
    and 38.6 tok/s, the CPU at 18.5 and 15.4 ms a token). So a thread of its own, started when the plan is made, asks the system for the pages of the planned
    banks in the order the layers are locked (`BankLocks::read_ahead`, `behind::read_ahead_behind`): pieces of at most 256 MiB of one bank, each by
    `host::prefetch` (`PrefetchVirtualMemory`, `MADV_WILLNEED`), so that it can be followed and stopped between them. `PrefetchVirtualMemory` returns when the
    pages are in; `madvise` returns once the reads are queued, so there (Linux) no more than two pieces are in flight: before a piece is asked for, the one
    two back is waited for to be in the page cache (by `mincore`, for 5 s at the most), which keeps a request's own reads from queuing behind gigabytes
    of ours and a stop from coming late. It reads the plan's bytes and no more,
    leaves out the pieces of layers the locking has done and those whose pages are all resident (Linux: the page cache, by `mincore`; Windows: the
    working set, a lower bound, since a page in the standby list is not visible), and works below a request: the thread's background mode (Windows: CPU
    and I/O priority; Linux: nice 19 and the idle I/O class). On Windows it keeps its memory priority at 5 (`Lowered::begin_reading`), because background
    mode lowers that to 1 as well, and a page that is read in waits in the standby list at the priority of the thread that read it: at 1 it is the first
    the system takes back for the next page, the prefetch's own included (12 GiB prefetched in background mode with the standby list full left none
    of it in memory, 13 GiB read again by the first touch in 28 s; at memory priority 5 the touch took 2.9 s and read 412 pages; the prefetch ran at 2.4
    GiB/s in background mode against 5.4 normally, on an idle drive). It ends when the plan is done, when the locking is over, when the engine has
    ended, when less than the memory the plan keeps free (`host::left_free`) is available, or when the system refuses; one line says the bytes asked for,
    the seconds, how far ahead of the locking it stood at the end and at the most, and why it stopped if it did. On the Windows machine, the first request
    after the cache was emptied ran at 46.9 and 43.6 tok/s (CPU 10.6 and 11.9 ms) against 33.2 and 38.6, and the locking was done 60 s after ready
    against 71 to 87 s; with the cache warm, 46.0 against 44.1 tok/s, and the read-ahead of 11 GiB took 1.5 s.
- **Warm-up.** Every two minutes after requests, and at shutdown (also when no request came but
  the worker was handed a state to warm up with), the runtime asks the worker
  which experts its stores hold, least recently used first, and keeps the list in the data
  directory (`<data-dir>/warm/<quant>-<key>.json`). The key hashes the pinned shards and the
  placement. The runtime writes this file; the worker has no write access.
  - **The state never loses what the old state listed.** A run that ends before its warm-up has
    read everything (a request came, or it was stopped) saves the experts still pending, older
    than anything its stores hold, besides what they hold; only what its own requests evicted
    leaves the list. (Saving only what the stores held shrank the file with every short run:
    1914 of 6067 VRAM slots and 373 host slots, against 5291 and 4315 after a long run.)
  - **`counts`.** The state also keeps how many decode and verify passes used each expert
    (`[layer, expert, passes]`). A prefill's streamed layers are not counted: they take nearly every
    expert whatever the prompt. A run adds its own passes to the counts it was given, and ages the given
    ones by what it adds: not at all when it served nothing, hardly for a restart's one reply, by half
    when it added as many passes as they hold (so a long run's weight is half that of the runs before
    it and a restart does not erase the history). A state without `counts` (earlier versions) loads
    as one with none.
- **Start with the same model and placement:** once ready, the worker reads those experts back
  while no request runs, a few reads at a time, behind any pass's own reads.
  - **Most recently used first, in their old places.** A start cut short has the experts likeliest to
    be needed. Each read lands in the LRU place it had in the old state (the stores take a rank for
    each expert before its read, `DeviceExperts::rank_warm`), so reading in the other order leaves
    the old order. They are older than anything a request touches.
  - **The fill.** Once the listed experts have landed, the free slots are offered the rest of the
    model's experts, the ones most used first (`counts`; none counted: by expert, then layer, so
    that each layer gets as many). The likeliest go to the free VRAM slots (beyond each size class's
    reserve and the room a prefill's first waves take), the next to the host tier (beyond a reserve
    of its slots). It never evicts and ends when the stores are full, and the fill's experts are
    older than the old state's in the LRU order. `Warm` (`arch/warm.rs`) drives all of it; between
    requests the worker makes room (and copies checkpoints) before it takes a warm-up step.
- **A partially resident model** (Qwen3.8's expert slots in VRAM, the rest of its routed experts
  computed by the CPU from the mapped banks) keeps route counts instead, in the same directory and
  saved at the same moments (`<model>-<provider>-<quant>-<key>.json`: the key hashes the pinned
  shards, with a domain of its own, so that Unsloth's UD-IQ1_M of the two models never meets). The
  first request after a start is its slowest: the VRAM slots hold what the start-up's own passes
  left, and the banks' pages are not in memory.
  - **`counts`** (`routes.rs`) are `[layer, expert, GPU routes, host routes]` for each of the 48
    layers and the drafter's, by where the route went: to an expert in a slot, or to one the CPU
    computed (or the GPU read over the bus). Decode and verification rows are counted, once in a
    layer's native plan (`hybrid_host_experts`: a counter array, nothing allocated per token); a
    prompt's are not, as it streams nearly every expert. The earlier counts age by the rule of the
    expert stores' (`arch::warm::kept_share`).
  - **A start with a state of its bundle** (kind, format and geometry are checked; any other is
    refused and the start is as it was) sets the slots' scores from the counts at once, then does
    the rest in the background, after ready, with no request waiting for more than a step.
    - The scores a layer's experts are ranked by (the moving average of its routes) are set to what
      it comes to at the counted rate (`sd_hybrid_seed`), so a request's own rebalance already ranks
      with them, over the start-up's leftovers; a prompt of a few dozen tokens then moves little.
    - The OS is asked for the bank pages of the likeliest experts of layers that are not
      page-locked, up to the physical memory available less `host::left_free`, in requests of
      512 MiB with each request's ranges joined and in address order (`host::prefetch`:
      `PrefetchVirtualMemory` on Windows, `madvise(WILLNEED)` in 128 KiB steps on Linux). It begins
      at the likeliest expert, the slots' too: a slot is copied from its bank's pages, and a
      prompt streams every expert the slots do not hold yet. Nothing is locked and no commit is
      taken: the pages wait in memory (Windows' standby list, outside the working set) for a soft
      fault, which the page-fault count of a request still counts.
    - The slots fill, 64 swaps a step under the engine's lock with a pause between, by the same
      rebalance a request's own uses, until they hold what the scores want. A request that begins
      ends it: its routes and its own rebalance take the slots from there.
    - One line in the log: slots filled, MB asked of the OS, seconds.
  - **What it gains** (Qwen3.8 UD-IQ1_M on an RTX 5070 Ti with 61.6 GiB, no bank page-locked as the
    commit left allowed none, the OS's file cache pushed out before each start, a state from an
    earlier run of the same three questions, one run each): the first reply asked 12 s after ready
    took its first token in 2.8 s against 4.0, prefilled 36.9 tok/s against 26.1 and decoded 38.5
    against 34.8; the warm start took 1.8 s (3339 slots, 2762 swapped in; 12.2 GB asked of the OS).
    Asked within a second of ready, the first reply gains little (34.6 tok/s against 32.1-34.8, the
    first token at 4.06 s as without): its prompt streams 8,400 experts, about 11 GB, from the drive
    at the drive's speed, the same pages the hints read. A request's page-fault count does not
    fall with the hints: a page the OS read ahead is a soft fault at its first touch, and the
    count has those too.

### 4.2 Row tables

Some embedding tables are read only a few rows per token, at random:
- Qwen3.8's PLE table: 28.8 GB of 90-byte rows, 16 per token;
- DeepSeek-V4.1's Engram tables: 110.6 GB in the GSQ-RCO bundles.

These tables are never resident. Their rows are read from the authenticated file into a row
cache of the engine's own (`rows.rs`, `--row-cache`). It is 256 MiB, except for Qwen3.8's PLE
table: that one takes every row of the table (36.5 GB with the cache's index) while half of the
host memory left beside Straydog's sequence state holds them, else that half, and never less
than 256 MiB. The other half stays to the page cache, parked sequences, checkpoints and the
rest of the machine. The cache fills as rows are used, so memory is taken only for the rows a
conversation has met.

- **Why rows rather than pages.** A 4 KiB page holds dozens of rows, and one of them is wanted.
  Meanwhile, 70-98% of row uses in agent sessions and chats repeat an earlier row. So 64-256 MB
  of rows hit as often as gigabytes of page cache would.
- **How a pass reads.**
  - A pass's missing rows are deduplicated and read together on 128 threads, as whole aligned
    4 KiB blocks.
  - Reads go around the page cache (O_DIRECT) where the platform allows. Blocks the page cache
    already holds are read through it.
  - Reads start as soon as the tokens are known: the next prompt batch's while the current one
    runs, a sampled token's and its drafts' before the pass that uses them. Decode waits only for
    rows still on their way, at the layer that gathers them.
- **Windows.** Unbuffered reads of a file that has a data section (it is mapped, or has pages in
  the system cache) are each preceded by a flush of their range that NTFS runs one at a time on
  the file: 128 threads read 4 KiB blocks at the rate of one, 11K a second where the drive does
  650K, and a 2K-token prompt waited 1 to 1.8 s for its PLE rows. The table's file holds that
  table alone, so `Weights::cache_rows` lets go of it before the table reads: it drops the
  mapping and the handle, opens the file for unbuffered reads alone (which, with nothing else
  open on it, makes NTFS drop its cached pages), and opens it again. The CPU engine keeps no
  handle on it. The same wait is 30 to 60 ms. A row table must not map its file or read it through
  the cache while it runs.
- **Verification.** Each block is checked against the shard's fs-verity tree between its read
  and its use. A block that fails fails its read; a later use reads it again.
- **Memory pressure.** DeepSeek-V4.1 decode waits 0.1-0.4 ms a token on Engram rows. If the
  page cache loses the tables' blocks to other work on the machine, that wait rises to ~3 ms a
  token: on a 125 GB host with a 102 GiB pinned expert tier, a large build beside the server
  does it.

## 5. Placement and the expert store

There is no `-ngl`. Placement measures what fits, in this order:

1. **Full residency.** Every weight in VRAM, the K/V too (Qwen3.8: at the prefill batch derived, 4096 from 48 GiB of
   budgets, or given; it is not narrowed to keep the K/V in VRAM: on two R9700s the K/V in host memory at 4096 read a
   95K prompt 12% faster than the K/V in VRAM at 2048 and decoded after it as fast).
2. **Host K/V,** then a smaller prefill batch (Qwen3.8), with the MTP drafter, then without.
   The first choice that fits is taken; when it is not the first, the placement notes what the first
   would have needed, and with partial residency what full residency would (`resident_placement`),
   and the ready line says so: a few hundred MB decide the batch and the K/V's place.
3. **Partial residency.** Dense weights and sequence state in VRAM; routed experts in an expert
   store of VRAM slots over a page-locked host tier over the files.

Inkling-2-Mini runs whole in VRAM where it fits, its context what the budgets leave, or switches to
partial residency on one GPU with remaining routed experts computed on the CPU (§13).

Each GPU's budget is its free memory less a safety margin (`--vram auto`), or what `--vram` gives:
on Linux the margin is max(512 MiB, 3%); on Windows it is roughly one eighth of total VRAM plus
256 MiB clamped to 512 MiB–2 GiB, with a 3% floor (`worker.rs::margin_on`). Two GPUs of similar
budgets split every layer between them (§7.1, §8); GPUs whose
budgets differ by more than a tenth split by layers, each taking layers in proportion to its
budget.

The expert store (`experts/mod.rs`) has three tiers:

- **VRAM slots per device.** Slots are grouped by size class (a model's layers may use several
  expert types). The VRAM left after everything else is counted in units of the largest
  expert's share, and each class gets its layers' share of the bytes. Each class replaces its
  slot of the lowest LRFU score (below).
  - VRAM idle between passes holds slots too: the prefill rows' arena, each kv source's
    compressed rows and index keys past what the sequence has reached, and the batch buffers
    (the index scores, the queries, the attended rows, Engram's values) past the rows a pass fills
    and, for the scores, the groups its positions reach: 357 MiB a device at 262144 tokens, nearly
    all of it for a short pass. A pass takes back what it reaches (its experts go to the host tier).
  - Once the server's first passes have run, each device lends its store, for good, the VRAM its
    card still has free beyond 768 MiB (within its budget). The placement's `RESERVE` and the
    budget's margin are for the runtime's own memory and other programs, and what they leave is
    not used otherwise. The 768 MiB is the least automatic margin (512 MiB), the 204 MiB the
    driver counts used that the runtime's free does not show, and 46 MiB for what a session's
    first use of every feature took after the first passes (a 144K-token prompt, an image, a
    JSON schema, a required tool call, thinking, sampling).
  - Each class tracks its active slot count (permanent plus currently lent slots) for LRFU
    halving intervals, single-wave pass limits (`pass_limit`), and between-request room
    preparation (`make_room_for_pass`, which counts host-backed copies toward writeback-free
    room and caps pre-eviction at an eighth of active slots so small classes stay warm).
- **A page-locked host tier.** By default it gets what Straydog's other host memory leaves of 85%
  of host memory (as the server measures it, cgroup limits included).
  - The other host memory is the row cache, 2 GiB for the rest, and the checkpoints.
  - For DeepSeek-V4.1 the host tier takes what VRAM evicts, and keeps its copy of an expert it
    hands to VRAM while it has room, so an expert leaving VRAM then costs no write-back (beside a
    pass's miss uploads those write-backs took 2.8 of a 3-row pass's 30 ms). When it needs room it
    gives up first the copies VRAM also holds, so it still holds everything it alone held.
- **The files.** Read as whole aligned 4 KiB blocks around the page cache, each block verified
  (§2).

Copies run on each device's upload and download streams beside compute
(`straydog-engine/src/transfer.rs`). The compute stream waits only for the copies of the experts
it uses next.

Replacement was measured on traced real sessions, with an exact simulator of the store (DeepSeek
IQ2_XXS with DSpark, 2026-10-28):
- Against LRU, these policies change misses by: LFU with decay −9% (worse after a change of
  topic), SLRU −8%, ARC −2%, a TinyLFU admission filter +18%. Belady's optimum, which needs the
  future, is −45 to −55%.
- Predicting the next layer's experts (`DS41_PREDICT`, off) reaches 30% of the misses only by
  uploading 4-5 times the experts actually missed.
- Computing misses on the CPU did not pay either.
- A newly filled expert goes in a tenth of a class's slots from the cold end of the LRU order and
  is promoted by a later pass's use (probation 100 thousandths): on a served
  trace of UD-IQ1_M (two R9700, `--vram 30`, 3.2 M accesses, 2026-11-15) 13% fewer misses than LRU,
  a decode pass 36.96 to 35.61 ms; Belady's optimum there is 58.8% fewer.
- The router's ranking below its choices does not foretell the next pass well enough to keep those
  experts: of a row's experts ranked 7th-10th, 9.0% are acquired at that layer in the next pass,
  against 28.8% of those it chose (0.98% of any other). Moving them up the order costs 2.6-13% more
  misses; moving them to the warm end of the probation alone saves 1.6% (served trace with the
  scores, 2026-11-16).
- So capacity is the lever: 10% more slots cut misses by 16%.
- Each class orders its slots by an LRFU score: every pass that uses an expert adds one to its
  score, and scores halve every twice the class's slots of uses (half-life 2 in those units). A
  streaming prefill's uses add nothing: it takes nearly every expert of a layer, which made all
  scores alike. The store logs every 2^20 uses of decode and verify passes what VRAM missed beside
  an LRU of the same slots and uses, ARC, LRU-2, LRFU at several half-lives and the optimum, by
  class (`reuse.rs`). Served on two R9700s (UD-IQ2_XXS, agent turns of Dogmind to 120K tokens,
  2026-11-20): the probation store missed 1.2% fewer than that LRU, LRFU at 2 with no probation
  4.7% fewer (10.60% against 11.12% of uses); the optimum, 5.2%.

## 6. Generation

### 6.1 The held sequence and checkpoints

The engine holds one sequence.

- A prompt that extends it continues it. The response reports the reused tokens as
  `cached_tokens`.
- Reasoning sent back in assistant messages is part of the prompt the official template
  renders, so a client that returns it keeps the cache warm.
- **DeepSeek-V4.1** keeps up to four conversation checkpoints: the whole sequence state, in host
  memory, within 2 GiB.
  - A checkpoint is saved where a reply's generation prompt begins, plus one at the root.
  - A prompt that leaves the held sequence at an earlier turn, or comes back to a conversation
    switched away from, restarts from the latest checkpoint it extends.
  - Checkpoint copies are made while the engine is idle, not before the first token. A new
    conversation finishes the copies still pending first (a 20K conversation's: ~0.1-0.2 s at the
    8-12 GB/s a large read-back takes through both halves of the staging arena).
  - A turn that resumes from a checkpoint the held sequence still extends (a client that sent the
    last reply back without its reasoning) goes back in place (`Engine::rewind_to`): only the
    window's rows and the incomplete groups' tails go back, since a later position never writes a
    complete group's compressed row or index key. Its copy may go on later; the copies of
    checkpoints above it are made first.
  - A system prompt that shares its beginning with one read before and ends otherwise (a client that writes the folder,
    the date or a list of its files into it) is checkpointed at that beginning too, 16 tokens before the place the two part:
    its stem, a root of its own. Such prompts extend no root, and each new conversation read its system prompt from the first
    token. The next one starts from the stem. A root a conversation starts from becomes the latest of the two roots kept, so
    the stem stays while each conversation's own root replaces the one before. Qwen3.8 does the same with its root and the
    root before it.
  - A long reply is marked as it grows: every 512 tokens, between two passes, the window's rows and the tails are
    copied (2 ms; no compressed row or index key), and the last two marks are kept. A client that keeps a reply only
    in part (an agent app that cuts a file being written at a line's end and has the model go on, a person who stops
    a reply) sends a prompt that leaves the held sequence a few tokens before its end; the sequence cannot go back by
    a few tokens, so the request goes back in place to the last mark the prompt reaches (`resumed_from` is `step`)
    and reads at most some 500 tokens again, where it read the whole reply again from the checkpoint before it
    (6,327 tokens in 3.2 s after a reply stopped at 24,000 characters; 517 tokens in 1.05 s from the mark).
  - The checkpoints take at most 2 GiB of host memory, or room for two at the full context when that is
    more: a checkpoint is ~0.85 GB at 262144 tokens and ~3.4 GB at 1048576, so a 1048576-token context
    gets ~6.3 GiB. A checkpoint over the budget is not saved.
- **A void pass** (DeepSeek-V4.1: a part link's wait gave up after 10 s, as when the host stalled)
  voids that pass, not the reply: once, the sequence starts over from the checkpoints with the
  tokens already sent as part of its prompt, and the reply goes on.
- **Qwen3.8** parks a sequence when a prompt departs from it at least 1024 tokens below its end:
  - Its K/V and indexer positions from the departure on go to host memory (up to an eighth of
    it), and its recurrent state to a page-locked slot.
  - A later prompt that resumes further on the parked sequence than on the held one brings it
    back (`parked`: `saved` or `restored`, with `park_seconds`).
  - On RDNA4 the copy into host memory is made by the CPU's threads (any other device keeps the
    runtime's copy, which was not measured there): a K/V in host memory straight from
    its page-locked memory, VRAM's indexer blocks through the page-locked arena (as a large
    download), where the runtime's own copy into pageable memory pins its destination and ran
    at 2 GB/s. A 242K read after a 95K conversation copies its 94027 positions (1.66 GB over
    two R9700s) before its first batch: 0.79 s that way (`park_seconds`, "parking" on the
    request line), 0.20 s now, the bytes the same (every part compared with the runtime's copy).
  - So a one-off request with another prefix (a title, a summary, a subagent) does not cost the
    conversation it interrupted its whole prompt again.
- **Qwen3.8** marks a long reply as DeepSeek-V4.1 does, for the same prompts: the recurrent state (a page-locked
  slot, as a checkpoint's) where the reply stands, every 512 tokens at the next position that is a multiple of four,
  the last two kept (`resumed_from` is `mark` or `mark_before`). The K/V below a mark is the held sequence's. A
  pipelined reply (two GPUs, partially resident) is not marked: its passes overlap.
- A reply sent back keeps the ids the model wrote it in, as far as the bytes they spell are the prompt's
  (`Text::reach`): the same text encoded again can be split otherwise, and the request then left the held sequence
  at the first such place.
- A request may mark itself one-off (`"straydog": {"checkpoint": false}`) so it saves no
  checkpoint.

### 6.2 Speculative decoding

Drafts are proposals; verification decides. A verify pass computes every drafted row with the
target, and each row's logits equal what token-by-token decode would compute, bit for bit.

- **With temperature:** a draft that is a point proposal (a lookup's, an argmax, or any under a
  cut or a penalty) is accepted with its probability under the same cut and penalty, and a
  rejected one is replaced by a draw from the target without it. A draft a drafter drew from its
  own distribution q (DSpark, §7.4) is kept with probability min(1, p/q) and a rejected one is
  replaced by a draw from norm(max(0, p - q)): speculative sampling. Either way the output
  distribution is the target's.
  - A drawn draft costs the host one pass over the target's row, not a distribution of each
    (~0.15 ms a round at 129K logits, where building the target's and the drafter's cost ~1 ms):
    - it is kept or not by the row's sum of exp((logit - peak) / temperature), the draft's logit
      in it, and the draft's probability under the drafter's softmax (which the drafter gives:
      §7.4);
    - a rejected draft's replacement, and the token after the last kept draft, are drawn from the
      rows by their block sums and the weights of the one block the draw falls in, with no
      distribution built;
    - the sums are in single precision (about 30 us over a row) and the probabilities right to a
      part in a million, as finely as the drafter's own draws are known. The distributions the
      other paths build (point proposals, cuts, penalties) are in double precision, by an exp
      that matches libm's to a rounding and vectorizes (256- or 512-bit registers where the CPU
      has them).
- **Greedy decoding:** full-residency Qwen3.8 is tested bit-for-bit identical with and without
  drafts (`tests/model_gpu.rs`); partially resident Qwen3.8 and DeepSeek-V4.1 tests verify
  first-24-token parity because multi-row verification can differ in accumulation order on close ties.

Drafters:

- **Qwen3.8's DFlash2 drafter** (`-md`, `--draft-max`, default 7, up to 7 in full residency and up to 3 in partial residency where `width.rs` chooses the width). Built by `straydog fetch-dflash` from the official `incoai/Qwen3.8-Flash-Next-DFlash2` checkpoint (`Q8_0` for its five dense Qwen3 layers, `F32` for RMSNorm and dynamic-conv base kernels, `BF16` for the two rank-256 selector codebooks kept in host RAM so they consume 0 MB of VRAM). Target-layer taps capture the 4-stream hidden average after target layers `[5, 15, 25, 35, 45]` with zero kernel launch when disabled; committed target features enter a 2048-position FP16 sliding KV ring (`sliding_window = 2048`), while one block-diffusion pass (`[anchor, MASK * gamma]`) denoises all `gamma` drafts in parallel, projects the trailing `gamma` normalized 2560-dim rows directly through the shared target `lm_head` (top-16, skipping the target HyperConnection), and runs the bilinear `CandidateSelector` on the host (~0.024 ms/pass once kept in host RAM) to feed greedy or lossless top-K rejection sampling (`sampling::accept_top_drawn`).
- **Qwen3.8's MTP drafter** (`-md`, `--draft-max`, default 3). It drafts while the product of
  the drafts' probabilities under the drafter stays at 0.6 or more. Partially resident, how many
  drafts a pass takes (0 to `--draft-max`, at most three) is the engine's to choose, by what its
  passes cost this machine (`width.rs`): a pass reads the layers' dense weights once whatever its
  rows, so where the GPU's part of a layer is the longer a second and third row cost little and
  drafts pay, and where the CPU's experts are it each row doubles their routes and one draft gains
  next to nothing. It starts with one draft (two on HIP when the slots hold at least 15% of the
  routed experts at load, where that was measured) and keeps, as windows of the latest passes, the
  seconds of a pass by its rows, the share of passes whose chain of drafts reached each position
  (the drawn-draft cut ends a chain where the drafter is unsure, whatever the width) and the share
  of drafts offered at it that were kept. From those the seconds a token takes at each width
  follow: the cost of the rows a pass of that width has, weighted by how often, over one plus the
  drafts kept; with no cut, the cost of k+1 rows over one plus the shares kept at the first k
  positions. A width replaces the one in force only if 3% faster and by more than two and a half
  times the error of the difference (the assist level asks for 2: passes vary by a quarter, and
  here a decision comes at every probe). The widths not in force are probed in turn, a stretch of
  24 passes at each with the cut in force as in any pass, so that their rows and positions stay
  timed: 3% of the passes, and none before the 256th of a run, when a machine's memory has filled.
  The drawn-draft cut of a sampled request weighs each draft's row by what that row costs. The log
  says each width's milliseconds a token, the shares kept and the passes' costs, at the first
  choice and at each change, and the request line the drafts in force.
- **DeepSeek-V4.1's DSpark** (§7.4). It needs no option: it is used when its file sits beside the
  bundle.
- **Muse-Glimmer's DFlash2** (§14). A 5-layer block-diffusion drafter (`dflash-*.gguf` beside the
  bundle) sharing the target GPUs and `lm_head`, tapping 5 target layers into a 2,048-token FP16
  K/V ring (11 drafts by default via `--draft-max`, up to 15, tree verification supported).
- **Inkling-2-Mini's DSpark** (§13). Three layers over target taps on GPU 0 when fully resident,
  verified in passes of up to 8 rows (`inkling2/dspark.rs`).
- **NemoChonk's MTP** (§7a). Pinned companion single-layer MTP GGUF
  (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, fetched into `mtp/` and authenticated via
  `Pinned::open` / fs-verity for pinned bundles), running VRAM-resident with captured draft graphs,
  Q4_0 SoA shadow draft `lm_head`, and confidence-gated adaptive 1–3 drafting
  (`--draft-max` / `STRAYDOG_NEMO_MTP_DRAFTS` default 3, `STRAYDOG_NEMO_MTP_ADAPTIVE=0` disables
  gating; `--draft-max 0` disables it).
- **An n-gram lookup of the sequence's own text** (`drafts.rs`), for DeepSeek-V4.1, the Qwen
  models, and NemoChonk (up to 4 verify rows). A match of eight
  tokens or more (an edit repeating its source, a tool's output quoted back) is verified as it is,
  without asking a drafter. A resident Qwen3.8 verifies up to eight rows a pass for such copies
  (three for its MTP drafts): a long match is checked seven tokens at a time.

A constrained reply takes drafts only where it may take any token: in its reasoning (to the template's `</think>`
token) and past a forced call's opening (§6.3).

### 6.3 Sampling and constraints

- **Sampling.** Greedy at temperature 0. Otherwise `softmax(logits / temperature)`, after
  `presence_penalty` is subtracted from every token the answer already holds, then cut to
  `top_k`, then `top_p`, then `min_p` (vLLM's order).
  - A control the request leaves out takes the server's setting, else the model card's for the
    request's mode.
  - Qwen3.8's card: thinking `temperature=1.0, top_p=0.95, top_k=20`; non-thinking
    `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.
  - A GGUF with no `general.sampling.*` (DeepSeek-V4.1's) samples at `temperature=1.0` without
    truncation.
  - Sampling uses Straydog's own RNG, so a seed is reproducible within Straydog only.
  - Greedy decoding loops with Qwen3.8, so it is never the default.
- **Qwen's tool calls read back** (`reply.rs`). Well-formed markup is read as the template writes it. Otherwise
  `ToolCallSplitter::repair` keeps what the model meant, since calls left in the answer end an agent's run: prose
  after or between calls goes to the answer, a close left out is supplied, an unreadable block among others is dropped,
  and a block of JSON (`{"name", "arguments"}`) is a call. A value may hold `</parameter>`: it ends at the first one the
  markup goes on from. A closing tag left outside a block, or a block open where another opens, may be a value quoting
  markup: the whole is released as text, visibly, not run cut short. A reply a token limit or stop string ended is not
  repaired at all (it may stop inside a value quoting closes: a write of half a file must not run). The log counts repairs
  and text released.
- **Constrained decoding** (`constraint.rs`). After the reasoning (`</think>`):
  - a JSON `response_format` holds the answer to a JSON value the schema allows, racing a tool
    call's opening when tools may be called;
  - `tool_choice` `required`, or a named function, makes the answer start with the markup's
    tool-call opening (and the function's name), free after it.

  Each token is drawn from the model's distribution, and drawn again without a refused one
  (masked after 32), so allowed tokens keep their relative probabilities.
  - Where the reply may take any token (its reasoning, held to nothing but the end, and a forced call past its opening),
    the decode takes drafts as without a constraint (DeepSeek-V4.1's DSpark and lookup, Qwen3.8's MTP drafts and copies,
    whose rows are then read whole, as for a suppression): the rows they are verified on are masked as a suppression's
    are (the end where it may not come, an id no token has), and a draft of the `</think>` token is the last a pass takes,
    the token after it then chosen against the call's opening. The opening itself, JSON and a named call's close are
    chosen token by token. Dogmind asks for a call (`tool_choice` `required`) right after it stops a reasoning that writes
    out a program; that request writes the program, and it came at one token a pass before (6,111 to 18,792 tokens of
    `create_file` at 44.7-44.9 tok/s on two R9700 with DeepSeek-V4.1, where the replies around it drafted 2.3-3.0 tokens a
    pass).
- **Suppression** (`constraint.rs`). A request's `suppress: "not_cp932_han"` refuses every token that would write a Han
  letter in U+3400-U+9FFF with no CP932 form (a simplified 员, 约, 叠 in a Japanese reply), or a letter of a script CP932 has
  none of (Hangul, Thai and Lao, the Indic scripts: Qwen4-35B-A3B put Hangul in 10 of 102 Japanese answers with the Han
  suppressed), reasoning and tool arguments included. 塡剝頰噓俱繫鷗醬 are real Japanese with no CP932 form, and stay; so do
  Greek and Cyrillic letters, which CP932 has (β-グルカン).
  - The tokens come from a table read off the vocabulary by the first request that asks (24603 tokens of Qwen3.8's 248K).
    A token that only finishes a letter from the bytes the last one left open is refused by that state: a character can
    split across tokens.
  - A token is chosen as under a constraint. Alone a suppression keeps the drafts: it masks the rows they are verified on,
    so one it refuses has probability 0 under the target, and is rejected like any other; what comes out is the target's
    distribution without the refused tokens. A point proposal it refuses is not verified at all.
  - Qwen3.8's head otherwise gives a verification's rows as an argmax or a top k picked on the GPU, which cannot be masked:
    a request that suppresses reads the rows' whole logits instead. No `suppress`, nothing changes.
- **A second `</think>` ends the reply** (`constraint.rs`, `worker_on_demand.rs`). A reply that does not reason refuses
  the template's `</think>` added token (`Constraint::closing_once`). In a reply that reasons, a second `</think>` written
  after the answer's first word, outside a tool call, ends the reply unsent, as an end of sentence would; before that word
  (line breaks before a tool call's opening are none) or inside a call it is let go and the reply goes on. DeepSeek-V4.1-Flash-1214
  with experts left out (`--expert-keep`) put it where an answer should end (teacher forced `P(</think>)` 0.15–0.58 against
  0.001–0.007 with all 384 experts; the end of sentence and it together 0.81–0.98). The worker strips `</think>` from deltas,
  so the model restarted its answer from token 0 when it went unseen, and when it was refused the model, still believing it
  reasoned, restated its answer until `max_tokens` (5 of 11 replies at keep 320); ending there, 11 of 11 ended.
- **Loop guard** (`loop_guard.rs`, `worker.rs`, `worker_on_demand.rs`). Watches reply tokens for back-to-back repeating
  blocks (answer: 4 copies under 32 tokens or 3 longer, at least 64 tokens, or 6 identical Latin word tokens; reasoning:
  5 / 4 copies, at least 128 tokens) and holds candidate copies back so they never reach the client. When a loop triggers,
  generation stops, unsent copies are dropped, the sequence rewinds to the kept prefix with constraints replayed
  (preserving `Constraint::closing_once` and request constraints) and the loop-opening token banned for
  `max(2 × period, 32)` tokens; a third loop ends the reply (`STRAYDOG_LOOP_GUARD=0` turns it off). Tool-call spans
  (`<tool_call>…</tool_call>`, DSML `<｜DSML｜ calls>\n…</｜DSML｜ calls>`, and Inkling
  `<|content_invoke_tool_json|>…<|end_message|>`) are exempt so repetitive file contents in tool arguments are not cut.

### 6.4 The system block's state across starts (Windows and Linux)

An app that starts the engine and then sends its first request sends the same system block every
time: its system prompt with its tools, a few thousand tokens. On a small card that block is most
of the first reply's wait. The root checkpoint (6.1) is the state at its end, so that state is saved
once and handed back at the next start.

Measured on an RTX 5070 Ti held to 5.5 GiB, UD-IQ1_S, a request of 4,048 tokens (4,020 of them the
root): 12.2 s to read it, first token at 12.35 s. At the next start, with the state handed back:
restored 0.9 s after `ready` (308 MB read, opened and imported), first token at 1.63 s, 28 tokens
read. The state was saved in 0.3 s after the reply, and the file is 323 MB.

- **What a state is.** What a parked sequence is (6.1), held at the root:
  - the root's tokens and the last token's hidden state;
  - every device's recurrent state, as the root checkpoint saved it;
  - the K/V and the indexer's pooled blocks of positions 0..root, which the held sequence still has
    as the root left them (the export is refused when it does not begin with the root's tokens);
  - with MTP, the MTP layer's indexer history, as the checkpoint kept it.
- **Export and import** (`Model::export_prefix`, `Model::import_prefix`; every platform).
  - The bytes are a header (`SDPREFIX`, the layout version, the tokens, the sections as a tag for
    what each is and its byte count), then the sections: the tokens, the hidden state, then each
    device's recurrent state, K/V and indexer blocks, and MTP history. A tag names the device and
    the state it is of.
  - An import checks the header against what its own model would give a state of that many tokens
    (every tag, every count, the length) before it reads a section, and refuses a state that
    differs by a byte. Nothing is changed then.
  - An accepted state becomes the parked sequence, covering 0..root. A prompt that begins with its
    tokens takes it back as a parked sequence is taken back (`resumed_from` is `prefix`, and the
    root checkpoint is saved again). A prompt that does not drops it.
- **The channel.** A frame that carries bytes is a JSON header line that gives their count in
  `bytes`, then exactly that many raw bytes (at most 4 GiB; a count over that is refused before a
  byte is read, a short body ends the worker). `prefix_state` (worker to server, asked for) and
  `prefix` (server to worker, after `ready`) are such frames. The worker never opens a file for them.
- **Saving** (server, Windows and Linux). After the reply of a request whose prompt made a new root (the done
  event's `root_checkpoint` and `root_digest`), at most once per run, and only if no file has that
  key: the server asks the worker for the state and seals and writes it on a thread of its own. The
  files are in `<data dir>/prefix`, `<bundle>.<build>.<prefix>.<key>.sdprefix`. A bundle keeps two:
  the third written deletes the one used longest ago, and a file of another engine build goes at
  once.
- **The key** is SHA-256 of:
  - the bundle (model, provider, quantization);
  - the engine's version, and its build (a hash of the executable);
  - what the worker placed (the digest of its layout, the context, the prefill batch, where the K/V
    is, how much is resident, the GPUs and their split, the drafts) and the settings that change
    the numbers (the GEMM precision, the expert floor, the engram table);
  - the root's tokens.

  All of these but the tokens make the key's prefix, which the start knows before any request. The
  VRAM budget a start was given is not in it, only what it placed: a card whose free memory moves a
  little keeps its file.
- **The file.** A random 256-bit key, wrapped with DPAPI (`CryptProtectData`, the user's scope, no
  UI) in the header; the state sealed with AES-256-GCM under it and a random 96-bit nonce, the
  header as the associated data.

  ```
  0    8   STRAYPFX         112  8   the state's bytes
  8    4   file version     120  4   the wrapped key's bytes, W
  12   4   state layout     124  W   the wrapped key
  16   32  key prefix       ..   12  nonce
  48   32  tokens' digest   ..       the state sealed, then the 16-byte tag
  80   32  key
  ```

  The ciphertext goes to a `.part` file, which is synced and renamed: nothing in plaintext is ever
  written, not even a part of a file. A file that does not unwrap, open or check (any byte of it
  changed, another user's, another build's) is deleted with one warning, and the start goes on
  without it.
- **Restoring.** After `ready` the server opens, on a thread of its own, the file of this build and
  key prefix that was used last (and marks it used), and hands the state to the worker. The worker
  restores it behind `ready` while no request has had the engine. A first request that comes while
  the file is still being opened waits for it (at most 20 s), and the state goes to the worker ahead
  of it; that request takes the state itself where its prompt begins with the block's tokens and
  the model holds less of them (and no kept conversation holds more), and reads only the rest. The
  requests that come first after a start are the ones that begin with the block (an app's warm-up,
  or the message that restarted the server): dropped for them, the block was read again. On an
  RTX 5070 Ti PC a request sent as the server became ready had its first token in 1.03 s instead of
  8.9-9.6 s (5,644 tokens). The log says what became of the state (`Straydog prefix: restored 4020
  tokens (308 MB) in 0.9 s`, or `... by the first request in ...`).
- **On Linux** the key is wrapped under a key the kernel's keyring holds for the user, which lasts the boot
  (as the kept conversation's, 6.5): a file from before a reboot does not unwrap and is deleted.
- **DeepSeek-V4.1** (an on-demand bundle) keeps the state as its root checkpoint (`Session::export_root`,
  `import_root`): on two R9700s (UD-IQ2_XXS) a first start's first request read its 6,080-token block in
  33.6 s, and after a restart a new conversation sent as the server became ready had its first token in
  2.75 s, the block's tokens reused.
- **Off.** `prefix_cache = false` in the config file, or `--no-prefix-cache`.

### 6.5 The conversation's state across starts (Windows and Linux, an option, off by default)

The system block's state (6.4) spares a start the few thousand tokens that open every conversation.
A long conversation is the larger cost: after an engine restart (an app update, a change of
settings) the next request of a 36,169-token conversation read all of it again, 84 s on an RTX 4060
at 5.5 GiB (`prompt 36169 tokens (reused 0 from none)`). With `keep_conversation = true` or
`--keep-conversation` the conversation's state is sealed on the drive at a stop and taken back by
the request that goes on from it.

- **What is kept.** The state at a checkpoint (6.1): of the places a reply began, the deepest that
  the held sequence still begins with and that is at least 1024 tokens in (`turn`, `step`, `prior`).
  A request of the same conversation begins with those tokens whatever the reply was, which is why
  the live sequence's end is not what is kept: the reply is written back by the chat template, not
  as the model wrote it. The bytes are the system block's (6.4, `Model::export_conversation` is
  `export_prefix` of that checkpoint): the tokens, the last token's hidden state, every device's
  recurrent state, K/V and indexer blocks, and with MTP the MTP layer's indexer history. A
  conversation with an image in it (a token past the vocabulary) is not kept.
- **Import.** `Model::import_conversation` checks the bytes against the model's own layout to the
  byte, grows the K/V to hold the state and the request that goes on from it (the state is larger
  than the 32768 positions a partially resident model's K/V starts with, and a growth drops a parked
  sequence's copies), and installs the state as the parked sequence, marked as a kept conversation.
  The request that begins with its tokens takes it back as a parked sequence is taken back
  (`resumed_from` is `kept`), and the place its reply began is a checkpoint again.
- **Saving** (server, Windows and Linux). When the server stops on purpose, after the queue has ended and
  before the worker is told to shut down, the server asks the worker for the state, with the most
  bytes it has room for: the drive's free space of the data directory less 2 GiB, and the commit left
  less 1 GiB. A state over that is not given, and one line in the log says so. The server seals it and
  writes the file on a thread of its own, and the stop waits for it. A stop is: Ctrl+C, SIGTERM
  (Linux), the console closing, Windows ending the session (the console
  events `CTRL_CLOSE`, `CTRL_LOGOFF` and `CTRL_SHUTDOWN`, which tokio holds off the process's end
  for), or a line `stop` on standard input with `--stop-on-stdin`. A program that starts the server
  with no console has nothing else to send: that pipe is held by the program alone, which is why it
  needs no address, no key and no console. Nothing is written per request. DeepSeek-V4.1 keeps no
  conversation under 1024 tokens, as Qwen3.8.
- **Which file** (`conversation::slot_for`). A bundle keeps up to four conversations. A stop writes the
  one it held into the file of the kept conversation it went on from (the longest), else an empty
  one, else the one written or taken longest ago; and writes nothing when all of it is the start of a
  kept one (a health check after a start, an app's warm-up of its system prompt). One file did not
  do: an app's tests on the same server are often the last thing before a stop, and on 11-24 a
  107,795-token test conversation kept in the single file stood in for every later one, a person's
  64K conversation among them (a shorter state did not replace a file no request had taken).
- **The file.** `<data dir>/conversation/<bundle>.sdconv`, and `<bundle>.<slot>.sdconv` for the
  slots after the first, each replaced whole (a `.part` file, synced, then renamed over the old one). As the system block's (6.4) with two sealed parts:

  ```
  0    8   STRAYCNV         56   8   the state's bytes, S
  8    4   file version     64   4   the wrapped key's bytes, W
  12   4   state layout     68   W   the wrapped key (DPAPI)
  16   32  key              ..   12  the tokens' nonce
  48   8   tokens, T        ..   12  the state's nonce
                            ..       the tokens sealed (T u32) and their 16-byte tag
                            ..       the state sealed, and its 16-byte tag
  ```

  Both parts are sealed under the one random key with a nonce each. The associated data is the
  header and the part's name, and for the state also the tokens' part as the file holds it: a state
  opens only beside its tokens, and a byte changed anywhere refuses the file.
- **The key** is made as the system block's is, from the same facts (the bundle, the engine's
  version and build, what the worker placed, the numeric settings: `prefix::description`), under a
  domain of its own, and without the tokens: up to four files a bundle.
- **Restoring.**
  - After `ready` the server opens the file's header and the tokens' part, which are a few hundred
    kilobytes, and sends the worker the tokens (`conversation_tokens`). The state stays on the
    drive. A file whose key is not this start's (another build, bundle or placement), or that does
    not open, is deleted with one warning; with the option off at the start the file is deleted.
  - The worker compares every prompt with those tokens. The first that begins with all of them,
    when the model holds none of them already, checks that the host memory has room (three times
    the state's size: the file's bytes in the server, the same in the worker, and the copies of its
    parts, and 2 GiB more) and asks the server for the state in the middle of the request
    (`conversation_wanted`). The server reads and opens it and sends it (`conversation`, a frame
    that carries bytes, 6.4). A request that does not begin with the tokens leaves the file as it
    is, for a later one. Where the memory is not there, or the file is gone or damaged, the request
    goes on without it, and the log says why.
  - The request line says `reused N from kept, loaded in S s`: the time the server's read, the
    transfer and the import took.
- **Measured** on an RTX 5070 Ti held to 5.5 GiB (`--vram 5.5 -c 128000`), UD-IQ1_S, a conversation
  of 38,975 tokens and then the same plus its reply and a short message (the K/V starts at 32768
  positions, so the import grows it to 65536):
  - read from nothing: first token at 48.9 s (798 tokens/s);
  - stopped with the option on: 38,968 tokens, 1084 MB (28 KB a token, 30 with the MTP layer), kept in
    2.0 to 2.5 s (the stop takes 3.5 to 4.7 s in all, the worker's own end included);
  - the next start opens the header and the tokens in under 10 ms;
  - the request that goes on from it: `reused 38968 from kept, loaded in 1.8 s` (the server's read
    and opening 0.4 s, the pipe 0.3 s, the import 1.1 s), first token 2.2 s.
  - A frame's body is read in reads of 4 MiB (`frames::read_body`): `read_to_end` sizes its reads
    by what the last returned, a pipe gives 4 KiB, and the same bytes took 7.5 s.
  - The first logits after the import are the same bits as a model that never stopped
    (`conversation_gpu`, 8,124 and 38,226 tokens, with and without the MTP layer, with
    `STRAYDOG_PROMPT_CPU=0`). They are not the logits of a model that read the whole request in one
    go: any request that goes on from a checkpoint reads its tokens in other batches, which moves
    this quantization's logits by a few percent (4.7% of the logits' norm at 8K), restart or none.
- **Off.** Without `keep_conversation` nothing of a conversation reaches the drive. On Linux the
  per-user wrapping key lives in the kernel keyring and lasts the boot, so files from before a reboot
  do not unwrap and are deleted.

## 7. DeepSeek-V4.1-Flash

The `deepseek41` architecture:
- 40 layers of hyper-connected MoE blocks, with 384 routed experts per layer, 6 used per token,
  and a shared expert;
- latent attention over a sliding window, plus compressed rows selected by an indexer (CSA2);
- n-gram Engram tables.

Its definitions follow the reference implementation, checked layer by layer against it
(examples/ds41_gpu, ds41_chat) and against llama.cpp's logits (examples/ds41_quality).

### 7.1 Bundles and layout

Pinned bundles (a bundle is named by its model, provider and quantization: two providers name their quantizations alike; `setup` offers DeepSeek-V4.1-Flash-1214 with Unsloth `UD-IQ1_M` as its first candidate, while the 1017 bundles below remain pinned as retired):
- **ISTA-DASLab IQ2_XXS** (GSQ-RCO, retired 1017). Its experts are IQ1_M in 20 layers, IQ2_XXS in 14 and
  IQ2_XS in 6.
- **ISTA-DASLab IQ2_XS** (GSQ-RCO).
- **Unsloth UD-IQ1_M**, the size of ISTA-DASLab's IQ2_XXS: four shards, its Engram tables the same
  bytes as ISTA's file, which it pins as its fifth (a manifest item may name its own repository).
- **Unsloth UD-IQ2_XXS**.

Optional files sit beside a bundle: the DSpark drafter (§7.4) and the vision encoder (§7.5).

ISTA's GGUFs come in two layouts:
- **IQ2_XS: four shards,** with the Engram tables in a file beside them.
  - Engram's hash parameters are integer tensors.
  - Its norm weights stand apart (`engram_q`, `engram_k`, `engram_wkv`).
  - The metadata names Engram's source layer and DSpark's target layers.
- **The repository's Oct-27 layout (IQ2_XXS): six shards.**
  - Engram's parameters are in the metadata (`ple.*`, `engram.token_map`); the offsets run on
    across the modules, so each module's are rebased to its first column.
  - `engram_kv`, and the gate folded (`engram_gate`, q times k).
  - Each layer's image routing bias (`exp_probs_b_vl.bias`).
  - No source or target layers: DSpark's come from its own `dflash.target_layers`.

  The IQ2_XXS bundle pins the first layout's Engram file as its sixth shard: the tables are the
  same bytes the Oct-27 file holds under one tensor's header.

The chat template is Straydog's copy of Unsloth's port of the model's `encoding.py`, rendering
the reference encoder's prompts. Other GGUFs embed other templates, and one that writes the DSML
tool-call tags otherwise than the model does never reads a reply that called a tool back as the
model wrote it. With such a template, no turn would continue the held sequence. Replies split at
the first `</think>` and at DSML tool calls.

**Placement on GPUs.** `--split-mode experts`, the default, splits every layer across the GPUs
(tensor parallel). Each device runs:
- its share of the attention heads: its rows of `q_b`, its sinks, its groups of `wo_a` and
  their columns of `wo_b`;
- its rows of the head;
- its rows of every expert, shared and routed: its share of gate and up, its columns of down.

The rest is replicated. Every device sums the attention's parts in device order. The experts'
activations and their output are each device's columns, the others zero: the devices gather them,
each reading only the others' columns over the bus (a long pass's activations in FP16, as the
products that read them take them). So all devices hold the same values, and every route runs on
every device. A missing expert
comes over every device's bus at once, each a share of it.

In a decode pass, the kernels forming a part also store it into the other GPU's inbox and raise
its flag (`gpu/link_tail.hpp`). The step reading the sum waits for the flag and adds the other's
part as it reads it. A pass of several rows sums with a kernel once both parts are done.
`--split-mode layer` gives each GPU a range of layers instead, cut where no layer reads another
part's compressed rows.

**VRAM per device.** The resident share of the dense weights, then the sequence state for the
whole context:
- window rings in F32;
- each kv source's compressed rows and index keys in BF16;
- a batch's new rows.

Then:
- the rows of a prefill pass (lent to the expert store between long passes);
- 512 MiB of scratch;
- 512 MiB for FP16 copies of one layer's dense weights and its engram_kv;
- the DSpark drafter's footprint;
- `RESERVE`, 1.625 GiB for the runtime's own memory. On DeepSeek-V4.1 that memory (kernels,
  handles, graphs) is 0.9 GiB; the rest of `RESERVE` covers Straydog's own buffers the terms above
  do not count: the device's workspace (352 MiB: a 128 MiB GEMM expansion, 128 MiB of input and
  output staging, 32 MiB of half inputs, 16 MiB of BLAS workspace, 48 MiB of attention partials)
  and the batch buffers (about 366 MiB, 357 of them lent to the store between passes), less 75 MiB
  the resident share is counted over. DSpark's Markov head (131 MiB) is on the first device alone,
  though the placement counts the first device's footprint on both.

The rest is expert slots. After the first passes each device also lends what its card has free
beyond 768 MiB (§5). Example: two R9700s with GSQ-RCO-IQ2_XXS at 262144 tokens hold 6059 slots
per device with their prefill batch of 16384 (the arena for a pass's rows is lent between passes)
and a 102.2 GiB host tier (12,629 experts' worth, of 15,360).

**Dynamic routed-expert masking (`--expert-keep`, DeepSeek-V4.1-Flash-1214).** Opt-in (`256..=384`,
default off / `all`). Rather than redistributing pruned GGUFs, Straydog leaves the `384 - N`
lowest-ranked routed experts per layer out of residency at runtime and lowers their router bias, from
the first start:
- **Ranking.** The embedded 40 × 384 ranking (`arch/deepseek41/ranking_1214.rs`, table ID
  `40a903ea`, counted on other text). Excluded outright, it left out experts Japanese agent replies use:
  at 320 a file the agent wrote drew a near-flat distribution where every expert writes a number
  (teacher forced: `'旬' 0.016`, `'般若' 0.014` against `'8' 0.572 / '9' 0.329`). Under the penalty
  (below) a reply still takes such an expert where it wants it, so the ranking mostly decides how often
  one is read from the drive. A ranking counted by the server itself while it ran every expert, applied
  at the next start once 5,000,000 uses were counted (2026-12-18), did no better under the penalty
  (same endings, same clean code, same decode and drive reads per token) while it made `--expert-keep`
  wait for a run with every expert and a restart; it was removed.
- **Fail-closed model guard.** Before masking, the engine hashes all 40 layers' raw F32
  `blk.{l}.exp_probs_b.bias` tensors and verifies the SHA-256 against the pinned 1214 fingerprint,
  rejecting non-1214 models or mismatched checkpoints.
- **Masking and residency.** Left-out entries are lowered by 0.5 (`STRAYDOG_EXPERT_KEEP_PENALTY`;
  `hard` sets `-1e30f32`) in both text (`exp_probs_b.bias`) and vision (`exp_probs_b_vl.bias`) router
  bias uploads. The GPU router computes `scores + bias` in F32 with SqrtSoftplus gating and top-6
  selection, the weights from the unbiased scores, so a left-out expert is taken only where its score
  beats the sixth by more than the penalty, at its own weight. One so taken is read from the drive into
  a bounded cold pool inside the host tier (`cold_lru`, at most 16 a layer), never written back over the
  kept experts nor listed in the warm-up state. Physical expert IDs (`0..384`) stay untouched; `active_experts = N` scopes VRAM/host
  residency planning, warm-fill ordering, next-layer prefetching, and runtime slot assertions
  (`pruned_accesses == 0` when excluded outright). When unset, router biases use the unchanged
  zero-copy path and prefix/kept-conversation cache keys remain byte-for-byte identical; when set, the
  table the worker reports (`expert-keep 320@40a903ea-p0.5`) is appended to cache keys so states made
  under different masks or penalties never mix.
- **Measurements (two R9700 32 GiB GPUs + 128 GiB host RAM, single NVMe SSD, DSpark enabled).**
  On `UD-IQ2_XXS`, `--expert-keep 320` keeps teacher-forced KL(384 ‖ 320) mean at `0.0931`
  (top-1 agreement `84.85%`, PPL `47.53 → 47.69`, `+0.3%`) while preserving speculative bit-exactness
  (DSpark on/off identical tokens hash). Cold 30K prefill improves `34.8 s → 31.1 s (+12%)`, warm
  30K prefill `12.3 s → 9.9 s (+24%)`, and warm decode `45.9 → 69.7 tok/s (+52%)` as the active
  working set (12,800 vs. 15,360 experts) fits inside VRAM + host RAM with zero host-tier drops.
  Lower cutoffs degrade quality more steeply (`288`: PPL `+6.9%`; `256`: PPL `+23.1%`). With 6-row verify and RDNA4 `Q8_0`/`IQ2_S`/`IQ3_XXS` kernels (v0.1.29),
  warm 30K prefill reaches `9.77 s` (`3,072 tok/s`), and a 60-request coding-agent session on
  `UD-IQ2_XXS` (`14,174`–`166,821` tokens, `135,774` generated tokens) achieves median decode
  `73.0 tok/s` (`63.8`–`96.8` middle 80%, peak `101.3 tok/s`, `68.9 tok/s` above 150K), median
  TTFT `1.27 s`, and median prefill `969 tok/s` (`2,204 tok/s` on a 20K prompt) with `0 MB`
  routed-expert disk reads and `0` host-tier drops. On `UD-IQ1_M`, `--expert-keep 320` raises
  warm decode from `72.4` to `84.3 tok/s (+16.4%)` and warm 2K/12K prefill by `+26%` / `+14%`.
- **Where an answer should end** (2026-12-18, Japanese agent replies of 29K–185K tokens of context,
  teacher forced). Excluding any experts outright moves an answer's end from the end of sentence to a
  second `</think>`: `P(</think>)` `0.15`–`0.58` at 320–368 (16 experts a layer are enough), against
  `0.001`–`0.007` with every expert, whichever ranking, whether or not BOS's own experts are kept, and
  whether layers 0–7 are kept whole with the rest at 304 (each 8-layer band alone was harmless: the
  drift adds up). A finite penalty mostly restores it. At 320 on the built-in ranking, teacher forced
  on four cut replies (three answers' ends and a row where a file gets a digit), KL to every expert is
  `0.0029`–`0.0230` at 0.5, `0.0036`–`0.0249` at 0.6 and `0.0049`–`0.0282` at 0.7, the ends'
  `P(</think>)` at most `0.009`, `0.013` and `0.089` (every expert `0.007`), and the digit stays 1.000;
  left-out experts are taken 74,376, 63,100 and 53,396 times, the drive read 38,664, 37,058 and 35,392
  times. Hence the default 0.5, a step below the edge. A ranking counted by the server itself did no
  better (0.6: `0.913 / 0.007` on the same end, 0.7: `0.072` on another).
  Served with sampling (2x R9700, `UD-IQ2_XXS`, an agent's own requests, a reply ended at a second
  `</think>`): to a "reconsider your answer" request at 173K tokens, a reply wrote its answer again in
  other words (beyond the loop guard, which catches exact copies) 3 of 25 times at 0.5 and 1 of 17 at
  0.6 (once more ended at a second `</think>`), 0 of 8 each at 0.4 and 0.3, against 0 of 19 with every
  expert and about 1 in 4 excluded outright (a lower penalty reads the drive more: 0.3–0.9 times a token
  after the first turn at 0.3, decode 78–81 tok/s on the 90K–115K-token requests); number-heavy code written by the agent carried no stray characters (0 of 6, against
  2 of 6 excluded outright: '四肢?', '谓语?'); general chat and code requests in Japanese and English and
  another agent harness's file writing came out clean. Decode ran 83–95 tok/s on 90K–115K-token requests
  at 0.5 and at 0.6 (a 711-token reply 68; excluded outright 86–89, every expert 72), 0.1–0.4 drive
  reads a token after the first turn; the first reply after a 173K-token prompt ran 42–54 tok/s (the
  server's own ranking 52–57, every expert 33). Prefill of 102K tokens took 44–47 s with idle cold slots
  taken first in five of six runs and 141 s in one (141 s every time before).
  With the host tier held to 40 GiB (`--expert-ram 40`, a machine of about 64 GB RAM, where the kept
  experts do not fit), 320 decoded 26.7–48.8 tok/s against 19.9–38.9 with every expert, faster in 4 of
  5 requests (the canvas request slower, 26.7 against 34.7), reading the drive 7.4–12.2 times a token
  against 10.1–17.1. On one R9700 at `--vram 14` (as a 16 GB card) `UD-IQ1_M` does not start with or
  without `--expert-keep`: its dense part, 15.6 GB, leaves no VRAM for the experts' store.
  A cold pool sized from what the host tier holds beyond the kept experts (about 32 a layer while
  decoding on 128 GiB, 16 after a long prompt) read the drive about 10% less than 16 a layer but wrote
  back more and decoded no faster (2026-12-19); it is not in this version.

### 7.2 Passes

- **One pass over all its rows.** A pass runs layer by layer over all its tokens: a layer's
  attention a batch of rows at a time, then its experts over all the rows. Each routed expert is
  read once for them all, in waves, with the next wave's fills behind the one computing.
- **A long prompt** takes back the slots lent to the store and streams its experts through VRAM,
  while the host tier keeps theirs.
- **The prefill batch,** when nothing else is asked for, is the largest whose pass buffers (~0.32 MB
  a row on each GPU) take at most an eighth of the smallest GPU budget, from 8192 down to 256; on
  cards of 24 GiB and more, 32768 or 16384 within a third of it, and from 28 GiB 32768 within half
  of it. `--batch-size` takes up to 32768.
  - Every pass reads the ~35 GB a GPU of experts the VRAM does not hold over the bus (~1.5 s at
    ~24 GB/s on both GPUs), whatever its rows, so a long prompt takes fewer of those trips in wider
    passes. Two R9700s took 16384 (a 45K prompt's first token 30.8 to 27.5 s and a 20K one's 14.6 to
    11.9 s against 8192, the same replies) and take 32768 since 2026-11-21: a cold 94,851-token
    document 60.6 to 58.3 s, a 79,160-token one 52.3 to 44.7 s, the logits of dsfix/context-30000
    the same bits, 5106 to 5076 slots between passes.
  - A fresh long prompt on UD-IQ2_XXS (284 GB, beyond the VRAM and the 101 GiB host tier) reads
    ~80 GB of experts from the drive (~20 s of waits at ~4 GB/s): its passes are bound by those
    reads, not by their kernels. Reading the next layers' drive experts into the host tier ahead
    of time read 28-47% more and saved nothing (2026-11-21).
  - The lent arena (§5) covers the larger buffers: the slot count between passes barely changes
    (6064 to 6059), and a long pass writes back the few hundred experts its buffers take.
  - Engram decodes a batch at a time, so a wide pass's Engram rows no longer outgrow the row cache.
  - A pass embeds its tokens a slab of 1024 at a time, uploading each. The embedding rows of the
    batches to come are read ahead before their Engram rows: those queue the drive 128 deep, and
    a page fault of the embedding table behind them waited seconds.
  - With `DS41_PROFILE`, each pass of 256 rows or more logs its seconds and its phases.
- **The decoder reaches back only through its sliding windows.** The decoder is the layers from
  the last kv source on. Of a pass of n rows, layer k computes only the last
  1 + (layers − 1 − k) × (window − 1) rows, plus the K/V of the window − 1 rows before them. The
  kv source still compresses every row. This is exact; `DS41_FULL_DECODER` computes every row,
  for comparisons.
- **Products in prompt passes of 8 rows or more** use FP16 operands; smaller passes use F32
  (README, Numerics). The limit was 32 rows until a request that added 9 to 32 tokens to a held conversation (a short
  tool result, a short message) was found to wait longer than one that added 36 to 88: in F32 a row of such a pass cost
  about what a decode pass costs (12 tokens 358-403 ms, 28 tokens 651-682 ms, against 233-324 ms for 36 to 88; at 8 rows
  144-155 and 201-237 ms; two R9700, UD-IQ1_M).
- **A long pass's attention sums** (two devices) come over on the copy engines: a batch's start
  copies the other device's part into an inbox on a stream of its own, and the batch's FFN step and
  router follow the next batch's attention, after a local add in device order (the same bits;
  234 to 25 us a batch of 256 rows on an R9700, 2026-11-21).
- **The WMMA attention's queries** are made in FP16 once a row (`ds_attention_query_rows`, using
  `float4` loads, coalesced `half8` stores, and LDS-cached RoPE turns), not in
  each of a row's ten scores blocks from F32 with the rotation in double; its scores and output
  blocks hold one LDS stage (15 and 19 KiB), eight and six blocks a WGP where two stages allowed four
  and three. A 16,384-row pass's scores and output took 1.94 s of each GPU's kernels before, 1.26 s
  after, the same bits.
- **A long prompt's progress** is reported where it was resumed before its first pass (a client
  showed nothing for the first pass, 38 s of a 79K-token prompt in passes of 32768).
- **What a long pass's kernels share.** The attention's output kernel splits a row into dim / 64
  blocks: a kernel before them forms each row's softmax weights and denominators once, in place. The
  HC step takes 32 rows a block (`op_hc_step_rows`), each thread holding its column's mixing
  weights, and forms its 26 wave sums a step of all at a time. Cross-device column gathers use
  vectorized 128-bit cached local loads (`gather_columns_vec4_kernel`, `gather_owned_vec4_kernel`)
  and 64-bit system-scope peer loads. A wave's routed outputs go to their rows in one launch, each
  row's routes added in the wave's order (`Grouped::by_row`), only this device's columns. All of it
  bit for bit; on a 45K prompt each GPU's kernels took 17.65 s before the gathers, the one launch a
  wave and the interleaved sums, and 16.88 s after.
- **A decode step.**
  - Each device runs the step as recorded graphs (engaged after 16 steps), replayed while their
    launches stay the same.
  - On RDNA4, multi-row `Q8_0` `q_a+kv` projections dispatch `gemv_q8_kind` followed by
    `op_norm_tail_parallel_kernel`; uniform-kind `wo_a` groups with per-group input offsets
    dispatch padded single-kind `gemv_q8_kind` (each block reading its own `GemvItem`); `Q8_0`
    `q_b` uses 8 lanes; and `v_dot4` `SlotQ8` covers `IQ3_XXS` (`gate/up` and `down`), `IQ2_S`
    (`down`), and `Q8_0` (`down`).
  - The router writes its routes into page-locked memory, which the host polls.
  - Then, layer by layer:
    1. The misses are requested on every device before any device waits, filled one expert at a
       time across the devices.
    2. The hits' gate and up run while the misses' uploads land. One event stands behind all
       the misses' gates and ups, and one behind all their downs.
    3. The misses' gate and up run, then every expert's down.
  - An evicted slot whose expert the host tier still holds is dropped; any other is written back
    to the host tier after the compute stream passes the point where the slot was last read. Each
    size class keeps up to 32 slots free during passes; between requests `make_room_for_pass`
    counts host-backed copies toward writeback-free room and caps pre-eviction at an eighth of
    active slots so small classes are not half-emptied.
- **What a miss costs.** On two R9700s (PCIe 5.0 x8 each) a decode pass took 22.3 ms + 0.003 ms a
  distinct expert + 0.125 ms a miss (served stamps, 2026-11-02).
- **Engram rows** for a pass's tokens are prefetched before it (§4.2) and gathered at the layers
  that hold a module.
- **Verify passes.** A pass of up to the verify rows can be taken back but for its first few
  (`Engine::rewind`): it keeps the sequence state's counters from before it, and each ratio-2 kv
  source's compressor rows of its tokens. `Engine::verify_rows()` sizes the limit from each
  class's single-wave `pass_limit()` over active slots, and the server refreshes `verify_rows`
  after `lend_spare()` so 6-row verify passes unlock once spare VRAM is lent. A verify pass
  computes every row in every layer, with every token's logits.

### 7.3 Speed

Two R9700s, 125 GiB of RAM, with DSpark:

| Measure | Result |
| --- | --- |
| Decode, a 20K conversation's turns, GSQ-RCO-IQ2_XXS (2026-11-03) | 74-80 tokens/s |
| Decode, the same, UD-IQ1_M (2026-11-03) | 63-71 tokens/s |
| Decode, 55-73K, GSQ-RCO-IQ2_XXS (2026-10-28) | ~57 tokens/s |
| First token, a turn continuing a 20K conversation (2026-11-03) | 0.3-0.6 s |
| First token, a fresh 20K prompt (2026-11-02/03; it varies between sessions) | 11.9-20.8 s |
| First token, a fresh 45K prompt (2026-11-02, before the 2026-11-03 prefill kernels) | 27.5 s |
| A 3-row decode pass on fixed tokens (2026-11-02) | 27.4 ms |
| DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS (`--expert-keep 320`, 60-req agent session, 14–167K, 2026-12-17) | median 73.0 tokens/s (P10–P90 63.8–96.8, peak 101.3; TTFT 1.27 s; 0 MB expert disk reads) |
| Warm 30K prefill, DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS (`--expert-keep 320`, 2026-12-17) | 9.77 s (3,072 tokens/s) |

### 7.4 DSpark

DeepSeek's three-stage block drafter (`mtp.0..2`, Unsloth's Q8_0 GGUF, 7.98 GB) is an optional
file beside the bundle.

**The file.**
- It is pinned like the shards, with its repository and revision.
- It lies in the model's `dspark` directory or in one beside the model's, so a model's
  quantizations share it. `straydog fetch` and `setup` download it.
- Every bundle of the model uses it, whatever its provider and quantization: it only proposes
  and every draft is verified, so no bundle needs a test of its own for its answers; how many
  drafts are kept is what differs.
- Its tensor names are the model's own, so it opens apart from the shards (every tensor
  verifies when taken), and its layout is checked against the model's header.
- Absent, the server runs without it. `DS41_DSPARK=0` leaves it out; `DS41_DRAFTS=0` turns off
  drafting altogether.

**How it drafts.**
- It sits beside the engine that runs the target layers, split over the GPUs as the target is.
- It reads the target's features there (the mean of the hyper-connection copies of those layers'
  inputs) into rings of the last 128 positions.
- Its logits come from the target's head. It only proposes: nothing in it changes what the
  target computes.
- Each pass puts its rows' features in the rings, and a rewind keeps only the rows it keeps. A
  reset empties them, and a checkpoint keeps them with the sequence state, so a draft never
  reads another sequence's features.
- **A sampled reply** (a temperature, nothing cut, no presence penalty: DeepSeek's default)
  gets drafts the head draws from the softmax of its own corrected logits at the request's
  temperature, not their argmax:
  - the device draws (the Gumbel-max trick, noise from a seed each round has, the slot and the
    column), and each slot's Markov features follow the token drawn before it;
  - the device also gives each draw's probability under the softmax it was drawn from (a sum of
    exp over the corrected logits: one more small kernel a slot in the head's graph), and the
    accept rule ([`sampling::accept_drawn`], §6.2) keeps a draft with probability min(1, p/q);
    the corrected logits of a draft the target rejects stay on the device until the rule asks for
    that one row;
  - a draft is then kept with the overlap of the two distributions, 1 - TV(p, q), where an
    argmax is kept with p(argmax) alone;
  - with a cut or a penalty the draft stays the argmax, a point proposal.

**Its VRAM.** Each stage keeps its most used routed experts resident: 48, 28 and 16 of 128 (1.7 of
7.2 GB). The router's bias keeps the others out of a draft's top three. The first 87, 50 and 29 (98% of
its routes) left its acceptance as it was, but what the drafter keeps is the target's expert slots: with
48/28/16 a draft's tokens are kept a little less often (a code reply's 81-82% where 85-89%), and a bundle
short of slots runs faster (UD-IQ2_XXS: code 51.7 to 55.7 tokens/s, five agent turns 26.6 to 25.5 s;
UD-IQ1_M the same within its spread). Where the engine DSpark sits beside has 40 GiB of VRAM or more
(both R9700s), the 1.4 GB more of 87/50/29 is some 3% of the target's slots, and they are kept: on
2026-11-23 (UD-IQ2_XXS, the 11-07 scenarios) an agent turn's drafts gave 2.78 tokens a pass where
48/28/16 gave 2.13 and 1.83, a token's decode 10-24% quicker on all scenes but prose, a prompt's reading
0-5% slower. `DS41_DSPARK_RESIDENT=A,B,C`, or `all`, changes them.

**The width policy** (`drafter::Policy`). After each sampled token the drafter drafts up to five
tokens (matching `dflash.block_size = 5`, ~2.8–3.0 ms), and the policy picks how many a verify
pass checks (up to 6 verify rows: 1 anchor + 5 drafts). It picks the width with the most
expected tokens a millisecond:
- the expected tokens come from the drafter's confidences, calibrated against teacher-forced
  match rates and then against the run's own drafts;
- one-row passes measure the unit cost, and the observed 2–6-row passes scale the cost curve.

A draft costs its milliseconds whatever the round makes of it, so the policy also keeps a running
mean of what its rounds saved. When that mean falls below nothing, drafting pauses for 16 rounds.

The calibration was fitted on 2026-10-24 to six probe prompts. Served drafts are counted against it:
every 4096 drafts tried, the server logs a line "DSpark calibration on served drafts". Per slot and
per tenth of confidence it gives the drafts accepted of those tried, beside the calibration's rate,
with the policy's skill and pass costs then.

### 7.5 Images

The official checkpoint's vision tower and its other image tensors make an optional file beside
the bundle (`DeepSeek-V4.1-Flash-1214-Vision-BF16.gguf` or `DeepSeek-V4.1-Flash-1017-Vision-BF16.gguf`):
- the tower: 32 blocks of 1024, 16 heads, 2D rope, 14-pixel patches;
- the aligner: each 3×3 of patches to one row of 5120;
- the image span's START, NEWLINE and END rows.

`straydog fetch` range-fetches those 306 tensors, each SHA-256 pinned at a pinned revision. The
file is itself pinned. Without it, the model reads no images.

How an image is read:
1. The worker decodes the image (PNG, JPEG, WebP, GIF), sizes it as the reference plans it (at
   least 544×544 pixels' worth, at most 1024 positions) and pads it as Pillow's `ImageOps.pad`
   does, bit for bit.
2. The template renders each image part as a marker of its own. The marker's place in the prompt
   takes the image's span, `START (IMAGE × columns, NEWLINE) × rows END`, with position ids from
   2^31 up made from the image's digest. So a held sequence continues only with the same image.
3. The encoder runs on the first GPU, in the arena a long pass takes from the expert store, with
   FP16 products and F32 sums. The last few images' rows are kept for later turns.
4. A pass routes the span's rows with the image routing bias and gathers no Engram rows there.

## 7a. NemoChonk-Nano-95B-A7B-Preview

The `nemochonk` architecture, served from its GGUF as an on-demand bundle:
- 40 layers: 32 of Gated DeltaProduct linear attention (24 heads, three Householder steps a token, run
  as three Gated DeltaNet steps) and 8 of MQA (16 query heads, one K/V head of 256) with the lightning
  indexer's top-2,048 rows; dense FFNs in 4 layers, none in 8, the rest a latent MoE (512 experts,
  10 used and one shared, `up` and `down` only, clamped squared ReLU) read before its layer's attention;
  three scalar hyper-connection streams.
- Tokenizer: byte-level BPE with the `tekken-num3` pre-tokenizer (numbers in right-aligned groups of
  three) and whole-word lookup; the reply's `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]` and
  `[CALL_ID]` are split by their control-token ids, so the same text written as ordinary tokens stays text.
- Placement: tensor-parallel across all selected GPUs (1, 2, or 4) when all routed experts fit in
  VRAM; falls back to layer-split across GPUs when experts do not fit in VRAM or `--split-mode layer`
  is set, and to single-GPU 3-tier streaming (VRAM slots + pinned RAM + SSD) when one GPU cannot hold
  all experts. Above what VRAM holds for K/V (`--ctx-size 1048576` on 2x 32 GiB) the K/V goes to
  mapped host memory and the indexer keys stay in VRAM.
- Prefill, decode, and speculative decoding: prefill uses fused FP16 WMMA GDP chunk scans and 100%
  GPU-side grouped MXFP4 MoE WMMA with deterministic reduction (no `atomicAdd`). On multi-GPU HIP
  RDNA4, decode repacks Q8_0 weights to 16-row SoA at load time with fused `clamped_relu2`, uses
  3-channel `PartLink` (sharded F32 router overlapped behind attention/shared expert, zero
  `link_sum`), 256-thread GDP decode with single-launch state restore, and zero-barrier wave-per-head
  MQA decode. When a companion MTP drafter GGUF sits beside the model, it loads VRAM-resident with
  captured draft graphs, deferred fused ingest, an in-VRAM Q4_0 SoA shadow draft `lm_head` (used only
  for proposals; verified losslessly by the unmodified Q8_0 trunk), and confidence-gated adaptive
  1–3 drafting (`--draft-max N` or `STRAYDOG_NEMO_MTP_DRAFTS` default `3`,
  `STRAYDOG_NEMO_MTP_ADAPTIVE=0` for fixed width, `--draft-max 0` to disable; prompt-lookup
  verifies up to 4 rows per pass).
- Vision (`nemo_vision`): Pixtral-style 30-layer ViT (`mmproj-F16.gguf`, pinned and fetched by
  `straydog setup` / `straydog fetch` into `mmproj/` or auto-discovered beside the shards;
  `--mmproj` overrides), with 14px patches, 2×2 spatial `PatchMerger` (`28px` cells, longest edge
  capped at 1,540px via float32 bicubic resampling), 2D interleaved-frequency RoPE (`pos_h` even /
  `pos_w` odd theta exponents), SwiGLU FFN, 2-layer tanh-GELU projector, `[IMG_BREAK]` row breaks,
  and trailing `[IMG_END]`. Weights remain memory-mapped on host (0 permanent VRAM) and stream
  layer-by-layer onto GPU 0 reusing idle prefill workspace buffers so even max-resolution
  1,540×1,540 images (12,100 patches, 3,079 visual tokens) run on 2× 32 GiB GPUs alongside
  VRAM-resident MTP without OOM (~0.38 s for ~430-token photos, ~4.3 s at 1,540×1,540).
- Measured on 2x R9700 (`UD-Q4_K_XL`, 2026-12-23, context 262,144, auto batch 3,072): without MTP
  (57.6/61.0 GiB), 16K prefill 6,027 tok/s (2K / 64K / 128K: 6,226 / 5,931 / 5,657 tok/s) and raw
  decode 143.9–145.9 tok/s (6-prompt greedy average 145.2 tok/s; `top_p=0.95` sampling 138.6 tok/s);
  with VRAM-resident adaptive MTP (60.6/61.0 GiB including Q4_0 shadow draft head, 7/7 exact greedy
  parity verified), decode 192.4–237.2 tok/s across code/JSON/prose/multi-turn prompts (6-prompt
  greedy average 206.1 tok/s; 7-prompt average with `top_p=0.95` sampling 202.0 tok/s; prompt-repeat
  lookup 272.4 tok/s) and 16K prefill 5,709 tok/s.

## 8. Qwen3.8-Flash-Next

Qwen3.8-Flash-Next is served from eight pinned bundles: Unsloth's UD-IQ3_XXS, UD-IQ2_XS, UD-IQ1_M and
UD-IQ1_S (Dynamic V3.1; three or four shards, the first holding the metadata alone, the last the engram table,
which UD-IQ1_S, UD-IQ1_M and UD-IQ2_XS share), offered first, and ISTA-DASLab's GSQ-RCO IQ3_S, IQ3_XXS, IQ2_XS
and Q2_0, two shards each. Unsloth's keep their attention in Q5_K/Q6_K and their shared experts and SSM output in
Q8_0: about 1.2 GB more read each token than ISTA-DASLab's bundle of the same size, about 1.1 ms on two R9700s. They
come with the tokenizer and template files of the official release, and optionally with its MTP drafter.
An Unsloth bundle reads its engram (PLE) table from its own last shard (IQ4_NL) unless `--engram`
(`STRAYDOG_ENGRAM`) names one of Unsloth's engram files (BF16, Q8_0, Q5_1: one tensor in a file of its
own, pinned like the shards), in the bundle's directory or an `engram` directory beside it, read in the
last shard's place (`bundle::table_in`); without its shard, the most exact file there. Q5_1 rows decode on the host like the others.
`straydog fetch-mtp` builds the drafter from the official tensors, byte for byte the pinned file.
Its experts are quantized to Q2_0, which changes only how many drafts are accepted.

Its regression oracle is the pinned GPU generations (`straydog-engine/tests/model_gpu.rs`). For
each placement it pins every request's greedy tokens, metrics, logits and final hidden state, bit
for bit. A deliberate numerical change is checked against an F32-GEMM run, then pinned anew
(`STRAYDOG_GOLDEN_UPDATE=1`).

**Placement.**
- **Two R9700s:** they hold the weights of every bundle with every layer in parts (below), with the
  K/V in host memory at 262144 tokens.
- **Smaller budgets:** host K/V and a smaller prefill batch come first, then partial residency.
  What a budget must hold for it is the placement's own arithmetic (`model::partial_slot_bytes`):
  the device's workspaces, the recurrent state, the prefill rows, the K/V stage and the pinned dense
  weights, 4.1 GiB in all for IQ2_XS at 262144 tokens; `straydog setup` counts with the same
  function, and what is over goes to the expert slots.
- **Partial residency:** the CPU computes experts beyond VRAM from the host tier. Which
  experts run where depends on timing, so decode is not bit-reproducible from run to run.
  The PLE and output-head operands join the authenticated load before the expert pool is sized,
  so those fixed dense weights are counted before the pool takes the remaining VRAM.
  - On a CPU with AVX-512 and VBMI, or AVX2, the activations are rounded to 8-bit integers (gate and up: one scale a 256-value block;
    down: one a 64-value block) and the products summed exactly in integers, then scaled in F32 a block (`gpu/cpu_int8.hpp`), as
    the GPU's GEMVs already round theirs. IQ2_XXS's grid rows hold only 8, 25 and 43, so all 256 rows fit in eight registers as
    2-bit codes and a block's rows are looked up there; Q2_0's codes come out of one GFNI affine transform where the CPU has it.
    Where the CPU has VNNI (AVX512-VNNI with the AVX-512 kernels: Intel's 10th and 11th generation, Zen 4 and 5; AVX-VNNI with the
    AVX2 kernels: Intel's 12th generation on, Zen 5), one vpdpwssd takes an IQ2 chunk's scaled pair sums and their add, and one
    vpdpbusd a Q2_0 row's products, their sums and its bias: the same integers (a pair of products stays under 2^15). On the 7500F,
    six threads, IQ2_XXS layers: cold 35.5-38.3 -> 33.7 us a route, hot 29.9 -> 27.3; one thread, the down 34.1 -> 27.5 us. Served at
    5.5 GiB, one build with VNNI off and on, two pairs: the CPU's time a token 8.7 / 8.2 -> 8.2 / 7.8 ms, 49.5 / 50.3 -> 50.3 /
    50.9 tok/s. The 7500F has no AVX-VNNI; the AVX2 kernels' integers with it were checked there with the same instructions' EVEX
    forms (44 -> 42 us a route held to AVX2). A
    row's accumulators stay in registers (an array of them went to memory, four 512-bit stores a block). Ryzen 5 7500F, Qwen3.8
    UD-IQ1_S, a route with the experts cold, F32 -> Q8: on six threads 48.0 -> 35.2 us on its IQ2_XXS layers and 46.0 -> 36.9 us on
    its IQ2_S layers; on one thread 226 -> 168 and 209 -> 165 us. Teacher-forced on six prompts, the KL against an F32 run is 0.0022 (two F32 runs differ by
    0.0009). The AVX2 kernels (Intel's 12th to 14th generation, Zen 3) compute the same lanes in two 256-bit halves, so the same
    bits. They read a block's grid rows, sign masks (a 64-bit mask a sign field, from a table) and scales straight from its bytes, with
    no prepared block written and read back. On the 7500F held to AVX2 (`STRAYDOG_CPU_AVX512=0`), six threads, cold: 73.7 -> 47.4 us
    (IQ2_XXS layers), 84.9 -> 59.0 us (IQ2_S), the down alone 18.7 -> 10.0 (one thread 93 -> 32); served at 5.5 GiB, 42.1 -> 48.4
    tok/s. Formats
    without integer kernels, and CPUs without AVX2, keep F32; `STRAYDOG_CPU_INT8=0` keeps it everywhere.
    When speculative verification or prefill routes 3 or 4 activations to the same CPU expert (`gpu/cpu_int8.hpp`,
    `sd_cpu_rows_int8_multi`), 3-row (`triple`) and 4-row (`quad`) INT8 kernels read and unpack each quantized weight block
    once across all active rows for `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, and `IQ2_S` (AVX-512 and AVX2) and `Q4_K`, `Q5_K`,
    `Q6_K`, and `IQ4_NL` (AVX2), preserving 0-ULP bit-identity against single-row and pair kernels across all ISA dispatch
    levels (including VEX-encoded `_mm256_dpbusd_avx_epi32` on AVX-VNNI CPUs).
  - **E2 continuous batching & 64-row verification (`qwen4exp`).** Both Qwen4 and Qwen3.8 share
    multi-slot batched prefill and 64-row E2 continuous-batch verification
    (`Shape::verify_max_rows() == 64`, per-slot verify cap `<= 8` for Qwen3.8 and `<= 14` for
    Qwen4, `e2_verify_rows_for` TP=2 MoE workspace-fit clamping, zero-extra-VRAM `row_base` merge
    chunking in `qsa_attention_rows_batch`, and clean E1 fallback when `--batch-size < 8`).
  - **Output-head LoRA (`qwen4exp`).** `--lora` / `--lora-scaled` adapters targeting `output.weight` (`head_lora.rs`,
    total merged rank `<= 64`, `<= 64 MiB` per device; any other site is refused) are concatenated along rank with
    `strength * alpha / rank` pre-multiplied into `A_scaled [rank, hidden]` (F32) and `B` transposed to coalesced
    `B_T [rank, vocab]` (F16 when all adapters store F16 `lora_b`, else F32). `apply_head_lora` (`gpu/verify_span.hpp`)
    runs a 0-ULP batch-invariant reduction (`head_lora_a_kernel`, with `SD_KERNEL_ACQUIRE` for direct-link 2-GPU reads)
    followed by a 1D `head_lora_b_kernel<B_F16, STEPS>` reading each `B_T` element once across `1..=8` rows, wired into
    `output_head` (including `extras`, `top_k`, and `confidence`), `output_head_split`, `decode_head`, and `dflash2_head`
    (single and split); unfused fallback prefill/decode paths fail closed when a head LoRA is attached. On two-GPU split
    heads, the head-owning GPU holds full `B_T` while GPU 0 holds the lower slice `B_T[:, 0..split)` (`Group::attach_head_lora`),
    and both devices must match in rank or fail closed. Placement and `Group::pin_lack_model_for` account for
    `@head_lora:b` (split half on GPU 0) and `@head_lora:at` (replicated on GPU 0) before sizing expert slots;
    `sd_set_head_lora` validates, allocates, and uploads atomically before swapping, drops cached `output-head*` graphs,
    and includes `(a, b, t)` in `output_head` graph dependencies.
  - **Reduced draft vocabulary & DFlash2 width policy (`qwen4exp`).** Because >93–99.9% of Qwen4/Qwen3.8 Japanese/CJK
    tokens sit past `QWEN4_DRAFT_ROWS` (`65,536` on multi-GPU split heads, `32,768` on single-GPU Qwen4) and `DRAFT_ROWS`
    (`100,000`), `Model::init_seeded_draft_vocabulary` pre-seeds kana, Japanese punctuation, single-char CJK, and lowest-ID
    multi-char CJK tokens (`12,288` on HIP leaving `4,096` dynamic slots; `16,384` on CUDA leaving `8,192`) for both MTP
    and DFlash2 across Qwen4 and Qwen3.8, leaving half the dynamic capacity free on overflow reset to avoid thrashing.
    `sd_draft_vocabulary` commits `draft_rows` only after VRAM budget checks and allocations succeed so budget-exceeded
    fallback cleanly preserves full-vocabulary drafting. `dflash2::Policy` skips the cold first draft pass (`draft_warmed`),
    separates pure verify latency `ema_ms[0..=7]` from the already-spent drafter sunk cost `draft_ema_ms` so the linear
    regression slope is unskewed and `choose_drafts` minimizes `(draft_ema_ms + verify_ms(k)) / (1 + E[accepted(k)])`, and
    scales its unprofitable-pause threshold proportionally to `draft_ema_ms`.
  - A prompt batch streams each expert the slots do not hold over the bus, whatever its rows; the CPU computes a route at a time.
    So the experts with the fewest rows go to the CPU (`prompt_cpu_share`, `gpu/resident_moe.hpp`): while the bus streams the rest,
    the CPU computes their routes from the batch's rows (copied back as the experts go the other way), and their results reach their
    routes' output rows after the GPU's GEMMs. It takes them while its time for their routes stays under a share of the GPU's for
    what is left, each cost measured in the last batches; the share moves each batch toward the CPU finishing at nine tenths of
    the GPU's time. On a layer whose banks are not page-locked the CPU's workers first gather each streamed expert into pinned
    memory, and its own routes wait behind those gathers on the same workers: there an expert goes to the CPU only when its
    routes cost less than its gather (measured). On the R9700 at 5.5 GiB in a 40 GiB memory scope (27 of 48 layers locked), two
    runs each: 2,100 tokens 2407 / 2228 -> 2048 / 2066 ms, 4,158 tokens 3428 / 3353 -> 3080 / 3059, 10,611 tokens 7566 / 7615 ->
    6538 / 6688. Which experts go where depends on timing, so a partially resident prompt is not bit-reproducible from run to
    run either; `STRAYDOG_PROMPT_CPU=0` (or `Model::prompt_share(false)`, as the golden test does) streams them all. Radeon AI PRO
    R9700 (PCIe 5.0 x16) beside a Ryzen 5 7500F, Qwen3.8 UD-IQ1_S at 5.5 GiB, two runs each: a 2,101-token prompt 2183 / 2087 ->
    1717 / 1711 ms, 2,397 tokens 2081 / 2088 -> 1714 / 1703, 3,394 tokens 2393 / 2395 -> 2119 / 2131 (a third of the streamed
    experts left, 22,600-25,600 routes to the CPU). A narrower bus (a PCIe 4.0 x8 card) makes a streamed expert dearer, and the
    CPU's share larger.
    A streamed expert's cost is learned only on layers whose streamed experts all go by DMA (a gathered layer's time is its gathers'
    too), and one batch moves a learned cost by at most half or double: one prompt whose gathers met a cold drive no longer hands the
    next batch to the CPU.
  - A batch of 1,536 rows or more gathers the next layer's experts ahead: when a layer has queued its
    streamed chunks, a thread of the CPU's workers gathers the experts the next layer's slots and tier do not hold, those the last
    batch through it routed to, into a page-locked mirror of their own, and that layer copies them from it by DMA. On by default on
    Windows (`STRAYDOG_PREGATHER=0` turns it off), off elsewhere (`=1` turns it on): on an RTX 5070 Ti at 5.5 GiB (Qwen3.8 UD-IQ1_S) a
    2,127-token continuation took 2.32 -> 2.00 s, 765 tokens the same; on an R9700 with 19 of 48 layers gathered, 2,127 tokens took
    1.94 -> 2.13 s. The bytes the GEMMs read are the banks', so the same bits.
  - A long prompt can borrow expert-slot VRAM to widen its batches, up to 4096 rows. On one GPU
    the threshold is the smaller of 1536 new tokens and two original batches; the cache then
    gives way to the staging pool. With several GPUs the threshold is 65536 new tokens: each
    device keeps the cache that fits beside its wider workspaces, and the smallest supported
    batch limits the group. A batch already at 4096 rows skips borrowing. Completion and
    cancellation run the same workspace/cache restoration path; the restored pool uses what
    fits at that point.
  - Two NVIDIA GPUs with 40 to 48 GiB of budget in all (two 24 GB cards) read a partially resident model in batches of 4096 rows from the
    start, not 1024 (a batch given is taken as it is, and 48 GiB and more keep 2048). Each batch streams again the experts the slots do not
    hold, whatever its rows: a read of 32K tokens at 1024 rows brought some 95,000 experts over the bus and sent 196,000 routes to the CPU.
    Borrowing the workspaces for the read (the paragraph above, from 65536 new tokens) frees and fills both devices' slots again at its start
    and its end, 2.1 and 1.1 to 1.4 s on these cards (a 32K read from 1024-row batches that borrowed at 4096: 19.1 s, 15.9 of them reading).
    The workspaces of 4096 rows take 0.8 GiB a GPU from the slots (3% fewer: 15,857 slots against 16,336); the code scenario decodes at
    84 to 89 tok/s with them, 81 to 88 without. Two RTX 4090s, IQ3_S, 262144 context, a new prompt, first token: 8K 6.4 s -> 4.4, 32K 24.3 s
    -> 15.3 (the server held to 40 CPUs).
  - From a batch of 2048 rows, on NVIDIA GPUs, a layer asks for its prestaged experts before its router has run (`prestage_issue`,
    gpu/hybrid_slots.hpp): of the experts its slots do not hold, those the last batch through the layer used (`ResidentMoe::last_counts`;
    the cache's scores for the first batch), up to the device's prestage slots, are copied from the layer's page-locked bank on the copy
    stream, beside the layer's dense work, which at 4096 rows takes 11 ms of a DeltaNet layer's 25 and the bus 13 ms of it (25 GB/s of its
    32). The prestage slots are staging slots past the chunks' two buffers: 192, or a quarter more than the experts a device's layers
    have beyond its slots, from 32 (the second GPU, whose 14 layers have a few each, takes 32); `STRAYDOG_PRESTAGE` names another count,
    0 for none. The GEMMs of the experts the batch then needs among them wait for their copies and for nothing else, are queued after the
    resident ones, and are the tiles of the same kernels over the same bytes; the rest stream in chunks as before and the CPU takes its
    cheapest routes of those. A 32K read at 4096 rows on a RTX 4090 pair: a layer of the first GPU had 120 experts streamed over 17.2 ms
    (14 GB/s, the chunks waiting for the GEMMs) and 277 routes on the CPU; it asks for 152 ahead, needs 146 of them, streams 15 and sends 93
    routes to the CPU, and takes 25 ms instead of 29. The CPU's rows (42 MB at 4096 rows) are copied to the host on a stream of their own
    on CUDA: ahead of the GEMMs on the device's stream they held them 2 ms a layer.
  - A partially resident read on two NVIDIA GPUs takes different batches on the two at once (`Model::prefill_overlapped`; a CUDA build,
    a text prompt, two or more batches between checkpoints). The first device runs
    a batch's embeddings, PLE layer and layers up to the split on the main thread and returns the batch's rows to the host; a thread of
    its own gives them to the second device (`Backend::prefill_layers` with the rows as input), which runs the rest of the layers and the
    MTP layer's pairs from the rows it returns (`mtp_prompt_pairs`: the pairs and the batches of 512 of `mtp_prompt_batched`) while the first
    device already has the next batch; one batch waits between them. The two devices share nothing: no peer copy and no stream, the
    hand-off is host memory (168 MB a 4096-row batch each way), each device runs its layers in order one batch at a time, and each batch's
    kernels, rows and sums are the serial path's. A checkpoint of the plan, the end of the read, a cancellation (taken between batches)
    and a last batch of one row (the decode path's) drain it first: the second device finishes every batch given it, and the serial code
    runs. The CPU's experts are one engine for both devices' threads, whose calls take turns (`Engine::call_lock`). Two RTX 4090s, split
    0..26 | 26..48, a new 32K prompt: 12.4 s -> 8.6 and 8.5 (server, MTP, CPU routes on; 7.5 and 7.4 with the two reused buffers, the MTP layer's pairs
    from the second device's own rows and the exact scan below), the read of 32,000 tokens in the example 11.7 ->
    8.2 s with `STRAYDOG_PROMPT_CPU=0`, where its first logits, 8K and 32K prompts, are byte for byte those of the serial read.
  - An arriving request can interrupt startup before any expert slots are filled. When the
    selected devices have positive cache capacity but no occupied slots, prefill observes at
    least one batch of routing and fills the cache once if more tokens remain and the request
    has not been cancelled. Later batches can reuse those experts. A cache already holding
    any experts keeps its existing policy, as does a staging-only pool with no cache capacity.
  - Its host K/V starts at 32768 positions and doubles as a sequence reaches them (`sd_kv_grow`):
    page-locked at once, the whole 262144 would take 12 GiB from what the expert banks need. The
    indexers hold the whole context from the start and are laid out anew in place. A parked
    sequence does not survive a growth; the live one and its checkpoints do.
  - A K/V in VRAM (the whole context's, in FP16 terms, fits a quarter of the budget) starts at the same 32768 positions after the placement's gates,
    which count it at the whole context (so every placement that starts grows to the whole context), and grows by doubling the same way, on the
    device: a layer's new K/V is allocated beside its old one, the old one's positions are copied on the device, and the old is released. What
    the K/V does not use is expert slots: the pool is made after the K/V is placed, so a short conversation has them all, and a growth releases
    the pool and makes it again at what fits (`Backend::grow_kv`), so the K/V takes its bytes from the slots for good (a slot is 1.95 MiB of IQ3_S
    experts, and 125 positions of Qwen3.8-Flash-Next's thirteen layers in Q8_0, their indexers and scratch included, take one). The pool's experts are read again from their scores before the
    request goes on: the growth's seconds are in the request's `kv_growth_seconds` and in one log line, with the slots before and after. A device that
    has no VRAM for the longer K/V refuses the request (`KV_NO_VRAM`, not fatal) with every layer sound at the size it has. `STRAYDOG_KV_START=N` starts
    at N positions (0: the whole context, no growth), to measure a growth against a K/V that has its room. Qwen3.8-Flash-Next UD-IQ3_XXS with
    its MTP drafter on one R9700 at `--vram 26` (the thirteen layers' K/V of 262144 positions, counted in FP16, fit a quarter of the budget from
    26 GiB up), context 262144: 10,996 slots at the start against 9,185 with the whole context's K/V; the same 900-token request five times to
    one server, two servers each, requests 2 to 5: 92.3 tok/s (89.1-95.5) against 85.7 (80.3-90.0), 32-37 routes a token on the CPU against 55-69;
    a growth with the slots filled took 1.19 s from 32768 to 65536 positions (265 slots), 1.17 s to 131072 (515) and 1.26 s to 262144 (1,035),
    twice over, and the K/V and the first logits are the same bytes as the whole context's (`STRAYDOG_PROMPT_CPU=0`, which makes a prompt's read
    deterministic: 8K and 95K prompts, a conversation of five turns to 140K tokens through the three growths, the state digests of
    tests/kv_growth_vram_gpu.rs, two R9700s with their layers split as well).
  - The page locks give way to the K/V: they are an optimisation of the CPU's experts, and a conversation's K/V is not. A growth that
    the memory refuses (`KV_NO_MEMORY`) ends the locking behind ready if it is under way, takes locked layers back newest first
    (`Model::give_back`: as many as their bytes cover what the memory available lacks, and at least one), and asks again; only with
    no layer left does the request fail. A layer given back is taken out of the assist (its plan reads the bank in place no more, the
    layers' graphs that held the view are captured anew), its banks are unregistered, and the CPU's experts and the slots read it as
    they read any layer that is not locked. One line in the log says what was given. The locking leaves room: before each layer's turn
    it looks at the memory available then and stops, saying why, when the layer would leave less than the plan's margin and the K/V
    that the context's first 64K tokens have yet to grow; past 64K the give-back covers it. The copies of a parked sequence's positions
    (pageable, charged to the commit like the locks) ask for room the same way, and where there is none even with every layer given back
    the sequence is not kept: the request runs without it, where an allocation that fails in a Rust `vec!` would end the process.
  - Page-locked banks let the GPU take some of a layer's absent experts over the bus (`assist`). On
    CUDA a kernel first copies them into VRAM's staging slots with every thread at once
    (`hybrid_stage_assist`), two a layer: read in place they outlast the CPU's. At
    --vram 5 on 62 GiB with 41 layers locked (RTX 5070 Ti): 38.1 tokens/s with none, 35.2 with two
    read in place, 42.8 with two staged.
    The copy runs on a stream of its own, forked after the layer's tick (an event pair joins it back, inside the layer's graph), beside the
    launch of the resident routes' gate and up and the shared expert's; once it is joined a second launch does the staged routes' gate and up
    (`ExpertGemv::only`, 1 resident, 2 staged: each route's tiles are the same in either launch), and the products and down follow for all
    the routes. The layer then takes the longer of the copy and the resident gate and up, plus the staged experts' compute, where the copy
    came first and the resident experts after it. DS41_PROFILE containing `so0` keeps the copy first in the device's stream, `so2` runs the
    resident routes' down beside the copy too (two launches more a layer); DS41_PROFILE=hc holds the overlapped layer's outputs against one
    launch for all its routes, in the same pass.
    How many a layer is given (the level: 0 to 2 on CUDA, 0 to 4 on HIP) is the engine's to choose by
    measuring (`assist.rs`), since it depends on the machine's PCIe link, CPU and VRAM. A round times
    32 decode passes of one row at the level in force and 16 at each other (0, 1, 2 on CUDA; 0, 2, 4
    on HIP), the layers' wall time as `step: layers` has it, every 2048 decode tokens and at a request
    that begins after more; a level takes over only if 2% faster and by more than twice the standard
    error of the difference of the windows' means (passes vary by a quarter, and the log line gives
    each level's mean ± its error). A speculating model leaves its
    drafts out of a round's passes so that each has one row. The level is carried by the layers'
    captured graphs (`hybrid_assist` is passed to their kernels by value): a change drops the hybrid
    layer graphs of decode and of verification (`hybrid_set_assist`) and the next pass captures them
    again. With no layer page-locked nothing is measured. The level is in the request line.
  - With less host memory than twice the banks, the PLE table's row cache is 1 GiB: a token reads
    few rows and hundreds of experts.
  - With no bank page-locked the workers hint a layer's absent experts as they learn its routes
    (`sd_cpu_read_ahead`), since a row's page fault holds up every thread. Touching the pages first
    gains nothing. Only experts unread for 64 tokens are hinted: 15% of the routes, and 98-100% of
    the misses of an LRU of 15 to 27 GiB in a 5592-token trace. A fixed set of the hottest experts
    would miss more than the LRU (47 misses a token against 18, at 23 GiB). IQ3_S on 29 GiB of RAM,
    after a dozen requests: at 6 GiB of VRAM 18 -> 22 tokens/s. Some 20 MB a token still comes from
    the drive. A machine that locks banks sends none.
  - On Windows the worker asks for a working set of what its share of host memory leaves
    (`host::keep_resident`): pages trimmed from it come back one fault at a time under the CPU's
    expert threads.
  - Measured at --vram 5, 262144 tokens, 32 GiB of RAM simulated (26 GiB free) on an RTX 5070 Ti and
    a Ryzen 7 9700X (2026-10-31): 30-33 tokens/s on one topic once warm, about 60 us a CPU route
    (AVX-512, eight threads) and 310 routes a token. A change of topic reads the experts it finds
    missing from the drive, which holds it near 15-25 tokens/s until they are in memory.

**Long-context prefill.**
- Every fourth layer attends sparsely: an indexer scores the prompt's 4-token blocks, and each
  token attends the keys of its 512 best complete blocks and of its own incomplete block.
- A prompt is prefilled in batches, split into 256-row chunks for the indexer.
- With FP16 GEMM on RDNA4, a batch's attention runs at once. In a span that starts below 8192
  tokens, groups of 16 tokens walk the union of their selected blocks, so each key and value is
  read once per group (`qsa_flash_wmma`). From there each token attends its own selection
  (`qsa_prompt_attention`, K/V in the device's memory): a workgroup is a token and a K/V head, its
  four waves take every fourth tile of 16 keys with an online softmax each (merged at the end),
  the K rows go from memory into the WMMA operands and the V rows through the wave's own LDS, so
  no wave waits for another. The union saved less than its walk cost: 16 tokens' 8.2K selected
  blocks are a union of 1.6K (32K tokens), 2.1K (95K) or 2.3K (242K) blocks, 40% of them selected
  by one token at 242K, and a group's tiles of loads, staging and barriers took 71 us a token (both
  GPUs, 13 layers) at 242K, a quarter of it the global loads. The same FP16 keys, values, queries
  and probabilities, F32 sums in another order. Two R9700s, UD-IQ3_XXS, MTP, 262144 context, batch
  2048: the attention 75 us a token (flash 71, union 3, marks 1) to 19.6; a fresh 242K read 64.7 s
  to 58.8 s, 95K 22.3 s to 20.6 s, 32K 8.07 s to 7.82 s. The pinned generations' prompts end
  before 5.3K, so they keep their bits.
- On CUDA from sm_80, over Q8_0 K/V, each token attends its own selection on the tensor cores (`qsa_flash_mma`,
  `gpu/sparse_attention_compute.hpp`; `STRAYDOG_QSA_MMA=0` keeps `qsa_flash_wide`, as do FP16 K/V and HIP). It is
  `qsa_prompt_attention`'s design with mma.sync m16n8k16:
  - A block is a token and a K/V head. Each of its four warps takes every fourth tile of 16 selected keys, all 256 dimensions,
    with its own online softmax, and the warps merge at the end in warp order, so the result does not depend on timing.
  - The twelve query heads are the M = 16 rows, four of them zeros.
  - For S = Q K^T a lane reads 64 consecutive bytes of a key row, its B operand for all 16 k-steps. The dimensions of k-step s
    are 64 q + 4 s + 0..3 for the lane quad's q, and the queries are permuted the same way.
  - For O += P V, S's C fragments are P's A fragment. A lane reads 32 consecutive bytes of each of its four key rows, so n-tile j
    of the output holds the dimensions 32 n + j.
  - Q8_0 becomes FP16 as on RDNA4: the int8 + 128 behind 0x64 is the half 1024 + b + 128, minus 1152 exactly, times the scale.
  - 230 registers on sm_120, no stack; the K/V rows go from memory straight into the operands, with no staging in shared memory.

  Numerics: the same FP16 keys, values, queries and probabilities as RDNA4's, with F32 softmax and sums, so not
  `qsa_flash_wide`'s bits.
  - A layer's output against the F32 kernel's: RMS 2.7-3.2e-4, the worst head's row 4.0-4.8e-4, FP16's rounding.
  - The first logits after 8192- and 32768-token prompts (GSQ IQ2_XS, RTX 5070 Ti, the prefill example, each kernel in a process of
    its own) against the F32 kernel: KL 1.27e-3 and 2.16e-3, the largest logit difference 0.58 and 0.83, the same first token. Two
    runs of either kernel are bit for bit the same.
  - The FP16 operands widen what reaches them a few F32 bits apart. The chunked DeltaNet scan's first logits against the token scan's
    (3001 tokens, UD-IQ1_S, one GPU) are KL 1.73e-3 apart under this kernel and 8.6e-4 under the F32 one, while the token scan under
    the two kernels differs by 2.8e-5 (tests/chunked_scan_gpu.rs holds the first to four times the second).
  - On Windows the switch must be set before the process starts. A Rust `std::env::set_var` inside the process does not reach the
    engine's `std::getenv` (the C runtime reads its own copy of the environment), and an earlier measurement that flipped it in the
    process compared the kernel with itself.

  Why the F32 kernel was slow: it ran F32 SIMT at 10-11 TFLOP/s on an RTX 5070 Ti, with 128 registers (two blocks an SM) and
  three block barriers per 64 keys. With its reads and its products both left out it still took 2.45 ms of 10.1.

  Measured:
  - One layer of 4096 rows at position 98304, P = 2: RTX 5070 Ti 9.3-10.2 ms -> 2.5-2.7 ms; RTX 3090 16.0-17.1 -> 3.0-4.4
    (selections shared by 16 tokens, random, or the most recent).
  - An RTX 5070 Ti's 32K read: the attention phase 1943.9 ms -> 503.8 ms.
  - Two RTX 3090 served, the switch alone: a 32K read 1.7-1.9 s shorter, a 100K read 4.1-4.6 s shorter.

  What did not help: prefetching the next tile's rows to L2 made it slower (2.55 -> 3.49 ms).
- In parts the two devices share the indexer (a span's chunks of 256 rows in turn), and from 8192
  tokens a device attends its own chunks' tokens in the chunk loop, from the selection it made, and
  sends the selected blocks (`qsa_send_blocks`) into the other's inbox. The other's chunks it
  normalizes the queries of into the place of their attended values (`write_attention_kv` reads only
  the keys and values) and attends after the span's one signal and wait, from the block numbers it
  received, in one launch of the span's chunks of the other (`qsa_prompt_attention<..., Received>`):
  the selection list is rebuilt in the order the indexer wrote it (the selected blocks in block order,
  four positions each, then the incomplete block's), so every sum is the one the device's own kernel
  makes and the two paths give the same bits as one device selecting every chunk. The attended
  values replace the queries in place: a workgroup reads its token's queries before it writes its
  values, and no two share a token and K/V head.
- From 6144 complete blocks (24576 tokens), in a span where each token attends its own selection, an
  RDNA4 chunk's indexer makes its selection from FP16 matrix products with a provable bound
  (`qsa_interval.hpp`) and selects the very blocks the exact kernels do, in the same order and with
  the same ties. The exact scores (128 columns of F32 fused multiply-adds for each block and head,
  `qsa_block_scores_tiled`) took 27.7 us a prompt token of a 242K read (both GPUs, 13 layers) and
  the selection of the best 512 (`qsa_select_rows`) 13.3: 41.0 in all, 11.1 now.
  - A block's four heads are WMMA products of the keys and queries rounded to FP16 (F32 sums), their
    positive parts added. With h the rounding and r its residual (exact in F32), the exact score of
    a head differs from the product of the rounded operands by at most |h(k)||r(q)| + |r(k)||h(q)| +
    |r(k)||r(q)| (Cauchy-Schwarz) and by 2^-15 |h(k)||h(q)| for the F32 sums (the matrix unit's
    accumulation measured at 4e-8 to 8e-8 of it), and the positive part is 1-Lipschitz, so a score
    lies within d = |h(k)| (M + 2^-15 N) + |r(k)| (N + M) of the matrix unit's (N and M the heads'
    norms of the rounded queries and their residuals; norms taken up, the whole 2% over). No
    distribution is assumed: elements under FP16's smallest normal count as zero, and an element
    beyond FP16 or not a number leaves its row to the exact kernels. On a 242K prompt's indexer |a -
    e| reaches 0.10 to 0.16 of d, and d is some 2e-4 of the product of the norms.
  - With L = a - d and U = a + d, the 512th largest L is at most the 512th best exact score T and
    the 512th largest U at least it: blocks with L above the second are certainly selected, those
    with U below the first certainly not, and the rest (the band, 45 blocks a row on average and 96
    at most, in 3066 sampled rows of the 95K and 242K reads past 48K tokens) are scored exactly from
    an F32 copy of the keys in the exact kernel's order of operations. T is the (512 - certain)th of
    the band, ties take the earliest blocks and the selection is listed in block order, as
    `qsa_select_rows` lists it.
  - The 512th largest bounds need every block's interval, which would be as large as the exact
    scores to keep. A sample of one block in 32 (scored the same way) gives a threshold at about the
    1000th best score instead; the scan (`qsa_iv_scan`: a workgroup of 8 waves, 128 rows, tiles of
    64 blocks staged as FP16, the keys' loads in flight) keeps as a bit and a score the blocks whose
    upper bound reaches it with the chunk's largest interval taken off (1135 a row on average, 1770
    at most of the sampled rows), and the selection (`qsa_iv_select`: a workgroup a row) checks that
    512 blocks certainly reach the threshold. A row where that fails or that has more than 2048
    candidates (203 of the 3.8 million rows scored in the 32K, 95K and 242K reads, 190 of them with
    2049 to 2332), a band over 512 or an operand beyond FP16 is left to the exact kernels, which run
    for the chunk and leave all but those rows: the time of the exact kernels, not another result.
    Nothing waits for the host.
  - The F32 copy of the keys and their norms (`qsa_iv_keys`) live in the attention scratch, which
    nothing else holds while the tokens attend their own selections, and a layer's chunks in a row
    take up from the blocks the one before left there.
  - Two Radeon AI PRO R9700, UD-IQ3_XXS, MTP, 262144 context, in one session, the old and the new
    kernels alternating: a fresh 242K read at batch 2048 53.53 s to 49.87 s, at batch 4096 50.02 s
    to 46.34 s, 95K 19.73 s to 19.27 s (batch 2048), 32K unchanged; the bits are the same in every
    arm. The scan runs at about 105 TFLOPS of FP16 where the matrix unit gives 170 in a loop of its
    own: its 235 registers leave one workgroup of 8 waves to a workgroup processor, and a micro-
    benchmark finds a SIMD's vector work not overlapping its matrix products.
- With host K/V, a layer's prefix is staged in VRAM for its batch, copied on a stream of its own
  while the layers before it compute.
- Past the stage's positions (a 64th of the budget, grown into what the slots leave: some 45K at 6 GiB),
  a qsa_flash batch copies only the union of its tokens' selected blocks into the stage and renumbers
  the selections to it (`qsa_attention_gathered`): the same keys in the same order, so the same bits,
  where each token read its 2052 rows over the bus before (RTX 5070 Ti, 52K tokens: 119.4 s to 61.0 s).
  As many tokens at a time as the union fits for; the host reads the union's size, so a layer split in
  parts keeps reading host memory. RDNA4's batched attention gathers its span's union the same way, its
  groups reading their blocks at their places in the stage (and as many groups at a time as it fits for).
- The K/V holds FP16 values (`kv_t`): a plane's row of a position is 256 halves, half the bytes of
  F32 in VRAM, in host memory, in the stage and its mirrors (which then hold twice the positions),
  and in a sequence's saved positions. The flash rounded keys and values to FP16 already, so a
  prompt reads the same values; decode and verification read the rounded ones (KL against F32
  replies 3.6e-4 to 6.6e-4 at 8K to 95K, §Numerics in the README).
- A DeltaNet layer's scan (`delta_split_sequence`) gives each column of a head's state eight lanes
  and a block 32 columns, four blocks a head (the columns are independent), and stages 16 tokens'
  q, k, v, decay and beta in LDS a barrier at a time; its sums are explicit FMAs in the order the
  one-block-a-head scan compiled to, the same bits at 1.9x its speed.
- A partially resident layer's prompt batch on CUDA queues its resident experts' and its shared expert's GEMMs before the host knows the routing
  (`grouped_expert_prefill`): the device builds their tile list and the groups' first rows from the counts
  (`moe_device_tiles_cuda`: the groups that have weights, which are the layer's resident experts, the shared expert's tiles its own), the GEMMs run over
  the most tiles there can be and the blocks past the built count leave, and the host reads the counts (and the routes' tail and a CPU share's choices) on
  a stream that waits for an event after the counts alone, not for the GEMMs, then plans the experts beyond the slots (prestaged, streamed, the CPU's)
  while the GEMMs run. Before, the host's read waited for the counts with the stream idle behind them, planned, and uploaded the tile list and first
  rows, which queued behind the prestage copies on the bus: a gap of 1.2 ms a layer (31 ms a 4096-row batch on the first device of two RTX 4090s,
  34 on the second). The device's list is read back after the layer's wait and must be the one the plan implies (the resident groups' tiles), else the
  layer fails; the products are the same kernels' over the same tiles in another order of blocks, so the same bits.
- `STRAYDOG_PREFILL_PHASES=1` (development; 2 also lists each stream phase over 4 ms) times a prompt read's layers on each device's stream with
  events between their phases (`gpu/phase_profile.hpp`: the hyperconnections' four steps, the DeltaNet layer's five, the attention's, the MoE layer's
  router, routing, the host's planning gap, the resident, prestaged and streamed GEMMs and the shared expert's, the wait for a streamed chunk and
  for the CPU's routes), the stream's time since the last event added to a phase's name, and prints the sums at the end of each prompt
  (`sd_phase_report`: a served worker is killed and never destroys its devices, so it prints them as the example does) with the experts
  streamed over the bus, the host's time a MoE layer (the wait for the expert counts, the read-ahead hints, the gathers, the CPU's routes,
  the settle) and the experts gathered ahead with the host's wait for them. A wait of the host's shows as the phase queued after it
  (`gap_batch_start`, `gap_span_start`: the stream idle between two spans), so the idle time of a stage is its gaps and its waits. Two RTX 4090,
  IQ3_S, a 32K read before this work, the first device per batch of 4096 rows: attention 155 ms (6 layers), DeltaNet 150 (20 layers: projections
  48 + 20, scan 63, convolution, normalization and gate 19), the MoE layers' GEMMs 215 (resident gate/up 78 and down 48, the shared expert's gate
  and up 55), hyperconnections 85, idle between spans and batches about 135 (the host's rows for the batch and the PLE layer's, 65 and 70) and
  the planning gap 33, the wait for streamed experts 22; 6.2 GB of experts over the bus a batch.
- On CUDA a prompt batch's DeltaNet scan (a launch of up to 512 tokens a head) is `delta_register_sequence_ahead`: the register scan's
  expressions on the same values in the same order (a column of a head's state in 128 registers of a thread, the keys' sums in key order),
  with the next token's q, k, v, decay and strength fetched a token ahead into three shared buffers (one barrier a token) and the next token's
  prediction summed in the loop that updates the state, beside the result's sum, which are independent chains. Outputs and state are the
  register scan's bit for bit (random inputs of 4096 and 1024 tokens: none of 25 M outputs and 786 K state values differ; the first logits of
  an 8K and a 32K read are the same), 1.5x faster on an RTX 4090 (4096 tokens, 48 heads: 6.17 -> 4.09 ms; in a layer's 8.4 ms at 4096 rows
  the scan was 4.07). A decode step's one token keeps `delta_register_sequence`. The sums cannot be split over lanes without changing the bits
  on CUDA (the split scan of RDNA4, run there, gave a scan of 2.4 ms a layer and a first-logits KL against the token scan of 2.2e-3 at 8K
  and 1.9e-5 at 32K).
- A read of 16384 new tokens or more (`CHUNKED_SCAN_READ`)
  runs those layers' recurrence in chunks of 16 tokens (`gpu/gated_delta_chunk.hpp`, RDNA4). With g the chunk's
  decay products, its corrections solve a 16 x 16 unit lower-triangular system, (I + L) C = beta v - diag(beta g) M0^T k,
  its outputs are g M0^T q + B C and its state g M0 + K^T diag(e) C, so only the products against the state wait
  for the chunk before. The rest (`gdn_chunk_prep`: the convolution, the q and k norms, the Gram products and the
  solves) is free of the state and runs for all chunks of a 512-token launch at once, in place of gdn_conv_edges,
  gdn_conv_runs, gdn_normalize_qk and gdn_pack_values. `gdn_chunk_scan` keeps the state in WMMA accumulators and does
  every product against it in bf16 pieces: a value is three bf16 (each the leading 8 bits of what the ones before
  leave), a product is six of the nine pieces' products with F32 sums, which carries about F32's bits (FP16 operands
  would round every product to 11). That form is now `STRAYDOG_GDN_SCAN=fp32`; by default every product takes FP16
  operands, one WMMA with F32 sums, as CUDA's tensor-core scan (gdn_chunk_scan<H, true>, the keys and queries rounded
  once by gdn_chunk_prep): Qwen4 UD-Q4_K_XL on two R9700, a fresh 8K read 0.762 to 0.734 s; the first logits after 8K
  prompts KL 3.5e-5 and 3.5e-7 from the bf16-piece scan (English, Japanese); chunked against token-by-token at 3001
  tokens (Qwen3.8, tests/chunked_scan_gpu.rs) KL 1.2e-4, where the token scan at another batch width moves 5.9e-4. The F32 FMA form of the same algebra measured 1.3x slower than delta_split_sequence
  on an R9700: its operands stream through LDS a float an FMA, and a chunk's products are too small to tile (24 heads x
  128 columns of state).
  The layer's output norm after it (`gdn_post_rows`) is `gdn_post`'s tree of sums with five of its seven barriers replaced by shuffles:
  the same bits (the logits of a 95K and a 242K read are the same), 35.6 -> 28.6 us a 512-token launch. A wave a row, which sums
  the 128 channels in another association, takes 14.4 us and changes one value in 25 by a last bit, which every read's bits
  would show.
  One R9700, 512 tokens, QwenHeads<2> shapes, random q/k/v: convolution, normalization, packing and scan 340-385 us,
  the two kernels 187-228 us; against an F64 scan the outputs' largest error is 2.3e-7 to 4.8e-7 of the largest output
  (the token scan's: 1.0e-7 to 2.0e-7). On the activations of a 95K read (4 heads of 12 layers against an F64 scan) the
  chunked outputs are 4e-7 to 3.6e-6 of the largest output off, the token scan's 5e-7 to 1.6e-4: within twice the token scan's
  in every layer, and 10x to 100x below it where the state forgets little. A first version was 2e-6 to 7e-4 off, growing
  linearly with the tokens read, from two coherent losses a chunk: a matrix core's accumulate of a product sum into a large
  accumulator (the state, which the update's six chained products were added into) drops the sum's low bits toward zero
  (measured on an R9700: half an F32 spacing a WMMA, with errors of up to three spacings, so six a chunk shrank the state by
  1e-7 of itself), and g_end rounded to F32 lost 3e-8 a chunk. The products now start from a zero accumulator, the decay is
  F32 fused multiply-adds with g_end as two floats, and the real kernel's error matches a staged F64 emulation of the same
  algorithm (every stage rounded as the GPU rounds it, run on the same activations). The first logits after a 95K read differ
  from the token scan's by KL 6.7e-4 (242K: 1.6e-5), where the token scan at another batch width differs by 4.4e-2 (1.6e-5).
  On CUDA from sm_80 the products against the state of the same chunked recurrence run on the tensor cores (`gdn_chunk_scan_h`, FP16 operands,
  a product one mma.sync m16n8k16, the B operands made once a chunk by the block in the rows ldmatrix reads; one layer's launch of 384 tokens
  on an RTX 5070 Ti 0.170 -> 0.060 ms); `STRAYDOG_GDN_SCAN=fp32` keeps the F32 kernel below, which also runs before sm_80.
  On CUDA the same chunked recurrence is scanned by `gdn_chunk_scan_f32` (`gpu/gated_delta_chunk.hpp`, `gdn_chunk_prep` shared, writing the
  normalized keys and queries as floats where RDNA4 writes bf16 pieces): the products against the state in F32 fused multiply-adds. A block of two
  warps takes 32 columns of one value head, a warp 16 of them, two lanes a column, each lane holding its column's state for 64 of the 128 keys in
  registers (255 registers, no stack). Per chunk P = M0^T k and S = M0^T q are 32 independent sums a lane over its keys in ascending order, the
  two lanes' halves added through a shuffle (the token scan's sums are one chain a token with a barrier between tokens); C = U - W P, the outputs
  g S + B C, and the state g_end M0 + sum_t k_t (x) (e_t C_t) with g_end as two floats in fused multiply-adds, as on RDNA4. The chunk's keys,
  queries, W, B, g and e (18 KB) come to shared memory for both warps by cp.async, double buffered, the next chunk's while this one's products
  are formed, and U is fetched a chunk ahead into registers. One RTX 4090, 512 tokens, 48 heads, random inputs, standalone: 0.206 ms a launch
  where the lookahead token scan above takes 0.40 (the chunked path also runs `gdn_chunk_prep` in place of the convolution, normalization and
  packing kernels of the token path; its time was not measured apart). The first versions were slower: one lane a column (128 keys in registers) used 255 registers and a stack; four and eight
  lanes a column loaded the keys' tile a warp from L2 (0.99 and 1.74 ms a launch against 0.37 for two); the tile shared by both warps and
  prefetched halves the two lanes' version again, 0.37 -> 0.21 ms (that version with its chunk loads left out measured 0.17); and a fully unrolled version failed
  to run (out of memory for its 8 KB of local memory a thread, with VRAM full). Vectorized shared loads in the exact scan changed its bits
  (another contraction of a*b + c*d), so the exact scan keeps its scalar loads. In a read (2 x RTX 4090, Qwen3.8 IQ3_S, the prefill example,
  chunked against the token-by-token scan, two runs each, alternated): a 32K read 5.60 -> 5.26 s, a 95K read 15.39 -> 14.62 s, an 8K read
  the same bits and time; served (`p2` set, two runs each, alternated, against the same build without the scan): first token of a new 32K prompt
  5.76, 5.71 -> 5.63, 5.36 s, of a 95K prompt 16.39, 16.08 -> 15.17, 15.28 s. First logits against the token-by-token scan's: KL 4.1e-6 (32K)
  and 3.0e-7 (95K), the same top token, where the token scan against itself at batch widths of 1024, 2048 and 3072 differs by 3.9e-6, 2.9e-6 and
  7.5e-6 at 32K (a 95K read at a narrower batch than the default fails in the example, as it does before this change: "invalid Straydog MTP
  rows", so that noise is not measured). The kernel's outputs have not been compared with an F64 scan on CUDA, as the RDNA4 kernel's were.
  Since then the tile is read without bank conflicts, and a block has four warps (64 columns).
  - The conflict: the two lanes of a column read the rows `own + key` (own 0 or 64) as float4. Rows 64 apart are 4096 bytes apart and
    fall in the same banks, a 2-way conflict on every LDS.128 of the scan.
  - The fix: the tile puts key (and query) row r at r * 16 + (r / 64) * 4 floats, the second half's rows 16 bytes further.
  - The sums and their order are unchanged, so the outputs and states have the same bits. A standalone benchmark compares the old
    text with the new one by digest.
  - One layer of 4096 rows, P = 2: RTX 5070 Ti 1.42-1.47 -> 0.95 ms (0.99 with two warps); RTX 3090 2.28 -> 1.87 ms (1.97 with two).
    The scan phase of an RTX 5070 Ti's 32K read: 883 -> 521 ms.
  - Four, eight or sixteen lanes a column stayed slower, shifted too: 1.6-2.1 ms on the RTX 5070 Ti, 2.2-2.8 on the RTX 3090.
- A read of 16384 new tokens or more runs each HyperConnection's up projection and
  its finish as one kernel (`hc_up_finish`, `gpu/hc_fused.hpp`, RDNA4 with FP16 projections). The pair was hipblasGemmEx for the
  10240 x 320 projection, which wrote its F32 rows (168 MB for a part's 4096 rows), and `hc_finish_hidden`, which read them again with
  the rows' hidden values (168 MB more) and wrote the mixed rows (42 MB): 0.97 ms for 4096 rows on an R9700 (0.35 and 0.62), bound by
  memory. A block takes 32 columns of each of the four residual streams (128 rows of the weights, laid out so that a wave's accumulator
  fragments are the four streams of the same 16 columns: a lane holds a token's eight columns of all four streams) and 128 tokens, sums
  K = 320 in five steps of 64 through LDS, and finishes in registers with `hc_finish_hidden`'s expressions in its order: the F32
  projection is never written, and the block reads only its hidden values (the rows' F32 values it needs) and the denominators. 0.48-0.50 ms
  for the pair's 0.97 ms, on both GPUs at once as on one. The products are summed in the order of a plain WMMA kernel's (the sum a lane's
  fragment holds over K in steps of 16 from a zero accumulator), which is not rocBLAS's, so the projection's last bits move; the
  rest is bit for bit the finish's (`gpu/tests/hc_fused_test.cpp` compares the kernel with `hc_finish_hidden` on a plain kernel's
  projection: no bit of 10.5M differs, the injections included), and the error against an F64 sum is the pair's (README, Numerics).
- On CUDA from sm_80, every prompt batch with FP16 projections takes the same fusion, `hc_up_finish_mma` (`gpu/hc_fused.hpp`).
  - Its blocks are hc_up_finish's, on mma.sync m16n8k16: 128 weight rows (32 columns of each stream) by 128 tokens, eight warps,
    and K = 320 in five steps of 64 through shared memory.
  - The block's sigmoid(sums) go through shared memory 64 tokens at a time, so the finish reads and writes 16 bytes at a time.
    A finish straight from the accumulators wrote 4 bytes a lane and was slower than the pair: 1.36 ms on an RTX 5070 Ti, 1.41 on
    an RTX 3090.
  - It runs two blocks an SM, at 128 registers and 96 bytes of stack on sm_120.
  - 4096 rows: RTX 5070 Ti 0.85 ms (cublasGemmEx 0.34 + hc_finish_hidden 0.50) -> 0.48; RTX 3090 1.05 -> 0.66.
  - The mixed rows are the pair's bit for bit on both: cuBLAS sums K in steps of 16 from zero, ascending, at this shape. Checked by
    digests in a standalone benchmark.
  - An RTX 5070 Ti's 32K read: hc_up + hc_finish 705 ms -> hc_up_finish 442 ms.
- Measured at IQ3_S on two R9700s at 262144 context: 131072 tokens prefill in 34.3-34.8 s, and
  4096 in 1.23 s.

**Layers in parts** (`gpu/qwen_parts.hpp`, `Group::enable_parts`). Two GPUs run every layer of a
pass or a prompt batch at once, each its part, a half-size Qwen3.8 layer (`QwenHeads<2>`):
- **Split:**
  - a DeltaNet layer's key heads 8p..8p+7 with the 24 value heads that read them (16c + 8p.., c = 0,
    1, 2): in the part, value head j reads key head j % 8 as the whole layer's reads h % 16, so the
    kernels are the whole layer's with the head counts halved (templates on the parts);
  - an attention layer's query heads 12p..12p+11 with K/V head p: a part's K/V is two planes, so its
    host state, its mirror and the positions a mirror covers are halves (a 60K decode's attention
    reads its mirrors on both GPUs at `--vram 30`);
  - half the routed experts, as with the layers whole, and half the shared expert's width: rows
    [320p, +320) of gate and up, those columns of down. A pass runs the half as the shared expert; a
    prompt's grouped experts run without it and the half beside them as FP16 GEMMs;
  - their rows of the projections and columns of the output projection (`Model::part_operands`,
    gathered at load: a piece of the mapped matrix a run of rows, or a run of every row's columns).
- **Whole on both:** the residual streams, the HyperConnections and the router, so both select the same
  experts; and the attention's indexer, so both select the same K/V blocks (a pass's rows alike; a
  prompt's chunks of 256 rows go to the devices in turn, and the blocks each selected are sent as 16-bit
  block numbers, 1 KiB a row, into the other's inbox, so both hold every row's selection). The PLE layer
  runs on both as well.
- **Sums.** A layer's attention output and its experts' are each a part of a sum (the SumLink of
  `gpu/device_link.hpp`): a pass's rows in one single-block kernel that sends this device's part,
  raises the other's flag, waits for its own and adds the two parts into the four streams (both add
  the same two values, so the streams stay equal). The pins are the parts' own; speculation equals
  decoding as for whole layers.
- **A prompt batch's rows** are split between the devices for what both compute: each runs the
  HyperConnections and the residual updates of its half of the rows. A HyperConnection's mixed rows go
  to the other device (all-gather) and a layer's output parts are added only for each device's rows
  (reduce-scatter), both in FP16 (each device rounds its own as the other's arrive, so both read the
  same values): the bus carries what an all-reduce of F32 halves would, and the HyperConnections, run
  by both on every row, had been a fifth of a 60K prompt. The exchanges store 16 bytes a thread into
  the other's inbox and read 8 from their own. A scatter's residual update also normalizes the rows
  for the HyperConnection after it, whose FP16 projections then read halves only (its finish
  computes the normalized values again from the rows rather than reading floats back); a product
  is kept an F32 before its FP16 cast (an asm barrier: the compiler would round it once with
  v_fma_mixlo_f16), so the bits are the two kernels'. On a 95K prompt (UD-IQ3_XXS, batch 2048) these
  and the DeltaNet scan took the prefill from 25.5 to 23.3 s. Both hold every row after the first layer
  (the PLE layer's input) and the last. Against the F32 reference a prompt's first logits are as far
  as with whole layers (KL 1.3e-3, 5.8e-5, 2.4e-3 at 600, 2500, 5000 tokens; whole: 3.7e-4, 1.3e-3,
  2.9e-3).
- **Experts on both GPUs** (Qwen4, where the VRAM the placement leaves holds them beside its state and its widest batch:
  `Group::set_experts_both`): the banks of every routed expert and the whole shared expert are on each device. Every
  path but a prompt batch's experts reads the part's half as above, from the same banks (`sd_resident_moe_both`); a
  prompt batch runs each device's own rows through every expert and the whole shared expert (the layer's rows plan,
  `sd_decoder_moe_rows`, a whole layer's plan over the same banks), sums each row's routes in F32 and updates its
  streams there: no all-gather before the experts and no reduce-scatter after them, the router and the shared expert
  over half the rows. Two R9700, Qwen4 UD-Q4_K_XL: a fresh 8K read 0.698/0.700 to 0.614-0.618 s, 32K 2.99-3.00 to
  2.69-2.81 s; 14.4 to 24.8 GiB a device. The sums' order is another (F32 throughout, no FP16 parts): first logits
  against the halves KL 9.5e-3 / 3.1e-6 after English 2K / 8K prompts and 2.0e-3 / 2.6e-7 after Japanese ones, where
  the same read at another batch width moves them 6.2e-3 / 1.3e-5 and 1.5e-3 / 1.7e-7 (rounding the rows and sums to
  FP16 as the exchanges did moved them further: 1.1e-2 / 3.9e-5, 3.6e-3 / 7.9e-7). `STRAYDOG_EXPERTS_BOTH=0` keeps the
  halves.
- **A prompt's batches** follow each other with no host wait, the MTP layer's pairs read from rows the
  second GPU keeps (the deferred prefill of layers split, §8 above), and a DeltaNet's causal convolution
  runs over runs of 32 rows at once (bit for bit the rows' one after the other).
- **The host queues** both devices' work at once: a pass's span on two threads, as graphs of a few
  layers (both devices start the span together, and a 47-layer graph had one catch up with its
  submission at the second layer and wait 0.6-0.8 ms); a batch layer by layer, both devices, with no
  host wait until its last span. The shared expert's gate and up run on the device's stream: on the
  side stream every pass of three or four rows took 7.5 ms longer.
- **The MTP layer** is in parts as well. A
  draft step queues the prologue (on both: its rows are both devices') and the layer's part on each
  device from two threads, then the head on the second's rows (`sd_draft_queue`, `sd_draft_head`); a
  prompt's pairs run the prologue on both, from the rows each keeps, in pieces of 512 rows into the
  workspace, and the layer in parts once over the batch. Its float
  projections go up as Q8_0 as when whole (Data::QuantizeGather: a deferred upload quantizes its piece
  of the verified bytes in crate::load, as it does a whole tensor), its shared expert's half as the
  other layers'. A part's K/V is two planes, so at 32768 tokens `two-gpu-experts-mtp`'s K/V now fits
  VRAM. The same tokens and drafts (greedy in-process at 20K); served, a pass of 1 / 4 rows at 60K
  12.83 / 20.98 to 11.93 / 19.37 ms (the layer's attention, which grows with the context, halved), at
  20K 11.88 / 19.43 to 11.61 / 18.91 with the read-back below; 135.2 to 146.5 tok/s on the 60K
  explanation, 135.0 to 151.4 on its code.
- **A head's read-back** waits for each device's streams once: both links' failure counters ride along
  with its tokens (the peer's copy queued after its part), where peer_settle read each with a blocking
  copy after the waits. A draft step's head ended 0.13 ms after its last kernel, now 0.06 (device
  spans of a draft step at 20K: the prologue and the layer 0.38 ms, the head 0.26); a pass at 20K
  16.05 to 15.80 ms greedy in-process, bit for bit.
- **Fewer launches a layer.** The experts' part is formed by its sum's own block (the routes this
  device holds, in route order, then the shared half: moe_part_partial's sum, a launch less); the
  router and the shared expert's half read the same row in one launch (the scores after the decode
  workspace, with the gate and up rows' stride); a HyperConnection's Q8_0 unit is one 8-byte read
  where it was four of two bytes, and at three or four rows stage one takes 16-row blocks (x * norm
  staged once, both of a wave's rows reading it, the wave's twenty weight reads in flight at once)
  and stage two four columns a wave (the low-rank vector rebuilt by 80 blocks, not 320). All bit for
  bit: a pass 18.38 to 17.84 ms at 20K, 19.03 to 18.52 at 60K (greedy in-process, the same passes).
  Then, also bit for bit: a part's routed gate and up and their product in one launch (a wave's lane
  groups take rows j.. of a route's gate and the same rows of its up, the gate's lanes form
  silu(gate) * up; then waves form the shared half's product), and an attention layer's pooling and
  K/V writes in its normalization's launch and its output gate in the merge (three launches a layer
  less). Served, a pass of 1 / 4 rows at 20K 12.24 / 19.87 to 12.00 / 19.55 ms, at 60K 13.14 / 21.50
  to 12.94 / 21.15. A DeltaNet layer's history copy for its tokens rides in its first HyperConnection's
  second launch (four more blocks), and at one or two rows stage one takes 24-row blocks of 768 threads
  (two a WGP: all 56 run at once, where 44 blocks of 1024 threads took two rounds of 32): a pass 1-2%
  shorter, bit for bit.
- **A draft's vocabulary.** A draft's head reads the head's base rows (`100,000` on Qwen3.8, `65,536` on
  multi-GPU Qwen4, `32,768` on single-GPU Qwen4), split between the GPUs, plus pre-seeded Japanese/CJK tokens
  (`12,288` on HIP / `16,384` on CUDA) and dynamic in-context tokens past the base rows (`sd_draft_vocabulary`,
  total extras cap `16,384` on HIP / `24,576` on CUDA). Verification reads the whole head.
  In the original Qwen3.8 unseeded 100,000-row rollout (34 MB on HIP), a draft step read 40% of the head's rows:
  141.5 to 146.6 tok/s on English at 20K, 127.9 to 132.0 at 60K, and on two RTX 4090 at IQ3_S, 900 tokens of code,
  a draft step took 2.26 ms of which the head 1.90 ms of GPU time, down to 1.07 ms (head 0.72 ms). With the launches above, served at real
  use a pass of 1 / 2 / 3 / 4 rows at 20K 12.95 / 16.07 / 19.26 / 21.45 to 12.24 / 15.05 / 17.90 /
  19.87 ms, at 60K 13.91 / 17.28 / 20.98 / 23.15 to 13.14 / 16.22 / 19.67 / 21.50.
- **Measured** greedy in-process at IQ3_S, 20K tokens: a pass of 1 / 2 / 3 / 4 rows 14.83 / 17.28 /
  20.22 / 22.60 ms with whole layers, 12.54 / 15.61 / 18.59 / 21.05 in parts (a pass 19.95 to
  17.77 ms); at 60K a 4-row pass 30.28 to 23.37 ms (81 to 120 tok/s). A prompt: 20K tokens 6.07 to
  5.84 s, 60K 16.3 to 16.7 s. Served at real use, a pass of 1 / 2 / 3 / 4 rows at 20K 14.40 / 17.96 /
  20.25 / 22.48 to 12.95 / 16.07 / 19.26 / 21.45 ms, at 60K 14.87 / 18.06 / 21.57 / 23.60 to 13.91 /
  17.28 / 20.98 / 23.15; the first token at 20K 5.67 to 5.43 s, at 60K 15.6 to 16.7 s.
- **What did not pay:** every routed expert's half of its width on each GPU (both run every route, so
  neither waits for the other's share; a pass 0.3 ms shorter, but a prompt's 320-wide grouped tiles ran
  6% longer, and its first logits moved from F32, KL 4.4e-2 at 600 tokens: a fault in the prompt's
  experts not found); 16-byte plain stores for a pass's
  sums (no change); queueing a pass's span from two threads without the graphs of a few layers (the
  wait only moved to the other device); a HyperConnection's two stages in one launch, stage two's
  blocks reading their up rows before they wait for stage one's (RDNA4 places a 1024-thread block on
  a WGP, 32 at once: stage two's could not start beside stage one's); stage one's ten weight reads in
  flight at one or two rows (a 2-row pass 0.3 ms longer); five routed units in flight per expert row
  instead of two (a 4-row pass 0.2 ms longer: fewer waves resident); kernel arguments in device memory
  (`HIP_FORCE_DEV_KERNARG=1`, no change); a draft's head over 65536 rows (fewer drafts accepted); each
  block of the gate and up launch routing its token itself (resident_route's top-10 in every one of
  some 400 blocks: a pass 1.2 ms longer); DRAFT_CUT retuned for the cheaper drafts (a replay of 425
  sampled passes drafting three each: 0.45-0.7 within 1% of the best, 0.6 kept); the part sums folded
  into the kernels around them (with the sums' exchange skipped altogether, a pass is 0.65 ms shorter
  at one row and 1.0 at four, and of that the folding would take only the launches: the rest is the
  experts' share, which differs per token between the GPUs, 17.6 µs apart on average at an experts
  sum against 4.9 at an attention one); the attention sum added by the experts' HyperConnection as it
  reads the streams, its part sent by the projection's last block (every block read the inbox at system
  scope: a pass 0.2 ms longer); a HyperConnection's stages in one launch of resident blocks with a grid
  wait (a wait costs 1.7 µs less than a launch boundary here, and passes of one or two rows were 0.25 ms
  shorter, but served, kernels on other streams left fewer blocks room than the launch's and one-row
  passes took 16.5 ms); a split of the routed experts by co-routing (the larger share a token 6.22 to
  5.98 of 5, held out: worth about 1%); a head's read-back written by a kernel into mapped coherent host
  memory, with no copies queued after it (6 µs a head, no change in a pass); the host's waits spinning
  longer before they sleep (`ROC_ACTIVE_WAIT_TIMEOUT=50000`, no change: they wake as soon as it is); a
  verification's routes by expert, each expert its tokens share read once (four tokens' 40 routes reach
  27.7 experts): with every token's sums 4-row passes took 2.7 ms longer, with only its routed tokens'
  (a mask of active tokens in the units' dots) still 1.2-1.4 ms; the tokens' blocks of a route rank side
  by side for L2 (no change), and every token reading one input row (no change: the experts are not held
  by their inputs); the IQ2_S layers' routed gate and up on INT8 activations (0.06 / 0.15 ms at 1 / 4 rows
  for 20 layers), and the HyperConnections on INT8 activations (slower than their F32 kernels at every
  row count).
- **Where a pass goes now** (launched twice in turn, 20K, ms a pass at 1 / 2 / 3 / 4 rows): each
  HyperConnection 0.52 / 0.74 / 0.95 / 1.16 (two a layer; at one row its bandwidth floor), the
  in-projections 0.61 / 0.77 / 0.81 / 0.91, the out-projections 0.34 / 0.41 / 0.44 / 0.46, the router
  and its route 0.48 / 0.56 / 0.64 / 0.70, the routed gate and up 0.79 / 1.41 / 2.03 / 2.61 and down
  0.57 / 0.89 / 1.24 / 1.52 (at one row some 360 GB/s: five routes a GPU are too few waves).

**Decode.** A pass runs a token and its MTP drafts as the rows of one verification through every
layer (§6.2).
- **Placement of a pass** when layers are whole (non-parted placement). The first GPU owns the
  layers up to the 25th, the second the rest, the head and the MTP layer. A layer's routed experts
  are split in halves between the GPUs, so the one that does not own the layer computes its half of
  the experts and otherwise waits: a third of each GPU's pass is spent in the kernels that wait for
  the other.
- **A verification's attention** runs its rows side by side, one launch of each kernel for all of
  them (`qsa_decode_attend_rows`): each row has the arithmetic of one token's decode, so the
  rows' state and logits equal token-by-token decode bit for bit, but a row costs the layer no
  launches of its own and its selection runs beside the others'. A 4-row pass takes 3 ms less
  at 20K tokens (33.9 to 30.9 ms) and 5 ms less at 60K (40.2 to 35.2 ms).
- **Measured** at IQ3_S on two R9700s, 262144 context, MTP 3, in tool-shaped conversations of
  about 20K and 60K tokens with the model card's sampling (2026-10-29):

  | Context | Decode | Tokens a pass | A pass of 1 / 2 / 3 / 4 rows |
  | --- | --- | --- | --- |
  | ~20K | 81-98 tok/s | 1.9-3.0 | 17.4-17.6 / 22.5-23.2 / 26.6-26.9 / 30.7-31.1 ms |
  | ~60K | 68-85 tok/s | 2.0-2.9 | 19.2-20.5 / 25.3-27.6 / 30.3-33.7 / 35.1-39.5 ms |

  Without the drafter a step takes 16 ms at 20K (62 tok/s) and 17.5-18.5 ms at 60K.
- **Where a pass goes** (a 20K token, 12 ms): the layers 78%, drafting 12% (the MTP layer 0.85 ms
  and its head 0.55 ms a draft), the head of the verification 4%, the first layer and the PLE
  layer 4%, the commit, accept and prefetches 2%. The bandwidth floor of a pass is 6.8 ms (one
  row) to 9.0 (four) at 640 GB/s: a row reads 5.2 GB (the HyperConnection matrices 1.3, DeltaNet
  and attention 2.0, routed experts 1.0, the head 0.5, shared experts, routers and PLE 0.4). A
  layer takes 300 µs against 130 µs of bandwidth: some 17 kernels, each followed by 3.2 µs of
  graph dispatch, and the projections reach 300-400 GB/s.
- **Host waits of a pass** (2026-10-29). A host-device round trip costs 20 µs (a kernel and a
  stream synchronize, or a 4 KB copy) in every wait mode the runtime has (spin, yield, blocking,
  interrupts off), so what a wait costs is the host's work around it and the device idle meanwhile,
  and the pass drops them where it can:
  - the first layer is queued and the PLE rows are waited for beside it; the PLE layer then runs on
    the first layer's rows where they are, with the PLE state snapshotted and the first layer's rows
    kept on the device, and one wait reads both layers' rows back (0.99 to 0.79 ms a 4-row pass);
  - a partial acceptance replays the DeltaNet states and the PLE layer without a wait: the stream
    orders the replay before everything that reads the state (the commit 0.41 to 0.03 ms);
  - a drafting step is one call: the MTP layer's prologue, the layer and the head on its last row
    run on the device, and a chain of steps keeps the rows there (the token and its probability are
    all that comes back): 0.2 ms a 4-row pass;
  - the heads' read-back of logits and tokens is queued together, with one wait and the copy-out on
    the copier's threads (0.1 ms).
  Together a pass takes 0.15-0.25 ms less at one row and 0.8 ms less at four (30.9 to 30.0 ms at 20K,
  35.2 to 34.4 ms at 60K); the exactness tests are unchanged. What did not pay: launching the
  helper's and the owner's span graphs from two threads (a launch takes the host 0.22 and 0.5 ms, but
  the spans took no less), and splitting the MTP layer's experts across the GPUs (from the trace, its
  experts are 60 µs of a 530 µs layer, and the peer exchange would cost about half of what the split
  saves; it would also change the drafter's sums, hence the pins).
- **What is left in a drafting step** (1 row, 1.25 ms; kernel times from the trace): the prologue 0.1 ms, the MTP layer 0.53 ms
  (its projections 0.22 ms at 460 GB/s, the experts 0.06, the HyperConnections and attention the
  rest) and the head 0.56 ms (0.43 of it the half vocabulary's GEMV at 590 GB/s), all device time;
  the host turnaround between steps (the token to its embedding and back, about 0.15 ms) is what
  chaining cannot take away without the embedding table on the device.
- **INT8 activations.** A decode or verification row's projections (Q4_K, Q5_K, Q6_K, IQ4_XS and
  Q8_0) take the Q8 kernels: each 32 values of a row's input are quantized to INT8 with one F32
  scale, staged once per block, and a unit's dots are exact in INT32 before scaling. A layer's
  qkv, gate, beta and alpha stay one launch: a block owns one matrix, and the BF16 ones read the
  F32 input. `STRAYDOG_Q8=0` keeps every projection on F32. On CUDA the same kernels run with
  `__dp4a` (gpu/gemv.hpp: the quantization, the units and the order of every sum are the RDNA4
  kernels'; only the integer dot is the device's, and the lanes are twice the F32 plan's). They
  replace F32 kernels that were held by their load instructions and L1 wavefronts, not by the
  memory: on an RTX 5070 Ti the dense front of a DeltaNet layer (qkv, gate, beta, alpha) takes 40
  microseconds where it took 56 (the card streams that much in 38), the 2560 x 6144 out
  projections 14.6 and 19.3 where they took 31 and 39. A Q8 row's sum does not depend on what
  shares its launch, so a verification pass still equals token-by-token decode, but it is the
  quantized input's sum, not the F32 kernels': KL mean 1.1e-3, p99 1.2e-2 against them (UD-IQ1_S,
  356 decode steps). DeepSeek-V4.1's dense GEMVs stay on the F32 kernels on CUDA (`d.q8_decode`
  stays HIP-only so `gemv.hpp` is untouched), while `DS41_Q8` (default on) activates CUDA
  `SlotQ8` experts via the isolated `Device::slot_q8_cuda` flag (`__dp4a`, `sm_61+`, 48 KiB
  shared-memory cap, natural-alignment loads for `Q8_0` [down], `IQ2_XXS/XS/S`, `IQ3_XXS`,
  `IQ1_S/M`, `MXFP4`, and `Q5_K` via `GemvQ8<13>`; on an RTX 5070 Ti `IQ2_XXS/IQ2_XXS` drops
  from 162.6 to 71.9 us/step and `Q5_K` shared from 49.6 to 30.4 us/step, verified within F32
  rounding of the host quantized reference and bit-exact between single-token and grouped passes).
- **Routers as BF16.** Unsloth's bundles store Qwen3.8's routers (and shared-expert mixes) in F32,
  but every value is a BF16 value, the model's own weights widened. Such a router goes up as BF16
  (`Weights::narrowed`, `Data::Narrow`): the same values in half the bytes, 251.7 of the MB a decode
  step reads on its 48 layers, and the GPU-side planning counts it so (UD-IQ1_S at 5.5 GiB: 953 ->
  1040 expert slots). The decision is made from the mapping; the upload converts the verified copy
  and refuses a value that is not BF16 (`gpu::narrow_bf16`). GSQ's bundles store them as BF16
  already, and this is their path. The router's sums are BF16 rows' now, so its bits are not the F32
  kernel's.
- **HyperConnections in Q8_0.** The HyperConnections' down and up projections (BF16 in the bundle,
  1.26 GB of the 5.2 GB a row reads) go up quantized to Q8_0 at load, as llama.cpp quantizes:
  each 32 values' scale max |x| / 127. A decode pass reads half their bytes (plain decode
  64.5 to 67.3 tok/s; a 1-row pass 16.8 to 16.2 ms at 20K, a 4-row one 27.2 to 26.5 ms), greedy
  tokens part from the F32 run about as early as before, and 0.6 GB of VRAM comes free.
- **The decode head in one wait.** A plain decode step's head was the HyperConnection mix (a launch, a wait and the mixed row
  copied to the host), then the projection (the row copied back, a launch, a wait, and 248320 logits into a vector the host zeroed,
  scanned for non-finite values and copied again): 1.11 ms a token on an RTX 5070 Ti, of which the Q6_K head's GEMV is 0.63 (521 MB
  at 829 GB/s, as fast as a plain streaming kernel reads the same bytes: the kernel was never what held it). `sd_decode_head`
  launches the mix, the projection and a non-finite check of the logits one after the other and waits once: 0.89 ms, the logits the
  two calls' bits (`decode_head_gpu`). The rest is the launches' and the two copies' latency under WDDM, about 150 us, and the copy of
  the logits out of the staging memory into the vector, 50 us; the vector is the step before's, given back by the draw. On an R9700
  (UD-IQ1_S at --vram 5.5, served, two runs each) the step's head went from 1.2-1.3 to 1.0 ms a token and decode from 46.5 to 47.3
  tokens/s (chat) and 51.0 to 51.5 (code). `examples/head_bench.rs` times the GEMV alone.
- **Prefill batch.** On two R9700s the resident Qwen3.8 reads a prompt in batches of 4096, from 48 GiB of
  budgets in all (`resident_batch`). On 2026-10-29 4096 rows took the first token of a 20K and a 60K prompt
  7-12% longer than 2048 (5.7 to 6.5 s, 15.8 to 17.2 s), and the derived batch was 2048 until
  2026-11-12, when served runs (one each, two R9700s, UD-IQ3_XXS, 262144 context) read 8K in 1.75 s
  instead of 1.95, 32K 6.81 instead of 7.10, 95K 21.63 instead of 22.83 and 242K 62.6 instead of 66.1,
  decode the same. The derived batch is the placement's to narrow: K/V in VRAM at 4096, then at 2048, then K/V
  in host memory at 4096, 2048 and 1024 (`placement_candidates`), so a model that fit with its K/V in
  VRAM at 2048 still has it there; a model that is not fully resident, on 48 GiB of budgets or more,
  keeps 2048 for its expert slots' room. A batch given with `--batch-size` is never narrowed that way:
  the server sends the worker `auto` for the derived batch (`Settings::batch_derived`), and the engine
  takes `DERIVED_BATCH` (0) as the batch to derive and narrow, any other as asked, which is tried at
  its rows with the K/V in VRAM, then in host memory at the rows halved to 1024 (as before 4096 was the
  default; the `one-gpu-partial` golden's 4096 on a 24 GiB card stays 4096).
- **A long read's wider batches.** A read of `WIDE_READ_TOKENS` (8192) new tokens or more is read in batches of up to
  `Model::wide_batch_size` rows when the batch was derived, the layers are in parts (§8 above) and the VRAM left holds the
  workspaces of more (`wide_placement`; the ready line says the rows, or what they lack, and the request line the batches it
  ran in; `STRAYDOG_PREFILL_WIDE=off` or N rows). What a batch pays once, whatever its rows, is the FP16 expansion of every
  dense weight (`expand_matrix`, 25.4 us a token at 2048 rows in the 242K kernel table, halving with each doubling), the
  exchanges of the two devices (a wait of 56-89 us each) and the launches. What grows with the rows is the decoder's workspace
  (hidden, mixed and branch rows, 15364 floats), the MTP layer's kept rows and embeddings (12800) and the sums' inbox; the
  experts' workspace (11 routes of 4480 floats a row) does not, because a layer part runs the experts of a wide batch in
  chunks of 4096 rows (`moe_chunk_rows`; a batch of no more is one chunk, as ever, and its bits are as they were) and the
  workspace holds only the other stages' row scratch (13000 floats a row of a part) beyond a chunk. A chunk reads every expert
  of the layer once, so a width between two chunks gains nothing and costs the experts' second read over fewer rows: two
  R9700s, `--vram 30`, a fresh 242K read, 50.0 s at 4096 rows, 50.97 s at 5120 (2 x 2560), 50.05 s at 6144 (2 x 3072),
  49.1 s at 8192 (2 x 4096; 48.9 after a pause, three reads in a row 50.5, 49.12, 49.13), 95K 18.4 and 18.1 s (4096, 8192),
  32K 6.0 s at 8192 once its staging is pinned. Widths are therefore the multiples of 4096, and the width is 8192, not 12288: a
  batch's halves of 4096 rows let each device send its rows beside its own work (a DeltaNet layer's projections of its rows, the
  MoE's chunks of its rows: `qwen_gather_fork`), halves of 6144 let neither, and every exchange kernel of a 12288-row read sat on
  the stream alone (a 32K trace: ~1.0 s a device of 6.65). UD-IQ1_M, the prefill example, two runs each, 12288 against 8192 rows:
  240K 38.94/39.41 against 38.40/38.43 s, 120K 18.83/19.02 against 18.48/18.50, 60K 9.41/9.52 against 9.21/9.23, 20K 4.35/4.34
  against 4.28/4.31; chunks of 3072 laid on a 12288 batch's halves gave the fork but no gain (39.29/39.38 s).
  What a row of a batch cost in VRAM on each device was 350908 bytes: the experts' workspace 197208 (49302 floats), the decoder's
  61456, the MTP rows 40960 and embeddings 10240, the sums' inbox 20480 (two slots of a row's 2560 floats) and the peer link's
  20564 (inputs, partials and routes), 1.34 GiB at 4096 rows and 2.68 at 8192. Beside the weights, with the drafter and K/V in
  host memory, the placement had 145 MB left at 4096 rows (6144 rows lacked 0.08 GiB, 8192 0.33, 12288 1.16, 16384 1.98): the
  K/V stage, which grows into what is left and decode reads its prefixes from, took it. Three workspaces were larger than
  what they hold. The sums' inbox needs the halves of a batch's rows (2568 FP16 values a row, half of them each: 5136 bytes a
  row, `sums_capacity`) and the shared indexer's selections of a span (a 2048-row span's 512 blocks of 16 bits): 21 MB at 4096
  rows, not 84. The peer link of layers in parts carries only a decode pass's rows (its split output head's half of the
  vocabulary for eight rows is 388 rows of the inbox): 1024 rows, 21 MB, not 84. The experts' workspace of a layer in parts
  needs 32982 floats a row (`moe_compact_row`): its prompt batches run the grouped FP16 path, whose products and inputs are halves
  in 4800 of the gate and up scratch's 14080 floats, with no F32 product rows (7040), so 16320 floats a row were never
  read: 515 MiB at 4096 rows, not 771. The same bits (every digest of a batch up to 4096 rows is as it was, layer split included)
  and 0.54 GiB left at 4096 rows instead of 145 MB: the stage grows into it (decode of 200 tokens after a 95K read, 22.21 ms a
  pass with the stage at 625 MB, 21.81 with 1059; the passes after shorter prompts the same). 8192 rows take 482 MB of it (the
  decoder's 252, the MTP's 210, the sums' 21), which leaves the stage 97 MB beyond its start (decode at 95K 22.09 ms a pass, as
  it was); 12288 rows lack 0.49 GiB and 16384 rows 1.14. A short read, an image, the warm-up pass, a batch given, partial
  residency, one GPU, the layer split and DeepSeek are not widened. The staging buffers of the rows (two page-locked buffers each
  for the MTP layer's, the first layer's and the PLE layer's embeddings, 84 MB each at 8192 rows, a GiB over the two devices) are
  pinned on a thread of each device from the end of the load (`sd_row_staging_prefetch`), at the size of the widest batch, and the
  first batch that stages rows takes them. The first wide read otherwise grew them as its batches asked: 0.06-0.08 s for each of
  the six pairs, and the MTP layer's asked 8191 rows in its first batch and 8192 in the next, so it grew once more: device 0's
  growths of it took 1.34 s each, with a batch queued on that device (device 1's 0.07-0.08 s). A 32K read after an 8K one in the example
  took 6.30 s the first time and 5.62 the second, now 5.64 and 5.62; a served 32K read 6.47 s, now 5.77. Pinned beside the
  weights' reading (the first try) it held the load up by 0.3 s, so it starts once they are read, and the warm-up's first batch
  waits for it. A 242K read ran in 49.1 s. Of the kernels' time of a 242K read (400.8 us a token at 4096 rows, both
  devices, 394.3 at 8192) the weights' expansion went from 14.4 to 9.0 us, the devices' signals from 15.3 to 11.3 and the large
  GEMMs from 71.1 to 68.8; the casts took 1.5 more, the experts' kernels 0.9, the residual updates 1.1.
- **Fewer, fuller launches in a pass** (from a kernel trace at 20K). Every Q8 unit of Q4_K, Q6_K and IQ4_XS is
  staged with Q5_K's pad: a row's lanes read its units 128 or 64 bytes apart, on the same LDS banks, so four
  vectors took twice one's time (a 2560 x 6144 Q6_K out projection 50 to 29 us at four rows). The shared
  expert's mix goes up as the BF16 row it is, one launch with the router. The rows to the helper and its
  flag are one single-block kernel. A partial acceptance replays every DeltaNet layer of a span in one
  launch (a launch a layer was ~330 us ahead of the drafting). The drafter's dense projections but its
  router (BF16, a fifth of a draft step) go up as Q8_0, as the HyperConnections do; only the drafts
  depend on them. A pass at 20K: 1 row 16.1 to 15.4 ms, 4 rows 26.5 to 24.3.
- **One wait a verification.** The first layer, the PLE layer and both spans are queued one after the other,
  the rows handed GPU to GPU (sd_prefill_handoff), and the head reads them where the last span left them and
  hands them back with its tokens: one host wait where there were four. With a cut that keeps at most 64
  (the card's top_k 20, no penalty), the head picks each row's top_k on the GPU (value first, the lower token
  on a tie, as the host's scan orders them) and the host draws among those: the same distributions and
  draws, at a seed the same tokens, without 2 MB of logits a pass. The PLE key and value projections go up
  as Q8_0 too, a row read thread is woken a job (all 128 for a decode row's 16 rows cost the pass ~0.1 ms),
  and two waves share an HC row's units. A pass at 20K: 1 row 15.4 to 15.2 ms, 4 rows 24.3 to 23.8.
- **Kernels the trace showed slow.** The HC row back on one wave (two waves' sums made each block take the
  stream's mean squares twice: 16.7 to 20.6 us at four rows), and for one or two rows 32-row blocks that stage
  the stream's x * norm in LDS once (12.5 to 9.4 us at one row; at three or four the 30-40 KB left a CU one
  block). A decode or verification row's block selection takes the register-held 1024-thread kernel the long
  prompt chunks take (41 to 37 us at 20K). The head's top-k is found by each wave in shuffle rounds and then
  by the block's first wave (a chunk 42 us with a block-wide best each round, two barriers apiece). A pass:
  20K 1 row 15.3 to 14.8 ms, 4 rows 23.8 to 23.4; 60K 4 rows 28.3 to 27.2.
- **Expert kernels of a format.** The decode stages run the kernel of the layer's routed format (gate and up
  alike), with the shared expert's down rows of IQ4_NL or Q8_0 beside: 70-118 VGPRs where the kernel of every
  format took 186 (eight waves a SIMD), so a gate or up row takes 8 lanes (10 units each, not 20 for 4 lanes):
  1 row 26.9 to 19.9 us. The shared expert's gate and up (whose F32 or Q8 rows in that kernel took 204) run on
  the Q8 GEMV on a side stream, forked and joined by events (graph branches). A pass: 20K 1 row 14.8 to 14.3
  ms, 4 rows 23.3 to 22.5; 60K 4 rows 27.2 to 26.4.
- **K/V stage grown after loading.** The stage that mirrors every host K/V state's prefix in decode was a
  sixteenth of the budget, 37K to 43K positions a layer (split over six or seven states), so a 60K decode's
  attention read the positions past them over the bus. After loading (and any expert slots) it takes the VRAM
  left beside the placement's slack, up to every state's whole context: at `--vram 30` 87K positions on the
  first GPU and 51K on the second. A pass at 60K: 1 row 15.7 to 14.9 ms, 4 rows 26.4 to 23.6 (62K: 31.1 to
  26.4); 20K and the first tokens unchanged.

### 8.1 Images

The GGUF repository's `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (encoder and projector, one file for every bundle, pinned by
size and SHA-256) sits in the bundle's directory or the one above it, or is named by `--mmproj`; `straydog setup` fetches it.
The worker hashes it at the start through the page cache, so none of it stays in memory until an image comes. A wrong or
missing file leaves the model serving text: images are refused with what is wrong (`/v1/models`' `meta.vision`, `/props`'
`modalities.vision` say whether it reads them).

How an image is read (`qwen_vision.rs`, after transformers' `qwen3_5` vision model, `Qwen2VLImageProcessorFast` and llama.cpp's
`qwen3vl`):
1. **Size.** `smart_resize` with factor 32: at least 65536 pixels, at most 4096 merged tokens (llama.cpp's limit; the
   processor's own 16777216 pixels would be 65536 patches). Bicubic as Pillow does it, values `(x - 127.5) / 127.5`.
2. **Span.** The template's image part is a marker of its own (§7.5). Its place takes `<|vision_start|>`, one position a merged
   token, `<|vision_end|>`, with ids from 2^31 up made from the image's digest: a held sequence continues only with the
   same image, and the rows of the last images are kept, so a later turn re-reads nothing.
3. **Encoder**, on the CPU, every thread: patches in merge-block order through the two temporal filters (a still image is
   two equal frames), the position table bilinearly with corners aligned, 27 blocks of full attention with axial RoPE (theta
   10000, row on the first 18 pairs of a head's 36, column on the rest), and the merger. Each product reads the BF16 weights
   where they are mapped and sums in F32: the mapping goes when the image is encoded.
4. **mRoPE.** A token has (t, h, w): text one position on all three, an image's tokens the position where the image starts,
   plus their row and column. The next text goes on from there by the grid's longer side, so past an image a token's rope
   position is its K/V index less a delta (`rope_of`). Each rotated pair takes its axis by its index mod 3, which on text is
   the one position every kernel always used. The K/V, the blocks and the history go by the index alone.
   - A decode or verification row is text: beside the GPU position scalar lies its rope position, the same number unless a
     delta is set (`sd_rope_delta`). A replay reads both from memory. Text-only passes run the same kernels and launches.
   - A prefill batch of a sequence with images reads a table of three a row (`sd_rope_rows`), with the row of the first
     position of the block its first row is in: a pooled block turns by its first token's position, which may lie in an
     image or in the last batch. Only such batches launch `qsa_normalize_axes` and `qsa_pool_axes`.
5. **The rest of a pass.** PLE's n-grams hash `<|image_pad|>` at an image's positions, as the reference reads the ids before their
   rows go in. Routing is as for any row. A batch over image rows runs as a batched prefill even when short.
6. **Drafter.** It works over images as over text. Its layer pairs each hidden row with the row of the token after it, at an
   image's position the image's own row (llama.cpp's MTP graph takes `inp->embd` there), at the same rope positions as the
   model's layers: a table in batches, the delta in the reply's rows. So a conversation holding an image keeps its speed.

### 8.2 Qwen4-35B-A3B

Qwen4-35B-A3B is the same `qwen4exp` architecture at other sizes (`shape.rs`), served by the same kernels compiled for its sizes
beside Qwen3.8's: 40 layers, a hidden width of 2048, 16 attention heads and 32 DeltaNet value heads, 256 experts of width 512 with
8 routes, a HyperConnection rank of 256 and PLE rows of 128. It declares 1,048,576 tokens and is served at most 262,144, what the
GPU library addresses; its state takes 23,936 bytes a token.
- **Bundles.** Unsloth Dynamic 3.5 `UD-Q4_K_XL` (36.6 GB) and `UD-IQ2_XS` (24.5 GB, low-VRAM): each has two shards (sharing the
  identical 11.52 GB `IQ4_NL` Engram second shard) and the official tokenizer, template and config files. The MTP layer is in the
  first GGUF, and the vision encoder is pinned as Qwen3.8's is (§8.1). Other quantizations run unpinned (`LOCAL`). Its template
  renders the reasoning levels it takes. Setup offers it after Qwen3.8 (§9).
- **Drafts.** Its own MTP layer drafts unless `--model-draft` names a DFlash2 drafter, which then drafts from the next layer's
  attention input (that layer's HyperConnection mix of the normed streams), as it was trained. Greedy chains are cut at 0.35 (its
  passes are about 8.5 ms on two R9700), drawn drafts at 0.3.
- **One RDNA4 GPU.** Prompts in batches of 2,048 rows, long ones of 4,096; every prompt scans DeltaNet in chunks and fuses its
  HyperConnections; a prompt's MTP rows stay on the device; the decode's experts run through the INT8 K-quant pairs, fused
  `moe_qwen4_router_shared` (96 blocks = 32 router + 64 shared gate/up+SiLU blocks covering full width `F=512`), and MTP/DFlash2
  drafts read the draft vocabulary.
- **Two GPUs.** As Qwen3.8's layers in parts, with every expert on both devices for a prompt where the VRAM holds them ("Experts
  on both GPUs" above). In TP=2 DFlash2 mode, `dflash2_draft_and_head` (shape/initialization pre-check) and
  `dflash2_draft_and_head_batch` (slot/noise pre-check) pre-validate both ranks and launch both GPUs concurrently via `on_both`
  (settling SumLink on launch or head failure), and `dflash2_sum_conv_add_kernel` / `dflash2_sum_conv_add_batch_kernel` reload
  `branch_out` post-barrier for zero scratch spill (`private_segment_fixed_size = 0`).
- **RDNA4 HyperConnection finish & MoE down.** On RDNA4, Qwen4's `hc_decode_finish_q8` quantizes each 32-element group of the
  low-rank `SiLU(mean)` activation in-warp to INT8 and computes the `up` projection with `v_dot4_i32_iu8` (zero `int8 -> fp16`
  conversions, halved inner dot instructions, 288 B/token LDS, 0-ULP batch invariance across `V=1..8`, verified against F32 HC
  weights in unit tests; empirically observed 11/12 vs 8/12 with the prior FP16 finish in greedy matches against `STRAYDOG_HC_Q8=0`
  on 12 prompts), and matches CUDA's `hc_decode_finish_q8_cuda` by restricting `inverse`, `norm`, `x`, and `hc_sigmoid(total)`
  loads/evaluations to `sub == 0` lanes (87.5% reduction). `resident_expert_down_kq8` skips `xs` accumulation when not required by
  Q6_K/Q8_0.
- **Step B full optimization (64-row 8-seat E2, real physical VRAM SharedPaged, Host Park preemption, batched prefill).**
  - *Transport & lossless stopping.* HTTP listener enables `TCP_NODELAY`; `dflash2::Policy` builds a lower-convex predicted latency
    curve `T(k)` (`StepStopper`) with greedy `top_prob` NaN guard and sequential pre-draw stopping so speculative acceptance remains
    mathematically lossless.
  - *Shared 256-token Paged KV (`SlotLayout::SharedPaged`), `experts_both` admission, & GPU0 Vision protection.* Full-residency Qwen4 sizes its shared physical
    KV + sparse-indexer page pool (`PAGE_TOKENS = 256`, `+256 B` GDDR6 channel pad, LDS `k_ptrs`/`v_ptrs` cache, strided 128-group
    scan, `SD_KERNEL_ACQUIRE` device-scope coherence, OOB guard flag verified on slot completion) from real physical VRAM headroom
    (including `--parallel auto`), accounting for `SharedPaged` reservation during `experts_both` admission so 2×R9700 retains
    `experts_both` across 8 VRAM-resident seats (`57.4 / 61.0 GiB`, 64K prefill **11,805 tok/s**). Short TP=2 prefills gate
    `moe_rows` symmetrically on `min(own.count, other.count) >= 128 && batch_half(d, least)` so prompts under 256 rows use TP=2
    128-expert FP16 gather/scatter instead of reading all 256 experts on both GPUs (note: F32 `moe_rows` vs FP16 gather/scatter
    differs in rounding order at `< 256` rows). On 1×R9700 (`28.3 / 30.5 GiB`), GPU0 Vision encoder + scratch headroom is reserved
    so `--mmproj` stays resident without evicting KV seats. `PagedKvAllocator` tracks `Active`/`Cached`/`Free` states, atomic prefix
    CoW, per-slot `pending_initial` reservation, and synchronized checkpoint renames/swaps (`root` ↔ `root_before`, `turn` → `prior`,
    `mark` → `mark_before`), falling back cleanly to continuous KV if setup fails.
  - *64-row verify, 6-bucket fixed-grid E2 graphs, RDNA4 INT8 WMMA, & host gap compression.* GPU verify capacity expands to
    `qwen_verify_max = 64` across GEMV, `hc_q8_wide` (RDNA4 INT8 WMMA with fused `HcCopyBatch`), F16 `HeadLora`, PLE,
    Expert-Grouped MoE (512-bit parallel LDS worklist `moe_build_decode_worklist_kernel`, `held_count` grid, `moe_grouped_pairs_kq8`
    with hoisted Q4_K nibble unpack + `uint4` loads, `moe_grouped_down_kq8`, 2D 64-WG `moe_shared_down_wide_kq8`), QSA,
    `q8_soa_wmma_kwave8`/`mtile` (8-wave parallel 8 KiB LDS reduction, `M_TILES >= 2` `sched_barrier`, 64-bit `link_send64` PCIe
    packing), `qwen_part_sum` (CU-aware read-ahead cap + 1-row/block `full_row` for `steps = 33..=64`), and DFlash2 (RDNA4 16-row
    Q8_0 SoA + INT8 WMMA + CU-capped multi-block `dflash2_sum_conv_add_batch_kernel`; 0 B scratch spill across all audited Qwen4
    kernels, `SPILLS=59` baseline unchanged). E2 decode serves 2..=8 concurrent seats at full DFlash2 width (`8 × 8 = 64` rows) using
    fixed-grid 6-bucket graphs (`B_pad ∈ {8, 16, 24, 32, 48, 64}`) with coupled padding-row skip, split static/dynamic
    `E2StaticTable` + `E2BatchMeta`, 1-wakeup `rayon` parallel DFlash2 selector (`seats >= 3`), zero-`switch_slot` Stage 1 & Step 4c
    commits (`vram_slots >= 2`), cached MASK embedding + batched anchor/PLE fetches, batched Phase 4 commits, and E2-only
    pass-boundary yields (zero per-token yield overhead when `active == 1`). On `N=1`, `step_stopper_for_drafted_pass` keeps `k == 0`
    pre-draw above `0.12` to prevent prose 0-draft lock-in, and specialized `N=1` MoE/part_sum templates + 1-read `SH_TILE=8` shared
    down minimize single-stream pass latency. Verbatim n-gram long matches (`QWEN_LONG_MATCH`) allow up to 13 copied drafts
    (`<= 14` rows), while DFlash2 stays locked at its empirically optimal trained `block_size = 8` (`7` drafts).
  - *SharedPaged Host Park preemption & automatic restore.* Under pool exhaustion with concurrent sessions, `PagedKvAllocator` issues
    persistent `ParkTicket`s (`admit_seq`, `slab_bytes`, `worst_pages`, `initial_committed_pages`) and selects the youngest
    non-Pinned ticket-holder as victim; `park_slot_to_host` copies active KV/indexer/GDN/PLE/DFlash2 ring state via D2H into a
    pre-allocated 4-byte-aligned host `Box<[u32]>` slab (allocated outside `engine.lock()`), freeing VRAM pages for surviving seats,
    and automatically restores parked tasks in `admit_seq` order (`try_admit_restoring`, `defer_restore_until_release` anti-thrash
    latch, fail-closed restore cleanup, `MAX_BYPASS_SKIPS = 8` bounded bypass, `ram_low` solo-1 guarantee).
  - *1-pass short-prompt capture & multi-request batched prefill.* `capture_possible` extends in-batch trailing `"turn"`/`"step"`
    checkpoint capture (`CAPTURE_TAIL = 12`, with `qsa_save_history` preserving all `qsa_history = 16` indexer ring rows for safe
    resume) to fully resident non-pipelined reads (`!could_pipeline`, covering all single-batch reads and non-`keeps_mtp_rows`
    single-GPU reads, independent of drafter/speculative settings so drafted and undrafted runs keep identical batch boundaries),
    cutting short-prompt TTFT nearly in half. `prefill_span_multi` /
    `prefill_span_parts_multi` / `prefill_ple_multi` batch 2..=8 text prefills in one 3-stage pass (shared FP16 input projections &
    Grouped MoE → per-slot DeltaNet/PLE/Paged QSA → shared FP16 output projections), skipping tiny `< 256`-token trailing non-`root`
    splits in batched multi-slot prefill, dynamically capping prefill chunks to `min(batch, 1024)` when decode is active, flushing
    ready first-token logits immediately (`needs_first_token_flush`) before E2 entry, and isolating per-slot post-processing errors.
  - *Measured BetterBench (`--with-cache --passes 10 --reasoning-effort none`, `UD-Q4_K_XL` + DFlash2 + `langfix-ja` LoRA).*
    2×R9700 (`--parallel 8`): single-stream combined **350.0 tok/s** (TTFT p50 55 ms, update p99 12.0 ms), concurrency aggregate
    **298.9 / 415.2 / 567.5 / 740.1 tok/s** at levels 1/2/4/8 (48/48 OK, TTFT p50 **50.2 / 59.2 / 81.4 / 96.7 ms**, 136.5 tok/s
    per-req median at level 8), prefill **8,904 → 11,805 tok/s** (2K → 64K), multi-turn cache **99% hit** (TTFT 45.8–47.0 ms).
    1×R9700 (`--parallel 8` / `--parallel auto`): single-stream combined **264.7 tok/s** (TTFT p50 62 ms, update p99 16.4 ms),
    concurrency aggregate **220.7 / 308.7 / 415.8 / 530.2 tok/s** (`--parallel 8`, TTFT p50 **61.4 / 74.0 / 101.9 / 126.6 ms**) and
    **212.5 / 306.6 / 414.7 / 513.2 tok/s** (`--parallel auto`, TTFT p50 125.9 ms at level 8) at levels 1/2/4/8 (48/48 OK), prefill
    **6,353 → 6,637 tok/s** (2K → 64K), multi-turn cache **99% hit** (TTFT 50.6–52.4 ms), live `--mmproj` Vision image encode
    resident on GPU0 (`0` warnings/OOM).
  - *GGUF dequantization acceleration (Marlin-K16 16-row SoA, zero-LDS WMMA/MMA, CUDA Q8_0 SoA, & packed FP16x2).*
    - *Phase 1.* RDNA4 `MoeUnit<12/13/14>` decodes `Q4_K`/`Q5_K`/`Q6_K` via packed FP16x2 instructions with a finite-range guard
      (`< 65408.0f`, falling back to F32 scalar + `moe_store8_sat` on extreme scales to prevent `0 * Inf` NaNs); CUDA
      `IQ4_NL`/`IQ4_XS` prefill paths (`moe_gemm_cuda_q8.hpp`, `moe_gemm_cuda.hpp`, `muse_prefill_q8_wmma.hpp`) use branchless
      4-byte `gemv_iq4() ^ 0x80808080u` LUT vectorization (Tier 0 0-ULP).
    - *Phase 2 (Marlin-K16 `MatrixLayout::KQuantK16 = 3`, 0 B extra VRAM).* `kquant_marlin_soa_common.hpp` / `kquant_marlin_soa.hpp`
      repack `Q4_K`/`Q5_K`/`Q6_K` in-place into 16×256 tile-units (`16 × {144, 176, 210}` B) with a K16-interleaved 32-byte
      bijection preserving 16-row slice invariance and strict fail-closed host guards (`soa_mark_no_repack`, `soa_erase_all`,
      `--gemm f32` native preservation). `finalize_resident_experts` repacks routed MoE `gate+up` pairs (`Q4_K`/`Q5_K`) and `down`
      (`Q5_K`/`Q6_K`) while blocking shared-expert and cross-role aliases, powering coalesced 16B readers on both RDNA4 HIP
      (`resident_expert_*_kq8_k16`, `moe_grouped_*_kq8_k16` with Tier 0 0-ULP across `V=1..64`, `MoeUnitK16` FP16 WMMA,
      `resident_kquant_k16_launch`) and CUDA (`resident_expert_*_k16`, `moe_gemm_cuda_q8` K16 fetch, `resident_kquant_k16_launch`).
      For dense matrices (`STRAYDOG_DENSE_K16`, `sd_repack_kquant_soa`) and CUDA `Q8_0` 16-row SoA (`q8_soa.hpp`,
      `d.cuda_q8_soa_enabled = true`), `V=1..4` kernels and zero-LDS `gemv_q8_wmma_soa` (`V=5..64`) share identical K-split
      reduction order for Tier 0 0-ULP parity across `V=1..64` vs native AoS, and `draft_gather_rows_q6k_k16_soa` enables `Q6_K`
      `lm_head` repacking alongside `draft_vocabulary`.
    - *Measured impact (`UD-Q4_K_XL`).* All 40 layers' routed experts repack in `0.29 s` (1×R9700) / `0.58 s` (2×R9700) with
      **0 B extra VRAM**. On 1×R9700 (MTP-3), warm `N=1` decode improves `204.6 → 217.1 tok/s` (**+6.1%**). On 2×R9700
      (`--parallel 8`, DFlash2 + `langfix-ja` LoRA, BetterBench `--quick --reasoning-effort none` vs pre-Phase-1 `dev/0.1.38`),
      single-stream combined decode improves `357.6 → 368.1 tok/s` (**+2.9%**), `@2`/`@4` aggregate `422.9 → 430.2` / `567.3 → 573.7`,
      `@8` per-req median `135.8 → 140.2 tok/s` (**+3.2%**), and prefill `8,944 → 9,132` (2K, **+2.1%**), `11,201 → 11,365`
      (16K, **+1.5%**), and `11,797 → 11,969 tok/s` (64K, **+1.5%**, 1%-low `10,732 → 11,893`); `examples/prefill` warm 16K/32K
      reaches **13,025 / 13,040 tok/s** with 3/3 Top-1 agreement vs `--gemm f32`. In `head_bench` (`Q6_K` 248,320×2560, bit-exact
      64-bit digests), RDNA4 rises `622→628` (`V=1`), `612→621` (`V=2`), `608→615` (`V=3`), and `584→608 GB/s` (`V=4`, **+4.2%**),
      and RTX 5070 Ti CUDA `V=1` rises `763→773 GB/s`.
- **CUDA.** The Q8_0 HyperConnection decode multiplies with dp4a; dense `Q8_0` and `Q4_K`/`Q5_K`/`Q6_K` use 16-row SoA / Marlin-K16 with zero-LDS `gemv_q8_wmma_soa`.
- **CPU.** A partially resident placement's experts (K-quants) on AVX2 and AVX-512; setup finds a 4 GiB GPU holds it on Linux.

## 9. Command line, configuration and setup

With no subcommand, `straydog` is the server, as llama-server is. Every setting is an option,
named as llama-server names it where it has the same setting.

| Option | Meaning | Default |
| --- | --- | --- |
| `-m, --model DIR` | model bundle directory, or its first shard | the settings `setup` wrote |
| `--model-name NAME`, `--provider NAME`, `--quant NAME` | the bundle's three labels, where the directory alone does not say | detected from the pinned files |
| `-md, --model-draft DIR` | Qwen3.8's MTP or DFlash2 drafter (directory or GGUF) | none |
| `--mmproj FILE` | Qwen3.8's vision encoder and projector (§8.1) | a `mmproj-*.gguf` in the model's directory or the one above it |
| `--draft-max N` | most drafts per pass (0 turns speculation off; up to 15 with Muse-Glimmer DFlash2, 7 with Qwen DFlash2, 3 with Qwen MTP, 1–5 with NemoChonk MTP) | 11 with Muse-Glimmer DFlash2, 7 with Qwen DFlash2, 3 with Qwen MTP, adaptive 1–3 with NemoChonk MTP (`--draft-max` caps it; `STRAYDOG_NEMO_MTP_DRAFTS` / `STRAYDOG_NEMO_MTP_ADAPTIVE` also apply) |
| `-c, --ctx-size N` | context in tokens, at most the model's own: Qwen3.8 and Qwen4 262144, DeepSeek-V4.1, Inkling-2-Mini, Muse-Glimmer and NemoChonk 1048576 (Inkling: at most what its GPUs' VRAM holds, §13) | 262144 |
| `-b, --batch-size N` | prefill batch, 1-4096; DeepSeek-V4.1: up to 32768 | from the GPU budgets in all: 256 under 8 GiB, 1024, 4096 from 48 GiB; Qwen4-35B-A3B alone on one RDNA4 GPU 2048; DeepSeek-V4.1 (§7.2), Muse-Glimmer (§14) and NemoChonk (§7a) choose their own from GPU memory; Inkling-2-Mini: 8192 or 2048 (§13) |
| `--expert-floor W` | partially resident speed-first switch: skip CPU-routed experts with router weight below `W` (`0..=1`) | `0` (every route computed) |
| `--expert-keep N` | DeepSeek-V4.1-Flash-1214 opt-in routed-expert cap (`256..=384` or `all`) | `all` (`384`) |
| `-gpu, --gpu LIST` | GPU ordinals (`-dev`, `--device` also accepted) | `0` |
| `-sm, --split-mode MODE` | `experts`: every layer split across the GPUs; `layer`: ranges of layers | `experts` |
| `--vram GIB[,GIB...]\|auto` | VRAM budget for every GPU, or one per GPU (`30,10`) | `auto` (§5) |
| `--state-ram GIB` | host memory for sequence state | what the context needs |
| `--row-cache MIB` | row cache of the PLE and Engram tables; 0 reads them through the page cache | 256; Qwen3.8's PLE table: as the host memory allows (§4.2) |
| `--expert-ram GIB` | host tier for experts outside VRAM | 85% of host memory less Straydog's other host memory |
| `--data-dir DIR` | verity trees and warm-up state | `.straydog` in the model directory |
| `--no-prefix-cache`, `prefix_cache = false` | keep no state of the first request's system block on the drive (Windows and Linux, §6.4) | the state is kept |
| `--keep-conversation`, `keep_conversation = true` | when the server stops on purpose, keep the state of the conversation held last, sealed for the user, for the next start (Windows and Linux, §6.5) | off |
| `--stop-on-stdin` | stop on a line `stop` on standard input, as Ctrl+C stops (§6.5) | off |
| `--gemm fp32\|fp16`, `--gemm-min-batch N` | precision of large products, smallest batch that uses GEMM | fp16, 2 |
| `--host`, `--port` | listen address | 127.0.0.1, 8080 |
| `--api-key KEY`, `--api-key-file FILE` | a Bearer key the server then requires | none |
| `--alias NAME` | model id in `/v1/models` and answers | `<model>-<quant>` |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--seed` | sampling when a request gives none | the model card's for the request's mode |
| `--reasoning-effort E` | none, low, medium, high, max | high |
| `--startup-timeout S`, `--log-file FILE`, `-v` | operations | 180 s, stderr |
| `--config FILE`, `--print-config` | settings from a TOML file; show the settings in effect and where each came from | |

**Precedence.** Options, then `STRAYDOG_*` environment variables, then the config file, then
defaults. One `clap` definition gives most options and variables, and the file uses the same
names (exceptions: `--lora`, `--lora-scaled`, `--no-prefix-cache`, `--keep-conversation`, and
`--stop-on-stdin` have no environment variable; TOML uses `prefix_cache` instead of
`--no-prefix-cache` and omits `--stop-on-stdin`).

The worker receives the allowlisted engine variables in `straydog_isolation::ENGINE_VARIABLES`
(89 variables; §3), including the `DS41_*` development controls for DeepSeek-V4.1 (`DS41_DSPARK`,
`DS41_DRAFTS`, `DS41_DSPARK_RESIDENT`, `DS41_PROFILE`, `DS41_Q8`) and `STRAYDOG_*` runtime/kernel
switches. `DS41_PROFILE` also makes Qwen3.8's request report its decode in phases
(milliseconds a token, and a pass's by its rows: drafting, the first layer, the PLE rows, each
device's layers, the head, the commit). Partially resident, it also gives a token's routes by where
they ran and its swaps, the slots, and what of the layers' time the host waited for routes and spent
computing them.

**Subcommands.**
- `straydog setup`: the first run.
- `straydog fetch -m DIR [--model-name NAME] [--provider NAME] --quant NAME`: download, resume and authenticate a
  bundle, with its extras; the labels that name one bundle will do.
- `straydog verify`: authenticate a bundle and build its verity trees.
- `straydog fetch-mtp`: build Qwen3.8's MTP drafter.
- `straydog fetch-dflash`: download and convert Qwen3.8's DFlash2 block-diffusion drafter (`Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf`).

`fetch` and `verify` build each shard's verity tree into the data directory and keep it only when
its digest is the pinned one. The server builds the trees it lacks the same way before the worker
starts. When the data directory cannot be written, the start fails, naming `--data-dir`.

**`setup`** asks a few questions on a terminal; every answer is also an option, for scripts.
1. It looks at the machine: each GPU's name and memory, the host memory the server measures, the
   free space where the models would go.
2. It lists the pinned bundles that can run there, with their download sizes and what each
   needs, and marks one recommended:
   - The fit is the placement's own accounting over each bundle's footprint
     (`asset_footprint.json`, from the shards' headers). That covers the dense weights, the
     routed experts, the tables read by row, the state a token of context takes, and each
     model's measured working memory (`setup/catalog.rs`).
   - A model gets the largest of 262144, 131072, 65536, 32768 and 16384 tokens that fits. Setup
     writes `ctx_size` when that is less than the default.
   - The first model, in the order DeepSeek-V4.1, Qwen3.8, with a bundle that VRAM and
     RAM hold alone is recommended, with its best bundle in that class. Failing that, the bundle
     that reads least from the drive is. Qwen4-35B-A3B, Muse-Glimmer-1.5-30B, and
     NemoChonk-Nano-95B-A7B-Preview are offered after them and recommended only where no earlier
     model runs. Retired models (DeepSeek-V4.1-Flash-1017 and Inkling-2-Mini) are not offered by
     `setup` unless named explicitly.
3. It asks where the models go. The default is the platform's data folder:
   `$XDG_DATA_HOME/straydog/models` or `%LOCALAPPDATA%\Straydog\models`. The bundle goes in
   `<dir>/<model>/<quant>`.
4. It checks the free space and asks which extras to add: DSpark and the vision encoder for
   DeepSeek-V4.1, MTP (or DFlash2, `--dflash`) and the vision encoder for Qwen3.8, DFlash2 and the vision
   encoder for Qwen4-35B-A3B (its MTP layer is in its own GGUF).
5. It fetches as `fetch` does.
6. It writes `config.toml` in the platform's config folder. The file is written whole and
   renamed, keeping the earlier one as `config.toml.old`.

A plain `straydog` reads that file when no `--config` and no model are given. A server started
with a model of its own reads no file it was not given.

## 10. API

- **Endpoints.**
  - `GET /health` (no key needed): 200 when ready, 503 while loading (with progress), 500 after a
    fatal engine error.
  - `GET /v1/models`, and llama-server's `GET /props` and `GET /slots` (the context as `n_ctx`).
- **`POST /v1/chat/completions`,** streaming (SSE `chat.completion.chunk`) or not:
  - messages: system (and developer), user, assistant (content, `reasoning_content`,
    `tool_calls`) and tool; and `latest_reminder` where the model's template renders it (DeepSeek-V4.1's, its
    `<｜latest_reminder｜>`), for a client's own notes beside a user's message, which the model then reads as not the user's.
    `/props` and `/v1/models`' `meta` say `latest_reminder: true` for such a model; any other refuses the role;
  - content as a string or text parts. For a model that reads images (`/props`
    `modalities.vision`), user and tool content may also hold `image_url` with a `data:` URL, or
    `image` with a base64 source. The server fetches nothing. An image sent before may be named by the SHA-256 of its encoded
    bytes, `image_url` `sha256:` and 64 lowercase hex digits, while the worker keeps its rows: a conversation sends all its
    images with every request (an agent's day of page checks, 97% of 4.3 GB over 308 requests). A request naming one it no
    longer keeps (its rows went, or the worker started again) fails before anything runs with the error `type`
    `image_not_held`, its conversation left as it was, and the client sends it again with the bytes. `/props` and
    `/v1/models`' `meta` say `image_digests: true` (another server refuses `sha256:` as an invalid request);
  - `tools`, `tool_choice` (`auto`, `none`, `required`, or a function named);
  - `response_format`: `text`, `json_object`, or `json_schema` (the structured-outputs subset;
    other keywords accepted, not enforced);
  - `max_tokens` / `max_completion_tokens`, `temperature`, `top_k`, `top_p`, `min_p`,
    `presence_penalty`, `seed`, `stop`;
  - `suppress`: `not_cp932_han` (§6), listed in `/props` and `/v1/models`' `meta`;
  - `straydog.reasoning` (boolean): `false` asks this one reply with no reasoning in a conversation that thinks. The prompt
    is the thinking one's as it stands, with the reasoning the template opens after `<｜Assistant｜>` closed at once, which is
    how the template writes back a reply that had none: the request goes on from what the engine holds, and so does the next
    one, sent with the reply's `reasoning_content` empty or left out. (Asked with another `reasoning_effort` or without
    thinking, a DeepSeek-V4.1 conversation is read again from its first token: its template says the effort at the head of
    the prompt.) Only DeepSeek-V4.1 takes it, listed as `reasoning_off: true` in `/props` and `/v1/models`' `meta`; a model
    listed `false` reasons as the request's effort says, and a request that does not think has nothing to leave out;
  - `straydog.tool_writing` (boolean; `checkpoint` is the third key of the `straydog` object): on a streamed request with
    tools, the chunks also carry the calls as the model writes them. The server holds a call's markup back and sends the call
    whole at the end, so a client would otherwise see nothing for the minutes a file takes to write. It is listed as
    `tool_writing: true` in `/props` and `/v1/models`' `meta` (a server without it refuses the key with a 400). The final
    `tool_calls` are the same with or without it; a request that does not ask streams what it always did.
    - A chunk's `delta` may hold `straydog_tool_writing`, a list of `{"index": i, "name": "<tool>", "arguments": "<piece>"}`
      in the order the calls are written. A call's first piece has its `name` and empty `arguments`, as soon as the
      `<function=NAME>` is whole; the next pieces have `arguments` only. `index` counts the blocks of the markup, which is
      the final call's place unless a block the final reading drops (a slip) came before it.
    - A call's pieces, joined, are what the markup read so far makes of its arguments JSON in the final form (key order,
      separators and string escaping as `tool_calls` writes it): all of it when the markup is well formed, otherwise a
      partial string that need not be JSON. They are display data: a repair, a dropped block or markup released as text
      changes nothing in them, and nothing in the answer. Only `tool_calls` is authoritative.
    - A string parameter's text is sent as it arrives, held back only where it could still be the close (and the one newline
      the template writes before it); any other parameter, with its key, once its close is seen. A call written as a block
      of JSON (`<tool_call>{...}`) sends no pieces. DeepSeek-V4.1's DSML calls are sent the same way.
  - `reasoning_effort` (`none` to `xhigh`) and `chat_template_kwargs`;
  - `stream_options.include_usage`.

  Answers carry `reasoning_content` deltas, structured `tool_calls`, and `usage` with
  `prompt_tokens_details.cached_tokens`, plus the engine's `timings`. Sampling controls the
  engine does not implement are accepted only at their neutral value; anything else is a 400.
- **Stream comments and cut replies.** A stream also sends SSE comments, which clients skip: `: prefill done/total` at
  most once a second while the prompt is read, and `: writing` after 5 s with nothing to send while a tool call is held
  until it is whole (for a client that does not take its pieces). A proxy that closes an idle connection keeps the answer.
  A reply cut inside a tool call (max_tokens, a stop string) neither runs the call nor sends its markup as text; the
  answer is the text before it, and `finish_reason` says why it ended.
- **Turns.** A request that ends with a tool message continues the assistant's reply; one that
  ends with a user message starts a new one. That is all the cache needs from a client.
- **Errors** are OpenAI-style objects. Before a stream's first byte, the status says it (400,
  401, 503 loading or busy, 500). After it, an `error` event ends the stream.
- **Security.**
  - The server listens on 127.0.0.1 by default.
  - An API key is optional, and required once given.
  - One engine serializes generation behind a bounded queue, and a request whose client
    disconnects is cancelled. The worker ends it when its current pass ends. A worker that has not
    ended a cancelled generation after 10 minutes counts as hung and is restarted; the server exits
    only if worker failures exceed 3 restarts within 10 minutes.
  - Every client that holds the key shares the engine and its cache, so whether a prompt prefix
    was seen before is observable. Users who must not see each other's prompts need separate
    servers.
- **Dashboard.** `GET /dashboard` is a page compiled into the executable, with a strict CSP and no
  other origin. English by default; the top bar's switch shows it in Japanese (kept in the browser's
  local storage), and `?lang=ja` or `?lang=en` on the page's URL chooses it, as an app that knows its
  user's language opens it.
  - It reads `GET /dashboard/status?since=T`: settings, engine state and placement, the running
    and the latest 120 generations with their speeds and speculative acceptance, what the engine's
    memory holds, and host, process and GPU sensors.
  - It reads `GET /dashboard/model` while its Model tab is open and the status names another
    `engine.overview` version than the page has: the model's structure (from the GGUF headers), each
    layer's placement, and each layer's experts with their place and use counts. This is too much for
    the status, which is read up to twice a second.
  - Both come from an `overview` the worker adds to its `ready`, `done` and `warm_state` frames, and the
    server takes off again: no request is answered with it. It is taken between generations only and waits
    for no GPU work, so it is as of the latest request's end. Memory is counted by part (weights, experts,
    drafter, K/V) where the engine allocates it; "work" is what else its budget has in use. DeepSeek's work
    and K/V buffers count as experts while they are lent to its expert slots.
  - It reads `GET /dashboard/logs?after=N`, and chats through `/v1/chat/completions`.
  - Sensors are read only while a dashboard is open: amdgpu's sysfs, or NVML in CUDA builds.

### 10.1 Timing and cache fields

`timings` is engine-specific; clients must allow fields to be absent. Qwen3.8 reports the
following prefill measurements. Times are seconds, and setup, restoration and early cache
filling are already included in `prefill_seconds`.

| Field | Meaning |
| --- | --- |
| `prefill_seconds` | Time spent prefilling this request's new prompt tokens, including its setup, restoration and queued work settling. |
| `prefill_prepare_seconds` | Long-prefill setup: up-front K/V growth and borrowing of expert-slot VRAM. |
| `prefill_restore_seconds` | Restoring the original prefill workspaces and rebuilding the expert pool after borrowed prefill. |
| `prefill_cache_fill_seconds` | Filling an initially empty expert cache between prompt batches; absent when no such fill ran. |
| `prefill_batch_rows` | The selected batch row limit. Checkpoints and the prompt's end can make a chunk smaller. |
| `rebalance_seconds` | Choosing and filling expert slots after successful prefill, before decode. This is outside `prefill_seconds`. |
| `partial_detail.slot_capacity` | Total expert-cache entries allocated across the selected GPUs, excluding staging slots. |
| `partial_detail.slots_held` | Cache entries assigned to experts, including fills still pending. The legacy `partial_detail.slots` also reports occupancy. |

Capacity and occupancy are separate: a newly allocated cache can have capacity without holding
experts. A restored pool can change capacity when K/V, workspaces or available memory change.
`usage.prompt_tokens_details.cached_tokens` counts reused prompt positions; it is independent
of this expert-weight cache.

The engine's `ttft_seconds` includes work after prefill, such as its final rebalance. A client's
time to first visible text can also include startup warm-up waiting, queueing and transport.
Compare the same backend, quantization, context, GPU budget and batch, and record the initial
expert-cache state and page-locked layer count when comparing startup with a warm request.

## 11. Build and distribution

- `cargo build --release --features hip` (or `cuda`). `build.rs` runs CMake on `gpu/` with the
  vendor's compiler and links the result statically. The architectures come from
  `STRAYDOG_GPU_ARCHITECTURES` (`gfx1201`; `75-real;86-real;89-real;120`).
- A GPU without code in the executable fails at startup, with its architecture named.
- Release artifacts: `straydog-linux-x86_64-hip` (needs the ROCm 10 runtime), `straydog-linux-x86_64-cuda` (built under WSL2;
  needs the NVIDIA driver and CUDA 13's `libcublas.so.13` and `libcublasLt.so.13`) and `straydog-windows-x86_64-cuda.exe` (needs
  the NVIDIA driver and `cublas64_13.dll`, `cublasLt64_13.dll`). Each also comes packed with the README, the license and
  `THIRD_PARTY_LICENSES.txt`: a `.tar.gz` on Linux, and on Windows a `.zip` that carries the two cuBLAS DLLs and NVIDIA's license
  for them. `SHA256SUMS` lists every asset's digest. The model pins are compiled in, so a binary authenticates exactly the
  bundles it was tested with.

## 12. Decisions

- **Rust host, C++ kernels.** The host is Rust; the kernels stay C++/HIP/CUDA behind a C ABI.
  HTTP is `axum` on `tokio`.
- **Pinned bundles, and other files as they are.** A release pins its bundles, authenticated before use. A directory of
  another GGUF of an architecture and size the engine runs is a bundle of its own (`local`, §2), read without pins or trees:
  the files are the user's.
- **Dense weights must fit the GPU budget.** Layers are never computed in host memory; a budget
  below the dense weights is an error. Partial residency covers routed experts only.
- **The model card's sampling by default,** not greedy decoding, which loops on some models.
- **What Straydog makes for a model is kept with it** (`<model>/.straydog`) unless `--data-dir`
  says elsewhere: the verity trees and the warm-up state. The trees are as trustworthy anywhere,
  being checked against the compiled-in digests.
- **The settings file `setup` writes is read only when nothing names a model.** A process manager, or any
  script that names its model, is unaffected.
- **DeepSeek-V4.1's misses are uploaded, not computed on the CPU,** and the store uses LRFU (§5).
  Both were measured against the alternatives.
- **DeepSeek-V4.1's template is Straydog's own** (§7.1): a template that misrenders tool calls
  costs every turn a full prompt.
- **No hybrid INT8 WMMA path for E2 `@8` MoE decode (Phase 3a).** Measured across 22,880 real `@8`
  `MoeDecodeWorklist` invocations on 2×R9700 Qwen4-35B-A3B (`avgV = 27.66`, mean `2.37` routes per
  active expert), `96.9%` of active experts (`86.2%` of routes) carry `< 8` routes and only `0.23%`
  (`1.87%` of routes) reach `>= 16`, leaving `R_TILE = 4` `sdot4` `moe_grouped_*_kq8_k16` strictly
  optimal without extra gather/branch complexity.
- **RDNA4 MoE prefill stays on FP16 WMMA K16 rather than INT8 WMMA (Phase 3b).** On 2×R9700
  (`gfx1201`, Qwen4-35B-A3B `UD-Q4_K_XL`), a full zero-LDS Marlin-K16 INT8 WMMA implementation
  (`wmma_i32_16x16x16_iu8`, fused `product_q8` epilogue) ran `25.7%`–`34.4%` slower than FP16 WMMA
  K16 (`9,681` vs `13,025 tok/s` at warm 16K; `9,672` vs `13,040 tok/s` at warm 32K) and regressed
  logit quality (`KL = 3.81e-2`, Top-1 mismatch at 16K vs FP16 WMMA's `8.16e-3`, 3/3 Top-1 match
  against `--gemm f32`): RDNA4's `177 TFLOPS` FP16 WMMA folds per-group scales into weights once
  with zero VALU intervention across M-subtiles, whereas per-32-group INT8 WMMA bottlenecks on
  `44 TFLOPS` F32 VALU rescaling. The experimental path and switch were withdrawn cleanly.

## 13. Inkling-2-Mini

Thinking Machines' Inkling-2-Mini (GGUF architecture `inkling2_loop`, Unsloth's UD-Q4_K_XL and UD-Q8_K_XL pinned) runs whole in VRAM
where it fits — or with partial residency (CPU experts) on smaller GPUs — from its one GGUF, read on demand as DeepSeek-V4.1's bundles are (`crates/straydog-engine/src/arch/inkling2`, `gpu/inkling2.hpp`).

- **Shape.** 24 layers whose middle twelve run three times: 48 layer slots, each with its own K/V and convolution state. Attention
  without rotary positions: a relative-position bias (a 16-wide projection of each query against a 1,024-row table), a sink logit
  per head, a 1,024-position window in 40 slots and the whole sequence in 8. Short convolutions on K, V and both outputs, attention
  over the depth's block outputs instead of a plain residual, controls that move the looped passes' inputs by messages from the
  pass before, and 128 experts under a sigmoid router (NVFP4 with per-expert scales, the last four layers Q8_0 or BF16).
- **State.** K and V in FP16: the 8 full-attention slots keep every position (32,768 bytes a token), the 40 window slots a ring of
  the window and a batch whatever the context. The context is what the GPUs' budgets have left: each engine is made with none,
  everything else it takes (its buffers, a part's laid-out columns, the parts' link) comes from its device's budget first, and the
  least room over the devices, at most what was asked, holds the full-attention rows. A smaller context than asked starts, and the
  server serves the one the worker reports.
- **Prompts.** Batches of 8,192 rows where every device has 8 GiB or more left after its weights, else 2,048, with no wait between
  them. The dense projections are FP16 GEMMs of the Q8_0 matrices expanded once a call; the F32 router and controls are FP16
  GEMMs too, their inputs cast once, written in FP16 by the kernels before them. A batch's experts are grouped by expert and run
  gate, up and SITU in one matrix-core pass into FP16 activations; the NVFP4 codes become FP16 by byte permutes (the doubled E2M1
  values' low bytes are zero), exact times their scale. The attention runs flash-style on the matrix cores, the bias of a tile's
  distances one more product; the convolutions run over rows in parallel. A GEMM at the engine's creation loads the BLAS
  kernels, so the first prompt does not wait for them.
- **Decode.** One captured graph a token, its position read on the device. The activations are quantized to Q8_0 once (the
  SITU's end writes its own), and the NVFP4 experts and the Q8_0 projections run on 8-bit integer dot products with nothing
  staged in LDS. One launch each: a mix and its norm (a looped pass's two mixes together), the three controls of a looped pass,
  the router with its routing, count and quantization, the attention's split over the keys with its merge and the gate, the
  convolution and the residual with the block's save. The attention splits the keys over blocks in number by the position's
  bucket (a captured variant each).
- **Two GPUs.** Tensor-parallel halves of every slot: each device holds its half of the heads (their projections' rows, the output
  projection's columns), of each expert's gate and up rows and down columns, and of the vocabulary; everything else runs on both.
  The output projection's partial sums are added over the devices' sum link by its GEMV's own launch, the experts' by one launch
  with their combine and the convolution; a prompt's sums go over in 16-byte FP16 writes. A part's column slices are laid out
  again on its device (read as half of each whole row they ran at half the bandwidth).
- **Partial residency.** Where the whole model does not fit one GPU (two take it whole or not at all), the server keeps the
  non-routed weights and the largest layer's experts staged on the GPU, then the K/V of the context asked (up to 131,072 positions:
  an agent's conversation needs it more than a few more experts), and fills what is left with whole layers' experts, the looped
  layers first (they run three times a token); only where not even one layer's would fit is the context cut. The CPU computes the
  rest (AVX-512 VNNI or AVX2 for NVFP4, Q8_0 and BF16), its prompt batches 512 rows. The host's experts are copies checked against
  the files' trees, made once on eight threads, and the mapping's pages then leave the working set. Setup counts this placement
  (`partial_min_vram`). An RTX 5070 Ti with 9.75 GiB of budget (UD-Q4_K_XL) decodes 30 tok/s with 26,334 positions, 25 with
  65,536 and 19 with 131,072.
- **Drafts.** The DSpark drafter (`dspark/`, pinned beside the bundle) drafts on GPU 0 where the whole model is resident: three
  layers over taps of the model's, a recurrent head, verified in passes of up to eight rows. What a 1-token pass and a draft's
  draft-verify-rewind take are measured as it runs; where the tokens a draft keeps do not pay for its passes it drafts three tokens
  instead of seven, or pauses and probes again later. While it does not draft, a pass only stashes its taps (a ring of 256 rows),
  which the drafter reads in one batch before it drafts again: a pause costs the model nothing.
- **Images.** The vision tower (Unsloth's `mmproj-F16.gguf`, pinned, in `mmproj/` or beside the GGUF) runs on GPU 0, its weights
  checked copies on the host uploaded a block at a time; the engine keeps what the largest image takes (338 MiB) out of GPU 0's
  budget. As transformers' Inkling2ImageProcessor, an image is not resized but padded to whole 40x40 squares, one token each (up
  to 4,096; a larger image is scaled down), a transparent one laid over an 8-pixel checkerboard. The tower: 23 blocks of full
  attention (16 heads of 64, an axial rope over value pairs, a class token, layer scales; positions bilinear from a 32x32 table)
  and a merger of each 2x2 block of patches to the model's 2304, FP16 products with F32 sums (rows within 0.006 of the reference's
  F32 ones, a row's cosine 0.99995). The prompt has `<|content_image|>` and one `<|unused_200054|>` a token, whose embedding the
  pass replaces with the image's row.
- **Reasoning effort.** The template takes the level by name (none, minimal, low, medium, high, xhigh) and tells the model its
  thinking effort (0 to 0.99); the model may think at none too.
- **Numerics.** A batch's products are FP16-input matrix products, as a resident model's prefill; the decode's are 8-bit
  integer ones on Q8_0 activations (a short prompt's logits KL 1.5e-4 from the F32 activations', the same top tokens). Two
  devices add their halves in another order than one: where a router's choice is close it can move (KL ~2e-3 on a 2.5K-token
  prompt; one device's own 2,048- and 4,096-row batches differ as much there).

Measured on R9700 (UD-Q4_K_XL, 2026-12-10, an 8,509-token prompt): decode 92.1 tok/s on one GPU and 118.9 on two, 80.5 and
103.5 after the prompt, read in 2.17 s and 1.56 s (3,921 and 5,454 tok/s). UD-Q8_K_XL on two: 96.1 and 85.1 tok/s, the prompt
in 1.61 s.

## 14. Muse-Glimmer-1.5-30B

Muse-Glimmer-1.5-30B (GGUF architecture `muse-glimmer`, Unsloth `UD-Q4_K_XL` and `Q8_0` pinned; other
quantizations served as `local` bundles) runs in VRAM on two GPUs (tensor-parallel halves) or on a
single GPU with automatic host-staged FFN spillover when VRAM
is smaller than the model (`crates/straydog-engine/src/arch/muse_glimmer`, `gpu/muse_glimmer.cu`, `gpu/muse_prefill_q8_wmma.hpp`).

- **Shape.** 52 dense layers (`width = 6,656`, `ffn = 19,968`, `head_dim = 128`, 32 query heads, 2 K/V heads), alternating
  sliding-window attention (39 layers, window 2,048 with split-half RoPE) and global NoPE full attention (13 layers, no RoPE).
  Each layer applies unweighted embedding RMSNorm once at input, gated attention (`sigmoid(attn_gate)`), SwiGLU FFN, and
  post-sublayer RMSNorm (`eps = 1e-8`) fused with the residual add and the next sublayer's pre-norm (`eps = 1e-5`). The output
  head applies `logit_scale` and `tanh` softcap before top-k / softmax sampling.
- **State and 1M context.** The 39 SWA layers keep FP16 K/V in a fixed ring of `sliding_window + batch` slots independent of
  context length; checkpoints store and export only the active chronological sliding window via paged `Arc` sharing, and full-attention
  checkpoints page prefixes for incremental multi-turn reuse and zero-copy same-lineage rewinds. The 13 global full-attention layers
  store K/V in Q8_0 (always enabled, 144 B/head), fitting up to 1,048,576 tokens of K/V in VRAM on two R9700 GPUs. On smaller single GPUs,
  full-layer K/V can spill to page-locked host memory and trailing FFN layers stream asynchronously over PCIe via double-buffered VRAM
  staging slots overlapped with attention and earlier FFN layers, with graph capture over the resident prefix.
- **Prompts and decode.** Prefill uses FlashAttention-2 tiles (with transposed V in LDS), Q8/FP16 matrix-core GEMMs, and a default
  batch size of 4,096 on 28+ GiB GPUs (explicit `--batch-size` scales scratch automatically). Decode and multi-row speculative
  verification (`1..=16` rows, linear and tree) capture one GPU graph per row count with device-resident positions and tree ancestor
  tables, coalescing per-step metadata into one H2D upload per shard while keeping single-token embedding writes within the 8 KiB
  inline transfer threshold. On RDNA4, static Q4_K, Q8_0, and promoted F16 weights repack in-place (0 B extra VRAM) into 16-row SoA
  layouts for coalesced single-row `vec1` and pipelined multi-row fused Gate+Up+SwiGLU WMMA kernels (`2..=12` rows, 0-ULP parity),
  with optional LoRA adapters (`--lora`, `--lora-scaled`) fused into attention, FFN, and part-link reductions (for `qwen4exp`
  `output.weight` head LoRAs, see the `qwen4exp` placement section above). On CUDA `sm_80+`, dense
  projections run through FP16 Tensor Core `mma.sync` kernels.
- **Two GPUs.** Tensor-parallel halves of every layer's heads, FFN width, and vocabulary. Attention output and FFN down
  projections send 64-bit packed partial sums directly over the peer part link from the GEMV/WMMA epilogue (`muse_wmma_linear_send`),
  and the fused `muse_post_add_pre_norm_part` kernel reads the peer inbox directly into registers without an intermediate sum launch.
  Part-link health (`part_status`) is piggybacked onto the single async top-k / logits readback DMA per pass.
- **DFlash2 drafter.** When `dflash-*.gguf` sits beside the model, the 5-layer block-diffusion drafter shares the target's GPUs
  and `lm_head`, tapping 5 target layers (2, 14, 26, 38, 50) into a 2,048-token FP16 K/V ring (`ingest` graph-captured for decode/verify,
  managed via shared `E2GraphCache` on bit 61 alongside bit 62 for E2 draft graphs and bit 63 for main decoder graphs) and running
  a captured block-diffusion pass (`block_size = 16`, 11 drafts by default via `--draft-max`, up to 15; tree verification supported) with Split-K
  matrix-core attention and fused dynamic-convolution residual blocks. Candidate tree selection runs on CPU over the packed GPU top-k
  and `h_proj` readback, parallelized across batched slots (`>= 2`) via the shared `dflash2::selector_pool()` with bit-exact determinism.
- **Images.** When `mmproj-*.gguf` sits beside the model, the vision projector encodes images on GPU 0 and splices visual
  embeddings into the prompt's image token spans (`crates/straydog-engine/src/muse_vision.rs`).
