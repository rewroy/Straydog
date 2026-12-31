/* The Straydog GPU library's C ABI: the only interface between the engine host and the
 * C++/HIP/CUDA code. A negative int result or a null pointer is a failure, which
 * sd_error() (sd_cpu_error() for the CPU expert engine) then describes for the calling
 * thread. Other int results are 0, or a query's answer (sd_device_count, the *_supported
 * checks, sd_peer_direct). Handles are opaque. */
#ifndef STRAYDOG_GPU_H
#define STRAYDOG_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Errors and devices */
const char* sd_error(void);
int sd_device_count(void);
/* Load the first Qwen prompt-prefill GEMM's GPU code without reading model weights. */
int sd_prime_qwen_prefill_gemm(int ordinal, uint64_t tokens);
int sd_device_info(int ordinal, char* name, size_t capacity, uint64_t* free_bytes, uint64_t* total_bytes);
/* Log device memory at startup (ready=0) or before ready (ready=1). */
int sd_device_memory_diagnostic(int ordinal, int ready);
/* Signed bytes until the process's memory budget; process_budget is 1 for DXGI, 0 for reported free. */
int sd_device_headroom(int ordinal, int64_t* bytes, int* process_budget);
/* Windows (CUDA): the GPU's system memory group (DXGI NON_LOCAL) as this process has it: the page-locked bytes it holds, the budget and what
   may be reserved; 1 when Windows reports them, 0 where there is no such figure, negative on failure. */
int sd_host_visible(int ordinal, uint64_t* usage, uint64_t* budget, uint64_t* reservable);
/* CUDA: 1 if cudaHostRegisterReadOnly is supported on this device, 0 if not; negative on query failure. */
int sd_host_register_read_only_supported(int ordinal);
/* Where the device sits on the PCI bus: domain, bus and device numbers (function 0). */
int sd_device_pci(int ordinal, int* domain, int* bus, int* device);
void* sd_create(int ordinal, uint64_t budget);
void sd_destroy(void* handle);
int sd_memory(void* handle, uint64_t* used, uint64_t* budget);
// Budget admission includes the live allocator reserve; sd_memory remains requested bytes.
int sd_memory_effective(void* handle, uint64_t* used, uint64_t* budget);
/* Real physical device VRAM free/total bytes via hipMemGetInfo / cudaMemGetInfo. */
int sd_device_free_bytes(void* handle, uint64_t* free_bytes, uint64_t* total_bytes);
/* Raise the budget while serving (GPU memory freed by other programs since the start, under `auto`); never below what is allocated. */
int sd_set_budget(void* handle, uint64_t budget);

/* Allocations and transfers */
void* sd_upload(void* handle, const void* data, uint64_t bytes);
/* An allocation whose bytes arrive later: sd_write stages caller memory into all of it;
 * sd_fill copies page-locked host memory (sd_host_register) into a range of it, on the
 * device's stream, from any thread that owns a filler of the device, while nothing else uses
 * the device. */
void* sd_allocate(void* handle, uint64_t bytes);
/* Under STRAYDOG_VRAM_DIAGNOSTIC=1: name what an allocation of this device holds (an address that is not one is left alone). */
int sd_label_allocation(void* handle, void* pointer, const char* label);
/* Under STRAYDOG_VRAM_DIAGNOSTIC=1: the device's live allocations summed by label, one "label<TAB>bytes<TAB>count" line each, then
 * "#used", "#budget", "#retained_reserve" and "#tracked" lines, into `out` (at most `capacity` bytes, no terminator); returns the
 * length the whole report needs. */
uint64_t sd_memory_items(void* handle, char* out, uint64_t capacity);
/* Keep the FP16 expansions of uploaded weights (sd_upload's: never written after) that a prompt
 * pass's GEMMs take, in a ring of `bytes` (an allocation within the budget; 0 keeps none), for the
 * pass's next batches. Once only. */
int sd_expansions(void* handle, uint64_t bytes);
/* The ring of kept FP16 expansions in `pointer` (a buffer of this device's, `bytes`), in place of one sd_expansions allocates: its
   owner may lend it out between the passes that expand (sd_expansions_forget first, before any expansion is read again). */
int sd_expansions_at(void* handle, void* pointer, uint64_t bytes);
/* Forget every kept expansion: the ring's bytes are another's until the next prompt pass expands into it again. */
int sd_expansions_forget(void* handle);
/* Temporarily disable (paused != 0) or re-enable (paused == 0) using the expansion ring while its buffer is lent out. */
int sd_expansions_pause(void* handle, int paused);
int sd_write(void* handle, void* pointer, const void* data, uint64_t bytes);
void* sd_filler_create(void* handle);
void sd_filler_destroy(void* filler);
int sd_fill(void* filler, void* pointer, uint64_t offset, const void* host, uint64_t bytes);
/* sd_fill of `height` rows of `width` bytes, `host_pitch` apart in host memory, to rows `pitch` apart from `offset`. */
int sd_fill_rows(void* filler, void* pointer, uint64_t offset, uint64_t pitch, const void* host, uint64_t host_pitch, uint64_t width, uint64_t height);
/* Mark a deferred allocation populated via sd_fill / sd_fill_rows as immutable uploaded weight data (using its GPU allocation size). */
int sd_mark_uploaded(void* handle, const void* pointer);
int sd_release(void* handle, void* pointer);
/* The device bytes sd_release would give back for `pointer`, without releasing it. */
int sd_allocation_bytes(void* handle, const void* pointer, uint64_t* bytes);
int sd_zero(void* handle, void* pointer);
int sd_download(void* handle, void* pointer, void* output, uint64_t bytes);
int sd_copy_allocation(void* handle, void* target, const void* source);
int sd_host_register(void* pointer, uint64_t bytes);
int sd_host_register_on(int ordinal, void* pointer, uint64_t bytes);
int sd_host_unregister(void* pointer);
/* `bytes` of page-locked host memory that every device sees (portable) and can read in place (mapped), allocated under the context of device
   `ordinal` from any thread: the engine's copies of the expert banks where the GPU cannot register the model's read-only mapping
   (sd_hybrid_repoint). sd_host_free gives it back, once nothing reads it. */
int sd_host_alloc_on(int ordinal, uint64_t bytes, void** pointer);
int sd_host_free(int ordinal, void* pointer);
/* Development: the next `count` page-locked host allocations a request makes (a K/V growth's, the MTP rows' staging, a read's buffer) are
   refused as a machine short of memory refuses them; 0 ends it. */
int sd_test_refuse_host(uint64_t count);
/* Tests: a matrix expanded to FP16 as a GEMM takes it, or (generic) through the generic expansion; waited for. */
int sd_test_expand(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, void* output, int generic);
/* Tests: in-place Marlin-K16 16-row SoA repack of an uploaded K-quant matrix (12/13/14). Returns 1 if repacked, 0 if skipped, -1 on error. */
int sd_test_repack_kquant_k16(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols);
/* Tests: verify MoE layout==3 fail-closed guards and decode k16_weights via expert_soa_weight (and CUDA moe_store16) into FP16 outputs. */
int sd_test_kquant_k16_moe_guards(void* handle, const void* k16_weights, int kind, uint64_t rows, uint64_t cols, void* out_soa_f16, void* out_store16_f16);
/* Tests: return cumulative expert bank repack bytes on `handle` (to assert repacking occurred or was blocked). */
int sd_expert_repack_bytes(void* handle, uint64_t* bytes_out);
/* Tests: run resident_moe_tokens directly on a ResidentMoe plan (isolated from upstream DeltaNet/QSA layers). */
int sd_test_resident_moe_tokens(void* handle, void* plan, uint64_t tokens, const float* input_dev, uint64_t input_stride, float* hidden_dev);
/* Tests: run resident_moe (host I/O, capturing/replaying resident-moe graph at steps==1) on a ResidentMoe plan. */
int sd_test_resident_moe_step(void* handle, void* plan, uint64_t steps, const float* input_host, float* output_host);
/* Tests: a matrix (Q8_0, Q4_K, Q5_K or Q6_K) expanded to FP16 as a prompt batch's expert GEMMs decode it (CUDA); waited for. */
int sd_test_expert_expand(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, void* output);
/* Tests: `steps` rows of `pool` block scores (positions base..) selected by the one-workgroup decode selection and by the two launches
   (HIP); each one's indices and counts (steps x 2052 floats, then steps). */
int sd_test_qsa_select(void* handle, const float* scores, uint64_t pool, uint64_t steps, uint64_t base, float* reference, float* two_pass);
/* Development (tests/stream_fault_gpu.rs): the `count`-th streamed chunk of a prompt batch's layers from now fails (after its GEMMs are queued, its
   experts' table entries pointing at its buffer), once; 0 ends it. The answer is the count that was left of the one before (0: it fired). */
int sd_test_fail_streamed(uint64_t count);
/* Development: fail the next `count` checked hybrid waits with a software timeout; 0 ends it. */
int sd_test_hybrid_timeout(uint64_t count);
/* Development: the text a failed GPU call with `code` carries when the runtime answers NULL (runtime_null != 0) or text of its own, copied into
   `out` (NUL-terminated, cut to `capacity`); its length, or -1 for a bad buffer. Touches no device and no driver. */
int sd_test_gpu_error_text(int code, int runtime_null, char* out, size_t capacity);
/* Development: on a fresh device, exercise an expired hybrid wait, recovery and a subsequent successful handshake. */
int sd_hybrid_wait_check(void* handle);
/* Development (tests/router_gpu.rs): a partially resident layer's router (`experts` rows of the model's hidden width, of kind 30 or 0, and a one-row gate) run
   by the separate kernels and by the one kernel, for `rows` input rows; the results hold both, the separate kernels' first. See kernels.cpp. */
int sd_hybrid_route_check(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                          const float* input, uint32_t repeats, uint32_t assist, int* fused, float* scores, int32_t* selected,
                          float* probabilities, float* exported);
int sd_hybrid_route_check_bias(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                               const float* input, uint32_t repeats, uint32_t assist, const float* router_bias, int* fused, float* scores,
                               int32_t* selected, float* probabilities, float* exported);
int sd_hybrid_route_check_mask(void* handle, const void* router, int router_kind, const void* gate, int gate_kind, uint64_t experts, uint64_t rows,
                               const float* input, uint32_t repeats, uint32_t assist, const float* router_bias, const uint8_t* active_mask,
                               int* fused, float* scores, int32_t* selected, float* probabilities, float* exported);
/* Development, one-off (tests/resident_cost.rs): what the decode gate and up launch of a partially resident layer costs on CUDA, run with the engine's own
   kernels on a plan formed by hand over synthetic bytes. The modes, `selected`, `slot_of` and the 32 `out` doubles are described at the function in
   kernels.cpp; HIP has none. */
int sd_bench_resident(void* handle, const int* kinds, uint32_t experts, const int32_t* slot_of, uint32_t rows, const int32_t* selected,
                      uint32_t mode, uint32_t only, uint32_t warmup, uint32_t reps, double* out);
void* sd_host_state(void* handle, uint64_t bytes);
int sd_host_states_prefetch(void* handle, const uint64_t* sizes, uint64_t count);
// The row stagings of batches of `floats` floats (the MTP layer's, the first layer's and the PLE layer's rows, two page-locked buffers each) pinned on a
// thread of their own, for the first batch that stages rows to take, where a wide read would otherwise pin them in its first batch.
int sd_row_staging_prefetch(void* handle, uint64_t floats);
// A decoder layer's K/V grown to `capacity` positions, in host memory (its `valid` positions kept) or in VRAM (every position it had, copied on
// the device; the VRAM it takes is the new K/V and, for the length of the copy, the old one), and its indexer laid out for them in its
// allocation; the new K/V's pointer in `state`. Its plans and captured graphs follow. A device with no room for it answers with an error that
// ends in "not enough VRAM for the K/V of this sequence", every state as it was (a host K/V's: "not enough host memory for the K/V of this sequence").
int sd_kv_grow(void* handle, uint64_t layer, uint64_t capacity, uint64_t valid, void** state, void** index_state);
// A decoder layer's K/V moved from VRAM to mapped, page-locked host memory at `capacity` positions (preserving `valid` positions), releasing
// the old VRAM K/V; its indexer and scratch follow as in `sd_kv_grow`. Refusal on host memory ends in "not enough host memory for the K/V of this sequence".
int sd_kv_grow_to_host(void* handle, uint64_t layer, uint64_t capacity, uint64_t valid, void** state, void** index_state);
int sd_prefill_buffers(void* handle, uint64_t capacity, uint64_t moe_bytes, uint64_t decoder_bytes, void** moe, void** decoder);
int sd_kv_scratch(void* handle, void** scratch);
int sd_host_state_supported(void* handle);
int sd_kv_format(void* handle, uint32_t row);
int sd_kv_stage(void* handle, void* pointer, uint64_t rows);
void* sd_checkpoint_buffer(void* handle, uint64_t bytes);
int sd_checkpoint_copy(void* handle, int save, void* const* states, uint64_t count, void* buffer);
int sd_capture_at(void* handle, uint64_t row, void* const* states, uint64_t count, void* buffer);
int sd_checkpoint_clone(void* handle, void* from, void* to);
uint64_t sd_capture_done(void* handle);
/* A layer-order pass's capture: `states` (a layer's recurrent states, its chunk ended at the captured position) into the capture's buffer now. */
int sd_capture_states_now(void* handle, void* const* states, uint64_t count);
/* A layer-order pass's capture into a specific checkpoint buffer (layout set by sd_capture_at); returns states copied or negative on error. */
int sd_capture_states_into(void* handle, void* buffer, void* const* states, uint64_t count);
int sd_state_copy(void* handle, void* state, uint64_t offset, uint64_t pitch, uint64_t width, uint64_t height,
                  float* host, uint64_t first, int save);
/* Asynchronous copies: page-locked host memory (sd_host_register, or sd_host_pin where devices
 * also write it) to and from allocations, beside the device's compute stream (stream 0): uploads
 * on stream 1 (and stream 3, a second upload queue for copies that may wait), downloads on
 * stream 2. sd_event_record marks the work queued so far on a stream and returns the mark's id
 * (ids grow from 1); sd_event_wait makes a stream wait for a mark on the GPU; sd_event_done
 * answers 1 once it completed (block: wait for it), after which the copies before it are done
 * with their memory. A copy into memory another stream still reads must wait for a mark after
 * that use. Counts: uploads (both queues), their bytes, downloads, their bytes. */
int sd_host_pin(void* pointer, uint64_t bytes);
int sd_transfer(void* handle, int stream, void* pointer, uint64_t offset, void* host, uint64_t bytes);
int64_t sd_event_record(void* handle, int stream);
int sd_event_wait(void* handle, int stream, int64_t id);
int sd_event_done(void* handle, int64_t id, int block);
int sd_transfer_counts(void* handle, uint64_t* counts);

/* Matrix products */
int sd_gemm_options(void* handle, uint64_t minimum_batch, int half_precision);
// Decode options, flags: 1 a decode row's Q5_K/Q8_0 GEMVs and IQ2 experts' gate/up on the Q8
// kernels (RDNA4); 2 a decode or verify pass's index and attention scores through WMMA (RDNA4);
// 4 wide Q8 GEMV kernels; 8 bitwise-exact lanes-wave INT8 WMMA for 5..16-vector Q8 GEMV (RDNA4 / CUDA sm_80+).
int sd_decode_options(void* handle, int flags);
// Prompt-read options (RDNA4 only), flags: 1 a prompt pass's DeltaNet layers scan in chunks of 16 tokens (the same recurrence, its sums
// in another order, the products against the state on the matrix cores in bf16 pieces that carry F32's bits), for a read long enough
// to be worth it; 2 a prompt pass's HyperConnection up projection and finish as one kernel (the projection's sums on the matrix cores in
// their own order, the rest hc_finish_hidden's arithmetic), for a read long enough to be worth it. Set before the read's batches,
// cleared after.
int sd_prompt_options(void* handle, int flags);
int sd_gemm_counts(void* handle, uint64_t* calls, uint64_t* vectors);
int sd_matvec(void* handle, void* pointer, int kind, uint64_t rows, uint64_t cols, const float* input, float* output);
int sd_matvec_batch(void* handle, void* const* pointers, const int* kinds, const uint64_t* rows, const uint64_t* cols, uint64_t count, const float* input, uint64_t input_count, float* output, uint64_t output_count);

/* Ops: generic operations over device buffers, queued on the device's stream (shapes are
   arguments; every pointer must lie inside one of this device's allocations). A buffer starts
   zeroed; reading one waits for the stream. Linear: out[t][r] = W[first_row + r] . in[t] (strides in values, 0: packed),
   by GEMV for up to four inputs, else an F32 GEMM over rows expanded into scratch. Rope rotates the last
   rope_dims values of each of a row's vectors, in adjacent pairs, by positions[row] * frequencies. */
void* sd_buffer(void* handle, uint64_t bytes);
int sd_buffer_write(void* handle, void* buffer, uint64_t offset, const void* data, uint64_t bytes);
int sd_buffer_read(void* handle, const void* buffer, uint64_t offset, void* output, uint64_t bytes);
/* An asynchronous read (up to 1 MiB): start queues the copy behind the work queued so far; finish
   waits for that copy alone and returns the bytes. One read is outstanding at a time. */
int sd_buffer_read_start(void* handle, const void* buffer, uint64_t offset, uint64_t bytes);
int sd_buffer_read_finish(void* handle, void* output, uint64_t bytes);
/* A copy from an allocation of one device to one of another (or the same), after the work queued
   on the source; the target's later work waits for it, and so does the source's. */
int sd_buffer_copy_peer(void* to, void* target, void* from, const void* source, uint64_t bytes);
int sd_op_linear(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row, const float* input, uint64_t input_stride, uint64_t steps, float* output, uint64_t output_stride, float* scratch, uint64_t scratch_bytes);
/* The same shape and GEMV for up to four rows; larger products explicitly use F32(0) or
   FP16 inputs/weights with F32 accumulation/output(1), without changing the device policy. */
int sd_op_linear_gemm(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row, const float* input, uint64_t input_stride, uint64_t steps, float* output, uint64_t output_stride, float* scratch, uint64_t scratch_bytes, int half_precision);
/* In-place 16-row SoA repack of an uploaded Q8_0 weight matrix on RDNA4 and CUDA (no-op returning 0 if ineligible). */
int sd_repack_q8_soa(void* handle, const void* weights, uint64_t rows, uint64_t cols);
/* In-place 16-row Marlin-K16 SoA repack of an uploaded Q4_K (12), Q5_K (13), or Q6_K (14) dense matrix (no-op returning 0 if ineligible). */
int sd_repack_kquant_soa(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols);
/* Optional quality-only observers; start once before any graphs. Read synchronizes the stream.
   Eight counters: nonfinite F32 inputs, nonfinite half inputs, finite-input overflow, input
   underflow-to-zero, nonfinite half weights, input count, weight count, max finite input abs bits.
   Disabled devices launch no observer kernels. */
int sd_gemm_check_start(void* handle);
int sd_gemm_check_read(void* handle, uint64_t* counters, uint64_t count);
/* Graphs of ops: between sd_graph_begin and sd_graph_end (keep: store it under key, replacing
   any; else drop it) the ops queued on the device's stream are recorded rather than run; only
   ops with no host data (no buffer writes, no expert routes) may be recorded. sd_graph_run
   queues a recorded graph: 0, or 1 when none is stored under key. */
int sd_graph_begin(void* handle);
int sd_graph_end(void* handle, uint64_t key, int keep);
int sd_graph_run(void* handle, uint64_t key);
/* Ask the driver to submit queued work on every device after both sides of a peer wait are queued. */
int sd_devices_flush(void* const* handles, uint64_t devices);
/* Several linear ops in one launch where the GEMV takes them (up to four inputs, and strides shared
   when there are several): out = W[first_row ..] . in per item; up to 24 items. A half GEMM whose
   items read the same rows (pointer, width and stride) rounds those rows to FP16 once. */
typedef struct sd_linear {
    const void* weights;
    int kind;
    uint64_t rows, cols, first_row;
    const float* input;
    float* output;
} sd_linear;
int sd_op_linears(void* handle, const sd_linear* items, uint64_t count, uint64_t steps, uint64_t input_stride, uint64_t output_stride, float* scratch, uint64_t scratch_bytes);
/* DSpark's greedy Markov chain, 1..5 slots. W1/W2 are BF16 [vocabulary,rank], or Q8_0 (34-byte
   blocks of 32 along rank) where the address's bit 0 is set; conf is F32 [width+rank]; body [slots,vocabulary], hidden [slots,width]. Outputs are corrected
   logits, tokens, confidences and their usable prefix count (0 below minimum).
   With body_tail, the body's columns from tail_first on are [slots, vocabulary - tail_first] there
   and body holds the columns below (rows of vocabulary).
   All inputs/outputs/scratch must be disjoint. Scratch: slots * align16(4*(width+rank)) + 512 bytes.
   sample_at (device, 4 x uint32; null: greedy) makes each slot's token a draw rather than the argmax: with the
   float bits of an inverse temperature (0: greedy again) in word 0 and a 64-bit seed in words 1-2, token i is
   a draw from softmax(corrected logits * inverse temperature) (Gumbel-max, noise from the seed, the slot and the
   column), and the next slot's Markov features follow the drawn token. The parameters are read when the op runs,
   so a recorded graph follows them as it does anchor_at.
   probabilities (device, slots floats; null: none; needs sample_at) gets each drawn token's probability under the softmax it was
   drawn from, the reciprocal of the sum over the corrected logits of exp((logit - the token's) * inverse temperature); 0 if the
   token or the sum is not valid.
   Reference defaults: threshold=0, minimum=0. No host readback; graph-capturable. */
int sd_op_dspark_head(void* handle, const float* body, const float* body_tail, uint64_t tail_first, const float* hidden,
                      const void* w1, const void* w2, const float* conf, uint64_t slots, uint64_t vocabulary, uint64_t rank,
                      uint64_t width, uint32_t anchor, const int32_t* anchor_at, const uint32_t* sample_at, float threshold, uint64_t minimum, float* logits,
                      int32_t* tokens, float* confidences, uint32_t* count, float* probabilities, float* scratch, uint64_t scratch_bytes);
/* Decode fusions (one vector): sd_op_norm_linears stores the RMS norm of x (weight, eps) in
   normed (width floats) and runs the linears over it (every item's input is normed, its columns
   width), in one launch when they share a kind the GEMV takes; sd_op_swiglu_linear sets out = W .
   SwiGLU(gate, up) (cols floats each; hidden takes the SwiGLU where it is formed apart), each row
   times sigmoid(*scale) when scale is given. The results are those of the separate ops. */
int sd_op_norm_linears(void* handle, const float* x, const float* weight, uint64_t width, float eps, float* normed, const sd_linear* items, uint64_t count);
/* One row's norm and rope, as sd_op_norm_rope makes them for rows 1 (input, weight, width, eps,
   rope_dims with a position and its frequencies, out_rows: its row of out, else row 0). */
typedef struct sd_norm_rope {
    const float* input;
    const float* weight;
    uint64_t width;
    float eps;
    uint64_t rope_dims;
    const int32_t* positions;
    const float* frequencies;
    const int32_t* out_rows;
    float* out;
    uint64_t out_count;
} sd_norm_rope;
/* sd_op_norm_linears, and side's norm and rope in the same launch (a block of its own). */
int sd_op_norm_linears_rope(void* handle, const float* x, const float* weight, uint64_t width, float eps, float* normed, const sd_linear* items, uint64_t count, const sd_norm_rope* side);
/* One vector through `items` (sd_op_linears, every item reading the same input), then the RMS norm
   of x (one of their outputs) into normed and side's row as sd_op_norm_rope forms it: the results of
   the three ops, in one launch where it can. */
int sd_op_linears_norm_rope(void* handle, const sd_linear* items, uint64_t count, const float* x, const float* weight, uint64_t width, float eps, float* normed, const sd_norm_rope* side);
/* sd_op_linears_norm_rope of 2 to 4 rows (a verify pass's): the items' input rows `input_stride` floats apart; their output rows, x's,
   normed's and side->input's `stride` apart; side's positions and out_rows (or out's rows) one a row. Each row's results are those of
   the row through sd_op_linears_norm_rope alone. */
int sd_op_linears_norm_rope_rows(void* handle, const sd_linear* items, uint64_t count, uint64_t rows, uint64_t input_stride, uint64_t stride, const float* x, const float* weight, uint64_t width, float eps, float* normed, const sd_norm_rope* side);
int sd_op_swiglu_linear(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, const float* gate, const float* up, const float* scale, float* hidden, float* out);
/* sd_op_swiglu_linear, and meanwhile (one launch where the GEMV takes it) the routes of one row of
   256 router logits as sd_op_route picks them with softmax gating, normalized, no bias, scale 1:
   the same results as the two ops. */
int sd_op_swiglu_linear_route(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, const float* gate, const float* up, const float* scale, float* hidden, float* out, const float* logits, uint64_t k, int32_t* ids, float* route_weights);
int sd_op_rms_norm(void* handle, const float* input, const float* weight, uint64_t rows, uint64_t width, float eps, float* output);
/* rms_norm, then sd_op_rope's rotation of the last rope_dims values (0: none), stored at row
   out_rows[row] of out (out_count rows), or at row `row` without out_rows. */
int sd_op_norm_rope(void* handle, const float* input, const float* weight, uint64_t rows, uint64_t width, float eps, uint64_t rope_dims, const int32_t* positions, const float* frequencies, const int32_t* out_rows, float* out, uint64_t out_count);
typedef struct sd_dspark_inject_stage {
    const void* kv;      /* Q8_0 [512,5120]. */
    const float* norm;   /* F32 [512]. */
    float* ring;         /* F32 [128,512], untouched rows stay unchanged. */
} sd_dspark_inject_stage;
/* DSpark target feature injection: features [rows,15360] -> Q8_0 fc [5120,15360]
   -> encoder RMS -> three independent KV projections / RMS / last-64 RoPE -> K rings.
   Frequencies: 32 F32 values, theta=10000. Positions are original token positions;
   ring index is position modulo 128. If rows collide, the last input row wins.
   encoded [rows,5120] also returns the encoder-normalized features. All ranges disjoint.
   Scratch holds 4096*rows bytes plus linear workspace; when rows>4 the latter needs
   at least align256(30720*rows)+61440 bytes (both F32 and half GEMM modes).
   Three host stage descriptors; their buffers stay on the device. No host readback. */
int sd_op_dspark_inject(void* handle, const float* features, const int32_t* positions, uint64_t rows,
                        const void* fc, const float* encoder_norm, const sd_dspark_inject_stage* stages,
                        const float* frequencies, float* encoded, float* scratch, uint64_t scratch_bytes);
int sd_op_rope(void* handle, float* x, uint64_t rows, uint64_t vectors, uint64_t width, uint64_t rope_dims, const int32_t* positions, const float* frequencies, int inverse);
/* Hyper-connections: coefficients (pre and post per copy, a Sinkhorn-balanced combination) from
   mixes = W_hc . stream; a stream collapsed by pre; a sublayer output expanded back with the
   residual: out[j] = post[j] x + sum_i comb[i][j] residual[i]. */
int sd_op_hc_coefficients(void* handle, const float* mixes, const float* stream, uint64_t rows, uint64_t hc, uint64_t width, const float* base, const float* scale, uint64_t iterations, float eps, float norm_eps, float* pre, float* post, float* comb);
int sd_op_hc_collapse(void* handle, const float* stream, const float* pre, uint64_t rows, uint64_t hc, uint64_t width, float* out);
/* DSpark's target feature of a layer: each row's hc copies summed in order over hc, rows from `skip` on, row r into
   out + (r - skip) * stride + offset. */
int sd_op_hc_mean(void* handle, const float* stream, uint64_t rows, uint64_t hc, uint64_t width, uint64_t skip, float* out, uint64_t stride, uint64_t offset);
int sd_op_hc_expand(void* handle, const float* x, const float* residual, const float* post, const float* comb, uint64_t rows, uint64_t hc, uint64_t width, float* out);
/* A sublayer boundary in one launch: x (optional) expanded with residual, post_in and comb_in into
   stream (else stream is read); the coefficients from fn (optional, with base and scale) into
   pre, post and comb; out = rms_norm(stream collapsed by `collapse`) * norm_weight. The workspace
   (zeroed once, then kept) takes 1 + ceil(width / 64) * ((2 + hc) * hc + 2) values per row, up to
   the most rows a call takes; one workspace serves one shape. */
int sd_op_hc_step(void* handle, const float* x, const float* residual, const float* post_in, const float* comb_in, float* stream, const float* fn, const float* base, const float* scale, uint64_t iterations, float eps, float norm_eps, const float* collapse, const float* norm_weight, uint64_t rows, uint64_t hc, uint64_t width, float* workspace, uint64_t workspace_bytes, float* pre, float* post, float* comb, float* out);
/* Engram: kv = [hc keys | value] per row from the table rows; each copy gains its gated value. */
int sd_op_engram_gate(void* handle, float* stream, const float* kv, const float* weight, uint64_t rows, uint64_t hc, uint64_t width, float eps);
/* Experts: routes (gating 0 softmax, 1 sigmoid, 2 square-root softplus; bias steers the choice,
   not the weights), clamped SwiGLU with optional row weights, row gather and scatter-add. */
int sd_op_route(void* handle, const float* logits, const float* bias, uint64_t rows, uint64_t experts, uint64_t k, int gating, int normalize, float scale, int32_t* ids, float* weights);
/* sd_op_linear (rows = experts, 1-4 steps, a contiguous output) then sd_op_route over its logits,
   in one launch where the router is F32 or F16 (the same results as the two ops), else as the two. */
int sd_op_linear_route(void* handle, const void* weights, int kind, uint64_t experts, uint64_t cols, const float* input, uint64_t steps, float* logits, const float* bias, uint64_t k, int gating, int normalize, float scale, int32_t* ids, float* route_weights, float* scratch, uint64_t scratch_bytes);
/* sd_op_linear_route (the fused router of 1-4 rows alone) whose routes also go straight to the
   device's route mailbox in page-locked host memory, its flag raised once every row's are there:
   sd_route_mailbox_wait takes them without a readback copy; sd_route_mailbox_clear lowers the flag
   before the launch (and makes the mailbox: never while a graph is recorded). Up to 1024 routes.
   The wait spins on the host and fails after 60 s or when the stream fails. */
int sd_op_linear_route_published(void* handle, const void* weights, int kind, uint64_t experts, uint64_t cols, const float* input, uint64_t steps, float* logits, const float* bias, uint64_t k, int gating, int normalize, float scale, int32_t* ids, float* route_weights, float* scratch, uint64_t scratch_bytes);
int sd_route_mailbox_clear(void* handle);
int sd_route_mailbox_wait(void* handle, int32_t* out, uint64_t count);
int sd_op_swiglu(void* handle, const float* gate, const float* up, uint64_t rows, uint64_t width, float clamp, const float* row_weights, float* out);
/* Zero `bytes` from `pointer` (inside an allocation of the device), queued on its stream. */
int sd_op_zero(void* handle, void* pointer, uint64_t bytes);
int sd_op_gather(void* handle, const float* x, uint64_t x_rows, const int32_t* rows, uint64_t count, uint64_t width, float* out);
int sd_op_scatter(void* handle, const float* x, const int32_t* rows, uint64_t count, uint64_t width, float* out, uint64_t out_rows);
int sd_op_scatter_add(void* handle, const float* x, const int32_t* rows, uint64_t count, uint64_t width, float* out, uint64_t out_rows);
// out[r] += x[t] for each route t of row r in turn: table[offsets[r]..offsets[r + 1]] (offsets lie in the table of
// table_values), each below x_rows; `cols` values of rows `stride` apart. sd_op_scatter_add of each expert's routes in turn.
int sd_op_scatter_rows(void* handle, const float* x, uint64_t x_rows, const int32_t* offsets, const int32_t* table, uint64_t table_values,
                       uint64_t rows, uint64_t cols, uint64_t stride, float* out);
// A wave of experts in slots through the RDNA4 grouped WMMA kernels (see kernels.cpp): whether the
// device and these kinds and shapes take them (1), gate/up into FP16 grouped products (clamped
// SwiGLU times the routes' weights), down from FP16 grouped products into F32 rows out_stride apart.
int sd_slot_moe_supported(void* handle, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn, uint64_t hidden_share);
int sd_op_slot_moe_gate_up(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts, uint64_t experts,
                           uint64_t gate_bytes, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn,
                           uint64_t hidden_share, const int32_t* rows, uint64_t steps, const void* input, float clamp,
                           const float* weights, void* product, void* tables, uint64_t table_bytes);
int sd_op_slot_moe_down(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts, uint64_t experts,
                        uint64_t gate_bytes, const int* kinds, uint64_t width, uint64_t ffn_share, uint64_t ffn, uint64_t hidden_share,
                        const void* product, float* outputs, uint64_t out_stride, void* tables, uint64_t table_bytes);
// `values` (a multiple of four) rounded to FP16.
int sd_op_half_values(void* handle, const float* input, uint64_t values, void* output);
// `steps` rows of `cols` values (`stride` apart) rounded to FP16 and packed, as an FP16 GEMM rounds its F32 input.
int sd_op_half_rows(void* handle, const float* input, uint64_t stride, uint64_t cols, uint64_t steps, void* output);
// sd_op_linear_gemm's FP16 product (more steps than a GEMV takes) of input rows already rounded (as sd_op_half_rows rounds them).
int sd_op_linear_gemm_half(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, uint64_t first_row,
                           const void* input, uint64_t steps, float* output, uint64_t output_stride, float* scratch, uint64_t scratch_bytes);
int sd_op_repeat_rows(void* handle, const float* input, uint64_t rows, uint64_t copies, uint64_t width, float* output);
// Every device's `out` (rows of `full` FP16 values) = each device's `part` (rows of its `share` columns)
// at its columns `firsts[d]`, the peers' read over the peer link; ordered as sd_op_sum_devices.
int sd_op_gather_columns(void* const* handles, void* const* outs, const void* const* parts, const uint64_t* firsts, uint64_t devices,
                         uint64_t rows, uint64_t share, uint64_t full);
// Every device's `out` (rows of `full` F32 values) = at each device's columns `firsts[d]`.. (`share` of
// them) that device's `part` (rows of `full` values): what sd_op_sum_devices makes of parts zero but at
// their columns, with only the peers' columns read over the peer link; ordered as sd_op_sum_devices.
int sd_op_gather_owned(void* const* handles, float* const* outs, const float* const* parts, const uint64_t* firsts, uint64_t devices,
                       uint64_t rows, uint64_t share, uint64_t full);
/* Experts in slots: route r (rows * top_k of them, token-major) runs the expert at bases[r], a slot
   of slot_bytes holding its gate and up (ffn x hidden) and down (hidden x ffn) matrices at byte
   offsets[0..2] (a zero base: a route another device runs); product[r] = SwiGLU of the route
   (clamped, times weights[r] when given) and out[t] (+)= the sum over the token's routes of
   down . product, added when accumulate is set.
   With split (else whole experts, both stages): a device's rows of each expert (tensor parallel),
   gate and up rows [ffn_first, ffn_first + ffn_rows) writing product[r][ffn_first ..] (rows of ffn
   values), down rows [hidden_first, hidden_first + hidden_rows) writing out[t][hidden_first ..];
   stages 1 runs gate/up, 2 down (from the whole product), 3 both; send (two devices joined by
   sd_link_parts), 1 + the part link channel the last stage's values go to the other device on: the
   down stage's rows of out, or the gate/up stage's (alone) columns of product, at send_at floats
   into the inbox; more (gate/up alone): a later call sends more of the same sum, so this one raises
   no flag (else 0: the sum's part is complete). Without bases, the routes the device last uploaded
   (a call of several routes per row; as many) are used again. */
typedef struct sd_expert_split {
    uint64_t ffn_first, ffn_rows, hidden_first, hidden_rows;
    int stages;
    int send;
    int more;
    uint64_t send_at;
} sd_expert_split;
int sd_op_experts(void* handle, const uint64_t* bases, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k, const float* input, uint64_t input_stride, const float* weights, float clamp, int accumulate, float* product, float* out, uint64_t out_stride, const sd_expert_split* split);
/* Experts by table, for experts that stay in their slots: sd_expert_table writes count slot
   addresses (each slot_bytes, 256-byte aligned, inside this device's allocations, or 0: an expert
   another device runs; checked) into the device array table. sd_op_experts_table runs as sd_op_experts does without split, route r
   taking the slot table[ids[r]] (ids on the device, as sd_op_route leaves them; an id outside the
   table runs nothing), so no host data goes with it and a graph may record it. */
int sd_expert_table(void* handle, uint64_t* table, const uint64_t* bases, uint64_t count, uint64_t slot_bytes);
int sd_op_experts_table(void* handle, const uint64_t* table, uint64_t count, const int32_t* ids, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k, const float* input, const float* weights, float clamp, int accumulate, float* product, float* out);
/* Tensor parallel: every device's outs[i] = parts[0] + parts[1] + ... (count values, in device
   order), each device's stream waiting for the others' parts and reading them over peer access.
   A part must stay unchanged until every device's sum has run; an out is never a part. */
int sd_op_sum_devices(void* const* handles, float* const* outs, const float* const* parts, uint64_t devices, uint64_t count);
int sd_op_sum_devices_half(void* const* handles, float* const* outs, const float* const* parts, void* const* halves, uint64_t devices, uint64_t count);
/* sd_op_sum_devices in two halves (two devices): start copies each other device's `count` values of its part into the device's inbox on a
   copy engine, behind the work queued so far on both; finish makes each device's stream wait for the copies and sums the parts in
   device order (sd_op_sum_devices's bits). A start is finished before the next one; inboxes are left alone in between. */
int sd_op_sum_devices_start(void* const* handles, const float* const* parts, float* const* inboxes, uint64_t devices, uint64_t count);
int sd_op_sum_devices_finish(void* const* handles, float* const* outs, const float* const* parts, const float* const* inboxes, uint64_t devices, uint64_t count);
/* Every device's later work waits until each other device's last sd_op_sum_devices has read its
   part (that sum reads it in place): before a device writes a summed part's buffer again. */
int sd_devices_settle(void* const* handles, uint64_t devices);
/* Attention rope for one pass: rows of rope_dims/2 pairs, forward then inverse. Allocate once,
   outside a captured graph (a graph keeps the pointer). A larger request replaces it only while
   no graph is stored. rope_dims 0 reserves nothing. */
int sd_attention_turns_reserve(void* handle, uint64_t rows, uint64_t rope_dims);
/* The next sd_op_norm_rope or sd_op_norm_linears_rope of exactly `rows` (0 clears) writes that
   table: sincos(position * frequency), then sincos of that angle times -1. The next
   sd_op_sparse_attention of those rows skips its own rope launch. */
int sd_attention_turns_arm(void* handle, uint64_t rows);
/* Latent attention: each query attends to the window rows of `raw` ending at its position
   (position p in row p % raw_rows, so `raw` may be a ring) and
   the compressed rows `selected` lists (-1 none), with a sink per head. Compression pools ratio
   rows by a per-channel softmax of the gate. The indexer scores visible groups and keeps the top k.
   Attention runs tiled when dim is a multiple of 64 and scratch (optional) holds rows * heads *
   (window + selections) scores and rows * heads * ceil((window + selections) / 32) pairs; then
   rope_dims (else 0) rotates q's last values by positions * frequencies as sd_op_rope does, and
   the output back. */
int sd_op_sparse_attention(void* handle, const float* q, const float* raw, uint64_t raw_rows, const int32_t* positions, uint64_t window, const float* compressed, uint64_t compressed_rows, const int32_t* selected, uint64_t selections, const float* sinks, uint64_t rows, uint64_t heads, uint64_t dim, float scale, uint64_t rope_dims, const float* frequencies, float* scratch, uint64_t scratch_bytes, float* out);
/* DSpark noncausal block attention: q/out [slots,heads,512] (a device's heads, 1..64), K=V ring
   [128,512], block KV [slots,512], sinks [heads]. Q and all keys already have RoPE applied.
   Every query sees history positions [anchor-history,anchor) and ALL block keys.
   slots 1..5, history 0..128, anchor>=history and <=INT32_MAX. Scale 1/sqrt(512);
   the sink contributes to the softmax denominator only. All ranges disjoint; graph-capturable. */
int sd_op_dspark_attention(void* handle, const float* q, const float* ring, const float* block,
                           const float* sinks, uint64_t heads, uint64_t slots, uint32_t anchor, const int32_t* anchor_at,
                           uint64_t history, float* out);
int sd_op_compress(void* handle, const float* kv, const float* gate, uint64_t groups, uint64_t ratio, uint64_t dim, float* out);
int sd_op_index_scores(void* handle, const float* q, const float* keys, const float* weights, const int32_t* visible, uint64_t rows, uint64_t groups, uint64_t heads, uint64_t dim, float scale, float* scores);
int sd_op_top_k(void* handle, const float* scores, uint64_t rows, uint64_t groups, uint64_t k, int32_t* out);
/* DeepSeek-V4.1's candidate blocks (its indexer's first level): each row's `blocks` blocks of `block`
   groups whose highest score is highest (scores rows x groups as sd_op_index_select stores them, -inf
   past the visible; the block of a row's last visible group always kept, blocks of only -inf never), in
   index order, -1 past the last: out rows x blocks. scratch holds rows * ceil(groups / block) floats. */
int sd_op_index_candidates(void* handle, const float* scores, const int32_t* visible, uint64_t rows, uint64_t groups, uint64_t blocks, uint64_t block, int32_t* out, float* scratch, uint64_t scratch_bytes);
/* sd_op_rope of q (rope_dims, positions, frequencies; q itself unchanged), sd_op_index_scores and
   sd_op_top_k of the scores in one launch: the same scores and indices.
   With candidates (rows x blocks, sd_op_index_candidates'), each row's groups scored and chosen are its
   candidates' (blocks * block, scores rows x that in candidate order), the indices the groups'. */
int sd_op_index_select(void* handle, const float* q, const float* keys, const float* weights, const int32_t* visible, uint64_t rows, uint64_t groups, uint64_t heads, uint64_t dim, float scale, uint64_t rope_dims, const int32_t* positions, const float* frequencies, float* scores, uint64_t k, int32_t* out, const int32_t* candidates, uint64_t blocks, uint64_t block);
/* sd_op_index_select of one row whose weights are first formed: weights = proj_weights . x (heads rows of
   proj_cols, as sd_op_linear forms them), in the same launch where it can. */
int sd_op_index_select_proj(void* handle, const void* proj_weights, int proj_kind, uint64_t proj_cols, const float* x, const float* q, const float* keys, float* weights, const int32_t* visible, uint64_t groups, uint64_t heads, uint64_t dim, float scale, uint64_t rope_dims, const int32_t* positions, const float* frequencies, float* scores, uint64_t k, int32_t* out, const int32_t* candidates, uint64_t blocks, uint64_t block);

/* Token mixers (any shape; gpu/token_mixing.hpp). conv_silu: x (steps x channels) becomes SiLU of
   each channel's causal convolution with its taps (channels x kernel, kernel <= 8) over history
   (kernel - 1 rows, oldest first; left holding the last inputs) and x. delta_rule: a block per value
   head h of state (v_heads x dim x dim, [key][value]; dim 64 or 128) over qkv rows [q (k_heads x
   dim) | k | v (v_heads x dim)], head h reading key head h % k_heads: q and k L2-normalized (q also
   by 1/sqrt(dim)), S *= exp(a[h] * softplus(alpha + dt[h])), d = (v - S^T k) * sigmoid(beta),
   S += k d^T, out = S^T q (steps x v_heads x dim). gated_norm: rms_norm(x) * weight * SiLU(gate)
   per row. split: rows of [first | second] (2 x width) into two. rope_halves: the leading rope_dims
   values of each vector, pair i = (i, i + rope_dims / 2), rotated by position * frequencies[i].
   attention: causal grouped-query attention of q (rows x heads x dim) at positions over the
   cache's keys and values (context x kv_heads x dim) up to each position (within the cache),
   times sigmoid(gate) when given; the keys are split among blocks (flash decoding) whose partial
   results take scratch: rows x heads x splits x (dim + 2) values, splits = min(64, max(1, 256 /
   (rows x heads))). add: out += x. scale_rows: each row of x times sigmoid of its scalar. */
int sd_op_conv_silu(void* handle, float* x, float* history, const float* taps, uint64_t channels, uint64_t kernel, uint64_t steps);
int sd_op_delta_rule(void* handle, const float* qkv, const float* beta, const float* alpha, const float* dt, const float* a, float* state, uint64_t k_heads, uint64_t v_heads, uint64_t dim, uint64_t steps, float eps, float* out);
int sd_op_gated_norm(void* handle, const float* x, const float* gate, const float* weight, uint64_t rows, uint64_t width, float eps, float* out);
/* One decode step (one row) of a DeltaNet: sd_op_conv_silu, sd_op_delta_rule and sd_op_gated_norm
   (out = the gated norm of the rule's output with gate and weight) in one launch, the same
   results; qkv is left as it was (its convolution is not stored). 1 when not taken (dim 128 and
   two value heads a key head only): the caller runs the three. */
int sd_op_delta_step(void* handle, const float* qkv, float* history, const float* taps, uint64_t kernel, const float* beta, const float* alpha, const float* dt, const float* a, float* state, uint64_t k_heads, uint64_t v_heads, uint64_t dim, float eps, const float* gate, const float* weight, float* out);
int sd_op_split(void* handle, const float* x, uint64_t rows, uint64_t width, float* first, float* second);
/* An attention step's inputs in one launch: sd_op_split of q_full (rows x heads x [query | gate], each
   dim) into q and gate, sd_op_rms_norm of the queries (q_weight) and of k's heads (k_weight, in place),
   sd_op_rope_halves of both (rope_dims), and sd_op_scatter of k and v (rows x kv_heads x dim) to rows
   positions of keys and values (context rows each); the same results. */
int sd_op_attention_prepare(void* handle, const float* q_full, float* k, const float* v, uint64_t rows, uint64_t heads, uint64_t kv_heads, uint64_t dim, const float* q_weight, const float* k_weight, float eps, uint64_t rope_dims, const int32_t* positions, const float* frequencies, float* q, float* gate, float* keys, float* values, uint64_t context);
int sd_op_rope_halves(void* handle, float* x, uint64_t rows, uint64_t vectors, uint64_t width, uint64_t rope_dims, const int32_t* positions, const float* frequencies);
int sd_op_attention(void* handle, const float* q, const float* keys, const float* values, uint64_t context, const int32_t* positions, uint64_t rows, uint64_t heads, uint64_t kv_heads, uint64_t dim, float scale, const float* gate, float* scratch, uint64_t scratch_bytes, float* out);
int sd_op_add(void* handle, const float* x, uint64_t count, float* out);
/* Development: 64 partial sums (each 32-bit word times a weight of its position, wrapping) of the
   bytes at data (a multiple of 4), queued into partials, for telling a range's contents apart. */
int sd_debug_checksum(void* handle, const void* data, uint64_t bytes, uint64_t* partials);
/* out = x as BF16 (count values; round to nearest, ties to even). */
int sd_op_to_bf16(void* handle, const float* x, uint64_t count, void* out);
/* Development: queue a store of the device's wall clock into stamps[slot] (device memory); the
   clock's rate in kHz (sd_debug_clock_khz) turns stamp differences into time. */
int sd_debug_stamp(void* handle, uint64_t* stamps, uint64_t slot);
int sd_debug_clock_khz(void* handle, uint64_t* khz);
/* Tensor-parallel sums of two devices (gpu/device_link.hpp): sd_link_sums joins them (peer access
   needed) with inboxes for parts of up to `capacity` floats; sd_op_link_sum queues out = this
   device's part + the other's part of the same sum (count floats; out may be part; accumulate:
   out += that sum), waiting on the device, so no host data goes with it and a graph may record
   it; the two devices' results are equal. sd_link_failed (after the stream is idle): 1 when a wait
   gave up (the sums since are void); sd_op_link_status queues a copy of that word (nonzero after a
   wait gave up) into out; sd_link_reset waits for both devices' streams and starts their counts
   over. */
int sd_link_sums(void* first, void* second, uint64_t capacity);
/* A decode step's linked sum folded into the kernel forming this device's part of it (the last
   block adds the parts), the same results as forming the part and then sd_op_link_sum (out += this
   part + the other's): sd_op_linear_link_sum, one vector through rows x cols into part;
   sd_op_experts_table_link_sum, sd_op_experts_table of one row (clamp 0, accumulating into part). */
int sd_op_linear_link_sum(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, const float* input, float* part, float* out);
int sd_op_linear_link_sum_set(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols, const float* input, float* part, float* out);
int sd_op_experts_table_link_sum(void* handle, const uint64_t* table, uint64_t count, const int32_t* ids, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn, uint64_t top_k, const float* input, const float* weights, float* product, float* part, float* out);
int sd_op_link_sum(void* handle, const float* part, uint64_t count, float* out, int accumulate);
int sd_link_failed(void* handle);
int sd_op_link_status(void* handle, uint32_t* out);
int sd_link_reset(void* handle);
/* Development: in this device's folded linked sums (sd_op_linear_link_sum,
   sd_op_experts_table_link_sum), the last block's waves past the first wait `microseconds` (at most
   a second; 0: none) before they add the parts, as waves of a block can run apart on a loaded GPU:
   tests widen the window of races between them. */
int sd_link_skew(void* handle, uint64_t microseconds);
/* Part links (gpu/link_tail.hpp, gpu/device_link.hpp): sums of two devices' parts whose producer
   sends this device's part to the other as it forms it and whose consumer adds the two as it reads
   them (this part + the other's, the addition sd_op_sum_devices makes), in three channels, each sum
   a producer on both devices and then a consumer on both. sd_link_parts joins two devices (peer
   access needed) with inboxes of up to `capacity` floats per channel. Producers:
   sd_op_linear_send, `steps` (at most 4) vectors through rows x cols into output (as sd_op_linear),
   sent; sd_op_experts with a split's send; sd_op_part_send, columns [first, first + count) of
   `rows` rows `stride` floats apart of a part formed before. Consumers: sd_op_hc_step_linked,
   sd_op_hc_step whose x is the sum of `part` (this device's) and the other's; sd_op_part_receive,
   out = part + the other's (count floats). Values a producer sends land at their offsets from the
   part's start; the inbox stays zero where the other never sends. A wait that gives up (the
   device's await timeout) is recorded and the stream goes on (the sums since are void):
   sd_op_part_status queues 1 | 2 | 4 by channel (0: none gave up) into out, sd_part_failed reads it
   after the stream is idle, and sd_part_reset waits for both devices' streams and starts every
   count over. */
int sd_link_parts(void* first, void* second, uint64_t capacity);
int sd_op_linear_send(void* handle, int channel, const void* weights, int kind, uint64_t rows, uint64_t cols, const float* input, uint64_t steps, float* output);
int sd_op_hc_step_linked(void* handle, int channel, const float* part, const float* residual, const float* post_in, const float* comb_in, float* stream, const float* fn, const float* base, const float* scale, uint64_t iterations, float eps, float norm_eps, const float* collapse, const float* norm_weight, uint64_t rows, uint64_t hc, uint64_t width, float* workspace, uint64_t workspace_bytes, float* pre, float* post, float* comb, float* out);
int sd_op_part_send(void* handle, int channel, const float* part, uint64_t rows, uint64_t stride, uint64_t first, uint64_t count);
int sd_op_part_receive(void* handle, int channel, const float* part, uint64_t count, float* out);
int sd_op_part_status(void* handle, uint32_t* out);
int sd_part_failed(void* handle);
int sd_part_reset(void* handle);
/* Routed experts of many rows at once (a prefill pass; gpu/moe_prefill.hpp): sd_moe_groups writes
   an expert table (experts entries of sd_moe_group_bytes() each) from each expert's slot address
   (0: an expert another device runs) and its gate, up and down byte offsets and kinds in the
   slot; sd_op_experts_grouped adds to out each row's routes (ids and weights, rows x top_k)
   through the table's experts as RDNA4 grouped FP16 GEMMs (F32 sums), routes to absent experts
   left out, its scratch in `scratch`: 1 when not taken here (not RDNA4, or a shape its tiles do
   not fit). */
uint64_t sd_moe_group_bytes(void);
int sd_moe_groups(void* handle, void* groups, const uint64_t* bases, uint64_t experts, const uint64_t* offsets, const int* kinds, uint64_t hidden, uint64_t ffn);
int sd_op_experts_grouped(void* handle, void* groups, uint64_t experts, const int32_t* ids, const float* weights, uint64_t rows, uint64_t top_k, uint64_t hidden, uint64_t ffn, const int* kinds, const float* input, void* scratch, uint64_t scratch_bytes, float* out);
int sd_op_scale_rows(void* handle, float* x, const float* scalars, uint64_t rows, uint64_t width);

/* Layer operations */
int sd_hyperconnection(void* handle, void* const* pointers, const int* kinds, uint64_t steps, int inject, const float* input, float* output);
int sd_ple(void* handle, void* const* pointers, const int* kinds, void* history, uint64_t steps, const float* embeddings, const float* hidden, float* output);
int sd_ple_rows(void* handle, void* const* pointers, const int* kinds, void* history, uint64_t steps, const float* embeddings, const float* hidden, float* output);
int sd_prefill_ple(void* handle, void* const* pointers, const int* kinds, void* history, uint64_t steps, const float* embeddings, uint64_t layer);

/* Resident decoder and spans */
int sd_decoder_layer(void* handle, uint64_t layer, uint64_t context, void* const* pointers, const int* kinds, uint64_t count, void* const* states, void* workspace, void* moe);
int sd_decode_span(void* handle, uint64_t begin, uint64_t end, uint64_t position, const float* input, float* output);
/* Temporarily bind one layer's routed banks to an owned allocation. Requires an empty expert cache; clear before releasing storage. */
/* 1 when memory was refused (no allocation), 0 when allocated. */
int sd_prefill_bank_allocate(void* handle, uint64_t bytes, void** storage);
int sd_prefill_bank(void* handle, uint64_t layer, void* storage, uint64_t bytes, int ahead);
/* Three authenticated host copies, kept alive until return (gathered into the staging by then; the bank's copies land behind it).
   The decoder's ordinary host pointers are unchanged. source_bytes holds each whole bank's size. */
int sd_prefill_bank_from(void* handle, uint64_t layer, void* storage, uint64_t bytes,
                         const uint8_t* const* sources, const uint64_t* source_bytes, int ahead);
/* A bank loaded `ahead` (sd_prefill_bank, sd_prefill_bank_from) goes into the half of a pool of two banks that the computing layer does not use,
   and its layer's turn points the table at it: sd_prefill_bank_commit. 1 where a pool of `bytes` holds two of `layer`'s banks, 0 where not. */
int sd_prefill_bank_commit(void* handle, uint64_t layer);
int sd_prefill_bank_halves(void* handle, uint64_t layer, uint64_t bytes);
/* 1 where no bank loaded ahead is still being gathered (its copy may be given back), 0 where one is. */
int sd_prefill_bank_ahead_ready(void* handle);
/* 1 where the half of the pool a bank loaded ahead would take is free now (the compute of the layer that used it last has ended), 0 where
   not yet: a load ahead's copies would wait for it, and its gather behind them. */
int sd_prefill_bank_half_free(void* handle);
/* A layer-order pass's bank loads since the device began: out[0] loads, then in ns their time, their waits for the staging's copies and
   their gathers. */
int sd_prefill_bank_times(void* handle, uint64_t* out);
int sd_prefill_bank_clear(void* handle);
/* STRAYDOG_PREFILL_PHASES (development): print the phases of the prompt batches since the last report and begin the sums again (a served
   worker is killed without destroying its devices, so its engine asks at the end of each prompt). Nothing without the variable. */
int sd_phase_report(void* handle);
/* Development only: synchronous host observations of prefill phases (0 input, 1 HC input, 2 attention output,
   3 attention residual, 4 second HC input, 5 MoE output, 6 final residual). Null disables the observer.
   The callback's rows are borrowed for this call; it returns zero on success and must not unwind. */
typedef int (*sd_prefill_observer)(void* context, uint64_t layer, uint64_t phase, uint64_t position,
                                  uint64_t rows, uint64_t width, const float* values);
int sd_prefill_observe(void* handle, sd_prefill_observer observer, void* context);
/* Place four-stream hidden rows in a layer's workspace before its PLE and prefill span. */
int sd_prefill_rows(void* handle, uint64_t layer, const float* rows, uint64_t steps);
int sd_prefill_row_transfers(void* handle, uint64_t* out);
int sd_layer_rows_put(void* handle, void* storage, uint64_t first, const float* rows, uint64_t steps);
int sd_layer_rows_get(void* handle, void* storage, uint64_t first, float* rows, uint64_t steps);
int sd_prefill_rows_held(void* handle, uint64_t layer, void* storage, uint64_t first, uint64_t steps);
int sd_prefill_span_held(void* handle, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, void* storage, uint64_t first);
int sd_prefill_span(void* handle, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, const float* input, float* output, uint64_t output_rows, double* timings);
/* Layer order's hidden rows kept on the host and moved beside the compute (gpu/kernels.cpp, RowsOverlap in gpu/core.hpp). `storage` is an
   allocation of sd_prefill_bank_allocate of one or two slots of `slot_rows` rows (a ring standing for the rows a pass would hold in VRAM);
   begin page-locks the pass's `host_rows` rows at `host` until end: 1 where they could not be (nothing has changed; sd_error says why).
   Per layer and chunk c (rows of the pass from `row`, `steps` of them): up queues the chunk's rows into slot c % 2 on a copy stream of its own,
   load waits for them on the device stream and copies them into the layer's workspace, span runs the layer on them (sd_prefill_span_held's
   work) and queues the slot out to the host on a second copy stream. The calls come in that order, and each waits only on events. wait: every
   copy has landed and the host's rows are the last layer's (the next pass starts clean); end: whatever the pass's end, waits for the copies and
   unlocks the host rows (nothing where none moves). times: nanoseconds the device stream waited for rows to come up, nanoseconds the host
   waited in wait (the copies' own times and bytes are in sd_prefill_row_transfers). */
int sd_rows_overlap_begin(void* handle, void* storage, uint64_t slot_rows, float* host, uint64_t host_rows);
// sd_rows_overlap_begin over host rows a pass before left page-locked (sd_rows_overlap_end_kept): nothing is locked.
int sd_rows_overlap_begin_locked(void* handle, void* storage, uint64_t slot_rows, float* host, uint64_t host_rows);
int sd_rows_overlap_up(void* handle, uint64_t chunk, uint64_t row, uint64_t steps);
int sd_rows_overlap_load(void* handle, uint64_t layer, uint64_t chunk, uint64_t steps);
int sd_rows_overlap_span(void* handle, uint64_t layer, uint64_t chunk, uint64_t row, uint64_t position, uint64_t steps);
int sd_rows_overlap_wait(void* handle);
int sd_rows_overlap_end(void* handle);
int sd_rows_overlap_end_kept(void* handle, void** host);
int sd_host_unlock(void* host);
int sd_rows_overlap_times(void* handle, uint64_t* out);
/* The Qwen model this device runs (gpu/core.hpp's Qwen38, Qwen4), by its ten sizes: hidden, layers (the MTP layer not counted),
   experts, experts a token, an expert's FFN width, the HyperConnections' rank, DeltaNet key heads, DeltaNet value heads, attention
   query heads, K/V heads; before sd_qwen_parts and any layer or K/V state is registered. Sizes no compiled model has fail. */
int sd_qwen_model(void* handle, const uint64_t* sizes, uint64_t count);
/* A Qwen model's layers split across two linked GPUs (gpu/qwen_parts.hpp, sd_link_sums): this device's parts (1 or 2), before any
   layer or K/V state is registered on it; then each layer's part (0 or 1 of two), registered as sd_decoder_layer registers a
   whole layer, with the part's operands and states. */
int sd_qwen_parts(void* handle, uint64_t parts);
int sd_decoder_part(void* handle, uint64_t layer, uint64_t context, void* const* pointers, const int* kinds, uint64_t count, void* const* states, void* workspace, void* moe, uint64_t part);
/* A layer part's resident MoE plan (sd_resident_moe_part, without the shared expert): its half of the shared expert's width,
   rows [hp, +h) of gate and up (h x hidden, h half the shared expert's width: Qwen3.8 320) and those columns of down. */
int sd_moe_shared_half(void* handle, void* plan, void* const* pointers, const int* kinds);
/* A prompt batch through layers [begin, end) of parts on both devices (sd_prefill_span's arguments; the output rows from the second). */
int sd_prefill_parts(void* first, void* second, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, const float* input, float* output, uint64_t output_rows);
/* After a pass the host queued on both devices: both streams finished and any wait for a part that gave up reported (an error,
   the counts started over). */
int sd_parts_settle(void* first, void* second);
/* Move the prompt rows a span left in `from`'s decoder workspace (of layer from_layer) into
   `to`'s (of layer to_layer), device to device, for the next span to continue from. */
int sd_prefill_handoff(void* from, void* to, uint64_t from_layer, uint64_t to_layer, uint64_t steps);
/* A sequence with images: what the K/V index less its rope position (mRoPE) is for the next decode and verification rows,
   all text past the images. 0 when the sequence holds none. */
int sd_rope_delta(void* handle, uint32_t delta);
/* The rope positions of a sequence with images for the next prefill spans: three (t, h, w) a position from `first`, `count`
   positions, covering each span's rows and the block its first row is in. count 0: the rows' own positions again. */
int sd_rope_rows(void* handle, uint64_t first, uint64_t count, const uint32_t* axes);
int sd_prefill_defer(void* handle, int on);
int sd_prefill_settle(void* handle);
/* Start a prompt in layer's decoder workspace from its embeddings (steps rows of the model's hidden width), each
   row repeated into the four hyper-connection streams on the device. */
int sd_prefill_embed(void* handle, uint64_t layer, const float* embeddings, uint64_t steps);
/* sd_prefill_embed's rows as the token table holds them: steps rows of row_bytes of a format whose value is a block scale times a
   code (kind 8, Q8_0; 20, IQ4_NL), expanded to F32 on the device as the host decodes them. */
int sd_prefill_embed_table(void* handle, uint64_t layer, const uint8_t* rows, uint64_t row_bytes, int kind, uint64_t steps);
/* sd_prefill_ple with the PLE rows either as F32 `embeddings` or, with `table` set, as the PLE table holds them (row_bytes each, of
   kind 8 or 20; sixteen rows a token, in the host's order), expanded on the device. */
int sd_prefill_ple_rows(void* handle, void* const* pointers, const int* kinds, void* history, uint64_t steps, const float* embeddings,
                        const uint8_t* table, uint64_t row_bytes, int kind, uint64_t layer);
/* The embeddings sd_prefill_embed staged on `from` (layer's workspace, steps rows) copied device to device into `to`'s and tiled
   there, as sd_prefill_embed would have: a batch starting on both devices crosses the host once. */
int sd_prefill_embed_peer(void* from, void* to, uint64_t layer, uint64_t steps);
/* Feed the MTP layer (`layer`, on this device) one batch of prompt pairs at `position`: the
   hidden rows are `previous` (one row, or none) then rows first .. of the prompt rows left in
   `stash`'s decoder workspace (of stash_layer), the embeddings (count x hidden) come from the host,
   and nothing returns to the host. */
int sd_mtp_prompt_rows(void* handle, void* const* pointers, const int* kinds, void* stash, uint64_t stash_layer,
                       uint64_t first, uint64_t count, const float* previous, const float* embeddings,
                       uint64_t position, uint64_t layer);
int sd_mtp_keep(void* handle, uint64_t layer, uint64_t steps, void* rows, uint64_t previous, const float* host);
int sd_mtp_embed(void* handle, const float* embeddings, uint64_t count, void* target);
/* sd_mtp_embed's rows as the token table holds them (count rows of row_bytes, kind 8 or 20), expanded on the device. */
int sd_mtp_embed_table(void* handle, const uint8_t* rows, uint64_t row_bytes, int kind, uint64_t count, void* target);
int sd_mtp_prompt_kept(void* handle, void* const* pointers, const int* kinds, void* rows, uint64_t row, void* embeddings,
                       uint64_t offset, uint64_t count, uint64_t position, uint64_t layer);
int sd_verify_span(void* handle, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, const float* input, float* output);
int sd_verify_reserve(void* handle);
int sd_verify_commit(void* handle, uint64_t begin, uint64_t end, uint64_t kept);
int sd_verify_commit_forced(void* handle, uint64_t begin, uint64_t end, uint64_t kept);
int sd_pipeline_setup(void* handle, uint64_t flags);
int sd_freeze_slots(void* handle, uint64_t frozen);
int sd_set_window(void* handle, uint64_t window);
/* A fresh front generation in a snapshot window. Zero rows closes tracking after the worker joins. */
int sd_verify_window_begin(void* handle, uint64_t window, uint64_t position, uint64_t rows, uint64_t* epoch);
/* Restore issued layers after a checked drain. 1 requests replay without changing model states; 0 returns a touched-layer mask. */
int sd_verify_window_restore(void* handle, uint64_t begin, uint64_t end, uint64_t epoch, uint64_t position, uint64_t rows, uint64_t* touched);
/* A device's stop flag for its running span, with a reference for the caller (release it): raised from another thread it stops the
   span at its next layer; the flag outlives the device while a caller holds it. */
void* sd_abort_flag(void* handle);
void sd_abort_flag_retain(void* flag);
void sd_abort_flag_release(void* flag);
void sd_abort_flag_set(void* flag, uint64_t raised);
int sd_hybrid_usage(void* handle, uint64_t restore);
// top: each row's `top` (at most 64) greatest logits into best (top values, then top token indices as int32 bits), most likely first.
// input null: the rows of layer `layer`'s decoder workspace, handed back in `rows`.
int sd_output_head(void* handle, void* const* pointers, const int* kinds, uint64_t steps, uint64_t vocabulary, const float* input, int32_t* tokens, float* logits, float* confidence, uint64_t top, float* best, uint64_t layer, float* rows);
int sd_output_head_z(void* handle, void* const* pointers, const int* kinds, uint64_t steps, uint64_t vocabulary, const float* input, int32_t* tokens, uint64_t top, float* best, float inv_temp, float* z_out, uint64_t layer, float* rows);
// peer_hc (or null): the head's three HyperConnection operands on the peer, the rows those of a layer in parts (input null): the peer mixes the
// rows it holds itself for its half of the head instead of waiting for this device's.
int sd_output_head_split(void* handle, void* const* pointers, const int* kinds, uint64_t steps, uint64_t vocabulary, uint64_t split, void* peer_head, const float* input, int32_t* tokens, float* logits, float* confidence, uint64_t top, float* best, uint64_t layer, float* rows, void* const* peer_hc);
int sd_output_head_split_z(void* handle, void* const* pointers, const int* kinds, uint64_t steps, uint64_t vocabulary, uint64_t split, void* peer_head, const float* input, int32_t* tokens, uint64_t top, float* best, float inv_temp, float* z_out, uint64_t layer, float* rows, void* const* peer_hc);
// A decode row's head: the four head operands (the HyperConnection's norm, down and up, and the vocabulary matrix), the row of 4 x hidden and the
// `vocabulary` logits, in one wait; an error where one is not finite. `logits` has room for vocabulary + 64 floats (the device's verdicts follow them).
int sd_decode_head(void* handle, void* const* pointers, const int* kinds, uint64_t vocabulary, const float* input, float* logits);
int sd_mtp_prologue(void* handle, void* const* pointers, const int* kinds, uint64_t steps, const float* embeddings, const float* hidden, float* output);
/* The MTP layer's prologue over `steps` rows (2 or more), then the layer `layer` on its rows, which stay on the device. */
int sd_mtp_prologue_span(void* handle, void* const* pointers, const int* kinds, uint64_t steps, const float* embeddings,
                         const float* hidden, uint64_t layer, uint64_t position);
int sd_verify_queue(void* handle, uint64_t begin, uint64_t end, uint64_t position, uint64_t steps, const float* input);
int sd_ple_front(void* handle, void* const* pointers, const int* kinds, void* history, void* snapshot, void* kept, uint64_t layer, uint64_t steps, const float* embeddings, float* first, float* hidden);
int sd_ple_replay(void* handle, void* const* pointers, const int* kinds, void* history, void* snapshot, void* kept, uint64_t steps, const float* embeddings);

/* E2 continuous slot batching for Qwen3.8-Flash-Next / Qwen4-35B-A3B (`qwen4exp`) */
typedef struct {
    uint32_t slot;
    uint32_t row_off;
    uint32_t rows;
    uint32_t position;
    uint32_t rope_delta;
} sd_batch_slot;

int sd_qwen_register_slot(void* handle, uint64_t slot, uint64_t layer, void* s0, void* s1, void* s2, void* snapshot);
int sd_qwen_register_ple_slot(void* handle, uint64_t slot, void* history, void* snapshot);
int sd_qwen_register_dflash2_slot(void* handle, uint64_t slot, void* k_ring, void* v_ring);
int sd_qwen_select_slot(void* handle, uint64_t slot);
int sd_qwen_reset_dflash2_slot(void* handle, uint64_t slot);
int sd_qwen_clear_vram_slots(void* handle);
int sd_verify_batch_queue(void* handle, uint64_t begin, uint64_t end, const sd_batch_slot* slots, uint64_t num_slots, const float* input);
int sd_ple_front_batch(void* handle, void* const* pointers, const int* kinds, const sd_batch_slot* slots, uint64_t num_slots, void* kept, uint64_t layer, const float* embeddings);
int sd_ple_replay_batch(void* handle, void* const* pointers, const int* kinds, uint64_t slot, uint64_t row_off, uint64_t kept_rows, void* kept, const float* embeddings);
typedef struct {
    uint64_t slot;
    uint64_t row_off;
    uint64_t rows_fed;
    uint64_t kept;
} sd_verify_commit_slot;

typedef struct {
    uint64_t slot;
    uint64_t row_off;
    uint64_t base_pos;
    uint64_t rows;
} sd_dflash2_ingest_slot;

int sd_verify_batch_commit(void* handle, uint64_t begin, uint64_t end, uint64_t slot, uint64_t row_off, uint64_t rows_fed, uint64_t kept);
int sd_verify_batch_commit_many(void* handle, uint64_t begin, uint64_t end, const sd_verify_commit_slot* slots, uint64_t num_slots);
int sd_verify_batch_abort(void* handle, uint64_t begin, uint64_t end, uint64_t slot);
int sd_dflash2_ingest_verify_slot(void* handle, uint64_t slot, uint64_t row_off, uint64_t base_pos, uint64_t rows);
int sd_dflash2_ingest_verify_batch(void* handle, const sd_dflash2_ingest_slot* slots, uint64_t num_slots);

/* Multi-request batched prefill (Phase 4C) */
typedef struct {
    uint32_t slot;
    uint32_t row_off;
    uint32_t rows;
    uint32_t position;
    uint32_t tap_off;
    uint32_t tap_rows;
    uint32_t want_output;
    uint32_t reserved;
} sd_prefill_slot;

int sd_prefill_span_multi(void* handle, uint64_t begin, uint64_t end, const sd_prefill_slot* slots, uint64_t num_slots,
                          const float* input, float* output, uint64_t output_rows);
int sd_prefill_parts_multi(void* first, void* second, uint64_t begin, uint64_t end, const sd_prefill_slot* slots,
                           uint64_t num_slots, const float* input, float* output, uint64_t output_rows);
int sd_prefill_ple_multi(void* handle, void* const* pointers, const int* kinds, const sd_prefill_slot* slots,
                         uint64_t num_slots, const float* embeddings, uint64_t layer);
int sd_dflash2_ingest_prefill_slot(void* handle, uint64_t slot, uint64_t tap_off, uint64_t base_pos, uint64_t rows);
int sd_draft_step(void* handle, void* const* mtp, const int* mtp_kinds, uint64_t layer, uint64_t position, uint64_t steps, const float* embeddings, const float* hidden, uint64_t previous, void* const* head, const int* head_kinds, uint64_t vocabulary, uint64_t split, void* peer_head, int32_t* token, float* confidence, uint64_t top, float* best);
// A drafting step's MTP layer queued with nothing waited for (sd_draft_step without its head): on each device of a layer in
// parts, the host queueing both before sd_draft_head.
int sd_draft_queue(void* handle, void* const* mtp, const int* mtp_kinds, uint64_t layer, uint64_t position, uint64_t steps, const float* embeddings, const float* hidden, uint64_t previous);
// Checked drain after a queued drafting step is abandoned before its head. The caller exclusively owns this device.
int sd_draft_drain(void* handle);
// Rows [first, first + count) of the rows a drafting step left in `layer`'s workspace, to the host (4 x hidden floats a row).
int sd_draft_rows(void* handle, uint64_t layer, uint64_t first, uint64_t count, float* out);
// sd_draft_step's head on row `row` of the rows sd_draft_queue left in `layer`'s workspace.
// A split head also mutates the peer's scratch, staging and link state: the caller exclusively owns both devices.
// Split confidence uses separately reduced sums and can round differently from a single-device head; argmax ties keep the same token.
// peer_hc (or null): the head's three HyperConnection operands on the peer, a layer in parts: the peer mixes the rows it holds itself.
int sd_draft_head(void* handle, void* const* head, const int* head_kinds, uint64_t layer, uint64_t row, uint64_t vocabulary, uint64_t split, void* peer_head, int32_t* token, float* confidence, uint64_t top, float* best, void* const* peer_hc);
// A draft's vocabulary when the head is split (sd_draft_step): rows [0, rows) of `head` (vocabulary rows of `kind`) and the rows of
// `count` more tokens (each at least `rows`), appended to the ones before unless `reset`. rows 0: drafts read the whole head.
int sd_draft_vocabulary(void* handle, void* head, int kind, uint64_t vocabulary, uint64_t rows, const int32_t* tokens, uint64_t count, int reset);
// Configured prefix/extra rows and the rows a single-device draft head reads for this top count.
int sd_draft_vocabulary_info(void* handle, uint64_t vocabulary, uint64_t top, uint64_t* rows, uint64_t* extra_count, uint64_t* read_rows);
// Explicit DS41_PROFILE diagnostics, outside capture. Toggling preserves cumulative counters. Target heads are excluded.
int sd_head_timing_enable(void* handle, int enabled);
// calls[2]: single/split draft heads. milliseconds[6]: single projection/device total, split local/peer projection,
// split device total, and sum(total - max(local projection, peer projection)). Totals run from mixed rows ready through
// choice/confidence/merge before download, including dispatch, reduction and link waits. Each interval stays on one GPU.
int sd_head_timing_read(void* handle, uint64_t* calls, double* milliseconds);
/* Attach (rank > 0) or clear (rank == 0) merged output-head (`output.weight`) LoRA factors on a device. */
int sd_set_head_lora(void* handle, const float* a_f32, const void* b_data, int b_f16,
                     uint64_t rank, uint64_t hidden, uint64_t vocab, uint64_t b_stride);
int sd_execution_counts(void* handle, uint64_t* graphs, uint64_t* replays, uint64_t* resident);

/* Resident experts and two-GPU links */
/* After all weight writes/fills complete, finalize routed bank layouts and tables.
 * Call before any inference, with no concurrent device users; do not write finalized banks again.
 * A failed in-place conversion requires discarding the device.
 * Existing create calls alone retain native layouts. */
int sd_experts_finalize(void* handle);
void* sd_resident_moe_create(void* handle, void* const* pointers, const int* kinds, uint64_t experts, void* workspace, uint64_t capacity);
void* sd_resident_moe_part(void* handle, void* const* pointers, const int* kinds, uint64_t experts, uint64_t first, uint64_t count, int shared, void* workspace, uint64_t capacity);
/* Experts on both GPUs: banks of every routed expert (pointers 0-2), the plan this device's half [own_first, +own_count) as a layer
   part's (no shared expert: sd_moe_shared_half attaches its half). The banks also serve the layer's rows plan (sd_decoder_moe_rows). */
void* sd_resident_moe_both(void* handle, void* const* pointers, const int* kinds, uint64_t experts, uint64_t own_first, uint64_t own_count, void* workspace, uint64_t capacity);
/* A layer part's rows plan (experts on both GPUs: a whole layer's plan, every routed expert and the whole shared expert): a prompt
   batch's experts of this device's own rows, without the exchanges of the part's sums. */
int sd_decoder_moe_rows(void* handle, uint64_t layer, void* plan);
int sd_helper_moe(void* handle, uint64_t layer, void* plan);
int sd_peer_attach(void* first, void* second, uint64_t rows);
/* 1: the linked devices write each other's VRAM; 0: through host memory; -1: not linked; -2: failure. */
int sd_peer_direct(void* handle);

/* Partial residency */
int sd_hybrid_supported(void* handle);
/* Speed first: CPU routes of a router weight below `floor` (0 to 1; 0 none) are left out of their token. */
int sd_hybrid_route_floor(void* handle, float floor);
/* Whether a prompt batch's experts beyond the slots with the fewest rows go to the CPU (on by default; prompt_cpu_share). */
int sd_hybrid_prompt_share(void* handle, int on);
void* sd_hybrid_moe_create(void* handle, void* const* pointers, const int* kinds, const int* routed_kinds, uint64_t experts, const uint8_t* const* host, void* workspace, uint64_t capacity);
/* Attach (or clear with NULL `bias`) a per-expert F32 selection-only router bias to a resident or hybrid MoE plan. */
int sd_moe_router_bias(void* handle, void* plan, const void* bias, uint64_t experts);
/* Attach (or clear with NULL `mask_dev`) a per-expert uint8 hard-exclusion active mask (1 = active, 0 = pruned) to a MoE plan. */
int sd_moe_active_mask(void* handle, void* plan, const void* mask_dev, const uint8_t* mask_host, uint64_t experts);
/* `mirror` is 0 to start without the page-locked staging mirror. Layer order gathers through that mirror, so it stays off. */
int sd_expert_slots(void* handle, uint64_t cache, uint64_t stage, uint64_t slot_bytes, int mirror);
/* A K/V growth takes the VRAM of the expert slots for its longer indexers (release) and gives back what is left (restore, `cache` slots). */
int sd_expert_slots_release(void* handle);
int sd_expert_slots_restore(void* handle, uint64_t cache);
// Replacement pool prediction, excluding the existing pool. Includes a missing CPU
// partial buffer automatically; extra is an additional, independently allocated workspace.
// Returned cache is the nominal largest-slot count, not the carved group capacity.
int sd_expert_slots_plan(void* handle, uint64_t cache_cap, uint64_t stage, uint64_t slot_bytes,
                         uint64_t margin, uint64_t extra, uint64_t* cache, uint64_t* nominal, uint64_t* reserve);
// 16 words: raw used, budget, reserve, charged live count, peak reserve, chunk bytes,
// pool nominal/reserve/count, KV nominal/reserve/count, CPU partial nominal/reserve/count,
// flags (requested, segmented, disabled). General allocations incur no new reserve.
int sd_expert_slots_accounting(void* handle, uint64_t* out, uint64_t count);
// Opt-in KV growth: 0 with *retained=0 requests the legacy allocation path;
// negative returns preserve real GPU/copy/synchronization errors.
int sd_expert_slots_retain_prepare(void* handle, const uint64_t* ordered_layers, uint64_t count,
                                   uint64_t capacity, uint64_t margin, int* retained);
int sd_expert_slots_retain_finish(void* handle, int* retained);
// A long prompt's layer-order pass borrows `bytes` of a pool held in chunks, the highest-scoring experts kept (*kept); *lent 0 where it
// cannot (the caller lets the whole pool go). lend_back: the pool at its size again, the slots it gained empty; *back 0 where it found no room.
int sd_expert_slots_lend(void* handle, uint64_t bytes, uint64_t* kept, int* lent);
int sd_expert_slots_lend_back(void* handle, int* back);
// The pool at `cache` slots for a raised budget, its experts kept and the slots it gains empty; *grown below 1 where it cannot, the reason
// (the caller places the pool again).
int sd_expert_slots_grow(void* handle, uint64_t cache, int* grown);
// The pool made smaller where it is for a budget lowered to `budget` (whole chunks, the lowest-scored experts let go); *shrunk below 1 where it
// cannot, the reason (the caller lets the pool go as before).
int sd_expert_slots_shrink(void* handle, uint64_t budget, uint64_t margin, int* shrunk);
int sd_expert_slots_retain_oom(void* handle);
/* Why a K/V growth last placed the expert pool again, or its chunks stopped being kept (0: kept); the codes are hybrid_abi.hpp's. */
int sd_expert_slots_retain_why(void* handle, int* why);
// Cumulative counters: attempts, successes, fallbacks, in-place experts,
// D2D experts/bytes, new H2D experts/bytes, temporary evictions,
// temporary H2D experts/bytes, freed bytes, pack launches, chunk allocations,
// chunk frees, temporary eviction bytes. Exactly 16 uint64_t words.
int sd_expert_slots_retain_stats(void* handle, uint64_t* out, uint64_t count);
// Eight words per occupied slot: layer, expert, group, slot, device address,
// payload bytes, layout bitmask, FNV-1a byte hash. Null out queries row count.
int sd_expert_slots_residency(void* handle, uint64_t* out, uint64_t rows_capacity, uint64_t* rows);
int sd_hybrid_attach_cpu(void* handle, void* engine);
int sd_hybrid_drain(void* handle);
int sd_hybrid_rebalance(void* handle, uint64_t max_swaps);
int sd_hybrid_assist(void* handle, uint32_t assist, uint64_t* mapped);
/* The most absent routes a layer's GPU takes that the engine tries: CUDA 2 (staged), HIP 4. */
uint32_t sd_hybrid_assist_cap(void);
/* The assist level alone, once sd_hybrid_assist has mapped the banks; a level past the cap is refused. A change drops the layers'
   captured graphs, which carry the level, and the next pass captures them again. */
int sd_hybrid_assist_level(void* handle, uint32_t assist);
/* The pinned tier of the partially resident layer whose gate bank is at `from`: per role, `experts` host addresses in page-locked memory
   (null where the expert's bank is read), or none (gate null) to clear it. Readers in flight are waited for. *found 0: no such layer. */
int sd_hybrid_tier(void* handle, const void* from, uint64_t experts, const uint8_t* const* gate, const uint8_t* const* up,
                   const uint8_t* const* down, uint64_t* found);
/* Whether this device's verifications through partially resident layers run their rows as two interleaved groups (on: 1), one group's
   GPU work beside the other's CPU experts. STRAYDOG_INTERLEAVE=1 or 0 holds it whatever this says. */
int sd_hybrid_interleave(void* handle, int on);
/* The GPU stops reading the page-locked banks of the layer whose gate bank is at `gate` in place (the plan has its banks as it had them
   before sd_hybrid_assist mapped them): copies of its experts that were in flight, and the layers' graphs that hold the view, are waited
   for, and the graphs dropped. `found` is 1 where this device holds the plan. The caller unregisters the banks after (sd_host_unregister). */
int sd_hybrid_unmap(void* handle, const void* gate, uint64_t* found);
/* The plan whose host banks begin at `from` (its gate bank's address) reads the same banks from `host` (gate, up and down) from now on: page-locked
   copies of the banks (`copy` 1, sd_host_alloc_on; `base` is then the start of the allocation each bank lies in, which sd_hybrid_assist maps, as the
   runtime maps an allocation by its start), or the model's mapping again (`copy` 0, before the copies are freed; `base` is not read). The copies of its experts
   that were in flight, the kernels that read the banks in place, and the CPU's workers are waited for, so that nothing reads the old memory when this
   returns (a CPU read still under way is an error and leaves the plan as it was); the plan's view for the assist is dropped, and sd_hybrid_assist
   maps the new memory. `found` is 1 where this device holds the plan. */
int sd_hybrid_repoint(void* handle, const void* from, const uint8_t* const* host, const uint8_t* const* base, int copy, uint64_t* found);
int sd_hybrid_timing(void* handle, uint64_t* wait_ns, uint64_t* cpu_ns, uint64_t* swapped, uint64_t* assisted);
int sd_hybrid_counts(void* handle, uint64_t* gpu, uint64_t* cpu, uint64_t* streamed, uint64_t* cached);
/* The routes of prompt batches' experts beyond the slots that the CPU computed instead of the bus streaming the experts. */
int sd_hybrid_prompt_cpu(void* handle, uint64_t* routes);
/* The GPU's side of the hybrid layers in ns, timed on its own clock: its layer work from the previous layer's CPU result to the export
   (of the host's wait for the export, the rest is launching and handing over), and its resident experts, which run beside the CPU's. */
int sd_hybrid_gpu_timing(void* handle, uint64_t* layer_ns, uint64_t* experts_ns);
/* Warm start: a partially resident layer's decode and verification rows routed to each of its experts since the last clear, to the device (the expert held a slot) then to the host, into `out` (room for `room` values); the experts counted (0: a plan of another kind, -1: failure); `clear` zeroes them after. */
int sd_hybrid_routes(void* handle, void* plan, uint32_t* out, uint64_t room, int clear);
/* Where a partially resident layer's experts are: 1 in a slot, 2 on its way into one, 0 on the host alone, into `out` (room for `room` values); the experts written (0: a plan of another kind, -1: failure). Reads the host's table alone: the GPU is not waited for. */
int sd_hybrid_places(void* handle, void* plan, uint8_t* out, uint64_t room);
/* The layer's experts' scores set from `rates`, the routes a token to each of `experts`, as the moving average they come to at that rate. */
int sd_hybrid_seed(void* handle, void* plan, const double* rates, uint64_t experts);
/* One bounded refresh of the expert slots by those scores, never waiting for its copies: the swaps still on their way after it (0: none wanted), the pool's size and its occupation. */
int sd_hybrid_refresh(void* handle, uint64_t max_swaps, uint64_t* pending, uint64_t* slots, uint64_t* held);
int sd_hybrid_slots(void* handle, uint64_t* slots, uint64_t* held);
/* The current expert cache arena's device bytes, excluding staging. Size groups make slot count times the largest slot an overestimate. */
int sd_hybrid_cache_bytes(void* handle, uint64_t* bytes);

/* CPU experts and formats */
const char* sd_cpu_error(void);
/* `first_core`: the core of the physical cores' list the pool's workers start on (a second engine takes the first's threads on). */
void* sd_cpu_experts_create(uint32_t threads, uint32_t first_core);
int sd_cpu_default_threads(uint32_t* threads);
void sd_cpu_experts_destroy(void* handle);
const char* sd_cpu_experts_isa(void* handle);
int sd_cpu_experts_stats(void* handle, uint64_t* values);
int sd_cpu_experts_run(void* handle, const int* kinds, const uint8_t* const* gate, const uint8_t* const* up, const uint8_t* const* down, const float* weights, uint32_t count, uint64_t hidden, uint64_t inter, const float* x, float* out);
int sd_cpu_experts_run_rows(void* handle, const int* kinds, uint32_t rows, const uint32_t* counts, const uint8_t* const* gate, const uint8_t* const* up, const uint8_t* const* down, const float* weights, uint64_t hidden, uint64_t inter, const float* const* xs, float* const* outs);
/* A prompt batch's routes: sd_cpu_experts_run_rows outside the engine's phase timers and counts (which time decode). */
int sd_cpu_experts_run_prompt(void* handle, const int* kinds, uint32_t rows, const uint32_t* counts, const uint8_t* const* gate, const uint8_t* const* up, const uint8_t* const* down, const float* weights, uint64_t hidden, uint64_t inter, const float* const* xs, float* const* outs);
int sd_cpu_gather(void* handle, const uint8_t* const* sources, uint8_t* const* targets, const uint64_t* bytes, uint32_t count);
int sd_cpu_gather_file(void* handle, const uint8_t* base, uint64_t bytes, void* file);
int sd_cpu_gather_mapped(void* handle, int on);
int sd_stream_copy(uint8_t* target, const uint8_t* source, uint64_t bytes);
int sd_cpu_paging(void* handle, const uint8_t* flag);
int sd_iq_tables(const uint8_t* iq2_xxs, const uint8_t* iq2_xs, const uint8_t* iq2_s, const uint8_t* iq3_xxs, const uint8_t* iq3_s, const uint8_t* iq1_s);
const uint8_t* sd_iq_grid(int kind, size_t* bytes);
int sd_cpu_decode(int kind, int wide, const uint8_t* block, float* out);
int sd_cpu_rows(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x, uint64_t cols, float* out);
/* sd_cpu_rows for two routes of one expert at once (x0, x1 -> out0, out1); 1 where the format has no F32 pair kernel. */
int sd_cpu_rows_pair(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x0, const float* x1,
                     uint64_t cols, float* out0, float* out1);
int sd_cpu_rows_int8(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x, uint64_t cols, float* out);
/* sd_cpu_rows_int8 for two routes of one expert at once (x0, x1 -> out0, out1; gate and up rows, or Q2_0 down rows), the engine's pair
   kernels; 1 where the format has none at this level. */
int sd_cpu_rows_int8_pair(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* x0, const float* x1,
                          uint64_t cols, float* out0, float* out1);
/* sd_cpu_rows_int8 for 3 or 4 routes of one expert at once (the engine's triple/quad kernels); 1 where none exists at this level. */
int sd_cpu_rows_int8_multi(int kind, int level, const uint8_t* row, uint64_t stride, uint32_t count, const float* const* xs,
                           uint32_t routes, uint64_t cols, float* const* outs);
int sd_quantize_q2_0(const uint16_t* input, uint64_t count, uint8_t* output);

/* Host exchanges: page-locked host memory a device's ops read and write within a pass, so a host
   thread takes part in a pass queued (or recorded as a graph) ahead, with no host call between the
   ops. sd_exchange allocates `bytes` (zeroed; at least 256, the header, and a multiple of 4) and
   returns its host address, which the ops take; freed with the device. Header words (uint32): 0 the
   exports so far (the device's), 1 the results the host published, 2 nonzero once an await gave up
   (after about ten seconds), 3 nonzero while the host cancels the awaits (they then take zeros).
   sd_op_export copies `parts` (up to four) device ranges of counts[i] values one after another to
   `offset` bytes into the exchange, then advances word 0 (the values reach the host first).
   sd_op_await_add waits until word 1 reaches word 0's count as of the last export (the host
   publishes a result for each export, in order), then out[i] += a[i] (optional) + result[i] over the
   `count` values at result_offset. sd_exchange_supported answers 1 when the device's ops can wait
   for the host so (RDNA4, CUDA sm_70+), else 0. */
void* sd_exchange(void* handle, uint64_t bytes);
int sd_exchange_supported(void* handle);
int sd_op_export(void* handle, const float* const* sources, const uint64_t* counts, uint64_t parts, void* exchange, uint64_t offset);
int sd_op_await_add(void* handle, void* exchange, uint64_t result_offset, const float* a, float* out, uint64_t count);

/* Formats: the routed expert kernels at any layer shape, for tests and measurements. `banks` are the
   gate and up (`experts` matrices of ffn x hidden each) and down (hidden x ffn) allocations of
   kinds[0..2]; each of `steps` input rows (hidden values) goes to its top_k experts in `selected`.
   path 0 runs the decode GEMV (F32); path 1 the RDNA4 grouped WMMA GEMM (FP16 operands, F32 sums).
   Outputs per route, token-major, each optional: gate_up (the gate then the up row, before the
   activation), product (SiLU(gate) * up; rounded to FP16 on path 1) and output (down of the product,
   or of down_input when given, which then needs no input). timings (optional) receives the
   milliseconds of the gate/up and the down kernels (zero for a stage not run; path 1 times its fused
   gate/up kernel, which runs for product and output). */
int sd_expert_rows(void* handle, void* const* banks, const int* kinds, uint64_t experts, uint64_t hidden, uint64_t ffn,
                   uint64_t steps, uint64_t top_k, const int32_t* selected, int path, const float* input,
                   const float* down_input, float* gate_up, float* product, float* output, double* timings);

/* DeepSeek-V4.1's vision encoder (gpu/vision.hpp), each weight a device address: products FP16
 * (rows of their input's width; gate_up the gate's rows, then the up's), norms and biases F32. */
typedef struct sd_vision_layer {
    const void* norm1;
    const void* qkv;
    const void* qkv_bias;
    const void* out;
    const void* out_bias;
    const void* norm2;
    const void* gate_up;
    const void* down;
} sd_vision_layer;

typedef struct sd_vision {
    uint64_t layers;
    uint64_t width;
    uint64_t heads;
    uint64_t ffn;
    uint64_t patch_values;
    uint64_t out_width;
    uint64_t downsample;
    float eps;
    float rope_theta;
    const void* patch;
    const void* patch_bias;
    const void* norm;
    const void* align1;
    const void* align1_bias;
    const void* align2;
    const void* align2_bias;
    const sd_vision_layer* layer; /* host memory: `layers` of them */
} sd_vision;

/* The scratch bytes an image of grid_h x grid_w patches takes. */
int sd_vision_scratch_bytes(const sd_vision* model, uint64_t grid_h, uint64_t grid_w, uint64_t* bytes);
/* One image on the device's stream: `patches` ([grid_h * grid_w][patch_values], FP16, reading
 * order) to `out`, the aligner's rows ([ceil(grid_h / downsample) * ceil(grid_w / downsample)]
 * [out_width], F32, reading order). */
int sd_vision_encode(void* handle, const sd_vision* model, const void* patches, uint64_t grid_h, uint64_t grid_w, void* scratch,
                     uint64_t scratch_bytes, float* out);
/* `count` BF16 values in place as FP16. */
int sd_vision_half(void* handle, void* values, uint64_t count);

/* One block of Qwen3.8's vision tower (width 1152, 16 heads of 72, FFN 4304): its products FP16 ([rows][cols]), its vectors F32. */
typedef struct sd_qwen_vision_layer {
    const void* norm1;
    const void* norm1_bias;
    const void* qkv;
    const void* qkv_bias;
    const void* out;
    const void* out_bias;
    const void* norm2;
    const void* norm2_bias;
    const void* up;
    const void* up_bias;
    const void* down;
    const void* down_bias;
} sd_qwen_vision_layer;

/* A Qwen model's merger: the post norm, mm.0 (4608 to 4608) and mm.2 (4608 to the model's hidden width). */
typedef struct sd_qwen_vision_merger {
    const void* norm;
    const void* norm_bias;
    const void* up;
    const void* up_bias;
    const void* down;
    const void* down_bias;
} sd_qwen_vision_merger;

/* The scratch bytes `patches` patches (a multiple of four) take, for a block and for the merger. */
int sd_qwen_vision_scratch_bytes(uint64_t patches, uint64_t* bytes);
/* One block on the device's stream over `x` ([patches][1152], F32, merge order), in place; `cosines` and `sines` are each
 * patch's 36 angles (18 by its row, then 18 by its column). */
int sd_qwen_vision_block(void* handle, const sd_qwen_vision_layer* layer, float* x, const float* cosines, const float* sines,
                         uint64_t patches, void* scratch, uint64_t scratch_bytes);
/* The merger over `x` after the last block: `out` is [patches / 4][hidden], F32. */
int sd_qwen_vision_merge(void* handle, const float* x, const sd_qwen_vision_merger* merger, uint64_t patches, void* scratch,
                         uint64_t scratch_bytes, float* out);

/* Inkling-2-Mini's vision tower (gpu/inkling_vision.hpp): a block's weights, its products FP16 ([out][in]), the rest F32. qkv is
 * q, k and v's three [1024][1024] one after another ([3072][1024]), qkv_bias theirs; scale1 and scale2 the branches' layer scales. */
typedef struct sd_ink_vision_layer {
    const void* norm1;
    const void* norm1_bias;
    const void* qkv;
    const void* qkv_bias;
    const void* out;
    const void* out_bias;
    const void* scale1;
    const void* norm2;
    const void* norm2_bias;
    const void* up;
    const void* up_bias;
    const void* down;
    const void* down_bias;
    const void* scale2;
} sd_ink_vision_layer;

/* The scratch bytes an image of `patches` patches (a multiple of four; its rows are a class row and the patches') takes, for a block
 * and for the merger. */
int sd_ink_vision_scratch_bytes(uint64_t patches, uint64_t* bytes);
/* x[1..] += pixels . patch^T ([patches][1200] FP16 against [1024][1200] FP16), then every row of x ([patches + 1][1024], F32, the
 * class row first, the patches' rows holding their position embeddings) LayerNorm'ed in place (pre_layernorm). */
int sd_ink_vision_embed(void* handle, const void* patch, const void* pixels, uint64_t patches, const float* norm, const float* norm_bias,
                        float* x);
/* One block on the device's stream over `x` ([rows][1024], F32), in place; `cosines` and `sines` are each row's 32 angles (16 by its
 * column, then 16 by its row; the class row's 0). */
int sd_ink_vision_block(void* handle, const sd_ink_vision_layer* layer, float* x, const float* cosines, const float* sines, uint64_t rows,
                        void* scratch, uint64_t scratch_bytes);
/* The merger over the patch rows of `x` after the last block (mm.1 [4096][4096] and mm.2 [2304][4096], FP16): `out` is
 * [patches / 4][2304], F32. */
int sd_ink_vision_merge(void* handle, const float* x, const void* up, const void* down, uint64_t patches, void* scratch, uint64_t scratch_bytes,
                        float* out);

/* Qwen3.8-Flash-Next DFlash2 block-diffusion drafter (gpu/dflash2.hpp). */
typedef struct sd_dflash2_layer {
    const void* attn_norm;
    const void* attn_base;
    const void* attn_kproj;
    int attn_kproj_kind;
    const void* q_proj;
    int q_proj_kind;
    const void* k_proj;
    int k_proj_kind;
    const void* v_proj;
    int v_proj_kind;
    const void* o_proj;
    int o_proj_kind;
    const void* q_norm;
    const void* k_norm;
    const void* ffn_norm;
    const void* ffn_base;
    const void* ffn_kproj;
    int ffn_kproj_kind;
    const void* gate_proj;
    int gate_proj_kind;
    const void* up_proj;
    int up_proj_kind;
    const void* down_proj;
    int down_proj_kind;
} sd_dflash2_layer;

typedef struct sd_dflash2_weights {
    const void* fc;
    int fc_kind;
    const void* hidden_norm;
    const void* norm;
    const void* hidden_proj;
    int hidden_proj_kind;
    sd_dflash2_layer layers[5];
} sd_dflash2_weights;

int sd_dflash2_enable_tap(void* handle, uint64_t prefill_rows);
int sd_dflash2_arm_prefill(void* handle, uint64_t tap_begin, uint64_t tap_count);
int sd_dflash2_copy_tap(void* dst_handle, void* src_handle, int prefill, uint64_t dst_row, uint64_t src_row,
                        uint64_t rows, uint32_t slot_mask);
int sd_dflash2_create(void* handle, const sd_dflash2_weights* weights);
int sd_dflash2_create_part(void* handle, const sd_dflash2_weights* weights, uint64_t parts, uint64_t part);
int sd_dflash2_reset(void* handle, uint64_t floor_pos);
int sd_dflash2_ingest(void* handle, int source_kind, const void* host_tap, uint64_t base_pos, uint64_t rows);
typedef struct sd_dflash2_batch_slot {
    uint64_t slot;
    uint64_t start_pos;
    uint64_t block_size;
} sd_dflash2_batch_slot;

int sd_dflash2_draft(void* handle, uint64_t start_pos, uint64_t block_size, const float* noise_embeddings,
                     float* hidden_proj_out, float* hidden_out);
int sd_dflash2_validate_batch(void* handle, const sd_dflash2_batch_slot* slots, uint64_t num_slots);
int sd_dflash2_draft_batch(void* handle, const sd_dflash2_batch_slot* slots, uint64_t num_slots,
                           const float* noise_embeddings, float* hidden_proj_out, float* hidden_out);
int sd_dflash2_head(void* handle, const void* head_weight, int head_kind, uint64_t vocabulary, uint64_t split,
                    void* peer_head, uint64_t rows, unsigned int top_count, float* best_out, float* hidden_proj_out);
int sd_dflash2_ring_info(void* handle, uint64_t* ring_begin, uint64_t* ring_end, uint64_t* bytes_out);
int sd_dflash2_save_ring(void* handle, void* dst, uint64_t bytes, uint64_t* ring_begin, uint64_t* ring_end);
int sd_dflash2_restore_ring(void* handle, const void* src, uint64_t bytes, uint64_t ring_begin, uint64_t ring_end);

/* Inkling-2-Mini (inkling2_loop): a device's weights, by pointer, and a pass of token rows. A matrix's rows are its outputs, its
 * cols its inputs, kind its GGML type; the routed experts are experts x rows x cols. */
typedef struct sd_ink_matrix { const void* data; uint64_t rows, cols; int32_t kind; } sd_ink_matrix;
typedef struct sd_ink_layer {
    sd_ink_matrix q, k, v, gate, out, rel, sink, k_dyn, v_dyn, router;
    const float *attn_norm, *q_norm, *k_norm, *v_norm, *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv;
    const float* attn_res_query; uint64_t attn_res_queries;
    const float *ffn_res_query, *ffn_norm, *probs_bias;
    const void *gate_up, *down; const float *gate_up_scale, *down_scale;   /* per-expert scales where the GGUF has them, else none */
    int32_t expert_kind;   /* the gate/up experts' GGML type: NVFP4 (40), Q8_0, BF16, or a K-quant, IQ type, Q2_0 or MXFP4 */
    int32_t down_kind;     /* the down experts' GGML type, from the same set */
    int32_t swa;
    const float* msg_query; sd_ink_matrix ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    /* Partial residency (null: every expert on the device in gate_up and down): each expert's matrix on the device, null for one the
       CPU computes from the whole tensors in host memory (gate_up_host, down_host) and their scales (gate_up_scale_host,
       down_scale_host, null where the GGUF has none). */
    const void* const* gate_up_experts; const void* const* down_experts;
    const void* gate_up_host; const void* down_host; const float* gate_up_scale_host; const float* down_scale_host;
} sd_ink_layer;
typedef struct sd_ink_model {
    uint64_t hidden, heads, kv_heads, head_dim, rel, rel_extent, window, conv, block, experts, used, ffn, vocab, vocab_unpadded;
    uint64_t loop_start, loop_end, passes, rank, layers, log_floor;
    float eps, qk_clip, rel_clip, log_alpha, situ_beta, situ_linear_beta, expert_scale, softcap;
    sd_ink_matrix embed, head;
    const float *embed_norm, *output_norm, *output_res_query;
    const sd_ink_layer* layer;
} sd_ink_model;
int sd_ink_create(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, void** engine);
// An engine for the layer slots [step_begin, step_end) of a pass in their order of execution (0, UINT64_MAX: all): their state on this
// device. Two such parts run a pass with sd_ink_forward_pair.
int sd_ink_create_part(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, uint64_t step_begin, uint64_t step_end,
                       void** engine);
// A pass on two devices: engine `first` (the pass's first steps) then engine `second` (the rest); logits (the last row's) or null.
int sd_ink_forward_pair(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                        uint64_t position, float* logits);
// A tensor-parallel part `tp` of `tps` (1 or 2): its share of the heads, of each expert's rows and columns, and of the vocabulary;
// the model's matrices are this device's copies of the whole ones. A context of 0: the full-attention slots' K/V rows wait for
// sd_ink_set_context (the sliding-window rings hold the window and a batch).
int sd_ink_create_tp(void* handle, const sd_ink_model* model, uint64_t context, uint64_t max_rows, uint64_t step_begin, uint64_t step_end,
                     uint64_t tp, uint64_t tps, void** engine);
// The positions of context the device's budget has left room for (an engine made with no context, after its link).
int sd_ink_room(void* handle, void* engine, uint64_t* positions);
// An engine made with no context: its full-attention slots' K/V rows for `context` positions.
int sd_ink_set_context(void* handle, void* engine, uint64_t context);
// Two tensor-parallel parts' sums linked; then a pass on both (logits of the whole vocabulary, or null).
int sd_ink_link_tp(void* handle_first, void* first, void* handle_second, void* second);
int sd_ink_forward_tp(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                      uint64_t position, float* logits);
int sd_ink_forward(void* handle, void* engine, const uint32_t* tokens, uint64_t rows, uint64_t position, float* logits);
/* Multi-row speculative verification (1..8 rows): saves convolution snapshots and outputs all rows' logits. */
int sd_ink_verify(void* handle, void* engine, const uint32_t* tokens, uint64_t rows, uint64_t position, float* logits);
int sd_ink_verify_tp(void* handle_first, void* first, void* handle_second, void* second, const uint32_t* tokens, uint64_t rows,
                     uint64_t position, float* logits);
/* Restore all convolution histories after sd_ink_verify / sd_ink_verify_tp to the state after `kept` tokens. */
int sd_ink_rewind(void* handle, void* engine, uint64_t kept);
/* Enable BF16 target hidden-state capture at up to 4 execution steps (e.g. [5, 23, 41, 48]) for DSpark drafting. */
int sd_ink_enable_taps(void* handle, void* engine, const uint64_t* target_steps, uint64_t count);
int sd_ink_reset(void* handle, void* engine);
/* Stage per-pass image embedding overrides (applied right after embed + embed_norm on the next pass; count=0 clears). */
int sd_ink_set_image_rows(void* handle, void* engine, const uint32_t* row_indices, const float* rows, uint64_t count);
/* Sequence-state snapshots (convolution histories + SWA ring rows + full-attention K/V rows) for checkpoints and prefix cache. */
int sd_ink_snapshot_bytes(void* engine, uint64_t position, uint64_t* bytes);
int sd_ink_snapshot_check(void* engine, const void* data, uint64_t bytes, uint64_t* out_position);
int sd_ink_snapshot_save(void* handle, void* engine, uint64_t position, void* out, uint64_t capacity);
int sd_ink_snapshot_restore(void* handle, void* engine, uint64_t position, const void* data, uint64_t bytes);
/* Each layer's experts' choices since the engine was made, layers x experts (for placing the most chosen on the device). */
int sd_ink_counts(void* handle, void* engine, uint32_t* out);
int sd_ink_destroy(void* handle, void* engine);

/* Inkling-2-Mini DSpark speculative drafter (gpu/inkling_dspark.hpp): 3-layer block-diffusion + recurrent Markov head. */
typedef struct sd_ink_dspark_layer {
    const float *ctx_mix, *ctx_norm;
    sd_ink_matrix k_ctx, v_ctx;
    const float *k_ctx_norm;
    const float *attn_norm;
    sd_ink_matrix q, k, v, out;
    const float *q_norm, *k_norm;
    const float *ffn_norm;
    sd_ink_matrix gate, up, down;
    int32_t swa;
} sd_ink_dspark_layer;
typedef struct sd_ink_dspark_model {
    uint64_t layers, hidden, heads, kv_heads, head_dim, ffn, block_size, markov_rank, vocab_unpadded, swa_window;
    uint64_t target_layers[4];
    float eps, rope_theta, softcap;
    const float *token_embd_norm, *mask_embd, *output_norm;
    const float *markov_ctx_mix, *markov_ctx_norm;
    sd_ink_matrix joint_proj;
    const float *joint_proj_bias;
    sd_ink_matrix markov_w1;
    sd_ink_matrix markov_w2;
    const float *markov_w2_bias;
    const sd_ink_dspark_layer *layer;
} sd_ink_dspark_model;
int sd_ink_dspark_create(void* handle, void* target_engine, const sd_ink_dspark_model* model, uint64_t context, void** drafter);
int sd_ink_dspark_set_context(void* handle, void* drafter, uint64_t context);
int sd_ink_dspark_reset(void* handle, void* drafter);
int sd_ink_dspark_inject(void* handle, void* drafter, void* target_engine, uint64_t position, uint64_t rows);
int sd_ink_dspark_draft(void* handle, void* drafter, void* target_engine,
                        void* peer_handle, void* peer_target_engine,
                        uint32_t anchor_token, uint64_t anchor_pos, uint64_t max_draft,
                        float inverse_temperature, uint64_t seed,
                        int32_t* out_tokens, float* out_probs, uint64_t* out_count);
int sd_ink_dspark_drawn_row(void* handle, void* drafter, uint64_t slot, float* out_logits);
int sd_ink_dspark_snapshot_bytes(void* drafter, uint64_t position, uint64_t* bytes);
int sd_ink_dspark_snapshot_check(void* drafter, const void* data, uint64_t bytes, uint64_t* out_position);
int sd_ink_dspark_snapshot_save(void* handle, void* drafter, uint64_t position, void* out, uint64_t capacity);
int sd_ink_dspark_snapshot_restore(void* handle, void* drafter, uint64_t position, const void* data, uint64_t bytes);
int sd_ink_dspark_destroy(void* handle, void* drafter);

/* NemoChonk architecture ops (gpu/nemochonk.cu): 3-stream scalar hyper-connections,
   LayerNorm with bias, clamped squared-ReLU, Gated DeltaProduct (r=3), FP16 MQA + BF16
   indexer KV append, dense/sparse NoPE MQA attention, and 2-role (up + down) routed MoE. */
int sd_op_nemo_hc_read(void* handle, const float* streams, uint64_t rows, uint64_t width,
                       const float* w0, const float* norm0, float* out0,
                       const float* w1, const float* norm1, float* out1, float eps);
int sd_op_nemo_hc_write(void* handle, float* streams, uint64_t rows, uint64_t width,
                        const float* mix, const float* w, const float* update);
int sd_op_nemo_hc_write_read(void* handle, float* streams, uint64_t rows, uint64_t width,
                             const float* mix, const float* w_write, const float* update,
                             const float* r0, const float* norm0, float* out0,
                             const float* r1, const float* norm1, float* out1, float eps);
int sd_op_nemo_hc_write_part(void* handle, int channel, float* streams, uint64_t rows, uint64_t width,
                             const float* mix, const float* w, const float* sub_part, const float* extra_add);
int sd_op_nemo_hc_write_read_part(void* handle, int channel, float* streams, uint64_t rows, uint64_t width,
                                  const float* mix, const float* w_write, const float* sub_part, const float* extra_add,
                                  const float* r0, const float* norm0, float* out0,
                                  const float* r1, const float* norm1, float* out1, float eps);
int sd_op_nemo_rms_norm_part(void* handle, int channel, const float* part, const float* weight,
                             uint64_t rows, uint64_t width, float eps, float* out);
int sd_op_nemo_layernorm(void* handle, const float* input, const float* weight, const float* bias,
                         uint64_t rows, uint64_t width, float eps, float* output);
int sd_op_nemo_clamped_relu2(void* handle, const float* input, uint64_t count, float clamp, float* output);
uint64_t sd_nemo_gdp_scratch_bytes(uint64_t heads, uint64_t steps);
int sd_op_nemo_gdp(void* handle, float* qkv, float* conv_history, const float* conv_taps,
                   const float* gate, const float* alpha, const float* beta,
                   const float* dt_bias, const float* ssm_a, const float* ssm_norm,
                   float* state, uint64_t heads, uint64_t steps,
                   float decay_min, float l2_eps, float rms_eps,
                   float* scratch, uint64_t scratch_bytes, float* output);
int sd_op_nemo_gdp_backup(void* handle, float* qkv, float* conv_history, const float* conv_taps,
                          const float* gate, const float* alpha, const float* beta,
                          const float* dt_bias, const float* ssm_a, const float* ssm_norm,
                          float* state, uint64_t heads, uint64_t steps,
                          float decay_min, float l2_eps, float rms_eps,
                          float* const* backup_states, float* const* backup_convs, uint64_t backup_count,
                          float* output);
int sd_op_nemo_kv_append(void* handle, const float* k, const float* v, const float* idx_k,
                         const int32_t* positions, uint64_t rows, uint64_t kv_dim, uint64_t idx_dim,
                         void* k_cache, void* v_cache, void* idx_k_cache, uint64_t cache_rows);
int sd_op_nemo_mqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions,
                             const int32_t* selected, uint64_t top_k,
                             uint64_t rows, uint64_t heads, uint64_t dim, float scale,
                             float* scratch, uint64_t scratch_bytes, float* out);
typedef struct sd_nemo_moe_split {
    uint64_t ffn_first, ffn_rows, hidden_first, hidden_rows;
    int stages;
    int send;
} sd_nemo_moe_split;
int sd_op_nemo_experts_2role(void* handle, const uint64_t* bases, const uint64_t* table, uint64_t table_count,
                             const int32_t* ids, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                             uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k,
                             const float* input, uint64_t input_stride, const float* weights, float clamp,
                             int accumulate, float* product, float* out, uint64_t out_stride,
                             const sd_nemo_moe_split* split);
int sd_op_nemo_experts_grouped(void* handle, const uint64_t* bases, const uint32_t* firsts, const uint32_t* counts,
                               uint64_t num_experts, uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                               uint64_t hidden, uint64_t ffn, uint64_t total_routes,
                               const int32_t* route_tokens, const float* route_weights,
                               const float* input, uint64_t input_stride, float clamp,
                               float* product, float* out, uint64_t out_stride,
                               void* tables, uint64_t table_bytes,
                               const sd_nemo_moe_split* split);
int sd_op_nemo_experts_grouped_device(void* handle, const uint64_t* expert_table, uint64_t num_experts,
                                      uint64_t slot_bytes, const uint64_t* offsets, const int* kinds,
                                      uint64_t hidden, uint64_t ffn, uint64_t rows, uint64_t top_k,
                                      const int32_t* route_ids, const float* route_weights,
                                      const float* input, uint64_t input_stride, float clamp,
                                      float* product, float* out, uint64_t out_stride,
                                      void* tables, uint64_t table_bytes,
                                      int32_t* g_tok_slot, float* g_weights);
int sd_op_nemo_exchange_halves(void* h0, void* h1, void* buf0, void* buf1,
                               uint64_t first_bytes, uint64_t second_bytes);
int sd_op_nemo_gdp_restore_all(void* handle, const uint64_t* table, uint64_t layers,
                               uint64_t state_bytes, uint64_t conv_bytes);
int sd_op_nemo_router_shard_send(void* handle, int channel, const float* weights,
                                 uint64_t rows, uint64_t cols, const float* input,
                                 uint64_t steps, float* out_part);
int sd_op_nemo_route_part(void* handle, int channel, int part_idx, const float* my_part,
                          const float* bias, uint64_t rows, uint64_t share, uint64_t k,
                          int gating, int normalize, float scale,
                          int32_t* ids, float* route_weights);
int sd_op_nemo_q8_soa_to_q4_soa(void* handle, const void* q8_soa, void* q4_soa,
                                uint64_t rows, uint64_t cols);
int sd_op_nemo_q4_soa_gemv1(void* handle, const void* q4_soa, uint64_t rows, uint64_t cols,
                            const float* input, float* output);
int sd_op_nemo_vision_rope_pack(void* handle, const float* src, uint64_t chunk_rows,
                                uint64_t row_offset, uint64_t total_rows, uint64_t patch_w,
                                uint64_t heads, uint64_t head_dim, float theta, int mode,
                                void* dst_half);
int sd_op_nemo_vision_attn_slice(void* handle, const void* q, const void* k, const void* v,
                                 uint64_t q_offset, uint64_t q_rows, uint64_t total_rows,
                                 uint64_t heads, uint64_t head_dim,
                                 void* scratch, uint64_t scratch_bytes, float* out);
int sd_op_nemo_vision_gelu(void* handle, const float* x, uint64_t count, float* out);

/* Muse-Glimmer architecture & companion DFlash2 ops (gpu/muse_glimmer.cu). */
int sd_op_muse_kv_append(void* handle, const float* k, const float* v, const int32_t* positions,
                         uint64_t rows, uint64_t kv_heads, uint64_t head_dim,
                         void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring);
/* Per-slot KV & attention descriptor for E2 multi-slot batched QK-norm/RoPE/KV and GQA attention
   (S2-5; pre-reserves `page_table`/`page_size` for S4 SharedPaged KV and separate K/V head strides
   for S5 asymmetric KV quantization). Exactly 64 bytes. */
typedef struct sd_muse_slot_attn_desc {
    void* k_cache;
    void* v_cache;
    const int32_t* page_table;
    uint64_t cache_rows;
    uint32_t k_head_bytes;
    uint32_t v_head_bytes;
    uint32_t row_off;
    uint32_t rows;
    uint32_t flags;       /* bit 0: is_ring, bit 1: is_tree, bit 2: kv_q8 */
    uint32_t page_size;
    uint32_t page_table_len;
    uint32_t reserved;
} sd_muse_slot_attn_desc;

/* Returns 1 when this device supports `sd_op_muse_gqa_attention_batched` (RDNA4 HIP or sm_80+ CUDA
   with half_gemm enabled), else 0 so callers fall back cleanly to per-slot scalar GQA. */
int sd_muse_supports_batched_attn(void* handle);
int sd_op_muse_qk_norm_rope_kv_batched(void* handle, float* q, const float* k, const float* v,
                                       const float* q_norm_w, const float* k_norm_w,
                                       const int32_t* positions, const int32_t* rope_positions,
                                       const float* rope_freqs,
                                       const sd_muse_slot_attn_desc* descs, uint64_t num_slots,
                                       uint64_t total_rows, uint64_t q_heads, uint64_t kv_heads,
                                       uint64_t head_dim, float eps, int apply_rope, int kv_q8);
int sd_op_muse_gqa_attention_batched(void* handle, const float* q,
                                     const sd_muse_slot_attn_desc* descs, uint64_t num_slots,
                                     const int32_t* positions, const int32_t* rope_positions,
                                     const uint8_t* tree_ancestors, uint64_t window,
                                     const float* gate, uint64_t total_rows, uint64_t max_slot_rows,
                                     uint64_t heads, uint64_t kv_heads, uint64_t head_dim,
                                     float scale, int kv_q8, int has_tree,
                                     float* scratch, uint64_t scratch_bytes, float* out);
int sd_op_muse_qk_norm_rope_kv(void* handle, float* q, const float* k, const float* v,
                               const float* q_norm_w, const float* k_norm_w,
                               const int32_t* positions, const float* rope_freqs,
                               uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                               float eps, int apply_rope,
                               void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8);
int sd_op_muse_qk_norm_rope_kv_tree(void* handle, float* q, const float* k, const float* v,
                                    const float* q_norm_w, const float* k_norm_w,
                                    const int32_t* positions, const int32_t* rope_positions, const float* rope_freqs,
                                    uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                    float eps, int apply_rope,
                                    void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8);
int sd_op_muse_qk_norm_rope_kv_paged(void* handle, float* q, const float* k, const float* v,
                                     const float* q_norm_w, const float* k_norm_w,
                                     const int32_t* positions, const int32_t* rope_positions, const float* rope_freqs,
                                     uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                     float eps, int apply_rope,
                                     void* k_cache, void* v_cache, uint64_t cache_rows, int is_ring, int kv_q8,
                                     const int32_t* page_table, uint64_t page_table_len, uint64_t page_size);
int sd_op_muse_dflash_qk_norm_rope_kv(void* handle, float* q, float* k, const float* v,
                                      const float* q_norm_w, const float* k_norm_w,
                                      const int32_t* positions, const float* rope_freqs,
                                      uint64_t rows, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                      float eps, void* k_ring, void* v_ring, uint64_t window);
int sd_op_muse_post_add_pre_norm(void* handle, const float* sub_out, const float* post_w, float post_eps,
                                 float* x, const float* pre_w, float pre_eps, float* out_normed,
                                 uint64_t rows, uint64_t width);
int sd_op_muse_post_add_pre_norm_part(void* handle, int channel, const float* sub_part,
                                      const float* post_w, float post_eps, float* x,
                                      const float* pre_w, float pre_eps, float* out_normed,
                                      uint64_t rows, uint64_t width);
int sd_op_muse_tap_copy(void* handle, const float* x, float* tap,
                        uint64_t rows, uint64_t width, uint64_t t_cnt, uint64_t slot);
int sd_op_muse_tap_compact(void* handle, float* tap, uint64_t max_rows, uint64_t feat_dim,
                           const uint32_t* path, uint64_t keep);
int sd_muse_kv_table_init(void* handle, void* table_buf, const void* const* k_caches, const void* const* v_caches,
                          const uint64_t* cache_rows, const int* is_ring, const int* kv_q8,
                          uint64_t layers, uint64_t kv_heads);
int sd_muse_kv_table_init_paged(void* handle, void* table_buf, const void* const* k_caches, const void* const* v_caches,
                                const uint64_t* cache_rows, const int* is_ring, const int* kv_q8,
                                uint64_t layers, uint64_t kv_heads,
                                const int32_t* page_table, uint64_t page_table_len, uint64_t page_size);
int sd_op_muse_kv_compact_batch(void* handle, const void* table_buf, uint64_t layers, uint64_t kv_heads,
                                uint64_t pos0, const uint32_t* path, uint64_t keep);
int sd_op_muse_kv_copy_page(void* handle, const void* table_buf, uint64_t layers, uint64_t kv_heads,
                            uint64_t src_page, uint64_t dst_page, uint64_t page_size);
int sd_op_muse_gqa_attention(void* handle, const float* q, const void* k_cache, const void* v_cache,
                             uint64_t cache_rows, const int32_t* positions, uint64_t window,
                             const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                             uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                             float* out);
int sd_op_muse_gqa_attention_lora(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                  uint64_t cache_rows, const int32_t* positions, uint64_t window,
                                  const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                  uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                  float* out, const float* lora_a, uint64_t lora_rank, float* lora_t_out);
int sd_op_muse_gqa_attention_tree(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                  uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                  const uint8_t* tree_ancestors, uint64_t window,
                                  const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                  uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                  float* out);
int sd_op_muse_gqa_attention_tree_lora(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                       uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                       const uint8_t* tree_ancestors, uint64_t window,
                                       const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                       uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                       float* out, const float* lora_a, uint64_t lora_rank, float* lora_t_out);
int sd_op_muse_gqa_attention_prefill(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                     uint64_t cache_rows, const int32_t* positions, uint64_t pos0, uint64_t window,
                                     const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                     uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                     float* out);
int sd_op_muse_gqa_attention_paged(void* handle, const float* q, const void* k_cache, const void* v_cache,
                                   uint64_t cache_rows, const int32_t* positions, const int32_t* rope_positions,
                                   const uint8_t* tree_ancestors, int64_t pos0_hint, uint64_t window,
                                   const float* gate, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                                   uint64_t head_dim, float scale, int kv_q8, float* scratch, uint64_t scratch_bytes,
                                   float* out, const int32_t* page_table, uint64_t page_table_len, uint64_t page_size,
                                   const float* lora_a, uint64_t lora_rank, float* lora_t_out);
int sd_op_muse_logit_softcap(void* handle, float* logits, uint64_t count, float scale, float softcap);
int sd_op_muse_dflash_conv(void* handle, const float* x, const float* dyn, const float* base_kernel,
                           uint64_t rows, uint64_t width, uint64_t group_size,
                           int stage, int accumulate, float* out);
int sd_op_muse_dflash_conv_part(void* handle, int channel, const float* x_part, const float* dyn,
                                const float* base_kernel, uint64_t rows, uint64_t width,
                                uint64_t group_size, int stage, int accumulate, float* out);
int sd_op_muse_dflash_conv_norm(void* handle, const float* x, const float* dyn, const float* base_kernel,
                                uint64_t rows, uint64_t width, uint64_t group_size,
                                int stage, int accumulate, float* out,
                                const float* norm_weight, float eps, float* normed);
int sd_op_muse_dflash_conv_part_norm(void* handle, int channel, const float* x_part, const float* dyn,
                                     const float* base_kernel, uint64_t rows, uint64_t width,
                                     uint64_t group_size, int stage, int accumulate, float* out,
                                     const float* norm_weight, float eps, float* normed);
int sd_op_muse_dflash_attn(void* handle, const float* q, const float* k_block, const float* v_block,
                           const void* k_ring, const void* v_ring, const uint64_t* params,
                           uint64_t window, uint64_t rows, uint64_t heads, uint64_t kv_heads,
                           uint64_t head_dim, float scale, int causal,
                           float* scratch, uint64_t scratch_bytes, float* out);
int sd_op_muse_topk_rows(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                         uint64_t k, uint32_t col_offset, float* scratch, uint64_t scratch_bytes,
                         float* out_vals, uint32_t* out_ids);
int sd_op_muse_topk_rows_z(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                           uint64_t k, uint32_t col_offset, float inv_temp,
                           float* scratch, uint64_t scratch_bytes,
                           float* out_vals, uint32_t* out_ids, float* out_z);
int sd_op_muse_topk_rows_z_softcap(void* handle, const float* logits, uint64_t rows, uint64_t cols,
                                   uint64_t k, uint32_t col_offset, float inv_temp,
                                   float logit_scale, float softcap,
                                   float* scratch, uint64_t scratch_bytes,
                                   float* out_vals, uint32_t* out_ids, float* out_z);
int sd_op_muse_wmma_linears(void* handle, const sd_linear* items, uint64_t count,
                            uint64_t steps, uint64_t input_stride, uint64_t output_stride,
                            float* scratch, uint64_t scratch_bytes);
int sd_op_muse_wmma_linear_send(void* handle, int channel, const void* weights, int kind,
                                uint64_t rows, uint64_t cols, const float* input,
                                uint64_t steps, float* output);
int sd_op_muse_dma_prefetch(void* handle, void* dst_vram, const void* src_host_state,
                            uint64_t bytes, uint32_t slot);
int sd_op_muse_dma_wait(void* handle, uint32_t slot);
int sd_op_muse_dma_release(void* handle, uint32_t slot);
int sd_op_muse_vision_layer_norm(void* handle, const float* x, const float* weight, const float* bias,
                                 uint64_t rows, uint64_t width, float eps, float* out);
int sd_op_muse_vision_bias_rope_qkv(void* handle, const float* q, const float* k, const float* v,
                                    const float* bq, const float* bk, const float* bv,
                                    const int32_t* pos_w, const int32_t* pos_h,
                                    uint64_t rows, uint64_t heads, uint64_t head_dim, float theta,
                                    void* q_out, void* k_out, void* v_out);
int sd_op_muse_vision_attn(void* handle, const void* q, const void* k, const void* v,
                           const uint64_t* win_offsets, const uint64_t* win_lens, uint64_t n_windows,
                           uint64_t rows, uint64_t heads, uint64_t head_dim,
                           void* scratch, uint64_t scratch_bytes, float* out);
int sd_op_muse_vision_bias_gelu(void* handle, const float* x, const float* bias,
                                uint64_t rows, uint64_t width, float* out);
int sd_op_muse_vision_res_add_bias(void* handle, float* x, const float* y, const float* bias,
                                   uint64_t rows, uint64_t width);
int sd_op_muse_vision_pixel_shuffle(void* handle, const float* x, const int32_t* gather,
                                    uint64_t n_out, uint64_t width, float* out);
int sd_op_muse_kv_transfer_batch(void* handle, const void* const* dev_ptrs, void* const* host_ptrs,
                                 const uint64_t* bytes, uint64_t count, int to_host, int sync);
/* LoRA adapter ops for Muse-Glimmer: A is [rank, cols] F32 (this device's input column slice), B is [rank, width] F32
   transposed with each adapter's scale pre-multiplied (multiple adapters concatenated along rank). */
int sd_op_muse_lora_proj_a(void* handle, const void* x, int x_half, uint64_t rows, uint64_t cols,
                           const float* a, uint64_t rank, float* t_out);
int sd_op_muse_swiglu_lora_a(void* handle, const float* gate, const float* up, uint64_t rows, uint64_t cols,
                             const float* a, uint64_t rank, float* hidden_out, float* t_out);
int sd_op_muse_lora_add(void* handle, const void* x, int x_half, uint64_t rows, uint64_t cols,
                        const float* a, const float* b, uint64_t rank, uint64_t width, float* out,
                        float* t_scratch);
int sd_op_muse_lora_add_send(void* handle, int channel, const void* x, int x_half, uint64_t rows, uint64_t cols,
                             const float* a, const float* b, uint64_t rank, uint64_t width, float* out,
                             float* t_scratch);
int sd_op_muse_wmma_linear_lora(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols,
                                const float* input, uint64_t steps, float* output,
                                const float* lora_b, const float* lora_t, uint64_t lora_rank,
                                void* scratch, uint64_t scratch_bytes);
int sd_op_muse_wmma_linear_send_lora(void* handle, int channel, const void* weights, int kind, uint64_t rows,
                                     uint64_t cols, const float* input, uint64_t steps, float* output,
                                     const float* lora_b, const float* lora_t, uint64_t lora_rank,
                                     void* scratch, uint64_t scratch_bytes);
int sd_op_muse_swiglu_half(void* handle, const float* gate, const float* up,
                           uint64_t rows, uint64_t width, void* out_half);
int sd_op_muse_swiglu_q8_linear(void* handle, const float* gate, const float* up,
                                const void* weights, int kind, uint64_t rows, uint64_t cols,
                                uint64_t steps, float* output, uint64_t output_stride,
                                float* scratch, uint64_t scratch_bytes);
int sd_muse_fast_vec1(void* handle, int on);
int sd_op_muse_fused_gate_up_swiglu(void* handle,
                                    const void* gate_weights, int gate_kind,
                                    const void* up_weights, int up_kind,
                                    uint64_t rows, uint64_t cols,
                                    const float* input, float* hidden_out,
                                    const float* lora_a, uint64_t lora_rank, float* lora_t_out);
int sd_op_muse_fused_gate_up_swiglu_steps(void* handle,
                                          const void* gate_weights, int gate_kind,
                                          const void* up_weights, int up_kind,
                                          uint64_t rows, uint64_t cols, uint64_t steps,
                                          const float* input, float* hidden_out,
                                          const float* lora_a, uint64_t lora_rank, float* lora_t_out);
int sd_op_muse_sum_half_start(void* const* handles, const float* const* parts,
                              void* const* half_self, void* const* half_inbox,
                              uint64_t devices, uint64_t count);
int sd_op_muse_sum_half_finish(void* const* handles, float* const* outs,
                               const void* const* half_self, const void* const* half_inbox,
                               uint64_t devices, uint64_t count);
int sd_op_linear_relu2(void* handle, const void* weights, int kind, uint64_t rows, uint64_t cols,
                       const float* input, uint64_t input_stride, uint64_t steps,
                       float* output, uint64_t output_stride, float clamp);

/* Shared 256-token Paged KV pool for qwen4exp full-resident VRAM-KV (SlotLayout::SharedPaged). */
int sd_paged_kv_create(void* handle, uint32_t qsa_layers, uint32_t total_pages,
                       uint32_t max_slots, uint32_t max_pages_per_slot, uint32_t kv_planes,
                       void** kv_pool_out, void** index_pool_out);
int sd_paged_kv_destroy(void* handle);
int sd_paged_kv_set_table(void* handle, uint64_t slot, uint64_t first_page, uint64_t count,
                          const int32_t* phys_pages);
int sd_paged_kv_cow_copy(void* handle, uint32_t src_phys, uint32_t dst_phys, uint32_t prefix_tokens);
int sd_paged_kv_copy_pages(void* handle, uint32_t qsa_layer_idx, const int32_t* phys_pages,
                           uint64_t page_count, void* host_kv, float* host_idx, int to_device);
int sd_paged_kv_copy_history(void* handle, uint64_t slot, uint32_t qsa_layer_idx,
                             float* host_hist, int to_device);
int sd_paged_kv_oob_check(void* handle, uint32_t* out_flag);

#ifdef __cplusplus
}
#endif

#endif
