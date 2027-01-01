//! Generic GPU operations over device buffers (docs/DESIGN.md §10.1): shapes are arguments,
//! and an architecture composes them into its layers. Every op is queued on the device's
//! stream; only reading a buffer waits for it.

use std::ffi::{c_int, c_void};

use straydog_gpu::ffi;

use crate::gpu::{Backend, Result};

/// A device address to read (P) or write (M), into a [`Buffer`].
type P = *const c_void;
type M = *mut c_void;

fn check(status: i32) -> Result<()> {
    straydog_gpu::check(status).map(drop).map_err(|error| error.to_string())
}

/// A device allocation of one backend (freed with the backend).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buffer {
    pointer: *mut c_void,
    pub bytes: u64,
}

// A Buffer is a device address and a size, a plain value: nothing reaches the memory through it
// but the ops of the Backend that owns it, which check it against that device's allocations. So it
// may move between threads with its Backend; it is used on the thread that holds its Backend.
unsafe impl Send for Buffer {}

impl Buffer {
    /// The address `floats` F32 values (or 4-byte items) into the buffer.
    pub fn at(&self, floats: usize) -> *mut c_void {
        debug_assert!((floats as u64) * 4 <= self.bytes);
        self.pointer.wrapping_byte_add(floats * 4)
    }

    pub fn base(&self) -> *mut c_void {
        self.pointer
    }

    /// `bytes` of this buffer from `offset` bytes in (for ops that take a buffer, such as weights).
    pub fn slice(&self, offset: u64, bytes: u64) -> Buffer {
        assert!(offset + bytes <= self.bytes, "a buffer slice past its end");
        Buffer { pointer: self.pointer.wrapping_byte_add(offset as usize), bytes }
    }
}

/// A wave of experts in their slots, for the grouped WMMA kernels (`Backend::slot_moe_gate_up` and
/// `slot_moe_down`): expert i's slot at `bases[i]` holds gate and up (`ffn_share` rows of `width`
/// each, `gate_bytes` apart, of `kinds[0]` and `kinds[1]`) then down (`hidden_share` rows of `ffn`,
/// of `kinds[2]`); its routes are the grouped rows `firsts[i]`.. (`counts[i]` of them). `tables`
/// takes each launch's group and tile lists.
pub struct SlotWave<'a> {
    pub bases: &'a [u64],
    pub firsts: &'a [u32],
    pub counts: &'a [u32],
    pub gate_bytes: u64,
    pub kinds: [u32; 3],
    pub width: u64,
    pub ffn_share: u64,
    pub ffn: u64,
    pub hidden_share: u64,
    pub tables: &'a Buffer,
}

/// A device's rows of each expert for [`Backend::experts`]: gate and up rows [ffn_first,
/// ffn_first + ffn_rows), down rows [hidden_first, hidden_first + hidden_rows); stages 1 (gate/up),
/// 2 (down) or 3 (both).
pub type ExpertSplit = ffi::sd_expert_split;

/// One item of [`Backend::linears`]: `output[t][r] = weights[first_row + r] . input[t]`.
#[derive(Debug, Clone, Copy)]
pub struct Linear {
    pub weights: Buffer,
    pub kind: u32,
    pub rows: u64,
    pub cols: u64,
    pub first_row: u64,
    pub input: P,
    pub output: M,
}

/// One row for [`Backend::norm_linears_rope`] to norm and rotate beside its linears: the arguments
/// [`Backend::norm_rope`] takes for it (`rows` 1).
#[derive(Debug, Clone, Copy)]
pub struct NormRope<'a> {
    pub input: P,
    pub weight: &'a Buffer,
    pub width: u64,
    pub eps: f32,
    pub rope: Option<(u64, &'a Buffer, &'a Buffer)>,
    pub out_rows: Option<P>,
    pub out: M,
    pub out_count: u64,
}

/// One of DSpark's three independent target-feature KV projections and K-only rings.
pub struct DsparkInjectStage<'a> {
    pub kv: &'a Buffer,
    pub norm: &'a Buffer,
    pub ring: &'a Buffer,
}

/// Tensor parallel: on every device, `outs[i]` = the sum of every device's `parts[j]` (`count`
/// values each), added in device order, each device's stream waiting for the others' parts. A part
/// stays unchanged until every sum has run.
pub fn sum_devices(devices: &[&Backend], outs: &[M], parts: &[P], count: u64) -> Result<()> {
    if outs.len() != devices.len() || parts.len() != devices.len() {
        return Err("a device sum takes one out and one part per device".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    let outs: Vec<*mut f32> = outs.iter().map(|out| out.cast()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|part| part.cast()).collect();
    // SAFETY: live handles; the library checks every range against its device's allocations.
    check(unsafe { ffi::sd_op_sum_devices(handles.as_ptr(), outs.as_ptr(), parts.as_ptr(), handles.len() as u64, count) })
}

/// FP16-transport [`sum_devices`]: rounds each device's `parts[i]` to FP16 into `halves[i]`
/// (halving inter-GPU PCIe bandwidth on prefill) and sums all devices' halves identically into `outs[i]`.
pub fn sum_devices_half(devices: &[&Backend], outs: &[M], parts: &[P], halves: &[M], count: u64) -> Result<()> {
    if outs.len() != devices.len() || parts.len() != devices.len() || halves.len() != devices.len() {
        return Err("a half device sum takes one out, part, and half buffer per device".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    let outs: Vec<*mut f32> = outs.iter().map(|out| out.cast()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|part| part.cast()).collect();
    let halves: Vec<*mut c_void> = halves.to_vec();
    check(unsafe {
        ffi::sd_op_sum_devices_half(handles.as_ptr(), outs.as_ptr(), parts.as_ptr(), halves.as_ptr(), handles.len() as u64, count)
    })
}

/// [`sum_devices`] of two devices in two halves: the start copies each device's `parts` (`count` values) into the other's `inboxes`
/// on a copy engine, behind the work queued so far on both, while the devices compute on; the finish makes each device wait for
/// the copies and sums its part and its inbox in device order into `outs` (the same bits as [`sum_devices`]). A start is finished
/// before the next; parts and inboxes stay unchanged in between.
pub fn sum_devices_start(devices: &[&Backend], parts: &[P], inboxes: &[M], count: u64) -> Result<()> {
    if devices.len() != 2 || parts.len() != 2 || inboxes.len() != 2 {
        return Err("a device sum in halves takes two devices, two parts and two inboxes".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|part| part.cast()).collect();
    let inboxes: Vec<*mut f32> = inboxes.iter().map(|inbox| inbox.cast()).collect();
    // SAFETY: live handles; the library checks every range against its device's allocations.
    check(unsafe { ffi::sd_op_sum_devices_start(handles.as_ptr(), parts.as_ptr(), inboxes.as_ptr(), 2, count) })
}

/// The finish of [`sum_devices_start`] (the same parts and inboxes).
pub fn sum_devices_finish(devices: &[&Backend], outs: &[M], parts: &[P], inboxes: &[M], count: u64) -> Result<()> {
    if devices.len() != 2 || outs.len() != 2 || parts.len() != 2 || inboxes.len() != 2 {
        return Err("a device sum in halves takes two devices, two outs, two parts and two inboxes".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    let outs: Vec<*mut f32> = outs.iter().map(|out| out.cast()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|part| part.cast()).collect();
    let inboxes: Vec<*const f32> = inboxes.iter().map(|inbox| inbox.cast_const().cast()).collect();
    // SAFETY: live handles; the library checks every range against its device's allocations.
    check(unsafe { ffi::sd_op_sum_devices_finish(handles.as_ptr(), outs.as_ptr(), parts.as_ptr(), inboxes.as_ptr(), 2, count) })
}

/// Two-device async FP16 all-reduce start for Muse-Glimmer staggered half-batch prefill:
/// casts each device's F32 `parts[i]` to FP16 in `half_self[i]` on its compute stream, then
/// copies `half_self[1 - i]` -> `half_inbox[i]` asynchronously on the copy engine (`sum_stream`).
pub fn muse_sum_half_start(
    devices: &[&Backend],
    parts: &[P],
    half_self: &[M],
    half_inbox: &[M],
    count: u64,
) -> Result<()> {
    if devices.len() != 2 || parts.len() != 2 || half_self.len() != 2 || half_inbox.len() != 2 {
        return Err("muse_sum_half_start takes two devices, parts, half_self, and half_inbox".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|d| d.handle()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|p| p.cast()).collect();
    check(unsafe {
        ffi::sd_op_muse_sum_half_start(
            handles.as_ptr(),
            parts.as_ptr(),
            half_self.as_ptr(),
            half_inbox.as_ptr(),
            2,
            count,
        )
    })
}

/// Finish [`muse_sum_half_start`]: waits for both P2P copies and sums local `half_self` + `half_inbox`
/// in deterministic device order (`gpu0 + gpu1`) into F32 `outs[i]`.
pub fn muse_sum_half_finish(
    devices: &[&Backend],
    outs: &[M],
    half_self: &[P],
    half_inbox: &[P],
    count: u64,
) -> Result<()> {
    if devices.len() != 2 || outs.len() != 2 || half_self.len() != 2 || half_inbox.len() != 2 {
        return Err("muse_sum_half_finish takes two devices, outs, half_self, and half_inbox".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|d| d.handle()).collect();
    let outs: Vec<*mut f32> = outs.iter().map(|o| o.cast()).collect();
    check(unsafe {
        ffi::sd_op_muse_sum_half_finish(
            handles.as_ptr(),
            outs.as_ptr(),
            half_self.as_ptr(),
            half_inbox.as_ptr(),
            2,
            count,
        )
    })
}

/// Bidirectional simultaneous P2P exchange of two disjoint halves between two peer GPUs.
pub fn nemo_exchange_halves(
    d0: &Backend,
    d1: &Backend,
    buf0: M,
    buf1: M,
    first_bytes: u64,
    second_bytes: u64,
) -> Result<()> {
    check(unsafe {
        ffi::sd_op_nemo_exchange_halves(
            d0.handle(),
            d1.handle(),
            buf0.cast(),
            buf1.cast(),
            first_bytes,
            second_bytes,
        )
    })
}

/// Submit each device's queued work after both sides of a peer wait have been queued.
pub fn flush_devices(devices: &[&Backend]) -> Result<()> {
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    // SAFETY: every handle is live, and the native function only queries its stream.
    check(unsafe { ffi::sd_devices_flush(handles.as_ptr(), handles.len() as u64) })
}

/// Every device's `outs` (`rows` of `full` FP16 values) = each device's `parts` (rows of its `share`
/// FP16 columns) at its columns `firsts`: the devices' disjoint columns of one product, gathered
/// (the peers' read over the peer link, ordered as [`sum_devices`] orders its reads).
pub fn gather_columns(devices: &[&Backend], outs: &[M], parts: &[P], firsts: &[u64], rows: u64, share: u64, full: u64) -> Result<()> {
    if outs.len() != devices.len() || parts.len() != devices.len() || firsts.len() != devices.len() {
        return Err("a column gather takes one out, one part and one first column per device".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    // SAFETY: live handles; the library checks every range against its device's allocations.
    check(unsafe {
        ffi::sd_op_gather_columns(handles.as_ptr(), outs.as_ptr(), parts.as_ptr(), firsts.as_ptr(), handles.len() as u64, rows, share, full)
    })
}

/// Every device's `outs` (`rows` of `full` F32 values) = at each device's columns `firsts`.. (`share`
/// of them) that device's `parts` (rows of `full` values): [`sum_devices`] of parts that are zero
/// but at their device's columns, with only the others' columns read over the peer link.
pub fn gather_owned(devices: &[&Backend], outs: &[M], parts: &[P], firsts: &[u64], rows: u64, share: u64, full: u64) -> Result<()> {
    if outs.len() != devices.len() || parts.len() != devices.len() || firsts.len() != devices.len() {
        return Err("a column gather takes one out, one part and one first column per device".into());
    }
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    let outs: Vec<*mut f32> = outs.iter().map(|out| out.cast()).collect();
    let parts: Vec<*const f32> = parts.iter().map(|part| part.cast()).collect();
    // SAFETY: live handles; the library checks every range against its device's allocations.
    check(unsafe {
        ffi::sd_op_gather_owned(handles.as_ptr(), outs.as_ptr(), parts.as_ptr(), firsts.as_ptr(), handles.len() as u64, rows, share, full)
    })
}

/// Every device's later work waits until each other device's last [`sum_devices`] has read its
/// part (that sum reads the parts where they lie): before a device writes a summed part's buffer
/// again, as a pass's next wave of experts writes its activations.
pub fn devices_settle(devices: &[&Backend]) -> Result<()> {
    let handles: Vec<*mut c_void> = devices.iter().map(|device| device.handle()).collect();
    // SAFETY: live handles.
    check(unsafe { ffi::sd_devices_settle(handles.as_ptr(), handles.len() as u64) })
}

impl Backend {
    /// A zeroed device buffer.
    #[track_caller]
    pub fn buffer(&mut self, bytes: u64) -> Result<Buffer> {
        // SAFETY: a live handle.
        let pointer = unsafe { ffi::sd_buffer(self.handle(), bytes) };
        if pointer.is_null() {
            return Err(straydog_gpu::last_error().to_string());
        }
        crate::gpu::vram_tag_caller(self.handle(), pointer, std::panic::Location::caller());
        Ok(Buffer { pointer, bytes })
    }

    /// A device buffer whose contents are undefined until written.
    #[track_caller]
    pub fn buffer_unset(&mut self, bytes: u64) -> Result<Buffer> {
        // SAFETY: a live handle.
        let pointer = unsafe { ffi::sd_allocate(self.handle(), bytes) };
        if pointer.is_null() {
            return Err(straydog_gpu::last_error().to_string());
        }
        crate::gpu::vram_tag_caller(self.handle(), pointer, std::panic::Location::caller());
        Ok(Buffer { pointer, bytes })
    }

    /// Zeroed mapped page-locked host memory (`sd_host_state`), registered in this device's
    /// allocations and freed when the backend drops.
    pub fn host_buffer(&mut self, bytes: u64) -> Result<Buffer> {
        // SAFETY: a live handle; the library returns null on error and sets last_error.
        let pointer = unsafe { ffi::sd_host_state(self.handle(), bytes) };
        if pointer.is_null() {
            return Err(straydog_gpu::last_error().to_string());
        }
        self.count_host(bytes);
        Ok(Buffer { pointer, bytes })
    }

    /// A device copy of `data` (weights).
    #[track_caller]
    pub fn upload_bytes(&mut self, data: &[u8]) -> Result<Buffer> {
        // SAFETY: a live handle; `data` outlives the call, which copies it.
        let pointer = unsafe { ffi::sd_upload(self.handle(), data.as_ptr().cast(), data.len() as u64) };
        if pointer.is_null() {
            return Err(straydog_gpu::last_error().to_string());
        }
        crate::gpu::vram_tag_caller(self.handle(), pointer, std::panic::Location::caller());
        Ok(Buffer { pointer, bytes: data.len() as u64 })
    }

    /// DSpark noncausal attention: all queries `[slots,heads,512]` (a device's heads, at most 64)
    /// see the same history `[anchor-history,anchor)` from the `[128,512]` ring and every block KV
    /// row `[slots,512]`. Queries and keys already have RoPE applied. Sinks `[heads]` enter only the
    /// denominator. Slots 1..5, history <=128 and <=anchor. With `anchor_at` the anchor position is
    /// read from that device i32 instead (a recorded graph's changes as it replays; `anchor` still
    /// bounds the history when the op is queued). All ranges are disjoint; the first invocation can
    /// be captured in a graph.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_attention(&mut self, q: P, ring: &Buffer, block: P, sinks: &Buffer, heads: u64, slots: u64,
                            anchor: u32, anchor_at: Option<P>, history: u64, out: M) -> Result<()> {
        // SAFETY: live handle; native code checks shapes and every device allocation range.
        check(unsafe { ffi::sd_op_dspark_attention(self.handle(), q.cast(), ring.pointer.cast(), block.cast(),
            sinks.pointer.cast(), heads, slots, anchor, anchor_at.map_or(std::ptr::null(), |at| at.cast()), history, out.cast()) })
    }

    /// Tests: `rows` x `cols` of `weights` (format `kind`) expanded to FP16 into `output`, as a GEMM takes them or (`generic`) through the
    /// generic expansion; waited for.
    pub fn test_expand(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, output: &Buffer, generic: bool) -> Result<()> {
        // SAFETY: a live handle; the buffers are this device's, `output` sized by the caller (the expansion is checked by its test).
        check(unsafe { ffi::sd_test_expand(self.handle(), weights.pointer.cast(), kind as i32, rows, cols, output.pointer, i32::from(generic)) })
    }

    /// Tests: in-place Marlin-K16 16-row SoA repack of an uploaded K-quant matrix (`kind` in 12/13/14).
    /// Returns `Ok(true)` if repacked (or already repacked), `Ok(false)` if ineligible/skipped.
    pub fn test_repack_kquant_k16(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64) -> Result<bool> {
        // SAFETY: live handle; native code validates allocation, uploaded map, and dimensions.
        let rc = unsafe { ffi::sd_test_repack_kquant_k16(self.handle(), weights.pointer.cast(), kind as i32, rows, cols) };
        if rc < 0 {
            check(rc)?;
        }
        Ok(rc > 0)
    }

    /// Tests: verify all MoE layout==3 host-side fail-closed guards and decode `k16_weights` via
    /// `expert_soa_weight(layout=3)` into `out_soa_f16` (plus CUDA `moe_store16<0, true>` into optional `out_store16_f16`).
    pub fn test_kquant_k16_moe_guards(
        &mut self,
        k16_weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        out_soa_f16: &Buffer,
        out_store16_f16: Option<&Buffer>,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_test_kquant_k16_moe_guards(
                self.handle(),
                k16_weights.pointer.cast(),
                kind as i32,
                rows,
                cols,
                out_soa_f16.pointer,
                out_store16_f16.map_or(std::ptr::null_mut(), |b| b.pointer),
            )
        })
    }

    /// Tests: the decode selection of `steps` rows of `pool` block scores (row t at position base + t) by the one-workgroup kernel and
    /// by the two launches (HIP): each one's indices and counts.
    pub fn test_qsa_select(&mut self, scores: &[f32], pool: u64, steps: u64, base: u64) -> Result<(Vec<f32>, Vec<f32>)> {
        let count = steps as usize * 2052 + steps as usize;
        let (mut reference, mut two_pass) = (vec![0f32; count], vec![0f32; count]);
        // SAFETY: `scores` holds steps x pool floats, the outputs `count` each; the native side checks the sizes it is given.
        check(unsafe { ffi::sd_test_qsa_select(self.handle(), scores.as_ptr(), pool, steps, base, reference.as_mut_ptr(), two_pass.as_mut_ptr()) })?;
        Ok((reference, two_pass))
    }

    /// Tests: `rows` x `cols` of `weights` (Q8_0, Q4_K, Q5_K or Q6_K) expanded to FP16 into `output` as a prompt batch's expert GEMMs decode
    /// them (CUDA); waited for.
    pub fn test_expert_expand(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, output: &Buffer) -> Result<()> {
        // SAFETY: a live handle; the buffers are this device's, `output` sized by the caller (the expansion is checked by its test).
        check(unsafe { ffi::sd_test_expert_expand(self.handle(), weights.pointer.cast(), kind as i32, rows, cols, output.pointer) })
    }

    pub fn release_buffer(&mut self, buffer: Buffer) -> Result<()> {
        // SAFETY: a live handle; the library refuses pointers it did not allocate.
        check(unsafe { ffi::sd_release(self.handle(), buffer.pointer) })
    }

    pub fn write_buffer<T: Copy>(&mut self, buffer: &Buffer, offset_bytes: u64, values: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values) as u64;
        // SAFETY: a live handle; the library checks the range lies in its allocation.
        check(unsafe { ffi::sd_buffer_write(self.handle(), buffer.pointer, offset_bytes, values.as_ptr().cast(), bytes) })
    }

    /// Wait for the stream, then copy `out.len()` values from the buffer, `offset` values in.
    pub fn read_buffer<T: Copy>(&mut self, buffer: &Buffer, offset: usize, out: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(out) as u64;
        let at = (offset * std::mem::size_of::<T>()) as u64;
        // SAFETY: a live handle; the library checks the range; `out` holds `bytes`.
        check(unsafe { ffi::sd_buffer_read(self.handle(), buffer.pointer, at, out.as_mut_ptr().cast(), bytes) })
    }

    /// Inject target features `[rows,15360]` through Q8 encoder / RMS and three Q8 KV / RMS /
    /// tail-64 RoPE stages into their `[128,512]` rings. Original positions select ring rows;
    /// the last input wins on collisions. Frequencies are 32 F32 values for theta 10000.
    /// Returns encoder-normalized `[rows,5120]` features in `encoded`. All ranges are disjoint.
    /// Scratch: `4096*rows` bytes, plus at least `align256(30720*rows)+61440` when rows > 4.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_inject(&mut self, features: P, positions: &Buffer, rows: u64, fc: &Buffer,
                         encoder_norm: &Buffer, stages: &[DsparkInjectStage<'_>; 3], frequencies: &Buffer,
                         encoded: M, scratch: &Buffer) -> Result<()> {
        let stages = stages.each_ref().map(|s| ffi::sd_dspark_inject_stage {
            kv: s.kv.pointer.cast_const(), norm: s.norm.pointer.cast(), ring: s.ring.pointer.cast(),
        });
        // SAFETY: live handle and three host descriptors; native code checks every device range.
        check(unsafe { ffi::sd_op_dspark_inject(self.handle(), features.cast(), positions.pointer.cast(), rows,
            fc.pointer.cast_const(), encoder_norm.pointer.cast(), stages.as_ptr(), frequencies.pointer.cast(),
            encoded.cast(), scratch.pointer.cast(), scratch.bytes) })
    }

    /// Start reading `bytes` of the buffer, `offset_bytes` in, behind the work queued so far; the
    /// work queued after it keeps running until [`Backend::read_finish`].
    pub fn read_start(&mut self, buffer: &Buffer, offset_bytes: u64, bytes: u64) -> Result<()> {
        // SAFETY: a live handle; the library checks the range.
        check(unsafe { ffi::sd_buffer_read_start(self.handle(), buffer.pointer, offset_bytes, bytes) })
    }

    /// Wait for the started read and copy its values out (`out` must take exactly its bytes).
    pub fn read_finish<T: Copy>(&mut self, out: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(out) as u64;
        // SAFETY: a live handle; `out` holds `bytes`, which the library checks against the read.
        check(unsafe { ffi::sd_buffer_read_finish(self.handle(), out.as_mut_ptr().cast(), bytes) })
    }

    /// Copy `bytes` from `source` to `target` on this device, queued behind its work.
    pub fn copy(&mut self, source: P, target: M, bytes: u64) -> Result<()> {
        // SAFETY: a live handle; the library checks both ranges against its allocations.
        check(unsafe { ffi::sd_buffer_copy_peer(self.handle(), target.cast(), self.handle(), source.cast(), bytes) })
    }

    /// Copy `bytes` from `source` (this device's) into `target` on `to`, after the work queued here;
    /// `to`'s later work waits for the bytes.
    pub fn copy_to(&mut self, source: P, to: &mut Backend, target: M, bytes: u64) -> Result<()> {
        // SAFETY: two live handles; the library checks both ranges against their devices' allocations.
        check(unsafe { ffi::sd_buffer_copy_peer(to.handle(), target.cast(), self.handle(), source.cast(), bytes) })
    }

    /// `output[t][r] = W[first + r] . input[t]` over `steps` inputs of `cols` values; strides in
    /// values between consecutive inputs and outputs (0: packed).
    #[allow(clippy::too_many_arguments)]
    pub fn linear(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, first: u64, input: P, input_stride: u64,
                  steps: u64, output: M, output_stride: u64, scratch: &Buffer) -> Result<()> {
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linear(self.handle(), weights.pointer, kind as i32, rows, cols, first, input.cast(), input_stride, steps,
                              output.cast(), output_stride, scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// One linear with an explicit GEMM policy: FP16 inputs/weights with F32 sums/output when
    /// half is true, otherwise F32. Up to four inputs use unchanged GEMV. Device defaults stay fixed.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, first: u64, input: P, input_stride: u64,
                       steps: u64, output: M, output_stride: u64, scratch: &Buffer, half: bool) -> Result<()> {
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linear_gemm(self.handle(), weights.pointer, kind as i32, rows, cols, first, input.cast(), input_stride, steps,
                                   output.cast(), output_stride, scratch.pointer.cast(), scratch.bytes, i32::from(half))
        })
    }

    /// DSpark's Markov chain, greedy (or drawn: see `sample_at`). Inputs/outputs/scratch must be disjoint; scratch holds
    /// `slots * 4 * (width+rank)` bytes (each slot's features, 16-byte aligned) and 512 more. Only the first
    /// `count` tokens/confidences are used. Reference defaults are `threshold=0.0`, `minimum=0`
    /// (llama.cpp be83657 common.h:330-333). No host readback: the first invocation may be captured
    /// in a graph. With `anchor_at` the anchor token is read from that device i32 instead (`anchor`
    /// still checked when queued). With `tail` = (logits, first), the body's columns from `first` on
    /// are those, `[slots, vocabulary - first]`, not in `body` (which then holds the columns below
    /// `first`, `[slots, vocabulary]`). With `sample_at` (four device u32: an inverse temperature's float bits, 0 for
    /// greedy, and a 64-bit seed, low word first) each token is a draw from the softmax of its corrected logits at
    /// that temperature, the chain following the drawn tokens; read when the op runs, so a graph follows it. With
    /// `probabilities` (a float a slot; needs `sample_at`) each drawn token's probability under the softmax it was drawn from
    /// is stored there (0 where it is not valid).
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_head(&mut self, body: P, tail: Option<(P, u64)>, hidden: P, (w1, w1_q8): (&Buffer, bool), (w2, w2_q8): (&Buffer, bool), conf: &Buffer,
                       slots: u64, vocabulary: u64, rank: u64, width: u64, anchor: u32, anchor_at: Option<P>, sample_at: Option<P>,
                       threshold: f32, minimum: u64, logits: M, tokens: M, confidences: M,
                       count: M, probabilities: Option<M>, scratch: &Buffer) -> Result<()> {
        let (tail, first) = tail.map_or((std::ptr::null(), 0), |(tail, first)| (tail, first));
        // SAFETY: a live handle; the native op checks shapes and all device allocation ranges.
        check(unsafe {
            ffi::sd_op_dspark_head(self.handle(), body.cast(), tail.cast(), first, hidden.cast(),
                // (W1's and W2's addresses with bit 0 set where they are Q8_0, as the hyper-connection weights mark BF16)
                (w1.pointer as usize | usize::from(w1_q8)) as *const c_void,
                (w2.pointer as usize | usize::from(w2_q8)) as *const c_void, conf.pointer.cast(), slots, vocabulary, rank, width, anchor, anchor_at.map_or(std::ptr::null(), |at| at.cast()),
                sample_at.map_or(std::ptr::null(), |at| at.cast()), threshold, minimum, logits.cast(), tokens.cast(), confidences.cast(), count.cast(),
                probabilities.map_or(std::ptr::null_mut(), |at| at.cast()), scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// Record the ops queued from here to [`Backend::graph_end`] into a graph instead of running
    /// them (only ops with no host data: see the C header).
    pub fn graph_begin(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_graph_begin(self.handle()) })
    }

    /// Stop recording: with `keep`, store the graph under `key` (replacing any), else drop it.
    pub fn graph_end(&mut self, key: u64, keep: bool) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_graph_end(self.handle(), key, i32::from(keep)) })
    }

    /// Queue the graph stored under `key` on every one of `gpus` at once using persistent worker
    /// threads (zero per-launch OS thread spawns): a launch takes host time for every op it holds,
    /// so devices that wait on each other start together. False when one has none.
    pub fn graph_run_all(gpus: &mut [&mut Backend], key: u64) -> Result<bool> {
        let run = |handle: usize| -> Result<bool> {
            // SAFETY: a live handle; caller holds every Backend mutably for the duration of this call.
            let state = unsafe { ffi::sd_graph_run(handle as *mut c_void, key) };
            check(state.min(0))?;
            Ok(state == 0)
        };
        let Some((first, rest)) = gpus.split_first() else { return Ok(true) };
        let first_handle = first.handle() as usize;
        if rest.is_empty() {
            return run(first_handle);
        }
        use std::sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc, Condvar, Mutex, OnceLock,
        };
        struct WorkerSlot {
            req_gen: AtomicU64,
            done_gen: AtomicU64,
            sleeping: AtomicBool,
            dead: AtomicBool,
            task: Mutex<(usize, u64)>,
            result: Mutex<Result<bool>>,
            wake: Condvar,
        }
        struct DeathGuard {
            slot: Arc<WorkerSlot>,
        }
        impl Drop for DeathGuard {
            fn drop(&mut self) {
                self.slot.dead.store(true, Ordering::Release);
            }
        }
        struct GraphWorker {
            slot: Arc<WorkerSlot>,
            gen: u64,
        }
        impl GraphWorker {
            fn spawn() -> Result<Self> {
                let slot = Arc::new(WorkerSlot {
                    req_gen: AtomicU64::new(0),
                    done_gen: AtomicU64::new(0),
                    sleeping: AtomicBool::new(false),
                    dead: AtomicBool::new(false),
                    task: Mutex::new((0, 0)),
                    result: Mutex::new(Ok(false)),
                    wake: Condvar::new(),
                });
                let worker_slot = Arc::clone(&slot);
                std::thread::Builder::new()
                    .name("straydog-graph-run".into())
                    .spawn(move || {
                        let _guard = DeathGuard { slot: Arc::clone(&worker_slot) };
                        let mut seen = 0u64;
                        loop {
                            let mut cur = worker_slot.req_gen.load(Ordering::Acquire);
                            if cur == seen {
                                // Keep the worker hot across consecutive decode passes (4..15 ms apart) to avoid
                                // 60-170 us OS futex wakeup skew between peer GPUs, then sleep at 0% CPU when idle.
                                let spin_start = std::time::Instant::now();
                                'spin: loop {
                                    for _ in 0..1024 {
                                        std::hint::spin_loop();
                                        cur = worker_slot.req_gen.load(Ordering::Acquire);
                                        if cur != seen {
                                            break 'spin;
                                        }
                                    }
                                    if spin_start.elapsed() >= std::time::Duration::from_millis(15) {
                                        break;
                                    }
                                }
                            }
                            if cur == seen {
                                let mut guard = worker_slot.task.lock().unwrap_or_else(|e| e.into_inner());
                                worker_slot.sleeping.store(true, Ordering::Release);
                                while worker_slot.req_gen.load(Ordering::Acquire) == seen {
                                    guard = worker_slot.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                                }
                                worker_slot.sleeping.store(false, Ordering::Release);
                                cur = worker_slot.req_gen.load(Ordering::Acquire);
                            }
                            seen = cur;
                            let (handle, k) = *worker_slot.task.lock().unwrap_or_else(|e| e.into_inner());
                            // SAFETY: live device handle owned exclusively by graph_run_all until done_gen is observed.
                            let state = unsafe { ffi::sd_graph_run(handle as *mut c_void, k) };
                            let outcome = check(state.min(0)).map(|()| state == 0);
                            *worker_slot.result.lock().unwrap_or_else(|e| e.into_inner()) = outcome;
                            worker_slot.done_gen.store(seen, Ordering::Release);
                        }
                    })
                    .map_err(|error| format!("graph worker spawn failed: {error}"))?;
                Ok(Self { slot, gen: 0 })
            }
            fn is_dead(&self) -> bool {
                self.slot.dead.load(Ordering::Acquire)
            }
            fn dispatch(&mut self, handle: usize, key: u64) {
                self.gen += 1;
                {
                    let mut guard = self.slot.task.lock().unwrap_or_else(|e| e.into_inner());
                    *guard = (handle, key);
                    self.slot.req_gen.store(self.gen, Ordering::Release);
                    if self.slot.sleeping.load(Ordering::Acquire) {
                        self.slot.wake.notify_one();
                    }
                }
            }
            fn wait(&self) -> Result<bool> {
                let mut spins = 0u32;
                while self.slot.done_gen.load(Ordering::Acquire) != self.gen {
                    if self.slot.dead.load(Ordering::Acquire) {
                        return Err("a graph launch panicked".into());
                    }
                    if spins < 4096 {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                self.slot.result.lock().unwrap_or_else(|e| e.into_inner()).clone()
            }
        }
        static POOL: OnceLock<Mutex<Vec<GraphWorker>>> = OnceLock::new();
        let pool_lock = POOL.get_or_init(|| Mutex::new(Vec::new()));
        let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        pool.retain(|worker| !worker.is_dead());
        while pool.len() < rest.len() {
            pool.push(GraphWorker::spawn()?);
        }
        for (worker, gpu) in pool.iter_mut().zip(rest.iter()) {
            worker.dispatch(gpu.handle() as usize, key);
        }
        let mut all = run(first_handle);
        for worker in pool.iter().take(rest.len()) {
            let ran = worker.wait();
            all = match (all, ran) {
                (Ok(a), Ok(b)) => Ok(a && b),
                (Err(error), _) | (_, Err(error)) => Err(error),
            };
        }
        pool.retain(|worker| !worker.is_dead());
        all
    }

    /// Queue the graph stored under `key`; false when there is none.
    pub fn graph_run(&mut self, key: u64) -> Result<bool> {
        // SAFETY: a live handle.
        let state = unsafe { ffi::sd_graph_run(self.handle(), key) };
        check(state.min(0))?;
        Ok(state == 0)
    }

    /// Several linear ops, in one launch where the GEMV takes them all (see the C header).
    pub fn linears(&mut self, items: &[Linear], steps: u64, input_stride: u64, output_stride: u64, scratch: &Buffer) -> Result<()> {
        let items: Vec<ffi::sd_linear> = items.iter().map(|item| ffi::sd_linear {
            weights: item.weights.pointer.cast_const(), kind: item.kind as i32, rows: item.rows, cols: item.cols,
            first_row: item.first_row, input: item.input.cast(), output: item.output.cast(),
        }).collect();
        // SAFETY: a live handle; the library checks every item's ranges against its allocations.
        check(unsafe {
            ffi::sd_op_linears(self.handle(), items.as_ptr(), items.len() as u64, steps, input_stride, output_stride,
                               scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// One vector: `normed` = the RMS norm of `x` (`weight`, `eps`, `width` values), and the
    /// linears over it (every item's input `normed`), in one launch when they share a kind the
    /// GEMV takes; the results are those of [`rms_norm`](Self::rms_norm) then [`linears`](Self::linears).
    pub fn norm_linears(&mut self, x: P, weight: &Buffer, width: u64, eps: f32, normed: M, items: &[Linear]) -> Result<()> {
        let items: Vec<ffi::sd_linear> = items.iter().map(|item| ffi::sd_linear {
            weights: item.weights.pointer.cast_const(), kind: item.kind as i32, rows: item.rows, cols: item.cols,
            first_row: item.first_row, input: item.input.cast(), output: item.output.cast(),
        }).collect();
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_norm_linears(self.handle(), x.cast(), weight.pointer.cast(), width, eps, normed.cast(), items.as_ptr(),
                                    items.len() as u64)
        })
    }

    /// [`norm_linears`](Self::norm_linears), and `side`'s row normed and rotated as
    /// [`norm_rope`](Self::norm_rope) makes it, in the same launch where it can (a block of its own):
    /// the results of the separate ops.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_linears_rope(&mut self, x: P, weight: &Buffer, width: u64, eps: f32, normed: M, items: &[Linear], side: &NormRope)
                             -> Result<()> {
        let items: Vec<ffi::sd_linear> = items.iter().map(|item| ffi::sd_linear {
            weights: item.weights.pointer.cast_const(), kind: item.kind as i32, rows: item.rows, cols: item.cols,
            first_row: item.first_row, input: item.input.cast(), output: item.output.cast(),
        }).collect();
        let (rope_dims, positions, frequencies) =
            side.rope.map_or((0, std::ptr::null(), std::ptr::null()), |(dims, p, f)| (dims, p.pointer.cast_const().cast(), f.pointer.cast_const().cast()));
        let side = ffi::sd_norm_rope {
            input: side.input.cast(), weight: side.weight.pointer.cast_const().cast(), width: side.width, eps: side.eps, rope_dims,
            positions, frequencies, out_rows: side.out_rows.map_or(std::ptr::null(), |rows| rows.cast()), out: side.out.cast(),
            out_count: side.out_count,
        };
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_norm_linears_rope(self.handle(), x.cast(), weight.pointer.cast(), width, eps, normed.cast(), items.as_ptr(),
                                         items.len() as u64, &side)
        })
    }

    /// One vector through `items` (every one reading the same input), then the RMS norm of `x` (one of
    /// their outputs) into `normed` and `side` as [`norm_rope`](Self::norm_rope) makes it: the results
    /// of the three ops, in one launch where the GEMV takes it (its last block forms the norm and the
    /// side row).
    #[allow(clippy::too_many_arguments)]
    pub fn linears_norm_rope(&mut self, items: &[Linear], x: P, weight: &Buffer, width: u64, eps: f32, normed: M, side: &NormRope)
                             -> Result<()> {
        let items: Vec<ffi::sd_linear> = items.iter().map(|item| ffi::sd_linear {
            weights: item.weights.pointer.cast_const(), kind: item.kind as i32, rows: item.rows, cols: item.cols,
            first_row: item.first_row, input: item.input.cast(), output: item.output.cast(),
        }).collect();
        let (rope_dims, positions, frequencies) =
            side.rope.map_or((0, std::ptr::null(), std::ptr::null()), |(dims, p, f)| (dims, p.pointer.cast_const().cast(), f.pointer.cast_const().cast()));
        let side = ffi::sd_norm_rope {
            input: side.input.cast(), weight: side.weight.pointer.cast_const().cast(), width: side.width, eps: side.eps, rope_dims,
            positions, frequencies, out_rows: side.out_rows.map_or(std::ptr::null(), |rows| rows.cast()), out: side.out.cast(),
            out_count: side.out_count,
        };
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linears_norm_rope(self.handle(), items.as_ptr(), items.len() as u64, x.cast(), weight.pointer.cast(), width, eps,
                                         normed.cast(), &side)
        })
    }

    /// [`linears_norm_rope`](Self::linears_norm_rope) of 2 to 4 rows (a verify pass's) in one launch: the items' input rows
    /// `input_stride` floats apart; their output rows, `x`'s, `normed`'s and `side.input`'s `stride` apart; `side`'s positions and
    /// output rows one a row. Each row's results are those of the row alone.
    #[allow(clippy::too_many_arguments)]
    pub fn linears_norm_rope_rows(&mut self, items: &[Linear], rows: u64, input_stride: u64, stride: u64, x: P, weight: &Buffer, width: u64,
                                  eps: f32, normed: M, side: &NormRope) -> Result<()> {
        let items: Vec<ffi::sd_linear> = items.iter().map(|item| ffi::sd_linear {
            weights: item.weights.pointer.cast_const(), kind: item.kind as i32, rows: item.rows, cols: item.cols,
            first_row: item.first_row, input: item.input.cast(), output: item.output.cast(),
        }).collect();
        let (rope_dims, positions, frequencies) =
            side.rope.map_or((0, std::ptr::null(), std::ptr::null()), |(dims, p, f)| (dims, p.pointer.cast_const().cast(), f.pointer.cast_const().cast()));
        let side = ffi::sd_norm_rope {
            input: side.input.cast(), weight: side.weight.pointer.cast_const().cast(), width: side.width, eps: side.eps, rope_dims,
            positions, frequencies, out_rows: side.out_rows.map_or(std::ptr::null(), |rows| rows.cast()), out: side.out.cast(),
            out_count: side.out_count,
        };
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linears_norm_rope_rows(self.handle(), items.as_ptr(), items.len() as u64, rows, input_stride, stride, x.cast(),
                                              weight.pointer.cast(), width, eps, normed.cast(), &side)
        })
    }

    /// One vector: `out` = W . SwiGLU(gate, up) (`cols` values each; `hidden` takes the SwiGLU
    /// when it is formed apart), each row times sigmoid(`*scale`) when given: the results of
    /// [`swiglu`](Self::swiglu), [`linear`](Self::linear) and [`scale_rows`](Self::scale_rows).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_linear(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, gate: P, up: P, scale: Option<P>, hidden: M,
                         out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_swiglu_linear(self.handle(), weights.pointer.cast_const(), kind as i32, rows, cols, gate.cast(), up.cast(),
                                     scale.map_or(std::ptr::null(), |scale| scale.cast()), hidden.cast(), out.cast())
        })
    }

    /// [`swiglu_linear`](Self::swiglu_linear), and meanwhile [`route`](Self::route) of one row of
    /// 256 router `logits` (softmax gating, normalized, no bias, scale 1) into `ids` and
    /// `route_weights`; the same results, in one launch where the GEMV takes it.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_linear_route(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, gate: P, up: P, scale: Option<P>,
                               hidden: M, out: M, logits: P, k: u64, ids: M, route_weights: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_swiglu_linear_route(self.handle(), weights.pointer.cast_const(), kind as i32, rows, cols, gate.cast(), up.cast(),
                                           scale.map_or(std::ptr::null(), |scale| scale.cast()), hidden.cast(), out.cast(), logits.cast(),
                                           k, ids.cast(), route_weights.cast())
        })
    }

    pub fn rms_norm(&mut self, input: P, weight: &Buffer, rows: u64, width: u64, eps: f32, output: M)
                    -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_rms_norm(self.handle(), input.cast(), weight.pointer.cast(), rows, width, eps, output.cast()) })
    }

    /// rms_norm, then the last `rope` = (dims, positions, frequencies) values rotated as [`Backend::rope`]
    /// rotates them, each row stored at row `out_rows[row]` of `out` (or in order).
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope(&mut self, input: P, weight: &Buffer, rows: u64, width: u64, eps: f32, rope: Option<(u64, &Buffer, &Buffer)>,
                     out_rows: Option<P>, out: M, out_count: u64) -> Result<()> {
        let (dims, positions, frequencies) =
            rope.map_or((0, std::ptr::null_mut(), std::ptr::null_mut()), |(dims, p, f)| (dims, p.pointer, f.pointer));
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_norm_rope(self.handle(), input.cast(), weight.pointer.cast(), rows, width, eps, dims, positions.cast(),
                                 frequencies.cast(), out_rows.map_or(std::ptr::null(), |r| r.cast()), out.cast(), out_count)
        })
    }

    /// Rotate the last `rope_dims` values of each of a row's `vectors` (rows of `vectors * width`).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: M, rows: u64, vectors: u64, width: u64, rope_dims: u64, positions: &Buffer,
                frequencies: &Buffer, inverse: bool) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_rope(self.handle(), x.cast(), rows, vectors, width, rope_dims, positions.pointer.cast(),
                            frequencies.pointer.cast(), i32::from(inverse))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_coefficients(&mut self, mixes: P, stream: P, rows: u64, hc: u64, width: u64, base: P, scale: P,
                           iterations: u64, eps: f32, norm_eps: f32, pre: M, post: M, comb: M) -> Result<()> {
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_hc_coefficients(self.handle(), mixes.cast(), stream.cast(), rows, hc, width, base.cast(), scale.cast(),
                                       iterations, eps, norm_eps, pre.cast(), post.cast(), comb.cast())
        })
    }

    /// DSpark's target feature of a layer: each row's `hc` copies of `stream` summed in order,
    /// ((x0 + x1) + x2) + x3, over hc; rows from `skip` on, row r into `out` + (r - skip) * `stride` + `offset` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mean(&mut self, stream: P, rows: u64, hc: u64, width: u64, skip: u64, out: M, stride: u64, offset: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_hc_mean(self.handle(), stream.cast(), rows, hc, width, skip, out.cast(), stride, offset) })
    }

    pub fn hc_collapse(&mut self, stream: P, pre: P, rows: u64, hc: u64, width: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_hc_collapse(self.handle(), stream.cast(), pre.cast(), rows, hc, width, out.cast()) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_expand(&mut self, x: P, residual: P, post: P, comb: P, rows: u64, hc: u64, width: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_hc_expand(self.handle(), x.cast(), residual.cast(), post.cast(), comb.cast(), rows, hc, width, out.cast())
        })
    }

    /// A sublayer boundary in one launch: `expand` = (x, residual, post, comb) expanded into `stream`
    /// (else `stream` is read); `coefficients` = (fn, base, scale, pre, post, comb) from it; and
    /// `out` = rms_norm(stream collapsed by `collapse`) * `norm_weight`. With `linked` (a part link's
    /// channel, [`link_parts`](Self::link_parts)), x is this device's part of the sublayer's output
    /// and the other device's is added as it is read: the same results as their sum expanded.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_step(&mut self, expand: Option<(P, P, P, P)>, stream: M, coefficients: Option<(P, P, P, M, M, M)>, iterations: u64,
                   eps: f32, norm_eps: f32, collapse: P, norm_weight: P, rows: u64, hc: u64, width: u64, workspace: &Buffer,
                   out: M, linked: Option<u32>) -> Result<()> {
        let null = std::ptr::null::<c_void>();
        let (x, residual, post_in, comb_in) = expand.unwrap_or((null, null, null, null));
        let mut_null = std::ptr::null_mut::<c_void>();
        let (fn_, base, scale, pre, post, comb) = coefficients.unwrap_or((null, null, null, mut_null, mut_null, mut_null));
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            match linked {
                Some(channel) => ffi::sd_op_hc_step_linked(self.handle(), channel as i32, x.cast(), residual.cast(), post_in.cast(),
                                                           comb_in.cast(), stream.cast(), fn_.cast(), base.cast(), scale.cast(), iterations,
                                                           eps, norm_eps, collapse.cast(), norm_weight.cast(), rows, hc, width,
                                                           workspace.pointer.cast(), workspace.bytes, pre.cast(), post.cast(), comb.cast(),
                                                           out.cast()),
                None => ffi::sd_op_hc_step(self.handle(), x.cast(), residual.cast(), post_in.cast(), comb_in.cast(), stream.cast(),
                                           fn_.cast(), base.cast(), scale.cast(), iterations, eps, norm_eps, collapse.cast(),
                                           norm_weight.cast(), rows, hc, width, workspace.pointer.cast(), workspace.bytes, pre.cast(),
                                           post.cast(), comb.cast(), out.cast()),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate(&mut self, stream: M, kv: P, weight: P, rows: u64, hc: u64, width: u64, eps: f32) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_engram_gate(self.handle(), stream.cast(), kv.cast(), weight.cast(), rows, hc, width, eps) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(&mut self, logits: P, bias: Option<P>, rows: u64, experts: u64, k: u64, gating: i32, normalize: bool,
                 scale: f32, ids: M, weights: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_route(self.handle(), logits.cast(), bias.map_or(std::ptr::null(), |b| b.cast()), rows, experts, k,
                             gating, i32::from(normalize), scale, ids.cast(), weights.cast())
        })
    }

    /// [`Backend::linear`] of a router (`experts` rows, `steps` contiguous rows of input and logits)
    /// then [`Backend::route`] over its logits, in one launch where the router is F32 or F16 (the
    /// same results as the two).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_route(&mut self, weights: &Buffer, kind: u32, experts: u64, cols: u64, input: P, steps: u64, logits: M,
                        bias: Option<P>, k: u64, gating: i32, normalize: bool, scale: f32, ids: M, route_weights: M,
                        scratch: &Buffer) -> Result<()> {
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linear_route(self.handle(), weights.pointer.cast_const(), kind as i32, experts, cols, input.cast(), steps,
                                    logits.cast(), bias.map_or(std::ptr::null(), |b| b.cast()), k, gating, i32::from(normalize),
                                    scale, ids.cast(), route_weights.cast(), scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// [`Backend::linear_route`] in its one launch (an F32 or F16 router of 1-4 rows), the routes also
    /// going straight to this device's route mailbox in page-locked host memory, its flag raised once
    /// every row's are there: [`Backend::route_mailbox_wait`] takes them without a readback.
    /// [`Backend::route_mailbox_clear`] comes before it.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_route_published(&mut self, weights: &Buffer, kind: u32, experts: u64, cols: u64, input: P, steps: u64, logits: M,
                                  bias: Option<P>, k: u64, gating: i32, normalize: bool, scale: f32, ids: M, route_weights: M,
                                  scratch: &Buffer) -> Result<()> {
        // SAFETY: as linear_route.
        check(unsafe {
            ffi::sd_op_linear_route_published(self.handle(), weights.pointer.cast_const(), kind as i32, experts, cols, input.cast(),
                                              steps, logits.cast(), bias.map_or(std::ptr::null(), |b| b.cast()), k, gating,
                                              i32::from(normalize), scale, ids.cast(), route_weights.cast(), scratch.pointer.cast(),
                                              scratch.bytes)
        })
    }

    /// Lower the route mailbox's flag (and make the mailbox), before a published route is queued and
    /// outside any graph being recorded.
    pub fn route_mailbox_clear(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_route_mailbox_clear(self.handle()) })
    }

    /// Wait on the host for the published routes and take `out.len()` of them (an error after 60 s,
    /// or when the stream failed).
    pub fn route_mailbox_wait(&mut self, out: &mut [i32]) -> Result<()> {
        // SAFETY: a live handle; `out` holds its count.
        check(unsafe { ffi::sd_route_mailbox_wait(self.handle(), out.as_mut_ptr(), out.len() as u64) })
    }

    /// Zero `buffer` on the compute stream.
    pub fn zero(&mut self, buffer: &Buffer) -> Result<()> {
        // SAFETY: a live handle; the library checks the range lies in its allocations.
        check(unsafe { ffi::sd_op_zero(self.handle(), buffer.pointer, buffer.bytes) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(&mut self, gate: P, up: P, rows: u64, width: u64, clamp: f32, row_weights: Option<P>, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_swiglu(self.handle(), gate.cast(), up.cast(), rows, width, clamp,
                              row_weights.map_or(std::ptr::null(), |w| w.cast()), out.cast())
        })
    }

    pub fn gather(&mut self, x: P, x_rows: u64, rows: P, count: u64, width: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_gather(self.handle(), x.cast(), x_rows, rows.cast(), count, width, out.cast()) })
    }

    pub fn scatter(&mut self, x: P, rows: P, count: u64, width: u64, out: M, out_rows: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_scatter(self.handle(), x.cast(), rows.cast(), count, width, out.cast(), out_rows) })
    }

    pub fn scatter_add(&mut self, x: P, rows: P, count: u64, width: u64, out: M, out_rows: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_scatter_add(self.handle(), x.cast(), rows.cast(), count, width, out.cast(), out_rows) })
    }

    /// `out[r] += x[t]` for each route `t` of row `r` of `rows` in turn: `table[offsets[r]..offsets[r + 1]]`
    /// (`offsets` inside `table`, of `table_values` values; each route below `x_rows`), `cols` values of rows
    /// `stride` apart: [`Backend::scatter_add`] of each expert's routes in turn, a row read and written once.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_rows(&mut self, x: P, x_rows: u64, offsets: P, table: P, table_values: u64, rows: u64, cols: u64, stride: u64,
                        out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_scatter_rows(self.handle(), x.cast(), x_rows, offsets.cast(), table.cast(), table_values, rows, cols, stride, out.cast())
        })
    }

    /// Whether a wave of experts of these kinds and shares takes the grouped WMMA kernels here
    /// (RDNA4, whole tiles and units): see [`SlotWave`].
    pub fn slot_moe_supported(&self, kinds: [u32; 3], width: u64, ffn_share: u64, ffn: u64, hidden_share: u64) -> Result<bool> {
        let kinds = kinds.map(|kind| kind as c_int);
        // SAFETY: a live handle; kinds holds three values.
        let supported = unsafe { ffi::sd_slot_moe_supported(self.handle(), kinds.as_ptr(), width, ffn_share, ffn, hidden_share) };
        if supported < 0 {
            return check(supported).map(|()| false);
        }
        Ok(supported == 1)
    }

    /// A wave's gate and up over the routes' rows (`rows`: each grouped route's row of `input`,
    /// `steps` FP16 rows of the width): clamped SwiGLU times the routes' `weights` into `product`
    /// (FP16 grouped rows of the device's ffn share).
    #[allow(clippy::too_many_arguments)]
    pub fn slot_moe_gate_up(&mut self, wave: &SlotWave<'_>, rows: P, steps: u64, input: P, clamp: f32, weights: P, product: M) -> Result<()> {
        let kinds = wave.kinds.map(|kind| kind as c_int);
        // SAFETY: a live handle; the slices hold `experts` values each; the library checks the
        // buffers' ranges and the slots are the store's.
        check(unsafe {
            ffi::sd_op_slot_moe_gate_up(self.handle(), wave.bases.as_ptr(), wave.firsts.as_ptr(), wave.counts.as_ptr(),
                                        wave.bases.len() as u64, wave.gate_bytes, kinds.as_ptr(), wave.width, wave.ffn_share, wave.ffn,
                                        wave.hidden_share, rows.cast(), steps, input.cast(), clamp, weights.cast(), product.cast(),
                                        wave.tables.pointer, wave.tables.bytes)
        })
    }

    /// A wave's down over its FP16 grouped products (rows of the whole ffn) into `outputs` (F32
    /// grouped rows `out_stride` values apart, the device's hidden share).
    pub fn slot_moe_down(&mut self, wave: &SlotWave<'_>, product: P, outputs: M, out_stride: u64) -> Result<()> {
        let kinds = wave.kinds.map(|kind| kind as c_int);
        // SAFETY: as in slot_moe_gate_up.
        check(unsafe {
            ffi::sd_op_slot_moe_down(self.handle(), wave.bases.as_ptr(), wave.firsts.as_ptr(), wave.counts.as_ptr(),
                                     wave.bases.len() as u64, wave.gate_bytes, kinds.as_ptr(), wave.width, wave.ffn_share, wave.ffn,
                                     wave.hidden_share, product.cast(), outputs.cast(), out_stride, wave.tables.pointer, wave.tables.bytes)
        })
    }

    /// `values` (a multiple of four) of `input` rounded to FP16 into `output`.
    pub fn half_values(&mut self, input: P, values: u64, output: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_half_values(self.handle(), input.cast(), values, output.cast()) })
    }

    /// `steps` rows of `cols` values (`stride` apart) rounded to FP16 and packed into `output`, as
    /// [`Backend::linear_gemm`]'s FP16 product rounds its input.
    pub fn half_rows(&mut self, input: P, stride: u64, cols: u64, steps: u64, output: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_half_rows(self.handle(), input.cast(), stride, cols, steps, output.cast()) })
    }

    /// [`Backend::linear_gemm`]'s FP16 product of `steps` (more than a GEMV takes) input rows already
    /// rounded ([`Backend::half_rows`]), packed: the same sums.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_gemm_half(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, first: u64, input: P, steps: u64, output: M,
                            output_stride: u64, scratch: &Buffer) -> Result<()> {
        // SAFETY: a live handle; the library checks every range against its allocations.
        check(unsafe {
            ffi::sd_op_linear_gemm_half(self.handle(), weights.pointer, kind as i32, rows, cols, first, input.cast(), steps, output.cast(),
                                        output_stride, scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// `output` = each of `rows` rows of `input` (`width` values), `copies` times over, row after row.
    pub fn repeat_rows(&mut self, input: P, rows: u64, copies: u64, width: u64, output: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_repeat_rows(self.handle(), input.cast(), rows, copies, width, output.cast()) })
    }


    /// `x` (steps x channels) becomes SiLU of each channel's causal convolution with its `taps`
    /// (channels x kernel) over `history` (kernel - 1 rows, oldest first, left holding the last inputs).
    pub fn conv_silu(&mut self, x: M, history: M, taps: P, channels: u64, kernel: u64, steps: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_conv_silu(self.handle(), x.cast(), history.cast(), taps.cast(), channels, kernel, steps) })
    }

    /// The gated delta rule over `qkv` rows [q | k | v] into `out` (steps x v_heads x dim), `state`
    /// (v_heads x dim x dim, [key][value]) carried (see the C header).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_rule(&mut self, qkv: P, beta: P, alpha: P, dt: P, a: P, state: M, k_heads: u64, v_heads: u64, dim: u64, steps: u64,
                      eps: f32, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_delta_rule(self.handle(), qkv.cast(), beta.cast(), alpha.cast(), dt.cast(), a.cast(), state.cast(), k_heads, v_heads,
                                  dim, steps, eps, out.cast())
        })
    }

    /// One decode step of a DeltaNet: [`conv_silu`](Self::conv_silu), [`delta_rule`](Self::delta_rule)
    /// and [`gated_norm`](Self::gated_norm) in one launch, the same results (`qkv` keeps its values).
    /// False when not taken (the caller runs the three).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_step(&mut self, qkv: P, history: M, taps: P, kernel: u64, beta: P, alpha: P, dt: P, a: P, state: M, k_heads: u64,
                      v_heads: u64, dim: u64, eps: f32, gate: P, weight: &Buffer, out: M) -> Result<bool> {
        // SAFETY: as above.
        let state_ = unsafe {
            ffi::sd_op_delta_step(self.handle(), qkv.cast(), history.cast(), taps.cast(), kernel, beta.cast(), alpha.cast(), dt.cast(),
                                  a.cast(), state.cast(), k_heads, v_heads, dim, eps, gate.cast(), weight.pointer.cast(), out.cast())
        };
        check(state_.min(0))?;
        Ok(state_ == 0)
    }

    /// rms_norm(x) * weight * SiLU(gate) per row.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(&mut self, x: P, gate: P, weight: &Buffer, rows: u64, width: u64, eps: f32, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_gated_norm(self.handle(), x.cast(), gate.cast(), weight.pointer.cast(), rows, width, eps, out.cast()) })
    }

    /// An attention step's inputs in one launch: [`split`](Self::split) of `q_full` (rows x heads x
    /// [query | gate]) into `q` and `gate`, [`rms_norm`](Self::rms_norm) of the queries and of `k`'s
    /// heads (in place), [`rope_halves`](Self::rope_halves) of both, and [`scatter`](Self::scatter)
    /// of `k` and `v` to rows `positions` of `keys` and `values` (`context` rows each); the same results.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prepare(&mut self, q_full: P, k: M, v: P, rows: u64, heads: u64, kv_heads: u64, dim: u64, q_weight: &Buffer,
                             k_weight: &Buffer, eps: f32, rope_dims: u64, positions: &Buffer, frequencies: &Buffer, q: M, gate: M,
                             keys: M, values: M, context: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_attention_prepare(self.handle(), q_full.cast(), k.cast(), v.cast(), rows, heads, kv_heads, dim,
                                         q_weight.pointer.cast(), k_weight.pointer.cast(), eps, rope_dims, positions.pointer.cast(),
                                         frequencies.pointer.cast(), q.cast(), gate.cast(), keys.cast(), values.cast(), context)
        })
    }

    /// Rows of [first | second] (2 x width values) into two buffers of rows.
    pub fn split(&mut self, x: P, rows: u64, width: u64, first: M, second: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_split(self.handle(), x.cast(), rows, width, first.cast(), second.cast()) })
    }

    /// Rotate the leading `rope_dims` values of each of a row's `vectors`, pair i = (i, i + rope_dims / 2).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_halves(&mut self, x: M, rows: u64, vectors: u64, width: u64, rope_dims: u64, positions: &Buffer,
                       frequencies: &Buffer) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_rope_halves(self.handle(), x.cast(), rows, vectors, width, rope_dims, positions.pointer.cast(),
                                   frequencies.pointer.cast())
        })
    }

    /// Causal grouped-query attention of `q` (rows x heads x dim) at `positions` over the cache's
    /// keys and values (context x kv_heads x dim), times sigmoid(gate) when given; the keys split
    /// among blocks whose partial results take `scratch` (see the C header).
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&mut self, q: P, keys: P, values: P, context: u64, positions: P, rows: u64, heads: u64, kv_heads: u64, dim: u64,
                     scale: f32, gate: Option<P>, scratch: &Buffer, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_attention(self.handle(), q.cast(), keys.cast(), values.cast(), context, positions.cast(), rows, heads, kv_heads,
                                 dim, scale, gate.map_or(std::ptr::null(), |g| g.cast()), scratch.pointer.cast(), scratch.bytes,
                                 out.cast())
        })
    }

    /// Join two devices for [`link_sum`](Self::link_sum), with inboxes of `capacity` floats.
    pub fn link_sums(first: &mut Backend, second: &mut Backend, capacity: u64) -> Result<()> {
        // SAFETY: two live handles.
        check(unsafe { ffi::sd_link_sums(first.handle(), second.handle(), capacity) })?;
        first.set_linked_sums();
        second.set_linked_sums();
        Ok(())
    }

    /// out = this device's part + the linked device's part of the same sum (`count` floats; out may
    /// be the part; with `accumulate`, out += that sum), waiting on the device: a graph may record
    /// it.
    pub fn link_sum(&mut self, part: P, count: u64, out: M, accumulate: bool) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_link_sum(self.handle(), part.cast(), count, out.cast(), i32::from(accumulate)) })
    }

    /// One vector through a matrix into `part`, this device's part of a linked sum then added into
    /// `out` as [`link_sum`](Self::link_sum) adds it (accumulating), in one launch where the GEMV
    /// takes it: the same results as [`linear`](Self::linear) and `link_sum`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_link_sum(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, input: P, part: M, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_linear_link_sum(self.handle(), weights.pointer.cast_const(), kind as i32, rows, cols, input.cast(), part.cast(),
                                       out.cast())
        })
    }

    /// Like [`linear_link_sum`](Self::linear_link_sum), but overwrites `out` (`accumulate = 0`) instead of adding into it.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_link_sum_set(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64, input: P, part: M, out: M) -> Result<()> {
        check(unsafe {
            ffi::sd_op_linear_link_sum_set(self.handle(), weights.pointer.cast_const(), kind as i32, rows, cols, input.cast(), part.cast(),
                                           out.cast())
        })
    }

    /// [`experts_table`](Self::experts_table) of one row (clamp 0, accumulating into `part`), then
    /// `part` added into `out` as [`link_sum`](Self::link_sum) adds it, the sum in the down
    /// stage's launch where it takes it: the same results.
    #[allow(clippy::too_many_arguments)]
    pub fn experts_table_link_sum(&mut self, table: &Buffer, count: u64, ids: P, slot_bytes: u64, offsets: [u64; 3], kinds: [u32; 3],
                                  hidden: u64, ffn: u64, top_k: u64, input: P, weights: P, product: M, part: M, out: M) -> Result<()> {
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: as experts_table.
        check(unsafe {
            ffi::sd_op_experts_table_link_sum(self.handle(), table.pointer.cast(), count, ids.cast(), slot_bytes, offsets.as_ptr(),
                                              kinds.as_ptr(), hidden, ffn, top_k, input.cast(), weights.cast(), product.cast(), part.cast(),
                                              out.cast())
        })
    }

    /// Queue a copy of the link's failure word into `out` (nonzero after a wait gave up): read with
    /// a pass's results, it tells whether they are void without another wait.
    pub fn link_status(&mut self, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_link_status(self.handle(), out.cast()) })
    }

    /// Wait for both linked devices' streams and start their sums' counts over (after a failed pass).
    pub fn link_reset(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_link_reset(self.handle()) })
    }

    /// Development: make the last block's waves past the first of this device's folded linked sums
    /// wait `microseconds` before they add the parts (0: none), to widen the window of races between
    /// them (tests).
    pub fn link_skew(&mut self, microseconds: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_link_skew(self.handle(), microseconds) })
    }

    /// Whether a linked sum's wait gave up (waits for the stream; the sums since are void).
    pub fn link_failed(&mut self) -> Result<bool> {
        // SAFETY: a live handle.
        let state = unsafe { ffi::sd_link_failed(self.handle()) };
        check(state.min(0))?;
        Ok(state == 1)
    }

    /// Join two devices with part links: sums whose producers send this device's part as they form
    /// it ([`linear_send`](Self::linear_send), [`experts`](Self::experts) with a split's `send`) and
    /// whose consumers add the other's as they read it ([`hc_step`](Self::hc_step) linked,
    /// [`part_receive`](Self::part_receive)); three channels, inboxes of `capacity` floats.
    pub fn link_parts(first: &mut Backend, second: &mut Backend, capacity: u64) -> Result<()> {
        // SAFETY: two live handles.
        check(unsafe { ffi::sd_link_parts(first.handle(), second.handle(), capacity) })
    }

    /// [`linear`](Self::linear) of `steps` (at most 4) vectors into `output`, this device's part of
    /// a part link's sum on `channel`, sent to the other device as it forms.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_send(&mut self, channel: u32, weights: &Buffer, kind: u32, rows: u64, cols: u64, input: P, steps: u64, output: M)
                       -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_linear_send(self.handle(), channel as i32, weights.pointer.cast_const(), kind as i32, rows, cols, input.cast(), steps,
                                   output.cast())
        })
    }

    /// Send this device's part of a part link's sum on `channel`, formed before: columns
    /// `first..first + count` of `rows` rows `stride` floats apart.
    pub fn part_send(&mut self, channel: u32, part: P, rows: u64, stride: u64, first: u64, count: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_part_send(self.handle(), channel as i32, part.cast(), rows, stride, first, count) })
    }

    /// out = this device's part + the other's of a part link's sum on `channel` (`count` floats).
    pub fn part_receive(&mut self, channel: u32, part: P, count: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_part_receive(self.handle(), channel as i32, part.cast(), count, out.cast()) })
    }

    /// Queue the part links' failure word into `out` (nonzero after a wait gave up): read with a
    /// pass's results, it tells whether they are void.
    pub fn part_status(&mut self, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_part_status(self.handle(), out.cast()) })
    }

    /// Whether a part link's wait gave up (waits for the stream; the sums since are void).
    pub fn part_failed(&mut self) -> Result<bool> {
        // SAFETY: a live handle.
        let state = unsafe { ffi::sd_part_failed(self.handle()) };
        check(state.min(0))?;
        Ok(state == 1)
    }

    /// Wait for both part-linked devices' streams and start every count over.
    pub fn part_reset(&mut self) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_part_reset(self.handle()) })
    }

    /// Development: queue 64 partial sums of the 32-bit words of `bytes` at `data` (each weighted
    /// by its position) into `partials` (64 u64), to tell a range's contents apart.
    pub fn debug_checksum(&mut self, data: P, bytes: u64, partials: M) -> Result<()> {
        // SAFETY: a live handle; the library checks both ranges against its allocations.
        check(unsafe { ffi::sd_debug_checksum(self.handle(), data.cast(), bytes, partials.cast()) })
    }

    /// out = `count` values of `x` as BF16 (round to nearest, ties to even).
    pub fn to_bf16(&mut self, x: P, count: u64, out: M) -> Result<()> {
        // SAFETY: a live handle; the library checks both ranges against its allocations.
        check(unsafe { ffi::sd_op_to_bf16(self.handle(), x.cast(), count, out.cast()) })
    }

    /// Development: queue a store of the device's wall clock into `stamps[slot]` (u64s).
    pub fn debug_stamp(&mut self, stamps: M, slot: u64) -> Result<()> {
        // SAFETY: a live handle; the library checks the slot against its allocations.
        check(unsafe { ffi::sd_debug_stamp(self.handle(), stamps.cast(), slot) })
    }

    /// Development: the rate of [`debug_stamp`](Self::debug_stamp)'s clock, in kHz.
    pub fn debug_clock_khz(&mut self) -> Result<u64> {
        let mut khz = 0u64;
        // SAFETY: a live handle and a valid output.
        check(unsafe { ffi::sd_debug_clock_khz(self.handle(), &mut khz) })?;
        Ok(khz)
    }

    /// out += x (count values).
    pub fn add(&mut self, x: P, count: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_add(self.handle(), x.cast(), count, out.cast()) })
    }

    /// Each row of x (rows x width) times sigmoid of its scalar.
    pub fn scale_rows(&mut self, x: M, scalars: P, rows: u64, width: u64) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_scale_rows(self.handle(), x.cast(), scalars.cast(), rows, width) })
    }

    /// Experts in slots: route `r` of `rows * top_k` (token-major) runs the expert of the slot at
    /// `bases[r]` (gate, up and down at `offsets` bytes in, of `kinds`; a zero base: a route another
    /// device runs): `product[r]` = its clamped SwiGLU times `weights[r]`, and `out[t]` (+)= the sum
    /// of down . product over the token's routes. With `split`, a device's rows of each expert and
    /// the stages it asks for; without `bases`, this device's last routes again (see the C header).
    #[allow(clippy::too_many_arguments)]
    pub fn experts(&mut self, bases: Option<&[u64]>, slot_bytes: u64, offsets: [u64; 3], kinds: [u32; 3], hidden: u64, ffn: u64,
                   rows: u64, top_k: u64, input: P, input_stride: u64, weights: Option<P>, clamp: f32, accumulate: bool,
                   product: M, out: M, out_stride: u64, split: Option<ExpertSplit>) -> Result<()> {
        if bases.is_some_and(|bases| bases.len() as u64 != rows * top_k) {
            return Err("expert routes do not match the rows".into());
        }
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: a live handle; the library checks every slot and range against its allocations.
        check(unsafe {
            ffi::sd_op_experts(self.handle(), bases.map_or(std::ptr::null(), <[u64]>::as_ptr), slot_bytes, offsets.as_ptr(), kinds.as_ptr(), hidden, ffn, rows, top_k,
                               input.cast(), input_stride, weights.map_or(std::ptr::null(), |w| w.cast()), clamp,
                               i32::from(accumulate), product.cast(), out.cast(), out_stride,
                               split.as_ref().map_or(std::ptr::null(), |split| split as *const ffi::sd_expert_split))
        })
    }

    /// Write `bases` (slot addresses, each `slot_bytes`; checked) into the device array `table`, for
    /// [`experts_table`](Self::experts_table).
    pub fn expert_table(&mut self, table: &Buffer, bases: &[u64], slot_bytes: u64) -> Result<()> {
        if bases.len() as u64 * 8 > table.bytes {
            return Err("an expert table past its buffer".into());
        }
        // SAFETY: a live handle; the library checks the table and every slot against its allocations.
        check(unsafe { ffi::sd_expert_table(self.handle(), table.pointer.cast(), bases.as_ptr(), bases.len() as u64, slot_bytes) })
    }

    /// The bytes of an entry of an expert table for [`experts_grouped`](Self::experts_grouped).
    pub fn moe_group_bytes() -> u64 {
        // SAFETY: a constant.
        unsafe { ffi::sd_moe_group_bytes() }
    }

    /// Write `groups` (an expert table: an entry per expert of `bases`) from each expert's slot
    /// address (0: an expert another device runs), its gate, up and down at `offsets` bytes in, of
    /// `kinds`; `hidden` and `ffn` the experts' widths.
    pub fn moe_groups(&mut self, groups: &Buffer, bases: &[u64], offsets: [u64; 3], kinds: [u32; 3], hidden: u64, ffn: u64) -> Result<()> {
        if bases.len() as u64 * Self::moe_group_bytes() > groups.bytes {
            return Err("an expert table past its buffer".into());
        }
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: a live handle; the library checks the table and every expert's matrices.
        check(unsafe {
            ffi::sd_moe_groups(self.handle(), groups.pointer, bases.as_ptr(), bases.len() as u64, offsets.as_ptr(), kinds.as_ptr(), hidden,
                               ffn)
        })
    }

    /// out += each of `rows` rows' `top_k` routes (`ids`, `weights` on the device) through the
    /// experts of `groups` ([`moe_groups`](Self::moe_groups), `experts` entries) as grouped FP16
    /// GEMMs with F32 sums, routes to experts another device runs left out; `scratch` holds the
    /// grouping and the routes' rows. False when this device does not take them (not RDNA4, or a
    /// shape its tiles do not fit).
    #[allow(clippy::too_many_arguments)]
    pub fn experts_grouped(&mut self, groups: M, experts: u64, ids: P, weights: P, rows: u64, top_k: u64, hidden: u64, ffn: u64,
                           kinds: [u32; 3], input: P, scratch: &Buffer, out: M) -> Result<bool> {
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: a live handle; the library checks every range against its allocations.
        let state = unsafe {
            ffi::sd_op_experts_grouped(self.handle(), groups.cast(), experts, ids.cast(), weights.cast(), rows, top_k, hidden, ffn, kinds.as_ptr(),
                                       input.cast(), scratch.pointer, scratch.bytes, out.cast())
        };
        check(state.min(0))?;
        Ok(state == 0)
    }

    /// [`experts`](Self::experts) for whole experts, route `r` taking the slot `table[ids[r]]` (`count`
    /// entries; the ids on the device): no host data, so a graph may record it.
    #[allow(clippy::too_many_arguments)]
    pub fn experts_table(&mut self, table: &Buffer, count: u64, ids: P, slot_bytes: u64, offsets: [u64; 3], kinds: [u32; 3], hidden: u64,
                         ffn: u64, rows: u64, top_k: u64, input: P, weights: Option<P>, clamp: f32, accumulate: bool, product: M,
                         out: M) -> Result<()> {
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: a live handle; the library checks every range against its allocations (the
        // table's slots were checked as written).
        check(unsafe {
            ffi::sd_op_experts_table(self.handle(), table.pointer.cast(), count, ids.cast(), slot_bytes, offsets.as_ptr(), kinds.as_ptr(),
                                     hidden, ffn, rows, top_k, input.cast(), weights.map_or(std::ptr::null(), |w| w.cast()), clamp,
                                     i32::from(accumulate), product.cast(), out.cast())
        })
    }

    /// The attention rope table for one pass (`rows` by `rope_dims`), allocated once and kept.
    /// Call it before a captured graph. `rope_dims` 0 reserves nothing.
    pub fn attention_turns_reserve(&mut self, rows: u64, rope_dims: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_attention_turns_reserve(self.handle(), rows, rope_dims) })
    }

    /// The next [`norm_rope`](Self::norm_rope) or [`norm_linears_rope`](Self::norm_linears_rope) of
    /// exactly `rows` (0 clears) writes that table. The next [`sparse_attention`](Self::sparse_attention)
    /// of those rows then does not launch its own rope kernel.
    pub fn attention_turns_arm(&mut self, rows: u64) -> Result<()> {
        // SAFETY: a live handle.
        check(unsafe { ffi::sd_attention_turns_arm(self.handle(), rows) })
    }

    /// Tiled over `scratch` when it holds the scores (see the C header), else one block per head.
    /// `rope` = (dims, frequencies): q's last dims are rotated on the way in, the output's back
    /// (tiled only).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_attention(&mut self, q: P, raw: P, raw_rows: u64, positions: P, window: u64, compressed: Option<(P, u64)>,
                            selected: Option<(P, u64)>, sinks: P, rows: u64, heads: u64, dim: u64, scale: f32,
                            rope: Option<(u64, &Buffer)>, scratch: Option<&Buffer>, out: M) -> Result<()> {
        let (compressed, compressed_rows) = compressed.unwrap_or((std::ptr::null(), 0));
        let (selected, selections) = selected.unwrap_or((std::ptr::null(), 0));
        let (rope_dims, frequencies) = rope.map_or((0, std::ptr::null_mut()), |(dims, buffer)| (dims, buffer.pointer));
        let (scratch, scratch_bytes) = scratch.map_or((std::ptr::null_mut(), 0), |buffer| (buffer.pointer, buffer.bytes));
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_sparse_attention(self.handle(), q.cast(), raw.cast(), raw_rows, positions.cast(), window,
                                        compressed.cast(), compressed_rows, selected.cast(), selections, sinks.cast(), rows,
                                        heads, dim, scale, rope_dims, frequencies.cast(), scratch.cast(), scratch_bytes, out.cast())
        })
    }

    pub fn compress(&mut self, kv: P, gate: Option<P>, groups: u64, ratio: u64, dim: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_compress(self.handle(), kv.cast(), gate.map_or(std::ptr::null(), |g| g.cast()), groups, ratio, dim, out.cast())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn index_scores(&mut self, q: P, keys: P, weights: P, visible: P, rows: u64, groups: u64, heads: u64, dim: u64,
                        scale: f32, scores: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_index_scores(self.handle(), q.cast(), keys.cast(), weights.cast(), visible.cast(), rows, groups, heads, dim,
                                    scale, scores.cast())
        })
    }

    /// DeepSeek-V4.1's candidate blocks of each row (its indexer's first level): the `blocks` blocks of
    /// `block` groups whose highest of `scores` (rows x groups, as [`index_select`](Self::index_select)
    /// stores them) is highest, the block of the row's last visible group always among them, in index
    /// order, -1 past the last: `out` rows x blocks (`scratch` holding rows x ceil(groups / block)
    /// floats).
    #[allow(clippy::too_many_arguments)]
    pub fn index_candidates(&mut self, scores: P, visible: P, rows: u64, groups: u64, blocks: u64, block: u64, out: M,
                            scratch: &Buffer) -> Result<()> {
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_index_candidates(self.handle(), scores.cast(), visible.cast(), rows, groups, blocks, block, out.cast(),
                                        scratch.pointer.cast(), scratch.bytes)
        })
    }

    /// [`rope`](Self::rope) of q (`rope` = (dims, positions, frequencies); q itself unchanged),
    /// [`index_scores`](Self::index_scores) and [`top_k`](Self::top_k) of its scores in one launch:
    /// the same scores and indices. With `candidates` = (rows x blocks of
    /// [`index_candidates`](Self::index_candidates), blocks, block), each row's groups scored and
    /// chosen are its candidates' (scores rows x blocks * block, in candidate order).
    #[allow(clippy::too_many_arguments)]
    pub fn index_select(&mut self, q: P, keys: P, weights: P, visible: P, rows: u64, groups: u64, heads: u64, dim: u64, scale: f32,
                        rope: (u64, &Buffer, &Buffer), scores: M, k: u64, out: M, candidates: Option<(P, u64, u64)>) -> Result<()> {
        let (rope_dims, positions, frequencies) = rope;
        let (list, blocks, block) = candidates.unwrap_or((std::ptr::null(), 0, 0));
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_index_select(self.handle(), q.cast(), keys.cast(), weights.cast(), visible.cast(), rows, groups, heads, dim, scale,
                                    rope_dims, positions.pointer.cast_const().cast(), frequencies.pointer.cast_const().cast(),
                                    scores.cast(), k, out.cast(), list.cast(), blocks, block)
        })
    }

    /// [`index_select`](Self::index_select) of one row whose weights it first forms: `weights` = the
    /// `proj` = (weights, kind, cols) matrix (`heads` rows) . `x`, as [`linear`](Self::linear) forms
    /// them, in the same launch where it can.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select_proj(&mut self, proj: (&Buffer, u32, u64), x: P, q: P, keys: P, weights: M, visible: P, groups: u64, heads: u64,
                             dim: u64, scale: f32, rope: (u64, &Buffer, &Buffer), scores: M, k: u64, out: M,
                             candidates: Option<(P, u64, u64)>) -> Result<()> {
        let ((proj_weights, kind, cols), (rope_dims, positions, frequencies)) = (proj, rope);
        let (list, blocks, block) = candidates.unwrap_or((std::ptr::null(), 0, 0));
        // SAFETY: as above.
        check(unsafe {
            ffi::sd_op_index_select_proj(self.handle(), proj_weights.pointer.cast_const(), kind as i32, cols, x.cast(), q.cast(), keys.cast(),
                                         weights.cast(), visible.cast(), groups, heads, dim, scale, rope_dims,
                                         positions.pointer.cast_const().cast(), frequencies.pointer.cast_const().cast(), scores.cast(), k,
                                         out.cast(), list.cast(), blocks, block)
        })
    }

    pub fn top_k(&mut self, scores: P, rows: u64, groups: u64, k: u64, out: M) -> Result<()> {
        // SAFETY: as above.
        check(unsafe { ffi::sd_op_top_k(self.handle(), scores.cast(), rows, groups, k, out.cast()) })
    }

    /// NemoChonk 3-stream scalar HC read + RMSNorm (with optional second shortcut branch in the same launch).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_hc_read(
        &mut self,
        streams: P,
        rows: u64,
        width: u64,
        w0: P,
        norm0: P,
        out0: M,
        second: Option<(P, P, M)>,
        eps: f32,
    ) -> Result<()> {
        let (w1, norm1, out1) = second.unwrap_or((std::ptr::null(), std::ptr::null(), std::ptr::null_mut()));
        check(unsafe {
            ffi::sd_op_nemo_hc_read(
                self.handle(),
                streams.cast(),
                rows,
                width,
                w0.cast(),
                norm0.cast(),
                out0.cast(),
                w1.cast(),
                norm1.cast(),
                out1.cast(),
                eps,
            )
        })
    }

    /// NemoChonk in-place 3-stream scalar HC 3x3 mix + write.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_hc_write(&mut self, streams: M, rows: u64, width: u64, mix: P, w: P, update: P) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_hc_write(self.handle(), streams.cast(), rows, width, mix.cast(), w.cast(), update.cast())
        })
    }

    /// Fused NemoChonk 3-stream HC mix + write followed immediately by 1 or 2 HC reads + RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_hc_write_read(
        &mut self,
        streams: M,
        rows: u64,
        width: u64,
        mix: P,
        w_write: P,
        update: P,
        r0: P,
        norm0: P,
        out0: M,
        second: Option<(P, P, M)>,
        eps: f32,
    ) -> Result<()> {
        let (r1, norm1, out1) = match second {
            Some((r, n, o)) => (r.cast(), n.cast(), o.cast()),
            None => (std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
        };
        check(unsafe {
            ffi::sd_op_nemo_hc_write_read(
                self.handle(),
                streams.cast(),
                rows,
                width,
                mix.cast(),
                w_write.cast(),
                update.cast(),
                r0.cast(),
                norm0.cast(),
                out0.cast(),
                r1,
                norm1,
                out1,
                eps,
            )
        })
    }

    /// In-place 16-row SoA repack of an uploaded Q8_0 weight matrix on RDNA4 and CUDA (no-op if ineligible).
    pub fn repack_q8_soa(&mut self, weights: &Buffer, rows: u64, cols: u64) -> Result<bool> {
        let rc = unsafe { ffi::sd_repack_q8_soa(self.handle(), weights.pointer.cast_const(), rows, cols) };
        check(rc.min(0))?;
        Ok(rc == 1)
    }

    /// In-place 16-row Marlin-K16 SoA repack of an uploaded Q4_K (12), Q5_K (13), or Q6_K (14) dense matrix.
    pub fn repack_kquant_soa(&mut self, weights: &Buffer, kind: u32, rows: u64, cols: u64) -> Result<bool> {
        let rc = unsafe {
            ffi::sd_repack_kquant_soa(self.handle(), weights.pointer.cast_const(), kind as c_int, rows, cols)
        };
        check(rc.min(0))?;
        Ok(rc == 1)
    }

    /// PartLink-fused NemoChonk 3-stream HC mix + write (`u = sub_part + peer + extra_add`).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_hc_write_part(
        &mut self,
        channel: u32,
        streams: M,
        rows: u64,
        width: u64,
        mix: P,
        w: P,
        sub_part: P,
        extra_add: Option<P>,
    ) -> Result<()> {
        let ext = extra_add.map_or(std::ptr::null(), |p| p.cast());
        check(unsafe {
            ffi::sd_op_nemo_hc_write_part(
                self.handle(),
                channel as i32,
                streams.cast(),
                rows,
                width,
                mix.cast(),
                w.cast(),
                sub_part.cast(),
                ext,
            )
        })
    }

    /// PartLink-fused NemoChonk 3-stream HC mix + write followed immediately by 1 or 2 HC reads + RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_hc_write_read_part(
        &mut self,
        channel: u32,
        streams: M,
        rows: u64,
        width: u64,
        mix: P,
        w_write: P,
        sub_part: P,
        extra_add: Option<P>,
        r0: P,
        norm0: P,
        out0: M,
        second: Option<(P, P, M)>,
        eps: f32,
    ) -> Result<()> {
        let ext = extra_add.map_or(std::ptr::null(), |p| p.cast());
        let (r1, norm1, out1) = match second {
            Some((r, n, o)) => (r.cast(), n.cast(), o.cast()),
            None => (std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
        };
        check(unsafe {
            ffi::sd_op_nemo_hc_write_read_part(
                self.handle(),
                channel as i32,
                streams.cast(),
                rows,
                width,
                mix.cast(),
                w_write.cast(),
                sub_part.cast(),
                ext,
                r0.cast(),
                norm0.cast(),
                out0.cast(),
                r1,
                norm1,
                out1,
                eps,
            )
        })
    }

    /// PartLink-fused NemoChonk RMSNorm consuming peer part directly (`out = RMSNorm(part + peer) * weight`).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_rms_norm_part(
        &mut self,
        channel: u32,
        part: P,
        weight: &Buffer,
        rows: u64,
        width: u64,
        eps: f32,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_rms_norm_part(
                self.handle(),
                channel as i32,
                part.cast(),
                weight.pointer.cast_const().cast(),
                rows,
                width,
                eps,
                out.cast(),
            )
        })
    }

    /// Single-launch restore of all NemoChonk GDP states and conv histories from a verify backup table.
    pub fn nemo_gdp_restore_all(&mut self, table: &Buffer, layers: u64, state_bytes: u64, conv_bytes: u64) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_gdp_restore_all(
                self.handle(),
                table.pointer.cast_const().cast(),
                layers,
                state_bytes,
                conv_bytes,
            )
        })
    }

    /// TP-sharded F32 router projection + PartLink send (`rows` local experts per GPU).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_router_shard_send(
        &mut self,
        channel: u32,
        weights: &Buffer,
        rows: u64,
        cols: u64,
        input: P,
        steps: u64,
        out_part: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_router_shard_send(
                self.handle(),
                channel as i32,
                weights.pointer.cast_const().cast(),
                rows,
                cols,
                input.cast(),
                steps,
                out_part.cast(),
            )
        })
    }

    /// PartLink-fused top-k routing consuming peer's half of the sharded router logits.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_route_part(
        &mut self,
        channel: u32,
        part_idx: u32,
        my_part: P,
        bias: Option<P>,
        rows: u64,
        share: u64,
        k: u64,
        gating: i32,
        normalize: bool,
        scale: f32,
        ids: M,
        route_weights: M,
    ) -> Result<()> {
        let b = bias.map_or(std::ptr::null(), |p| p.cast());
        check(unsafe {
            ffi::sd_op_nemo_route_part(
                self.handle(),
                channel as i32,
                part_idx as i32,
                my_part.cast(),
                b,
                rows,
                share,
                k,
                gating,
                i32::from(normalize),
                scale,
                ids.cast(),
                route_weights.cast(),
            )
        })
    }

    /// Convert an uploaded Q8_0 SoA matrix into a compact Q4_0 SoA shadow matrix (RDNA4 draft head).
    pub fn nemo_q8_soa_to_q4_soa(&mut self, q8_soa: &Buffer, q4_soa: &Buffer, rows: u64, cols: u64) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_q8_soa_to_q4_soa(
                self.handle(),
                q8_soa.pointer.cast_const(),
                q4_soa.pointer,
                rows,
                cols,
            )
        })
    }

    /// Single-vector GEMV on a Q4_0 SoA shadow matrix (RDNA4 MTP draft head).
    pub fn nemo_q4_soa_gemv1(&mut self, q4_soa: &Buffer, rows: u64, cols: u64, input: P, output: M) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_q4_soa_gemv1(
                self.handle(),
                q4_soa.pointer.cast_const(),
                rows,
                cols,
                input.cast(),
                output.cast(),
            )
        })
    }

    /// NemoChonk LayerNorm with mean subtraction, optional weight, and optional bias.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_layernorm(
        &mut self,
        input: P,
        weight: Option<P>,
        bias: Option<P>,
        rows: u64,
        width: u64,
        eps: f32,
        output: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_layernorm(
                self.handle(),
                input.cast(),
                weight.map_or(std::ptr::null(), |p| p.cast()),
                bias.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                width,
                eps,
                output.cast(),
            )
        })
    }

    /// NemoChonk clamped squared-ReLU: `x > 0 ? (clamp * tanh(x / clamp))^2 : 0`.
    pub fn nemo_clamped_relu2(&mut self, input: P, count: u64, clamp: f32, output: M) -> Result<()> {
        check(unsafe { ffi::sd_op_nemo_clamped_relu2(self.handle(), input.cast(), count, clamp, output.cast()) })
    }

    /// NemoChonk vision 2D interleaved-frequency RoPE + FP16 head-major pack
    /// (`mode`: 0 = Q with `rsqrt(head_dim)` scale, 1 = K, 2 = V cast/transpose only).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_vision_rope_pack(
        &mut self,
        src: P,
        chunk_rows: u64,
        row_offset: u64,
        total_rows: u64,
        patch_w: u64,
        heads: u64,
        head_dim: u64,
        theta: f32,
        mode: i32,
        dst_half: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_vision_rope_pack(
                self.handle(),
                src.cast(),
                chunk_rows,
                row_offset,
                total_rows,
                patch_w,
                heads,
                head_dim,
                theta,
                mode,
                dst_half.cast(),
            )
        })
    }

    /// Chunked full-sequence bidirectional FP16 self-attention for NemoChonk vision.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_vision_attn_slice(
        &mut self,
        q: P,
        k: P,
        v: P,
        q_offset: u64,
        q_rows: u64,
        total_rows: u64,
        heads: u64,
        head_dim: u64,
        scratch: &Buffer,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_vision_attn_slice(
                self.handle(),
                q,
                k,
                v,
                q_offset,
                q_rows,
                total_rows,
                heads,
                head_dim,
                scratch.base(),
                scratch.bytes,
                out.cast(),
            )
        })
    }

    /// Tanh-approximation GELU for NemoChonk multimodal projector.
    pub fn nemo_vision_gelu(&mut self, x: P, count: u64, out: M) -> Result<()> {
        check(unsafe { ffi::sd_op_nemo_vision_gelu(self.handle(), x.cast(), count, out.cast()) })
    }

    /// Scratch bytes needed by [`Backend::nemo_gdp`] for prefill (`steps > 8`).
    pub fn nemo_gdp_scratch_bytes(heads: u64, steps: u64) -> u64 {
        unsafe { ffi::sd_nemo_gdp_scratch_bytes(heads, steps) }
    }

    /// NemoChonk Gated DeltaProduct (r=3, d=128, v=64, conv_kernel=4).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_gdp(
        &mut self,
        qkv: M,
        conv_history: M,
        conv_taps: P,
        gate: P,
        alpha: P,
        beta: P,
        dt_bias: P,
        ssm_a: P,
        ssm_norm: P,
        state: M,
        heads: u64,
        steps: u64,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        scratch: Option<&Buffer>,
        output: M,
    ) -> Result<()> {
        let (scratch_ptr, scratch_bytes) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer, b.bytes));
        check(unsafe {
            ffi::sd_op_nemo_gdp(
                self.handle(),
                qkv.cast(),
                conv_history.cast(),
                conv_taps.cast(),
                gate.cast(),
                alpha.cast(),
                beta.cast(),
                dt_bias.cast(),
                ssm_a.cast(),
                ssm_norm.cast(),
                state.cast(),
                heads,
                steps,
                decay_min,
                l2_eps,
                rms_eps,
                scratch_ptr.cast(),
                scratch_bytes,
                output.cast(),
            )
        })
    }

    /// Fused multi-step NemoChonk GDP decode (`1..=8` steps) writing register-resident backup
    /// snapshots directly to `backup_states[0..k]` and `backup_convs[0..k]` (`k <= steps`) in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_gdp_backup(
        &mut self,
        qkv: M,
        conv_history: M,
        conv_taps: P,
        gate: P,
        alpha: P,
        beta: P,
        dt_bias: P,
        ssm_a: P,
        ssm_norm: P,
        state: M,
        heads: u64,
        steps: u64,
        decay_min: f32,
        l2_eps: f32,
        rms_eps: f32,
        backup_states: &[M],
        backup_convs: &[M],
        output: M,
    ) -> Result<()> {
        if backup_states.len() != backup_convs.len() {
            return Err("nemo_gdp_backup: backup_states/backup_convs length mismatch".into());
        }
        let st_ptrs: Vec<*mut f32> = backup_states.iter().map(|&p| p.cast()).collect();
        let cv_ptrs: Vec<*mut f32> = backup_convs.iter().map(|&p| p.cast()).collect();
        check(unsafe {
            ffi::sd_op_nemo_gdp_backup(
                self.handle(),
                qkv.cast(),
                conv_history.cast(),
                conv_taps.cast(),
                gate.cast(),
                alpha.cast(),
                beta.cast(),
                dt_bias.cast(),
                ssm_a.cast(),
                ssm_norm.cast(),
                state.cast(),
                heads,
                steps,
                decay_min,
                l2_eps,
                rms_eps,
                st_ptrs.as_ptr(),
                cv_ptrs.as_ptr(),
                st_ptrs.len() as u64,
                output.cast(),
            )
        })
    }

    /// NemoChonk append FP16 K/V and optional BF16 indexer K at `positions`.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_kv_append(
        &mut self,
        k: P,
        v: P,
        idx_k: Option<P>,
        positions: P,
        rows: u64,
        kv_dim: u64,
        idx_dim: u64,
        k_cache: M,
        v_cache: M,
        idx_k_cache: Option<M>,
        cache_rows: u64,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_nemo_kv_append(
                self.handle(),
                k.cast(),
                v.cast(),
                idx_k.map_or(std::ptr::null(), |p| p.cast()),
                positions.cast(),
                rows,
                kv_dim,
                idx_dim,
                k_cache,
                v_cache,
                idx_k_cache.unwrap_or(std::ptr::null_mut()),
                cache_rows,
            )
        })
    }

    /// NemoChonk NoPE MQA attention (dense causal when `selected` is `None`, sparse top-k otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_mqa_attention(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        selected: Option<(P, u64)>,
        rows: u64,
        heads: u64,
        dim: u64,
        scale: f32,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (sel_ptr, top_k) = selected.unwrap_or((std::ptr::null(), 0));
        let (scratch_ptr, scratch_bytes) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer, b.bytes));
        check(unsafe {
            ffi::sd_op_nemo_mqa_attention(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                sel_ptr.cast(),
                top_k,
                rows,
                heads,
                dim,
                scale,
                scratch_ptr.cast(),
                scratch_bytes,
                out.cast(),
            )
        })
    }

    /// NemoChonk 2-role routed MoE (decode / few rows): either `bases` (host slice <= 64 routes)
    /// or `table` (`(table_ptr, table_count, ids_ptr)` resident graph-capturable mode).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_experts_2role(
        &mut self,
        bases: Option<&[u64]>,
        table: Option<(P, u64, P)>,
        slot_bytes: u64,
        offsets: [u64; 2],
        kinds: [u32; 2],
        hidden: u64,
        ffn: u64,
        rows: u64,
        top_k: u64,
        input: P,
        input_stride: u64,
        weights: Option<P>,
        clamp: f32,
        accumulate: bool,
        product: M,
        out: M,
        out_stride: u64,
        split: Option<ffi::sd_nemo_moe_split>,
    ) -> Result<()> {
        let bases_ptr = bases.map_or(std::ptr::null(), <[u64]>::as_ptr);
        let (table_ptr, table_count, ids_ptr) =
            table.unwrap_or((std::ptr::null(), 0, std::ptr::null()));
        let kinds = [kinds[0] as c_int, kinds[1] as c_int];
        check(unsafe {
            ffi::sd_op_nemo_experts_2role(
                self.handle(),
                bases_ptr,
                table_ptr.cast(),
                table_count,
                ids_ptr.cast(),
                slot_bytes,
                offsets.as_ptr(),
                kinds.as_ptr(),
                hidden,
                ffn,
                rows,
                top_k,
                input.cast(),
                input_stride,
                weights.map_or(std::ptr::null(), |p| p.cast()),
                clamp,
                c_int::from(accumulate),
                product.cast(),
                out.cast(),
                out_stride,
                split.as_ref().map_or(std::ptr::null(), |s| s),
            )
        })
    }

    /// NemoChonk grouped prefill 2-role routed MoE (accumulates weighted outputs into `out`).
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_experts_grouped(
        &mut self,
        bases: &[u64],
        firsts: &[u32],
        counts: &[u32],
        slot_bytes: u64,
        offsets: [u64; 2],
        kinds: [u32; 2],
        hidden: u64,
        ffn: u64,
        total_routes: u64,
        route_tokens: P,
        route_weights: Option<P>,
        input: P,
        input_stride: u64,
        clamp: f32,
        product: M,
        out: M,
        out_stride: u64,
        tables: &Buffer,
        split: Option<ffi::sd_nemo_moe_split>,
    ) -> Result<()> {
        if bases.len() != firsts.len() || bases.len() != counts.len() {
            return Err("nemo_experts_grouped: bases/firsts/counts length mismatch".into());
        }
        let kinds = [kinds[0] as c_int, kinds[1] as c_int];
        check(unsafe {
            ffi::sd_op_nemo_experts_grouped(
                self.handle(),
                bases.as_ptr(),
                firsts.as_ptr(),
                counts.as_ptr(),
                bases.len() as u64,
                slot_bytes,
                offsets.as_ptr(),
                kinds.as_ptr(),
                hidden,
                ffn,
                total_routes,
                route_tokens.cast(),
                route_weights.map_or(std::ptr::null(), |p| p.cast()),
                input.cast(),
                input_stride,
                clamp,
                product.cast(),
                out.cast(),
                out_stride,
                tables.pointer,
                tables.bytes,
                split.as_ref().map_or(std::ptr::null(), |s| s),
            )
        })
    }

    /// NemoChonk resident device-grouped prefill 2-role routed MoE: groups `route_ids` on GPU
    /// (zero host sync / D2H / H2D) and writes deterministic weighted sums into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn nemo_experts_grouped_device(
        &mut self,
        expert_table: P,
        num_experts: u64,
        slot_bytes: u64,
        offsets: [u64; 2],
        kinds: [u32; 2],
        hidden: u64,
        ffn: u64,
        rows: u64,
        top_k: u64,
        route_ids: P,
        route_weights: Option<P>,
        input: P,
        input_stride: u64,
        clamp: f32,
        product: M,
        out: M,
        out_stride: u64,
        tables: &Buffer,
        g_tok_slot: M,
        g_weights: M,
    ) -> Result<()> {
        let kinds = [kinds[0] as c_int, kinds[1] as c_int];
        check(unsafe {
            ffi::sd_op_nemo_experts_grouped_device(
                self.handle(),
                expert_table.cast(),
                num_experts,
                slot_bytes,
                offsets.as_ptr(),
                kinds.as_ptr(),
                hidden,
                ffn,
                rows,
                top_k,
                route_ids.cast(),
                route_weights.map_or(std::ptr::null(), |p| p.cast()),
                input.cast(),
                input_stride,
                clamp,
                product.cast(),
                out.cast(),
                out_stride,
                tables.pointer,
                tables.bytes,
                g_tok_slot.cast(),
                g_weights.cast(),
            )
        })
    }

    /// Muse-Glimmer FP16 KV cache append (linear or SWA ring modulo `cache_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_kv_append(
        &mut self,
        k: P,
        v: P,
        positions: P,
        rows: u64,
        kv_heads: u64,
        head_dim: u64,
        k_cache: M,
        v_cache: M,
        cache_rows: u64,
        is_ring: bool,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_kv_append(
                self.handle(),
                k.cast(),
                v.cast(),
                positions.cast(),
                rows,
                kv_heads,
                head_dim,
                k_cache,
                v_cache,
                cache_rows,
                c_int::from(is_ring),
            )
        })
    }

    /// Muse-Glimmer Shared-KV FP16 GQA attention (SWA ring when `window > 0`, Full causal when `0`),
    /// with optional fused `sigmoid(gate)` multiplication and split-K scratch on small batches.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (sp, sb) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer.cast(), b.bytes));
        check(unsafe {
            ffi::sd_op_muse_gqa_attention(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                window,
                gate.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                sp,
                sb,
                out.cast(),
            )
        })
    }

    /// Variant of [`muse_gqa_attention`](Self::muse_gqa_attention) that fuses deterministic
    /// `attn_output` LoRA A projection (`t_out[row, k] = dot(lora_a[k], out[row])`) into the
    /// split-K GQA reducer on RDNA4 (falling back to `muse_lora_proj_a` when `splits == 1` or on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_lora(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
        lora_a: P,
        lora_rank: u64,
        lora_t_out: M,
    ) -> Result<()> {
        let (sp, sb) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer.cast(), b.bytes));
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_lora(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                window,
                gate.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                sp,
                sb,
                out.cast(),
                lora_a.cast(),
                lora_rank,
                lora_t_out.cast(),
            )
        })
    }

    /// Speculative-tree variant of [`muse_gqa_attention`](Self::muse_gqa_attention) (`rows <= 16`):
    /// uses `positions` for KV cache slot addresses (`pos0 + i`), `rope_positions` (`pos0 + depth[i]`)
    /// for logical causal/SWA bounds, and `tree_ancestors[i * 16 + d]` (depth-`d` ancestor node index)
    /// so every ancestor enters attention at its exact logical tile & lane (100% bitwise parity with `d0`).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_tree(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        rope_positions: P,
        tree_ancestors: P,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (sp, sb) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer.cast(), b.bytes));
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_tree(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                rope_positions.cast(),
                tree_ancestors.cast(),
                window,
                gate.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                sp,
                sb,
                out.cast(),
            )
        })
    }

    /// Variant of [`muse_gqa_attention_tree`](Self::muse_gqa_attention_tree) with fused deterministic
    /// `attn_output` LoRA A projection.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_tree_lora(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        rope_positions: P,
        tree_ancestors: P,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
        lora_a: P,
        lora_rank: u64,
        lora_t_out: M,
    ) -> Result<()> {
        let (sp, sb) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer.cast(), b.bytes));
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_tree_lora(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                rope_positions.cast(),
                tree_ancestors.cast(),
                window,
                gate.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                sp,
                sb,
                out.cast(),
                lora_a.cast(),
                lora_rank,
                lora_t_out.cast(),
            )
        })
    }

    /// Async sequential-position variant of [`muse_gqa_attention`](Self::muse_gqa_attention) for
    /// prefill (`positions[i] == pos0 + i`): avoids any host readback or stream synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_prefill(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        pos0: u64,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (sp, sb) = scratch.map_or((std::ptr::null_mut(), 0), |b| (b.pointer.cast(), b.bytes));
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_prefill(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                pos0,
                window,
                gate.map_or(std::ptr::null(), |p| p.cast()),
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                sp,
                sb,
                out.cast(),
            )
        })
    }

    /// Muse-Glimmer in-place logit scaling and tanh softcapping: `softcap * tanh((x * scale) / softcap)`.
    pub fn muse_logit_softcap(&mut self, logits: M, count: u64, scale: f32, softcap: f32) -> Result<()> {
        check(unsafe { ffi::sd_op_muse_logit_softcap(self.handle(), logits.cast(), count, scale, softcap) })
    }

    /// Muse-Glimmer DFlash2 2-tap grouped dynamic causal convolution (`stage = 0` or `1`, optional residual add).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_conv(
        &mut self,
        x: P,
        dyn_w: P,
        base_kernel: P,
        rows: u64,
        width: u64,
        group_size: u64,
        stage: i32,
        accumulate: bool,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_dflash_conv(
                self.handle(),
                x.cast(),
                dyn_w.cast(),
                base_kernel.cast(),
                rows,
                width,
                group_size,
                stage as c_int,
                c_int::from(accumulate),
                out.cast(),
            )
        })
    }

    /// PartLink consumer variant of [`muse_dflash_conv`](Self::muse_dflash_conv): waits on peer's
    /// PartLink inbox and sums `x_part + peer_inbox` directly in registers.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_conv_part(
        &mut self,
        channel: u32,
        x_part: P,
        dyn_w: P,
        base_kernel: P,
        rows: u64,
        width: u64,
        group_size: u64,
        stage: i32,
        accumulate: bool,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_dflash_conv_part(
                self.handle(),
                channel as c_int,
                x_part.cast(),
                dyn_w.cast(),
                base_kernel.cast(),
                rows,
                width,
                group_size,
                stage as c_int,
                c_int::from(accumulate),
                out.cast(),
            )
        })
    }

    /// Fused DFlash2 2-tap grouped dynamic causal convolution + next RMSNorm in one pass
    /// (keeping updated `out` in registers when `width <= 8192` to eliminate a full VRAM round-trip).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_conv_norm(
        &mut self,
        x: P,
        dyn_w: P,
        base_kernel: P,
        rows: u64,
        width: u64,
        group_size: u64,
        stage: i32,
        accumulate: bool,
        out: M,
        norm_weight: &Buffer,
        eps: f32,
        normed: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_dflash_conv_norm(
                self.handle(),
                x.cast(),
                dyn_w.cast(),
                base_kernel.cast(),
                rows,
                width,
                group_size,
                stage as c_int,
                c_int::from(accumulate),
                out.cast(),
                norm_weight.pointer.cast(),
                eps,
                normed.cast(),
            )
        })
    }

    /// PartLink consumer variant of [`muse_dflash_conv_norm`](Self::muse_dflash_conv_norm).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_conv_part_norm(
        &mut self,
        channel: u32,
        x_part: P,
        dyn_w: P,
        base_kernel: P,
        rows: u64,
        width: u64,
        group_size: u64,
        stage: i32,
        accumulate: bool,
        out: M,
        norm_weight: &Buffer,
        eps: f32,
        normed: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_dflash_conv_part_norm(
                self.handle(),
                channel as c_int,
                x_part.cast(),
                dyn_w.cast(),
                base_kernel.cast(),
                rows,
                width,
                group_size,
                stage as c_int,
                c_int::from(accumulate),
                out.cast(),
                norm_weight.pointer.cast(),
                eps,
                normed.cast(),
            )
        })
    }

    /// Muse-Glimmer DFlash2 sliding-window GQA over FP16 target KV ring + ephemeral noise block.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_attn(
        &mut self,
        q: P,
        k_block: P,
        v_block: P,
        k_ring: P,
        v_ring: P,
        params: P,
        window: u64,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        causal: bool,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (scratch_ptr, scratch_bytes) = match scratch {
            Some(buf) => (buf.base().cast(), buf.bytes),
            None => (std::ptr::null_mut(), 0),
        };
        check(unsafe {
            ffi::sd_op_muse_dflash_attn(
                self.handle(),
                q.cast(),
                k_block.cast(),
                v_block.cast(),
                k_ring,
                v_ring,
                params.cast(),
                window,
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(causal),
                scratch_ptr,
                scratch_bytes,
                out.cast(),
            )
        })
    }

    /// Whether this device supports descriptor-batched Muse-Glimmer GQA attention (RDNA4 HIP or
    /// sm_80+ CUDA with `half_gemm`). Returns `false` on older GPUs so callers use per-slot scalar GQA.
    pub fn muse_supports_batched_attn(&self) -> bool {
        unsafe { ffi::sd_muse_supports_batched_attn(self.handle()) == 1 }
    }

    /// Batched multi-slot QK-RMSNorm + optional interleaved RoPE + KV append reading per-slot
    /// `sd_muse_slot_attn_desc` descriptors from VRAM (1 launch across all E2 slots).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_qk_norm_rope_kv_batched(
        &mut self,
        q: M,
        k: P,
        v: P,
        q_norm_w: &Buffer,
        k_norm_w: &Buffer,
        positions: P,
        rope_positions: P,
        rope_freqs: Option<&Buffer>,
        descs: P,
        num_slots: u64,
        total_rows: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        eps: f32,
        kv_q8: bool,
    ) -> Result<()> {
        let (apply_rope, freqs_ptr) = match rope_freqs {
            Some(buf) => (1, buf.pointer.cast_const().cast()),
            None => (0, std::ptr::null()),
        };
        check(unsafe {
            ffi::sd_op_muse_qk_norm_rope_kv_batched(
                self.handle(),
                q.cast(),
                k.cast(),
                v.cast(),
                q_norm_w.pointer.cast_const().cast(),
                k_norm_w.pointer.cast_const().cast(),
                positions.cast(),
                rope_positions.cast(),
                freqs_ptr,
                descs.cast(),
                num_slots,
                total_rows,
                q_heads,
                kv_heads,
                head_dim,
                eps,
                apply_rope,
                c_int::from(kv_q8),
            )
        })
    }

    /// Batched multi-slot GQA attention reading per-slot `sd_muse_slot_attn_desc` descriptors from
    /// VRAM (1 flash launch + 1 shared reduce launch across all E2 slots).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_batched(
        &mut self,
        q: P,
        descs: P,
        num_slots: u64,
        positions: P,
        rope_positions: P,
        tree_ancestors: Option<P>,
        window: u64,
        gate: Option<P>,
        total_rows: u64,
        max_slot_rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        has_tree: bool,
        scratch: Option<&Buffer>,
        out: M,
    ) -> Result<()> {
        let (s_ptr, s_bytes) = match scratch {
            Some(buf) => (buf.pointer.cast(), buf.bytes),
            None => (std::ptr::null_mut(), 0),
        };
        let gate_ptr = gate.map_or(std::ptr::null(), |p| p.cast());
        let anc_ptr = tree_ancestors.map_or(std::ptr::null(), |p| p.cast());
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_batched(
                self.handle(),
                q.cast(),
                descs.cast(),
                num_slots,
                positions.cast(),
                rope_positions.cast(),
                anc_ptr,
                window,
                gate_ptr,
                total_rows,
                max_slot_rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                c_int::from(has_tree),
                s_ptr,
                s_bytes,
                out.cast(),
            )
        })
    }

    /// Fused Muse-Glimmer QK-RMSNorm + optional interleaved RoPE + paged/contiguous KV append.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_qk_norm_rope_kv_paged(
        &mut self,
        q: M,
        k: P,
        v: P,
        q_norm_w: &Buffer,
        k_norm_w: &Buffer,
        positions: P,
        rope_positions: Option<P>,
        rope_freqs: Option<&Buffer>,
        rows: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        eps: f32,
        k_cache: M,
        v_cache: M,
        cache_rows: u64,
        is_ring: bool,
        kv_q8: bool,
        page_table: Option<P>,
        page_table_len: u64,
        page_size: u64,
    ) -> Result<()> {
        let (apply_rope, freqs_ptr) = match rope_freqs {
            Some(buf) => (1, buf.pointer.cast_const().cast()),
            None => (0, std::ptr::null()),
        };
        let rope_pos_ptr = rope_positions.map_or(std::ptr::null(), |p| p.cast());
        let pt_ptr = page_table.map_or(std::ptr::null(), |p| p.cast());
        check(unsafe {
            ffi::sd_op_muse_qk_norm_rope_kv_paged(
                self.handle(),
                q.cast(),
                k.cast(),
                v.cast(),
                q_norm_w.pointer.cast_const().cast(),
                k_norm_w.pointer.cast_const().cast(),
                positions.cast(),
                rope_pos_ptr,
                freqs_ptr,
                rows,
                q_heads,
                kv_heads,
                head_dim,
                eps,
                apply_rope,
                k_cache,
                v_cache,
                cache_rows,
                c_int::from(is_ring),
                c_int::from(kv_q8),
                pt_ptr,
                page_table_len,
                page_size,
            )
        })
    }

    /// Paged/contiguous Muse-Glimmer GQA attention supporting prefill, decode, verify, tree, and
    /// optional fused LoRA projection A.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_gqa_attention_paged(
        &mut self,
        q: P,
        k_cache: P,
        v_cache: P,
        cache_rows: u64,
        positions: P,
        rope_positions: Option<P>,
        tree_ancestors: Option<P>,
        pos0_hint: i64,
        window: u64,
        gate: Option<P>,
        rows: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        scale: f32,
        kv_q8: bool,
        scratch: Option<&Buffer>,
        out: M,
        page_table: Option<P>,
        page_table_len: u64,
        page_size: u64,
        lora_a: Option<P>,
        lora_rank: u64,
        lora_t_out: Option<M>,
    ) -> Result<()> {
        let (s_ptr, s_bytes) = match scratch {
            Some(buf) => (buf.pointer.cast(), buf.bytes),
            None => (std::ptr::null_mut(), 0),
        };
        let rope_pos_ptr = rope_positions.map_or(std::ptr::null(), |p| p.cast());
        let anc_ptr = tree_ancestors.map_or(std::ptr::null(), |p| p.cast());
        let gate_ptr = gate.map_or(std::ptr::null(), |p| p.cast());
        let pt_ptr = page_table.map_or(std::ptr::null(), |p| p.cast());
        let la_ptr = lora_a.map_or(std::ptr::null(), |p| p.cast());
        let lt_ptr = lora_t_out.map_or(std::ptr::null_mut(), |p| p.cast());
        check(unsafe {
            ffi::sd_op_muse_gqa_attention_paged(
                self.handle(),
                q.cast(),
                k_cache,
                v_cache,
                cache_rows,
                positions.cast(),
                rope_pos_ptr,
                anc_ptr,
                pos0_hint,
                window,
                gate_ptr,
                rows,
                heads,
                kv_heads,
                head_dim,
                scale,
                c_int::from(kv_q8),
                s_ptr,
                s_bytes,
                out.cast(),
                pt_ptr,
                page_table_len,
                page_size,
                la_ptr,
                lora_rank,
                lt_ptr,
            )
        })
    }

    /// Fused Muse-Glimmer QK-RMSNorm + optional interleaved RoPE + FP16 or Q8_0 KV append.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_qk_norm_rope_kv(
        &mut self,
        q: M,
        k: P,
        v: P,
        q_norm_w: &Buffer,
        k_norm_w: &Buffer,
        positions: P,
        rope_freqs: Option<&Buffer>,
        rows: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        eps: f32,
        k_cache: M,
        v_cache: M,
        cache_rows: u64,
        is_ring: bool,
        kv_q8: bool,
    ) -> Result<()> {
        let (apply_rope, freqs_ptr) = match rope_freqs {
            Some(buf) => (1, buf.pointer.cast_const().cast()),
            None => (0, std::ptr::null()),
        };
        check(unsafe {
            ffi::sd_op_muse_qk_norm_rope_kv(
                self.handle(),
                q.cast(),
                k.cast(),
                v.cast(),
                q_norm_w.pointer.cast_const().cast(),
                k_norm_w.pointer.cast_const().cast(),
                positions.cast(),
                freqs_ptr,
                rows,
                q_heads,
                kv_heads,
                head_dim,
                eps,
                apply_rope,
                k_cache,
                v_cache,
                cache_rows,
                c_int::from(is_ring),
                c_int::from(kv_q8),
            )
        })
    }

    /// Tree-verify variant of [`muse_qk_norm_rope_kv`](Self::muse_qk_norm_rope_kv): rotates Q/K by
    /// `rope_positions` (`pos0 + depth[row]`) while storing K/V at collision-free `positions` (`pos0 + row`).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_qk_norm_rope_kv_tree(
        &mut self,
        q: M,
        k: P,
        v: P,
        q_norm_w: &Buffer,
        k_norm_w: &Buffer,
        positions: P,
        rope_positions: P,
        rope_freqs: Option<&Buffer>,
        rows: u64,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        eps: f32,
        k_cache: M,
        v_cache: M,
        cache_rows: u64,
        is_ring: bool,
        kv_q8: bool,
    ) -> Result<()> {
        let (apply_rope, freqs_ptr) = match rope_freqs {
            Some(buf) => (1, buf.pointer.cast_const().cast()),
            None => (0, std::ptr::null()),
        };
        check(unsafe {
            ffi::sd_op_muse_qk_norm_rope_kv_tree(
                self.handle(),
                q.cast(),
                k.cast(),
                v.cast(),
                q_norm_w.pointer.cast_const().cast(),
                k_norm_w.pointer.cast_const().cast(),
                positions.cast(),
                rope_positions.cast(),
                freqs_ptr,
                rows,
                q_heads,
                kv_heads,
                head_dim,
                eps,
                apply_rope,
                k_cache,
                v_cache,
                cache_rows,
                c_int::from(is_ring),
                c_int::from(kv_q8),
            )
        })
    }

    /// Fused DFlash2 QK-RMSNorm + split-half RoPE (+ optional FP16 ring KV append).
    /// - Draft mode (`ring == None`): `q = Some((q_buf, q_norm_w, q_heads))`, updates Q and K in-place.
    /// - Ingest mode (`ring == Some((v, k_ring, v_ring, window))`, `q == None`): updates K/V ring directly.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_dflash_qk_norm_rope_kv(
        &mut self,
        q: Option<(M, &Buffer, u64)>,
        k: M,
        k_norm_w: &Buffer,
        positions: P,
        rope_freqs: &Buffer,
        rows: u64,
        kv_heads: u64,
        head_dim: u64,
        eps: f32,
        ring: Option<(P, M, M, u64)>,
    ) -> Result<()> {
        let (q_ptr, q_w_ptr, q_heads) = match q {
            Some((qb, qw, qh)) => (qb.cast(), qw.pointer.cast_const().cast(), qh),
            None => (std::ptr::null_mut(), std::ptr::null(), 0),
        };
        let (v_ptr, k_ring_ptr, v_ring_ptr, window) = match ring {
            Some((vb, kr, vr, win)) => (vb.cast(), kr, vr, win),
            None => (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), 0),
        };
        check(unsafe {
            ffi::sd_op_muse_dflash_qk_norm_rope_kv(
                self.handle(),
                q_ptr,
                k.cast(),
                v_ptr,
                q_w_ptr,
                k_norm_w.pointer.cast_const().cast(),
                positions.cast(),
                rope_freqs.pointer.cast_const().cast(),
                rows,
                q_heads,
                kv_heads,
                head_dim,
                eps,
                k_ring_ptr,
                v_ring_ptr,
                window,
            )
        })
    }

    /// Byte size of one `MuseKvLayerDesc` entry in `muse_kv_table_init` / `muse_kv_table_init_paged`.
    pub const MUSE_KV_LAYER_DESC_BYTES: u64 = 48;

    /// Initialize validated per-layer KV descriptor table on device for [`muse_kv_compact_batch`](Self::muse_kv_compact_batch).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_kv_table_init(
        &mut self,
        table_buf: &Buffer,
        k_caches: &[P],
        v_caches: &[P],
        cache_rows: &[u64],
        is_ring: &[c_int],
        kv_q8: &[c_int],
        kv_heads: u64,
    ) -> Result<()> {
        self.muse_kv_table_init_paged(table_buf, k_caches, v_caches, cache_rows, is_ring, kv_q8, kv_heads, None, 0, 0)
    }

    /// Initialize validated per-layer KV descriptor table with optional SharedPaged `page_table`
    /// applied to all non-ring (Full-attention) layers.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_kv_table_init_paged(
        &mut self,
        table_buf: &Buffer,
        k_caches: &[P],
        v_caches: &[P],
        cache_rows: &[u64],
        is_ring: &[c_int],
        kv_q8: &[c_int],
        kv_heads: u64,
        page_table: Option<P>,
        page_table_len: u64,
        page_size: u64,
    ) -> Result<()> {
        let layers = k_caches.len();
        if v_caches.len() != layers || cache_rows.len() != layers || is_ring.len() != layers || kv_q8.len() != layers {
            return Err("muse_kv_table_init: layer metadata length mismatch".into());
        }
        let pt_ptr = page_table.map_or(std::ptr::null(), |p| p.cast());
        check(unsafe {
            ffi::sd_muse_kv_table_init_paged(
                self.handle(),
                table_buf.pointer,
                k_caches.as_ptr(),
                v_caches.as_ptr(),
                cache_rows.as_ptr(),
                is_ring.as_ptr(),
                kv_q8.as_ptr(),
                layers as u64,
                kv_heads,
                pt_ptr,
                page_table_len,
                page_size,
            )
        })
    }

    /// Copy one physical Full-attention KV page (`src_page` -> `dst_page`, `page_size` rows) across
    /// all non-ring layers in one GPU launch (for SharedPaged CoW).
    pub fn muse_kv_copy_page(
        &mut self,
        table_buf: &Buffer,
        layers: u64,
        kv_heads: u64,
        src_page: u64,
        dst_page: u64,
        page_size: u64,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_kv_copy_page(
                self.handle(),
                table_buf.pointer.cast_const(),
                layers,
                kv_heads,
                src_page,
                dst_page,
                page_size,
            )
        })
    }

    /// Compact winning tree path `path[0..keep]` (`0 == path[0] < path[1] < ... < 16`) across all
    /// layers' FP16 SWA rings and Q8_0 Full KV caches in a single GPU launch.
    pub fn muse_kv_compact_batch(
        &mut self,
        table_buf: &Buffer,
        layers: u64,
        kv_heads: u64,
        pos0: u64,
        path: &[u32],
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_kv_compact_batch(
                self.handle(),
                table_buf.pointer.cast_const(),
                layers,
                kv_heads,
                pos0,
                path.as_ptr(),
                path.len() as u64,
            )
        })
    }

    /// Compact winning tree path `path[0..keep]` inside DFlash2 target-layer tap buffer in-place.
    pub fn muse_tap_compact(
        &mut self,
        tap: M,
        max_rows: u64,
        feat_dim: u64,
        path: &[u32],
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_tap_compact(
                self.handle(),
                tap.cast(),
                max_rows,
                feat_dim,
                path.as_ptr(),
                path.len() as u64,
            )
        })
    }

    /// Fused Muse-Glimmer post-RMSNorm + residual add into `x` + optional pre-RMSNorm into `out_normed`.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_post_add_pre_norm(
        &mut self,
        sub_out: P,
        post_w: &Buffer,
        post_eps: f32,
        x: M,
        pre_norm: Option<(&Buffer, f32, M)>,
        rows: u64,
        width: u64,
    ) -> Result<()> {
        let (pre_w, pre_eps, out_normed) = match pre_norm {
            Some((w, eps, out)) => (w.pointer.cast_const().cast(), eps, out.cast()),
            None => (std::ptr::null(), 0.0f32, std::ptr::null_mut()),
        };
        check(unsafe {
            ffi::sd_op_muse_post_add_pre_norm(
                self.handle(),
                sub_out.cast(),
                post_w.pointer.cast_const().cast(),
                post_eps,
                x.cast(),
                pre_w,
                pre_eps,
                out_normed,
                rows,
                width,
            )
        })
    }

    /// PartLink consumer variant of [`muse_post_add_pre_norm`](Self::muse_post_add_pre_norm):
    /// waits on peer's PartLink inbox, adds `sub_part + peer` directly in registers, and releases
    /// peer's inbox slot immediately after reading (zero `sub_out` roundtrip).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_post_add_pre_norm_part(
        &mut self,
        channel: u32,
        sub_part: P,
        post_w: &Buffer,
        post_eps: f32,
        x: M,
        pre_norm: Option<(&Buffer, f32, M)>,
        rows: u64,
        width: u64,
    ) -> Result<()> {
        let (pre_w, pre_eps, out_normed) = match pre_norm {
            Some((w, eps, out)) => (w.pointer.cast_const().cast(), eps, out.cast()),
            None => (std::ptr::null(), 0.0f32, std::ptr::null_mut()),
        };
        check(unsafe {
            ffi::sd_op_muse_post_add_pre_norm_part(
                self.handle(),
                channel as c_int,
                sub_part.cast(),
                post_w.pointer.cast_const().cast(),
                post_eps,
                x.cast(),
                pre_w,
                pre_eps,
                out_normed,
                rows,
                width,
            )
        })
    }

    /// Copy `x[rows, width]` into `tap[(r * t_cnt + slot) * width]` in one graph-capturable launch.
    pub fn muse_tap_copy(
        &mut self,
        x: P,
        tap: M,
        rows: u64,
        width: u64,
        t_cnt: u64,
        slot: u64,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_tap_copy(self.handle(), x.cast(), tap.cast(), rows, width, t_cnt, slot)
        })
    }

    /// Per-row GPU top-K (`k <= 64`) over `logits[rows, cols]` writing `(out_vals, out_ids)`.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_topk_rows(
        &mut self,
        logits: P,
        rows: u64,
        cols: u64,
        k: u64,
        col_offset: u32,
        scratch: &Buffer,
        out_vals: M,
        out_ids: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_topk_rows(
                self.handle(),
                logits.cast(),
                rows,
                cols,
                k,
                col_offset,
                scratch.pointer.cast(),
                scratch.bytes,
                out_vals.cast(),
                out_ids.cast(),
            )
        })
    }

    /// Per-row GPU top-K (`k <= 64`) plus exact softmax partition sum `Z = sum_j exp((l_j - max) * inv_temp)`
    /// written into `out_z[rows]` for exact zero-copy GPU `top_p` / `min_p` verification.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_topk_rows_z(
        &mut self,
        logits: P,
        rows: u64,
        cols: u64,
        k: u64,
        col_offset: u32,
        inv_temp: f32,
        scratch: &Buffer,
        out_vals: M,
        out_ids: M,
        out_z: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_topk_rows_z(
                self.handle(),
                logits.cast(),
                rows,
                cols,
                k,
                col_offset,
                inv_temp,
                scratch.pointer.cast(),
                scratch.bytes,
                out_vals.cast(),
                out_ids.cast(),
                out_z.cast(),
            )
        })
    }

    /// GPU top-`k` per row plus exact softmax partition sum `Z`, fusing `logit_scale` and `tanh`
    /// softcap inline during the single Stage-1 read pass (eliminating a full-vocab VRAM pass).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_topk_rows_z_softcap(
        &mut self,
        logits: P,
        rows: u64,
        cols: u64,
        k: u64,
        col_offset: u32,
        inv_temp: f32,
        logit_scale: f32,
        softcap: f32,
        scratch: &Buffer,
        out_vals: M,
        out_ids: M,
        out_z: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_topk_rows_z_softcap(
                self.handle(),
                logits.cast(),
                rows,
                cols,
                k,
                col_offset,
                inv_temp,
                logit_scale,
                softcap,
                scratch.pointer.cast(),
                scratch.bytes,
                out_vals.cast(),
                out_ids.cast(),
                out_z.cast(),
            )
        })
    }

    /// Direct FP16 / quantized WMMA multi-matrix dense linear (`1 <= steps <= 64` on RDNA4,
    /// `1 <= steps <= 16` on CUDA, up to 4 matrices sharing input) for DFlash2, falling back
    /// transparently to [`linears`](Self::linears).
    pub fn muse_wmma_linears(
        &mut self,
        items: &[Linear],
        steps: u64,
        input_stride: u64,
        output_stride: u64,
        scratch: &Buffer,
    ) -> Result<()> {
        let raw: Vec<ffi::sd_linear> = items
            .iter()
            .map(|item| ffi::sd_linear {
                weights: item.weights.pointer.cast_const(),
                kind: item.kind as c_int,
                rows: item.rows,
                cols: item.cols,
                first_row: item.first_row,
                input: item.input.cast(),
                output: item.output.cast(),
            })
            .collect();
        check(unsafe {
            ffi::sd_op_muse_wmma_linears(
                self.handle(),
                raw.as_ptr(),
                raw.len() as u64,
                steps,
                input_stride,
                output_stride,
                scratch.pointer.cast(),
                scratch.bytes,
            )
        })
    }

    /// Direct FP16 / quantized WMMA dense linear with fused PartLink send (`1 <= steps <= 64` on
    /// RDNA4, `1 <= steps <= 16` on CUDA) for DFlash2, falling back transparently to
    /// [`linear_send`](Self::linear_send) (or 6-row zero-scratch GEMV + `part_send` for >16 rows).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_wmma_linear_send(
        &mut self,
        channel: u32,
        weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        input: P,
        steps: u64,
        output: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_wmma_linear_send(
                self.handle(),
                channel as c_int,
                weights.pointer.cast_const(),
                kind as c_int,
                rows,
                cols,
                input.cast(),
                steps,
                output.cast(),
            )
        })
    }

    /// Asynchronously DMA-prefetch `bytes` from pinned host state `src_host` into VRAM staging `dst_vram`
    /// on `helper_stream` (ping-pong `slot` 0 or 1), waiting for prior compute release of `slot`.
    pub fn muse_dma_prefetch(&mut self, dst_vram: &Buffer, src_host: &Buffer, bytes: u64, slot: u32) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_dma_prefetch(self.handle(), dst_vram.pointer, src_host.pointer, bytes, slot)
        })
    }

    /// Order the compute stream after `helper_stream`'s DMA prefetch into `slot` (0 or 1).
    pub fn muse_dma_wait(&mut self, slot: u32) -> Result<()> {
        check(unsafe { ffi::sd_op_muse_dma_wait(self.handle(), slot) })
    }

    /// Signal that the compute stream finished reading `slot` (0 or 1) so `helper_stream` may reuse it.
    pub fn muse_dma_release(&mut self, slot: u32) -> Result<()> {
        check(unsafe { ffi::sd_op_muse_dma_release(self.handle(), slot) })
    }

    /// Muse-Glimmer vision LayerNorm with weight and bias (in-place or out-of-place).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_vision_layer_norm(
        &mut self,
        x: P,
        weight: P,
        bias: P,
        rows: u64,
        width: u64,
        eps: f32,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_vision_layer_norm(
                self.handle(),
                x.cast(),
                weight.cast(),
                bias.cast(),
                rows,
                width,
                eps,
                out.cast(),
            )
        })
    }

    /// Muse-Glimmer vision Q/K/V bias add + 2D interleaved RoPE + Q scale -> FP16 `[heads, rows, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_vision_bias_rope_qkv(
        &mut self,
        q: P,
        k: P,
        v: P,
        bq: P,
        bk: P,
        bv: P,
        pos_w: P,
        pos_h: P,
        rows: u64,
        heads: u64,
        head_dim: u64,
        theta: f32,
        q_out: M,
        k_out: M,
        v_out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_vision_bias_rope_qkv(
                self.handle(),
                q.cast(),
                k.cast(),
                v.cast(),
                bq.cast(),
                bk.cast(),
                bv.cast(),
                pos_w.cast(),
                pos_h.cast(),
                rows,
                heads,
                head_dim,
                theta,
                q_out,
                k_out,
                v_out,
            )
        })
    }

    /// Muse-Glimmer vision bidirectional attention over one global or multiple contiguous window slices.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_vision_attn(
        &mut self,
        q: P,
        k: P,
        v: P,
        win_offsets: &[u64],
        win_lens: &[u64],
        rows: u64,
        heads: u64,
        head_dim: u64,
        scratch: &Buffer,
        out: M,
    ) -> Result<()> {
        debug_assert_eq!(win_offsets.len(), win_lens.len());
        check(unsafe {
            ffi::sd_op_muse_vision_attn(
                self.handle(),
                q,
                k,
                v,
                win_offsets.as_ptr(),
                win_lens.as_ptr(),
                win_offsets.len() as u64,
                rows,
                heads,
                head_dim,
                scratch.pointer,
                scratch.bytes,
                out.cast(),
            )
        })
    }

    /// Muse-Glimmer vision optional bias add + exact erf GELU.
    pub fn muse_vision_bias_gelu(
        &mut self,
        x: P,
        bias: Option<P>,
        rows: u64,
        width: u64,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_vision_bias_gelu(
                self.handle(),
                x.cast(),
                bias.map_or(std::ptr::null(), |b| b.cast()),
                rows,
                width,
                out.cast(),
            )
        })
    }

    /// Muse-Glimmer vision residual add with optional bias: `x += y + bias`.
    pub fn muse_vision_res_add_bias(
        &mut self,
        x: M,
        y: P,
        bias: Option<P>,
        rows: u64,
        width: u64,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_vision_res_add_bias(
                self.handle(),
                x.cast(),
                y.cast(),
                bias.map_or(std::ptr::null(), |b| b.cast()),
                rows,
                width,
            )
        })
    }

    /// Muse-Glimmer vision inverse window unpermute + 2x2 channel-outer pixel shuffle.
    pub fn muse_vision_pixel_shuffle(
        &mut self,
        x: P,
        gather: P,
        n_out: u64,
        width: u64,
        out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_vision_pixel_shuffle(
                self.handle(),
                x.cast(),
                gather.cast(),
                n_out,
                width,
                out.cast(),
            )
        })
    }

    /// Stage 1 of a LoRA adapter term: `t_out[row, k] = dot(A[k, :], x[row, :])`.
    /// `a` is `[rank, cols]` F32 (this device's column slice); `x` is `[rows, cols]`, F32 or (`x_half`) FP16.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_lora_proj_a(
        &mut self,
        x: P,
        x_half: bool,
        rows: u64,
        cols: u64,
        a: P,
        rank: u64,
        t_out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_lora_proj_a(
                self.handle(),
                x.cast(),
                i32::from(x_half),
                rows,
                cols,
                a.cast(),
                rank,
                t_out.cast(),
            )
        })
    }

    /// Fused SwiGLU (`hidden_out = silu(gate) * up`) + LoRA `A` projection (`t_out[row, k] = dot(A[k, :], hidden_out[row, :])`).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_swiglu_lora_a(
        &mut self,
        gate: P,
        up: P,
        rows: u64,
        cols: u64,
        a: P,
        rank: u64,
        hidden_out: M,
        t_out: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_swiglu_lora_a(
                self.handle(),
                gate.cast(),
                up.cast(),
                rows,
                cols,
                a.cast(),
                rank,
                hidden_out.cast(),
                t_out.cast(),
            )
        })
    }

    /// A LoRA adapter's low-rank term added to a projection's output: `out[t, :] += B_t^T (A x[t, :])` for each of `rows` rows.
    /// `a` is `[rank, cols]` F32; `b` is `[rank, width]` F32 transposed with scale pre-multiplied; `t_scratch` holds `rows * rank` F32.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_lora_add(
        &mut self,
        x: P,
        x_half: bool,
        rows: u64,
        cols: u64,
        a: P,
        b: P,
        rank: u64,
        width: u64,
        out: M,
        t_scratch: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_lora_add(
                self.handle(),
                x.cast(),
                i32::from(x_half),
                rows,
                cols,
                a.cast(),
                b.cast(),
                rank,
                width,
                out.cast(),
                t_scratch.cast(),
            )
        })
    }

    /// Fused [`Backend::muse_lora_add`] + two-GPU PartLink send in one Stage-2 kernel launch.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_lora_add_send(
        &mut self,
        channel: i32,
        x: P,
        x_half: bool,
        rows: u64,
        cols: u64,
        a: P,
        b: P,
        rank: u64,
        width: u64,
        out: M,
        t_scratch: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_lora_add_send(
                self.handle(),
                channel,
                x.cast(),
                i32::from(x_half),
                rows,
                cols,
                a.cast(),
                b.cast(),
                rank,
                width,
                out.cast(),
                t_scratch.cast(),
            )
        })
    }

    /// Single-matrix quantized WMMA linear with fused LoRA epilogue (`out += B_t^T t`).
    #[allow(clippy::too_many_arguments)]
    pub fn muse_wmma_linear_lora(
        &mut self,
        weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        input: P,
        steps: u64,
        output: M,
        lora_b: P,
        lora_t: P,
        lora_rank: u64,
        scratch: &Buffer,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_wmma_linear_lora(
                self.handle(),
                weights.base() as P,
                kind as i32,
                rows,
                cols,
                input.cast(),
                steps,
                output.cast(),
                lora_b.cast(),
                lora_t.cast(),
                lora_rank,
                scratch.base(),
                scratch.bytes,
            )
        })
    }

    /// Quantized WMMA linear with fused LoRA epilogue and two-GPU PartLink send in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_wmma_linear_send_lora(
        &mut self,
        channel: i32,
        weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        input: P,
        steps: u64,
        output: M,
        lora_b: P,
        lora_t: P,
        lora_rank: u64,
        scratch: &Buffer,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_wmma_linear_send_lora(
                self.handle(),
                channel,
                weights.base() as P,
                kind as i32,
                rows,
                cols,
                input.cast(),
                steps,
                output.cast(),
                lora_b.cast(),
                lora_t.cast(),
                lora_rank,
                scratch.base(),
                scratch.bytes,
            )
        })
    }

    /// Fused SwiGLU (`silu(gate) * up`) directly rounded to packed FP16 (`out_half`), eliminating
    /// the intermediate F32 write/read and separate `half_rows` cast before FP16 `ffn_down` GEMM.
    pub fn muse_swiglu_half(
        &mut self,
        gate: P,
        up: P,
        rows: u64,
        width: u64,
        out_half: M,
    ) -> Result<()> {
        check(unsafe {
            ffi::sd_op_muse_swiglu_half(self.handle(), gate.cast(), up.cast(), rows, width, out_half)
        })
    }

    /// Fused SwiGLU + Q8_1 quantization + direct W4A8/W6A8 INT8 WMMA prefill linear (`steps > 16`).
    /// Returns `Ok(true)` if executed directly (zero `ffn_hidden` VRAM traffic), `Ok(false)` to fall back.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_swiglu_q8_linear(
        &mut self,
        gate: P,
        up: P,
        weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        steps: u64,
        output: M,
        output_stride: u64,
        scratch: &Buffer,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::sd_op_muse_swiglu_q8_linear(
                self.handle(),
                gate.cast(),
                up.cast(),
                weights.pointer.cast(),
                kind as c_int,
                rows,
                cols,
                steps,
                output.cast(),
                output_stride,
                scratch.pointer.cast(),
                scratch.bytes,
            )
        };
        if rc == 0 {
            Ok(true)
        } else if rc == 1 {
            Ok(false)
        } else {
            check(rc).map(|()| false)
        }
    }

    /// Enable or disable single-row Q4_K SoA FP16 fdot2 split-K decode on RDNA4 (used when no
    /// speculative drafter is attached; disabled when DFlash2 requires 0-ULP parity with multi-row WMMA).
    pub fn muse_fast_vec1(&mut self, on: bool) -> Result<()> {
        check(unsafe { ffi::sd_muse_fast_vec1(self.handle(), i32::from(on)) })
    }

    /// Fused FFN Gate + Up + SwiGLU for single-row decode (`steps == 1`) on RDNA4 16-row SoA Q4_K,
    /// with optional deterministic LoRA A projection. Returns `Ok(true)` if handled, `Ok(false)` to fall back.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_fused_gate_up_swiglu(
        &mut self,
        gate_weights: &Buffer,
        gate_kind: u32,
        up_weights: &Buffer,
        up_kind: u32,
        rows: u64,
        cols: u64,
        input: P,
        hidden_out: M,
        lora: Option<(P, u64, M)>,
    ) -> Result<bool> {
        self.muse_fused_gate_up_swiglu_steps(
            gate_weights,
            gate_kind,
            up_weights,
            up_kind,
            rows,
            cols,
            1,
            input,
            hidden_out,
            lora,
        )
    }

    /// Fused FFN Gate + Up + SwiGLU for `1 <= steps <= 16` on RDNA4 16-row SoA Q4_K / Q8_0,
    /// with optional deterministic LoRA A projection. Returns `Ok(true)` if handled, `Ok(false)` to fall back.
    #[allow(clippy::too_many_arguments)]
    pub fn muse_fused_gate_up_swiglu_steps(
        &mut self,
        gate_weights: &Buffer,
        gate_kind: u32,
        up_weights: &Buffer,
        up_kind: u32,
        rows: u64,
        cols: u64,
        steps: u64,
        input: P,
        hidden_out: M,
        lora: Option<(P, u64, M)>,
    ) -> Result<bool> {
        let (lora_a, lora_rank, lora_t) = match lora {
            Some((a, rank, t)) => (a.cast(), rank, t.cast()),
            None => (std::ptr::null(), 0u64, std::ptr::null_mut()),
        };
        let rc = unsafe {
            ffi::sd_op_muse_fused_gate_up_swiglu_steps(
                self.handle(),
                gate_weights.pointer.cast(),
                gate_kind as c_int,
                up_weights.pointer.cast(),
                up_kind as c_int,
                rows,
                cols,
                steps,
                input.cast(),
                hidden_out.cast(),
                lora_a,
                lora_rank,
                lora_t,
            )
        };
        if rc == 0 {
            Ok(true)
        } else if rc == 1 {
            Ok(false)
        } else {
            check(rc).map(|()| false)
        }
    }

    /// Fused Q8_0 SoA linear + clamped ReLU^2 activation for decode/verify rows.
    /// Returns `Ok(true)` if handled in one kernel, `Ok(false)` if caller should run `linear` + `nemo_clamped_relu2`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_relu2(
        &mut self,
        weights: &Buffer,
        kind: u32,
        rows: u64,
        cols: u64,
        input: P,
        input_stride: u64,
        steps: u64,
        output: M,
        output_stride: u64,
        clamp: f32,
    ) -> Result<bool> {
        let rc = unsafe {
            ffi::sd_op_linear_relu2(
                self.handle(),
                weights.pointer.cast(),
                kind as c_int,
                rows,
                cols,
                input.cast(),
                input_stride,
                steps,
                output.cast(),
                output_stride,
                clamp,
            )
        };
        if rc == 0 {
            Ok(true)
        } else if rc == 1 {
            Ok(false)
        } else {
            check(rc).map(|()| false)
        }
    }

    /// Batch stream-ordered KV snapshot/restore transfer for Muse-Glimmer with optional single-sync
    /// barrier (eliminates 208 per-layer synchronous transfers on checkpoint save/restore).
    ///
    /// # Safety
    /// Every `(dev, host, len)` entry must stay valid and unaliased until a subsequent call with `sync == true` completes.
    pub unsafe fn muse_kv_transfer_batch(
        &mut self,
        dev_ptrs: &[*const c_void],
        host_ptrs: &[*mut c_void],
        bytes: &[u64],
        to_host: bool,
        sync: bool,
    ) -> Result<()> {
        if dev_ptrs.len() != host_ptrs.len() || dev_ptrs.len() != bytes.len() {
            return Err("muse_kv_transfer_batch length mismatch".into());
        }
        check(unsafe {
            ffi::sd_op_muse_kv_transfer_batch(
                self.handle(),
                dev_ptrs.as_ptr(),
                host_ptrs.as_ptr(),
                bytes.as_ptr(),
                dev_ptrs.len() as u64,
                i32::from(to_host),
                i32::from(sync),
            )
        })
    }

    /// Host-blocking synchronization of this device's primary stream (`hipStreamSynchronize` /
    /// `cudaStreamSynchronize`), guaranteeing every previously queued kernel or D2D copy on this
    /// backend has finished executing on GPU before returning.
    pub fn stream_synchronize(&mut self) -> Result<()> {
        // SAFETY: empty transfer batch with `sync = true` performs only `hipStreamSynchronize(d.stream)`.
        unsafe { self.muse_kv_transfer_batch(&[], &[], &[], true, true) }
    }
}
