//! Host-side CPU expert execution engine, IQ tables, and span abort tokens.

use std::ffi::c_void;
use straydog_gpu::ffi;
use crate::formats;
use super::*;

/// One routed expert of a `shape`d model: gate and up (Qwen3.8's 640x2560) plus down (2560x640) of the given kinds.
pub fn expert_bytes(kinds: [u32; 3], shape: crate::shape::Shape) -> u64 {
    let (width, hidden) = (shape.expert_width, shape.hidden);
    (formats::matrix_bytes(kinds[0], width, hidden).unwrap_or(0) + formats::matrix_bytes(kinds[1], width, hidden).unwrap_or(0)
        + formats::matrix_bytes(kinds[2], hidden, width).unwrap_or(0)) as u64
}

/// Give the library the IQ grids once per process, before it opens any GPU or CPU engine.
pub fn load_iq_tables() -> Result<()> {
    static LOADED: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    LOADED
        .get_or_init(|| {
            let grids: Vec<&[u8]> = (0..6).map(formats::iq_grid).collect();
            // SAFETY: six grids of the sizes the library expects; it copies them.
            let status = unsafe {
                ffi::sd_iq_tables(grids[0].as_ptr(), grids[1].as_ptr(), grids[2].as_ptr(), grids[3].as_ptr(),
                                  grids[4].as_ptr(), grids[5].as_ptr())
            };
            if status == 0 { Ok(()) } else { Err(format!("Straydog IQ tables: {}", cpu_error())) }
        })
        .clone()
}

pub fn cpu_error() -> String {
    // SAFETY: a thread-local NUL-terminated string.
    unsafe { std::ffi::CStr::from_ptr(ffi::sd_cpu_error()) }.to_string_lossy().into_owned()
}

/// The flag of a device's running span (see [`Backend::span_abort`]): raised from another thread, the span stops at its next layer
/// with the error [`SPAN_ABORTED`], its stream drained; lowered, the next span runs.
///
/// A counted reference to the flag's own allocation, not to the device: the handle can outlive the backend, and raising it then stores to a flag
/// nobody reads.
pub struct SpanAbort(pub(super) std::ptr::NonNull<c_void>);

// SAFETY: the flag is an atomic with an atomic reference count; every call on it is thread-safe.
unsafe impl Send for SpanAbort {}
unsafe impl Sync for SpanAbort {}

impl Clone for SpanAbort {
    fn clone(&self) -> SpanAbort {
        // SAFETY: a live flag, for which this adds a reference.
        unsafe { ffi::sd_abort_flag_retain(self.0.as_ptr()) };
        SpanAbort(self.0)
    }
}

impl Drop for SpanAbort {
    fn drop(&mut self) {
        // SAFETY: the reference this handle holds, given back once.
        unsafe { ffi::sd_abort_flag_release(self.0.as_ptr()) };
    }
}

/// The message of the error a stopped span returns.
pub const SPAN_ABORTED: &str = "Straydog span aborted";

impl SpanAbort {
    pub fn raise(&self, abort: bool) {
        // SAFETY: the flag lives as long as this reference; the call only stores to it.
        unsafe { ffi::sd_abort_flag_set(self.0.as_ptr(), u64::from(abort)) };
    }
}

/// The native CPU expert engine (partially resident models), shared by every device.
pub struct CpuExperts {
    pub(super) handle: *mut c_void,
}

unsafe impl Send for CpuExperts {}

impl CpuExperts {
    pub fn new(threads: u32) -> Result<CpuExperts> {
        CpuExperts::new_at(threads, 0)
    }

    /// An engine whose workers start on core `first_core` of the physical cores' list (a second engine beside one of `threads` takes the cores
    /// after them, where the workers are pinned: Windows).
    pub fn new_at(threads: u32, first_core: u32) -> Result<CpuExperts> {
        load_iq_tables()?;
        // SAFETY: plain value; null on failure.
        let handle = unsafe { ffi::sd_cpu_experts_create(threads, first_core) };
        if handle.is_null() {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(CpuExperts { handle })
    }

    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    /// The threads an engine made for 0 takes: one a physical core.
    pub fn default_threads() -> Result<u32> {
        let mut threads = 0u32;
        // SAFETY: one output integer.
        if unsafe { ffi::sd_cpu_default_threads(&mut threads) } != 0 {
            return Err(cpu_error());
        }
        Ok(threads)
    }

    /// Read-ahead hints are taken (Windows) while `flag` is nonzero, which the runtime keeps true while the machine pages.
    pub fn watch_paging(&self, flag: &'static std::sync::atomic::AtomicU8) -> Result<()> {
        // SAFETY: a live engine and a byte that lives for the process.
        if unsafe { ffi::sd_cpu_paging(self.handle, std::ptr::from_ref(flag).cast::<u8>()) } != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }

    /// The kernels the engine took: avx512-vnni-int8 or avx512-int8 (8-bit activations, integer products; with VNNI's dot
    /// instructions or without), avx2-vnni-int8 or avx2-int8, avx512-f32, avx2-fma or scalar.
    pub fn isa(&self) -> String {
        // SAFETY: a live engine; the name is a static string.
        unsafe { std::ffi::CStr::from_ptr(ffi::sd_cpu_experts_isa(self.handle)) }.to_string_lossy().into_owned()
    }

    /// Nanoseconds spent so far in each phase of a call: gate and up, the products, and down with the weighted sum.
    pub fn phase_ns(&self) -> [u64; 3] {
        let mut values = [0u64; 7];
        // SAFETY: a live engine and seven counters.
        unsafe { ffi::sd_cpu_experts_stats(self.handle, values.as_mut_ptr()) };
        [values[2], values[3], values[4]]
    }

    /// The read-ahead hints taken and the hints left because the machine was not paging, so far.
    pub fn read_aheads(&self) -> (u64, u64) {
        let mut values = [0u64; 7];
        // SAFETY: a live engine and seven counters.
        unsafe { ffi::sd_cpu_experts_stats(self.handle, values.as_mut_ptr()) };
        (values[5], values[6])
    }

    /// `map` is a mapping of `file`, which stay as long as this does: a gather may read the file instead (Windows).
    #[cfg(windows)]
    pub fn gather_file(&self, map: &[u8], file: &std::fs::File) -> Result<()> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: a live engine, and a live mapping and file; the engine makes a handle of its own.
        if unsafe { ffi::sd_cpu_gather_file(self.handle, map.as_ptr(), map.len() as u64, file.as_raw_handle() as *mut c_void) } != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }

    /// Whether a gather copies from the mapping by streaming stores (`on`) or reads the file where it can ([`Self::gather_file`]; Windows).
    pub fn gather_mapped(&self, on: bool) -> Result<()> {
        // SAFETY: a live engine and a plain value.
        if unsafe { ffi::sd_cpu_gather_mapped(self.handle, i32::from(on)) } != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }

    /// out = the sum over the experts of weight x down . (SiLU(gate . x) * (up . x)), each
    /// expert's three matrices (of `kinds`, `inter` x `hidden`, `hidden` x `inter`) in host memory.
    ///
    /// # Safety
    /// Every pointer must address its whole matrix, unchanged for the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, kinds: [u32; 3], gate: &[*const u8], up: &[*const u8], down: &[*const u8], weights: &[f32], hidden: usize,
                      inter: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let count = weights.len();
        if gate.len() != count || up.len() != count || down.len() != count || x.len() != hidden || out.len() != hidden {
            return Err("CPU expert operands do not match".into());
        }
        let kinds = kinds.map(|kind| kind as i32);
        // SAFETY: the caller's matrices; the counts and lengths checked above.
        let status = unsafe {
            ffi::sd_cpu_experts_run(self.handle, kinds.as_ptr(), gate.as_ptr(), up.as_ptr(), down.as_ptr(), weights.as_ptr(), count as u32,
                                    hidden as u64, inter as u64, x.as_ptr(), out.as_mut_ptr())
        };
        if status != 0 {
            return Err(format!("Straydog CPU experts: {}", cpu_error()));
        }
        Ok(())
    }
}

impl Drop for CpuExperts {
    fn drop(&mut self) {
        // SAFETY: created by sd_cpu_experts_create, destroyed once after the devices using it.
        unsafe { ffi::sd_cpu_experts_destroy(self.handle) }
    }
}
