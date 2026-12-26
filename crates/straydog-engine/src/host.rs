//! Host facts the isolated worker cannot observe itself: the runtime measures them before
//! spawning it (the worker runs in its own cgroup namespace, where its limits are invisible).

/// Physical memory, bounded on Linux by every cgroup memory limit over this process (v2
/// `memory.max`, v1 `memory.limit_in_bytes`); 0 if unknown.
pub fn host_memory_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysconf has no preconditions.
        let (pages, page) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGE_SIZE)) };
        if pages <= 0 || page <= 0 {
            return 0;
        }
        linux_memory(pages as u64 * page as u64, std::path::Path::new("/proc/self/cgroup"), std::path::Path::new("/sys/fs/cgroup"))
    }
    #[cfg(windows)]
    {
        windows_memory()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        0
    }
}

/// Windows: this process asks never to have its execution speed throttled (EcoQoS: lower clocks and efficient cores for a process
/// the system judges to be in the background, which a worker without a window is) and keeps the timer resolution it asks for.
/// Returns whether the system took it; elsewhere there is nothing to ask, and it returns true.
pub fn full_speed() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        };
        // (each bit in ControlMask and clear in StateMask: that throttling is off, whatever the system's own policy)
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            StateMask: 0,
        };
        // SAFETY: this process's pseudo handle and an initialized structure of the size passed.
        unsafe {
            SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, std::ptr::from_ref(&state).cast(),
                                  std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32) != 0
        }
    }
    #[cfg(not(windows))]
    true
}

/// How a thread of the engine's own work competes with the rest of it for the cores, the memory bandwidth and the drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    /// As the thread was made.
    Normal,
    /// Work that gives way to the request's: the page-locking of the banks behind "ready" and the check of what it locks.
    Background,
}

/// A thread's lower priority ([`Priority::Background`]) for as long as this is held; [`Priority::Normal`] changes nothing. Windows begins the
/// thread's background mode (`THREAD_MODE_BACKGROUND_BEGIN`: lower CPU, I/O and memory priority) and ends it when this is dropped. Linux sets the
/// thread's nice value to 19 and its I/O class to idle, and keeps them: a thread cannot take its own nice value back without a privilege, and the
/// threads that ask for this end with the work. Only the calling thread is touched, never the process or the threads it started before.
#[must_use = "the priority is lowered for as long as this is held"]
pub struct Lowered {
    /// The thread's background mode was begun here, and is ended on drop.
    #[cfg(windows)]
    began: bool,
}

impl Lowered {
    /// Lower the calling thread's priority as `priority` says. A system that refuses leaves the thread as it was.
    pub fn begin(priority: Priority) -> Lowered {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
            // SAFETY: the calling thread's pseudo handle.
            let began = priority == Priority::Background && unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) } != 0;
            Lowered { began }
        }
        #[cfg(target_os = "linux")]
        {
            if priority == Priority::Background {
                // (the idle class of `ioprio_set` in the class bits of the value, its level 0; `IOPRIO_WHO_PROCESS` with 0 names the caller)
                const IOPRIO_IDLE: libc::c_long = 3 << 13;
                const IOPRIO_WHO_PROCESS: libc::c_long = 1;
                // SAFETY: both calls change only the calling thread's own scheduling; a refusal is not an error here, the thread is as it was.
                unsafe {
                    let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
                    libc::setpriority(libc::PRIO_PROCESS, tid, 19);
                    libc::syscall(libc::SYS_ioprio_set, IOPRIO_WHO_PROCESS, 0 as libc::c_long, IOPRIO_IDLE);
                }
            }
            Lowered {}
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = priority;
            Lowered {}
        }
    }
}

impl Lowered {
    /// [`Lowered::begin`] for a thread whose work is reading pages for others to find in memory (a read-ahead): on Windows it keeps its normal memory priority
    /// in background mode (the CPU and I/O priority stay lowered). A page that is read in takes the memory priority of the thread that read it and waits in
    /// the standby list with it, and background mode's priority 1 is the lowest, the first that the system takes back for a new page, the next pages this
    /// thread reads included: a prefetch of 12 GiB in background mode, on a machine whose standby list was full, left none of it in memory a moment later (13 GiB
    /// were read again by the first touch, in 28 s), and the same prefetch at memory priority 5 left all of it (the touch took 2.9 s, with 412 pages read).
    pub fn begin_reading(priority: Priority) -> Lowered {
        let lowered = Lowered::begin(priority);
        #[cfg(windows)]
        if lowered.began {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadInformation, ThreadMemoryPriority, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_NORMAL};
            let information = MEMORY_PRIORITY_INFORMATION { MemoryPriority: MEMORY_PRIORITY_NORMAL };
            // SAFETY: the calling thread's pseudo handle and an initialized structure of the size passed; a refusal leaves the priority as background mode set it.
            unsafe {
                SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, std::ptr::from_ref(&information).cast(),
                                     std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>() as u32)
            };
        }
        lowered
    }
}

#[cfg(windows)]
impl Drop for Lowered {
    fn drop(&mut self) {
        if self.began {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_END};
            // SAFETY: the calling thread's pseudo handle; this is held on the stack of the thread that began it.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END) };
        }
    }
}

/// The physical memory available on the machine now (what other programs leave), 0 where unknown. On Windows, no more than the
/// commit the system has left: Windows charges page-locked memory to commit, so a host tier sized by the physical memory alone could
/// take the commit other programs need (a PC with 34.5 GiB physical free had 23.1 GiB of commit left, 2026-12-19).
pub fn available_bytes() -> u64 {
    #[cfg(windows)]
    {
        let (physical, commit) = windows_available();
        within_commit(physical, commit)
    }
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        meminfo.lines().find_map(|line| line.strip_prefix("MemAvailable:")).and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
            .map_or(0, |kib| kib * 1024)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    0
}

/// The kernel's counts, since it started, of the pages it scanned to take back for programs that wanted memory, of the pages it moved
/// to swap, and of the faults that read from the drive: a start that finds the memory full of another program's file cache takes it
/// back as it goes (two R9700s, 2026-11-25: after two starts of an 83.6 GB model whose files stayed cached, a start of DeepSeek checked
/// its row proofs 3.3 times slower, 4.9 s against 1.5, and warmed up in 196 s, not ~33). Zero where the system does not say.
pub fn reclaim_counts() -> [u64; 3] {
    #[cfg(target_os = "linux")]
    {
        vmstat_counts(&std::fs::read_to_string("/proc/vmstat").unwrap_or_default())
    }
    #[cfg(not(target_os = "linux"))]
    [0; 3]
}

/// [`reclaim_counts`] from the text of `/proc/vmstat`.
#[cfg(any(target_os = "linux", test))]
fn vmstat_counts(vmstat: &str) -> [u64; 3] {
    let count = |name: &str| vmstat.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(' ')?.trim().parse::<u64>().ok()).unwrap_or(0);
    [count("pgscan_direct"), count("pswpout"), count("pgmajfault")]
}

/// The machine's memory for a start's log: what is free, what the file cache holds, what is available and the swap in use (Linux; on
/// Windows what is available and the page file's room), and, from `since` ([`reclaim_counts`] taken earlier), what the kernel scanned
/// to take back, moved to swap and read back on faults in between.
pub fn machine_memory_note(since: Option<[u64; 3]>) -> String {
    #[cfg(target_os = "linux")]
    let held = meminfo_note(&std::fs::read_to_string("/proc/meminfo").unwrap_or_default());
    #[cfg(windows)]
    let held = { let (available, page_file) = windows_available(); format!("available {:.1} GB, page file room {:.1} GB", available as f64 / 1e9, page_file as f64 / 1e9) };
    #[cfg(not(any(windows, target_os = "linux")))]
    let held = String::from("not known");
    // (the counts are Linux's: elsewhere they would read as nothing taken back, which is not known)
    match since {
        Some(at) if cfg!(target_os = "linux") => format!("{held}; since the start {}", reclaim_note(at, reclaim_counts())),
        _ => held,
    }
}

/// The memory part of [`machine_memory_note`] from the text of `/proc/meminfo`.
#[cfg(any(target_os = "linux", test))]
fn meminfo_note(meminfo: &str) -> String {
    let field = |name: &str| meminfo.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(':')?.split_whitespace().next()?.parse::<u64>().ok());
    let gb = |kib: u64| kib as f64 * 1024.0 / 1e9;
    match (field("MemFree"), field("Cached"), field("MemAvailable"), field("SwapTotal"), field("SwapFree")) {
        (Some(free), Some(cached), Some(available), Some(swap), Some(swap_free)) => format!("free {:.1} GB, file cache {:.1} GB, available {:.1} GB, swap in use {:.1} GB",
                                                                                           gb(free), gb(cached), gb(available), gb(swap.saturating_sub(swap_free))),
        _ => String::from("not known"),
    }
}

/// What the kernel did between two [`reclaim_counts`].
fn reclaim_note(at: [u64; 3], now: [u64; 3]) -> String {
    let [scanned, swapped, faults] = [0, 1, 2].map(|index| now[index].saturating_sub(at[index]));
    format!("{scanned} pages scanned for programs that wanted memory, {swapped} moved to swap, {faults} faults read from the drive")
}

/// The memory the expert banks may hold now beside `pinned` bytes of page-locked state, `locked` bytes of them page-locked already: on
/// Windows this process's working set (the locked banks and state in it) and what is available (the standby list, where its trimmed bank
/// pages wait, counts as available; the pages it holds do not); elsewhere what is available, the page cache included, within the cgroup's
/// limit ([`prefetch_available_bytes`]), and the locked banks, which it leaves out. No reserve is kept from it: it is what the page cache
/// can hold of the banks, not what may be locked. None where the system does not say.
pub fn bank_room_now(pinned: u64, locked: u64) -> Option<u64> {
    #[cfg(windows)]
    {
        let _ = locked;
        let available = windows_available().0;
        (available > 0).then(|| (windows_working_set() + available).saturating_sub(pinned))
    }
    #[cfg(not(windows))]
    {
        let _ = pinned;
        let available = prefetch_available_bytes();
        (available > 0).then(|| available + locked)
    }
}

/// The parent's cgroup counters needed by an isolated worker's prefetch budget. Only these
/// individual files are exposed read-only; its cgroup namespace need not reveal the hierarchy.
pub fn memory_limit_files() -> Vec<std::path::PathBuf> {
    #[cfg(target_os = "linux")]
    {
        cgroup_limit_files(std::path::Path::new("/proc/self/cgroup"), std::path::Path::new("/sys/fs/cgroup"))
            .into_iter().flat_map(|limit| {
                let usage = cgroup_usage_file(&limit);
                let stat = limit.with_file_name("memory.stat");
                [Some(limit), usage, Some(stat)].into_iter().flatten()
            }).filter(|file| file.is_file()).collect()
    }
    #[cfg(not(target_os = "linux"))]
    Vec::new()
}

#[cfg(target_os = "linux")]
static PREFETCH_LIMITS: std::sync::OnceLock<Vec<std::path::PathBuf>> = std::sync::OnceLock::new();

/// Called once by the worker with the parent's read-only cgroup files. Read their current
/// values when planning, rather than keeping a headroom snapshot from before GPU warm-up.
pub fn set_prefetch_memory_limits(files: Vec<std::path::PathBuf>) {
    #[cfg(target_os = "linux")]
    let _ = PREFETCH_LIMITS.set(files);
    #[cfg(not(target_os = "linux"))]
    let _ = files;
}

/// Memory a speculative bank prefetch may use now. A full cgroup has zero room, not an
/// unknown/unbounded amount. Windows keeps its existing system-wide available-memory policy.
pub fn prefetch_available_bytes() -> u64 {
    let physical = available_bytes();
    #[cfg(target_os = "linux")]
    {
        let files = PREFETCH_LIMITS.get_or_init(memory_limit_files);
        linux_available(physical, files)
    }
    #[cfg(not(target_os = "linux"))]
    physical
}

/// Unified RAM pressure thresholds (`3 < 4 < 6 < 7 GiB`, aligned with `served::HOST_KEEP_FREE`):
/// - Below `S2_PRESSURE_BYTES` (4 GiB): pause new S2 offloads & evict inactive `SessionStore` entries first.
/// - At or above `S2_RECOVER_BYTES` (6 GiB): resume S2 offloads.
/// - Below `TEND_FLOOR_BYTES` (3 GiB): `tend_memory` gives host-tier memory back up to `TEND_TARGET_BYTES` (7 GiB).
pub const TEND_FLOOR_BYTES: u64 = 3 << 30;
pub const S2_PRESSURE_BYTES: u64 = 4 << 30;
pub const S2_RECOVER_BYTES: u64 = 6 << 30;
pub const TEND_TARGET_BYTES: u64 = 7 << 30;

/// Effective available RAM for `SessionStore` and `tend_memory` pressure checks:
/// - Returns `None` ONLY when `available_bytes() == 0` (measurement unavailable; never fires pressure).
/// - When `available_bytes() > 0`, returns `Some(prefetch_available_bytes())`, where `Some(0)` means
///   zero headroom (cgroup/container limit exhausted = maximum pressure), NOT unknown.
pub fn effective_available_bytes() -> Option<u64> {
    effective_available_of(available_bytes(), prefetch_available_bytes())
}

pub(crate) fn effective_available_of(physical: u64, prefetch: u64) -> Option<u64> {
    if physical == 0 {
        None
    } else {
        Some(prefetch)
    }
}

/// The memory a pass's read-ahead copies of the layers' banks may take now: what is available ([`prefetch_available_bytes`]), and where the
/// system charges an allocation to the commit as it is made (Windows) no more than the commit left less [`READ_AHEAD_COMMIT_KEPT`] (what the
/// pass goes on taking after its copies, and the rest of the system), the buffers' own margin then kept besides. On an RTX 5070 Ti PC with 64 GB
/// (UD-IQ2_XS, --vram 9, a 90,000-token prompt, 22 layers' banks page-locked: 17.8 GiB) the pass took, in this order, its rows (3.44 GiB of
/// commit), their lock (0.18) and four copies of 1.04 GiB (4.16), and the commit left came down from 7.58 GiB to 0.45, 0.26 at the least: with
/// a layer more locked, or other programs holding more, the first batch failed for want of memory (out of memory at the next GPU call).
/// With the room, the same PC with 19 layers locked (15.0 GiB) took two copies and kept 2.12 GiB at the least (35.12 s, where the build before
/// took 36.2 with 21 and 22 layers); with 22 layers forced, 1.48 GiB left before the copies, it took none (the pass then reads through the
/// mapping) and kept 0.76 GiB at the least (35.05 s), where the build before took four and ran out.
pub fn read_ahead_room() -> u64 {
    read_ahead_room_of(prefetch_available_bytes(), commit_left().map(|(_, commit)| commit))
}
fn read_ahead_room_of(available: u64, commit: Option<u64>) -> u64 {
    commit.map_or(available, |commit| available.min(commit.saturating_sub(READ_AHEAD_COMMIT_KEPT)))
}
/// The commit a pass's read-ahead leaves, whatever its buffers' margin: after its copies the same PC's pass took 0.19-0.24 GiB more of it,
/// and 0.72 GiB reading through the mapping with none.
const READ_AHEAD_COMMIT_KEPT: u64 = 1 << 30;

/// What a layer-order pass asks of the commit before its first batch, where the system charges an allocation to it as it is made (Windows),
/// and the commit left now; None elsewhere. The pass takes, in this order, its rows (`rows_bytes`), their page lock (which charged 0.18 GiB
/// of 3.43 GiB of rows on an RTX 5070 Ti PC with 64 GB, and is counted at most, a [`ROWS_LOCK_COMMIT_SHARE`]th), and its read-ahead copies
/// (`copies_bytes`: those the caller wants room for, with their margin), which leave [`READ_AHEAD_COMMIT_KEPT`]. The memory it takes on the
/// GPU is not counted: it is what the expert slots it lets go had taken (a 90,000-token pass gave back 0.65 GiB more than it took).
pub fn pass_commit(rows_bytes: u64, copies_bytes: u64) -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        commit_left().map(|(_, left)| (pass_commit_of(rows_bytes, copies_bytes), left))
    }
    #[cfg(not(windows))]
    {
        let _ = (rows_bytes, copies_bytes);
        None
    }
}

#[cfg(any(windows, test))]
fn pass_commit_of(rows_bytes: u64, copies_bytes: u64) -> u64 {
    rows_bytes + rows_bytes / ROWS_LOCK_COMMIT_SHARE + copies_bytes + READ_AHEAD_COMMIT_KEPT
}

/// The memory a page-locked allocation can have now: where the system charges page-locked memory to the commit (Windows) the commit left, else
/// (and elsewhere) the physical memory available. None where the system does not say. The physical memory that unlocked pages still hold in a
/// working set is not counted as available until the system takes it back, which is why the commit is the figure there: it is given back at once.
pub fn room_now() -> Option<u64> {
    #[cfg(windows)]
    {
        let (available, commit) = windows_available();
        Some(if commit > 0 { commit } else { available }).filter(|room| *room > 0)
    }
    #[cfg(not(windows))]
    {
        Some(available_bytes()).filter(|room| *room > 0)
    }
}

/// This process's memory for a request's log line: resident bytes, the bytes available on the machine, and its page faults so far.
pub fn memory_note() -> Option<(u64, u64, u64)> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        // SAFETY: the pseudo handle of this process and an initialized structure with its size set.
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } == 0 {
            return None;
        }
        Some((counters.WorkingSetSize as u64, windows_available().0, u64::from(counters.PageFaultCount)))
    }
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        // (past the command's closing parenthesis: state is field 3, minflt 10, majflt 12, rss 24 in pages)
        let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
        let number = |field: usize| fields.get(field - 3)?.parse::<u64>().ok();
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let available = meminfo.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok()? * 1024;
        Some((number(24)? * 4096, available, number(10)? + number(12)?))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

/// A count of the pages read from the drive for page faults: Windows counts every process's ([`PagingObserver`]'s count,
/// SystemPerformanceInformation's PageReadCount, 32 bits that wrap), Linux this process's major faults (`/proc/self/stat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultReads {
    count: u64,
    system: bool,
}

impl FaultReads {
    /// The pages read back since `before` (a request's beginning), and whether they are every process's.
    pub fn since(self, before: FaultReads) -> (u64, bool) {
        let pages = if self.system { u64::from((self.count as u32).wrapping_sub(before.count as u32)) } else { self.count.saturating_sub(before.count) };
        (pages, self.system)
    }
}

/// The pages read from the drive for page faults so far ([`FaultReads`]); None where the system does not say.
pub fn fault_reads() -> Option<FaultReads> {
    #[cfg(windows)]
    {
        windows_page_reads(windows_available().0).ok().map(|count| FaultReads { count: u64::from(count), system: true })
    }
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        // (past the command's closing parenthesis: majflt is field 12)
        let fields: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
        fields.get(12 - 3)?.parse::<u64>().ok().map(|count| FaultReads { count, system: false })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

/// The upper limit of this process's working set in force now ([`keep_resident`] sets it on Windows), None where none is.
pub fn working_set_limit_now() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{GetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_ENABLE};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let (mut least, mut most, mut flags) = (0usize, 0usize, 0u32);
        // SAFETY: the pseudo handle of this process and places for the three values.
        if unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut least, &mut most, &mut flags) } == 0 {
            return None;
        }
        (flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE != 0).then_some(most as u64)
    }
    #[cfg(not(windows))]
    None
}

/// Ask the system for the pages of these byte ranges (address, length) of a mapped file in as few large requests as the caller makes of them: Windows
/// reads each range in one request of the I/O manager's (`PrefetchVirtualMemory`), Linux in the device's request size (`madvise(MADV_WILLNEED)` reads at
/// most that much of its range, so a range goes in steps of 128 KiB). Only a hint on the mapping: nothing is locked, no commit is taken, and the pages
/// wait in memory (Windows' standby list) for their first touch, a soft fault, without joining the working set. The ranges must lie in a mapping the
/// caller keeps mapped meanwhile; one that is not mapped is refused and nothing more.
pub fn prefetch(ranges: &[(usize, usize)]) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const PAGE: usize = 4096;
        let entries: Vec<WIN32_MEMORY_RANGE_ENTRY> = ranges.iter().filter(|range| range.1 > 0).map(|&(start, length)| {
            let (begin, end) = (start & !(PAGE - 1), (start + length + PAGE - 1) & !(PAGE - 1));
            WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: begin as *mut std::ffi::c_void, NumberOfBytes: end - begin }
        }).collect();
        if entries.is_empty() {
            return Ok(());
        }
        // SAFETY: the pseudo handle of this process and ranges of its address space, which the call only reads the file pages of.
        if unsafe { PrefetchVirtualMemory(GetCurrentProcess(), entries.len(), entries.as_ptr(), 0) } == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 4096;
        const STEP: usize = 128 << 10;
        for &(start, length) in ranges {
            let end = start + length;
            let mut at = start & !(PAGE - 1);
            while at < end {
                // SAFETY: the hint reads nothing into this process, and an address that is not mapped is refused.
                if unsafe { libc::madvise(at as *mut libc::c_void, STEP.min(end - at), libc::MADV_WILLNEED) } != 0 {
                    return Err(std::io::Error::last_os_error().to_string());
                }
                at += STEP;
            }
        }
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = ranges;
        Ok(())
    }
}

/// Give back from this process's working set the pages of these byte ranges (address, length) of a mapped file: the whole pages inside each range,
/// the pages a range shares with its neighbours kept. Windows moves them to the standby list (`VirtualUnlock` takes pages that are not locked out
/// of the working set, and says ERROR_NOT_LOCKED): they count as available again, and a touch takes one back with a soft fault; nothing is
/// freed, unmapped or read. The bytes the working set fell by meanwhile; 0 elsewhere, where a mapping's pages are the page cache's, not the
/// process's. For pages nothing is to read any more (a host tier's experts, read from its copies): with them in the working set the copies
/// sit beside the mapping, and the memory that should hold more of the tier is not available.
pub fn leave_working_set(ranges: &[(usize, usize)]) -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        const PAGE: usize = 4096;
        let before = windows_working_set();
        for &(start, length) in ranges {
            let (begin, end) = ((start + PAGE - 1) & !(PAGE - 1), (start + length) & !(PAGE - 1));
            if end > begin {
                // SAFETY: pages of a mapping the caller keeps mapped; the call changes only whether they are in the working set (the error it
                // returns for pages that were not locked is what it is called for).
                unsafe { VirtualUnlock(begin as *const std::ffi::c_void, end - begin) };
            }
        }
        before.saturating_sub(windows_working_set())
    }
    #[cfg(not(windows))]
    {
        let _ = ranges;
        0
    }
}

/// Physical memory a guaranteed working set and page locks leave to the rest of the system, which
/// they otherwise take without looking at what the other applications and the kernel need.
pub fn left_free(memory: u64) -> u64 {
    (memory / 8).max(4 << 30)
}

/// What the banks' locking (whole layers or a host tier) leaves free beside a layer: [`left_free`].
pub fn lock_kept_free(memory: u64) -> u64 {
    left_free(memory)
}

/// `wanted` bytes held in memory by a process with `held` there already, at most what `available`
/// physical memory gives while [`left_free`] stays free.
pub fn within_free(wanted: u64, held: u64, available: u64, memory: u64) -> u64 {
    wanted.min(held.saturating_add(available.saturating_sub(left_free(memory))))
}

/// The most a working set is to take before what is free bounds it ([`working_set_limit`]): the process's share of memory (`share`: [`HOST_SHARE`] of it)
/// beside `pinned` bytes of page-locked state, and no more than it has a use for: the banks, that state and `other`. But never less than what it cannot
/// give up cheaply: the banks page-locked in place (`in_place`: mapped pages no limit trims) and its own memory as the system counts it (`own`: private
/// bytes, the page-locked copies of banks among them), which a hard maximum under them sends to the page file.
#[cfg(any(windows, test))]
fn working_set_share(share: u64, pinned: u64, banks: u64, in_place: u64, own: u64, other: u64) -> u64 {
    share.saturating_sub(pinned + other).min((banks + pinned + other).max(in_place + own + other))
}

/// The minimums to ask beside a hard maximum of `share` ([`keep_resident`]), in turn, and whether each is hard: 7 in 8 of the share, then a
/// quarter less each time while it is at least 1 GiB, then none (the maximum alone). Windows refuses a hard minimum the free memory cannot
/// back (ERROR_NO_SYSTEM_RESOURCES); the maximum is not what it refuses and never steps down with it: the share is already no less than the
/// banks locked in place and the process's own memory ([`working_set_share`]), and a hard maximum under them leaves the pages a read needs no
/// room. An RTX 5070 Ti PC with 62 GiB (UD-IQ2_XS at --vram 5.5, 18.8 GiB of banks locked in place) had a 36 GiB share refused and took a hard
/// maximum of 27 GiB with the minimum, under a working set of 28.5 GiB, and the next row read of a 99K prompt failed with ERROR_IO_DEVICE in all
/// its ways.
#[cfg(any(windows, test))]
fn working_set_tries(share: u64) -> Vec<(u64, bool)> {
    let mut tries = Vec::new();
    // (under 1 GiB nothing is asked, as before)
    if share < 1 << 30 {
        return tries;
    }
    let mut least = share / 8 * 7;
    while least >= 1 << 30 {
        tries.push((least, true));
        least = least / 4 * 3;
    }
    tries.push((0, false));
    tries
}

#[cfg(test)]
mod working_set_tries_tests {
    /// Decides: where Windows refuses a working set's minimum, the minimum steps down and the maximum stays the share; with no minimum it can
    /// back, the maximum is kept alone. (Both stepped down, a 36 GiB share went to a hard maximum of 27 GiB under 28.5 GiB of a working set
    /// mostly page-locked, and a prompt's next read failed with ERROR_IO_DEVICE.)
    #[test]
    fn a_refused_minimum_steps_down_and_the_maximum_stays() {
        const GIB: u64 = 1 << 30;
        let tries = super::working_set_tries(36 * GIB);
        assert_eq!(tries[0], (36 * GIB / 8 * 7, true), "first the minimum of 7 in 8 of the share");
        assert!(tries.windows(2).all(|pair| pair[1].0 < pair[0].0), "each minimum less than the one before");
        assert!(tries.iter().filter(|(_, hard)| *hard).all(|(least, _)| *least >= 1 << 30), "a hard minimum of at least 1 GiB");
        assert_eq!(*tries.last().unwrap(), (0, false), "last the maximum alone");
        assert_eq!(super::working_set_tries(GIB + GIB / 8), vec![(0, false)], "a minimum under 1 GiB: the maximum alone");
        assert!(super::working_set_tries(GIB / 2).is_empty(), "a share under 1 GiB: nothing asked");
    }
}

/// The marks of `memory` that the working set's limit follows: the lower under which it gives back, the upper over which it may take more.
#[cfg(any(windows, test))]
fn working_set_marks(memory: u64) -> (u64, u64) {
    ((memory / 20).max(3 << 30), (memory / 13).max(4 << 30))
}

/// The limit for a working set of `held` with `available` free, of what it wants and at least `least`. Under the lower mark it gives back, over the
/// upper it may take more, and between them it stays. The marks are low because giving back is dear: IQ3_XXS on 62 GiB read a 33K prompt in 58 s with
/// 6M page faults at a working set of 40 GiB (2 GiB available), in 93 s with 37M at 32 GiB (7 GiB available), and in 117 s with 63M at 28 GiB.
#[cfg(any(windows, test))]
fn working_set_limit(wanted: u64, least: u64, held: u64, available: u64, memory: u64) -> u64 {
    let (low, high) = working_set_marks(memory);
    let limit = if available < low {
        held.saturating_sub(low - available)
    } else if available > high {
        held + (available - high)
    } else {
        held
    };
    limit.min(wanted).max(least.min(wanted))
}

/// Nonzero while the machine pages, 0 otherwise: [`watch_working_set`] observes it from partial residency's start, and the CPU engine's read-ahead hint on
/// Windows reads it with one load instead of asking the system (`CpuExperts::watch_paging`). The pages the CPU's experts touch are out of
/// memory only while it does: with RAM to spare the banks stay in the standby list, and a read-ahead of pages already there only costs time
/// (113 us a layer, 5.4 ms a token, 30.4 to 24.9 tok/s on a machine with RAM to spare). It is set while the system reads the drive for page
/// faults ([`PagingObserver`]), which covers a cold start with memory to spare as well as a working set held at its limit; where the system does
/// not say, while its free memory is short ([`memory_short`]).
pub static PAGING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether free memory is short with `available`: from the upper mark of the working set's limit, over which it may take more, until one band
/// above it. A working set held at its limit rests between the marks (RTX 5070 Ti, 62 GiB: 2.5 to 5.3 GiB available while serving, marks 3.1
/// and 4.7), so the lower mark alone would miss most of the time it pages. The band keeps the hint from being switched on and off by a few
/// hundred MiB either way.
#[cfg(any(windows, test))]
fn memory_short(available: u64, memory: u64, was_short: bool) -> bool {
    let (low, high) = working_set_marks(memory);
    available < high || (was_short && available <= high + (high - low))
}

/// Paging is observed while banks are still being locked. Only the quota waits: setting it sooner could trim the pages the locking reads next.
#[derive(Default)]
pub struct WorkingSetWatch {
    quota: std::sync::atomic::AtomicBool,
}

impl WorkingSetWatch {
    /// The banks have finished locking; subsequent observations may also adjust the working set.
    pub fn allow_quota(&self) {
        self.quota.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether [`allow_quota`](Self::allow_quota) has come: the working set's limit is kept from then on.
    pub fn quota_allowed(&self) -> bool {
        self.quota.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(any(windows, test))]
    fn tick(&self, observe: impl FnOnce(), limit: impl FnOnce()) {
        observe();
        if self.quota.load(std::sync::atomic::Ordering::Acquire) {
            limit();
        }
    }
}

/// Observe paging before ready, then four times a second independently of requests and bank locks. The working-set quota waits for
/// [`WorkingSetWatch::allow_quota`]. `pinned` follows the K/V and `in_place` the banks page-locked in place. Dropping the model ends its watcher.
pub fn watch_working_set(memory: u64, pinned: std::sync::Arc<std::sync::atomic::AtomicU64>, banks: u64,
                         in_place: std::sync::Arc<std::sync::atomic::AtomicU64>, watch: &std::sync::Arc<WorkingSetWatch>) {
    #[cfg(windows)]
    {
        let mut paging = PagingObserver::default();
        let profile = std::env::var_os("DS41_PROFILE").is_some();
        // Take the baseline here, not after the thread is scheduled or the bank locking ends.
        paging.observe(memory, profile, false);
        let watch = std::sync::Arc::downgrade(watch);
        if let Err(error) = std::thread::Builder::new().name("working set".into()).spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let Some(watch) = watch.upgrade() else { break };
            watch.tick(|| paging.observe(memory, profile, watch.quota.load(std::sync::atomic::Ordering::Acquire)), || keep_resident(memory, pinned.load(std::sync::atomic::Ordering::Relaxed), banks, in_place.load(std::sync::atomic::Ordering::Relaxed)));
        }) {
            eprintln!("WARN Straydog host paging: cannot start the observer: {error}");
        }
    }
    #[cfg(not(windows))]
    let _ = (memory, pinned, banks, in_place, watch);
}

/// What takes commit after the banks are locked besides the expert slots, which CUDA charges 1 to 1 and
/// which fill what the VRAM budget has left: 0.6 GiB on an RTX 5070 Ti at --vram 6 and 8.
#[cfg(any(windows, test))]
const COMMIT_AFTER_LOCKS: u64 = 1 << 30;

/// Bytes of the expert banks that may be page-locked given the `available` physical memory, the `commit`
/// left and the `vram_room` the slots will take. Windows charges commit for what is locked (1 to 1 over 29 GiB at 62 GiB with an 8 GiB
/// page file, which left 0.5 GiB of commit with physical memory to spare), and a GPU budget has taken its
/// commit by then.
/// Less what is kept free ([`lock_kept_free`]: [`left_free`], or STRAYDOG_KEEP_FREE for a measurement, which the plan of what to lock heeds
/// as the locking does: with it only the locking, an RTX 5070 Ti PC with 61.6 GiB planned 13.5 GiB of tier by the commit left whatever it was).
#[cfg(any(windows, test))]
fn lockable_of(available: u64, commit: u64, vram_room: u64, memory: u64) -> u64 {
    available.min(commit.saturating_sub(COMMIT_AFTER_LOCKS + vram_room)).saturating_sub(lock_kept_free(memory))
}

/// Bytes of rows the process holds already (allocated, so charged to the commit, and written by each pass whether they are locked or not) that may
/// be page-locked given the `available` physical memory and the `commit` left: what keeps [`COMMIT_AFTER_LOCKS`] of the commit, the lock
/// charging at most a [`ROWS_LOCK_COMMIT_SHARE`]th of them to it once more. Not less what is kept free for the rest of the system ([`left_free`]),
/// as the banks' locks are: the rows take that memory through the pass in any case. Asked as the banks are, they were asked for it twice: at
/// --vram 5.5 on an RTX 5070 Ti with 62 GiB, a pass's 0.62 GiB of rows met "0.00 GiB lockable" with 6.4 GiB available, and moved the round trip
/// they could have moved beside the compute.
#[cfg(any(windows, test))]
fn rows_lockable_of(available: u64, commit: u64) -> u64 {
    available.min(commit.saturating_sub(COMMIT_AFTER_LOCKS).saturating_mul(ROWS_LOCK_COMMIT_SHARE))
}

/// What locking rows already allocated charges to the commit, at most: a share of them. An RTX 5070 Ti PC with 64 GB (Windows 11): 3.46 GiB of
/// a 95K prompt's rows took 0.08-0.37 GiB of it in fourteen requests, 1.88 GiB 0.11-0.23, 3-11% (prefill_rows_lock_commit_bytes). Taken as
/// all of them, a pass of those rows met 3.13-3.46 GiB lockable with 6.4 GiB available, and was narrowed to two passes, 2-4 s slower.
#[cfg(any(windows, test))]
const ROWS_LOCK_COMMIT_SHARE: u64 = 8;

/// Bytes of rows already held that may be page-locked now ([`rows_lockable_of`]; no bound off Windows).
pub fn rows_lockable() -> u64 {
    #[cfg(windows)]
    {
        let (available, commit) = windows_available();
        return rows_lockable_of(available, commit);
    }
    #[cfg(not(windows))]
    u64::MAX
}

/// Bytes of the expert banks that may be page-locked now (no bound off Windows).
pub fn lockable(memory: u64, vram_room: u64) -> u64 {
    #[cfg(windows)]
    {
        let (available, commit) = windows_available();
        return lockable_of(available, commit, vram_room, memory);
    }
    #[cfg(not(windows))]
    {
        let _ = (memory, vram_room);
        u64::MAX
    }
}

/// Whether a working-set refusal (the GiB asked, the GiB taken) differs from the one logged last: the watcher asks four times a second, and the
/// same refusal logged each time took 479 to 500 lines of a run on a 62 GiB PC.
#[cfg(windows)]
fn refusal_changed(share: u64, taken: u64) -> bool {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let now = (share >> 30) << 32 | (taken >> 30);
    LAST.swap(now, std::sync::atomic::Ordering::Relaxed) != now
}

/// Ask the system to leave this process what its share of `memory` holds beside `pinned` bytes of
/// page-locked state: pages it trims from the working set come back one fault at a time under the
/// CPU's expert threads (Windows at 32 GiB: 800K faults/s and 3 tokens/s at the worst, with no
/// more read from the drive). Never more than the `banks` and that state need, and less as the
/// system refuses it (it refuses what the free memory cannot back, ERROR_NO_SYSTEM_RESOURCES, as
/// with most banks page-locked at 62 GiB), and never more than leaves [`left_free`] free: what it
/// grants, it keeps from everything else. It is also the most the working set takes: mapped bank pages touched later would otherwise
/// go on joining it with no limit, past [`left_free`] (RTX 5070 Ti, 62 GiB of memory: 3.8 GiB available within a minute of serving, the
/// desktop stalling); past the limit they wait in the standby list, a soft fault away. Best effort: only speed depends on it.
///
/// The limit is never under what the process cannot give up cheaply ([`working_set_share`]): the banks page-locked in place (`in_place`) and its own
/// (private) memory, which a hard maximum under it sends to the page file. The page-locked copies of banks that a GPU unable to register host memory
/// read-only holds are such memory, inside the working set (RTX 5070 Ti, 62 GiB, 14.2 GiB of copies: private bytes 13.6 -> 29.0 GiB, and the system's
/// memory in use up by the working set's 4.8 GiB, not by the copies on top of it). With banks + pinned + [`HOST_OTHER`] alone, two RTX 3090s on 128 GiB
/// held all 46.8 GiB of banks as copies under a limit of 49.5 GiB with 53 GiB of memory free: 1.0M to 4.2M page faults a request where 0.1M to 0.6M
/// were before the locking ended, up to 5.9 GB read back from the drive in one, and 10.5 GiB in the page file.
pub fn keep_resident(memory: u64, pinned: u64, banks: u64, in_place: u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{SetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_ENABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE, QUOTA_LIMITS_HARDWS_MIN_ENABLE};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        use crate::arch::served::{HOST_OTHER, HOST_SHARE};
        let share = working_set_share((memory as f64 * HOST_SHARE) as u64, pinned, banks, in_place, windows_private(), HOST_OTHER);
        let available = windows_available().0;
        // (not so low that the CPU's experts fault on every page: 32 GiB of memory ran at 3 tokens/s when it gave them up)
        let share = working_set_limit(share, memory / 8 * 3, windows_working_set(), available, memory);
        // (the watcher asks four times a second: a share within 64 MiB of the one set last is not set again, and a refused one not asked again
        // until it changes, each call taking the process's working-set lock beside its reads and faults)
        static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        if ASKED.swap(share >> 26, std::sync::atomic::Ordering::Relaxed) == share >> 26 {
            return;
        }
        for (least, hard) in working_set_tries(share) {
            let flags = if hard { QUOTA_LIMITS_HARDWS_MIN_ENABLE } else { QUOTA_LIMITS_HARDWS_MIN_DISABLE } | QUOTA_LIMITS_HARDWS_MAX_ENABLE;
            // SAFETY: the pseudo handle of this process and plain values.
            let done = unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), least as usize, share as usize, flags) };
            if done != 0 {
                if least < share / 8 * 7 && refusal_changed(share, least) {
                    eprintln!("a working set minimum of {} GiB was refused; {} GiB taken, the maximum kept at {} GiB", (share / 8 * 7) >> 30,
                              if hard { least >> 30 } else { 0 }, share >> 30);
                }
                return;
            }
        }
        if refusal_changed(share, 0) {
            eprintln!("a working set of {} GiB was refused: {}", share >> 30, std::io::Error::last_os_error());
        }
    }
    #[cfg(not(windows))]
    let _ = (memory, pinned, banks, in_place);
}

/// `physical` bounded by the memory limits of this process's cgroup and every one above it, up
/// to and including the root of the hierarchy as mounted at `cgroup_root`. In a container (a
/// cgroup namespace) that root is the container's own cgroup, which holds its limit; the host's
/// true root has no limit file. A path that leaves the namespace (`/..`) is not followed: the
/// mounted root alone then bounds it.
#[cfg(target_os = "linux")]
pub fn linux_memory(physical: u64, proc_cgroup: &std::path::Path, cgroup_root: &std::path::Path) -> u64 {
    cgroup_limit_files(proc_cgroup, cgroup_root).iter()
        .filter_map(|path| std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok())
        .fold(physical, u64::min)
}

#[cfg(target_os = "linux")]
fn cgroup_limit_files(proc_cgroup: &std::path::Path, cgroup_root: &std::path::Path) -> Vec<std::path::PathBuf> {
    use std::path::{Component, Path};
    let Ok(text) = std::fs::read_to_string(proc_cgroup) else { return Vec::new() };
    let mut files = Vec::new();
    let mut collect = |root: &Path, relative: &str, file: &str| {
        let relative = Path::new(relative.trim().trim_start_matches('/'));
        let inside = relative.components().all(|component| matches!(component, Component::Normal(_)));
        let mut directory = if inside { root.join(relative) } else { root.to_path_buf() };
        loop {
            let path = directory.join(file);
            if path.is_file() { files.push(path); }
            if directory == root || !directory.pop() {
                break;
            }
        }
    };
    for line in text.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) = (fields.next(), fields.next(), fields.next()) else { continue };
        if id == "0" && controllers.is_empty() {
            collect(cgroup_root, path, "memory.max");
        } else if controllers.split(',').any(|controller| controller == "memory") {
            collect(&cgroup_root.join("memory"), path, "memory.limit_in_bytes");
        }
    }
    files.sort();
    files.dedup();
    files
}

#[cfg(target_os = "linux")]
fn cgroup_usage_file(limit: &std::path::Path) -> Option<std::path::PathBuf> {
    let name = match limit.file_name()?.to_str()? {
        "memory.max" => "memory.current",
        "memory.limit_in_bytes" => "memory.usage_in_bytes",
        _ => return None,
    };
    Some(limit.with_file_name(name))
}

/// File-backed cache can make room for the bank pages the hint asks for; counting it as committed usage would charge those pages twice.
/// Keep swap-backed shared memory charged where it is reported: it cannot be dropped like the model's clean file pages.
#[cfg(target_os = "linux")]
fn cgroup_file_cache(limit: &std::path::Path) -> u64 {
    let (file, shmem) = match limit.file_name().and_then(|name| name.to_str()) {
        Some("memory.max") => ("file", "shmem"),
        Some("memory.limit_in_bytes") => ("total_cache", "total_shmem"),
        _ => return 0,
    };
    let Ok(stat) = std::fs::read_to_string(limit.with_file_name("memory.stat")) else { return 0 };
    let value = |key: &str| stat.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next()? == key).then(|| fields.next()?.parse::<u64>().ok()).flatten()
    });
    value(file).unwrap_or(0).saturating_sub(value(shmem).unwrap_or(0))
}

#[cfg(target_os = "linux")]
fn linux_available(physical: u64, files: &[std::path::PathBuf]) -> u64 {
    files.iter().fold(physical, |available, limit| {
        let Some(usage) = cgroup_usage_file(limit) else { return available };
        let Some(maximum) = std::fs::read_to_string(limit).ok().and_then(|value| value.trim().parse::<u64>().ok()) else {
            return available; // "max" is unlimited.
        };
        // A finite bound whose usage is unavailable cannot safely fund speculative reads.
        let current = std::fs::read_to_string(usage).ok().and_then(|value| value.trim().parse::<u64>().ok());
        available.min(current.map_or(0, |used| maximum.saturating_sub(used.saturating_sub(cgroup_file_cache(limit)))))
    })
}

#[cfg(test)]
mod paging {
    const GIB: u64 = 1 << 30;

    #[test]
    fn memory_is_short_from_the_upper_mark_until_a_band_above_it() {
        use super::memory_short;
        // 62 GiB: the marks are 3.1 and 4.7 GiB, the band 1.7.
        let memory = 62 * GIB;
        assert!(!memory_short(30 * GIB, memory, false));
        assert!(!memory_short(5 * GIB, memory, false));
        assert!(memory_short(4 * GIB, memory, false));
        // Once short, it stays so up to the band above the upper mark, and not past it.
        assert!(memory_short(6 * GIB, memory, true));
        assert!(!memory_short(7 * GIB, memory, true));
        // Small memory: the marks are 3 and 4 GiB at the least.
        assert!(memory_short(3 * GIB, 16 * GIB, false));
        assert!(!memory_short(4 * GIB, 16 * GIB, false));
        assert!(memory_short(5 * GIB, 16 * GIB, true));
        assert!(!memory_short(5 * GIB + 1, 16 * GIB, true));
    }

    #[test]
    fn the_drive_is_quiet_after_two_seconds_under_the_reads_of_a_busy_one() {
        use super::{quiet_calls, QUIET_CALLS};
        // 6,250 pages in a quarter of a second are 25,000 a second.
        assert_eq!(quiet_calls(5, 6_250, 0.25), 0);
        assert_eq!(quiet_calls(5, 6_249, 0.25), 6);
        // An idle system reads tens of pages a second.
        let mut quiet = 0;
        for _ in 0..QUIET_CALLS - 1 {
            quiet = quiet_calls(quiet, 10, 0.25);
        }
        assert!(quiet < QUIET_CALLS);
        assert!(quiet_calls(quiet, 10, 0.25) >= QUIET_CALLS);
        assert_eq!(quiet_calls(u32::MAX, 0, 0.25), u32::MAX);
    }
}

#[cfg(test)]
mod priority_tests {
    use super::{Lowered, Priority};

    /// The calling thread's memory priority, which Windows' background mode lowers from 5 to 1 (with the CPU and I/O priority).
    #[cfg(windows)]
    fn memory_priority() -> u32 {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadInformation, ThreadMemoryPriority, MEMORY_PRIORITY_INFORMATION};
        let mut information = MEMORY_PRIORITY_INFORMATION { MemoryPriority: 0 };
        // SAFETY: the calling thread's pseudo handle and an initialized structure of the size passed.
        let read = unsafe {
            GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, std::ptr::from_mut(&mut information).cast(),
                                 std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>() as u32)
        };
        assert_ne!(read, 0, "{}", std::io::Error::last_os_error());
        information.MemoryPriority
    }

    /// The calling thread's nice value.
    #[cfg(target_os = "linux")]
    fn nice() -> i32 {
        // SAFETY: the calling thread's own id.
        unsafe { libc::getpriority(libc::PRIO_PROCESS, libc::syscall(libc::SYS_gettid) as libc::id_t) }
    }

    /// Decides: a thread that reads for others keeps its normal memory priority in background mode on Windows (a page it reads in waits in the standby list at
    /// that priority), while the plain background mode lowers it; the memory priority is as it was after the mode ends. Elsewhere it is [`Lowered::begin`].
    #[cfg(windows)]
    #[test]
    fn a_thread_that_reads_for_others_keeps_its_memory_priority() {
        let (before, plain, reading, after, normal) = std::thread::spawn(|| {
            let before = memory_priority();
            let plain = {
                let _held = Lowered::begin(Priority::Background);
                memory_priority()
            };
            let held = Lowered::begin_reading(Priority::Background);
            let reading = memory_priority();
            drop(held);
            let after = memory_priority();
            let normal = {
                let _held = Lowered::begin_reading(Priority::Normal);
                memory_priority()
            };
            (before, plain, reading, after, normal)
        }).join().unwrap();
        assert_eq!(plain, 1, "background mode lowers the memory priority to 1");
        assert_eq!(reading, before, "a thread that reads for others keeps it");
        assert_eq!((after, normal), (before, before), "it is as it was after the mode ends, and the normal priority changes nothing");
    }

    /// Decides: the background priority is the calling thread's alone, for as long as it is held on Windows (ended after) and for the thread's life
    /// on Linux, and the normal priority changes nothing. Each runs on a thread of its own, which ends with the lowering.
    #[test]
    fn the_background_priority_is_the_calling_threads_alone() {
        #[cfg(windows)]
        let before = std::thread::spawn(memory_priority).join().unwrap();
        #[cfg(target_os = "linux")]
        let before = std::thread::spawn(nice).join().unwrap();
        #[cfg(any(windows, target_os = "linux"))]
        {
            let other = std::thread::spawn(|| {
                let _normal = Lowered::begin(Priority::Normal);
                #[cfg(windows)]
                let now = memory_priority();
                #[cfg(target_os = "linux")]
                let now = nice();
                now
            });
            assert_eq!(other.join().unwrap(), before, "the normal priority changes nothing");
            let (sender, receiver) = std::sync::mpsc::channel();
            let (lowered, resume) = (std::sync::mpsc::channel::<()>(), std::sync::mpsc::channel::<()>());
            let lowering = std::thread::spawn(move || {
                let held = Lowered::begin(Priority::Background);
                #[cfg(windows)]
                sender.send(memory_priority()).unwrap();
                #[cfg(target_os = "linux")]
                sender.send(nice() as u32).unwrap();
                lowered.0.send(()).unwrap();
                resume.1.recv().unwrap();
                drop(held);
                #[cfg(windows)]
                return memory_priority();
                #[cfg(target_os = "linux")]
                return nice() as u32;
            });
            lowered.1.recv().unwrap();
            let during = receiver.recv().unwrap();
            // (another thread started meanwhile is as it was made)
            #[cfg(windows)]
            assert_eq!(std::thread::spawn(memory_priority).join().unwrap(), before, "no other thread is lowered");
            #[cfg(target_os = "linux")]
            assert_eq!(std::thread::spawn(nice).join().unwrap(), before, "no other thread is lowered");
            #[cfg(windows)]
            assert!(during < before, "memory priority {during} while held against {before}");
            #[cfg(target_os = "linux")]
            assert_eq!(during, 19);
            resume.0.send(()).unwrap();
            let after = lowering.join().unwrap();
            #[cfg(windows)]
            assert_eq!(after, before, "the background mode ends when it is dropped");
            #[cfg(target_os = "linux")]
            assert_eq!(after, 19, "a thread cannot take its nice value back, and ends with the work");
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = Lowered::begin(Priority::Background);
    }
}

#[cfg(test)]
mod prefetch_tests {
    /// Decides: the read-ahead's room is the commit left less a GiB where that is smaller than the physical memory available (the PC's
    /// first batch above), and the physical memory elsewhere.
    /// Decides: on Windows the memory the engine sizes its host tier and page-locked arenas by is no more than the commit left,
    /// which page-locked memory is charged to; a commit used up reads as almost nothing, never as the "unknown" 0.
    #[test]
    fn the_available_memory_is_no_more_than_the_commit_left() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::within_commit(34 * GIB, 23 * GIB), 23 * GIB);
        assert_eq!(super::within_commit(20 * GIB, 40 * GIB), 20 * GIB);
        assert_eq!(super::within_commit(20 * GIB, 0), 1, "commit used up: almost nothing, not unknown");
        assert_eq!(super::within_commit(0, 0), 0, "the system did not say: unknown");
    }

    #[test]
    fn the_read_ahead_takes_no_more_than_the_commit_left() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::read_ahead_room_of(21 * GIB, Some(4 * GIB)), 3 * GIB);
        assert_eq!(super::read_ahead_room_of(3 * GIB, Some(20 * GIB)), 3 * GIB);
        assert_eq!(super::read_ahead_room_of(21 * GIB, Some(GIB / 2)), 0);
        assert_eq!(super::read_ahead_room_of(21 * GIB, None), 21 * GIB);
    }
    /// Decides: a layer-order pass asks the commit for its rows, an eighth of them for their lock, the copies asked for and the GiB the
    /// read-ahead leaves: the 90,000-token pass's 3.43 GiB of rows with two copies of 1.04 GiB and their quarter-GiB margin, some 7.2 GiB.
    #[test]
    fn a_pass_asks_the_commit_for_its_rows_their_lock_and_its_copies() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::pass_commit_of(8 * GIB, 2 * GIB), 8 * GIB + GIB + 2 * GIB + GIB);
        let wanted = super::pass_commit_of(90_000 * 10_240 * 4, 2 * 1_114_112_000 + (1 << 28));
        assert!((7 * GIB..7 * GIB + GIB / 4).contains(&wanted), "{wanted}");
    }
    /// Decides: a hint on the ranges of a mapped file (a bank's experts, joined or apart, one that is not a whole page, and none at all) is taken and
    /// changes nothing of what the mapping reads.
    #[test]
    fn the_os_is_asked_for_ranges_of_a_mapping_and_the_bytes_stay_what_they_were() {
        let path = std::env::temp_dir().join(format!("straydog-prefetch-{}.bin", std::process::id()));
        let bytes: Vec<u8> = (0..(3 << 20)).map(|at: usize| (at % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: the file is private to this test and stays as written while mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let base = map.as_ptr() as usize;
        super::prefetch(&[]).unwrap();
        super::prefetch(&[(base, 0)]).unwrap();
        super::prefetch(&[(base + 100, 3000), (base + (1 << 20), 1 << 20), (base + (2 << 20) + 4095, 5000)]).unwrap();
        assert_eq!(&map[..], &bytes[..]);
        drop(map);
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #[test]
    fn what_is_held_leaves_an_eighth_of_the_memory_free() {
        use super::{left_free, within_free};
        const GIB: u64 = 1 << 30;
        assert_eq!((left_free(32 * GIB), left_free(62 * GIB)), (4 * GIB, 62 * GIB / 8));
        // 62 GiB with 30 free: the 47 GiB asked becomes what is held and what can go.
        assert_eq!(within_free(47 * GIB, 2 * GIB, 30 * GIB, 62 * GIB), 2 * GIB + 30 * GIB - 62 * GIB / 8);
        assert_eq!(within_free(20 * GIB, 2 * GIB, 30 * GIB, 62 * GIB), 20 * GIB);
        assert_eq!(within_free(47 * GIB, 2 * GIB, GIB, 62 * GIB), 2 * GIB);
        // Between the two marks it stays; under the lower it gives back, down to the least; over the upper it takes more, up to what it wants.
        assert_eq!(super::working_set_limit(47 * GIB, 23 * GIB, 30 * GIB, 4 * GIB, 62 * GIB), 30 * GIB);
        assert_eq!(super::working_set_limit(47 * GIB, 23 * GIB, 30 * GIB, 2 * GIB, 62 * GIB), 32 * GIB - 62 * GIB / 20);
        assert_eq!(super::working_set_limit(47 * GIB, 23 * GIB, 24 * GIB, 0, 62 * GIB), 23 * GIB);
        assert_eq!(super::working_set_limit(47 * GIB, 23 * GIB, 30 * GIB, 10 * GIB, 62 * GIB), 40 * GIB - 62 * GIB / 13);
        assert_eq!(super::working_set_limit(35 * GIB, 23 * GIB, 30 * GIB, 30 * GIB, 62 * GIB), 35 * GIB);
        // Commit bounds the locks where physical memory does not: 34 GiB of commit left, 46 of memory, 4 of VRAM to come.
        assert_eq!(super::lockable_of(46 * GIB, 34 * GIB, 4 * GIB, 62 * GIB), 29 * GIB - 62 * GIB / 8);
        assert_eq!(super::lockable_of(46 * GIB, 3 * GIB, 0, 62 * GIB), 0);
        // Rows held already are not asked for the memory kept free again: with 6 GiB available and 7 of commit left the banks may lock nothing more,
        // the rows what keeps a GiB of the commit; and with half a GiB of commit left, nothing.
        assert_eq!(super::lockable_of(6 * GIB, 7 * GIB, 0, 62 * GIB), 0);
        assert_eq!(super::rows_lockable_of(6 * GIB, 7 * GIB), 6 * GIB);
        assert_eq!(super::rows_lockable_of(46 * GIB, GIB / 2), 0);
        assert_eq!(super::rows_lockable_of(GIB / 2, 30 * GIB), GIB / 2);
        // (6 GiB available and 1.5 GiB of commit left: the lock charges at most an eighth of the rows, so 4 GiB of them)
        assert_eq!(super::rows_lockable_of(6 * GIB, GIB + GIB / 2), 4 * GIB);
    }

    /// Decides: the working set's share is what it was while the process's own memory fits it, and is never under the banks locked in place and that
    /// memory (two RTX 3090s on 128 GiB held 46.8 GiB of page-locked copies under a limit of 49.5 GiB, and paged), within its share of the memory.
    #[test]
    fn the_working_set_is_never_held_under_the_process_s_own_memory() {
        const GIB: u64 = 1 << 30;
        // The share: as it was while the process's own memory is within it (62 GiB: banks 31 GiB, 18 GiB of them locked in place, 13 GiB of its own) ...
        assert_eq!(super::working_set_share(52 * GIB, GIB, 31 * GIB, 18 * GIB, 13 * GIB, 2 * GIB), 34 * GIB);
        // ... and never under it: 128 GiB with every bank a page-locked copy (47 GiB of banks, none in place, 60 GiB of its own) is not held at 50 GiB,
        assert_eq!(super::working_set_share(108 * GIB, GIB, 47 * GIB, 0, 60 * GIB, 2 * GIB), 62 * GIB);
        // nor with every bank locked in place beside 13 GiB of its own; the share of memory still bounds it.
        assert_eq!(super::working_set_share(108 * GIB, GIB, 47 * GIB, 47 * GIB, 13 * GIB, 2 * GIB), 62 * GIB);
        assert_eq!(super::working_set_share(52 * GIB, GIB, 31 * GIB, 0, 60 * GIB, 2 * GIB), 49 * GIB);
    }

    use super::linux_memory;

    const GIB: u64 = 1 << 30;

    /// A /proc/self/cgroup text and a cgroup mount with these limit files, under a directory of
    /// the test's own.
    fn tree(test: &str, cgroup: &str, limits: &[(&str, &str)]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("straydog-cgroup-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("fs")).unwrap();
        std::fs::write(root.join("cgroup"), cgroup).unwrap();
        for (path, limit) in limits {
            let file = root.join("fs").join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, limit).unwrap();
        }
        root
    }

    #[test]
    fn a_containers_limit_at_the_namespace_root_counts() {
        // A container's cgroup namespace: its own cgroup is "/", its limit at the mount's root.
        let root = tree("namespace", "0::/\n", &[("memory.max", "1073741824\n")]);
        assert_eq!(linux_memory(125 * GIB, &root.join("cgroup"), &root.join("fs")), GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_smallest_limit_on_the_way_up_counts() {
        let root = tree("way_up", "0::/a/b\n", &[("a/memory.max", "4294967296"), ("a/b/memory.max", "max"), ("memory.max", "8589934592")]);
        assert_eq!(linux_memory(125 * GIB, &root.join("cgroup"), &root.join("fs")), 4 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_path_outside_the_namespace_falls_back_to_its_root() {
        let root = tree("outside", "0::/../../elsewhere\n", &[("memory.max", "2147483648")]);
        assert_eq!(linux_memory(125 * GIB, &root.join("cgroup"), &root.join("fs")), 2 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cgroup_v1_memory_limits_count() {
        let root = tree("v1", "12:cpu,cpuacct:/x\n5:memory:/docker/abc\n",
                        &[("memory/docker/abc/memory.limit_in_bytes", "3221225472"),
                          ("memory/memory.limit_in_bytes", "9223372036854771712")]);
        assert_eq!(linux_memory(125 * GIB, &root.join("cgroup"), &root.join("fs")), 3 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn no_limits_leave_physical_memory() {
        let root = tree("none", "0::/user.slice/session\n", &[]);
        assert_eq!(linux_memory(125 * GIB, &root.join("cgroup"), &root.join("fs")), 125 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The remaining room, including an ancestor's other processes, bounds speculative reads;
    /// a later plan reads the counters again rather than reusing the first value.
    #[test]
    fn prefetch_uses_current_headroom_at_every_cgroup_level() {
        let root = tree("prefetch_headroom", "0::/a/b\n", &[
            ("a/memory.max", "17179869184"), ("a/memory.current", "16106127360"),
            ("a/b/memory.max", "4294967296"), ("a/b/memory.current", "1073741824"),
            ("memory.max", "max"), ("memory.current", "107374182400"),
        ]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), GIB);
        std::fs::write(root.join("fs/a/memory.current"), (12 * GIB).to_string()).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 3 * GIB);
        assert_eq!(super::linux_available(2 * GIB, &files), 2 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_cache_does_not_reduce_bank_room_but_other_usage_does() {
        let root = tree("prefetch_cache", "0::/\n", &[
            ("memory.max", "34359738368"), ("memory.current", "25769803776"),
            ("memory.stat", "anon 4294967296\nfile 21474836480\nshmem 0\n"),
        ]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), 28 * GIB);
        // More of the same file cached, with no new anonymous allocations: the same room.
        std::fs::write(root.join("fs/memory.current"), (30 * GIB).to_string()).unwrap();
        std::fs::write(root.join("fs/memory.stat"), format!("file {}\n", 26 * GIB)).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 28 * GIB);
        // Eight more GiB of other usage still takes eight GiB from the hint's budget.
        std::fs::write(root.join("fs/memory.current"), (38 * GIB).to_string()).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 20 * GIB);
        assert_eq!(super::linux_available(3 * GIB, &files), 3 * GIB);
        // Shared memory is not clean file cache, even though the file counter includes it.
        std::fs::write(root.join("fs/memory.stat"), format!("file {}\nshmem {}\n", 26 * GIB, 4 * GIB)).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 16 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_cache_is_counted_at_each_ancestor_and_bad_stats_keep_usage_charged() {
        let root = tree("prefetch_cache_parent", "0::/a\n", &[
            ("memory.max", "17179869184"), ("memory.current", "15032385536"), ("memory.stat", "file 4294967296\n"),
            ("a/memory.max", "8589934592"), ("a/memory.current", "7516192768"), ("a/memory.stat", "file 6442450944\n"),
        ]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), 6 * GIB);
        std::fs::write(root.join("fs/memory.stat"), "file invalid\nfile_mapped 99999999999\n").unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 2 * GIB);
        std::fs::remove_file(root.join("fs/memory.stat")).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 2 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn v1_uses_hierarchical_cache_not_the_local_cache() {
        let root = tree("prefetch_cache_v1", "5:memory:/\n", &[
            ("memory/memory.limit_in_bytes", "8589934592"), ("memory/memory.usage_in_bytes", "7516192768"),
            ("memory/memory.stat", "cache 1073741824\ntotal_cache 5368709120\ntotal_shmem 1073741824\n"),
        ]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), 5 * GIB);
        // A missing hierarchical counter cannot be replaced by this cgroup's local cache.
        std::fs::write(root.join("fs/memory/memory.stat"), "cache 5368709120\n").unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_full_or_unreadable_finite_cgroup_funds_no_prefetch() {
        let root = tree("prefetch_full", "0::/\n", &[("memory.max", "1073741824"), ("memory.current", "2147483648")]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), 0);
        std::fs::remove_file(root.join("fs/memory.current")).unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 0);
        std::fs::write(root.join("fs/memory.current"), "unreadable value").unwrap();
        assert_eq!(super::linux_available(100 * GIB, &files), 0);
        std::fs::write(root.join("fs/memory.max"), "max\n").unwrap();
        assert_eq!(super::linux_available(7 * GIB, &files), 7 * GIB);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn v1_prefetch_room_uses_usage_and_the_namespace_root() {
        let root = tree("prefetch_v1", "5:memory:/../../outside\n", &[
            ("memory/memory.limit_in_bytes", "3221225472"), ("memory/memory.usage_in_bytes", "2147483648"),
        ]);
        let files = super::cgroup_limit_files(&root.join("cgroup"), &root.join("fs"));
        assert_eq!(super::linux_available(100 * GIB, &files), GIB);
        std::fs::remove_dir_all(root).unwrap();
    }
}

/// What [`available_bytes`] gives on Windows: the physical memory available, no more than the commit left. 0 stays "unknown" (the
/// system did not say: its callers then apply no limit), so a commit used up gives 1, not 0, and their guards hold.
#[cfg_attr(not(windows), allow(dead_code))]
fn within_commit(physical: u64, commit: u64) -> u64 {
    if physical == 0 { 0 } else { physical.min(commit).max(1) }
}

#[cfg(windows)]
fn windows_available() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: an initialized structure with its length set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 { (status.ullAvailPhys, status.ullAvailPageFile) } else { (0, 0) }
}

/// The physical memory available and the commit the system has left, where the engine can run out of it: Windows charges page-locked memory
/// and device memory to commit.
pub fn commit_left() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        Some(windows_available()).filter(|(_, commit)| *commit > 0)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// With DS41_PROFILE set on Windows: the system's commit left beside this process's own private commit at a step of a start.
/// What the system loses beyond the process's own is charged elsewhere (the display driver's, for device memory).
pub fn commit_note(step: &str) {
    #[cfg(windows)]
    if std::env::var_os("DS41_PROFILE").is_some() {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        // SAFETY: the pseudo handle of this process and an initialized structure with its size set.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        let (physical, commit) = windows_available();
        const GIB: f64 = (1u64 << 30) as f64;
        eprintln!("commit at {step}: {:.2} GiB left, {:.2} private, {:.2} physical left", commit as f64 / GIB,
                  counters.PagefileUsage as f64 / GIB, physical as f64 / GIB);
    }
    #[cfg(not(windows))]
    let _ = step;
}

/// Why the system's page-read counter cannot be used. An unknown sample falls back to free memory, not an assumption that the banks are hot.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageReadError {
    Query(i32),
    Short(u32),
    Layout,
}

#[cfg(any(windows, test))]
fn page_reads_of(status: i32, returned: u32, buffer: &[u64; 64], available: u64) -> Result<u32, PageReadError> {
    if status < 0 { return Err(PageReadError::Query(status)); }
    if returned < 84 { return Err(PageReadError::Short(returned)); }
    let available_pages = available / 4096;
    let reported = buffer[5] >> 32;
    if available_pages == 0 || reported.abs_diff(available_pages) > available_pages / 10 {
        return Err(PageReadError::Layout);
    }
    Ok((buffer[10] & 0xffff_ffff) as u32)
}

/// PageReadCount of SystemPerformanceInformation (all processes). AvailablePages at byte 44 guards the layout before the count at byte 80 is used.
#[cfg(windows)]
fn windows_page_reads(available: u64) -> Result<u32, PageReadError> {
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(class: u32, information: *mut u64, length: u32, returned: *mut u32) -> i32;
    }
    let mut buffer = [0u64; 64];
    let mut returned = 0u32;
    // SAFETY: a buffer of the length given, and a place for the length returned.
    let status = unsafe { NtQuerySystemInformation(2, buffer.as_mut_ptr(), std::mem::size_of_val(&buffer) as u32, &mut returned) };
    page_reads_of(status, returned, &buffer, available)
}

/// Pages a second of the system's reads for page faults from which the drive counts as being read: 25,000 are 100 MB/s, where an idle system
/// reads tens (serving UD-IQ1_M partially resident reads 40,000 on average, in bursts).
#[cfg(any(windows, test))]
const READS_BUSY: f64 = 25_000.0;
/// Observations (250 ms apart) that stay under [`READS_BUSY`] before the drive counts as quiet: two seconds.
#[cfg(any(windows, test))]
const QUIET_CALLS: u32 = 8;

/// The count of calls in a row that read under [`READS_BUSY`], after one that saw `pages` read in `seconds`.
#[cfg(any(windows, test))]
fn quiet_calls(quiet: u32, pages: u32, seconds: f64) -> u32 {
    if f64::from(pages) / seconds >= READS_BUSY { 0 } else { quiet.saturating_add(1) }
}

/// Each observer owns its baseline: a query failure invalidates it, so recovery cannot turn a gap into an idle sample.
#[cfg(any(windows, test))]
#[derive(Default)]
struct PagingObserver {
    last: Option<(std::time::Instant, u32, u32)>,
    #[cfg(windows)]
    error: Option<PageReadError>,
}

#[cfg(any(windows, test))]
impl PagingObserver {
    /// None means the rate is unknown, including the first successful count. It is not a measurement of zero reads.
    fn sample(&mut self, now: std::time::Instant, count: Result<u32, PageReadError>) -> Option<bool> {
        let Ok(count) = count else {
            self.last = None;
            return None;
        };
        let Some((at, before, quiet)) = self.last else {
            self.last = Some((now, count, QUIET_CALLS));
            return None;
        };
        let seconds = now.duration_since(at).as_secs_f64();
        if seconds < 0.1 { return Some(quiet < QUIET_CALLS); }
        let quiet = quiet_calls(quiet, count.wrapping_sub(before), seconds);
        self.last = Some((now, count, quiet));
        Some(quiet < QUIET_CALLS)
    }

    #[cfg(windows)]
    fn observe(&mut self, memory: u64, profile: bool, quota_enabled: bool) {
        let available = windows_available().0;
        let count = windows_page_reads(available);
        let before = self.last;
        let error = count.err();
        if error != self.error {
            if let Some(error) = error {
                eprintln!("Straydog host paging: page-read query unavailable ({error:?}); using free memory until it recovers");
            }
            self.error = error;
        }
        if before.is_none() {
            if let Ok(count) = count {
                eprintln!("Straydog host paging: first page-read sample {count}; rate unknown until the next sample, using free memory");
            }
        }
        let now = std::time::Instant::now();
        let busy = self.sample(now, count);
        let was_paging = PAGING.load(std::sync::atomic::Ordering::Relaxed) != 0;
        let paging = busy.unwrap_or_else(|| memory_short(available, memory, was_paging));
        PAGING.store(u8::from(paging), std::sync::atomic::Ordering::Relaxed);
        if paging != was_paging {
            let gib = available as f64 / (1u64 << 30) as f64;
            if paging {
                eprintln!("Straydog host paging: {gib:.1} GiB available; the CPU's experts are read ahead from now");
            } else {
                eprintln!("Straydog host paging: {gib:.1} GiB available; the CPU's experts are no longer read ahead");
            }
        }
        if profile {
            let rate = before.zip(count.ok()).map(|((at, old, _), new)| (new.wrapping_sub(old), now.duration_since(at).as_secs_f64()));
            eprintln!("Straydog host paging sample: count {count:?}, delta {rate:?}, busy {busy:?}, available {available}, quota_enabled {quota_enabled}, paging {}", u8::from(paging));
        }
    }
}

#[cfg(windows)]
fn windows_working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: the pseudo handle of this process and an initialized structure with its size set.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } != 0 { counters.WorkingSetSize as u64 } else { 0 }
}

/// This process's own memory as the system counts it (private bytes: its commit charge), 0 where the system does not say.
#[cfg(windows)]
fn windows_private() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: the pseudo handle of this process and an initialized structure with its size set.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } != 0 { counters.PagefileUsage as u64 } else { 0 }
}

#[cfg(windows)]
fn windows_memory() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: an initialized structure with its length set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 { status.ullTotalPhys } else { 0 }
}

#[cfg(test)]
mod paging_watch_tests {
    use super::*;
    use std::{cell::RefCell, sync::Arc, time::{Duration, Instant}};

    #[test]
    fn paging_is_observed_before_locks_end_but_the_quota_is_not_set() {
        let watch = Arc::new(WorkingSetWatch::default());
        let seen = RefCell::new(Vec::new());
        let tick = || watch.tick(|| seen.borrow_mut().push("observe"), || seen.borrow_mut().push("quota"));
        tick();
        tick();
        assert_eq!(*seen.borrow(), ["observe", "observe"]);
        watch.allow_quota();
        tick();
        assert_eq!(*seen.borrow(), ["observe", "observe", "observe", "quota"]);
    }

    #[test]
    fn a_first_count_and_a_recovered_query_are_unknown_until_a_second_sample() {
        let mut observer = PagingObserver::default();
        let at = Instant::now();
        assert_eq!(observer.sample(at, Ok(100)), None);
        assert_eq!(observer.sample(at + Duration::from_millis(250), Ok(10_100)), Some(true));
        assert_eq!(observer.sample(at + Duration::from_millis(500), Err(PageReadError::Query(-1))), None);
        assert_eq!(observer.sample(at + Duration::from_millis(750), Ok(10_200)), None);
        assert_eq!(observer.sample(at + Duration::from_secs(1), Ok(10_200)), Some(false));
    }

    #[test]
    fn page_read_samples_reject_failed_short_and_unrecognized_layouts() {
        let mut bytes = [0; 64];
        bytes[5] = 10_000 << 32;
        bytes[10] = 123;
        assert_eq!(page_reads_of(-1, 512, &bytes, 40_960_000), Err(PageReadError::Query(-1)));
        assert_eq!(page_reads_of(0, 80, &bytes, 40_960_000), Err(PageReadError::Short(80)));
        assert_eq!(page_reads_of(0, 512, &bytes, 81_920_000), Err(PageReadError::Layout));
        assert_eq!(page_reads_of(0, 512, &bytes, 40_960_000), Ok(123));
    }

    #[test]
    fn a_busy_observer_stays_on_for_two_seconds_and_handles_counter_wrap() {
        let mut observer = PagingObserver::default();
        let at = Instant::now();
        assert_eq!(observer.sample(at, Ok(u32::MAX - 100)), None);
        assert_eq!(observer.sample(at + Duration::from_millis(250), Ok(10_000)), Some(true));
        for tick in 2..9 {
            assert_eq!(observer.sample(at + Duration::from_millis(tick * 250), Ok(10_000)), Some(true));
        }
        assert_eq!(observer.sample(at + Duration::from_millis(2250), Ok(10_000)), Some(false));
    }
}

#[cfg(test)]
mod fault_read_tests {
    use super::FaultReads;

    /// Decides: Linux's count is read from this process's stat (majflt, past the command's parenthesis), not left out.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_reads_its_major_faults() {
        let before = super::fault_reads().expect("majflt from /proc/self/stat");
        assert!(!before.system);
        assert_eq!(super::fault_reads().unwrap().since(before).1, false);
    }

    /// Decides: a request's pages read back are the counter's difference: Windows's count of every process's is 32 bits and wraps, and
    /// a wrap between a request's two readings is no huge read; Linux's is the process's own and never wraps.
    #[test]
    fn effective_available_distinguishes_unknown_from_zero_headroom_and_orders_thresholds() {
        assert_eq!(super::effective_available_of(0, 0), None, "physical == 0 means unknown");
        assert_eq!(super::effective_available_of(0, 10 << 30), None, "physical == 0 always means unknown");
        assert_eq!(super::effective_available_of(16 << 30, 0), Some(0), "cgroup exhausted is max pressure, not unknown");
        assert_eq!(super::effective_available_of(16 << 30, 5 << 30), Some(5 << 30));
        assert!(super::TEND_FLOOR_BYTES < super::S2_PRESSURE_BYTES);
        assert!(super::S2_PRESSURE_BYTES < super::S2_RECOVER_BYTES);
        assert!(super::S2_RECOVER_BYTES < super::TEND_TARGET_BYTES);
    }

    #[test]
    fn the_pages_read_back_are_the_counters_difference_across_a_wrap() {
        let system = |count: u64| FaultReads { count, system: true };
        assert_eq!(system(1_000_250).since(system(1_000_000)), (250, true));
        assert_eq!(system(5).since(system(u64::from(u32::MAX) - 10)), (16, true));
        let own = |count: u64| FaultReads { count, system: false };
        assert_eq!(own(5_000_000_000).since(own(4_999_999_000)), (1000, false));
        assert_eq!(own(3).since(own(7)), (0, false));
    }
}

#[cfg(test)]
mod memory_note_tests {
    /// What a start logs of the machine's memory, from the kernel's own words.
    #[test]
    fn memory_and_reclaim_read_from_the_kernels_text() {
        let meminfo = "MemTotal:       131260900 kB\nMemFree:          775568 kB\nMemAvailable:   17279888 kB\nBuffers:           19288 kB\nCached:         83370720 kB\nSwapCached:  1000 kB\nSwapTotal:       8388604 kB\nSwapFree:        6990000 kB\n";
        assert_eq!(super::meminfo_note(meminfo), "free 0.8 GB, file cache 85.4 GB, available 17.7 GB, swap in use 1.4 GB");
        assert_eq!(super::meminfo_note("MemFree: 1 kB\n"), "not known", "a field missing is not a zero");
        let vmstat = "pgscan_kswapd 10\npgscan_direct 3800\npgscan_direct_throttle 0\npswpin 5\npswpout 350\npgmajfault 2360\n";
        assert_eq!(super::vmstat_counts(vmstat), [3800, 350, 2360], "pgscan_direct is not pgscan_direct_throttle");
        assert_eq!(super::reclaim_note([800, 50, 360], [3800, 350, 2360]),
                   "3000 pages scanned for programs that wanted memory, 300 moved to swap, 2000 faults read from the drive");
    }
}
