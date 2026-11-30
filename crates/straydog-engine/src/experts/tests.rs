use std::fs::File;
use std::sync::{Condvar, Mutex};

use super::*;

#[cfg(test)]
mod reader_tests {
    use super::*;
    use std::io::Write;
    use std::time::Duration;

    fn file() -> (std::path::PathBuf, Arc<File>) {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!("straydog-reader-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        File::create(&path).unwrap().write_all(&vec![7u8; ALIGN]).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        (path, file)
    }

    fn job(file: &Arc<File>, target: &mut [u8], done: &Sender<(usize, Chunk, Landed)>, slot: usize,
           head: bool, verifier: Option<Verifier>) -> ReadJob {
        ReadJob { file: file.clone(), offset: 0, len: target.len() as u64, target: HostPointer(target.as_mut_ptr()),
            verifier: verifier.map(|verify| (verify, 0)), done: done.clone(), slot,
            chunk: Chunk { host: 0, vram: 0, bytes: target.len() as u64, head }, latency: false, cancelled: Arc::new(AtomicBool::new(false)) }
    }

    /// A direct read ends at the file's end, whether inside a block (the file's tail) or on a block boundary, and leaves the rest of the
    /// target zero, as it did with std's `seek_read`.
    #[cfg(windows)]
    #[test]
    fn a_direct_read_past_the_files_end_leaves_the_rest_zero() {
        for size in [3 * ALIGN + 100, 3 * ALIGN] {
            let path = std::env::temp_dir().join(format!("straydog-reader-end-{}-{size}", std::process::id()));
            let data: Vec<u8> = (0..size).map(|index| (index % 251) as u8 + 1).collect();
            File::create(&path).unwrap().write_all(&data).unwrap();
            let file = File::open(&path).unwrap();
            let direct = storage::direct(&file).expect("a direct handle");
            for (offset, blocks) in [(ALIGN, 3), (2 * ALIGN, 2), (3 * ALIGN, 1), (0, 4)] {
                let mut target = storage::Buffer::new(blocks * ALIGN);
                target.as_mut_slice().fill(9);
                read_fully(&direct, offset as u64, target.as_mut_slice()).unwrap();
                let expected: Vec<u8> = (offset..offset + blocks * ALIGN).map(|index| data.get(index).copied().unwrap_or(0)).collect();
                assert!(target.as_slice() == &expected[..], "{blocks} blocks at {offset} of {size} bytes");
            }
            drop((direct, file));
            std::fs::remove_file(&path).unwrap();
        }
    }

    struct Unblock(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Unblock {
        fn drop(&mut self) { *self.0.0.lock().unwrap() = true; self.0.1.notify_all(); }
    }

    #[test]
    fn admission_returns_before_verification() {
        let (path, file) = file();
        let mut targets = [vec![0u8; ALIGN], vec![0u8; ALIGN]];
        let reader = Reader::bounded(2, 1, true);
        let blocked = Arc::new((Mutex::new(false), Condvar::new()));
        let unblock = Unblock(blocked.clone());
        let (entered, entries) = channel();
        let verifier: Verifier = Arc::new(move |_, _, data| {
            assert!(data.iter().all(|&byte| byte == 7));
            entered.send(()).unwrap();
            let mut open = blocked.0.lock().unwrap();
            while !*open { open = blocked.1.wait(open).unwrap(); }
            Ok(())
        });
        let (done, results) = channel();
        let jobs = targets.iter_mut().enumerate().map(|(i, target)| job(&file, target, &done, i, true, Some(verifier.clone()))).collect();
        reader.submit(jobs, true);
        // Both workers must reach verification even with just one data-read admission.
        let first = entries.recv_timeout(Duration::from_secs(3));
        let second = entries.recv_timeout(Duration::from_secs(3));
        drop(unblock);
        let completed: Vec<_> = (0..2).map(|_| results.recv_timeout(Duration::from_secs(3))).collect();
        drop(reader);
        assert!(first.is_ok() && second.is_ok(), "verification held the only data-read permit");
        assert!(completed.iter().all(|r| matches!(r, Ok((_, _, Landed::Read)))));
        assert!(targets.iter().flatten().all(|&byte| byte == 7));
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unadmitted_background_does_not_bypass_urgent_or_starve_tails() {
        let (path, file) = file();
        let mut targets = [vec![0u8; ALIGN], vec![0u8; ALIGN], vec![0u8; ALIGN], vec![0u8; ALIGN]];
        let reader = Reader::bounded(1, 1, true);
        // Represent a data call already occupying the admission. Workers must not dequeue yet.
        reader.queue.0.lock().unwrap().reading = 1;
        let held = ReadPermit(reader.queue.clone());
        let (done, results) = channel();
        let [background, tail, head, another_head] = &mut targets;
        reader.submit(vec![job(&file, background, &done, 0, true, None)], false);
        reader.submit(vec![job(&file, tail, &done, 1, false, None), job(&file, head, &done, 2, true, None),
                           job(&file, another_head, &done, 3, true, None)], true);
        let premature = results.recv_timeout(Duration::from_millis(50));
        drop(held);
        let order: Vec<_> = (0..4).map(|_| results.recv_timeout(Duration::from_secs(3))).collect();
        drop(reader);
        assert!(premature.is_err(), "a data read bypassed the admission bound");
        let slots: Vec<_> = order.into_iter().map(|r| r.unwrap().0).collect();
        assert_eq!(slots, [2, 1, 3, 0], "urgent head first, tail progress, then background");
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn latency_bypasses_full_bulk_admission_without_returning_a_permit() {
        let (path, file) = file();
        let mut target = vec![0u8; ALIGN];
        let reader = Reader::bounded(1, 1, true);
        reader.queue.0.lock().unwrap().reading = 1;
        let held_bulk = ReadPermit(reader.queue.clone());
        let (done, results) = channel();
        let mut demand = job(&file, &mut target, &done, 0, true, None);
        demand.latency = true;
        reader.submit(vec![demand], true);
        let completed = results.recv_timeout(Duration::from_secs(3));
        let reading_after_demand = reader.queue.0.lock().unwrap().reading;
        drop(held_bulk);
        drop(reader);
        assert!(matches!(completed, Ok((_, _, Landed::Read))), "latency demand waited for a bulk permit");
        assert_eq!(reading_after_demand, 1, "an exempt job returned a bulk permit it never acquired");
        drop(file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn failed_cancelled_and_panicked_reads_return_their_admission() {
        let (path, file) = file();
        let mut targets = [vec![0u8; ALIGN], vec![0u8; ALIGN], vec![0u8; ALIGN], vec![0u8; ALIGN]];
        let reader = Reader::bounded(1, 1, true);
        let (done, results) = channel();
        let mut jobs = Vec::new();
        let verifiers: [Option<Verifier>; 4] = [None, Some(Arc::new(|_, _, _| Err("bad proof".into()))),
            Some(Arc::new(|_, _, _| panic!("expected verifier panic"))), None];
        for (i, (target, verifier)) in targets.iter_mut().zip(verifiers).enumerate() {
            let read = job(&file, target, &done, i, true, verifier);
            if i == 0 { read.cancelled.store(true, Ordering::Relaxed); }
            jobs.push(read);
        }
        reader.submit(jobs, true);
        let completed: Vec<_> = (0..4).map(|_| results.recv_timeout(Duration::from_secs(3))).collect();
        drop(reader);
        let completed: Vec<_> = completed.into_iter().map(|r| r.unwrap().2).collect();
        assert!(matches!(completed[0], Landed::Skipped));
        assert!(matches!(&completed[1], Landed::Failed(message) if message.contains("bad proof")));
        assert!(matches!(&completed[2], Landed::Failed(message) if message.contains("panicked")));
        assert!(matches!(completed[3], Landed::Read));
        drop(file);
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
mod warm_tests {
    use super::*;

    /// A saved state fits stores of other capacities: per class the most recent VRAM entries
    /// its slots take, the rest of VRAM's ahead of the host list's own for the host slots, the
    /// most recent of those; layers no store holds dropped; each list in its order.
    #[test]
    fn a_warm_up_fits_the_slots_as_placed_now() {
        // layers 0 and 1 in class 0, layer 2 in class 1, layer 3 without routed experts
        let class_of = [Some(0), Some(0), Some(1), None];
        let vram = [(0, 1), (2, 1), (0, 2), (1, 3), (3, 9), (2, 2)];
        let host = [(0, 7), (2, 7), (1, 8), (2, 8)];
        // class 0: one VRAM slot, two host slots; class 1: two VRAM slots, one host slot
        let (fit_vram, fit_host) = fit_warm(&class_of, &[(1, 2), (2, 1)], &vram, &host);
        assert_eq!(fit_vram, [(2, 1), (1, 3), (2, 2)]);
        // class 0's two host slots: the VRAM entries it had no slot for, newest first ((0, 2),
        // (0, 1)); class 1's one: its newest host entry (2, 8)
        assert_eq!(fit_host, [(2, 8), (0, 1), (0, 2)]);
        // larger stores take everything
        let (all_vram, all_host) = fit_warm(&class_of, &[(9, 9), (9, 9)], &vram, &host);
        assert_eq!(all_vram, [(0, 1), (2, 1), (0, 2), (1, 3), (2, 2)]);
        assert_eq!(all_host, host);
    }

    /// A warm-up's progress in an engine's own entries maps back to the lists it was given.
    #[test]
    fn a_warm_up_step_goes_up_to_the_first_entry_not_taken() {
        let keys = [(0, 1), (5, 1), (0, 2), (5, 2), (0, 3)];
        let (mine, at) = select(&keys, |layer, _| layer == 0);
        assert_eq!((mine, at.clone()), (vec![(0, 1), (0, 2), (0, 3)], vec![0, 2, 4]));
        assert_eq!(taken_up_to(0, &at, keys.len()), 0);
        assert_eq!(taken_up_to(1, &at, keys.len()), 2);
        assert_eq!(taken_up_to(3, &at, keys.len()), 5);
    }
}

#[cfg(test)]
mod copied_reader_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct Fixture { file: Arc<File>, path: std::path::PathBuf, tree: std::path::PathBuf, data: Vec<u8>, verifier: Verifier }
    impl Fixture {
        fn new() -> Self {
            let id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("straydog-copied-reader-{}-{id}", std::process::id()));
            let tree = path.with_extension("tree");
            let data: Vec<u8> = (0..(11 << 20) + 321).map(|at| (at * 31 % 253) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            let file = Arc::new(storage::reader(&File::open(&path).unwrap()).unwrap());
            let digest = crate::verity::build(&file, &tree, &|_| {}).unwrap();
            let check = crate::verity::Verifier::open(&tree, data.len() as u64, &digest, 4 << 20).unwrap();
            let verifier: Verifier = Arc::new(move |_, at, bytes| check.verify(at, bytes));
            Self { file, path, tree, data, verifier }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
            let _ = std::fs::remove_file(&self.tree);
        }
    }

    #[test]
    fn copied_ranges_verify_their_own_bytes_including_the_last_partial_block() {
        let fixture = Fixture::new();
        let reader = Reader::new(8);
        let mut first = storage::Buffer::new(5 << 20);
        let offset = 7 << 20;
        let tail = fixture.data.len() - offset;
        let mut last = storage::Buffer::new(tail.next_multiple_of(ALIGN));
        let mut ranges = [
            VerifiedRead { file: fixture.file.clone(), file_index: 0, offset: 0,
                target: first.as_mut_slice(), verifier: fixture.verifier.clone() },
            VerifiedRead { file: fixture.file.clone(), file_index: 0, offset: offset as u64,
                target: last.as_mut_slice(), verifier: fixture.verifier.clone() },
        ];
        reader.read_verified(&mut ranges).unwrap();
        assert_eq!(first.as_slice(), &fixture.data[..5 << 20]);
        assert_eq!(&last.as_slice()[..tail], &fixture.data[offset..]);
        assert!(last.as_slice()[tail..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn a_bad_copy_is_refused_and_the_same_pool_and_buffer_can_read_again() {
        let fixture = Fixture::new();
        let reader = Reader::new(8);
        let mut buffer = storage::Buffer::new(fixture.data.len().next_multiple_of(ALIGN));
        let mut bad = fixture.data.clone();
        bad[(4 << 20) + 4095] ^= 1;
        std::fs::write(&fixture.path, &bad).unwrap();
        let read = |buffer: &mut storage::Buffer| reader.read_verified(&mut [VerifiedRead {
            file: fixture.file.clone(), file_index: 0, offset: 0,
            target: buffer.as_mut_slice(), verifier: fixture.verifier.clone(),
        }]);
        assert!(read(&mut buffer).unwrap_err().contains("does not verify"));
        std::fs::write(&fixture.path, &fixture.data).unwrap();
        read(&mut buffer).unwrap();
        assert_eq!(&buffer.as_slice()[..fixture.data.len()], &fixture.data);
    }

    #[test]
    fn a_failure_waits_for_other_inflight_reads_before_releasing_the_borrow() {
        let fixture = Fixture::new();
        let reader = Reader::new(2);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let active = Arc::new(AtomicUsize::new(0));
        let (seen, gate) = (active.clone(), barrier.clone());
        let check: Verifier = Arc::new(move |_, offset, _| {
            seen.fetch_add(1, Ordering::SeqCst);
            gate.wait();
            if offset != 0 { std::thread::sleep(std::time::Duration::from_millis(25)); }
            seen.fetch_sub(1, Ordering::SeqCst);
            if offset == 0 { Err("deliberate verification refusal".into()) } else { Ok(()) }
        });
        let mut buffer = storage::Buffer::new(8 << 20);
        // (in pieces of 4 MiB: two of the 8 MiB, which the barrier holds in their checks at once)
        let result = reader.read_verified_in(&mut [VerifiedRead { file: fixture.file.clone(), file_index: 0, offset: 0,
            target: buffer.as_mut_slice(), verifier: check }], 4 << 20);
        assert!(result.unwrap_err().contains("deliberate verification refusal"));
        assert_eq!(active.load(Ordering::SeqCst), 0, "a job outlived the borrowed destination");
    }
}

#[cfg(test)]
mod quota_read_tests {
    use super::read_expert_in_ways;
    use crate::storage::ALIGN;

    /// Decides: an expert read the working-set quota refuses (1453) is read again in direct pieces, and what a refused piece leaves through the page
    /// cache, with every byte where it belongs; any other error ends it at once (the request fails as before).
    #[test]
    fn a_refused_expert_read_goes_on_in_pieces_and_then_through_the_page_cache() {
        let refused = |error: &std::io::Error| error.raw_os_error() == Some(1453);
        let quota = || std::io::Error::from_raw_os_error(1453);
        let offset = 4 * ALIGN as u64;
        let bytes = 8 * ALIGN;
        let source: Vec<u8> = (0..offset as usize + bytes).map(|at| (at * 13 % 251) as u8).collect();
        let run = |fail: &dyn Fn(usize, bool) -> Option<std::io::Error>| {
            let mut target = vec![0u8; bytes];
            let mut calls: Vec<(bool, u64, usize)> = Vec::new();
            let result = read_expert_in_ways(offset, &mut target, refused, &mut |cached, at, span| {
                let number = calls.len();
                calls.push((cached, at, span.len()));
                if let Some(error) = fail(number, cached) { return Err(error); }
                span.copy_from_slice(&source[at as usize..at as usize + span.len()]);
                Ok(())
            });
            (result, calls, target)
        };
        let whole = &source[offset as usize..];
        // not refused: one direct read
        let (result, calls, target) = run(&|_, _| None);
        assert!(result.is_ok());
        assert_eq!(calls, [(false, offset, bytes)]);
        assert_eq!(target, whole);
        // the whole refused: four direct pieces of a quarter
        let (result, calls, target) = run(&|number, _| (number == 0).then(quota));
        assert!(result.is_ok());
        assert_eq!(calls.len(), 5);
        assert!(calls[1..].iter().all(|(cached, _, len)| !cached && *len == 2 * ALIGN));
        assert_eq!(target, whole);
        // a piece refused too: the rest through the page cache from where the pieces got to
        let (result, calls, target) = run(&|number, cached| (!cached && (number == 0 || number == 2)).then(quota));
        assert!(result.is_ok());
        assert_eq!(calls.last(), Some(&(true, offset + 2 * ALIGN as u64, 6 * ALIGN)));
        assert_eq!(target, whole);
        // another error: at once, no other way tried
        let (result, calls, _) = run(&|_, _| Some(std::io::Error::from_raw_os_error(5)));
        assert_eq!(result.unwrap_err().raw_os_error(), Some(5));
        assert_eq!(calls.len(), 1);
    }
}
