use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Persistent low-latency fork/join thread pool.
///
/// Workers spin through the short gaps between inference operators before
/// parking on a condition variable. Hot dispatch state and parking state are
/// kept on separate cache lines so spinning workers do not invalidate the
/// dispatcher's synchronization words.
#[repr(align(64))]
struct Completion(AtomicUsize);

#[repr(align(64))]
struct HotState {
    gen: AtomicUsize,
    stop: AtomicBool,
    // Seqlock-protected task description. The generation inside the
    // description is validated by workers so a skipped generation can never
    // be paired with a newer task pointer.
    task_seq: AtomicUsize,
    task_gen: AtomicUsize,
    task_active: AtomicUsize,
    task_fn: AtomicUsize,
    task_ctx: AtomicUsize,
}

#[repr(align(64))]
struct ParkState {
    sleeping: AtomicUsize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

struct Shared {
    hot: HotState,
    park: ParkState,
    // Each worker publishes completion without writing another worker's line.
    completed: Box<[Completion]>,
}

pub struct ThreadPool {
    n_threads: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    submit_mu: Mutex<()>,
}

struct Task<'a, F: ?Sized> {
    total: usize,
    active: usize,
    f: &'a F,
}

unsafe fn trampoline<F>(ctx: *mut c_void, tid: usize)
where
    F: Fn(usize, usize) + Sync + ?Sized,
{
    let task = unsafe { &*(ctx as *const Task<'_, F>) };
    if tid >= task.active {
        return;
    }
    let chunk = task.total / task.active;
    let extra = task.total % task.active;
    let start = tid * chunk + tid.min(extra);
    let len = chunk + usize::from(tid < extra);
    (task.f)(start, start + len);
}

impl Shared {
    const SPIN_WINDOW: Duration = Duration::from_millis(2);
    const SPIN_BATCH: usize = 4096;

    fn new(workers: usize) -> Self {
        Self {
            hot: HotState {
                gen: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                task_seq: AtomicUsize::new(0),
                task_gen: AtomicUsize::new(0),
                task_active: AtomicUsize::new(0),
                task_fn: AtomicUsize::new(0),
                task_ctx: AtomicUsize::new(0),
            },
            park: ParkState {
                sleeping: AtomicUsize::new(0),
                park_mu: Mutex::new(()),
                park_cv: Condvar::new(),
            },
            completed: (0..workers)
                .map(|_| Completion(AtomicUsize::new(0)))
                .collect(),
        }
    }

    #[inline]
    fn cpu_relax() {
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_pause();
        #[cfg(not(target_arch = "x86_64"))]
        std::thread::yield_now();
    }

    /// Wait for a generation change. Inference operators are separated by
    /// microseconds, not milliseconds, so a generous pause loop keeps the
    /// pool entirely off the futex path during a decode burst. Workers still
    /// park cleanly after approximately two milliseconds of real idleness.
    fn wait_for_work(&self, seen: usize) -> usize {
        let mut cur = self.hot.gen.load(Ordering::Acquire);
        if cur != seen {
            return cur;
        }
        let spin_start = Instant::now();
        loop {
            for _ in 0..Self::SPIN_BATCH {
                Self::cpu_relax();
                cur = self.hot.gen.load(Ordering::Acquire);
                if cur != seen || self.hot.stop.load(Ordering::Acquire) {
                    return cur;
                }
            }
            if spin_start.elapsed() >= Self::SPIN_WINDOW {
                break;
            }
        }

        self.park.sleeping.fetch_add(1, Ordering::SeqCst);
        {
            let mut guard = self
                .park
                .park_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while self.hot.gen.load(Ordering::SeqCst) == seen
                && !self.hot.stop.load(Ordering::Acquire)
            {
                guard = self
                    .park
                    .park_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        self.park.sleeping.fetch_sub(1, Ordering::AcqRel);
        self.hot.gen.load(Ordering::Acquire)
    }

    /// Read a consistent task description for exactly the generation the
    /// worker observed. If publication advanced underneath a very late worker,
    /// the mismatch is retried as a newer generation instead of dereferencing
    /// a stale stack closure.
    fn task_snapshot(&self, gen: usize) -> Option<(usize, usize, *mut c_void)> {
        loop {
            let seq0 = self.hot.task_seq.load(Ordering::Acquire);
            if seq0 & 1 != 0 {
                Self::cpu_relax();
                continue;
            }
            let task_gen = self.hot.task_gen.load(Ordering::Relaxed);
            let active = self.hot.task_active.load(Ordering::Relaxed);
            let fn_bits = self.hot.task_fn.load(Ordering::Relaxed);
            let ctx = self.hot.task_ctx.load(Ordering::Relaxed) as *mut c_void;
            let seq1 = self.hot.task_seq.load(Ordering::Acquire);
            if seq0 == seq1 {
                return (task_gen == gen).then_some((active, fn_bits, ctx));
            }
            Self::cpu_relax();
        }
    }

    fn worker_loop(self: &Arc<Self>, tid: usize) {
        let done = &self.completed[tid - 1].0;
        let mut seen = 0usize;
        loop {
            let cur = self.wait_for_work(seen);
            if self.hot.stop.load(Ordering::Acquire) {
                return;
            }
            if cur == seen {
                continue;
            }
            let Some((active, fn_bits, ctx)) = self.task_snapshot(cur) else {
                continue;
            };
            seen = cur;
            if tid >= active {
                continue;
            }

            let f: unsafe fn(*mut c_void, usize) = unsafe { std::mem::transmute(fn_bits) };
            unsafe { f(ctx, tid) };
            done.store(cur, Ordering::Release);
        }
    }
}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let n = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| (n.get() / 2).max(1))
                .unwrap_or(4)
        } else {
            num_threads.max(1)
        };
        let shared = Arc::new(Shared::new(n - 1));
        let mut workers = Vec::new();
        if n > 1 {
            workers.reserve(n - 1);
            for tid in 1..n {
                let sh = Arc::clone(&shared);
                workers.push(std::thread::spawn(move || sh.worker_loop(tid)));
            }
        }
        Self {
            n_threads: n,
            shared,
            workers,
            submit_mu: Mutex::new(()),
        }
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `fn(start, end)` over `[0, total)` partitioned approximately evenly.
    /// This function blocks until every worker partition has completed, so the
    /// type-erased task never outlives the caller's closure.
    pub fn parallel_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.parallel_for_active(total, self.n_threads, f);
    }

    pub fn parallel_for_active<F>(&self, total: usize, max_active: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        if self.n_threads <= 1 || total <= 1 || max_active <= 1 {
            f(0, total);
            return;
        }

        if crate::cpu_profile::active() {
            let start = std::time::Instant::now();
            let longest = std::sync::atomic::AtomicU64::new(0);
            self.dispatch(total, max_active, &|a, b| {
                let start = std::time::Instant::now();
                f(a, b);
                longest.fetch_max(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            });
            crate::cpu_profile::add(
                "Thread pool overhead",
                start
                    .elapsed()
                    .saturating_sub(std::time::Duration::from_nanos(
                        longest.load(Ordering::Relaxed),
                    )),
            );
        } else {
            self.dispatch(total, max_active, &f);
        }
    }

    fn dispatch<F>(&self, total: usize, max_active: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        // The pool itself is a single-submit fork/join device. This mutex is
        // uncontended in inference and only prevents concurrent API misuse.
        let _submit = self.submit_mu.lock().unwrap_or_else(|e| e.into_inner());
        let active = self.n_threads.min(max_active).min(total);
        let task = Task { total, active, f };

        // The submit mutex makes this the only writer. Publish the task inside
        // a seqlock before releasing the generation, so a worker either sees a
        // complete description for this generation or detects the mismatch.
        let gen = self.shared.hot.gen.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.hot.task_seq.fetch_add(1, Ordering::AcqRel);
        self.shared
            .hot
            .task_ctx
            .store((&task as *const Task<'_, F>) as usize, Ordering::Relaxed);
        self.shared
            .hot
            .task_fn
            .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
        self.shared.hot.task_active.store(active, Ordering::Relaxed);
        self.shared.hot.task_gen.store(gen, Ordering::Relaxed);
        self.shared.hot.task_seq.fetch_add(1, Ordering::Release);
        self.shared.hot.gen.store(gen, Ordering::SeqCst);

        // Pair the generation publication with sleeper registration so a
        // worker entering the condvar cannot miss this dispatch.
        if self.shared.park.sleeping.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .park
                .park_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.park.park_cv.notify_all();
        }

        unsafe { trampoline::<F>((&task as *const Task<'_, F>) as *mut c_void, 0) };
        for done in &self.shared.completed[..active - 1] {
            while done.0.load(Ordering::Acquire) != gen {
                Shared::cpu_relax();
            }
        }
    }

    /// Execute `fn(start_row, end_row, out_chunk)` over disjoint contiguous row
    /// ranges. The mutable chunks are non-overlapping by construction.
    pub fn parallel_rows<T, F>(&self, total: usize, out: &mut [T], f: F)
    where
        T: Send,
        F: Fn(usize, usize, &mut [T]) + Sync,
    {
        self.parallel_rows_active(total, self.n_threads, out, f);
    }

    pub fn parallel_rows_active<T, F>(&self, total: usize, max_active: usize, out: &mut [T], f: F)
    where
        T: Send,
        F: Fn(usize, usize, &mut [T]) + Sync,
    {
        assert!(out.len() >= total, "output slice shorter than row count");
        if total == 0 {
            return;
        }
        let base = out.as_mut_ptr() as usize;
        let f_ref = &f;
        self.parallel_for_active(total, max_active, move |start, end| {
            let chunk =
                unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(start), end - start) };
            f_ref(start, end, chunk);
        });
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let _guard = self
                .shared
                .park
                .park_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.hot.stop.store(true, Ordering::Release);
            self.shared.hot.gen.fetch_add(1, Ordering::AcqRel);
        }
        self.shared.park.park_cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Default for ThreadPool {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_workers_do_not_complete_or_run_tasks() {
        let pool = ThreadPool::new(4);
        let seen = AtomicUsize::new(0);
        pool.parallel_for_active(16, 2, |start, end| {
            assert!(start < end);
            seen.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), 16);
        let gen = pool.shared.hot.gen.load(Ordering::Acquire);
        assert_eq!(pool.shared.completed[0].0.load(Ordering::Acquire), gen);
        assert_eq!(pool.shared.completed[1].0.load(Ordering::Acquire), 0);
        assert_eq!(pool.shared.completed[2].0.load(Ordering::Acquire), 0);
    }

    #[test]
    fn varying_max_active_stress_covers_ranges_exactly_once() {
        use std::sync::atomic::AtomicU64;

        let pool = ThreadPool::new(5);
        for total in 1..=32usize {
            for max_active in 0..=8 {
                let bits = AtomicU64::new(0);
                for _ in 0..5 {
                    bits.store(0, Ordering::Relaxed);
                    pool.parallel_for_active(total, max_active, |start, end| {
                        assert!(start < end && end <= total);
                        for i in start..end {
                            let old = bits.fetch_or(1 << i, Ordering::Relaxed);
                            assert_eq!((old >> i) & 1, 0, "range element visited twice");
                        }
                    });
                    assert_eq!(bits.load(Ordering::Relaxed), (1u64 << total) - 1);
                }
            }
        }
    }

    #[test]
    fn rapid_burst_after_idle_park_remains_correct() {
        let pool = ThreadPool::new(4);
        let sum = AtomicUsize::new(0);
        pool.parallel_for(64, |start, end| {
            sum.fetch_add(end - start, Ordering::Relaxed);
        });
        std::thread::sleep(Duration::from_millis(5));
        for _ in 0..100 {
            sum.store(0, Ordering::Relaxed);
            pool.parallel_for(64, |start, end| {
                sum.fetch_add(end - start, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 64);
        }
    }
}
