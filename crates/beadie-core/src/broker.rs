// broker.rs — Background compilation broker.
//
// A dedicated OS thread drains a bounded work queue, calling user-supplied
// compile closures and installing results into beads — entirely off the
// interpreter thread. The queue hands out the hottest bead first (see queue.rs).
//
// ## Single-shot vs batched
//
// Backends with `JITModule`-style finalization (Cranelift, LLVM ORC, custom
// MIR pipelines) pay a fixed cost per `finalize_definitions()` call. To
// amortize this across many small functions, the broker can run in *batched*
// mode: drain up to `batch_limit` jobs without blocking, stage each via the
// user closure, then call a single user-provided `flush` once before
// resolving entry pointers.
//
// The single-shot path remains the default and is unchanged. Construct
// with [`Broker::with_batching`] to opt in.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
};

use log::{debug, info, warn};

use crate::bead::Bead;
use crate::osr::OsrEntry;
use crate::queue::{JobQueue, PushError};

// ─────────────────────────────────────────────────────────────────────────────
// Public type aliases
// ─────────────────────────────────────────────────────────────────────────────

/// Outcome of a compile closure.
///
/// - [`CompileOutcome::Ready`] — code is ready immediately; the broker
///   installs the pointer at once. This is the only variant produced by
///   single-shot backends (Cranelift's one-finalize-per-function path,
///   any backend that synchronously returns a *mut () from `compile()`).
///
/// - [`CompileOutcome::Deferred`] — the backend has *staged* the compile
///   (e.g., called `module.declare_function()` + `module.define_function()`
///   on a shared `JITModule`) but hasn't finalised yet. The carried
///   resolver closure is invoked by the broker *after* its batched flush
///   runs, and returns the now-resolved entry pointer.
///
/// Batched backends combine `Deferred` with [`Broker::with_batching`]'s
/// `flush` callback so one expensive `finalize_definitions()` (or LLVM
/// `ExecutionSession::commit()`, etc.) covers many staged compiles.
pub enum CompileOutcome {
    /// Entry pointer is ready; install immediately.
    Ready(*mut ()),
    /// Compile is staged. The resolver runs after the broker's per-batch
    /// flush hook and returns the entry pointer for this specific bead.
    Deferred(ResolverFn),
}

// SAFETY: CompileOutcome carries raw pointers managed by the runtime's JIT.
// Beadie never dereferences them; the runtime guarantees they remain valid.
unsafe impl Send for CompileOutcome {}

/// Resolver closure that yields the entry pointer for a previously-staged
/// compile after the broker calls the batch flush hook.
pub type ResolverFn = Box<dyn FnOnce() -> *mut () + Send + 'static>;

/// Per-batch flush callback. The broker invokes this once per drain cycle,
/// between staging closures (which may return [`CompileOutcome::Deferred`])
/// and resolver invocation. Typically wraps a backend's
/// `module.finalize_definitions()` or equivalent.
pub type FlushFn = Arc<dyn Fn() + Send + Sync + 'static>;

/// A compile closure.
///
/// Receives the bead (so it can call `bead.core_handle()` at any time during
/// compilation — always getting the GC-updated pointer). Returns a pointer to
/// the compiled native code, or null on failure.
///
/// ## Lifetime
/// The closure must be `'static` because it is sent to the broker thread.
/// Capture resources via `Arc` or move them in.
///
/// ## GC safety
/// The runtime is responsible for ensuring the core remains accessible (pinned,
/// rooted, or handle-stable) for the duration of the compile closure.
/// If the core is moved, call `bead.update_core(new_ptr)` — the closure will
/// see the updated pointer on the next `bead.core_handle()` read.
/// If the core is destroyed, call `bead.invalidate()` — the broker will
/// detect it and discard the result.
pub type CompileFn = Box<dyn FnOnce(&Arc<Bead>) -> *mut () + Send + 'static>;

/// Result of an OSR-aware compile: a normal entry point plus zero or more
/// OSR entry points (one per hot loop header emitted by the JIT).
pub struct OsrCompileResult {
    pub entry: *mut (),
    pub osr: Vec<OsrEntry>,
}

// SAFETY: OsrCompileResult carries raw pointers managed by the runtime's JIT.
// Beadie never dereferences them; the runtime guarantees they remain valid.
unsafe impl Send for OsrCompileResult {}

type OsrCompileFn = Box<dyn FnOnce(&Arc<Bead>) -> OsrCompileResult + Send + 'static>;

// ─────────────────────────────────────────────────────────────────────────────
// Internal message
// ─────────────────────────────────────────────────────────────────────────────

/// Closure variant used by batched submissions. Returns a [`CompileOutcome`]
/// so the broker can either install at once or defer until a flush.
pub type CompileOutcomeFn = Box<dyn FnOnce(&Arc<Bead>) -> CompileOutcome + Send + 'static>;

enum Job {
    Simple(CompileFn),
    Outcome(CompileOutcomeFn),
    WithOsr(OsrCompileFn),
}

/// Closes the queue when the last worker stops, so a submit to a broker with no workers is
/// refused instead of queued for nothing.
struct WorkerGuard {
    queue: Arc<JobQueue<Job>>,
    live: Arc<AtomicUsize>,
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        if self.live.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.queue.close();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Broker
// ─────────────────────────────────────────────────────────────────────────────

/// Background compilation broker.
///
/// Owns a dedicated OS thread (`beadie-broker`) and a bounded queue.
/// The interpreter submits hot beads via [`Broker::submit`]; the worker
/// compiles them and installs results without blocking the interpreter.
///
/// ## Order
/// A free worker takes the queued bead with the most invocations at that moment, not the
/// one submitted first; beads with equal counts go in submission order. A function keeps
/// being called while it waits, so the count is read when the worker picks, not when the
/// job was queued.
///
/// ## Drop behaviour
/// Dropping the broker closes the queue and joins every worker — the jobs already queued and
/// the ones in flight complete before the broker is fully torn down.
pub struct Broker {
    queue: Arc<JobQueue<Job>>,
    workers: Vec<thread::JoinHandle<()>>,
}

/// Per-broker batching config. Moved into the worker thread at spawn time.
struct BatchConfig {
    batch_limit: usize,
    flush: FlushFn,
}

impl Broker {
    /// Spawn a broker with the given job-queue capacity.
    ///
    /// A larger capacity absorbs burst promotions without back-pressure;
    /// a smaller one keeps memory bounded. 256 is a sensible default.
    ///
    /// Each job is compiled and installed independently. To amortise the
    /// fixed cost of `finalize_definitions()`-style finalization across
    /// many small functions, construct via [`Broker::with_batching`].
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_workers(capacity, 1)
    }

    /// Spawn a broker whose queue is drained by `workers` threads.
    ///
    /// Jobs are independent, so more than one worker compiles more than one
    /// bead at a time; whether that runs faster is up to the backend, which
    /// has to let its compiles proceed without holding one lock for the
    /// whole of each. The first worker is `beadie-broker`, the rest
    /// `beadie-broker-N`. `workers` is clamped to at least one.
    pub fn with_workers(capacity: usize, workers: usize) -> Self {
        let queue = Arc::new(JobQueue::new(capacity));
        let count = workers.max(1);
        let live = Arc::new(AtomicUsize::new(count));
        let workers = (0..count)
            .map(|i| {
                let guard = WorkerGuard {
                    queue: Arc::clone(&queue),
                    live: Arc::clone(&live),
                };
                let name = if i == 0 {
                    "beadie-broker".to_owned()
                } else {
                    format!("beadie-broker-{i}")
                };
                thread::Builder::new()
                    .name(name)
                    .spawn(move || Self::run_worker(guard, None))
                    .expect("beadie: failed to spawn broker thread")
            })
            .collect();

        Self { queue, workers }
    }

    /// Spawn a broker that drains up to `batch_limit` jobs without blocking,
    /// then invokes `flush` once before resolving any deferred compilations.
    ///
    /// Use this when the backend's compile path stages work into a shared
    /// module that pays a fixed cost on finalization — e.g. Cranelift's
    /// `JITModule::finalize_definitions()`, LLVM ORC commits, custom MIR
    /// pipelines with one-shot register allocators.
    ///
    /// `batch_limit` caps the worst-case work per flush cycle; pick it so
    /// that finalize-time per batch stays below the latency you can tolerate
    /// for the first invocation of a freshly hot function (a few ms is
    /// typical). 32 is a sensible default for small functions; raise it for
    /// large modules where finalize dominates.
    ///
    /// Compile closures may continue to return [`CompileOutcome::Ready`] in
    /// batched mode — those install at once. Only `Deferred` outcomes wait
    /// for the flush.
    pub fn with_batching(capacity: usize, batch_limit: usize, flush: FlushFn) -> Self {
        assert!(batch_limit >= 1, "batch_limit must be >= 1");
        let queue = Arc::new(JobQueue::new(capacity));
        let guard = WorkerGuard {
            queue: Arc::clone(&queue),
            live: Arc::new(AtomicUsize::new(1)),
        };

        let cfg = BatchConfig { batch_limit, flush };
        let worker = thread::Builder::new()
            .name("beadie-broker-batched".to_owned())
            .spawn(move || Self::run_worker(guard, Some(cfg)))
            .expect("beadie: failed to spawn broker thread");

        Self {
            queue,
            workers: vec![worker],
        }
    }

    // ── Worker loop ───────────────────────────────────────────────────────────

    fn run_worker(guard: WorkerGuard, batch: Option<BatchConfig>) {
        debug!("broker thread started (batched={})", batch.is_some());
        let queue = Arc::clone(&guard.queue);
        let mut pending: Vec<(Arc<Bead>, ResolverFn)> = Vec::new();

        loop {
            // Block on the first job of a cycle; any subsequent jobs are
            // absorbed non-blockingly until `batch_limit` is reached. A closed
            // queue still hands out what it holds, so a broker dropped right
            // after a submit compiles the job before it stops.
            let Some((bead, job)) = queue.pop() else {
                debug!("broker thread shutting down");
                break;
            };

            let mut drained = 0usize;
            let limit = batch.as_ref().map_or(1, |b| b.batch_limit);
            Self::process(bead, job, &mut pending);
            drained += 1;

            // Absorb additional ready jobs without blocking.
            while drained < limit {
                match queue.try_pop() {
                    Some((bead, job)) => {
                        Self::process(bead, job, &mut pending);
                        drained += 1;
                    }
                    None => break,
                }
            }

            Self::flush_pending(batch.as_ref(), &mut pending);
        }

        // Drain anything still staged on shutdown.
        Self::flush_pending(batch.as_ref(), &mut pending);
    }

    /// Invoke the flush hook (if batched) and install all deferred compiles.
    fn flush_pending(batch: Option<&BatchConfig>, pending: &mut Vec<(Arc<Bead>, ResolverFn)>) {
        if pending.is_empty() {
            return;
        }
        if let Some(cfg) = batch {
            (cfg.flush)();
        } else {
            // Non-batched broker still got Deferred outcomes — degenerate but
            // legal. Resolvers run independently; no shared finalize step.
        }
        let drained: Vec<_> = std::mem::take(pending);
        for (bead, resolver) in drained {
            let code = resolver();
            Self::install_or_recover(&bead, code, /*osr*/ None);
        }
    }

    // ── Job processing ────────────────────────────────────────────────────────

    fn process(bead: Arc<Bead>, job: Job, pending: &mut Vec<(Arc<Bead>, ResolverFn)>) {
        // Gate 1: bead may have been invalidated while queued.
        if !bead.mark_compiling() {
            debug!(
                "bead {:p}: skipped (invalid or already past Queued)",
                &*bead
            );
            return;
        }

        let t0 = std::time::Instant::now();
        match job {
            Job::Simple(compile) => {
                let code = compile(&bead);
                let elapsed = t0.elapsed();
                info!("bead {:p}: compiled in {elapsed:.2?}", &*bead);
                Self::install_or_recover(&bead, code, None);
            }
            Job::Outcome(compile) => match compile(&bead) {
                CompileOutcome::Ready(code) => {
                    let elapsed = t0.elapsed();
                    info!("bead {:p}: compiled in {elapsed:.2?}", &*bead);
                    Self::install_or_recover(&bead, code, None);
                }
                CompileOutcome::Deferred(resolver) => {
                    let elapsed = t0.elapsed();
                    debug!(
                        "bead {:p}: staged in {elapsed:.2?} (awaiting flush)",
                        &*bead
                    );
                    pending.push((bead, resolver));
                }
            },
            Job::WithOsr(compile) => {
                let result = compile(&bead);
                let elapsed = t0.elapsed();
                info!(
                    "bead {:p}: compiled in {elapsed:.2?} ({} OSR entries)",
                    &*bead,
                    result.osr.len(),
                );
                let installed = bead.install_compiled_with_osr(result.entry, result.osr);
                if !installed {
                    Self::recover_after_failed_install(&bead);
                }
            }
        }
    }

    /// Install a compiled pointer onto `bead`; recover cleanly on failure.
    /// Factored out so both the simple and outcome paths share the policy.
    fn install_or_recover(bead: &Arc<Bead>, code: *mut (), _osr: Option<Vec<OsrEntry>>) {
        let installed = bead.install_compiled(code);
        if !installed {
            Self::recover_after_failed_install(bead);
        }
    }

    fn recover_after_failed_install(bead: &Arc<Bead>) {
        if bead.reload_pending() {
            // A reload() was called mid-compile. Discard the result,
            // clear the flag, and revert to Interpreted so the bead
            // re-promotes on the next invocation.
            bead.clear_reload_pending();
            bead.revert_compiling();
            debug!("bead {:p}: compile discarded (reload pending)", &**bead);
        } else {
            // Genuinely invalid — drive to Deopt.
            bead.invalidate();
            warn!("bead {:p}: compile failed, invalidated", &**bead);
        }
    }

    // ── Submit ────────────────────────────────────────────────────────────────

    /// Submit a bead for background compilation.
    ///
    /// Returns [`SubmitResult`] describing the outcome. The CAS on the bead
    /// ensures exactly one compile job is ever created per bead.
    pub fn submit(
        &self,
        bead: Arc<Bead>,
        compile: impl FnOnce(&Arc<Bead>) -> *mut () + Send + 'static,
    ) -> SubmitResult {
        self.submit_job(bead, Job::Simple(Box::new(compile)))
    }

    /// Submit a bead for background compilation, returning a [`CompileOutcome`].
    ///
    /// Use this when the backend may stage the compile (return
    /// [`CompileOutcome::Deferred`]) and the broker was constructed via
    /// [`Broker::with_batching`]. The non-batched broker handles `Deferred`
    /// gracefully too — each deferred resolver runs immediately after its
    /// staging closure, without a shared finalize, so there's no batching
    /// benefit but no correctness loss either.
    ///
    /// `Ready` outcomes from this path are identical to [`Broker::submit`]
    /// in observable behaviour.
    pub fn submit_outcome(
        &self,
        bead: Arc<Bead>,
        compile: impl FnOnce(&Arc<Bead>) -> CompileOutcome + Send + 'static,
    ) -> SubmitResult {
        self.submit_job(bead, Job::Outcome(Box::new(compile)))
    }

    /// Submit a bead for background compilation with OSR entry points.
    ///
    /// Same promotion / broker semantics as [`Broker::submit`], but the
    /// compile closure returns both a normal entry pointer and a list of
    /// OSR entries (one per hot loop header in the compiled code).
    pub fn submit_osr(
        &self,
        bead: Arc<Bead>,
        compile: impl FnOnce(&Arc<Bead>) -> OsrCompileResult + Send + 'static,
    ) -> SubmitResult {
        self.submit_job(bead, Job::WithOsr(Box::new(compile)))
    }

    fn submit_job(&self, bead: Arc<Bead>, job: Job) -> SubmitResult {
        // Win the promotion race — only one caller succeeds.
        if !bead.try_queue() {
            return SubmitResult::AlreadyQueued;
        }

        match self.queue.push(Arc::clone(&bead), job) {
            Ok(()) => SubmitResult::Accepted,
            Err(PushError::Full) => {
                bead.revert_queued();
                warn!("bead {:p}: broker queue full, reverted", &*bead);
                SubmitResult::QueueFull
            }
            Err(PushError::Closed) => {
                bead.revert_queued();
                warn!("bead {:p}: broker shut down, reverted", &*bead);
                SubmitResult::BrokerShutDown
            }
        }
    }
}

impl Default for Broker {
    fn default() -> Self {
        Self::with_capacity(256)
    }
}

impl Drop for Broker {
    fn drop(&mut self) {
        // Workers drain what is queued, then stop.
        self.queue.close();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SubmitResult
// ─────────────────────────────────────────────────────────────────────────────

/// Outcome of a [`Broker::submit`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitResult {
    /// Job accepted; broker will compile in the background.
    Accepted,
    /// Bead was already queued or beyond; no job created.
    AlreadyQueued,
    /// Job queue is full; bead reverted to `Interpreted`. Retry later.
    QueueFull,
    /// Broker has been shut down.
    BrokerShutDown,
}

impl SubmitResult {
    pub fn is_accepted(self) -> bool {
        self == Self::Accepted
    }
}
