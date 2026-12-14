// queue.rs — The broker's job queue.
//
// Bounded, and handed out hottest first: when a worker is free it takes the queued job whose
// bead has the most invocations *now*, not the one that was queued first. A function keeps
// being called while it waits, so the count read at pickup says which compile the program is
// waiting on longest. Equal counts keep submission order.

use std::sync::{Arc, Condvar, Mutex};

use crate::bead::Bead;

pub(crate) enum PushError {
    /// The queue holds `capacity` jobs.
    Full,
    /// The queue is closed: every worker has stopped, or the broker is shutting down.
    Closed,
}

struct State<T> {
    jobs: Vec<(Arc<Bead>, T)>,
    closed: bool,
}

pub(crate) struct JobQueue<T> {
    state: Mutex<State<T>>,
    ready: Condvar,
    capacity: usize,
}

impl<T> JobQueue<T> {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(State {
                jobs: Vec::new(),
                closed: false,
            }),
            ready: Condvar::new(),
            capacity,
        }
    }

    pub(crate) fn push(&self, bead: Arc<Bead>, job: T) -> Result<(), PushError> {
        let mut s = self.lock();
        if s.closed {
            return Err(PushError::Closed);
        }
        if s.jobs.len() >= self.capacity {
            return Err(PushError::Full);
        }
        s.jobs.push((bead, job));
        drop(s);
        self.ready.notify_one();
        Ok(())
    }

    /// The hottest queued job, waiting for one if there is none. `None` once the queue is
    /// closed and empty: a closed queue still hands out what it holds.
    pub(crate) fn pop(&self) -> Option<(Arc<Bead>, T)> {
        let mut s = self.lock();
        loop {
            if let Some(job) = Self::take_hottest(&mut s.jobs) {
                return Some(job);
            }
            if s.closed {
                return None;
            }
            s = self
                .ready
                .wait(s)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// The hottest queued job, or `None` when there is none right now.
    pub(crate) fn try_pop(&self) -> Option<(Arc<Bead>, T)> {
        Self::take_hottest(&mut self.lock().jobs)
    }

    /// Refuse further pushes and wake every waiting worker.
    pub(crate) fn close(&self) {
        self.lock().closed = true;
        self.ready.notify_all();
    }

    fn take_hottest(jobs: &mut Vec<(Arc<Bead>, T)>) -> Option<(Arc<Bead>, T)> {
        let mut best = 0;
        let mut best_count = jobs.first()?.0.invocation_count();
        for (i, (bead, _)) in jobs.iter().enumerate().skip(1) {
            let count = bead.invocation_count();
            if count > best_count {
                best = i;
                best_count = count;
            }
        }
        // `remove`, not `swap_remove`: the rest keep their submission order for ties.
        Some(jobs.remove(best))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<T>> {
        // A worker that panicked mid-job holds no lock across the job, so the state is intact.
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bead::CoreHandle;

    fn bead_called(times: u32) -> Arc<Bead> {
        let bead = Bead::new(std::ptr::null_mut::<()>() as CoreHandle, None);
        for _ in 0..times {
            bead.tick();
        }
        bead
    }

    #[test]
    fn the_hottest_bead_comes_out_first() {
        let q = JobQueue::new(8);
        for (name, calls) in [("cold", 10), ("hot", 900), ("warm", 50)] {
            assert!(q.push(bead_called(calls), name).is_ok());
        }
        let order: Vec<_> = std::iter::from_fn(|| q.try_pop().map(|(_, n)| n)).collect();
        assert_eq!(order, ["hot", "warm", "cold"]);
    }

    #[test]
    fn equal_counts_keep_submission_order() {
        let q = JobQueue::new(8);
        for name in ["a", "b", "c"] {
            assert!(q.push(bead_called(10), name).is_ok());
        }
        let order: Vec<_> = std::iter::from_fn(|| q.try_pop().map(|(_, n)| n)).collect();
        assert_eq!(order, ["a", "b", "c"]);
    }

    #[test]
    fn a_bead_called_while_it_waits_moves_up() {
        let q = JobQueue::new(8);
        let late = bead_called(10);
        q.push(bead_called(10), "first").ok();
        q.push(Arc::clone(&late), "late").ok();
        for _ in 0..100 {
            late.tick();
        }
        assert_eq!(q.try_pop().map(|(_, n)| n), Some("late"));
    }

    #[test]
    fn a_full_queue_refuses_and_a_closed_one_still_drains() {
        let q = JobQueue::new(2);
        assert!(q.push(bead_called(1), 1).is_ok());
        assert!(q.push(bead_called(1), 2).is_ok());
        assert!(matches!(q.push(bead_called(1), 3), Err(PushError::Full)));
        q.close();
        assert!(matches!(q.push(bead_called(1), 4), Err(PushError::Closed)));
        assert!(q.pop().is_some());
        assert!(q.pop().is_some());
        assert!(q.pop().is_none());
    }
}
