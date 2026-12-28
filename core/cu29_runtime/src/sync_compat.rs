#[cfg(feature = "std")]
pub(crate) use std::sync::{Mutex, MutexGuard, OnceLock};

#[cfg(not(feature = "std"))]
pub(crate) use spin::Mutex;
#[cfg(not(feature = "std"))]
pub(crate) use spin::once::Once as OnceLock;
#[cfg(not(feature = "std"))]
pub(crate) type MutexGuard<'a, T> = spin::MutexGuard<'a, T, spin::relax::Spin>;

#[inline]
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    #[cfg(feature = "std")]
    {
        mutex.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    #[cfg(not(feature = "std"))]
    {
        mutex.lock()
    }
}

#[inline]
pub(crate) fn once_get_or_init<T>(cell: &OnceLock<T>, init: impl FnOnce() -> T) -> &T {
    #[cfg(feature = "std")]
    {
        cell.get_or_init(init)
    }

    #[cfg(not(feature = "std"))]
    {
        cell.call_once(init)
    }
}

/// Threads and atomics of the parallel executor.
///
/// These are the `core` and `std` items, or the ones of the `shuttle` concurrency
/// tester when the build passes `--cfg cu_shuttle`.
#[cfg(all(feature = "std", feature = "parallel-rt"))]
pub(crate) mod lanes {
    #[cfg(not(cu_shuttle))]
    pub(crate) use core::hint::spin_loop;
    #[cfg(not(cu_shuttle))]
    pub(crate) use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize};
    #[cfg(not(cu_shuttle))]
    pub(crate) use std::sync::OnceLock;
    #[cfg(not(cu_shuttle))]
    pub use std::thread;

    #[cfg(cu_shuttle)]
    pub(crate) use shuttle::hint::spin_loop;
    #[cfg(cu_shuttle)]
    pub(crate) use shuttle::sync::atomic::{
        AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize,
    };
    #[cfg(cu_shuttle)]
    pub use shuttle::thread;

    #[cfg(not(cu_shuttle))]
    pub(crate) const SPIN_ROUNDS: u32 = 256;
    /// More rounds only repeat the same scheduling choices.
    #[cfg(cu_shuttle)]
    pub(crate) const SPIN_ROUNDS: u32 = 1;

    /// Shuttle has no `OnceLock`. The flag makes publication a scheduling point.
    #[cfg(cu_shuttle)]
    pub(crate) struct OnceLock<T> {
        ready: AtomicBool,
        value: std::sync::OnceLock<T>,
    }

    #[cfg(cu_shuttle)]
    impl<T> OnceLock<T> {
        pub(crate) fn new() -> Self {
            Self {
                ready: AtomicBool::new(false),
                value: std::sync::OnceLock::new(),
            }
        }

        pub(crate) fn get(&self) -> Option<&T> {
            if self.ready.load(core::sync::atomic::Ordering::Acquire) {
                self.value.get()
            } else {
                None
            }
        }

        pub(crate) fn set(&self, value: T) -> Result<(), T> {
            self.value.set(value)?;
            self.ready
                .store(true, core::sync::atomic::Ordering::Release);
            Ok(())
        }
    }
}
