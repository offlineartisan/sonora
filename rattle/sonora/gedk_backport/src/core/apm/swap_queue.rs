//! Single-threaded swap queue.
//!
//! A fixed-size queue where elements are moved via `std::mem::swap` rather
//! than copy, avoiding allocations in the hot path.
//!
//! Ported from `rtc_base/swap_queue.h`.

use std::mem;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A fixed-size, single-threaded swap queue.
///
/// Elements are moved via swap rather than copy. All methods take `&mut self`,
/// so concurrent access is prevented at compile time.
#[derive(Debug)]
pub(crate) struct SwapQueue<T> {
    queue: Vec<T>,
    next_write_index: usize,
    next_read_index: usize,
    num_elements: AtomicUsize,
}

impl<T: Default> SwapQueue<T> {
    /// Creates a queue of the given size filled with default-constructed Ts.
    #[cfg(test)]
    pub(crate) fn new(size: usize) -> Self {
        let mut queue = Vec::with_capacity(size);
        for _ in 0..size {
            queue.push(T::default());
        }
        Self {
            queue,
            next_write_index: 0,
            next_read_index: 0,
            num_elements: AtomicUsize::new(0),
        }
    }
}

impl<T> SwapQueue<T> {
    /// Creates a queue of the given size filled with copies of `prototype`.
    pub(crate) fn with_prototype(size: usize, prototype: T) -> Self
    where
        T: Clone,
    {
        Self {
            queue: vec![prototype; size],
            next_write_index: 0,
            next_read_index: 0,
            num_elements: AtomicUsize::new(0),
        }
    }

    /// Resets the queue to have zero content while maintaining the queue size.
    /// Only safe to call from the consumer side.
    pub(crate) fn clear(&mut self) {
        let old = self.num_elements.swap(0, Ordering::Relaxed);
        self.next_read_index += old;
        if self.next_read_index >= self.queue.len() {
            self.next_read_index -= self.queue.len();
        }
        debug_assert!(self.next_read_index < self.queue.len());
    }

    /// Inserts a "full" T at the back of the queue by swapping `*input` with
    /// an "empty" T from the queue.
    ///
    /// Returns `true` if the item was inserted, `false` if the queue was full.
    pub(crate) fn insert(&mut self, input: &mut T) -> bool {
        if self.num_elements.load(Ordering::Acquire) == self.queue.len() {
            return false;
        }

        mem::swap(input, &mut self.queue[self.next_write_index]);

        self.num_elements.fetch_add(1, Ordering::Release);

        self.next_write_index += 1;
        if self.next_write_index == self.queue.len() {
            self.next_write_index = 0;
        }

        true
    }

    /// Removes the frontmost "full" T from the queue by swapping it with
    /// the "empty" T in `*output`.
    ///
    /// Returns `true` if an item was removed, `false` if the queue was empty.
    pub(crate) fn remove(&mut self, output: &mut T) -> bool {
        if self.num_elements.load(Ordering::Acquire) == 0 {
            return false;
        }

        mem::swap(output, &mut self.queue[self.next_read_index]);

        self.num_elements.fetch_sub(1, Ordering::Release);

        self.next_read_index += 1;
        if self.next_read_index == self.queue.len() {
            self.next_read_index = 0;
        }

        true
    }

    /// Returns the current number of elements in the queue.
    ///
    /// Since elements may be concurrently added, the caller must treat this
    /// as a lower bound, not an exact count. May only be called by the
    /// consumer.
    #[cfg(test)]
    pub(crate) fn size_at_least(&self) -> usize {
        self.num_elements.load(Ordering::Acquire)
    }
}
