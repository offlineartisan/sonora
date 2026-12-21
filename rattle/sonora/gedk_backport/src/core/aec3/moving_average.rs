//! Circular moving average filter.
//!
//! Ported from `modules/audio_processing/aec3/moving_average.h/cc`.

/// Computes the running average over the last `mem_len` input vectors.
///
/// Until `mem_len` inputs have been seen, the average is taken over the
/// inputs seen so far rather than over a window padded with zeros.
#[derive(Debug)]
pub(crate) struct MovingAverage {
    num_elem: usize,
    mem_len: usize,
    memory: Vec<f32>,
    mem_index: usize,
    /// Number of stored inputs that contribute to the average (C++
    /// `number_updates_`), saturating at `mem_len`.
    number_updates: usize,
}

impl MovingAverage {
    /// Creates an instance that accepts inputs of length `num_elem` and
    /// averages over the last `mem_len` inputs.
    pub(crate) fn new(num_elem: usize, mem_len: usize) -> Self {
        debug_assert!(num_elem > 0);
        debug_assert!(mem_len > 0);
        let stored = mem_len - 1; // current input is not stored until after use
        Self {
            num_elem,
            mem_len: stored,
            memory: vec![0.0; num_elem * stored],
            mem_index: 0,
            number_updates: 0,
        }
    }

    /// Computes the average of `input` and up to `mem_len - 1` previous
    /// inputs, writing the result to `output`.
    pub(crate) fn average(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.num_elem);
        debug_assert_eq!(output.len(), self.num_elem);

        // Start with the current input.
        output.copy_from_slice(input);

        // Sum all stored contributions.
        for chunk in self.memory.chunks_exact(self.num_elem) {
            for (o, &m) in output.iter_mut().zip(chunk.iter()) {
                *o += m;
            }
        }

        // Divide by the number of points used to compute the average.
        let scaling = 1.0 / (self.number_updates + 1) as f32;
        for o in output.iter_mut() {
            *o *= scaling;
        }

        // Update memory ring buffer.
        if self.mem_len > 0 {
            let start = self.mem_index * self.num_elem;
            self.memory[start..start + self.num_elem].copy_from_slice(input);
            self.mem_index = (self.mem_index + 1) % self.mem_len;
        }
        self.number_updates = self.mem_len.min(self.number_updates + 1);
    }

    /// If `mem_len` differs from the current window length, resets the state
    /// and clears the memory to use the new window length (C++
    /// `UpdateMemoryLength`).
    pub(crate) fn update_memory_length(&mut self, mem_len: usize) {
        if self.mem_len + 1 == mem_len {
            return;
        }
        debug_assert!(mem_len > 0);
        self.mem_len = mem_len - 1;
        self.memory.resize(self.num_elem * self.mem_len, 0.0);
        self.memory.fill(0.0);
        self.mem_index = 0;
        self.number_updates = 0;
    }
}
