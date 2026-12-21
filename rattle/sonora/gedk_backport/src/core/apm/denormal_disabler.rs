//! Scoped hardware flush-to-zero for the processing entry points.
//!
//! Mirrors WebRTC's `DenormalDisabler` (`rtc_base/denormal_disabler.{h,cc}`),
//! which `AudioProcessingImpl` places at every stream entry point. Several
//! recursive filters in the pipeline (the two-band QMF all-pass states, the
//! AEC3 decimator biquads, the reverb models) never decay to zero on silent
//! input under IEEE gradual underflow: they settle in a limit cycle a few
//! ulps above zero, in the subnormal range. On x86 every arithmetic operation
//! on a subnormal operand takes a microcode assist, which made AEC3 10-50x
//! slower while the render reference was silent (issue #34). Upstream hides
//! this with FTZ/DAZ; so does this guard.

use core::marker::PhantomData;

/// Sets hardware flush-to-zero for the current thread while alive.
///
/// - x86 / x86_64 with SSE: MXCSR.FTZ (bit 15) and MXCSR.DAZ (bit 6).
/// - aarch64 with NEON: FPCR.FZ (bit 24), which flushes inputs and outputs.
/// - Everything else is a no-op, including all 32-bit ARM targets
///   (`armv7-linux-androideabi`), `arm64ec`, wasm32, i586 and Miri. Upstream
///   also flushes on 32-bit ARM (FPSCR.FZ); this port does not yet.
///
/// Like upstream, the guard changes the register only if the bits are not
/// already all set, and restores the saved word only if it changed it, so
/// nested guards are harmless and a caller that already runs with FTZ keeps
/// it.
#[derive(Debug)]
#[must_use = "denormals are only disabled while the guard is alive"]
pub(crate) struct DenormalDisabler {
    /// Control word read by `new`; `Some` only if `new` changed the register.
    saved: Option<imp::Word>,
    /// FP control registers are per thread, so the guard is `!Send + !Sync`.
    _not_send: PhantomData<*const ()>,
}

impl DenormalDisabler {
    /// Sets the flush-to-zero bits for the current thread.
    ///
    /// # Safety
    ///
    /// Rust assumes the default floating-point environment: RFC 3514 makes
    /// any change to it undefined behavior, and the `core::arch` MXCSR
    /// documentation calls a changed DAZ bit "immediate Undefined Behavior".
    /// Until the guard drops, everything that runs on this thread sees
    /// subnormal inputs and results as zero. That includes code sonora does
    /// not control: `tracing` subscribers, the global allocator and the panic
    /// hook (which runs before unwinding drops the guard). On Linux and other
    /// platforms where a new thread inherits the floating-point environment,
    /// a thread that such code starts before the guard drops keeps
    /// flush-to-zero for its whole life; `Drop` restores only this thread. A
    /// comparison with a subnormal operand can change its result (`x > 0.0`
    /// is false for `x = f32::from_bits(1)`). LLVM may also move float
    /// operations across the guard boundary: the `asm!` blocks order only
    /// memory the compiler cannot prove private, so arithmetic on values in
    /// registers, on the stack, or behind a `&` or `&mut` can run on either
    /// side. Compile-time float results can also differ from run-time ones
    /// in the subnormal range. The caller must run only code that tolerates
    /// all of this. The audio pipeline has no subnormal-sensitive logic, and
    /// upstream runs the same algorithms with the same bits set.
    #[inline]
    pub(crate) unsafe fn new() -> Self {
        let before = imp::read();
        let saved = if imp::denormals_enabled(before) {
            // SAFETY: the caller accepts the non-default FP environment (see
            // the function contract). The written word differs from `before`
            // only in the defined FTZ/DAZ bits.
            unsafe { imp::write(imp::with_ftz(before)) };
            Some(before)
        } else {
            None
        };
        Self {
            saved,
            _not_send: PhantomData,
        }
    }

    /// Returns true if this target has a hardware flush-to-zero path.
    /// Mirrors upstream `DenormalDisabler::IsSupported()`.
    pub(crate) const fn is_supported() -> bool {
        imp::SUPPORTED
    }
}

impl Drop for DenormalDisabler {
    #[inline]
    fn drop(&mut self) {
        if let Some(word) = self.saved {
            // SAFETY: restores the exact word read in `new`, on the same
            // thread (the guard is `!Send`), which returns the caller to its
            // own environment. Runs during unwinding too.
            unsafe { imp::write(word) };
        }
    }
}

#[cfg(all(
    not(miri),
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse"
))]
mod imp {
    use core::arch::asm;

    pub(super) type Word = u32;
    pub(super) const SUPPORTED: bool = true;
    /// MXCSR.FTZ (bit 15) | MXCSR.DAZ (bit 6); upstream `kDenormalBitMask`.
    const MASK: Word = 0x8040;

    pub(super) const fn denormals_enabled(word: Word) -> bool {
        word & MASK != MASK
    }

    pub(super) const fn with_ftz(word: Word) -> Word {
        word | MASK
    }

    /// Test-only: FTZ set and DAZ clear, a word the guard must still change
    /// and whose FTZ bit a sloppy restore would drop.
    #[cfg(test)]
    pub(super) const fn non_default_word(word: Word) -> Word {
        (word | 0x8000) & !0x0040
    }

    #[inline(always)]
    pub(super) fn read() -> Word {
        let mut csr: Word = 0;
        // SAFETY: `stmxcsr` stores MXCSR into the 4 bytes at `p`, a live
        // local. It changes no register and no flag. Never `pure`: the value
        // depends on hidden state.
        unsafe {
            asm!(
                "stmxcsr [{p}]",
                p = in(reg) &raw mut csr,
                options(nostack, preserves_flags),
            );
        }
        csr
    }

    /// # Safety
    ///
    /// `csr` must be a word read by `read`, optionally with `MASK` set, and
    /// the caller must accept the resulting FP environment.
    #[inline(always)]
    pub(super) unsafe fn write(csr: Word) {
        // SAFETY: `ldmxcsr` reads the 4 bytes at `p`, a live local. It
        // rewrites the MXCSR exception flags, so `preserves_flags` is not
        // claimed. No `nomem`/`readonly`: the block also orders memory the
        // compiler cannot prove private (not data behind a `&mut`).
        unsafe {
            asm!("ldmxcsr [{p}]", p = in(reg) &raw const csr, options(nostack));
        }
    }
}

#[cfg(all(not(miri), target_arch = "aarch64", target_feature = "neon"))]
mod imp {
    use core::arch::asm;

    pub(super) type Word = u64;
    pub(super) const SUPPORTED: bool = true;
    /// FPCR.FZ (bit 24).
    const MASK: Word = 1 << 24;

    pub(super) const fn denormals_enabled(word: Word) -> bool {
        word & MASK != MASK
    }

    pub(super) const fn with_ftz(word: Word) -> Word {
        word | MASK
    }

    /// Test-only: FPCR.DN (bit 25) set, a bit the guard does not own and a
    /// restore to a fixed default word would drop. (Clearing FZ from the
    /// saved word cannot lose anything here: `new` saves only words with FZ
    /// clear.)
    #[cfg(test)]
    pub(super) const fn non_default_word(word: Word) -> Word {
        word | (1 << 25)
    }

    #[inline(always)]
    pub(super) fn read() -> Word {
        let fpcr: Word;
        // SAFETY: reads FPCR into a general register. FPCR holds no NZCV or
        // FPSR state, so no flag changes.
        unsafe {
            asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
        }
        fpcr
    }

    /// # Safety
    ///
    /// The caller must accept the resulting FP environment.
    #[inline(always)]
    pub(super) unsafe fn write(fpcr: Word) {
        // SAFETY: writes FPCR from a general register; NZCV and FPSR are
        // untouched. No `nomem`: the block also orders memory the compiler
        // cannot prove private (not data behind a `&mut`).
        unsafe {
            asm!("msr fpcr, {}", in(reg) fpcr, options(nostack, preserves_flags));
        }
    }
}

#[cfg(not(any(
    all(
        not(miri),
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse"
    ),
    all(not(miri), target_arch = "aarch64", target_feature = "neon"),
)))]
mod imp {
    // `u32`, not `()`: a unit word trips clippy `let_unit_value`/`unit_arg`.
    pub(super) type Word = u32;
    pub(super) const SUPPORTED: bool = false;

    pub(super) const fn denormals_enabled(_word: Word) -> bool {
        false
    }

    pub(super) const fn with_ftz(word: Word) -> Word {
        word
    }

    /// Test-only: there is no register, so the word stays as it is.
    #[cfg(test)]
    pub(super) const fn non_default_word(word: Word) -> Word {
        word
    }

    #[inline(always)]
    pub(super) fn read() -> Word {
        0
    }

    /// # Safety
    ///
    /// Always safe; `unsafe` only to match the supported variants.
    #[inline(always)]
    pub(super) unsafe fn write(_word: Word) {}
}

// Every test whose result depends on the target asserts it against
// `is_supported()` instead of skipping unsupported targets; the other tests
// hold on every target. On a no-op target the tests therefore check that the
// guard really is a no-op, nothing shows as passed without running, and the
// target predicates exist only once (in `imp`).
