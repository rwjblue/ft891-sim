//! Freestanding `wasm32-unknown-unknown` entry points and indirect-table JIT bridge
//! for `ft891sim.wasm`.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;

#[cfg(target_arch = "wasm32")]
mod wasm_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::Cell;

    const PAGE_SIZE: usize = 65_536;

    /// Minimal single-threaded bump allocator backed by WebAssembly linear memory.
    ///
    /// `ft891sim.wasm` allocates its long-lived board/DSP buffers once at init
    /// and never churns the heap on the hot execution path.
    struct WasmBumpAlloc {
        next: Cell<usize>,
        end: Cell<usize>,
    }

    // SAFETY: `ft891sim.wasm` runs inside a single-threaded WASM instance.
    unsafe impl Sync for WasmBumpAlloc {}

    unsafe impl GlobalAlloc for WasmBumpAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(8);
            let size = layout.size();
            let mut cur = self.next.get();
            let mut end = self.end.get();
            if cur == 0 {
                // Lazily claim the initial growth frontier.
                let base_pages = core::arch::wasm32::memory_size(0);
                cur = base_pages.saturating_mul(PAGE_SIZE);
                end = cur;
            }
            let aligned = (cur + align - 1) & !(align - 1);
            let Some(new_next) = aligned.checked_add(size) else {
                return core::ptr::null_mut();
            };
            if new_next > end {
                let need = new_next - end;
                let pages = need.div_ceil(PAGE_SIZE);
                let prev = core::arch::wasm32::memory_grow(0, pages);
                if prev == usize::MAX {
                    return core::ptr::null_mut();
                }
                let grown_base = prev.saturating_mul(PAGE_SIZE);
                let grown_end = grown_base.saturating_add(pages.saturating_mul(PAGE_SIZE));
                if grown_base > end {
                    // External memory growth created a gap; restart inside the new slab.
                    let re_aligned = (grown_base + align - 1) & !(align - 1);
                    let Some(re_next) = re_aligned.checked_add(size) else {
                        return core::ptr::null_mut();
                    };
                    if re_next > grown_end {
                        return core::ptr::null_mut();
                    }
                    self.next.set(re_next);
                    self.end.set(grown_end);
                    return re_aligned as *mut u8;
                }
                end = grown_end;
                self.end.set(end);
            }
            self.next.set(new_next);
            aligned as *mut u8
        }

        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
            // Long-lived simulator allocations live for the lifetime of the WASM instance.
        }
    }

    #[global_allocator]
    static ALLOC: WasmBumpAlloc = WasmBumpAlloc {
        next: Cell::new(0),
        end: Cell::new(0),
    };
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

type AotRunFn = extern "C" fn(*mut u8, u64) -> i32;

struct AotSlotCell(UnsafeCell<Option<AotRunFn>>);

// SAFETY: `ft891sim.wasm` executes inside a single-threaded Web Worker / WASM instance.
unsafe impl Sync for AotSlotCell {}

static AOT_RUN: AotSlotCell = AotSlotCell(UnsafeCell::new(None));

extern "C" fn aot_stub_fn(_cpu: *mut u8, _cycle_limit: u64) -> i32 {
    -1
}

/// Returns the `__indirect_function_table` slot index of `aot_stub_fn`.
///
/// The browser C674x WASM JIT patches this exact slot with its dynamically
/// compiled `aot_run` export via `__indirect_function_table.set(slot, fn)`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_aot_slot() -> u32 {
    let _ = ft891_sim_core::PORT_BASE_SHA;
    let f: AotRunFn = aot_stub_fn;
    f as usize as u32
}

/// Enables (`enable != 0`) or disables (`enable == 0`) the AOT indirect-call hook.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_enable_aot(enable: i32) {
    // SAFETY: single-threaded WASM linear memory access.
    unsafe {
        *AOT_RUN.0.get() = if enable != 0 { Some(aot_stub_fn) } else { None };
    }
}

/// Invokes the active AOT function pointer indirectly through `__indirect_function_table`.
///
/// Returns `-2` when disabled, `-1` when hitting the unpatched stub, or the JIT
/// return value once `c674x_wasm_jit.js` patches the indirect table slot.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_call_aot_spike(cycle_limit: u64) -> i32 {
    // SAFETY: single-threaded WASM linear memory access.
    let func = unsafe { *AOT_RUN.0.get() };
    match func {
        Some(f) => f(core::ptr::null_mut(), cycle_limit),
        None => -2,
    }
}
