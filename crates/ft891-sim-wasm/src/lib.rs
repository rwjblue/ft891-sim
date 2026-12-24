//! Freestanding `wasm32-unknown-unknown` entry points and indirect-table JIT bridge
//! for `ft891sim.wasm`.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;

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
