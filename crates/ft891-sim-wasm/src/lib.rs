//! Freestanding `wasm32-unknown-unknown` entry points and indirect-table JIT bridge
//! for `ft891sim.wasm`.
//!
//! Hosts 2 independent dual-MCU FT-891 radio slots (`0 = Stock`, `1 = Patched`) and
//! 1 pointer-stable shared `TMS320C6746` DSP board in linear memory with zero libc
//! runtime dependencies.

#![cfg_attr(target_arch = "wasm32", no_std)]

extern crate alloc;

mod jit_bridge;

use alloc::boxed::Box;
use core::cell::UnsafeCell;
use core::mem::size_of;

use ft891_sim_core::board::{Board, FLASH_SIZE, IO_EXT_SIZE, IO_SIZE, LCD_FB_SIZE, RAM_SIZE};
use ft891_sim_core::c674x::{
    C674xCachedPkt, C674xInsn, C674xOp, C674xPktCache, C674xSploopTpl, COLD_POOL_CAP, L2_HW_COUNT,
    OP_POOL_CAP, PKT_POOL_CAP, SPLOOP_CACHE_CAP,
};
use ft891_sim_core::dsp_audio::{AudioScene, DspAudioEngine};
use ft891_sim_core::dsp_board::{DSP_L2_SIZE, DspBoard};
use ft891_sim_core::fram::FRAM_SIZE;
use ft891_sim_core::snapshot::{SNAPSHOT_MAX_BYTES, SNAPSHOT_SCHEMA_VERSION};

use jit_bridge::{WasmAotHook, aot_invalidate_if_armed};

pub use jit_bridge::{
    rt_accept_irq, rt_check_l2_write, rt_commit_wb_slow, rt_exec_cold16, rt_exec_cold32,
    rt_fp_slow_dpsp, rt_fp_slow_sp, rt_handle_ctrl, rt_mmio_read8, rt_mmio_read16, rt_mmio_read32,
    rt_mmio_read64, rt_mmio_write8, rt_mmio_write16, rt_mmio_write32, rt_mmio_write64,
    rt_on_l2_write, rt_set_fault, wasm_aot_discover, wasm_aot_discover_from_cache,
    wasm_call_aot_spike, wasm_cancel_staged_aot, wasm_code_page_mask_ptr,
    wasm_code_page_mask_watch_ptr, wasm_compute_targets, wasm_cpu_ptr, wasm_disc_cold_count,
    wasm_disc_cold_ptr, wasm_disc_op_count, wasm_disc_ops_ptr, wasm_disc_pkt_count,
    wasm_disc_pkts_ptr, wasm_disc_sploop_cold_base_ptr, wasm_disc_sploop_count,
    wasm_disc_sploops_ptr, wasm_enable_aot, wasm_get_aot_active, wasm_get_aot_code_gen,
    wasm_get_aot_slot, wasm_is_target_ptr, wasm_max_code_off_ptr, wasm_offset,
    wasm_pc_to_chunk_ptr, wasm_pc_to_sploop_ptr,
};

#[cfg(target_arch = "wasm32")]
mod wasm_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::{Cell, UnsafeCell};

    const PAGE_SIZE: usize = 65_536;
    /// 10 MiB static `.bss` bump slab: covers both `Board` slots (~1.8 MiB), the
    /// shared `DspBoard` (~4.2 MiB with 96-entry `SPLOOP` cache), and the reusable
    /// 512 KiB snapshot staging buffer without ever triggering `memory.grow()`, so JS
    /// views captured immediately after `WebAssembly.instantiate()` never detach.
    const ARENA_SIZE: usize = 10 * 1024 * 1024;

    #[repr(align(16))]
    struct StaticArena([u8; ARENA_SIZE]);

    struct ArenaCell(UnsafeCell<StaticArena>);

    // SAFETY: `ft891sim.wasm` runs inside a single-threaded WASM instance.
    unsafe impl Sync for ArenaCell {}

    #[allow(clippy::large_stack_arrays)]
    static ARENA: ArenaCell = ArenaCell(UnsafeCell::new(StaticArena([0; ARENA_SIZE])));

    /// Minimal single-threaded bump allocator backed by a `.bss` slab with
    /// `memory.grow` fallback.
    struct WasmBumpAlloc {
        next: Cell<usize>,
        end: Cell<usize>,
        in_grow_region: Cell<bool>,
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
                let base = unsafe { (*ARENA.0.get()).0.as_mut_ptr() } as usize;
                cur = base;
                end = base + ARENA_SIZE;
                self.end.set(end);
            }
            let aligned = (cur + align - 1) & !(align - 1);
            let Some(new_next) = aligned.checked_add(size) else {
                return core::ptr::null_mut();
            };
            if new_next <= end {
                self.next.set(new_next);
                return aligned as *mut u8;
            }

            // Fallback to `memory.grow` only if the 5 MiB `.bss` slab is exhausted.
            if !self.in_grow_region.get() {
                let base_pages = core::arch::wasm32::memory_size(0);
                cur = base_pages.saturating_mul(PAGE_SIZE);
                end = cur;
                self.in_grow_region.set(true);
                self.end.set(end);
            }
            let grow_aligned = (cur + align - 1) & !(align - 1);
            let Some(grow_next) = grow_aligned.checked_add(size) else {
                return core::ptr::null_mut();
            };
            if grow_next > end {
                let need = grow_next - end;
                let pages = need.div_ceil(PAGE_SIZE);
                let prev = core::arch::wasm32::memory_grow(0, pages);
                if prev == usize::MAX {
                    return core::ptr::null_mut();
                }
                let grown_base = prev.saturating_mul(PAGE_SIZE);
                let grown_end = grown_base.saturating_add(pages.saturating_mul(PAGE_SIZE));
                if grown_base > end {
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
                self.end.set(grown_end);
            }
            self.next.set(grow_next);
            grow_aligned as *mut u8
        }

        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {
            // Long-lived simulator allocations live for the lifetime of the WASM instance.
        }
    }

    #[global_allocator]
    static ALLOC: WasmBumpAlloc = WasmBumpAlloc {
        next: Cell::new(0),
        end: Cell::new(0),
        in_grow_region: Cell::new(false),
    };
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

const WASM_NUM_SLOTS: usize = 2;
const WASM_AUDIO_BUF_CAP: usize = 4_096;

struct WasmRuntime {
    boards: [Option<Box<Board>>; WASM_NUM_SLOTS],
    detached_dsp: Option<Box<DspBoard>>,
    dsp_dat_buf: [u8; DSP_L2_SIZE],
    snapshot_buf: Option<Box<[u8; SNAPSHOT_MAX_BYTES]>>,
    audio_tx_buf: [f32; WASM_AUDIO_BUF_CAP],
    audio_in_buf: [f32; WASM_AUDIO_BUF_CAP],
}

impl WasmRuntime {
    #[allow(clippy::large_stack_arrays)]
    const fn new() -> Self {
        Self {
            boards: [None, None],
            detached_dsp: None,
            dsp_dat_buf: [0; DSP_L2_SIZE],
            snapshot_buf: None,
            audio_tx_buf: [0.0; WASM_AUDIO_BUF_CAP],
            audio_in_buf: [0.0; WASM_AUDIO_BUF_CAP],
        }
    }

    fn snapshot_buf_mut(&mut self) -> &mut [u8; SNAPSHOT_MAX_BYTES] {
        self.snapshot_buf
            .get_or_insert_with(|| {
                let v: Box<[u8]> = alloc::vec![0u8; SNAPSHOT_MAX_BYTES].into_boxed_slice();
                match v.try_into() {
                    Ok(arr) => arr,
                    Err(_) => unreachable!("vec length matches SNAPSHOT_MAX_BYTES"),
                }
            })
            .as_mut()
    }

    fn slot_board_mut(&mut self, slot: u32) -> Option<&mut Board> {
        let idx = slot as usize;
        if idx >= WASM_NUM_SLOTS {
            return None;
        }
        let slot_entry = &mut self.boards[idx];
        Some(
            slot_entry
                .get_or_insert_with(|| Box::new(Board::new_zeroed()))
                .as_mut(),
        )
    }

    /// Returns the single pointer-stable shared [`DspBoard`], whether currently
    /// attached to slot 0, attached to slot 1, or detached.
    fn dsp_board_mut(&mut self) -> &mut DspBoard {
        for slot in &mut self.boards {
            if let Some(board) = slot.as_deref_mut()
                && board.dsp.is_some()
            {
                return board.dsp.as_deref_mut().expect("checked is_some");
            }
        }
        self.detached_dsp.get_or_insert_with(DspBoard::new_boxed)
    }

    /// Moves the single pointer-stable `Box<DspBoard>` out of whichever slot (or
    /// detached holding cell) currently owns it without reallocating.
    fn take_shared_dsp(&mut self) -> Box<DspBoard> {
        for slot in &mut self.boards {
            if let Some(board) = slot.as_deref_mut()
                && let Some(dsp) = board.detach_dsp()
            {
                return dsp;
            }
        }
        self.detached_dsp.take().unwrap_or_else(DspBoard::new_boxed)
    }

    fn detach_slot_dsp(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < WASM_NUM_SLOTS
            && let Some(board) = self.boards[idx].as_deref_mut()
            && let Some(dsp) = board.detach_dsp()
        {
            self.detached_dsp = Some(dsp);
        }
    }

    fn dsp_board_existing_mut(&mut self) -> Option<&mut DspBoard> {
        for slot in &mut self.boards {
            if let Some(board) = slot.as_deref_mut()
                && board.dsp.is_some()
            {
                return board.dsp.as_deref_mut();
            }
        }
        self.detached_dsp.as_deref_mut()
    }

    fn audio_engine_existing_mut(&mut self) -> Option<&mut DspAudioEngine> {
        self.dsp_board_existing_mut()?
            .state
            .audio_handler
            .as_deref_mut()?
            .as_any_mut()?
            .downcast_mut::<DspAudioEngine>()
    }

    fn audio_engine_mut(&mut self) -> &mut DspAudioEngine {
        let dsp = self.dsp_board_mut();
        let has_engine = dsp
            .state
            .audio_handler
            .as_deref_mut()
            .and_then(|h| h.as_any_mut())
            .and_then(|a| a.downcast_mut::<DspAudioEngine>())
            .is_some();
        if !has_engine {
            dsp.set_audio_handler(Some(Box::new(DspAudioEngine::new())));
        }
        dsp.state
            .audio_handler
            .as_deref_mut()
            .and_then(|h| h.as_any_mut())
            .and_then(|a| a.downcast_mut::<DspAudioEngine>())
            .expect("DspAudioEngine just attached")
    }
}

struct RuntimeCell(UnsafeCell<WasmRuntime>);

// SAFETY: `ft891sim.wasm` executes inside a single-threaded WASM instance.
unsafe impl Sync for RuntimeCell {}

static RUNTIME: RuntimeCell = RuntimeCell(UnsafeCell::new(WasmRuntime::new()));

#[inline]
unsafe fn runtime_mut() -> &'static mut WasmRuntime {
    // SAFETY: single-threaded WASM runtime.
    unsafe { &mut *RUNTIME.0.get() }
}

/// Internal bridge accessor returning the single pointer-stable shared [`DspBoard`].
pub(crate) unsafe fn dsp_board_mut() -> &'static mut DspBoard {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().dsp_board_mut() }
}

/// Returns the number of hosted dual-MCU radio slots (`2`: `0 = Stock`, `1 = Patched`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_slot_count() -> u32 {
    WASM_NUM_SLOTS as u32
}

/// Initializes (or re-initializes in place) radio slot `slot` (`0` or `1`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_init(slot: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    // Preserve the single shared `Box<DspBoard>` before `init_in_place` clears `board.dsp`.
    rt.detach_slot_dsp(slot);
    if let Some(b) = rt.slot_board_mut(slot) {
        b.init_in_place();
    }
}

/// Returns a writable pointer to `slot`'s 384 KiB `MAIN` flash buffer, or NULL if invalid.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_main_flash_ptr(slot: u32) -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(core::ptr::null_mut(), |b| b.main_mcu.flash.as_mut_ptr())
}

/// Returns a writable pointer to `slot`'s 384 KiB `PANEL` flash buffer, or NULL if invalid.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_panel_flash_ptr(slot: u32) -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(core::ptr::null_mut(), |b| b.panel_mcu.flash.as_mut_ptr())
}

/// Returns a writable pointer to `slot`'s 32 KiB SPI FRAM buffer, or NULL if invalid.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_fram_ptr(slot: u32) -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(core::ptr::null_mut(), |b| b.fram.data_mut().as_mut_ptr())
}

/// Returns a read-only pointer to `slot`'s 960-byte PANEL LCD framebuffer, or NULL if invalid.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_lcd_ptr(slot: u32) -> *const u8 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(core::ptr::null(), |b| b.lcd_framebuffer().as_ptr())
}

/// Returns the per-MCU H8SX flash size in bytes (`393_216`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_flash_size() -> u32 {
    FLASH_SIZE as u32
}

/// Returns the virtual SPI FRAM size in bytes (`32_768`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_fram_size() -> u32 {
    FRAM_SIZE as u32
}

/// Returns the PANEL monochrome LCD framebuffer size in bytes (`960`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_lcd_size() -> u32 {
    LCD_FB_SIZE as u32
}

/// Returns the DSP L2 RAM size in bytes (`262_144`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dsp_l2_size() -> u32 {
    DSP_L2_SIZE as u32
}

/// Returns the total linear-memory footprint of one dual-MCU [`Board`] slot (struct +
/// owned MCU flash/RAM/IO and FRAM buffers, excluding the shared DSP board).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_board_sizeof() -> u32 {
    let per_mcu = FLASH_SIZE + RAM_SIZE + IO_EXT_SIZE + IO_SIZE;
    (size_of::<Board>() + 2 * per_mcu + FRAM_SIZE) as u32
}

/// Returns the total linear-memory footprint of the shared [`DspBoard`] (struct +
/// owned L2 RAM, EDMA/McASP register files, and `wasm-slim` packet/`SPLOOP` cache).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dsp_board_sizeof() -> u32 {
    let regs = DSP_L2_SIZE + (0x1000 * 4) + (128 * 8 * 4) + (0x500 * 4);
    let cache = size_of::<C674xPktCache>()
        + L2_HW_COUNT * size_of::<u16>()
        + PKT_POOL_CAP * size_of::<C674xCachedPkt>()
        + OP_POOL_CAP * size_of::<C674xOp>()
        + COLD_POOL_CAP * size_of::<C674xInsn>()
        + SPLOOP_CACHE_CAP * size_of::<C674xSploopTpl>();
    (size_of::<DspBoard>() + size_of::<C674xSploopTpl>() + regs + cache) as u32
}

/// Returns a writable pointer to the shared 256 KiB DSP L2 RAM buffer.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dsp_l2_ptr() -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { dsp_board_mut().state.l2_ram.as_mut_ptr() }
}

/// Returns a writable pointer to the 256 KiB staging buffer for raw DSP `.dat` boot tables.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dsp_dat_ptr() -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().dsp_dat_buf.as_mut_ptr() }
}

/// Attaches the shared DSP board to `slot` and boots a raw L2 binary previously copied into
/// [`wasm_dsp_l2_ptr`]. Returns `1` on success, `0` on failure.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_load_dsp_bin(slot: u32, len: u32, entry_pc: u32) -> i32 {
    if (slot as usize) >= WASM_NUM_SLOTS || len == 0 || (len as usize) > DSP_L2_SIZE {
        return 0;
    }
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let mut dsp = rt.take_shared_dsp();
    aot_invalidate_if_armed(&mut dsp.cpu);
    let Some(b) = rt.slot_board_mut(slot) else {
        rt.detached_dsp = Some(dsp);
        return 0;
    };
    b.attach_dsp(dsp);
    i32::from(b.load_dsp_l2_in_place(len as usize, entry_pc))
}

/// Attaches the shared DSP board to `slot`, validates and loads a TI C674x `.dat` boot table
/// previously copied into [`wasm_dsp_dat_ptr`], and detaches on validation failure.
/// Returns `1` on success, `0` on failure.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_load_dsp_dat(slot: u32, len: u32) -> i32 {
    if (slot as usize) >= WASM_NUM_SLOTS || len == 0 || (len as usize) > DSP_L2_SIZE {
        return 0;
    }
    // SAFETY: single-threaded WASM runtime; `dsp_dat_buf` and `boards[slot]` are disjoint fields.
    let rt = unsafe { runtime_mut() };
    let dsp = rt.take_shared_dsp();
    let idx = slot as usize;
    let board = rt.boards[idx]
        .get_or_insert_with(|| Box::new(Board::new_zeroed()))
        .as_mut();
    board.attach_dsp(dsp);
    let ok = board.load_dsp_dat(&rt.dsp_dat_buf[..len as usize]);
    if ok {
        if let Some(d) = board.dsp.as_deref_mut() {
            aot_invalidate_if_armed(&mut d.cpu);
        }
        1
    } else {
        if let Some(d) = board.detach_dsp() {
            rt.detached_dsp = Some(d);
        }
        0
    }
}

/// Detaches the shared real DSP board from `slot`, returning `slot` to dual-MCU mock mode.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_detach_dsp(slot: u32) {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().detach_slot_dsp(slot) };
}

/// Enables or disables the fail-loudly DVS flash safety guard on `slot`'s attached DSP.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dsp_set_dvs_flash_guard(slot: u32, enabled: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot)
        && let Some(dsp) = b.dsp.as_deref_mut()
    {
        dsp.set_dvs_flash_guard(enabled != 0);
    }
}

/// Reads one byte from `slot`'s attached DSP L2 RAM (`0x1180_0000..0x1184_0000`), or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_read_dsp_l2(slot: u32, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.read_dsp_l2(addr)))
}

/// Resets both H8SX CPUs (and attached DSP, if any) in `slot`, preserving flash and FRAM.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_reset(slot: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.reset();
    }
}

/// Seeds the FRAM power-on marker and resets `slot` while preserving all other FRAM contents.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_power_cycle(slot: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.fram.seed_power_on();
        b.reset();
    }
}

/// Seeds `slot`'s FRAM power-on marker (`0x0008 = 0xa5`) and default alignment curves.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_seed_fram_power_on(slot: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.fram.seed_power_on();
    }
}

/// Advances `slot` by `ms` virtual milliseconds (dispatching attached DSP through the
/// WASM JIT hook when armed/active). Returns `0` on success, `-1` on invalid slot or fault.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_step_ms(slot: u32, ms: u32) -> i32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return -1;
    };
    b.sync_dsp_audio_params();
    let mut hook = WasmAotHook;
    if b.step_ms_with_dsp_aot(ms, Some(&mut hook)).is_ok() {
        0
    } else {
        -1
    }
}

/// Presses (`pressed != 0`) or releases (`pressed == 0`) front-panel/power key `key_id` (`0..14`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_key(slot: u32, key_id: u32, pressed: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_key(key_id, pressed != 0);
    }
}

/// Turns the main VFO dial encoder by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_turn_main_dial(slot: u32, delta: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.turn_main_dial(delta);
    }
}

/// Turns the MULTI knob by `delta` detents.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_turn_multi(slot: u32, delta: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.turn_multi(delta);
    }
}

/// Turns secondary encoder `enc3` (`PANEL 0xfffb26`) by `delta` counts.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_turn_enc3(slot: u32, delta: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.turn_enc3(delta);
    }
}

/// Sets PANEL `AN0` AF/RF/SQL potentiometer ADC value (`0..=255`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_af_pot(slot: u32, val: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_af_pot((val & 0xff) as u8);
    }
}

/// Sets `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0..=255`, `0` = idle).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_rem_adc(slot: u32, val: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_rem_adc((val & 0xff) as u8);
    }
}

/// Returns the current `MAIN AN5` (`REM` / FH-2 remote keypad ladder) ADC sample (`0..=255`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_rem_adc(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.rem_adc()))
}

/// Sets microphone and rear-data PTT inputs.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_ptt(slot: u32, mic_ptt: i32, data_ptt: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_ptt(mic_ptt != 0, data_ptt != 0);
    }
}

/// Sets CW paddle dot/dash and external `TX-REQ` inputs.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_cw_key(slot: u32, dot: i32, dash: i32, tx_req: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_cw_key(dot != 0, dash != 0, tx_req != 0);
    }
}

/// Attaches or detaches the virtual FC-50 external tuner on `MAIN SCI6`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_fc50(slot: u32, attached: i32, wait_ms: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_fc50(attached != 0, wait_ms);
    }
}

/// Configures the virtual FC-50 antenna load VSWR and relay tune duration.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_fc50_load(
    slot: u32,
    antenna_swr10: u32,
    matched_swr10: u32,
    tune_ms: u32,
) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_fc50_load(
            (antenna_swr10 & 0xff) as u8,
            (matched_swr10 & 0xff) as u8,
            tune_ms,
        );
    }
}

/// Configures the virtual ATAS-120A motorized whip antenna.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_atas(
    slot: u32,
    attached: i32,
    pos_um: i32,
    min_swr10: u32,
    coast_ms: u32,
    overcurrent: i32,
) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_atas(
            attached != 0,
            pos_um,
            (min_swr10 & 0xff) as u8,
            coast_ms,
            overcurrent != 0,
        );
    }
}

/// Enables or disables synthetic HF scope beacons on `MAIN AN3`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_rf_scope(slot: u32, enabled: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_rf_scope(enabled != 0);
    }
}

/// Enables or disables baud-accurate `MAIN SCI4` (CAT) UART pacing (`0` = fast default).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_cat_baud_accurate(slot: u32, enabled: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_cat_baud_accurate(enabled != 0);
    }
}

/// Returns `1` if baud-accurate `MAIN SCI4` (CAT) UART pacing is enabled, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cat_baud_accurate(slot: u32) -> i32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| i32::from(b.cat_baud_accurate()))
}

/// Overrides MAIN and PANEL watchdog timer deadlines in ms (`0` = hardware timing).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_wdt_timeout(slot: u32, main_timeout_ms: u32, panel_timeout_ms: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_wdt_timeout(main_timeout_ms, panel_timeout_ms);
    }
}

/// Sets virtual RX/TX meter and ADC samples.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_meters(
    slot: u32,
    smeter: u32,
    vdd_adc: u32,
    fwd_power: u32,
    rev_power: u32,
    alc: u32,
    id_cur: u32,
    tx_comp: u32,
) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_meters(
            smeter as u8,
            vdd_adc as u8,
            fwd_power as u8,
            rev_power as u8,
            alc as u8,
            id_cur as u8,
            tx_comp as u8,
        );
    }
}

/// Configures mock DVS playback duration and empty-slot bitmask across all 5 channels.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_dvs_playback(slot: u32, duration_ms: u32, empty_mask: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_dvs_playback(duration_ms, (empty_mask & 0x1f) as u8);
    }
}

/// Configures a single mock DVS voice memory channel (`0..5`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_dvs_channel(slot: u32, ch: u32, duration_ms: u32, empty: i32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(b) = rt.slot_board_mut(slot) {
        b.set_dvs_channel((ch & 0xff) as u8, duration_ms, empty != 0);
    }
}

/// Writes one ASCII byte into `slot`'s virtual CAT UART (`MAIN SCI4`). Returns `1` or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cat_write_byte(slot: u32, byte_val: u32) -> i32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return 0;
    };
    let buf = [(byte_val & 0xff) as u8];
    b.cat_write(&buf) as i32
}

/// Pops one byte from `slot`'s CAT TX ring, or returns `-1` if empty / invalid slot.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cat_read_byte(slot: u32) -> i32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return -1;
    };
    let mut buf = [0u8; 1];
    if b.cat_read(&mut buf) == 0 {
        -1
    } else {
        i32::from(buf[0])
    }
}

/// Returns total simulated milliseconds elapsed on `slot`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_sim_ms(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot).map_or(0, |b| b.sim_ms as u32)
}

/// Returns `slot`'s PANEL LED latch byte (`0xfffba6`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_leds(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.panel_leds()))
}

/// Returns `slot`'s supply voltage reading in decivolts from `MAIN` RAM (`0xff2449`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_vdd_dv(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.read_main_ram(0x00ff_2449)))
}

/// Returns cumulative byte writes to `slot`'s PANEL LCD framebuffer.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_lcd_writes(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot).map_or(0, |b| b.lcd_write_count)
}

/// Returns `slot`'s `MAIN` H8SX CPU status code.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_main_status(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.main_cpu.status as u8))
}

/// Returns `slot`'s `PANEL` H8SX CPU status code.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_panel_status(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.panel_cpu.status as u8))
}

/// Returns `slot`'s `MAIN` H8SX CPU fault PC.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_main_fault_pc(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot).map_or(0, |b| b.main_cpu.fault_pc)
}

/// Returns `slot`'s `PANEL` H8SX CPU fault PC.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_panel_fault_pc(slot: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot).map_or(0, |b| b.panel_cpu.fault_pc)
}

/// Reads one byte from `slot`'s `MAIN` on-chip RAM (`0xff2000..=0xffbfff`), or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_read_main_ram(slot: u32, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.read_main_ram(addr)))
}

/// Reads one byte from `slot`'s `PANEL` on-chip RAM (`0xff2000..=0xffbfff`), or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_read_panel_ram(slot: u32, addr: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.slot_board_mut(slot)
        .map_or(0, |b| u32::from(b.read_panel_ram(addr)))
}

/// Compact mock/wire-tap DSP state field getter (`field_id` `0..=37`) for JS telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_dsp_field(slot: u32, field_id: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return 0;
    };
    let s = &b.dsp_mock.state;
    let dvs = b.dsp_mock.dvs_state();
    match field_id {
        0 => u32::from(s.version_major),
        1 => u32::from(s.version_minor),
        2 => u32::from(s.link_ready),
        3 => u32::from(s.tx_active),
        4 => u32::from(s.rx_mode),
        5 => u32::from(s.tx_mode),
        6 => u32::from(s.agc_enable),
        7 => u32::from(s.agc_mode),
        8 => u32::from(s.rx_if_shift),
        9 => u32::from(s.cw_pitch_10hz),
        10 => u32::from(s.dnr_level),
        11 => u32::from(s.auto_notch),
        12 => u32::from(s.manual_notch),
        13 => u32::from(s.contour_freq),
        14 => u32::from(s.apf),
        15 => u32::from(s.nb_cfg),
        16 => u32::from(s.nb_level),
        17 => s.cmd_count,
        18 => s.poll_count,
        20..=26 => u32::from(s.width_code[(field_id - 20) as usize]),
        27 => u32::from(dvs.mode.as_u8()),
        28 => u32::from(dvs.active_ch),
        29 => dvs.elapsed_ms,
        30 => dvs.remaining_ms,
        31 => u32::from(dvs.empty_mask),
        32 => dvs.event_seq,
        33..=37 => dvs.duration_ms[(field_id - 33) as usize],
        _ => 0,
    }
}

/// Compact real `C6746` DSP runtime/profiler/guard telemetry getter (`field_id` `0..=40`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_dsp_rt_field(slot: u32, field_id: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return 0;
    };
    let Some(d) = b.dsp.as_deref() else {
        return 0;
    };
    match field_id {
        0 => 1,
        1 => u32::from(b.dsp_in_reset),
        2 => u32::from(d.cpu.status),
        3 => u32::from(d.state.reached_main),
        4 => u32::from(d.cpu.aot_active != 0),
        5 => u32::from(d.state.dvs_flash_guard),
        6 => u32::from(d.state.dvs_guard_trip as u8),
        7 => d.cpu.pc,
        8 => d.cpu.fault_pc,
        9 => d.cpu.fault_addr,
        10 => d.state.dvs_guard_pc,
        11 => d.state.dvs_guard_addr,
        12 => d.cpu.cycle as u32,
        13 => (d.cpu.cycle >> 32) as u32,
        14 => d.cpu.active_cycles as u32,
        15 => (d.cpu.active_cycles >> 32) as u32,
        16 => d.cpu.idle_cycles as u32,
        17 => (d.cpu.idle_cycles >> 32) as u32,
        18 => d.state.megpd_sleep_cycles as u32,
        19 => (d.state.megpd_sleep_cycles >> 32) as u32,
        20 => d.state.int5_frames as u32,
        21 => d.state.audio_frames_published as u32,
        22 => d.state.audio_frames_consumed as u32,
        23 => d.state.audio_frame_overruns as u32,
        24 => d.state.emifa_writes as u32,
        25 => d.state.emifa_sbl_faults as u32,
        26 => d.state.uart_rx_count as u32,
        27 => d.state.uart_tx_count as u32,
        28 => d.state.spi1_transfers as u32,
        29 => d.state.profile.int5_overruns as u32,
        30 => d.state.profile.frame4ms_overruns as u32,
        31 => d.state.tx_audio_blocks as u32,
        32 => d.state.tx_audio_checksum as u32,
        33 => (d.state.tx_audio_checksum >> 32) as u32,
        34 => d.cpu.cache.as_deref().map_or(0, |c| c.pkt_count),
        35 => d.state.profile.gp1_1_high_cycles as u32,
        36 => (d.state.profile.gp1_1_high_cycles >> 32) as u32,
        37 => d.state.profile.int5_cycles_max as u32,
        38 => d.state.profile.frame4ms_active_max as u32,
        39 => d.state.profile.gp1_0_high_cycles as u32,
        40 => (d.state.profile.gp1_0_high_cycles >> 32) as u32,
        _ => 0,
    }
}

/// Compact board peripheral/watchdog/performance telemetry getter (`field_id` `0..=27`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_get_board_field(slot: u32, field_id: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let Some(b) = rt.slot_board_mut(slot) else {
        return 0;
    };
    match field_id {
        0 => b.main_mcu.wdt.kick_count,
        1 => b.panel_mcu.wdt.kick_count,
        2 => b.main_mcu.wdt.max_gap_ms,
        3 => b.panel_mcu.wdt.max_gap_ms,
        4 => b.main_mcu.wdt.overflow_count,
        5 => b.panel_mcu.wdt.overflow_count,
        6 => u32::from((b.main_mcu.wdt.tcsr & 0x20) != 0),
        7 => u32::from((b.panel_mcu.wdt.tcsr & 0x20) != 0),
        8 => u32::from(b.fc50.attached),
        9 => u32::from(b.fc50.wait_active),
        10 => b.fc50.cmd_count,
        11 => (b.main_cpu.insns / 1000) as u32,
        12 => (b.panel_cpu.insns / 1000) as u32,
        13 => u32::from(b.panel_adc_an0),
        14 => u32::from(b.sidetone_hz()),
        15 => u32::from(b.rf_scope_enabled),
        16 => u32::from(b.fc50.matched),
        17 => u32::from(b.fc50.bypassed),
        18 => u32::from(b.fc50.swr10),
        19 => u32::from(b.fc50.mem_count),
        20 => b.fc50.tune_count,
        21 => u32::from(b.atas.attached),
        22 => u32::from(b.atas.motor_dir),
        23 => b.atas.pos_um as u32,
        24 => b.atas.target_um as u32,
        25 => u32::from(b.atas.swr10),
        26 => u32::from(b.atas.overcurrent),
        27 => b.atas.move_ms,
        _ => 0,
    }
}

fn find_audio_engine_mut<'a>(
    boards: &'a mut [Option<Box<Board>>; WASM_NUM_SLOTS],
    detached_dsp: &'a mut Option<Box<DspBoard>>,
) -> Option<&'a mut DspAudioEngine> {
    let dsp = 'find: {
        for slot in boards {
            if let Some(board) = slot.as_deref_mut()
                && board.dsp.is_some()
            {
                break 'find board.dsp.as_deref_mut();
            }
        }
        detached_dsp.as_deref_mut()
    }?;
    dsp.state
        .audio_handler
        .as_deref_mut()?
        .as_any_mut()?
        .downcast_mut::<DspAudioEngine>()
}

/// Enables (`enable != 0`) or disables (`enable == 0`) live `McASP0` 96 kHz ↔ 48 kHz
/// `WebAudio` synthesis and capture on the shared DSP board.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_enable(enable: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if enable != 0 {
        rt.audio_engine_mut().set_enabled(true);
    } else if let Some(eng) = rt.audio_engine_existing_mut() {
        eng.set_enabled(false);
    }
}

/// Configures the virtual HF band scene (`0=Off`, `1=HfBand`, `2=CwPileup`, `3=TestBench`),
/// band noise percentage (`0..=100`), broadband QRN impulses, and coherent TX IF monitor.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_set_scene(
    scene: u32,
    noise_pct: u32,
    qrn_enable: u32,
    tx_mon_enable: u32,
) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.audio_engine_mut().set_scene(
        AudioScene::from_u32(scene),
        noise_pct,
        qrn_enable != 0,
        tx_mon_enable != 0,
    );
}

/// Returns a read-only pointer to the 4,096-float `48 kHz` speaker/TX-monitor staging buffer.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_tx_buf_ptr() -> *const f32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().audio_tx_buf.as_ptr() }
}

/// Drains up to `max_samples` (clamped to `4_096`) `48 kHz` `f32` samples from the DSP
/// audio output ring into [`wasm_audio_tx_buf_ptr`]. Returns the number of samples drained.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_drain_tx(max_samples: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let cap = (max_samples as usize).min(WASM_AUDIO_BUF_CAP);
    if cap == 0 {
        return 0;
    }
    let Some(eng) = find_audio_engine_mut(&mut rt.boards, &mut rt.detached_dsp) else {
        return 0;
    };
    eng.drain_tx_f32(&mut rt.audio_tx_buf[..cap]) as u32
}

/// Returns a writable pointer to the 4,096-float `48 kHz` host audio input staging buffer
/// (used by both [`wasm_audio_push_mic`] and [`wasm_audio_push_rx_voice`]).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_in_buf_ptr() -> *mut f32 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().audio_in_buf.as_mut_ptr() }
}

/// Pushes `count` (clamped to `4_096`) `48 kHz` mono `f32` samples from
/// [`wasm_audio_in_buf_ptr`] into the TX mic ring (`McASP0` `slot1`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_push_mic(count: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let n = (count as usize).min(WASM_AUDIO_BUF_CAP);
    if n == 0 {
        return 0;
    }
    let _ = rt.audio_engine_mut();
    let Some(eng) = find_audio_engine_mut(&mut rt.boards, &mut rt.detached_dsp) else {
        return 0;
    };
    eng.push_mic_f32(&rt.audio_in_buf[..n]) as u32
}

/// Pushes `count` (clamped to `4_096`) `48 kHz` mono `f32` samples from
/// [`wasm_audio_in_buf_ptr`] into the external RX voice ring (Hilbert-modulated onto
/// `24 kHz` 3rd IF at the active VFO frequency).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_push_rx_voice(count: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let n = (count as usize).min(WASM_AUDIO_BUF_CAP);
    if n == 0 {
        return 0;
    }
    let _ = rt.audio_engine_mut();
    let Some(eng) = find_audio_engine_mut(&mut rt.boards, &mut rt.detached_dsp) else {
        return 0;
    };
    eng.push_rx_voice_f32(&rt.audio_in_buf[..n]) as u32
}

/// Clears any queued external RX voice samples.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_clear_rx_voice() {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(eng) = rt.audio_engine_existing_mut() {
        eng.clear_rx_voice();
    }
}

/// Configures real stereo SDR I/Q reception (`center_hz`, `sample_rate_hz`, `swap_iq != 0`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_set_rx_iq(center_hz: u32, sample_rate_hz: u32, swap_iq: u32) {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    rt.audio_engine_mut()
        .set_rx_iq_config(center_hz, sample_rate_hz, swap_iq != 0);
}

/// Pushes `complex_frames` interleaved `(I, Q)` float pairs (clamped to `2_048` frames = `4_096`
/// floats) from [`wasm_audio_in_buf_ptr`] into the stereo RX I/Q mixer and 64-bin FFT scope.
/// Returns the number of complex frames accepted.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_push_rx_iq(complex_frames: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let frames = (complex_frames as usize).min(WASM_AUDIO_BUF_CAP / 2);
    if frames == 0 {
        return 0;
    }
    let _ = rt.audio_engine_mut();
    let Some(eng) = find_audio_engine_mut(&mut rt.boards, &mut rt.detached_dsp) else {
        return 0;
    };
    eng.push_rx_iq_interleaved_f32(&rt.audio_in_buf[..frames * 2]) as u32
}

/// Clears any queued stereo RX I/Q samples and resets the I/Q scope spectrum.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_clear_rx_iq() {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    if let Some(eng) = rt.audio_engine_existing_mut() {
        eng.clear_rx_iq();
    }
}

/// Compact live audio telemetry getter (`field_id` `0..=12`) for `slot`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_audio_get_stat(slot: u32, field_id: u32) -> u32 {
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    match field_id {
        6 => rt
            .slot_board_mut(slot)
            .map_or(0, |b| u32::from(b.rx_hw_muted())),
        7 => rt
            .slot_board_mut(slot)
            .map_or(0, |b| u32::from(b.af_dac_value())),
        8 => rt
            .slot_board_mut(slot)
            .map_or(0, |b| u32::from(b.scope_active())),
        _ => {
            let Some(eng) = rt.audio_engine_existing_mut() else {
                return 0;
            };
            let st = eng.stats();
            match field_id {
                0 => st.tx_ring_avail,
                1 => st.mic_ring_avail,
                2 => st.rx_voice_avail,
                3 => st.tx_if_peak_q15,
                4 => st.tx_if_rms_q15,
                5 => st.rx_if_rms_q15,
                9 => u32::from(eng.is_enabled()),
                10 => st.iq_ring_avail,
                11 => st.iq_center_hz,
                12 => st.iq_sample_rate_hz,
                _ => 0,
            }
        }
    }
}

/// Returns the binary snapshot wire schema version supported by this WASM build.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_snapshot_schema_version() -> u32 {
    SNAPSHOT_SCHEMA_VERSION
}

/// Returns the byte capacity of the reusable snapshot staging buffer.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_snapshot_buf_cap() -> u32 {
    SNAPSHOT_MAX_BYTES as u32
}

/// Returns a pointer to the reusable 512 KiB snapshot staging buffer in linear memory.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_snapshot_buf_ptr() -> *mut u8 {
    // SAFETY: single-threaded WASM runtime.
    unsafe { runtime_mut().snapshot_buf_mut().as_mut_ptr() }
}

/// Exports `slot`'s complete mutable board (and attached DSP) state into the snapshot
/// staging buffer, returning the byte length (`> 0`) on success or `< 0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_snapshot_export(slot: u32) -> i32 {
    let idx = slot as usize;
    if idx >= WASM_NUM_SLOTS {
        return -1;
    }
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    // Ensure buffer is allocated before borrowing `rt.boards[idx]` and `rt.snapshot_buf` disjointly.
    let _ = rt.snapshot_buf_mut();
    let Some(board) = rt.boards[idx].as_deref() else {
        return -2;
    };
    let Some(buf) = rt.snapshot_buf.as_deref_mut() else {
        return -3;
    };
    match board.export_snapshot_into(&mut buf[..]) {
        Ok(len) => i32::try_from(len).unwrap_or(-4),
        Err(_) => -5,
    }
}

/// Restores `slot`'s mutable board (and attached DSP) state from `len` bytes staged at
/// [`wasm_snapshot_buf_ptr`], invalidating any armed AOT state. Returns `1` on success, `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_snapshot_import(slot: u32, len: u32) -> i32 {
    let idx = slot as usize;
    let len_usize = len as usize;
    if idx >= WASM_NUM_SLOTS || len_usize == 0 || len_usize > SNAPSHOT_MAX_BYTES {
        return 0;
    }
    // SAFETY: single-threaded WASM runtime.
    let rt = unsafe { runtime_mut() };
    let _ = rt.snapshot_buf_mut();
    let Some(board) = rt.boards[idx].as_deref_mut() else {
        return 0;
    };
    let Some(buf) = rt.snapshot_buf.as_deref() else {
        return 0;
    };
    if board.import_snapshot(&buf[..len_usize]).is_err() {
        return 0;
    }
    if let Some(dsp) = board.dsp.as_deref_mut() {
        aot_invalidate_if_armed(&mut dsp.cpu);
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_sizes_and_offsets_match_web_contract() {
        assert_eq!(wasm_slot_count(), 2);
        assert_eq!(wasm_flash_size(), 393_216);
        assert_eq!(wasm_fram_size(), 32_768);
        assert_eq!(wasm_lcd_size(), 960);
        assert_eq!(wasm_dsp_l2_size(), 262_144);

        let board_sz = wasm_board_sizeof();
        let dsp_sz = wasm_dsp_board_sizeof();
        assert!(board_sz < 1_100_000, "board_sz={board_sz}");
        assert!(dsp_sz > 500_000 && dsp_sz < 4_500_000, "dsp_sz={dsp_sz}");

        assert_eq!(wasm_offset(0), 0); // gpr
        assert_eq!(wasm_offset(1), 256); // ctrl
        assert_eq!(wasm_offset(47), 20); // JitPktRec
        assert_eq!(wasm_offset(48), 16); // C674xOp
        assert_eq!(wasm_offset(69), 24); // LOOP_STEADY_CAP (wasm-slim)
        assert_eq!(wasm_offset(72), 0); // out-of-range default
    }

    static RUNTIME_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn pointers_stay_stable_across_reinit_and_dsp_moves() {
        let _guard = RUNTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        wasm_init(0);
        wasm_init(1);
        let fram0_a = wasm_fram_ptr(0);
        let flash0_a = wasm_main_flash_ptr(0);
        let cpu_a = wasm_cpu_ptr();
        let l2_a = wasm_dsp_l2_ptr();

        // Re-init must reuse buffers in place without changing pointers.
        wasm_init(0);
        assert_eq!(wasm_fram_ptr(0), fram0_a);
        assert_eq!(wasm_main_flash_ptr(0), flash0_a);

        // Moving shared DSP across slots and detaching must keep cpu/l2 pointers stable.
        assert_eq!(wasm_load_dsp_bin(0, 16, 0x1180_0400), 1);
        assert_eq!(wasm_cpu_ptr(), cpu_a);
        assert_eq!(wasm_dsp_l2_ptr(), l2_a);
        assert_eq!(wasm_get_dsp_rt_field(0, 0), 1);
        assert_eq!(wasm_get_dsp_rt_field(1, 0), 0);

        assert_eq!(wasm_load_dsp_bin(1, 16, 0x1180_0400), 1);
        assert_eq!(wasm_cpu_ptr(), cpu_a);
        assert_eq!(wasm_dsp_l2_ptr(), l2_a);
        assert_eq!(wasm_get_dsp_rt_field(0, 0), 0);
        assert_eq!(wasm_get_dsp_rt_field(1, 0), 1);

        wasm_detach_dsp(1);
        assert_eq!(wasm_cpu_ptr(), cpu_a);
        assert_eq!(wasm_dsp_l2_ptr(), l2_a);
        assert_eq!(wasm_get_dsp_rt_field(1, 0), 0);
    }

    #[test]
    fn wasm_audio_exports_push_drain_and_report_stats() {
        let _guard = RUNTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        wasm_init(0);
        wasm_audio_enable(1);
        assert_eq!(wasm_audio_get_stat(0, 9), 1);
        wasm_audio_set_scene(3, 10, 0, 1);

        let in_ptr = wasm_audio_in_buf_ptr();
        assert!(!in_ptr.is_null());
        let tx_ptr = wasm_audio_tx_buf_ptr();
        assert!(!tx_ptr.is_null());

        // SAFETY: test runs single-threaded on valid 4096-float staging buffer.
        unsafe {
            for i in 0..64 {
                *in_ptr.add(i) = 0.25;
            }
        }
        assert_eq!(wasm_audio_push_mic(64), 64);
        assert_eq!(wasm_audio_get_stat(0, 1), 64);

        assert_eq!(wasm_audio_push_rx_voice(32), 32);
        assert_eq!(wasm_audio_get_stat(0, 2), 32);
        wasm_audio_clear_rx_voice();
        assert_eq!(wasm_audio_get_stat(0, 2), 0);

        wasm_audio_set_rx_iq(14_030_000, 48_000, 0);
        assert_eq!(wasm_audio_push_rx_iq(32), 32);
        assert_eq!(wasm_audio_get_stat(0, 10), 32);
        assert_eq!(wasm_audio_get_stat(0, 11), 14_030_000);
        assert_eq!(wasm_audio_get_stat(0, 12), 48_000);
        wasm_audio_clear_rx_iq();
        assert_eq!(wasm_audio_get_stat(0, 10), 0);

        // Drain returns 0 when nothing has been written by McASP0 yet.
        assert_eq!(wasm_audio_drain_tx(64), 0);

        // Disable resets rings cleanly.
        wasm_audio_enable(0);
        assert_eq!(wasm_audio_get_stat(0, 9), 0);
        assert_eq!(wasm_audio_get_stat(0, 1), 0);
    }

    #[test]
    fn wasm_snapshot_exports_roundtrip_dual_and_tri_mcu() {
        let _guard = RUNTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(wasm_snapshot_schema_version(), SNAPSHOT_SCHEMA_VERSION);
        assert_eq!(wasm_snapshot_buf_cap(), SNAPSHOT_MAX_BYTES as u32);

        wasm_init(0);
        wasm_init(1);
        assert_eq!(wasm_rem_adc(0), 0);
        assert_eq!(wasm_rem_adc(99), 0);
        wasm_set_rem_adc(0, 0x5c);
        assert_eq!(wasm_rem_adc(0), 0x5c);
        assert_eq!(wasm_load_dsp_bin(1, 16, 0x1180_0400), 1);
        let cpu_before = wasm_cpu_ptr();
        let l2_before = wasm_dsp_l2_ptr();

        let len0 = wasm_snapshot_export(0);
        assert!(len0 > 24, "dual-mcu snapshot export failed: {len0}");
        let buf_ptr = wasm_snapshot_buf_ptr();
        assert!(!buf_ptr.is_null());
        // SAFETY: `len0` bytes were just written into `snapshot_buf`.
        let snap0 = unsafe { core::slice::from_raw_parts(buf_ptr, len0 as usize).to_vec() };

        let len1 = wasm_snapshot_export(1);
        assert!(
            len1 > len0,
            "tri-mcu snapshot should include DSP state: {len1} <= {len0}"
        );

        // Cross-mode import (Tri-MCU snapshot into dual-MCU slot 0) must fail closed.
        assert_eq!(wasm_snapshot_import(0, len1 as u32), 0);

        // Matching import succeeds and keeps shared DSP pointers stable.
        assert_eq!(wasm_snapshot_import(1, len1 as u32), 1);
        assert_eq!(wasm_cpu_ptr(), cpu_before);
        assert_eq!(wasm_dsp_l2_ptr(), l2_before);

        // SAFETY: `snap0.len()` <= `SNAPSHOT_MAX_BYTES`.
        unsafe {
            core::ptr::copy_nonoverlapping(snap0.as_ptr(), buf_ptr, snap0.len());
        }
        wasm_set_rem_adc(0, 0);
        assert_eq!(wasm_rem_adc(0), 0);
        assert_eq!(wasm_snapshot_import(0, snap0.len() as u32), 1);
        assert_eq!(wasm_rem_adc(0), 0x5c);
        wasm_set_rem_adc(0, 0);
        assert_eq!(wasm_rem_adc(0), 0);
        wasm_detach_dsp(1);
    }
}
