//! Feature-gated per-CPU execution observer (`#[cfg(feature = "observer")]`).
//!
//! The `observer` Cargo feature is enabled by default (`default = ["observer"]`;
//! compile it out with `--no-default-features` or `--features wasm-slim`), while
//! attaching an [`H8sxObserver`] to a CPU run is opt-in per call. Supports both
//! buffered event collection inside [`H8sxObserver`] and chronological streaming
//! into an [`ObsSink`].

use alloc::vec::Vec;

use super::{ADDR_MASK, H8sxCpu, ObsHook};

/// Observer protocol version.
pub const OBS_PROTOCOL_VERSION: u32 = 1;

/// Watch rule flag: match data reads.
pub const OBS_WATCH_READ: u32 = 0x01;
/// Watch rule flag: match data writes.
pub const OBS_WATCH_WRITE: u32 = 0x02;
/// Watch rule flag: match vector table reads.
pub const OBS_WATCH_VECTOR: u32 = 0x04;
/// Watch rule flag: match exception frame pushes/pops.
pub const OBS_WATCH_EXC: u32 = 0x08;
/// Watch rule flag: match control edges touching `[lo, hi)`.
pub const OBS_WATCH_CONTROL: u32 = 0x10;
/// Watch rule flag: range applies to instruction-start PC.
pub const OBS_WATCH_ORIGIN: u32 = 0x20;
/// Watch rule flag: range applies to accessed bytes.
pub const OBS_WATCH_DEST: u32 = 0x40;
/// Watch rule flag: match all control edges (`lo`/`hi` ignored).
pub const OBS_WATCH_CONTROL_ALL: u32 = 0x80;

/// Event metadata flag: `er[0..8]`, `ccr`, and `exr` are populated.
pub const OBS_FLAG_HAS_REGS: u8 = 0x01;
/// Event metadata flag: executed inside a `BRA/S` delay slot.
pub const OBS_FLAG_DELAY_SLOT: u8 = 0x02;

/// Board identifier tagged on each [`ObsEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObsBoard {
    /// Standalone ELF or unit-test CPU.
    Elf = 0,
    /// FT-891 MAIN `H8SX/1653` CPU.
    Main = 1,
    /// FT-891 PANEL `H8SX/1653` CPU.
    Panel = 2,
}

/// Kind of observed CPU memory or control-flow event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ObsEventKind {
    /// Data bus read (1, 2, or 4 bytes).
    DataRead = 1,
    /// Data bus write (1, 2, or 4 bytes).
    DataWrite = 2,
    /// Vector table 32-bit read.
    VectorRead = 3,
    /// Exception stack frame pop (`RTE` / `RTE/L`).
    ExcRead = 4,
    /// Exception stack frame push (IRQ / `TRAPA`).
    ExcWrite = 5,
    /// Subroutine call (`BSR`, `JSR`).
    EdgeCall = 6,
    /// Subroutine return (`RTS`, `RTS/L`).
    EdgeReturn = 7,
    /// Branch or jump (`Bcc`, `BRA`, `JMP`).
    EdgeJump = 8,
    /// Delayed branch (`BRA/S`), emitted after the delay slot completes.
    EdgeBraS = 9,
    /// Trap entry (`TRAPA`).
    EdgeTrap = 10,
    /// Interrupt entry.
    EdgeIrq = 11,
    /// Return from exception (`RTE`, `RTE/L`).
    EdgeRte = 12,
    /// Host-recorded syscall edge.
    EdgeSyscall = 13,
}

/// Half-open 24-bit watch range `[lo, hi)` with `OBS_WATCH_*` bitmask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsRule {
    /// Inclusive start of 24-bit half-open `[lo, hi)` range.
    pub lo: u32,
    /// Exclusive end of 24-bit half-open `[lo, hi)` range.
    pub hi: u32,
    /// `OBS_WATCH_*` bitmask.
    pub flags: u32,
}

/// Single observed memory access or control-flow edge event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsEvent {
    /// 0-based monotonic sequence across matched events on this observer.
    pub seq: u64,
    /// Total executed instruction count at event.
    pub insn: u64,
    /// Foreground-only instruction count (paused during IRQ/trap).
    pub fg_insn: u64,
    /// Instruction-start PC (24-bit).
    pub pc: u32,
    /// Memory address or control target PC.
    pub addr: u32,
    /// Memory value or auxiliary value (`ret_pc` / `delay_pc` / vector).
    pub value: u32,
    /// `ER0..ER7` snapshot at control boundaries (`er[7]` always populated).
    pub er: [u32; 8],
    /// Originating board.
    pub board: ObsBoard,
    /// Event kind.
    pub kind: ObsEventKind,
    /// Access width (`1`, `2`, or `4` for memory accesses; `0` for control edges).
    pub width: u8,
    /// `CCR` at control boundary (`0` for memory accesses).
    pub ccr: u8,
    /// `EXR` at control boundary (`0` for memory accesses).
    pub exr: u8,
    /// `OBS_FLAG_*` bitmask.
    pub flags: u8,
    /// Active IRQ/trap nesting depth (`0` = foreground).
    pub irq_depth: u16,
    /// Auxiliary detail (trap vector, IRQ priority, syscall fd).
    pub aux: u16,
}

/// Streaming receiver for emitted [`ObsEvent`]s.
///
/// Automatically implemented for any `FnMut(ObsEvent)` closure so callers can
/// either pass a closure or a shared multiplexer struct that interleaves
/// MAIN, PANEL, and FRAM events in chronological order.
pub trait ObsSink {
    /// Receive a single emitted or flushed [`ObsEvent`].
    fn on_event(&mut self, ev: ObsEvent);
}

impl<F: FnMut(ObsEvent)> ObsSink for F {
    fn on_event(&mut self, ev: ObsEvent) {
        self(ev);
    }
}

/// Per-CPU execution observer (opt-in attachment) holding watch rules,
/// counters, and an optional bounded event buffer.
#[derive(Clone, Debug)]
pub struct H8sxObserver {
    /// Board identifier applied to emitted events.
    pub board: ObsBoard,
    /// Configured watch rules.
    pub rules: Vec<ObsRule>,
    /// Buffered events (up to [`Self::capacity`]).
    pub events: Vec<ObsEvent>,
    /// Maximum buffered events before flushing to a sink (or dropping when no
    /// sink is provided). `0` streams directly to the sink without buffering.
    pub capacity: usize,
    /// Maximum number of events to emit before dropping further matches.
    pub max_events: u64,
    /// Number of events emitted (buffered or delivered to a sink).
    pub emitted: u64,
    /// Total matched events (including dropped events).
    pub total_matched: u64,
    /// Matched events dropped due to `max_events` or full buffer without sink.
    pub dropped: u64,
    /// Bitwise OR of `rules[i].flags` for fast-path rejection.
    pub active_mask: u32,
}

impl H8sxObserver {
    /// Create a buffered execution observer with the given watch rules and limits.
    pub fn new(board: ObsBoard, rules: Vec<ObsRule>, capacity: usize, max_events: u64) -> Self {
        let active_mask = compute_active_mask(&rules);
        Self {
            board,
            rules,
            events: Vec::with_capacity(capacity.min(4096)),
            capacity,
            max_events,
            emitted: 0,
            total_matched: 0,
            dropped: 0,
            active_mask,
        }
    }

    /// Create an unbuffered streaming observer (`capacity = 0`) that delivers
    /// every matched event immediately to the supplied [`ObsSink`].
    pub fn new_streaming(board: ObsBoard, rules: Vec<ObsRule>, max_events: u64) -> Self {
        Self::new(board, rules, 0, max_events)
    }

    /// Replace the observer's watch rules and recompute `active_mask`.
    pub fn set_rules(&mut self, rules: Vec<ObsRule>) {
        self.active_mask = compute_active_mask(&rules);
        self.rules = rules;
    }

    /// Flush any buffered events to `sink`, emptying [`Self::events`].
    pub fn flush(&mut self, sink: &mut (dyn ObsSink + '_)) {
        for ev in self.events.drain(..) {
            sink.on_event(ev);
        }
    }

    fn emit(&mut self, mut ev: ObsEvent, sink: Option<&mut (dyn ObsSink + '_)>) {
        ev.board = self.board;
        ev.seq = self.total_matched;
        self.total_matched += 1;
        if self.emitted >= self.max_events {
            self.dropped += 1;
            return;
        }
        if self.capacity == 0 {
            if let Some(s) = sink {
                self.emitted += 1;
                s.on_event(ev);
            } else {
                self.dropped += 1;
            }
            return;
        }
        if self.events.len() >= self.capacity {
            if let Some(s) = sink {
                for buffered in self.events.drain(..) {
                    s.on_event(buffered);
                }
            } else {
                self.dropped += 1;
                return;
            }
        }
        self.events.push(ev);
        self.emitted += 1;
    }

    fn match_mem(&self, kind_flag: u32, pc: u32, addr: u32, width: u8) -> bool {
        for r in &self.rules {
            if (r.flags & kind_flag) == 0 {
                continue;
            }
            if (r.flags & OBS_WATCH_ORIGIN) != 0 && addr_in_range(pc, r.lo, r.hi) {
                return true;
            }
            if (r.flags & OBS_WATCH_DEST) != 0 {
                for b in 0..u32::from(width) {
                    let byte_addr = addr.wrapping_add(b) & ADDR_MASK;
                    if addr_in_range(byte_addr, r.lo, r.hi) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn match_edge(&self, from_pc: u32, to_pc: u32, boundary_only: bool) -> bool {
        if (self.active_mask & OBS_WATCH_CONTROL_ALL) != 0 {
            return true;
        }
        for r in &self.rules {
            if (r.flags & OBS_WATCH_CONTROL) == 0 {
                continue;
            }
            let in_from = addr_in_range(from_pc, r.lo, r.hi);
            let in_to = addr_in_range(to_pc, r.lo, r.hi);
            if boundary_only {
                if in_from != in_to {
                    return true;
                }
            } else if in_from || in_to {
                return true;
            }
        }
        false
    }
}

#[inline]
const fn addr_in_range(addr: u32, lo: u32, hi: u32) -> bool {
    addr >= lo && addr < hi
}

fn compute_active_mask(rules: &[ObsRule]) -> u32 {
    let mut mask = 0u32;
    for r in rules {
        mask |= r.flags;
    }
    mask
}

const fn kind_flag(kind: ObsEventKind) -> u32 {
    match kind {
        ObsEventKind::DataRead => OBS_WATCH_READ,
        ObsEventKind::DataWrite => OBS_WATCH_WRITE,
        ObsEventKind::VectorRead => OBS_WATCH_VECTOR,
        ObsEventKind::ExcRead | ObsEventKind::ExcWrite => OBS_WATCH_EXC,
        _ => 0,
    }
}

pub(crate) struct ActiveObs<'a, 'b, 'c> {
    pub observer: &'a mut H8sxObserver,
    pub sink: Option<&'b mut (dyn ObsSink + 'c)>,
}

impl ActiveObs<'_, '_, '_> {
    fn record_mem(&mut self, cpu: &H8sxCpu, kind: ObsEventKind, addr: u32, width: u8, value: u32) {
        let kf = kind_flag(kind);
        if (self.observer.active_mask & kf) == 0 {
            return;
        }
        let addr = addr & ADDR_MASK;
        if !self.observer.match_mem(kf, cpu.exec_pc, addr, width) {
            return;
        }
        let mut er = [0u32; 8];
        er[7] = cpu.er[7];
        let ev = ObsEvent {
            seq: 0,
            insn: cpu.insns,
            fg_insn: cpu.fg_insns,
            pc: cpu.exec_pc,
            addr,
            value,
            er,
            board: self.observer.board,
            kind,
            width,
            ccr: 0,
            exr: 0,
            flags: if cpu.in_delay_slot {
                OBS_FLAG_DELAY_SLOT
            } else {
                0
            },
            irq_depth: cpu.irq_depth,
            aux: 0,
        };
        let sink = self.sink.as_deref_mut();
        self.observer.emit(ev, sink);
    }
}

impl ObsHook for ActiveObs<'_, '_, '_> {
    #[inline]
    fn data_read(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32) {
        if (self.observer.active_mask & OBS_WATCH_READ) != 0 {
            self.record_mem(cpu, ObsEventKind::DataRead, addr, width, value);
        }
    }

    #[inline]
    fn data_write(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32) {
        if (self.observer.active_mask & OBS_WATCH_WRITE) != 0 {
            self.record_mem(cpu, ObsEventKind::DataWrite, addr, width, value);
        }
    }

    #[inline]
    fn vector_read(&mut self, cpu: &H8sxCpu, addr: u32, value: u32) {
        if (self.observer.active_mask & OBS_WATCH_VECTOR) != 0 {
            self.record_mem(cpu, ObsEventKind::VectorRead, addr, 4, value);
        }
    }

    #[inline]
    fn exc_read(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32) {
        if (self.observer.active_mask & OBS_WATCH_EXC) != 0 {
            self.record_mem(cpu, ObsEventKind::ExcRead, addr, width, value);
        }
    }

    #[inline]
    fn exc_write(&mut self, cpu: &H8sxCpu, addr: u32, width: u8, value: u32) {
        if (self.observer.active_mask & OBS_WATCH_EXC) != 0 {
            self.record_mem(cpu, ObsEventKind::ExcWrite, addr, width, value);
        }
    }

    fn edge(
        &mut self,
        cpu: &H8sxCpu,
        kind: ObsEventKind,
        from_pc: u32,
        to_pc: u32,
        value: u32,
        aux: u16,
        boundary_only: bool,
    ) {
        if (self.observer.active_mask & (OBS_WATCH_CONTROL | OBS_WATCH_CONTROL_ALL)) == 0 {
            return;
        }
        let from_pc = from_pc & ADDR_MASK;
        let to_pc = to_pc & ADDR_MASK;
        if !self.observer.match_edge(from_pc, to_pc, boundary_only) {
            return;
        }
        let ev = ObsEvent {
            seq: 0,
            insn: cpu.insns,
            fg_insn: cpu.fg_insns,
            pc: from_pc,
            addr: to_pc,
            value,
            er: cpu.er,
            board: self.observer.board,
            kind,
            width: 0,
            ccr: cpu.ccr,
            exr: cpu.exr,
            flags: OBS_FLAG_HAS_REGS
                | if cpu.in_delay_slot {
                    OBS_FLAG_DELAY_SLOT
                } else {
                    0
                },
            irq_depth: cpu.irq_depth,
            aux,
        };
        let sink = self.sink.as_deref_mut();
        self.observer.emit(ev, sink);
    }
}
