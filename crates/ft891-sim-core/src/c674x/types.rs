//! `#[repr(C)]` state types, register encodings, and capacity constants for the
//! `TMS320C674x` CPU core.
//!
//! All JIT-visible structs use `#[repr(C)]` with stable field types and layouts
//! so both the browser WebAssembly JIT and the native Cranelift JIT can query
//! byte offsets via `core::mem::offset_of!`.

use alloc::boxed::Box;
use alloc::vec;

/// Execution and fail-closed fault status codes for [`C674xCpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum C674xStatus {
    /// Normal cycle completion.
    Ok = 0,
    /// Core halted by `IDLE` awaiting a wake interrupt.
    Idle = 1,
    /// Unimplemented or reserved instruction encoding encountered.
    FaultUnimpl = 2,
    /// Out-of-range or misaligned instruction fetch / bus fault.
    FaultBus = 3,
    /// `IDLE` executed with `CSR.GIE == 0` or no maskable `IER` bits enabled.
    FaultIdleDeadlock = 4,
    /// Supervisor-only operation attempted in User mode (`TSR.CXM == 1`).
    FaultPrivilege = 5,
    /// Guarded NOR flash write or guarded PC trap triggered.
    FaultFlashWrite = 6,
    /// Decode limit exceeded (e.g., >8 parallel instructions or missing `SPKERNEL`).
    FaultDecode = 7,
    /// Pipeline ring overflow, branch/deferred DP buffer overflow, functional-unit
    /// write-port structural hazard, or same-cycle register write collision.
    FaultPipeline = 8,
}

impl C674xStatus {
    /// Converts a raw `u8` status byte back into a [`C674xStatus`].
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Ok,
            1 => Self::Idle,
            2 => Self::FaultUnimpl,
            3 => Self::FaultBus,
            4 => Self::FaultIdleDeadlock,
            5 => Self::FaultPrivilege,
            6 => Self::FaultFlashWrite,
            7 => Self::FaultDecode,
            _ => Self::FaultPipeline,
        }
    }
}

/// Control register indices into [`C674xCpu::ctrl`] (unified slot = `CTRL_BASE + idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum C674xCtrlReg {
    /// Addressing Mode Register (`AMR`).
    Amr = 0,
    /// Control Status Register (`CSR`).
    Csr = 1,
    /// Galois Field Polynomial Generator Function Register (`GFPGFR`).
    Gfpgfr = 2,
    /// Interrupt Clear Register (`ICR`, write-only).
    Icr = 3,
    /// Interrupt Enable Register (`IER`).
    Ier = 4,
    /// Interrupt Flag Register (`IFR`, read-only).
    Ifr = 5,
    /// Interrupt Return Pointer (`IRP`).
    Irp = 6,
    /// Interrupt Set Register (`ISR`, write-only).
    Isr = 7,
    /// Interrupt Service Table Pointer (`ISTP`).
    Istp = 8,
    /// Nonmaskable Interrupt Return Pointer (`NRP`).
    Nrp = 9,
    /// E1 Phase Program Counter (`PCE1`, read-only).
    Pce1 = 10,
    /// Debug Interrupt Enable Register (`DIER`).
    Dier = 11,
    /// DSP Core Number Register (`DNUM`).
    Dnum = 12,
    /// Exception Clear Register (`ECR`, write-only).
    Ecr = 13,
    /// Exception Flag Register (`EFR`, read-only).
    Efr = 14,
    /// GMPY A-side Polynomial (`GPLYA`).
    Gplya = 15,
    /// GMPY B-side Polynomial (`GPLYB`).
    Gplyb = 16,
    /// Internal Exception Report Register (`IERR`).
    Ierr = 17,
    /// Inner Loop Count Register (`ILC`).
    Ilc = 18,
    /// Interrupt Task State Register (`ITSR`).
    Itsr = 19,
    /// NMI/Exception Task State Register (`NTSR`).
    Ntsr = 20,
    /// Restricted Entry Point Address Register (`REP`).
    Rep = 21,
    /// Reload Inner Loop Count Register (`RILC`).
    Rilc = 22,
    /// Saturation Status Register (`SSR`).
    Ssr = 23,
    /// Time-Stamp Counter Low (`TSCL`).
    Tscl = 24,
    /// Time-Stamp Counter High (`TSCH`).
    Tsch = 25,
    /// Task State Register (`TSR`).
    Tsr = 26,
    /// Floating-Point Adder Configuration Register (`FADCR`).
    Fadcr = 27,
    /// Floating-Point Auxiliary Configuration Register (`FAUCR`).
    Faucr = 28,
    /// Floating-Point Multiplier Configuration Register (`FMCR`).
    Fmcr = 29,
}

impl C674xCtrlReg {
    /// Returns the index into [`C674xCpu::ctrl`].
    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    /// Returns the unified register slot (`CTRL_BASE + idx`).
    #[inline]
    pub const fn slot(self) -> u8 {
        CTRL_BASE + (self as u8)
    }
}

/// Unified slot index for A-side register `A0..A31`.
#[inline]
pub const fn reg_a(n: u32) -> u8 {
    (n & 31) as u8
}

/// Unified slot index for B-side register `B0..B31`.
#[inline]
pub const fn reg_b(n: u32) -> u8 {
    (32 + (n & 31)) as u8
}

/// Base unified slot index for control registers (`64..95`).
pub const CTRL_BASE: u8 = 64;
/// Unified slot index for pipelined `ILC` (updated 4 cycles after `MVC -> ILC`).
pub const REG_PIPE_ILC: u8 = 96;
/// Unified slot index for pipelined `RILC` (updated 4 cycles after `MVC -> RILC`).
pub const REG_PIPE_RILC: u8 = 97;

/// Functional unit bitmask for `.L1` (matching `SPMASK`/`SPMASKR` encoding).
pub const UNIT_L1: u8 = 0x01;
/// Functional unit bitmask for `.L2`.
pub const UNIT_L2: u8 = 0x02;
/// Functional unit bitmask for `.S1`.
pub const UNIT_S1: u8 = 0x04;
/// Functional unit bitmask for `.S2`.
pub const UNIT_S2: u8 = 0x08;
/// Functional unit bitmask for `.D1`.
pub const UNIT_D1: u8 = 0x10;
/// Functional unit bitmask for `.D2`.
pub const UNIT_D2: u8 = 0x20;
/// Functional unit bitmask for `.M1`.
pub const UNIT_M1: u8 = 0x40;
/// Functional unit bitmask for `.M2`.
pub const UNIT_M2: u8 = 0x80;

/// Write-port bitmask for memory load data path `T1` (`LD1` -> Register File A).
pub const WB_PORT_LD1: u16 = 0x0100;
/// Write-port bitmask for memory load data path `T2` (`LD2` -> Register File B).
pub const WB_PORT_LD2: u16 = 0x0200;

/// Returns the load data write-port bitmask (`WB_PORT_LD1` for File A, `WB_PORT_LD2` for File B).
#[inline]
pub const fn load_wb_port(dst_slot: u8) -> u16 {
    if dst_slot < 32 {
        WB_PORT_LD1
    } else {
        WB_PORT_LD2
    }
}

/// Instruction metadata flag: memory load.
pub const IF_LOAD: u8 = 0x01;
/// Instruction metadata flag: memory store.
pub const IF_STORE: u8 = 0x02;
/// Instruction metadata flag: `IDLE`.
pub const IF_IDLE: u8 = 0x04;
/// Instruction metadata flag: `BNOP`.
pub const IF_BNOP: u8 = 0x08;
/// Instruction metadata flag: `SPKERNEL`.
pub const IF_SPKERNEL: u8 = 0x10;
/// Instruction metadata flag: `SPKERNELR`.
pub const IF_SPKERNELR: u8 = 0x20;
/// Instruction metadata flag: `SPMASK` or `SPMASKR`.
pub const IF_SPMASK: u8 = 0x40;

/// Number of cycle-indexed slots in the register writeback ring.
pub const WB_RING_SIZE: usize = 16;
/// Bitmask for indexing [`WB_RING_SIZE`].
pub const WB_RING_MASK: u64 = 15;
/// Maximum number of pending writes stored per writeback ring slot.
pub const WB_SLOT_CAP: usize = 24;
/// Maximum number of in-flight delayed branches.
pub const BR_QUEUE_CAP: usize = 8;
/// Maximum number of in-flight deferred double-precision evaluations.
pub const DEFERRED_CAP: usize = 8;
/// Maximum dynamic length (in cycles) of an `SPLOOP` body (kept 48 even on `wasm-slim`).
pub const LOOP_MAX_CYC: usize = 48;
/// Maximum parallel instructions captured per `SPLOOP` source cycle.
pub const LOOP_MAX_OPS: usize = 8;
/// Maximum initiation interval (`ii`) supported by flattened steady-state `SPLOOP` kernels.
pub const LOOP_MAX_II: usize = 16;

/// Maximum flattened operations per steady-state `SPLOOP` phase.
#[cfg(feature = "wasm-slim")]
pub const LOOP_STEADY_CAP: usize = 24;
/// Maximum flattened operations per steady-state `SPLOOP` phase.
#[cfg(not(feature = "wasm-slim"))]
pub const LOOP_STEADY_CAP: usize = 48;

/// Maximum cold instruction descriptors per `SPLOOP` template.
#[cfg(feature = "wasm-slim")]
pub const LOOP_COLD_CAP: usize = 32;
/// Maximum cold instruction descriptors per `SPLOOP` template.
#[cfg(not(feature = "wasm-slim"))]
pub const LOOP_COLD_CAP: usize = 64;

/// Maximum cached `SPLOOP` templates in [`C674xPktCache`].
#[cfg(feature = "wasm-slim")]
pub const SPLOOP_CACHE_CAP: usize = 96;
/// Maximum cached `SPLOOP` templates in [`C674xPktCache`].
#[cfg(not(feature = "wasm-slim"))]
pub const SPLOOP_CACHE_CAP: usize = 192;

/// Number of halfword entries covering 256 KiB of L2 RAM.
pub const L2_HW_COUNT: usize = 131_072;

/// Maximum pre-decoded execute packets in [`C674xPktCache`].
#[cfg(feature = "wasm-slim")]
pub const PKT_POOL_CAP: usize = 8_192;
/// Maximum pre-decoded execute packets in [`C674xPktCache`].
#[cfg(not(feature = "wasm-slim"))]
pub const PKT_POOL_CAP: usize = 16_384;

/// Maximum pre-decoded operations in [`C674xPktCache`].
#[cfg(feature = "wasm-slim")]
pub const OP_POOL_CAP: usize = 24_576;
/// Maximum pre-decoded operations in [`C674xPktCache`].
#[cfg(not(feature = "wasm-slim"))]
pub const OP_POOL_CAP: usize = 65_536;

/// Maximum cold instruction descriptors in [`C674xPktCache`].
#[cfg(feature = "wasm-slim")]
pub const COLD_POOL_CAP: usize = 2_048;
/// Maximum cold instruction descriptors in [`C674xPktCache`].
#[cfg(not(feature = "wasm-slim"))]
pub const COLD_POOL_CAP: usize = 8_192;

/// Number of 64-bit bitmask words covering 512 × 512 B code pages (256 KiB L2).
pub const CODE_PG_WORDS: usize = 8;
/// Maximum number of guarded PC trap addresses.
pub const MAX_GUARD_PCS: usize = 8;

/// Pre-decoded dense operation kinds shared by the interpreter cache and AOT/JIT backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum C674xOpKind {
    /// Sentinel terminating a pre-decoded op stream.
    End = 0,
    /// Skip the immediately following op if predicate evaluates false.
    SkipIfFalse = 1,
    /// No-operation.
    Nop = 2,
    /// Fallback to full 32-bit interpreter (`cold_pool[op.imm]`).
    Cold32 = 3,
    /// Fallback to full 16-bit compact interpreter (`cold_pool[op.imm]`).
    Cold16 = 4,
    /// Register move (`dst = src2`).
    Mv = 5,
    /// Load 32-bit immediate (`dst = imm`).
    Mvk = 6,
    /// Load upper 16-bit immediate (`dst = (dst & 0xffff) | imm`).
    Mvkh = 7,
    /// Integer `src1 + src2`.
    AddRr = 8,
    /// Integer `src2 + imm`.
    AddRi = 9,
    /// Integer `src1 - src2`.
    SubRr = 10,
    /// Integer `imm - src2`.
    SubIr = 11,
    /// Bitwise `src1 & src2`.
    AndRr = 12,
    /// Bitwise `src2 & imm`.
    AndRi = 13,
    /// Bitwise `src1 & !src2`.
    AndnRr = 14,
    /// Bitwise `src1 | src2`.
    OrRr = 15,
    /// Bitwise `src2 | imm`.
    OrRi = 16,
    /// Bitwise `src1 ^ src2`.
    XorRr = 17,
    /// Bitwise `src2 ^ imm`.
    XorRi = 18,
    /// Shift left by immediate (`src2 << imm`).
    ShlRi = 19,
    /// Shift left by register (`src2 << (src1 & 63)`).
    ShlRr = 20,
    /// Arithmetic shift right by immediate.
    ShrRi = 21,
    /// Arithmetic shift right by register.
    ShrRr = 22,
    /// Logical shift right by immediate.
    ShruRi = 23,
    /// Logical shift right by register.
    ShruRr = 24,
    /// Signed bitfield extract (`EXT` immediate).
    ExtI = 25,
    /// Unsigned bitfield extract (`EXTU` immediate).
    ExtuI = 26,
    /// Bitfield set (`SET` immediate).
    SetI = 27,
    /// Bitfield clear (`CLR` immediate).
    ClrI = 28,
    /// Compare equal (`src1 == src2`).
    CmpeqRr = 29,
    /// Compare equal (`imm == src2`).
    CmpeqRi = 30,
    /// Signed compare less-than (`src1 < src2`).
    CmpltRr = 31,
    /// Signed compare less-than (`imm < src2`).
    CmpltRi = 32,
    /// Signed compare greater-than (`src1 > src2`).
    CmpgtRr = 33,
    /// Signed compare greater-than (`imm > src2`).
    CmpgtRi = 34,
    /// Unsigned compare less-than (`src1 < src2`).
    CmpltuRr = 35,
    /// Unsigned compare less-than (`imm < src2`).
    CmpltuRi = 36,
    /// Unsigned compare greater-than (`src1 > src2`).
    CmpgtuRr = 37,
    /// Unsigned compare greater-than (`imm > src2`).
    CmpgtuRi = 38,
    /// Packed dual 16-bit add (`ADD2`).
    Add2 = 39,
    /// Packed dual 16-bit subtract (`SUB2`).
    Sub2 = 40,
    /// Leftmost bit detection with immediate bit target (`LMBD`).
    LmbdI = 41,
    /// Leftmost bit detection with register bit target (`LMBD`).
    LmbdR = 42,
    /// Constant-offset aligned 32-bit word load (`LDW`).
    LdwImm = 43,
    /// Constant-offset signed 16-bit halfword load (`LDH`).
    LdhImm = 44,
    /// Constant-offset unsigned 16-bit halfword load (`LDHU`).
    LdhuImm = 45,
    /// Constant-offset signed 8-bit byte load (`LDB`).
    LdbImm = 46,
    /// Constant-offset unsigned 8-bit byte load (`LDBU`).
    LdbuImm = 47,
    /// Constant-offset aligned 64-bit doubleword load (`LDDW`).
    LddwImm = 48,
    /// Constant-offset 32-bit word store (`STW`).
    StwImm = 49,
    /// Constant-offset 16-bit halfword store (`STH`).
    SthImm = 50,
    /// Constant-offset 8-bit byte store (`STB`).
    StbImm = 51,
    /// Constant-offset 64-bit doubleword store (`STDW`).
    StdwImm = 52,
    /// 32×32->32 integer multiply (`MPY32`, latency 4).
    Mpy32 = 53,
    /// Signed 16L×16L multiply (`MPY`, latency 2).
    Mpy = 54,
    /// Unsigned 16L×16L multiply (`MPYU`, latency 2).
    Mpyu = 55,
    /// Signed 16H×16H multiply (`MPYH`, latency 2).
    Mpyh = 56,
    /// Signed 16H×16L multiply (`MPYHL`, latency 2).
    Mpyhl = 57,
    /// Signed 16L×16H multiply (`MPYLH`, latency 2).
    Mpylh = 58,
    /// Single-precision floating-point add (`ADDSP`, latency 4).
    Addsp = 59,
    /// Single-precision floating-point subtract (`SUBSP`, latency 4).
    Subsp = 60,
    /// Single-precision floating-point multiply (`MPYSP`, latency 4).
    Mpysp = 61,
    /// Single×Single->Double multiply (`MPYSP2DP`, latency 4/5).
    Mpysp2dp = 62,
    /// Single-to-double conversion (`SPDP`, latency 1/2).
    Spdp = 63,
    /// Double-to-single conversion (`DPSP`, latency 4).
    Dpsp = 64,
    /// Signed 32-bit integer to single-precision float (`INTSP`, latency 4).
    Intsp = 65,
    /// Signed 32-bit integer to double-precision float (`INTDP`, latency 4/5).
    Intdp = 66,
    /// PC-relative branch (`B` / `BNOP` immediate).
    BImm = 67,
    /// Register indirect branch (`B` / `BNOP` register).
    BReg = 68,
    /// Call with return-address link (`CALLP`).
    Callp = 69,
}

/// Total number of dense operation kinds (`C674X_OP_COUNT`).
pub const OP_COUNT: usize = 70;

/// Pre-decoded operation (exact 16 bytes, `#[repr(C)]`) for zero-decode fast execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct C674xOp {
    /// Dense internal opcode (`C674xOpKind as u8`).
    pub op: u8,
    /// Predicate GPR slot (`0..63`), or `0xff` for unconditional.
    pub pred_reg: u8,
    /// Predicate inversion flag (`0` = `[reg]`, `1` = `[!reg]`).
    pub pred_inv: u8,
    /// Destination GPR slot (or even pair low register).
    pub dst: u8,
    /// Source 1 GPR slot (or shift/bitfield parameter).
    pub src1: u8,
    /// Source 2 GPR slot (or base pointer / pair low register).
    pub src2: u8,
    /// Mode / scale / FP side shift / sub-variant.
    pub aux: u8,
    /// Functional unit bitmask (`UNIT_*`, used for `SPLOOP` masking).
    pub unit_bit: u8,
    /// Pre-computed immediate, branch target, or cold-pool index.
    pub imm: u32,
    /// Instruction address (or `packet_next` return address for `CALLP`).
    pub addr: u32,
}

/// Pre-decoded execute-packet cache record.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct C674xCachedPkt {
    /// PC of the next sequential execute packet.
    pub next_pc: u32,
    /// Starting index in [`C674xPktCache::ops`].
    pub op_start: u32,
    /// Number of pre-decoded ops (excluding trailing `End` sentinel).
    pub count: u8,
    /// Execute-packet NOP span (`1..=9`).
    pub span: u8,
    /// Combined `SPMASK`/`SPMASKR` unit mask for this packet.
    pub spmask_bits: u8,
    /// Original index of `SPLOOP*` instruction within packet, or `-1`.
    pub sploop_idx: i8,
    /// Original index of `IDLE` instruction within packet, or `-1`.
    pub idle_idx: i8,
    /// Control flags: bit 0 = has `IDLE`, bit 1 = has `SPLOOP*`.
    pub has_ctrl: u8,
    /// Index in [`C674xPktCache::cold_insns`] for the `SPLOOP`/`IDLE` descriptor.
    pub cold_ctrl_idx: u16,
}

/// Decoded instruction descriptor (used in execute packets, cold pools, and `SPLOOP` buffers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct C674xInsn {
    /// Instruction byte address.
    pub addr: u32,
    /// Raw 32-bit word (or 16-bit halfword zero-extended).
    pub raw: u32,
    /// Next execute-packet PC (needed by `CALLP`).
    pub packet_next: u32,
    /// Encoded byte length (`2` for compact, `4` for standard).
    pub length: u8,
    /// `1` if 16-bit compact instruction, `0` otherwise.
    pub is16: u8,
    /// Functional unit bitmask (`UNIT_*`, or `0` if no unit).
    pub unit_bit: u8,
    /// Execute-packet NOP span (`1..=9`).
    pub span: u8,
    /// Instruction metadata flags (`IF_*` bitmask).
    pub flags: u8,
    /// Compact fetch-packet header `RS` bit.
    pub hdr_rs: u8,
    /// Compact fetch-packet header `DSZ` field (`0..=7`).
    pub hdr_dsz: u8,
    /// Compact header flags: bit 0 = `BR`, bit 1 = `SAT`, bit 2 = `PROT`, bit 3 = `hdrpkt`.
    pub hdr_br_sat: u8,
    /// Loop instruction kind: `0` = none, `1` = `SPLOOP`, `2` = `SPLOOPD`, `3` = `SPLOOPW`.
    pub loop_kind: u8,
    /// `SPLOOP*` initiation interval (`1..=14`).
    pub loop_ii: u8,
    /// `SPKERNEL` encoded fetch-delay field.
    pub spkernel_kfstg: u8,
    /// `SPMASK` / `SPMASKR` 8-bit unit mask.
    pub spmask_bits: u8,
    /// Predicate GPR slot (`0..63`), or `-1` if unconditional.
    pub pred_reg: i8,
    /// `1` if inverted predicate (`[!reg]`), `0` otherwise.
    pub pred_inv: u8,
    /// Late-read ready cycles: `1`, `2` (`ADDDP`/`SUBDP`/`MPYSPDP`/`CMP*DP`), or `4` (`MPYDP`).
    pub ready_cycles: u8,
    /// Number of valid entries in `late_regs` (`0..=4`).
    pub late_count: u8,
    /// GPR slots read after E1 when `ready_cycles > 1`.
    pub late_regs: [u8; 4],
}

/// Speculatively decoded execute packet for static AOT/JIT transpilation.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct C674xDecodedPkt {
    /// Start PC of the execute packet.
    pub pc: u32,
    /// Next sequential execute-packet PC.
    pub next_pc: u32,
    /// Number of valid ops in `ops`.
    pub op_count: u8,
    /// Execute-packet NOP span (`1..=9`).
    pub span: u8,
    /// Combined `SPMASK`/`SPMASKR` bits.
    pub spmask_bits: u8,
    /// Control flags: bit 0 = has `IDLE`, bit 1 = has `SPLOOP*`.
    pub has_ctrl: u8,
    /// Number of valid entries in `cold_insns`.
    pub cold_count: u8,
    /// Number of raw instructions in the packet (`0..=8`).
    pub raw_count: u8,
    /// Addresses of the raw instructions in execution order.
    pub insn_addrs: [u32; 8],
    /// Compiled dense operations.
    pub ops: [C674xOp; 16],
    /// Cold instruction descriptors referenced by `Cold32`/`Cold16` ops.
    pub cold_insns: [C674xInsn; 10],
    /// Control instruction descriptor (`SPLOOP*` or `IDLE`) when `has_ctrl != 0`.
    pub ctrl_insn: C674xInsn,
}

impl Default for C674xDecodedPkt {
    fn default() -> Self {
        Self {
            pc: 0,
            next_pc: 0,
            op_count: 0,
            span: 1,
            spmask_bits: 0,
            has_ctrl: 0,
            cold_count: 0,
            raw_count: 0,
            insn_addrs: [0; 8],
            ops: [C674xOp::default(); 16],
            cold_insns: [C674xInsn::default(); 10],
            ctrl_insn: C674xInsn::default(),
        }
    }
}

/// Cycle-indexed register writeback ring slot.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct C674xWbSlot {
    /// Unified register slot numbers (`0..63` GPR, `64..95` ctrl, `96..97` pipe ILC/RILC).
    pub reg: [u8; WB_SLOT_CAP],
    /// Values to write.
    pub val: [u32; WB_SLOT_CAP],
    /// Bitmasks to apply (valid only when `has_slow != 0`).
    pub mask: [u32; WB_SLOT_CAP],
    /// Number of queued writes in this cycle slot.
    pub count: u8,
    /// Non-zero if any entry targets a control register or uses a partial bitmask.
    pub has_slow: u8,
    /// Bitmask of GPR write ports claimed in this retire cycle (`UNIT_*` in bits `0..=7`,
    /// `WB_PORT_LD1`/`WB_PORT_LD2` in bits `8..=9`). Occupies the 2-byte tail padding so
    /// `size_of::<C674xWbSlot>()` and all `wasm_offset(0..=71)` offsets are unchanged.
    pub port_mask: u16,
}

impl Default for C674xWbSlot {
    fn default() -> Self {
        Self {
            reg: [0; WB_SLOT_CAP],
            val: [0; WB_SLOT_CAP],
            mask: [0; WB_SLOT_CAP],
            count: 0,
            has_slow: 0,
            port_mask: 0,
        }
    }
}

/// Deferred double-precision evaluation slot for late-read pipeline hazards.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct C674xDeferredEval {
    /// Deferred instruction descriptor.
    pub insn: C674xInsn,
    /// Cycle on which the instruction was originally issued.
    pub issue_cycle: u64,
    /// Cycle on which the instruction will be evaluated.
    pub eval_cycle: u64,
    /// Snapshot of all 64 GPRs captured at E1 issue time.
    pub snap_gpr: [u32; 64],
    /// Phased `MPYDP` E2 capture of `src1` low word (`SPRUFE8B §4.2.14`).
    pub mpydp_e2_s1_lo: u32,
    /// Phased `MPYDP` E2 capture of `src2` high word (`SPRUFE8B §4.2.14`).
    pub mpydp_e2_s2_hi: u32,
    /// Phased `MPYDP` E3 capture of `src1` high word (`SPRUFE8B §4.2.14`).
    pub mpydp_e3_s1_hi: u32,
    /// Phased `MPYDP` E3 capture of `src2` low word (`SPRUFE8B §4.2.14`).
    pub mpydp_e3_s2_lo: u32,
    /// Non-zero when this slot holds an active deferred evaluation.
    pub active: u8,
}

impl Default for C674xDeferredEval {
    fn default() -> Self {
        Self {
            insn: C674xInsn::default(),
            issue_cycle: 0,
            eval_cycle: 0,
            snap_gpr: [0; 64],
            mpydp_e2_s1_lo: 0,
            mpydp_e2_s2_hi: 0,
            mpydp_e3_s1_hi: 0,
            mpydp_e3_s2_lo: 0,
            active: 0,
        }
    }
}

/// Single source cycle inside a compiled `SPLOOP` template.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct C674xLoopCycle {
    /// Decoded instruction descriptors in this loop source cycle.
    pub ops: [C674xInsn; LOOP_MAX_OPS],
    /// Pre-decoded fast operations mirroring `ops`.
    pub compiled: [C674xOp; LOOP_MAX_OPS],
    /// Number of valid entries in `ops` and `compiled`.
    pub count: u8,
    /// `SPMASK` unit mask captured for this cycle.
    pub mask: u8,
}

impl Default for C674xLoopCycle {
    fn default() -> Self {
        Self {
            ops: [C674xInsn::default(); LOOP_MAX_OPS],
            compiled: [C674xOp::default(); LOOP_MAX_OPS],
            count: 0,
            mask: 0,
        }
    }
}

/// Pre-decoded `SPLOOP` / `SPLOOPD` / `SPLOOPW` loop buffer template.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct C674xSploopTpl {
    /// First PC of the loop body (packet immediately following `SPLOOP*`).
    pub body_start_pc: u32,
    /// First PC after the `SPKERNEL`/`SPKERNELR` packet.
    pub post_body_pc: u32,
    /// Decoded `SPKERNEL` post-body fetch delay (in cycles).
    pub fetch_delay: i32,
    /// Non-zero when this cache slot holds a valid compiled template.
    pub valid: u8,
    /// Initiation interval (`1..=14`).
    pub ii: u8,
    /// `1` if terminated by `SPKERNELR`, `0` if terminated by `SPKERNEL`.
    pub immediate_reload: u8,
    /// Dynamic loop body length in cycles (`1..=48`).
    pub dynlen: u8,
    /// `1` when `steady_ops` is populated and usable for steady-state execution.
    pub steady_ready: u8,
    /// Number of valid entries in `loop_cold`.
    pub loop_cold_count: u8,
    /// Per-phase op count in `steady_ops`.
    pub steady_count: [u8; LOOP_MAX_II],
    /// Flattened per-phase steady-state operation lists.
    pub steady_ops: [[C674xOp; LOOP_STEADY_CAP]; LOOP_MAX_II],
    /// Cold instruction descriptors referenced by `Cold32`/`Cold16` ops inside this template.
    pub loop_cold: [C674xInsn; LOOP_COLD_CAP],
    /// Source cycles of the loop body (`0..dynlen`).
    pub cycles: [C674xLoopCycle; LOOP_MAX_CYC],
}

impl Default for C674xSploopTpl {
    #[allow(clippy::large_stack_arrays)]
    fn default() -> Self {
        Self {
            body_start_pc: 0,
            post_body_pc: 0,
            fetch_delay: 0,
            valid: 0,
            ii: 0,
            immediate_reload: 0,
            dynlen: 0,
            steady_ready: 0,
            loop_cold_count: 0,
            steady_count: [0; LOOP_MAX_II],
            steady_ops: [[C674xOp::default(); LOOP_STEADY_CAP]; LOOP_MAX_II],
            loop_cold: [C674xInsn::default(); LOOP_COLD_CAP],
            cycles: [C674xLoopCycle::default(); LOOP_MAX_CYC],
        }
    }
}

/// Allocates a fixed-size array directly on the heap without staging the full
/// array on the stack in debug builds.
#[inline]
pub(crate) fn alloc_array<T: Copy, const N: usize>(fill: T) -> Box<[T; N]> {
    let slice: Box<[T]> = vec![fill; N].into_boxed_slice();
    match slice.try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("vec![fill; N] always has length N"),
    }
}

/// Halfword-indexed pre-decoded execute-packet and `SPLOOP` template cache.
///
/// All large pools are heap-allocated (`Box<[T; N]>`) so constructing a cache
/// never overflows a 2 MiB debug test thread stack.
#[derive(Debug)]
pub struct C674xPktCache {
    /// Halfword-indexed lookup into `pkts` (`0xffff` = empty).
    pub pkt_idx: Box<[u16; L2_HW_COUNT]>,
    /// Bitmask of 512-byte L2 pages containing cached code (for SMC invalidation).
    pub code_page_mask: [u64; CODE_PG_WORDS],
    /// Number of allocated entries in `pkts`.
    pub pkt_count: u32,
    /// Number of allocated entries in `ops`.
    pub op_count: u32,
    /// Number of allocated entries in `cold_insns`.
    pub cold_count: u32,
    /// Number of allocated entries in `sploop_tpls`.
    pub sploop_tpl_count: u32,
    /// Pre-decoded execute-packet headers.
    pub pkts: Box<[C674xCachedPkt; PKT_POOL_CAP]>,
    /// Pre-decoded dense operation pool.
    pub ops: Box<[C674xOp; OP_POOL_CAP]>,
    /// Cold instruction descriptor pool.
    pub cold_insns: Box<[C674xInsn; COLD_POOL_CAP]>,
    /// Compiled `SPLOOP` template pool.
    pub sploop_tpls: Box<[C674xSploopTpl; SPLOOP_CACHE_CAP]>,
}

impl C674xPktCache {
    /// Allocates a fresh, invalidated packet cache on the heap.
    pub fn new() -> Self {
        Self {
            pkt_idx: alloc_array(0xffff),
            code_page_mask: [0; CODE_PG_WORDS],
            pkt_count: 0,
            op_count: 0,
            cold_count: 0,
            sploop_tpl_count: 0,
            pkts: alloc_array(C674xCachedPkt::default()),
            ops: alloc_array(C674xOp::default()),
            cold_insns: alloc_array(C674xInsn::default()),
            sploop_tpls: alloc_array(C674xSploopTpl::default()),
        }
    }

    /// Allocates a fresh, invalidated packet cache wrapped in a [`Box`].
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    /// Invalidates all cached packets, code-page tracking bits, and `SPLOOP` templates.
    pub fn invalidate(&mut self) {
        self.pkt_idx.fill(0xffff);
        self.code_page_mask = [0; CODE_PG_WORDS];
        self.pkt_count = 0;
        self.op_count = 0;
        self.cold_count = 0;
        self.sploop_tpl_count = 0;
        for tpl in &mut self.sploop_tpls {
            tpl.valid = 0;
        }
    }
}

impl Default for C674xPktCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Active `SPLOOP` / `SPLOOPD` / `SPLOOPW` loop execution state.
#[derive(Debug)]
#[repr(C)]
pub struct C674xActiveLoop {
    /// Non-zero while a software-pipelined loop is active.
    pub active: u8,
    /// Loop kind: `1` = `SPLOOP`, `2` = `SPLOOPD`, `3` = `SPLOOPW`.
    pub kind: u8,
    /// Initiation interval (`1..=14`).
    pub ii: u8,
    /// Predicate GPR slot for `SPLOOPW`/`SPLOOPD`, or `-1`.
    pub pred_reg: i8,
    /// Predicate inversion flag.
    pub pred_inv: u8,
    /// `1` if `SPKERNELR` immediate reload.
    pub immediate_reload: u8,
    /// `1` if `SPLOOP` started with `ILC == 0`.
    pub initially_zero: u8,
    /// `1` once post-body epilogue packets have begun executing.
    pub post_body_started: u8,
    /// Dynamic loop body length (`1..=48`).
    pub dynlen: u8,
    /// `1` when flattened `steady_ops` are valid.
    pub steady_ready: u8,
    /// Current phase `t % ii` (maintained without division).
    pub ph: u8,
    /// First PC after the `SPKERNEL`/`SPKERNELR` packet.
    pub post_body_pc: u32,
    /// Decoded `SPKERNEL` fetch delay.
    pub fetch_delay: i32,
    /// Elapsed loop cycle counter (`0, 1, 2, ...`).
    pub t: i32,
    /// Remaining inner loop iteration count.
    pub ilc: u32,
    /// Final iteration index (`i32::MAX` until termination is detected).
    pub final_iteration: i32,
    /// Last cycle index of loop drain (`i32::MAX` until termination is detected).
    pub drain_end: i32,
    /// First cycle index at which post-body packets may fetch (`i32::MAX` until known).
    pub first_post_body_cycle: i32,
    /// Multi-cycle NOP stall remaining for overlapped post-body packets.
    pub post_body_nop_remaining: u32,
    /// Address of the currently active [`C674xSploopTpl`] (exposed for WASM/Cranelift JIT
    /// via `core::ptr::from_ref(...) as usize`; never dereferenced by safe Rust code).
    pub tpl_ptr: usize,
    /// Inline heap-allocated template used when no packet cache is attached.
    pub inline_tpl: Box<C674xSploopTpl>,
    /// Internal safe selector: `1` when active template lives in `cpu.cache.sploop_tpls`,
    /// `0` when it lives in `inline_tpl`.
    pub(crate) tpl_in_cache: u8,
    /// Internal safe cache slot index when `tpl_in_cache == 1`.
    pub(crate) tpl_cache_slot: u32,
}

impl Default for C674xActiveLoop {
    fn default() -> Self {
        Self {
            active: 0,
            kind: 0,
            ii: 0,
            pred_reg: -1,
            pred_inv: 0,
            immediate_reload: 0,
            initially_zero: 0,
            post_body_started: 0,
            dynlen: 0,
            steady_ready: 0,
            ph: 0,
            post_body_pc: 0,
            fetch_delay: 0,
            t: 0,
            ilc: 0,
            final_iteration: 0,
            drain_end: 0,
            first_post_body_cycle: 0,
            post_body_nop_remaining: 0,
            tpl_ptr: 0,
            inline_tpl: Box::new(C674xSploopTpl::default()),
            tpl_in_cache: 0,
            tpl_cache_slot: 0,
        }
    }
}

/// Complete architectural and microarchitectural state of the `TMS320C674x` CPU core.
///
/// Layout is `#[repr(C)]` so all `wasm_offset(0..=71)` fields have stable,
/// queryable byte offsets for WASM and Cranelift JIT code generators.
#[derive(Debug)]
#[repr(C)]
pub struct C674xCpu {
    /// General-purpose registers (`0..=31` = `A0..A31`, `32..=63` = `B0..B31`).
    pub gpr: [u32; 64],
    /// Control registers indexed by [`C674xCtrlReg`].
    pub ctrl: [u32; 32],
    /// Delayed loop counter (updated 4 cycles after `MVC -> ILC`).
    pub pipe_ilc: u32,
    /// Delayed reload counter (updated 4 cycles after `MVC -> RILC`).
    pub pipe_rilc: u32,
    /// Current execute-packet PC.
    pub pc: u32,
    /// Total elapsed CPU cycles.
    pub cycle: u64,
    /// Non-`IDLE` active CPU cycles.
    pub active_cycles: u64,
    /// Cycles spent halted in `IDLE`.
    pub idle_cycles: u64,
    /// Total execute packets issued.
    pub packets_executed: u64,
    /// Remaining multi-cycle `NOP` / `CALLP` / `BNOP` / `PROT` stall cycles.
    pub nop_remaining: u32,
    /// Set on first `MVC -> TSCL`.
    pub tsc_enabled: u8,
    /// Latched `TSCH` captured on `MVC TSCL -> reg`.
    pub tsc_high_latch: u32,
    /// `LL`/`SL`/`CMTL` link monitor address.
    pub link_addr: u32,
    /// `LL`/`SL`/`CMTL` link monitor valid flag.
    pub link_valid: u8,

    /// Last execution status (`C674xStatus as u8`).
    pub status: u8,
    /// Non-zero when halted by `IDLE` awaiting a wake interrupt.
    pub in_idle: u8,
    /// PC of the faulting instruction.
    pub fault_pc: u32,
    /// Raw opcode word or halfword of the faulting instruction.
    pub fault_opcode: u32,
    /// Associated memory or PC address of the fault.
    pub fault_addr: u32,
    /// First cycle on which `GIE` transitioned `0 -> 1`, or `u64::MAX`.
    pub gie_enabled_cycle: u64,

    /// Optional PC watchpoint address (`0` disables).
    pub watch_pc: u32,
    /// Cycle on which `watch_pc` was first hit, or `-1`.
    pub watch_pc_cycle: i64,
    /// Non-zero once `watch_pc` has been hit.
    pub watch_pc_hit: u8,
    /// Non-zero to stop `run_cycles` when `pc == breakpoint_pc`.
    pub stop_on_breakpoint: u8,
    /// Breakpoint PC checked when `stop_on_breakpoint != 0`.
    pub breakpoint_pc: u32,

    /// Optional guarded PC trap addresses.
    pub guard_pcs: [u32; MAX_GUARD_PCS],
    /// Minimum address in `guard_pcs[0..guard_pc_count]` (fast range reject).
    pub guard_pc_min: u32,
    /// Maximum address in `guard_pcs[0..guard_pc_count]` (fast range reject).
    pub guard_pc_max: u32,
    /// Number of active entries in `guard_pcs`.
    pub guard_pc_count: u8,

    /// Live cycle stop limit for `run_cycles` (peripherals may lower dynamically).
    pub run_limit: u64,

    /// 16-slot cycle-indexed register writeback ring.
    pub wb: [C674xWbSlot; WB_RING_SIZE],
    /// Bitmask of non-empty slots in `wb`.
    pub wb_mask: u16,
    /// Bitmask of slots in `wb` containing mode-altering control writes.
    pub wb_slow_mask: u16,
    /// Total queued register writebacks across all ring slots.
    pub total_pending_wb: u32,

    /// Deferred double-precision evaluation slots (late-read hazards).
    pub deferred: [C674xDeferredEval; DEFERRED_CAP],
    /// Number of active entries in `deferred`.
    pub deferred_count: u8,

    /// Target landing cycles for in-flight delayed branches (`cycle + 6`).
    pub br_cycle: [u64; BR_QUEUE_CAP],
    /// Target PCs for in-flight delayed branches.
    pub br_target: [u32; BR_QUEUE_CAP],
    /// Number of in-flight delayed branches.
    pub br_count: u8,

    /// Active `SPLOOP` / `SPLOOPD` / `SPLOOPW` loop buffer state.
    pub loop_state: C674xActiveLoop,

    /// JIT-visible L2 write-watch range 1 start (inclusive).
    pub bus_watch_write_lo: u32,
    /// JIT-visible L2 write-watch range 1 end (exclusive).
    pub bus_watch_write_hi: u32,
    /// JIT-visible L2 write-watch range 2 start (inclusive).
    pub bus_watch_write2_lo: u32,
    /// JIT-visible L2 write-watch range 2 end (exclusive).
    pub bus_watch_write2_hi: u32,
    /// JIT-visible flag (`0` or `1`) indicating whether the bus intercepts L2 writes.
    pub bus_has_on_l2_write: usize,

    /// Bitmask of 512-byte L2 pages compiled by an external AOT/JIT backend.
    pub aot_code_page_mask: [u64; CODE_PG_WORDS],
    /// JIT-visible non-zero flag when an external AOT/JIT backend is active.
    pub aot_active: usize,

    /// Optional halfword-indexed pre-decoded packet cache.
    pub cache: Option<Box<C674xPktCache>>,
}

/// Transient decoded execute packet used during fetch/compilation and uncached execution.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C674xPacket {
    pub(crate) start_pc: u32,
    pub(crate) next_pc: u32,
    pub(crate) span: u8,
    pub(crate) count: u8,
    pub(crate) spmask_bits: u8,
    pub(crate) sploop_idx: i8,
    pub(crate) idle_idx: i8,
    pub(crate) insns: [C674xInsn; 8],
}

impl Default for C674xPacket {
    fn default() -> Self {
        Self {
            start_pc: 0,
            next_pc: 0,
            span: 1,
            count: 0,
            spmask_bits: 0,
            sploop_idx: -1,
            idle_idx: -1,
            insns: [C674xInsn::default(); 8],
        }
    }
}
