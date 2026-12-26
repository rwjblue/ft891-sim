// Clean-room Client-Side TMS320C674x -> WebAssembly Bytecode JIT Compiler.
//
// 100% general C674x, 100% cycle-accurate, zero firmware-specific hacks:
//  1. L_WBM-Tolerant Folded Superblocks (draining pending external WBs at exact cycle `ct`).
//  2. Inline Single-Precision FP (ADDSP/SUBSP/MPYSP/INTSP/CMP*SP) with IEEE-754 fast-path
//     and exact slow-path fallback on NaN/Inf/denormal/non-default RMODE.
//  3. Inline L2 Fast-Path in both Folded SBs and 16-Packet General Micro-Chunks, honoring
//     both L2 write-watch ranges (audio/TX state + DVS flash guard).
//  4. Universal Zero-Bounce Prolog + Steady + Final-Iter SPLOOP/SPLOOPD/SPLOOPW kernels.
//  5. Direct Tail-Call WebAssembly Dispatch (`return_call` / `return_call_indirect`) with
//     runtime WebAssembly.validate() feature probe and graceful Rust WASM interpreter fallback.

export const JIT_MODULE_URL = import.meta.url;

// Minimal valid WebAssembly module exercising tail-call opcode `return_call` (0x12).
// Validated via WebAssembly.validate() before emitting tail-call JIT bytecode.
export const WASM_TAIL_CALL_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,             // type section: () -> ()
  0x03, 0x02, 0x01, 0x00,                         // func section: fn 0 uses type 0
  0x0a, 0x06, 0x01, 0x04, 0x00, 0x12, 0x00, 0x0b, // code section: return_call 0; end
]);

let cachedTailCallSupport = null;

export function supportsWasmTailCall() {
  if (cachedTailCallSupport !== null) return cachedTailCallSupport;
  try {
    cachedTailCallSupport = typeof WebAssembly !== "undefined"
      && typeof WebAssembly.validate === "function"
      && WebAssembly.validate(WASM_TAIL_CALL_PROBE);
  } catch {
    cachedTailCallSupport = false;
  }
  return cachedTailCallSupport;
}

export function detachWasmJit(mainExports) {
  if (mainExports && typeof mainExports.wasm_enable_aot === "function") {
    mainExports.wasm_enable_aot(0);
  }
}

const L2_BASE = 0x11800000;
const L2_SIZE = 0x40000;
const GEN_CHUNK_SZ = 16;

const K = {
  END: 0, SKIP_IF_FALSE: 1, NOP: 2, COLD32: 3, COLD16: 4,
  MV: 5, MVK: 6, MVKH: 7,
  ADD_RR: 8, ADD_RI: 9, SUB_RR: 10, SUB_IR: 11,
  AND_RR: 12, AND_RI: 13, ANDN_RR: 14,
  OR_RR: 15, OR_RI: 16, XOR_RR: 17, XOR_RI: 18,
  SHL_RI: 19, SHL_RR: 20, SHR_RI: 21, SHR_RR: 22, SHRU_RI: 23, SHRU_RR: 24,
  EXT_I: 25, EXTU_I: 26, SET_I: 27, CLR_I: 28,
  CMPEQ_RR: 29, CMPEQ_RI: 30, CMPLT_RR: 31, CMPLT_RI: 32,
  CMPGT_RR: 33, CMPGT_RI: 34, CMPLTU_RR: 35, CMPLTU_RI: 36,
  CMPGTU_RR: 37, CMPGTU_RI: 38,
  ADD2: 39, SUB2: 40, LMBD_I: 41, LMBD_R: 42,
  LDW_IMM: 43, LDH_IMM: 44, LDHU_IMM: 45, LDB_IMM: 46, LDBU_IMM: 47, LDDW_IMM: 48,
  STW_IMM: 49, STH_IMM: 50, STB_IMM: 51, STDW_IMM: 52,
  MPY32: 53, MPY: 54, MPYU: 55, MPYH: 56, MPYHL: 57, MPYLH: 58,
  ADDSP: 59, SUBSP: 60, MPYSP: 61, MPYSP2DP: 62, SPDP: 63, DPSP: 64, INTSP: 65, INTDP: 66,
  B_IMM: 67, B_REG: 68, CALLP: 69,
  CMPEQSP: 70, CMPGTSP: 71, CMPLTSP: 72,
  ADDA_S: 73, MVD: 74, SPINT: 75,
};
function isAluOp(k) { return (k >= K.MV && k <= K.LMBD_R) || k === K.ADDA_S; }

const T = { i32: 0x7f, i64: 0x7e, f32: 0x7d, f64: 0x7c, void: 0x40 };
const W = {
  unreachable: 0x00, nop: 0x01, block: 0x02, loop: 0x03, if_: 0x04, else_: 0x05,
  end: 0x0b, br: 0x0c, br_if: 0x0d, br_table: 0x0e, return_: 0x0f,
  call: 0x10, call_indirect: 0x11, return_call: 0x12, return_call_indirect: 0x13,
  drop: 0x1a, select: 0x1b,
  local_get: 0x20, local_set: 0x21, local_tee: 0x22,
  i32_load: 0x28, i64_load: 0x29, f32_load: 0x2a,
  i32_load8_s: 0x2c, i32_load8_u: 0x2d, i32_load16_s: 0x2e, i32_load16_u: 0x2f,
  i32_store: 0x36, i64_store: 0x37, f32_store: 0x38,
  i32_store8: 0x3a, i32_store16: 0x3b,
  i32_const: 0x41, i64_const: 0x42, f64_const: 0x44,
  i32_eqz: 0x45, i32_eq: 0x46, i32_ne: 0x47,
  i32_lt_s: 0x48, i32_lt_u: 0x49, i32_gt_s: 0x4a, i32_gt_u: 0x4b,
  i32_le_s: 0x4c, i32_le_u: 0x4d, i32_ge_s: 0x4e, i32_ge_u: 0x4f,
  i64_eqz: 0x50, i64_eq: 0x51, i64_ne: 0x52,
  i64_lt_u: 0x54, i64_gt_u: 0x56, i64_le_u: 0x58, i64_ge_u: 0x5a,
  f32_eq: 0x5b, f32_lt: 0x5d, f32_gt: 0x5e,
  f64_eq: 0x61, f64_ne: 0x62,
  i32_clz: 0x67, i32_ctz: 0x68,
  i32_add: 0x6a, i32_sub: 0x6b, i32_mul: 0x6c, i32_div_s: 0x6d,
  i32_and: 0x71, i32_or: 0x72, i32_xor: 0x73,
  i32_shl: 0x74, i32_shr_s: 0x75, i32_shr_u: 0x76,
  i64_add: 0x7c, i64_sub: 0x7d, i64_mul: 0x7e, i64_div_u: 0x80,
  i64_and: 0x83, i64_or: 0x84, i64_shl: 0x86, i64_shr_u: 0x88,
  f32_nearest: 0x90, f32_add: 0x92, f32_sub: 0x93, f32_mul: 0x94,
  f64_neg: 0x9a, f64_add: 0xa0, f64_sub: 0xa1, f64_mul: 0xa2,
  i32_wrap_i64: 0xa7, i32_trunc_f32_s: 0xa8, i64_extend_i32_u: 0xad,
  f32_convert_i32_s: 0xb2, f32_demote_f64: 0xb6,
  f64_convert_i32_s: 0xb7, f64_promote_f32: 0xbb,
  i32_reinterpret_f32: 0xbc, i64_reinterpret_f64: 0xbd,
  f32_reinterpret_i32: 0xbe, f64_reinterpret_i64: 0xbf,
};

class ByteBuf {
  constructor(cap = 512) { this.buf = new Uint8Array(cap); this.len = 0; }
  ensure(n) {
    if (this.len + n <= this.buf.length) return;
    let nc = this.buf.length * 2;
    while (nc < this.len + n) nc *= 2;
    const nb = new Uint8Array(nc);
    nb.set(this.buf.subarray(0, this.len));
    this.buf = nb;
  }
  b(x) { this.ensure(1); this.buf[this.len++] = x & 0xff; }
  b2(a, b) { this.ensure(2); this.buf[this.len++] = a & 0xff; this.buf[this.len++] = b & 0xff; }
  bytes(arr) { this.ensure(arr.length); this.buf.set(arr, this.len); this.len += arr.length; }
  uleb(v) {
    v >>>= 0; this.ensure(5);
    do { let byte = v & 0x7f; v >>>= 7; if (v !== 0) byte |= 0x80; this.buf[this.len++] = byte; } while (v !== 0);
  }
  sleb32(v) {
    v |= 0; this.ensure(5);
    let more = true;
    while (more) {
      let byte = v & 0x7f; v >>= 7;
      if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) more = false;
      else byte |= 0x80;
      this.buf[this.len++] = byte;
    }
  }
  sleb64(v) {
    v = BigInt(v); this.ensure(10);
    let more = true;
    while (more) {
      let byte = Number(v & 0x7fn); v >>= 7n;
      if ((v === 0n && (byte & 0x40) === 0) || (v === -1n && (byte & 0x40) !== 0)) more = false;
      else byte |= 0x80;
      this.buf[this.len++] = byte;
    }
  }
  str(s) { const enc = new TextEncoder().encode(s); this.uleb(enc.length); this.bytes(enc); }
  i32c(v) { this.b(W.i32_const); this.sleb32(v | 0); }
  i64c(v) { this.b(W.i64_const); this.sleb64(v); }
  f64z() { this.bytes([W.f64_const, 0, 0, 0, 0, 0, 0, 0, 0]); }
  get(l) { this.b(W.local_get); this.uleb(l); }
  set(l) { this.b(W.local_set); this.uleb(l); }
  tee(l) { this.b(W.local_tee); this.uleb(l); }
  call(fn) { this.b(W.call); this.uleb(fn); }
  rcall(fn) { this.b(W.return_call); this.uleb(fn); }
  ld32(off = 0, align = 2) { this.b2(W.i32_load, align); this.uleb(off); }
  ld64(off = 0, align = 3) { this.b2(W.i64_load, align); this.uleb(off); }
  ld16u(off = 0, align = 1) { this.b2(W.i32_load16_u, align); this.uleb(off); }
  ld8u(off = 0) { this.b2(W.i32_load8_u, 0); this.uleb(off); }
  st32(off = 0, align = 2) { this.b2(W.i32_store, align); this.uleb(off); }
  st64(off = 0, align = 3) { this.b2(W.i64_store, align); this.uleb(off); }
  st16(off = 0, align = 1) { this.b2(W.i32_store16, align); this.uleb(off); }
  st8(off = 0) { this.b2(W.i32_store8, 0); this.uleb(off); }
  view() { return this.buf.subarray(0, this.len); }
}

function encodeSection(id, payloadView) {
  const s = new ByteBuf(payloadView.length + 10);
  s.b(id); s.uleb(payloadView.length); s.bytes(payloadView);
  return s.view();
}

function encodeFuncBody(localGroups, codeBuf) {
  const b = new ByteBuf(codeBuf.len + 32);
  b.uleb(localGroups.length);
  for (const [cnt, ty] of localGroups) { b.uleb(cnt); b.b(ty); }
  b.bytes(codeBuf.view());
  b.b(W.end);
  const wrap = new ByteBuf(b.len + 8);
  wrap.uleb(b.len); wrap.bytes(b.view());
  return wrap.view();
}

function readOffsets(ex) {
  const o = (id) => ex.wasm_offset(id);
  return {
    GPR: o(0), CTRL: o(1), PIPE_ILC: o(2), PC: o(3),
    CYCLE: o(4), ACTIVE: o(5), PKTS: o(6), NOP_REM: o(7),
    STATUS: o(8), WATCH_PC: o(9), WATCH_CYC: o(10), WATCH_HIT: o(11),
    STOP_BP: o(12), BP_PC: o(13), RUN_LIMIT: o(14),
    WB: o(15), WB_SLOT_SZ: o(16), WB_REG: o(17), WB_VAL: o(18),
    WB_MASK_F: o(19), WB_CNT: o(20), WB_SLOW: o(21),
    WB_MASK: o(22), WB_SLOW_MASK: o(23), PENDING_WB: o(24),
    DEFERRED: o(25), BR_CYC: o(26), BR_TGT: o(27), BR_CNT: o(28),
    LP_ACTIVE: o(29), LP_KIND: o(30), LP_II: o(31), LP_INIT0: o(32),
    LP_POST: o(33), LP_DYNLEN: o(34), LP_STEADY: o(35), LP_PH: o(36),
    LP_T: o(37), LP_ILC: o(38), LP_FIN: o(39), LP_TPL: o(40),
    TPL_BODY_PC: o(41), TPL_II: o(42), TPL_DYNLEN: o(43),
    TPL_STEADY_CNT: o(44), TPL_STEADY_OPS: o(45), TPL_SZ: o(46),
    PKT_REC_SZ: o(47), OP_SZ: o(48),
    WATCH_W_LO: o(49), WATCH_W_HI: o(50), ON_L2_WR: o(51), AOT_RUN: o(52),
    TPL_CYCLES: o(53), CYC_SZ: o(54), CYC_OPS: o(55), CYC_COMPILED: o(56),
    CYC_CNT: o(57), CYC_MASK: o(58), INSN_SZ: o(59), INSN_UBIT: o(60), INSN_FLAGS: o(61),
    LP_POST_PC: o(62), LP_DRAIN_END: o(63), LP_FIRST_POST: o(64), LP_FDEL: o(65),
    LP_POST_NOP: o(66), TPL_POST_PC: o(67), TPL_FDEL: o(68),
    TPL_STEADY_CAP: o(69), WATCH_W2_LO: o(70), WATCH_W2_HI: o(71),
  };
}

function readOp(dv, off) {
  return {
    op: dv.getUint8(off + 0), pred_reg: dv.getUint8(off + 1), pred_inv: dv.getUint8(off + 2),
    dst: dv.getUint8(off + 3), src1: dv.getUint8(off + 4), src2: dv.getUint8(off + 5),
    aux: dv.getUint8(off + 6), imm: dv.getUint32(off + 8, true), addr: dv.getUint32(off + 12, true),
  };
}

function flattenSploopOps(rawOps, coldBase) {
  const out = [];
  for (let i = 0; i < rawOps.length; i++) {
    const o = rawOps[i];
    if (o.op === K.END || o.op === K.NOP) continue;
    if (o.op === K.SKIP_IF_FALSE) {
      const next = rawOps[i + 1];
      if (next && next.op !== K.END) {
        const copy = { ...next, pred_reg: o.pred_reg, pred_inv: o.pred_inv };
        if (copy.op === K.COLD32 || copy.op === K.COLD16) copy.imm = (coldBase + copy.imm) >>> 0;
        out.push(copy);
        i++;
      }
      continue;
    }
    const copy = { ...o };
    if (copy.op === K.COLD32 || copy.op === K.COLD16) copy.imm = (coldBase + copy.imm) >>> 0;
    out.push(copy);
  }
  return out;
}

export async function compileAndAttachWasmJit(mainExports, { entryPc = 0x11816f00, fromCache = true, counters = false, minSbCyc = 2, shouldAbort = null } = {}) {
  if (!supportsWasmTailCall()) {
    detachWasmJit(mainExports);
    return { supported: false, attached: false, fallback: "wasm-interpreter", reason: "wasm-tail-call-unsupported" };
  }
  if (!mainExports || !mainExports.__indirect_function_table || typeof mainExports.wasm_get_aot_slot !== "function") {
    detachWasmJit(mainExports);
    return { supported: false, attached: false, fallback: "wasm-interpreter", reason: "missing-wasm-jit-exports" };
  }

  const hasDoubleBufferedSwap = typeof mainExports.wasm_cancel_staged_aot === "function";
  const wasActiveBeforeCompile =
    hasDoubleBufferedSwap &&
    typeof mainExports.wasm_get_aot_active === "function" &&
    mainExports.wasm_get_aot_active() !== 0;
  // On legacy single-bank bridges, detach before mutating shared tables.
  // On double-buffered bridges, keep the active JIT live during async compile!
  if (!wasActiveBeforeCompile) {
    detachWasmJit(mainExports);
  }

  const tDisc0 = performance.now();
  const pktCount = fromCache
    ? mainExports.wasm_aot_discover_from_cache()
    : mainExports.wasm_aot_discover(entryPc);
  const tDisc1 = performance.now();
  const hasCodeGen = typeof mainExports.wasm_get_aot_code_gen === "function";
  const codeGenAtDisc = hasCodeGen ? (mainExports.wasm_get_aot_code_gen() >>> 0) : 0;

  if (pktCount === 0) {
    if (wasActiveBeforeCompile) {
      mainExports.wasm_cancel_staged_aot();
    } else {
      detachWasmJit(mainExports);
    }
    return {
      supported: true,
      attached: Boolean(wasActiveBeforeCompile && mainExports.wasm_get_aot_active() !== 0),
      fallback: "wasm-interpreter",
      reason: "no-discovered-packets",
      from_cache: fromCache,
      pkt_count: 0,
      discover_ms: +(tDisc1 - tDisc0).toFixed(2),
    };
  }

  const O = readOffsets(mainExports);
  const dv = new DataView(mainExports.memory.buffer);
  const l2RamPtr = mainExports.wasm_dsp_l2_ptr();
  const pktsPtr = mainExports.wasm_disc_pkts_ptr();
  const opsPtr = mainExports.wasm_disc_ops_ptr();
  const coldPtr = mainExports.wasm_disc_cold_ptr();
  const sploopsPtr = mainExports.wasm_disc_sploops_ptr();
  const sploopColdBasePtr = mainExports.wasm_disc_sploop_cold_base_ptr();
  const pcToChunkPtr = mainExports.wasm_pc_to_chunk_ptr();
  const pcToSploopPtr = mainExports.wasm_pc_to_sploop_ptr();
  const codePageMaskPtr = mainExports.wasm_code_page_mask_ptr();
  const watchMaskPtr =
    typeof mainExports.wasm_code_page_mask_watch_ptr === "function"
      ? mainExports.wasm_code_page_mask_watch_ptr()
      : codePageMaskPtr;
  const maxCodeOffPtr =
    typeof mainExports.wasm_max_code_off_ptr === "function"
      ? mainExports.wasm_max_code_off_ptr()
      : 0;
  const cntPtr = (counters && typeof mainExports.wasm_jit_counters_ptr === "function")
    ? mainExports.wasm_jit_counters_ptr()
    : 0;
  const sploopCount = mainExports.wasm_disc_sploop_count();

  const cpuPtr = mainExports.wasm_cpu_ptr();
  const watchWLo = dv.getUint32(cpuPtr + O.WATCH_W_LO, true);
  const watchWHi = dv.getUint32(cpuPtr + O.WATCH_W_HI, true);
  const watchW2Lo = dv.getUint32(cpuPtr + O.WATCH_W2_LO, true);
  const watchW2Hi = dv.getUint32(cpuPtr + O.WATCH_W2_HI, true);
  const watchPcConst = dv.getUint32(cpuPtr + O.WATCH_PC, true);

  let maxCodeOff = 0;
  for (let w = 0; w < 8; w++) {
    const bits = dv.getBigUint64(codePageMaskPtr + w * 8, true);
    if (bits !== 0n) {
      for (let b = 63; b >= 0; b--) {
        if ((bits & (1n << BigInt(b))) !== 0n) {
          const endOff = ((w * 64 + b) + 1) * 512;
          if (endOff > maxCodeOff) maxCodeOff = endOff;
          break;
        }
      }
    }
  }

  function emitMaxCodeOff(c) {
    if (maxCodeOffPtr) {
      c.i32c(0);
      c.ld32(maxCodeOffPtr);
    } else {
      c.i32c(maxCodeOff);
    }
  }

  function incCnt(c, idx) {
    if (!cntPtr) return;
    c.i32c(cntPtr + idx * 4);
    c.i32c(cntPtr + idx * 4); c.ld32(0); c.i32c(1); c.b(W.i32_add);
    c.st32(0);
  }

  // Clean-room JS compile-time lifter for hot standard C674x instructions left as COLD32/COLD16.
  // (AMR == 0 is guaranteed whenever AOT is active; FP compares fall back to rt_exec_cold32 on NaN/Inf/denormal!)
  function cregPair2(side, rs, p2) {
    return ((side ? 32 : 0) + (rs ? 16 : 0) + (p2 << 1)) | 0;
  }
  function liftColdOp(op) {
    if (op.op === K.COLD16) {
      const cOff = coldPtr + op.imm * O.INSN_SZ;
      const hw = dv.getUint32(cOff + 4, true) & 0xffff;
      const rs = dv.getUint8(cOff + 17);
      const dsz = dv.getUint8(cOff + 18);
      const s = hw & 1, low2 = (hw >> 1) & 3, t = (hw >> 12) & 1;
      // Compact LDDW/STDW/LDNDW/STNDW (AMR == 0 guaranteed whenever AOT is active!)
      if (low2 === 2) {
        const sz = (hw >> 9) & 1, ldst = (hw >> 3) & 1, j10 = (hw >> 10) & 1, j11 = (hw >> 11) & 1;
        if (sz === 0 && dsz >= 4 && (j10 === 0 || j11 !== 0)) {
          const na = (hw >> 4) & 1;
          const scale = (na !== 0 && !(j10 !== 0 && j11 !== 0)) ? 0 : 3;
          const ptr = ((s ? 32 : 0) + 4 + ((hw >> 7) & 3)) | 0;
          const dst = cregPair2(t, rs, (hw >> 5) & 3);
          const kind = ldst ? K.LDDW_IMM : K.STDW_IMM;
          if (j10 === 0) {
            const ucst4 = (j11 << 3) | ((hw >> 13) & 7);
            return { ...op, op: kind, dst, src2: ptr, imm: (ucst4 << scale) >>> 0, aux: 0 };
          }
          const ucst2 = ((hw >> 13) & 1) + 1;
          const j14 = (hw >> 14) & 1;
          const delta = ucst2 << scale;
          return { ...op, op: kind, dst, src2: ptr, imm: (j14 ? -delta : delta) >>> 0, aux: j14 ? 1 : 2 };
        }
      }
      return op;
    }
    if (op.op !== K.COLD32) return op;
    const cOff = coldPtr + op.imm * O.INSN_SZ;
    const w = dv.getUint32(cOff + 4, true); // struct c674x_insn { uint32_t addr; uint32_t raw; ... }
    const creg = (w >>> 29) & 7, z = (w >>> 28) & 1;
    if (creg === 0 && z === 1) return op; // unpred_ext
    const s = (w >>> 1) & 1, x = (w >>> 12) & 1, low3 = (w >>> 2) & 7;
    // Standard 32-bit immediate LDNDW (low3=1, bit8=1, op=2) / STNDW (low3=5, bit8=1, op=7)
    // Safe to lift to unaligned 64-bit LDDW_IMM/STDW_IMM because AOT guarantees AMR == 0.
    if ((low3 === 1 || low3 === 5) && ((w >>> 8) & 1) === 1) {
      const mode = (w >>> 9) & 15, op3 = (w >>> 4) & 7;
      if ((mode & 4) === 0 && ((low3 === 1 && op3 === 2) || (low3 === 5 && op3 === 7))) {
        const y = (w >>> 7) & 1;
        const r1 = (w >>> 13) & 31, r2 = (w >>> 18) & 31, rd = (w >>> 23) & 31;
        const base = ((y ? 32 : 0) + r2) | 0;
        const pdst = ((s ? 32 : 0) + (rd & 0x1e)) | 0;
        const scale = (rd & 1) !== 0 ? 3 : 0;
        const delta = r1 << scale;
        const amode = (mode & 8) === 0 ? 0 : ((mode & 2) === 0 ? 1 : 2);
        const neg = (mode & 1) === 0;
        return { ...op, op: low3 === 1 ? K.LDDW_IMM : K.STDW_IMM, dst: pdst, src2: base, imm: (neg ? -delta : delta) >>> 0, aux: amode };
      }
      return op;
    }
    if (low3 === 4) {
      const op12 = w & 0x0ffc;
      const r1 = (w >>> 13) & 31, r2 = (w >>> 18) & 31, rd = (w >>> 23) & 31;
      const dst = (s ? 32 : 0) + rd;
      const s2_x = ((s ^ x) ? 32 : 0) + r2;
      // OR.S immediate (0x08f0): dst = scst5 | v2
      if (op12 === 0x08f0) return { ...op, op: K.OR_RI, dst, src2: s2_x, imm: ((r1 << 27) >> 27) >>> 0 };
      // MVD (.M unary 0x00f0, r1=0x1a): 4-cycle delayed move dst = v2
      if (op12 === 0x00f0 && r1 === 0x1a) return { ...op, op: K.MVD, dst, src2: s2_x };
      return op;
    }
    if (low3 === 6) {
      const op12 = w & 0x0ffc;
      // SPINT (.L 0x0158): single-precision float to signed 32-bit int (4-cycle latency, RMODE=0 in AOT)
      if (op12 === 0x0158) {
        const r2 = (w >>> 18) & 31, rd = (w >>> 23) & 31;
        const dst = (s ? 32 : 0) + rd;
        const s2_x = ((s ^ x) ? 32 : 0) + r2;
        return { ...op, op: K.SPINT, dst, src2: s2_x, aux: s ? 16 : 0 }; // op.imm preserves cold_idx for slow fallback
      }
      return op;
    }
    if (low3 !== 0) return op;
    const op12 = w & 0x0ffc;
    const r1 = (w >>> 13) & 31, r2 = (w >>> 18) & 31, rd = (w >>> 23) & 31;
    const dst = (s ? 32 : 0) + rd;
    const s2_loc = (s ? 32 : 0) + r2;
    const s1_loc = (s ? 32 : 0) + r1;
    const s2_x = ((s ^ x) ? 32 : 0) + r2;
    // .D unit address arithmetic (AMR == 0 guaranteed in AOT!)
    if (op12 === 0x0840) return { ...op, op: K.ADD_RR, dst, src1: s2_loc, src2: s1_loc };
    if (op12 === 0x08c0) return { ...op, op: K.SUB_RR, dst, src1: s2_loc, src2: s1_loc };
    if (op12 === 0x0940) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: r1 >>> 0 };
    if (op12 === 0x09c0) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (-r1) >>> 0 };
    if (x === 1) {
      if (op12 === 0x0a40) return { ...op, op: K.ADDA_S, dst, src1: s1_loc, src2: s2_loc, aux: 1 };
      if (op12 === 0x0ac0) return { ...op, op: K.ADDA_S, dst, src1: s1_loc, src2: s2_loc, aux: 9 };
      if (op12 === 0x0b40) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (r1 << 1) >>> 0 };
      if (op12 === 0x0bc0) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (-(r1 << 1)) >>> 0 };
      if (op12 === 0x0c40) return { ...op, op: K.ADDA_S, dst, src1: s1_loc, src2: s2_loc, aux: 2 };
      if (op12 === 0x0cc0) return { ...op, op: K.ADDA_S, dst, src1: s1_loc, src2: s2_loc, aux: 10 };
      if (op12 === 0x0d40) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (r1 << 2) >>> 0 };
      if (op12 === 0x0dc0) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (-(r1 << 2)) >>> 0 };
      if (op12 === 0x0e40) return { ...op, op: K.ADDA_S, dst, src1: s1_loc, src2: s2_loc, aux: 3 };
      if (op12 === 0x0ec0) return { ...op, op: K.ADD_RI, dst, src2: s2_loc, imm: (r1 << 3) >>> 0 };
    }
    // CMPEQSP (0xe20), CMPGTSP (0xe60), CMPLTSP (0xea0) (.S unit)
    if (op12 === 0x0e20 || op12 === 0x0e60 || op12 === 0x0ea0) {
      const cmpOp = op12 === 0x0e20 ? K.CMPEQSP : (op12 === 0x0e60 ? K.CMPGTSP : K.CMPLTSP);
      return { ...op, op: cmpOp, dst, src1: s1_loc, src2: s2_x }; // op.imm preserves original cold_idx for slow fallback!
    }
    return op;
  }

  const pkts = new Array(pktCount);
  for (let i = 0; i < pktCount; i++) {
    const p = pktsPtr + i * O.PKT_REC_SZ;
    const opStart = dv.getUint32(p + 8, true);
    const opCnt = dv.getUint8(p + 16);
    const ops = new Array(opCnt);
    for (let j = 0; j < opCnt; j++) ops[j] = liftColdOp(readOp(dv, opsPtr + (opStart + j) * O.OP_SZ));
    pkts[i] = {
      pc: dv.getUint32(p, true),
      next_pc: dv.getUint32(p + 4, true),
      ctrl_cold_idx: dv.getUint32(p + 12, true),
      op_count: opCnt,
      span: dv.getUint8(p + 17),
      has_ctrl: dv.getUint8(p + 18),
      ops,
    };
  }

  const sploops = new Array(sploopCount);
  for (let s = 0; s < sploopCount; s++) {
    const base = sploopsPtr + s * O.TPL_SZ;
    const bodyPc = dv.getUint32(base + O.TPL_BODY_PC, true);
    const postPc = dv.getUint32(base + O.TPL_POST_PC, true);
    const fetchDelay = dv.getInt32(base + O.TPL_FDEL, true);
    const ii = dv.getUint8(base + O.TPL_II);
    const dynlen = dv.getUint8(base + O.TPL_DYNLEN);
    const coldBase = dv.getUint32(sploopColdBasePtr + s * 4, true);
    const phases = new Array(ii);
    for (let ph = 0; ph < ii; ph++) {
      const cnt = dv.getUint8(base + O.TPL_STEADY_CNT + ph);
      const rawOps = new Array(cnt);
      const rowBase = base + O.TPL_STEADY_OPS + ph * O.TPL_STEADY_CAP * O.OP_SZ;
      for (let j = 0; j < cnt; j++) rawOps[j] = readOp(dv, rowBase + j * O.OP_SZ);
      phases[ph] = flattenSploopOps(rawOps, coldBase).map(liftColdOp);
    }
    let hasAnyMask = false;
    const cycles = new Array(dynlen);
    for (let cy = 0; cy < dynlen; cy++) {
      const cBase = base + O.TPL_CYCLES + cy * O.CYC_SZ;
      const cnt = dv.getUint8(cBase + O.CYC_CNT);
      const mask = dv.getUint8(cBase + O.CYC_MASK);
      if (mask !== 0) hasAnyMask = true;
      const rawOps = new Array(cnt);
      for (let j = 0; j < cnt; j++) rawOps[j] = readOp(dv, cBase + O.CYC_COMPILED + j * O.OP_SZ);
      cycles[cy] = { mask, ops: flattenSploopOps(rawOps, coldBase).map(liftColdOp) };
    }
    sploops[s] = { bodyPc, postPc, fetchDelay, ii, dynlen, phases, cycles, hasAnyMask };
  }

  mainExports.wasm_compute_targets(entryPc);
  const isTargetArr = new Uint8Array(mainExports.memory.buffer, mainExports.wasm_is_target_ptr(), 131072);

  // ---- Step 1: Global Superblock Analysis (supports ALU, MPY, L2 LD/ST, ADDSP/SUBSP/MPYSP/INTSP, B_IMM/B_REG/CALLP!) ----
  function analyzeFoldedGlobal(k0) {
    const sbPkts = [];
    let brDelayRem = -1;
    let k = k0;
    while (k < pktCount && sbPkts.length < 14) {
      const cur = pkts[k];
      if (k > k0) {
        const prev = pkts[k - 1];
        if (prev.has_ctrl !== 0 || prev.next_pc !== cur.pc) break;
        if (brDelayRem < 0 && isTargetArr[(cur.pc - L2_BASE) >> 1] !== 0) break;
      }
      sbPkts.push(cur);
      k++;
      if (brDelayRem > 0) {
        brDelayRem -= cur.span;
        if (brDelayRem <= 0) break;
      } else {
        for (const op of cur.ops) {
          if ((op.op === K.B_IMM || op.op === K.B_REG || op.op === K.CALLP) && op.pred_reg === 0xff) {
            brDelayRem = 6 - cur.span;
          } else if (op.op === K.B_IMM && op.pred_reg !== 0xff) {
            brDelayRem = 6 - cur.span;
          }
        }
        if (brDelayRem === 0) break;
      }
    }

    let t = 0, brLandT = -1, brKind = null, brImm = 0, brReg = 0, brIssuePkt = -1;
    let hasStore = false, hasFp = false, needVals = 0, needFlags = 0;
    const sched = [];
    for (let pi = 0; pi < sbPkts.length; pi++) {
      const pkt = sbPkts[pi];
      let badPkt = (pkt.has_ctrl !== 0 || pkt.pc === watchPcConst);
      let pktVals = 0, pktFlags = 0, pktHasStore = false;
      let pktBrKind = null, pktBrImm = 0, pktBrReg = 0, pktBrCount = 0;
      if (!badPkt) {
        for (const op of pkt.ops) {
          if (op.op === K.COLD32 || op.op === K.COLD16) { badPkt = true; break; }
          if (op.op === K.MPYSP2DP || op.op === K.SPDP || op.op === K.DPSP || op.op === K.INTDP) { badPkt = true; break; }
          if (op.op === K.B_IMM || op.op === K.B_REG || op.op === K.CALLP) {
            if (brLandT >= 0 || pktBrCount > 0) { badPkt = true; break; }
            pktBrCount++;
            if (op.pred_reg !== 0xff) {
              if (op.op === K.B_IMM) { pktBrKind = "cond_imm"; pktBrImm = op.imm; pktBrReg = op.pred_reg | (op.pred_inv << 8); }
              else { badPkt = true; break; }
            } else {
              if (op.op === K.B_REG) { pktBrKind = "reg"; pktBrReg = op.src2; }
              else { pktBrKind = "imm"; pktBrImm = op.imm; }
            }
          }
          if (op.op >= K.STW_IMM && op.op <= K.STDW_IMM) pktHasStore = true;
          const isPred = op.pred_reg !== 0xff;
          if (isAluOp(op.op) || op.op === K.MVD) { pktVals++; if (isPred) pktFlags++; }
          else if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP || op.op === K.INTSP || op.op === K.SPINT || op.op === K.CMPEQSP || op.op === K.CMPGTSP || op.op === K.CMPLTSP) { pktVals++; pktFlags++; hasFp = true; }
          else if (op.op === K.CALLP) pktVals++;
          else if (op.op >= K.LDW_IMM && op.op <= K.LDDW_IMM) {
            if ((op.aux & 3) !== 0) { pktVals++; if (isPred) pktFlags++; }
            pktVals += (op.op === K.LDDW_IMM ? 2 : 1);
            if (isPred) pktFlags++;
          } else if (op.op >= K.STW_IMM && op.op <= K.STDW_IMM) {
            if ((op.aux & 3) !== 0) { pktVals++; if (isPred) pktFlags++; }
          } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) { pktVals++; if (isPred) pktFlags++; }
        }
      }
      if (badPkt || needVals + pktVals > 24 || needFlags + pktFlags > 12) {
        if (brLandT < 0 && pi > 0) break;
        if (brLandT >= 0 && brIssuePkt > 0 && sched[brIssuePkt].t >= minSbCyc) {
          t = sched[brIssuePkt].t;
          sched.length = brIssuePkt;
          brLandT = -1; brKind = null; brIssuePkt = -1;
          break;
        }
        return null;
      }
      if (pktBrKind !== null) { brLandT = t + 6; brIssuePkt = pi; brKind = pktBrKind; brImm = pktBrImm; brReg = pktBrReg; }
      if (pktHasStore) hasStore = true;
      needVals += pktVals; needFlags += pktFlags;
      sched.push({ t, pkt });
      t += pkt.span;
      if (brLandT >= 0 && t >= brLandT) {
        if (t !== brLandT) return null;
        break;
      }
    }
    if (brLandT >= 0 && t !== brLandT) {
      if (brIssuePkt > 0 && sched[brIssuePkt].t >= minSbCyc) {
        const prefixLen = brIssuePkt;
        t = sched[prefixLen].t;
        sched.length = prefixLen;
        brLandT = -1; brKind = null; brIssuePkt = -1;
      } else return null;
    }
    if (t < minSbCyc || sched.length === 0) return null;
    return {
      startIdx: k0, totalCyc: t, nPkts: sched.length, brLandT, brKind, brImm, brReg, brIssuePkt,
      hasStore, hasFp, needVals, needFlags, sched, sbPkts: sbPkts.slice(0, sched.length),
    };
  }

  const sbs = [];
  const sbIdAtPkt = new Int32Array(pktCount).fill(-1);
  for (let i = 0; i < pktCount; ) {
    const sp = analyzeFoldedGlobal(i);
    if (sp) {
      const sbid = sbs.length;
      sbs.push(sp);
      sbIdAtPkt[i] = sbid;
      i += sp.nPkts;
    } else {
      i++;
    }
  }
  const numSbs = sbs.length;

  // ---- Step 2: 16-Packet General Micro-Chunks ----
  const numGen = Math.ceil(pktCount / GEN_CHUNK_SZ);
  const totalDispatchFns = numSbs + numGen;

  const pcToDispatch = new Map();
  for (let i = 0; i < pktCount; i++) {
    const pc = pkts[i].pc;
    const hw = (pc - L2_BASE) >> 1;
    const sbid = sbIdAtPkt[i];
    const tableIdx = sbid >= 0 ? sbid : (numSbs + Math.floor(i / GEN_CHUNK_SZ));
    const lid = sbid >= 0 ? 0 : (i % GEN_CHUNK_SZ);
    const val = (tableIdx << 8) | lid;
    dv.setInt32(pcToChunkPtr + hw * 4, val, true);
    pcToDispatch.set(pc, { tableIdx, lid, fnIdx: -1 });
  }

  // ---- Types & Imports ----
  const TYPES = [
    [[T.i32], []],                                                 // 0
    [[T.i32, T.i32], []],                                          // 1
    [[T.i32, T.i32], [T.i32]],                                     // 2
    [[T.i32, T.i32], [T.i64]],                                     // 3
    [[T.i32, T.i32, T.i32], []],                                   // 4
    [[T.i32, T.i32, T.i64], []],                                   // 5
    [[T.i32, T.i32, T.i32, T.i64], []],                            // 6
    [[T.i32, T.i32, T.i32, T.i32, T.i32], [T.i32]],                // 7
    [[T.i32, T.i32, T.i32, T.i32, T.i32, T.i32], []],              // 8
    [[T.i32, T.i64, T.i32, T.i32], []],                            // 9
    [[T.i32, T.i64], []],                                          // 10
    [[T.i32, T.i64], [T.i32]],                                     // 11: sploop / aot_run
    [[T.i32, T.i64, T.i32], [T.i32]],                              // 12
    [[T.i32, T.i64, T.i32], [T.i64]],                              // 13
    [[T.i32, T.i64, T.i32], []],                                   // 14
    [[T.i32, T.i64, T.i32, T.i32], []],                            // 15
    [[T.i32, T.i64, T.i32, T.i64], []],                            // 16
    [[T.i32, T.i64, T.i32, T.i32, T.i32], []],                     // 17
    [[T.i32, T.i64, T.i32, T.i32, T.i32, T.i32], []],              // 18
    [[T.i32, T.i64, T.i32, T.i32, T.i32, T.i32, T.i32], []],       // 19
    [[T.i32, T.i64, T.i64, T.i32, T.i32], []],                     // 20
    [[T.i32], [T.i32]],                                            // 21
    [[T.i32, T.i64, T.i32, T.i64, T.i64, T.i64, T.i32], [T.i32]],  // 22: tail-call SB / micro-chunk
  ];

  const IMPORTS = [
    ["rt_exec_cold32", 1], ["rt_exec_cold16", 1], ["rt_handle_ctrl", 7],
    ["rt_accept_irq", 1], ["rt_mmio_read32", 2], ["rt_mmio_read16", 2],
    ["rt_mmio_read8", 2], ["rt_mmio_read64", 3], ["rt_mmio_write32", 4],
    ["rt_mmio_write16", 4], ["rt_mmio_write8", 4], ["rt_mmio_write64", 5],
    ["rt_on_l2_write", 6], ["rt_fp_slow_sp", 8], ["rt_fp_slow_dpsp", 9],
    ["rt_commit_wb_slow", 0], ["rt_check_l2_write", 4], ["rt_set_fault", 4],
  ];
  const IMP = {};
  IMPORTS.forEach(([name], idx) => { IMP[name] = idx; });

  const FN_BASE = IMPORTS.length;
  const FN = {
    commit_wb:   FN_BASE + 0,
    sched_wb:    FN_BASE + 1,
    sched_br:    FN_BASE + 2,
    apply_br:    FN_BASE + 3,
    l2_rd32:     FN_BASE + 4,
    l2_rd16:     FN_BASE + 5,
    l2_rd8:      FN_BASE + 6,
    l2_rd64:     FN_BASE + 7,
    l2_wr32:     FN_BASE + 8,
    l2_wr16:     FN_BASE + 9,
    l2_wr8:      FN_BASE + 10,
    l2_wr64:     FN_BASE + 11,
    fp_sp:       FN_BASE + 12,
    fp_mpysp2dp: FN_BASE + 13,
    fp_spdp:     FN_BASE + 14,
    fp_dpsp:     FN_BASE + 15,
    fp_intsp:    FN_BASE + 16,
    fp_intdp:    FN_BASE + 17,
    nop_skip:    FN_BASE + 18,
    aot_run:     FN_BASE + 19,
  };
  const SB_FN_BASE = FN_BASE + 20;
  const GEN_FN_BASE = SB_FN_BASE + numSbs;
  const SPLOOP_FN_BASE = GEN_FN_BASE + numGen;

  for (const entry of pcToDispatch.values()) entry.fnIdx = SB_FN_BASE + entry.tableIdx;

  const funcTypes = [
    10, 17, 14, 11,
    12, 12, 12, 13,
    15, 15, 15, 16,
    19, 18, 17, 20, 17, 15,
    21, 11,
  ];
  for (let i = 0; i < totalDispatchFns; i++) funcTypes.push(22);
  for (let i = 0; i < sploopCount; i++) funcTypes.push(11);

  const bodies = [];

  // ---- Internal Helpers (0..18) ----
  const canInlineSlowWb = (O.CTRL === O.GPR + 256) && (O.PIPE_ILC === O.GPR + 384) && (O.PC === O.PIPE_ILC + 8);
  // C674xWbSlot stores `count: u8` at O.WB_CNT, `has_slow: u8` at O.WB_CNT + 1,
  // and `port_mask: u16` in the 2-byte tail padding at O.WB_CNT + 2.
  const hasWbPortMask = O.WB_CNT + 4 <= O.WB_SLOT_SZ;
  {
    const c = new ByteBuf(512);
    c.get(0); c.ld16u(O.WB_MASK); c.tee(2);
    c.i32c(1); c.get(1); c.b(W.i32_wrap_i64); c.i32c(15); c.b(W.i32_and); c.tee(3); c.b(W.i32_shl); c.tee(4);
    c.b(W.i32_and); c.b(W.i32_eqz); c.b2(W.if_, T.void); c.b(W.return_); c.b(W.end);
    c.get(0); c.i32c(O.WB); c.b(W.i32_add); c.get(3); c.i32c(O.WB_SLOT_SZ); c.b(W.i32_mul); c.b(W.i32_add); c.set(5);
    c.get(5); c.ld8u(O.WB_SLOW);
    c.b2(W.if_, T.void);
      if (canInlineSlowWb) {
        c.get(0); c.ld16u(O.WB_SLOW_MASK); c.get(4); c.b(W.i32_and);
        c.b2(W.if_, T.void);
          c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.call(IMP.rt_commit_wb_slow); c.b(W.return_);
        c.b(W.end);
        c.get(5); c.ld8u(O.WB_CNT); c.set(6);
        c.get(6);
        c.b2(W.if_, T.void);
          // Pre-scan: inline only if every entry targets a GPR, PIPE_ILC/PIPE_RILC, or non-side-effecting ctrl reg
          // (reject CSR=65, ICR=67, ISR=71, ECR=77, TSR=90, and any slot > 97).
          c.i32c(0); c.set(7);
          c.b2(W.loop, T.void);
            c.get(5); c.get(7); c.b(W.i32_add); c.ld8u(O.WB_REG); c.tee(8);
            c.i32c(64); c.b(W.i32_ge_u);
            c.b2(W.if_, T.void);
              c.get(8); c.i32c(96); c.b(W.i32_lt_u);
              c.b2(W.if_, T.void);
                c.i32c(1); c.get(8); c.i32c(64); c.b(W.i32_sub); c.b(W.i32_shl);
                c.i32c(0x0400208a); c.b(W.i32_and);
                c.b2(W.if_, T.void);
                  c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.call(IMP.rt_commit_wb_slow); c.b(W.return_);
                c.b(W.end);
              c.b(W.else_);
                c.get(8); c.i32c(97); c.b(W.i32_gt_u);
                c.b2(W.if_, T.void);
                  c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.call(IMP.rt_commit_wb_slow); c.b(W.return_);
                c.b(W.end);
              c.b(W.end);
            c.b(W.end);
            c.get(7); c.i32c(1); c.b(W.i32_add); c.tee(7); c.get(6); c.b(W.i32_lt_u); c.b2(W.br_if, 0);
          c.b(W.end);
          c.i32c(0); c.set(7);
          c.b2(W.loop, T.void);
            c.get(5); c.get(7); c.b(W.i32_add); c.ld8u(O.WB_REG); c.tee(8);
            c.i32c(2); c.b(W.i32_shl); c.get(0); c.b(W.i32_add); c.set(9);
            c.get(8); c.i32c(96); c.b(W.i32_ge_u);
            c.b2(W.if_, T.void);
              c.get(9); c.get(5); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.WB_VAL); c.st32(O.GPR);
            c.b(W.else_);
              c.get(5); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.WB_MASK_F); c.tee(10);
              c.i32c(-1); c.b(W.i32_eq);
              c.b2(W.if_, T.void);
                c.get(9); c.get(5); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.WB_VAL); c.st32(O.GPR);
              c.b(W.else_);
                c.get(9);
                c.get(9); c.ld32(O.GPR); c.get(10); c.i32c(-1); c.b(W.i32_xor); c.b(W.i32_and);
                c.get(5); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.WB_VAL); c.get(10); c.b(W.i32_and);
                c.b(W.i32_or); c.st32(O.GPR);
              c.b(W.end);
            c.b(W.end);
            c.get(7); c.i32c(1); c.b(W.i32_add); c.tee(7); c.get(6); c.b(W.i32_lt_u); c.b2(W.br_if, 0);
          c.b(W.end);
          c.get(5); c.i32c(0); c.st8(O.WB_CNT);
          if (hasWbPortMask) { c.get(5); c.i32c(0); c.st16(O.WB_CNT + 2); }
          c.get(0); c.get(0); c.ld32(O.PENDING_WB); c.get(6); c.b(W.i32_sub); c.st32(O.PENDING_WB);
        c.b(W.end);
        c.get(5); c.i32c(0); c.st8(O.WB_SLOW);
        c.get(0); c.get(2); c.get(4); c.i32c(-1); c.b(W.i32_xor); c.b(W.i32_and); c.st16(O.WB_MASK);
        c.b(W.return_);
      } else {
        c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.call(IMP.rt_commit_wb_slow); c.b(W.return_);
      }
    c.b(W.end);
    c.get(5); c.ld8u(O.WB_CNT); c.set(6);
    c.i32c(0); c.set(7);
    c.get(6);
    c.b2(W.if_, T.void);
      c.b2(W.loop, T.void);
        c.get(0); c.get(5); c.get(7); c.b(W.i32_add); c.ld8u(O.WB_REG); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add);
        c.get(5); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.WB_VAL); c.st32(O.GPR);
        c.get(7); c.i32c(1); c.b(W.i32_add); c.tee(7); c.get(6); c.b(W.i32_lt_u); c.b2(W.br_if, 0);
      c.b(W.end);
      c.get(5); c.i32c(0); c.st8(O.WB_CNT);
      if (hasWbPortMask) { c.get(5); c.i32c(0); c.st16(O.WB_CNT + 2); }
      c.get(0); c.get(0); c.ld32(O.PENDING_WB); c.get(6); c.b(W.i32_sub); c.st32(O.PENDING_WB);
    c.b(W.end);
    c.get(0); c.get(2); c.get(4); c.i32c(-1); c.b(W.i32_xor); c.b(W.i32_and); c.st16(O.WB_MASK);
    bodies.push(encodeFuncBody([[9, T.i32]], c));
  }
  {
    const c = new ByteBuf(256);
    c.get(1); c.b(W.i32_wrap_i64); c.get(2); c.b(W.i32_add); c.i32c(15); c.b(W.i32_and); c.set(5);
    c.get(0); c.i32c(O.WB); c.b(W.i32_add); c.get(5); c.i32c(O.WB_SLOT_SZ); c.b(W.i32_mul); c.b(W.i32_add); c.set(6);
    c.get(6); c.ld8u(O.WB_CNT); c.set(7);
    if (hasWbPortMask) {
      c.get(7); c.b(W.i32_eqz);
      c.b2(W.if_, T.void); c.get(6); c.i32c(0); c.st16(O.WB_CNT + 2); c.b(W.end);
    }
    c.get(7); c.i32c(24); c.b(W.i32_ge_u);
    c.b2(W.if_, T.void); c.get(0); c.i32c(8); c.get(0); c.ld32(O.PC); c.call(IMP.rt_set_fault); c.b(W.return_); c.b(W.end);
    c.get(6); c.get(7); c.b(W.i32_add); c.get(3); c.st8(O.WB_REG);
    c.get(6); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.get(4); c.st32(O.WB_VAL);
    c.get(6); c.ld8u(O.WB_SLOW);
    c.b2(W.if_, T.void); c.get(6); c.get(7); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.i32c(-1); c.st32(O.WB_MASK_F); c.b(W.end);
    c.get(6); c.get(7); c.i32c(1); c.b(W.i32_add); c.st8(O.WB_CNT);
    c.get(0); c.get(0); c.ld16u(O.WB_MASK); c.i32c(1); c.get(5); c.b(W.i32_shl); c.b(W.i32_or); c.st16(O.WB_MASK);
    c.get(0); c.get(0); c.ld32(O.PENDING_WB); c.i32c(1); c.b(W.i32_add); c.st32(O.PENDING_WB);
    bodies.push(encodeFuncBody([[3, T.i32]], c));
  }
  {
    const c = new ByteBuf(128);
    c.get(0); c.ld8u(O.BR_CNT); c.set(3);
    c.get(3); c.i32c(8); c.b(W.i32_ge_u);
    c.b2(W.if_, T.void); c.get(0); c.i32c(8); c.get(2); c.call(IMP.rt_set_fault); c.b(W.return_); c.b(W.end);
    c.get(0); c.get(3); c.i32c(3); c.b(W.i32_shl); c.b(W.i32_add); c.get(1); c.i64c(6n); c.b(W.i64_add); c.st64(O.BR_CYC);
    c.get(0); c.get(3); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.get(2); c.st32(O.BR_TGT);
    c.get(0); c.get(3); c.i32c(1); c.b(W.i32_add); c.st8(O.BR_CNT);
    bodies.push(encodeFuncBody([[1, T.i32]], c));
  }
  {
    const c = new ByteBuf(256);
    c.get(0); c.ld8u(O.BR_CNT); c.set(4);
    c.i32c(0); c.set(2); c.i32c(0); c.set(3); c.i32c(0); c.set(5);
    c.get(4);
    c.b2(W.if_, T.void);
      c.b2(W.loop, T.void);
        c.get(0); c.get(2); c.i32c(3); c.b(W.i32_shl); c.b(W.i32_add); c.ld64(O.BR_CYC); c.get(1); c.b(W.i64_le_u);
        c.b2(W.if_, T.void);
          c.get(0); c.get(0); c.get(2); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.BR_TGT); c.st32(O.PC);
          c.i32c(1); c.set(5);
        c.b(W.else_);
          c.get(3); c.get(2); c.b(W.i32_ne);
          c.b2(W.if_, T.void);
            c.get(0); c.get(3); c.i32c(3); c.b(W.i32_shl); c.b(W.i32_add);
            c.get(0); c.get(2); c.i32c(3); c.b(W.i32_shl); c.b(W.i32_add); c.ld64(O.BR_CYC); c.st64(O.BR_CYC);
            c.get(0); c.get(3); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add);
            c.get(0); c.get(2); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.BR_TGT); c.st32(O.BR_TGT);
          c.b(W.end);
          c.get(3); c.i32c(1); c.b(W.i32_add); c.set(3);
        c.b(W.end);
        c.get(2); c.i32c(1); c.b(W.i32_add); c.tee(2); c.get(4); c.b(W.i32_lt_u); c.b2(W.br_if, 0);
      c.b(W.end);
      c.get(0); c.get(3); c.st8(O.BR_CNT);
    c.b(W.end);
    c.get(5);
    bodies.push(encodeFuncBody([[4, T.i32]], c));
  }
  function emitL2ReadFn(size, loadOp, align, mmioImp, alignMask) {
    const c = new ByteBuf(96);
    if (alignMask) { c.get(2); c.i32c(alignMask); c.b(W.i32_and); c.set(2); }
    c.get(2); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(3);
    c.i32c(L2_SIZE - size); c.b(W.i32_le_u);
    c.b2(W.if_, size === 8 ? T.i64 : T.i32);
      c.get(3); c.b2(loadOp, align); c.uleb(l2RamPtr);
    c.b(W.else_);
      c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.get(2); c.call(mmioImp);
    c.b(W.end);
    return encodeFuncBody([[1, T.i32]], c);
  }
  bodies.push(emitL2ReadFn(4, W.i32_load, 2, IMP.rt_mmio_read32, ~3));
  bodies.push(emitL2ReadFn(2, W.i32_load16_u, 0, IMP.rt_mmio_read16, 0));
  bodies.push(emitL2ReadFn(1, W.i32_load8_u, 0, IMP.rt_mmio_read8, 0));
  bodies.push(emitL2ReadFn(8, W.i64_load, 0, IMP.rt_mmio_read64, 0));

  function emitL2WriteFn(size, storeOp, align, mmioImp) {
    const wSpan = (watchWHi - watchWLo + size - 1) >>> 0;
    const wBase = (watchWLo - (size - 1)) | 0;
    const hasW2 = watchW2Hi > watchW2Lo;
    const w2Span = hasW2 ? ((watchW2Hi - watchW2Lo + size - 1) >>> 0) : 0;
    const w2Base = hasW2 ? ((watchW2Lo - (size - 1)) | 0) : 0;
    const c = new ByteBuf(224);
    c.get(2); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(4);
    c.i32c(L2_SIZE - size); c.b(W.i32_le_u);
    c.b2(W.if_, T.void);
      c.get(2); c.i32c(wBase); c.b(W.i32_sub); c.i32c(wSpan | 0); c.b(W.i32_lt_u);
      if (hasW2) {
        c.get(2); c.i32c(w2Base); c.b(W.i32_sub); c.i32c(w2Span | 0); c.b(W.i32_lt_u);
        c.b(W.i32_or);
      }
      c.b2(W.if_, T.void);
        c.get(0); c.ld32(O.ON_L2_WR);
        c.b2(W.if_, T.void);
          c.get(0); c.get(1); c.st64(O.CYCLE);
          c.get(0); c.get(2); c.i32c(size); c.get(3); if (size < 8) c.b(W.i64_extend_i32_u);
          c.call(IMP.rt_on_l2_write);
          c.get(0); c.ld8u(O.STATUS);
          c.b2(W.if_, T.void); c.b(W.return_); c.b(W.end);
        c.b(W.end);
      c.b(W.end);
      c.get(4); emitMaxCodeOff(c); c.b(W.i32_lt_u);
      c.b2(W.if_, T.void);
        c.get(4); c.i32c(9); c.b(W.i32_shr_u); c.tee(5);
        c.i32c(6); c.b(W.i32_shr_u); c.i32c(3); c.b(W.i32_shl); c.ld64(watchMaskPtr);
        c.i64c(1n); c.get(5); c.i32c(63); c.b(W.i32_and); c.b(W.i64_extend_i32_u); c.b(W.i64_shl);
        c.b(W.i64_and); c.i64c(0n); c.b(W.i64_ne);
        if (size > 1) {
          c.get(4); c.i32c(size - 1); c.b(W.i32_add); c.i32c(9); c.b(W.i32_shr_u); c.tee(5);
          c.i32c(6); c.b(W.i32_shr_u); c.i32c(3); c.b(W.i32_shl); c.ld64(watchMaskPtr);
          c.i64c(1n); c.get(5); c.i32c(63); c.b(W.i32_and); c.b(W.i64_extend_i32_u); c.b(W.i64_shl);
          c.b(W.i64_and); c.i64c(0n); c.b(W.i64_ne);
          c.b(W.i32_or);
        }
        c.b2(W.if_, T.void); c.get(0); c.get(4); c.i32c(size); c.call(IMP.rt_check_l2_write); c.b(W.end);
      c.b(W.end);
      c.get(4); c.get(3); c.b2(storeOp, align); c.uleb(l2RamPtr);
    c.b(W.else_);
      c.get(0); c.get(1); c.st64(O.CYCLE); c.get(0); c.get(2); c.get(3); c.call(mmioImp);
    c.b(W.end);
    return encodeFuncBody([[2, T.i32]], c);
  }
  bodies.push(emitL2WriteFn(4, W.i32_store, 0, IMP.rt_mmio_write32));
  bodies.push(emitL2WriteFn(2, W.i32_store16, 0, IMP.rt_mmio_write16));
  bodies.push(emitL2WriteFn(1, W.i32_store8, 0, IMP.rt_mmio_write8));
  bodies.push(emitL2WriteFn(8, W.i64_store, 0, IMP.rt_mmio_write64));

  function emitIsNormalOrZeroSp(c, regLocal, tmpLocal) {
    c.get(regLocal); c.i32c(0x7fffffff); c.b(W.i32_and); c.tee(tmpLocal);
    c.b(W.i32_eqz);
    c.get(tmpLocal); c.i32c(0x00800000); c.b(W.i32_sub); c.i32c(0x7f000000); c.b(W.i32_lt_u);
    c.b(W.i32_or);
  }
  function emitIsNormalOrZeroDp(c, raw64Local) {
    c.get(raw64Local); c.i64c(0x7fffffffffffffffn); c.b(W.i64_and); c.b(W.i64_eqz);
    c.get(raw64Local); c.i64c(0x7fffffffffffffffn); c.b(W.i64_and);
    c.i64c(0x0010000000000000n); c.b(W.i64_sub); c.i64c(0x7fe0000000000000n); c.b(W.i64_lt_u);
    c.b(W.i32_or);
  }
  function emitFpNeedsFlag(c, ctrlIdx, auxEmit) {
    c.get(0); c.ld32(O.CTRL + ctrlIdx * 4);
    c.i32c(0x80); auxEmit(); c.b(W.i32_shl);
    c.b(W.i32_and); c.b(W.i32_eqz);
    c.get(0); c.ld16u(O.WB_SLOW_MASK); c.i32c(0); c.b(W.i32_ne);
    c.b(W.i32_or);
  }
  // Exact IEEE-754 + C674x FADCR/FMCR inexact/underflow fast-path check matching c674x_aot.c.
  // Leaves i32 (1 = exact fast result written to resLoc; 0 = must call rt_fp_slow_sp).
  function emitSpArithFastOk(c, kind, aLoc, bLoc, resLoc, tmpLoc, daLoc, dbLoc, fdLoc, auxEmit, needsFlagEmit = null) {
    emitIsNormalOrZeroSp(c, aLoc, tmpLoc); emitIsNormalOrZeroSp(c, bLoc, tmpLoc); c.b(W.i32_and);
    c.b2(W.if_, T.i32);
      if (needsFlagEmit) needsFlagEmit(c);
      else emitFpNeedsFlag(c, kind === K.MPYSP ? 29 : 27, auxEmit);
      c.b2(W.if_, T.i32);
        c.get(aLoc); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.tee(daLoc);
        c.get(bLoc); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.tee(dbLoc);
        c.b(kind === K.ADDSP ? W.f64_add : (kind === K.SUBSP ? W.f64_sub : W.f64_mul));
        c.tee(fdLoc); c.b(W.f32_demote_f64); c.b(W.i32_reinterpret_f32); c.set(resLoc);
        emitIsNormalOrZeroSp(c, resLoc, tmpLoc);
        c.get(resLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.i32c(0); c.b(W.i32_ne);
        c.get(fdLoc); c.f64z(); c.b(W.f64_eq); c.b(W.i32_or); c.b(W.i32_and);
        // inexact check (including sticky bit when adding/subtracting tiny nonzero to large)
        c.get(resLoc); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.get(fdLoc); c.b(W.f64_ne);
        if (kind === K.ADDSP || kind === K.SUBSP) {
          c.get(daLoc); c.f64z(); c.b(W.f64_ne); c.get(dbLoc); c.f64z(); c.b(W.f64_ne); c.b(W.i32_and);
          c.get(fdLoc); c.get(daLoc); c.b(W.f64_eq);
          c.get(fdLoc); c.get(dbLoc); if (kind === K.SUBSP) c.b(W.f64_neg); c.b(W.f64_eq);
          c.b(W.i32_or); c.b(W.i32_and); c.b(W.i32_or);
        }
        c.b(W.i32_eqz); c.b(W.i32_and);
      c.b(W.else_);
        // INEX already set for this unit side and wb_slow_mask == 0: compute directly in f32.
        c.get(aLoc); c.b(W.f32_reinterpret_i32);
        c.get(bLoc); c.b(W.f32_reinterpret_i32);
        c.b(kind === K.ADDSP ? W.f32_add : (kind === K.SUBSP ? W.f32_sub : W.f32_mul));
        c.b(W.i32_reinterpret_f32); c.set(resLoc);
        emitIsNormalOrZeroSp(c, resLoc, tmpLoc);
        if (kind === K.MPYSP) {
          c.get(resLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.i32c(0); c.b(W.i32_ne);
          c.get(aLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.b(W.i32_eqz); c.b(W.i32_or);
          c.get(bLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.b(W.i32_eqz); c.b(W.i32_or);
          c.b(W.i32_and);
        }
      c.b(W.end);
    c.b(W.else_);
      c.i32c(0);
    c.b(W.end);
  }
  function emitDpspFastOk(c, raw64Loc, resLoc, tmpLoc, fdLoc, auxEmit, needsFlagEmit = null) {
    emitIsNormalOrZeroDp(c, raw64Loc);
    c.b2(W.if_, T.i32);
      c.get(raw64Loc); c.b(W.f64_reinterpret_i64); c.tee(fdLoc);
      c.b(W.f32_demote_f64); c.b(W.i32_reinterpret_f32); c.set(resLoc);
      emitIsNormalOrZeroSp(c, resLoc, tmpLoc);
      c.get(resLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.i32c(0); c.b(W.i32_ne);
      c.get(fdLoc); c.f64z(); c.b(W.f64_eq); c.b(W.i32_or); c.b(W.i32_and);
      c.get(resLoc); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.get(fdLoc); c.b(W.f64_ne);
      if (needsFlagEmit) needsFlagEmit(c);
      else emitFpNeedsFlag(c, 27, auxEmit);
      c.b(W.i32_and); c.b(W.i32_eqz); c.b(W.i32_and);
    c.b(W.else_);
      c.i32c(0);
    c.b(W.end);
  }
  function emitIntspFastOk(c, srcLoc, resLoc, fdLoc, auxEmit, needsFlagEmit = null) {
    c.get(srcLoc); c.b(W.f64_convert_i32_s); c.tee(fdLoc);
    c.b(W.f32_demote_f64); c.b(W.i32_reinterpret_f32); c.tee(resLoc);
    c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.get(fdLoc); c.b(W.f64_ne);
    if (needsFlagEmit) needsFlagEmit(c);
    else emitFpNeedsFlag(c, 27, auxEmit);
    c.b(W.i32_and); c.b(W.i32_eqz);
  }
  // Exact SPINT (RMODE=0 guaranteed in AOT) fast-path check matching fp_sp_to_int().
  // Fast path covers ±0.0 and normals with exp in 1..=157 (|fv| <= 2^31 - 128), so
  // i32.trunc_f32_s(f32.nearest(fv)) never traps and matches ties-to-even bit-for-bit.
  function emitSpintFastOk(c, srcLoc, resLoc, tmpLoc, auxEmit, needsFlagEmit = null) {
    c.get(srcLoc); c.i32c(0x7fffffff); c.b(W.i32_and); c.tee(tmpLoc);
    c.b(W.i32_eqz);
    c.get(tmpLoc); c.i32c(0x00800000); c.b(W.i32_sub); c.i32c(0x4e800000); c.b(W.i32_lt_u);
    c.b(W.i32_or);
    c.b2(W.if_, T.i32);
      c.get(srcLoc); c.b(W.f32_reinterpret_i32); c.b(W.f32_nearest); c.b(W.i32_trunc_f32_s); c.set(resLoc);
      if (needsFlagEmit) needsFlagEmit(c);
      else emitFpNeedsFlag(c, 27, auxEmit);
      c.b2(W.if_, T.i32);
        c.get(resLoc); c.b(W.f32_convert_i32_s);
        c.get(srcLoc); c.b(W.f32_reinterpret_i32);
        c.b(W.f32_eq);
      c.b(W.else_);
        c.i32c(1);
      c.b(W.end);
    c.b(W.else_);
      c.i32c(0);
    c.b(W.end);
  }
  {
    const c = new ByteBuf(384);
    c.get(2); c.i32c(K.ADDSP); c.b(W.i32_eq);
    c.b2(W.if_, T.i32);
      emitSpArithFastOk(c, K.ADDSP, 3, 4, 8, 7, 9, 10, 11, () => c.get(6));
    c.b(W.else_); c.get(2); c.i32c(K.SUBSP); c.b(W.i32_eq);
      c.b2(W.if_, T.i32);
        emitSpArithFastOk(c, K.SUBSP, 3, 4, 8, 7, 9, 10, 11, () => c.get(6));
      c.b(W.else_);
        emitSpArithFastOk(c, K.MPYSP, 3, 4, 8, 7, 9, 10, 11, () => c.get(6));
      c.b(W.end);
    c.b(W.end);
    c.b2(W.if_, T.void); c.get(0); c.get(1); c.i32c(4); c.get(5); c.get(8); c.call(FN.sched_wb); c.b(W.return_); c.b(W.end);
    c.get(0); c.get(1); c.st64(O.CYCLE);
    c.get(0); c.get(2); c.get(3); c.get(4); c.get(5); c.get(6); c.call(IMP.rt_fp_slow_sp);
    bodies.push(encodeFuncBody([[2, T.i32], [3, T.f64]], c));
  }
  {
    const c = new ByteBuf(160);
    emitIsNormalOrZeroSp(c, 2, 6); emitIsNormalOrZeroSp(c, 3, 6); c.b(W.i32_and);
    c.b2(W.if_, T.void);
      c.get(2); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32);
      c.get(3); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32);
      c.b(W.f64_mul); c.b(W.i64_reinterpret_f64); c.set(7);
      c.get(0); c.get(1); c.i32c(4); c.get(4); c.get(7); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
      c.get(0); c.get(1); c.i32c(5); c.get(4); c.i32c(1); c.b(W.i32_add);
      c.get(7); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
      c.b(W.return_);
    c.b(W.end);
    c.get(0); c.get(1); c.st64(O.CYCLE);
    c.get(0); c.i32c(K.MPYSP2DP); c.get(2); c.get(3); c.get(4); c.get(5); c.call(IMP.rt_fp_slow_sp);
    bodies.push(encodeFuncBody([[1, T.i32], [1, T.i64]], c));
  }
  {
    const c = new ByteBuf(144);
    emitIsNormalOrZeroSp(c, 2, 5);
    c.b2(W.if_, T.void);
      c.get(2); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.b(W.i64_reinterpret_f64); c.set(6);
      c.get(0); c.get(1); c.i32c(1); c.get(3); c.get(6); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
      c.get(0); c.get(1); c.i32c(2); c.get(3); c.i32c(1); c.b(W.i32_add);
      c.get(6); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
      c.b(W.return_);
    c.b(W.end);
    c.get(0); c.get(1); c.st64(O.CYCLE);
    c.get(0); c.i32c(K.SPDP); c.i32c(0); c.get(2); c.get(3); c.get(4); c.call(IMP.rt_fp_slow_sp);
    bodies.push(encodeFuncBody([[1, T.i32], [1, T.i64]], c));
  }
  {
    const c = new ByteBuf(256);
    emitDpspFastOk(c, 2, 6, 5, 7, () => c.get(4));
    c.b2(W.if_, T.void); c.get(0); c.get(1); c.i32c(4); c.get(3); c.get(6); c.call(FN.sched_wb); c.b(W.return_); c.b(W.end);
    c.get(0); c.get(1); c.st64(O.CYCLE);
    c.get(0); c.get(2); c.get(3); c.get(4); c.call(IMP.rt_fp_slow_dpsp);
    bodies.push(encodeFuncBody([[2, T.i32], [1, T.f64]], c));
  }
  {
    const c = new ByteBuf(192);
    emitIntspFastOk(c, 2, 5, 6, () => c.get(4));
    c.b2(W.if_, T.void); c.get(0); c.get(1); c.i32c(4); c.get(3); c.get(5); c.call(FN.sched_wb); c.b(W.return_); c.b(W.end);
    c.get(0); c.get(1); c.st64(O.CYCLE);
    c.get(0); c.i32c(K.INTSP); c.i32c(0); c.get(2); c.get(3); c.get(4); c.call(IMP.rt_fp_slow_sp);
    bodies.push(encodeFuncBody([[1, T.i32], [1, T.f64]], c));
  }
  {
    const c = new ByteBuf(96);
    c.get(2); c.b(W.f64_convert_i32_s); c.b(W.i64_reinterpret_f64); c.set(4);
    c.get(0); c.get(1); c.i32c(4); c.get(3); c.get(4); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
    c.get(0); c.get(1); c.i32c(5); c.get(3); c.i32c(1); c.b(W.i32_add);
    c.get(4); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
    bodies.push(encodeFuncBody([[1, T.i64]], c));
  }
  {
    const c = new ByteBuf(384);
    c.get(0); c.ld64(O.CYCLE); c.set(1);
    c.get(0); c.ld64(O.RUN_LIMIT); c.set(2);
    c.i32c(0); c.set(10);
    c.b2(W.loop, T.void);
      c.get(1); c.get(2); c.b(W.i64_ge_u);
      c.b2(W.if_, T.void); c.i32c(1); c.get(10); c.b(W.i32_or); c.b(W.return_); c.b(W.end);
      c.get(0); c.ld16u(O.WB_MASK); c.tee(8);
      c.b2(W.if_, T.void); c.get(0); c.get(1); c.call(FN.commit_wb); c.get(0); c.ld16u(O.WB_MASK); c.set(8); c.b(W.end);
      c.get(0); c.ld8u(O.BR_CNT); c.tee(7);
      c.b2(W.if_, T.void);
        c.get(0); c.get(1); c.call(FN.apply_br);
        c.b2(W.if_, T.void); c.i32c(2); c.set(10); c.b(W.end);
        c.get(0); c.ld8u(O.BR_CNT); c.set(7);
      c.b(W.end);
      c.get(0); c.ld32(O.NOP_REM); c.b(W.i64_extend_i32_u); c.set(3);
      c.get(3); c.b(W.i64_eqz); c.b2(W.if_, T.void); c.get(10); c.b(W.return_); c.b(W.end);
      c.get(2); c.get(1); c.b(W.i64_sub); c.set(4);
      c.get(3); c.get(4); c.b(W.i64_gt_u); c.b2(W.if_, T.void); c.get(4); c.set(3); c.b(W.end);
      c.get(3); c.i64c(1n); c.b(W.i64_gt_u); c.get(8); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.get(1); c.b(W.i32_wrap_i64); c.i32c(15); c.b(W.i32_and); c.set(9);
        c.get(8); c.get(9); c.b(W.i32_shr_u);
        c.get(8); c.i32c(16); c.get(9); c.b(W.i32_sub); c.b(W.i32_shl); c.i32c(0xffff); c.b(W.i32_and);
        c.b(W.i32_or); c.b(W.i32_ctz); c.b(W.i64_extend_i32_u); c.set(5);
        c.get(5); c.get(3); c.b(W.i64_lt_u); c.b2(W.if_, T.void); c.get(5); c.set(3); c.b(W.end);
      c.b(W.end);
      c.get(3); c.i64c(1n); c.b(W.i64_gt_u); c.get(7); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.i32c(0); c.set(6);
        c.b2(W.loop, T.void);
          c.get(0); c.get(6); c.i32c(3); c.b(W.i32_shl); c.b(W.i32_add); c.ld64(O.BR_CYC); c.set(5);
          c.get(5); c.get(1); c.b(W.i64_gt_u);
          c.b2(W.if_, T.void);
            c.get(5); c.get(1); c.b(W.i64_sub); c.set(5);
            c.get(5); c.get(3); c.b(W.i64_lt_u); c.b2(W.if_, T.void); c.get(5); c.set(3); c.b(W.end);
          c.b(W.end);
          c.get(6); c.i32c(1); c.b(W.i32_add); c.tee(6); c.get(7); c.b(W.i32_lt_u); c.b2(W.br_if, 0);
        c.b(W.end);
      c.b(W.end);
      c.get(0); c.get(0); c.ld32(O.NOP_REM); c.get(3); c.b(W.i32_wrap_i64); c.b(W.i32_sub); c.st32(O.NOP_REM);
      c.get(1); c.get(3); c.b(W.i64_add); c.set(1);
      c.get(0); c.get(1); c.st64(O.CYCLE);
      c.get(0); c.get(0); c.ld64(O.ACTIVE); c.get(3); c.b(W.i64_add); c.st64(O.ACTIVE);
      c.get(0); c.ld32(O.NOP_REM); c.i32c(0); c.b(W.i32_gt_u); c.b2(W.br_if, 0);
    c.b(W.end);
    c.get(10);
    bodies.push(encodeFuncBody([[5, T.i64], [5, T.i32]], c));
  }

  // 19: $aot_run(cpu=0, limit=1) -> i32
  {
    const c = new ByteBuf(384);
    incCnt(c, 0);
    c.b2(W.loop, T.void);
      c.get(0); c.ld64(O.CYCLE); c.get(0); c.ld64(O.RUN_LIMIT); c.b(W.i64_ge_u);
      c.b2(W.if_, T.void); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);

      c.get(0); c.ld8u(O.LP_ACTIVE);
      c.b2(W.if_, T.void);
        c.get(0); c.ld8u(O.LP_STEADY); c.b(W.i32_eqz);
        c.get(0); c.ld32(O.LP_FIN); c.i32c(0x7fffffff); c.b(W.i32_ne); c.b(W.i32_or);
        c.get(0); c.ld8u(O.LP_INIT0); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
        c.get(0); c.ld8u(O.LP_POST); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
        c.get(0); c.ld8u(O.BR_CNT); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
        c.get(0); c.ld8u(O.LP_PH); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
        c.b2(W.if_, T.void); incCnt(c, 6); c.i32c(-1); c.b(W.return_); c.b(W.end);
        c.get(0); c.ld32(O.LP_TPL); c.ld32(O.TPL_BODY_PC);
        c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(2); c.i32c(L2_SIZE); c.b(W.i32_ge_u);
        c.b2(W.if_, T.void); incCnt(c, 6); c.i32c(-1); c.b(W.return_); c.b(W.end);
        c.get(2); c.i32c(1); c.b(W.i32_shl); c.ld32(pcToSploopPtr); c.tee(5);
        c.i32c(0); c.b(W.i32_lt_s);
        c.b2(W.if_, T.void); incCnt(c, 6); c.i32c(-1); c.b(W.return_); c.b(W.end);
        incCnt(c, 2);
        c.get(0); c.get(0); c.ld64(O.RUN_LIMIT); c.get(5); c.i32c(totalDispatchFns); c.b(W.i32_add);
        c.b(W.call_indirect); c.uleb(11); c.b(0); c.tee(4);
        c.i32c(-2); c.b(W.i32_eq); c.b2(W.br_if, 1);
        c.get(4); c.b(W.return_);
      c.b(W.end);

      c.get(0); c.ld32(O.NOP_REM);
      c.b2(W.if_, T.void);
        c.get(0); c.call(FN.nop_skip); c.i32c(1); c.b(W.i32_and);
        c.b2(W.if_, T.void); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);
        c.b2(W.br, 1);
      c.b(W.end);

      c.get(0); c.ld32(O.PC); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(2);
      c.i32c(L2_SIZE); c.b(W.i32_ge_u); c.get(2); c.i32c(1); c.b(W.i32_and); c.b(W.i32_or);
      c.b2(W.if_, T.void); incCnt(c, 5); c.i32c(-1); c.b(W.return_); c.b(W.end);
      c.get(2); c.i32c(1); c.b(W.i32_shl); c.ld32(pcToChunkPtr); c.tee(3);
      c.i32c(0); c.b(W.i32_lt_s);
      c.b2(W.if_, T.void); incCnt(c, 5); c.i32c(-1); c.b(W.return_); c.b(W.end);
      incCnt(c, 1);
      c.get(0); c.ld16u(O.WB_MASK);
      c.get(0); c.ld8u(O.BR_CNT); c.i32c(16); c.b(W.i32_shl); c.b(W.i32_or);
      c.get(0); c.ld32(O.CTRL + 5 * 4); c.get(0); c.ld32(O.CTRL + 4 * 4); c.b(W.i32_and);
      c.i32c(0xfff0); c.b(W.i32_and); c.i32c(0); c.b(W.i32_ne);
      c.get(0); c.ld32(O.CTRL + 4); c.i32c(1); c.b(W.i32_and);
      c.get(0); c.ld16u(O.WB_SLOW_MASK); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
      c.b(W.i32_and);
      c.i32c(24); c.b(W.i32_shl); c.b(W.i32_or);
      c.set(5);
      c.get(0); c.get(0); c.ld64(O.RUN_LIMIT);
      c.get(3); c.i32c(255); c.b(W.i32_and);
      c.get(0); c.ld64(O.CYCLE);
      c.get(0); c.ld64(O.ACTIVE);
      c.get(0); c.ld64(O.PKTS);
      c.get(5);
      c.get(3); c.i32c(8); c.b(W.i32_shr_u);
      c.b(W.call_indirect); c.uleb(22); c.b(0); c.tee(4);
      c.i32c(-2); c.b(W.i32_eq); c.b2(W.br_if, 0);
      c.get(4); c.b(W.return_);
    c.b(W.end);
    c.i32c(-1);
    bodies.push(encodeFuncBody([[4, T.i32]], c));
  }

  // ---- Shared ALU & MPY ----
  function emitAluExpr(c, op, getReg, tmpA, tmpB) {
    switch (op.op) {
      case K.MV: getReg(c, op.src2); return;
      case K.MVK: c.i32c(op.imm | 0); return;
      case K.MVKH: getReg(c, op.dst); c.i32c(0xffff); c.b(W.i32_and); c.i32c(op.imm | 0); c.b(W.i32_or); return;
      case K.ADD_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_add); return;
      case K.ADD_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_add); return;
      case K.SUB_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_sub); return;
      case K.SUB_IR: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_sub); return;
      case K.AND_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_and); return;
      case K.AND_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_and); return;
      case K.ANDN_RR: getReg(c, op.src1); getReg(c, op.src2); c.i32c(-1); c.b(W.i32_xor); c.b(W.i32_and); return;
      case K.OR_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_or); return;
      case K.OR_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_or); return;
      case K.XOR_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_xor); return;
      case K.XOR_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_xor); return;
      case K.SHL_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_shl); return;
      case K.SHL_RR:
        getReg(c, op.src1); c.i32c(63); c.b(W.i32_and); c.tee(tmpA); c.i32c(32); c.b(W.i32_ge_u);
        c.b2(W.if_, T.i32); c.i32c(0); c.b(W.else_); getReg(c, op.src2); c.get(tmpA); c.b(W.i32_shl); c.b(W.end); return;
      case K.SHR_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_shr_s); return;
      case K.SHR_RR:
        getReg(c, op.src1); c.i32c(63); c.b(W.i32_and); c.tee(tmpA); c.i32c(32); c.b(W.i32_ge_u);
        c.b2(W.if_, T.i32); getReg(c, op.src2); c.i32c(31); c.b(W.i32_shr_s);
        c.b(W.else_); getReg(c, op.src2); c.get(tmpA); c.b(W.i32_shr_s); c.b(W.end); return;
      case K.SHRU_RI: getReg(c, op.src2); c.i32c(op.imm | 0); c.b(W.i32_shr_u); return;
      case K.SHRU_RR:
        getReg(c, op.src1); c.i32c(63); c.b(W.i32_and); c.tee(tmpA); c.i32c(32); c.b(W.i32_ge_u);
        c.b2(W.if_, T.i32); c.i32c(0); c.b(W.else_); getReg(c, op.src2); c.get(tmpA); c.b(W.i32_shr_u); c.b(W.end); return;
      case K.EXT_I: getReg(c, op.src2); c.i32c(op.src1); c.b(W.i32_shl); c.i32c(op.aux); c.b(W.i32_shr_s); return;
      case K.EXTU_I: getReg(c, op.src2); c.i32c(op.src1); c.b(W.i32_shl); c.i32c(op.aux); c.b(W.i32_shr_u); return;
      case K.SET_I: {
        const a = op.src1, b = op.aux; getReg(c, op.src2);
        if (b >= a) { c.i32c(((0xffffffff >>> (31 - (b - a))) << a) | 0); c.b(W.i32_or); }
        return;
      }
      case K.CLR_I: {
        const a = op.src1, b = op.aux; getReg(c, op.src2);
        if (b >= a) { c.i32c((~((0xffffffff >>> (31 - (b - a))) << a)) | 0); c.b(W.i32_and); }
        return;
      }
      case K.CMPEQ_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_eq); return;
      case K.CMPEQ_RI: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_eq); return;
      case K.CMPLT_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_lt_s); return;
      case K.CMPLT_RI: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_lt_s); return;
      case K.CMPGT_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_gt_s); return;
      case K.CMPGT_RI: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_gt_s); return;
      case K.CMPLTU_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_lt_u); return;
      case K.CMPLTU_RI: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_lt_u); return;
      case K.CMPGTU_RR: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_gt_u); return;
      case K.CMPGTU_RI: c.i32c(op.imm | 0); getReg(c, op.src2); c.b(W.i32_gt_u); return;
      case K.ADD2:
        getReg(c, op.src1); c.set(tmpA); getReg(c, op.src2); c.set(tmpB);
        c.get(tmpA); c.i32c(0xffff); c.b(W.i32_and); c.get(tmpB); c.i32c(0xffff); c.b(W.i32_and);
        c.b(W.i32_add); c.i32c(0xffff); c.b(W.i32_and);
        c.get(tmpA); c.i32c(16); c.b(W.i32_shr_u); c.get(tmpB); c.i32c(16); c.b(W.i32_shr_u);
        c.b(W.i32_add); c.i32c(16); c.b(W.i32_shl); c.b(W.i32_or); return;
      case K.SUB2:
        getReg(c, op.src1); c.set(tmpA); getReg(c, op.src2); c.set(tmpB);
        c.get(tmpA); c.i32c(0xffff); c.b(W.i32_and); c.get(tmpB); c.i32c(0xffff); c.b(W.i32_and);
        c.b(W.i32_sub); c.i32c(0xffff); c.b(W.i32_and);
        c.get(tmpA); c.i32c(16); c.b(W.i32_shr_u); c.get(tmpB); c.i32c(16); c.b(W.i32_shr_u);
        c.b(W.i32_sub); c.i32c(16); c.b(W.i32_shl); c.b(W.i32_or); return;
      case K.LMBD_I: getReg(c, op.src2); if (op.imm === 0) { c.i32c(-1); c.b(W.i32_xor); } c.b(W.i32_clz); return;
      case K.LMBD_R:
        getReg(c, op.src1); c.i32c(1); c.b(W.i32_and);
        c.b2(W.if_, T.i32); getReg(c, op.src2); c.b(W.i32_clz);
        c.b(W.else_); getReg(c, op.src2); c.i32c(-1); c.b(W.i32_xor); c.b(W.i32_clz); c.b(W.end); return;
      case K.ADDA_S:
        getReg(c, op.src2); getReg(c, op.src1); c.i32c(op.aux & 7); c.b(W.i32_shl);
        c.b((op.aux & 8) ? W.i32_sub : W.i32_add); return;
      default: throw new Error(`unexpected ALU op ${op.op}`);
    }
  }

  function emitMpyExpr(c, op, getReg) {
    switch (op.op) {
      case K.MPY32: getReg(c, op.src1); getReg(c, op.src2); c.b(W.i32_mul); return 4;
      case K.MPY:
        getReg(c, op.src1); c.i32c(16); c.b(W.i32_shl); c.i32c(16); c.b(W.i32_shr_s);
        getReg(c, op.src2); c.i32c(16); c.b(W.i32_shl); c.i32c(16); c.b(W.i32_shr_s); c.b(W.i32_mul); return 2;
      case K.MPYU:
        getReg(c, op.src1); c.i32c(0xffff); c.b(W.i32_and);
        getReg(c, op.src2); c.i32c(0xffff); c.b(W.i32_and); c.b(W.i32_mul); return 2;
      case K.MPYH:
        getReg(c, op.src1); c.i32c(16); c.b(W.i32_shr_s);
        getReg(c, op.src2); c.i32c(16); c.b(W.i32_shr_s); c.b(W.i32_mul); return 2;
      case K.MPYHL:
        getReg(c, op.src1); c.i32c(16); c.b(W.i32_shr_s);
        getReg(c, op.src2); c.i32c(16); c.b(W.i32_shl); c.i32c(16); c.b(W.i32_shr_s); c.b(W.i32_mul); return 2;
      case K.MPYLH:
        getReg(c, op.src1); c.i32c(16); c.b(W.i32_shl); c.i32c(16); c.b(W.i32_shr_s);
        getReg(c, op.src2); c.i32c(16); c.b(W.i32_shr_s); c.b(W.i32_mul); return 2;
      default: throw new Error(`unexpected MPY op ${op.op}`);
    }
  }

  function getMemReg(c, reg) { c.get(0); c.ld32(O.GPR + reg * 4); }
  function emitPredOpen(c, op, getReg) {
    if (op.pred_reg === 0xff) return false;
    getReg(c, op.pred_reg);
    if (op.pred_inv) c.b(W.i32_eqz);
    c.b2(W.if_, T.void);
    return true;
  }

  // Inline L2 Read/Write helpers shared by BOTH Folded SBs and General Micro-Chunks!
  function emitFastL2Read(c, op, addrLoc, tmpLoc, cycEmit, mmioFlagLoc = -1) {
    const markMmio = () => { if (mmioFlagLoc >= 0) { c.i32c(1); c.set(mmioFlagLoc); } };
    if (op.op === K.LDW_IMM) {
      c.get(addrLoc); c.i32c(~3); c.b(W.i32_and); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(tmpLoc);
      c.i32c(L2_SIZE - 4); c.b(W.i32_le_u);
      c.b2(W.if_, T.i32); c.get(tmpLoc); c.ld32(l2RamPtr);
      c.b(W.else_); markMmio(); c.get(0); cycEmit(); c.get(addrLoc); c.call(FN.l2_rd32); c.b(W.end);
    } else if (op.op === K.LDDW_IMM) {
      c.get(addrLoc); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(tmpLoc);
      c.i32c(L2_SIZE - 8); c.b(W.i32_le_u);
      c.b2(W.if_, T.i64); c.get(tmpLoc); c.ld64(l2RamPtr, 0);
      c.b(W.else_); markMmio(); c.get(0); cycEmit(); c.get(addrLoc); c.call(FN.l2_rd64); c.b(W.end);
    } else if (op.op === K.LDH_IMM || op.op === K.LDHU_IMM) {
      c.get(addrLoc); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(tmpLoc);
      c.i32c(L2_SIZE - 2); c.b(W.i32_le_u);
      c.b2(W.if_, T.i32); c.get(tmpLoc); c.ld16u(l2RamPtr, 0);
      c.b(W.else_); markMmio(); c.get(0); cycEmit(); c.get(addrLoc); c.call(FN.l2_rd16); c.b(W.end);
      if (op.op === K.LDH_IMM) { c.i32c(16); c.b(W.i32_shl); c.i32c(16); c.b(W.i32_shr_s); }
    } else {
      c.get(addrLoc); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(tmpLoc);
      c.i32c(L2_SIZE - 1); c.b(W.i32_le_u);
      c.b2(W.if_, T.i32); c.get(tmpLoc); c.ld8u(l2RamPtr);
      c.b(W.else_); markMmio(); c.get(0); cycEmit(); c.get(addrLoc); c.call(FN.l2_rd8); c.b(W.end);
      if (op.op === K.LDB_IMM) { c.i32c(24); c.b(W.i32_shl); c.i32c(24); c.b(W.i32_shr_s); }
    }
  }

  function emitFastL2Write(c, op, addrLoc, tmpLoc, cycEmit, onFaultSync) {
    const size = op.op === K.STDW_IMM ? 8 : (op.op === K.STW_IMM ? 4 : (op.op === K.STH_IMM ? 2 : 1));
    const wSpan = (watchWHi - watchWLo + size - 1) >>> 0;
    const wBase = (watchWLo - (size - 1)) | 0;
    const hasW2 = watchW2Hi > watchW2Lo;
    const w2Span = hasW2 ? ((watchW2Hi - watchW2Lo + size - 1) >>> 0) : 0;
    const w2Base = hasW2 ? ((watchW2Lo - (size - 1)) | 0) : 0;
    if (size === 4 || size === 8) {
      c.get(addrLoc); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(tmpLoc);
      c.i32c(L2_SIZE - size); c.b(W.i32_le_u);
      c.get(tmpLoc); emitMaxCodeOff(c); c.b(W.i32_ge_u); c.b(W.i32_and);
      c.get(addrLoc); c.i32c(wBase); c.b(W.i32_sub); c.i32c(wSpan | 0); c.b(W.i32_ge_u); c.b(W.i32_and);
      if (hasW2) {
        c.get(addrLoc); c.i32c(w2Base); c.b(W.i32_sub); c.i32c(w2Span | 0); c.b(W.i32_ge_u); c.b(W.i32_and);
      }
      c.b2(W.if_, T.void);
        if (size === 4) { c.get(tmpLoc); getMemReg(c, op.dst); c.st32(l2RamPtr, 0); }
        else {
          c.get(tmpLoc);
          getMemReg(c, op.dst + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl);
          getMemReg(c, op.dst); c.b(W.i64_extend_i32_u); c.b(W.i64_or);
          c.st64(l2RamPtr, 0);
        }
      c.b(W.else_);
        if (size === 4) { c.get(0); cycEmit(); c.get(addrLoc); getMemReg(c, op.dst); c.call(FN.l2_wr32); }
        else {
          c.get(0); cycEmit(); c.get(addrLoc);
          getMemReg(c, op.dst + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl);
          getMemReg(c, op.dst); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.call(FN.l2_wr64);
        }
        c.get(0); c.ld64(O.RUN_LIMIT); c.set(1);
        c.get(0); c.ld8u(O.STATUS);
        c.b2(W.if_, T.void); onFaultSync(); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);
      c.b(W.end);
    } else {
      if (size === 2) { c.get(0); cycEmit(); c.get(addrLoc); getMemReg(c, op.dst); c.call(FN.l2_wr16); }
      else { c.get(0); cycEmit(); c.get(addrLoc); getMemReg(c, op.dst); c.call(FN.l2_wr8); }
      c.get(0); c.ld64(O.RUN_LIMIT); c.set(1);
      c.get(0); c.ld8u(O.STATUS);
      c.b2(W.if_, T.void); onFaultSync(); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);
    }
  }

  const P_CYC = 3, P_ACT = 4, P_PKT = 5, P_FLAGS = 6;
  function emitSyncOutParams(c) {
    c.get(0); c.get(P_CYC); c.st64(O.CYCLE);
    c.get(0); c.get(P_ACT); c.st64(O.ACTIVE);
    c.get(0); c.get(P_PKT); c.st64(O.PKTS);
  }

  // Check whether a folded superblock is a provably side-effect-free self-loop
  // (zero stores/calls/cold/FP/base-mutation, disjoint written vs live-in regs).
  // When executing purely from L2 RAM with no pending WB/BR/IRQ/breakpoint, whole
  // idle spin iterations before `limit` can be fast-forwarded with exact cycle/packet parity.
  function analyzePureSelfLoop(sp) {
    if (cntPtr || sp.hasStore || sp.hasFp || sp.totalCyc < 2) return null;
    const startPc = sp.sbPkts[0].pc;
    const fallPc = sp.sbPkts[sp.nPkts - 1].next_pc;
    let selfEdge = null;
    if (sp.brKind === "imm" && sp.brImm === startPc) selfEdge = "imm";
    else if (sp.brKind === "cond_imm" && sp.brImm === startPc) selfEdge = "cond_taken";
    else if (sp.brKind === "cond_imm" && fallPc === startPc) selfEdge = "cond_fall";
    else return null;
    if (watchPcConst && sp.sbPkts.some((p) => p.pc === watchPcConst)) return null;

    const uncondDefAt = new Map();
    const liveIn = new Set();
    const written = new Set();
    const noteRead = (r, curT) => {
      if (r === undefined || r === null || r === 0xff || r >= 64) return;
      const defT = uncondDefAt.get(r);
      if (defT === undefined || defT > curT) liveIn.add(r);
    };
    const noteWrite = (r, landT, uncond) => {
      if (r === undefined || r === null || r >= 64) return;
      if (landT > sp.totalCyc) return false;
      written.add(r);
      if (uncond) {
        const prev = uncondDefAt.get(r);
        if (prev === undefined || landT < prev) uncondDefAt.set(r, landT);
      }
      return true;
    };

    for (let pi = 0; pi < sp.sched.length; pi++) {
      const { t: curT, pkt: curPkt } = sp.sched[pi];
      if (pi === sp.brIssuePkt && sp.brKind === "cond_imm") {
        noteRead(sp.brReg & 0xff, curT);
      }
      for (const op of curPkt.ops) {
        if (op.op === K.NOP || op.op === K.END || op.op === K.B_IMM) continue;
        if (op.op === K.CALLP || op.op === K.B_REG || op.op === K.COLD32 || op.op === K.COLD16) return null;
        if (op.op >= K.STW_IMM && op.op <= K.STDW_IMM) return null;
        if (op.op >= K.ADDSP && op.op <= K.INTDP) return null;
        if (op.op >= K.CMPEQSP && op.op <= K.CMPLTSP) return null;
        if (op.op === K.SPINT) return null;

        const isPred = op.pred_reg !== 0xff;
        if (isPred) noteRead(op.pred_reg, curT);

        if (isAluOp(op.op)) {
          const usesS1 = !(op.op === K.MV || op.op === K.MVK || op.op === K.MVKH
            || op.op === K.ADD_RI || op.op === K.SUB_IR || op.op === K.AND_RI || op.op === K.OR_RI || op.op === K.XOR_RI
            || op.op === K.SHL_RI || op.op === K.SHR_RI || op.op === K.SHRU_RI
            || op.op === K.EXT_I || op.op === K.EXTU_I || op.op === K.SET_I || op.op === K.CLR_I
            || op.op === K.CMPEQ_RI || op.op === K.CMPLT_RI || op.op === K.CMPGT_RI
            || op.op === K.CMPLTU_RI || op.op === K.CMPGTU_RI || op.op === K.LMBD_I);
          const usesS2 = !(op.op === K.MVK || op.op === K.MVKH);
          if (usesS1) noteRead(op.src1, curT);
          if (usesS2) noteRead(op.src2, curT);
          if (op.op === K.MVKH) noteRead(op.dst, curT);
          if (!noteWrite(op.dst, curT + 1, !isPred)) return null;
        } else if (op.op === K.MVD) {
          noteRead(op.src2, curT);
          if (!noteWrite(op.dst, curT + 4, !isPred)) return null;
        } else if (op.op >= K.LDW_IMM && op.op <= K.LDDW_IMM) {
          if ((op.aux & 3) !== 0) return null;
          noteRead(op.src2, curT);
          if (!noteWrite(op.dst, curT + 5, !isPred)) return null;
          if (op.op === K.LDDW_IMM && !noteWrite(op.dst + 1, curT + 5, !isPred)) return null;
        } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
          noteRead(op.src1, curT);
          noteRead(op.src2, curT);
          const lat = op.op === K.MPY32 ? 4 : 2;
          if (!noteWrite(op.dst, curT + lat, !isPred)) return null;
        } else {
          return null;
        }
      }
    }
    for (const r of written) {
      if (liveIn.has(r)) return null;
    }
    return selfEdge;
  }

  // ---- Step 3: Emit L_WBM-Tolerant Folded Superblock Functions ($sb_0 .. $sb_{numSbs-1}) ----
  for (let sbid = 0; sbid < numSbs; sbid++) {
    const sp = sbs[sbid];
    const pureSelfEdge = analyzePureSelfLoop(sp);
    const S_TMP64 = 7, S_TA = 8, S_TB = 9, S_ADDR = 10, S_ENT = 11, S_BRT = 12, S_RES = 13;
    const S_VALS = 14;
    const S_FLGS = S_VALS + sp.needVals;
    const S_MMIO = pureSelfEdge ? (S_FLGS + sp.needFlags) : -1;
    const S_FDA = S_FLGS + sp.needFlags + (pureSelfEdge ? 1 : 0), S_FDB = S_FDA + 1, S_FD = S_FDA + 2;
    const nI32Locals = 6 + sp.needVals + sp.needFlags + (pureSelfEdge ? 1 : 0);
    const genCid = Math.floor(sp.startIdx / GEN_CHUNK_SZ);
    const genLid = sp.startIdx % GEN_CHUNK_SZ;
    const c = new ByteBuf(512);

    // L_WBM-TOLERANT GUARD: ONLY requires brc==0 && irqd==0 (i.e. (P_FLAGS & 0xffff0000) == 0) AND cyc + totalCyc < limit!
    // (When this holds, P_FLAGS IS literally L_WBM in bits 0..15!)
    c.get(P_FLAGS); c.i32c(0xffff0000 | 0); c.b(W.i32_and); c.b(W.i32_eqz);
    c.get(P_CYC); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_add); c.get(1); c.b(W.i64_lt_u); c.b(W.i32_and);
    c.b(W.i32_eqz);
    c.b2(W.if_, T.void);
      c.get(0); c.get(1); c.i32c(genLid); c.get(P_CYC); c.get(P_ACT); c.get(P_PKT); c.get(P_FLAGS);
      c.rcall(GEN_FN_BASE + genCid);
    c.b(W.end);
    // Track whether the iteration is unsafe to fast-forward: non-zero if entry
    // had any pending writebacks (which could mutate live-ins mid-iteration) or
    // if any load in the superblock fell back to MMIO.
    if (S_MMIO >= 0) { c.get(P_FLAGS); c.set(S_MMIO); }

    incCnt(c, 3);
    const commitsAt = new Map();
    let nextVal = 0, nextFlg = 0;
    const addCommit = (landT, dst, valSlot, flgSlot) => {
      let list = commitsAt.get(landT);
      if (!list) { list = []; commitsAt.set(landT, list); }
      list.push({ dst, valSlot, flgSlot });
    };
    // Exact cycle `ct` commit: drain external WB up to max C674x DP latency (10 cycles; or any cycle if an FP slow-path set P_FLAGS)
    const flushAt = (ct) => {
      if (ct <= 10 || sp.hasFp) {
        c.get(P_FLAGS);
        c.b2(W.if_, T.void);
          c.get(P_FLAGS); c.i32c(1); c.get(P_CYC); c.b(W.i32_wrap_i64);
          if (ct > 0) { c.i32c(ct); c.b(W.i32_add); }
          c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            c.get(0); c.get(P_CYC); if (ct > 0) { c.i64c(BigInt(ct)); c.b(W.i64_add); }
            c.call(FN.commit_wb);
            c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS);
          c.b(W.end);
        c.b(W.end);
      }

      const list = commitsAt.get(ct);
      if (!list) return;
      for (const w of list) {
        if (w.flgSlot >= 0) { c.get(S_FLGS + w.flgSlot); c.b2(W.if_, T.void); }
        c.get(0); c.get(S_VALS + w.valSlot); c.st32(O.GPR + w.dst * 4);
        if (w.flgSlot >= 0) c.b(W.end);
      }
      commitsAt.delete(ct);
    };

    let prevT = 0;
    for (let pi = 0; pi < sp.sched.length; pi++) {
      const { t: curT, pkt: curPkt } = sp.sched[pi];
      for (let ct = prevT; ct <= curT; ct++) flushAt(ct);
      prevT = curT + 1;

      const cycEmit = curT === 0
        ? () => c.get(P_CYC)
        : () => { c.get(P_CYC); c.i64c(BigInt(curT)); c.b(W.i64_add); };
      const faultSync = () => { c.get(0); cycEmit(); c.st64(O.CYCLE); };

      if (pi === sp.brIssuePkt) {
        if (sp.brKind === "reg") { getMemReg(c, sp.brReg); c.set(S_BRT); }
        else if (sp.brKind === "cond_imm") {
          getMemReg(c, sp.brReg & 0xff);
          if (sp.brReg >> 8) c.b(W.i32_eqz);
          else { c.i32c(0); c.b(W.i32_ne); }
          c.set(S_BRT);
        }
      }

      for (const op of curPkt.ops) {
        if (op.op === K.NOP || op.op === K.END || op.op === K.B_IMM || op.op === K.B_REG) continue;
        const isPred = op.pred_reg !== 0xff;
        if (op.op === K.CALLP) {
          const vs = nextVal++;
          c.i32c(op.addr | 0); c.set(S_VALS + vs);
          addCommit(curT + 1, op.dst, vs, -1);
        } else if (isAluOp(op.op)) {
          const vs = nextVal++, fs = isPred ? nextFlg++ : -1;
          if (isPred) { c.i32c(0); c.set(S_FLGS + fs); }
          const pred = emitPredOpen(c, op, getMemReg);
          emitAluExpr(c, op, getMemReg, S_TA, S_TB); c.set(S_VALS + vs);
          if (isPred) { c.i32c(1); c.set(S_FLGS + fs); }
          if (pred) c.b(W.end);
          addCommit(curT + 1, op.dst, vs, fs);
        } else if (op.op === K.MVD) {
          const vs = nextVal++, fs = isPred ? nextFlg++ : -1;
          if (isPred) { c.i32c(0); c.set(S_FLGS + fs); }
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(S_VALS + vs);
          if (isPred) { c.i32c(1); c.set(S_FLGS + fs); }
          if (pred) c.b(W.end);
          addCommit(curT + 4, op.dst, vs, fs);
        } else if (op.op === K.SPINT) {
          const vs = nextVal++, fs = nextFlg++;
          c.i32c(0); c.set(S_FLGS + fs);
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(S_TB);
          emitSpintFastOk(c, S_TB, S_RES, S_ADDR, () => c.i32c(op.aux));
          c.b2(W.if_, T.void);
            c.get(S_RES); c.set(S_VALS + vs); c.i32c(1); c.set(S_FLGS + fs);
          c.b(W.else_);
            c.get(0); cycEmit(); c.st64(O.CYCLE);
            c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
            c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS);
          c.b(W.end);
          if (pred) c.b(W.end);
          addCommit(curT + 4, op.dst, vs, fs);
        } else if (op.op === K.INTSP) {
          const vs = nextVal++, fs = nextFlg++;
          c.i32c(0); c.set(S_FLGS + fs);
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(S_TB);
          emitIntspFastOk(c, S_TB, S_RES, S_FD, () => c.i32c(op.aux));
          c.b2(W.if_, T.void);
            c.get(S_RES); c.set(S_VALS + vs); c.i32c(1); c.set(S_FLGS + fs);
          c.b(W.else_);
            c.get(0); cycEmit(); c.st64(O.CYCLE);
            c.get(0); c.i32c(K.INTSP); c.i32c(0); c.get(S_TB); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp);
            c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS);
          c.b(W.end);
          if (pred) c.b(W.end);
          addCommit(curT + 4, op.dst, vs, fs);
        } else if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP) {
          const vs = nextVal++, fs = nextFlg++;
          c.i32c(0); c.set(S_FLGS + fs);
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src1); c.set(S_TA); getMemReg(c, op.src2); c.set(S_TB);
          emitSpArithFastOk(c, op.op, S_TA, S_TB, S_RES, S_ADDR, S_FDA, S_FDB, S_FD, () => c.i32c(op.aux));
          c.b2(W.if_, T.void);
            c.get(S_RES); c.set(S_VALS + vs); c.i32c(1); c.set(S_FLGS + fs);
          c.b(W.else_);
            c.get(0); cycEmit(); c.st64(O.CYCLE);
            c.get(0); c.i32c(op.op); c.get(S_TA); c.get(S_TB); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp);
            c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS);
          c.b(W.end);
          if (pred) c.b(W.end);
          addCommit(curT + 4, op.dst, vs, fs);
        } else if (op.op === K.CMPEQSP || op.op === K.CMPGTSP || op.op === K.CMPLTSP) {
          const vs = nextVal++, fs = nextFlg++;
          c.i32c(0); c.set(S_FLGS + fs);
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src1); c.set(S_TA); getMemReg(c, op.src2); c.set(S_TB);
          emitIsNormalOrZeroSp(c, S_TA, S_RES); emitIsNormalOrZeroSp(c, S_TB, S_RES); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            c.get(S_TA); c.b(W.f32_reinterpret_i32); c.get(S_TB); c.b(W.f32_reinterpret_i32);
            c.b(op.op === K.CMPEQSP ? W.f32_eq : (op.op === K.CMPGTSP ? W.f32_gt : W.f32_lt));
            c.set(S_VALS + vs); c.i32c(1); c.set(S_FLGS + fs);
          c.b(W.else_);
            c.get(0); cycEmit(); c.st64(O.CYCLE);
            c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
            c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS);
          c.b(W.end);
          if (pred) c.b(W.end);
          addCommit(curT + 1, op.dst, vs, fs);
        } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
          const amode = op.aux & 3;
          const bvs = amode !== 0 ? nextVal++ : -1, bfs = (amode !== 0 && isPred) ? nextFlg++ : -1;
          const isLoad = op.op <= K.LDDW_IMM, isDw = op.op === K.LDDW_IMM;
          const vs = isLoad ? nextVal++ : -1, vsHi = isDw ? nextVal++ : -1;
          const lfs = (isLoad && isPred) ? nextFlg++ : -1;
          if (bfs >= 0) { c.i32c(0); c.set(S_FLGS + bfs); }
          if (lfs >= 0) { c.i32c(0); c.set(S_FLGS + lfs); }
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(S_TA); c.get(S_TA); c.i32c(op.imm | 0); c.b(W.i32_add); c.set(S_TB);
          if (amode !== 0) { c.get(S_TB); c.set(S_VALS + bvs); if (bfs >= 0) { c.i32c(1); c.set(S_FLGS + bfs); } }
          c.get(amode === 2 ? S_TA : S_TB); c.set(S_ADDR);
          if (isLoad) {
            emitFastL2Read(c, op, S_ADDR, S_TA, cycEmit, S_MMIO);
            if (isDw) {
              c.set(S_TMP64);
              c.get(S_TMP64); c.b(W.i32_wrap_i64); c.set(S_VALS + vs);
              c.get(S_TMP64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.set(S_VALS + vsHi);
            } else c.set(S_VALS + vs);
            if (lfs >= 0) { c.i32c(1); c.set(S_FLGS + lfs); }
          } else {
            emitFastL2Write(c, op, S_ADDR, S_TA, cycEmit, faultSync);
          }
          if (pred) c.b(W.end);
          if (amode !== 0) addCommit(curT + 1, op.src2, bvs, bfs);
          if (isLoad) {
            addCommit(curT + 5, op.dst, vs, lfs);
            if (isDw) addCommit(curT + 5, op.dst + 1, vsHi, lfs);
          }
        } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
          const vs = nextVal++, fs = isPred ? nextFlg++ : -1;
          if (isPred) { c.i32c(0); c.set(S_FLGS + fs); }
          const pred = emitPredOpen(c, op, getMemReg);
          const lat = emitMpyExpr(c, op, getMemReg); c.set(S_VALS + vs);
          if (isPred) { c.i32c(1); c.set(S_FLGS + fs); }
          if (pred) c.b(W.end);
          addCommit(curT + lat, op.dst, vs, fs);
        }
      }

      // If a store in this packet invalidated the active JIT (SMC), bail at this
      // packet boundary with synchronized CPU state, pending WBs, and in-flight
      // branch so subsequent packets in the same folded superblock cannot run stale code.
      if (pi + 1 < sp.sched.length && curPkt.ops.some((op) => op.op >= K.STW_IMM && op.op <= K.STDW_IMM)) {
        c.get(0); c.ld32(O.AOT_RUN); c.b(W.i32_eqz);
        c.b2(W.if_, T.void);
          for (const [landT, list] of [...commitsAt.entries()].sort((a, b) => a[0] - b[0])) {
            const remLat = landT - curT;
            for (const w of list) {
              if (w.flgSlot >= 0) { c.get(S_FLGS + w.flgSlot); c.b2(W.if_, T.void); }
              c.get(0); cycEmit(); c.i32c(remLat); c.i32c(w.dst); c.get(S_VALS + w.valSlot); c.call(FN.sched_wb);
              if (w.flgSlot >= 0) c.b(W.end);
            }
          }
          if (sp.brIssuePkt >= 0 && sp.brIssuePkt <= pi) {
            const brIssueT = sp.sched[sp.brIssuePkt].t;
            const emitBrIssueCyc = brIssueT === 0
              ? () => c.get(P_CYC)
              : () => { c.get(P_CYC); c.i64c(BigInt(brIssueT)); c.b(W.i64_add); };
            if (sp.brKind === "cond_imm") {
              c.get(S_BRT);
              c.b2(W.if_, T.void);
                c.get(0); emitBrIssueCyc(); c.i32c(sp.brImm | 0); c.call(FN.sched_br);
              c.b(W.end);
            } else if (sp.brKind === "reg") {
              c.get(0); emitBrIssueCyc(); c.get(S_BRT); c.call(FN.sched_br);
            } else if (sp.brKind === "imm") {
              c.get(0); emitBrIssueCyc(); c.i32c(sp.brImm | 0); c.call(FN.sched_br);
            }
          }
          c.get(0); c.get(P_CYC); c.i64c(BigInt(curT + 1)); c.b(W.i64_add); c.st64(O.CYCLE);
          c.get(0); c.get(P_ACT); c.i64c(BigInt(curT + 1)); c.b(W.i64_add); c.st64(O.ACTIVE);
          c.get(0); c.get(P_PKT); c.i64c(BigInt(pi + 1)); c.b(W.i64_add); c.st64(O.PKTS);
          c.get(0); c.i32c(curPkt.next_pc | 0); c.st32(O.PC);
          if (curPkt.span > 1) {
            c.get(0); c.i32c(curPkt.span - 1); c.st32(O.NOP_REM);
          }
          c.i32c(-1); c.b(W.return_);
        c.b(W.end);
      }
    }

    for (let ct = prevT; ct <= sp.totalCyc; ct++) flushAt(ct);

    let anyRemain = false;
    for (const [landT, list] of [...commitsAt.entries()].sort((a, b) => a[0] - b[0])) {
      const remLat = landT - sp.totalCyc;
      for (const w of list) {
        anyRemain = true;
        if (w.flgSlot >= 0) { c.get(S_FLGS + w.flgSlot); c.b2(W.if_, T.void); }
        c.get(0); c.get(P_CYC); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_add);
        c.i32c(remLat); c.i32c(w.dst); c.get(S_VALS + w.valSlot); c.call(FN.sched_wb);
        if (w.flgSlot >= 0) c.b(W.end);
      }
    }

    c.get(P_CYC); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_add); c.set(P_CYC);
    c.get(P_ACT); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_add); c.set(P_ACT);
    c.get(P_PKT); c.i64c(BigInt(sp.nPkts)); c.b(W.i64_add); c.set(P_PKT);
    if (anyRemain) { c.get(0); c.ld16u(O.WB_MASK); c.set(P_FLAGS); }

    if (sp.hasStore) {
      c.get(0); c.ld32(O.AOT_RUN); c.b(W.i32_eqz);
      c.b2(W.if_, T.void);
        if (sp.brKind === "reg") { c.get(0); c.get(S_BRT); c.st32(O.PC); }
        else if (sp.brKind === "cond_imm") {
          c.get(0); c.i32c(sp.brImm | 0); c.i32c(sp.sbPkts[sp.nPkts - 1].next_pc | 0); c.get(S_BRT); c.b(W.select); c.st32(O.PC);
        } else {
          c.get(0); c.i32c((sp.brKind === "imm" ? sp.brImm : sp.sbPkts[sp.nPkts - 1].next_pc) | 0); c.st32(O.PC);
        }
        emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
      c.b(W.end);
    }

    function emitSbTailConst(targetPc) {
      const disp = pcToDispatch.get(targetPc);
      if (disp !== undefined) {
        incCnt(c, 1);
        c.get(0); c.get(1); c.i32c(disp.lid); c.get(P_CYC); c.get(P_ACT); c.get(P_PKT); c.get(P_FLAGS);
        c.rcall(disp.fnIdx);
      } else {
        incCnt(c, 5);
        c.get(0); c.i32c(targetPc | 0); c.st32(O.PC);
        emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
      }
    }

    function emitPureSelfLoopSkip() {
      if (!pureSelfEdge || anyRemain) return;
      c.get(P_FLAGS); c.b(W.i32_eqz);
      c.get(S_MMIO); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(0); c.ld8u(O.STOP_BP); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(P_CYC); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_add); c.get(1); c.b(W.i64_lt_u); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.get(1); c.get(P_CYC); c.b(W.i64_sub); c.i64c(1n); c.b(W.i64_sub);
        c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_div_u); c.tee(S_TMP64);
        c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_mul);
        c.get(P_CYC); c.b(W.i64_add); c.set(P_CYC);
        c.get(S_TMP64); c.i64c(BigInt(sp.totalCyc)); c.b(W.i64_mul);
        c.get(P_ACT); c.b(W.i64_add); c.set(P_ACT);
        c.get(S_TMP64); c.i64c(BigInt(sp.nPkts)); c.b(W.i64_mul);
        c.get(P_PKT); c.b(W.i64_add); c.set(P_PKT);
      c.b(W.end);
    }

    if (sp.brKind === "reg") {
      c.get(S_BRT); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(S_TA);
      c.i32c(L2_SIZE); c.b(W.i32_lt_u); c.get(S_TA); c.i32c(1); c.b(W.i32_and); c.b(W.i32_eqz); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.get(S_TA); c.i32c(1); c.b(W.i32_shl); c.ld32(pcToChunkPtr); c.tee(S_ENT);
        c.i32c(0); c.b(W.i32_ge_s);
        c.b2(W.if_, T.void);
          incCnt(c, 1);
          c.get(0); c.get(1); c.get(S_ENT); c.i32c(255); c.b(W.i32_and);
          c.get(P_CYC); c.get(P_ACT); c.get(P_PKT); c.get(P_FLAGS);
          c.get(S_ENT); c.i32c(8); c.b(W.i32_shr_u);
          c.b(W.return_call_indirect); c.uleb(22); c.b(0);
        c.b(W.end);
      c.b(W.end);
      incCnt(c, 5);
      c.get(0); c.get(S_BRT); c.st32(O.PC);
      emitSyncOutParams(c); c.i32c(-1);
    } else if (sp.brKind === "cond_imm") {
      const fallPc = sp.sbPkts[sp.nPkts - 1].next_pc;
      c.get(S_BRT);
      c.b2(W.if_, T.void);
        if (pureSelfEdge === "cond_taken") emitPureSelfLoopSkip();
        emitSbTailConst(sp.brImm);
      c.b(W.else_);
        if (pureSelfEdge === "cond_fall") emitPureSelfLoopSkip();
        emitSbTailConst(fallPc);
      c.b(W.end);
      c.b(W.unreachable);
    } else {
      const nextPc = sp.brKind === "imm" ? sp.brImm : sp.sbPkts[sp.nPkts - 1].next_pc;
      if (pureSelfEdge === "imm") emitPureSelfLoopSkip();
      emitSbTailConst(nextPc);
    }

    bodies.push(encodeFuncBody(
      sp.hasFp ? [[1, T.i64], [nI32Locals, T.i32], [3, T.f64]] : [[1, T.i64], [nI32Locals, T.i32]],
      c
    ));
  }

  // ---- Step 4: Emit 16-Packet General Micro-Chunks with Inline L2 Fast-Path! ----
  const L_CYC = 3, L_ACT = 4, L_PKT = 5, L_TMP64 = 7;
  const L_TA = 8, L_TB = 9, L_ADDR = 10, L_WBM = 11, L_BRC = 12, L_IRQD = 13, L_ENT = 14;
  const L_VALS = 15, L_FLGS = 23;

  function emitPackFlagsG(c) {
    c.get(L_WBM);
    c.get(L_BRC); c.i32c(16); c.b(W.i32_shl); c.b(W.i32_or);
    c.get(L_IRQD); c.i32c(24); c.b(W.i32_shl); c.b(W.i32_or);
  }

  for (let gcid = 0; gcid < numGen; gcid++) {
    const start = gcid * GEN_CHUNK_SZ;
    const end = Math.min(start + GEN_CHUNK_SZ, pktCount);
    const cnt = end - start;
    const myTableIdx = numSbs + gcid;
    const c = new ByteBuf(1536);

    c.get(6); c.i32c(0xffff); c.b(W.i32_and); c.set(L_WBM);
    c.get(6); c.i32c(16); c.b(W.i32_shr_u); c.i32c(0xff); c.b(W.i32_and); c.set(L_BRC);
    c.get(6); c.i32c(24); c.b(W.i32_shr_u); c.set(L_IRQD);

    function emitGenTailConst(targetPc, depthToTop) {
      const disp = pcToDispatch.get(targetPc);
      if (disp !== undefined && disp.tableIdx === myTableIdx) {
        c.i32c(disp.lid); c.set(2); c.b2(W.br, depthToTop);
      } else if (disp !== undefined) {
        incCnt(c, 1);
        c.get(0); c.get(1); c.i32c(disp.lid); c.get(L_CYC); c.get(L_ACT); c.get(L_PKT); emitPackFlagsG(c);
        c.rcall(disp.fnIdx);
      } else {
        incCnt(c, 5);
        c.get(0); c.i32c(targetPc | 0); c.st32(O.PC);
        emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
      }
    }
    function emitGenTailDyn(depthToTop) {
      c.get(0); c.ld32(O.PC); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(L_TA);
      c.i32c(L2_SIZE); c.b(W.i32_lt_u); c.get(L_TA); c.i32c(1); c.b(W.i32_and); c.b(W.i32_eqz); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.get(L_TA); c.i32c(1); c.b(W.i32_shl); c.ld32(pcToChunkPtr); c.tee(L_ENT);
        c.i32c(0); c.b(W.i32_ge_s);
        c.b2(W.if_, T.void);
          c.get(L_ENT); c.i32c(8); c.b(W.i32_shr_u); c.i32c(myTableIdx); c.b(W.i32_eq);
          c.b2(W.if_, T.void);
            c.get(L_ENT); c.i32c(255); c.b(W.i32_and); c.set(2); c.b2(W.br, depthToTop + 3);
          c.b(W.else_);
            incCnt(c, 1);
            c.get(0); c.get(1); c.get(L_ENT); c.i32c(255); c.b(W.i32_and);
            c.get(L_CYC); c.get(L_ACT); c.get(L_PKT); emitPackFlagsG(c);
            c.get(L_ENT); c.i32c(8); c.b(W.i32_shr_u);
            c.b(W.return_call_indirect); c.uleb(22); c.b(0);
          c.b(W.end);
        c.b(W.end);
      c.b(W.end);
      incCnt(c, 5);
      emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
    }

    c.b2(W.loop, T.void);
      c.b2(W.block, T.void);
      for (let k = 0; k < cnt; k++) c.b2(W.block, T.void);
      c.get(2);
      c.b(W.br_table); c.uleb(cnt);
      for (let k = 0; k < cnt; k++) c.uleb(k);
      c.uleb(cnt);

      for (let k = 0; k < cnt; k++) {
        c.b(W.end);
        const depthToTop = cnt - k;
        const pkt = pkts[start + k];

        incCnt(c, 4);
        c.get(L_CYC); c.get(1); c.b(W.i64_ge_u);
        c.b2(W.if_, T.void); c.get(0); c.i32c(pkt.pc | 0); c.st32(O.PC); emitSyncOutParams(c); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);

        c.get(L_WBM);
        c.b2(W.if_, T.void);
          c.get(L_WBM); c.i32c(1); c.get(L_CYC); c.b(W.i32_wrap_i64); c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl); c.b(W.i32_and);
          c.b2(W.if_, T.void); c.get(0); c.get(L_CYC); c.call(FN.commit_wb); c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM); c.b(W.end);
        c.b(W.end);

        c.get(L_BRC);
        c.b2(W.if_, T.void);
          c.get(0); c.get(L_CYC); c.call(FN.apply_br);
          c.b2(W.if_, T.void);
            c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            emitGenTailDyn(depthToTop + 2);
          c.b(W.end);
        c.b(W.end);

        c.get(L_IRQD);
        c.b2(W.if_, T.void);
          c.get(L_BRC); c.b(W.i32_eqz); c.get(0); c.ld32(O.CTRL + 4); c.i32c(1); c.b(W.i32_and); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            c.get(0); c.ld32(O.CTRL + 5 * 4); c.get(0); c.ld32(O.CTRL + 4 * 4); c.b(W.i32_and); c.i32c(0xfff0); c.b(W.i32_and); c.tee(L_TA);
            c.b2(W.if_, T.void);
              c.get(0); c.i32c(pkt.pc | 0); c.st32(O.PC); emitSyncOutParams(c);
              c.get(0); c.get(L_TA); c.b(W.i32_ctz); c.call(IMP.rt_accept_irq); c.i32c(-2); c.b(W.return_);
            c.b(W.else_); c.i32c(0); c.set(L_IRQD); c.b(W.end);
          c.b(W.end);
        c.b(W.end);

        if (pkt.pc === watchPcConst) {
          c.get(0); c.ld8u(O.WATCH_HIT); c.b(W.i32_eqz);
          c.b2(W.if_, T.void); c.get(0); c.i32c(1); c.st8(O.WATCH_HIT); c.get(0); c.get(L_CYC); c.st64(O.WATCH_CYC); c.b(W.end);
        }

        const e1 = [];
        let hasCold = false, hasStore = false;
        function flushE1() {
          for (const e of e1) {
            if (e.isPred) { c.get(L_FLGS + e.slot); c.b2(W.if_, T.void); }
            c.get(0); c.get(L_CYC); c.i32c(1); c.i32c(e.dst); c.get(L_VALS + e.slot); c.call(FN.sched_wb);
            if (e.isPred) c.b(W.end);
          }
          if (e1.length > 0) { c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM); }
          e1.length = 0;
        }
        const gCycEmit = () => c.get(L_CYC);
        const gFaultSync = () => emitSyncOutParams(c);

        for (const op of pkt.ops) {
          if (op.op === K.NOP || op.op === K.END) continue;
          if (op.op === K.COLD32 || op.op === K.COLD16) {
            flushE1(); hasCold = true;
            const pred = emitPredOpen(c, op, getMemReg);
            c.get(0); c.get(L_CYC); c.st64(O.CYCLE); c.get(0); c.i32c(pkt.pc | 0); c.st32(O.PC);
            c.get(0); c.i32c(op.imm | 0); c.call(op.op === K.COLD32 ? IMP.rt_exec_cold32 : IMP.rt_exec_cold16);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM); c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            c.get(0); c.ld64(O.RUN_LIMIT); c.set(1);
            c.get(0); c.ld32(O.CTRL + 5 * 4); c.get(0); c.ld32(O.CTRL + 4 * 4); c.b(W.i32_and);
            c.i32c(0xfff0); c.b(W.i32_and); c.i32c(0); c.b(W.i32_ne);
            c.get(0); c.ld32(O.CTRL + 4); c.i32c(1); c.b(W.i32_and);
            c.get(0); c.ld16u(O.WB_SLOW_MASK); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_or);
            c.b(W.i32_and);
            c.set(L_IRQD);
            c.get(0); c.ld8u(O.STATUS);
            c.b2(W.if_, T.void); emitSyncOutParams(c); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);
            if (pred) c.b(W.end);
          } else if (op.op === K.CMPEQSP || op.op === K.CMPGTSP || op.op === K.CMPLTSP) {
            const slot = e1.length;
            c.i32c(0); c.set(L_FLGS + slot);
            const pred = emitPredOpen(c, op, getMemReg);
            getMemReg(c, op.src1); c.set(L_TA); getMemReg(c, op.src2); c.set(L_TB);
            emitIsNormalOrZeroSp(c, L_TA, L_ADDR); emitIsNormalOrZeroSp(c, L_TB, L_ADDR); c.b(W.i32_and);
            c.b2(W.if_, T.void);
              c.get(L_TA); c.b(W.f32_reinterpret_i32); c.get(L_TB); c.b(W.f32_reinterpret_i32);
              c.b(op.op === K.CMPEQSP ? W.f32_eq : (op.op === K.CMPGTSP ? W.f32_gt : W.f32_lt));
              c.set(L_VALS + slot); c.i32c(1); c.set(L_FLGS + slot);
            c.b(W.else_);
              c.get(0); c.get(L_CYC); c.st64(O.CYCLE);
              c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
              c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            c.b(W.end);
            if (pred) c.b(W.end);
            e1.push({ dst: op.dst, slot, isPred: true });
          } else if (isAluOp(op.op)) {
            const slot = e1.length, isPred = op.pred_reg !== 0xff;
            if (isPred) { c.i32c(0); c.set(L_FLGS + slot); }
            const pred = emitPredOpen(c, op, getMemReg);
            emitAluExpr(c, op, getMemReg, L_TA, L_TB); c.set(L_VALS + slot);
            if (isPred) { c.i32c(1); c.set(L_FLGS + slot); }
            if (pred) c.b(W.end);
            e1.push({ dst: op.dst, slot, isPred });
          } else if (op.op === K.MVD) {
            const pred = emitPredOpen(c, op, getMemReg);
            c.get(0); c.get(L_CYC); c.i32c(4); c.i32c(op.dst); getMemReg(c, op.src2); c.call(FN.sched_wb);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            if (pred) c.b(W.end);
          } else if (op.op === K.SPINT) {
            const pred = emitPredOpen(c, op, getMemReg);
            getMemReg(c, op.src2); c.set(L_TB);
            emitSpintFastOk(c, L_TB, L_TA, L_ADDR, () => c.i32c(op.aux));
            c.b2(W.if_, T.void);
              c.get(0); c.get(L_CYC); c.i32c(4); c.i32c(op.dst); c.get(L_TA); c.call(FN.sched_wb);
            c.b(W.else_);
              c.get(0); c.get(L_CYC); c.st64(O.CYCLE);
              c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
            c.b(W.end);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            if (pred) c.b(W.end);
          } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
            const amode = op.aux & 3, isPred = op.pred_reg !== 0xff;
            let bslot = -1;
            if (amode !== 0) { bslot = e1.length; if (isPred) { c.i32c(0); c.set(L_FLGS + bslot); } }
            const pred = emitPredOpen(c, op, getMemReg);
            getMemReg(c, op.src2); c.set(L_TA); c.get(L_TA); c.i32c(op.imm | 0); c.b(W.i32_add); c.set(L_TB);
            if (amode !== 0) { c.get(L_TB); c.set(L_VALS + bslot); if (isPred) { c.i32c(1); c.set(L_FLGS + bslot); } }
            c.get(amode === 2 ? L_TA : L_TB); c.set(L_ADDR);
            if (op.op <= K.LDDW_IMM) {
              if (op.op === K.LDDW_IMM) {
                emitFastL2Read(c, op, L_ADDR, L_TA, gCycEmit); c.set(L_TMP64);
                c.get(0); c.get(L_CYC); c.i32c(5); c.i32c(op.dst); c.get(L_TMP64); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
                c.get(0); c.get(L_CYC); c.i32c(5); c.i32c(op.dst + 1); c.get(L_TMP64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
              } else {
                c.get(0); c.get(L_CYC); c.i32c(5); c.i32c(op.dst);
                emitFastL2Read(c, op, L_ADDR, L_TA, gCycEmit);
                c.call(FN.sched_wb);
              }
              c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            } else {
              hasStore = true;
              emitFastL2Write(c, op, L_ADDR, L_TA, gCycEmit, gFaultSync);
            }
            if (pred) c.b(W.end);
            if (amode !== 0) e1.push({ dst: op.src2, slot: bslot, isPred });
          } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
            const pred = emitPredOpen(c, op, getMemReg);
            c.get(0); c.get(L_CYC); c.i32c(op.op === K.MPY32 ? 4 : 2); c.i32c(op.dst); emitMpyExpr(c, op, getMemReg); c.call(FN.sched_wb);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            if (pred) c.b(W.end);
          } else if (op.op >= K.ADDSP && op.op <= K.INTDP) {
            const pred = emitPredOpen(c, op, getMemReg);
            if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP) { c.get(0); c.get(L_CYC); c.i32c(op.op); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_sp); }
            else if (op.op === K.MPYSP2DP) { c.get(0); c.get(L_CYC); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_mpysp2dp); }
            else if (op.op === K.SPDP) { c.get(0); c.get(L_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_spdp); }
            else if (op.op === K.DPSP) { c.get(0); c.get(L_CYC); getMemReg(c, op.src2 + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl); getMemReg(c, op.src2); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_dpsp); }
            else if (op.op === K.INTSP) { c.get(0); c.get(L_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_intsp); }
            else { c.get(0); c.get(L_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.call(FN.fp_intdp); }
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
            if (pred) c.b(W.end);
          } else if (op.op === K.B_IMM) {
            const pred = emitPredOpen(c, op, getMemReg);
            c.get(0); c.get(L_CYC); c.i32c(op.imm | 0); c.call(FN.sched_br); c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            if (pred) c.b(W.end);
          } else if (op.op === K.B_REG) {
            const pred = emitPredOpen(c, op, getMemReg);
            c.get(0); c.get(L_CYC); getMemReg(c, op.src2); c.call(FN.sched_br); c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            if (pred) c.b(W.end);
          } else if (op.op === K.CALLP) {
            const slot = e1.length, isPred = op.pred_reg !== 0xff;
            if (isPred) { c.i32c(0); c.set(L_FLGS + slot); }
            const pred = emitPredOpen(c, op, getMemReg);
            c.i32c(op.addr | 0); c.set(L_VALS + slot);
            if (isPred) { c.i32c(1); c.set(L_FLGS + slot); }
            c.get(0); c.get(L_CYC); c.i32c(op.imm | 0); c.call(FN.sched_br); c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            if (pred) c.b(W.end);
            e1.push({ dst: op.dst, slot, isPred });
          }
        }

        if (e1.length > 0) {
          c.get(L_WBM); c.i32c(1); c.get(L_CYC); c.b(W.i32_wrap_i64); c.i32c(1); c.b(W.i32_add); c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl);
          c.b(W.i32_and); c.b(W.i32_eqz);
          c.b2(W.if_, T.void);
            for (const e of e1) {
              if (e.isPred) { c.get(L_FLGS + e.slot); c.b2(W.if_, T.void); }
              c.get(0); c.get(L_VALS + e.slot); c.st32(O.GPR + e.dst * 4);
              if (e.isPred) c.b(W.end);
            }
          c.b(W.else_);
            for (const e of e1) {
              if (e.isPred) { c.get(L_FLGS + e.slot); c.b2(W.if_, T.void); }
              c.get(0); c.get(L_CYC); c.i32c(1); c.i32c(e.dst); c.get(L_VALS + e.slot); c.call(FN.sched_wb);
              if (e.isPred) c.b(W.end);
            }
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM);
          c.b(W.end);
        }

        c.get(L_PKT); c.i64c(1n); c.b(W.i64_add); c.set(L_PKT);

        if (pkt.has_ctrl !== 0) {
          c.get(0); c.i32c(pkt.pc | 0); c.st32(O.PC); emitSyncOutParams(c);
          c.get(0); c.i32c(pkt.has_ctrl); c.i32c(pkt.ctrl_cold_idx | 0); c.i32c(pkt.next_pc | 0); c.i32c(pkt.span);
          c.call(IMP.rt_handle_ctrl); c.tee(L_TA);
          c.b2(W.if_, T.void); c.get(L_TA); c.b(W.return_); c.b(W.end);
          c.i32c(-2); c.b(W.return_);
          continue;
        }

        c.get(L_CYC); c.i64c(1n); c.b(W.i64_add); c.set(L_CYC);
        c.get(L_ACT); c.i64c(1n); c.b(W.i64_add); c.set(L_ACT);

        if (hasCold) {
          c.get(0); c.ld8u(O.DEFERRED); c.get(0); c.ld32(O.CTRL); c.b(W.i32_or);
          c.get(0); c.ld32(O.CTRL + 27 * 4); c.get(0); c.ld32(O.CTRL + 29 * 4); c.b(W.i32_or);
          c.i32c(0x06000600); c.b(W.i32_and); c.b(W.i32_or);
          c.b2(W.if_, T.void);
            c.get(0); c.i32c(pkt.next_pc | 0); c.st32(O.PC);
            if (pkt.span > 1) { c.get(0); c.i32c(pkt.span - 1); c.st32(O.NOP_REM); }
            emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
          c.b(W.end);
        }
        if (hasStore) {
          c.get(0); c.ld32(O.AOT_RUN); c.b(W.i32_eqz);
          c.b2(W.if_, T.void);
            c.get(0); c.i32c(pkt.next_pc | 0); c.st32(O.PC);
            if (pkt.span > 1) { c.get(0); c.i32c(pkt.span - 1); c.st32(O.NOP_REM); }
            emitSyncOutParams(c); c.i32c(-1); c.b(W.return_);
          c.b(W.end);
        }

        if (pkt.span > 1) {
          c.get(L_WBM); c.b(W.i32_eqz); c.get(L_BRC); c.b(W.i32_eqz); c.b(W.i32_and);
          c.get(L_CYC); c.i64c(BigInt(pkt.span - 1)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            c.get(L_CYC); c.i64c(BigInt(pkt.span - 1)); c.b(W.i64_add); c.set(L_CYC);
            c.get(L_ACT); c.i64c(BigInt(pkt.span - 1)); c.b(W.i64_add); c.set(L_ACT);
          c.b(W.else_);
            c.get(0); c.i32c(pkt.next_pc | 0); c.st32(O.PC);
            c.get(0); c.i32c(pkt.span - 1); c.st32(O.NOP_REM);
            emitSyncOutParams(c); c.get(0); c.call(FN.nop_skip); c.tee(L_TA);
            c.i32c(1); c.b(W.i32_and); c.b2(W.if_, T.void); c.get(0); c.ld8u(O.STATUS); c.b(W.return_); c.b(W.end);
            c.get(0); c.ld64(O.CYCLE); c.set(L_CYC); c.get(0); c.ld64(O.ACTIVE); c.set(L_ACT);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM); c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
            c.get(L_TA); c.i32c(2); c.b(W.i32_and);
            c.b2(W.if_, T.void);
              emitGenTailDyn(depthToTop + 2);
            c.b(W.end);
          c.b(W.end);
        }

        // Re-enter folded SB lane whenever L_BRC == 0 && L_IRQD == 0 (even if L_WBM != 0!)
        const nextIsSameChunkGen = (k + 1 < cnt && pkts[start + k + 1].pc === pkt.next_pc);
        const nextSbId = nextIsSameChunkGen ? sbIdAtPkt[start + k + 1] : -1;
        if (nextSbId >= 0) {
          c.get(L_BRC); c.get(L_IRQD); c.b(W.i32_or); c.b(W.i32_eqz);
          c.b2(W.if_, T.void);
            incCnt(c, 1);
            c.get(0); c.get(1); c.i32c(0); c.get(L_CYC); c.get(L_ACT); c.get(L_PKT); c.get(L_WBM);
            c.rcall(SB_FN_BASE + nextSbId);
          c.b(W.end);
        } else if (!nextIsSameChunkGen) {
          const dispNext = pcToDispatch.get(pkt.next_pc);
          if (dispNext === undefined) {
            c.get(L_BRC); c.i32c(0); c.b(W.i32_ne); c.get(L_CYC); c.get(1); c.b(W.i64_lt_u); c.b(W.i32_and);
            c.b2(W.if_, T.void);
              c.get(L_WBM);
              c.b2(W.if_, T.void);
                c.get(L_WBM); c.i32c(1); c.get(L_CYC); c.b(W.i32_wrap_i64); c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl); c.b(W.i32_and);
                c.b2(W.if_, T.void); c.get(0); c.get(L_CYC); c.call(FN.commit_wb); c.get(0); c.ld16u(O.WB_MASK); c.set(L_WBM); c.b(W.end);
              c.b(W.end);
              c.get(0); c.get(L_CYC); c.call(FN.apply_br);
              c.b2(W.if_, T.void);
                c.get(0); c.ld8u(O.BR_CNT); c.set(L_BRC);
                emitGenTailDyn(depthToTop + 2);
              c.b(W.end);
            c.b(W.end);
          }
          emitGenTailConst(pkt.next_pc, depthToTop);
        }
      }
      c.b(W.end);
      emitSyncOutParams(c); c.i32c(-2); c.b(W.return_);
    c.b(W.end);
    c.i32c(-2);
    bodies.push(encodeFuncBody([[1, T.i64], [24, T.i32]], c));
  }

  // ---- Step 5: Universal Zero-Bounce SPLOOPs (even dynlen % ii !== 0!) ----
  let scalarSploops = 0, phasedSploops = 0;

  function emitGenericProlog(c, tpl, S_CYC, S_T, S_ILC, S_PH, S_KIND, S_TA, S_TB, S_ADDR, S_T64, S_BAIL, P_E1V, P_E1F) {
    const ii = tpl.ii, dynlen = tpl.dynlen;
    const prologEnd = Math.ceil(dynlen / ii) * ii; // exact multiple of ii >= dynlen!
    let canProlog = !tpl.hasAnyMask && prologEnd <= 32;
    if (canProlog) {
      for (let cy = 0; cy < dynlen && canProlog; cy++) {
        for (const op of tpl.cycles[cy].ops) {
          if (op.op === K.B_IMM || op.op === K.B_REG || op.op === K.CALLP) { canProlog = false; break; }
        }
      }
    }
    if (!canProlog) return;
    let decKind1 = 0, decKind2 = 0;
    for (let t = 0; t < prologEnd; t++) {
      if ((t % ii) === ii - 1) { decKind1++; if (t >= 3) decKind2++; }
    }
    c.get(S_T); c.b(W.i32_eqz);
    c.get(S_PH); c.b(W.i32_eqz); c.b(W.i32_and);
    if (dynlen <= ii) { c.get(S_KIND); c.i32c(3); c.b(W.i32_ne); c.b(W.i32_and); }
    c.get(0); c.ld16u(O.WB_SLOW_MASK); c.b(W.i32_eqz); c.b(W.i32_and);
    c.get(S_CYC); c.i64c(BigInt(prologEnd)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
    c.get(S_KIND); c.i32c(1); c.b(W.i32_eq); c.get(S_ILC); c.i32c(decKind1); c.b(W.i32_ge_u); c.b(W.i32_and);
    c.get(S_KIND); c.i32c(2); c.b(W.i32_eq); c.get(0); c.ld32(O.PIPE_ILC); c.i32c(decKind2); c.b(W.i32_ge_u); c.b(W.i32_and);
    c.b(W.i32_or);
    if (dynlen > ii) { c.get(S_KIND); c.i32c(3); c.b(W.i32_eq); c.b(W.i32_or); }
    c.b(W.i32_and);
    c.b2(W.if_, T.void);
      c.b2(W.block, T.void);
      for (let t = 0; t < prologEnd; t++) {
        const ph = t % ii;
        let hasColdStep = false;
        c.get(0); c.ld16u(O.WB_MASK);
        c.b2(W.if_, T.void); c.get(0); c.get(S_CYC); c.call(FN.commit_wb); c.b(W.end);
        const e1 = [];
        const flushE1 = () => {
          for (const e of e1) {
            if (e.isPred) { c.get(P_E1F + e.slot); c.b2(W.if_, T.void); }
            c.get(0); c.get(S_CYC); c.i32c(1); c.i32c(e.dst); c.get(P_E1V + e.slot); c.call(FN.sched_wb);
            if (e.isPred) c.b(W.end);
          }
          e1.length = 0;
        };
        for (let st = ph; st <= t && st < dynlen; st += ii) {
          for (const op of tpl.cycles[st].ops) {
            if (op.op === K.NOP || op.op === K.END) continue;
            if (op.op === K.COLD32 || op.op === K.COLD16) {
              hasColdStep = true;
              flushE1();
              const pred = emitPredOpen(c, op, getMemReg);
              c.get(0); c.get(S_CYC); c.st64(O.CYCLE);
              c.get(0); c.i32c(op.imm | 0); c.call(op.op === K.COLD32 ? IMP.rt_exec_cold32 : IMP.rt_exec_cold16);
              c.get(0); c.ld64(O.RUN_LIMIT); c.set(1);
              c.get(0); c.ld8u(O.STATUS); c.get(0); c.ld8u(O.DEFERRED); c.b(W.i32_or);
              c.b2(W.if_, T.void); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              if (pred) c.b(W.end);
            } else if (op.op === K.CMPEQSP || op.op === K.CMPGTSP || op.op === K.CMPLTSP) {
              const slot = e1.length;
              c.i32c(0); c.set(P_E1F + slot);
              const pred = emitPredOpen(c, op, getMemReg);
              getMemReg(c, op.src1); c.set(S_TA); getMemReg(c, op.src2); c.set(S_TB);
              emitIsNormalOrZeroSp(c, S_TA, S_ADDR); emitIsNormalOrZeroSp(c, S_TB, S_ADDR); c.b(W.i32_and);
              c.b2(W.if_, T.void);
                c.get(S_TA); c.b(W.f32_reinterpret_i32); c.get(S_TB); c.b(W.f32_reinterpret_i32);
                c.b(op.op === K.CMPEQSP ? W.f32_eq : (op.op === K.CMPGTSP ? W.f32_gt : W.f32_lt));
                c.set(P_E1V + slot); c.i32c(1); c.set(P_E1F + slot);
              c.b(W.else_);
                c.get(0); c.get(S_CYC); c.st64(O.CYCLE);
                c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
              c.b(W.end);
              if (pred) c.b(W.end);
              e1.push({ dst: op.dst, slot, isPred: true });
            } else if (isAluOp(op.op)) {
              const slot = e1.length, isPred = op.pred_reg !== 0xff;
              if (isPred) { c.i32c(0); c.set(P_E1F + slot); }
              const pred = emitPredOpen(c, op, getMemReg);
              emitAluExpr(c, op, getMemReg, S_TA, S_TB); c.set(P_E1V + slot);
              if (isPred) { c.i32c(1); c.set(P_E1F + slot); }
              if (pred) c.b(W.end);
              e1.push({ dst: op.dst, slot, isPred });
            } else if (op.op === K.MVD) {
              const pred = emitPredOpen(c, op, getMemReg);
              c.get(0); c.get(S_CYC); c.i32c(4); c.i32c(op.dst); getMemReg(c, op.src2); c.call(FN.sched_wb);
              if (pred) c.b(W.end);
            } else if (op.op === K.SPINT) {
              const pred = emitPredOpen(c, op, getMemReg);
              getMemReg(c, op.src2); c.set(S_TB);
              emitSpintFastOk(c, S_TB, S_TA, S_ADDR, () => c.i32c(op.aux));
              c.b2(W.if_, T.void);
                c.get(0); c.get(S_CYC); c.i32c(4); c.i32c(op.dst); c.get(S_TA); c.call(FN.sched_wb);
              c.b(W.else_);
                c.get(0); c.get(S_CYC); c.st64(O.CYCLE);
                c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
              c.b(W.end);
              if (pred) c.b(W.end);
            } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
              const amode = op.aux & 3, isPred = op.pred_reg !== 0xff;
              let bslot = -1;
              if (amode !== 0) { bslot = e1.length; if (isPred) { c.i32c(0); c.set(P_E1F + bslot); } }
              const pred = emitPredOpen(c, op, getMemReg);
              getMemReg(c, op.src2); c.set(S_TA); c.get(S_TA); c.i32c(op.imm | 0); c.b(W.i32_add); c.set(S_TB);
              if (amode !== 0) { c.get(S_TB); c.set(P_E1V + bslot); if (isPred) { c.i32c(1); c.set(P_E1F + bslot); } }
              c.get(amode === 2 ? S_TA : S_TB); c.set(S_ADDR);
              if (op.op <= K.LDDW_IMM) {
                if (op.op === K.LDDW_IMM) {
                  emitFastL2Read(c, op, S_ADDR, S_TA, () => c.get(S_CYC)); c.set(S_T64);
                  c.get(0); c.get(S_CYC); c.i32c(5); c.i32c(op.dst); c.get(S_T64); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
                  c.get(0); c.get(S_CYC); c.i32c(5); c.i32c(op.dst + 1); c.get(S_T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
                } else {
                  c.get(0); c.get(S_CYC); c.i32c(5); c.i32c(op.dst);
                  emitFastL2Read(c, op, S_ADDR, S_TA, () => c.get(S_CYC));
                  c.call(FN.sched_wb);
                }
              } else {
                emitFastL2Write(c, op, S_ADDR, S_TA, () => c.get(S_CYC), () => { c.get(0); c.get(S_CYC); c.st64(O.CYCLE); });
              }
              if (pred) c.b(W.end);
              if (amode !== 0) e1.push({ dst: op.src2, slot: bslot, isPred });
            } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
              const pred = emitPredOpen(c, op, getMemReg);
              c.get(0); c.get(S_CYC); c.i32c(op.op === K.MPY32 ? 4 : 2); c.i32c(op.dst); emitMpyExpr(c, op, getMemReg); c.call(FN.sched_wb);
              if (pred) c.b(W.end);
            } else if (op.op >= K.ADDSP && op.op <= K.INTDP) {
              const pred = emitPredOpen(c, op, getMemReg);
              if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP) { c.get(0); c.get(S_CYC); c.i32c(op.op); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_sp); }
              else if (op.op === K.MPYSP2DP) { c.get(0); c.get(S_CYC); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_mpysp2dp); }
              else if (op.op === K.SPDP) { c.get(0); c.get(S_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_spdp); }
              else if (op.op === K.DPSP) { c.get(0); c.get(S_CYC); getMemReg(c, op.src2 + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl); getMemReg(c, op.src2); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_dpsp); }
              else if (op.op === K.INTSP) { c.get(0); c.get(S_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_intsp); }
              else { c.get(0); c.get(S_CYC); getMemReg(c, op.src2); c.i32c(op.dst); c.call(FN.fp_intdp); }
              if (pred) c.b(W.end);
            }
          }
        }
        if (ph === ii - 1) {
          if (dynlen > ii) {
            c.get(S_KIND); c.i32c(3); c.b(W.i32_eq);
            c.b2(W.if_, T.void);
              c.get(0); c.b2(W.i32_load8_s, 0); c.uleb(O.LP_ACTIVE + 3); c.tee(S_TA);
              c.i32c(0); c.b(W.i32_ge_s);
              c.b2(W.if_, T.void);
                c.get(0); c.get(S_TA); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.GPR);
                c.i32c(0); c.b(W.i32_ne);
                c.get(0); c.ld8u(O.LP_ACTIVE + 4);
                c.b(W.i32_eq);
                c.b2(W.if_, T.void);
                  const fi = Math.floor(t / ii);
                  c.get(0); c.i32c(fi); c.st32(O.LP_FIN);
                  c.get(0); c.i32c(t); c.st32(O.LP_DRAIN_END);
                  c.get(0); c.i32c(t + 1); c.st32(O.LP_FIRST_POST);
                  c.get(0); c.get(0); c.ld32(O.LP_POST_PC); c.st32(O.PC);
                  c.get(0); c.i32c(0); c.st8(O.LP_ACTIVE);
                  c.get(0); c.i32c(0); c.st32(O.LP_TPL);
                  c.i32c(1); c.set(S_BAIL);
                c.b(W.end);
              c.b(W.end);
            c.b(W.else_);
          }
          if (t >= 3 && t < 3 + ii) {
            c.get(S_KIND); c.i32c(2); c.b(W.i32_eq);
            c.b2(W.if_, T.void); c.get(0); c.ld32(O.PIPE_ILC); c.set(S_ILC); c.b(W.end);
          }
          if (t >= 3) {
            c.get(S_ILC); c.i32c(1); c.b(W.i32_sub); c.set(S_ILC);
            c.get(0); c.get(S_ILC); c.st32(O.CTRL + 18 * 4);
            c.get(0); c.get(S_ILC); c.st32(O.PIPE_ILC);
          } else {
            c.get(S_KIND); c.i32c(1); c.b(W.i32_eq);
            c.b2(W.if_, T.void);
              c.get(S_ILC); c.i32c(1); c.b(W.i32_sub); c.set(S_ILC);
              c.get(0); c.get(S_ILC); c.st32(O.CTRL + 18 * 4);
              c.get(0); c.get(S_ILC); c.st32(O.PIPE_ILC);
            c.b(W.end);
          }
          if (dynlen > ii) c.b(W.end);
        }
        if (e1.length > 0) {
          c.get(0); c.ld16u(O.WB_MASK); c.i32c(1); c.get(S_CYC); c.b(W.i32_wrap_i64); c.i32c(1); c.b(W.i32_add); c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl);
          c.b(W.i32_and); c.b(W.i32_eqz);
          c.b2(W.if_, T.void);
            for (const e of e1) {
              if (e.isPred) { c.get(P_E1F + e.slot); c.b2(W.if_, T.void); }
              c.get(0); c.get(P_E1V + e.slot); c.st32(O.GPR + e.dst * 4);
              if (e.isPred) c.b(W.end);
            }
          c.b(W.else_);
            for (const e of e1) {
              if (e.isPred) { c.get(P_E1F + e.slot); c.b2(W.if_, T.void); }
              c.get(0); c.get(S_CYC); c.i32c(1); c.i32c(e.dst); c.get(P_E1V + e.slot); c.call(FN.sched_wb);
              if (e.isPred) c.b(W.end);
            }
          c.b(W.end);
        }
        c.get(S_CYC); c.i64c(1n); c.b(W.i64_add); c.set(S_CYC);
        if ((ph === ii - 1 && dynlen > ii) || hasColdStep) {
          c.get(S_BAIL);
          c.b2(W.if_, T.void);
            c.i32c(t + 1); c.set(S_T);
            c.i32c((ph + 1) % ii); c.set(S_PH);
            c.b2(W.br, 1);
          c.b(W.end);
        }
      }
      c.i32c(prologEnd); c.set(S_T);
      c.i32c(0); c.set(S_PH);
      c.b(W.end);
    c.b(W.end);
  }

  function emitPhasedSploopBody(c, tpl, isSloopW, L) {
    const ii = tpl.ii, dynlen = tpl.dynlen;
    for (let p = 0; p < ii; p++) {
      c.get(L.WBM); c.b2(W.if_, T.void); c.get(0); c.get(L.SCYC); c.call(FN.commit_wb); c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM); c.b(W.end);
      const e1 = [];
      const flushPE1 = () => {
        for (const e of e1) {
          if (e.isPred) { c.get(L.E1F + e.slot); c.b2(W.if_, T.void); }
          c.get(0); c.get(L.SCYC); c.i32c(1); c.i32c(e.dst); c.get(L.E1V + e.slot); c.call(FN.sched_wb);
          if (e.isPred) c.b(W.end);
        }
        if (e1.length > 0) { c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM); }
        e1.length = 0;
      };
      for (const op of tpl.phases[p]) {
        if (op.op === K.NOP || op.op === K.END) continue;
        if (op.op === K.COLD32 || op.op === K.COLD16) {
          flushPE1();
          const pred = emitPredOpen(c, op, getMemReg);
          c.get(0); c.get(L.SCYC); c.st64(O.CYCLE);
          c.get(0); c.i32c(op.imm | 0); c.call(op.op === K.COLD32 ? IMP.rt_exec_cold32 : IMP.rt_exec_cold16);
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          c.get(0); c.ld64(O.RUN_LIMIT); c.set(1);
          c.get(0); c.ld8u(O.STATUS); c.get(0); c.ld8u(O.DEFERRED); c.b(W.i32_or);
          c.b2(W.if_, T.void); c.i32c(1); c.set(L.BAIL); c.b(W.end);
          if (pred) c.b(W.end);
        } else if (op.op === K.CMPEQSP || op.op === K.CMPGTSP || op.op === K.CMPLTSP) {
          const slot = e1.length;
          c.i32c(0); c.set(L.E1F + slot);
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src1); c.set(L.TA); getMemReg(c, op.src2); c.set(L.TB);
          emitIsNormalOrZeroSp(c, L.TA, L.ADDR); emitIsNormalOrZeroSp(c, L.TB, L.ADDR); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            c.get(L.TA); c.b(W.f32_reinterpret_i32); c.get(L.TB); c.b(W.f32_reinterpret_i32);
            c.b(op.op === K.CMPEQSP ? W.f32_eq : (op.op === K.CMPGTSP ? W.f32_gt : W.f32_lt));
            c.set(L.E1V + slot); c.i32c(1); c.set(L.E1F + slot);
          c.b(W.else_);
            c.get(0); c.get(L.SCYC); c.st64(O.CYCLE);
            c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
            c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          c.b(W.end);
          if (pred) c.b(W.end);
          e1.push({ dst: op.dst, slot, isPred: true });
        } else if (isAluOp(op.op)) {
          const slot = e1.length, isPred = op.pred_reg !== 0xff;
          if (isPred) { c.i32c(0); c.set(L.E1F + slot); }
          const pred = emitPredOpen(c, op, getMemReg);
          emitAluExpr(c, op, getMemReg, L.TA, L.TB); c.set(L.E1V + slot);
          if (isPred) { c.i32c(1); c.set(L.E1F + slot); }
          if (pred) c.b(W.end);
          e1.push({ dst: op.dst, slot, isPred });
        } else if (op.op === K.MVD) {
          const pred = emitPredOpen(c, op, getMemReg);
          c.get(0); c.get(L.SCYC); c.i32c(4); c.i32c(op.dst); getMemReg(c, op.src2); c.call(FN.sched_wb);
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          if (pred) c.b(W.end);
        } else if (op.op === K.SPINT) {
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(L.TB);
          emitSpintFastOk(c, L.TB, L.TA, L.ADDR, () => c.i32c(op.aux));
          c.b2(W.if_, T.void);
            c.get(0); c.get(L.SCYC); c.i32c(4); c.i32c(op.dst); c.get(L.TA); c.call(FN.sched_wb);
          c.b(W.else_);
            c.get(0); c.get(L.SCYC); c.st64(O.CYCLE);
            c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
          c.b(W.end);
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          if (pred) c.b(W.end);
        } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
          const amode = op.aux & 3, isPred = op.pred_reg !== 0xff;
          let bslot = -1;
          if (amode !== 0) { bslot = e1.length; if (isPred) { c.i32c(0); c.set(L.E1F + bslot); } }
          const pred = emitPredOpen(c, op, getMemReg);
          getMemReg(c, op.src2); c.set(L.TA); c.get(L.TA); c.i32c(op.imm | 0); c.b(W.i32_add); c.set(L.TB);
          if (amode !== 0) { c.get(L.TB); c.set(L.E1V + bslot); if (isPred) { c.i32c(1); c.set(L.E1F + bslot); } }
          c.get(amode === 2 ? L.TA : L.TB); c.set(L.ADDR);
          if (op.op <= K.LDDW_IMM) {
            if (op.op === K.LDDW_IMM) {
              emitFastL2Read(c, op, L.ADDR, L.TA, () => c.get(L.SCYC)); c.set(L.T64);
              c.get(0); c.get(L.SCYC); c.i32c(5); c.i32c(op.dst); c.get(L.T64); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
              c.get(0); c.get(L.SCYC); c.i32c(5); c.i32c(op.dst + 1); c.get(L.T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.call(FN.sched_wb);
            } else {
              c.get(0); c.get(L.SCYC); c.i32c(5); c.i32c(op.dst);
              emitFastL2Read(c, op, L.ADDR, L.TA, () => c.get(L.SCYC));
              c.call(FN.sched_wb);
            }
            c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          } else {
            emitFastL2Write(c, op, L.ADDR, L.TA, () => c.get(L.SCYC), () => { c.get(0); c.get(L.SCYC); c.st64(O.CYCLE); });
          }
          if (pred) c.b(W.end);
          if (amode !== 0) e1.push({ dst: op.src2, slot: bslot, isPred });
        } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
          const pred = emitPredOpen(c, op, getMemReg);
          c.get(0); c.get(L.SCYC); c.i32c(op.op === K.MPY32 ? 4 : 2); c.i32c(op.dst); emitMpyExpr(c, op, getMemReg); c.call(FN.sched_wb);
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          if (pred) c.b(W.end);
        } else if (op.op >= K.ADDSP && op.op <= K.INTDP) {
          const pred = emitPredOpen(c, op, getMemReg);
          if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP) { c.get(0); c.get(L.SCYC); c.i32c(op.op); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_sp); }
          else if (op.op === K.MPYSP2DP) { c.get(0); c.get(L.SCYC); getMemReg(c, op.src1); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_mpysp2dp); }
          else if (op.op === K.SPDP) { c.get(0); c.get(L.SCYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_spdp); }
          else if (op.op === K.DPSP) { c.get(0); c.get(L.SCYC); getMemReg(c, op.src2 + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl); getMemReg(c, op.src2); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_dpsp); }
          else if (op.op === K.INTSP) { c.get(0); c.get(L.SCYC); getMemReg(c, op.src2); c.i32c(op.dst); c.i32c(op.aux); c.call(FN.fp_intsp); }
          else { c.get(0); c.get(L.SCYC); getMemReg(c, op.src2); c.i32c(op.dst); c.call(FN.fp_intdp); }
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
          if (pred) c.b(W.end);
        }
      }
      // SPLOOPW: evaluate loop predicate BEFORE E1 commit on final phase!
      if (isSloopW && p === ii - 1) {
        c.get(0); c.b2(W.i32_load8_s, 0); c.uleb(O.LP_ACTIVE + 3); c.tee(L.TA);
        c.i32c(0); c.b(W.i32_ge_s);
        c.b2(W.if_, T.void);
          c.get(0); c.get(L.TA); c.i32c(2); c.b(W.i32_shl); c.b(W.i32_add); c.ld32(O.GPR);
          c.i32c(0); c.b(W.i32_ne);
          c.get(0); c.ld8u(O.LP_ACTIVE + 4); // pred_inv (0 or 1)
          c.b(W.i32_eq); // true iff predicate is FALSE (i.e. (val!=0) == pred_inv)!
          c.b2(W.if_, T.void);
            c.get(0); c.get(L.T); c.i32c(ii); c.b(W.i32_div_s); c.st32(O.LP_FIN);
            c.get(0); c.get(L.T); c.st32(O.LP_DRAIN_END);
            c.get(0); c.get(L.T); c.i32c(1); c.b(W.i32_add); c.st32(O.LP_FIRST_POST);
            c.get(0); c.get(0); c.ld32(O.LP_POST_PC); c.st32(O.PC);
            c.get(0); c.i32c(0); c.st8(O.LP_ACTIVE);
            c.get(0); c.i32c(0); c.st32(O.LP_TPL);
            c.i32c(1); c.set(L.BAIL);
          c.b(W.end);
        c.b(W.end);
      }
      if (e1.length > 0) {
        c.get(L.WBM); c.i32c(1); c.get(L.SCYC); c.b(W.i32_wrap_i64); c.i32c(1); c.b(W.i32_add); c.i32c(15); c.b(W.i32_and); c.b(W.i32_shl);
        c.b(W.i32_and); c.b(W.i32_eqz);
        c.b2(W.if_, T.void);
          for (const e of e1) {
            if (e.isPred) { c.get(L.E1F + e.slot); c.b2(W.if_, T.void); }
            c.get(0); c.get(L.E1V + e.slot); c.st32(O.GPR + e.dst * 4);
            if (e.isPred) c.b(W.end);
          }
        c.b(W.else_);
          for (const e of e1) {
            if (e.isPred) { c.get(L.E1F + e.slot); c.b2(W.if_, T.void); }
            c.get(0); c.get(L.SCYC); c.i32c(1); c.i32c(e.dst); c.get(L.E1V + e.slot); c.call(FN.sched_wb);
            if (e.isPred) c.b(W.end);
          }
          c.get(0); c.ld16u(O.WB_MASK); c.set(L.WBM);
        c.b(W.end);
      }
      c.get(L.SCYC); c.i64c(1n); c.b(W.i64_add); c.set(L.SCYC);
      c.get(L.T); c.i32c(1); c.b(W.i32_add); c.set(L.T);
    }
  }

  for (let s = 0; s < sploopCount; s++) {
    const tpl = sploops[s];
    const ii = tpl.ii;
    const dynlen = tpl.dynlen;

    let canScalar = (ii >= 1);
    let maxLat = 1;
    let needFadcrInexMask = 0, needFmcrInexMask = 0;
    for (let p = 0; p < ii && canScalar; p++) {
      for (let i = 0; i < tpl.phases[p].length && canScalar; i++) {
        const op = tpl.phases[p][i];
        if (op.op === K.NOP || op.op === K.END) continue;
        if (op.op === K.COLD32 || op.op === K.COLD16 || op.op === K.B_IMM || op.op === K.B_REG || op.op === K.CALLP) { canScalar = false; break; }
        if (isAluOp(op.op)) { maxLat = Math.max(maxLat, 1); }
        else if (op.op === K.MVD) { maxLat = Math.max(maxLat, 4); }
        else if (op.op === K.SPINT) { maxLat = Math.max(maxLat, 4); needFadcrInexMask |= (0x80 << op.aux); }
        else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) { if (op.op <= K.LDDW_IMM) maxLat = Math.max(maxLat, 5); }
        else if (op.op >= K.MPY32 && op.op <= K.MPYLH) { maxLat = Math.max(maxLat, op.op === K.MPY32 ? 4 : 2); }
        else if (op.op >= K.ADDSP && op.op <= K.INTDP) {
          const isDpDst = (op.op === K.MPYSP2DP || op.op === K.SPDP || op.op === K.INTDP);
          const latHi = (op.op === K.SPDP) ? 2 : (isDpDst ? 5 : 4);
          maxLat = Math.max(maxLat, latHi);
          if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.INTSP || op.op === K.DPSP) needFadcrInexMask |= (0x80 << op.aux);
          else if (op.op === K.MPYSP) needFmcrInexMask |= (0x80 << op.aux);
        } else canScalar = false;
      }
    }
    const unroll = canScalar ? Math.max(1, Math.ceil(maxLat / ii)) : 1;
    const effIi = ii * unroll;
    if (effIi > 16) canScalar = false;
    const effPhases = canScalar ? Array.from({ length: effIi }, (_, ep) => tpl.phases[ep % ii]) : tpl.phases;
    const del = [];
    const opDelIdx = Array.from({ length: effIi }, (_, p) => new Array(effPhases[p].length).fill(-1));
    const opBaseDelIdx = Array.from({ length: effIi }, (_, p) => new Array(effPhases[p].length).fill(-1));
    const touchedRegs = new Set();

    if (canScalar) {
      for (let p = 0; p < effIi && canScalar; p++) {
        for (let i = 0; i < effPhases[p].length && canScalar; i++) {
          const op = effPhases[p][i];
          const isPred = op.pred_reg !== 0xff;
          if (isPred) touchedRegs.add(op.pred_reg);
          if (op.op === K.NOP || op.op === K.END) continue;
          if (isAluOp(op.op)) {
            touchedRegs.add(op.dst); if (op.src1 < 64) touchedRegs.add(op.src1); if (op.src2 < 64) touchedRegs.add(op.src2);
            opDelIdx[p][i] = del.length;
            del.push({ prodPh: p, lat: 1, landPh: (p + 1) % effIi, wraps: p + 1 >= effIi, dst: op.dst, isPred });
          } else if (op.op === K.MVD || op.op === K.SPINT) {
            touchedRegs.add(op.src2); touchedRegs.add(op.dst);
            opDelIdx[p][i] = del.length;
            del.push({ prodPh: p, lat: 4, landPh: (p + 4) % effIi, wraps: p + 4 >= effIi, dst: op.dst, isPred });
          } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
            const amode = op.aux & 3, isStore = op.op >= K.STW_IMM, isDw = op.op === K.LDDW_IMM || op.op === K.STDW_IMM;
            touchedRegs.add(op.src2); touchedRegs.add(op.dst); if (isDw) touchedRegs.add(op.dst + 1);
            if (amode !== 0) {
              opBaseDelIdx[p][i] = del.length;
              del.push({ prodPh: p, lat: 1, landPh: (p + 1) % effIi, wraps: p + 1 >= effIi, dst: op.src2, isPred });
            }
            if (!isStore) {
              opDelIdx[p][i] = del.length;
              del.push({ prodPh: p, lat: 5, landPh: (p + 5) % effIi, wraps: p + 5 >= effIi, dst: op.dst, isPred });
              if (isDw) del.push({ prodPh: p, lat: 5, landPh: (p + 5) % effIi, wraps: p + 5 >= effIi, dst: op.dst + 1, isPred });
            }
          } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
            const lat = op.op === K.MPY32 ? 4 : 2;
            touchedRegs.add(op.src1); touchedRegs.add(op.src2); touchedRegs.add(op.dst);
            opDelIdx[p][i] = del.length;
            del.push({ prodPh: p, lat, landPh: (p + lat) % effIi, wraps: p + lat >= effIi, dst: op.dst, isPred });
          } else if (op.op >= K.ADDSP && op.op <= K.INTDP) {
            const isDpDst = (op.op === K.MPYSP2DP || op.op === K.SPDP || op.op === K.INTDP);
            const latLo = (op.op === K.SPDP) ? 1 : 4, latHi = (op.op === K.SPDP) ? 2 : 5;
            if (op.src1 < 64) touchedRegs.add(op.src1); if (op.src2 < 64) touchedRegs.add(op.src2);
            touchedRegs.add(op.dst); if (op.op === K.DPSP) touchedRegs.add(op.src2 + 1); if (isDpDst) touchedRegs.add(op.dst + 1);
            opDelIdx[p][i] = del.length;
            del.push({ prodPh: p, lat: latLo, landPh: (p + latLo) % effIi, wraps: p + latLo >= effIi, dst: op.dst, isPred });
            if (isDpDst) del.push({ prodPh: p, lat: latHi, landPh: (p + latHi) % effIi, wraps: p + latHi >= effIi, dst: op.dst + 1, isPred });
          } else canScalar = false;
        }
      }
    }
    if (del.length > 64) canScalar = false;

    if (canScalar) {
      scalarSploops++;
      const regList = Array.from(touchedRegs).sort((a, b) => a - b);
      const regLocalMap = new Map();
      const ndel = del.length;

      const S_CYC = 2, S_START = 3, S_T64 = 4;
      const S_T = 5, S_ILC = 6, S_PH = 7, S_KIND = 8, S_TA = 9, S_TB = 10, S_ADDR = 11, S_RES = 12, S_BAIL = 13, S_INEX_OK = 14;
      const R_BASE = 15;
      regList.forEach((r, i) => regLocalMap.set(r, R_BASE + i));
      const D_BASE = R_BASE + regList.length;
      const DV_BASE = D_BASE + ndel;
      const P_E1V = DV_BASE + ndel;
      const P_E1F = P_E1V + 16;
      const totalI32 = (P_E1F + 16) - 5;
      const S_FDA = 5 + totalI32, S_FDB = S_FDA + 1, S_FD = S_FDA + 2;

      const c = new ByteBuf(4096);
      c.get(0); c.ld64(O.CYCLE); c.tee(S_CYC); c.set(S_START);
      c.get(0); c.ld32(O.LP_T); c.set(S_T);
      c.get(0); c.ld32(O.LP_ILC); c.set(S_ILC);
      c.get(0); c.ld8u(O.LP_PH); c.set(S_PH);
      c.get(0); c.ld8u(O.LP_KIND); c.set(S_KIND);

      emitGenericProlog(c, tpl, S_CYC, S_T, S_ILC, S_PH, S_KIND, S_TA, S_TB, S_ADDR, S_T64, S_BAIL, P_E1V, P_E1F);

      c.get(S_T); c.i32c(dynlen); c.b(W.i32_ge_s);
      c.get(S_PH); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(S_KIND); c.i32c(3); c.b(W.i32_ne); c.b(W.i32_and);
      c.get(S_KIND); c.i32c(1); c.b(W.i32_eq); c.get(S_T); c.i32c(3 + ii); c.b(W.i32_ge_s); c.b(W.i32_or); c.b(W.i32_and);
      c.get(S_CYC); c.i64c(BigInt(effIi)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
      c.get(S_ILC); c.i32c(unroll); c.b(W.i32_ge_u); c.b(W.i32_and);
      c.get(0); c.ld16u(O.WB_SLOW_MASK); c.b(W.i32_eqz); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        function emitScalarIter(useRegs, decIlc) {
          const getR = useRegs
            ? (cc, r) => cc.get(regLocalMap.get(r))
            : (cc, r) => { cc.get(0); cc.ld32(O.GPR + r * 4); };
          const setR = useRegs
            ? (cc, r, valEmit) => { valEmit(); cc.set(regLocalMap.get(r)); }
            : (cc, r, valEmit) => { cc.get(0); valEmit(); cc.st32(O.GPR + r * 4); };
          const hoistedNeedsFlag = useRegs ? ((cc) => { cc.get(S_INEX_OK); cc.b(W.i32_eqz); }) : null;

          for (let p = 0; p < effIi; p++) {
            if (!useRegs) {
              c.get(0); c.ld16u(O.WB_MASK);
              c.b2(W.if_, T.void); c.get(0); c.get(S_CYC); c.call(FN.commit_wb); c.b(W.end);
            } else {
              c.get(S_BAIL);
              c.b2(W.if_, T.void);
                c.get(0); c.ld16u(O.WB_MASK);
                c.b2(W.if_, T.void);
                  for (const r of regList) { c.get(0); c.get(regLocalMap.get(r)); c.st32(O.GPR + r * 4); }
                  c.get(0); c.get(S_CYC); c.call(FN.commit_wb);
                  for (const r of regList) { c.get(0); c.ld32(O.GPR + r * 4); c.set(regLocalMap.get(r)); }
                c.b(W.end);
              c.b(W.end);
            }
            for (let di = 0; di < ndel; di++) {
              const d = del[di];
              if (d.landPh !== p) continue;
              c.get(DV_BASE + di);
              c.b2(W.if_, T.void); setR(c, d.dst, () => c.get(D_BASE + di)); c.i32c(0); c.set(DV_BASE + di); c.b(W.end);
            }
            const ops = effPhases[p];
            for (let i = 0; i < ops.length; i++) {
              const op = ops[i];
              if (op.op === K.NOP || op.op === K.END) continue;
              const didx = opDelIdx[p][i], bidx = opBaseDelIdx[p][i];
              const pred = emitPredOpen(c, op, getR);
              if (isAluOp(op.op)) {
                emitAluExpr(c, op, getR, S_TA, S_TB); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
              } else if (op.op === K.MVD) {
                getR(c, op.src2); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
              } else if (op.op === K.SPINT) {
                getR(c, op.src2); c.set(S_TB);
                emitSpintFastOk(c, S_TB, S_RES, S_ADDR, () => c.i32c(op.aux), hoistedNeedsFlag);
                c.b2(W.if_, T.void); c.get(S_RES); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                c.b(W.else_);
                  if (useRegs) {
                    c.get(0); c.get(S_TB); c.st32(O.GPR + op.src2 * 4);
                    if (op.pred_reg !== 0xff) { c.get(0); getR(c, op.pred_reg); c.st32(O.GPR + op.pred_reg * 4); }
                  }
                  c.get(0); c.get(S_CYC); c.st64(O.CYCLE);
                  c.get(0); c.i32c(op.imm | 0); c.call(IMP.rt_exec_cold32);
                  c.i32c(1); c.set(S_BAIL);
                c.b(W.end);
              } else if (op.op >= K.LDW_IMM && op.op <= K.STDW_IMM) {
                const amode = op.aux & 3;
                getR(c, op.src2); c.set(S_TA); c.get(S_TA); c.i32c(op.imm | 0); c.b(W.i32_add); c.set(S_TB);
                if (amode !== 0) { c.get(S_TB); c.set(D_BASE + bidx); c.i32c(1); c.set(DV_BASE + bidx); }
                c.get(amode === 2 ? S_TA : S_TB); c.set(S_ADDR);
                if (op.op <= K.LDDW_IMM) {
                  emitFastL2Read(c, op, S_ADDR, S_TA, () => c.get(S_CYC));
                  if (op.op === K.LDDW_IMM) {
                    c.set(S_T64);
                    c.get(S_T64); c.b(W.i32_wrap_i64); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                    c.get(S_T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.set(D_BASE + didx + 1); c.i32c(1); c.set(DV_BASE + didx + 1);
                  } else { c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx); }
                } else if (op.op === K.STW_IMM) {
                  const wSpan = (watchWHi - watchWLo + 3) >>> 0, wBase = (watchWLo - 3) | 0;
                  const hasW2 = watchW2Hi > watchW2Lo;
                  const w2Span = hasW2 ? ((watchW2Hi - watchW2Lo + 3) >>> 0) : 0;
                  const w2Base = hasW2 ? ((watchW2Lo - 3) | 0) : 0;
                  c.get(S_ADDR); c.i32c(L2_BASE); c.b(W.i32_sub); c.tee(S_TA); c.i32c(L2_SIZE - 4); c.b(W.i32_le_u);
                  c.get(S_TA); emitMaxCodeOff(c); c.b(W.i32_ge_u); c.b(W.i32_and);
                  c.get(S_ADDR); c.i32c(wBase); c.b(W.i32_sub); c.i32c(wSpan | 0); c.b(W.i32_ge_u); c.b(W.i32_and);
                  if (hasW2) {
                    c.get(S_ADDR); c.i32c(w2Base); c.b(W.i32_sub); c.i32c(w2Span | 0); c.b(W.i32_ge_u); c.b(W.i32_and);
                  }
                  c.b2(W.if_, T.void); c.get(S_TA); getR(c, op.dst); c.st32(l2RamPtr, 0);
                  c.b(W.else_); c.get(0); c.get(S_CYC); c.get(S_ADDR); getR(c, op.dst); c.call(FN.l2_wr32); c.b(W.end);
                } else if (op.op === K.STH_IMM) { c.get(0); c.get(S_CYC); c.get(S_ADDR); getR(c, op.dst); c.call(FN.l2_wr16); }
                else if (op.op === K.STB_IMM) { c.get(0); c.get(S_CYC); c.get(S_ADDR); getR(c, op.dst); c.call(FN.l2_wr8); }
                else {
                  c.get(0); c.get(S_CYC); c.get(S_ADDR);
                  getR(c, op.dst + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl);
                  getR(c, op.dst); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.call(FN.l2_wr64);
                }
              } else if (op.op >= K.MPY32 && op.op <= K.MPYLH) {
                emitMpyExpr(c, op, getR); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
              } else if (op.op === K.ADDSP || op.op === K.SUBSP || op.op === K.MPYSP) {
                getR(c, op.src1); c.set(S_TA); getR(c, op.src2); c.set(S_TB);
                emitSpArithFastOk(c, op.op, S_TA, S_TB, S_RES, S_ADDR, S_FDA, S_FDB, S_FD, () => c.i32c(op.aux), hoistedNeedsFlag);
                c.b2(W.if_, T.void); c.get(S_RES); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                c.b(W.else_); c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.i32c(op.op); c.get(S_TA); c.get(S_TB); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              } else if (op.op === K.MPYSP2DP) {
                getR(c, op.src1); c.set(S_TA); getR(c, op.src2); c.set(S_TB);
                emitIsNormalOrZeroSp(c, S_TA, S_RES); emitIsNormalOrZeroSp(c, S_TB, S_RES); c.b(W.i32_and);
                c.b2(W.if_, T.void);
                  c.get(S_TA); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.get(S_TB); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32);
                  c.b(W.f64_mul); c.b(W.i64_reinterpret_f64); c.set(S_T64);
                  c.get(S_T64); c.b(W.i32_wrap_i64); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                  c.get(S_T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.set(D_BASE + didx + 1); c.i32c(1); c.set(DV_BASE + didx + 1);
                c.b(W.else_); c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.i32c(K.MPYSP2DP); c.get(S_TA); c.get(S_TB); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              } else if (op.op === K.SPDP) {
                getR(c, op.src2); c.set(S_TA); emitIsNormalOrZeroSp(c, S_TA, S_RES);
                c.b2(W.if_, T.void);
                  c.get(S_TA); c.b(W.f32_reinterpret_i32); c.b(W.f64_promote_f32); c.b(W.i64_reinterpret_f64); c.set(S_T64);
                  c.get(S_T64); c.b(W.i32_wrap_i64); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                  c.get(S_T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.set(D_BASE + didx + 1); c.i32c(1); c.set(DV_BASE + didx + 1);
                c.b(W.else_); c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.i32c(K.SPDP); c.i32c(0); c.get(S_TA); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              } else if (op.op === K.DPSP) {
                getR(c, op.src2 + 1); c.b(W.i64_extend_i32_u); c.i64c(32n); c.b(W.i64_shl);
                getR(c, op.src2); c.b(W.i64_extend_i32_u); c.b(W.i64_or); c.set(S_T64);
                emitDpspFastOk(c, S_T64, S_RES, S_ADDR, S_FD, () => c.i32c(op.aux), hoistedNeedsFlag);
                c.b2(W.if_, T.void); c.get(S_RES); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                c.b(W.else_); c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.get(S_T64); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_dpsp); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              } else if (op.op === K.INTSP) {
                getR(c, op.src2); c.set(S_TB);
                emitIntspFastOk(c, S_TB, S_RES, S_FD, () => c.i32c(op.aux), hoistedNeedsFlag);
                c.b2(W.if_, T.void); c.get(S_RES); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                c.b(W.else_); c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.i32c(K.INTSP); c.i32c(0); c.get(S_TB); c.i32c(op.dst); c.i32c(op.aux); c.call(IMP.rt_fp_slow_sp); c.i32c(1); c.set(S_BAIL); c.b(W.end);
              } else if (op.op === K.INTDP) {
                getR(c, op.src2); c.b(W.f64_convert_i32_s); c.b(W.i64_reinterpret_f64); c.set(S_T64);
                c.get(S_T64); c.b(W.i32_wrap_i64); c.set(D_BASE + didx); c.i32c(1); c.set(DV_BASE + didx);
                c.get(S_T64); c.i64c(32n); c.b(W.i64_shr_u); c.b(W.i32_wrap_i64); c.set(D_BASE + didx + 1); c.i32c(1); c.set(DV_BASE + didx + 1);
              }
              if (pred) c.b(W.end);
            }
            c.get(S_CYC); c.i64c(1n); c.b(W.i64_add); c.set(S_CYC);
            c.get(S_T); c.i32c(1); c.b(W.i32_add); c.set(S_T);
          }
          if (decIlc) { c.get(S_ILC); c.i32c(unroll); c.b(W.i32_sub); c.set(S_ILC); }
        }

        c.get(S_ILC); c.i32c(unroll); c.b(W.i32_ge_u);
        c.get(0); c.ld16u(O.WB_MASK); c.i32c(0); c.b(W.i32_ne); c.b(W.i32_and);
        c.b2(W.if_, T.void); emitScalarIter(false, true); c.b(W.end);

        c.get(0); c.ld16u(O.WB_MASK); c.b(W.i32_eqz);
        c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
        c.get(S_CYC); c.i64c(BigInt(effIi)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
        c.get(S_ILC); c.i32c(unroll); c.b(W.i32_ge_u); c.b(W.i32_and);
        c.b2(W.if_, T.void);
          if (needFadcrInexMask || needFmcrInexMask) {
            if (needFadcrInexMask) {
              c.get(0); c.ld32(O.CTRL + 27 * 4); c.i32c(needFadcrInexMask | 0); c.b(W.i32_and);
              c.i32c(needFadcrInexMask | 0); c.b(W.i32_eq);
            }
            if (needFmcrInexMask) {
              c.get(0); c.ld32(O.CTRL + 29 * 4); c.i32c(needFmcrInexMask | 0); c.b(W.i32_and);
              c.i32c(needFmcrInexMask | 0); c.b(W.i32_eq);
              if (needFadcrInexMask) c.b(W.i32_and);
            }
            c.set(S_INEX_OK);
          }
          for (const r of regList) { c.get(0); c.ld32(O.GPR + r * 4); c.set(regLocalMap.get(r)); }
          c.b2(W.loop, T.void);
            incCnt(c, 7);
            emitScalarIter(true, true);
            c.get(S_BAIL); c.b(W.i32_eqz);
            c.get(S_CYC); c.i64c(BigInt(effIi)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
            c.get(S_ILC); c.i32c(unroll); c.b(W.i32_ge_u); c.b(W.i32_and);
            c.b2(W.br_if, 0);
          c.b(W.end);
          for (const r of regList) { c.get(0); c.get(regLocalMap.get(r)); c.st32(O.GPR + r * 4); }
        c.b(W.end);

        if (unroll === 1) {
          c.get(S_ILC); c.b(W.i32_eqz);
          c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
          c.get(S_CYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            emitScalarIter(false, false);
            c.get(0); c.get(S_T); c.i32c(ii); c.b(W.i32_sub); c.set(S_TA);
            c.get(S_TA); c.i32c(ii); c.b(W.i32_div_s); c.st32(O.LP_FIN);
            c.get(0); c.get(S_TA); c.i32c(dynlen - 1); c.b(W.i32_add); c.st32(O.LP_DRAIN_END);
            c.get(0); c.get(S_T); c.i32c(tpl.fetchDelay); c.b(W.i32_add); c.st32(O.LP_FIRST_POST);
          c.b(W.end);
        }

        for (let di = 0; di < ndel; di++) {
          const d = del[di];
          if (!d.wraps) continue;
          c.get(DV_BASE + di);
          c.b2(W.if_, T.void); c.get(0); c.get(S_CYC); c.i32c(d.landPh); c.i32c(d.dst); c.get(D_BASE + di); c.call(FN.sched_wb); c.b(W.end);
        }
      c.b(W.end);

      // 1x phased tail for unrolled scalar SPLOOPs: handles short ILC < unroll,
      // unroll remainders, and the final ILC == 0 iteration without bouncing to Rust.
      if (unroll > 1) {
        const tailL = {
          SCYC: S_CYC, T: S_T, T64: S_T64, TA: S_TA, TB: S_TB, ADDR: S_ADDR,
          WBM: S_RES, BAIL: S_BAIL, E1V: P_E1V, E1F: P_E1F,
        };
        c.get(0); c.ld16u(O.WB_MASK); c.set(S_RES);
        c.get(S_T); c.i32c(dynlen); c.b(W.i32_ge_s);
        c.get(S_PH); c.b(W.i32_eqz); c.b(W.i32_and);
        c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
        c.get(S_KIND); c.i32c(3); c.b(W.i32_ne); c.b(W.i32_and);
        c.get(S_KIND); c.i32c(1); c.b(W.i32_eq); c.get(S_T); c.i32c(3 + ii); c.b(W.i32_ge_s); c.b(W.i32_or); c.b(W.i32_and);
        c.get(S_CYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
        c.b2(W.if_, T.void);
          c.get(S_ILC); c.i32c(0); c.b(W.i32_gt_u);
          c.b2(W.if_, T.void);
            c.b2(W.loop, T.void);
              emitPhasedSploopBody(c, tpl, false, tailL);
              c.get(S_ILC); c.i32c(1); c.b(W.i32_sub); c.tee(S_ILC); c.i32c(0); c.b(W.i32_gt_u);
              c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
              c.get(S_CYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
              c.b2(W.br_if, 0);
            c.b(W.end);
          c.b(W.end);

          c.get(S_ILC); c.b(W.i32_eqz);
          c.get(S_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
          c.get(S_CYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
          c.b2(W.if_, T.void);
            emitPhasedSploopBody(c, tpl, false, tailL);
            c.get(0); c.get(S_T); c.i32c(ii); c.b(W.i32_sub); c.set(S_TA);
            c.get(S_TA); c.i32c(ii); c.b(W.i32_div_s); c.st32(O.LP_FIN);
            c.get(0); c.get(S_TA); c.i32c(dynlen - 1); c.b(W.i32_add); c.st32(O.LP_DRAIN_END);
            c.get(0); c.get(S_T); c.i32c(tpl.fetchDelay); c.b(W.i32_add); c.st32(O.LP_FIRST_POST);
          c.b(W.end);
        c.b(W.end);
      }

      c.get(S_CYC); c.get(S_START); c.b(W.i64_ne);
      c.b2(W.if_, T.void);
        c.get(0); c.get(0); c.ld64(O.ACTIVE); c.get(S_CYC); c.get(S_START); c.b(W.i64_sub); c.b(W.i64_add); c.st64(O.ACTIVE);
        c.get(0); c.get(S_CYC); c.st64(O.CYCLE); c.get(0); c.get(S_T); c.st32(O.LP_T);
        c.get(0); c.get(S_ILC); c.st32(O.LP_ILC); c.get(0); c.get(S_ILC); c.st32(O.CTRL + 18 * 4);
        c.get(0); c.get(S_ILC); c.st32(O.PIPE_ILC); c.get(0); c.get(S_PH); c.st8(O.LP_PH);
      c.b(W.end);
      c.i32c(-1);
      bodies.push(encodeFuncBody([[3, T.i64], [totalI32, T.i32], [3, T.f64]], c));
    } else {
      let purePhased = true;
      for (let p = 0; p < ii && purePhased; p++) {
        for (const op of tpl.phases[p]) {
          if (op.op === K.B_IMM || op.op === K.B_REG || op.op === K.CALLP) { purePhased = false; break; }
        }
      }
      if (!purePhased) { const c = new ByteBuf(16); c.i32c(-1); bodies.push(encodeFuncBody([], c)); continue; }
      phasedSploops++;
      const P_SCYC = 2, P_START = 3, P_T64 = 4;
      const P_T = 5, P_ILC = 6, P_PH = 7, P_KIND = 8, P_TA = 9, P_TB = 10, P_ADDR = 11, P_WBM = 12, P_BAIL = 13;
      const P_E1V = 14, P_E1F = 30;
      const phasedL = {
        SCYC: P_SCYC, T: P_T, T64: P_T64, TA: P_TA, TB: P_TB, ADDR: P_ADDR,
        WBM: P_WBM, BAIL: P_BAIL, E1V: P_E1V, E1F: P_E1F,
      };
      const c = new ByteBuf(2048);
      c.get(0); c.ld64(O.CYCLE); c.tee(P_SCYC); c.set(P_START);
      c.get(0); c.ld32(O.LP_T); c.set(P_T); c.get(0); c.ld32(O.LP_ILC); c.set(P_ILC);
      c.get(0); c.ld8u(O.LP_PH); c.set(P_PH); c.get(0); c.ld8u(O.LP_KIND); c.set(P_KIND);

      emitGenericProlog(c, tpl, P_SCYC, P_T, P_ILC, P_PH, P_KIND, P_TA, P_TB, P_ADDR, P_T64, P_BAIL, P_E1V, P_E1F);

      c.get(0); c.ld16u(O.WB_MASK); c.set(P_WBM);
      c.get(P_T); c.i32c(dynlen); c.b(W.i32_ge_s);
      c.get(P_PH); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(P_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(P_KIND); c.i32c(3); c.b(W.i32_ne); c.b(W.i32_and);
      c.get(P_KIND); c.i32c(1); c.b(W.i32_eq); c.get(P_T); c.i32c(3 + ii); c.b(W.i32_ge_s); c.b(W.i32_or); c.b(W.i32_and);
      c.get(P_SCYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.get(P_ILC); c.i32c(0); c.b(W.i32_gt_u);
        c.b2(W.if_, T.void);
          c.b2(W.loop, T.void);
            emitPhasedSploopBody(c, tpl, false, phasedL);
            c.get(P_ILC); c.i32c(1); c.b(W.i32_sub); c.tee(P_ILC); c.i32c(0); c.b(W.i32_gt_u);
            c.get(P_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
            c.get(P_SCYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
            c.b2(W.br_if, 0);
          c.b(W.end);
        c.b(W.end);

        c.get(P_ILC); c.b(W.i32_eqz);
        c.get(P_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
        c.get(P_SCYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
        c.b2(W.if_, T.void);
          emitPhasedSploopBody(c, tpl, false, phasedL);
          c.get(0); c.get(P_T); c.i32c(ii); c.b(W.i32_sub); c.set(P_TA);
          c.get(P_TA); c.i32c(ii); c.b(W.i32_div_s); c.st32(O.LP_FIN);
          c.get(0); c.get(P_TA); c.i32c(dynlen - 1); c.b(W.i32_add); c.st32(O.LP_DRAIN_END);
          c.get(0); c.get(P_T); c.i32c(tpl.fetchDelay); c.b(W.i32_add); c.st32(O.LP_FIRST_POST);
        c.b(W.end);
      c.b(W.end);

      // SPLOOPW (kind == 3) steady-state loop!
      c.get(P_KIND); c.i32c(3); c.b(W.i32_eq);
      c.get(P_T); c.i32c(dynlen); c.b(W.i32_ge_s); c.b(W.i32_and);
      c.get(P_PH); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(P_BAIL); c.b(W.i32_eqz); c.b(W.i32_and);
      c.get(P_SCYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
      c.b2(W.if_, T.void);
        c.b2(W.loop, T.void);
          emitPhasedSploopBody(c, tpl, true, phasedL);
          c.get(P_BAIL); c.b(W.i32_eqz);
          c.get(P_SCYC); c.i64c(BigInt(ii)); c.b(W.i64_add); c.get(1); c.b(W.i64_le_u); c.b(W.i32_and);
          c.b2(W.br_if, 0);
        c.b(W.end);
      c.b(W.end);

      c.get(P_SCYC); c.get(P_START); c.b(W.i64_ne);
      c.b2(W.if_, T.void);
        c.get(0); c.get(0); c.ld64(O.ACTIVE); c.get(P_SCYC); c.get(P_START); c.b(W.i64_sub); c.b(W.i64_add); c.st64(O.ACTIVE);
        c.get(0); c.get(P_SCYC); c.st64(O.CYCLE); c.get(0); c.get(P_T); c.st32(O.LP_T);
        c.get(0); c.get(P_PH); c.st8(O.LP_PH);
        c.get(P_KIND); c.i32c(3); c.b(W.i32_ne);
        c.b2(W.if_, T.void);
          c.get(0); c.get(P_ILC); c.st32(O.LP_ILC); c.get(0); c.get(P_ILC); c.st32(O.CTRL + 18 * 4);
          c.get(0); c.get(P_ILC); c.st32(O.PIPE_ILC);
        c.b(W.end);
      c.b(W.end);
      c.i32c(-1);
      bodies.push(encodeFuncBody([[3, T.i64], [41, T.i32]], c));
    }
  }

  // ---- Assemble Binary WASM Module ----
  const typePay = new ByteBuf(512);
  typePay.uleb(TYPES.length);
  for (const [ps, rs] of TYPES) {
    typePay.b(0x60); typePay.uleb(ps.length); for (const t of ps) typePay.b(t);
    typePay.uleb(rs.length); for (const t of rs) typePay.b(t);
  }
  const impPay = new ByteBuf(1024);
  impPay.uleb(1 + IMPORTS.length);
  impPay.str("env"); impPay.str("memory"); impPay.b2(0x02, 0x00); impPay.uleb(1);
  for (const [name, tyIdx] of IMPORTS) { impPay.str("env"); impPay.str(name); impPay.b(0x00); impPay.uleb(tyIdx); }

  const fnPay = new ByteBuf(funcTypes.length * 2 + 8);
  fnPay.uleb(funcTypes.length);
  for (const ti of funcTypes) fnPay.uleb(ti);

  const tableLen = totalDispatchFns + sploopCount;
  const tblPay = new ByteBuf(16);
  tblPay.uleb(1); tblPay.b(0x70); tblPay.b(0x01); tblPay.uleb(tableLen); tblPay.uleb(tableLen);

  const expPay = new ByteBuf(32);
  expPay.uleb(1); expPay.str("aot_run"); expPay.b(0x00); expPay.uleb(FN.aot_run);

  const elemPay = new ByteBuf(tableLen * 3 + 16);
  elemPay.uleb(1); elemPay.b(0x00); elemPay.i32c(0); elemPay.b(W.end); elemPay.uleb(tableLen);
  for (let i = 0; i < totalDispatchFns; i++) elemPay.uleb(SB_FN_BASE + i);
  for (let s = 0; s < sploopCount; s++) elemPay.uleb(SPLOOP_FN_BASE + s);

  let codeBytes = 8;
  for (const b of bodies) codeBytes += b.length;
  const codePay = new ByteBuf(codeBytes);
  codePay.uleb(bodies.length);
  for (const b of bodies) codePay.bytes(b);

  const s1 = encodeSection(1, typePay.view());
  const s2 = encodeSection(2, impPay.view());
  const s3 = encodeSection(3, fnPay.view());
  const s4 = encodeSection(4, tblPay.view());
  const s7 = encodeSection(7, expPay.view());
  const s9 = encodeSection(9, elemPay.view());
  const s10 = encodeSection(10, codePay.view());

  const totalLen = 8 + s1.length + s2.length + s3.length + s4.length + s7.length + s9.length + s10.length;
  const wasmBytes = new Uint8Array(totalLen);
  wasmBytes.set([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00], 0);
  let pos = 8;
  for (const sec of [s1, s2, s3, s4, s7, s9, s10]) { wasmBytes.set(sec, pos); pos += sec.length; }
  const tEmit1 = performance.now();

  const tComp0 = performance.now();
  const jitMod = await WebAssembly.compile(wasmBytes);
  const tComp1 = performance.now();
  const abortedAfterCompile = typeof shouldAbort === "function" && shouldAbort();
  const smcAfterCompile = hasCodeGen && ((mainExports.wasm_get_aot_code_gen() >>> 0) !== codeGenAtDisc);
  if (abortedAfterCompile || smcAfterCompile) {
    if (hasDoubleBufferedSwap) {
      if (!abortedAfterCompile) mainExports.wasm_cancel_staged_aot();
    } else if (smcAfterCompile && !abortedAfterCompile) {
      detachWasmJit(mainExports);
    }
    const stillActive =
      !abortedAfterCompile &&
      typeof mainExports.wasm_get_aot_active === "function" &&
      mainExports.wasm_get_aot_active() !== 0;
    return {
      supported: true,
      attached: stillActive,
      aborted: true,
      fallback: "wasm-interpreter",
      reason: abortedAfterCompile ? "aborted" : "smc-during-compile",
    };
  }

  const envImports = { memory: mainExports.memory };
  for (const [name] of IMPORTS) envImports[name] = mainExports[name];
  const jitInst = await WebAssembly.instantiate(jitMod, { env: envImports });
  const tInst1 = performance.now();
  const abortedAfterInst = typeof shouldAbort === "function" && shouldAbort();
  const smcAfterInst = hasCodeGen && ((mainExports.wasm_get_aot_code_gen() >>> 0) !== codeGenAtDisc);
  if (abortedAfterInst || smcAfterInst) {
    if (hasDoubleBufferedSwap) {
      if (!abortedAfterInst) mainExports.wasm_cancel_staged_aot();
    } else if (smcAfterInst && !abortedAfterInst) {
      detachWasmJit(mainExports);
    }
    const stillActive =
      !abortedAfterInst &&
      typeof mainExports.wasm_get_aot_active === "function" &&
      mainExports.wasm_get_aot_active() !== 0;
    return {
      supported: true,
      attached: stillActive,
      aborted: true,
      fallback: "wasm-interpreter",
      reason: abortedAfterInst ? "aborted" : "smc-during-compile",
    };
  }

  const aotSlot = mainExports.wasm_get_aot_slot();
  mainExports.__indirect_function_table.set(aotSlot, jitInst.exports.aot_run);
  mainExports.wasm_enable_aot(1);

  return {
    supported: true,
    attached: true,
    from_cache: fromCache,
    pkt_count: pktCount,
    num_sb_fns: numSbs,
    num_gen_chunks: numGen,
    sploop_count: sploopCount,
    scalar_sploops: scalarSploops,
    phased_sploops: phasedSploops,
    max_code_off: maxCodeOff,
    jit_wasm_bytes: wasmBytes.byteLength,
    discover_ms: +(tDisc1 - tDisc0).toFixed(2),
    emit_ms: +(tEmit1 - tDisc1).toFixed(2),
    compile_ms: +(tComp1 - tComp0).toFixed(2),
    instantiate_ms: +(tInst1 - tComp1).toFixed(2),
    total_jit_startup_ms: +(tInst1 - tDisc0).toFixed(2),
  };
}

/* ── Tri-MCU C6746 DSP Telemetry, Fault Diagnostics, JIT Controller & Pacing ── */

export const DSP_INT5_BUDGET_CYCLES = 122880;
export const DSP_FRAME4MS_BUDGET_CYCLES = 1474560;
export const DSP_JIT_WARMUP_INT5_FRAMES = 40;

const DSP_GUARD_TRIP_NAMES = Object.freeze({
  1: "EMIFA SBL",
  2: "EMIFA NOR",
  3: "DVS WRITER PC",
  4: "DVS STATE WRITE",
});

/**
 * Lightweight 6-field C6746 DSP poll used by the JIT controller so periodic
 * steady-state checks avoid reading all telemetry/profiler fields.
 */
export function readDspJitPollState(wasm, slot) {
  if (!wasm || typeof wasm.wasm_get_dsp_rt_field !== "function") {
    return { attached: false };
  }
  const f = (id) => wasm.wasm_get_dsp_rt_field(slot, id) >>> 0;
  if (f(0) === 0) {
    return { attached: false };
  }
  return {
    attached: true,
    inReset: f(1) !== 0,
    cpuStatus: f(2),
    aotActive: f(4) !== 0,
    int5Frames: f(20),
    pktCacheCount: f(34),
  };
}

/**
 * Read the real C6746 DSP runtime/profiler/guard telemetry fields for `slot`.
 */
export function readDspRtSnapshot(wasm, slot) {
  if (!wasm || typeof wasm.wasm_get_dsp_rt_field !== "function") {
    return { attached: false };
  }
  const f = (id) => wasm.wasm_get_dsp_rt_field(slot, id) >>> 0;
  const attached = f(0) !== 0;
  if (!attached) {
    return { attached: false };
  }
  const u64 = (loId, hiId) => f(hiId) * 4294967296 + f(loId);
  const totalCycles = u64(12, 13);
  const activeCycles = u64(14, 15);
  const idleCycles = u64(16, 17);
  const megpdSleepCycles = u64(18, 19);
  const gp1_1HighCycles = u64(35, 36);
  const gp1_0HighCycles = u64(39, 40);
  const int5Frames = f(20);
  const audioFramesPublished = f(21);
  const audioFramesConsumed = f(22);
  const audioFrameOverruns = f(23);
  const emifaWrites = f(24);
  const emifaSblFaults = f(25);
  const uartRxCount = f(26);
  const uartTxCount = f(27);
  const spi1Transfers = f(28);
  const int5Overruns = f(29);
  const frame4msOverruns = f(30);
  const txAudioBlocks = f(31);
  const pktCacheCount = f(34);
  const int5CyclesMax = f(37);
  const frame4msActiveMax = f(38);
  const clampPct = (v) => Math.max(0, Math.min(100, v));
  const megpdPct = totalCycles > 0 ? clampPct((megpdSleepCycles / totalCycles) * 100) : 0;
  const activePct = totalCycles > 0 ? clampPct((activeCycles / totalCycles) * 100) : 0;
  const gp1LoadPct = totalCycles > 0 ? clampPct((gp1_1HighCycles / totalCycles) * 100) : 0;
  const int5PeakPct = (int5CyclesMax / DSP_INT5_BUDGET_CYCLES) * 100;
  const frame4msPeakPct = (frame4msActiveMax / DSP_FRAME4MS_BUDGET_CYCLES) * 100;
  const totalOverruns = audioFrameOverruns + int5Overruns + frame4msOverruns;

  return {
    attached: true,
    inReset: f(1) !== 0,
    cpuStatus: f(2),
    reachedMain: f(3) !== 0,
    aotActive: f(4) !== 0,
    dvsFlashGuard: f(5) !== 0,
    dvsGuardTrip: f(6),
    dvsGuardTripName: DSP_GUARD_TRIP_NAMES[f(6)] || "",
    pc: f(7),
    faultPc: f(8),
    faultAddr: f(9),
    dvsGuardPc: f(10),
    dvsGuardAddr: f(11),
    totalCycles,
    activeCycles,
    idleCycles,
    megpdSleepCycles,
    int5Frames,
    audioFramesPublished,
    audioFramesConsumed,
    audioFrameOverruns,
    emifaWrites,
    emifaSblFaults,
    uartRxCount,
    uartTxCount,
    spi1Transfers,
    int5Overruns,
    frame4msOverruns,
    txAudioBlocks,
    pktCacheCount,
    gp1_1HighCycles,
    gp1_0HighCycles,
    int5CyclesMax,
    frame4msActiveMax,
    megpdPct,
    activePct,
    gp1LoadPct,
    int5PeakPct,
    frame4msPeakPct,
    totalOverruns,
  };
}

/**
 * Format a clear fault diagnostic when `wasm_step_ms` returns non-zero, surfacing
 * real C6746 DSP faults or DVS/EMIFA guard trips when the DSP faulted.
 */
export function formatSimFaultMessage(wasm, slot) {
  const rt = readDspRtSnapshot(wasm, slot);
  if (rt.attached && (rt.cpuStatus >= 2 || rt.dvsGuardTrip > 0)) {
    if (rt.dvsGuardTrip > 0) {
      const guard = rt.dvsGuardTripName || `guard #${rt.dvsGuardTrip}`;
      return `DSP ${guard} trip on slot ${slot} (PC 0x${rt.dvsGuardPc.toString(16)}, addr 0x${rt.dvsGuardAddr.toString(16)})`;
    }
    return `DSP CPU fault #${rt.cpuStatus} on slot ${slot} (PC 0x${rt.faultPc.toString(16)}, addr 0x${rt.faultAddr.toString(16)})`;
  }
  const mStatus = wasm.wasm_get_main_status(slot);
  const pStatus = wasm.wasm_get_panel_status(slot);
  const mPc = wasm.wasm_get_main_fault_pc(slot).toString(16);
  const pPc = wasm.wasm_get_panel_fault_pc(slot).toString(16);
  const kind = mStatus === 5 || pStatus === 5 ? "Watchdog timeout" : "CPU fault";
  return `${kind} on slot ${slot} (MAIN 0x${mPc}, PANEL 0x${pPc})`;
}

/**
 * Non-blocking tiered browser C674x -> WebAssembly bytecode JIT lifecycle controller.
 * - Probes tail-call support once; gracefully stays on the Rust WASM interpreter if unsupported.
 * - Waits for steady-state warmup (`warmupInt5Frames` INT5 ticks) before first harvest.
 * - Handles SMC invalidation (`aotActive` dropping 1 -> 0) and cold-path packet-cache growth
 *   with cooldowns and a per-boot recompile cap so pathological workloads never thrash.
 * - Guards async `WebAssembly.compile()` against reboots/resets via monotonic generation IDs.
 */
export function createDspJitController({
  compileFn = compileAndAttachWasmJit,
  detachFn = detachWasmJit,
  supportsTailCallFn = supportsWasmTailCall,
  warmupInt5Frames = DSP_JIT_WARMUP_INT5_FRAMES,
  smcWarmupInt5Frames = 12,
  recompileCacheDelta = 160,
  recompileCooldownMs = 4000,
  maxCompiles = 8,
  onStateChange = null,
} = {}) {
  let generation = 0;
  let slot = -1;
  let supported = null;
  let compiling = false;
  let attached = false;
  let compileCount = 0;
  let compiledPktCount = 0;
  let lastCompileMs = -Infinity;
  let smcInvalidatedAtInt5 = null;
  let lastResult = null;
  let lastError = null;
  let inFlightPromise = null;

  const ensureSupported = () => {
    if (supported === null) {
      try {
        supported = Boolean(supportsTailCallFn?.());
      } catch {
        supported = false;
      }
    }
    return supported;
  };

  const status = () => ({
    slot,
    supported: ensureSupported(),
    compiling,
    attached,
    compileCount,
    compiledPktCount,
    lastResult,
    lastError,
  });

  const reset = (wasm = null, nextSlot = -1) => {
    generation += 1;
    slot = nextSlot;
    compiling = false;
    attached = false;
    compileCount = 0;
    compiledPktCount = 0;
    lastCompileMs = -Infinity;
    smcInvalidatedAtInt5 = null;
    lastResult = null;
    lastError = null;
    inFlightPromise = null;
    if (wasm && typeof detachFn === "function") {
      detachFn(wasm);
    }
    onStateChange?.(status());
  };

  const defaultNowMs = () =>
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();

  const maybeTrigger = (wasm, rt, nowMs = defaultNowMs()) => {
    if (slot < 0 || !wasm || !rt || !rt.attached || rt.inReset || rt.cpuStatus >= 2) {
      return null;
    }
    if (!ensureSupported() || compiling || compileCount >= maxCompiles) {
      return null;
    }

    let shouldCompile = false;
    if (compileCount === 0) {
      if (rt.int5Frames >= warmupInt5Frames) {
        shouldCompile = true;
      }
    } else if (attached && !rt.aotActive) {
      // SMC invalidated the live JIT module; wait a few INT5 frames to warm modified code.
      attached = false;
      smcInvalidatedAtInt5 = rt.int5Frames;
      onStateChange?.(status());
      return null;
    } else if (!attached) {
      const waitedInt5 = smcInvalidatedAtInt5 === null || rt.int5Frames >= smcInvalidatedAtInt5 + smcWarmupInt5Frames;
      if (waitedInt5 && nowMs - lastCompileMs >= recompileCooldownMs && rt.pktCacheCount > 0) {
        shouldCompile = true;
      }
    } else if (
      rt.pktCacheCount >= compiledPktCount + recompileCacheDelta &&
      nowMs - lastCompileMs >= recompileCooldownMs
    ) {
      shouldCompile = true;
    }

    if (!shouldCompile) return null;

    const myGen = generation;
    const cacheAtStart = rt.pktCacheCount;
    const keepActive = attached && typeof wasm?.wasm_cancel_staged_aot === "function";
    compiling = true;
    compileCount += 1;
    lastCompileMs = nowMs;
    smcInvalidatedAtInt5 = null;

    // On single-bank legacy bridges, detach before discovery mutates shared tables.
    // On double-buffered bridges, keep the live JIT active while staging the new build.
    if (!keepActive) {
      if (typeof detachFn === "function") {
        detachFn(wasm);
      }
      attached = false;
    }
    onStateChange?.(status());

    const p = Promise.resolve()
      .then(() =>
        compileFn(wasm, {
          fromCache: true,
          shouldAbort: () => generation !== myGen,
        })
      )
      .then((res) => {
        if (generation !== myGen) {
          return res;
        }
        compiling = false;
        inFlightPromise = null;
        lastResult = res || null;
        if (res && res.supported === false) {
          supported = false;
          attached = false;
        } else if (res && res.attached && !res.aborted) {
          attached = true;
          compiledPktCount = Math.max(cacheAtStart, Number(res.pkt_count) || 0);
          lastError = null;
        } else if (res && res.attached) {
          // Staged compile aborted/SMC'd while prior active bank remained valid.
          attached = true;
          if (res.reason === "smc-during-compile") {
            smcInvalidatedAtInt5 = rt.int5Frames;
          }
        } else {
          attached = false;
          if (res && res.reason === "smc-during-compile") {
            smcInvalidatedAtInt5 = rt.int5Frames;
          }
        }
        onStateChange?.(status());
        return res;
      })
      .catch((err) => {
        if (generation !== myGen) return null;
        compiling = false;
        inFlightPromise = null;
        lastError = err instanceof Error ? err.message : String(err);
        const stillLive =
          keepActive &&
          typeof wasm?.wasm_get_aot_active === "function" &&
          wasm.wasm_get_aot_active() !== 0;
        if (stillLive) {
          wasm.wasm_cancel_staged_aot();
          attached = true;
        } else {
          attached = false;
          if (typeof detachFn === "function") {
            detachFn(wasm);
          }
        }
        onStateChange?.(status());
        return null;
      });

    inFlightPromise = p;
    return p;
  };

  return {
    reset,
    maybeTrigger,
    status,
    get slot() { return slot; },
    get inFlight() { return inFlightPromise; },
    isAttached: () => attached,
    isCompiling: () => compiling,
    isSupported: () => ensureSupported(),
  };
}

/**
 * Compute how many simulated milliseconds to step in a single tick without
 * locking up on slower CPUs or interpreter fallback.
 * Keeps strict 368.64 MHz C6746 cycle accounting inside WASM while capping host work.
 */
export function computeAdaptiveStepBudget({
  pendingSimMs,
  msPerSimMs = 0.25,
  maxFrameWallMs = 14,
  maxSimMsPerFrame = 34,
} = {}) {
  const pending = Math.max(0, Number(pendingSimMs) || 0);
  const cost = Math.max(0.05, Number(msPerSimMs) || 0.25);
  const wallCap = Math.max(4, Number(maxFrameWallMs) || 14);
  const simCap = Math.max(1, Math.min(maxSimMsPerFrame, Math.floor(wallCap / cost)));
  const dt = Math.min(Math.floor(pending), simCap);
  // Drop excess backlog when falling behind real time so the tab never spirals.
  const nextPending = pending - dt > simCap ? simCap * 0.5 : pending - dt;
  return { dt, simCap, nextPending };
}
