#!/usr/bin/env node
/**
 * Comprehensive verification of the bundled freestanding `ft891sim.wasm` binary
 * and its companion zero-import browser C674x WASM JIT & runtime helpers
 * (`packages/ft891-sim/c674x_wasm_jit.js`).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  DSP_FRAME4MS_BUDGET_CYCLES,
  DSP_INT5_BUDGET_CYCLES,
  DSP_JIT_WARMUP_INT5_FRAMES,
  JIT_MODULE_URL,
  WASM_TAIL_CALL_PROBE,
  compileAndAttachWasmJit,
  computeAdaptiveStepBudget,
  createDspJitController,
  detachWasmJit,
  formatSimFaultMessage,
  readDspJitPollState,
  readDspRtSnapshot,
  supportsWasmTailCall,
} from "../packages/ft891-sim/c674x_wasm_jit.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WASM_PATH = process.env.FT891_SIM_WASM_PATH || path.join(REPO_ROOT, "dist", "ft891sim.wasm");
const FLASH_SIZE = 393216;

function putBe32(buf, off, val) {
  buf[off + 0] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

function buildSyntheticPair(lcdByte) {
  const mainRom = new Uint8Array(FLASH_SIZE).fill(0xff);
  const panelRom = new Uint8Array(FLASH_SIZE).fill(0xff);

  putBe32(mainRom, 0, 0x000400);
  putBe32(mainRom, 88 * 4, 0x000500);
  putBe32(panelRom, 0, 0x000400);
  putBe32(panelRom, 101 * 4, 0x000500);

  const mcode = Uint8Array.from([
    0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00,
    0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32,
    0x01, 0x7d, 0x48, 0x50, 0x00, 0xff, 0xfd, 0x4b,
    0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xc4,
    0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xbc,
    0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xff, 0x62,
    0x01, 0x7d, 0x48, 0x30, 0x00, 0xff, 0xfe, 0x92,
    0x01, 0x7d, 0x48, 0xf0, 0x00, 0xff, 0xff, 0x63,
    0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xff, 0x64,
    0x01, 0x7d, 0x48, 0x8a, 0x00, 0xff, 0x24, 0x49,
    0x01, 0x41, 0x07, 0x00,
    // loop_top (0x0452): echo CAT byte + 1
    0x6a, 0x28, 0x00, 0xff, 0xfe, 0x94,
    0x73, 0x68,
    0x47, 0x1e,
    0x6a, 0x28, 0x00, 0xff, 0xfe, 0x95,
    0x01, 0x7d, 0x48, 0x80, 0x00, 0xff, 0xfe, 0x94,
    0x0a, 0x08,
    0x6a, 0xa8, 0x00, 0xff, 0xfe, 0x93,
    0x01, 0x7d, 0x48, 0x00, 0x00, 0xff, 0xfe, 0x94,
    0x01, 0x80,
    0x5a, 0x00, 0x04, 0x52,
  ]);
  const misr = Uint8Array.from([0x56, 0x70]);
  mainRom.set(mcode, 0x0400);
  mainRom.set(misr, 0x0500);

  const pcode = Uint8Array.from([
    0x7a, 0x07, 0x00, 0xff, 0xbf, 0x00,
    0x01, 0x7d, 0x48, 0x20, 0x00, 0xff, 0xff, 0x32,
    0x01, 0x7d, 0x48, 0x03, 0x00, 0xff, 0xfd, 0x4c,
    0x01, 0x7d, 0x48, 0x01, 0x00, 0xff, 0xff, 0xf4,
    0x01, 0x7d, 0x48, 0x08, 0x00, 0xff, 0xff, 0xbc,
    0x01, 0x7d, 0x48, lcdByte, 0x00, 0xff, 0x24, 0xf6,
    0x01, 0x7d, 0x48, 0x40, 0x00, 0xff, 0xfb, 0xa6,
    0x01, 0x41, 0x07, 0x00,
    // loop_top (0x043a): sample keys0 + enc1_lo
    0x6a, 0x28, 0x00, 0xff, 0xfb, 0xa3,
    0x6a, 0xa8, 0x00, 0xff, 0x21, 0x01,
    0x6a, 0x28, 0x00, 0xff, 0xff, 0xd7,
    0x6a, 0xa8, 0x00, 0xff, 0x21, 0x02,
    0x01, 0x80,
    0x5a, 0x00, 0x04, 0x3a,
  ]);
  panelRom.set(pcode, 0x0400);
  panelRom.set(misr, 0x0500);
  return { mainRom, panelRom };
}

// Synthetic C674x instruction encoders
const encNop = (n) => ((n - 1) & 0xf) << 13;
const encMvk = (imm16, dst, side) =>
  (((dst & 31) << 23) | ((imm16 & 0xffff) << 7) | 0x28 | ((side & 1) << 1)) >>> 0;
const encMvkh = (hi16, dst, side) =>
  (((dst & 31) << 23) | ((hi16 & 0xffff) << 7) | 0x68 | ((side & 1) << 1)) >>> 0;
const encLdw = (base, u5, dst, y, s) =>
  (((dst & 31) << 23) | ((base & 31) << 18) | ((u5 & 31) << 13) | (1 << 9) | ((y & 1) << 7) | 0x64 | ((s & 1) << 1)) >>> 0;
const encStw = (src, base, u5, y, s) =>
  (((src & 31) << 23) | ((base & 31) << 18) | ((u5 & 31) << 13) | (1 << 9) | ((y & 1) << 7) | 0x74 | ((s & 1) << 1)) >>> 0;
const encFp = (op10, s1, s2, dst, side = 0, x = 0) =>
  (((dst & 31) << 23) | ((s2 & 31) << 18) | ((s1 & 31) << 13) | ((x & 1) << 12) | op10 | ((side & 1) << 1)) >>> 0;
const encBImmPred = (creg, z, disp21, s = 0) =>
  (((creg & 7) << 29) | ((z & 1) << 28) | ((disp21 & 0x1fffff) << 7) | 0x10 | ((s & 1) << 1)) >>> 0;
const encAddaS = (op12, r1, r2, rd, side = 0) =>
  (((rd & 31) << 23) | ((r2 & 31) << 18) | ((r1 & 31) << 13) | (1 << 12) | op12 | ((side & 1) << 1)) >>> 0;
const encOrSImm = (scst5, r2, rd, side = 0, x = 0) =>
  (((rd & 31) << 23) | ((r2 & 31) << 18) | ((scst5 & 31) << 13) | ((x & 1) << 12) | 0x08f0 | ((side & 1) << 1)) >>> 0;
const encMvd = (r2, rd, side = 0, x = 0) =>
  (((rd & 31) << 23) | ((r2 & 31) << 18) | (0x1a << 13) | ((x & 1) << 12) | 0x00f0 | ((side & 1) << 1)) >>> 0;
const encMvcToCtrl = (src2B, crfDst, crhi = 0) =>
  (((crfDst & 31) << 23) | ((src2B & 31) << 18) | ((crhi & 31) << 13) | 0x03a2) >>> 0;
const encSploop = (ii) => ((((ii - 1) & 31) << 23) | 0x00038000) >>> 0;
const encSploopw = (creg, z, ii) =>
  (((creg & 7) << 29) | ((z & 1) << 28) | (((ii - 1) & 31) << 23) | 0x00038000) >>> 0;
const encSpkernel = (kfstg = 0) => (((kfstg & 63) << 22) | 0x00034000) >>> 0;
const encSubLImm = (scst5, s2, dst, side = 0) =>
  (((dst & 31) << 23) | ((s2 & 31) << 18) | ((scst5 & 31) << 13) | (0x06 << 5) | 0x18 | ((side & 1) << 1)) >>> 0;
const encAddLImm = (scst5, s2, dst, side = 0) =>
  (((dst & 31) << 23) | ((s2 & 31) << 18) | ((scst5 & 31) << 13) | (0x02 << 5) | 0x18 | ((side & 1) << 1)) >>> 0;

function buildDat(words, entry = 0x11800400) {
  const payload = new Uint8Array(words.length * 4);
  const dvp = new DataView(payload.buffer);
  words.forEach((word, i) => dvp.setUint32(i * 4, word >>> 0, true));
  const totalLen = 12 + 8 + payload.length + 4;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, totalLen, true);
  dv.setUint32(8, entry, true);
  dv.setUint32(12, payload.length, true);
  dv.setUint32(16, entry, true);
  out.set(payload, 20);
  dv.setUint32(20 + payload.length, 0, true);
  let sum = 0;
  for (let i = 8; i < totalLen; i++) sum = (sum + out[i]) >>> 0;
  dv.setUint32(4, sum, true);
  return out;
}

async function instantiateSim() {
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;
  const mem = new Uint8Array(w.memory.buffer);
  const readDspCtrl = (ctrlIdx) =>
    new DataView(w.memory.buffer).getUint32(w.wasm_cpu_ptr() + w.wasm_offset(1) + ctrlIdx * 4, true);
  const readDspGpr = (regIdx) =>
    new DataView(w.memory.buffer).getUint32(w.wasm_cpu_ptr() + w.wasm_offset(0) + regIdx * 4, true);
  return { w, mem, readDspCtrl, readDspGpr };
}

test("c674x_wasm_jit.js stays zero-import and exposes footprint + tail-call probe", async () => {
  const src = fs.readFileSync(new URL("../packages/ft891-sim/c674x_wasm_jit.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /^\s*import\s+/m, "browser JIT runtime module must have zero outgoing imports");
  assert.match(JIT_MODULE_URL, /c674x_wasm_jit\.js$/);
  assert.equal(WASM_TAIL_CALL_PROBE.length, 26);
  assert.equal(typeof supportsWasmTailCall(), "boolean");

  const { w } = await instantiateSim();
  const dspSize = w.wasm_dsp_board_sizeof();
  const boardSize = w.wasm_board_sizeof();
  assert.ok(dspSize > 500_000 && dspSize < 4_500_000, `expected slim DspBoard < 4.5 MiB, got ${dspSize}`);
  assert.ok(boardSize < 1_100_000, `expected slim Board < 1.1 MiB, got ${boardSize}`);
  assert.equal(w.wasm_dsp_l2_size(), 262144);
  assert.ok(w.__indirect_function_table instanceof WebAssembly.Table);
  // C674xWbSlot.port_mask occupies the 2-byte tail padding right after count + has_slow.
  assert.ok(w.wasm_offset(20) + 4 <= w.wasm_offset(16), "C674xWbSlot must fit port_mask at O.WB_CNT + 2");
});

test("Tri-MCU UART0 parity, corrupt .dat rejection, missing-table fallback, and DVS EMIFA guard", async () => {
  const { w, mem } = await instantiateSim();
  const pair = buildSyntheticPair(0x55);

  const uartWords = [
    encMvk(0x2000, 0, 1), encMvkh(0x01c4, 0, 1),
    encMvk(0x0428, 4, 1), encMvkh(0x1180, 4, 1),
    encMvk(0x1000, 5, 1), encMvkh(0x1180, 5, 1),
    encMvk(0x0005, 3, 0), encMvk(0x0002, 4, 0),
    encNop(1), encNop(1),
    encLdw(0, 0, 1, 1, 0),
    encNop(4),
    ((4 << 29) | (1 << 28) | 0x00100362) >>> 0,
    encNop(5),
    encStw(1, 5, 0, 1, 0),
    encStw(3, 0, 0, 1, 0),
    encStw(4, 0, 0, 1, 0),
    0x00100362,
    encNop(5),
  ];
  const dat = buildDat(uartWords);

  w.wasm_init(0);
  mem.set(pair.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(dat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, dat.length), 1);
  w.wasm_reset(0);
  assert.equal(w.wasm_get_dsp_rt_field(0, 0), 1);
  assert.equal(w.wasm_step_ms(0, 5), 0);
  const interpCyc = w.wasm_get_dsp_rt_field(0, 12);
  const interpPc = w.wasm_get_dsp_rt_field(0, 7);
  assert.ok(interpCyc >= 5 * 368640);
  assert.equal(w.wasm_get_dsp_rt_field(0, 26), 1);
  assert.equal(w.wasm_get_dsp_rt_field(0, 27), 2);
  assert.equal(w.wasm_read_dsp_l2(0, 0x11801000), 0xf0);
  assert.equal(w.wasm_get_dsp_field(0, 2), 1);

  const badDat = new Uint8Array(dat);
  badDat[20] ^= 0xff;
  mem.set(badDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, badDat.length), 0);

  mem.set(dat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, dat.length), 1);
  w.wasm_reset(0);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  const jitRes = await compileAndAttachWasmJit(w, { fromCache: true });
  if (supportsWasmTailCall()) {
    assert.equal(jitRes.attached, true, `expected JIT attach, got reason=${jitRes.reason}`);
    assert.ok(jitRes.pkt_count > 0);
    assert.equal(w.wasm_get_dsp_rt_field(0, 4), 1);
    w.wasm_reset(0);
    w.wasm_enable_aot(1);
    assert.equal(w.wasm_step_ms(0, 5), 0);
    assert.equal(w.wasm_get_dsp_rt_field(0, 12), interpCyc, "WASM JIT cycle parity");
    assert.equal(w.wasm_get_dsp_rt_field(0, 7), interpPc, "WASM JIT PC parity");
    assert.equal(w.wasm_read_dsp_l2(0, 0x11801000), 0xf0);
    assert.equal(w.wasm_get_dsp_field(0, 2), 1);
    detachWasmJit(w);
    assert.equal(w.wasm_get_dsp_rt_field(0, 4), 0);
  } else {
    assert.equal(jitRes.attached, false);
    assert.equal(jitRes.reason, "wasm-tail-call-unsupported");
  }

  const noTableRes = await compileAndAttachWasmJit({ ...w, __indirect_function_table: undefined });
  assert.equal(noTableRes.attached, false);
  assert.equal(noTableRes.reason, "missing-wasm-jit-exports");

  const dvsWords = [
    encMvk(0x0000, 0, 1),
    encMvkh(0x6200, 0, 1),
    encMvk(0x00aa, 0, 0),
    encStw(0, 0, 0, 1, 0),
    0x0001e000,
  ];
  const dvsDat = buildDat(dvsWords);
  mem.set(dvsDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, dvsDat.length), 1);
  w.wasm_reset(0);
  if (supportsWasmTailCall()) {
    const dvsJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
    assert.equal(dvsJit.attached, true);
  }
  assert.equal(w.wasm_step_ms(0, 1), -1);
  assert.equal(w.wasm_get_dsp_rt_field(0, 6), 2);
  assert.equal(w.wasm_get_dsp_rt_field(0, 24), 1);
  assert.match(formatSimFaultMessage(w, 0), /DSP EMIFA NOR trip on slot 0/);

  detachWasmJit(w);
  w.wasm_detach_dsp(0);
  assert.equal(w.wasm_get_dsp_rt_field(0, 0), 0);
  w.wasm_reset(0);
  assert.equal(w.wasm_step_ms(0, 2), 0);
});

test("C674x WASM JIT FP, LDNDW/STNDW, lifted ops, SPLOOP, and SPLOOPW parity", async () => {
  if (!supportsWasmTailCall()) return;
  const { w, mem, readDspCtrl, readDspGpr } = await instantiateSim();
  const pair = buildSyntheticPair(0x55);
  w.wasm_init(0);
  mem.set(pair.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair.panelRom, w.wasm_panel_flash_ptr(0));

  const verifyFpCase = async (label, words, expectedReg, expectedVal, ctrlIdx, expectedCtrl) => {
    const fpDat = buildDat(words);
    mem.set(fpDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, fpDat.length), 1, `${label}: load`);
    w.wasm_reset(0);
    assert.equal(w.wasm_step_ms(0, 1), 0, `${label}: interp step`);
    assert.equal(readDspGpr(expectedReg), expectedVal, `${label}: interp gpr`);
    assert.equal(readDspCtrl(ctrlIdx), expectedCtrl, `${label}: interp ctrl`);
    w.wasm_reset(0);
    const fpJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
    assert.equal(fpJit.attached, true, `${label}: jit attach`);
    assert.equal(w.wasm_step_ms(0, 1), 0, `${label}: jit step`);
    assert.equal(readDspGpr(expectedReg), expectedVal, `${label}: jit gpr parity`);
    assert.equal(readDspCtrl(ctrlIdx), expectedCtrl, `${label}: jit ctrl flag parity`);
    detachWasmJit(w);
  };

  await verifyFpCase("INTSP inexact", [
    encMvk(0x0001, 0, 0), encMvkh(0x1000, 0, 0),
    encFp(0x0958, 0, 0, 2), encNop(5), 0x00000010, encNop(5),
  ], 2, 0x4d800000, 27, 0x80);
  await verifyFpCase("ADDSP inexact", [
    encMvk(0x0000, 3, 0), encMvkh(0x3f80, 3, 0),
    encMvk(0x0000, 4, 0), encMvkh(0x3380, 4, 0),
    encFp(0x0218, 3, 4, 6), encNop(5), 0x00000010, encNop(5),
  ], 6, 0x3f800000, 27, 0x80);
  await verifyFpCase("MPYSP inexact", [
    encMvk(0x0001, 7, 0), encMvkh(0x3f80, 7, 0),
    encFp(0x0e00, 7, 7, 8), encNop(5), 0x00000010, encNop(5),
  ], 8, 0x3f800002, 29, 0x80);
  await verifyFpCase("MPYSP dual-side FMCR compose", [
    encMvk(0x0001, 7, 0), encMvkh(0x3f80, 7, 0),
    encMvk(0x0001, 7, 1), encMvkh(0x3f80, 7, 1),
    encFp(0x0e00, 7, 7, 8, 0), encNop(5),
    encFp(0x0e00, 7, 7, 8, 1), encNop(5),
    encFp(0x0e00, 7, 7, 9, 0), encNop(5),
    0x00000010, encNop(5),
  ], 9, 0x3f800002, 29, 0x00800080);
  await verifyFpCase("ADDSP dual-side FADCR compose", [
    encMvk(0x0000, 3, 0), encMvkh(0x3f80, 3, 0),
    encMvk(0x0000, 4, 0), encMvkh(0x3380, 4, 0),
    encMvk(0x0000, 3, 1), encMvkh(0x3f80, 3, 1),
    encMvk(0x0000, 4, 1), encMvkh(0x3380, 4, 1),
    encFp(0x0218, 3, 4, 6, 0), encNop(5),
    encFp(0x0218, 3, 4, 6, 1), encNop(5),
    encFp(0x0218, 3, 4, 5, 0), encNop(5),
    0x00000010, encNop(5),
  ], 5, 0x3f800000, 27, 0x00800080);
  await verifyFpCase("SPINT exact 42.0f", [
    encMvk(0x0000, 3, 0), encMvkh(0x4228, 3, 0),
    encFp(0x0158, 0, 3, 6, 0), encNop(5), 0x00000010, encNop(5),
  ], 6, 42, 27, 0);
  await verifyFpCase("SPINT ties-to-even inexact", [
    encMvk(0x0000, 3, 0), encMvkh(0xc020, 3, 0),
    encFp(0x0158, 0, 3, 6, 0), encNop(5),
    encMvk(0x0000, 4, 0), encMvkh(0xbfc0, 4, 0),
    encFp(0x0158, 0, 4, 7, 0), encNop(5),
    0x00000010, encNop(5),
  ], 7, 0xfffffffe, 27, 0x80);
  await verifyFpCase("SPINT overflow fallback", [
    encMvk(0x0000, 3, 0), encMvkh(0x4f00, 3, 0),
    encFp(0x0158, 0, 3, 6, 0), encNop(5), 0x00000010, encNop(5),
  ], 6, 0x7fffffff, 27, 0xc0);

  // Unaligned LDNDW / STNDW parity
  const encLdndwByte = (base, off, dstPair) =>
    (((dstPair & 0x1e) << 23) | ((base & 31) << 18) | ((off & 31) << 13) | (1 << 9) | (1 << 8) | (2 << 4) | (1 << 2)) >>> 0;
  const encStndwByte = (srcPair, base, off) =>
    (((srcPair & 0x1e) << 23) | ((base & 31) << 18) | ((off & 31) << 13) | (1 << 9) | (1 << 8) | (7 << 4) | (5 << 2)) >>> 0;
  const ndwDat = buildDat([
    encMvk(0x1000, 4, 0), encMvkh(0x1180, 4, 0),
    encMvk(0x1010, 5, 0), encMvkh(0x1180, 5, 0),
    encLdndwByte(4, 2, 6), encNop(5),
    encStndwByte(6, 5, 2), encNop(5),
    0x00000010, encNop(5),
  ]);
  const l2View = new Uint8Array(w.memory.buffer, w.wasm_dsp_l2_ptr(), w.wasm_dsp_l2_size());
  const runNdw = async (useJit) => {
    mem.set(ndwDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, ndwDat.length), 1);
    w.wasm_reset(0);
    for (let i = 0; i < 8; i++) l2View[0x1002 + i] = 0x11 + i * 0x11;
    for (let i = 0; i < 16; i++) l2View[0x1010 + i] = 0;
    if (useJit) {
      const jr = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
      assert.equal(jr.attached, true);
    }
    assert.equal(w.wasm_step_ms(0, 1), 0);
    const out = { a6: readDspGpr(6), a7: readDspGpr(7), dst: Array.from(l2View.slice(0x1012, 0x101a)) };
    if (useJit) detachWasmJit(w);
    return out;
  };
  const ndwInt = await runNdw(false);
  const ndwJit = await runNdw(true);
  assert.deepEqual(ndwJit, ndwInt, "32-bit LDNDW/STNDW lift parity");
  assert.equal(ndwJit.a6, 0x44332211);
  assert.equal(ndwJit.a7, 0x88776655);

  // Lifted .D scaled address ops, OR.S imm, and 4-cycle MVD with zero cold32 calls
  const liftDat = buildDat([
    encMvk(0x1000, 1, 0),
    encMvk(5, 2, 0),
    encAddaS(0x0c40, 2, 1, 3, 0),
    encAddaS(0x0cc0, 2, 3, 4, 0),
    encAddaS(0x0e40, 2, 1, 5, 0),
    encOrSImm(-4 & 31, 2, 6, 0),
    encMvk(0x1111, 7, 0),
    encMvk(0x2222, 8, 0),
    encMvd(8, 7, 0),
    encOrSImm(0, 7, 9, 0),
    encNop(4),
    encOrSImm(0, 7, 10, 0),
    0x00000210, encNop(5),
  ]);
  const runLift = async (useJit) => {
    mem.set(liftDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, liftDat.length), 1);
    w.wasm_reset(0);
    let cold32Calls = 0;
    if (useJit) {
      const wrapped = Object.create(null);
      for (const k of Object.keys(w)) {
        wrapped[k] = k === "rt_exec_cold32" ? (...a) => { cold32Calls++; return w[k](...a); } : w[k];
      }
      const jr = await compileAndAttachWasmJit(wrapped, { entryPc: 0x11800400, fromCache: false });
      assert.equal(jr.attached, true);
    }
    assert.equal(w.wasm_step_ms(0, 1), 0);
    const out = {
      a3: readDspGpr(3), a4: readDspGpr(4), a5: readDspGpr(5),
      a6: readDspGpr(6), a7: readDspGpr(7), a9: readDspGpr(9), a10: readDspGpr(10),
      cold32Calls,
    };
    if (useJit) detachWasmJit(w);
    return out;
  };
  const liftInt = await runLift(false);
  const liftJit = await runLift(true);
  assert.deepEqual(
    { a3: liftJit.a3, a4: liftJit.a4, a5: liftJit.a5, a6: liftJit.a6, a7: liftJit.a7, a9: liftJit.a9, a10: liftJit.a10 },
    { a3: liftInt.a3, a4: liftInt.a4, a5: liftInt.a5, a6: liftInt.a6, a7: liftInt.a7, a9: liftInt.a9, a10: liftInt.a10 },
  );
  assert.equal(liftJit.a9, 0x1111);
  assert.equal(liftJit.a10, 0x2222);
  assert.equal(liftJit.cold32Calls, 0);

  // Unrolled scalar SPLOOP (ii=2, odd ILC=5) + inline slow WB commit
  const sploopTailDat = buildDat([
    encMvk(0x0000, 3, 0), encMvkh(0x3f80, 3, 0),
    encMvk(0x0000, 4, 0), encMvkh(0x3380, 4, 0),
    encMvk(0x0000, 5, 0), encMvkh(0x4000, 5, 0),
    encFp(0x0218, 3, 4, 6, 0), encNop(5),
    encMvk(5, 0, 1),
    encMvcToCtrl(0, 13, 0),
    encNop(4),
    encSploop(2),
    encFp(0x0218, 5, 3, 5, 0),
    encNop(1),
    encSpkernel(0),
    encNop(5),
    0x00000010, encNop(5),
  ]);
  const runSploopTail = async (useJit) => {
    mem.set(sploopTailDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, sploopTailDat.length), 1);
    w.wasm_reset(0);
    let slowWbCalls = 0;
    if (useJit) {
      const wrapped = Object.create(null);
      for (const k of Object.keys(w)) {
        wrapped[k] = k === "rt_commit_wb_slow" ? (...a) => { slowWbCalls++; return w[k](...a); } : w[k];
      }
      const jr = await compileAndAttachWasmJit(wrapped, { entryPc: 0x11800400, fromCache: false });
      assert.equal(jr.attached, true);
      assert.ok(jr.scalar_sploops >= 1);
    }
    assert.equal(w.wasm_step_ms(0, 1), 0);
    const out = {
      a5: readDspGpr(5), a6: readDspGpr(6), fadcr: readDspCtrl(27), ilc: readDspCtrl(18), slowWbCalls,
    };
    if (useJit) detachWasmJit(w);
    return out;
  };
  const spTailInt = await runSploopTail(false);
  const spTailJit = await runSploopTail(true);
  assert.deepEqual(
    { a5: spTailJit.a5, a6: spTailJit.a6, fadcr: spTailJit.fadcr, ilc: spTailJit.ilc },
    { a5: spTailInt.a5, a6: spTailInt.a6, fadcr: spTailInt.fadcr, ilc: spTailInt.ilc },
  );
  assert.equal(spTailJit.fadcr, 0x80);
  assert.equal(spTailJit.slowWbCalls, 0);

  // SPLOOPW (kind == 3, dynlen > ii) immediate exit parity (no hardware epilog)
  const sploopwDat = buildDat([
    encMvk(6, 1, 0),                    // A1 = 6 (predicate counter; creg=4, z=0 -> [A1])
    encMvk(0, 5, 0),                    // A5 = 0 (iteration accumulator)
    encSploopw(4, 0, 2),                // [A1] SPLOOPW 2 (ii=2)
    encSubLImm(1, 1, 1, 0),             // cycle 0: A1 = A1 - 1
    encAddLImm(1, 5, 5, 0),             // cycle 1: A5 = A5 + 1
    encAddLImm(10, 5, 5, 0),            // cycle 2 (dynlen=3 > ii=2): A5 = A5 + 10
    encSpkernel(0),                     // SPKERNEL
    encMvk(0x7777, 6, 0),               // post_body_pc: sentinel A6 = 0x7777
    0x00000010, encNop(5),              // self-spin
  ]);
  const runSploopw = async (useJit) => {
    mem.set(sploopwDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, sploopwDat.length), 1);
    w.wasm_reset(0);
    if (useJit) {
      const jr = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
      assert.equal(jr.attached, true);
    }
    assert.equal(w.wasm_step_ms(0, 1), 0);
    const out = {
      a1: readDspGpr(1),
      a5: readDspGpr(5),
      a6: readDspGpr(6),
      status: w.wasm_get_dsp_rt_field(0, 2),
    };
    if (useJit) detachWasmJit(w);
    return out;
  };
  const spwInt = await runSploopw(false);
  const spwJit = await runSploopw(true);
  assert.equal(spwInt.status, 0);
  assert.equal(spwInt.a6, 0x7777);
  assert.deepEqual(spwJit, spwInt, "SPLOOPW immediate-exit parity must match Rust interpreter bit-for-bit");
});

test("SMC invalidation, double-buffered hot-swap, polling fast-forward, and WB port_mask clearing", async () => {
  if (!supportsWasmTailCall()) return;
  const { w, mem, readDspGpr } = await instantiateSim();
  const pair0 = buildSyntheticPair(0x33);
  const pair1 = buildSyntheticPair(0xcc);

  // Live SMC + pending-compile SMC
  const mvk1A2 = encMvk(1, 2, 0);
  const mvk2A2 = encMvk(2, 2, 0);
  const smcDat = buildDat([
    encMvk(0x0420, 0, 1), encMvkh(0x1180, 0, 1),
    encMvk(0x1000, 5, 1), encMvkh(0x1180, 5, 1),
    encMvk(mvk2A2 & 0xffff, 3, 0), encMvkh((mvk2A2 >>> 16) & 0xffff, 3, 0),
    encMvk(0x0420, 4, 1), encMvkh(0x1180, 4, 1),
    mvk1A2,
    encLdw(5, 0, 1, 1, 0),
    encNop(4),
    ((4 << 29) | encStw(3, 0, 0, 1, 0)) >>> 0,
    0x00100362,
    encNop(5),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(smcDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, smcDat.length), 1);
  w.wasm_reset(0);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  assert.equal(readDspGpr(2), 1);
  const smcJit = await compileAndAttachWasmJit(w, { fromCache: true });
  assert.equal(smcJit.attached, true);
  new DataView(w.memory.buffer, w.wasm_dsp_l2_ptr(), 0x40000).setUint32(0x1000, 1, true);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  assert.equal(w.wasm_get_dsp_rt_field(0, 4), 0, "SMC must disable stale WASM JIT");
  assert.equal(readDspGpr(2), 2, "SMC must invalidate interpreter pkt_cache too");
  detachWasmJit(w);

  mem.set(smcDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, smcDat.length), 1);
  w.wasm_reset(0);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  const origCompile = WebAssembly.compile;
  let injectedSmc = false;
  WebAssembly.compile = async (bytes) => {
    if (!injectedSmc) {
      injectedSmc = true;
      new DataView(w.memory.buffer, w.wasm_dsp_l2_ptr(), 0x40000).setUint32(0x1000, 1, true);
      assert.equal(w.wasm_step_ms(0, 1), 0);
    }
    return origCompile.call(WebAssembly, bytes);
  };
  let pendingSmcRes;
  try {
    pendingSmcRes = await compileAndAttachWasmJit(w, { fromCache: true });
  } finally {
    WebAssembly.compile = origCompile;
  }
  assert.equal(pendingSmcRes.attached, false);
  assert.equal(pendingSmcRes.aborted, true);
  assert.equal(pendingSmcRes.reason, "smc-during-compile");
  assert.equal(readDspGpr(2), 2);
  detachWasmJit(w);
  w.wasm_detach_dsp(0);

  // Compare-mode dual-slot isolation + double-buffered non-detaching hot-swap recompile
  const spinDat = buildDat([0x00000010, encNop(5)]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  w.wasm_reset(0);
  w.wasm_init(1);
  mem.set(pair1.mainRom, w.wasm_main_flash_ptr(1));
  mem.set(pair1.panelRom, w.wasm_panel_flash_ptr(1));
  mem.set(spinDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(1, spinDat.length), 1);
  w.wasm_reset(1);
  assert.equal(w.wasm_get_dsp_rt_field(0, 0), 0);
  assert.equal(w.wasm_get_dsp_rt_field(1, 0), 1);
  assert.equal(w.wasm_step_ms(0, 2), 0);
  assert.equal(w.wasm_step_ms(1, 2), 0);
  assert.ok(w.wasm_get_dsp_rt_field(1, 34) > 0);
  assert.equal(mem[w.wasm_lcd_ptr(0)], 0x33);
  assert.equal(mem[w.wasm_lcd_ptr(1)], 0xcc);

  const aborted = await compileAndAttachWasmJit(w, { fromCache: true, shouldAbort: () => true });
  assert.equal(aborted.attached, false);
  assert.equal(aborted.aborted, true);

  const cmpJit = await compileAndAttachWasmJit(w, { fromCache: true });
  assert.equal(cmpJit.attached, true);
  let sawLiveDuringRecompile = false;
  WebAssembly.compile = async (bytes) => {
    if (w.wasm_get_dsp_rt_field(1, 4) === 1) {
      assert.equal(w.wasm_step_ms(1, 1), 0);
      sawLiveDuringRecompile = w.wasm_get_dsp_rt_field(1, 4) === 1;
    }
    return origCompile.call(WebAssembly, bytes);
  };
  let reCmpJit;
  try {
    reCmpJit = await compileAndAttachWasmJit(w, { fromCache: true });
  } finally {
    WebAssembly.compile = origCompile;
  }
  assert.equal(sawLiveDuringRecompile, true);
  assert.equal(reCmpJit.attached, true);
  detachWasmJit(w);
  w.wasm_detach_dsp(1);

  // Pure L2-RAM polling self-loop fast-forward parity + pending WB live-in guard
  const pollDat = buildDat([
    encMvk(0x2000, 0, 0),
    encMvkh(0x1180, 0, 0),
    encLdw(0, 0, 1, 0, 0),
    encNop(4),
    encBImmPred(4, 1, 2, 0),
    encNop(5),
  ]);
  const runPoll = async (withJit) => {
    w.wasm_init(0);
    mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
    mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
    mem.set(pollDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, pollDat.length), 1);
    w.wasm_reset(0);
    assert.equal(w.wasm_step_ms(0, 1), 0);
    if (withJit) {
      const res = await compileAndAttachWasmJit(w, { fromCache: true });
      assert.equal(res.attached, true);
    }
    assert.equal(w.wasm_step_ms(0, 2), 0);
    const out = {
      pc: w.wasm_get_dsp_rt_field(0, 7) >>> 0,
      cycLo: w.wasm_get_dsp_rt_field(0, 12) >>> 0,
      cycHi: w.wasm_get_dsp_rt_field(0, 13) >>> 0,
      actLo: w.wasm_get_dsp_rt_field(0, 14) >>> 0,
      actHi: w.wasm_get_dsp_rt_field(0, 15) >>> 0,
      a0: readDspGpr(0),
      a1: readDspGpr(1),
    };
    detachWasmJit(w);
    w.wasm_detach_dsp(0);
    return out;
  };
  assert.deepEqual(await runPoll(true), await runPoll(false));

  const wbPollDat = buildDat([
    encMvk(0x2008, 3, 0),
    encMvkh(0x1180, 3, 0),
    encMvk(0x2000, 2, 0),
    encMvkh(0x1180, 2, 0),
    encStw(3, 2, 0, 0, 0),
    encMvk(1, 4, 0),
    encStw(4, 3, 0, 0, 0),
    encMvk(0x2004, 0, 0),
    encMvkh(0x1180, 0, 0),
    encLdw(2, 0, 0, 0, 0),
    encLdw(0, 0, 1, 0, 0),
    encNop(4),
    encBImmPred(4, 1, 2, 0),
    encNop(5),
    encMvk(0x5555, 5, 0),
    encBImmPred(0, 0, 7, 0),
    encNop(5),
  ]);
  const runWbPoll = async (withJit) => {
    w.wasm_init(0);
    mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
    mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
    mem.set(wbPollDat, w.wasm_dsp_dat_ptr());
    assert.equal(w.wasm_load_dsp_dat(0, wbPollDat.length), 1);
    w.wasm_reset(0);
    if (withJit) {
      const res = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
      assert.equal(res.attached, true);
    }
    assert.equal(w.wasm_step_ms(0, 1), 0);
    const out = {
      pc: w.wasm_get_dsp_rt_field(0, 7) >>> 0,
      a0: readDspGpr(0),
      a1: readDspGpr(1),
      a5: readDspGpr(5),
      actLo: w.wasm_get_dsp_rt_field(0, 14) >>> 0,
    };
    detachWasmJit(w);
    w.wasm_detach_dsp(0);
    return out;
  };
  const wbInterp = await runWbPoll(false);
  const wbJit = await runWbPoll(true);
  assert.equal(wbInterp.a5, 0x5555);
  assert.deepEqual(wbJit, wbInterp);

  // Live JIT inline store watching higher-offset staged code page during hot recompile
  const smcLoopDat = buildDat([
    encMvk(0x0c00, 0, 0),
    encMvkh(0x1180, 0, 0),
    encMvk(0x1234, 1, 0),
    encStw(1, 0, 0, 0, 0),
    encBImmPred(0, 0, 3, 0),
    encNop(5),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(smcLoopDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, smcLoopDat.length), 1);
  w.wasm_reset(0);
  const l2View = new DataView(w.memory.buffer, w.wasm_dsp_l2_ptr(), 0x40000);
  l2View.setUint32(0x0c00, encNop(1), true);
  l2View.setUint32(0x0c04, encBImmPred(0, 0, 0, 0), true);
  l2View.setUint32(0x0c08, encNop(5), true);
  const activeJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
  assert.equal(activeJit.attached, true);
  assert.equal(activeJit.max_code_off, 0x600);
  let liveActiveDuringStep = false;
  let genBefore = 0;
  let genAfter = 0;
  WebAssembly.compile = async (bytes) => {
    genBefore = w.wasm_get_aot_code_gen() >>> 0;
    assert.equal(w.wasm_step_ms(0, 1), 0);
    genAfter = w.wasm_get_aot_code_gen() >>> 0;
    liveActiveDuringStep = w.wasm_get_dsp_rt_field(0, 4) === 1;
    return origCompile.call(WebAssembly, bytes);
  };
  let stagedRes;
  try {
    stagedRes = await compileAndAttachWasmJit(w, { entryPc: 0x11800c00, fromCache: false });
  } finally {
    WebAssembly.compile = origCompile;
  }
  assert.ok(genAfter > genBefore);
  assert.equal(liveActiveDuringStep, true);
  assert.equal(stagedRes.aborted, true);
  assert.equal(stagedRes.reason, "smc-during-compile");
  assert.equal(stagedRes.attached, true);
  detachWasmJit(w);
  w.wasm_detach_dsp(0);

  // C674xWbSlot.port_mask clearing across JIT/interpreter handoff (FaultPipeline #8 regression)
  const wbPortDat = buildDat([
    encMvk(0x0800, 4, 1),
    encMvkh(0x1180, 4, 1),
    encMvk(0x0418, 5, 1),
    encMvkh(0x1180, 5, 1),
    encMvk(0x2000, 2, 0),
    encMvkh(0x1180, 2, 0),
    0x00100362,
    encNop(4),
    encLdw(2, 0, 1, 0, 0),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(wbPortDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, wbPortDat.length), 1);
  w.wasm_reset(0);
  const l2PortView = new DataView(w.memory.buffer, w.wasm_dsp_l2_ptr(), 0x40000);
  l2PortView.setUint32(0x0800, 0x00140362, true);
  l2PortView.setUint32(0x0804, encNop(3), true);
  l2PortView.setUint32(0x0808, encLdw(2, 0, 1, 0, 1), true);
  l2PortView.setUint32(0x080c, encNop(1), true);
  const wbPortJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
  assert.equal(wbPortJit.attached, true);
  assert.equal(w.wasm_step_ms(0, 2), 0, "JIT/interpreter WB ring wrap must not hit FaultPipeline (#8)");
  assert.equal(w.wasm_get_dsp_rt_field(0, 2), 0);
  const cpuDv = new DataView(w.memory.buffer, w.wasm_cpu_ptr());
  const wbOff = w.wasm_offset(15);
  const wbSlotSz = w.wasm_offset(16);
  const wbCntOff = w.wasm_offset(20);
  for (let s = 0; s < 16; s++) {
    const base = wbOff + s * wbSlotSz;
    if (cpuDv.getUint8(base + wbCntOff) === 0) {
      assert.equal(cpuDv.getUint16(base + wbCntOff + 2, true), 0, `slot ${s} port_mask must be 0 when empty`);
    }
  }
  detachWasmJit(w);
  w.wasm_detach_dsp(0);

  // Unaligned 8-byte STNDW spanning a 512-byte boundary (unwatched page 1 -> watched page 2 at 0x400)
  // must invalidate JIT and execute the overwritten instruction at 0x11800400.
  const encStndwByte = (srcPair, base, off) =>
    (((srcPair & 0x1e) << 23) | ((base & 31) << 18) | ((off & 31) << 13) | (1 << 9) | (1 << 8) | (7 << 4) | (5 << 2)) >>> 0;
  const crossPageDat = buildDat([
    encMvk(1, 2, 0),                              // 0x11800400 (page 2): overwritten by STNDW at 0x118003fc!
    encMvk(0x03fc, 4, 0), encMvkh(0x1180, 4, 0),  // A4 = 0x118003fc (last 4 bytes of unwatched page 1)
    encMvk(0x0400, 4, 1), encMvkh(0x1180, 4, 1),  // B4 = 0x11800400 (loop target)
    encMvk(0x1000, 5, 1), encMvkh(0x1180, 5, 1),  // B5 = 0x11801000 (trigger flag)
    encMvk(0, 6, 0),                              // A6 = 0 (low word written to 0x118003fc)
    encMvk(mvk2A2 & 0xffff, 7, 0),                // A7 = MVK 2, A2 (high word written to 0x11800400!)
    encMvkh((mvk2A2 >>> 16) & 0xffff, 7, 0),
    encLdw(5, 0, 1, 1, 0),                        // A1 = *(0x11801000)
    encNop(4),
    ((4 << 29) | encStndwByte(6, 4, 0)) >>> 0,    // [A1] STNDW A7:A6, *+A4(0) -> writes [0x3fc..0x403]
    0x00100362,                                   // B.S2 B4 -> 0x11800400
    encNop(5),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(crossPageDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, crossPageDat.length), 1);
  w.wasm_reset(0);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  assert.equal(readDspGpr(2), 1);
  const crossJit = await compileAndAttachWasmJit(w, { fromCache: true });
  assert.equal(crossJit.attached, true);
  new DataView(w.memory.buffer, w.wasm_dsp_l2_ptr(), 0x40000).setUint32(0x1000, 1, true);
  assert.equal(w.wasm_step_ms(0, 1), 0);
  assert.equal(w.wasm_get_dsp_rt_field(0, 4), 0, "cross-page unaligned STNDW must invalidate active JIT");
  assert.equal(readDspGpr(2), 2, "cross-page unaligned STNDW must execute modified instruction");
  detachWasmJit(w);
  w.wasm_detach_dsp(0);

  // DVS state-write guard fault (0x11833300 with GIE=1) must return BEFORE mutating L2 RAM.
  const dvsStateDat = buildDat([
    encMvk(1, 0, 1),                              // B0 = 1 (GIE = 1)
    encMvcToCtrl(0, 1, 0),                        // MVC B0, CSR (crfDst=1 -> CSR)
    encNop(2),
    encMvk(0x3300, 4, 0), encMvkh(0x1183, 4, 0),  // A4 = 0x11833300 (DSP_ADDR_DVS_STATE_LO)
    encMvk(0x5a5a, 5, 0),                         // A5 = sentinel that MUST NOT reach L2 RAM
    encStw(5, 4, 0, 0, 0),                        // STW A5, *+A4(0) -> trips DVS state-write guard
    0x00000010, encNop(5),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(dvsStateDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, dvsStateDat.length), 1);
  w.wasm_reset(0);
  const dvsStateJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
  assert.equal(dvsStateJit.attached, true);
  assert.equal(w.wasm_step_ms(0, 1), -1, "DVS state-write guard must fault");
  assert.equal(w.wasm_get_dsp_rt_field(0, 6), 4, "expected DVS_STATE_WRITE guard trip (4)");
  assert.equal(w.wasm_read_dsp_l2(0, 0x11833300), 0, "faulting L2 write guard must not mutate protected L2 memory");
  detachWasmJit(w);
  w.wasm_detach_dsp(0);

  // Intra-superblock SMC: STW in packet 2 overwrites packet 3 (MVK 1, A2 -> MVK 2, A2) in the
  // SAME folded superblock; JIT must exit at packet 2's boundary so stale MVK 1 never runs.
  const intraSbDat = buildDat([
    encMvk(0x0414, 0, 1), encMvkh(0x1180, 0, 1),                      // 0..1: B0 = 0x11800414 (packet 5!)
    encMvk(mvk2A2 & 0xffff, 3, 0), encMvkh((mvk2A2 >>> 16) & 0xffff, 3, 0), // 2..3: A3 = MVK 2, A2
    encStw(3, 0, 0, 1, 0),                                            // 4 (0x11800410): STW A3, *+B0(0)
    mvk1A2,                                                           // 5 (0x11800414): overwritten -> MVK 2, A2!
    encAddLImm(0, 2, 8, 0),                                           // 6 (0x11800418): A8 = A2 (captures value!)
    encBImmPred(0, 0, 7, 0),                                          // 7 (0x1180041c): B 0x1180041c (self-spin)
    encNop(5),
  ]);
  w.wasm_init(0);
  mem.set(pair0.mainRom, w.wasm_main_flash_ptr(0));
  mem.set(pair0.panelRom, w.wasm_panel_flash_ptr(0));
  mem.set(intraSbDat, w.wasm_dsp_dat_ptr());
  assert.equal(w.wasm_load_dsp_dat(0, intraSbDat.length), 1);
  w.wasm_reset(0);
  const intraSbJit = await compileAndAttachWasmJit(w, { entryPc: 0x11800400, fromCache: false });
  assert.equal(intraSbJit.attached, true);
  assert.ok(intraSbJit.num_sb_fns >= 1, "expected folded superblock containing STW + overwritten MVK");
  assert.equal(w.wasm_step_ms(0, 1), 0);
  assert.equal(w.wasm_get_dsp_rt_field(0, 4), 0, "intra-superblock SMC must deactivate JIT");
  assert.equal(readDspGpr(2), 2, "overwritten MVK inside folded superblock must run modified instruction");
  assert.equal(readDspGpr(8), 2, "subsequent op must observe modified MVK result (2), not stale (1)");
  detachWasmJit(w);
  w.wasm_detach_dsp(0);
});

test("DSP runtime telemetry, fault formatter, JIT lifecycle controller, and adaptive pacing", async () => {
  assert.equal(DSP_INT5_BUDGET_CYCLES, 122880);
  assert.equal(DSP_FRAME4MS_BUDGET_CYCLES, 1474560);
  assert.equal(DSP_JIT_WARMUP_INT5_FRAMES, 40);

  assert.equal(readDspRtSnapshot({ wasm_get_dsp_rt_field: () => 0 }, 0).attached, false);
  const fields = new Map([
    [0, 1], [1, 0], [2, 0], [3, 1], [4, 1], [5, 1], [6, 0],
    [12, 10_000_000], [13, 0], [14, 2_500_000], [15, 0],
    [16, 7_500_000], [17, 0], [18, 7_500_000], [19, 0],
    [20, 80], [23, 0], [24, 0], [25, 0], [26, 42], [27, 19],
    [29, 0], [30, 0], [34, 620], [35, 1_200_000], [36, 0], [37, 24576], [38, 294912],
  ]);
  const fakeWasm = {
    wasm_get_dsp_rt_field: (_slot, id) => fields.get(id) ?? 0,
    wasm_get_main_status: () => 0,
    wasm_get_panel_status: () => 0,
    wasm_get_main_fault_pc: () => 0,
    wasm_get_panel_fault_pc: () => 0,
  };
  const snap = readDspRtSnapshot(fakeWasm, 1);
  assert.equal(snap.attached, true);
  assert.equal(snap.aotActive, true);
  assert.equal(snap.megpdPct, 75);
  assert.equal(snap.gp1LoadPct, 12);
  assert.equal(snap.int5PeakPct, 20);
  assert.equal(snap.pktCacheCount, 620);

  const poll = readDspJitPollState(fakeWasm, 1);
  assert.deepEqual(poll, {
    attached: true, inReset: false, cpuStatus: 0, aotActive: true, int5Frames: 80, pktCacheCount: 620,
  });

  fields.set(6, 2);
  fields.set(10, 0x1180ac34);
  fields.set(11, 0x62000000);
  assert.match(formatSimFaultMessage(fakeWasm, 1), /DSP EMIFA NOR trip on slot 1.*1180ac34.*62000000/);

  // Controller: unsupported tail calls -> zero compiles
  let compileCalls = 0;
  const unsupportedCtrl = createDspJitController({
    compileFn: async () => { compileCalls++; return { supported: true, attached: true, pkt_count: 100 }; },
    detachFn: () => {},
    supportsTailCallFn: () => false,
  });
  unsupportedCtrl.reset({}, 1);
  assert.equal(unsupportedCtrl.isSupported(), false);
  assert.equal(
    unsupportedCtrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 100, pktCacheCount: 500 }, 1000),
    null,
  );
  assert.equal(compileCalls, 0);

  // Controller: warmup -> attach -> SMC invalidation -> cold-path recompile -> reset abort
  let pendingResolve = null;
  const ctrl = createDspJitController({
    compileFn: async (_w, opts) => {
      compileCalls++;
      if (compileCalls === 3) {
        return await new Promise((resolve) => {
          pendingResolve = () => resolve(
            opts.shouldAbort()
              ? { supported: true, attached: false, aborted: true }
              : { supported: true, attached: true, pkt_count: 800 },
          );
        });
      }
      return { supported: true, attached: true, pkt_count: compileCalls === 1 ? 500 : 600 };
    },
    detachFn: () => {},
    supportsTailCallFn: () => true,
    warmupInt5Frames: 40,
    smcWarmupInt5Frames: 10,
    recompileCacheDelta: 50,
    recompileCooldownMs: 1000,
    maxCompiles: 5,
  });
  ctrl.reset({}, 1);
  assert.equal(ctrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 20, aotActive: false, pktCacheCount: 200 }, 100), null);
  await ctrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 40, aotActive: false, pktCacheCount: 500 }, 200);
  assert.equal(ctrl.isAttached(), true);
  assert.equal(ctrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 45, aotActive: false, pktCacheCount: 510 }, 500), null);
  assert.equal(ctrl.isAttached(), false);
  await ctrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 55, aotActive: false, pktCacheCount: 520 }, 1500);
  assert.equal(ctrl.isAttached(), true);
  const p3 = ctrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 120, aotActive: true, pktCacheCount: 700 }, 3500);
  await Promise.resolve();
  ctrl.reset({}, -1);
  pendingResolve();
  const res3 = await p3;
  assert.equal(res3.aborted, true);
  assert.equal(ctrl.isAttached(), false);

  // Double-buffered hot-swap keeps prior JIT active during recompile
  let dbDetachCalls = 0;
  let dbResolve = null;
  const dbWasm = { wasm_cancel_staged_aot: () => {}, wasm_get_aot_active: () => 1 };
  const dbCtrl = createDspJitController({
    compileFn: async () => new Promise((resolve) => { dbResolve = resolve; }),
    detachFn: () => { dbDetachCalls++; },
    supportsTailCallFn: () => true,
    warmupInt5Frames: 40,
    recompileCacheDelta: 100,
    recompileCooldownMs: 1000,
  });
  dbCtrl.reset(dbWasm, 1);
  const dbP1 = dbCtrl.maybeTrigger(dbWasm, { attached: true, inReset: false, cpuStatus: 0, aotActive: false, int5Frames: 40, pktCacheCount: 400 }, 100);
  await Promise.resolve();
  dbResolve({ supported: true, attached: true, pkt_count: 400 });
  await dbP1;
  const detachesBefore = dbDetachCalls;
  const dbP2 = dbCtrl.maybeTrigger(dbWasm, { attached: true, inReset: false, cpuStatus: 0, aotActive: true, int5Frames: 120, pktCacheCount: 550 }, 5000);
  await Promise.resolve();
  assert.equal(dbCtrl.isCompiling(), true);
  assert.equal(dbCtrl.isAttached(), true);
  assert.equal(dbDetachCalls, detachesBefore);
  dbResolve({ supported: true, attached: true, pkt_count: 550 });
  await dbP2;
  assert.equal(dbCtrl.isAttached(), true);

  // Default monotonic nowMs when omitted still satisfies cooldown on recompile
  let autoClockCompiles = 0;
  const autoClockCtrl = createDspJitController({
    compileFn: async () => ({ supported: true, attached: true, pkt_count: ++autoClockCompiles * 200 }),
    detachFn: () => {},
    supportsTailCallFn: () => true,
    warmupInt5Frames: 1,
    smcWarmupInt5Frames: 1,
    recompileCooldownMs: 1,
  });
  autoClockCtrl.reset({}, 1);
  await autoClockCtrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 2, aotActive: false, pktCacheCount: 200 });
  assert.equal(autoClockCtrl.isAttached(), true);
  assert.equal(autoClockCtrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 3, aotActive: false, pktCacheCount: 200 }), null);
  await new Promise((r) => setTimeout(r, 5));
  await autoClockCtrl.maybeTrigger({}, { attached: true, inReset: false, cpuStatus: 0, int5Frames: 5, aotActive: false, pktCacheCount: 200 });
  assert.equal(autoClockCtrl.isAttached(), true);
  assert.equal(autoClockCompiles, 2);

  // Adaptive step budget
  assert.equal(computeAdaptiveStepBudget({ pendingSimMs: 16.5, msPerSimMs: 0.3, maxFrameWallMs: 14 }).dt, 16);
  const slow = computeAdaptiveStepBudget({ pendingSimMs: 50, msPerSimMs: 5.0, maxFrameWallMs: 14 });
  assert.equal(slow.dt, 2);
  assert.ok(slow.nextPending <= 2);
});
