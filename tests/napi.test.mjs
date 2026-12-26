#!/usr/bin/env node
// Node 24 N-API integration and ABI parity test suite for ft891-sim-napi.

import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import test from "node:test";

const require = createRequire(import.meta.url);
const cliArg =
  process.argv[2] && !process.argv[2].startsWith("-") && process.argv[2].endsWith(".node")
    ? process.argv[2]
    : undefined;
const addonPath = path.resolve(
  cliArg ?? process.env.FT891_SIM_NAPI_PATH ?? "dist/ft891sim.node",
);
const addon = require(addonPath);

const {
  RadioSim,
  abiVersion,
  stateSize,
  OBS_ABI_VERSION,
  OBS_MAX_RULES,
  OBS_HARD_MAX_EVENTS,
  STEP_OK,
  STEP_FAULT,
  STEP_OBS_ERROR,
  OBS_BOARD_MAIN,
  OBS_BOARD_PANEL,
  OBS_BOARD_FRAM,
  OBS_WATCH_WRITE,
  OBS_WATCH_DEST,
  OBS_WATCH_CONTROL_ALL,
  OBS_FRAM_WRITE,
  OBS_FRAM_FLAG_COMMITTED,
  OBS_FRAM_FLAG_BP_BLOCKED,
  LCD_FB_SIZE,
  FRAM_SIZE,
  FLASH_SIZE,
  RAM_BASE,
  RAM_SIZE,
  DSP_L2_BASE,
  MAIN_FLASH_OFFSET,
  PANEL_FLASH_OFFSET,
  MAIN_RAM_OFFSET,
} = addon;

// --- Synthetic H8SX instruction encoders matching crates/ft891-sim-ffi/src/tests.rs ---

function movLImm(reg, val) {
  const op = 0x7a00 | (reg & 7);
  return [
    (op >> 8) & 0xff,
    op & 0xff,
    (val >>> 24) & 0xff,
    (val >>> 16) & 0xff,
    (val >>> 8) & 0xff,
    val & 0xff,
  ];
}

function movBImm(reg, val) {
  return [0xf0 | (reg & 0x0f), val & 0xff];
}

function movBStore32(reg, addr) {
  const op = 0x6aa0 | (reg & 0x0f);
  const a = addr & 0x00ff_ffff;
  return [
    (op >> 8) & 0xff,
    op & 0xff,
    (a >>> 24) & 0xff,
    (a >>> 16) & 0xff,
    (a >>> 8) & 0xff,
    a & 0xff,
  ];
}

function jsr24(addr) {
  const word = (0x5e00_0000 | (addr & 0x00ff_ffff)) >>> 0;
  return [
    (word >>> 24) & 0xff,
    (word >>> 16) & 0xff,
    (word >>> 8) & 0xff,
    word & 0xff,
  ];
}

function rts() {
  return [0x54, 0x70];
}

function sleepInsn() {
  return [0x01, 0x80];
}

function makeFlash(resetPc, chunks) {
  const img = new Uint8Array(FLASH_SIZE);
  img.fill(0xff);
  img[0] = (resetPc >>> 24) & 0xff;
  img[1] = (resetPc >>> 16) & 0xff;
  img[2] = (resetPc >>> 8) & 0xff;
  img[3] = resetPc & 0xff;
  for (const [addr, data] of chunks) {
    img.set(data, addr);
  }
  return img;
}

function idleFlash() {
  const prog = [...movLImm(7, 0x00ff_c000), ...sleepInsn()];
  return makeFlash(0x0000_0200, [[0x0000_0200, prog]]);
}

function emitFramCs(high, wpBit) {
  const val = (high ? 1 : 0) | 0x08 | wpBit;
  return [...movBImm(8, val), ...movBStore32(8, 0x00ff_ff5e)];
}

function emitFramSpiByte(val, wpBit) {
  const out = [];
  for (let bit = 7; bit >= 0; bit--) {
    const mosi = (val >> bit) & 1 ? 0x02 : 0x00;
    out.push(...movBImm(8, wpBit | mosi), ...movBStore32(8, 0x00ff_ff5e));
    out.push(
      ...movBImm(8, 0x08 | wpBit | mosi),
      ...movBStore32(8, 0x00ff_ff5e),
    );
  }
  return out;
}

function writeU32Le(arr, val) {
  arr.push(val & 0xff, (val >>> 8) & 0xff, (val >>> 16) & 0xff, (val >>> 24) & 0xff);
}

function makeMinimalDspDat(entry) {
  const body = [];
  writeU32Le(body, entry);
  writeU32Le(body, 8);
  writeU32Le(body, entry);
  writeU32Le(body, 0x0000_0000); // NOP 1
  writeU32Le(body, 0x0001_e000); // IDLE
  writeU32Le(body, 0);
  const totalLen = 8 + body.length;
  let sum = 0;
  for (const b of body) {
    sum = (sum + b) >>> 0;
  }
  const dat = [];
  writeU32Le(dat, totalLen);
  writeU32Le(dat, sum);
  dat.push(...body);
  return new Uint8Array(dat);
}

test("ABI constants, version, and stateSize match FFI contract", () => {
  assert.equal(abiVersion(), OBS_ABI_VERSION);
  assert.equal(OBS_ABI_VERSION, 1);
  assert.equal(OBS_MAX_RULES, 256);
  assert.equal(OBS_HARD_MAX_EVENTS, 1_048_576);
  assert.equal(STEP_OK, 0);
  assert.equal(STEP_FAULT, -1);
  assert.equal(STEP_OBS_ERROR, -2);
  assert.equal(LCD_FB_SIZE, 960);
  assert.equal(FRAM_SIZE, 32_768);
  assert.equal(FLASH_SIZE, 393_216);
  assert.equal(RAM_SIZE, 40_960);
  assert.equal(stateSize(), 924_829);

  const sim = new RadioSim();
  assert.equal(sim.stateSize(), 924_829);
  sim.close();
});

test("lifecycle close(), Symbol.dispose, and closed-handle error guards", () => {
  const sim = new RadioSim();
  assert.equal(sim.isClosed, false);
  sim.close();
  assert.equal(sim.isClosed, true);
  // close() is idempotent
  sim.close();

  assert.throws(() => sim.reset(), /RadioSim is closed/);
  assert.throws(() => sim.stepMs(1), /RadioSim is closed/);
  assert.throws(() => sim.getStatus(), /RadioSim is closed/);
  assert.throws(() => sim.getLcd(), /RadioSim is closed/);
  assert.throws(() => sim.getFram(), /RadioSim is closed/);
  assert.throws(() => sim.readMainRam(RAM_BASE), /RadioSim is closed/);
  assert.throws(() => sim.readMainRamBytes(RAM_BASE, 4), /RadioSim is closed/);
  assert.throws(() => sim.snapshot(), /RadioSim is closed/);
  assert.throws(() => sim.observerStatus(), /RadioSim is closed/);

  // Explicit resource management (`using` / `[Symbol.dispose]()`)
  let disposedRef;
  {
    using scoped = new RadioSim();
    disposedRef = scoped;
    assert.equal(scoped.isClosed, false);
    assert.equal(scoped.stateSize(), 924_829);
  }
  // Idempotent second dispose and error on post-dispose calls
  disposedRef[Symbol.dispose]();
  assert.throws(() => disposedRef.getStatus(), /disposed/i);
});

test("dual-MCU controls, CAT, owned bulk memory reads, LCD, FRAM, and telemetry", () => {
  const mainProg = [
    ...movLImm(7, 0x00ff_c000),
    ...movBImm(8, 0x8a),
    ...movBStore32(8, 0x00ff_2449),
    ...movBImm(8, 0x42),
    ...movBStore32(8, 0x00ff_244a),
    ...movBImm(8, 0x5c),
    ...movBStore32(8, 0x00ff_f010),
    ...movBImm(8, 0x3a),
    ...movBStore32(8, 0x00ff_e010),
    // SCI2 TX -> DSP mock: poll 0xf0, mode=2, width=9
    ...movBImm(8, 0x20),
    ...movBStore32(8, 0x00ff_ff62),
  ];
  for (const b of [0xf0, 0x31, 0x02, 0x00, 0x34, 0x09, 0x00]) {
    mainProg.push(
      ...movBImm(8, b),
      ...movBStore32(8, 0x00ff_ff63),
      ...movBImm(8, 0x00),
      ...movBStore32(8, 0x00ff_ff64),
    );
  }
  // SCI4 TX -> CAT host output "FA;"
  mainProg.push(...movBImm(8, 0x20), ...movBStore32(8, 0x00ff_fe92));
  for (const b of Buffer.from("FA;", "ascii")) {
    mainProg.push(
      ...movBImm(8, b),
      ...movBStore32(8, 0x00ff_fe93),
      ...movBImm(8, 0x00),
      ...movBStore32(8, 0x00ff_fe94),
    );
  }
  mainProg.push(...sleepInsn());

  const panelProg = [
    ...movLImm(7, 0x00ff_c000),
    ...movBImm(8, 0xa5),
    ...movBStore32(8, 0x00ff_24f6),
    ...movBImm(8, 0x5a),
    ...movBStore32(8, 0x00ff_24f7),
    ...movBImm(8, 0xc7), // TX+RX LEDs + lower bits
    ...movBStore32(8, 0x00ff_fba6),
    ...sleepInsn(),
  ];

  const mainImg = makeFlash(0x0000_0200, [[0x0000_0200, mainProg]]);
  const panelImg = makeFlash(0x0000_0200, [[0x0000_0200, panelProg]]);

  using sim = new RadioSim();
  sim.loadMain(mainImg);
  sim.loadPanel(panelImg);

  // Exercise all control & peripheral setters
  sim.setKey(1, true);
  sim.setKey(1, false);
  sim.turnMainDial(5);
  sim.turnMulti(-2);
  sim.turnEnc3(3);
  sim.setAfPot(0x99);
  sim.setPtt(true);
  sim.setPtt(true, false);
  sim.setCwKey(true, false);
  sim.setCwKey(true, false, false);
  sim.setFc50(true);
  sim.setFc50(true, 120);
  sim.setFc50Load(25, 12, 400);
  sim.setAtas(true, 200_000, 13, 30, true);
  sim.setRfScope(false);
  sim.setWdtTimeout(500, 600);
  sim.setMeters(100, 0x8a, 0x70, 0x10, 0x30, 0x40, 0x22);
  sim.setDvsPlayback(1200, 0b11100);
  sim.setDvsChannel(2, 750, false);

  // FRAM roundtrip + power-on seed
  const framIn = new Uint8Array(FRAM_SIZE).fill(0xff);
  sim.setFram(framIn);
  sim.seedFramPowerOn();
  const framOut = sim.getFram();
  assert.ok(framOut instanceof Uint8Array);
  assert.equal(framOut.length, FRAM_SIZE);
  assert.equal(framOut[0x0008], 0xa5);

  // CAT write accepts both Uint8Array/Buffer and string
  assert.equal(sim.catWrite("ID;"), 3);
  assert.equal(sim.catWrite(Buffer.from("FA;", "ascii")), 3);

  sim.reset();
  assert.equal(sim.stepMs(2), STEP_OK);

  // RAM single-byte & bulk owned reads + I/O shadow
  assert.equal(sim.readMainRam(0x00ff_2449), 0x8a);
  const mainSlice = sim.readMainRamBytes(0x00ff_2449, 2);
  assert.deepEqual([...mainSlice], [0x8a, 0x42]);
  assert.equal(sim.readPanelRam(0x00ff_24f6), 0xa5);
  const panelSlice = sim.readPanelRamBytes(0x00ff_24f6, 2);
  assert.deepEqual([...panelSlice], [0xa5, 0x5a]);
  assert.equal(sim.mainIoShadow(0x00ff_f010), 0x5c);
  assert.equal(sim.mainIoShadow(0x00ff_e010), 0x3a);
  assert.equal(sim.mainIoShadow(0x0000_0000), 0);

  // Reject unreasonable bulk read sizes cleanly
  assert.throws(() => sim.readMainRamBytes(RAM_BASE, 0x1000_0000), /exceeds maximum/);

  // LCD framebuffer
  const lcd = sim.getLcd();
  assert.ok(lcd instanceof Uint8Array);
  assert.equal(lcd.length, LCD_FB_SIZE);
  assert.equal(lcd[0], 0xa5);
  assert.equal(lcd[1], 0x5a);

  // CAT read
  const catOut = sim.catRead(16);
  assert.equal(Buffer.from(catOut).toString("ascii"), "FA;");

  // Telemetry objects
  const status = sim.getStatus();
  assert.equal(status.simMs, 2);
  assert.equal(status.vddDecivolts, 0x8a);
  assert.equal(status.panelLeds, 0xc7);
  assert.equal(status.txLed, true);
  assert.equal(status.rxLed, true);
  assert.equal(status.lcdWriteCount, 2);
  assert.equal(status.fc50Attached, true);
  assert.equal(status.atasAttached, true);
  assert.equal(status.atasOvercurrent, true);
  assert.equal(status.rfScopeEnabled, false);
  assert.ok(status.mainInsns > 0);
  assert.ok(status.panelInsns > 0);

  const dspSum = sim.getDspSummary();
  assert.equal(dspSum.versionMajor, 0x02);
  assert.equal(dspSum.versionMinor, 0x05);
  assert.equal(dspSum.linkReady, true);
  assert.equal(dspSum.rxMode, 2);
  assert.equal(dspSum.widthCode[2], 9);
  assert.equal(dspSum.cmdCount, 2);
  assert.equal(dspSum.pollCount, 1);

  const rxFlt = sim.getRxFilter();
  assert.equal(rxFlt.rebuilds, 1);
  assert.equal(rxFlt.widthOp, 0x34);
  assert.equal(rxFlt.widthCode, 9);

  const dvs = sim.getDvsState();
  assert.equal(dvs.durationMs[0], 1200);
  assert.equal(dvs.durationMs[2], 750);
  assert.equal(dvs.emptyMask, 0b11000);

  const log = sim.getDspLog(4);
  assert.equal(log.length, 2);
  assert.equal(log[0].op, 0x31);
  assert.equal(log[0].arg, 2);
  assert.equal(log[1].op, 0x34);
  assert.equal(log[1].arg, 9);

  const rt = sim.getDspRtStatus();
  assert.equal(rt.attached, false);
  assert.equal(typeof rt.txAudioChecksum, "bigint");

  // Returned buffers are owned copies: closing sim does not invalidate them.
  sim.close();
  assert.equal(lcd[0], 0xa5);
  assert.equal(framOut[0x0008], 0xa5);
  assert.deepEqual([...mainSlice], [0x8a, 0x42]);
});

test("lossless snapshot/restore roundtrip and error guards", () => {
  const mainProg = [
    ...movLImm(7, 0x00ff_c000),
    ...movBImm(8, 0x77),
    ...movBStore32(8, 0x00ff_3000),
    ...sleepInsn(),
  ];
  const mainImg = makeFlash(0x0000_0200, [[0x0000_0200, mainProg]]);
  const panelImg = idleFlash();

  using sim = new RadioSim();
  sim.loadMain(mainImg);
  sim.loadPanel(panelImg);
  sim.reset();
  assert.equal(sim.stepMs(5), STEP_OK);

  const statusBefore = sim.getStatus();
  const snap = sim.snapshot();
  assert.ok(snap instanceof Uint8Array);
  assert.equal(snap.length, stateSize());
  assert.deepEqual(
    snap.subarray(MAIN_FLASH_OFFSET, MAIN_FLASH_OFFSET + FLASH_SIZE),
    mainImg,
  );
  assert.deepEqual(
    snap.subarray(PANEL_FLASH_OFFSET, PANEL_FLASH_OFFSET + FLASH_SIZE),
    panelImg,
  );
  assert.equal(snap[MAIN_RAM_OFFSET + (0x00ff_3000 - RAM_BASE)], 0x77);

  // Mutate and reset
  sim.reset();
  assert.equal(sim.readMainRam(0x00ff_3000), 0x00);

  // Reject wrong length and corrupt magic
  assert.throws(() => sim.restore(snap.subarray(0, snap.length - 1)), /invalid snapshot size/);
  const corrupt = new Uint8Array(snap);
  corrupt[0] ^= 0xff;
  assert.throws(() => sim.restore(corrupt), /invalid or corrupt/);

  // Valid restore produces byte-identical re-snapshot
  sim.restore(snap);
  assert.deepEqual(sim.getStatus(), statusBefore);
  assert.equal(sim.readMainRam(0x00ff_3000), 0x77);
  const snap2 = sim.snapshot();
  assert.deepEqual(snap2, snap);

  // After restore has_executed is true, so observerEnable must fail
  assert.throws(() => sim.observerEnable([]), /failed to enable observer/);
});

test("observer rules, CPU/FRAM capture, drain, overflow, fault, and checkpoint provenance", () => {
  const entry = 0x0000_0200;
  const helper = 0x0000_2000;

  const mainCode = [
    ...movLImm(7, 0x00ff_c000),
    ...jsr24(helper),
    // Blocked FRAM write while BP=11
    ...emitFramCs(false, 0x04),
    ...emitFramSpiByte(0x02, 0x04),
    ...emitFramSpiByte(0x02, 0x04),
    ...emitFramSpiByte(0x00, 0x04),
    ...emitFramSpiByte(0x5a, 0x04),
    ...emitFramCs(true, 0x04),
    // Unlock + committed FRAM write
    ...emitFramCs(false, 0x04),
    ...emitFramSpiByte(0x06, 0x04),
    ...emitFramSpiByte(0x01, 0x04),
    ...emitFramSpiByte(0x00, 0x04),
    ...emitFramCs(true, 0x04),
    ...emitFramCs(false, 0x04),
    ...emitFramSpiByte(0x02, 0x04),
    ...emitFramSpiByte(0x02, 0x04),
    ...emitFramSpiByte(0x00, 0x04),
    ...emitFramSpiByte(0x5a, 0x04),
    ...emitFramCs(true, 0x04),
    ...sleepInsn(),
  ];

  const helperCode = [
    ...movBImm(8, 0x11),
    ...movBStore32(8, 0x00ff_3000),
    ...movBImm(8, 0x22),
    ...movBStore32(8, 0x00ff_3001),
    ...rts(),
  ];

  const panelCode = [
    ...movLImm(7, 0x00ff_c000),
    ...movBImm(8, 0xaa),
    ...movBStore32(8, 0x00ff_24f6),
    ...sleepInsn(),
  ];

  const mainImg = makeFlash(entry, [
    [entry, mainCode],
    [helper, helperCode],
  ]);
  const panelImg = makeFlash(entry, [[entry, panelCode]]);

  // Capture an unobserved same-image snapshot for provenance rejection check
  let unobservedSnap;
  {
    using other = new RadioSim();
    other.loadMain(mainImg);
    other.loadPanel(panelImg);
    other.reset();
    assert.equal(other.stepMs(1), STEP_OK);
    unobservedSnap = other.snapshot();
  }

  using sim = new RadioSim();
  sim.loadMain(mainImg);
  sim.loadPanel(panelImg);
  sim.reset();

  // Reject invalid rule
  assert.throws(
    () => sim.observerEnable([{ board: 0, flags: OBS_WATCH_DEST | OBS_WATCH_WRITE, lo: 0, hi: 4 }]),
    /failed to enable observer/,
  );

  // Checkpoint rejected while observer is disabled
  assert.throws(() => sim.observerSnapshotCheckpoint(), /observer must be enabled/);

  const rules = [
    {
      board: OBS_BOARD_MAIN,
      flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
      lo: 0x00ff_3000,
      hi: 0x00ff_3004,
    },
    { board: OBS_BOARD_MAIN, flags: OBS_WATCH_CONTROL_ALL },
    {
      board: OBS_BOARD_PANEL,
      flags: OBS_WATCH_DEST | OBS_WATCH_WRITE,
      lo: 0x00ff_24f6,
      hi: 0x00ff_24f8,
    },
  ];
  sim.observerEnable(rules, 256, true);

  // Unobserved same-image snapshot must be rejected for missing provenance
  assert.throws(
    () => sim.observerRestoreCheckpoint(unobservedSnap),
    /provenance|mismatch/i,
  );

  // Capture cold-boot observed checkpoint
  const ckpt = sim.observerSnapshotCheckpoint();
  assert.equal(ckpt.length, stateSize());

  // Immediate in-place MAIN RAM edit is accepted and advances epoch to 2
  const ramEdited = new Uint8Array(ckpt);
  ramEdited[MAIN_RAM_OFFSET + (0x00ff_3500 - RAM_BASE)] = 0xde;
  sim.observerRestoreCheckpoint(ramEdited);
  assert.equal(sim.readMainRam(0x00ff_3500), 0xde);
  assert.equal(sim.observerStatus().epoch, 2);

  // Non-RAM edit is rejected
  const nonRamEdited = new Uint8Array(ckpt);
  nonRamEdited[MAIN_RAM_OFFSET + RAM_SIZE] ^= 0xff;
  assert.throws(() => sim.observerRestoreCheckpoint(nonRamEdited), /provenance|mismatch/i);

  // Step and drain events in chronological order
  assert.equal(sim.stepMs(2), STEP_OK);
  const ost = sim.observerStatus();
  assert.equal(ost.enabled, true);
  assert.equal(ost.framEnabled, true);
  assert.equal(ost.overflow, false);
  assert.equal(ost.epoch, 2);
  assert.equal(ost.dropped, 0);
  assert.ok(ost.buffered >= 9);

  const part1 = sim.observerDrain(3);
  assert.equal(part1.length, 3);
  const part2 = sim.observerDrain();
  const all = [...part1, ...part2];
  assert.equal(all.length, ost.emitted);
  all.forEach((ev, idx) => {
    assert.equal(ev.seq, idx);
    assert.equal(ev.epoch, 2);
    assert.equal(ev.er.length, 8);
  });

  assert.ok(
    all.some((e) => e.board === OBS_BOARD_MAIN && e.addr === 0x00ff_3000 && e.value === 0x11),
  );
  assert.ok(
    all.some((e) => e.board === OBS_BOARD_PANEL && e.addr === 0x00ff_24f6 && e.value === 0xaa),
  );
  assert.ok(
    all.some(
      (e) =>
        e.board === OBS_BOARD_FRAM &&
        e.kind === OBS_FRAM_WRITE &&
        e.addr === 0x0200 &&
        (e.flags & OBS_FRAM_FLAG_BP_BLOCKED) !== 0 &&
        (e.flags & OBS_FRAM_FLAG_COMMITTED) === 0,
    ),
  );
  assert.ok(
    all.some(
      (e) =>
        e.board === OBS_BOARD_FRAM &&
        e.kind === OBS_FRAM_WRITE &&
        e.addr === 0x0200 &&
        e.value === 0x5a &&
        (e.flags & OBS_FRAM_FLAG_COMMITTED) !== 0,
    ),
  );

  // Plain restore rejected while observing
  assert.throws(() => sim.restore(ckpt), /observer error/);

  // Original cold-boot checkpoint restores cleanly and advances epoch to 3
  sim.observerRestoreCheckpoint(ckpt);
  assert.equal(sim.observerStatus().epoch, 3);
  assert.equal(sim.readMainRam(0x00ff_3000), 0x00);

  // Overflow triggers STEP_OBS_ERROR (-2)
  sim.observerDisable();
  sim.reset();
  sim.observerEnable([rules[0]], 1, false);
  assert.equal(sim.stepMs(1), STEP_OBS_ERROR);
  assert.equal(sim.observerStatus().overflow, true);

  // CPU fault still returns STEP_FAULT (-1), not STEP_OBS_ERROR (-2)
  const faultImg = makeFlash(0x0000_0200, [[0x0000_0200, [0x00, 0x01]]]);
  using faultSim = new RadioSim();
  faultSim.loadMain(faultImg);
  faultSim.loadPanel(panelImg);
  faultSim.reset();
  faultSim.observerEnable([rules[0]], 16, false);
  assert.equal(faultSim.stepMs(1), STEP_FAULT);
});

test("Tri-MCU DSP loading, options, PCM audio, L2/DVS NOR reads, and detach", () => {
  const idle = idleFlash();
  using sim = new RadioSim();
  sim.loadMain(idle);
  sim.loadPanel(idle);
  sim.reset();

  const dualSnap = sim.snapshot();
  const entry = DSP_L2_BASE + 0x400;
  const dat = makeMinimalDspDat(entry);

  sim.loadDspDat(dat);
  const l2Bytes = sim.readDspL2(entry + 4, 4);
  assert.deepEqual([...l2Bytes], [0x00, 0xe0, 0x01, 0x00]);
  assert.equal(sim.readDspL2Byte(entry + 5), 0xe0);

  let rt = sim.getDspRtStatus();
  assert.equal(rt.attached, true);
  assert.equal(rt.pc, entry);
  assert.equal(rt.dvsFlashGuard, true);

  // Snapshot/restore rejected while DSP is attached
  assert.throws(() => sim.snapshot(), /Tri-MCU snapshots/);
  assert.throws(() => sim.restore(dualSnap), /Tri-MCU snapshot restore/);

  // Partial options update enables DVS NOR flash and overrun guard
  sim.setDspOptions({ allowDvsFlash: true, failOnOverrun: true });
  rt = sim.getDspRtStatus();
  assert.equal(rt.dvsFlashGuard, false);

  const nor = sim.readDspDvsNor(0x6018_0000, 4);
  assert.deepEqual([...nor], [0xff, 0xff, 0xff, 0xff]);
  assert.equal(sim.readDspDvsNor(0x6000_0000, 4).length, 0);

  // Audio PCM injection/capture validation
  assert.throws(
    () => sim.setDspAudioRxPcm(new Int32Array([1, 2, 3])),
    /even number/,
  );
  sim.setDspAudioRxPcm(new Int32Array([100, -100, 200, -200]));
  sim.setDspAudioTxCapture(true);
  const txPcm = sim.drainDspAudioTxPcm();
  assert.ok(txPcm instanceof Int32Array);
  assert.equal(txPcm.length, 0);
  sim.setDspAudioRxPcm(null);
  sim.setDspAudioTxCapture(false);

  // Toggle AOT off and detach DSP
  sim.setDspOptions({ enableAot: false });
  sim.detachDsp();
  assert.equal(sim.getDspRtStatus().attached, false);

  // Snapshots work again once detached
  assert.equal(sim.snapshot().length, stateSize());
  sim.restore(dualSnap);

  // Invalid .dat load while detached preserves detached dual-MCU mode
  assert.throws(
    () => sim.loadDspDat(new Uint8Array([0xde, 0xad, 0xbe, 0xef])),
    /invalid or corrupt/,
  );
  assert.equal(sim.getDspRtStatus().attached, false);

  // Raw bin load + auto-detect loadDsp
  sim.loadDspBin(new Uint8Array(16), DSP_L2_BASE);
  assert.equal(sim.getDspRtStatus().attached, true);
  sim.detachDsp();
  sim.loadDsp(dat);
  assert.equal(sim.getDspRtStatus().attached, true);
});

test("RadioSim setCatBaudAccurate toggles baud-accurate CAT UART pacing and survives snapshot/restore", () => {
  const sim = new RadioSim(idleFlash(), idleFlash());
  assert.equal(sim.catBaudAccurate(), false);
  sim.setCatBaudAccurate(true);
  assert.equal(sim.catBaudAccurate(), true);
  assert.ok(sim.catBaudRateBps() > 0);
  const snap = sim.snapshot();
  sim.setCatBaudAccurate(false);
  assert.equal(sim.catBaudAccurate(), false);
  sim.restore(snap);
  assert.equal(sim.catBaudAccurate(), true);
  sim.close();
});
