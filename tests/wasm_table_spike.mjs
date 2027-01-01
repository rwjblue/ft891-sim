#!/usr/bin/env node
// Smoke test: verify that freestanding `ft891sim.wasm` linked with
// `-C link-arg=--export-table` exposes `__indirect_function_table` and allows
// zero-JS-crossing hot-patching of `wasm_get_aot_slot()` with a dynamically
// compiled WebAssembly JIT function.

import assert from "node:assert/strict";
import fs from "node:fs";

const wasmPath = process.argv[2] ?? "dist/ft891sim.wasm";
const bytes = fs.readFileSync(wasmPath);

const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;

assert.ok(
  ex.__indirect_function_table instanceof WebAssembly.Table,
  "expected exported __indirect_function_table"
);
assert.equal(typeof ex.wasm_get_aot_slot, "function");
assert.equal(typeof ex.wasm_enable_aot, "function");
assert.equal(typeof ex.wasm_call_aot_spike, "function");
assert.equal(typeof ex.wasm_set_rem_adc, "function");
assert.equal(typeof ex.wasm_rem_adc, "function");

ex.wasm_init(0);
assert.equal(ex.wasm_rem_adc(0), 0);
ex.wasm_set_rem_adc(0, 0x6b);
assert.equal(ex.wasm_rem_adc(0), 0x6b);
ex.wasm_set_rem_adc(0, 0);
assert.equal(ex.wasm_rem_adc(0), 0);

const slot = ex.wasm_get_aot_slot() >>> 0;
assert.ok(slot > 0, `expected non-zero indirect table slot, got ${slot}`);

// Disabled returns -2; enabled with unpatched stub returns -1.
assert.equal(ex.wasm_call_aot_spike(41n), -2);
ex.wasm_enable_aot(1);
assert.equal(ex.wasm_call_aot_spike(41n), -1);

// Dynamically emit a minimal WASM module exporting:
//   (func (export "aot_run") (param i32 i64) (result i32)
//     (i32.add (i32.wrap_i64 (local.get 1)) (i32.const 1)))
const jitBytes = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
  0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7e, 0x01, 0x7f, // type 0: (i32, i64) -> i32
  0x03, 0x02, 0x01, 0x00, // func 0: type 0
  0x07, 0x0b, 0x01, 0x07, 0x61, 0x6f, 0x74, 0x5f, 0x72, 0x75, 0x6e, 0x00, 0x00, // export "aot_run"
  0x0a, 0x0a, 0x01, 0x08, 0x00,
  0x20, 0x01, // local.get 1 (i64)
  0xa7,       // i32.wrap_i64
  0x41, 0x01, // i32.const 1
  0x6a,       // i32.add
  0x0b,       // end
]);

const { instance: jitInst } = await WebAssembly.instantiate(jitBytes, {});
ex.__indirect_function_table.set(slot, jitInst.exports.aot_run);

// Now calling into Rust WASM dispatches directly into the dynamically compiled
// JIT function via call_indirect with zero JS crossings.
assert.equal(ex.wasm_call_aot_spike(41n), 42);
assert.equal(ex.wasm_call_aot_spike(999n), 1000);

// Disabling still bypasses the patched slot cleanly.
ex.wasm_enable_aot(0);
assert.equal(ex.wasm_call_aot_spike(41n), -2);

console.log(
  `WASM indirect-table spike PASS: size=${bytes.length} bytes, aot_slot=${slot}`
);
