import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** Absolute filesystem path to the bundled freestanding `ft891sim.wasm` binary. */
export const WASM_PATH = fileURLToPath(new URL("./wasm/ft891sim.wasm", import.meta.url));

/** Absolute filesystem path to the bundled zero-import browser C674x WASM JIT & runtime module. */
export const JIT_PATH = fileURLToPath(new URL("./c674x_wasm_jit.js", import.meta.url));

/** Read the bundled `ft891sim.wasm` bytes from disk. */
export function readWasmBytes() {
  return readFileSync(WASM_PATH);
}

/** Read the bundled `c674x_wasm_jit.js` UTF-8 module source from disk. */
export function readJitSource() {
  return readFileSync(JIT_PATH, "utf8");
}
