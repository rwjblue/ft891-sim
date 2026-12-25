import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/** Absolute filesystem path to the bundled freestanding `ft891sim.wasm` binary. */
export const WASM_PATH = fileURLToPath(new URL("./wasm/ft891sim.wasm", import.meta.url));

/** Read the bundled `ft891sim.wasm` bytes from disk. */
export function readWasmBytes() {
  return readFileSync(WASM_PATH);
}
