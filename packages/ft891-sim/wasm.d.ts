/** Absolute filesystem path to the bundled freestanding `ft891sim.wasm` binary. */
export declare const WASM_PATH: string;

/** Absolute filesystem path to the bundled zero-import browser C674x WASM JIT & runtime module. */
export declare const JIT_PATH: string;

/** Read the bundled `ft891sim.wasm` bytes from disk. */
export declare function readWasmBytes(): Buffer;

/** Read the bundled `c674x_wasm_jit.js` UTF-8 module source from disk. */
export declare function readJitSource(): string;
