export * from "../../crates/ft891-sim-napi/index.js";
export { WASM_PATH, JIT_PATH, readWasmBytes, readJitSource } from "./wasm.js";

export type CliBinaryName =
  | "h8sx-elf-run"
  | "c674x-run"
  | "c674x-call"
  | "ft891-tui"
  | "ft891-rig";

export declare const PLATFORM_PACKAGES: Readonly<Record<string, string>>;
export declare const CLI_BINARIES: readonly CliBinaryName[];

export declare function resolvePlatformPackage(
  platform?: NodeJS.Platform,
  arch?: string,
): string | null;

export declare function loadNativeAddon(overridePath?: string): typeof import("../../crates/ft891-sim-napi/index.js");

export declare function getBinaryPath(name: CliBinaryName, overrideDir?: string): string;
