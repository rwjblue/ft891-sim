import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

export { WASM_PATH, JIT_PATH, readWasmBytes, readJitSource } from "./wasm.mjs";

const require = createRequire(import.meta.url);

/** Map of supported `<process.platform>-<process.arch>` keys to npm platform packages. */
export const PLATFORM_PACKAGES = Object.freeze({
  "darwin-arm64": "@rwjblue/ft891-sim-darwin-arm64",
  "darwin-x64": "@rwjblue/ft891-sim-darwin-x64",
  "linux-x64": "@rwjblue/ft891-sim-linux-x64-gnu",
  "linux-arm64": "@rwjblue/ft891-sim-linux-arm64-gnu",
  "win32-x64": "@rwjblue/ft891-sim-win32-x64-msvc",
});

/** Native CLI binary names bundled inside each platform package's `bin/` directory. */
export const CLI_BINARIES = Object.freeze([
  "h8sx-elf-run",
  "c674x-run",
  "c674x-call",
  "ft891-tui",
  "ft891-rig",
]);

/** Resolve the platform optionalDependency package name for a given Node platform & arch. */
export function resolvePlatformPackage(
  platform = process.platform,
  arch = process.arch,
) {
  return PLATFORM_PACKAGES[`${platform}-${arch}`] ?? null;
}

function resolvePlatformPackageDir(platform = process.platform, arch = process.arch) {
  const pkgName = resolvePlatformPackage(platform, arch);
  if (!pkgName) {
    throw new Error(
      `Unsupported platform for @rwjblue/ft891-sim native binaries: ${platform}-${arch} ` +
        `(supported: ${Object.keys(PLATFORM_PACKAGES).join(", ")})`,
    );
  }
  try {
    return path.dirname(require.resolve(`${pkgName}/package.json`));
  } catch (err) {
    throw new Error(
      `Missing optional platform package ${pkgName} for ${platform}-${arch}. ` +
        `Reinstall without --omit=optional or set FT891_SIM_NAPI_PATH to a local ft891sim.node build.`,
      { cause: err },
    );
  }
}

/** Load the native `ft891sim.node` N-API addon (respecting `FT891_SIM_NAPI_PATH`). */
export function loadNativeAddon(overridePath = process.env.FT891_SIM_NAPI_PATH) {
  if (overridePath) {
    return require(path.resolve(overridePath));
  }
  const dir = resolvePlatformPackageDir();
  const addonPath = path.join(dir, "ft891sim.node");
  if (!existsSync(addonPath)) {
    throw new Error(`Platform package at ${dir} is missing ft891sim.node`);
  }
  return require(addonPath);
}

/** Resolve the absolute path to a bundled native CLI executable (respecting `FT891_SIM_BIN_DIR`). */
export function getBinaryPath(name, overrideDir = process.env.FT891_SIM_BIN_DIR) {
  if (!CLI_BINARIES.includes(name)) {
    throw new Error(
      `Unknown ft891-sim binary ${JSON.stringify(name)} (expected one of: ${CLI_BINARIES.join(", ")})`,
    );
  }
  const suffix = process.platform === "win32" ? ".exe" : "";
  if (overrideDir) {
    const candidate = path.join(path.resolve(overrideDir), `${name}${suffix}`);
    if (!existsSync(candidate)) {
      throw new Error(`FT891_SIM_BIN_DIR override missing binary: ${candidate}`);
    }
    return candidate;
  }
  const dir = resolvePlatformPackageDir();
  const binPath = path.join(dir, "bin", `${name}${suffix}`);
  if (!existsSync(binPath)) {
    throw new Error(`Platform package at ${dir} is missing bin/${name}${suffix}`);
  }
  return binPath;
}

const native = loadNativeAddon();

export const {
  OBS_ABI_VERSION,
  OBS_MAX_RULES,
  OBS_HARD_MAX_EVENTS,
  STEP_OK,
  STEP_FAULT,
  STEP_OBS_ERROR,
  OBS_BOARD_MAIN,
  OBS_BOARD_PANEL,
  OBS_BOARD_FRAM,
  OBS_WATCH_READ,
  OBS_WATCH_WRITE,
  OBS_WATCH_VECTOR,
  OBS_WATCH_EXC,
  OBS_WATCH_CONTROL,
  OBS_WATCH_ORIGIN,
  OBS_WATCH_DEST,
  OBS_WATCH_CONTROL_ALL,
  OBS_FLAG_HAS_REGS,
  OBS_FLAG_DELAY_SLOT,
  OBS_FRAM_WREN,
  OBS_FRAM_WRDI,
  OBS_FRAM_RDSR,
  OBS_FRAM_WRSR,
  OBS_FRAM_READ,
  OBS_FRAM_WRITE,
  OBS_FRAM_UNKNOWN_CMD,
  OBS_FRAM_INCOMPLETE,
  OBS_FRAM_FLAG_COMMITTED,
  OBS_FRAM_FLAG_WP_HIGH,
  OBS_FRAM_FLAG_WEL_SET,
  OBS_FRAM_FLAG_BP_BLOCKED,
  OBS_FRAM_FLAG_PARTIAL,
  OBS_FRAM_FLAG_AMBIGUOUS,
  OBS_FRAM_FLAG_IN_IRQ,
  LCD_WIDTH,
  LCD_HEIGHT,
  LCD_FB_SIZE,
  FRAM_SIZE,
  FLASH_SIZE,
  RAM_BASE,
  RAM_SIZE,
  DSP_L2_BASE,
  DSP_L2_SIZE,
  MAIN_FLASH_OFFSET,
  PANEL_FLASH_OFFSET,
  MAIN_RAM_OFFSET,
  MAIN_IO_EXT_OFFSET,
  MAIN_IO_OFFSET,
  abiVersion,
  stateSize,
  renderLcdPng,
  renderLcdStripPng,
  RadioSim,
} = native;
