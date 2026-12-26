export declare const JIT_MODULE_URL: string;
export declare const WASM_TAIL_CALL_PROBE: Uint8Array;
export declare const DSP_INT5_BUDGET_CYCLES: number;
export declare const DSP_FRAME4MS_BUDGET_CYCLES: number;
export declare const DSP_JIT_WARMUP_INT5_FRAMES: number;

export interface CompileWasmJitOptions {
  entryPc?: number;
  fromCache?: boolean;
  counters?: boolean;
  minSbCyc?: number;
  shouldAbort?: (() => boolean) | null;
}

export interface CompileWasmJitResult {
  supported: boolean;
  attached: boolean;
  aborted?: boolean;
  fallback?: string;
  reason?: string;
  from_cache?: boolean;
  pkt_count?: number;
  num_sb_fns?: number;
  num_gen_chunks?: number;
  sploop_count?: number;
  scalar_sploops?: number;
  phased_sploops?: number;
  max_code_off?: number;
  jit_wasm_bytes?: number;
  discover_ms?: number;
  emit_ms?: number;
  compile_ms?: number;
  instantiate_ms?: number;
  total_jit_startup_ms?: number;
}

export interface DspJitPollState {
  attached: boolean;
  inReset?: boolean;
  cpuStatus?: number;
  aotActive?: boolean;
  int5Frames?: number;
  pktCacheCount?: number;
}

export interface DspRtSnapshot {
  attached: boolean;
  inReset?: boolean;
  cpuStatus?: number;
  reachedMain?: boolean;
  aotActive?: boolean;
  dvsFlashGuard?: boolean;
  dvsGuardTrip?: number;
  dvsGuardTripName?: string;
  pc?: number;
  faultPc?: number;
  faultAddr?: number;
  dvsGuardPc?: number;
  dvsGuardAddr?: number;
  totalCycles?: number;
  activeCycles?: number;
  idleCycles?: number;
  megpdSleepCycles?: number;
  int5Frames?: number;
  audioFramesPublished?: number;
  audioFramesConsumed?: number;
  audioFrameOverruns?: number;
  emifaWrites?: number;
  emifaSblFaults?: number;
  uartRxCount?: number;
  uartTxCount?: number;
  spi1Transfers?: number;
  int5Overruns?: number;
  frame4msOverruns?: number;
  txAudioBlocks?: number;
  pktCacheCount?: number;
  gp1_1HighCycles?: number;
  gp1_0HighCycles?: number;
  int5CyclesMax?: number;
  frame4msActiveMax?: number;
  megpdPct?: number;
  activePct?: number;
  gp1LoadPct?: number;
  int5PeakPct?: number;
  frame4msPeakPct?: number;
  totalOverruns?: number;
}

export interface DspJitControllerStatus {
  slot: number;
  supported: boolean;
  compiling: boolean;
  attached: boolean;
  compileCount: number;
  compiledPktCount: number;
  lastResult: CompileWasmJitResult | null;
  lastError: string | null;
}

export interface DspJitControllerOptions {
  compileFn?: (wasm: Record<string, unknown>, opts?: CompileWasmJitOptions) => Promise<CompileWasmJitResult>;
  detachFn?: (wasm: Record<string, unknown>) => void;
  supportsTailCallFn?: () => boolean;
  warmupInt5Frames?: number;
  smcWarmupInt5Frames?: number;
  recompileCacheDelta?: number;
  recompileCooldownMs?: number;
  maxCompiles?: number;
  onStateChange?: ((status: DspJitControllerStatus) => void) | null;
}

export interface DspJitController {
  reset(wasm?: Record<string, unknown> | null, nextSlot?: number): void;
  maybeTrigger(wasm: Record<string, unknown>, rt: DspJitPollState | DspRtSnapshot, nowMs?: number): Promise<CompileWasmJitResult | null> | null;
  status(): DspJitControllerStatus;
  readonly slot: number;
  readonly inFlight: Promise<CompileWasmJitResult | null> | null;
  isAttached(): boolean;
  isCompiling(): boolean;
  isSupported(): boolean;
}

export interface AdaptiveStepBudgetOptions {
  pendingSimMs?: number;
  msPerSimMs?: number;
  maxFrameWallMs?: number;
  maxSimMsPerFrame?: number;
}

export interface AdaptiveStepBudgetResult {
  dt: number;
  simCap: number;
  nextPending: number;
}

export declare function supportsWasmTailCall(): boolean;
export declare function detachWasmJit(mainExports: Record<string, unknown> | null | undefined): void;
export declare function compileAndAttachWasmJit(
  mainExports: Record<string, unknown>,
  options?: CompileWasmJitOptions,
): Promise<CompileWasmJitResult>;
export declare function readDspJitPollState(wasm: Record<string, unknown>, slot: number): DspJitPollState;
export declare function readDspRtSnapshot(wasm: Record<string, unknown>, slot: number): DspRtSnapshot;
export declare function formatSimFaultMessage(wasm: Record<string, unknown>, slot: number): string;
export declare function createDspJitController(options?: DspJitControllerOptions): DspJitController;
export declare function computeAdaptiveStepBudget(options?: AdaptiveStepBudgetOptions): AdaptiveStepBudgetResult;
