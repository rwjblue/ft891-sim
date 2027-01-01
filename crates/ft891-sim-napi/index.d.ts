export declare const OBS_ABI_VERSION: number;
export declare const OBS_MAX_RULES: number;
export declare const OBS_HARD_MAX_EVENTS: number;

export declare const STEP_OK: number;
export declare const STEP_FAULT: number;
export declare const STEP_OBS_ERROR: number;

export declare const OBS_BOARD_MAIN: number;
export declare const OBS_BOARD_PANEL: number;
export declare const OBS_BOARD_FRAM: number;

export declare const OBS_WATCH_READ: number;
export declare const OBS_WATCH_WRITE: number;
export declare const OBS_WATCH_VECTOR: number;
export declare const OBS_WATCH_EXC: number;
export declare const OBS_WATCH_CONTROL: number;
export declare const OBS_WATCH_ORIGIN: number;
export declare const OBS_WATCH_DEST: number;
export declare const OBS_WATCH_CONTROL_ALL: number;

export declare const OBS_FLAG_HAS_REGS: number;
export declare const OBS_FLAG_DELAY_SLOT: number;

export declare const OBS_FRAM_WREN: number;
export declare const OBS_FRAM_WRDI: number;
export declare const OBS_FRAM_RDSR: number;
export declare const OBS_FRAM_WRSR: number;
export declare const OBS_FRAM_READ: number;
export declare const OBS_FRAM_WRITE: number;
export declare const OBS_FRAM_UNKNOWN_CMD: number;
export declare const OBS_FRAM_INCOMPLETE: number;

export declare const OBS_FRAM_FLAG_COMMITTED: number;
export declare const OBS_FRAM_FLAG_WP_HIGH: number;
export declare const OBS_FRAM_FLAG_WEL_SET: number;
export declare const OBS_FRAM_FLAG_BP_BLOCKED: number;
export declare const OBS_FRAM_FLAG_PARTIAL: number;
export declare const OBS_FRAM_FLAG_AMBIGUOUS: number;
export declare const OBS_FRAM_FLAG_IN_IRQ: number;

export declare const LCD_WIDTH: number;
export declare const LCD_HEIGHT: number;
export declare const LCD_FB_SIZE: number;
export declare const FRAM_SIZE: number;
export declare const FLASH_SIZE: number;
export declare const RAM_BASE: number;
export declare const RAM_SIZE: number;
export declare const DSP_L2_BASE: number;
export declare const DSP_L2_SIZE: number;

export declare const MAIN_FLASH_OFFSET: number;
export declare const PANEL_FLASH_OFFSET: number;
export declare const MAIN_RAM_OFFSET: number;
export declare const MAIN_IO_EXT_OFFSET: number;
export declare const MAIN_IO_OFFSET: number;

export declare function abiVersion(): number;
export declare function stateSize(): number;

export type LcdTheme = "monochrome" | "monochrome-dim" | "monochrome-off" | "amber";
export type LcdStripLayout = "vertical" | "horizontal";

export interface JsLcdPngOptions {
  scale?: number;
  bezel?: boolean;
  theme?: LcdTheme;
  label?: string;
}

export interface JsLcdStripFrame {
  fb: Uint8Array;
  label?: string;
  theme?: LcdTheme;
}

export interface JsLcdStripOptions {
  scale?: number;
  bezel?: boolean;
  theme?: LcdTheme;
  layout?: LcdStripLayout;
  gap?: number;
}

export declare function renderLcdPng(fb: Uint8Array, options?: JsLcdPngOptions | null): Buffer;
export declare function renderLcdStripPng(
  frames: Array<JsLcdStripFrame>,
  options?: JsLcdStripOptions | null,
): Buffer;

export interface JsDspOptions {
  enableAot?: boolean;
  allowDvsFlash?: boolean;
  failOnOverrun?: boolean;
}

export interface JsSimStatus {
  simMs: number;
  mainPc: number;
  panelPc: number;
  mainFaultPc: number;
  panelFaultPc: number;
  mainFaultWord: number;
  panelFaultWord: number;
  mainStatus: number;
  panelStatus: number;
  panelLeds: number;
  txLed: boolean;
  rxLed: boolean;
  vddDecivolts: number;
  lcdWriteCount: number;
  framReadCount: number;
  framWriteCount: number;
  sci5TxTotal: number;
  sci4PanelTxTotal: number;
  mainInsns: number;
  panelInsns: number;
  mainWdtKicks: number;
  panelWdtKicks: number;
  mainWdtMaxGapMs: number;
  panelWdtMaxGapMs: number;
  mainWdtOverflows: number;
  panelWdtOverflows: number;
  fc50CmdCount: number;
  mainWdtEnabled: boolean;
  panelWdtEnabled: boolean;
  fc50Attached: boolean;
  fc50WaitActive: boolean;
  sidetoneHz: number;
  rfScopeEnabled: boolean;
  fc50Matched: boolean;
  fc50Bypassed: boolean;
  fc50Swr10: number;
  fc50MemCount: number;
  fc50TuneCount: number;
  atasAttached: boolean;
  atasMotorDir: number;
  atasPosUm: number;
  atasTargetUm: number;
  atasSwr10: number;
  atasOvercurrent: boolean;
  atasMoveMs: number;
}

export interface JsDspSummary {
  versionMajor: number;
  versionMinor: number;
  linkReady: boolean;
  txActive: boolean;
  rxMode: number;
  txMode: number;
  agcEnable: boolean;
  agcMode: number;
  widthCode: Array<number>;
  rxIfShift: number;
  txIfShift: number;
  cwPitch10hz: number;
  dnrLevel: number;
  autoNotch: number;
  manualNotch: number;
  contourFreq: number;
  contourLevel: number;
  contourWidth: number;
  apf: number;
  nbCfg: number;
  nbLevel: number;
  txProcLevel: number;
  cmdCount: number;
  pollCount: number;
}

export interface JsRxFilter {
  rebuilds: number;
  widthOp: number;
  widthCode: number;
}

export interface JsDvsState {
  mode: number;
  activeCh: number;
  emptyMask: number;
  elapsedMs: number;
  remainingMs: number;
  eventSeq: number;
  durationMs: Array<number>;
}

export interface JsDspCmd {
  op: number;
  lo: number;
  hi: number;
  arg: number;
}

export interface JsDspRtStatus {
  attached: boolean;
  inReset: boolean;
  cpuStatus: number;
  reachedMain: boolean;
  aotActive: boolean;
  aotCacheHit: boolean;
  dvsFlashGuard: boolean;
  dvsGuardTrip: number;
  pc: number;
  faultPc: number;
  faultAddr: number;
  dvsGuardPc: number;
  dvsGuardAddr: number;
  totalCycles: number;
  activeCycles: number;
  idleCycles: number;
  megpdSleepCycles: number;
  packetsExecuted: number;
  int5Frames: number;
  audioFramesPublished: number;
  audioFramesConsumed: number;
  audioFrameOverruns: number;
  emifaWrites: number;
  emifaSblFaults: number;
  uartRxCount: number;
  uartTxCount: number;
  spi1Transfers: number;
  int5Count: number;
  int5CyclesMin: number;
  int5CyclesMax: number;
  int5CyclesSum: number;
  int5Overruns: number;
  frame4msCount: number;
  frame4msActiveMin: number;
  frame4msActiveMax: number;
  frame4msActiveSum: number;
  frame4msOverruns: number;
  gp10HighCycles: number;
  gp11HighCycles: number;
  txAudioBlocks: number;
  txAudioChecksum: bigint;
}

export interface JsObsRule {
  board: number;
  flags: number;
  lo?: number;
  hi?: number;
}

export interface JsObsEvent {
  seq: number;
  simMs: number;
  insn: number;
  fgInsn: number;
  epoch: number;
  pc: number;
  addr: number;
  value: number;
  oldValue: number;
  initiatorPc: number;
  txId: number;
  er: Array<number>;
  sp: number;
  irqDepth: number;
  aux: number;
  board: number;
  kind: number;
  width: number;
  ccr: number;
  exr: number;
  flags: number;
}

export interface JsObsStatus {
  version: number;
  epoch: number;
  capacity: number;
  buffered: number;
  emitted: number;
  totalMatched: number;
  dropped: number;
  enabled: boolean;
  overflow: boolean;
  framEnabled: boolean;
}

export declare class RadioSim implements Disposable {
  constructor();
  [Symbol.dispose](): void;
  close(): void;
  get isClosed(): boolean;
  loadMain(bytes: Uint8Array): void;
  loadPanel(bytes: Uint8Array): void;
  loadDspBin(bytes: Uint8Array, entryPc?: number | null): void;
  loadDspDat(bytes: Uint8Array): void;
  loadDsp(bytes: Uint8Array, entryPc?: number | null): void;
  detachDsp(): void;
  setDspOptions(options: JsDspOptions): void;
  setDspAudioRxPcm(samples?: Int32Array | null): void;
  setDspAudioTxCapture(enabled: boolean): void;
  drainDspAudioTxPcm(maxFrames?: number | null): Int32Array;
  reset(): void;
  stepMs(ms: number): number;
  setKey(key: number, pressed: boolean): void;
  turnMainDial(steps: number): void;
  turnMulti(steps: number): void;
  turnEnc3(steps: number): void;
  setAfPot(value: number): void;
  setRemAdc(value: number): void;
  remAdc(): number;
  setPtt(micPtt: boolean, dataPtt?: boolean | null): void;
  setCwKey(dot: boolean, dash: boolean, txReq?: boolean | null): void;
  setFc50(attached: boolean, waitMs?: number | null): void;
  setFc50Load(antennaSwr10: number, matchedSwr10: number, tuneMs: number): void;
  setAtas(
    attached: boolean,
    posUm?: number | null,
    minSwr10?: number | null,
    coastMs?: number | null,
    overcurrent?: boolean | null,
  ): void;
  setRfScope(enabled: boolean): void;
  setCatBaudAccurate(enabled: boolean): void;
  catBaudAccurate(): boolean;
  catBaudRateBps(): number;
  setWdtTimeout(mainTimeoutMs: number, panelTimeoutMs?: number | null): void;
  setMeters(
    smeterRaw: number,
    vddAdc: number,
    fwdPowerAdc: number,
    revPowerAdc: number,
    alcAdc: number,
    idAdc: number,
    txCompRaw: number,
  ): void;
  setDvsPlayback(durationMs: number, emptyMask?: number | null): void;
  setDvsChannel(ch: number, durationMs: number, empty?: boolean | null): void;
  catWrite(bytes: Uint8Array | string): number;
  catRead(maxLen?: number | null): Uint8Array;
  getLcd(): Uint8Array;
  renderLcdPng(options?: JsLcdPngOptions | null): Buffer;
  getFram(): Uint8Array;
  setFram(bytes: Uint8Array): void;
  seedFramPowerOn(): void;
  readMainRam(addr: number): number;
  readMainRamBytes(addr: number, len: number): Uint8Array;
  readPanelRam(addr: number): number;
  readPanelRamBytes(addr: number, len: number): Uint8Array;
  readDspL2(addr: number, len: number): Uint8Array;
  readDspL2Byte(addr: number): number;
  readDspDvsNor(addr: number, len: number): Uint8Array;
  mainIoShadow(addr: number): number;
  getStatus(): JsSimStatus;
  getDspSummary(): JsDspSummary;
  getDspRtStatus(): JsDspRtStatus;
  getRxFilter(): JsRxFilter;
  getDvsState(): JsDvsState;
  getDspLog(maxEntries?: number | null): Array<JsDspCmd>;
  stateSize(): number;
  snapshot(): Uint8Array;
  restore(bytes: Uint8Array): void;
  observerEnable(
    rules: Array<JsObsRule>,
    maxEvents?: number | null,
    observeFram?: boolean | null,
  ): void;
  observerDisable(): void;
  observerStatus(): JsObsStatus;
  observerDrain(maxEvents?: number | null): Array<JsObsEvent>;
  observerSnapshotCheckpoint(): Uint8Array;
  observerRestoreCheckpoint(checkpoint: Uint8Array): void;
}
