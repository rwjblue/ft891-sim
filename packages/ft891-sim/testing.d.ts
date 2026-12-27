import type {
  JsLcdPngOptions,
  JsLcdStripFrame,
  JsLcdStripOptions,
  LcdStripLayout,
  LcdTheme,
} from "./index.js";

export type {
  JsLcdPngOptions,
  JsLcdStripFrame,
  JsLcdStripOptions,
  LcdStripLayout,
  LcdTheme,
};

export {
  LCD_FB_SIZE,
  LCD_HEIGHT,
  LCD_WIDTH,
  renderLcdPng,
  renderLcdStripPng,
} from "./index.js";

/** Pixel region `[x, y, width, height]` inside the 160x48 FT-891 LCD. */
export type LcdBox = readonly [x: number, y: number, w: number, h: number];

/** Return `true` if pixel `(x, y)` is lit in a 960-byte FT-891 LCD framebuffer. */
export declare function lcdPixel(fb: Uint8Array, x: number, y: number): boolean;

/** Count lit pixels in a 960-byte FT-891 LCD framebuffer, optionally clipped to `[x, y, w, h]`. */
export declare function countLitPixels(fb: Uint8Array, box?: LcdBox | null): number;

/** Count pixels that differ between two 960-byte FT-891 LCD framebuffers, optionally clipped to `[x, y, w, h]`. */
export declare function diffLcd(a: Uint8Array, b: Uint8Array, box?: LcdBox | null): number;

/** Return `true` if at least one pixel is lit inside the `[x, y, w, h]` LCD region. */
export declare function lcdRegionNonEmpty(fb: Uint8Array, box: LcdBox): boolean;

/** Render a 960-byte FT-891 LCD framebuffer to 24x160 Unicode half-block characters (` `, `▀`, `▄`, `█`). */
export declare function renderLcdAscii(fb: Uint8Array): string;

/** Render a 960-byte FT-891 LCD framebuffer to 12x80 compact Unicode Braille characters (`⠀`..`⣿`). */
export declare function renderLcdBraille(fb: Uint8Array): string;

/** Render a 960-byte FT-891 LCD framebuffer to PNG, create parent directories, write to disk, and return the bytes. */
export declare function writeLcdPng(
  filePath: string,
  fb: Uint8Array,
  options?: JsLcdPngOptions | null,
): Buffer;

/** Render a multi-frame FT-891 LCD comparison strip to PNG, create parent directories, write to disk, and return the bytes. */
export declare function writeLcdStripPng(
  filePath: string,
  frames: Array<JsLcdStripFrame>,
  options?: JsLcdStripOptions | null,
): Buffer;
