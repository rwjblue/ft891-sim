import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

import {
  LCD_FB_SIZE,
  LCD_HEIGHT,
  LCD_WIDTH,
  renderLcdPng,
  renderLcdStripPng,
} from "./index.mjs";

export { LCD_FB_SIZE, LCD_HEIGHT, LCD_WIDTH, renderLcdPng, renderLcdStripPng };

const POPCOUNT_LUT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let v = i;
  let c = 0;
  while (v !== 0) {
    c += v & 1;
    v >>>= 1;
  }
  POPCOUNT_LUT[i] = c;
}

const BRAILLE_DOTS = [
  [0, 0, 0x01],
  [0, 1, 0x02],
  [0, 2, 0x04],
  [0, 3, 0x40],
  [1, 0, 0x08],
  [1, 1, 0x10],
  [1, 2, 0x20],
  [1, 3, 0x80],
];

function validateFb(fb, label = "fb") {
  if (!(fb instanceof Uint8Array)) {
    throw new TypeError(`${label} must be a Uint8Array (got ${typeof fb})`);
  }
  if (fb.length !== LCD_FB_SIZE) {
    throw new RangeError(
      `Invalid LCD framebuffer size for ${label}: got ${fb.length} bytes, expected ${LCD_FB_SIZE}`,
    );
  }
}

function normalizeBox(box) {
  if (box === undefined || box === null) {
    return [0, 0, LCD_WIDTH, LCD_HEIGHT];
  }
  if (!Array.isArray(box) || box.length !== 4) {
    throw new TypeError("LCD region box must be a 4-element tuple [x, y, w, h]");
  }
  const [x, y, w, h] = box;
  if (
    !Number.isInteger(x) ||
    !Number.isInteger(y) ||
    !Number.isInteger(w) ||
    !Number.isInteger(h)
  ) {
    throw new RangeError("LCD region box coordinates [x, y, w, h] must be integers");
  }
  if (w < 0 || h < 0) {
    throw new RangeError(`LCD region box width/height must be non-negative (got w=${w}, h=${h})`);
  }
  const x0 = Math.max(0, x);
  const y0 = Math.max(0, y);
  const x1 = Math.min(LCD_WIDTH, x + w);
  const y1 = Math.min(LCD_HEIGHT, y + h);
  return [x0, y0, x1, y1];
}

/** Return `true` if pixel `(x, y)` is lit in a 960-byte FT-891 LCD framebuffer. */
export function lcdPixel(fb, x, y) {
  validateFb(fb);
  if (
    !Number.isInteger(x) ||
    !Number.isInteger(y) ||
    x < 0 ||
    x >= LCD_WIDTH ||
    y < 0 ||
    y >= LCD_HEIGHT
  ) {
    return false;
  }
  const page = y >> 3;
  const bit = y & 7;
  return ((fb[page * LCD_WIDTH + x] >> bit) & 1) !== 0;
}

/** Count lit pixels in a 960-byte FT-891 LCD framebuffer, optionally clipped to `[x, y, w, h]`. */
export function countLitPixels(fb, box) {
  validateFb(fb);
  if (box === undefined || box === null) {
    let count = 0;
    for (let i = 0; i < LCD_FB_SIZE; i++) {
      count += POPCOUNT_LUT[fb[i]];
    }
    return count;
  }
  const [x0, y0, x1, y1] = normalizeBox(box);
  let count = 0;
  for (let y = y0; y < y1; y++) {
    const pageBase = (y >> 3) * LCD_WIDTH;
    const mask = 1 << (y & 7);
    for (let x = x0; x < x1; x++) {
      if ((fb[pageBase + x] & mask) !== 0) {
        count++;
      }
    }
  }
  return count;
}

/** Count pixels that differ between two 960-byte FT-891 LCD framebuffers, optionally clipped to `[x, y, w, h]`. */
export function diffLcd(a, b, box) {
  validateFb(a, "a");
  validateFb(b, "b");
  if (box === undefined || box === null) {
    let count = 0;
    for (let i = 0; i < LCD_FB_SIZE; i++) {
      count += POPCOUNT_LUT[a[i] ^ b[i]];
    }
    return count;
  }
  const [x0, y0, x1, y1] = normalizeBox(box);
  let count = 0;
  for (let y = y0; y < y1; y++) {
    const pageBase = (y >> 3) * LCD_WIDTH;
    const mask = 1 << (y & 7);
    for (let x = x0; x < x1; x++) {
      if (((a[pageBase + x] ^ b[pageBase + x]) & mask) !== 0) {
        count++;
      }
    }
  }
  return count;
}

/** Return `true` if at least one pixel is lit inside the `[x, y, w, h]` LCD region. */
export function lcdRegionNonEmpty(fb, box) {
  if (box === undefined || box === null) {
    throw new TypeError("lcdRegionNonEmpty requires a [x, y, w, h] box");
  }
  return countLitPixels(fb, box) > 0;
}

/** Render a 960-byte FT-891 LCD framebuffer to 24x160 Unicode half-block characters (` `, `▀`, `▄`, `█`). */
export function renderLcdAscii(fb) {
  validateFb(fb);
  const rows = [];
  for (let y = 0; y < LCD_HEIGHT; y += 2) {
    const topBase = (y >> 3) * LCD_WIDTH;
    const topMask = 1 << (y & 7);
    const botBase = ((y + 1) >> 3) * LCD_WIDTH;
    const botMask = 1 << ((y + 1) & 7);
    let line = "";
    for (let x = 0; x < LCD_WIDTH; x++) {
      const top = (fb[topBase + x] & topMask) !== 0;
      const bot = (fb[botBase + x] & botMask) !== 0;
      line += top ? (bot ? "█" : "▀") : bot ? "▄" : " ";
    }
    rows.push(line);
  }
  return rows.join("\n");
}

/** Render a 960-byte FT-891 LCD framebuffer to 12x80 compact Unicode Braille characters (`⠀`..`⣿`). */
export function renderLcdBraille(fb) {
  validateFb(fb);
  const rows = [];
  for (let y = 0; y < LCD_HEIGHT; y += 4) {
    let line = "";
    for (let x = 0; x < LCD_WIDTH; x += 2) {
      let bits = 0;
      for (const [dx, dy, mask] of BRAILLE_DOTS) {
        const py = y + dy;
        if ((fb[(py >> 3) * LCD_WIDTH + (x + dx)] & (1 << (py & 7))) !== 0) {
          bits |= mask;
        }
      }
      line += String.fromCodePoint(0x2800 | bits);
    }
    rows.push(line);
  }
  return rows.join("\n");
}

/** Render a 960-byte FT-891 LCD framebuffer to PNG, create parent directories, write to disk, and return the bytes. */
export function writeLcdPng(filePath, fb, options) {
  const png = renderLcdPng(fb, options);
  const resolved = path.resolve(filePath);
  mkdirSync(path.dirname(resolved), { recursive: true });
  writeFileSync(resolved, png);
  return png;
}

/** Render a multi-frame FT-891 LCD comparison strip to PNG, create parent directories, write to disk, and return the bytes. */
export function writeLcdStripPng(filePath, frames, options) {
  const png = renderLcdStripPng(frames, options);
  const resolved = path.resolve(filePath);
  mkdirSync(path.dirname(resolved), { recursive: true });
  writeFileSync(resolved, png);
  return png;
}
