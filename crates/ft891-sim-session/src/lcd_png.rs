//! Deterministic monochrome FT-891 `160x48` LCD PNG renderer.
//!
//! Encodes `960`-byte page-major LCD framebuffers (`6` pages x `160` columns, bit `y & 7` = lit
//! pixel) into compact, byte-for-byte deterministic indexed-color PNGs (`IHDR` color type 3,
//! `PLTE`, zlib-compressed `IDAT` via `miniz_oxide`, `IEND`) with zero system font or C
//! dependencies.

use std::fmt;
use std::str::FromStr;

use ft891_sim_core::board::{LCD_FB_SIZE, LCD_HEIGHT, LCD_WIDTH};

/// Minimum valid integer pixel scale factor.
pub const MIN_SCALE: u8 = 1;
/// Maximum valid integer pixel scale factor.
pub const MAX_SCALE: u8 = 8;
/// Default integer pixel scale factor (`4` -> `640x192` active LCD area).
pub const DEFAULT_SCALE: u8 = 4;
/// Maximum number of frames accepted by [`render_lcd_strip_png`].
pub const MAX_STRIP_FRAMES: usize = 16;
/// Default pixel gap between frames in [`render_lcd_strip_png`].
pub const DEFAULT_STRIP_GAP: u16 = 4;
/// Maximum pixel gap between frames in [`render_lcd_strip_png`].
pub const MAX_STRIP_GAP: u16 = 64;

/// Standard 8-byte PNG file signature.
const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Outer dark radio bezel color (`#1B2026`).
const COLOR_BEZEL: [u8; 3] = [0x1B, 0x20, 0x26];
/// Subtle 1px inner LCD frame color (`#343C46`).
const COLOR_INNER_FRAME: [u8; 3] = [0x34, 0x3C, 0x46];
/// Crisp bezel caption text color (`#D4DCE2`).
const COLOR_CAPTION: [u8; 3] = [0xD4, 0xDC, 0xE2];
/// Subtle strip divider gutter color (`#0F1318`).
const COLOR_STRIP_GAP: [u8; 3] = [0x0F, 0x13, 0x18];

/// Visual color theme for rendered FT-891 LCD framebuffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LcdTheme {
    /// Cool backlit transflective monochrome LCD (`#E6ECEF` background / `#161B20` ink).
    #[default]
    Monochrome,
    /// Stage 1 dimmed monochrome LCD (`#B8C2C8` background / `#1E242B` ink).
    MonochromeDim,
    /// Stage 2 backlight-off reflective monochrome LCD (`#8C969C` background / `#262C33` ink).
    MonochromeOff,
    /// Amber backlit LCD (`#F4B956` background / `#1A1713` ink).
    Amber,
}

impl LcdTheme {
    /// Returns the `(background_rgb, lit_ink_rgb)` color pair for this theme.
    #[inline]
    pub const fn colors(self) -> ([u8; 3], [u8; 3]) {
        match self {
            Self::Monochrome => ([0xE6, 0xEC, 0xEF], [0x16, 0x1B, 0x20]),
            Self::MonochromeDim => ([0xB8, 0xC2, 0xC8], [0x1E, 0x24, 0x2B]),
            Self::MonochromeOff => ([0x8C, 0x96, 0x9C], [0x26, 0x2C, 0x33]),
            Self::Amber => ([0xF4, 0xB9, 0x56], [0x1A, 0x17, 0x13]),
        }
    }

    /// Returns the canonical kebab-case name of this theme.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Monochrome => "monochrome",
            Self::MonochromeDim => "monochrome-dim",
            Self::MonochromeOff => "monochrome-off",
            Self::Amber => "amber",
        }
    }
}

impl fmt::Display for LcdTheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LcdTheme {
    type Err = LcdPngError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "monochrome" => Ok(Self::Monochrome),
            "monochrome-dim" => Ok(Self::MonochromeDim),
            "monochrome-off" => Ok(Self::MonochromeOff),
            "amber" => Ok(Self::Amber),
            other => Err(LcdPngError::InvalidTheme(other.to_owned())),
        }
    }
}

/// Arrangement of multiple frames in [`render_lcd_strip_png`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LcdStripLayout {
    /// Stack frames top-to-bottom.
    #[default]
    Vertical,
    /// Place frames side-by-side left-to-right.
    Horizontal,
}

impl LcdStripLayout {
    /// Returns the canonical name of this strip layout.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
        }
    }
}

impl fmt::Display for LcdStripLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LcdStripLayout {
    type Err = LcdPngError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "vertical" => Ok(Self::Vertical),
            "horizontal" => Ok(Self::Horizontal),
            other => Err(LcdPngError::InvalidLayout(other.to_owned())),
        }
    }
}

/// Options for rendering a single FT-891 LCD framebuffer with [`render_lcd_png`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LcdPngOptions {
    /// Integer pixel scale factor (`1..=8`, default `4`).
    pub scale: u8,
    /// Draw the dark `#1B2026` radio bezel and `#343C46` 1px inner frame (default `true`).
    pub bezel: bool,
    /// Color theme for unlit background and lit ink pixels (default [`LcdTheme::Monochrome`]).
    pub theme: LcdTheme,
    /// Optional short ASCII caption rendered in the top bezel strip.
    pub label: Option<String>,
}

impl Default for LcdPngOptions {
    fn default() -> Self {
        Self {
            scale: DEFAULT_SCALE,
            bezel: true,
            theme: LcdTheme::Monochrome,
            label: None,
        }
    }
}

/// Single frame entry passed to [`render_lcd_strip_png`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LcdStripFrame<'a> {
    /// `960`-byte FT-891 LCD framebuffer (`6` pages x `160` columns, LSB = top pixel).
    pub fb: &'a [u8],
    /// Optional short ASCII caption rendered in this frame's top bezel strip.
    pub label: Option<&'a str>,
    /// Optional per-frame theme override (defaults to [`LcdStripOptions::theme`]).
    pub theme: Option<LcdTheme>,
}

/// Options for rendering a multi-frame strip with [`render_lcd_strip_png`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LcdStripOptions {
    /// Integer pixel scale factor (`1..=8`, default `4`).
    pub scale: u8,
    /// Draw the dark `#1B2026` radio bezel and `#343C46` 1px inner frame (default `true`).
    pub bezel: bool,
    /// Default color theme for frames without a per-frame override (default [`LcdTheme::Monochrome`]).
    pub theme: LcdTheme,
    /// Strip direction (default [`LcdStripLayout::Vertical`]).
    pub layout: LcdStripLayout,
    /// Divider gap in pixels between frames (`0..=64`, default `4`).
    pub gap: u16,
}

impl Default for LcdStripOptions {
    fn default() -> Self {
        Self {
            scale: DEFAULT_SCALE,
            bezel: true,
            theme: LcdTheme::Monochrome,
            layout: LcdStripLayout::Vertical,
            gap: DEFAULT_STRIP_GAP,
        }
    }
}

/// Validation error returned by [`render_lcd_png`] and [`render_lcd_strip_png`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LcdPngError {
    /// Framebuffer slice did not have exact length [`LCD_FB_SIZE`] (`960`).
    InvalidFramebufferSize {
        /// Actual byte length provided.
        actual: usize,
        /// Required byte length (`960`).
        expected: usize,
    },
    /// Pixel scale factor was outside `1..=8`.
    InvalidScale(u8),
    /// Strip frame slice was empty.
    EmptyFrames,
    /// Strip frame count exceeded [`MAX_STRIP_FRAMES`].
    TooManyFrames {
        /// Actual frame count provided.
        actual: usize,
        /// Maximum supported frame count (`16`).
        max: usize,
    },
    /// Strip divider gap exceeded [`MAX_STRIP_GAP`].
    InvalidGap {
        /// Actual gap provided.
        actual: u16,
        /// Maximum supported gap (`64`).
        max: u16,
    },
    /// Unrecognized [`LcdTheme`] string name.
    InvalidTheme(String),
    /// Unrecognized [`LcdStripLayout`] string name.
    InvalidLayout(String),
}

impl fmt::Display for LcdPngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFramebufferSize { actual, expected } => {
                write!(
                    f,
                    "invalid LCD framebuffer size: got {actual} bytes, expected {expected}"
                )
            }
            Self::InvalidScale(scale) => {
                write!(
                    f,
                    "invalid LCD PNG scale {scale}: expected integer in {MIN_SCALE}..={MAX_SCALE}"
                )
            }
            Self::EmptyFrames => write!(f, "LCD strip requires at least one frame"),
            Self::TooManyFrames { actual, max } => {
                write!(f, "LCD strip has {actual} frames, exceeding maximum {max}")
            }
            Self::InvalidGap { actual, max } => {
                write!(
                    f,
                    "invalid LCD strip gap {actual}: expected 0..={max} pixels"
                )
            }
            Self::InvalidTheme(name) => {
                write!(
                    f,
                    "unknown LCD theme {name:?} (expected monochrome, monochrome-dim, monochrome-off, or amber)"
                )
            }
            Self::InvalidLayout(name) => {
                write!(
                    f,
                    "unknown LCD strip layout {name:?} (expected vertical or horizontal)"
                )
            }
        }
    }
}

impl std::error::Error for LcdPngError {}

/// Render a single `960`-byte FT-891 LCD framebuffer to a deterministic indexed-color PNG.
pub fn render_lcd_png(fb: &[u8], options: &LcdPngOptions) -> Result<Vec<u8>, LcdPngError> {
    validate_fb(fb)?;
    validate_scale(options.scale)?;

    let label = clean_label(options.label.as_deref());
    let geom = PanelGeometry::new(options.scale, options.bezel, label.is_some());

    let mut palette = PaletteBuilder::new();
    let bg_fill = if options.bezel || label.is_some() {
        palette.intern(COLOR_BEZEL)
    } else {
        palette.intern(options.theme.colors().0)
    };
    let mut canvas = IndexedCanvas::new(geom.width, geom.height, bg_fill);
    draw_panel(
        &mut canvas,
        &mut palette,
        0,
        0,
        geom,
        fb,
        options.theme,
        options.bezel,
        label,
    );

    Ok(encode_indexed_png(
        canvas.width as u32,
        canvas.height as u32,
        &palette.entries,
        &canvas.pixels,
    ))
}

/// Render 1..=16 FT-891 LCD framebuffers into a single vertical or horizontal comparison PNG strip.
pub fn render_lcd_strip_png(
    frames: &[LcdStripFrame<'_>],
    options: &LcdStripOptions,
) -> Result<Vec<u8>, LcdPngError> {
    if frames.is_empty() {
        return Err(LcdPngError::EmptyFrames);
    }
    if frames.len() > MAX_STRIP_FRAMES {
        return Err(LcdPngError::TooManyFrames {
            actual: frames.len(),
            max: MAX_STRIP_FRAMES,
        });
    }
    validate_scale(options.scale)?;
    if options.gap > MAX_STRIP_GAP {
        return Err(LcdPngError::InvalidGap {
            actual: options.gap,
            max: MAX_STRIP_GAP,
        });
    }
    for frame in frames {
        validate_fb(frame.fb)?;
    }

    let any_label = frames.iter().any(|f| clean_label(f.label).is_some());
    let geoms: Vec<PanelGeometry> = frames
        .iter()
        .map(|f| {
            let reserve_header = match options.layout {
                LcdStripLayout::Horizontal => any_label,
                LcdStripLayout::Vertical => clean_label(f.label).is_some(),
            };
            PanelGeometry::new(options.scale, options.bezel, reserve_header)
        })
        .collect();

    let gap = usize::from(options.gap);
    let total_gap = gap * (frames.len() - 1);
    let (total_w, total_h) = match options.layout {
        LcdStripLayout::Vertical => (
            geoms[0].width,
            geoms.iter().map(|g| g.height).sum::<usize>() + total_gap,
        ),
        LcdStripLayout::Horizontal => (
            geoms.iter().map(|g| g.width).sum::<usize>() + total_gap,
            geoms[0].height,
        ),
    };

    let mut palette = PaletteBuilder::new();
    let canvas_bg = if frames.len() > 1 && gap > 0 {
        palette.intern(COLOR_STRIP_GAP)
    } else if options.bezel || any_label {
        palette.intern(COLOR_BEZEL)
    } else {
        palette.intern(frames[0].theme.unwrap_or(options.theme).colors().0)
    };
    let mut canvas = IndexedCanvas::new(total_w, total_h, canvas_bg);

    let mut cursor_x = 0usize;
    let mut cursor_y = 0usize;
    for (frame, &geom) in frames.iter().zip(&geoms) {
        let theme = frame.theme.unwrap_or(options.theme);
        let label = clean_label(frame.label);
        draw_panel(
            &mut canvas,
            &mut palette,
            cursor_x,
            cursor_y,
            geom,
            frame.fb,
            theme,
            options.bezel,
            label,
        );
        match options.layout {
            LcdStripLayout::Vertical => cursor_y += geom.height + gap,
            LcdStripLayout::Horizontal => cursor_x += geom.width + gap,
        }
    }

    Ok(encode_indexed_png(
        canvas.width as u32,
        canvas.height as u32,
        &palette.entries,
        &canvas.pixels,
    ))
}

#[inline]
fn validate_fb(fb: &[u8]) -> Result<(), LcdPngError> {
    if fb.len() != LCD_FB_SIZE {
        return Err(LcdPngError::InvalidFramebufferSize {
            actual: fb.len(),
            expected: LCD_FB_SIZE,
        });
    }
    Ok(())
}

#[inline]
fn validate_scale(scale: u8) -> Result<(), LcdPngError> {
    if !(MIN_SCALE..=MAX_SCALE).contains(&scale) {
        return Err(LcdPngError::InvalidScale(scale));
    }
    Ok(())
}

#[inline]
fn clean_label(label: Option<&str>) -> Option<&str> {
    label.map(str::trim).filter(|s| !s.is_empty())
}

#[derive(Clone, Copy, Debug)]
struct PanelGeometry {
    scale: usize,
    width: usize,
    height: usize,
    lcd_x: usize,
    lcd_y: usize,
    lcd_w: usize,
    lcd_h: usize,
    font_scale: usize,
    label_x: usize,
    label_y: usize,
    label_max_w: usize,
}

impl PanelGeometry {
    fn new(scale_u8: u8, bezel: bool, reserve_header: bool) -> Self {
        let scale = usize::from(scale_u8);
        let lcd_w = LCD_WIDTH * scale;
        let lcd_h = LCD_HEIGHT * scale;
        let font_scale = (scale / 2).clamp(1, 3);
        let glyph_h = 7 * font_scale;

        if bezel {
            let pad = (scale * 2).max(4);
            let border = 1usize;
            let lcd_x = pad + border;
            let (lcd_y, label_y) = if reserve_header {
                let label_gap = (pad / 2).max(3);
                (pad + glyph_h + label_gap + border, pad)
            } else {
                (pad + border, 0)
            };
            let width = pad + border + lcd_w + border + pad;
            let height = lcd_y + lcd_h + border + pad;
            let label_x = pad;
            let label_max_w = lcd_w + 2 * border;
            Self {
                scale,
                width,
                height,
                lcd_x,
                lcd_y,
                lcd_w,
                lcd_h,
                font_scale,
                label_x,
                label_y,
                label_max_w,
            }
        } else {
            let label_pad = (2 * font_scale).max(2);
            let lcd_y = if reserve_header {
                glyph_h + 2 * label_pad
            } else {
                0
            };
            Self {
                scale,
                width: lcd_w,
                height: lcd_y + lcd_h,
                lcd_x: 0,
                lcd_y,
                lcd_w,
                lcd_h,
                font_scale,
                label_x: label_pad,
                label_y: label_pad,
                label_max_w: lcd_w.saturating_sub(2 * label_pad),
            }
        }
    }
}

struct PaletteBuilder {
    entries: Vec<[u8; 3]>,
}

impl PaletteBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
        }
    }

    fn intern(&mut self, rgb: [u8; 3]) -> u8 {
        if let Some(pos) = self.entries.iter().position(|&c| c == rgb) {
            return pos as u8;
        }
        let idx = self.entries.len() as u8;
        self.entries.push(rgb);
        idx
    }
}

struct IndexedCanvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl IndexedCanvas {
    fn new(width: usize, height: usize, fill: u8) -> Self {
        Self {
            width,
            height,
            pixels: vec![fill; width * height],
        }
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize, color: u8) {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x] = color;
        }
    }

    fn fill_rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: u8) {
        if x >= self.width || y >= self.height || w == 0 || h == 0 {
            return;
        }
        let x_end = x.saturating_add(w).min(self.width);
        let y_end = y.saturating_add(h).min(self.height);
        for py in y..y_end {
            let row = py * self.width;
            self.pixels[row + x..row + x_end].fill(color);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_panel(
    canvas: &mut IndexedCanvas,
    palette: &mut PaletteBuilder,
    ox: usize,
    oy: usize,
    geom: PanelGeometry,
    fb: &[u8],
    theme: LcdTheme,
    bezel: bool,
    label: Option<&str>,
) {
    let (lcd_bg_rgb, lcd_ink_rgb) = theme.colors();

    if bezel {
        let bezel_idx = palette.intern(COLOR_BEZEL);
        let frame_idx = palette.intern(COLOR_INNER_FRAME);
        canvas.fill_rect(ox, oy, geom.width, geom.height, bezel_idx);

        // 1px inner frame directly surrounding the scaled LCD viewport.
        let fx0 = ox + geom.lcd_x - 1;
        let fy0 = oy + geom.lcd_y - 1;
        let fw = geom.lcd_w + 2;
        let fh = geom.lcd_h + 2;
        canvas.fill_rect(fx0, fy0, fw, 1, frame_idx);
        canvas.fill_rect(fx0, fy0 + fh - 1, fw, 1, frame_idx);
        canvas.fill_rect(fx0, fy0, 1, fh, frame_idx);
        canvas.fill_rect(fx0 + fw - 1, fy0, 1, fh, frame_idx);
    } else if geom.lcd_y > 0 {
        let bezel_idx = palette.intern(COLOR_BEZEL);
        canvas.fill_rect(ox, oy, geom.width, geom.lcd_y, bezel_idx);
    }

    if let Some(text) = label {
        let caption_idx = palette.intern(COLOR_CAPTION);
        draw_text(
            canvas,
            ox + geom.label_x,
            oy + geom.label_y,
            geom.label_max_w,
            geom.font_scale,
            text,
            caption_idx,
        );
    }

    let bg_idx = palette.intern(lcd_bg_rgb);
    let ink_idx = palette.intern(lcd_ink_rgb);
    canvas.fill_rect(
        ox + geom.lcd_x,
        oy + geom.lcd_y,
        geom.lcd_w,
        geom.lcd_h,
        bg_idx,
    );

    let scale = geom.scale;
    for page in 0..6usize {
        let page_base = page * LCD_WIDTH;
        for x in 0..LCD_WIDTH {
            let byte = fb[page_base + x];
            if byte == 0 {
                continue;
            }
            let dst_x = ox + geom.lcd_x + x * scale;
            for bit in 0..8usize {
                if ((byte >> bit) & 1) != 0 {
                    let y = page * 8 + bit;
                    let dst_y = oy + geom.lcd_y + y * scale;
                    canvas.fill_rect(dst_x, dst_y, scale, scale, ink_idx);
                }
            }
        }
    }
}

fn draw_text(
    canvas: &mut IndexedCanvas,
    start_x: usize,
    start_y: usize,
    max_w: usize,
    font_scale: usize,
    text: &str,
    color: u8,
) {
    let glyph_w = 5 * font_scale;
    let advance = 6 * font_scale;
    let mut pen_x = 0usize;

    for ch in text.chars() {
        if pen_x + glyph_w > max_w {
            break;
        }
        let glyph = glyph_5x7(ch);
        for (row, &bits) in glyph.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            for col in 0..5usize {
                if ((bits >> (4 - col)) & 1) != 0 {
                    let px = start_x + pen_x + col * font_scale;
                    let py = start_y + row * font_scale;
                    if font_scale == 1 {
                        canvas.set(px, py, color);
                    } else {
                        canvas.fill_rect(px, py, font_scale, font_scale, color);
                    }
                }
            }
        }
        pen_x += advance;
    }
}

/// Encode an 8-bit indexed-color PNG (`color_type = 3`) with deterministic zlib compression.
fn encode_indexed_png(width: u32, height: u32, palette: &[[u8; 3]], pixels: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    debug_assert_eq!(pixels.len(), w * h);
    debug_assert!(!palette.is_empty() && palette.len() <= 256);

    // Filter type 0 (None) scanlines: 1 filter byte + width palette indices per row.
    let mut raw = Vec::with_capacity((w + 1) * h);
    for row in 0..h {
        raw.push(0);
        raw.extend_from_slice(&pixels[row * w..(row + 1) * w]);
    }
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);

    let mut out = Vec::with_capacity(64 + palette.len() * 3 + compressed.len());
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 3; // color type: indexed-color
    ihdr[10] = 0; // compression method: deflate
    ihdr[11] = 0; // filter method: adaptive
    ihdr[12] = 0; // interlace: none
    write_chunk(&mut out, *b"IHDR", &ihdr);

    let mut plte = Vec::with_capacity(palette.len() * 3);
    for rgb in palette {
        plte.extend_from_slice(rgb);
    }
    write_chunk(&mut out, *b"PLTE", &plte);
    write_chunk(&mut out, *b"IDAT", &compressed);
    write_chunk(&mut out, *b"IEND", &[]);
    out
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("PNG chunk length fits in u32");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_two(&chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Standard IEEE 802.3 CRC-32 (`0xEDB8_8320` reflected polynomial) over two slices.
fn crc32_two(a: &[u8], b: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in a.iter().chain(b.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Look up a deterministic 5x7 monochrome bitmap glyph for printable ASCII `0x20..=0x7E`.
///
/// Each row byte uses bits `4..=0` (MSB on the left, LSB on the right). Non-ASCII characters fall
/// back to `'?'`; whitespace controls fall back to `' '`.
#[inline]
fn glyph_5x7(ch: char) -> [u8; 7] {
    let code = match ch {
        ' '..='~' => (ch as usize) - 0x20,
        '\t' | '\n' | '\r' => 0,
        _ => (b'?' - 0x20) as usize,
    };
    FONT_5X7[code]
}

/// Built-in 5x7 ASCII bitmap font covering `0x20` (`' '`) through `0x7E` (`'~'`).
#[rustfmt::skip]
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C], // '.'
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00], // ':'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x00, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // '~'
];

#[cfg(test)]
mod tests {
    use super::*;

    struct DecodedPng {
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        palette: Vec<[u8; 3]>,
        pixels: Vec<[u8; 3]>,
    }

    impl DecodedPng {
        fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
            self.pixels[y * (self.width as usize) + x]
        }
    }

    fn decode_and_verify_png(bytes: &[u8]) -> DecodedPng {
        assert!(bytes.len() > 8, "PNG too short");
        assert_eq!(&bytes[0..8], &PNG_SIGNATURE, "bad PNG signature");

        let mut pos = 8usize;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut bit_depth = 0u8;
        let mut color_type = 0u8;
        let mut palette = Vec::new();
        let mut idat = Vec::new();
        let mut saw_ihdr = false;
        let mut saw_iend = false;

        while pos < bytes.len() {
            let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let ctype: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
            let data = &bytes[pos + 8..pos + 8 + len];
            let crc_stored =
                u32::from_be_bytes(bytes[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            let crc_calc = crc32_two(&ctype, data);
            assert_eq!(
                crc_stored,
                crc_calc,
                "CRC mismatch for chunk {:?}",
                std::str::from_utf8(&ctype)
            );

            match &ctype {
                b"IHDR" => {
                    assert!(!saw_ihdr);
                    assert_eq!(data.len(), 13);
                    width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    bit_depth = data[8];
                    color_type = data[9];
                    assert_eq!(data[10], 0);
                    assert_eq!(data[11], 0);
                    assert_eq!(data[12], 0);
                    saw_ihdr = true;
                }
                b"PLTE" => {
                    assert_eq!(data.len() % 3, 0);
                    for chunk in data.chunks_exact(3) {
                        palette.push([chunk[0], chunk[1], chunk[2]]);
                    }
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => {
                    assert_eq!(data, []);
                    saw_iend = true;
                }
                _ => {}
            }

            pos += 12 + len;
        }

        assert!(saw_ihdr, "missing IHDR");
        assert!(saw_iend, "missing IEND");
        assert_eq!(pos, bytes.len(), "trailing bytes after IEND");
        assert_eq!(bit_depth, 8);
        assert_eq!(color_type, 3);
        assert_ne!(palette, [] as [[u8; 3]; 0]);

        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).expect("valid zlib IDAT");
        let w = width as usize;
        let h = height as usize;
        assert_eq!(raw.len(), (w + 1) * h);

        let mut pixels = Vec::with_capacity(w * h);
        for row in 0..h {
            let row_start = row * (w + 1);
            assert_eq!(raw[row_start], 0, "expected filter type 0");
            for &idx in &raw[row_start + 1..row_start + 1 + w] {
                pixels.push(palette[usize::from(idx)]);
            }
        }

        DecodedPng {
            width,
            height,
            bit_depth,
            color_type,
            palette,
            pixels,
        }
    }

    #[test]
    fn renders_default_bezeled_monochrome_and_roundtrips_pixels() {
        let mut fb = [0u8; LCD_FB_SIZE];
        // Lit pixel at (0, 0) and (159, 47)
        fb[0] = 0x01;
        fb[5 * LCD_WIDTH + 159] = 0x80;

        let png = render_lcd_png(&fb, &LcdPngOptions::default()).unwrap();
        assert!(
            png.len() < 4096,
            "expected compact PNG (<4 KiB), got {} bytes",
            png.len()
        );
        let decoded = decode_and_verify_png(&png);
        let geom = PanelGeometry::new(DEFAULT_SCALE, true, false);
        assert_eq!(decoded.width, geom.width as u32);
        assert_eq!(decoded.height, geom.height as u32);
        assert_eq!(decoded.bit_depth, 8);
        assert_eq!(decoded.color_type, 3);

        let (bg, ink) = LcdTheme::Monochrome.colors();
        // Outer corner is bezel.
        assert_eq!(decoded.pixel(0, 0), COLOR_BEZEL);
        // 1px inner frame sits around LCD viewport.
        assert_eq!(
            decoded.pixel(geom.lcd_x - 1, geom.lcd_y - 1),
            COLOR_INNER_FRAME
        );
        assert_eq!(
            decoded.pixel(geom.lcd_x + geom.lcd_w, geom.lcd_y + geom.lcd_h),
            COLOR_INNER_FRAME
        );
        // Lit pixel (0, 0) fills 4x4 ink block.
        for dy in 0..4 {
            for dx in 0..4 {
                assert_eq!(decoded.pixel(geom.lcd_x + dx, geom.lcd_y + dy), ink);
            }
        }
        // Unlit pixel (1, 0) is cool monochrome background.
        assert_eq!(decoded.pixel(geom.lcd_x + 4, geom.lcd_y), bg);
        // Lit bottom-right pixel (159, 47) is ink.
        assert_eq!(
            decoded.pixel(geom.lcd_x + geom.lcd_w - 1, geom.lcd_y + geom.lcd_h - 1),
            ink
        );
    }

    #[test]
    fn renders_bezelless_exact_dimensions_and_caption() {
        let mut fb = [0u8; LCD_FB_SIZE];
        fb[0] = 0b0000_0011; // (0,0) and (0,1)

        let png = render_lcd_png(
            &fb,
            &LcdPngOptions {
                scale: 2,
                bezel: false,
                theme: LcdTheme::Amber,
                label: None,
            },
        )
        .unwrap();
        let decoded = decode_and_verify_png(&png);
        assert_eq!(decoded.width, 320);
        assert_eq!(decoded.height, 96);
        assert_eq!(decoded.palette.len(), 2);
        let (bg, ink) = LcdTheme::Amber.colors();
        assert_eq!(decoded.pixel(0, 0), ink);
        assert_eq!(decoded.pixel(1, 3), ink);
        assert_eq!(decoded.pixel(2, 0), bg);

        let labeled = render_lcd_png(
            &fb,
            &LcdPngOptions {
                scale: 4,
                bezel: true,
                theme: LcdTheme::Monochrome,
                label: Some("ECO-DIM: 100%".to_owned()),
            },
        )
        .unwrap();
        let dec_labeled = decode_and_verify_png(&labeled);
        let geom = PanelGeometry::new(4, true, true);
        assert_eq!(dec_labeled.width, geom.width as u32);
        assert_eq!(dec_labeled.height, geom.height as u32);
        assert!(
            dec_labeled.pixels.contains(&COLOR_CAPTION),
            "expected caption pixels to be rendered in bezel header"
        );
        // Caption does not overwrite LCD pixels.
        assert_eq!(
            dec_labeled.pixel(geom.lcd_x, geom.lcd_y),
            LcdTheme::Monochrome.colors().1
        );
    }

    #[test]
    fn renders_vertical_and_horizontal_strips_with_per_frame_themes() {
        let mut fb_a = [0u8; LCD_FB_SIZE];
        let mut fb_b = [0u8; LCD_FB_SIZE];
        let mut fb_c = [0u8; LCD_FB_SIZE];
        fb_a[0] = 0x01;
        fb_b[1] = 0x01;
        fb_c[2] = 0x01;

        let frames = [
            LcdStripFrame {
                fb: &fb_a,
                label: Some("BRIGHT"),
                theme: Some(LcdTheme::Monochrome),
            },
            LcdStripFrame {
                fb: &fb_b,
                label: Some("DIM"),
                theme: Some(LcdTheme::MonochromeDim),
            },
            LcdStripFrame {
                fb: &fb_c,
                label: Some("OFF"),
                theme: Some(LcdTheme::MonochromeOff),
            },
        ];

        let v_opts = LcdStripOptions {
            scale: 2,
            bezel: true,
            theme: LcdTheme::Monochrome,
            layout: LcdStripLayout::Vertical,
            gap: 4,
        };
        let v_png = render_lcd_strip_png(&frames, &v_opts).unwrap();
        let v_dec = decode_and_verify_png(&v_png);
        let geom = PanelGeometry::new(2, true, true);
        assert_eq!(v_dec.width, geom.width as u32);
        assert_eq!(v_dec.height, (geom.height * 3 + 8) as u32);

        // Verify all three theme backgrounds and inks exist in their respective panels.
        assert_eq!(
            v_dec.pixel(geom.lcd_x, geom.lcd_y),
            LcdTheme::Monochrome.colors().1
        );
        let y1 = geom.height + 4;
        assert_eq!(
            v_dec.pixel(geom.lcd_x, y1 + geom.lcd_y),
            LcdTheme::MonochromeDim.colors().0
        );
        assert_eq!(
            v_dec.pixel(geom.lcd_x + 2, y1 + geom.lcd_y),
            LcdTheme::MonochromeDim.colors().1
        );
        let y2 = (geom.height + 4) * 2;
        assert_eq!(
            v_dec.pixel(geom.lcd_x + 4, y2 + geom.lcd_y),
            LcdTheme::MonochromeOff.colors().1
        );

        let h_opts = LcdStripOptions {
            layout: LcdStripLayout::Horizontal,
            ..v_opts
        };
        let h_png = render_lcd_strip_png(&frames, &h_opts).unwrap();
        let h_dec = decode_and_verify_png(&h_png);
        assert_eq!(h_dec.width, (geom.width * 3 + 8) as u32);
        assert_eq!(h_dec.height, geom.height as u32);
        assert_eq!(
            h_dec.pixel(geom.width + 4 + geom.lcd_x + 2, geom.lcd_y),
            LcdTheme::MonochromeDim.colors().1
        );
    }

    #[test]
    fn output_is_byte_for_byte_deterministic() {
        let mut fb = [0u8; LCD_FB_SIZE];
        for (i, slot) in fb.iter_mut().enumerate() {
            *slot = ((i * 37 + 13) & 0xff) as u8;
        }
        let opts = LcdPngOptions {
            scale: 4,
            bezel: true,
            theme: LcdTheme::Monochrome,
            label: Some("7.074.000 MHz CW".to_owned()),
        };
        let a = render_lcd_png(&fb, &opts).unwrap();
        let b = render_lcd_png(&fb, &opts).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn validates_errors_cleanly() {
        let fb = [0u8; LCD_FB_SIZE];
        assert_eq!(
            render_lcd_png(&[0u8; 10], &LcdPngOptions::default()),
            Err(LcdPngError::InvalidFramebufferSize {
                actual: 10,
                expected: LCD_FB_SIZE,
            })
        );
        assert_eq!(
            render_lcd_png(
                &fb,
                &LcdPngOptions {
                    scale: 0,
                    ..LcdPngOptions::default()
                }
            ),
            Err(LcdPngError::InvalidScale(0))
        );
        assert_eq!(
            render_lcd_png(
                &fb,
                &LcdPngOptions {
                    scale: 9,
                    ..LcdPngOptions::default()
                }
            ),
            Err(LcdPngError::InvalidScale(9))
        );
        assert_eq!(
            render_lcd_strip_png(&[], &LcdStripOptions::default()),
            Err(LcdPngError::EmptyFrames)
        );
        let too_many = vec![
            LcdStripFrame {
                fb: &fb,
                label: None,
                theme: None,
            };
            MAX_STRIP_FRAMES + 1
        ];
        assert_eq!(
            render_lcd_strip_png(&too_many, &LcdStripOptions::default()),
            Err(LcdPngError::TooManyFrames {
                actual: MAX_STRIP_FRAMES + 1,
                max: MAX_STRIP_FRAMES,
            })
        );
        assert_eq!(
            render_lcd_strip_png(
                &too_many[..1],
                &LcdStripOptions {
                    gap: MAX_STRIP_GAP + 1,
                    ..LcdStripOptions::default()
                }
            ),
            Err(LcdPngError::InvalidGap {
                actual: MAX_STRIP_GAP + 1,
                max: MAX_STRIP_GAP,
            })
        );
        assert!(LcdTheme::from_str("neon").is_err());
        assert!(LcdStripLayout::from_str("diagonal").is_err());
    }
}
