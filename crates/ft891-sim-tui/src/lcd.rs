//! 160x48 1-bpp page-major FT-891 LCD framebuffer renderers (Unicode half-blocks and Braille).

use ft891_sim_core::board::{LCD_HEIGHT, LCD_WIDTH};

/// Returns `true` if pixel `(x, y)` is lit in PANEL's 6-page x 160-column LCD framebuffer.
#[inline]
pub fn lcd_pixel(fb: &[u8], x: usize, y: usize) -> bool {
    if x >= LCD_WIDTH || y >= LCD_HEIGHT {
        return false;
    }
    let page = y >> 3;
    let bit = y & 7;
    fb.get(page * LCD_WIDTH + x)
        .is_some_and(|&byte| ((byte >> bit) & 1) != 0)
}

/// Counts lit pixels inside the half-open rectangle `[x0, x1) x [y0, y1)`.
pub fn lcd_region_popcount(fb: &[u8], x0: usize, y0: usize, x1: usize, y1: usize) -> usize {
    let x_end = x1.min(LCD_WIDTH);
    let y_end = y1.min(LCD_HEIGHT);
    let mut count = 0usize;
    for y in y0..y_end {
        for x in x0..x_end {
            if lcd_pixel(fb, x, y) {
                count += 1;
            }
        }
    }
    count
}

/// Renders the 160x48 LCD framebuffer to 24 rows x 160 Unicode half-block characters (`▀`, `▄`, `█`, ` `).
pub fn render_lcd_halfblocks(fb: &[u8]) -> Vec<String> {
    let mut rows = Vec::with_capacity(LCD_HEIGHT / 2);
    for y in (0..LCD_HEIGHT).step_by(2) {
        let mut line = String::with_capacity(LCD_WIDTH * 3);
        for x in 0..LCD_WIDTH {
            let top = lcd_pixel(fb, x, y);
            let bot = lcd_pixel(fb, x, y + 1);
            let ch = match (top, bot) {
                (false, false) => ' ',
                (true, false) => '▀',
                (false, true) => '▄',
                (true, true) => '█',
            };
            line.push(ch);
        }
        rows.push(line);
    }
    rows
}

/// Renders the 160x48 LCD framebuffer to 12 rows x 80 compact Unicode Braille characters (`⠀`..`⣿`).
pub fn render_lcd_braille(fb: &[u8]) -> Vec<String> {
    const DOT_BITS: [(usize, usize, u8); 8] = [
        (0, 0, 0x01),
        (0, 1, 0x02),
        (0, 2, 0x04),
        (0, 3, 0x40),
        (1, 0, 0x08),
        (1, 1, 0x10),
        (1, 2, 0x20),
        (1, 3, 0x80),
    ];

    let mut rows = Vec::with_capacity(LCD_HEIGHT / 4);
    for y in (0..LCD_HEIGHT).step_by(4) {
        let mut line = String::with_capacity((LCD_WIDTH / 2) * 3);
        for x in (0..LCD_WIDTH).step_by(2) {
            let mut bits = 0u8;
            for &(dx, dy, mask) in &DOT_BITS {
                if lcd_pixel(fb, x + dx, y + dy) {
                    bits |= mask;
                }
            }
            if let Some(ch) = char::from_u32(0x2800 | u32::from(bits)) {
                line.push(ch);
            }
        }
        rows.push(line);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use ft891_sim_core::board::LCD_FB_SIZE;

    #[test]
    fn halfblock_and_braille_match_page_major_bits() {
        let mut fb = vec![0u8; LCD_FB_SIZE];
        // Column 0: bits 0, 2, 3 set (rows 0, 2, 3)
        fb[0] = 0b0000_1101;
        // Column 1: bit 1 set (row 1)
        fb[1] = 0b0000_0010;

        assert!(lcd_pixel(&fb, 0, 0));
        assert!(!lcd_pixel(&fb, 0, 1));
        assert!(lcd_pixel(&fb, 1, 1));
        assert!(!lcd_pixel(&fb, LCD_WIDTH, 0));
        assert!(!lcd_pixel(&fb, 0, LCD_HEIGHT));
        assert_eq!(lcd_region_popcount(&fb, 0, 0, 2, 4), 4);

        let hb = render_lcd_halfblocks(&fb);
        assert_eq!(hb.len(), 24);
        assert_eq!(hb[0].chars().count(), 160);
        assert_eq!(hb[0].chars().next(), Some('▀'));
        assert_eq!(hb[0].chars().nth(1), Some('▄'));
        assert_eq!(hb[0].chars().nth(2), Some(' '));
        assert_eq!(hb[1].chars().next(), Some('█'));

        let br = render_lcd_braille(&fb);
        assert_eq!(br.len(), 12);
        assert_eq!(br[0].chars().count(), 80);
        // (0,0)=0x01 | (0,2)=0x04 | (0,3)=0x40 | (1,1)=0x10 => 0x55
        assert_eq!(br[0].chars().next(), Some(char::from_u32(0x2855).unwrap()));
        assert_eq!(br[0].chars().nth(1), Some('\u{2800}'));
    }

    #[test]
    fn short_framebuffer_does_not_panic() {
        let hb = render_lcd_halfblocks(&[]);
        assert_eq!(hb.len(), 24);
        assert!(hb.iter().all(|row| row.chars().all(|c| c == ' ')));

        let br = render_lcd_braille(&[]);
        assert_eq!(br.len(), 12);
        assert!(br.iter().all(|row| row.chars().all(|c| c == '\u{2800}')));
    }
}
