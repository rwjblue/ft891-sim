//! Pure-Rust Yaesu FT-891 `.ZIP`, `.SFL`, `.bin`, and DSP `.dat` firmware loaders.
//!
//! Decodes Yaesu's 43-byte additive SFL stream cipher (Motorola S-record
//! container) and standard PKZIP Store/Deflate archives locally with zero
//! proprietary binary content embedded.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ft891_sim_core::board::FLASH_SIZE;
use ft891_sim_core::dsp_board::DSP_L2_SIZE;

const SFL_CIPHER_TABLE: [u8; 43] = [
    0x1e, 0x27, 0x1b, 0x12, 0x11, 0x16, 0x19, 0x17, 0x24, 0x25, 0x29, 0x1c, 0x0d, 0x0b, 0x06, 0x04,
    0x03, 0x01, 0x02, 0x05, 0x07, 0x0c, 0x0e, 0x0f, 0x18, 0x1d, 0x20, 0x22, 0x2a, 0x2b, 0x08, 0x09,
    0x0a, 0x10, 0x13, 0x14, 0x15, 0x1a, 0x1f, 0x21, 0x28, 0x23, 0x26,
];

/// Decoded firmware bundle ready to load into [`ft891_sim_core::board::Board`].
pub struct FirmwareBundle {
    /// 384 KiB decoded MAIN H8SX/1653 flash image.
    pub main_flash: Vec<u8>,
    /// 384 KiB decoded PANEL H8SX/1653 flash image.
    pub panel_flash: Vec<u8>,
    /// Optional TI C674x DSP `.dat` boot table or raw 256 KiB L2 binary.
    pub dsp_image: Option<DspImage>,
    /// Human-readable source labels for startup diagnostics.
    pub main_label: String,
    /// Human-readable PANEL source label.
    pub panel_label: String,
    /// Human-readable DSP source label.
    pub dsp_label: Option<String>,
}

/// Either a TI boot-table `.dat` file or a pre-decoded raw L2 binary image.
pub enum DspImage {
    /// TI boot-table `.dat` bytes (loaded via `Board::load_dsp_dat`).
    Dat(Vec<u8>),
    /// Raw L2 RAM image bytes (loaded via `Board::load_dsp_bin`).
    RawBin(Vec<u8>),
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn hex_byte(s: &[u8], pos: usize) -> Option<u8> {
    let hi = hex_nibble(*s.get(pos)?)?;
    let lo = hex_nibble(*s.get(pos + 1)?)?;
    Some((hi << 4) | lo)
}

enum SrecRecord {
    Skip,
    End,
    Data { addr: usize, data: Vec<u8> },
}

fn parse_srec(rec: &[u8]) -> Result<SrecRecord, String> {
    if rec.len() < 4 || rec[0] != b'S' {
        return Err("invalid S-record header".to_string());
    }
    let rtype = rec[1];
    let count = usize::from(hex_byte(rec, 2).ok_or_else(|| "invalid S-record count".to_string())?);
    if count < 2 || rec.len() < 4 + count * 2 {
        return Err(format!("truncated S{} record", char::from(rtype)));
    }
    let mut sum = count as u8;
    for i in 0..count {
        let byte = hex_byte(rec, 4 + i * 2)
            .ok_or_else(|| format!("invalid hex in S{} record", char::from(rtype)))?;
        sum = sum.wrapping_add(byte);
    }
    if sum != 0xff {
        return Err(format!("bad checksum in S{} record", char::from(rtype)));
    }

    match rtype {
        b'7'..=b'9' => Ok(SrecRecord::End),
        b'1'..=b'3' => {
            let addr_bytes = usize::from(rtype - b'0') + 1;
            if count < addr_bytes + 1 {
                return Err(format!("invalid S{} byte count", char::from(rtype)));
            }
            let data_len = count - addr_bytes - 1;
            let mut addr = 0usize;
            for i in 0..addr_bytes {
                let b = hex_byte(rec, 4 + i * 2).unwrap_or(0);
                addr = (addr << 8) | usize::from(b);
            }
            let mut data = Vec::with_capacity(data_len);
            let data_start = 4 + addr_bytes * 2;
            for i in 0..data_len {
                let b = hex_byte(rec, data_start + i * 2).unwrap_or(0);
                data.push(b);
            }
            Ok(SrecRecord::Data { addr, data })
        }
        _ => Ok(SrecRecord::Skip),
    }
}

/// Decodes a Yaesu FT-891 `.SFL` file into a 393,216-byte (`0x60000`) flash image.
pub fn decode_sfl(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut image = vec![0xffu8; FLASH_SIZE];
    let mut pos = 0usize;
    let mut ctr = 0usize;
    let mut vs_seen = false;
    let mut data_records = 0usize;

    while pos < raw.len() {
        let mut end = pos;
        while end < raw.len() && raw[end] != b'\n' {
            end += 1;
        }
        let mut line_end = end;
        if line_end > pos && raw[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        let line = &raw[pos..line_end];
        pos = if end < raw.len() { end + 1 } else { raw.len() };

        if line.is_empty() || line[0] == b';' {
            continue;
        }

        let (prefix, enc_slice) = if line.len() >= 2 && line[0] == b'V' && line[1] == b'S' {
            vs_seen = true;
            (&b"S0"[..], &line[2..])
        } else if !vs_seen {
            continue;
        } else {
            (&b""[..], line)
        };

        let mut decoded = Vec::with_capacity(prefix.len() + enc_slice.len());
        decoded.extend_from_slice(prefix);
        for &b in enc_slice {
            let plain = b.wrapping_sub(SFL_CIPHER_TABLE[ctr]);
            ctr = (ctr + 1) % SFL_CIPHER_TABLE.len();
            decoded.push(plain);
        }

        match parse_srec(&decoded)? {
            SrecRecord::Skip => {}
            SrecRecord::End => {
                if data_records == 0 {
                    return Err("SFL ended before any firmware data records".to_string());
                }
                return Ok(image);
            }
            SrecRecord::Data { addr, data } => {
                data_records += 1;
                if addr >= FLASH_SIZE || data.len() > FLASH_SIZE - addr {
                    return Err(format!("S-record outside flash bounds at 0x{addr:x}"));
                }
                image[addr..addr + data.len()].copy_from_slice(&data);
            }
        }
    }

    if !vs_seen {
        return Err("no VS record found — not a valid Yaesu .SFL file".to_string());
    }
    if data_records == 0 {
        return Err("SFL contained no firmware data records".to_string());
    }
    Ok(image)
}

fn has_ext(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Decodes either a raw 384 KiB `.bin` flash image or an encrypted `.SFL` file.
pub fn decode_flash_bytes(raw: &[u8], name: &str) -> Result<Vec<u8>, String> {
    if raw.len() == FLASH_SIZE && !has_ext(name, "sfl") {
        return Ok(raw.to_vec());
    }
    if raw.len() >= 4 && &raw[0..4] == b"PK\x03\x04" {
        return Err(format!(
            "{name} is a ZIP archive — pass it with --zip instead"
        ));
    }
    decode_sfl(raw)
}

fn rd_le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Extracts firmware candidate entries (`.sfl`, `.bin`, `.dat`) from a standard ZIP archive.
#[allow(clippy::too_many_lines)]
pub fn extract_zip_firmware_entries(zip: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, String> {
    if zip.len() < 22 {
        return Err("file is too small to be a valid ZIP archive".to_string());
    }
    let min_pos = zip.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    let mut p = zip.len() - 22;
    loop {
        if rd_le32(zip, p) == 0x0605_4b50 {
            let comment_len = usize::from(rd_le16(zip, p + 20));
            if p + 22 + comment_len == zip.len() {
                eocd_pos = Some(p);
                break;
            }
        }
        if p == min_pos {
            break;
        }
        p -= 1;
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP End of Central Directory not found".to_string())?;
    let total_entries = usize::from(rd_le16(zip, eocd + 10));
    let cd_size = rd_le32(zip, eocd + 12) as usize;
    let cd_offset = rd_le32(zip, eocd + 16) as usize;
    if total_entries == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff {
        return Err("ZIP64 archives are not supported".to_string());
    }
    if cd_offset.saturating_add(cd_size) > eocd {
        return Err("corrupt ZIP central directory bounds".to_string());
    }

    let mut entries = BTreeMap::new();
    let mut pos = cd_offset;
    let cd_end = cd_offset + cd_size;

    for _ in 0..total_entries {
        if pos + 46 > cd_end || rd_le32(zip, pos) != 0x0201_4b50 {
            return Err("corrupt ZIP central directory entry".to_string());
        }
        let flags = rd_le16(zip, pos + 8);
        let method = rd_le16(zip, pos + 10);
        let comp_size = rd_le32(zip, pos + 20) as usize;
        let uncomp_size = rd_le32(zip, pos + 24) as usize;
        let name_len = usize::from(rd_le16(zip, pos + 28));
        let extra_len = usize::from(rd_le16(zip, pos + 30));
        let comment_len = usize::from(rd_le16(zip, pos + 32));
        let local_off = rd_le32(zip, pos + 42) as usize;

        if pos + 46 + name_len > cd_end {
            return Err("corrupt ZIP entry filename length".to_string());
        }
        let name = String::from_utf8_lossy(&zip[pos + 46..pos + 46 + name_len]).into_owned();
        pos = pos
            .saturating_add(46)
            .saturating_add(name_len)
            .saturating_add(extra_len)
            .saturating_add(comment_len);

        if name.ends_with('/') {
            continue;
        }
        let base_name = name.rsplit(['/', '\\']).next().unwrap_or(&name);
        let is_fw =
            has_ext(base_name, "sfl") || has_ext(base_name, "bin") || has_ext(base_name, "dat");
        if !is_fw {
            continue;
        }
        if (flags & 1) != 0 {
            return Err(format!("ZIP entry {name} is encrypted"));
        }
        if local_off + 30 > zip.len() || rd_le32(zip, local_off) != 0x0403_4b50 {
            return Err(format!("corrupt local header for ZIP entry {name}"));
        }
        let l_name_len = usize::from(rd_le16(zip, local_off + 26));
        let l_extra_len = usize::from(rd_le16(zip, local_off + 28));
        let data_start = local_off
            .saturating_add(30)
            .saturating_add(l_name_len)
            .saturating_add(l_extra_len);
        if data_start.saturating_add(comp_size) > zip.len() {
            return Err(format!("ZIP entry {name} exceeds archive bounds"));
        }
        let comp = &zip[data_start..data_start + comp_size];
        let out = match method {
            0 => comp.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec(comp)
                .map_err(|e| format!("failed to deflate ZIP entry {name}: {e:?}"))?,
            other => {
                return Err(format!(
                    "unsupported ZIP compression method {other} for {name}"
                ));
            }
        };
        if out.len() != uncomp_size {
            return Err(format!(
                "ZIP size mismatch for {name}: expected {uncomp_size}, got {}",
                out.len()
            ));
        }
        entries.insert(name, out);
    }

    Ok(entries)
}

/// Loads `MAIN`, `PANEL`, and optional `DSP` images from an official Yaesu `.zip` update archive.
pub fn load_from_zip(path: &Path) -> Result<FirmwareBundle, String> {
    let zip_bytes =
        fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    load_from_zip_bytes(&zip_bytes)
}

/// Decodes `MAIN`, `PANEL`, and optional `DSP` images from in-memory `.zip` bytes.
pub fn load_from_zip_bytes(zip_bytes: &[u8]) -> Result<FirmwareBundle, String> {
    let entries = extract_zip_firmware_entries(zip_bytes)?;
    let mut main_flash = None;
    let mut main_label = String::new();
    let mut panel_flash = None;
    let mut panel_label = String::new();
    let mut dsp_image = None;
    let mut dsp_label = None;

    for (entry_path, raw) in entries {
        let base = entry_path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(&entry_path)
            .to_string();
        let lower = base.to_ascii_lowercase();

        if has_ext(&base, "dat") {
            let prefer = lower.contains("v0205") || dsp_image.is_none();
            if prefer {
                dsp_image = Some(DspImage::Dat(raw));
                dsp_label = Some(base);
            }
            continue;
        }
        if !has_ext(&base, "sfl") && !has_ext(&base, "bin") {
            continue;
        }
        let Ok(decoded) = decode_flash_bytes(&raw, &base) else {
            continue;
        };
        if lower.contains("_m_") || lower.contains("main") {
            main_flash = Some(decoded);
            main_label = base;
        } else if lower.contains("_p_") || lower.contains("panel") {
            panel_flash = Some(decoded);
            panel_label = base;
        }
    }

    let main_flash = main_flash.ok_or_else(|| {
        "could not find MAIN firmware (*_M_*.SFL / *main*.bin) inside ZIP".to_string()
    })?;
    let panel_flash = panel_flash.ok_or_else(|| {
        "could not find PANEL firmware (*_P_*.SFL / *panel*.bin) inside ZIP".to_string()
    })?;

    Ok(FirmwareBundle {
        main_flash,
        panel_flash,
        dsp_image,
        main_label,
        panel_label,
        dsp_label,
    })
}

/// Loads `MAIN`, `PANEL`, and optional `DSP` firmware from explicit file paths.
pub fn load_from_files(
    main_path: &Path,
    panel_path: &Path,
    dsp_path: Option<&Path>,
) -> Result<FirmwareBundle, String> {
    let main_raw =
        fs::read(main_path).map_err(|e| format!("failed to read {}: {e}", main_path.display()))?;
    let panel_raw = fs::read(panel_path)
        .map_err(|e| format!("failed to read {}: {e}", panel_path.display()))?;
    let main_label = main_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("main")
        .to_string();
    let panel_label = panel_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("panel")
        .to_string();
    let main_flash = decode_flash_bytes(&main_raw, &main_label)?;
    let panel_flash = decode_flash_bytes(&panel_raw, &panel_label)?;

    let (dsp_image, dsp_label) = if let Some(dp) = dsp_path {
        let raw = fs::read(dp).map_err(|e| format!("failed to read {}: {e}", dp.display()))?;
        let label = dp
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("dsp")
            .to_string();
        let img = if has_ext(&label, "dat") {
            DspImage::Dat(raw)
        } else if raw.len() <= DSP_L2_SIZE {
            DspImage::RawBin(raw)
        } else {
            return Err(format!(
                "DSP image {} ({} bytes) exceeds 256 KiB L2 RAM",
                dp.display(),
                raw.len()
            ));
        };
        (Some(img), Some(label))
    } else {
        (None, None)
    };

    Ok(FirmwareBundle {
        main_flash,
        panel_flash,
        dsp_image,
        main_label,
        panel_label,
        dsp_label,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_sfl_line(srec: &str, ctr: &mut usize) -> Vec<u8> {
        let bytes = srec.as_bytes();
        let mut out = Vec::new();
        let payload = if bytes.starts_with(b"S0") {
            out.extend_from_slice(b"VS");
            &bytes[2..]
        } else {
            bytes
        };
        for &b in payload {
            out.push(b.wrapping_add(SFL_CIPHER_TABLE[*ctr]));
            *ctr = (*ctr + 1) % SFL_CIPHER_TABLE.len();
        }
        out.extend_from_slice(b"\r\n");
        out
    }

    fn make_srec(rtype: char, addr: u32, addr_bytes: usize, data: &[u8]) -> String {
        use std::fmt::Write as _;
        let count = (addr_bytes + data.len() + 1) as u8;
        let mut sum = count;
        let mut s = format!("S{rtype}{count:02X}");
        for i in (0..addr_bytes).rev() {
            let b = ((addr >> (i * 8)) & 0xff) as u8;
            sum = sum.wrapping_add(b);
            let _ = write!(s, "{b:02X}");
        }
        for &b in data {
            sum = sum.wrapping_add(b);
            let _ = write!(s, "{b:02X}");
        }
        let cksum = !sum;
        let _ = write!(s, "{cksum:02X}");
        s
    }

    #[test]
    fn decode_sfl_roundtrips_synthetic_records() {
        let s0 = make_srec('0', 0, 2, b"HDR");
        let s2 = make_srec('2', 0x0010, 3, &[0xde, 0xad, 0xbe, 0xef]);
        let s8 = make_srec('8', 0, 3, &[]);
        let mut ctr = 0;
        let mut raw = b"; comment\r\n".to_vec();
        raw.extend_from_slice(&encode_sfl_line(&s0, &mut ctr));
        raw.extend_from_slice(&encode_sfl_line(&s2, &mut ctr));
        raw.extend_from_slice(&encode_sfl_line(&s8, &mut ctr));

        let img = decode_sfl(&raw).expect("synthetic SFL must decode");
        assert_eq!(img.len(), FLASH_SIZE);
        assert_eq!(&img[0x10..0x14], &[0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(img[0], 0xff);
    }

    #[test]
    fn extract_zip_handles_stored_firmware_bundle() {
        // Build a minimal PKZIP (method 0 store) with MAIN, PANEL, and DSP entries.
        let main_bin = vec![0x11u8; FLASH_SIZE];
        let panel_bin = vec![0x22u8; FLASH_SIZE];
        let dsp_dat = vec![0x33u8; 64];
        let files: [(&str, &[u8]); 3] = [
            ("FT-891/AH065_M_V0110.bin", &main_bin),
            ("FT-891/AH065_P_V0101.bin", &panel_bin),
            ("FT-891/AH065_D_V0205.DAT", &dsp_dat),
        ];

        let mut zip = Vec::new();
        let mut offsets = Vec::new();
        for (name, data) in files {
            offsets.push(zip.len() as u32);
            zip.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
            zip.extend_from_slice(data);
        }
        let cd_start = zip.len() as u32;
        for ((name, data), off) in files.iter().zip(offsets.iter()) {
            zip.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&off.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
        }
        let cd_size = (zip.len() as u32) - cd_start;
        zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_start.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let bundle = load_from_zip_bytes(&zip).expect("ZIP bundle must load");
        assert_eq!(bundle.main_flash[0], 0x11);
        assert_eq!(bundle.panel_flash[0], 0x22);
        assert_eq!(bundle.dsp_label.as_deref(), Some("AH065_D_V0205.DAT"));
    }
}
