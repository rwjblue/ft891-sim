//! Pure-Rust `KiwiSDR` live I/Q WebSocket client (`ws://<host>:<port>/kiwi/<ts>/SND`).
//!
//! Connects directly to any public or local `KiwiSDR` receiver in `mod=iq` mode,
//! decodes 12 kHz or 20.25 kHz complex I/Q frames, and automatically retunes
//! the `KiwiSDR` center frequency whenever the FT-891 VFO moves outside the passband.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SND_FLAG_MODE_IQ: u8 = 0x08;
const SND_FLAG_COMPRESSED: u8 = 0x10;
const SND_FLAG_LITTLE_ENDIAN: u8 = 0x80;

const SND_HEADER_BYTES: usize = 10;
const SND_GPS_BYTES: usize = 10;
const MAX_QUEUED_IQ_FLOATS: usize = 65_536;

/// Shared snapshot of `KiwiSDR` connection and tuning state.
#[derive(Clone, Debug)]
pub struct KiwiStatus {
    /// Connected remote host:port string.
    pub endpoint: String,
    /// Current connection state label (`connecting`, `streaming`, `reconnecting`, etc.).
    pub state: String,
    /// Current `KiwiSDR` center frequency in Hz.
    pub center_hz: u32,
    /// Reported `KiwiSDR` audio/IQ sample rate in Hz (`12_000` or `20_250`).
    pub sample_rate_hz: u32,
    /// Latest S-meter reading in dBm from `KiwiSDR` SND headers.
    pub smeter_dbm: f32,
    /// Total complex frames received.
    pub frames_rx: u64,
    /// Monotonic generation bumped on center frequency or sample-rate changes.
    pub config_gen: u64,
}

struct KiwiShared {
    iq_floats: VecDeque<f32>,
    status: KiwiStatus,
}

/// Background `KiwiSDR` I/Q stream handle.
pub struct KiwiSdrClient {
    shared: Arc<Mutex<KiwiShared>>,
    target_vfo_hz: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl KiwiSdrClient {
    /// Starts a background `KiwiSDR` I/Q client connecting to `host[:port]` (default port `8073`).
    pub fn connect(
        endpoint: &str,
        initial_vfo_hz: u32,
        user: &str,
        password: &str,
    ) -> Result<Self, String> {
        let (host, port) = parse_host_port(endpoint)?;
        let normalized = format!("{host}:{port}");
        let shared = Arc::new(Mutex::new(KiwiShared {
            iq_floats: VecDeque::with_capacity(16_384),
            status: KiwiStatus {
                endpoint: normalized.clone(),
                state: "connecting".to_string(),
                center_hz: initial_vfo_hz.clamp(30_000, 30_000_000),
                sample_rate_hz: 12_000,
                smeter_dbm: -120.0,
                frames_rx: 0,
                config_gen: 0,
            },
        }));
        let target_vfo_hz = Arc::new(AtomicU32::new(initial_vfo_hz.clamp(30_000, 30_000_000)));
        let stop = Arc::new(AtomicBool::new(false));

        let s_clone = Arc::clone(&shared);
        let vfo_clone = Arc::clone(&target_vfo_hz);
        let stop_clone = Arc::clone(&stop);
        let user_owned = user.to_string();
        let pass_owned = password.to_string();

        let thread = thread::Builder::new()
            .name("ft891-kiwisdr".to_string())
            .spawn(move || {
                kiwi_worker_loop(
                    &host,
                    port,
                    &user_owned,
                    &pass_owned,
                    &s_clone,
                    &vfo_clone,
                    &stop_clone,
                );
            })
            .map_err(|e| format!("failed to spawn KiwiSDR thread: {e}"))?;

        Ok(Self {
            shared,
            target_vfo_hz,
            stop,
            thread: Some(thread),
        })
    }

    /// Updates the desired FT-891 VFO frequency; the worker retunes `KiwiSDR` automatically
    /// if the VFO moves more than 3 kHz away from the Kiwi center frequency.
    pub fn set_vfo_hz(&self, vfo_hz: u32) {
        self.target_vfo_hz
            .store(vfo_hz.clamp(30_000, 30_000_000), Ordering::Relaxed);
    }

    /// Returns a snapshot of current connection/tuning telemetry.
    pub fn status(&self) -> KiwiStatus {
        self.shared.lock().map_or_else(
            |_| KiwiStatus {
                endpoint: String::new(),
                state: "error".to_string(),
                center_hz: 14_030_000,
                sample_rate_hz: 12_000,
                smeter_dbm: -120.0,
                frames_rx: 0,
                config_gen: 0,
            },
            |g| g.status.clone(),
        )
    }

    /// Drains up to `max_frames` interleaved `[I, Q]` pairs into `out`.
    pub fn drain_iq(&self, out: &mut Vec<f32>, max_frames: usize) -> usize {
        out.clear();
        let Ok(mut g) = self.shared.lock() else {
            return 0;
        };
        let avail_frames = g.iq_floats.len() / 2;
        let take_frames = avail_frames.min(max_frames);
        out.reserve(take_frames * 2);
        for _ in 0..(take_frames * 2) {
            if let Some(v) = g.iq_floats.pop_front() {
                out.push(v);
            }
        }
        take_frames
    }
}

impl Drop for KiwiSdrClient {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn parse_host_port(spec: &str) -> Result<(String, u16), String> {
    let trimmed = spec
        .trim()
        .strip_prefix("ws://")
        .or_else(|| spec.trim().strip_prefix("http://"))
        .unwrap_or(spec.trim())
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("empty KiwiSDR host".to_string());
    }
    if let Some((h, p)) = trimmed.rsplit_once(':')
        && !h.is_empty()
        && !h.contains(']')
        && let Ok(port) = p.parse::<u16>()
    {
        return Ok((h.to_string(), port));
    }
    Ok((trimmed.to_string(), 8073))
}

fn kiwi_worker_loop(
    host: &str,
    port: u16,
    user: &str,
    password: &str,
    shared: &Arc<Mutex<KiwiShared>>,
    target_vfo_hz: &Arc<AtomicU32>,
    stop: &Arc<AtomicBool>,
) {
    let mut backoff_ms = 500u64;
    while !stop.load(Ordering::Relaxed) {
        set_state(shared, "connecting");
        match run_kiwi_session(host, port, user, password, shared, target_vfo_hz, stop) {
            Ok(()) => break,
            Err(err) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                set_state(shared, &format!("reconnecting ({err})"));
                let mut waited = 0u64;
                while waited < backoff_ms && !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(100));
                    waited += 100;
                }
                backoff_ms = (backoff_ms * 2).min(8_000);
            }
        }
    }
    set_state(shared, "stopped");
}

fn set_state(shared: &Arc<Mutex<KiwiShared>>, state: &str) {
    if let Ok(mut g) = shared.lock() {
        g.status.state = state.to_string();
    }
}

#[allow(clippy::too_many_lines)]
fn run_kiwi_session(
    host: &str,
    port: u16,
    user: &str,
    password: &str,
    shared: &Arc<Mutex<KiwiShared>>,
    target_vfo_hz: &Arc<AtomicU32>,
    stop: &Arc<AtomicBool>,
) -> Result<(), String> {
    let addr = format!("{host}:{port}")
        .to_socket_addrs()
        .map_err(|e| format!("DNS failed: {e}"))?
        .next()
        .ok_or_else(|| "no resolved socket address".to_string())?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(6))
        .map_err(|e| format!("TCP connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_nodelay(true);

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1_700_000_000u64, |d| d.as_secs());
    let path = format!("/kiwi/{ts}/SND");
    ws_client_handshake(&mut stream, host, port, &path)?;

    let mut sample_rate_hz = 12_000u32;
    let mut center_hz = target_vfo_hz
        .load(Ordering::Relaxed)
        .clamp(30_000, 30_000_000);
    let pass = if password.is_empty() { "#" } else { password };

    ws_send_text(&mut stream, &format!("SET auth t=kiwi p={pass}"))?;
    ws_send_text(&mut stream, &format!("SET ident_user={user}"))?;
    ws_send_text(&mut stream, "SET compression=0")?;
    ws_send_text(&mut stream, "SET AR OK in=12000 out=44100")?;
    ws_send_text(
        &mut stream,
        "SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain=50",
    )?;
    send_iq_tune(&mut stream, center_hz, sample_rate_hz)?;

    if let Ok(mut g) = shared.lock() {
        g.status.state = "streaming".to_string();
        g.status.center_hz = center_hz;
        g.status.sample_rate_hz = sample_rate_hz;
        g.status.config_gen = g.status.config_gen.wrapping_add(1);
        g.iq_floats.clear();
    }

    let mut last_keepalive = Instant::now();
    let mut last_retune = Instant::now();
    let mut iq_scratch = Vec::with_capacity(2048);

    while !stop.load(Ordering::Relaxed) {
        if last_keepalive.elapsed() >= Duration::from_secs(5) {
            ws_send_text(&mut stream, "SET keepalive")?;
            last_keepalive = Instant::now();
        }

        let desired = target_vfo_hz
            .load(Ordering::Relaxed)
            .clamp(30_000, 30_000_000);
        let retune_margin = (sample_rate_hz / 4).clamp(2_500, 6_000);
        if desired.abs_diff(center_hz) > retune_margin
            && last_retune.elapsed() >= Duration::from_millis(250)
        {
            center_hz = desired;
            send_iq_tune(&mut stream, center_hz, sample_rate_hz)?;
            last_retune = Instant::now();
            if let Ok(mut g) = shared.lock() {
                g.status.center_hz = center_hz;
                g.status.config_gen = g.status.config_gen.wrapping_add(1);
                g.iq_floats.clear();
            }
        }

        match ws_read_frame(&mut stream) {
            Ok(WsFrame::Timeout | WsFrame::Pong) => {}
            Ok(WsFrame::Ping(payload)) => {
                ws_send_frame(&mut stream, 0x0a, &payload)?;
            }
            Ok(WsFrame::Close) => return Err("server closed stream".to_string()),
            Ok(WsFrame::Binary(payload) | WsFrame::Text(payload)) => {
                if payload.starts_with(b"MSG ") {
                    let msg = String::from_utf8_lossy(&payload[4..]);
                    for part in msg.split_whitespace() {
                        if let Some(rate_str) = part.strip_prefix("audio_rate=")
                            && let Ok(rate) = rate_str.parse::<u32>()
                            && (8_000..=32_000).contains(&rate)
                            && rate != sample_rate_hz
                        {
                            sample_rate_hz = rate;
                            ws_send_text(&mut stream, &format!("SET AR OK in={rate} out=44100"))?;
                            send_iq_tune(&mut stream, center_hz, sample_rate_hz)?;
                            if let Ok(mut g) = shared.lock() {
                                g.status.sample_rate_hz = sample_rate_hz;
                                g.status.config_gen = g.status.config_gen.wrapping_add(1);
                                g.iq_floats.clear();
                            }
                        } else if let Some(err_str) = part.strip_prefix("too_busy=")
                            && err_str != "0"
                        {
                            return Err("KiwiSDR too busy".to_string());
                        } else if part.starts_with("badp=") && !part.ends_with("=0") {
                            return Err("KiwiSDR rejected password".to_string());
                        }
                    }
                } else if let Some(pkt) = parse_kiwi_snd_iq_packet(&payload, &mut iq_scratch)
                    && let Ok(mut g) = shared.lock()
                {
                    g.status.smeter_dbm = pkt.smeter_dbm;
                    g.status.frames_rx = g.status.frames_rx.wrapping_add(pkt.frames as u64);
                    while g.iq_floats.len() + iq_scratch.len() > MAX_QUEUED_IQ_FLOATS {
                        let _ = g.iq_floats.pop_front();
                        let _ = g.iq_floats.pop_front();
                    }
                    g.iq_floats.extend(iq_scratch.iter().copied());
                }
            }
            Err(e) => return Err(e),
        }
    }

    let _ = ws_send_frame(&mut stream, 0x08, &[]);
    Ok(())
}

fn send_iq_tune(stream: &mut TcpStream, center_hz: u32, sample_rate_hz: u32) -> Result<(), String> {
    let half_bw = ((sample_rate_hz / 2).saturating_sub(200)).clamp(5_000, 10_000);
    let freq_khz = f64::from(center_hz) / 1000.0;
    let cmd = format!("SET mod=iq low_cut=-{half_bw} high_cut={half_bw} freq={freq_khz:.3}");
    ws_send_text(stream, &cmd)
}

/// Parsed metadata from a single `KiwiSDR` binary `SND` IQ packet.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KiwiSndPacket {
    /// Raw `KiwiSDR` flags byte.
    pub flags: u8,
    /// Packet sequence number.
    pub seq: u32,
    /// S-meter estimate in dBm (`0.1 * raw - 127.0`).
    pub smeter_dbm: f32,
    /// Number of complex `(I, Q)` frames decoded into the output buffer.
    pub frames: usize,
}

/// Parses a `KiwiSDR` binary `SND` I/Q frame (`b"SND"` + 7-byte header + 10-byte GPS + `i16` I/Q pairs).
///
/// Returns `None` for non-`SND`, non-IQ, or compressed frames.
pub fn parse_kiwi_snd_iq_packet(packet: &[u8], out_iq: &mut Vec<f32>) -> Option<KiwiSndPacket> {
    out_iq.clear();
    if packet.len() < SND_HEADER_BYTES + SND_GPS_BYTES + 4 || &packet[0..3] != b"SND" {
        return None;
    }
    let flags = packet[3];
    if (flags & SND_FLAG_MODE_IQ) == 0 || (flags & SND_FLAG_COMPRESSED) != 0 {
        return None;
    }
    let seq = u32::from_le_bytes([packet[4], packet[5], packet[6], packet[7]]);
    let smeter_raw = u16::from_be_bytes([packet[8], packet[9]]);
    let smeter_dbm = f32::from(smeter_raw) * 0.1 - 127.0;

    let sample_bytes = &packet[SND_HEADER_BYTES + SND_GPS_BYTES..];
    let frames = sample_bytes.len() / 4;
    if frames == 0 {
        return None;
    }
    let little_endian = (flags & SND_FLAG_LITTLE_ENDIAN) != 0;
    out_iq.reserve(frames * 2);
    for chunk in sample_bytes.chunks_exact(4) {
        let (i_raw, q_raw) = if little_endian {
            (
                i16::from_le_bytes([chunk[0], chunk[1]]),
                i16::from_le_bytes([chunk[2], chunk[3]]),
            )
        } else {
            (
                i16::from_be_bytes([chunk[0], chunk[1]]),
                i16::from_be_bytes([chunk[2], chunk[3]]),
            )
        };
        out_iq.push(f32::from(i_raw) / 32_768.0);
        out_iq.push(f32::from(q_raw) / 32_768.0);
    }

    Some(KiwiSndPacket {
        flags,
        seq,
        smeter_dbm,
        frames,
    })
}

/* ---- Minimal RFC 6455 Client Codec ---- */

enum WsFrame {
    Timeout,
    Text(Vec<u8>),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong,
    Close,
}

fn generate_ws_key() -> String {
    use std::sync::atomic::AtomicU64;
    static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = u64::from(std::process::id());
    let mut s0 = (nanos as u64) ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut s1 = ((nanos >> 64) as u64) ^ pid.rotate_left(17) ^ 0xa076_1d64_78bd_642f;
    // SplitMix64 mixing into a 16-byte RFC 6455 nonce.
    let mix = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    s0 = mix(s0);
    s1 = mix(s1 ^ s0);
    let mut nonce = [0u8; 16];
    nonce[..8].copy_from_slice(&s0.to_le_bytes());
    nonce[8..].copy_from_slice(&s1.to_le_bytes());
    base64_encode_16(&nonce)
}

fn base64_encode_16(bytes: &[u8; 16]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(24);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

fn ws_client_handshake(
    stream: &mut TcpStream,
    host: &str,
    port: u16,
    path: &str,
) -> Result<(), String> {
    let key = generate_ws_key();
    let req = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\n\
         Sec-WebSocket-Version: 13\r\n\
         User-Agent: ft891-rig/0.1\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("WS handshake write failed: {e}"))?;

    let mut header_buf = Vec::with_capacity(512);
    let mut byte = [0u8; 1];
    let deadline = Instant::now() + Duration::from_secs(6);
    while header_buf.len() < 8192 {
        if Instant::now() > deadline {
            return Err("WS handshake timed out".to_string());
        }
        match stream.read(&mut byte) {
            Ok(0) => return Err("EOF during WS handshake".to_string()),
            Ok(_) => {
                header_buf.push(byte[0]);
                if header_buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
            }
            Err(e) => return Err(format!("WS handshake read failed: {e}")),
        }
    }
    let resp = String::from_utf8_lossy(&header_buf);
    let first_line = resp.lines().next().unwrap_or_default();
    if !first_line.contains(" 101 ") {
        return Err(format!("WS upgrade rejected: {first_line}"));
    }
    Ok(())
}

fn ws_send_text(stream: &mut TcpStream, text: &str) -> Result<(), String> {
    ws_send_frame(stream, 0x01, text.as_bytes())
}

fn ws_send_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> Result<(), String> {
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    let mut buf = Vec::with_capacity(14 + payload.len());
    buf.push(0x80 | (opcode & 0x0f));
    if payload.len() < 126 {
        buf.push(0x80 | (payload.len() as u8));
    } else if u16::try_from(payload.len()).is_ok() {
        buf.push(0x80 | 0x7e);
        buf.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        buf.push(0x80 | 0x7f);
        buf.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    buf.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        buf.push(b ^ mask[i & 3]);
    }
    stream
        .write_all(&buf)
        .map_err(|e| format!("WS send failed: {e}"))
}

fn read_exact_blocking(stream: &mut TcpStream, buf: &mut [u8]) -> Result<(), String> {
    let mut off = 0;
    let deadline = Instant::now() + Duration::from_secs(5);
    while off < buf.len() {
        match stream.read(&mut buf[off..]) {
            Ok(0) => return Err("EOF on WebSocket".to_string()),
            Ok(n) => off += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if Instant::now() > deadline {
                    return Err("WebSocket read stalled mid-frame".to_string());
                }
            }
            Err(e) => return Err(format!("WS read error: {e}")),
        }
    }
    Ok(())
}

fn ws_read_frame(stream: &mut TcpStream) -> Result<WsFrame, String> {
    let mut hdr = [0u8; 2];
    match stream.read(&mut hdr[0..1]) {
        Ok(0) => return Ok(WsFrame::Close),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
            return Ok(WsFrame::Timeout);
        }
        Err(e) => return Err(format!("WS read error: {e}")),
    }
    read_exact_blocking(stream, &mut hdr[1..2])?;

    let opcode = hdr[0] & 0x0f;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = hdr[1] & 0x7f;
    let payload_len = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            read_exact_blocking(stream, &mut ext)?;
            usize::from(u16::from_be_bytes(ext))
        }
        _ => {
            let mut ext = [0u8; 8];
            read_exact_blocking(stream, &mut ext)?;
            let raw = u64::from_be_bytes(ext);
            if raw > 1_048_576 {
                return Err(format!("WS frame too large ({raw} bytes)"));
            }
            raw as usize
        }
    };

    let mut mask = [0u8; 4];
    if masked {
        read_exact_blocking(stream, &mut mask)?;
    }
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        read_exact_blocking(stream, &mut payload)?;
    }
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
    }

    match opcode {
        0x01 => Ok(WsFrame::Text(payload)),
        0x02 => Ok(WsFrame::Binary(payload)),
        0x08 => Ok(WsFrame::Close),
        0x09 => Ok(WsFrame::Ping(payload)),
        0x0a => Ok(WsFrame::Pong),
        _ => Ok(WsFrame::Timeout),
    }
}

/// Rewrites the `Host:` header in an HTTP WebSocket upgrade request to `upstream_host`.
fn rewrite_http_host_header(req: &[u8], upstream_host: &str) -> Vec<u8> {
    let Some(hdr_end) = req.windows(4).position(|w| w == b"\r\n\r\n") else {
        return req.to_vec();
    };
    let head = String::from_utf8_lossy(&req[..hdr_end]);
    let mut out = String::with_capacity(req.len() + 32);
    let mut saw_host = false;
    for (idx, line) in head.split("\r\n").enumerate() {
        if idx > 0 {
            out.push_str("\r\n");
        }
        if idx > 0
            && line
                .get(..5)
                .is_some_and(|p| p.eq_ignore_ascii_case("host:"))
        {
            out.push_str("Host: ");
            out.push_str(upstream_host);
            saw_host = true;
        } else {
            out.push_str(line);
        }
    }
    if !saw_host {
        out.push_str("\r\nHost: ");
        out.push_str(upstream_host);
    }
    out.push_str("\r\n\r\n");
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(&req[hdr_end + 4..]);
    bytes
}

fn relay_single_client(mut client: TcpStream, target_host: &str, target_port: u16) {
    let _ = client.set_nodelay(true);
    let _ = client.set_read_timeout(Some(Duration::from_secs(5)));

    let mut req = Vec::with_capacity(1024);
    let mut tmp = [0u8; 1024];
    let mut found_end = false;
    while req.len() < 8192 {
        match client.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                req.extend_from_slice(&tmp[..n]);
                if req.windows(4).any(|w| w == b"\r\n\r\n") {
                    found_end = true;
                    break;
                }
            }
        }
    }
    if !found_end {
        return;
    }

    let upstream_spec = format!("{target_host}:{target_port}");
    let Ok(mut addrs) = upstream_spec.to_socket_addrs() else {
        return;
    };
    let Some(upstream_addr) = addrs.next() else {
        return;
    };
    let Ok(mut upstream) = TcpStream::connect_timeout(&upstream_addr, Duration::from_secs(6))
    else {
        return;
    };
    let _ = upstream.set_nodelay(true);
    let _ = client.set_read_timeout(None);

    let rewritten = rewrite_http_host_header(&req, &upstream_spec);
    if upstream.write_all(&rewritten).is_err() {
        return;
    }

    let (Ok(mut c_read), Ok(mut u_write)) = (client.try_clone(), upstream.try_clone()) else {
        return;
    };
    let t = thread::spawn(move || {
        let _ = io::copy(&mut c_read, &mut u_write);
        let _ = u_write.shutdown(std::net::Shutdown::Both);
        let _ = c_read.shutdown(std::net::Shutdown::Both);
    });
    let _ = io::copy(&mut upstream, &mut client);
    let _ = client.shutdown(std::net::Shutdown::Both);
    let _ = upstream.shutdown(std::net::Shutdown::Both);
    let _ = t.join();
}

/// Runs a loopback-only WebSocket TCP relay forwarding `ws://<bind_addr>/...` strictly
/// to the configured `KiwiSDR` `target_endpoint` (`host[:port]`).
///
/// Allows HTTPS browser simulator sessions (e.g. `https://ft891.n1rwj.com/simulator.html`)
/// to connect to plain-HTTP `KiwiSDR` receivers via `ws://127.0.0.1:<port>` without mixed-content
/// blocks or SSRF exposure.
pub fn run_kiwi_ws_relay(
    bind_addr: &str,
    target_endpoint: &str,
    stop: &AtomicBool,
) -> Result<(), String> {
    let sock_addr: SocketAddr = bind_addr.parse().map_err(|_| {
        format!("invalid --kiwi-relay bind address '{bind_addr}' (expected e.g. 127.0.0.1:8074)")
    })?;
    if !sock_addr.ip().is_loopback() {
        return Err(format!(
            "--kiwi-relay must bind to a loopback address (127.0.0.1 or [::1]), got '{bind_addr}'"
        ));
    }
    let (target_host, target_port) = parse_host_port(target_endpoint)?;
    let listener = TcpListener::bind(sock_addr)
        .map_err(|e| format!("failed to bind --kiwi-relay on {sock_addr}: {e}"))?;
    let actual_addr = listener.local_addr().unwrap_or(sock_addr);
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to set relay nonblocking: {e}"))?;

    eprintln!(
        "KiwiSDR loopback WebSocket relay listening on ws://{actual_addr} -> ws://{target_host}:{target_port}"
    );
    eprintln!("Press Ctrl+C to stop.");

    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let h = target_host.clone();
                thread::spawn(move || relay_single_client(stream, &h, target_port));
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_big_endian_and_little_endian_kiwi_snd_iq_packets() {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(b"SND");
        pkt.push(SND_FLAG_MODE_IQ);
        pkt.extend_from_slice(&42u32.to_le_bytes());
        pkt.extend_from_slice(&470u16.to_be_bytes()); // -80.0 dBm
        pkt.extend_from_slice(&[0u8; SND_GPS_BYTES]);
        pkt.extend_from_slice(&16_384i16.to_be_bytes());
        pkt.extend_from_slice(&(-8_192i16).to_be_bytes());

        let mut out = Vec::new();
        let meta = parse_kiwi_snd_iq_packet(&pkt, &mut out).expect("valid BE IQ packet");
        assert_eq!(meta.seq, 42);
        assert_eq!(meta.frames, 1);
        assert!((meta.smeter_dbm - (-80.0)).abs() < 0.05);
        assert!((out[0] - 0.5).abs() < 1e-4);
        assert!((out[1] + 0.25).abs() < 1e-4);

        // Little-endian variant
        pkt[3] = SND_FLAG_MODE_IQ | SND_FLAG_LITTLE_ENDIAN;
        pkt[20..22].copy_from_slice(&(-16_384i16).to_le_bytes());
        pkt[22..24].copy_from_slice(&8_192i16.to_le_bytes());
        let meta_le = parse_kiwi_snd_iq_packet(&pkt, &mut out).expect("valid LE IQ packet");
        assert_eq!(meta_le.frames, 1);
        assert!((out[0] + 0.5).abs() < 1e-4);
        assert!((out[1] - 0.25).abs() < 1e-4);
    }

    #[test]
    fn rejects_non_iq_or_compressed_kiwi_packets() {
        let mut pkt = vec![0u8; 32];
        pkt[0..3].copy_from_slice(b"SND");
        pkt[3] = 0x00; // audio-only
        let mut out = Vec::new();
        assert!(parse_kiwi_snd_iq_packet(&pkt, &mut out).is_none());

        pkt[3] = SND_FLAG_MODE_IQ | SND_FLAG_COMPRESSED;
        assert!(parse_kiwi_snd_iq_packet(&pkt, &mut out).is_none());
    }

    #[test]
    fn generates_valid_fresh_16_byte_rfc6455_ws_keys() {
        let k1 = generate_ws_key();
        let k2 = generate_ws_key();
        assert_eq!(k1.len(), 24);
        assert!(k1.ends_with("=="));
        assert_eq!(k2.len(), 24);
        assert!(k2.ends_with("=="));
        assert_ne!(k1, k2);
        // Verify known 16-byte vector encodes to RFC 6455 §1.3 example key
        let rfc_nonce: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
            0x0f, 0x10,
        ];
        assert_eq!(base64_encode_16(&rfc_nonce), "AQIDBAUGBwgJCgsMDQ4PEA==");
    }

    #[test]
    fn parses_host_port_with_default_8073() {
        assert_eq!(
            parse_host_port("kiwisdr.example.org").unwrap(),
            ("kiwisdr.example.org".to_string(), 8073)
        );
        assert_eq!(
            parse_host_port("ws://192.168.1.50:8074/").unwrap(),
            ("192.168.1.50".to_string(), 8074)
        );
    }

    #[test]
    fn kiwi_ws_relay_rejects_non_loopback_and_forwards_with_rewritten_host() {
        let stop = AtomicBool::new(true);
        assert!(run_kiwi_ws_relay("0.0.0.0:8074", "example.org:8073", &stop).is_err());

        let upstream = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let up_port = upstream.local_addr().unwrap().port();
        let up_thread = thread::spawn(move || {
            let (mut s, _) = upstream.accept().expect("accept relay");
            let mut buf = [0u8; 512];
            let n = s.read(&mut buf).expect("read upgrade");
            let text = String::from_utf8_lossy(&buf[..n]).into_owned();
            s.write_all(b"HTTP/1.1 101 Switching Protocols\r\n\r\nPING")
                .expect("write response");
            text
        });

        let relay_listener = TcpListener::bind("127.0.0.1:0").expect("bind mock relay");
        let relay_port = relay_listener.local_addr().unwrap().port();
        let relay_thread = thread::spawn(move || {
            let (client, _) = relay_listener.accept().expect("accept browser");
            relay_single_client(client, "127.0.0.1", up_port);
        });

        let mut browser = TcpStream::connect(("127.0.0.1", relay_port)).expect("connect relay");
        browser
            .write_all(
                b"GET /kiwi/12345/SND HTTP/1.1\r\nHost: 127.0.0.1:8074\r\nUpgrade: websocket\r\n\r\n",
            )
            .expect("send upgrade");
        let mut resp = Vec::new();
        browser.read_to_end(&mut resp).expect("read relay reply");

        let seen = up_thread.join().expect("upstream thread");
        relay_thread.join().expect("relay thread");
        assert!(
            seen.contains(&format!("Host: 127.0.0.1:{up_port}\r\n")),
            "expected rewritten Host header, got: {seen}"
        );
        assert!(resp.ends_with(b"PING"));
    }
}
