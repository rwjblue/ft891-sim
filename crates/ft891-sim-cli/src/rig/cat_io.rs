//! Virtual serial port (Unix PTY) and optional raw TCP CAT server bridging
//! external ham radio software (`WSJT-X`, `FLDIGI`, `Hamlib rigctl -m 1036`,
//! `Ham2K HaLo`) directly to `Board::cat_write` / `Board::cat_read`.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;

use ft891_sim_core::board::Board;

const MAX_PENDING_TX_BYTES: usize = 8_192;
const MAX_PENDING_RX_BYTES: usize = 4_096;

/// Combined non-blocking CAT transport (optional Unix PTY + optional TCP socket).
pub struct CatBridge {
    #[cfg(unix)]
    pty: Option<UnixPty>,
    #[cfg(unix)]
    pty_tx_pending: VecDeque<u8>,
    tcp_listener: Option<TcpListener>,
    tcp_addr: Option<SocketAddr>,
    tcp_client: Option<TcpStream>,
    tcp_tx_pending: VecDeque<u8>,
    rx_pending: VecDeque<u8>,
    rx_bytes: u64,
    tx_bytes: u64,
}

impl CatBridge {
    /// Creates a new CAT bridge with optional Unix PTY (and optional symlink) and/or TCP server.
    pub fn open(
        enable_pty: bool,
        pty_link: Option<&Path>,
        tcp_bind: Option<&str>,
    ) -> Result<Self, String> {
        #[cfg(unix)]
        let pty = if enable_pty {
            Some(UnixPty::open(pty_link)?)
        } else {
            None
        };
        #[cfg(not(unix))]
        let _ = (enable_pty, pty_link);

        let (tcp_listener, tcp_addr) = if let Some(bind) = tcp_bind {
            let listener = TcpListener::bind(bind)
                .map_err(|e| format!("failed to bind TCP CAT on {bind}: {e}"))?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("failed to set TCP CAT non-blocking: {e}"))?;
            let local = listener
                .local_addr()
                .map_err(|e| format!("failed to read TCP CAT local addr: {e}"))?;
            (Some(listener), Some(local))
        } else {
            (None, None)
        };

        Ok(Self {
            #[cfg(unix)]
            pty,
            #[cfg(unix)]
            pty_tx_pending: VecDeque::with_capacity(512),
            tcp_listener,
            tcp_addr,
            tcp_client: None,
            tcp_tx_pending: VecDeque::with_capacity(512),
            rx_pending: VecDeque::with_capacity(512),
            rx_bytes: 0,
            tx_bytes: 0,
        })
    }

    /// Returns the Unix slave PTY device path (e.g. `/dev/ttys012`), if enabled.
    pub fn pty_path(&self) -> Option<&str> {
        #[cfg(unix)]
        {
            self.pty.as_ref().map(|p| p.slave_path.as_str())
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    /// Returns the bound TCP CAT socket address, if enabled.
    pub fn tcp_addr(&self) -> Option<SocketAddr> {
        self.tcp_addr
    }

    /// Returns `(bytes_from_host, bytes_to_host)` counters.
    pub fn byte_counts(&self) -> (u64, u64) {
        (self.rx_bytes, self.tx_bytes)
    }

    /// Pumps non-blocking CAT bytes between PTY/TCP peers and `board`.
    pub fn poll(&mut self, board: &mut Board) {
        // 1. Accept any waiting TCP CAT client (replaces previous client cleanly).
        if let Some(listener) = self.tcp_listener.as_ref() {
            while let Ok((stream, _peer)) = listener.accept() {
                let _ = stream.set_nonblocking(true);
                let _ = stream.set_nodelay(true);
                self.tcp_client = Some(stream);
                self.tcp_tx_pending.clear();
            }
        }

        // 2. Flush any pending host->board CAT bytes first, then read from PTY/TCP with backpressure.
        self.flush_rx_to_board(board);
        let mut buf = [0u8; 256];
        #[cfg(unix)]
        if self.rx_pending.len() < MAX_PENDING_RX_BYTES
            && let Some(pty) = self.pty.as_mut()
        {
            let room = (MAX_PENDING_RX_BYTES - self.rx_pending.len()).min(buf.len());
            let n = pty.read_nonblocking(&mut buf[..room]);
            if n > 0 {
                self.rx_pending.extend(&buf[..n]);
                self.flush_rx_to_board(board);
            }
        }

        if self.rx_pending.len() < MAX_PENDING_RX_BYTES
            && let Some(client) = self.tcp_client.as_mut()
        {
            let room = (MAX_PENDING_RX_BYTES - self.rx_pending.len()).min(buf.len());
            let mut drop_client = false;
            match client.read(&mut buf[..room]) {
                Ok(0) => drop_client = true,
                Ok(n) => {
                    self.rx_pending.extend(&buf[..n]);
                    self.flush_rx_to_board(board);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(_) => drop_client = true,
            }
            if drop_client {
                self.tcp_client = None;
                self.tcp_tx_pending.clear();
            }
        }

        // 3. Drain CAT replies from Board into per-transport queues and flush non-blocking.
        let mut out = [0u8; 256];
        let n = board.cat_read(&mut out);
        if n > 0 {
            let slice = &out[..n];
            self.tx_bytes = self.tx_bytes.wrapping_add(n as u64);
            #[cfg(unix)]
            if self.pty.is_some() {
                enqueue_bounded(&mut self.pty_tx_pending, slice);
            }
            if self.tcp_client.is_some() {
                enqueue_bounded(&mut self.tcp_tx_pending, slice);
            }
        }

        #[cfg(unix)]
        if let Some(pty) = self.pty.as_mut() {
            flush_pty_queue(pty, &mut self.pty_tx_pending);
        }
        if let Some(client) = self.tcp_client.as_mut()
            && !flush_tcp_queue(client, &mut self.tcp_tx_pending)
        {
            self.tcp_client = None;
            self.tcp_tx_pending.clear();
        }
    }

    fn flush_rx_to_board(&mut self, board: &mut Board) {
        while !self.rx_pending.is_empty() {
            let (front, _) = self.rx_pending.as_slices();
            let written = board.cat_write(front);
            if written == 0 {
                break;
            }
            self.rx_pending.drain(..written);
            self.rx_bytes = self.rx_bytes.wrapping_add(written as u64);
        }
    }
}

fn enqueue_bounded(queue: &mut VecDeque<u8>, data: &[u8]) {
    let overflow = queue
        .len()
        .saturating_add(data.len())
        .saturating_sub(MAX_PENDING_TX_BYTES);
    if overflow > 0 {
        let drop_n = overflow.min(queue.len());
        queue.drain(..drop_n);
    }
    let keep = data.len().min(MAX_PENDING_TX_BYTES);
    queue.extend(&data[data.len() - keep..]);
}

#[cfg(unix)]
fn flush_pty_queue(pty: &mut UnixPty, queue: &mut VecDeque<u8>) {
    while !queue.is_empty() {
        let (front, _) = queue.as_slices();
        let written = pty.write_nonblocking(front);
        if written == 0 {
            break;
        }
        queue.drain(..written);
    }
}

fn flush_tcp_queue(client: &mut TcpStream, queue: &mut VecDeque<u8>) -> bool {
    while !queue.is_empty() {
        let (front, _) = queue.as_slices();
        match client.write(front) {
            Ok(0) => return false,
            Ok(written) => {
                queue.drain(..written);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return false,
        }
    }
    true
}

#[cfg(unix)]
struct UnixPty {
    master_fd: libc::c_int,
    slave_fd: libc::c_int,
    slave_path: String,
    symlink: Option<PathBuf>,
}

#[cfg(unix)]
impl UnixPty {
    fn open(link_path: Option<&Path>) -> Result<Self, String> {
        let mut master: libc::c_int = -1;
        let mut slave: libc::c_int = -1;
        let mut name_buf = [0 as libc::c_char; 256];

        // SAFETY: `openpty` populates `master`, `slave`, and NUL-terminated `name_buf`.
        let rc = unsafe {
            libc::openpty(
                &raw mut master,
                &raw mut slave,
                name_buf.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("openpty failed: {}", io::Error::last_os_error()));
        }

        // Put slave TTY into raw 8N1 mode so CAT binary/ASCII bytes aren't cooked or echoed.
        // SAFETY: valid slave fd from openpty.
        unsafe {
            let mut term: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(slave, &raw mut term) == 0 {
                libc::cfmakeraw(&raw mut term);
                let _ = libc::tcsetattr(slave, libc::TCSANOW, &raw const term);
            }
            let flags = libc::fcntl(master, libc::F_GETFL);
            if flags >= 0 {
                let _ = libc::fcntl(master, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }

        // SAFETY: `openpty` guarantees NUL termination inside `name_buf`.
        let slave_path = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let symlink = if let Some(lp) = link_path {
            let _ = std::fs::remove_file(lp);
            std::os::unix::fs::symlink(&slave_path, lp)
                .map_err(|e| format!("failed to symlink {} -> {slave_path}: {e}", lp.display()))?;
            Some(lp.to_path_buf())
        } else {
            None
        };

        Ok(Self {
            master_fd: master,
            slave_fd: slave,
            slave_path,
            symlink,
        })
    }

    fn read_nonblocking(&mut self, buf: &mut [u8]) -> usize {
        // SAFETY: `master_fd` is an open non-blocking descriptor and `buf` is valid writable memory.
        let n = unsafe { libc::read(self.master_fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n > 0 { n as usize } else { 0 }
    }

    fn write_nonblocking(&mut self, data: &[u8]) -> usize {
        // SAFETY: `master_fd` is valid and `data` is valid readable memory.
        let n = unsafe { libc::write(self.master_fd, data.as_ptr().cast(), data.len()) };
        if n > 0 { n as usize } else { 0 }
    }
}

#[cfg(unix)]
impl Drop for UnixPty {
    fn drop(&mut self) {
        if let Some(lp) = self.symlink.take() {
            let _ = std::fs::remove_file(lp);
        }
        // SAFETY: closing descriptors owned exclusively by `UnixPty`.
        unsafe {
            libc::close(self.master_fd);
            libc::close(self.slave_fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_cat_bridge_forwards_bytes_to_and_from_board() {
        let mut bridge =
            CatBridge::open(false, None, Some("127.0.0.1:0")).expect("TCP CAT bind should work");
        let addr = bridge.tcp_addr().expect("bound addr");

        let mut client = TcpStream::connect(addr).expect("connect TCP CAT");
        client
            .set_read_timeout(Some(std::time::Duration::from_millis(500)))
            .unwrap();
        client.write_all(b"FA;").unwrap();

        let mut board = Board::new_boxed();
        // Poll until the non-blocking accept + read completes.
        for _ in 0..20 {
            bridge.poll(&mut board);
            if bridge.byte_counts().0 >= 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(bridge.byte_counts().0, 3);
    }

    #[test]
    fn retains_unaccepted_rx_bytes_when_board_fifo_is_full() {
        let mut bridge =
            CatBridge::open(false, None, Some("127.0.0.1:0")).expect("TCP CAT bind should work");
        let addr = bridge.tcp_addr().expect("bound addr");
        let mut client = TcpStream::connect(addr).expect("connect TCP CAT");
        let payload = vec![b'A'; 700];
        client.write_all(&payload).unwrap();

        let mut board = Board::new_boxed();
        // Poll until the 512-byte board RX FIFO fills and the remaining 188 bytes queue in rx_pending.
        for _ in 0..40 {
            bridge.poll(&mut board);
            if bridge.byte_counts().0 == 512 && bridge.rx_pending.len() == 188 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(bridge.byte_counts().0, 512);
        assert_eq!(bridge.rx_pending.len(), 188);

        // Drain the board's SCI4 RX FIFO and verify the retained 188-byte suffix flushes losslessly.
        while board.main_sci4.pop_rx().is_some() {}
        bridge.poll(&mut board);
        assert_eq!(bridge.byte_counts().0, 700);
        assert!(bridge.rx_pending.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn unix_pty_opens_valid_slave_device() {
        let bridge = CatBridge::open(true, None, None).expect("openpty should succeed");
        let path = bridge.pty_path().expect("PTY path");
        assert!(path.starts_with("/dev/"), "unexpected PTY path: {path}");
    }
}
