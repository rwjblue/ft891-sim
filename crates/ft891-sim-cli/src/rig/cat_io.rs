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

/// Result of attempting to enqueue a local `:` CAT command into [`CatBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalEnqueueStatus {
    /// Appended directly to the active host-to-board RX queue at a clean command boundary.
    QueuedImmediate,
    /// Accepted atomically and deferred until the active PTY/TCP peer finishes its `;` command.
    Deferred,
    /// Rejected without mutating any queue due to RX backpressure.
    QueueFull,
}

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
    local_rx_pending: VecDeque<Vec<u8>>,
    local_rx_bytes: usize,
    peer_in_command: bool,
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
            local_rx_pending: VecDeque::new(),
            local_rx_bytes: 0,
            peer_in_command: false,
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

    /// Returns `true` while any local `:` CAT commands are waiting for an active peer
    /// `;` command boundary before being forwarded to the board.
    pub fn has_pending_local_rx(&self) -> bool {
        !self.local_rx_pending.is_empty()
    }

    /// Atomically enqueues a locally generated CAT command (e.g. from the interactive `:` prompt)
    /// while preserving external PTY/TCP peer `;` command boundaries.
    ///
    /// If a peer is mid-command (has forwarded a non-`;`-terminated fragment), the local command
    /// is deferred until that peer command completes so it is never spliced inside a peer frame.
    /// Returns [`LocalEnqueueStatus::QueueFull`] (leaving all queues untouched) if insufficient room remains.
    pub fn enqueue_rx(&mut self, data: &[u8]) -> LocalEnqueueStatus {
        if self.local_rx_bytes.saturating_add(data.len()) > MAX_PENDING_RX_BYTES {
            return LocalEnqueueStatus::QueueFull;
        }
        if !self.peer_in_command && self.local_rx_pending.is_empty() {
            if self.rx_pending.len().saturating_add(data.len()) <= MAX_PENDING_RX_BYTES {
                self.rx_pending.extend(data);
                return LocalEnqueueStatus::QueuedImmediate;
            }
            return LocalEnqueueStatus::QueueFull;
        }
        self.local_rx_bytes += data.len();
        self.local_rx_pending.push_back(data.to_vec());
        LocalEnqueueStatus::Deferred
    }

    /// Pumps non-blocking CAT bytes between PTY/TCP peers and `board`.
    pub fn poll(&mut self, board: &mut Board) {
        self.poll_with_tx_tap(board, |_| {});
    }

    /// Pumps non-blocking CAT bytes between PTY/TCP peers and `board`, invoking
    /// `on_tx` with each chunk of reply bytes read from `board.cat_read`.
    pub fn poll_with_tx_tap(&mut self, board: &mut Board, mut on_tx: impl FnMut(&[u8])) {
        // 1. Accept any waiting TCP CAT client (replaces previous client cleanly).
        if let Some(listener) = self.tcp_listener.as_ref() {
            while let Ok((stream, _peer)) = listener.accept() {
                let _ = stream.set_nonblocking(true);
                let _ = stream.set_nodelay(true);
                self.tcp_client = Some(stream);
                self.tcp_tx_pending.clear();
                self.peer_in_command = false;
            }
        }

        // 2. Flush any pending host->board CAT bytes first, then read from PTY/TCP with backpressure.
        self.splice_local_rx_if_boundary();
        self.flush_rx_to_board(board);
        let mut buf = [0u8; 256];
        #[cfg(unix)]
        if self.rx_pending.len() < MAX_PENDING_RX_BYTES
            && let Some(pty) = self.pty.as_mut()
        {
            let room = (MAX_PENDING_RX_BYTES - self.rx_pending.len()).min(buf.len());
            let n = pty.read_nonblocking(&mut buf[..room]);
            if n > 0 {
                self.push_peer_rx(&buf[..n]);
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
                    self.push_peer_rx(&buf[..n]);
                    self.flush_rx_to_board(board);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(_) => drop_client = true,
            }
            if drop_client {
                self.tcp_client = None;
                self.tcp_tx_pending.clear();
                self.peer_in_command = false;
                self.splice_local_rx_if_boundary();
                self.flush_rx_to_board(board);
            }
        }

        // 3. Drain CAT replies from Board into per-transport queues and flush non-blocking.
        let mut out = [0u8; 256];
        let n = board.cat_read(&mut out);
        if n > 0 {
            let slice = &out[..n];
            self.tx_bytes = self.tx_bytes.wrapping_add(n as u64);
            on_tx(slice);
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

    fn push_peer_rx(&mut self, data: &[u8]) {
        for &b in data {
            self.rx_pending.push_back(b);
            self.peer_in_command = b != b';';
            if b == b';' {
                self.splice_local_rx_if_boundary();
            }
        }
    }

    fn splice_local_rx_if_boundary(&mut self) {
        if self.peer_in_command {
            return;
        }
        while let Some(front) = self.local_rx_pending.front() {
            if self.rx_pending.len().saturating_add(front.len()) > MAX_PENDING_RX_BYTES {
                break;
            }
            let cmd = self.local_rx_pending.pop_front().unwrap();
            self.local_rx_bytes = self.local_rx_bytes.saturating_sub(cmd.len());
            self.rx_pending.extend(cmd);
        }
    }

    fn flush_rx_to_board(&mut self, board: &mut Board) {
        self.splice_local_rx_if_boundary();
        while !self.rx_pending.is_empty() {
            let (front, _) = self.rx_pending.as_slices();
            let written = board.cat_write(front);
            if written == 0 {
                break;
            }
            self.rx_pending.drain(..written);
            self.rx_bytes = self.rx_bytes.wrapping_add(written as u64);
            self.splice_local_rx_if_boundary();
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

    #[test]
    fn enqueue_rx_is_atomic_under_backpressure() {
        let mut bridge = CatBridge::open(false, None, None).expect("open empty bridge");
        let filler = vec![b';'; MAX_PENDING_RX_BYTES - 2];
        assert_eq!(
            bridge.enqueue_rx(&filler),
            LocalEnqueueStatus::QueuedImmediate
        );
        assert_eq!(bridge.rx_pending.len(), MAX_PENDING_RX_BYTES - 2);

        // A 3-byte command (`FA;`) cannot fit atomically and must not leave a partial `FA` prefix.
        assert_eq!(bridge.enqueue_rx(b"FA;"), LocalEnqueueStatus::QueueFull);
        assert_eq!(bridge.rx_pending.len(), MAX_PENDING_RX_BYTES - 2);

        // A 2-byte payload fits atomically.
        assert_eq!(
            bridge.enqueue_rx(b"A;"),
            LocalEnqueueStatus::QueuedImmediate
        );
        assert_eq!(bridge.rx_pending.len(), MAX_PENDING_RX_BYTES);
    }

    #[test]
    fn defers_local_cat_injection_across_fragmented_tcp_peer_command() {
        let mut bridge =
            CatBridge::open(false, None, Some("127.0.0.1:0")).expect("TCP CAT bind should work");
        let addr = bridge.tcp_addr().expect("bound addr");
        let mut client = TcpStream::connect(addr).expect("connect TCP CAT");
        let mut board = Board::new_boxed();

        // Peer sends only the first half of `FA014250000;`.
        client.write_all(b"FA014").unwrap();
        for _ in 0..20 {
            bridge.poll(&mut board);
            if bridge.byte_counts().0 >= 5 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(bridge.byte_counts().0, 5);

        // Local operator submits `ID;` while peer is mid-command; must wait until peer sends `;`.
        assert_eq!(bridge.enqueue_rx(b"ID;"), LocalEnqueueStatus::Deferred);
        assert!(bridge.has_pending_local_rx());
        bridge.poll(&mut board);
        assert_eq!(bridge.byte_counts().0, 5);

        // Peer completes its command and immediately begins another (`MD0`).
        client.write_all(b"250000;MD0").unwrap();
        for _ in 0..20 {
            bridge.poll(&mut board);
            if bridge.byte_counts().0 >= 18 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(bridge.byte_counts().0, 18);
        assert!(!bridge.has_pending_local_rx());

        let mut got = Vec::new();
        while let Some(b) = board.main_sci4.pop_rx() {
            got.push(b);
        }
        assert_eq!(got, b"FA014250000;ID;MD0");
    }

    #[cfg(unix)]
    #[test]
    fn unix_pty_opens_valid_slave_device() {
        let bridge = CatBridge::open(true, None, None).expect("openpty should succeed");
        let path = bridge.pty_path().expect("PTY path");
        assert!(path.starts_with("/dev/"), "unexpected PTY path: {path}");
    }
}
