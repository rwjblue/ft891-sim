//! Static CFG and `SPLOOP` discovery over C674x L2 RAM, plus freestanding
//! SHA-256 image hashing for in-memory compiled-module caching.

use ft891_sim_core::c674x::{
    C674xBus, C674xCpu, C674xCtrlReg, C674xDecodedPkt, C674xInsn, C674xOp, C674xOpKind,
    C674xSploopTpl, CODE_PG_WORDS, L2_HW_COUNT, LOOP_MAX_II, LOOP_STEADY_CAP, reg_b,
};

/// Maximum execute packets grouped into one Cranelift chunk function.
pub(crate) const CHUNK_MAX_PKTS: usize = 64;
/// Maximum discovered execute packets per L2 image.
pub(crate) const DISCOVER_PKT_CAP: usize = 32_768;
/// Maximum discovered `SPLOOP` templates per L2 image.
pub(crate) const DISCOVER_SPLOOP_CAP: usize = 256;
/// Number of `u64` words in the halfword-granularity bitmasks (`131072 / 64 = 2048`).
pub(crate) const HW_MASK_WORDS: usize = L2_HW_COUNT / 64;

/// Version tag included in the SHA-256 module key.
const JIT_KEY_VERSION: &[u8] = b"ft891sim-c674x-cranelift-jit-v1";

/// One discovered C674x execute packet.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredPkt {
    pub pc: u32,
    pub next_pc: u32,
    pub op_count: u8,
    pub span: u8,
    pub has_ctrl: u8,
    pub ctrl_cold_idx: u32,
    pub ops: [C674xOp; 16],
}

/// One discovered steady-state `SPLOOP` template with flattened per-phase ops.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredSploop {
    pub body_start_pc: u32,
    pub post_body_pc: u32,
    pub fetch_delay: i32,
    pub ii: u8,
    pub dynlen: u8,
    pub has_cold: bool,
    pub phase_counts: [u8; LOOP_MAX_II],
    pub phase_ops: [[C674xOp; LOOP_STEADY_CAP]; LOOP_MAX_II],
}

/// Inclusive packet-index range and PC span for a single compiled chunk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkRange {
    pub start: usize,
    pub end: usize,
    pub min_pc: u32,
    pub max_pc: u32,
}

/// Complete result of static BFS discovery over an L2 image.
pub(crate) struct DiscoveredImage {
    pub l2_base: u32,
    pub l2_size: u32,
    pub pkts: Vec<DiscoveredPkt>,
    pub cold_insns: Vec<C674xInsn>,
    pub sploops: Vec<DiscoveredSploop>,
    pub chunks: Vec<ChunkRange>,
    /// Halfword-indexed lookup: `u32::MAX` if not a discovered packet entry,
    /// else `(chunk_idx << 16) | pkt_in_chunk`.
    pub pc_to_chunk: Vec<u32>,
    /// 512-byte page bitmask of all discovered code (packets, fetch-packet word 7, SPLOOPs).
    pub code_page_mask: [u64; CODE_PG_WORDS],
    /// Exact halfword bitmask of all discovered code bytes (for SMC detection).
    pub code_hw_mask: Vec<u64>,
    /// Halfword bitmask of all compiled packet entrypoints (exposed via `C674xAotHook::pkt_hw_mask`).
    pub pkt_hw_mask: Vec<u64>,
}

#[inline]
fn read_l2_u32(l2: &[u8], l2_base: u32, addr: u32) -> u32 {
    let off = addr.wrapping_sub(l2_base) as usize;
    if off.saturating_add(4) > l2.len() {
        return 0;
    }
    u32::from_le_bytes([l2[off], l2[off + 1], l2[off + 2], l2[off + 3]])
}

fn mark_code_bytes(
    code_page_mask: &mut [u64; CODE_PG_WORDS],
    code_hw_mask: &mut [u64],
    l2_base: u32,
    l2_size: u32,
    addr: u32,
    mut size: u32,
) {
    let off = addr.wrapping_sub(l2_base);
    if size == 0 || off >= l2_size {
        return;
    }
    if off.saturating_add(size) > l2_size {
        size = l2_size - off;
    }
    let pg0 = off >> 9;
    let pg1 = (off + size - 1) >> 9;
    if pg0 < 512 {
        code_page_mask[(pg0 >> 6) as usize] |= 1u64 << (pg0 & 63);
    }
    if pg1 < 512 {
        code_page_mask[(pg1 >> 6) as usize] |= 1u64 << (pg1 & 63);
    }
    let hw0 = (off >> 1) as usize;
    let hw1 = (((off + size - 1) >> 1) as usize).min(L2_HW_COUNT - 1);
    for hw in hw0..=hw1 {
        code_hw_mask[hw >> 6] |= 1u64 << (hw & 63);
    }
}

fn mark_insn_addr(
    code_page_mask: &mut [u64; CODE_PG_WORDS],
    code_hw_mask: &mut [u64],
    l2: &[u8],
    l2_base: u32,
    addr: u32,
) {
    let l2_size = l2.len() as u32;
    let base = addr & !31u32;
    let off_in_fp = addr - base;
    let hdr = read_l2_u32(l2, l2_base, base.wrapping_add(28));
    // Always track word 7 (offset +28) of every discovered fetch packet:
    // `fetch_packet()` inspects it to check for a 0xe compact-packet header tag
    // even when it was initially a normal word.
    mark_code_bytes(
        code_page_mask,
        code_hw_mask,
        l2_base,
        l2_size,
        base.wrapping_add(28),
        4,
    );
    let len = if (hdr >> 28) == 0xe && off_in_fp < 28 && ((hdr >> (21 + (off_in_fp >> 2))) & 1) != 0
    {
        2
    } else {
        4
    };
    mark_code_bytes(code_page_mask, code_hw_mask, l2_base, l2_size, addr, len);
}

#[derive(Clone, Copy)]
struct WorkItem {
    pc: u32,
    delay_rem: i8,
}

fn enqueue(
    vis: &mut [u8],
    queue: &mut Vec<WorkItem>,
    l2_base: u32,
    l2_size: u32,
    pc: u32,
    delay_rem: i8,
) {
    let off = pc.wrapping_sub(l2_base);
    if off >= l2_size || (off & 1) != 0 {
        return;
    }
    let hw = (off >> 1) as usize;
    if hw >= L2_HW_COUNT {
        return;
    }
    let want: u8 = if delay_rem < 0 { 2 } else { 1 };
    if vis[hw] >= want {
        return;
    }
    vis[hw] = want;
    if queue.len() < 262_144 {
        queue.push(WorkItem { pc, delay_rem });
    }
}

fn seed_istp(vis: &mut [u8], queue: &mut Vec<WorkItem>, l2: &[u8], l2_base: u32, istp_val: u32) {
    let base = istp_val & 0xffff_fc00;
    let l2_size = l2.len() as u32;
    for n in 0..16u32 {
        let vpc = base.wrapping_add(n * 32);
        if read_l2_u32(l2, l2_base, vpc) != 0 {
            enqueue(vis, queue, l2_base, l2_size, vpc, -1);
        }
    }
}

fn flatten_sploop(tpl: &C674xSploopTpl, cold_base: u32) -> DiscoveredSploop {
    let mut phase_counts = [0u8; LOOP_MAX_II];
    let mut phase_ops = [[C674xOp::default(); LOOP_STEADY_CAP]; LOOP_MAX_II];
    let mut has_cold = false;

    for ph in 0..usize::from(tpl.ii) {
        let cnt = usize::from(tpl.steady_count[ph]);
        let mut flat_n = 0usize;
        let mut k = 0usize;
        while k < cnt {
            let mut op = tpl.steady_ops[ph][k];
            if op.op == C674xOpKind::End as u8 {
                break;
            }
            if op.op == C674xOpKind::SkipIfFalse as u8 {
                if k + 1 < cnt {
                    k += 1;
                    let mut next = tpl.steady_ops[ph][k];
                    next.pred_reg = op.pred_reg;
                    next.pred_inv = op.pred_inv;
                    if next.op == C674xOpKind::Cold32 as u8 || next.op == C674xOpKind::Cold16 as u8
                    {
                        next.imm = cold_base.wrapping_add(next.imm);
                        has_cold = true;
                    }
                    phase_ops[ph][flat_n] = next;
                    flat_n += 1;
                }
                k += 1;
                continue;
            }
            if op.op == C674xOpKind::Cold32 as u8 || op.op == C674xOpKind::Cold16 as u8 {
                op.imm = cold_base.wrapping_add(op.imm);
                has_cold = true;
            }
            phase_ops[ph][flat_n] = op;
            flat_n += 1;
            k += 1;
        }
        phase_counts[ph] = flat_n as u8;
    }

    DiscoveredSploop {
        body_start_pc: tpl.body_start_pc,
        post_body_pc: tpl.post_body_pc,
        fetch_delay: tpl.fetch_delay,
        ii: tpl.ii,
        dynlen: tpl.dynlen,
        has_cold,
        phase_counts,
        phase_ops,
    }
}

/// Performs static CFG and `SPLOOP` discovery over L2 RAM starting from `entry_pc`
/// and `cpu.ctrl[ISTP]`.
#[allow(clippy::too_many_lines)]
pub(crate) fn discover_code<B: C674xBus + ?Sized>(
    cpu: &C674xCpu,
    bus: &B,
    entry_pc: u32,
) -> DiscoveredImage {
    let l2 = bus.l2_ram();
    let l2_base = bus.l2_base();
    let l2_size = l2.len() as u32;

    let mut vis = vec![0u8; L2_HW_COUNT];
    let mut recorded = vec![false; L2_HW_COUNT];
    let mut queue = Vec::with_capacity(4096);
    let mut q_head = 0usize;

    let mut pkts: Vec<DiscoveredPkt> = Vec::with_capacity(1024);
    let mut cold_insns: Vec<C674xInsn> = Vec::with_capacity(512);
    let mut sploops: Vec<DiscoveredSploop> = Vec::new();
    let mut code_page_mask = [0u64; CODE_PG_WORDS];
    let mut code_hw_mask = vec![0u64; HW_MASK_WORDS];

    enqueue(&mut vis, &mut queue, l2_base, l2_size, entry_pc, -1);
    seed_istp(
        &mut vis,
        &mut queue,
        l2,
        l2_base,
        cpu.ctrl[C674xCtrlReg::Istp.idx()],
    );

    let mut dpkt = C674xDecodedPkt::default();
    let mut tpl_box = Box::new(C674xSploopTpl::default());

    while q_head < queue.len() {
        let item = queue[q_head];
        q_head += 1;

        let mut pc = item.pc;
        let mut delay_rem = item.delay_rem;
        let mut cval = [0u32; 64];
        let mut cvalid = [false; 64];
        let mut steps = 0u32;
        let mut zero_run = 0u32;

        while steps < 2048 {
            let off = pc.wrapping_sub(l2_base);
            if off >= l2_size || (off & 1) != 0 {
                break;
            }
            let hw = (off >> 1) as usize;
            if hw >= L2_HW_COUNT {
                break;
            }

            if pc.trailing_zeros() >= 2 && read_l2_u32(l2, l2_base, pc) == 0 {
                zero_run += 1;
                if zero_run >= 8 {
                    break;
                }
            } else {
                zero_run = 0;
            }

            if steps > 0 {
                let want: u8 = if delay_rem < 0 { 2 } else { 1 };
                if vis[hw] >= want {
                    break;
                }
                vis[hw] = want;
            }
            steps += 1;

            if !cpu.decode_packet_ops(bus, pc, &mut dpkt) {
                break;
            }

            if !recorded[hw] {
                if pkts.len() >= DISCOVER_PKT_CAP {
                    break;
                }
                let cold_base = cold_insns.len() as u32;
                for &ci in dpkt.cold_insns.iter().take(usize::from(dpkt.cold_count)) {
                    cold_insns.push(ci);
                }
                let ctrl_cold_idx = if dpkt.has_ctrl != 0 {
                    let idx = cold_insns.len() as u32;
                    cold_insns.push(dpkt.ctrl_insn);
                    idx
                } else {
                    u32::MAX
                };
                let mut ops = [C674xOp::default(); 16];
                for k in 0..usize::from(dpkt.op_count) {
                    let mut op = dpkt.ops[k];
                    if op.op == C674xOpKind::Cold32 as u8 || op.op == C674xOpKind::Cold16 as u8 {
                        op.imm = cold_base.wrapping_add(op.imm);
                    }
                    ops[k] = op;
                }
                pkts.push(DiscoveredPkt {
                    pc: dpkt.pc,
                    next_pc: dpkt.next_pc,
                    op_count: dpkt.op_count,
                    span: dpkt.span,
                    has_ctrl: dpkt.has_ctrl,
                    ctrl_cold_idx,
                    ops,
                });
                recorded[hw] = true;
                for &addr in dpkt.insn_addrs.iter().take(usize::from(dpkt.raw_count)) {
                    mark_insn_addr(&mut code_page_mask, &mut code_hw_mask, l2, l2_base, addr);
                }
            }

            let mut uncond_term = false;
            for k in 0..usize::from(dpkt.op_count) {
                let op = &dpkt.ops[k];
                let dst = usize::from(op.dst);
                if op.op == C674xOpKind::Mvk as u8 {
                    if op.pred_reg == 0xff {
                        cval[dst] = op.imm;
                        cvalid[dst] = true;
                    } else {
                        cvalid[dst] = false;
                    }
                    // ADDKPC decodes as MVK with an L2 code address.
                    if op.imm >= l2_base
                        && op.imm < l2_base.wrapping_add(l2_size)
                        && (op.imm & 1) == 0
                    {
                        enqueue(&mut vis, &mut queue, l2_base, l2_size, op.imm, -1);
                    }
                } else if op.op == C674xOpKind::Mvkh as u8 && op.pred_reg == 0xff {
                    if cvalid[dst] {
                        cval[dst] = (cval[dst] & 0xffff) | op.imm;
                    }
                } else if op.op == C674xOpKind::Mv as u8 && op.pred_reg == 0xff {
                    let s2 = usize::from(op.src2);
                    if cvalid[s2] {
                        cval[dst] = cval[s2];
                        cvalid[dst] = true;
                    } else {
                        cvalid[dst] = false;
                    }
                } else if op.op == C674xOpKind::BImm as u8 {
                    enqueue(&mut vis, &mut queue, l2_base, l2_size, op.imm, -1);
                    if op.pred_reg == 0xff {
                        uncond_term = true;
                    }
                } else if op.op == C674xOpKind::Callp as u8 {
                    enqueue(&mut vis, &mut queue, l2_base, l2_size, op.imm, -1);
                    enqueue(&mut vis, &mut queue, l2_base, l2_size, dpkt.next_pc, -1);
                    cvalid[dst] = false;
                } else if op.op == C674xOpKind::BReg as u8 {
                    let s2 = usize::from(op.src2);
                    if op.src2 != reg_b(3)
                        && cvalid[s2]
                        && cval[s2] >= l2_base
                        && cval[s2] < l2_base.wrapping_add(l2_size)
                    {
                        enqueue(&mut vis, &mut queue, l2_base, l2_size, cval[s2], -1);
                    }
                    if op.pred_reg == 0xff {
                        uncond_term = true;
                    }
                } else if op.op == C674xOpKind::Cold32 as u8 {
                    let ci = &dpkt.cold_insns[op.imm as usize];
                    let w = ci.raw;
                    // MVC src2 -> ISTP (crf = 5, crhi bit 4 == 0)
                    if (w & 0x0000_0ffe) == 0x0000_03a2 {
                        let crf = (w >> 23) & 31;
                        let crhi = (w >> 13) & 31;
                        let xbit = (w >> 12) & 1;
                        let s2x = (if xbit != 0 { 0usize } else { 32usize })
                            + (((w >> 18) & 31) as usize);
                        if crf == 5 && (crhi & 16) == 0 && cvalid[s2x] {
                            seed_istp(&mut vis, &mut queue, l2, l2_base, cval[s2x]);
                        }
                    }
                    // BDEC / BPOS
                    if (w & 0x0000_1ffc) == 0x0000_1020 || (w & 0x0000_1ffc) == 0x0000_0020 {
                        let raw10 = (w >> 13) & 0x3ff;
                        let disp = ((raw10 << 22) as i32) >> 22;
                        let tgt = (ci.addr & !31u32).wrapping_add((disp as u32) << 2);
                        enqueue(&mut vis, &mut queue, l2_base, l2_size, tgt, -1);
                    }
                    // B IRP / B NRP
                    if matches!(
                        w & 0x0fff_ffff,
                        0x0018_00e2 | 0x0018_00e3 | 0x001c_00e2 | 0x001c_00e3
                    ) && ci.pred_reg < 0
                    {
                        uncond_term = true;
                    }
                    if dst < 64 {
                        cvalid[dst] = false;
                    }
                } else if op.op == C674xOpKind::Cold16 as u8 {
                    let ci = &dpkt.cold_insns[op.imm as usize];
                    let hw16 = ci.raw as u16;
                    let low2 = (u32::from(hw16) >> 1) & 3;
                    let j3 = (u32::from(hw16) >> 3) & 1;
                    let j4 = (u32::from(hw16) >> 4) & 1;
                    let j5 = (u32::from(hw16) >> 5) & 1;
                    let br = u32::from(ci.hdr_br_sat & 1);
                    if low2 == 1 && j3 == 1 && br != 0 {
                        let pce1 = ci.addr & !31u32;
                        if j5 == 0 && j4 == 1 {
                            // Scs10: 16-bit CALLP
                            let disp = (((u32::from(hw16 >> 6) & 0x3ff) << 22) as i32) >> 22;
                            let tgt = pce1.wrapping_add((disp as u32) << 2);
                            enqueue(&mut vis, &mut queue, l2_base, l2_size, tgt, -1);
                            enqueue(&mut vis, &mut queue, l2_base, l2_size, ci.packet_next, -1);
                        } else if (hw16 & 0xc000) == 0xc000 {
                            // Sbu8 / Sbu8c
                            let disp = u32::from((hw16 >> 6) & 0xff);
                            enqueue(
                                &mut vis,
                                &mut queue,
                                l2_base,
                                l2_size,
                                pce1.wrapping_add(disp << 1),
                                -1,
                            );
                            if j5 == 0 {
                                uncond_term = true;
                            }
                        } else {
                            // Sbs7 / Sbs7c
                            let disp = (((u32::from(hw16 >> 6) & 0x7f) << 25) as i32) >> 25;
                            enqueue(
                                &mut vis,
                                &mut queue,
                                l2_base,
                                l2_size,
                                pce1.wrapping_add((disp as u32) << 1),
                                -1,
                            );
                            if j5 == 0 {
                                uncond_term = true;
                            }
                        }
                    } else if (hw16 & 0x187e) == 0x006e {
                        // Sx1b: 16-bit BNOP reg
                        uncond_term = true;
                    }
                    if dst < 64 {
                        cvalid[dst] = false;
                    }
                } else if dst < 64
                    && !(op.op >= C674xOpKind::StwImm as u8 && op.op <= C674xOpKind::StdwImm as u8)
                {
                    cvalid[dst] = false;
                    if matches!(
                        op.op,
                        x if x == C674xOpKind::LddwImm as u8
                            || x == C674xOpKind::Mpysp2dp as u8
                            || x == C674xOpKind::Spdp as u8
                            || x == C674xOpKind::Intdp as u8
                    ) && dst + 1 < 64
                    {
                        cvalid[dst + 1] = false;
                    }
                }
            }

            if (dpkt.has_ctrl & 2) != 0
                && cpu.decode_sploop_tpl(bus, &dpkt.ctrl_insn, dpkt.next_pc, &mut tpl_box)
            {
                let mut cur_addr = dpkt.next_pc;
                while cur_addr < tpl_box.post_body_pc {
                    mark_code_bytes(
                        &mut code_page_mask,
                        &mut code_hw_mask,
                        l2_base,
                        l2_size,
                        cur_addr,
                        2,
                    );
                    mark_code_bytes(
                        &mut code_page_mask,
                        &mut code_hw_mask,
                        l2_base,
                        l2_size,
                        (cur_addr & !31u32).wrapping_add(28),
                        4,
                    );
                    cur_addr = cur_addr.wrapping_add(2);
                }
                if tpl_box.steady_ready != 0
                    && sploops.len() < DISCOVER_SPLOOP_CAP
                    && !sploops
                        .iter()
                        .any(|s| s.body_start_pc == tpl_box.body_start_pc && s.ii == tpl_box.ii)
                {
                    let sl_cold_base = cold_insns.len() as u32;
                    for &ci in tpl_box
                        .loop_cold
                        .iter()
                        .take(usize::from(tpl_box.loop_cold_count))
                    {
                        cold_insns.push(ci);
                    }
                    sploops.push(flatten_sploop(&tpl_box, sl_cold_base));
                }
                pc = tpl_box.post_body_pc;
                delay_rem = -1;
                continue;
            }

            if delay_rem >= 0 {
                let rem = i32::from(delay_rem) - i32::from(dpkt.span);
                if rem <= 0 {
                    break;
                }
                delay_rem = rem as i8;
                pc = dpkt.next_pc;
            } else if uncond_term {
                let rem = 6 - i32::from(dpkt.span);
                if rem <= 0 {
                    break;
                }
                delay_rem = rem as i8;
                pc = dpkt.next_pc;
            } else {
                pc = dpkt.next_pc;
            }
        }
    }

    pkts.sort_by_key(|p| p.pc);

    let num_chunks = pkts.len().div_ceil(CHUNK_MAX_PKTS);
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut pc_to_chunk = vec![u32::MAX; L2_HW_COUNT];
    let mut pkt_hw_mask = vec![0u64; HW_MASK_WORDS];

    for c in 0..num_chunks {
        let start = c * CHUNK_MAX_PKTS;
        let end = (start + CHUNK_MAX_PKTS).min(pkts.len());
        let min_pc = pkts[start].pc;
        let max_pc = pkts[end - 1].pc;
        chunks.push(ChunkRange {
            start,
            end,
            min_pc,
            max_pc,
        });
        for (local_idx, p) in pkts[start..end].iter().enumerate() {
            let off = p.pc.wrapping_sub(l2_base);
            if off < l2_size && (off & 1) == 0 {
                let hw = (off >> 1) as usize;
                if hw < L2_HW_COUNT {
                    pc_to_chunk[hw] = ((c as u32) << 16) | (local_idx as u32);
                    pkt_hw_mask[hw >> 6] |= 1u64 << (hw & 63);
                }
            }
        }
    }

    DiscoveredImage {
        l2_base,
        l2_size,
        pkts,
        cold_insns,
        sploops,
        chunks,
        pc_to_chunk,
        code_page_mask,
        code_hw_mask,
        pkt_hw_mask,
    }
}

// ---- Freestanding FIPS 180-4 SHA-256 for module cache keys ----

struct Sha256 {
    state: [u32; 8],
    bits: u64,
    buf: [u8; 64],
    len: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            bits: 0,
            buf: [0; 64],
            len: 0,
        }
    }

    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn transform(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
            0x1283_5b01,
            0x2431_85be,
            0x550c_7dc3,
            0x72be_5d74,
            0x80de_b1fe,
            0x9bdc_06a7,
            0xc19b_f174,
            0xe49b_69c1,
            0xefbe_4786,
            0x0fc1_9dc6,
            0x240c_a1cc,
            0x2de9_2c6f,
            0x4a74_84aa,
            0x5cb0_a9dc,
            0x76f9_88da,
            0x983e_5152,
            0xa831_c66d,
            0xb003_27c8,
            0xbf59_7fc7,
            0xc6e0_0bf3,
            0xd5a7_9147,
            0x06ca_6351,
            0x1429_2967,
            0x27b7_0a85,
            0x2e1b_2138,
            0x4d2c_6dfc,
            0x5338_0d13,
            0x650a_7354,
            0x766a_0abb,
            0x81c2_c92e,
            0x9272_2c85,
            0xa2bf_e8a1,
            0xa81a_664b,
            0xc24b_8b70,
            0xc76c_51a3,
            0xd192_e819,
            0xd699_0624,
            0xf40e_3585,
            0x106a_a070,
            0x19a4_c116,
            0x1e37_6c08,
            0x2748_774c,
            0x34b0_bcb5,
            0x391c_0cb3,
            0x4ed8_aa4a,
            0x5b9c_ca4f,
            0x682e_6ff3,
            0x748f_82ee,
            0x78a5_636f,
            0x84c8_7814,
            0x8cc7_0208,
            0x90be_fffa,
            0xa450_6ceb,
            0xbef9_a3f7,
            0xc671_78f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let take = (64 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == 64 {
                let block = self.buf;
                self.transform(&block);
                self.bits = self.bits.wrapping_add(512);
                self.len = 0;
            }
        }
    }

    fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    fn finalize_hex(mut self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let total_bits = self.bits.wrapping_add((self.len as u64) * 8);
        self.update(&[0x80]);
        while self.len != 56 {
            self.update(&[0x00]);
        }
        self.update(&total_bits.to_be_bytes());
        let mut out = String::with_capacity(64);
        for v in self.state {
            for shift in (0..8).rev() {
                out.push(HEX[((v >> (shift * 4)) & 0xf) as usize] as char);
            }
        }
        out
    }
}

/// Computes the deterministic SHA-256 cache key for an L2 image + entry PC + `ISTP`.
pub(crate) fn compute_cache_key(entry_pc: u32, l2_base: u32, istp: u32, l2_ram: &[u8]) -> String {
    let mut sha = Sha256::new();
    sha.update(JIT_KEY_VERSION);
    sha.update_u32(entry_pc);
    sha.update_u32(l2_base);
    sha.update_u32(l2_ram.len() as u32);
    sha.update_u32(istp);
    sha.update(l2_ram);
    sha.finalize_hex()
}
