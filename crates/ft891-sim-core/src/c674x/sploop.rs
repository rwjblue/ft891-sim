//! `SPLOOP` / `SPLOOPD` / `SPLOOPW` software-pipelined loop buffer compiler
//! and cycle-accurate executor.

use crate::c674x::C674xBus;
use crate::c674x::decode::{cache_lookup_or_compile, compile_op, fetch_packet, fetch_packet_raw};
use crate::c674x::exec::{
    ColdPoolSource, commit_e1_writes, eval_pred, exec_op_list, execute_insn, schedule_gpr_write,
};
use crate::c674x::types::{
    C674xCpu, C674xCtrlReg, C674xInsn, C674xOp, C674xOpKind, C674xPacket, C674xSploopTpl,
    C674xStatus, CODE_PG_WORDS, IF_BNOP, IF_SPKERNEL, IF_SPKERNELR, IF_SPMASK, LOOP_COLD_CAP,
    LOOP_MAX_CYC, LOOP_MAX_II, LOOP_MAX_OPS, LOOP_STEADY_CAP, SPLOOP_CACHE_CAP,
};

/// Decodes the `SPKERNEL` `fstg`/`fcyc` 6-bit field into a post-body fetch delay.
pub(crate) fn spkernel_fetch_delay(ii: u32, encoded: u32) -> i32 {
    let cycle_bits = if ii == 1 {
        0
    } else if ii == 2 {
        1
    } else if ii <= 4 {
        2
    } else if ii <= 8 {
        3
    } else {
        4
    };
    let cyc = encoded & ((1u32 << cycle_bits) - 1);
    let mut stage = 0u32;
    for bit in 0..(6 - cycle_bits) {
        stage |= ((encoded >> (5 - bit)) & 1) << bit;
    }
    (stage * ii + cyc) as i32
}

#[inline]
fn mark_page_in_mask(mask: &mut [u64; CODE_PG_WORDS], l2_base: u32, addr: u32) {
    let off = addr.wrapping_sub(l2_base);
    let pg = off >> 9;
    if pg < 512 {
        mask[(pg >> 6) as usize] |= 1u64 << (pg & 63);
    }
}

/// Compiles an `SPLOOP` / `SPLOOPD` / `SPLOOPW` body starting at `body_start_pc`
/// into `tpl`, recording touched L2 code pages into `code_page_mask`.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn compile_sploop_tpl_raw(
    l2: &[u8],
    l2_base: u32,
    sl: &C674xInsn,
    body_start_pc: u32,
    tpl: &mut C674xSploopTpl,
    code_page_mask: Option<&mut [u64; CODE_PG_WORDS]>,
) -> Result<(), (C674xStatus, u32, u32, u32)> {
    let mut cur = body_start_pc;
    let mut dynlen = 0usize;
    let mut found_kernel = false;
    let mut fetch_delay = 0i32;
    let mut immediate_reload = 0u8;
    let mut cold_cnt = 0u32;
    let ii = i32::from(sl.loop_ii);
    let mut local_mask = [0u64; CODE_PG_WORDS];

    while dynlen < LOOP_MAX_CYC {
        let mut pkt = C674xPacket::default();
        fetch_packet_raw(l2, l2_base, cur, &mut pkt)?;

        mark_page_in_mask(&mut local_mask, l2_base, cur);
        mark_page_in_mask(&mut local_mask, l2_base, (cur & !31).wrapping_add(28));

        let lc = &mut tpl.cycles[dynlen];
        dynlen += 1;
        lc.count = 0;
        lc.mask = pkt.spmask_bits;

        for &ci in &pkt.insns[..usize::from(pkt.count)] {
            if (ci.flags & IF_SPKERNEL) != 0 {
                found_kernel = true;
                fetch_delay =
                    spkernel_fetch_delay(u32::from(sl.loop_ii), u32::from(ci.spkernel_kfstg));
                continue;
            }
            if (ci.flags & IF_SPKERNELR) != 0 {
                found_kernel = true;
                immediate_reload = 1;
                fetch_delay = 0;
                continue;
            }
            if (ci.flags & IF_SPMASK) != 0 {
                continue;
            }
            if usize::from(lc.count) < LOOP_MAX_OPS {
                let slot_i = usize::from(lc.count);
                lc.count += 1;
                lc.ops[slot_i] = ci;
                if !compile_op(
                    &ci,
                    &mut lc.compiled[slot_i],
                    &mut tpl.loop_cold,
                    &mut cold_cnt,
                    LOOP_COLD_CAP as u32,
                ) {
                    cold_cnt = (LOOP_COLD_CAP as u32) + 1;
                }
            }
        }
        let mut pad = 1u8;
        while pad < pkt.span && dynlen < LOOP_MAX_CYC {
            tpl.cycles[dynlen].count = 0;
            tpl.cycles[dynlen].mask = 0;
            dynlen += 1;
            pad += 1;
        }
        cur = pkt.next_pc;
        if found_kernel {
            break;
        }
    }

    if !found_kernel {
        return Err((C674xStatus::FaultDecode, sl.addr, sl.raw, sl.addr));
    }

    if let Some(out_mask) = code_page_mask {
        for (dst, src) in out_mask.iter_mut().zip(local_mask.iter()) {
            *dst |= *src;
        }
    }

    tpl.body_start_pc = body_start_pc;
    tpl.post_body_pc = cur;
    tpl.fetch_delay = fetch_delay;
    tpl.ii = sl.loop_ii;
    tpl.immediate_reload = immediate_reload;
    tpl.dynlen = dynlen as u8;
    tpl.loop_cold_count = if (cold_cnt as usize) <= LOOP_COLD_CAP {
        cold_cnt as u8
    } else {
        0
    };
    tpl.steady_ready = 0;

    if (cold_cnt as usize) <= LOOP_COLD_CAP && usize::from(sl.loop_ii) <= LOOP_MAX_II {
        let mut ok = true;
        for ph in 0..ii {
            let mut sc = 0usize;
            let mut s = ph;
            while s < (dynlen as i32) {
                let lc = &tpl.cycles[s as usize];
                for j in 0..usize::from(lc.count) {
                    let ci = lc.ops[j];
                    if (ci.unit_bit & lc.mask) != 0 || (ci.flags & IF_BNOP) != 0 {
                        continue;
                    }
                    let mut tmp = lc.compiled[j];
                    if tmp.op == C674xOpKind::Nop as u8 {
                        continue;
                    }
                    if tmp.pred_reg != 0xff
                        && tmp.op != C674xOpKind::Cold32 as u8
                        && tmp.op != C674xOpKind::Cold16 as u8
                    {
                        if sc + 3 > LOOP_STEADY_CAP {
                            ok = false;
                            break;
                        }
                        tpl.steady_ops[ph as usize][sc] = C674xOp {
                            op: C674xOpKind::SkipIfFalse as u8,
                            pred_reg: tmp.pred_reg,
                            pred_inv: tmp.pred_inv,
                            ..C674xOp::default()
                        };
                        sc += 1;
                        tmp.pred_reg = 0xff;
                    } else if sc + 2 > LOOP_STEADY_CAP {
                        ok = false;
                        break;
                    }
                    tpl.steady_ops[ph as usize][sc] = tmp;
                    sc += 1;
                }
                if !ok {
                    break;
                }
                s += ii;
            }
            if !ok {
                break;
            }
            tpl.steady_count[ph as usize] = sc as u8;
            tpl.steady_ops[ph as usize][sc].op = C674xOpKind::End as u8;
        }
        if ok {
            tpl.steady_ready = 1;
        }
    }
    tpl.valid = 1;
    Ok(())
}

/// Returns a shared reference to the currently active [`C674xSploopTpl`].
#[inline]
pub(crate) fn active_tpl(cpu: &C674xCpu) -> &C674xSploopTpl {
    if cpu.loop_state.tpl_in_cache != 0
        && let Some(cache) = cpu.cache.as_ref()
    {
        return &cache.sploop_tpls[cpu.loop_state.tpl_cache_slot as usize];
    }
    &cpu.loop_state.inline_tpl
}

/// Launches an `SPLOOP` / `SPLOOPD` / `SPLOOPW` loop starting at `body_start_pc`.
#[allow(clippy::too_many_lines)]
pub(crate) fn launch_sploop<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &B,
    sl: &C674xInsn,
    body_start_pc: u32,
) -> bool {
    let l2 = bus.l2_ram();
    let l2_base = bus.l2_base();

    let (
        tpl_in_cache,
        tpl_cache_slot,
        tpl_ptr,
        immediate_reload,
        dynlen,
        steady_ready,
        post_body_pc,
        fetch_delay,
    ) = if let Some(cache) = cpu.cache.as_mut() {
        let mut found_slot: Option<usize> = None;
        for k in 0..(cache.sploop_tpl_count as usize) {
            let candidate = &cache.sploop_tpls[k];
            if candidate.valid != 0
                && candidate.body_start_pc == body_start_pc
                && candidate.ii == sl.loop_ii
            {
                found_slot = Some(k);
                break;
            }
        }
        let slot = if let Some(k) = found_slot {
            k
        } else {
            let s = if (cache.sploop_tpl_count as usize) < SPLOOP_CACHE_CAP {
                let cur = cache.sploop_tpl_count as usize;
                cache.sploop_tpl_count += 1;
                cur
            } else {
                ((body_start_pc >> 2) as usize) % SPLOOP_CACHE_CAP
            };
            let mut page_mask = [0u64; CODE_PG_WORDS];
            if let Err((status, pc, opcode, addr)) = compile_sploop_tpl_raw(
                l2,
                l2_base,
                sl,
                body_start_pc,
                &mut cache.sploop_tpls[s],
                Some(&mut page_mask),
            ) {
                cpu.fault_insn(status, pc, opcode, addr);
                return false;
            }
            for (dst, src) in cache.code_page_mask.iter_mut().zip(page_mask.iter()) {
                *dst |= *src;
            }
            s
        };
        let tpl = &cache.sploop_tpls[slot];
        (
            1u8,
            slot as u32,
            core::ptr::from_ref(tpl) as usize,
            tpl.immediate_reload,
            tpl.dynlen,
            tpl.steady_ready,
            tpl.post_body_pc,
            tpl.fetch_delay,
        )
    } else {
        if let Err((status, pc, opcode, addr)) = compile_sploop_tpl_raw(
            l2,
            l2_base,
            sl,
            body_start_pc,
            &mut cpu.loop_state.inline_tpl,
            None,
        ) {
            cpu.fault_insn(status, pc, opcode, addr);
            return false;
        }
        let tpl = &*cpu.loop_state.inline_tpl;
        (
            0u8,
            0u32,
            core::ptr::from_ref(tpl) as usize,
            tpl.immediate_reload,
            tpl.dynlen,
            tpl.steady_ready,
            tpl.post_body_pc,
            tpl.fetch_delay,
        )
    };

    let mut start_ilc = cpu.pipe_ilc;
    let init_zero = u8::from(sl.loop_kind == 1 && start_ilc == 0);
    let ii = i32::from(sl.loop_ii);
    let loading_stages = (i32::from(dynlen) + ii - 1) / ii;
    let last_loading_boundary = loading_stages * ii - 1;

    if sl.loop_kind == 1 && init_zero == 0 {
        start_ilc = start_ilc.wrapping_sub(1);
        cpu.ctrl[C674xCtrlReg::Ilc.idx()] = start_ilc;
        cpu.pipe_ilc = start_ilc;
    }

    let al = &mut cpu.loop_state;
    al.active = 1;
    al.kind = sl.loop_kind;
    al.ii = sl.loop_ii;
    al.pred_reg = sl.pred_reg;
    al.pred_inv = sl.pred_inv;
    al.immediate_reload = immediate_reload;
    al.initially_zero = init_zero;
    al.post_body_started = 0;
    al.dynlen = dynlen;
    al.steady_ready = steady_ready;
    al.ph = 0;
    al.post_body_pc = post_body_pc;
    al.fetch_delay = fetch_delay;
    al.t = 0;
    al.ilc = start_ilc;
    al.post_body_nop_remaining = 0;
    al.tpl_ptr = tpl_ptr;
    al.tpl_in_cache = tpl_in_cache;
    al.tpl_cache_slot = tpl_cache_slot;
    if init_zero != 0 {
        al.final_iteration = -1;
        al.drain_end = last_loading_boundary;
        al.first_post_body_cycle = last_loading_boundary + 1;
    } else {
        al.final_iteration = i32::MAX;
        al.drain_end = i32::MAX;
        al.first_post_body_cycle = i32::MAX;
    }
    true
}

/// Prolog, epilog, masked, or post-body-overlapped `SPLOOP` cycle step.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn step_loop_cycle_slow<B: C674xBus + ?Sized>(
    cpu: &mut C674xCpu,
    bus: &mut B,
    e1_reg: &mut [u8; 32],
    e1_val: &mut [u32; 32],
    e1_port: &mut [u16; 32],
    e1_n: &mut usize,
) {
    let t = cpu.loop_state.t;
    let ii = i32::from(cpu.loop_state.ii);
    let dynlen = i32::from(cpu.loop_state.dynlen);
    let mut cached_post = None;
    let mut post_pkt = C674xPacket::default();
    let mut has_post_pkt = false;
    let mut post_mask = 0u8;

    if t >= cpu.loop_state.first_post_body_cycle {
        if cpu.loop_state.post_body_started == 0 {
            cpu.loop_state.post_body_started = 1;
            cpu.pc = cpu.loop_state.post_body_pc;
        }
        if cpu.loop_state.post_body_nop_remaining > 0 {
            cpu.loop_state.post_body_nop_remaining -= 1;
        } else {
            if cpu.cache.is_some() {
                if let Some(cp) = cache_lookup_or_compile(cpu, bus, cpu.pc) {
                    cached_post = Some(cp);
                    has_post_pkt = true;
                    post_mask = cp.spmask_bits;
                } else if cpu.status != C674xStatus::Ok as u8 {
                    return;
                }
            }
            if !has_post_pkt {
                if !fetch_packet(cpu, bus, cpu.pc, &mut post_pkt) {
                    return;
                }
                has_post_pkt = true;
                post_mask = post_pkt.spmask_bits;
            }
        }
    }

    let mut batch = [C674xOp::default(); 32];
    let mut batch_n = 0usize;
    let steady_ready = cpu.loop_state.steady_ready != 0;
    let initially_zero = cpu.loop_state.initially_zero != 0;
    let final_iteration = cpu.loop_state.final_iteration;

    let mut s = i32::from(cpu.loop_state.ph);
    while s <= t && s < dynlen {
        let iter = (t - s) / ii;
        if iter > final_iteration {
            s += ii;
            continue;
        }
        let (lc_count, lc_mask) = {
            let lc = &active_tpl(cpu).cycles[s as usize];
            (usize::from(lc.count), lc.mask)
        };

        if s == t {
            if !initially_zero {
                if steady_ready && lc_count > 0 {
                    for i in 0..lc_count {
                        if batch_n >= 32 {
                            break;
                        }
                        batch[batch_n] = active_tpl(cpu).cycles[s as usize].compiled[i];
                        batch_n += 1;
                    }
                } else {
                    for i in 0..lc_count {
                        let ci = active_tpl(cpu).cycles[s as usize].ops[i];
                        execute_insn(cpu, bus, &ci, None, cpu.cycle);
                    }
                }
            } else if lc_mask != 0 {
                for i in 0..lc_count {
                    let ci = active_tpl(cpu).cycles[s as usize].ops[i];
                    if (ci.unit_bit & lc_mask) != 0 {
                        execute_insn(cpu, bus, &ci, None, cpu.cycle);
                    }
                }
            }
        } else {
            for i in 0..lc_count {
                let ci = active_tpl(cpu).cycles[s as usize].ops[i];
                if (ci.unit_bit & lc_mask) != 0 || (ci.flags & IF_BNOP) != 0 {
                    continue;
                }
                if post_mask != 0 && (ci.unit_bit & post_mask) != 0 {
                    continue;
                }
                if steady_ready && batch_n < 32 {
                    batch[batch_n] = active_tpl(cpu).cycles[s as usize].compiled[i];
                    batch_n += 1;
                } else {
                    execute_insn(cpu, bus, &ci, None, cpu.cycle);
                }
            }
        }
        if cpu.status != C674xStatus::Ok as u8 {
            return;
        }
        s += ii;
    }

    if batch_n > 0 {
        exec_op_list(
            cpu,
            bus,
            &batch[..batch_n],
            ColdPoolSource::LoopTpl,
            e1_reg,
            e1_val,
            e1_port,
            e1_n,
        );
        if cpu.status != C674xStatus::Ok as u8 {
            return;
        }
    }

    if has_post_pkt {
        cpu.packets_executed += 1;
        if let Some(cp) = cached_post {
            if cp.count > 0 {
                crate::c674x::exec::exec_cached_op_range(
                    cpu,
                    bus,
                    cp.op_start as usize,
                    usize::from(cp.count),
                    e1_reg,
                    e1_val,
                    e1_port,
                    e1_n,
                );
                if cpu.status != C674xStatus::Ok as u8 {
                    return;
                }
            }
            cpu.pc = cp.next_pc;
            if cp.span > 1 {
                cpu.loop_state.post_body_nop_remaining = u32::from(cp.span) - 1;
            }
        } else {
            if *e1_n > 0 {
                for k in 0..*e1_n {
                    schedule_gpr_write(cpu, 1, e1_reg[k], e1_val[k], e1_port[k]);
                }
                *e1_n = 0;
                if cpu.status != C674xStatus::Ok as u8 {
                    return;
                }
            }
            for insn in &post_pkt.insns[..usize::from(post_pkt.count)] {
                if (insn.flags & IF_SPMASK) == 0 {
                    execute_insn(cpu, bus, insn, None, cpu.cycle);
                    if cpu.status != C674xStatus::Ok as u8 {
                        return;
                    }
                }
            }
            cpu.pc = post_pkt.next_pc;
            if post_pkt.span > 1 {
                cpu.loop_state.post_body_nop_remaining = u32::from(post_pkt.span) - 1;
            }
        }
    }
}

/// Finishes one `SPLOOP` cycle: updates `ILC`/termination condition, commits E1
/// writes, advances `ph`/`t`, and exits the loop once `t >= drain_end`.
#[inline]
pub(crate) fn finish_loop_cycle_tail(
    cpu: &mut C674xCpu,
    e1_reg: &[u8; 32],
    e1_val: &[u32; 32],
    e1_port: &[u16; 32],
    e1_n: usize,
) {
    let t = cpu.loop_state.t;
    let mut next_ph = cpu.loop_state.ph + 1;

    if next_ph == cpu.loop_state.ii {
        next_ph = 0;
        if cpu.loop_state.initially_zero == 0 && cpu.loop_state.final_iteration == i32::MAX {
            let ii = i32::from(cpu.loop_state.ii);
            let dynlen = i32::from(cpu.loop_state.dynlen);
            if cpu.loop_state.kind == 3 {
                // SPLOOPW (SPRUFE8B): no hardware epilog; when the condition is false
                // at an iteration-interval boundary, the loop buffer terminates
                // immediately and resumes at post_body_pc on the next cycle.
                if !eval_pred(cpu, cpu.loop_state.pred_reg, cpu.loop_state.pred_inv, None) {
                    cpu.loop_state.final_iteration = t / ii;
                    cpu.loop_state.drain_end = t;
                    cpu.loop_state.first_post_body_cycle = t + 1;
                }
            } else if cpu.loop_state.kind == 1 || (cpu.loop_state.kind == 2 && t >= 3) {
                if cpu.loop_state.kind == 2 && t < 3 + ii {
                    cpu.loop_state.ilc = cpu.pipe_ilc;
                }
                if cpu.loop_state.ilc > 0 {
                    cpu.loop_state.ilc -= 1;
                    cpu.ctrl[C674xCtrlReg::Ilc.idx()] = cpu.loop_state.ilc;
                    cpu.pipe_ilc = cpu.loop_state.ilc;
                } else {
                    let fi = t / ii;
                    let de = fi * ii + dynlen - 1;
                    cpu.loop_state.final_iteration = fi;
                    cpu.loop_state.drain_end = if de > t { de } else { t };
                    cpu.loop_state.first_post_body_cycle = t + 1 + cpu.loop_state.fetch_delay;
                }
            }
        }
    }

    if e1_n > 0 {
        commit_e1_writes(cpu, e1_reg, e1_val, e1_port, e1_n);
        if cpu.status != C674xStatus::Ok as u8 {
            return;
        }
    }

    cpu.loop_state.ph = next_ph;
    cpu.loop_state.t = t + 1;
    if t >= cpu.loop_state.drain_end {
        if cpu.loop_state.post_body_started == 0 {
            cpu.pc = cpu.loop_state.post_body_pc;
        } else {
            cpu.nop_remaining = cpu.loop_state.post_body_nop_remaining;
        }
        cpu.loop_state.active = 0;
        cpu.loop_state.tpl_ptr = 0;
    }
}

/// Executes one active `SPLOOP` cycle (steady-state fast path or slow path).
#[inline]
pub(crate) fn step_loop_cycle<B: C674xBus + ?Sized>(cpu: &mut C674xCpu, bus: &mut B) {
    let t = cpu.loop_state.t;
    let dynlen = i32::from(cpu.loop_state.dynlen);
    let mut e1_reg = [0u8; 32];
    let mut e1_val = [0u32; 32];
    let mut e1_port = [0u16; 32];
    let mut e1_n = 0usize;

    if cpu.loop_state.steady_ready != 0
        && t >= dynlen
        && cpu.loop_state.final_iteration == i32::MAX
        && cpu.loop_state.initially_zero == 0
        && cpu.loop_state.post_body_started == 0
    {
        let ph = usize::from(cpu.loop_state.ph);
        let cnt = usize::from(active_tpl(cpu).steady_count[ph]);
        if cnt > 0 {
            crate::c674x::exec::exec_loop_steady_ops(
                cpu,
                bus,
                ph,
                cnt,
                &mut e1_reg,
                &mut e1_val,
                &mut e1_port,
                &mut e1_n,
            );
            if cpu.status != C674xStatus::Ok as u8 {
                return;
            }
        }
    } else {
        step_loop_cycle_slow(cpu, bus, &mut e1_reg, &mut e1_val, &mut e1_port, &mut e1_n);
        if cpu.status != C674xStatus::Ok as u8 {
            return;
        }
    }

    finish_loop_cycle_tail(cpu, &e1_reg, &e1_val, &e1_port, e1_n);
}
