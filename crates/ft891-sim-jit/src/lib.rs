//! Pure-Rust Cranelift JIT accelerator for the FT-891 TMS320C6746 DSP core.
//!
//! Performs static CFG and `SPLOOP` discovery over DSP L2 RAM, compiles
//! reachable execute-packet chunks and steady-state `SPLOOP` kernels directly
//! to native host machine code via Cranelift (with zero external C compiler
//! dependency), caches compiled modules in memory keyed by SHA-256 of the L2
//! image, and tracks self-modifying code at exact halfword granularity behind
//! a 512-byte page pre-filter.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
mod codegen;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
mod discover;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
mod runtime;
#[cfg(all(
    test,
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    )
))]
mod tests;

use std::sync::Arc;

use ft891_sim_core::c674x::{C674xBus, C674xCpu, C674xStatus, CODE_PG_WORDS};
use ft891_sim_core::dsp_board::{C674xAotHook, DspBoard, DspBoardState, DspBus};

/// Returns `true` when the Cranelift JIT backend is available on the current host.
pub fn jit_supported() -> bool {
    cfg!(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))
}

/// Configuration options for attaching [`C674xJit`] to a C674x CPU / DSP board.
#[derive(Clone, Debug, Default)]
pub struct JitOptions {
    /// Primary entry PC seed (`0` uses `cpu.pc`).
    pub entry_pc: u32,
    /// When `true`, logs compile/cache diagnostics to `stderr`.
    pub verbose: bool,
}

/// Compilation and runtime telemetry for a [`C674xJit`] instance.
#[derive(Clone, Debug, Default)]
pub struct JitStats {
    /// Number of discovered execute packets compiled to native code.
    pub packets_compiled: u32,
    /// Number of steady-state `SPLOOP` kernels compiled to native code.
    pub sploops_compiled: u32,
    /// Number of Cranelift chunk functions compiled.
    pub chunks_compiled: u32,
    /// Number of cold instruction descriptors embedded in the compiled module.
    pub cold_insns: u32,
    /// `true` if reused from the in-memory SHA-256 compiled-module cache.
    pub cache_hit: bool,
    /// `true` if invalidated by a self-modifying L2 write or explicit reset.
    pub dirty: bool,
    /// Total entries into compiled native JIT code.
    pub jit_entries: u64,
    /// Total fallbacks returned to the interpreter.
    pub fallbacks: u64,
    /// 64-char SHA-256 hex digest identifying the L2 image + entry PC + `ISTP`.
    pub cache_key: String,
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "riscv64",
    target_arch = "s390x"
))]
mod native_impl {
    use std::sync::{Arc, Mutex, OnceLock};

    use ft891_sim_core::c674x::{
        C674xBus, C674xCpu, C674xCtrlReg, C674xInsn, C674xStatus, CODE_PG_WORDS,
    };

    use crate::codegen::{CompiledModule, compile_image};
    use crate::discover::{ChunkRange, compute_cache_key, discover_code};
    use crate::runtime::{
        BusVtable, JitInternalBus, JitRunCtx, RET_FALLBACK, RET_STATUS, check_smc_halfwords,
        cpu_in_slow_state,
    };
    use crate::{JitOptions, JitStats};

    const MODULE_CACHE_CAP: usize = 16;

    pub(crate) struct CompiledImage {
        pub compiled: CompiledModule,
        pub l2_base: u32,
        pub l2_size: u32,
        pub chunks: Vec<ChunkRange>,
        pub pc_to_chunk: Vec<u32>,
        pub cold_insns: Vec<C674xInsn>,
        pub sploop_keys: Vec<(u32, u8)>,
        pub code_page_mask: [u64; CODE_PG_WORDS],
        pub code_hw_mask: Vec<u64>,
        pub pkt_hw_mask: Vec<u64>,
        pub packets_compiled: u32,
        pub sploops_compiled: u32,
        pub chunks_compiled: u32,
        pub cold_count: u32,
        pub cache_key: String,
    }

    fn module_cache() -> &'static Mutex<Vec<Arc<CompiledImage>>> {
        static CACHE: OnceLock<Mutex<Vec<Arc<CompiledImage>>>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(Vec::new()))
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn compile_or_lookup<B: C674xBus + ?Sized>(
        cpu: &C674xCpu,
        bus: &B,
        opts: &JitOptions,
    ) -> Option<(Arc<CompiledImage>, JitStats)> {
        let l2 = bus.l2_ram();
        if l2.is_empty() {
            return None;
        }
        let entry_pc = if opts.entry_pc != 0 {
            opts.entry_pc
        } else {
            cpu.pc
        };
        let istp = cpu.ctrl[C674xCtrlReg::Istp.idx()];
        let cache_key = compute_cache_key(entry_pc, bus.l2_base(), istp, l2);

        if let Ok(guard) = module_cache().lock() {
            if let Some(existing) = guard.iter().find(|img| img.cache_key == cache_key) {
                let img = Arc::clone(existing);
                let stats = JitStats {
                    packets_compiled: img.packets_compiled,
                    sploops_compiled: img.sploops_compiled,
                    chunks_compiled: img.chunks_compiled,
                    cold_insns: img.cold_count,
                    cache_hit: true,
                    dirty: false,
                    jit_entries: 0,
                    fallbacks: 0,
                    cache_key,
                };
                if opts.verbose {
                    eprintln!(
                        "c674x_jit: cache hit ({} packets, {} SPLOOPs, {} chunks, key={})",
                        stats.packets_compiled,
                        stats.sploops_compiled,
                        stats.chunks_compiled,
                        &stats.cache_key[..12]
                    );
                }
                return Some((img, stats));
            }
        }

        let disc = discover_code(cpu, bus, entry_pc);
        if opts.verbose {
            eprintln!(
                "c674x_jit: compiling {} packets, {} SPLOOPs, {} chunks ({} cold) via Cranelift",
                disc.pkts.len(),
                disc.sploops.len(),
                disc.chunks.len(),
                disc.cold_insns.len()
            );
        }
        let compiled = match compile_image(&disc) {
            Ok(c) => c,
            Err(err) => {
                if opts.verbose {
                    eprintln!("c674x_jit: Cranelift compile failed ({err}), using interpreter");
                }
                return None;
            }
        };

        let sploop_keys: Vec<(u32, u8)> = disc
            .sploops
            .iter()
            .map(|s| (s.body_start_pc, s.ii))
            .collect();
        let packets_compiled = disc.pkts.len() as u32;
        let sploops_compiled = disc.sploops.len() as u32;
        let chunks_compiled = disc.chunks.len() as u32;
        let cold_count = disc.cold_insns.len() as u32;

        let img = Arc::new(CompiledImage {
            compiled,
            l2_base: disc.l2_base,
            l2_size: disc.l2_size,
            chunks: disc.chunks,
            pc_to_chunk: disc.pc_to_chunk,
            cold_insns: disc.cold_insns,
            sploop_keys,
            code_page_mask: disc.code_page_mask,
            code_hw_mask: disc.code_hw_mask,
            pkt_hw_mask: disc.pkt_hw_mask,
            packets_compiled,
            sploops_compiled,
            chunks_compiled,
            cold_count,
            cache_key: cache_key.clone(),
        });

        if let Ok(mut guard) = module_cache().lock() {
            if !guard.iter().any(|e| e.cache_key == img.cache_key) {
                if guard.len() >= MODULE_CACHE_CAP {
                    guard.remove(0);
                }
                guard.push(Arc::clone(&img));
            }
        }

        let stats = JitStats {
            packets_compiled,
            sploops_compiled,
            chunks_compiled,
            cold_insns: cold_count,
            cache_hit: false,
            dirty: false,
            jit_entries: 0,
            fallbacks: 0,
            cache_key,
        };
        Some((img, stats))
    }

    fn apply_branch_landings_rust(cpu: &mut C674xCpu) {
        let mut k = 0usize;
        while k < usize::from(cpu.br_count) {
            if cpu.br_cycle[k] == cpu.cycle {
                cpu.pc = cpu.br_target[k];
                cpu.nop_remaining = 0;
                cpu.br_count -= 1;
                let last = usize::from(cpu.br_count);
                cpu.br_cycle[k] = cpu.br_cycle[last];
                cpu.br_target[k] = cpu.br_target[last];
            } else {
                k += 1;
            }
        }
    }

    fn find_compiled_sploop(cpu: &C674xCpu, image: &CompiledImage) -> Option<usize> {
        let tpl_ptr = cpu.loop_state.tpl_ptr;
        if tpl_ptr == 0 {
            return None;
        }
        let body_pc = if let Some(cache) = cpu.cache.as_ref() {
            let mut found = None;
            for tpl in &cache.sploop_tpls[..(cache.sploop_tpl_count as usize)] {
                if core::ptr::from_ref(tpl) as usize == tpl_ptr {
                    found = Some(tpl.body_start_pc);
                    break;
                }
            }
            found.unwrap_or(cpu.loop_state.inline_tpl.body_start_pc)
        } else {
            cpu.loop_state.inline_tpl.body_start_pc
        };
        let ii = cpu.loop_state.ii;
        image
            .sploop_keys
            .iter()
            .position(|&(pc, sl_ii)| pc == body_pc && sl_ii == ii)
    }

    pub(crate) fn check_l2_write_impl(
        image: &CompiledImage,
        stats: &mut JitStats,
        cpu: &mut C674xCpu,
        off: u32,
        size: u32,
    ) {
        check_smc_halfwords(cpu, &image.code_hw_mask, &mut stats.dirty, off, size);
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn run_with_bus_impl<B: C674xBus + ?Sized>(
        image: &CompiledImage,
        stats: &mut JitStats,
        cpu: &mut C674xCpu,
        bus: &mut B,
        _cycle_limit: u64,
    ) -> i32 {
        if stats.dirty || cpu.aot_active == 0 {
            stats.fallbacks += 1;
            return -1;
        }
        stats.jit_entries += 1;

        let vtable = BusVtable::for_bus::<B>();
        let (w1_lo, w1_hi, w2_lo, w2_hi) = JitRunCtx::compute_watch_ranges(cpu);

        while cpu.cycle < cpu.run_limit {
            if stats.dirty || cpu.aot_active == 0 {
                stats.fallbacks += 1;
                return -1;
            }

            // 1. Steady-state SPLOOP dispatch
            if cpu.loop_state.active != 0 {
                let can_steady = cpu.loop_state.steady_ready != 0
                    && cpu.loop_state.ph == 0
                    && cpu.loop_state.t >= i32::from(cpu.loop_state.dynlen)
                    && cpu.loop_state.final_iteration == i32::MAX
                    && cpu.loop_state.initially_zero == 0
                    && cpu.loop_state.post_body_started == 0
                    && cpu.br_count == 0
                    && !cpu_in_slow_state(cpu);
                if !can_steady {
                    stats.fallbacks += 1;
                    return -1;
                }
                let Some(sid) = find_compiled_sploop(cpu, image) else {
                    stats.fallbacks += 1;
                    return -1;
                };
                let sploop_fn = image.compiled.sploop_fns[sid];
                let cache_pg_ptr = cpu
                    .cache
                    .as_ref()
                    .map_or(core::ptr::null(), |c| c.code_page_mask.as_ptr());
                let mut dirty_local = stats.dirty;
                let mut inner_bus = JitInternalBus {
                    inner: bus,
                    code_hw_mask: &image.code_hw_mask,
                    dirty: &mut dirty_local,
                };
                let l2_ptr = inner_bus.l2_ram_mut().as_mut_ptr();
                let mut run_ctx = JitRunCtx {
                    cpu: core::ptr::from_mut(cpu),
                    l2_ptr,
                    cache_code_page_mask: cache_pg_ptr,
                    pc_to_chunk: image.pc_to_chunk.as_ptr(),
                    cold_insns: image.cold_insns.as_ptr(),
                    cold_len: image.cold_insns.len(),
                    bus_ctx: core::ptr::from_mut(&mut inner_bus).cast::<()>(),
                    vtable: core::ptr::from_ref(&vtable),
                    dirty_ptr: core::ptr::from_ref(inner_bus.dirty),
                    l2_base: image.l2_base,
                    l2_size: image.l2_size,
                    watch1_lo: w1_lo,
                    watch1_hi: w1_hi,
                    watch2_lo: w2_lo,
                    watch2_hi: w2_hi,
                };
                // SAFETY: `run_ctx` and all pointed-to objects remain live and valid for the call.
                let rc = unsafe { sploop_fn(core::ptr::from_mut(&mut run_ctx)) };
                stats.dirty = dirty_local;
                if rc == RET_STATUS {
                    return i32::from(cpu.status);
                }
                if rc == RET_FALLBACK {
                    stats.fallbacks += 1;
                    return -1;
                }
                continue;
            }

            if cpu_in_slow_state(cpu) {
                stats.fallbacks += 1;
                return -1;
            }

            // 2. Commit scheduled register writebacks for `cpu.cycle`
            cpu.commit_writebacks();
            if cpu_in_slow_state(cpu) {
                stats.fallbacks += 1;
                return -1;
            }

            // 3. Apply any delayed branch landing on `cpu.cycle`
            if cpu.br_count != 0 {
                apply_branch_landings_rust(cpu);
            }

            // 4. Multi-cycle NOP / CALLP / BNOP stall with O(1) cycle skip
            if cpu.nop_remaining > 0 {
                let mut skip = u64::from(cpu.nop_remaining);
                let rem = cpu.run_limit - cpu.cycle;
                if skip > rem {
                    skip = rem;
                }
                if skip > 1 && cpu.wb_mask != 0 {
                    let rot = (cpu.cycle & 15) as u32;
                    let m = (u32::from(cpu.wb_mask) >> rot)
                        | ((u32::from(cpu.wb_mask) << (16 - rot)) & 0xffff);
                    if m != 0 {
                        let dist = u64::from(m.trailing_zeros());
                        if dist < skip {
                            skip = dist;
                        }
                    }
                }
                if skip > 1 && cpu.br_count != 0 {
                    for k in 0..usize::from(cpu.br_count) {
                        if cpu.br_cycle[k] > cpu.cycle {
                            let dist = cpu.br_cycle[k] - cpu.cycle;
                            if dist < skip {
                                skip = dist;
                            }
                        } else {
                            skip = 1;
                        }
                    }
                }
                if skip > 1 && cpu.deferred_count != 0 {
                    skip = 1;
                }
                cpu.nop_remaining -= skip as u32;
                cpu.cycle += skip;
                cpu.active_cycles += skip;
                continue;
            }

            // 5. Optional breakpoint stop
            if cpu.stop_on_breakpoint != 0 && cpu.pc == cpu.breakpoint_pc {
                return C674xStatus::Ok as i32;
            }

            // 6. Interrupt acceptance at execute-packet boundary
            if cpu.br_count == 0 && (cpu.ctrl[C674xCtrlReg::Csr.idx()] & 1) != 0 {
                let pending =
                    cpu.ctrl[C674xCtrlReg::Ifr.idx()] & cpu.ctrl[C674xCtrlReg::Ier.idx()] & 0xfff0;
                if pending != 0 {
                    let mut dirty_local = stats.dirty;
                    let mut inner_bus = JitInternalBus {
                        inner: bus,
                        code_hw_mask: &image.code_hw_mask,
                        dirty: &mut dirty_local,
                    };
                    cpu.rt_accept_irq(&mut inner_bus, pending.trailing_zeros());
                    stats.dirty = dirty_local;
                    continue;
                }
            }

            // 7. Chunk lookup & trap-overlap check
            let off = cpu.pc.wrapping_sub(image.l2_base);
            if off >= image.l2_size || (off & 1) != 0 {
                stats.fallbacks += 1;
                return -1;
            }
            let hw = (off >> 1) as usize;
            let entry = image.pc_to_chunk[hw];
            if entry == u32::MAX {
                stats.fallbacks += 1;
                return -1;
            }
            let cid = (entry >> 16) as usize;
            let local_idx = entry & 0xffff;
            let range = image.chunks[cid];

            let guard_overlaps = cpu.guard_pc_count != 0
                && cpu.guard_pc_max >= range.min_pc
                && cpu.guard_pc_min <= range.max_pc
                && cpu.guard_pcs[..usize::from(cpu.guard_pc_count)]
                    .iter()
                    .any(|&g| g >= range.min_pc && g <= range.max_pc);
            let watch_overlaps = cpu.watch_pc_hit == 0
                && cpu.watch_pc != 0
                && cpu.watch_pc >= range.min_pc
                && cpu.watch_pc <= range.max_pc;
            let bp_overlaps = cpu.stop_on_breakpoint != 0
                && cpu.breakpoint_pc >= range.min_pc
                && cpu.breakpoint_pc <= range.max_pc;
            if guard_overlaps || watch_overlaps || bp_overlaps {
                stats.fallbacks += 1;
                return -1;
            }

            // 8. Enter Cranelift-compiled chunk function
            let chunk_fn = image.compiled.chunk_fns[cid];
            let cache_pg_ptr = cpu
                .cache
                .as_ref()
                .map_or(core::ptr::null(), |c| c.code_page_mask.as_ptr());
            let mut dirty_local = stats.dirty;
            let mut inner_bus = JitInternalBus {
                inner: bus,
                code_hw_mask: &image.code_hw_mask,
                dirty: &mut dirty_local,
            };
            let l2_ptr = inner_bus.l2_ram_mut().as_mut_ptr();
            let mut run_ctx = JitRunCtx {
                cpu: core::ptr::from_mut(cpu),
                l2_ptr,
                cache_code_page_mask: cache_pg_ptr,
                pc_to_chunk: image.pc_to_chunk.as_ptr(),
                cold_insns: image.cold_insns.as_ptr(),
                cold_len: image.cold_insns.len(),
                bus_ctx: core::ptr::from_mut(&mut inner_bus).cast::<()>(),
                vtable: core::ptr::from_ref(&vtable),
                dirty_ptr: core::ptr::from_ref(inner_bus.dirty),
                l2_base: image.l2_base,
                l2_size: image.l2_size,
                watch1_lo: w1_lo,
                watch1_hi: w1_hi,
                watch2_lo: w2_lo,
                watch2_hi: w2_hi,
            };
            // SAFETY: `run_ctx` and all pointed-to objects remain live and valid for the call.
            let rc = unsafe { chunk_fn(core::ptr::from_mut(&mut run_ctx), local_idx) };
            stats.dirty = dirty_local;
            if rc == RET_STATUS {
                return i32::from(cpu.status);
            }
            if rc == RET_FALLBACK {
                stats.fallbacks += 1;
                return -1;
            }
        }

        i32::from(cpu.status)
    }
}

/// Cranelift JIT accelerator instance bound to one L2 image.
pub struct C674xJit {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))]
    image: Arc<native_impl::CompiledImage>,
    stats: JitStats,
}

impl std::fmt::Debug for C674xJit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("C674xJit")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl C674xJit {
    /// Discovers and compiles (or reuses from in-memory SHA-256 cache) native
    /// Cranelift code for `bus.l2_ram()`, attaching its code-page mask and
    /// active flag to `cpu`.
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))]
    pub fn compile_for_bus<B: C674xBus + ?Sized>(
        cpu: &mut C674xCpu,
        bus: &B,
        opts: &JitOptions,
    ) -> Option<Self> {
        let (image, stats) = native_impl::compile_or_lookup(cpu, bus, opts)?;
        let jit = Self { image, stats };
        jit.attach_to_cpu(cpu);
        Some(jit)
    }

    /// Unsupported target stub: always returns `None`.
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    )))]
    pub fn compile_for_bus<B: C674xBus + ?Sized>(
        _cpu: &mut C674xCpu,
        _bus: &B,
        _opts: &JitOptions,
    ) -> Option<Self> {
        let _ = Arc::new(());
        None
    }

    /// Compiles (or hits in-memory cache) and attaches a Cranelift JIT instance
    /// to a [`DspBoard`].
    pub fn attach_dsp_board(board: &mut DspBoard, opts: &JitOptions) -> Option<Self> {
        let (cpu, bus) = board.split_bus();
        Self::compile_for_bus(cpu, &bus, opts)
    }

    /// Arms `cpu.aot_active` and `cpu.aot_code_page_mask` for this compiled module.
    pub fn attach_to_cpu(&self, cpu: &mut C674xCpu) {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            if !self.stats.dirty {
                cpu.aot_code_page_mask = self.image.code_page_mask;
                cpu.aot_active = 1;
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        {
            let _ = cpu;
        }
    }

    /// Clears `cpu.aot_active` and `cpu.aot_code_page_mask`.
    pub fn detach_from_cpu(&self, cpu: &mut C674xCpu) {
        cpu.aot_active = 0;
        cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
    }

    /// Returns compilation and runtime telemetry for this JIT instance.
    #[inline]
    pub fn stats(&self) -> &JitStats {
        &self.stats
    }

    /// Halfword bitmask of compiled execute-packet entrypoints in L2 RAM.
    #[inline]
    pub fn pkt_hw_mask_slice(&self) -> Option<&[u64]> {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            if self.stats.dirty {
                None
            } else {
                Some(&self.image.pkt_hw_mask)
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        {
            None
        }
    }

    /// Marks this JIT instance dirty and clears CPU AOT hooks.
    pub fn invalidate_on_cpu(&mut self, cpu: &mut C674xCpu) {
        self.stats.dirty = true;
        cpu.aot_active = 0;
        cpu.aot_code_page_mask = [0; CODE_PG_WORDS];
    }

    /// Checks whether an L2 write at `(off, size)` overlaps any compiled code
    /// halfword, invalidating the JIT and packet cache when true.
    pub fn check_l2_write_on_cpu(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            native_impl::check_l2_write_impl(&self.image, &mut self.stats, cpu, off, size);
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        {
            let _ = (cpu, off, size);
        }
    }

    /// Executes compiled native code against any generic [`C674xBus`] up to `cycle_limit`.
    ///
    /// Returns `-1` to fall back to the interpreter for one cycle, or a
    /// `C674xStatus as i32` code.
    pub fn run_with_bus<B: C674xBus + ?Sized>(
        &mut self,
        cpu: &mut C674xCpu,
        bus: &mut B,
        cycle_limit: u64,
    ) -> i32 {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        ))]
        {
            native_impl::run_with_bus_impl(&self.image, &mut self.stats, cpu, bus, cycle_limit)
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "s390x"
        )))]
        {
            let _ = (cpu, bus, cycle_limit);
            -1
        }
    }
}

impl C674xAotHook for C674xJit {
    #[inline]
    fn pkt_hw_mask(&self) -> Option<&[u64]> {
        self.pkt_hw_mask_slice()
    }

    #[inline]
    fn run(&mut self, cpu: &mut C674xCpu, state: &mut DspBoardState, cycle_limit: u64) -> i32 {
        let mut bus = DspBus { state, aot: None };
        self.run_with_bus(cpu, &mut bus, cycle_limit)
    }

    #[inline]
    fn invalidate(&mut self, cpu: &mut C674xCpu) {
        self.invalidate_on_cpu(cpu);
    }

    #[inline]
    fn check_l2_write(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        self.check_l2_write_on_cpu(cpu, off, size);
    }
}

/// Convenience [`C674xBus`] adapter wiring any standalone bus `B` to a [`C674xJit`].
pub struct JitBusWrapper<'a, B: C674xBus + ?Sized> {
    /// Underlying L2/MMIO bus implementation.
    pub inner: &'a mut B,
    /// Attached Cranelift JIT accelerator.
    pub jit: &'a mut C674xJit,
}

impl<B: C674xBus + ?Sized> C674xBus for JitBusWrapper<'_, B> {
    #[inline]
    fn l2_ram(&self) -> &[u8] {
        self.inner.l2_ram()
    }

    #[inline]
    fn l2_ram_mut(&mut self) -> &mut [u8] {
        self.inner.l2_ram_mut()
    }

    #[inline]
    fn l2_base(&self) -> u32 {
        self.inner.l2_base()
    }

    #[inline]
    fn mmio_read(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32) -> u64 {
        self.inner.mmio_read(cpu, addr, size)
    }

    #[inline]
    fn mmio_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.inner.mmio_write(cpu, addr, size, val);
    }

    #[inline]
    fn has_on_l2_write(&self) -> bool {
        self.inner.has_on_l2_write()
    }

    #[inline]
    fn on_l2_write(&mut self, cpu: &mut C674xCpu, addr: u32, size: u32, val: u64) {
        self.inner.on_l2_write(cpu, addr, size, val);
    }

    #[inline]
    fn on_irq_accept(&mut self, cpu: &mut C674xCpu, irq_num: u32) {
        self.inner.on_irq_accept(cpu, irq_num);
    }

    #[inline]
    fn on_irq_return(&mut self, cpu: &mut C674xCpu) {
        self.inner.on_irq_return(cpu);
    }

    #[inline]
    fn on_guard_pc(&mut self, cpu: &mut C674xCpu, pc: u32) {
        self.inner.on_guard_pc(cpu, pc);
    }

    #[inline]
    fn aot_pkt_hw_mask(&self) -> Option<&[u64]> {
        self.jit.pkt_hw_mask_slice()
    }

    #[inline]
    fn aot_run(&mut self, cpu: &mut C674xCpu, cycle_limit: u64) -> i32 {
        self.jit.run_with_bus(cpu, self.inner, cycle_limit)
    }

    #[inline]
    fn aot_invalidate(&mut self, cpu: &mut C674xCpu) {
        self.jit.invalidate_on_cpu(cpu);
    }

    #[inline]
    fn aot_check_l2_write(&mut self, cpu: &mut C674xCpu, off: u32, size: u32) {
        self.jit.check_l2_write_on_cpu(cpu, off, size);
    }
}

// Keep `C674xStatus` imported for docs/non-JIT targets without unused-import warnings.
const _: fn(u8) -> C674xStatus = C674xStatus::from_u8;
