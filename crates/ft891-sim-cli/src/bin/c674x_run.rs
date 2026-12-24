//! Clean-room Rust TMS320C6746 DSP system emulator CLI (Phase 3 placeholder).

fn main() {
    let _ = (
        ft891_sim_core::PORT_BASE_SHA,
        ft891_sim_jit::jit_supported(),
    );
    eprintln!("c674x-run: not yet ported (Phase 3)");
    std::process::exit(2);
}
