//! Pure-Rust Cranelift JIT accelerator for the FT-891 TMS320C6746 DSP core.

pub use ft891_sim_core::PORT_BASE_SHA;

/// Returns `true` when the Cranelift JIT backend is available on the current host.
pub fn jit_supported() -> bool {
    cfg!(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "s390x"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_support_check_runs() {
        let _ = jit_supported();
    }
}
