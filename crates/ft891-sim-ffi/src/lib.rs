//! Flat C ABI (`libft891sim`) matching `ft-891-firmware-study/sim/core/ft891_api.h`.

/// ABI version constant for the native observer interface.
pub const FT891_SIM_OBS_ABI_VERSION: u32 = 1;

/// Returns the native observer ABI version exported by this library.
#[unsafe(no_mangle)]
pub extern "C" fn ft891_sim_abi_version() -> u32 {
    let _ = ft891_sim_core::PORT_BASE_SHA;
    let _ = ft891_sim_jit::jit_supported();
    FT891_SIM_OBS_ABI_VERSION
}
