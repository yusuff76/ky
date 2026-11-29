#ifndef KYTY_GRAPHICS_PSVI_H_
#define KYTY_GRAPHICS_PSVI_H_

#include <atomic>
#include <cstdint>

// KYTY_PSVI=<path to libpsvi_ffi.so / psvi_ffi.dll> (off by default): loads the PSVI backend
// (Rust crate psvi-ffi, C interface in its include/psvi_ffi.h) and forwards the guest's GPU intake
// events to it: command buffer submits (graphics and compute), rewind releases, flips executed by
// the command processor, suspend points and shader registrations. Only for GTA VI (PPSA38500)
// 01.002.001, like the title patches. KYTY_PSVI_CONFIG=<json> is passed to psvi_ffi_create.
//
// KYTY_PSVI_MODE=observe (default) | drive. In drive mode PSVI replaces the emulator's command
// processor for the title (see Drive() below); psvi_off / psvi_stop are ignored then.
//
// The default runs PSVI as an OBSERVER: KytyPS5's own path still does everything (labels,
// flips, rendering or KYTY_NULL_GPU), so PSVI cannot stall the game. The hooks only enqueue an
// event: PSVI never reads guest memory on a game thread and takes no lock there; its scan thread
// reads guest memory through zero-copy views of the backing alias (TryGetBackingView) and
// LibKernel::Memory::CopySparseMemory for everything else.
// PSVI logs "PSVI ..." lines every 5 s and "PSVI-JSON {...}" snapshots to stdout.
//
// Runtime toggles (KYTY_TOGGLE_FILE, read once per suspend point): psvi_off=1 stops forwarding
// (the hooks cost one relaxed load); back to 0 restarts PSVI's scan state, which resynchronises at
// the next release. psvi_stop=1 shuts PSVI down for good (finishes its queue, final report).
// psvi_view / psvi_verify / psvi_engine / psvi_wake / psvi_record are forwarded to
// psvi_ffi_set_option when they change (see psvi.cpp), for in-run A/B of PSVI's own factors.
//
// Zero cost when KYTY_PSVI is unset: each hook is one relaxed load of a flag that stays false.
namespace Libs::Graphics::Psvi {

namespace Detail {
inline std::atomic<bool> g_loaded {false}; // the library is loaded and its context exists
inline std::atomic<bool> g_on {false};     // loaded, not switched off, not shut down
inline std::atomic<bool> g_drive {false};  // KYTY_PSVI_MODE=drive and the library accepted it
} // namespace Detail

// Once, before the guest runs (Graphics::Initialize).
void Initialize();

[[nodiscard]] inline bool On() noexcept {
	return Detail::g_on.load(std::memory_order_relaxed);
}
[[nodiscard]] inline bool Loaded() noexcept {
	return Detail::g_loaded.load(std::memory_order_relaxed);
}
// KYTY_PSVI_MODE=drive: PSVI is the title's GPU (null rendering). The GPU command thread gets none
// of the title's submissions, rewind releases or suspend points; PSVI writes the labels, does the
// command-stream memory writes, timer queries and occlusion dumps, completes flips (through
// VideoOutDriver::FlipFromPsvi) and waits for safe-for-rendering. Implies KYTY_NULL_GPU
// (common/nullBackend.h): nothing is rendered or presented by the emulator. Set before the guest
// runs and never changes.
[[nodiscard]] inline bool Drive() noexcept {
	return Detail::g_drive.load(std::memory_order_relaxed);
}

// Call only when On() (SuspendPoint: when Loaded(), it also reads the toggles).
void Submit(uint32_t queue, const uint32_t* commands, uint32_t dwords);
void ReleaseRewind(const uint32_t* rewind);
void Flip();
void SuspendPoint();
// Interface v5: the full registration record (user-data header, input semantics, scratch size) goes
// to psvi_ffi_shader_record; a v4 library gets (address, type, size) through psvi_ffi_shader.
void ShaderRegistered(uint64_t code_address, uint32_t shader_type, uint32_t code_bytes, uint64_t user_data,
                      uint64_t input_semantics, uint32_t num_input_semantics, uint32_t scratch_size_dwords);
// Drive mode: guest memory events for PSVI's coherence registry (1 unmapped, 2 streamed data
// landed (AMPR read), 3 AMM map/unmap of streamed pages). Call only when Drive().
void MemEvent(uint32_t kind, uint64_t addr, uint64_t len);
// Drive mode (interface v4): the emulator's fault handler asks PSVI first (class-E ranges, the
// protection-fault fallback of its write tracking). Async-signal-safe. True: handled, retry.
// Call only when Drive().
[[nodiscard]] bool Fault(uint64_t addr, bool write);

} // namespace Libs::Graphics::Psvi

#endif // KYTY_GRAPHICS_PSVI_H_
