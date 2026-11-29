#ifndef KYTY_COMMON_NULL_BACKEND_H_
#define KYTY_COMMON_NULL_BACKEND_H_

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// KYTY_NULL_GPU=1 (off by default): a GPU that costs nothing, to measure how fast the guest's own
// threads and the HLE libraries run without the host GPU path.
//
// Submissions are still queued to the GPU command thread and their PM4 is walked there, but only
// for what the guest can observe: labels, end-of-pipe and release-mem writes (immediate, in
// submission order, timestamps from the reference clock), WAIT_REG_MEM and semaphores, CP DMA and
// WRITE_DATA (done on the CPU), interrupts and flips. Draws, dispatches and PSSR are dropped
// before they reach the renderer, so no Vulkan work is recorded or submitted for them, nothing
// enters the buffer or texture caches, and no guest page is write-protected. Flips complete as
// soon as the CP reaches them (no vblank wait) and present nothing. GPU-produced data (shader
// output, readbacks) is never written: the guest reads what was there before (zero).
//
// Not to be confused with Common::NullGpu (cpuReplay.h), the CPU-only frame replay, which records
// every command buffer and only skips their execution.
namespace Common::NullBackend {

// KYTY_PSVI_MODE=drive implies the null backend: PSVI completes the title's command stream and the
// emulator renders and presents nothing of its own (graphics/psvi.h).
[[nodiscard]] inline bool Enabled() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_NULL_GPU");
		const char* psvi  = std::getenv("KYTY_PSVI_MODE");
		return (value != nullptr && std::strcmp(value, "1") == 0) ||
		       (psvi != nullptr && std::strcmp(psvi, "drive") == 0);
	}();
	return on;
}

enum class Counter : uint32_t {
	Draws,          // Draw packets dropped.
	Dispatches,     // Dispatch packets dropped (both queues).
	Pssr,           // PSSR requests dropped.
	Labels,         // Label values written by RELEASE_MEM / end-of-pipe (data_sel 1, 2).
	Timestamps,     // Reference-clock timestamps written by RELEASE_MEM (data_sel 3, timer queries).
	GdsReads,       // RELEASE_MEM data_sel 5 (GDS) reads.
	Interrupts,     // End-of-pipe interrupts raised.
	OcclusionDumps, // Occlusion / ZPASS dumps (event 0x39) answered with synthetic counts.
	DmaBytes,       // CP DMA / COPY_DATA bytes done on the CPU.
	Flips,          // Flips completed.
	Count
};

namespace Detail {
inline std::atomic<uint64_t> g_counters[static_cast<uint32_t>(Counter::Count)] {};
} // namespace Detail

inline void Add(Counter counter, uint64_t value = 1) noexcept {
	Detail::g_counters[static_cast<uint32_t>(counter)].fetch_add(value, std::memory_order_relaxed);
}

[[nodiscard]] inline uint64_t Get(Counter counter) noexcept {
	return Detail::g_counters[static_cast<uint32_t>(counter)].load(std::memory_order_relaxed);
}

} // namespace Common::NullBackend

#endif /* KYTY_COMMON_NULL_BACKEND_H_ */
