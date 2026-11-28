#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMING_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>

namespace Libs::Graphics {

struct GraphicContext;

// Diagnostic (KYTY_GPU_TIMING=1, off by default): how long the GPU itself works per guest frame,
// and on what. Every command buffer the CommandScheduler begins (graphics queue: the main buffers,
// their split segments and detached readback buffers; the copy queue's buffers) gets a timestamp
// at its start (top of pipe) and its end (bottom of pipe). With per-op marks on (the default;
// runtime toggle gpu_timing_ops=0 turns them off), guest draws and dispatches and the emulator's
// own GPU work (uploads, readback copies, detiling, image copies, BVH emulation, indirect
// prepasses, ...) write a bottom-of-pipe timestamp where their region begins and ends: the time
// between two consecutive timestamps of a buffer is the time the GPU needed to finish the work
// recorded between them, and it goes to the region that was open there (the usual end-to-end
// attribution; the parts add up to the buffer's span).
// Results are read without any CPU wait by a thread of this module (vkGetQueryPoolResults without
// WAIT, a few frames late), and every KYTY_GPU_TIMING_PERIOD seconds (default 5) it prints:
//   [gpu-time]      GPU busy ms per frame per queue (union of the buffers' intervals), idle gaps
//   [gpu-time-cat]  ms per frame per category
//   [gpu-time-top]  the 10 guest programs (shader hash) with the most GPU time
// KYTY_GPU_TIMING_NAMES=<tsv of "hash<TAB>name">: names for the top list.
// Needs timestamp support on the queue family (timestampValidBits) and a nonzero timestampPeriod;
// otherwise it stays off (and says so). Off, every hook is one load of a plain bool.
namespace GpuTiming {

enum class Category : uint8_t {
	EmuOther,        // Emulator work outside a named region: barriers, binds, small copies.
	GuestDraw,       // A guest draw (pixel shader hash, else vertex shader hash).
	GuestDispatch,   // A guest dispatch (compute shader hash).
	Readback,        // GPU->CPU copies: detached readback buffers, copy-queue buffers, downloads.
	Upload,          // CPU->GPU copies: staging/stream copies into buffers and images.
	Detile,          // Tiling/detiling and format conversion compute passes.
	ImageCopy,       // Image copies, resolves, blits, depth/colour reinterpretation.
	Clear,           // Image and buffer clears/fills the emulator records.
	RayTracing,      // BVH emulation: walks, acceleration structure builds, state setup.
	IndirectPrepass, // Indirect-argument guards and the mesh-indirect (INDLDS) prepass.
	FaultTracking,   // GPU write-fault bitmap processing.
	Upscaler,        // PSSR/FSR passes.
	ProbeTop,        // KYTY_GPU_TIMING_PROBE_TOP: top-of-pipe stamp before a probed draw.
	Count
};

namespace Detail {
inline std::atomic<bool> g_enabled {false}; // Set once at device creation, before any recording.
inline std::atomic<bool> g_ops {false};     // Per-op marks; refreshed when a command buffer begins.
void        MarkSlow(vk::CommandBuffer command, Category category, uint64_t hash);
} // namespace Detail

// Whether KYTY_GPU_TIMING asks for timing (environment only; the device may still refuse).
[[nodiscard]] bool Requested();

// After the device and its queues exist. Turns timing on when the device supports it.
void Initialize(GraphicContext& graphics);
// Before the device is destroyed: stops the reader thread and frees the query pools.
void Shutdown();

[[nodiscard]] inline bool Enabled() noexcept {
	return Detail::g_enabled.load(std::memory_order_relaxed);
}

enum class BufferKind : uint8_t { Main, Detached, CopyQueue, Count };

// Right after `command` was begun / right before it is ended.
void BeginBuffer(vk::CommandBuffer command, BufferKind kind);
void EndBuffer(vk::CommandBuffer command);

// From here on, the work recorded into `command` belongs to `category` (`hash`: guest program).
inline void Mark(vk::CommandBuffer command, Category category, uint64_t hash = 0) {
	if (Detail::g_ops.load(std::memory_order_relaxed)) {
		Detail::MarkSlow(command, category, hash);
	}
}

// KYTY_GPU_TIMING_PROBE_TOP: a top-of-pipe timestamp (written when the command processor gets
// here, not when earlier work is done) that opens a "probe_top" region; the next mark closes it.
void MarkTop(vk::CommandBuffer command, uint64_t hash);

// Marks `category` now and EmuOther when it goes out of scope.
class Region {
public:
	Region(vk::CommandBuffer command, Category category, uint64_t hash = 0): m_command(command) {
		Mark(command, category, hash);
	}
	~Region() { Mark(m_command, Category::EmuOther); }
	Region(const Region&)            = delete;
	Region& operator=(const Region&) = delete;

private:
	vk::CommandBuffer m_command;
};

// One presented guest frame (videoOut flip).
void NoteFlip();

} // namespace GpuTiming
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMING_H_
