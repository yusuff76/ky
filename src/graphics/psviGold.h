#ifndef EMULATOR_SRC_GRAPHICS_PSVIGOLD_H_
#define EMULATOR_SRC_GRAPHICS_PSVIGOLD_H_

// KYTY_PSVI_GOLD=1 with a live frame capture (KYTY_FRAME_CAPTURE): golden data for verifying another
// backend (PSVI) offline against this renderer, written into the capture folder:
//   gpu-state/  every host image with GPU-produced contents at the capture start (raw texels per
//               mip/layer, the cache's image key, the Vulkan format), and the capture's snapshot gets the
//               full buffer write-back (KYTY_FRAME_CAPTURE_FLUSH=2 semantics)
//   golden/     the render targets at every pass boundary (target set change, suspend point, flip) of the
//               captured frames, and the display buffer at every flip, indexed by oracle op ordinals
// and windows the oracle dump (KYTY_PSVI_ORACLE) to the captured frames. Format:
// workers/PSVIGOLD/NOTES.md (section FORMAT). Off by default: every hook is one relaxed load.

#include <atomic>
#include <cstdint>
#include <filesystem>

namespace Libs::Graphics {

struct DrawTargets;

namespace PsviGold {

namespace Detail {
inline std::atomic<bool> g_window {false};
} // namespace Detail

// The captured frames are running on the GPU thread (hooks below have work to do).
[[nodiscard]] inline bool Window() noexcept {
	return Detail::g_window.load(std::memory_order_relaxed);
}

// KYTY_PSVI_GOLD=1 (read once).
[[nodiscard]] bool Enabled() noexcept;

// Frame capture, before the snapshot: the full buffer write-back's figures (for gpu-state/summary.json).
void NoteBufferFlush(uint64_t buffers, uint64_t bytes, uint64_t pages_written, uint64_t pages_cpu,
                     uint64_t pages_overlap, double seconds);

// Frame capture start, on the GPU thread held between two packets, GPU drained, right after the
// snapshot was read: writes <directory>/gpu-state and opens the window for `frames` frames.
// The next suspend point is the capture's start point (kept out of the oracle dump, as a replay's
// oracle never sees it either). live_capture: the window closes at the point that ends the last
// frame; a replay (false) ends without one and closes it with CaptureEnd.
void CaptureStart(const std::filesystem::path& directory, uint64_t frames, bool live_capture);
// GPU thread: closes the window if it is open (end of a replayed pass).
void CaptureEnd();

// GPU thread hooks (only called while Window()).
// A draw resolved its render targets (PrepareDrawRenderState): a different set ends the pass.
void Targets(const DrawTargets& targets);
// Around PsviOracle::SuspendPoint(): the start and end suspend points of the capture are kept out
// of the oracle dump; the others end a pass and a frame.
void SuspendPointBegin();
void SuspendPointEnd();
// A GPU flip was prepared (CommandProcessor::Flip): ends the pass and reads the display buffer.
void Flip(int handle, int index);
// A CPU flip was prepared: ends the pass (no display image).
void CpuFlip();

} // namespace PsviGold
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PSVIGOLD_H_
