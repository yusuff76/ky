#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PSVI_ORACLE_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PSVI_ORACLE_H

// KYTY_PSVI_ORACLE=<dir>: a dump of what the command processor executed, op by op, for verifying
// another backend against this renderer on recorded frames (format: workers/PSVIORACLE/NOTES.md,
// and header.json in the dump). Off by default; every hook is one relaxed load when off. All hooks
// run on the GPU command thread (ProcessPm4 and the renderer under it).
//   ops.bin       one record per draw/dispatch packet in execution order (skipped ones included)
//   segments.bin  raw register-file hashes at REWIND releases, submission ends, flips, suspend
//                 points (KYTY_PSVI_ORACLE_FULL=1: the full register arrays too)
//   sync.bin      label writes, waits, events, flips in execution order
//   snapshots/    KYTY_PSVI_ORACLE_SNAPSHOTS=1: per op and stage the resolved resources and the
//                 specialization
//   header.json, summary.json

#include <atomic>
#include <cstdint>
#include <vector>

namespace Libs::Graphics {

struct DrawRenderState;
struct DrawTargets;
struct GraphicsPipelineKey;
struct ShaderComputeInputInfo;

namespace PsviOracle {

namespace Detail {
inline std::atomic<bool> g_on {false};
} // namespace Detail

[[nodiscard]] inline bool On() noexcept {
	return Detail::g_on.load(std::memory_order_relaxed);
}

// Op outcome (ops.bin status).
enum Status : uint32_t {
	Executed         = 0,
	Predicated       = 1,
	CondExec         = 2,
	ZeroInstances    = 3,
	ZeroWork         = 4,
	ConsumedSpecial  = 5,
	NullShader       = 6,
	NoTopology       = 7,
	FailedShader     = 8,
	PrepareSkip      = 9,
	RectNoExports    = 10,
	NoEmit           = 11,
	SkipTaint        = 12,
	MeshEmpty        = 13,
	ComputeConsumed  = 14,
	DispatchLimit    = 15,
	NullBackend      = 16,
	AsyncSkip        = 17,
	Unknown          = 0xffff,
};

// Reads the environment once (GuestGpu's constructor) and opens the dump.
void Init();
// Flushes and closes the files and prints the counters (also at exit; safe to call again).
void Finish();
// PSVI gold (graphics/psviGold.cpp): with KYTY_PSVI_GOLD=1 and a live frame capture
// (KYTY_FRAME_CAPTURE) the dump is windowed: nothing is recorded while the window is closed, so op
// ordinals, frames and flips count from the capture start. GPU command thread.
void SetWindow(bool open);
// Ops recorded so far: during a draw or dispatch the ordinal it gets. UINT64_MAX when off.
[[nodiscard]] uint64_t NextOrdinal();
// Suspend points recorded so far (the frame_index of the next op). UINT32_MAX when off.
[[nodiscard]] uint32_t FrameIndex();

// Command processor (graphicsRun.cpp).
void BeginSubmission(uint32_t queue, const uint32_t* commands);
void BeginPacket(uint32_t queue, const uint32_t* guest_packet, const uint32_t* decode,
                 uint32_t remaining_dw, const uint32_t* range);
void AbortPacket();
void EndPacket(uint32_t consumed_dw);
void PredicatedSkip(uint32_t queue, const uint32_t* guest_packet, const uint32_t* decode,
                    uint32_t remaining_dw, const uint32_t* range);
void SubmissionEnd(uint32_t queue, const uint32_t* commands);
void SuspendPoint();
void Flip(bool cpu);
void LabelWrite(uint64_t address, uint64_t value, uint32_t size);
void WaitEval(uint64_t address, uint32_t width, uint32_t func, uint64_t ref, uint64_t mask,
              uint64_t value, bool passed, bool released);
void DrawCount(uint32_t draw_count, bool gpu_count, bool cpu_expanded);

// Renderer.
void HostOp(uint32_t count, uint32_t instances, uint64_t address);
void SetStatus(Status status);
void Program(const void* input_info, uint32_t stage, uint64_t code_addr, uint64_t code_hash,
             uint32_t user_data_count, const std::vector<uint32_t>& static_state);
void GraphicsStages(const DrawRenderState& state);
void ComputeStage(const ShaderComputeInputInfo& input);
void GraphicsPipeline(const GraphicsPipelineKey& key, const DrawTargets& targets, uint32_t mrt_mask,
                      uint32_t topology);
void ComputePipeline(uint64_t module_id);
void Viewport(const float viewport[6], int32_t x, int32_t y, uint32_t width, uint32_t height,
              uint32_t count, uint32_t render_width, uint32_t render_height);

} // namespace PsviOracle
} // namespace Libs::Graphics

#endif // GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_PSVI_ORACLE_H
