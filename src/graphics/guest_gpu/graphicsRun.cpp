#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/psviGold.h"
#include "graphics/psvi.h"
#include "graphics/host_gpu/renderer/cache/srtReadStats.h"
#include "graphics/host_gpu/renderer/cache/readbackOrigin.h"

#include "common/guestFaultPcs.h"
#include "common/assert.h"
#include "common/compilePause.h"
#include "common/debugCounters.h"
#include "common/faultReport.h"
#include "common/logging/log.h"
#include "common/cpuReplay.h"
#include "common/nullBackend.h"
#include "common/perfSummary.h"
#include "common/profiler.h"
#include "common/runtimeToggles.h"
#include "common/shaderCompileStatus.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/computePrescan.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/command_processor/psviOracle.h"
#include "graphics/guest_gpu/command_processor/rawCommandBuffer.h"
#include "graphics/guest_gpu/command_processor/waitDiagnostics.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <csetjmp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <thread>
#include <tuple>
#include <vector>

#include <fmt/format.h>

namespace Common {
extern thread_local std::jmp_buf* g_dbg_recover;
}

namespace Libs::Graphics {

static thread_local Pm4Execution* g_current_execution = nullptr;
static thread_local GuestGpu*     g_gpu_state         = nullptr;

GuestGpu::GuestGpu(RenderContext& renderer): m_renderer(renderer) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	PsviOracle::Init();
	WaitDiag::StartReporter();
	for (auto& limit: m_packet_limit) {
		limit.store(UINT64_MAX, std::memory_order_relaxed);
	}
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	PsviOracle::Finish();
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		command();
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	});
	done.acquire();
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
	Prescan(0, commands);
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
	Prescan(1 + compute_queue, commands);
}

void GuestGpu::ReleaseRewind(const uint32_t* rewind) {
	// The REWIND packet is two dwords; a chaining INDIRECT_BUFFER packet, four, follows it.
	// Rewinds patched by queue are not told apart: the compute registers of queue 0 are used.
	Prescan(0, {rewind + 2, 4});
}

void GuestGpu::Prescan(uint32_t queue_id, std::span<const uint32_t> commands) {
	// Diagnostic switch for comparisons.
	static const bool disabled = std::getenv("KYTY_NO_TRANSLATE_AHEAD") != nullptr;
	// KYTY_NULL_GPU: nothing is translated or run.
	if (disabled || Common::NullBackend::Enabled()) {
		return;
	}
	struct Sink final: ComputePrescanSink {
		PipelineCache& cache;
		bool           async_compute;
		Sink(PipelineCache& c, bool async): cache(c), async_compute(async) {}
		void Found(const HW::CsStageRegisters& regs, uint32_t dispatch_initiator) override {
			cache.TranslateComputeAhead(regs, dispatch_initiator, async_compute);
		}
		void FoundDispatch(const HW::CsStageRegisters& regs, uint32_t dispatch_initiator,
		                   const uint32_t* groups, uint64_t indirect_args) override {
			cache.TranslateComputeAhead(regs, dispatch_initiator, async_compute);
			if (cache.LookaheadActive()) {
				cache.LookaheadCompute(regs, dispatch_initiator, async_compute, groups, indirect_args);
			}
		}
		void FoundDraw(CommandProcessor& shadow, bool indirect) override {
			cache.TranslateGraphicsAhead(shadow.GetCtx(), shadow.GetUcfg(), shadow.GetShCtx(),
			                             indirect);
		}
	} sink(m_renderer.GetPipelineCache(), queue_id != 0);
	std::scoped_lock lock(m_prescan_mutex);
	// KYTY_NO_GRAPHICS_AHEAD=1: dispatches only. A register packet the shadow cannot apply
	// stops this scan's graphics part only (and leaks what it held).
	static const bool graphics = std::getenv("KYTY_NO_GRAPHICS_AHEAD") == nullptr;
	CommandProcessor* shadow   = nullptr;
	if (graphics && queue_id == 0) {
		if (m_prescan_shadow == nullptr) {
			m_prescan_shadow = std::make_unique<CommandProcessor>(m_renderer, 0);
		}
		shadow = m_prescan_shadow.get();
	}
	std::jmp_buf recover;
	auto* const  previous = Common::g_dbg_recover;
	if (shadow != nullptr && setjmp(recover) != 0) {
		// Ran into an error: the compute scan is redone without the shadow.
		Common::g_dbg_recover = previous;
		static const bool keep_going = [] {
			const char* value = std::getenv("KYTY_KEEP_GOING");
			return value != nullptr && std::strcmp(value, "1") == 0;
		}();
		if (keep_going) {
			const auto& diag = Common::LastFatalDiagnostic();
			Log::WriteToConsoleAndLog(
			    fmt::format("KYTY_KEEP_GOING prescan recovery escaped at {}:{}: {}\n",
			                diag.file, diag.line, diag.text));
		}
		m_prescan_shadow->Reset();
		PrescanComputeDispatches(commands, m_prescan_regs[queue_id], sink);
		return;
	}
	if (shadow != nullptr) Common::g_dbg_recover = &recover;
	PrescanComputeDispatches(commands, m_prescan_regs[queue_id], sink, shadow);
	Common::g_dbg_recover = previous;
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
}

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	// Do not hold a queue lock while waiting: asynchronous work may be needed to
	// process the preceding graphics frame. The first point returns immediately.
	m_suspend_point_ready.acquire();
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
	}
	return *processor;
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances                    = 1;
	m_num_instances_addr               = 0;
	m_num_instances_count_addr         = 0;
	m_num_instances_args_addr          = 0;
	m_num_instances_max_count          = 0;
	m_num_instances_stride             = 0;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
}

// Pops a pushed context, then resets the register state the operation bits name.
void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

void CommandProcessor::BufferInit() {
	m_draws = 0;
	GetScheduler().Begin(m_ctx, m_ucfg, m_sh_ctx);
}

void CommandProcessor::BufferFlush() {
	// KYTY_NULL_GPU: nothing is recorded, so nothing is submitted.
	if (Common::NullBackend::Enabled()) {
		return;
	}
	GetScheduler().Flush();
	// The occlusion counters reach a guest that polls them without waiting for a later fence.
	m_renderer.GetOcclusionQueries().Publish();
}

void CommandProcessor::BufferWait() {
	BufferInit();
	GetScheduler().Finish();
}

void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	}
}

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	NoteGuestSync();
	const T value = *addr;
	if (!TestWaitRegMemValue(value, ref, mask, func)) {
		if (Common::NullGpu::Enabled() && g_gpu_state != nullptr) {
			const auto queue_id = m_interrupt_event_id == 0
			                          ? 0u
			                          : 1u + static_cast<uint32_t>(m_interrupt_event_id) - GuestGpu::ComputeQueueBase;
			if (g_gpu_state->TakeWaitRelease(queue_id)) {
				if (PsviOracle::On()) {
					PsviOracle::WaitEval(reinterpret_cast<uint64_t>(addr), sizeof(T), func, ref, mask,
					                     value, false, true);
				}
				return;
			}
		}
		NoteWaitPoll(addr, sizeof(T) == sizeof(uint64_t), func, ref, mask, value);
		SuspendPm4();
	} else if (PsviOracle::On()) {
		PsviOracle::WaitEval(reinterpret_cast<uint64_t>(addr), sizeof(T), func, ref, mask, value,
		                     true, false);
	}
}

bool GuestGpu::TakeWaitRelease(uint32_t queue_id) noexcept {
	if (!m_counting || m_packets[queue_id].load(std::memory_order_relaxed) >=
	                       m_packet_limit[queue_id].load(std::memory_order_acquire)) {
		return false;
	}
	auto tokens = m_wait_releases.load(std::memory_order_acquire);
	while (tokens != 0 && !m_wait_releases.compare_exchange_weak(tokens, tokens - 1, std::memory_order_acq_rel)) {
	}
	if (tokens == 0) return false;
	m_released_waits.fetch_add(1, std::memory_order_acq_rel);
	return true;
}

uint32_t CommandProcessor::DiagnosticsSlot() const {
	return m_interrupt_event_id >= 0x20 ? static_cast<uint32_t>(m_interrupt_event_id - 0x20) + 1u
	                                    : 0u;
}

// Which packet this queue polls and what it read. The buffer cache is asked on the first poll and
// every 8192 polls after (the GPU command thread owns it).
void CommandProcessor::NoteWaitPoll(const void* address, bool is64, uint32_t func, uint64_t ref,
                                    uint64_t mask, uint64_t value) {
	if (!WaitDiag::Enabled()) {
		return;
	}
	WaitDiag::WaitPacket packet;
	packet.is64      = is64;
	packet.func      = func;
	packet.address   = reinterpret_cast<uint64_t>(address);
	packet.mask      = mask;
	packet.reference = ref;
	packet.value     = value;
	if (g_current_execution != nullptr) {
		g_current_execution->DiagnosticPacketLocation(packet.buffer, packet.offset_dw);
	}
	const auto now   = WaitDiag::NowMs();
	auto&      diag  = WaitDiag::Global();
	const auto polls = diag.NotePoll(DiagnosticsSlot(), packet, now);
	if (polls == 1 || polls % 8192u == 0) {
		const auto size = is64 ? sizeof(uint64_t) : sizeof(uint32_t);
		if (GuestRange {packet.address, size}.Valid()) {
			auto& buffers          = m_renderer.GetBufferCache();
			packet.gpu_modified    = buffers.IsRegionGpuModified(packet.address, size) ? 1 : 0;
			packet.gpu_dirty       = buffers.HasGpuDirtyBytes(packet.address, size) ? 1 : 0;
			diag.NotePoll(DiagnosticsSlot(), packet, now);
		}
	}
}

void CommandProcessor::NoteLabelWrite(const void* address, uint64_t value, uint32_t size) {
	if (PsviOracle::On()) PsviOracle::LabelWrite(reinterpret_cast<uint64_t>(address), value, size);
	if (WaitDiag::Enabled()) {
		WaitDiag::Global().NoteLabel(reinterpret_cast<uint64_t>(address), value, size,
		                             DiagnosticsSlot(), WaitDiag::NowMs());
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::NoteGuestSync() {
	m_renderer.GetBufferCache().NoteGuestSync();
}

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	NoteGuestSync();
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
	} else if (*counter == 0) {
		SuspendPm4();
	} else {
		(*counter)--;
	}
}

// KYTY_NULL_GPU: GDS (64 KiB) lives on the CPU; only CP packets touch it, since nothing else runs.
static constexpr uint32_t NullGdsDwords = 0x10000u / 4u;
static uint32_t*          NullGds() {
	static uint32_t gds[NullGdsDwords] {};
	return gds;
}

// KYTY_NULL_GPU: CP DMA done by the CPU. Addresses are guest addresses, which the host maps 1:1;
// GDS offsets are in bytes.
static void NullDmaData(bool dst_gds, uint64_t dst, bool src_immediate, bool src_gds, uint64_t src,
                        uint32_t num_bytes) {
	Common::NullBackend::Add(Common::NullBackend::Counter::DmaBytes, num_bytes);
	auto* const gds = reinterpret_cast<uint8_t*>(NullGds());
	if (dst_gds) {
		if (dst >= NullGdsDwords * 4u) {
			return;
		}
		num_bytes = static_cast<uint32_t>(std::min<uint64_t>(num_bytes, NullGdsDwords * 4u - dst));
	}
	auto* const out = dst_gds ? gds + dst : reinterpret_cast<uint8_t*>(dst);
	if (src_immediate) {
		const auto value = static_cast<uint32_t>(src);
		for (uint32_t offset = 0; offset + 4u <= num_bytes; offset += 4u) {
			std::memcpy(out + offset, &value, 4u);
		}
		return;
	}
	if (src_gds) {
		if (src >= NullGdsDwords * 4u) {
			std::memset(out, 0, num_bytes);
			return;
		}
		num_bytes = static_cast<uint32_t>(std::min<uint64_t>(num_bytes, NullGdsDwords * 4u - src));
	}
	const auto* const in = src_gds ? gds + src : reinterpret_cast<const uint8_t*>(src);
	std::memmove(out, in, num_bytes);
}

void CommandProcessor::WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}

	// A GDS destination is a 16-bit DWORD offset.
	if (dst_sel == 6) {
		if (Common::NullBackend::Enabled()) {
			for (uint32_t i = 0; i < dw_num; i++, dst += !write_one_address) {
				if ((dst & 0xffffu) < NullGdsDwords) {
					NullGds()[dst & 0xffffu] = src[i];
				}
			}
			return;
		}
		for (uint32_t i = 0; i < dw_num; i++, dst += !write_one_address) {
			m_renderer.GetBufferCache().FillBuffer((dst & 0xffffu) * 4u, 4u, src[i], true);
		}
		return;
	}

	m_renderer.GetRenderExecutor().ForgetIndirectArgs(
	    dst, write_one_address ? 4u : uint64_t {dw_num} * 4u);
	// Completion labels can be reused immediately; memcpy may write a destination twice.
	auto* output = reinterpret_cast<volatile uint32_t*>(dst);
	for (uint32_t i = 0; i < dw_num; i++) {
		if (dw_num <= 4u) {
			NoteLabelWrite(const_cast<const uint32_t*>(output), src[i], sizeof(uint32_t));
		}
		*output = src[i];
		output += !write_one_address;
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const auto value = Sync::ReadReferenceClock();
	std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
	static std::atomic<uint32_t> clock_log_count {0};
	if (clock_log_count.fetch_add(1) < 64) {
		LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
		     " size=%u\n",
		     dst_address, value, num_bytes);
	}
}

void CommandProcessor::GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset) {
	auto& counters = m_renderer.GetRenderExecutor().m_mip_stats;
	// Each of up to 256 2-dword slots after the 16-dword header holds the clamped sample count
	// (dword 0 bits 0-23), the slot id (bits 24-31), the unclamped sample count (dword 1 bits 0-23)
	// and the finest mip sampled (bits 24-27, 15 for none). A non-zero header dword 0 then marks
	// the report complete.
	if (dst != nullptr && size >= 64) {
		const auto slots = std::min((size - 64) / 8, 256u);
		for (uint32_t slot = 0; slot < slots; slot++) {
			const auto& counter = counters[slot];
			dst[16 + slot * 2]  = (slot << 24u) | uint32_t {counter.clamped};
			dst[16 + slot * 2 + 1] =
			    (uint32_t {counter.finest_level} << 24u) | uint32_t {counter.unclamped};
		}
		dst[0] = 1;
	}
	if (reset) {
		counters = {};
	}
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		// kNowhere discards the GL2 prefetch destination without a guest-visible write.
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	if (Common::NullBackend::Enabled()) {
		bool src_gds = false;
		if (src_sel != 2 && !decode_gds(src_sel, src_gds)) {
			EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
		}
		NullDmaData(dst_gds, dst_address_or_offset, src_sel == 2, src_gds,
		            src_address_or_offset_or_immediate, num_bytes);
		return;
	}
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (!dst_gds) {
		m_renderer.GetRenderExecutor().ForgetIndirectArgs(dst_address_or_offset, num_bytes);
	}
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		if (!dst_gds) {
			RefreshLiveCommands(dst_address_or_offset, num_bytes);
		}
		return;
	}
	bool src_gds = false;
	if (!decode_gds(src_sel, src_gds)) {
		EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
	}
	if (src_gds && dst_gds) {
		EXIT("unsupported dmaData GDS-to-GDS copy\n");
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
	if (!dst_gds) {
		RefreshLiveCommands(dst_address_or_offset, num_bytes);
	}
}

void GuestGpu::Enqueue(Submission submission) {
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	submission.epoch = m_epoch.load(std::memory_order_acquire);
	m_accepted[submission.queue_id].fetch_add(1, std::memory_order_acq_rel);
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_available.Signal();
}

std::string GuestGpu::DescribeUnfinished() {
	std::string text;
	SendCommandSync([&] {
		Common::LockGuard lock(m_queue_mutex);
		text += fmt::format("gpu: {} submissions queued, {} suspend points done, counting {}, epoch {}\n",
		                    m_submission_count, m_suspend_points_done.load(), m_counting, m_epoch.load());
		for (uint32_t queue = 0; queue < QueueCount; queue++) {
			if (m_queues[queue].empty()) continue;
			const auto& front    = m_queues[queue].front();
			const auto* position = front.execution.Position();
			text += fmt::format("queue {} ({} waiting{}, packets {}, limit {}): ", queue, m_queues[queue].size(),
			                    front.blocked ? ", blocked" : "", m_packets[queue].load(),
			                    m_packet_limit[queue].load() == UINT64_MAX ? int64_t {-1}
			                                                                : static_cast<int64_t>(m_packet_limit[queue].load()));
			if (front.type != SubmissionType::Commands) {
				text += front.type == SubmissionType::SuspendPoint ? "suspend point\n" : "flip\n";
			} else if (position == nullptr) {
				text += fmt::format("not started, {} dwords at 0x{:x}\n", front.commands.size(),
				                    reinterpret_cast<uintptr_t>(front.commands.data()));
			} else {
				text += fmt::format("at 0x{:x} opcode 0x{:02x}:",
				                    reinterpret_cast<uintptr_t>(position), (position[0] >> 8u) & 0xffu);
				const auto dwords = std::min<uint32_t>(KYTY_PM4_LEN(position[0]), 10);
				for (uint32_t index = 0; index < dwords; index++) {
					text += fmt::format(" {:08x}", position[index]);
				}
				text += "\n";
			}
		}
	});
	return text;
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	Common::FaultReport::SetThreadTag("render", "gpu-render");
	Common::FaultReport::RegisterThreadStack();
	Common::PerfSummary::RegisterGpuThread();
	Common::GuestFaultPcs::t_gpu_thread = true;
	Common::CpuPhases::RegisterThread();
	if (const char* phases = std::getenv("KYTY_CPU_PHASES"); phases != nullptr && phases[0] == '1') {
		Common::CpuPhases::Enable(true);
	}
	g_gpu_state = gpu;
	if (const auto processor = Common::Thread::ReserveCoreForCurrentThread(); processor >= 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: command processor assigned to the core of logical processor {}.\n", processor));
	}

	for (;;) {
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         should_stop = false;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_parks.fetch_add(1, std::memory_order_acq_rel);
				gpu->m_idle.Signal();
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					gpu->m_processing = false;
					gpu->m_parks.fetch_add(1, std::memory_order_acq_rel);
					// Every queue is blocked, most often on guest memory or a shader; the bounded
					// wait here is the guest-side part of a frame's wall time.
					Common::PerfSummary::ScopedMicros guest_wait(
					    Common::PerfSummary::Counter::FrameWaitGuestUs);
					gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			g_gpu_state = nullptr;
			return;
		}

		if (command) {
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				const Common::CpuPhases::Scope phase(Common::CpuPhases::Phase::Other);
				command();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		if (WaitDiag::Enabled()) {
			WaitDiag::Global().NoteRunning(submission.queue_id, WaitDiag::NowMs());
		}
		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			const Common::CpuPhases::Scope phase(Common::CpuPhases::Phase::Other);
			return gpu->Process(submission);
		}();
		if (WaitDiag::Enabled() && submission.type == SubmissionType::Commands) {
			using State = WaitDiag::QueueState;
			const bool for_shader = !complete && Common::CompilePause::Paused() &&
			                        Common::ShaderCompileStatus::Read().active > 0;
			WaitDiag::Global().NoteQueue(submission.queue_id,
			                             complete ? State::Idle
			                                      : (for_shader ? State::SuspendedForShader
			                                                    : State::WaitingMemory),
			                             0, WaitDiag::NowMs());
		}

		Common::LockGuard lock(gpu->m_queue_mutex);
		if (!complete) {
			submission.blocked = true;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			gpu->m_completed[submission.queue_id].fetch_add(1, std::memory_order_acq_rel);
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

bool GuestGpu::Process(Submission& submission) {
	auto& cp = GetProcessor(submission.queue_id);

	cp.BufferInit();
	bool complete = true;
	m_counting    = submission.epoch == m_epoch.load(std::memory_order_acquire);

	switch (submission.type) {
		case SubmissionType::Commands:
			complete =
			    cp.Process(submission.execution, submission.commands) == Pm4ProcessResult::Complete;
			if (submission.execution.MadeProgress()) {
				cp.BufferFlush();
			}
			break;
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint:
			// Age caches at the frame boundary, not once per command list.
			if (!Common::NullBackend::Enabled()) {
				m_renderer.RunGarbageCollector();
			}
			cp.BufferFlush();
			if (PsviGold::Window()) PsviGold::SuspendPointBegin();
			if (PsviOracle::On()) PsviOracle::SuspendPoint();
			if (PsviGold::Window()) PsviGold::SuspendPointEnd();
			cp.Reset();
			// Like completion labels, the point has executed once the CP has submitted every
			// packet before it, without waiting for the host GPU.
			m_suspend_points_done.fetch_add(1, std::memory_order_acq_rel);
			m_suspend_point_ready.release();
			break;
	}

	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_made_progress = false;
	const auto oracle_queue   = m_interrupt_event_id == 0
	                                ? 0u
	                                : 1u + static_cast<uint32_t>(m_interrupt_event_id) -
	                                      GuestGpu::ComputeQueueBase;
	if (PsviOracle::On()) PsviOracle::BeginSubmission(oracle_queue, commands.data());
	// Once per submission (the toggle takes a mutex). A resumed submission resolves its views
	// again: the guest may have remapped or rewritten the rest of a span while it waited.
	m_raw_mode = RawCommandBuffer::SubmissionMode();
	for (auto& cursor: execution.m_buffer_stack) {
		cursor.view_ready = false;
	}
	RawCommandBuffer::MaybeReport();
	// GPU writes recorded from here on belong to this queue's indirect-argument window.
	m_renderer.GetBufferCache().SetGuestQueue(static_cast<uint32_t>(m_interrupt_event_id));

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	ProcessPm4(execution);
	if (execution.m_buffer_stack.empty()) {
		if (PsviOracle::On()) PsviOracle::SubmissionEnd(oracle_queue, commands.data());
		// The end of a submission closes the indirect-argument window.
		NoteGuestSync();
		return Pm4ProcessResult::Complete;
	}
	return Pm4ProcessResult::Blocked;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	g_current_execution->m_next_buffer = commands;
	g_current_execution->m_chain       = chain;
}

void CommandProcessor::ResolveCommandView(Pm4Execution::BufferCursor& cursor) {
	cursor.view_ready = true;
	cursor.view       = nullptr;
	if (m_raw_mode == RawCommandBuffer::Mode::Off) {
		return;
	}
	RawCommandBuffer::Add(RawCommandBuffer::Stat::Spans);
	cursor.view = RawCommandBuffer::View(cursor.commands);
	if (cursor.view == nullptr) {
		RawCommandBuffer::Add(RawCommandBuffer::Stat::Fallback);
		return;
	}
	RawCommandBuffer::Add(RawCommandBuffer::Stat::Raw);
	if (m_raw_mode == RawCommandBuffer::Mode::Verify) {
		(void)RawCommandBuffer::Verify(cursor.commands.subspan(cursor.offset_dw),
		                               cursor.view + cursor.offset_dw);
	}
}

void CommandProcessor::RefreshLiveCommands(uint64_t dst, uint64_t size) {
	if (m_raw_mode == RawCommandBuffer::Mode::Off || g_current_execution == nullptr) {
		return;
	}
	std::array<RawCommandBuffer::LiveRange, 16> live {};
	size_t                                      count = 0;
	for (const auto& cursor: g_current_execution->m_buffer_stack) {
		if (cursor.view == nullptr || count == live.size()) {
			continue;
		}
		const auto base = reinterpret_cast<uint64_t>(cursor.commands.data());
		live[count++]   = {base + uint64_t {cursor.offset_dw} * 4u, base + cursor.commands.size_bytes()};
	}
	const auto overlaps = RawCommandBuffer::ForEachLiveOverlap(
	    std::span(live.data(), count), dst, size, [](uint64_t begin, uint64_t bytes) {
		    // Publishes the GPU-written bytes into guest memory, which the alias shows.
		    std::vector<uint8_t> scratch(bytes);
		    const SrtReadStats::SiteScope site(SrtReadStats::Site::Live);
		    (void)LibKernel::Memory::TryReadBufferBacking(begin, scratch.data(), bytes);
	    });
	if (overlaps != 0) {
		RawCommandBuffer::Add(RawCommandBuffer::Stat::LiveRefreshes, overlaps);
	}
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
}

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	const bool debug_dump = graphics_debug_dump_enabled();
	const auto queue_id   = m_interrupt_event_id == 0
	                            ? 0u
	                            : 1u + static_cast<uint32_t>(m_interrupt_event_id) -
	                                  GuestGpu::ComputeQueueBase;
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
			// A replay holds the queue at the packet the recorded run had reached.
			if (g_gpu_state->m_counting &&
			    g_gpu_state->m_packets[queue_id].load(std::memory_order_relaxed) >=
			        g_gpu_state->m_packet_limit[queue_id].load(std::memory_order_acquire)) {
				execution.m_suspended = true;
				return;
			}
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}
		if (!cursor.view_ready) {
			ResolveCommandView(cursor);
		}

		// Handlers read packet DWORDs only; addresses come from packet values, never from here.
		const auto* const decode_base =
		    cursor.view != nullptr ? cursor.view : cursor.commands.data();
		const auto* const packet        = decode_base + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		EXIT_NOT_IMPLEMENTED(remaining_dw < 2);

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			if (PsviOracle::On()) {
				PsviOracle::PredicatedSkip(queue_id, cursor.commands.data() + cursor.offset_dw, packet,
				                           remaining_dw, cursor.commands.data());
			}
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			continue;
		}

		auto handler = g_cp_op_func[opcode];

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(cursor.commands.data()), total_dw, offset,
			     reinterpret_cast<uint64_t>(cursor.commands.data() + offset));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		if (!g_cp_op_keeps_draw_window[opcode]) {
			m_renderer.GetBufferCache().EndDrawWindow();
		}
		const bool oracle = PsviOracle::On();
		if (oracle) {
			PsviOracle::BeginPacket(queue_id, cursor.commands.data() + cursor.offset_dw, packet,
			                        remaining_dw, cursor.commands.data());
		}
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
		EXIT_IF(packet_dw > remaining_dw);
		if (execution.m_suspended) {
			if (oracle) PsviOracle::AbortPacket();
			return;
		}
		if (oracle) PsviOracle::EndPacket(packet_dw);
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (g_gpu_state != nullptr && g_gpu_state->m_counting) {
			// Only this thread writes the counter.
			auto& packets = g_gpu_state->m_packets[queue_id];
			packets.store(packets.load(std::memory_order_relaxed) + 1, std::memory_order_release);
		}
		if (!execution.m_next_buffer.empty()) {
			// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances            = num_instances;
	m_num_instances_addr       = 0;
	m_num_instances_count_addr = 0;
}

uint32_t CommandProcessor::NumInstances() {
	if (m_num_instances_count_addr != 0) {
		const uint32_t raw_count = *reinterpret_cast<const uint32_t*>(m_num_instances_count_addr);
		const uint32_t draw_count =
		    ClampIndirectDrawCount(raw_count, m_num_instances_max_count);
		m_num_instances_count_addr = 0;
		if (draw_count != 0) {
			m_num_instances_addr = m_num_instances_args_addr +
			                       static_cast<uint64_t>(draw_count - 1) * m_num_instances_stride +
			                       offsetof(vk::DrawIndirectCommand, instanceCount);
		}
	}
	if (m_num_instances_addr != 0) {
		m_num_instances      = *reinterpret_cast<const uint32_t*>(m_num_instances_addr);
		m_num_instances_addr = 0;
	}
	return m_num_instances;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	if (op != 0x00 && Common::RuntimeToggles::Get("pred_off")) {
		m_predicate_skip = false;
		return;
	}
	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			m_renderer.GetOcclusionQueries().Publish();
			// One begin/end pair per DB; bit 63 marks each counter ready.
			constexpr uint64_t ready_bit = 1ull << 63u;
			const auto* results = reinterpret_cast<const volatile uint64_t*>(address);
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
		} break;
		case 0x03:
			// The wait selector applies only to Z-pass query readiness.
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			value = *reinterpret_cast<const volatile uint64_t*>(address);
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
	if (Common::RuntimeToggles::Enabled()) {
		// Diagnostic counts: which predication ops the title uses and how often they skip.
		static std::array<std::atomic<uint32_t>, 8> counts {};
		const auto n = counts[(op & 3u) * 2u + (m_predicate_skip ? 1u : 0u)].fetch_add(1) + 1u;
		if ((n & (n - 1u)) == 0u) {
			std::printf("Predication op %u skip=%d count %u (addr %p)\n", op,
			            m_predicate_skip ? 1 : 0, n, const_cast<const void*>(address));
		}
	}
}

// Submits the recorded work every N draws so the host GPU starts before a long buffer ends.
void CommandProcessor::CountDraw() {
	if (m_flush_draws == 0) {
		return;
	}
	if (m_draws == m_flush_draws) {
		GetScheduler().Flush();
		m_draws = 0;
	}
	m_draws++;
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Draws);
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullBackend);
		return;
	}
	CountDraw();
	args.index_type_and_size = m_index_type_and_size;
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawIndex(CurrentBuffer(), args);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", m_index_type_and_size);
	}
	return reinterpret_cast<const void*>(m_index_base_addr + first_index * index_size);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static void PatchIndirectDrawOffsets(CommandProcessor& cp, IndirectDrawRegisters registers,
                                     uint32_t vertex_offset, uint32_t instance_offset,
                                     uint32_t first_index, uint32_t draw_index) {
	const auto write = [&](uint32_t location, uint32_t value) {
		if (location == Pm4::SH_NOP) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
		                     g_hw_sh_indirect_func[location] == nullptr);
		g_hw_sh_indirect_func[location](cp, location, value);
	};
	write(registers.vertex_offset, vertex_offset);
	write(registers.instance_offset, instance_offset);
	write(registers.index_offset, first_index);
	write(registers.draw_index, draw_index);
}

// Writes the GS user-data slots the packet patches; false when the shaders cannot read the
// offsets from GPU records: a first-index or subdraw-index destination, or another stage's
// user data.
static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

static bool GpuDrawIndirectCountEnabled() {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_DRAW_INDIRECT_COUNT");
		return env != nullptr && env[0] == '1' && env[1] == '\0';
	}();
	return enabled;
}

// KYTY_READBACK_STATS: every 10 s, the indirect draws whose records or count the CPU read back
// and the time those readbacks took.
namespace {
struct IndirectReadbackStats {
	uint64_t packets = 0, records = 0, count_reads = 0, ns = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

	static IndirectReadbackStats* Get() {
		static const bool enabled = std::getenv("KYTY_READBACK_STATS") != nullptr;
		static IndirectReadbackStats stats;
		return enabled ? &stats : nullptr;
	}
	void Add(std::chrono::steady_clock::time_point start, uint64_t record_count, bool count) {
		const auto now = std::chrono::steady_clock::now();
		packets += record_count != 0 ? 1 : 0;
		records += record_count;
		count_reads += count ? 1 : 0;
		ns += std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count();
		if (now - last >= std::chrono::seconds(10)) {
			last = now;
			Log::WriteToConsoleAndLog(fmt::format(
			    "Indirect readback stats: {} packets, {} records, {} count reads, {:.0f} ms\n",
			    packets, records, count_reads, static_cast<double>(ns) / 1e6));
		}
	}
};
} // namespace

// A record no real draw produces, such as one a writer the emulator dropped left as garbage
// ("4 billion vertices"), would launch enough work to trip the GPU watchdog or a host launch
// limit. Such records are clamped: at most 2^24 vertices or indices, 2^26 of them over all
// instances, and a first vertex or index past 2^28 draws nothing.
static void SanitizeIndirectRecord(uint32_t& count, uint32_t& instances, uint32_t first,
                                   uint64_t addr) {
	constexpr uint32_t MaxCount = 1u << 24u;
	constexpr uint64_t MaxWork  = uint64_t {1} << 26u;
	constexpr uint32_t MaxFirst = 1u << 28u;
	const auto         original = std::tuple {count, instances, first};
	if (first >= MaxFirst) {
		count = 0;
	}
	count = std::min(count, MaxCount);
	if (count != 0 && uint64_t {count} * instances > MaxWork) {
		instances = static_cast<uint32_t>(MaxWork / count);
	}
	if (original != std::tuple {count, instances, first}) {
		static std::atomic_uint32_t warned {0};
		if (warned.fetch_add(1, std::memory_order_relaxed) < 8) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "GPU: clamped an implausible indirect draw record at 0x{:016x}: count={} "
			    "instances={} first={}\n",
			    addr, std::get<0>(original), std::get<1>(original), std::get<2>(original)));
		}
	}
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                          const volatile uint32_t* count_addr,
                                          uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                          uint32_t draw_initiator, bool indexed) {
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Draws);
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullBackend);
		return;
	}
	CountDraw();
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	// The guest records match Vulkan's indirect commands byte for byte.
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	auto&      executor  = m_renderer.GetRenderExecutor();
	const auto args_addr = m_draw_indirect_args_base_addr + data_offset;
	const auto record_size =
	    indexed ? sizeof(vk::DrawIndexedIndirectCommand) : sizeof(vk::DrawIndirectCommand);
	if (count_addr != nullptr && GpuDrawIndirectCountEnabled() &&
	    m_renderer.GetGraphics().draw_indirect_count_enabled) {
		if (max_count_or_count == 0) {
			if (PsviOracle::On()) PsviOracle::DrawCount(0, false, false);
			return;
		}
		const auto count_vaddr = reinterpret_cast<uint64_t>(count_addr);
		const auto& limits     = m_renderer.GetGraphics().GetPhysicalDeviceProperties().limits;
		const auto args_size = IndirectDrawRecordsSize(max_count_or_count, stride_in_bytes, record_size);
		DrawIndirectArgs records {args_addr, count_vaddr, max_count_or_count, stride_in_bytes};
		if (CanUseGpuIndirectDrawCount(count_vaddr, max_count_or_count,
		                               limits.maxDrawIndirectCount) &&
		    IndirectDrawOffsets(registers, records.offsets) &&
		    m_renderer.IsMapped(args_addr, args_size) &&
		    m_renderer.IsMapped(count_vaddr, sizeof(uint32_t))) {
			const bool issued =
			    !indexed
			        ? executor.DrawAuto(CurrentBuffer(), {.indirect = records})
			        : (m_index_buffer_size != 0 &&
			           executor.DrawIndex(CurrentBuffer(),
			                              {.index_count         = m_index_buffer_size,
			                               .index_addr          = IndexAddress(0),
			                               .index_type_and_size = m_index_type_and_size,
			                               .indirect            = records}));
			if (issued) {
				if (PsviOracle::On()) PsviOracle::DrawCount(max_count_or_count, true, false);
				m_num_instances_addr       = 0;
				m_num_instances_count_addr = count_vaddr;
				m_num_instances_args_addr  = args_addr;
				m_num_instances_max_count  = max_count_or_count;
				m_num_instances_stride     = stride_in_bytes;
				Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws,
				                           max_count_or_count);
				return;
			}
		}
	}

	m_num_instances_count_addr = 0;
	// A GPU-written count is brought back before the CPU reads it, like the records below. Bytes
	// the GPU did not write need no readback (and no GPU-thread round trip, which a CP without a
	// guest GPU, such as the test harness's, cannot make).
	auto&      buffer_cache  = m_renderer.GetBufferCache();
	const auto read_gpu_data = [&](uint64_t address, uint64_t size) {
		if (GuestRange {address, size}.Valid() && buffer_cache.IsRegionGpuModified(address, size)) {
			const ReadbackOrigin::Scope origin(ReadbackOrigin::Origin::Args);
			buffer_cache.ReadMemory(address, size);
		}
	};
	// rb_mirror: a GPU-written count may come from the readback mirror instead (its page can stay
	// read-protected, so the value is taken from the mirror read, not from guest memory).
	uint32_t mirrored_count = 0;
	bool     count_mirrored = false;
	if (count_addr != nullptr) {
		const auto start = std::chrono::steady_clock::now();
		const auto address = reinterpret_cast<uint64_t>(count_addr);
		if (GuestRange {address, sizeof(uint32_t)}.Valid() &&
		    buffer_cache.HasGpuDirtyBytes(address, sizeof(uint32_t))) {
			const ReadbackOrigin::Scope origin(ReadbackOrigin::Origin::Args);
			count_mirrored = buffer_cache.TryReadMirroredGpuWrites(address, &mirrored_count,
			                                                      sizeof(uint32_t));
		}
		if (!count_mirrored) {
			read_gpu_data(address, sizeof(uint32_t));
		}
		if (auto* stats = IndirectReadbackStats::Get()) {
			stats->Add(start, 0, true);
		}
	}
	const auto draw_count =
	    count_addr == nullptr
	        ? max_count_or_count
	        : ClampIndirectDrawCount(count_mirrored ? mirrored_count : uint32_t {*count_addr},
	                                 max_count_or_count);
	if (PsviOracle::On()) PsviOracle::DrawCount(draw_count, false, false);
	if (draw_count == 0) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count);

	// NUM_INSTANCES keeps the last draw's instance count.
	m_num_instances_addr = args_addr + static_cast<uint64_t>(draw_count - 1) * stride_in_bytes +
	                       offsetof(vk::DrawIndirectCommand, instanceCount);
	// The GPU reads the records if the shaders allow; the VS prolog removes Vulkan's bases
	// from the index VGPRs and copies them only to the user SGPRs the packet patches.
	DrawIndirectArgs records {args_addr, 0, draw_count, stride_in_bytes};
	if (IndirectDrawOffsets(registers, records.offsets)) {
		if (!indexed && executor.DrawAuto(CurrentBuffer(), {.indirect = records})) {
			return;
		}
		if (indexed && m_index_buffer_size != 0 &&
		    executor.DrawIndex(CurrentBuffer(), {.index_count         = m_index_buffer_size,
		                                         .index_addr          = IndexAddress(0),
		                                         .index_type_and_size = m_index_type_and_size,
		                                         .indirect            = records})) {
			return;
		}
	}

	// The records may have been written by the GPU: bring them back before the CPU reads them,
	// as DispatchIndirect does (ported from KytyPS5 PR #2302, de49ee9186).
	const auto readback_start = std::chrono::steady_clock::now();
	read_gpu_data(args_addr, IndirectDrawRecordsSize(draw_count, stride_in_bytes, record_size));
	if (auto* stats = IndirectReadbackStats::Get()) {
		stats->Add(readback_start, draw_count, false);
	}
	const uint32_t max_indices = m_index_buffer_size != 0 ? m_index_buffer_size : UINT32_MAX;
	if (PsviOracle::On()) PsviOracle::DrawCount(draw_count, false, true);
	for (uint32_t i = 0; i < draw_count; i++) {
		const auto addr = args_addr + static_cast<uint64_t>(i) * stride_in_bytes;
		if (!indexed) {
			auto args = *reinterpret_cast<const vk::DrawIndirectCommand*>(addr);
			SanitizeIndirectRecord(args.vertexCount, args.instanceCount, args.firstVertex, addr);
			PatchIndirectDrawOffsets(*this, registers, args.firstVertex, args.firstInstance, 0, i);
			executor.DrawAuto(CurrentBuffer(), {.vertex_count   = args.vertexCount,
			                                    .instance_count = args.instanceCount,
			                                    .first_vertex   = args.firstVertex,
			                                    .first_instance = args.firstInstance,
			                                    .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		auto args = *reinterpret_cast<const vk::DrawIndexedIndirectCommand*>(addr);
		SanitizeIndirectRecord(args.indexCount, args.instanceCount, args.firstIndex, addr);
		PatchIndirectDrawOffsets(*this, registers, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);
		// INDEX_BUFFER_SIZE counts indices from the start of the buffer, not from the first index.
		const uint32_t available = args.firstIndex < max_indices ? max_indices - args.firstIndex : 0u;
		executor.DrawIndex(CurrentBuffer(), {.index_count = std::min(args.indexCount, available),
		                                     .index_addr  = IndexAddress(args.firstIndex),
		                                     .instance_count      = args.instanceCount,
		                                     .index_type_and_size = m_index_type_and_size,
		                                     .base_vertex         = args.vertexOffset,
		                                     .first_instance      = args.firstInstance,
		                                     .offset_source = DrawOffsetSource::IndirectArgs});
	}
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Dispatches);
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullBackend);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchDirect(CurrentBuffer(), thread_group_x, thread_group_y,
	                                              thread_group_z, mode, IsAsyncComputeQueue());
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Pssr);
		return;
	}
	m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Dispatches);
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullBackend);
		return;
	}
	if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		vk::DispatchIndirectCommand args;
		LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
		DispatchDirect(args.x, args.y, args.z, mode);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchIndirect(CurrentBuffer(), args_addr, mode,
	                                                IsAsyncComputeQueue());
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	if (Common::NullBackend::Enabled()) {
		Common::NullBackend::Add(Common::NullBackend::Counter::Draws);
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullBackend);
		return;
	}
	CountDraw();
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	BufferFlush();

	m_renderer.GetVideoOut().WaitFlipDone(label);
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	NoteGuestSync();
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	// QueuedInterrupt: kNone, kOnly, kAfterWriteConfirm, kDataAfterWriteConfirm, kSendIntCtx.
	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	// kSendIntCtx has no label, and kOnly writes none on graphics queues.
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	if (Common::NullBackend::Enabled()) {
		// Written now, in packet order: the CP reaching the packet is the GPU finishing the work
		// before it. The interrupt is raised here too (no host tick will ever complete it).
		switch (data_sel) {
			case 0: break;
			case 1: {
				const auto value = static_cast<uint32_t>(data);
				NoteLabelWrite(address, value, sizeof(value));
				std::memcpy(address, &value, sizeof(value));
				Common::NullBackend::Add(Common::NullBackend::Counter::Labels);
				break;
			}
			case 3:
				data = Sync::ReadReferenceClock();
				Common::NullBackend::Add(Common::NullBackend::Counter::Timestamps);
				std::memcpy(address, &data, sizeof(data));
				break;
			case 2:
				NoteLabelWrite(address, data, sizeof(data));
				std::memcpy(address, &data, sizeof(data));
				Common::NullBackend::Add(Common::NullBackend::Counter::Labels);
				break;
			case 5: {
				const auto gds   = static_cast<uint32_t>(data);
				const auto first = gds & 0xffffu;
				const auto count = std::min<uint32_t>(gds >> 16u, NullGdsDwords - first);
				std::memcpy(address, NullGds() + first, uint64_t {count} * 4u);
				Common::NullBackend::Add(Common::NullBackend::Counter::GdsReads);
				break;
			}
			default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
		}
		if (interrupt) {
			m_renderer.TriggerInterrupt(m_interrupt_event_id, interrupt_context_id);
			Common::NullBackend::Add(Common::NullBackend::Counter::Interrupts);
		}
		return;
	}
	// A GL2 writeback makes GPU writes CPU-visible even without a signal.
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}

	// Dumped occlusion counters are written before any end-of-pipe signal reaches the guest.
	m_renderer.GetOcclusionQueries().Publish();

	// A label beside GPU-written bytes goes to the backing store, so they are not downloaded.
	// Other labels go through the guest mapping: its fault keeps a clean cached copy current and
	// downloads GPU-written bytes under the label before the store.
	const auto write_label = [this, address](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		uint64_t   noted   = 0;
		std::memcpy(&noted, value, size);
		NoteLabelWrite(address, noted, static_cast<uint32_t>(size));
		auto& buffers = m_renderer.GetBufferCache();
		if (!GuestRange {vaddr, size}.Valid() || !buffers.IsRegionGpuModified(vaddr, size) ||
		    buffers.HasGpuDirtyBytes(vaddr, size) ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			std::memcpy(address, value, size);
		}
	};
	// EndOfPipeData: kNone, kImmediate32b, kImmediate64b, kRefClk; 5 reads GDS.
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	// GuestGpu::Process's end-of-slice flush submits the work this interrupt waits on.
	if (interrupt) {
		GetScheduler().DeferPriorityOperation(
		    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
			    renderer.TriggerInterrupt(event_id, interrupt_context_id);
		    });
	}
}

void CommandProcessor::WriteBackImages() {
	if (Common::NullBackend::Enabled()) {
		return;
	}
	// GPU-written images are copied back without holding any signal: a held signal exposes the host
	// GPU's speed. Guest accesses to them wait for the copies.
	if (m_renderer.GetTextureCache().WriteBackImages()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	// Partial flushes and cache writebacks only order GPU work, which the renderer's resource
	// barriers already order.
	switch (event_type) {
		// CsPartialFlush, GsPartialFlush, PsPartialFlush.
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: NoteGuestSync(); break;
		// CbDbDataWritebackInvalidate, CbDataWritebackInvalidate, DbDataWritebackInvalidate,
		// DbMetadataWritebackInvalidate, CbMetadataWritebackInvalidate.
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			if (Common::NullBackend::Enabled()) {
				Common::NullBackend::Add(Common::NullBackend::Counter::OcclusionDumps);
			} else if (auto& queries = m_renderer.GetOcclusionQueries(); queries.Enabled()) {
				queries.Dump(event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			// Without host occlusion queries, publish an always-visible result. The PS5 layout
			// contains one interleaved begin/end pair per DB, and bit 63 marks a result ready.
			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			// Each begin/end pair differs by the step on every DB: games compare the sample count with
			// the area they expect to see, so a step of 1 (16 samples per query) reads as all but
			// hidden and GTA VI culls walls and characters in alternate frames. 2^20 per DB is more
			// than a 4K target holds. KYTY_SYNTHETIC_OCCLUSION_STEP=1 restores the old counts.
			static const uint64_t step = [] {
				const char* env = std::getenv("KYTY_SYNTHETIC_OCCLUSION_STEP");
				const auto  value = env != nullptr ? std::strtoull(env, nullptr, 10) : 0ull;
				return value != 0 ? value : (1ull << 20u);
			}();
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + step) & counter_mask;
			break;
		}
		default:
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}
	NoteGuestSync();
	if (PsviOracle::On()) PsviOracle::Flip(false);
	if (Psvi::On()) {
		Psvi::Flip();
	}
	if (Common::NullBackend::Enabled()) {
		// Shown at once: no vblank wait, nothing presented (videoOut.cpp).
		const auto request =
		    Sync::PrepareVideoOutFlip(CurrentBuffer(), handle, index, flip_mode, flip_arg);
		m_renderer.GetVideoOut().CompleteFlip(request);
		Common::NullBackend::Add(Common::NullBackend::Counter::Flips);
		return;
	}
	m_renderer.GetOcclusionQueries().Publish();
	if (auto* ray_tracing = m_renderer.GetRayTracing(); ray_tracing != nullptr) {
		ray_tracing->NoteFlip();
	}

	auto& command = CurrentBuffer();
	auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
	GetScheduler().DeferPriorityOperation(
	    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
	GetScheduler().Flush();
	if (PsviGold::Window()) PsviGold::Flip(handle, index);
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	if (PsviOracle::On()) PsviOracle::Flip(true);
	auto& command = CurrentBuffer();
	m_renderer.GetVideoOut().PrepareFlip(request_id, command);
	if (Common::NullBackend::Enabled()) {
		m_renderer.GetVideoOut().CompleteFlip(request_id);
		Common::NullBackend::Add(Common::NullBackend::Counter::Flips);
		return;
	}
	GetScheduler().DeferPriorityOperation(
	    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
	GetScheduler().Flush();
	if (PsviGold::Window()) PsviGold::CpuFlip();
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_state != nullptr;
}

} // namespace Libs::Graphics
