#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"

#include "common/assert.h"
#include "common/cpuReplay.h"
#include "common/debugCounters.h"
#include "common/perfSummary.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/unifiedLayouts.h"
#include "graphics/host_gpu/renderer/recorder.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <optional>
#include <type_traits>

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_command(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }) {
	GpuTiming::Initialize(graphics);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
	if (m_detached_pool != nullptr) {
		m_graphics.device.destroyFence(m_detached_fence, nullptr);
		m_graphics.device.destroySemaphore(m_detached_timeline, nullptr);
		m_graphics.device.destroyCommandPool(m_detached_pool, nullptr);
	}
	if (m_copy_pool != nullptr) {
		m_graphics.device.destroyFence(m_copy_fence, nullptr);
		m_graphics.device.destroyCommandPool(m_copy_pool, nullptr);
	}
}

// Detached submissions follow KytyPS5 PR #1254 by NeySlim ("gpu: read back submitted buffer
// data without a flush").
vk::CommandBuffer CommandScheduler::BeginDetached() {
	CheckActive();
	auto& device = m_graphics.device;
	if (m_detached_pool == nullptr) {
		vk::CommandPoolCreateInfo create {};
		create.queueFamilyIndex = m_graphics.queue_family;
		create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
		                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
		RequireVulkanSuccess(device.createCommandPool(&create, nullptr, &m_detached_pool),
		                     "create detached command pool");
		vk::CommandBufferAllocateInfo allocate {};
		allocate.commandPool        = m_detached_pool;
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		RequireVulkanSuccess(device.allocateCommandBuffers(&allocate, &m_detached_command),
		                     "allocate detached command buffer");
		const vk::FenceCreateInfo fence {};
		RequireVulkanSuccess(device.createFence(&fence, nullptr, &m_detached_fence),
		                     "create detached fence");
		vk::SemaphoreTypeCreateInfo type_info {};
		type_info.semaphoreType = vk::SemaphoreType::eTimeline;
		type_info.initialValue  = 0;
		vk::SemaphoreCreateInfo semaphore {};
		semaphore.pNext = &type_info;
		RequireVulkanSuccess(device.createSemaphore(&semaphore, nullptr, &m_detached_timeline),
		                     "create detached timeline semaphore");
	}
	// With the command recorder, earlier ticks may still wait on its thread for their submission:
	// the copy must follow them on the queue.
	if (Recorder::Enabled() && m_master.SubmittedTick() < m_copy_wait_tick) {
		Recorder::SyncAll();
	}
	vk::CommandBufferBeginInfo begin {};
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	RequireVulkanSuccess(m_detached_command.begin(&begin), "begin detached command buffer");
	if (GpuTiming::Enabled()) {
		GpuTiming::BeginBuffer(m_detached_command, GpuTiming::BufferKind::Detached);
	}
	return m_detached_command;
}

void CommandScheduler::EndDetached() {
	if (GpuTiming::Enabled()) {
		GpuTiming::EndBuffer(m_detached_command);
	}
	// Commands the recorder queued for this buffer reach it before it ends.
	if (Recorder::IsDeferred(static_cast<VkCommandBuffer>(m_detached_command))) {
		Recorder::Sync(m_detached_command);
	}
	RequireVulkanSuccess(m_detached_command.end(), "end detached command buffer");
	vk::Result result;
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbSubmitUs);
		Common::LockGuard lock(m_graphics.queue_mutex);
		vk::SubmitInfo    submit_info {};
		const bool        null_gpu = Common::NullGpu::Enabled();
		submit_info.commandBufferCount = null_gpu ? 0 : 1;
		submit_info.pCommandBuffers    = null_gpu ? nullptr : &m_detached_command;
		result = m_graphics.queue.submit(1, &submit_info, m_detached_fence);
	}
	RequireVulkanSuccess(result, "submit detached command buffer");
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::RbSubmits);
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbWaitUs);
		const Common::CpuPhases::Scope    phase(Common::CpuPhases::Phase::Wait);
		// The signal of a queue-submission fence also covers every batch submitted earlier on
		// this queue.
		RequireVulkanSuccess(
		    m_graphics.device.waitForFences(1, &m_detached_fence, VK_TRUE, UINT64_MAX),
		    "wait for detached fence");
	}
	RequireVulkanSuccess(m_graphics.device.resetFences(1, &m_detached_fence),
	                     "reset detached fence");
	RequireVulkanSuccess(m_detached_command.reset({}), "reset detached command buffer");
}

bool CommandScheduler::CanSubmitDetachedWithCurrent() const {
	// The recorder ends and submits recorded buffers on its own thread, in its own order. A
	// buffer it does not record (paused, KYTY_TOGGLE_FILE) is submitted here, so it can carry one.
	return !m_command.IsInvalid() &&
	       !(Recorder::Enabled() && Recorder::IsDeferred(static_cast<VkCommandBuffer>(m_command.m_buffer)));
}

void CommandScheduler::EndDetachedWithCurrent() {
	if (GpuTiming::Enabled()) {
		GpuTiming::EndBuffer(m_detached_command);
	}
	RequireVulkanSuccess(m_detached_command.end(), "end detached command buffer");
	const DetachedPrefix prefix {m_detached_command, m_detached_timeline, ++m_detached_value};
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbSubmitUs);
		(void)SubmitWith({}, &prefix);
		BeginNext();
	}
	Common::PerfSummary::Add(Common::PerfSummary::Counter::RbSubmits);
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbWaitUs);
		const Common::CpuPhases::Scope    phase(Common::CpuPhases::Phase::Wait);
		// The detached batch comes first in the submission: its signal does not wait for the
		// open command buffer behind it, but it does follow every batch submitted earlier.
		vk::SemaphoreWaitInfo wait_info {};
		wait_info.semaphoreCount = 1;
		wait_info.pSemaphores    = &m_detached_timeline;
		wait_info.pValues        = &prefix.value;
		const auto result        = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
		if (result == vk::Result::eErrorDeviceLost) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, "detached readback wait");
		}
		RequireVulkanSuccess(result, "wait for detached timeline semaphore");
	}
	RequireVulkanSuccess(m_detached_command.reset({}), "reset detached command buffer");
}

bool CommandScheduler::HasCopyQueue() const noexcept {
	return m_graphics.copy_queue != nullptr;
}

vk::CommandBuffer CommandScheduler::BeginCopyQueue() {
	CheckActive();
	auto& device = m_graphics.device;
	if (m_copy_pool == nullptr) {
		vk::CommandPoolCreateInfo create {};
		create.queueFamilyIndex = m_graphics.copy_queue_family;
		create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
		                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
		RequireVulkanSuccess(device.createCommandPool(&create, nullptr, &m_copy_pool),
		                     "create copy-queue command pool");
		vk::CommandBufferAllocateInfo allocate {};
		allocate.commandPool        = m_copy_pool;
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		RequireVulkanSuccess(device.allocateCommandBuffers(&allocate, &m_copy_command),
		                     "allocate copy-queue command buffer");
		const vk::FenceCreateInfo fence {};
		RequireVulkanSuccess(device.createFence(&fence, nullptr, &m_copy_fence),
		                     "create copy-queue fence");
	}
	// With the command recorder, earlier ticks may still wait on its thread for their submission:
	// their timeline signals must be submitted before the copy waits on them.
	if (Recorder::Enabled() && m_master.SubmittedTick() < m_copy_wait_tick) {
		Recorder::SyncAll();
	}
	vk::CommandBufferBeginInfo begin {};
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	RequireVulkanSuccess(m_copy_command.begin(&begin), "begin copy-queue command buffer");
	if (GpuTiming::Enabled()) {
		GpuTiming::BeginBuffer(m_copy_command, GpuTiming::BufferKind::CopyQueue);
	}
	return m_copy_command;
}

void CommandScheduler::EndCopyQueue() {
	if (GpuTiming::Enabled()) {
		GpuTiming::EndBuffer(m_copy_command);
	}
	if (Recorder::IsDeferred(static_cast<VkCommandBuffer>(m_copy_command))) {
		Recorder::Sync(m_copy_command);
	}
	RequireVulkanSuccess(m_copy_command.end(), "end copy-queue command buffer");
	// Every tick handed out before the open one: the same work a detached copy on the universal
	// queue would follow, as a GPU-side wait on the master timeline (free when it has finished).
	const uint64_t                wait_value = m_copy_wait_tick;
	const vk::Semaphore           wait_semaphore = m_master.Handle();
	const vk::PipelineStageFlags  wait_stage     = vk::PipelineStageFlagBits::eTransfer;
	vk::TimelineSemaphoreSubmitInfo timeline_info {};
	timeline_info.waitSemaphoreValueCount = 1;
	timeline_info.pWaitSemaphoreValues    = &wait_value;
	vk::SubmitInfo submit_info {};
	submit_info.pNext              = &timeline_info;
	submit_info.waitSemaphoreCount = 1;
	submit_info.pWaitSemaphores    = &wait_semaphore;
	submit_info.pWaitDstStageMask  = &wait_stage;
	const bool null_gpu            = Common::NullGpu::Enabled();
	submit_info.commandBufferCount = null_gpu ? 0 : 1;
	submit_info.pCommandBuffers    = null_gpu ? nullptr : &m_copy_command;
	vk::Result result;
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbSubmitUs);
		result = m_graphics.copy_queue.submit(1, &submit_info, m_copy_fence);
	}
	if (result == vk::Result::eErrorDeviceLost) {
		GpuBreadcrumbs::ReportDeviceLost(m_graphics, "copy-queue submit");
	}
	RequireVulkanSuccess(result, "submit copy-queue command buffer");
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::RbSubmits);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::RbCqSubmits);
	{
		Common::PerfSummary::ScopedMicros timer(Common::PerfSummary::Counter::RbWaitUs);
		Common::PerfSummary::ScopedMicros path_timer(Common::PerfSummary::Counter::RbCqFenceUs);
		const Common::CpuPhases::Scope    phase(Common::CpuPhases::Phase::Wait);
		result = m_graphics.device.waitForFences(1, &m_copy_fence, VK_TRUE, UINT64_MAX);
		if (result == vk::Result::eErrorDeviceLost) {
			GpuBreadcrumbs::ReportDeviceLost(m_graphics, "copy-queue wait");
		}
		RequireVulkanSuccess(result, "wait for copy-queue fence");
	}
	RequireVulkanSuccess(m_graphics.device.resetFences(1, &m_copy_fence), "reset copy-queue fence");
	RequireVulkanSuccess(m_copy_command.reset({}), "reset copy-queue command buffer");
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		SealReleasesLocked();
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        !m_unsealed_releases.empty() || m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	KYTY_PROFILER_BLOCK("CommandScheduler::Flush");
	Submit(submit);
	BeginNext();
}

void CommandScheduler::Finish() {
	CheckActive();
	{
		std::lock_guard lock(m_operation_mutex);
		SealReleasesLocked();
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	KYTY_PROFILER_BLOCK("CommandScheduler::Wait");
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick);
		BeginNext();
	} else {
		m_master.Wait(tick);
	}
}

void CommandScheduler::PopPendingOperations() {
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty() || !IsFree(m_pending_operations.front().tick)) {
				return;
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::StartOperation() {
	UnifiedLayouts::Refresh();
	{
		std::lock_guard lock(m_operation_mutex);
		SealReleasesLocked();
	}
	PopPendingOperations();
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferRelease(Common::UniqueFunction<void>&& operation) {
	CheckActive();
	EXIT_IF(!operation);
	{
		std::lock_guard lock(m_operation_mutex);
		if (m_operation_state == OperationState::Open) {
			m_unsealed_releases.push_back(std::move(operation));
			return;
		}
	}
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::SealReleasesLocked() {
	const auto last_recorded_tick = m_command.IsInvalid() ? CurrentTick() - 1 : CurrentTick();
	for (auto& release: m_unsealed_releases) {
		m_pending_operations.push({std::move(release), last_recorded_tick});
	}
	m_unsealed_releases.clear();
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto& queue = priority ? m_priority_operations : m_pending_operations;
		queue.push({std::move(operation), CurrentTick()});
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPriorityOperationsSince(uint64_t tick) {
	std::lock_guard lock(m_operation_mutex);
	// Operations are queued in tick order, so the newest one is at the back.
	return (!m_priority_operations.empty() && m_priority_operations.back().tick >= tick) ||
	       (m_priority_active_tick != 0 && m_priority_active_tick >= tick);
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		m_master.Wait(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_buffer = m_command_pool.Commit();
	m_command.Begin();
	if (GpuTiming::Enabled()) {
		GpuTiming::BeginBuffer(m_command.m_buffer, GpuTiming::BufferKind::Main);
	}
	m_dynamic_state.Invalidate();
	return m_command;
}

void CommandScheduler::Split(Common::UniqueFunction<void, vk::CommandBuffer>&& tail) {
	EXIT_IF(m_command.IsInvalid());
	m_command.OrderDispatches();
	m_command.m_barriers.Reset();
	m_segments.push_back({m_command.m_buffer, std::move(tail)});
	m_command.m_rendering = false;
	m_command.m_buffer    = nullptr;
	BeginCommand();
}

namespace {

// What a deferred submission needs on the recorder thread (copied into its record).
struct DeferredSubmit {
	SubmitInfo       submit;
	vk::Queue        queue;
	Common::Mutex*   queue_mutex;
	MasterSemaphore* master;
	uint64_t         tick;
};
static_assert(std::is_trivially_copyable_v<DeferredSubmit>);

vk::Result QueueSubmit(vk::Queue queue, const SubmitInfo& submit, const vk::CommandBuffer* buffers,
                       uint32_t count, const vk::CommandBuffer* prefix_buffer = nullptr,
                       vk::Semaphore prefix_semaphore = nullptr, uint64_t prefix_value = 0) {
	vk::TimelineSemaphoreSubmitInfo timeline_info {};
	timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
	timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
	timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
	timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

	vk::SubmitInfo submit_info {};
	submit_info.pNext                = &timeline_info;
	submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
	submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
	submit_info.pWaitDstStageMask    = submit.wait_stages.data();
	submit_info.commandBufferCount   = count;
	submit_info.pCommandBuffers      = buffers;
	submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
	submit_info.pSignalSemaphores    = submit.signal_semaphores.data();
	// CPU-only replay: the batches keep their waits and signals, the recorded buffers stay unrun.
	const bool null_gpu = Common::NullGpu::Enabled();
	if (null_gpu) {
		submit_info.commandBufferCount = 0;
		submit_info.pCommandBuffers    = nullptr;
	}

	if (prefix_buffer == nullptr) {
		return queue.submit(1, &submit_info, nullptr);
	}
	// Two batches in one submission: batches start in order, and the prefix's signal covers it
	// and every batch submitted before it (not the batch behind it).
	vk::TimelineSemaphoreSubmitInfo prefix_timeline {};
	prefix_timeline.signalSemaphoreValueCount = 1;
	prefix_timeline.pSignalSemaphoreValues    = &prefix_value;
	std::array<vk::SubmitInfo, 2> batches {};
	batches[0].pNext                = &prefix_timeline;
	batches[0].commandBufferCount   = null_gpu ? 0 : 1;
	batches[0].pCommandBuffers      = null_gpu ? nullptr : prefix_buffer;
	batches[0].signalSemaphoreCount = 1;
	batches[0].pSignalSemaphores    = &prefix_semaphore;
	batches[1]                      = submit_info;
	return queue.submit(static_cast<uint32_t>(batches.size()), batches.data(), nullptr);
}

// Runs on the command recorder's thread once it ended the buffers.
void RunDeferredSubmit(const void* data, const VkCommandBuffer* buffers, uint32_t count) {
	const auto& deferred = *static_cast<const DeferredSubmit*>(data);
	static_assert(sizeof(vk::CommandBuffer) == sizeof(VkCommandBuffer));
	vk::Result result;
	{
		Common::LockGuard lock(*deferred.queue_mutex);
		result = QueueSubmit(deferred.queue, deferred.submit,
		                     reinterpret_cast<const vk::CommandBuffer*>(buffers), count);
		deferred.master->MarkSubmitted(deferred.tick);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(),
		     deferred.tick);
	}
}

} // namespace

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	return SubmitWith(submit, nullptr);
}

uint64_t CommandScheduler::SubmitWith(SubmitInfo submit, const DetachedPrefix* prefix) {
	EXIT_IF(m_command.IsInvalid());
	const Common::CpuPhases::Scope phase(Common::CpuPhases::Phase::Submit);
	if (m_submit_hook != nullptr) {
		m_submit_hook(m_submit_hook_data);
	}

	m_command.EndRendering();
	// Upstream's dispatch ordering records its own barriers; the in-place readback barrier must be
	// added after it and before the pending barrier batch is reset below.
	m_command.OrderDispatches();
	const auto host_barrier = [this](vk::CommandBuffer buffer) {
		if (!m_inplace_readback) {
			return;
		}
		const vk::MemoryBarrier to_host {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
		buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eHost, {}, 1, &to_host, 0, nullptr,
		                       0, nullptr);
	};
	std::vector<vk::CommandBuffer> buffers;
	buffers.reserve(m_segments.size() + 1);
	for (const auto& segment: m_segments) {
		segment.tail(segment.buffer);
		if (GpuTiming::Enabled()) {
			GpuTiming::EndBuffer(segment.buffer);
		}
		buffers.push_back(segment.buffer);
	}
	m_segments.clear();
	// One host-read barrier per submission is enough: it covers every segment's writes once
	// they are ordered above, instead of one barrier per (often empty) segment.
	host_barrier(m_command.m_buffer);
	if (GpuTiming::Enabled()) {
		GpuTiming::EndBuffer(m_command.m_buffer);
	}
	buffers.push_back(m_command.m_buffer);
	m_command.m_barriers.Reset();
	auto& graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	// Buffers the GPU thread recorded through the command recorder are ended and submitted on the
	// recorder's thread, after the commands queued into them. Ticks are still handed out here, in
	// the order of the submissions, which the recorder keeps.
	const bool deferred =
	    Recorder::Enabled() && std::all_of(buffers.begin(), buffers.end(), [](vk::CommandBuffer b) {
		    return Recorder::IsDeferred(static_cast<VkCommandBuffer>(b));
	    });
	if (deferred) {
		EXIT_IF(prefix != nullptr);
		DeferredSubmit run {};
		run.submit      = submit;
		run.queue       = graphics.queue;
		run.queue_mutex = &graphics.queue_mutex;
		run.master      = &m_master;
		run.tick        = m_master.NextTick();
		run.submit.AddSignal(m_master.Handle(), run.tick);
		static_assert(sizeof(vk::CommandBuffer) == sizeof(VkCommandBuffer));
		Recorder::EndAndRun(reinterpret_cast<const VkCommandBuffer*>(buffers.data()),
		                    static_cast<uint32_t>(buffers.size()), &RunDeferredSubmit, &run,
		                    sizeof(run));
		m_command.m_buffer = nullptr;
		return run.tick;
	}

	// Submissions still queued on the recorder thread signal earlier ticks: they go first.
	// So do the commands queued for buffers of this batch, and the recorder must not use the
	// command pool while this thread ends them.
	if (m_master.SubmittedTick() + 1 < m_master.CurrentTick() ||
	    std::any_of(buffers.begin(), buffers.end(), [](vk::CommandBuffer b) {
		    return Recorder::IsDeferred(static_cast<VkCommandBuffer>(b));
	    })) {
		Recorder::SyncAll();
	}
	for (const auto buffer: buffers) {
		EXIT_IF(buffer.end() != vk::Result::eSuccess);
	}

	vk::Result result;
	uint64_t   tick;
	{
		Common::LockGuard lock(graphics.queue_mutex);
		tick = m_master.NextTick();
		submit.AddSignal(m_master.Handle(), tick);
		result = prefix == nullptr
		             ? QueueSubmit(graphics.queue, submit, buffers.data(),
		                           static_cast<uint32_t>(buffers.size()))
		             : QueueSubmit(graphics.queue, submit, buffers.data(),
		                           static_cast<uint32_t>(buffers.size()), &prefix->buffer,
		                           prefix->semaphore, prefix->value);
		m_master.MarkSubmitted(tick);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	if (result != vk::Result::eSuccess) {
		if (result == vk::Result::eErrorDeviceLost) {
			GpuBreadcrumbs::ReportDeviceLost(graphics, "vkQueueSubmit");
		}
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}

	m_command.m_buffer = nullptr;
	return tick;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
