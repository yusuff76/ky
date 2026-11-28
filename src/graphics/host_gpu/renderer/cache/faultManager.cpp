#include "graphics/host_gpu/renderer/cache/faultManager.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <limits>

namespace Libs::Graphics {

namespace {

constexpr size_t MaxPageFaults    = 1024;
constexpr size_t PageFaultAreaSize = MaxPageFaults * sizeof(uint64_t);
// Pages device-address stores may write between two scans; more stay in the bitmap for the next.
constexpr size_t MaxPageWrites     = 16384;
constexpr size_t PageWriteAreaSize = MaxPageWrites * sizeof(uint64_t);

} // namespace

FaultManager::FaultManager(GraphicContext& graphics, CommandScheduler& scheduler,
                           BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_buffer_cache(buffer_cache),
      m_fault_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                     BufferCache::FAULT_BUFFER_BYTES),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                        MaxPendingFaults * PageFaultAreaSize),
      m_write_download_buffer(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                              MaxPendingFaults * PageWriteAreaSize) {
	SetVulkanObjectNameF(m_graphics.device, m_fault_buffer.Handle(), "Fault Buffer");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
	                                                &m_fault_process_desc_layout),
	    "create fault-buffer descriptor layout");

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts    = &m_fault_process_desc_layout;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                           &m_fault_process_pipeline_layout),
	    "create fault-buffer pipeline layout");

	m_fault_process_pipeline =
	    CreateComputePipeline(m_graphics.device, FAULT_BUFFER_PROCESS_SPV,
		                      m_fault_process_pipeline_layout, "create fault-buffer pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_fault_process_pipeline, "Fault Buffer Parser");
}

FaultManager::~FaultManager() {
	m_graphics.device.destroyPipeline(m_fault_process_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_fault_process_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_fault_process_desc_layout, nullptr);
}

void FaultManager::ProcessFaultBuffer() {
	if (const auto wait_tick = m_fault_areas[m_current_area]; wait_tick != 0) {
		m_scheduler.Wait(wait_tick);
		m_scheduler.PopPendingOperations();
	}

	const auto offset = m_current_area * PageFaultAreaSize;
	auto*      mapped = m_download_buffer.Mapped().data() + offset;
	std::memset(mapped, 0, PageFaultAreaSize);
	m_download_buffer.Flush(offset, PageFaultAreaSize);
	const auto write_offset = m_current_area * PageWriteAreaSize;
	auto*      write_mapped = m_write_download_buffer.Mapped().data() + write_offset;
	std::memset(write_mapped, 0, sizeof(uint64_t));
	m_write_download_buffer.Flush(write_offset, sizeof(uint64_t));

	vk::BufferMemoryBarrier2 pre_barrier {};
	pre_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	pre_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	pre_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.buffer        = m_fault_buffer.Handle();
	pre_barrier.offset        = 0;
	pre_barrier.size           = m_fault_buffer.Size();
	auto post_barrier         = pre_barrier;
	post_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	post_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;

	const vk::DescriptorBufferInfo infos[] {
	    {m_fault_buffer.Handle(), 0, BufferCache::FAULT_BITMAP_BYTES},
	    {m_download_buffer.Handle(), offset, PageFaultAreaSize},
	    {m_fault_buffer.Handle(), BufferCache::WRITE_BITMAP_OFFSET, BufferCache::WRITE_BITMAP_BYTES},
	    {m_write_download_buffer.Handle(), write_offset, PageWriteAreaSize},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	std::array<vk::WriteDescriptorSet, 2> write_scan {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
		write_scan[index]             = writes[index];
		write_scan[index].pBufferInfo = &infos[2 + index];
	}

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &pre_barrier;
	command.pipelineBarrier2(dependency);
	const GpuTiming::Region gpu_timing(command, GpuTiming::Category::FaultTracking);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_fault_process_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
	                             m_fault_process_pipeline_layout, 0, writes);
	// Four words per invocation; the bits past the last page are GPU-selected heap rows.
	const auto num_threads    =
	    (BufferCache::CACHING_NUMPAGES + ShaderRecompiler::IR::HeapRowBits) / 128;
	const auto num_workgroups = (num_threads + 63) / 64;
	command.dispatch(static_cast<uint32_t>(num_workgroups), 1, 1);
	// The write bitmap: pages that device-address stores wrote (BufferCache::WRITE_BITMAP_OFFSET).
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
	                             m_fault_process_pipeline_layout, 0, write_scan);
	command.dispatch(static_cast<uint32_t>((BufferCache::WRITE_BITMAP_BYTES / 16 + 63) / 64), 1, 1);
	// The host reads both page lists after the tick (the deferred operation below): only a
	// device-to-host dependency makes the parser's writes visible to host reads (Vulkan spec, host
	// access); waiting for the tick alone does not. After Jetsku/KytyPS5 3fd14ddb (Senaxx 1e7597c01).
	vk::BufferMemoryBarrier2 host_barrier {};
	host_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	host_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	host_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eHost;
	host_barrier.dstAccessMask = vk::AccessFlagBits2::eHostRead;
	host_barrier.buffer        = m_download_buffer.Handle();
	host_barrier.offset        = offset;
	host_barrier.size          = PageFaultAreaSize;
	auto write_host_barrier    = host_barrier;
	write_host_barrier.buffer  = m_write_download_buffer.Handle();
	write_host_barrier.offset  = write_offset;
	write_host_barrier.size    = PageWriteAreaSize;
	const std::array post_barriers {post_barrier, host_barrier, write_host_barrier};
	dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(post_barriers.size());
	dependency.pBufferMemoryBarriers    = post_barriers.data();
	command.pipelineBarrier2(dependency);

	const auto area = m_current_area;
	m_scheduler.DeferOperation([this, mapped, offset, write_mapped, write_offset, area] {
		m_write_download_buffer.Invalidate(write_offset, PageWriteAreaSize);
		{
			RangeSet    write_ranges;
			const auto* pages = std::bit_cast<const uint64_t*>(write_mapped);
			const auto  count = std::min<uint64_t>(pages[0], MaxPageWrites - 1);
			for (uint32_t index = 1; index <= count; ++index) {
				if ((pages[index] >> BufferCache::CACHING_PAGEBITS) >= BufferCache::CACHING_NUMPAGES)
					continue;
				write_ranges.Add(BufferCache::GuestAddress(pages[index]), BufferCache::CACHING_PAGESIZE);
			}
			write_ranges.ForEach([this](uint64_t start, uint64_t end) {
				m_buffer_cache.NoteGpuWrites(start, end - start);
			});
		}
		m_download_buffer.Invalidate(offset, PageFaultAreaSize);
		RangeSet    fault_ranges;
		const auto* faults = std::bit_cast<const uint64_t*>(mapped);
		// An overflowing scan keeps counting past the MaxPageFaults - 1 records the area holds.
		const auto count = std::min<uint64_t>(faults[0], MaxPageFaults - 1);
		for (uint32_t index = 1; index <= count; ++index) {
			const auto page = faults[index] >> BufferCache::CACHING_PAGEBITS;
			if (page >= BufferCache::CACHING_NUMPAGES) {
				m_heap_rows.Report(page - BufferCache::CACHING_NUMPAGES);
				continue;
			}
			const auto address = BufferCache::GuestAddress(faults[index]);
			fault_ranges.Add(address, BufferCache::CACHING_PAGESIZE);
			LOGF("Accessed non-GPU cached memory at 0x%016" PRIx64 "\n", address);
		}
		fault_ranges.ForEach([this](uint64_t start, uint64_t end) {
			EXIT_IF(end - start > std::numeric_limits<uint32_t>::max());
			(void)m_buffer_cache.FindBuffer(start, end - start);
		});
		m_fault_areas[area] = 0;
	});

	m_fault_areas[m_current_area++] = m_scheduler.CurrentTick();
	m_current_area %= MaxPendingFaults;
}

} // namespace Libs::Graphics
