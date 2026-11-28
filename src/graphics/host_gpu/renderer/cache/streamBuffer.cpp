#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include "graphics/host_gpu/renderer/bdaGuard.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "kernel/memory.h"

#include <array>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vk_mem_alloc.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
#include <unistd.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

} // namespace

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size,
               bool host_readable)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size  = size;
	buffer_info.usage = flags;
	// KYTY_COPY_QUEUE: readback copies read these buffers on the copy queue too, without queue
	// family ownership transfers (buffers have no compressed layout, so this costs nothing).
	const std::array<uint32_t, 2> families {graphics.queue_family, graphics.copy_queue_family};
	if (graphics.copy_queue != nullptr) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = static_cast<uint32_t>(families.size());
		buffer_info.pQueueFamilyIndices   = families.data();
	}

	const bool              with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const bool want_mapping = host_readable && usage == MemoryUsage::DeviceLocal;
	if (want_mapping) {
		allocation_info.flags |=
		    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		allocation_info.requiredFlags =
		    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	}

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	auto              result        = static_cast<vk::Result>(
	    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
	                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	if (result == vk::Result::eErrorOutOfDeviceMemory) {
		// These buffers are required for rendering. The reported budget is advisory;
		// let the driver attempt the allocation before treating it as a fatal failure.
		LOGF("Buffer allocation ran out of device memory with budget enforcement: size=%" PRIu64
		     ", memory_usage=%u; retrying without the budget limit\n",
		     size, static_cast<unsigned>(usage));
		graphics.LogMemoryBudget();
		allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	}
	if (result != vk::Result::eSuccess && want_mapping) {
		// No mappable device-local heap, or no budget left in it: ordinary VRAM keeps working.
		allocation_info.flags &=
		    ~(VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
		allocation_info.requiredFlags = 0;
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
		if (result == vk::Result::eErrorOutOfDeviceMemory) {
			allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
			result = static_cast<vk::Result>(
			    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
			                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
		}
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
		EXIT("Buffer allocation failed: %s, size=%" PRIu64 ", memory_usage=%u, flags=0x%x\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage),
		     static_cast<unsigned>(static_cast<VkBufferUsageFlags>(flags)));
	}

	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
		BdaGuard::OnCreate(m_device_address, size, cpu_address);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, uint64_t cpu_address,
               void* host_pointer, vk::BufferUsageFlags flags, uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal),
      m_cpu_address(cpu_address), m_size(size),
      m_host_pointer(reinterpret_cast<uint64_t>(host_pointer)) {
	EXIT_IF(!graphics.external_memory_host_enabled || size == 0);
	constexpr auto handle_type = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
	const auto     device      = graphics.device;

	vk::MemoryHostPointerPropertiesEXT host_properties {};
	if (device.getMemoryHostPointerPropertiesEXT(handle_type, host_pointer, &host_properties) !=
	    vk::Result::eSuccess) {
		return;
	}
	vk::ExternalMemoryBufferCreateInfo external_info {.handleTypes = handle_type};
	vk::BufferCreateInfo buffer_info {.pNext = &external_info, .size = size, .usage = flags};
	if (device.createBuffer(&buffer_info, nullptr, &m_buffer) != vk::Result::eSuccess) {
		m_buffer = nullptr;
		return;
	}
	const auto requirements = device.getBufferMemoryRequirements(m_buffer);
	const auto types        = requirements.memoryTypeBits & host_properties.memoryTypeBits;
	if (types == 0 || requirements.size > size) {
		device.destroyBuffer(m_buffer);
		m_buffer = nullptr;
		return;
	}
	vk::ImportMemoryHostPointerInfoEXT import_info {.handleType   = handle_type,
	                                                .pHostPointer = host_pointer};
	vk::MemoryAllocateFlagsInfo        allocate_flags {.pNext = &import_info,
	                                                   .flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
	vk::MemoryAllocateInfo             allocate_info {.pNext           = &allocate_flags,
	                                                  .allocationSize  = size,
	                                                  .memoryTypeIndex = static_cast<uint32_t>(
	                                                      std::countr_zero(types))};
	if (device.allocateMemory(&allocate_info, nullptr, &m_imported) != vk::Result::eSuccess) {
		m_imported = nullptr;
		device.destroyBuffer(m_buffer);
		m_buffer = nullptr;
		return;
	}
	if (device.bindBufferMemory(m_buffer, m_imported, 0) != vk::Result::eSuccess) {
		device.freeMemory(m_imported);
		m_imported = nullptr;
		device.destroyBuffer(m_buffer);
		m_buffer = nullptr;
		return;
	}
	if (flags & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = device.getBufferAddress(address_info);
	}
	// The host's own pages, coherent with the CPU. Not exposed through Mapped(): guest code owns
	// these bytes and the cache must not treat them as an upload or download staging area.
	m_coherent  = true;
	m_zero_copy = true;
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, uint64_t cpu_address,
               void* host_pointer, vk::DeviceMemory memory, uint64_t memory_offset,
               uint64_t memory_size, uint32_t memory_type,
               vk::ExternalMemoryHandleTypeFlagBits handle_type, vk::BufferUsageFlags flags,
               uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal),
      m_cpu_address(cpu_address), m_size(size),
      m_host_pointer(reinterpret_cast<uint64_t>(host_pointer)) {
	EXIT_IF(memory == nullptr || size == 0);
	const auto                         device = graphics.device;
	vk::ExternalMemoryBufferCreateInfo external_info {.handleTypes = handle_type};
	vk::BufferCreateInfo buffer_info {.pNext = &external_info, .size = size, .usage = flags};
	if (device.createBuffer(&buffer_info, nullptr, &m_buffer) != vk::Result::eSuccess) {
		m_buffer = nullptr;
		return;
	}
	const auto requirements = device.getBufferMemoryRequirements(m_buffer);
	if ((requirements.memoryTypeBits & (1u << memory_type)) == 0 ||
	    requirements.alignment == 0 || memory_offset % requirements.alignment != 0 ||
	    memory_offset > memory_size || requirements.size > memory_size - memory_offset ||
	    device.bindBufferMemory(m_buffer, memory, memory_offset) != vk::Result::eSuccess) {
		device.destroyBuffer(m_buffer);
		m_buffer = nullptr;
		return;
	}
	if (flags & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = device.getBufferAddress(address_info);
	}
	// Guest memory itself, HOST_COHERENT and CPU-cached; see the host-pointer constructor.
	m_coherent  = true;
	m_zero_copy = true;
}

Buffer::~Buffer() {
	if (m_zero_copy) {
		m_graphics->device.destroyBuffer(m_buffer);
		if (m_imported != nullptr) {
			m_graphics->device.freeMemory(m_imported);
		}
		return;
	}
	if (m_buffer != nullptr) {
		// KYTY_BDA_GUARD=2 keeps the buffer until the GPU completed the work recorded so far.
		if (m_device_address != 0 &&
		    BdaGuard::OnDestroy(m_device_address, m_graphics->allocator,
		                        static_cast<VkBuffer>(m_buffer), m_allocation)) {
			return;
		}
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
	}
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result = vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::ReadMapped(uint64_t offset, uint64_t size, void* destination) const {
	EXIT_IF(!IsHostReadable() || offset > Size() || size > Size() - offset ||
	        (size != 0 && destination == nullptr));
	if (size == 0) {
		return;
	}
	if (!IsCoherent()) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
	std::memcpy(destination, m_mapped.data() + offset, static_cast<size_t>(size));
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	const GpuTiming::Region gpu_timing(native, GpuTiming::Category::Upload);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.Handle();
	const GpuTiming::Region gpu_timing(native, GpuTiming::Category::Clear);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

GuestBackingImports::~GuestBackingImports() {
	for (const auto memory: m_memory) {
		if (memory != nullptr) {
			m_graphics->device.freeMemory(memory);
		}
	}
}

bool GuestBackingImports::Available() {
	if (m_available < 0) {
		m_available = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
		if (m_graphics->external_memory_fd_enabled && LibKernel::Memory::VulkanBackingActive()) {
			m_available = 1;
		}
#endif
	}
	return m_available == 1;
}

std::optional<GuestBackingImports::Range> GuestBackingImports::Find(uint64_t alias, uint64_t size) {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
	LibKernel::Memory::VulkanBackingChunk chunk;
	if (!Available() || !LibKernel::Memory::FindVulkanBackingChunk(alias, size, &chunk)) {
		return std::nullopt;
	}
	const auto handle_type = static_cast<vk::ExternalMemoryHandleTypeFlagBits>(chunk.handle_type);
	if (handle_type == vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT &&
	    !m_graphics->external_memory_dma_buf_enabled) {
		m_available = 0;
		return std::nullopt;
	}
	if (m_memory.empty()) {
		// The backing's device must be this one: memory types and UUIDs only match there.
		vk::PhysicalDeviceIDProperties id {};
		vk::PhysicalDeviceProperties2  properties {.pNext = &id};
		m_graphics->physical_device.getProperties2(&properties);
		if (std::memcmp(id.deviceUUID.data(), chunk.device_uuid, sizeof(chunk.device_uuid)) != 0) {
			std::printf("Zero-copy: the guest backing lives on another GPU; host pointers only\n");
			std::fflush(stdout);
			m_available = 0;
			return std::nullopt;
		}
	}
	if (chunk.index >= m_memory.size()) {
		m_memory.resize(chunk.index + 1u, nullptr);
		m_types.resize(chunk.index + 1u, 0);
		m_failed.resize(chunk.index + 1u, 0);
	}
	if (m_memory[chunk.index] == nullptr && m_failed[chunk.index] == 0) {
		const auto device = m_graphics->device;
		const int  fd     = LibKernel::Memory::DupVulkanBackingChunk(chunk.index);
		vk::MemoryFdPropertiesKHR fd_properties {};
		uint32_t                  type = UINT32_MAX;
		if (fd >= 0 &&
		    device.getMemoryFdPropertiesKHR(handle_type, fd, &fd_properties) == vk::Result::eSuccess &&
		    fd_properties.memoryTypeBits != 0) {
			type = (fd_properties.memoryTypeBits & (1u << chunk.memory_type_index)) != 0
			           ? chunk.memory_type_index
			           : static_cast<uint32_t>(std::countr_zero(fd_properties.memoryTypeBits));
		} else if (fd >= 0 && handle_type == vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd) {
			type = chunk.memory_type_index; // no properties query for opaque fds
		}
		vk::DeviceMemory memory = nullptr;
		if (type != UINT32_MAX) {
			vk::ImportMemoryFdInfoKHR   import_info {.handleType = handle_type, .fd = fd};
			vk::MemoryAllocateFlagsInfo allocate_flags {
			    .pNext = &import_info, .flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
			vk::MemoryAllocateInfo allocate_info {
			    .pNext = &allocate_flags, .allocationSize = chunk.size, .memoryTypeIndex = type};
			if (device.allocateMemory(&allocate_info, nullptr, &memory) != vk::Result::eSuccess) {
				memory = nullptr;
			}
		}
		if (memory == nullptr) {
			// A successful import owns the descriptor; a failed one leaves it to us.
			if (fd >= 0) {
				close(fd);
			}
			m_failed[chunk.index] = 1;
			std::printf("Zero-copy: importing guest backing chunk %u failed; it stays in VRAM\n",
			            chunk.index);
		} else {
			m_memory[chunk.index] = memory;
			m_types[chunk.index]  = type;
			std::printf("Zero-copy: imported guest backing chunk %u (%" PRIu64 " MiB, type %u)\n",
			            chunk.index, chunk.size >> 20u, type);
		}
		std::fflush(stdout);
	}
	if (m_memory[chunk.index] == nullptr) {
		return std::nullopt;
	}
	return Range {m_memory[chunk.index], chunk.offset, chunk.size, m_types[chunk.index],
	              handle_type};
#else
	(void)alias;
	(void)size;
	return std::nullopt;
#endif
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap_start += Size();
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

} // namespace Libs::Graphics
