#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <cstdlib>
#include <map>
#include <mutex>
#include <span>
#include <tuple>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::DriverId                       driver_id                             = vk::DriverId::eAmdProprietary;
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	bool                               memory_budget_ext_enabled             = false;
	// VK_EXT_external_memory_host: guest direct memory can back buffers without a copy.
	bool                               external_memory_host_enabled          = false;
	// VK_KHR_external_memory_fd (+ VK_EXT_external_memory_dma_buf): the guest backing's Vulkan
	// chunks (KYTY_VK_GUEST_BACKING=1, Linux) can be imported. Enabled only with that backing.
	bool                               external_memory_fd_enabled            = false;
	bool                               external_memory_dma_buf_enabled       = false;
	bool                               compute_subgroup_size_control_enabled = false;
	// Fragment shaders can run at the guest wave size (VK_EXT_subgroup_size_control).
	bool                               fragment_subgroup_size_control_enabled = false;
	// VK_KHR_maintenance5: a pipeline stage can take its SPIR-V inline instead of a module.
	bool                               maintenance5_enabled                   = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	bool                               unified_image_layouts_enabled         = false;
	// KYTY_PIPELINE_STATS: pipelines are created with their driver statistics (pipelineStats.h).
	bool                               pipeline_statistics_enabled           = false;
	// VK_EXT_pipeline_creation_feedback: driver compile feedback for KYTY_PIPELINE_CREATE_STATS.
	bool                               pipeline_creation_feedback_enabled    = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	// VK_KHR_pipeline_binary with maintenance5 (PipelineBinaryStore).
	bool                               pipeline_binary_enabled               = false;
	// The driver's internal pipeline cache is off (VkDevicePipelineBinaryInternalCacheControlKHR).
	bool                               pipeline_binary_internal_cache_disabled = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               ray_query_enabled                     = false;
	// KYTY_GPU_BREADCRUMBS diagnostics: VK_AMD_buffer_marker, VK_EXT_device_fault.
	bool                               buffer_marker_enabled                 = false;
	bool                               device_fault_enabled                  = false;
	bool                               compute_derivative_quads_enabled      = false;
	bool                               compute_derivative_linear_enabled     = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               draw_indirect_count_enabled           = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	// vkResetQueryPool from the host (occlusion queries, KYTY_GPU_TIMING).
	bool                               host_query_reset_enabled              = false;
	bool                               supports_block_texel_view              = false;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	// Full VkPhysicalDeviceSubgroupSizeControlProperties::requiredSubgroupSizeStages mask. Read by
	// KYTY_SUBGROUP_STAGE_SIZE; the two existing per-stage booleans keep their earlier semantics.
	vk::ShaderStageFlags               required_subgroup_size_stages         = {};
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	// ImageHeapCapacity(*this) fills it in from the device limits on first use.
	mutable uint32_t                   image_heap_capacity                   = 0;
	mutable Common::Mutex              queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;
	// KYTY_COPY_QUEUE (default 1; 0 = off): a queue of a compute/transfer family without graphics, for synchronous
	// buffer readbacks that do not have to wait behind graphics work (null when the device has no
	// such family; buffers are then exclusive to queue_family). With it, buffers are created
	// VK_SHARING_MODE_CONCURRENT over both families. Only the GPU thread submits to it.
	uint32_t                           copy_queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          copy_queue        = nullptr;

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		// KYTY_COMPUTE_WAVE64_HALVES=1 (diagnostic): run wave64 compute programs as two 32-lane
		// halves on a required 32-lane subgroup, as on NVIDIA, also where native wave64 exists.
		if (ComputeWave64HalvesForced() && compute_subgroup_size_control_enabled &&
		    min_subgroup_size <= 32u && max_subgroup_size >= 32u) {
			return false;
		}
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] static bool ComputeWave64HalvesForced() noexcept {
		static const bool forced = [] {
			const char* value = std::getenv("KYTY_COMPUTE_WAVE64_HALVES");
			return value != nullptr && value[0] == '1';
		}();
		return forced;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	void               LogMemoryBudget() const;
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image);
	void                   DeleteImage(VulkanImage& image);

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	    m_image_format_properties;
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
};

struct VulkanImage {
	VulkanImage() = default;
	KYTY_CLASS_NO_COPY(VulkanImage);

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      samples     = 1;
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                allocation = nullptr;
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
