#include "common/shaderCompileStatus.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/createStats.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineBinaryStore.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStats.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/subgroupSize.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <set>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

// Owns a creation-feedback chain for as long as the create call runs. Constructed only when the
// reporter is on and the device enabled VK_EXT_pipeline_creation_feedback; an empty optional
// leaves the create info's pNext chain exactly as upstream builds it.
struct CreationFeedback {
	vk::PipelineCreationFeedback                        total {};
	std::array<vk::PipelineCreationFeedback, 8>         stages {};
	vk::PipelineCreationFeedbackCreateInfo              info {};

	explicit CreationFeedback(uint32_t stage_count) {
		info.pPipelineCreationFeedback          = &total;
		info.pipelineStageCreationFeedbackCount = stage_count;
		info.pPipelineStageCreationFeedbacks    = stages.data();
	}
};

} // namespace

bool RetainModuleSpirv() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_FAILED_SPIRV_DUMP");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

void RetainModuleSpirv(ShaderModule& module, const std::vector<uint32_t>& spirv) {
	module.spirv_words = spirv.size();
	if (RetainModuleSpirv()) {
		module.spirv = spirv;
	}
}

// The driver's result and the modules of a pipeline it fails to create: a driver given an invalid
// or oversized module may only answer ErrorUnknown (Axellito/VIKyng bcee3021 found a 1 GB module).
[[noreturn]] static void ExitPipelineFailure(const char* kind, vk::Result result,
                                             std::span<const ShaderModule* const> modules) {
	for (const auto* module: modules) {
		if (module == nullptr) {
			continue;
		}
		std::printf("%s: module id=0x%016" PRIx64 " stage=%u spirv=%zu words\n", kind, module->id,
		            static_cast<unsigned>(module->info.stage), module->spirv_words);
		if (module->spirv.empty()) {
			continue;
		}
		std::error_code error;
		const auto      folder = Config::GetShaderLogFolder() / "failed";
		std::filesystem::create_directories(folder, error);
		const auto path = folder / fmt::format("{:016x}.spv", module->id);
		if (std::FILE* file = std::fopen(path.string().c_str(), "wb"); file != nullptr) {
			std::fwrite(module->spirv.data(), sizeof(uint32_t), module->spirv.size(), file);
			std::fclose(file);
			std::printf("%s: wrote %s\n", kind, path.string().c_str());
		}
	}
	EXIT("%s failed: %s%s\n", kind, vk::to_string(result).c_str(),
	     RetainModuleSpirv() ? "" : " (KYTY_FAILED_SPIRV_DUMP=1 writes the modules' SPIR-V)");
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits              stage) {
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(index);
		descriptor_bindings.push_back(
		    {ShaderRecompiler::IR::NativeBinding(program.stage, kind), NativeDescriptorType(kind),
		     program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

// Creates the descriptor set layout and the pipeline layout that uses it.
static void CreateLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	pipeline.uses_push_descriptors = descriptor_count <= graphics.max_push_descriptors;
	pipeline.descriptor_sizes      = DescriptorSetLayoutSizes(bindings);

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};
	const std::array set_layouts {pipeline.descriptor_set_layout, graphics.image_heap_layout};

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = pipeline.uses_image_heap ? 2u : 1u;
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;

	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                          &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

void CreatePipelineLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                           std::span<const ShaderModule* const> stages) {
	std::vector<vk::DescriptorSetLayoutBinding> bindings;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			AddLayoutBindings(bindings, stage->info, native_stage);
			pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
			pipeline.push_stages |= native_stage;
			if (stage->mesh_task) pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
		}
	}
	if (!(pipeline.push_stages & vk::ShaderStageFlagBits::eCompute)) {
		pipeline.push_stages |= vk::ShaderStageFlagBits::eFragment;
	}
	CreateLayouts(graphics, pipeline, bindings);
	if (!pipeline.uses_push_descriptors && !FitsStandardDescriptorPool(pipeline.descriptor_sizes)) {
		std::string shaders;
		for (const auto* stage: stages) {
			if (stage != nullptr) {
				shaders += fmt::format(" {}:0x{:016x}", static_cast<int>(stage->info.stage),
				                       stage->info.shader_hash);
			}
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "Descriptor set layout of shaders{} exceeds the standard descriptor pool ({}): its "
		    "sets come from a dedicated pool\n",
		    shaders, DescribeDescriptorSetSizes(pipeline.descriptor_sizes)));
	}
}

// Formats with a narrower host variant drop the components the shader does not read.
static vk::Format NarrowInputFormat(vk::Format format, uint32_t used_components) {
	switch (format) {
		case vk::Format::eR32G32B32A32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				case 3: return vk::Format::eR32G32B32Sfloat;
				default: return format;
			}
		case vk::Format::eR32G32B32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				default: return format;
			}
		case vk::Format::eR16G16B16A16Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR16Sfloat;
				case 2: return vk::Format::eR16G16Sfloat;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Unorm:
			switch (used_components) {
				case 1: return vk::Format::eR8Unorm;
				case 2: return vk::Format::eR8G8Unorm;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Snorm:
			return used_components == 2 ? vk::Format::eR8G8Snorm : format;
		case vk::Format::eR8G8B8A8Uint:
			switch (used_components) {
				case 1: return vk::Format::eR8Uint;
				case 2: return vk::Format::eR8G8Uint;
				default: return format;
			}
		default: return format;
	}
}

// The host format of a vertex input attribute; 0 used components keeps every component.
static vk::Format InputFormat(uint8_t raw_format, uint32_t used_components) {
	switch (raw_format) {
		// Temporary: invalid PS5 buffer format 113 (VertexAttribFormat::k16_16SInt).
		case 113: return NarrowInputFormat(vk::Format::eR32G32B32A32Sfloat, used_components);
		case 121: return vk::Format::eR16G16Sfloat;
		default: break;
	}
	const auto guest_format = static_cast<Prospero::BufferFormat>(raw_format);
	const auto format       = VulkanFormat(guest_format);
	if (format == vk::Format::eUndefined ||
	    ShaderRecompiler::Format::GetFormatInfo(guest_format).component_count == 0) {
		EXIT("unknown vertex format: fmt = %u\n", raw_format);
	}
	return NarrowInputFormat(format, used_components);
}

// Under RenderDoc (--rd), pipelines carry their guest shader hashes, so a captured draw or
// dispatch maps back to the guest program.
static std::string PipelineName(std::span<const ShaderModule* const> stages) {
	std::string name;
	for (const auto* stage: stages) {
		if (stage == nullptr) continue;
		if (!name.empty()) name += ' ';
		name += fmt::format("{}_{:016x}", ShaderRecompiler::StageName(stage->info.stage),
		                    stage->info.shader_hash);
	}
	return name;
}

// Also records the pipeline's driver statistics (KYTY_PIPELINE_STATS).
static void NamePipeline(GraphicContext& graphics, vk::Pipeline pipeline,
                         std::span<const ShaderModule* const> stages) {
	if (graphics.pipeline_statistics_enabled && pipeline != nullptr) {
		PipelineStats::Record(graphics, pipeline, PipelineName(stages));
	}
	if (!Config::RenderDocEnabled() || pipeline == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkSetDebugUtilsObjectNameEXT == nullptr) {
		return;
	}
	const auto                      name = PipelineName(stages);
	vk::DebugUtilsObjectNameInfoEXT info {};
	info.objectType   = vk::ObjectType::ePipeline;
	info.objectHandle = reinterpret_cast<uint64_t>(static_cast<VkPipeline>(pipeline));
	info.pObjectName  = name.c_str();
	(void)graphics.device.setDebugUtilsObjectNameEXT(&info);
}

static bool UsesSubgroupOps(const ShaderRecompiler::IR::ShaderInfo& info) noexcept {
	return info.subgroup_ballot || info.subgroup_vote || info.subgroup_barrier ||
	       info.subgroup_shuffle || info.subgroup_arithmetic ||
	       info.subgroup_local_invocation_id || info.pixel_valid_mask;
}

static SubgroupSizeCaps MakeSubgroupSizeCaps(const GraphicContext& graphics) noexcept {
	return {
	    .default_size     = graphics.subgroup_size,
	    .min_size         = graphics.min_subgroup_size,
	    .max_size         = graphics.max_subgroup_size,
	    .supported_stages =
	        static_cast<vk::ShaderStageFlags::MaskType>(graphics.required_subgroup_size_stages),
	};
}

static void WarnSubgroupSizeMismatch(const ShaderRecompiler::IR::CompiledShaderInfo& info,
                                     const SubgroupSizeDecision&                     decision,
                                     const SubgroupSizeCaps&                         caps) {
	static std::mutex                              mutex;
	static std::set<std::pair<uint64_t, uint32_t>> warned;
	const std::pair<uint64_t, uint32_t>            key {info.shader_hash,
	                                                    static_cast<uint32_t>(info.stage)};
	{
		std::scoped_lock lock(mutex);
		if (!warned.insert(key).second) {
			return;
		}
	}
	LOGF("!!! SUBGROUP SIZE MISMATCH shader=0x%016" PRIx64
	     " stage=%s guest_wave=%u expected_subgroup=%u host_default=%u"
	     " supported_range=[%u,%u] supported_stages=0x%08x\n",
	     info.shader_hash, ShaderRecompiler::StageName(info.stage), info.wave_size,
	     decision.expected_size, caps.default_size, caps.min_size, caps.max_size,
	     caps.supported_stages);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
vk::Pipeline CreateHostPipeline(GraphicContext& graphics, vk::PipelineLayout layout,
                                const GraphicsPipelineKey&                key,
                                const std::array<const ShaderModule*, 4>& stages,
                                vk::PipelineCache driver_cache, bool optimize) {
	const auto& rendering     = key.rendering;
	const auto& vertex_input  = key.vertex_input;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
	}

	vk::PipelineShaderStageCreateInfo shader_stages[4] {};
	uint32_t                          shader_stage_count = 0;
	// The recompiled code treats the host subgroup as the guest wave. RADV runs fragment shaders
	// in 64-lane waves by default, so a wave32 pixel shader's upper 32 lanes tested the EXEC and
	// ballot bits of lanes 0-31; GTA VI's clustered-light shader (PS 0x02defa99cc8f3d1e) then took
	// an empty cell's 0xffffffff into its slice range and looped until the GPU reset.
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo pixel_subgroup_size {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo stage_subgroup_sizes[4] {};
	const auto subgroup_caps      = MakeSubgroupSizeCaps(graphics);
	const bool stage_size_enabled = SubgroupStageSizeEnabled();
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto slot = shader_stage_count++;
			auto& info = shader_stages[slot];
			info       = {.stage  = NativeShaderStage(stage->info.stage),
			              .module = stage->Handle(),
			              .pName  = "main"};
			const auto wave_size = stage->info.wave_size;
			if (stage_size_enabled) {
				const bool emulated_wave64_on_32 =
				    stage->info.stage == ShaderType::Mesh && wave_size == 64u &&
				    graphics.subgroup_size == 32u;
				const auto decision = ResolveStageSubgroupSize(
				    static_cast<uint32_t>(info.stage), wave_size, emulated_wave64_on_32,
				    UsesSubgroupOps(stage->info.info), subgroup_caps);
				if (decision.apply) {
					stage_subgroup_sizes[slot].requiredSubgroupSize = decision.required_size;
					info.pNext                                      = &stage_subgroup_sizes[slot];
				} else if (decision.mismatch_warning) {
					WarnSubgroupSizeMismatch(stage->info, decision, subgroup_caps);
				}
			} else if (info.stage == vk::ShaderStageFlagBits::eFragment &&
			           graphics.fragment_subgroup_size_control_enabled &&
			           wave_size >= graphics.min_subgroup_size &&
			           wave_size <= graphics.max_subgroup_size) {
				pixel_subgroup_size.requiredSubgroupSize = wave_size;
				info.pNext                               = &pixel_subgroup_size;
			}
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;
		input_attr[index].format   = InputFormat(vertex_input.attributes[index].format,
		                                         vertex.info.info.vertex_fetch_components[index]);
	}

	vk::PipelineVertexInputStateCreateInfo vertex_input_info {};
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.pNext = &depth_clip_control;

	vk::PipelineRasterizationDepthClipStateCreateInfoEXT clip_ext {};
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineRasterizationStateCreateInfo rasterizer {};
	// MoltenVK lacks VK_EXT_depth_clip_enable; omit the depth-clip struct on macOS and accept
	// Vulkan's default depth clipping (enabled) instead of the PS5's clamp behavior.
#if !defined(__APPLE__)
	// The DB clamps depth to the viewport range after polygon offset is applied.
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	vk::PipelineMultisampleStateCreateInfo multisampling {};
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	vk::PipelineColorBlendStateCreateInfo color_blending {};
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};

	std::vector<vk::DynamicState> dynamic_states {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}

	vk::PipelineDynamicStateCreateInfo dynamic_state {};
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	vk::GraphicsPipelineCreateInfo  pipeline_info {};
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState   = &multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState    = &color_blending;
	pipeline_info.pDynamicState       = &dynamic_state;
	pipeline_info.layout              = layout;
	if (!optimize) {
		pipeline_info.flags |= vk::PipelineCreateFlagBits::eDisableOptimization;
	}
	if (graphics.pipeline_statistics_enabled) {
		pipeline_info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
	}

	auto&       stats = CreateStats::Global();
	const bool  on    = CreateStats::Enabled();
	std::optional<CreationFeedback> feedback;
	if (on && graphics.pipeline_creation_feedback_enabled) {
		feedback.emplace(shader_stage_count);
		// pipeline_info.pNext already points at rendering_info.
		rendering_info.pNext = &feedback->info;
	}
	std::chrono::steady_clock::time_point begin;
	if (on) {
		begin = std::chrono::steady_clock::now();
		CreateStats::Enter(stats);
	}

	vk::Pipeline pipeline;
	Common::ShaderCompileStatus::Work compile_work;
	// Through our own pipeline binaries when the device has them (PipelineBinaryStore).
	const auto feedback_flags =
	    feedback ? feedback->total.flags : vk::PipelineCreationFeedbackFlags {};
	const auto driver_ns = feedback ? feedback->total.duration : 0;
	const auto result =
	    PipelineBinaryStore::Get().CreateGraphics(graphics, driver_cache, pipeline_info, &pipeline);
	if (on) {
		CreateStats::Leave(
		    stats, stats.graphics,
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
		                              std::chrono::steady_clock::now() - begin)
		                              .count()),
		    static_cast<bool>(feedback_flags & vk::PipelineCreationFeedbackFlagBits::eValid),
		    static_cast<bool>(feedback_flags &
		                      vk::PipelineCreationFeedbackFlagBits::eApplicationPipelineCacheHit),
		    driver_ns);
	}
	if (result != vk::Result::eSuccess) {
		ExitPipelineFailure("vkCreateGraphicsPipelines", result, stages);
	}
	NamePipeline(graphics, pipeline, stages);

	graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
	graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
	graphics.device.destroyShaderModule(task_module, nullptr);
	return pipeline;
}

vk::Pipeline CreateHostPipeline(GraphicContext& graphics, vk::PipelineLayout layout,
                                const ShaderModule& module, vk::PipelineCache driver_cache,
                                bool optimize) {
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = module.Handle();
	comp_shader_stage_info.pName  = "main";
	const auto wave_size = module.info.wave_size;
	if (SubgroupStageSizeEnabled()) {
		const auto caps                 = MakeSubgroupSizeCaps(graphics);
		const bool emulated_wave64_on_32 =
		    wave_size == 64u && !graphics.SupportsComputeWave64();
		const auto decision = ResolveStageSubgroupSize(
		    static_cast<uint32_t>(vk::ShaderStageFlagBits::eCompute), wave_size,
		    emulated_wave64_on_32, UsesSubgroupOps(module.info.info), caps);
		if (decision.apply) {
			comp_subgroup_size.requiredSubgroupSize = decision.required_size;
			comp_shader_stage_info.pNext            = &comp_subgroup_size;
		} else if (decision.mismatch_warning) {
			WarnSubgroupSizeMismatch(module.info, decision, caps);
		}
	} else if (graphics.compute_subgroup_size_control_enabled &&
	           wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}

	vk::ComputePipelineCreateInfo info {};
	if (module.info.info.uses_gds) {
		info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
	}
	if (!optimize) {
		info.flags |= vk::PipelineCreateFlagBits::eDisableOptimization;
	}
	if (graphics.pipeline_statistics_enabled) {
		info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = layout;

	auto&       stats = CreateStats::Global();
	const bool  on    = CreateStats::Enabled();
	std::optional<CreationFeedback> feedback;
	if (on && graphics.pipeline_creation_feedback_enabled) {
		feedback.emplace(1);
		info.pNext = &feedback->info;
	}
	std::chrono::steady_clock::time_point begin;
	if (on) {
		begin = std::chrono::steady_clock::now();
		CreateStats::Enter(stats);
	}

	vk::Pipeline pipeline;
	Common::ShaderCompileStatus::Work compile_work;
	// Through our own pipeline binaries when the device has them (PipelineBinaryStore).
	const auto feedback_flags =
	    feedback ? feedback->total.flags : vk::PipelineCreationFeedbackFlags {};
	const auto driver_ns = feedback ? feedback->total.duration : 0;
	const auto result =
	    PipelineBinaryStore::Get().CreateCompute(graphics, driver_cache, info, &pipeline);
	if (on) {
		CreateStats::Leave(
		    stats, stats.compute,
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
		                              std::chrono::steady_clock::now() - begin)
		                              .count()),
		    static_cast<bool>(feedback_flags & vk::PipelineCreationFeedbackFlagBits::eValid),
		    static_cast<bool>(feedback_flags &
		                      vk::PipelineCreationFeedbackFlagBits::eApplicationPipelineCacheHit),
		    driver_ns);
	}
	if (result != vk::Result::eSuccess) {
		const ShaderModule* modules[] = {&module};
		ExitPipelineFailure("vkCreateComputePipelines", result, modules);
	}
	const auto* stage = &module;
	NamePipeline(graphics, pipeline, {&stage, 1});
	return pipeline;
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache) {
	CreatePipelineLayouts(graphics, pipeline, stages);
	pipeline.pipeline =
	    CreateHostPipeline(graphics, pipeline.pipeline_layout, key, stages, driver_cache);
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache) {
	const auto* stage = &module;
	CreatePipelineLayouts(graphics, pipeline, {&stage, 1});
	pipeline.pipeline =
	    CreateHostPipeline(graphics, pipeline.pipeline_layout, module, driver_cache);
}

} // namespace Libs::Graphics
