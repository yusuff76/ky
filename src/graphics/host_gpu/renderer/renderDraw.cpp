#include "graphics/guest_gpu/command_processor/psviOracle.h"
#include "graphics/psviGold.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/renderDraw.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/compilePause.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/frameHoles.h"
#include "common/logging/log.h"
#include "common/perfSummary.h"
#include "common/profiler.h"
#include "common/runtimeToggles.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/shaderTrace.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_prepass_spv.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

std::pair<int32_t, uint32_t> ResolveDrawOffsets(uint32_t index_offset,
	                                           const ShaderVertexInputInfo& vs_input_info) {
	auto     vertex_offset   = static_cast<int32_t>(index_offset);
	uint32_t instance_offset = 0;
	if (!vs_input_info.has_dynamic_vertex_fetch) {
		return {vertex_offset, instance_offset};
	}

	EXIT_IF(!vs_input_info.stage);
	const auto& program   = vs_input_info.stage.module->info;
	const auto& resources = *vs_input_info.stage.resources;
	if (index_offset == 0 &&
	    program.info.vertex_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.vertex_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			vertex_offset = static_cast<int32_t>(resources.user_data[index]);
		}
	}
	if (program.info.instance_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.instance_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			instance_offset = resources.user_data[index];
		}
	}

	return {vertex_offset, instance_offset};
}

static std::atomic<uint32_t> g_draw_state_log_count   = 0;
static std::atomic<uint32_t> g_draw_input_log_count   = 0;
static std::atomic<uint32_t> g_mrt_state_log_count    = 0;

static std::atomic<uint32_t> g_framebuffer_skip_log_count = 0;

static float ConvertPolygonOffsetConstantFactor(float guest_factor, const HW::PolyOffset& offset,
                                                vk::Format host_depth_format) {
	if (offset.db_is_float_fmt) {
		return guest_factor;
	}

	int host_depth_bits = 0;
	switch (host_depth_format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: host_depth_bits = 16; break;
		case vk::Format::eD24UnormS8Uint: host_depth_bits = 24; break;
		default:
			// A fixed-point guest bias cannot be represented exactly by a floating-point host
			// attachment without VK_EXT_depth_bias_control.
			return guest_factor;
	}
	return std::ldexp(guest_factor, host_depth_bits + offset.neg_num_db_bits);
}

static const char* RenderColorTypeName(const RenderColorInfo& color) {
	return color.image_id ? "RenderTexture" : "NoColorOutput";
}

static void LogFramebufferSkip(const char* draw_name, const RenderDepthInfo& depth,
                               const CommandBuffer& buffer, uint32_t index_count, uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	auto log_id = g_framebuffer_skip_log_count.fetch_add(1, std::memory_order_relaxed);
	if (log_id >= 128) {
		return;
	}

	LOGF("DrawFramebufferSkip[%u]: %s depth_format=%s depth_image=%s depth_vaddr_num=%d "
	     "target_mask=0x%08" PRIx32 " prim=%u index_count=%u flags=0x%08" PRIx32 "\n",
	     log_id, draw_name, vk::to_string(depth.desc.view_info.format).c_str(),
	     depth.image_id ? "yes" : "no",
	     static_cast<int>(!depth.desc.info.data.Empty()) +
	         static_cast<int>(depth.desc.info.HasStencil()),
	     ctx.GetRenderTargetMask(), static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags);
}

static void LogMrtState(const char* draw_name, const CommandBuffer& buffer,
                        const ShaderPixelInputInfo& ps_input_info) {
	const auto& ctx            = buffer.GetRegisters();
	const auto& sh_regs        = ctx.GetShaderRegisters();
	const auto  rt_mask        = ctx.GetRenderTargetMask();
	const auto  cb_shader_mask = sh_regs.m_cbShaderMask;
	const auto& bc0            = ctx.GetBlendControl(0);

	auto log_id = g_mrt_state_log_count.fetch_add(1);
	if (log_id >= 32) {
		return;
	}

	LOGF("MrtState[%u]: %s rt_mask=0x%08" PRIx32 " cb_shader_mask=0x%08" PRIx32
	     " blend0=%s src=%u dst=%u alpha_src=%u alpha_dst=%u sep_alpha=%s\n",
	     log_id, draw_name, rt_mask, cb_shader_mask, bc0.enable ? "true" : "false",
	     bc0.color_srcblend, bc0.color_destblend, bc0.alpha_srcblend, bc0.alpha_destblend,
	     bc0.separate_alpha_blend ? "true" : "false");

	for (uint32_t i = 0; i < 8; i++) {
		const auto& rt  = ctx.GetRenderTarget(i);
		const auto& bc  = ctx.GetBlendControl(i);
		const auto  ctm = (rt_mask >> (i * 4u)) & 0x0fu;
		const auto  csm = (cb_shader_mask >> (i * 4u)) & 0x0fu;

		if (rt.base.addr == 0 && ps_input_info.target_output_mode[i] == 0 && ctm == 0 && csm == 0 &&
		    !bc.enable) {
			continue;
		}

		LOGF("MrtState[%u]: slot=%u addr=0x%010" PRIx64
		     " target_mask=0x%x shader_mask=0x%x out_mode=%u"
		     " fmt=0x%08" PRIx32 " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32
		     " width=%u height=%u tile=%u"
		     " blend=%s src=%u dst=%u alpha_src=%u alpha_dst=%u\n",
		     log_id, i, rt.base.addr, ctm, csm, ps_input_info.target_output_mode[i],
		     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
		     static_cast<uint32_t>(rt.info.channel_order), rt.attrib2.width + 1,
		     rt.attrib2.height + 1, static_cast<uint32_t>(rt.attrib3.tile_mode),
		     bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.alpha_srcblend,
		     bc.alpha_destblend);
	}
}

static void LogDrawTargetState(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               const ShaderPixelInputInfo& ps_input_info, uint32_t index_count,
                               uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!color.image_id) {
		return;
	}

	auto log_id = g_draw_state_log_count.fetch_add(1);
	if (log_id >= 192) {
		return;
	}

	const auto& cc             = ctx.GetColorControl();
	const auto& bc             = ctx.GetBlendControl(color.target_slot);
	const auto& dc             = ctx.GetDepthControl();
	const auto& vp             = ctx.GetScreenViewport();
	const auto& vp0            = vp.viewports[0];
	const auto& ps_resources   = ps_input_info.stage.module->info.info;
	const auto  sampled_images = std::count_if(
	    ps_resources.images.begin(), ps_resources.images.end(), [](const auto& image) {
		    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
	    });

	const auto extent = color.Extent();
	const auto sc     = calc_final_scissor(vp, ctx.GetScanModeControl(), extent, 0);

	LOGF(
	    "DrawTargetState[%u]: frame=%d %s target=%s addr=0x%010" PRIx64
	    " extent=%ux%u prim=%u index_count=%u flags=0x%08" PRIx32 " color_mask=0x%08" PRIx32
	    " cc_mode=%u cc_op=0x%02x"
	    " blend=%s src=%u dst=%u comb=%u ps_tex=%d sampled=%d storage=%d ps_kill=%s target_mode0=%u"
	    " depth_test=%s depth_write=%s depth_func=%u depth_clear=%s viewport=(%.1f,%.1f %.1fx%.1f) "
	    "scissor=(%d,%d)-(%d,%d)\n",
	    log_id, buffer.GetContext().GetGpu().GetFrameNum(), draw_name, RenderColorTypeName(color),
	    color.desc.info.data.address, extent.width, extent.height,
	    static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags, ctx.GetRenderTargetMask(),
	    cc.mode, cc.op,
	    bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.color_comb_fcn,
	    static_cast<int>(ps_resources.images.size()), static_cast<int>(sampled_images),
	    static_cast<int>(ps_resources.images.size() - sampled_images),
	    ps_input_info.ps_pixel_kill_enable ? "true" : "false", ps_input_info.target_output_mode[0],
	    dc.z_enable ? "true" : "false", dc.z_write_enable ? "true" : "false", dc.zfunc,
	    depth.depth_clear_enable ? "true" : "false", vp0.xoffset - vp0.xscale,
	    vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f, vp0.yscale * 2.0f, sc.left, sc.top, sc.right,
	    sc.bottom);

	LogMrtState(draw_name, buffer, ps_input_info);
}

static void LogDrawInputState(const CommandBuffer& buffer, const RenderColorInfo& color,
                              const ShaderVertexInputInfo& vs_input_info,
                              uint32_t index_type_and_size, uint32_t index_count,
                              const void* index_addr) {
	auto log_id = g_draw_input_log_count.fetch_add(1);
	if (log_id >= 64) {
		return;
	}

	LOGF("DrawInputState[%u]: frame=%d target=%s addr=0x%010" PRIx64
	     " index_type=%u index_count=%u index_addr=0x%016" PRIx64
	     " vs_resources=%d vs_buffers=%d\n",
	     log_id, buffer.GetContext().GetGpu().GetFrameNum(), RenderColorTypeName(color),
	     color.desc.info.data.address, index_type_and_size, index_count,
	     reinterpret_cast<uint64_t>(index_addr), vs_input_info.resources_num,
	     vs_input_info.buffers_num);

	for (int bi = 0; bi < vs_input_info.buffers_num; bi++) {
		const auto& b = vs_input_info.buffers[bi];
		LOGF("DrawInputState[%u]: vb[%d] addr=0x%010" PRIx64
		     " stride=%u records=%u fetch_index=%u\n",
		     log_id, bi, b.addr, b.stride, b.num_records, b.fetch_index);

		const auto* bytes = reinterpret_cast<const uint8_t*>(b.addr);
		if (bytes != nullptr && b.stride != 0) {
			const uint32_t records = std::min<uint32_t>(b.num_records, 4u);
			for (uint32_t rec = 0; rec < records; rec++) {
				const auto* rec_bytes = bytes + static_cast<uint64_t>(rec) * b.stride;
				const auto  dword_num = std::min<uint32_t>(b.stride / 4u, 12u);
				uint32_t    raw[12]   = {};
				float       flt[12]   = {};
				for (uint32_t i = 0; i < dword_num; i++) {
					std::memcpy(&raw[i], rec_bytes + i * 4u, sizeof(raw[i]));
					std::memcpy(&flt[i], rec_bytes + i * 4u, sizeof(flt[i]));
				}
				LOGF("DrawInputState[%u]: vb[%d].rec[%u] stride=%u dwords=%u raw=%08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " f=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)\n",
				     log_id, bi, rec, b.stride, dword_num, raw[0], raw[1], raw[2], raw[3], raw[4],
				     raw[5], raw[6], raw[7], raw[8], flt[0], flt[1], flt[2], flt[3], flt[4], flt[5],
				     flt[6], flt[7], flt[8]);

				for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
					const auto& r  = vs_input_info.resources[ai];
					const auto& rd = vs_input_info.resources_dst[ai];
					if (rd.buffer_index != bi) {
						continue;
					}
					const auto offset = static_cast<uint32_t>(r.Base48() - b.addr);
					if (offset + 4u <= b.stride &&
					    r.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) {
						uint32_t packed = 0;
						std::memcpy(&packed, rec_bytes + offset, sizeof(packed));
						const auto r8 = (packed >> 0u) & 0xffu;
						const auto g8 = (packed >> 8u) & 0xffu;
						const auto b8 = (packed >> 16u) & 0xffu;
						const auto a8 = (packed >> 24u) & 0xffu;
						LOGF("DrawInputState[%u]: vb[%d].rec[%u].attr[%d] dst=v%d fmt=56 "
						     "rgba8=%02" PRIx32 "%02" PRIx32 "%02" PRIx32 "%02" PRIx32
						     " rgba=(%.3f,%.3f,%.3f,%.3f)\n",
						     log_id, bi, rec, ai, rd.register_start, r8, g8, b8, a8,
						     static_cast<double>(r8) / 255.0, static_cast<double>(g8) / 255.0,
						     static_cast<double>(b8) / 255.0, static_cast<double>(a8) / 255.0);
					}
				}
			}
		}

		for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
			const auto& r  = vs_input_info.resources[ai];
			const auto& rd = vs_input_info.resources_dst[ai];
			if (rd.buffer_index != bi) {
				continue;
			}
			LOGF("DrawInputState[%u]: attr[%d] offset=%u dst=v%d regs=%d fetch_index=%u "
			     "sharp=%08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
			     log_id, ai, static_cast<uint32_t>(r.Base48() - b.addr), rd.register_start,
			     rd.registers_num, rd.fetch_index, r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
	}
}

static void UpdateGraphicsDynamicState(const CommandBuffer& buffer, DynamicState& dynamic_state,
                                       const ShaderVertexInputInfo& vs_input_info,
                                       const RenderDepthInfo& depth, const RenderState& rendering) {
	KYTY_PROFILER_FUNCTION();

	const auto& ctx = buffer.GetRegisters();
	const auto&        vp  = ctx.GetScreenViewport();
	const vk::Extent2D framebuffer_extent {rendering.width, rendering.height};
	const auto& outputs = vs_input_info.stage.module->info.info.outputs;
	const bool  indexed_viewports =
	    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		    return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	    });
	constexpr uint32_t viewport_slots = std::size(HW::ScreenViewport {}.viewports);
	std::array<vk::Viewport, viewport_slots> viewports {};
	std::array<vk::Rect2D, viewport_slots>   scissors {};
	const uint32_t viewport_count = indexed_viewports ? viewport_slots : 1;
	for (uint32_t i = 0; i < viewport_count; i++) {
		const auto& guest    = vp.viewports[i];
		auto&       viewport = viewports[i];
		if (ctx.GetClipControl().clip_disable) {
			const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
			viewport.width  = static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u));
			viewport.height = static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u));
		} else {
			viewport.x      = guest.xoffset - guest.xscale;
			viewport.y      = guest.yoffset - guest.yscale;
			viewport.width  = guest.xscale * 2.0f;
			viewport.height = guest.yscale * 2.0f;
		}
		viewport.minDepth =
		    guest.zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : guest.zscale);
		viewport.maxDepth = guest.zscale + guest.zoffset;

		const auto final_scissor =
		    calc_final_scissor(vp, ctx.GetScanModeControl(), framebuffer_extent, i);
		auto& scissor  = scissors[i];
		scissor.offset = {final_scissor.left, final_scissor.top};
		scissor.extent = {static_cast<uint32_t>(final_scissor.right - final_scissor.left),
		                  static_cast<uint32_t>(final_scissor.bottom - final_scissor.top)};
		if (viewport.width == 0.0f) {
			// Keep empty slots at their guest index; Vulkan requires a positive viewport width.
			viewport.width = 1.0f;
			scissor.extent = {0, 0};
		}
	}
	if (PsviOracle::On()) {
		const float oracle_viewport[6] = {viewports[0].x,      viewports[0].y,
		                                  viewports[0].width,  viewports[0].height,
		                                  viewports[0].minDepth, viewports[0].maxDepth};
		PsviOracle::Viewport(oracle_viewport, scissors[0].offset.x, scissors[0].offset.y,
		                     scissors[0].extent.width, scissors[0].extent.height, viewport_count,
		                     rendering.width, rendering.height);
	}
	dynamic_state.SetViewports(std::span {viewports}.first(viewport_count));
	dynamic_state.SetScissors(std::span {scissors}.first(viewport_count));

	float line_width = ctx.GetLineWidth();
	if (line_width != 1.0f) {
		static bool logged = false;
		if (!logged) {
			LOGF("Render: temporary: clamping Vulkan line width %f to 1.0 because wideLines is "
			     "not enabled\n",
			     line_width);
			logged = true;
		}
		line_width = 1.0f;
	}
	dynamic_state.SetLineWidth(line_width);
	const auto&      blend = ctx.GetBlendColor();
	const std::array blend_constants {blend.red, blend.green, blend.blue, blend.alpha};
	dynamic_state.SetBlendConstants(blend_constants);
	dynamic_state.SetDepthTestEnabled(depth.depth_test_enable);
	dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable);
	dynamic_state.SetDepthCompareOp(depth.depth_compare_op);
#if !defined(__APPLE__)
	dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_test_enable);
	if (depth.depth_bounds_test_enable) {
		dynamic_state.SetDepthBounds(ctx.GetDepthBoundsMin(), ctx.GetDepthBoundsMax());
	}
#endif

	const auto& mode              = ctx.GetModeControl();
	const auto& poly_offset       = ctx.GetPolyOffset();
	const bool  use_front         = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back          = mode.poly_offset_back_enable && !mode.cull_back;
	const bool  depth_bias_enable = use_front || use_back;
	dynamic_state.SetDepthBiasEnabled(depth_bias_enable);
	if (depth_bias_enable) {
		// Vulkan has one bias for both faces. Prefer a visible front face when both are enabled.
		const float guest_constant_factor =
		    use_front ? poly_offset.front_offset : poly_offset.back_offset;
		const float constant_factor = ConvertPolygonOffsetConstantFactor(
		    guest_constant_factor, poly_offset, depth.desc.view_info.format);
		const float slope_factor =
		    (use_front ? poly_offset.front_scale : poly_offset.back_scale) / 16.0f;
		dynamic_state.SetDepthBias(constant_factor, poly_offset.clamp, slope_factor);
	}

	// Rect lists are drawn without culling.
	vk::CullModeFlags cull_mode {};
	if (!Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		if (mode.cull_front) {
			cull_mode |= vk::CullModeFlagBits::eFront;
		}
		if (mode.cull_back) {
			cull_mode |= vk::CullModeFlagBits::eBack;
		}
	}
	dynamic_state.SetCullMode(cull_mode);
	dynamic_state.SetFrontFace(mode.face ? vk::FrontFace::eClockwise
	                                     : vk::FrontFace::eCounterClockwise);

	dynamic_state.SetStencilTestEnabled(depth.stencil_test_enable);
	if (depth.stencil_test_enable) {
		const auto& front = depth.stencil_front;
		const auto& back  = depth.stencil_back;
		dynamic_state.SetStencilOps({front.failOp, front.passOp, front.depthFailOp, front.compareOp},
		                            {back.failOp, back.passOp, back.depthFailOp, back.compareOp});
		dynamic_state.SetStencilCompareMasks(front.compareMask, back.compareMask);
		dynamic_state.SetStencilWriteMasks(front.writeMask, back.writeMask);
		dynamic_state.SetStencilReferences(front.reference, back.reference);
	}
}

static bool DrawHasValidVertexShader(const HW::Shader& sh_ctx) {

	const auto& vs = sh_ctx.GetVs();
	return vs.es_regs.data_addr != 0;
}

static std::vector<uint64_t> CollectDrawTargetAddresses(const HW::Context& context) {
	std::vector<uint64_t> addrs;
	const uint32_t        mask = context.GetRenderTargetMask();
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; ++slot) {
		if (((mask >> slot) & 1u) == 0u) continue;
		const auto addr = context.GetRenderTarget(slot).base.addr;
		if (addr != 0) addrs.push_back(addr);
	}
	const auto& depth = context.GetDepthRenderTarget();
	const auto  zaddr = depth.z_write_base_addr != 0 ? depth.z_write_base_addr : depth.z_read_base_addr;
	if (zaddr != 0) addrs.push_back(zaddr);
	return addrs;
}

struct DrawCallInfo {
	bool     indexed        = true;
	uint32_t index_count    = 0;
	uint32_t instance_count = 0;

	[[nodiscard]] const char* Name() const { return indexed ? "DrawIndex" : "DrawIndexAuto"; }
};

// Discovery retains the guest extent, but the attachment can be a view into a smaller cache image.
// Bound the render pass to both the described image and the allocation that really backs it.
static vk::Extent2D ClampToBacking(const Image& image, uint32_t base_level, vk::Extent2D extent,
                                   uint64_t address, const char* kind) {
	vk::Extent3D backing = image.info.extent;
	if (image.backing.image != nullptr) {
		backing.width  = std::min(backing.width, image.backing.extent.width);
		backing.height = std::min(backing.height, image.backing.extent.height);
	}
	const auto available = ClampRenderArea(extent, backing, base_level);
	if (available.width == extent.width && available.height == extent.height) {
		return extent;
	}
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) < 32u) {
		LOGF("Render target: %s 0x%016" PRIx64 " extent=%ux%u bounded to image=%ux%u level=%u\n",
		     kind, address, extent.width, extent.height, available.width, available.height, base_level);
	}
	return available;
}

static uint32_t ClampLayersToBacking(const Image& image, const ImageViewInfo& view,
                                     uint64_t address, const char* kind) {
	const bool slice_view = image.backing.image_type == vk::ImageType::e3D &&
	                        (view.type == vk::ImageViewType::e2D || view.type == vk::ImageViewType::e2DArray);
	uint32_t available = slice_view ? std::max(image.info.extent.depth >> view.base_level, 1u)
	                                : image.info.resources.layers;
	if (image.backing.image != nullptr) {
		const uint32_t allocated = slice_view
		                               ? std::max(image.backing.extent.depth >> view.base_level, 1u)
		                               : image.backing.layers;
		available               = std::min(available, allocated);
	}
	const uint32_t clamped = ClampRenderLayers(view.base_layer, view.layer_count, available);
	if (view.layer_count == clamped) {
		return view.layer_count;
	}
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) < 32u) {
		LOGF("Render target: %s 0x%016" PRIx64
		     " layers=%u+%u bounded to image layers=%u\n",
		     kind, address, view.base_layer, view.layer_count, available);
	}
	return clamped;
}

RenderState RenderExecutor::AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
                                                 uint32_t color_count, RenderDepthInfo& depth,
                                                 vk::ImageAspectFlags& feedback_aspects,
                                                 std::span<PreparedBindings* const> stages) {
	EXIT_IF(colors == nullptr || color_count > RENDER_COLOR_ATTACHMENTS_MAX);
	feedback_aspects = {};
	auto&       cache = m_context.GetTextureCache();
	RenderState state {};
	state.width                 = std::numeric_limits<uint32_t>::max();
	state.height                = std::numeric_limits<uint32_t>::max();
	state.num_layers            = std::numeric_limits<uint32_t>::max();
	state.num_color_attachments = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		auto& target = colors[i];
		EXIT_IF(!target.image_id);
		const auto image_view = cache.FindRenderTarget(target.image_id, target.desc);
		auto&      image      = cache.GetImage(target.image_id);
		EXIT_IF(image.backing.samples != target.desc.info.samples || image_view == nullptr);
		const auto& view   = target.desc.view_info;
		const auto  layout = image.binding.is_bound ? vk::ImageLayout::eGeneral
		                                            : vk::ImageLayout::eColorAttachmentOptimal;
		image.binding.attachment_layout      = layout;
		image.binding.attachment_host_layout = UnifiedLayouts::Host(layout);
		image.binding.attachment_access =
		    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
		image.Transit(image.binding.attachment_host_layout, image.binding.attachment_access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle(), true);
		const auto extent = ClampToBacking(image, view.base_level, target.Extent(),
		                                   target.desc.info.data.address, "color");
		state.width       = std::min(state.width, extent.width);
		state.height      = std::min(state.height, extent.height);
		state.num_layers  = std::min(
		    state.num_layers, ClampLayersToBacking(image, view, target.desc.info.data.address, "color"));
		state.num_color_attachments = std::max(state.num_color_attachments, target.target_slot + 1);
		auto& attachment            = state.color_attachments[target.target_slot];
		attachment.image_view   = image_view;
		attachment.image_layout = image.binding.attachment_host_layout;
	}
	if (depth.image_id) {
		const auto  image_view = cache.FindDepthTarget(depth.image_id, depth.desc);
		const auto& metadata   = depth.desc.info.metadata;
		const auto  aspects    = depth.desc.view_info.aspect;
		if (metadata.kind == ImageMetadataKind::Htile) {
			cache.NoteMetaClearValue(metadata.range.address, depth.depth_clear_value,
			                         depth.stencil_clear_value);
		}
		const bool meta_clear =
		    metadata.kind == ImageMetadataKind::Htile &&
		    cache.IsMetaCleared(metadata.range.address, depth.desc.view_info.base_layer);
		depth.load_clear_aspects = {};
		if (depth.depth_clear_enable || (meta_clear && (aspects & vk::ImageAspectFlagBits::eDepth)))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eDepth;
		// Apply pending clears to compressed stencil as well as depth.
		if (depth.stencil_clear_enable || (meta_clear && metadata.stencil_compressed))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eStencil;
		if (meta_clear &&
		    !cache.TouchMeta(metadata.range.address, depth.desc.view_info.base_layer, false)) {
			EXIT("failed to consume HTile clear state\n");
		}
		auto& image = cache.GetImage(depth.image_id);
		EXIT_IF(image_view == nullptr || image.backing.samples != depth.desc.info.samples);
		const auto draw_writes = depth.AttachmentWriteAspects();
		vk::ImageAspectFlags sampled_aspects;
		for (const auto* stage: stages) {
			for (const auto& binding: stage->images) {
				if (binding.image_id != depth.image_id ||
				    binding.desc.type != TextureCache::BindingType::Texture) continue;
				const auto native =
				    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				EXIT_IF(native == image.views.end());
				sampled_aspects |= native->info.aspect;
				feedback_aspects |= DepthFeedbackAspects(draw_writes, depth.desc.view_info,
				                                         native->info);
			}
		}
		if (feedback_aspects && !m_context.GetGraphics().attachment_feedback_loop_enabled) {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("depth attachment feedback loop is not supported by the host\n");
			}
		}
		auto layout = depth_attachment_layout(depth);
		if (sampled_aspects & ~DepthReadableAspects(layout)) {
			layout = m_context.GetGraphics().attachment_feedback_loop_enabled
			             ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
			             : vk::ImageLayout::eGeneral;
		}
		// The attachment store writes even when guest depth/stencil tests do not.
		const auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
		                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
		// A depth attachment this draw also samples keeps a read-only layout with unified
		// layouts too: in GENERAL its store would make it a feedback loop.
		const bool sampled_read_only = static_cast<bool>(sampled_aspects) &&
		                               layout != vk::ImageLayout::eGeneral &&
		                               static_cast<bool>(DepthReadableAspects(layout));
		image.binding.attachment_layout      = layout;
		image.binding.attachment_host_layout =
		    sampled_read_only ? layout : UnifiedLayouts::Host(layout);
		image.binding.attachment_access = access;
		const auto& view                = depth.desc.view_info;
		image.Transit(image.binding.attachment_host_layout, access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Handle(), true);
		const auto depth_extent =
		    ClampToBacking(image, view.base_level,
		                   {depth.desc.info.extent.width, depth.desc.info.extent.height},
		                   depth.desc.info.data.address, "depth");
		state.width      = std::min(state.width, depth_extent.width);
		state.height     = std::min(state.height, depth_extent.height);
		state.num_layers = std::min(
		    state.num_layers, ClampLayersToBacking(image, view, depth.desc.info.data.address, "depth"));
		auto&      attachment     = state.depth_stencil_attachment;
		attachment.image_view     = image_view;
		attachment.image_layout   = image.binding.attachment_host_layout;
		attachment.clear_value[0] = std::bit_cast<uint32_t>(depth.depth_clear_value);
		attachment.clear_value[1] = depth.stencil_clear_value;
		attachment.has_depth      = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.depth_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.has_stencil    = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eStencil);
		attachment.stencil_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eStencil);
	}
	if (color_count == 0 && !depth.image_id) {
		const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
		state.width        = limits.maxFramebufferWidth;
		state.height       = limits.maxFramebufferHeight;
	}
	if (state.num_layers == std::numeric_limits<uint32_t>::max()) {
		state.num_layers = 1;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.width == std::numeric_limits<uint32_t>::max() ||
	        state.height == std::numeric_limits<uint32_t>::max());
	return state;
}

enum class CbColorMode : uint8_t {
	Disable            = 0,
	Normal             = 1,
	EliminateFastClear = 2,
	Resolve            = 3,
	FmaskDecompress    = 5,
	DccDecompress      = 6,
};

bool RenderExecutor::ConsumeMetadataColorOperation(CommandBuffer& buffer) {
	const auto& ctx  = buffer.GetRegisters();
	const auto  mode = ctx.GetColorControl().mode;
	if (mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear)) {
		// FCE can precede any ordinary draw. Discover the target to materialize its native
		// clear metadata before the expanded image is sampled.
		RenderColorInfo target {};
		ResolveRenderColorTarget(buffer, target, 0, true);
		return true;
	}
	// Metadata/decompression shaders must not export colors into the expanded image.
	return mode == static_cast<uint8_t>(CbColorMode::FmaskDecompress) ||
	       mode == static_cast<uint8_t>(CbColorMode::DccDecompress);
}

// vertex_offset is the first vertex of non-indexed draws.
struct DrawEmitInfo {
	int32_t          vertex_offset  = 0;
	uint32_t         first_instance = 0;
	DrawIndirectArgs indirect;
};

struct DrawIndexBufferSource {
	uint64_t    address            = 0;
	const void* host_data          = nullptr;
	uint64_t    size               = 0;
	uint32_t    guest_element_size = 0;
};

// The task shader's inputs for an indirect mesh draw: Params in gpu_mesh_indirect.task.
struct MeshTaskParams {
	vk::DeviceAddress records        = 0;
	vk::DeviceAddress index_address  = 0;
	uint32_t          stride         = 0;
	uint32_t          index_size     = 0;
	uint32_t          index_limit    = 0;
	uint32_t          primitive_size = 0;
	uint32_t          group_step     = 0;
	uint32_t          max_groups     = 0;
	uint32_t          max_instances  = 0;
	uint32_t          max_total      = 0;
};

// KYTY_MESH_INDIRECT_GPU (AMD, where the task shader is not usable): a compute pass
// (gpu_mesh_indirect_prepass.comp) turns the records of indirect mesh draws into one slot each in
// a device-local ring: the record's mesh launch, read by vkCmdDrawMeshTasksIndirectEXT, and its draw
// parameters, read by the mesh shader at the address in push dwords 0..1. The CPU never reads the
// records. Each packet is a job (MeshIndirectJob) in a host-visible ring; one dispatch converts a
// batch of jobs, a workgroup row per job.
//
// Batching (KYTY_MESH_INDIRECT_BATCH=1, off by default; runtime toggle mesh_indirect_batch): the first
// packet of a batch ends rendering and splits the command buffer; the pass is recorded at the end of
// the earlier buffer when it is submitted, so it converts that packet and every later one that joins
// the batch. A packet joins only while the rendering instance the batch's last packet drew in is
// still open in the same command buffer (nothing ended rendering in between, so no copy, upload,
// dispatch or shader-writing draw ran since the pass's position) and while its records hold no CPU
// writes waiting for an upload (which would be recorded after the pass). Otherwise it starts a new
// batch. Without batching every packet records its own pass inline.
//
// Rings are reused after a lap (as DispatchArgsGuard's), which the GPU is never that far behind.
struct MeshIndirectJob {
	vk::DeviceAddress records        = 0;
	vk::DeviceAddress index_address  = 0;
	uint32_t          stride         = 0;
	uint32_t          index_size     = 0;
	uint32_t          index_limit    = 0;
	uint32_t          primitive_size = 0;
	uint32_t          group_step     = 0;
	uint32_t          max_groups     = 0;
	uint32_t          max_instances  = 0;
	uint32_t          max_total      = 0;
	vk::DeviceAddress slots          = 0;
	uint32_t          count          = 0;
	uint32_t          pad            = 0;
};
static_assert(sizeof(MeshIndirectJob) == 64);

class MeshIndirectPrepass {
public:
	static constexpr uint32_t Slots           = 1u << 16u;
	static constexpr uint64_t SlotBytes       = 48; // 12 dwords, see the shader.
	static constexpr uint64_t ParameterOffset = 16;
	static constexpr uint32_t Jobs            = 1u << 16u;
	static constexpr uint32_t MaxBatchJobs    = 4096;

	struct Result {
		vk::Buffer        buffer;
		uint64_t          offset;
		vk::DeviceAddress address;
	};

	MeshIndirectPrepass(GraphicContext& graphics, CommandScheduler& scheduler)
	    : m_slots(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	              AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, Slots * SlotBytes),
	      m_jobs(graphics, scheduler, MemoryUsage::Upload, 0,
	             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
	             Jobs * sizeof(MeshIndirectJob)) {
		EXIT_IF(m_jobs.Mapped().empty());
		const vk::PushConstantRange range {vk::ShaderStageFlagBits::eCompute, 0,
		                                   sizeof(vk::DeviceAddress)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &range;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout_info, nullptr, &m_layout),
		                     "create mesh indirect prepass layout");
		m_pipeline = CreateComputePipeline(graphics.device, GPU_MESH_INDIRECT_PREPASS_SPV, m_layout,
		                                   "create mesh indirect prepass pipeline");
		SetVulkanObjectNameF(graphics.device, m_pipeline, "Kyty.MeshIndirectPrepass");
		m_slots_address = m_slots.BufferDeviceAddress();
		m_jobs_address  = m_jobs.BufferDeviceAddress();
	}

	static bool BatchEnabled() {
		static const bool env = [] {
			const char* text = std::getenv("KYTY_MESH_INDIRECT_BATCH");
			return text != nullptr && text[0] == '1';
		}();
		if (!Common::RuntimeToggles::Enabled()) {
			return env;
		}
		// Re-read every 200 ms: Find() takes a mutex, and this runs for every packet.
		static int64_t next  = 0;
		static bool    value = env;
		const int64_t  now   = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
		if (now >= next) {
			next             = now + 200;
			const int toggle = Common::RuntimeToggles::Find("mesh_indirect_batch");
			value            = toggle < 0 ? env : toggle == 1;
		}
		return value;
	}

	// Whether a packet of `count` records may join the open batch (see above).
	[[nodiscard]] bool CanJoin(vk::CommandBuffer command, uint64_t rendering_instance,
	                           bool records_cpu_written) const {
		return m_batch != nullptr && !m_batch->recorded && m_batch->command == command &&
		       rendering_instance != 0 && m_batch->rendering_instance == rendering_instance &&
		       !records_cpu_written && m_batch->jobs < MaxBatchJobs &&
		       m_batch->first_job + m_batch->jobs < Jobs;
	}

	// A new batch, whose pass `record` records later (the scheduler's split tail).
	void OpenBatch() {
		if (m_next_job + MaxBatchJobs > Jobs) {
			m_next_job = 0;
		}
		m_batch = std::make_shared<Batch>();
		m_batch->first_job = m_next_job;
	}

	// The tail that records the open batch's pass.
	Common::UniqueFunction<void, vk::CommandBuffer> BatchTail() {
		return [this, batch = m_batch](vk::CommandBuffer command) {
			batch->recorded = true;
			RecordPass(command, batch->first_job, batch->jobs, batch->max_count);
		};
	}

	// Adds a packet to the open batch; returns its slots.
	Result AddJob(MeshIndirectJob job) {
		EXIT_NOT_IMPLEMENTED(job.count == 0 || job.count > Slots / 4u || m_batch == nullptr ||
		                     m_batch->recorded);
		if (m_next_slot + job.count > Slots) {
			m_next_slot = 0;
		}
		const uint64_t offset = m_next_slot * SlotBytes;
		m_next_slot += job.count;
		job.slots           = m_slots_address + offset;
		const uint32_t index = m_batch->first_job + m_batch->jobs;
		std::memcpy(m_jobs.Mapped().data() + index * sizeof(MeshIndirectJob), &job, sizeof(job));
		if (!m_jobs.IsCoherent()) {
			m_jobs.Flush(index * sizeof(MeshIndirectJob), sizeof(MeshIndirectJob));
		}
		m_batch->jobs++;
		m_batch->max_count = std::max(m_batch->max_count, job.count);
		m_next_job         = m_batch->first_job + m_batch->jobs;
		return {m_slots.Handle(), offset, m_slots_address + offset};
	}

	// After the packet's draw: later packets join while this rendering instance stays open.
	void NoteDrawn(vk::CommandBuffer command, uint64_t rendering_instance) {
		m_batch->command            = command;
		m_batch->rendering_instance = rendering_instance;
	}

	// Without batching: the open batch's pass, recorded now (outside rendering).
	void RecordNow(vk::CommandBuffer command) {
		m_batch->recorded = true;
		RecordPass(command, m_batch->first_job, m_batch->jobs, m_batch->max_count);
	}

private:
	struct Batch {
		uint32_t          first_job          = 0;
		uint32_t          jobs               = 0;
		uint32_t          max_count          = 0;
		bool              recorded           = false;
		vk::CommandBuffer command            = nullptr;
		uint64_t          rendering_instance = 0;
	};

	void RecordPass(vk::CommandBuffer command, uint32_t first_job, uint32_t jobs,
	                uint32_t max_count) {
		const vk::DeviceAddress address = m_jobs_address + first_job * sizeof(MeshIndirectJob);
		// Records written by guest compute passes or copies; the producers' own barriers cover
		// later graphics stages, this covers the pass.
		const vk::MemoryBarrier before {
		    .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask = vk::AccessFlagBits::eShaderRead};
		command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
		                            vk::PipelineStageFlagBits::eTransfer,
		                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0,
		                        nullptr, 0, nullptr);
		const GpuTiming::Region timing(command, GpuTiming::Category::IndirectPrepass);
		command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(address),
		                      &address);
		command.dispatch((max_count + 63u) / 64u, jobs, 1);
		const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
		                               .dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead |
		                                                vk::AccessFlagBits::eShaderRead};
		command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
		                        vk::PipelineStageFlagBits::eDrawIndirect |
		                            vk::PipelineStageFlagBits::eMeshShaderEXT,
		                        {}, 1, &after, 0, nullptr, 0, nullptr);
		Common::PerfSummary::Add(Common::PerfSummary::Counter::MeshIndGpuPasses);
	}

	Buffer                 m_slots;
	Buffer                 m_jobs;
	vk::PipelineLayout     m_layout        = nullptr;
	vk::Pipeline           m_pipeline      = nullptr;
	vk::DeviceAddress      m_slots_address = 0;
	vk::DeviceAddress      m_jobs_address  = 0;
	uint32_t               m_next_slot     = 0;
	uint32_t               m_next_job      = 0;
	std::shared_ptr<Batch> m_batch;
};

// One per process (one device); never destroyed, as it would outlive the device at exit.
static MeshIndirectPrepass& GetMeshIndirectPrepass(RenderContext& context) {
	static auto* prepass =
	    new MeshIndirectPrepass(context.GetGraphics(), context.GetCommandScheduler());
	return *prepass;
}

struct PreparedIndexBuffer {
	vk::Buffer     buffer = nullptr;
	vk::DeviceSize offset = 0;
	vk::IndexType  type   = vk::IndexType::eUint16;
};

static uint64_t VertexBufferDescriptorSize(int binding, const ShaderVertexInputInfo& info) {
	const auto& buffer = info.buffers[binding];
	if (buffer.stride != 0 || buffer.num_records == 0) {
		return static_cast<uint64_t>(buffer.stride) * buffer.num_records;
	}

	uint64_t size = 0;
	for (int i = 0; i < info.resources_num; i++) {
		if (info.resources_dst[i].buffer_index != binding) {
			continue;
		}
		const auto& resource = info.resources[i];
		// RDNA2 OOB_SELECT=2 only checks NumRecords != 0. A constant attribute still
		// fetches its entire format; NumRecords is not a byte count in this mode.
		const uint64_t extent = resource.OutOfBounds() == 2
		                            ? resource.Base48() - buffer.addr +
		                                  ShaderRecompiler::Format::GetFormatInfo(resource.Format()).byte_size
		                            : buffer.num_records;
		size = std::max(size, extent);
	}
	return size;
}

struct VertexBufferRange {
	uint64_t base_address;
	uint64_t requested_end;
	uint64_t acquired_end;
	Buffer*  buffer;
	uint64_t offset;

	[[nodiscard]] uint64_t RequestedSize() const { return requested_end - base_address; }
};

struct PreparedVertexBuffers {
	static constexpr uint32_t MaxBuffers = ShaderVertexInputInfo::RES_MAX;

	// Filled only up to count.
	std::array<vk::Buffer, MaxBuffers>     buffers;
	std::array<vk::DeviceSize, MaxBuffers> offsets;
	std::array<vk::DeviceSize, MaxBuffers> sizes;
	uint32_t                               count = 0;
};

static void AcquireVertexBuffers(CommandBuffer& buffer, const ShaderVertexInputInfo& vs_input_info,
                                 PreparedVertexBuffers& prepared) {
	EXIT_IF(vs_input_info.buffers_num < 0 ||
	        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX);

	// Collect the non-empty guest vertex ranges.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX>          sizes;
	std::array<VertexBufferRange, ShaderVertexInputInfo::RES_MAX> ranges;
	uint32_t                                                      range_count = 0;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = VertexBufferDescriptorSize(i, vs_input_info);
		sizes[i]           = size;
		if (size == 0) {
			continue;
		}
		if (vertex.addr == 0 || size > UINT64_MAX - vertex.addr) {
			EXIT("invalid vertex buffer range: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     vertex.addr, size);
		}
		ranges[range_count++] = {.base_address = vertex.addr, .requested_end = vertex.addr + size};
	}

	std::sort(ranges.begin(), ranges.begin() + range_count,
	          [](const VertexBufferRange& left, const VertexBufferRange& right) {
		          return left.base_address < right.base_address;
	          });

	// Merge overlapping or touching ranges in place before acquiring host buffers.
	uint32_t merged_count = 0;
	for (uint32_t i = 0; i < range_count; i++) {
		const auto& range = ranges[i];
		if (merged_count != 0 && ranges[merged_count - 1].requested_end >= range.base_address) {
			auto& merged         = ranges[merged_count - 1];
			merged.requested_end = std::max(merged.requested_end, range.requested_end);
			continue;
		}
		ranges[merged_count++] = range;
	}
	const auto merged_ranges = std::span(ranges).first(merged_count);

	auto& cache = buffer.GetContext().GetBufferCache();
	for (auto& range: merged_ranges) {
		// PPSA20298
		const auto size =
		    Libs::LibKernel::Memory::ClampRangeSize(range.base_address, range.RequestedSize());
		range.acquired_end = range.base_address + size;
		std::tie(range.buffer, range.offset) = cache.ObtainBuffer(range.base_address, size, false);
	}

	// Rebuild slot bindings, offsetting non-empty slots into their acquired merged range.
	prepared.count         = static_cast<uint32_t>(vs_input_info.buffers_num);
	vk::Buffer null_buffer = nullptr;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = sizes[i];
		if (size == 0) {
			if (null_buffer == nullptr) {
				null_buffer = cache.GetBuffer(NULL_BUFFER_ID).Handle();
			}
			prepared.buffers[i] = null_buffer;
			prepared.offsets[i] = 0;
			prepared.sizes[i]   = 0;
			continue;
		}

		const auto range = std::ranges::find_if(merged_ranges, [&](const VertexBufferRange& value) {
			return vertex.addr >= value.base_address && vertex.addr < value.acquired_end;
		});
		if (range == merged_ranges.end()) {
			EXIT("vertex buffer address is outside the acquired range: addr=0x%016" PRIx64 "\n",
			     vertex.addr);
		}

		prepared.buffers[i] = range->buffer->Handle();
		prepared.offsets[i] = range->offset + vertex.addr - range->base_address;
		prepared.sizes[i]   = std::min(size, range->acquired_end - vertex.addr);
	}
}

static bool GetDrawTopology(const HW::UserConfig& ucfg, vk::PrimitiveTopology& topology) {

	topology = vk::PrimitiveTopology::ePointList;

	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPointList:
			topology = vk::PrimitiveTopology::ePointList;
			break;
		case Prospero::PrimitiveType::kLineList: topology = vk::PrimitiveTopology::eLineList; break;
		case Prospero::PrimitiveType::kLineStrip:
			topology = vk::PrimitiveTopology::eLineStrip;
			break;
		case Prospero::PrimitiveType::kTriList:
			topology = vk::PrimitiveTopology::eTriangleList;
			break;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		case Prospero::PrimitiveType::kTriStrip:
			topology = vk::PrimitiveTopology::eTriangleStrip;
			break;
		case Prospero::PrimitiveType::kPatch:
			if (!Config::TessellationEnabled()) return false;
			[[fallthrough]];
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			topology = vk::PrimitiveTopology::ePatchList;
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		default: {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("Skipping draw with unknown primitive type: %u\n",
				            static_cast<uint32_t>(ucfg.GetPrimType()));
			}
			return false;
		}
	}

	return true;
}

static bool ResolvePrimitiveRestart(const CommandBuffer& buffer,
                                    const DrawIndexBufferSource& source) {
	const auto control = buffer.GetUserConfig().GetPrimitiveResetControl();
	EXIT_NOT_IMPLEMENTED((control & ~0x3u) != 0);
	if ((control & 0x1u) == 0) {
		return false;
	}
	switch (buffer.GetUserConfig().GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return false;
	}

	const auto element_size = source.guest_element_size;
	const auto index_mask   = UINT32_MAX >> ((4 - element_size) * 8);
	const auto reset_index  = buffer.GetRegisters().GetPrimitiveResetIndex();
	if ((control & 0x2u) != 0 && (reset_index & ~index_mask) != 0) {
		return false;
	}
	const auto restart_index = reset_index & index_mask;
	if (restart_index == index_mask) {
		// Use native restart; the 8-bit path widens its marker to 0xffff.
		return true;
	}

	// A game can set a custom reset value without using it in the index buffer.
	// Keep restart off in that case; fail if we actually find the value.
	// Scan before preparing draw resources: readback can restart the command buffer.
	EXIT_NOT_IMPLEMENTED(source.address == 0);
	const auto* indices = reinterpret_cast<const uint8_t*>(source.address);
	for (uint64_t offset = 0; offset < source.size; offset += element_size) {
		uint32_t index = 0;
		std::memcpy(&index, indices + offset, element_size);
		EXIT_NOT_IMPLEMENTED(index == restart_index);
	}
	return false;
}

bool RenderExecutor::PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
                                            DrawRenderState& state) {
	m_context.GetImageHeap().BeginDraw();
	m_context.GetPipelineCache().GetGraphicsPrograms(buffer, state);
	if (PsviOracle::On()) PsviOracle::GraphicsStages(state);
	// Vertex programs the host cannot run are not compiled.
	if (state.vertex_info[0].stage.module == nullptr) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::FailedShader);
		if (Common::FrameHoles::Enabled()) {
			Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::FailedShader,
			                                 CollectDrawTargetAddresses(buffer.GetRegisters()));
		}
		return false;
	}
	// An empty screen scissor rasterizes nothing in any viewport, so only vertex-stage buffer
	// writes would remain (PPSA02110 ends mip reductions with a 0x0 pass past the last level).
	const auto& vp = buffer.GetRegisters().GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left ||
	     vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    std::ranges::none_of(state.VertexStages(), HasShaderBufferWrites,
	                         &ShaderVertexInputInfo::stage)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::PrepareSkip);
		return false;
	}
	auto& targets       = m_targets;
	targets.color_count = 0;
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
		if ((state.mrt_mask & (1u << slot)) != 0) {
			ResolveRenderColorTarget(buffer, targets.colors[targets.color_count], slot);
			if (targets.colors[targets.color_count].image_id) {
				targets.color_count++;
			}
		}
	}
	ResolveRenderDepthTarget(buffer, targets.depth);
	// TODO(PPSA09243): Vulkan passes take one sample count. Where PS5 attachments mix counts,
	// keep those matching the raster count instead of resolving multisampled shadows.
	const auto colors       = std::span {targets.colors, targets.color_count};
	const auto pass_samples = targets.depth.image_id ? targets.depth.desc.info.samples
	                                                 : targets.colors[0].desc.info.samples;
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return color.desc.info.samples != pass_samples;
	    })) {
		const auto raster =
		    render_sample_count(buffer.GetRegisters().GetAaConfig().msaa_num_samples);
		// Resolving marked every target; a dropped one is no attachment of this pass, so it must
		// not stay marked, or a stage sampling it expects an attachment layout that is never set.
		std::array<ImageId, RENDER_COLOR_ATTACHMENTS_MAX + 1> unmarked {};
		size_t                                                unmarked_count = 0;
		for (const auto& color: colors) {
			if (color.desc.info.samples != raster) unmarked[unmarked_count++] = color.image_id;
		}
		const auto dropped = std::ranges::remove_if(colors, [&](const RenderColorInfo& color) {
			return color.desc.info.samples != raster;
		});
		targets.color_count -= static_cast<uint32_t>(dropped.size());
		if (targets.depth.image_id && targets.depth.desc.info.samples != raster) {
			unmarked[unmarked_count++] = targets.depth.image_id;
			targets.depth              = {};
		}
		auto&      cache = m_context.GetTextureCache();
		const auto kept  = std::span {targets.colors, targets.color_count};
		for (size_t i = 0; i < unmarked_count; i++) {
			const auto id = unmarked[i];
			if (targets.depth.image_id == id ||
			    std::ranges::any_of(kept,
			                        [&](const RenderColorInfo& c) { return c.image_id == id; })) {
				continue;
			}
			cache.GetImage(id).binding.is_target = false;
		}
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(
			    "Warning: dropping attachments whose sample count differs from the raster.\n");
		}
	}

	if (targets.color_count == 0 && !targets.depth.image_id && !state.ps_active) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::PrepareSkip);
		LogFramebufferSkip(draw.Name(), targets.depth, buffer, draw.index_count, 0);
		// Enabled() first: the target list is only built when the report is on.
		if (Common::FrameHoles::Enabled()) {
			Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::NoTargets,
			                                 CollectDrawTargetAddresses(buffer.GetRegisters()));
		}
		return false;
	}
	// KYTY_PSVI_GOLD: a different target set ends a pass; its targets are read back here, before
	// this draw records anything that uses its own.
	if (PsviGold::Window()) PsviGold::Targets(targets);

	return true;
}

static PreparedIndexBuffer PrepareIndexBuffer(CommandBuffer&               buffer,
                                              const DrawIndexBufferSource& source) {
	PreparedIndexBuffer prepared;
	if (source.size == 0) {
		return prepared;
	}
	prepared.type =
	    source.guest_element_size == 4 ? vk::IndexType::eUint32 : vk::IndexType::eUint16;
	if (source.host_data != nullptr) {
		auto& stream = buffer.GetContext().GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		prepared.offset = stream.Copy(source.host_data, source.size, 16);
		prepared.buffer = stream.Handle();
	} else {
		auto [buffer_ptr, offset] =
		    buffer.GetContext().GetBufferCache().ObtainBuffer(source.address, source.size, false);
		prepared.buffer = buffer_ptr->Handle();
		prepared.offset = offset;
	}
	return prepared;
}

static void CommitVertexBuffers(vk::CommandBuffer            vk_buffer,
                                const PreparedVertexBuffers& prepared) {
	if (prepared.count != 0) {
		// Guest descriptor bounds must survive allocation merging in the cache.
		vk_buffer.bindVertexBuffers2(0, prepared.count, prepared.buffers.data(),
		                             prepared.offsets.data(), prepared.sizes.data(), nullptr);
	}
}

static void CommitIndexBuffer(vk::CommandBuffer vk_buffer, const PreparedIndexBuffer& prepared) {
	if (prepared.buffer == nullptr) {
		return;
	}
	vk_buffer.bindIndexBuffer(prepared.buffer, prepared.offset, prepared.type);
}

static void LogDrawStateIfNeeded(const CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawRenderState& state, const DrawTargets& targets,
                                 uint32_t index_type_and_size, const void* index_addr) {
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	if (!draw.indexed && !Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		return;
	}

	static const RenderColorInfo none {};

	const auto& color = targets.color_count != 0 ? targets.colors[0] : none;
	if (state.ps_active) {
		LogDrawTargetState(draw.Name(), color, targets.depth, buffer, state.ps_input_info,
		                   draw.index_count, 0);
	}
	LogDrawInputState(buffer, color, state.vertex_info[0], index_type_and_size, draw.index_count,
	                  index_addr);
}

static void EmitDrawPrimitives(Prospero::PrimitiveType primitive, vk::CommandBuffer vk_buffer,
                               const DrawCallInfo& draw, const DrawEmitInfo& emit) {
	switch (primitive) {
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kPolygon:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPatch:
			if (draw.indexed) {
				vk_buffer.drawIndexed(draw.index_count, draw.instance_count, 0, emit.vertex_offset,
				                      emit.first_instance);
			} else {
				vk_buffer.draw(draw.index_count, draw.instance_count,
				               static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
			}
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			EXIT_NOT_IMPLEMENTED((draw.index_count & 0x3u) != 0);
			for (uint32_t i = 0; i < draw.index_count; i += 4) {
				if (draw.indexed) {
					vk_buffer.drawIndexed(4, draw.instance_count, i, emit.vertex_offset,
					                      emit.first_instance);
				} else {
					vk_buffer.draw(4, draw.instance_count,
					               i + static_cast<uint32_t>(emit.vertex_offset),
					               emit.first_instance);
				}
			}
			break;
		default: EXIT("unknown primitive type: %u\n", static_cast<uint32_t>(primitive));
	}
}

bool RenderExecutor::CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
                                      const DrawEmitInfo& emit, const DrawRenderState& state) {
	if (!buffer.GetRegisters().GetRenderControl().copy_depth_to_color) {
		return false;
	}
	auto& ucfg = buffer.GetUserConfig();
	const auto& hw = buffer.GetRegisters();
	auto&       depth = m_targets.depth;
	auto&       color = m_targets.colors[0];
	EXIT_NOT_IMPLEMENTED(
	    !m_context.GetGraphics().maintenance8_enabled ||
	    !Prospero::IsRectList(ucfg.GetPrimType()) || draw.indexed || draw.index_count != 3 ||
	    draw.instance_count != 1 || emit.vertex_offset != 0 || emit.first_instance != 0 ||
	    m_targets.color_count != 1 || color.target_slot != 0 || !depth.image_id ||
	    color.desc.info.samples != 1 || depth.desc.info.extent.width != color.Extent().width ||
	    depth.desc.info.extent.height != color.Extent().height ||
	    depth.desc.view_info.layer_count != 1 || color.desc.view_info.layer_count != 1 ||
	    hw.GetBlendControl(0).enable || state.ps_input_info.ps_pixel_kill_enable ||
	    state.ps_input_info.ps_depth_export_enable ||
	    state.ps_input_info.ps_sample_mask_export_enable);
	vk::ImageAspectFlags feedback;
	const auto rendering = AcquireRenderTargets(buffer, &color, 1, depth, feedback);
	if (depth.load_clear_aspects) {
		buffer.BeginRendering(rendering);
	}
	auto& cache = m_context.GetTextureCache();
	auto& source = cache.GetImage(depth.image_id);
	auto& destination = cache.GetImage(color.image_id);
	EXIT_NOT_IMPLEMENTED((source.backing.format != vk::Format::eD32Sfloat &&
	                      source.backing.format != vk::Format::eD32SfloatS8Uint) ||
	                     destination.backing.format != vk::Format::eR32Sfloat);
	const auto rect = calc_final_scissor(hw.GetScreenViewport(), hw.GetScanModeControl(),
	                                    {rendering.width, rendering.height}, 0);
	if (rect.right > rect.left && rect.bottom > rect.top) {
		const vk::ImageCopy region {
		    {vk::ImageAspectFlagBits::eDepth, depth.desc.view_info.base_level,
		     depth.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {vk::ImageAspectFlagBits::eColor, color.desc.view_info.base_level,
		     color.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {static_cast<uint32_t>(rect.right - rect.left),
		     static_cast<uint32_t>(rect.bottom - rect.top), 1}};
		buffer.EndRendering();
		const auto command = buffer.Handle();
		const GpuTiming::Region gpu_timing(command, GpuTiming::Category::ImageCopy);
		source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead,
		               {}, command);
		destination.Transit(vk::ImageLayout::eTransferDstOptimal,
		                    vk::AccessFlagBits2::eTransferWrite, {}, command);
		command.copyImage(source.backing.image, UnifiedLayouts::TransferSrc(),
		                  destination.backing.image, UnifiedLayouts::TransferDst(),
		                  1, &region);
	}
	return true;
}

// KYTY_GPU_TIMING_PROBE=<pixel shader hash, hex> (diagnostic, with KYTY_GPU_TIMING=1): logs the
// draws of that program ("[gpu-probe]": counts, indirect records as the CPU sees them at
// recording time, targets, viewport/scissor); KYTY_GPU_TIMING_PROBE_TOP=1 also writes a
// top-of-pipe timestamp right before each such draw (GpuTiming::MarkTop).
static uint64_t GpuTimingProbeHash() {
	static const uint64_t hash = [] {
		const char* value = std::getenv("KYTY_GPU_TIMING_PROBE");
		return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ull;
	}();
	return hash;
}

static bool GpuTimingProbeTop() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_GPU_TIMING_PROBE_TOP");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

static std::atomic<uint32_t> g_gpu_probe_count {0};

void RenderExecutor::ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                         const DrawRenderState& state, const DrawEmitInfo& emit,
                                         const DrawIndexBufferSource& index_source) {
	auto&      ucfg                     = buffer.GetUserConfig();
	const bool primitive_restart_enable = state.primitive_restart_enable;
	if (CopyDepthToColor(buffer, draw, emit, state)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::ConsumedSpecial);
		return;
	}
	// KYTY_SKIP_TAINT: an indirect draw whose records a skipped dispatch was to write reads stale
	// counts; large counts can launch far more groups than the device supports. The draw writes
	// nothing tracked, so nothing new becomes tainted.
	if (SkipTaintEnabled() && !m_skip_taint.Empty() && emit.indirect.address != 0 &&
	    emit.indirect.count != 0) {
		const uint64_t record = draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                                     : sizeof(vk::DrawIndirectCommand);
		const uint64_t size =
		    static_cast<uint64_t>(emit.indirect.count - 1) * emit.indirect.stride + record;
		const auto now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
		                     std::chrono::steady_clock::now().time_since_epoch())
		                     .count());
		if (m_skip_taint.ReadsTainted({{emit.indirect.address, size, true, false}}, now)) {
			static std::atomic<uint32_t> log_count {0};
			if (log_count.fetch_add(1, std::memory_order_relaxed) < 64) {
				LOGF("[skip] indirect draw reads records a skipped dispatch was to write; skipped "
				     "(tainted ranges=%zu)\n",
				     m_skip_taint.Size());
			}
			if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::SkipTaint);
			return;
		}
	}
	const auto  vertex_stages = state.VertexStages();
	const bool  mesh_active   = state.vertex_info[0].stage.module->info.stage == ShaderType::Mesh;
	const bool  mesh_task     = state.vertex_info[0].stage.module->mesh_task;
	const auto& mesh          = state.vertex_info[0].mesh;
	// Indirect mesh draws without a task shader (KYTY_MESH_INDIRECT_GPU).
	const bool  mesh_prepass  = mesh_active && !mesh_task && emit.indirect.address != 0 &&
	                          state.vertex_info[0].indirect_draw && mesh.indirect_buffer;
	EXIT_NOT_IMPLEMENTED(mesh_prepass && emit.indirect.count_address != 0);
	const auto& limits        = m_context.GetGraphics().mesh_shader_properties;
	uint32_t    mesh_groups   = 0;
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(mesh.fast_launch && (draw.indexed || primitive_restart_enable));
		static std::atomic_bool restart_warned = false;
		if (primitive_restart_enable && !restart_warned.exchange(true, std::memory_order_relaxed)) {
			std::printf("Warning: primitive restart is not implemented for mesh shaders; "
			            "continuing draw (primitive=%u indexed=%u)\n",
			            static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed);
		}
		if (mesh.primitives_per_group == 0) {
			EXIT("unsupported mesh draw: primitive=%u indexed=%u restart=%u\n",
			     static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed, primitive_restart_enable);
		}
	}
	if (mesh_task) {
		EXIT_NOT_IMPLEMENTED(emit.indirect.count > std::min(limits.maxTaskWorkGroupCount[0],
		                                                    limits.maxTaskWorkGroupTotalCount));
	} else if (mesh_prepass) {
		if (emit.indirect.count == 0) {
			if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::MeshEmpty);
			return;
		}
	} else if (mesh_active) {
		const auto primitives = mesh.InputPrimitiveCount(draw.index_count);
		if (primitives == 0 || draw.instance_count == 0) {
			if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::MeshEmpty);
			return;
		}
		mesh_groups = (primitives - 1u) / mesh.primitives_per_group + 1u;
		if (mesh_groups > limits.maxMeshWorkGroupCount[0] ||
		    draw.instance_count > limits.maxMeshWorkGroupCount[1] ||
		    static_cast<uint64_t>(mesh_groups) * draw.instance_count >
		        limits.maxMeshWorkGroupTotalCount) {
			EXIT("mesh draw exceeds host workgroup limits: %ux%u\n", mesh_groups,
			     draw.instance_count);
		}
	}

	// Mesh shaders read the original guest indices in whole DWORDs by device address. Their buffer
	// exists before the descriptors bind, so creating it merges no buffer this draw binds.
	uint64_t index_begin = 0;
	uint64_t index_end   = 0;
	if (mesh_active && draw.indexed) {
		const auto size = static_cast<uint64_t>(draw.index_count) * index_source.guest_element_size;
		index_begin     = index_source.address & ~uint64_t {3};
		index_end       = (index_source.address + size + 3u) & ~uint64_t {3};
		(void)m_context.GetBufferCache().FindBuffer(index_begin, index_end - index_begin);
	}
	auto&                            bindings = m_graphics_bindings;
	std::array<PreparedBindings*, 4> descriptor_stages {};
	uint32_t                         stage_count = 0;
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		PrepareBindings(state.vertex_info[i].stage, bindings.vertex[i]);
		descriptor_stages[stage_count++] = &bindings.vertex[i];
	}
	if (state.ps_active) {
		PrepareBindings(state.ps_input_info.stage, bindings.pixel);
		descriptor_stages[stage_count++] = &bindings.pixel;
	}
	const auto stages = std::span {descriptor_stages.data(), stage_count};
	PrepareGraphicsBindings(stages, m_targets);
	PreparedVertexBuffers vertex_bindings;
	PreparedIndexBuffer   index_binding;
	vk::DeviceAddress     mesh_indices = 0;
	if (!mesh_active) {
		AcquireVertexBuffers(buffer, state.vertex_info[0], vertex_bindings);
		index_binding = PrepareIndexBuffer(buffer, index_source);
	} else if (draw.indexed) {
		const auto [indices, offset] =
		    m_context.GetBufferCache().ObtainBuffer(index_begin, index_end - index_begin, false);
		mesh_indices = indices->BufferDeviceAddress() + offset + (index_source.address & 3u);
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	std::pair<Buffer*, uint64_t> count_buffer {};
	// CPU writes in the records are uploaded by commands recorded after a batched pass's position.
	bool records_cpu_written = false;
	if (emit.indirect.address != 0) {
		const auto size = IndirectDrawRecordsSize(
		    emit.indirect.count, emit.indirect.stride,
		    draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                 : sizeof(vk::DrawIndirectCommand));
		auto& buffer_cache = m_context.GetBufferCache();
		records_cpu_written =
		    mesh_prepass && buffer_cache.IsRegionCpuModified(emit.indirect.address, size);
		if (emit.indirect.count_address != 0) {
			EXIT_NOT_IMPLEMENTED(!m_context.GetGraphics().draw_indirect_count_enabled);
			// Discover both ranges first so acquiring the second cannot merge and invalidate the first.
			const auto args_id  = buffer_cache.FindBuffer(emit.indirect.address, size);
			const auto count_id = buffer_cache.FindBuffer(emit.indirect.count_address, sizeof(uint32_t));
			args_buffer  = buffer_cache.ObtainBuffer(emit.indirect.address, size, false, false, args_id);
			count_buffer = buffer_cache.ObtainBuffer(emit.indirect.count_address, sizeof(uint32_t),
			                                         false, false, count_id);
			EXIT_IF((count_buffer.second & 3u) != 0);
		} else {
			args_buffer = buffer_cache.ObtainBuffer(emit.indirect.address, size, false);
		}
		EXIT_IF((args_buffer.second & 3u) != 0);
	}
	// KYTY_GPU_TIMING_PROBE: the first indirect record and the count as the CPU sees them now
	// (only from memory the GPU has not written: reading such pages could fault into a readback).
	const uint64_t probe_ps_hash =
	    state.ps_active && state.ps_input_info.stage.module != nullptr
	        ? state.ps_input_info.stage.module->info.shader_hash : 0;
	const bool probe = GpuTimingProbeHash() != 0 && probe_ps_hash == GpuTimingProbeHash();
	std::array<uint32_t, 5> probe_args {};
	int                     probe_args_state = 0; // 0 none, 1 read, 2 GPU-written
	uint32_t                probe_count      = UINT32_MAX;
	if (probe && emit.indirect.address != 0) {
		auto&      cache = m_context.GetBufferCache();
		const auto bytes = draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                                : sizeof(vk::DrawIndirectCommand);
		if (cache.IsRegionGpuModified(emit.indirect.address, bytes)) {
			probe_args_state = 2;
		} else {
			std::memcpy(probe_args.data(), reinterpret_cast<const void*>(emit.indirect.address), bytes);
			probe_args_state = 1;
		}
		if (emit.indirect.count_address != 0 &&
		    !cache.IsRegionGpuModified(emit.indirect.count_address, sizeof(uint32_t))) {
			std::memcpy(&probe_count, reinterpret_cast<const void*>(emit.indirect.count_address),
			            sizeof(uint32_t));
		}
	}
	vk::PipelineStageFlags shader_write_stages = {};
	for (const auto& stage: vertex_stages) {
		if (HasShaderBufferWrites(stage.stage)) {
			shader_write_stages |= ShaderPipelineStages(NativeShaderStage(stage.logical_stage));
		}
	}
	if (state.ps_active && HasShaderBufferWrites(state.ps_input_info.stage)) {
		shader_write_stages |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	// KYTY_ASYNC_PIPELINES (after bloodborne_pc, deadinside28 / Supermedo, GPL-2.0: geometry
	// may go without its pipeline for a frame; full-screen passes wait, since skipping them
	// left whole frames grey). Draws whose output later work reads in ways a missing frame
	// would break wait too: depth or stencil writers (shadow maps, depth pre-passes) and
	// draws whose shaders write memory. Dispatches always wait (renderCompute.cpp).
	const int  async_mode = PipelineCache::AsyncPipelineMode();
	const bool full_screen =
	    Prospero::IsRectList(ucfg.GetPrimType()) ||
	    (emit.indirect.address == 0 && draw.instance_count <= 1 && draw.index_count <= 6);
	const bool depth_writes =
	    static_cast<bool>(m_targets.depth.image_id) &&
	    static_cast<bool>(m_targets.depth.AttachmentWriteAspects());
	// state.deferrable (KYTY_DEFER_NEW_TARGETS, off by default) deliberately lets depth writers
	// into targets not seen redrawn be skipped during a presented-frame stall in mode 1: an opt-in
	// trade of possible depth/shadow holes for not stalling (see GetGraphicsPrograms). Full-screen
	// and shader-write draws stay protected; the shared decision encodes both exclusions.
	const auto decision = Common::CompilePause::DecideDrawSkip(
	    {async_mode, full_screen, shader_write_stages != vk::PipelineStageFlags {}, depth_writes,
	     state.deferrable});
	bool skippable = decision.skippable;
	// Counted only for the draws the switch made skippable (depth writers in mode 1).
	const bool deferred_by_switch = decision.deferred_by_switch;
	// KYTY_ASYNC_PIPELINES=3 (after simnJS e8d094827, "compile the pipelines of UI, layer and
	// small draws without skipping them"): mode 1, but a draw the game may make only once into a
	// cached layer is never skipped, since it would be lost for good: draws of pipelines of at
	// most 12000 SPIR-V words in all (a few milliseconds of driver time), draws without depth test
	// or write whose vertex stages total at most 8000 words (UI and 2D layers), draws whose color
	// targets are all at most 1024 pixels wide and high (glyph atlases, cached layers), draws to a
	// linear image (the CPU reads those back) and draws a guest occlusion query counts. A draw
	// that finds its pipeline compiling waits up to 20 ms for it once before it is skipped.
	if (skippable && async_mode == 3) {
		const auto& dc           = buffer.GetRegisters().GetDepthControl();
		size_t      vertex_words = 0;
		for (const auto& stage: vertex_stages) {
			if (stage.stage.module != nullptr) vertex_words += stage.stage.module->spirv_words;
		}
		const size_t pixel_words = state.ps_active && state.ps_input_info.stage.module != nullptr
		                               ? state.ps_input_info.stage.module->spirv_words
		                               : 0;
		const bool depth_used = static_cast<bool>(m_targets.depth.image_id) &&
		                        (dc.z_enable || dc.z_write_enable);
		bool small_targets = m_targets.color_count != 0;
		bool linear        = static_cast<bool>(m_targets.depth.image_id) &&
		              !m_targets.depth.desc.info.IsTiled();
		for (uint32_t i = 0; i < m_targets.color_count; i++) {
			const auto& extent = m_targets.colors[i].desc.info.extent;
			small_targets      = small_targets && extent.width <= 1024 && extent.height <= 1024;
			linear             = linear || !m_targets.colors[i].desc.info.IsTiled();
		}
		if (vertex_words + pixel_words <= 12000 || (!depth_used && vertex_words <= 8000) ||
		    small_targets || linear) {
			skippable = false;
		}
	}
	// A draw that waits may start with an unoptimized pipeline (KYTY_FAST_PIPELINES).
	auto& pipeline = m_context.GetPipelineCache().GetGraphicsPipeline(buffer, state, m_targets,
	                                                                  false, !skippable);
	vk::ImageAspectFlags feedback_aspects;
	const auto rendering = AcquireRenderTargets(buffer, m_targets.colors, m_targets.color_count,
	                                            m_targets.depth, feedback_aspects, stages);
	vk::DeviceAddress task_params = 0;
	MeshTaskParams    mesh_params {};
	if (mesh_task || mesh_prepass) {
		const MeshTaskParams params {
		    .records        = args_buffer.first->BufferDeviceAddress() + args_buffer.second,
		    .index_address  = mesh_indices,
		    .stride         = emit.indirect.stride,
		    .index_size     = index_source.guest_element_size,
		    .index_limit    = draw.index_count,
		    .primitive_size = mesh.InputPrimitiveSize(),
		    .group_step     = mesh.primitives_per_group * mesh.InputPrimitiveStep(),
		    .max_groups     = limits.maxMeshWorkGroupCount[0],
		    .max_instances  = limits.maxMeshWorkGroupCount[1],
		    .max_total      = limits.maxMeshWorkGroupTotalCount,
		};
		mesh_params = params;
		if (mesh_task) {
			auto& stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
			task_params  = stream.BufferDeviceAddress() + stream.Copy(&params, sizeof(params), 8);
		}
	}

	// Resource preparation above may synchronously finish and restart the scheduler. From this
	// point onward, every operation targets the current command buffer and cannot touch guest
	// memory.
	auto vk_buffer = buffer.Handle();
	MeshIndirectPrepass::Result mesh_slots {};
	const bool                  mesh_batch = mesh_prepass && MeshIndirectPrepass::BatchEnabled();
	if (mesh_prepass) {
		auto& prepass = GetMeshIndirectPrepass(m_context);
		const auto* params = &mesh_params;
		const MeshIndirectJob job {.records        = params->records,
		                           .index_address  = params->index_address,
		                           .stride         = params->stride,
		                           .index_size     = params->index_size,
		                           .index_limit    = params->index_limit,
		                           .primitive_size = params->primitive_size,
		                           .group_step     = params->group_step,
		                           .max_groups     = params->max_groups,
		                           .max_instances  = params->max_instances,
		                           .max_total      = params->max_total,
		                           .count          = emit.indirect.count};
		if (!mesh_batch ||
		    !prepass.CanJoin(buffer.StateHandle(), buffer.RenderingInstance(), records_cpu_written)) {
			buffer.EndRendering();
			prepass.OpenBatch();
			if (mesh_batch) {
				// The pass goes to the end of the buffer so far, recorded when it is submitted.
				m_context.GetCommandScheduler().Split(prepass.BatchTail());
				vk_buffer = buffer.Handle();
			}
		}
		mesh_slots = prepass.AddJob(job);
		if (!mesh_batch) {
			prepass.RecordNow(vk_buffer);
		}
		Common::PerfSummary::Add(Common::PerfSummary::Counter::MeshIndGpuDraws);
		Common::PerfSummary::Add(Common::PerfSummary::Counter::MeshIndGpuRecords,
		                         emit.indirect.count);
	}
	if (!mesh_active) {
		CommitVertexBuffers(vk_buffer, vertex_bindings);
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eGraphics, pipeline, stages);
	if (!mesh_active) {
		CommitIndexBuffer(vk_buffer, index_binding);
	}
	using ShaderRecompiler::IR::PushData;
	if (mesh_active) {
		std::array<uint32_t, PushData::MeshDrawDwordCount> draw_data {};
		if (mesh_task) {
			draw_data[0] = static_cast<uint32_t>(task_params);
			draw_data[1] = static_cast<uint32_t>(task_params >> 32u);
		} else if (mesh_prepass) {
			// The draw of each record pushes its own slot (below).
			const auto parameters = mesh_slots.address + MeshIndirectPrepass::ParameterOffset;
			draw_data[0]          = static_cast<uint32_t>(parameters);
			draw_data[1]          = static_cast<uint32_t>(parameters >> 32u);
		} else {
			draw_data = {draw.index_count,
			             static_cast<uint32_t>(emit.vertex_offset),
			             index_source.guest_element_size,
			             static_cast<uint32_t>(mesh_indices),
			             static_cast<uint32_t>(mesh_indices >> 32u)};
		}
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(draw_data), draw_data.data());
	}
	if (state.ps_input_info.object_primitive_id) {
		const auto object_id = buffer.GetUserConfig().GetObjectId();
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::ObjectIdDword * sizeof(uint32_t), sizeof(object_id), &object_id);
	}
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::UserClipPlaneDword * sizeof(uint32_t),
		                        std::bit_width(planes) * 4u * sizeof(uint32_t),
		                        buffer.GetRegisters().GetUserClipPlanes().data());
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	UpdateGraphicsDynamicState(buffer, dynamic_state, vertex_stages.back(), m_targets.depth,
	                           rendering);
	dynamic_state.SetAttachmentFeedbackLoopAspects(feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);

	if (shader_write_stages) {
		// As for dispatches, buffer writes wait for earlier accesses to the memory.
		buffer.EndRendering();
		ShaderWriteHazardBarrier(vk_buffer, shader_write_stages);
	}
	buffer.BeginRendering(rendering);
	if (mesh_prepass) {
		GetMeshIndirectPrepass(m_context).NoteDrawn(buffer.StateHandle(), buffer.RenderingInstance());
	}
	auto&         occlusion_queries = m_context.GetOcclusionQueries();
	const int32_t occlusion_query   = occlusion_queries.Begin(vk_buffer);
	// KYTY_ASYNC_PIPELINES=3: a skipped draw would count no samples.
	if (async_mode == 3 && occlusion_query >= 0) skippable = false;
	const auto&    last_vertex = vertex_stages.back().stage;
	const uint64_t vs_hash = last_vertex.module != nullptr ? last_vertex.module->info.shader_hash : 0;
	const uint64_t ps_hash = state.ps_active && state.ps_input_info.stage.module != nullptr
	                             ? state.ps_input_info.stage.module->info.shader_hash
	                             : 0;
	if (const auto frame = m_context.GetGpu().GetFrameNum(); ShaderTrace::Active(frame)) {
		std::string stages;
		for (const auto& stage: vertex_stages) {
			if (stage.stage.module != nullptr) {
				stages += fmt::format("{}=0x{:016x} ",
				                      ShaderTrace::StageName(static_cast<int>(stage.logical_stage)),
				                      stage.stage.module->info.shader_hash);
			}
		}
		LOGF("TRACE f=%" PRIu64 " n=%u D %sps=0x%016" PRIx64 " %s idx=%u inst=%u indirect=%u "
		     "mesh_groups=%u task=%d prim=%u colors=%u depth=%d\n",
		     frame, ShaderTrace::NextSeq(), stages.c_str(), ps_hash, draw.Name(),
		     draw.index_count, draw.instance_count, emit.indirect.count, mesh_groups,
		     mesh_task ? 1 : 0, static_cast<uint32_t>(ucfg.GetPrimType()), m_targets.color_count,
		     static_cast<bool>(m_targets.depth.image_id) ? 1 : 0);
		// With KYTY_DUMP_CS_ADDR ranges: the resources of every vertex stage that binds one, to
		// replay the stage offline on dumped buffers.
		for (uint32_t i = 0; i < vertex_stages.size() && !ShaderTrace::WatchRanges().empty(); i++) {
			const auto& sources = bindings.vertex[i].buffer_sources;
			bool        hit     = false;
			std::string ranges;
			for (const auto& source: sources) {
				hit = hit || ShaderTrace::Watched(source.address, source.size);
				ranges += fmt::format(" {:x}+{:x}", source.address, source.size);
			}
			if (i == 0 && !mesh_active) {
				const auto& input = state.vertex_info[0];
				for (int v = 0; v < input.buffers_num; v++) {
					const auto size = VertexBufferDescriptorSize(v, input);
					hit = hit || (size != 0 && ShaderTrace::Watched(input.buffers[v].addr, size));
					ranges += fmt::format(" vb{}={:x}+{:x}", v, input.buffers[v].addr, size);
				}
			}
			const auto* res = vertex_stages[i].stage.resources;
			if (!hit || res == nullptr) continue;
			std::string text = fmt::format("TRACE-RES f={} stage={} hash=0x{:016x} idx_addr=0x{:x} idx_size={} "
			                               "vertex_offset={} first_instance={}\nTRACE-RES B{}\nTRACE-RES U",
			                               frame, i, vertex_stages[i].stage.module->info.shader_hash,
			                               index_source.address, index_source.guest_element_size,
			                               emit.vertex_offset, emit.first_instance, ranges);
			for (auto u: res->user_data) text += fmt::format(" {:08x}", u);
			text += "\nTRACE-RES F";
			for (auto u: res->flattened_srt) text += fmt::format(" {:08x}", u);
			for (size_t b = 0; b < res->buffers.size(); b++) {
				text += fmt::format("\nTRACE-RES V {}", b);
				for (uint32_t w = 0; w < res->buffers[b].dword_count; w++)
					text += fmt::format(" {:08x}", res->buffers[b].dwords[w]);
			}
			LOGF("%s\n", text.c_str());
		}
	}
	if (probe) {
		const auto n = g_gpu_probe_count.fetch_add(1, std::memory_order_relaxed);
		if (n < 40 || n % 25 == 0) {
			const auto& regs = buffer.GetRegisters();
			const auto& vp0  = regs.GetScreenViewport().viewports[0];
			const auto& bc   = regs.GetBlendControl(0);
			std::string targets;
			for (uint32_t i = 0; i < m_targets.color_count; i++) {
				const auto& c = m_targets.colors[i];
				const auto  e = c.Extent();
				targets += fmt::format(" c{}={}x{}(img {}x{}x{} mip{} layer{} samples{})", i, e.width,
				                       e.height, c.desc.info.extent.width, c.desc.info.extent.height,
				                       c.desc.info.extent.depth, c.guest_mip_level,
				                       c.guest_array_layer, c.desc.info.samples);
			}
			if (m_targets.depth.image_id) {
				targets += fmt::format(" depth={}x{}", m_targets.depth.desc.info.extent.width,
				                       m_targets.depth.desc.info.extent.height);
			}
			LOGF("[gpu-probe] #%u f=%" PRIu64 " ps=0x%016" PRIx64 " vs=0x%016" PRIx64
			     " indexed=%d index_count=%u instance_count=%u indirect=0x%" PRIx64
			     " max_count=%u stride=%u count_addr=0x%" PRIx64 " cpu_count=%u args_%s=[%u %u %u %u %u]"
			     " mesh=%d/%d/%d prim=%u render=%ux%ux%u colors=%u%s feedback=0x%x"
			     " viewport=(%.1f,%.1f %.1fx%.1f) blend0=%d src=%u dst=%u split=%d\n",
			     n, m_context.GetGpu().GetFrameNum(), ps_hash, vs_hash, draw.indexed ? 1 : 0,
			     draw.index_count, draw.instance_count, emit.indirect.address, emit.indirect.count,
			     emit.indirect.stride, emit.indirect.count_address, probe_count,
			     probe_args_state == 0 ? "none" : probe_args_state == 1 ? "cpu" : "gpuwritten",
			     probe_args[0], probe_args[1], probe_args[2], probe_args[3], probe_args[4],
			     mesh_task ? 1 : 0, mesh_prepass ? 1 : 0, mesh_active ? 1 : 0,
			     static_cast<uint32_t>(ucfg.GetPrimType()), rendering.width, rendering.height,
			     rendering.num_layers, m_targets.color_count, targets.c_str(),
			     static_cast<uint32_t>(static_cast<vk::ImageAspectFlags::MaskType>(feedback_aspects)),
			     vp0.xoffset - vp0.xscale, vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f,
			     vp0.yscale * 2.0f, bc.enable ? 1 : 0, bc.color_srcblend, bc.color_destblend,
			     pipeline.pipeline ? 0 : 1);
		}
	}
	const bool probe_top = probe && GpuTimingProbeTop();
	auto* const    graphics = &m_context.GetGraphics();
	const auto record = [=, &occlusion_queries, primitive = ucfg.GetPrimType(),
	                     push_layout = pipeline.pipeline_layout, push_stages = pipeline.push_stages,
	                     args   = args_buffer.first != nullptr ? args_buffer.first->Handle()
	                                                           : vk::Buffer {},
	                     offset = args_buffer.second,
	                     count  = count_buffer.first != nullptr ? count_buffer.first->Handle()
	                                                          : vk::Buffer {},
	                     count_offset = count_buffer.second](vk::CommandBuffer command,
	                                                        vk::Pipeline      handle) {
		command.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
		if (probe_top) {
			GpuTiming::MarkTop(command, ps_hash);
		}
		const GpuTiming::Region timing(command, GpuTiming::Category::GuestDraw,
		                               ps_hash != 0 ? ps_hash : vs_hash);
		const auto crumb = GpuBreadcrumbs::Begin(*graphics, command, 'D', vs_hash, ps_hash);
		if (mesh_task) {
			command.drawMeshTasksEXT(emit.indirect.count, 1, 1);
		} else if (mesh_prepass) {
			for (uint32_t i = 0; i < emit.indirect.count; i++) {
				const uint64_t offset = mesh_slots.offset + i * MeshIndirectPrepass::SlotBytes;
				const vk::DeviceAddress parameters = mesh_slots.address +
				                                     i * MeshIndirectPrepass::SlotBytes +
				                                     MeshIndirectPrepass::ParameterOffset;
				command.pushConstants(push_layout, push_stages, 0, sizeof(parameters), &parameters);
				command.drawMeshTasksIndirectEXT(mesh_slots.buffer, offset, 1,
				                                 MeshIndirectPrepass::SlotBytes);
			}
		} else if (mesh_active) {
			command.drawMeshTasksEXT(mesh_groups, draw.instance_count, 1);
		} else if (!args) {
			EmitDrawPrimitives(primitive, command, draw, emit);
		} else if (count) {
			if (draw.indexed) {
				command.drawIndexedIndirectCount(args, offset, count, count_offset,
				                                 emit.indirect.count, emit.indirect.stride);
			} else {
				command.drawIndirectCount(args, offset, count, count_offset, emit.indirect.count,
				                          emit.indirect.stride);
			}
		} else if (draw.indexed) {
			command.drawIndexedIndirect(args, offset, emit.indirect.count, emit.indirect.stride);
		} else {
			command.drawIndirect(args, offset, emit.indirect.count, emit.indirect.stride);
		}
		GpuBreadcrumbs::End(*graphics, command, crumb);
		occlusion_queries.End(command, occlusion_query);
	};
	if (PsviOracle::On()) {
		PsviOracle::SetStatus(!pipeline.pipeline && skippable ? PsviOracle::AsyncSkip
		                                                      : PsviOracle::Executed);
	}
	if (!pipeline.pipeline && skippable && async_mode == 3) {
		PipelineCache::GraceWait(pipeline, std::chrono::milliseconds {20});
	}
	if (pipeline.pipeline) {
		record(vk_buffer, pipeline.pipeline);
	} else {
		m_context.GetCommandScheduler().Split(
		    [this, record, skippable, stall_deferrable = deferred_by_switch, &occlusion_queries,
		     occlusion_query, pending = pipeline.Pending()](vk::CommandBuffer command) {
			    if (skippable && !pending.Ready()) {
				    occlusion_queries.End(command, occlusion_query);
				    PipelineCache::NoteSkippedDraw();
				    Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::PipelineBuilding);
				    if (stall_deferrable) {
					    m_context.GetPipelineCache().NoteDeferredNewTarget();
				    }
			    } else {
				    record(command, pending.Get());
			    }
			    command.endRendering();
		    });
		vk_buffer = buffer.Handle();
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::Draws);
	m_context.GetBufferCache().RecordPendingWrites();
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);

	if (shader_write_stages) {
		buffer.EndRendering();
		ShaderWriteBarrier(vk_buffer, shader_write_stages);
	}
	m_context.GetBufferCache().FlushIfRequested();
}

// Vulkan offsets for a prepared draw, or nullopt when its indirect records need the CPU:
// quad-list draws for counts, tessellation draws for the index/SGPR prolog and mesh draws without
// room for the task payload. Indirect records carry their own offsets.
static std::optional<DrawEmitInfo> ResolveDrawEmit(const HW::UserConfig&        ucfg,
                                                   const ShaderVertexInputInfo& vs,
                                                   DrawOffsetSource             source,
                                                   int32_t                      first_vertex,
                                                   uint32_t                     first_instance,
                                                   const DrawIndirectArgs&      indirect) {
	if ((indirect.address != 0 || source == DrawOffsetSource::IndirectArgs) &&
	    ucfg.GetIndexOffset() != 0) {
		static std::once_flag warning_once;
		std::call_once(warning_once, [&] {
			Log::WriteToConsoleAndLog(fmt::format(
			    "GPU: indirect draw ignores GE_INDX_OFFSET=0x{:08x}; geometry may be incorrect.\n",
			    ucfg.GetIndexOffset()));
		});
	}
	if (indirect.address != 0) {
		if (!vs.indirect_draw ||
		    ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy ||
		    vs.indirect_offsets != indirect.offsets ||
		    (indirect.count_address != 0 && vs.stage.module != nullptr &&
		     vs.stage.module->info.stage == ShaderType::Mesh)) {
			return std::nullopt;
		}
		return DrawEmitInfo {.indirect = indirect};
	}
	if (source == DrawOffsetSource::IndirectArgs) {
		// Native fetches consume the patched SGPRs; rewritten fetches need Vulkan offsets.
		return vs.has_dynamic_vertex_fetch ? DrawEmitInfo {first_vertex, first_instance} : DrawEmitInfo {};
	}
	const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vs);
	return DrawEmitInfo {vertex_offset + first_vertex, instance_offset};
}

bool RenderExecutor::DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().StartOperation();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	DrainSkippedDispatches(buffer);
	if (PsviOracle::On()) {
		PsviOracle::HostOp(args.index_count, args.instance_count,
		                   reinterpret_cast<uint64_t>(args.index_addr));
	}
	if (args.index_count == 0 || (args.instance_count == 0 && args.indirect.address == 0)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::ZeroWork);
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::ConsumedSpecial);
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullShader);
		if (Common::FrameHoles::Enabled()) {
			Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::NullShader,
			                                 CollectDrawTargetAddresses(buffer.GetRegisters()));
		}
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndex():Shader:\n");
		uc_print("GraphicsRenderDrawIndex():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndex():Parameters:\n"
		     "\t index_type_and_size = 0x%08" PRIx32 "\n"
		     "\t index_count         = 0x%08" PRIx32 "\n"
		     "\t index_addr          = 0x%016" PRIx64 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t base_vertex         = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.index_type_and_size, args.index_count,
		     reinterpret_cast<uint64_t>(args.index_addr), args.instance_count,
		     static_cast<uint32_t>(args.base_vertex), args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	DrawRenderState state {.indirect_offsets = args.indirect.offsets,
	                       .indirect_draw    = args.indirect.address != 0};
	if (!GetDrawTopology(ucfg, state.topology)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NoTopology);
		return true;
	}

	DrawIndexBufferSource index_source {};
	index_source.address = reinterpret_cast<uint64_t>(args.index_addr);
	switch (static_cast<Prospero::IndexType>(args.index_type_and_size)) {
		case Prospero::IndexType::kIndex16: index_source.guest_element_size = 2; break;
		case Prospero::IndexType::kIndex32: index_source.guest_element_size = 4; break;
		case Prospero::IndexType::kIndex8: index_source.guest_element_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", args.index_type_and_size);
	}
	index_source.size = static_cast<uint64_t>(args.index_count) * index_source.guest_element_size;
	state.primitive_restart_enable = ResolvePrimitiveRestart(buffer, index_source);

	std::vector<uint16_t> expanded_indices;
	if (index_source.guest_element_size == 1) {
		EXIT_NOT_IMPLEMENTED(args.index_addr == nullptr);
		const auto* src = static_cast<const uint8_t*>(args.index_addr);
		expanded_indices.resize(args.index_count);
		for (uint32_t i = 0; i < args.index_count; i++) {
			expanded_indices[i] =
			    state.primitive_restart_enable && src[i] == 0xffu ? 0xffffu : src[i];
		}
		index_source.host_data = expanded_indices.data();
		index_source.size      = expanded_indices.size() * sizeof(uint16_t);
	}

	const DrawCallInfo draw {true, args.index_count, args.instance_count};
	if (!PrepareDrawRenderState(buffer, draw, state)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::PrepareSkip);
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, args.index_type_and_size, args.index_addr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  args.base_vertex, args.first_instance, args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, index_source);
	} else if (PsviOracle::On()) {
		PsviOracle::SetStatus(PsviOracle::NoEmit);
	}
	ResetBindings();
	return emit.has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool RenderExecutor::DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().StartOperation();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	DrainSkippedDispatches(buffer);
	if (PsviOracle::On()) PsviOracle::HostOp(args.vertex_count, args.instance_count, 0);
	if (args.indirect.address == 0 && (args.vertex_count == 0 || args.instance_count == 0)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::ZeroWork);
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::ConsumedSpecial);
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NullShader);
		if (Common::FrameHoles::Enabled()) {
			Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::NullShader,
			                                 CollectDrawTargetAddresses(buffer.GetRegisters()));
		}
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndexAuto():Shader:\n");
		uc_print("GraphicsRenderDrawIndexAuto():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndexAuto():Parameters:\n"
		     "\t vertex_count        = 0x%08" PRIx32 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t first_vertex        = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.vertex_count, args.instance_count, args.first_vertex, args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	const DrawCallInfo draw {false, args.vertex_count, args.instance_count};

	DrawRenderState state {.indirect_offsets = args.indirect.offsets,
	                       .indirect_draw    = args.indirect.address != 0};
	if (!GetDrawTopology(ucfg, state.topology)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::NoTopology);
		ResetBindings();
		return true;
	}
	if (!PrepareDrawRenderState(buffer, draw, state)) {
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::PrepareSkip);
		ResetBindings();
		return true;
	}

	const bool rect_list = Prospero::IsRectList(ucfg.GetPrimType());
	if (rect_list && state.vertex_info[0].buffers_num == 0 &&
	    state.vertex_info[0].stage.module->info.param_export_mask == 0 &&
	    state.ps_input_info.input_num != 0) {
		if (graphics_debug_dump_enabled()) {
			LOGF("DrawIndexAuto: skipping rect-list draw with no VS param exports and PS inputs: "
			     "ps_inputs=%u ps=0x%016" PRIx64 " es=0x%016" PRIx64 " gs=0x%016" PRIx64 "\n",
			     state.ps_input_info.input_num, sh_ctx.GetPs().ps_regs.data_addr,
			     sh_ctx.GetVs().es_regs.data_addr, sh_ctx.GetVs().gs_regs.data_addr);
		}
		// Enabled() first: the target list is only built when the report is on.
		if (PsviOracle::On()) PsviOracle::SetStatus(PsviOracle::RectNoExports);
		if (Common::FrameHoles::Enabled()) {
			Common::FrameHoles::NoteDrawSkip(Common::FrameHoles::DrawSkipReason::RectNoExports,
			                                 CollectDrawTargetAddresses(buffer.GetRegisters()));
		}
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, 0, nullptr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  static_cast<int32_t>(args.first_vertex), args.first_instance,
	                                  args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, {});
	} else if (PsviOracle::On()) {
		PsviOracle::SetStatus(PsviOracle::NoEmit);
	}
	ResetBindings();
	return emit.has_value();
}

bool RenderExecutor::ResolveColorTargets(CommandBuffer& buffer) {
	const auto& hw = buffer.GetRegisters();
	if (hw.GetColorControl().mode != 3) {
		return false;
	}

	const auto& src_rt = hw.GetRenderTarget(0);
	const auto& dst_rt = hw.GetRenderTarget(1);
	if (src_rt.base.addr == 0 || dst_rt.base.addr == 0) {
		return false;
	}

	RenderColorInfo src {};
	RenderColorInfo dst {};
	ResolveRenderColorTarget(buffer, src, 0, true, true);
	ResolveRenderColorTarget(buffer, dst, 1, true, true);
	if (src.desc.info.data.address == dst.desc.info.data.address &&
	    src.guest_mip_level == dst.guest_mip_level &&
	    src.guest_array_layer == dst.guest_array_layer) {
		return true;
	}

	auto& cache = m_context.GetTextureCache();
	cache.MarkGpuWritten(dst.image_id);
	auto& source      = cache.GetImage(src.image_id);
	auto& destination = cache.GetImage(dst.image_id);
	destination.Resolve(source,
	                    {src.desc.view_info.base_level, 1, src.desc.view_info.base_layer, 1},
	                    {dst.desc.view_info.base_level, 1, dst.desc.view_info.base_layer, 1});
	return true;
}

} // namespace Libs::Graphics
