// C ABI of the shader translator (kyty_shader.h). Thin wrappers over the translator's C++ API as
// the emulator's pipeline cache calls it (pipelineSerialization.cpp TranslateRecipe, pipelineCache.cpp
// Materialize/CompileModule, WarmUp/DecodeRecord, OpenRecipes); no translator source is changed.

#include "graphics/shader_capi/kyty_shader.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/shaderStoreFailureCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderStoreFormat.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/shader.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <csetjmp>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <xxhash.h>
#include <zstd.h>

#if defined(__linux__) || defined(__APPLE__)
#include <csignal>
#if defined(__linux__)
#include <ucontext.h>
#else
#include <sys/ucontext.h>
#endif
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Common {
extern thread_local std::jmp_buf* g_dbg_recover;
} // namespace Common

namespace {

using namespace Libs::Graphics;
namespace IR    = Libs::Graphics::ShaderRecompiler::IR;
namespace Spirv = Libs::Graphics::ShaderRecompiler::Spirv;
namespace Store = Libs::Graphics::ShaderStore;

// ----------------------------------------------------------------------------------------------
// Layout checks between the C structs and the translator's types.

static_assert(sizeof(kyty_shader_descriptor) == sizeof(IR::DescriptorValue) &&
              offsetof(kyty_shader_descriptor, dword_count) ==
                  offsetof(IR::DescriptorValue, dword_count) &&
              std::is_standard_layout_v<IR::DescriptorValue>);
static_assert(sizeof(std::array<uint32_t, 2>) == 2 * sizeof(uint32_t));
static_assert(static_cast<int>(ShaderType::Compute) == KYTY_SHADER_STAGE_COMPUTE &&
              static_cast<int>(ShaderType::TessellationEvaluation) ==
                  KYTY_SHADER_STAGE_TESSELLATION_EVALUATION);
static_assert(static_cast<uint32_t>(IR::DescriptorBindingKind::Count) ==
              KYTY_SHADER_BINDING_KIND_COUNT);
static_assert(static_cast<int>(Spirv::FloatMinMax::Exact) == KYTY_SHADER_FLOAT_MIN_MAX_EXACT);

// ----------------------------------------------------------------------------------------------
// Errors

void SetError(kyty_shader_error* error, kyty_shader_status code, const char* format, ...) {
	if (error == nullptr) return;
	error->code = code;
	va_list args;
	va_start(args, format);
	std::vsnprintf(error->message, sizeof(error->message), format, args);
	va_end(args);
}

kyty_shader_status Fail(kyty_shader_error* error, kyty_shader_status code, const char* text) {
	SetError(error, code, "%s", text);
	return code;
}

void EnsureInit() {
	static std::once_flag once;
	std::call_once(once, [] {
		// Walks under a per-thread WalkScratch need walkers that capture load values (WalkSrt);
		// walker code only, the SPIR-V and plan bytes do not depend on it.
		IR::SetSrtWalkerValueCapture(true);
	});
}

// Runs body with the translator's fatal errors turned into a status (Common::g_dbg_recover, as
// the emulator's translations ahead and recipe replays do). What body held when the error struck
// leaks: no destructor between the failure and this frame runs.
template <class Body> kyty_shader_status Guarded(kyty_shader_error* error, Body&& body) {
	EnsureInit();
	if (error != nullptr) {
		error->code       = KYTY_SHADER_OK;
		error->message[0] = 0;
	}
	std::jmp_buf* const         previous = Common::g_dbg_recover;
	std::jmp_buf                recover;
	volatile kyty_shader_status status = KYTY_SHADER_OK;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		status                = body();
		Common::g_dbg_recover = previous;
	} else {
		Common::g_dbg_recover = previous;
		const auto& fatal     = Common::LastFatalDiagnostic();
		SetError(error, KYTY_SHADER_ERROR_TRANSLATOR_FATAL, "%s (%s:%d)", fatal.text, fatal.file,
		         fatal.line);
		status = KYTY_SHADER_ERROR_TRANSLATOR_FATAL;
	}
	return status;
}

// ----------------------------------------------------------------------------------------------
// Conversions

Spirv::Profile ToProfile(const kyty_shader_host_profile& p) {
	Spirv::Profile profile;
	profile.maintenance8              = p.maintenance8 != 0;
	profile.float_min_max             = static_cast<Spirv::FloatMinMax>(p.float_min_max);
	profile.device_clock_period_ps    = p.device_clock_period_ps;
	profile.robust_buffer_access      = p.robust_buffer_access != 0;
	profile.r8_srgb_views             = p.r8_srgb_views != 0;
	profile.r8g8_srgb_views           = p.r8g8_srgb_views != 0;
	profile.relaxed_float             = p.relaxed_float != 0;
	profile.ray_query                 = p.ray_query != 0;
	profile.compute_derivative_quads  = p.compute_derivative_quads != 0;
	profile.compute_derivative_linear = p.compute_derivative_linear != 0;
	profile.lds_lane_sync             = p.lds_lane_sync != 0;
	profile.image_heap_capacity       = p.image_heap_capacity;
	return profile;
}

kyty_shader_host_profile FromProfile(const Spirv::Profile& profile) {
	kyty_shader_host_profile p {};
	p.struct_size               = sizeof(p);
	p.maintenance8              = profile.maintenance8;
	p.float_min_max             = static_cast<uint8_t>(profile.float_min_max);
	p.device_clock_period_ps    = profile.device_clock_period_ps;
	p.robust_buffer_access      = profile.robust_buffer_access;
	p.r8_srgb_views             = profile.r8_srgb_views;
	p.r8g8_srgb_views           = profile.r8g8_srgb_views;
	p.relaxed_float             = profile.relaxed_float;
	p.ray_query                 = profile.ray_query;
	p.compute_derivative_quads  = profile.compute_derivative_quads;
	p.compute_derivative_linear = profile.compute_derivative_linear;
	p.lds_lane_sync             = profile.lds_lane_sync;
	p.image_heap_capacity       = profile.image_heap_capacity;
	return p;
}

bool SameProfile(const Spirv::Profile& a, const Spirv::Profile& b) {
	IR::Writer left, right;
	IR::IoAll(left, a);
	IR::IoAll(right, b);
	return left.bytes == right.bytes;
}

bool ValidStage(uint32_t stage) {
	return stage >= KYTY_SHADER_STAGE_VERTEX && stage <= KYTY_SHADER_STAGE_TESSELLATION_EVALUATION;
}

size_t InputInfoSize(ShaderType stage) {
	return stage == ShaderType::Pixel     ? sizeof(ShaderPixelInputInfo)
	       : stage == ShaderType::Compute ? sizeof(ShaderComputeInputInfo)
	                                      : sizeof(ShaderVertexInputInfo);
}

// PipelineCache::ProgramKey's fields, for IoKey.
struct KeyFields {
	ShaderType            stage           = ShaderType::Unknown;
	uint64_t              hash            = 0;
	uint32_t              user_data_count = 0;
	std::vector<uint32_t> static_state;
	bool operator==(const KeyFields&) const = default;
};

KeyFields ToKey(const kyty_shader_program_key& key) {
	KeyFields fields {static_cast<ShaderType>(key.stage), key.hash, key.user_data_count, {}};
	if (key.static_state != nullptr) {
		fields.static_state.assign(key.static_state, key.static_state + key.static_state_count);
	}
	return fields;
}

kyty_shader_program_key FromKey(const KeyFields& key) {
	kyty_shader_program_key out {};
	out.stage              = static_cast<uint32_t>(key.stage);
	out.user_data_count    = key.user_data_count;
	out.hash               = key.hash;
	out.static_state       = key.static_state.empty() ? nullptr : key.static_state.data();
	out.static_state_count = static_cast<uint32_t>(key.static_state.size());
	return out;
}

template <class T> bool Decode(std::span<const uint8_t> bytes, T& value) {
	IR::Reader reader {bytes};
	IR::IoAll(reader, value);
	return reader.ok && reader.bytes.empty();
}

template <class T> std::vector<uint8_t> Encode(const T& value) {
	IR::Writer writer;
	IR::IoAll(writer, value);
	return std::move(writer.bytes);
}

} // namespace

// ----------------------------------------------------------------------------------------------
// Handles

struct kyty_shader_blob {
	std::vector<uint8_t> bytes;
};

struct PlanHolder {
	IR::ResourcePlan plan;
	uint64_t         serial = 0; // Unique per plan object: walk scratches re-prepare on change.
	// C views of plan.info's resources (kyty_shader_plan_buffers/_images), built on first use.
	std::once_flag                            views_once;
	std::vector<kyty_shader_buffer_resource>  buffers;
	std::vector<kyty_shader_image_resource>   images;
	std::vector<kyty_shader_sampler_resource> samplers;
};

namespace {
std::atomic<uint64_t> g_plan_serial {1};

std::shared_ptr<PlanHolder> NewPlanHolder(IR::ResourcePlan&& plan) {
	auto holder    = std::make_shared<PlanHolder>();
	holder->plan   = std::move(plan);
	holder->serial = g_plan_serial.fetch_add(1, std::memory_order_relaxed);
	return holder;
}
} // namespace

struct kyty_shader_plan {
	std::shared_ptr<PlanHolder> holder;
};

struct kyty_shader_program {
	ShaderType               stage = ShaderType::Unknown;
	std::vector<uint32_t>    code, back_code, user_data, static_state;
	uint32_t                 user_data_base = 0;
	uint32_t                 wave_size      = 64;
	uint64_t                 hash           = 0;
	ShaderVertexInputInfo    vertex {};
	ShaderPixelInputInfo     pixel {};
	ShaderComputeInputInfo   compute {};
	Spirv::Profile           profile;
	std::shared_ptr<PlanHolder> plan;
	std::mutex               mutex;
	std::optional<ShaderRecompiler::TranslateResult> cached; // The first translation, until emitted.

	ShaderRecompiler::CompileOptions Options(const Spirv::Profile* with) const {
		ShaderRecompiler::CompileOptions options {.wave_size = wave_size};
		options.stage          = stage;
		options.user_data_base = user_data_base;
		options.shader_hash    = hash;
		options.dump_ir        = false;
		options.profile        = with;
		options.user_data      = user_data;
		options.back_code      = back_code;
		if (stage == ShaderType::Pixel) {
			options.input_info.pixel = &pixel;
		} else if (stage == ShaderType::Compute) {
			options.input_info.compute = &compute;
		} else {
			options.input_info.vertex = &vertex;
		}
		return options;
	}
};

struct kyty_shader_call_program {
	std::unique_ptr<kyty_shader_program>                     base; // inputs and options
	ShaderRecompiler::ShaderSource                           source;
	std::unordered_map<uint64_t, std::shared_ptr<PlanHolder>> plans; // per link id
};

// C views of a ShaderInfo's resources (modules: after specialization; plans: as translated).
void BuildResourceViews(const IR::ShaderInfo& i, std::vector<kyty_shader_buffer_resource>& buffers,
                        std::vector<kyty_shader_image_resource>& images,
                        std::vector<kyty_shader_sampler_resource>& samplers) {
	const auto list = [](const std::vector<uint32_t>& v) { return v.empty() ? nullptr : v.data(); };
	for (const auto& b: i.buffers) {
		buffers.push_back({b.source, b.descriptor_index, b.first_use_pc, b.max_byte_extent,
		                   b.packed_stride, static_cast<uint32_t>(b.descriptor_format),
		                   b.descriptor_swizzle,
		                   (b.read ? KYTY_SHADER_BUFFER_READ : 0u) |
		                       (b.written ? KYTY_SHADER_BUFFER_WRITTEN : 0u) |
		                       (b.atomic ? KYTY_SHADER_BUFFER_ATOMIC : 0u) |
		                       (b.formatted ? KYTY_SHADER_BUFFER_FORMATTED : 0u) |
		                       (b.scalar ? KYTY_SHADER_BUFFER_SCALAR : 0u) |
		                       (b.live ? KYTY_SHADER_BUFFER_LIVE : 0u) |
		                       (b.raw ? KYTY_SHADER_BUFFER_RAW : 0u) |
		                       (b.heap_rows ? KYTY_SHADER_BUFFER_HEAP_ROWS : 0u),
		                   b.indirect_root, b.indirect_mapping_offset,
		                   b.indirect_search_iterations,
		                   static_cast<uint32_t>(b.indirect_resources.size()),
		                   list(b.indirect_resources)});
	}
	for (const auto& m: i.images) {
		const auto kind = IR::DescriptorBindingForImage(m);
		kyty_shader_image_resource r {};
		r.source            = m.source;
		r.descriptor_index  = m.descriptor_index;
		r.first_use_pc      = m.first_use_pc;
		r.resource_class    = static_cast<uint32_t>(m.resource_class);
		r.numeric_class     = static_cast<uint32_t>(m.numeric_class);
		r.dimension         = static_cast<uint32_t>(m.dimension);
		r.mip_mode          = static_cast<uint32_t>(m.mip_mode);
		r.mip_count         = m.mip_count;
		r.conversion_format = static_cast<uint32_t>(m.conversion_format);
		r.shader_swizzle    = m.shader_swizzle;
		r.srgb_decode       = static_cast<uint32_t>(m.srgb_decode);
		r.flags = (m.read ? KYTY_SHADER_IMAGE_READ : 0u) | (m.written ? KYTY_SHADER_IMAGE_WRITTEN : 0u) |
		          (m.atomic ? KYTY_SHADER_IMAGE_ATOMIC : 0u) |
		          (m.atomic64 ? KYTY_SHADER_IMAGE_ATOMIC64 : 0u) |
		          (m.unfiltered_access_only ? KYTY_SHADER_IMAGE_UNFILTERED_ACCESS_ONLY : 0u) |
		          (m.sample_access_only ? KYTY_SHADER_IMAGE_SAMPLE_ACCESS_ONLY : 0u) |
		          (m.depth_compare ? KYTY_SHADER_IMAGE_DEPTH_COMPARE : 0u) |
		          (m.skip_degamma ? KYTY_SHADER_IMAGE_SKIP_DEGAMMA : 0u) |
		          (m.cube ? KYTY_SHADER_IMAGE_CUBE : 0u) | (m.r128 ? KYTY_SHADER_IMAGE_R128 : 0u) |
		          (m.heap ? KYTY_SHADER_IMAGE_HEAP : 0u) |
		          (m.clamp_half_float ? KYTY_SHADER_IMAGE_CLAMP_HALF_FLOAT : 0u);
		r.binding_kind               = kind ? static_cast<uint32_t>(*kind) : UINT32_MAX;
		r.indirect_root              = m.indirect_root;
		r.indirect_mapping_offset    = m.indirect_mapping_offset;
		r.indirect_search_iterations = m.indirect_search_iterations;
		r.indirect_resource_count    = static_cast<uint32_t>(m.indirect_resources.size());
		r.indirect_resources         = list(m.indirect_resources);
		images.push_back(r);
	}
	for (const auto& s: i.samplers) {
		samplers.push_back({s.source, s.first_use_pc, s.snapshot_index,
		                    (s.force_point_filtering ? KYTY_SHADER_SAMPLER_FORCE_POINT_FILTERING : 0u) |
		                        (s.depth_compare ? KYTY_SHADER_SAMPLER_DEPTH_COMPARE : 0u) |
		                        (s.integer_border ? KYTY_SHADER_SAMPLER_INTEGER_BORDER : 0u) |
		                        (s.gather_lod ? KYTY_SHADER_SAMPLER_GATHER_LOD : 0u),
		                    s.indirect_root, s.indirect_mapping_offset,
		                    s.indirect_search_iterations,
		                    static_cast<uint32_t>(s.indirect_resources.size()),
		                    list(s.indirect_resources)});
	}
}

struct kyty_shader_module {
	uint64_t                        id = 0;
	std::vector<uint32_t>           spirv;
	IR::CompiledShaderInfo          info;
	IR::ResourceSpecialization      specialization;
	std::vector<RectListParameter>  rect_parameters;
	bool                            mesh_task = false;
	// Derived, C-readable views.
	std::vector<uint8_t>                      info_blob, specialization_blob;
	std::vector<kyty_shader_buffer_resource>  buffers;
	std::vector<kyty_shader_image_resource>   images;
	std::vector<kyty_shader_sampler_resource> samplers;
	std::vector<kyty_shader_sampled_pair>     pairs;
	std::vector<kyty_shader_rect_parameter>   rects;

	void Finish() {
		info_blob           = Encode(info);
		specialization_blob = Encode(specialization);
		const auto& i       = info.info;
		const auto  list    = [](const std::vector<uint32_t>& v) {
            return v.empty() ? nullptr : v.data();
		};
		BuildResourceViews(i, buffers, images, samplers);
		for (const auto& p: i.sampled_pairs) pairs.push_back({p.image, p.sampler, p.first_use_pc});
		for (const auto& p: rect_parameters) {
			rects.push_back({p.input_location, p.output_location, static_cast<uint8_t>(p.flat), {}});
		}
	}
};

// ----------------------------------------------------------------------------------------------
// Version, setup, profile, keys

extern "C" {

uint32_t kyty_shader_abi_version(void) {
	return KYTY_SHADER_ABI_VERSION;
}

kyty_shader_status kyty_shader_get_version(kyty_shader_version_info* out) {
	if (out == nullptr || out->struct_size < sizeof(*out)) return KYTY_SHADER_ERROR_ABI;
	out->abi_version  = KYTY_SHADER_ABI_VERSION;
	out->capabilities = KYTY_SHADER_CAP_TRANSLATE | KYTY_SHADER_CAP_EMIT | KYTY_SHADER_CAP_STORE_READER |
	                    KYTY_SHADER_CAP_RECIPES_READER;
#if defined(__x86_64__) || defined(_M_X64)
	out->capabilities |= KYTY_SHADER_CAP_WALK;
#endif
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
	out->capabilities |= KYTY_SHADER_CAP_FAULT_HANDLER;
#endif
	out->store_format_version    = Store::StoreFormatVersion;
	out->vertex_input_info_size  = sizeof(ShaderVertexInputInfo);
	out->pixel_input_info_size   = sizeof(ShaderPixelInputInfo);
	out->compute_input_info_size = sizeof(ShaderComputeInputInfo);
	out->reserved0               = 0;
	out->build_label             = KYTY_BUILD_LABEL;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_init(const kyty_shader_init_options* options) {
	if (options != nullptr && options->struct_size < sizeof(*options)) return KYTY_SHADER_ERROR_ABI;
	EnsureInit();
	Spirv::SetBallotGuardsDefault(options != nullptr && options->ballot_guards_default != 0);
	if (options != nullptr && options->quiet_log != 0) {
		static std::once_flag once;
		std::call_once(once, [] {
			// Default ConfigOptions log nowhere (printf_direction = Silent).
			Config::Initialize();
			Log::Initialize();
		});
	}
	return KYTY_SHADER_OK;
}

kyty_shader_host_profile kyty_shader_default_profile(void) {
	return FromProfile(Spirv::DefaultProfile);
}

const uint8_t* kyty_shader_blob_data(const kyty_shader_blob* blob, size_t* size) {
	if (blob == nullptr) {
		if (size != nullptr) *size = 0;
		return nullptr;
	}
	if (size != nullptr) *size = blob->bytes.size();
	return blob->bytes.data();
}

void kyty_shader_blob_release(kyty_shader_blob* blob) {
	delete blob;
}

kyty_shader_status kyty_shader_program_key_serialize(const kyty_shader_program_key* key,
                                                     kyty_shader_blob** out) {
	if (key == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	auto       fields = ToKey(*key);
	IR::Writer writer;
	Store::IoKey(writer, fields);
	*out = new kyty_shader_blob {std::move(writer.bytes)};
	return KYTY_SHADER_OK;
}

uint64_t kyty_shader_program_key_digest(const kyty_shader_program_key* key) {
	if (key == nullptr) return 0;
	auto       fields = ToKey(*key);
	IR::Writer writer;
	Store::IoKey(writer, fields);
	return XXH3_64bits(writer.bytes.data(), writer.bytes.size());
}

kyty_shader_status kyty_shader_module_id(const kyty_shader_program_key* key,
                                         uint32_t push_data_start_dword,
                                         const uint8_t* specialization, size_t specialization_size,
                                         const uint32_t* function_code, size_t function_code_dwords,
                                         uint64_t* out_id, kyty_shader_error* error) {
	if (key == nullptr || out_id == nullptr || (specialization == nullptr && specialization_size != 0)) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	return Guarded(error, [&]() -> kyty_shader_status {
		IR::ResourceSpecialization spec;
		if (specialization_size != 0 && !Decode({specialization, specialization_size}, spec)) {
			return Fail(error, KYTY_SHADER_ERROR_DECODE, "malformed specialization blob");
		}
		const auto fields = ToKey(*key);
		*out_id = Store::ModuleId(fields.stage, fields.hash, fields.user_data_count,
		                          fields.static_state, push_data_start_dword, spec,
		                          std::span<const uint32_t>(function_code,
		                                                    function_code != nullptr ? function_code_dwords : 0));
		return KYTY_SHADER_OK;
	});
}

uint64_t kyty_shader_codegen_switches(void) {
	return Store::CodegenSwitches();
}

kyty_shader_status kyty_shader_store_variant(char* variant_out, size_t variant_capacity) {
	if (variant_out == nullptr || variant_capacity == 0) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	const auto variant = Store::Variant();
	if (variant.size() + 1 > variant_capacity) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	std::memcpy(variant_out, variant.c_str(), variant.size() + 1);
	return KYTY_SHADER_OK;
}

uint64_t kyty_shader_keyed_stamp(uint64_t stamp) {
	return Store::KeyedStamp(stamp);
}

// ----------------------------------------------------------------------------------------------
// Translation and emission

kyty_shader_status kyty_shader_translate(const kyty_shader_translate_input* input,
                                         kyty_shader_host_profile profile,
                                         kyty_shader_program** out, kyty_shader_error* error) {
	if (input == nullptr || out == nullptr) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	if (input->struct_size < sizeof(*input) || profile.struct_size < sizeof(profile)) {
		return Fail(error, KYTY_SHADER_ERROR_ABI, "struct_size too small");
	}
	if (!ValidStage(input->stage) || input->code == nullptr || input->code_dwords == 0 ||
	    (input->back_code == nullptr && input->back_code_dwords != 0) ||
	    (input->user_data == nullptr && input->user_data_count != 0) ||
	    (input->static_state == nullptr && input->static_state_count != 0) ||
	    input->input_info == nullptr || (input->wave_size != 32 && input->wave_size != 64)) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "invalid translate input");
	}
	const auto stage = static_cast<ShaderType>(input->stage);
	if (input->input_info_size != InputInfoSize(stage)) {
		SetError(error, KYTY_SHADER_ERROR_INPUT_LAYOUT,
		         "input info is %u bytes, this build's struct for the stage is %zu",
		         input->input_info_size, InputInfoSize(stage));
		return KYTY_SHADER_ERROR_INPUT_LAYOUT;
	}
	auto program            = std::make_unique<kyty_shader_program>();
	program->stage          = stage;
	program->code.assign(input->code, input->code + input->code_dwords);
	if (input->back_code != nullptr) {
		program->back_code.assign(input->back_code, input->back_code + input->back_code_dwords);
	}
	if (input->user_data != nullptr) {
		program->user_data.assign(input->user_data, input->user_data + input->user_data_count);
	}
	if (input->static_state != nullptr) {
		program->static_state.assign(input->static_state,
		                             input->static_state + input->static_state_count);
	}
	program->user_data_base = input->user_data_base;
	program->wave_size      = input->wave_size;
	program->hash           = input->shader_hash;
	void* info = stage == ShaderType::Pixel     ? static_cast<void*>(&program->pixel)
	             : stage == ShaderType::Compute ? static_cast<void*>(&program->compute)
	                                            : static_cast<void*>(&program->vertex);
	std::memcpy(info, input->input_info, input->input_info_size);
	program->profile = ToProfile(profile);
	auto* raw        = program.get();
	const auto status = Guarded(error, [&]() -> kyty_shader_status {
		const auto options = raw->Options(&raw->profile);
		auto translated    = ShaderRecompiler::TranslateProgram(raw->code, options);
		raw->plan          = NewPlanHolder(IR::ExtractResourcePlan(translated.program));
		raw->cached.emplace(std::move(translated));
		return KYTY_SHADER_OK;
	});
	if (status != KYTY_SHADER_OK) {
		// After a caught fatal error the translation's own locals are leaked (skipped by the
		// longjmp); the program's fields are only assigned after both calls returned, so it is
		// destroyed normally.
		return status;
	}
	*out = program.release();
	return KYTY_SHADER_OK;
}

void kyty_shader_program_release(kyty_shader_program* program) {
	delete program;
}

kyty_shader_status kyty_shader_program_get_plan(const kyty_shader_program* program,
                                                kyty_shader_plan** out) {
	if (program == nullptr || out == nullptr || program->plan == nullptr) {
		return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	}
	*out = new kyty_shader_plan {program->plan};
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_emit(kyty_shader_program* program, const uint8_t* specialization,
                                    size_t specialization_size, kyty_shader_push_window window,
                                    kyty_shader_host_profile profile, kyty_shader_module** out,
                                    kyty_shader_error* error) {
	if (program == nullptr || out == nullptr || (specialization == nullptr && specialization_size != 0)) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	if (profile.struct_size < sizeof(profile)) {
		return Fail(error, KYTY_SHADER_ERROR_ABI, "struct_size too small");
	}
	if (window.begin > window.end || window.end > IR::PushData::DwordCount) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "invalid push window");
	}
	auto module = std::make_unique<kyty_shader_module>();
	if (specialization_size != 0 && !Decode({specialization, specialization_size}, module->specialization)) {
		return Fail(error, KYTY_SHADER_ERROR_DECODE, "malformed specialization blob");
	}
	const auto emit_profile = ToProfile(profile);
	std::optional<ShaderRecompiler::TranslateResult> translated;
	{
		std::scoped_lock lock(program->mutex);
		if (program->cached.has_value() && SameProfile(emit_profile, program->profile)) {
			translated = std::move(program->cached);
			program->cached.reset();
		}
	}
	auto* raw = module.get();
	const auto status = Guarded(error, [&]() -> kyty_shader_status {
		const auto options = program->Options(&emit_profile);
		if (!translated.has_value()) {
			translated.emplace(ShaderRecompiler::TranslateProgram(program->code, options));
		}
		auto result = ShaderRecompiler::CompileProgram(std::move(*translated), options,
		                                               raw->specialization,
		                                               {.begin = window.begin, .end = window.end});
		translated.reset();
		raw->info  = std::move(result.program).TakeCompiledInfo();
		raw->spirv = std::move(result.spirv);
		raw->id    = Store::ModuleId(program->stage, program->hash,
		                             static_cast<uint32_t>(program->user_data.size()),
		                             program->static_state, raw->info.bindings.push_data_start_dword,
		                             raw->specialization);
		if (program->stage == ShaderType::Pixel &&
		    program->pixel.parameter_mode == ShaderPixelParameterMode::Rectangle) {
			raw->rect_parameters = RectListParameters(program->pixel, raw->info);
		} else if (program->stage == ShaderType::Mesh) {
			raw->mesh_task = program->vertex.indirect_draw && !program->vertex.mesh.indirect_buffer;
		}
		raw->Finish();
		return KYTY_SHADER_OK;
	});
	if (status != KYTY_SHADER_OK) {
		// A fatal error leaks the translation inside CompileProgram (its by-value parameter, in a
		// frame the longjmp skipped); `translated` is then moved-from or never engaged.
		return status;
	}
	*out = module.release();
	return KYTY_SHADER_OK;
}

void kyty_shader_module_release(kyty_shader_module* module) {
	delete module;
}

const uint32_t* kyty_shader_module_spirv(const kyty_shader_module* module, size_t* word_count) {
	if (module == nullptr) {
		if (word_count != nullptr) *word_count = 0;
		return nullptr;
	}
	if (word_count != nullptr) *word_count = module->spirv.size();
	return module->spirv.data();
}

kyty_shader_status kyty_shader_module_get_info(const kyty_shader_module* module,
                                               kyty_shader_module_info* out) {
	if (module == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (out->struct_size < sizeof(*out)) return KYTY_SHADER_ERROR_ABI;
	const auto  struct_size = out->struct_size;
	const auto& c           = module->info;
	const auto& i           = c.info;
	const auto& b           = c.bindings;
	std::memset(out, 0, sizeof(*out));
	out->struct_size        = struct_size;
	out->stage              = static_cast<uint32_t>(c.stage);
	out->shader_hash        = c.shader_hash;
	out->module_id          = module->id;
	out->wave_size          = c.wave_size;
	out->user_data_base     = c.user_data_base;
	out->param_export_mask  = c.param_export_mask;
	out->has_address_writes = c.has_address_writes;
	out->mesh_task          = module->mesh_task;
	const bool flags[] = {i.has_bitwise_xor, i.uses_dma, i.uses_heap_rows, i.uses_swizzle, i.uses_lds,
	                      i.uses_gds, i.uses_flattened_srt, i.uses_image_heap, i.uses_device_address,
	                      i.uses_dispatch_threads, i.bvh, i.bvh8, i.bvh_stack, i.ray_query,
	                      i.subgroup_ballot, i.subgroup_vote, i.subgroup_barrier, i.subgroup_shuffle,
	                      i.subgroup_arithmetic, i.subgroup_local_invocation_id, i.helper_invocation,
	                      i.compute_derivatives, i.image_gather_extended, i.function_lds,
	                      i.function_scratch, i.pixel_valid_mask, i.buffer_int64_atomics, i.buffer_u8,
	                      i.buffer_u16, i.shared_int64_atomics, i.coherent_buffers, i.float64,
	                      i.reads_queue_id};
	static_assert(std::size(flags) == 33);
	for (size_t bit = 0; bit < std::size(flags); ++bit) {
		if (flags[bit]) out->info_flags |= uint64_t {1} << bit;
	}
	out->vertex_offset_sgpr   = i.vertex_offset_sgpr;
	out->instance_offset_sgpr = i.instance_offset_sgpr;
	std::copy(i.vertex_fetch_components.begin(), i.vertex_fetch_components.end(),
	          out->vertex_fetch_components);
	std::copy(b.descriptor_counts.begin(), b.descriptor_counts.end(), out->descriptor_counts);
	out->descriptor_mask          = b.descriptor_mask;
	out->push_data_start_dword    = b.push_data_start_dword;
	out->dispatch_thread_dword    = b.dispatch_thread_dword;
	out->ray_query_dword          = b.ray_query_dword;
	out->memory_offset_dword      = b.memory_offset_dword;
	out->memory_size_dword        = b.MemorySizeDword();
	out->buffer_stride_dword      = b.BufferStrideDword();
	out->shader_data_dwords       = b.ShaderDataDwords();
	out->buffer_count             = static_cast<uint32_t>(i.buffers.size());
	out->image_count              = static_cast<uint32_t>(i.images.size());
	out->sampler_count            = static_cast<uint32_t>(i.samplers.size());
	out->sampled_pair_count       = static_cast<uint32_t>(i.sampled_pairs.size());
	out->address_base_count       = static_cast<uint32_t>(i.address_bases.size());
	out->user_address_base_count  = static_cast<uint32_t>(i.user_address_bases.size());
	out->ray_query_tlas_count     = static_cast<uint32_t>(i.ray_query_tlases.size());
	out->user_data_register_count = static_cast<uint32_t>(i.user_data_registers.size());
	out->input_count              = static_cast<uint32_t>(i.inputs.size());
	out->output_count             = static_cast<uint32_t>(i.outputs.size());
	out->rect_parameter_count     = static_cast<uint32_t>(module->rect_parameters.size());
	return KYTY_SHADER_OK;
}

} // extern "C"

namespace {
template <class T>
const T* ListOf(const kyty_shader_module* m, std::vector<T> kyty_shader_module::*member, uint32_t* count) {
	const auto* list = m != nullptr ? &(m->*member) : nullptr;
	if (count != nullptr) *count = list != nullptr ? static_cast<uint32_t>(list->size()) : 0u;
	return list != nullptr && !list->empty() ? list->data() : nullptr;
}
const uint32_t* PairsOf(const kyty_shader_module* m,
                        std::vector<std::array<uint32_t, 2>> IR::ShaderInfo::*member, uint32_t* count) {
	const auto* list = m != nullptr ? &(m->info.info.*member) : nullptr;
	if (count != nullptr) *count = list != nullptr ? static_cast<uint32_t>(list->size()) : 0u;
	return list != nullptr && !list->empty() ? list->front().data() : nullptr;
}
} // namespace

extern "C" {

const kyty_shader_buffer_resource* kyty_shader_plan_buffers(const kyty_shader_plan* plan, uint32_t* count) {
	if (count != nullptr) *count = 0;
	if (plan == nullptr || plan->holder == nullptr) return nullptr;
	auto& h = *plan->holder;
	std::call_once(h.views_once, [&] { BuildResourceViews(h.plan.info, h.buffers, h.images, h.samplers); });
	if (count != nullptr) *count = static_cast<uint32_t>(h.buffers.size());
	return h.buffers.empty() ? nullptr : h.buffers.data();
}
const kyty_shader_image_resource* kyty_shader_plan_images(const kyty_shader_plan* plan, uint32_t* count) {
	if (count != nullptr) *count = 0;
	if (plan == nullptr || plan->holder == nullptr) return nullptr;
	auto& h = *plan->holder;
	std::call_once(h.views_once, [&] { BuildResourceViews(h.plan.info, h.buffers, h.images, h.samplers); });
	if (count != nullptr) *count = static_cast<uint32_t>(h.images.size());
	return h.images.empty() ? nullptr : h.images.data();
}
const kyty_shader_buffer_resource* kyty_shader_module_buffers(const kyty_shader_module* m, uint32_t* count) {
	return ListOf(m, &kyty_shader_module::buffers, count);
}
const kyty_shader_image_resource* kyty_shader_module_images(const kyty_shader_module* m, uint32_t* count) {
	return ListOf(m, &kyty_shader_module::images, count);
}
const kyty_shader_sampler_resource* kyty_shader_module_samplers(const kyty_shader_module* m, uint32_t* count) {
	return ListOf(m, &kyty_shader_module::samplers, count);
}
const kyty_shader_sampled_pair* kyty_shader_module_sampled_pairs(const kyty_shader_module* m, uint32_t* count) {
	return ListOf(m, &kyty_shader_module::pairs, count);
}
kyty_shader_status kyty_shader_module_get_outputs(const kyty_shader_module* m,
                                                  kyty_shader_stage_output* out, uint32_t capacity,
                                                  uint32_t* count) {
	if (m == nullptr || count == nullptr || (out == nullptr && capacity != 0)) {
		return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	}
	const auto& outputs = m->info.info.outputs;
	*count              = static_cast<uint32_t>(outputs.size());
	for (size_t k = 0; k < outputs.size() && k < capacity; k++) {
		out[k] = {static_cast<uint32_t>(outputs[k].kind), outputs[k].index, outputs[k].location};
	}
	return KYTY_SHADER_OK;
}
const kyty_shader_rect_parameter* kyty_shader_module_rect_parameters(const kyty_shader_module* m, uint32_t* count) {
	return ListOf(m, &kyty_shader_module::rects, count);
}
const uint32_t* kyty_shader_module_address_bases(const kyty_shader_module* m, uint32_t* count) {
	return PairsOf(m, &IR::ShaderInfo::address_bases, count);
}
const uint32_t* kyty_shader_module_user_address_bases(const kyty_shader_module* m, uint32_t* count) {
	return PairsOf(m, &IR::ShaderInfo::user_address_bases, count);
}
const uint32_t* kyty_shader_module_ray_query_tlases(const kyty_shader_module* m, uint32_t* count) {
	return PairsOf(m, &IR::ShaderInfo::ray_query_tlases, count);
}
const uint32_t* kyty_shader_module_user_data_registers(const kyty_shader_module* m, uint32_t* count) {
	const auto* list = m != nullptr ? &m->info.info.user_data_registers : nullptr;
	if (count != nullptr) *count = list != nullptr ? static_cast<uint32_t>(list->size()) : 0u;
	return list != nullptr && !list->empty() ? list->data() : nullptr;
}
const uint8_t* kyty_shader_module_info_blob(const kyty_shader_module* m, size_t* size) {
	if (size != nullptr) *size = m != nullptr ? m->info_blob.size() : 0;
	return m != nullptr ? m->info_blob.data() : nullptr;
}
const uint8_t* kyty_shader_module_specialization(const kyty_shader_module* m, size_t* size) {
	if (size != nullptr) *size = m != nullptr ? m->specialization_blob.size() : 0;
	return m != nullptr ? m->specialization_blob.data() : nullptr;
}

// ----------------------------------------------------------------------------------------------
// Plans

kyty_shader_status kyty_shader_plan_get_info(const kyty_shader_plan* plan, kyty_shader_plan_info* out) {
	if (plan == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (out->struct_size < sizeof(*out)) return KYTY_SHADER_ERROR_ABI;
	const auto  struct_size = out->struct_size;
	const auto& p           = plan->holder->plan;
	std::memset(out, 0, sizeof(*out));
	out->struct_size                = struct_size;
	out->stage                      = static_cast<uint32_t>(p.stage);
	out->shader_hash                = p.shader_hash;
	out->user_data_base             = p.user_data_base;
	out->user_data_count            = p.user_data_count;
	out->walker_user_data           = p.srt_user_data;
	out->srt_read_count             = static_cast<uint32_t>(p.srt_reads.size());
	out->buffer_count               = static_cast<uint32_t>(p.info.buffers.size());
	out->image_count                = static_cast<uint32_t>(p.info.images.size());
	out->sampler_count              = static_cast<uint32_t>(p.info.samplers.size());
	out->descriptor_source_count    = static_cast<uint32_t>(p.descriptor_sources.size());
	out->has_walker                 = p.srt_code != nullptr;
	out->srt_plan_complete          = p.srt_plan_complete;
	out->resource_tracking_complete = p.resource_tracking_complete;
	out->uses_image_heap            = p.info.uses_image_heap;
	out->uses_heap_rows             = p.info.uses_heap_rows;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_plan_serialize(const kyty_shader_plan* plan, kyty_shader_blob** out,
                                              kyty_shader_error* error) {
	if (plan == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	return Guarded(error, [&]() -> kyty_shader_status {
		*out = new kyty_shader_blob {IR::SaveResourcePlan(plan->holder->plan)};
		return KYTY_SHADER_OK;
	});
}

kyty_shader_status kyty_shader_plan_deserialize(const uint8_t* bytes, size_t size,
                                                kyty_shader_plan** out, kyty_shader_error* error) {
	if ((bytes == nullptr && size != 0) || out == nullptr) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	return Guarded(error, [&]() -> kyty_shader_status {
		IR::ResourcePlan plan;
		if (!IR::LoadResourcePlan({bytes, size}, plan)) {
			return Fail(error, KYTY_SHADER_ERROR_DECODE, "resource plan bytes did not load");
		}
		*out = new kyty_shader_plan {NewPlanHolder(std::move(plan))};
		return KYTY_SHADER_OK;
	});
}

void kyty_shader_plan_release(kyty_shader_plan* plan) {
	delete plan;
}

} // extern "C"

// ----------------------------------------------------------------------------------------------
// Walk

namespace {

// The reader of the walk running on this thread, for the optional fault handler.
struct WalkMemory {
	void*               user = nullptr;
	kyty_shader_read_fn read = nullptr;
	bool                direct = false;
};
thread_local const WalkMemory* t_walk_memory = nullptr;

bool ReadWalkMemory(void* userdata, uint64_t address, std::span<uint32_t> values) {
	const auto* memory = static_cast<const WalkMemory*>(userdata);
	if (memory->direct) {
		std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
		return true;
	}
	return memory->read != nullptr &&
	       memory->read(memory->user, address, values.data(), static_cast<uint32_t>(values.size())) != 0;
}

// The fields IR::ImageHeapResource keeps of a heap root (the host's view identity).
uint32_t HeapRootKey(const IR::ImageResource& root) {
	return (static_cast<uint32_t>(root.dimension) & 0xffu) | (root.unfiltered_access_only ? 1u << 8u : 0u) |
	       (root.depth_compare ? 1u << 9u : 0u) | (root.r128 ? 1u << 10u : 0u) | KYTY_SHADER_HEAP_ROOT_VALID;
}

struct ImageHeapAdapter final: IR::ImageHeapSource {
	kyty_shader_image_heap_fn                    fn   = nullptr;
	void*                                        user = nullptr;
	const IR::ResourcePlan*                      plan = nullptr;
	std::deque<std::vector<IR::DescriptorValue>> kinds; // One per Acquire of this walk.

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) override {
		kyty_shader_image_heap_request c {request.base, request.size, request.step, request.first,
		                                  request.count, UINT32_MAX, 0};
		if (request.root != nullptr) c.root_key = HeapRootKey(*request.root);
		const auto& images = plan->info.images;
		if (request.root != nullptr && request.root >= images.data() &&
		    request.root < images.data() + images.size()) {
			c.root_image = static_cast<uint32_t>(request.root - images.data());
		}
		kyty_shader_image_heap_view v {};
		if (fn(user, &c, &v) == 0) return false;
		auto& list = kinds.emplace_back();
		for (uint32_t i = 0; i < v.kind_count && v.kinds != nullptr; ++i) {
			IR::DescriptorValue value;
			std::memcpy(&value, &v.kinds[i], sizeof(value));
			list.push_back(value);
		}
		view.slots      = v.slots;
		view.slot_count = v.slot_count;
		view.kinds      = list;
		return true;
	}
};

struct HeapRowAdapter final: IR::HeapRowSource {
	kyty_shader_heap_rows_fn       acquire = nullptr;
	kyty_shader_heap_row_reject_fn reject  = nullptr;
	void*                          user    = nullptr;

	bool Acquire(uint64_t shader, uint32_t source, uint64_t count, IR::HeapRowView& view) override {
		uint32_t        first = UINT32_MAX, row_count = 0;
		const uint32_t* rows  = nullptr;
		if (acquire(user, shader, source, count, &first, &rows, &row_count) == 0) return false;
		view.first = first;
		view.rows.assign(rows, rows != nullptr ? rows + row_count : rows);
		return true;
	}
	void Reject(uint64_t shader, uint32_t source, uint32_t row, const IR::DescriptorValue& value,
	            std::string_view reason) override {
		if (reject == nullptr) return;
		kyty_shader_descriptor c;
		std::memcpy(&c, &value, sizeof(c));
		reject(user, shader, source, row, &c, reason.data(), reason.size());
	}
};

} // namespace

namespace {
// Serializes like IR::Writer (same Io overloads, same bytes) into a buffer that only grows:
// small writes become a bounds check and a fixed-size copy instead of a vector insert.
struct FastWriter {
	std::vector<uint8_t> buf;
	size_t               n = 0;
	void Raw(const void* data, size_t size) {
		if (buf.size() - n < size) [[unlikely]] buf.resize(std::max(buf.size() * 2, n + size + 4096));
		std::memcpy(buf.data() + n, data, size);
		n += size;
	}
};
bool VerifySpecWriter() {
	static const bool on = std::getenv("KYTY_SHADER_VERIFY_SPEC") != nullptr;
	return on;
}
} // namespace

struct kyty_shader_walk_scratch {
	IR::WalkScratch                         scratch;
	uint64_t                                plan_serial = 0;
	IR::ResourceSnapshot                    snapshot;
	IR::ResourceSpecialization              specialization;
	std::vector<uint8_t>                    specialization_blob;
	IR::Writer                              spec_writer; // verify mode only
	FastWriter                              spec_fast;   // reused: no allocation per walk
	std::vector<kyty_shader_indirect_table> tables;
	std::vector<kyty_shader_gpu_forward>    forwards;
	std::vector<uint64_t>                   reads, loads;
	ImageHeapAdapter                        image_heap;
	HeapRowAdapter                          heap_rows;
};

namespace {
const kyty_shader_descriptor* Descriptors(const std::vector<IR::DescriptorValue>& values) {
	return values.empty() ? nullptr : reinterpret_cast<const kyty_shader_descriptor*>(values.data());
}
} // namespace

extern "C" {

kyty_shader_status kyty_shader_walk_scratch_create(kyty_shader_walk_scratch** out) {
	if (out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	EnsureInit();
	*out = new kyty_shader_walk_scratch;
	return KYTY_SHADER_OK;
}

void kyty_shader_walk_scratch_release(kyty_shader_walk_scratch* scratch) {
	delete scratch;
}

kyty_shader_status kyty_shader_compute_input_info(const kyty_shader_compute_input_fields* f, void* out,
                                                  uint32_t out_size) {
	if (f == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (f->struct_size < sizeof(*f)) return KYTY_SHADER_ERROR_ABI;
	if (out_size != sizeof(ShaderComputeInputInfo)) return KYTY_SHADER_ERROR_INPUT_LAYOUT;
	ShaderComputeInputInfo info {};
	for (int i = 0; i < 3; i++) {
		info.threads_num[i]      = f->threads_num[i];
		info.workgroup_counts[i] = f->workgroup_counts[i];
		info.group_id[i]         = f->group_id[i] != 0;
	}
	info.lds_size_dwords            = f->lds_size_dwords;
	info.scratch_size_dwords        = f->scratch_size_dwords;
	info.host_subgroup_size         = f->host_subgroup_size;
	info.wave_size                  = f->wave_size;
	info.indirect_args_address      = f->indirect_args_address;
	info.thread_ids_num             = f->thread_ids_num;
	info.workgroup_register         = f->workgroup_register;
	info.async_compute              = f->async_compute != 0;
	info.float_mode                 = f->float_mode;
	info.dispatch_thread_dimensions = f->dispatch_thread_dimensions != 0;
	info.lds_storage                = f->lds_storage != 0;
	info.tg_size_en                 = f->tg_size_en != 0;
	info.stage                      = {};
	std::memcpy(out, &info, sizeof(info));
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_call_program_create(const kyty_shader_translate_input* input,
                                                   kyty_shader_host_profile profile,
                                                   kyty_shader_call_program** out, kyty_shader_error* error) {
	if (input == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	if (input->struct_size < sizeof(*input) || profile.struct_size < sizeof(profile)) {
		return Fail(error, KYTY_SHADER_ERROR_ABI, "struct_size too small");
	}
	if (!ValidStage(input->stage) || input->code == nullptr || input->code_dwords == 0 ||
	    input->input_info == nullptr || (input->wave_size != 32 && input->wave_size != 64) ||
	    (input->user_data == nullptr && input->user_data_count != 0) ||
	    (input->static_state == nullptr && input->static_state_count != 0) ||
	    (input->back_code == nullptr && input->back_code_dwords != 0)) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "invalid translate input");
	}
	const auto stage = static_cast<ShaderType>(input->stage);
	if (input->input_info_size != InputInfoSize(stage)) {
		return Fail(error, KYTY_SHADER_ERROR_INPUT_LAYOUT, "input info size");
	}
	auto cp  = std::make_unique<kyty_shader_call_program>();
	cp->base = std::make_unique<kyty_shader_program>();
	auto& p  = *cp->base;
	p.stage  = stage;
	p.code.assign(input->code, input->code + input->code_dwords);
	if (input->back_code != nullptr) p.back_code.assign(input->back_code, input->back_code + input->back_code_dwords);
	if (input->user_data != nullptr) p.user_data.assign(input->user_data, input->user_data + input->user_data_count);
	if (input->static_state != nullptr) {
		p.static_state.assign(input->static_state, input->static_state + input->static_state_count);
	}
	p.user_data_base = input->user_data_base;
	p.wave_size      = input->wave_size;
	p.hash           = input->shader_hash;
	void* info = stage == ShaderType::Pixel     ? static_cast<void*>(&p.pixel)
	             : stage == ShaderType::Compute ? static_cast<void*>(&p.compute)
	                                            : static_cast<void*>(&p.vertex);
	std::memcpy(info, input->input_info, input->input_info_size);
	p.profile = ToProfile(profile);
	auto* raw = cp.get();
	bool  has_calls = false, supported = true;
	const auto status = Guarded(error, [&]() -> kyty_shader_status {
		const auto options = raw->base->Options(&raw->base->profile);
		raw->source        = ShaderRecompiler::PrepareShaderSource(raw->base->code, options);
		has_calls          = raw->source.decoded.has_swap_pc && !raw->source.calls.empty();
		supported          = raw->source.unsupported_call_pc == UINT32_MAX;
		return KYTY_SHADER_OK;
	});
	if (status != KYTY_SHADER_OK) return status;
	if (!has_calls) return Fail(error, KYTY_SHADER_ERROR_UNSUPPORTED, "program has no GPU-selected calls");
	if (!supported) return Fail(error, KYTY_SHADER_ERROR_UNSUPPORTED, "unsupported callable target");
	*out = cp.release();
	return KYTY_SHADER_OK;
}

void kyty_shader_call_program_release(kyty_shader_call_program* program) {
	delete program;
}

kyty_shader_status kyty_shader_call_program_link(kyty_shader_call_program* program,
                                                 const kyty_shader_walk_input* input,
                                                 kyty_shader_plan** plan_out, uint64_t* link_id,
                                                 const uint32_t** function_code,
                                                 uint32_t* function_code_dwords, kyty_shader_error* error) {
	if (program == nullptr || input == nullptr || plan_out == nullptr) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	if (input->struct_size < sizeof(*input)) return Fail(error, KYTY_SHADER_ERROR_ABI, "struct_size too small");
	const WalkMemory memory {input->memory_user, input->read_memory,
	                         (input->flags & KYTY_SHADER_WALK_DIRECT_TABLE_READS) != 0};
	IR::SrtRuntime runtime;
	runtime.user_data                  = {input->user_data, input->user_data_count};
	runtime.shader_base                = input->shader_base;
	runtime.userdata                   = const_cast<WalkMemory*>(&memory);
	runtime.read_specialization_memory = ReadWalkMemory;
	if (input->workgroup_counts != nullptr) runtime.workgroup_counts = {input->workgroup_counts, 3};
	runtime.indirect_args_address = input->indirect_args_address;
	const auto* previous_memory   = t_walk_memory;
	t_walk_memory                 = &memory;
	std::shared_ptr<PlanHolder> plan;
	const auto status = Guarded(error, [&]() -> kyty_shader_status {
		ShaderRecompiler::RefreshShaderSource(program->source, runtime);
		const auto link = program->source.revision;
		auto       found = program->plans.find(link);
		if (found == program->plans.end()) {
			const auto options  = program->base->Options(&program->base->profile);
			auto       result   = ShaderRecompiler::TranslateProgram(program->source.linked->decoded, options);
			result.program.source_reads = program->source.reads;
			found = program->plans.emplace(link, NewPlanHolder(IR::ExtractResourcePlan(result.program))).first;
		}
		found->second->plan.source_reads = program->source.reads;
		plan = found->second;
		return KYTY_SHADER_OK;
	});
	t_walk_memory = previous_memory;
	if (status != KYTY_SHADER_OK) return status;
	*plan_out = new kyty_shader_plan {plan};
	if (link_id != nullptr) *link_id = program->source.revision;
	const auto& linked = program->source.linked->code;
	const auto  skip   = std::min(linked.size(), program->source.code.size());
	if (function_code != nullptr) *function_code = linked.size() > skip ? linked.data() + skip : nullptr;
	if (function_code_dwords != nullptr) *function_code_dwords = static_cast<uint32_t>(linked.size() - skip);
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_walk(const kyty_shader_plan* plan, const kyty_shader_walk_input* input,
                                    kyty_shader_walk_scratch* scratch, kyty_shader_walk_output* out,
                                    kyty_shader_error* error) {
	if (plan == nullptr || input == nullptr || scratch == nullptr || out == nullptr) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	}
	if (input->struct_size < sizeof(*input)) return Fail(error, KYTY_SHADER_ERROR_ABI, "struct_size too small");
	if (input->user_data == nullptr && input->user_data_count != 0) {
		return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "user_data is null");
	}
#if !(defined(__x86_64__) || defined(_M_X64))
	return Fail(error, KYTY_SHADER_ERROR_UNSUPPORTED, "the SRT walker is x86-64 code");
#endif
	const auto& p = plan->holder->plan;
	auto&       s = *scratch;
	if (s.plan_serial != plan->holder->serial) {
		s.scratch.prepared = nullptr; // Another plan may live at the same address.
		s.scratch.Prepare(p);
		s.plan_serial = plan->holder->serial;
	}
	s.scratch.loads.clear();
	const WalkMemory memory {input->memory_user, input->read_memory,
	                         (input->flags & KYTY_SHADER_WALK_DIRECT_TABLE_READS) != 0};
	s.image_heap.fn   = input->image_heap;
	s.image_heap.user = input->image_heap_user;
	s.image_heap.plan = &p;
	s.image_heap.kinds.clear();
	s.heap_rows.acquire = input->heap_rows;
	s.heap_rows.reject  = input->heap_row_reject;
	s.heap_rows.user    = input->heap_rows_user;
	IR::SrtRuntime runtime;
	runtime.user_data                  = {input->user_data, input->user_data_count};
	runtime.shader_base                = input->shader_base;
	runtime.userdata                   = const_cast<WalkMemory*>(&memory);
	runtime.read_specialization_memory = ReadWalkMemory;
	if (input->workgroup_counts != nullptr) runtime.workgroup_counts = {input->workgroup_counts, 3};
	runtime.indirect_args_address = input->indirect_args_address;
	runtime.image_heap            = input->image_heap != nullptr ? &s.image_heap : nullptr;
	runtime.heap_rows             = input->heap_rows != nullptr ? &s.heap_rows : nullptr;
	const bool speculative        = (input->flags & KYTY_SHADER_WALK_SPECULATIVE) != 0;
	const bool capture            = (input->flags & KYTY_SHADER_WALK_CAPTURE_SPECIALIZATION_READS) != 0;
	const auto* previous_memory   = t_walk_memory;
	const bool  previous_speculative = IR::SrtSpeculativeThread();
	t_walk_memory = &memory;
	if (speculative) IR::SetSrtSpeculativeThread(true);
	bool ok = false;
	const auto status = Guarded(error, [&]() -> kyty_shader_status {
		IR::ScopedWalkScratch scope(s.scratch);
		ok = IR::MaterializeResources(p, runtime, s.snapshot, s.specialization, capture);
		return KYTY_SHADER_OK;
	});
	if (speculative) IR::SetSrtSpeculativeThread(previous_speculative);
	t_walk_memory = previous_memory;
	if (status != KYTY_SHADER_OK) {
		// The scratch's contents are unknown now: the next walk prepares it again.
		s.plan_serial = 0;
		return status;
	}
	if (!ok) return Fail(error, KYTY_SHADER_ERROR_WALK_FAILED, "resources could not be materialized");
	const auto& snap      = s.snapshot;
	s.spec_fast.n = 0;
	IR::IoAll(s.spec_fast, s.specialization);
	if (VerifySpecWriter()) {
		s.spec_writer.bytes.clear();
		IR::IoAll(s.spec_writer, s.specialization);
		if (s.spec_writer.bytes.size() != s.spec_fast.n ||
		    std::memcmp(s.spec_writer.bytes.data(), s.spec_fast.buf.data(), s.spec_fast.n) != 0) {
			return Fail(error, KYTY_SHADER_ERROR_WALK_FAILED, "specialization writer mismatch");
		}
	}
	s.tables.clear();
	for (const auto& t: snap.indirect_buffer_tables) {
		s.tables.push_back({t.root_resource, t.header_word, Descriptors(t.entries),
		                    static_cast<uint32_t>(t.entries.size()),
		                    static_cast<uint32_t>(t.class_index.size()),
		                    t.class_index.empty() ? nullptr : t.class_index.data()});
	}
	s.forwards.clear();
	for (const auto& [word, address]: snap.gpu_forward) s.forwards.push_back({word, 0, address});
	// (address, bytes) pairs of u64 are laid out as the flattened array the ABI promises.
	static_assert(sizeof(snap.specialization_reads[0]) == 2 * sizeof(uint64_t) &&
	              std::is_standard_layout_v<std::pair<uint64_t, uint64_t>>);
	s.loads.clear();
	if ((input->flags & KYTY_SHADER_WALK_SKIP_LOADS) == 0) {
		s.loads.resize(2 * s.scratch.loads.size());
		for (size_t i = 0; i < s.scratch.loads.size(); ++i) {
			s.loads[2 * i]     = s.scratch.loads[i].first;
			s.loads[2 * i + 1] = s.scratch.loads[i].second;
		}
	}
	*out                           = {};
	out->buffers                   = Descriptors(snap.buffers);
	out->images                    = Descriptors(snap.images);
	out->samplers                  = Descriptors(snap.samplers);
	out->buffer_count              = static_cast<uint32_t>(snap.buffers.size());
	out->image_count               = static_cast<uint32_t>(snap.images.size());
	out->sampler_count             = static_cast<uint32_t>(snap.samplers.size());
	out->flattened_srt_count       = static_cast<uint32_t>(snap.flattened_srt.size());
	out->flattened_srt             = snap.flattened_srt.empty() ? nullptr : snap.flattened_srt.data();
	out->indirect_tables           = s.tables.empty() ? nullptr : s.tables.data();
	out->indirect_table_count      = static_cast<uint32_t>(s.tables.size());
	out->specialization_read_count = static_cast<uint32_t>(snap.specialization_reads.size());
	out->specialization_reads      = snap.specialization_reads.empty()
	                                     ? nullptr
	                                     : reinterpret_cast<const uint64_t*>(snap.specialization_reads.data());
	out->gpu_forward               = s.forwards.empty() ? nullptr : s.forwards.data();
	out->gpu_forward_count         = static_cast<uint32_t>(s.forwards.size());
	out->branch_union              = snap.branch_union ? 1u : 0u;
	const auto& fill               = snap.uniform_fill;
	out->uniform_fill = {static_cast<uint32_t>(fill.kind), fill.resource,
	                     {fill.group_stride[0], fill.group_stride[1], fill.group_stride[2]},
	                     fill.words, fill.value, fill.bounded_elements};
	out->specialization      = s.spec_fast.n != 0 ? s.spec_fast.buf.data() : nullptr;
	out->specialization_size = s.spec_fast.n;
	out->specialization_hash = XXH3_64bits(s.spec_fast.buf.data(), s.spec_fast.n);
	out->walker_loads        = s.loads.empty() ? nullptr : s.loads.data();
	out->walker_load_count   = static_cast<uint32_t>(s.scratch.loads.size());
	return KYTY_SHADER_OK;
}

} // extern "C"

namespace {
std::atomic<kyty_shader_guard_load_fn> g_c_guard_load {nullptr};
bool GuardTrampoline(uint64_t address, uint32_t& value) {
	const auto load = g_c_guard_load.load(std::memory_order_relaxed);
	return load != nullptr && load(address, &value) != 0;
}

uint32_t FaultRead(uint64_t address) {
	uint32_t value = 0;
	const auto* memory = t_walk_memory;
	if (memory == nullptr) return 0;
	if (memory->read != nullptr && memory->read(memory->user, address, &value, 1) != 0) return value;
	return 0;
}

#if defined(__linux__) || defined(__APPLE__)
#if defined(__APPLE__)
constexpr int kFaultSignals[] = {SIGSEGV, SIGBUS};
#else
constexpr int kFaultSignals[] = {SIGSEGV};
#endif
struct sigaction g_previous_actions[std::size(kFaultSignals)] {};

void WalkerFaultHandler(int signal, siginfo_t* info, void* context) {
	auto* native = static_cast<ucontext_t*>(context);
#if defined(__APPLE__)
	auto&      rip = native->uc_mcontext->__ss.__rip;
	auto&      rax = native->uc_mcontext->__ss.__rax;
	const auto r10 = native->uc_mcontext->__ss.__r10;
#else
	auto&      rip = native->uc_mcontext.gregs[REG_RIP];
	auto&      rax = native->uc_mcontext.gregs[REG_RAX];
	const auto r10 = native->uc_mcontext.gregs[REG_R10];
#endif
	if (const auto length = IR::SrtWalkerLoadLength(static_cast<uint64_t>(rip)); length != 0) {
		rax = static_cast<decltype(+rax)>(FaultRead(static_cast<uint64_t>(r10)));
		rip += length;
		return;
	}
	for (size_t i = 0; i < std::size(kFaultSignals); ++i) {
		if (kFaultSignals[i] != signal) continue;
		const auto& previous = g_previous_actions[i];
		if ((previous.sa_flags & SA_SIGINFO) != 0 && previous.sa_sigaction != nullptr) {
			previous.sa_sigaction(signal, info, context);
			return;
		}
		if (previous.sa_handler != SIG_DFL && previous.sa_handler != SIG_IGN && previous.sa_handler != nullptr) {
			previous.sa_handler(signal);
			return;
		}
		// Default action: restore it and return, so the fault repeats and terminates as usual.
		sigaction(signal, &previous, nullptr);
		return;
	}
}
#elif defined(_WIN32)
LONG CALLBACK WalkerFaultHandler(EXCEPTION_POINTERS* info) {
	auto&      context = *info->ContextRecord;
	const auto length  = IR::SrtWalkerLoadLength(context.Rip);
	if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || length == 0) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	context.Rax = FaultRead(context.R10);
	context.Rip += length;
	return EXCEPTION_CONTINUE_EXECUTION;
}
#endif
} // namespace

extern "C" {

kyty_shader_status kyty_shader_set_walker_guard(const uint16_t* counts, uint64_t slot_count,
                                                kyty_shader_guard_load_fn load, uint8_t enabled) {
	EnsureInit();
	if (enabled == 0) {
		IR::SetSrtWalkerGuardMode(IR::SrtWalkerGuardMode::Off);
		return KYTY_SHADER_OK;
	}
	if (counts == nullptr || load == nullptr || slot_count != (uint64_t {1} << 20u)) {
		return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	}
	g_c_guard_load.store(load, std::memory_order_relaxed);
	IR::SetSrtWalkerGuard(counts, slot_count, GuardTrampoline);
	IR::SetSrtWalkerGuardMode(IR::SrtWalkerGuardMode::On);
	return KYTY_SHADER_OK;
}

uint32_t kyty_shader_image_heap_kind(uint32_t root_key, kyty_shader_descriptor* value) {
	if (value == nullptr || (root_key & KYTY_SHADER_HEAP_ROOT_VALID) == 0u) return 0u;
	IR::ImageResource root;
	root.dimension              = static_cast<decltype(root.dimension)>(root_key & 0xffu);
	root.unfiltered_access_only = (root_key & (1u << 8u)) != 0u;
	root.depth_compare          = (root_key & (1u << 9u)) != 0u;
	root.r128                   = (root_key & (1u << 10u)) != 0u;
	IR::DescriptorValue v;
	static_assert(sizeof(v) == sizeof(*value) && offsetof(IR::DescriptorValue, dword_count) ==
	                                                 offsetof(kyty_shader_descriptor, dword_count));
	std::memcpy(&v, value, sizeof(v));
	const auto kind = IR::ImageHeapKind(IR::ImageHeapResource(root, 0u), v);
	std::memcpy(value, &v, sizeof(v));
	return kind;
}

uint32_t kyty_shader_vertex_fetch_format(uint32_t raw_format) {
	// Same expression as kVertexFetchFormats (graphics/shader/shader.cpp, BuildStageStaticKey).
	if (raw_format >= 128u) return 0u;
	const auto format = ShaderRecompiler::Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(raw_format));
	auto       type   = ShaderRecompiler::Format::ComponentType::Float;
	if (format.type == ShaderRecompiler::Format::ComponentType::Uint ||
	    format.type == ShaderRecompiler::Format::ComponentType::Sint) {
		type = format.type;
	}
	return static_cast<uint8_t>(format.component_count | static_cast<uint32_t>(type) << 3u);
}

uint32_t kyty_shader_walker_fault_load_length(uint64_t rip) {
	return IR::SrtWalkerLoadLength(rip);
}

kyty_shader_status kyty_shader_install_walker_fault_handler(void) {
	static std::once_flag once;
	kyty_shader_status    status = KYTY_SHADER_OK;
	std::call_once(once, [&] {
#if defined(__linux__) || defined(__APPLE__)
		struct sigaction action {};
		action.sa_sigaction = WalkerFaultHandler;
		action.sa_flags     = SA_SIGINFO | SA_NODEFER;
		sigemptyset(&action.sa_mask);
		for (size_t i = 0; i < std::size(kFaultSignals); ++i) {
			sigaction(kFaultSignals[i], &action, &g_previous_actions[i]);
		}
#elif defined(_WIN32)
		if (AddVectoredExceptionHandler(1, WalkerFaultHandler) == nullptr) {
			status = KYTY_SHADER_ERROR_UNSUPPORTED;
		}
#else
		status = KYTY_SHADER_ERROR_UNSUPPORTED;
#endif
	});
	return status;
}

} // extern "C"

// ----------------------------------------------------------------------------------------------
// Store reader

namespace {

// One decompressed record, checked like PipelineCache::DecodeRecord.
bool Decompress(std::span<const uint8_t> frame_bytes, std::vector<uint8_t>& raw) {
	if (frame_bytes.size() < sizeof(Store::Frame)) return false;
	Store::Frame frame;
	std::memcpy(&frame, frame_bytes.data(), sizeof(frame));
	const auto compressed = frame_bytes.subspan(sizeof(frame));
	if (compressed.size() != frame.compressed_size ||
	    XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return false;
	}
	raw.resize(frame.raw_size);
	return ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) == raw.size();
}

// The frames after a header: their bounds; stops at a cut-off frame.
std::vector<std::span<const uint8_t>> Frames(std::span<const uint8_t> rest) {
	std::vector<std::span<const uint8_t>> frames;
	for (;;) {
		Store::Frame frame;
		if (rest.size() < sizeof(frame)) break;
		std::memcpy(&frame, rest.data(), sizeof(frame));
		if (rest.size() - sizeof(frame) < frame.compressed_size) break;
		frames.push_back(rest.first(sizeof(frame) + frame.compressed_size));
		rest = rest.subspan(sizeof(frame) + frame.compressed_size);
	}
	return frames;
}

// Runs body on a helper thread with the translator's fatal errors caught (the record stays
// not ok); without it such an error would end the process.
template <class F> void RecoverOnThread(F&& body) {
	std::jmp_buf* const previous = Common::g_dbg_recover;
	std::jmp_buf        recover;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		body();
	}
	Common::g_dbg_recover = previous;
}

template <class F> void ParallelIndices(size_t count, F&& body) {
	const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency() / 2, 1, 8);
	std::atomic<size_t> next {0};
	const auto worker = [&] {
		for (size_t i; (i = next.fetch_add(1)) < count;) body(i);
	};
	std::vector<std::thread> pool;
	for (size_t t = 1; t < std::min(threads, count); ++t) pool.emplace_back(worker);
	worker();
	for (auto& thread: pool) thread.join();
}

struct StoreRecord {
	uint8_t                   type = 0xff;
	bool                      ok   = false;
	KeyFields                 key;
	uint64_t                  module_id = 0;
	uint32_t                  plan_offset = 0, plan_size = 0;
	uint32_t                  spirv_offset = 0, spirv_words = 0;
	std::span<const uint8_t>  frame;
	std::array<uint8_t, 548>  pipeline_key {};
};

} // namespace

struct kyty_shader_store {
	DriverCacheFile                       file;
	kyty_shader_store_info                info {};
	std::vector<StoreRecord>              records;
	std::unordered_map<uint64_t, uint32_t> module_index;
};

extern "C" {

kyty_shader_status kyty_shader_store_open(const char* path, kyty_shader_store** out,
                                          kyty_shader_error* error) {
	if (path == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	return Guarded(error, [&]() -> kyty_shader_status {
		auto store = std::make_unique<kyty_shader_store>();
		std::error_code ec;
		if (!std::filesystem::exists(std::filesystem::path(path), ec)) {
			return Fail(error, KYTY_SHADER_ERROR_IO, "store file not found");
		}
		store->file = DriverCacheFile::Map(std::filesystem::path(path));
		const std::span<const uint8_t> bytes(store->file.data, store->file.size);
		// Header: keyed stamp, Profile, maxComputeSharedMemorySize.
		IR::Reader     header {bytes};
		uint64_t       keyed_stamp = 0;
		Spirv::Profile profile;
		uint32_t       shared_memory = 0;
		IR::IoAll(header, keyed_stamp, profile, shared_memory);
		if (!header.ok) return Fail(error, KYTY_SHADER_ERROR_DECODE, "store header is cut off");
		const size_t header_size = bytes.size() - header.bytes.size();
		auto&        info        = store->info;
		info.struct_size               = sizeof(info);
		info.keyed_stamp               = keyed_stamp;
		info.profile                   = FromProfile(profile);
		info.max_compute_shared_memory = shared_memory;
		info.file_size                 = bytes.size();
		const auto frames = Frames(bytes.subspan(header_size));
		std::vector<StoreRecord> records(frames.size());
		ParallelIndices(frames.size(), [&](size_t i) { RecoverOnThread([&] {
			auto&                record = records[i];
			std::vector<uint8_t> raw;
			if (!Decompress(frames[i], raw)) return;
			IR::Reader reader {raw};
			const auto offset   = [&] { return static_cast<uint32_t>(raw.size() - reader.bytes.size()); };
			const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
			const auto skip     = [&](size_t element, uint32_t& count) {
                IR::IoAll(reader, count);
                const auto at = offset();
                reader.ok     = reader.ok && uint64_t {count} * element <= reader.bytes.size();
                if (reader.ok) reader.bytes = reader.bytes.subspan(count * element);
                return at;
			};
			auto type = Store::Record::Module;
			IR::IoAll(reader, type);
			record.type  = static_cast<uint8_t>(type);
			record.frame = frames[i];
			switch (type) {
				case Store::Record::Module: {
					Store::IoKey(reader, record.key);
					record.plan_offset = skip(1, record.plan_size);
					IR::CompiledShaderInfo         info;
					IR::ResourceSpecialization     spec;
					std::vector<RectListParameter> rect;
					bool                           mesh_task = false;
					Store::IoModuleRecord(reader, record.module_id, info, spec, rect, mesh_task);
					record.spirv_offset = skip(sizeof(uint32_t), record.spirv_words);
					record.ok           = complete() && record.spirv_words != 0;
					break;
				}
				case Store::Record::GraphicsPipeline:
					reader.Raw(record.pipeline_key.data(), record.pipeline_key.size());
					record.ok = complete();
					break;
				case Store::Record::TessellationLayout: {
					uint64_t                    layout_key = 0;
					ShaderTessellationInputInfo layout;
					IR::IoAll(reader, layout_key, layout);
					record.ok = complete();
					break;
				}
				case Store::Record::FailedProgram: {
					FailureRecord failure;
					IoFailureRecord(reader, failure);
					record.key = {failure.stage, failure.hash, failure.user_data_count,
					              std::move(failure.static_state)};
					record.ok  = complete();
					break;
				}
				default: break;
			}
		}); });
		// A damaged record ends the store, as in the emulator.
		size_t kept = 0;
		size_t valid = header_size;
		while (kept < records.size() && records[kept].ok) valid += records[kept++].frame.size();
		records.resize(kept);
		for (uint32_t i = 0; i < records.size(); ++i) {
			switch (static_cast<Store::Record>(records[i].type)) {
				case Store::Record::Module:
					info.module_count++;
					store->module_index.try_emplace(records[i].module_id, i);
					break;
				case Store::Record::GraphicsPipeline: info.pipeline_count++; break;
				case Store::Record::TessellationLayout: info.layout_count++; break;
				case Store::Record::FailedProgram: info.failed_count++; break;
			}
		}
		info.record_count = static_cast<uint32_t>(records.size());
		info.valid_bytes  = valid;
		store->records    = std::move(records);
		*out              = store.release();
		return KYTY_SHADER_OK;
	});
}

void kyty_shader_store_close(kyty_shader_store* store) {
	delete store;
}

kyty_shader_status kyty_shader_store_get_info(const kyty_shader_store* store, kyty_shader_store_info* out) {
	if (store == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (out->struct_size < sizeof(*out)) return KYTY_SHADER_ERROR_ABI;
	const auto size = out->struct_size;
	*out            = store->info;
	out->struct_size = size;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_store_get_record(const kyty_shader_store* store, uint32_t index,
                                                kyty_shader_store_record* out) {
	if (store == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (index >= store->records.size()) return KYTY_SHADER_ERROR_NOT_FOUND;
	const auto& r = store->records[index];
	*out          = {};
	out->type     = r.type;
	if (r.type == static_cast<uint8_t>(Store::Record::Module) ||
	    r.type == static_cast<uint8_t>(Store::Record::FailedProgram)) {
		out->key = FromKey(r.key);
	}
	out->module_id   = r.module_id;
	out->spirv_words = r.spirv_words;
	out->plan_size   = r.plan_size;
	if (r.type == static_cast<uint8_t>(Store::Record::GraphicsPipeline)) {
		out->pipeline_key      = r.pipeline_key.data();
		out->pipeline_key_size = static_cast<uint32_t>(r.pipeline_key.size());
	}
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_store_find_module(const kyty_shader_store* store, uint64_t module_id,
                                                 uint32_t* index) {
	if (store == nullptr || index == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	const auto found = store->module_index.find(module_id);
	if (found == store->module_index.end()) return KYTY_SHADER_ERROR_NOT_FOUND;
	*index = found->second;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_store_find_program(const kyty_shader_store* store,
                                                  const kyty_shader_program_key* key, uint32_t* index) {
	if (store == nullptr || key == nullptr || index == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	const auto fields = ToKey(*key);
	for (uint32_t i = 0; i < store->records.size(); ++i) {
		const auto& r = store->records[i];
		if (r.type == static_cast<uint8_t>(Store::Record::Module) && r.plan_size != 0 && r.key == fields) {
			*index = i;
			return KYTY_SHADER_OK;
		}
	}
	return KYTY_SHADER_ERROR_NOT_FOUND;
}

kyty_shader_status kyty_shader_store_load_module(const kyty_shader_store* store, uint32_t index,
                                                 kyty_shader_module** out, kyty_shader_error* error) {
	if (store == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	if (index >= store->records.size() ||
	    store->records[index].type != static_cast<uint8_t>(Store::Record::Module)) {
		return Fail(error, KYTY_SHADER_ERROR_NOT_FOUND, "no module record at this index");
	}
	return Guarded(error, [&]() -> kyty_shader_status {
		const auto&          r = store->records[index];
		std::vector<uint8_t> raw;
		if (!Decompress(r.frame, raw)) return Fail(error, KYTY_SHADER_ERROR_DECODE, "record does not decompress");
		IR::Reader reader {raw};
		auto       type = Store::Record::Module;
		KeyFields  key;
		std::vector<uint8_t> plan;
		auto       module = std::make_unique<kyty_shader_module>();
		IR::IoAll(reader, type);
		Store::IoKey(reader, key);
		IR::IoAll(reader, plan);
		Store::IoModuleRecord(reader, module->id, module->info, module->specialization,
		                      module->rect_parameters, module->mesh_task);
		IR::IoAll(reader, module->spirv);
		if (!reader.ok || !reader.bytes.empty()) {
			return Fail(error, KYTY_SHADER_ERROR_DECODE, "module record does not decode");
		}
		module->Finish();
		*out = module.release();
		return KYTY_SHADER_OK;
	});
}

kyty_shader_status kyty_shader_store_load_plan(const kyty_shader_store* store, uint32_t index,
                                               kyty_shader_plan** out, kyty_shader_error* error) {
	if (store == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	if (index >= store->records.size() ||
	    store->records[index].type != static_cast<uint8_t>(Store::Record::Module)) {
		return Fail(error, KYTY_SHADER_ERROR_NOT_FOUND, "no module record at this index");
	}
	const auto& r = store->records[index];
	if (r.plan_size == 0) return Fail(error, KYTY_SHADER_ERROR_NOT_FOUND, "record holds no plan");
	return Guarded(error, [&]() -> kyty_shader_status {
		std::vector<uint8_t> raw;
		if (!Decompress(r.frame, raw)) return Fail(error, KYTY_SHADER_ERROR_DECODE, "record does not decompress");
		IR::ResourcePlan plan;
		if (!IR::LoadResourcePlan(std::span(raw).subspan(r.plan_offset, r.plan_size), plan)) {
			return Fail(error, KYTY_SHADER_ERROR_DECODE, "resource plan bytes did not load");
		}
		*out = new kyty_shader_plan {NewPlanHolder(std::move(plan))};
		return KYTY_SHADER_OK;
	});
}

} // extern "C"

// ----------------------------------------------------------------------------------------------
// Recipes reader

namespace {
struct RecipeCode {
	std::vector<uint32_t> code, back_code;
};
struct RecipeVariant {
	KeyFields                   key;
	uint32_t                    wave_size = 64, user_data_base = 0, window_begin = 0, window_end = 32;
	std::vector<uint32_t>       user_data;
	std::vector<uint8_t>        specialization; // re-encoded ResourceSpecialization
	uint64_t                    id = 0;
	std::vector<uint8_t>        input;
	const RecipeCode*           code = nullptr;
};
} // namespace

struct kyty_shader_recipes {
	kyty_shader_recipes_info                                 info {};
	std::unordered_map<uint64_t, std::unique_ptr<RecipeCode>> codes;
	std::vector<RecipeVariant>                               variants;
	std::vector<std::array<uint8_t, 548>>                    pipelines;
};

extern "C" {

kyty_shader_status kyty_shader_recipes_open(const char* path, kyty_shader_recipes** out,
                                            kyty_shader_error* error) {
	if (path == nullptr || out == nullptr) return Fail(error, KYTY_SHADER_ERROR_INVALID_ARGUMENT, "null argument");
	return Guarded(error, [&]() -> kyty_shader_status {
		std::error_code ec;
		if (!std::filesystem::exists(std::filesystem::path(path), ec)) {
			return Fail(error, KYTY_SHADER_ERROR_IO, "recipes file not found");
		}
		const auto file  = DriverCacheFile::Map(std::filesystem::path(path));
		const std::span<const uint8_t> bytes(file.data, file.size);
		IR::Writer header;
		IR::IoAll(header, Store::RecipeMagic);
		if (bytes.size() < header.bytes.size() ||
		    !std::equal(header.bytes.begin(), header.bytes.end(), bytes.begin())) {
			return Fail(error, KYTY_SHADER_ERROR_DECODE, "not a recipes file (magic)");
		}
		auto   recipes = std::make_unique<kyty_shader_recipes>();
		size_t valid   = header.bytes.size();
		// Pointers to code records are resolved at the end: the last Code record of a key wins.
		std::vector<uint64_t> variant_code_keys;
		std::vector<uint8_t>  raw;
		for (const auto frame: Frames(bytes.subspan(header.bytes.size()))) {
			if (!Decompress(frame, raw)) break;
			IR::Reader reader {raw};
			auto       type = Store::RecipeRecord::Code;
			IR::IoAll(reader, type);
			bool ok = false;
			switch (type) {
				case Store::RecipeRecord::Code: {
					auto     stage = ShaderType::Unknown;
					uint64_t hash  = 0;
					auto     code  = std::make_unique<RecipeCode>();
					IR::IoAll(reader, stage, hash, code->code, code->back_code);
					if ((ok = reader.ok && reader.bytes.empty())) {
						recipes->codes[Store::RecipeCodeKey(stage, hash)] = std::move(code);
					}
					break;
				}
				case Store::RecipeRecord::Variant: {
					// Field order: pipelineSerialization.cpp RecordRecipe / OpenRecipes.
					RecipeVariant              v;
					IR::ResourceSpecialization spec;
					Store::IoKey(reader, v.key);
					IR::IoAll(reader, v.wave_size, v.user_data_base, v.user_data, v.window_begin,
					          v.window_end, spec, v.id, v.input);
					if ((ok = reader.ok && reader.bytes.empty())) {
						v.specialization = Encode(spec);
						variant_code_keys.push_back(Store::RecipeCodeKey(v.key.stage, v.key.hash));
						recipes->variants.push_back(std::move(v));
					}
					break;
				}
				case Store::RecipeRecord::Pipeline: {
					std::array<uint8_t, 548> key {};
					reader.Raw(key.data(), key.size());
					if ((ok = reader.ok && reader.bytes.empty())) recipes->pipelines.push_back(key);
					break;
				}
				default: break;
			}
			if (!ok) break;
			valid += frame.size();
		}
		for (size_t i = 0; i < recipes->variants.size(); ++i) {
			const auto found = recipes->codes.find(variant_code_keys[i]);
			if (found != recipes->codes.end()) recipes->variants[i].code = found->second.get();
		}
		auto& info          = recipes->info;
		info.struct_size    = sizeof(info);
		info.code_count     = static_cast<uint32_t>(recipes->codes.size());
		info.variant_count  = static_cast<uint32_t>(recipes->variants.size());
		info.pipeline_count = static_cast<uint32_t>(recipes->pipelines.size());
		info.file_size      = bytes.size();
		info.valid_bytes    = valid;
		*out                = recipes.release();
		return KYTY_SHADER_OK;
	});
}

void kyty_shader_recipes_close(kyty_shader_recipes* recipes) {
	delete recipes;
}

kyty_shader_status kyty_shader_recipes_get_info(const kyty_shader_recipes* recipes,
                                                kyty_shader_recipes_info* out) {
	if (recipes == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (out->struct_size < sizeof(*out)) return KYTY_SHADER_ERROR_ABI;
	const auto size  = out->struct_size;
	*out             = recipes->info;
	out->struct_size = size;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_recipes_get(const kyty_shader_recipes* recipes, uint32_t index,
                                           kyty_shader_recipe* out) {
	if (recipes == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (index >= recipes->variants.size()) return KYTY_SHADER_ERROR_NOT_FOUND;
	const auto& v           = recipes->variants[index];
	*out                    = {};
	out->key                = FromKey(v.key);
	out->wave_size          = v.wave_size;
	out->user_data_base     = v.user_data_base;
	out->user_data          = v.user_data.empty() ? nullptr : v.user_data.data();
	out->user_data_count    = static_cast<uint32_t>(v.user_data.size());
	if (v.code != nullptr) {
		out->code             = v.code->code.data();
		out->code_dwords      = static_cast<uint32_t>(v.code->code.size());
		out->back_code        = v.code->back_code.empty() ? nullptr : v.code->back_code.data();
		out->back_code_dwords = static_cast<uint32_t>(v.code->back_code.size());
	}
	out->window              = {v.window_begin, v.window_end};
	out->specialization      = v.specialization.data();
	out->specialization_size = static_cast<uint32_t>(v.specialization.size());
	out->module_id           = v.id;
	out->input_info          = v.input.empty() ? nullptr : v.input.data();
	out->input_info_size     = static_cast<uint32_t>(v.input.size());
	out->input_info_usable   = v.input.size() == InputInfoSize(v.key.stage) ? 1 : 0;
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_recipes_get_pipeline(const kyty_shader_recipes* recipes, uint32_t index,
                                                    const uint8_t** key, uint32_t* key_size) {
	if (recipes == nullptr || key == nullptr || key_size == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (index >= recipes->pipelines.size()) return KYTY_SHADER_ERROR_NOT_FOUND;
	*key      = recipes->pipelines[index].data();
	*key_size = static_cast<uint32_t>(recipes->pipelines[index].size());
	return KYTY_SHADER_OK;
}

kyty_shader_status kyty_shader_recipe_translate_input(const kyty_shader_recipe* recipe,
                                                      kyty_shader_translate_input* out) {
	if (recipe == nullptr || out == nullptr) return KYTY_SHADER_ERROR_INVALID_ARGUMENT;
	if (recipe->code == nullptr) return KYTY_SHADER_ERROR_NOT_FOUND;
	*out                    = {};
	out->struct_size        = sizeof(*out);
	out->stage              = recipe->key.stage;
	out->code               = recipe->code;
	out->code_dwords        = recipe->code_dwords;
	out->back_code          = recipe->back_code;
	out->back_code_dwords   = recipe->back_code_dwords;
	out->input_info         = recipe->input_info;
	out->input_info_size    = recipe->input_info_size;
	out->user_data          = recipe->user_data;
	out->user_data_count    = recipe->user_data_count;
	out->user_data_base     = recipe->user_data_base;
	out->wave_size          = recipe->wave_size;
	out->shader_hash        = recipe->key.hash;
	out->static_state       = recipe->key.static_state;
	out->static_state_count = recipe->key.static_state_count;
	return KYTY_SHADER_OK;
}

} // extern "C"
