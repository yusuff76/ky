#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERSTOREFORMAT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERSTOREFORMAT_H_

// The shader store's and the recipes' on-disk format and the module id formula, without the
// pipeline cache: shared by pipelineSerialization.cpp / pipelineCache.cpp (which write and read
// the files in a game run) and the translator library's C ABI (graphics/shader_capi, which reads
// them offline and computes the same ids). Header-only; depends on the translator headers only.

#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <cstdlib>
#include <fmt/format.h>
#include <span>
#include <string>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::ShaderStore {

// Store records. Each is a Frame, then a zstd frame of [Record type][fields]:
//   Module:             IoKey, plan (u32 size + bytes; empty except in a program's first record),
//                       IoModuleRecord fields, SPIR-V (u32 word count + words)
//   GraphicsPipeline:   GraphicsPipelineKey as raw bytes (548)
//   TessellationLayout: layout key (u64), ShaderTessellationInputInfo
//   FailedProgram:      FailureRecord (shaderStoreFailureCache.h)
enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout, FailedProgram };

// Precedes each record's zstd frame (store and recipes alike).
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};
static_assert(sizeof(Frame) == 16);

// The store's own format: what pipelineSerialization.cpp and pipelineCache.cpp make of the
// translator's output. KYTY_SHADER_CACHE_STAMP names the translator alone (the sources under
// graphics/shader and the guest_gpu definitions they include), so it no longer changes when this
// code does. BUMP THIS whenever any of these change:
//   - the record framing or the fields of a record (Frame, Record, IoKey, IoModuleRecord, the store
//     header);
//   - GraphicsPipelineKey or a struct in it, which records hold as raw bytes (the asserts in
//     pipelineSerialization.cpp fail when their layout changes);
//   - the module id formula (ModuleId below: PipelineCache::CompileModule, ReplayRecipe);
//   - what a translation is given (the CompileOptions of PipelineCache::GetProgramImpl and of the
//     translations ahead, SpirvProfile's meaning for the same bytes).
// Version 1 leaves the header as it was before the constant existed. Version 2 adds the negative
// FailedProgram record to the record stream; translator capability generations travel inside that
// record and do not change the header again. Version 3 adds the shared-memory storage bit to the
// serialized compute static_state (IoKey); a store from an earlier version must not serve it.
constexpr uint64_t StoreFormatVersion = 3;

// The translator's code-generation switches read from the environment that Profile does not
// hold: a store written with one of them changed must not serve a run without it. Each switch
// away from its default changes the key; the defaults leave it as it was. A new switch of this
// kind in the translator belongs here.
inline uint64_t CodegenSwitches() {
	const auto env = [](const char* name) {
		const char* value = std::getenv(name);
		return value != nullptr ? value : "";
	};
	uint64_t switches = 0;
	// F16StoreClampEnabled.
	if (ShaderRecompiler::IR::F16StoreClampEnabled()) switches |= 1u;
	// PixelQuadDppEnabled (spirvEmitterFlow.cpp).
	if (env("KYTY_PS_QUAD_DPP")[0] != 0 && env("KYTY_PS_QUAD_DPP")[0] != '0') switches |= 2u;
	// MovrelLaneBoundsEnabled (ConstantPropagation.cpp).
	if (env("KYTY_MOVREL_LANE_BOUNDS")[0] == '0') switches |= 4u;
	// ExecSelectsEnabled (ShaderRecompiler.cpp).
	if (env("KYTY_EXEC_SELECTS")[0] == '0' || env("KYTY_EXEC_SELECT_ELIM")[0] == '0') {
		switches |= 8u;
	}
	// IndirectFormattedStoresEnabled (ShaderIR.h).
	if (ShaderRecompiler::IR::IndirectFormattedStoresEnabled()) switches |= 32u;
	// FiniteBufferDescriptorsEnabled (ShaderIR.h).
	if (ShaderRecompiler::IR::FiniteBufferDescriptorsEnabled()) switches |= uint64_t {1} << 32u;
	// F16PackNativeEnabled (ShaderIR.h).
	if (ShaderRecompiler::IR::F16PackNativeEnabled()) switches |= 16u;
	// GraphicContext::ComputeWave64HalvesForced.
	if (env("KYTY_COMPUTE_WAVE64_HALVES")[0] == '1') switches |= 32u;
	// WideLoadsEnabled (ShaderIR.h).
	if (ShaderRecompiler::IR::WideLoadsEnabled()) switches |= uint64_t {1} << 33u;
	// ReadOnlyBuffersEnabled (ShaderIR.h).
	if (ShaderRecompiler::IR::ReadOnlyBuffersEnabled()) switches |= uint64_t {1} << 34u;
	return switches;
}

inline uint64_t CodegenSwitchKey() {
	uint64_t key = CodegenSwitches() * 0x9e3779b97f4a7c15ull;
	// Ballot guards change the SPIR-V of most modules but are not part of Profile (whose bytes
	// stay those of stores written without them).
	constexpr uint64_t BallotGuardsStamp = 0x62616c6c6f740001ull;
	if (ShaderRecompiler::Spirv::BallotGuardsEnabled()) key ^= BallotGuardsStamp;
	// The loop iteration limit is a constant in every module with a loop (0: no guard at all).
	if (const auto limit = ShaderRecompiler::Spirv::LoopIterationLimit();
	    limit != ShaderRecompiler::Spirv::DefaultLoopIterationLimit) {
		constexpr uint64_t LoopLimitStamp = 0x6c6f6f706c696d00ull;
		key ^= LoopLimitStamp ^ (uint64_t {limit} * 0xff51afd7ed558ccdull);
		key ^= ShaderRecompiler::Spirv::LoopIterationShaderHash() * 0xc2b2ae3d27d4eb4full;
	}
	return key;
}

// The store header's first field: the stamp of the translator mixed with the switches and the
// format version. The header is IoAll(KeyedStamp(stamp), Spirv::Profile,
// maxComputeSharedMemorySize as uint32_t).
inline uint64_t KeyedStamp(uint64_t stamp) {
	return stamp ^ CodegenSwitchKey() ^ ((StoreFormatVersion - 1) * 0xc2b2ae3d27d4eb4full);
}

// A store per set of switches: with one file, runs with and without a switch would discard each
// other's store at every start. The store file is <title><Variant()>.shaders.
inline std::string Variant() {
	const auto switches = CodegenSwitches();
	auto variant = switches == 0 ? std::string {} : fmt::format("-sw{:x}", switches);
	// A loop iteration limit away from the default (KYTY_SHADER_LOOP_LIMIT) gets its own file too.
	if (const auto limit = ShaderRecompiler::Spirv::LoopIterationLimit();
	    limit != ShaderRecompiler::Spirv::DefaultLoopIterationLimit) {
		variant += fmt::format("-loop{}", limit);
		if (const auto shader = ShaderRecompiler::Spirv::LoopIterationShaderHash(); shader != 0) {
			variant += fmt::format("-{:016x}", shader);
		}
	}
	return variant;
}

// Record fields, shared by writing and reading. Key: PipelineCache::ProgramKey or any struct with
// the fields (stage, hash, user_data_count, static_state) in that order.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	ShaderRecompiler::IR::IoAll(io, stage, hash, user_data_count, static_state);
}

// A Module record's fields after the plan: module id, CompiledShaderInfo, ResourceSpecialization,
// rect-list parameters, mesh task flag.
template <class S, class Id, class Info, class Specialization, class Rect, class Mesh>
void IoModuleRecord(S& io, Id& id, Info& info, Specialization& specialization, Rect& rect_parameters,
                    Mesh& mesh_task) {
	ShaderRecompiler::IR::IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

// The same inputs give the same module id across runs (PipelineCache::CompileModule; recipes
// without function code). BUMP StoreFormatVersion WHEN THIS FORMULA CHANGES: stored modules and
// pipeline keys carry these ids.
inline uint64_t ModuleId(ShaderType stage, uint64_t hash, uint32_t user_data_count,
                         const std::vector<uint32_t>& static_state, uint32_t push_data_start_dword,
                         const ShaderRecompiler::IR::ResourceSpecialization& specialization,
                         std::span<const uint32_t> function_code = {}) {
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, stage, hash, user_data_count, static_state,
	                            push_data_start_dword, specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	return XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());
}

// Recipes (<title>.recipes beside the store): the header is IoAll(RecipeMagic), then Frames of
// [RecipeRecord type][fields]:
//   Code:     stage, hash, code (vector<u32>), back_code (vector<u32>)
//   Variant:  IoKey, wave_size, user_data_base, user_data (vector<u32>), window.begin, window.end,
//             ResourceSpecialization, module id (u64), input (vector<u8>: the stage's
//             Shader{Vertex,Pixel,Compute}InputInfo bytes with `stage` zeroed)
//   Pipeline: GraphicsPipelineKey as raw bytes
enum class RecipeRecord : uint8_t { Code, Variant, Pipeline };

constexpr uint64_t RecipeMagic = 0x3150435259544b59ull; // "YKTYRCP1"

inline uint64_t RecipeCodeKey(ShaderType stage, uint64_t hash) {
	return hash ^ (uint64_t {static_cast<uint8_t>(stage)} * 0x9e3779b97f4a7c15ull);
}

} // namespace Libs::Graphics::ShaderStore

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERSTOREFORMAT_H_ */
