#include "graphics/guest_gpu/command_processor/psviOracle.h"
#include "common/compilePause.h"

#include "common/cpuReplay.h"
#include "common/perfSummary.h"
#include "common/shaderCompileStatus.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderStoreFormat.h"
#include "graphics/host_gpu/renderer/cache/srtReadStats.h"
#include "graphics/host_gpu/renderer/pipeline/srtGpuForward.h"
#include "graphics/host_gpu/renderer/pipeline/materializationMemo.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineBinaryStore.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/shaderStoreFailureCache.h"

#include "common/assert.h"
#include "common/faultReport.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/createStats.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/floatMinMaxProbe.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <csetjmp>
#include <cstdlib>
#include <algorithm>
#include <thread>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#if defined(__linux__)
#include <execinfo.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#include <fmt/format.h>
#include <limits>
#include <ranges>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <utility>
#include <vector>
#include <xxhash.h>
#include "common/runtimeToggles.h"
#include "graphics/host_gpu/readWatchFilter.h"

namespace Common {
extern thread_local std::jmp_buf* g_dbg_recover;
}

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

bool ShaderKeyIndexEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SHADER_KEY_INDEX");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	const SrtReadStats::SiteScope site(SrtReadStats::Site::Table);
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

uint32_t EnvironmentCount(const char* name, uint32_t fallback, uint32_t maximum) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == '\0' || *text == '-') return fallback;
	char* end = nullptr;
	const auto value = std::strtoul(text, &end, 10);
	return end != text && *end == '\0' && value <= maximum ? static_cast<uint32_t>(value) : fallback;
}

bool MaterializationMemoEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_MATERIALIZE_MEMO");
		return value != nullptr && value[0] == '1' && value[1] == '\0';
	}();
	return enabled;
}

bool MayUseHeapRows(const ShaderRecompiler::IR::ResourcePlan& plan) {
	using namespace ShaderRecompiler::IR;
	if (plan.info.uses_heap_rows) return true;
	for (const auto& source: plan.descriptor_sources) {
		const auto* indirect = source.indirect_descriptor ? &*source.indirect_descriptor : nullptr;
		if (indirect == nullptr) continue;
		if (!indirect->table_maximum) return true;
		const uint64_t children = indirect->pointer_table.has_value()
		                              ? std::max<uint64_t>(indirect->pointer_table->count, 1u)
		                              : std::max<size_t>(indirect->sources.size(), 1u);
		if (*indirect->table_maximum >= MaxIndirectDescriptorProbes ||
		    children > MaxIndirectDescriptorProbes / (uint64_t {*indirect->table_maximum} + 1u)) {
			return true;
		}
	}
	return false;
}

bool CanMemoizePlan(const ShaderRecompiler::IR::ResourcePlan& plan) {
	// Native walker loads and call-source reads do not pass through the callback hashed by the
	// memo's race check. Heap-row selection is owned by the GPU report and is not memoized yet.
	return plan.srt_reads.empty() && plan.srt_captures == 0 && plan.source_reads.empty() &&
	       !MayUseHeapRows(plan);
}

// SRT walker loads from pages that share GPU-written bytes: served like the fault handler serves
// them, without the fault. A walk ahead (lookahead) takes the backing's bytes, which the command
// thread checks before it uses the walk.
static bool GuardedWalkerLoad(uint64_t address, uint32_t& value) {
	if (ShaderRecompiler::IR::SrtSpeculativeThread()) {
		return Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value));
	}
	if (SrtReadStats::Enabled()) {
		const SrtReadStats::SiteScope site(SrtReadStats::Site::Walker);
		SrtReadStats::ResetPath();
		const bool ok = Libs::LibKernel::Memory::TryReadBufferBacking(address, &value, sizeof(value));
		if (ok && SrtReadStats::LastPath() != SrtReadStats::Path::None) {
			SrtReadStats::NoteWalkerValue(value);
		}
		return ok;
	}
	return Libs::LibKernel::Memory::TryReadBufferBacking(address, &value, sizeof(value));
}

// A walker load whose value only fills a flattened-SRT word (SrtWalker's forwarded load). With
// SRT GPU forwarding active for the walk and the GPU's copy of the dword newest, the word is left
// to a GPU copy after the upload instead of reading it back; otherwise it is served as above.
static bool ForwardedWalkerLoad(uint64_t address, uint32_t flat_offset, uint32_t& value) {
	using SrtGpuForward::Mode;
	const auto mode = SrtGpuForward::Active();
	if (mode == Mode::Off || !SrtGpuForward::ForwardAllowed() || ShaderRecompiler::IR::SrtSpeculativeThread() ||
	    !Libs::LibKernel::Memory::HasGpuDirtyBytes(address, sizeof(value)) ||
	    !Libs::LibKernel::Memory::CanCopyGpuWord(address)) {
		return GuardedWalkerLoad(address, value);
	}
	if (mode == Mode::Verify) {
		// The walk uses the bytes read back; the GPU copy is only compared with them.
		if (!GuardedWalkerLoad(address, value)) return false;
		SrtGpuForward::Defer(flat_offset, address, value);
		return true;
	}
	// The word is overwritten on the GPU; the walk keeps the backing's (stale) bytes meanwhile.
	value = 0;
	(void)Libs::LibKernel::Memory::TryReadBacking(address, &value, sizeof(value));
	SrtGpuForward::Defer(flat_offset, address, 0);
	return true;
}

// A walker load only branch conditions use (SrtWalker's branch load): with branch union active for
// the walk and its readback about to flush, it is left unknown and its flattened-SRT words are
// copied on the GPU; otherwise it is served as above.
static bool BranchWalkerLoad(uint64_t address, const std::vector<uint32_t>& flat_words, uint32_t& value,
                             bool& unknown) {
	unknown = false;
	if (!SrtGpuForward::BranchActive() || ShaderRecompiler::IR::SrtSpeculativeThread() ||
	    SrtGpuForward::Active() == SrtGpuForward::Mode::Off ||
	    !Libs::LibKernel::Memory::WouldFlushRead(address, sizeof(value)) ||
	    (!flat_words.empty() && !Libs::LibKernel::Memory::CanCopyGpuWord(address))) {
		return GuardedWalkerLoad(address, value);
	}
	for (const auto word: flat_words) SrtGpuForward::Defer(word, address, 0);
	SrtGpuForward::NoteBranchUnknown();
	SrtGpuForward::Add(SrtGpuForward::Counter::UnionUnknowns);
	unknown = true;
	return true;
}

// What lookahead reads and checks through: the backing store (as the walks here read it when the
// GPU owns none of the bytes) and the buffer cache's GPU-written ranges.
static Lookahead::Hooks LookaheadHooks() {
	return {
	    .read      = [](uint64_t address, void* data, uint64_t size) {
                return Libs::LibKernel::Memory::TryReadBacking(address, data, size);
	    },
	    .view      = [](uint64_t address, uint64_t size) {
                return Libs::LibKernel::Memory::TryGetBackingView(address, size);
	    },
	    .gpu_owned = [](uint64_t address, uint64_t size) {
		    return Libs::LibKernel::Memory::HasGpuDirtyBytes(address, size);
	    },
	};
}

// The walker guard is on by default. KYTY_WALKER_GUARD=0 turns it off, =verify also walks plainly
// and compares. A walker_guard=0|1 line in KYTY_TOGGLE_FILE switches it at run time (verify stays
// verify when switched on). With either variable set, the guard counts its loads and prints the
// counts every 2^18 program lookups; otherwise it counts nothing.
static void UpdateWalkerGuard() {
	using ShaderRecompiler::IR::SrtWalkerGuardMode;
	static const char*              env      = std::getenv("KYTY_WALKER_GUARD");
	static const bool               report   = env != nullptr || Common::RuntimeToggles::Enabled();
	static const SrtWalkerGuardMode env_mode = [] {
		ShaderRecompiler::IR::SetSrtWalkerGuard(ReadWatchFilter::g_counts, ReadWatchFilter::SlotCount,
		                                        GuardedWalkerLoad);
		ShaderRecompiler::IR::SetSrtWalkerForwardedLoad(ForwardedWalkerLoad);
		ShaderRecompiler::IR::SetSrtWalkerBranchLoad(BranchWalkerLoad);
		ShaderRecompiler::IR::SetSrtWalkerGuardCounting(report);
		const auto mode = env == nullptr || env[0] == 0 ? SrtWalkerGuardMode::On
		                  : env[0] == '0'               ? SrtWalkerGuardMode::Off
		                  : env[0] == 'v'               ? SrtWalkerGuardMode::Verify
		                                                : SrtWalkerGuardMode::On;
		ShaderRecompiler::IR::SetSrtWalkerGuardMode(mode);
		return mode;
	}();
	static uint32_t calls = 0;
	if ((calls++ & 0xffu) != 0) return;
	if (Common::RuntimeToggles::Enabled()) {
		const int toggle = Common::RuntimeToggles::Find("walker_guard");
		if (toggle >= 0) {
			ShaderRecompiler::IR::SetSrtWalkerGuardMode(
			    toggle == 0 ? SrtWalkerGuardMode::Off
			                : (env_mode == SrtWalkerGuardMode::Verify ? env_mode : SrtWalkerGuardMode::On));
		}
	}
	if (report && (calls & 0x3ffffu) == 1) {
		const auto stats = ShaderRecompiler::IR::GetSrtWalkerGuardStats();
		std::fprintf(stderr,
		             "[walker-guard] %" PRIu64 " walks, %" PRIu64 " loads served, %" PRIu64
		             " passed on, %" PRIu64 " walks verified, %" PRIu64 " mismatches\n",
		             stats.walks, stats.served, stats.declined, stats.verified, stats.mismatches);
	}
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

} // namespace

// KYTY_LDS_SYNC=0 drops the LDS ordering of wave64 programs run as halves (Profile::lds_lane_sync).
static bool LdsLaneSyncEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_LDS_SYNC");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// The probe dispatches the min/max edge matrix on the device once; the vendor id says
	// nothing about how a driver's NMin/NMax treat NaN sources and signed zero.
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .float_min_max          = ProbeFloatMinMax(graphics),
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .ray_query              = graphics.ray_query_enabled,
	        .compute_derivative_quads  = graphics.compute_derivative_quads_enabled,
	        .compute_derivative_linear = graphics.compute_derivative_linear_enabled,
	        .lds_lane_sync             = LdsLaneSyncEnabled(),
	        .image_heap_capacity       = ImageHeapCapacity(graphics)};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ShaderStoreVariant() + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

ShaderModule& PipelineCache::Program::Adopt(ShaderModule&& module) {
	auto& added = modules.emplace_back(std::move(module));
	if (ShaderKeyIndexEnabled()) {
		added.specialization_hash = HashShaderValue(added.specialization);
		added.function_code_hash  = HashShaderWords(added.function_code);
		module_index.Add(added.specialization_hash, &added);
	}
	return added;
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	bool changed = revision != call_source->revision;
	if (changed) materialization_memo.Clear();
	// KYTY_CALL_LINK_REUSE=0: every callee-set switch translates the program again.
	static const bool reuse = [] {
		const char* value = std::getenv("KYTY_CALL_LINK_REUSE");
		return value == nullptr || value[0] != '0';
	}();
	if (changed && reuse) {
		// The plan belongs to the link being left: keep it by that link's id while
		// call_source keeps the link, and bring back the plan of a link seen before.
		std::erase_if(call_plans, [&](const auto& entry) {
			return entry.first != call_source->revision &&
			       std::ranges::none_of(call_source->previous_links,
			                            [&](const auto& link) { return link.id == entry.first; });
		});
		if (std::ranges::any_of(call_source->previous_links,
		                        [&](const auto& link) { return link.id == revision; })) {
			call_plans.insert_or_assign(revision, std::move(resource_plan));
		}
		if (const auto plan = call_plans.find(call_source->revision); plan != call_plans.end()) {
			resource_plan = std::move(plan->second);
			call_plans.erase(plan);
			changed = false;
		}
	}
	resource_plan.source_reads = call_source->reads;
	if (ShaderKeyIndexEnabled() && (revision != call_source->revision || function_code_hash == 0)) {
		function_code_hash = HashShaderWords(FunctionCode());
	}
	// KYTY_CALL_STATS=1: how often call shaders link, reuse a link or translate, on stderr.
	static const bool stats = std::getenv("KYTY_CALL_STATS") != nullptr;
	if (stats) {
		static uint64_t refreshes = 0, switches = 0, translations = 0;
		refreshes++;
		switches += revision != call_source->revision ? 1u : 0u;
		translations += changed ? 1u : 0u;
		if ((refreshes & 0x3fffu) == 0) {
			std::fprintf(stderr,
			             "[call-stats] %" PRIu64 " dispatches of call shaders, %" PRIu64
			             " callee-set switches, %" PRIu64 " needing translation, %" PRIu64
			             " links made by this shader\n",
			             refreshes, switches, translations, call_source->links_made);
		}
	}
	return changed;
}


bool PipelineCache::Program::Materialize(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                         ShaderRecompiler::IR::MemoryChangeSource* memory_changes,
                                         Lookahead* lookahead) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Walk);
	using Common::PerfSummary::Add;
	using Common::PerfSummary::Counter;
	resources.gpu_forward.clear();
	resources.gpu_forward_expected.clear();
	resources.branch_union = false;
	const auto forward_mode = SrtGpuForward::Refresh();
	const auto branch_mode  = SrtGpuForward::BranchRefresh();
	if (forward_mode != SrtGpuForward::Mode::Off || branch_mode != SrtGpuForward::Mode::Off) {
		// Compute only, and not where host code reads flattened-SRT words (global bases, TLAS
		// headers): those words must hold the real bytes when the host reads them.
		const auto& info = resource_plan.info;
		if (resource_plan.stage == ShaderType::Compute &&
		    !resource_plan.srt_reads.empty() && info.address_bases.empty() &&
		    info.ray_query_tlases.empty() && !info.bvh) {
			const SrtReadStats::ProgramScope program(resource_plan.shader_hash);
			using SrtGpuForward::Counter;
			struct BranchScope {
				explicit BranchScope(bool active) { SrtGpuForward::SetBranchActive(active); }
				~BranchScope() { SrtGpuForward::SetBranchActive(false); }
				BranchScope(const BranchScope&)            = delete;
				BranchScope& operator=(const BranchScope&) = delete;
			};
			bool done = false;
			if (branch_mode == SrtGpuForward::Mode::Verify) {
				// The union walk first, then the plain walk whose results are used: every resource the
				// plain walk binds must be bound identically by the union walk.
				ShaderRecompiler::IR::ResourceSnapshot union_resources;
				bool                                   union_done = false, union_used = false;
				{
					SrtGpuForward::Scope scope(SrtGpuForward::Mode::On, forward_mode == SrtGpuForward::Mode::On);
					BranchScope          branch(true);
					union_done = MaterializeHere(runtime, memory_changes);
					union_used = SrtGpuForward::TakeBranchUnknown();
					if (union_done && union_used) union_resources = resources;
				}
				{
					SrtGpuForward::Scope scope(forward_mode == SrtGpuForward::Mode::Verify ? forward_mode
					                                                                       : SrtGpuForward::Mode::Off);
					done = MaterializeHere(runtime, memory_changes);
					if (done) scope.Take(resources.gpu_forward, resources.gpu_forward_expected);
				}
				if (union_used && union_done && done) {
					const auto covers = [](const std::vector<ShaderRecompiler::IR::DescriptorValue>& plain,
					                       const std::vector<ShaderRecompiler::IR::DescriptorValue>& joined) {
						if (plain.size() != joined.size()) return false;
						for (size_t i = 0; i < plain.size(); ++i) {
							const bool active = std::ranges::any_of(plain[i].dwords, [](uint32_t w) { return w != 0; });
							if (active && !(plain[i] == joined[i])) return false;
						}
						return true;
					};
					SrtGpuForward::Add(Counter::UnionVerified);
					if (!covers(resources.buffers, union_resources.buffers) ||
					    !covers(resources.images, union_resources.images) ||
					    !covers(resources.samplers, union_resources.samplers)) {
						SrtGpuForward::Add(Counter::UnionMismatches);
						static uint32_t logged = 0;
						if (logged++ < 16) {
							std::fprintf(stderr, "[srtgpu-union] VERIFY MISMATCH shader %016" PRIx64 "\n",
							             resource_plan.shader_hash);
						}
					}
				} else if (union_used && !union_done) {
					SrtGpuForward::Add(Counter::UnionFallbacks);
				}
			} else {
				const bool branch = branch_mode == SrtGpuForward::Mode::On;
				{
					SrtGpuForward::Scope scope(forward_mode != SrtGpuForward::Mode::Off ? forward_mode
					                                                                    : SrtGpuForward::Mode::On,
					                           forward_mode != SrtGpuForward::Mode::Off);
					BranchScope          branch_scope(branch);
					// Without forwarding on, only the branch loads' own words are deferred.
					done = MaterializeHere(runtime, memory_changes);
					const bool used = SrtGpuForward::TakeBranchUnknown();
					if (done) {
						scope.Take(resources.gpu_forward, resources.gpu_forward_expected);
						resources.branch_union = used;
						if (used) SrtGpuForward::Add(Counter::UnionWalks);
					} else if (used) {
						SrtGpuForward::Add(Counter::UnionFallbacks);
					}
					if (!done && used) {
						resources.gpu_forward.clear();
						resources.gpu_forward_expected.clear();
					}
				}
				if (!done && branch) {
					// The union walk failed: walk plainly (with forwarding as configured).
					SrtGpuForward::Scope scope(forward_mode);
					done = MaterializeHere(runtime, memory_changes);
					if (done && forward_mode != SrtGpuForward::Mode::Off) {
						scope.Take(resources.gpu_forward, resources.gpu_forward_expected);
					}
				}
			}
			SrtGpuForward::Add(SrtGpuForward::Counter::Walks);
			if (!resources.gpu_forward.empty()) {
				SrtGpuForward::Add(SrtGpuForward::Counter::WalksDeferred);
				SrtGpuForward::Add(SrtGpuForward::Counter::Deferred, resources.gpu_forward.size());
			}
			if (SrtReadStats::Enabled()) SrtReadStats::NoteWalkValues(resources.flattened_srt);
			return done;
		}
	}
	if (SrtReadStats::Enabled()) {
		const SrtReadStats::ProgramScope program(resource_plan.shader_hash);
		const bool done = MaterializeHere(runtime, memory_changes);
		SrtReadStats::NoteWalkValues(resources.flattened_srt);
		return done;
	}
	if (lookahead == nullptr || !this->lookahead || !lookahead->Active()) {
		return MaterializeHere(runtime, memory_changes);
	}
	Add(Counter::LaLookups);
	Lookahead::Outcome                     outcome = Lookahead::Outcome::MissNone;
	std::unique_ptr<Lookahead::Resolution> resolution;
	{
		Common::PerfSummary::ScopedMicros timer(Counter::LaRevalidateUs);
		resolution = lookahead->Take(this, runtime, outcome);
	}
	switch (outcome) {
		case Lookahead::Outcome::Hit: Add(Counter::LaHits); break;
		case Lookahead::Outcome::MissNone: Add(Counter::LaMissNone); break;
		case Lookahead::Outcome::MissChanged: Add(Counter::LaMissChanged); break;
		case Lookahead::Outcome::MissGpu: Add(Counter::LaMissGpu); break;
		case Lookahead::Outcome::MissUnread: Add(Counter::LaMissUnread); break;
	}
	if (resolution == nullptr) {
		return MaterializeHere(runtime, memory_changes);
	}
	if (lookahead->GetMode() == Lookahead::Mode::Verify) {
		// The walk here decides; the resolution must agree with it.
		const bool done = MaterializeHere(runtime, memory_changes);
		Add(Counter::LaVerified);
		if (done && !Lookahead::SameResult(resources, specialization, resolution->resources,
		                                   resolution->specialization)) {
			Add(Counter::LaVerifyMismatches);
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
				std::fprintf(stderr,
				             "[lookahead] MISMATCH shader %016" PRIx64 " base %016" PRIx64
				             ": buffers %d images %d samplers %d srt %d specialization %d (%zu reads"
				             " logged)\n",
				             resource_plan.shader_hash, runtime.shader_base,
				             resources.buffers != resolution->resources.buffers,
				             resources.images != resolution->resources.images,
				             resources.samplers != resolution->resources.samplers,
				             resources.flattened_srt != resolution->resources.flattened_srt,
				             !(specialization == resolution->specialization),
				             resolution->log.RangeCount());
			}
		}
		return done;
	}
	resources      = resolution->resources;
	specialization = resolution->specialization;
	materialization_memo.current = 0;
	return true;
}

bool PipelineCache::Program::MaterializeHere(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                             ShaderRecompiler::IR::MemoryChangeSource* memory_changes) {
	static const uint32_t entries =
	    EnvironmentCount("KYTY_MATERIALIZE_MEMO_ENTRIES", 1u, 4096u);
	static const uint32_t stamp_pages =
	    EnvironmentCount("KYTY_MATERIALIZE_MEMO_STAMPS", 1024u, 1u << 20u);
	if (!MaterializationMemoEnabled() || memory_changes == nullptr) {
		return ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
		                                                  specialization);
	}
	if (!CanMemoizePlan(resource_plan)) {
		materialization_memo.Clear();
		return ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
		                                                  specialization);
	}
	memory_changes->BeginTracking();
	materialization_memo.Configure(entries, memory_changes, stamp_pages);
	MemoOutcome     outcome = MemoOutcome::Empty;
	MemoLookupStats stats;
	if (auto* entry = materialization_memo.Lookup(runtime, outcome, stats)) {
		if (materialization_memo.current != entry->serial) {
			resources      = entry->resources;
			specialization = entry->specialization;
			materialization_memo.current = entry->serial;
		}
		materialization_memo.store_gate.Note(true);
		return true;
	}
	materialization_memo.store_gate.Note(false);
	const bool store = materialization_memo.store_gate.Allows();
	materialization_memo.current = 0;
	RecordingImageHeap recorder(runtime.image_heap);
	WalkReadHashes     hashes;
	auto               walk = store ? hashes.Wrap(runtime) : runtime;
	if (store && runtime.image_heap != nullptr) walk.image_heap = &recorder;
	if (!ShaderRecompiler::IR::MaterializeResources(resource_plan, walk, resources,
	                                                specialization, true)) {
		return false;
	}
	if (!store) return true;
	uint32_t        evicted = 0;
	MemoLookupStats store_stats;
	if (auto* entry = materialization_memo.Store(runtime, resources, specialization, recorder, evicted,
	                                            store_stats, &hashes)) {
		materialization_memo.current = entry->serial;
	}
	return true;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(
    const ShaderRecompiler::IR::SrtRuntime& runtime,
    ShaderRecompiler::IR::PushData::Window push_data,
    ShaderRecompiler::IR::MemoryChangeSource* memory_changes, Lookahead* lookahead) {
	EXIT_IF(!Materialize(runtime, memory_changes, lookahead));
	Common::PerfSummary::Add(Common::PerfSummary::Counter::FrameModuleLookups);
	const auto matches = [&](const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    candidate.specialization != specialization) {
			return false;
		}
		if constexpr (HasCalls) {
			return candidate.function_code_hash == function_code_hash &&
			       std::ranges::equal(candidate.function_code, FunctionCode());
		} else {
			return candidate.function_code.empty();
		}
	};
	ShaderModule* found = nullptr;
	if (ShaderKeyIndexEnabled()) {
		specialization_hash = HashShaderValue(specialization);
		if constexpr (HasCalls) {
			if (function_code_hash == 0) function_code_hash = HashShaderWords(FunctionCode());
		}
		found = module_index.Find(specialization_hash, matches);
	} else {
		for (auto& candidate: modules) {
			if (matches(candidate)) {
				found = &candidate;
				break;
			}
		}
	}
	if (found != nullptr) {
		Common::PerfSummary::Add(Common::PerfSummary::Counter::FrameModuleHits);
		return found;
	}
	Common::PerfSummary::Add(Common::PerfSummary::Counter::FrameModuleMisses);
	return nullptr;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto* stage = ShaderRecompiler::StageName(key.stage);
	char        activity[160];
	std::snprintf(activity, sizeof(activity), "shader-emit stage=%s", stage);
	Common::FaultReport::ScopedActivity emit_activity(activity);
	const auto profile = SpirvProfile(m_graphics);
	options.profile    = &profile;
	Common::CompilePause::Scope       compile_pause;
	Common::ShaderCompileStatus::Work compile_work;
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
	                                               program.specialization, push_data);
	auto info = std::move(result.program).TakeCompiledInfo();
	std::snprintf(activity, sizeof(activity), "shader-module stage=%s words=%zu", stage,
	              result.spirv.size());
	Common::FaultReport::SetThreadActivity(activity);

	// The same inputs give the same module id across runs.
	// BUMP StoreFormatVersion (shaderStoreFormat.h, with ModuleId) WHEN THIS FORMULA CHANGES:
	// stored modules and pipeline keys carry these ids, and the store's stamp no longer covers it.
	const auto function_code = program.FunctionCode();
	const auto id = ShaderStore::ModuleId(key.stage, key.hash, key.user_data_count, key.static_state,
	                                      info.bindings.push_data_start_dword,
	                                      program.specialization, function_code);

	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	if (result.spirv.size() > 1'000'000u) {
		std::fprintf(stderr,
		             "[build] WARNING oversized shader stage=%s words=%zu contributors=%u",
		             stage, result.spirv.size(), result.emit_stats.contributor_count);
		for (uint32_t i = 0; i < result.emit_stats.contributor_count; ++i) {
			const auto& c = result.emit_stats.top_contributors[i];
			const double wpa =
			    c.accesses != 0 ? static_cast<double>(c.words) / static_cast<double>(c.accesses)
			                    : 0.0;
			std::fprintf(stderr, " [%s:%u cand=%u acc=%u words=%" PRIu64 " wpa=%.1f]",
			             c.kind != nullptr ? c.kind : "?", c.resource, c.candidates, c.accesses,
			             c.words, wpa);
		}
		std::fputc('\n', stderr);
	}
	auto& module = program.Adopt(ShaderModule {
	    .id             = id,
	    .module         = CompileSPV(result.spirv, m_graphics.device),
	    .info           = std::move(info),
	    .specialization = program.specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	});
	RetainModuleSpirv(module, result.spirv);
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Diagnostic for scripts/pipeline-ab.py and compile-report.py: which modules a run compiles
	// instead of loading, and their SPIR-V size.
	std::printf("ShaderModule: stage=%s hash=%016llx id=%016llx spirv_words=%zu spirv_xxh=%016llx\n",
	            stage, static_cast<unsigned long long>(key.hash), static_cast<unsigned long long>(id),
	            result.spirv.size(),
	            static_cast<unsigned long long>(
	                XXH3_64bits(result.spirv.data(), result.spirv.size() * 4u)));
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw &&
		                   !options.input_info.vertex->mesh.indirect_buffer;
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, result.spirv);
	}
	return module;
}

// Diagnostic only: writes everything a shader translation reads, for shader_check. The sidecar
// uses the recipe variant record, so direct capsule dumps replay the same first-use specialization
// as capsules made by tools/shader/recipe_capsule.py.
template <typename InputInfo>
static void DumpShaderCapsule(const ShaderParams& params, const InputInfo& input_info,
                              const std::vector<uint32_t>&                        static_state,
                              const ShaderRecompiler::CompileOptions&             options,
                              const ShaderRecompiler::IR::ResourceSpecialization& specialization,
                              ShaderRecompiler::IR::PushData::Window push_data, uint64_t id) {
	static const char* dir = std::getenv("KYTY_SHADER_CAPSULES");
	if (dir == nullptr) return;
	const auto path = fmt::format("{}/{}_{:016x}.cap", dir,
	                              ShaderRecompiler::StageName(options.stage), params.hash);
	auto*      file = std::fopen(path.c_str(), "wbx");
	if (file == nullptr) return;
	auto copy  = input_info;
	copy.stage = {};
	const uint32_t header[] {0x5041434bu,
	                         static_cast<uint32_t>(options.stage),
	                         options.wave_size,
	                         options.user_data_base,
	                         params.user_data_count,
	                         static_cast<uint32_t>(sizeof(copy)),
	                         static_cast<uint32_t>(params.code.size()),
	                         static_cast<uint32_t>(params.back_code.size()),
	                         static_cast<uint32_t>(params.hash),
	                         static_cast<uint32_t>(params.hash >> 32u)};
	std::fwrite(header, sizeof(header), 1, file);
	std::fwrite(&copy, sizeof(copy), 1, file);
	std::fwrite(params.user_data.data(), 4, params.user_data_count, file);
	std::fwrite(params.code.data(), 4, params.code.size(), file);
	std::fwrite(params.back_code.data(), 4, params.back_code.size(), file);
	std::fclose(file);

	std::vector<uint8_t> input_bytes(sizeof(copy));
	std::memcpy(input_bytes.data(), &copy, sizeof(copy));
	ShaderRecompiler::IR::Writer variant;
	uint8_t                      type = 1;
	std::vector<uint32_t>        user_data(options.user_data.begin(), options.user_data.end());
	ShaderRecompiler::IR::IoAll(variant, type, options.stage, params.hash, params.user_data_count,
	                            static_state, options.wave_size, options.user_data_base, user_data,
	                            push_data.begin, push_data.end, specialization, id, input_bytes);
	if (auto* sidecar = std::fopen((path + ".variant").c_str(), "wbx"); sidecar != nullptr) {
		std::fwrite(variant.bytes.data(), 1, variant.bytes.size(), sidecar);
		std::fclose(sidecar);
	}
}

namespace {

// The fields in which two specializations differ, for the compile reason line.
std::string SpecializationDiff(const ShaderRecompiler::IR::ResourceSpecialization& a,
                               const ShaderRecompiler::IR::ResourceSpecialization& b,
                               size_t*                                             count) {
	std::string text;
	size_t      fields = 0;
	const auto  add    = [&](const char* kind, size_t index, const char* field) {
        if (fields++ < 6) text += fmt::format(" {}[{}].{}", kind, index, field);
	};
	if (a.buffers.size() != b.buffers.size() || a.images.size() != b.images.size() ||
	    a.samplers.size() != b.samplers.size()) {
		*count = 1000;
		return " resource-counts";
	}
#define KYTY_DIFF(kind, list, field)                                                               \
	if (a.list[i].field != b.list[i].field) add(kind, i, #field)
	for (size_t i = 0; i < a.buffers.size(); i++) {
		KYTY_DIFF("buffer", buffers, packed_stride);
		KYTY_DIFF("buffer", buffers, descriptor_format);
		KYTY_DIFF("buffer", buffers, descriptor_swizzle);
		KYTY_DIFF("buffer", buffers, zero_stride_oob);
		KYTY_DIFF("buffer", buffers, scalar_empty);
		KYTY_DIFF("buffer", buffers, indirect_root);
		KYTY_DIFF("buffer", buffers, indirect_mapping_offset);
		KYTY_DIFF("buffer", buffers, indirect_search_iterations);
		KYTY_DIFF("buffer", buffers, heap_rows);
	}
	for (size_t i = 0; i < a.images.size(); i++) {
		KYTY_DIFF("image", images, numeric_class);
		KYTY_DIFF("image", images, dimension);
		KYTY_DIFF("image", images, mip_count);
		KYTY_DIFF("image", images, conversion_format);
		KYTY_DIFF("image", images, shader_swizzle);
		KYTY_DIFF("image", images, srgb_decode);
		KYTY_DIFF("image", images, indirect_root);
		KYTY_DIFF("image", images, indirect_mapping_offset);
		KYTY_DIFF("image", images, indirect_search_iterations);
		KYTY_DIFF("image", images, cube);
		KYTY_DIFF("image", images, skip_degamma);
		KYTY_DIFF("image", images, fmask);
		KYTY_DIFF("image", images, heap);
		KYTY_DIFF("image", images, clamp_half_float);
	}
	for (size_t i = 0; i < a.samplers.size(); i++) {
		KYTY_DIFF("sampler", samplers, indirect_root);
		KYTY_DIFF("sampler", samplers, indirect_mapping_offset);
		KYTY_DIFF("sampler", samplers, indirect_search_iterations);
	}
#undef KYTY_DIFF
	if (fields > 6) text += fmt::format(" (+{})", fields - 6);
	*count = fields;
	return text;
}

} // namespace

// Why a module is compiled: new guest code, a known program under another static key, or a
// variant of a known program (specialization, push-data window, called code). One console line
// per compile, so a warm run's compiles can be split into new content and varying keys.
std::string PipelineCache::CompileReason(const ProgramKey& key, bool known_program,
                                     const ShaderRecompiler::IR::ResourceSpecialization& spec,
                                     ShaderRecompiler::IR::PushData::Window push_data, bool source_changed) {
	const auto* stage = ShaderRecompiler::StageName(key.stage);
	std::string reason;
	if (!known_program) {
		// Keys of one hash share a bucket.
		const auto bucket = m_program_cache.bucket(key);
		const ProgramKey* sibling = nullptr;
		size_t            siblings = 0;
		for (auto it = m_program_cache.begin(bucket); it != m_program_cache.end(bucket); ++it) {
			if (it->first.hash == key.hash && it->first.stage == key.stage && !(it->first == key)) {
				siblings++;
				sibling = &it->first;
			}
		}
		if (sibling == nullptr) {
			reason = "new-code";
		} else if (sibling->user_data_count != key.user_data_count) {
			reason = fmt::format("static-key user_data_count {}->{} ({} known keys)",
			                     sibling->user_data_count, key.user_data_count, siblings);
		} else {
			std::string words;
			size_t      differing = 0;
			const auto  size = std::min(sibling->static_state.size(), key.static_state.size());
			for (size_t i = 0; i < size; i++) {
				if (sibling->static_state[i] != key.static_state[i] && differing++ < 4) {
					words += fmt::format(" [{}]{:x}->{:x}", i, sibling->static_state[i],
					                     key.static_state[i]);
				}
			}
			reason = fmt::format("static-key {} words differ{}{} ({} known keys)", differing,
			                     words, sibling->static_state.size() != key.static_state.size()
			                                ? " size"
			                                : "",
			                     siblings);
		}
	} else if (source_changed) {
		reason = "called-code";
	} else {
		const auto& program = m_program_cache.at(key);
		size_t      best    = SIZE_MAX;
		std::string best_text;
		bool        push_differs = true;
		for (const auto& module: program.modules) {
			size_t count = 0;
			auto   text  = SpecializationDiff(module.specialization, spec, &count);
			if (count < best) {
				best      = count;
				best_text = std::move(text);
			}
			const auto& layout = module.info.bindings;
			push_differs &= layout.push_data_start_dword !=
			                push_data.StartFor(layout.ShaderDataDwords(), module.info.stage);
		}
		if (best == 0) {
			reason = push_differs ? "push-data-window" : "function-code";
		} else {
			reason = fmt::format("specialization{} ({} known modules)", best_text,
			                     program.modules.size());
		}
	}
	return fmt::format("{} 0x{:016x} {}", stage, key.hash, reason);
}

namespace {

bool KeepGoingEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_KEEP_GOING");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

template <size_t N>
uint8_t CaptureBacktrace(std::array<uint64_t, N>& frames) {
#if defined(__linux__)
	void*      raw[N] {};
	const int  count = ::backtrace(raw, static_cast<int>(N));
	const auto size  = count > 0 ? static_cast<uint8_t>(std::min<int>(count, static_cast<int>(N)))
	                            : static_cast<uint8_t>(0);
	for (uint8_t i = 0; i < size; ++i) frames[i] = reinterpret_cast<uint64_t>(raw[i]);
	return size;
#elif defined(_WIN32)
	void*        raw[N] {};
	const USHORT count = CaptureStackBackTrace(0, static_cast<ULONG>(N), raw, nullptr);
	const auto   size  = static_cast<uint8_t>(std::min<USHORT>(count, static_cast<USHORT>(N)));
	for (uint8_t i = 0; i < size; ++i) frames[i] = reinterpret_cast<uint64_t>(raw[i]);
	return size;
#else
	(void)frames;
	return 0;
#endif
}

} // namespace

void PipelineCache::NoteKeepGoingUse(uint64_t hash) {
	const auto uses = m_keep_going_ledger.NoteUse(hash);
	// Powers of two only: enough to rank skipped shaders without flooding the log.
	if (uses != 0 && (uses & (uses - 1u)) == 0u) {
		PipelineCacheLog("KYTY_KEEP_GOING shader=0x{:016x} uses={}", hash, uses);
	}
}

void PipelineCache::RecordKeepGoingFailure(uint64_t hash, ShaderType stage, std::string_view reason,
                                           const char* file, int line) {
	if (m_keep_going_ledger.Find(hash) != nullptr) {
		NoteKeepGoingUse(hash);
		return;
	}

	auto* failure = m_keep_going_ledger.Add(hash);
	if (failure == nullptr) {
		PipelineCacheLog("KYTY_KEEP_GOING shader=0x{:016x} stage={} dropped (ledger full)",
		                 hash, ShaderRecompiler::StageName(stage));
		return;
	}

	failure->stage = stage;
	failure->count = 1;
	failure->line  = line;
	failure->frame_count = CaptureBacktrace(failure->frames);
	const auto reason_size = std::min(reason.size(), sizeof(failure->reason) - 1);
	std::memcpy(failure->reason, reason.data(), reason_size);
	failure->reason[reason_size] = 0;
	if (file != nullptr) {
		const auto file_len = std::min(std::strlen(file), sizeof(failure->file) - 1);
		std::memcpy(failure->file, file, file_len);
		failure->file[file_len] = 0;
	}

	PipelineCacheLog("KYTY_KEEP_GOING shader=0x{:016x} stage={} at {}:{}: {}", hash,
	                 ShaderRecompiler::StageName(stage), failure->file, failure->line,
	                 failure->reason);
	if (failure->frame_count != 0) {
		std::string frames;
		for (uint8_t i = 0; i < failure->frame_count; ++i) {
			frames += fmt::format(" 0x{:016x}", failure->frames[i]);
		}
		PipelineCacheLog("KYTY_KEEP_GOING shader=0x{:016x} backtrace{}", hash, frames);
	}
}

// Diagnostic only (KYTY_SKIP_FAILED_SHADERS / KYTY_KEEP_GOING): a shader that cannot be compiled
// is skipped, so one run shows later failures too. The picture is incomplete and leaks what the
// failure held.
template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Program);
	static const bool keep_going  = KeepGoingEnabled();
	static const bool skip_failed = keep_going || std::getenv("KYTY_SKIP_FAILED_SHADERS") != nullptr;
	// Off: exactly the old path, where a compile failure ends the process unless the caller
	// installed a recovery point. KYTY_SHADER_STORE_NEGATIVE_CACHE=1 also installs the recovery
	// point (it implies KYTY_SKIP_FAILED_SHADERS): the failing program is skipped and recorded, so
	// the next boot does not translate it again.
	if (!skip_failed && !ShaderStoreNegativeCacheEnabled()) {
		return GetProgramImpl(params, input_info, push_data);
	}
	std::jmp_buf  recover;
	const int64_t work_depth = Common::ShaderCompileStatus::ThreadDepth();
	auto* const   previous   = Common::g_dbg_recover;
	m_lookup_key_ready       = false;
	if (setjmp(recover) != 0) {
		Common::g_dbg_recover = previous;
		Common::ShaderCompileStatus::Unwind(work_depth);
		const auto& diag = Common::LastFatalDiagnostic();
		const auto  hash  = m_lookup_key_ready ? m_lookup_key.hash : params.hash;
		const auto  stage = m_lookup_key_ready ? m_lookup_key.stage : ShaderType::Unknown;
		if (keep_going) {
			RecordKeepGoingFailure(hash, stage, diag.text, diag.file, diag.line);
		} else {
			PipelineCacheLog("KYTY_SKIP shader=0x{:016x} stage={}", hash,
			                 ShaderRecompiler::StageName(stage));
		}
		// Only a key this program set may be skipped or stored: before GetProgramImpl sets it,
		// m_lookup_key still names the previous program.
		if (m_lookup_key_ready) {
			if (const auto found = m_program_cache.find(m_lookup_key);
			    found != m_program_cache.end() && found->second.lookahead) {
				// Walks ahead may still read its plan: it stays, skipped.
				found->second.skip_dispatch = true;
				return nullptr;
			}
			m_program_cache.erase(m_lookup_key);
			auto& program = m_program_cache.emplace(m_lookup_key, Program {}).first->second;
			program.skip_dispatch  = true;
			program.failure_reason = NormalizeFailureReason(diag.text != nullptr ? diag.text : "");
			if (m_lookup_key.stage != ShaderType::Unknown) {
				StoreFailedProgram(m_lookup_key, program.failure_reason);
			}
		}
		return nullptr;
	}
	Common::g_dbg_recover = &recover;
	const auto* module    = GetProgramImpl(params, input_info, push_data);
	Common::g_dbg_recover = previous;
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgramImpl(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .image_heap                 = m_image_heap,
	    .heap_rows                  = m_heap_rows,
	};
	// BUMP StoreFormatVersion (pipelineSerialization.cpp) WHEN WHAT A TRANSLATION IS GIVEN CHANGES
	// (these options, and the same ones in the translations ahead and in ReplayRecipe): the
	// store's stamp names the translator only and no longer covers this file.
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts   = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	m_lookup_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, m_lookup_key.static_state);
	m_lookup_key_ready           = true;
	if (PsviOracle::On()) {
		PsviOracle::Program(&input_info, static_cast<uint32_t>(options.stage), params.Base(), params.hash,
		                    params.user_data_count, m_lookup_key.static_state);
	}
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule& module) {
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool source_changed = false;
	// A stored program whose plan cannot be decoded: translated again for its plan.
	bool plan_lost = false;
	const bool known_program = entry != m_program_cache.end();
	if (entry != m_program_cache.end() && entry->second.stored_plan != nullptr &&
	    !entry->second.skip_dispatch) {
		plan_lost = !TakeStoredPlan(entry->second);
	}
	if (entry != m_program_cache.end() && !plan_lost) {
		auto& cached = entry->second;
		if (cached.skip_dispatch) {
			static const bool keep_going = KeepGoingEnabled();
			if (keep_going) NoteKeepGoingUse(params.hash);
			if (ShaderStoreNegativeCacheEnabled() && !cached.logged_neg_hit) {
				cached.logged_neg_hit = true;
				PipelineCacheLog("Shader cache: negative entry for {} 0x{:016x}: {}\n",
				                 ShaderRecompiler::StageName(m_lookup_key.stage), m_lookup_key.hash,
				                 NormalizeFailureReason(cached.failure_reason));
			}
			return nullptr;
		}
		ShaderModule* module = nullptr;
		if (cached.call_source) {
			const auto link_before = cached.call_source->revision;
			source_changed = cached.RefreshCallSource(runtime);
			if (static const bool stats = std::getenv("KYTY_CALL_STATS") != nullptr;
			    stats && link_before != cached.call_source->revision) {
				// The first switches: which callees, and where the walk read the targets.
				static uint32_t lines = 0;
				if (lines < 64) {
					lines++;
					std::string text;
					for (const auto& call: cached.call_source->calls) text += fmt::format(" {:x}", call.address);
					text += " | reads";
					for (const auto& [address, bytes]: cached.call_source->reads) text += fmt::format(" {:x}+{:x}", address, bytes);
					std::fprintf(stderr, "[call-stats] CS %016" PRIx64 " link %" PRIu64 " (%" PRIu64 " made)%s: callees%s\n",
					             m_lookup_key.hash, cached.call_source->revision, cached.call_source->links_made,
					             source_changed ? ", translates" : "", text.c_str());
				}
			}
			if (!source_changed) {
				module = cached.FindModule<true>(runtime, push_data, m_memory_changes);
			}
		} else {
			module = cached.FindModule<false>(runtime, push_data, m_memory_changes, m_lookahead.get());
			if (m_lookahead != nullptr && !cached.lookahead_checked) PublishForLookahead(entry->first, cached);
		}
		if (module != nullptr) return bind(*module);
	}

	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	ShaderRecompiler::ShaderSource source;
	ShaderRecompiler::TranslateResult  translated;
	ShaderRecompiler::IR::ResourcePlan ahead_plan;
	// A translation ahead has no linked calls.
	bool translated_ahead = false;
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		translated_ahead = TakeTranslation(m_lookup_key, translated, ahead_plan);
	}
	if (entry == m_program_cache.end() && !translated_ahead) {
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			auto& program = m_program_cache.emplace(m_lookup_key, Program {}).first->second;
			program.skip_dispatch  = true;
			program.failure_reason = "unsupported callable target";
			StoreFailedProgram(m_lookup_key, program.failure_reason);
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	const auto translate_start = std::chrono::steady_clock::now();
	if (translated_ahead) {
		// `translated` holds it.
	} else if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == m_program_cache.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = [&] { Common::CompilePause::Scope pause; Common::ShaderCompileStatus::Work work(false); return ShaderRecompiler::TranslateProgram(current->linked->decoded, options); }();
			translated.program.source_reads = current->reads;
		} else {
			translated = [&] { Common::CompilePause::Scope pause; Common::ShaderCompileStatus::Work work(false); return ShaderRecompiler::TranslateProgram(current->decoded, options); }();
		}
	} else {
		translated = [&] { Common::CompilePause::Scope pause; Common::ShaderCompileStatus::Work work(false); return ShaderRecompiler::TranslateProgram(params.code, options); }();
	}
	const double translate_ms = std::chrono::duration<double, std::milli>(
	                                std::chrono::steady_clock::now() - translate_start)
	                                .count();
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = translated_ahead
		                         ? std::move(ahead_plan)
		                         : ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		if (!program.Materialize(runtime, m_memory_changes)) {
			EXIT("shader 0x%016" PRIx64 " (%s): resources could not be materialized\n",
			     m_lookup_key.hash, ShaderRecompiler::StageName(m_lookup_key.stage));
		}
	} else if (source_changed) {
		entry->second.materialization_memo.Clear();
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (const auto* module =
		        entry->second.FindModule<true>(runtime, push_data, m_memory_changes)) {
			return bind(*module);
		}
	} else if (plan_lost) {
		entry->second.materialization_memo.Clear();
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		if (const auto* module =
		        entry->second.FindModule<false>(runtime, push_data, m_memory_changes)) {
			return bind(*module);
		}
	}
	const auto reason = CompileReason(entry->first, known_program, entry->second.specialization,
	                                  push_data, source_changed);
	const auto compile_start = std::chrono::steady_clock::now();
	auto&      module =
	    CompileModule(entry->second, entry->first, options, std::move(translated), push_data);
	DumpShaderCapsule(params, input_info, entry->first.static_state, options,
	                  entry->second.specialization, push_data, module.id);
	if (entry->second.call_source == nullptr) {
		RecordRecipe(entry->first, params, options, push_data, module);
	}
	// The command thread spends both on the draw or dispatch.
	PipelineCacheLog("Shader compile: {} (translate {:.1f} ms{}, SPIR-V {:.1f} ms)", reason,
	                 translate_ms, translated_ahead ? " ahead" : "",
	                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
	                                                           compile_start)
	                     .count());
	return bind(module);
}

namespace {

// Compile jobs running in every pool.
std::atomic<uint32_t> g_running_jobs {0};

// The host memory the kernel says it can still hand out, or UINT64_MAX where it cannot be read.
uint64_t AvailableHostMemory() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	if (FILE* file = std::fopen("/proc/meminfo", "r")) {
		char               line[128];
		unsigned long long kib = 0;
		bool               found = false;
		while (!found && std::fgets(line, sizeof(line), file) != nullptr) {
			found = std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1;
		}
		std::fclose(file);
		if (found) return uint64_t {kib} * 1024u;
	}
#endif
	return UINT64_MAX;
}

// A driver compiling a large pipeline holds hundreds of MB while it runs, and a loading frame
// starts dozens at once over the pools (PPSA38500's ray tracing ones pushed a 32 GB host into
// the OOM killer). Under 2.5 GiB of available memory a background job waits, at most 2 s, while
// another compiles; one always runs, so compiles only queue up, none is skipped. Jobs a command
// waits for never wait here: a long stall trips the guest's own watchdogs (PPSA38500 stops
// itself after about 30 s without progress).
void AwaitCompileMemory() {
	constexpr uint64_t Headroom = 2560ull << 20;
	for (uint32_t wait = 0; wait < 40 && g_running_jobs.load(std::memory_order_relaxed) != 0 &&
	                        AvailableHostMemory() < Headroom;
	     wait++) {
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
}

} // namespace

PipelineWorkers::PipelineWorkers(): PipelineWorkers(Common::ParallelThreads()) {}

PipelineWorkers::PipelineWorkers(size_t threads) {
	for (auto i = threads; i != 0; i--) {
		m_threads.emplace_back([this](std::stop_token stop) {
			std::unique_lock lock(m_mutex);
			// Once stop is requested the wait returns false only when the queue is empty.
			while (m_ready.wait(lock, stop,
			                    [this] { return !m_jobs.empty() || !m_background.empty(); })) {
				const bool background = m_jobs.empty();
				auto&      queue      = background ? m_background : m_jobs;
				const auto job        = std::move(queue.front());
				queue.pop();
				Common::ShaderCompileStatus::RemoveQueued();
				lock.unlock();
				if (background) {
					AwaitCompileMemory();
				}
				g_running_jobs.fetch_add(1, std::memory_order_relaxed);
				job();
				g_running_jobs.fetch_sub(1, std::memory_order_relaxed);
				lock.lock();
			}
		});
	}
}

void PipelineWorkers::Post(Common::UniqueFunction<void>&& job, bool background) {
	{
		std::scoped_lock lock(m_mutex);
		(background ? m_background : m_jobs).push(std::move(job));
	}
	Common::ShaderCompileStatus::AddQueued();
	m_ready.notify_one();
}

bool PipelineCache::FastPipelines() {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_FAST_PIPELINES");
		const bool  on  = env != nullptr && env[0] == '1';
		if (on) {
			PipelineCacheLog("Fast pipelines: new pipelines start unoptimized; optimized builds "
			                 "replace them in the background");
		}
		return on;
	}();
	return enabled;
}

void PipelineCache::StartCompile(Pipeline& pipeline, Common::UniqueFunction<vk::Pipeline, bool>&& create,
                                 bool fast_first) {
	fast_first = fast_first && FastPipelines();
	std::promise<vk::Pipeline> promise;
	pipeline.compiling = promise.get_future().share();
	std::promise<vk::Pipeline> optimized;
	if (fast_first) pipeline.optimized = optimized.get_future().share();
	m_workers.Post([this, promise = std::move(promise), optimized = std::move(optimized),
	                create = std::make_shared<Common::UniqueFunction<vk::Pipeline, bool>>(
	                    std::move(create)),
	                fast_first]() mutable {
		const auto start  = std::chrono::steady_clock::now();
		const auto handle = (*create)(!fast_first);
		const auto ms     = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
		                    .count();
		if (ms >= 10.0 || fast_first) {
			PipelineCacheLog("Pipeline created: {:.0f} ms in the driver{}", ms,
			                 fast_first ? " (unoptimized)" : "");
		}
		// A save may have run meanwhile without this pipeline.
		if (m_driver_cache != nullptr) m_driver_cache_dirty = true;
		promise.set_value(handle);
		if (!fast_first) return;
		// The optimized build once no command waits for other work.
		m_workers.Post(
		    [this, optimized = std::move(optimized), create, fast_ms = ms,
		     stop = m_deferred_stop]() mutable {
			    if (*stop) {
				    optimized.set_value({});
				    return;
			    }
			    const auto start  = std::chrono::steady_clock::now();
			    const auto handle = (*create)(true);
			    PipelineCacheLog("Pipeline created: {:.0f} ms in the driver (optimized, {:.0f} ms "
			                     "unoptimized)",
			                     std::chrono::duration<double, std::milli>(
			                         std::chrono::steady_clock::now() - start)
			                         .count(),
			                     fast_ms);
			    if (m_driver_cache != nullptr) m_driver_cache_dirty = true;
			    optimized.set_value(handle);
		    },
		    true);
	});
}

void PipelineCache::Upgrade(Pipeline& pipeline) {
	if (pipeline.pipeline == nullptr || !pipeline.optimized.valid() ||
	    pipeline.optimized.wait_for(std::chrono::seconds {0}) != std::future_status::ready) {
		return;
	}
	if (const auto optimized = pipeline.optimized.get(); optimized != nullptr) {
		m_replaced_pipelines.push_back(pipeline.pipeline);
		pipeline.pipeline = optimized;
	}
	pipeline.optimized = {};
}

void DeferredPipeline::Run(bool skip) {
	if (m_claimed.exchange(true, std::memory_order_acq_rel)) {
		return;
	}
	m_promise.set_value(skip ? vk::Pipeline {} : m_create());
	m_create = {};
}

void PipelineCache::StartDeferredCompile(Pipeline&                              pipeline,
                                         Common::UniqueFunction<vk::Pipeline>&& create) {
	auto deferred = std::make_shared<DeferredPipeline>(
	    [this, create = std::move(create)]() mutable {
		    const auto handle = create();
		    if (m_driver_cache != nullptr) m_driver_cache_dirty = true;
		    return handle;
	    });
	pipeline.compiling = deferred->Result();
	pipeline.deferred  = deferred;
	if (OnDemandShaderStore()) {
		// Created by the first draw or dispatch that needs it (Resolve, Expedite).
		return;
	}
	m_workers.Post(
	    [deferred = std::move(deferred), stop = m_deferred_stop] {
		    // No draw waits for it yet; one that does runs it itself or via Expedite.
		    deferred->Run(*stop);
	    },
	    true);
}

void PipelineCache::Expedite(Pipeline& pipeline) {
	// A waiting command still runs it itself if no worker started it by then.
	if (pipeline.deferred != nullptr && !pipeline.deferred->Claimed() &&
	    pipeline.deferred->MarkExpedited()) {
		m_workers.Post([deferred = pipeline.deferred] { deferred->Run(); });
	}
}

namespace {

// A quarter of the hardware threads, 1 to 6: the guest's threads and the pipeline workers need
// the rest.
size_t TranslatorThreads() {
	return std::clamp<size_t>(std::thread::hardware_concurrency() / 4, 1, 6);
}

// Translations ahead not taken yet, queued ones included: a loading frame dispatches hundreds of
// new programs. More are not started; the oldest finished one goes first.
constexpr size_t MaxAheadPending = 1024;

// What translation reads of a program's user data is their number.
constexpr std::array<uint32_t, 40> NoUserData {};

} // namespace

struct PipelineCache::AheadJob {
	enum class State : uint8_t { Queued, Running, Done, Known };
	State                             state = State::Queued;
	ShaderType                        stage = ShaderType::Compute;
	ShaderComputeInputInfo            input;
	// Graphics stages (TranslateGraphicsAhead): the input and the real user data.
	ShaderVertexInputInfo             vertex {};
	ShaderPixelInputInfo              pixel {};
	ShaderParams                      params;
	// The code, copied when asked for and checked against params.hash, and a GS back half.
	std::vector<uint32_t>             code;
	std::vector<uint32_t>             back_code;
	ShaderRecompiler::TranslateResult  result;
	ShaderRecompiler::IR::ResourcePlan plan;
};

void PipelineCache::TranslateComputeAhead(const HW::CsStageRegisters& regs,
                                          uint32_t dispatch_initiator, bool async_compute) {
	if (regs.data_addr == 0 || m_ahead_stop) {
		return;
	}
	// The same input as DispatchDirect or DispatchIndirect, then GetComputeProgram, prepare.
	HW::ComputeShaderInfo info {.cs_regs = regs};
	info.cs_regs.wave_size = Pm4::ComputeWaveSize(dispatch_initiator);
	auto  job   = std::make_shared<AheadJob>();
	auto& input = job->input;
	input.async_compute = async_compute;
	input.dispatch_thread_dimensions =
	    (dispatch_initiator & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input.host_subgroup_size = m_compute_subgroup_size;
	if (!TryPrepareProgram(info, input, job->params)) {
		return;
	}
	input.lds_storage = input.lds_size_dwords * 4u > m_max_compute_shared_memory;
	// The copy is made here, on the asking thread, so workers never read guest memory.
	job->code.resize(job->params.code.size());
	if (!LibKernel::Memory::CopySparseMemory(job->params.Base(), job->code.data(),
	                                         job->code.size() * 4u) ||
	    XXH3_64bits(job->code.data(), job->code.size() * 4u) != job->params.hash) {
		return;
	}
	ProgramKey key {.stage           = ShaderType::Compute,
	                .hash            = job->params.hash,
	                .user_data_count = job->params.user_data_count};
	BuildStageStaticKey(input, key.static_state);
	{
		std::scoped_lock lock(m_ahead_mutex);
		if (m_ahead.contains(key)) {
			return;
		}
		if (m_ahead_pending.size() >= MaxAheadPending) {
			std::erase_if(m_ahead_pending,
			              [](const auto& pending) { return pending->state == AheadJob::State::Known; });
		}
		if (m_ahead_pending.size() >= MaxAheadPending) {
			// Drops the oldest finished translation: its dispatch translates it again.
			auto& oldest = *m_ahead_pending.front();
			if (oldest.state != AheadJob::State::Done) {
				return;
			}
			oldest.state  = AheadJob::State::Known;
			oldest.result = {};
			oldest.plan   = {};
			m_ahead_pending.pop_front();
		}
		m_ahead.emplace(std::move(key), job);
		m_ahead_pending.push_back(job);
	}
	m_translators.Post([this, job = std::move(job)] { TranslateAhead(*job); });
}

// KYTY_LOOKAHEAD. Programs the resolve thread may walk: never removed (see the skip paths), their
// plan never replaced (no call source, no stored plan left to take), and walks that do not need
// command-thread state the walk ahead cannot use (call-source reads, heap rows).
void PipelineCache::PublishForLookahead(const ProgramKey& key, Program& program) {
	// Decided once: none of this changes for a program without a call source or stored plan.
	if (program.stored_plan == nullptr) program.lookahead_checked = true;
	if (program.call_source != nullptr || program.skip_dispatch || program.stored_plan != nullptr ||
	    program.resource_plan.srt_code == nullptr || !program.resource_plan.source_reads.empty() ||
	    !program.resource_plan.resource_tracking_complete || MayUseHeapRows(program.resource_plan)) {
		return;
	}
	program.lookahead = true;
	std::scoped_lock lock(m_lookahead_mutex);
	m_lookahead_programs.emplace(key, &program);
}

// The toggle lookahead=0|1 in KYTY_TOGGLE_FILE switches it at run time (checked every 256
// program lookups).
void PipelineCache::UpdateLookahead() {
	if (m_lookahead == nullptr || !Common::RuntimeToggles::Enabled()) return;
	static uint32_t calls = 0;
	if ((calls++ & 0xffu) != 0) return;
	const int toggle = Common::RuntimeToggles::Find("lookahead");
	if (toggle >= 0) m_lookahead->SetActive(toggle != 0);
}

void PipelineCache::LookaheadStage(ShaderType stage, const ShaderParams& params,
                                   const std::vector<uint32_t>& static_state) {
	if (params.code.empty() || params.user_data_count > 40u) return;
	LookaheadJob job;
	{
		// Equal keys hash equally; the key is built only to find the program.
		ProgramKey key {.stage           = stage,
		                .hash            = params.hash,
		                .user_data_count = params.user_data_count,
		                .static_state    = static_state};
		std::scoped_lock lock(m_lookahead_mutex);
		const auto found = m_lookahead_programs.find(key);
		if (found == m_lookahead_programs.end()) return;
		job.program = found->second;
		job.plan    = &found->second->resource_plan;
	}
	job.shader_base     = params.Base();
	job.user_data_count = params.user_data_count;
	std::copy_n(params.user_data.begin(), params.user_data_count, job.user_data.begin());
	return m_lookahead->Enqueue(std::move(job));
}

void PipelineCache::LookaheadCompute(const HW::CsStageRegisters& regs, uint32_t dispatch_initiator,
                                     bool async_compute, const uint32_t* groups,
                                     uint64_t indirect_args) {
	if (!LookaheadActive() || regs.data_addr == 0 || m_ahead_stop) return;
	const bool thread_dimensions =
	    (dispatch_initiator & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	// The command processor reads such indirect arguments and dispatches directly.
	if (groups == nullptr && (thread_dimensions || indirect_args == 0 || (indirect_args & 3u) != 0)) {
		return;
	}
	// The same input as DispatchDirect or DispatchIndirect, as TranslateComputeAhead prepares it.
	HW::ComputeShaderInfo info {.cs_regs = regs};
	info.cs_regs.wave_size = Pm4::ComputeWaveSize(dispatch_initiator);
	ShaderComputeInputInfo input;
	ShaderParams           params;
	input.async_compute              = async_compute;
	input.dispatch_thread_dimensions = thread_dimensions;
	input.host_subgroup_size         = m_compute_subgroup_size;
	if (!TryPrepareProgram(info, input, params) || params.user_data_count > 40u) return;
	input.lds_storage = input.lds_size_dwords * 4u > m_max_compute_shared_memory;
	LookaheadJob job;
	{
		ProgramKey key {.stage           = ShaderType::Compute,
		                .hash            = params.hash,
		                .user_data_count = params.user_data_count};
		BuildStageStaticKey(input, key.static_state);
		std::scoped_lock lock(m_lookahead_mutex);
		const auto found = m_lookahead_programs.find(key);
		if (found == m_lookahead_programs.end()) return;
		job.program = found->second;
		job.plan    = &found->second->resource_plan;
	}
	job.shader_base     = params.Base();
	job.user_data_count = params.user_data_count;
	std::copy_n(params.user_data.begin(), params.user_data_count, job.user_data.begin());
	// The runtime GetProgramImpl gives a dispatch: three counts, zero for an indirect one.
	job.workgroup_count_size = 3;
	if (groups != nullptr) {
		const uint32_t group_sizes[] = {regs.num_thread_x, regs.num_thread_y, regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			job.workgroup_counts[axis] = groups[axis];
			if (thread_dimensions) {
				const auto size  = std::max(group_sizes[axis], 1u);
				job.workgroup_counts[axis] = groups[axis] / size + (groups[axis] % size != 0u);
			}
		}
	} else {
		job.indirect_args_address = indirect_args;
	}
	m_lookahead->Enqueue(std::move(job));
}

static bool GraphicsAheadEnabled() {
	static const bool enabled = std::getenv("KYTY_NO_GRAPHICS_AHEAD") == nullptr &&
	                            std::getenv("KYTY_NO_TRANSLATE_AHEAD") == nullptr;
	return enabled;
}

void PipelineCache::QueueAhead(std::shared_ptr<AheadJob> job, ProgramKey key) {
	{
		std::scoped_lock lock(m_ahead_mutex);
		if (m_ahead.contains(key)) {
			return;
		}
		if (m_ahead_pending.size() >= MaxAheadPending) {
			std::erase_if(m_ahead_pending,
			              [](const auto& pending) { return pending->state == AheadJob::State::Known; });
		}
		if (m_ahead_pending.size() >= MaxAheadPending) {
			auto& oldest = *m_ahead_pending.front();
			if (oldest.state != AheadJob::State::Done) {
				return;
			}
			oldest.state  = AheadJob::State::Known;
			oldest.result = {};
			oldest.plan   = {};
			m_ahead_pending.pop_front();
		}
		m_ahead.emplace(std::move(key), job);
		m_ahead_pending.push_back(job);
	}
	m_translators.Post([this, job = std::move(job)] { TranslateAhead(*job); });
}

void PipelineCache::TranslateGraphicsAhead(const HW::Context& context, const HW::UserConfig& user_config,
                                           const HW::Shader& shaders, bool indirect) {
	if (m_ahead_stop || !GraphicsAheadEnabled()) {
		return;
	}
	auto                vertex = std::make_shared<AheadJob>();
	auto                pixel  = std::make_shared<AheadJob>();
	DrawRenderState     state {.indirect_draw = indirect};
	GraphicsStageInputs inputs;
	// The registers come from a scan: an error preparing them ends this draw's scan only (and
	// leaks what it held), as for a translation ahead.
	volatile bool usable   = false;
	auto* const   previous = Common::g_dbg_recover;
	std::jmp_buf  recover;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		usable = PrepareGraphicsStages(context, user_config, shaders, state, inputs, true);
	}
	Common::g_dbg_recover = previous;
	if (!usable) {
		return;
	}
	const auto queue = [&](std::shared_ptr<AheadJob> job, const ShaderParams& params, ShaderType stage,
	                       const auto& input) {
		job->stage  = stage;
		job->params = params;
		job->code.resize(params.code.size());
		job->back_code.resize(params.back_code.size());
		if (params.code.empty() ||
		    !LibKernel::Memory::CopySparseMemory(params.Base(), job->code.data(),
		                                         job->code.size() * 4u) ||
		    XXH3_64bits(job->code.data(), job->code.size() * 4u) != params.hash ||
		    (!job->back_code.empty() &&
		     !LibKernel::Memory::CopySparseMemory(reinterpret_cast<uint64_t>(params.back_code.data()),
		                                          job->back_code.data(),
		                                          job->back_code.size() * 4u))) {
			return;
		}
		ProgramKey key {.stage = stage, .hash = params.hash, .user_data_count = params.user_data_count};
		BuildStageStaticKey(input, key.static_state);
		if (LookaheadActive()) LookaheadStage(stage, params, key.static_state);
		job->params.code      = {};
		job->params.back_code = {};
		QueueAhead(std::move(job), std::move(key));
	};
	if (inputs.pixel_active) {
		pixel->pixel = state.ps_input_info;
		queue(pixel, inputs.pixel_params, ShaderType::Pixel, pixel->pixel);
	}
	vertex->vertex = state.vertex_info[0];
	queue(vertex, inputs.vertex_params[0], vertex->vertex.logical_stage, vertex->vertex);
}

void PipelineCache::TranslateAhead(AheadJob& job) {
	{
		std::scoped_lock lock(m_ahead_mutex);
		if (job.state != AheadJob::State::Queued || m_ahead_stop) {
			return;
		}
		job.state = AheadJob::State::Running;
	}
	Common::ShaderCompileStatus::Work work;
	const auto& code = job.code;
	// The options GetProgramImpl gives the program.
	ShaderRecompiler::CompileOptions options {.wave_size = job.input.wave_size};
	options.stage       = job.stage;
	options.shader_hash = job.params.hash;
	if (job.stage == ShaderType::Compute) {
		options.input_info.compute = &job.input;
		options.user_data          = std::span(NoUserData).first(job.params.user_data_count);
	} else {
		options.user_data = std::span(job.params.user_data).first(job.params.user_data_count);
		options.back_code = job.back_code;
		if (job.stage == ShaderType::Pixel) {
			options.wave_size        = job.pixel.wave_size;
			options.input_info.pixel = &job.pixel;
		} else {
			options.wave_size         = job.vertex.wave_size;
			options.input_info.vertex = &job.vertex;
			options.user_data_base    = 8;
			if (job.stage == ShaderType::Mesh || job.stage == ShaderType::TessellationControl) {
				options.user_data_base = 0;
			}
			if (job.stage == ShaderType::Mesh) {
				options.wave_size = job.vertex.mesh.wave_size;
			}
		}
	}
	options.dump_ir            = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info    = Config::GraphicsDebugDumpEnabled();
	ShaderRecompiler::TranslateResult  translated;
	ShaderRecompiler::IR::ResourcePlan plan;
	volatile bool                      usable = false;
	// The registers came from a scan, not from the command processor: a translation error here
	// may not be the dispatch's, so it ends this job only. Like KYTY_SKIP_FAILED_SHADERS, the
	// jump leaks what the translation held.
	std::jmp_buf recover;
	if (setjmp(recover) == 0) {
		Common::g_dbg_recover = &recover;
		auto source = ShaderRecompiler::PrepareShaderSource(code, options);
		// Linked calls read guest memory at the dispatch.
		if (!source.decoded.has_swap_pc) {
			translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
			plan       = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
			usable     = true;
		}
		Common::g_dbg_recover = nullptr;
	} else {
		PipelineCacheLog("Shader 0x{:016x}: translation ahead failed; the dispatch translates it",
		                 job.params.hash);
	}
	{
		std::scoped_lock lock(m_ahead_mutex);
		if (usable && job.state == AheadJob::State::Running) {
			job.result = std::move(translated);
			job.plan   = std::move(plan);
			job.state  = AheadJob::State::Done;
			m_ahead_finished++;
		} else {
			job.state = AheadJob::State::Known;
		}
	}
	m_ahead_done.notify_all();
}

bool PipelineCache::TakeTranslation(const ProgramKey& key,
                                    ShaderRecompiler::TranslateResult& translated,
                                    ShaderRecompiler::IR::ResourcePlan& plan) {
	std::unique_lock lock(m_ahead_mutex);
	auto [entry, inserted] = m_ahead.try_emplace(key);
	if (inserted) {
		entry->second        = std::make_shared<AheadJob>();
		entry->second->state = AheadJob::State::Known;
		return false;
	}
	const auto job = entry->second;
	if (job->state == AheadJob::State::Queued) {
		// Not started: translating it here waits for no other job.
		job->state = AheadJob::State::Known;
		return false;
	}
	// Bounded, in case a translation hangs: the draw then translates the program itself and the
	// translation ahead is dropped when it ends.
	if (!m_ahead_done.wait_for(lock, std::chrono::seconds(2),
	                           [&] { return job->state != AheadJob::State::Running; })) {
		job->state = AheadJob::State::Known;
		return false;
	}
	if (job->state != AheadJob::State::Done) {
		return false;
	}
	m_ahead_taken++;
	translated  = std::move(job->result);
	plan        = std::move(job->plan);
	job->result = {};
	job->plan   = {};
	job->state  = AheadJob::State::Known;
	return true;
}

void PipelineCache::MarkProgramsKnown() {
	std::scoped_lock lock(m_ahead_mutex);
	for (const auto& key: m_program_cache | std::views::keys) {
		auto& job = m_ahead[key];
		job       = std::make_shared<AheadJob>();
		job->state = AheadJob::State::Known;
	}
}

namespace {

// Blocking pipeline waits of the GPU queues, reported every 5 s while there are any.
struct PipelineWaits {
	std::mutex                            mutex;
	uint64_t                              count = 0;
	double                                total_ms = 0;
	double                                max_ms   = 0;
	std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();

	void Add(double ms) {
		std::scoped_lock lock(mutex);
		count++;
		total_ms += ms;
		max_ms = std::max(max_ms, ms);
		const auto now = std::chrono::steady_clock::now();
		if (now - since >= std::chrono::seconds(5)) {
			PipelineCacheLog("Pipeline waits: {} in {:.0f} s, {:.0f} ms blocked, longest {:.0f} ms",
			                 count, std::chrono::duration<double>(now - since).count(), total_ms,
			                 max_ms);
			count    = 0;
			total_ms = 0;
			max_ms   = 0;
			since    = now;
		}
	}
};

PipelineWaits g_pipeline_waits;

void NotePipelineWait(double ms) {
	g_pipeline_waits.Add(ms);
}

} // namespace

int PipelineCache::AsyncPipelineMode() {
	static const int mode = [] {
		const char* env = std::getenv("KYTY_ASYNC_PIPELINES");
		const int   value = env != nullptr ? std::atoi(env) : 0;
		if (value != 0) {
			PipelineCacheLog("Async pipelines: geometry draws without a ready pipeline are skipped "
			                 "(mode {})",
			                 value);
		}
		return value;
	}();
	return mode;
}

uint32_t PipelineCache::DeferNewTargetsOnStallMs() {
	static const uint32_t value = [] {
		const char* env = std::getenv("KYTY_DEFER_NEW_TARGETS");
		if (env == nullptr || env[0] == 0) {
			return 0u;
		}
		const auto parsed = std::strtoul(env, nullptr, 10);
		return parsed > std::numeric_limits<uint32_t>::max()
		           ? std::numeric_limits<uint32_t>::max()
		           : static_cast<uint32_t>(parsed);
	}();
	return value;
}

bool PipelineCache::NoteTargetDraw(uint64_t address, uint64_t frame) {
	return m_target_history.Note(address, frame);
}

void PipelineCache::NoteDeferredNewTarget() {
	std::scoped_lock lock(m_frame_stall_mutex);
	m_frame_stall.NoteDeferred();
}

void PipelineCache::NoteSkippedDraw() {
	// Command threads only; one at a time per queue, so a mutex is cheap enough.
	static std::mutex                            mutex;
	static uint64_t                              skipped = 0;
	static uint64_t                              total   = 0;
	static std::chrono::steady_clock::time_point since   = std::chrono::steady_clock::now();
	std::scoped_lock                             lock(mutex);
	skipped++;
	total++;
	if (const auto now = std::chrono::steady_clock::now(); now - since >= std::chrono::seconds(5)) {
		PipelineCacheLog("Async pipelines: skipped {} draws in {:.0f} s ({} in total)", skipped,
		                 std::chrono::duration<double>(now - since).count(), total);
		skipped = 0;
		since   = now;
	}
}

vk::Pipeline PipelineCache::WaitForPipeline(const std::shared_future<vk::Pipeline>& compiling) {
	if (compiling.wait_for(std::chrono::seconds {0}) != std::future_status::ready) {
		const auto start = std::chrono::steady_clock::now();
		{
			const Common::CompilePause::Scope compile_pause;
			compiling.wait();
		}
		NotePipelineWait(
		    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
		        .count());
	}
	return compiling.get();
}

vk::Pipeline PendingPipeline::Get() const {
	if (deferred != nullptr && !deferred->Claimed()) {
		const auto start = std::chrono::steady_clock::now();
		{
			const Common::CompilePause::Scope compile_pause;
			deferred->Run();
		}
		NotePipelineWait(
		    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
		        .count());
	}
	return PipelineCache::WaitForPipeline(compiling);
}

PipelineCache::Pipeline& PipelineCache::Resolve(Pipeline& pipeline, bool wait) {
	if (wait && pipeline.deferred != nullptr && !pipeline.deferred->Claimed()) {
		const Common::CompilePause::Scope compile_pause;
		pipeline.deferred->Run();
	}
	if (pipeline.compiling.valid() &&
	    (wait || pipeline.compiling.wait_for(std::chrono::seconds {0}) == std::future_status::ready)) {
		pipeline.pipeline  = WaitForPipeline(pipeline.compiling);
		pipeline.compiling = {};
		pipeline.deferred  = nullptr;
	}
	return pipeline;
}

void PipelineCache::GraceWait(Pipeline& pipeline, std::chrono::milliseconds limit) {
	// A background creation no worker started would not progress while this waits.
	if (pipeline.grace_waited || !pipeline.compiling.valid() ||
	    (pipeline.deferred != nullptr && !pipeline.deferred->Claimed())) {
		return;
	}
	pipeline.grace_waited = true;
	const auto start      = std::chrono::steady_clock::now();
	bool       ready      = false;
	{
		const Common::CompilePause::Scope compile_pause;
		ready = pipeline.compiling.wait_for(limit) == std::future_status::ready;
	}
	NotePipelineWait(
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
	if (ready) Resolve(pipeline, false);
}

PipelineCache::PipelineCache(GraphicContext& graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path& shader_store,
                             ShaderRecompiler::IR::MemoryChangeSource* memory_changes)
    : m_graphics(graphics), m_image_heap(image_heap), m_memory_changes(memory_changes),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval),
      m_compute_subgroup_size(graphics.SupportsComputeWave64() ? 64u : 32u),
      m_max_compute_shared_memory(
          graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize),
      m_translators(TranslatorThreads()) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
	if (CreateStats::Enabled()) {
		// A periodic line on PerfSummary's interval, while its reporter runs.
		CreateStats::RegisterPeriodicLine();
	}
	{
		const Common::CompilePause::Scope compile_pause;
		WarmUp(shader_store);
	}
	if (CreateStats::Enabled()) {
		PipelineCacheLog("{}", CreateStats::Line());
	}
	MarkProgramsKnown();
	if (const auto mode = Lookahead::EnvMode(); mode != Lookahead::Mode::Off) {
		m_lookahead = std::make_unique<Lookahead>(mode, LookaheadHooks());
		std::printf("Lookahead: resource walks ahead of the command thread (%s)\n",
		            mode == Lookahead::Mode::Verify ? "verify" : "on");
	}
}

PipelineCache::~PipelineCache() {
	// Queued translations and background pipelines are dropped; running ones end before
	// anything they use goes.
	m_ahead_stop = true;
	// The resolve thread reads programs' plans.
	m_lookahead.reset();
	*m_deferred_stop = true;
	StopStoreDecoders();
	m_replayers.reset();
	m_translators.Finish();
	m_workers.Finish();
	Save();
	for (const auto replaced: m_replaced_pipelines) {
		m_graphics.device.destroyPipeline(replaced, nullptr);
	}
	auto destroy = [this](auto& pipelines) {
		for (auto& pipeline: pipelines | std::views::values) {
			Resolve(pipeline, true);
			if (pipeline.optimized.valid()) {
				m_graphics.device.destroyPipeline(pipeline.optimized.get(), nullptr);
			}
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			// Stored modules nothing asked for have no handle.
			const auto handle = module.stored == nullptr ? module.module
			                    : module.stored->decoded ? module.stored->handle
			                                             : vk::ShaderModule {};
			m_graphics.device.destroyShaderModule(handle, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
	if (CreateStats::Enabled()) {
		PipelineCacheLog("{}", CreateStats::Line());
	}
	PipelineBinaryStore::Get().Close();
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	if (LazyShaderStore()) {
		// Loading it costs a replay 1 GB or more; the driver's own disk cache still serves the
		// pipelines a frame creates.
		PipelineCacheLog("Vulkan pipeline cache: not used (lazy shader store)");
		return;
	}
	// RADV keeps every pipeline it builds in its own disk cache and holds what a cache object
	// loads in memory: PPSA38500's 700 MB file kept about 400 MB of the heap for nothing new.
	// KYTY_DRIVER_CACHE=1 loads it anyway.
	if (m_graphics.driver_id == vk::DriverId::eMesaRadv) {
		const char* keep = std::getenv("KYTY_DRIVER_CACHE");
		if (keep == nullptr || keep[0] != '1') {
			PipelineCacheLog("Vulkan pipeline cache: not used (RADV's disk cache serves pipelines)");
			return;
		}
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	// Our own pipeline binaries: the driver's cache alone does not keep them across builds or past
	// its size (PipelineBinaryStore).
	PipelineBinaryStore::Get().Open(m_graphics,
	                                std::filesystem::path("_PipelineCache") / (title_id + ".binaries"));
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	// The file is mapped, not copied on the heap: the driver copies what it keeps, so a heap
	// buffer would be a second full copy for as long as it lives. Mapped pages are file cache the
	// kernel can drop, and the mapping is released as soon as the cache object exists.
	DriverCacheFile initial_data;
	if (cache_exists) {
		initial_data = DriverCacheFile::Map(m_driver_cache_path);
		const auto signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		const auto prefix    = signature.size() + sizeof(uint64_t);
		if (initial_data.data == nullptr || initial_data.size < prefix ||
		    initial_data.size > std::numeric_limits<uint32_t>::max()) {
			initial_data.Release();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		} else {
			uint64_t payload_hash = 0;
			std::memcpy(&payload_hash, initial_data.data + signature.size(), sizeof(payload_hash));
			initial_data.data += prefix;
			initial_data.size -= prefix;
			if (std::memcmp(initial_data.data - prefix, signature.data(), signature.size()) != 0 ||
			    XXH3_64bits(initial_data.data, initial_data.size) != payload_hash) {
				initial_data.Release();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)", path);
			}
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size;
	create.pInitialData    = initial_data.data;
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && initial_data.data != nullptr) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.Release();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	const size_t loaded_size = initial_data.size;
	initial_data.Release();
	if (loaded_size != 0) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(loaded_size) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	m_recipes.Finish();
	if (m_driver_cache_dirty && m_driver_cache != nullptr) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

// KYTY_MESH_INDIRECT_GPU (on unless 0; runtime toggle mesh_indirect_gpu overrides it): where
// the task shader is not usable (AMD), indirect mesh draws keep their records on the GPU. A
// compute pass turns each record into a mesh launch and a parameter block the mesh shader reads by
// device address (MeshIndirectPrepass in renderDraw.cpp), instead of the CPU reading the
// records back (one GPU wait per readback). The toggle is re-read every 200 ms. World A/B
// (il_ab2, il_ab3): args copy-back waits 25-30 ms/f -> 0, wall time per operation -5 to -11 %.
static bool MeshIndirectGpuEnabled() {
	static const bool env = [] {
		const char* text = std::getenv("KYTY_MESH_INDIRECT_GPU");
		return text == nullptr || text[0] != '0';
	}();
	if (!Common::RuntimeToggles::Enabled()) {
		return env;
	}
	static std::atomic<int64_t> next {0};
	static std::atomic<bool>    value {false};
	const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	if (now >= next.load(std::memory_order_relaxed)) {
		next.store(now + 200, std::memory_order_relaxed);
		const int toggle = Common::RuntimeToggles::Find("mesh_indirect_gpu");
		value.store(toggle < 0 ? env : toggle == 1, std::memory_order_relaxed);
	}
	return value.load(std::memory_order_relaxed);
}

bool PipelineCache::PrepareGraphicsStages(const HW::Context& context, const HW::UserConfig& user_config,
                                          const HW::Shader& shaders, DrawRenderState& state,
                                          GraphicsStageInputs& out, bool ahead) {
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = shaders.GetVs();
	const auto& pixel_regs        = shaders.GetPs();
	auto&       vertex_params     = out.vertex_params;
	auto&       pixel_params      = out.pixel_params;
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	auto&       color_output_mask   = out.color_output_mask;
	color_output_mask               = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	out.pixel_active       = pixel_active;
	out.tess_active        = tess_active;
	if (tess_active) {
		// The layouts belong to the command thread.
		if (ahead) return false;
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return false;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return false;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		// AMD GPUs hang on these task+mesh draws before any task or mesh wave starts: KytyPS5
		// PR #2302 (de49ee9186) saw it with Adrenalin on an RX 6600, and RADV
		// on an RX 7800 XT loses its gfx ring the same way in GTA VI (PPSA38500): the hang report
		// names the task dispatch of an indirect non-indexed mesh draw with no wave in flight.
		// On AMD the records go through the CPU instead.
		const bool task_shader_usable = m_graphics.physical_device_properties.vendorID != 0x1002u;
		vertex_info[0].mesh.indirect_buffer = false;
		if (state.indirect_draw && !task_shader_usable && MeshIndirectGpuEnabled()) {
			vertex_info[0].indirect_offsets     = state.indirect_offsets;
			vertex_info[0].indirect_draw        = true;
			vertex_info[0].mesh.indirect_buffer = true;
		} else if (state.indirect_draw && !task_shader_usable) {
			static std::atomic_bool noted = false;
			if (!noted.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "GPU: indirect mesh draws read their records on the CPU on AMD (no task "
				    "shader).\n");
			}
		}
		if (state.indirect_draw && task_shader_usable &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	out.push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	return true;
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	state.deferrable = false;
	UpdateWalkerGuard();
	UpdateLookahead();
	MergeReplayed();
	GraphicsStageInputs inputs;
	if (!PrepareGraphicsStages(command.GetRegisters(), command.GetUserConfig(), command.GetShaders(),
	                           state, inputs, false)) {
		return;
	}
	auto&      vertex_info       = state.vertex_info;
	auto&      pixel_info        = state.ps_input_info;
	auto&      vertex_params     = inputs.vertex_params;
	auto&      pixel_params      = inputs.pixel_params;
	auto&      push_data         = inputs.push_data;
	const bool pixel_active      = inputs.pixel_active;
	const bool tess_active       = inputs.tess_active;
	const auto color_output_mask = inputs.color_output_mask;
	// Upstream already skips ordinary new-target geometry in async mode. After a presented-frame
	// stall, let the same path take a target that would otherwise wait: in mode 1 that means depth
	// and stencil writers. This is an explicit opt-in risk (KYTY_DEFER_NEW_TARGETS): a skipped
	// shadow-map or depth pre-pass draw is not redone, and a target the heuristic calls "not
	// redrawn" may keep the hole until the game draws it again. Full-screen and memory-writing
	// draws remain protected in renderDraw.cpp. It does nothing without KYTY_ASYNC_PIPELINES=1 and
	// nothing more at mode >= 2, where depth writers are skippable anyway.
	const uint32_t stall_ms = DeferNewTargetsOnStallMs();
	if (stall_ms != 0 && AsyncPipelineMode() != 0) {
		const auto& context       = command.GetRegisters();
		const auto  frame         = static_cast<uint64_t>(command.GetContext().GetGpu().GetFrameNum());
		bool        redrawn       = true;
		uint32_t    color_targets = 0;
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			if ((color_output_mask & (1u << slot)) == 0) {
				continue;
			}
			const auto address = context.GetRenderTarget(slot).base.addr;
			if (address != 0) {
				color_targets++;
				redrawn = NoteTargetDraw(address, frame) && redrawn;
			}
		}
		if (color_targets == 0) {
			const auto& depth = context.GetDepthRenderTarget();
			const auto  base  = depth.z_write_base_addr != 0 ? depth.z_write_base_addr
			                                                : depth.z_read_base_addr;
			if (base != 0) {
				redrawn = NoteTargetDraw(base, frame);
			}
		}
		if (!redrawn) {
			using Change = Common::CompilePause::FrameStallTracker::Change;
			const auto now_ms = static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::milliseconds>(
			        std::chrono::steady_clock::now().time_since_epoch())
			        .count());
			std::scoped_lock lock(m_frame_stall_mutex);
			Change           change = Change::None;
			state.deferrable = m_frame_stall.Update(frame, now_ms, stall_ms, &change);
			if (change == Change::Started) {
				PipelineCacheLog(
				    "[async] no frame for {} ms (frame {}): stalled draws into targets not seen "
				    "redrawn may be skipped while their pipelines build (KYTY_DEFER_NEW_TARGETS)",
				    stall_ms, frame);
			} else if (change == Change::Ended) {
				PipelineCacheLog(
				    "[async] frame {} recorded after the stall: {} new-target draws were skipped "
				    "while their pipelines built ({} in all)",
				    frame, m_frame_stall.deferred, m_frame_stall.deferred_total);
			}
		}
	}
	if (pixel_active) {
		const auto* pixel_program = GetProgram(pixel_params, pixel_info, push_data);
		if (pixel_program == nullptr) {
			vertex_info[0].stage = {};
			return;
		}
		const auto& pixel_module = *pixel_program;
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (GetProgram(vertex_params[i], vertex_info[i], push_data) == nullptr) {
			vertex_info[0].stage = {};
			return;
		}
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Program);
	UpdateWalkerGuard();
	UpdateLookahead();
	MergeReplayed();
	input_info.host_subgroup_size = m_compute_subgroup_size;
	const auto        params      = PrepareProgram(regs, input_info);
	// TranslateComputeAhead prepares its input like this.
	input_info.lds_storage = input_info.lds_size_dwords * 4u > m_max_compute_shared_memory;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

bool PipelineCache::RetryComputeProgram(const HW::ComputeShaderInfo& regs,
                                        ShaderComputeInputInfo&      input_info) {
	auto params = PrepareProgram(regs, input_info);
	// A skipped program holds no modules or pipelines: dropping the marker is enough to try its
	// translation again. Other programs and stored records are untouched.
	std::erase_if(m_program_cache, [&](const auto& entry) {
		return entry.first.stage == ShaderType::Compute && entry.first.hash == params.hash &&
		       entry.second.skip_dispatch && entry.second.modules.empty() &&
		       !entry.second.lookahead;
	});
	return GetComputeProgram(regs, input_info) != nullptr;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets,
                                                            bool wait, bool fast_first) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Pipeline);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::PipelineLookups);
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	if (PsviOracle::On()) {
		PsviOracle::GraphicsPipeline(key, targets, state.mrt_mask, static_cast<uint32_t>(state.topology));
	}
	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	if (!inserted) {
		Expedite(Resolve(pipeline, wait));
		Upgrade(pipeline);
		return pipeline;
	}

	{
		// Compile reason: the nearest key with the same stages, by the parts that differ.
		size_t      same_stages = 0;
		std::string parts       = "new-stages";
		for (const auto& other: m_graphics_pipelines | std::views::keys) {
			if (&other == &iter->first || other.stage_ids != key.stage_ids) continue;
			std::string differ;
			if (std::memcmp(&other.rendering, &key.rendering, sizeof(key.rendering)) != 0)
				differ += " rendering";
			if (std::memcmp(&other.vertex_input, &key.vertex_input, sizeof(key.vertex_input)) != 0)
				differ += " vertex_input";
			const auto* a = reinterpret_cast<const uint8_t*>(&other.static_params);
			const auto* b = reinterpret_cast<const uint8_t*>(&key.static_params);
			using P = PipelineStaticParameters;
			static constexpr std::pair<size_t, const char*> fields[] = {
			    {offsetof(P, negative_one_to_one), "negative_one_to_one"},
			    {offsetof(P, depth_clip_enable), "depth_clip_enable"},
			    {offsetof(P, topology), "topology"},
			    {offsetof(P, patch_control_points), "patch_control_points"},
			    {offsetof(P, primitive_restart_enable), "primitive_restart"},
			    {offsetof(P, samples), "samples"},
			    {offsetof(P, sample_shading_enable), "sample_shading"},
			    {offsetof(P, alpha_to_coverage_enable), "alpha_to_coverage"},
			    {offsetof(P, color_mask), "color_mask"},
			    {offsetof(P, provoking_vtx_last), "provoking_vtx_last"},
			    {offsetof(P, polygon_mode), "polygon_mode"},
			    {offsetof(P, color_srcblend), "blend"},
			    {sizeof(P), ""},
			};
			for (size_t f = 0; f + 1 < std::size(fields); f++) {
				if (std::memcmp(a + fields[f].first, b + fields[f].first,
				                fields[f + 1].first - fields[f].first) != 0) {
					differ += fmt::format(" {}", fields[f].second);
				}
			}
			if (same_stages++ == 0 || differ.size() < parts.size()) parts = differ;
		}
		PipelineCacheLog("Pipeline compile: graphics{} ({} keys with these stages)", parts,
		                 same_stages);
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		Common::PerfSummary::Add(Common::PerfSummary::Counter::PipelinesCreated);
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineLayouts(m_graphics, pipeline, stages);
		StartCompile(
		    pipeline,
		    [this, layout = pipeline.pipeline_layout, &key = iter->first, stages](bool optimize) {
			    return CreateHostPipeline(m_graphics, layout, key, stages, m_driver_cache, optimize);
		    },
		    fast_first);
	}
	StorePipeline(key);
	CheckpointDriverCache();

	return Resolve(pipeline, wait);
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info,
                                                           bool                          wait) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Pipeline);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::PipelineLookups);
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	if (!inserted) {
		Expedite(Resolve(pipeline, wait));
		Upgrade(pipeline);
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::PerfSummary::Add(Common::PerfSummary::Counter::PipelinesCreated);
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		const auto* stage = &module;
		CreatePipelineLayouts(m_graphics, pipeline, {&stage, 1});
		// Dispatches always wait for their pipelines.
		StartCompile(
		    pipeline,
		    [this, layout = pipeline.pipeline_layout, stage](bool optimize) {
			    return CreateHostPipeline(m_graphics, layout, *stage, m_driver_cache, optimize);
		    },
		    true);
	}
	CheckpointDriverCache();

	return Resolve(pipeline, wait);
}
} // namespace Libs::Graphics
