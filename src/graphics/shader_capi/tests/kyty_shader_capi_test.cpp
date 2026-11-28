// kyty_shader_capi_test: exercises the translator library through its C ABI only (kyty_shader.h).
//
//   kyty_shader_capi_test store <dir with PPSA*.recipes and .shaders> [samples=400] [threads=8]
//     Opens the store and recipes read-only, picks `samples` recipes spread over the file whose
//     module id the store holds, translates and emits each through the C ABI with the store
//     header's host profile, and compares module id, SPIR-V, compiled info and specialization with
//     the stored module (byte-identical), and the resource plan with the program's stored plan.
//     Then runs the same set from `threads` threads at once and compares again; reports timings.
//   kyty_shader_capi_test walk
//     Walker unit test through the C ABI on synthetic host memory (see kyty_shader_capi_walk.cpp).
//   kyty_shader_capi_test errors
//     Translator fatal errors are contained and reported; the thread translates again afterwards.
//
// Exit code 0 only when every check passed.

#include "graphics/shader_capi/kyty_shader.h"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

int RunWalkTests(); // kyty_shader_capi_walk.cpp

namespace {

double Seconds(std::chrono::steady_clock::time_point start) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct Sample {
	uint32_t recipe = 0;
	uint32_t store_index = 0;
};

enum Outcome { Identical, TranslateFailed, EmitFailed, OtherId, OtherSpirv, OtherInfo, LoadFailed, OutcomeCount };
const char* const kOutcomeNames[] = {"identical", "translate failed", "emit failed", "other module id",
                                     "other SPIR-V", "other info/specialization", "store load failed"};

struct Result {
	Outcome  outcome     = Identical;
	int      plan_same   = -1; // -1: no stored plan for the program
	uint64_t spirv_words = 0;
	double   translate_s = 0, emit_s = 0;
	std::string message;
};

Result Check(const kyty_shader_store* store, const kyty_shader_recipes* recipes, const Sample& sample,
             const kyty_shader_host_profile& profile, bool second_emit) {
	Result             result;
	kyty_shader_recipe recipe {};
	kyty_shader_recipes_get(recipes, sample.recipe, &recipe);
	kyty_shader_translate_input input {};
	kyty_shader_recipe_translate_input(&recipe, &input);
	kyty_shader_error   error {};
	kyty_shader_program* program = nullptr;
	auto                 start   = std::chrono::steady_clock::now();
	if (kyty_shader_translate(&input, profile, &program, &error) != KYTY_SHADER_OK) {
		result.outcome = TranslateFailed;
		result.message = error.message;
		return result;
	}
	result.translate_s = Seconds(start);
	kyty_shader_module* module = nullptr;
	start                      = std::chrono::steady_clock::now();
	auto status = kyty_shader_emit(program, recipe.specialization, recipe.specialization_size,
	                               recipe.window, profile, &module, &error);
	if (status == KYTY_SHADER_OK && second_emit) {
		// The second emit translates again (the first consumed the cached translation).
		kyty_shader_module_release(module);
		module = nullptr;
		status = kyty_shader_emit(program, recipe.specialization, recipe.specialization_size,
		                          recipe.window, profile, &module, &error);
	}
	result.emit_s = Seconds(start);
	if (status != KYTY_SHADER_OK) {
		kyty_shader_program_release(program);
		result.outcome = EmitFailed;
		result.message = error.message;
		return result;
	}
	kyty_shader_module* stored = nullptr;
	if (kyty_shader_store_load_module(store, sample.store_index, &stored, &error) != KYTY_SHADER_OK) {
		result.outcome = LoadFailed;
		result.message = error.message;
	} else {
		kyty_shader_module_info mine {}, theirs {};
		mine.struct_size = theirs.struct_size = sizeof(mine);
		kyty_shader_module_get_info(module, &mine);
		kyty_shader_module_get_info(stored, &theirs);
		size_t     words = 0, stored_words = 0;
		const auto* spirv        = kyty_shader_module_spirv(module, &words);
		const auto* stored_spirv = kyty_shader_module_spirv(stored, &stored_words);
		size_t     info_size = 0, stored_info_size = 0, spec_size = 0, stored_spec_size = 0;
		const auto* info        = kyty_shader_module_info_blob(module, &info_size);
		const auto* stored_info = kyty_shader_module_info_blob(stored, &stored_info_size);
		const auto* spec        = kyty_shader_module_specialization(module, &spec_size);
		const auto* stored_spec = kyty_shader_module_specialization(stored, &stored_spec_size);
		result.spirv_words      = words;
		if (mine.module_id != recipe.module_id || mine.module_id != theirs.module_id) {
			result.outcome = OtherId;
		} else if (words != stored_words || std::memcmp(spirv, stored_spirv, words * 4) != 0) {
			result.outcome = OtherSpirv;
		} else if (info_size != stored_info_size || std::memcmp(info, stored_info, info_size) != 0 ||
		           spec_size != stored_spec_size || std::memcmp(spec, stored_spec, spec_size) != 0 ||
		           mine.mesh_task != theirs.mesh_task ||
		           mine.rect_parameter_count != theirs.rect_parameter_count) {
			result.outcome = OtherInfo;
		}
		// The program's plan: translated vs stored (the first record of the program holds it).
		uint32_t plan_index = 0;
		if (kyty_shader_store_find_program(store, &recipe.key, &plan_index) == KYTY_SHADER_OK) {
			kyty_shader_plan *mine_plan = nullptr, *stored_plan = nullptr;
			kyty_shader_blob *mine_bytes = nullptr, *stored_bytes = nullptr;
			if (kyty_shader_program_get_plan(program, &mine_plan) == KYTY_SHADER_OK &&
			    kyty_shader_store_load_plan(store, plan_index, &stored_plan, nullptr) == KYTY_SHADER_OK &&
			    kyty_shader_plan_serialize(mine_plan, &mine_bytes, nullptr) == KYTY_SHADER_OK &&
			    kyty_shader_plan_serialize(stored_plan, &stored_bytes, nullptr) == KYTY_SHADER_OK) {
				size_t a = 0, b = 0;
				const auto* pa = kyty_shader_blob_data(mine_bytes, &a);
				const auto* pb = kyty_shader_blob_data(stored_bytes, &b);
				result.plan_same = a == b && std::memcmp(pa, pb, a) == 0;
			}
			kyty_shader_blob_release(mine_bytes);
			kyty_shader_blob_release(stored_bytes);
			kyty_shader_plan_release(mine_plan);
			kyty_shader_plan_release(stored_plan);
		}
	}
	kyty_shader_module_release(stored);
	kyty_shader_module_release(module);
	kyty_shader_program_release(program);
	return result;
}

int RunStoreTest(const std::filesystem::path& dir, size_t sample_count, size_t threads) {
	kyty_shader_version_info version {};
	version.struct_size = sizeof(version);
	kyty_shader_get_version(&version);
	std::printf("kyty_shader ABI %u.%u, store format %" PRIu64 ", input info sizes VS %u PS %u CS %u, %s\n",
	            version.abi_version >> 16, version.abi_version & 0xffff, version.store_format_version,
	            version.vertex_input_info_size, version.pixel_input_info_size,
	            version.compute_input_info_size, version.build_label);
	char variant[128] = {};
	kyty_shader_store_variant(variant, sizeof(variant));
	std::filesystem::path recipes_path, store_path;
	for (const auto& entry: std::filesystem::directory_iterator(dir)) {
		if (entry.path().extension() == ".recipes") recipes_path = entry.path();
	}
	if (recipes_path.empty()) {
		std::fprintf(stderr, "no .recipes file in %s\n", dir.string().c_str());
		return 2;
	}
	store_path = dir / (recipes_path.stem().string() + variant + ".shaders");
	std::printf("store %s, recipes %s (codegen switches %" PRIx64 ")\n", store_path.string().c_str(),
	            recipes_path.string().c_str(), kyty_shader_codegen_switches());

	kyty_shader_error error {};
	auto              start = std::chrono::steady_clock::now();
	kyty_shader_store* store = nullptr;
	if (kyty_shader_store_open(store_path.string().c_str(), &store, &error) != KYTY_SHADER_OK) {
		std::fprintf(stderr, "store open failed: %s\n", error.message);
		return 2;
	}
	kyty_shader_store_info info {};
	info.struct_size = sizeof(info);
	kyty_shader_store_get_info(store, &info);
	std::printf("store: %.1f MB, %u records (%u modules, %u pipelines, %u layouts, %u failed), %.1f MB "
	            "valid, keyed stamp %016" PRIx64 ", opened in %.2f s\n",
	            static_cast<double>(info.file_size) / 1e6, info.record_count, info.module_count,
	            info.pipeline_count, info.layout_count, info.failed_count,
	            static_cast<double>(info.valid_bytes) / 1e6, info.keyed_stamp, Seconds(start));
	std::printf("store profile: maintenance8=%u float_min_max=%u clock_ps=%u robust=%u r8srgb=%u "
	            "r8g8srgb=%u relaxed=%u ray_query=%u deriv_quads=%u deriv_linear=%u lds_sync=%u "
	            "heap_capacity=%u shared_mem=%u\n",
	            info.profile.maintenance8, info.profile.float_min_max, info.profile.device_clock_period_ps,
	            info.profile.robust_buffer_access, info.profile.r8_srgb_views,
	            info.profile.r8g8_srgb_views, info.profile.relaxed_float, info.profile.ray_query,
	            info.profile.compute_derivative_quads, info.profile.compute_derivative_linear,
	            info.profile.lds_lane_sync, info.profile.image_heap_capacity,
	            info.max_compute_shared_memory);
	start = std::chrono::steady_clock::now();
	kyty_shader_recipes* recipes = nullptr;
	if (kyty_shader_recipes_open(recipes_path.string().c_str(), &recipes, &error) != KYTY_SHADER_OK) {
		std::fprintf(stderr, "recipes open failed: %s\n", error.message);
		return 2;
	}
	kyty_shader_recipes_info rinfo {};
	rinfo.struct_size = sizeof(rinfo);
	kyty_shader_recipes_get_info(recipes, &rinfo);
	std::printf("recipes: %u codes, %u variants, %u pipelines, %.1f MB, opened in %.2f s\n",
	            rinfo.code_count, rinfo.variant_count, rinfo.pipeline_count,
	            static_cast<double>(rinfo.file_size) / 1e6, Seconds(start));

	// Candidates: usable recipes whose recorded id the store holds, one per id.
	std::vector<Sample>          candidates;
	std::unordered_set<uint64_t> seen;
	uint32_t                     unusable = 0, absent = 0;
	for (uint32_t i = 0; i < rinfo.variant_count; ++i) {
		kyty_shader_recipe recipe {};
		kyty_shader_recipes_get(recipes, i, &recipe);
		if (recipe.code == nullptr || recipe.input_info_usable == 0) {
			unusable++;
			continue;
		}
		uint32_t index = 0;
		if (kyty_shader_store_find_module(store, recipe.module_id, &index) != KYTY_SHADER_OK) {
			absent++;
			continue;
		}
		if (seen.insert(recipe.module_id).second) candidates.push_back({i, index});
	}
	std::vector<Sample> samples;
	const size_t        step = sample_count == 0 || sample_count >= candidates.size()
	                               ? 1 : candidates.size() / sample_count;
	for (size_t i = 0; i < candidates.size() && samples.size() < sample_count; i += step) {
		samples.push_back(candidates[i]);
	}
	std::printf("candidates: %zu recipes with a stored module (%u unusable, %u not in this store); "
	            "sampling %zu\n", candidates.size(), unusable, absent, samples.size());

	const auto profile = info.profile;
	int        failures = 0;
	const auto report = [&](const char* name, const std::vector<Result>& results, double wall) {
		size_t counts[OutcomeCount] = {};
		size_t plan_same = 0, plan_other = 0, plan_none = 0;
		double translate = 0, emit = 0;
		uint64_t words = 0;
		for (const auto& r: results) {
			counts[r.outcome]++;
			(r.plan_same < 0 ? plan_none : r.plan_same ? plan_same : plan_other)++;
			translate += r.translate_s;
			emit += r.emit_s;
			words += r.spirv_words;
		}
		std::printf("%s: %zu modules in %.2f s wall (translate %.2f s, emit %.2f s summed over threads; "
		            "%.1f M SPIR-V words)\n", name, results.size(), wall, translate, emit,
		            static_cast<double>(words) / 1e6);
		for (int o = 0; o < OutcomeCount; ++o) {
			if (counts[o] != 0 || o == Identical) std::printf("  %-26s %zu\n", kOutcomeNames[o], counts[o]);
		}
		std::printf("  plans: %zu identical, %zu differ, %zu without a stored plan\n", plan_same,
		            plan_other, plan_none);
		int shown = 0;
		for (size_t i = 0; i < results.size(); ++i) {
			if (results[i].outcome == Identical) continue;
			failures++;
			if (shown++ < 10) {
				kyty_shader_recipe recipe {};
				kyty_shader_recipes_get(recipes, samples[i].recipe, &recipe);
				std::printf("  FAIL stage %u hash %016" PRIx64 " id %016" PRIx64 ": %s %s\n",
				            recipe.key.stage, recipe.key.hash, recipe.module_id,
				            kOutcomeNames[results[i].outcome], results[i].message.c_str());
			}
		}
	};

	// Single thread.
	std::vector<Result> serial(samples.size());
	start = std::chrono::steady_clock::now();
	for (size_t i = 0; i < samples.size(); ++i) {
		serial[i] = Check(store, recipes, samples[i], profile, false);
	}
	report("1 thread", serial, Seconds(start));

	// `threads` threads over the same samples; every 4th sample also emits twice (re-translation).
	std::vector<Result> parallel(samples.size());
	std::atomic<size_t> next {0};
	start = std::chrono::steady_clock::now();
	std::vector<std::thread> pool;
	for (size_t t = 0; t < threads; ++t) {
		pool.emplace_back([&] {
			for (size_t i; (i = next.fetch_add(1)) < samples.size();) {
				parallel[i] = Check(store, recipes, samples[i], profile, i % 4 == 0);
			}
		});
	}
	for (auto& thread: pool) thread.join();
	char name[64];
	std::snprintf(name, sizeof(name), "%zu threads", threads);
	report(name, parallel, Seconds(start));

	// Keys: the C ABI's module id helper agrees with the recipes.
	size_t id_checked = 0, id_same = 0;
	for (size_t i = 0; i < samples.size(); i += 7) {
		kyty_shader_recipe recipe {};
		kyty_shader_recipes_get(recipes, samples[i].recipe, &recipe);
		kyty_shader_module* stored = nullptr;
		if (kyty_shader_store_load_module(store, samples[i].store_index, &stored, nullptr) != KYTY_SHADER_OK) continue;
		kyty_shader_module_info mi {};
		mi.struct_size = sizeof(mi);
		kyty_shader_module_get_info(stored, &mi);
		uint64_t id = 0;
		if (kyty_shader_module_id(&recipe.key, mi.push_data_start_dword, recipe.specialization,
		                          recipe.specialization_size, nullptr, 0, &id, nullptr) == KYTY_SHADER_OK) {
			id_checked++;
			id_same += id == recipe.module_id;
		}
		kyty_shader_module_release(stored);
	}
	std::printf("module id helper: %zu of %zu ids equal the recipes'\n", id_same, id_checked);
	if (id_same != id_checked) failures++;

	kyty_shader_recipes_close(recipes);
	kyty_shader_store_close(store);
	std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}

// Fatal translator errors come back as a status; the process and the thread go on translating.
int RunErrorTests() {
	kyty_shader_version_info version {};
	version.struct_size = sizeof(version);
	kyty_shader_get_version(&version);
	std::vector<uint8_t>  input_info(version.compute_input_info_size, 0);
	const auto            profile = kyty_shader_default_profile();
	int                   failures = 0;
	const auto translate = [&](const std::vector<uint32_t>& code, kyty_shader_error& error) {
		kyty_shader_translate_input input {};
		input.struct_size     = sizeof(input);
		input.stage           = KYTY_SHADER_STAGE_COMPUTE;
		input.code            = code.data();
		input.code_dwords     = static_cast<uint32_t>(code.size());
		input.input_info      = input_info.data();
		input.input_info_size = static_cast<uint32_t>(input_info.size());
		input.wave_size       = 64;
		input.shader_hash     = 0x1234;
		kyty_shader_program* program = nullptr;
		const auto status = kyty_shader_translate(&input, profile, &program, &error);
		if (status == KYTY_SHADER_OK) {
			kyty_shader_module* module = nullptr;
			const auto emitted = kyty_shader_emit(program, nullptr, 0, {0, 32}, profile, &module, &error);
			kyty_shader_module_release(module);
			kyty_shader_program_release(program);
			return emitted;
		}
		return status;
	};
	kyty_shader_error error {};
	// Undecodable words, then a program without an end.
	for (const auto& bad: {std::vector<uint32_t>(16, 0xffffffffu), std::vector<uint32_t> {0x7e000280u}}) {
		const auto status = translate(bad, error);
		std::printf("error test: bad code -> status %d: %s\n", status, error.message);
		if (status == KYTY_SHADER_OK) failures++;
	}
	// s_endpgm: still translates and emits on this thread.
	const auto status = translate({0xbf810000u}, error);
	std::printf("error test: s_endpgm after the failures -> status %d %s\n", status, error.message);
	if (status != KYTY_SHADER_OK) failures++;
	// Bad arguments are rejected before the translator runs.
	kyty_shader_program* program = nullptr;
	if (kyty_shader_translate(nullptr, profile, &program, &error) != KYTY_SHADER_ERROR_INVALID_ARGUMENT) failures++;
	kyty_shader_translate_input small {};
	small.struct_size = 8;
	if (kyty_shader_translate(&small, profile, &program, &error) != KYTY_SHADER_ERROR_ABI) failures++;
	std::printf("error test: %s\n", failures == 0 ? "PASS" : "FAIL");
	return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
	kyty_shader_init_options options {};
	options.struct_size = sizeof(options);
	options.quiet_log   = std::getenv("KYTY_SHADER_CAPI_TEST_LOG") == nullptr ? 1 : 0;
	kyty_shader_init(&options);
	if (argc >= 2 && std::strcmp(argv[1], "walk") == 0) return RunWalkTests();
	if (argc >= 2 && std::strcmp(argv[1], "errors") == 0) return RunErrorTests();
	if (argc >= 3 && std::strcmp(argv[1], "store") == 0) {
		const size_t samples = argc >= 4 ? std::strtoul(argv[3], nullptr, 10) : 400;
		const size_t threads = argc >= 5 ? std::strtoul(argv[4], nullptr, 10) : 8;
		return RunStoreTest(argv[2], samples, threads);
	}
	std::fprintf(stderr, "usage: %s store <_PipelineCache dir> [samples=400] [threads=8] | walk | errors\n", argv[0]);
	return 2;
}
