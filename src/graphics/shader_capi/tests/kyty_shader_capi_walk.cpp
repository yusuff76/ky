// Walker unit test through the C ABI on synthetic memory. The plans are built with the translator's
// IR (adapted from tests/ResourceMaterializationTests.cpp TestNativeNestedSrtRefresh and
// UserDataBufferPlan), serialized, and from then on used only through kyty_shader.h: deserialize,
// walk on host memory, walk from 8 threads at once with per-thread scratch on one plan, walk fake
// guest addresses through the C ABI's fault handler and reader, and reject truncated user data.

#include "graphics/shader_capi/kyty_shader.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "SrtWalkerTestMemory.h" // tests/: AddValueBlock, SrtProgram (its FakeGuestMemory is unused)

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void Expect(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "walk test: FAILED: %s\n", text);
		g_failures++;
	}
}

std::array<uint32_t, 2> PointerWords(const void* pointer) {
	const auto address = reinterpret_cast<uint64_t>(pointer);
	return {static_cast<uint32_t>(address) | 3u, static_cast<uint32_t>(address >> 32u) | 0xabcd0000u};
}

// user data (2 dwords at s4) -> table (2 dwords: pointer) -> leaf; flattened SRT reads the
// pointer words and two leaf words (TestNativeNestedSrtRefresh).
std::vector<uint8_t> NestedSrtPlanBytes() {
	using namespace Libs::Graphics::ShaderRecompiler::IR;
	auto program            = SrtProgram(0u);
	program.user_data_base  = 4;
	program.user_data_count = 2;
	auto&      block        = *program.blocks[0];
	const auto emit         = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
        return Value(&block.AppendNewInst(opcode, args));
	};
	const auto low  = emit(ValueOpcode::GetUserData, {Value(ScalarReg(4))});
	const auto high = emit(ValueOpcode::GetUserData, {Value(ScalarReg(5))});
	const auto root = emit(ValueOpcode::GetAddressResource, {low, high});
	const auto read = [&](Value address, uint32_t offset) {
		const auto value = emit(ValueOpcode::LoadAddressU32, {address, Value(offset), Value(0u), Value(true)});
		value.Instruction()->SetFlags(MemoryFlags {.index = 0});
		program.srt_reads.push_back({value, static_cast<uint32_t>(program.srt_reads.size())});
		return value;
	};
	const auto pointer_low  = read(root, 0u);
	const auto pointer_high = read(root, 4u);
	auto*      leaf         = program.srt_reads[0].value.Instruction();
	leaf->Arg(0).Instruction()->SetArg(0, pointer_low);
	leaf->Arg(0).Instruction()->SetArg(1, pointer_high);
	leaf->SetArg(1, Value(7u));
	read(leaf->Arg(0), 11u);
	return SaveResourcePlan(ExtractResourcePlan(program));
}

// One buffer whose V# dword 0 is user data s0, the rest zero.
std::vector<uint8_t> UserDataBufferPlanBytes() {
	using namespace Libs::Graphics::ShaderRecompiler::IR;
	Program program;
	program.stage                      = Libs::Graphics::ShaderType::Compute;
	program.srt_plan_complete          = true;
	program.resource_tracking_complete = true;
	auto& block     = AddValueBlock(program);
	auto& user_data = block.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0))});
	DescriptorSource source;
	source.dwords[0]   = Value(&user_data);
	source.dwords[1]   = Value(0u);
	source.dwords[2]   = Value(0u);
	source.dwords[3]   = Value(0u);
	source.dword_count = 4;
	program.descriptor_sources.push_back(source);
	program.info.buffers.push_back({.source = 0});
	return SaveResourcePlan(ExtractResourcePlan(program));
}

kyty_shader_walk_input Input(const uint32_t* user_data, uint32_t count) {
	kyty_shader_walk_input input {};
	input.struct_size     = sizeof(input);
	input.user_data       = user_data;
	input.user_data_count = count;
	return input;
}

int FakeRead(void* user, uint64_t address, uint32_t* values, uint32_t count) {
	++*static_cast<std::atomic<uint32_t>*>(user);
	for (uint32_t i = 0; i < count; ++i, address += 4) {
		switch (address) {
			case 0x1000u: values[i] = 0x2003u; break;
			case 0x1004u: values[i] = 0xabcd0000u; break;
			case 0x2004u: values[i] = 0x1234u; break;
			case 0x2008u: values[i] = 0x5678u; break;
			default: return 0;
		}
	}
	return 1;
}

} // namespace

int RunWalkTests() {
	const auto start = std::chrono::steady_clock::now();
	kyty_shader_error error {};

	// Nested SRT plan through serialize/deserialize.
	const auto bytes = NestedSrtPlanBytes();
	kyty_shader_plan* plan = nullptr;
	Expect(kyty_shader_plan_deserialize(bytes.data(), bytes.size(), &plan, &error) == KYTY_SHADER_OK,
	       "plan deserialize");
	if (plan == nullptr) return 1;
	kyty_shader_plan_info info {};
	info.struct_size = sizeof(info);
	kyty_shader_plan_get_info(plan, &info);
	Expect(info.has_walker && info.walker_user_data >= 2 && info.srt_read_count >= 3,
	       "plan info (walker, user data, SRT reads)");
	kyty_shader_blob* again = nullptr;
	kyty_shader_plan_serialize(plan, &again, nullptr);
	size_t again_size = 0;
	const auto* again_bytes = kyty_shader_blob_data(again, &again_size);
	Expect(again_size == bytes.size() && std::memcmp(again_bytes, bytes.data(), again_size) == 0,
	       "plan serialize round-trips to the same bytes");
	kyty_shader_blob_release(again);

	// Host memory walks.
	kyty_shader_walk_scratch* scratch = nullptr;
	kyty_shader_walk_scratch_create(&scratch);
	std::array<uint32_t, 3> first {0u, 0x12345678u, 0xabcdef01u};
	std::array<uint32_t, 3> second {0u, 0x87654321u, 0x10fedcbau};
	auto       table     = PointerWords(first.data());
	const auto user_data = PointerWords(table.data());
	for (const auto* data: {&first, &second}) {
		table = PointerWords(data->data());
		auto                    input = Input(user_data.data(), 2);
		kyty_shader_walk_output out {};
		const bool ok = kyty_shader_walk(plan, &input, scratch, &out, &error) == KYTY_SHADER_OK;
		Expect(ok && out.flattened_srt_count == 4 && out.flattened_srt[0] == (*data)[1] &&
		           out.flattened_srt[1] == table[0] && out.flattened_srt[2] == table[1] &&
		           out.flattened_srt[3] == (*data)[2],
		       "host-memory walk: flattened SRT follows the current table");
		Expect(ok && out.walker_load_count >= 3 && out.specialization_size > 0,
		       "walk reports walker loads and a specialization blob");
	}
	{
		auto                    input = Input(user_data.data(), 1);
		kyty_shader_walk_output out {};
		Expect(kyty_shader_walk(plan, &input, scratch, &out, &error) == KYTY_SHADER_ERROR_WALK_FAILED,
		       "truncated user data is rejected");
	}

	// 8 threads, one plan, per-thread scratch and data.
	constexpr int        kThreads = 8;
	constexpr int        kWalks   = 20000;
	std::atomic<int>     thread_failures {0};
	std::vector<std::thread> pool;
	const auto           threads_start = std::chrono::steady_clock::now();
	for (int t = 0; t < kThreads; ++t) {
		pool.emplace_back([&, t] {
			kyty_shader_walk_scratch* mine = nullptr;
			kyty_shader_walk_scratch_create(&mine);
			std::array<uint32_t, 3> leaf {0u, 0u, 0u};
			auto                    tab = PointerWords(leaf.data());
			const auto              ud  = PointerWords(tab.data());
			for (int i = 0; i < kWalks; ++i) {
				leaf[1] = static_cast<uint32_t>(t * 1000003 + i);
				leaf[2] = ~leaf[1];
				auto                    input = Input(ud.data(), 2);
				kyty_shader_walk_output out {};
				if (kyty_shader_walk(plan, &input, mine, &out, nullptr) != KYTY_SHADER_OK ||
				    out.flattened_srt_count != 4 || out.flattened_srt[0] != leaf[1] ||
				    out.flattened_srt[3] != leaf[2]) {
					thread_failures++;
				}
			}
			kyty_shader_walk_scratch_release(mine);
		});
	}
	for (auto& thread: pool) thread.join();
	const double threads_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - threads_start).count();
	std::printf("walk test: %d threads x %d walks of one plan in %.3f s (%.2f us/walk/thread), %d wrong\n",
	            kThreads, kWalks, threads_s, threads_s * 1e6 / kWalks, thread_failures.load());
	Expect(thread_failures == 0, "concurrent walks with per-thread scratch");

	// Fake guest addresses: walker loads fault and the C ABI's handler completes them with the
	// walk's reader (as the emulator's handler does from the backing).
	if (kyty_shader_install_walker_fault_handler() == KYTY_SHADER_OK) {
		std::atomic<uint32_t>          reads {0};
		const std::array<uint32_t, 2> fake_user_data {0x1003u, 0xabcd0000u};
		auto                          input = Input(fake_user_data.data(), 2);
		input.read_memory = FakeRead;
		input.memory_user = &reads;
		kyty_shader_walk_output out {};
		const bool ok = kyty_shader_walk(plan, &input, scratch, &out, &error) == KYTY_SHADER_OK;
		Expect(ok && reads == 4 && out.flattened_srt_count == 4 && out.flattened_srt[0] == 0x1234u &&
		           out.flattened_srt[1] == 0x2003u && out.flattened_srt[2] == 0xabcd0000u &&
		           out.flattened_srt[3] == 0x5678u,
		       "fault-handler walk serves faulting loads from the walk's reader");
		std::printf("walk test: fake-address walk: %u reader calls\n", reads.load());
	} else {
		std::printf("walk test: no fault handler on this platform, fake-address walk skipped\n");
	}
	kyty_shader_plan_release(plan);

	// Buffer descriptor from user data.
	const auto buffer_bytes = UserDataBufferPlanBytes();
	kyty_shader_plan* buffer_plan = nullptr;
	Expect(kyty_shader_plan_deserialize(buffer_bytes.data(), buffer_bytes.size(), &buffer_plan, &error) ==
	           KYTY_SHADER_OK, "buffer plan deserialize");
	if (buffer_plan != nullptr) {
		const std::array<uint32_t, 1> ud {0x00c0ffeeu};
		auto                          input = Input(ud.data(), 1);
		kyty_shader_walk_output       out {};
		const bool ok = kyty_shader_walk(buffer_plan, &input, scratch, &out, &error) == KYTY_SHADER_OK;
		Expect(ok && out.buffer_count == 1 && out.buffers[0].dword_count == 4 &&
		           out.buffers[0].dwords[0] == 0x00c0ffeeu,
		       "buffer V# from user data");
		// The same scratch alternates plans: it must re-prepare.
		auto again_input = Input(user_data.data(), 2);
		kyty_shader_plan* nested = nullptr;
		kyty_shader_plan_deserialize(bytes.data(), bytes.size(), &nested, nullptr);
		table = PointerWords(first.data());
		Expect(kyty_shader_walk(nested, &again_input, scratch, &out, &error) == KYTY_SHADER_OK &&
		           out.flattened_srt_count == 4 && out.flattened_srt[0] == first[1],
		       "scratch switches plans");
		kyty_shader_plan_release(nested);
		kyty_shader_plan_release(buffer_plan);
	}
	kyty_shader_walk_scratch_release(scratch);
	std::printf("walk test: %s (%.2f s)\n", g_failures == 0 ? "PASS" : "FAIL",
	            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	return g_failures == 0 ? 0 : 1;
}
