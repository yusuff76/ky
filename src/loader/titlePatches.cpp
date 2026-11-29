#include "loader/titlePatches.h"

#include "loader/dynLockHook.h"

#include "common/common.h"

#include "common/labelGuard.h"
#include "common/runtimeToggles.h"
#include "common/virtualMemory.h"
#include "kernel/memory.h"
#include "loader/x64InstructionEmulator.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace Loader::TitlePatches {

namespace {

struct BytePatch {
	uint64_t             offset; // from the main program's base (eboot va)
	std::vector<uint8_t> original;
	std::vector<uint8_t> replacement;
};

struct TitlePatch {
	const char*            name; // KYTY_GAME_PATCH_<name>
	const char*            title_id;
	const char*            app_ver;
	bool                   default_on;
	const char*            what;
	std::vector<BytePatch> bytes;
};

// GTA VI (PPSA38500) 01.002.001.
const std::vector<TitlePatch>& Patches() {
	static const std::vector<TitlePatch> patches = {
	    // Render init (0x85434b0) sets the global async-compute switch (byte 0xE7BBB11) to 1 with
	    // `mov al,1` at 0x8543a19; nothing else writes it. 46 functions branch on it and take
	    // their same-queue path when it is 0, as with the SafeMode preset: no SubmitAcb, no
	    // cross-queue fences (AcbWaitRegMem/DcbWaitRegMem), no virtual-timeline waits.
	    {"NO_ASYNC",
	     "PPSA38500",
	     "01.002.001",
	     true,
	     "async compute off (global 0xE7BBB11 = 0): every pass on the graphics queue",
	     {{0x8543a19, {0xb0, 0x01, 0x31, 0xc9}, {0xb0, 0x00, 0x31, 0xc9}}}},
	    // GPU-written sync words get pages of their own (KUNAMAP round 3): device init allocates
	    // the timeline label arrays (*0xE3BF118: 0x200 bytes, *0xE3BF120: 0x180) and the fence
	    // words (*0xE3BEF00: 0x1000 bytes) with 128-byte alignment from the GPU-visible allocator,
	    // so small GPU-written buffers (Autofocus CS_ComputeLensParameters' output) shared their
	    // 4 KiB tracker page and every CPU poll of a label copied that page back. Size and
	    // alignment become 0x1000: same contents, no false sharing.
	    {"PAGE_ISOLATE",
	     "PPSA38500",
	     "01.002.001",
	     false,
	     "label arrays and fence words on 4 KiB pages of their own",
	     {{0x8519fde, {0xbe, 0x80, 0x00, 0x00, 0x00}, {0xbe, 0x00, 0x10, 0x00, 0x00}},
	      {0x851a0cd, {0xbe, 0x00, 0x02, 0x00, 0x00}, {0xbe, 0x00, 0x10, 0x00, 0x00}},
	      {0x851a0d2, {0xba, 0x80, 0x00, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}},
	      {0x851a134, {0xbe, 0x80, 0x01, 0x00, 0x00}, {0xbe, 0x00, 0x10, 0x00, 0x00}},
	      {0x851a139, {0xba, 0x80, 0x00, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}}}},
	};
	return patches;
}

// -1: not set, 0: off, 1: on.
int EnvSwitch(const char* name) {
	const std::string variable = std::string("KYTY_GAME_PATCH_") + name;
	const char*       value    = std::getenv(variable.c_str());
	if (value == nullptr || value[0] == '\0') {
		return -1;
	}
	return value[0] == '0' ? 0 : 1;
}

// LABEL_LOADS: the loads of the label word in the timeline wait 0x255cc0 (eboot va), all into
// RAX: `mov rax,[r15]` (49 8b 07) and one `mov rax,[rcx+rax]` (48 8b 04 01).
struct LabelLoad {
	uint64_t             offset;
	std::vector<uint8_t> bytes;
};

const std::vector<LabelLoad>& LabelLoads() {
	static const std::vector<LabelLoad> loads = {
	    {0x255e0f, {0x48, 0x8b, 0x04, 0x01}}, {0x255e78, {0x49, 0x8b, 0x07}},
	    {0x255e8d, {0x49, 0x8b, 0x07}},       {0x255ead, {0x49, 0x8b, 0x07}},
	    {0x255edb, {0x49, 0x8b, 0x07}},       {0x255f32, {0x49, 0x8b, 0x07}},
	    {0x255f4e, {0x49, 0x8b, 0x07}},
	};
	return loads;
}

// The label arrays: pointers in eboot globals 0xE3BF118 (16 x 32 bytes) and 0xE3BF120 (12 x 32).
constexpr uint64_t kLabelArrayPtr  = 0xE3BF118;
constexpr uint64_t kLabelArrayPtr2 = 0xE3BF120;

struct LabelLoadState {
	std::atomic<bool>     enabled {false};
	std::atomic<bool>     active {true}; // runtime toggle label_loads (KYTY_TOGGLE_FILE), for A/B
	uint64_t              base = 0;
	std::array<uint64_t, 8> pcs {};
	std::array<uint8_t, 8>  lengths {};
	size_t                count = 0;
	bool                  verify = false; // KYTY_GAME_PATCH_LABEL_LOADS=verify
	std::atomic<uint64_t> served {0}, verified {0}, differed {0};
};

LabelLoadState g_label_loads;

thread_local uint64_t t_verify_value   = 0;
thread_local bool     t_verify_pending = false;

void SetupLabelLoads(const Program& program) {
	const int   env      = EnvSwitch("LABEL_LOADS");
	const char* env_text = std::getenv("KYTY_GAME_PATCH_LABEL_LOADS");
	if (env != 1) {
		std::printf("Title patch LABEL_LOADS (PPSA38500 01.002.001): off (KYTY_GAME_PATCH_LABEL_LOADS=1 "
		            "turns it on)\n");
		return;
	}
	auto& state  = g_label_loads;
	state.base   = program.base_vaddr;
	state.verify = env_text != nullptr && std::strcmp(env_text, "verify") == 0;
	for (const auto& load: LabelLoads()) {
		const auto* code = reinterpret_cast<const uint8_t*>(program.base_vaddr + load.offset);
		if (std::memcmp(code, load.bytes.data(), load.bytes.size()) != 0 ||
		    state.count >= state.pcs.size()) {
			std::printf("Title patch LABEL_LOADS: original bytes differ, not applied\n");
			state.count = 0;
			return;
		}
		state.pcs[state.count]     = program.base_vaddr + load.offset;
		state.lengths[state.count] = static_cast<uint8_t>(load.bytes.size());
		state.count++;
	}
	Common::LabelGuard::g_arrays[0] = {program.base_vaddr + kLabelArrayPtr, 16 * 32};
	Common::LabelGuard::g_arrays[1] = {program.base_vaddr + kLabelArrayPtr2, 12 * 32};
	Common::LabelGuard::g_enabled.store(true, std::memory_order_release);
	state.enabled.store(true, std::memory_order_release);
	if (Common::RuntimeToggles::Enabled()) {
		// The fault handler must not take the toggle file's mutex: a helper thread re-reads it.
		std::thread([] {
			for (;;) {
				const int toggle = Common::RuntimeToggles::Find("label_loads");
				g_label_loads.active.store(toggle != 0, std::memory_order_relaxed);
				std::this_thread::sleep_for(std::chrono::milliseconds(250));
			}
		}).detach();
	}
	std::printf("Title patch LABEL_LOADS applied%s: timeline-label polls on GPU-dirty pages read the "
	            "backing (no copy-back)\n",
	            state.verify ? " in verify mode (copies back anyway and compares)" : "");
}

[[nodiscard]] bool InLabelArray(uint64_t vaddr) {
	for (const auto& array: Common::LabelGuard::g_arrays) {
		const auto base = Common::LabelGuard::ArrayBase(array);
		if (base != 0 && vaddr >= base && vaddr + 8 <= base + array.bytes) {
			return true;
		}
	}
	return false;
}

} // namespace

bool TryServeLabelLoad(uint64_t pc, uint64_t fault_vaddr, void* native_context) {
	auto& state = g_label_loads;
	if (!state.enabled.load(std::memory_order_acquire) ||
	    !state.active.load(std::memory_order_relaxed)) {
		return false;
	}
	size_t index = 0;
	while (index < state.count && state.pcs[index] != pc) {
		index++;
	}
	// After any GPU write over a label byte, the copy-back path decides (the GPU value wins).
	if (index == state.count || (fault_vaddr & 7u) != 0 || !InLabelArray(fault_vaddr) ||
	    Common::LabelGuard::g_gpu_overlaps.load(std::memory_order_acquire) != 0) {
		return false;
	}
	uint64_t value = 0;
	if (!Libs::LibKernel::Memory::TryReadBacking(fault_vaddr, &value, sizeof(value))) {
		return false;
	}
	if (state.verify) {
		t_verify_value   = value;
		t_verify_pending = true;
		return false;
	}
	X64InstructionEmulator::CompleteLoad64(native_context, state.lengths[index], value);
	const auto served = state.served.fetch_add(1, std::memory_order_relaxed) + 1;
	if ((served & (served - 1)) == 0 && served >= 16) {
		std::printf("Title patch LABEL_LOADS: %" PRIu64 " label loads served from the backing\n",
		            served);
	}
	return true;
}

void VerifyLabelLoad(uint64_t fault_vaddr) {
	if (!t_verify_pending) {
		return;
	}
	t_verify_pending = false;
	auto&    state   = g_label_loads;
	uint64_t current = 0;
	// After the copy-back the backing holds the downloaded bytes; no access to the mapping here.
	if (!Libs::LibKernel::Memory::TryReadBacking(fault_vaddr, &current, sizeof(current))) {
		return;
	}
	const auto verified = state.verified.fetch_add(1, std::memory_order_relaxed) + 1;
	const auto differed =
	    state.differed.load(std::memory_order_relaxed) + (current != t_verify_value ? 1u : 0u);
	if (current != t_verify_value) {
		state.differed.fetch_add(1, std::memory_order_relaxed);
	}
	if ((verified & (verified - 1)) == 0 && verified >= 16) {
		std::printf("Title patch LABEL_LOADS verify: %" PRIu64 " label loads compared, %" PRIu64
		            " differed from the backing (a label can also advance in between), gpu "
		            "overlaps %" PRIu64 "\n",
		            verified, differed,
		            Common::LabelGuard::g_gpu_overlaps.load(std::memory_order_relaxed));
	}
}

namespace {

// Logs where the label arrays and fence words landed (PAGE_ISOLATE checks), once they exist.
void LogSyncWordPages(const Program& program) {
	const uint64_t base = program.base_vaddr;
	std::thread([base] {
		for (int i = 0; i < 600; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(500));
			uint64_t labels = 0, labels2 = 0, fences = 0;
			std::memcpy(&labels, reinterpret_cast<const void*>(base + 0xE3BF118), 8);
			std::memcpy(&labels2, reinterpret_cast<const void*>(base + 0xE3BF120), 8);
			std::memcpy(&fences, reinterpret_cast<const void*>(base + 0xE3BEF00), 8);
			if (labels != 0 && labels2 != 0 && fences != 0) {
				std::printf("GTA VI sync words: labels 0x%" PRIx64 " (+0x200) labels2 0x%" PRIx64
				            " (+0x180) fences 0x%" PRIx64 " (+0x1000); 4 KiB aligned: %d %d %d\n",
				            labels, labels2, fences, (labels & 0xfffu) == 0, (labels2 & 0xfffu) == 0,
				            (fences & 0xfffu) == 0);
				std::fflush(stdout);
				return;
			}
		}
	}).detach();
}

// DYN_LOCKS (GTA VI 01.002.001, opt-in: KYTY_GAME_PATCH_DYN_LOCKS=1): every call of the
// dynamic-resource lock 0x133e600 appends the locked buffer {address, size, type, base} to a ring
// that PSVI drains once per frame (dynLockHook.h has the machine code). K6: a dynamic resource has
// 2 or 3 buffers, each with its own unchanged descriptor, rewritten by the CPU after this lock;
// 97 call sites in 39 functions, so the hook sits at the function entry (call-site independent).
constexpr uint64_t kDynLockFn = 0x133e600;
DynLockHook::Ring  g_dyn_ring;
std::atomic<bool>  g_dyn_active {false};

void* AllocateStub(size_t bytes) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
#else
	void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	return p == MAP_FAILED ? nullptr : p;
#endif
}

void SetupDynLocks(const Program& program) {
	if (EnvSwitch("DYN_LOCKS") != 1) {
		std::printf("Title patch DYN_LOCKS (PPSA38500 01.002.001): off (KYTY_GAME_PATCH_DYN_LOCKS=1 turns it on)\n");
		return;
	}
	auto* entry = reinterpret_cast<uint8_t*>(program.base_vaddr + kDynLockFn);
	if (std::memcmp(entry, DynLockHook::kOriginal, DynLockHook::kPatchBytes) != 0) {
		std::printf("Title patch DYN_LOCKS: original bytes differ, not applied\n");
		return;
	}
	auto* stub = static_cast<uint8_t*>(AllocateStub(4096));
	if (stub == nullptr) {
		std::printf("Title patch DYN_LOCKS: no executable stub memory, not applied\n");
		return;
	}
	const uint64_t wrapper =
	    DynLockHook::BuildStub(stub, reinterpret_cast<uint64_t>(stub), entry,
	                           reinterpret_cast<uint64_t>(entry) + DynLockHook::kPatchBytes,
	                           reinterpret_cast<uint64_t>(&g_dyn_ring), DynLockHook::kCapacity);
	(void)Common::VirtualMemory::FlushInstructionCache(reinterpret_cast<uint64_t>(stub), DynLockHook::kStubBytes);
	uint8_t bytes[DynLockHook::kPatchBytes];
	DynLockHook::BuildEntry(bytes, wrapper);
	std::memcpy(entry, bytes, sizeof(bytes));
	(void)Common::VirtualMemory::FlushInstructionCache(reinterpret_cast<uint64_t>(entry), sizeof(bytes));
	g_dyn_active.store(true, std::memory_order_release);
	std::printf("Title patch DYN_LOCKS applied: dynamic-resource locks (0x%" PRIx64 ") logged to a %u-entry ring at %p\n",
	            kDynLockFn, DynLockHook::kCapacity, static_cast<void*>(&g_dyn_ring));
}

} // namespace

const void* DynLockRing(uint32_t* capacity) {
	if (!g_dyn_active.load(std::memory_order_acquire)) {
		return nullptr;
	}
	if (capacity != nullptr) {
		*capacity = DynLockHook::kCapacity;
	}
	return &g_dyn_ring;
}

void Apply(Program* main_program) {
	if (main_program == nullptr || main_program->base_vaddr == 0) {
		return;
	}
	std::string title_id;
	std::string app_ver;
	if (!SystemContentParamSfoGetString("TITLE_ID", &title_id) ||
	    !SystemContentParamSfoGetString("APP_VER", &app_ver)) {
		return;
	}
	for (const auto& patch: Patches()) {
		if (title_id != patch.title_id || app_ver != patch.app_ver) {
			continue;
		}
		const int  env = EnvSwitch(patch.name);
		const bool on  = env < 0 ? patch.default_on : env == 1;
		if (!on) {
			std::printf("Title patch %s (%s %s): off (KYTY_GAME_PATCH_%s=%d)\n", patch.name,
			            patch.title_id, patch.app_ver, patch.name, patch.default_on ? 0 : 1);
			continue;
		}
		bool matches = true;
		for (const auto& bytes: patch.bytes) {
			const auto* code =
			    reinterpret_cast<const uint8_t*>(main_program->base_vaddr + bytes.offset);
			if (bytes.original.size() != bytes.replacement.size() ||
			    std::memcmp(code, bytes.original.data(), bytes.original.size()) != 0) {
				matches = false;
				break;
			}
		}
		if (!matches) {
			std::printf("Title patch %s: original bytes differ, not applied\n", patch.name);
			continue;
		}
		for (const auto& bytes: patch.bytes) {
			const auto address = main_program->base_vaddr + bytes.offset;
			std::memcpy(reinterpret_cast<void*>(address), bytes.replacement.data(),
			            bytes.replacement.size());
			(void)Common::VirtualMemory::FlushInstructionCache(address, bytes.replacement.size());
		}
		std::printf("Title patch %s applied: %s\n", patch.name, patch.what);
	}
	if (title_id == "PPSA38500" && app_ver == "01.002.001") {
		SetupLabelLoads(*main_program);
		SetupDynLocks(*main_program);
		LogSyncWordPages(*main_program);
	}
	std::fflush(stdout);
}

} // namespace Loader::TitlePatches
