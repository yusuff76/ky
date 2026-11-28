#include "graphics/psvi.h"

#include "common/common.h"
#include "common/runtimeToggles.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace Libs::Graphics::Psvi {

namespace {

// Mirrors crates/psvi-ffi/include/psvi_ffi.h (interface version 2): psvi_ffi_create takes the PSVI
// backend's host table (PsviHostVTable, table version 2), the same one the replay server hands the
// backend, so the live and the replay path read guest memory through the same adapter. Versions and
// the struct size are checked on both sides.
constexpr uint32_t AbiVersion     = 2;
constexpr uint32_t HostTableAbi   = 2;
constexpr int32_t  MemOk          = 0;
constexpr int32_t  MemUnmapped    = 1;
constexpr int32_t  MemNotContiguous = 3;

using ReadFn = int32_t (*)(const void* ctx, uint64_t seq, uint64_t addr, uint8_t* out, size_t len,
                           uint64_t* fault_addr);
using ViewFn = int32_t (*)(const void* ctx, uint64_t seq, uint64_t addr, size_t len, const uint8_t** out,
                           uint64_t* fault_addr);
using LogFn  = void (*)(const void* ctx, const uint8_t* msg, size_t len);

struct Host {
	uint32_t    size;
	uint32_t    abi_version;
	const void* ctx;
	ReadFn      read;
	ViewFn      view;
	LogFn       log;
};
static_assert(sizeof(Host) == 40);

struct Api {
	uint32_t (*abi_version)()                                           = nullptr;
	void* (*create)(const Host*, const uint8_t*, size_t)                = nullptr;
	void (*submit)(const void*, uint32_t, uint64_t, uint32_t)           = nullptr;
	void (*release)(const void*, uint64_t, uint32_t)                    = nullptr;
	void (*flip)(const void*, uint64_t)                                 = nullptr;
	void (*suspend_point)(const void*)                                  = nullptr;
	void (*shader)(const void*, uint64_t, uint32_t, uint32_t)           = nullptr;
	void (*set_enabled)(const void*, int32_t)                           = nullptr;
	int32_t (*set_option)(const void*, const uint8_t*, size_t, int64_t)  = nullptr;
	void (*shutdown)(const void*)                                       = nullptr;
	void* ctx                                                           = nullptr;
};

Api                   g_api;
std::atomic<uint64_t> g_flips {0};
int                   g_toggle_off  = 0; // last seen psvi_off (suspend-point thread only)
bool                  g_toggle_stop = false;

// Runtime toggles forwarded to psvi_ffi_set_option when they change (suspend-point thread only):
// psvi_view (zero-copy reads), psvi_verify (verification outputs), psvi_engine (1 = legacy scan
// engine), psvi_wake (1 = wake the scan thread only every 64 events), psvi_record (0 -> 1 records
// the configured number of frames; needs record_dir in KYTY_PSVI_CONFIG).
struct ForwardedToggle {
	const char* toggle;
	const char* option;
	int64_t     value_on;
	int64_t     value_off;
	int         last;
};
ForwardedToggle g_forwarded[] = {
    {"psvi_view", "view", 1, 0, -1},       {"psvi_verify", "verify", 1, 0, -1},
    {"psvi_engine", "engine", 1, 0, -1},   {"psvi_wake", "wake_min", 64, 1, -1},
    {"psvi_record", "record", 1, 0, -1},
};

void* OpenLibrary(const char* path) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return reinterpret_cast<void*>(LoadLibraryA(path));
#else
	return ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

void* Symbol(void* library, const char* name) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
	return ::dlsym(library, name);
#endif
}

std::string LoadError() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return "error " + std::to_string(GetLastError());
#else
	const char* error = ::dlerror();
	return error != nullptr ? error : "unknown error";
#endif
}

// PSVI's scan thread only. CopySparseMemory first copies through the backing alias (lock-free;
// the GPU page tracker never protects it), and for memory outside the backing (private mappings
// such as the program image, which TryReadBacking alone refuses: pi_obs saw ~65 unreadable
// indirect register tables per frame that way) copies them directly under the shared
// memory-state lock. The backing path never faults. The private path is fault-free only while
// nothing write/read-protects private mappings, which holds with KYTY_NULL_GPU=1 (no page
// tracking at all); before PSVI runs beside the GPU page tracker this path needs a
// protection-aware copy (or a refusal for tracked pages). No game thread is involved either way.
// The live host has only "now": seq is ignored.
int32_t ReadGuest(const void* /*ctx*/, uint64_t /*seq*/, uint64_t addr, uint8_t* out, size_t len,
                  uint64_t* fault_addr) {
	if (LibKernel::Memory::CopySparseMemory(addr, out, len)) {
		return MemOk;
	}
	if (fault_addr != nullptr) {
		*fault_addr = addr;
	}
	return MemUnmapped;
}

// Zero-copy view (PSVI's scan thread only): the backing alias address of a range one contiguous run
// of direct memory holds. The alias stays mapped for the whole run and the GPU page tracker never
// protects it, so the pointer never faults and stays valid (it shows the bytes the CPU stored last).
// Anything else (private mappings, gaps, ranges across runs) answers "not contiguous" and PSVI falls
// back to ReadGuest.
int32_t ViewGuest(const void* /*ctx*/, uint64_t /*seq*/, uint64_t addr, size_t len, const uint8_t** out,
                  uint64_t* /*fault_addr*/) {
	const void* p = LibKernel::Memory::TryGetBackingView(addr, len);
	if (out != nullptr) {
		*out = static_cast<const uint8_t*>(p);
	}
	return p != nullptr ? MemOk : MemNotContiguous;
}

void Log(const void* /*ctx*/, const uint8_t* msg, size_t len) {
	std::printf("%.*s\n", static_cast<int>(len), reinterpret_cast<const char*>(msg));
	std::fflush(stdout);
}

bool TitleMatches() {
	std::string title_id;
	std::string app_ver;
	return Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) &&
	       title_id == "PPSA38500" &&
	       Loader::SystemContentParamSfoGetString("APP_VER", &app_ver) && app_ver == "01.002.001";
}

template <typename T>
bool Bind(void* library, const char* name, T& out) {
	out = reinterpret_cast<T>(Symbol(library, name));
	return out != nullptr;
}

} // namespace

void Initialize() {
	const char* path = std::getenv("KYTY_PSVI");
	if (path == nullptr || path[0] == '\0' || Loaded()) {
		return;
	}
	if (!TitleMatches()) {
		std::printf("PSVI: KYTY_PSVI ignored: only GTA VI 01.002.001 is supported\n");
		return;
	}
	void* library = OpenLibrary(path);
	if (library == nullptr) {
		std::printf("PSVI: cannot load %s: %s\n", path, LoadError().c_str());
		return;
	}
	Api  api;
	bool ok = Bind(library, "psvi_ffi_abi_version", api.abi_version) &&
	          Bind(library, "psvi_ffi_create", api.create) &&
	          Bind(library, "psvi_ffi_submit", api.submit) &&
	          Bind(library, "psvi_ffi_release", api.release) &&
	          Bind(library, "psvi_ffi_flip", api.flip) &&
	          Bind(library, "psvi_ffi_suspend_point", api.suspend_point) &&
	          Bind(library, "psvi_ffi_shader", api.shader) &&
	          Bind(library, "psvi_ffi_set_enabled", api.set_enabled) &&
	          Bind(library, "psvi_ffi_set_option", api.set_option) &&
	          Bind(library, "psvi_ffi_shutdown", api.shutdown);
	if (!ok || api.abi_version() != AbiVersion) {
		std::printf("PSVI: %s: missing symbols or ABI version %u (want %u)\n", path,
		            ok ? api.abi_version() : 0u, AbiVersion);
		return;
	}
	// The host description must outlive the context: static storage, never freed.
	static const Host host {sizeof(Host), HostTableAbi, nullptr, &ReadGuest, &ViewGuest, &Log};
	const char*       config = std::getenv("KYTY_PSVI_CONFIG");
	api.ctx = api.create(&host, reinterpret_cast<const uint8_t*>(config),
	                     config != nullptr ? std::strlen(config) : 0);
	if (api.ctx == nullptr) {
		std::printf("PSVI: psvi_ffi_create failed (config: %s)\n", config != nullptr ? config : "-");
		return;
	}
	g_api = api; // published before the flags; the guest has not started yet
	std::printf("PSVI: observer loaded from %s\n", path);
	Detail::g_loaded.store(true, std::memory_order_release);
	Detail::g_on.store(true, std::memory_order_release);
	// The library stays loaded until the process ends (its scan thread may still run).
}

void Submit(uint32_t queue, const uint32_t* commands, uint32_t dwords) {
	g_api.submit(g_api.ctx, queue, reinterpret_cast<uint64_t>(commands), dwords);
}

void ReleaseRewind(const uint32_t* rewind) {
	// The REWIND packet (2 dwords) and the chaining INDIRECT_BUFFER after it (4) are final now;
	// the address is only recorded here, PSVI reads it on its own thread.
	g_api.release(g_api.ctx, reinterpret_cast<uint64_t>(rewind), 6);
}

void Flip() {
	g_api.flip(g_api.ctx, g_flips.fetch_add(1, std::memory_order_relaxed) + 1);
}

void SuspendPoint() {
	// The guest's frame boundary: one thread, once per frame, so the toggles are read here.
	if (Common::RuntimeToggles::Enabled() && !g_toggle_stop) {
		if (Common::RuntimeToggles::Find("psvi_stop") == 1) {
			g_toggle_stop = true;
			Detail::g_on.store(false, std::memory_order_relaxed);
			std::printf("PSVI: psvi_stop: shutting the observer down\n");
			// Joins PSVI's scan thread after it finishes the queue: off the game thread.
			std::thread([] { g_api.shutdown(g_api.ctx); }).detach();
			return;
		}
		const int off = Common::RuntimeToggles::Find("psvi_off") == 1 ? 1 : 0;
		if (off != g_toggle_off) {
			g_toggle_off = off;
			g_api.set_enabled(g_api.ctx, off == 0 ? 1 : 0);
			Detail::g_on.store(off == 0, std::memory_order_relaxed);
		}
		for (auto& t: g_forwarded) {
			const int v = Common::RuntimeToggles::Find(t.toggle);
			if (v >= 0 && v != t.last) {
				t.last = v;
				// psvi_record acts on a change to 1 only; the others set their value on every change.
				if (std::strcmp(t.option, "record") != 0 || v == 1) {
					g_api.set_option(g_api.ctx, reinterpret_cast<const uint8_t*>(t.option), std::strlen(t.option),
					                 v == 1 ? t.value_on : t.value_off);
				}
			}
		}
	}
	if (On()) {
		g_api.suspend_point(g_api.ctx);
	}
}

void ShaderRegistered(uint64_t code_address, uint32_t shader_type, uint32_t code_bytes) {
	g_api.shader(g_api.ctx, code_address, shader_type, code_bytes);
}

} // namespace Libs::Graphics::Psvi
