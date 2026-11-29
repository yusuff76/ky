#include "graphics/psvi.h"

#include "common/common.h"
#include "common/nullBackend.h"
#include "common/runtimeToggles.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/agc.h"
#include "loader/systemContent.h"
#include "loader/titlePatches.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace Libs::Graphics::Psvi {

namespace {

// Mirrors crates/psvi-ffi/include/psvi_ffi.h (interface version 5; a version-4 library still loads):
// psvi_ffi_create takes the PSVI
// backend's host table (PsviHostVTable, table version 2), the same one the replay server hands the
// backend, so the live and the replay path read guest memory through the same adapter, and in drive
// mode the drive table (PsviDriveVTable, version 1) through which PSVI performs what the guest
// observes of its GPU. Versions and the struct sizes are checked on both sides.
// v5 (additive): psvi_ffi_shader_record (full shader registration record) and drive table version 2
// (flip_buffer: the display buffer behind a flip). A v4 library gets the version-1 drive table.
constexpr uint32_t AbiVersion        = 5;
constexpr uint32_t AbiVersionMin     = 4;
constexpr uint32_t DriveTableVersion = 2;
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

// PsviDriveVTable: called on PSVI's scan thread only.
struct DriveTable {
	uint32_t size;
	uint32_t version;
	const void* ctx;
	int32_t (*write_label)(const void*, uint64_t, uint64_t, uint32_t);
	void (*wake)(const void*, uint64_t);
	int32_t (*write)(const void*, uint64_t, const uint8_t*, size_t);
	uint64_t (*gpu_clock)(const void*);
	void (*interrupt)(const void*, uint32_t, uint32_t);
	void (*flip)(const void*, uint32_t, uint32_t, int32_t, uint32_t, uint64_t);
	int32_t (*wait_flip_done)(const void*, int32_t, uint64_t);
	// Version 2 (interface v5): the display buffer of (handle, index). Returns 1 when filled.
	int32_t (*flip_buffer)(const void*, uint32_t, int32_t, struct FlipBuffer*);
};
static_assert(sizeof(DriveTable) == 80);
constexpr uint32_t DriveTableV1Size = 72;

// PsviFlipBuffer (interface v5): what the video-out registration says about a display buffer.
struct FlipBuffer {
	uint32_t size;
	uint32_t vk_format;         // VkFormat of the buffer as the presenter reads it
	uint64_t address;           // guest address of the pixels
	uint64_t metadata_address;  // DCC metadata (0: uncompressed)
	uint32_t width;
	uint32_t height;
	uint32_t guest_format;      // Prospero buffer format
	uint32_t bytes_per_element;
	uint32_t flags;             // bit 0: DCC-compressed
	uint32_t reserved;
};
static_assert(sizeof(FlipBuffer) == 48);

// PsviShaderRecord (interface v5): a shader registration as sceAgcCreateShader saw it.
struct ShaderRecord {
	uint32_t size;
	uint32_t shader_type;
	uint64_t code_address;
	uint64_t user_data;        // guest pointer to the ShaderUserData header (0: none)
	uint64_t input_semantics;  // guest pointer (0: none)
	uint32_t num_input_semantics;
	uint32_t code_size_bytes;
	uint32_t scratch_size_dwords;
	uint32_t reserved;
};
static_assert(sizeof(ShaderRecord) == 48);

// PsviPhysRange (interface v5): one guest mapping of direct memory (memory identity of aliases).
struct PhysRange {
	uint64_t va;
	uint64_t len;
	uint64_t phys;
	uint32_t prot;
	uint32_t memory_type;
};
static_assert(sizeof(PhysRange) == 32);

struct Api {
	uint32_t (*abi_version)()                                           = nullptr;
	void* (*create)(const Host*, const DriveTable*, const uint8_t*, size_t) = nullptr;
	void (*submit)(const void*, uint32_t, uint64_t, uint32_t)           = nullptr;
	void (*release)(const void*, uint64_t, uint32_t)                    = nullptr;
	void (*flip)(const void*, uint64_t)                                 = nullptr;
	void (*suspend_point)(const void*)                                  = nullptr;
	void (*shader)(const void*, uint64_t, uint32_t, uint32_t)           = nullptr;
	void (*set_enabled)(const void*, int32_t)                           = nullptr;
	int32_t (*set_option)(const void*, const uint8_t*, size_t, int64_t)  = nullptr;
	void (*shutdown)(const void*)                                       = nullptr;
	int32_t (*attach_window)(const void*, const void*)                  = nullptr; // v3, drive mode
	void (*host_counter)(const void*, uint32_t, uint64_t)               = nullptr; // v3, drive mode
	void (*mem_event)(const void*, uint32_t, uint64_t, uint64_t)        = nullptr; // v3, drive mode
	int32_t (*lock_ring)(const void*, const void*, uint32_t)             = nullptr; // v4
	void (*mem_region)(const void*, uint64_t, uint64_t, uint32_t, uint32_t, const uint8_t*, size_t) = nullptr; // v4
	int32_t (*fault)(const void*, uint64_t, int32_t)                     = nullptr; // v4, signal context
	int32_t (*fatal)(const void*, uint8_t*, size_t, size_t*)             = nullptr; // v4
	void (*shader_record)(const void*, const ShaderRecord*)              = nullptr; // v5
	int32_t (*phys_census)(const void*, const struct PhysRange*, size_t) = nullptr; // v5
	uint32_t abi                                                        = 0;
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
    // Drive mode: psvi_affinity (pin PSVI's scan thread to the least game-loaded physical core),
    // psvi_coh=1/2 (coherence audit: GPU-read set / all direct memory; 0 off).
    {"psvi_affinity", "affinity", 1, 0, -1}, {"psvi_coh", "coherence", 1, 0, -1},
    {"psvi_coh_all", "coherence", 2, 0, -1},
    // psvi_coh_prod=1: coherence mode 3 (production: dynamic-resource locks, AMPR events, descriptor
    // pools); psvi_coh_audit=1: mode 4 (production + audit of all other memory, registered
    // incrementally; listed after psvi_coh_prod so a line switching both ends in mode 4);
    // psvi_coh_e=1: synthetic class-E range (the latest timer-query result page) fetched on fault.
    // (Toggle values are 0/1 only: Common::RuntimeToggles::Find.)
    {"psvi_coh_prod", "coherence", 3, 0, -1}, {"psvi_coh_audit", "coherence", 4, 0, -1},
    {"psvi_coh_e", "coh_e", 1, 0, -1},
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

// ---- drive mode callbacks (PSVI's scan thread). Guest addresses are host addresses; the null
// backend protects no guest page, so plain stores are what the command processor does under
// KYTY_NULL_GPU (graphicsRun.cpp ReleaseMem / WriteData / NullDmaData). ----

bool GuestRangeOk(uint64_t addr, size_t len) {
	return addr >= 0x10000 && len <= (1u << 28) && addr + len > addr;
}

int32_t DriveWriteLabel(const void* /*ctx*/, uint64_t addr, uint64_t value, uint32_t bytes) {
	if ((bytes != 4 && bytes != 8) || !GuestRangeOk(addr, bytes)) {
		return 1;
	}
	// GPU-side writes go through the fault-free backing alias when the address is direct memory:
	// they must not trip CPU write tracking or a class-E protected page (PSVI's coherence hooks).
	if (!LibKernel::Memory::TryWriteBacking(addr, &value, bytes)) {
		std::memcpy(reinterpret_cast<void*>(addr), &value, bytes);
	}
	return 0;
}

int32_t DriveWrite(const void* /*ctx*/, uint64_t addr, const uint8_t* data, size_t len) {
	if (!GuestRangeOk(addr, len)) {
		return 1;
	}
	if (!LibKernel::Memory::TryWriteBacking(addr, data, len)) {
		std::memmove(reinterpret_cast<void*>(addr), data, len);
	}
	return 0;
}

uint64_t DriveClock(const void* /*ctx*/) {
	return Sync::ReadReferenceClock();
}

void DriveInterrupt(const void* /*ctx*/, uint32_t queue, uint32_t context_id) {
	if (auto* r = AgcRenderer(); r != nullptr) {
		r->TriggerInterrupt(static_cast<int>(queue), context_id);
		Common::NullBackend::Add(Common::NullBackend::Counter::Interrupts);
	}
}

void DriveFlip(const void* /*ctx*/, uint32_t /*queue*/, uint32_t handle, int32_t index, uint32_t mode,
               uint64_t arg) {
	if (auto* r = AgcRenderer(); r != nullptr) {
		r->GetVideoOut().FlipFromPsvi(static_cast<int>(handle), index, static_cast<int>(mode),
		                              static_cast<int64_t>(arg));
		Common::NullBackend::Add(Common::NullBackend::Counter::Flips);
	}
}

int32_t DriveWaitFlipDone(const void* /*ctx*/, int32_t /*index*/, uint64_t label) {
	// Like CommandProcessor::WaitFlipDone: blocks until no pending flip names the buffer. A wait
	// without a label (blank/black buffer) has nothing to wait for.
	if (label != 0) {
		if (auto* r = AgcRenderer(); r != nullptr) {
			r->GetVideoOut().WaitFlipDone(reinterpret_cast<const uint64_t*>(label));
		}
	}
	return 1;
}

int32_t DriveFlipBuffer(const void* /*ctx*/, uint32_t handle, int32_t index, FlipBuffer* out) {
	if (out == nullptr) {
		return 0;
	}
	Graphics::ImageInfo info {};
	if (!VideoOut::VideoOutBufferImage(static_cast<int>(handle), index, &info)) {
		return 0;
	}
	*out                   = FlipBuffer {};
	out->size              = sizeof(FlipBuffer);
	out->vk_format         = static_cast<uint32_t>(static_cast<VkFormat>(info.pixel_format));
	out->address           = info.data.address;
	out->metadata_address  = info.metadata.range.address;
	out->width             = info.extent.width;
	out->height            = info.extent.height;
	out->guest_format      = static_cast<uint32_t>(info.guest_format);
	out->bytes_per_element = info.bytes_per_block;
	out->flags             = info.metadata.kind == Graphics::ImageMetadataKind::Dcc ? 1u : 0u;
	return 1;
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

// v4: every guest virtual range with its protection, memory type, kind and name, for the
// coherence audit's classification (suspend-point thread, once per audit start).
void SendRegionCensus() {
	if (g_api.mem_region == nullptr) {
		return;
	}
	uint64_t addr  = 0;
	uint32_t count = 0;
	LibKernel::Memory::VirtualQueryInfo info {};
	while (count < 200000 &&
	       LibKernel::Memory::KernelVirtualQuery(reinterpret_cast<const void*>(addr), 1, &info, sizeof(info)) == 0 &&
	       info.end > addr) {
		const uint32_t kind = (info.is_flexible ? 1u : 0u) | (info.is_direct ? 2u : 0u) | (info.is_stack ? 4u : 0u) |
		                      (info.is_pooled ? 8u : 0u) | (info.is_committed ? 16u : 0u) |
		                      (info.is_gpu_prt ? 32u : 0u) | (info.amm_usage ? 64u : 0u);
		const auto type_kind = (static_cast<uint32_t>(info.memory_type) & 0xffffu) | (kind << 16);
		g_api.mem_region(g_api.ctx, info.start, info.end - info.start, static_cast<uint32_t>(info.protection),
		                 type_kind, reinterpret_cast<const uint8_t*>(info.name), strnlen(info.name, sizeof(info.name)));
		addr = info.end;
		count++;
	}
	std::printf("PSVI: region census: %u guest ranges sent\n", count);
}

// v5: every guest mapping of direct memory with its direct-memory offset (PSVI's memory identity
// for memory mapped at several guest addresses). Suspend-point thread, drive mode, a few times per run.
void SendPhysCensus() {
	if (g_api.phys_census == nullptr) {
		return;
	}
	std::vector<PhysRange> v;
	uint64_t addr = 0;
	LibKernel::Memory::VirtualQueryInfo info {};
	while (v.size() < 200000 &&
	       LibKernel::Memory::KernelVirtualQuery(reinterpret_cast<const void*>(addr), 1, &info, sizeof(info)) == 0 &&
	       info.end > addr) {
		if (info.is_direct && info.end > info.start) {
			v.push_back(PhysRange {info.start, info.end - info.start, info.offset, static_cast<uint32_t>(info.protection),
			                       static_cast<uint32_t>(info.memory_type)});
		}
		addr = info.end;
	}
	const int32_t r = g_api.phys_census(g_api.ctx, v.data(), v.size());
	std::printf("PSVI: direct-memory census: %zu mappings sent: %d\n", v.size(), r);
}

// v4: the DYN_LOCKS title patch's ring (titlePatches.h), once it exists.
bool g_ring_sent = false;
void SendLockRing() {
	if (g_ring_sent || g_api.lock_ring == nullptr) {
		return;
	}
	uint32_t    capacity = 0;
	const void* ring     = Loader::TitlePatches::DynLockRing(&capacity);
	if (ring != nullptr) {
		g_ring_sent = true;
		std::printf("PSVI: dynamic-resource lock ring handed over: %d\n", g_api.lock_ring(g_api.ctx, ring, capacity));
	}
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
	if (const char* m = std::getenv("KYTY_PSVI_MODE");
	    m != nullptr && std::strcmp(m, "drive") == 0 && !Common::NullBackend::Enabled()) {
		std::printf("PSVI: drive mode needs the null backend\n");
		std::exit(1);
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
	ok = ok && Bind(library, "psvi_ffi_attach_window", api.attach_window) &&
	     Bind(library, "psvi_ffi_host_counter", api.host_counter) &&
	     Bind(library, "psvi_ffi_mem_event", api.mem_event) && Bind(library, "psvi_ffi_lock_ring", api.lock_ring) &&
	     Bind(library, "psvi_ffi_mem_region", api.mem_region) && Bind(library, "psvi_ffi_fault", api.fault) &&
	     Bind(library, "psvi_ffi_fatal", api.fatal);
	api.abi = ok ? api.abi_version() : 0u;
	if (!ok || api.abi < AbiVersionMin || api.abi > AbiVersion) {
		std::printf("PSVI: %s: missing symbols or ABI version %u (want %u..%u)\n", path, api.abi,
		            AbiVersionMin, AbiVersion);
		return;
	}
	if (api.abi >= 5 && (!Bind(library, "psvi_ffi_shader_record", api.shader_record) ||
	                     !Bind(library, "psvi_ffi_phys_census", api.phys_census))) {
		std::printf("PSVI: %s: ABI %u without psvi_ffi_shader_record\n", path, api.abi);
		return;
	}
	// The host descriptions must outlive the context: static storage, never freed.
	static const Host       host {sizeof(Host), HostTableAbi, nullptr, &ReadGuest, &ViewGuest, &Log};
	static const DriveTable drive {sizeof(DriveTable), DriveTableVersion, nullptr, &DriveWriteLabel,
	                               nullptr, &DriveWrite, &DriveClock, &DriveInterrupt, &DriveFlip,
	                               &DriveWaitFlipDone, &DriveFlipBuffer};
	// A version-4 library knows only the version-1 prefix (72 bytes, no flip_buffer).
	static const DriveTable drive_v1 {DriveTableV1Size, 1, nullptr, &DriveWriteLabel, nullptr, &DriveWrite,
	                                  &DriveClock, &DriveInterrupt, &DriveFlip, &DriveWaitFlipDone, nullptr};
	const char* mode_env = std::getenv("KYTY_PSVI_MODE");
	const bool  drive_mode = mode_env != nullptr && std::strcmp(mode_env, "drive") == 0;
	if (mode_env != nullptr && !drive_mode && std::strcmp(mode_env, "observe") != 0) {
		std::printf("PSVI: unknown KYTY_PSVI_MODE=%s (observe|drive)\n", mode_env);
		std::exit(1);
	}
	// Drive mode: "mode":"drive" goes first into the JSON config (KYTY_PSVI_CONFIG may add fields).
	const char* user   = std::getenv("KYTY_PSVI_CONFIG");
	std::string config = user != nullptr ? user : "";
	if (drive_mode) {
		const auto brace = config.find('{');
		if (brace == std::string::npos) {
			config = R"({"mode":"drive"})";
		} else {
			const auto rest = config.find_first_not_of(" \t\r\n", brace + 1);
			const bool empty = rest == std::string::npos || config[rest] == '}';
			config.insert(brace + 1, empty ? R"("mode":"drive")" : R"("mode":"drive",)");
		}
	}
	const DriveTable* drive_table = api.abi >= 5 ? &drive : &drive_v1;
	api.ctx = api.create(&host, drive_mode ? drive_table : nullptr,
	                     reinterpret_cast<const uint8_t*>(config.data()), config.size());
	if (api.ctx == nullptr) {
		std::printf("PSVI: psvi_ffi_create failed (config: %s)\n", config.c_str());
		// Drive mode without PSVI would leave the title without a GPU.
		if (drive_mode) {
			std::exit(1);
		}
		return;
	}
	g_api = api; // published before the flags; the guest has not started yet
	std::printf("PSVI: %s loaded from %s (interface v%u)\n",
	            drive_mode ? "DRIVE mode (PSVI completes the title's GPU work)" : "observer", path, api.abi);
	Detail::g_drive.store(drive_mode, std::memory_order_release);
	// KYTY_PSVI_WINDOW=1 (drive mode): PSVI presents into this window with its own Vulkan device;
	// the emulator's swapchain is released first (one swapchain per native window).
	// KYTY_PSVI_WINDOW_VALIDATION=1: validation layer on PSVI's instance; KYTY_PSVI_WINDOW_LAVAPIPE=1.
	if (const char* w = std::getenv("KYTY_PSVI_WINDOW"); drive_mode && w != nullptr && std::strcmp(w, "1") == 0) {
		struct Win {
			uint32_t size;
			uint32_t kind;
			void*    display;
			uint64_t window;
			uint32_t flags;
			uint32_t reserved;
		} win {sizeof(Win), 0, nullptr, 0, 0, 0};
		static_assert(sizeof(Win) == 32);
		const auto env1 = [](const char* n) {
			const char* v = std::getenv(n);
			return v != nullptr && std::strcmp(v, "1") == 0;
		};
		win.flags = (env1("KYTY_PSVI_WINDOW_VALIDATION") ? 1u : 0u) | (env1("KYTY_PSVI_WINDOW_LAVAPIPE") ? 2u : 0u);
		if (WindowReleaseForExternalPresenter(&win.kind, &win.display, &win.window)) {
			const int32_t r = api.attach_window(api.ctx, &win);
			std::printf("PSVI: window kind %u attached to PSVI's presenter: %d\n", win.kind, r);
		} else {
			std::printf("PSVI: KYTY_PSVI_WINDOW: no native window handle\n");
		}
	}
	Detail::g_loaded.store(true, std::memory_order_release);
	Detail::g_on.store(true, std::memory_order_release);
	// Drive mode: PSVI is the title's GPU; if it fails (scan-thread panic, scan error, lost
	// release) the title would wait for labels forever. Stop the run loudly instead.
	if (drive_mode) {
		std::thread([] {
			for (;;) {
				std::this_thread::sleep_for(std::chrono::milliseconds(200));
				char   message[1024];
				size_t needed = 0;
				if (g_api.fatal(g_api.ctx, reinterpret_cast<uint8_t*>(message), sizeof(message) - 1, &needed) == 1) {
					message[needed < sizeof(message) - 1 ? needed : sizeof(message) - 1] = '\0';
					std::printf("PSVI FATAL (drive mode): %s\nPSVI: stopping the run\n", message);
					std::fflush(stdout);
					std::_Exit(3);
				}
			}
		}).detach();
	}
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
		// Drive mode: PSVI is the GPU; psvi_stop / psvi_off would stop the title.
		if (!Drive() && Common::RuntimeToggles::Find("psvi_stop") == 1) {
			g_toggle_stop = true;
			Detail::g_on.store(false, std::memory_order_relaxed);
			std::printf("PSVI: psvi_stop: shutting the observer down\n");
			// Joins PSVI's scan thread after it finishes the queue: off the game thread.
			std::thread([] { g_api.shutdown(g_api.ctx); }).detach();
			return;
		}
		const int off = !Drive() && Common::RuntimeToggles::Find("psvi_off") == 1 ? 1 : 0;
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
					if (std::strcmp(t.toggle, "psvi_coh_audit") == 0 && v == 1) {
						SendRegionCensus(); // the audit classifies by mapping: send them first
					}
					const int64_t value = v == 1 ? t.value_on : t.value_off;
					g_api.set_option(g_api.ctx, reinterpret_cast<const uint8_t*>(t.option), std::strlen(t.option), value);
				}
			}
		}
	}
	if (Drive()) {
		SendLockRing();
		// The pools are mapped once early; resend now and then for later mapping changes.
		static uint64_t census_frame = 0;
		census_frame++;
		if (census_frame == 1 || census_frame == 30 || census_frame % 600 == 0) {
			SendPhysCensus();
		}
		uint64_t us1000 = 0;
		uint64_t us30   = 0;
		uint64_t other  = 0;
		LibKernel::UsleepCounts(&us1000, &us30, &other);
		g_api.host_counter(g_api.ctx, 0, us1000);
	}
	if (On()) {
		g_api.suspend_point(g_api.ctx);
	}
}

bool Fault(uint64_t addr, bool write) {
	return g_api.fault(g_api.ctx, addr, write ? 1 : 0) == 1;
}

void MemEvent(uint32_t kind, uint64_t addr, uint64_t len) {
	g_api.mem_event(g_api.ctx, kind, addr, len);
}

void ShaderRegistered(uint64_t code_address, uint32_t shader_type, uint32_t code_bytes, uint64_t user_data,
                      uint64_t input_semantics, uint32_t num_input_semantics, uint32_t scratch_size_dwords) {
	if (g_api.shader_record != nullptr) {
		const ShaderRecord r {sizeof(ShaderRecord), shader_type,     code_address,          user_data,
		                      input_semantics,      num_input_semantics, code_bytes,        scratch_size_dwords,
		                      0};
		g_api.shader_record(g_api.ctx, &r);
		return;
	}
	g_api.shader(g_api.ctx, code_address, shader_type, code_bytes);
}

} // namespace Libs::Graphics::Psvi
