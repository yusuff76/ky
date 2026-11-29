#ifndef EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_
#define EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/virtualMemory.h"
#include <vector>

namespace Libs::Graphics {
class RenderContext;
enum class PageFaultAccess;
} // namespace Libs::Graphics

namespace Libs::LibKernel::Memory {

void Initialize();
void Shutdown();

// Guest memory usage for the performance panel. Takes only bookkeeping locks, so it never
// waits on the GPU; call it only while the memory subsystem is initialized.
struct DebugStats {
	uint64_t direct_total        = 0;
	uint64_t direct_allocated    = 0; // sceKernelAllocateDirectMemory.
	uint64_t pooled_allocated    = 0; // Memory pool expansions.
	uint64_t automatic_allocated = 0; // Extended memory.
	uint64_t direct_mapped       = 0;
	uint64_t flexible_total      = 0;
	uint64_t flexible_used       = 0;
	uint64_t pool_committed      = 0;
	uint64_t cpu_page_entries       = 0; // 2 MiB page-table entries in use.
	uint64_t gpu_page_entries       = 0;
	uint64_t cpu_page_entries_total = 0;
	uint64_t gpu_page_entries_total = 0;
};
[[nodiscard]] DebugStats GetDebugStats();

struct Lifecycle {
	static constexpr const char* name       = "Memory";
	static constexpr auto        initialize = Libs::LibKernel::Memory::Initialize;
	static constexpr auto        shutdown   = Libs::LibKernel::Memory::Shutdown;
};

using callback_func_t = void (*)(uintptr_t addr, size_t size);

constexpr uint32_t KERNEL_MAXIMUM_NAME_LENGTH = 32;
constexpr uint64_t kExtendedMemoryBase       = 0x080000000000ull;
constexpr uint64_t kExtendedMemorySize       = 512ull * 1024 * 1024 * 1024;
constexpr int      AMM_ERROR_OUT_OF_PA_PAGES = static_cast<int>(0x8191200a);
constexpr int      AMM_ERROR_REGION_NOT_FULLY_MAPPED = static_cast<int>(0x81912011);

struct VirtualQueryInfo {
	uintptr_t start;
	uintptr_t end;
	uint64_t  offset;
	int32_t   protection;
	int32_t   memory_type;
	uint32_t  is_flexible  : 1;
	uint32_t  is_direct    : 1;
	uint32_t  is_stack     : 1;
	uint32_t  is_pooled    : 1;
	uint32_t  is_committed : 1;
	uint32_t  is_gpu_prt   : 1;
	uint32_t  amm_usage    : 1;
	uint32_t  reserved     : 1;
	char      name[KERNEL_MAXIMUM_NAME_LENGTH];
	uint8_t   gpu_mask_id;
	uint8_t   reserved2;
};

static_assert(sizeof(VirtualQueryInfo) == 72, "VirtualQueryInfo struct size is incorrect");

struct KernelBatchMapEntry {
	void*         start;
	uint64_t      offset;
	uint64_t      length;
	unsigned char protection;
	unsigned char type;
	int16_t       reserved;
	int32_t       operation;
};

static_assert(sizeof(KernelBatchMapEntry) == 32, "KernelBatchMapEntry struct size is incorrect");

struct KernelMemoryPoolBatchEntry {
	uint32_t op;
	uint32_t flags;
	union {
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} commit;
		struct {
			void*    addr;
			uint64_t len;
		} decommit;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
		} protect;
		struct {
			void*    addr;
			uint64_t len;
			uint8_t  prot;
			uint8_t  type;
		} type_protect;
		struct {
			void*    dst;
			void*    src;
			uint64_t len;
		} move;
		uintptr_t padding[3];
	};
};

static_assert(sizeof(KernelMemoryPoolBatchEntry) == 32,
              "KernelMemoryPoolBatchEntry struct size is incorrect");

struct KernelMemoryPoolBlockStats {
	int32_t available_flushed_blocks;
	int32_t available_cached_blocks;
	int32_t allocated_flushed_blocks;
	int32_t allocated_cached_blocks;
};

static_assert(sizeof(KernelMemoryPoolBlockStats) == 16,
              "KernelMemoryPoolBlockStats struct size is incorrect");

void                   RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func);
int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t size, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic = false);
bool IsAmmMemoryRange(uint64_t vaddr, size_t size);
int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt = false);
int MapPrtMemory(uint64_t vaddr, size_t size);
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot);
int UnmapAmmMemory(uint64_t vaddr, size_t size);
bool                   TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size);
bool                   TryReadBacking(uint64_t vaddr, void* data, uint64_t size);
// TryReadBacking for large reads of memory that may never have been written: does not commit it.
bool                   TryReadBackingUncommitted(uint64_t vaddr, void* data, uint64_t size);
// Host address of the backing alias for a guest range that one contiguous run of direct memory
// holds (no gaps, no private mappings), 0 otherwise. The alias stays mapped for the whole run.
uint64_t               ContiguousBackingAlias(uint64_t vaddr, uint64_t size);
// KYTY_VK_GUEST_BACKING=1 (Linux): direct memory lives in Vulkan allocations exported as fds,
// one per chunk of the backing (see vulkanGuestBacking.h). The chunk that holds all of the
// backing alias range [alias, alias + size), for importing it into the renderer's device.
struct VulkanBackingChunk {
	uint32_t index             = 0;
	uint64_t offset            = 0; // of `alias` in the chunk
	uint64_t size              = 0; // of the whole chunk
	uint32_t handle_type       = 0; // VkExternalMemoryHandleTypeFlagBits
	uint32_t memory_type_index = 0; // in the exporting device
	uint8_t  device_uuid[16]   = {};
};
[[nodiscard]] bool     VulkanBackingActive();
bool                   FindVulkanBackingChunk(uint64_t alias, uint64_t size, VulkanBackingChunk* out);
// A new descriptor of a chunk (the caller owns it), -1 when it is not a Vulkan chunk.
[[nodiscard]] int      DupVulkanBackingChunk(uint32_t index);
// Changes whenever guest pages are bound to or unbound from the backing.
uint64_t               BackingGeneration();
// Whether pages of [vaddr, vaddr + size) were bound or unbound after `generation` (true when
// that is too long ago to tell).
bool                   BackingChangedSince(uint64_t generation, uint64_t vaddr, uint64_t size);
// Direct backing publications and guest protection changes, for runtime materialization stamps.
void                   EnableBackingContentTracking();
[[nodiscard]] uint64_t BackingContentGeneration();
bool                   BackingContentChangedSince(uint64_t generation, uint64_t vaddr, uint64_t size);
// The host address of the range in the backing alias when one contiguous run of backing holds
// all of it, else nullptr. The GPU resource tracker never protects the alias, so reads through it
// never fault: they see what the CPU (and every publication of GPU data) stored last, not GPU
// writes that were not read back yet. Raw command-buffer decoding (KYTY_RAW_CMDBUF) uses it.
[[nodiscard]] const void* TryGetBackingView(uint64_t vaddr, uint64_t size);
// The backing as the emulator maps it (its writes to guest memory go through this alias), and
// where a guest page lives in it (UINT64_MAX: nowhere). For frame capture's write tracking.
[[nodiscard]] uint64_t BackingAliasBase();
[[nodiscard]] uint64_t BackingAliasSize();
[[nodiscard]] uint64_t BackingOffset(uint64_t vaddr);
bool                   TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size);
// Whether the GPU wrote bytes of the range that guest memory does not hold yet (the condition
// under which TryReadBufferBacking reads back). Off the GPU thread: true.
bool                   HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
// The GPU thread reads through the backing on GPU-dirty pages when no image write-back is pending.
// A buffer readback is needed only for GPU-written bytes in the requested range.
void                   ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size);
// GPU thread: whether a GPU copy of the guest dword at vaddr takes its newest bytes from the
// buffer cache (SRT GPU forwarding).
bool                   CanCopyGpuWord(uint64_t vaddr);
// GPU thread: whether a readback of these GPU-dirty bytes would flush and wait for the open
// command buffer.
bool                   WouldFlushRead(uint64_t vaddr, uint64_t size);
bool                   TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size);
bool                   CopySparseMemory(uint64_t vaddr, void* data, uint64_t size);
// Stops at the first hole, or with span_holes at the end of the last committed range.
[[nodiscard]] uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes = false);
// 0 when nothing is committed there.
[[nodiscard]] uint64_t TryClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes = false);
void                   WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept;
void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
// Part of the range is guest memory that is reserved or mapped without CPU or GPU write access,
// so a host store into it faults and nothing recovers the fault. Memory the guest map does not
// describe is not known to fail, nor is a program image that SetProgramMemoryProtection left
// host-writable whatever its guest protection.
[[nodiscard]] bool     IsKnownUnwritable(uint64_t vaddr, uint64_t size);
// The guest has the whole range committed with CPU or GPU write access. A host store into it
// faults only on pages the GPU resource tracker protects, which HandleGpuFault recovers.
[[nodiscard]] bool     IsGuestWritable(uint64_t vaddr, uint64_t size);
// For a fault in a guest range briefly unmapped while the emulator replaced its mapping (MAP_FIXED
// over a mapping, or a Windows file view split by a partial unmap): waits until it is mapped again
// and returns the range's id. 0 for any other fault.
[[nodiscard]] uint64_t WaitForTransientUnmap(uint64_t fault_vaddr) noexcept;
// Whether such a fault can be retried (false once the same page keeps faulting).
[[nodiscard]] bool RetryTransientUnmapFault(uint64_t fault_vaddr, uint64_t window) noexcept;
void                   InstallGpuResources(Graphics::RenderContext* renderer) noexcept;
[[nodiscard]] bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept;

// Frame capture (graphics/frameCapture.cpp): the committed guest ranges and allocated physical
// blocks, and their re-creation at the same addresses in a replay.
struct CaptureRange {
	enum Type : uint32_t { Direct, Flexible, Pooled, Stack, Code, Runtime };
	uint64_t start;
	uint64_t size;
	uint64_t offset;
	int32_t  protection;
	int32_t  memory_type;
	uint32_t type;
	uint32_t reserved;
};
struct CapturePhysical {
	uint64_t start;
	uint64_t size;
	int32_t  memory_type;
	uint32_t kind;
};
[[nodiscard]] std::vector<CaptureRange>    CaptureRanges();
// Changes whenever the guest range map changes (map, unmap, protection, type); read it before
// CaptureRanges(): an unchanged value later means the list is still the same.
[[nodiscard]] uint64_t                     CaptureRangesGeneration();
[[nodiscard]] std::vector<CapturePhysical> CapturePhysicalBlocks();
[[nodiscard]] bool                         ReplayAllocatePhysical(const CapturePhysical& block);
[[nodiscard]] bool                         ReplayMapRange(const CaptureRange& range);

int KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                                               const char* name);
int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags);
int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name);
int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len);
int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len);
size_t KYTY_SYSV_ABI KernelGetDirectMemorySize();
int KYTY_SYSV_ABI    KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                     size_t alignment, int64_t* phys_addr_out,
                                                     size_t* size_out);
int KYTY_SYSV_ABI    KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                             int* gpu_available);
int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len);
int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment);
int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name);
int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len);
int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len);
int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled();
int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot);
int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size);
int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size);
int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end);
int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment);
int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size);
int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot);
int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot);
int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size);
int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size);
int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out);
int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out);
int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags);
int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size);

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name);
// Loaded modules' segments use flexible memory without taking its backing.
void ChargeFlexibleMemory(uint64_t size);
void ReleaseFlexibleMemory(uint64_t size);
void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size,
                               Common::VirtualMemory::Mode mode, const char* name,
                               bool fixed = false);
uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size,
                                  Common::VirtualMemory::Mode mode, const char* name);
bool     ProtectGuestMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode,
                            Common::VirtualMemory::Mode* old_mode = nullptr);
// Transient PageManager watch state; does not change the guest mapping's semantic protection.
bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode);
bool FreeGuestMemory(uint64_t vaddr, uint64_t size);

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void     TestSetGpuRangeCallback(void (*callback)(bool mapped, uint64_t addr, size_t size));
// Called for a map the GPU thread is not waited for (the range was free or reserved); the range
// callback then sees its unmap and map.
void     TestSetGpuFreshMapCallback(void (*callback)(uint64_t addr, size_t size));
void     TestBeforeNextBackingMap(callback_func_t callback);
void     TestSetBackingReadCallback(callback_func_t callback);
bool     TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size);
bool     TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size);
bool     TestGuestBackingOutsideAddressSpace();
uint64_t TestGuestBackingSize();
// Vulkan chunks of the backing (0 without KYTY_VK_GUEST_BACKING), and the fd behind a guest page.
uint32_t TestVulkanBackingChunks();
uint64_t TestFlexibleBackingHighWater();
uint64_t TestGuestFreeRangeVisits();
uint64_t TestDirectMappingCount();
uint64_t TestFlexibleMappingCount();
uint64_t TestBackingBytesZeroed();
bool     TestGuestFreeRangeBounds();
#endif

} // namespace Libs::LibKernel::Memory

#endif /* EMULATOR_INCLUDE_EMULATOR_KERNEL_MEMORY_H_ */
