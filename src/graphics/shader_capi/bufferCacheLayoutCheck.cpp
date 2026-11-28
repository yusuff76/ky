// Built into the emulator: the translator library's copy of the buffer cache constants
// (bufferCacheLayout.h) must equal the renderer's, which the emitted SPIR-V depends on.
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader_capi/bufferCacheLayout.h"
#include "kernel/memory.h"

#include <type_traits>

namespace Libs::Graphics {

using L = BufferCacheLayout;
static_assert(L::LOWER_ADDRESS_SIZE == LOWER_ADDRESS_SIZE);
static_assert(L::EXTENDED_MEMORY_BASE == LibKernel::Memory::kExtendedMemoryBase);
static_assert(L::EXTENDED_MEMORY_SIZE == LibKernel::Memory::kExtendedMemorySize);
static_assert(L::CACHING_PAGEBITS == BufferCache::CACHING_PAGEBITS);
static_assert(L::CACHING_PAGESIZE == BufferCache::CACHING_PAGESIZE);
static_assert(L::CACHING_NUMPAGES == BufferCache::CACHING_NUMPAGES);
static_assert(L::BDA_PAGETABLE_SIZE == BufferCache::BDA_PAGETABLE_SIZE);
static_assert(L::FAULT_BITMAP_BYTES == BufferCache::FAULT_BITMAP_BYTES);
static_assert(L::IMAGE_ATOMIC_LOCK_DWORD == BufferCache::IMAGE_ATOMIC_LOCK_DWORD);
static_assert(L::WRITE_BITMAP_OFFSET == BufferCache::WRITE_BITMAP_OFFSET);
static_assert(L::WRITE_BITMAP_BYTES == BufferCache::WRITE_BITMAP_BYTES);
static_assert(L::FAULT_BUFFER_BYTES == BufferCache::FAULT_BUFFER_BYTES);
// The emitter passes these through ConstantU32/ConstantU64 with the same types.
static_assert(std::is_same_v<decltype(L::CACHING_PAGEBITS), decltype(BufferCache::CACHING_PAGEBITS)>);
static_assert(std::is_same_v<decltype(L::CACHING_NUMPAGES), decltype(BufferCache::CACHING_NUMPAGES)>);
static_assert(std::is_same_v<decltype(L::CACHING_PAGESIZE), decltype(BufferCache::CACHING_PAGESIZE)>);
static_assert(std::is_same_v<decltype(L::WRITE_BITMAP_OFFSET), decltype(BufferCache::WRITE_BITMAP_OFFSET)>);
static_assert(std::is_same_v<decltype(L::IMAGE_ATOMIC_LOCK_DWORD),
                             decltype(BufferCache::IMAGE_ATOMIC_LOCK_DWORD)>);

} // namespace Libs::Graphics
