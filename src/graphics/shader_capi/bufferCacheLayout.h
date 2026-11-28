#ifndef EMULATOR_SRC_GRAPHICS_SHADER_CAPI_BUFFERCACHELAYOUT_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_CAPI_BUFFERCACHELAYOUT_H_

// The buffer cache constants the SPIR-V emitter bakes into modules (BDA page table size, fault and
// write bitmap layout, image atomic lock words), without the renderer and kernel headers that
// bufferCache.h needs. The translator library (kyty_shader) compiles the emitter against these
// through shim/graphics/host_gpu/renderer/cache/bufferCache.h; bufferCacheLayoutCheck.cpp, built
// into the emulator, asserts that every value equals the renderer's BufferCache constant, so the
// two never drift apart. Change a value here only together with bufferCache.h/regionDefinitions.h/
// kernel/memory.h: the values reach the emitted SPIR-V.

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>

namespace Libs::Graphics {

struct BufferCacheLayout {
	// regionDefinitions.h LOWER_ADDRESS_SIZE, kernel/memory.h kExtendedMemoryBase/Size.
	static constexpr uint64_t LOWER_ADDRESS_SIZE    = uint64_t {1} << 40u;
	static constexpr uint64_t EXTENDED_MEMORY_BASE  = 0x080000000000ull;
	static constexpr uint64_t EXTENDED_MEMORY_SIZE  = 512ull * 1024 * 1024 * 1024;

	static constexpr uint32_t CACHING_PAGEBITS = 14;
	static constexpr uint64_t CACHING_PAGESIZE = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES =
	    (LOWER_ADDRESS_SIZE + EXTENDED_MEMORY_SIZE) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE = CACHING_NUMPAGES * sizeof(uint64_t);
	static constexpr uint64_t FAULT_BITMAP_BYTES =
	    (CACHING_NUMPAGES + ShaderRecompiler::IR::HeapRowBits) / 8;
	static constexpr uint64_t IMAGE_ATOMIC_LOCK_DWORD = FAULT_BITMAP_BYTES / 4;
	static constexpr uint64_t WRITE_BITMAP_OFFSET =
	    (FAULT_BITMAP_BYTES + ShaderRecompiler::IR::ImageAtomicLockWords * 4 + 255) &
	    ~uint64_t {255};
	static constexpr uint64_t WRITE_BITMAP_BYTES  = ((CACHING_NUMPAGES + 127) / 128) * 16;
	static constexpr uint64_t FAULT_BUFFER_BYTES  = WRITE_BITMAP_OFFSET + WRITE_BITMAP_BYTES;
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_SHADER_CAPI_BUFFERCACHELAYOUT_H_ */
