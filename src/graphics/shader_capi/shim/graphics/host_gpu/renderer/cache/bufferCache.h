#ifndef EMULATOR_SRC_GRAPHICS_SHADER_CAPI_SHIM_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_CAPI_SHIM_BUFFERCACHE_H_

// Include shim, on the include path (first) of the translator objects only (kyty_shader_objects,
// see kyty_shader.cmake). spirvEmitterMemory.cpp and spirvEmitterImage.cpp include the renderer's
// bufferCache.h for its constants only; this header gives them those constants (bufferCacheLayout.h)
// without the renderer, Vulkan and kernel headers, and without touching the translator sources
// (whose text is the shader cache stamp). The alias lives in ShaderRecompiler, so the shader
// translation units never declare Libs::Graphics::BufferCache themselves (no ODR overlap with the
// renderer's class in the same executable).

#include "graphics/shader_capi/bufferCacheLayout.h"

namespace Libs::Graphics::ShaderRecompiler {
using BufferCache = ::Libs::Graphics::BufferCacheLayout;
} // namespace Libs::Graphics::ShaderRecompiler

// The emitter also uses these two address-space constants, which bufferCache.h brings along from
// regionDefinitions.h and kernel/memory.h. Namespace-scope constexpr variables have internal
// linkage, so these copies do not collide with the originals elsewhere in the executable;
// bufferCacheLayoutCheck.cpp asserts that the values agree.
namespace Libs::Graphics {
constexpr uint64_t LOWER_ADDRESS_SIZE = BufferCacheLayout::LOWER_ADDRESS_SIZE;
} // namespace Libs::Graphics
namespace Libs::LibKernel::Memory {
constexpr uint64_t kExtendedMemoryBase = ::Libs::Graphics::BufferCacheLayout::EXTENDED_MEMORY_BASE;
constexpr uint64_t kExtendedMemorySize = ::Libs::Graphics::BufferCacheLayout::EXTENDED_MEMORY_SIZE;
} // namespace Libs::LibKernel::Memory

#endif /* EMULATOR_SRC_GRAPHICS_SHADER_CAPI_SHIM_BUFFERCACHE_H_ */
