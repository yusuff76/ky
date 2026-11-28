# kyty_shader: the shader translator as a library with a C ABI (for PSVI and offline tools).
# Included (not add_subdirectory) from the top-level CMakeLists.txt after the emulator's source list
# and inc_headers exist, so source file properties set there (clang-cl flags) still apply.
#
# kyty_shader_objects (OBJECT): the translator sources: recompiler, resource plan, SRT walker, SPIR-V
#   emission, plan serialization, plus the few helpers they call (gpu_format, rect-list parameters,
#   pixel parameters, vertex metadata, the walker's lookahead/read log). The emulator and its
#   full-emulator tests link these objects instead of compiling the files themselves, so there is one
#   compilation of the translator per build and the cut is proven by every emulator link.
# kyty_shader (STATIC): kyty_shader_objects + the C ABI (kyty_shader.h). Consumers also link its
#   PUBLIC dependencies (common, fmt, xxhash, zstd); see NOTES.md / kyty_shader.h.
# kyty_shader_shared (SHARED, Linux/macOS): the same as one self-contained shared object exporting
#   only kyty_shader_* (everything else, the C++ runtime aside, linked in and hidden).
# kyty_shader_capi_test: test of the C ABI against an existing shader store (links kyty_shader only).

set(KYTY_SHADER_CAPI_DIR "${KYTY_SOURCE_DIR}/graphics/shader_capi")

file(GLOB kyty_shader_core_src CONFIGURE_DEPENDS
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/cfg/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/translate/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/spirv/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/*.cpp"
)
list(APPEND kyty_shader_core_src
	"${KYTY_SOURCE_DIR}/graphics/shader/rectListShader.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderVertexMetadata.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/guestReadLog.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/lookahead.cpp"
)
# graphics/shader/shader.cpp (guest shader mapping from registers: renderer, kernel) stays in the
# emulator.
list(REMOVE_ITEM kyty_emulator_src ${kyty_shader_core_src})
# The library's copy of the buffer cache constants is checked against the renderer's here.
list(APPEND kyty_emulator_src "${KYTY_SHADER_CAPI_DIR}/bufferCacheLayoutCheck.cpp")

add_library(kyty_shader_objects OBJECT ${kyty_shader_core_src})
# The shim directory first: the emitter's #include of the renderer's bufferCache.h resolves to the
# constants-only shim (shim/graphics/host_gpu/renderer/cache/bufferCache.h).
target_include_directories(kyty_shader_objects BEFORE PRIVATE "${KYTY_SHADER_CAPI_DIR}/shim")
target_include_directories(kyty_shader_objects PRIVATE ${inc_headers})
target_link_libraries(kyty_shader_objects PUBLIC common fmt::fmt xbyak::xbyak xxhash libzstd_static)

# The C ABI over those objects. Static: consumers link kyty_shader plus its PUBLIC dependencies
# (common, fmt, xxhash, zstd, and what common needs); the shared library below bundles everything.
set(kyty_shader_capi_src
	"${KYTY_SHADER_CAPI_DIR}/kyty_shader.h"
	"${KYTY_SHADER_CAPI_DIR}/kyty_shader.cpp"
)
if(KYTY_CLANG_CL)
	# The same per-file flags the emulator's sources get (top-level CMakeLists.txt).
	set_source_files_properties(${kyty_shader_capi_src}
		"${KYTY_SHADER_CAPI_DIR}/tests/kyty_shader_capi_test.cpp"
		"${KYTY_SHADER_CAPI_DIR}/tests/kyty_shader_capi_walk.cpp"
		"${KYTY_SHADER_CAPI_DIR}/bufferCacheLayoutCheck.cpp"
		PROPERTIES COMPILE_FLAGS "-Wno-pragma-pack -Wno-deprecated-declarations -D_TIMESPEC_DEFINED")
endif()
add_library(kyty_shader STATIC EXCLUDE_FROM_ALL ${kyty_shader_capi_src} $<TARGET_OBJECTS:kyty_shader_objects>)
target_include_directories(kyty_shader PRIVATE ${inc_headers} PUBLIC "$<BUILD_INTERFACE:${KYTY_SHADER_CAPI_DIR}>")
target_link_libraries(kyty_shader PUBLIC common fmt::fmt xxhash libzstd_static PRIVATE xbyak::xbyak kyty_git_version)

# One static archive with kyty_shader and its whole link closure (common and the third-party archives
# it pulls in), for consumers outside CMake (a Rust -sys crate): link libkyty_shader_bundle.a plus
# the C++ runtime (libstdc++ or libc++), libm, libdl and pthreads. Objects are PIE (the toolchain
# default), which suits executables; for a shared object use kyty_shader_shared.
set(kyty_shader_bundle_libs kyty_shader common Tracy::TracyClient cpuinfo spdlog::spdlog
	ZArchive::zarchive fmt::fmt xxhash libzstd_static)
set(kyty_shader_bundle_files)
foreach(lib IN LISTS kyty_shader_bundle_libs)
	list(APPEND kyty_shader_bundle_files "$<TARGET_FILE:${lib}>")
endforeach()
set(kyty_shader_bundle "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}kyty_shader_bundle${CMAKE_STATIC_LIBRARY_SUFFIX}")
add_custom_command(
	OUTPUT "${kyty_shader_bundle}"
	COMMAND ${CMAKE_COMMAND} "-DAR=${CMAKE_AR}" "-DOUTPUT=${kyty_shader_bundle}"
		"-DINPUTS=${kyty_shader_bundle_files}" "-DMSVC_LIB=${KYTY_CLANG_CL}"
		-P "${KYTY_SHADER_CAPI_DIR}/bundle_archives.cmake"
	DEPENDS ${kyty_shader_bundle_libs} "${KYTY_SHADER_CAPI_DIR}/bundle_archives.cmake"
	COMMENT "Bundle kyty_shader and its dependencies into one archive"
	VERBATIM
)
add_custom_target(kyty_shader_bundle DEPENDS "${kyty_shader_bundle}")

# Self-contained shared object exporting only kyty_shader_* (version script); everything else,
# the C++ runtime aside, is linked in and hidden. Needs position-independent objects for the whole
# closure (the emulator's static dependencies use local-exec TLS), so it exists only in a build
# directory configured with -DCMAKE_POSITION_INDEPENDENT_CODE=ON (Linux).
if(LINUX AND CMAKE_POSITION_INDEPENDENT_CODE)
	add_library(kyty_shader_shared SHARED EXCLUDE_FROM_ALL ${kyty_shader_capi_src} $<TARGET_OBJECTS:kyty_shader_objects>)
	set_target_properties(kyty_shader_shared PROPERTIES OUTPUT_NAME kyty_shader)
	target_compile_definitions(kyty_shader_shared PRIVATE KYTY_SHADER_SHARED_BUILD)
	target_include_directories(kyty_shader_shared PRIVATE ${inc_headers} PUBLIC "$<BUILD_INTERFACE:${KYTY_SHADER_CAPI_DIR}>")
	target_link_libraries(kyty_shader_shared PRIVATE common fmt::fmt xxhash libzstd_static xbyak::xbyak kyty_git_version)
	target_link_options(kyty_shader_shared PRIVATE
		"-Wl,--version-script=${KYTY_SHADER_CAPI_DIR}/kyty_shader.map" "-Wl,--no-undefined")
	set_target_properties(kyty_shader_shared PROPERTIES LINK_DEPENDS "${KYTY_SHADER_CAPI_DIR}/kyty_shader.map")
endif()

add_executable(kyty_shader_capi_test EXCLUDE_FROM_ALL
	"${KYTY_SHADER_CAPI_DIR}/tests/kyty_shader_capi_test.cpp"
	"${KYTY_SHADER_CAPI_DIR}/tests/kyty_shader_capi_walk.cpp"
)
# The walk test builds its synthetic plans with the translator's IR headers (and the tests' helper);
# it links kyty_shader only (xbyak is header-only).
target_include_directories(kyty_shader_capi_test PRIVATE ${inc_headers} "${KYTY_TESTS_DIR}")
target_link_libraries(kyty_shader_capi_test PRIVATE kyty_shader xbyak::xbyak)
if(BUILD_TESTING)
	add_test(NAME kyty_shader_capi_walk COMMAND $<TARGET_FILE:kyty_shader_capi_test> walk)
	add_test(NAME kyty_shader_capi_errors COMMAND $<TARGET_FILE:kyty_shader_capi_test> errors)
endif()
