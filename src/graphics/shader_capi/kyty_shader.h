/*
 * kyty_shader.h: C ABI of KytyPS5's shader translator (library kyty_shader / kyty_shader_shared).
 *
 * SPDX-License-Identifier: GPL-2.0-only (the translator it wraps is GPL-2.0).
 *
 * What it covers: translation of guest (AMD RDNA2-class, PS5) shader code to an IR program and a
 * resource plan; plan (de)serialization; the per-draw SRT/descriptor walk ("materialization");
 * SPIR-V emission for one resource specialization; the module id and program key formulas of the
 * emulator's pipeline cache; a read-only reader of the emulator's shader store (.shaders) and
 * recipes (.recipes) files.
 *
 * Conventions
 *  - Every function returns kyty_shader_status (KYTY_SHADER_OK = 0) unless stated otherwise.
 *    Functions that can fail take an optional kyty_shader_error* (may be NULL) that receives a
 *    code and a NUL-terminated message.
 *  - No C++ exception crosses this boundary (the library is built with -fno-exceptions; an
 *    allocation failure aborts the process). Translator fatal errors (its EXIT/ASSERT paths) are
 *    caught per call with a thread-local setjmp/longjmp (Common::g_dbg_recover, as the emulator's
 *    off-thread translations do) and reported as KYTY_SHADER_ERROR_TRANSLATOR_FATAL with the
 *    translator's message (the translator also prints its "--- Error ---" report to stdout). The
 *    process never exits from inside this library. A caught fatal error
 *    LEAKS whatever the translation held (no destructors run between the failure and the call
 *    boundary); after very many such failures, restart the process.
 *  - Handles are opaque. Each *_release accepts NULL. A handle may be released from any thread,
 *    but not while another thread uses it.
 *  - Structs passed in carry `struct_size` (set it to sizeof); the library rejects smaller sizes
 *    with KYTY_SHADER_ERROR_ABI. All integers are fixed width; booleans are uint8_t 0/1.
 *  - Byte "blobs" (specialization, plan, compiled info) use the emulator's own serialization
 *    (graphics/shader/recompiler/ir/Serialize.h), i.e. exactly the bytes the shader store holds.
 *
 * Thread safety (summary; each function says more)
 *  - kyty_shader_translate, kyty_shader_emit, plan (de)serialization, key helpers, store/recipes
 *    readers: safe to call concurrently from any number of threads on DIFFERENT or the SAME
 *    handles (programs, plans, stores and recipes are immutable after creation; a program's
 *    single cached translation is handed out under a lock).
 *  - kyty_shader_walk: safe concurrently on the SAME plan from several threads as long as each
 *    thread passes its own kyty_shader_walk_scratch. A scratch is single-threaded.
 *  - Process-global state that remains (documented where it matters): the walker guard table and
 *    its callbacks (kyty_shader_set_walker_guard), the walker value-capture switch (forced on by
 *    the library at first use), the ballot-guard default (kyty_shader_init), the translator's
 *    environment switches (KYTY_* variables read once by the translator: see
 *    kyty_shader_codegen_switches), the branch-word registry of compiled walkers (grows, never
 *    freed), the optional fault handler (kyty_shader_install_walker_fault_handler).
 */
#ifndef KYTY_SHADER_H_
#define KYTY_SHADER_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(KYTY_SHADER_SHARED_BUILD)
#define KYTY_SHADER_API __declspec(dllexport)
#elif defined(_WIN32) && defined(KYTY_SHADER_SHARED)
#define KYTY_SHADER_API __declspec(dllimport)
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define KYTY_SHADER_API __attribute__((visibility("default")))
#else
#define KYTY_SHADER_API
#endif

/* ABI version: major changes break the ABI (struct layouts, semantics); minor adds functions. */
#define KYTY_SHADER_ABI_MAJOR 1
#define KYTY_SHADER_ABI_MINOR 3
#define KYTY_SHADER_ABI_VERSION ((KYTY_SHADER_ABI_MAJOR << 16) | KYTY_SHADER_ABI_MINOR)

/* ------------------------------------------------------------------------------------------- */
/* Status and errors                                                                           */

typedef enum kyty_shader_status {
	KYTY_SHADER_OK                       = 0,
	KYTY_SHADER_ERROR_INVALID_ARGUMENT   = 1, /* NULL pointer, bad stage, size mismatch, ... */
	KYTY_SHADER_ERROR_ABI                = 2, /* struct_size too small / unknown ABI */
	KYTY_SHADER_ERROR_TRANSLATOR_FATAL   = 3, /* translator EXIT/ASSERT caught; see message */
	KYTY_SHADER_ERROR_WALK_FAILED        = 4, /* materialization failed (unknown read, ...) */
	KYTY_SHADER_ERROR_DECODE             = 5, /* malformed blob / record / file */
	KYTY_SHADER_ERROR_IO                 = 6, /* file open/map failed */
	KYTY_SHADER_ERROR_NOT_FOUND          = 7, /* no such record / id */
	KYTY_SHADER_ERROR_UNSUPPORTED        = 8, /* feature not available in this build/platform */
	KYTY_SHADER_ERROR_INPUT_LAYOUT       = 9  /* input-info blob size != this build's struct */
} kyty_shader_status;

#define KYTY_SHADER_ERROR_MESSAGE_SIZE 512
typedef struct kyty_shader_error {
	int32_t code; /* kyty_shader_status */
	/* For translator fatal errors: the translator's source file:line in the message. */
	char    message[KYTY_SHADER_ERROR_MESSAGE_SIZE];
} kyty_shader_error;

/* ------------------------------------------------------------------------------------------- */
/* Version, capabilities, process setup                                                        */

/* Capability bits of kyty_shader_version_info.capabilities. */
#define KYTY_SHADER_CAP_TRANSLATE      (1ull << 0)
#define KYTY_SHADER_CAP_EMIT           (1ull << 1)
#define KYTY_SHADER_CAP_WALK           (1ull << 2) /* x86-64 JIT walker available */
#define KYTY_SHADER_CAP_STORE_READER   (1ull << 3)
#define KYTY_SHADER_CAP_RECIPES_READER (1ull << 4)
#define KYTY_SHADER_CAP_FAULT_HANDLER  (1ull << 5) /* kyty_shader_install_walker_fault_handler */

typedef struct kyty_shader_version_info {
	uint32_t    struct_size;
	uint32_t    abi_version;          /* KYTY_SHADER_ABI_VERSION of the library */
	uint64_t    capabilities;         /* KYTY_SHADER_CAP_* */
	uint64_t    store_format_version; /* the emulator's StoreFormatVersion */
	/* Sizes of the stage input-info structs this build translates with (recipes' input blobs). */
	uint32_t    vertex_input_info_size;
	uint32_t    pixel_input_info_size;
	uint32_t    compute_input_info_size;
	uint32_t    reserved0;
	const char* build_label;          /* static string, e.g. git describe of the source tree */
} kyty_shader_version_info;

/* Thread-safe, no setup needed. Returns KYTY_SHADER_ABI_VERSION of the library. */
KYTY_SHADER_API uint32_t kyty_shader_abi_version(void);
/* Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_get_version(kyty_shader_version_info* out);

typedef struct kyty_shader_init_options {
	uint32_t struct_size;
	/* Ballot guards (Spirv::SetBallotGuardsDefault): the emulator turns them on for NVIDIA's
	 * proprietary driver; KYTY_BALLOT_GUARDS=0/1 overrides. Changes most modules' SPIR-V and the
	 * store key (not part of the host profile). 0 = off (RADV default). */
	uint8_t  ballot_guards_default;
	/* 1: silence the translator's log output (Log::Write: phase traces, "shader resource
	 * specialization failed", ...). Process-global and one-way (it initializes the emulator's
	 * Config/Log singletons with defaults, whose log direction is silent). 0: the log goes to
	 * stdout. Errors still reach kyty_shader_error. */
	uint8_t  quiet_log;
	uint8_t  reserved[2];
} kyty_shader_init_options;

/* Optional. Process-global; call once before the first translation (later calls only change
 * what later translations see; never call it concurrently with translations). Every other entry
 * point performs the implicit part of the setup itself (turning on walker value capture, needed
 * for per-thread walk scratch), so calling this is only needed for the ballot-guard default and
 * quiet_log.
 * options may be NULL (defaults). */
KYTY_SHADER_API kyty_shader_status kyty_shader_init(const kyty_shader_init_options* options);

/* ------------------------------------------------------------------------------------------- */
/* Host profile (Spirv::Profile)                                                               */

typedef enum kyty_shader_float_min_max {
	KYTY_SHADER_FLOAT_MIN_MAX_CASCADE          = 0,
	KYTY_SHADER_FLOAT_MIN_MAX_OTHER_NAN_SELECT = 1,
	KYTY_SHADER_FLOAT_MIN_MAX_EXACT            = 2
} kyty_shader_float_min_max;

/* Host device capabilities and options that change the emitted SPIR-V, passed by value.
 * kyty_shader_default_profile() gives the translator's DefaultProfile; the store header holds the
 * profile its modules were made with (kyty_shader_store_info.profile). */
typedef struct kyty_shader_host_profile {
	uint32_t struct_size;
	uint8_t  maintenance8;              /* dynamic texel offsets on image samples */
	uint8_t  float_min_max;             /* kyty_shader_float_min_max */
	uint8_t  robust_buffer_access;
	uint8_t  r8_srgb_views;
	uint8_t  r8g8_srgb_views;
	uint8_t  relaxed_float;
	uint8_t  ray_query;
	uint8_t  compute_derivative_quads;
	uint8_t  compute_derivative_linear;
	uint8_t  lds_lane_sync;
	uint8_t  reserved[2];
	uint32_t device_clock_period_ps;    /* 0 without shaderDeviceClock */
	uint32_t image_heap_capacity;       /* length of the resident image heap array (2^18) */
} kyty_shader_host_profile;

/* Thread-safe. */
KYTY_SHADER_API kyty_shader_host_profile kyty_shader_default_profile(void);

/* ------------------------------------------------------------------------------------------- */
/* Stages, blobs                                                                               */

typedef enum kyty_shader_stage { /* = Libs::Graphics::ShaderType */
	KYTY_SHADER_STAGE_UNKNOWN                 = 0,
	KYTY_SHADER_STAGE_VERTEX                  = 1, /* VS/ES/merged; input info: vertex */
	KYTY_SHADER_STAGE_PIXEL                   = 2, /* input info: pixel */
	KYTY_SHADER_STAGE_COMPUTE                 = 3, /* input info: compute */
	KYTY_SHADER_STAGE_MESH                    = 4, /* guest GS/primitive shader; input info: vertex */
	KYTY_SHADER_STAGE_LOCAL                   = 5, /* input info: vertex */
	KYTY_SHADER_STAGE_TESSELLATION_CONTROL    = 6, /* input info: vertex */
	KYTY_SHADER_STAGE_TESSELLATION_EVALUATION = 7  /* input info: vertex */
} kyty_shader_stage;

/* Owned bytes. Thread-safe to read. */
typedef struct kyty_shader_blob kyty_shader_blob;
KYTY_SHADER_API const uint8_t* kyty_shader_blob_data(const kyty_shader_blob* blob, size_t* size);
KYTY_SHADER_API void           kyty_shader_blob_release(kyty_shader_blob* blob);

/* ------------------------------------------------------------------------------------------- */
/* Keys and ids (as the emulator's PipelineCache computes them)                                */

/* PipelineCache::ProgramKey: one guest shader under one register-derived static state. The
 * static_state words are BuildStageStaticKey(input info) of the emulator; they are stored in
 * recipes and store records. (BuildStageStaticKey itself is not part of this library yet: it lives
 * in graphics/shader/shader.cpp, which needs the renderer; see NOTES.md.) */
typedef struct kyty_shader_program_key {
	uint32_t        stage;           /* kyty_shader_stage */
	uint32_t        user_data_count;
	uint64_t        hash;            /* guest shader hash */
	const uint32_t* static_state;
	uint32_t        static_state_count;
	uint32_t        reserved;
} kyty_shader_program_key;

/* The store's encoding of a program key (IoKey bytes); XXH3_64 of these is the "program" digest
 * the emulator's restamp uses. Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_program_key_serialize(const kyty_shader_program_key* key,
                                                                     kyty_shader_blob** out);
KYTY_SHADER_API uint64_t kyty_shader_program_key_digest(const kyty_shader_program_key* key);

/* Module id = XXH3 over {stage, hash, user_data_count, static_state, push_data_start_dword,
 * specialization, function code} (PipelineCache::CompileModule). specialization: a serialized
 * ResourceSpecialization (kyty_shader_walk_output.specialization, recipes, store records); an
 * empty blob (size 0) stands for the empty specialization (no buffers, images, samplers).
 * function_code: NULL/0 for programs without GPU-selected calls (all stored modules).
 * Thread-safe. Returns KYTY_SHADER_ERROR_DECODE for a malformed specialization. */
KYTY_SHADER_API kyty_shader_status kyty_shader_module_id(const kyty_shader_program_key* key,
                                                         uint32_t push_data_start_dword,
                                                         const uint8_t* specialization,
                                                         size_t specialization_size,
                                                         const uint32_t* function_code,
                                                         size_t function_code_dwords,
                                                         uint64_t* out_id, kyty_shader_error* error);

/* The translator's environment code-generation switches as the store key sees them
 * (ShaderStore::CodegenSwitches) and the store file variant suffix ("" or e.g. "-sw20"): the
 * store of a process is <dir>/_PipelineCache/<title><variant>.shaders. The switches are read from
 * the environment (KYTY_F16_STORE_CLAMP, KYTY_PS_QUAD_DPP, ...), some only once per process.
 * Thread-safe. variant_out receives at most variant_capacity bytes including the NUL. */
KYTY_SHADER_API uint64_t kyty_shader_codegen_switches(void);
KYTY_SHADER_API kyty_shader_status kyty_shader_store_variant(char* variant_out, size_t variant_capacity);
/* The store header's keyed stamp for a translator stamp (stamp.sh / KYTY_SHADER_CACHE_STAMP):
 * stamp ^ switch key ^ format version term. Thread-safe. */
KYTY_SHADER_API uint64_t kyty_shader_keyed_stamp(uint64_t stamp);

/* ------------------------------------------------------------------------------------------- */
/* Translation                                                                                 */

typedef struct kyty_shader_program kyty_shader_program; /* translated program + resource plan */
typedef struct kyty_shader_plan    kyty_shader_plan;    /* resource plan (walker) */

typedef struct kyty_shader_translate_input {
	uint32_t        struct_size;
	uint32_t        stage;            /* kyty_shader_stage */
	/* Guest code (dwords) as the emulator gives it: from the shader's start to its end. Copied. */
	const uint32_t* code;
	uint32_t        code_dwords;
	uint32_t        back_code_dwords; /* second half of a merged stage, else 0 */
	const uint32_t* back_code;
	/* The stage's register-derived input info: the raw bytes of this build's
	 * ShaderVertexInputInfo / ShaderPixelInputInfo / ShaderComputeInputInfo (vertex for every
	 * stage but pixel and compute) with the `stage` runtime member zeroed, exactly the recipes'
	 * Variant `input` field. Size must equal kyty_shader_version_info.*_input_info_size. Copied. */
	const void*     input_info;
	uint32_t        input_info_size;
	/* User data SGPR values (only their count changes the translation today). Copied. */
	uint32_t        user_data_count;
	const uint32_t* user_data;
	uint32_t        user_data_base;   /* first user SGPR */
	uint32_t        wave_size;        /* 32 or 64 */
	uint64_t        shader_hash;
	/* Program key static state (BuildStageStaticKey words). Only used for module ids
	 * (kyty_shader_module_get_info().module_id); may be NULL/0 (ids then use an empty state).
	 * The key's user_data_count is user_data_count above. Copied. */
	const uint32_t* static_state;
	uint32_t        static_state_count;
	uint32_t        reserved;
} kyty_shader_translate_input;

/* Translates guest code (TranslateProgram + ExtractResourcePlan), like the emulator's recipe
 * replay. The program keeps a copy of its inputs, the profile and the plan.
 * Memory: reads only the given buffers (no guest memory). GPU-selected call targets
 * (ShaderSource links) are NOT resolved: a program with such calls translates as the emulator's
 * TranslateProgram(code) does (the emulator links them at draw time and never stores such modules).
 * Thread-safe (any number of concurrent translations). */
KYTY_SHADER_API kyty_shader_status kyty_shader_translate(const kyty_shader_translate_input* input,
                                                         kyty_shader_host_profile profile,
                                                         kyty_shader_program** out,
                                                         kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_program_release(kyty_shader_program* program);

/* A new plan handle for the program's resource plan (shares it; release both independently).
 * Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_program_get_plan(const kyty_shader_program* program,
                                                                kyty_shader_plan** out);

/* ABI 1.1: the ShaderComputeInputInfo a dispatch's program is translated with, from its fields
 * (what the emulator's PrepareProgram(ComputeShaderInfo) and the dispatch fill in). Writes this
 * build's struct bytes (stage member zeroed) to out; out_size must equal
 * kyty_shader_version_info.compute_input_info_size. */
typedef struct kyty_shader_compute_input_fields {
	uint32_t struct_size;
	uint32_t threads_num[3];
	uint32_t lds_size_dwords;
	uint32_t scratch_size_dwords;
	uint32_t host_subgroup_size;
	uint32_t wave_size;
	uint32_t workgroup_counts[3];
	uint32_t reserved0;
	uint64_t indirect_args_address;
	int32_t  thread_ids_num;
	int32_t  workgroup_register;
	uint8_t  async_compute;
	uint8_t  float_mode;
	uint8_t  group_id[3];
	uint8_t  dispatch_thread_dimensions;
	uint8_t  lds_storage;
	uint8_t  tg_size_en;
} kyty_shader_compute_input_fields;
KYTY_SHADER_API kyty_shader_status kyty_shader_compute_input_info(const kyty_shader_compute_input_fields* fields,
                                                                  void* out, uint32_t out_size);


/* ------------------------------------------------------------------------------------------- */
/* Resource plan                                                                               */

typedef struct kyty_shader_plan_info {
	uint32_t struct_size;
	uint32_t stage;             /* kyty_shader_stage */
	uint64_t shader_hash;
	uint32_t user_data_base;
	uint32_t user_data_count;
	uint32_t walker_user_data;  /* user-data dwords the walker reads (walk needs >= this many) */
	uint32_t srt_read_count;    /* flattened SRT words per walk */
	uint32_t buffer_count;
	uint32_t image_count;
	uint32_t sampler_count;
	uint32_t descriptor_source_count;
	uint8_t  has_walker;        /* x86 walker compiled */
	uint8_t  srt_plan_complete;
	uint8_t  resource_tracking_complete;
	uint8_t  uses_image_heap;
	uint8_t  uses_heap_rows;
	uint8_t  reserved[3];
} kyty_shader_plan_info;

KYTY_SHADER_API kyty_shader_status kyty_shader_plan_get_info(const kyty_shader_plan* plan,
                                                             kyty_shader_plan_info* out);
/* SaveResourcePlan bytes (the store's plan field). Thread-safe (reads only immutable parts). */
KYTY_SHADER_API kyty_shader_status kyty_shader_plan_serialize(const kyty_shader_plan* plan,
                                                              kyty_shader_blob** out,
                                                              kyty_shader_error* error);
/* LoadResourcePlan: rebuilds the walker (x86 JIT). Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_plan_deserialize(const uint8_t* bytes, size_t size,
                                                                kyty_shader_plan** out,
                                                                kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_plan_release(kyty_shader_plan* plan);

/* ------------------------------------------------------------------------------------------- */
/* Walk (materialization)                                                                      */

/* A descriptor value (V# = 4 dwords, T# = 8, S# = 4). Layout = IR::DescriptorValue. */
typedef struct kyty_shader_descriptor {
	uint32_t dwords[8];
	uint32_t dword_count;
} kyty_shader_descriptor;

/* Reads count dwords of guest memory at address into values; returns 1 on success, 0 if the
 * address cannot be read. Called on the walking thread, synchronously. */
typedef int (*kyty_shader_read_fn)(void* user, uint64_t address, uint32_t* values, uint32_t count);

/* IR::ImageHeapRequest: image descriptors at base + first + k * step (k < count) within size
 * bytes, selected by a GPU-computed byte offset. `root_image` indexes the plan's images. */
typedef struct kyty_shader_image_heap_request {
	uint64_t base, size, step, first, count;
	uint32_t root_image;
	/* ABI 1.1 (0 before): the root as the host's heap views key it (IR::ImageHeapResource of the
	 * request's root): bits 0-7 image dimension (Decoder::ImageDimension), bit 8
	 * unfiltered_access_only, bit 9 depth_compare, bit 10 r128, bit 31 set when valid. Pass it to
	 * kyty_shader_image_heap_kind. */
	uint32_t root_key;
} kyty_shader_image_heap_request;
#define KYTY_SHADER_HEAP_ROOT_VALID (1u << 31)

/* ABI 1.1: IR::ImageHeapKind, the translator's classification of one heap table entry for a root
 * (root_key from kyty_shader_image_heap_request): 0 = the entry reads as null (rejected, other
 * dimension, needs conversion; *value is then zeroed like the host's heap does), else
 * 1 + 2 * numeric class + cube. value->dword_count should be 8 (a T# as the heap reads it, the
 * upper 4 dwords zero for r128 roots). Pure function of its inputs; any thread. Returns 0 for an
 * invalid root_key. */
KYTY_SHADER_API uint32_t kyty_shader_image_heap_kind(uint32_t root_key, kyty_shader_descriptor* value);

/* ABI 1.1: what a vertex module depends on of a raw buffer format (the program key's per-attribute
 * format word, the emulator's kVertexFetchFormats): component count | component type << 3, the
 * type being Format::ComponentType for Uint and Sint and Float otherwise; 0 for formats outside
 * 0..127 or unknown ones. Pure; any thread. */
KYTY_SHADER_API uint32_t kyty_shader_vertex_fetch_format(uint32_t raw_format);
/* IR::ImageHeapView. kinds must stay valid until the walk call returns. */
typedef struct kyty_shader_image_heap_view {
	uint64_t                      slots;      /* device address of one slot word per heap dword */
	uint32_t                      slot_count;
	uint32_t                      kind_count;
	const kyty_shader_descriptor* kinds;      /* one representative descriptor per kind */
} kyty_shader_image_heap_view;
/* Returns 1 when the host keeps the table resident and filled view, else 0. */
typedef int (*kyty_shader_image_heap_fn)(void* user, const kyty_shader_image_heap_request* request,
                                         kyty_shader_image_heap_view* view);
/* IR::HeapRowSource::Acquire: rows the GPU reported for a root selecting among count rows.
 * *rows must stay valid until the walk call returns. Returns 1 when the root can report. */
typedef int (*kyty_shader_heap_rows_fn)(void* user, uint64_t shader, uint32_t source, uint64_t count,
                                        uint32_t* first, const uint32_t** rows, uint32_t* row_count);
typedef void (*kyty_shader_heap_row_reject_fn)(void* user, uint64_t shader, uint32_t source,
                                               uint32_t row, const kyty_shader_descriptor* value,
                                               const char* reason, size_t reason_size);

/* kyty_shader_walk_input.flags */
/* Serve the materializer's table reads (see below) by dereferencing the address as a host
 * pointer instead of calling read_memory. */
#define KYTY_SHADER_WALK_DIRECT_TABLE_READS        (1u << 0)
/* Record every specialization read range (snapshot.specialization_reads) even when the plan does
 * not need them (MaterializeResources capture_specialization_reads). */
#define KYTY_SHADER_WALK_CAPTURE_SPECIALIZATION_READS (1u << 1)
/* Walk as a speculative (lookahead) thread: walker faults complete from the backing, failures are
 * not logged (IR::SetSrtSpeculativeThread, for the duration of the call). */
#define KYTY_SHADER_WALK_SPECULATIVE                (1u << 2)
/* ABI 1.2: leave walker_loads empty (walker_load_count still counts them): saves copying every
 * load's (address, value) per walk when the caller does not use them. */
#define KYTY_SHADER_WALK_SKIP_LOADS                 (1u << 3)

typedef struct kyty_shader_walk_input {
	uint32_t        struct_size;
	uint32_t        flags;               /* KYTY_SHADER_WALK_* */
	const uint32_t* user_data;           /* the stage's user SGPRs (>= plan walker_user_data) */
	uint32_t        user_data_count;
	uint32_t        reserved0;
	uint64_t        shader_base;         /* guest address of the shader code (SrtRuntime) */
	void*           memory_user;
	kyty_shader_read_fn read_memory;     /* table reads; NULL: such reads fail */
	const uint32_t* workgroup_counts;    /* 3 dwords or NULL */
	uint64_t        indirect_args_address; /* 0 if none */
	void*           image_heap_user;
	kyty_shader_image_heap_fn image_heap; /* NULL: heap roots are not kept resident */
	void*           heap_rows_user;
	kyty_shader_heap_rows_fn heap_rows;  /* NULL: no heap-row reports */
	kyty_shader_heap_row_reject_fn heap_row_reject;
} kyty_shader_walk_input;

typedef struct kyty_shader_indirect_table {
	uint32_t                      root_resource;
	uint32_t                      header_word;
	const kyty_shader_descriptor* entries;
	uint32_t                      entry_count;
	uint32_t                      class_index_count;
	const uint32_t*               class_index;
} kyty_shader_indirect_table;

typedef struct kyty_shader_uniform_fill {
	uint32_t kind;          /* 0 none, 1 buffer, 2 image */
	uint32_t resource;
	uint32_t group_stride[3];
	uint32_t words;
	uint32_t value;
	uint32_t bounded_elements;
} kyty_shader_uniform_fill;

typedef struct kyty_shader_gpu_forward {
	uint32_t word;          /* flattened-SRT word left to the GPU */
	uint32_t reserved;
	uint64_t address;       /* its guest address */
} kyty_shader_gpu_forward;

/* Everything a walk produced (IR::ResourceSnapshot + ResourceSpecialization). All pointers are
 * owned by the scratch and valid until the next walk with the same scratch or its release. */
typedef struct kyty_shader_walk_output {
	const kyty_shader_descriptor*     buffers;   /* per plan buffer: its V# */
	const kyty_shader_descriptor*     images;    /* per plan image: its T# */
	const kyty_shader_descriptor*     samplers;  /* per plan sampler: its S# */
	uint32_t                          buffer_count, image_count, sampler_count;
	uint32_t                          flattened_srt_count;
	const uint32_t*                   flattened_srt; /* words the SPIR-V reads from FlattenedSrt */
	const kyty_shader_indirect_table* indirect_tables;
	uint32_t                          indirect_table_count;
	uint32_t                          specialization_read_count;
	const uint64_t*                   specialization_reads; /* (address, bytes) pairs */
	const kyty_shader_gpu_forward*    gpu_forward;
	uint32_t                          gpu_forward_count;
	uint32_t                          branch_union;  /* both sides of an unknown branch bound */
	kyty_shader_uniform_fill          uniform_fill;
	/* The serialized ResourceSpecialization: selects the module (emit, module id). */
	const uint8_t*                    specialization;
	size_t                            specialization_size;
	uint64_t                          specialization_hash; /* XXH3_64 of those bytes */
	/* Every guest load the x86 walker made this walk: (address, value) pairs (the "record reads"
	 * set of a trace converter). */
	const uint64_t*                   walker_loads; /* 2 * walker_load_count uint64 (value in low 32) */
	uint32_t                          walker_load_count;
	uint32_t                          reserved;
} kyty_shader_walk_output;

typedef struct kyty_shader_walk_scratch kyty_shader_walk_scratch;
/* Per-thread walk state (IR::WalkScratch). Use one per walking thread; it may serve any number of
 * plans (it re-prepares itself when the plan changes). */
KYTY_SHADER_API kyty_shader_status kyty_shader_walk_scratch_create(kyty_shader_walk_scratch** out);
KYTY_SHADER_API void kyty_shader_walk_scratch_release(kyty_shader_walk_scratch* scratch);

/* Walks the plan for one draw/dispatch (IR::MaterializeResources under a ScopedWalkScratch).
 *
 * GUEST MEMORY ASSUMPTIONS (read carefully):
 *  1. The x86 walker (the SRT pointer chase starting at user_data, plus descriptor and branch
 *     condition loads) DEREFERENCES GUEST VIRTUAL ADDRESSES AS HOST POINTERS: guest memory must be
 *     mapped at the guest VAs in this process. A load from an unmapped/protected page faults
 *     (SIGSEGV / access violation) unless (a) the global walker guard serves it
 *     (kyty_shader_set_walker_guard: the walker asks the guard table before each load and calls
 *     the guard's load callback instead), or (b) a fault handler completes it
 *     (kyty_shader_install_walker_fault_handler, or the host's own using
 *     kyty_shader_walker_fault_load_length). Addresses are 48-bit masked and dword aligned by the
 *     walker; null pointers are skipped by it.
 *  2. The materializer's table reads (indirect/GPU-indexed descriptor tables, selector arrays,
 *     indirect dispatch args at indirect_args_address) go through read_memory, or are direct host
 *     dereferences with KYTY_SHADER_WALK_DIRECT_TABLE_READS.
 *  3. image_heap / heap_rows callbacks run synchronously during the walk.
 * The walk writes no guest memory.
 *
 * Thread safety: concurrent walks of the same plan are safe with distinct scratches; a scratch is
 * used by one thread at a time. The walker guard / fault handler are process-global.
 * Errors: KYTY_SHADER_ERROR_WALK_FAILED when the plan cannot be materialized for these inputs (the
 * emulator then skips the draw or translates again); out is left unchanged in that case. */
KYTY_SHADER_API kyty_shader_status kyty_shader_walk(const kyty_shader_plan* plan,
                                                    const kyty_shader_walk_input* input,
                                                    kyty_shader_walk_scratch* scratch,
                                                    kyty_shader_walk_output* out,
                                                    kyty_shader_error* error);

/* ABI 1.1: programs with GPU-selected call targets (S_SWAPPC to addresses the SRT walk yields),
 * which the emulator translates per callee set at draw time and never stores
 * (ShaderRecompiler::PrepareShaderSource / RefreshShaderSource). A call program keeps the
 * source and one plan per callee set (link). */
typedef struct kyty_shader_call_program kyty_shader_call_program;
/* Prepares the source. KYTY_SHADER_ERROR_UNSUPPORTED when the code has no call or an
 * unsupported one. Reads only the given buffers. */
KYTY_SHADER_API kyty_shader_status kyty_shader_call_program_create(const kyty_shader_translate_input* input,
                                                                   kyty_shader_host_profile profile,
                                                                   kyty_shader_call_program** out,
                                                                   kyty_shader_error* error);
/* Resolves the call targets for this draw's inputs (walk input: user data, shader base,
 * read_memory for the callee code; the x86 walker reads the SRT like kyty_shader_walk) and
 * returns the plan of that callee set (translated on first use, shared afterwards: release
 * *plan_out), the link id and the linked function code (valid until the next link call), which
 * kyty_shader_module_id takes. Not thread-safe per call program. */
KYTY_SHADER_API kyty_shader_status kyty_shader_call_program_link(kyty_shader_call_program* program,
                                                                 const kyty_shader_walk_input* input,
                                                                 kyty_shader_plan** plan_out,
                                                                 uint64_t* link_id,
                                                                 const uint32_t** function_code,
                                                                 uint32_t* function_code_dwords,
                                                                 kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_call_program_release(kyty_shader_call_program* program);

/* Process-global walker guard (IR::SetSrtWalkerGuard + mode). counts: one uint16 per 4 KiB page
 * slot (slot = (address >> 12) & (slot_count - 1)), slot_count must be 1 << 20; nonzero = the
 * page may be inaccessible: the walker then calls load(address, &value) and uses the value when it
 * returns 1 (else it does the plain load). counts must stay valid while enabled. enabled = 0 turns
 * the guard off (counts/load may then be NULL). Not thread-safe against running walks. */
typedef int (*kyty_shader_guard_load_fn)(uint64_t address, uint32_t* value);
KYTY_SHADER_API kyty_shader_status kyty_shader_set_walker_guard(const uint16_t* counts,
                                                                uint64_t slot_count,
                                                                kyty_shader_guard_load_fn load,
                                                                uint8_t enabled);

/* For a host fault handler: the length of the faulting walker load instruction at rip when it
 * belongs to the walker running on THIS thread, else 0. The load is `mov eax, [r10]`: complete it
 * by setting rax to the value at r10 (or 0) and advancing rip by the length. Async-signal-safe. */
KYTY_SHADER_API uint32_t kyty_shader_walker_fault_load_length(uint64_t rip);

/* Installs (once, process-wide) a fault handler that completes faulting walker loads with the
 * reader of the walk running on the faulting thread (kyty_shader_walk_input.read_memory, value 0
 * when it fails or is NULL) and chains to the previous handler for every other fault.
 * Linux/macOS: sigaction(SIGSEGV[, SIGBUS]); Windows: vectored exception handler.
 * Returns KYTY_SHADER_ERROR_UNSUPPORTED where not available. Not thread-safe (call at startup). */
KYTY_SHADER_API kyty_shader_status kyty_shader_install_walker_fault_handler(void);

/* ------------------------------------------------------------------------------------------- */
/* Emission                                                                                    */

typedef struct kyty_shader_module kyty_shader_module; /* SPIR-V + compiled info (immutable) */

/* IR::PushData::Window: push-constant dwords [begin, end) no earlier stage has taken (graphics:
 * begin = 5 for mesh draws, end = 31 with an object id; compute: {0, 32}). */
typedef struct kyty_shader_push_window {
	uint32_t begin;
	uint32_t end;
} kyty_shader_push_window;

/* Emits SPIR-V for one specialization (CompileProgram: ApplyResourceSpecialization, layout,
 * SPIR-V emission). specialization: serialized ResourceSpecialization (walk output, recipe,
 * store record); size 0 = the empty specialization. The first emit of a program uses the translation made by kyty_shader_translate;
 * every later one (or one with a profile other than the program's) translates the program's
 * inputs again first (IR programs are consumed by emission), which costs a translation.
 * Memory: no guest memory. Thread-safe, also concurrently on the same program. */
KYTY_SHADER_API kyty_shader_status kyty_shader_emit(kyty_shader_program* program,
                                                    const uint8_t* specialization,
                                                    size_t specialization_size,
                                                    kyty_shader_push_window window,
                                                    kyty_shader_host_profile profile,
                                                    kyty_shader_module** out,
                                                    kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_module_release(kyty_shader_module* module);

/* Thread-safe accessors; pointers live as long as the module. */
KYTY_SHADER_API const uint32_t* kyty_shader_module_spirv(const kyty_shader_module* module,
                                                         size_t* word_count);

/* CompiledShaderInfo (and module facts), flattened. Resource lists via the functions below; the
 * full CompiledShaderInfo (stage inputs/outputs, ...) as the store's bytes via
 * kyty_shader_module_info_blob. */
#define KYTY_SHADER_BINDING_KIND_COUNT 58 /* IR::DescriptorBindingKind::Count */
#define KYTY_SHADER_NO_START 0xffffffffu

/* kyty_shader_module_info.info_flags: ShaderInfo booleans in declaration order. */
#define KYTY_SHADER_INFO_HAS_BITWISE_XOR              (1ull << 0)
#define KYTY_SHADER_INFO_USES_DMA                     (1ull << 1)
#define KYTY_SHADER_INFO_USES_HEAP_ROWS               (1ull << 2)
#define KYTY_SHADER_INFO_USES_SWIZZLE                 (1ull << 3)
#define KYTY_SHADER_INFO_USES_LDS                     (1ull << 4)
#define KYTY_SHADER_INFO_USES_GDS                     (1ull << 5)
#define KYTY_SHADER_INFO_USES_FLATTENED_SRT           (1ull << 6)
#define KYTY_SHADER_INFO_USES_IMAGE_HEAP              (1ull << 7)
#define KYTY_SHADER_INFO_USES_DEVICE_ADDRESS          (1ull << 8)
#define KYTY_SHADER_INFO_USES_DISPATCH_THREADS        (1ull << 9)
#define KYTY_SHADER_INFO_BVH                          (1ull << 10)
#define KYTY_SHADER_INFO_BVH8                         (1ull << 11)
#define KYTY_SHADER_INFO_BVH_STACK                    (1ull << 12)
#define KYTY_SHADER_INFO_RAY_QUERY                    (1ull << 13)
#define KYTY_SHADER_INFO_SUBGROUP_BALLOT              (1ull << 14)
#define KYTY_SHADER_INFO_SUBGROUP_VOTE                (1ull << 15)
#define KYTY_SHADER_INFO_SUBGROUP_BARRIER             (1ull << 16)
#define KYTY_SHADER_INFO_SUBGROUP_SHUFFLE             (1ull << 17)
#define KYTY_SHADER_INFO_SUBGROUP_ARITHMETIC          (1ull << 18)
#define KYTY_SHADER_INFO_SUBGROUP_LOCAL_INVOCATION_ID (1ull << 19)
#define KYTY_SHADER_INFO_HELPER_INVOCATION            (1ull << 20)
#define KYTY_SHADER_INFO_COMPUTE_DERIVATIVES          (1ull << 21)
#define KYTY_SHADER_INFO_IMAGE_GATHER_EXTENDED        (1ull << 22)
#define KYTY_SHADER_INFO_FUNCTION_LDS                 (1ull << 23)
#define KYTY_SHADER_INFO_FUNCTION_SCRATCH             (1ull << 24)
#define KYTY_SHADER_INFO_PIXEL_VALID_MASK             (1ull << 25)
#define KYTY_SHADER_INFO_BUFFER_INT64_ATOMICS         (1ull << 26)
#define KYTY_SHADER_INFO_BUFFER_U8                    (1ull << 27)
#define KYTY_SHADER_INFO_BUFFER_U16                   (1ull << 28)
#define KYTY_SHADER_INFO_SHARED_INT64_ATOMICS         (1ull << 29)
#define KYTY_SHADER_INFO_COHERENT_BUFFERS             (1ull << 30)
#define KYTY_SHADER_INFO_FLOAT64                      (1ull << 31)
#define KYTY_SHADER_INFO_READS_QUEUE_ID               (1ull << 32)

typedef struct kyty_shader_module_info {
	uint32_t struct_size;
	uint32_t stage;                 /* kyty_shader_stage */
	uint64_t shader_hash;
	uint64_t module_id;             /* PipelineCache module id (see kyty_shader_module_id) */
	uint32_t wave_size;
	uint32_t user_data_base;
	uint32_t param_export_mask;
	uint8_t  has_address_writes;
	uint8_t  mesh_task;             /* indirect mesh draw: needs the task shader */
	uint8_t  reserved0[2];
	uint64_t info_flags;            /* KYTY_SHADER_INFO_* */
	int32_t  vertex_offset_sgpr;    /* -1: none */
	int32_t  instance_offset_sgpr;  /* -1: none */
	uint8_t  vertex_fetch_components[32];
	/* Bindings: descriptor counts per DescriptorBindingKind (fixed layout: binding of kind k in
	 * stage group g = k + 58 * g; group 0 = compute/vertex/mesh/local, 1 = pixel, 2 = TCS,
	 * 3 = TES; set 1 binding 0 = image heap array). */
	uint32_t descriptor_counts[KYTY_SHADER_BINDING_KIND_COUNT];
	uint64_t descriptor_mask;
	uint32_t push_data_start_dword; /* KYTY_SHADER_NO_START: no push data */
	uint32_t dispatch_thread_dword;
	uint32_t ray_query_dword;
	uint32_t memory_offset_dword;
	uint32_t memory_size_dword;     /* Bindings::MemorySizeDword() */
	uint32_t buffer_stride_dword;   /* Bindings::BufferStrideDword() */
	uint32_t shader_data_dwords;    /* Bindings::ShaderDataDwords() */
	/* Counts of the lists below. */
	uint32_t buffer_count, image_count, sampler_count, sampled_pair_count;
	uint32_t address_base_count, user_address_base_count, ray_query_tlas_count;
	uint32_t user_data_register_count;
	uint32_t input_count, output_count;
	uint32_t rect_parameter_count;
	uint32_t reserved1;
} kyty_shader_module_info;

/* BufferResource flags */
#define KYTY_SHADER_BUFFER_READ      (1u << 0)
#define KYTY_SHADER_BUFFER_WRITTEN   (1u << 1)
#define KYTY_SHADER_BUFFER_ATOMIC    (1u << 2)
#define KYTY_SHADER_BUFFER_FORMATTED (1u << 3)
#define KYTY_SHADER_BUFFER_SCALAR    (1u << 4)
#define KYTY_SHADER_BUFFER_LIVE      (1u << 5)
#define KYTY_SHADER_BUFFER_RAW       (1u << 6)
#define KYTY_SHADER_BUFFER_HEAP_ROWS (1u << 7)
typedef struct kyty_shader_buffer_resource {
	uint32_t source, descriptor_index, first_use_pc, max_byte_extent;
	uint32_t packed_stride;           /* bit 31: runtime stride (read from shader data) */
	uint32_t descriptor_format;       /* Prospero::BufferFormat */
	uint32_t descriptor_swizzle;
	uint32_t flags;                   /* KYTY_SHADER_BUFFER_* */
	uint32_t indirect_root;           /* 0xffffffff: none */
	uint32_t indirect_mapping_offset;
	uint32_t indirect_search_iterations;
	uint32_t indirect_resource_count;
	const uint32_t* indirect_resources;
} kyty_shader_buffer_resource;

/* ImageResource flags */
#define KYTY_SHADER_IMAGE_READ                   (1u << 0)
#define KYTY_SHADER_IMAGE_WRITTEN                (1u << 1)
#define KYTY_SHADER_IMAGE_ATOMIC                 (1u << 2)
#define KYTY_SHADER_IMAGE_ATOMIC64               (1u << 3)
#define KYTY_SHADER_IMAGE_UNFILTERED_ACCESS_ONLY (1u << 4)
#define KYTY_SHADER_IMAGE_SAMPLE_ACCESS_ONLY     (1u << 5)
#define KYTY_SHADER_IMAGE_DEPTH_COMPARE          (1u << 6)
#define KYTY_SHADER_IMAGE_SKIP_DEGAMMA           (1u << 7)
#define KYTY_SHADER_IMAGE_CUBE                   (1u << 8)
#define KYTY_SHADER_IMAGE_R128                   (1u << 9)
#define KYTY_SHADER_IMAGE_HEAP                   (1u << 10)
#define KYTY_SHADER_IMAGE_CLAMP_HALF_FLOAT       (1u << 11)
typedef struct kyty_shader_image_resource {
	uint32_t source, descriptor_index, first_use_pc;
	uint32_t resource_class;          /* IR::ImageResourceClass (0 none, 1 sampled, 2 storage) */
	uint32_t numeric_class;           /* Prospero::TextureNumericClass */
	uint32_t dimension;               /* Decoder::ImageDimension */
	uint32_t mip_mode;                /* IR::ImageMipMode (0 none, 1 dynamic) */
	uint32_t mip_count;
	uint32_t conversion_format;       /* Prospero::BufferFormat */
	uint32_t shader_swizzle;
	uint32_t srgb_decode;             /* Prospero::BufferFormat */
	uint32_t flags;                   /* KYTY_SHADER_IMAGE_* */
	uint32_t binding_kind;            /* DescriptorBindingForImage, 0xffffffff: none */
	uint32_t indirect_root;
	uint32_t indirect_mapping_offset;
	uint32_t indirect_search_iterations;
	uint32_t indirect_resource_count;
	uint32_t reserved;
	const uint32_t* indirect_resources;
} kyty_shader_image_resource;

#define KYTY_SHADER_SAMPLER_FORCE_POINT_FILTERING (1u << 0)
#define KYTY_SHADER_SAMPLER_DEPTH_COMPARE         (1u << 1)
#define KYTY_SHADER_SAMPLER_INTEGER_BORDER        (1u << 2)
#define KYTY_SHADER_SAMPLER_GATHER_LOD            (1u << 3)
typedef struct kyty_shader_sampler_resource {
	uint32_t source, first_use_pc, snapshot_index;
	uint32_t flags;                   /* KYTY_SHADER_SAMPLER_* */
	uint32_t indirect_root;
	uint32_t indirect_mapping_offset;
	uint32_t indirect_search_iterations;
	uint32_t indirect_resource_count;
	const uint32_t* indirect_resources;
} kyty_shader_sampler_resource;

typedef struct kyty_shader_sampled_pair {
	uint32_t image, sampler, first_use_pc;
} kyty_shader_sampled_pair;

typedef struct kyty_shader_rect_parameter {
	uint32_t input_location, output_location;
	uint8_t  flat;
	uint8_t  reserved[3];
} kyty_shader_rect_parameter;

/* All return a pointer to the module's array and set *count (NULL/0 when empty). Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_module_get_info(const kyty_shader_module* module,
                                                               kyty_shader_module_info* out);
KYTY_SHADER_API const kyty_shader_buffer_resource*  kyty_shader_module_buffers(const kyty_shader_module* module, uint32_t* count);
/* ABI 1.1: the same views of a plan's resources as translated (before specialization), in the
 * walk's resource index order for the first *count resources: what each buffer/image root is
 * accessed for (KYTY_SHADER_BUFFER_READ/WRITTEN/ATOMIC, KYTY_SHADER_IMAGE_*); resources a walk
 * appends (indirect candidates, heap kinds) take their indirect_root's access. Valid while the
 * plan lives. Thread-safe. */
KYTY_SHADER_API const kyty_shader_buffer_resource* kyty_shader_plan_buffers(const kyty_shader_plan* plan, uint32_t* count);
KYTY_SHADER_API const kyty_shader_image_resource*  kyty_shader_plan_images(const kyty_shader_plan* plan, uint32_t* count);
KYTY_SHADER_API const kyty_shader_image_resource*   kyty_shader_module_images(const kyty_shader_module* module, uint32_t* count);
KYTY_SHADER_API const kyty_shader_sampler_resource* kyty_shader_module_samplers(const kyty_shader_module* module, uint32_t* count);
KYTY_SHADER_API const kyty_shader_sampled_pair*     kyty_shader_module_sampled_pairs(const kyty_shader_module* module, uint32_t* count);
/* (flattened-SRT slot or user-data dword of the low half, of the high half) pairs. */
KYTY_SHADER_API const uint32_t* kyty_shader_module_address_bases(const kyty_shader_module* module, uint32_t* pair_count);
KYTY_SHADER_API const uint32_t* kyty_shader_module_user_address_bases(const kyty_shader_module* module, uint32_t* pair_count);
KYTY_SHADER_API const uint32_t* kyty_shader_module_ray_query_tlases(const kyty_shader_module* module, uint32_t* pair_count);
KYTY_SHADER_API const uint32_t* kyty_shader_module_user_data_registers(const kyty_shader_module* module, uint32_t* count);
KYTY_SHADER_API const kyty_shader_rect_parameter* kyty_shader_module_rect_parameters(const kyty_shader_module* module, uint32_t* count);
/* ABI 1.3: the module's stage outputs (CompiledShaderInfo outputs: IR::StageOutputKind as kind,
 * 0 Position, 1 Parameter, 2 Mrt, 3 ObjectPrimitiveId, 4 Depth, 5 SampleMask, 6 PointSize,
 * 7 ClipDistance, 8 CullDistance, 9 Layer, 10 ViewportIndex). Copies up to `capacity` entries into
 * `out` (may be NULL with capacity 0) and sets *count to the total. Thread-safe. */
typedef struct kyty_shader_stage_output {
	uint32_t kind, index, location;
} kyty_shader_stage_output;
KYTY_SHADER_API kyty_shader_status kyty_shader_module_get_outputs(const kyty_shader_module* module,
                                                                  kyty_shader_stage_output* out,
                                                                  uint32_t capacity, uint32_t* count);
/* The serialized CompiledShaderInfo / ResourceSpecialization (store record bytes). */
KYTY_SHADER_API const uint8_t* kyty_shader_module_info_blob(const kyty_shader_module* module, size_t* size);
KYTY_SHADER_API const uint8_t* kyty_shader_module_specialization(const kyty_shader_module* module, size_t* size);

/* ------------------------------------------------------------------------------------------- */
/* Shader store reader (read-only)                                                             */

typedef struct kyty_shader_store kyty_shader_store;

typedef struct kyty_shader_store_info {
	uint32_t                 struct_size;
	uint32_t                 max_compute_shared_memory; /* header field */
	uint64_t                 keyed_stamp;               /* header field (kyty_shader_keyed_stamp) */
	kyty_shader_host_profile profile;                   /* header field: the modules' profile */
	uint64_t                 file_size;
	uint64_t                 valid_bytes;     /* header + complete, checksummed records */
	uint32_t                 record_count;    /* all kinds */
	uint32_t                 module_count;
	uint32_t                 pipeline_count;
	uint32_t                 layout_count;
	uint32_t                 failed_count;
	uint32_t                 reserved;
} kyty_shader_store_info;

typedef enum kyty_shader_record_type {
	KYTY_SHADER_RECORD_MODULE              = 0,
	KYTY_SHADER_RECORD_GRAPHICS_PIPELINE   = 1,
	KYTY_SHADER_RECORD_TESSELLATION_LAYOUT = 2,
	KYTY_SHADER_RECORD_FAILED_PROGRAM      = 3
} kyty_shader_record_type;

typedef struct kyty_shader_store_record {
	uint32_t                type;        /* kyty_shader_record_type */
	uint32_t                spirv_words; /* modules */
	kyty_shader_program_key key;         /* modules, failed programs; static_state owned by store */
	uint64_t                module_id;   /* modules */
	uint32_t                plan_size;   /* modules: 0 unless the program's first record */
	uint32_t                reserved;
	const uint8_t*          pipeline_key;      /* graphics pipelines: GraphicsPipelineKey bytes */
	uint32_t                pipeline_key_size; /* 548 */
	uint32_t                reserved2;
} kyty_shader_store_record;

/* Maps the file read-only and indexes it: checks the header, then decodes every record's key
 * fields (like the emulator's WarmUp; a damaged record ends the store). SPIR-V and plans are
 * decoded on demand. Thread-safe; the store handle is immutable and may be used from any number of
 * threads. The file must not be truncated while open (appends by a running emulator are fine:
 * they are not seen). */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_open(const char* path, kyty_shader_store** out,
                                                          kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_store_close(kyty_shader_store* store);
KYTY_SHADER_API kyty_shader_status kyty_shader_store_get_info(const kyty_shader_store* store,
                                                              kyty_shader_store_info* out);
/* Record by index in file order (0 .. record_count-1). Pointers live as long as the store. */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_get_record(const kyty_shader_store* store,
                                                                uint32_t index,
                                                                kyty_shader_store_record* out);
/* Index of the first module record with this id. */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_find_module(const kyty_shader_store* store,
                                                                 uint64_t module_id, uint32_t* index);
/* Index of the module record holding the plan of this program key (its first record). */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_find_program(const kyty_shader_store* store,
                                                                  const kyty_shader_program_key* key,
                                                                  uint32_t* index);
/* Decodes a module record: SPIR-V + info + specialization (+ rect parameters, mesh task). */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_load_module(const kyty_shader_store* store,
                                                                 uint32_t index,
                                                                 kyty_shader_module** out,
                                                                 kyty_shader_error* error);
/* Decodes the plan of a module record (KYTY_SHADER_ERROR_NOT_FOUND when plan_size == 0). */
KYTY_SHADER_API kyty_shader_status kyty_shader_store_load_plan(const kyty_shader_store* store,
                                                               uint32_t index,
                                                               kyty_shader_plan** out,
                                                               kyty_shader_error* error);

/* ------------------------------------------------------------------------------------------- */
/* Recipes reader (read-only)                                                                  */

typedef struct kyty_shader_recipes kyty_shader_recipes;

/* One Variant record (a translate request) joined with its program's Code record. */
typedef struct kyty_shader_recipe {
	kyty_shader_program_key key;
	uint32_t                wave_size;
	uint32_t                user_data_base;
	const uint32_t*         user_data;
	uint32_t                user_data_count;
	uint32_t                code_dwords;
	const uint32_t*         code;          /* NULL when the file has no Code record for it */
	const uint32_t*         back_code;
	uint32_t                back_code_dwords;
	kyty_shader_push_window window;
	uint32_t                specialization_size;
	const uint8_t*          specialization;
	uint64_t                module_id;     /* the id the recording translator gave it */
	const uint8_t*          input_info;    /* see kyty_shader_translate_input.input_info */
	uint32_t                input_info_size;
	uint8_t                 input_info_usable; /* size matches this build's struct */
	uint8_t                 reserved[3];
} kyty_shader_recipe;

typedef struct kyty_shader_recipes_info {
	uint32_t struct_size;
	uint32_t code_count;      /* distinct (stage, hash) code records */
	uint32_t variant_count;   /* Variant records, file order */
	uint32_t pipeline_count;  /* Pipeline records */
	uint64_t file_size;
	uint64_t valid_bytes;
} kyty_shader_recipes_info;

/* Reads the whole file (like the emulator's OpenRecipes; stops at the first damaged record). A
 * Variant's code is the LAST Code record of its (stage, hash) in the file, as in the emulator.
 * Thread-safe; immutable after open. */
KYTY_SHADER_API kyty_shader_status kyty_shader_recipes_open(const char* path, kyty_shader_recipes** out,
                                                            kyty_shader_error* error);
KYTY_SHADER_API void kyty_shader_recipes_close(kyty_shader_recipes* recipes);
KYTY_SHADER_API kyty_shader_status kyty_shader_recipes_get_info(const kyty_shader_recipes* recipes,
                                                                kyty_shader_recipes_info* out);
/* Variant by index (file order). Pointers live as long as the recipes handle. */
KYTY_SHADER_API kyty_shader_status kyty_shader_recipes_get(const kyty_shader_recipes* recipes,
                                                           uint32_t index, kyty_shader_recipe* out);
/* GraphicsPipelineKey bytes of Pipeline record index. */
KYTY_SHADER_API kyty_shader_status kyty_shader_recipes_get_pipeline(const kyty_shader_recipes* recipes,
                                                                    uint32_t index,
                                                                    const uint8_t** key,
                                                                    uint32_t* key_size);

/* Fills a translate input from a recipe (pointers alias the recipe). Thread-safe. */
KYTY_SHADER_API kyty_shader_status kyty_shader_recipe_translate_input(const kyty_shader_recipe* recipe,
                                                                      kyty_shader_translate_input* out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KYTY_SHADER_H_ */
