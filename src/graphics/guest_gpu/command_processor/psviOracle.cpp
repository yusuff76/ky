#include "graphics/guest_gpu/command_processor/psviOracle.h"

#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/shader.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <xxhash.h>

// Format: workers/PSVIORACLE/NOTES.md section 1 (version 1). Keep header.json (WriteHeader) and the
// static_asserts below in step with it.

namespace Libs::Graphics::PsviOracle {

namespace {

constexpr uint32_t FormatVersion = 1;
constexpr uint64_t None64        = ~uint64_t {0};
constexpr uint32_t None32        = ~uint32_t {0};

constexpr uint32_t CxBase  = 0xA000;
constexpr uint32_t ShBase  = 0x2C00;
constexpr uint32_t UcBase  = 0xC000;
constexpr uint32_t CxCount = Pm4::CX_NUM;
constexpr uint32_t ShCount = Pm4::SH_NUM;
constexpr uint32_t UcCount = Pm4::UC_NUM;
static_assert(CxCount == 0x400 && ShCount == 0x300 && UcCount == 0x4000);

constexpr uint32_t QueueSlots = 64;

struct Slot {
	uint64_t code_addr;
	uint64_t program_key_hash;
	uint64_t module_id;
	uint64_t snapshot_hash;
	uint64_t specialization_hash;
	uint64_t code_hash;
	uint32_t stage_type;
	uint32_t user_data_count;
	uint32_t n_buffers;
	uint32_t n_images;
	uint32_t n_samplers;
	uint32_t n_flat_srt;
	uint32_t n_user_data;
	uint32_t slot_flags;
};
static_assert(sizeof(Slot) == 80);

struct Color {
	uint64_t guest_addr;
	uint32_t vk_format;
	uint32_t guest_format;
	uint32_t width;
	uint32_t height;
	uint32_t target_slot;
	uint32_t samples;
};
static_assert(sizeof(Color) == 32);

struct Depth {
	uint64_t z_addr;
	uint64_t stencil_addr;
	uint32_t vk_format;
	uint32_t guest_format;
	uint32_t width;
	uint32_t height;
	uint32_t samples;
	uint32_t depth_flags;
};
static_assert(sizeof(Depth) == 40);

struct OpRecord {
	uint64_t op_ordinal;
	uint32_t frame_index;
	uint32_t flip_index;
	uint32_t queue;
	uint8_t  opcode;
	uint8_t  kind;
	uint16_t sub_index;
	uint32_t status;
	uint32_t flags;
	uint64_t packet_addr;
	uint64_t range_addr;
	uint64_t submission_addr;
	uint32_t packet_dw;
	uint32_t range_offset_dw;
	uint64_t cx_hash;
	uint64_t sh_hash;
	uint64_t uc_hash;
	uint64_t written_hash;
	uint64_t raw_pgm[8];
	Slot     slots[4];
	uint64_t pipeline_key_hash;
	uint32_t color_count;
	uint32_t mrt_mask;
	Color    colors[8];
	Depth    depth;
	float    viewport[6];
	int32_t  scissor_x;
	int32_t  scissor_y;
	uint32_t scissor_w;
	uint32_t scissor_h;
	uint32_t viewport_count;
	uint32_t render_width;
	uint32_t render_height;
	uint32_t topology;
	uint32_t params[4];
	uint64_t indirect_args_addr;
	uint64_t index_addr;
	uint32_t host_ops;
	uint32_t key_variants;
	uint32_t sync_seq;
	uint32_t segment_seq;
	uint8_t  reserved[128];
};
static_assert(sizeof(OpRecord) == 0x400);
static_assert(offsetof(OpRecord, status) == 0x18);
static_assert(offsetof(OpRecord, packet_addr) == 0x20);
static_assert(offsetof(OpRecord, cx_hash) == 0x40);
static_assert(offsetof(OpRecord, raw_pgm) == 0x60);
static_assert(offsetof(OpRecord, slots) == 0xA0);
static_assert(offsetof(OpRecord, pipeline_key_hash) == 0x1E0);
static_assert(offsetof(OpRecord, colors) == 0x1F0);
static_assert(offsetof(OpRecord, depth) == 0x2F0);
static_assert(offsetof(OpRecord, viewport) == 0x318);
static_assert(offsetof(OpRecord, scissor_x) == 0x330);
static_assert(offsetof(OpRecord, viewport_count) == 0x340);
static_assert(offsetof(OpRecord, params) == 0x350);
static_assert(offsetof(OpRecord, indirect_args_addr) == 0x360);
static_assert(offsetof(OpRecord, host_ops) == 0x370);
static_assert(offsetof(OpRecord, reserved) == 0x380);

struct SegmentRecord {
	uint64_t seq;
	uint64_t next_op_ordinal;
	uint32_t frame_index;
	uint32_t flip_index;
	uint32_t queue;
	uint32_t kind;
	uint64_t addr;
	uint64_t cx_hash;
	uint64_t sh_hash;
	uint64_t uc_hash;
	uint64_t written_hash;
	uint32_t full;
	uint32_t reserved;
};
static_assert(sizeof(SegmentRecord) == 80);

struct SyncRecord {
	uint64_t seq;
	uint64_t next_op_ordinal;
	uint32_t frame_index;
	uint32_t flip_index;
	uint32_t queue;
	uint16_t kind;
	uint8_t  opcode;
	uint8_t  width;
	uint64_t packet_addr;
	uint64_t address;
	uint64_t value;
	uint64_t mask;
	uint32_t a;
	uint32_t b;
	uint32_t c;
	uint32_t d;
};
static_assert(sizeof(SyncRecord) == 80);

enum SegmentKind : uint32_t { SegRewind = 1, SegSubmissionEnd = 2, SegFlip = 3, SegCpuFlip = 4, SegSuspend = 5 };
enum SyncKind : uint16_t {
	SyncReleaseMem    = 1,
	SyncWaitRegMem    = 2,
	SyncEventWrite    = 3,
	SyncFlip          = 4,
	SyncCpuFlip       = 5,
	SyncSuspendPoint  = 6,
	SyncRewind        = 7,
	SyncWriteData     = 8,
	SyncAcquireMem    = 9,
	SyncClearState    = 10,
	SyncContextState  = 11,
	SyncResetQueue    = 12,
	SyncDma           = 13,
	SyncMemSemaphore  = 14,
	SyncSubmissionEnd = 15,
	SyncKindCount     = 16,
};

enum Flag : uint32_t {
	FlagIndirect    = 1u << 0u,
	FlagIndexed     = 1u << 1u,
	FlagMerged      = 1u << 2u,
	FlagStages      = 1u << 3u,
	FlagCpuExpanded = 1u << 4u,
	FlagTargets     = 1u << 5u,
	FlagViewport    = 1u << 6u,
	FlagGpuCount    = 1u << 7u,
	FlagKeyVariants = 1u << 8u,
};

struct Shadow {
	std::array<uint32_t, CxCount> cx {};
	std::array<uint32_t, ShCount> sh {};
	std::array<uint32_t, UcCount> uc {};
	std::array<uint8_t, CxCount + ShCount + UcCount> written {};
	uint64_t hash[4] {};
	bool     dirty[4] {true, true, true, true};
	// SET_BASE: the draw (0) and dispatch (1) indirect argument bases, for the record's addresses.
	uint64_t base[2] {};

	void Write(int space, uint32_t offset, uint32_t value) {
		switch (space) {
			case 0:
				if (offset >= CxCount) return;
				cx[offset]          = value;
				written[offset]     = 1;
				break;
			case 1:
				if (offset >= ShCount) return;
				sh[offset]                    = value;
				written[CxCount + offset]     = 1;
				break;
			default:
				if (offset >= UcCount) return;
				uc[offset]                          = value;
				written[CxCount + ShCount + offset] = 1;
				break;
		}
		dirty[space] = true;
		dirty[3]     = true;
	}
	void Hashes(uint64_t out[4]) {
		if (dirty[0]) hash[0] = XXH3_64bits(cx.data(), sizeof(cx));
		if (dirty[1]) hash[1] = XXH3_64bits(sh.data(), sizeof(sh));
		if (dirty[2]) hash[2] = XXH3_64bits(uc.data(), sizeof(uc));
		if (dirty[3]) hash[3] = XXH3_64bits(written.data(), written.size());
		for (int i = 0; i < 4; i++) {
			dirty[i] = false;
			out[i]   = hash[i];
		}
	}
	[[nodiscard]] uint64_t Pgm(uint32_t lo) const {
		if (written[CxCount + lo] == 0) return None64;
		return ((static_cast<uint64_t>(sh[lo + 1]) << 32u) | sh[lo]) << 8u;
	}
};

struct ProgramNote {
	const void* info = nullptr;
	uint32_t    stage = 0;
	uint64_t    code_addr = 0;
	uint64_t    code_hash = 0;
	uint32_t    udc = 0;
	uint64_t    key_hash = 0;
};

struct SlotBlobs {
	std::vector<uint8_t> core, spec, user, tables, misc;
};

struct Pending {
	bool            active = false;
	uint32_t        queue  = 0;
	const uint32_t* guest  = nullptr;
	const uint32_t* decode = nullptr;
	uint32_t        remaining = 0;
	const uint32_t* range  = nullptr;
	uint32_t        opcode = 0;
	bool            is_op  = false;
	OpRecord        rec {};
	bool            have_stages = false, have_pipeline = false, have_targets = false,
	     have_viewport = false;
	uint64_t        first_key = 0;
	bool            status_set = false;
	bool            label = false;
	uint64_t        label_addr = 0, label_value = 0;
	uint32_t        label_size = 0;
	bool            wait = false;
	uint64_t        wait_addr = 0, wait_ref = 0, wait_mask = 0, wait_value = 0;
	uint32_t        wait_width = 0, wait_func = 0;
	bool            wait_released = false;
	std::array<ProgramNote, 8> programs {};
	uint32_t        program_count = 0;
	std::array<SlotBlobs, 4> blobs;
};

struct State {
	std::mutex  mutex;
	bool        open = false;
	// Windowed (PSVI gold): records only while `window` is set.
	bool              gated = false;
	std::atomic<bool> window {false};
	std::string dir;
	bool        full = false;
	bool        snapshots = false;
	FILE*       ops = nullptr;
	FILE*       segments = nullptr;
	FILE*       sync = nullptr;
	FILE*       snaps = nullptr;
	std::array<std::unique_ptr<Shadow>, QueueSlots> shadows {};
	std::array<const uint32_t*, QueueSlots> submission {};
	std::array<uint64_t, QueueSlots> wait_fail_addr {};
	std::array<uint32_t, QueueSlots> wait_fails {};
	uint64_t    ops_count = 0, seg_count = 0, sync_count = 0, snap_records = 0;
	uint64_t    ops_bytes = 0, seg_bytes = 0, sync_bytes = 0, snap_bytes = 0;
	uint32_t    frame = 0, flips = 0;
	std::array<uint64_t, 0x10000> by_status {};
	std::array<uint64_t, 256> by_opcode {};
	std::array<uint64_t, SyncKindCount> by_sync {};
	uint64_t    waits_released = 0, merged = 0, cpu_expanded = 0, key_variants = 0;
	struct FrameCounts {
		uint64_t draws = 0, dispatches = 0, executed_draws = 0, executed_dispatches = 0;
	};
	std::vector<FrameCounts> frames;
	Pending     pending;
};

State& G() {
	static State* state = new State; // never destroyed: hooks may run during exit
	return *state;
}

thread_local bool t_cp = false;

uint32_t QueueIndex(uint32_t queue) {
	return queue < QueueSlots ? queue : QueueSlots - 1;
}

Shadow& ShadowOf(uint32_t queue) {
	auto& slot = G().shadows[QueueIndex(queue)];
	if (slot == nullptr) slot = std::make_unique<Shadow>();
	return *slot;
}

bool IsOpOpcode(uint32_t op) {
	switch (op) {
		case Pm4::IT_DISPATCH_DIRECT:
		case Pm4::IT_DISPATCH_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_AUTO:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_MULTI_INST: return true;
		default: return false;
	}
}

bool IsDispatch(uint32_t op) {
	return op == Pm4::IT_DISPATCH_DIRECT || op == Pm4::IT_DISPATCH_INDIRECT;
}

bool IsIndirect(uint32_t op) {
	return op == Pm4::IT_DISPATCH_INDIRECT || op == Pm4::IT_DRAW_INDIRECT ||
	       op == Pm4::IT_DRAW_INDEX_INDIRECT || op == Pm4::IT_DRAW_INDIRECT_MULTI ||
	       op == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI;
}

bool IsIndexed(uint32_t op) {
	return op == Pm4::IT_DRAW_INDEX_INDIRECT || op == Pm4::IT_DRAW_INDEX_2 ||
	       op == Pm4::IT_DRAW_INDEX_OFFSET_2 || op == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI ||
	       op == Pm4::IT_DRAW_INDEX_MULTI_INST;
}

void Put(FILE* file, const void* data, size_t size, uint64_t& bytes) {
	if (file != nullptr && size != 0) {
		std::fwrite(data, 1, size, file);
		bytes += size;
	}
}

template <typename T>
void Append(std::vector<uint8_t>& out, T value) {
	const auto at = out.size();
	out.resize(at + sizeof(T));
	std::memcpy(out.data() + at, &value, sizeof(T));
}

void AppendDescriptor(std::vector<uint8_t>& out, const ShaderRecompiler::IR::DescriptorValue& value) {
	Append<uint32_t>(out, value.dword_count);
	for (uint32_t i = 0; i < 8; i++) Append<uint32_t>(out, value.dwords[i]);
}

void FillRecordBase(OpRecord& rec) {
	std::memset(&rec, 0xff, sizeof(rec));
	rec.sub_index = 0;
	rec.flags     = 0;
	rec.status    = Unknown;
	rec.host_ops  = 0;
	rec.key_variants = 0;
	rec.color_count  = 0;
	rec.mrt_mask     = 0;
	for (auto& slot: rec.slots) slot.slot_flags = 0;
	std::memset(rec.reserved, 0, sizeof(rec.reserved));
}

// Ordinal, counters and register state at the moment of the op.
void StampRecord(OpRecord& rec, uint32_t queue, const uint32_t* guest, uint32_t packet_dw,
                 const uint32_t* range) {
	auto& g             = G();
	auto& shadow        = ShadowOf(queue);
	rec.frame_index     = g.frame;
	rec.flip_index      = g.flips;
	rec.queue           = queue;
	rec.packet_addr     = reinterpret_cast<uint64_t>(guest);
	rec.range_addr      = range != nullptr ? reinterpret_cast<uint64_t>(range) : None64;
	rec.range_offset_dw = range != nullptr ? static_cast<uint32_t>(guest - range) : None32;
	const auto* submission = g.submission[QueueIndex(queue)];
	rec.submission_addr = submission != nullptr ? reinterpret_cast<uint64_t>(submission) : None64;
	rec.packet_dw       = packet_dw;
	uint64_t hashes[4];
	shadow.Hashes(hashes);
	rec.cx_hash      = hashes[0];
	rec.sh_hash      = hashes[1];
	rec.uc_hash      = hashes[2];
	rec.written_hash = hashes[3];
	const uint32_t pgm[7] = {Pm4::SPI_SHADER_PGM_LO_PS, 0x48u, Pm4::SPI_SHADER_PGM_LO_GS,
	                         Pm4::SPI_SHADER_PGM_LO_ES, Pm4::SPI_SHADER_PGM_LO_HS,
	                         Pm4::SPI_SHADER_PGM_LO_LS, Pm4::COMPUTE_PGM_LO};
	for (int i = 0; i < 7; i++) rec.raw_pgm[i] = shadow.Pgm(pgm[i]);
	rec.raw_pgm[7]  = None64;
	rec.sync_seq    = static_cast<uint32_t>(g.sync_count);
	rec.segment_seq = static_cast<uint32_t>(g.seg_count);
}

// Parameters and addresses decoded from the packet itself.
void DecodeOpPacket(OpRecord& rec, uint32_t queue, uint32_t opcode, const uint32_t* p,
                    uint32_t header) {
	auto& shadow = ShadowOf(queue);
	rec.opcode   = static_cast<uint8_t>(opcode);
	rec.kind     = IsDispatch(opcode) ? 2 : 1;
	if (IsIndirect(opcode)) rec.flags |= FlagIndirect;
	if (IsIndexed(opcode)) rec.flags |= FlagIndexed;
	switch (opcode) {
		case Pm4::IT_DRAW_INDEX_2:
			rec.params[0]  = p[3];
			rec.params[3]  = p[4];
			rec.index_addr = p[1] | (static_cast<uint64_t>(p[2]) << 32u);
			break;
		case Pm4::IT_DRAW_INDEX_MULTI_INST:
			rec.params[0]  = p[6];
			rec.params[1]  = p[0];
			rec.params[3]  = p[7];
			rec.index_addr = p[4] | (static_cast<uint64_t>(p[5]) << 32u);
			break;
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
			rec.params[0] = p[2];
			rec.params[2] = p[1];
			rec.params[3] = p[3];
			break;
		case Pm4::IT_DRAW_INDEX_AUTO:
			rec.params[0] = p[0];
			rec.params[3] = p[1];
			break;
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
			rec.params[3]          = p[0];
			rec.indirect_args_addr = shadow.base[0] + p[0];
			break;
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			rec.params[1]          = p[7];
			rec.params[2]          = p[4];
			rec.params[3]          = p[0];
			rec.indirect_args_addr = shadow.base[0] + p[0];
			if (((p[3] >> 30u) & 1u) != 0) rec.index_addr = p[5] | (static_cast<uint64_t>(p[6]) << 32u);
			break;
		case Pm4::IT_DISPATCH_DIRECT:
			rec.params[0] = p[0];
			rec.params[1] = p[1];
			rec.params[2] = p[2];
			rec.params[3] = p[3];
			break;
		case Pm4::IT_DISPATCH_INDIRECT:
			if (header == 0xc0021600u) {
				rec.indirect_args_addr = p[0] | (static_cast<uint64_t>(p[1]) << 32u);
				rec.params[3]          = p[2];
			} else {
				rec.indirect_args_addr = shadow.base[1] + p[0];
				rec.params[3]          = p[1];
			}
			break;
		default: break;
	}
}

void CountOp(const OpRecord& rec) {
	auto& g = G();
	g.by_status[rec.status & 0xffffu]++;
	g.by_opcode[rec.opcode]++;
	if (g.frames.size() <= rec.frame_index) g.frames.resize(rec.frame_index + 1);
	auto& f = g.frames[rec.frame_index];
	if (rec.kind == 2) {
		f.dispatches++;
		if (rec.status == Executed) f.executed_dispatches++;
	} else {
		f.draws++;
		if (rec.status == Executed) f.executed_draws++;
	}
}

void WriteSnapshots(const OpRecord& rec, const Pending& pending) {
	auto& g = G();
	if (!g.snapshots || g.snaps == nullptr || (rec.flags & FlagStages) == 0) return;
	for (uint32_t slot = 0; slot < 4; slot++) {
		if ((rec.slots[slot].slot_flags & 1u) == 0) continue;
		const auto& b = pending.blobs[slot];
		std::vector<uint8_t> out;
		Append<uint32_t>(out, 0x504E534Fu);
		Append<uint32_t>(out, 0);
		Append<uint64_t>(out, rec.op_ordinal);
		Append<uint32_t>(out, slot);
		Append<uint32_t>(out, rec.slots[slot].stage_type);
		Append<uint64_t>(out, rec.slots[slot].module_id);
		Append<uint64_t>(out, rec.slots[slot].code_addr);
		const std::pair<uint32_t, const std::vector<uint8_t>*> sections[] = {
		    {1, &b.core}, {2, &b.user}, {3, &b.spec}, {4, &b.tables}, {5, &b.misc}};
		for (const auto& [tag, data]: sections) {
			Append<uint32_t>(out, tag);
			Append<uint32_t>(out, static_cast<uint32_t>(data->size()));
			out.insert(out.end(), data->begin(), data->end());
		}
		const auto bytes = static_cast<uint32_t>(out.size() - 8);
		std::memcpy(out.data() + 4, &bytes, 4);
		Put(g.snaps, out.data(), out.size(), g.snap_bytes);
		g.snap_records++;
	}
}

void CommitOp(OpRecord& rec, const Pending* pending) {
	auto& g        = G();
	rec.op_ordinal = g.ops_count++;
	if (rec.key_variants != 0) rec.flags |= FlagKeyVariants;
	Put(g.ops, &rec, sizeof(rec), g.ops_bytes);
	CountOp(rec);
	if (pending != nullptr) WriteSnapshots(rec, *pending);
}

void EmitSync(uint32_t queue, uint16_t kind, uint32_t opcode, uint8_t width, uint64_t packet,
              uint64_t address, uint64_t value, uint64_t mask, uint32_t a, uint32_t b, uint32_t c,
              uint32_t d) {
	auto&      g = G();
	SyncRecord r {};
	r.seq             = g.sync_count++;
	r.next_op_ordinal = g.ops_count;
	r.frame_index     = g.frame;
	r.flip_index      = g.flips;
	r.queue           = queue;
	r.kind            = kind;
	r.opcode          = static_cast<uint8_t>(opcode);
	r.width           = width;
	r.packet_addr     = packet;
	r.address         = address;
	r.value           = value;
	r.mask            = mask;
	r.a               = a;
	r.b               = b;
	r.c               = c;
	r.d               = d;
	Put(g.sync, &r, sizeof(r), g.sync_bytes);
	if (kind < SyncKindCount) g.by_sync[kind]++;
}

void EmitSegment(uint32_t queue, uint32_t kind, uint64_t addr) {
	auto&         g      = G();
	auto&         shadow = ShadowOf(queue);
	SegmentRecord r {};
	r.seq             = g.seg_count++;
	r.next_op_ordinal = g.ops_count;
	r.frame_index     = g.frame;
	r.flip_index      = g.flips;
	r.queue           = queue;
	r.kind            = kind;
	r.addr            = addr;
	uint64_t hashes[4];
	shadow.Hashes(hashes);
	r.cx_hash      = hashes[0];
	r.sh_hash      = hashes[1];
	r.uc_hash      = hashes[2];
	r.written_hash = hashes[3];
	r.full         = g.full ? 1u : 0u;
	Put(g.segments, &r, sizeof(r), g.seg_bytes);
	if (g.full) {
		Put(g.segments, shadow.cx.data(), sizeof(shadow.cx), g.seg_bytes);
		Put(g.segments, shadow.sh.data(), sizeof(shadow.sh), g.seg_bytes);
		Put(g.segments, shadow.uc.data(), sizeof(shadow.uc), g.seg_bytes);
		Put(g.segments, shadow.written.data(), shadow.written.size(), g.seg_bytes);
	}
}

// The CP's own decoding (pm4Handlers.cpp): SET_*_REG packets write their values to consecutive
// registers; the _INDIRECT forms read {offset, value} pairs from guest memory now.
constexpr uint32_t Normalize(uint32_t raw) {
	return raw & ~0x70000000u;
}

void ApplyRegisters(uint32_t queue, uint32_t opcode, uint32_t header, const uint32_t* p) {
	auto&      shadow = ShadowOf(queue);
	const auto len    = KYTY_PM4_LEN(header);
	const auto values = len >= 2 ? len - 2u : 0u;
	switch (opcode) {
		case Pm4::IT_SET_CONTEXT_REG: {
			const auto offset = Normalize(p[0]);
			if (offset == Pm4::CX_NOP) return;
			for (uint32_t i = 0; i < values; i++) shadow.Write(0, offset + i, p[1 + i]);
			break;
		}
		case Pm4::IT_SET_SH_REG: {
			const auto offset = p[0];
			if (offset == Pm4::SH_NOP) return;
			for (uint32_t i = 0; i < values; i++) shadow.Write(1, offset + i, p[1 + i]);
			break;
		}
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX: {
			if ((KYTY_PM4_R(header) == 1u || queue != 0) && p[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
				switch (p[1] & 0xff000000u) {
					case Pm4::USERDATA_TAG_FLIP:
					case Pm4::USERDATA_TAG_WAIT_FLIP_DONE: return;
					case Pm4::USERDATA_TAG_RESET_QUEUE:
						EmitSync(queue, SyncResetQueue, opcode, 0, None64, None64, None64, None64, p[1], 0, 0, 0);
						return;
					default: break;
				}
				if (Agc::AgcIsInternalDataPacket(header, p)) return;
			}
			auto offset = Normalize(p[0]);
			if (opcode == Pm4::IT_SET_UCONFIG_REG_INDEX) offset = p[0] & 0x0fffffffu;
			if (offset == Pm4::UC_NOP) return;
			for (uint32_t i = 0; i < values; i++) shadow.Write(2, offset + i, p[1 + i]);
			break;
		}
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT: {
			const int  space = opcode == Pm4::IT_SET_CONTEXT_REG_INDIRECT ? 0
			                   : opcode == Pm4::IT_SET_SH_REG_INDIRECT    ? 1
			                                                              : 2;
			const auto nop   = space == 0 ? Pm4::CX_NOP : space == 1 ? Pm4::SH_NOP : Pm4::UC_NOP;
			const auto* table = reinterpret_cast<const uint32_t*>(
			    (static_cast<uint64_t>(p[0]) & 0xfffffffcu) | (static_cast<uint64_t>(p[1]) << 32u));
			const auto count = p[3] & 0x3fffu;
			if (table == nullptr) return;
			for (uint32_t i = 0; i < count; i++) {
				const auto raw = table[i * 2];
				const auto offset = Normalize(raw);
				if (raw == 0xffffffffu || offset == nop) continue;
				shadow.Write(space, offset, table[i * 2 + 1]);
			}
			break;
		}
		default: break;
	}
}

// Packets inside a COND_EXEC whose predicate was zero: the CP never sees them; ops among them are
// recorded as skipped.
void ScanSkipped(uint32_t queue, const uint32_t* guest, const uint32_t* decode, uint32_t begin_dw,
                 uint32_t end_dw, const uint32_t* range, Status status) {
	uint32_t at = begin_dw;
	while (at < end_dw) {
		const auto header = decode[at];
		if (header == 0x80000000u || Pm4::PacketSizeDw(header) == 1u || (header >> 30u) != 3u) {
			at++;
			continue;
		}
		const auto len    = KYTY_PM4_LEN(header);
		const auto opcode = (header >> 8u) & 0xffu;
		if (IsOpOpcode(opcode) && at + len <= end_dw) {
			OpRecord rec;
			FillRecordBase(rec);
			StampRecord(rec, queue, guest + at, len, range);
			DecodeOpPacket(rec, queue, opcode, decode + at + 1, header);
			rec.status = status;
			CommitOp(rec, nullptr);
		}
		at += len;
	}
}

std::string JsonEscape(const std::string& text) {
	std::string out;
	for (char c: text) {
		if (c == '"' || c == '\\') out += '\\';
		if (static_cast<unsigned char>(c) < 0x20) continue;
		out += c;
	}
	return out;
}

std::string CaptureName() {
	if (const char* name = std::getenv("KYTY_PSVI_ORACLE_NAME"); name != nullptr) return name;
#if defined(__linux__)
	if (FILE* file = std::fopen("/proc/self/cmdline", "rb"); file != nullptr) {
		std::string all;
		char        buffer[4096];
		size_t      n = 0;
		while ((n = std::fread(buffer, 1, sizeof(buffer), file)) > 0) all.append(buffer, n);
		std::fclose(file);
		std::vector<std::string> args;
		size_t                   start = 0;
		for (size_t i = 0; i <= all.size(); i++) {
			if (i == all.size() || all[i] == '\0') {
				if (i > start) args.emplace_back(all.substr(start, i - start));
				start = i + 1;
			}
		}
		for (size_t i = 0; i + 1 < args.size(); i++) {
			if (args[i] == "--replay") return args[i + 1];
		}
	}
#endif
	return "live";
}

void WriteHeader(const State& g) {
	const auto path = std::filesystem::path(g.dir) / "header.json";
	FILE*      file = std::fopen(path.string().c_str(), "wb");
	if (file == nullptr) return;
	std::string s;
	s += "{\n";
	s += "  \"format\": \"kyty-psvi-oracle\",\n";
	s += "  \"format_version\": " + std::to_string(FormatVersion) + ",\n";
	s += "  \"kyty_commit\": \"" + JsonEscape(KYTY_GIT_HASH) + "\",\n";
	s += "  \"kyty_version\": \"" + JsonEscape(KYTY_GIT_VERSION) + "\",\n";
	s += "  \"capture\": \"" + JsonEscape(CaptureName()) + "\",\n";
	s += "  \"toggles\": {\"full\": " + std::string(g.full ? "true" : "false") +
	     ", \"snapshots\": " + std::string(g.snapshots ? "true" : "false") +
	     ", \"cpu_only_replay\": " + std::string(std::getenv("KYTY_REPLAY_CPU_ONLY") != nullptr ? "true" : "false") +
	     ", \"null_gpu\": " + std::string(std::getenv("KYTY_NULL_GPU") != nullptr ? "true" : "false") + "},\n";
	if (g.gated) s += "  \"window\": \"capture\",\n";
	s += "  \"endianness\": \"little\",\n";
	s += "  \"sentinels\": {\"none64\": \"0xffffffffffffffff\", \"none32\": \"0xffffffff\", \"status_unknown\": 65535},\n";
	s += "  \"hash\": \"XXH3_64bits seed 0; cx/sh/uc: over the u32 array as LE bytes; written: over cx_written||sh_written||uc_written (1 byte per register, 0/1); program_key: over u32 stage,u64 code_hash,u32 user_data_count,u32 static_state[]; snapshot/specialization: over the CORE/SPECIALIZATION blobs\",\n";
	s += "  \"register_spaces\": [\n";
	s += "    {\"name\": \"cx\", \"base\": " + std::to_string(CxBase) + ", \"count\": " + std::to_string(CxCount) + "},\n";
	s += "    {\"name\": \"sh\", \"base\": " + std::to_string(ShBase) + ", \"count\": " + std::to_string(ShCount) + "},\n";
	s += "    {\"name\": \"uc\", \"base\": " + std::to_string(UcBase) + ", \"count\": " + std::to_string(UcCount) + "}\n";
	s += "  ],\n";
	const auto field = [](const char* name, size_t off, const char* type) {
		return std::string("{\"name\": \"") + name + "\", \"offset\": " + std::to_string(off) +
		       ", \"type\": \"" + type + "\"}";
	};
#define OF(f, t) field(#f, offsetof(OpRecord, f), t)
	s += "  \"ops\": {\"file\": \"ops.bin\", \"record_size\": " + std::to_string(sizeof(OpRecord)) + ", \"fields\": [\n    ";
	const std::string op_fields[] = {
	    OF(op_ordinal, "u64"), OF(frame_index, "u32"), OF(flip_index, "u32"), OF(queue, "u32"),
	    OF(opcode, "u8"), OF(kind, "u8"), OF(sub_index, "u16"), OF(status, "u32"), OF(flags, "u32"),
	    OF(packet_addr, "u64"), OF(range_addr, "u64"), OF(submission_addr, "u64"),
	    OF(packet_dw, "u32"), OF(range_offset_dw, "u32"), OF(cx_hash, "u64"), OF(sh_hash, "u64"),
	    OF(uc_hash, "u64"), OF(written_hash, "u64"), OF(raw_pgm, "u64[8]"), OF(slots, "slot[4]"),
	    OF(pipeline_key_hash, "u64"), OF(color_count, "u32"), OF(mrt_mask, "u32"),
	    OF(colors, "color[8]"), OF(depth, "depth"), OF(viewport, "f32[6]"), OF(scissor_x, "i32"),
	    OF(scissor_y, "i32"), OF(scissor_w, "u32"), OF(scissor_h, "u32"), OF(viewport_count, "u32"),
	    OF(render_width, "u32"), OF(render_height, "u32"), OF(topology, "u32"), OF(params, "u32[4]"),
	    OF(indirect_args_addr, "u64"), OF(index_addr, "u64"), OF(host_ops, "u32"),
	    OF(key_variants, "u32"), OF(sync_seq, "u32"), OF(segment_seq, "u32"), OF(reserved, "u8[128]")};
#undef OF
	for (size_t i = 0; i < std::size(op_fields); i++) s += (i ? ",\n    " : "") + op_fields[i];
	s += "],\n";
#define SF(f, t) field(#f, offsetof(Slot, f), t)
	const std::string slot_fields[] = {
	    SF(code_addr, "u64"), SF(program_key_hash, "u64"), SF(module_id, "u64"),
	    SF(snapshot_hash, "u64"), SF(specialization_hash, "u64"), SF(code_hash, "u64"),
	    SF(stage_type, "u32"), SF(user_data_count, "u32"), SF(n_buffers, "u32"), SF(n_images, "u32"),
	    SF(n_samplers, "u32"), SF(n_flat_srt, "u32"), SF(n_user_data, "u32"), SF(slot_flags, "u32")};
#undef SF
	s += "    \"slot\": {\"size\": " + std::to_string(sizeof(Slot)) + ", \"order_graphics\": [\"VS/LS/mesh\", \"HS\", \"TES/ES\", \"PS\"], \"order_compute\": [\"CS\"], \"fields\": [";
	for (size_t i = 0; i < std::size(slot_fields); i++) s += (i ? ", " : "") + slot_fields[i];
	s += "]},\n";
	s += "    \"color\": {\"size\": 32, \"fields\": [\"u64 guest_addr\", \"u32 vk_format\", \"u32 guest_format\", \"u32 width\", \"u32 height\", \"u32 target_slot\", \"u32 samples\"]},\n";
	s += "    \"depth\": {\"size\": 40, \"fields\": [\"u64 z_addr\", \"u64 stencil_addr\", \"u32 vk_format\", \"u32 guest_format\", \"u32 width\", \"u32 height\", \"u32 samples\", \"u32 depth_flags\"]},\n";
	s += "    \"raw_pgm_order\": [\"PS\", \"VS\", \"GS\", \"ES\", \"HS\", \"LS\", \"CS\", \"reserved\"],\n";
	s += "    \"stage_type\": [\"Unknown\", \"Vertex\", \"Pixel\", \"Compute\", \"Mesh\", \"Local\", \"TessellationControl\", \"TessellationEvaluation\"],\n";
	s += "    \"status\": {\"0\": \"executed\", \"1\": \"predicated\", \"2\": \"cond_exec\", \"3\": \"zero_instances\", \"4\": \"zero_work\", \"5\": \"consumed_special\", \"6\": \"null_shader\", \"7\": \"no_topology\", \"8\": \"failed_shader\", \"9\": \"prepare_skip\", \"10\": \"rect_no_exports\", \"11\": \"no_emit\", \"12\": \"skip_taint\", \"13\": \"mesh_empty\", \"14\": \"compute_consumed\", \"15\": \"dispatch_limit\", \"16\": \"null_backend\", \"17\": \"async_skip\", \"65535\": \"unknown\"},\n";
	s += "    \"flags\": {\"0\": \"indirect\", \"1\": \"indexed\", \"2\": \"merged_follower\", \"3\": \"stages\", \"4\": \"cpu_expanded\", \"5\": \"targets\", \"6\": \"viewport\", \"7\": \"gpu_count\", \"8\": \"key_variants\"}\n";
	s += "  },\n";
	s += "  \"segments\": {\"file\": \"segments.bin\", \"record_size\": 80, \"full_extra_bytes\": " +
	     std::to_string(CxCount * 4 + ShCount * 4 + UcCount * 4 + CxCount + ShCount + UcCount) +
	     ", \"fields\": [\"u64 seq\", \"u64 next_op_ordinal\", \"u32 frame_index\", \"u32 flip_index\", \"u32 queue\", \"u32 kind\", \"u64 addr\", \"u64 cx_hash\", \"u64 sh_hash\", \"u64 uc_hash\", \"u64 written_hash\", \"u32 full\", \"u32 reserved\"], \"kinds\": {\"1\": \"rewind\", \"2\": \"submission_end\", \"3\": \"flip\", \"4\": \"cpu_flip\", \"5\": \"suspend_point\"}},\n";
	s += "  \"sync\": {\"file\": \"sync.bin\", \"record_size\": 80, \"fields\": [\"u64 seq\", \"u64 next_op_ordinal\", \"u32 frame_index\", \"u32 flip_index\", \"u32 queue\", \"u16 kind\", \"u8 opcode\", \"u8 width\", \"u64 packet_addr\", \"u64 address\", \"u64 value\", \"u64 mask\", \"u32 a\", \"u32 b\", \"u32 c\", \"u32 d\"], \"kinds\": {\"1\": \"release_mem\", \"2\": \"wait_reg_mem\", \"3\": \"event_write\", \"4\": \"flip\", \"5\": \"cpu_flip\", \"6\": \"suspend_point\", \"7\": \"rewind\", \"8\": \"write_data\", \"9\": \"acquire_mem\", \"10\": \"clear_state\", \"11\": \"context_state\", \"12\": \"reset_queue\", \"13\": \"dma_or_copy_data\", \"14\": \"mem_semaphore\", \"15\": \"submission_end\"}},\n";
	s += "  \"snapshots\": {\"file\": \"snapshots/snapshots.bin\", \"magic\": \"0x504E534F\", \"sections\": {\"1\": \"core\", \"2\": \"user_data\", \"3\": \"specialization\", \"4\": \"indirect_tables\", \"5\": \"misc\"}}\n";
	s += "}\n";
	std::fwrite(s.data(), 1, s.size(), file);
	std::fclose(file);
}

void WriteSummaryLocked(State& g, bool print) {
	std::string s = "{\n";
	s += "  \"ops\": " + std::to_string(g.ops_count) + ", \"segments\": " + std::to_string(g.seg_count) +
	     ", \"sync\": " + std::to_string(g.sync_count) + ", \"snapshot_records\": " + std::to_string(g.snap_records) + ",\n";
	s += "  \"bytes\": {\"ops\": " + std::to_string(g.ops_bytes) + ", \"segments\": " + std::to_string(g.seg_bytes) +
	     ", \"sync\": " + std::to_string(g.sync_bytes) + ", \"snapshots\": " + std::to_string(g.snap_bytes) + "},\n";
	s += "  \"suspend_points\": " + std::to_string(g.frame) + ", \"flips\": " + std::to_string(g.flips) +
	     ", \"waits_released\": " + std::to_string(g.waits_released) + ", \"merged_followers\": " + std::to_string(g.merged) +
	     ", \"cpu_expanded\": " + std::to_string(g.cpu_expanded) + ", \"key_variant_ops\": " + std::to_string(g.key_variants) + ",\n";
	s += "  \"by_status\": {";
	bool first = true;
	for (size_t i = 0; i < g.by_status.size(); i++) {
		if (g.by_status[i] == 0) continue;
		s += (first ? "" : ", ") + std::string("\"") + std::to_string(i) + "\": " + std::to_string(g.by_status[i]);
		first = false;
	}
	s += "},\n  \"by_opcode\": {";
	first = true;
	for (size_t i = 0; i < g.by_opcode.size(); i++) {
		if (g.by_opcode[i] == 0) continue;
		char key[16];
		std::snprintf(key, sizeof(key), "0x%02zx", i);
		s += (first ? "" : ", ") + std::string("\"") + key + "\": " + std::to_string(g.by_opcode[i]);
		first = false;
	}
	s += "},\n  \"by_sync_kind\": {";
	first = true;
	for (size_t i = 0; i < g.by_sync.size(); i++) {
		if (g.by_sync[i] == 0) continue;
		s += (first ? "" : ", ") + std::string("\"") + std::to_string(i) + "\": " + std::to_string(g.by_sync[i]);
		first = false;
	}
	s += "},\n  \"frames\": [";
	for (size_t i = 0; i < g.frames.size(); i++) {
		const auto& f = g.frames[i];
		s += (i ? ", " : "") + std::string("{\"frame\": ") + std::to_string(i) + ", \"draws\": " +
		     std::to_string(f.draws) + ", \"dispatches\": " + std::to_string(f.dispatches) +
		     ", \"executed_draws\": " + std::to_string(f.executed_draws) +
		     ", \"executed_dispatches\": " + std::to_string(f.executed_dispatches) + "}";
	}
	s += "]\n}\n";
	const auto path = std::filesystem::path(g.dir) / "summary.json";
	if (FILE* file = std::fopen(path.string().c_str(), "wb"); file != nullptr) {
		std::fwrite(s.data(), 1, s.size(), file);
		std::fclose(file);
	}
	if (print) {
		std::printf("[psvi-oracle] %s: %llu ops, %llu segments, %llu sync, %llu snapshot records; "
		            "%u suspend points, %u flips, %llu waits released by the replay\n",
		            g.dir.c_str(), static_cast<unsigned long long>(g.ops_count),
		            static_cast<unsigned long long>(g.seg_count),
		            static_cast<unsigned long long>(g.sync_count),
		            static_cast<unsigned long long>(g.snap_records), g.frame, g.flips,
		            static_cast<unsigned long long>(g.waits_released));
		for (size_t i = 0; i < g.frames.size(); i++) {
			const auto& f = g.frames[i];
			std::printf("[psvi-oracle] frame %zu: %llu draws (%llu executed), %llu dispatches (%llu "
			            "executed)\n",
			            i, static_cast<unsigned long long>(f.draws),
			            static_cast<unsigned long long>(f.executed_draws),
			            static_cast<unsigned long long>(f.dispatches),
			            static_cast<unsigned long long>(f.executed_dispatches));
		}
		std::string statuses;
		for (size_t i = 0; i < g.by_status.size(); i++) {
			if (g.by_status[i] != 0) statuses += " " + std::to_string(i) + ":" + std::to_string(g.by_status[i]);
		}
		std::printf("[psvi-oracle] status counts:%s\n", statuses.c_str());
		std::fflush(stdout);
	}
}

void FinishAtExit() {
	Finish();
}

bool Active() {
	auto& g = G();
	return t_cp && g.open && (!g.gated || g.window.load(std::memory_order_relaxed));
}

Pending* Current() {
	auto& g = G();
	return (Active() && g.pending.active && g.pending.is_op) ? &g.pending : nullptr;
}

} // namespace

void Init() {
	const char* dir = std::getenv("KYTY_PSVI_ORACLE");
	if (dir == nullptr || dir[0] == '\0') return;
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	if (g.open) return;
	g.dir       = dir;
	g.full      = [] { const char* v = std::getenv("KYTY_PSVI_ORACLE_FULL"); return v != nullptr && v[0] == '1'; }();
	g.snapshots = [] { const char* v = std::getenv("KYTY_PSVI_ORACLE_SNAPSHOTS"); return v != nullptr && v[0] == '1'; }();
	g.gated     = [] {
        const char* gold    = std::getenv("KYTY_PSVI_GOLD");
        const char* capture = std::getenv("KYTY_FRAME_CAPTURE");
        return gold != nullptr && gold[0] == '1' && capture != nullptr && capture[0] != '\0';
	}();
	std::error_code ec;
	std::filesystem::create_directories(g.dir, ec);
	const auto open = [&](const char* name) {
		const auto path = std::filesystem::path(g.dir) / name;
		FILE*      file = std::fopen(path.string().c_str(), "wb");
		if (file != nullptr) std::setvbuf(file, nullptr, _IOFBF, 8u << 20u);
		return file;
	};
	g.ops      = open("ops.bin");
	g.segments = open("segments.bin");
	g.sync     = open("sync.bin");
	if (g.snapshots) {
		std::filesystem::create_directories(std::filesystem::path(g.dir) / "snapshots", ec);
		g.snaps = open("snapshots/snapshots.bin");
	}
	if (g.ops == nullptr || g.segments == nullptr || g.sync == nullptr) {
		std::printf("[psvi-oracle] cannot open the dump files in %s\n", g.dir.c_str());
		return;
	}
	WriteHeader(g);
	g.open = true;
	std::atexit(FinishAtExit);
	std::at_quick_exit(FinishAtExit);
	Detail::g_on.store(true, std::memory_order_release);
	std::printf("[psvi-oracle] dumping to %s (full %d, snapshots %d)\n", g.dir.c_str(), g.full ? 1 : 0,
	            g.snapshots ? 1 : 0);
	std::fflush(stdout);
}

void Finish() {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	if (!g.open) return;
	g.open = false;
	for (FILE* file: {g.ops, g.segments, g.sync, g.snaps}) {
		if (file != nullptr) std::fclose(file);
	}
	g.ops = g.segments = g.sync = g.snaps = nullptr;
	WriteSummaryLocked(g, true);
}

void SetWindow(bool open) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	if (!g.open || !g.gated || g.window.load(std::memory_order_relaxed) == open) return;
	g.window.store(open, std::memory_order_relaxed);
	if (!open) {
		g.pending.active = false;
		for (FILE* file: {g.ops, g.segments, g.sync, g.snaps}) {
			if (file != nullptr) std::fflush(file);
		}
		WriteSummaryLocked(g, false);
	}
}

uint64_t NextOrdinal() {
	auto& g = G();
	if (!g.open) return UINT64_MAX;
	return g.ops_count;
}

uint32_t FrameIndex() {
	auto& g = G();
	if (!g.open) return UINT32_MAX;
	return g.frame;
}

void BeginSubmission(uint32_t queue, const uint32_t* commands) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	if (!g.open) return;
	t_cp                              = true;
	g.submission[QueueIndex(queue)] = commands;
}

void BeginPacket(uint32_t queue, const uint32_t* guest_packet, const uint32_t* decode,
                 uint32_t remaining_dw, const uint32_t* range) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	auto& p     = g.pending;
	p.active    = true;
	p.queue     = queue;
	p.guest     = guest_packet;
	p.decode    = decode;
	p.remaining = remaining_dw;
	p.range     = range;
	p.opcode    = (decode[0] >> 8u) & 0xffu;
	p.is_op     = IsOpOpcode(p.opcode);
	p.label     = false;
	p.wait      = false;
	if (!p.is_op) return;
	FillRecordBase(p.rec);
	StampRecord(p.rec, queue, guest_packet, KYTY_PM4_LEN(decode[0]), range);
	DecodeOpPacket(p.rec, queue, p.opcode, decode + 1, decode[0]);
	p.have_stages = p.have_pipeline = p.have_targets = p.have_viewport = false;
	p.status_set    = false;
	p.first_key     = 0;
	p.program_count = 0;
	for (auto& b: p.blobs) b = {};
}

void AbortPacket() {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	auto& p = g.pending;
	if (!p.active) return;
	p.active = false;
	if (p.opcode == Pm4::IT_WAIT_REG_MEM || p.opcode == Pm4::IT_WAIT_REG_MEM_64) {
		const auto q    = QueueIndex(p.queue);
		const auto addr = reinterpret_cast<uint64_t>(p.guest);
		if (g.wait_fail_addr[q] != addr) {
			g.wait_fail_addr[q] = addr;
			g.wait_fails[q]     = 0;
		}
		g.wait_fails[q]++;
	}
}

void EndPacket(uint32_t consumed_dw) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	auto& p = g.pending;
	if (!p.active) return;
	p.active             = false;
	const auto  header   = p.decode[0];
	const auto* payload  = p.decode + 1;
	const auto  opcode   = p.opcode;
	const auto  queue    = p.queue;
	const auto  packet   = reinterpret_cast<uint64_t>(p.guest);
	if (p.is_op) {
		auto& rec = p.rec;
		if (opcode == Pm4::IT_DRAW_INDEX_MULTI_INST && payload[0] == 0 && rec.status == Unknown) {
			rec.status = ZeroInstances;
		}
		if (opcode == Pm4::IT_DRAW_INDIRECT || opcode == Pm4::IT_DRAW_INDEX_INDIRECT) {
			// A run of packets merged into one multi-draw: one record per packet.
			const uint32_t count = consumed_dw >= 5 ? (consumed_dw - 5u) / 5u + 1u : 1u;
			const OpRecord first = rec;
			rec.packet_dw        = 5;
			CommitOp(rec, &p);
			for (uint32_t i = 1; i < count; i++) {
				OpRecord follower    = first;
				follower.sub_index   = static_cast<uint16_t>(i);
				follower.flags      |= FlagMerged;
				follower.packet_addr = packet + uint64_t {i} * 20u;
				follower.packet_dw   = 5;
				if (follower.range_offset_dw != None32) follower.range_offset_dw += 5u * i;
				follower.params[3]   = payload[i * 5u];
				follower.indirect_args_addr = ShadowOf(queue).base[0] + payload[i * 5u];
				CommitOp(follower, nullptr);
				g.merged++;
			}
		} else {
			CommitOp(rec, &p);
		}
		if ((rec.flags & FlagCpuExpanded) != 0) g.cpu_expanded++;
		if (rec.key_variants != 0) g.key_variants++;
		return;
	}
	switch (opcode) {
		case Pm4::IT_SET_CONTEXT_REG:
		case Pm4::IT_SET_SH_REG:
		case Pm4::IT_SET_UCONFIG_REG:
		case Pm4::IT_SET_UCONFIG_REG_INDEX:
		case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
		case Pm4::IT_SET_SH_REG_INDIRECT:
		case Pm4::IT_SET_UCONFIG_REG_INDIRECT: ApplyRegisters(queue, opcode, header, payload); break;
		case Pm4::IT_SET_BASE: {
			const auto base = (payload[1] & ~0x7ull) | (static_cast<uint64_t>(payload[2] & 0xffffu) << 32u);
			ShadowOf(queue).base[((header >> 1u) & 0x3u) != 0 ? 1 : 0] = base;
			break;
		}
		case Pm4::IT_COND_EXEC: {
			const auto own = KYTY_PM4_LEN(header);
			if (consumed_dw > own) {
				ScanSkipped(queue, p.guest, p.decode, own, consumed_dw, p.range, CondExec);
			}
			break;
		}
		case Pm4::IT_RELEASE_MEM: {
			const auto data_sel = (payload[1] >> 29u) & 0x7u;
			const auto int_sel  = (payload[1] >> 24u) & 0x7u;
			const auto address  = (payload[2] & ~0x3ull) | (static_cast<uint64_t>(payload[3]) << 32u);
			uint64_t   value    = payload[4] | (static_cast<uint64_t>(payload[5]) << 32u);
			uint8_t    width    = 0;
			if (p.label) {
				value = p.label_value;
				width = static_cast<uint8_t>(p.label_size);
			} else if (data_sel == 5) {
				value = None64; // GDS contents
			}
			EmitSync(queue, SyncReleaseMem, opcode, width, packet, address, value, None64, data_sel,
			         int_sel, payload[6] & 0x07ffffffu, 0);
			break;
		}
		case Pm4::IT_WAIT_REG_MEM:
		case Pm4::IT_WAIT_REG_MEM_64: {
			const auto q     = QueueIndex(queue);
			const auto fails = g.wait_fail_addr[q] == packet ? g.wait_fails[q] : 0u;
			g.wait_fail_addr[q] = 0;
			g.wait_fails[q]     = 0;
			if (p.wait) {
				EmitSync(queue, SyncWaitRegMem, opcode, static_cast<uint8_t>(p.wait_width), packet,
				         p.wait_addr, p.wait_ref, p.wait_mask, p.wait_func, p.wait_released ? 2u : 1u,
				         fails, static_cast<uint32_t>(p.wait_value));
				if (p.wait_released) g.waits_released++;
			}
			break;
		}
		case Pm4::IT_EVENT_WRITE: {
			const auto type    = payload[0] & 0x3fu;
			const auto index   = (payload[0] >> 8u) & 0x7u;
			const auto address = type == 0x39u ? payload[1] | (static_cast<uint64_t>(payload[2]) << 32u) : None64;
			EmitSync(queue, SyncEventWrite, opcode, 0, packet, address, None64, None64, type, index, 0, 0);
			break;
		}
		case Pm4::IT_REWIND:
			EmitSync(queue, SyncRewind, opcode, 0, packet, None64, payload[0], None64, 0, 0, 0, 0);
			EmitSegment(queue, SegRewind, packet);
			break;
		case Pm4::IT_WRITE_DATA: {
			const auto dw_num = (header >> 16u) & 0x3fffu;
			EmitSync(queue, SyncWriteData, opcode, 4, packet,
			         payload[1] | (static_cast<uint64_t>(payload[2]) << 32u),
			         dw_num > 2 ? payload[3] : None64, None64, dw_num >= 2 ? dw_num - 2u : 0u, payload[0], 0, 0);
			break;
		}
		case Pm4::IT_ACQUIRE_MEM:
			EmitSync(queue, SyncAcquireMem, opcode, 0, packet, None64, None64, None64, header, 0, 0, 0);
			break;
		case Pm4::IT_CLEAR_STATE:
			EmitSync(queue, SyncClearState, opcode, 0, packet, None64, None64, None64, payload[0], 0, 0, 0);
			break;
		case Pm4::IT_NOP:
			if (KYTY_PM4_R(header) == Pm4::R_CONTEXT_STATE) {
				EmitSync(queue, SyncContextState, opcode, 0, packet, None64, None64, None64, payload[0], 0, 0, 0);
			}
			break;
		case Pm4::IT_DMA_DATA:
			EmitSync(queue, SyncDma, opcode, 0, packet, payload[3] | (static_cast<uint64_t>(payload[4]) << 32u),
			         payload[1] | (static_cast<uint64_t>(payload[2]) << 32u), None64,
			         payload[5] & 0x03ffffffu, payload[0], 0, 0);
			break;
		case Pm4::IT_COPY_DATA:
			EmitSync(queue, SyncDma, opcode, 0, packet, payload[3] | (static_cast<uint64_t>(payload[4]) << 32u),
			         payload[1] | (static_cast<uint64_t>(payload[2]) << 32u), None64,
			         ((payload[0] >> 16u) & 1u) != 0 ? 8u : 4u, payload[0], 0, 0);
			break;
		case Pm4::IT_MEM_SEMAPHORE:
			EmitSync(queue, SyncMemSemaphore, opcode, 8, packet,
			         (payload[0] & ~0x7ull) | (static_cast<uint64_t>(payload[1] & 0x3ffffu) << 32u), None64,
			         None64, payload[2], 0, 0, 0);
			break;
		default: break;
	}
}

void PredicatedSkip(uint32_t queue, const uint32_t* guest_packet, const uint32_t* decode,
                    uint32_t remaining_dw, const uint32_t* range) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	const auto header = decode[0];
	const auto opcode = (header >> 8u) & 0xffu;
	if (!IsOpOpcode(opcode)) return;
	(void)remaining_dw;
	OpRecord rec;
	FillRecordBase(rec);
	StampRecord(rec, queue, guest_packet, KYTY_PM4_LEN(header), range);
	DecodeOpPacket(rec, queue, opcode, decode + 1, header);
	rec.status = Predicated;
	CommitOp(rec, nullptr);
}

void SubmissionEnd(uint32_t queue, const uint32_t* commands) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	const auto addr = reinterpret_cast<uint64_t>(commands);
	EmitSync(queue, SyncSubmissionEnd, 0, 0, None64, addr, None64, None64, 0, 0, 0, 0);
	EmitSegment(queue, SegSubmissionEnd, addr);
}

void SuspendPoint() {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	EmitSync(0, SyncSuspendPoint, 0, 0, None64, None64, g.frame, None64, 0, 0, 0, 0);
	EmitSegment(0, SegSuspend, None64);
	g.frame++;
	for (FILE* file: {g.ops, g.segments, g.sync, g.snaps}) {
		if (file != nullptr) std::fflush(file);
	}
	WriteSummaryLocked(g, false);
}

void Flip(bool cpu) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	const auto packet = (!cpu && g.pending.active) ? reinterpret_cast<uint64_t>(g.pending.guest) : None64;
	EmitSync(0, cpu ? SyncCpuFlip : SyncFlip, cpu ? 0u : (packet != None64 ? g.pending.opcode : 0u), 0,
	         packet, None64, g.flips, None64, 0, 0, 0, 0);
	EmitSegment(0, cpu ? SegCpuFlip : SegFlip, packet);
	g.flips++;
}

void LabelWrite(uint64_t address, uint64_t value, uint32_t size) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	if (!g.pending.active) return;
	g.pending.label       = true;
	g.pending.label_addr  = address;
	g.pending.label_value = value;
	g.pending.label_size  = size;
}

void WaitEval(uint64_t address, uint32_t width, uint32_t func, uint64_t ref, uint64_t mask,
              uint64_t value, bool passed, bool released) {
	auto& g = G();
	if (!Active()) return;
	std::scoped_lock lock(g.mutex);
	if (!g.pending.active || (!passed && !released)) return;
	auto& p         = g.pending;
	p.wait          = true;
	p.wait_addr     = address;
	p.wait_width    = width;
	p.wait_func     = func;
	p.wait_ref      = ref;
	p.wait_mask     = mask;
	p.wait_value    = value;
	p.wait_released = released;
}

void DrawCount(uint32_t draw_count, bool gpu_count, bool cpu_expanded) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	p->rec.params[0] = draw_count;
	if (gpu_count) p->rec.flags |= FlagGpuCount;
	if (cpu_expanded) p->rec.flags |= FlagCpuExpanded;
	if (draw_count == 0 && !gpu_count && !p->status_set) {
		p->rec.status = ZeroWork;
		p->status_set = true;
	}
}

void HostOp(uint32_t count, uint32_t instances, uint64_t address) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	if (p->rec.host_ops++ == 0) {
		if (p->rec.kind == 1) {
			if ((p->rec.flags & FlagIndirect) == 0) {
				p->rec.params[0] = count;
				p->rec.params[1] = instances;
				if (address != 0 && (p->rec.flags & FlagIndexed) != 0) p->rec.index_addr = address;
			}
		}
	}
}

void SetStatus(Status status) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	if (status == Executed || !p->status_set) {
		p->rec.status = status;
		p->status_set = true;
	}
}

void Program(const void* input_info, uint32_t stage, uint64_t code_addr, uint64_t code_hash,
             uint32_t user_data_count, const std::vector<uint32_t>& static_state) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	XXH3_state_t* state = XXH3_createState();
	XXH3_64bits_reset(state);
	XXH3_64bits_update(state, &stage, sizeof(stage));
	XXH3_64bits_update(state, &code_hash, sizeof(code_hash));
	XXH3_64bits_update(state, &user_data_count, sizeof(user_data_count));
	if (!static_state.empty()) {
		XXH3_64bits_update(state, static_state.data(), static_state.size() * sizeof(uint32_t));
	}
	ProgramNote note {input_info, stage, code_addr, code_hash, user_data_count, XXH3_64bits_digest(state)};
	XXH3_freeState(state);
	// The latest lookup for an input wins (a retried lookup replaces it).
	for (uint32_t i = 0; i < p->program_count; i++) {
		if (p->programs[i].info == input_info) {
			p->programs[i] = note;
			return;
		}
	}
	if (p->program_count < p->programs.size()) p->programs[p->program_count++] = note;
}

namespace {

void FillSlot(Pending& p, uint32_t slot, const void* input_info, const ShaderStageRuntime& runtime) {
	auto& s = p.rec.slots[slot];
	for (uint32_t i = 0; i < p.program_count; i++) {
		if (p.programs[i].info == input_info) {
			s.code_addr        = p.programs[i].code_addr;
			s.program_key_hash = p.programs[i].key_hash;
			s.code_hash        = p.programs[i].code_hash;
			s.stage_type       = p.programs[i].stage;
			s.user_data_count  = p.programs[i].udc;
		}
	}
	if (runtime.module == nullptr) return;
	const auto& module = *runtime.module;
	s.module_id        = module.id;
	s.slot_flags       = 1u;
	if (s.stage_type == None32) s.stage_type = static_cast<uint32_t>(module.info.stage);
	auto& blobs = p.blobs[slot];
	// SPECIALIZATION
	const auto& spec = module.specialization;
	auto&       sb   = blobs.spec;
	sb.clear();
	Append<uint32_t>(sb, static_cast<uint32_t>(spec.buffers.size()));
	Append<uint32_t>(sb, static_cast<uint32_t>(spec.images.size()));
	Append<uint32_t>(sb, static_cast<uint32_t>(spec.samplers.size()));
	for (const auto& b: spec.buffers) {
		for (const uint32_t v: {b.packed_stride, static_cast<uint32_t>(b.descriptor_format), b.descriptor_swizzle,
		                        static_cast<uint32_t>(b.zero_stride_oob), static_cast<uint32_t>(b.scalar_empty),
		                        b.indirect_root, b.indirect_mapping_offset, b.indirect_search_iterations,
		                        static_cast<uint32_t>(b.heap_rows)}) {
			Append<uint32_t>(sb, v);
		}
	}
	for (const auto& i: spec.images) {
		for (const uint32_t v: {static_cast<uint32_t>(i.numeric_class), static_cast<uint32_t>(i.dimension),
		                        i.mip_count, static_cast<uint32_t>(i.conversion_format), i.shader_swizzle,
		                        static_cast<uint32_t>(i.srgb_decode), i.indirect_root, i.indirect_mapping_offset,
		                        i.indirect_search_iterations, static_cast<uint32_t>(i.cube),
		                        static_cast<uint32_t>(i.skip_degamma), static_cast<uint32_t>(i.fmask),
		                        static_cast<uint32_t>(i.heap), static_cast<uint32_t>(i.clamp_half_float)}) {
			Append<uint32_t>(sb, v);
		}
	}
	for (const auto& smp: spec.samplers) {
		for (const uint32_t v: {smp.indirect_root, smp.indirect_mapping_offset, smp.indirect_search_iterations}) {
			Append<uint32_t>(sb, v);
		}
	}
	s.specialization_hash = XXH3_64bits(sb.data(), sb.size());
	if (runtime.resources == nullptr) return;
	const auto& r  = *runtime.resources;
	auto&       cb = blobs.core;
	cb.clear();
	Append<uint32_t>(cb, static_cast<uint32_t>(r.buffers.size()));
	Append<uint32_t>(cb, static_cast<uint32_t>(r.images.size()));
	Append<uint32_t>(cb, static_cast<uint32_t>(r.samplers.size()));
	Append<uint32_t>(cb, static_cast<uint32_t>(r.flattened_srt.size()));
	for (const auto& v: r.buffers) AppendDescriptor(cb, v);
	for (const auto& v: r.images) AppendDescriptor(cb, v);
	for (const auto& v: r.samplers) AppendDescriptor(cb, v);
	for (const auto w: r.flattened_srt) Append<uint32_t>(cb, w);
	s.snapshot_hash = XXH3_64bits(cb.data(), cb.size());
	s.n_buffers     = static_cast<uint32_t>(r.buffers.size());
	s.n_images      = static_cast<uint32_t>(r.images.size());
	s.n_samplers    = static_cast<uint32_t>(r.samplers.size());
	s.n_flat_srt    = static_cast<uint32_t>(r.flattened_srt.size());
	s.n_user_data   = static_cast<uint32_t>(r.user_data.size());
	if (r.branch_union) s.slot_flags |= 2u;
	if (!r.indirect_buffer_tables.empty()) s.slot_flags |= 4u;
	if (r.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None) s.slot_flags |= 8u;
	if (!G().snapshots) return;
	blobs.user.clear();
	for (const auto w: r.user_data) Append<uint32_t>(blobs.user, w);
	auto& tb = blobs.tables;
	tb.clear();
	Append<uint32_t>(tb, static_cast<uint32_t>(r.indirect_buffer_tables.size()));
	for (const auto& t: r.indirect_buffer_tables) {
		Append<uint32_t>(tb, t.root_resource);
		Append<uint32_t>(tb, t.header_word);
		Append<uint32_t>(tb, static_cast<uint32_t>(t.entries.size()));
		Append<uint32_t>(tb, static_cast<uint32_t>(t.class_index.size()));
		for (const auto& e: t.entries) AppendDescriptor(tb, e);
		for (const auto c: t.class_index) Append<uint32_t>(tb, c);
	}
	auto& mb = blobs.misc;
	mb.clear();
	const auto& u = r.uniform_fill;
	for (const uint32_t v: {static_cast<uint32_t>(r.branch_union), static_cast<uint32_t>(u.kind), u.resource,
	                        u.group_stride[0], u.group_stride[1], u.group_stride[2], u.words, u.value,
	                        u.bounded_elements}) {
		Append<uint32_t>(mb, v);
	}
}

} // namespace

void GraphicsStages(const DrawRenderState& state) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr || p->have_stages || state.vertex_info[0].stage.module == nullptr) return;
	p->have_stages = true;
	p->rec.flags |= FlagStages;
	const auto stages = state.VertexStages();
	for (uint32_t i = 0; i < stages.size(); i++) {
		FillSlot(*p, i, &state.vertex_info[i], state.vertex_info[i].stage);
	}
	if (state.ps_active) FillSlot(*p, 3, &state.ps_input_info, state.ps_input_info.stage);
	p->rec.mrt_mask = state.mrt_mask;
}

void ComputeStage(const ShaderComputeInputInfo& input) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr || p->have_stages || input.stage.module == nullptr) return;
	p->have_stages = true;
	p->rec.flags |= FlagStages;
	FillSlot(*p, 0, &input, input.stage);
}

void GraphicsPipeline(const GraphicsPipelineKey& key, const DrawTargets& targets, uint32_t mrt_mask,
                      uint32_t topology) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	const auto hash = XXH3_64bits(&key, sizeof(key));
	if (p->have_pipeline) {
		if (hash != p->first_key) p->rec.key_variants++;
		return;
	}
	p->have_pipeline         = true;
	p->first_key             = hash;
	p->rec.pipeline_key_hash = hash;
	p->rec.topology          = topology;
	p->rec.mrt_mask          = mrt_mask;
	p->have_targets          = true;
	p->rec.flags |= FlagTargets;
	p->rec.color_count = targets.color_count;
	for (uint32_t i = 0; i < targets.color_count && i < 8; i++) {
		const auto& c = targets.colors[i];
		auto&       o = p->rec.colors[i];
		const auto  e = c.Extent();
		o.guest_addr   = c.desc.info.data.address;
		o.vk_format    = static_cast<uint32_t>(c.desc.view_info.format);
		o.guest_format = static_cast<uint32_t>(c.desc.info.guest_format);
		o.width        = e.width;
		o.height       = e.height;
		o.target_slot  = c.target_slot;
		o.samples      = c.desc.info.samples;
	}
	const auto& d = targets.depth;
	if (d.image_id) {
		auto& o        = p->rec.depth;
		o.z_addr       = d.desc.info.data.address;
		o.stencil_addr = d.desc.info.stencil.address;
		o.vk_format    = static_cast<uint32_t>(d.desc.view_info.format);
		o.guest_format = static_cast<uint32_t>(d.desc.info.guest_format);
		o.width        = d.desc.info.extent.width;
		o.height       = d.desc.info.extent.height;
		o.samples      = d.desc.info.samples;
		o.depth_flags  = (d.depth_test_enable ? 1u : 0u) | (d.depth_write_enable ? 2u : 0u) |
		                (d.stencil_test_enable ? 4u : 0u) | (d.depth_bounds_test_enable ? 8u : 0u);
	}
}

void ComputePipeline(uint64_t module_id) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr) return;
	if (p->have_pipeline) {
		if (module_id != p->first_key) p->rec.key_variants++;
		return;
	}
	p->have_pipeline         = true;
	p->first_key             = module_id;
	p->rec.pipeline_key_hash = module_id;
}

void Viewport(const float viewport[6], int32_t x, int32_t y, uint32_t width, uint32_t height,
              uint32_t count, uint32_t render_width, uint32_t render_height) {
	auto& g = G();
	std::scoped_lock lock(g.mutex);
	auto* p = Current();
	if (p == nullptr || p->have_viewport) return;
	p->have_viewport = true;
	p->rec.flags |= FlagViewport;
	std::memcpy(p->rec.viewport, viewport, sizeof(float) * 6);
	p->rec.scissor_x      = x;
	p->rec.scissor_y      = y;
	p->rec.scissor_w      = width;
	p->rec.scissor_h      = height;
	p->rec.viewport_count = count;
	p->rec.render_width   = render_width;
	p->rec.render_height  = render_height;
}

} // namespace Libs::Graphics::PsviOracle
