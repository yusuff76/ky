#include "graphics/psviGold.h"

#include "common/common.h"
#include "common/parallelFor.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/psviOracle.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/presentation/videoOut.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>
#include <zstd.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Libs::Graphics::PsviGold {

namespace {

constexpr uint32_t BlobMagic     = 0x424C474Bu; // "KGLB"
constexpr uint64_t BlobChunk     = uint64_t {4} << 20u;
constexpr uint64_t BatchMax      = uint64_t {768} << 20u; // bytes per GPU readback batch
constexpr int      ZstdLevel     = 1;
constexpr int      FormatVersion = 1;

uint64_t EnvNumber(const char* name, uint64_t fallback) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == '\0') return fallback;
	return std::strtoull(text, nullptr, 0);
}

double NowS() {
	return static_cast<double>(Common::SteadyNs()) / 1e9;
}

// VmRSS / VmHWM of this process in KiB (Linux; 0 elsewhere): the gpu-state dump reports them.
uint64_t StatusKiB(const char* field) {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	FILE* file = std::fopen("/proc/self/status", "rb");
	if (file == nullptr) return 0;
	char     line[256];
	uint64_t value = 0;
	while (std::fgets(line, sizeof(line), file) != nullptr) {
		if (std::strncmp(line, field, std::strlen(field)) == 0) {
			value = std::strtoull(line + std::strlen(field), nullptr, 10);
			break;
		}
	}
	std::fclose(file);
	return value;
#else
	static_cast<void>(field);
	return 0;
#endif
}
uint64_t RssKiB() {
	return StatusKiB("VmRSS:");
}

std::string Hex(uint64_t value) {
	return fmt::format("\"0x{:x}\"", value);
}

std::string FormatName(vk::Format format) {
	return vk::to_string(format);
}

// One subresource range of one image to read: a level, a layer range and an aspect.
struct Layout {
	uint32_t width = 0, height = 0, depth = 1, layers = 1;
	uint32_t texel_bytes = 0, block_w = 1, block_h = 1;
	uint64_t row_bytes = 0, raw_bytes = 0;
};

const char* AspectName(vk::ImageAspectFlagBits aspect) {
	switch (aspect) {
		case vk::ImageAspectFlagBits::eDepth: return "depth";
		case vk::ImageAspectFlagBits::eStencil: return "stencil";
		default: return "color";
	}
}

// Empty string when the subresource can be read, else the reason.
const char* ComputeLayout(const Image& image, uint32_t level, uint32_t base_layer, uint32_t layers,
                          vk::ImageAspectFlagBits aspect, Layout& out) {
	const auto& backing = image.backing;
	if (backing.image == nullptr) return "no_backing";
	if (backing.samples != 1) return "msaa";
	if (level >= backing.mip_levels) return "level";
	if (backing.image_type != vk::ImageType::e3D && base_layer + layers > backing.layers) return "layers";
	const auto format = backing.format;
	if (aspect == vk::ImageAspectFlagBits::eDepth) {
		out.texel_bytes = DepthStencilTransferBytes(format == vk::Format::eS8Uint ? vk::Format::eUndefined : format);
	} else if (aspect == vk::ImageAspectFlagBits::eStencil) {
		out.texel_bytes = 1;
	} else {
		out.texel_bytes = vk::blockSize(format);
		const auto extent = vk::blockExtent(format);
		out.block_w       = std::max<uint32_t>(1, extent[0]);
		out.block_h       = std::max<uint32_t>(1, extent[1]);
	}
	// Buffer offsets of copies must be multiples of the texel size (4 for depth/stencil): only
	// power-of-two texel sizes are packed at 16-byte aligned offsets.
	if (out.texel_bytes == 0 || (out.texel_bytes & (out.texel_bytes - 1u)) != 0 || out.texel_bytes > 16) {
		return "format";
	}
	out.width  = std::max(1u, backing.extent.width >> level);
	out.height = std::max(1u, backing.extent.height >> level);
	out.depth  = backing.image_type == vk::ImageType::e3D ? std::max(1u, backing.extent.depth >> level) : 1u;
	out.layers = backing.image_type == vk::ImageType::e3D ? 1u : layers;
	out.row_bytes = uint64_t {(out.width + out.block_w - 1) / out.block_w} * out.texel_bytes;
	out.raw_bytes = out.row_bytes * ((out.height + out.block_h - 1) / out.block_h) * out.depth * out.layers;
	return "";
}

// A blob (NOTES.md 1.5) of `raw` bytes, compressed in parallel chunks (or on this thread only:
// the bytes are the same either way).
std::vector<uint8_t> PackBlob(const uint8_t* data, uint64_t raw, bool parallel = true) {
	const uint64_t                    chunks = (raw + BlobChunk - 1) / BlobChunk;
	std::vector<std::vector<uint8_t>> packed(chunks);
	const auto                        each = [&](auto&& job) {
		if (parallel) {
			Common::ParallelFor(chunks, job);
		} else {
			for (uint64_t index = 0; index < chunks; index++) job(index);
		}
	};
	each([&](size_t index) {
		const uint64_t offset = index * BlobChunk;
		const uint64_t size   = std::min(BlobChunk, raw - offset);
		auto&          out    = packed[index];
		out.resize(ZSTD_compressBound(size));
		const auto bytes = ZSTD_compress(out.data(), out.size(), data + offset, size, ZstdLevel);
		if (ZSTD_isError(bytes) != 0u) {
			out.clear();
			return;
		}
		out.resize(bytes);
	});
	uint64_t total = 16;
	for (const auto& chunk: packed) total += 8 + chunk.size();
	std::vector<uint8_t> blob;
	blob.reserve(total);
	const auto put32 = [&](uint32_t v) { blob.insert(blob.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 4); };
	const auto put64 = [&](uint64_t v) { blob.insert(blob.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8); };
	put32(BlobMagic);
	put32(static_cast<uint32_t>(chunks));
	put64(raw);
	for (uint64_t index = 0; index < chunks; index++) {
		const uint64_t size = std::min(BlobChunk, raw - index * BlobChunk);
		if (packed[index].empty()) return {}; // compression failed
		put32(static_cast<uint32_t>(size));
		put32(static_cast<uint32_t>(packed[index].size()));
		blob.insert(blob.end(), packed[index].begin(), packed[index].end());
	}
	return blob;
}

// An output file of blobs.
struct BlobFile {
	FILE*    file   = nullptr;
	uint64_t offset = 0;
	bool Open(const std::filesystem::path& path) {
		file = std::fopen(path.string().c_str(), "wb");
		if (file != nullptr) std::setvbuf(file, nullptr, _IOFBF, 8u << 20u);
		return file != nullptr;
	}
	// The offset of the written blob, or UINT64_MAX.
	uint64_t Write(const std::vector<uint8_t>& blob) {
		if (file == nullptr || blob.empty()) return UINT64_MAX;
		if (std::fwrite(blob.data(), 1, blob.size(), file) != blob.size()) return UINT64_MAX;
		const auto at = offset;
		offset += blob.size();
		return at;
	}
	void Close() {
		if (file != nullptr) std::fclose(file);
		file = nullptr;
	}
};

// What a readback produced for one subresource range.
struct Result {
	std::string status = "ok";
	Layout      layout;
	uint64_t    offset = UINT64_MAX, packed = 0, hash = 0;
	bool        dedup  = false;
};

struct Request {
	Image*                  image = nullptr;
	uint32_t                level = 0, base_layer = 0, layers = 1;
	vk::ImageAspectFlagBits aspect = vk::ImageAspectFlagBits::eColor;
	Result*                 result = nullptr;
	uint64_t                buffer_offset = 0;
};

// Reads the requests on the GPU thread (renderer mutex held), in batches of at most BatchMax
// bytes, each with one synchronous wait, and hands each range's bytes to `sink`.
template <typename Sink>
void ReadBack(RenderContext& renderer, std::vector<Request>& requests, Sink&& sink) {
	size_t first = 0;
	while (first < requests.size()) {
		uint64_t total = 0;
		size_t   last  = first;
		for (; last < requests.size(); last++) {
			auto& request = requests[last];
			if (request.result->status != "ok") continue;
			const auto bytes = request.result->layout.raw_bytes;
			if (total != 0 && total + bytes > BatchMax) break;
			request.buffer_offset = total;
			total += (bytes + 15) & ~uint64_t {15};
		}
		if (total != 0) {
			auto download = renderer.GetBufferCache().GetUtilityBuffer(MemoryUsage::Download).MapDownload(total, 16);
			for (size_t i = first; i < last; i++) {
				auto& request = requests[i];
				if (request.result->status != "ok") continue;
				const auto&         layout = request.result->layout;
				vk::BufferImageCopy copy {};
				copy.bufferOffset      = download.offset + request.buffer_offset;
				copy.bufferRowLength   = 0;
				copy.bufferImageHeight = 0;
				copy.imageSubresource  = vk::ImageSubresourceLayers {request.aspect, request.level, request.base_layer, layout.layers};
				copy.imageOffset       = vk::Offset3D {0, 0, 0};
				copy.imageExtent       = vk::Extent3D {layout.width, layout.height, layout.depth};
				request.image->Download(std::span(&copy, 1), download.buffer->Handle(), copy.bufferOffset, layout.raw_bytes);
			}
			renderer.GetCommandScheduler().Finish();
			download.buffer->Invalidate(download.offset, total);
			for (size_t i = first; i < last; i++) {
				auto& request = requests[i];
				if (request.result->status != "ok") continue;
				sink(request, download.mapped + request.buffer_offset);
			}
		}
		first = last;
	}
}

// The gpu-state dump's readback: batches of at most StateBatchMax bytes (one synchronous wait
// each, as ReadBack), whose ranges are hashed and compressed in parallel and then written in
// request order. Memory stays bounded by about two batches (the download and the packed blobs),
// and the written file's pages are handed to the disk and dropped from the page cache as it goes.
constexpr uint64_t StateBatchMax = uint64_t {256} << 20u;

void ReleaseWritten(BlobFile& data) {
	if (data.file == nullptr) return;
	std::fflush(data.file);
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	const int fd = fileno(data.file);
	fdatasync(fd);
	posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

template <typename Done>
void ReadBackStreamed(RenderContext& renderer, std::vector<Request>& requests, BlobFile& data, Done&& done) {
	constexpr uint64_t Large = uint64_t {16} << 20u; // packed with PackBlob's own parallel chunks
	size_t             first = 0;
	std::vector<std::vector<uint8_t>> blobs;
	while (first < requests.size()) {
		uint64_t total = 0;
		size_t   last  = first;
		for (; last < requests.size(); last++) {
			auto& request = requests[last];
			if (request.result->status != "ok") continue;
			const auto bytes = request.result->layout.raw_bytes;
			if (total != 0 && total + bytes > StateBatchMax) break;
			request.buffer_offset = total;
			total += (bytes + 15) & ~uint64_t {15};
		}
		if (total != 0) {
			auto download = renderer.GetBufferCache().GetUtilityBuffer(MemoryUsage::Download).MapDownload(total, 16);
			for (size_t i = first; i < last; i++) {
				auto& request = requests[i];
				if (request.result->status != "ok") continue;
				const auto&         layout = request.result->layout;
				vk::BufferImageCopy copy {};
				copy.bufferOffset      = download.offset + request.buffer_offset;
				copy.imageSubresource  = vk::ImageSubresourceLayers {request.aspect, request.level, request.base_layer, layout.layers};
				copy.imageExtent       = vk::Extent3D {layout.width, layout.height, layout.depth};
				request.image->Download(std::span(&copy, 1), download.buffer->Handle(), copy.bufferOffset, layout.raw_bytes);
			}
			renderer.GetCommandScheduler().Finish();
			download.buffer->Invalidate(download.offset, total);
			blobs.assign(last - first, {});
			const auto pack = [&](size_t i) {
				auto& request = requests[first + i];
				auto& r       = *request.result;
				if (r.status != "ok") return;
				const auto* bytes = download.mapped + request.buffer_offset;
				r.hash            = XXH3_64bits(bytes, r.layout.raw_bytes);
				blobs[i]          = PackBlob(bytes, r.layout.raw_bytes, r.layout.raw_bytes >= Large);
			};
			Common::ParallelFor(last - first, [&](size_t i) {
				if (requests[first + i].result->layout.raw_bytes < Large) pack(i);
			});
			for (size_t i = 0; i < last - first; i++) {
				if (requests[first + i].result->layout.raw_bytes >= Large) pack(i);
			}
			for (size_t i = first; i < last; i++) {
				auto& r = *requests[i].result;
				if (r.status != "ok") continue;
				r.offset = data.Write(blobs[i - first]);
				if (r.offset == UINT64_MAX) {
					r.status = "write_failed";
					continue;
				}
				r.packed = blobs[i - first].size();
				done(r);
			}
			blobs.clear();
			ReleaseWritten(data);
		}
		first = last;
	}
}

// What a pass records of one of its targets.
struct TargetRef {
	const char*             role = "color";
	uint32_t                slot = 0;
	ImageId                 id {};
	uint64_t                serial = 0;
	uint64_t                guest_address = 0, stencil_address = 0;
	uint32_t                guest_format = 0;
	vk::Format              view_format = vk::Format::eUndefined;
	uint32_t                level = 0, base_layer = 0, layers = 1;
	uint32_t                guest_width = 0, guest_height = 0;
	vk::ImageAspectFlagBits aspect = vk::ImageAspectFlagBits::eColor;
};

// KYTY_PSVI_GOLD_PASSES: all | every:N | N-th | list "a,b,c-d".
struct Selection {
	bool                                       all   = true;
	uint64_t                                   every = 0;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	std::string                                text  = "all";

	void Parse(const char* value) {
		if (value == nullptr || *value == '\0' || std::strcmp(value, "all") == 0) return;
		text = value;
		all  = false;
		std::string s = value;
		if (s.rfind("every:", 0) == 0) {
			every = std::max<uint64_t>(1, std::strtoull(s.c_str() + 6, nullptr, 10));
			return;
		}
		if (s.size() > 3 && (s.ends_with("-th") || s.ends_with("th"))) {
			every = std::max<uint64_t>(1, std::strtoull(s.c_str(), nullptr, 10));
			return;
		}
		size_t at = 0;
		while (at < s.size()) {
			auto next = s.find(',', at);
			if (next == std::string::npos) next = s.size();
			const auto item = s.substr(at, next - at);
			const auto dash = item.find('-');
			if (!item.empty()) {
				const uint64_t a = std::strtoull(item.c_str(), nullptr, 10);
				const uint64_t b = dash == std::string::npos ? a : std::strtoull(item.c_str() + dash + 1, nullptr, 10);
				ranges.emplace_back(a, std::max(a, b));
			}
			at = next + 1;
		}
	}
	[[nodiscard]] bool Selected(uint64_t pass) const {
		if (all) return true;
		if (every != 0) return pass % every == 0;
		return std::ranges::any_of(ranges, [&](const auto& r) { return pass >= r.first && pass <= r.second; });
	}
};

struct Pass {
	uint64_t               first_op   = 0;
	int64_t                opening_op = -1;
	uint64_t               signature  = 0;
	std::vector<TargetRef> targets;
	bool                   started    = false;
};

struct FrameStats {
	uint64_t passes = 0, images = 0, raw = 0, packed = 0, dedup = 0;
};

struct State {
	std::mutex            mutex;
	std::filesystem::path dir;
	uint64_t              frames   = 0;
	uint64_t              sp_seen  = 0;
	bool                  live     = true;
	bool                  oracle_reopen = false;
	uint64_t              ops_before_start_sp = 0;
	Selection             selection;
	uint64_t              cap_bytes = 0;
	bool                  cap_hit   = false;
	BlobFile              data;
	FILE*                 index = nullptr;
	Pass                  pass;
	uint64_t              pass_number = 0, frame_pass = 0;
	uint64_t              flips = 0;
	std::vector<FrameStats> frame_stats;
	uint64_t              images = 0, raw = 0, packed = 0, dedup = 0, not_selected = 0, capped = 0, lost = 0, other = 0;
	uint64_t              readback_batches = 0;
	double                opened_at = 0, readback_s = 0;
	// Last written contents per (serial, aspect, level, layer range): repeated identical targets
	// point at the earlier blob.
	std::map<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t>, std::tuple<uint64_t, uint64_t, uint64_t>> last;
	std::string           final_entry;
	std::string           buffer_flush = "null";
};

State& G() {
	static auto* state = new State; // never destroyed: hooks may run during exit
	return *state;
}

uint64_t NextOp() {
	return PsviOracle::NextOrdinal();
}

std::string OpText(uint64_t op) {
	return op == UINT64_MAX ? "-1" : std::to_string(op);
}

uint32_t Frame(const State& g) {
	return g.sp_seen == 0 ? 0u : static_cast<uint32_t>(g.sp_seen - 1);
}

FrameStats& Stats(State& g) {
	const auto frame = Frame(g);
	if (g.frame_stats.size() <= frame) g.frame_stats.resize(frame + 1);
	return g.frame_stats[frame];
}

std::string TargetJson(const TargetRef& t, const Image* image, const Result& r) {
	const auto& l = r.layout;
	std::string s = fmt::format(
	    "{{\"role\":\"{}\",\"slot\":{},\"aspect\":\"{}\",\"guest_address\":{},\"stencil_address\":{},\"guest_format\":{},"
	    "\"view_format\":{},\"view_format_name\":\"{}\",\"id\":{},\"serial\":{},\"level\":{},\"base_layer\":{},\"layers\":{},"
	    "\"guest_width\":{},\"guest_height\":{}",
	    t.role, t.slot, AspectName(t.aspect), Hex(t.guest_address), Hex(t.stencil_address), t.guest_format,
	    static_cast<uint32_t>(t.view_format), FormatName(t.view_format), t.id.index, t.serial, t.level, t.base_layer,
	    t.layers, t.guest_width, t.guest_height);
	if (image != nullptr) {
		s += fmt::format(",\"format\":{},\"format_name\":\"{}\"", static_cast<uint32_t>(image->backing.format),
		                 FormatName(image->backing.format));
	}
	s += fmt::format(",\"width\":{},\"height\":{},\"depth\":{},\"texel_bytes\":{},\"block_w\":{},\"block_h\":{},"
	                 "\"row_bytes\":{},\"raw_bytes\":{}",
	                 l.width, l.height, l.depth, l.texel_bytes, l.block_w, l.block_h, l.row_bytes, l.raw_bytes);
	if (r.offset != UINT64_MAX) {
		s += fmt::format(",\"offset\":{},\"packed_bytes\":{},\"xxh3\":\"{:016x}\",\"dedup\":{}", r.offset, r.packed,
		                 r.hash, r.dedup ? "true" : "false");
	}
	s += fmt::format(",\"status\":\"{}\"}}", r.status);
	return s;
}

// Reads `targets` (renderer mutex held) and writes their blobs; returns the JSON list.
std::string ReadTargets(State& g, std::vector<TargetRef>& targets, bool selected, bool always) {
	auto* renderer = AgcRenderer();
	std::vector<Result>  results(targets.size());
	std::vector<Image*>  images(targets.size(), nullptr);
	std::vector<Request> requests;
	if (renderer != nullptr) {
		Common::LockGuard lock(renderer->GetMutex());
		auto&             cache = renderer->GetTextureCache();
		for (size_t i = 0; i < targets.size(); i++) {
			auto& t = targets[i];
			auto& r = results[i];
			images[i] = cache.GoldImage(t.id, t.serial);
			if (images[i] == nullptr) {
				r.status = "lost";
				continue;
			}
			if (const char* why = ComputeLayout(*images[i], t.level, t.base_layer, t.layers, t.aspect, r.layout); *why != '\0') {
				r.status = why;
				continue;
			}
			if (!selected) {
				r.status = "not_selected";
				continue;
			}
			if (!always && g.cap_hit) {
				r.status = "cap";
				continue;
			}
			requests.push_back({images[i], t.level, t.base_layer, r.layout.layers, t.aspect, &r});
		}
		const auto started = NowS();
		ReadBack(*renderer, requests, [&](const Request& request, const uint8_t* bytes) {
			auto&      r    = *request.result;
			const auto i    = static_cast<size_t>(&r - results.data());
			auto&      t    = targets[i];
			r.hash          = XXH3_64bits(bytes, r.layout.raw_bytes);
			const auto key  = std::tuple {t.serial, static_cast<uint32_t>(t.aspect), t.level, t.base_layer, r.layout.layers};
			if (const auto it = g.last.find(key); it != g.last.end() && std::get<0>(it->second) == r.hash) {
				r.offset = std::get<1>(it->second);
				r.packed = std::get<2>(it->second);
				r.dedup  = true;
				return;
			}
			const auto blob = PackBlob(bytes, r.layout.raw_bytes);
			r.offset        = g.data.Write(blob);
			if (r.offset == UINT64_MAX) {
				r.status = "write_failed";
				return;
			}
			r.packed    = blob.size();
			g.last[key] = {r.hash, r.offset, r.packed};
		});
		g.readback_s += NowS() - started;
		if (!requests.empty()) g.readback_batches++;
	}
	std::string list = "[";
	auto&       frame = Stats(g);
	for (size_t i = 0; i < targets.size(); i++) {
		const auto& r = results[i];
		if (i != 0) list += ",";
		list += TargetJson(targets[i], images[i], r);
		if (r.status == "ok") {
			g.images++;
			frame.images++;
			g.raw += r.layout.raw_bytes;
			frame.raw += r.layout.raw_bytes;
			if (r.dedup) {
				g.dedup++;
				frame.dedup++;
			} else {
				g.packed += r.packed;
				frame.packed += r.packed;
			}
		} else if (r.status == "not_selected") {
			g.not_selected++;
		} else if (r.status == "cap") {
			g.capped++;
		} else if (r.status == "lost") {
			g.lost++;
		} else {
			g.other++;
		}
	}
	list += "]";
	if (!g.cap_hit && g.data.offset >= g.cap_bytes) {
		g.cap_hit = true;
		std::printf("[psvi-gold] size cap reached: golden/data.bin holds %.1f MiB (KYTY_PSVI_GOLD_MAX_MB=%" PRIu64
		            "); later pass images are listed with status \"cap\" and not written (flip images still are)\n",
		            static_cast<double>(g.data.offset) / (1u << 20u), g.cap_bytes >> 20u);
		std::fflush(stdout);
	}
	return list;
}

void WriteIndexLine(State& g, const std::string& line) {
	if (g.index == nullptr) return;
	std::fwrite(line.data(), 1, line.size(), g.index);
	std::fputc('\n', g.index);
	std::fflush(g.index);
	if (g.data.file != nullptr) std::fflush(g.data.file);
}

void StartPass(State& g, int64_t opening_op, uint64_t signature, std::vector<TargetRef> targets) {
	g.pass.first_op   = NextOp();
	g.pass.opening_op = opening_op;
	g.pass.signature  = signature;
	g.pass.targets    = std::move(targets);
	g.pass.started    = true;
}

void ClosePass(State& g, const char* end) {
	if (!g.pass.started) return;
	g.pass.started     = false;
	const auto next_op = NextOp();
	const bool known   = next_op != UINT64_MAX && g.pass.first_op != UINT64_MAX;
	if (known && next_op == g.pass.first_op) return; // no ops: no pass
	const uint64_t number   = g.pass_number++;
	const bool     selected = g.selection.Selected(number);
	const auto     list     = ReadTargets(g, g.pass.targets, selected, false);
	const auto     line     = fmt::format(
        "{{\"pass\":{},\"frame\":{},\"frame_pass\":{},\"kind\":\"pass\",\"first_op\":{},\"last_op\":{},\"opening_op\":{},"
        "\"end\":\"{}\",\"selected\":{},\"signature\":\"{:016x}\",\"targets\":{}}}",
        number, Frame(g), g.frame_pass++, OpText(g.pass.first_op), known ? std::to_string(next_op - 1) : "-1",
        g.pass.opening_op, end, selected ? "true" : "false", g.pass.signature, list);
	Stats(g).passes++;
	WriteIndexLine(g, line);
}

void FillColor(TargetRef& t, const RenderColorInfo& c) {
	t.role          = "color";
	t.slot          = c.target_slot;
	t.id            = c.image_id;
	t.guest_address = c.desc.info.data.address;
	t.guest_format  = static_cast<uint32_t>(c.desc.info.guest_format);
	t.view_format   = c.desc.view_info.format;
	t.level         = c.desc.view_info.base_level;
	t.base_layer    = c.desc.view_info.base_layer;
	t.layers        = std::max(1u, c.desc.view_info.layer_count);
	const auto e    = c.Extent();
	t.guest_width   = e.width;
	t.guest_height  = e.height;
	t.aspect        = vk::ImageAspectFlagBits::eColor;
}

void FillDepth(TargetRef& t, const RenderDepthInfo& d, vk::ImageAspectFlagBits aspect) {
	t.role            = aspect == vk::ImageAspectFlagBits::eStencil ? "stencil" : "depth";
	t.slot            = 0;
	t.id              = d.image_id;
	t.guest_address   = d.desc.info.data.address;
	t.stencil_address = d.desc.info.stencil.address;
	t.guest_format    = static_cast<uint32_t>(d.desc.info.guest_format);
	t.view_format     = d.desc.view_info.format;
	t.level           = d.desc.view_info.base_level;
	t.base_layer      = d.desc.view_info.base_layer;
	t.layers          = std::max(1u, d.desc.view_info.layer_count);
	t.guest_width     = d.desc.info.extent.width;
	t.guest_height    = d.desc.info.extent.height;
	t.aspect          = aspect;
}

void CloseWindow(State& g, const char* end) {
	ClosePass(g, end);
	Detail::g_window.store(false, std::memory_order_relaxed);
	PsviOracle::SetWindow(false);
	if (g.index != nullptr) std::fclose(g.index);
	g.index = nullptr;
	g.data.Close();
	if (!g.final_entry.empty()) {
		if (FILE* file = std::fopen((g.dir / "golden" / "final.json").string().c_str(), "wb")) {
			std::fwrite(g.final_entry.data(), 1, g.final_entry.size(), file);
			std::fputc('\n', file);
			std::fclose(file);
		}
	}
	std::string frames = "[";
	for (size_t i = 0; i < g.frame_stats.size(); i++) {
		const auto& f = g.frame_stats[i];
		frames += fmt::format("{}{{\"frame\":{},\"passes\":{},\"images\":{},\"raw_bytes\":{},\"packed_bytes\":{},\"dedup\":{}}}",
		                      i ? "," : "", i, f.passes, f.images, f.raw, f.packed, f.dedup);
	}
	frames += "]";
	const auto summary = fmt::format(
	    "{{\"format\":\"kyty-psvi-gold-golden\",\"format_version\":{},\"kyty_commit\":\"{}\",\"frames\":{},\"passes\":{},"
	    "\"flips\":{},\"images\":{},\"raw_bytes\":{},\"packed_bytes\":{},\"dedup\":{},\"not_selected\":{},\"capped\":{},"
	    "\"lost\":{},\"other\":{},\"selection\":\"{}\",\"cap_bytes\":{},\"cap_hit\":{},\"ops_before_start_sp\":{},"
	    "\"readback_batches\":{},\"readback_s\":{:.2f},\"window_s\":{:.2f},\"end\":\"{}\",\"per_frame\":{}}}\n",
	    FormatVersion, KYTY_GIT_HASH, g.frames, g.pass_number, g.flips, g.images, g.raw, g.packed, g.dedup,
	    g.not_selected, g.capped, g.lost, g.other, g.selection.text, g.cap_bytes, g.cap_hit ? "true" : "false",
	    g.ops_before_start_sp, g.readback_batches, g.readback_s, NowS() - g.opened_at, end, frames);
	if (FILE* file = std::fopen((g.dir / "golden" / "summary.json").string().c_str(), "wb")) {
		std::fwrite(summary.data(), 1, summary.size(), file);
		std::fclose(file);
	}
	std::printf("[psvi-gold] golden: %" PRIu64 " passes, %" PRIu64 " flips, %" PRIu64 " images (%" PRIu64
	            " dedup), %.1f MiB raw, %.1f MiB written, %" PRIu64 " not selected, %" PRIu64 " capped, %" PRIu64
	            " lost, readback %.1f s, window %.1f s (%s)\n",
	            g.pass_number, g.flips, g.images, g.dedup, static_cast<double>(g.raw) / (1u << 20u),
	            static_cast<double>(g.packed) / (1u << 20u), g.not_selected, g.capped, g.lost, g.readback_s,
	            NowS() - g.opened_at, end);
	std::fflush(stdout);
}

// gpu-state/: every image of the cache with GPU-produced contents.
void WriteGpuState(State& g) {
	const auto started = NowS();
	auto*      renderer = AgcRenderer();
	if (renderer == nullptr) return;
	const auto mode = std::getenv("KYTY_PSVI_GOLD_STATE") != nullptr ? std::string(std::getenv("KYTY_PSVI_GOLD_STATE")) : std::string("gpu");
	std::filesystem::create_directories(g.dir / "gpu-state");
	BlobFile data;
	FILE*    index = std::fopen((g.dir / "gpu-state" / "images.jsonl").string().c_str(), "wb");
	if (!data.Open(g.dir / "gpu-state" / "data.bin") || index == nullptr) {
		std::printf("[psvi-gold] cannot create gpu-state files in %s\n", g.dir.string().c_str());
		if (index != nullptr) std::fclose(index);
		data.Close();
		return;
	}
	uint64_t images = 0, selected_images = 0, subresources = 0, raw = 0, packed = 0, skipped = 0;
	std::map<std::string, uint64_t> skipped_by;
	// Per image: its subresources' results, read in batches across images (ReadBackStreamed)
	// before the index lines are written in the cache's order.
	struct Entry {
		ImageId                                                    id {};
		uint64_t                                                   serial = 0;
		Image*                                                     image  = nullptr;
		bool                                                       selected = false;
		std::vector<std::pair<vk::ImageAspectFlagBits, uint32_t>> subs; // aspect, level
		std::vector<Result>                                        results;
	};
	std::vector<std::unique_ptr<Entry>> entries;
	const uint64_t                      rss_before = RssKiB();
	uint64_t                            rss_max    = rss_before;
	{
		Common::LockGuard lock(renderer->GetMutex());
		auto&             cache = renderer->GetTextureCache();
		std::vector<Request> requests;
		for (const auto& [id, serial]: cache.GoldImages()) {
			auto* image = cache.GoldImage(id, serial);
			if (image == nullptr) continue;
			images++;
			auto& entry  = *entries.emplace_back(std::make_unique<Entry>());
			entry.id     = id;
			entry.serial = serial;
			entry.image  = image;
			const bool gpu    = image->IsGpuModified();
			const bool target = image->usage.render_target;
			entry.selected    = mode == "all" || (mode != "0" && (gpu || target));
			if (!entry.selected) continue;
			selected_images++;
			const auto aspects = ImageAspectMask(image->backing.format);
			for (const auto aspect: {vk::ImageAspectFlagBits::eColor, vk::ImageAspectFlagBits::eDepth,
			                         vk::ImageAspectFlagBits::eStencil}) {
				if (!(aspects & aspect)) continue;
				for (uint32_t level = 0; level < std::max(1u, image->backing.mip_levels); level++) {
					entry.subs.emplace_back(aspect, level);
				}
			}
			entry.results.resize(entry.subs.size());
			for (size_t i = 0; i < entry.subs.size(); i++) {
				auto& r = entry.results[i];
				if (const char* why = ComputeLayout(*image, entry.subs[i].second, 0, std::max(1u, image->backing.layers),
				                                    entry.subs[i].first, r.layout);
				    *why != '\0') {
					r.status = why;
					skipped++;
					skipped_by[why]++;
					continue;
				}
				requests.push_back({image, entry.subs[i].second, 0, r.layout.layers, entry.subs[i].first, &r});
			}
		}
		ReadBackStreamed(*renderer, requests, data, [&](const Result& r) {
			if ((subresources & 255u) == 0) rss_max = std::max(rss_max, RssKiB());
			subresources++;
			raw += r.layout.raw_bytes;
			packed += r.packed;
		});
		for (const auto& entry_ptr: entries) {
			const auto& entry    = *entry_ptr;
			const auto  id       = entry.id;
			const auto  serial   = entry.serial;
			auto*       image    = entry.image;
			const auto& subs     = entry.subs;
			const auto& results  = entry.results;
			const bool  selected = entry.selected;
			const auto& info   = image->info;
			const bool  gpu    = image->IsGpuModified();
			const bool  target = image->usage.render_target;
			const char* reason = mode == "all" ? "all" : gpu ? "gpu_modified" : target ? "render_target" : "none";
			const auto& b    = image->backing;
			std::string line = fmt::format(
			    "{{\"id\":{},\"serial\":{},\"selected\":{},\"reason\":\"{}\",\"flags\":{{\"gpu_modified\":{},"
			    "\"buffer_modified\":{},\"cpu_dirty\":{},\"render_target\":{},\"video_out\":{},\"registered\":{},"
			    "\"depth\":{}}},",
			    id.index, serial, selected ? "true" : "false", reason, gpu ? "true" : "false",
			    image->IsBufferModified() ? "true" : "false", image->IsCpuDirty() ? "true" : "false",
			    target ? "true" : "false", image->usage.video_out ? "true" : "false",
			    image->registered ? "true" : "false", info.IsDepth() ? "true" : "false");
			line += fmt::format(
			    "\"key\":{{\"address\":{},\"size\":{},\"stencil_address\":{},\"stencil_size\":{},\"meta_kind\":{},"
			    "\"meta_address\":{},\"meta_size\":{},\"pixel_format\":{},\"pixel_format_name\":\"{}\",\"guest_format\":{},"
			    "\"type\":{},\"width\":{},\"height\":{},\"depth\":{},\"levels\":{},\"layers\":{},\"pitch\":{},"
			    "\"bytes_per_block\":{},\"samples\":{},\"tile_mode\":{},\"bgra16\":{},\"tiled_slice_stride\":{},"
			    "\"first_tail_level\":{}}},",
			    Hex(info.data.address), info.data.size, Hex(info.stencil.address), info.stencil.size,
			    static_cast<uint32_t>(info.metadata.kind), Hex(info.metadata.range.address), info.metadata.range.size,
			    static_cast<uint32_t>(info.pixel_format), FormatName(info.pixel_format),
			    static_cast<uint32_t>(info.guest_format), static_cast<uint32_t>(info.type), info.extent.width,
			    info.extent.height, info.extent.depth, info.resources.levels, info.resources.layers, info.pitch,
			    info.bytes_per_block, info.samples, static_cast<uint32_t>(info.tile_mode), info.bgra16 ? "true" : "false",
			    info.tiled_slice_stride, info.first_tail_level);
			line += fmt::format(
			    "\"backing\":{{\"format\":{},\"format_name\":\"{}\",\"image_type\":{},\"width\":{},\"height\":{},"
			    "\"depth\":{},\"levels\":{},\"layers\":{},\"samples\":{}}},\"subresources\":[",
			    static_cast<uint32_t>(b.format), FormatName(b.format), static_cast<uint32_t>(b.image_type), b.extent.width,
			    b.extent.height, b.extent.depth, b.mip_levels, b.layers, b.samples);
			for (size_t i = 0; i < subs.size(); i++) {
				const auto& r = results[i];
				const auto& l = r.layout;
				line += fmt::format(
				    "{}{{\"aspect\":\"{}\",\"level\":{},\"base_layer\":0,\"layers\":{},\"width\":{},\"height\":{},"
				    "\"depth\":{},\"texel_bytes\":{},\"block_w\":{},\"block_h\":{},\"row_bytes\":{},\"raw_bytes\":{}",
				    i ? "," : "", AspectName(subs[i].first), subs[i].second, l.layers, l.width, l.height, l.depth,
				    l.texel_bytes, l.block_w, l.block_h, l.row_bytes, l.raw_bytes);
				if (r.offset != UINT64_MAX) {
					line += fmt::format(",\"offset\":{},\"packed_bytes\":{},\"xxh3\":\"{:016x}\"", r.offset, r.packed, r.hash);
				}
				line += fmt::format(",\"status\":\"{}\"}}", r.status);
			}
			line += "]}\n";
			std::fwrite(line.data(), 1, line.size(), index);
		}
	}
	std::fclose(index);
	data.Close();
	std::string skipped_text = "{";
	for (const auto& [why, count]: skipped_by) {
		skipped_text += fmt::format("{}\"{}\":{}", skipped_text.size() > 1 ? "," : "", why, count);
	}
	skipped_text += "}";
	const auto summary = fmt::format(
	    "{{\"format\":\"kyty-psvi-gold-state\",\"format_version\":{},\"kyty_commit\":\"{}\",\"mode\":\"{}\","
	    "\"images_in_cache\":{},\"images_written\":{},\"subresources\":{},\"raw_bytes\":{},\"packed_bytes\":{},"
	    "\"skipped_subresources\":{},\"skipped_by\":{},\"buffer_flush\":{},\"seconds\":{:.2f}}}\n",
	    FormatVersion, KYTY_GIT_HASH, mode, images, selected_images, subresources, raw, packed, skipped, skipped_text,
	    g.buffer_flush, NowS() - started);
	if (FILE* file = std::fopen((g.dir / "gpu-state" / "summary.json").string().c_str(), "wb")) {
		std::fwrite(summary.data(), 1, summary.size(), file);
		std::fclose(file);
	}
	std::printf("[psvi-gold] gpu-state: %" PRIu64 " of %" PRIu64 " cached images, %" PRIu64
	            " subresources, %.1f MiB raw, %.1f MiB written, %" PRIu64 " subresources skipped, %.1f s; "
	            "process RSS %.0f MiB before, at most %.0f MiB during (sampled), %.0f MiB after\n",
	            selected_images, images, subresources, static_cast<double>(raw) / (1u << 20u),
	            static_cast<double>(packed) / (1u << 20u), skipped, NowS() - started,
	            static_cast<double>(rss_before) / 1024.0, static_cast<double>(rss_max) / 1024.0,
	            static_cast<double>(RssKiB()) / 1024.0);
	std::fflush(stdout);
}

} // namespace

bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PSVI_GOLD");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

void NoteBufferFlush(uint64_t buffers, uint64_t bytes, uint64_t pages_written, uint64_t pages_cpu,
                     uint64_t pages_overlap, double seconds) {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	g.buffer_flush = fmt::format("{{\"buffers\":{},\"bytes_compared\":{},\"pages_written\":{},\"pages_cpu_kept\":{},"
	                             "\"pages_overlap\":{},\"seconds\":{:.2f}}}",
	                             buffers, bytes, pages_written, pages_cpu, pages_overlap, seconds);
}

void CaptureStart(const std::filesystem::path& directory, uint64_t frames, bool live_capture) {
	if (!Enabled()) return;
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (Window() || g.frames != 0) return; // once per process
	g.dir    = directory;
	g.frames = std::max<uint64_t>(1, frames);
	g.selection.Parse(std::getenv("KYTY_PSVI_GOLD_PASSES"));
	g.cap_bytes = EnvNumber("KYTY_PSVI_GOLD_MAX_MB", 12000) << 20u;
	WriteGpuState(g);
	std::filesystem::create_directories(g.dir / "golden");
	g.index = std::fopen((g.dir / "golden" / "passes.jsonl").string().c_str(), "wb");
	if (!g.data.Open(g.dir / "golden" / "data.bin") || g.index == nullptr) {
		std::printf("[psvi-gold] cannot create golden files in %s\n", g.dir.string().c_str());
		std::fflush(stdout);
		return;
	}
	g.opened_at = NowS();
	g.sp_seen   = 0; // a replay, too, issues the capture's start point first
	g.live      = live_capture;
	PsviOracle::SetWindow(true);
	Detail::g_window.store(true, std::memory_order_relaxed);
	StartPass(g, -1, 0, {});
	std::printf("[psvi-gold] window open for %" PRIu64 " frames, passes %s, cap %" PRIu64 " MiB\n", g.frames,
	            g.selection.text.c_str(), g.cap_bytes >> 20u);
	std::fflush(stdout);
}

void CaptureEnd() {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (Window()) CloseWindow(g, "capture_end");
}

void Targets(const DrawTargets& targets) {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (!Window()) return;
	std::vector<TargetRef> refs;
	refs.reserve(targets.color_count + 2);
	std::vector<uint64_t> words;
	words.reserve(8 * (targets.color_count + 1));
	for (uint32_t i = 0; i < targets.color_count && i < RENDER_COLOR_ATTACHMENTS_MAX; i++) {
		TargetRef t;
		FillColor(t, targets.colors[i]);
		words.insert(words.end(), {1u, t.slot, t.guest_address, static_cast<uint64_t>(t.view_format),
		                           (uint64_t {t.guest_width} << 32u) | t.guest_height, t.level, t.base_layer, t.layers});
		refs.push_back(t);
	}
	const auto& d = targets.depth;
	if (d.image_id) {
		TargetRef t;
		FillDepth(t, d, vk::ImageAspectFlagBits::eDepth);
		words.insert(words.end(), {2u, t.stencil_address, t.guest_address, static_cast<uint64_t>(t.view_format),
		                           (uint64_t {t.guest_width} << 32u) | t.guest_height, t.level, t.base_layer, t.layers});
		refs.push_back(t);
	}
	const auto signature = words.empty() ? 0 : XXH3_64bits(words.data(), words.size() * sizeof(uint64_t));
	// Images by their current identity (a target can be replaced by an image of the same shape).
	auto* renderer = AgcRenderer();
	if (renderer != nullptr) {
		auto& cache = renderer->GetTextureCache();
		for (auto& t: refs) {
			const auto* image = cache.GoldImage(t.id, UINT64_MAX);
			t.serial          = image != nullptr ? image->serial : 0;
		}
		// Depth images with a stencil aspect: the stencil plane too.
		if (d.image_id) {
			const auto* image = cache.GoldImage(d.image_id, UINT64_MAX);
			if (image != nullptr && (ImageAspectMask(image->backing.format) & vk::ImageAspectFlagBits::eStencil)) {
				TargetRef t = refs.back();
				t.role      = "stencil";
				t.aspect    = vk::ImageAspectFlagBits::eStencil;
				refs.push_back(t);
			}
		}
	}
	if (g.pass.started && signature == g.pass.signature) {
		g.pass.targets = std::move(refs);
		return;
	}
	const auto op = NextOp();
	ClosePass(g, "targets");
	StartPass(g, op == UINT64_MAX ? -1 : static_cast<int64_t>(op), signature, std::move(refs));
}

void SuspendPointBegin() {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (!Window()) return;
	g.sp_seen++;
	if (g.sp_seen == 1) {
		// The capture's start point: not a frame boundary of the captured frames, and not in the dump.
		const auto ops        = NextOp();
		g.ops_before_start_sp = ops == UINT64_MAX ? 0 : ops;
		g.oracle_reopen       = true;
		PsviOracle::SetWindow(false);
		return;
	}
	g.sp_seen--; // the pass belongs to the frame the point ends
	ClosePass(g, "suspend");
	g.sp_seen++;
	if (g.sp_seen >= g.frames + 1) {
		CloseWindow(g, "window_end");
	}
}

void SuspendPointEnd() {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (g.oracle_reopen) {
		g.oracle_reopen = false;
		PsviOracle::SetWindow(true);
	}
	if (!Window()) return;
	if (!g.pass.started) {
		g.frame_pass = 0;
		StartPass(g, -1, 0, {});
	} else if (g.sp_seen == 1) {
		g.frame_pass = 0;
	}
}

void Flip(int handle, int index) {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (!Window()) return;
	auto previous = g.pass;
	ClosePass(g, "flip");
	auto* renderer = AgcRenderer();
	ImageInfo info {};
	std::vector<TargetRef> refs;
	if (renderer != nullptr && VideoOut::VideoOutBufferImage(handle, index, &info)) {
		Common::LockGuard       lock_renderer(renderer->GetMutex());
		auto&                   cache = renderer->GetTextureCache();
		TextureCache::ImageDesc desc {};
		desc.info                  = info;
		desc.view_info.format      = info.pixel_format;
		desc.view_info.type        = vk::ImageViewType::e2D;
		desc.view_info.aspect      = vk::ImageAspectFlagBits::eColor;
		desc.view_info.base_level  = 0;
		desc.view_info.level_count = 1;
		desc.view_info.base_layer  = 0;
		desc.view_info.layer_count = 1;
		desc.view_info.usage       = vk::ImageUsageFlagBits::eTransferSrc;
		desc.type                  = TextureCache::BindingType::VideoOut;
		const auto id              = cache.FindImage(desc);
		cache.UpdateImage(id);
		TargetRef t;
		t.role          = "display";
		t.slot          = static_cast<uint32_t>(index);
		t.id            = id;
		const auto* image = cache.GoldImage(id, UINT64_MAX);
		t.serial        = image != nullptr ? image->serial : 0;
		t.guest_address = info.data.address;
		t.guest_format  = static_cast<uint32_t>(info.guest_format);
		t.view_format   = info.pixel_format;
		t.guest_width   = info.extent.width;
		t.guest_height  = info.extent.height;
		refs.push_back(t);
	}
	const uint64_t number = g.pass_number++;
	const auto     list   = ReadTargets(g, refs, true, true);
	const auto     op     = NextOp();
	const auto     line   = fmt::format(
        "{{\"pass\":{},\"frame\":{},\"frame_pass\":{},\"kind\":\"flip\",\"first_op\":{},\"last_op\":{},\"opening_op\":-1,"
        "\"end\":\"flip\",\"selected\":true,\"signature\":\"{:016x}\",\"handle\":{},\"index\":{},\"flip\":{},\"targets\":{}}}",
        number, Frame(g), g.frame_pass++, OpText(op), op == UINT64_MAX ? "-1" : std::to_string(static_cast<int64_t>(op) - 1),
        0, handle, index, g.flips, list);
	g.flips++;
	WriteIndexLine(g, line);
	g.final_entry = line;
	// The pass goes on with the same targets after the flip.
	StartPass(g, -1, previous.signature, previous.targets);
}

void CpuFlip() {
	auto&            g = G();
	std::scoped_lock lock(g.mutex);
	if (!Window()) return;
	auto previous = g.pass;
	ClosePass(g, "flip");
	g.flips++;
	StartPass(g, -1, previous.signature, previous.targets);
}

} // namespace Libs::Graphics::PsviGold
