#include "graphics/frameCapture.h"
#include "graphics/psviGold.h"

#include "common/common.h"
#include "common/compilePause.h"
#include "common/cpuReplay.h"
#include "common/perfSummary.h"
#include "common/threads.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/timer.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/shader.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "libs/agc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fmt/format.h>
#include <xxhash.h>
#include <zstd.h>

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <linux/fs.h> // PAGEMAP_SCAN, when the headers are new enough
#endif
#include <sys/uio.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace Libs::Graphics::FrameCapture {

namespace {

namespace Memory = LibKernel::Memory;

// 2: memory records carry the packets each queue had executed (Wait::kind Packets).
constexpr uint32_t CaptureVersion = 2;
constexpr uint64_t PageBytes      = 4096;
constexpr uint64_t ChunkBytes     = uint64_t {1} << 20u;
constexpr int      ZstdLevel      = 1;
// GuestGpu queue ids: 0 graphics, 1 + n compute queue 0x20 + n.
constexpr uint32_t ComputeQueueBase = 0x20;

enum class CallKind : uint32_t {
	Memory = 1,
	Submit,
	ReleaseRewind,
	SuspendPoint,
	VideoOut,
	FrameEnd,
	Start,
	End,
	Shader, // a shader mapping: address, type, user data, input semantics, count, size, scratch
};

constexpr uint32_t CallMagic = 0x4c41434b; // "KCAL"

#pragma pack(push, 1)
struct CallHeader {
	uint32_t magic;
	uint32_t kind;
	uint64_t ordinal;
	uint64_t time_ns;
	uint32_t arg_count;
	uint32_t wait_count;
	uint64_t blob_raw;
	uint64_t blob_packed;
};
struct Wait {
	enum Kind : uint32_t { Submissions = 0, Packets = 1 };
	uint32_t queue;
	uint32_t kind;
	uint64_t completed; // Submissions completed or packets executed since the capture started.
};
struct ChunkHeader {
	uint64_t address;
	uint32_t raw;
	uint32_t packed; // 0: all zero
};
struct PageHeader {
	uint64_t address;
	uint32_t bytes;
	uint32_t reserved;
};
#pragma pack(pop)

struct Call {
	CallKind             kind = CallKind::End;
	uint64_t             blob_raw = 0; // replay: blob holds the packed bytes until used
	uint64_t             ordinal = 0;
	uint64_t             time_ns = 0;
	std::vector<int64_t> args;
	std::vector<Wait>    waits;
	std::vector<uint8_t> blob;
};

[[noreturn]] void Fatal(const std::string& reason) {
	std::fprintf(stderr, "[replay] failed: %s\n", reason.c_str());
	std::fflush(stdout);
	std::fflush(stderr);
	std::quick_exit(1);
}

std::vector<uint8_t> Pack(std::span<const uint8_t> raw) {
	std::vector<uint8_t> packed(ZSTD_compressBound(raw.size()));
	const auto           size = ZSTD_compress(packed.data(), packed.size(), raw.data(), raw.size(), ZstdLevel);
	EXIT_IF(ZSTD_isError(size) != 0u);
	packed.resize(size);
	return packed;
}

void Unpack(std::span<const uint8_t> packed, std::span<uint8_t> raw) {
	const auto size = ZSTD_decompress(raw.data(), raw.size(), packed.data(), packed.size());
	if (ZSTD_isError(size) != 0u || size != raw.size()) {
		Fatal("corrupt compressed data");
	}
}

bool AllZero(std::span<const uint8_t> bytes) {
	// Compared with itself shifted by one: all bytes equal the first, which is zero.
	return bytes.empty() ||
	       (bytes[0] == 0 && std::memcmp(bytes.data(), bytes.data() + 1, bytes.size() - 1) == 0);
}

// A JSON string literal of text (Windows paths have backslashes).
std::string JsonString(std::string_view text) {
	std::string out = "\"";
	for (const char c: text) {
		if (c == '"' || c == '\\') {
			out += '\\';
			out += c;
		} else if (static_cast<unsigned char>(c) < 0x20) {
			out += fmt::format("\\u{:04x}", static_cast<unsigned char>(c));
		} else {
			out += c;
		}
	}
	return out + "\"";
}

// The image a video out port shows (RGBA8), read back from the GPU; defined with the replay.
bool ReadDisplay(int handle, std::vector<uint8_t>& rgba, uint32_t& width, uint32_t& height);

// An RGBA8 image as <name>.png and, with raw, <name>.rgba (the pixels, row by row).
bool WriteImage(const std::filesystem::path& directory, const char* name,
                const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height,
                bool raw_too = true) {
	const auto png = (directory / (std::string(name) + ".png")).string();
	const bool ok  = stbi_write_png(png.c_str(), static_cast<int>(width), static_cast<int>(height),
	                                4, rgba.data(), static_cast<int>(width * 4)) != 0;
	if (!raw_too) return ok;
	std::ofstream raw(directory / (std::string(name) + ".rgba"), std::ios::binary);
	raw.write(reinterpret_cast<const char*>(rgba.data()),
	          static_cast<std::streamsize>(rgba.size()));
	return ok && static_cast<bool>(raw);
}

// How far a replayed image is from the game's (after AnyPS5 tools/frame_replay_compare.py): the
// share of identical pixels, the largest and mean channel difference and the PSNR over RGB.
// Effects that depend on timing (temporal antialiasing, particles) differ between runs, so a
// replay matches the game visually rather than exactly.
struct ImageMatch {
	double   identical = 0.0; // share of pixels with all of R, G and B equal
	uint32_t max_diff  = 0;
	double   mean_diff = 0.0;
	double   psnr      = 0.0; // dB over RGB; infinite (reported as null) when identical
};

ImageMatch CompareImages(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                         std::vector<uint8_t>* diff) {
	ImageMatch match;
	const auto pixels = std::min(a.size(), b.size()) / 4;
	if (pixels == 0) return match;
	uint64_t same = 0;
	uint64_t sum  = 0;
	double   sq   = 0.0;
	if (diff != nullptr) diff->assign(pixels * 4, 0);
	for (uint64_t pixel = 0; pixel < pixels; pixel++) {
		uint32_t largest = 0;
		for (uint32_t channel = 0; channel < 3; channel++) {
			const auto d = static_cast<uint32_t>(
			    std::abs(int {a[pixel * 4 + channel]} - int {b[pixel * 4 + channel]}));
			largest = std::max(largest, d);
			sum += d;
			sq += static_cast<double>(d) * d;
		}
		match.max_diff = std::max(match.max_diff, largest);
		if (largest == 0) same++;
		if (diff != nullptr) {
			// Differences in red, scaled up so that small ones show; the rest dimmed grey.
			auto*      out = diff->data() + pixel * 4;
			const auto grey =
			    static_cast<uint8_t>((a[pixel * 4] + a[pixel * 4 + 1] + a[pixel * 4 + 2]) / 12);
			out[0] = largest != 0 ? static_cast<uint8_t>(std::min(255u, 64u + largest * 8u)) : grey;
			out[1] = largest != 0 ? 0 : grey;
			out[2] = largest != 0 ? 0 : grey;
			out[3] = 255;
		}
	}
	match.identical = static_cast<double>(same) / static_cast<double>(pixels);
	match.mean_diff = static_cast<double>(sum) / static_cast<double>(pixels * 3);
	const auto mse  = sq / static_cast<double>(pixels * 3);
	match.psnr      = mse > 0.0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : INFINITY;
	return match;
}

// Frame times of a pass and of the passes after the first, which compile nothing the first did
// not: the median and spread are what an A/B comparison of two builds should use.
struct FrameStats {
	size_t count  = 0;
	double median = 0.0;
	double mean   = 0.0;
	double p95    = 0.0;
	double min    = 0.0;
	double max    = 0.0;
	double stdev  = 0.0;
};

FrameStats Stats(std::vector<double> values) {
	FrameStats stats;
	stats.count = values.size();
	if (values.empty()) return stats;
	std::sort(values.begin(), values.end());
	const auto at = [&](double q) {
		const auto index = q * static_cast<double>(values.size() - 1);
		const auto low   = static_cast<size_t>(index);
		const auto high  = std::min(low + 1, values.size() - 1);
		return values[low] + (values[high] - values[low]) * (index - static_cast<double>(low));
	};
	stats.median = at(0.5);
	stats.p95    = at(0.95);
	stats.min    = values.front();
	stats.max    = values.back();
	double sum   = 0.0;
	for (const auto value: values)
		sum += value;
	stats.mean = sum / static_cast<double>(values.size());
	double sq  = 0.0;
	for (const auto value: values)
		sq += (value - stats.mean) * (value - stats.mean);
	stats.stdev = values.size() > 1 ? std::sqrt(sq / static_cast<double>(values.size() - 1)) : 0.0;
	return stats;
}

std::string StatsJson(const FrameStats& stats) {
	return fmt::format("{{\"count\":{},\"median\":{:.4f},\"mean\":{:.4f},\"p95\":{:.4f},"
	                   "\"min\":{:.4f},\"max\":{:.4f},\"stdev\":{:.4f}}}",
	                   stats.count, stats.median, stats.mean, stats.p95, stats.min, stats.max,
	                   stats.stdev);
}

// Guest memory as the guest wrote it, without faulting on pages the GPU caches protect.
bool ReadGuest(uint64_t address, uint8_t* data, uint64_t size) {
	if (Memory::TryReadBackingUncommitted(address, data, size)) return true;
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
	const iovec local {data, size};
	const iovec remote {reinterpret_cast<void*>(address), size};
	return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(size);
#else
	return false;
#endif
}

uint64_t NowNs() {
	return Common::SteadyNs();
}

std::atomic<uint64_t>& Flips() {
	static std::atomic<uint64_t> flips {0};
	return flips;
}

uint64_t EnvNumber(const char* name, uint64_t fallback) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == '\0') return fallback;
	return std::strtoull(text, nullptr, 0);
}

// KYTY_FRAME_CAPTURE_WHEN=ops:<N>[,frames:<M>][,after:<S>]: the capture starts at the first suspend
// point after the title has rendered at least N draws + dispatches per frame for M consecutive
// frames (default 30) and at least S seconds have passed since the recorder was created. The
// per-frame figure is the PerfSummary draw/dispatch counters (KYTY_PERF_SUMMARY=1 must be set)
// between two flips. Unset: the time / flip trigger (KYTY_FRAME_CAPTURE_AFTER_SECONDS, _AT_FLIP).
class WhenTrigger {
public:
	WhenTrigger() {
		const char* text = std::getenv("KYTY_FRAME_CAPTURE_WHEN");
		if (text == nullptr || *text == '\0') return;
		std::string spec(text);
		size_t      at = 0;
		while (at <= spec.size()) {
			const auto end   = std::min(spec.find(',', at), spec.size());
			const auto item  = spec.substr(at, end - at);
			const auto colon = item.find(':');
			if (colon != std::string::npos) {
				const auto key   = item.substr(0, colon);
				const auto value = std::strtoull(item.c_str() + colon + 1, nullptr, 0);
				if (key == "ops") m_ops = value;
				if (key == "frames") m_frames = std::max<uint64_t>(1, value);
				if (key == "after") m_after_ns = value * 1000000000ull;
			}
			at = end + 1;
		}
		m_on = m_ops != 0;
		if (!m_on) {
			std::fprintf(stderr, "[frame-capture] KYTY_FRAME_CAPTURE_WHEN=%s: no ops:<N>, ignored\n", text);
			return;
		}
		std::fprintf(stderr,
		             "[frame-capture] trigger: >= %" PRIu64 " draws+dispatches per frame for %" PRIu64
		             " consecutive frames, after %" PRIu64 " s%s\n",
		             m_ops, m_frames, m_after_ns / 1000000000ull,
		             Common::PerfSummary::Enabled() ? "" : " (KYTY_PERF_SUMMARY is off: counters may stay 0)");
	}

	[[nodiscard]] bool On() const { return m_on; }
	[[nodiscard]] uint64_t AfterNs() const { return m_after_ns; }
	[[nodiscard]] bool Met() const { return m_met.load(std::memory_order_acquire); }

	// At every flip (any thread): the ops of the frame that just ended.
	void OnFlip(uint64_t flip) {
		if (!m_on || Met()) return;
		namespace Perf = Common::PerfSummary;
		const auto      total = Perf::Value(Perf::Counter::Draws) + Perf::Value(Perf::Counter::Dispatches);
		std::lock_guard lock(m_mutex);
		const auto      ops = total - m_last_total;
		m_last_total        = total;
		if (!m_primed) { // the first flip seen: the counters held everything since the start
			m_primed = true;
			return;
		}
		if (ops >= m_ops) {
			m_run++;
			m_run_ops += ops;
		} else {
			m_run     = 0;
			m_run_ops = 0;
		}
		if (m_run >= m_frames) {
			m_met_flip = flip;
			m_met_ops  = ops;
			m_met_mean = static_cast<double>(m_run_ops) / static_cast<double>(m_run);
			m_met.store(true, std::memory_order_release);
		}
	}

	// Once, when the capture fires: the moment and the op rate.
	void Report(uint64_t seconds_ns, uint64_t flips) {
		std::lock_guard lock(m_mutex);
		std::fprintf(stderr,
		             "[frame-capture] trigger fired at t=%.1f s, flip %" PRIu64 ": ops condition met at flip %" PRIu64
		             " (last frame %" PRIu64 " ops, mean %.0f ops/frame over %" PRIu64 " frames)\n",
		             static_cast<double>(seconds_ns) / 1e9, flips, m_met_flip, m_met_ops, m_met_mean, m_run);
	}

private:
	bool              m_on       = false;
	uint64_t          m_ops      = 0;
	uint64_t          m_frames   = 30;
	uint64_t          m_after_ns = 0;
	std::mutex        m_mutex;
	bool              m_primed     = false;
	uint64_t          m_last_total = 0;
	uint64_t          m_run        = 0;
	uint64_t          m_run_ops    = 0;
	uint64_t          m_met_flip   = 0;
	uint64_t          m_met_ops    = 0;
	double            m_met_mean   = 0.0;
	std::atomic<bool> m_met {false};
};

WhenTrigger& When() {
	static WhenTrigger trigger;
	return trigger;
}

GuestGpu& Gpu() {
	auto* renderer = AgcRenderer();
	EXIT_IF(renderer == nullptr);
	return renderer->GetGpu();
}

uint32_t PacingQueue(uint32_t queue) {
	return queue == 0 ? 0u : 1u + (queue - ComputeQueueBase);
}

Call ShaderCall(uint64_t address, const ShaderMappedData& data) {
	Call call;
	call.kind = CallKind::Shader;
	call.args = {static_cast<int64_t>(address),
	             static_cast<int64_t>(data.type),
	             static_cast<int64_t>(reinterpret_cast<uintptr_t>(data.user_data)),
	             static_cast<int64_t>(reinterpret_cast<uintptr_t>(data.input_semantics)),
	             static_cast<int64_t>(data.num_input_semantics),
	             static_cast<int64_t>(data.code_size_bytes),
	             static_cast<int64_t>(data.scratch_size_dwords)};
	return call;
}

// The shaders the guest has mapped so far, kept from the start of the run for a later capture.
struct MappedShaders {
	std::mutex                                         mutex;
	std::map<uint64_t, std::array<int64_t, 7>> shaders;
};

MappedShaders& Mapped() {
	static MappedShaders mapped;
	return mapped;
}

// Which pages were written since the capture started, from the kernel's soft-dirty bits (Linux:
// /proc/self/clear_refs and pagemap). They are cleared once, before the snapshot, and only read
// afterwards, so no write is lost between a read and a clear; the recorder compares the hashes of
// the pages ever marked. Without it (other hosts, or a kernel without CONFIG_MEM_SOFT_DIRTY)
// every page of every writable range is hashed for every call, which takes about a second per
// call for GTA VI's 12 GiB.
class SoftDirty {
public:
	~SoftDirty() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
		if (m_pagemap >= 0) close(m_pagemap);
#endif
	}

	bool Start() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
		if (EnvNumber("KYTY_FRAME_CAPTURE_SOFT_DIRTY", 1) == 0) return false;
		m_pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
		if (m_pagemap < 0) return false;
		// A page of our own tells whether the bits work here: clear after clearing, set by a write.
		auto* probe = static_cast<volatile uint8_t*>(
		    mmap(nullptr, PageBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
		if (probe == MAP_FAILED) return false;
		probe[0] = 1;
		bool works = Clear();
		const auto address = reinterpret_cast<uint64_t>(probe);
		uint64_t   entry   = 0;
		works = works && Read(address, 1, &entry) && !Dirty(entry);
		probe[0] = 2;
		works = works && Read(address, 1, &entry) && Dirty(entry);
		// The run scan must see the same: the page dirty now, and nothing after a clear.
		m_scan = works && EnvNumber("KYTY_FRAME_CAPTURE_PAGEMAP_SCAN", 1) != 0;
		if (m_scan) {
			uint64_t seen = 0;
			m_scan = ForDirty(address, 1, [&](uint64_t) { seen++; }) && seen == 1;
			if (m_scan) {
				works = Clear();
				seen  = 0;
				m_scan = works && ForDirty(address, 1, [&](uint64_t) { seen++; }) && seen == 0;
			}
		}
		munmap(const_cast<uint8_t*>(probe), PageBytes);
		// Clear() above ran again after the probe write; the snapshot follows it, so nothing is lost.
		return works;
#else
		return false;
#endif
	}

	// The pagemap entries of `pages` pages from `address`.
	bool Read(uint64_t address, uint64_t pages, uint64_t* entries) const {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
		const auto bytes = static_cast<ssize_t>(pages * sizeof(uint64_t));
		return pread(m_pagemap, entries, static_cast<size_t>(bytes),
		             static_cast<off_t>(address / PageBytes * sizeof(uint64_t))) == bytes;
#else
		static_cast<void>(address), static_cast<void>(pages), static_cast<void>(entries);
		return false;
#endif
	}

	static bool Dirty(uint64_t entry) { return ((entry >> 55u) & 1u) != 0; }

	// PAGEMAP_SCAN (Linux 6.7+) answers with the runs of soft-dirty pages instead of a word per
	// page; Start() checks it gives the same answer as the pagemap reads on its probe page.
	[[nodiscard]] bool Scanning() const { return m_scan; }

	// Calls mark(i) for each page i in [0, pages) from `address` whose soft-dirty bit is set.
	template <typename Mark>
	bool ForDirty(uint64_t address, uint64_t pages, Mark&& mark) const {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
#ifdef PAGEMAP_SCAN
		if (m_scan) {
			std::array<page_region, 64> regions {};
			const uint64_t              end   = address + pages * PageBytes;
			uint64_t                    start = address;
			while (start < end) {
				pm_scan_arg arg {};
				arg.size          = sizeof(arg);
				arg.start         = start;
				arg.end           = end;
				arg.vec           = reinterpret_cast<uint64_t>(regions.data());
				arg.vec_len       = regions.size();
				arg.category_mask = PAGE_IS_SOFT_DIRTY;
				arg.return_mask   = PAGE_IS_SOFT_DIRTY;
				const auto found  = ioctl(m_pagemap, PAGEMAP_SCAN, &arg);
				if (found < 0) return false;
				for (long i = 0; i < found; i++) {
					const auto first = std::max<uint64_t>(regions[i].start, address);
					const auto last  = std::min<uint64_t>(regions[i].end, end);
					for (auto at = first; at < last; at += PageBytes) mark((at - address) / PageBytes);
				}
				if (arg.walk_end <= start) return found >= 0 && static_cast<size_t>(found) < regions.size();
				start = arg.walk_end;
			}
			return true;
		}
#endif
		std::array<uint64_t, ChunkBytes / PageBytes> entries;
		for (uint64_t first = 0; first < pages; first += entries.size()) {
			const auto count = std::min<uint64_t>(entries.size(), pages - first);
			if (!Read(address + first * PageBytes, count, entries.data())) return false;
			for (uint64_t page = 0; page < count; page++) {
				if (Dirty(entries[page])) mark(first + page);
			}
		}
		return true;
#else
		static_cast<void>(address), static_cast<void>(pages), static_cast<void>(mark);
		return false;
#endif
	}

	static bool Clear() {
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX && !defined(__APPLE__)
		const int file = open("/proc/self/clear_refs", O_WRONLY | O_CLOEXEC);
		if (file < 0) return false;
		const bool cleared = write(file, "4", 1) == 1;
		close(file);
		return cleared;
#else
		return false;
#endif
	}

private:
	int  m_pagemap = -1;
	bool m_scan    = false;
};

class Recorder {
public:
	Recorder(std::filesystem::path directory, uint64_t at_flip, uint64_t after_seconds,
	         uint64_t frames)
	    : m_directory(std::move(directory)), m_at_flip(at_flip),
	      m_after_ns(after_seconds * 1000000000ull), m_frames(frames), m_created(NowNs()) {}

	void Record(Call call) {
		const auto      entered = NowNs();
		std::lock_guard lock(m_mutex);
		if (m_state == State::Done) return;
		const auto locked = NowNs();
		// The main port (bus type 0), whose image the capture keeps as the replay's reference.
		if (call.kind == CallKind::VideoOut && call.args.size() >= 4 &&
		    static_cast<VideoOutCallKind>(call.args[0]) == VideoOutCallKind::Open &&
		    call.args[1] == 0 && m_main_handle < 0) {
			m_main_handle = static_cast<int>(call.args[3]);
		}
		auto flips       = Flips().load(std::memory_order_acquire);
		bool started_now = false;
		// The shaders mapped before the capture are written when it starts.
		if (m_state == State::Waiting && call.kind == CallKind::Shader) return;
		if (m_state == State::Waiting) {
			// Video out set-up before the capture is replayed first; earlier flips are not.
			if (call.kind == CallKind::VideoOut &&
			    static_cast<VideoOutCallKind>(call.args[0]) != VideoOutCallKind::SubmitFlip) {
				m_prologue.push_back(call);
			}
			if (When().On()) {
				if (!When().Met() || NowNs() - m_created < When().AfterNs()) return;
			} else if (flips < m_at_flip || NowNs() - m_created < m_after_ns) {
				return;
			}
			// A capture begins and ends at the guest's suspend point, its frame boundary, and
			// first lets the GPU finish what it has: commands still running at the start are not
			// in the capture, and neither is what they leave in GPU memory for the next frame
			// (the guest prepares a frame while the GPU still renders the one before). A title
			// without suspend points starts after KYTY_FRAME_CAPTURE_BOUNDARY_CALLS calls
			// (default 20000) and ends by flips.
			const bool boundary = call.kind == CallKind::SuspendPoint;
			if (!boundary &&
			    ++m_busy_calls < EnvNumber("KYTY_FRAME_CAPTURE_BOUNDARY_CALLS", 20000)) {
				return;
			}
			m_by_points = boundary;
			if (boundary) {
				DrainGpu();
				flips = Flips().load(std::memory_order_acquire); // the drained frame's flip
			}
			if (When().On()) When().Report(NowNs() - m_created, flips);
			if (!Start(flips)) return;
			started_now = true;
			if (call.kind == CallKind::VideoOut &&
			    static_cast<VideoOutCallKind>(call.args[0]) != VideoOutCallKind::SubmitFlip) {
				return; // written with the prologue
			}
		}
		const Common::CompilePause::Scope hold;
		if (!started_now) {
			m_timing.calls++;
			m_timing.lock_ns += locked - entered;
		}
		while (m_marked_flips < flips) {
			Call marker;
			marker.kind = CallKind::FrameEnd;
			marker.args = {static_cast<int64_t>(++m_marked_flips)};
			if (!Write(std::move(marker))) return;
		}
		if (m_by_points) {
			if (call.kind == CallKind::SuspendPoint && !started_now && ++m_points >= m_frames) {
				// What the guest wrote since the last call belongs to the recorded frames.
				bool recorded = false;
				SyncDelta(recorded);
				if (recorded) Finish();
				return;
			}
		} else if (flips >= m_start_flips + m_frames) {
			Finish();
			return;
		}
		// Sampled before the memory is read: the GPU was at least this far when the guest had
		// made the writes the record holds, so the replay may apply them once it is too.
		// Between two packets of the GPU, so the record holds exactly what the GPU had written
		// when it stood at these packets, and the replay can hold it there.
		bool recorded = false;
		SyncDelta(recorded);
		if (recorded) {
			const auto writing = NowNs();
			Write(std::move(call));
			m_timing.write_ns += NowNs() - writing;
		}
		m_timing.call_ns += NowNs() - locked;
		if (m_timing.calls % 200 == 0) ReportTiming("so far");
	}

private:
	enum class State { Waiting, Recording, Done };

	// Delta on the GPU thread between two packets; the time until it runs there is the wait.
	void SyncDelta(bool& recorded) {
		// On this thread, not the GPU thread (the range list takes the memory state lock): what the
		// guest mapped before this call is followed from this call's memory record on.
		UpdateMappings();
		const auto requested = NowNs();
		uint64_t   began     = 0;
		Gpu().SendCommandSync([&] {
			began    = NowNs();
			recorded = Delta(Progress());
		});
		m_timing.sync_ns += began - requested;
	}

	// The guest keeps mapping and unmapping memory while the capture runs (a streamer maps new pages,
	// fills them and points descriptors at them). When the range list changed since the last call:
	// ranges no longer mapped stop being followed (the still-mapped parts of a partly unmapped one
	// keep their state), and every mapped byte not followed yet becomes a new range whose pages all
	// count as written, so this call's memory record holds its non-zero pages before the call (and
	// later writes are compared every call). Pages that held captured bytes before (a re-map) start
	// from a hash no content has, so zero pages are recorded there too. New ranges without CPU write
	// access are compared at this call only (the GPU's later writes are replayed, as for the ranges
	// at the start). Parts never seen before go into ranges.bin and snapshot.bin at the end.
	void UpdateMappings() {
		if (!m_follow_maps) return;
		const auto generation = Memory::CaptureRangesGeneration();
		if (generation == m_generation) return;
		const auto started = NowNs();
		m_generation       = generation;
		m_map.checks++;
		auto now = Memory::CaptureRanges();
		if (now.size() == m_last_now.size() &&
		    (now.empty() ||
		     std::memcmp(now.data(), m_last_now.data(), now.size() * sizeof(Memory::CaptureRange)) == 0)) {
			m_map.ns += NowNs() - started;
			return;
		}
		m_map.changes++;
		// The entries that differ from the last list (a changed entry counts as removed and added).
		std::vector<const Memory::CaptureRange*>   added;
		std::vector<std::pair<uint64_t, uint64_t>> removed;
		for (size_t i = 0, j = 0; i < now.size() || j < m_last_now.size();) {
			const auto& last = m_last_now;
			if (j == last.size() || (i < now.size() && now[i].start < last[j].start)) {
				added.push_back(&now[i++]);
			} else if (i == now.size() || last[j].start < now[i].start) {
				removed.emplace_back(last[j].start, last[j].start + last[j].size);
				j++;
			} else {
				if (std::memcmp(&now[i], &last[j], sizeof(Memory::CaptureRange)) != 0) {
					added.push_back(&now[i]);
					removed.emplace_back(last[j].start, last[j].start + last[j].size);
				}
				i++;
				j++;
			}
		}
		// The parts of [start, end) the new list maps, as maximal runs of adjacent ranges.
		const auto mapped_parts = [&](uint64_t start, uint64_t end, auto&& function) {
			auto it = std::upper_bound(now.begin(), now.end(), start,
			                           [](uint64_t a, const Memory::CaptureRange& r) { return a < r.start; });
			if (it != now.begin() && std::prev(it)->start + std::prev(it)->size > start) --it;
			uint64_t run_start = 0, run_end = 0;
			bool     open = false;
			for (; it != now.end() && it->start < end; ++it) {
				const auto s = std::max(start, it->start);
				const auto e = std::min(end, it->start + it->size);
				if (open && s == run_end) {
					run_end = e;
					continue;
				}
				if (open) function(run_start, run_end);
				run_start = s;
				run_end   = e;
				open      = true;
			}
			if (open) function(run_start, run_end);
		};
		// The followed range holding start, or the first one after it.
		const auto first_active = [&](uint64_t start) {
			auto it = m_active.upper_bound(start);
			if (it != m_active.begin()) {
				const auto previous = std::prev(it);
				if (previous->first + m_ranges[previous->second].info.size > start) it = previous;
			}
			return it;
		};
		// Followed ranges where an entry went away or changed that are no longer wholly mapped:
		// dropped; their still-mapped parts are kept as ranges of their own (same hashes and marks).
		std::vector<uint32_t> lost;
		for (const auto& [start, end]: removed) {
			for (auto it = first_active(start); it != m_active.end() && it->first < end; ++it) {
				const auto& info  = m_ranges[it->second].info;
				bool        whole = false;
				mapped_parts(info.start, info.start + info.size, [&](uint64_t s, uint64_t e) {
					whole = s == info.start && e == info.start + info.size;
				});
				if (!whole) lost.push_back(it->second);
			}
		}
		std::sort(lost.begin(), lost.end());
		lost.erase(std::unique(lost.begin(), lost.end()), lost.end());
		for (const auto index: lost) {
			const auto info = m_ranges[index].info;
			m_active.erase(info.start);
			m_map.dropped++;
			std::vector<std::pair<uint64_t, uint64_t>> keep;
			mapped_parts(info.start, info.start + info.size, [&](uint64_t s, uint64_t e) { keep.emplace_back(s, e); });
			uint64_t kept = 0;
			for (const auto& [s, e]: keep) {
				Range part;
				part.info        = Clip(info, s, e);
				const auto& old  = m_ranges[index];
				part.tracked     = old.tracked;
				part.one_shot    = old.one_shot;
				const auto first = (s - info.start) / PageBytes;
				const auto count = (e - s + PageBytes - 1) / PageBytes;
				if (!old.hashes.empty()) {
					part.hashes.assign(old.hashes.begin() + static_cast<std::ptrdiff_t>(first),
					                   old.hashes.begin() + static_cast<std::ptrdiff_t>(first + count));
				}
				if (!old.written.empty()) {
					part.written.assign(old.written.begin() + static_cast<std::ptrdiff_t>(first),
					                    old.written.begin() + static_cast<std::ptrdiff_t>(first + count));
				}
				const auto part_index = static_cast<uint32_t>(m_ranges.size());
				if (part.one_shot && part.tracked) m_one_shots.push_back(part_index);
				m_active.emplace(s, part_index);
				m_ranges.push_back(std::move(part)); // old is invalid from here
				kept += e - s;
				m_map.split++;
			}
			auto& range   = m_ranges[index];
			range.active  = false;
			range.tracked = false;
			std::vector<uint64_t>().swap(range.hashes);
			std::vector<uint8_t>().swap(range.written);
			m_map.dropped_bytes += info.size - kept;
		}
		// Mapped bytes of new or changed entries that no range follows yet.
		for (const auto* info: added) {
			const auto                                 end = info->start + info->size;
			std::vector<std::pair<uint64_t, uint64_t>> gaps;
			auto                                       at = info->start;
			for (auto it = first_active(at); at < end; ++it) {
				if (it == m_active.end() || it->first >= end) {
					gaps.emplace_back(at, end);
					break;
				}
				if (it->first > at) gaps.emplace_back(at, it->first);
				at = std::max(at, it->first + m_ranges[it->second].info.size);
			}
			for (const auto& [s, e]: gaps) AddRange(Clip(*info, s, e));
		}
		// Physical blocks allocated since: the replay places them before mapping the ranges.
		for (const auto& block: Memory::CapturePhysicalBlocks()) {
			const auto known = m_physical.find(block.start);
			if (known != m_physical.end() && known->second.size == block.size) continue;
			auto merged = block;
			auto it     = m_physical.upper_bound(block.start);
			if (it != m_physical.begin() && std::prev(it)->second.start + std::prev(it)->second.size > block.start) --it;
			bool overlapped = false;
			while (it != m_physical.end() && it->second.start < merged.start + merged.size) {
				const auto end = std::max(merged.start + merged.size, it->second.start + it->second.size);
				if (it->second.start < merged.start) {
					merged.memory_type = it->second.memory_type;
					merged.kind        = it->second.kind;
					merged.start       = it->second.start;
				}
				merged.size = end - merged.start;
				it          = m_physical.erase(it);
				overlapped  = true;
			}
			m_physical.emplace(merged.start, merged);
			(overlapped ? m_map.physical_merged : m_map.physical_added)++;
		}
		m_last_now   = std::move(now);
		m_work_dirty = true;
		m_map.ns += NowNs() - started;
	}

	void AddRange(const Memory::CaptureRange& info) {
		Range range;
		range.info     = info;
		range.tracked  = true;
		range.one_shot = (info.protection & 0x02) == 0;
		const auto pages = (info.size + PageBytes - 1) / PageBytes;
		range.hashes.resize(pages);
		for (uint64_t page = 0; page < pages; page++) {
			range.hashes[page] = ZeroPageHash(std::min(PageBytes, info.size - page * PageBytes));
		}
		// Bytes captured there before (a re-map): no hash matches, so every page is recorded.
		const auto end = info.start + info.size;
		ForCoverParts(m_seen_cover, info.start, end, true, [&](uint64_t s, uint64_t e) {
			for (auto page = (s - info.start) / PageBytes; page < (e - info.start + PageBytes - 1) / PageBytes; page++) {
				range.hashes[page] = ~range.hashes[page];
			}
		});
		ForCoverParts(m_seen_cover, info.start, end, false, [&](uint64_t s, uint64_t e) {
			m_seen.push_back(Clip(info, s, e));
			m_appended.push_back(m_seen.back());
			m_map.unseen_bytes += e - s;
		});
		AddCover(m_seen_cover, info.start, end);
		if (m_soft_dirty) range.written.assign(pages, 1);
		m_map.added++;
		m_map.added_bytes += info.size;
		m_total_bytes += info.size;
		m_active.emplace(info.start, static_cast<uint32_t>(m_ranges.size()));
		if (range.one_shot) m_one_shots.push_back(static_cast<uint32_t>(m_ranges.size()));
		m_ranges.push_back(std::move(range));
	}

	// At the end: ranges.bin lists every range seen (the start's, then the parts of later ones not
	// covered before; none overlap), the physical blocks seen, and snapshot.bin gets all-zero chunks
	// for the added parts (readers treat an address without a chunk as unmapped). Both readers stay
	// as they are: the replay maps every listed range at load and the memory records fill them.
	bool WriteMappingChanges() {
		if (!m_follow_maps || (m_appended.empty() && m_physical.size() == m_physical_at_start &&
		                       m_map.physical_merged == 0)) {
			return true;
		}
		std::sort(m_seen.begin(), m_seen.end(),
		          [](const Memory::CaptureRange& a, const Memory::CaptureRange& b) { return a.start < b.start; });
		std::vector<Memory::CapturePhysical> physical;
		physical.reserve(m_physical.size());
		for (const auto& [start, block]: m_physical) physical.push_back(block);
		{
			std::ofstream out(m_directory / "ranges.bin", std::ios::binary | std::ios::trunc);
			const auto    count  = static_cast<uint32_t>(m_seen.size());
			const auto    pcount = static_cast<uint32_t>(physical.size());
			out.write(reinterpret_cast<const char*>(&count), sizeof(count));
			out.write(reinterpret_cast<const char*>(m_seen.data()),
			          static_cast<std::streamsize>(sizeof(Memory::CaptureRange) * count));
			out.write(reinterpret_cast<const char*>(&pcount), sizeof(pcount));
			out.write(reinterpret_cast<const char*>(physical.data()),
			          static_cast<std::streamsize>(sizeof(Memory::CapturePhysical) * pcount));
			if (!out) return Fail("cannot rewrite ranges.bin");
		}
		std::ofstream snapshot(m_directory / "snapshot.bin", std::ios::binary | std::ios::app);
		for (const auto& info: m_appended) {
			for (uint64_t offset = 0; offset < info.size; offset += ChunkBytes) {
				const ChunkHeader header {info.start + offset,
				                          static_cast<uint32_t>(std::min(ChunkBytes, info.size - offset)), 0};
				snapshot.write(reinterpret_cast<const char*>(&header), sizeof(header));
				m_snapshot_bytes += sizeof(header);
			}
		}
		if (!snapshot) return Fail("cannot append to snapshot.bin");
		return true;
	}

	void ReportMappingChanges() const {
		if (!m_follow_maps) return;
		std::fprintf(stderr,
		             "[frame-capture] mapping changes: %" PRIu64 " list reads, %" PRIu64 " changed; +%" PRIu64
		             " ranges (%.1f MiB, %.1f MiB never mapped before), -%" PRIu64 " ranges (%.1f MiB unmapped), %" PRIu64
		             " kept parts; ranges.bin %" PRIu64 " -> %zu ranges, physical %" PRIu64 " -> %zu blocks (%" PRIu64
		             " merged); %.1f ms\n",
		             m_map.checks, m_map.changes, m_map.added, static_cast<double>(m_map.added_bytes) / (1u << 20u),
		             static_cast<double>(m_map.unseen_bytes) / (1u << 20u), m_map.dropped,
		             static_cast<double>(m_map.dropped_bytes) / (1u << 20u), m_map.split, m_ranges_at_start,
		             m_seen.size(), m_physical_at_start, m_physical.size(), m_map.physical_merged,
		             static_cast<double>(m_map.ns) / 1e6);
	}

	enum ChunkMark : uint8_t { ChunkNone, ChunkSome, ChunkAll };

	// Where the time of the recorded calls goes (KYTY_FRAME_CAPTURE: printed every 200 calls).
	struct Timing {
		uint64_t calls = 0, lock_ns = 0, sync_ns = 0, mark_ns = 0, hash_ns = 0, write_ns = 0, call_ns = 0, pages = 0;
	};
	struct Check {
		uint64_t calls = 0, new_only = 0, old_only = 0;
	};

	struct Range {
		Memory::CaptureRange          info;
		bool                  tracked = false;
		std::vector<uint64_t> hashes;
		std::vector<uint8_t>  written; // soft-dirty: pages written since the start
		// Mapping changes (UpdateMappings): active = still mapped; one_shot = mapped during the
		// recording without CPU write access, compared once (its bytes at that call), then untracked.
		bool active   = true;
		bool one_shot = false;
	};

	// What following the guest's mapping changes did (printed at the end).
	struct MapStats {
		uint64_t checks = 0, changes = 0, added = 0, added_bytes = 0, unseen_bytes = 0, dropped = 0,
		         dropped_bytes = 0, split = 0, physical_added = 0, physical_merged = 0, ns = 0;
	};

	static uint64_t ZeroPageHash(uint64_t bytes) {
		static const std::vector<uint8_t> zero(PageBytes, 0);
		static const uint64_t             full = XXH3_64bits(zero.data(), PageBytes);
		return bytes == PageBytes ? full : XXH3_64bits(zero.data(), bytes);
	}

	// Merged [start, end) intervals, start -> end.
	using Cover = std::map<uint64_t, uint64_t>;

	static void AddCover(Cover& cover, uint64_t start, uint64_t end) {
		auto next = cover.upper_bound(start);
		if (next != cover.begin()) {
			auto previous = std::prev(next);
			if (previous->second >= start) {
				start = previous->first;
				end   = std::max(end, previous->second);
				cover.erase(previous);
			}
		}
		while (next != cover.end() && next->first <= end) {
			end  = std::max(end, next->second);
			next = cover.erase(next);
		}
		cover.emplace(start, end);
	}

	// Calls function(start, end) for each part of [start, end) that cover holds (in == true) or
	// does not hold (in == false), in address order.
	template <typename Function>
	static void ForCoverParts(const Cover& cover, uint64_t start, uint64_t end, bool in, Function&& function) {
		auto it = cover.upper_bound(start);
		if (it != cover.begin() && std::prev(it)->second > start) --it;
		auto at = start;
		for (; it != cover.end() && it->first < end; ++it) {
			const auto s = std::max(at, it->first);
			const auto e = std::min(end, it->second);
			if (!in && at < s) function(at, s);
			if (in && s < e) function(s, e);
			at = std::max(at, e);
		}
		if (!in && at < end) function(at, end);
	}

	// The part [start, end) of a range (the physical offset moves with the start, as the
	// emulator's own range splits do).
	static Memory::CaptureRange Clip(const Memory::CaptureRange& info, uint64_t start, uint64_t end) {
		auto part = info;
		if (info.type == Memory::CaptureRange::Direct) part.offset += start - info.start;
		part.start = start;
		part.size  = end - start;
		return part;
	}

	bool Fail(const char* reason) {
		Stop(reason);
		return false;
	}

	bool Start(uint64_t flips) {
		const Common::CompilePause::Scope hold;
		const auto                        started = NowNs();
		std::filesystem::create_directories(m_directory);
		if (std::filesystem::exists(m_directory / "header.json")) {
			return Fail("the capture directory already holds a capture");
		}
		FlushGpuWrites();
		// The replay sets up the same memory layout from the game's parameters.
		std::error_code copy_error;
		std::filesystem::copy_file(LibKernel::FileSystem::GetRealFilename("/app0/sce_sys/param.json"),
		                           m_directory / "param.json",
		                           std::filesystem::copy_options::overwrite_existing, copy_error);
		// Read before the list: a mapping change from here on is picked up by the first call.
		m_generation        = Memory::CaptureRangesGeneration();
		const auto ranges   = Memory::CaptureRanges();
		const auto physical = Memory::CapturePhysicalBlocks();
		// KYTY_FRAME_CAPTURE_MAP_CHANGES (default 1): ranges the guest maps while the capture runs are
		// recorded from the call at which they appear (UpdateMappings); 0: only the ranges mapped at
		// the start, as before.
		m_follow_maps = EnvNumber("KYTY_FRAME_CAPTURE_MAP_CHANGES", 1) != 0;
		if (m_follow_maps) {
			m_last_now = ranges;
			m_seen     = ranges;
			for (const auto& info: ranges) AddCover(m_seen_cover, info.start, info.start + info.size);
			for (const auto& block: physical) m_physical.emplace(block.start, block);
			m_ranges_at_start   = ranges.size();
			m_physical_at_start = physical.size();
		}
		{
			std::ofstream out(m_directory / "ranges.bin", std::ios::binary);
			const auto    count  = static_cast<uint32_t>(ranges.size());
			const auto    pcount = static_cast<uint32_t>(physical.size());
			out.write(reinterpret_cast<const char*>(&count), sizeof(count));
			out.write(reinterpret_cast<const char*>(ranges.data()),
			          static_cast<std::streamsize>(sizeof(Memory::CaptureRange) * count));
			out.write(reinterpret_cast<const char*>(&pcount), sizeof(pcount));
			out.write(reinterpret_cast<const char*>(physical.data()),
			          static_cast<std::streamsize>(sizeof(Memory::CapturePhysical) * pcount));
			if (!out) return Fail("cannot write ranges.bin");
		}
		m_snapshot.open(m_directory / "snapshot.bin", std::ios::binary);
		m_calls.open(m_directory / "calls.bin", std::ios::binary);
		if (!m_snapshot || !m_calls) return Fail("cannot create the capture files");
		for (const auto& info: ranges) {
			Range range;
			range.info = info;
			// Ranges the CPU can write are hashed for deltas; the GPU's own writes are replayed.
			range.tracked = (info.protection & 0x02) != 0;
			if (m_follow_maps) m_active.emplace(info.start, static_cast<uint32_t>(m_ranges.size()));
			m_ranges.push_back(std::move(range));
		}
		// With the GPU held between two packets: the snapshot is its memory at the baseline.
		bool  saved = true;
		auto& gpu   = Gpu();
		const bool idle = GpuIdle();
		gpu.SendCommandSync([&] {
			// Before the first page is read: a write during the snapshot is marked, too.
			m_soft_dirty = m_soft.Start();
			for (auto& range: m_ranges) {
				if (!Snapshot(range)) {
					saved = false;
					return;
				}
			}
			// KYTY_PSVI_GOLD: the host images as the snapshot's GPU state, and the captured frames'
			// pass images from here on.
			if (PsviGold::Enabled()) PsviGold::CaptureStart(m_directory, m_frames, true);
			gpu.MarkPacketEpoch(); // on the GPU thread
			for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
				m_baseline[queue]        = gpu.AcceptedSubmissions(queue);
				m_packet_baseline[queue] = gpu.ExecutedPackets(queue);
			}
		});
		if (!saved) return false;
		m_snapshot.close();
		m_state        = State::Recording;
		m_start_flips  = flips;
		m_marked_flips = flips;
		m_origin       = NowNs();
		for (auto& call: m_prologue) {
			if (!Write(std::move(call))) return false;
		}
		m_prologue.clear();
		{
			std::lock_guard mapped(Mapped().mutex);
			for (const auto& [address, args]: Mapped().shaders) {
				Call shader;
				shader.kind = CallKind::Shader;
				shader.args.assign(args.begin(), args.end());
				if (!Write(std::move(shader))) return false;
			}
		}
		Call start;
		start.kind = CallKind::Start;
		start.args = {static_cast<int64_t>(flips)};
		if (!Write(std::move(start))) return false;
		std::fprintf(stderr,
		             "[frame-capture] started at flip %" PRIu64 ": %zu ranges, %.1f GiB, snapshot "
		             "%.1f MiB in %.1f s%s\n",
		             flips, m_ranges.size(), static_cast<double>(m_total_bytes) / (1u << 30u),
		             static_cast<double>(m_snapshot_bytes) / (1u << 20u),
		             static_cast<double>(NowNs() - started) / 1e9,
		             idle ? "" : " (GPU commands in flight: the replay lacks them)");
		return true;
	}

	// GPU buffer writes go back to guest memory, so the snapshot holds what the GPU made.
	// KYTY_FRAME_CAPTURE_FLUSH: 2 (the default with KYTY_PSVI_GOLD=1) also compares every buffer the
	// cache holds with guest memory and writes back what differs (stores through device addresses
	// are not tracked as GPU writes, and a frame reads what earlier frames left there; REPLAYFIX
	// d7be9738); 1 (default) the tracked writes only; 0 nothing.
	void FlushGpuWrites() {
		const auto mode = EnvNumber("KYTY_FRAME_CAPTURE_FLUSH", PsviGold::Enabled() ? 2 : 1);
		if (mode == 0) return;
		auto* renderer = AgcRenderer();
		if (renderer == nullptr) return;
		const auto ranges = Memory::CaptureRanges();
		renderer->GetGpu().SendCommandSync([&] {
			auto& buffers = renderer->GetBufferCache();
			for (const auto& range: ranges) {
				if (!GuestRange {range.start, range.size}.Valid()) continue;
				for (uint64_t offset = 0; offset < range.size; offset += ChunkBytes) {
					const auto size = std::min(ChunkBytes, range.size - offset);
					if (buffers.HasGpuDirtyBytes(range.start + offset, size)) {
						buffers.ReadMemory(range.start + offset, size);
					}
				}
			}
		});
		if (mode < 2) return;
		const auto                     started = NowNs();
		BufferCache::CaptureFlushStats stats;
		renderer->GetGpu().SendCommandSync([&] {
			Common::LockGuard lock(renderer->GetMutex());
			stats = renderer->GetBufferCache().FlushAllForCapture();
		});
		const double seconds = static_cast<double>(NowNs() - started) / 1e9;
		std::fprintf(stderr,
		             "[frame-capture] full GPU buffer flush: %" PRIu64 " buffers, %.1f GiB compared, %" PRIu64
		             " pages written back (untracked GPU writes), %" PRIu64 " kept (CPU-modified), %" PRIu64
		             " overlapping, %.1f s\n",
		             stats.buffers, static_cast<double>(stats.bytes) / (1u << 30u), stats.pages_written,
		             stats.pages_cpu, stats.pages_overlap, seconds);
		PsviGold::NoteBufferFlush(stats.buffers, stats.bytes, stats.pages_written, stats.pages_cpu,
		                          stats.pages_overlap, seconds);
		// The ranges written back, for checking a capture offline (inspect the snapshot there).
		std::ofstream flushed(m_directory / "flushed.txt");
		for (const auto& [address, bytes]: stats.ranges) {
			flushed << fmt::format("0x{:x} 0x{:x}\n", address, bytes);
		}
	}

	bool Snapshot(Range& range) {
		const auto chunks = (range.info.size + ChunkBytes - 1) / ChunkBytes;
		if (range.tracked) range.hashes.resize((range.info.size + PageBytes - 1) / PageBytes);
		if (range.tracked && m_soft_dirty) range.written.resize(range.hashes.size());
		m_total_bytes += range.info.size;
		constexpr size_t Batch = 64;
		for (uint64_t first = 0; first < chunks; first += Batch) {
			std::error_code space_error;
			if (std::filesystem::space(m_directory, space_error).available < (uint64_t {10} << 30u)) {
				return Fail("less than 10 GiB free on the capture volume");
			}
			const auto                        count = std::min<uint64_t>(Batch, chunks - first);
			std::vector<std::vector<uint8_t>> packed(count);
			std::vector<uint32_t>             raw(count);
			std::atomic<bool>                 failed {false};
			Common::ParallelFor(count, [&](size_t index) {
				const auto offset = (first + index) * ChunkBytes;
				const auto size   = std::min(ChunkBytes, range.info.size - offset);
				std::vector<uint8_t> bytes(size);
				if (!ReadGuest(range.info.start + offset, bytes.data(), size)) {
					// Unreadable pages (guest PROT_NONE, holes) are kept as zero.
					std::fill(bytes.begin(), bytes.end(), 0);
				}
				if (range.tracked) {
					for (uint64_t page = 0; page < size; page += PageBytes) {
						range.hashes[(offset + page) / PageBytes] =
						    XXH3_64bits(bytes.data() + page, std::min(PageBytes, size - page));
					}
				}
				raw[index] = static_cast<uint32_t>(size);
				if (!AllZero(bytes)) packed[index] = Pack(bytes);
			});
			if (failed) return Fail("snapshot read failed");
			for (uint64_t index = 0; index < count; index++) {
				ChunkHeader header {range.info.start + (first + index) * ChunkBytes, raw[index],
				                    static_cast<uint32_t>(packed[index].size())};
				m_snapshot.write(reinterpret_cast<const char*>(&header), sizeof(header));
				m_snapshot.write(reinterpret_cast<const char*>(packed[index].data()),
				                 static_cast<std::streamsize>(packed[index].size()));
				m_snapshot_bytes += sizeof(header) + packed[index].size();
			}
			if (!m_snapshot) return Fail("cannot write snapshot.bin");
		}
		return true;
	}

	static bool GpuIdle() {
		auto& gpu = Gpu();
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			if (gpu.CompletedSubmissions(queue) != gpu.AcceptedSubmissions(queue)) return false;
		}
		return true;
	}

	// The GPU has finished every command it was given, or has made no progress for five seconds.
	static bool DrainGpu() {
		const Common::CompilePause::Scope hold;
		auto&                             gpu      = Gpu();
		const auto                        progress = [&] {
            uint64_t sum = 0;
            for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
                sum += gpu.ExecutedPackets(queue) + gpu.CompletedSubmissions(queue);
            }
            return sum;
		};
		auto last    = progress();
		auto changed = NowNs();
		while (!GpuIdle()) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
			if (const auto now = progress(); now != last) {
				last    = now;
				changed = NowNs();
			} else if (NowNs() - changed > 5000000000ull) {
				return false;
			}
		}
		return true;
	}

	std::vector<Wait> Progress() {
		std::vector<Wait> progress;
		auto&             gpu = Gpu();
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			const auto packets = gpu.ExecutedPackets(queue);
			if (packets > m_packet_baseline[queue]) {
				progress.push_back({queue, Wait::Packets, packets - m_packet_baseline[queue]});
			}
		}
		return progress;
	}

	// Pass 1 of Delta, the old way (KYTY_FRAME_CAPTURE_DELTA=old, and the reference of
	// KYTY_FRAME_CAPTURE_DELTA_CHECK): the soft-dirty bits of the WHOLE backing alias first.
	bool ReadAliasBits(std::vector<uint8_t>& alias) const {
		constexpr uint64_t AliasPiece = 4096; // pages per pagemap read
		const auto         base       = Memory::BackingAliasBase();
		const auto         count      = Memory::BackingAliasSize() / PageBytes;
		std::atomic<bool>  soft {true};
		alias.assign(count, 0);
		Common::ParallelFor((count + AliasPiece - 1) / AliasPiece, [&](size_t piece) {
			const auto            first = piece * AliasPiece;
			const auto            pages = std::min<uint64_t>(AliasPiece, count - first);
			std::vector<uint64_t> entries(pages);
			if (!m_soft.Read(base + first * PageBytes, pages, entries.data())) {
				soft = false;
				return;
			}
			for (uint64_t page = 0; page < pages; page++) {
				alias[first + page] = SoftDirty::Dirty(entries[page]) ? 1 : 0;
			}
		});
		return soft;
	}

	// The old per-chunk marking: `written` (a page per byte, of the chunk) gets every page whose
	// soft-dirty bit is set or whose alias page's is. ChunkAll: the bits could not be read.
	ChunkMark MarkOld(const Range& range, uint64_t offset, const std::vector<uint8_t>& alias,
	                  uint8_t* written) const {
		const auto size  = std::min(ChunkBytes, range.info.size - offset);
		const auto count = (size + PageBytes - 1) / PageBytes;
		std::array<uint64_t, ChunkBytes / PageBytes> entries;
		if (!m_soft.Read(range.info.start + offset, count, entries.data())) return ChunkAll;
		bool any = false;
		for (uint64_t page = 0; page < count; page++) {
			if (written[page] == 0 && !SoftDirty::Dirty(entries[page])) {
				const auto backing = Memory::BackingOffset(range.info.start + offset + page * PageBytes);
				if (backing / PageBytes >= alias.size() || alias[backing / PageBytes] == 0) continue;
			}
			written[page] = 1;
			any           = true;
		}
		return any ? ChunkSome : ChunkNone;
	}

	// The new per-chunk marking, the same set of pages: the chunk's own soft-dirty bits, then the
	// alias bits of only the alias pages that back its not yet marked pages (coalesced runs; the
	// emulator's own writes go through the alias). Pages marked before are not looked up again.
	ChunkMark MarkNew(const Range& range, uint64_t offset, uint8_t* written) const {
		const auto size  = std::min(ChunkBytes, range.info.size - offset);
		const auto count = (size + PageBytes - 1) / PageBytes;
		bool       open  = false;
		bool       any   = false;
		for (uint64_t page = 0; page < count; page++) {
			if (written[page] != 0) {
				any = true;
			} else {
				open = true;
			}
		}
		if (!open) return ChunkSome; // every page is compared anyway
		const auto start = range.info.start + offset;
		if (!m_soft.ForDirty(start, count, [&](uint64_t page) {
			    written[page] = 1;
			    any           = true;
		    })) {
			return ChunkAll;
		}
		const auto alias_base  = Memory::BackingAliasBase();
		const auto alias_pages = Memory::BackingAliasSize() / PageBytes;
		bool       failed      = false;
		uint64_t   run_page = 0, run_alias = 0, run_count = 0;
		const auto flush = [&] {
			if (run_count == 0 || failed) return;
			if (!m_soft.ForDirty(alias_base + run_alias * PageBytes, run_count, [&](uint64_t page) {
				    written[run_page + page] = 1;
				    any                      = true;
			    })) {
				failed = true;
			}
			run_count = 0;
		};
		for (uint64_t page = 0; page < count; page++) {
			if (written[page] != 0) {
				flush();
				continue;
			}
			const auto backing = Memory::BackingOffset(start + page * PageBytes);
			if (backing == UINT64_MAX || backing / PageBytes >= alias_pages) {
				flush();
				continue;
			}
			const auto alias = backing / PageBytes;
			if (run_count != 0 && run_page + run_count == page && run_alias + run_count == alias) {
				run_count++;
				continue;
			}
			flush();
			run_page  = page;
			run_alias = alias;
			run_count = 1;
		}
		flush();
		if (failed) return ChunkAll;
		return any ? ChunkSome : ChunkNone;
	}

	// The pages the CPU changed since the last call.
	bool Delta(std::vector<Wait> progress) {
		const auto delta_started = NowNs();
		if (m_work_dirty) {
			// The tracked ranges changed (the first call, or UpdateMappings / one-shot ranges).
			m_work_dirty = false;
			m_work.clear();
			for (uint32_t index = 0; index < m_ranges.size(); index++) {
				if (!m_ranges[index].tracked) continue;
				for (uint64_t offset = 0; offset < m_ranges[index].info.size; offset += ChunkBytes) {
					m_work.push_back({index, offset});
				}
			}
			m_marks.resize(m_work.size());
			if (m_delta_calls == 0) {
				m_old_delta = std::getenv("KYTY_FRAME_CAPTURE_DELTA") != nullptr &&
				              std::strcmp(std::getenv("KYTY_FRAME_CAPTURE_DELTA"), "old") == 0;
				m_check_every = EnvNumber("KYTY_FRAME_CAPTURE_DELTA_CHECK", 0);
				std::fprintf(stderr, "[frame-capture] delta: %zu chunks, %s%s%s\n", m_work.size(),
				             m_old_delta ? "old marking (whole alias)" : "per-chunk marking",
				             m_soft.Scanning() ? ", PAGEMAP_SCAN" : ", pagemap reads",
				             m_follow_maps ? ", following mapping changes" : "");
			}
		}
		m_delta_calls++;
		// Pass 1: which chunks have pages to compare.
		std::fill(m_marks.begin(), m_marks.end(), ChunkAll);
		if (m_soft_dirty) {
			const bool check = !m_old_delta && m_check_every != 0 && m_delta_calls % m_check_every == 0;
			std::vector<std::vector<uint8_t>> before;
			if (check) {
				before.reserve(m_ranges.size());
				for (const auto& range: m_ranges) before.push_back(range.written);
			}
			std::vector<uint8_t> alias;
			if (!m_old_delta || ReadAliasBits(alias)) {
				Common::ParallelFor(m_work.size(), [&](size_t item) {
					auto&      range   = m_ranges[m_work[item].range];
					auto*      written = range.written.data() + m_work[item].offset / PageBytes;
					m_marks[item] = m_old_delta ? MarkOld(range, m_work[item].offset, alias, written)
					                            : MarkNew(range, m_work[item].offset, written);
				});
			}
			if (check) CheckMarks(before);
		}
		const auto marked = NowNs();
		std::vector<uint8_t>  pages;
		std::mutex            pages_mutex;
		std::atomic<uint64_t> hashed {0};
		// Pass 2: compare the marked pages with their hashes; changed ones go into the record.
		Common::ParallelFor(m_work.size(), [&](size_t item) {
			if (m_marks[item] == ChunkNone) return;
			auto&      range  = m_ranges[m_work[item].range];
			const auto offset = m_work[item].offset;
			const auto size   = std::min(ChunkBytes, range.info.size - offset);
			const auto count  = (size + PageBytes - 1) / PageBytes;
			const auto first  = offset / PageBytes;
			const bool all    = m_marks[item] == ChunkAll;
			std::vector<uint8_t> bytes;
			std::vector<uint8_t> local;
			// Runs of pages to compare: all of the chunk, or the pages written since the start.
			for (uint64_t page = 0; page < count;) {
				if (!all && range.written[first + page] == 0) {
					page++;
					continue;
				}
				auto last = page + 1;
				while (last < count && (all || range.written[first + last] != 0)) last++;
				const auto run_offset = page * PageBytes;
				const auto run_bytes  = std::min(last * PageBytes, size) - run_offset;
				bytes.resize(run_bytes);
				if (ReadGuest(range.info.start + offset + run_offset, bytes.data(), run_bytes)) {
					hashed.fetch_add(last - page, std::memory_order_relaxed);
					for (uint64_t at = 0; at < run_bytes; at += PageBytes) {
						const auto bytes_in_page = std::min(PageBytes, run_bytes - at);
						const auto hash          = XXH3_64bits(bytes.data() + at, bytes_in_page);
						auto&      known         = range.hashes[first + page + at / PageBytes];
						if (hash == known) continue;
						known = hash;
						PageHeader header {range.info.start + offset + run_offset + at,
						                   static_cast<uint32_t>(bytes_in_page), 0};
						const auto* raw = reinterpret_cast<const uint8_t*>(&header);
						local.insert(local.end(), raw, raw + sizeof(header));
						local.insert(local.end(), bytes.data() + at, bytes.data() + at + bytes_in_page);
					}
				}
				page = last;
			}
			if (!local.empty()) {
				std::lock_guard lock(pages_mutex);
				pages.insert(pages.end(), local.begin(), local.end());
			}
		});
		// Ranges mapped without CPU write access were compared once, at the call they appeared.
		for (const auto index: m_one_shots) {
			auto& range = m_ranges[index];
			if (!range.tracked) continue;
			range.tracked = false;
			std::vector<uint64_t>().swap(range.hashes);
			std::vector<uint8_t>().swap(range.written);
			m_work_dirty = true;
		}
		m_one_shots.clear();
		m_hashed_pages += hashed;
		m_timing.mark_ns += marked - delta_started;
		m_timing.hash_ns += NowNs() - marked;
		m_timing.pages += hashed;
		if (pages.empty()) return true;
		Call call;
		call.kind  = CallKind::Memory;
		call.blob  = std::move(pages);
		call.waits = std::move(progress);
		const auto written = NowNs();
		const bool ok      = Write(std::move(call));
		m_timing.write_ns += NowNs() - written;
		return ok;
	}

	// KYTY_FRAME_CAPTURE_DELTA_CHECK=N: every Nth call, the pages the old marking finds (read
	// after the new one) must include every page the new one marked; the old marking may find
	// more only through guest writes made between the two reads (soft-dirty bits stay set).
	void CheckMarks(const std::vector<std::vector<uint8_t>>& before) {
		std::vector<uint8_t> alias;
		if (!ReadAliasBits(alias)) {
			std::fprintf(stderr, "[frame-capture] delta check: alias bits unreadable\n");
			return;
		}
		std::atomic<uint64_t> new_only {0}, old_only {0}, both {0}, all_chunks {0};
		Common::ParallelFor(m_work.size(), [&](size_t item) {
			const auto& range = m_ranges[m_work[item].range];
			const auto  index = m_work[item].range;
			const auto  first = m_work[item].offset / PageBytes;
			const auto  size  = std::min(ChunkBytes, range.info.size - m_work[item].offset);
			const auto  count = (size + PageBytes - 1) / PageBytes;
			std::array<uint8_t, ChunkBytes / PageBytes> old_marks {};
			std::memcpy(old_marks.data(), before[index].data() + first, count);
			if (MarkOld(range, m_work[item].offset, alias, old_marks.data()) == ChunkAll ||
			    m_marks[item] == ChunkAll) {
				all_chunks++;
				return;
			}
			for (uint64_t page = 0; page < count; page++) {
				const bool n = range.written[first + page] != 0;
				const bool o = old_marks[page] != 0;
				if (n && o) both++;
				if (n && !o) new_only++;
				if (o && !n) old_only++;
			}
		});
		m_check.calls++;
		m_check.new_only += new_only;
		m_check.old_only += old_only;
		std::fprintf(stderr,
		             "[frame-capture] delta check (call %" PRIu64 "): %" PRIu64 " pages marked by both, %" PRIu64
		             " only by the new marking (must be 0), %" PRIu64 " only by the old one (later writes), %" PRIu64
		             " unreadable chunks\n",
		             m_delta_calls, both.load(), new_only.load(), old_only.load(), all_chunks.load());
	}

	void ReportTiming(const char* when) const {
		const auto calls = std::max<uint64_t>(1, m_timing.calls);
		const auto ms    = [&](uint64_t ns) { return static_cast<double>(ns) / 1e6 / static_cast<double>(calls); };
		const auto wall  = static_cast<double>(NowNs() - m_origin) / 1e9;
		std::fprintf(stderr,
		             "[frame-capture] recorder %s: %" PRIu64 " recorded calls in %.1f s (%.1f/s); per call ms: lock wait %.2f, "
		             "GPU-thread wait %.2f, delta marking %.2f, delta hashing %.2f (%.0f pages), record writes %.2f, "
		             "whole call %.2f\n",
		             when, m_timing.calls, wall, static_cast<double>(m_timing.calls) / std::max(1e-9, wall),
		             ms(m_timing.lock_ns), ms(m_timing.sync_ns), ms(m_timing.mark_ns), ms(m_timing.hash_ns),
		             static_cast<double>(m_timing.pages) / static_cast<double>(calls), ms(m_timing.write_ns),
		             ms(m_timing.call_ns));
	}

	bool Write(Call call) {
		call.ordinal = ++m_ordinal;
		call.time_ns = NowNs() - m_origin;
		if (call.kind != CallKind::Memory && call.kind != CallKind::FrameEnd) {
			auto& gpu = Gpu();
			for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
				const auto completed = gpu.CompletedSubmissions(queue);
				if (completed > m_baseline[queue]) {
					call.waits.push_back({queue, Wait::Submissions, completed - m_baseline[queue]});
				}
			}
		}
		std::vector<uint8_t> packed;
		if (!call.blob.empty()) packed = Pack(call.blob);
		CallHeader header {CallMagic,
		                   static_cast<uint32_t>(call.kind),
		                   call.ordinal,
		                   call.time_ns,
		                   static_cast<uint32_t>(call.args.size()),
		                   static_cast<uint32_t>(call.waits.size()),
		                   call.blob.size(),
		                   packed.size()};
		m_calls.write(reinterpret_cast<const char*>(&header), sizeof(header));
		m_calls.write(reinterpret_cast<const char*>(call.args.data()),
		              static_cast<std::streamsize>(call.args.size() * sizeof(int64_t)));
		m_calls.write(reinterpret_cast<const char*>(call.waits.data()),
		              static_cast<std::streamsize>(call.waits.size() * sizeof(Wait)));
		m_calls.write(reinterpret_cast<const char*>(packed.data()),
		              static_cast<std::streamsize>(packed.size()));
		if (!m_calls) return Fail("cannot write calls.bin");
		m_call_bytes += sizeof(header) + packed.size();
		return true;
	}

	// The image the main port shows once the GPU has finished the recorded frames: what the
	// replay's last image is compared with (KYTY_FRAME_CAPTURE_REFERENCE=0 skips it).
	void WriteReference() {
		if (EnvNumber("KYTY_FRAME_CAPTURE_REFERENCE", 1) == 0 || m_main_handle < 0) return;
		if (!DrainGpu()) {
			std::fprintf(stderr, "[frame-capture] no reference image: the GPU did not finish\n");
			return;
		}
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (VideoOut::VideoOutIsFlipPending(m_main_handle) > 0 &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		std::vector<uint8_t> rgba;
		if (!ReadDisplay(m_main_handle, rgba, m_reference_width, m_reference_height) ||
		    !WriteImage(m_directory, "reference", rgba, m_reference_width, m_reference_height)) {
			std::fprintf(stderr, "[frame-capture] no reference image: the display was not read\n");
			m_reference_width = m_reference_height = 0;
		}
	}

	void Finish() {
		Call end;
		end.kind = CallKind::End;
		if (!Write(std::move(end))) return;
		m_calls.close();
		WriteReference();
		if (!WriteMappingChanges()) return;
		ReportMappingChanges();
		std::ofstream header(m_directory / "header.json");
		header << "{\"magic\":\"kyty-frame-capture\",\"version\":" << CaptureVersion
		       << ",\"start_flip\":" << m_start_flips << ",\"frames\":" << m_frames
		       << ",\"calls\":" << m_ordinal << ",\"ranges\":" << (m_follow_maps ? m_seen.size() : m_ranges.size())
		       << ",\"guest_bytes\":" << m_total_bytes << ",\"snapshot_bytes\":" << m_snapshot_bytes
		       << ",\"call_bytes\":" << m_call_bytes << ",\"reference_width\":" << m_reference_width
		       << ",\"reference_height\":" << m_reference_height << "}\n";
		ReportTiming("total");
		if (m_check.calls != 0) {
			std::fprintf(stderr,
			             "[frame-capture] delta check total: %" PRIu64 " checked calls, %" PRIu64
			             " pages only in the new marking (must be 0), %" PRIu64 " only in the old one\n",
			             m_check.calls, m_check.new_only, m_check.old_only);
		}
		m_state = State::Done;
		m_ranges.clear();
		std::fprintf(stderr,
		             "[frame-capture] recorded %" PRIu64 " frames, %" PRIu64 " calls into %s in %.1f s "
		             "(%s, %.1f GiB compared)\n",
		             m_frames, m_ordinal, m_directory.string().c_str(),
		             static_cast<double>(NowNs() - m_origin) / 1e9,
		             m_soft_dirty ? "soft-dirty write tracking" : "all writable pages hashed per call",
		             static_cast<double>(m_hashed_pages * PageBytes) / (1u << 30u));
	}

	void Stop(const char* reason) {
		std::fprintf(stderr, "[frame-capture] stopped: %s\n", reason);
		m_state = State::Done;
		m_ranges.clear();
		m_prologue.clear();
	}

	const std::filesystem::path m_directory;
	const uint64_t              m_at_flip;
	const uint64_t              m_after_ns;
	const uint64_t              m_frames;
	const uint64_t              m_created;
	std::mutex                  m_mutex;
	State                       m_state = State::Waiting;
	std::vector<Call>           m_prologue;
	std::vector<Range>          m_ranges;
	struct Work {
		uint32_t range;
		uint64_t offset;
	};
	std::vector<Work> m_work;
	bool                        m_work_dirty = true; // m_work must be rebuilt (tracked ranges changed)
	std::vector<ChunkMark>      m_marks; // per m_work item, for the current call
	// Mapping changes (UpdateMappings).
	bool                              m_follow_maps = false;
	uint64_t                          m_generation  = 0;
	std::vector<Memory::CaptureRange> m_last_now;           // the range list at the last change
	std::vector<Memory::CaptureRange> m_seen;               // ranges.bin at the end
	std::vector<Memory::CaptureRange> m_appended;           // parts of m_seen added after the start
	Cover                             m_seen_cover;         // addresses of m_seen
	std::map<uint64_t, uint32_t>      m_active;             // start -> m_ranges index, still mapped
	std::vector<uint32_t>             m_one_shots;          // m_ranges compared at the next call only
	std::map<uint64_t, Memory::CapturePhysical> m_physical; // start -> block, every block seen
	uint64_t                          m_ranges_at_start   = 0;
	uint64_t                          m_physical_at_start = 0;
	MapStats                          m_map;
	bool                        m_old_delta   = false;
	uint64_t                    m_check_every = 0;
	uint64_t                    m_delta_calls = 0;
	Timing                      m_timing;
	Check                       m_check;
	std::ofstream               m_snapshot;
	std::ofstream               m_calls;
	std::array<uint64_t, GuestGpu::PacingQueues> m_baseline {};
	std::array<uint64_t, GuestGpu::PacingQueues> m_packet_baseline {};
	uint64_t                    m_busy_calls     = 0;
	uint64_t                    m_points         = 0;
	bool                        m_by_points      = false;
	uint64_t                    m_hashed_pages   = 0;
	SoftDirty                   m_soft;
	bool                        m_soft_dirty     = false;
	uint64_t                    m_start_flips    = 0;
	uint64_t                    m_marked_flips   = 0;
	uint64_t                    m_ordinal        = 0;
	uint64_t                    m_origin         = 0;
	uint64_t                    m_total_bytes    = 0;
	uint64_t                    m_snapshot_bytes = 0;
	uint64_t                    m_call_bytes     = 0;
	int                         m_main_handle    = -1;
	uint32_t                    m_reference_width  = 0;
	uint32_t                    m_reference_height = 0;
};

Recorder* Active() {
	static Recorder* const recorder = []() -> Recorder* {
		const char* directory = std::getenv("KYTY_FRAME_CAPTURE");
		if (directory == nullptr || *directory == '\0') return nullptr;
		return new Recorder(directory, EnvNumber("KYTY_FRAME_CAPTURE_AT_FLIP", 1),
		                    EnvNumber("KYTY_FRAME_CAPTURE_AFTER_SECONDS", 0),
		                    std::max<uint64_t>(1, EnvNumber("KYTY_FRAME_CAPTURE_FRAMES", 3)));
	}();
	return recorder;
}

void RecordCall(CallKind kind, std::initializer_list<int64_t> args) {
	auto* recorder = Active();
	if (recorder == nullptr) return;
	Call call;
	call.kind = kind;
	call.args = args;
	recorder->Record(std::move(call));
}

// Replay ----------------------------------------------------------------------------------------

// CPU-only replay (KYTY_REPLAY_CPU_ONLY=1): what the GPU command thread had done at a point of
// the pass (a flip, its start or end).
struct CpuSample {
	uint64_t                                  wall_ns = 0;
	Common::PerfSummary::GpuThreadSample      gpu;
	Common::CpuPhases::Totals                 phases;
	std::array<uint64_t, 10>                  counters {}; // CpuCounters
};

// PerfSummary counters a CPU-only replay reports per pass and frame.
constexpr std::array<std::pair<Common::PerfSummary::Counter, const char*>, 10> CpuCounters {{
    {Common::PerfSummary::Counter::Draws, "draws"},
    {Common::PerfSummary::Counter::Dispatches, "dispatches"},
    {Common::PerfSummary::Counter::TextureLookups, "texture_lookups"},
    {Common::PerfSummary::Counter::BufferLookups, "buffer_lookups"},
    {Common::PerfSummary::Counter::PipelineLookups, "pipeline_lookups"},
    {Common::PerfSummary::Counter::PipelinesCreated, "pipelines_created"},
    {Common::PerfSummary::Counter::DescriptorWrites, "descriptor_writes"},
    {Common::PerfSummary::Counter::ImageBarriers, "image_barriers"},
    {Common::PerfSummary::Counter::RbCalls, "readbacks"},
    {Common::PerfSummary::Counter::HeapRebinds, "heap_rebinds"},
}};

CpuSample TakeCpuSample(uint64_t now_ns) {
	namespace Perf = Common::PerfSummary;
	CpuSample sample;
	sample.wall_ns    = now_ns;
	sample.gpu        = Perf::ReadGpuThread();
	sample.phases     = Common::CpuPhases::Read();
	for (size_t i = 0; i < CpuCounters.size(); i++) {
		sample.counters[i] = Perf::Value(CpuCounters[i].first);
	}
	return sample;
}

struct ReplayState {
	std::vector<uint64_t>  flip_times;
	std::vector<CpuSample> flip_samples; // CPU-only replay: at each flip
	bool                   cpu_only = false;
	std::mutex             mutex;
	std::atomic<bool>      replaying {false};
};

ReplayState& Replay() {
	static ReplayState state;
	return state;
}

std::vector<uint8_t> ReadFile(const std::filesystem::path& path) {
	std::ifstream in(path, std::ios::binary);
	if (!in) Fatal("cannot open " + path.string());
	return {std::istreambuf_iterator<char>(in), {}};
}

template <typename T>
T Take(const std::vector<uint8_t>& bytes, size_t& at) {
	if (at + sizeof(T) > bytes.size()) Fatal("truncated capture file");
	T value;
	std::memcpy(&value, bytes.data() + at, sizeof(T));
	at += sizeof(T);
	return value;
}

std::vector<Call> ReadCalls(const std::filesystem::path& path) {
	const auto        bytes = ReadFile(path);
	std::vector<Call> calls;
	for (size_t at = 0; at < bytes.size();) {
		const auto header = Take<CallHeader>(bytes, at);
		if (header.magic != CallMagic) Fatal("calls.bin: bad record");
		Call call;
		call.kind    = static_cast<CallKind>(header.kind);
		call.ordinal = header.ordinal;
		call.time_ns = header.time_ns;
		for (uint32_t i = 0; i < header.arg_count; i++) call.args.push_back(Take<int64_t>(bytes, at));
		for (uint32_t i = 0; i < header.wait_count; i++) call.waits.push_back(Take<Wait>(bytes, at));
		if (header.blob_raw != 0) {
			if (at + header.blob_packed > bytes.size()) Fatal("truncated calls.bin");
			call.blob_raw = header.blob_raw;
			call.blob.assign(bytes.data() + at, bytes.data() + at + header.blob_packed);
			at += header.blob_packed;
		}
		calls.push_back(std::move(call));
	}
	return calls;
}

// Shaders the game created (sceAgcCreateShader) are known by their headers, which the creation
// relocates in place and points at the code: registering them again lets the replay translate
// them. The capture holds no creation calls, so the restored memory is scanned for them.
constexpr uint32_t ShaderFileHeader = 0x34333231;
constexpr uint32_t ShaderVersion    = 0x18;

// The shaders of a capture, as listed by its Shader calls or found in its memory: --replay-shaders.
struct CapturedShader {
	uint64_t code;
	uint32_t type;
	uint32_t bytes;
};

std::mutex& ShaderListMutex() {
	static std::mutex mutex;
	return mutex;
}

std::vector<CapturedShader>& ShaderList() {
	static std::vector<CapturedShader> list;
	return list;
}

void NoteShader(uint64_t code, uint32_t type, uint32_t bytes) {
	std::lock_guard lock(ShaderListMutex());
	ShaderList().push_back({code, type, bytes});
}

// The guest stage of a ShaderBinaryType (gpu_defs.h).
const char* ShaderStageName(uint32_t type) {
	static constexpr const char* NAMES[] = {"cs", "ps", "gs", "hs", "gs_front", "hs_front", "gs_back",
	                                        "hs_back", "fs"};
	return type < std::size(NAMES) ? NAMES[type] : "unknown";
}

// Each distinct code once as <dir>/<stage>-<hash>.bin, and one JSON object per line per shader
// in shaders.jsonl: the hash is the one the shader store, KYTY_TRACE_SHADERS and pipeline names
// use. These are all the shaders the game had created, not only the ones the frames draw with.
void DumpShaders(const std::filesystem::path& directory) {
	std::filesystem::create_directories(directory);
	std::vector<CapturedShader> list;
	{
		std::lock_guard lock(ShaderListMutex());
		list = ShaderList();
	}
	std::sort(list.begin(), list.end(),
	          [](const CapturedShader& a, const CapturedShader& b) { return a.code < b.code; });
	list.erase(std::unique(list.begin(), list.end(),
	                       [](const CapturedShader& a, const CapturedShader& b) {
		                       return a.code == b.code;
	                       }),
	           list.end());
	std::ofstream                json(directory / "shaders.jsonl");
	std::map<uint64_t, uint32_t> seen; // hash -> registrations
	uint64_t                     written_bytes = 0;
	std::vector<uint8_t>         code;
	for (const auto& shader: list) {
		code.resize(shader.bytes);
		if (!ReadGuest(shader.code, code.data(), shader.bytes)) continue;
		uint32_t   hashed = 0;
		const auto hash =
		    ShaderCodeHash(reinterpret_cast<const uint32_t*>(code.data()), shader.bytes, &hashed);
		const auto same = seen[hash]++;
		if (same == 0) {
			std::ofstream out(directory / fmt::format("{}-{:016x}.bin", ShaderStageName(shader.type), hash),
			                  std::ios::binary);
			out.write(reinterpret_cast<const char*>(code.data()), shader.bytes);
			written_bytes += shader.bytes;
		}
		json << fmt::format("{{\"code\":\"0x{:x}\",\"type\":{},\"stage\":\"{}\",\"bytes\":{},"
		                    "\"program_bytes\":{},\"hash\":\"{:016x}\",\"same_code_before\":{}}}\n",
		                    shader.code, shader.type, ShaderStageName(shader.type), shader.bytes, hashed,
		                    hash, same);
	}
	std::printf("[replay] %zu shaders the game created, %zu distinct (%.1f MiB) written to %s\n",
	            list.size(), seen.size(), static_cast<double>(written_bytes) / (1u << 20u),
	            directory.string().c_str());
}

std::atomic<uint64_t>& ShadersFound() {
	static std::atomic<uint64_t> found {0};
	return found;
}

bool GuestPointer(uint64_t value) {
	return value == 0 || (value >= (uint64_t {1} << 32u) && value < (uint64_t {1} << 47u));
}

void RegisterShaderAt(uint64_t address) {
	Shader header {};
	if (!ReadGuest(address, reinterpret_cast<uint8_t*>(&header), sizeof(header))) return;
	const auto code = reinterpret_cast<uint64_t>(header.code);
	if (header.file_header != ShaderFileHeader || header.version != ShaderVersion || code == 0 ||
	    (code & 0xFFFF0000000000FFull) != 0 || header.shader_size == 0 ||
	    header.shader_size > (64u << 20u) ||
	    !GuestPointer(reinterpret_cast<uint64_t>(header.user_data)) ||
	    !GuestPointer(reinterpret_cast<uint64_t>(header.input_semantics)) ||
	    header.shader_size % 4u != 0 || !GuestRange {code, header.shader_size}.Valid()) {
		return;
	}
	// Everything the registration reads must be mapped in the replay.
	uint8_t probe[16];
	const auto readable = [&](const void* pointer, uint64_t bytes) {
		return pointer == nullptr || ReadGuest(reinterpret_cast<uint64_t>(pointer), probe, std::min<uint64_t>(bytes, 16));
	};
	if (!readable(reinterpret_cast<const void*>(code), 16) || !readable(reinterpret_cast<const void*>(code + header.shader_size - 4), 4) ||
	    !readable(header.user_data, 16) || !readable(header.input_semantics, 4)) {
		return;
	}
	ShaderMappedData map;
	map.type                = static_cast<Prospero::ShaderBinaryType>(header.type);
	map.user_data           = header.user_data;
	map.input_semantics     = header.input_semantics;
	map.num_input_semantics = header.num_input_semantics;
	map.code_size_bytes     = header.shader_size;
	map.scratch_size_dwords = header.scratch_size_dw_per_thread;
	ShaderMapUserData(code, map);
	ShadersFound().fetch_add(1, std::memory_order_relaxed);
	NoteShader(code, header.type, header.shader_size);
}

// Captures that list their shaders need no scan.
std::atomic<bool>& ScanForShaders() {
	static std::atomic<bool> scan {true};
	return scan;
}

void ScanShaders(uint64_t address, std::span<const uint8_t> bytes) {
	if (!ScanForShaders().load(std::memory_order_relaxed)) return;
	for (size_t at = 0; at + 8 <= bytes.size(); at += 8) {
		uint64_t word = 0;
		std::memcpy(&word, bytes.data() + at, 8);
		if (word == (uint64_t {ShaderVersion} << 32u | ShaderFileHeader)) RegisterShaderAt(address + at);
	}
}

void WriteGuest(uint64_t address, const uint8_t* data, uint64_t size) {
	if (!Memory::TryWriteBacking(address, data, size)) {
		std::memcpy(reinterpret_cast<void*>(address), data, size);
	}
}

std::vector<uint8_t> Blob(const Call& call) {
	std::vector<uint8_t> raw(call.blob_raw);
	if (call.blob_raw != 0) Unpack(call.blob, raw);
	return raw;
}

std::atomic<const char*>& Phase() {
	static std::atomic<const char*> phase {"start"};
	return phase;
}

std::filesystem::path& GuardOutput() {
	static std::filesystem::path path;
	return path;
}

// Diagnostics for a replay that outgrows its memory limit (Linux cgroups): KYTY_REPLAY_MEM_LOG=1
// prints the cgroup's memory every 250 ms; KYTY_REPLAY_SHMEM_GUARD_MB=<n> ends the replay with
// exit code 3 and every thread's stack (eu-stack) once the calls have grown it by n MiB.
void StartMemorySampler() {
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
	prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif
	// The cgroup files are read without the process's memory map lock, which a growing mapping
	// may hold for a long time.
	std::string cgroup_path;
	{
		std::ifstream cgroup("/proc/self/cgroup");
		for (std::string line; std::getline(cgroup, line);) {
			if (line.rfind("0::", 0) == 0) cgroup_path = "/sys/fs/cgroup" + line.substr(3);
		}
	}
	std::thread([cgroup_path] {
		const auto start     = NowNs();
		// Off by default: the cgroup's use includes page cache the kernel gives back first.
		const auto guard     = EnvNumber("KYTY_REPLAY_SHMEM_GUARD_MB", 0) << 20u;
		uint64_t   baseline  = 0;
		uint64_t   tick      = 0;
		const auto read_file = [](const std::string& path) {
			std::ifstream file(path);
			uint64_t      value = 0;
			file >> value;
			return value;
		};
		for (;; tick++) {
			const auto current = read_file(cgroup_path + "/memory.current");
			const bool calls   = std::strcmp(Phase().load(), "calls") == 0;
			if (calls && baseline == 0) baseline = current;
			if (calls && guard != 0 && current > baseline + guard) {
				std::fprintf(stderr,
				             "[replay] memory guard: cgroup %" PRIu64 " MiB, %" PRIu64
				             " MiB after loading; thread stacks in %s\n",
				             current >> 20u, baseline >> 20u,
				             (GuardOutput() / "stacks.txt").string().c_str());
				std::fflush(stderr);
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
				const auto command =
				    fmt::format("timeout -s KILL 10 eu-stack -p {} > '{}' 2>&1", getpid(),
				                (GuardOutput() / "stacks.txt").string());
				[[maybe_unused]] const int result = std::system(command.c_str());
#endif
				std::fflush(stdout);
				std::quick_exit(3);
			}
			// KYTY_REPLAY_MEM_LOG=1: the cgroup's memory every 250 ms.
			static const bool log = EnvNumber("KYTY_REPLAY_MEM_LOG", 0) != 0;
			if (log && tick % 5 == 0) {
				std::string stat;
				std::ifstream memory_stat(cgroup_path + "/memory.stat");
				for (std::string entry; std::getline(memory_stat, entry);) {
					for (const char* key: {"anon ", "file ", "shmem ", "kernel "}) {
						if (entry.rfind(key, 0) == 0) {
							stat += " " + entry.substr(0, entry.find(' ')) + "=" +
							        std::to_string(std::strtoull(entry.c_str() + entry.find(' '), nullptr, 10) >> 20u) + "M";
						}
					}
				}
				std::fprintf(stderr, "[replay-mem] t=%.2f s cgroup=%" PRIu64 "M%s phase=%s\n",
				             static_cast<double>(NowNs() - start) / 1e9, current >> 20u, stat.c_str(),
				             Phase().load());
				std::fflush(stderr);
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}
	}).detach();
}

double RssGiB() {
	std::ifstream status("/proc/self/status");
	for (std::string line; std::getline(status, line);) {
		if (line.rfind("VmRSS:", 0) == 0) return std::strtod(line.c_str() + 6, nullptr) / (1u << 20u);
	}
	return 0.0;
}

// The 1 MiB chunks the replay changed, restored before a further pass.
std::mutex&                   TouchedMutex() { static std::mutex m; return m; }
std::vector<uint64_t>&        Touched() { static std::vector<uint64_t> t; return t; }

void Touch(uint64_t address, uint64_t size) {
	std::lock_guard lock(TouchedMutex());
	for (auto chunk = address & ~(ChunkBytes - 1); chunk < address + size; chunk += ChunkBytes) {
		Touched().push_back(chunk);
	}
}

// invalidate: restore only the touched chunks (zero ones too) and tell the GPU caches.
uint64_t LoadSnapshot(const std::filesystem::path& path, bool invalidate) {
	std::vector<uint64_t> touched;
	if (invalidate) {
		std::lock_guard lock(TouchedMutex());
		touched = Touched();
		std::sort(touched.begin(), touched.end());
		touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
	}
	std::ifstream in(path, std::ios::binary);
	if (!in) Fatal("cannot open snapshot.bin");
	std::vector<uint8_t> packed;
	std::vector<uint8_t> raw;
	uint64_t             chunks = 0;
	for (ChunkHeader header {}; in.read(reinterpret_cast<char*>(&header), sizeof(header));) {
		if (invalidate && !std::binary_search(touched.begin(), touched.end(), header.address)) {
			in.seekg(header.packed, std::ios::cur);
			continue;
		}
		raw.assign(header.raw, 0);
		if (header.packed != 0) {
			packed.resize(header.packed);
			in.read(reinterpret_cast<char*>(packed.data()), header.packed);
			Unpack(packed, raw);
		}
		if (invalidate) {
			// Before the write, as a CPU store's fault would: GPU-written bytes the buffer cache
			// still holds are downloaded over the range here, not over the restored bytes.
			if (GuestRange {header.address, raw.size()}.Valid()) {
				Memory::InvalidateMemory(header.address, raw.size());
			}
			WriteGuest(header.address, raw.data(), raw.size());
		} else if (header.packed != 0) {
			// Page by page: writing a zero page would commit it, and a chunk is mostly zero pages
			// wherever the guest touched little of it.
			for (uint64_t at = 0; at < raw.size();) {
				const auto page = [&](uint64_t offset) {
					return std::span<const uint8_t>(raw).subspan(
					    offset, std::min<uint64_t>(PageBytes, raw.size() - offset));
				};
				if (AllZero(page(at))) {
					at += PageBytes;
					continue;
				}
				auto end = at + PageBytes;
				while (end < raw.size() && !AllZero(page(end))) end += PageBytes;
				end = std::min<uint64_t>(end, raw.size());
				WriteGuest(header.address + at, raw.data() + at, end - at);
				at = end;
			}
		}
		if (header.packed != 0 && !invalidate) ScanShaders(header.address, raw);
		chunks++;
	}
	return chunks;
}

void ApplyPages(const std::vector<uint8_t>& blob) {
	for (size_t at = 0; at < blob.size();) {
		Touch(Take<PageHeader>(blob, at).address, 1);
		at -= sizeof(PageHeader);
		const auto header = Take<PageHeader>(blob, at);
		if (at + header.bytes > blob.size()) Fatal("truncated memory record");
		// Invalidated before the write, as the guest's store would fault first: the buffer cache
		// downloads GPU-written bytes of the range then, and doing it after the write would put
		// them over the recorded CPU bytes (a released REWIND read back as unreleased).
		if (GuestRange {header.address, header.bytes}.Valid()) {
			Memory::InvalidateMemory(header.address, header.bytes);
		}
		WriteGuest(header.address, blob.data() + at, header.bytes);
		static const uint64_t watch_address = EnvNumber("KYTY_REPLAY_WATCH", 0);
		if (watch_address >= header.address && watch_address + 4 <= header.address + header.bytes) {
			uint32_t written = 0;
			uint32_t read    = 0;
			std::memcpy(&written, blob.data() + at + (watch_address - header.address), 4);
			std::memcpy(&read, reinterpret_cast<const void*>(watch_address), 4);
			std::printf("[replay] watch: record writes 0x%08x, reads back 0x%08x (backing offset 0x%" PRIx64
			            ")\n",
			            written, read, Memory::BackingOffset(watch_address));
		}
		ScanShaders(header.address, {blob.data() + at, header.bytes});
		at += header.bytes;
	}
}

// CPU time the calling thread (process: all threads) has used, in nanoseconds.
uint64_t CpuNs(bool process) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	FILETIME created {}, exited {}, kernel {}, user {};
	const auto ok = process ? GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)
	                        : GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user);
	if (ok == 0) return 0;
	const auto ticks = [](const FILETIME& time) {
		return (uint64_t {time.dwHighDateTime} << 32u) | time.dwLowDateTime;
	};
	return (ticks(kernel) + ticks(user)) * 100u;
#else
	timespec time {};
	if (clock_gettime(process ? CLOCK_PROCESS_CPUTIME_ID : CLOCK_THREAD_CPUTIME_ID, &time) != 0) {
		return 0;
	}
	return static_cast<uint64_t>(time.tv_sec) * 1000000000ull + static_cast<uint64_t>(time.tv_nsec);
#endif
}

// CPU time of the GPU command thread: independent of what else the machine runs.
uint64_t GpuThreadCpuNs() {
	uint64_t ns = 0;
	Gpu().SendCommandSync([&] { ns = CpuNs(false); });
	return ns;
}

struct Pacing {
	std::array<uint64_t, GuestGpu::PacingQueues> submissions {};
	std::array<uint64_t, GuestGpu::PacingQueues> packets {};
	uint64_t                                     timeouts = 0; // gave up after the time limit
	uint64_t                                     stalls   = 0; // the GPU could not get there
	uint64_t                                     releases = 0; // CPU-only: stalls answered by releasing waits
	bool                                         paced    = false; // the capture has packet counts
};

// Parks twice in a row without executing a packet: the GPU tried every queue and none could go
// on, so it waits for something only the next calls can bring.
class StallWatch {
public:
	bool Stalled() {
		auto&      gpu     = Gpu();
		uint64_t   packets = 0;
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			packets += gpu.ExecutedPackets(queue) + gpu.CompletedSubmissions(queue);
		}
		const auto parks = gpu.Parks();
		// CPU-only replay: no GPU work is in flight that could release a parked queue, so a queue
		// still blocked after the GPU thread's next retry waits for memory the GPU would have
		// written (a label, read back in the game): only the following calls bring it. Its
		// retries execute packets again, so the packet rule below does not see it.
		if (Common::NullGpu::Enabled()) {
			if (m_first_parks == UINT64_MAX) m_first_parks = parks;
			if (parks >= m_first_parks + 2) return true;
		}
		if (packets != m_packets) {
			m_packets = packets;
			m_parks   = parks;
			m_since   = std::chrono::steady_clock::now();
			return false;
		}
		if (parks >= m_parks + 3) return true;
		// With nothing queued the GPU sleeps until the next call, and parks only once.
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			if (gpu.CompletedSubmissions(queue) != gpu.AcceptedSubmissions(queue)) return false;
		}
		return std::chrono::steady_clock::now() - m_since > std::chrono::milliseconds(2);
	}

private:
	uint64_t                              m_packets = UINT64_MAX;
	uint64_t                              m_parks   = 0;
	uint64_t                              m_first_parks = UINT64_MAX;
	std::chrono::steady_clock::time_point m_since {};
};

// CPU-only replay watchdog: no packet, submission or suspend point has moved for 2 s although the
// replay waits for one. Every queue may then run past its recorded packet count and every pending
// wait is released, until something moves; HoldQueues puts the limits back afterwards.
class CpuWatchdog {
public:
	bool Fire() {
		auto&    gpu      = Gpu();
		uint64_t progress = gpu.SuspendPointsDone() + gpu.ReleasedWaits();
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			progress += gpu.ExecutedPackets(queue) + gpu.CompletedSubmissions(queue);
		}
		const auto now    = std::chrono::steady_clock::now();
		const auto cpu_ms = Common::PerfSummary::ReadGpuThread().cpu_ms;
		if (progress != m_progress) {
			m_progress = progress;
			m_since    = now;
			m_cpu_ms   = cpu_ms;
			return false;
		}
		if (now - m_since < std::chrono::seconds(2)) return false;
		// A thread busy inside one packet (plan decodes, walker compiles in the first pass) is
		// not stuck: it used most of the 2 s. An idle one retries its queues every 100 ms.
		if (cpu_ms - m_cpu_ms > 1000.0) {
			m_since  = now;
			m_cpu_ms = cpu_ms;
			return false;
		}
		m_since  = now;
		m_cpu_ms = cpu_ms;
		if (Fired()++ < 10) {
			std::printf("[replay] CPU-only watchdog: nothing moved for 2 s, releasing every queue:\n%s",
			            gpu.DescribeUnfinished().c_str());
			std::fflush(stdout);
		}
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) gpu.SetPacketLimit(queue, UINT64_MAX);
		gpu.SetWaitReleases(GuestGpu::PacingQueues);
		m_released = true;
		return true;
	}
	[[nodiscard]] bool Released() const { return m_released; }
	static uint64_t& Fired() {
		static uint64_t fired = 0;
		return fired;
	}

private:
	uint64_t                              m_progress = UINT64_MAX;
	std::chrono::steady_clock::time_point m_since    = std::chrono::steady_clock::now();
	double                                m_cpu_ms   = 0.0;
	bool                                  m_released = false;
};

// The queues stop where they stand (after the watchdog lifted their limits).
void HoldQueues(const Pacing& pacing) {
	auto& gpu = Gpu();
	if (!pacing.paced) return;
	for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
		gpu.SetPacketLimit(queue, std::max(gpu.ExecutedPackets(queue), pacing.packets[queue]));
	}
}

// Before a call: the GPU is as far as it was when the guest made it. A wait the GPU cannot meet
// (it stands at a REWIND or a wait the call itself releases) ends once the GPU is parked.
void WaitFor(const std::vector<Wait>& waits, Pacing& pacing, uint64_t ordinal) {
	if (waits.empty()) return;
	auto&      gpu      = Gpu();
	for (const auto& wait: waits) {
		if (wait.kind == Wait::Packets && wait.queue < GuestGpu::PacingQueues) {
			gpu.SetPacketLimit(wait.queue, pacing.packets[wait.queue] + wait.completed);
		}
	}
	const auto limit    = std::chrono::milliseconds(EnvNumber("KYTY_REPLAY_WAIT_MS", 20000));
	const auto deadline = std::chrono::steady_clock::now() + limit;
	StallWatch  watch;
	CpuWatchdog watchdog;
	uint32_t    releases = 0;
	struct ClearReleases {
		~ClearReleases() { Gpu().SetWaitReleases(0); }
	} clear_releases;
	for (const auto& wait: waits) {
		if (wait.queue >= GuestGpu::PacingQueues) continue;
		// Packet counts say the same more precisely, also with commands in flight at the start.
		if (pacing.paced && wait.kind == Wait::Submissions) continue;
		const auto reached = [&] {
			return wait.kind == Wait::Packets
			           ? gpu.ExecutedPackets(wait.queue) >= pacing.packets[wait.queue] + wait.completed
			           : gpu.CompletedSubmissions(wait.queue) >=
			                 pacing.submissions[wait.queue] + wait.completed;
		};
		while (!reached()) {
			if (watch.Stalled()) {
				// CPU-only replay: the queues wait for bytes the GPU would have written; the
				// recorded run got past these packets, so let one wait per stalled queue go.
				if (Common::NullGpu::Enabled() && releases < 4096) {
					releases++;
					pacing.releases++;
					gpu.SetWaitReleases(GuestGpu::PacingQueues);
					watch = StallWatch();
					continue;
				}
				if (pacing.stalls++ < 20 && std::getenv("KYTY_REPLAY_DEBUG") != nullptr) {
					std::string text;
					for (const auto& other: waits) {
						if (other.kind != Wait::Packets || other.queue >= GuestGpu::PacingQueues) continue;
						text += fmt::format(" q{} {}/{}", other.queue,
						                    gpu.ExecutedPackets(other.queue) - pacing.packets[other.queue],
						                    other.completed);
					}
					std::printf("[replay] stall before call %" PRIu64 ":%s\n%s", ordinal, text.c_str(),
					            gpu.DescribeUnfinished().c_str());
				}
				return;
			}
			if (Common::NullGpu::Enabled() && watchdog.Fire()) continue;
			if (std::chrono::steady_clock::now() > deadline) {
				if (pacing.timeouts++ < 5 && std::getenv("KYTY_REPLAY_DEBUG") != nullptr) {
					std::string text;
					for (const auto& other: waits) {
						if (other.kind != Wait::Packets || other.queue >= GuestGpu::PacingQueues) continue;
						text += fmt::format(" q{} {}/{}", other.queue,
						                    gpu.ExecutedPackets(other.queue) - pacing.packets[other.queue],
						                    other.completed);
					}
					std::printf("[replay] timeout before call %" PRIu64 ":%s parks %" PRIu64 "\n%s", ordinal,
					            text.c_str(), static_cast<uint64_t>(gpu.Parks()), gpu.DescribeUnfinished().c_str());
				}
				return;
			}
			std::this_thread::sleep_for(std::chrono::microseconds(50));
		}
	}
	if (watchdog.Released()) HoldQueues(pacing);
}

// The GPU has run everything it was given, or stands where only a further call could release it.
bool WaitForGpu() {
	auto&      gpu      = Gpu();
	const auto deadline = std::chrono::steady_clock::now() +
	                      std::chrono::milliseconds(EnvNumber("KYTY_REPLAY_WAIT_MS", 20000));
	StallWatch  watch;
	CpuWatchdog watchdog;
	uint32_t    releases = 0;
	for (;;) {
		bool idle = true;
		for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
			idle = idle && gpu.CompletedSubmissions(queue) == gpu.AcceptedSubmissions(queue);
		}
		if (idle) {
			gpu.SetWaitReleases(0);
			gpu.WaitForIdle();
			return true;
		}
		if (watch.Stalled()) {
			// CPU-only replay: queues left polling bytes only the GPU would have written; the
			// recorded run finished them, so their waits are let go until everything has run.
			if (Common::NullGpu::Enabled() && releases++ < 4096) {
				gpu.SetWaitReleases(GuestGpu::PacingQueues);
				watch = StallWatch();
				continue;
			}
			gpu.SetWaitReleases(0);
			return false;
		}
		if (Common::NullGpu::Enabled() && watchdog.Fire()) continue;
		if (std::chrono::steady_clock::now() > deadline) {
			gpu.SetWaitReleases(0);
			return false;
		}
		std::this_thread::sleep_for(std::chrono::microseconds(200));
	}
}


// CPU-only replay report: the GPU command thread's CPU time, instructions and phases per pass
// and per frame (flip to flip), and their spread over the steady passes.
class CpuReport {
public:
	explicit CpuReport(bool on): m_on(on) {
		// KYTY_REPLAY_RESTORE_DIRTY=1 (Linux): also restore before each pass the chunks the pass
		// wrote outside the recorded memory (labels and other command-thread stores), found by
		// soft-dirty bits. Clearing them makes the first store to every page fault once, inside
		// the pass, so it is off by default.
		if (on && EnvNumber("KYTY_REPLAY_RESTORE_DIRTY", 0) != 0) {
			m_dirty = m_soft.Start();
			std::printf("[cpu-replay] restore of written chunks by soft-dirty bits: %s\n",
			            m_dirty ? "on" : "unavailable");
		}
		// KYTY_REPLAY_ARMS="a=1,b=0|a=0" (with KYTY_TOGGLE_FILE): runtime-toggle sets compared in
		// one replay. The first pass of each arm warms up; then the arms take turns, ABBA.
		if (const char* arms = std::getenv("KYTY_REPLAY_ARMS"); on && arms != nullptr && arms[0] != 0) {
			const char* toggles = std::getenv("KYTY_TOGGLE_FILE");
			if (toggles == nullptr || toggles[0] == 0) Fatal("KYTY_REPLAY_ARMS needs KYTY_TOGGLE_FILE");
			m_toggle_file = toggles;
			std::string text = arms;
			for (size_t start = 0;;) {
				const auto end = text.find('|', start);
				m_arms.push_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
				if (end == std::string::npos) break;
				start = end + 1;
			}
			m_arm_figures.resize(m_arms.size());
			for (size_t i = 0; i < m_arms.size(); i++) {
				std::printf("[cpu-replay] arm %c: %s\n", static_cast<char>('A' + i),
				            m_arms[i].empty() ? "(defaults)" : m_arms[i].c_str());
			}
		}
	}

	[[nodiscard]] bool HasArms() const { return !m_arms.empty(); }

	// The arm of a pass: warm-up passes A, B, ..., then ABBA ABBA ...
	[[nodiscard]] size_t ArmOf(uint32_t pass) const {
		const auto n = m_arms.size();
		if (pass < n) return pass;
		const auto index = pass - n;
		const auto pos   = index % n;
		return (index / n) % 2 == 0 ? pos : n - 1 - pos;
	}

	[[nodiscard]] bool Steady(uint32_t pass, uint32_t repeat) const {
		return HasArms() ? pass >= m_arms.size() : (repeat <= 1 || pass != 0);
	}

	void SetRanges(const std::vector<Memory::CaptureRange>* ranges) { m_ranges = ranges; }

	void BeforePass(uint32_t pass) {
		if (HasArms()) {
			const auto arm = ArmOf(pass);
			if (arm != m_current_arm) {
				std::string text = m_arms[arm] == "baseline" ? std::string() : m_arms[arm];
				std::replace(text.begin(), text.end(), ',', '\n');
				if (!text.empty()) text += '\n';
				std::ofstream(m_toggle_file, std::ios::trunc) << text;
				m_current_arm = arm;
				// Toggles are re-read at most every 250 ms, by most users every 64th or 256th call.
				std::this_thread::sleep_for(std::chrono::milliseconds(400));
			}
			std::printf("[cpu-replay] pass %u: arm %c%s\n", pass + 1, static_cast<char>('A' + arm),
			            pass < m_arms.size() ? " (warm-up)" : "");
		}
		if (m_on && m_dirty) m_dirty = SoftDirty::Clear();
	}

	void AfterPass(uint32_t pass, const CpuSample& start, const std::vector<CpuSample>& flips,
	               const CpuSample& end, double memory_ms, bool finished, bool steady) {
		if (m_dirty) TouchWritten();
		std::vector<const CpuSample*> points;
		points.push_back(&start);
		for (const auto& flip: flips) points.push_back(&flip);
		points.push_back(&end);
		m_pass_json = "{" + Segment(start, end) + ",\"replay_memory_wall_ms\":" + Num(memory_ms) +
		              ",\"frames\":[";
		const auto total = Figures(start, end);
		std::printf("[cpu-replay] pass %u: command thread %.1f ms CPU, %.1f ms of it game work "
		            "(without replay memory writes), %.3f G instr user, %" PRIu64
		            " ops (%" PRIu64 " draws, %" PRIu64 " dispatches), %.2f us/op, %.0f instr/op, "
		            "%" PRIu64 " pipelines created\n",
		            pass + 1, total.cpu_ms, total.work_ms, static_cast<double>(total.instr) / 1e9,
		            total.ops, total.counters[0], total.counters[1],
		            total.ops != 0 ? total.work_ms * 1e3 / static_cast<double>(total.ops) : 0.0,
		            total.ops != 0 ? static_cast<double>(total.instr) / static_cast<double>(total.ops) : 0.0,
		            total.counters[5]);
		std::printf("[cpu-replay]   phases ms:%s\n", PhaseText(total).c_str());
		for (size_t i = 0; i + 1 < points.size(); i++) {
			const auto part = Figures(*points[i], *points[i + 1]);
			m_pass_json += (i != 0 ? ",{" : "{") + Segment(*points[i], *points[i + 1]) + "}";
			std::printf("[cpu-replay]   %s %zu: %.1f ms CPU (%.1f work), %.3f G instr, %" PRIu64
			            " ops, wall %.1f ms |%s\n",
			            i + 1 == points.size() - 1 ? "tail " : "frame", i + 1, part.cpu_ms, part.work_ms,
			            static_cast<double>(part.instr) / 1e9, part.ops, part.wall_ms,
			            PhaseText(part).c_str());
		}
		m_pass_json += "]";
		if (HasArms()) m_pass_json += fmt::format(",\"arm\":\"{}\"", static_cast<char>('A' + ArmOf(pass)));
		m_pass_json += "}";
		if (finished && steady) {
			m_steady.push_back(total);
			if (HasArms()) m_arm_figures[ArmOf(pass)].push_back(total);
		}
	}

	// Per arm: the steady passes' figures, and each arm against A (difference of the means with
	// a 95% interval from their standard errors).
	[[nodiscard]] std::string ArmsJson() const {
		if (!HasArms()) return "null";
		struct Metric {
			const char* name;
			double (*get)(const Figure&);
		};
		static constexpr std::array<Metric, 4> Metrics {{
		    {"work_cpu_ms", [](const Figure& f) { return f.work_ms; }},
		    {"Minstr_user", [](const Figure& f) { return static_cast<double>(f.instr) / 1e6; }},
		    {"work_us_per_op", [](const Figure& f) {
			     return f.ops != 0 ? f.work_ms * 1e3 / static_cast<double>(f.ops) : 0.0;
		     }},
		    {"ops", [](const Figure& f) { return static_cast<double>(f.ops); }},
		}};
		const auto summary = [](const std::vector<Figure>& figures, const Metric& metric) {
			std::vector<double> values;
			for (const auto& f: figures) values.push_back(metric.get(f));
			return Stats(values);
		};
		std::string json = "[";
		for (size_t arm = 0; arm < m_arms.size(); arm++) {
			json += fmt::format("{}{{\"arm\":\"{}\",\"toggles\":{},\"passes\":{}", arm != 0 ? "," : "",
			                    static_cast<char>('A' + arm), JsonString(m_arms[arm]), m_arm_figures[arm].size());
			for (const auto& metric: Metrics) {
				const auto a = summary(m_arm_figures[0], metric);
				const auto b = summary(m_arm_figures[arm], metric);
				const auto se = [](const FrameStats& st) {
					return st.count > 1 ? st.stdev / std::sqrt(static_cast<double>(st.count)) : 0.0;
				};
				const double diff = b.mean - a.mean;
				const double ci   = 1.96 * std::sqrt(se(a) * se(a) + se(b) * se(b));
				const double pct  = a.mean != 0.0 ? diff / a.mean * 100.0 : 0.0;
				const double cipct = a.mean != 0.0 ? ci / a.mean * 100.0 : 0.0;
				const double cv   = b.mean != 0.0 ? b.stdev / b.mean * 100.0 : 0.0;
				std::printf("[cpu-replay] arm %c %-15s mean %12.3f median %12.3f cv %5.2f%%",
				            static_cast<char>('A' + arm), metric.name, b.mean, b.median, cv);
				if (arm != 0) {
					std::printf("  vs A: %+8.3f (%+6.2f%% +- %5.2f%%)%s", diff, pct, cipct,
					            std::abs(diff) > ci ? "  *" : "");
				}
				std::printf("\n");
				json += fmt::format(",\"{}\":{{\"mean\":{},\"median\":{},\"stdev\":{},\"cv_pct\":{},"
				                    "\"diff_vs_a\":{},\"diff_pct\":{},\"ci95_pct\":{}}}",
				                    metric.name, b.mean, b.median, b.stdev, cv, diff, pct, cipct);
			}
			json += "}";
		}
		return json + "]";
	}

	[[nodiscard]] const std::string& PassJson() const { return m_pass_json; }

	// Median, mean, stdev and coefficient of variation over the steady passes.
	[[nodiscard]] std::string SteadyJson() const {
		if (m_steady.empty()) return "null";
		const auto field = [&](const char* name, auto get) {
			std::vector<double> values;
			for (const auto& pass: m_steady) values.push_back(get(pass));
			const auto stats = Stats(values);
			const auto cv    = stats.mean != 0.0 ? stats.stdev / stats.mean * 100.0 : 0.0;
			std::printf("[cpu-replay] steady %-16s median %12.3f  mean %12.3f  stdev %10.3f  "
			            "cv %5.2f%%  min %12.3f  max %12.3f\n",
			            name, stats.median, stats.mean, stats.stdev, cv, stats.min, stats.max);
			return fmt::format("\"{}\":{{\"median\":{},\"mean\":{},\"stdev\":{},\"cv_pct\":{},"
			                   "\"min\":{},\"max\":{}}}",
			                   name, stats.median, stats.mean, stats.stdev, cv, stats.min, stats.max);
		};
		std::string json = fmt::format("{{\"passes\":{}", m_steady.size());
		json += "," + field("work_cpu_ms", [](const Figure& f) { return f.work_ms; });
		json += "," + field("cpu_ms", [](const Figure& f) { return f.cpu_ms; });
		json += "," + field("Minstr_user", [](const Figure& f) {
			return static_cast<double>(f.instr) / 1e6;
		});
		json += "," + field("work_us_per_op", [](const Figure& f) {
			return f.ops != 0 ? f.work_ms * 1e3 / static_cast<double>(f.ops) : 0.0;
		});
		json += "," + field("instr_per_op", [](const Figure& f) {
			return f.ops != 0 ? static_cast<double>(f.instr) / static_cast<double>(f.ops) : 0.0;
		});
		json += "," + field("ops", [](const Figure& f) { return static_cast<double>(f.ops); });
		for (int phase = 1; phase < Common::CpuPhases::PhaseCount; phase++) {
			const auto name = std::string("ms_") + Common::CpuPhases::Name(static_cast<Common::CpuPhases::Phase>(phase));
			json += "," + field(name.c_str(), [phase](const Figure& f) { return f.phase_ms[phase]; });
		}
		return json + "}";
	}

private:
	struct Figure {
		double                                         wall_ms = 0.0;
		double                                         cpu_ms  = 0.0;
		double                                         work_ms = 0.0; // cpu_ms without replay memory
		uint64_t                                       instr   = 0;
		uint64_t                                       ops     = 0;
		std::array<uint64_t, CpuCounters.size()>       counters {};
		std::array<double, Common::CpuPhases::PhaseCount>   phase_ms {};
		std::array<uint64_t, Common::CpuPhases::PhaseCount> phase_calls {};
	};

	static std::string Num(double value) { return fmt::format("{:.3f}", value); }

	static Figure Figures(const CpuSample& a, const CpuSample& b) {
		Figure f;
		f.wall_ms = static_cast<double>(b.wall_ns - a.wall_ns) / 1e6;
		f.cpu_ms  = b.gpu.cpu_ms - a.gpu.cpu_ms;
		f.instr   = b.gpu.instr_user - a.gpu.instr_user;
		for (size_t i = 0; i < CpuCounters.size(); i++) f.counters[i] = b.counters[i] - a.counters[i];
		f.ops = f.counters[0] + f.counters[1];
		for (int i = 0; i < Common::CpuPhases::PhaseCount; i++) {
			f.phase_ms[i]    = static_cast<double>(b.phases.ns[i] - a.phases.ns[i]) / 1e6;
			f.phase_calls[i] = b.phases.calls[i] - a.phases.calls[i];
		}
		const auto replay_memory = f.phase_ms[static_cast<int>(Common::CpuPhases::Phase::ReplayMemory)];
		f.work_ms = std::max(0.0, f.cpu_ms - replay_memory);
		return f;
	}

	static std::string PhaseText(const Figure& f) {
		std::string text;
		for (int i = 1; i < Common::CpuPhases::PhaseCount; i++) {
			if (f.phase_calls[i] == 0 && f.phase_ms[i] == 0.0) continue;
			text += fmt::format(" {} {:.1f}", Common::CpuPhases::Name(static_cast<Common::CpuPhases::Phase>(i)),
			                    f.phase_ms[i]);
		}
		return text;
	}

	static std::string Segment(const CpuSample& a, const CpuSample& b) {
		const auto f    = Figures(a, b);
		std::string json = fmt::format("\"wall_ms\":{:.3f},\"cpu_ms\":{:.3f},\"work_cpu_ms\":{:.3f},"
		                               "\"instr_user\":{},\"ops\":{}",
		                               f.wall_ms, f.cpu_ms, f.work_ms, f.instr, f.ops);
		for (size_t i = 0; i < CpuCounters.size(); i++) {
			json += fmt::format(",\"{}\":{}", CpuCounters[i].second, f.counters[i]);
		}
		json += ",\"phases_ms\":{";
		for (int i = 1; i < Common::CpuPhases::PhaseCount; i++) {
			json += fmt::format("{}\"{}\":{:.3f}", i != 1 ? "," : "",
			                    Common::CpuPhases::Name(static_cast<Common::CpuPhases::Phase>(i)), f.phase_ms[i]);
		}
		json += "},\"phase_calls\":{";
		for (int i = 1; i < Common::CpuPhases::PhaseCount; i++) {
			json += fmt::format("{}\"{}\":{}", i != 1 ? "," : "",
			                    Common::CpuPhases::Name(static_cast<Common::CpuPhases::Phase>(i)), f.phase_calls[i]);
		}
		return json + "}";
	}

	// The 1 MiB chunks with a page the pass wrote, through the guest's mapping or the backing alias.
	void TouchWritten() {
		if (m_ranges == nullptr) return;
		const auto           base  = Memory::BackingAliasBase();
		const auto           count = Memory::BackingAliasSize() / PageBytes;
		constexpr uint64_t   Piece = 4096;
		std::vector<uint8_t> alias(count);
		Common::ParallelFor((count + Piece - 1) / Piece, [&](size_t piece) {
			const auto            first = piece * Piece;
			const auto            pages = std::min<uint64_t>(Piece, count - first);
			std::vector<uint64_t> entries(pages);
			if (!m_soft.Read(base + first * PageBytes, pages, entries.data())) return;
			for (uint64_t page = 0; page < pages; page++) {
				alias[first + page] = SoftDirty::Dirty(entries[page]) ? 1 : 0;
			}
		});
		struct Work {
			uint64_t start;
			uint64_t size;
		};
		std::vector<Work> work;
		for (const auto& range: *m_ranges) {
			for (uint64_t offset = 0; offset < range.size; offset += ChunkBytes) {
				work.push_back({range.start + offset, std::min(ChunkBytes, range.size - offset)});
			}
		}
		std::atomic<uint64_t> touched {0};
		Common::ParallelFor(work.size(), [&](size_t item) {
			const auto pages = (work[item].size + PageBytes - 1) / PageBytes;
			std::array<uint64_t, ChunkBytes / PageBytes> entries {};
			if (!m_soft.Read(work[item].start, pages, entries.data())) return;
			for (uint64_t page = 0; page < pages; page++) {
				bool written = SoftDirty::Dirty(entries[page]);
				if (!written) {
					const auto backing = Memory::BackingOffset(work[item].start + page * PageBytes);
					written = backing / PageBytes < alias.size() && alias[backing / PageBytes] != 0;
				}
				if (written) {
					Touch(work[item].start, 1);
					touched++;
					return;
				}
			}
		});
		std::printf("[cpu-replay]   %" PRIu64 " written chunks marked for restore\n", touched.load());
	}

	bool                                       m_on;
	bool                                       m_dirty = false;
	std::vector<std::string>                   m_arms;
	std::vector<std::vector<Figure>>           m_arm_figures;
	std::string                                m_toggle_file;
	size_t                                     m_current_arm = SIZE_MAX;
	SoftDirty                                  m_soft;
	const std::vector<Memory::CaptureRange>*   m_ranges = nullptr;
	std::string                                m_pass_json = "null";
	std::vector<Figure>                        m_steady;
};

bool ReadDisplay(int handle, std::vector<uint8_t>& rgba, uint32_t& width, uint32_t& height) {
	ImageInfo info {};
	if (!VideoOut::VideoOutCurrentImage(handle, &info)) return false;
	auto* renderer = AgcRenderer();
	bool  ok       = false;
	renderer->GetGpu().SendCommandSync([&] {
		Common::LockGuard       lock(renderer->GetMutex());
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
		auto&      image           = cache.GetImage(id);
		cache.UpdateImage(id);
		const auto format = image.backing.format;
		width             = info.extent.width;
		height            = info.extent.height;
		const auto bytes  = uint64_t {width} * height * 4;
		auto       download =
		    renderer->GetBufferCache().GetUtilityBuffer(MemoryUsage::Download).MapDownload(bytes, 4);
		vk::BufferImageCopy copy {};
		copy.bufferOffset     = download.offset;
		copy.imageSubresource = vk::ImageSubresourceLayers {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
		copy.imageExtent      = vk::Extent3D {width, height, 1};
		image.Download(std::span(&copy, 1), download.buffer->Handle(), download.offset, bytes);
		renderer->GetCommandScheduler().Finish();
		download.buffer->Invalidate(download.offset, bytes);
		rgba.resize(bytes);
		const auto* source = download.mapped;
		for (uint64_t pixel = 0; pixel < uint64_t {width} * height; pixel++) {
			const auto* texel = source + pixel * 4;
			auto*       out   = rgba.data() + pixel * 4;
			switch (format) {
				case vk::Format::eB8G8R8A8Unorm:
				case vk::Format::eB8G8R8A8Srgb:
					out[0] = texel[2], out[1] = texel[1], out[2] = texel[0], out[3] = 255;
					break;
				case vk::Format::eA2B10G10R10UnormPack32:
				case vk::Format::eA2R10G10B10UnormPack32: {
					uint32_t word = 0;
					std::memcpy(&word, texel, 4);
					const auto low  = static_cast<uint8_t>((word >> 2u) & 0xffu);
					const auto mid  = static_cast<uint8_t>((word >> 12u) & 0xffu);
					const auto high = static_cast<uint8_t>((word >> 22u) & 0xffu);
					const bool abgr = format == vk::Format::eA2B10G10R10UnormPack32;
					out[0] = abgr ? low : high, out[1] = mid, out[2] = abgr ? high : low, out[3] = 255;
					break;
				}
				default: out[0] = texel[0], out[1] = texel[1], out[2] = texel[2], out[3] = 255; break;
			}
		}
		ok = true;
	});
	return ok;
}

} // namespace

bool Enabled() noexcept {
	return Active() != nullptr;
}

namespace {
std::atomic<bool> g_replaying {false};
} // namespace

bool Replaying() noexcept {
	return g_replaying.load(std::memory_order_acquire);
}

void NoteFlip() noexcept {
	const auto flip = Flips().fetch_add(1, std::memory_order_acq_rel) + 1;
	if (Active() != nullptr) When().OnFlip(flip);
	auto& replay = Replay();
	if (replay.replaying) {
		const auto      now = NowNs();
		std::lock_guard lock(replay.mutex);
		replay.flip_times.push_back(now);
		if (replay.cpu_only) replay.flip_samples.push_back(TakeCpuSample(now));
	}
}

void Submit(uint32_t queue, const uint32_t* commands, uint32_t dwords) {
	RecordCall(CallKind::Submit,
	           {queue, static_cast<int64_t>(reinterpret_cast<uintptr_t>(commands)), dwords});
}

void ReleaseRewind(const uint32_t* rewind) {
	RecordCall(CallKind::ReleaseRewind, {static_cast<int64_t>(reinterpret_cast<uintptr_t>(rewind))});
}

void SuspendPoint() {
	RecordCall(CallKind::SuspendPoint, {});
}

void ShaderMapped(uint64_t address, const ShaderMappedData& data) {
	auto* recorder = Active();
	if (recorder == nullptr) return;
	auto call = ShaderCall(address, data);
	{
		std::lock_guard mapped(Mapped().mutex);
		std::copy_n(call.args.begin(), 7, Mapped().shaders[address].begin());
	}
	recorder->Record(std::move(call));
}

void VideoOutCall(VideoOutCallKind kind, std::span<const int64_t> args, std::span<const uint8_t> blob) {
	auto* recorder = Active();
	if (recorder == nullptr) return;
	Call call;
	call.kind = CallKind::VideoOut;
	call.args.push_back(static_cast<int64_t>(kind));
	call.args.insert(call.args.end(), args.begin(), args.end());
	call.blob.assign(blob.begin(), blob.end());
	recorder->Record(std::move(call));
}

void RunReplay(const ReplayOptions& options) {
	g_replaying.store(true, std::memory_order_release);
	int exit_code = 0;
	// KYTY_REPLAY_CPU_ONLY=1: the command thread's CPU work only, no GPU work (see CpuReplay).
	const bool cpu_only = EnvNumber("KYTY_REPLAY_CPU_ONLY", 0) != 0;
	if (cpu_only) {
		Common::NullGpu::Enable();
		Common::CpuPhases::Enable(EnvNumber("KYTY_CPU_PHASES", 1) != 0);
		Replay().cpu_only = true;
		std::printf("[replay] CPU-only: command buffers are recorded but never run on the GPU, "
		            "readbacks keep the recorded guest memory; phases %s\n",
		            Common::CpuPhases::Enabled() ? "on" : "off (KYTY_CPU_PHASES=0)");
	}
	CpuReport cpu_report(cpu_only);
	{
		GuardOutput() = options.output;
		std::filesystem::create_directories(options.output);
		StartMemorySampler();
		Phase() = "map";
		const auto& dir = options.capture;
		if (!std::filesystem::exists(dir / "header.json")) {
			Fatal("no finished capture in " + dir.string());
		}
		std::filesystem::create_directories(options.output);
		// Ranges and physical blocks.
		const auto                   bytes = ReadFile(dir / "ranges.bin");
		size_t                       at    = 0;
		std::vector<Memory::CaptureRange>    ranges(Take<uint32_t>(bytes, at));
		for (auto& range: ranges) range = Take<Memory::CaptureRange>(bytes, at);
		std::vector<Memory::CapturePhysical> physical(Take<uint32_t>(bytes, at));
		for (auto& block: physical) block = Take<Memory::CapturePhysical>(bytes, at);
		uint32_t physical_failed = 0;
		for (const auto& block: physical) physical_failed += Memory::ReplayAllocatePhysical(block) ? 0 : 1;
		uint32_t skipped = 0;
		for (const auto& range: ranges) {
			if (!Memory::ReplayMapRange(range)) skipped++;
		}
		cpu_report.SetRanges(&ranges);
		Phase()               = "load";
		const auto load_start = NowNs();
		auto       calls      = ReadCalls(dir / "calls.bin");
		const auto listed     = static_cast<uint64_t>(
		    std::count_if(calls.begin(), calls.end(),
		                  [](const Call& call) { return call.kind == CallKind::Shader; }));
		ScanForShaders() = listed == 0;
		const auto chunks     = LoadSnapshot(dir / "snapshot.bin", false);
		std::printf("[replay] %zu ranges (%u not mapped), %zu physical blocks (%u not placed), %" PRIu64
		            " snapshot chunks, %" PRIu64 " shaders (%s), %zu calls, loaded in %.1f s\n",
		            ranges.size(), skipped, physical.size(), physical_failed, chunks,
		            listed != 0 ? listed : ShadersFound().load(),
		            listed != 0 ? "as the game mapped them" : "found by scanning memory", calls.size(),
		            static_cast<double>(NowNs() - load_start) / 1e9);
		std::printf("[replay] resident after load: %.2f GiB\n", RssGiB());
		for (const auto& call: calls) {
			if (call.kind == CallKind::Shader && call.args.size() >= 7) {
				NoteShader(static_cast<uint64_t>(call.args[0]), static_cast<uint32_t>(call.args[1]),
				           static_cast<uint32_t>(call.args[5]));
			}
		}
		if (!options.shaders.empty()) {
			DumpShaders(options.shaders);
			std::fflush(stdout);
			std::quick_exit(0);
		}

		auto& gpu         = Gpu();
		int   main_handle = -1;
		// Packets a queue is said to have executed before its first recorded submission belong to
		// commands that were running when the capture started (captures made before the recorder
		// left those out): the replay has no such commands and counts from the first submission.
		{
			std::array<uint64_t, GuestGpu::PacingQueues> tail {};
			std::array<bool, GuestGpu::PacingQueues>     submitted {};
			for (auto& call: calls) {
				if (call.kind == CallKind::Submit) {
					const auto queue = PacingQueue(static_cast<uint32_t>(call.args[0]));
					if (queue < GuestGpu::PacingQueues) submitted[queue] = true;
				}
				for (auto& wait: call.waits) {
					if (wait.kind != Wait::Packets || wait.queue >= GuestGpu::PacingQueues) continue;
					if (!submitted[wait.queue]) tail[wait.queue] = std::max(tail[wait.queue], wait.completed);
					wait.completed -= std::min(wait.completed, tail[wait.queue]);
				}
			}
		}
		// Version 2 captures hold the packets the GPU had executed at every memory record.
		const auto header = ReadFile(dir / "header.json");
		const bool paced  = std::string(header.begin(), header.end()).find("\"version\":1,") ==
		                    std::string::npos;
		if (!paced) {
			std::printf("[replay] capture without packet counts (version 1): memory records are "
			            "applied as early as the submissions allow\n");
		}
		std::map<int64_t, int> handles; // recorded handle -> replay handle
		uint64_t               suspend_points = 0; // issued (all passes)
		std::ofstream          report(options.output / "replay.json");
		report << "{\"capture\":" << JsonString(dir.string()) << ",\"passes\":[";
		// Frame intervals (flip to flip) and pass times of the passes after the first, which
		// compile nothing new; with one pass, that pass.
		std::vector<double> steady_frames;
		std::vector<double> steady_passes;
		std::vector<double> steady_memory;
		std::vector<double> steady_gpu_cpu;
		uint32_t            passes_done = 0;
		for (uint32_t pass = 0; pass < std::max(1u, options.repeat); pass++) {
			if (pass != 0) LoadSnapshot(dir / "snapshot.bin", true);
			Pacing pacing;
			pacing.paced = paced;
			gpu.SendCommandSync([&] { gpu.MarkPacketEpoch(); });
			// KYTY_PSVI_GOLD=1 in a replay (first pass): golden passes of the replayed frames into
			// <replay-out>/gold (the replay has no start suspend point and ends without one).
			if (pass == 0 && PsviGold::Enabled()) {
				gpu.SendCommandSync([&] { PsviGold::CaptureStart(options.output / "gold", UINT32_MAX, false); });
			}
			for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
				pacing.submissions[queue] = gpu.AcceptedSubmissions(queue);
				pacing.packets[queue]     = gpu.ExecutedPackets(queue);
				// Captures with packet counts: nothing runs before the first memory record.
				if (paced) gpu.SetPacketLimit(queue, pacing.packets[queue]);
			}
			if (cpu_only) cpu_report.BeforePass(pass);
			{
				std::lock_guard lock(Replay().mutex);
				Replay().flip_times.clear();
				Replay().flip_samples.clear();
				Replay().replaying = true;
			}
			bool       started     = false;
			uint64_t   submissions = 0;
			// Replay overhead inside the pass: recorded memory written between GPU packets (wall
			// time of each synchronous step), which the game itself did not wait for.
			uint64_t   memory_records = 0;
			uint64_t   memory_ns      = 0;
			const auto gpu_cpu_start     = GpuThreadCpuNs();
			const auto process_cpu_start = CpuNs(true);
			const auto pass_start        = NowNs();
			const auto cpu_start         = TakeCpuSample(pass_start);
			Phase()                      = "calls";
			for (const auto& call: calls) {
				WaitFor(call.waits, pacing, call.ordinal);
				switch (call.kind) {
					case CallKind::Memory: {
						// Between two packets of the GPU, as one step: the guest wrote a chained
						// buffer before it released the REWIND in front of it, but the pages of a
						// record are in no such order, and a GPU that ran meanwhile would follow
						// the released REWIND into a buffer that is not there yet.
						const auto pages        = Blob(call);
						const auto memory_start = NowNs();
						gpu.SendCommandSync([&] {
							const Common::CpuPhases::Scope phase(Common::CpuPhases::Phase::ReplayMemory);
							ApplyPages(pages);
						});
						memory_ns += NowNs() - memory_start;
						memory_records++;
						break;
					}
					case CallKind::Submit: {
						auto*      commands = reinterpret_cast<const uint32_t*>(call.args[1]);
						const auto queue    = static_cast<uint32_t>(call.args[0]);
						const auto dwords   = static_cast<uint32_t>(call.args[2]);
						if (queue == 0) {
							gpu.Submit({commands, dwords});
						} else {
							gpu.SubmitCompute(queue, {commands, dwords});
						}
						submissions++;
						break;
					}
					case CallKind::ReleaseRewind:
						gpu.ReleaseRewind(reinterpret_cast<const uint32_t*>(call.args[0]));
						break;
					case CallKind::SuspendPoint:
						// CPU-only replay: SuspendPoint blocks until the previous point ran; a
						// queue in front of it may wait for GPU-written bytes.
						if (cpu_only) {
							StallWatch  watch;
							CpuWatchdog watchdog;
							const auto  until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
							while (gpu.SuspendPointsDone() < suspend_points &&
							       std::chrono::steady_clock::now() < until) {
								watchdog.Fire();
								if (watch.Stalled()) {
									// The recorded counts lag behind a suspend point: the graphics
									// queue may run to it (and stops right after it below).
									pacing.releases++;
									gpu.SetPacketLimit(0, UINT64_MAX);
									gpu.SetWaitReleases(GuestGpu::PacingQueues);
									watch = StallWatch();
								}
								std::this_thread::sleep_for(std::chrono::microseconds(50));
							}
							gpu.SetWaitReleases(0);
							if (watchdog.Released()) {
								HoldQueues(pacing);
							} else if (paced) {
								gpu.SetPacketLimit(0, std::max(gpu.ExecutedPackets(0), pacing.packets[0]));
							}
							if (gpu.SuspendPointsDone() < suspend_points) {
								std::printf("[replay] CPU-only: suspend point %" PRIu64 " not reached:\n%s",
								            suspend_points, gpu.DescribeUnfinished().c_str());
								std::fflush(stdout);
							}
						}
						gpu.SuspendPoint();
						suspend_points++;
						break;
					case CallKind::Start: started = true; break;
					case CallKind::Shader: {
						if (call.args.size() < 7) break;
						ShaderMappedData map;
						map.type      = static_cast<Prospero::ShaderBinaryType>(call.args[1]);
						map.user_data = reinterpret_cast<ShaderUserData*>(call.args[2]);
						map.input_semantics     = reinterpret_cast<ShaderSemantic*>(call.args[3]);
						map.num_input_semantics = static_cast<uint32_t>(call.args[4]);
						map.code_size_bytes     = static_cast<uint32_t>(call.args[5]);
						map.scratch_size_dwords = static_cast<uint32_t>(call.args[6]);
						ShaderMapUserData(static_cast<uint64_t>(call.args[0]), map);
						break;
					}
					case CallKind::VideoOut: {
						const auto kind = static_cast<VideoOutCallKind>(call.args[0]);
						const auto map  = [&](int64_t handle) {
							const auto found = handles.find(handle);
							return found != handles.end() ? found->second : static_cast<int>(handle);
						};
						const bool setup = kind != VideoOutCallKind::SubmitFlip &&
						                   kind != VideoOutCallKind::SetFlipRate;
						if (pass != 0 && setup) break;
						// Captures from before this rule kept the flips made before the start.
						if (!started && kind == VideoOutCallKind::SubmitFlip) break;
						switch (kind) {
							case VideoOutCallKind::Open: {
								const int handle = VideoOut::VideoOutOpen(
								    255, static_cast<int>(call.args[1]), static_cast<int>(call.args[2]), nullptr);
								handles[call.args[3]] = handle;
								if (handle != call.args[3]) {
									// Flip packets in the command buffers name the recorded handle.
									std::fprintf(stderr,
									             "[replay] video out handle %d differs from the recorded %" PRId64
									             "\n",
									             handle, call.args[3]);
								}
								if (main_handle < 0 && call.args[1] == 0) main_handle = handle;
								break;
							}
							case VideoOutCallKind::Close: VideoOut::VideoOutClose(map(call.args[1])); break;
							case VideoOutCallKind::RegisterBuffers2: {
								// The buffers (four pointers each), then the attribute.
								const auto  blob = Blob(call);
								const auto* buffers =
								    reinterpret_cast<const VideoOut::VideoOutBuffers*>(blob.data());
								const auto* attribute = reinterpret_cast<const VideoOut::VideoOutBufferAttribute2*>(
								    blob.data() + 32 * call.args[4]);
								VideoOut::VideoOutRegisterBuffers2(
								    map(call.args[1]), static_cast<int>(call.args[2]),
								    static_cast<int>(call.args[3]), buffers, static_cast<int>(call.args[4]),
								    attribute, static_cast<int>(call.args[5]), nullptr);
								break;
							}
							case VideoOutCallKind::SubmitChangeBufferAttribute2:
								VideoOut::VideoOutSubmitChangeBufferAttribute2(
								    map(call.args[1]), static_cast<int>(call.args[2]),
								    reinterpret_cast<const VideoOut::VideoOutBufferAttribute2*>(Blob(call).data()),
								    nullptr);
								break;
							case VideoOutCallKind::UnregisterBuffers:
								VideoOut::VideoOutUnregisterBuffers(map(call.args[1]),
								                                    static_cast<int>(call.args[2]));
								break;
							case VideoOutCallKind::SetFlipRate:
								VideoOut::VideoOutSetFlipRate(map(call.args[1]), static_cast<int>(call.args[2]));
								break;
							case VideoOutCallKind::SetFlipMaster:
								VideoOut::VideoOutSetFlipMaster(map(call.args[1]), map(call.args[2]));
								break;
							case VideoOutCallKind::SubmitFlip:
								VideoOut::VideoOutSubmitFlip(map(call.args[1]), static_cast<int>(call.args[2]),
								                             static_cast<int>(call.args[3]), call.args[4]);
								break;
						}
						break;
					}
					case CallKind::FrameEnd:
					case CallKind::End: break;
				}
				// KYTY_REPLAY_WATCH=<hex address>: the calls after which a guest dword changed.
				static const uint64_t watch_address = EnvNumber("KYTY_REPLAY_WATCH", 0);
				if (watch_address != 0) {
					static uint32_t watched = 0xdeadbeefu;
					uint32_t        value   = 0;
					std::memcpy(&value, reinterpret_cast<const void*>(watch_address), 4);
					if (value != watched) {
						std::printf("[replay] watch 0x%" PRIx64 " = 0x%08x after call %" PRIu64 " (kind %u)\n",
						            watch_address, value, call.ordinal, static_cast<unsigned>(call.kind));
						watched = value;
					}
				}
			}
			static_cast<void>(started);
			for (uint32_t queue = 0; queue < GuestGpu::PacingQueues; queue++) {
				gpu.SetPacketLimit(queue, UINT64_MAX);
			}
			const bool finished = WaitForGpu();
			if (pass == 0 && PsviGold::Window()) gpu.SendCommandSync([] { PsviGold::CaptureEnd(); });
			if (!finished) {
				// A further pass or the image would only show what the unfinished frame left.
				std::printf("[replay] the GPU did not finish the recorded commands:\n%s",
				            gpu.DescribeUnfinished().c_str());
				exit_code = 4;
			}
			// Flips complete at a vblank after the GPU is done with them.
			for (const auto& [recorded, handle]: handles) {
				const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
				while (VideoOut::VideoOutIsFlipPending(handle) > 0 &&
				       std::chrono::steady_clock::now() < deadline) {
					std::this_thread::sleep_for(std::chrono::milliseconds(1));
				}
			}
			const auto pass_ns        = NowNs() - pass_start;
			const auto gpu_cpu_ns     = GpuThreadCpuNs() - gpu_cpu_start;
			const auto process_cpu_ns = CpuNs(true) - process_cpu_start;
			const auto            cpu_end = TakeCpuSample(NowNs());
			std::vector<uint64_t> flips;
			std::vector<CpuSample> flip_samples;
			{
				std::lock_guard lock(Replay().mutex);
				flips              = Replay().flip_times;
				flip_samples       = Replay().flip_samples;
				Replay().replaying = false;
			}
			if (cpu_only) {
				cpu_report.AfterPass(pass, cpu_start, flip_samples, cpu_end,
				                     static_cast<double>(memory_ns) / 1e6, finished,
				                     cpu_report.Steady(pass, options.repeat));
			}
			std::printf("[replay] pass %u: %.3f s, %" PRIu64 " submissions, %zu flips, %" PRIu64
			            " pacing timeouts, resident %.2f GiB\n",
			            pass + 1, static_cast<double>(pass_ns) / 1e9, submissions, flips.size(),
			            pacing.timeouts, RssGiB());
			std::printf("[replay]   pacing: %" PRIu64 " waits ended with the GPU parked\n", pacing.stalls);
			if (cpu_only) {
				std::printf("[replay]   CPU-only: %" PRIu64 " stalls answered with wait releases, %" PRIu64
				            " WAIT_REG_MEM released in total, watchdog fired %" PRIu64 " times in total\n",
				            pacing.releases, gpu.ReleasedWaits(), CpuWatchdog::Fired());
			}
			std::printf("[replay]   memory: %" PRIu64 " records written in %.1f ms (replay overhead)\n",
			            memory_records, static_cast<double>(memory_ns) / 1e6);
			// CPU times do not depend on what else the machine runs, unlike the wall time.
			std::printf("[replay]   CPU: GPU command thread %.3f s, process %.3f s\n",
			            static_cast<double>(gpu_cpu_ns) / 1e9, static_cast<double>(process_cpu_ns) / 1e9);
			report << (pass != 0 ? "," : "") << "{\"seconds\":" << static_cast<double>(pass_ns) / 1e9
			       << ",\"gpu_thread_cpu_seconds\":" << static_cast<double>(gpu_cpu_ns) / 1e9
			       << ",\"process_cpu_seconds\":" << static_cast<double>(process_cpu_ns) / 1e9
			       << ",\"memory_records\":" << memory_records
			       << ",\"memory_ms\":" << static_cast<double>(memory_ns) / 1e6
			       << ",\"submissions\":" << submissions << ",\"timeouts\":" << pacing.timeouts
			       << ",\"stalls\":" << pacing.stalls << ",\"finished\":" << (finished ? "true" : "false")
			       << ",\"flip_ms\":[";
			std::vector<double> intervals;
			for (size_t i = 0; i < flips.size(); i++) {
				const auto ms = static_cast<double>(flips[i] - (i == 0 ? pass_start : flips[i - 1])) / 1e6;
				report << (i != 0 ? "," : "") << ms;
				std::printf("[replay]   frame %zu: %.1f ms\n", i + 1, ms);
				// The first flip also counts the pass's set-up; only flip-to-flip intervals.
				if (i != 0) intervals.push_back(ms);
			}
			report << "],\"frames\":" << StatsJson(Stats(intervals));
			if (cpu_only) report << ",\"cpu\":" << cpu_report.PassJson();
			report << "}";
			passes_done++;
			const bool steady = options.repeat <= 1 || pass != 0;
			if (finished && steady) {
				steady_frames.insert(steady_frames.end(), intervals.begin(), intervals.end());
				steady_passes.push_back(static_cast<double>(pass_ns) / 1e6);
				steady_gpu_cpu.push_back(static_cast<double>(gpu_cpu_ns) / 1e6);
				steady_memory.push_back(static_cast<double>(memory_ns) / 1e6);
			}
			if (!finished) break;
		}
		report << "]";
		{
			const auto frames = Stats(steady_frames);
			const auto passes = Stats(steady_passes);
			const auto gpu    = Stats(steady_gpu_cpu);
			report << ",\"steady\":{\"passes\":" << steady_passes.size()
			       << ",\"frame_ms\":" << StatsJson(frames) << ",\"pass_ms\":" << StatsJson(passes)
			       << ",\"gpu_thread_cpu_ms\":" << StatsJson(gpu)
			       << ",\"memory_ms\":" << StatsJson(Stats(steady_memory)) << "}";
			if (cpu_only) {
				report << ",\"cpu_steady\":" << cpu_report.SteadyJson();
				report << ",\"cpu_arms\":" << cpu_report.ArmsJson();
			}
			std::printf(
			    "[replay] steady (%zu of %u passes): frame %.2f ms median, p95 %.2f, stdev %.2f "
			    "(%zu intervals); pass %.1f ms median, of it %.1f ms writing recorded memory; GPU "
			    "command thread CPU %.1f ms median\n",
			    steady_passes.size(), passes_done, frames.median, frames.p95, frames.stdev,
			    frames.count, passes.median, Stats(steady_memory).median, gpu.median);
		}
		// The image the main port shows at the end.
		std::vector<uint8_t> rgba;
		uint32_t             width  = 0;
		uint32_t             height = 0;
		if (cpu_only) {
			// Nothing was rendered.
			std::printf("[replay] CPU-only: no display image\n");
		} else if (main_handle >= 0 && ReadDisplay(main_handle, rgba, width, height)) {
			WriteImage(options.output, "frame", rgba, width, height);
			std::printf("[replay] display %ux%u written to %s (hash %016" PRIx64 ")\n", width,
			            height, (options.output / "frame.png").string().c_str(),
			            XXH3_64bits(rgba.data(), rgba.size()));
			// Against the image the game showed at the end of the capture, when it has one.
			const auto reference = dir / "reference.rgba";
			if (std::filesystem::exists(reference)) {
				const auto expected = ReadFile(reference);
				if (expected.size() == rgba.size()) {
					std::vector<uint8_t> diff;
					const auto           match = CompareImages(expected, rgba, &diff);
					WriteImage(options.output, "diff", diff, width, height, false);
					const auto psnr = std::isfinite(match.psnr) ? fmt::format("{:.2f}", match.psnr)
					                                            : std::string("null");
					report
					    << ",\"image\":"
					    << fmt::format(
					           "{{\"width\":{},\"height\":{},\"identical\":{:.6f},\"max_diff\":{},"
					           "\"mean_diff\":{:.4f},\"psnr_db\":{}}}",
					           width, height, match.identical, match.max_diff, match.mean_diff,
					           psnr);
					std::printf(
					    "[replay] image vs game: %.2f%% identical pixels, max channel diff %u, "
					    "mean %.3f, PSNR %s dB (diff.png)\n",
					    match.identical * 100.0, match.max_diff, match.mean_diff,
					    std::isfinite(match.psnr) ? psnr.c_str() : "inf");
				} else {
					std::printf(
					    "[replay] reference image has another size (%zu bytes, replay %zu)\n",
					    expected.size(), rgba.size());
				}
			}
		} else {
			std::printf("[replay] no display image to read\n");
			exit_code = 2;
		}
		report << ",\"exit_code\":" << exit_code << "}\n";
	}
	std::fflush(stdout);
	std::fflush(stderr);
	std::quick_exit(exit_code);
}

} // namespace Libs::Graphics::FrameCapture
