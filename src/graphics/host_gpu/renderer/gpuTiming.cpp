#include "graphics/host_gpu/renderer/gpuTiming.h"

#include "common/cpuReplay.h"
#include "common/logging/log.h"
#include "common/runtimeToggles.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fmt/format.h>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::GpuTiming {

namespace {

using Clock = std::chrono::steady_clock;

enum class Queue : uint8_t { Graphics, Copy, Count };

constexpr uint32_t MainQueries  = 16384; // Main buffers: start, end and two marks per op.
constexpr uint32_t SmallQueries = 256;   // Detached and copy-queue buffers.
constexpr size_t   MaxChunks    = 1024;  // Query pools at most (~128 KiB each for main buffers).

constexpr std::array<const char*, static_cast<size_t>(Category::Count)> CategoryNames {
    "emu_other", "guest_draw", "guest_disp", "readback", "upload",     "detile",
    "img_copy",  "clear",      "raytrace",   "ind_prepass", "fault_track", "upscaler", "probe_top"};
constexpr std::array<const char*, static_cast<size_t>(BufferKind::Count)> KindNames {"main", "detached",
                                                                                     "copyq"};

struct Op {
	uint64_t hash;
	Category category;
};

struct Chunk {
	vk::QueryPool     pool     = nullptr;
	uint32_t          capacity = 0;
	uint32_t          used     = 0;
	uint32_t          dirty    = 0; // Queries that may hold a value since the last reset.
	uint32_t          dropped  = 0;
	BufferKind        kind     = BufferKind::Main;
	bool              ops      = false;
	std::vector<Op>   ops_list; // ops_list[i]: the region query i opens.
	Clock::time_point ended_at {};
};

struct Program {
	uint64_t ticks = 0;
	uint64_t count = 0;
	Category category {};
};

struct Window {
	std::array<std::vector<std::pair<uint64_t, uint64_t>>, static_cast<size_t>(Queue::Count)> intervals;
	std::array<uint64_t, static_cast<size_t>(Category::Count)>   category_ticks {};
	std::array<uint64_t, static_cast<size_t>(Category::Count)>   category_ops {};
	std::array<uint64_t, static_cast<size_t>(BufferKind::Count)> kind_ticks {};
	std::array<uint64_t, static_cast<size_t>(BufferKind::Count)> kind_buffers {};
	std::unordered_map<uint64_t, Program>                        programs;
	uint64_t bare_buffers = 0; // Main buffers without a single mark (barriers/copies only).
	uint64_t bare_ticks   = 0;
	uint64_t stamps       = 0;
	uint64_t dropped      = 0;
	uint64_t ops_on       = 0; // Buffers recorded with per-op marks on / off.
	uint64_t ops_off      = 0;
	// Region durations by group (guest draw, guest dispatch, named emulator work, emu_other) and
	// size (<5 us, <20 us, <100 us, <1 ms, more): time and count.
	std::array<std::array<uint64_t, 5>, 4> hist_ticks {};
	std::array<std::array<uint64_t, 5>, 4> hist_count {};
};

GraphicContext*         g_graphics = nullptr;
std::mutex              g_mutex;
std::condition_variable g_wake;
bool                    g_stop       = false;
std::thread*            g_thread     = nullptr;
bool                    g_host_reset = false;
std::array<bool, static_cast<size_t>(Queue::Count)> g_queue_ok {};
uint64_t                g_mask   = ~uint64_t {0};
double                  g_period = 1.0; // Nanoseconds per tick.
double                  g_report_seconds = 5.0;
double                  g_total_from     = 70.0; // KYTY_GPU_TIMING_TOTAL_FROM: seconds after start.
std::array<uint64_t, 4> g_hist_edges {};         // Ticks of 5 us, 20 us, 100 us, 1 ms.

std::vector<Chunk*>                           g_chunks; // All of them (freed at shutdown).
std::array<std::vector<Chunk*>, 2>            g_free;   // [0] main size, [1] small size.
std::unordered_map<VkCommandBuffer, Chunk*>   g_open;
std::deque<Chunk*>                            g_ended;
std::atomic<uint64_t>                         g_generation {1};
std::atomic<uint64_t>                         g_flips {0};
std::atomic<uint64_t>                         g_unmeasured {0}; // Buffers without a free query pool.
std::atomic<uint64_t>                         g_unknown_marks {0};

struct ThreadCache {
	VkCommandBuffer command    = VK_NULL_HANDLE;
	Chunk*          chunk      = nullptr;
	uint64_t        generation = 0;
};
thread_local ThreadCache t_cache;

Queue QueueOf(BufferKind kind) {
	return kind == BufferKind::CopyQueue ? Queue::Copy : Queue::Graphics;
}

int SizeClass(BufferKind kind) {
	return kind == BufferKind::Main ? 0 : 1;
}

// Caller holds g_mutex.
Chunk* TakeChunk(BufferKind kind) {
	auto& free = g_free[SizeClass(kind)];
	if (!free.empty()) {
		auto* chunk = free.back();
		free.pop_back();
		return chunk;
	}
	if (g_chunks.size() >= MaxChunks) {
		return nullptr;
	}
	auto* chunk     = new Chunk;
	chunk->capacity = kind == BufferKind::Main ? MainQueries : SmallQueries;
	vk::QueryPoolCreateInfo info {};
	info.queryType  = vk::QueryType::eTimestamp;
	info.queryCount = chunk->capacity;
	if (g_graphics->device.createQueryPool(&info, nullptr, &chunk->pool) != vk::Result::eSuccess) {
		delete chunk;
		return nullptr;
	}
	if (g_host_reset) {
		g_graphics->device.resetQueryPool(chunk->pool, 0, chunk->capacity);
		chunk->dirty = 0;
	} else {
		chunk->dirty = chunk->capacity;
	}
	g_chunks.push_back(chunk);
	return chunk;
}

// Caller holds g_mutex. A chunk whose queries the GPU will not write any more. `executed`: its
// buffer ran (so did the reset it recorded without host reset); else it was never submitted.
void Recycle(Chunk* chunk, bool executed) {
	chunk->dirty = executed ? chunk->used : std::max(chunk->dirty, chunk->used);
	if (g_host_reset && chunk->dirty != 0) {
		g_graphics->device.resetQueryPool(chunk->pool, 0, chunk->dirty);
		chunk->dirty = 0;
	}
	chunk->used    = 0;
	chunk->dropped = 0;
	chunk->ops_list.clear();
	g_free[chunk->capacity == MainQueries ? 0 : 1].push_back(chunk);
}

Chunk* Lookup(vk::CommandBuffer command) {
	const auto handle     = static_cast<VkCommandBuffer>(command);
	const auto generation = g_generation.load(std::memory_order_acquire);
	if (t_cache.command == handle && t_cache.generation == generation) {
		return t_cache.chunk;
	}
	Chunk* chunk = nullptr;
	{
		std::scoped_lock lock {g_mutex};
		if (const auto it = g_open.find(handle); it != g_open.end()) {
			chunk = it->second;
		}
	}
	t_cache = {handle, chunk, generation};
	return chunk;
}

// Reader thread only.
struct Unwrapper {
	bool     have     = false;
	uint64_t last_raw = 0;
	uint64_t last_abs = 0;

	uint64_t operator()(uint64_t raw) {
		raw &= g_mask;
		if (g_mask == ~uint64_t {0}) {
			return raw;
		}
		if (!have) {
			have     = true;
			last_raw = raw;
			last_abs = raw;
			return raw;
		}
		const uint64_t forward = (raw - last_raw) & g_mask;
		if (forward <= g_mask / 2) {
			last_abs += forward;
			last_raw = raw;
			return last_abs;
		}
		return last_abs - ((last_raw - raw) & g_mask);
	}
};

Unwrapper                              g_unwrap;
Window                                 g_window;
std::unordered_map<uint64_t, std::string> g_names;

void LoadNames() {
	const char* path = std::getenv("KYTY_GPU_TIMING_NAMES");
	if (path == nullptr || path[0] == 0) {
		return;
	}
	std::ifstream in(path);
	std::string   line;
	while (std::getline(in, line)) {
		const auto tab = line.find('\t');
		if (tab == std::string::npos) continue;
		char*          end  = nullptr;
		const uint64_t hash = std::strtoull(line.c_str(), &end, 16);
		if (end == line.c_str()) continue;
		auto name = line.substr(tab + 1);
		if (const auto tab2 = name.find('\t'); tab2 != std::string::npos) name.resize(tab2);
		g_names.emplace(hash, std::move(name));
	}
}

// Reads one ended chunk's results; false while the GPU has not written all of them.
bool Resolve(Chunk& chunk) {
	if (chunk.used < 2) {
		return true;
	}
	std::vector<uint64_t> data(size_t {chunk.used} * 2);
	const auto            result = g_graphics->device.getQueryPoolResults(
        chunk.pool, 0, chunk.used, data.size() * sizeof(uint64_t), data.data(), 2 * sizeof(uint64_t),
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
	if (result != vk::Result::eSuccess && result != vk::Result::eNotReady) {
		return false;
	}
	for (uint32_t i = 0; i < chunk.used; i++) {
		if (data[size_t {i} * 2 + 1] == 0) {
			return false;
		}
	}
	auto&                 w = g_window;
	std::vector<uint64_t> ts(chunk.used);
	for (uint32_t i = 0; i < chunk.used; i++) {
		ts[i] = g_unwrap(data[size_t {i} * 2]);
	}
	const uint64_t start = ts.front();
	const uint64_t end   = std::max(ts.back(), start);
	const auto     kind  = static_cast<size_t>(chunk.kind);
	w.intervals[static_cast<size_t>(QueueOf(chunk.kind))].emplace_back(start, end);
	w.kind_ticks[kind] += end - start;
	w.kind_buffers[kind]++;
	w.stamps += chunk.used;
	w.dropped += chunk.dropped;
	(chunk.ops ? w.ops_on : w.ops_off)++;
	if (chunk.kind == BufferKind::Main && chunk.used == 2 && chunk.ops) {
		w.bare_buffers++;
		w.bare_ticks += end - start;
	}
	for (uint32_t i = 0; i + 1 < chunk.used; i++) {
		const uint64_t delta    = ts[i + 1] > ts[i] ? ts[i + 1] - ts[i] : 0;
		const auto&    op       = chunk.ops_list[i];
		const auto     category = static_cast<size_t>(op.category);
		w.category_ticks[category] += delta;
		if (i != 0) {
			w.category_ops[category]++;
			const size_t group  = op.category == Category::GuestDraw       ? 0
			                      : op.category == Category::GuestDispatch ? 1
			                      : op.category == Category::EmuOther      ? 3
			                                                               : 2;
			size_t       bucket = 0;
			while (bucket < g_hist_edges.size() && delta >= g_hist_edges[bucket]) {
				bucket++;
			}
			w.hist_ticks[group][bucket] += delta;
			w.hist_count[group][bucket]++;
		}
		if (op.category == Category::GuestDraw || op.category == Category::GuestDispatch) {
			auto& program = w.programs[op.hash];
			program.ticks += delta;
			program.count++;
			program.category = op.category;
		}
	}
	return true;
}

struct Busy {
	uint64_t busy      = 0;
	uint64_t gaps      = 0; // Idle time between the first start and the last end.
	uint64_t gap_count = 0; // Gaps of 0.5 ms or more.
	uint64_t gap_big   = 0; // Their time.
	uint64_t gap_max   = 0;
};

Busy Union(std::vector<std::pair<uint64_t, uint64_t>> intervals) {
	Busy busy;
	if (intervals.empty()) {
		return busy;
	}
	std::sort(intervals.begin(), intervals.end());
	const auto half_ms = static_cast<uint64_t>(500000.0 / g_period);
	uint64_t   begin   = intervals[0].first;
	uint64_t   end     = intervals[0].second;
	const auto close   = [&] { busy.busy += end - begin; };
	for (size_t i = 1; i < intervals.size(); i++) {
		const auto& [s, e] = intervals[i];
		if (s > end) {
			close();
			const uint64_t gap = s - end;
			busy.gaps += gap;
			busy.gap_max = std::max(busy.gap_max, gap);
			if (gap >= half_ms) {
				busy.gap_count++;
				busy.gap_big += gap;
			}
			begin = s;
			end   = e;
		} else {
			end = std::max(end, e);
		}
	}
	close();
	return busy;
}

void Report(double seconds, uint64_t frames, double t) {
	auto&        w   = g_window;
	const double f   = static_cast<double>(std::max<uint64_t>(frames, 1));
	const auto   ms  = [&](uint64_t ticks) { return static_cast<double>(ticks) * g_period / 1e6 / f; };
	const auto   gfx = Union(w.intervals[0]);
	const auto   cq  = Union(w.intervals[1]);
	auto         all_intervals = w.intervals[0];
	all_intervals.insert(all_intervals.end(), w.intervals[1].begin(), w.intervals[1].end());
	const auto   all = Union(std::move(all_intervals));
	const char*  ops = w.ops_off == 0 ? "on" : (w.ops_on == 0 ? "off" : "mixed");
	std::string  line = fmt::format(
        "[gpu-time] t={:.0f} secs={:.1f} frames={} frame_ms={:.2f} ops={} | gfx busy={:.2f} ms/f "
         "idle_in_span={:.2f} gaps>=0.5ms={:.2f}/f ({:.2f} ms/f) max_gap={:.2f}ms | copyq busy={:.2f} "
         "| all busy={:.2f} | spans",
        t, seconds, frames, frames != 0 ? seconds * 1000.0 / static_cast<double>(frames) : 0.0, ops,
        ms(gfx.busy), ms(gfx.gaps), static_cast<double>(gfx.gap_count) / f, ms(gfx.gap_big),
        static_cast<double>(gfx.gap_max) * g_period / 1e6, ms(cq.busy), ms(all.busy));
	for (size_t k = 0; k < KindNames.size(); k++) {
		line += fmt::format(" {}={:.2f}ms/{:.1f}buf", KindNames[k], ms(w.kind_ticks[k]),
		                    static_cast<double>(w.kind_buffers[k]) / f);
	}
	line += fmt::format(" | bare_main={:.2f}ms/{:.1f}buf stamps={:.0f}/f dropped={} unmeasured={} "
	                    "unknown_marks={}",
	                    ms(w.bare_ticks), static_cast<double>(w.bare_buffers) / f,
	                    static_cast<double>(w.stamps) / f, w.dropped,
	                    g_unmeasured.exchange(0, std::memory_order_relaxed),
	                    g_unknown_marks.exchange(0, std::memory_order_relaxed));
	std::string cat = fmt::format("[gpu-time-cat] t={:.0f} (ms/f, regions/f)", t);
	for (size_t c = 0; c < CategoryNames.size(); c++) {
		cat += fmt::format(" {}={:.2f}/{:.0f}", CategoryNames[c], ms(w.category_ticks[c]),
		                   static_cast<double>(w.category_ops[c]) / f);
	}
	std::vector<std::pair<uint64_t, Program>> top(w.programs.begin(), w.programs.end());
	const size_t                              n = std::min<size_t>(top.size(), 10);
	std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(n), top.end(),
	                  [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
	uint64_t guest = w.category_ticks[static_cast<size_t>(Category::GuestDraw)] +
	                 w.category_ticks[static_cast<size_t>(Category::GuestDispatch)];
	std::string toplines;
	for (size_t i = 0; i < n; i++) {
		const auto& [hash, p] = top[i];
		const auto  name      = g_names.find(hash);
		toplines += fmt::format(
		    "[gpu-time-top] t={:.0f} #{} {:016x} {} {:.2f} ms/f ({:.1f}% of guest) n={:.1f}/f avg={:.1f}us {}\n", t,
		    i + 1, hash, p.category == Category::GuestDraw ? "draw" : "disp", ms(p.ticks),
		    guest != 0 ? 100.0 * static_cast<double>(p.ticks) / static_cast<double>(guest) : 0.0,
		    static_cast<double>(p.count) / f,
		    p.count != 0 ? static_cast<double>(p.ticks) * g_period / 1e3 / static_cast<double>(p.count) : 0.0,
		    name != g_names.end() ? name->second : std::string("?"));
	}
	static constexpr std::array<const char*, 4> GroupNames {"guest_draw", "guest_disp", "emu_named", "emu_other"};
	static constexpr std::array<const char*, 5> BucketNames {"<5us", "5-20us", "20-100us", "0.1-1ms", ">1ms"};
	std::string hist = fmt::format("[gpu-time-hist] t={:.0f} (ms/f, regions/f)", t);
	for (size_t g = 0; g < GroupNames.size(); g++) {
		hist += fmt::format(" | {}", GroupNames[g]);
		for (size_t b = 0; b < BucketNames.size(); b++) {
			hist += fmt::format(" {}={:.2f}/{:.0f}", BucketNames[b], ms(w.hist_ticks[g][b]),
			                    static_cast<double>(w.hist_count[g][b]) / f);
		}
	}
	// Totals over the windows with per-op marks on, from KYTY_GPU_TIMING_TOTAL_FROM seconds on.
	static std::unordered_map<uint64_t, Program> total_programs;
	static std::array<uint64_t, static_cast<size_t>(Category::Count)> total_categories {};
	static uint64_t total_frames = 0;
	std::string     totals;
	if (t >= g_total_from && w.ops_off == 0 && w.ops_on != 0 && frames != 0) {
		total_frames += frames;
		for (const auto& [hash, p]: w.programs) {
			auto& q = total_programs[hash];
			q.ticks += p.ticks;
			q.count += p.count;
			q.category = p.category;
		}
		for (size_t c = 0; c < total_categories.size(); c++) {
			total_categories[c] += w.category_ticks[c];
		}
		const double tf  = static_cast<double>(total_frames);
		const auto   tms = [&](uint64_t ticks) { return static_cast<double>(ticks) * g_period / 1e6 / tf; };
		totals = fmt::format("[gpu-time-total] t={:.0f} frames={} (ms/f since t={:.0f}, ops on)", t, total_frames,
		                     g_total_from);
		for (size_t c = 0; c < CategoryNames.size(); c++) {
			totals += fmt::format(" {}={:.2f}", CategoryNames[c], tms(total_categories[c]));
		}
		totals += "\n";
		std::vector<std::pair<uint64_t, Program>> all(total_programs.begin(), total_programs.end());
		const size_t                              m = std::min<size_t>(all.size(), 20);
		std::partial_sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(m), all.end(),
		                  [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
		for (size_t i = 0; i < m; i++) {
			const auto& [hash, p] = all[i];
			const auto  name      = g_names.find(hash);
			totals += fmt::format(
			    "[gpu-time-total-top] t={:.0f} #{} {:016x} {} {:.2f} ms/f n={:.1f}/f avg={:.1f}us {}\n", t, i + 1, hash,
			    p.category == Category::GuestDraw ? "draw" : "disp", tms(p.ticks), static_cast<double>(p.count) / tf,
			    p.count != 0 ? static_cast<double>(p.ticks) * g_period / 1e3 / static_cast<double>(p.count) : 0.0,
			    name != g_names.end() ? name->second : std::string("?"));
		}
	}
	std::fprintf(stdout, "%s\n%s\n%s\n%s%s", line.c_str(), cat.c_str(), hist.c_str(), toplines.c_str(),
	             totals.c_str());
	std::fflush(stdout);
	g_window = Window {};
}

void ReaderThread() {
	LoadNames();
	const auto start         = Clock::now();
	auto       window_start  = start;
	uint64_t   window_flips  = g_flips.load(std::memory_order_relaxed);
	std::vector<Chunk*> work;
	std::vector<Chunk*> done;
	// Chunks resolved in the previous round. They are reset and reused one round (100 ms) later:
	// the GPU can finish a short buffer before the thread that submitted it has returned from
	// vkQueueSubmit, and a reset in that window would race the submission's bookkeeping (the
	// validation layers report it as a write to a query that was not reset).
	std::vector<Chunk*> cooling;
	for (;;) {
		{
			std::unique_lock lock {g_mutex};
			g_wake.wait_for(lock, std::chrono::milliseconds {100}, [] { return g_stop; });
			if (g_stop) {
				return;
			}
			work.assign(g_ended.begin(), g_ended.end());
			g_ended.clear();
		}
		std::vector<Chunk*> keep;
		const auto          now = Clock::now();
		for (auto* chunk: work) {
			if (Resolve(*chunk)) {
				done.push_back(chunk);
			} else if (now - chunk->ended_at > std::chrono::seconds {30}) {
				// Never ran (or the device is lost): keep the pool out of use, it may still be written.
				g_unmeasured.fetch_add(1, std::memory_order_relaxed);
			} else {
				keep.push_back(chunk);
			}
		}
		{
			std::scoped_lock lock {g_mutex};
			for (auto* chunk: cooling) {
				Recycle(chunk, true);
			}
			g_ended.insert(g_ended.begin(), keep.begin(), keep.end());
		}
		cooling.swap(done);
		done.clear();
		const double seconds = std::chrono::duration<double>(now - window_start).count();
		if (seconds >= g_report_seconds) {
			const uint64_t flips = g_flips.load(std::memory_order_relaxed);
			Report(seconds, flips - window_flips, std::chrono::duration<double>(now - start).count());
			window_flips = flips;
			window_start = now;
		}
	}
}

} // namespace

bool Requested() {
	static const bool requested = [] {
		const char* text = std::getenv("KYTY_GPU_TIMING");
		return text != nullptr && text[0] != 0 && text[0] != '0';
	}();
	return requested;
}

void Initialize(GraphicContext& graphics) {
	if (!Requested() || g_graphics != nullptr) {
		return;
	}
	if (Common::NullGpu::Enabled()) {
		Log::WriteToConsoleAndLog("GPU timing: off (CPU-only replay runs no GPU work)\n");
		return;
	}
	const double period = graphics.physical_device_properties.limits.timestampPeriod;
	const auto   families = graphics.physical_device.getQueueFamilyProperties();
	const auto   bits_of  = [&](uint32_t family) -> uint32_t {
        return family < families.size() ? families[family].timestampValidBits : 0;
	};
	const uint32_t bits = bits_of(graphics.queue_family);
	if (period <= 0.0 || bits == 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU timing: off (no timestamps on the graphics queue: period {}, valid bits {})\n", period, bits));
		return;
	}
	g_graphics   = &graphics;
	g_period     = period;
	g_mask       = bits >= 64 ? ~uint64_t {0} : (uint64_t {1} << bits) - 1;
	g_host_reset = graphics.host_query_reset_enabled;
	g_queue_ok[static_cast<size_t>(Queue::Graphics)] = true;
	// The copy queue may be transfer-only, where queries cannot be reset in a command buffer.
	g_queue_ok[static_cast<size_t>(Queue::Copy)] =
	    graphics.copy_queue != nullptr && g_host_reset && bits_of(graphics.copy_queue_family) == bits;
	if (const char* text = std::getenv("KYTY_GPU_TIMING_PERIOD"); text != nullptr) {
		g_report_seconds = std::max(1.0, std::atof(text));
	}
	if (const char* text = std::getenv("KYTY_GPU_TIMING_TOTAL_FROM"); text != nullptr) {
		g_total_from = std::atof(text);
	}
	const double us = 1000.0 / period;
	g_hist_edges    = {static_cast<uint64_t>(5 * us), static_cast<uint64_t>(20 * us),
	                   static_cast<uint64_t>(100 * us), static_cast<uint64_t>(1000 * us)};
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU timing: on (timestamp period {:.3f} ns, {} valid bits, host query reset {}, copy queue {})\n",
	    period, bits, g_host_reset ? "yes" : "no",
	    g_queue_ok[static_cast<size_t>(Queue::Copy)] ? "timed" : "not timed"));
	Detail::g_ops.store(true, std::memory_order_relaxed);
	Detail::g_enabled.store(true, std::memory_order_release);
	g_thread = new std::thread(ReaderThread);
}

void Shutdown() {
	if (g_thread == nullptr) {
		return;
	}
	Detail::g_ops.store(false, std::memory_order_relaxed);
	Detail::g_enabled.store(false, std::memory_order_relaxed);
	{
		std::scoped_lock lock {g_mutex};
		g_stop = true;
	}
	g_wake.notify_all();
	g_thread->join();
	delete g_thread;
	g_thread = nullptr;
	// The device is idle at shutdown.
	std::scoped_lock lock {g_mutex};
	for (auto* chunk: g_chunks) {
		g_graphics->device.destroyQueryPool(chunk->pool, nullptr);
		delete chunk;
	}
	g_chunks.clear();
	g_free = {};
	g_open.clear();
	g_ended.clear();
	g_generation.fetch_add(1, std::memory_order_release);
}

void BeginBuffer(vk::CommandBuffer command, BufferKind kind) {
	if (!Enabled() || !g_queue_ok[static_cast<size_t>(QueueOf(kind))]) {
		return;
	}
	if (kind == BufferKind::Main && Common::RuntimeToggles::Enabled()) {
		Detail::g_ops.store(Common::RuntimeToggles::Find("gpu_timing_ops") != 0, std::memory_order_relaxed);
	}
	const auto handle = static_cast<VkCommandBuffer>(command);
	Chunk*     chunk  = nullptr;
	{
		std::scoped_lock lock {g_mutex};
		if (const auto it = g_open.find(handle); it != g_open.end()) {
			// Begun again without being ended: its recording was dropped.
			Recycle(it->second, false);
			g_open.erase(it);
		}
		chunk = TakeChunk(kind);
		if (chunk != nullptr) {
			g_open.emplace(handle, chunk);
		}
	}
	g_generation.fetch_add(1, std::memory_order_release);
	if (chunk == nullptr) {
		g_unmeasured.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	if (chunk->dirty != 0) {
		// No host reset: reset what the last use wrote (outside rendering: the buffer just began).
		// `dirty` stays until the buffer ran (Recycle).
		command.resetQueryPool(chunk->pool, 0, chunk->dirty);
	}
	chunk->kind = kind;
	chunk->ops  = Detail::g_ops.load(std::memory_order_relaxed);
	command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, chunk->pool, 0);
	chunk->used = 1;
	chunk->ops_list.push_back({0, kind == BufferKind::Main ? Category::EmuOther : Category::Readback});
}

void Detail::MarkSlow(vk::CommandBuffer command, Category category, uint64_t hash) {
	auto* chunk = Lookup(command);
	if (chunk == nullptr) {
		g_unknown_marks.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	// The last query is kept for the end.
	if (chunk->used + 1 >= chunk->capacity) {
		chunk->dropped++;
		return;
	}
	auto& last = chunk->ops_list.back();
	if (last.category == category && last.hash == hash) {
		return;
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, chunk->pool, chunk->used);
	chunk->used++;
	chunk->ops_list.push_back({hash, category});
}

void MarkTop(vk::CommandBuffer command, uint64_t hash) {
	if (!Detail::g_ops.load(std::memory_order_relaxed)) {
		return;
	}
	auto* chunk = Lookup(command);
	if (chunk == nullptr || chunk->used + 1 >= chunk->capacity) {
		return;
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, chunk->pool, chunk->used);
	chunk->used++;
	chunk->ops_list.push_back({hash, Category::ProbeTop});
}

void EndBuffer(vk::CommandBuffer command) {
	if (!Enabled()) {
		return;
	}
	const auto handle = static_cast<VkCommandBuffer>(command);
	Chunk*     chunk  = nullptr;
	{
		std::scoped_lock lock {g_mutex};
		if (const auto it = g_open.find(handle); it != g_open.end()) {
			chunk = it->second;
			g_open.erase(it);
		}
	}
	if (chunk == nullptr) {
		return;
	}
	g_generation.fetch_add(1, std::memory_order_release);
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, chunk->pool, chunk->used);
	chunk->used++;
	chunk->ops_list.push_back({0, Category::EmuOther});
	chunk->ended_at = Clock::now();
	std::scoped_lock lock {g_mutex};
	g_ended.push_back(chunk);
}

void NoteFlip() {
	g_flips.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Libs::Graphics::GpuTiming
