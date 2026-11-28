#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/cpuReplay.h"
#include "graphics/host_gpu/renderer/renderFix.h"
#include "graphics/host_gpu/renderer/cache/readbackOrigin.h"
#include "graphics/host_gpu/renderer/cache/imageChurnStats.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/perfAb.h"
#include "common/perfSummary.h"
#include "common/profiler.h"
#include "common/runtimeToggles.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	// PS5 DCC fast clears to the CB_COLOR_CLEAR_WORD value fill the keys with 0x10, not only the
	// GFX10 0x20.
	if (cmask ? code == 0 : (code == 0x20 || code == 0x10)) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

} // namespace

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0));
	}
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

// KYTY_LOG_IMAGE_SIZES lists the first sizes of large 2D images the title creates, which show
// the resolution it renders at (for example with --output-1080p).
static void LogLargeImageExtent(const ImageInfo& info) {
	static const bool enabled = std::getenv("KYTY_LOG_IMAGE_SIZES") != nullptr;
	if (!enabled || info.extent.width < 960 || info.extent.depth != 1) {
		return;
	}
	static std::mutex                                 mutex;
	static std::vector<std::pair<uint32_t, uint32_t>> seen;
	std::lock_guard lock(mutex);
	const std::pair size {info.extent.width, info.extent.height};
	if (seen.size() >= 64 || std::ranges::find(seen, size) != seen.end()) {
		return;
	}
	seen.push_back(size);
	Log::WriteToConsoleAndLog(fmt::format("Image size: {}x{} format={} levels={}\n", size.first,
	                                      size.second, static_cast<int>(info.pixel_format),
	                                      info.resources.levels));
}

// KYTY_IMG_CHURN=1 (diagnostic): images created and destroyed per guest address, with the shapes
// and call sites seen; every 5 s the addresses with the most creations are logged.
namespace {
struct ChurnStats {
	struct Entry {
		uint64_t                 created   = 0;
		uint64_t                 destroyed = 0;
		std::vector<std::string> shapes; // Up to 4 distinct.
		// Eviction path, freed image state and the image it gave way to: count (up to 4 distinct).
		std::vector<std::pair<std::string, uint64_t>> frees;
	};
	std::mutex                                 mutex;
	std::unordered_map<uint64_t, Entry>        by_address;
	std::chrono::steady_clock::time_point      last = std::chrono::steady_clock::now();
	static bool Enabled() {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_IMG_CHURN");
			return value != nullptr && value[0] != '0';
		}();
		return enabled;
	}
	static ChurnStats& Get() {
		static ChurnStats stats;
		return stats;
	}
	void Report() {
		const auto now = std::chrono::steady_clock::now();
		if (now - last < std::chrono::seconds(5)) return;
		last = now;
		std::vector<std::pair<uint64_t, const Entry*>> top;
		for (const auto& [address, entry]: by_address) top.emplace_back(address, &entry);
		std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second->created > b.second->created; });
		std::string text = fmt::format("[img-churn] addresses={}", by_address.size());
		for (size_t i = 0; i < std::min<size_t>(top.size(), 8); ++i) {
			text += fmt::format("\n[img-churn]   0x{:010x} created={} destroyed={}", top[i].first,
			                    top[i].second->created, top[i].second->destroyed);
			for (const auto& shape: top[i].second->shapes) text += " | " + shape;
			for (const auto& [why, count]: top[i].second->frees) {
				text += fmt::format("\n[img-churn]     freed {}x: {}", count, why);
			}
		}
		Log::WriteToConsoleAndLog(text + "\n");
		by_address.clear();
	}
};
thread_local const char* g_insert_site = "find";
struct InsertSite {
	const char* previous;
	explicit InsertSite(const char* site): previous(g_insert_site) { g_insert_site = site; }
	~InsertSite() { g_insert_site = previous; }
};
// The path that frees an image and the image it gave way to, for the eviction lines of
// KYTY_IMG_CHURN (DeleteImage records them with the freed image's state).
thread_local const char* g_free_site = "other";
thread_local const Image* g_free_partner = nullptr;
struct FreeSite {
	const char*  previous;
	const Image* previous_partner;
	FreeSite(const char* site, const Image* partner)
	    : previous(g_free_site), previous_partner(g_free_partner) {
		g_free_site    = site;
		g_free_partner = partner;
	}
	~FreeSite() {
		g_free_site    = previous;
		g_free_partner = previous_partner;
	}
};
std::string ChurnImageState(const Image& image) {
	return fmt::format("0x{:x} {}x{} g{}b{}c{}m{} heap{} w{}", image.info.data.address,
	                   image.info.extent.width, image.info.extent.height,
	                   image.IsGpuModified() ? 1 : 0, image.IsBufferModified() ? 1 : 0,
	                   image.IsDefinitelyCpuDirty() ? 1 : 0, image.IsMaybeCpuDirty() ? 1 : 0,
	                   image.heap_refs.load(std::memory_order_relaxed), image.gpu_write_site);
}
} // namespace

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	if (ChurnStats::Enabled()) {
		auto&            stats = ChurnStats::Get();
		std::scoped_lock lock {stats.mutex};
		auto&            entry = stats.by_address[info.data.address];
		entry.created++;
		auto shape = fmt::format("{} {}x{}x{} fmt={} guest={} lv={} ly={} tile={} meta={} size=0x{:x}",
		                         g_insert_site, info.extent.width, info.extent.height,
		                         info.extent.depth, static_cast<int>(info.pixel_format),
		                         static_cast<int>(info.guest_format), info.resources.levels,
		                         info.resources.layers, static_cast<int>(info.tile_mode),
		                         static_cast<int>(info.metadata.kind), info.data.size);
		if (entry.shapes.size() < 4 && std::ranges::find(entry.shapes, shape) == entry.shapes.end()) {
			entry.shapes.push_back(std::move(shape));
		}
		stats.Report();
	}
	auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	while (info.pixel_format != vk::Format::eUndefined &&
	       m_slot_images[id].backing.image == nullptr) {
		m_slot_images.erase(id);
		if (!ReleaseParkedImages() && !ReleaseIdleImages(info.data)) {
			EXIT("failed to create image: extent=%ux%ux%u format=%d layers=%u levels=%u\n",
			     info.extent.width, info.extent.height, info.extent.depth,
			     static_cast<int>(info.pixel_format), info.IsVolume() ? 1u : info.resources.layers,
			     info.resources.levels);
		}
		id = m_slot_images.insert(m_graphics, m_scheduler, info);
	}
	RegisterImage(id);
	LogLargeImageExtent(info);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::ImagesCreated);
	ImageChurnStats::Created({.address = info.data.address,
	                          .width   = info.extent.width,
	                          .height  = info.extent.height,
	                          .format  = static_cast<uint32_t>(info.pixel_format),
	                          .levels  = info.resources.levels});
	return id;
}

bool TextureCache::ReleaseIdleImages(GuestRange requested) {
	if (!m_scheduler.Active() || m_gc_tick == 0) {
		return false;
	}
	std::vector<ImageId> candidates;
	m_lru_cache.ForEachItemBelow(m_gc_tick - 1, [&](ImageId id) { candidates.push_back(id); });
	std::vector<ImageId> released;
	uint64_t             released_size = 0;
	for (const auto id: candidates) {
		if (released_size >= requested.size) {
			break;
		}
		auto* image = m_slot_images.try_get(id);
		if (image == nullptr || !image->registered || image->depth_id ||
		    image->backing.image == nullptr || image->tick_accessed_last == m_gc_tick ||
		    image->heap_refs.load(std::memory_order_relaxed) != 0u || image->binding.is_bound ||
		    image->binding.is_target || image->usage.video_out ||
		    image->Overlaps(requested.address, requested.size)) {
			continue;
		}
		if (image->IsGpuModified() && image->IsMaybeCpuDirty()) {
			TrackImage(id);
			image->ResolveMaybeCpuHash(image->HashGuestEdges());
		}
		if (image->SafeToDownload() && (image->info.HasStencil() || !DownloadImageMemory(id))) {
			continue;
		}
		released_size += image->AccountedSize();
		released.push_back(id);
		const FreeSite free_site("idle", nullptr);
		FreeImage(id);
	}
	if (released.empty()) {
		return false;
	}
	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	for (const auto id: released) {
		m_slot_images[id].ReleaseBacking();
	}
	return true;
}

bool TextureCache::MayHaveImages(uint64_t address, uint64_t size) const noexcept {
	// KYTY_IMAGE_PAGE_COUNTS=0 takes the texture cache lock for every lookup again. By default
	// CPU write invalidations and texel buffer image lookups on pages without a registered image
	// return without the lock (most write faults land on such pages).
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_IMAGE_PAGE_COUNTS");
		return value == nullptr || value[0] != '0';
	}();
	return !Common::PerfAb::Apply(enabled) || MayCoverImages(address, size);
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
		m_registered_pages.Add(page, 1);
	});
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	m_resolve_cache.Invalidate(data.address, data.size);
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.HeapChanged();
	UntrackImage(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
		m_registered_pages.Add(page, -1);
	});
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	image.registered = false;
	m_resolve_cache.Invalidate(image.info.data.address, image.info.data.size);
}

void TextureCache::DeleteImage(ImageId id) {
	if (!m_slot_images[id].registered) {
		return;
	}
	if (ChurnStats::Enabled()) {
		auto&            stats = ChurnStats::Get();
		std::scoped_lock lock {stats.mutex};
		auto& entry = stats.by_address[m_slot_images[id].info.data.address];
		entry.destroyed++;
		auto why = fmt::format("{} [{}]", g_free_site, ChurnImageState(m_slot_images[id]));
		if (g_free_partner != nullptr) why += " for [" + ChurnImageState(*g_free_partner) + "]";
		const auto found = std::ranges::find_if(entry.frees, [&](const auto& f) { return f.first == why; });
		if (found != entry.frees.end()) {
			found->second++;
		} else if (entry.frees.size() < 4) {
			entry.frees.emplace_back(std::move(why), 1);
		}
	}
	DetachImage(id);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::ImagesDestroyed);
	ImageChurnStats::Destroyed();
	if (m_scheduler.Active()) {
		m_scheduler.DeferRelease([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::DetachImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association);
		}
	}
	m_download_images.erase(id);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		// Only the last image to acquire an HTile range releases its clear state.
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id) {
			m_surface_metas.erase(metadata);
		}
	}
	UnregisterImage(id);
}

std::vector<std::pair<ImageId, uint64_t>> TextureCache::GoldImages() {
	std::scoped_lock                          lock {m_lock};
	std::vector<std::pair<ImageId, uint64_t>> images;
	m_slot_images.ForEach([&](ImageId id, Image& image) {
		if (image.registered) images.emplace_back(id, image.serial);
	});
	return images;
}

Image* TextureCache::GoldImage(ImageId id, uint64_t serial) {
	std::scoped_lock lock {m_lock};
	auto*            image = m_slot_images.try_get(id);
	return image != nullptr && (serial == UINT64_MAX || image->serial == serial) ? image : nullptr;
}

void TextureCache::FreeImage(ImageId id) {
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	// KYTY_LRU_TOUCH_ONCE=0 touches the LRU entry on every call again. Draws touch the same images
	// many times per tick; the image keeps the tick of its last touch, so only the first touch
	// loads the entry (a cache miss) and moves it. The LRU order is the same either way.
	static const bool once = [] {
		const char* value = std::getenv("KYTY_LRU_TOUCH_ONCE");
		return value == nullptr || value[0] != '0';
	}();
	if (image.registered && (!Common::PerfAb::Apply(once) || image.lru_tick < m_gc_tick)) {
		image.lru_tick = m_gc_tick;
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		image.track_addr     = image_begin;
		image.track_addr_end = image_end;
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
		return;
	}
	if (image_begin < image.track_addr) {
		TrackImageHead(id);
	}
	if (image.track_addr_end < image_end) {
		TrackImageTail(id);
	}
}

void TextureCache::TrackImageHead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	if (image_begin == image.track_addr) {
		return;
	}
	if (!image.IsTracked() || image_begin > image.track_addr) {
		EXIT("TextureCache: invalid image head tracking range\n");
	}
	const auto size  = image.track_addr - image_begin;
	image.track_addr = image_begin;
	m_page_manager.UpdatePageWatchers<true>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_end = image.info.data.End();
	if (image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked() || image.track_addr_end > image_end) {
		EXIT("TextureCache: invalid image tail tracking range\n");
	}
	const auto address   = image.track_addr_end;
	const auto size      = image_end - address;
	image.track_addr_end = image_end;
	m_page_manager.UpdatePageWatchers<true>(address, size);
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                     info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                   : m_readback_linear_images) {
		m_download_images.insert(id);
	}
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModified(__LINE__);
	}
	destination.ClearBufferModified();
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModified(__LINE__);
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() && !cached.info.HasStencil() &&
	    !requested.IsVolume() && requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// A depth-only target renders the depth aspect of a depth/stencil image of its depth format.
	const bool share_depth = binding == BindingType::DepthTarget && m_share_depth_stencil &&
	                         cached.info.IsDepth() && !stencil_match &&
	                         CanRenderDepthAspectOf(cached.info, requested);
	bool recreate = !cached.info.resources.Contains(requested.resources) ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match) && !share_depth;
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		if (share_depth) {
			static std::atomic_flag logged = ATOMIC_FLAG_INIT;
			if (!logged.test_and_set(std::memory_order_relaxed)) {
				LOGF("TextureCache: depth-only %s target renders the depth aspect of the %s image "
				     "at 0x%016" PRIx64 "\n",
				     vk::to_string(requested.pixel_format).c_str(),
				     vk::to_string(cached.info.pixel_format).c_str(), requested.data.address);
			}
		}
		return cached_id;
	}
	Common::PerfSummary::Add(Common::PerfSummary::Counter::DepthRecreates);
	const Common::PerfSummary::ScopedMicros recreate_time(
	    Common::PerfSummary::Counter::DepthRecreateUs);
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
	}
	info.htile_initial_clear = false;
	ImageId replacement_id   = UnparkImage(info);
	if (!replacement_id) {
		const InsertSite site("depth-recreate");
		replacement_id = InsertImage(info);
	}
	auto& replacement = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
	}
	ApplyPendingMetaClears(cached_id);
	// The replacement keeps the pending HTile clears of every slice, grown or not: freeing the
	// cached image as their owner would drop them, and the next depth target over the range would
	// then test against the previous frame's depth (GTA VI's static walls failed GREATER and
	// vanished in alternate frames).
	if (cached.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto metadata = m_surface_metas.find(cached.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == cached_id) {
			metadata->second.owner = replacement_id;
		}
	}
	if (RetireThroughGuestMemory(replacement_id, cached_id)) {
		return replacement_id;
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	RetireImage(cached_id);
	return replacement_id;
}

bool TextureCache::SameParkedShape(const ImageInfo& parked, const ImageInfo& wanted) {
	// Everything the Vulkan image (format, extent, levels, layers, samples, usage and create
	// flags) and the guest layout derive from.
	return parked.data == wanted.data && parked.stencil == wanted.stencil &&
	       parked.metadata.kind == wanted.metadata.kind &&
	       parked.metadata.range == wanted.metadata.range &&
	       parked.metadata.compression == wanted.metadata.compression &&
	       parked.metadata.stencil_compressed == wanted.metadata.stencil_compressed &&
	       parked.pixel_format == wanted.pixel_format &&
	       parked.guest_format == wanted.guest_format && parked.type == wanted.type &&
	       parked.extent == wanted.extent && parked.resources == wanted.resources &&
	       parked.pitch == wanted.pitch && parked.bytes_per_block == wanted.bytes_per_block &&
	       parked.samples == wanted.samples && parked.tile_mode == wanted.tile_mode &&
	       parked.bgra16 == wanted.bgra16 && parked.mip_layout == wanted.mip_layout &&
	       parked.tiled_slice_stride == wanted.tiled_slice_stride &&
	       parked.first_tail_level == wanted.first_tail_level;
}

void TextureCache::RetireImage(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto bytes = image.AccountedSize();
	// Multisample images and stencil associations are rare here and keep the plain path.
	if (!m_park_images || !image.registered || image.depth_id || image.backing.image == nullptr ||
	    image.backing.samples != 1 || image.info.pixel_format == vk::Format::eUndefined ||
	    bytes == 0 || bytes > m_park_max_bytes || m_park_max_count == 0) {
		const FreeSite free_site("retire", nullptr);
		FreeImage(id);
		return;
	}
	// As FreeImage, except that the slot, its Vulkan image and its views stay.
	image.ClearGpuModified();
	DetachImage(id);
	m_parked_images.push_back({.id = id, .gc_tick = m_gc_tick, .bytes = bytes});
	m_parked_bytes += bytes;
	while (m_parked_images.size() > m_park_max_count || m_parked_bytes > m_park_max_bytes) {
		const auto oldest = m_parked_images.front();
		m_parked_images.erase(m_parked_images.begin());
		DiscardParkedImage(oldest);
		Common::PerfSummary::Add(Common::PerfSummary::Counter::ParkCapEvictions);
		// The first 16 cap hits, then every 1024th.
		++m_park_cap_hits;
		if (m_park_cap_hits <= 16 || m_park_cap_hits % 1024 == 0) {
			LOGF("TextureCache: parked image pool at its cap (%" PRIu64 " images, %" PRIu64
			     " MiB; KYTY_PARK_MAX=%" PRIu64 ", KYTY_PARK_MB=%" PRIu64 "): %" PRIu64
			     " cap evictions\n",
			     static_cast<uint64_t>(m_parked_images.size()), m_parked_bytes >> 20u,
			     m_park_max_count, m_park_max_bytes >> 20u, m_park_cap_hits);
		}
	}
	Common::PerfSummary::SetGauge(Common::PerfSummary::Gauge::ParkedMiB, m_parked_bytes >> 20u);
}

ImageId TextureCache::UnparkImage(const ImageInfo& info) {
	if (!m_park_images) {
		return {};
	}
	// Newest first: a conversion back most often wants the image parked last.
	for (auto it = m_parked_images.rbegin(); it != m_parked_images.rend(); ++it) {
		const auto id = it->id;
		auto&      image = m_slot_images[id];
		if (!SameParkedShape(image.info, info)) {
			continue;
		}
		m_parked_bytes -= it->bytes;
		m_parked_images.erase(std::next(it).base());
		image.ResetForReuse(info);
		RegisterImage(id);
		Common::PerfSummary::Add(Common::PerfSummary::Counter::ParkHits);
		return id;
	}
	Common::PerfSummary::Add(Common::PerfSummary::Counter::ParkMisses);
	return {};
}

void TextureCache::DiscardParkedImage(const ParkedImage& parked) {
	m_parked_bytes -= parked.bytes;
	Common::PerfSummary::Add(Common::PerfSummary::Counter::ImagesDestroyed);
	// Recorded or in-flight work may still use it.
	if (m_scheduler.Active()) {
		m_scheduler.DeferRelease([this, id = parked.id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(parked.id);
	}
}

void TextureCache::DiscardParkedImages(uint64_t address, uint64_t size) {
	std::erase_if(m_parked_images, [&](const ParkedImage& parked) {
		const auto& data    = m_slot_images[parked.id].info.data;
		const bool  discard = size == 0 ? m_gc_tick - parked.gc_tick > m_park_max_frames
		                                : data.address < address + size && address < data.End();
		if (discard) {
			DiscardParkedImage(parked);
		}
		return discard;
	});
}

void TextureCache::DiscardAllParkedImages() {
	for (const auto& parked: std::exchange(m_parked_images, {})) {
		DiscardParkedImage(parked);
	}
}

bool TextureCache::ReleaseParkedImages() {
	if (m_parked_images.empty()) {
		return false;
	}
	auto parked = std::exchange(m_parked_images, {});
	if (m_scheduler.Active()) {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
	}
	LOGF("TextureCache: image allocation failed: releasing %" PRIu64 " parked images (%" PRIu64
	     " MiB)\n",
	     static_cast<uint64_t>(parked.size()), m_parked_bytes >> 20u);
	for (const auto& image: parked) {
		m_slot_images[image.id].ReleaseBacking();
		DiscardParkedImage(image);
	}
	return true;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	Common::PerfSummary::Add(Common::PerfSummary::Counter::AliasPublishes);
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	const FreeSite site("bc-alias", merged);
	cache.FreeImage(cached_id);
}

// Resolve without the eviction: the GPU writes of both images go to guest memory in the same order
// (the request first, so the cached image's bytes win where they overlap, as Resolve leaves them),
// the request takes them back on its next use, and the cached image stays registered with its
// identity, views and heap elements. Its own bytes are what it published, but Publish marks it
// buffer-modified too, so it re-uploads them (one upload instead of a new image).
void Sync(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.alias_kept = true;
	if (merged) {
		merged->alias_kept = true;
	}
	Common::PerfSummary::Add(Common::PerfSummary::Counter::AliasKeeps);
}

} // namespace BcAlias

// KYTY_IMG_ALIAS_KEEP (default 0, toggle img_alias_keep): a texture lookup that meets a GPU-written
// raw block alias at ANOTHER address (a BC image and an uncompressed image whose ranges overlap,
// see BcAlias) synchronises the two through guest memory and keeps both, instead of freeing the
// other one. Freeing gave the same bytes (the freed image published its writes and the survivor
// re-uploaded them) but every use of the other image created it again: PPSA38500 (GTA VI) samples
// a 256x512 BC1 texture and a 256x2 texture inside its mip 0 every frame, both GPU-written, and the
// cache recreated each ~700 times a second, with an image heap repoint per recreation.
// Same-address pairs and storage requests keep the eviction (PPSA01341, RetireCpuWrittenBc).
// KYTY_IMG_ALIAS_KEEP_VERIFY (toggle img_alias_verify, either arm): counts texture lookups whose
// image overlaps a raw block alias holding newer, unpublished GPU writes (alias_stale_reads).
static RenderFix AliasKeep {"sampled raw block aliases kept side by side", "KYTY_IMG_ALIAS_KEEP",
                            "img_alias_keep", false};
static RenderFix AliasKeepVerify {"raw block alias stale-read check", "KYTY_IMG_ALIAS_KEEP_VERIFY",
                                  "img_alias_verify", false};
namespace {
// RenderFix::Enabled takes the toggle file's mutex; texture lookups read it once per GC tick.
struct TickToggle {
	uint64_t tick  = ~uint64_t {0};
	bool     value = false;
	bool     Get(const RenderFix& fix, uint64_t now) {
		if (tick != now) {
			tick  = now;
			value = fix.Enabled();
		}
		return value;
	}
};
TickToggle g_alias_keep;
TickToggle g_alias_verify;
} // namespace

// KYTY_RETIRE_CPU_WRITTEN_BC (default 0, toggle retire_cpu_written_bc): 1 retires a BC image the
// CPU wrote after its upload like a clean one when a raw block request overlaps it, so only the
// request's bytes become GPU-written. 0 keeps it and returns it as a view of the request, as
// before. PPSA01341 lost a heap it keeps in the bytes of old mips that way. Off by default: GTA VI
// reaches the case (8-level BC images), but the retiring path has not run in a game here yet.
static RenderFix RetireCpuWrittenBc {"CPU-written BC images under raw block requests",
                                     "KYTY_RETIRE_CPU_WRITTEN_BC", "retire_cpu_written_bc", false};

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format,
                                                         bool single_view) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	// A BC image and a raw block request that start at different addresses are aliases only when
	// one has bytes the other must see: the request writes (a raw storage view of a mip, which sits
	// inside the chain) or the cached image holds GPU writes. Two images the GPU only samples read
	// the same guest bytes and stay side by side.
	// - Fixes PPSA38500 (GTA VI): its streamer packs small textures a few KiB apart while their
	//   images span a whole mip chain; a sampled 4x4 RGBA16 texture and its BC1 neighbours evicted
	//   each other on every use, and the cache recreated ~12,000 images a second.
	// - Keeps PPSA01341 working: compute writes mip 0 of a BC texture through a raw storage view at
	//   an offset inside the chain (see RetireCpuWrittenBc below); storage requests stay aliases.
	const bool alias_pair =
	    !raw_view && BcAlias::Matches(requested, cached.info) &&
	    (requested.data.address == cached.info.data.address || binding == BindingType::Storage ||
	     cached.IsGpuModified());
	// A BC image the CPU wrote after its upload is never written back, so it is retired like a
	// clean one. As a view, the next GPU write of the request would mark its whole mip chain
	// GPU-written, levels the request does not cover included, and a later read-back would write
	// those stale levels over whatever the guest keeps there now. An image that may only be
	// CPU-dirty can still hold GPU writes and stays.
	if (alias_pair && !cached.IsMaybeCpuDirty() && cached.IsCpuDirty()) {
		RetireCpuWrittenBc.Hit("BC image 0x%llx %ux%u, %u levels",
		                       static_cast<unsigned long long>(cached.info.data.address),
		                       cached.info.extent.width, cached.info.extent.height,
		                       cached.info.resources.levels);
	}
	if (alias_pair &&
	    (RetireCpuWrittenBc.Enabled() ? !cached.IsMaybeCpuDirty() : !cached.IsCpuDirty())) {
		ImageChurnStats::AliasEvict(
		    {requested.data.address, requested.data.size, requested.extent.width,
		     requested.extent.height, requested.resources.levels, requested.resources.layers,
		     static_cast<uint32_t>(requested.guest_format), static_cast<uint32_t>(requested.tile_mode),
		     requested.bytes_per_block},
		    {cached.info.data.address, cached.info.data.size, cached.info.extent.width,
		     cached.info.extent.height, cached.info.resources.levels, cached.info.resources.layers,
		     static_cast<uint32_t>(cached.info.guest_format),
		     static_cast<uint32_t>(cached.info.tile_mode), cached.info.bytes_per_block},
		    static_cast<uint32_t>(binding) | (cached.IsGpuModified() ? 0x100u : 0u));
		if (binding == BindingType::Texture &&
		    requested.data.address != cached.info.data.address &&
		    g_alias_keep.Get(AliasKeep, m_gc_tick)) {
			AliasKeep.Hit("request 0x%llx %ux%u keeps 0x%llx %ux%u (write line %u)",
			              static_cast<unsigned long long>(requested.data.address),
			              requested.extent.width, requested.extent.height,
			              static_cast<unsigned long long>(cached.info.data.address),
			              cached.info.extent.width, cached.info.extent.height,
			              cached.gpu_write_site);
			BcAlias::Sync(*this, cached_id, merged_id);
			return {merged_id};
		}
		Common::PerfSummary::Add(Common::PerfSummary::Counter::AliasEvicts);
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool safe_to_delete = m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete) {
				const FreeSite free_site("overlap-tile", nullptr);
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type &&
		    !cached.info.resources.Contains(requested.resources) &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		// Guest shaders write BC images through uncompressed aliases with one texel per block.
		// A storage view of the BC image needs storage usage, which RADV refuses for 3D images
		// with 16-byte blocks, and Vulkan allows block views of one level and layer only. Other
		// writes go to an image of the alias format; sampling it as BC copies it back.
		if (binding == BindingType::Storage && !merged_id && cached.info.IsBlock() &&
		    !requested.IsBlock() &&
		    (!(cached.backing.usage & vk::ImageUsageFlagBits::eStorage) || !single_view) &&
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format)) {
			static std::atomic_flag logged = ATOMIC_FLAG_INIT;
			if (!logged.test_and_set(std::memory_order_relaxed)) {
				LOGF("TextureCache: storage alias %s %ux%ux%u of %s image at 0x%016" PRIx64
				     " writes a separate image\n",
				     vk::to_string(requested.pixel_format).c_str(), requested.extent.width,
				     requested.extent.height, requested.extent.depth,
				     vk::to_string(cached.info.pixel_format).c_str(), requested.data.address);
			}
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
		return {cached_id, view.mip, view.layer};
	}

	if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
		const FreeSite free_site("overlap-merge", nullptr);
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		const FreeSite free_site("overlap-stale", nullptr);
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	RefreshCopySource(source_id);
	const InsertSite site("expand");
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	if (RetireThroughGuestMemory(expanded_id, source_id)) {
		return expanded_id;
	}
	InitializeImage(expanded_id);
	if (const auto view = source.info.SubresourceOf(info); view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	const FreeSite free_site("expand", nullptr);
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::RetireThroughGuestMemory(ImageId replacement_id, ImageId retired_id) {
	const auto& replacement = m_slot_images[replacement_id].info;
	auto&       retired     = m_slot_images[retired_id];
	if (replacement.type != retired.info.type ||
	    replacement.resources.Contains(retired.info.resources) || replacement.samples != 1 ||
	    replacement.metadata.compression != VideoOutCompression::Uncompressed ||
	    (retired.IsGpuModified() &&
	     (!retired.SafeToDownload() || !BcAlias::Publish(*this, retired)))) {
		return false;
	}
	InitializeImage(replacement_id);
	const FreeSite free_site("retire-guest", nullptr);
	FreeImage(retired_id);
	return true;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload) {
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		UploadImage(image, *source, source_offset);
		image.ClearBufferModified();
		image.upload_seq = Image::write_seqs.load(std::memory_order_relaxed);
	}
	image.RefreshComplete();
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		m_surface_metas.erase(range.address);
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check.
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto command = m_scheduler.Current().Handle();
				const GpuTiming::Region gpu_timing(command, GpuTiming::Category::Clear);
				const auto area    = BeginColorRendering(image, view.format, view.base_level,
				                                         image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		const ReadbackOrigin::Scope origin(ReadbackOrigin::Origin::Texture);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (!uniform) {
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count,
			            image_first + slice, 1}, clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
}

void TextureCache::RefreshImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		const InsertSite site("stencil");
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		// A standalone stencil target can become the stencil plane of this combined target.
		// Preserve its last GPU writes before the record begins referring to its new owner.
		if (!record.depth_id && record.backing.format == vk::Format::eS8Uint &&
		    record.IsGpuModified()) {
			RefreshImage(association);
			EXIT_NOT_IMPLEMENTED(record.backing.samples != 1 || depth.backing.samples != 1);
			const auto linear = m_tiler.GetScratchBuffer(record.info.LinearSize());
			auto       copies = record.info.BufferCopies(linear.offset);
			record.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
			}
			depth.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		// A resident image heap may sample the adopted image, for example an R8 texture at
		// the stencil range. Its references still belong to that image, so queue the change.
		record.HeapChanged();
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	const Common::CpuPhases::Scope cpu_phase(Common::CpuPhases::Phase::Texture);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::TextureLookups);
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() &&
			           BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap =
				    ResolveOverlap(merged_info, desc.type, candidate, result, exact_format,
				                   desc.view_info.level_count == 1 &&
				                       desc.view_info.layer_count == 1);
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			const bool keep = desc.type == BindingType::Texture &&
			                  g_alias_keep.Get(AliasKeep, m_gc_tick);
			bool published = false;
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					if (keep && owner.info.data.address != desc.info.data.address) {
						AliasKeep.Hit("image 0x%llx %ux%u keeps 0x%llx %ux%u (write line %u)",
						              static_cast<unsigned long long>(desc.info.data.address),
						              desc.info.extent.width, desc.info.extent.height,
						              static_cast<unsigned long long>(owner.info.data.address),
						              owner.info.extent.width, owner.info.extent.height,
						              owner.gpu_write_site);
						published |= owner.SafeToDownload();
						BcAlias::Sync(*this, candidate, result);
						continue;
					}
					Common::PerfSummary::Add(Common::PerfSummary::Counter::AliasEvicts);
					BcAlias::Resolve(*this, candidate, result);
				}
			}
			// A kept alias that published nothing still holds the guest bytes from before the
			// publication: it takes them again on its next use, like a recreated image would.
			if (published) {
				for (const auto candidate: candidates) {
					auto* owner = m_slot_images.try_get(candidate);
					if (candidate != result && owner != nullptr && owner->registered &&
					    !owner->IsGpuModified() && !owner->IsCpuDirty() && !owner->IsBufferModified() &&
					    BcAlias::Matches(m_slot_images[result].info, owner->info)) {
						owner->MarkBufferModified();
					}
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (!resolved.info.resources.Contains(desc.info.resources)) {
				if (CanDownload(resolved)) {
					RefreshImage(result);
					if (resolved.SafeToDownload()) {
						(void)BcAlias::Publish(*this, resolved);
					}
				}
				const FreeSite free_site("find-levels", nullptr);
				FreeImage(result);
				result = {};
			}
		}
		if (!result) {
			const InsertSite site(desc.heap ? "find-heap" : desc.type == BindingType::Texture ? "find-tex" : desc.type == BindingType::Storage ? "find-storage" : "find-target");
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		if (desc.type == BindingType::DepthTarget && image.depth_id) {
			// The combined attachment already owns this stencil plane.
			desc.view_info.base_layer += image.stencil_subresources.base_layer;
			result                = image.depth_id;
			desc.view_info.format = m_slot_images[result].backing.format;
		} else if (desc.type == BindingType::DepthTarget) {
			// A depth-only target of a depth/stencil image renders its depth aspect.
			desc.view_info.format =
			    DepthTargetViewFormat(image.backing.format, desc.info.pixel_format);
		}
		if (desc.type == BindingType::Texture && g_alias_verify.Get(AliasKeepVerify, m_gc_tick)) {
			const auto own = std::max(image.upload_seq, image.gpu_write_seq);
			for (const auto candidate: candidates) {
				const auto* other = m_slot_images.try_get(candidate);
				if (candidate != result && other != nullptr && other->registered &&
				    other->IsGpuModified() && other->gpu_write_seq > own &&
				    other->info.data.address != image.info.data.address &&
				    BcAlias::Matches(image.info, other->info)) {
					Common::PerfSummary::Add(Common::PerfSummary::Counter::AliasStaleReads);
					AliasKeepVerify.Hit("image 0x%llx %ux%u reads under alias 0x%llx %ux%u (write line %u)",
					                    static_cast<unsigned long long>(image.info.data.address),
					                    image.info.extent.width, image.info.extent.height,
					                    static_cast<unsigned long long>(other->info.data.address),
					                    other->info.extent.width, other->info.extent.height,
					                    other->gpu_write_site);
					break;
				}
			}
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	// Only images that start at the address match: none while its page has no registered image
	// (a texel buffer read looks here first, mostly on pages without images).
	if (!MayHaveImages(address, 1)) {
		return {};
	}
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	ApplyPendingMetaClears(id);
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	RefreshImage(id);
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(image);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	RefreshImage(id);
	CommitGpuWrite(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	if (desc.info.pixel_format == image.info.pixel_format) {
		image.info.stencil = desc.info.stencil;
	}
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted) {
			m_resolve_cache.Invalidate();
		}
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		metadata->second.owner = id;
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			RefreshImage(AssociateStencil(id, desc.info.stencil));
		} else {
			const auto plane = FindStencilPlane(image, desc.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image, uint32_t site) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified(site);
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = owner.depth_id ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	const GpuTiming::Region gpu_timing(command.Handle(), GpuTiming::Category::Clear);
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, UnifiedLayouts::TransferDst(),
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        UnifiedLayouts::TransferDst(),
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             vk::CommandBuffer     command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = UnifiedLayouts::Host(vk::ImageLayout::eColorAttachmentOptimal);
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, ImageId id) {
	std::scoped_lock lock {m_texture_cache.m_lock};
	auto&            image = m_texture_cache.m_slot_images[id];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	buffer.readback_write_tick = m_scheduler.CurrentTick();
	MarkUnsubmittedWrite(image.info.data.address, copy_size);
	NoteRecentWrite(image.info.data.address, copy_size);
	return true;
}

bool TextureCache::DownloadImageMemory(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	Common::PerfSummary::Add(Common::PerfSummary::Counter::TextureReadbacks);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	// With storage readback, guest accesses to its pages wait until the stored data lands.
	if (m_readback_storage_images) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	m_scheduler.DeferPriorityOperation([this, download = std::move(download), range,
	                                    trapped = m_readback_storage_images] {
		download.buffer->Invalidate(download.offset, range.size);
		LibKernel::Memory::WriteBacking(range.address, download.mapped, range.size);
		if (trapped) {
			m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			// Priority operations run in queue order, so this write-back is the oldest.
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.erase(m_write_backs.begin());
		}
	});
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

bool TextureCache::MayCoverImages(uint64_t address, uint64_t size) const noexcept {
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(address, size, pages)) return true;
	return m_registered_pages.Any(pages.first, pages.last_exclusive);
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size, bool full_write) {
	// A GPU write to pages no image covers changes no image state: skip the lock and the page walk.
	if (!MayCoverImages(address, size)) return;
	// A GPU buffer write also refreshes the images it overlaps at other addresses (after
	// middletooth-glitch/KytyPS5 96a411672e, 9757165f56, 98a6e4cd3e, 7f3bfa1bdb):
	// - an image without GPU writes of its own takes the buffer's bytes on its next use, so it
	//   does not keep the contents from before the write;
	// - a write that covers every byte of the range (a fill or a copy) is newer than the GPU
	//   writes of the images inside it, so they take the written data too.
	// Compressed images cannot be refreshed from a buffer. KYTY_GPU_WRITE_IMAGES=exact limits
	// the refresh to images starting at the write, as before.
	static const bool overlap_default = [] {
		const char* value = std::getenv("KYTY_GPU_WRITE_IMAGES");
		return value == nullptr || std::strcmp(value, "exact") != 0;
	}();
	const bool overlap = overlap_default && !Common::RuntimeToggles::Get("exact");
	static std::atomic<uint32_t> logged {0};
	std::scoped_lock lock {m_lock};
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (image.info.data.address == address) {
			image.ClearGpuModified();
			image.MarkBufferModified();
			return;
		}
		if (!overlap || image.info.metadata.compression != VideoOutCompression::Uncompressed) {
			return;
		}
		const bool inside = image.info.data.address >= address &&
		                    image.info.data.End() <= address + size;
		const bool refresh = !image.IsGpuModified() || (full_write && inside);
		if (!refresh) {
			return;
		}
		const auto count = logged.fetch_add(1, std::memory_order_relaxed);
		if (count < 32u || (count & (count - 1u)) == 0u) {
			char message[256];
			std::snprintf(message, sizeof(message),
			              "GPU buffer write refreshes an overlapped image (#%u): write 0x%016" PRIx64
			              "+0x%" PRIx64 " full=%d, image 0x%016" PRIx64 "+0x%" PRIx64
			              " %ux%u gpu_modified=%d\n",
			              count + 1u, address, size, full_write ? 1 : 0, image.info.data.address,
			              image.info.data.size, image.info.extent.width, image.info.extent.height,
			              image.IsGpuModified() ? 1 : 0);
			Log::WriteToConsoleAndLog(message);
		}
		image.ClearGpuModified();
		image.MarkBufferModified();
	});
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	// Images register their pages before they are tracked, so CPU writes to pages without one
	// have nothing to invalidate. Most write faults land there and need not wait for the lock.
	if (!MayHaveImages(address, size)) {
		return;
	}
	KYTY_PROFILER_BLOCK("TextureCache::InvalidateMemory");
	std::scoped_lock lock {m_lock};
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			owner.MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	return found->second.clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	found->second.clear_mask.set();
	return true;
}

void TextureCache::NoteMetaClearValue(uint64_t address, float depth, uint8_t stencil) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found != m_surface_metas.end()) {
		found->second.clear_value = vk::ClearDepthStencilValue {depth, stencil};
	}
}

void TextureCache::ApplyPendingMetaClears(ImageId id) {
	const auto& image = m_slot_images[id];
	if (image.info.metadata.kind != ImageMetadataKind::Htile || !image.info.IsDepth() ||
	    image.depth_id) {
		return;
	}
	const auto found = m_surface_metas.find(image.info.metadata.range.address);
	if (found == m_surface_metas.end() || found->second.owner != id ||
	    found->second.clear_mask.none()) {
		return;
	}
	auto& meta    = found->second;
	auto  aspects = vk::ImageAspectFlags {vk::ImageAspectFlagBits::eDepth};
	if (image.info.metadata.stencil_compressed && image.info.HasStencil()) {
		aspects |= vk::ImageAspectFlagBits::eStencil;
	}
	aspects &= ImageAspectMask(image.backing.format);
	const auto     layers = std::min<uint32_t>(image.backing.layers, meta.clear_mask.size());
	vk::ClearValue clear {};
	clear.depthStencil = meta.clear_value;
	for (uint32_t layer = 0; layer < layers;) {
		if (!meta.clear_mask.test(layer)) {
			layer++;
			continue;
		}
		uint32_t end = layer + 1;
		while (end < layers && meta.clear_mask.test(end)) {
			end++;
		}
		ClearImage(m_scheduler.Current(), id, image.backing.format,
		           vk::ImageSubresourceRange {aspects, 0, 1, layer, end - layer}, clear);
		for (uint32_t cleared = layer; cleared < end; cleared++) {
			meta.clear_mask.reset(cleared);
		}
		layer = end;
	}
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	found->second.clear_mask.set(slice, is_clear);
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	DiscardParkedImages(address, size);
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		const FreeSite free_site("unmap", nullptr);
		FreeImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	m_share_depth_stencil = ShareDepthStencilDefault() && !Common::RuntimeToggles::Get("depth_split");
	m_park_images = (ParkImagesDefault() && !Common::RuntimeToggles::Get("park_off")) ||
	                Common::RuntimeToggles::Get("park_images");
	if (m_park_images) {
		DiscardParkedImages(0, 0);
	} else {
		DiscardAllParkedImages();
	}
	Common::PerfSummary::SetGauge(Common::PerfSummary::Gauge::ParkedMiB, m_parked_bytes >> 20u);
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
		Common::PerfSummary::SetGauge(Common::PerfSummary::Gauge::DeviceMiB,
		                              m_total_used_memory >> 20u);
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		uint64_t age        = 16;
		size_t   deletions  = 10;
		if (aggressive) {
			age       = 160;
			deletions = 40;
		} else if (pressured) {
			age       = 80;
			deletions = 20;
		}
		age = std::min(age, tick);
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			if (owner->SafeToDownload() &&
			    (!pressured || owner->info.HasStencil() || !DownloadImageMemory(id))) {
				continue;
			}
			--deletions;
			const FreeSite free_site("gc", nullptr);
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	return downloaded;
}

} // namespace Libs::Graphics
