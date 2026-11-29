#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_

#include "common/abi.h"
#include "common/common.h"

namespace Libs::Graphics {

class Presenter;

[[nodiscard]] Presenter& WindowInit(uint32_t width, uint32_t height);
// The window's native handles for a second Vulkan instance (PSVI's presenter): kind 1 = Xlib
// (display = Display*, window = Window), 2 = Wayland (wl_display*, wl_surface*), 3 = Win32
// (HINSTANCE, HWND). Releases the emulator's own swapchain first (one swapchain per window).
// Returns false when no window exists or the video driver is none of these.
bool WindowReleaseForExternalPresenter(uint32_t* kind, void** display, uint64_t* window);
void                     WindowRun();
void                     WindowShutdown();

// Nits of the display showing the game window; the defaults apply when the host reports none.
struct DisplayLuminance {
	float max_full_frame = 80.0f;
	float max            = 1000.0f;
	float min            = 0.0f;
};

[[nodiscard]] DisplayLuminance WindowGetDisplayLuminance();

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_ */
