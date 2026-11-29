#ifndef KYTY_LOADER_TITLE_PATCHES_H_
#define KYTY_LOADER_TITLE_PATCHES_H_

#include <cstdint>

namespace Loader {

struct Program;

// Built-in, title- and version-gated patches of guest code (performance work for one game build,
// like the GTA VI chunk snapshot in heldRange.h). Each patch checks TITLE_ID and APP_VER from
// param.json and the original bytes at its address; any other title, version or byte content
// leaves the program unchanged. KYTY_GAME_PATCH_<NAME>=1 turns an opt-in patch on, =0 turns a
// default-on patch off. Called once, after the main program is relocated and before it runs.
namespace TitlePatches {

void Apply(Program* main_program);

// LABEL_LOADS (GTA VI 01.002.001): a read fault of one of the game's timeline-label polls
// (0x255cc0) on its label array is served from the guest backing: the labels themselves are
// written only by the CPU and by ReleaseMem, which stores them to the backing when other bytes of
// the page are GPU-written. Returns true when the load was completed (RAX set, RIP advanced).
// Verify mode (KYTY_GAME_PATCH_LABEL_LOADS=verify) serves nothing: it notes the backing's value,
// and VerifyLabelLoad compares it with the bytes after the usual fault handling.
[[nodiscard]] bool TryServeLabelLoad(uint64_t pc, uint64_t fault_vaddr, void* native_context);
void               VerifyLabelLoad(uint64_t fault_vaddr);

// DYN_LOCKS (KYTY_GAME_PATCH_DYN_LOCKS=1): the ring the dynamic-resource lock hook appends to
// (layout in dynLockHook.h, PSVI's PsviLockRing), or nullptr when the hook is not installed.
[[nodiscard]] const void* DynLockRing(uint32_t* capacity);

} // namespace TitlePatches

} // namespace Loader

#endif // KYTY_LOADER_TITLE_PATCHES_H_
