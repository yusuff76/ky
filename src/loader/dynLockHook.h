#ifndef KYTY_LOADER_DYN_LOCK_HOOK_H_
#define KYTY_LOADER_DYN_LOCK_HOOK_H_

// Machine code of the DYN_LOCKS title patch (titlePatches.cpp): a call-site-independent wrapper
// around GTA VI's dynamic-resource lock (eboot va 0x133e600, `lock(dynres = rdi, lockinfo = rsi)`).
// Header-only so the hook-cost benchmark compiles the exact same bytes.
//
// The function's first 20 bytes (push rbp; mov rbp,rsp; push r15..rbx; sub rsp,0x768; all
// position independent) are replaced by `jmp [rip+0]; dq wrapper` + 6 NOPs. The stub holds:
//   body:    the 20 original bytes, `jmp [rip+0]; dq entry+20`
//   wrapper: push rsi (lockinfo); call body; pop r11; read lockinfo +0 (locked address),
//            +0x18 (u32 size), +0x30 (resource object: +0x10 type bits, +0x18 base) and the
//            caller's return address; append {address, size | (type & 0x1f80) << 32, base,
//            caller, tag} to the ring (64-byte entries) with one `lock xadd` on its write index;
//            tag = index + 1 stored last; ret.
// Stack alignment is unchanged for the body (one push + one call = the original call depth + 16).
// Only caller-saved registers other than RAX (the return value) are clobbered after the body.
// No lock, no system call, no thread-local storage (guest threads run with the guest's FS).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace Loader::DynLockHook {

// Ring layout shared with PSVI (crates/psvi-ffi/include/psvi_ffi.h, PsviLockRing).
struct Entry {
	uint64_t address;   // lockinfo +0: the locked (sub)resource address
	uint64_t size_type; // lockinfo +0x18 (u32 size) | (object +0x10 & 0x1f80) << 32
	uint64_t base;      // object +0x18: the resource's base address
	uint64_t caller;    // return address of the lock call (which of the 97 call sites)
	uint64_t tag;       // write index + 1, stored last (0 = never written)
	uint64_t reserved[3];
};
static_assert(sizeof(Entry) == 64);

constexpr uint32_t kCapacity = 8192; // power of two

struct alignas(64) Ring {
	std::atomic<uint64_t> write {0};
	uint64_t              reserved[7] {};
	Entry                 entries[kCapacity] {};
};
static_assert(offsetof(Ring, entries) == 64);

constexpr size_t kPatchBytes = 20;
constexpr uint8_t kOriginal[kPatchBytes] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                            0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x68, 0x07, 0x00, 0x00};
constexpr size_t kStubBytes = 0xa0;

inline void Put64(uint8_t* p, uint64_t v) {
	std::memcpy(p, &v, 8);
}

// Fills `stub` (kStubBytes, executable, at address stub_addr) and returns the wrapper's address.
// resume = entry + kPatchBytes. `original` = the entry's kPatchBytes bytes.
inline uint64_t BuildStub(uint8_t* stub, uint64_t stub_addr, const uint8_t* original, uint64_t resume,
                          uint64_t ring_addr, uint32_t capacity) {
	std::memset(stub, 0xcc, kStubBytes);
	std::memcpy(stub, original, kPatchBytes);
	const uint8_t jmp_abs[6] = {0xff, 0x25, 0, 0, 0, 0};
	std::memcpy(stub + 0x14, jmp_abs, 6);
	Put64(stub + 0x1a, resume);
	const uint8_t wrapper[] = {
	    0x56,                                     // 22: push rsi
	    0xe8, 0xd8, 0xff, 0xff, 0xff,             // 23: call body (stub + 0)
	    0x41, 0x5b,                               // 28: pop r11
	    0x48, 0x8b, 0x3c, 0x24,                   // 2a: mov rdi,[rsp] (the caller's return address)
	    0x49, 0x8b, 0x0b,                         // 2e: mov rcx,[r11]
	    0x41, 0x8b, 0x53, 0x18,                   // 31: mov edx,[r11+0x18]
	    0x4d, 0x8b, 0x53, 0x30,                   // 35: mov r10,[r11+0x30]
	    0x45, 0x0f, 0xb7, 0x42, 0x10,             // 39: movzx r8d,word [r10+0x10]
	    0x41, 0x81, 0xe0, 0x80, 0x1f, 0x00, 0x00, // 3e: and r8d,0x1f80
	    0x49, 0xc1, 0xe0, 0x20,                   // 45: shl r8,32
	    0x4c, 0x09, 0xc2,                         // 49: or rdx,r8
	    0x4d, 0x8b, 0x52, 0x18,                   // 4c: mov r10,[r10+0x18]
	    0x49, 0xbb, 0, 0, 0, 0, 0, 0, 0, 0,       // 50: mov r11, ring
	    0x41, 0xb8, 0x01, 0x00, 0x00, 0x00,       // 5a: mov r8d,1
	    0xf0, 0x4d, 0x0f, 0xc1, 0x03,             // 60: lock xadd [r11],r8
	    0x4d, 0x8d, 0x48, 0x01,                   // 65: lea r9,[r8+1]
	    0x41, 0x81, 0xe0, 0, 0, 0, 0,             // 69: and r8d, capacity-1
	    0x49, 0xc1, 0xe0, 0x06,                   // 70: shl r8,6
	    0x4f, 0x8d, 0x44, 0x03, 0x40,             // 74: lea r8,[r11+r8+64]
	    0x49, 0x89, 0x08,                         // 79: mov [r8],rcx
	    0x49, 0x89, 0x50, 0x08,                   // 7c: mov [r8+8],rdx
	    0x4d, 0x89, 0x50, 0x10,                   // 80: mov [r8+16],r10
	    0x49, 0x89, 0x78, 0x18,                   // 84: mov [r8+24],rdi
	    0x4d, 0x89, 0x48, 0x20,                   // 88: mov [r8+32],r9 (tag last)
	    0xc3,                                     // 8c: ret
	};
	static_assert(sizeof(wrapper) == 0x8d - 0x22);
	std::memcpy(stub + 0x22, wrapper, sizeof(wrapper));
	Put64(stub + 0x52, ring_addr);
	const uint32_t mask = capacity - 1;
	std::memcpy(stub + 0x6c, &mask, 4);
	return stub_addr + 0x22;
}

// The 20 bytes written over the function's entry.
inline void BuildEntry(uint8_t* out, uint64_t wrapper) {
	const uint8_t jmp_abs[6] = {0xff, 0x25, 0, 0, 0, 0};
	std::memcpy(out, jmp_abs, 6);
	Put64(out + 6, wrapper);
	std::memset(out + 14, 0x90, kPatchBytes - 14);
}

} // namespace Loader::DynLockHook

#endif // KYTY_LOADER_DYN_LOCK_HOOK_H_
