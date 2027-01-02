/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4324)  // Structure was padded due to alignment specifier
#endif

struct A64JitState {
    using ProgramCounterType = u64;

    // x86Sim Perf 20: r15 points kR15Bias bytes into the state, so pc and reg[0..30] ([-128, +120]) are disp8 operands
    // (x16-x30 took a 4-byte displacement each); every r15-relative offset is JSO(field). With pc before them the pairs that
    // functions save (x21 and x22, ...) are 16 aligned bytes (A64EmitX64::FindPairMoves).
    static constexpr std::ptrdiff_t kR15Bias = 128;

    A64JitState() {
        ResetRSB();
        for (size_t i = 0; i < kDispatchEntries; i++) {
            dispatch[i] = {NoDispatch(i), nullptr};
        }
    }

    // x86Sim shared translations: where this thread's indirect branches and unlinked links went last: guest PC and its code, for
    // code that runs with an FPCR of 0. The index is the PC / 4. Translated code compares the PC and jumps; the shared handler
    // fills an entry (A64EmitX64::GenTerminalHandlers), and whoever invalidates a block takes it out of every thread's table
    // (Unpatch).
    struct Dispatch {
        u64 pc;
        const void* code;
    };
    static constexpr size_t kDispatchEntries = 1024;
    static constexpr size_t DispatchIndex(u64 pc) { return (pc >> 2) & (kDispatchEntries - 1); }
    /// No guest PC that belongs to entry i
    static constexpr u64 NoDispatch(size_t i) { return i == 0 ? 4 : 0; }

    /// Empties these entries. It writes only to those that have something: an idle thread's table has no memory (DropDispatch).
    void EmptyDispatch(size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            if (__atomic_load_n(&dispatch[i].pc, __ATOMIC_ACQUIRE) != NoDispatch(i)) {
                __atomic_store_n(&dispatch[i].pc, NoDispatch(i), __ATOMIC_RELEASE);
            }
        }
    }
    /// Empties the table and gives its whole pages back. Only the thread itself, and not from translated code, which reads an
    /// entry in two steps. Zeros are an empty entry, but for the first one: its page stays.
    void DropDispatch();

    u64 pc = 0;
    std::array<u64, 31> reg{};
    u64 sp = 0;

    // As lahf and seto leave a compare in ax: N, Z and V, and in bit 8 the borrow, which is the inverse of C. Compares are what
    // sets the flags most, and need no cmc then. The upper half may have anything.
    u32 cpsr_nzcv = NZCV::x64_borrow;

    u32 GetPstate() const {
        return NZCV::FromX64(cpsr_nzcv ^ NZCV::x64_borrow);
    }
    void SetPstate(u32 new_pstate) {
        cpsr_nzcv = NZCV::ToX64(new_pstate) ^ NZCV::x64_borrow;
    }

    alignas(64) std::array<u64, 64> vec{};  // Extension registers.

    // For internal use (See: BlockOfCode::RunCode)
    u32 guest_MXCSR = 0x00001f80;
    u32 asimd_MXCSR = 0x00009fc0;
    bool nan_traps = false;  // UserConfig::nan_traps
    volatile u32 halt_reason = 0;

    // Exclusive state
    static constexpr u64 RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFF0ull;
    u8 exclusive_state = 0;

    // x86Sim Perf 6: 32 (was 8). Swift/ObjC call chains are deeper than 8: every return past the eighth level
    // missed and went through the fast dispatch probe (~15% of SpringBoard during an app launch in the handlers).
    static constexpr size_t RSBSize = 32;  // MUST be a power of 2.
    static constexpr size_t RSBPtrMask = RSBSize - 1;
    u32 rsb_ptr = 0;
    std::array<u64, RSBSize> rsb_location_descriptors;
    std::array<u64, RSBSize> rsb_codeptrs;
    void ResetRSB() {
        rsb_location_descriptors.fill(0xFFFFFFFFFFFFFFFFull);
        rsb_codeptrs.fill(0);
    }

    u32 fpsr_exc = 0;
    std::array<u32, qc_slots> fpsr_qc{};  // QC is set where any of them is not zero (EmitContext::QC)
    u32 fpcr = 0;
    u32 GetFpcr() const;
    u32 GetFpsr() const;
    void SetFpcr(u32 value);
    void SetFpsr(u32 value);

    u64 GetUniqueHash() const noexcept {
        const u64 fpcr_u64 = static_cast<u64>(fpcr & A64::LocationDescriptor::fpcr_mask) << A64::LocationDescriptor::fpcr_shift;
        const u64 pc_u64 = pc & A64::LocationDescriptor::pc_mask;
        return pc_u64 | fpcr_u64;
    }

    // x86Sim: per-thread values that a shared translation cache (UserConfig::shared_translations) cannot bake into
    // the code: TPIDR_EL0/TPIDRRO_EL0 locations and this thread's exclusive monitor slots.
    std::uint64_t* tpidr_el0_ptr = nullptr;
    const std::uint64_t* tpidrro_el0_ptr = nullptr;
    void* excl_address_ptr = nullptr;
    void* excl_value_ptr = nullptr;
    // Shared across threads of one process; still live in JitState so persisted blocks load them
    // instead of baking ASLR-sensitive Imm64s (warm MAPERR on ldxr/stxr lock word).
    void* excl_lock_ptr = nullptr;
    void* excl_addresses_base = nullptr;  // ExclusiveMonitor::exclusive_addresses.data()
    // x86Sim: with Unsafe_IgnoreGlobalMonitor and shared translations, excl_address_ptr/excl_value_ptr point here: a
    // reservation private to this thread (processor_id is a counter mod the monitor size, so monitor slots can be
    // shared by two threads, and without the lock one thread's STXR could compare against the other's LDXR value)
    alignas(16) std::uint64_t own_excl_value[2]{};
    std::uint64_t own_excl_address = 0;
    // x86Sim: ... and the value alone does not tell memory that was changed and changed back, on which lock-free lists
    // without a counter rely (libplatform's OSAtomicDequeue). So an STXR also needs the version that its LDXR saw, of the
    // process's table of versions by address, and makes it a new one. It is odd while the store is under way. A thread
    // can be stopped for long right then, by a signal whose handler runs guest code or by a fork that leaves it behind: who
    // finds the same odd version kExclHeldTries times in a row ends it. That takes about 0.1 s, far more than a thread
    // waits for a processor: the store may still come, and nothing keeps it from memory that was changed back.
    static constexpr size_t kExclVersions = 1024;
    static constexpr u32 kExclHeldTries = 1 << 21;
    u32* excl_versions = nullptr;
    u32* own_excl_version_ptr = nullptr;
    u32 own_excl_version = 0;
    u32 excl_held_version = 0;
    u32 excl_held_tries = 0;

    // x86Sim shared translations: guest calls and returns are host calls and returns
    // (A64EmitX64::EmitCallTerminal). rsp of the running RunCode with no guest call on it, and how far calls may push it
    std::uint64_t call_stack_base = 0;
    std::uint64_t call_stack_limit = 0;
    // ... and what StackLayout holds otherwise: rsp moves with the guest's calls
    struct alignas(16) Spill {
        std::array<std::array<u64, 2>, SpillCount> slot;
        bool check_bit;
    } spill{};

    // x86Sim: the code that stores what translated code has of the guest's registers, and that loads it again. What handles an
    // access that faulted calls them: a loop with a register map of its own has other ones (FakeCall::pinned_routines)
    const void* store_pinned = nullptr;
    const void* load_pinned = nullptr;

    alignas(16) std::array<Dispatch, kDispatchEntries> dispatch;
};

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

using CodePtr = const void*;

static_assert(offsetof(A64JitState, reg) % 16 == 8);

// x86Sim Perf 20: an A64JitState field's offset from r15
#define JSO(field) (static_cast<std::ptrdiff_t>(offsetof(::Dynarmic::Backend::X64::A64JitState, field)) - ::Dynarmic::Backend::X64::A64JitState::kR15Bias)

}  // namespace Dynarmic::Backend::X64
