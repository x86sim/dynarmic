/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <initializer_list>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "dynarmic/interface/optimization_flags.h"

namespace Dynarmic {
class ExclusiveMonitor;
}  // namespace Dynarmic

namespace Dynarmic {
namespace A64 {

using VAddr = std::uint64_t;

using Vector = std::array<std::uint64_t, 2>;
static_assert(sizeof(Vector) == sizeof(std::uint64_t) * 2, "Vector must be 128 bits in size");

enum class Exception {
    /// An UndefinedFault occured due to executing instruction with an unallocated encoding
    UnallocatedEncoding,
    /// An UndefinedFault occured due to executing instruction containing a reserved value
    ReservedValue,
    /// An unpredictable instruction is to be executed. Implementation-defined behaviour should now happen.
    /// This behaviour is up to the user of this library to define.
    /// Note: Constraints on unpredictable behaviour are specified in the ARMv8 ARM.
    UnpredictableInstruction,
    /// A WFI instruction was executed. You may now enter a low-power state. (Hint instruction.)
    WaitForInterrupt,
    /// A WFE instruction was executed. You may now enter a low-power state if the event register is clear. (Hint instruction.)
    WaitForEvent,
    /// A SEV instruction was executed. The event register of all PEs should be set. (Hint instruction.)
    SendEvent,
    /// A SEVL instruction was executed. The event register of the current PE should be set. (Hint instruction.)
    SendEventLocal,
    /// A YIELD instruction was executed. (Hint instruction.)
    Yield,
    /// A BRK instruction was executed. (Hint instruction.)
    Breakpoint,
    /// Attempted to execute a code block at an address for which MemoryReadCode returned std::nullopt.
    /// (Intended to be used to emulate memory protection faults.)
    NoExecuteFault,
};

enum class DataCacheOperation {
    /// DC CISW
    CleanAndInvalidateBySetWay,
    /// DC CIVAC
    CleanAndInvalidateByVAToPoC,
    /// DC CSW
    CleanBySetWay,
    /// DC CVAC
    CleanByVAToPoC,
    /// DC CVAU
    CleanByVAToPoU,
    /// DC CVAP
    CleanByVAToPoP,
    /// DC ISW
    InvalidateBySetWay,
    /// DC IVAC
    InvalidateByVAToPoC,
    /// DC ZVA
    ZeroByVA,
};

enum class InstructionCacheOperation {
    /// IC IVAU
    InvalidateByVAToPoU,
    /// IC IALLU
    InvalidateAllToPoU,
    /// IC IALLUIS
    InvalidateAllToPoUInnerSharable
};

enum class AtomicCompareExchangeResult {
    Exchanged,
    Mismatch,
    Abort,
    Unsupported,
};

struct UserCallbacks {
    virtual ~UserCallbacks() = default;

    // All reads through this callback are 4-byte aligned.
    // Memory must be interpreted as little endian.
    virtual std::optional<std::uint32_t> MemoryReadCode(VAddr vaddr) { return MemoryRead32(vaddr); }

    // Reads through these callbacks may not be aligned.
    virtual std::uint8_t MemoryRead8(VAddr vaddr) = 0;
    virtual std::uint16_t MemoryRead16(VAddr vaddr) = 0;
    virtual std::uint32_t MemoryRead32(VAddr vaddr) = 0;
    virtual std::uint64_t MemoryRead64(VAddr vaddr) = 0;
    /// x86Sim: the current value of a 64-bit slot the code loads a branch target from (an import stub's GOT entry),
    /// or nullopt when it cannot be read safely. Used only for guarded direct links (A64StubLinkPass).
    virtual std::optional<std::uint64_t> MemoryReadConstant64(VAddr) { return std::nullopt; }
    virtual Vector MemoryRead128(VAddr vaddr) = 0;

    // Writes through these callbacks may not be aligned.
    virtual void MemoryWrite8(VAddr vaddr, std::uint8_t value) = 0;
    virtual void MemoryWrite16(VAddr vaddr, std::uint16_t value) = 0;
    virtual void MemoryWrite32(VAddr vaddr, std::uint32_t value) = 0;
    virtual void MemoryWrite64(VAddr vaddr, std::uint64_t value) = 0;
    virtual void MemoryWrite128(VAddr vaddr, Vector value) = 0;

    // Writes through these callbacks may not be aligned.
    virtual bool MemoryWriteExclusive8(VAddr /*vaddr*/, std::uint8_t /*value*/, std::uint8_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive16(VAddr /*vaddr*/, std::uint16_t /*value*/, std::uint16_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive32(VAddr /*vaddr*/, std::uint32_t /*value*/, std::uint32_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive64(VAddr /*vaddr*/, std::uint64_t /*value*/, std::uint64_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive128(VAddr /*vaddr*/, Vector /*value*/, Vector /*expected*/) { return false; }

    // A little-endian compare-exchange of size bytes. On mismatch, return the
    // observed value through expected. Report guest access faults before returning Abort.
    virtual AtomicCompareExchangeResult MemoryAtomicCompareExchange(VAddr, std::size_t,
                                                                     void*, const void*) {
        return AtomicCompareExchangeResult::Unsupported;
    }

    // If this callback returns true, the JIT will assume MemoryRead* callbacks will always
    // return the same value at any point in time for this vaddr. The JIT may use this information
    // in optimizations.
    // A conservative implementation that always returns false is safe.
    virtual bool IsReadOnlyMemory(VAddr /*vaddr*/) { return false; }

    /// The interpreter must execute exactly num_instructions starting from PC.
    virtual void InterpreterFallback(VAddr pc, size_t num_instructions) = 0;

    // This callback is called whenever a SVC instruction is executed.
    virtual void CallSVC(std::uint32_t swi) = 0;

    virtual void ExceptionRaised(VAddr pc, Exception exception) = 0;
    virtual void DataCacheOperationRaised(DataCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionCacheOperationRaised(InstructionCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionSynchronizationBarrierRaised() {}

    // Timing-related callbacks
    // ticks ticks have passed
    virtual void AddTicks(std::uint64_t ticks) = 0;
    // How many more ticks am I allowed to execute?
    virtual std::uint64_t GetTicksRemaining() = 0;
    // Get value in the emulated counter-timer physical count register.
    virtual std::uint64_t GetCNTPCT() = 0;

    /// x86Sim: a background translation (UserConfig::start_background_translation) reads guest code from here on, on the
    /// thread of the translation. The guest may change or unmap that code meanwhile: MemoryReadCode must not fault then,
    /// and must not answer from anything read before this call.
    virtual void BackgroundCodeReadsBegin() {}
    // (Stored translations call these functions by their place in the vtable: new ones go here, at the end.)
};

/// EL0 address layout for PAuth pointer stripping. Both address ranges use
/// the same virtual address width and top-byte settings.
struct PAuthAddressLayout {
    std::uint8_t virtual_address_bits;
    bool instruction_top_byte_ignored;
    bool data_top_byte_ignored;
};

/// x86Sim Perf 14: guest registers kept in host registers across blocks: 0 to 30 are Xn, 31 is SP, 32 is NZCV. The one place that
/// says which host register holds which: a list of guest registers takes `hosts` in their order.
/// They are stored to / loaded from the JitState around everything that reads guest registers from C++ (svc, exceptions, the
/// interpreter, memory fallbacks, every exit to the dispatcher's caller) and loaded on RunCode entry.
class PinnedRegisters {
public:
    /// x86-64 register numbers. C++ keeps the first kCalleeSaved; translated code saves the others around its calls into C++.
    static constexpr std::array<std::uint8_t, 11> hosts{12, 13, 14, 5, 8, 9, 10, 11, 7, 6, 3};
    static constexpr std::size_t kCalleeSaved = 4;
    static constexpr std::size_t kMost = 10;  // the last one is for a loop with a map of its own (Backend::X64::LoopMap)

    constexpr PinnedRegisters(std::initializer_list<int> list = {}) {
        for (const int guest : list) {
            Add(guest);
        }
    }
    constexpr void Add(int guest) {
        if (guest >= 0 && guest <= 32 && count < kMost) {
            guests[count++] = static_cast<std::uint8_t>(guest);
        }
    }
    constexpr std::size_t size() const { return count; }
    constexpr int Guest(std::size_t i) const { return guests[i]; }
    constexpr void Set(std::size_t i, int guest) {
        guests[i] = static_cast<std::uint8_t>(guest);
        count = i < count ? count : i + 1;
    }
    /// f(guest register, host register), of those in [from, to)
    template<typename F>
    constexpr void ForEach(F&& f, std::size_t from = 0, std::size_t to = hosts.size()) const {
        for (std::size_t i = from; i < count && i < to; i++) {
            f(static_cast<int>(guests[i]), static_cast<int>(hosts[i]));
        }
    }

private:
    std::array<std::uint8_t, hosts.size()> guests{};
    std::size_t count = 0;
};

struct UserConfig {
    UserCallbacks* callbacks;

    size_t processor_id = 0;
    ExclusiveMonitor* global_monitor = nullptr;

    /// This selects other optimizations than can't otherwise be disabled by setting other
    /// configuration options. This includes:
    /// - IR optimizations
    /// - Block linking optimizations
    /// - RSB optimizations
    /// This is intended to be used for debugging.
    OptimizationFlag optimizations = all_safe_optimizations;

    bool HasOptimization(OptimizationFlag f) const {
        if (!unsafe_optimizations) {
            f &= all_safe_optimizations;
        }
        return (f & optimizations) != no_optimizations;
    }

    /// This enables unsafe optimizations that reduce emulation accuracy in favour of speed.
    /// For safety, in order to enable unsafe optimizations you have to set BOTH this flag
    /// AND the appropriate flag bits above.
    /// The prefered and tested mode for this library is with unsafe optimizations disabled.
    bool unsafe_optimizations = false;

    /// When set to true, UserCallbacks::DataCacheOperationRaised will be called when any
    /// data cache instruction is executed. Notably DC ZVA will not implicitly do anything.
    /// When set to false, UserCallbacks::DataCacheOperationRaised will never be called.
    /// Executing DC ZVA in this mode will result in zeros being written to memory.
    bool hook_data_cache_operations = false;

    /// When set to true, UserCallbacks::InstructionSynchronizationBarrierRaised will be
    /// called when an ISB instruction is executed.
    /// When set to false, ISB will be treated as a NOP instruction.
    bool hook_isb = false;

    /// When set to true, UserCallbacks::ExceptionRaised will be called when any hint
    /// instruction is executed.
    bool hook_hint_instructions = false;

    /// Model EL0 with PAuth address keys IA, IB, DA, and DB disabled. Address
    /// signing and authentication leave the pointer unchanged in this mode.
    bool ptrauth_address_keys_disabled = false;

    /// Address layout for XPACI, XPACD and XPACLRI, independent of the key
    /// enables. Supply a virtual address width of 1 through 55 bits.
    std::optional<PAuthAddressLayout> ptrauth_address_layout = std::nullopt;

    /// PACGA's QARMA5 key, as the high 64 bits followed by the low 64 bits.
    /// All threads of an emulated process should use the same key.
    std::optional<std::array<std::uint64_t, 2>> ptrauth_generic_key = std::nullopt;

    /// Counter-timer frequency register. The value of the register is not interpreted by
    /// dynarmic.
    std::uint32_t cntfrq_el0 = 600000000;

    /// CTR_EL0<27:24> is log2 of the cache writeback granule in words.
    /// CTR_EL0<23:20> is log2 of the exclusives reservation granule in words.
    /// CTR_EL0<19:16> is log2 of the smallest data/unified cacheline in words.
    /// CTR_EL0<15:14> is the level 1 instruction cache policy.
    /// CTR_EL0<3:0> is log2 of the smallest instruction cacheline in words.
    std::uint32_t ctr_el0 = 0x8444c004;

    /// DCZID_EL0<3:0> is log2 of the block size in words
    /// DCZID_EL0<4> is 0 if the DC ZVA instruction is permitted.
    std::uint32_t dczid_el0 = 4;

    /// Pointer to where TPIDRRO_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    const std::uint64_t* tpidrro_el0 = nullptr;

    /// Pointer to where TPIDR_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    std::uint64_t* tpidr_el0 = nullptr;

    /// Pointer to the page table which we can use for direct page table access.
    /// If an entry in page_table is null, the relevant memory callback will be called.
    /// If page_table is nullptr, all memory accesses hit the memory callbacks.
    void** page_table = nullptr;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of page_table. Valid values are between 12 and 64 inclusive.
    /// This is only used if page_table is not nullptr.
    size_t page_table_address_space_bits = 36;
    /// Masks out the first N bits in host pointers from the page table.
    /// The intention behind this is to allow users of Dynarmic to pack attributes in the
    /// same integer and update the pointer attribute pair atomically.
    /// If the configured value is 3, all pointers will be forcefully aligned to 8 bytes.
    int page_table_pointer_mask_bits = 0;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// page table. If true, Dynarmic will silently mirror page_table's address space. If
    /// false, accessing memory outside of page_table bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if page_table is not nullptr.
    bool silently_mirror_page_table = true;
    /// Determines if the pointer in the page_table shall be offseted locally or globally.
    /// 'false' will access page_table[addr >> bits][addr & mask]
    /// 'true'  will access page_table[addr >> bits][addr]
    /// Note: page_table[addr >> bits] will still be checked to verify active pages.
    ///       So there might be wrongly faulted pages which maps to nullptr.
    ///       This can be avoided by carefully allocating the memory region.
    bool absolute_offset_page_table = false;
    /// Determines if we should detect memory accesses via page_table that straddle are
    /// misaligned. Accesses that straddle page boundaries will fallback to the relevant
    /// memory callback.
    /// This value should be the required access sizes this applies to ORed together.
    /// To detect any access, use: 8 | 16 | 32 | 64 | 128.
    std::uint8_t detect_misaligned_access_via_page_table = 0;
    /// Determines if the above option only triggers when the misalignment straddles a
    /// page boundary.
    bool only_detect_misalignment_via_page_table_on_page_boundary = false;

    /// Fastmem Pointer
    /// This should point to the beginning of a 2^page_table_address_space_bits bytes
    /// address space which is in arranged just like what you wish for emulated memory to
    /// be. If the host page faults on an address, the JIT will fallback to calling the
    /// MemoryRead*/MemoryWrite* callbacks.
    std::optional<uintptr_t> fastmem_pointer = std::nullopt;
    /// Determines if instructions that pagefault should cause recompilation of that block
    /// with fastmem disabled.
    /// Recompiled code will use the page_table if this is available, otherwise memory
    /// accesses will hit the memory callbacks.
    bool recompile_on_fastmem_failure = true;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of fastmem arena. Valid values are between 12 and 64 inclusive.
    /// This is only used if fastmem_pointer is set.
    size_t fastmem_address_space_bits = 36;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// fastmem arena. If true, Dynarmic will silently mirror fastmem's address space. If
    /// false, accessing memory outside of fastmem bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if fastmem_pointer is set.
    bool silently_mirror_fastmem = true;
    /// x86Sim (RAM 3): the host checks the address range. With fastmem_pointer == 0 (guest address == host address)
    /// and fastmem_address_space_bits == 47 on x86-64, an address with any of bits 47-63 set is non-canonical (#GP) or
    /// kernel space: the access faults and the fastmem fault handler calls the callback. No inline check, no
    /// out-of-line stub, no r13 base (r13 becomes an allocatable register). Ignored when silently_mirror_fastmem.
    bool fastmem_unchecked = false;

    /// x86Sim: x86 makes other NaNs than ARM does. With this the host raises an exception where an operation makes one, and no code
    /// looks for them. Linux on x86-64 with AVX; the process's signal handlers have to call HandleNaNTrap (nan_trap.h).
    bool nan_traps = false;

    /// Determines if we should use the above fastmem_pointer for exclusive reads and
    /// writes. On x64, dynarmic currently relies on x64 cmpxchg semantics which may not
    /// provide fully accurate emulation.
    bool fastmem_exclusive_access = false;
    /// Determines if exclusive access instructions that pagefault should cause
    /// recompilation of that block with fastmem disabled. Recompiled code will use memory
    /// callbacks.
    bool recompile_on_exclusive_fastmem_failure = true;

    /// This option relates to translation. Generally when we run into an unpredictable
    /// instruction the ExceptionRaised callback is called. If this is true, we define
    /// definite behaviour for some unpredictable instructions.
    bool define_unpredictable_behaviour = false;

    /// HACK:
    /// This tells the translator a wall clock will be used, thus allowing it
    /// to avoid writting certain unnecessary code only needed for cycle timers.
    bool wall_clock_cntpct = false;

    /// This allows accurately emulating protection fault handlers. If true, we check
    /// for exit after every data memory access by the emulated program.
    bool check_halt_on_memory_access = false;

    /// This option allows you to disable cycle counting. If this is set to false,
    /// AddTicks and GetTicksRemaining are never called, and no cycle counting is done.
    bool enable_cycle_counting = true;

    // Minimum size is about 8MiB. Maximum size is about 128MiB (arm64 host) or 2GiB (x64 host).
    // Maximum size is limited by the maximum length of a x86_64 / arm64 jump.
    size_t code_cache_size = 128 * 1024 * 1024;  // bytes

    /// x86Sim: the translation cache is shared by several Jits (one per thread) through Jit::MakeSharedCode.
    /// Emitted code then takes tpidr_el0/tpidrro_el0 and the exclusive monitor slot (processor_id) from the running
    /// Jit's state, the fast dispatch table and block links are updated with atomic stores, and code is never freed
    /// while the process runs (invalidation only unlinks blocks). callbacks must not depend on which Jit runs.
    bool shared_translations = false;

    /// x86Sim: blocks are only translated, for Jit::SavePersistentCache, and never run or invalidated: the tables only that
    /// needs stay empty (180 MB for 3.2 million blocks).
    bool only_translates = false;

    /// x86Sim: an "svc; ret" thunk block skips PushRSB and ends in FastDispatchHint (not PopRSBHint, which is
    /// ReturnFromRunCode with RSB off), so the ret block runs without leaving Run(). Frontend only.
    bool fuse_svc_ret = false;

    /// x86Sim: conditional branches become side exits, up to this many per block (A64::TranslationOptions::max_side_exits)
    std::size_t max_side_exits = 0;

    /// x86Sim: tiered translation: a block runs in the interpreter (backend/x64/a64_interp.h) its first this many
    /// times and is translated after that (0: always translated)
    std::size_t interpret_threshold = 0;

    /// x86Sim: background translation, with shared_translations and interpret_threshold: a block that has run that many times
    /// is translated by another thread and stays in the interpreter until it is ready. This starts that thread, which calls
    /// Jit::TranslateInBackground on a Jit of its own over the same shared code; false: it can't, translate as before. Called
    /// once a process has translated background_translation_after blocks itself, and again when it translates after the
    /// thread ended.
    bool (*start_background_translation)() = nullptr;
    std::size_t background_translation_after = 64;
    /// How often a block runs in the interpreter while it waits. After that its own thread translates it.
    std::size_t background_translation_patience = 64;

    /// x86Sim: import stubs link directly to their GOT slot's current target, guarded (A64StubLinkPass).
    bool link_import_stubs = false;

    /// x86Sim Perf 8: blocks starting in [persist_svc_lo, persist_svc_hi) call CallSVC through the callbacks object's
    /// vtable (`this` relocated, no host function address embedded), so an svc thunk block there can be persisted.
    /// The embedder guarantees the code there is the same in every process (the libsystem stub dylibs).
    std::uint64_t persist_svc_lo = 0, persist_svc_hi = 0;

    /// More than PinnedRegisters::kCalleeSaved only with fastmem_unchecked and shared_translations.
    PinnedRegisters pinned_regs;

    /// x86Sim: indirect calls, and returns of functions that restore a frame and branched since the compare, leave NZCV
    /// undefined (the procedure call standard), so a compare before one need not store it. With shared_translations.
    bool flags_undefined_across_calls = true;

    /// x86Sim: guest code, [first, second), that was checked for functions that branch on a compare and return its flags to a
    /// caller that reads them: it has none. There a compare before such a ret need not store NZCV either. Other code may have
    /// them (Dart's identity stub).
    std::array<std::pair<std::uint64_t, std::uint64_t>, 3> no_flags_returned{};

    /// x86Sim: guest code, [first, second), whose STXR only compares the memory's value to what its LDXR read, with shared_translations
    /// and Unsafe_IgnoreGlobalMonitor. Elsewhere an STXR fails also when another one changed the memory and it was changed back, on
    /// which lists without a counter rely. For code that has no such lists, and all of an address's exclusives: libobjc's retain and
    /// release take half as long again with it.
    std::pair<std::uint64_t, std::uint64_t> exclusives_by_value{};

    /// x86Sim Perf 9: when false, a LinkBlock to a higher PC than its block's start does not check halt_reason (the
    /// backward links of every cycle still do).
    bool halt_check_all_links = false;

    /// x86Sim: when non-zero, the block at this guest PC is emitted as a hand-written x86 objc_msgSend
    /// cache probe (no A64 translate, no CallSVC). Hits FastDispatch to the IMP; misses go to uncached.
    std::uint64_t inline_objc_msgsend = 0;
    std::uint64_t inline_objc_uncached = 0;
    std::uint64_t inline_objc_tagged = 0;
    /// Optional atomic hit/miss counters (64-bit) updated with lock inc from the probe.
    std::uint64_t* inline_objc_hit_counter = nullptr;
    std::uint64_t* inline_objc_miss_counter = nullptr;

    /// Internal use only
    bool very_verbose_debugging_output = false;
};

}  // namespace A64
}  // namespace Dynarmic
