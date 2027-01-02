/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic {
namespace A64 {

class Jit final {
public:
    explicit Jit(UserConfig conf);

    /// x86Sim: translates what the threads of the shared code ask for (UserConfig::start_background_translation), on this
    /// thread. Returns when nobody has asked for anything for a few seconds.
    void TranslateInBackground();

    /// x86Sim: one translation cache (code, block map, fast dispatch table) shared by several Jits, e.g. one per
    /// host thread of a process. conf.shared_translations must be set; conf.callbacks must be thread-agnostic.
    struct SharedCode;
    static std::shared_ptr<SharedCode> MakeSharedCode(UserConfig conf);
    /// A Jit with its own guest state over a shared translation cache. Of conf only processor_id, tpidr_el0 and
    /// tpidrro_el0 are used (they are per-thread); everything else comes from the shared cache's config.
    Jit(UserConfig conf, std::shared_ptr<SharedCode> shared);
    /// x86Sim: translation statistics of a shared cache (profiling).
    struct SharedStats {
        std::uint64_t blocks = 0, guest_instructions = 0, code_bytes = 0, translate_ns = 0, lookups = 0;
        /// x86Sim Perf 1 (X86SIM_A64_PROFILE only): GetBlock calls, of them from the emitted dispatcher's miss path
        /// (LookupBlockThunk), and where they were answered (per-thread L0, FastDispatch probe, lock-free map)
        std::uint64_t getblock = 0, thunk = 0, l0_hits = 0, probe_hits = 0, lf_hits = 0;
        /// x86Sim: fastmem faults taken, and blocks retranslated with the address check after them
        std::uint64_t fastmem_faults = 0, checked_retranslations = 0;
        /// x86Sim: interpreted (UserConfig::interpret_threshold): blocks run, guest instructions run, PCs sent to translation
        std::uint64_t interp_blocks = 0, interp_insns = 0, interp_unsupported = 0;
        /// x86Sim: translated in the background (UserConfig::start_background_translation): blocks, and the time they took
        std::uint64_t background_blocks = 0, background_ns = 0;
        /// x86Sim (X86SIM_A64_PROFILE only): of translate_ns, the translating threads' CPU time, and the time spent
        /// waiting for the shared lock before emitting (translate_ns is wall time: a thread preempted while
        /// translating counts too)
        std::uint64_t translate_cpu_ns = 0, translate_lock_ns = 0;
    };
    static SharedStats GetSharedStats(const SharedCode& shared);
    /// x86Sim (X86SIM_A64_BLOCKCOUNT=1): how often the translated blocks ran, as a histogram line (empty when off)
    static std::string BlockCountHistogram();
    /// x86Sim Perf 1 (X86SIM_A64_PROFILE): the guest PCs looked up most through the dispatcher's C++ path, (count, pc)
    static std::vector<std::pair<std::uint64_t, std::uint64_t>> TopThunkTargets(std::size_t n, bool callers = false);
    /// x86Sim RAM 4: runs fn(arg) with the shared emitter lock held (every write to translated code, including the
    /// AOT image's link sites, happens under it): libarm64jit drops page-table entries of clean image pages.
    static void WithSharedLock(SharedCode& shared, void (*fn)(void*), void* arg);
    /// x86Sim: the translation lock held across a fork() (libarm64jit's malloc fork hooks): a child forked while
    /// another thread translated would wait for it forever.
    static void LockShared(SharedCode& shared);
    /// x86Sim: in the child, after UnlockShared: the thread that translates in the background is not there.
    static void ForgetBackgroundTranslation(SharedCode& shared);
    /// x86Sim: before the process ends (static objects go): no background translation runs any more, nor starts.
    static void StopBackgroundTranslation(SharedCode& shared);
    static void UnlockShared(SharedCode& shared);
    /// x86sim-retail: in a child forked with the translation lock held (LockShared in a pthread_atfork prepare
    /// handler): the lock as new. Unlocking it there fails (a recursive mutex checks its owner, whose thread id the
    /// child does not have), and the child would wait for it at its first translation.
    static void ResetSharedLockInChild(SharedCode& shared);
    /// x86sim-retail: drops every block this process translated itself (not the AOT image's) and gives their memory back
    /// (code pages, records, the fast dispatch table). No thread may be running translated code: the caller holds them
    /// out of Run. Returns the code bytes released.
    static std::size_t DropLiveTranslations(SharedCode& shared);
    /// x86sim-retail: makes the fallbacks that the loaded image's accesses go to, which otherwise each process makes at its
    /// first use: for a process that others are forked from, which then share them. Returns how many it made.
    static std::size_t MakeImageFallbacks(SharedCode& shared);
    /// x86Sim: gives back the memory of the fast dispatch table alone, a cache of block lookups: an idle process's pages of
    /// it. What runs next fills it again. Guest threads may be running.
    static void DropFastDispatch(SharedCode& shared);
    /// x86Sim: gives back the memory of this Jit's own table of lookups in front of that one, 16 KB. Only the thread that runs
    /// this Jit, outside Run or in a callback.
    void DropThreadDispatch();
    /// x86Sim: frees the memory kept for the next translation, up to 112 KB in a process. Any thread, at any time.
    static void DropScratch();
    /// x86Sim: forgets how often the blocks that are interpreted ran, and gives that table's memory back. Guest threads may be running.
    static void DropInterpretedCounts(SharedCode& shared);
    /// x86Sim Speed 31: descriptors of the blocks this process translated itself (not the image's), persistable ones
    /// with a guest PC in [lo, hi) (training feedback from processes that run on the AOT image).
    static std::vector<std::uint64_t> GetDynamicDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// x86Sim RAM 2 (JIT): descriptors of the AOT image's blocks this process has run (registered on lookup), guest PC
    /// in [lo, hi): with GetDynamicDescriptors, everything the process used (the .live training file's aging).
    static std::vector<std::uint64_t> GetUsedImageDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// x86Sim: host memory held by the shared emitter's maps (memlog; takes the shared lock).
    static std::string GetMemoryReport(SharedCode& shared);
    /// x86Sim: dump translated blocks whose guest PC is in [cache_lo, cache_hi) to path.
    /// Keyed by cache_uuid (16 bytes) + build_id. Returns bytes written, or 0 on failure.
    static std::size_t SavePersistentCache(SharedCode& shared, const std::string& path,
                                           const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                           std::uint64_t cache_lo, std::uint64_t cache_hi);
    /// x86Sim: the host CPU features emitted code may use (Backend::X64::HostFeature bits). Code saved under one
    /// set is not safe to load under another: a persistent cache's key holds them.
    static std::uint64_t HostFeatures();
    /// Load a previously saved cache. Returns blocks restored, or 0 on mismatch/failure.
    static std::size_t LoadPersistentCache(SharedCode& shared, const std::string& path,
                                           const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                           std::uint64_t cache_lo, std::uint64_t cache_hi, bool shared_image = false);
    /// x86Sim: place the next code cache at this address if free (shared AOT image: same layout in every process).
    static void SetCodeCacheAddress(std::uint64_t address);
    /// x86Sim: the next code cache also reserves an overflow region of up to `bytes` ending at `end`, where new code
    /// goes once the cache is full (shared translations never free code). It must be within rel32 reach of the cache's
    /// first MBs (prelude, constant pool); a smaller region is taken when the range is partly in use, none if no 64 MB fit.
    static void SetCodeCacheOverflow(std::uint64_t end, std::size_t bytes);
    /// x86Sim: bytes of the overflow region in use (0: still in the main code cache) and its size
    static std::uint64_t OverflowUsed(SharedCode& shared);
    static std::uint64_t OverflowSize(SharedCode& shared);
    /// x86Sim: one-line notices (e.g. the switch to the overflow region) go here instead of stderr
    static void SetNoticeHook(void (*hook)(const char* line));
    /// x86Sim RAM 13: page of host-call stubs (RWX, 16 bytes per stub) every CallFunction goes through.
    static void SetHostCallStubs(void* base, std::size_t bytes);
    /// x86Sim: FastDispatch table entries (power of two, 4K-1M) for emitters created after this call.
    static void SetFastDispatchEntries(std::size_t n);
    /// x86Sim: code whose pointers carry tags in their top byte, for blocks translated after this call: they drop it from the
    /// start (fastmem_unchecked), where others fault eight times first. The Objective-C runtime of an arm64e iOS is such code.
    static void SetTaggedCode(std::uint64_t lo, std::uint64_t hi);
    /// x86Sim: AOT. Location descriptors of the blocks in a saved cache, in the order of their code (empty on mismatch or failure).
    /// build_id 0 accepts any build (the hot set outlives codegen changes; only the image UUID must match).
    static std::vector<std::uint64_t> ReadPersistentDescriptors(const std::string& path,
                                                                const std::uint8_t cache_uuid[16],
                                                                std::uint64_t build_id);
    /// x86Sim: AOT. Translate the block at a location descriptor without running it.
    void Pretranslate(std::uint64_t location_descriptor);

    /// x86Sim Speed 18 (chunked AOT image). Translate a block and append its direct successors (link targets, call
    /// return addresses); false if it was already translated.
    bool PretranslateCollect(std::uint64_t location_descriptor, std::vector<std::uint64_t>& successors);
    /// Drop every registered block and emit from this offset (from the code begin) on.
    static void BeginChunk(SharedCode& shared, std::uint64_t code_off);
    /// Current emit offset from the code begin; total slab capacity.
    static std::uint64_t ChunkCodeEnd(SharedCode& shared);
    static std::uint64_t CodeCapacity(SharedCode& shared);
    /// Release the pages of [from_off, to_off) (a saved chunk).
    static void DiscardCode(SharedCode& shared, std::uint64_t from_off, std::uint64_t to_off);
    /// Save the blocks emitted from code_off on as a chunk file. Returns bytes written.
    static std::size_t SaveChunk(SharedCode& shared, const std::string& path, const std::uint8_t cache_uuid[16],
                                 std::uint64_t build_id, std::uint64_t cache_lo, std::uint64_t cache_hi, std::uint64_t code_off);
    /// Restore a merged constant pool; new constants go from byte offset region_off on.
    static void SetConstantPoolRegion(SharedCode& shared, const std::vector<std::uint8_t>& pool, std::size_t region_off);
    static std::size_t ConstantPoolUsed(SharedCode& shared);
    static std::vector<std::uint8_t> ReadPersistentPool(const std::string& path);
    ~Jit();

    /**
     * Runs the emulated CPU.
     * Cannot be recursively called.
     */
    HaltReason Run();

    /**
     * Step the emulated CPU for one instruction.
     * Cannot be recursively called.
     */
    HaltReason Step();

    /**
     * Clears the code cache of all compiled code.
     * Can be called at any time. Halts execution if called within a callback.
     */
    void ClearCache();

    /**
     * Invalidate the code cache at a range of addresses.
     * @param start_address The starting address of the range to invalidate.
     * @param length The length (in bytes) of the range to invalidate.
     */
    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length);

    /**
     * Reset CPU state to state at startup. Does not clear code cache.
     * Cannot be called from a callback.
     */
    void Reset();

    /**
     * Stops execution in Jit::Run.
     */
    void HaltExecution(HaltReason hr = HaltReason::UserDefined1);

    /**
     * Clears a halt reason from flags.
     * Warning: Only use this if you're sure this won't introduce races.
     */
    void ClearHalt(HaltReason hr = HaltReason::UserDefined1);

    /// Read Stack Pointer
    std::uint64_t GetSP() const;
    /// Modify Stack Pointer
    void SetSP(std::uint64_t value);

    /// Read Program Counter
    std::uint64_t GetPC() const;
    /// Modify Program Counter
    void SetPC(std::uint64_t value);

    /// Read general-purpose register.
    /// x86Sim Perf 1e: where the guest registers live (fixed for the Jit's lifetime): the native-call boundary reads
    /// and writes them directly instead of one out-of-line accessor call per register (~28 per native call).
    struct StatePointers {
        std::uint64_t* reg;  // x0..x30
        std::uint64_t* sp;
        std::uint64_t* pc;
        std::uint64_t* vec;  // 32 x 128-bit, two u64 each
    };
    StatePointers GetStatePointers();

    std::uint64_t GetRegister(std::size_t index) const;
    /// Modify general-purpose register.
    void SetRegister(size_t index, std::uint64_t value);

    /// Read all general-purpose registers.
    std::array<std::uint64_t, 31> GetRegisters() const;
    /// Modify all general-purpose registers.
    void SetRegisters(const std::array<std::uint64_t, 31>& value);

    /// Read floating point and SIMD register.
    Vector GetVector(std::size_t index) const;
    /// Modify floating point and SIMD register.
    void SetVector(std::size_t index, Vector value);

    /// Read all floating point and SIMD registers.
    std::array<Vector, 32> GetVectors() const;
    /// Modify all floating point and SIMD registers.
    void SetVectors(const std::array<Vector, 32>& value);

    /// View FPCR.
    std::uint32_t GetFpcr() const;
    /// Modify FPCR.
    void SetFpcr(std::uint32_t value);

    /// View FPSR.
    std::uint32_t GetFpsr() const;
    /// Modify FPSR.
    void SetFpsr(std::uint32_t value);

    /// View PSTATE
    std::uint32_t GetPstate() const;
    /// Modify PSTATE
    void SetPstate(std::uint32_t value);

    /// x86Sim: guest signals for faults in translated code (libarm64jit signals.cpp). The guest PC of the block whose
    /// code contains host address `rip` (nullopt: not in a block, e.g. a prelude helper). Takes the shared lock.
    std::optional<std::uint64_t> GuestBlockAtHostAddress(std::uint64_t rip);
    /// Pinned guest registers (UserConfig::pinned_regs) live in host registers inside translated code: takes them from a signal
    /// context's registers into this Jit's state, or puts them back. host: by x86-64 register number.
    /// rip: where it was interrupted (a loop has other guest registers there), xmm: its XMM registers, one after the other
    void LoadPinnedFromHost(std::uint64_t rip, const std::array<std::uint64_t, 16>& host, const void* xmm);
    void StorePinnedToHost(std::array<std::uint64_t, 16>& host) const;
    /// Where interrupted translated code (at a block's own stack depth) jumps to leave Run() at once (the pinned
    /// registers and MXCSR are written back on the way).
    const void* ForceReturnAddress() const;
    /// Whether this thread is in the interpreter of cold code (UserConfig::interpret_threshold), in its innermost Run:
    /// a fault in a memory callback there is the guest access at GetPC() (the state before that instruction).
    bool InInterpreter() const;
    /// From a signal handler on this thread, after a guest signal handler changed the state (SetRegisters, SetPC...):
    /// abandon the interpreted instruction and continue from the new state. The caller restores the signal mask first.
    [[noreturn]] void LeaveInterpreter();

    /// Clears exclusive state for this core.
    void ClearExclusiveState();

    /**
     * Returns true if Jit::Run was called but hasn't returned yet.
     * i.e.: We're in a callback.
     */
    bool IsExecuting() const;

    /// Debugging: Dump a disassembly all of compiled code to the console.
    void DumpDisassembly() const;

    /*
     * Disassemble the instructions following the current pc and return
     * the resulting instructions as a vector of their string representations.
     */
    std::vector<std::string> Disassemble() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace A64
}  // namespace Dynarmic
