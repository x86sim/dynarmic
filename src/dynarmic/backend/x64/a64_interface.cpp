#include <sys/mman.h>
/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <ctime>
#include <memory>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <mutex>
#include <thread>

#include <unistd.h>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_interp.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/memory_pool.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::A64 {

// x86Sim Speed 31 (debug): X86SIM_A64_LIVE_BINS=<file>: live translations binned by guest PC (dyld cache, placed
// Mach-Os in the cache window's top, anything else = unplaced app / plug-in code), rewritten every 256 blocks.
static void LiveBin(u64 pc, size_t insns, size_t bytes) {
    static const char* path = getenv("X86SIM_A64_LIVE_BINS");
    if (!path) return;
    static std::atomic<u64> n[3][3];
    const int b = pc >= 0x180000000ull && pc < 0x2ac000000ull ? 0 : pc >= 0x2ac000000ull && pc < 0x300000000ull ? 1 : 2;  // tvOS / watchOS caches start at 0x180000000
    n[b][0]++; n[b][1] += insns; n[b][2] += bytes;
    if ((n[0][0] + n[1][0] + n[2][0]) % 256) return;
    char f[512];
    snprintf(f, sizeof f, "%s.%d", path, (int)getpid());
    if (FILE* o = fopen(f, "w")) {
        const char* nm[3] = {"cache", "placed", "other"};
        for (int i = 0; i < 3; i++)
            fprintf(o, "%s blocks %llu insns %llu x86 %llu\n", nm[i], (unsigned long long)n[i][0].load(), (unsigned long long)n[i][1].load(), (unsigned long long)n[i][2].load());
        fclose(o);
    }
}


using namespace Backend::X64;

// x86Sim Perf 14: pinned guest registers to and from the JitState; from: the first of them (PinnedRegisters::kCalleeSaved: those that a
// call into C++ does not keep)
static void EmitPinned(BlockOfCode& code, const A64::PinnedRegisters& pinned, bool store, size_t from = 0) {
    pinned.ForEach([&](int guest, int host) {
        const Xbyak::Reg64 h{host};
        if (guest == 32) {
            const auto at = code.dword[code.r15 + JSO(cpsr_nzcv)];
            store ? code.mov(at, h.cvt32()) : code.mov(h.cvt32(), at);
        } else {
            const auto at = code.qword[code.r15 + (guest == 31 ? JSO(sp) : JSO(reg) + 8 * guest)];
            store ? code.mov(at, h) : code.mov(h, at);
        }
    }, from);
}

static RunCodeCallbacks GenRunCodeCallbacks(A64::UserCallbacks* cb, CodePtr (*LookupBlock)(void* lookup_block_arg), void* arg, const A64::UserConfig& conf) {
    return RunCodeCallbacks{
        std::make_unique<ArgCallback>(LookupBlock, reinterpret_cast<u64>(arg)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::AddTicks>(cb)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::GetTicksRemaining>(cb)),
        conf.enable_cycle_counting,
        [conf](BlockOfCode& code) { EmitPinned(code, conf.pinned_regs, true); },
        conf.shared_translations,
        [conf](BlockOfCode& code, bool store) { EmitPinned(code, conf.pinned_regs, store, A64::PinnedRegisters::kCalleeSaved); },
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A64::UserConfig& conf) {
    return [conf](BlockOfCode& code) {
        if (conf.page_table) {
            code.mov(code.r14, mcl::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.mov(code.r13, *conf.fastmem_pointer);
        }
        EmitPinned(code, conf.pinned_regs, false);
    };
}

static Optimization::PolyfillOptions GenPolyfillOptions(const BlockOfCode& code) {
    return Optimization::PolyfillOptions{
        .sha256 = !code.HasHostFeature(HostFeature::SHA),
        .vector_multiply_widen = true,
    };
}

// x86Sim: the translation side of a Jit (code, block map, emitter, fast dispatch table). A plain Jit owns one; with
// UserConfig::shared_translations several Jits (threads) share one. The dispatcher's block lookup finds the running
// Jit through a thread_local (t_running), so the emitted code does not depend on which Jit runs it.
struct Jit::SharedCode final {
    explicit SharedCode(UserConfig conf_)
            : conf(conf_)
            , block_of_code(GenRunCodeCallbacks(conf.callbacks, &LookupBlockThunk, nullptr, conf), JitStateInfo{A64JitState{}, static_cast<size_t>(A64JitState::kR15Bias)}, conf.code_cache_size, GenRCP(conf))
            , emitter(block_of_code, conf, nullptr)
            , polyfill_options(GenPolyfillOptions(block_of_code)) {
        emitter.shared_invalidate_gen = &invalidate_gen;
    }

    static CodePtr LookupBlockThunk(void*);

    const UserConfig conf;
    BlockOfCode block_of_code;
    A64EmitX64 emitter;
    Optimization::PolyfillOptions polyfill_options;
    std::recursive_mutex& mutex() { return emitter.shared_mutex; }
    // x86Sim: how often each block that is not translated ran in the interpreter, for all threads: 32 KB a process. (It was a hash
    // table of each thread's, which kept every block that ran once.) Sets of four: a new block takes the place of the one that ran
    // least, so a warm one keeps its count however many cold ones pass. At each eighth such change the counts of the set are halved:
    // blocks that ran twice and never again would hold their places for good, and the blocks of a loop that share the one place left
    // would push each other out and be interpreted for ever. An entry is 24 bits of the location's hash and the count.
    // No lock: a count lost to another thread, or two blocks with one entry, only move a translation. The idea of one small table
    // is from github.com/YahiaAngelo/vphone-launcher.
    static constexpr u32 kInterpRuns = 0xFF;
    static constexpr size_t kInterpSets = 2048;
    std::array<u32, kInterpSets * 4> interp_counts{};
    u32 interp_changes = 0;
    u32& InterpCount(u64 location) {
        const u64 hash = location * 0x9E3779B97F4A7C15;
        const u32 tag = static_cast<u32>(hash >> 32) & ~kInterpRuns;
        u32* const set = &interp_counts[(hash >> 21 & (kInterpSets - 1)) * 4];
        u32* least = set;
        for (u32* entry = set; entry != set + 4; entry++) {
            const u32 e = __atomic_load_n(entry, __ATOMIC_RELAXED);
            if (e != 0 && (e & ~kInterpRuns) == tag) {
                return *entry;
            }
            if ((e & kInterpRuns) < (__atomic_load_n(least, __ATOMIC_RELAXED) & kInterpRuns)) {
                least = entry;
            }
        }
        if (__atomic_add_fetch(&interp_changes, 1, __ATOMIC_RELAXED) % 8 == 0) {
            for (u32* entry = set; entry != set + 4; entry++) {
                if (const u32 e = __atomic_load_n(entry, __ATOMIC_RELAXED); (e & kInterpRuns) != 0) {
                    __atomic_store_n(entry, (e & ~kInterpRuns) | (e & kInterpRuns) >> 1, __ATOMIC_RELAXED);
                }
            }
        }
        __atomic_store_n(least, tag, __ATOMIC_RELAXED);
        return *least;
    }
    Jit::SharedStats stats;  // under mutex()
    // Bumped under mutex() on every shared Invalidate/Clear so a thread that translated IR
    // without the lock can detect a concurrent invalidation and discard that IR.
    u64 invalidate_gen = 0;
    // The last invalidated ranges (under the mutex): code translated while it was rewritten is not registered. invalidate_gen
    // can't tell, it only counts invalidations that found a block.
    u64 invalidations = 0;
    std::array<std::pair<u64, u64>, 64> invalidated{};  // first and last byte
    bool InvalidatedSince(u64 since, u64 first, u64 last) const {
        if (invalidations - since > invalidated.size()) {
            return true;
        }
        for (u64 i = since; i < invalidations; i++) {
            const auto& [lo, hi] = invalidated[i % invalidated.size()];
            if (lo <= last && first <= hi) {
                return true;
            }
        }
        return false;
    }
    // x86Sim: tiered translation (UserConfig::interpret_threshold): the stub GetBlock hands out for a cold block
    std::atomic<CodePtr> interp_stub{nullptr};

    // x86Sim: background translation (UserConfig::start_background_translation): what the guest's threads ask for
    struct Background {
        // Of all below; taken after the shared mutex, if both. Recursive: the thread that forks holds both across the fork, and
        // guest code runs on it until the lock is let go.
        std::recursive_mutex mutex;
        struct Request {
            u64 location, code;  // code: CodeHash when it was asked for
        };
        std::vector<Request> wanted;
        size_t refused = 0;  // before the thread was started
        bool running = false, translating = false, stopped = false;
        std::atomic<u32> asleep{0};  // (a futex, not a condition variable: that has a lock of its own, which a fork may copy held)
        void Sleep() {
            const timespec t{5, 0};
            syscall(SYS_futex, &asleep, FUTEX_WAIT_PRIVATE, 1, &t, nullptr, 0);
        }
        void Wake() {
            syscall(SYS_futex, &asleep, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
        }
    } background;
    static constexpr size_t kMaxWanted = 4096;

    // The code from pc to the next branch. A thread asks for the translation of what it has just run. By the time it is made,
    // other code or none may be there: a library was unloaded, memory freed and used for something else. Nobody says so (no
    // instruction cache is invalidated when memory is unmapped), and a block made from that would wait for the next code to come
    // to this address. So a block is only kept if its code is what the thread ran.
    std::optional<u64> CodeHash(u64 pc) const {
        u64 h = 0xCBF2'9CE4'8422'2325;
        for (int i = 0; i < 256; i++, pc += 4) {
            const auto word = conf.callbacks->MemoryReadCode(pc);
            if (!word) {
                return std::nullopt;
            }
            h = (h ^ *word) * 0x0000'0100'0000'01B3;
            if ((*word & 0x1C00'0000) == 0x1400'0000) {
                break;  // branches, exceptions, system
            }
        }
        return h;
    }

    // Whether loc will be translated in the background.
    bool RequestTranslation(IR::LocationDescriptor loc) {
        const auto code = CodeHash(A64::LocationDescriptor{loc}.PC());
        if (!code) {
            return false;
        }
        bool wake = false;
        {
            std::unique_lock lock{background.mutex};
            if (background.stopped || background.wanted.size() >= kMaxWanted) {
                return false;
            }
            if (!background.running) {
                if (background.refused < conf.background_translation_after) {
                    background.refused++;
                    return false;
                }
                background.running = true;
                background.asleep = 0;
                lock.unlock();
                const bool started = conf.start_background_translation();
                lock.lock();
                if (!started) {
                    background.stopped = true;
                    return false;
                }
            }
            background.wanted.push_back({loc.Value(), *code});
            wake = background.asleep.exchange(0) != 0;
        }
        if (wake) {
            background.Wake();
        }
        return true;
    }
};

std::string Jit::BlockCountHistogram() {
    return A64EmitX64::BlockCountHistogram();
}

Jit::SharedStats Jit::GetSharedStats(const SharedCode& shared) {
    SharedStats s = shared.stats;
    s.fastmem_faults = shared.emitter.FastmemFaults();
    s.checked_retranslations = shared.emitter.CheckedRetranslations();
    return s;
}

void Jit::WithSharedLock(SharedCode& shared, void (*fn)(void*), void* arg) {
    std::unique_lock lock{shared.mutex()};
    fn(arg);
}

std::vector<std::uint64_t> Jit::GetDynamicDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi) {
    return shared.emitter.DynamicDescriptors(lo, hi);
}

std::vector<std::uint64_t> Jit::GetUsedImageDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi) {
    return shared.emitter.UsedImageDescriptors(lo, hi);
}

void Jit::SetCodeCacheAddress(std::uint64_t address) {
    Backend::X64::SetNextCodeCacheAddress(address);
}

namespace {
void (*g_notice_hook)(const char*) = nullptr;
}  // namespace

void Jit::SetNoticeHook(void (*hook)(const char* line)) {
    g_notice_hook = hook;
}

void Jit::SetCodeCacheOverflow(std::uint64_t end, std::size_t bytes) {
    Backend::X64::SetNextOverflowRegion(end, bytes);
}

std::uint64_t Jit::OverflowUsed(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.block_of_code.OverflowUsed();
}

std::uint64_t Jit::OverflowSize(SharedCode& shared) {
    return shared.block_of_code.OverflowSize();
}

void Jit::SetHostCallStubs(void* base, std::size_t bytes) {
    Backend::X64::SetHostCallStubs(base, bytes);
}

void Jit::SetFastDispatchEntries(std::size_t n) {
    Backend::X64::SetFastDispatchEntries(n);
}

void Jit::SetTaggedCode(std::uint64_t lo, std::uint64_t hi) {
    Backend::X64::SetTaggedCode(lo, hi);
}

void Jit::LockShared(SharedCode& shared) {
    shared.mutex().lock();
    shared.background.mutex.lock();
}

void Jit::UnlockShared(SharedCode& shared) {
    shared.background.mutex.unlock();
    shared.mutex().unlock();
}

void Jit::ForgetBackgroundTranslation(SharedCode& shared) {
    new (&shared.background) SharedCode::Background;  // (its threads, mutexes and memory are the parent's)
}

void Jit::StopBackgroundTranslation(SharedCode& shared) {
    auto& b = shared.background;
    std::unique_lock lock{b.mutex};
    b.stopped = true;
    b.wanted.clear();
    if (b.asleep.exchange(0) != 0) {
        b.Wake();
    }
    while (b.translating) {
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        lock.lock();
    }
}

void Jit::ResetSharedLockInChild(SharedCode& shared) {
    new (&shared.mutex()) std::recursive_mutex();
    ForgetBackgroundTranslation(shared);
}

std::string Jit::GetMemoryReport(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.emitter.MemoryReport();
}

std::size_t Jit::DropLiveTranslations(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    std::vector<CodePtr> pinned;
    if (CodePtr s = shared.interp_stub.load(std::memory_order_acquire)) {
        pinned.push_back(s);
    }
    const std::size_t bytes = shared.emitter.DropLiveTranslations(pinned);
    ++shared.invalidate_gen;  // every thread's return predictions go (they may point into the dropped code)
    return bytes;
}

std::size_t Jit::MakeImageFallbacks(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.emitter.MakeImageFallbacks();
}

void Jit::DropFastDispatch(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    shared.emitter.ClearFastDispatchTable();
}

void Jit::DropScratch() {
    Common::Pool::DropKept();
}

void Jit::DropInterpretedCounts(SharedCode& shared) {
    const auto begin = (reinterpret_cast<uintptr_t>(shared.interp_counts.data()) + 4095) & ~uintptr_t{4095};
    const auto end = reinterpret_cast<uintptr_t>(shared.interp_counts.data() + shared.interp_counts.size()) & ~uintptr_t{4095};
    madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED);
}

std::shared_ptr<Jit::SharedCode> Jit::MakeSharedCode(UserConfig conf) {
    ASSERT(conf.shared_translations);
    return std::make_shared<SharedCode>(conf);
}

std::size_t Jit::SavePersistentCache(SharedCode& shared, const std::string& path,
                                     const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                     std::uint64_t cache_lo, std::uint64_t cache_hi) {
    return shared.emitter.SavePersistentCache(path, cache_uuid, build_id, cache_lo, cache_hi);  // locks itself
}

std::uint64_t Jit::HostFeatures() {
    return static_cast<std::uint64_t>(GetHostFeatures());
}

std::size_t Jit::LoadPersistentCache(SharedCode& shared, const std::string& path,
                                     const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                     std::uint64_t cache_lo, std::uint64_t cache_hi, bool shared_image) {
    std::unique_lock lock{shared.mutex()};
    const size_t n = shared.emitter.LoadPersistentCache(path, cache_uuid, build_id, cache_lo, cache_hi, shared_image);
    if (n) {
        shared.stats.blocks += n;
    }
    return n;
}

struct Jit::Impl final {
public:
    Impl(Jit*, UserConfig thread_conf, std::shared_ptr<SharedCode> shared_)
            : shared(shared_ ? std::move(shared_) : std::make_shared<SharedCode>(thread_conf))
            , conf(shared->conf)
            , block_of_code(shared->block_of_code)
            , emitter(shared->emitter)
            , polyfill_options(shared->polyfill_options) {
        ASSERT(conf.page_table_address_space_bits >= 12 && conf.page_table_address_space_bits <= 64);
        jit_state.tpidr_el0_ptr = thread_conf.tpidr_el0;
        jit_state.tpidrro_el0_ptr = thread_conf.tpidrro_el0;
        jit_state.nan_traps = conf.nan_traps;
        jit_state.SetFpcr(0);
        if (conf.global_monitor) {
            jit_state.excl_address_ptr = GetExclusiveMonitorAddressPointer(conf.global_monitor, thread_conf.processor_id);
            jit_state.excl_value_ptr = GetExclusiveMonitorValuePointer(conf.global_monitor, thread_conf.processor_id);
            jit_state.excl_lock_ptr =
                reinterpret_cast<void*>(const_cast<int*>(GetExclusiveMonitorLockPointer(conf.global_monitor)));
            jit_state.excl_addresses_base = GetExclusiveMonitorAddressPointer(conf.global_monitor, 0);
            if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::Unsafe_IgnoreGlobalMonitor)) {
                jit_state.excl_address_ptr = &jit_state.own_excl_address;
                jit_state.excl_value_ptr = jit_state.own_excl_value;
                alignas(64) static std::array<u32, A64JitState::kExclVersions> versions{};
                jit_state.excl_versions = jit_state.own_excl_version_ptr = versions.data();
            }
        }
        emitter.AddThread(jit_state);
        ResetPinnedRoutines();
    }

    void ResetPinnedRoutines() {
        jit_state.store_pinned = emitter.pinned_routines[0];
        jit_state.load_pinned = emitter.pinned_routines[1];
    }

    ~Impl() {
        emitter.RemoveThread(jit_state);
    }

    // x86Sim: pretranslation (the AOT builders) always translates: with the cold-code interpreter
    // (interpret_threshold) every block a builder asks for is new, so GetBlock handed out the interpreter stub and
    // every chunk came out empty (RAM 14: images of libsystem alone, every process translating its own code).
    // The blocks of a loop with a register map of its own come with the block that goes into it (GetBlock). Asked for alone, one was
    // translated without that map, and what goes into the loop then found it there: lists of an image's blocks have them, and first.
    static bool ComesWithItsLoop(u64 location_descriptor) {
        return A64::LocationDescriptor{IR::LocationDescriptor{location_descriptor}}.LoopHead().has_value();
    }
    void Pretranslate(u64 location_descriptor) {
        if (ComesWithItsLoop(location_descriptor)) {
            return;
        }
        pretranslating = true;
        GetBlock(IR::LocationDescriptor{location_descriptor});
        pretranslating = false;
    }
    bool PretranslateCollect(u64 location_descriptor, std::vector<u64>& successors) {
        if (ComesWithItsLoop(location_descriptor)) {
            return false;
        }
        const u64 before = shared ? shared->stats.blocks : 0;
        emitter.aot_successors = &successors;
        pretranslating = true;
        GetBlock(IR::LocationDescriptor{location_descriptor});
        pretranslating = false;
        emitter.aot_successors = nullptr;
        return !shared || shared->stats.blocks != before;
    }

    // x86Sim: background translation (Jit::TranslateInBackground). The newest request first: what the guest runs right now.
    bool in_background = false;
    bool unreadable = false;
    u64 wanted_code = 0;
    bool IsWantedCode(IR::LocationDescriptor loc) {
        conf.callbacks->BackgroundCodeReadsBegin();
        return shared->CodeHash(A64::LocationDescriptor{loc}.PC()) == wanted_code;
    }
    void TranslateInBackground() {
        auto& b = shared->background;
        in_background = pretranslating = true;
        std::unique_lock lock{b.mutex};
        while (!b.stopped) {
            // A guest that starts something asks every few microseconds: a short nap saves it most of the wake-ups. Longer ones follow, as
            // each wakes this thread for nothing if the guest is done.
            for (auto nap = std::chrono::microseconds(100); nap < std::chrono::milliseconds(2) && b.wanted.empty() && !b.stopped; nap *= 2) {
                lock.unlock();
                std::this_thread::sleep_for(nap);
                lock.lock();
            }
            if (b.wanted.empty() && !b.stopped) {
                b.asleep = 1;
                lock.unlock();
                b.Sleep();
                lock.lock();
                if (b.asleep.exchange(0) != 0 && b.wanted.empty()) {
                    break;  // (nobody woke it: five seconds, or a signal; the next request starts it again)
                }
                continue;
            }
            while (!b.wanted.empty()) {
                const IR::LocationDescriptor loc{b.wanted.back().location};
                wanted_code = b.wanted.back().code;
                b.wanted.pop_back();
                b.translating = true;
                lock.unlock();
                timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                if (!emitter.LookupEntrypoint(loc) && GetBlock(loc)) {
                    clock_gettime(CLOCK_MONOTONIC, &t1);
                    __atomic_fetch_add(&shared->stats.background_blocks, 1, __ATOMIC_RELAXED);
                    __atomic_fetch_add(&shared->stats.background_ns, Ns(t1) - Ns(t0), __ATOMIC_RELAXED);
                }
                lock.lock();
                b.translating = false;
            }
        }
        b.running = false;
    }

    HaltReason Run() {
        // x86sim: Run may be re-entered from a callback (a native function calling back into guest code on the same
        // thread). The caller saves and restores the guest state around the nested run. Code may only be freed at the
        // outermost level: the outer run is still inside a block. A nested run passes cache invalidation requests on.
        const bool nested = run_depth > 0;
        if (!nested) {
            PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));
        }

        is_executing = true;
        ++run_depth;
        Impl* const outer_running = t_running;
        t_running = this;
        sigjmp_buf* const outer_interp = interp_leave;  // a nested run (a guest signal handler) is not the interpreter
        interp_leave = nullptr;
        SCOPE_EXIT {
            t_running = outer_running;
            interp_leave = outer_interp;
            if (--this->run_depth == 0) {
                this->is_executing = false;
            }
        };

        // TODO: Check code alignment

        const CodePtr current_code_ptr = [this] {
            // RSB optimization
            if (!conf.shared_translations) {
                const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A64JitState::RSBPtrMask;
                if (jit_state.GetUniqueHash() == jit_state.rsb_location_descriptors[new_rsb_ptr]) {
                    jit_state.rsb_ptr = new_rsb_ptr;
                    return reinterpret_cast<CodePtr>(jit_state.rsb_codeptrs[new_rsb_ptr]);
                }
            }

            return GetCurrentBlock();
        }();

        // x86Sim shared translations: a nested run (a guest signal handler) may start in the middle of a block of the outer one
        A64JitState::Spill outer_spill;
        const bool keep_spill = nested && conf.shared_translations;
        if (keep_spill) {
            outer_spill = jit_state.spill;
        }
        ResetPinnedRoutines();  // (a guest signal handler may have left the ones of a loop there)
        const HaltReason hr = block_of_code.RunCode(&jit_state, current_code_ptr);
        if (keep_spill) {
            jit_state.spill = outer_spill;
        }

        if (!nested) {
            PerformRequestedCacheInvalidation(hr);
        } else if (Has(hr, HaltReason::CacheInvalidation)) {
            Atomic::Or(&jit_state.halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
        }

        return hr;
    }

    HaltReason Step() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));

        is_executing = true;
        Impl* const outer_running = t_running;
        t_running = this;
        SCOPE_EXIT {
            t_running = outer_running;
            this->is_executing = false;
        };

        const HaltReason hr = block_of_code.StepCode(&jit_state, GetCurrentSingleStep());

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void ClearCache() {
        if (conf.shared_translations) {
            // Must use emitter.ClearCache() (O(map size) clear of descriptors/FD/block_ranges), not a
            // full-range InvalidateCacheRanges. Invalidate leaves block_ranges populated (dynarmic TODO)
            // and walks every block under the shared mutex — after minutes of SpringBoard that stalls
            // every thread for seconds and surfaces as BKS/XPC assert failures.
            std::unique_lock lock{shared->mutex()};
            ++shared->invalidate_gen;
            emitter.UnlinkAll();
            emitter.ClearCache();
            return;
        }
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(u64 start_address, size_t length) {
        const auto end_address = static_cast<u64>(start_address + length - 1);
        const auto range = boost::icl::discrete_interval<u64>::closed(start_address, end_address);
        if (conf.shared_translations) {
            std::unique_lock lock{shared->mutex()};
            // x86sim: bump the generation (every thread drops its whole RSB on its next return) only when a block was
            // actually unlinked. JavaScriptCore calls sys_icache_invalidate for every code write and patch (thousands
            // per page load), mostly on freshly written code that was never translated: no RSB entry can point there.
            // Bumped after the unlink, still under the lock, so a thread seeing the new gen also sees the unlinked blocks.
            shared->invalidated[shared->invalidations++ % shared->invalidated.size()] = {start_address, end_address};
            if (emitter.InvalidateCacheRanges(boost::icl::interval_set<u64>{range})) {
                ++shared->invalidate_gen;
            }
            return;
        }
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(range);
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        ASSERT(!is_executing);
        A64JitState fresh{};
        fresh.tpidr_el0_ptr = jit_state.tpidr_el0_ptr;
        fresh.tpidrro_el0_ptr = jit_state.tpidrro_el0_ptr;
        fresh.excl_address_ptr = jit_state.excl_address_ptr;
        fresh.excl_value_ptr = jit_state.excl_value_ptr;
        fresh.excl_lock_ptr = jit_state.excl_lock_ptr;
        fresh.excl_addresses_base = jit_state.excl_addresses_base;
        fresh.excl_versions = fresh.own_excl_version_ptr = jit_state.excl_versions;
        fresh.nan_traps = jit_state.nan_traps;
        fresh.SetFpcr(0);
        jit_state = fresh;  // own_excl_* live in jit_state itself, so excl_*_ptr stay valid
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
        // x86Sim shared translations: calls check only their room on the stack; without any they look at halt_reason
        // (terminal_handler_call_check). After it: whoever sets the limit reads halt_reason next.
        __atomic_store_n(&jit_state.call_stack_limit, ~u64(0), __ATOMIC_SEQ_CST);
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    u64 GetSP() const {
        return jit_state.sp;
    }

    void SetSP(u64 value) {
        jit_state.sp = value;
    }

    u64 GetPC() const {
        return jit_state.pc;
    }

    void SetPC(u64 value) {
        jit_state.pc = value;
    }

    std::optional<u64> GuestBlockAtHostAddress(u64 rip) {
        std::unique_lock lock{emitter.shared_mutex, std::defer_lock};
        if (conf.shared_translations) {
            lock.lock();
        }
        const std::optional<u64> loc = emitter.BlockContaining(rip);
        if (!loc) {
            return std::nullopt;
        }
        return A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC();
    }

    void LoadPinnedFromHost(u64 rip, const std::array<u64, 16>& host, const void* xmm) {
        {
            std::unique_lock lock{emitter.shared_mutex, std::defer_lock};
            if (conf.shared_translations) {
                lock.lock();
            }
            if (emitter.LoadLoopRegisters(jit_state, rip, host, xmm)) {
                return;
            }
        }
        conf.pinned_regs.ForEach([&](int guest, int h) {
            if (guest == 32) {
                jit_state.cpsr_nzcv = static_cast<u32>(host[h]);
            } else {
                (guest == 31 ? jit_state.sp : jit_state.reg[guest]) = host[h];
            }
        });
    }

    void StorePinnedToHost(std::array<u64, 16>& host) const {
        conf.pinned_regs.ForEach([&](int guest, int h) {
            host[h] = guest == 32 ? jit_state.cpsr_nzcv : guest == 31 ? jit_state.sp : jit_state.reg[guest];
        });
    }

    const void* ForceReturnAddress() const {
        return block_of_code.GetForceReturnFromRunCodeAddress();
    }

    Jit::StatePointers GetStatePointers() {
        return {jit_state.reg.data(), &jit_state.sp, &jit_state.pc, jit_state.vec.data()};
    }

    u64 GetRegister(size_t index) const {
        if (index == 31)
            return GetSP();
        return jit_state.reg.at(index);
    }

    void SetRegister(size_t index, u64 value) {
        if (index == 31)
            return SetSP(value);
        jit_state.reg.at(index) = value;
    }

    std::array<u64, 31> GetRegisters() const {
        return jit_state.reg;
    }

    void SetRegisters(const std::array<u64, 31>& value) {
        jit_state.reg = value;
    }

    Vector GetVector(size_t index) const {
        return {jit_state.vec.at(index * 2), jit_state.vec.at(index * 2 + 1)};
    }

    void SetVector(size_t index, Vector value) {
        jit_state.vec.at(index * 2) = value[0];
        jit_state.vec.at(index * 2 + 1) = value[1];
    }

    std::array<Vector, 32> GetVectors() const {
        std::array<Vector, 32> ret;
        static_assert(sizeof(ret) == sizeof(jit_state.vec));
        std::memcpy(ret.data(), jit_state.vec.data(), sizeof(jit_state.vec));
        return ret;
    }

    void SetVectors(const std::array<Vector, 32>& value) {
        static_assert(sizeof(value) == sizeof(jit_state.vec));
        std::memcpy(jit_state.vec.data(), value.data(), sizeof(jit_state.vec));
    }

    u32 GetFpcr() const {
        return jit_state.GetFpcr();
    }

    void SetFpcr(u32 value) {
        jit_state.SetFpcr(value);
    }

    u32 GetFpsr() const {
        return jit_state.GetFpsr();
    }

    void SetFpsr(u32 value) {
        jit_state.SetFpsr(value);
    }

    u32 GetPstate() const {
        return jit_state.GetPstate();
    }

    void SetPstate(u32 value) {
        jit_state.SetPstate(value);
    }

    void DropThreadDispatch() {
        jit_state.DropDispatch();
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    void DumpDisassembly() const {
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        Common::DumpDisassembledX64(block_of_code.GetCodeBegin(), size);
    }

    std::vector<std::string> Disassemble() const {
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        return Common::DisassembleX64(block_of_code.GetCodeBegin(), size);
    }

    // Perf 1: initial-exec (no __tls_get_addr per LookupBlockThunk; 8 bytes of glibc's static TLS surplus)
    static thread_local Impl* t_running __attribute__((tls_model("initial-exec")));

    // x86Sim: tiered translation (shared translations only), by SharedCode::InterpCount.
    // Whether the block at loc runs there this time: not single-stepped, not the inline objc_msgSend, fewer than
    // interpret_threshold runs. At the threshold it is promoted: GetBlock (translating) drops its count.
    bool pretranslating = false;
    bool WantInterpret(IR::LocationDescriptor loc, bool translating) {
        const A64::LocationDescriptor l{loc};
        if (pretranslating || l.SingleStepping() || l.PC() == conf.inline_objc_msgsend || emitter.InStaticImage(loc)) {
            return false;  // (an AOT image block not registered yet: GetBlock's locked path registers it)
        }
        u32& count = shared->InterpCount(loc.Value());
        const u32 seen = __atomic_load_n(&count, __ATOMIC_RELAXED);
        const auto set_runs = [&](u32 runs) { __atomic_store_n(&count, (seen & ~SharedCode::kInterpRuns) | runs, __ATOMIC_RELAXED); };
        const size_t runs = seen & SharedCode::kInterpRuns;
        if (runs >= conf.interpret_threshold) {
            // x86Sim: background translation: it goes on here until the other thread has it
            if (!conf.start_background_translation || runs == kTranslateNow || runs + 1 == kTranslateNow || runs >= conf.interpret_threshold + conf.background_translation_patience ||
                (runs == conf.interpret_threshold && !shared->RequestTranslation(loc))) {
                set_runs(translating ? 0 : kTranslateNow);
                return false;
            }
        }
        set_runs(static_cast<u32>(runs) + 1);
        return true;
    }
    static constexpr u32 kTranslateNow = SharedCode::kInterpRuns;
    CodePtr InterpStub() {
        CodePtr stub = shared->interp_stub.load(std::memory_order_acquire);
        if (!stub) {
            std::unique_lock lock{shared->mutex()};
            stub = shared->interp_stub.load(std::memory_order_relaxed);
            if (!stub) {
                stub = emitter.EmitInterpStub(reinterpret_cast<const void*>(&InterpThunk));
                shared->interp_stub.store(stub, std::memory_order_release);
            }
        }
        return stub;
    }

    // x86Sim: the stub's call (pinned registers and NZCV in the JIT state): interprets from the current PC, block after
    // block while the next one is cold too, then returns to the dispatcher (which jumps to the next block, translated
    // or the stub again). An instruction the interpreter does not run is translated from where it is (its count is
    // set to the threshold: the next GetBlock translates).
    static void InterpThunk() {
        t_running->InterpretHere();
    }
    // A guest access that faults in the interpreter (in a memory callback) is a guest fault at jit_state.pc (the
    // interpreter commits instruction by instruction): libarm64jit's SIGSEGV handler runs the guest's handler there
    // (InInterpreter) and, when it changed the context (now in jit_state), leaves the interpreter (LeaveInterpreter):
    // back here, and to the dispatcher, which goes on from the handler's state.
    void InterpretHere() {
        volatile u64 blocks_run = 0, insns_run = 0;
        sigjmp_buf leave;
        if (sigsetjmp(leave, 0)) {
            interp_leave = nullptr;
            __atomic_fetch_add(&shared->stats.interp_blocks, blocks_run + 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&shared->stats.interp_insns, insns_run, __ATOMIC_RELAXED);
            return;
        }
        for (size_t blocks = 0; blocks < 64; blocks++) {
            size_t n = 0;
            interp_leave = &leave;
            const InterpStop r = InterpretBlock(jit_state, conf.callbacks, 256, n);
            interp_leave = nullptr;
            blocks_run = blocks_run + 1;
            insns_run = insns_run + n;
            const IR::LocationDescriptor next = GetCurrentLocation();
            if (r == InterpStop::Unsupported) {
                if (!emitter.LookupEntrypoint(next)) {  // (GetBlock drops the count as it translates; no one would drop this one)
                    __atomic_fetch_or(&shared->InterpCount(next.Value()), kTranslateNow, __ATOMIC_RELAXED);
                }
                __atomic_fetch_add(&shared->stats.interp_unsupported, 1, __ATOMIC_RELAXED);
                break;
            }
            if (jit_state.halt_reason != 0 || emitter.LookupEntrypoint(next) || !WantInterpret(next, false)) {
                break;
            }
        }
        __atomic_fetch_add(&shared->stats.interp_blocks, blocks_run, __ATOMIC_RELAXED);
        __atomic_fetch_add(&shared->stats.interp_insns, insns_run, __ATOMIC_RELAXED);
    }
    sigjmp_buf* interp_leave = nullptr;  // x86Sim: set while InterpretBlock runs on this Jit's innermost Run
    bool InInterpreter() const {
        return interp_leave != nullptr;
    }
    [[noreturn]] void LeaveInterpreter() {
        siglongjmp(*interp_leave, 1);
    }
    CodePtr GetCurrentBlock(bool from_dispatcher = false) {
        return GetBlock(GetCurrentLocation(), from_dispatcher);
    }

private:

    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    CodePtr GetCurrentSingleStep() {
        return GetBlock(A64::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true));
    }

    // from_dispatcher: translated code asks, which has just missed in the dispatch tables. The answer goes (back) into them then:
    // l0 kept it out of them for good when another block had taken its place there, or when the mutex was held at its first use.
    CodePtr GetBlock(IR::LocationDescriptor current_location, bool from_dispatcher = false) {
        // Shared mode: hold the mutex only for map lookup and Emit. IR Translate/opts run unlocked so
        // other threads can still LookupBlock/Emit. A concurrent Invalidate bumps invalidate_gen; if it
        // changed while we translated, discard the IR and retry (the map may already have a fresh block).
        std::unique_lock lock{shared->mutex(), std::defer_lock};
        // x86Sim Speed 8: FastDispatch first (re-entry from the run loop after native calls: ~15% of Preferences went
        // to the lf_map path), then the lock-free map, then the locked path. Entries are only ever written with the
        // shared mutex held, which every invalidation also holds: a thread that invalidated code it just wrote can
        // never find the old block here afterwards (Speed 7's lock-free fill could put one back: iconservicesagent and
        // Preferences crashes). After a lock-free hit the entry is filled only if the mutex is free (try_lock), from
        // a lookup under it.
        const bool fd = conf.shared_translations && fd_fill;
        const bool count = PerfCounters() && shared;
        if (count) {
            Count(shared->stats.getblock);
        }
        // Perf 1: per-thread L0 first (see L0Entry)
        L0Entry* l0e = nullptr;
        if (fd && l0_on && !fd_verify) {
            const u64 gen = shared->invalidate_gen;
            if (gen != l0_gen) {
                l0.fill(L0Entry{~0ull, nullptr});
                l0_gen = gen;
            }
            l0e = &L0Slot(current_location.Value());
            if (l0e->desc == current_location.Value() && !from_dispatcher) {
                if (count) {
                    Count(shared->stats.l0_hits);
                }
                return l0e->ep;
            }
        }
        if (fd) {
            if (const CodePtr ep = emitter.FastDispatchProbe(current_location.Value())) {
                if (!fd_verify) {
                    if (count) {
                        Count(shared->stats.probe_hits);
                    }
                    if (l0e) {
                        *l0e = L0Entry{current_location.Value(), ep};
                    }
                    return ep;
                }
                // X86SIM_A64_GETBLOCK_FD_VERIFY=1 (debug): check every probe hit against the map under the mutex.
                lock.lock();
                const auto block = emitter.GetBasicBlock(current_location);
                const CodePtr want = block ? block->entrypoint : nullptr;
                if (want != ep) {
                    std::fprintf(stderr, "a64 getblock-fd: MISMATCH desc %#llx probe %p (owner %#llx) map %p (owner %#llx) gen %llu\n",
                                 (unsigned long long)current_location.Value(), (const void*)ep, (unsigned long long)emitter.OwnerOf(ep),
                                 (const void*)want, (unsigned long long)(want ? emitter.OwnerOf(want) : 0),
                                 (unsigned long long)shared->invalidate_gen);
                    const u32 end = fill_ring_pos.load();
                    int shown = 0;
                    for (u32 k = 0; k < kFillRing && shown < 4; k++) {
                        const FillRec& f = fill_ring[(end - 1 - k) % kFillRing];
                        if (f.desc == current_location.Value() || f.code == ep) {
                            std::fprintf(stderr, "a64 getblock-fd:   fill#%u desc %#llx code %p path %u gen %u tid %d\n", end - 1 - k,
                                         (unsigned long long)f.desc, f.code, f.path, f.gen, f.tid);
                            shown++;
                        }
                    }
                }
                if (want) {
                    return want;
                }
                lock.unlock();
            }
        }
        if (conf.shared_translations) {
            if (const CodePtr ep = emitter.LookupEntrypoint(current_location)) {
                if (fd && lock.try_lock()) {
                    if (const CodePtr now = emitter.LookupEntrypoint(current_location)) {
                        emitter.FastDispatchFill(current_location.Value(), now);
                        RecordFill(current_location.Value(), now, 1);
                    }
                }
                if (count) {
                    Count(shared->stats.lf_hits);
                }
                if (l0e) {
                    *l0e = L0Entry{current_location.Value(), ep};
                }
                return ep;
            }
            // x86Sim: tiered translation: not translated (the lock-free map just missed): a cold block runs in the
            // interpreter (InterpThunk, through the stub). No lock: the counts are this thread's.
            if (conf.interpret_threshold && WantInterpret(current_location, true)) {
                return InterpStub();
            }
        }
        for (;;) {
            if (conf.shared_translations) {
                lock.lock();
            }
            shared->stats.lookups++;
            if (auto block = emitter.GetBasicBlock(current_location)) {
                if (fd) {
                    emitter.FastDispatchFill(current_location.Value(), block->entrypoint);
                    RecordFill(current_location.Value(), block->entrypoint, 2);
                }
                if (l0e) {
                    *l0e = L0Entry{current_location.Value(), block->entrypoint};
                }
                return block->entrypoint;
            }
            const u64 gen_at_miss = conf.shared_translations ? shared->invalidate_gen : 0;
            const u64 invalidations_at_miss = shared->invalidations;
            if (conf.shared_translations) {
                lock.unlock();
            }

            timespec t0, c0{};
            clock_gettime(CLOCK_MONOTONIC, &t0);
            if (count) {
                clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
            }

            // JIT Compile (unlocked when shared): MemoryReadCode must not need the shared mutex.
            if (in_background) {
                unreadable = false;
                if (!IsWantedCode(current_location)) {
                    return nullptr;
                }
            }
            const auto get_code = [this](u64 vaddr) {
                const auto word = conf.callbacks->MemoryReadCode(vaddr);
                unreadable |= !word;
                return word;
            };
            // x86Sim: hand-written objc_msgSend probe (no IR translate / no CallSVC).
            if (conf.inline_objc_msgsend != 0) {
                const A64::LocationDescriptor want{current_location};
                if (want.PC() == conf.inline_objc_msgsend && !want.SingleStepping()) {
                    if (conf.shared_translations) {
                        lock.lock();
                        if (auto block = emitter.GetBasicBlock(current_location))
                            return block->entrypoint;
                        if (shared->invalidate_gen != gen_at_miss) {
                            lock.unlock();
                            continue;
                        }
                    }
                    const auto descriptor = emitter.EmitInlineObjCMsgSend(current_location);
                    if (conf.shared_translations) {
                        shared->stats.blocks++;
                        shared->stats.guest_instructions += 8;
                        shared->stats.code_bytes += descriptor.size;
                    }
                    return descriptor.entrypoint;
                }
            }
            A64::TranslationOptions topts;
            topts.define_unpredictable_behaviour = conf.define_unpredictable_behaviour;
            topts.wall_clock_cntpct = conf.wall_clock_cntpct;
            topts.hook_hint_instructions = conf.hook_hint_instructions;
            topts.ptrauth_address_keys_disabled = conf.ptrauth_address_keys_disabled;
            topts.ptrauth_address_layout = conf.ptrauth_address_layout;
            topts.ptrauth_generic_key_present = conf.ptrauth_generic_key.has_value();
            topts.memory_read_code = get_code;
            topts.fuse_svc_ret = conf.fuse_svc_ret;
            topts.max_side_exits = conf.enable_cycle_counting ? 0 : conf.max_side_exits;
            topts.side_exit_stop_pc = conf.inline_objc_msgsend;
            topts.sha1_instructions = block_of_code.HasHostFeature(HostFeature::SHA | HostFeature::AVX);
            topts.split_pairs = !block_of_code.HasHostFeature(HostFeature::AVX);  // (Intel and AMD promise it with AVX)
            const auto translate = [&](IR::LocationDescriptor location) {
                IR::Block ir_block = A64::Translate(A64::LocationDescriptor{location}, get_code, topts);
                Optimize(ir_block);
                return ir_block;
            };
            const A64::LocationDescriptor where{current_location};
            IR::Block ir_block = translate(current_location);
            // x86Sim: a loop with a register map of its own (LoopMap): its blocks have locations that say so, which nobody asks for: they
            // come with the block here, which is what goes there from everywhere else
            std::optional<Loop> loop;
            if (emitter.HasLoopMaps() && !where.SingleStepping() && where.PC() >> A64::LocationDescriptor::loop_shift == 0 && emitter.MayHaveLoopMap(where.PC())) {
                const auto read_code = [this](u64 vaddr) { return conf.callbacks->MemoryReadCode(vaddr); };
                if (const auto back = FindBranchBack(where.PC(), read_code)) {
                    loop = FindLoop(ir_block, *back, conf.pinned_regs, translate);
                }
            }
            if (in_background && unreadable) {
                return nullptr;  // its own thread translates it, if it still gets there
            }
            u64 first_pc = where.PC(), last_pc = A64::LocationDescriptor{ir_block.EndLocation()}.PC() - 1;
            if (loop) {
                IR::Block entry{current_location};
                entry.SetEndLocation(where.SetPC(where.PC() + 4));
                entry.SetTerminal(IR::Term::LinkBlockFast{loop->blocks.front().Location()});
                ir_block = std::move(entry);
                first_pc = loop->map.head;
                last_pc = loop->map.end - 1;
            }
            const size_t guest_instructions = ir_block.CycleCount();

            u64 lock_ns = 0;
            if (conf.shared_translations) {
                if (count) {
                    timespec l0, l1;
                    clock_gettime(CLOCK_MONOTONIC, &l0);
                    lock.lock();
                    clock_gettime(CLOCK_MONOTONIC, &l1);
                    lock_ns = Ns(l1) - Ns(l0);
                } else {
                    lock.lock();
                }
                if (shared->invalidate_gen != gen_at_miss ||
                    shared->InvalidatedSince(invalidations_at_miss, first_pc, last_pc)) {
                    // Memory may have changed; another thread may already have a valid block.
                    lock.unlock();
                    continue;
                }
                if (auto block = emitter.GetBasicBlock(current_location))
                    return block->entrypoint;
                if (in_background && !IsWantedCode(current_location)) {
                    return nullptr;  // (it also reads the code again: the emitter looks ahead for reads of the flags)
                }
            }

            constexpr size_t MINIMUM_REMAINING_CODESIZE = 1 * 1024 * 1024;
            const bool first_overflow = !block_of_code.InOverflow();
            if (block_of_code.SpaceRemaining() < MINIMUM_REMAINING_CODESIZE && conf.shared_translations && block_of_code.SwitchToOverflow() && first_overflow) {
                // x86Sim: a large AOT image leaves little of the cache for this process's own code; new code goes on in
                // the overflow region below the cache (blocks there link to the rest only within rel32 reach).
                char line[192];
                std::snprintf(line, sizeof line, "dynarmic: shared code cache full (%zu MB, %llu blocks): new code goes to the %zu MB overflow region",
                              conf.code_cache_size >> 20, static_cast<unsigned long long>(shared->stats.blocks), block_of_code.OverflowSize() >> 20);
                if (g_notice_hook) {
                    g_notice_hook(line);
                } else {
                    std::fprintf(stderr, "%s\n", line);
                }
            }
            if (block_of_code.SpaceRemaining() < MINIMUM_REMAINING_CODESIZE) {
                // Shared code is never freed: other threads may be inside it (or return into it from native calls).
                ASSERT_MSG(!conf.shared_translations, "dynarmic: shared code cache full ({} bytes{})", conf.code_cache_size,
                           block_of_code.InOverflow() ? " and its overflow region" : "");
                // Immediately evacuate cache
                invalidate_entire_cache = true;
                PerformRequestedCacheInvalidation(HaltReason::CacheInvalidation);
            }
            block_of_code.EnsureMemoryCommitted(MINIMUM_REMAINING_CODESIZE);

            const auto start_code = block_of_code.getCurr<const u8*>();
            // Emit may re-enter GetBlock via LookupBlock (block linking); recursive_mutex allows that.
            if (loop) {
                for (IR::Block& b : loop->blocks) {
                    if (!emitter.GetBasicBlock(b.Location())) {
                        emitter.Emit(b, &loop->map);
                    }
                }
            }
            const CodePtr entrypoint = emitter.Emit(ir_block, loop ? &loop->map : nullptr).entrypoint;
            timespec t1;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            shared->stats.blocks++;
            shared->stats.guest_instructions += guest_instructions;
            shared->stats.code_bytes += block_of_code.getCurr<const u8*>() - start_code;
            shared->stats.translate_ns += Ns(t1) - Ns(t0);
            if (count) {
                timespec c1;
                clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
                shared->stats.translate_cpu_ns += Ns(c1) - Ns(c0);
                // A retry or a block another thread emitted contributes neither wall nor CPU time.
                shared->stats.translate_lock_ns += lock_ns;
            }
            LiveBin(A64::LocationDescriptor{current_location}.PC(), guest_instructions, block_of_code.getCurr<const u8*>() - start_code);
            return entrypoint;
        }
    }

    void Optimize(IR::Block& ir_block) {
        // SHA, vector and data cache operations are all that the first two may change, and most blocks have neither
        if (std::any_of(ir_block.begin(), ir_block.end(), [](const IR::Inst& i) { return (i.GetOpcode() >= IR::Opcode::SHA1Hash && i.GetOpcode() < IR::Opcode::FPAbs16) || i.GetOpcode() == IR::Opcode::A64DataCacheOperationRaised; })) {
            Optimization::PolyfillPass(ir_block, polyfill_options);
            Optimization::A64CallbackConfigPass(ir_block, conf);
        }
        Optimization::NamingPass(ir_block);
        if (conf.HasOptimization(OptimizationFlag::GetSetElimination) && !conf.check_halt_on_memory_access) {
            Optimization::A64GetSetElimination(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::ConstantPropagation(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::MiscIROpt)) {
            Optimization::A64MergeInterpretBlocksPass(ir_block, conf.callbacks);
        }
        if (conf.link_import_stubs && conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::A64StubLinkPass(ir_block, conf.callbacks);
        }
        Optimization::IdentityRemovalPass(ir_block);
#ifndef NDEBUG
        // x86Sim: a debug check (types, use counts; a std::map per block): ~3% of translating in release
        Optimization::VerificationPass(ir_block);
#endif
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (!invalidate_entire_cache && invalid_cache_ranges.empty()) {
                return;
            }

            jit_state.ResetRSB();
            if (invalidate_entire_cache) {
                block_of_code.ClearCache();
                emitter.ClearCache();
            } else {
                emitter.InvalidateCacheRanges(invalid_cache_ranges);
            }
            invalid_cache_ranges.clear();
            invalidate_entire_cache = false;
        }
    }

    bool is_executing = false;
    size_t run_depth = 0;

    // x86Sim Perf 1: a small direct-mapped cache in front of FastDispatchProbe, one per Jit (= per guest thread, so
    // no locking). GetBlock runs on every re-entry from the run loop (each native call returns through it) and on the
    // emitted dispatcher's misses; the shared FastDispatch table is megabytes of hashed slots, so ~half of the probe's
    // time was the load of a cold slot (11% of a cold Settings launch in the probe alone). The return sites of native
    // calls repeat, so a few KB per thread holds them. Tagged with shared->invalidate_gen (the RSB's lock-free check):
    // every invalidation bumps it, so the cache is dropped before any lookup after one, as the probe's own guarantee
    // (a thread that invalidated code never finds the old block afterwards). X86SIM_A64_GETBLOCK_L0=0 turns it off.
    struct L0Entry {
        u64 desc;
        CodePtr ep;
    };
    static constexpr size_t kL0 = 256;
    std::array<L0Entry, kL0> l0{};
    u64 l0_gen = ~0ull;
    const bool l0_on = !(std::getenv("X86SIM_A64_GETBLOCK_L0") && std::atoi(std::getenv("X86SIM_A64_GETBLOCK_L0")) == 0);
    L0Entry& L0Slot(u64 desc) { return l0[((desc >> 2) ^ (desc >> 11)) & (kL0 - 1)]; }

public:
    // Perf 1: GetBlock path counters in SharedStats, only with X86SIM_A64_PROFILE (relaxed atomic adds)
    static bool PerfCounters() {
        static const bool on = std::getenv("X86SIM_A64_PROFILE") != nullptr;
        return on;
    }
    static void Count(u64& c) { __atomic_fetch_add(&c, 1, __ATOMIC_RELAXED); }
    static u64 Ns(const timespec& t) { return static_cast<u64>(t.tv_sec) * 1000000000ull + static_cast<u64>(t.tv_nsec); }
    u64 CurrentPC() const { return jit_state.pc; }
    Jit::SharedStats& SharedStatsRef() {
        static Jit::SharedStats unshared;
        return shared ? shared->stats : unshared;
    }

private:

    std::shared_ptr<SharedCode> shared;
    const UserConfig& conf;
    A64JitState jit_state;
    BlockOfCode& block_of_code;
    A64EmitX64& emitter;
    const Optimization::PolyfillOptions& polyfill_options;
    // x86Sim Speed 8: GetBlock probes/fills FastDispatch (default on since Speed 9; X86SIM_A64_GETBLOCK_FD=0 off). Declared after
    // conf (it reads it).
    const bool fd_fill = conf.HasOptimization(OptimizationFlag::FastDispatch) && A64EmitX64::GetBlockFillsFastDispatch();
    const bool fd_verify = std::getenv("X86SIM_A64_GETBLOCK_FD_VERIFY") != nullptr;
    struct FillRec {
        u64 desc;
        const void* code;
        u32 path, gen;
        int tid;
    };
    static constexpr u32 kFillRing = 1u << 16;
    static inline FillRec fill_ring[kFillRing];
    static inline std::atomic<u32> fill_ring_pos{0};
    void RecordFill(u64 desc, CodePtr code, u32 path) {
        if (!fd_verify) {
            return;
        }
        fill_ring[fill_ring_pos.fetch_add(1) % kFillRing] = {desc, code, path, static_cast<u32>(shared->invalidate_gen), static_cast<int>(gettid())};
    }

    bool invalidate_entire_cache = false;
    boost::icl::interval_set<u64> invalid_cache_ranges;
    std::mutex invalidation_mutex;
};

thread_local Jit::Impl* Jit::Impl::t_running __attribute__((tls_model("initial-exec"))) = nullptr;

// Perf 1 (X86SIM_A64_PROFILE): which guest PCs reach the dispatcher's C++ lookup, approximately (racy counts in a
// fixed open-addressed table; a full table stops recording new PCs)
namespace {
constexpr size_t kThunkTop = 8192;
struct ThunkPc {
    u64 pc;
    u64 n;
};
ThunkPc g_thunk_top[kThunkTop];
ThunkPc g_thunk_ra[kThunkTop];  // by the emitted call site (return address of the LookupBlock call)
void RecordThunkPc(u64 pc, ThunkPc* tab = g_thunk_top) {
    for (size_t i = (pc >> 2) * 0x9E3779B97F4A7C15ull >> 51, k = 0; k < 16; k++, i = (i + 1) & (kThunkTop - 1)) {
        u64 cur = __atomic_load_n(&tab[i].pc, __ATOMIC_RELAXED);
        if (cur == 0 && __atomic_compare_exchange_n(&tab[i].pc, &cur, pc, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            cur = pc;
        }
        if (cur == pc) {
            __atomic_fetch_add(&tab[i].n, 1, __ATOMIC_RELAXED);
            return;
        }
    }
}
}  // namespace

std::vector<std::pair<std::uint64_t, std::uint64_t>> Jit::TopThunkTargets(std::size_t n, bool callers) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> v;
    for (const auto& e : (callers ? g_thunk_ra : g_thunk_top)) {
        if (e.pc) {
            v.push_back({e.n, e.pc});
        }
    }
    std::sort(v.rbegin(), v.rend());
    if (v.size() > n) {
        v.resize(n);
    }
    return v;
}

CodePtr Jit::SharedCode::LookupBlockThunk(void*) {
    if (Jit::Impl::PerfCounters()) {
        Jit::Impl::Count(Jit::Impl::t_running->SharedStatsRef().thunk);
        RecordThunkPc(Jit::Impl::t_running->CurrentPC());
        RecordThunkPc(reinterpret_cast<u64>(__builtin_return_address(0)), g_thunk_ra);
    }
    return Jit::Impl::t_running->GetCurrentBlock(true);
}

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Jit::Impl>(this, conf, nullptr)) {}

Jit::Jit(UserConfig conf, std::shared_ptr<SharedCode> shared)
        : impl(std::make_unique<Jit::Impl>(this, conf, std::move(shared))) {}

Jit::~Jit() = default;

void Jit::Pretranslate(std::uint64_t location_descriptor) {
    impl->Pretranslate(location_descriptor);
}

void Jit::TranslateInBackground() {
    impl->TranslateInBackground();
}

bool Jit::PretranslateCollect(std::uint64_t location_descriptor, std::vector<std::uint64_t>& successors) {
    return impl->PretranslateCollect(location_descriptor, successors);
}

void Jit::BeginChunk(SharedCode& shared, std::uint64_t code_off) {
    shared.emitter.BeginChunk(code_off);
}

std::uint64_t Jit::ChunkCodeEnd(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return static_cast<std::uint64_t>(shared.block_of_code.getCurr<const std::uint8_t*>() -
                                      static_cast<const std::uint8_t*>(shared.block_of_code.GetCodeBegin()));
}

std::uint64_t Jit::CodeCapacity(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return static_cast<std::uint64_t>(shared.block_of_code.getCurr<const std::uint8_t*>() -
                                      static_cast<const std::uint8_t*>(shared.block_of_code.GetCodeBegin())) +
           shared.block_of_code.SpaceRemaining();
}

void Jit::DiscardCode(SharedCode& shared, std::uint64_t from_off, std::uint64_t to_off) {
    std::unique_lock lock{shared.mutex()};
    auto* b = static_cast<std::uint8_t*>(const_cast<void*>(shared.block_of_code.GetCodeBegin()));
    const std::uint64_t lo = (reinterpret_cast<std::uint64_t>(b + from_off) + 4095) & ~4095ull;
    const std::uint64_t hi = reinterpret_cast<std::uint64_t>(b + to_off) & ~4095ull;
    if (hi > lo) {
        madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_DONTNEED);
    }
}

std::size_t Jit::SaveChunk(SharedCode& shared, const std::string& path, const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                           std::uint64_t cache_lo, std::uint64_t cache_hi, std::uint64_t code_off) {
    return shared.emitter.SaveChunk(path, cache_uuid, build_id, cache_lo, cache_hi, code_off);
}

void Jit::SetConstantPoolRegion(SharedCode& shared, const std::vector<std::uint8_t>& pool, std::size_t region_off) {
    shared.emitter.SetConstantPoolRegion(pool, region_off);
}

std::size_t Jit::ConstantPoolUsed(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.block_of_code.GetConstantPoolUsedBytes();
}

std::vector<std::uint8_t> Jit::ReadPersistentPool(const std::string& path) {
    return A64EmitX64::ReadPersistentPool(path);
}

std::vector<std::uint64_t> Jit::ReadPersistentDescriptors(const std::string& path, const std::uint8_t cache_uuid[16],
                                                          std::uint64_t build_id) {
    return A64EmitX64::ReadPersistentDescriptors(path, cache_uuid, build_id);
}

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(u64 start_address, size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

u64 Jit::GetSP() const {
    return impl->GetSP();
}

void Jit::SetSP(u64 value) {
    impl->SetSP(value);
}

u64 Jit::GetPC() const {
    return impl->GetPC();
}

void Jit::SetPC(u64 value) {
    impl->SetPC(value);
}

std::optional<std::uint64_t> Jit::GuestBlockAtHostAddress(std::uint64_t rip) {
    return impl->GuestBlockAtHostAddress(rip);
}

void Jit::LoadPinnedFromHost(std::uint64_t rip, const std::array<std::uint64_t, 16>& host, const void* xmm) {
    impl->LoadPinnedFromHost(rip, host, xmm);
}

void Jit::StorePinnedToHost(std::array<std::uint64_t, 16>& host) const {
    impl->StorePinnedToHost(host);
}

const void* Jit::ForceReturnAddress() const {
    return impl->ForceReturnAddress();
}

bool Jit::InInterpreter() const {
    return impl->InInterpreter();
}

void Jit::LeaveInterpreter() {
    impl->LeaveInterpreter();
}

Jit::StatePointers Jit::GetStatePointers() {
    return impl->GetStatePointers();
}

u64 Jit::GetRegister(size_t index) const {
    return impl->GetRegister(index);
}

void Jit::SetRegister(size_t index, u64 value) {
    impl->SetRegister(index, value);
}

std::array<u64, 31> Jit::GetRegisters() const {
    return impl->GetRegisters();
}

void Jit::SetRegisters(const std::array<u64, 31>& value) {
    impl->SetRegisters(value);
}

Vector Jit::GetVector(size_t index) const {
    return impl->GetVector(index);
}

void Jit::SetVector(size_t index, Vector value) {
    impl->SetVector(index, value);
}

std::array<Vector, 32> Jit::GetVectors() const {
    return impl->GetVectors();
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    impl->SetVectors(value);
}

u32 Jit::GetFpcr() const {
    return impl->GetFpcr();
}

void Jit::SetFpcr(u32 value) {
    impl->SetFpcr(value);
}

u32 Jit::GetFpsr() const {
    return impl->GetFpsr();
}

void Jit::SetFpsr(u32 value) {
    impl->SetFpsr(value);
}

u32 Jit::GetPstate() const {
    return impl->GetPstate();
}

void Jit::SetPstate(u32 value) {
    impl->SetPstate(value);
}

void Jit::DropThreadDispatch() {
    impl->DropThreadDispatch();
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

void Jit::DumpDisassembly() const {
    return impl->DumpDisassembly();
}

std::vector<std::string> Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
