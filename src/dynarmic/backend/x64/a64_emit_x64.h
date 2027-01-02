/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <atomic>

#include <array>
#include <bitset>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include <mcl/bit_cast.hpp>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/a64_loop_map.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/emit_x64_memory_constants.h"
#include "dynarmic/backend/x64/fastmem_table.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

/// A64::Jit::SetTaggedCode
void SetTaggedCode(u64 lo, u64 hi);

// x86Sim RAM 3: see A64::UserConfig::fastmem_unchecked
inline bool FastmemUnchecked(const A64::UserConfig& conf) {
    return conf.fastmem_unchecked && conf.fastmem_pointer && *conf.fastmem_pointer == 0 && !conf.silently_mirror_fastmem
        && conf.fastmem_address_space_bits == 47;
}
// The fastmem address of vaddr for code that does not check the range itself (LSE atomics, CAS).
inline Xbyak::RegExp FastmemBase(const A64::UserConfig& conf, Xbyak::Reg64 vaddr) {
    if (FastmemUnchecked(conf)) {
        return vaddr;
    }
    return Xbyak::util::r13 + vaddr;
}


struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
    /// x86Sim: set when the block emits a HostCall (CallSVC, etc.); those blocks are not persisted.
    bool has_host_call = false;
    /// x86Sim RAM 3: unchecked fastmem, but this block's accesses faulted often: their addresses lose the top byte first.
    bool drops_tags = false;
    /// Two loads or stores of registers side by side in the JitState, done as one move of 16 bytes at the first of them
    /// (A64EmitX64::FindPairMoves). low: the guest register of the lower number, swapped: it is at the higher address
    struct PairMove {
        const IR::Inst *first, *second;
        const IR::Inst* set[2];
        size_t low, first_reg;
        bool swapped;
        s32 disp;
        bool done = false;
    };
    /// A64EmitX64::EmitSplitRead: the read, its halves, and the guest registers they go to
    struct SplitRead {
        const IR::Inst* read;
        std::array<IR::Inst*, 2> half;
        std::array<std::optional<int>, 2> guest;
    };
    std::vector<SplitRead> split_reads;
    std::vector<PairMove> pair_moves;
    PairMove* PairMoveOf(const IR::Inst* i) {
        for (auto& p : pair_moves) {
            if (p.first == i || p.second == i || p.set[0] == i || p.set[1] == i) {
                return &p;
            }
        }
        return nullptr;
    }
};

class A64EmitX64 final : public EmitX64 {
public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    /**
     * Emit host machine code for a basic block with intermediate representation `block`.
     * @note block is modified.
     */
    BlockDescriptor Emit(IR::Block& block) { return Emit(block, nullptr); }
    /// map: of the loop that the block is one of (LocationDescriptor::LoopHead), or goes into
    BlockDescriptor Emit(IR::Block& block, const LoopMap* map);
    bool HasLoopMaps() const;
    /// Whether the loop that starts there may have a map of its own: not after accesses in it faulted often
    bool MayHaveLoopMap(u64 head) const { return !plain_loops.count(head); }
    /// Puts what the code at rip has of the guest's registers into the state, if that is in a loop with a map of its own
    bool LoadLoopRegisters(A64JitState& state, u64 rip, const std::array<u64, 16>& host, const void* xmm);
    /// A64JitState::store_pinned, load_pinned
    std::array<const void*, 2> pinned_routines{};

    /// x86Sim: emit a hand-written x86 objc_msgSend cache probe for conf.inline_objc_*.
    BlockDescriptor EmitInlineObjCMsgSend(IR::LocationDescriptor descriptor);

    /// x86Sim: persistent translation cache (dyld shared-cache blocks without host calls).
    size_t SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi);
    /// shared_image: map the code from a relocated, linked copy of the file (`<path>.<layout hash>.map`, written by the
    /// first process with this layout when ASLR is off) so processes share its pages (Stage 4 step 2).
    size_t LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi, bool shared_image = false);
    std::vector<u64> DynamicDescriptors(u64 lo, u64 hi);  // Speed 31 (Jit::GetDynamicDescriptors)
    // x86Sim: fastmem faults taken, blocks retranslated with the address check (X86SIM_A64_PROFILE)
    u64 FastmemFaults() const { return fastmem_faults; }
    static std::string BlockCountHistogram();  // x86Sim: X86SIM_A64_BLOCKCOUNT
    CodePtr EmitInterpStub(const void* fn);  // x86Sim: tiered translation (UserConfig::interpret_threshold)
    u64 CheckedRetranslations() const { return checked_retranslations; }
    std::vector<u64> UsedImageDescriptors(u64 lo, u64 hi);  // RAM 2 (Jit::GetUsedImageDescriptors)
    static std::vector<u64> ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id);
    /// x86Sim Speed 18 (chunked AOT image): when set, Emit appends the block's direct successors (link targets, call
    /// return addresses) here, so a static builder can follow them.
    std::vector<u64>* aot_successors = nullptr;
    /// Save only the code from code_off on (one chunk's slot) as an "A64CK01" chunk file; offsets stay slab-absolute.
    size_t SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id, u64 cache_lo, u64 cache_hi, u64 code_off);
    /// Start a chunk: drop every registered block and emit from code_off on.
    void BeginChunk(u64 code_off);
    /// Constant pool bytes of a chunk or image file (empty on failure).
    static std::vector<u8> ReadPersistentPool(const std::string& path);
    /// Restore the union pool and put new constants from byte offset region_off on (parallel builders: disjoint regions).
    void SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off);

    void ClearCache() override;
    /// x86sim-retail: drops every live-translated block (not the static image's) and gives their memory back: the code
    /// pages (but those holding a pointer in `pinned`), the block, link, fastmem, reloc and range records, the fast
    /// dispatch table. The caller holds the shared lock and knows no thread runs translated code. Returns code bytes
    /// released.
    size_t DropLiveTranslations(const std::vector<CodePtr>& pinned);
    size_t MakeImageFallbacks();
    /// x86Sim: gives back the fast dispatch table's memory (callers hold the shared lock; threads may be running).
    void ClearFastDispatchTable();

    /// x86Sim: every link to its unlinked form, before a ClearCache while threads run translated code
    void UnlinkAll();

    // x86sim: true when any translated (or static-image) block was found in the ranges
    bool InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);
    void AddRestOfLoops(tsl::robin_set<IR::LocationDescriptor>& locations) const;

    /// x86Sim Speed 8 (shared translations): GetBlock's FastDispatch probe (one atomic 16-byte read of the entry the
    /// dispatcher would use) and fill (only with the shared mutex held).
    CodePtr FastDispatchProbe(u64 location_descriptor) const;
    void FastDispatchFill(u64 location_descriptor, CodePtr code_ptr);
    /// Default on (Speed 9); X86SIM_A64_GETBLOCK_FD=0: the old way (the dispatcher's miss path fills).
    static bool GetBlockFillsFastDispatch();

    // x86Sim: with shared_translations, guards the block map, patch/fastmem info and emission.
    std::recursive_mutex shared_mutex;
    /// The threads that run this code, for their dispatch tables
    void AddThread(A64JitState& state);
    void RemoveThread(A64JitState& state);

    /// x86Sim: approximate host bytes held by the emitter's maps, one "name MB" list for memlog.
    std::string MemoryReport() const;

    /// x86Sim: emitter-recorded relocation for absolute host Imm64 embeds (AOT stage 4 precursor).
    /// On load: *(u64*)(code_begin + offset) += new_base[kind] - old_base[kind].
    enum class RelocKind : u8 {
        CodeBegin = 0,          // JIT translated-code slab (GetCodeBegin)
        ReturnFromRun = 1,      // dispatcher leave
        ForceReturn = 2,
        TermFastDispatch = 3,   // terminal_handler_fast_dispatch_hint
        TermPopRSB = 4,
        // 5 was the small dispatch table that all threads shared: unused, the file format of images keeps its slot
        ObjcHitCounter = 6,
        ObjcMissCounter = 7,
        CallbackThis = 8,       // conf.callbacks
        Count = 9,
    };
    struct RelocEntry {
        u32 offset;  // byte offset from GetCodeBegin()
        RelocKind kind;
    };
    std::vector<RelocEntry, MetaAlloc<RelocEntry, kMetaRelocs>> reloc_entries;

    /// Emit `mov reg, Imm64(value)` and record a reloc when value is relative to `kind`.
    void EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind);
    // x86Sim: the entry of the thread's table for the guest PC (A64JitState::dispatch); ne: it has another one there. Uses rcx
    Xbyak::Address EmitDispatchProbe(const Xbyak::Reg64& pc);
    void EmitStaticLocationDescriptor(IR::LocationDescriptor location, const Xbyak::Reg64& pc);
    bool block_sets_fpcr = true;  // whether the block being emitted writes FPCR (its exits' FPCR is not its entry's)
    bool InlineDispatch(IR::LocationDescriptor location) const;

protected:
    const A64::UserConfig conf;
    A64::Jit* jit_interface;
    BlockRangeInformation<u64> block_ranges;
    void AddBlockRange(const boost::icl::discrete_interval<u64>& range, const IR::LocationDescriptor& block) {
        if (!conf.only_translates) {
            block_ranges.AddRange(range, block);
        }
    }

    struct FastDispatchEntry {
        u64 location_descriptor = 0;  // x86Sim: stored inverted (~desc), so all-zero memory is an empty entry
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    // x86Sim: 64K entries (1 MB) instead of 1M (16 MB, all touched when cleared): there is one Jit per guest thread
    // x86Sim: 256K entries (4 MB); 64K thrashed with 175K-750K-block hot sets (SpringBoard startup: ~35% in GetBlock).
    // x86Sim Speed 7: set per process before the emitter exists (SetFastDispatchEntries): 64K for daemons.
    // That is the most: the table uses its first page, and twice as much each time more than 1 in 16 of its places are taken
    // (FastDispatchFill). Spread over all of it, the entries of a phone's processes, 4 MB, touched 42 MB.
    static constexpr size_t kFirstFastDispatchEntries = 4096 / 16;
    size_t fast_dispatch_entries = kFirstFastDispatchEntries;  // written under shared_mutex
    size_t fast_dispatch_used = 0;                             // its places that are taken
    u32* fast_dispatch_mask = nullptr;                         // the size in the dispatcher's code
    bool FastDispatchGrows() const { return conf.shared_translations && GetBlockFillsFastDispatch(); }
    void UseFastDispatchEntries(size_t n);
    void GrowFastDispatchTable();
    void EmitFastDispatchMask(Xbyak::Reg32 reg);
    // x86Sim: mapped right after the code cache (a fixed address relative to it, so code that embeds the table's
    // address is identical in processes with the same code cache address: shared AOT image). 16-byte atomic entries.
    struct FastDispatchStorage {
        explicit FastDispatchStorage(BlockOfCode& code);
        ~FastDispatchStorage();
        size_t Bytes() const { return size * sizeof(FastDispatchEntry); }
        size_t size;
        FastDispatchEntry* data;
        bool mapped;  // by itself, not with the code
    } fast_dispatch_table{code};
    std::vector<A64JitState*> threads;  // under shared_mutex
    // x86Sim Perf 14: pinned guest registers (UserConfig::pinned_regs)
    // What the code being emitted has there: UserConfig::pinned_regs, or in a loop with a map of its own that one's
    A64::PinnedRegisters pins = conf.pinned_regs;
    struct Registers {
        std::vector<HostLoc> gprs, xmms;  // free ones
        std::vector<RegAlloc::Pinned> pinned;
        u32 pinned_guest_regs = 0;
    };
    Registers RegistersFor(const LoopMap* map) const;
    const Registers registers_outside = RegistersFor(nullptr);
    std::vector<HostLocInfo> locations;
    // ... that map: of the block being emitted, or that it goes into. While `pins` are the loop's, so are the XMM registers
    const LoopMap* loop = nullptr;
    bool in_loop = false;
    std::optional<Xbyak::Xmm> PinnedVec(A64::Vec vec) const {
        for (int i = 0; in_loop && i < 16; i++) {
            if (loop->v[static_cast<size_t>(i)] == static_cast<int>(vec)) {
                return Xbyak::Xmm{i};
            }
        }
        return std::nullopt;
    }
    std::array<size_t, 32> zeros_from{};  // of those: from which bit on they are known to have zeros
    bool GetVec(A64EmitContext& ctx, IR::Inst* inst, A64::Vec vec);
    bool SetVec(A64EmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args);
    std::optional<HostLoc> VecHint(IR::Block& block, IR::Block::iterator it) const;
    void EmitEnterLoop();
    void EmitLeaveLoop();
    // Emits what is outside of the loop
    template<typename F>
    void Outside(F&& f) {
        const bool was = std::exchange(in_loop, false);
        const A64::PinnedRegisters had = std::exchange(pins, conf.pinned_regs);
        f();
        in_loop = was;
        pins = had;
    }
    // ... after the loop was left: for a terminal that goes nowhere within it
    template<typename F>
    bool LeavesLoop(F&& f) {
        if (!in_loop) {
            return false;
        }
        EmitLeaveLoop();
        Outside(f);
        return true;
    }
    // Code of the block behind its end: ways out of a loop with a map of its own, and those that store the flags
    std::vector<std::function<void()>> exits;
    // The block ends in an If on the host flags, which have not been stored: on the way to then_, to else_ they have to be
    std::array<bool, 2> store_flags_to{};
    void EmitStoreFlags(HostFlags kind);
    const void* pinned_routines_done = nullptr;
    void GenPinnedRoutines();
    void EmitLoopRoutines();
    // From the end of a block of such a loop: the length of its two routines, and an int3
    static constexpr size_t kLoopTrailer = 5;
    std::array<const void*, 2> LoopRoutines(u64 rip);
    std::map<u64, u32> loop_code;  // start and size of the blocks of such loops, those that nothing goes to any more too: threads may be in them
    tsl::robin_set<u64> plain_loops;
    // In FastmemPatchInfo::callback: the access is in such a loop
    static constexpr u64 kInLoop = u64(1) << 63;
    void AddFastmemSite(u64 at, FastmemPatchInfo info) {
        if (in_loop) {
            info.callback |= kInLoop;
        }
        fastmem_patch_info.emplace(at, info);
    }
    static size_t GuestRegOffset(int guest) {
        return guest == 32 ? JSO(cpsr_nzcv) : guest == 31 ? JSO(sp) : JSO(reg) + sizeof(u64) * static_cast<size_t>(guest);
    }
    std::optional<Xbyak::Reg64> PinnedHost(int guest) const {
        std::optional<Xbyak::Reg64> host;
        pins.ForEach([&](int g, int h) {
            if (g == guest) {
                host = Xbyak::Reg64{h};
            }
        });
        return host;
    }
    bool IsPinnedHost(int host) const {
        bool pinned = false;
        pins.ForEach([&](int, int h) { pinned |= h == host; });
        return pinned;
    }
    // the pinned guest registers to / from the JitState: all, or those that a call into C++ keeps or does not keep
    static constexpr std::pair<size_t, size_t> kPinnedAll{0, 99}, kPinnedKept{0, A64::PinnedRegisters::kCalleeSaved}, kPinnedNotKept{A64::PinnedRegisters::kCalleeSaved, 99};
    void EmitPinnedStore(std::pair<size_t, size_t> which = kPinnedAll);
    void EmitPinnedLoad(std::pair<size_t, size_t> which = kPinnedAll, std::optional<HostLoc> except = {});
    void LoadGuestX(const Xbyak::Reg64& dst, int guest);
    void StoreGuestX(int guest, const Xbyak::Reg64& src);
    FastDispatchEntry* FastDispatchSlot(u64 location_descriptor, size_t entries) const;

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    // What calls the callback of an access that faulted, for each kind of access: ordered or not, its bits (kInXmm added), and the
    // registers of its address and value. Each has a place, which its key tells, and is made there when it is needed first
    // (MakeFallback): there are thousands, a process uses a few, and all of them took 4 MB of memory and most of its start.
    class FallbackMap {
    public:
        enum class Kind : u8 { Read, Write, ExclusiveWrite };
        using Key = std::tuple<bool, size_t, int, int>;
        using Function = void (*)();
        static constexpr size_t kBytes = 512;  // each has room for so many
        static constexpr std::array<size_t, 7> kBits{8, 16, 32, 33, 64, 65, 128};
        static constexpr size_t kPerKind = 2 * kBits.size() * 256;

        explicit FallbackMap(Kind kind)
                : kind(kind) {}
        void SetFirst(const u8* p) { first = p; }
        /// null: there is no such access
        Function operator[](const Key& key) const {
            const auto [ordered, bits, address, value] = key;
            const size_t b = static_cast<size_t>(std::find(kBits.begin(), kBits.end(), bits) - kBits.begin());
            const auto is_gpr = [](int reg) { return reg >= 0 && reg < 16 && reg != 4 && reg != 15; };
            const bool in_xmm = bits == 128 || bits % 8 == kInXmm;
            const bool zero = kind == Kind::Write && value == kZeroValue && !ordered;
            if (b == kBits.size() || !is_gpr(address) || value < 0 || value >= 16 || (!in_xmm && !is_gpr(value) && !zero) || (bits % 8 == kInXmm && (ordered || kind == Kind::ExclusiveWrite))) {
                return nullptr;
            }
            return mcl::bit_cast<Function>(first + (((ordered * kBits.size() + b) * 16 + static_cast<size_t>(address)) * 16 + static_cast<size_t>(value)) * kBytes);
        }
        std::optional<Key> KeyOf(u64 function) const {
            const u64 i = (function - reinterpret_cast<u64>(first)) / kBytes;
            if (function < reinterpret_cast<u64>(first) || i >= kPerKind) {
                return std::nullopt;
            }
            return Key{i / 256 >= kBits.size(), kBits[i / 256 % kBits.size()], static_cast<int>(i / 16 % 16), static_cast<int>(i % 16)};
        }

        const Kind kind;

    private:
        const u8* first = nullptr;
    };
    FallbackMap read_fallbacks{FallbackMap::Kind::Read};
    FallbackMap write_fallbacks{FallbackMap::Kind::Write};
    FallbackMap exclusive_write_fallbacks{FallbackMap::Kind::ExclusiveWrite};
    const u8* fallbacks_begin = nullptr;
    std::bitset<3 * FallbackMap::kPerKind> fallbacks_made;
    void GenFastmemFallbacks();
    ArgCallback CallbackOf(FallbackMap::Kind kind, size_t bits) const;
    void EmitFallback(FallbackMap::Kind kind, const FallbackMap::Key& key);
    void MakeFallback(u64 function);
    void ShareFallbacks(const std::string& aot_path);
    void CallFallback(FallbackMap::Function function) {
        MakeFallback(mcl::bit_cast<u64>(function));
        code.call(function);
    }

    const void* terminal_handler_pop_rsb_hint;
    const void* terminal_handler_call_stack_miss = nullptr;
    const void* terminal_handler_br_check = nullptr;
    // the same with the guest PC in the register of this number, and not stored
    std::array<const void*, 16> call_stack_miss_from{}, br_check_from{};
    bool EmitInPlace(A64EmitContext& ctx, IR::Block::iterator it);
    static bool KeepsHostFlags(const A64EmitContext& ctx, const IR::Inst& inst);
    const IR::Inst* set_in_place = nullptr;  // the SetX that EmitInPlace did
    const void* terminal_handler_call_check = nullptr;
    std::optional<u64> x30_stored;  // the constant the block being emitted stored to x30 last
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    // x86Sim Load 1: unlinked links go here with the guest PC in rax (EmitRel32Link)
    const void* terminal_handler_store_pc_dispatch = nullptr;
    FastDispatchEntry& (*fast_dispatch_table_lookup)(u64) = nullptr;
    void GenTerminalHandlers();
    // where a block whose next PC is stored goes on
    const void* DispatchAddress() const { return terminal_handler_fast_dispatch_hint ? terminal_handler_fast_dispatch_hint : code.GetReturnFromRunCodeAddress(); }

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
    // x86Sim: the return location of the call the block being emitted ends in (its PushRSB)
    std::optional<IR::LocationDescriptor> pending_call;
    // code of the terminal that rarely runs: the unlinked halves of its links (first, see ColdCode), and the rest
    struct LinkStub {
        CodePtr site;
        IR::LocationDescriptor target;
        bool within;  // it goes to a block of the same loop (LoopMap)
    };
    void EmitLinkStub(const LinkStub& link);
    std::vector<LinkStub> terminal_links;
    std::vector<std::function<void()>> terminal_cold;
    static std::pair<const u8*, const u8*> ColdCode(const u8* link_stub);
    void EmitCallTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step);
    void EmitCallReturnSite(IR::LocationDescriptor next);
    void EmitNoRoom(std::shared_ptr<Xbyak::Label> full, std::shared_ptr<Xbyak::Label> go_on, std::optional<IR::LocationDescriptor> target);
    bool IsForward(const IR::Term::LinkBlock& link, IR::LocationDescriptor from) const;
    static constexpr int kJmp = -1, kCall = -2;
    // The image builder (aot_successors) drops a block's final jump to the block emitted right after it: that one starts
    // where the jump was. Only there: no thread runs the code yet.
    struct FinalJump {
        IR::LocationDescriptor block, target;
        const u8* start;  // with the padding before it
        const u8* site;
        s32 stub;
        u64 chain_pc;   // the guest PC of the first of the blocks that run into each other up to this one
        bool after_call;  // the return site of a call
    };
    std::optional<FinalJump> final_jump;
    IR::LocationDescriptor emitting{0};
    bool JoinFinalJump(const IR::Block& block);
    std::optional<HostLoc> ResultHint(IR::Block& block, IR::Block::iterator it) const;
    void RestoreFinalJump(const FinalJump& jump);
    std::vector<IR::LocationDescriptor> JoinedBefore(IR::LocationDescriptor block);
    bool RunsIntoNext(const StaticImage::Block& b) const;
    void EmitRel32Link(int op, IR::LocationDescriptor target);  // op: kJmp, kCall or the condition code of a jcc
    void EmitBranch(int cc, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step);
    // the guest PC the terminal goes to is in rax and not stored: the block's last instruction was its SetPC
    bool pc_in_rax = false;
    // ... or it is in this register, for the side of a CheckBit that needs it
    std::optional<Xbyak::Reg64> pc_in_reg;
    bool guarded_link = false;  // the compare before that SetPC only set the flag
    bool OnlyBeforeCheckBit(const A64EmitContext& ctx, const IR::Inst* set_pc) const;
    Xbyak::Reg64 TerminalPC();
    void StoreTerminalPC();

    // x86Sim: finds the compares whose flags nothing reads but the branches and selects right after them
    void FindUnreadFlags(A64EmitContext& ctx);
    bool FlagsUnreadAfter(const IR::Terminal& terminal, std::optional<u64> return_pc, bool frame_restored, bool branched = false);
    bool FlagsReadAt(u64 pc);
    // What a ret says about flags that were set before it: nothing by itself. Those of a function that restores a frame are of
    // no use to its caller, nor, in code that was checked for it, those of one that branched on a condition since (Branched; see
    // FlagsUnreadAt). Called: set before the call of the function; its ret says so (flags_returned), as the code after the call
    // decides then
    enum class FlagsPath { Straight, Branched, Called };
    static constexpr int kFlagsBudget = 160;  // guest instructions that one look ahead reads
    bool FlagsUnreadAt(u64 pc, FlagsPath path) {
        int budget = kFlagsBudget;
        return FlagsUnreadAt(pc, path, budget, 4);
    }
    bool FlagsUnreadAt(u64 pc, FlagsPath path, int& budget, int calls);
    bool FlagsUnreadInCall(u64 pc, bool& returned) {
        int budget = kFlagsBudget;
        return FlagsUnreadInCall(pc, returned, budget, 4);
    }
    bool FlagsUnreadInCall(u64 pc, bool& returned, int& budget, int calls);
    bool flags_returned = false;
    std::vector<std::pair<u64, u64>> flag_lookahead;  // guest code FlagsUnreadAt relied on, for invalidation
    // x86Sim (#913): of the blocks that may be saved, the guest pages outside their first kCachedBlockReach bytes that their look-ahead
    // read. A saved block keeps no guest length: invalidation finds it by its start, and by these pages (FLAGS_PAGE records).
    tsl::robin_map<u64, std::vector<u64>> flag_pages;
    std::optional<u64> StaticImageBlockStartingAt(u64 off);
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;
    // x86Sim: keep the fault→fallback map to two u64s. The marker/recompile flag live in a
    // side map that stays empty when recompile_on_fastmem_failure is false (our default),
    // shrinking ~1.5M-entry bucket storage from ~224 MB (56 B/entry) to ~128 MB (32 B/entry).
    FastmemTable fastmem_patch_info;
    // x86Sim RAM 3 (under the fastmem callback's lock): fastmem faults; fault rip -> count; blocks retranslated with
    // code that drops the tags of addresses, after one of their sites faulted kCheckAfterFaults times (unchecked fastmem only).
    u64 fastmem_faults = 0;
    std::map<u64, u64> fault_sites;
    tsl::robin_set<u64> checked_blocks;
    // x86Sim: ... and those that look for NaNs, with the exception masked, as one of their instructions raised it often (nan_traps)
    tsl::robin_set<u64> nan_test_blocks;
    static constexpr u64 kTestAfterTraps = 256;
    // x86Sim Perf 1d: the image block containing a host address, without a scan of every block (OnFastmemFault).
    // The image's blocks are sorted by guest PC and a library's blocks share a slot of the code, so consecutive groups
    // of kStaticGroup blocks span narrow code ranges: [lo, hi) per group. They come with the mapped .idx (~350 KB for
    // 11M blocks): built by each process on its first use they read the whole block array (~180 MB), under the emitter
    // lock. A block containing the address belongs to a group whose range contains it, so only those are scanned.
    static constexpr size_t kStaticGroup = 256;
    struct StaticGroup {
        u32 lo, hi;
    };
    const StaticGroup* static_groups = nullptr;  // in the .idx, or own_groups; null: not built yet
    std::vector<StaticGroup> own_groups;         // without a mapped .idx
    size_t StaticGroupCount() const { return (static_image.n_blocks + kStaticGroup - 1) / kStaticGroup; }
    std::vector<StaticGroup> BuildStaticGroups() const;
    std::optional<u64> StaticImageBlockAt(u64 off);
    std::optional<size_t> StaticImageIndexAt(u64 off, bool dead_too);
    size_t checked_retranslations = 0;
    static constexpr u64 kCheckAfterFaults = 8;
    void TranslateAgain(u64 rip, tsl::robin_set<u64>& blocks);
    void OnFastmemFault(u64 rip);
public:
    /// x86Sim: the location descriptor of the block (dynamic or static image) whose code contains host address rip.
    std::optional<u64> BlockContaining(u64 rip);
    u64* shared_invalidate_gen = nullptr;  // SharedCode::invalidate_gen (bumped when a block is retranslated checked)
protected:
    std::vector<FastmemTable::StaticEntry> static_fm_own;  // static fastmem sites when the index file is not mapped
    std::vector<u64> static_cbs_own;
    std::array<u64, static_cast<size_t>(RelocKind::Count)> RelocBases() const;
    struct IndexHeader;
    bool WriteSharedImage(int image, const std::string& map_path, u64 cache_lo, u64 cache_hi);
    bool MapStaticIndex(const std::string& idx_path, u8* begin);
    tsl::robin_map<u64, DoNotFastmemMarker> fastmem_recompile_markers;
    std::set<DoNotFastmemMarker> do_not_fastmem;
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    FakeCall FastmemCallback(u64 rip);
    // x86Sim: folded [base + disp] accesses (EmitContext::folded_adds)
    void FindComputedAtUse(A64EmitContext& ctx);
    void FoldAddresses(A64EmitContext& ctx);
    void FindPairMoves(A64EmitContext& ctx);
    bool EmitPairMove(A64EmitContext& ctx, IR::Inst* inst, bool read);
    bool EmitSplitRead(A64EmitContext& ctx, IR::Inst* inst);
    void EmitVectorGetElement64(EmitContext& ctx, IR::Inst* inst);
    void PrepareFastmemCall(u64 rip, FakeCall& fc) {
        if (fc.call_rip & kInLoop) {
            fc.call_rip &= ~kInLoop;
            fc.pinned_routines = LoopRoutines(rip);
        }
    }
    void FinishFastmemCall(const FakeCall& fc) {
        code.EnableWriting();
        MakeFallback(fc.call_rip);
        code.DisableWriting();
    }
    void FoldedFaultAdjust(u64 rip, FakeCall& fc);
    void GenFoldedFixups();
    std::vector<std::pair<const IR::Inst*, size_t>> fold_scratch;
    std::vector<IR::Inst*> insts_scratch;
    std::array<u64, 16> folded_fixups{};

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    void EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    // x86Sim: a side exit's taken path (EmitA64SideExitIf/IfBit)
    void EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target);
    bool side_exit_zf_is_bit = false;  // the IsZero emitted right before left ZF = the side exit's bit
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    // Patching
    void Unpatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;
};

}  // namespace Dynarmic::Backend::X64
