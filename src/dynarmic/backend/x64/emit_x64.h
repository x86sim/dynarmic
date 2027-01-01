/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <sys/mman.h>
#include "dynarmic/common/vma_name.h"
#include <new>

#include <mcl/bitsizeof.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

#include "dynarmic/backend/exception_handler.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/location_descriptor.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic {
enum class OptimizationFlag : u32;
}  // namespace Dynarmic

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

using A64FullVectorWidth = std::integral_constant<size_t, 128>;

// Array alias that always sizes itself according to the given type T
// relative to the size of a vector register. e.g. T = u32 would result
// in a std::array<u32, 4>.
template<typename T>
using VectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T>>;

template<typename T>
using HalfVectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T> / 2>;

// x86Sim: what the host flags hold of the guest's: its NZCV with C as CF (Perf 21), those of a host sub (CF is the
// borrow), or those of a host ucomis of a and b or of b and a, for a guest compare of a and b
enum class HostFlags : u8 { Arm, Sub, FpAB, FpBA };
constexpr int kFpEqual = 16, kFpNotEqual = 17;  // see EmitX64::HostCC

struct EmitContext {
    EmitContext(RegAlloc& reg_alloc, IR::Block& block);
    virtual ~EmitContext();

    void EraseInstruction(IR::Inst* inst);

    virtual FP::FPCR FPCR(bool fpcr_controlled = true) const = 0;

    virtual bool HasOptimization(OptimizationFlag flag) const = 0;

    RegAlloc& reg_alloc;
    IR::Block& block;

    std::vector<std::function<void()>> deferred_emits;

    // x86Sim: where the next saturating instruction ORs into QC what it found (a byte, or a mask in 32 bits). They take turns
    // with several words: with one alone each waited for the one before it, a decoder's whole transform one by one.
    Xbyak::Address QC(BlockOfCode& code, const Xbyak::AddressFrame& size);
    std::array<u8, 2> qc_turns{};

    // x86Sim: an invalid operation raises an exception, whose handler (nan_trap.cpp) gives vadd, vsub, vmul, vdiv and vsqrt the
    // result of the guest's instruction. They have its operands in its order then: of two quiet NaNs x86 and ARM take the first.
    bool nan_traps = false;
    // ... and a compare of this predicate comes before a fused multiply-add, for its exception only: the handler does both.
    static constexpr u8 unordered_signalling = 0x13;

    // x86Sim: instructions that set the guest's flags in the host flags only, as nothing reads them once those are gone
    // (A64EmitX64::FindUnreadFlags): GetNZCVFromOp or FPCompare, and the SetNZCV after it
    std::vector<std::pair<const IR::Inst*, HostFlags>> flags_only;
    std::optional<HostFlags> FlagsOnly(const IR::Inst* i) const {
        for (const auto& [f, kind] : flags_only) {
            if (f == i) {
                return kind;
            }
        }
        return std::nullopt;
    }

    // x86Sim: the compare of a ccmp that runs on a condition of the host flags only (A64EmitX64::FindUnreadFlags). Where it
    // does not run, the flags are left as they are, or as one of these instructions sets them
    struct ConditionalCompare {
        enum class Otherwise : u8 { AsIs, Equal, Above, Below };
        const IR::Inst* compare;
        int cc;
        Otherwise otherwise;
    };
    std::vector<ConditionalCompare> conditional_compares;
    const ConditionalCompare* ConditionalCompareOf(const IR::Inst* i) const {
        const auto it = std::find_if(conditional_compares.begin(), conditional_compares.end(), [i](const auto& c) { return c.compare == i; });
        return it == conditional_compares.end() ? nullptr : &*it;
    }

    // x86Sim: Add64(base, imm) values only used as the address of plain fastmem loads / stores, and their imm. The
    // add emits nothing (its value is base's register) and each access is [base + imm] (A64EmitX64::FoldAddresses).
    std::vector<std::pair<const IR::Inst*, s32>> folded_adds;
    s32 FoldedDisp(const IR::Value& v) const {
        if (folded_adds.empty() || v.IsImmediate()) {
            return 0;
        }
        const IR::Inst* i = v.GetInst();
        for (const auto& [a, d] : folded_adds) {
            if (a == i) {
                return d;
            }
        }
        return 0;
    }
    // x86Sim: values that emit nothing where they stand, because the one instruction that uses them computes them: a shift by 1
    // to 3 for an lea or an address (a + b * 8), the reversed bits a CountLeadingZeros is of (A64EmitX64::FindComputedAtUse), and
    // the Add64(base, index) that is the address of a plain fastmem access (FoldAddresses)
    std::vector<const IR::Inst*> computed_at_use;
    bool ComputedAtUse(const IR::Value& v) const {
        return !computed_at_use.empty() && !v.IsImmediate() && std::find(computed_at_use.begin(), computed_at_use.end(), v.GetInst()) != computed_at_use.end();
    }
    /// x86Sim: values in an XMM register that has zeros above them (a U32's or U64's, or the low element that a U128 was loaded for)
    /// ... and from which bit on those are
    std::vector<std::pair<const IR::Inst*, size_t>> upper_zero;
    size_t ZerosFrom(const IR::Value& v) const {
        const auto it = v.IsImmediate() ? upper_zero.end() : std::find_if(upper_zero.begin(), upper_zero.end(), [&](const auto& z) { return z.first == v.GetInst(); });
        return it == upper_zero.end() ? 128 : it->second;
    }
    bool IsUpperZero(const IR::Value& v, size_t from) const { return ZerosFrom(v) <= from; }
    /// x86Sim: loads of 32 or 64 bits that go straight to an XMM register, as all that uses them is the extension to a vector
    std::vector<const IR::Inst*> xmm_loads;
    /// Whether the accesses of the block may have an address of several parts (the condition of FoldAddresses)
    bool folds_addresses = false;
    struct Sum {
        Xbyak::Reg64 base;
        Xbyak::RegExp address;
    };
    /// The operands of an Add of two values, for the instruction being emitted
    Sum UseSum(IR::Inst* add);
    // x86Sim: a U32 value whose producer writes a 32-bit register (so bits 32-63 of its host register are zero; spills
    // and moves keep all 64 bits). A read of a pinned guest register is that register itself, upper half and all.
    std::uint32_t pinned_guest_regs = 0;
    // x86Sim: the ZeroExtendWordToLong whose only use is a TestBit of its low word: the word itself does
    const IR::Inst* tested_word = nullptr;
    bool IsZeroExtended32(const IR::Value& v) const {
        if (v.IsImmediate()) {
            return false;
        }
        switch (v.GetInst()->GetOpcode()) {
        case IR::Opcode::A64GetW:
            return ((pinned_guest_regs >> static_cast<size_t>(v.GetInst()->GetArg(0).GetA64RegRef())) & 1) == 0;
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::Add32:
        case IR::Opcode::Sub32:
        case IR::Opcode::And32:
        case IR::Opcode::Or32:
        case IR::Opcode::Eor32:
        case IR::Opcode::AndNot32:
        case IR::Opcode::Not32:
        case IR::Opcode::Mul32:
        case IR::Opcode::CountLeadingZeros32:
        case IR::Opcode::ReverseBits32:
        case IR::Opcode::MostSignificantWord:
        case IR::Opcode::SignExtendByteToWord:
        case IR::Opcode::SignExtendHalfToWord:
        case IR::Opcode::ConditionalSelect32:
        case IR::Opcode::ZeroExtendByteToWord:
        case IR::Opcode::ZeroExtendHalfToWord:
            return true;
        case IR::Opcode::LogicalShiftLeft32:
        case IR::Opcode::LogicalShiftRight32:
        case IR::Opcode::ArithmeticShiftRight32: {
            const IR::Value shift = v.GetInst()->GetArg(1);
            return shift.IsImmediate() && shift.GetU8() != 0 && shift.GetU8() < 32;
        }
        default:
            return false;
        }
    }
    bool IsFoldedAdd(const IR::Inst* i) const {
        for (const auto& [a, d] : folded_adds) {
            if (a == i) {
                return true;
            }
        }
        return false;
    }
};

using SharedLabel = std::shared_ptr<Xbyak::Label>;

inline SharedLabel GenSharedLabel() {
    return std::make_shared<Xbyak::Label>();
}

// x86Sim: the hash of the per-process block maps (block_descriptors, patch_information's heads). std::hash<u64> is
// the identity in libstdc++, and tsl's power-of-two policy masks its low bits: guest PCs are 4-aligned and clustered,
// so 3 of 4 buckets were never used and inserts walked long Robin Hood chains (at load factor 0.9, past 100% of the
// buckets in use): 20% of SpringBoard's CPU in a boot without the translation cache went to those two inserts.
// Fibonacci hashing, as LockFreeBlockMap's.
struct PcHash {
    size_t operator()(u64 k) const noexcept { return (k * 0x9E3779B97F4A7C15ull) >> 24; }
};
struct LocationHash {
    size_t operator()(const IR::LocationDescriptor& x) const noexcept { return PcHash{}(x.Value()); }
};

class EmitX64 {
public:
    struct BlockDescriptor {
        CodePtr entrypoint;  // Entrypoint of emitted code
        u32 size;            // Length in bytes of emitted code
        u32 persistable = 0; // x86Sim: no host calls, may go to the persistent cache (was a separate vector)
    };

    explicit EmitX64(BlockOfCode& code);
    virtual ~EmitX64();

    /// Looks up an emitted host block in the cache.
    /// x86Sim: registers a static AOT image block on its first lookup (callers hold the emitter lock).
    std::optional<BlockDescriptor> GetBasicBlock(IR::LocationDescriptor descriptor);
    /// x86Sim: the AOT image has a block for descriptor (registered or not yet): no lock (the image is immutable)
    bool InStaticImage(IR::LocationDescriptor descriptor) const {
        if (!static_image.active) return false;
        const size_t i = static_image.Index(descriptor.Value());
        return i < static_image.n_blocks && !static_image.Dead(i);
    }

    /// x86Sim: lock-free GetBasicBlock for the dispatcher hit path (shared translations: GetBasicBlock needs the
    /// shared mutex, this does not). nullptr = not known here; the caller falls back to the locked path.
    CodePtr LookupEntrypoint(IR::LocationDescriptor descriptor) const {
        const u64 k = descriptor.Value();
        if (const u32 i = sl_map.Lookup(k, static_image.blocks); i != StaticSlotMap::kNone) {
            return static_image.code_begin + static_image.blocks[i].off;
        }
        return lf_map.Lookup(k);
    }
    /// x86Sim debug (GETBLOCK_FD_VERIFY): descriptor whose block starts at ep (block_descriptors, then the static
    /// image); 0 if none. Linear; call only on a mismatch, with the shared mutex held.
    u64 OwnerOf(CodePtr ep) const;

    /// Empties the entire cache.
    virtual void ClearCache();

    /// Invalidates a selection of basic blocks.
    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& locations);

protected:
    // Microinstruction emitters
#define OPCODE(name, type, ...) void Emit##name(EmitContext& ctx, IR::Inst* inst);
#define A32OPC(...)
#define A64OPC(...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    virtual std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const = 0;
    void EmitAddCycles(size_t cycles);
    Xbyak::Label EmitCond(IR::Cond cond);
    // x86Sim: brings cond into the host flags where it is not there yet; the condition code that answers it (HostCC)
    int EmitHostCond(IR::Cond cond);
    bool HostFlagsAreOf(const IR::Value& v) const { return flags_of_result && !v.IsImmediate() && v.GetInst() == flags_of_result; }
    BlockDescriptor RegisterBlock(const IR::LocationDescriptor& location_descriptor, CodePtr entrypoint, size_t size);
    void PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target);
    // x86Sim Perf 14: the guest NZCV (x64 flag layout) kept in a host register (UserConfig::pinned_regs entry 32)
    std::optional<Xbyak::Reg32> nzcv_pinned;
    // x86Sim Perf 21: the host flags still are the guest NZCV just stored (SetNZCV of the flags captured right after
    // the last arithmetic, nothing emitted since): EmitCond branches on them directly
    bool host_flags_hold_nzcv = false;
    // x86Sim Perf 22: ZF is the check bit just set (SetCheckBit of an IsZero emitted right before, nothing since)
    bool host_zf_is_check_bit = false;
    // x86Sim: CF is the check bit just set (SetCheckBit of a TestBit emitted right before, nothing since)
    bool host_cf_is_check_bit = false;
    // x86Sim: the IsZero / TestBit being emitted only feeds the SetCheckBit right after it, which is the block's last
    // instruction before a CheckBit terminal: it sets the host flag only (no setcc), and that SetCheckBit stores nothing
    bool check_bit_flag_only = false;
    HostFlags host_flags_kind = HostFlags::Arm;
    // The And, AndNot, Or or Eor whose result the host flags are still those of, as a test of it would set them; null: none
    const IR::Inst* flags_of_result = nullptr;
    // A select that finds the guest's flags stored loads all of them for the readers after it, and says so here
    bool load_all_flags = false;
    // x86Sim: the host condition code that answers cond from the host flags, -1: none. 16 and 17: equal (e and np) and
    // not equal (ne or p) after a ucomis.
    static int HostCC(IR::Cond cond, HostFlags kind);

    void EmitVerboseDebuggingOutput(RegAlloc& reg_alloc);

    // Terminal instruction emitters
    void EmitTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step);
    virtual void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;

    // Patching
    // x86Sim: one tagged vector instead of four std::vectors (96 B/value → 24 B).
    // With ~1M pending link targets that cut the robin_map bucket array ~224 MB → ~80 MB.
    struct PatchInformation {
        enum Kind : u8 { JG = 0, JZ = 1, JMP = 2, MOV_RCX = 3, REL32 = 4, JOINED = 5, FLAGS_PAGE = 6 };
        // x86Sim: REL32 (shared translations): the site is the 4-byte displacement of a jump or call. JOINED (an image's blocks):
        // nothing to patch: the block at the site runs into the target without a jump, and its rarely run code starts at the stub.
        // FLAGS_PAGE (saved translations only, never a site): the block at the site looked at guest code in the page at target - 1
        // to know that nothing reads a compare's flags (see A64EmitX64::flag_pages)
    };
    // x86Sim (Speed 6): link sites per target as singly linked lists in one pool: a robin_map target -> head (index+1)
    // and 12 bytes per site (site pointer tagged with the kind in its top bits, next index). Was a robin_map of
    // std::vector (40 B buckets for every block ever registered, since Patch() used operator[]): SpringBoard 195 MB.
    class PatchTable {
    public:
        // x86Sim (Speed 11): robin hood probing stays short at 0.9; the default 0.5 left half of the 24 B buckets empty
        PatchTable() { heads.max_load_factor(0.9f); }
        // x86sim-retail: empty, its memory given back (clear keeps the bucket arrays and the vectors' capacity)
        void Release() {
            decltype(heads){}.swap(heads);
            heads.max_load_factor(0.9f);
            decltype(sites){}.swap(sites);
            decltype(next){}.swap(next);
            decltype(stubs){}.swap(stubs);
        }
        // stub: REL32: where the unlinked site goes, from the site
        void Add(const IR::LocationDescriptor& target, PatchInformation::Kind kind, CodePtr site, s32 stub = 0) {
            u32& head = heads[target.Value()];
            sites.push_back(reinterpret_cast<u64>(site) | (static_cast<u64>(kind) << 61));
            next.push_back(head);
            stubs.push_back(stub);
            head = static_cast<u32>(sites.size());
        }
        /// Takes back the last Add, which was for target.
        void DropLast(const IR::LocationDescriptor& target) {
            u32& head = heads[target.Value()];
            ASSERT(head == sites.size());
            head = next.back();
            sites.pop_back();
            next.pop_back();
            stubs.pop_back();
        }
        bool count(const IR::LocationDescriptor& target) const { return heads.count(target.Value()) != 0; }
        template<typename F>
        void ForEachSite(const IR::LocationDescriptor& target, F&& f) const {
            const auto it = heads.find(target.Value());
            for (u32 i = it == heads.end() ? 0 : it->second; i; i = next[i - 1]) {
                f(static_cast<PatchInformation::Kind>(sites[i - 1] >> 61), reinterpret_cast<CodePtr>(sites[i - 1] & ~(u64(7) << 61)), stubs[i - 1]);
            }
        }
        template<typename F>
        void ForEach(F&& f) const {
            for (const auto& [target, head] : heads) {
                for (u32 i = head; i; i = next[i - 1]) {
                    f(target, static_cast<PatchInformation::Kind>(sites[i - 1] >> 61), reinterpret_cast<CodePtr>(sites[i - 1] & ~(u64(7) << 61)), stubs[i - 1]);
                }
            }
        }
        void clear() {
            heads.clear();
            sites.clear();
            next.clear();
            stubs.clear();
        }
        size_t size() const { return heads.size(); }
        size_t MemoryBytes() const { return heads.bucket_count() * 24 + sites.capacity() * 8 + next.capacity() * 4; }

    private:
        tsl::robin_map<u64, u32, PcHash, std::equal_to<u64>, MetaAlloc<std::pair<u64, u32>, kMetaLinks>> heads;
        std::vector<u64, MetaAlloc<u64, kMetaLinks>> sites;
        std::vector<u32, MetaAlloc<u32, kMetaLinks>> next;
        std::vector<s32, MetaAlloc<s32, kMetaLinks>> stubs;
    };
    void Patch(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    virtual void Unpatch(const IR::LocationDescriptor& target_desc);
    virtual void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) = 0;

    // State
    BlockOfCode& code;
    ExceptionHandler exception_handler;
    tsl::robin_map<IR::LocationDescriptor, BlockDescriptor, LocationHash, std::equal_to<IR::LocationDescriptor>,
                   MetaAlloc<std::pair<IR::LocationDescriptor, BlockDescriptor>, kMetaBlocks>>
        block_descriptors;
    // x86Sim: insert-only open-addressing mirror of block_descriptors (key -> entrypoint), written under the shared
    // mutex (single writer), read without it. Removal clears the code pointer and keeps the key, so probe chains stay
    // intact. A reader may get an entrypoint that is invalidated right after; the locked path had the same window.
    struct LockFreeBlockMap {
        struct Entry {
            std::atomic<u64> key{0};
            std::atomic<CodePtr> code{nullptr};
        };
        struct Table {
            u64 mask;
            u64 pad;
            Entry e[1];
        };
        // Grows by doubling at 75% load; the old table is published away, then zeroed with MADV_DONTNEED (kept
        // mapped), so a reader still probing it sees empty keys = miss.
        std::atomic<Table*> table{nullptr};
        size_t used = 0;
        LockFreeBlockMap();
        static constexpr size_t kFirstSize = size_t{1} << 11;
        ~LockFreeBlockMap();
        static size_t Hash(u64 k) { return (k * 0x9E3779B97F4A7C15ull) >> 24; }
        CodePtr Lookup(u64 k) const {
            const Table* t = table.load(std::memory_order_acquire);
            for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
                const u64 e = t->e[i].key.load(std::memory_order_acquire);
                if (e == k) return k ? t->e[i].code.load(std::memory_order_acquire) : nullptr;
                if (e == 0) return nullptr;
            }
        }
        void Set(u64 k, CodePtr c);
        void Clear();
        /// Empty, and small again: the memory given back (Clear keeps the keys and the size).
        void Release();
        size_t MemoryBytes() const { return (table.load()->mask + 1) * sizeof(Entry); }
        static Table* Alloc(size_t n);
        static void Insert(Table* t, u64 k, CodePtr c);
    } lf_map;
    bool keeps_lookup_tables = true;  // false: UserConfig::only_translates
    // x86Sim (Speed 15): registered AOT image blocks, in 8-byte slots (32-bit key fingerprint, image block index + 1,
    // bit 31 = killed) instead of lf_map's 16-byte key/code entries: the full key is checked in the image's (shared,
    // file-backed) block table. SpringBoard / Maps / Preferences register 430-620K image blocks (lf_map was 16 MB of
    // anon in each). Same publication, growth and removal rules as lf_map; a killed slot keeps its chain.
    struct StaticSlotMap {
        static constexpr u32 kNone = ~u32{0};
        struct Table {
            u64 mask;
            u64 pad;
            std::atomic<u64> e[1];
        };
        std::atomic<Table*> table{nullptr};
        size_t used = 0;
        StaticSlotMap();
        ~StaticSlotMap();
        static size_t Hash(u64 k) { return (k * 0x9E3779B97F4A7C15ull) >> 24; }
        static u64 Fp(u64 k) { return ((k * 0xC2B2AE3D27D4EB4Full) >> 32) << 32; }
        template<typename B>
        u32 Lookup(u64 k, const B* blocks) const {
            const Table* t = table.load(std::memory_order_acquire);
            const u64 fp = Fp(k);
            for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
                const u64 e = t->e[i].load(std::memory_order_acquire);
                if (e == 0) return kNone;
                if ((e & ~u64{0xffffffff}) == fp && !(e & 0x80000000u)) {
                    const u32 idx = static_cast<u32>(e & 0x7fffffff) - 1;
                    if (blocks[idx].desc == k) return idx;
                }
            }
        }
        // idx < 2^31 - 1; descs: the image's block table as u64 words, a block's key at descs[idx * stride] (for growth)
        void Set(u64 k, u32 idx, const u64* descs, size_t stride);
        void Kill(u64 k, u32 idx);  // marks the slot of (k, idx) killed, if it has one
        bool Has(u64 k, u32 idx) const;
        template<typename F>
        void ForEach(F&& f) const {  // f(idx) of each one not killed, in no order
            const Table* t = table.load(std::memory_order_acquire);
            for (size_t i = 0; i <= t->mask; i++) {
                if (const u64 e = t->e[i].load(std::memory_order_acquire); e && !(e & 0x80000000u)) {
                    f(static_cast<u32>(e & 0x7fffffff) - 1);
                }
            }
        }
        void Clear();
        size_t MemoryBytes() const { return (table.load()->mask + 1) * sizeof(u64); }
        static Table* Alloc(size_t n);
    } sl_map;
    PatchTable patch_information;

    // x86Sim (Speed 7): the AOT image's metadata as sorted arrays, in a file mapped shared by every process with the
    // same layout (or private arrays). Was copied into block_descriptors/lf_map/patch_information/block_ranges/
    // fastmem for all ~1M blocks in every AOT process (~300 MB each). A block now goes into block_descriptors and
    // lf_map on its first lookup; link sites and PC ranges are queried here. Image-internal sites are linked in the
    // mapped code already. Invalidated blocks get a dead bit and are never registered from here again.
    struct StaticImage {
        struct Block {
            u64 desc;
            u32 off;   // entrypoint - code begin
            u32 size;
        };
        struct Link {
            u64 target;
            u32 site_off;
            u32 kind_stub;  // PatchInformation::Kind, and from bit 8 a REL32 site's stub
            PatchInformation::Kind Kind() const { return static_cast<PatchInformation::Kind>(kind_stub & 0xFF); }
            s32 Stub() const { return static_cast<s32>(kind_stub) >> 8; }
        };
        bool active = false;
        u8* code_begin = nullptr;
        const Block* blocks = nullptr;  // sorted by (Pc(desc), desc)
        size_t n_blocks = 0;
        // x86Sim: where each 4 KB page of guest code starts in blocks: pages[p] to pages[p + 1] are those of page first_page + p. A
        // process looks up every block it uses at its first run, and a search of all 11 M took 24 steps through 180 MB of them.
        // nullptr: the image's code is too spread out for it
        const u32* pages = nullptr;
        u64 first_page = 0;
        size_t n_pages = 0;
        static constexpr size_t kMaxPages = 1 << 22;  // 16 GB of guest code: 16 MB
        void BuildPages();  // own_pages, from blocks
        const Link* links = nullptr;  // sorted by target
        size_t n_links = 0;
        // x86Sim (RAM 2): one bit per image block, in fresh anonymous zero pages instead of a zero-filled vector.
        // assign() wrote every word (~0.5 MB per bitset per process for a 4.2M-block image, all private dirty);
        // here a page becomes resident only when a bit in it is set.
        struct ZeroBits {
            u64* w = nullptr;
            size_t n = 0;  // words
            ZeroBits() = default;
            ZeroBits(const ZeroBits&) = delete;
            ZeroBits& operator=(const ZeroBits&) = delete;
            ZeroBits(ZeroBits&& o) noexcept : w(o.w), n(o.n) { o.w = nullptr; o.n = 0; }
            ZeroBits& operator=(ZeroBits&& o) noexcept {
                if (this != &o) {
                    Free();
                    w = o.w;
                    n = o.n;
                    o.w = nullptr;
                    o.n = 0;
                }
                return *this;
            }
            ~ZeroBits() { Free(); }
            void Free() {
                if (w) munmap(w, n * sizeof(u64));
                w = nullptr;
                n = 0;
            }
            void assign(size_t words, u64 /*zero*/) {
                Free();
                if (!words) return;
                void* p = mmap(nullptr, words * sizeof(u64), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (p == MAP_FAILED) throw std::bad_alloc();
                w = static_cast<u64*>(p);
                n = words;
            }
            size_t size() const { return n; }
            u64& operator[](size_t i) { return w[i]; }
            u64 operator[](size_t i) const { return w[i]; }
        };
        ZeroBits dead;
        size_t registered = 0;  // in sl_map (static blocks never go into block_descriptors)
        bool all_dead = false;
        void* map = nullptr;
        size_t map_len = 0;
        std::vector<Block> own_blocks;
        std::vector<Link> own_links;
        std::vector<u32> own_pages;

        static u64 Pc(u64 desc) { return desc & ((u64(1) << (desc >> 58 & 1 ? 47 : 56)) - 1); }  // (A64::LocationDescriptor::PCBits)
        static bool BlockLess(const Block& a, const Block& b) { return Pc(a.desc) != Pc(b.desc) ? Pc(a.desc) < Pc(b.desc) : a.desc < b.desc; }
        // index of desc's block or n_blocks
        size_t Index(u64 desc) const;
        bool Dead(size_t i) const { return (dead[i >> 6] >> (i & 63)) & 1; }
        void Kill(size_t i) { dead[i >> 6] |= u64(1) << (i & 63); }
        std::pair<const Link*, const Link*> Sites(u64 target) const;
        // For a ClearCache. The image stays: other threads look blocks up in it without the lock (InStaticImage), and run its
        // code. Its tables were unmapped here, under a thread that read them.
        void KillAll();
        void Reset();
    } static_image;
    // static sites of target_desc, relinked to target_code_ptr (nullptr: unlinked)
    void PatchStaticSites(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    void PatchSite(PatchInformation::Kind kind, CodePtr location, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr, s32 stub = 0);
    // x86Sim: links a REL32 site, or sends it to its stub (nullptr, or out of reach)
    static void WriteRel32(CodePtr site, CodePtr target_code_ptr, s32 stub);
    /// ... whose displacement, which means nothing, is an int3: as that ends a block whose jump may come back (A64EmitX64::RunsIntoNext)
    static constexpr std::array<u8, 5> kNop5{0x0F, 0x1F, 0x44, 0x00, 0xCC};
    /// Whether the five bytes of a jump at `opcode` are within 8 aligned ones
    static constexpr bool IsWithin8(u64 opcode) { return (opcode & 7) <= 3; }
};

}  // namespace Dynarmic::Backend::X64
