/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/vma_name.h"
#include <bit>
#include <cerrno>
#include <dirent.h>
#include <dlfcn.h>
#include <link.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ctime>
#include <sys/mman.h>
#include <thread>
#include <signal.h>
#include <sys/file.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/personality.h>
#include <malloc.h>
#include <fcntl.h>
#include "dynarmic/backend/x64/a64_emit_x64.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <span>
#include <string>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/integer_of_size.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/common/crypto/qarma.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

// x86sim: how far a block translated ahead of time (a jitcache file's or the static image's) is taken to reach. Those
// files keep a block's guest start, not its length, so an invalidation of [first, last] used to drop only the blocks
// that start in it: code written into the middle of a cached block (a patch of the runtime's own code, e.g.
// libsimshim's) kept running its old translation. A block runs to its first branch; 4 KB (1024 instructions) covers
// what compiled code has between branches. Too long only costs a retranslation of a neighbouring cached block, on
// the rare write into cached code; JIT-translated blocks keep their exact ranges.
constexpr u64 kCachedBlockReach = 4096;

using namespace Xbyak::util;

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block)
        : EmitContext(reg_alloc, block), conf(conf) {
    // Any HostCall in this block marks it non-persistable (absolute host fn/this embeds).
    reg_alloc.SetHostCallFlag(&has_host_call);
    nan_traps = conf.nan_traps && !FPCR().DN();
}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

static size_t g_fd_entries = 0x40000;
static u64 g_tagged_lo = 0, g_tagged_hi = 0;

void SetTaggedCode(u64 lo, u64 hi) {
    g_tagged_lo = lo;
    g_tagged_hi = hi;
}

void SetFastDispatchEntries(size_t n) {
    if (n >= 0x1000 && n <= 0x100000 && (n & (n - 1)) == 0) {
        g_fd_entries = n;
    }
}

A64EmitX64::FastDispatchStorage::FastDispatchStorage(BlockOfCode& code) : size(g_fd_entries) {
    const size_t bytes = Bytes();
    ASSERT(bytes <= BlockOfCode::kRoomAfterCode);
    void* p = code.RoomAfterCode();
    mapped = p == nullptr;
    if (mapped) {
        const u64 hint = (reinterpret_cast<u64>(code.getCode()) + code.GetTotalCodeSize() + 0x10000 + 0xFFFF) & ~u64(0xFFFF);
        p = mmap(reinterpret_cast<void*>(hint), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == MAP_FAILED) {
            p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        }
    }
    ASSERT(p != MAP_FAILED);
    NameVma(p, bytes, "a64:fastdispatch");
    data = static_cast<FastDispatchEntry*>(p);
}

A64EmitX64::FastDispatchStorage::~FastDispatchStorage() {
    if (mapped) {
        munmap(data, Bytes());
    }
}

A64EmitX64::A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface)
        : EmitX64(code), conf(conf), jit_interface{jit_interface} {
    ASSERT_MSG(conf.pinned_regs.size() <= A64::PinnedRegisters::kCalleeSaved || (conf.shared_translations && FastmemUnchecked(conf)), "too many pinned registers for this configuration");
    conf.pinned_regs.ForEach([](int guest, int) { ASSERT_MSG(guest != 32, "NZCV: a register that C++ keeps"); }, A64::PinnedRegisters::kCalleeSaved);
    keeps_lookup_tables = !conf.only_translates;
    if (!FastDispatchGrows()) {
        fast_dispatch_entries = fast_dispatch_table.size;  // the emitted code fills it, and counts nothing
    }
    GenMemory128Accessors();
    GenPinnedRoutines();
    GenFastmemFallbacks();
    GenFoldedFixups();
    GenTerminalHandlers();
    code.PreludeComplete();
    ClearFastDispatchTable();

    exception_handler.SetFastmemCallback([this](u64 rip_) {
        std::unique_lock lock{shared_mutex, std::defer_lock};
        if (this->conf.shared_translations) {
            lock.lock();
        }
        OnFastmemFault(rip_);
        return FastmemCallback(rip_);
    });
    if (conf.nan_traps) {
        exception_handler.SetNaNTrapCallback([this](u64 rip) {
            std::unique_lock lock{shared_mutex, std::defer_lock};
            if (this->conf.shared_translations) {
                lock.lock();
            }
            if ((fault_sites.size() < 65536 || fault_sites.count(rip)) && ++fault_sites[rip] == kTestAfterTraps) {
                TranslateAgain(rip, nan_test_blocks);
            }
        });
    }
}

// x86Sim RAM 3: unchecked fastmem faults on an address above 47 bits (Swift's tagged _StringObject pointers,
// Darwin's top-byte tags). A site that keeps faulting (a few hot Swift string accessors) is not worth a signal per
// access: after kCheckAfterFaults its block is invalidated and retranslated to drop the tags itself (checked_blocks).
// Runs in the SIGSEGV handler with the emitter lock held, like dynarmic's recompile_on_fastmem_failure; the faulting
// thread returns into the old code, which stays in the cache (invalidation only unlinks).
void A64EmitX64::OnFastmemFault(u64 rip) {
    fastmem_faults++;
    if (fault_sites.size() >= 65536 && !fault_sites.count(rip)) {
        return;
    }
    if (++fault_sites[rip] == kCheckAfterFaults && FastmemUnchecked(conf)) {
        TranslateAgain(rip, checked_blocks);
    }
}

// Translates the block that rip is in again when it runs next, as one of `blocks`
void A64EmitX64::TranslateAgain(u64 rip, tsl::robin_set<u64>& blocks) {
    const std::optional<u64> loc = BlockContaining(rip);
    if (!loc || (conf.inline_objc_msgsend && A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC() == conf.inline_objc_msgsend)) {
        return;
    }
    if (const auto head = A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.LoopHead()) {  // the check needs a register, and what is in there
        if (plain_loops.insert(*head).second) {
            InvalidateCacheRanges(boost::icl::interval_set<u64>{boost::icl::discrete_interval<u64>::closed(*head, *head + 3)});
            if (shared_invalidate_gen) {
                ++*shared_invalidate_gen;
            }
        }
        return;
    }
    if (!blocks.insert(*loc).second) {
        return;
    }
    checked_retranslations++;
    if (static const bool log = std::getenv("X86SIM_A64_CHECKLOG") != nullptr; log) {
        std::fprintf(stderr, "dynarmic: site %#llx faulted %llu times: block %#llx retranslated with a check\n",
                     (unsigned long long)rip, (unsigned long long)fault_sites[rip], (unsigned long long)A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC());
    }
    const auto joined = JoinedBefore(IR::LocationDescriptor{*loc});  // (before the unlinking, which has a jump again where a nop was)
    InvalidateBasicBlocks({IR::LocationDescriptor{*loc}});
    for (const auto& before : joined) {
        InvalidateBasicBlocks({before});
    }
    if (shared_invalidate_gen) {
        ++*shared_invalidate_gen;
    }
}

std::optional<u64> A64EmitX64::BlockContaining(u64 rip) {
    for (const auto& [l, bd] : block_descriptors) {
        const u64 e = reinterpret_cast<u64>(bd.entrypoint);
        if (rip >= e && rip < e + bd.size) {
            return l.Value();
        }
    }
    if (static_image.active && rip >= reinterpret_cast<u64>(static_image.code_begin)) {
        return StaticImageBlockAt(rip - reinterpret_cast<u64>(static_image.code_begin));
    }
    return std::nullopt;
}

std::vector<A64EmitX64::StaticGroup> A64EmitX64::BuildStaticGroups() const {
    std::vector<StaticGroup> groups(StaticGroupCount(), StaticGroup{~0u, 0});
    for (size_t i = 0; i < static_image.n_blocks; i++) {
        const auto& b = static_image.blocks[i];
        auto& g = groups[i / kStaticGroup];
        g.lo = std::min(g.lo, b.off);
        g.hi = std::max(g.hi, static_cast<u32>(std::min<u64>(u64(b.off) + b.size, 0xFFFFFFFFu)));
    }
    return groups;
}

// The live block of the image whose code starts at off
std::optional<u64> A64EmitX64::StaticImageBlockStartingAt(u64 off) {
    if (!static_groups) {
        own_groups = BuildStaticGroups();
        static_groups = own_groups.data();
    }
    for (size_t g = 0; g < StaticGroupCount(); g++) {
        if (off < static_groups[g].lo || off >= static_groups[g].hi) {
            continue;
        }
        for (size_t i = g * kStaticGroup; i < std::min(static_image.n_blocks, (g + 1) * kStaticGroup); i++) {
            if (static_image.blocks[i].off == off && !static_image.Dead(i)) {
                return static_image.blocks[i].desc;
            }
        }
    }
    return std::nullopt;
}

// Perf 1d: see static_groups. Same answer as a scan of every block in order (the first live block containing off,
// in the blocks' order), so groups are visited in order too.
std::optional<u64> A64EmitX64::StaticImageBlockAt(u64 off) {
    const auto i = StaticImageIndexAt(off, false);
    return i ? std::optional{static_image.blocks[*i].desc} : std::nullopt;
}

std::optional<size_t> A64EmitX64::StaticImageIndexAt(u64 off, bool dead_too) {
    const size_t n = static_image.n_blocks;
    if (!static_groups) {
        own_groups = BuildStaticGroups();
        static_groups = own_groups.data();
    }
    for (size_t g = 0; g < StaticGroupCount(); g++) {
        if (off < static_groups[g].lo || off >= static_groups[g].hi) {
            continue;
        }
        for (size_t i = g * kStaticGroup; i < std::min(n, (g + 1) * kStaticGroup); i++) {
            const auto& b = static_image.blocks[i];
            if (off >= b.off && off < u64(b.off) + b.size && (dead_too || !static_image.Dead(i))) {
                return i;
            }
        }
    }
    return std::nullopt;
}

A64EmitX64::~A64EmitX64() = default;

namespace {
// x86Sim Speed 18: direct successors of a block (static AOT discovery follows them).
void CollectSuccessors(const IR::Terminal& t, std::vector<u64>& out) {
    if (const auto* lb = boost::get<IR::Term::LinkBlock>(&t)) {
        out.push_back(lb->next.Value());
    } else if (const auto* lf = boost::get<IR::Term::LinkBlockFast>(&t)) {
        out.push_back(lf->next.Value());
    } else if (const auto* in = boost::get<IR::Term::Interpret>(&t)) {
        out.push_back(in->next.Value());
    } else if (const auto* i = boost::get<IR::Term::If>(&t)) {
        CollectSuccessors(i->then_, out);
        CollectSuccessors(i->else_, out);
    } else if (const auto* c = boost::get<IR::Term::CheckBit>(&t)) {
        CollectSuccessors(c->then_, out);
        CollectSuccessors(c->else_, out);
    } else if (const auto* h = boost::get<IR::Term::CheckHalt>(&t)) {
        CollectSuccessors(h->else_, out);
    }
}
}  // namespace

// x86Sim (measurement, X86SIM_A64_BLOCKCOUNT=1): every translated block counts its executions (a prologue increment),
// for the histogram of how often translated blocks run (BlockCountHistogram): is translating cold code worth it?
namespace {
constexpr u32 kBcMax = 1u << 23;
const bool g_bc_on = std::getenv("X86SIM_A64_BLOCKCOUNT") != nullptr;
u32* g_bc_counts = nullptr;
u16* g_bc_insns = nullptr;
std::atomic<u32> g_bc_n{0};
}  // namespace

std::string A64EmitX64::BlockCountHistogram() {
    if (!g_bc_on || !g_bc_counts) return {};
    const u32 n = std::min(g_bc_n.load(), kBcMax);
    static const u64 edges[] = {1, 2, 4, 8, 16, 64, 1024, ~0ull};
    u64 blocks[8] = {}, insns[8] = {};
    for (u32 i = 0; i < n; i++) {
        const u64 c = __atomic_load_n(&g_bc_counts[i], __ATOMIC_RELAXED);
        size_t b = 0;
        while (c > edges[b]) b++;
        blocks[b]++;
        insns[b] += g_bc_insns[i];
    }
    std::string s = "blockcount (executions <= N: blocks/guest insns):";
    char buf[64];
    for (size_t b = 0; b < 8; b++) {
        std::snprintf(buf, sizeof buf, " %s%llu: %llu/%llu", b == 7 ? ">" : "<=", (unsigned long long)(b == 7 ? 1024 : edges[b]),
                      (unsigned long long)blocks[b], (unsigned long long)insns[b]);
        s += buf;
    }
    return s;
}

static bool IsOrderedAccess(IR::AccType t) {
    return t == IR::AccType::ORDERED || t == IR::AccType::ORDEREDRW || t == IR::AccType::LIMITEDORDERED;
}

// Instructions that only move values, or add with an lea: the host flags survive them (while RegAlloc::preserve_flags is set). So do
// plain loads and stores: the fallback of one that faults keeps them (GenFastmemFallbacks).
bool A64EmitX64::KeepsHostFlags(const A64EmitContext& ctx, const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::A64ReadMemory64:
        return ctx.folds_addresses && !IsOrderedAccess(inst.GetArg(2).GetAccType());
    case IR::Opcode::A64WriteMemory8:
    case IR::Opcode::A64WriteMemory16:
    case IR::Opcode::A64WriteMemory32:
    case IR::Opcode::A64WriteMemory64:
    case IR::Opcode::A64WriteMemory128:
        return ctx.folds_addresses && !IsOrderedAccess(inst.GetArg(3).GetAccType());
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendByteToLong:
    case IR::Opcode::ZeroExtendHalfToLong:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::LeastSignificantByte:
    case IR::Opcode::LeastSignificantHalf:
    case IR::Opcode::Not32:
    case IR::Opcode::Not64:
    case IR::Opcode::A64SetQ:
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64GetSP:
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
    case IR::Opcode::A64SetW:
    case IR::Opcode::A64SetX:
    case IR::Opcode::A64SetSP:
    case IR::Opcode::Identity:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::ZeroExtendWordToLong:
        return true;
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
        return !inst.HasAssociatedPseudoOperation() && inst.GetArg(2).IsImmediate() && !inst.GetArg(2).GetU1();
    default:
        return false;
    }
}

// What the register allocator works with, by `pins` and in a loop with a map of its own by that
A64EmitX64::Registers A64EmitX64::RegistersFor(const LoopMap* map) const {
    Registers r;
    r.gprs = any_gpr;
    r.xmms = any_xmm;
    if (conf.page_table) {
        std::erase(r.gprs, HostLoc::R14);
    }
    if (conf.fastmem_pointer && !FastmemUnchecked(conf)) {
        std::erase(r.gprs, HostLoc::R13);
    }
    pins.ForEach([&](int guest, int host) {
        std::erase(r.gprs, static_cast<HostLoc>(host));
        if (guest <= 31) {
            r.pinned.push_back({static_cast<HostLoc>(host), static_cast<s32>(GuestRegOffset(guest))});
            r.pinned_guest_regs |= 1u << guest;
        }
    });
    for (int i = 0; map && i < 16; i++) {
        if (const int vec = map->v[static_cast<size_t>(i)]; vec != LoopMap::kNoVec) {
            r.pinned.push_back({HostLocXmmIdx(i), static_cast<s32>(JSO(vec) + 16 * vec)});
            std::erase(r.xmms, HostLocXmmIdx(i));
        }
    }
    return r;
}

A64EmitX64::BlockDescriptor A64EmitX64::Emit(IR::Block& block, const LoopMap* map) {
    loop = map;
    in_loop = A64::LocationDescriptor{block.Location()}.LoopHead().has_value() && map;
    if (in_loop) {
        pins = map->x;
    }
    SCOPE_EXIT {
        loop = nullptr;
        in_loop = false;
        pins = conf.pinned_regs;
    };
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }
    if (aot_successors) {
        std::vector<u64> next;
        CollectSuccessors(block.TerminalRef(), next);
        for (const auto& inst : block) {
            if (inst.GetOpcode() == IR::Opcode::PushRSB && inst.GetArg(0).IsImmediate()) {
                next.push_back(inst.GetArg(0).GetU64());
            }
            // x86Sim: side exits' targets
            if (inst.GetOpcode() == IR::Opcode::A64SideExitIf) {
                next.push_back(inst.GetArg(1).GetU64());
            } else if (inst.GetOpcode() == IR::Opcode::A64SideExitIfBit) {
                next.push_back(inst.GetArg(2).GetU64());
            }
        }
        // the blocks of a loop with a map of its own come with the one that goes into it
        std::copy_if(next.begin(), next.end(), std::back_inserter(*aot_successors), [](u64 d) { return !A64::LocationDescriptor{IR::LocationDescriptor{d}}.LoopHead(); });
    }

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    const Registers own = in_loop ? RegistersFor(map) : Registers{};
    const Registers& registers = in_loop ? own : registers_outside;
    RegAlloc reg_alloc{code, registers.gprs, registers.xmms, registers.pinned, locations};
    if (const auto p = PinnedHost(32)) {
        nzcv_pinned = p->cvt32();
    }
    A64EmitContext ctx{conf, reg_alloc, block};
    ctx.pinned_guest_regs = registers.pinned_guest_regs;
    const u64 first_pc = A64::LocationDescriptor{block.Location()}.PC();
    ctx.drops_tags = (first_pc >= g_tagged_lo && first_pc < g_tagged_hi) || (!checked_blocks.empty() && checked_blocks.count(block.Location().Value()));
    const bool masks_traps = ctx.nan_traps && !nan_test_blocks.empty() && nan_test_blocks.count(block.Location().Value());
    if (masks_traps) {
        ctx.nan_traps = false;
    }
    FindComputedAtUse(ctx);
    FoldAddresses(ctx);
    FindPairMoves(ctx);
    flag_lookahead.clear();
    if (map) {
        flag_lookahead.emplace_back(map->head, map->end);
    }
    zeros_from.fill(128);
    x30_stored.reset();
    if (code.HostCallStack() && !ctx.IsSingleStep() && !conf.very_verbose_debugging_output) {
        FindUnreadFlags(ctx);
    }
    code.SetCallFlag(&ctx.has_host_call);
    SCOPE_EXIT {
        code.SetCallFlag(nullptr);
    };

    // Start emitting.
    // x86Sim Load 1: block entries are not aligned (were 16 bytes, then 4). With the two guard int3s a block's tail padding
    // averaged ~10 bytes: ~10% of the AOT image, whose slab cannot hold the whole hot set, and of every hot code line.
    const bool enters_loop = loop && !in_loop;  // (it comes after its loop, so nothing can run into it)
    const std::optional<FinalJump> joined = !enters_loop && JoinFinalJump(block) ? final_jump : std::nullopt;
    final_jump.reset();
    emitting = block.Location();
    const u8* const entrypoint = code.getCurr();
    if (g_bc_on && !ctx.IsSingleStep()) {
        if (!g_bc_counts) {
            g_bc_counts = static_cast<u32*>(std::calloc(kBcMax, sizeof(u32)));
            g_bc_insns = static_cast<u16*>(std::calloc(kBcMax, sizeof(u16)));
        }
        const u32 i = g_bc_n.fetch_add(1);
        if (i < kBcMax) {
            g_bc_insns[i] = static_cast<u16>(std::min<size_t>(block.CycleCount(), 65535));
            code.push(rax);
            code.mov(rax, reinterpret_cast<u64>(&g_bc_counts[i]));
            code.inc(dword[rax]);
            code.pop(rax);
        }
    }

    ASSERT(block.GetCondition() == IR::Cond::AL);

    host_flags_hold_nzcv = false;
    host_cf_is_check_bit = false;
    flags_of_result = nullptr;
    IR::Inst* prev_inst = nullptr;
    IR::Inst* prev_prev_inst = nullptr;
    // x86Sim: the block ends in a CheckBit terminal right after its last instruction (nothing emitted in between)
    const bool ends_in_check_bit = boost::get<IR::Term::CheckBit>(&block.TerminalRef()) != nullptr && !conf.enable_cycle_counting &&
                                   !conf.very_verbose_debugging_output;
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;
        const IR::Opcode op = inst->GetOpcode();

        // x86Sim Perf 21: SetNZCV of GetNZCVFromOp(op) right after op and its pseudo-op leaves the host flags = NZCV
        bool flags_after = false;
        if (inst->GetOpcode() == IR::Opcode::A64SetNZCV && !inst->GetArg(0).IsImmediate()) {
            IR::Inst* nz = inst->GetArg(0).GetInst();
            flags_after = nz->GetOpcode() == IR::Opcode::GetNZCVFromOp && nz == prev_inst && !nz->GetArg(0).IsImmediate() &&
                          nz->GetArg(0).GetInst() == prev_prev_inst;
        }
        const auto flags_only = op == IR::Opcode::A64SetNZCV ? ctx.FlagsOnly(inst) : std::nullopt;
        flags_after |= flags_only.has_value();
        // x86Sim: a side exit or a conditional select right after the SetNZCV of Perf 21 (or after instructions that
        // only move registers since) uses the host flags. Those moves keep them: the register allocator loads
        // immediates with mov meanwhile (RegAlloc::preserve_flags).
        const bool flags_before = host_flags_hold_nzcv;
        const bool select = op == IR::Opcode::ConditionalSelect32 || op == IR::Opcode::ConditionalSelect64 || op == IR::Opcode::ConditionalSelectNZCV;
        const bool conditional_compare = ctx.ConditionalCompareOf(inst) != nullptr;
        ASSERT(!conditional_compare || flags_before);
        const bool keeps_flags = select ? HostCC(inst->GetArg(0).GetCond(), host_flags_kind) >= 0 : conditional_compare || (flags_before && KeepsHostFlags(ctx, *inst));
        host_flags_hold_nzcv = flags_before && (op == IR::Opcode::A64SideExitIf || select || keeps_flags);
        ctx.reg_alloc.preserve_flags = flags_before && keeps_flags;
        // x86Sim Perf 22: SetCheckBit(IsZero(x)) right after the IsZero: its test left ZF = the bit (TestBit: CF)
        const bool check_of_prev = op == IR::Opcode::A64SetCheckBit && !inst->GetArg(0).IsImmediate() && inst->GetArg(0).GetInst() == prev_inst;
        const bool zf_after = check_of_prev && (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64);
        const bool cf_after = check_of_prev && prev_inst->GetOpcode() == IR::Opcode::TestBit;
        // x86Sim: ... and when that SetCheckBit is the last instruction before a CheckBit terminal, the IsZero / TestBit
        // sets the flag only and the SetCheckBit stores nothing (EmitX64::check_bit_flag_only)
        {
            auto next = std::next(iter);
            const bool before_pc = op == IR::Opcode::IsZero64 && next != block.end() && next->GetOpcode() == IR::Opcode::A64SetPC && OnlyBeforeCheckBit(ctx, &*next);
            if (before_pc) {
                ++next;
            }
            if (op == IR::Opcode::IsZero32 || op == IR::Opcode::IsZero64 || op == IR::Opcode::TestBit) {
                check_bit_flag_only = ends_in_check_bit && inst->UseCount() == 1 && next != block.end() && std::next(next) == block.end() &&
                                      next->GetOpcode() == IR::Opcode::A64SetCheckBit && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == inst;
                guarded_link = before_pc && check_bit_flag_only;
            } else if (op == IR::Opcode::A64SetCheckBit) {
                check_bit_flag_only = ends_in_check_bit && (zf_after || cf_after) && next == block.end();
            } else {
                check_bit_flag_only = false;
            }
        }
        host_zf_is_check_bit = false;
        host_cf_is_check_bit = false;
        // x86Sim: ... and a bit side exit of the IsZero right before it: ZF is the bit
        side_exit_zf_is_bit = inst->GetOpcode() == IR::Opcode::A64SideExitIfBit && !inst->GetArg(0).IsImmediate() &&
                              prev_inst && inst->GetArg(0).GetInst() == prev_inst &&
                              (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64);

        if (op == IR::Opcode::ZeroExtendWordToLong && inst->UseCount() == 1) {
            const auto next = std::next(iter);
            if (next != block.end() && next->GetOpcode() == IR::Opcode::TestBit && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == inst && next->GetArg(1).GetU8() < 32) {
                ctx.tested_word = inst;
            }
        }

        reg_alloc.result_hint = ResultHint(block, iter);
        reg_alloc.SetPosition(block, *inst);

        // The host flags of a result last as long as what follows only moves values, which it does without xor then
        if (flags_of_result) {
            const bool reads_them = (op == IR::Opcode::IsZero32 || op == IR::Opcode::IsZero64 || op == IR::Opcode::GetNZCVFromOp) && HostFlagsAreOf(inst->GetArg(0));
            if (reads_them || KeepsHostFlags(ctx, *inst)) {
                ctx.reg_alloc.preserve_flags = true;
            } else {
                flags_of_result = nullptr;
            }
        }
        const IR::Inst* const had_flags_of = flags_of_result;
        // Another reader of the stored flags soon after this select: it finds them in the host's
        load_all_flags = select && !flags_before && [&] {
            auto next = std::next(iter);
            for (int far = 0; far < 6 && next != block.end(); far++, ++next) {
                const IR::Opcode o = next->GetOpcode();
                if (o == IR::Opcode::ConditionalSelect32 || o == IR::Opcode::ConditionalSelect64) {
                    return true;
                }
                if (!KeepsHostFlags(ctx, *next)) {
                    return false;
                }
            }
            return false;
        }();

        const bool masks = masks_traps && op >= IR::Opcode::FPAbs16 && op <= IR::Opcode::FPVectorToUnsignedFixed64;
        if (masks) {
            code.EnterStandardASIMD();
        }

        // Call the relevant Emit* member function.
        if (!flags_before && EmitInPlace(ctx, iter)) {
            flags_of_result = nullptr;  // its instruction sets them, also for an add that KeepsHostFlags (as an lea)
        } else switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)            \
    case IR::Opcode::name:                 \
        A64EmitX64::Emit##name(ctx, inst); \
        break;
#define A32OPC(...)
#define A64OPC(name, type, ...)               \
    case IR::Opcode::A64##name:               \
        A64EmitX64::EmitA64##name(ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

        default:
            ASSERT_MSG(false, "Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        if (masks) {
            code.LeaveStandardASIMD();
        }
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.preserve_flags = false;
        check_bit_flag_only = false;
        if (flags_of_result && flags_of_result == had_flags_of && !KeepsHostFlags(ctx, *inst)) {
            flags_of_result = nullptr;  // neither its own nor kept
        }
        host_flags_hold_nzcv = flags_after || (flags_before && keeps_flags) || load_all_flags;
        if (flags_after || load_all_flags) {
            host_flags_kind = flags_only.value_or(HostFlags::Sub);
        }
        host_zf_is_check_bit = zf_after;
        host_cf_is_check_bit = cf_after;
        if (!pc_in_reg || op != IR::Opcode::A64SetPC) {
            prev_prev_inst = prev_inst;
            prev_inst = inst;
        }

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(reg_alloc);
            host_flags_hold_nzcv = false;  // the dump's code changed the host flags
            host_zf_is_check_bit = false;
            host_cf_is_check_bit = false;
        }
    }

    reg_alloc.AssertNoMoreUses();

    if (conf.enable_cycle_counting) {
        EmitAddCycles(block.CycleCount());
        host_flags_hold_nzcv = false;  // its sub changed the host flags
        host_zf_is_check_bit = false;
        host_cf_is_check_bit = false;
    }
    block_sets_fpcr = std::any_of(block.begin(), block.end(), [](const IR::Inst& i) { return i.GetOpcode() == IR::Opcode::A64SetFPCR; });
    if (code.HostCallStack() && block_sets_fpcr) {
        code.ResetCallStack();  // the return sites pushed so far go on with the old FPCR
    }
    if (pending_call) {
        const auto call = [&] { EmitCallTerminal(block.TerminalRef(), ctx.Location().SetSingleStepping(false), ctx.IsSingleStep()); };
        if (!LeavesLoop(call)) {
            call();
        }
        pending_call.reset();
    } else {
        EmitX64::EmitTerminal(block.TerminalRef(), ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    }
    block_sets_fpcr = true;
    pc_in_reg.reset();
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    code.int3();

    for (auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    if (!ctx.deferred_emits.empty()) {
        code.int3();  // Load 1: the guard after deferred code only when there is some (one int3 already ends the terminal)
    }
    if (!exits.empty()) {
        for (auto& exit : exits) {
            exit();
        }
        exits.clear();
        code.int3();
        final_jump.reset();  // the last jump is one of these
    }
    if (in_loop) {
        EmitLoopRoutines();
        loop_code[reinterpret_cast<u64>(entrypoint)] = static_cast<u32>(code.getCurr() - entrypoint);
    }

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);

    if (final_jump && final_jump->site + 5 != code.getCurr<const u8*>()) {  // (the int3 after it)
        final_jump.reset();
    }
    if (!terminal_links.empty() || !terminal_cold.empty()) {
        ASSERT(!terminal_links.empty());  // ColdCode finds the rest by them
        code.BeginCold((terminal_links.size() + terminal_cold.size()) * (loop ? 600 : 48));  // (that has EmitLeaveLoop and EmitEnterLoop)
        for (const LinkStub& link : terminal_links) {
            EmitLinkStub(link);
        }
        for (const auto& cold : terminal_cold) {
            cold();
        }
        code.int3();
        code.EndCold();
        terminal_links.clear();
        terminal_cold.clear();
    }

    const A64::LocationDescriptor descriptor{block.Location()};
    const A64::LocationDescriptor end_location{block.EndLocation()};

    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), end_location.PC() - 1);
    AddBlockRange(range, descriptor);
    std::vector<u64> far_pages;
    for (const auto& [lo, hi] : flag_lookahead) {
        if (lo < descriptor.PC() || hi > end_location.PC()) {
            AddBlockRange(boost::icl::discrete_interval<u64>::closed(lo, hi - 1), descriptor);
        }
        if (lo < descriptor.PC() || hi > descriptor.PC() + kCachedBlockReach) {
            for (u64 page = lo >> 12; page <= (hi - 1) >> 12; page++) {
                far_pages.push_back(page << 12);
            }
        }
    }

    auto bd = RegisterBlock(descriptor, entrypoint, size);
    // A loop with a map of its own: the block that goes into it is no use without the loop's first one, and worse: the dispatcher, where
    // a missing one leads, finds blocks by the PC, and that is where it came from.
    const auto first_of_loop = enters_loop ? block_descriptors.find(IR::LocationDescriptor{descriptor.InLoop(descriptor.PC())}) : block_descriptors.end();
    const bool has_loop = !enters_loop || (first_of_loop != block_descriptors.end() && first_of_loop->second.persistable);
    // Track persistable blocks (no host calls; PC filter applied at save time).
    // (an image keeps no guest length and takes a block to reach kCachedBlockReach bytes: a longer one is not saved)
    if (!ctx.has_host_call && !ctx.IsSingleStep() && has_loop && end_location.PC() - descriptor.PC() <= kCachedBlockReach) {
        block_descriptors.find(descriptor).value().persistable = 1;
        bd.persistable = 1;
        if (far_pages.empty()) {
            flag_pages.erase(block.Location().Value());
        } else {
            std::sort(far_pages.begin(), far_pages.end());
            far_pages.erase(std::unique(far_pages.begin(), far_pages.end()), far_pages.end());
            flag_pages[block.Location().Value()] = std::move(far_pages);
        }
    } else if (joined) {
        RestoreFinalJump(*joined);  // this block won't be in the image, and the jump is in its code now
        InvalidateBasicBlocks({descriptor});
        final_jump.reset();
    }
    if (final_jump) {
        final_jump->chain_pc = joined && bd.persistable ? joined->chain_pc : descriptor.PC();
        if (aot_successors) {
            aot_successors->push_back(final_jump->target.Value());  // last: the builder goes on with it
        }
    }
    return bd;
}

// Instructions that compute a value and do nothing else: no fault, no call into C++, no guest register.
static bool OnlyComputes(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64:
    case IR::Opcode::Mul32:
    case IR::Opcode::Mul64:
    case IR::Opcode::And32:
    case IR::Opcode::And64:
    case IR::Opcode::AndNot32:
    case IR::Opcode::AndNot64:
    case IR::Opcode::Or32:
    case IR::Opcode::Or64:
    case IR::Opcode::Eor32:
    case IR::Opcode::Eor64:
    case IR::Opcode::Not32:
    case IR::Opcode::Not64:
    case IR::Opcode::LogicalShiftLeft32:
    case IR::Opcode::LogicalShiftLeft64:
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::LogicalShiftRight64:
    case IR::Opcode::ArithmeticShiftRight32:
    case IR::Opcode::ArithmeticShiftRight64:
    case IR::Opcode::LogicalShiftLeftMasked32:
    case IR::Opcode::LogicalShiftLeftMasked64:
    case IR::Opcode::LogicalShiftRightMasked32:
    case IR::Opcode::LogicalShiftRightMasked64:
    case IR::Opcode::RotateRight32:
    case IR::Opcode::RotateRight64:
    case IR::Opcode::CountLeadingZeros32:
    case IR::Opcode::CountLeadingZeros64:
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::LeastSignificantByte:
    case IR::Opcode::LeastSignificantHalf:
    case IR::Opcode::MostSignificantWord:
    case IR::Opcode::ExtractRegister32:
    case IR::Opcode::ExtractRegister64:
    case IR::Opcode::ByteReverseWord:
    case IR::Opcode::ByteReverseDual:
    case IR::Opcode::VectorGetElement64:
        return true;
    default:
        return false;
    }
}

// add, sub, and, orr, eor of a guest register without a host register into the same one: the instruction does it in memory. Changes the
// host flags. The SetX after it is done too then.
bool A64EmitX64::EmitInPlace(A64EmitContext& ctx, IR::Block::iterator it) {
    IR::Inst* const inst = &*it;
    const IR::Opcode op = inst->GetOpcode();
    // and of a W register: the bits of the constant leave zeros in the upper half
    const bool and_word = op == IR::Opcode::And32 && inst->GetArg(1).IsImmediate() && static_cast<s32>(inst->GetArg(1).GetU32()) >= 0;
    if (op != IR::Opcode::Add64 && op != IR::Opcode::Sub64 && op != IR::Opcode::And64 && op != IR::Opcode::Or64 && op != IR::Opcode::Eor64 && !and_word) {
        return false;
    }
    // adds and subs: the flags, and their SetNZCV, come before the SetX
    IR::Inst* const flags = inst->HasAssociatedPseudoOperation() ? inst->GetAssociatedPseudoOperation(IR::Opcode::GetNZCVFromOp) : nullptr;
    if (inst->HasAssociatedPseudoOperation() && !(flags && inst->UseCount() == 2 && (op == IR::Opcode::Add64 || op == IR::Opcode::Sub64) && &*std::next(it) == flags)) {
        return false;
    }
    if (inst->UseCount() != (flags ? 2 : 1) || ctx.ComputedAtUse(IR::Value{inst}) || ctx.ComputedAtUse(inst->GetArg(1)) || ctx.IsFoldedAdd(inst)) {
        return false;
    }
    if ((op == IR::Opcode::Add64 || op == IR::Opcode::Sub64) && !(inst->GetArg(2).IsImmediate() && inst->GetArg(2).GetU1() == (op == IR::Opcode::Sub64))) {
        return false;
    }
    auto next = std::next(it);
    if (flags) {
        ++next;
        if (next == ctx.block.end() || next->GetOpcode() != IR::Opcode::A64SetNZCV || next->GetArg(0).IsImmediate() || next->GetArg(0).GetInst() != flags || flags->UseCount() != 1) {
            return false;
        }
        ++next;
    }
    if (next == ctx.block.end() || next->GetOpcode() != (and_word ? IR::Opcode::A64SetW : IR::Opcode::A64SetX) || next->GetArg(1).IsImmediate() || next->GetArg(1).GetInst() != inst) {
        return false;
    }
    const size_t guest = static_cast<size_t>(next->GetArg(0).GetA64RegRef());
    const auto is_old_value = [&](const IR::Value& v) { return !v.IsImmediate() && v.GetInst()->UseCount() == 1 && ctx.reg_alloc.IsStoredIn(v.GetInst(), guest); };
    size_t other = 1;
    if (!is_old_value(inst->GetArg(0))) {
        if (op == IR::Opcode::Sub64 || !is_old_value(inst->GetArg(1))) {
            return false;
        }
        other = 0;
    }
    if (const IR::Value v = inst->GetArg(other); v.IsImmediate() && v.GetImmediateAsS64() != static_cast<s32>(v.GetImmediateAsS64())) {
        return false;
    }
    const bool saves_flags = flags && !ctx.FlagsOnly(flags);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (saves_flags) {
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    }
    ctx.reg_alloc.ForgetHome(guest);
    const auto to = qword[r15 + GuestRegOffset(static_cast<int>(guest))];
    const auto emit = [&](const auto& value) {
        switch (op) {
        case IR::Opcode::Add64: code.add(to, value); break;
        case IR::Opcode::Sub64: code.sub(to, value); break;
        case IR::Opcode::And32:
        case IR::Opcode::And64: code.and_(to, value); break;
        case IR::Opcode::Or64: code.or_(to, value); break;
        default: code.xor_(to, value); break;
        }
    };
    if (args[other].IsImmediate()) {
        emit(static_cast<u32>(args[other].GetImmediateS32()));
    } else {
        emit(ctx.reg_alloc.UseGpr(args[other]));
    }
    if (saves_flags) {
        if (op == IR::Opcode::Add64) {
            code.cmc();  // (A64JitState::cpsr_nzcv)
        }
        code.lahf();
        code.seto(code.al);
        ctx.reg_alloc.DefineValue(flags, rax);
    } else if (flags) {
        ctx.reg_alloc.DefineUnread(flags);
    }
    ctx.reg_alloc.DefineUnread(inst);
    set_in_place = &*next;
    return true;
}

// The host register of the pinned guest register that `it`'s result is written to soon, for operations that only compute and plain
// loads: between the two nothing sees the guest's registers (a load's own fault comes first) or uses this one.
std::optional<HostLoc> A64EmitX64::ResultHint(IR::Block& block, IR::Block::iterator it) const {
    if (in_loop) {
        if (const auto vec = VecHint(block, it)) {
            return vec;
        }
    }
    switch (it->GetOpcode()) {
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::A64ReadMemory64:
        if (!FastmemUnchecked(conf)) {
            return std::nullopt;
        }
        break;
    default:
        if (!OnlyComputes(it->GetOpcode())) {
            return std::nullopt;
        }
    }
    const auto home = [&]() -> std::optional<HostLoc> {
        const auto p = it->GetHome() < 32 ? PinnedHost(it->GetHome()) : std::nullopt;
        return p ? std::optional{static_cast<HostLoc>(p->getIdx())} : std::nullopt;
    };
    u32 used = 0;  // guest registers
    std::array<const IR::Inst*, 3> same{&*it};  // the value, and those that take over its register
    size_t n_same = 1;
    const auto is_same = [&](const IR::Value& v) { return !v.IsImmediate() && std::find(same.begin(), same.begin() + n_same, v.GetInst()) != same.begin() + n_same; };
    auto next = std::next(it);
    for (int far = 0; far < 8 && next != block.end(); far++, ++next) {
        const IR::Opcode op = next->GetOpcode();
        if ((op == IR::Opcode::ZeroExtendByteToWord || op == IR::Opcode::ZeroExtendHalfToWord || op == IR::Opcode::ZeroExtendByteToLong || op == IR::Opcode::ZeroExtendHalfToLong || op == IR::Opcode::ZeroExtendWordToLong ||
             op == IR::Opcode::LeastSignificantWord || op == IR::Opcode::Identity) && is_same(next->GetArg(0))) {
            if (n_same < same.size()) {
                same[n_same++] = &*next;
            }
            continue;
        }
        const bool set = op == IR::Opcode::A64SetX || op == IR::Opcode::A64SetW || op == IR::Opcode::A64SetSP;
        const bool get = op == IR::Opcode::A64GetX || op == IR::Opcode::A64GetW || op == IR::Opcode::A64GetSP;
        if (set || get) {
            const bool sp = op == IR::Opcode::A64SetSP || op == IR::Opcode::A64GetSP;
            const int guest = sp ? 31 : static_cast<int>(next->GetArg(0).GetA64RegRef());
            if (set && is_same(next->GetArg(sp ? 0 : 1))) {
                const auto p = PinnedHost(guest);
                if (p && ((used >> guest) & 1) == 0) {
                    return static_cast<HostLoc>(p->getIdx());
                }
            }
            used |= 1u << guest;
        } else if (op == IR::Opcode::A64GetS || op == IR::Opcode::A64GetD || op == IR::Opcode::A64GetQ) {
            continue;
        } else if (!OnlyComputes(op) && op != IR::Opcode::GetNZCVFromOp && op != IR::Opcode::A64SetNZCV && op != IR::Opcode::LeastSignificantWord && op != IR::Opcode::Identity) {
            return home();
        }
    }
    return home();
}

// Instructions on XMM registers alone
static bool OnlyComputesVec(IR::Opcode op) {
    return op >= IR::Opcode::VectorGetElement8 && op <= IR::Opcode::FPVectorToUnsignedFixed64;
}

// ... in a loop: the register that a vector register has there
std::optional<HostLoc> A64EmitX64::VecHint(IR::Block& block, IR::Block::iterator it) const {
    const IR::Opcode from = it->GetOpcode();
    const bool load = from == IR::Opcode::A64ReadMemory32 || from == IR::Opcode::A64ReadMemory64 || from == IR::Opcode::A64ReadMemory128;
    if (!load && !OnlyComputesVec(from) && from != IR::Opcode::ZeroExtendLongToQuad) {
        return std::nullopt;
    }
    const auto home = [&]() -> std::optional<HostLoc> {
        const auto p = it->GetHome() >= 32 && it->GetHome() != IR::Inst::kNoHome ? PinnedVec(static_cast<A64::Vec>(it->GetHome() - 32)) : std::nullopt;
        return p ? std::optional{HostLocXmmIdx(p->getIdx())} : std::nullopt;
    };
    const IR::Inst* same = &*it;
    u32 used = 0;
    auto next = std::next(it);
    for (int far = 0; far < 8 && next != block.end(); far++, ++next) {
        const IR::Opcode op = next->GetOpcode();
        const bool set = op == IR::Opcode::A64SetS || op == IR::Opcode::A64SetD || op == IR::Opcode::A64SetQ;
        if (set || op == IR::Opcode::A64GetS || op == IR::Opcode::A64GetD || op == IR::Opcode::A64GetQ) {
            const A64::Vec vec = next->GetArg(0).GetA64VecRef();
            if (set && !next->GetArg(1).IsImmediate() && next->GetArg(1).GetInst() == same) {
                const auto p = PinnedVec(vec);
                return p && (used >> static_cast<int>(vec) & 1) == 0 ? std::optional{HostLocXmmIdx(p->getIdx())} : home();
            }
            used |= u32(1) << static_cast<int>(vec);
        } else if ((op == IR::Opcode::ZeroExtendLongToQuad || op == IR::Opcode::VectorZeroUpper) && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == same) {
            same = &*next;
        } else if (!OnlyComputesVec(op) && !OnlyComputes(op) && op != IR::Opcode::A64GetX && op != IR::Opcode::A64GetW && op != IR::Opcode::A64SetX && op != IR::Opcode::A64SetW) {
            return home();
        }
    }
    return home();
}

// Lets `block` start where the final jump of the block emitted right before it is, when that jump goes to it. What makes the
// image forget blocks when guest code changes (InvalidateCacheRanges) takes every block that starts up to kCachedBlockReach
// before the change: all blocks that run into each other have to lie within that, in ascending order. Not after a call: what
// it calls may change the guest code after it, and only a jump there can be unlinked for the return. There, and in code that threads
// already run, the jump stays (false).
bool A64EmitX64::JoinFinalJump(const IR::Block& block) {
    const u64 pc = A64::LocationDescriptor{block.Location()}.PC();
    if (!final_jump || final_jump->target != block.Location() || final_jump->site + 5 != code.getCurr<const u8*>()) {
        return false;
    }
    const auto found = block_descriptors.find(final_jump->block);
    if (found == block_descriptors.end()) {
        return false;  // invalidated since
    }
    auto& before = found.value();
    if (!aot_successors || final_jump->after_call || final_jump->start[-1] == 0xCC ||
        pc <= A64::LocationDescriptor{final_jump->block}.PC() || A64::LocationDescriptor{block.EndLocation()}.PC() - final_jump->chain_pc > kCachedBlockReach) {
        // The jump stays, and is a nop once this block is there to run into (WriteRel32). This one starts where the int3 behind it was.
        code.SetCodePtr(final_jump->site + 4);
        before.size--;
        return false;
    }
    patch_information.DropLast(final_jump->target);
    patch_information.Add(final_jump->target, PatchInformation::JOINED, before.entrypoint,
                          static_cast<s32>(final_jump->site + final_jump->stub - static_cast<const u8*>(before.entrypoint)));
    before.size = static_cast<u32>(final_jump->start - static_cast<const u8*>(before.entrypoint));
    code.SetCodePtr(final_jump->start);
    return true;
}

// Moves the displacement of a link: a CS prefix, which jumps and calls ignore, where a nop would be an instruction more.
static constexpr u8 kLinkPadding = 0x2E;

void A64EmitX64::RestoreFinalJump(const FinalJump& jump) {
    ASSERT(code.getCurr<const u8*>() >= jump.site + 5);
    u8* p = const_cast<u8*>(jump.start);
    for (; p + 1 != jump.site; p++) {
        *p = kLinkPadding;
    }
    *p = 0xE9;
    WriteRel32(jump.site, nullptr, jump.stub);
    const_cast<u8*>(jump.site)[4] = 0xCC;
    auto& before = block_descriptors.find(jump.block).value();
    before.size = static_cast<u32>(jump.site + 5 - static_cast<const u8*>(before.entrypoint));
    patch_information.Add(jump.target, PatchInformation::REL32, jump.site, jump.stub);
}

// Every other block ends in an int3 (JoinFinalJump).
bool A64EmitX64::RunsIntoNext(const StaticImage::Block& b) const {
    return static_image.code_begin[b.off + b.size - 1] != 0xCC;
}

// The blocks of the image that run into `block`, nearest first.
std::vector<IR::LocationDescriptor> A64EmitX64::JoinedBefore(IR::LocationDescriptor block) {
    std::vector<IR::LocationDescriptor> before;
    size_t i = static_image.active ? static_image.Index(block.Value()) : 0;
    while (static_image.active && i < static_image.n_blocks && static_image.blocks[i].off != 0) {
        const auto b = StaticImageBlockAt(static_image.blocks[i].off - 1);
        if (!b || !RunsIntoNext(static_image.blocks[static_image.Index(*b)])) {
            break;
        }
        before.emplace_back(*b);
        i = static_image.Index(*b);
    }
    return before;
}

// x86Sim: hand-written objc_msgSend cache probe matching iOS 27.0 sim libobjcMsgSend
// (isa mask 0x7ffffffffffff8, cache at class+0x10, HIGH_16_BIG_ADDRS, bucket {imp^class, sel},
// post-index ldp #-16). One x86 block; hit → FastDispatch to IMP; miss → uncached; nil → LR.
A64EmitX64::BlockDescriptor A64EmitX64::EmitInlineObjCMsgSend(IR::LocationDescriptor location) {
    ASSERT(conf.inline_objc_msgsend != 0);
    ASSERT(conf.inline_objc_uncached != 0);

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    code.align();
    const u8* const entrypoint = code.getCurr();

    constexpr u64 kIsaMask = 0x7ffffffffffff8ull;
    constexpr u64 kCacheOffset = 0x10;

    const auto vec_off = [](size_t i) {
        // Each V register is 2×u64 in A64JitState::vec.
        return JSO(vec) + sizeof(u64) * 2 * i;
    };

    Xbyak::Label nil_path, special_path, miss_path, found, probe;
    constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;

    // The hit path straight through and nothing else in it; x15 and x16 (the class) are only stored for the uncached path. rax, rbx,
    // rcx and rdx only: any other register may hold one of the guest's.
    const auto in_register = [this](int guest, const Xbyak::Reg64& otherwise) {
        if (const auto p = PinnedHost(guest)) {
            return *p;
        }
        LoadGuestX(otherwise, guest);
        return otherwise;
    };
    const Xbyak::Reg64 self = in_register(0, rdx), sel = in_register(1, rcx);
    code.test(self, self);
    code.jle(special_path, Near);  // nil, or MSB set: tagged

    // rdx: cls = *obj & isa_mask. The top byte of the object's address does not count: with one the load faults, and the callback reads
    const bool can_fault = FastmemUnchecked(conf) && exception_handler.SupportsFastmem();
    if (can_fault) {
        const u64 at = code.getCurr<u64>();
        code.mov(rdx, qword[self]);  // raw isa
        fastmem_patch_info.emplace(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(read_fallbacks[std::make_tuple(false, size_t{64}, self.getIdx(), rdx.getIdx())])});
    } else {
        code.mov(rdx, self);
        code.shl(rdx, 8);
        code.shr(rdx, 8);
        code.mov(rdx, qword[rdx]);  // raw isa
    }
    code.and_(rdx, code.Const(qword, kIsaMask));

    // cache = *(class+0x10); rbx: cur = (cache & mask48) + (sel & (cache >> 48)) * 16
    code.mov(rbx, qword[rdx + kCacheOffset]);
    code.movzx(eax, word[rdx + kCacheOffset + 6]);
    code.and_(eax, sel.cvt32());
    code.shl(eax, 4);
    code.shl(rbx, 16);
    code.shr(rbx, 16);
    code.add(rbx, rax);

    code.cmp(sel, qword[rbx + 8]);  // the selector first: see the LDP note in load_store_register_pair.cpp
    code.jne(probe, Near);
    code.L(found);
    code.mov(rax, qword[rbx]);  // stored_imp
    code.xor_(rax, rdx);  // imp ^= class
    // Optional counters (conf.inline_objc_hit_counter non-null).
    if (conf.inline_objc_hit_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_hit_counter), RelocKind::ObjcHitCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    block_sets_fpcr = false;
    pc_in_rax = true;
    EmitTerminalImpl(IR::Term::FastDispatchHint{}, location, false);
    block_sets_fpcr = true;

    // The other buckets: down to the first one, then from the last one down to where it began
    const auto first = qword[r15 + code.GetJitStateInfo().offsetof_spill], lowest = qword[r15 + code.GetJitStateInfo().offsetof_spill + 16];
    code.L(probe);
    code.mov(first, rbx);
    code.mov(rax, qword[rdx + kCacheOffset]);
    code.shl(rax, 16);
    code.shr(rax, 16);
    code.mov(lowest, rax);
    for (const bool wrapped : {false, true}) {
        Xbyak::Label loop;
        if (wrapped) {
            code.mov(rbx, qword[rdx + kCacheOffset]);
            code.shr(rbx, 48);
            code.shl(rbx, 4);
            code.add(rbx, lowest);
        }
        code.L(loop);
        code.mov(rax, qword[rbx + 8]);
        code.cmp(rax, sel);
        code.je(found, Near);
        code.test(rax, rax);
        code.jz(miss_path, Near);
        code.sub(rbx, 16);
        code.cmp(rbx, wrapped ? first : lowest);
        if (wrapped) {
            code.ja(loop);
        } else {
            code.jae(loop);
        }
    }

    // Two addresses for every call of a process: the thread's own dispatch table nearly always has them.
    const auto go_on_at = [&](u64* counter, u64 pc) {
        if (counter) {
            EmitMovAbs64(rbx, reinterpret_cast<u64>(counter), RelocKind::ObjcMissCounter);
            code.lock();
            code.inc(qword[rbx]);
        }
        code.mov(rax, pc);
        code.jmp(terminal_handler_store_pc_dispatch);
    };
    code.L(miss_path);
    StoreGuestX(15, rdx);
    StoreGuestX(16, rdx);
    go_on_at(conf.inline_objc_miss_counter, conf.inline_objc_uncached);

    code.L(special_path);
    code.jz(nil_path, Near);
    go_on_at(conf.inline_objc_miss_counter, conf.inline_objc_tagged ? conf.inline_objc_tagged : conf.inline_objc_uncached);

    code.L(nil_path);
    // Match Apple nil msgSend: x0=0, x1=0, d0–d3=0, return to LR
    code.xor_(eax, eax);
    StoreGuestX(0, rax);
    StoreGuestX(1, rax);
    code.pxor(xmm0, xmm0);
    for (size_t i = 0; i < 4; i++) {
        code.movaps(xword[r15 + vec_off(i)], xmm0);
    }
    LoadGuestX(rax, 30);
    code.mov(qword[r15 + JSO(pc)], rax);
    code.jmp(terminal_handler_pop_rsb_hint);

    code.int3();

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);
    const A64::LocationDescriptor descriptor{location};
    // Cover a small window so IC IVAU near the entry still finds us.
    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), descriptor.PC() + 7);
    AddBlockRange(range, descriptor);
    PerfMapRegister(entrypoint, code.getCurr(), "a64_inline_objc_msgSend");
    auto bd = RegisterBlock(descriptor, entrypoint, size);
    block_descriptors.find(descriptor).value().persistable = 1;
    return bd;
}

namespace {

// <base>.tmp.<pid>.<random>: every phone has its own pid namespace, so the same program has the same pid in each
// (x86sim#843). Open it with O_EXCL.
std::string UniqueTmpPath(const std::string& base) {
    u64 rnd = 0;
    if (getrandom(&rnd, sizeof rnd, 0) != static_cast<ssize_t>(sizeof rnd)) {
        rnd = 0;
    }
    char suf[48];
    std::snprintf(suf, sizeof suf, ".tmp.%d.%016llx", static_cast<int>(getpid()), static_cast<unsigned long long>(rnd));
    return base + suf;
}

// A64JC04: reloc table + fastmem sites with callback rebound by fallback key (not absolute prelude addr).
// A64JC05: also persist the x86 constant pool (RIP targets from movi/FP immediates).
// A64JC06: block link sites (target, site offset, kind) so loaded blocks are linked, not dispatched (Speed 5).
constexpr char kPersistMagic[8] = {'A', '6', '4', 'J', 'C', '0', '6', '\0'};
// x86Sim Speed 18: one chunk (library / executable) of a chunked AOT image, see SaveChunk / AssembleChunks.
constexpr char kChunkMagic[8] = {'A', '6', '4', 'C', 'K', '0', '1', '\0'};
constexpr u64 kWholeSlab = ~0ull;

// The .idx beside a .map (WriteSharedImage). Also part of both files' name: builds with the same layout share a name,
// and an index in another format would be refused by every process and never replaced.
constexpr char kIndexMagic[8] = {'A', '6', '4', 'I', 'D', 'X', '0', '4'};
struct PersistHeader {
    char magic[8];
    u8 uuid[16];
    u64 build_id;
    u64 code_size;
    u64 n_blocks;
    u64 prelude_size;  // GetCodeBegin() - allocation base; must match on load
    u64 n_relocs;
    u64 n_fastmem;
    u64 old_bases[static_cast<size_t>(A64EmitX64::RelocKind::Count)];
    u64 const_pool_used;  // bytes of ConstantPool to restore after the code slab
    u64 n_links;          // LinkPersist records after the fastmem records
};

struct LinkPersist {
    u64 target;  // LocationDescriptor of the linked-to block
    u32 site_off;
    u32 kind_stub;  // StaticImage::Link's: PatchInformation::Kind, and from bit 8 a REL32 site's stub
};

// fault/resume are code_begin-relative; callback is rebound on load via the live fallback table
// (prelude layout can differ across ASLR near/far call choices even when prelude_size matches).
struct FastmemPersist {
    s64 fault_off;
    s64 resume_off;
    u8 kind;       // 0=read 1=write 2=exclusive_write
    u8 ordered;    // 0/1
    u16 bitsize;   // 8/16/32/64/128
    u8 vaddr_idx;
    u8 value_idx;
    u8 pad[2]{};
};

}  // namespace

void A64EmitX64::EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind) {
    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* at = code.getCurr<const u8*>();
    // mov r64, imm64 is 10 bytes: REX.W + B8+r + imm64. Imm starts at +2.
    if (begin && at >= begin) {
        const u32 imm_off = static_cast<u32>(at - begin) + 2;
        reloc_entries.push_back({imm_off, kind});
    }
    code.mov(reg, value);
}

std::vector<u64> A64EmitX64::DynamicDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u64> v;
    for (const auto& [loc, bd] : block_descriptors) {  // static (image) blocks never go in here
        const u64 pc = A64::LocationDescriptor{loc}.PC();
        if (bd.persistable && pc >= lo && pc < hi && !A64::LocationDescriptor{loc}.LoopHead()) v.push_back(loc.Value());
    }
    return v;
}

std::vector<u64> A64EmitX64::UsedImageDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u32> used;
    if (static_image.active) {
        sl_map.ForEach([&](u32 i) { used.push_back(i); });
    }
    std::sort(used.begin(), used.end());
    std::vector<u64> v;
    for (const u32 i : used) {
        if (static_image.Dead(i)) continue;
        const u64 d = static_image.blocks[i].desc;
        const u64 pc = StaticImage::Pc(d);
        if (pc >= lo && pc < hi && !A64::LocationDescriptor{IR::LocationDescriptor{d}}.LoopHead()) v.push_back(d);
    }
    return v;
}

std::array<u64, static_cast<size_t>(A64EmitX64::RelocKind::Count)> A64EmitX64::RelocBases() const {
    std::array<u64, static_cast<size_t>(RelocKind::Count)> bases{};
    const auto set = [&](RelocKind kind, auto at) { bases[static_cast<size_t>(kind)] = reinterpret_cast<u64>(at); };
    set(RelocKind::CodeBegin, code.GetCodeBegin());
    set(RelocKind::ReturnFromRun, code.GetReturnFromRunCodeAddress());
    set(RelocKind::ForceReturn, code.GetForceReturnFromRunCodeAddress());
    set(RelocKind::TermFastDispatch, terminal_handler_fast_dispatch_hint);
    set(RelocKind::TermPopRSB, terminal_handler_pop_rsb_hint);
    set(RelocKind::ObjcHitCounter, conf.inline_objc_hit_counter);
    set(RelocKind::ObjcMissCounter, conf.inline_objc_miss_counter);
    set(RelocKind::CallbackThis, conf.callbacks);
    return bases;
}

size_t A64EmitX64::SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi) {
    return SaveChunk(path, cache_uuid, build_id, cache_lo, cache_hi, kWholeSlab);
}

// x86Sim Speed 18: code_off == kWholeSlab saves the whole slab (A64JC06); otherwise only blocks from code_off on, as
// an A64CK01 chunk (header, then u64 code_off, then the same sections; the code section holds [code_off, code_size)).
size_t A64EmitX64::SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                             u64 cache_lo, u64 cache_hi, u64 code_off) {
    const bool chunk = code_off != kWholeSlab;
    const u64 base_off = chunk ? code_off : 0;
    // Written as it is read: a copy of the code and of every table first took 850 MB for an image of 560. The lock is held
    // meanwhile; what is written goes to the page cache.
    const int wfd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    FILE* const f = wfd < 0 ? nullptr : fdopen(wfd, "wb");
    if (!f) {
        if (wfd >= 0) {
            close(wfd);
            unlink(path.c_str());
        }
        return 0;
    }
    bool complete = false;
    SCOPE_EXIT {
        if (std::fclose(f) != 0 || !complete) {
            unlink(path.c_str());
        }
    };
    const auto put = [f](const auto& v) { std::fwrite(&v, sizeof v, 1, f); };  // errors: ferror, once at the end
    std::unique_lock lock{shared_mutex};
    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* end = code.MainCodeEnd();  // x86Sim: blocks in the overflow region are not saved
    if (!begin || end < begin) {
        return 0;
    }
    const u64 code_size = static_cast<u64>(end - begin);
    if (base_off >= code_size) {
        return 0;
    }

    const u64 begin_u = reinterpret_cast<u64>(begin);
    const u64 end_u = begin_u + code_size;
    const u64 alloc_u = reinterpret_cast<u64>(code.getCode());

    // Persist every non-HostCall block in the dyld-cache range, including those with fastmem
    // sites. HostCall blocks stay out of the descriptor list (absolute CallFunction embeds) but
    // their bytes remain in the slab — scrub those gaps to int3 below so a stray rel32 cannot
    // execute stale absolute Imm64s (warm MAPERR root cause).
    PersistHeader hdr{};
    put(hdr);  // its place; what it says is known at the end
    if (chunk) {
        put(base_off);
    }
    // f(descriptor, offset, size) of every block that goes into the file
    const auto for_each_block = [&](auto&& f) {
        const auto one = [&](u64 loc, const u8* ep, u64 size) {
            const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{loc}}.PC();
            if (pc >= cache_lo && pc < cache_hi && ep >= begin + base_off && ep < end) {
                f(loc, static_cast<u64>(ep - begin), size);
            }
        };
        for (const auto& [loc, bd] : block_descriptors) {
            if (bd.persistable) {
                one(loc.Value(), static_cast<const u8*>(bd.entrypoint), bd.size);
            }
        }
        // Speed 7: registered static blocks are only in sl_map
        std::vector<bool> used(static_image.active ? static_image.n_blocks : 0);
        if (static_image.active) {
            sl_map.ForEach([&](u32 i) { used[i] = true; });
        }
        std::unordered_set<u32> run_into;  // where the blocks taken so far run into another one, which comes later: a higher guest PC
        for (size_t i = 0; static_image.active && i < static_image.n_blocks; i++) {
            const auto& b = static_image.blocks[i];
            if ((used[i] && !static_image.Dead(i)) || run_into.erase(b.off)) {
                if (RunsIntoNext(b)) {
                    run_into.insert(b.off + b.size);
                }
                one(b.desc, static_image.code_begin + b.off, b.size);
            }
        }
    };
    std::vector<bool> in_persisted(code_size - base_off, false);
    for_each_block([&](u64 loc, u64 off, u64 size) {
        for (u64 i = off; i < std::min(off + size, code_size); i++) {
            in_persisted[i - base_off] = true;
        }
        put(loc);
        put(off);
        put(size);
        hdr.n_blocks++;
    });
    if (hdr.n_blocks == 0) {
        return 0;
    }
    // Reloc entries, without those whose Imm64 sits outside the saved slab (prelude / truncated).
    for (const auto& r : reloc_entries) {
        if (static_cast<u64>(r.offset) + 8 <= code_size && r.offset >= base_off) {
            put(r.offset);
            put(static_cast<u32>(r.kind));
            hdr.n_relocs++;
        }
    }
    // Fastmem fault sites that sit inside a persisted block. Rebind callbacks by fallback-table
    // key on load (not absolute prelude addr). Sites in HostCall gaps are dropped with the scrub.
    const auto key_of = [&](u64 function) -> std::optional<FastmemPersist> {
        for (const FallbackMap* map : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
            if (const auto key = map->KeyOf(function)) {
                FastmemPersist k{};
                k.kind = static_cast<u8>(map->kind);
                k.ordered = static_cast<u8>(std::get<0>(*key));
                k.bitsize = static_cast<u16>(std::get<1>(*key));
                k.vaddr_idx = static_cast<u8>(std::get<2>(*key));
                k.value_idx = static_cast<u8>(std::get<3>(*key));
                return k;
            }
        }
        return std::nullopt;
    };
    const auto save_fm = [&](u64 fault_rip, const FastmemPatchInfo& info) {
        if (fault_rip < begin_u || fault_rip >= end_u) {
            return;
        }
        const u64 fault_off = fault_rip - begin_u;
        if (fault_off < base_off || !in_persisted[fault_off - base_off]) {
            return;
        }
        if (info.resume_rip < begin_u || info.resume_rip > end_u + 64) {
            return;
        }
        const auto key = key_of(info.callback & ~kInLoop);
        if (!key) {
            return;  // unknown trampoline (e.g. exclusive-read path); skip site
        }
        FastmemPersist e = *key;
        e.ordered |= info.callback & kInLoop ? 2 : 0;
        e.fault_off = static_cast<s64>(fault_off);
        e.resume_off = static_cast<s64>(info.resume_rip - begin_u);
        put(e);
        hdr.n_fastmem++;
    };
    fastmem_patch_info.ForEach(save_fm);
    fastmem_patch_info.ForEachStatic(save_fm);  // Speed 7: sites of the static image (in persisted = registered blocks)
    // f(link) for the blocks' links, to other blocks and to the pages they looked at
    const auto for_each_link = [&](auto&& f) {
        for_each_block([&](u64 loc, u64 off, u64) {
            if (const auto it = flag_pages.find(loc); it != flag_pages.end()) {
                for (const u64 page : it->second) {
                    f(LinkPersist{page | 1, static_cast<u32>(off), PatchInformation::FLAGS_PAGE});
                }
            }
        });
        const auto one = [&](u64 target, PatchInformation::Kind kind, CodePtr site, s32 stub) {
            const u64 sa = reinterpret_cast<u64>(site);
            if (sa < begin_u + base_off || sa + 4 > end_u || !in_persisted[sa - begin_u - base_off]) {
                return;
            }
            ASSERT((kind == PatchInformation::REL32 || kind == PatchInformation::JOINED) && stub >= -(1 << 23) && stub < 1 << 23);
            f(LinkPersist{target, static_cast<u32>(sa - begin_u), static_cast<u32>(kind) | static_cast<u32>(stub) << 8});
        };
        patch_information.ForEach(one);
        for (size_t i = 0; static_image.active && i < static_image.n_links; i++) {  // Speed 7: those of the static image too
            const auto& l = static_image.links[i];
            if (l.Kind() == PatchInformation::FLAGS_PAGE) {
                if (l.site_off >= base_off && l.site_off < code_size && in_persisted[l.site_off - base_off]) {
                    f(LinkPersist{l.target, l.site_off, l.kind_stub});
                }
                continue;
            }
            one(l.target, l.Kind(), static_image.code_begin + l.site_off, l.Stub());
        }
    };
    for_each_link([&](const LinkPersist& l) {
        put(l);
        hdr.n_links++;
    });

    // The code: the blocks' bytes and, per link, what they have in the pages for rarely run code. The rest (HostCall blocks,
    // unlisted gaps) is int3, so a mid-block rel32 into it cannot run ASLR-stale code. Deferred abort stubs live inside
    // block.size (Emit runs deferred_emits before sizing). The space is taken first: a full disk is an error here, no fault.
    std::fflush(f);
    const u64 slab_off = static_cast<u64>(std::ftell(f));
    const u64 slab_size = code_size - base_off;
    const u64 map_off = slab_off & ~u64{4095};
    const size_t map_len = slab_off - map_off + slab_size;
    if (std::ferror(f) || posix_fallocate(wfd, static_cast<off_t>(slab_off), static_cast<off_t>(slab_size)) != 0) {
        return 0;
    }
    void* const map = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, wfd, static_cast<off_t>(map_off));
    if (map == MAP_FAILED) {
        return 0;
    }
    u8* const slab = static_cast<u8*>(map) + (slab_off - map_off);
    for (u64 i = 0, j; i < slab_size; i = j) {
        const bool kept = in_persisted[i];
        for (j = i + 1; j < slab_size && in_persisted[j] == kept;) {
            j++;
        }
        if (kept) {
            std::memcpy(slab + i, begin + base_off + i, j - i);
        } else {
            std::memset(slab + i, 0xCC, j - i);
        }
    }
    for_each_link([&](const LinkPersist& l) {
        const auto kind = static_cast<PatchInformation::Kind>(l.kind_stub & 0xFF);
        if (kind == PatchInformation::FLAGS_PAGE) {
            return;
        }
        const s32 stub = static_cast<s32>(l.kind_stub) >> 8;
        const auto [lo, hi] = ColdCode(begin + l.site_off + stub);
        std::memcpy(slab + (static_cast<const u8*>(lo) - begin - base_off), lo, static_cast<size_t>(static_cast<const u8*>(hi) - static_cast<const u8*>(lo)));
        if (kind != PatchInformation::REL32) {
            return;
        }
        // Every link goes to the file unlinked: its target may be a HostCall block, which is not in the file.
        const s32 to_stub = stub - 4;
        u8* const site = slab + (l.site_off - base_off);
        if (site[-1] == kNop5[0]) {
            site[-1] = 0xE9;
        }
        std::memcpy(site, &to_stub, 4);
    });
    munmap(map, map_len);
    std::vector<u8> pool(static_cast<size_t>(code.GetConstantPoolUsedBytes()));
    if (!pool.empty() && pool.size() <= code.GetConstantPoolTotalBytes()) {
        std::memcpy(pool.data(), code.GetConstantPoolData(), pool.size());
    }

    // header bases (live addresses) are taken under the lock too
    std::memcpy(hdr.magic, chunk ? kChunkMagic : kPersistMagic, 8);
    std::memcpy(hdr.uuid, cache_uuid, 16);
    hdr.build_id = build_id;
    hdr.code_size = code_size;
    hdr.prelude_size = begin_u - alloc_u;
    std::ranges::copy(RelocBases(), hdr.old_bases);
    // Emitted blocks RIP-load FP/vector immediates from BlockOfCode's ConstantPool (prelude).
    // A warm process only populates pool slots touched by GenRunCode; Emit slots stay zero and
    // movi-derived stores (e.g. dyld hash-table mask=1) write 0 → classic warm MAPERR.
    hdr.const_pool_used = pool.size();
    std::fseek(f, static_cast<long>(slab_off + slab_size), SEEK_SET);
    std::fwrite(pool.data(), 1, pool.size(), f);
    std::fseek(f, 0, SEEK_SET);
    put(hdr);
    complete = std::fflush(f) == 0 && !std::ferror(f);
    if (complete && std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: save blocks=%llu fm=%llu relocs=%llu scrubbed_gap=%zu/%llu const_pool=%zu\n",
                     static_cast<unsigned long long>(hdr.n_blocks), static_cast<unsigned long long>(hdr.n_fastmem),
                     static_cast<unsigned long long>(hdr.n_relocs),
                     static_cast<size_t>(std::count(in_persisted.begin(), in_persisted.end(), false)),
                     static_cast<unsigned long long>(code_size), pool.size());
    }
    return complete ? static_cast<size_t>(slab_off + slab_size + pool.size()) : 0;
}

std::vector<u64> A64EmitX64::ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id) {
    std::vector<u64> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    PersistHeader hdr{};
    // Hot sets outlive the format: A64JC05 files have the same layout up to n_links (8 bytes shorter header).
    const bool ok = std::fread(&hdr, sizeof hdr, 1, f) == 1;
    const bool v5 = ok && std::memcmp(hdr.magic, "A64JC05", 8) == 0;
    if (v5) {
        std::fseek(f, static_cast<long>(sizeof hdr - sizeof hdr.n_links), SEEK_SET);
    }
    if (ok && (v5 || std::memcmp(hdr.magic, kPersistMagic, 8) == 0) &&
        (build_id == 0 || hdr.build_id == build_id) && std::memcmp(hdr.uuid, cache_uuid, 16) == 0) {
        // In the order of their code: a new image made from the list has the blocks that ran together next to each other.
        std::vector<std::array<u64, 3>> entries(hdr.n_blocks);
        if (std::fread(entries.data(), sizeof entries[0], entries.size(), f) != entries.size()) {
            entries.clear();
        }
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a[1] < b[1]; });
        out.reserve(entries.size());
        for (const auto& e : entries) {
            out.push_back(e[0]);
        }
    }
    std::fclose(f);
    return out;
}

void A64EmitX64::BeginChunk(u64 code_off) {
    std::unique_lock lock{shared_mutex};
    ClearCache();
    code.SetCodePtr(static_cast<const u8*>(code.GetCodeBegin()) + code_off);
    code.ResetCold();
}

void A64EmitX64::SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off) {
    std::unique_lock lock{shared_mutex};
    code.EnableWriting();
    const size_t n = std::min(pool.size(), code.GetConstantPoolTotalBytes()) & ~size_t{15};
    if (n) {
        // keep the slots this process's prelude already filled (GenRunCode): the union only adds to them
        std::vector<u8> merged(pool.begin(), pool.begin() + n);
        const u8* live = code.GetConstantPoolData();
        const size_t live_n = std::min(code.GetConstantPoolUsedBytes(), n);
        for (size_t i = 0; i < live_n; i += 16) {
            static const u8 zero[16]{};
            if (std::memcmp(live + i, zero, 16) != 0) {
                std::memcpy(merged.data() + i, live + i, 16);
            }
        }
        code.RestoreConstantPool(merged.data(), n, true);
    }
    code.SetConstantPoolInsertionOffset(region_off);
    code.DisableWriting();
}

namespace {
struct FileView {
    PersistHeader hdr{};
    u64 code_off = 0;  // chunk files
    bool chunk = false;
    long data_off = 0;  // after the header (and code_off)
    u64 SlabLen() const { return hdr.code_size - code_off; }
    long PoolOff() const {
        return data_off + static_cast<long>(hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                                            hdr.n_links * sizeof(LinkPersist) + SlabLen());
    }
};
bool ReadView(FILE* f, FileView& v) {
    if (std::fread(&v.hdr, sizeof v.hdr, 1, f) != 1) {
        return false;
    }
    v.chunk = std::memcmp(v.hdr.magic, kChunkMagic, 8) == 0;
    if (!v.chunk && std::memcmp(v.hdr.magic, kPersistMagic, 8) != 0) {
        return false;
    }
    if (v.chunk && (std::fread(&v.code_off, 8, 1, f) != 1 || v.code_off > v.hdr.code_size)) {
        return false;
    }
    v.data_off = std::ftell(f);
    return true;
}
}  // namespace

std::vector<u8> A64EmitX64::ReadPersistentPool(const std::string& path) {
    std::vector<u8> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    FileView v;
    if (ReadView(f, v) && v.hdr.const_pool_used && std::fseek(f, v.PoolOff(), SEEK_SET) == 0) {
        out.resize(v.hdr.const_pool_used);
        if (std::fread(out.data(), 1, out.size(), f) != out.size()) {
            out.clear();
        }
    }
    std::fclose(f);
    return out;
}

namespace {
// Files beside an image, with what is the same in every process that runs on it: <aot>.prelude.<hash>. The first process publishes
// one, each maps it MAP_PRIVATE over its own memory (a page written later becomes private again). X86SIM_A64_PRELUDE_SHARE=0: none.
bool SharesPrelude() {
    return !(std::getenv("X86SIM_A64_PRELUDE_SHARE") && std::atoi(std::getenv("X86SIM_A64_PRELUDE_SHARE")) == 0);
}

constexpr u64 kHashStart = 0xcbf29ce484222325ull;
u64 HashWords(u64 h, const u8* p, u64 len) {
    for (u64 i = 0; i + 8 <= len; i += 8) {
        u64 w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
    }
    return h;
}

// Its descriptor; -1: there is none and it cannot be made, or it has another size. fill makes the len bytes at p that go into it.
template<typename Fill>
int OpenPublished(const std::string& aot_path, u64 hash, const u8* p, u64 len, Fill fill) {
    char hex[40];
    std::snprintf(hex, sizeof hex, ".prelude.%016llx", static_cast<unsigned long long>(hash));
    const std::string file = aot_path + hex;
    int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const std::string tmp = UniqueTmpPath(file);
        const int w = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (w < 0) {
            return -1;
        }
        // (its room first: without it, what fill makes would stay in this process's memory)
        if (posix_fallocate(w, 0, static_cast<off_t>(len)) != 0) {
            close(w);
            unlink(tmp.c_str());
            return -1;
        }
        fill();
        u64 done = 0;
        while (done < len) {
            const ssize_t n = write(w, p + done, len - done);
            if (n <= 0) {
                break;
            }
            done += static_cast<u64>(n);
        }
        const bool whole = done == len && fsync(w) == 0;  // (after a power failure it could have its name and zeros in it)
        close(w);
        const bool there = whole && (link(tmp.c_str(), file.c_str()) == 0 || errno == EEXIST);
        unlink(tmp.c_str());
        if (!there || (fd = open(file.c_str(), O_RDONLY | O_CLOEXEC)) < 0) {
            return -1;
        }
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || static_cast<u64>(st.st_size) != len) {
        close(fd);
        return -1;
    }
    return fd;
}

bool MapPublished(int fd, u64 at, u64 len) {
    return mmap(reinterpret_cast<void*>(at), len, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd, 0) != MAP_FAILED;
}

extern "C" const ElfW(Ehdr) __ehdr_start __attribute__((visibility("hidden")));  // (from the linker)

// The linker's ID of the program or library that this is in, another one for other code. Empty: it was linked without
std::span<const u8> BuildId() {
    const u8* const base = reinterpret_cast<const u8*>(&__ehdr_start);
    const std::span segments{reinterpret_cast<const ElfW(Phdr)*>(base + __ehdr_start.e_phoff), __ehdr_start.e_phnum};
    const auto first = std::find_if(segments.begin(), segments.end(), [](const auto& s) { return s.p_type == PT_LOAD && s.p_offset == 0; });
    for (const auto& s : segments) {
        if (s.p_type != PT_NOTE || first == segments.end() || s.p_offset + s.p_filesz > first->p_filesz) {
            continue;
        }
        for (const u8 *p = base + s.p_offset, *const end = p + s.p_filesz; p + sizeof(ElfW(Nhdr)) <= end;) {
            const auto& note = *reinterpret_cast<const ElfW(Nhdr)*>(p);
            const u8* const name = p + sizeof note;
            const u8* const id = name + ((note.n_namesz + 3) & ~3u);
            if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 && std::memcmp(name, "GNU", 4) == 0) {
                return {id, note.n_descsz};
            }
            p = id + ((note.n_descsz + 3) & ~3u);
        }
    }
    return {};
}

// The image's constants
void ShareConstants(const std::string& aot_path, const BlockOfCode& code) {
    const u64 lo = reinterpret_cast<u64>(code.getCode()), hi = (reinterpret_cast<u64>(code.GetConstantPoolData()) + code.GetConstantPoolUsedBytes()) & ~u64(0xFFF);
    if (hi <= lo || !SharesPrelude()) {
        return;
    }
    const u64 len = hi - lo;
    const u8* const p = reinterpret_cast<const u8*>(lo);
    const int fd = OpenPublished(aot_path, HashWords(kHashStart, p, len), p, len, [] {});
    if (fd < 0) {
        return;
    }
    void* chk = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    const bool same = chk != MAP_FAILED && std::memcmp(chk, p, len) == 0;
    if (chk != MAP_FAILED) {
        munmap(chk, len);
    }
    if (same) {
        MapPublished(fd, lo, len);
    }
    close(fd);
}

constexpr u64 kHugePage = 2 * 1024 * 1024;

// Speed 28: the shared relocated image (.map) on huge pages. A copy on tmpfs (X86SIM_A64_AOT_HUGE_DIR, default
// /tmp/x86sim-a64-img: RAM; the container's /dev/shm is noexec) is filled through a MADV_HUGEPAGE mapping, so its
// page-cache folios are 2 MB (the mounts are huge=advise); every process maps it MAP_PRIVATE with MADV_HUGEPAGE and
// read faults map whole PMDs (addresses and file offsets agree mod 2 MB: LoadPersistentCache's floor_u).
// One copy per layout name; others in the directory are dropped when a new one is built (mapped ones stay alive
// until their processes exit). X86SIM_A64_AOT_HUGE=0: map the .map file itself as before.
// Speed 34: fills hp (huge-page tmpfs copy of the .map) from mfd; false when it failed or got small pages.
bool BuildHugeCopy(const std::string& map_path, int mfd, const std::string& hp, u64 len) {
    const std::string tmp = UniqueTmpPath(hp);
    // O_EXCL + 64-bit random suffix: safe across overlapping PID namespaces (#447)
    const int w = open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (w < 0) {
        return false;
    }
    bool ok = ftruncate(w, static_cast<off_t>(len)) == 0;
    void* m = ok ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, w, 0) : MAP_FAILED;
    ok = m != MAP_FAILED;
    if (ok) {
        madvise(m, len, MADV_HUGEPAGE);
        u64 done = 0;
        while (done < len) {
            const ssize_t n = pread(mfd, static_cast<u8*>(m) + done, std::min<u64>(len - done, 64ull << 20), static_cast<off_t>(done));
            if (n <= 0) {
                break;
            }
            done += static_cast<u64>(n);
        }
        ok = done == len;
#ifdef MADV_COLLAPSE
        // best effort: folios the fault path left small, one 2 MB range at a time (a range the kernel finds no page for
        // ends the whole call)
        for (u64 o = 0; ok && o + (u64(2) << 20) <= len; o += u64(2) << 20) {
            madvise(static_cast<u8*>(m) + o, u64(2) << 20, MADV_COLLAPSE);
        }
#endif
        // keep the copy only when most of it is huge folios (PMD-mapped through this mapping); a 4 KB copy would just
        // double the image's RAM
        u64 pmd_kb = 0;
        if (ok) {
            if (FILE* sm = std::fopen("/proc/self/smaps", "r")) {
                char line[512];
                bool in = false;
                while (std::fgets(line, sizeof line, sm)) {
                    unsigned long a, b;
                    if (std::sscanf(line, "%lx-%lx ", &a, &b) == 2) {
                        in = a == reinterpret_cast<u64>(m);
                    } else if (in && std::sscanf(line, "ShmemPmdMapped: %lu", &a) == 1) {
                        pmd_kb = a;
                    }
                }
                std::fclose(sm);
            }
            if (pmd_kb * 1024 * 2 < len) {
                std::fprintf(stderr, "a64jitcache: huge image copy got %llu of %llu MB on 2 MB pages; mapping %s\n",
                             static_cast<unsigned long long>(pmd_kb >> 10), static_cast<unsigned long long>(len >> 20), map_path.c_str());
                ok = false;
                if (const int mk = open((hp + ".small").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644); mk >= 0) {
                    close(mk);
                }
            }
        }
        munmap(m, len);
    }
    close(w);
    if (!ok || (link(tmp.c_str(), hp.c_str()) != 0 && errno != EEXIST)) {
        unlink(tmp.c_str());
        return false;
    }
    unlink(tmp.c_str());
    return true;
}


// Speed 35: starts a64hugecopy MAP HP unless a fresh HP.building marker says one runs. A raw clone without CLONE_VM
// and with no exit signal: the guest gets no SIGCHLD and its wait4(-1) never sees the child (only __WCLONE does);
// a64hugecopy forks the copy away at once, so the wait here is short.
void SpawnHugeCopy(const std::string& map_path, const std::string& hp) {
    struct stat ks {};
    if (stat((hp + ".building").c_str(), &ks) == 0 && time(nullptr) - ks.st_mtime < 300) {
        return;
    }
    Dl_info di{};
    if (!dladdr(reinterpret_cast<void*>(&SpawnHugeCopy), &di) || !di.dli_fname) {
        return;
    }
    std::string helper = di.dli_fname;
    helper = helper.substr(0, helper.rfind('/') + 1) + "a64hugecopy";
    if (access(helper.c_str(), X_OK) != 0) {
        return;
    }
    const char* argv[] = {helper.c_str(), map_path.c_str(), hp.c_str(), nullptr};
    const char* envp[] = {nullptr};
    const long pid = syscall(SYS_clone, CLONE_VFORK, 0, 0, 0, 0);
    if (pid == 0) {
        syscall(SYS_close_range, 3, ~0u, 0);
        syscall(SYS_execve, argv[0], argv, envp);
        syscall(SYS_exit, 127);
    }
    if (pid > 0) {
        int st = 0;
        while (waitpid(static_cast<pid_t>(pid), &st, __WCLONE) < 0 && errno == EINTR) {
        }
    }
}

// The huge-page tmpfs copy of the .map, or -1
int HugeImageFd(const std::string& map_path, int mfd) {
    // Off by default (2026-11-03 defaults A/B, 3 fresh boots each): no measurable speed win over the file mapping
    // (Settings cold 4.34-4.51 vs 4.26-4.32 s, boot and taps equal), and the tmpfs copy pins the whole image in RAM
    // (1216 MB) where the page cache holds only touched, reclaimable pages. X86SIM_A64_AOT_HUGE=1 turns it on.
    if (const char* e = std::getenv("X86SIM_A64_AOT_HUGE"); !(e && std::atoi(e) == 1)) {
        return -1;
    }
    struct stat ms {};
    if (mfd < 0 || fstat(mfd, &ms) != 0 || ms.st_size <= 0) {
        return -1;
    }
    const u64 len = static_cast<u64>(ms.st_size);
    const char* d = std::getenv("X86SIM_A64_AOT_HUGE_DIR");
    const std::string dir = d ? d : "/tmp/x86sim-a64-img";
    mkdir(dir.c_str(), 0755);
    const std::string base = map_path.substr(map_path.rfind('/') + 1);
    const std::string hp = dir + "/" + base;
    int fd = open(hp.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st {};
    if (fd >= 0 && fstat(fd, &st) == 0 && static_cast<u64>(st.st_size) == len) {
        return fd;
    }
    if (fd >= 0) {
        close(fd);
    }
    // this boot's earlier attempt got mostly small pages (fragmented host memory): no copy, map the .map itself
    if (access((hp + ".small").c_str(), F_OK) == 0) {
        return -1;
    }
    // Speed 35: the copy no longer runs in a guest. The first process that finds no copy (and no fresh build marker)
    // starts linux/arm64jit's a64hugecopy next to libarm64jit.so (its own Linux process, detached) and maps the .map
    // itself, like every process until the copy is linked in. Speed 34's foreground copy (2-5 s in the first open after
    // an image change, under the layout lock) is opt-in: X86SIM_A64_AOT_HUGE_FG=1. ikernel's: every guest process
    // inherits the mapping of the first one, which so has to be the copy's.
    static const bool fg = [] { const char* e = std::getenv("X86SIM_A64_AOT_HUGE_FG"); return e && std::atoi(e) == 1; }();
    if (!fg) {
        SpawnHugeCopy(map_path, hp);
        return -1;
    }
    if (DIR* dp = opendir(dir.c_str())) {
        while (dirent* de = readdir(dp)) {
            const std::string n = de->d_name;
            if (n != "." && n != ".." && n.compare(0, base.size(), base) != 0 && n.find(".map") != std::string::npos) {
                unlinkat(dirfd(dp), n.c_str(), 0);
            }
        }
        closedir(dp);
    }
    if (!BuildHugeCopy(map_path, mfd, hp, len)) {
        return -1;
    }
    return open(hp.c_str(), O_RDONLY | O_CLOEXEC);
}

// Maps [lo, hi) of the image from the huge copy when there is one (else from mfd) at file offset off.
// x86Sim RAM 13: the shared image's file mappings stay out of core dumps (X86SIM_A64_IMAGE_DUMP=1 keeps them): a
// dump reads every mapped page, so each crashing image process faulted the whole 1.3 GB image into the page cache
// (WebKit's helpers abort on Safari's teardown: one dump pass showed 870 MB of image pages). The code is in the file.
static void ImageDontDump(void* m, size_t len) {
    static const bool keep = [] { const char* e = std::getenv("X86SIM_A64_IMAGE_DUMP"); return e && std::atoi(e) == 1; }();
    if (m != MAP_FAILED && !keep) {
        madvise(m, len, MADV_DONTDUMP);
    }
}

void* MapImageRange(const std::string& map_path, int mfd, u64 lo, u64 hi, off_t off) {
    const int hfd = HugeImageFd(map_path, mfd);
    void* m = mmap(reinterpret_cast<void*>(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED,
                   hfd >= 0 ? hfd : mfd, off);
    ImageDontDump(m, hi - lo);
    if (hfd >= 0) {
        if (m != MAP_FAILED) {
            madvise(m, hi - lo, MADV_HUGEPAGE);
        }
        close(hfd);
    }
    return m;
}
}  // namespace

size_t A64EmitX64::LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi, bool shared_image) {
    int lock_fd = -1;
    SCOPE_EXIT {
        if (lock_fd >= 0) {
            close(lock_fd);  // releases the flock
        }
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return 0;
    }
    const auto refuse = [&](const char* why) -> size_t {
        if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
            std::fprintf(stderr, "a64jitcache: %s refused: %s\n", path.c_str(), why);
        }
        std::fclose(f);
        return 0;
    };
    PersistHeader hdr{};
    if (std::fread(&hdr, sizeof hdr, 1, f) != 1) {
        return refuse("no header");
    }
    if (std::memcmp(hdr.magic, kPersistMagic, 8) != 0 || hdr.build_id != build_id ||
        std::memcmp(hdr.uuid, cache_uuid, 16) != 0) {
        return refuse("another format, build or shared cache");
    }
    u8* begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    const u64 prelude_size = reinterpret_cast<u64>(begin) - reinterpret_cast<u64>(code.getCode());
    if (hdr.prelude_size != prelude_size) {
        std::fprintf(stderr,
                     "a64jitcache: prelude_size mismatch saved=%llu live=%llu (near/far call layout?)\n",
                     static_cast<unsigned long long>(hdr.prelude_size),
                     static_cast<unsigned long long>(prelude_size));
        std::fclose(f);
        return 0;
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr,
                     "a64jitcache: load begin old=%#llx new=%#llx ret old=%#llx new=%#llx prelude=%llu relocs=%llu fastmem=%llu\n",
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(begin)),
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress())),
                     static_cast<unsigned long long>(prelude_size),
                     static_cast<unsigned long long>(hdr.n_relocs),
                     static_cast<unsigned long long>(hdr.n_fastmem));
    }
    if (hdr.code_size == 0 || hdr.code_size > code.SpaceRemaining()) {
        return refuse("no code, or more than the code cache holds");
    }

    const long data_off = std::ftell(f);

    const auto new_bases = RelocBases();

    // Refuse kinds we cannot relocate (old base was set, new base is null, or vice versa for counters/callback).
    for (size_t k = 0; k < static_cast<size_t>(RelocKind::Count); k++) {
        const bool old_set = hdr.old_bases[k] != 0;
        const bool new_set = new_bases[k] != 0;
        if (old_set != new_set) {
            return refuse("a base address only one side has");
        }
    }

    // Stage 4 step 2: the code bytes after relocation, fastmem rebinding and linking depend only on this layout (the
    // bases below, the prelude's fallback thunks, the file). Processes with the same layout (ASLR off, fixed code cache
    // address) map one relocated copy MAP_PRIVATE: its pages stay shared until a process writes one (a later
    // link/unlink or invalidation copies just that page).
    const u64 page = 4096;
    const u64 begin_u64 = reinterpret_cast<u64>(begin);
    // the .map's offset 0 is at 2 MB of the addresses, so the kernel can map its page cache's 2 MB pages as such
    const u64 floor_u = begin_u64 & ~(kHugePage - 1);
    const u64 ceil_u = (begin_u64 + page - 1) & ~(page - 1);
    const u64 end_u64 = begin_u64 + hdr.code_size;
    const u64 end_ceil = (end_u64 + page - 1) & ~(page - 1);
    std::string map_path;
    bool mapped = false;
    const auto lock = [&] {
        if (lock_fd < 0 && !map_path.empty() && (lock_fd = open((map_path + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644)) >= 0) {
            flock(lock_fd, LOCK_EX);
        }
    };
    if (shared_image && !std::getenv("X86SIM_A64_JITCACHE_NOLINK") && !std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        u64 h = 0xcbf29ce484222325ull;
        const auto mix = [&h](u64 v) {
            for (int i = 0; i < 8; i++) {
                h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
            }
        };
        mix(std::bit_cast<u64>(kIndexMagic));
        struct stat st {};
        if (fstat(fileno(f), &st) == 0) {
            mix(static_cast<u64>(st.st_size));
            mix(static_cast<u64>(st.st_mtim.tv_sec) * 1000000000ull + static_cast<u64>(st.st_mtim.tv_nsec));
            mix(static_cast<u64>(st.st_ino));
        }
        for (u64 b : new_bases) {
            mix(b);
        }
        mix(prelude_size);
        mix(floor_u);
        mix(cache_lo);
        mix(cache_hi);
        mix(reinterpret_cast<u64>(fallbacks_begin));
        char hex[24];
        std::snprintf(hex, sizeof hex, ".%016llx.map", static_cast<unsigned long long>(h));
        map_path = path + hex;
        // Speed 7: one process at a time builds and publishes the .map/.idx; the others wait here and map them
        // (with every daemon on the image, ~25 processes start together and each built a private copy).
        // x86Sim (#447): only a process that may write takes it. Neither file changes once published, so with both there a
        // process maps them without the lock (one process stalled under it, in swap for minutes, held up every process
        // starting with this layout, on every phone).
        const auto published = [&] {
            struct stat ms {};
            return access((map_path + ".idx").c_str(), F_OK) == 0 && stat(map_path.c_str(), &ms) == 0 && static_cast<u64>(ms.st_size) == end_u64 - floor_u;
        };
        if (!published()) {
            lock();
        }
        if (!published() && (personality(0xffffffff) & ADDR_NO_RANDOMIZE)) {  // (with ASLR every process has its own layout)
            WriteSharedImage(fileno(f), map_path, cache_lo, cache_hi);
        }
        const int mfd = open(map_path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat mst {};
        if (mfd >= 0 && fstat(mfd, &mst) == 0 && static_cast<u64>(mst.st_size) == end_u64 - floor_u) {
            const u64 head = std::min(ceil_u, end_u64) - begin_u64;
            bool ok = pread(mfd, begin, head, static_cast<off_t>(begin_u64 - floor_u)) == static_cast<ssize_t>(head);
            if (ok && end_ceil > ceil_u) {
                void* m = MapImageRange(map_path, mfd, ceil_u, end_ceil, static_cast<off_t>(ceil_u - floor_u));
                ok = m != MAP_FAILED;
            }
            mapped = ok;
        }
        if (mfd >= 0) {
            close(mfd);
        }
    }
    // Speed 7: static image metadata (see EmitX64::StaticImage); X86SIM_A64_AOT_LAZY=0 registers every block as before.
    const bool lazy = !map_path.empty() && !(std::getenv("X86SIM_A64_AOT_LAZY") && std::atoi(std::getenv("X86SIM_A64_AOT_LAZY")) == 0);
    // Speed 10: a published .map + complete .idx for this layout is all a process needs (sorted blocks, links and
    // fastmem sites; the layout hash in the name pins the fallbacks the index refers to). Every process on the image
    // used to parse ~1.2M entries, sort them and compare the result with the .idx (~300 ms each, 25+ per boot).
    // Training (AOT_BUILD / AOT_AUTOSAVE=1) keeps the full parse: a later save needs the reloc table.
    const bool training = std::getenv("X86SIM_A64_AOT_BUILD") ||
                          (std::getenv("X86SIM_A64_AOT_AUTOSAVE") && std::atoi(std::getenv("X86SIM_A64_AOT_AUTOSAVE")) == 1);
    if (mapped && lazy && !training && !(std::getenv("X86SIM_A64_AOT_FASTLOAD") && std::atoi(std::getenv("X86SIM_A64_AOT_FASTLOAD")) == 0)) {
        fastmem_patch_info.clear();
        if (MapStaticIndex(map_path + ".idx", begin)) {
            const u64 skip = hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                             hdr.n_links * sizeof(LinkPersist) + hdr.code_size;
            bool ok = std::fseek(f, data_off + static_cast<long>(skip), SEEK_SET) == 0;
            if (ok && hdr.const_pool_used) {
                std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
                ok = hdr.const_pool_used <= code.GetConstantPoolTotalBytes() &&
                     std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) == hdr.const_pool_used;
                if (ok) {
                    code.EnableWriting();
                    code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used), !shared_image);  // (a process with an image translates little itself)
                    code.DisableWriting();
                }
            }
            if (ok) {
                code.SetCodePtr(begin + hdr.code_size);
    code.ResetCold();
                std::fclose(f);
                patch_information.clear();
                ClearFastDispatchTable();
                ShareConstants(path, code);
                ShareFallbacks(path);
                return static_image.n_blocks;
            }
            static_image.Reset();
            static_groups = nullptr;  // Perf 1d  // fall through to the full parse
            fastmem_patch_info.clear();
        }
        std::fseek(f, data_off, SEEK_SET);
    }

    // one fread per section (it was three per block entry: ~4M calls per process)
    std::vector<std::tuple<u64, u64, u64>> entries;
    {
        std::vector<u64> raw(hdr.n_blocks * 3);
        if (std::fread(raw.data(), 8, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        entries.resize(hdr.n_blocks);
        for (u64 i = 0; i < hdr.n_blocks; i++) {
            entries[i] = {raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]};
        }
    }

    std::vector<RelocEntry> relocs;
    {
        struct Raw {
            u32 off;
            u8 kind, pad[3];
        };
        static_assert(sizeof(Raw) == 8);
        std::vector<Raw> raw(hdr.n_relocs);
        if (std::fread(raw.data(), sizeof(Raw), raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        relocs.resize(hdr.n_relocs);
        for (u64 i = 0; i < hdr.n_relocs; i++) {
            if (raw[i].kind >= static_cast<u8>(RelocKind::Count) || static_cast<u64>(raw[i].off) + 8 > hdr.code_size) {
                std::fclose(f);
                return 0;
            }
            relocs[i] = {raw[i].off, static_cast<RelocKind>(raw[i].kind)};
        }
    }

    std::vector<FastmemPersist> fm_entries(hdr.n_fastmem);
    if (hdr.n_fastmem && std::fread(fm_entries.data(), sizeof(FastmemPersist), hdr.n_fastmem, f) != hdr.n_fastmem) {
        std::fclose(f);
        return 0;
    }

    std::vector<LinkPersist> links(hdr.n_links);
    if (hdr.n_links && std::fread(links.data(), sizeof(LinkPersist), hdr.n_links, f) != hdr.n_links) {
        std::fclose(f);
        return 0;
    }

    std::vector<FastmemTable::StaticEntry> static_fm;
    std::vector<u64> static_cbs;
    code.EnableWriting();
    if (mapped) {
        std::fseek(f, static_cast<long>(hdr.code_size), SEEK_CUR);
    } else if (std::fread(begin, 1, hdr.code_size, f) != hdr.code_size) {
        code.DisableWriting();
        std::fclose(f);
        return 0;
    }
    // Restore ConstantPool bytes that persisted blocks RIP-reference (see save comment).
    if (hdr.const_pool_used) {
        if (hdr.const_pool_used > code.GetConstantPoolTotalBytes()) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
        if (std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) != hdr.const_pool_used) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        // Pool lives in the writable prelude (allocated before PreludeComplete); safe to fill now.
        code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used), !shared_image);  // (a process with an image translates little itself)
        if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
            std::fprintf(stderr, "a64jitcache: restored const_pool %llu bytes\n",
                         static_cast<unsigned long long>(hdr.const_pool_used));
        }
    }
    // Apply emitter-recorded relocations against the new bases (already applied in a mapped copy).
    for (const auto& r : (mapped ? std::vector<RelocEntry>{} : relocs)) {
        const size_t ki = static_cast<size_t>(r.kind);
        const u64 old_base = hdr.old_bases[ki];
        const u64 new_base = new_bases[ki];
        if (old_base == 0 && new_base == 0) {
            continue;
        }
        u64* slot = reinterpret_cast<u64*>(begin + r.offset);
        const u64 old_val = *slot;
        *slot = old_val - old_base + new_base;
    }
    // Restore fastmem fault→fallback map; rebind callbacks to this process's prelude trampolines.
    const u64 new_begin = reinterpret_cast<u64>(begin);
    fastmem_patch_info.clear();
    size_t fm_bound = 0;
    for (const auto& fm : fm_entries) {
        if (fm.fault_off < 0 || static_cast<u64>(fm.fault_off) >= hdr.code_size) {
            continue;
        }
        const u64 fault = static_cast<u64>(static_cast<s64>(new_begin) + fm.fault_off);
        const u64 resume = static_cast<u64>(static_cast<s64>(new_begin) + fm.resume_off);
        const auto key = std::make_tuple((fm.ordered & 1) != 0, static_cast<size_t>(fm.bitsize),
                                         static_cast<int>(fm.vaddr_idx), static_cast<int>(fm.value_idx));
        void (*fn)() = nullptr;
        if (fm.kind <= 2) {
            fn = (fm.kind == 0 ? read_fallbacks : fm.kind == 1 ? write_fallbacks : exclusive_write_fallbacks)[key];
        }
        if (!fn) {
            continue;
        }
        const u64 callback = reinterpret_cast<u64>(fn) | (fm.ordered & 2 ? kInLoop : 0);
        const u64 delta = resume - fault;
        if (lazy && delta <= 0xFFFF && static_cast<u64>(fm.fault_off) <= 0xFFFFFFFFu) {
            const size_t ci = static_cast<size_t>(std::find(static_cbs.begin(), static_cbs.end(), callback) - static_cbs.begin());
            if (ci == static_cbs.size()) {
                static_cbs.push_back(callback);
            }
            static_fm.push_back({static_cast<u32>(fm.fault_off), static_cast<u16>(delta), static_cast<u16>(ci)});
        } else {
            fastmem_patch_info.emplace(fault, FastmemPatchInfo{resume, callback});
        }
        fm_bound++;
        if (!FastmemUnchecked(conf)) {  // every access has a check of its address, and calls the fallback itself
            MakeFallback(reinterpret_cast<u64>(fn));
        }
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: rebound %zu/%zu fastmem sites\n",
                     fm_bound, fm_entries.size());
    }
    code.SetCodePtr(begin + hdr.code_size);
    code.ResetCold();
    code.DisableWriting();
    std::fclose(f);

    size_t loaded = 0;
    reloc_entries.assign(relocs.begin(), relocs.end());  // keep for a later re-save under the new bases
    // Optional diagnostic: X86SIM_A64_JITCACHE_SKIP_RANGE=lo-hi skips registering blocks in
    // [lo, hi) so they retranslate fresh (e.g. to bisect a bad translation).
    u64 skip_lo = 0, skip_hi = 0;
    if (const char* sk = std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        std::sscanf(sk, "%llx-%llx", &skip_lo, &skip_hi);
    }
    // block_ranges is for IC invalidation only; cover a single guest insn (4 bytes). Using host
    // size as a guest PC span (the old bug) made ranges hundreds of bytes wide and could
    // invalidate / confuse overlapping blocks after IVAU.
    size_t linked = 0;
    if (lazy) {
        std::vector<StaticImage::Block> sb;
        sb.reserve(entries.size());
        for (const auto& [desc_v, off, sz] : entries) {
            const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc_v}}.PC();
            if (pc >= cache_lo && pc < cache_hi && off + sz <= hdr.code_size) {
                sb.push_back({desc_v, static_cast<u32>(off), static_cast<u32>(sz)});
            }
        }
        std::stable_sort(sb.begin(), sb.end(), StaticImage::BlockLess);
        sb.erase(std::unique(sb.begin(), sb.end(), [](const auto& a, const auto& b) { return a.desc == b.desc; }), sb.end());
        std::vector<StaticImage::Link> sl;
        sl.reserve(links.size());
        for (const auto& l : links) {
            const StaticImage::Link link{l.target, l.site_off, l.kind_stub};
            if ((link.Kind() == PatchInformation::REL32 || link.Kind() == PatchInformation::JOINED || link.Kind() == PatchInformation::FLAGS_PAGE) && static_cast<u64>(l.site_off) + 4 <= hdr.code_size) {
                sl.push_back(link);
            }
        }
        std::stable_sort(sl.begin(), sl.end(), [](const auto& a, const auto& b) { return a.target < b.target; });
        std::sort(static_fm.begin(), static_fm.end(), [](const auto& a, const auto& b) { return a.off < b.off; });
        static_image.Reset();
        static_groups = nullptr;  // Perf 1d
        static_image.code_begin = begin;
        static_image.own_blocks = std::move(sb);
        static_image.own_links = std::move(sl);
        static_image.blocks = static_image.own_blocks.data();
        static_image.n_blocks = static_image.own_blocks.size();
        static_image.links = static_image.own_links.data();
        static_image.n_links = static_image.own_links.size();
        if (!mapped) {
            // image-internal sites are linked in the code (a mapped copy has them already)
            const CodePtr save_code_ptr = code.getCurr();
            code.EnableWriting();
            // Links are sorted by target, blocks by (PC, descriptor). For the unflagged targets
            // these orders agree, and an exact match is the first block at that PC. Walk them
            // together once. The high bits can reorder flagged targets, so look those up as before.
            size_t next = 0;
            for (size_t i = 0; i < static_image.n_links; i++) {
                const auto& l = static_image.links[i];
                size_t t;
                if (l.target == StaticImage::Pc(l.target)) {
                    while (next < static_image.n_blocks && StaticImage::Pc(static_image.blocks[next].desc) < l.target) {
                        ++next;
                    }
                    t = next;
                } else {
                    t = static_image.Index(l.target);
                }
                if (t < static_image.n_blocks && static_image.blocks[t].desc == l.target) {
                    PatchSite(l.Kind(), begin + l.site_off, IR::LocationDescriptor{l.target}, begin + static_image.blocks[t].off, l.Stub());
                    linked++;
                }
            }
            code.DisableWriting();
            code.SetCodePtr(save_code_ptr);
        }
        patch_information.clear();
        loaded = static_image.n_blocks;
    }
    for (const auto& [desc_v, off, sz] : (lazy ? decltype(entries){} : entries)) {
        const A64::LocationDescriptor desc{IR::LocationDescriptor{desc_v}};
        const u64 pc = desc.PC();
        if (pc < cache_lo || pc >= cache_hi) {
            continue;
        }
        if (skip_hi && pc >= skip_lo && pc < skip_hi) {
            continue;
        }
        if (off + sz > hdr.code_size) {
            continue;
        }
        CodePtr ep = begin + off;
        BlockDescriptor bd{ep, static_cast<u32>(sz), 1};
        if (block_descriptors.insert({IR::LocationDescriptor{desc_v}, bd}).second) {
            lf_map.Set(desc_v, ep);
        }
        if (desc.LoopHead()) {
            loop_code[reinterpret_cast<u64>(ep)] = static_cast<u32>(sz);
        }
        // the file keeps no guest length: the block is taken to reach kCachedBlockReach bytes (see there)
        const auto range = boost::icl::discrete_interval<u64>::closed(pc, pc + kCachedBlockReach - 1);
        block_ranges.AddRange(range, desc);
        loaded++;
    }
    // Rebuild link sites (the slab holds every site in its unlinked form) and link callers to loaded blocks.
    if (!lazy) {
        patch_information.clear();
    }
    if (!lazy) {
        std::unordered_map<u32, u64> at;  // entry offset -> descriptor, of the blocks with FLAGS_PAGE records
        for (const auto& l : links) {
            if ((l.kind_stub & 0xFF) == PatchInformation::FLAGS_PAGE) {
                at.emplace(l.site_off, 0);
            }
        }
        for (const auto& [desc_v, off, sz] : at.empty() ? decltype(entries){} : entries) {
            if (const auto it = at.find(static_cast<u32>(off)); it != at.end()) {
                it->second = desc_v;
            }
        }
        for (const auto& l : at.empty() ? decltype(links){} : links) {
            if ((l.kind_stub & 0xFF) == PatchInformation::FLAGS_PAGE && at[l.site_off]) {
                const u64 page = l.target & ~u64(1);
                block_ranges.AddRange(boost::icl::discrete_interval<u64>::closed(page, page + 0xFFF), IR::LocationDescriptor{at[l.site_off]});
            }
        }
    }
    for (const auto& l : (lazy ? decltype(links){} : links)) {
        const auto kind = static_cast<PatchInformation::Kind>(l.kind_stub & 0xFF);
        if ((kind != PatchInformation::REL32 && kind != PatchInformation::JOINED) || static_cast<u64>(l.site_off) + 4 > hdr.code_size) {
            continue;
        }
        CodePtr site = begin + l.site_off;
        patch_information.Add(IR::LocationDescriptor{l.target}, kind, site, static_cast<s32>(l.kind_stub) >> 8);
    }
    if (!lazy && !std::getenv("X86SIM_A64_JITCACHE_NOLINK")) {
        code.EnableWriting();
        for (const auto& [desc, bd] : block_descriptors) {
            if (patch_information.count(desc)) {
                Patch(desc, bd.entrypoint);
                linked++;
            }
        }
        code.DisableWriting();
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: %zu link sites, %zu target blocks linked, %s\n", links.size(),
                     linked, mapped ? "mapped" : "copied");
    }
    if (lazy) {
        static_image.dead.assign((static_image.n_blocks + 63) / 64, 0);
        static_image.active = true;
        own_groups = BuildStaticGroups();
        static_groups = own_groups.data();
        static_image.BuildPages();
        static_fm_own = std::move(static_fm);
        static_cbs_own = std::move(static_cbs);
        fastmem_patch_info.SetStatic(new_begin, static_fm_own.data(), static_fm_own.size(), static_cbs_own);
        malloc_trim(0);
    }
    ClearFastDispatchTable();
    if (!map_path.empty()) {
        ShareConstants(path, code);
        ShareFallbacks(path);
    }
    return loaded;
}

struct A64EmitX64::IndexHeader {
    char magic[8];
    u64 n_blocks, n_links, n_fm, n_cbs;
    u64 complete;  // Speed 10: every fastmem site is in the static table (MapStaticIndex may skip the image parse)
    u64 first_page, n_pages;  // StaticImage::pages (n_pages + 1 of them, or none)
    // where each table starts
    size_t Cbs() const { return sizeof *this; }
    size_t Blocks() const { return Cbs() + n_cbs * 8; }
    size_t Links() const { return Blocks() + n_blocks * sizeof(StaticImage::Block); }
    size_t Fastmem() const { return Links() + n_links * sizeof(StaticImage::Link); }
    size_t Groups() const { return Fastmem() + n_fm * sizeof(FastmemTable::StaticEntry); }
    size_t Pages() const { return Groups() + (n_blocks + kStaticGroup - 1) / kStaticGroup * sizeof(StaticGroup); }
    size_t PagesSize() const { return n_pages ? (n_pages + 1) * sizeof(u32) : 0; }
};

// Speed 7: the first process with a layout writes the image's code, relocated and linked for it (.map), and the tables of its blocks,
// links and fastmem sites (.idx); every process with the layout maps them. Written a piece at a time:
// with the code and the tables in private memory first, this took 4 GB for an image of 1.7.
bool A64EmitX64::WriteSharedImage(int image, const std::string& map_path, u64 cache_lo, u64 cache_hi) {
    struct stat st {};
    void* const file = fstat(image, &st) == 0 ? mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, image, 0) : MAP_FAILED;
    if (file == MAP_FAILED) {
        return false;
    }
    SCOPE_EXIT {
        munmap(file, static_cast<size_t>(st.st_size));
        static_image.Reset();
        static_groups = nullptr;
    };
    struct Reloc {
        u32 off, kind;
    };
    const auto& hdr = *static_cast<const PersistHeader*>(file);
    const std::span blocks{reinterpret_cast<const std::array<u64, 3>*>(&hdr + 1), hdr.n_blocks};
    const std::span relocs{reinterpret_cast<const Reloc*>(blocks.data() + blocks.size()), hdr.n_relocs};
    const std::span sites{reinterpret_cast<const FastmemPersist*>(relocs.data() + relocs.size()), hdr.n_fastmem};
    const std::span links{reinterpret_cast<const StaticImage::Link*>(sites.data() + sites.size()), hdr.n_links};
    const u8* const saved = reinterpret_cast<const u8*>(links.data() + links.size());
    if (static_cast<u64>(st.st_size) < static_cast<u64>(saved - static_cast<const u8*>(file)) + hdr.code_size) {
        return false;
    }

    const std::string idx_path = map_path + ".idx", map_tmp = UniqueTmpPath(map_path), idx_tmp = UniqueTmpPath(idx_path);
    const int map_fd = open(map_tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    const int idx_fd = open(idx_tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    SCOPE_EXIT {
        for (const auto& [fd, tmp] : {std::pair{map_fd, &map_tmp}, std::pair{idx_fd, &idx_tmp}}) {
            if (fd >= 0) {
                close(fd);
                unlink(tmp->c_str());
            }
        }
    };
    bool ok = map_fd >= 0 && idx_fd >= 0;
    const auto put = [&ok](int fd, const void* from, size_t size, u64 at) {
        for (const u8* p = static_cast<const u8*>(from); ok && size;) {
            const ssize_t n = pwrite(fd, p, size, static_cast<off_t>(at));
            ok = n > 0;
            if (ok) {
                p += n;
                size -= static_cast<size_t>(n);
                at += static_cast<u64>(n);
            }
        }
    };

    u8* const begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    IndexHeader h{};
    std::memcpy(h.magic, kIndexMagic, 8);
    h.complete = 1;
    std::vector<u64> cbs;
    std::vector<FastmemTable::StaticEntry> fm;
    fm.reserve(sites.size());
    for (const auto& s : sites) {
        if (s.fault_off < 0 || static_cast<u64>(s.fault_off) >= hdr.code_size) {
            continue;
        }
        const auto key = std::make_tuple((s.ordered & 1) != 0, static_cast<size_t>(s.bitsize), static_cast<int>(s.vaddr_idx), static_cast<int>(s.value_idx));
        void (*const fn)() = s.kind > 2 ? nullptr : (s.kind == 0 ? read_fallbacks : s.kind == 1 ? write_fallbacks : exclusive_write_fallbacks)[key];
        if (!fn) {
            continue;
        }
        const s64 delta = s.resume_off - s.fault_off;
        if (delta < 0 || delta > 0xFFFF || s.fault_off > 0xFFFFFFFF) {
            return false;  // (no room for it in a StaticEntry)
        }
        const u64 callback = reinterpret_cast<u64>(fn) | (s.ordered & 2 ? kInLoop : 0);
        const auto ci = std::find(cbs.begin(), cbs.end(), callback) - cbs.begin();
        if (static_cast<size_t>(ci) == cbs.size()) {
            cbs.push_back(callback);
        }
        fm.push_back({static_cast<u32>(s.fault_off), static_cast<u16>(delta), static_cast<u16>(ci)});
    }
    std::sort(fm.begin(), fm.end(), [](const auto& a, const auto& b) { return a.off < b.off; });
    h.n_fm = fm.size();
    h.n_cbs = cbs.size();

    std::vector<StaticImage::Block> sb;
    sb.reserve(blocks.size());
    for (const auto& [desc, off, size] : blocks) {
        const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc}}.PC();
        if (pc >= cache_lo && pc < cache_hi && off + size <= hdr.code_size) {
            sb.push_back({desc, static_cast<u32>(off), static_cast<u32>(size)});
        }
    }
    std::sort(sb.begin(), sb.end(), [](const auto& a, const auto& b) { return a.desc != b.desc ? StaticImage::BlockLess(a, b) : a.off < b.off; });
    sb.erase(std::unique(sb.begin(), sb.end(), [](const auto& a, const auto& b) { return a.desc == b.desc; }), sb.end());
    h.n_blocks = sb.size();
    const auto usable = [&](const StaticImage::Link& l) {
        return (l.Kind() == PatchInformation::REL32 || l.Kind() == PatchInformation::JOINED || l.Kind() == PatchInformation::FLAGS_PAGE) && static_cast<u64>(l.site_off) + 4 <= hdr.code_size;
    };
    h.n_links = static_cast<u64>(std::ranges::count_if(links, usable));
    put(idx_fd, cbs.data(), cbs.size() * 8, h.Cbs());
    put(idx_fd, fm.data(), fm.size() * sizeof fm[0], h.Fastmem());
    decltype(fm){}.swap(fm);
    put(idx_fd, sb.data(), sb.size() * sizeof sb[0], h.Blocks());
    decltype(sb){}.swap(sb);
    // from here on the blocks are read from the file
    void* const m = ok ? mmap(nullptr, h.Links(), PROT_READ, MAP_SHARED, idx_fd, 0) : MAP_FAILED;
    if (m == MAP_FAILED) {
        return false;
    }
    static_image.Reset();
    static_image.map = m;
    static_image.map_len = h.Links();
    static_image.blocks = reinterpret_cast<const StaticImage::Block*>(static_cast<const u8*>(m) + h.Blocks());
    static_image.n_blocks = h.n_blocks;
    static_image.BuildPages();
    h.first_page = static_image.first_page;
    h.n_pages = static_image.n_pages;
    const auto groups = BuildStaticGroups();
    put(idx_fd, groups.data(), groups.size() * sizeof groups[0], h.Groups());
    put(idx_fd, static_image.pages, h.PagesSize(), h.Pages());

    std::vector<StaticImage::Link> sl;
    sl.reserve(h.n_links);
    std::ranges::copy_if(links, std::back_inserter(sl), usable);
    std::sort(sl.begin(), sl.end(), [](const auto& a, const auto& b) { return a.target != b.target ? a.target < b.target : a.site_off < b.site_off; });
    put(idx_fd, sl.data(), sl.size() * sizeof sl[0], h.Links());
    // Now the links within the image, each with the offset of its target's code. Links are sorted by target, blocks by (PC, descriptor):
    // for the unflagged targets these orders agree, and an exact match is the first block at that PC. Walk them together once. The
    // high bits can reorder flagged targets, so look those up.
    size_t next = 0;
    std::erase_if(sl, [&](StaticImage::Link& l) {
        size_t t;
        if (l.target == StaticImage::Pc(l.target)) {
            while (next < h.n_blocks && StaticImage::Pc(static_image.blocks[next].desc) < l.target) {
                ++next;
            }
            t = next;
        } else {
            t = static_image.Index(l.target);
        }
        if (l.Kind() != PatchInformation::REL32 || t >= h.n_blocks || static_image.blocks[t].desc != l.target) {
            return true;
        }
        l.target = static_image.blocks[t].off;
        return false;
    });

    // The code, in its place in the code cache but only a window of it at a time
    constexpr u64 kWindow = 32 * kHugePage;
    constexpr u64 kPiece = 64 * 1024;
    static const u8 kZero[kPiece] = {};
    const auto new_bases = RelocBases();
    const u64 begin_u = reinterpret_cast<u64>(begin), end_u = begin_u + hdr.code_size, floor_u = begin_u & ~(kHugePage - 1);
    code.EnableWriting();
    for (u64 lo = begin_u, hi; ok && lo < end_u; lo = hi) {
        hi = std::min((lo & ~(kWindow - 1)) + kWindow, end_u);
        std::memcpy(reinterpret_cast<u8*>(lo), saved + (lo - begin_u), hi - lo);
        for (const auto& r : relocs) {
            const u64 at = begin_u + r.off;
            ok = ok && r.kind < new_bases.size() && at + 8 <= end_u;
            if (!ok || at + 8 <= lo || at >= hi) {
                continue;
            }
            u64 value;  // (it may reach into the next window)
            std::memcpy(&value, saved + r.off, 8);
            value += new_bases[r.kind] - hdr.old_bases[r.kind];
            const u64 from = std::max(at, lo), to = std::min(at + 8, hi);
            std::memcpy(reinterpret_cast<u8*>(from), reinterpret_cast<const u8*>(&value) + (from - at), to - from);
        }
        for (const auto& l : sl) {
            if (begin_u + l.site_off >= lo && begin_u + l.site_off < hi) {
                WriteRel32(begin + l.site_off, begin + l.target, l.Stub());
            }
        }
        // x86Sim Speed 19: all-zero 64 KB pieces (slot headroom, ~40% of the image) become holes: a sparse file that reads back the
        // same. What lies between them is written up to the file's next 2 MB at a time, which the page cache takes as pages as large.
        const auto piece = [&](u64 at) { return std::min(kPiece - at % kPiece, hi - at); };
        const auto hole = [&](u64 at) { return std::memcmp(reinterpret_cast<const u8*>(at), kZero, piece(at)) == 0; };
        for (u64 at = lo, to; ok && at < hi; at = to) {
            to = at + piece(at);
            if (hole(at)) {
                continue;
            }
            while (to < hi && to % kHugePage != 0 && !hole(to)) {
                to += piece(to);
            }
            put(map_fd, reinterpret_cast<const u8*>(at), to - at, at - floor_u);
        }
        // (the first page has the end of the prelude in it)
        const u64 drop_lo = (lo + 4095) & ~u64(4095), drop_hi = hi & ~u64(4095);
        if (drop_hi > drop_lo) {
            madvise(reinterpret_cast<void*>(drop_lo), drop_hi - drop_lo, MADV_DONTNEED);
        }
    }
    code.DisableWriting();
    put(idx_fd, &h, sizeof h, 0);
    // On disk before they get their names: after a crash of the host a file can have its size and zeros for its content, and every
    // process would run those. The index last; whoever writes has the lock, and replaces what is not usable.
    return ok && ftruncate(map_fd, static_cast<off_t>(end_u - floor_u)) == 0 && fdatasync(map_fd) == 0 && fdatasync(idx_fd) == 0 &&
           rename(map_tmp.c_str(), map_path.c_str()) == 0 && rename(idx_tmp.c_str(), idx_path.c_str()) == 0;
}

// Speed 10: adopt a published, complete .idx without the image parse (see LoadPersistentCache). The file was written
// by a process with this layout (the name's hash), so its callbacks and offsets hold here.
bool A64EmitX64::MapStaticIndex(const std::string& idx_path, u8* begin) {
    const int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    IndexHeader h{};
    bool ok = fstat(fd, &st) == 0 && pread(fd, &h, sizeof h, 0) == static_cast<ssize_t>(sizeof h) &&
              std::memcmp(h.magic, kIndexMagic, 8) == 0 && h.complete == 1;
    const size_t len = h.Pages() + h.PagesSize();
    ok = ok && static_cast<size_t>(st.st_size) == len;
    void* m = ok ? mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (m == MAP_FAILED) {
        return false;
    }
    ImageDontDump(m, len);
    const u8* mb = static_cast<const u8*>(m);
    static_image.Reset();
    static_groups = reinterpret_cast<const StaticGroup*>(mb + h.Groups());
    static_image.code_begin = begin;
    static_image.map = m;
    static_image.map_len = len;
    static_image.blocks = reinterpret_cast<const StaticImage::Block*>(mb + h.Blocks());
    static_image.n_blocks = h.n_blocks;
    static_image.pages = h.n_pages ? reinterpret_cast<const u32*>(mb + h.Pages()) : nullptr;
    static_image.first_page = h.first_page;
    static_image.n_pages = h.n_pages;
    static_image.links = reinterpret_cast<const StaticImage::Link*>(mb + h.Links());
    static_image.n_links = h.n_links;
    static_image.dead.assign((h.n_blocks + 63) / 64, 0);
    static_image.active = true;
    const std::span cbs{reinterpret_cast<const u64*>(mb + h.Cbs()), static_cast<size_t>(h.n_cbs)};
    if (!FastmemUnchecked(conf)) {  // as in LoadPersistentCache
        code.EnableWriting();
        for (const u64 callback : cbs) {
            MakeFallback(callback & ~kInLoop);
        }
        code.DisableWriting();
    }
    fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), reinterpret_cast<const FastmemTable::StaticEntry*>(mb + h.Fastmem()), h.n_fm, cbs);
    return true;
}

std::string A64EmitX64::MemoryReport() const {
    const auto mb = [](double b) { return b / 1048576.0; };
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "block_descriptors %.1f (%zu) patch_information %.1f (%zu) block_ranges %.1f fastmem %.1f (%zu) "
                  "relocs %.1f lf_map %.1f sl_map %.1f static %zu blocks (%zu registered, %zu dead bits) %zu links %zu fm %s",
                  mb(block_descriptors.bucket_count() * (sizeof(IR::LocationDescriptor) + sizeof(BlockDescriptor) + 8)), block_descriptors.size(),
                  mb(patch_information.MemoryBytes()), patch_information.size(),
                  mb(block_ranges.MemoryBytes()),
                  mb(fastmem_patch_info.MemoryBytes()), fastmem_patch_info.size(),
                  mb(reloc_entries.capacity() * sizeof(RelocEntry)), mb(lf_map.MemoryBytes()), mb(sl_map.MemoryBytes()),
                  static_image.n_blocks, static_image.registered, static_image.dead.size() * 64, static_image.n_links,
                  fastmem_patch_info.static_size(), static_image.map ? "mapped" : (static_image.active ? "private" : "off"));
    // x86Sim RAM 3: fastmem faults (unchecked accesses with a tagged / out-of-range address, read-only pages)
    std::string r = buf;
    std::vector<std::pair<u64, u64>> top;
    for (const auto& [rip, n] : fault_sites) {
        top.emplace_back(n, rip);
    }
    std::sort(top.rbegin(), top.rend());
    r += fmt::format(" faults {} at {} sites, {} blocks checked", fastmem_faults, fault_sites.size(), checked_retranslations);
    for (size_t i = 0; i < top.size() && i < 4; i++) {
        u64 guest = 0;
        for (const auto& [loc, bd] : block_descriptors) {
            const u64 e = reinterpret_cast<u64>(bd.entrypoint);
            if (top[i].second >= e && top[i].second < e + bd.size) {
                guest = A64::LocationDescriptor{loc}.PC();
                break;
            }
        }
        r += fmt::format(" {:#x}x{} (block {:#x})", top[i].second, top[i].first, guest);
    }
    return r;
}

// Threads inside translated code go on in it after a ClearCache: its links and return sites lead to the dispatcher then.
void A64EmitX64::UnlinkAll() {
    code.EnableWriting();
    patch_information.ForEach([](u64, PatchInformation::Kind kind, CodePtr site, s32 stub) {
        if (kind == PatchInformation::REL32) {
            WriteRel32(site, nullptr, stub);
        }
    });
    code.DisableWriting();
}

void A64EmitX64::ClearCache() {
    EmitX64::ClearCache();
    flag_pages.clear();
    block_ranges.ClearCache();
    ClearFastDispatchTable();
    fastmem_patch_info.ClearDynamic();  // other threads may still run the image's code
    loop_code.clear();
    fastmem_recompile_markers.clear();
    reloc_entries.clear();
    final_jump.reset();
}

// A process uses a few of the fallbacks (MakeFallback), nearly each on a page of its own: 8 pages. They are the same in every process
// with the same addresses, so the first one makes all of them into a file, 5 MB, of which memory holds what is used. Each process makes
// one of each kind, order and size first, with all the addresses in them. The hash of these and of the build's ID is the file's name.
void A64EmitX64::ShareFallbacks(const std::string& aot_path) {
    const auto build = BuildId();
    if (!SharesPrelude() || build.empty() || !(personality(0xffffffff) & ADDR_NO_RANDOMIZE)) {  // (with ASLR every process has its own addresses)
        return;
    }
    const u64 begin = reinterpret_cast<u64>(fallbacks_begin);
    const u64 lo = (begin + 0xFFF) & ~u64(0xFFF), hi = (begin + fallbacks_made.size() * FallbackMap::kBytes) & ~u64(0xFFF);
    const auto for_each = [&](auto fn) {
        for (const FallbackMap* map : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
            for (const bool ordered : {false, true}) {
                for (const size_t bits : FallbackMap::kBits) {
                    for (int reg = 0; reg < 256; reg++) {
                        if (const auto function = (*map)[{ordered, bits, reg / 16, reg % 16}]) {
                            fn(mcl::bit_cast<u64>(function), reg == 0x88);
                        }
                    }
                }
            }
        }
    };
    code.EnableWriting();
    u64 hash = HashWords(HashWords(kHashStart, build.data(), build.size()), reinterpret_cast<const u8*>(&lo), sizeof lo);
    for_each([&](u64 function, bool sample) {
        if (sample) {
            MakeFallback(function);
            hash = HashWords(hash, reinterpret_cast<const u8*>(function), FallbackMap::kBytes);
        }
    });
    const int fd = OpenPublished(aot_path, hash, reinterpret_cast<const u8*>(lo), hi - lo, [&] {
        for_each([&](u64 function, bool) { MakeFallback(function); });
    });
    if (fd >= 0) {
        // what is run from now on has to be what this process makes itself
        void* const chk = mmap(nullptr, hi - lo, PROT_READ, MAP_PRIVATE, fd, 0);
        bool same = chk != MAP_FAILED;
        for_each([&](u64 function, bool sample) {
            if (same && sample && function >= lo && function + FallbackMap::kBytes <= hi) {
                same = std::memcmp(static_cast<const u8*>(chk) + (function - lo), reinterpret_cast<const void*>(function), FallbackMap::kBytes) == 0;
            }
        });
        if (chk != MAP_FAILED) {
            munmap(chk, hi - lo);
        }
        if (same && MapPublished(fd, lo, hi - lo)) {
            for (size_t i = (lo - begin + FallbackMap::kBytes - 1) / FallbackMap::kBytes; i < (hi - begin) / FallbackMap::kBytes; i++) {
                fallbacks_made[i] = true;
            }
        }
        close(fd);
    }
    code.DisableWriting();
}

size_t A64EmitX64::MakeImageFallbacks() {
    std::unique_lock lock{shared_mutex};
    const size_t before = fallbacks_made.count();
    code.EnableWriting();
    for (const u64 callback : fastmem_patch_info.StaticCallbacks()) {
        MakeFallback(callback & ~kInLoop);
    }
    code.DisableWriting();
    return fallbacks_made.count() - before;
}

size_t A64EmitX64::DropLiveTranslations(const std::vector<CodePtr>& pinned) {
    std::unique_lock lock{shared_mutex};
    if (block_descriptors.empty()) {
        return 0;
    }
    const u8* lo = nullptr;
    const u8* hi = nullptr;
    lf_map.Release();
    for (const auto& [desc, bd] : block_descriptors) {
        const u8* e = static_cast<const u8*>(bd.entrypoint);
        if (!lo || e < lo) {
            lo = e;
        }
        if (e + bd.size > hi) {
            hi = e + bd.size;
        }
    }
    if (static_image.active) {
        // A block that replaced a dead one of the image is linked from the image's code (PatchStaticSites): back to
        // the dispatcher, or those jumps go on into the pages released below.
        const CodePtr save_code_ptr = code.getCurr();
        code.EnableWriting();
        for (const auto& [desc, bd] : block_descriptors) {
            if (static_image.Index(desc.Value()) < static_image.n_blocks) {
                PatchStaticSites(desc, nullptr);
            }
        }
        code.SetCodePtr(save_code_ptr);
        code.DisableWriting();
    }
    decltype(block_descriptors){}.swap(block_descriptors);
    block_descriptors.max_load_factor(0.9f);
    patch_information.Release();
    block_ranges.ClearCache();
    fastmem_patch_info.ClearDynamic();
    loop_code.clear();
    decltype(fastmem_recompile_markers){}.swap(fastmem_recompile_markers);
    decltype(reloc_entries){}.swap(reloc_entries);
    ClearFastDispatchTable();
    // Their code: the whole pages within [lo, hi) of the main slab, but those of pinned code (the interpreter stub).
    // Live code is emitted after the static image, so lo is past it; new code goes on after the current end.
    const u8* slab_lo = static_cast<const u8*>(code.GetCodeBegin());
    const u8* slab_hi = code.MainCodeEnd();
    if (lo < slab_lo) {
        lo = slab_lo;
    }
    if (hi > slab_hi) {
        hi = slab_hi;
    }
    constexpr uintptr_t kPg = 4096;
    uintptr_t a = (reinterpret_cast<uintptr_t>(lo) + kPg - 1) & ~(kPg - 1);
    const uintptr_t b = reinterpret_cast<uintptr_t>(hi) & ~(kPg - 1);
    std::vector<uintptr_t> keep;
    for (CodePtr p : pinned) {
        const uintptr_t q = reinterpret_cast<uintptr_t>(p) & ~(kPg - 1);
        keep.push_back(q);
        keep.push_back(q + kPg);  // a stub that crosses a page
    }
    std::sort(keep.begin(), keep.end());
    size_t released = 0;
    for (const uintptr_t k : keep) {
        if (k < a || k >= b) {
            continue;
        }
        if (k > a) {
            madvise(reinterpret_cast<void*>(a), k - a, MADV_DONTNEED);
            released += k - a;
        }
        a = k + kPg;
    }
    if (a < b) {
        madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
        released += b - a;
    }
    return released;
}

bool A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
    auto locations = block_ranges.InvalidateRanges(ranges);
    if (static_image.active) {
        // static blocks keep no guest length either: any whose start is within kCachedBlockReach before the range
        for (const auto& r : ranges) {
            const u64 first = boost::icl::first(r), last = boost::icl::last(r);
            if (last < first) {
                continue;
            }
            const u64 lo = first >= kCachedBlockReach - 1 ? first - (kCachedBlockReach - 1) : 0;
            const u64 hi = last;
            const StaticImage::Block key{lo, 0, 0};
            for (const auto* b = std::lower_bound(static_image.blocks, static_image.blocks + static_image.n_blocks, key, StaticImage::BlockLess);
                 b != static_image.blocks + static_image.n_blocks && StaticImage::Pc(b->desc) <= hi; b++) {
                if (!static_image.Dead(static_cast<size_t>(b - static_image.blocks))) {
                    locations.insert(IR::LocationDescriptor{b->desc});
                }
            }
            // and those whose look-ahead read code here (FLAGS_PAGE records, among the links by target)
            const auto by_target = [](const StaticImage::Link& l, u64 t) { return l.target < t; };
            for (const auto* l = std::lower_bound(static_image.links, static_image.links + static_image.n_links, (first & ~u64(0xFFF)) | 1, by_target);
                 l != static_image.links + static_image.n_links && l->target <= ((last & ~u64(0xFFF)) | 1); l++) {
                if (l->Kind() == PatchInformation::FLAGS_PAGE) {
                    if (const auto desc = StaticImageBlockStartingAt(l->site_off)) {
                        locations.insert(IR::LocationDescriptor{*desc});
                    }
                }
            }
        }
    }
    // X86SIM_A64_INVAL_DEBUG=<path prefix> (debug): blocks found per range invalidation, to <prefix>.<pid>
    if (static const bool dbg = std::getenv("X86SIM_A64_INVAL_DEBUG") != nullptr; dbg) {
        size_t known = 0;
        for (const auto& l : locations) known += block_descriptors.count(l);
        static FILE* df = std::fopen((std::string(std::getenv("X86SIM_A64_INVAL_DEBUG")) + "." + std::to_string(getpid())).c_str(), "a");
        if (df) {
            std::fprintf(df, "a64 invalidate: %zu ranges [%#llx..] -> %zu locations, %zu registered\n", ranges.iterative_size(),
                         ranges.empty() ? 0ull : static_cast<unsigned long long>(boost::icl::first(*ranges.begin())), locations.size(), known);
            std::fflush(df);
        }
    }
    if (locations.empty()) {
        return false;
    }
    AddRestOfLoops(locations);
    InvalidateBasicBlocks(locations);
    return true;
}

// A loop with a register map of its own goes as a whole, with the block that goes into it: translated again it may get another map, and
// that block would only lead back to itself.
void A64EmitX64::AddRestOfLoops(tsl::robin_set<IR::LocationDescriptor>& locations) const {
    const auto known = [this](const IR::LocationDescriptor& l) { return block_descriptors.count(l) || (static_image.active && static_image.Index(l.Value()) < static_image.n_blocks); };
    std::vector<A64::LocationDescriptor> entries;
    for (const auto& l : locations) {
        const A64::LocationDescriptor location{l};
        if (const auto head = location.LoopHead()) {
            entries.push_back(location.SetPC(*head));
        } else if (location.PC() >> A64::LocationDescriptor::loop_shift == 0 && known(location.InLoop(location.PC()))) {
            entries.push_back(location);
        }
    }
    std::sort(entries.begin(), entries.end(), std::less<A64::LocationDescriptor>{});
    entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
    for (const auto& entry : entries) {
        locations.insert(entry);
        for (u64 i = 0; i <= A64::LocationDescriptor::max_loop_distance; i++) {
            if (const IR::LocationDescriptor l = entry.AdvancePC(static_cast<int>(i * 4)).InLoop(entry.PC()); known(l)) {
                locations.insert(l);
            }
        }
    }
}

namespace {
__attribute__((target("sse4.2"))) u64 FastDispatchCrc(u64 desc, u64 table) {
    return _mm_crc32_u64(desc, table);
}
}  // namespace

// Same slot as the emitted lookup: crc32(desc, table address) (SSE4.2) & mask, mask in bytes.
A64EmitX64::FastDispatchEntry* A64EmitX64::FastDispatchSlot(u64 location_descriptor, size_t entries) const {
    const u64 base = reinterpret_cast<u64>(fast_dispatch_table.data);
    u64 h = location_descriptor;
    if (code.HasHostFeature(HostFeature::SSE42)) {
        h = FastDispatchCrc(location_descriptor, base);
    }
    return reinterpret_cast<FastDispatchEntry*>(base + (static_cast<u32>(h) & static_cast<u32>((entries - 1) << 4)));
}

bool A64EmitX64::GetBlockFillsFastDispatch() {
    // Speed 9: on by default (X86SIM_A64_GETBLOCK_FD=0 turns it off). Speed 7/8's cold-boot crashes with it were the
    // probe's torn 16-byte read (see FastDispatchLoad16). It changes the dispatcher's miss path (prelude size), so an
    // AOT image only loads in processes with the same setting.
    static const bool on = !(std::getenv("X86SIM_A64_GETBLOCK_FD") && std::atoi(std::getenv("X86SIM_A64_GETBLOCK_FD")) == 0);
    return on;
}

// x86Sim Speed 9: one 16-byte access each, in asm. clang compiled _mm_load_si128 + the two extracts into two 8-byte
// loads (key, then code): when another thread refilled the same slot in between, the probe matched location A's key
// and returned block B's code (X86SIM_A64_GETBLOCK_FD_VERIFY found swapped pairs; the guest jumped into the heap or
// got NULL back: the Speed 7/8 GetBlock probe crashes).
static inline __m128i FastDispatchLoad16(const void* p) {
    __m128i v;
    asm volatile("movdqa %1, %0" : "=x"(v) : "m"(*static_cast<const __m128i*>(p)));
    return v;
}

static inline void FastDispatchStore16(void* p, __m128i v) {
    asm volatile("movdqa %1, %0" : "=m"(*static_cast<__m128i*>(p)) : "x"(v) : "memory");
}

CodePtr A64EmitX64::FastDispatchProbe(u64 location_descriptor) const {
    const __m128i v = FastDispatchLoad16(FastDispatchSlot(location_descriptor, __atomic_load_n(&fast_dispatch_entries, __ATOMIC_RELAXED)));
    if (~static_cast<u64>(_mm_cvtsi128_si64(v)) != location_descriptor) {
        return nullptr;
    }
    return reinterpret_cast<CodePtr>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v)));
}

// An entry is only ever where the size in use puts it, and the rest of the table is empty: a thread that still looks with the
// size before finds it there, or nothing, and asks GetBlock.
void A64EmitX64::UseFastDispatchEntries(size_t n) {
    __atomic_store_n(&fast_dispatch_entries, n, __ATOMIC_RELAXED);
    __atomic_store_n(fast_dispatch_mask, static_cast<u32>((n - 1) << 4), __ATOMIC_RELAXED);
}

void A64EmitX64::GrowFastDispatchTable() {
    const size_t n = fast_dispatch_entries;
    for (FastDispatchEntry* entry = fast_dispatch_table.data; entry != fast_dispatch_table.data + n; entry++) {
        const __m128i v = FastDispatchLoad16(entry);
        const u64 key = static_cast<u64>(_mm_cvtsi128_si64(v));
        if (FastDispatchEntry* const to = FastDispatchSlot(~key, 2 * n); key != 0 && to != entry) {
            FastDispatchStore16(to, v);
            FastDispatchStore16(entry, _mm_setzero_si128());
        }
    }
    UseFastDispatchEntries(2 * n);
}

void A64EmitX64::FastDispatchFill(u64 location_descriptor, CodePtr code_ptr) {
    const u64 had = ~__atomic_load_n(&FastDispatchSlot(location_descriptor, fast_dispatch_entries)->location_descriptor, __ATOMIC_RELAXED);
    if (had == ~u64(0) && ++fast_dispatch_used > fast_dispatch_entries / 16 && fast_dispatch_entries < fast_dispatch_table.size) {
        GrowFastDispatchTable();
    }
    FastDispatchStore16(FastDispatchSlot(location_descriptor, fast_dispatch_entries),
                        _mm_set_epi64x(static_cast<s64>(reinterpret_cast<u64>(code_ptr)), static_cast<s64>(~location_descriptor)));
}

void A64EmitX64::ClearFastDispatchTable() {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        return;
    }
    // x86Sim: keys are stored inverted (empty = all-zero bytes), so a clear drops the pages instead of writing 4 MB
    // per process; a concurrent reader sees either the old entry or zeros (a miss).
    if (FastDispatchGrows()) {
        UseFastDispatchEntries(kFirstFastDispatchEntries);
        fast_dispatch_used = 0;
    }
    madvise(fast_dispatch_table.data, fast_dispatch_table.Bytes(), MADV_DONTNEED);
    // after it, see GenTerminalHandlers
    _mm_mfence();
    for (A64JitState* const t : threads) {
        for (size_t i = 0; i < t->dispatch.size(); i++) {
            __atomic_store_n(&t->dispatch[i].pc, A64JitState::NoDispatch(i), __ATOMIC_RELEASE);
        }
    }
}

void A64EmitX64::AddThread(A64JitState& state) {
    std::unique_lock lock{shared_mutex};
    threads.push_back(&state);
}

void A64EmitX64::RemoveThread(A64JitState& state) {
    std::unique_lock lock{shared_mutex};
    std::erase(threads, &state);
}

void A64EmitX64::EmitPinnedStore(std::pair<size_t, size_t> which) {
    pins.ForEach([this](int guest, int host) {
        if (guest == 32) {
            code.mov(dword[r15 + GuestRegOffset(guest)], Xbyak::Reg32{host});
        } else {
            code.mov(qword[r15 + GuestRegOffset(guest)], Xbyak::Reg64{host});
        }
    }, which.first, which.second);
}
void A64EmitX64::EmitPinnedLoad(std::pair<size_t, size_t> which, std::optional<HostLoc> except) {
    pins.ForEach([&](int guest, int host) {
        if (static_cast<HostLoc>(host) == except) {
            return;
        }
        if (guest == 32) {
            code.mov(Xbyak::Reg32{host}, dword[r15 + GuestRegOffset(guest)]);
        } else {
            code.mov(Xbyak::Reg64{host}, qword[r15 + GuestRegOffset(guest)]);
        }
    }, which.first, which.second);
}
void A64EmitX64::LoadGuestX(const Xbyak::Reg64& dst, int guest) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(dst, *p);
    } else {
        code.mov(dst, qword[r15 + GuestRegOffset(guest)]);
    }
}
void A64EmitX64::StoreGuestX(int guest, const Xbyak::Reg64& src) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(*p, src);
    } else {
        code.mov(qword[r15 + GuestRegOffset(guest)], src);
    }
}

bool A64EmitX64::HasLoopMaps() const {
    static const bool enabled = [] { const char* e = std::getenv("X86SIM_A64_LOOPS"); return !e || std::atoi(e) != 0; }();
    return enabled && conf.shared_translations && FastmemUnchecked(conf) && exception_handler.SupportsFastmem() && conf.pinned_regs.size() == A64::PinnedRegisters::kMost &&
           conf.HasOptimization(OptimizationFlag::BlockLinking) && code.HostCallStack() && code.HasHostFeature(HostFeature::AVX) && !conf.enable_cycle_counting &&
           !conf.check_halt_on_memory_access && !conf.page_table &&
           !conf.recompile_on_fastmem_failure && !conf.recompile_on_exclusive_fastmem_failure;  // those take single blocks away: see SaveChunk
}

// The registers of the loop in place of those that are there elsewhere, and back. Moves alone: the host flags stay.
void A64EmitX64::EmitEnterLoop() {
    ASSERT(loop);
    loop->x.ForEach([&, i = size_t{0}](int guest, int host) mutable {
        const std::optional<int> had = i < conf.pinned_regs.size() ? std::optional{conf.pinned_regs.Guest(i)} : std::nullopt;
        i++;
        if (had == guest) {
            return;
        }
        if (had) {
            code.mov(qword[r15 + GuestRegOffset(*had)], Xbyak::Reg64{host});
        }
        code.mov(Xbyak::Reg64{host}, qword[r15 + GuestRegOffset(guest)]);
    });
    for (int i = 0; i < 16; i++) {
        if (const int vec = loop->v[static_cast<size_t>(i)]; vec != LoopMap::kNoVec) {
            code.vmovaps(Xbyak::Xmm{i}, xword[r15 + JSO(vec) + 16 * vec]);
        }
    }
}

void A64EmitX64::EmitLeaveLoop() {
    ASSERT(loop);
    loop->x.ForEach([&, i = size_t{0}](int guest, int host) mutable {
        const std::optional<int> had = i < conf.pinned_regs.size() ? std::optional{conf.pinned_regs.Guest(i)} : std::nullopt;
        i++;
        if (had == guest) {
            return;
        }
        if (loop->x_written >> guest & 1) {
            code.mov(qword[r15 + GuestRegOffset(guest)], Xbyak::Reg64{host});
        }
        if (had) {
            code.mov(Xbyak::Reg64{host}, qword[r15 + GuestRegOffset(*had)]);
        }
    });
    for (int i = 0; i < 16; i++) {
        if (const int vec = loop->v[static_cast<size_t>(i)]; vec != LoopMap::kNoVec && (loop->v_written >> vec & 1)) {
            code.vmovaps(xword[r15 + JSO(vec) + 16 * vec], Xbyak::Xmm{i});
        }
    }
}

// A64JitState::store_pinned and load_pinned, for all code but that of loops with a map of their own
void A64EmitX64::GenPinnedRoutines() {
    code.align();
    Xbyak::Label store, load;
    pinned_routines[0] = code.getCurr();
    code.L(store);
    EmitPinnedStore();
    code.ret();
    pinned_routines[1] = code.getCurr();
    code.L(load);
    EmitPinnedLoad();
    code.ret();
    pinned_routines_done = code.getCurr();
    code.push(rax);
    code.lea(rax, ptr[code.rip + store]);
    code.mov(qword[r15 + JSO(store_pinned)], rax);
    code.lea(rax, ptr[code.rip + load]);
    code.mov(qword[r15 + JSO(load_pinned)], rax);
    code.pop(rax);
    code.ret();
}

// ... and for the block of such a loop, at its end. What stores them also tells LoadLoopRegisters what is where.
void A64EmitX64::EmitLoopRoutines() {
    const u8* const store = code.getCurr();
    EmitPinnedStore();
    for (int i = 0; i < 16; i++) {
        if (const int vec = loop->v[static_cast<size_t>(i)]; vec != LoopMap::kNoVec) {
            code.vmovaps(xword[r15 + JSO(vec) + 16 * vec], Xbyak::Xmm{i});
        }
    }
    code.ret();
    const u8* const load = code.getCurr();
    EmitPinnedLoad();
    code.jmp(pinned_routines_done);
    const u8* const end = code.getCurr();
    code.dw(static_cast<u16>(load - store));
    code.dw(static_cast<u16>(end - load));
    code.int3();
}

// Of an instruction's ModRM byte, where REX.B or VEX.B makes its base r15: that there is no index, and the bytes of the displacement
static constexpr bool IsR15Relative(u8 modrm) {
    return (modrm & 7) == 7 && modrm >> 6 != 3;
}
static constexpr size_t DisplacementSize(u8 modrm) {
    return modrm >> 6 == 0 ? 0 : modrm >> 6 == 1 ? 1 : 4;
}

std::array<const void*, 2> A64EmitX64::LoopRoutines(u64 rip) {
    const auto of = [](const u8* end) {
        u16 store, load;
        std::memcpy(&store, end - kLoopTrailer, 2);
        std::memcpy(&load, end - kLoopTrailer + 2, 2);
        return std::array<const void*, 2>{end - kLoopTrailer - load - store, end - kLoopTrailer - load};
    };
    const auto in_a_loop = [](u64 descriptor) { return A64::LocationDescriptor{IR::LocationDescriptor{descriptor}}.LoopHead().has_value(); };
    if (auto it = loop_code.upper_bound(rip); it != loop_code.begin()) {
        --it;
        if (rip < it->first + it->second) {
            return of(reinterpret_cast<const u8*>(it->first + it->second));
        }
    }
    if (static_image.active && rip >= reinterpret_cast<u64>(static_image.code_begin)) {
        if (const auto i = StaticImageIndexAt(rip - reinterpret_cast<u64>(static_image.code_begin), true); i && in_a_loop(static_image.blocks[*i].desc)) {
            const auto& b = static_image.blocks[*i];
            return of(static_image.code_begin + b.off + b.size);
        }
    }
    return {};
}

bool A64EmitX64::LoadLoopRegisters(A64JitState& state, u64 rip, const std::array<u64, 16>& host, const void* xmm) {
    const auto* p = static_cast<const u8*>(LoopRoutines(rip)[0]);
    if (!p) {
        return false;
    }
    u8* const r15_points_to = reinterpret_cast<u8*>(&state) + A64JitState::kR15Bias;
    const auto displacement = [](const u8* modrm) {
        s32 disp = 0;
        if (const size_t size = DisplacementSize(*modrm); size == 1) {
            disp = static_cast<s8>(modrm[1]);
        } else if (size == 4) {
            std::memcpy(&disp, modrm + 1, 4);
        }
        return disp;
    };
    while (*p != 0xC3) {
        if (*p == 0xC4) {  // vmovaps [r15 + disp], xmm
            const size_t reg = (p[3] >> 3 & 7) | (p[1] & 0x80 ? 0 : 8);
            std::memcpy(r15_points_to + displacement(p + 4), static_cast<const u8*>(xmm) + 16 * reg, 16);
            p += 5 + DisplacementSize(p[4]);
        } else {  // mov [r15 + disp], r64
            const size_t reg = (p[2] >> 3 & 7) | (p[0] & 4 ? 8 : 0);
            std::memcpy(r15_points_to + displacement(p + 2), &host[reg], 8);
            p += 3 + DisplacementSize(p[2]);
        }
    }
    return true;
}

// Its number is changed while threads run it (UseFastDispatchEntries), so it lies within 8 aligned bytes
void A64EmitX64::EmitFastDispatchMask(Xbyak::Reg32 reg) {
    while ((code.getCurr<u64>() + 2) % 8 > 4) {
        code.nop();
    }
    code.and_(reg, static_cast<u32>((fast_dispatch_entries - 1) << 4));
    fast_dispatch_mask = reinterpret_cast<u32*>(code.getCurr<u64>() - 4);
}

void A64EmitX64::GenTerminalHandlers() {
    // PC ends up in rdx, location_descriptor ends up in rbx
    const auto calculate_location_descriptor = [this] {
        // This calculation has to match up with A64::LocationDescriptor::UniqueHash
        // TODO: Optimization is available here based on known state of fpcr.
        code.mov(rdx, qword[r15 + JSO(pc)]);
        code.mov(rcx, A64::LocationDescriptor::pc_mask);
        code.and_(rcx, rdx);
        code.mov(ebx, dword[r15 + JSO(fpcr)]);
        code.and_(ebx, A64::LocationDescriptor::fpcr_mask);
        code.shl(rbx, A64::LocationDescriptor::fpcr_shift);
        code.or_(rbx, rcx);
    };

    Xbyak::Label fast_dispatch_cache_miss, rsb_cache_miss, call_stack_miss, rsb_cache_miss_entry;

    code.align();
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    if (code.HostCallStack()) {
        code.mov(rax, qword[r15 + JSO(pc)]);
        code.cmp(rax, qword[rsp + 8]);
        code.jne(call_stack_miss);
        code.ret();
        code.align();
        terminal_handler_call_stack_miss = code.getCurr<const void*>();
        code.L(call_stack_miss);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ResetCallStack();
        if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
            code.jmp(rsb_cache_miss_entry, code.T_NEAR);
        } else {
            code.jmp(code.GetReturnFromRunCodeAddress());
        }

        // A call that found no room: a halt (the guest PC is stored), or the calls really reach the limit: forget them.
        // rax: the call site, to go on.
        Xbyak::Label halted, room;
        if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
            code.align();
            terminal_handler_br_check = code.getCurr<const void*>();  // the same for a br, which goes on in the dispatcher
            code.cmp(rsp, qword[r15 + JSO(call_stack_limit)]);
            code.jae(rsb_cache_miss_entry, code.T_NEAR);
            code.lea(rax, ptr[code.rip + rsb_cache_miss_entry]);
        }
        terminal_handler_call_check = code.getCurr<const void*>();
        code.mov(rcx, qword[r15 + JSO(call_stack_base)]);
        code.sub(rcx, static_cast<u32>(BlockOfCode::kCallStackBytes));
        code.xchg(qword[r15 + JSO(call_stack_limit)], rcx);
        code.cmp(dword[r15 + JSO(halt_reason)], 0);
        code.jne(halted);
        code.cmp(rsp, qword[r15 + JSO(call_stack_limit)]);
        code.jae(room);
        code.ResetCallStack();
        code.L(room);
        code.mov(rcx, rax);
        code.mov(rax, qword[r15 + JSO(pc)]);  // (pc_in_rax)
        code.jmp(rcx);
        code.L(halted);
        code.jmp(code.GetForceReturnFromRunCodeAddress());

        for (int i = 0; i < 16; i++) {
            if (i == rsp.getIdx() || i == r15.getIdx()) {
                continue;
            }
            const Xbyak::Reg64 from{i};
            call_stack_miss_from[static_cast<size_t>(i)] = i == 0 ? terminal_handler_call_stack_miss : code.getCurr<const void*>();
            if (i != 0) {
                code.mov(rax, from);
                code.jmp(terminal_handler_call_stack_miss);
            }
            if (terminal_handler_br_check) {
                br_check_from[static_cast<size_t>(i)] = code.getCurr<const void*>();
                code.mov(qword[r15 + JSO(pc)], from);
                code.jmp(terminal_handler_br_check);
            }
        }
    }
    calculate_location_descriptor();
    code.mov(eax, dword[r15 + JSO(rsb_ptr)]);
    code.sub(eax, 1);
    code.and_(eax, u32(A64JitState::RSBPtrMask));
    code.mov(dword[r15 + JSO(rsb_ptr)], eax);
    code.cmp(rbx, qword[r15 + JSO(rsb_location_descriptors) + rax * sizeof(u64)]);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jne(rsb_cache_miss, code.T_NEAR);
    } else {
        code.jne(code.GetReturnFromRunCodeAddress());
    }
    code.mov(rax, qword[r15 + JSO(rsb_codeptrs) + rax * sizeof(u64)]);
    code.jmp(rax);
    PerfMapRegister(terminal_handler_pop_rsb_hint, code.getCurr(), "a64_terminal_handler_pop_rsb_hint");

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        code.L(rsb_cache_miss_entry);
        calculate_location_descriptor();
        code.L(rsb_cache_miss);
        EmitPinnedStore(kPinnedNotKept);  // room to work
        // Prelude (before GetCodeBegin): not in the persistent slab; no reloc entry needed.
        code.mov(rsi, reinterpret_cast<u64>(fast_dispatch_table.data));  // Perf 14: not r12 (pinned)
        code.mov(rdx, rbx);
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(rdx, rsi);
        }
        EmitFastDispatchMask(edx);
        code.lea(rdx, ptr[rsi + rdx]);
        if (conf.shared_translations) {
            // Entries are read and written as one aligned 16-byte access (atomic on AVX-capable x86): another
            // thread may be replacing the entry. xmm0/xmm1 are dead between blocks.
            // The entry goes to the thread's own table too. Another thread may be invalidating the block: it clears this table's
            // entry first, then the thread's if it is for this PC (Unpatch). So the thread says first which PC it is about to
            // enter (its complement, which no branch goes to), then looks here, and it stays only if nobody took it out since.
            // No guest code runs on this thread between the mark and the store, nor between a probe's compare and its jump: an
            // embedder takes signals, suspensions and debugger stops when Run() returns (libarm64jit signals.cpp, ikernel's
            // idroid_signal_entry), and a guest fault handler runs nested only from a guest access, which neither makes.
            Xbyak::Label shared_miss, other_fpcr, found;
            code.mov(r8, rbx);
            code.not_(r8);
            code.mov(r9, rbx);
            code.shr(r9, 56);  // above the PC: the FPCR
            code.mov(r9d, 0);
            code.jnz(other_fpcr);
            code.mov(ecx, ebx);
            code.and_(ecx, static_cast<u32>((A64JitState::kDispatchEntries - 1) * 4));
            code.lea(r9, ptr[r15 + rcx * 4 + JSO(dispatch)]);
            code.mov(rcx, r8);
            code.xchg(qword[r9], rcx);
            code.L(other_fpcr);
            code.movdqa(xmm0, xword[rdx]);
            code.movq(rax, xmm0);
            code.cmp(r8, rax);
            code.jne(shared_miss, code.T_NEAR);
            code.pextrq(rdx, xmm0, 1);
            code.test(r9, r9);
            code.jz(found);
            code.mov(qword[r9 + offsetof(A64JitState::Dispatch, code)], rdx);
            code.lock();
            code.cmpxchg(qword[r9], rbx);  // (rax: the complement)
            code.L(found);
            EmitPinnedLoad(kPinnedNotKept);
            code.jmp(rdx);
            code.L(shared_miss);
            if (!GetBlockFillsFastDispatch()) {
                code.push(rdx);  // Perf 14: rdx (the entry) is caller-saved; rbp is a pinned guest register
                code.sub(rsp, 8);
            }
            code.LookupBlock(false);
            if (!GetBlockFillsFastDispatch()) {
                code.add(rsp, 8);
                code.pop(rdx);
            }
            // Speed 8: GetBlock fills the entry, with the shared mutex held; a store here after LookupBlock could put
            // back a block that another thread invalidated meanwhile.
            if (!GetBlockFillsFastDispatch()) {
                code.not_(rbx);
                code.movq(xmm0, rbx);
                code.not_(rbx);
                code.movq(xmm1, rax);
                code.punpcklqdq(xmm0, xmm1);
                code.movdqa(xword[rdx], xmm0);
            }
            EmitPinnedLoad(kPinnedNotKept);
            code.jmp(rax);
        }
        code.mov(rax, qword[rdx + offsetof(FastDispatchEntry, location_descriptor)]);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.jne(fast_dispatch_cache_miss);
        code.jmp(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)]);
        code.L(fast_dispatch_cache_miss);
        code.not_(rbx);
        code.mov(qword[rdx + offsetof(FastDispatchEntry, location_descriptor)], rbx);
        code.not_(rbx);
        code.push(rdx);
        code.sub(rsp, 8);
        code.LookupBlock();
        code.add(rsp, 8);
        code.pop(rdx);
        code.mov(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)], rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");

        code.align();
        fast_dispatch_table_lookup = code.getCurr<FastDispatchEntry& (*)(u64)>();
        code.mov(code.ABI_PARAM2, reinterpret_cast<u64>(fast_dispatch_table.data));
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(code.ABI_PARAM1, code.ABI_PARAM2);
        }
        code.and_(code.ABI_PARAM1.cvt32(), static_cast<u32>((fast_dispatch_table.size - 1) << 4));  // (only where the table does not grow)
        code.lea(code.ABI_RETURN, code.ptr[code.ABI_PARAM2 + code.ABI_PARAM1]);
        code.ret();
        PerfMapRegister(fast_dispatch_table_lookup, code.getCurr(), "a64_fast_dispatch_table_lookup");
    }

    // x86Sim Load 1: the tails of shared (AOT image) link sites. An unlinked site is `mov rax, pc` (its patchable head)
    // then one jcc/jmp here; these store rax as the guest PC and go on to the fast dispatch probe or out of the run
    // loop. The `mov [r15 + pc], rax` was 7 bytes in every exit, dead once linked (~a fifth of the bytes of hot code
    // lines with the alignment padding), in the image code the AOT slab cannot fit all of.
    // The thread's dispatch table first: links of the image to code outside it are never linked (PatchStaticSites), and a few
    // functions that every process translates for itself take nearly all of them.
    code.align();
    terminal_handler_store_pc_dispatch = code.getCurr<const void*>();
    if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        Xbyak::Label miss;
        code.test(dword[r15 + JSO(fpcr)], static_cast<u32>(A64::LocationDescriptor::fpcr_mask));  // see InlineDispatch
        code.jnz(miss, code.T_NEAR);
        const Xbyak::Address to = EmitDispatchProbe(rax);
        code.jne(miss, code.T_NEAR);
        code.jmp(to);
        code.L(miss);
    }
    code.mov(qword[r15 + JSO(pc)], rax);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch) && terminal_handler_fast_dispatch_hint) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
}

void A64EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }
    if (code.HostCallStack()) {
        if (!static_cast<A64EmitContext&>(ctx).IsSingleStep()) {
            pending_call = IR::LocationDescriptor{inst->GetArg(0).GetU64()};
        }
        return;
    }

    EmitX64::EmitPushRSB(ctx, inst);
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (check_bit_flag_only) {  // x86Sim: the CheckBit terminal right after branches on the host flag
        return;
    }
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt8();
    if (code.HostCallStack()) {
        code.mov(code.byte[r15 + JSO(spill.check_bit)], to_store);
        return;
    }
    code.mov(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], to_store);
}

// x86Sim: tiered translation (UserConfig::interpret_threshold): the code GetBlock hands out for a block that runs in the
// interpreter. Entered like a block (from the dispatcher, whose stack layout it keeps), it stores the pinned guest
// registers and NZCV (Perf 14) to the JIT state, calls fn (the interpreter, on the JIT state), loads them back and
// returns to the dispatcher, which looks up the PC the interpreter stopped at. It is in no block map: nothing links to it.
CodePtr A64EmitX64::EmitInterpStub(const void* fn) {
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };
    code.align();
    const CodePtr entry = code.getCurr<CodePtr>();
    EmitPinnedStore();
    code.mov(rax, reinterpret_cast<u64>(fn));
    code.call(rax);
    EmitPinnedLoad();
    code.jmp(code.GetReturnFromRunCodeAddress(), code.T_NEAR);
    return entry;
}

// x86Sim: side exits (TranslationOptions::max_side_exits). The taken path is the target's link, as a LinkBlock
// terminal emits it (patchable, with the halt check of a backward link); it may clobber anything, since the block is
// left there. The path not taken jumps over it and keeps every register: RAX, EmitCond's and the link's scratch, is
// reserved first so no live value is in it.
void A64EmitX64::EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target) {
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    EmitTerminal(IR::Term::LinkBlock{target}, ctx.Location().SetSingleStepping(false), false);
}

void A64EmitX64::EmitA64SideExitIf(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const IR::Cond cond = args[0].GetImmediateCond();
    const IR::LocationDescriptor target{args[1].GetImmediateU64()};
    ASSERT(cond != IR::Cond::AL && cond != IR::Cond::NV);
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);  // a mov at most: the host flags (host_flags_hold_nzcv) survive
    // EQ/NE, CS/CC, ... GT/LE: the inverse condition is the pair's other half
    Xbyak::Label stay = EmitCond(static_cast<IR::Cond>(static_cast<int>(cond) ^ 1));
    EmitSideExitLink(ctx, target);
    code.L(stay);
}

void A64EmitX64::EmitA64SideExitIfBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool when = args[1].GetImmediateU1();
    const IR::LocationDescriptor target{args[2].GetImmediateU64()};
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg8 bit = ctx.reg_alloc.UseGpr(args[0]).cvt8();  // (movs at most: the flags survive)
    Xbyak::Label stay;
    // ZF = the bit when it comes from the IsZero right before (its test), else ZF = !bit
    const bool zf_set_when_bit = side_exit_zf_is_bit;
    if (!zf_set_when_bit) {
        code.test(bit, bit);
    }
    if (when == zf_set_when_bit) {
        code.jnz(stay, code.T_NEAR);  // bit == when <=> ZF == 1 here: stay when ZF == 0
    } else {
        code.jz(stay, code.T_NEAR);
    }
    EmitSideExitLink(ctx, target);
    code.L(stay);
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    if (nzcv_pinned) {
        code.mov(result, *nzcv_pinned);
    } else {
        code.mov(result, dword[r15 + JSO(cpsr_nzcv)]);
    }
    code.shr(result, NZCV::x64_c_flag_bit);
    code.not_(result);
    code.and_(result, 1);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr().cvt32();

    if (nzcv_pinned) {
        code.mov(nzcv_raw, *nzcv_pinned);
    } else {
        code.mov(nzcv_raw, dword[r15 + JSO(cpsr_nzcv)]);
    }
    code.xor_(nzcv_raw, NZCV::x64_borrow);

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    code.xor_(nzcv_raw, NZCV::x64_borrow);
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, nzcv_raw);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], nzcv_raw);
    }
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (ctx.FlagsOnly(inst)) {
        return;
    }
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, to_store);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], to_store);
    }
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        ctx.reg_alloc.DefineValue(inst, *p);
        return;
    }

    if (ctx.reg_alloc.DefineStored(inst, static_cast<size_t>(reg))) {
        return;
    }
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        ctx.reg_alloc.DefineValue(inst, *p);
        return;
    }

    if (ctx.reg_alloc.DefineStored(inst, static_cast<size_t>(reg))) {
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    code.mov(result, qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    if (GetVec(ctx, inst, vec)) {
        return;
    }
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movd(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
    ctx.reg_alloc.SetHome(result, vec, 32);
    ctx.upper_zero.emplace_back(inst, 32);
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    if (GetVec(ctx, inst, vec)) {
        return;
    }
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movq(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
    ctx.upper_zero.emplace_back(inst, 64);
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    if (GetVec(ctx, inst, vec)) {
        return;
    }
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    if (inst->UseCount() == 1 && code.HasHostFeature(HostFeature::AVX)) {
        const auto next = std::next(IR::Block::iterator{*inst});
        const IR::Opcode op = next == ctx.block.end() ? IR::Opcode::Void : next->GetOpcode();
        if ((op == IR::Opcode::VectorGetElement32 || op == IR::Opcode::VectorGetElement64) && next->GetArg(0).GetInst() == inst && next->GetArg(1).GetU8() == 0) {
            op == IR::Opcode::VectorGetElement32 ? code.vmovd(result, dword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)]) : code.vmovq(result, qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)]);
            ctx.reg_alloc.DefineValue(inst, result);
            ctx.upper_zero.emplace_back(inst, op == IR::Opcode::VectorGetElement32 ? 32 : 64);
            return;
        }
    }
    code.movaps(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
    ctx.reg_alloc.SetHome(result, vec, 128);
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    if (const auto p = PinnedHost(31)) {
        ctx.reg_alloc.DefineValue(inst, *p);
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    code.mov(result, qword[r15 + JSO(sp)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 + JSO(fpcr)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.stmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
    code.CallFunction(GetFPSRImpl);
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (inst == set_in_place) {
        set_in_place = nullptr;
        return;
    }
    if (inst->GetArg(0).GetA64RegRef() == A64::Reg::R30) {
        x30_stored.reset();
    }
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        if (ctx.reg_alloc.IsIn(args[1], *p) && ctx.IsZeroExtended32(inst->GetArg(1))) {
            return;  // computed there (ResultHint)
        }
        ctx.reg_alloc.FreePinned(*p);
        if (args[1].IsImmediate()) {
            code.mov(p->cvt32(), static_cast<u32>(args[1].GetImmediateU64()));
        } else {
            OpArg value = ctx.reg_alloc.UseOpArg(args[1]);
            value.setBit(32);
            code.mov(p->cvt32(), *value);
        }
        return;
    }
    ctx.reg_alloc.FreeStored(static_cast<size_t>(reg));
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (ctx.IsZeroExtended32(inst->GetArg(1)) && !args[1].IsInXmm()) {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);  // x86Sim: zero-extended already
        ctx.reg_alloc.SetHome(to_store, static_cast<size_t>(reg));
    } else {
        // TODO: zext tracking, xmm variant
        if (args[1].IsInGpr()) {
            const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[1]);
            const Xbyak::Reg64 to_store = ctx.reg_alloc.ScratchGpr();
            code.mov(to_store.cvt32(), value.cvt32());
            code.mov(addr, to_store);
            return;
        }
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseScratchGpr(args[1]);
        code.mov(to_store.cvt32(), to_store.cvt32());
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (const auto* pair = ctx.PairMoveOf(inst); (pair && pair->done) || inst == set_in_place) {
        set_in_place = nullptr;
        return;
    }
    if (inst->GetArg(0).GetA64RegRef() == A64::Reg::R30) {
        x30_stored = args[1].IsImmediate() ? std::optional{args[1].GetImmediateU64()} : std::nullopt;
    }
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        if (ctx.reg_alloc.IsIn(args[1], *p)) {
            return;
        }
        ctx.reg_alloc.FreePinned(*p);
        if (args[1].IsImmediate()) {
            code.mov(*p, args[1].GetImmediateU64());
            ctx.reg_alloc.SetConstant(*p, args[1].GetImmediateU64());
        } else if (args[1].IsInXmm()) {
            code.movq(*p, ctx.reg_alloc.UseXmm(args[1]));
        } else {
            code.mov(*p, *ctx.reg_alloc.UseOpArg(args[1]));
        }
        return;
    }
    if (ctx.reg_alloc.IsStoredIn(args[1], static_cast<size_t>(reg))) {
        return;
    }
    ctx.reg_alloc.FreeStored(static_cast<size_t>(reg));
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);
        if (!args[1].IsImmediate()) {
            ctx.reg_alloc.SetHome(to_store, static_cast<size_t>(reg));
        }
    }
}

// Whether something may see that a D or S register's value has no zeros above it
static bool NeedsZerosAbove(const IR::Block& block, const IR::Inst* value) {
    size_t left = value->UseCount();
    for (auto it = std::next(IR::Block::const_iterator{*value}); left > 0 && it != block.end(); ++it) {
        for (size_t i = 0; i < it->NumArgs(); i++) {
            const IR::Value arg = it->GetArg(i);
            if (arg.IsImmediate() || arg.GetInst() != value) {
                continue;
            }
            left--;
            switch (it->GetOpcode()) {
            case IR::Opcode::VectorGetElement32:
            case IR::Opcode::VectorGetElement64:
            case IR::Opcode::VectorBroadcastElement32:
            case IR::Opcode::VectorBroadcastElement64:
                if (it->GetArg(1).GetU8() == 0) {
                    break;
                }
                return true;
            case IR::Opcode::VectorZeroUpper:
            case IR::Opcode::A64SetS:
            case IR::Opcode::A64SetD:
                break;
            default:
                return true;
            }
        }
    }
    return left > 0;
}

// A vector register in a loop that has it in an XMM register
bool A64EmitX64::GetVec(A64EmitContext& ctx, IR::Inst* inst, A64::Vec vec) {
    const auto p = PinnedVec(vec);
    if (!p) {
        return false;
    }
    const IR::Opcode op = inst->GetOpcode();
    const size_t bits = op == IR::Opcode::A64GetS ? 32 : op == IR::Opcode::A64GetD ? 64 : 128, zeros = zeros_from[static_cast<size_t>(vec)];
    if (zeros > bits && NeedsZerosAbove(ctx.block, inst)) {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        bits == 32 ? code.vinsertps(result, *p, *p, 0b00001110) : code.vmovq(result, *p);
        ctx.reg_alloc.DefineValue(inst, result);
        ctx.upper_zero.emplace_back(inst, bits);
        return true;
    }
    if (zeros < 128) {
        ctx.upper_zero.emplace_back(inst, zeros);
    }
    ctx.reg_alloc.DefineValue(inst, *p);
    return true;
}

bool A64EmitX64::SetVec(A64EmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto p = PinnedVec(vec);
    if (!p) {
        return false;
    }
    const bool single = inst->GetOpcode() == IR::Opcode::A64SetS;
    const size_t bits = single ? 32 : inst->GetOpcode() == IR::Opcode::A64SetD ? 64 : 128, value_zeros = ctx.ZerosFrom(inst->GetArg(1));
    const bool zeros = value_zeros <= bits;
    zeros_from[static_cast<size_t>(vec)] = std::min(bits, value_zeros);
    if (zeros && ctx.reg_alloc.IsIn(args[1], *p)) {
        return true;
    }
    if (bits == 64 && ctx.reg_alloc.IsIn(args[1], *p) && ctx.reg_alloc.WidthIn(*p) <= 64) {
        code.vmovq(*p, ctx.reg_alloc.UseXmm(args[1]));
        return true;
    }
    ctx.reg_alloc.FreePinned(*p);
    if (!args[1].IsImmediate() && args[1].IsInGpr()) {
        const Xbyak::Reg64 from = ctx.reg_alloc.UseGpr(args[1]);
        single ? code.vmovd(*p, from.cvt32()) : code.vmovq(*p, from);
        return true;
    }
    const Xbyak::Xmm from = ctx.reg_alloc.UseXmm(args[1]);
    if (zeros) {
        if (from != *p) {
            code.vmovaps(*p, from);
        }
    } else if (single) {
        code.vinsertps(*p, from, from, 0b00001110);
    } else {
        code.vmovq(*p, from);
    }
    return true;
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (SetVec(ctx, inst, args)) {
        return;
    }
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    ctx.reg_alloc.FreeStored(vec);
    if (ctx.IsUpperZero(inst->GetArg(1), 32) && args[1].IsInXmm()) {
        const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(args[1]);
        code.movaps(addr, value);
        ctx.reg_alloc.SetHome(value, vec, 128);
        return;
    }
    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vinsertps(tmp, to_store, to_store, 0b00001110);
    } else {
        code.pxor(tmp, tmp);
        code.movss(tmp, to_store);
    }
    code.movaps(addr, tmp);
    ctx.reg_alloc.SetHome(to_store, vec, 32);
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (SetVec(ctx, inst, args)) {
        return;
    }
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    ctx.reg_alloc.FreeStored(vec);
    const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(args[1]);
    const bool has_zeros = !inst->GetArg(1).IsImmediate() && (inst->GetArg(1).GetInst()->GetOpcode() == IR::Opcode::VectorZeroUpper || ctx.IsUpperZero(inst->GetArg(1), 64));
    if (has_zeros) {
        code.movaps(addr, value);
        ctx.reg_alloc.SetHome(value, vec, 128);
        return;
    }
    const Xbyak::Xmm to_store = ctx.reg_alloc.ScratchXmm();
    code.HasHostFeature(HostFeature::AVX) ? code.vmovq(to_store, value) : code.movq(to_store, value);
    code.movaps(addr, to_store);
    ctx.reg_alloc.SetHome(value, vec, 64);
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (SetVec(ctx, inst, args)) {
        return;
    }
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    ctx.reg_alloc.FreeStored(vec);
    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    code.movaps(addr, to_store);
    ctx.reg_alloc.SetHome(to_store, vec, 128);
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (const auto p = PinnedHost(31)) {
        if (ctx.reg_alloc.IsIn(args[0], *p)) {
            return;
        }
        ctx.reg_alloc.FreePinned(*p);
        if (args[0].IsImmediate()) {
            code.mov(*p, args[0].GetImmediateU64());
        } else if (args[0].IsInXmm()) {
            code.movq(*p, ctx.reg_alloc.UseXmm(args[0]));
        } else {
            code.mov(*p, ctx.reg_alloc.UseGpr(args[0]));
        }
        return;
    }
    const auto addr = qword[r15 + JSO(sp)];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

// set_pc is followed by the SetCheckBit of a CheckBit terminal alone, of which one side goes to a constant address and the other to this PC
bool A64EmitX64::OnlyBeforeCheckBit(const A64EmitContext& ctx, const IR::Inst* set_pc) const {
    const auto* t = boost::get<IR::Term::CheckBit>(&ctx.block.TerminalRef());
    const auto last = std::prev(ctx.block.end());
    return t && !in_loop && boost::get<IR::Term::LinkBlock>(&t->then_) && boost::get<IR::Term::FastDispatchHint>(&t->else_) && code.HostCallStack() && !ctx.IsSingleStep() &&
           !conf.enable_cycle_counting && !conf.very_verbose_debugging_output && conf.HasOptimization(OptimizationFlag::BlockLinking) && last->GetOpcode() == IR::Opcode::A64SetCheckBit &&
           last != ctx.block.begin() && &*std::prev(last) == set_pc && !set_pc->GetArg(0).IsImmediate();
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (std::exchange(guarded_link, false)) {
        pc_in_reg = ctx.reg_alloc.UseGpr(args[0]);  // nothing after it writes a register
        return;
    }
    if (in_loop) {
        // the terminal leaves the loop first, which writes its registers
        const bool last = inst == &ctx.block.back() && !args[0].IsImmediate() && !args[0].IsInXmm() && boost::get<IR::Term::FastDispatchHint>(&ctx.block.TerminalRef());
        if (last) {
            code.mov(rax, ctx.reg_alloc.UseGpr(args[0]));
            pc_in_rax = true;
            return;
        }
    }
    if (!in_loop && code.HostCallStack() && !ctx.IsSingleStep() && !args[0].IsImmediate() && !args[0].IsInXmm() && inst == &ctx.block.back() &&
        ((!pending_call && conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && boost::get<IR::Term::PopRSBHint>(&ctx.block.TerminalRef())) ||
         boost::get<IR::Term::FastDispatchHint>(&ctx.block.TerminalRef()))) {
        const Xbyak::Reg64 pc = ctx.reg_alloc.UseGpr(args[0]);
        if (pc != rcx) {
            pc_in_reg = pc;  // the terminal needs no other register but rcx
        } else {
            code.mov(rax, pc);
            pc_in_rax = true;
        }
        return;
    }
    const auto addr = qword[r15 + JSO(pc)];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

// The register that the guest PC the terminal goes to is in
Xbyak::Reg64 A64EmitX64::TerminalPC() {
    if (pc_in_reg) {
        return *std::exchange(pc_in_reg, std::nullopt);
    }
    if (!pc_in_rax) {
        code.mov(rax, qword[r15 + JSO(pc)]);
    }
    pc_in_rax = false;
    return rax;
}

void A64EmitX64::StoreTerminalPC() {
    if (pc_in_reg) {
        code.mov(qword[r15 + JSO(pc)], *pc_in_reg);
        pc_in_reg.reset();
    } else if (pc_in_rax) {
        code.mov(qword[r15 + JSO(pc)], rax);
    }
    pc_in_rax = false;
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    const bool had_host_call = ctx.has_host_call;
    ctx.has_host_call = true;
    ctx.reg_alloc.FreeAllPinned();
    ctx.reg_alloc.FreeAllStored();
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u32 imm = args[0].GetImmediateU32();
    // x86Sim Perf 8: a virtual call (see UserConfig::persist_svc_lo) keeps the block persistable
    if (const u64 pc = ctx.Location().PC(); conf.persist_svc_hi && pc >= conf.persist_svc_lo && pc < conf.persist_svc_hi) {
        struct MemberFunctionPointer {
            u64 ptr;  // 1 + vtable offset for a virtual function
            u64 adj;
        };
        const auto mfp = mcl::bit_cast<MemberFunctionPointer>(&A64::UserCallbacks::CallSVC);
        if ((mfp.ptr & 1) && mfp.adj == 0) {
            EmitPinnedStore(kPinnedKept);
            EmitMovAbs64(code.ABI_PARAM1, reinterpret_cast<u64>(conf.callbacks), RelocKind::CallbackThis);
            code.mov(code.ABI_PARAM2.cvt32(), imm);
            code.mov(rax, qword[code.ABI_PARAM1]);
            code.call(qword[rax + static_cast<u32>(mfp.ptr - 1)]);
            EmitPinnedLoad(kPinnedKept);
            code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
            ctx.has_host_call = had_host_call;
            return;
        }
    }
    EmitPinnedStore(kPinnedKept);
    Devirtualize<&A64::UserCallbacks::CallSVC>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], imm);
    });
    EmitPinnedLoad(kPinnedKept);
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    // x86Sim: no PC=X30 rewrite here. The old one fired after every svc, including svcs not followed by a ret
    // (it skipped their code); that broke boot. Optional skip-ret lives in GuestThread::CallSVC.
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.FreeAllPinned();
    ctx.reg_alloc.FreeAllStored();
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    EmitPinnedStore(kPinnedKept);
    Devirtualize<&A64::UserCallbacks::ExceptionRaised>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
    EmitPinnedLoad(kPinnedKept);
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.FreeAllPinned();
    ctx.reg_alloc.FreeAllStored();
    ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
    EmitPinnedStore(kPinnedKept);
    Devirtualize<&A64::UserCallbacks::DataCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad(kPinnedKept);
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.FreeAllPinned();
    ctx.reg_alloc.FreeAllStored();
    ctx.reg_alloc.HostCall(nullptr, {}, args[0], args[1]);
    EmitPinnedStore(kPinnedKept);
    Devirtualize<&A64::UserCallbacks::InstructionCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad(kPinnedKept);
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
    code.lfence();
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext& ctx, IR::Inst* inst) {
    // x86Sim: a full inner/non-shareable barrier (DMB ISH / NSH, the one Apple's code uses) only has to order stores
    // before later loads between CPUs: a locked RMW of the stack does that and costs about half an mfence (Linux's
    // smp_mb). Outer-shareable and system barriers (OSH / SY, also for device and write-combining memory) keep mfence.
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const u8 crm = args[0].GetImmediateU8();
    const u8 domain = crm >> 2;
    if (domain == 1 || domain == 2) {
        code.lock();
        code.or_(code.dword[rsp], 0);
    } else {
        code.mfence();
    }
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.has_host_call = true;
    ctx.reg_alloc.FreeAllPinned();
    ctx.reg_alloc.FreeAllStored();
    ctx.reg_alloc.HostCall(nullptr);
    EmitPinnedStore(kPinnedKept);
    Devirtualize<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad(kPinnedKept);
}

void A64EmitX64::EmitA64GenericAuthenticationCode(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst, args[0], args[1]);
    code.mov(code.ABI_PARAM3, reinterpret_cast<u64>(&*conf.ptrauth_generic_key));
    code.CallFunction(Common::Crypto::Qarma5GenericCode);
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(result, qword[r15 + JSO(tpidr_el0_ptr)]);
        code.mov(result, qword[result]);
    } else if (conf.tpidr_el0) {
        code.mov(result, u64(conf.tpidr_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(result, qword[r15 + JSO(tpidrro_el0_ptr)]);
        code.mov(result, qword[result]);
    } else if (conf.tpidrro_el0) {
        code.mov(result, u64(conf.tpidrro_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(addr, qword[r15 + JSO(tpidr_el0_ptr)]);
        code.mov(qword[addr], value);
    } else if (conf.tpidr_el0) {
        code.mov(addr, u64(conf.tpidr_el0));
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

// x86Sim shared translations: guest calls and returns are host calls and returns, so the host predicts them (a return was an
// indirect jump that looked its target up in a table: ~19 instructions). A guest call: the guest return address and, by a host call, the address of the return site are
// pushed; the return site drops the first and goes on to the block after the call. Two pushes keep rsp 16-byte aligned.
void A64EmitX64::EmitCallTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    const IR::LocationDescriptor next = *pending_call;
    const u64 next_pc = A64::LocationDescriptor{next}.PC();

    if (const auto* halt = boost::get<IR::Term::CheckHalt>(&terminal); halt && boost::get<IR::Term::PopRSBHint>(&halt->else_)) {
        // svc: it comes back to the instruction after it, unless the callback changed the PC
        code.cmp(dword[r15 + JSO(halt_reason)], 0);
        code.jne(code.GetForceReturnFromRunCodeAddress());
        code.mov(rax, next_pc);
        code.cmp(rax, qword[r15 + JSO(pc)]);
        code.jne(DispatchAddress());
        EmitTerminalImpl(IR::Term::LinkBlockFast{next}, initial_location, is_single_step);
        return;
    }

    const auto* link = boost::get<IR::Term::LinkBlock>(&terminal);
    // (the two sides of a CheckBit, which needs the flags of its compare here, check by themselves)
    if (!boost::get<IR::Term::CheckBit>(&terminal) && (!link || !IsForward(*link, initial_location))) {
        const auto full = std::make_shared<Xbyak::Label>(), go_on = std::make_shared<Xbyak::Label>();
        code.cmp(rsp, qword[r15 + JSO(call_stack_limit)]);
        code.jb(*full, code.T_NEAR);
        code.L(*go_on);
        EmitNoRoom(full, go_on, link ? std::optional{link->next} : std::nullopt);
    }
    const auto push_return = [&] {
        if (x30_stored != next_pc) {
            const Xbyak::Reg64 tmp = pc_in_reg == rcx ? rax : rcx;  // (pc_in_rax)
            code.mov(tmp, next_pc);
            code.push(tmp);
        } else if (const auto p = PinnedHost(30)) {
            code.push(*p);
        } else {
            code.push(qword[r15 + JSO(reg) + sizeof(u64) * 30]);
        }
    };

    if (link && conf.HasOptimization(OptimizationFlag::BlockLinking)) {
        push_return();
        EmitRel32Link(kCall, link->next);
        EmitCallReturnSite(next);
        return;
    }

    push_return();
    if (boost::get<IR::Term::FastDispatchHint>(&terminal) && InlineDispatch(initial_location)) {
        const auto miss = std::make_shared<Xbyak::Label>(), back = std::make_shared<Xbyak::Label>();
        const Xbyak::Reg64 pc = TerminalPC();
        const Xbyak::Address to = EmitDispatchProbe(pc);
        code.jne(*miss, code.T_NEAR);
        code.call(to);
        code.L(*back);
        EmitCallReturnSite(next);
        terminal_cold.push_back([this, miss, back, from = pc] {
            code.L(*miss);
            code.mov(qword[r15 + JSO(pc)], from);
            code.call(terminal_handler_fast_dispatch_hint);  // a call here too: the host predicts returns by its calls
            code.jmp(*back, code.T_NEAR);
        });
        return;
    }
    Xbyak::Label body;
    code.call(body);
    EmitCallReturnSite(next);
    code.L(body);
    EmitX64::EmitTerminal(terminal, initial_location, is_single_step);
}

// Every cycle in the guest's code has a call, a br or a link that is not a forward one. Those see a halt and keep the pushed
// calls in bounds, by one compare of rsp: HaltExecution takes the room away. This is their other side; it comes back to go_on.
// target: where the guest goes, if [r15 + pc] doesn't say.
void A64EmitX64::EmitNoRoom(std::shared_ptr<Xbyak::Label> full, std::shared_ptr<Xbyak::Label> go_on, std::optional<IR::LocationDescriptor> target) {
    const bool within = target && A64::LocationDescriptor{*target}.LoopHead();
    terminal_cold.push_back([this, full, go_on, target, within, pc = pc_in_rax ? std::optional{rax} : pc_in_reg] {
        code.L(*full);
        if (within) {
            EmitLeaveLoop();
        }
        if (target) {
            code.mov(rax, A64::LocationDescriptor{*target}.PC());
            code.mov(qword[r15 + JSO(pc)], rax);
        } else if (pc) {
            code.mov(qword[r15 + JSO(pc)], *pc);
        }
        Xbyak::Label again;
        code.lea(rax, ptr[code.rip + (within ? again : *go_on)]);
        code.jmp(terminal_handler_call_check);
        code.L(again);
        if (within) {
            EmitEnterLoop();
            code.jmp(*go_on, code.T_NEAR);
        }
    });
}

bool A64EmitX64::IsForward(const IR::Term::LinkBlock& link, IR::LocationDescriptor from) const {
    return !conf.halt_check_all_links && A64::LocationDescriptor{link.next}.PC() > A64::LocationDescriptor{from}.PC();
}

void A64EmitX64::EmitCallReturnSite(IR::LocationDescriptor next) {
    code.pop(rcx);  // the guest return address
    EmitTerminalImpl(IR::Term::LinkBlockFast{next}, next, false);
    if (final_jump) {
        final_jump->after_call = true;
    }
}

// The rarely run code of a block, from the first of its link stubs (or a later one) to its end: what Emit's terminal_links
// and terminal_cold put there.
std::pair<const u8*, const u8*> A64EmitX64::ColdCode(const u8* link_stub) {
    const u8* p = link_stub;
    while (*p != 0xCC) {  // int3
        const u32 w = p[0] | p[1] << 8 | p[2] << 16;
        if (p[0] == 0xB8 || p[0] == 0xE8 || p[0] == 0xE9) {  // mov eax, imm32; call, jmp rel32
            p += 5;
        } else if (p[0] == 0xEB) {  // jmp rel8: right behind the prelude
            p += 2;
        } else if ((w & 0xFFFF) == 0xB848) {  // mov rax, imm64
            p += 10;
        } else if ((p[0] == 0x49 || p[0] == 0x4D) && (p[1] == 0x89 || p[1] == 0x8B) && IsR15Relative(p[2])) {  // mov [r15 + disp], r64 and back
            p += 3 + DisplacementSize(p[2]);
        } else if (p[0] == 0xC4 && (p[3] == 0x28 || p[3] == 0x29) && IsR15Relative(p[4])) {  // vmovaps [r15 + disp], xmm and back
            p += 5 + DisplacementSize(p[4]);
        } else if (w == 0xC0C748 || w == 0x058D48) {  // mov rax, simm32; lea rax, [rip + disp32]
            p += 7;
        } else {
            ASSERT_FALSE("unknown rarely run code {:02x} {:02x} {:02x}", p[0], p[1], p[2]);
        }
    }
    return {link_stub, p + 1};
}

// A jump or call to a block, linked by one 4-byte store of its displacement. Its unlinked form goes to a stub in the page for
// rarely run code, which stores the target's PC and dispatches.
// Links go into a loop with a map of its own from the block at its head, and are between its blocks; one that leaves it does the moves
// before it jumps.
void A64EmitX64::EmitRel32Link(int op, IR::LocationDescriptor target) {
    const bool within = A64::LocationDescriptor{target}.LoopHead() && loop;
    if (in_loop && !within) {
        if (op >= 0) {
            const auto exit = std::make_shared<Xbyak::Label>();
            code.JCC(op, *exit, code.T_NEAR);
            exits.push_back([this, exit, target] {
                code.L(*exit);
                EmitLeaveLoop();
                Outside([&] { EmitRel32Link(kJmp, target); });
            });
            return;
        }
        ASSERT(op == kJmp);
        EmitLeaveLoop();
    } else if (!in_loop && within) {
        EmitEnterLoop();
    }
    const size_t opcode = op >= 0 ? 2 : 1;
    const u8* const start = code.getCurr();
    // The store has to be atomic: of the displacement, or of a whole jump, which may become a nop (WriteRel32)
    if (op == kJmp ? !IsWithin8(reinterpret_cast<u64>(start)) : ((reinterpret_cast<u64>(start) + opcode) & 7) > 4) {
        for (size_t at = (reinterpret_cast<u64>(start) + (op == kJmp ? 0 : opcode)) & 7; at < 8; at++) {
            code.db(kLinkPadding);
        }
    }
    if (op >= 0) {
        code.db(0x0F);
        code.db(0x80 + op);
    } else {
        code.db(op == kJmp ? 0xE9 : 0xE8);
    }
    const CodePtr site = code.getCurr();
    code.dd(0);
    if (op == kJmp) {
        final_jump = FinalJump{emitting, target, start, static_cast<const u8*>(site), 0, 0, false};
    }
    terminal_links.push_back({site, target, within});
}

// Where a link goes as long as there is no code of its target, and the link itself
void A64EmitX64::EmitLinkStub(const LinkStub& link) {
    const s32 stub = static_cast<s32>(code.getCurr<const u8*>() - static_cast<const u8*>(link.site));
    if (final_jump && final_jump->site == link.site) {
        final_jump->stub = stub;
    }
    if (link.within) {
        EmitLeaveLoop();
    }
    code.mov(rax, A64::LocationDescriptor{link.target}.PC());
    code.jmp(terminal_handler_store_pc_dispatch);
    patch_information.Add(link.target, PatchInformation::REL32, link.site, stub);
    const auto bb = GetBasicBlock(link.target);
    WriteRel32(link.site, bb ? bb->entrypoint : nullptr, stub);
}

// The host flags of a compare as A64JitState::cpsr_nzcv has them. Uses rax
void A64EmitX64::EmitStoreFlags(HostFlags kind) {
    if (kind == HostFlags::Arm) {
        code.cmc();
    }
    code.lahf();
    code.seto(code.al);
    code.mov(dword[r15 + JSO(cpsr_nzcv)], eax);
}

// The end of a block on a host condition: a jcc straight to a forward target, the other side after it.
void A64EmitX64::EmitBranch(int cc, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step) {
    const auto forward = [&](const IR::Terminal& t) -> std::optional<IR::LocationDescriptor> {
        if (!conf.HasOptimization(OptimizationFlag::BlockLinking)) {
            return std::nullopt;
        }
        if (const auto* l = boost::get<IR::Term::LinkBlockFast>(&t)) {
            return l->next;
        }
        if (const auto* l = boost::get<IR::Term::LinkBlock>(&t); l && IsForward(*l, initial_location)) {
            return l->next;
        }
        return std::nullopt;
    };
    const auto pc = [](const IR::LocationDescriptor& l) { return A64::LocationDescriptor{l}.PC(); };
    const auto to_then = forward(then_), to_else = forward(else_);
    if (const auto [store_then, store_else] = std::exchange(store_flags_to, {}); store_then || store_else) {
        const HostFlags kind = host_flags_kind;
        const auto& to = store_then ? to_then : to_else;
        if (const auto& other = store_then ? to_else : to_then; other && in_loop) {  // the way round the loop, most likely
            EmitRel32Link(store_then ? cc ^ 1 : cc, *other);
            EmitStoreFlags(kind);
            EmitTerminal(store_then ? then_ : else_, initial_location, is_single_step);
            return;
        }
        const auto stored = std::make_shared<Xbyak::Label>();
        code.JCC(store_then ? cc : cc ^ 1, *stored, code.T_NEAR);
        EmitTerminal(store_then ? else_ : then_, initial_location, is_single_step);
        const auto way = [this, stored, kind](auto&& go) {
            code.L(*stored);
            EmitStoreFlags(kind);
            go();
        };
        if (to) {
            exits.push_back([this, way, to = *to] { way([&] { EmitRel32Link(kJmp, to); }); });
        } else {
            way([&] { EmitTerminal(store_then ? then_ : else_, initial_location, is_single_step); });
        }
        return;
    }
    // The final jump goes to what most likely comes right behind (JoinFinalJump): the nearer side, or the one that has no code yet. (The
    // image's builder has an order of its own.)
    bool jumps_to_then = to_then && !(to_else && pc(*to_then) < pc(*to_else));
    if (to_then && to_else && !aot_successors && GetBasicBlock(*to_then).has_value() != GetBasicBlock(*to_else).has_value()) {
        jumps_to_then = GetBasicBlock(*to_then).has_value();
    }
    if (const auto to = to_then; jumps_to_then) {
        EmitRel32Link(cc, *to);
        EmitTerminal(else_, initial_location, is_single_step);
    } else if (const auto to = to_else) {
        EmitRel32Link(cc ^ 1, *to);
        EmitTerminal(then_, initial_location, is_single_step);
    } else {
        Xbyak::Label pass;
        code.JCC(cc, pass, code.T_NEAR);
        EmitTerminal(else_, initial_location, is_single_step);
        code.L(pass);
        EmitTerminal(then_, initial_location, is_single_step);
    }
}

// x86Sim: guest flags. A compare is nearly always read by the branch or select right after it and then overwritten, but the
// block that ends in the branch can't see that: it stored NZCV (cmc, lahf, seto, mov) for its successors. This looks ahead in
// the guest code: where no path reads NZCV before it writes it, the compare leaves the host flags only.
// Every way on is followed once: one that comes back to where it was, a loop, has read nothing.
bool A64EmitX64::FlagsUnreadAt(u64 pc, FlagsPath path, int& budget, int calls) {
    struct Way {
        u64 pc;
        FlagsPath path;
        bool frame_restored;
        bool operator==(const Way&) const = default;
    };
    std::array<Way, 24> ways;
    size_t n = 0;
    const auto follow = [&](const Way& w) {
        if (std::find(ways.begin(), ways.begin() + n, w) != ways.begin() + n) {
            return true;
        }
        if (n == ways.size()) {
            return false;
        }
        ways[n++] = w;
        return true;
    };
    const size_t known = flag_lookahead.size();
    const auto read = [&] {
        flag_lookahead.resize(known);
        return false;
    };
    follow({pc, path, false});
    for (size_t w = 0; w < n; w++) {
        auto [at, way, frame_restored] = ways[w];
        const u64 start = at;
        for (bool goes_on = true; goes_on; at += 4) {
            const auto word = budget-- > 0 ? conf.callbacks->MemoryReadCode(at) : std::nullopt;
            if (!word) {
                return read();
            }
            const u32 i = *word;
            // writes all four: adds/subs (immediate, shifted, extended), ands/bics (immediate, shifted), fcmp
            if ((i & 0x3F80'0000) == 0x3100'0000 || (i & 0x3F20'0000) == 0x2B00'0000 || (i & 0x3FE0'0000) == 0x2B20'0000 ||
                (i & 0x7F80'0000) == 0x7200'0000 || (i & 0x7F00'0000) == 0x6A00'0000 || (i & 0xFF20'FC07) == 0x1E20'2000) {
                goes_on = false;
                continue;
            }
            // Calls and returns. The procedure call standard leaves the flags undefined across them, but not every bl calls a
            // function by it: the compiler's outlined pieces of functions may end in "cmp; ret" or start with a csel, and Dart's
            // identity stub returns the flags of a compare that it branched on itself. They are called directly and restore no
            // frame, unless the piece makes a call itself: then it ends in "cmp; ldp x29, x30, [sp], #16; ret". The outlined
            // pieces are one straight line: no compiler leaves a compare there that nothing reads, so one that reaches the ret
            // without a branch is for the caller. In code that was checked for it (no_flags_returned) nothing else returns flags.
            if ((i & 0xFFFF'FFE0) == 0xD65F'03C0 || (i & 0xFFFF'FBFF) == 0xD65F'0BFF) {  // ret, retaa, retab
                goes_on = false;
                if (way == FlagsPath::Called && !(frame_restored && conf.flags_undefined_across_calls)) {
                    flags_returned = true;
                    continue;
                }
                if (way == FlagsPath::Straight || !conf.flags_undefined_across_calls) {
                    return read();
                }
                const bool checked = way == FlagsPath::Branched && std::any_of(conf.no_flags_returned.begin(), conf.no_flags_returned.end(), [&](const auto& r) { return at >= r.first && at < r.second; });
                if (!frame_restored && !checked) {
                    return read();
                }
                continue;
            }
            if ((i & 0xFFFF'FC1F) == 0xD63F'0000 || i == 0xD61F'0200 || i == 0xD61F'0220) {  // blr; br x16, br x17: an import's stub
                const bool call = (i & 0xFFFF'FC1F) == 0xD63F'0000;
                if (!conf.flags_undefined_across_calls || (call && FlagsReadAt(at + 4))) {
                    return read();
                }
                goes_on = false;
                continue;
            }
            if ((i & 0xFC00'0000) == 0x9400'0000) {  // bl
                const u64 to = at + (static_cast<s64>(static_cast<s32>(i << 6)) >> 4);
                bool returned;
                if (calls <= 0 || FlagsReadAt(at + 4) || !FlagsUnreadInCall(to, returned, budget, calls - 1)) {
                    return read();
                }
                goes_on = returned;
                continue;
            }
            if ((i & 0x7E40'7FFF) == 0x2840'7BFD) {  // ldp x29, x30, [sp...]
                frame_restored = true;
            }
            if ((i & 0xFC00'0000) == 0x1400'0000) {  // b
                if (!follow({at + (static_cast<s64>(static_cast<s32>(i << 6)) >> 4), way, frame_restored})) {
                    return read();
                }
                goes_on = false;
                continue;
            }
            if ((i & 0x7E00'0000) == 0x3400'0000 || (i & 0x7E00'0000) == 0x3600'0000) {  // cbz/cbnz, tbz/tbnz
                const bool bit = (i & 0x0200'0000) != 0;
                const s64 off = bit ? static_cast<s64>(static_cast<s32>(i << 13) >> 18) * 4 : static_cast<s64>(static_cast<s32>(i << 8) >> 13) * 4;
                if (way == FlagsPath::Straight) {
                    way = FlagsPath::Branched;
                }
                if (!follow({at + off, way, frame_restored})) {
                    return read();
                }
                continue;
            }
            if (i == 0xD420'0020) {  // brk #1, the compiler's trap: the program ends here. It goes on after others (a debug trap)
                goes_on = false;
                continue;
            }
            const bool neutral_hint = (i & 0xFFFF'F01F) == 0xD503'201F || (i & 0xFFFF'F01F) == 0xD503'301F;  // nop, bti, pac*; barriers
            if ((i & 0x1C00'0000) == 0x1400'0000 && !neutral_hint) {  // other branches (b.cond, br), exceptions, system
                return read();
            }
            if ((i & 0x1E00'0000) == 0 || (i & 0x1FE0'0000) == 0x1A00'0000 || (i & 0x1FE0'0000) == 0x1A40'0000 || (i & 0x1FE0'0000) == 0x1A80'0000 ||
                (i & 0xFF20'0C00) == 0x1E20'0C00 || (i & 0xFF20'0C00) == 0x1E20'0400 || (i & 0x3B20'0C00) == 0x1900'0400) {
                return read();  // reserved / SVE / SME, adc/sbc/rmif/setf, ccmp, csel, fcsel, fccmp, cpy/set
            }
        }
        flag_lookahead.emplace_back(start, at);
    }
    return true;
}

// returned: whether the function may come back with the flags it was called with.
bool A64EmitX64::FlagsUnreadInCall(u64 pc, bool& returned, int& budget, int calls) {
    const bool outer = std::exchange(flags_returned, false);
    const bool unread = FlagsUnreadAt(pc, FlagsPath::Called, budget, calls);
    returned = std::exchange(flags_returned, outer);
    return unread;
}

// Whether the code a call returns to reads NZCV before it writes it: hand-written code keeps a compare across a call that it
// knows to leave the flags alone (dav1d's save_tmvs in WebCore: cmp; blr; b.lt).
bool A64EmitX64::FlagsReadAt(u64 pc) {
    const u64 start = pc;
    for (; pc < start + 16 * 4; pc += 4) {
        const auto word = conf.callbacks->MemoryReadCode(pc);
        if (!word) {
            break;
        }
        const u32 i = *word;
        if ((i & 0xFF00'0010) == 0x5400'0000 || (i & 0x1FE0'0000) == 0x1A80'0000 || (i & 0x1FE0'FC00) == 0x1A00'0000 || (i & 0x3FE0'0000) == 0x3A40'0000 ||
            (i & 0xFF20'0C00) == 0x1E20'0C00 || (i & 0xFF20'0C00) == 0x1E20'0400 || (i & 0xFFFF'FFE0) == 0xD53B'4200) {
            return true;  // b.cond, csel, adc / sbc, ccmp, fcsel, fccmp, mrs nzcv
        }
        if ((i & 0x3F80'0000) == 0x3100'0000 || (i & 0x3F00'0000) == 0x2B00'0000 || (i & 0x7F80'0000) == 0x7200'0000 || (i & 0x7F00'0000) == 0x6A00'0000 ||
            (i & 0xFF20'FC07) == 0x1E20'2000 || (i & 0xFFFF'FC00) == 0x1E7E'0000 || (i & 0x1C00'0000) == 0x1400'0000) {
            break;  // written (by fjcvtzs too), or the code goes elsewhere
        }
    }
    flag_lookahead.emplace_back(start, pc + 4);
    return false;
}

// return_pc: of the call the block ends in, if it does
bool A64EmitX64::FlagsUnreadAfter(const IR::Terminal& terminal, std::optional<u64> return_pc, bool frame_restored, bool branched) {
    const auto at = [&](const IR::LocationDescriptor& l) {
        const u64 pc = A64::LocationDescriptor{l}.PC();
        if (!return_pc) {
            return FlagsUnreadAt(pc, branched ? FlagsPath::Branched : FlagsPath::Straight);
        }
        bool returned;
        return FlagsUnreadInCall(pc, returned) && (!returned || FlagsUnreadAt(*return_pc, FlagsPath::Straight));
    };
    if (return_pc && FlagsReadAt(*return_pc)) {
        return false;
    }
    if (boost::get<IR::Term::PopRSBHint>(&terminal)) {
        return branched && frame_restored && conf.flags_undefined_across_calls;  // not branched: see the ret in FlagsUnreadAt
    }
    if (boost::get<IR::Term::FastDispatchHint>(&terminal)) {
        return return_pc && conf.flags_undefined_across_calls;
    }
    if (const auto* t = boost::get<IR::Term::LinkBlock>(&terminal)) {
        return at(t->next);
    }
    if (const auto* t = boost::get<IR::Term::LinkBlockFast>(&terminal)) {
        return at(t->next);
    }
    if (const auto* t = boost::get<IR::Term::If>(&terminal)) {
        return FlagsUnreadAfter(t->then_, {}, frame_restored, true) && FlagsUnreadAfter(t->else_, {}, frame_restored, true);
    }
    if (const auto* t = boost::get<IR::Term::CheckBit>(&terminal)) {
        return FlagsUnreadAfter(t->then_, {}, frame_restored, true) && FlagsUnreadAfter(t->else_, {}, frame_restored, true);
    }
    return false;
}

static bool CondHolds(IR::Cond cond, u32 nzcv) {
    const bool n = nzcv & 8, z = nzcv & 4, c = nzcv & 2, v = nzcv & 1;
    const auto base = [&] {
        switch (static_cast<IR::Cond>(static_cast<int>(cond) & ~1)) {
        case IR::Cond::EQ: return z;
        case IR::Cond::CS: return c;
        case IR::Cond::MI: return n;
        case IR::Cond::VS: return v;
        case IR::Cond::HI: return c && !z;
        case IR::Cond::GE: return n == v;
        default: return !z && n == v;
        }
    }();
    return base != static_cast<bool>(static_cast<int>(cond) & 1);
}

// What a ccmp whose compare does not run has to do to the host flags, on which `cc` failed then, for its readers `conds` to see
// `nzcv`. As its compare sets them (HostFlags::Sub).
static std::optional<EmitContext::ConditionalCompare::Otherwise> OtherwiseFor(int cc, const std::vector<std::pair<IR::Cond, int>>& conds, u32 nzcv) {
    using Otherwise = EmitContext::ConditionalCompare::Otherwise;
    const auto holds = [](int cc, u32 zcso) {
        const bool z = zcso & 8, c = zcso & 4, s = zcso & 2, o = zcso & 1;
        const bool base[] = {o, c, z, c || z, s, false, s != o, z || s != o};
        return base[cc >> 1] != static_cast<bool>(cc & 1);
    };
    const auto answers = [&](u32 zcso) { return std::all_of(conds.begin(), conds.end(), [&](const auto& r) { return holds(r.second, zcso) == CondHolds(r.first, nzcv); }); };
    bool as_is = true;
    for (u32 zcso = 0; zcso < 16; zcso++) {
        as_is &= holds(cc, zcso) || answers(zcso);
    }
    if (as_is) {
        return Otherwise::AsIs;
    }
    for (const auto& [zcso, otherwise] : {std::pair{8u, Otherwise::Equal}, {0u, Otherwise::Above}, {4u, Otherwise::Below}}) {
        if (answers(zcso)) {
            return otherwise;
        }
    }
    return std::nullopt;
}

void A64EmitX64::FindUnreadFlags(A64EmitContext& ctx) {
    store_flags_to = {};
    if (std::none_of(ctx.block.begin(), ctx.block.end(), [](const IR::Inst& i) { return i.GetOpcode() == IR::Opcode::A64SetNZCV; })) {
        return;
    }
    std::vector<IR::Inst*>& insts = insts_scratch;
    insts.clear();
    std::optional<u64> return_pc;
    for (auto& inst : ctx.block) {
        insts.push_back(&inst);
        if (inst.GetOpcode() == IR::Opcode::PushRSB) {
            return_pc = A64::LocationDescriptor{IR::LocationDescriptor{inst.GetArg(0).GetU64()}}.PC();
        }
    }
    // the block's guest code has an ldp x29, x30, [sp...] (FlagsUnreadAt)
    const auto restores_frame = [&] {
        for (u64 pc = ctx.Location().PC(), end = A64::LocationDescriptor{ctx.block.EndLocation()}.PC(); pc < end; pc += 4) {
            if (const auto word = conf.callbacks->MemoryReadCode(pc); word && (*word & 0x7E40'7FFF) == 0x2840'7BFD) {
                return true;
            }
        }
        return false;
    };
    std::optional<bool> unread_after;

    // What sets NZCV: insts[set] does, from insts[first] on. A ccmp: its compare, and NZCV selected on the flags before it.
    struct Setter {
        size_t first, set;
        const IR::Inst* from;
        HostFlags kind = HostFlags::Arm;
        bool fp = false, ccmp = false, denied = false, flags_only = false;
        IR::Cond cond = IR::Cond::AL;
        u32 nzcv = 0;
        EmitContext::ConditionalCompare::Otherwise otherwise{};
    };
    std::vector<Setter> setters;
    const auto subtracts = [](const IR::Inst* op) {
        return (op->GetOpcode() == IR::Opcode::Sub32 || op->GetOpcode() == IR::Opcode::Sub64) && op->GetArg(2).IsImmediate() && op->GetArg(2).GetU1() && !op->GetArg(0).IsImmediate();
    };
    for (size_t n = 1; n < insts.size(); n++) {
        const IR::Inst* set = insts[n];
        const IR::Inst* from = insts[n - 1];
        if (set->GetOpcode() != IR::Opcode::A64SetNZCV || set->GetArg(0).IsImmediate() || set->GetArg(0).GetInst() != from || from->UseCount() != 1) {
            continue;
        }
        Setter s{n - 1, n, from};
        switch (from->GetOpcode()) {
        case IR::Opcode::FPCompare32:
        case IR::Opcode::FPCompare64:
            s.fp = true;
            break;
        case IR::Opcode::GetNZCVFromOp: {
            if (from->GetArg(0).IsImmediate()) {
                continue;
            }
            const IR::Inst* op = from->GetArg(0).GetInst();
            if (op->GetOpcode() == IR::Opcode::Sub32 || op->GetOpcode() == IR::Opcode::Sub64) {
                if (n < 2 || insts[n - 2] != op || !subtracts(op)) {
                    continue;
                }
                s.kind = HostFlags::Sub;
                s.first = n - 2;
            } else if (op->GetOpcode() == IR::Opcode::Add32 || op->GetOpcode() == IR::Opcode::Add64) {
                if (n < 2 || insts[n - 2] != op || !op->GetArg(2).IsImmediate() || op->GetArg(2).GetU1() || op->GetArg(0).IsImmediate()) {
                    continue;
                }
                s.first = n - 2;
            }
            break;
        }
        case IR::Opcode::ConditionalSelectNZCV: {
            if (n < 4 || insts[n - 4]->UseCount() != 1 || !subtracts(insts[n - 4]) || insts[n - 3]->GetOpcode() != IR::Opcode::GetNZCVFromOp || insts[n - 3]->UseCount() != 1 ||
                insts[n - 3]->GetArg(0).IsImmediate() || insts[n - 3]->GetArg(0).GetInst() != insts[n - 4] || from->GetArg(1).IsImmediate() || from->GetArg(1).GetInst() != insts[n - 3] ||
                insts[n - 2]->GetOpcode() != IR::Opcode::NZCVFromPackedFlags || !insts[n - 2]->GetArg(0).IsImmediate() || insts[n - 2]->UseCount() != 1 || from->GetArg(2).IsImmediate() ||
                from->GetArg(2).GetInst() != insts[n - 2]) {
                continue;
            }
            s.kind = HostFlags::Sub;
            s.ccmp = true;
            s.first = n - 4;
            s.cond = from->GetArg(0).GetCond();
            s.nzcv = insts[n - 2]->GetArg(0).GetU32() >> 28;
            break;
        }
        default:
            continue;
        }
        setters.push_back(s);
    }

    // The last one first: whether a ccmp's compare runs on the host flags decides if the setter before it has to store them. If
    // those are not there for it after all, it is translated as before, and all are looked at again.
    for (size_t k = setters.size(); k-- > 0;) {
        Setter& s = setters[k];
        // The reads that find the host flags still there; any other makes the guest's flags needed.
        std::vector<IR::Cond> conds;
        bool held = true, needed = false, over = false, feeds_ccmp = false;
        for (size_t m = s.set + 1; m < insts.size() && !needed && !over; m++) {
            if (k + 1 < setters.size() && m == setters[k + 1].first && setters[k + 1].ccmp && setters[k + 1].flags_only) {
                needed = !held;
                conds.push_back(setters[k + 1].cond);
                over = feeds_ccmp = true;
                break;
            }
            switch (insts[m]->GetOpcode()) {
            case IR::Opcode::A64SetNZCV:
            case IR::Opcode::A64SetNZCVRaw:
                over = true;
                break;
            case IR::Opcode::ConditionalSelect32:
            case IR::Opcode::ConditionalSelect64:
            case IR::Opcode::ConditionalSelectNZCV:
                needed = !held;
                conds.push_back(insts[m]->GetArg(0).GetCond());
                break;
            case IR::Opcode::A64SideExitIf:
                needed = !held || !FlagsUnreadAt(A64::LocationDescriptor{IR::LocationDescriptor{insts[m]->GetArg(1).GetU64()}}.PC(), FlagsPath::Branched);
                conds.push_back(insts[m]->GetArg(0).GetCond());
                held = false;  // Emit does not follow them past it
                break;
            case IR::Opcode::A64SideExitIfBit:
                needed = !FlagsUnreadAt(A64::LocationDescriptor{IR::LocationDescriptor{insts[m]->GetArg(2).GetU64()}}.PC(), FlagsPath::Branched);
                held = false;
                break;
            case IR::Opcode::A64GetCFlag:
            case IR::Opcode::A64GetNZCVRaw:
            case IR::Opcode::A64CallSupervisor:
            case IR::Opcode::A64ExceptionRaised:
            case IR::Opcode::A64DataCacheOperationRaised:
            case IR::Opcode::A64InstructionCacheOperationRaised:
            case IR::Opcode::A64InstructionSynchronizationBarrier:
                needed = true;
                break;
            default:
                held = held && KeepsHostFlags(ctx, *insts[m]);
                break;
            }
        }
        if (!needed && !over) {
            if (const auto* t = boost::get<IR::Term::If>(&ctx.block.TerminalRef())) {
                needed = !held;
                conds.push_back(t->if_);
            }
            if (!needed) {
                if (!unread_after) {
                    const auto* t = boost::get<IR::Term::If>(&ctx.block.TerminalRef());
                    if (t && !return_pc && !s.fp && !s.ccmp) {  // one way that reads them does the store itself (a ccmp leaves only what its readers want)
                        const bool restores = restores_frame();
                        store_flags_to = {!FlagsUnreadAfter(t->then_, {}, restores, true), !FlagsUnreadAfter(t->else_, {}, restores, true)};
                        unread_after = !store_flags_to[0] || !store_flags_to[1];
                    } else {
                        unread_after = FlagsUnreadAfter(ctx.block.TerminalRef(), return_pc, restores_frame());
                    }
                }
                needed = !*unread_after;
            }
        }
        const auto covers = [&](HostFlags kind) { return std::all_of(conds.begin(), conds.end(), [&](IR::Cond c) { return HostCC(c, kind) >= 0; }); };
        if (s.fp) {
            s.kind = covers(HostFlags::FpAB) ? HostFlags::FpAB : HostFlags::FpBA;
        }
        s.flags_only = !s.denied && !needed && covers(s.kind);
        if (s.ccmp && s.flags_only) {
            s.flags_only = false;
            if (k > 0 && !setters[k - 1].fp && !setters[k - 1].denied) {
                const HostFlags before = setters[k - 1].kind;
                std::vector<std::pair<IR::Cond, int>> reads;
                for (const IR::Cond c : conds) {
                    reads.emplace_back(c, HostCC(c, s.kind));
                }
                const int cc = HostCC(s.cond, before);
                if (const auto otherwise = cc >= 0 ? OtherwiseFor(cc, reads, s.nzcv) : std::nullopt) {
                    s.otherwise = *otherwise;
                    s.flags_only = true;
                }
            }
        }
        if (k + 1 < setters.size() && setters[k + 1].ccmp && setters[k + 1].flags_only && !(s.flags_only && feeds_ccmp)) {
            setters[k + 1].denied = true;
            for (Setter& again : setters) {
                again.flags_only = false;
            }
            k = setters.size();
        }
    }

    if (setters.empty() || !setters.back().flags_only) {
        store_flags_to = {};
    }
    for (size_t k = 0; k < setters.size(); k++) {
        const Setter& s = setters[k];
        if (!s.flags_only) {
            continue;
        }
        const IR::Inst* from = s.from;
        if (s.ccmp) {
            ctx.conditional_compares.push_back({insts[s.first], HostCC(s.cond, setters[k - 1].kind), s.otherwise});
            from = insts[s.first + 1];
            insts[s.set]->SetArg(0, IR::Value{insts[s.first + 1]});
            for (const size_t gone : {s.set - 1, s.set - 2}) {
                insts[gone]->Invalidate();
                ctx.block.Instructions().erase(insts[gone]);
            }
        }
        ctx.flags_only.emplace_back(from, s.kind);
        ctx.flags_only.emplace_back(insts[s.set], s.kind);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    code.SwitchMxcsrOnExit();
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::InterpreterFallback>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], param[0]);
        code.mov(param[1].cvt32(), terminal.num_instructions);
    });
    EmitPinnedLoad();  // the interpreter wrote the JitState
    code.ReturnFromRunCode(true);  // TODO: Check cycles
}

void A64EmitX64::EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    code.ReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (!A64::LocationDescriptor{terminal.next}.LoopHead() && LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    // x86Sim Perf 9: a forward link (target above this block's start) skips the halt check. Any cycle of direct
    // links has a link whose target is at or below its block's start, and that one still checks, so a thread in a
    // loop still sees HaltExecution. X86SIM_A64_HALT_ALL=1 via conf: every link.
    if (!conf.enable_cycle_counting && !is_single_step && conf.HasOptimization(OptimizationFlag::BlockLinking) &&
        IsForward(terminal, initial_location)) {
        EmitTerminalImpl(IR::Term::LinkBlockFast{terminal.next}, initial_location, is_single_step);
        return;
    }
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    if (conf.enable_cycle_counting) {
        code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);

        patch_information.Add(terminal.next, PatchInformation::JG, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJg(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJg(terminal.next);
        }
    } else if (code.HostCallStack()) {
        const auto full = std::make_shared<Xbyak::Label>(), again = std::make_shared<Xbyak::Label>();
        code.L(*again);
        code.cmp(rsp, qword[r15 + JSO(call_stack_limit)]);
        EmitRel32Link(3, terminal.next);  // jae
        code.jmp(*full, code.T_NEAR);
        EmitNoRoom(full, again, terminal.next);
        return;
    } else {
        code.cmp(dword[r15 + JSO(halt_reason)], 0);

        patch_information.Add(terminal.next, PatchInformation::JZ, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJz(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJz(terminal.next);
        }
    }

    code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    if (code.HostCallStack()) {
        EmitRel32Link(kJmp, terminal.next);
        return;
    }
    patch_information.Add(terminal.next, PatchInformation::JMP, code.getCurr());
    if (auto next_bb = GetBasicBlock(terminal.next)) {
        EmitPatchJmp(terminal.next, next_bb->entrypoint);
    } else {
        EmitPatchJmp(terminal.next);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) || is_single_step) {
        StoreTerminalPC();
        code.ReturnFromRunCode();
        return;
    }

    if (code.HostCallStack()) {
        const Xbyak::Reg64 pc = TerminalPC();
        code.cmp(pc, qword[rsp + 8]);
        code.jne(call_stack_miss_from[static_cast<size_t>(pc.getIdx())]);
        code.ret();
        return;
    }

    code.jmp(terminal_handler_pop_rsb_hint);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        StoreTerminalPC();
        code.ReturnFromRunCode();
        return;
    }
    if (InlineDispatch(initial_location) && br_check_from[0]) {
        const Xbyak::Reg64 pc = TerminalPC();
        const void* const miss = br_check_from[static_cast<size_t>(pc.getIdx())];
        code.cmp(rsp, qword[r15 + JSO(call_stack_limit)]);  // see EmitNoRoom
        code.jb(miss);
        const Xbyak::Address to = EmitDispatchProbe(pc);
        code.jne(miss);
        code.jmp(to);
        return;
    }
    StoreTerminalPC();
    code.jmp(terminal_handler_br_check ? terminal_handler_br_check : terminal_handler_fast_dispatch_hint);
}

// x86Sim Typing 1: the probe of the thread's dispatch table in the code of an indirect branch (br / blr, objc_msgSend's IMP): every
// site has its own jump, which the host's indirect predictor keys on. The hit path only: a miss goes to the shared handler.
// Only for code that runs with an FPCR of 0, as nearly all does: the entries are blocks for that one.
bool A64EmitX64::InlineDispatch(IR::LocationDescriptor location) const {
    return conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch) && !block_sets_fpcr &&
           (A64::LocationDescriptor{location}.FPCR().Value() & A64::LocationDescriptor::fpcr_mask) == 0;
}

// Returns where the address of its code is. Uses rcx.
Xbyak::Address A64EmitX64::EmitDispatchProbe(const Xbyak::Reg64& pc) {
    static_assert(sizeof(A64JitState::Dispatch) == 16);
    code.mov(ecx, pc.cvt32());
    code.and_(ecx, static_cast<u32>((A64JitState::kDispatchEntries - 1) * 4));
    code.cmp(pc, qword[r15 + rcx * 4 + JSO(dispatch)]);
    return qword[r15 + rcx * 4 + JSO(dispatch) + offsetof(A64JitState::Dispatch, code)];
}

void A64EmitX64::EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    default:
        if (code.HostCallStack() && !is_single_step) {
            const int cc = EmitHostCond(terminal.if_);
            if (cc < 16) {
                host_flags_hold_nzcv = false;
                EmitBranch(cc, terminal.then_, terminal.else_, initial_location, is_single_step);
                break;
            }
        }
        Xbyak::Label pass = EmitCond(terminal.if_);
        EmitTerminal(terminal.else_, initial_location, is_single_step);
        code.L(pass);
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (code.HostCallStack() && !is_single_step) {
        const bool zf = host_zf_is_check_bit, cf = host_cf_is_check_bit;
        host_flags_hold_nzcv = false;
        host_zf_is_check_bit = false;
        host_cf_is_check_bit = false;
        if (!zf && !cf) {
            code.cmp(code.byte[r15 + JSO(spill.check_bit)], u8(0));
        }
        EmitBranch(zf ? 4 : cf ? 2 : 5, terminal.then_, terminal.else_, initial_location, is_single_step);
        return;
    }
    Xbyak::Label fail;
    if (host_zf_is_check_bit) {  // x86Sim Perf 22: ZF is the bit (0: fail)
        code.jnz(fail);
    } else if (host_cf_is_check_bit) {  // x86Sim: CF is the bit (TestBit's bt)
        code.jnc(fail);
    } else {
        code.cmp(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
        code.jz(fail);
    }
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    EmitTerminal(terminal.then_, initial_location, is_single_step);
    code.L(fail);
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (LeavesLoop([&] { EmitTerminalImpl(terminal, initial_location, is_single_step); })) {
        return;
    }
    host_flags_hold_nzcv = false;  // the cmp below
    code.cmp(dword[r15 + JSO(halt_reason)], 0);
    code.jne(code.GetForceReturnFromRunCodeAddress());
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

void A64EmitX64::EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jg(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jg(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jz(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jz(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jmp(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 22);
}

void A64EmitX64::EmitPatchMovRcx(CodePtr target_code_ptr) {
    if (!target_code_ptr) {
        target_code_ptr = code.GetReturnFromRunCodeAddress();
    }
    const CodePtr patch_location = code.getCurr();
    code.mov(code.rcx, reinterpret_cast<u64>(target_code_ptr));
    code.EnsurePatchLocationSize(patch_location, 10);
}

void A64EmitX64::Unpatch(const IR::LocationDescriptor& location) {
    EmitX64::Unpatch(location);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.DisableWriting();
        // not by the emitted lookup: its size is changed in the code, and this core may still have the one before
        auto& entry = conf.shared_translations ? *FastDispatchSlot(location.Value(), fast_dispatch_entries) : (*fast_dispatch_table_lookup)(location.Value());
        if (conf.shared_translations) {
            fast_dispatch_used -= entry.location_descriptor != 0;
            _mm_store_si128(reinterpret_cast<__m128i*>(&entry), _mm_setzero_si128());
            // after the large table's entry, see there (GenTerminalHandlers); a location with another FPCR is in the large one only
            _mm_mfence();
            const u64 pc = location.Value();
            const size_t i = A64JitState::DispatchIndex(pc);
            for (A64JitState* const t : threads) {
                u64 seen = __atomic_load_n(&t->dispatch[i].pc, __ATOMIC_ACQUIRE);
                while ((seen == pc || seen == ~pc) && !__atomic_compare_exchange_n(&t->dispatch[i].pc, &seen, A64JitState::NoDispatch(i), false, __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE)) {
                }
            }
        } else {
            entry = {};
        }
        code.EnableWriting();
    }
}

}  // namespace Dynarmic::Backend::X64
