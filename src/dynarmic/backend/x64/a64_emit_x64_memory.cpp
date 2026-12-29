/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/scope_exit.hpp>
#include <mcl/type_traits/integer_of_size.hpp>
#include <xbyak/xbyak.h>
#include <Zydis/Zydis.h>

#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64_memory.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/common/spin_lock_x64.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

void A64EmitX64::GenMemory128Accessors() {
    code.align();
    memory_read_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCallWithReturnPointer(code, [&](Xbyak::Reg64 return_value_ptr, [[maybe_unused]] RegList args) {
        code.mov(code.ABI_PARAM3, code.ABI_PARAM2);
        code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
        code.lea(return_value_ptr, ptr[rsp + ABI_SHADOW_SPACE]);
    });
    code.movups(xmm1, xword[code.ABI_RETURN]);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCall(code);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(xmm1, code.ABI_RETURN);
        code.pinsrq(xmm1, code.ABI_RETURN2, 1);
    } else {
        code.movq(xmm1, code.ABI_RETURN);
        code.movq(xmm2, code.ABI_RETURN2);
        code.punpcklqdq(xmm1, xmm2);
    }
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_read_128, code.getCurr(), "a64_memory_read_128");

    code.align();
    memory_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_write_128, code.getCurr(), "a64_memory_write_128");

    code.align();
    memory_exclusive_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 32 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    code.movaps(xword[code.ABI_PARAM4], xmm2);
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 32 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.pextrq(code.ABI_PARAM6, xmm2, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.punpckhqdq(xmm2, xmm2);
        code.movq(code.ABI_PARAM6, xmm2);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_exclusive_write_128, code.getCurr(), "a64_memory_exclusive_write_128");
}

static bool OnlyAdds(const IR::Inst& add) {
    return !add.GetArg(0).IsImmediate() && add.GetArg(2).IsImmediate() && !add.GetArg(2).GetU1() && !add.HasAssociatedPseudoOperation();
}

// Arithmetic whose NaNs EmitX64 looks at together (FPThreeOp, EmitJoinedVectorOperation): what is alike has the same number; 0: none
static size_t ArithmeticKind(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPDiv32:
        return 32;
    case IR::Opcode::FPAdd64:
    case IR::Opcode::FPSub64:
    case IR::Opcode::FPMul64:
    case IR::Opcode::FPDiv64:
        return 64;
    case IR::Opcode::FPVectorAdd32:
    case IR::Opcode::FPVectorSub32:
    case IR::Opcode::FPVectorMul32:
    case IR::Opcode::FPVectorDiv32:
        return 4 * 32;
    case IR::Opcode::FPVectorAdd64:
    case IR::Opcode::FPVectorSub64:
    case IR::Opcode::FPVectorMul64:
    case IR::Opcode::FPVectorDiv64:
        return 2 * 64 + 1;
    default:
        return 0;
    }
}

void A64EmitX64::FindComputedAtUse(A64EmitContext& ctx) {
    const IR::Inst *before = nullptr, *current = nullptr;
    // of arithmetic: how many steps it takes with those that only compute its operands
    std::vector<std::pair<const IR::Inst*, size_t>> steps;
    const bool joins_steps = code.HasHostFeature(HostFeature::AVX) && !ctx.FPCR().DN() && !ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN);
    for (const auto& inst : ctx.block) {
        before = std::exchange(current, &inst);
        const auto computes = [&](size_t arg, IR::Opcode op) {
            if (inst.GetArg(arg).IsImmediate()) {
                return false;
            }
            const IR::Inst* const value = inst.GetArg(arg).GetInst();
            return value->GetOpcode() == op && value->UseCount() == 1 && !value->GetArg(0).IsImmediate();
        };
        if (const size_t kind = joins_steps ? ArithmeticKind(inst.GetOpcode()) : 0) {
            size_t n = 1;
            for (const size_t arg : {0, 1}) {
                const IR::Value v = inst.GetArg(arg);
                if (v.IsImmediate() || v.GetInst()->UseCount() != 1 || ArithmeticKind(v.GetInst()->GetOpcode()) != kind) {
                    continue;
                }
                const size_t of_it = std::find_if(steps.begin(), steps.end(), [&](const auto& s) { return s.first == v.GetInst(); })->second;
                if (n + of_it <= 4) {  // each keeps its operands and result in registers to the end
                    n += of_it;
                    ctx.computed_at_use.push_back(v.GetInst());
                }
            }
            steps.emplace_back(&inst, n);
            continue;
        }
        switch (inst.GetOpcode()) {
        case IR::Opcode::Add32:
        case IR::Opcode::Add64:
            if (OnlyAdds(inst) && computes(1, inst.GetOpcode() == IR::Opcode::Add64 ? IR::Opcode::LogicalShiftLeft64 : IR::Opcode::LogicalShiftLeft32)) {
                const IR::Inst* const shift = inst.GetArg(1).GetInst();
                if (shift->GetArg(1).IsImmediate() && shift->GetArg(1).GetU8() >= 1 && shift->GetArg(1).GetU8() <= 3) {
                    ctx.computed_at_use.push_back(shift);
                }
            }
            break;
        case IR::Opcode::CountLeadingZeros32:
        case IR::Opcode::CountLeadingZeros64:
            if (code.HasHostFeature(HostFeature::BMI1) && computes(0, inst.GetOpcode() == IR::Opcode::CountLeadingZeros64 ? IR::Opcode::ReverseBits64 : IR::Opcode::ReverseBits32)) {
                ctx.computed_at_use.push_back(inst.GetArg(0).GetInst());
            }
            break;
        case IR::Opcode::GetNZCVFromOp:
            if (computes(0, IR::Opcode::And32) || computes(0, IR::Opcode::And64)) {
                ctx.computed_at_use.push_back(inst.GetArg(0).GetInst());
            }
            break;
        case IR::Opcode::SignExtendByteToWord:
        case IR::Opcode::SignExtendByteToLong:
        case IR::Opcode::ZeroExtendByteToWord:
        case IR::Opcode::ZeroExtendByteToLong:
            if (computes(0, IR::Opcode::LeastSignificantByte)) {
                ctx.computed_at_use.push_back(inst.GetArg(0).GetInst());
            }
            break;
        case IR::Opcode::SignExtendHalfToWord:
        case IR::Opcode::SignExtendHalfToLong:
        case IR::Opcode::ZeroExtendHalfToWord:
        case IR::Opcode::ZeroExtendHalfToLong:
            if (computes(0, IR::Opcode::LeastSignificantHalf)) {
                ctx.computed_at_use.push_back(inst.GetArg(0).GetInst());
            }
            break;
        case IR::Opcode::ZeroExtendLongToQuad: {  // of a U32 in an XMM register
            const IR::Value v = inst.GetArg(0);
            if (computes(0, IR::Opcode::ZeroExtendWordToLong) && before == v.GetInst() && code.HasHostFeature(HostFeature::AVX) && !v.GetInst()->GetArg(0).IsImmediate()) {
                ctx.computed_at_use.push_back(v.GetInst());
            }
            break;
        }
        case IR::Opcode::VectorAnd:
        case IR::Opcode::VectorOr:
        case IR::Opcode::VectorEor:
        case IR::Opcode::VectorAdd8:
        case IR::Opcode::VectorAdd16:
        case IR::Opcode::VectorAdd32:
        case IR::Opcode::VectorAdd64:
        case IR::Opcode::VectorEqual8:
        case IR::Opcode::VectorEqual16:
        case IR::Opcode::VectorEqual32:
        case IR::Opcode::VectorEqual64:
            for (const size_t i : {1, 0}) {
                const IR::Value v = inst.GetArg(i);
                if (code.HasHostFeature(HostFeature::AVX) && !v.IsImmediate() && v.GetInst()->GetOpcode() == IR::Opcode::VectorBroadcast64 && v.GetInst()->UseCount() == 1 && v.GetInst()->GetArg(0).IsImmediate()) {
                    ctx.computed_at_use.push_back(v.GetInst());
                    break;
                }
            }
            break;
        case IR::Opcode::A64SetPC:  // of a guarded link (A64StubLinkPass): the IsZero before it only sets the flag
            if (OnlyBeforeCheckBit(ctx, &inst)) {
                const IR::Value bit = ctx.block.back().GetArg(0);
                if (bit.IsImmediate() || bit.GetInst() != before || before->GetOpcode() != IR::Opcode::IsZero64 || before->UseCount() != 1) {
                    break;
                }
                const IR::Value of = bit.GetInst()->GetArg(0);
                if (!of.IsImmediate() && of.GetInst()->GetOpcode() == IR::Opcode::Sub64 && of.GetInst()->UseCount() == 1 && !of.GetInst()->GetArg(0).IsImmediate() && of.GetInst()->GetArg(1).IsImmediate() &&
                    of.GetInst()->GetArg(2).IsImmediate() && of.GetInst()->GetArg(2).GetU1()) {
                    ctx.computed_at_use.push_back(of.GetInst());
                }
            }
            break;
        default:
            break;
        }
    }
}

// Prologues and epilogues save and restore pairs of callee-saved registers. Those that have no host register are moved between the
// guest's stack and the JitState by 16 bytes: LDP / STP of the thread's own stack only (STP_LDP_gen makes two accesses of those), as
// other code writes and reads the halves one by one, which 16 bytes would have to wait for.
void A64EmitX64::FindPairMoves(A64EmitContext& ctx) {
    ctx.pair_moves.clear();
    ctx.split_reads.clear();
    if (!ctx.folds_addresses || !code.HasHostFeature(HostFeature::AVX) || !do_not_fastmem.empty() || conf.check_halt_on_memory_access) {
        return;
    }
    struct Access {
        const IR::Inst* inst;
        const IR::Inst* base;
        s64 disp;
    };
    const auto access = [&](const IR::Inst& i, size_t acc) -> std::optional<Access> {
        const IR::Value a = i.GetArg(1);
        if (a.IsImmediate() || IsOrdered(i.GetArg(acc).GetAccType()) || ctx.ComputedAtUse(a)) {
            return std::nullopt;
        }
        if (ctx.IsFoldedAdd(a.GetInst())) {
            const IR::Value base = a.GetInst()->GetArg(0);
            return base.IsImmediate() ? std::nullopt : std::optional{Access{&i, base.GetInst(), ctx.FoldedDisp(a)}};
        }
        return Access{&i, a.GetInst(), 0};
    };
    // x19 to x28 without a host register
    const auto reg_of = [&](const IR::Inst* i) -> std::optional<size_t> {
        const size_t r = static_cast<size_t>(i->GetArg(0).GetA64RegRef());
        return r >= 19 && r <= 28 && !PinnedHost(static_cast<int>(r)) ? std::optional{r} : std::nullopt;
    };
    const auto add = [&](const Access& a, size_t ra, const Access& b, size_t rb, const IR::Inst* set_a, const IR::Inst* set_b) {
        const Access &lo = a.disp < b.disp ? a : b;
        const size_t r_lo = a.disp < b.disp ? ra : rb, r_hi = a.disp < b.disp ? rb : ra;
        if (a.base != b.base || std::abs(a.disp - b.disp) != 8 || (r_lo + 1 != r_hi && r_hi + 1 != r_lo) || std::min(ra, rb) % 2 == 0) {
            return;  // (x24 and x25 are not 16 aligned bytes of the JitState)
        }
        ctx.pair_moves.push_back({a.inst, b.inst, {set_a, set_b}, std::min(ra, rb), ra, r_lo > r_hi, static_cast<s32>(lo.disp)});
    };
    // LDP of two registers: one access of 16 bytes, of which each half goes to a register (STP_LDP_gen)
    const auto split = [&](IR::Block::iterator read) {
        std::array<IR::Inst*, 2> half{}, set{};
        auto next = std::next(read);
        for (size_t i = 0; i < 2; i++) {
            if (next == ctx.block.end() || next->GetOpcode() != IR::Opcode::VectorGetElement64 || next->GetArg(0).IsImmediate() || next->GetArg(0).GetInst() != &*read || next->GetArg(1).GetU8() != i) {
                return;
            }
            half[i] = &*next++;
            if (next != ctx.block.end() && next->GetOpcode() == IR::Opcode::A64SetX && !next->GetArg(1).IsImmediate() && next->GetArg(1).GetInst() == half[i]) {
                set[i] = &*next++;
            }
        }
        if (read->UseCount() != 2 || IsOrdered(read->GetArg(2).GetAccType()) || read->GetArg(1).IsImmediate()) {
            return;
        }
        ctx.split_reads.push_back({&*read, half, {}});
        for (size_t i = 0; i < 2; i++) {
            if (set[i]) {
                ctx.split_reads.back().guest[i] = static_cast<int>(set[i]->GetArg(0).GetA64RegRef());
            }
        }
    };
    std::optional<Access> before;  // the access before this one, with only additions between
    size_t before_reg = 0;
    const IR::Inst* before_set = nullptr;
    for (auto it = ctx.block.begin(); it != ctx.block.end(); ++it) {
        switch (it->GetOpcode()) {
        case IR::Opcode::A64WriteMemory64: {
            const IR::Value v = it->GetArg(2);
            const auto a = !v.IsImmediate() && v.GetInst()->GetOpcode() == IR::Opcode::A64GetX ? access(*it, 3) : std::nullopt;
            const auto r = a ? reg_of(v.GetInst()) : std::nullopt;
            if (before && r && before->inst->GetOpcode() == IR::Opcode::A64WriteMemory64) {
                add(*before, before_reg, *a, *r, nullptr, nullptr);
                before.reset();
            } else {
                before = r ? a : std::nullopt;
                before_reg = r.value_or(0);
            }
            break;
        }
        case IR::Opcode::A64ReadMemory64: {
            const auto set = std::next(it);
            const auto a = it->UseCount() == 1 && set != ctx.block.end() && set->GetOpcode() == IR::Opcode::A64SetX && !set->GetArg(1).IsImmediate() && set->GetArg(1).GetInst() == &*it ? access(*it, 2) : std::nullopt;
            const auto r = a ? reg_of(&*set) : std::nullopt;
            if (before && r && before->inst->GetOpcode() == IR::Opcode::A64ReadMemory64) {
                add(*before, before_reg, *a, *r, before_set, &*set);
                before.reset();
            } else {
                before = r ? a : std::nullopt;
                before_reg = r.value_or(0);
                before_set = &*set;
            }
            if (r) {
                it = set;
            }
            break;
        }
        case IR::Opcode::Add64:
        case IR::Opcode::A64GetX:
        case IR::Opcode::A64GetSP:
            break;
        case IR::Opcode::A64ReadMemory128:
            split(it);
            before.reset();
            break;
        case IR::Opcode::ZeroExtendLongToQuad: {
            const IR::Value v = it->GetArg(0);
            const IR::Inst* const load = v.IsImmediate() ? nullptr : ctx.ComputedAtUse(v) ? v.GetInst()->GetArg(0).GetInst() : v.GetInst();
            if (load && load->UseCount() == 1 && load->GetOpcode() == (ctx.ComputedAtUse(v) ? IR::Opcode::A64ReadMemory32 : IR::Opcode::A64ReadMemory64) && !IsOrdered(load->GetArg(2).GetAccType())) {
                ctx.xmm_loads.push_back(load);
            }
            before.reset();
            break;
        }
        default:
            before.reset();
            break;
        }
    }
}

// ARM promises that an LDP of two registers is one access where its address is a multiple of 16. Elsewhere it is two of 8 bytes here, as
// 16 would have to wait for the stores of the halves, if they were just written one by one.
bool A64EmitX64::EmitSplitRead(A64EmitContext& ctx, IR::Inst* inst) {
    const auto it = std::find_if(ctx.split_reads.begin(), ctx.split_reads.end(), [inst](const auto& s) { return s.read == inst; });
    if (it == ctx.split_reads.end()) {
        return false;
    }
    const bool indexed = ctx.ComputedAtUse(inst->GetArg(1));
    auto args = ctx.reg_alloc.GetArgumentInfo(inst, indexed ? std::optional<size_t>{1} : std::nullopt);
    Xbyak::Reg64 vaddr;
    s32 disp = 0;
    if (indexed) {
        const auto sum = ctx.UseSum(inst->GetArg(1).GetInst());
        vaddr = ctx.reg_alloc.ScratchGpr();
        code.lea(vaddr, ptr[sum.address]);
    } else {
        vaddr = ctx.reg_alloc.UseGpr(args[1]);
        disp = ctx.FoldedDisp(inst->GetArg(1));
    }
    std::array<Xbyak::Reg64, 2> to;
    for (const size_t i : {1, 0}) {  // the high half is read first, as by the frontend
        const auto p = it->guest[i] ? PinnedHost(*it->guest[i]) : std::nullopt;
        if (p && *p != vaddr) {
            ctx.reg_alloc.result_hint = static_cast<HostLoc>(p->getIdx());
        }
        to[i] = ctx.reg_alloc.ScratchGpr();
        ctx.reg_alloc.result_hint.reset();
    }
    const Xbyak::Xmm both = ctx.reg_alloc.ScratchXmm();
    const auto end = GenSharedLabel(), aligned = GenSharedLabel();
    code.test(vaddr.cvt8(), 8);
    (disp & 8) != 0 ? code.jnz(*aligned, code.T_NEAR) : code.jz(*aligned, code.T_NEAR);
    for (const size_t i : {1, 0}) {
        const u64 at = code.getCurr<u64>();
        code.mov(to[i], qword[vaddr + disp + 8 * i]);
        AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(read_fallbacks[std::make_tuple(false, size_t{64}, vaddr.getIdx(), to[i].getIdx())])});
    }
    code.L(*end);
    ctx.deferred_emits.emplace_back([=, this] {
        code.L(*aligned);
        const u64 at = code.getCurr<u64>();
        code.vmovups(both, xword[vaddr + disp]);
        AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(read_fallbacks[std::make_tuple(false, size_t{128}, vaddr.getIdx(), both.getIdx())])});
        code.vmovq(to[0], both);
        code.vpextrq(to[1], both, 1);
        code.jmp(*end, code.T_NEAR);
    });
    ctx.reg_alloc.DefineUnread(inst);
    ctx.reg_alloc.DefineValue(it->half[0], to[0]);
    ctx.reg_alloc.DefineValue(it->half[1], to[1]);
    return true;
}

void A64EmitX64::EmitVectorGetElement64(EmitContext& ctx, IR::Inst* inst) {
    auto& splits = static_cast<A64EmitContext&>(ctx).split_reads;
    if (std::any_of(splits.begin(), splits.end(), [inst](const auto& s) { return s.half[0] == inst || s.half[1] == inst; })) {
        ctx.reg_alloc.GetArgumentInfo(inst);
        return;
    }
    EmitX64::EmitVectorGetElement64(ctx, inst);
}

// Whether inst was done with its pair, or needs nothing any more.
bool A64EmitX64::EmitPairMove(A64EmitContext& ctx, IR::Inst* inst, bool read) {
    auto* const pair = ctx.PairMoveOf(inst);
    // (a value that is stored may be older than what its register has now)
    if (!pair || (inst == pair->second && !pair->done) ||
        (inst == pair->first && !read && !(ctx.reg_alloc.IsStoredIn(pair->first->GetArg(2).GetInst(), pair->first_reg) && ctx.reg_alloc.IsStoredIn(pair->second->GetArg(2).GetInst(), 2 * pair->low + 1 - pair->first_reg)))) {
        return false;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (inst == pair->second) {
        if (read) {
            ctx.reg_alloc.DefineUnread(inst);
        }
        return true;
    }
    const Xbyak::Address state = xword[r15 + JSO(reg) + sizeof(u64) * pair->low];
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);  // of a folded add: the base's register
    const Xbyak::Xmm both = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Address memory = xword[vaddr + pair->disp];
    const auto move = [&](const Xbyak::Xmm& to, const Xbyak::Address& from) { pair->swapped ? code.vpermilpd(to, from, 1) : code.vmovups(to, from); };
    const u64 fallback = mcl::bit_cast<u64>((read ? read_fallbacks : write_fallbacks)[std::make_tuple(false, size_t{128}, vaddr.getIdx(), both.getIdx())]);
    if (read) {
        const u64 at = code.getCurr<u64>();
        move(both, memory);
        const u64 behind = code.getCurr<u64>();
        ctx.reg_alloc.FreeStored(pair->low);
        ctx.reg_alloc.FreeStored(pair->low + 1);
        code.vmovaps(state, both);
        if (pair->swapped) {  // the callback's value has the order of the memory
            ctx.deferred_emits.emplace_back([=, this] {
                const u64 swap = code.getCurr<u64>();
                code.vpermilpd(both, both, 1);
                code.jmp(reinterpret_cast<const void*>(behind), code.T_NEAR);
                AddFastmemSite(at, FastmemPatchInfo{swap, fallback});
            });
        } else {
            AddFastmemSite(at, FastmemPatchInfo{behind, fallback});
        }
        ctx.reg_alloc.DefineUnread(inst);
    } else {
        move(both, state);
        const u64 at = code.getCurr<u64>();
        code.vmovups(memory, both);
        AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), fallback});
    }
    pair->done = true;
    return true;
}

// x86Sim: address folding. An Add64(base, imm) whose every use is the address of a plain (not ordered, not exclusive)
// fastmem load or store becomes [base + imm] in each access: LDR/STR/LDUR/LDP/STP with an offset were an lea (or a
// mov + add) into another register before the access. Only with unchecked fastmem (no inline range check on the
// address) outside checked blocks. A fault of such an access is fixed up by FoldedFaultAdjust / GenFoldedFixups.
// An Add64(base, index) with one use, as such an address, is computed by the access: [base + index], or [base + index * 8] for a
// shifted index.
// X86SIM_A64_FOLD=0: off.
void A64EmitX64::FoldAddresses(A64EmitContext& ctx) {
    ctx.folded_adds.clear();
    static const bool enabled = [] { const char* e = std::getenv("X86SIM_A64_FOLD"); return !e || std::atoi(e) != 0; }();
    if (!enabled || !FastmemUnchecked(conf) || !exception_handler.SupportsFastmem() || ctx.checked_memory || conf.check_halt_on_memory_access || conf.page_table) {
        return;
    }
    ctx.folds_addresses = do_not_fastmem.empty();
    // Counts, per eligible Add64, its uses as such an address; it folds when that is all its uses
    std::vector<std::pair<const IR::Inst*, size_t>>& uses = fold_scratch;
    uses.clear();
    for (auto& inst : ctx.block) {
        size_t acc;
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::A64ReadMemory64:
        case IR::Opcode::A64ReadMemory128:
            acc = 2;
            break;
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
            acc = 3;
            break;
        default:
            continue;
        }
        const IR::Value addr = inst.GetArg(1);
        if (addr.IsImmediate() || IsOrdered(inst.GetArg(acc).GetAccType()) || (!do_not_fastmem.empty() && !ShouldFastmem(ctx, &inst))) {
            continue;
        }
        const IR::Inst* add = addr.GetInst();
        if (add->GetOpcode() != IR::Opcode::Add64 || !OnlyAdds(*add)) {
            continue;
        }
        if (!add->GetArg(1).IsImmediate()) {
            if (add->UseCount() == 1) {
                ctx.computed_at_use.push_back(add);
            }
            continue;
        }
        const s64 d = static_cast<s64>(add->GetArg(1).GetImmediateAsU64());
        if (d == 0 || d <= -s64(0x7FFF'FFFF) || d > s64(0x7FFF'FFFF)) {
            continue;
        }
        bool found = false;
        for (auto& [a, n] : uses) {
            if (a == add) {
                n++;
                found = true;
                break;
            }
        }
        if (!found) {
            uses.emplace_back(add, 1);
        }
    }
    for (const auto& [a, n] : uses) {
        if (n == a->UseCount()) {
            ctx.folded_adds.emplace_back(a, static_cast<s32>(a->GetArg(1).GetImmediateAsU64()));
        }
    }
}

// x86Sim: see FoldedFaultAdjust. Entered by the fallback's ret with [rsp] = the access's resume rip and
// [rsp + 8] = what the register held that the fault handler put the address in.
void A64EmitX64::GenFoldedFixups() {
    if (!FastmemUnchecked(conf)) {
        return;
    }
    for (int i = 0; i < 16; i++) {
        if (i == 4 || i == 15) {  // rsp, r15 (the JitState) never hold an address
            continue;
        }
        code.align();
        folded_fixups[i] = code.getCurr<u64>();
        code.mov(Xbyak::Reg64{i}, code.qword[rsp + 8]);
        code.ret(8);
    }
}

void A64EmitX64::GenFastmemFallbacks() {
    // A thunk is mostly the save and restore of the caller-saved registers: ~50 of its ~60 instructions, position
    // independent, a few variants for ~6,000 thunks in every process. Each is encoded once and copied after that.
    std::map<std::pair<bool, std::optional<HostLoc>>, std::vector<u8>> sequences;
    const auto emit_sequence = [&](bool save, std::optional<HostLoc> except) {
        auto& bytes = sequences[{save, except}];
        if (!bytes.empty()) {
            std::memcpy(code.getCurr<u8*>(), bytes.data(), bytes.size());
            code.setSize(code.getSize() + bytes.size());
            return;
        }
        const u8* const start = code.getCurr();
        // The guest registers that are pinned are stored for the callback and loaded after it, which may have changed them
        std::vector<HostLoc> regs;
        std::copy_if(ABI_ALL_CALLER_SAVE.begin(), ABI_ALL_CALLER_SAVE.end(), std::back_inserter(regs), [&](HostLoc loc) {
            return loc != except && !(HostLocIsGPR(loc) && IsPinnedHost(static_cast<int>(loc)));
        });
        if (save) {
            code.pushfq();  // the translated code may count on them after the access (KeepsHostFlags)
            code.sub(rsp, 8);
            ABI_PushRegistersAndAdjustStack(code, regs);
            code.call(qword[r15 + JSO(store_pinned)]);
            code.sub(rsp, 8);
            code.push(qword[r15 + JSO(load_pinned)]);  // (the callback may run translated code)
        } else {
            const bool result = except && HostLocIsGPR(*except);  // (it may be in the place of a guest register)
            if (result) {
                code.mov(qword[rsp + 8], HostLocToReg64(*except));
            }
            code.call(qword[rsp]);
            if (result) {
                code.mov(HostLocToReg64(*except), qword[rsp + 8]);
            }
            code.add(rsp, 16);
            ABI_PopRegistersAndAdjustStack(code, regs);
            code.add(rsp, 8);
            code.popfq();
        }
        bytes.assign(start, code.getCurr());
    };
    const auto save_all = [&] { emit_sequence(true, std::nullopt); };
    const auto restore_all = [&] { emit_sequence(false, std::nullopt); };
    const auto save_except = [&](HostLoc loc) { emit_sequence(true, loc); };
    const auto restore_except = [&](HostLoc loc) { emit_sequence(false, loc); };

    const std::initializer_list<int> idxes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::array<std::pair<size_t, ArgCallback>, 4> read_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryRead8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryRead16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryRead32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryRead64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWrite8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWrite16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWrite32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWrite64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> exclusive_write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive64>(conf.callbacks)},
    }};

    for (bool ordered : {false, true}) {
        for (int vaddr_idx : idxes) {
            if (vaddr_idx == 4 || vaddr_idx == 15) {
                continue;
            }

            for (int value_idx : idxes) {
                code.align();
                read_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_except(HostLocXmmIdx(value_idx));
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                if (ordered) {
                    code.mfence();
                }
                code.call(memory_read_128);
                if (value_idx != 1) {
                    code.movaps(Xbyak::Xmm{value_idx}, xmm1);
                }
                restore_except(HostLocXmmIdx(value_idx));
                code.ret();
                PerfMapRegister(read_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_read_fallback_128");

                code.align();
                write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_all();
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                code.call(memory_write_128);
                if (ordered) {
                    code.mfence();
                }
                restore_all();
                code.ret();
                PerfMapRegister(write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_write_fallback_128");

                code.align();
                exclusive_write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_except(HostLoc::RAX);
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                if (code.HasHostFeature(HostFeature::SSE41)) {
                    code.movq(xmm2, rax);
                    code.pinsrq(xmm2, rdx, 1);
                } else {
                    code.movq(xmm2, rax);
                    code.movq(xmm0, rdx);
                    code.punpcklqdq(xmm2, xmm0);
                }
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                code.call(memory_exclusive_write_128);
                restore_except(HostLoc::RAX);
                code.ret();
                PerfMapRegister(exclusive_write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_exclusive_write_fallback_128");

                for (const size_t bitsize : {size_t{32}, size_t{64}}) {
                    if (ordered || !code.HasHostFeature(HostFeature::AVX)) {
                        break;
                    }
                    const size_t callback = bitsize == 32 ? 2 : 3;
                    code.align();
                    read_fallbacks[std::make_tuple(false, bitsize + kInXmm, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_except(HostLocXmmIdx(value_idx));
                    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                    }
                    read_callbacks[callback].second.EmitCall(code);
                    bitsize == 32 ? code.vmovd(Xbyak::Xmm{value_idx}, code.ABI_RETURN.cvt32()) : code.vmovq(Xbyak::Xmm{value_idx}, code.ABI_RETURN);
                    restore_except(HostLocXmmIdx(value_idx));
                    code.ret();

                    code.align();
                    write_fallbacks[std::make_tuple(false, bitsize + kInXmm, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_all();
                    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                    }
                    bitsize == 32 ? code.vmovd(code.ABI_PARAM3.cvt32(), Xbyak::Xmm{value_idx}) : code.vmovq(code.ABI_PARAM3, Xbyak::Xmm{value_idx});
                    write_callbacks[callback].second.EmitCall(code);
                    restore_all();
                    code.ret();
                }

                if (value_idx == kZeroValue && !ordered) {
                    for (const auto& [bitsize, callback] : write_callbacks) {
                        code.align();
                        write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                        save_all();
                        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        }
                        code.xor_(code.ABI_PARAM3.cvt32(), code.ABI_PARAM3.cvt32());
                        callback.EmitCall(code);
                        restore_all();
                        code.ret();
                    }
                }
                if (value_idx == 4 || value_idx == 15) {
                    continue;
                }

                for (const auto& [bitsize, callback] : read_callbacks) {
                    code.align();
                    read_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_except(HostLocRegIdx(value_idx));
                    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                    }
                    if (ordered) {
                        code.mfence();
                    }
                    callback.EmitCall(code);
                    if (value_idx != code.ABI_RETURN.getIdx()) {
                        code.mov(Xbyak::Reg64{value_idx}, code.ABI_RETURN);
                    }
                    restore_except(HostLocRegIdx(value_idx));
                    code.ZeroExtendFrom(bitsize, Xbyak::Reg64{value_idx});
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(read_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_read_fallback_{}", bitsize));
                    }
                }

                for (const auto& [bitsize, callback] : write_callbacks) {
                    code.align();
                    write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_all();
                    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
                        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
                    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                    } else {
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        }
                    }
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
                    callback.EmitCall(code);
                    if (ordered) {
                        code.mfence();
                    }
                    restore_all();
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_write_fallback_{}", bitsize));
                    }
                }

                for (const auto& [bitsize, callback] : exclusive_write_callbacks) {
                    code.align();
                    exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_except(HostLoc::RAX);
                    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
                        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
                    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                    } else {
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        }
                    }
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
                    code.mov(code.ABI_PARAM4, rax);
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM4);
                    callback.EmitCall(code);
                    restore_except(HostLoc::RAX);
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_exclusive_write_fallback_{}", bitsize));
                    }
                }
            }
        }
    }
}

#define Axx A64
#define AxxJSO(field) JSO(field)
#include "dynarmic/backend/x64/emit_x64_memory.cpp.inc"
#undef AxxJSO
#undef Axx

void A64EmitX64::EmitA64ReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (!EmitPairMove(ctx, inst, true)) {
        EmitMemoryRead<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (!EmitSplitRead(ctx, inst)) {
        EmitMemoryRead<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    }
}

void A64EmitX64::EmitA64WriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<8, &A64::UserCallbacks::MemoryWrite8>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<16, &A64::UserCallbacks::MemoryWrite16>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<32, &A64::UserCallbacks::MemoryWrite32>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (!EmitPairMove(ctx, inst, false)) {
        EmitMemoryWrite<64, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64WriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<128, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
}

void A64EmitX64::EmitA64ClearExclusive(A64EmitContext&, IR::Inst*) {
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
}

void A64EmitX64::EmitA64ExclusiveReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    }
}

void A64EmitX64::EmitCheckMemoryAbort(A64EmitContext&, IR::Inst* inst, Xbyak::Label* end) {
    if (!conf.check_halt_on_memory_access) {
        return;
    }

    Xbyak::Label skip;

    const A64::LocationDescriptor current_location{IR::LocationDescriptor{inst->GetArg(0).GetU64()}};

    code.test(dword[r15 + JSO(halt_reason)], static_cast<u32>(HaltReason::MemoryAbort));
    if (end) {
        code.jz(*end, code.T_NEAR);
    } else {
        code.jz(skip, code.T_NEAR);
    }
    code.mov(rax, current_location.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
    code.L(skip);
}

}  // namespace Dynarmic::Backend::X64

// ---- LSE atomics (designgears/x86sim) --------------------------------------------------------------------------
// Inline lock-prefixed x86 on the fastmem address (r13 + vaddr). x86 locked RMWs are full barriers, so the
// acquire/release variants need nothing extra. Callback memory uses the embedder's compare-exchange.

namespace Dynarmic::Backend::X64 {

namespace {

u64 SizedRead(A64::UserCallbacks* cb, u64 vaddr, size_t log2) {
    switch (log2) {
    case 0: return cb->MemoryRead8(vaddr);
    case 1: return cb->MemoryRead16(vaddr);
    case 2: return cb->MemoryRead32(vaddr);
    default: return cb->MemoryRead64(vaddr);
    }
}

void SizedWrite(A64::UserCallbacks* cb, u64 vaddr, size_t log2, u64 value) {
    switch (log2) {
    case 0: cb->MemoryWrite8(vaddr, static_cast<u8>(value)); break;
    case 1: cb->MemoryWrite16(vaddr, static_cast<u16>(value)); break;
    case 2: cb->MemoryWrite32(vaddr, static_cast<u32>(value)); break;
    default: cb->MemoryWrite64(vaddr, value); break;
    }
}

s64 SignExtendSized(u64 v, size_t log2) {
    const int shift = 64 - (8 << log2);
    return static_cast<s64>(v << shift) >> shift;
}

u64 AtomicRMWFallback(A64::UserCallbacks* cb, u64 vaddr, u64 operand, u64 imm) {
    const size_t log2 = imm & 0xf;
    const size_t size = size_t{1} << log2;
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = 0;
    operand &= mask;
    bool atomic = true;
    for (;;) {
        u64 nv = 0;
        switch (imm >> 4) {
        case 0: nv = old + operand; break;
        case 1: nv = old & ~operand; break;
        case 2: nv = old ^ operand; break;
        case 3: nv = old | operand; break;
        case 4: nv = SignExtendSized(old, log2) > SignExtendSized(operand, log2) ? old : operand; break;
        case 5: nv = SignExtendSized(old, log2) < SignExtendSized(operand, log2) ? old : operand; break;
        case 6: nv = old > operand ? old : operand; break;
        case 7: nv = old < operand ? old : operand; break;
        default: nv = operand; break;
        }
        if (!atomic) {
            SizedWrite(cb, vaddr, log2, nv);
            return old;
        }
        switch (cb->MemoryAtomicCompareExchange(vaddr, size, &old, &nv)) {
        case A64::AtomicCompareExchangeResult::Mismatch:
            continue;
        case A64::AtomicCompareExchangeResult::Unsupported:
            old = SizedRead(cb, vaddr, log2) & mask;
            atomic = false;
            continue;
        case A64::AtomicCompareExchangeResult::Exchanged:
        case A64::AtomicCompareExchangeResult::Abort:
            return old;
        }
    }
}

template<size_t log2>
u64 AtomicCASFallback(A64::UserCallbacks* cb, u64 vaddr, u64 expected, u64 desired) {
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = expected & mask;
    if (cb->MemoryAtomicCompareExchange(vaddr, size_t{1} << log2, &old, &desired) ==
        A64::AtomicCompareExchangeResult::Unsupported) {
        old = SizedRead(cb, vaddr, log2) & mask;
        if (old == (expected & mask)) {
            SizedWrite(cb, vaddr, log2, desired);
        }
    }
    return old;
}

void AtomicCAS128Fallback(A64::UserCallbacks* cb, u64 vaddr, A64::Vector* expected, const A64::Vector* desired) {
    const auto result = cb->MemoryAtomicCompareExchange(vaddr, sizeof(*expected), expected, desired);
    ASSERT_MSG(result != A64::AtomicCompareExchangeResult::Unsupported,
               "CASP (128-bit) requires an atomic compare-exchange callback or fastmem");
}

Xbyak::Address SizedPtr(BlockOfCode& code, size_t log2, const Xbyak::RegExp& e) {
    switch (log2) {
    case 0: return code.byte[e];
    case 1: return code.word[e];
    case 2: return code.dword[e];
    default: return code.qword[e];
    }
}

Xbyak::Reg SizedReg(const Xbyak::Reg64& r, size_t log2) {
    switch (log2) {
    case 0: return r.cvt8();
    case 1: return r.cvt16();
    case 2: return r.cvt32();
    default: return r;
    }
}

// dst = zero- or sign-extension of the low (8 << log2) bits of src, as a 64-bit value.
void Extend(BlockOfCode& code, const Xbyak::Reg64& dst, const Xbyak::Reg64& src, size_t log2, bool sign) {
    switch (log2) {
    case 0: sign ? code.movsx(dst, src.cvt8()) : code.movzx(dst.cvt32(), src.cvt8()); break;
    case 1: sign ? code.movsx(dst, src.cvt16()) : code.movzx(dst.cvt32(), src.cvt16()); break;
    case 2: sign ? code.movsxd(dst, src.cvt32()) : code.mov(dst.cvt32(), src.cvt32()); break;
    default: if (dst != src) code.mov(dst, src); break;
    }
}

// Darwin's top-byte-ignore: plain loads/stores reach a tagged address through the fastmem fallback (inline check or
// fault -> callback), atomics have no fallback site (a tagged address used to assert "not a fastmem patch location").
// Drop the tag inline instead: two shifts on a scratch copy of the address.
void StripTag(BlockOfCode& code, const Xbyak::Reg64& vaddr) {
    code.shl(vaddr, 8);
    code.shr(vaddr, 8);
}

}  // namespace

void A64EmitX64::EmitA64AtomicRMW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const u8 imm = args[3].GetImmediateU8();
    const size_t log2 = imm & 0xf;
    const unsigned op = imm >> 4;

    if (!conf.fastmem_pointer) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicRMWFallback);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (op == 0 || op == 8) {
        const Xbyak::Reg64 value = ctx.reg_alloc.UseScratchGpr(args[2]);
        const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
        StripTag(code, vaddr);
        const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
        if (op == 0) {
            code.lock();
            code.xadd(mem, SizedReg(value, log2));
        } else {
            code.xchg(mem, SizedReg(value, log2));  // xchg with memory is implicitly locked
        }
        Extend(code, value, value, log2, false);
        ctx.reg_alloc.DefineValue(inst, value);
        return;
    }

    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg64 operand = ctx.reg_alloc.UseScratchGpr(args[2]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 cur = ctx.reg_alloc.ScratchGpr();
    const bool is_signed = op == 4 || op == 5;
    const bool is_minmax = op >= 4;
    if (is_minmax) {
        Extend(code, operand, operand, log2, is_signed);
    } else if (op == 1) {
        code.not_(operand);
    }

    const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
    switch (log2) {
    case 0: code.movzx(eax, mem); break;
    case 1: code.movzx(eax, mem); break;
    case 2: code.mov(eax, mem); break;
    default: code.mov(rax, mem); break;
    }

    Xbyak::Label loop;
    code.L(loop);
    if (is_minmax) {
        Extend(code, cur, rax, log2, is_signed);
        code.mov(tmp, cur);
        code.cmp(cur, operand);
        switch (op) {
        case 4: code.cmovl(tmp, operand); break;   // SMAX: cur < operand -> operand
        case 5: code.cmovg(tmp, operand); break;   // SMIN
        case 6: code.cmovb(tmp, operand); break;   // UMAX
        case 7: code.cmova(tmp, operand); break;   // UMIN
        }
    } else {
        code.mov(tmp, rax);
        switch (op) {
        case 1: code.and_(tmp, operand); break;  // CLR (operand already inverted)
        case 2: code.xor_(tmp, operand); break;
        case 3: code.or_(tmp, operand); break;
        }
    }
    code.lock();
    code.cmpxchg(mem, SizedReg(tmp, log2));
    code.jnz(loop);

    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 0);
}

void A64EmitX64::EmitA64AtomicCAS16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 1);
}

void A64EmitX64::EmitA64AtomicCAS32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 2);
}

void A64EmitX64::EmitA64AtomicCAS64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 3);
}

void A64EmitX64::EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (!conf.fastmem_pointer) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        static constexpr auto fallback = std::array{
            &AtomicCASFallback<0>, &AtomicCASFallback<1>, &AtomicCASFallback<2>, &AtomicCASFallback<3>,
        };
        code.CallFunction(fallback[log2]);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    ctx.reg_alloc.UseScratch(args[2], HostLoc::RAX);
    const Xbyak::Reg64 desired = ctx.reg_alloc.UseGpr(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    code.lock();
    code.cmpxchg(SizedPtr(code, log2, FastmemBase(conf, vaddr)), SizedReg(desired, log2));
    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS128(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!conf.fastmem_pointer) {
        constexpr u32 stack_space = 32 + ABI_SHADOW_SPACE;
        const auto vaddr = ctx.reg_alloc.UseGpr(args[1]);
        const auto expected = ctx.reg_alloc.UseXmm(args[2]);
        const auto desired = ctx.reg_alloc.UseXmm(args[3]);
        const auto result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.EndOfAllocScope();

        ctx.reg_alloc.HostCall(nullptr);
        ctx.reg_alloc.AllocStackSpace(stack_space);
        code.mov(code.ABI_PARAM2, vaddr);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
        code.movups(xword[code.ABI_PARAM3], expected);
        code.movups(xword[code.ABI_PARAM4], desired);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicCAS128Fallback);
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(stack_space);
        ctx.reg_alloc.DefineValue(inst, result);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    const Xbyak::Xmm expected = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::Xmm desired = ctx.reg_alloc.UseXmm(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

    code.movq(rax, expected);
    code.movq(rbx, desired);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pextrq(rdx, expected, 1);
        code.pextrq(rcx, desired, 1);
    } else {
        code.movaps(result, expected);
        code.punpckhqdq(result, result);
        code.movq(rdx, result);
        code.movaps(result, desired);
        code.punpckhqdq(result, result);
        code.movq(rcx, result);
    }
    code.lock();
    code.cmpxchg16b(ptr[FastmemBase(conf, vaddr)]);
    code.movq(result, rax);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pinsrq(result, rdx, 1);
    } else {
        const Xbyak::Xmm hi = ctx.reg_alloc.ScratchXmm();
        code.movq(hi, rdx);
        code.punpcklqdq(result, hi);
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

}  // namespace Dynarmic::Backend::X64
