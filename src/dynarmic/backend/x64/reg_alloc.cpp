/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/ir/basic_block.h"

#include <algorithm>
#include <bit>
#include <numeric>
#include <utility>

#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <xbyak/xbyak.h>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/backend/x64/verbose_debugging_output.h"

namespace Dynarmic::Backend::X64 {

#define MAYBE_AVX(OPCODE, ...)                       \
    [&] {                                            \
        if (code.HasHostFeature(HostFeature::AVX)) { \
            code.v##OPCODE(__VA_ARGS__);             \
        } else {                                     \
            code.OPCODE(__VA_ARGS__);                \
        }                                            \
    }()

static bool CanExchange(HostLoc a, HostLoc b) {
    return HostLocIsGPR(a) && HostLocIsGPR(b);
}

// Minimum number of bits required to represent a type
static size_t GetBitWidth(IR::Type type) {
    switch (type) {
    case IR::Type::A32Reg:
    case IR::Type::A32ExtReg:
    case IR::Type::A64Reg:
    case IR::Type::A64Vec:
    case IR::Type::CoprocInfo:
    case IR::Type::Cond:
    case IR::Type::Void:
    case IR::Type::Table:
    case IR::Type::AccType:
        ASSERT_FALSE("Type {} cannot be represented at runtime", type);
    case IR::Type::Opaque:
        ASSERT_FALSE("Not a concrete type");
    case IR::Type::U1:
        return 8;
    case IR::Type::U8:
        return 8;
    case IR::Type::U16:
        return 16;
    case IR::Type::U32:
        return 32;
    case IR::Type::U64:
        return 64;
    case IR::Type::U128:
        return 128;
    case IR::Type::NZCVFlags:
        return 32;  // TODO: Update to 16 when flags optimization is done
    }
    UNREACHABLE();
}

static bool IsValuelessType(IR::Type type) {
    switch (type) {
    case IR::Type::Table:
        return true;
    default:
        return false;
    }
}

bool HostLocInfo::IsLocked() const {
    return is_being_used_count > 0;
}

bool HostLocInfo::IsEmpty() const {
    return is_being_used_count == 0 && values.empty();
}

bool HostLocInfo::IsLastUse() const {
    return is_being_used_count == 0 && current_references == 1 && accumulated_uses + 1 == total_uses;
}

bool HostLocInfo::HasLaterUses() const {
    return accumulated_uses + current_references < total_uses;
}

// The value defined next replaces what is here, which nothing reads after the current instruction.
void HostLocInfo::Overwrite() {
    ASSERT(!HasLaterUses());
    home.reset();
    is_being_used_count++;
    is_scratch = true;
    is_set_last_use = true;
}

void HostLocInfo::SetLastUse() {
    ASSERT(IsLastUse());
    is_set_last_use = true;
}

void HostLocInfo::ReadLock() {
    ASSERT(!is_scratch);
    is_being_used_count++;
}

void HostLocInfo::WriteLock() {
    ASSERT(is_being_used_count == 0);
    home.reset();
    is_being_used_count++;
    is_scratch = true;
}

void HostLocInfo::AddArgReference() {
    current_references++;
    ASSERT(accumulated_uses + current_references <= total_uses);
}

void HostLocInfo::ReleaseOne() {
    is_being_used_count--;
    is_scratch = false;

    if (current_references == 0)
        return;

    accumulated_uses++;
    current_references--;

    if (current_references == 0)
        ReleaseAll();
}

void HostLocInfo::ReleaseAll() {
    accumulated_uses += current_references;
    current_references = 0;

    is_set_last_use = false;

    if (total_uses == accumulated_uses) {
        values.clear();
        accumulated_uses = 0;
        total_uses = 0;
        max_bit_width = 0;
        home.reset();
    }

    is_being_used_count = 0;
    is_scratch = false;
}

bool HostLocInfo::ContainsValue(const IR::Inst* inst) const {
    return std::find(values.begin(), values.end(), inst) != values.end();
}

size_t HostLocInfo::GetMaxBitWidth() const {
    return max_bit_width;
}

void HostLocInfo::AddValue(IR::Inst* inst) {
    if (is_set_last_use) {
        is_set_last_use = false;
        values.clear();
    }
    values.push_back(inst);
    total_uses += static_cast<std::uint32_t>(inst->UseCount());
    max_bit_width = std::max(max_bit_width, static_cast<std::uint8_t>(GetBitWidth(inst->GetType())));
    if (max_bit_width > home_bits) {
        home.reset();
    }
}

void HostLocInfo::EmitVerboseDebuggingOutput(BlockOfCode& code, size_t host_loc_index) const {
    using namespace Xbyak::util;
    for (IR::Inst* value : values) {
        code.mov(code.ABI_PARAM1, rsp);
        code.mov(code.ABI_PARAM2, host_loc_index);
        code.mov(code.ABI_PARAM3, value->GetName());
        code.mov(code.ABI_PARAM4, GetBitWidth(value->GetType()));
        code.CallFunction(PrintVerboseDebuggingOutputLine);
    }
}

IR::Type Argument::GetType() const {
    return value.GetType();
}

bool Argument::IsImmediate() const {
    return value.IsImmediate();
}

bool Argument::IsVoid() const {
    return GetType() == IR::Type::Void;
}

bool Argument::FitsInImmediateU32() const {
    if (!IsImmediate())
        return false;
    const u64 imm = value.GetImmediateAsU64();
    return imm < 0x100000000;
}

bool Argument::FitsInImmediateS32() const {
    if (!IsImmediate())
        return false;
    const s64 imm = static_cast<s64>(value.GetImmediateAsU64());
    return -s64(0x80000000) <= imm && imm <= s64(0x7FFFFFFF);
}

bool Argument::GetImmediateU1() const {
    return value.GetU1();
}

u8 Argument::GetImmediateU8() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100);
    return u8(imm);
}

u16 Argument::GetImmediateU16() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x10000);
    return u16(imm);
}

u32 Argument::GetImmediateU32() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100000000);
    return u32(imm);
}

u64 Argument::GetImmediateS32() const {
    ASSERT(FitsInImmediateS32());
    return value.GetImmediateAsU64();
}

u64 Argument::GetImmediateU64() const {
    return value.GetImmediateAsU64();
}

IR::Cond Argument::GetImmediateCond() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::Cond);
    return value.GetCond();
}

IR::AccType Argument::GetImmediateAccType() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::AccType);
    return value.GetAccType();
}

bool Argument::IsInGpr() const {
    if (IsImmediate())
        return false;
    return HostLocIsGPR(*reg_alloc.ValueLocation(value.GetInst()));
}

bool Argument::IsInXmm() const {
    if (IsImmediate())
        return false;
    return HostLocIsXMM(*reg_alloc.ValueLocation(value.GetInst()));
}

bool Argument::IsInMemory() const {
    if (IsImmediate())
        return false;
    return HostLocIsSpill(*reg_alloc.ValueLocation(value.GetInst()));
}

RegAlloc::RegAlloc(BlockOfCode& code, std::span<const HostLoc> gpr_order, std::span<const HostLoc> xmm_order, std::span<const Pinned> pinned, std::vector<HostLocInfo>& locations)
        : gpr_order(gpr_order)
        , xmm_order(xmm_order)
        , pinned(pinned)
        , hostloc_info(locations)
        , code(code) {
    hostloc_info.resize(HostLocCount);
    ForgetHomes();
}

RegAlloc::ArgumentInfo RegAlloc::GetArgumentInfo(IR::Inst* inst, std::optional<size_t> without, std::optional<size_t> also_without) {
    ArgumentInfo ret = {Argument{*this}, Argument{*this}, Argument{*this}, Argument{*this}};
    for (size_t i = 0; i < inst->NumArgs(); i++) {
        const IR::Value arg = inst->GetArg(i);
        ret[i].value = arg;
        if (i != without && i != also_without && !arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            const auto loc = ValueLocation(arg.GetInst());
            ASSERT_MSG(loc, "argument must already been defined");
            LocInfo(*loc).AddArgReference();
        }
    }
    return ret;
}

void RegAlloc::RegisterPseudoOperation(IR::Inst* inst) {
    ASSERT(IsValueLive(inst) || !inst->HasUses());

    for (size_t i = 0; i < inst->NumArgs(); i++) {
        const IR::Value arg = inst->GetArg(i);
        if (!arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            if (const auto loc = ValueLocation(arg.GetInst())) {
                // May not necessarily have a value (e.g. CMP variant of Sub32).
                LocInfo(*loc).AddArgReference();
            }
        }
    }
}

bool RegAlloc::IsValueLive(IR::Inst* inst) const {
    return !!ValueLocation(inst);
}

Xbyak::Reg64 RegAlloc::UseGpr(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToReg64(UseImpl(arg.value, gpr_order));
}

Xbyak::Xmm RegAlloc::UseXmm(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToXmm(UseImpl(arg.value, xmm_order));
}

OpArg RegAlloc::UseOpArg(Argument& arg) {
    if (IsStored(arg)) {
        arg.allocated = true;
        const HostLoc loc = *ValueLocation(arg.value.GetInst());
        LocInfo(loc).ReadLock();
        return GuestToOpArg(loc);
    }
    return UseGpr(arg);
}

bool RegAlloc::IsStored(const Argument& arg) const {
    if (arg.IsImmediate()) {
        return false;
    }
    const auto loc = ValueLocation(arg.value.GetInst());
    return loc && HostLocIsGuest(*loc) && LocInfo(*loc).IsLastUse();
}

bool RegAlloc::IsStoredIn(const Argument& arg, size_t guest) const {
    return !arg.IsImmediate() && ValueLocation(arg.value.GetInst()) == HostLocGuest(guest);
}

bool RegAlloc::DefineStored(IR::Inst* inst, size_t guest) {
    const HostLoc loc = HostLocGuest(guest);
    if (!LocInfo(loc).IsEmpty()) {
        return false;
    }
    DefineValueImpl(inst, loc);
    return true;
}

constexpr size_t kRegisters = static_cast<size_t>(HostLoc::XMM15) + 1;

void RegAlloc::SetHome(HostLoc loc, HostLoc home, size_t bits) {
    HostLocInfo& info = LocInfo(loc);
    if (info.GetMaxBitWidth() <= bits) {
        info.home = home;
        info.home_bits = static_cast<std::uint8_t>(bits);
    }
}

void RegAlloc::ForgetHome(HostLoc home) {
    for (size_t i = 0; i < kRegisters; i++) {
        if (hostloc_info[i].home == home) {
            hostloc_info[i].home.reset();
        }
    }
}

void RegAlloc::ForgetHomes() {
    for (size_t i = 0; i < kRegisters; i++) {
        hostloc_info[i].home.reset();
    }
}

// Whether what is in the register is in memory too, and is taken from there from now on
bool RegAlloc::GoHome(HostLoc loc) {
    if (!LocInfo(loc).home || in_host_call) {
        return false;
    }
    const HostLoc home = *LocInfo(loc).home;
    if (!LocInfo(home).IsEmpty()) {
        return false;
    }
    LocInfo(home) = std::exchange(LocInfo(loc), {});
    LocInfo(home).home.reset();
    return true;
}

void RegAlloc::FreeStored(size_t guest) {
    FreeStored(HostLocGuest(guest), gpr_order);
}

void RegAlloc::FreeStored(A64::Vec vec) {
    FreeStored(HostLocGuestVec(static_cast<size_t>(vec)), xmm_order);
}

void RegAlloc::FreeStored(HostLoc loc, std::span<const HostLoc> order) {
    ForgetHome(loc);
    if (!std::as_const(*this).LocInfo(loc).HasLaterUses()) {
        return;
    }
    if (AllLocked(order)) {
        const HostLoc slot = FindFreeSpill();
        if (HostLocIsGuestVec(loc)) {
            MAYBE_AVX(movaps, Xbyak::util::xmm0, GuestVecToOpArg(loc, 128));
            MAYBE_AVX(movaps, SpillToOpArg(slot), Xbyak::util::xmm0);
        } else {
            code.push(GuestToOpArg(loc));
            code.pop(code.qword[SpillToOpArg(slot).getRegExp()]);
        }
        LocInfo(slot) = std::exchange(LocInfo(loc), {});
        return;
    }
    const HostLoc to = SelectARegister(order);
    MoveOutOfTheWay(to);
    Move(to, loc);
    LocInfo(to).home.reset();
}

void RegAlloc::FreeAllStored() {
    ForgetHomes();
    for (size_t guest = 0; guest < GuestLocCount; guest++) {
        FreeStored(guest);
    }
    for (size_t vec = 0; vec < GuestVecLocCount; vec++) {
        FreeStored(static_cast<A64::Vec>(vec));
    }
}

void RegAlloc::DefineUnread(IR::Inst* inst) {
    DefineValueImpl(inst, FindFreeSpill());
}

void RegAlloc::Use(Argument& arg, HostLoc host_loc) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    UseImpl(arg.value, {&host_loc, 1});
}

Xbyak::Reg64 RegAlloc::UseScratchGpr(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToReg64(UseScratchImpl(arg.value, gpr_order));
}

Xbyak::Xmm RegAlloc::UseScratchXmm(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToXmm(UseScratchImpl(arg.value, xmm_order));
}

void RegAlloc::UseScratch(Argument& arg, HostLoc host_loc) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    UseScratchImpl(arg.value, {&host_loc, 1});
}

void RegAlloc::DefineValue(IR::Inst* inst, const Xbyak::Reg& reg) {
    ASSERT(reg.getKind() == Xbyak::Operand::XMM || reg.getKind() == Xbyak::Operand::REG);
    const auto hostloc = static_cast<HostLoc>(reg.getIdx() + static_cast<size_t>(reg.getKind() == Xbyak::Operand::XMM ? HostLoc::XMM0 : HostLoc::RAX));
    DefineValueImpl(inst, hostloc);
}

void RegAlloc::DefineValue(IR::Inst* inst, Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    DefineValueImpl(inst, arg.value);
}

void RegAlloc::Release(const Xbyak::Reg& reg) {
    ASSERT(reg.getKind() == Xbyak::Operand::XMM || reg.getKind() == Xbyak::Operand::REG);
    const auto hostloc = static_cast<HostLoc>(reg.getIdx() + static_cast<size_t>(reg.getKind() == Xbyak::Operand::XMM ? HostLoc::XMM0 : HostLoc::RAX));
    LocInfo(hostloc).ReleaseOne();
}

bool RegAlloc::IsPinned(HostLoc loc) const {
    return std::any_of(pinned.begin(), pinned.end(), [loc](const Pinned& p) { return p.loc == loc; });
}

static HostLoc LocationOf(const Xbyak::Reg& reg) {
    return reg.isXMM() ? HostLocXmmIdx(reg.getIdx()) : HostLocRegIdx(reg.getIdx());
}

void RegAlloc::StorePinned(const Pinned& p) {
    HostLocIsXMM(p.loc) ? code.vmovaps(code.xword[Xbyak::util::r15 + p.offset], HostLocToXmm(p.loc)) : code.mov(code.qword[Xbyak::util::r15 + p.offset], HostLocToReg64(p.loc));
}

void RegAlloc::LoadPinned(const Pinned& p) {
    HostLocIsXMM(p.loc) ? code.vmovaps(HostLocToXmm(p.loc), code.xword[Xbyak::util::r15 + p.offset]) : code.mov(HostLocToReg64(p.loc), code.qword[Xbyak::util::r15 + p.offset]);
}

void RegAlloc::FreePinned(const Xbyak::Reg& reg) {
    const auto loc = LocationOf(reg);
    const auto& order = OrderOf(loc);
    ForgetConstant(loc);
    if (!LocInfo(loc).HasLaterUses()) {
        return;
    }
    const HostLoc to = AllLocked(order) ? FindFreeSpill() : SelectARegister(order);
    Move(LocInfo(to).IsEmpty() ? to : FindFreeSpill(), loc);
}

bool RegAlloc::IsIn(const Argument& arg, const Xbyak::Reg& reg) const {
    return !arg.IsImmediate() && ValueLocation(arg.value.GetInst()) == LocationOf(reg);
}

std::optional<Xbyak::Xmm> RegAlloc::XmmWithin(const Argument& arg, size_t bits) const {
    if (arg.IsImmediate()) {
        return std::nullopt;
    }
    const HostLoc loc = *ValueLocation(arg.value.GetInst());
    return HostLocIsXMM(loc) && !LocInfo(loc).IsLocked() && LocInfo(loc).GetMaxBitWidth() <= bits ? std::optional{HostLocToXmm(loc)} : std::nullopt;
}

size_t RegAlloc::WidthIn(const Xbyak::Reg& reg) const {
    return LocInfo(LocationOf(reg)).GetMaxBitWidth();
}

void RegAlloc::OrderForScratch(ArgumentInfo& args) const {
    if (args[0].IsImmediate() || args[1].IsImmediate()) {
        return;
    }
    const auto costs_nothing = [this](const Argument& arg) {
        const auto loc = ValueLocation(arg.value.GetInst());
        return loc && HostLocIsGPR(*loc) && !LocInfo(*loc).IsLocked() && LocInfo(*loc).IsLastUse() && (result_hint ? loc == result_hint : !IsPinned(*loc));
    };
    if (!costs_nothing(args[0]) && costs_nothing(args[1])) {
        std::swap(args[0].value, args[1].value);
    }
}

bool RegAlloc::TakeResultHint(std::span<const HostLoc> desired_locations) {
    if (!result_hint || desired_locations.data() != OrderOf(*result_hint).data()) {
        return false;
    }
    const auto& info = std::as_const(*this).LocInfo(*result_hint);
    return !info.IsLocked() && !info.IsReferenced() && !info.HasLaterUses();
}

Xbyak::Reg64 RegAlloc::ResultGpr() {
    if (result_hint && HostLocIsGPR(*result_hint) && !std::as_const(*this).LocInfo(*result_hint).HasLaterUses()) {
        const HostLoc loc = *std::exchange(result_hint, std::nullopt);
        ForgetConstant(loc);
        LocInfo(loc).Overwrite();
        return HostLocToReg64(loc);
    }
    return ScratchGpr();
}

Xbyak::Xmm RegAlloc::ResultXmm(std::initializer_list<Xbyak::Xmm> operands) {
    const auto take = [this](HostLoc loc) {
        LocInfo(loc).Overwrite();
        return HostLocToXmm(loc);
    };
    if (result_hint && HostLocIsXMM(*result_hint) && !std::as_const(*this).LocInfo(*result_hint).HasLaterUses()) {
        return take(*std::exchange(result_hint, std::nullopt));
    }
    if (!result_hint) {
        for (const auto& operand : operands) {
            const HostLoc loc = LocationOf(operand);
            const auto& info = std::as_const(*this).LocInfo(loc);
            if (info.IsScratch()) {
                return operand;  // a copy for this instruction
            }
            if (!IsPinned(loc) && !info.HasLaterUses()) {
                return take(loc);
            }
        }
    }
    return ScratchXmm();
}

void RegAlloc::FreeAllPinned() {
    for (const Pinned& p : pinned) {
        HostLocIsXMM(p.loc) ? FreePinned(HostLocToXmm(p.loc)) : FreePinned(HostLocToReg64(p.loc));
    }
}

Xbyak::Reg64 RegAlloc::ScratchGpr() {
    return HostLocToReg64(ScratchImpl(gpr_order));
}

Xbyak::Reg64 RegAlloc::ScratchGpr(HostLoc desired_location) {
    return HostLocToReg64(ScratchImpl({&desired_location, 1}));
}

Xbyak::Xmm RegAlloc::ScratchXmm() {
    return HostLocToXmm(ScratchImpl(xmm_order));
}

Xbyak::Xmm RegAlloc::ScratchXmm(HostLoc desired_location) {
    return HostLocToXmm(ScratchImpl({&desired_location, 1}));
}

std::optional<std::pair<Xbyak::Reg64, s32>> RegAlloc::UseNearConstant(u64 value) {
    for (size_t i = 0; i < constants.size(); i++) {
        if (!constants[i]) {
            continue;
        }
        const s64 disp = static_cast<s64>(value - *constants[i]);
        const auto loc = static_cast<HostLoc>(i);
        if (disp == static_cast<s32>(disp) && !std::as_const(*this).LocInfo(loc).IsScratch()) {
            LocInfo(loc).ReadLock();
            return std::pair{HostLocToReg64(loc), static_cast<s32>(disp)};
        }
    }
    return std::nullopt;
}

HostLoc RegAlloc::UseImpl(IR::Value use_value, std::span<const HostLoc> desired_locations) {
    if (use_value.IsImmediate()) {
        if (desired_locations.data() == gpr_order.data()) {
            const auto held = std::find(constants.begin(), constants.end(), std::optional{use_value.GetImmediateAsU64()});
            if (held != constants.end()) {
                const auto loc = static_cast<HostLoc>(held - constants.begin());
                if (!std::as_const(*this).LocInfo(loc).IsScratch()) {
                    LocInfo(loc).ReadLock();
                    return loc;
                }
            }
        }
        const HostLoc loc = LoadImmediate(use_value, ScratchImpl(desired_locations));
        if (HostLocIsGPR(loc)) {
            constants[static_cast<size_t>(loc)] = use_value.GetImmediateAsU64();
        }
        return loc;
    }

    const IR::Inst* use_inst = use_value.GetInst();
    const HostLoc current_location = *ValueLocation(use_inst);
    const size_t max_bit_width = LocInfo(current_location).GetMaxBitWidth();

    if (IsPinned(current_location)) {
        if (desired_locations.data() != OrderOf(current_location).data()) {
            return UseScratchImpl(use_value, desired_locations);
        }
        LocInfo(current_location).ReadLock();
        return current_location;
    }

    const bool can_use_current_location = std::find(desired_locations.begin(), desired_locations.end(), current_location) != desired_locations.end();
    if (can_use_current_location) {
        LocInfo(current_location).ReadLock();
        return current_location;
    }

    if (LocInfo(current_location).IsLocked()) {
        return UseScratchImpl(use_value, desired_locations);
    }

    if (MustBorrow(desired_locations)) {
        return UseScratchImpl(use_value, desired_locations);  // a copy in a register that is borrowed: the value stays where it is
    }
    const HostLoc destination_location = SelectARegister(desired_locations);
    if (max_bit_width > HostLocBitWidth(destination_location)) {
        return UseScratchImpl(use_value, desired_locations);
    } else if (CanExchange(destination_location, current_location)) {
        Exchange(destination_location, current_location);
    } else {
        MoveOutOfTheWay(destination_location);
        Move(destination_location, current_location);
    }
    LocInfo(destination_location).ReadLock();
    return destination_location;
}

HostLoc RegAlloc::UseScratchImpl(IR::Value use_value, std::span<const HostLoc> desired_locations) {
    if (use_value.IsImmediate()) {
        return LoadImmediate(use_value, ScratchImpl(desired_locations));
    }

    const IR::Inst* use_inst = use_value.GetInst();
    const size_t bit_width = GetBitWidth(use_inst->GetType());
    for (const auto& [p, info] : stored_pinned) {
        if (info.ContainsValue(use_inst)) {
            const HostLoc to = ScratchImpl(desired_locations);
            const auto from = Xbyak::util::r15 + p.offset;
            if (HostLocIsXMM(to)) {
                const Xbyak::Xmm reg = HostLocToXmm(to);
                bit_width == 128 ? code.vmovaps(reg, code.xword[from]) : bit_width == 64 ? code.vmovq(reg, code.qword[from]) : code.vmovd(reg, code.dword[from]);
                return to;
            }
            const Xbyak::Reg64 reg = HostLocToReg64(to);
            bit_width == 64 ? code.mov(reg, code.qword[from]) : code.mov(reg.cvt32(), code.dword[from]);
            return to;
        }
    }
    const HostLoc current_location = *ValueLocation(use_inst);

    if (result_hint == current_location && desired_locations.data() == OrderOf(current_location).data() && !LocInfo(current_location).IsLocked() &&
        LocInfo(current_location).IsLastUse()) {
        result_hint.reset();
        ForgetConstant(current_location);
        LocInfo(current_location).Overwrite();
        return current_location;
    }

    const bool can_use_current_location = std::find(desired_locations.begin(), desired_locations.end(), current_location) != desired_locations.end();
    if (can_use_current_location && !LocInfo(current_location).IsLocked()) {
        if (!LocInfo(current_location).IsLastUse()) {
            MoveOutOfTheWay(current_location);
        } else {
            LocInfo(current_location).SetLastUse();
        }
        ForgetConstant(current_location);
        LocInfo(current_location).WriteLock();
        return current_location;
    }

    const bool hinted = TakeResultHint(desired_locations);
    if (!hinted && MustBorrow(desired_locations)) {
        if (const auto loc = Borrow(desired_locations.data() == xmm_order.data())) {
            EmitMove(bit_width, *loc, current_location);
            LocInfo(*loc).WriteLock();
            return *loc;
        }
    }
    const HostLoc destination_location = hinted ? *std::exchange(result_hint, std::nullopt) : SelectARegister(desired_locations);
    MoveOutOfTheWay(destination_location);
    CopyToScratch(bit_width, destination_location, current_location);
    ForgetConstant(destination_location);
    LocInfo(destination_location).WriteLock();
    return destination_location;
}

std::optional<HostLoc> RegAlloc::Borrow(bool xmm) {
    for (auto p = pinned.rbegin(); p != pinned.rend(); ++p) {
        if (HostLocIsXMM(p->loc) != xmm) {
            continue;
        }
        HostLocInfo& info = LocInfo(p->loc);
        if (info.IsLocked() || info.IsReferenced() || p->loc == result_hint) {
            continue;
        }
        const HostLoc slot = FindFreeSpill();
        EmitMove(HostLocBitWidth(p->loc), slot, p->loc);
        LocInfo(slot).WriteLock();
        borrowed.push_back({p->loc, slot, std::exchange(info, {})});
        ForgetConstant(p->loc);
        return p->loc;
    }
    return std::nullopt;
}

HostLoc RegAlloc::ScratchImpl(std::span<const HostLoc> desired_locations) {
    if (!TakeResultHint(desired_locations) && MustBorrow(desired_locations)) {
        if (const auto loc = Borrow(desired_locations.data() == xmm_order.data())) {
            LocInfo(*loc).WriteLock();
            return *loc;
        }
    }
    if (TakeResultHint(desired_locations)) {
        const HostLoc location = *std::exchange(result_hint, std::nullopt);
        ForgetConstant(location);
        LocInfo(location).WriteLock();
        return location;
    }
    const HostLoc location = SelectARegister(desired_locations);
    MoveOutOfTheWay(location);
    ForgetConstant(location);
    LocInfo(location).WriteLock();
    return location;
}

void RegAlloc::HostCall(IR::Inst* result_def,
                        std::optional<Argument::copyable_reference> arg0,
                        std::optional<Argument::copyable_reference> arg1,
                        std::optional<Argument::copyable_reference> arg2,
                        std::optional<Argument::copyable_reference> arg3) {
    // x86Sim: mark the A64 block non-persistable (HostCall embeds ASLR-sensitive host pointers).
    if (host_call_flag) {
        *host_call_flag = true;
    }
    in_host_call = true;  // no free register: all but the callee-saved ones are about to be taken
    if (stored_pinned.empty()) {
        for (const Pinned& p : pinned) {
            if (std::find(ABI_ALL_CALLER_SAVE.begin(), ABI_ALL_CALLER_SAVE.end(), p.loc) != ABI_ALL_CALLER_SAVE.end()) {
                StorePinned(p);
                stored_pinned.emplace_back(p, std::exchange(LocInfo(p.loc), {}));
            }
        }
    }
    constexpr size_t args_count = 4;
    constexpr std::array<HostLoc, args_count> args_hostloc = {ABI_PARAM1, ABI_PARAM2, ABI_PARAM3, ABI_PARAM4};
    const std::array<std::optional<Argument::copyable_reference>, args_count> args = {arg0, arg1, arg2, arg3};

    static const std::vector<HostLoc> other_caller_save = [args_hostloc]() {
        std::vector<HostLoc> ret(ABI_ALL_CALLER_SAVE.begin(), ABI_ALL_CALLER_SAVE.end());

        ret.erase(std::find(ret.begin(), ret.end(), ABI_RETURN));
        for (auto hostloc : args_hostloc) {
            ret.erase(std::find(ret.begin(), ret.end(), hostloc));
        }

        return ret;
    }();

    ScratchGpr(ABI_RETURN);
    if (result_def) {
        DefineValueImpl(result_def, ABI_RETURN);
    }

    for (size_t i = 0; i < args_count; i++) {
        if (args[i] && !args[i]->get().IsVoid()) {
            UseScratch(*args[i], args_hostloc[i]);

            // LLVM puts the burden of zero-extension of 8 and 16 bit values on the caller instead of the callee
            const Xbyak::Reg64 reg = HostLocToReg64(args_hostloc[i]);
            switch (args[i]->get().GetType()) {
            case IR::Type::U8:
                code.movzx(reg.cvt32(), reg.cvt8());
                break;
            case IR::Type::U16:
                code.movzx(reg.cvt32(), reg.cvt16());
                break;
            case IR::Type::U32:
                code.mov(reg.cvt32(), reg.cvt32());
                break;
            default:
                break;  // Nothing needs to be done
            }
        }
    }

    for (size_t i = 0; i < args_count; i++) {
        if (!args[i]) {
            // TODO: Force spill
            ScratchGpr(args_hostloc[i]);
        }
    }

    for (HostLoc caller_saved : other_caller_save) {
        ScratchImpl({&caller_saved, 1});
    }
    in_host_call = false;
}

void RegAlloc::AllocStackSpace(size_t stack_space) {
    ASSERT(stack_space < static_cast<size_t>(std::numeric_limits<s32>::max()));
    ASSERT(reserved_stack_space == 0);
    reserved_stack_space = stack_space;
    code.sub(code.rsp, static_cast<u32>(stack_space));
}

void RegAlloc::ReleaseStackSpace(size_t stack_space) {
    ASSERT(stack_space < static_cast<size_t>(std::numeric_limits<s32>::max()));
    ASSERT(reserved_stack_space == stack_space);
    reserved_stack_space = 0;
    code.add(code.rsp, static_cast<u32>(stack_space));
}

static_assert(FirstGuestLoc == NonSpillHostLocCount + SpillCount);
static_assert(HostLocCount <= 192, "RegAlloc::scope_dirty holds 192 locations");

// A guest register comes back to loc, where the result of the instruction may be
void RegAlloc::MakeRoomFor(HostLoc loc) {
    if (!std::as_const(*this).LocInfo(loc).IsEmpty()) {
        LocInfo(loc).ReleaseAll();
        Move(FindFreeSpill(), loc);
    }
}

void RegAlloc::EndOfAllocScope() {
    result_hint.reset();
    for (size_t w = 0; w < scope_dirty.size(); w++) {
        for (u64 m = scope_dirty[w]; m; m &= m - 1) {
            hostloc_info[w * 64 + static_cast<size_t>(std::countr_zero(m))].ReleaseAll();
        }
        ever_dirty[w] |= std::exchange(scope_dirty[w], 0);
    }
    for (auto& b : borrowed) {
        LocInfo(b.slot).WriteLock();
        MakeRoomFor(b.loc);
        LocInfo(b.slot).ReleaseAll();
        EmitMove(HostLocBitWidth(b.loc), b.loc, b.slot);
        ForgetConstant(b.loc);
        hostloc_info[static_cast<size_t>(b.loc)] = std::move(b.info);
        hostloc_info[static_cast<size_t>(b.loc)].ReleaseAll();
    }
    borrowed.clear();
    for (auto& [p, info] : stored_pinned) {
        MakeRoomFor(p.loc);
        LoadPinned(p);
        ForgetConstant(p.loc);
        hostloc_info[static_cast<size_t>(p.loc)] = std::move(info);
        hostloc_info[static_cast<size_t>(p.loc)].ReleaseAll();
    }
    stored_pinned.clear();
}

void RegAlloc::AssertNoMoreUses() {
    for (size_t w = 0; w < ever_dirty.size(); w++) {
        for (u64 m = ever_dirty[w] | scope_dirty[w]; m; m &= m - 1) {
            ASSERT(hostloc_info[w * 64 + static_cast<size_t>(std::countr_zero(m))].IsEmpty());
        }
    }
}

void RegAlloc::EmitVerboseDebuggingOutput() {
    for (size_t i = 0; i < hostloc_info.size(); i++) {
        hostloc_info[i].EmitVerboseDebuggingOutput(code, i);
    }
}

// Of registers that all have values: the one whose value the instructions from here on need last. One that is in memory too makes room
// without a store, so it does although it is needed a little sooner.
HostLoc RegAlloc::NeededLast(std::span<const HostLoc> candidates) const {
    constexpr size_t kFar = 16;
    std::array<size_t, NonSpillHostLocCount> at;
    at.fill(kFar);
    size_t left = candidates.size();
    for (size_t i = 0; i < candidates.size(); i++) {
        if (LocInfo(candidates[i]).IsReferenced()) {
            at[i] = 0;
            left--;
        }
    }
    auto it = std::next(IR::Block::iterator{*position});
    for (size_t far = 1; far < kFar && left > 1 && it != block->end(); far++, ++it) {
        for (size_t a = 0; a < it->NumArgs(); a++) {
            const IR::Value v = it->GetArg(a);
            if (v.IsEmpty() || v.IsImmediate()) {
                continue;
            }
            const auto found = std::find_if(candidates.begin(), candidates.end(), [&](HostLoc loc) { return LocInfo(loc).ContainsValue(v.GetInst()); });
            if (found != candidates.end() && at[static_cast<size_t>(found - candidates.begin())] == kFar) {
                at[static_cast<size_t>(found - candidates.begin())] = far;
                left--;
            }
        }
    }
    size_t best = 0;
    const auto score = [&](size_t i) { return at[i] * 2 + (LocInfo(candidates[i]).home ? at[i] + 1 : 0); };
    for (size_t i = 1; i < candidates.size(); i++) {
        if (score(i) > score(best)) {
            best = i;
        }
    }
    return candidates[best];
}

HostLoc RegAlloc::SelectARegister(std::span<const HostLoc> desired_locations) const {
    // x86Sim: the candidates on the stack (a vector was allocated on every pick). The same std::partition calls on
    // the same sequence, so the same register is picked (std::partition is not stable: the order matters).
    std::array<HostLoc, NonSpillHostLocCount> buf;
    ASSERT(desired_locations.size() <= buf.size());
    const auto begin = buf.begin();
    const auto end = std::copy(desired_locations.begin(), desired_locations.end(), begin);

    // Find all locations that have not been allocated..
    const auto allocated_locs = std::partition(begin, end, [this](auto loc) {
        return !this->LocInfo(loc).IsLocked();
    });
    ASSERT_MSG(allocated_locs != begin, "All candidate registers have already been allocated");

    const auto empty_end = std::partition(begin, allocated_locs, [this](auto loc) {
        return this->LocInfo(loc).IsEmpty();
    });
    if (empty_end == begin && allocated_locs - begin > 1 && position) {
        return NeededLast({begin, allocated_locs});
    }

    // x86Sim: a constant is left alone as long as there is another one
    const auto it = std::find_if(begin, empty_end, [this](auto loc) { return !HostLocIsGPR(loc) || !constants[static_cast<size_t>(loc)]; });
    return it != empty_end ? *it : *begin;
}

std::optional<HostLoc> RegAlloc::ValueLocation(const IR::Inst* value) const {
    // x86Sim: the location it was last found in first (a value is in at most one location, so a hit is the answer);
    // the search went through up to 96 locations for every argument of every instruction (~5% of translating).
    if (const size_t hint = value->GetLocationHint(); hint < hostloc_info.size() && hostloc_info[hint].ContainsValue(value)) {
        return static_cast<HostLoc>(hint);
    }
    for (size_t i = 0; i < hostloc_info.size(); i++) {
        if (hostloc_info[i].ContainsValue(value)) {
            value->SetLocationHint(static_cast<std::uint8_t>(i));
            return static_cast<HostLoc>(i);
        }
    }

    return std::nullopt;
}

void RegAlloc::DefineValueImpl(IR::Inst* def_inst, HostLoc host_loc) {
    // x86Sim: a debug check: it searched all 96 locations for nothing on every definition (~4% of translating)
#ifndef NDEBUG
    ASSERT_MSG(!ValueLocation(def_inst), "def_inst has already been defined");
#endif
    LocInfo(host_loc).AddValue(def_inst);
    def_inst->SetLocationHint(static_cast<std::uint8_t>(host_loc));
}

void RegAlloc::DefineValueImpl(IR::Inst* def_inst, const IR::Value& use_inst) {
#ifndef NDEBUG
    ASSERT_MSG(!ValueLocation(def_inst), "def_inst has already been defined");
#endif

    if (use_inst.IsImmediate()) {
        const HostLoc location = ScratchImpl(gpr_order);
        DefineValueImpl(def_inst, location);
        LoadImmediate(use_inst, location);
        return;
    }

    const auto location = ValueLocation(use_inst.GetInst());
    ASSERT_MSG(location, "use_inst must already be defined");
    DefineValueImpl(def_inst, *location);
}

HostLoc RegAlloc::LoadImmediate(IR::Value imm, HostLoc host_loc) {
    ASSERT_MSG(imm.IsImmediate(), "imm is not an immediate");

    if (HostLocIsGPR(host_loc)) {
        const Xbyak::Reg64 reg = HostLocToReg64(host_loc);
        const u64 imm_value = imm.GetImmediateAsU64();
        if (imm_value == 0 && !preserve_flags) {
            code.xor_(reg.cvt32(), reg.cvt32());
        } else if (imm_value <= 0xFFFF'FFFF) {
            code.mov(reg.cvt32(), static_cast<u32>(imm_value));
        } else {
            code.mov(reg, imm_value);
        }
        return host_loc;
    }

    if (HostLocIsXMM(host_loc)) {
        const Xbyak::Xmm reg = HostLocToXmm(host_loc);
        const u64 imm_value = imm.GetImmediateAsU64();
        if (imm_value == 0) {
            MAYBE_AVX(xorps, reg, reg);
        } else {
            MAYBE_AVX(movaps, reg, code.Const(code.xword, imm_value));
        }
        return host_loc;
    }

    UNREACHABLE();
}

void RegAlloc::Move(HostLoc to, HostLoc from) {
    const size_t bit_width = LocInfo(from).GetMaxBitWidth();

    ASSERT(LocInfo(to).IsEmpty() && !LocInfo(from).IsLocked());
    ASSERT(bit_width <= HostLocBitWidth(to));

    if (LocInfo(from).IsEmpty()) {
        return;
    }

    EmitMove(bit_width, to, from);
    ForgetConstant(to);

    LocInfo(to) = std::exchange(LocInfo(from), {});
    if (!HostLocIsRegister(from) && HostLocIsRegister(to)) {
        SetHome(to, from, bit_width);
    }
}

void RegAlloc::CopyToScratch(size_t bit_width, HostLoc to, HostLoc from) {
    ASSERT(LocInfo(to).IsEmpty() && !LocInfo(from).IsEmpty());

    EmitMove(bit_width, to, from);
}

void RegAlloc::Exchange(HostLoc a, HostLoc b) {
    ASSERT(!LocInfo(a).IsLocked() && !LocInfo(b).IsLocked());
    ASSERT(LocInfo(a).GetMaxBitWidth() <= HostLocBitWidth(b));
    ASSERT(LocInfo(b).GetMaxBitWidth() <= HostLocBitWidth(a));

    if (LocInfo(a).IsEmpty()) {
        Move(a, b);
        return;
    }

    if (LocInfo(b).IsEmpty()) {
        Move(b, a);
        return;
    }

    EmitExchange(a, b);
    ForgetConstant(a);
    ForgetConstant(b);

    std::swap(LocInfo(a), LocInfo(b));
}

void RegAlloc::MoveOutOfTheWay(HostLoc reg) {
    ASSERT(!LocInfo(reg).IsLocked());
    if (!LocInfo(reg).IsEmpty()) {
        SpillRegister(reg);
    }
}

void RegAlloc::SpillRegister(HostLoc loc) {
    ASSERT_MSG(HostLocIsRegister(loc), "Only registers can be spilled");
    ASSERT_MSG(!LocInfo(loc).IsEmpty(), "There is no need to spill unoccupied registers");
    ASSERT_MSG(!LocInfo(loc).IsLocked(), "Registers that have been allocated must not be spilt");

    if (GoHome(loc)) {
        return;
    }

    // x86Sim Perf 5: a GPR value that has to make room goes to a free register of the block's order before a stack slot, a
    // callee-saved one first (never displaced by a HostCall, so it does not bounce). Upstream always spilled to the
    // stack: translated code used ~6 of the 14 allocatable GPRs, with a store + reload around every scratch use of a
    // value that is still needed (3% of the image's instructions address spill slots).
    if (HostLocIsGPR(loc)) {
        for (const HostLoc r : gpr_order) {
            const bool callee_saved = r == HostLoc::RBX || r == HostLoc::RBP || r == HostLoc::R12 || r == HostLoc::R13 || r == HostLoc::R14;
            if (callee_saved && r != loc && LocInfo(r).IsEmpty()) {
                Move(r, loc);
                return;
            }
        }
        for (const HostLoc r : gpr_order) {
            if (!in_host_call && r != loc && LocInfo(r).IsEmpty()) {
                Move(r, loc);
                return;
            }
        }
    }

    if (HostLocIsXMM(loc) && !in_host_call) {
        const auto free = std::find_if(xmm_order.begin(), xmm_order.end(), [&](HostLoc r) { return r != loc && LocInfo(r).IsEmpty(); });
        if (free != xmm_order.end()) {
            Move(*free, loc);
            return;
        }
    }

    const HostLoc new_loc = FindFreeSpill();
    Move(new_loc, loc);
}

HostLoc RegAlloc::FindFreeSpill() const {
    for (size_t i = static_cast<size_t>(HostLoc::FirstSpill); i < FirstGuestLoc; i++) {
        const auto loc = static_cast<HostLoc>(i);
        if (LocInfo(loc).IsEmpty() && std::none_of(hostloc_info.begin(), hostloc_info.begin() + kRegisters, [loc](const HostLocInfo& info) { return info.home == loc; })) {
            return loc;
        }
    }

    ASSERT_FALSE("All spill locations are full");
}

HostLocInfo& RegAlloc::LocInfo(HostLoc loc) {
    ASSERT(loc != HostLoc::RSP && loc != HostLoc::R15);
    const size_t i = static_cast<size_t>(loc);
    scope_dirty[i / 64] |= u64(1) << (i % 64);
    return hostloc_info[i];
}

const HostLocInfo& RegAlloc::LocInfo(HostLoc loc) const {
    ASSERT(loc != HostLoc::RSP && loc != HostLoc::R15);
    return hostloc_info[static_cast<size_t>(loc)];
}

void RegAlloc::EmitMove(size_t bit_width, HostLoc to, HostLoc from) {
    if (HostLocIsXMM(to) && HostLocIsXMM(from)) {
        MAYBE_AVX(movaps, HostLocToXmm(to), HostLocToXmm(from));
    } else if (HostLocIsGPR(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(HostLocToReg64(to), HostLocToReg64(from));
        } else {
            code.mov(HostLocToReg64(to).cvt32(), HostLocToReg64(from).cvt32());
        }
    } else if (HostLocIsXMM(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            MAYBE_AVX(movq, HostLocToXmm(to), HostLocToReg64(from));
        } else {
            MAYBE_AVX(movd, HostLocToXmm(to), HostLocToReg64(from).cvt32());
        }
    } else if (HostLocIsGPR(to) && HostLocIsXMM(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            MAYBE_AVX(movq, HostLocToReg64(to), HostLocToXmm(from));
        } else {
            MAYBE_AVX(movd, HostLocToReg64(to).cvt32(), HostLocToXmm(from));
        }
    } else if (HostLocIsXMM(to) && HostLocIsSpill(from)) {
        const Xbyak::Address spill_addr = SpillToOpArg(from);
        ASSERT(spill_addr.getBit() >= bit_width);
        switch (bit_width) {
        case 128:
            MAYBE_AVX(movaps, HostLocToXmm(to), spill_addr);
            break;
        case 64:
            MAYBE_AVX(movsd, HostLocToXmm(to), spill_addr);
            break;
        case 32:
        case 16:
        case 8:
            MAYBE_AVX(movss, HostLocToXmm(to), spill_addr);
            break;
        default:
            UNREACHABLE();
        }
    } else if (HostLocIsSpill(to) && HostLocIsXMM(from)) {
        const Xbyak::Address spill_addr = SpillToOpArg(to);
        ASSERT(spill_addr.getBit() >= bit_width);
        switch (bit_width) {
        case 128:
            MAYBE_AVX(movaps, spill_addr, HostLocToXmm(from));
            break;
        case 64:
            MAYBE_AVX(movsd, spill_addr, HostLocToXmm(from));
            break;
        case 32:
        case 16:
        case 8:
            MAYBE_AVX(movss, spill_addr, HostLocToXmm(from));
            break;
        default:
            UNREACHABLE();
        }
    } else if (HostLocIsGPR(to) && HostLocIsSpill(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(HostLocToReg64(to), SpillToOpArg(from));
        } else {
            code.mov(HostLocToReg64(to).cvt32(), SpillToOpArg(from));
        }
    } else if (HostLocIsGPR(to) && HostLocIsGuest(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(HostLocToReg64(to), GuestToOpArg(from));
        } else {
            code.mov(HostLocToReg64(to).cvt32(), GuestToOpArg(from));
        }
    } else if (HostLocIsXMM(to) && HostLocIsGuest(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            MAYBE_AVX(movq, HostLocToXmm(to), GuestToOpArg(from));
        } else {
            MAYBE_AVX(movd, HostLocToXmm(to), GuestToOpArg(from));
        }
    } else if (HostLocIsXMM(to) && HostLocIsGuestVec(from)) {
        const Xbyak::Address address = GuestVecToOpArg(from, bit_width);
        if (bit_width == 128) {
            MAYBE_AVX(movaps, HostLocToXmm(to), address);
        } else if (bit_width == 64) {
            MAYBE_AVX(movsd, HostLocToXmm(to), address);
        } else {
            MAYBE_AVX(movss, HostLocToXmm(to), address);
        }
    } else if (HostLocIsGPR(to) && HostLocIsGuestVec(from)) {
        ASSERT(bit_width != 128);
        code.mov(bit_width == 64 ? HostLocToReg64(to) : Xbyak::Reg{HostLocToReg64(to).cvt32()}, GuestVecToOpArg(from, bit_width));
    } else if (HostLocIsSpill(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(SpillToOpArg(to), HostLocToReg64(from));
        } else {
            code.mov(SpillToOpArg(to), HostLocToReg64(from).cvt32());
        }
    } else {
        ASSERT_FALSE("Invalid RegAlloc::EmitMove");
    }
}

void RegAlloc::EmitExchange(HostLoc a, HostLoc b) {
    if (HostLocIsGPR(a) && HostLocIsGPR(b)) {
        code.xchg(HostLocToReg64(a), HostLocToReg64(b));
    } else if (HostLocIsXMM(a) && HostLocIsXMM(b)) {
        ASSERT_FALSE("Check your code: Exchanging XMM registers is unnecessary");
    } else {
        ASSERT_FALSE("Invalid RegAlloc::EmitExchange");
    }
}

Xbyak::Address RegAlloc::GuestToOpArg(HostLoc loc) {
    ASSERT(HostLocIsGuest(loc));
    return code.qword[Xbyak::util::r15 + code.GetJitStateInfo().offsetof_reg + (static_cast<size_t>(loc) - FirstGuestLoc) * sizeof(u64)];
}

Xbyak::Address RegAlloc::GuestVecToOpArg(HostLoc loc, size_t bit_width) {
    ASSERT(HostLocIsGuestVec(loc));
    const auto address = Xbyak::util::r15 + JSO(vec) + (static_cast<size_t>(loc) - FirstGuestVecLoc) * 16;
    return bit_width == 128 ? code.xword[address] : bit_width == 64 ? code.qword[address] : code.dword[address];
}

Xbyak::Address RegAlloc::SpillToOpArg(HostLoc loc) {
    ASSERT(HostLocIsSpill(loc));

    size_t i = static_cast<size_t>(loc) - static_cast<size_t>(HostLoc::FirstSpill);
    ASSERT_MSG(i < SpillCount, "Spill index greater than number of available spill locations");

    using namespace Xbyak::util;
    if (code.HostCallStack()) {
        return xword[r15 + code.GetJitStateInfo().offsetof_spill + i * sizeof(StackLayout::spill[0])];
    }
    return xword[rsp + reserved_stack_space + ABI_SHADOW_SPACE + offsetof(StackLayout, spill) + i * sizeof(StackLayout::spill[0])];
}

}  // namespace Dynarmic::Backend::X64
