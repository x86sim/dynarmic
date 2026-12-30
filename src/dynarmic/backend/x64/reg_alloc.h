/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>
#include <xbyak/xbyak.h>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/hostloc.h"
#include "dynarmic/backend/x64/oparg.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::IR {
enum class AccType;
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::X64 {

class RegAlloc;

struct HostLocInfo {
public:
    bool IsLocked() const;
    bool IsScratch() const { return is_scratch; }
    bool IsEmpty() const;
    bool IsLastUse() const;
    bool HasLaterUses() const;
    bool IsReferenced() const { return current_references != 0; }
    void Overwrite();

    void SetLastUse();

    void ReadLock();
    void WriteLock();
    void AddArgReference();
    void ReleaseOne();
    void ReleaseAll();

    bool ContainsValue(const IR::Inst* inst) const;
    size_t GetMaxBitWidth() const;

    void AddValue(IR::Inst* inst);

    void EmitVerboseDebuggingOutput(BlockOfCode& code, size_t host_loc_index) const;

    /// Where in memory this value is as well: the place of a guest register in the JitState (RegAlloc::SetHome) or a spill slot. And how
    /// many bits of it: what was loaded as a W register is zero-extended here, but not there
    std::optional<HostLoc> home;
    std::uint8_t home_bits = 0;

private:
    // Value state
    std::uint8_t max_bit_width = 0;
    std::vector<IR::Inst*> values;

    // Current instruction state
    bool is_scratch = false;
    bool is_set_last_use = false;
    std::uint32_t is_being_used_count = 0;

    // Block state
    std::uint32_t current_references = 0;
    std::uint32_t accumulated_uses = 0;
    std::uint32_t total_uses = 0;
};

struct Argument {
public:
    using copyable_reference = std::reference_wrapper<Argument>;

    IR::Type GetType() const;
    bool IsImmediate() const;
    bool IsVoid() const;

    bool FitsInImmediateU32() const;
    bool FitsInImmediateS32() const;

    bool GetImmediateU1() const;
    u8 GetImmediateU8() const;
    u16 GetImmediateU16() const;
    u32 GetImmediateU32() const;
    u64 GetImmediateS32() const;
    u64 GetImmediateU64() const;
    IR::Cond GetImmediateCond() const;
    IR::AccType GetImmediateAccType() const;

    /// Is this value currently in a GPR?
    bool IsInGpr() const;
    /// Is this value currently in a XMM?
    bool IsInXmm() const;
    /// Is this value currently in memory?
    bool IsInMemory() const;

private:
    friend class RegAlloc;
    explicit Argument(RegAlloc& reg_alloc)
            : reg_alloc(reg_alloc) {}

    bool allocated = false;
    RegAlloc& reg_alloc;
    IR::Value value;
};

class RegAlloc final {
public:
    using ArgumentInfo = std::array<Argument, IR::max_arg_count>;

    /// x86Sim: a host register that holds a guest register (in a loop an XMM register too: LoopMap), and that one's offset from r15
    struct Pinned {
        HostLoc loc;
        s32 offset;
    };
    /// locations: for this one to work with. They keep their memory from one block to the next
    explicit RegAlloc(BlockOfCode& code, std::span<const HostLoc> gpr_order, std::span<const HostLoc> xmm_order, std::span<const Pinned> pinned, std::vector<HostLocInfo>& locations);

    /// without: an argument that is not defined, as the instruction computes it itself (EmitContext::computed_at_use)
    ArgumentInfo GetArgumentInfo(IR::Inst* inst, std::optional<size_t> without = {}, std::optional<size_t> also_without = {});
    void RegisterPseudoOperation(IR::Inst* inst);
    bool IsValueLive(IR::Inst* inst) const;

    Xbyak::Reg64 UseGpr(Argument& arg);
    Xbyak::Xmm UseXmm(Argument& arg);
    OpArg UseOpArg(Argument& arg);
    void Use(Argument& arg, HostLoc host_loc);

    Xbyak::Reg64 UseScratchGpr(Argument& arg);
    Xbyak::Xmm UseScratchXmm(Argument& arg);
    void UseScratch(Argument& arg, HostLoc host_loc);

    void DefineValue(IR::Inst* inst, const Xbyak::Reg& reg);
    void DefineValue(IR::Inst* inst, Argument& arg);

    void Release(const Xbyak::Reg& reg);

    /// x86Sim: a host register that holds a guest register all the time (not in gpr_order). A read of the guest register
    /// is DefineValue(inst, reg): UseGpr hands out the register itself, everything else copies. Before the guest register
    /// is written, FreePinned moves what is still needed of its old value (beyond the arguments of `args`' instruction).
    void FreePinned(const Xbyak::Reg& reg);
    void FreeAllPinned();
    /// x86Sim: a read of a guest register that is not pinned (X0 to X30): the value stays in the JitState, an operand in memory
    /// for whoever can take one, and is loaded when something needs it in a register. Before the guest register is written,
    /// FreeStored loads it for those that still need the old value. false: load it, another read's value is there.
    bool DefineStored(IR::Inst* inst, size_t guest);
    void FreeStored(size_t guest);
    void FreeAllStored();
    /// The value is only there, and the current instruction is the last to use it
    bool IsStored(const Argument& arg) const;
    bool IsStoredIn(const Argument& arg, size_t guest) const;
    bool IsStoredIn(const IR::Inst* value, size_t guest) const { return ValueLocation(value) == HostLocGuest(guest); }
    /// reg's value was just stored to the guest register's place: when it has to make room it goes there, without a store
    void SetHome(const Xbyak::Reg64& reg, size_t guest) { SetHome(static_cast<HostLoc>(reg.getIdx()), HostLocGuest(guest), 64); }
    void SetHome(const Xbyak::Xmm& reg, A64::Vec vec, size_t bits) { SetHome(HostLocXmmIdx(reg.getIdx()), HostLocGuestVec(static_cast<size_t>(vec)), bits); }
    void ForgetHome(size_t guest) { ForgetHome(HostLocGuest(guest)); }
    void ForgetHomes();
    /// Before a vector register's place in the JitState is written, as FreeStored
    void FreeStored(A64::Vec vec);
    /// The instruction that registers are asked for from now on: what is needed soon after it stays in a register
    void SetPosition(IR::Block& in, IR::Inst& at) {
        block = &in;
        position = &at;
    }
    /// For a value that nothing reads
    void DefineUnread(IR::Inst* inst);
    bool IsIn(const Argument& arg, const Xbyak::Reg& reg) const;
    /// The XMM register that has the argument and nothing wider than so many bits
    std::optional<Xbyak::Xmm> XmmWithin(const Argument& arg, size_t bits) const;
    /// Of the values in the register: the bits of the widest one
    size_t WidthIn(const Xbyak::Reg& reg) const;
    /// x86Sim: of two operands that may change places, puts the one first that a UseScratchGpr takes over without a copy
    void OrderForScratch(ArgumentInfo& args) const;
    /// The next instruction writes this one's result to the guest register in this host register: a scratch register or
    /// copy asked for is that one where nothing still needs its old value. Cleared by EndOfAllocScope.
    std::optional<HostLoc> result_hint;
    /// x86Sim: a register that holds a constant within 32 bits of value, locked for reading, and the displacement from it to
    /// value. What was loaded for an instruction that only reads it, or written to a pinned guest register, stays known until
    /// the register is written again: an adrp's page for the loads from it.
    std::optional<std::pair<Xbyak::Reg64, s32>> UseNearConstant(u64 value);
    void SetConstant(const Xbyak::Reg64& reg, u64 value) { constants[static_cast<size_t>(reg.getIdx())] = value; }
    /// ScratchGpr for the result of a single host instruction, which reads its operands before it writes: the hinted
    /// register even if it is one of them.
    Xbyak::Reg64 ResultGpr();
    /// For an instruction that reads its operands before it writes its result: the hinted register or that of an operand, if nothing
    /// reads what is there any more
    Xbyak::Xmm ResultXmm(std::initializer_list<Xbyak::Xmm> operands);

    Xbyak::Reg64 ScratchGpr();
    Xbyak::Reg64 ScratchGpr(HostLoc desired_location);
    Xbyak::Xmm ScratchXmm();
    Xbyak::Xmm ScratchXmm(HostLoc desired_location);

    void HostCall(IR::Inst* result_def = nullptr,
                  std::optional<Argument::copyable_reference> arg0 = {},
                  std::optional<Argument::copyable_reference> arg1 = {},
                  std::optional<Argument::copyable_reference> arg2 = {},
                  std::optional<Argument::copyable_reference> arg3 = {});

    // TODO: Values in host flags

    void AllocStackSpace(size_t stack_space);
    void ReleaseStackSpace(size_t stack_space);

    void EndOfAllocScope();

    void AssertNoMoreUses();

    void EmitVerboseDebuggingOutput();

    /// x86Sim: the host flags hold something live (EmitX64::host_flags_hold_nzcv): immediates are loaded with mov,
    /// not xor (only flag-transparent instructions are emitted while this is set).
    bool preserve_flags = false;

    /// x86Sim: when set, HostCall marks *host_call_flag so A64 persistable-cache can exclude the block.
    void SetHostCallFlag(bool* flag) { host_call_flag = flag; }

private:
    friend struct Argument;

    std::span<const HostLoc> gpr_order;
    std::span<const HostLoc> xmm_order;
    std::span<const Pinned> pinned;
    // x86Sim: HostCall: the pinned registers that C++ does not keep, in the JitState until the end of the instruction, and what
    // values they held: these stay theirs
    std::vector<std::pair<Pinned, HostLocInfo>> stored_pinned;
    bool IsPinned(HostLoc loc) const;
    bool TakeResultHint(std::span<const HostLoc> desired_locations);
    bool in_host_call = false;
    bool* host_call_flag = nullptr;

    IR::Block* block = nullptr;
    IR::Inst* position = nullptr;
    HostLoc NeededLast(std::span<const HostLoc> candidates) const;
    HostLoc SelectARegister(std::span<const HostLoc> desired_locations) const;
    std::optional<HostLoc> ValueLocation(const IR::Inst* value) const;

    // x86Sim: spans, not vectors: a request for one register (ScratchGpr(RCX), HostCall's arguments) built a vector
    HostLoc UseImpl(IR::Value use_value, std::span<const HostLoc> desired_locations);
    HostLoc UseScratchImpl(IR::Value use_value, std::span<const HostLoc> desired_locations);
    HostLoc ScratchImpl(std::span<const HostLoc> desired_locations);
    void DefineValueImpl(IR::Inst* def_inst, HostLoc host_loc);
    void DefineValueImpl(IR::Inst* def_inst, const IR::Value& use_inst);

    HostLoc LoadImmediate(IR::Value imm, HostLoc host_loc);
    std::array<std::optional<u64>, 16> constants;
    void ForgetConstant(HostLoc loc) {
        if (HostLocIsGPR(loc)) {
            constants[static_cast<size_t>(loc)].reset();
        }
    }
    void Move(HostLoc to, HostLoc from);
    void CopyToScratch(size_t bit_width, HostLoc to, HostLoc from);
    void Exchange(HostLoc a, HostLoc b);
    void MoveOutOfTheWay(HostLoc reg);

    void SetHome(HostLoc loc, HostLoc home, size_t bits);
    void ForgetHome(HostLoc home);
    void FreeStored(HostLoc loc, std::span<const HostLoc> order);
    void SpillRegister(HostLoc loc);
    HostLoc FindFreeSpill() const;
    bool GoHome(HostLoc loc);
    // x86Sim: an instruction that needs more registers than are left borrows one of a guest register, whose value waits in a spill slot
    // until the end of the instruction
    struct Borrowed {
        HostLoc loc, slot;
        HostLocInfo info;
    };
    std::vector<Borrowed> borrowed;
    std::optional<HostLoc> Borrow(bool xmm);
    std::span<const HostLoc> OrderOf(HostLoc loc) const { return HostLocIsXMM(loc) ? xmm_order : gpr_order; }
    bool AllLocked(std::span<const HostLoc> order) const { return std::all_of(order.begin(), order.end(), [this](HostLoc loc) { return LocInfo(loc).IsLocked(); }); }
    bool MustBorrow(std::span<const HostLoc> desired) const { return !in_host_call && (desired.data() == gpr_order.data() || desired.data() == xmm_order.data()) && AllLocked(desired); }
    void MakeRoomFor(HostLoc loc);
    void StorePinned(const Pinned& p);
    void LoadPinned(const Pinned& p);

    std::vector<HostLocInfo>& hostloc_info;
    // x86Sim: the locations LocInfo() handed out for writing since the last EndOfAllocScope(), which releases only
    // those (ReleaseAll() of an untouched one changes nothing): it walked all 96 (16 GPRs, 16 XMMs, 64 spill slots)
    // after every IR instruction, ~5% of translating.
    std::array<u64, 3> scope_dirty{};
    std::array<u64, 3> ever_dirty{};  // ... since the start of the block
    HostLocInfo& LocInfo(HostLoc loc);
    const HostLocInfo& LocInfo(HostLoc loc) const;

    BlockOfCode& code;
    size_t reserved_stack_space = 0;
    void EmitMove(size_t bit_width, HostLoc to, HostLoc from);
    void EmitExchange(HostLoc a, HostLoc b);

    Xbyak::Address SpillToOpArg(HostLoc loc);
    Xbyak::Address GuestToOpArg(HostLoc loc);
    Xbyak::Address GuestVecToOpArg(HostLoc loc, size_t bit_width);
};

}  // namespace Dynarmic::Backend::X64
