/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <bit>
#include <cstdint>
#include <utility>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/ir_emitter.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::Optimization {

// Calls f with each bit that is set, of which none is any more then
template<typename F>
static void TakeEach(std::uint64_t& bits, F&& f) {
    for (std::uint64_t b = std::exchange(bits, 0); b != 0; b &= b - 1) {
        f(static_cast<size_t>(std::countr_zero(b)));
    }
}

void A64GetSetElimination(IR::Block& block) {
    using Iterator = IR::Block::iterator;

    enum class TrackingType {
        W,
        X,
        S,
        D,
        Q,
        SP,
        NZCV,
        NZCVRaw,
    };
    struct RegisterInfo {
        IR::Value register_value;
        TrackingType tracking_type;
        bool set_instruction_present = false;  // see pending_set
        bool written = false;                  // register_value is all of the register: zeros above it
        Iterator last_set_instruction;
        // A write of a constant that is still pending but for the load `before`: a fault of that one is all that could show it
        Iterator constant_set{};
        const IR::Inst* before = nullptr;
        unsigned last_read = 0;  // the name of the last instruction that reads the register
    };
    unsigned last_access = 0;  // ... and of the last guest load or store
    // The registers that may have set_instruction_present or before: there are few, and every load and store looks at them
    std::uint64_t pending_set = 0, pending_before = 0;
    std::array<RegisterInfo, 31> reg_info;
    std::array<RegisterInfo, 32> vec_info;
    RegisterInfo sp_info;
    RegisterInfo nzcv_info;

    const auto info_at = [&](size_t i) -> RegisterInfo& { return i < 31 ? reg_info[i] : i == 31 ? sp_info : vec_info[i - 32]; };
    const auto index_of = [&](const RegisterInfo& info) -> size_t {
        return &info == &sp_info ? 31 : &info >= reg_info.data() && &info < reg_info.data() + reg_info.size() ? &info - reg_info.data() : 32 + (&info - vec_info.data());
    };
    const auto do_set = [&](RegisterInfo& info, IR::Value value, Iterator set_inst, TrackingType tracking_type) {
        if (info.set_instruction_present) {
            const bool x = &info >= reg_info.data() && &info < reg_info.data() + reg_info.size(), v = &info >= vec_info.data() && &info < vec_info.data() + vec_info.size();
            if (const IR::Value old = info.register_value; (x || v) && !old.IsImmediate() && old.GetInst()->GetName() > info.last_read && old.GetInst()->GetName() >= last_access) {
                old.GetInst()->SetHome(static_cast<std::uint8_t>(x ? &info - reg_info.data() : 32 + (&info - vec_info.data())));
            }
            info.last_set_instruction->Invalidate();
            block.Instructions().erase(info.last_set_instruction);
        } else if (info.before && !value.IsImmediate() && value.GetInst() == info.before) {
            info.constant_set->Invalidate();
            block.Instructions().erase(info.constant_set);
        }
        info.before = nullptr;

        info.register_value = value;
        info.tracking_type = tracking_type;
        info.set_instruction_present = true;
        info.written = true;
        info.last_set_instruction = set_inst;
        if (&info != &nzcv_info) {
            pending_set |= std::uint64_t{1} << index_of(info);
        }
    };

    // x86Sim Perf 4: a W write followed by an X read of the same register (or X then W) is answered from the value
    // too: SetW zero-extends into the X register, and a W read is the low word of the X value. Arm64 code mixes the
    // two views of a register all the time; each miss was a store of the guest register to the JIT state and a load
    // back (a quarter of the image's instructions address the state).
    IR::IREmitter ir{block};
    const auto do_get = [&ir](RegisterInfo& info, Iterator get_inst, TrackingType tracking_type) {
        const auto do_nothing = [&] {
            info = {};
            info.last_read = get_inst->GetName();
            info.register_value = IR::Value(&*get_inst);
            info.tracking_type = tracking_type;
        };

        if (info.register_value.IsEmpty()) {
            do_nothing();
            return;
        }

        if (info.tracking_type == tracking_type) {
            get_inst->ReplaceUsesWith(info.register_value);
            return;
        }

        // Only a W *write* says the upper half is zero; a value known from a W read says nothing about it.
        if (info.tracking_type == TrackingType::W && tracking_type == TrackingType::X && info.written) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.ZeroExtendWordToLong(IR::U32{info.register_value}));
            return;
        }
        if (info.tracking_type == TrackingType::X && tracking_type == TrackingType::W) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.LeastSignificantWord(IR::U64{info.register_value}));
            return;
        }
        // The same for vectors, whose values may have something above a D written; what is written as a scalar has zeros there already
        const bool wide = tracking_type == TrackingType::Q || tracking_type == TrackingType::D;
        const bool extended = !info.register_value.IsImmediate() && info.register_value.GetInst()->GetOpcode() == IR::Opcode::ZeroExtendLongToQuad;
        if (extended && wide && (info.written || info.tracking_type == TrackingType::Q)) {
            get_inst->ReplaceUsesWith(info.register_value);
            return;
        }
        if ((info.tracking_type == TrackingType::Q && tracking_type == TrackingType::D) || (info.written && info.tracking_type == TrackingType::D && tracking_type == TrackingType::Q)) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.VectorZeroUpper(IR::U128{info.register_value}));
            return;
        }

        do_nothing();
    };

    for (auto inst = block.begin(); inst != block.end(); ++inst) {
        // x86Sim: a guest load or store may fault, and the guest's signal handler then gets the guest state from the
        // JIT state (a crash reporter's report; .NET NativeAOT unwinds from it to throw a NullReferenceException): every
        // write before the access stays, as before a side exit. A dropped one left e.g. sp of the caller with fp of the
        // new frame (a prologue's sub sp, later replaced by the epilogue's add), and the managed unwinder lost the frame.
        if (inst->IsMemoryReadOrWrite()) {
            last_access = inst->GetName();
            TakeEach(pending_before, [&](size_t i) { reg_info[i].before = nullptr; });
            const bool load = inst->GetOpcode() == IR::Opcode::A64ReadMemory64 || inst->GetOpcode() == IR::Opcode::A64ReadMemory32;
            TakeEach(pending_set, [&](size_t i) {
                RegisterInfo& r = info_at(i);
                if (i < 31 && load && r.set_instruction_present && r.last_set_instruction->GetArg(1).IsImmediate()) {
                    r.constant_set = r.last_set_instruction;
                    r.before = &*inst;
                    pending_before |= std::uint64_t{1} << i;
                }
                r.set_instruction_present = false;
            });
            nzcv_info.set_instruction_present = false;
        }
        switch (inst->GetOpcode()) {
        case IR::Opcode::A64GetW: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_get(reg_info.at(index), inst, TrackingType::W);
            break;
        }
        case IR::Opcode::A64GetX: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_get(reg_info.at(index), inst, TrackingType::X);
            break;
        }
        case IR::Opcode::A64GetS: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::S);
            break;
        }
        case IR::Opcode::A64GetD: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::D);
            break;
        }
        case IR::Opcode::A64GetQ: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::Q);
            break;
        }
        case IR::Opcode::A64GetSP: {
            do_get(sp_info, inst, TrackingType::SP);
            break;
        }
        case IR::Opcode::A64GetNZCVRaw: {
            do_get(nzcv_info, inst, TrackingType::NZCVRaw);
            break;
        }
        case IR::Opcode::A64SetW: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_set(reg_info.at(index), inst->GetArg(1), inst, TrackingType::W);
            break;
        }
        case IR::Opcode::A64SetX: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_set(reg_info.at(index), inst->GetArg(1), inst, TrackingType::X);
            break;
        }
        case IR::Opcode::A64SetS: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::S);
            break;
        }
        case IR::Opcode::A64SetD: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::D);
            break;
        }
        case IR::Opcode::A64SetQ: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::Q);
            break;
        }
        case IR::Opcode::A64SetSP: {
            do_set(sp_info, inst->GetArg(0), inst, TrackingType::SP);
            break;
        }
        case IR::Opcode::A64SetNZCV: {
            do_set(nzcv_info, inst->GetArg(0), inst, TrackingType::NZCV);
            break;
        }
        case IR::Opcode::A64SetNZCVRaw: {
            do_set(nzcv_info, inst->GetArg(0), inst, TrackingType::NZCVRaw);
            break;
        }
        case IR::Opcode::A64SideExitIf:
        case IR::Opcode::A64SideExitIfBit: {
            // x86Sim: a side exit leaves for another block, which reads the guest state from the JIT state: every
            // write before it stays (a later write to the same register no longer replaces it). The values are still
            // known to the instructions after it (the exit not taken).
            TakeEach(pending_before, [&](size_t i) { reg_info[i].before = nullptr; });
            TakeEach(pending_set, [&](size_t i) { info_at(i).set_instruction_present = false; });
            nzcv_info.set_instruction_present = false;
            last_access = inst->GetName();
            break;
        }
        default: {
            if (inst->ReadsFromCPSR() || inst->WritesToCPSR()) {
                nzcv_info = {};
            }
            if (inst->ReadsFromCoreRegister() || inst->WritesToCoreRegister()) {
                last_access = inst->GetName();
                reg_info = {};
                vec_info = {};
                sp_info = {};
            }
            break;
        }
        }
    }
}

}  // namespace Dynarmic::Optimization
