/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// x86Sim: with FEAT_LSE2, which Apple's chips have, an LDP / STP of two general-purpose registers is one access: 16 bytes at
// an aligned address, 8 bytes anywhere within 16 aligned ones. (LDPSW and pairs of vector registers are two.) Runtimes read
// such pairs without a lock. Objective-C's method cache has its key, the selector, in the high half, Swift's caches of
// protocol conformances have it, the type, in the low half, so no order of two accesses is right for both: a reader of
// the wrong one takes the new key with the old value.
// Pairs with SP or the frame pointer as the base stay two accesses. They are 19 of 20, in the thread's own frame, and their
// halves are often stored one by one just before, where a load of 16 bytes has to wait for both stores. (Not right for a
// local variable of 16 bytes that other threads change while its own function reads it with LDP.)
static bool IsOwnStack(Reg Rn) {
    return Rn == Reg::SP || Rn == Reg::R29;
}

bool TranslatorVisitor::STP_LDP_gen(Imm<2> opc, bool not_postindex, bool wback, Imm<1> L, Imm<7> imm7, Reg Rt2, Reg Rn, Reg Rt) {
    if ((L == 0 && opc.Bit<0>() == 1) || opc == 0b11) {
        return UnallocatedEncoding();
    }

    const auto memop = L == 1 ? IR::MemOp::LOAD : IR::MemOp::STORE;
    if (memop == IR::MemOp::LOAD && wback && (Rt == Rn || Rt2 == Rn) && Rn != Reg::R31) {
        return UnpredictableInstruction();
    }
    if (memop == IR::MemOp::STORE && wback && (Rt == Rn || Rt2 == Rn) && Rn != Reg::R31) {
        return UnpredictableInstruction();
    }
    if (memop == IR::MemOp::LOAD && Rt == Rt2) {
        return UnpredictableInstruction();
    }

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = SP(64);
    } else {
        address = X(64, Rn);
    }

    const bool postindex = !not_postindex;
    const bool signed_ = opc.Bit<0>() != 0;
    const size_t scale = 2 + opc.Bit<1>();
    const size_t datasize = 8 << scale;
    const u64 offset = imm7.SignExtend<u64>() << scale;

    if (!postindex) {
        address = ir.Add(address, ir.Imm64(offset));
    }

    const size_t dbytes = datasize / 8;
    const bool one_access = !options.split_pairs && !signed_ && !IsOwnStack(Rn);
    switch (memop) {
    case IR::MemOp::STORE: {
        if (one_access) {
            const bool zero = Rt == Reg::ZR && Rt2 == Reg::ZR;
            if (datasize == 64) {
                Mem(address, 16, IR::AccType::NORMAL, zero ? ir.ZeroVector() : ir.Pack2x64To1x128(X(64, Rt), X(64, Rt2)));
            } else {
                Mem(address, 8, IR::AccType::NORMAL, zero ? ir.Imm64(0) : ir.Pack2x32To1x64(X(32, Rt), X(32, Rt2)));
            }
            break;
        }
        const IR::U32U64 data1 = X(datasize, Rt);
        const IR::U32U64 data2 = X(datasize, Rt2);
        Mem(address, dbytes, IR::AccType::NORMAL, data1);
        Mem(ir.Add(address, ir.Imm64(dbytes)), dbytes, IR::AccType::NORMAL, data2);
        break;
    }
    case IR::MemOp::LOAD: {
        if (one_access) {
            if (datasize == 64) {
                const IR::U128 pair = Mem(address, 16, IR::AccType::NORMAL);
                X(64, Rt, ir.VectorGetElement(64, pair, 0));
                X(64, Rt2, ir.VectorGetElement(64, pair, 1));
            } else {
                const IR::U64 pair = Mem(address, 8, IR::AccType::NORMAL);
                X(32, Rt, ir.LeastSignificantWord(pair));
                X(32, Rt2, ir.MostSignificantWord(pair).result);
            }
            break;
        }
        // x86Sim: high half first. STP stores low then high, so with x86's order of memory accesses a new high half never
        // comes with an old low one (split_pairs: at least Objective-C's method cache is right)
        // It is in its register before the other access, which may fault, unless the instruction needs that register to start again.
        const auto set = [&](Reg reg, const IR::U32U64& data) { signed_ ? X(64, reg, SignExtend(data, 64)) : X(datasize, reg, data); };
        const IR::U32U64 data2 = Mem(ir.Add(address, ir.Imm64(dbytes)), dbytes, IR::AccType::NORMAL);
        if (Rt2 != Rn) {
            set(Rt2, data2);
        }
        const IR::U32U64 data1 = Mem(address, dbytes, IR::AccType::NORMAL);
        set(Rt, data1);
        if (Rt2 == Rn) {
            set(Rt2, data2);
        }
        break;
    }
    case IR::MemOp::PREFETCH:
        UNREACHABLE();
    }

    if (wback) {
        if (postindex) {
            address = ir.Add(address, ir.Imm64(offset));
        }

        if (Rn == Reg::SP) {
            SP(64, address);
        } else {
            X(64, Rn, address);
        }
    }

    return true;
}

bool TranslatorVisitor::STP_LDP_fpsimd(Imm<2> opc, bool not_postindex, bool wback, Imm<1> L, Imm<7> imm7, Vec Vt2, Reg Rn, Vec Vt) {
    if (opc == 0b11) {
        return UnallocatedEncoding();
    }

    const auto memop = L == 1 ? IR::MemOp::LOAD : IR::MemOp::STORE;
    if (memop == IR::MemOp::LOAD && Vt == Vt2) {
        return UnpredictableInstruction();
    }

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = SP(64);
    } else {
        address = X(64, Rn);
    }

    const bool postindex = !not_postindex;
    const size_t scale = 2 + opc.ZeroExtend<size_t>();
    const size_t datasize = 8 << scale;
    const u64 offset = imm7.SignExtend<u64>() << scale;
    const size_t dbytes = datasize / 8;

    if (!postindex) {
        address = ir.Add(address, ir.Imm64(offset));
    }

    switch (memop) {
    case IR::MemOp::STORE: {
        IR::UAnyU128 data1 = V(datasize, Vt);
        IR::UAnyU128 data2 = V(datasize, Vt2);
        if (datasize != 128) {
            data1 = ir.VectorGetElement(datasize, data1, 0);
            data2 = ir.VectorGetElement(datasize, data2, 0);
        }
        Mem(address, dbytes, IR::AccType::VEC, data1);
        Mem(ir.Add(address, ir.Imm64(dbytes)), dbytes, IR::AccType::VEC, data2);
        break;
    }
    case IR::MemOp::LOAD: {
        IR::UAnyU128 data1 = Mem(address, dbytes, IR::AccType::VEC);
        IR::UAnyU128 data2 = Mem(ir.Add(address, ir.Imm64(dbytes)), dbytes, IR::AccType::VEC);
        if (datasize != 128) {
            data1 = ir.ZeroExtendToQuad(data1);
            data2 = ir.ZeroExtendToQuad(data2);
        }
        V(datasize, Vt, data1);
        V(datasize, Vt2, data2);
        break;
    }
    case IR::MemOp::PREFETCH:
        UNREACHABLE();
    }

    if (wback) {
        if (postindex) {
            address = ir.Add(address, ir.Imm64(offset));
        }

        if (Rn == Reg::SP) {
            SP(64, address);
        } else {
            X(64, Rn, address);
        }
    }

    return true;
}

}  // namespace Dynarmic::A64
