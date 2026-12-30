/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <optional>

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

static bool SharedDecodeAndOperation(TranslatorVisitor& v, bool wback, IR::MemOp memop, bool Q, std::optional<Reg> Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const size_t datasize = Q ? 128 : 64;
    const size_t esize = 8 << size.ZeroExtend<size_t>();
    const size_t elements = datasize / esize;
    const size_t ebytes = esize / 8;

    size_t rpt, selem;
    switch (opcode.ZeroExtend()) {
    case 0b0000:
        rpt = 1;
        selem = 4;
        break;
    case 0b0010:
        rpt = 4;
        selem = 1;
        break;
    case 0b0100:
        rpt = 1;
        selem = 3;
        break;
    case 0b0110:
        rpt = 3;
        selem = 1;
        break;
    case 0b0111:
        rpt = 1;
        selem = 1;
        break;
    case 0b1000:
        rpt = 1;
        selem = 2;
        break;
    case 0b1010:
        rpt = 2;
        selem = 1;
        break;
    default:
        return v.UnallocatedEncoding();
    }
    ASSERT(rpt == 1 || selem == 1);

    if ((size == 0b11 && !Q) && selem != 1) {
        return v.ReservedValue();
    }

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = v.SP(64);
    } else {
        address = v.X(64, Rn);
    }

    IR::U64 offs = v.ir.Imm64(0);
    if (selem == 1) {
        for (size_t r = 0; r < rpt; r++) {
            const Vec tt = static_cast<Vec>((VecNumber(Vt) + r) % 32);
            if (memop == IR::MemOp::LOAD) {
                const IR::UAnyU128 vec = v.Mem(v.ir.Add(address, offs), ebytes * elements, IR::AccType::VEC);
                v.V_scalar(datasize, tt, vec);
            } else {
                const IR::UAnyU128 vec = v.V_scalar(datasize, tt);
                v.Mem(v.ir.Add(address, offs), ebytes * elements, IR::AccType::VEC, vec);
            }
            offs = v.ir.Add(offs, v.ir.Imm64(ebytes * elements));
        }
    } else if (selem != 3) {
        // x86Sim: whole vectors, and their elements dealt out or brought together: of two registers' worth at a time, and of
        // four in two rounds, in which the elements 0 and 2 (1 and 3) of each structure go together first
        const auto reg = [&](size_t s) { return static_cast<Vec>((VecNumber(Vt) + s) % 32); };
        const size_t memory = selem * datasize / 128;
        const auto even = [&](const IR::U128& a, const IR::U128& b) { return v.ir.VectorDeinterleaveEven(esize, a, b); };
        const auto odd = [&](const IR::U128& a, const IR::U128& b) { return v.ir.VectorDeinterleaveOdd(esize, a, b); };
        std::array<IR::U128, 4> x;
        if (memop == IR::MemOp::LOAD) {
            for (size_t i = 0; i < memory; i++) {
                x[i] = v.Mem(v.ir.Add(address, v.ir.Imm64(16 * i)), 16, IR::AccType::VEC);
            }
            if (!Q) {  // (each register's elements are in the lower half of what is dealt out of one vector and itself)
                if (selem == 2) {
                    x = {even(x[0], x[0]), odd(x[0], x[0])};
                } else {
                    const IR::U128 p = even(x[0], x[1]), q = odd(x[0], x[1]);
                    x = {even(p, p), even(q, q), odd(p, p), odd(q, q)};
                }
            } else if (selem == 2) {
                x = {even(x[0], x[1]), odd(x[0], x[1])};
            } else {
                const IR::U128 p0 = even(x[0], x[1]), p1 = even(x[2], x[3]), q0 = odd(x[0], x[1]), q1 = odd(x[2], x[3]);
                x = {even(p0, p1), even(q0, q1), odd(p0, p1), odd(q0, q1)};
            }
            for (size_t s = 0; s < selem; s++) {
                v.V(datasize, reg(s), x[s]);
            }
        } else {
            const auto lower = [&](const IR::U128& a, const IR::U128& b) { return v.ir.VectorInterleaveLower(esize, a, b); };
            const auto upper = [&](const IR::U128& a, const IR::U128& b) { return v.ir.VectorInterleaveUpper(esize, a, b); };
            for (size_t s = 0; s < selem; s++) {
                x[s] = v.V(datasize, reg(s));
            }
            if (selem == 2) {
                x = {lower(x[0], x[1]), Q ? upper(x[0], x[1]) : x[1]};
            } else {
                const IR::U128 p0 = lower(x[0], x[2]), q0 = lower(x[1], x[3]);
                if (Q) {
                    const IR::U128 p1 = upper(x[0], x[2]), q1 = upper(x[1], x[3]);
                    x = {lower(p0, q0), upper(p0, q0), lower(p1, q1), upper(p1, q1)};
                } else {
                    x = {lower(p0, q0), upper(p0, q0)};
                }
            }
            for (size_t i = 0; i < memory; i++) {
                v.Mem(v.ir.Add(address, v.ir.Imm64(16 * i)), 16, IR::AccType::VEC, x[i]);
            }
        }
        offs = v.ir.Imm64(16 * memory);
    } else {
        for (size_t e = 0; e < elements; e++) {
            for (size_t s = 0; s < selem; s++) {
                const Vec tt = static_cast<Vec>((VecNumber(Vt) + s) % 32);
                if (memop == IR::MemOp::LOAD) {
                    const IR::UAny elem = v.Mem(v.ir.Add(address, offs), ebytes, IR::AccType::VEC);
                    const IR::U128 vec = v.ir.VectorSetElement(esize, v.V(datasize, tt), e, elem);
                    v.V(datasize, tt, vec);
                } else {
                    const IR::UAny elem = v.ir.VectorGetElement(esize, v.V(datasize, tt), e);
                    v.Mem(v.ir.Add(address, offs), ebytes, IR::AccType::VEC, elem);
                }
                offs = v.ir.Add(offs, v.ir.Imm64(ebytes));
            }
        }
    }

    if (wback) {
        if (*Rm != Reg::SP) {
            offs = v.X(64, *Rm);
        }

        if (Rn == Reg::SP) {
            v.SP(64, v.ir.Add(address, offs));
        } else {
            v.X(64, Rn, v.ir.Add(address, offs));
        }
    }

    return true;
}

bool TranslatorVisitor::STx_mult_1(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = false;
    const auto memop = IR::MemOp::STORE;
    return SharedDecodeAndOperation(*this, wback, memop, Q, {}, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::STx_mult_2(bool Q, Reg Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = true;
    const auto memop = IR::MemOp::STORE;
    return SharedDecodeAndOperation(*this, wback, memop, Q, Rm, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::LDx_mult_1(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = false;
    const auto memop = IR::MemOp::LOAD;
    return SharedDecodeAndOperation(*this, wback, memop, Q, {}, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::LDx_mult_2(bool Q, Reg Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = true;
    const auto memop = IR::MemOp::LOAD;
    return SharedDecodeAndOperation(*this, wback, memop, Q, Rm, opcode, size, Rn, Vt);
}

}  // namespace Dynarmic::A64
