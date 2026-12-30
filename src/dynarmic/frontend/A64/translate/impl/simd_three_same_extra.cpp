/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/complex.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {

bool DotProduct(TranslatorVisitor& v, bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, bool is_signed) {
    if (size != 0b10) {
        return v.ReservedValue();
    }

    const size_t datasize = Q ? 128 : 64;
    const IR::U128 result = v.ir.VectorDotProduct(is_signed, v.V(datasize, Vd), v.V(datasize, Vn), v.V(datasize, Vm));

    v.V(datasize, Vd, result);
    return true;
}

}  // Anonymous namespace

bool TranslatorVisitor::SDOT_vec(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return DotProduct(*this, Q, size, Vm, Vn, Vd, true);
}

bool TranslatorVisitor::UDOT_vec(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return DotProduct(*this, Q, size, Vm, Vn, Vd, false);
}

bool TranslatorVisitor::FCMLA_vec(bool Q, Imm<2> size, Vec Vm, Imm<2> rot, Vec Vn, Vec Vd) {
    if (size == 0) {
        return ReservedValue();
    }

    if (!Q && size == 0b11) {
        return ReservedValue();
    }

    const size_t esize = 8U << size.ZeroExtend();

    // TODO: Currently we don't support half-precision floating point
    if (esize == 16) {
        return InterpretThisInstruction();
    }

    const size_t datasize = Q ? 128 : 64;
    V(datasize, Vd, ComplexMultiplyAdd(*this, esize, V(datasize, Vd), V(datasize, Vn), V(datasize, Vm), rot));
    return true;
}

bool TranslatorVisitor::FCADD_vec(bool Q, Imm<2> size, Vec Vm, Imm<1> rot, Vec Vn, Vec Vd) {
    if (size == 0) {
        return ReservedValue();
    }

    if (!Q && size == 0b11) {
        return ReservedValue();
    }

    const size_t esize = 8U << size.ZeroExtend();

    // TODO: Currently we don't support half-precision floating point
    if (esize == 16) {
        return InterpretThisInstruction();
    }

    const size_t datasize = Q ? 128 : 64;
    const IR::U128 rotated = ir.VectorEor(SwapParts(*this, esize, V(datasize, Vm)), SignOfParts(*this, esize, rot == 0, rot == 1));
    V(datasize, Vd, ir.FPVectorAdd(esize, V(datasize, Vn), rotated));
    return true;
}

}  // namespace Dynarmic::A64
