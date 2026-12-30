/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/frontend/A64/translate/impl/impl.h"

// x86Sim: vectors of complex numbers, the real part of each in an even element, for FCMLA and FCADD
namespace Dynarmic::A64 {

/// Each number's parts in each other's place
inline IR::U128 SwapParts(TranslatorVisitor& v, size_t esize, const IR::U128& a) {
    return esize == 32 ? v.ir.VectorReverseElementsInLongGroups(32, a) : v.ir.VectorExtract(a, a, 64);
}

/// The signs of all real parts, all imaginary parts, or both
inline IR::U128 SignOfParts(TranslatorVisitor& v, size_t esize, bool real, bool imaginary) {
    if (esize == 32) {
        return v.ir.VectorBroadcast(64, v.ir.Imm64((real ? 0x0000'0000'8000'0000 : 0) | (imaginary ? 0x8000'0000'0000'0000 : 0)));
    }
    const IR::U64 sign = v.ir.Imm64(0x8000'0000'0000'0000);
    return real && imaginary ? v.ir.VectorBroadcast(64, sign)
         : real              ? v.ir.ZeroExtendToQuad(sign)
                             : v.ir.VectorSetElement(64, v.ir.ZeroVector(), 1, sign);
}

/// d + n's real (at 0 and 180 degrees) or imaginary parts times m turned by `rot` quarters
inline IR::U128 ComplexMultiplyAdd(TranslatorVisitor& v, size_t esize, const IR::U128& d, const IR::U128& n, const IR::U128& m, Imm<2> rot) {
    const bool imaginary = rot == 0b01 || rot == 0b11;
    const IR::U128 factor = v.ir.VectorTranspose(esize, n, n, imaginary);
    IR::U128 turned = imaginary ? SwapParts(v, esize, m) : m;
    if (rot != 0b00) {
        turned = v.ir.VectorEor(turned, SignOfParts(v, esize, rot != 0b11, rot != 0b01));
    }
    return v.ir.FPVectorMulAdd(esize, d, factor, turned);
}

}  // namespace Dynarmic::A64
