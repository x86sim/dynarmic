/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const size_t datasize = sf ? 64 : 32;
    const IR::U32U64 src = X(datasize, Rn);
    const auto shift = [&](size_t n) { return ir.Imm8(static_cast<u8>(n)); };

    // SBFX: bits S to R; SBFIZ: bits S to 0, to the left by datasize - R
    if (S < R && (S == 7 || S == 15 || S == 31)) {
        const IR::U32U64 low = S == 7 ? SignExtend(ir.LeastSignificantByte(src), datasize) : S == 15 ? SignExtend(ir.LeastSignificantHalf(src), datasize) : SignExtend(ir.LeastSignificantWord(src), datasize);
        X(datasize, Rd, ir.LogicalShiftLeft(low, shift(datasize - R)));
        return true;
    }
    const size_t up = datasize - 1 - S;
    const IR::U32U64 top = up == 0 ? src : ir.LogicalShiftLeft(src, shift(up));
    const size_t down = S >= R ? up + R : up - (datasize - R);
    X(datasize, Rd, down == 0 ? top : ir.ArithmeticShiftRight(top, shift(down)));
    return true;
}

bool TranslatorVisitor::BFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto dst = X(datasize, Rd);
    const IR::U32U64 src = X(datasize, Rn);

    const u64 mask = masks->wmask & masks->tmask;
    const IR::U32U64 rotated = R == 0 ? src : ir.RotateRight(src, ir.Imm8(R));
    X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~mask)), ir.And(rotated, I(datasize, mask))));
    return true;
}

bool TranslatorVisitor::UBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const size_t datasize = sf ? 64 : 32;
    const IR::U32U64 src = X(datasize, Rn);
    const auto shift = [&](size_t n) { return ir.Imm8(static_cast<u8>(n)); };

    if (S >= R) {  // UBFX and LSR: bits S to R
        const size_t width = S - R + 1;
        if (S == datasize - 1) {
            X(datasize, Rd, R == 0 ? src : ir.LogicalShiftRight(src, shift(R)));
        } else if (width < 32) {
            X(datasize, Rd, ir.And(R == 0 ? src : ir.RotateRight(src, shift(R)), I(datasize, (u64(1) << width) - 1)));
        } else {
            const size_t up = datasize - 1 - S;
            X(datasize, Rd, ir.LogicalShiftRight(ir.LogicalShiftLeft(src, shift(up)), shift(up + R)));
        }
        return true;
    }
    // UBFIZ and LSL: bits S to 0, to the left
    const size_t left = datasize - R, width = S + 1u;
    if (width + left == datasize) {
        X(datasize, Rd, ir.LogicalShiftLeft(src, shift(left)));
    } else if (width <= 32) {
        X(datasize, Rd, ir.LogicalShiftLeft(ir.And(src, I(datasize, (u64(1) << width) - 1)), shift(left)));
    } else {
        const size_t up = datasize - width;
        X(datasize, Rd, ir.LogicalShiftRight(ir.LogicalShiftLeft(src, shift(up)), shift(up - left)));
    }
    return true;
}

bool TranslatorVisitor::ASR_1(Imm<5> immr, Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm32(immr.ZeroExtend<u32>()));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_2(Imm<6> immr, Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm64(immr.ZeroExtend<u64>()));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantByte(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantByte(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantHalf(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantHalf(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTW(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantWord(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::EXTR(bool sf, bool N, Reg Rm, Imm<6> imms, Reg Rn, Reg Rd) {
    if (N != sf) {
        return UnallocatedEncoding();
    }

    if (!sf && imms.Bit<5>()) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;

    const IR::U32U64 m = X(datasize, Rm);
    const IR::U32U64 n = X(datasize, Rn);
    const u8 lsb = imms.ZeroExtend<u8>();
    const IR::U32U64 result = lsb == 0 ? m : Rm == Rn ? ir.RotateRight(m, ir.Imm8(lsb)) : ir.ExtractRegister(m, n, ir.Imm8(lsb));

    X(datasize, Rd, result);
    return true;
}

}  // namespace Dynarmic::A64
