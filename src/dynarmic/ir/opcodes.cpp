/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/ir/opcodes.h"

#include <array>
#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/type.h"

namespace Dynarmic::IR {

// Opcode information

namespace OpcodeInfo {

constexpr Type Void = Type::Void;
constexpr Type A32Reg = Type::A32Reg;
constexpr Type A32ExtReg = Type::A32ExtReg;
constexpr Type A64Reg = Type::A64Reg;
constexpr Type A64Vec = Type::A64Vec;
constexpr Type Opaque = Type::Opaque;
constexpr Type U1 = Type::U1;
constexpr Type U8 = Type::U8;
constexpr Type U16 = Type::U16;
constexpr Type U32 = Type::U32;
constexpr Type U64 = Type::U64;
constexpr Type U128 = Type::U128;
constexpr Type CoprocInfo = Type::CoprocInfo;
constexpr Type NZCV = Type::NZCVFlags;
constexpr Type Cond = Type::Cond;
constexpr Type Table = Type::Table;
constexpr Type AccType = Type::AccType;

// x86Sim: constants, which all processes share. As a table with a name pointer and a vector per opcode it was made anew
// in every process, 54 KB each.
constexpr size_t max_args = 4;
constexpr std::array arg_types_of{
#define OPCODE(name, type, ...) std::array<Type, max_args>{__VA_ARGS__},
#define A32OPC(name, type, ...) std::array<Type, max_args>{__VA_ARGS__},
#define A64OPC(name, type, ...) std::array<Type, max_args>{__VA_ARGS__},
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};

}  // namespace OpcodeInfo

static constexpr std::array type_of{
#define OPCODE(name, type, ...) OpcodeInfo::type,
#define A32OPC(name, type, ...) OpcodeInfo::type,
#define A64OPC(name, type, ...) OpcodeInfo::type,
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};

Type GetTypeOf(Opcode op) {
    return type_of[static_cast<size_t>(op)];
}

static_assert(detail::num_args_of.size() == OpcodeCount);

Type GetArgTypeOf(Opcode op, size_t arg_index) {
    ASSERT(arg_index < GetNumArgsOf(op));
    return OpcodeInfo::arg_types_of.at(static_cast<size_t>(op))[arg_index];
}

std::string GetNameOf(Opcode op) {
    switch (op) {
#define OPCODE(name, type, ...) \
    case Opcode::name:          \
        return #name;
#define A32OPC(name, type, ...) \
    case Opcode::A32##name:     \
        return #name;
#define A64OPC(name, type, ...) \
    case Opcode::A64##name:     \
        return #name;
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    default:
        UNREACHABLE();
    }
}

}  // namespace Dynarmic::IR
