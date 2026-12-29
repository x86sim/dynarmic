/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <string>

#include <fmt/format.h>
#include <mcl/stdint.hpp>

namespace Dynarmic::IR {

enum class Type;

/**
 * The Opcodes of our intermediate representation.
 * Type signatures for each opcode can be found in opcodes.inc
 */
enum class Opcode {
#define OPCODE(name, type, ...) name,
#define A32OPC(name, type, ...) A32##name,
#define A64OPC(name, type, ...) A64##name,
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    NUM_OPCODE
};

constexpr size_t OpcodeCount = static_cast<size_t>(Opcode::NUM_OPCODE);

/// Get return type of an opcode
Type GetTypeOf(Opcode op);

namespace detail {
// x86Sim: from the text of a list. Inst::NumArgs runs for every loop over arguments while translating
consteval std::uint8_t CountOf(const char* list) {
    std::uint8_t n = *list != 0;
    for (; *list != 0; list++) {
        n += *list == ',';
    }
    return n;
}
inline constexpr std::array num_args_of{
#define OPCODE(name, type, ...) CountOf(#__VA_ARGS__),
#define A32OPC(name, type, ...) CountOf(#__VA_ARGS__),
#define A64OPC(name, type, ...) CountOf(#__VA_ARGS__),
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};
}  // namespace detail

/// Get the number of arguments an opcode accepts
inline size_t GetNumArgsOf(Opcode op) {
    return detail::num_args_of[static_cast<size_t>(op)];
}

/// Get the required type of an argument of an opcode
Type GetArgTypeOf(Opcode op, size_t arg_index);

/// Get the name of an opcode.
std::string GetNameOf(Opcode op);

}  // namespace Dynarmic::IR

template<>
struct fmt::formatter<Dynarmic::IR::Opcode> : fmt::formatter<std::string> {
    template<typename FormatContext>
    auto format(Dynarmic::IR::Opcode op, FormatContext& ctx) const {
        return formatter<std::string>::format(Dynarmic::IR::GetNameOf(op), ctx);
    }
};
