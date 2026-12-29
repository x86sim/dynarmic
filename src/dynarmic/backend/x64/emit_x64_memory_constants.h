/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

namespace Dynarmic::Backend::X64 {

constexpr std::size_t kInXmm = 1;  // added to the 32 or 64 bits of a fallback: the value is in an XMM register
constexpr int kZeroValue = 4;  // of write_fallbacks, in place of a value's register: zero (rsp never has a value)

}  // namespace Dynarmic::Backend::X64
