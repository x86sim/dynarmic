/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/basic_block.h"

namespace Dynarmic::Backend::X64 {

/// x86Sim: which guest registers a loop has in host registers. Everywhere else the ones of UserConfig::pinned_regs are there. A loop
/// needs others, and here they get the places of those that it doesn't use; all of them are as everywhere else again where the loop
/// is left. The blocks of a loop are found by locations of their own (A64::LocationDescriptor::LoopHead).
struct LoopMap {
    static constexpr int kNoVec = -1;

    u64 head = 0, end = 0;  // the guest code it was chosen by
    A64::PinnedRegisters x;
    u32 x_written = 0;                 // bit 31: SP
    std::array<int, 16> v{};           // the guest register in each XMM register, or kNoVec
    u32 v_written = 0;
};

struct Loop {
    LoopMap map;
    std::vector<IR::Block> blocks;  // the first one is its head
};

/// Where the last branch back to `head` is that is found without leaving what looks like one function, and without a call that
/// every way there makes.
std::optional<u64> FindBranchBack(u64 head, const std::function<std::optional<u32>(u64)>& read_code);

/// The loop that starts with `first`, if a map of its own is worth it; first is left alone if not. translate: the IR of the block at a
/// location.
std::optional<Loop> FindLoop(IR::Block& first, u64 branch_back, const A64::PinnedRegisters& pinned, const std::function<IR::Block(IR::LocationDescriptor)>& translate);

}  // namespace Dynarmic::Backend::X64
