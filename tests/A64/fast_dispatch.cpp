/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <cstddef>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

// x86Sim: the fast dispatch table grows while blocks take each other's places in it, and starts small again after a drop.
// Whatever its size was when a block went in, both threads must run the block's new code after an invalidation.
TEST_CASE("the fast dispatch table grows, and is dropped, without old blocks", "[a64][fast-dispatch]") {
    constexpr std::size_t n = 12000;
    A64TestEnv env;
    for (std::size_t i = 0; i < n; ++i) {
        env.code_mem.push_back(0x91000400);  // add x0, x0, #1
        env.code_mem.push_back(0x91003021);  // add x1, x1, #12
        env.code_mem.push_back(0xd61f0020);  // br x1
    }
    env.code_mem.push_back(0x14000000);  // b .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared}, other{conf, shared};

    const auto run = [&](A64::Jit& j, std::size_t blocks) {
        j.SetRegister(0, 0);
        j.SetRegister(1, 12 * (n - blocks));
        j.SetPC(12 * (n - blocks));
        for (std::size_t i = 0; i <= blocks && j.GetPC() != 12 * n; ++i) {  // it may return at each new block
            env.ticks_left = 3 * n + 10;
            j.Run();
        }
        return j.GetRegister(0);
    };
    std::size_t more = 0;
    for (const std::size_t blocks : {std::size_t{20}, std::size_t{600}, n, n}) {
        const std::size_t before = more;
        REQUIRE(run(jit, blocks) >= blocks);
        REQUIRE(run(other, blocks) == run(jit, blocks));
        for (std::size_t i = n - 20; i < n; i += 7) {  // in each of the runs
            env.code_mem[3 * i] += 1 << 10;
            jit.InvalidateCacheRange(12 * i, 4);
            ++more;
            REQUIRE(run(jit, blocks) == blocks + more);
            REQUIRE(run(other, blocks) == blocks + more);
        }
        REQUIRE(more == before + 3);
        A64::Jit::DropFastDispatch(*shared);
        REQUIRE(run(other, blocks) == blocks + more);
        REQUIRE(run(jit, blocks) == blocks + more);
    }
}
