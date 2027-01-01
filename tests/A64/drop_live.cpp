/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <cstddef>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

// x86sim-retail: an idle process drops the blocks it translated itself (Jit::DropLiveTranslations). The next run must
// translate again from guest memory: here the guest code changes in between without an invalidation, so a block kept
// from before would still add the old amount.
TEST_CASE("dropped live translations are translated again on the next run", "[a64][drop-live]") {
    constexpr std::size_t n = 4000;  // enough code that the drop gives whole pages back
    A64TestEnv env;
    env.code_mem.push_back(0xd28000a0);  // movz x0, #5
    for (std::size_t i = 0; i < n; ++i) {
        env.code_mem.push_back(0x8b010000);  // add x0, x0, x1 (x1 = 1, unknown when translating: not folded)
    }
    env.code_mem.push_back(0x14000000);  // b .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared}, other{conf, shared};

    auto run = [&](A64::Jit& j) {
        j.SetRegister(0, 0);
        j.SetRegister(1, 1);
        j.SetPC(0);
        env.ticks_left = n + 10;
        j.Run();
        return j.GetRegister(0);
    };
    REQUIRE(run(jit) == 5 + n);
    REQUIRE(run(other) == 5 + n);
    REQUIRE(A64::Jit::GetSharedStats(*shared).blocks > 0);

    // The code's memory goes back in whole pages.
    const std::size_t released = A64::Jit::DropLiveTranslations(*shared);
    CHECK(released > 0);
    CHECK(released % 4096 == 0);
    env.code_mem[1] = 0x91000c00;  // add x0, x0, #3
    CHECK(run(jit) == 5 + n + 2);
    CHECK(run(other) == 5 + n + 2);

    // Twice in a row, and with nothing translated since: still sound.
    A64::Jit::DropLiveTranslations(*shared);
    CHECK(A64::Jit::DropLiveTranslations(*shared) == 0);
    env.code_mem[1] = 0x91001c00;  // add x0, x0, #7
    CHECK(run(other) == 5 + n + 6);
    CHECK(run(jit) == 5 + n + 6);
}

// A drop also replaces the table of entry points with a small one once it grew (at 1536 blocks), and empties it where it
// is otherwise: after either, every block must be found and translated again, by both threads' Jits.
TEST_CASE("dropping thousands of blocks, then a few", "[a64][drop-live]") {
    A64TestEnv env;
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared}, other{conf, shared};

    // `n` blocks: add x0, x0, #step; cbnz x1, the next one
    auto run = [&](A64::Jit& j, std::size_t n, u32 step) {
        env.code_mem.clear();
        for (std::size_t i = 0; i < n; ++i) {
            env.code_mem.push_back(0x91000000 | step << 10);
            env.code_mem.push_back(0xb5000021);
        }
        env.code_mem.push_back(0x14000000);  // b .
        j.SetRegister(0, 0);
        j.SetRegister(1, 1);
        j.SetPC(0);
        for (std::size_t i = 0; i <= n && j.GetPC() != 8 * n; ++i) {  // it may return at each new block
            env.ticks_left = 2 * n + 10;
            j.Run();
        }
        return j.GetRegister(0);
    };
    u32 step = 1;
    for (const std::size_t n : {5000, 20, 20, 5000, 3000}) {
        REQUIRE(run(jit, n, step) == n * step);
        REQUIRE(run(other, n, step) == n * step);
        REQUIRE(A64::Jit::GetDynamicDescriptors(*shared, 0, ~u64(0)).size() >= n);
        A64::Jit::DropLiveTranslations(*shared);
        REQUIRE(A64::Jit::GetDynamicDescriptors(*shared, 0, ~u64(0)).empty());
        ++step;
    }
}
