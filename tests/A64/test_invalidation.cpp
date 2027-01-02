/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

TEST_CASE("ensure fast dispatch entry is cleared even when a block does not have any patching requirements", "[a64]") {
    A64TestEnv env;

    A64::UserConfig conf{&env};
    A64::Jit jit{conf};

    REQUIRE(conf.HasOptimization(OptimizationFlag::FastDispatch));

    env.code_mem_start_address = 100;
    env.code_mem.clear();
    env.code_mem.emplace_back(0xd2800d80);  // MOV X0, 108
    env.code_mem.emplace_back(0xd61f0000);  // BR X0
    env.code_mem.emplace_back(0xd2800540);  // MOV X0, 42
    env.code_mem.emplace_back(0x14000000);  // B .

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(108, 4);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    env.code_mem[2] = 0xd28008a0;  // MOV X0, 69

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(108, 4);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);
}

TEST_CASE("ensure fast dispatch entry is cleared even when a block does not have any patching requirements 2", "[a64]") {
    A64TestEnv env;

    A64::UserConfig conf{&env};
    A64::Jit jit{conf};

    REQUIRE(conf.HasOptimization(OptimizationFlag::FastDispatch));

    env.code_mem.emplace_back(0xd2800100);  // MOV X0, 8
    env.code_mem.emplace_back(0xd61f0000);  // BR X0
    env.code_mem.emplace_back(0xd2800540);  // MOV X0, 42
    env.code_mem.emplace_back(0x14000000);  // B .

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(8, 4);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    env.code_mem[2] = 0xd28008a0;  // MOV X0, 69

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(8, 4);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);
}

// x86Sim: an invalidation takes the blocks made from the changed bytes, and leaves the others of the page translated.
TEST_CASE("invalidating a few bytes keeps the page's other blocks", "[a64][invalidation]") {
    A64TestEnv env;
    constexpr std::size_t n = 200;
    for (std::size_t i = 0; i < n; ++i) {
        env.code_mem.push_back(0x91000400);  // add x0, x0, #1
        env.code_mem.push_back(0xb5000021);  // cbnz x1, the next one
    }
    env.code_mem.push_back(0x14000000);  // b .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared};
    const auto run = [&] {
        jit.SetRegister(0, 0);
        jit.SetRegister(1, 1);
        jit.SetPC(0);
        for (std::size_t i = 0; i <= n && jit.GetPC() != 8 * n; ++i) {
            env.ticks_left = 2 * n + 10;
            jit.Run();
        }
        return jit.GetRegister(0);
    };
    REQUIRE(run() == n);
    std::size_t sum = n;
    for (std::size_t i = 0; i < 100; ++i) {
        const auto before = A64::Jit::GetSharedStats(*shared).blocks;
        env.code_mem[2 * (i + 50)] += 1 << 10;
        jit.InvalidateCacheRange(8 * (i + 50), 4);
        REQUIRE(run() == ++sum);
        REQUIRE(A64::Jit::GetSharedStats(*shared).blocks <= before + 2);
    }
    // all of the page, and far more than the pages that are walked one by one
    for (const std::size_t length : {std::size_t{4096}, std::size_t{1} << 40}) {
        for (std::size_t i = 0; i < n; ++i) {
            env.code_mem[2 * i] += 1 << 10;
        }
        jit.InvalidateCacheRange(0, length);
        REQUIRE(run() == (sum += n));
    }
}
