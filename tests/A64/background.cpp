/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

namespace {

struct HaltAtSvc final : A64TestEnv {
    A64::Jit* jit = nullptr;
    void CallSVC(u32) override { jit->HaltExecution(HaltReason::UserDefined1); }
};

// Two functions, 0x20 and 0x40: add x0, x0, #1; svc #0. They have run often enough to be wanted, and are still interpreted: the
// thread that translates them only starts with Translate().
struct Background {
    HaltAtSvc env;
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::unique_ptr<A64::Jit> jit;

    Background() {
        env.code_mem.resize(0x20, 0xd503201f);
        for (const u64 f : {0x20, 0x40}) {
            env.code_mem[f / 4] = 0x91000400;
            env.code_mem[f / 4 + 1] = 0xd4000001;
        }
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.interpret_threshold = 2;
        conf.start_background_translation = [] { return true; };
        conf.background_translation_after = 0;
        shared = A64::Jit::MakeSharedCode(conf);
        jit = std::make_unique<A64::Jit>(conf, shared);
        env.jit = jit.get();
        for (const u64 f : {0x20, 0x40}) {
            for (int i = 0; i < 4; i++) {
                REQUIRE(Run(f) == 101);
            }
        }
    }

    u64 Run(u64 f) {
        jit->SetRegister(0, 100);
        jit->SetPC(f);
        jit->Run();
        jit->ClearHalt(HaltReason::UserDefined1);
        return jit->GetRegister(0);
    }

    // Until so many blocks are there. The newest request comes first: 0x40, then 0x20.
    void Translate(u64 blocks) {
        std::thread t{[&] { A64::Jit{conf, shared}.TranslateInBackground(); }};
        const auto since = std::chrono::steady_clock::now();
        while (Blocks() < blocks && std::chrono::steady_clock::now() - since < std::chrono::seconds(20)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        A64::Jit::StopBackgroundTranslation(*shared);
        t.join();
        REQUIRE(Blocks() == blocks);
    }
    u64 Blocks() const { return A64::Jit::GetSharedStats(*shared).background_blocks; }
    u64 Interpreted() const { return A64::Jit::GetSharedStats(*shared).interp_blocks; }
};

}  // namespace

TEST_CASE("a block is interpreted until the background translation has it", "[a64][background]") {
    Background b;
    b.Translate(2);
    const u64 interpreted = b.Interpreted();
    CHECK(b.Run(0x20) == 101);
    CHECK(b.Run(0x40) == 101);
    CHECK(b.Interpreted() == interpreted);
}

// Memory is unmapped and used for something else without an instruction cache being invalidated. What lay there when the block was
// translated must not wait for the next code at that address.
TEST_CASE("a background translation is not kept when its code is not what ran", "[a64][background]") {
    Background b;
    b.env.code_mem[0x40 / 4] = 0x91001c00;  // add x0, x0, #7
    b.Translate(1);
    b.env.code_mem[0x40 / 4] = 0x91000400;
    CHECK(b.Run(0x40) == 101);
    CHECK(b.Run(0x20) == 101);
}

// The counts are kept in one small table. Blocks that ran a few times and never again must not fill it for good.
TEST_CASE("the blocks of a loop are translated however many blocks ran before", "[a64][background]") {
    constexpr u64 before = 60000, loop = 12000;
    HaltAtSvc env;
    for (u64 f = 0; f < before + loop; f++) {
        env.code_mem.push_back(0x91000400);  // add x0, x0, #1
        env.code_mem.push_back(0xd4000001);  // svc #0
    }
    A64::UserConfig conf{&env};
    conf.enable_cycle_counting = false;
    conf.shared_translations = true;
    conf.interpret_threshold = 2;
    const auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared};
    env.jit = &jit;
    const auto run = [&](u64 first, u64 count) {
        const u64 interpreted = A64::Jit::GetSharedStats(*shared).interp_blocks;
        for (u64 f = first; f < first + count; f++) {
            jit.SetPC(f * 8);
            jit.Run();
            jit.ClearHalt(HaltReason::UserDefined1);
        }
        return A64::Jit::GetSharedStats(*shared).interp_blocks - interpreted;
    };
    for (u64 f = 0; f < before; f++) {
        run(f, 1);
        run(f, 1);
    }
    for (int i = 0; i < 100; i++) {
        run(before, loop);
    }
    CHECK(run(before, loop) < loop / 100);
}
