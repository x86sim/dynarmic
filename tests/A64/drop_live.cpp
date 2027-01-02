/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <cstddef>
#include <memory>
#include <thread>

#include <catch2/catch_test_macros.hpp>
#include <fcntl.h>
#include <unistd.h>

#include "./testenv.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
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

TEST_CASE("a dropped dispatch table is empty and has no memory", "[a64][drop-dispatch]") {
    using State = Backend::X64::A64JitState;
    const auto state = std::make_unique<State>();
    const auto present = [&] {  // how many whole pages of the table are the process's own (the shared page of zeros is not)
        const int fd = open("/proc/self/pagemap", O_RDONLY);
        const u64 begin = reinterpret_cast<u64>(state->dispatch.data()), end = begin + sizeof state->dispatch;
        int n = 0;
        for (u64 page = (begin + 4095) / 4096; page < end / 4096; page++) {
            u64 entry = 0;
            REQUIRE(pread(fd, &entry, sizeof entry, static_cast<off_t>(page * 8)) == sizeof entry);
            n += (entry >> 63) & (entry >> 56);
        }
        close(fd);
        return n;
    };
    const auto empty = [&] {
        for (std::size_t i = 0; i < State::kDispatchEntries; i++) {
            if (state->dispatch[i].pc != State::NoDispatch(i)) {
                return false;
            }
        }
        return true;
    };
    for (std::size_t i = 0; i < State::kDispatchEntries; i++) {
        state->dispatch[i] = {0x1000 + 4 * i, state.get()};
    }
    state->reg[30] = state->call_stack_limit = 7;
    REQUIRE(present() >= 3);
    state->DropDispatch();
    CHECK(present() <= 1);  // (the first entry's page, where the table begins with one)
    CHECK(empty());
    CHECK(state->reg[30] + state->call_stack_limit == 14);
    // Emptying all threads' tables does not bring the pages back, but for one that has something
    state->dispatch[700] = {0x1000 + 4 * 700, state.get()};
    state->EmptyDispatch(0, State::kDispatchEntries);
    CHECK(empty());
    CHECK(present() <= 2);
}

// Two threads call 1500 functions through a register, over and over; each drops its table in a system call, while the other runs and
// a third thread invalidates the functions and empties the process's table.
TEST_CASE("threads drop their dispatch tables while blocks are invalidated", "[a64][drop-dispatch]") {
    constexpr u32 kFunctions = 1500, kRounds = 20;
    static thread_local A64::Jit* running = nullptr;  // (translated code calls the callbacks of the shared configuration)
    static thread_local u32 rounds = 0;
    struct Env final : A64TestEnv {
        void CallSVC(u32) override {
            running->DropThreadDispatch();
            if (++rounds == kRounds) {
                running->HaltExecution();
            }
        }
    } env;
    env.code_mem = {
        0xd2800000 | kFunctions << 5 | 3,  // movz x3, #kFunctions
        0xd2802002,                        // movz x2, #0x100
        0xd63f0040,                        // blr x2
        0x91002042,                        // add x2, x2, #8
        0xd1000463,                        // sub x3, x3, #1
        0xb5ffffa3,                        // cbnz x3, -12
        0xd4000001,                        // svc #0
        0x17fffff9,                        // b -28
    };
    env.code_mem.resize(0x100 / 4, 0xd503201f);
    for (u32 i = 0; i < kFunctions; i++) {
        env.code_mem.push_back(0x91000400);  // add x0, x0, #1
        env.code_mem.push_back(0xd65f03c0);  // ret
    }
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    conf.enable_cycle_counting = false;
    const auto shared = A64::Jit::MakeSharedCode(conf);
    std::atomic<bool> done{false};
    u64 sum[2] = {};
    const auto run = [&](int i) {
        A64::Jit jit{conf, shared};
        running = &jit;
        rounds = 0;
        jit.SetPC(0);
        while (rounds < kRounds) {
            jit.Run();
        }
        sum[i] = jit.GetRegister(0);
    };
    std::thread a{run, 0}, b{run, 1};
    std::thread c{[&] {
        A64::Jit jit{conf, shared};
        for (u32 i = 0; !done; i++) {
            jit.InvalidateCacheRange(0x100 + 8 * (i % kFunctions), 8);
            if (i % 64 == 0) {
                A64::Jit::DropFastDispatch(*shared);
            }
            std::this_thread::yield();
        }
    }};
    a.join();
    b.join();
    done = true;
    c.join();
    CHECK(sum[0] == u64(kFunctions) * kRounds);
    CHECK(sum[1] == u64(kFunctions) * kRounds);
}
