/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// x86Sim: STXR without the global monitor (Unsafe_IgnoreGlobalMonitor with shared translations): it fails when others changed the
// memory since the LDXR, also when they changed it back, as lock-free lists without a counter need (libplatform's OSAtomicDequeue)

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <oaknut/oaknut.hpp>

#include "./testenv.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

// Guest memory is the host's, at the same addresses; the code is at 0. Shared code calls the first thread's callbacks for all of them
class Env final : public A64TestEnv {
public:
    static inline thread_local A64::Jit* jit = nullptr;
    static inline thread_local bool stopped = false;
    void CallSVC(u32) override {
        stopped = true;
        jit->HaltExecution();
    }
    u64 MemoryRead64(u64 a) override { return *reinterpret_cast<u64*>(a & tag_mask); }
    static inline thread_local void (*during_store)() = nullptr;  // called once
    bool MemoryWriteExclusive64(u64 a, u64 value, u64 expected) override {
        if (const auto f = std::exchange(during_store, nullptr)) {
            f();
        }
        return reinterpret_cast<std::atomic<u64>*>(a & tag_mask)->compare_exchange_strong(expected, value);
    }
    static constexpr u64 tag_mask = (u64(1) << 56) - 1;
};

struct Threads {
    ExclusiveMonitor monitor{1};
    std::vector<u32> code;
    std::pair<u64, u64> exclusives_by_value{};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    struct Thread {
        Env env;
        std::unique_ptr<A64::Jit> jit;
        void Run(u64 pc) {
            Env::jit = jit.get();
            jit->SetPC(pc);
            for (Env::stopped = false; !Env::stopped;) {
                jit->Run();
            }
        }
    };
    std::array<Thread, 4> threads;

    A64::UserConfig Config(Env& env) {
        A64::UserConfig conf{&env};
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_exclusive_access = true;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = false;
        conf.recompile_on_exclusive_fastmem_failure = false;
        conf.shared_translations = true;
        conf.exclusives_by_value = exclusives_by_value;
        conf.enable_cycle_counting = false;
        conf.pinned_regs = {31, 0, 8, 19, 1, 30, 20, 9, 10};
        conf.unsafe_optimizations = true;
        conf.optimizations |= OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
        return conf;
    }
    void Start() {
        for (Thread& t : threads) {
            t.env.code_mem = code;
            const auto conf = Config(t.env);
            if (!shared) {
                shared = A64::Jit::MakeSharedCode(conf);
            }
            t.jit = std::make_unique<A64::Jit>(conf, shared);
        }
    }
};

}  // namespace

TEST_CASE("A64: STXR fails when the memory was changed and changed back", "[a64][exclusive]") {
    for (const auto& [tag, by_value] : {std::pair{u64(0), false}, {u64(0x5a) << 56, false}, {u64(0), true}}) {
        Threads t;
        if (by_value) {
            t.exclusives_by_value = {0, 64};
        }
        oaknut::VectorCodeGenerator code{t.code, nullptr};
        code.LDAXR(X2, X0);   // 0: the reservation, and the code after it stops without an exception
        code.YIELD();
        code.STXR(W3, X1, X0);  // 8
        code.SVC(0);
        code.LDAXR(X4, X0);   // 16: another thread's store of X1
        code.STLXR(W3, X1, X0);
        code.SVC(0);
        t.Start();

        alignas(16) u64 word[2] = {10, 0};
        auto& a = t.threads[0];
        auto& b = t.threads[1];
        for (auto* thread : {&a, &b}) {
            thread->jit->SetRegister(0, reinterpret_cast<u64>(word) | tag);
        }
        const auto store = [&](u64 value) {
            b.jit->SetRegister(1, value);
            b.Run(16);
            REQUIRE(b.jit->GetRegister(3) == 0);
            REQUIRE(word[0] == value);
        };

        // nobody else: it succeeds
        a.jit->SetRegister(1, 11);
        a.jit->SetPC(0);
        a.jit->Step();
        REQUIRE(a.jit->GetRegister(2) == 10);
        a.Run(8);
        CHECK(a.jit->GetRegister(3) == 0);
        CHECK(word[0] == 11);

        // changed, and changed back
        a.jit->SetPC(0);
        a.jit->Step();
        store(20);
        store(11);
        a.jit->SetRegister(1, 30);
        a.Run(8);
        CHECK(a.jit->GetRegister(3) == (by_value ? 0 : 1));
        CHECK(word[0] == (by_value ? 30 : 11));
    }
}

TEST_CASE("A64: a store that others do in the middle of an STXR", "[a64][exclusive]") {
    // As when a signal stops the thread there and the handler runs guest code: it must not wait for the thread forever
    static Threads* t;
    Threads threads;
    t = &threads;
    oaknut::VectorCodeGenerator code{t->code, nullptr};
    oaknut::Label again;
    code.l(again);
    code.LDXR(X2, X0);
    code.ADD(X2, X2, X1);
    code.STXR(W3, X2, X0);
    code.CBNZ(W3, again);
    code.SVC(0);
    t->Start();

    alignas(16) u64 word[2] = {1, 0};
    // The tag has the store go through the callback
    t->threads[0].jit->SetRegister(0, reinterpret_cast<u64>(word) | u64(0x5a) << 56);
    t->threads[0].jit->SetRegister(1, 1);
    t->threads[1].jit->SetRegister(0, reinterpret_cast<u64>(word));
    t->threads[1].jit->SetRegister(1, 100);
    Env::during_store = [] {
        t->threads[1].Run(0);
        Env::jit = t->threads[0].jit.get();
    };
    t->threads[0].Run(0);
    CHECK(Env::during_store == nullptr);
    CHECK(word[0] == 102);
    t->threads[1].Run(0);
    CHECK(word[0] == 202);
}

TEST_CASE("A64: a list without a counter, several threads", "[a64][exclusive]") {
    Threads t;
    oaknut::VectorCodeGenerator code{t.code, nullptr};
    oaknut::Label again, pop, empty, push, done;
    // X0: the head, X5: rounds. Pops a node, marks it, pushes it back. X6: nodes that somebody else had too
    code.l(again);
    code.l(pop);
    code.LDAXR(X1, X0);
    code.CBZ(X1, empty);
    code.LDR(X2, X1);
    code.STXR(W3, X2, X0);
    code.CBNZ(W3, pop);
    code.LDR(X4, X1, 8);
    code.ADD(X6, X6, X4);
    code.MOV(X4, 1);
    code.STR(X4, X1, 8);
    code.STR(XZR, X1, 8);
    code.l(push);
    code.LDR(X2, X0);
    code.STR(X2, X1);
    code.LDXR(X3, X0);
    code.CMP(X3, X2);
    code.B(NE, push);
    code.STLXR(W3, X1, X0);
    code.CBNZ(W3, push);
    code.l(empty);
    code.SUB(X5, X5, 1);
    code.CBNZ(X5, again);
    code.l(done);
    code.SVC(0);
    t.Start();

    struct alignas(64) Node {
        Node* next;
        u64 used;
    };
    std::array<Node, 6> nodes{};
    alignas(64) std::atomic<Node*> head{nullptr};
    for (Node& n : nodes) {
        n.next = head;
        head = &n;
    }
    std::vector<std::thread> hosts;
    for (auto& thread : t.threads) {
        hosts.emplace_back([&] {
            thread.jit->SetRegister(0, reinterpret_cast<u64>(&head));
            thread.jit->SetRegister(5, 2'000'000);
            thread.jit->SetRegister(6, 0);
            thread.Run(0);
        });
    }
    for (auto& host : hosts) {
        host.join();
    }
    u64 twice = 0;
    for (auto& thread : t.threads) {
        CHECK(thread.jit->GetRegister(5) == 0);
        twice += thread.jit->GetRegister(6);
    }
    CHECK(twice == 0);
    size_t count = 0;
    for (Node* n = head; n && count <= nodes.size(); n = n->next) {
        count++;
    }
    CHECK(count == nodes.size());
}
