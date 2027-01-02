/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// x86Sim: what the x64 backend makes of several guest instructions at once, with the settings of a phone's process (shared
// translations, guest address == host address without a check, four pinned registers), against plain models of the instructions.

#include <algorithm>
#include <array>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u32 kSvc = 0xD4000001, kCmpX5X5 = 0xEB0500BF;

struct Access {
    u64 address;
    std::array<u64, 32> regs;  // [31]: sp
};

// No address is mapped: every access faults, and its callback sees the guest's registers.
struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    std::vector<u32> code;
    std::vector<Access> accesses;
    std::vector<A64::Vector> written;
    bool done = false;

    std::array<u64, 32> Registers() const {
        std::array<u64, 32> r;
        for (size_t i = 0; i < 31; i++) {
            r[i] = jit->GetRegister(i);
        }
        r[31] = jit->GetSP();
        return r;
    }
    void Note(u64 address) { accesses.push_back({address, Registers()}); }
    static u64 At(u64 address) { return address * 0x9E3779B97F4A7C15; }

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{code[i]} : std::nullopt;
    }
    u8 MemoryRead8(u64 a) override { return Note(a), static_cast<u8>(At(a)); }
    u16 MemoryRead16(u64 a) override { return Note(a), static_cast<u16>(At(a)); }
    u32 MemoryRead32(u64 a) override { return Note(a), static_cast<u32>(At(a)); }
    u64 MemoryRead64(u64 a) override { return Note(a), At(a); }
    A64::Vector MemoryRead128(u64 a) override { return Note(a), A64::Vector{At(a), 1}; }
    void Write(u64 a, A64::Vector v) { Note(a), written.push_back(v); }
    void MemoryWrite8(u64 a, u8 v) override { Write(a, {v, 0}); }
    void MemoryWrite16(u64 a, u16 v) override { Write(a, {v, 0}); }
    void MemoryWrite32(u64 a, u32 v) override { Write(a, {v, 0}); }
    void MemoryWrite64(u64 a, u64 v) override { Write(a, {v, 0}); }
    void MemoryWrite128(u64 a, A64::Vector v) override { Write(a, v); }
    void InterpreterFallback(u64, size_t) override { FAIL("interpreted"); }
    void CallSVC(u32) override {
        done = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64 pc, A64::Exception exception) override {  // goes on after a brk, as a handler of SIGTRAP may
        REQUIRE(exception == A64::Exception::Breakpoint);
        jit->SetPC(pc + 4);
        jit->HaltExecution();
    }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct Phone {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;

    void Start() {
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_exclusive_access = true;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = false;
        conf.recompile_on_exclusive_fastmem_failure = false;
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.pinned_regs = {31, 0, 8, 19, 1, 30, 20, 29, 9, 10};
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
    }
    void Run(u64 pc) {
        jit->SetPC(pc);
        env.done = false;
        env.accesses.clear();
        env.written.clear();
        while (!env.done) {
            jit->Run();
        }
    }
};

bool Holds(u32 cond, u32 nzcv) {
    const bool n = nzcv & 8, z = nzcv & 4, c = nzcv & 2, v = nzcv & 1;
    const bool base[] = {z, c, n, v, c && !z, n == v, !z && n == v};
    return base[cond >> 1] != static_cast<bool>(cond & 1);
}

u32 Compare(u64 a, u64 b) {
    const u64 r = a - b;
    return (r >> 63) << 3 | (r == 0) << 2 | (a >= b) << 1 | ((a ^ b) & (a ^ r)) >> 63;
}

}  // namespace

TEST_CASE("x86Sim: ccmp for every condition, kind of flags and reader", "[a64][x86sim]") {
    Phone phone;
    struct Case {
        u64 pc;
        u32 first, nzcv, reader, form;
    };
    std::vector<Case> cases;
    auto& code = phone.env.code;
    for (u32 form = 0; form < 4; form++) {
        for (u32 first = 0; first < 14; first++) {
            for (u32 nzcv = 0; nzcv < 16; nzcv++) {
                for (u32 reader = 0; reader < 14; reader++) {
                    cases.push_back({kCode + code.size() * 4, first, nzcv, reader, form});
                    code.push_back(0xEB01001F);  // cmp x0, x1
                    if (form == 1) {
                        code.push_back(0x2A0603E7);  // mov w7, w6
                        code.push_back(0x910020C9);  // add x9, x6, #8
                    }
                    code.push_back(0xFA430040 | first << 12 | nzcv);  // ccmp x2, x3, #nzcv, first
                    if (form == 2) {
                        code.push_back(0xFA430040 | first << 12 | nzcv);  // again: on its own flags
                    }
                    if (form == 3) {
                        code.push_back(0x54000060 | reader);  // b.reader +12
                        code.insert(code.end(), {0xD2800004, 0x14000002, 0xD2800024});  // mov x4, #0; b +8; mov x4, #1
                    } else {
                        code.push_back(0x9A9F07E4 | (reader ^ 1) << 12);  // cset x4, reader
                    }
                    code.insert(code.end(), {kCmpX5X5, kSvc});
                }
            }
        }
    }
    phone.Start();
    constexpr u64 min = u64(1) << 63;
    static constexpr std::array<std::pair<u64, u64>, 5> values{{{1, 2}, {2, 2}, {3, 2}, {min, 1}, {1, min}}};
    size_t wrong = 0;
    for (const Case& c : cases) {
        for (const auto& [a, b] : values) {
            for (const auto& [d, e] : values) {
                phone.jit->SetRegister(0, a);
                phone.jit->SetRegister(1, b);
                phone.jit->SetRegister(2, d);
                phone.jit->SetRegister(3, e);
                phone.Run(c.pc);
                u32 flags = Holds(c.first, Compare(a, b)) ? Compare(d, e) : c.nzcv;
                if (c.form == 2) {
                    flags = Holds(c.first, flags) ? Compare(d, e) : c.nzcv;
                }
                wrong += phone.jit->GetRegister(4) != static_cast<u64>(Holds(c.reader, flags));
            }
        }
    }
    CHECK(wrong == 0);
}

TEST_CASE("x86Sim: a fault of an access whose address has several parts", "[a64][x86sim]") {
    Phone phone;
    struct Case {
        u64 pc;
        u32 insn;
    };
    std::vector<Case> cases;
    // base, index, value: pinned (0, 8, 19, 31: sp) and not, the value also as the base or the index
    static constexpr std::array<std::array<u32, 3>, 10> regs{{{0, 1, 2}, {1, 0, 2}, {1, 2, 0}, {31, 1, 8}, {8, 19, 0}, {0, 1, 0}, {0, 1, 1}, {2, 3, 2}, {2, 3, 3}, {4, 4, 5}}};
    for (const auto& [n, m, t] : regs) {
        for (u32 what = 0; what < 5 * 2 * 4 * 2; what++) {
            static constexpr u32 extend[] = {2, 3, 6, 7};
            const u32 size = what % 5, load = what / 5 % 2;
            const u32 op = size == 4 ? 0x3CA00800 | load << 22 : 0x38200800 | size << 30 | load << 22;
            cases.push_back({0, op | m << 16 | extend[what / 10 % 4] << 13 | what / 40 << 12 | n << 5 | t});
        }
        cases.push_back({0, 0xF9400400 | n << 5 | t});  // ldr xt, [xn, #8]
        cases.push_back({0, 0xF9000400 | n << 5 | t});  // str xt, [xn, #8]
    }
    for (auto& c : cases) {
        c.pc = kCode + phone.env.code.size() * 4;
        phone.env.code.insert(phone.env.code.end(), {c.insn, kSvc});
    }
    phone.Start();
    for (const Case& c : cases) {
        CAPTURE(c.insn);
        for (u64 i = 0; i < 31; i++) {
            phone.jit->SetRegister(i, i % 3 == 1 ? 0xFFFF'FFFF'F000'0000 + i * 0x111 : 0x2000'0000'0000 + i * 0x10010);
        }
        phone.jit->SetSP(0x2000'1234'0000);
        std::array<u64, 32> before = phone.env.Registers();
        phone.Run(c.pc);
        const u32 n = c.insn >> 5 & 31, m = c.insn >> 16 & 31, t = c.insn & 31, option = c.insn >> 13 & 7;
        const bool vector = c.insn & 0x0400'0000, indexed = !(c.insn & 0x0100'0000), load = c.insn & 0x0040'0000;
        const u32 size = vector ? 4 : c.insn >> 30;
        const u64 index = option == 2 ? static_cast<u32>(before[m]) : option == 6 ? static_cast<u64>(static_cast<s64>(static_cast<s32>(before[m]))) : before[m];
        const u64 address = before[n] + (indexed ? index << (c.insn & 0x1000 ? size : 0) : 8);
        REQUIRE(phone.env.accesses.size() == 1);
        REQUIRE(phone.env.accesses[0].address == address);
        REQUIRE(phone.env.accesses[0].regs == before);
        if (load && !vector) {
            before[t] = Env::At(address) & (~u64(0) >> (64 - (8 << size)));
        }
        REQUIRE(phone.env.Registers() == before);
    }
}

TEST_CASE("x86Sim: a compare's flags survive accesses that fault", "[a64][x86sim]") {
    Phone phone;
    auto& code = phone.env.code;
    for (u32 cond = 0; cond < 14; cond++) {
        code.insert(code.end(), {
            0xEB01001F,                          // cmp x0, x1
            0xF9400045,                          // ldr x5, [x2]
            0x3900046B,                          // strb w11, [x3, #1]
            0xFD400C40,                          // ldr d0, [x2, #24]
            0xA9425BF5,                          // ldp x21, x22, [sp, #32]
            0xF900007F,                          // str xzr, [x3]
            0x9A9F07E4 | (cond ^ 1) << 12,       // cset x4, cond
            0x9A8604C7,                          // csinc x7, x6, x6, eq: the same flags once more
            kCmpX5X5, kSvc});
    }
    phone.Start();
    for (u32 cond = 0; cond < 14; cond++) {
        for (const auto& [a, b] : {std::pair<u64, u64>{1, 2}, {2, 2}, {3, 2}, {u64(1) << 63, 1}, {1, u64(1) << 63}}) {
            phone.jit->SetRegister(0, a);
            phone.jit->SetRegister(1, b);
            phone.jit->SetRegister(2, 0x100000);
            phone.jit->SetRegister(3, 0x200000);
            phone.jit->SetRegister(6, 7);
            phone.jit->SetSP(0x300000);
            phone.Run(kCode + cond * 40);
            CAPTURE(cond, a, b);
            CHECK(phone.jit->GetRegister(4) == Holds(cond, Compare(a, b)));
            CHECK(phone.jit->GetRegister(7) == (a == b ? 7 : 8));
            CHECK(phone.jit->GetRegister(5) == Env::At(0x100000));
        }
    }
}

TEST_CASE("x86Sim: pairs of registers and scalars moved by accesses that fault", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {
        0xA90157F6,  // stp x22, x21, [sp, #16]: x21 and x22 as 16 bytes, exchanged
        0xA90263F7,  // stp x23, x24, [sp, #32]
        0xA94367FA,  // ldp x26, x25, [sp, #48]
        0xA94473FB,  // ldp x27, x28, [sp, #64]
        0xBD000021,  // str s1, [x1]
        0xFD000422,  // str d2, [x1, #8]
        0xBD401023,  // ldr s3, [x1, #16]
        0xFD400C24,  // ldr d4, [x1, #24]
        0xA9BE7BFD,  // stp x29, x30, [sp, #-32]!
        0xF900083F,  // str xzr, [x1, #16]
        kCmpX5X5, kSvc};
    phone.Start();
    for (size_t i = 21; i <= 30; i++) {
        phone.jit->SetRegister(i, 0x1111 * i);
    }
    phone.jit->SetRegister(1, 0x100000);
    phone.jit->SetSP(0x200000);
    phone.jit->SetVector(1, {0x1234567811223344, 5});
    phone.jit->SetVector(2, {0x5566778899AABBCC, 6});
    phone.Run(kCode);

    const auto& w = phone.env.written;
    REQUIRE(w.size() == 7);
    CHECK(w[0] == A64::Vector{0x1111 * 22, 0x1111 * 21});
    CHECK(w[1] == A64::Vector{0x1111 * 23, 0x1111 * 24});
    CHECK(w[2] == A64::Vector{0x11223344, 0});
    CHECK(w[3] == A64::Vector{0x5566778899AABBCC, 0});
    CHECK((w[4][0] == 0x1111 * 29 && w[5][0] == 0x1111 * 30));
    CHECK(w[6][0] == 0);
    CHECK(phone.jit->GetRegister(26) == Env::At(0x200030));
    CHECK(phone.jit->GetRegister(25) == 1);  // (the upper half of what MemoryRead128 says)
    CHECK(phone.jit->GetRegister(27) == Env::At(0x200040));
    CHECK(phone.jit->GetRegister(28) == 1);
    CHECK(phone.jit->GetVector(3) == A64::Vector{static_cast<u32>(Env::At(0x100010)), 0});
    CHECK(phone.jit->GetVector(4) == A64::Vector{Env::At(0x100018), 0});
    CHECK(phone.jit->GetSP() == 0x200000 - 32);
    for (const Access& a : phone.env.accesses) {
        const bool written_back = a.address == 0x100010 && &a == &phone.env.accesses.back();
        CHECK(a.regs[31] == (written_back ? 0x200000 - 32 : 0x200000));  // the base changes once both stores are done
    }
}

TEST_CASE("x86Sim: ldp of two registers is one access where its address is a multiple of 16", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {0xA9408829, 0xA9408821, kSvc};  // ldp x9, x2, [x1, #8]; ldp x1, x2, [x1, #8]
    phone.Start();
    for (const u64 base : {0x100000, 0x100008}) {
        phone.jit->SetRegister(1, base);
        phone.Run(kCode);
        const auto& a = phone.env.accesses;
        CAPTURE(base);
        if (base % 16 == 8) {
            REQUIRE(a.size() == 2);
            CHECK((a[0].address == base + 8 && a[1].address == base + 8));
            CHECK(phone.jit->GetRegister(2) == 1);
        } else {
            REQUIRE(a.size() == 4);
            CHECK((a[2].address == base + 16 && a[3].address == base + 8));
            CHECK(a[3].regs[1] == base);  // the base is still there for the second access
            CHECK(phone.jit->GetRegister(2) == Env::At(base + 16));
        }
        CHECK(phone.jit->GetRegister(9) == Env::At(base + 8));
        CHECK(phone.jit->GetRegister(1) == Env::At(base + 8));
    }
}

TEST_CASE("x86Sim: a load that faults leaves the register it loads alone", "[a64][x86sim]") {
    Phone phone;
    static constexpr std::array<u32, 4> to{0, 8, 19, 2};  // pinned, pinned, pinned, not
    for (const u32 t : to) {
        phone.env.code.insert(phone.env.code.end(), {
            0x58000800 | t,            // ldr xt, #256 (a literal)
            kSvc,
            0xD2820011,                // mov x17, #0x1000
            0xF9400800 | 17 << 5 | t,  // ldr xt, [x17, #16]
            kSvc,
        });
    }
    phone.Start();
    for (size_t i = 0; i < to.size(); i++) {
        for (const bool literal : {true, false}) {
            CAPTURE(to[i], literal);
            for (u64 r = 0; r < 31; r++) {
                phone.jit->SetRegister(r, 0x2000'0000'0000 + r * 0x10010);
            }
            std::array<u64, 32> regs = phone.env.Registers();
            const u64 pc = kCode + (i * 5 + (literal ? 0 : 2)) * 4;
            const u64 address = literal ? pc + 256 : 0x1010;
            regs[17] = literal ? regs[17] : 0x1000;
            phone.Run(pc);
            REQUIRE(phone.env.accesses.size() == 1);
            CHECK(phone.env.accesses[0].address == address);
            CHECK(phone.env.accesses[0].regs == regs);
            CHECK(phone.jit->GetRegister(to[i]) == Env::At(address));
        }
    }
}

TEST_CASE("x86Sim: loads near a constant that a register holds", "[a64][x86sim]") {
    Phone phone;
    // adrp into a pinned register and into another, loads from it, a new value for it, and another load
    static constexpr std::array<u32, 3> pages{8, 9, 19};
    for (const u32 r : pages) {
        phone.env.code.insert(phone.env.code.end(), {
            0x90000000 | r,                             // adrp xr, page of the pc
            0xF9400800 | r << 5 | 1,                    // ldr x1, [xr, #16]
            0xF9401000 | r << 5 | 2,                    // ldr x2, [xr, #32]
            0xF9000C00 | r << 5 | r,                    // str xr, [xr, #24]
            0x91002000 | r << 5 | r,                    // add xr, xr, #8
            0xF9401400 | r << 5 | 3,                    // ldr x3, [xr, #40]
            0xF9400400 | r << 5 | r,                    // ldr xr, [xr, #8]
            0xF9400000 | r << 5 | 4,                    // ldr x4, [xr]
            kSvc,
        });
    }
    phone.Start();
    for (size_t i = 0; i < pages.size(); i++) {
        CAPTURE(pages[i]);
        phone.Run(kCode + i * 9 * 4);
        const auto& a = phone.env.accesses;
        REQUIRE(a.size() == 6);
        const u64 at[] = {kCode + 16, kCode + 32, kCode + 24, kCode + 48, kCode + 16, Env::At(kCode + 16)};
        for (size_t k = 0; k < 6; k++) {
            CAPTURE(k);
            CHECK(a[k].address == at[k]);
            CHECK(a[k].regs[pages[i]] == (k < 3 ? kCode : k < 5 ? kCode + 8 : Env::At(kCode + 16)));
        }
        CHECK(phone.jit->GetRegister(1) == Env::At(kCode + 16));
        CHECK(phone.jit->GetRegister(3) == Env::At(kCode + 48));
        CHECK(phone.jit->GetRegister(4) == Env::At(Env::At(kCode + 16)));
    }
}

TEST_CASE("x86Sim: flags that a call leaves alone, and that a function returns", "[a64][x86sim]") {
    Phone phone;
    auto& code = phone.env.code;
    code = {
        0xEB01001F,  // cmp x0, x1
        0x54000040,  // b.eq +8
        0xD503201F,  // nop
    };
    code.push_back(0x94000000 | (28 - 3));  // bl f
    code.resize(23, 0xD503201F);
    code.insert(code.end(), {0x9A9F27E2,     // cset x2, lo: past what is looked at after a call
                             0x94000000 | (30 - 24),  // bl g
                             0x9A9F17E4,     // cset x4, eq
                             kCmpX5X5, kSvc});
    REQUIRE(code.size() == 28);
    code.insert(code.end(), {0x91000463, 0xD65F03C0});  // f: add x3, x3, #1; ret
    code.insert(code.end(), {0xEB07001F, 0xD65F03C0});  // g: cmp x0, x7; ret
    phone.Start();
    for (u64 x0 = 1; x0 < 5; x0++) {
        phone.jit->SetRegister(0, x0);
        phone.jit->SetRegister(1, 3);
        phone.jit->SetRegister(3, 0);
        phone.jit->SetRegister(7, 2);
        phone.jit->SetRegister(30, 0);
        phone.Run(kCode);
        CAPTURE(x0);
        CHECK(phone.jit->GetRegister(2) == (x0 < 3));
        CHECK(phone.jit->GetRegister(3) == 1);
        CHECK(phone.jit->GetRegister(4) == (x0 == 2));
    }
}

TEST_CASE("x86Sim: flags that a function returns after it branched on them, and those after a debug trap", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {
        0x94000004,  // bl f
        0x9A9F17E2,  // cset x2, eq
        kCmpX5X5, kSvc,
        0xEB01001F,  // f: cmp x0, x1
        0x54000041,  // b.ne +8
        0xEB04007F,  // cmp x3, x4
        0xD65F03C0,  // ret
        0xEB01001F,  // cmp x0, x1
        0x54000060,  // b.eq +12
        0xD43E0000,  // brk #0xf000
        0x9A9F27E2,  // cset x2, lo
        kCmpX5X5, kSvc,
        0x94000004,  // bl g
        0x9A9F17E2,  // cset x2, eq
        kCmpX5X5, kSvc,
        0xEB01001F,  // g: cmp x0, x1
        0x54000061,  // b.ne +12
        0xD2800020,  // mov x0, #1
        0xD65F03C0,  // ret
        0xF9000060,  // str x0, [x3]
        0xD65F03C0,  // ret
    };
    phone.conf.no_flags_returned[0] = {0x20000, 0x30000};  // other code
    phone.Start();
    for (const u32 before : {0u, 0x40000000u, 0x20000000u}) {
        for (u64 x0 = 1; x0 < 4; x0++) {
            for (u64 x3 = 6; x3 < 8; x3++) {
                CAPTURE(before, x0, x3);
                const auto run = [&](u64 pc) {
                    phone.jit->SetRegister(0, x0);
                    phone.jit->SetRegister(1, 2);
                    phone.jit->SetRegister(2, 9);
                    phone.jit->SetRegister(3, x3);
                    phone.jit->SetRegister(4, 7);
                    phone.jit->SetPstate(before);
                    phone.Run(pc);
                    return phone.jit->GetRegister(2);
                };
                CHECK(run(kCode) == (x0 == 2 && x3 == 7));
                CHECK(run(kCode + 8 * 4) == (x0 == 2 ? 9 : x0 < 2));
                CHECK(run(kCode + 14 * 4) == (x0 == 2));
            }
        }
    }
}

TEST_CASE("x86Sim: flags that an outlined piece with a frame returns", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {
        0x94000008,  // bl f
        0x9A9F17E2,  // cset x2, eq
        kCmpX5X5, kSvc,
        0x94000009,  // bl g
        0x9A9F17E2,  // cset x2, eq
        kCmpX5X5, kSvc,
        0xAA1E03E9,  // f: mov x9, x30: the memory of these tests doesn't keep what is stored
        0xEB01001F,  // cmp x0, x1
        0xA8C17BFD,  // ldp x29, x30, [sp], #16
        0xAA0903FE,  // mov x30, x9
        0xD65F03C0,  // ret
        0xAA1E03E9,  // g: mov x9, x30
        0xEB01001F,  // cmp x0, x1
        0x14000001,  // b +4: the frame is restored in the next block
        0xA8C17BFD,  // ldp x29, x30, [sp], #16
        0xAA0903FE,  // mov x30, x9
        0xD65F03C0,  // ret
    };
    phone.Start();
    for (const u64 entry : {0, 4}) {
        for (u64 x0 = 1; x0 < 4; x0++) {
            CAPTURE(entry, x0);
            phone.jit->SetRegister(0, x0);
            phone.jit->SetRegister(1, 2);
            phone.jit->SetSP(0x20000);
            phone.jit->SetPstate(x0 == 2 ? 0 : 0x40000000);
            phone.Run(kCode + entry * 4);
            CHECK(phone.jit->GetRegister(2) == (x0 == 2));
        }
    }
}

TEST_CASE("x86Sim: a compare before an early return is stored only where a caller may read it", "[a64][x86sim]") {
    for (const bool checked : {false, true}) {
        Phone phone;
        phone.env.code = {
            0x94000002,  // bl f
            kSvc,
            0xF100041F,  // f: cmp x0, #1, as swift_retain begins
            0x5400006B,  // b.lt +12
            0xF9400001,  // ldr x1, [x0]
            0xF100003F,  // cmp x1, #0
            0xD65F03C0,  // ret
        };
        if (checked) {
            phone.conf.no_flags_returned[0] = {kCode, kCode + phone.env.code.size() * 4};
        }
        phone.Start();
        phone.jit->SetRegister(0, 0);
        phone.jit->SetPstate(0x30000000);
        phone.Run(kCode);
        CAPTURE(checked);
        CHECK(phone.env.accesses.empty());
        CHECK(phone.jit->GetPstate() == (checked ? 0x30000000 : Compare(0, 1) << 28));
    }
}

TEST_CASE("x86Sim: mrs nzcv after msr nzcv has the four flags only", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {0xD51B4209, 0xD53B4200, kSvc};  // msr nzcv, x9; mrs x0, nzcv
    phone.Start();
    phone.jit->SetRegister(9, 0x5000130C);
    phone.Run(kCode);
    CHECK(phone.jit->GetRegister(0) == 0x50000000);
}

TEST_CASE("x86Sim: rbit, alone and with the clz of its result", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {
        0xDAC00001,              // rbit x1, x0
        0x5AC00002,              // rbit w2, w0
        0xDAC00003, 0xDAC01063,  // rbit x3, x0; clz x3, x3
        0x5AC00004, 0x5AC01084,  // rbit w4, w0; clz w4, w4
        0xDAC00005, 0xDAC010A6,  // rbit x5, x0; clz x6, x5
        kSvc,
    };
    phone.Start();
    for (const u64 x : {u64(0), u64(1), u64(1) << 63, u64(1) << 32, u64(0x0123'4567'89AB'CDEF), ~u64(0), u64(0xFFFF'0000'0000'0000)}) {
        CAPTURE(x);
        phone.jit->SetRegister(0, x);
        phone.Run(kCode);
        const auto reversed = [&](int bits) {
            u64 r = 0;
            for (int i = 0; i < bits; i++) {
                r |= (x >> i & 1) << (bits - 1 - i);
            }
            return r;
        };
        const auto trailing = [&](int bits) {
            int n = 0;
            while (n < bits && !(x >> n & 1)) {
                n++;
            }
            return static_cast<u64>(n);
        };
        CHECK(phone.jit->GetRegister(1) == reversed(64));
        CHECK(phone.jit->GetRegister(2) == reversed(32));
        CHECK(phone.jit->GetRegister(3) == trailing(64));
        CHECK(phone.jit->GetRegister(4) == trailing(32));
        CHECK(phone.jit->GetRegister(5) == reversed(64));
        CHECK(phone.jit->GetRegister(6) == trailing(64));
    }
}

TEST_CASE("x86Sim: a block translated after much code without rarely run parts can be saved", "[a64][x86sim]") {
    // A link's stub lies in a page for rarely run code, and a saved image keeps its distance in 24 bits. Blocks that only
    // compute and return have no such part, so after 8 MB of them the page of the first link was far behind the next one.
    constexpr u32 kB2 = 0x14000002, kRet = 0xD65F03C0;
    constexpr size_t kBlock = 256, kBlocks = 16000;
    Phone phone;
    auto& code = phone.env.code;
    code = {kB2, kSvc, kSvc, kSvc};  // b to the next svc: a link
    const u64 stop = kCode + 8;
    for (size_t b = 0; b < kBlocks; b++) {
        for (size_t i = 0; i + 1 < kBlock; i++) {
            code.push_back(i & 1 ? 0x93C10421 : 0x91000021 | static_cast<u32>((b * 7 + i) & 0xFFF) << 10);  // ror x1, x1, #1; add x1, x1, #imm
        }
        code.push_back(kRet);
    }
    const u64 last = kCode + code.size() * 4;
    code.insert(code.end(), {kB2, kSvc, kSvc});
    phone.conf.code_cache_size = 256 << 20;
    phone.Start();
    phone.Run(kCode);
    const u64 begin = A64::Jit::ChunkCodeEnd(*phone.shared);
    size_t b = 0;
    for (; b < kBlocks && A64::Jit::ChunkCodeEnd(*phone.shared) - begin < (u64{12} << 20); b++) {
        phone.jit->SetRegister(30, stop);
        phone.Run(kCode + 16 + b * kBlock * 4);
    }
    REQUIRE(b < kBlocks);
    phone.Run(last);
    static const u8 uuid[16]{1};
    const char* const path = "x86sim_codegen_cold.bin";
    CHECK(A64::Jit::SavePersistentCache(*phone.shared, path, uuid, 1, kCode, kCode + code.size() * 4) > 0);
    std::remove(path);
}

// From itsnahuel's x86sim/x86sim#913, with a process's own saved translations added: a block keeps "nobody reads these flags"
// only as long as the code its look-ahead read stays.
TEST_CASE("x86Sim: code that a block of the image looked at for its flags changes", "[a64][x86sim]") {
    // caller: cmp x1, x2; b callee.   callee: cmp x5, x5, then changed to a nop; cset x0, eq; svc
    static constexpr u32 kFar = 0x4000 / 4;
    enum class From { Live, Image, Own };
    const std::string file = "x86sim_codegen_image." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const auto run = [&](From from, u32 caller, u32 callee) {
        const auto program = [&](Phone& phone) {
            phone.env.code.assign(2 * kFar, kSvc);
            phone.env.code[caller] = 0xEB02003F;
            phone.env.code[caller + 1] = 0x14000000 | ((callee - caller - 1) & 0x03FF'FFFF);
            phone.env.code[callee] = kCmpX5X5;
            phone.env.code[callee + 1] = 0x9A9F17E0;
            phone.Start();
        };
        const u64 lo = kCode, hi = kCode + 2 * kFar * 4;
        if (from != From::Live) {
            Phone builder;
            program(builder);
            builder.jit->Pretranslate(kCode + caller * 4);
            REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) != 0);
        }
        Phone phone;
        program(phone);
        if (from != From::Live) {
            REQUIRE(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, from == From::Image) == 1);  // the caller; a block with a svc is not saved
        }
        std::remove(file.c_str());
        phone.jit->SetRegister(1, 1);
        phone.jit->SetRegister(2, 2);
        phone.Run(kCode + caller * 4);
        REQUIRE(phone.jit->GetRegister(0) == 1);  // x5 == x5
        phone.env.code[callee] = 0xD503201F;
        phone.jit->InvalidateCacheRange(kCode + callee * 4, 4);
        phone.Run(kCode + caller * 4);
        return phone.jit->GetRegister(0);  // x1 != x2: 0
    };
    for (const From from : {From::Live, From::Image, From::Own}) {
        for (const auto& [caller, callee] : {std::pair<u32, u32>{0, 16}, {0, kFar}, {16, 0}}) {
            CAPTURE(static_cast<int>(from), caller, callee);
            CHECK(run(from, caller, callee) == 0);
        }
    }
}

// An image keeps no guest length of a block and takes it to reach 4 KB: of a longer one, a change behind that would be missed.
TEST_CASE("x86Sim: a block longer than 4 KB is not saved", "[a64][x86sim]") {
    static constexpr u32 kLong = 0x4000 / 4;
    const std::string file = "x86sim_codegen_long." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    for (const bool image : {true, false}) {
        for (const u32 length : {1024, 1025, 1600}) {  // with the branch at its end
            CAPTURE(image, length);
            const auto program = [&](Phone& phone) {
                phone.env.code.assign(2 * kLong, kSvc);
                phone.env.code[0] = 0x14000001;  // b #4: a short block, so that there is one to save
                std::fill_n(phone.env.code.begin() + kLong, length - 1, 0x91000400);  // add x0, x0, #1
                phone.env.code[kLong + length - 1] = 0x14000001;
                phone.Start();
            };
            const u64 lo = kCode, hi = kCode + 2 * kLong * 4, at = kCode + kLong * 4;
            Phone builder, phone;
            program(builder);
            builder.jit->Pretranslate(kCode);
            builder.jit->Pretranslate(at);
            REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) != 0);
            program(phone);
            CHECK(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, image) == (length == 1024 ? 2 : 1));
            std::remove(file.c_str());
            phone.jit->SetRegister(0, 0);
            phone.Run(at);
            REQUIRE(phone.jit->GetRegister(0) == length - 1);
            phone.env.code[kLong + length - 2] += 1 << 10;
            phone.jit->InvalidateCacheRange(at + (length - 2) * 4, 4);
            phone.jit->SetRegister(0, 0);
            phone.Run(at);
            CHECK(phone.jit->GetRegister(0) == length);
        }
    }
}

TEST_CASE("x86Sim: a block that drops the tags of its addresses is in the image", "[a64][x86sim]") {
    // It called fallbacks that exist only where a process needed them, so it was left out, and every process made its own after eight
    // faults: 550 blocks of the Objective-C runtime in each process of a retail phone.
    const std::string file = "x86sim_codegen_tags." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const u64 lo = kCode, hi = kCode + 0x100;
    const auto program = [](Phone& phone) {
        // ldr x5, [x6]; ldr q3, [x6]; str x5, [x6, #16]; b; add x7, x7, #1; b; svc
        phone.env.code = {0xF94000C5, 0x3DC000C3, 0xF90008C5, 0x14000001, 0x910004E7, 0x14000001, kSvc};
        phone.Start();
    };
    alignas(16) std::array<u64, 4> memory{0x1122334455667788, 0x99AABBCCDDEEFF00, 0, 0};
    const auto run = [&](Phone& phone, u64 tag, bool faults = false) {
        memory[2] = 0;
        phone.jit->SetRegister(6, reinterpret_cast<u64>(memory.data()) | tag << 56);
        phone.jit->SetRegister(7, 0);
        phone.Run(kCode);
        if (faults) {
            return;  // (Env answers such an access with a number of its own)
        }
        CHECK(phone.jit->GetRegister(5) == memory[0]);
        CHECK(phone.jit->GetVector(3) == A64::Vector{memory[0], memory[1]});
        CHECK(memory[2] == memory[0]);
        CHECK(phone.jit->GetRegister(7) == 1);
    };
    const auto blocks_checked = [](Phone& phone) { return A64::Jit::GetMemoryReport(*phone.shared).find(" 1 blocks checked") != std::string::npos; };
    for (const bool from_the_start : {false, true}) {
        for (const bool image : {false, true}) {
            CAPTURE(from_the_start, image);
            A64::Jit::SetTaggedCode(from_the_start ? lo : 0, from_the_start ? hi : 0);
            Phone first;
            program(first);
            for (int i = 0; i < 12; i++) {
                run(first, 0x5A, !from_the_start);
            }
            A64::Jit::SetTaggedCode(0, 0);
            CHECK(blocks_checked(first) == !from_the_start);
            REQUIRE(A64::Jit::SavePersistentCache(*first.shared, file, uuid.data(), 1, lo, hi) != 0);
            Phone second;
            program(second);
            CHECK(A64::Jit::LoadPersistentCache(*second.shared, file, uuid.data(), 1, lo, hi, image) == 2);
            std::remove(file.c_str());
            for (int i = 0; i < 12; i++) {
                run(second, 0x5A);
                run(second, 0);
            }
            CHECK(!blocks_checked(second));
        }
    }
}

TEST_CASE("x86Sim: the list of an image's blocks is in the order of their code", "[a64][x86sim]") {
    const std::vector<u32> words{72, 0, 40, 104, 8, 56, 88, 24, 16, 64};  // the order they first run in
    const std::string file = "x86sim_codegen_order." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    Phone phone;
    phone.env.code.assign(128, 0xD65F03C0);  // ret
    phone.env.code[127] = kSvc;
    phone.Start();
    for (const u32 w : words) {
        phone.jit->SetRegister(30, kCode + 127 * 4);
        phone.Run(kCode + w * 4);
    }
    REQUIRE(A64::Jit::SavePersistentCache(*phone.shared, file, uuid.data(), 1, kCode, kCode + 127 * 4) != 0);
    const auto list = A64::Jit::ReadPersistentDescriptors(file, uuid.data(), 0);
    std::remove(file.c_str());
    std::vector<u32> got;
    for (const u64 d : list) {
        got.push_back(static_cast<u32>((A64::LocationDescriptor{IR::LocationDescriptor{d}}.PC() - kCode) / 4));
    }
    CHECK(got == words);
}

TEST_CASE("x86Sim: the image has each of its blocks, on any page, and no others", "[a64][x86sim]") {
    static constexpr u32 kPage = 0x1000 / 4;
    // the first and last word of a page, several on one, empty pages between them; then what the image lacks: before, between and
    // behind its blocks on a page, on an empty page and behind the last one
    const std::vector<u32> has{8, 24, kPage - 2, 3 * kPage, 3 * kPage + 4, 4 * kPage - 2, 7 * kPage + 16};
    const std::vector<u32> lacks{0, 16, 40, 2 * kPage, 3 * kPage + 2, 7 * kPage, 7 * kPage + 32, 9 * kPage};
    const std::string file = "x86sim_codegen_pages." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const u64 lo = kCode, hi = kCode + 10 * kPage * 4, stop = hi - 4;
    const auto start = [&](Phone& phone) {
        phone.env.code.assign(10 * kPage, kSvc);
        for (const auto& words : {has, lacks}) {
            for (const u32 w : words) {
                phone.env.code[w] = 0x91000400;  // add x0, x0, #1
                phone.env.code[w + 1] = 0xD65F03C0;
            }
        }
        phone.Start();
    };
    {
        Phone builder;
        start(builder);
        for (const u32 w : has) {
            builder.jit->Pretranslate(kCode + w * 4);
        }
        REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) != 0);
    }
    Phone phone;
    start(phone);
    REQUIRE(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, true) == has.size());
    std::remove(file.c_str());
    for (const auto& words : {has, lacks}) {
        for (const u32 w : words) {
            CAPTURE(w);
            phone.jit->SetRegister(0, w);
            phone.jit->SetRegister(30, stop);
            phone.Run(kCode + w * 4);
            CHECK(phone.jit->GetRegister(0) == w + 1);
        }
    }
    const auto pcs = [](std::vector<u64> descriptors) {
        for (u64& d : descriptors) {
            d &= (u64{1} << 56) - 1;
        }
        std::sort(descriptors.begin(), descriptors.end());
        return descriptors;
    };
    std::vector<u64> want;
    for (const u32 w : has) {
        want.push_back(kCode + w * 4);
    }
    CHECK(pcs(A64::Jit::GetUsedImageDescriptors(*phone.shared, lo, hi)) == want);
    const auto live = pcs(A64::Jit::GetDynamicDescriptors(*phone.shared, lo, hi));
    for (const u32 w : lacks) {
        CAPTURE(w);
        CHECK(std::binary_search(live.begin(), live.end(), kCode + w * 4));
    }
    for (const u64 pc : want) {
        CHECK(!std::binary_search(live.begin(), live.end(), pc));
    }
}

// Each process makes the fallbacks of the image's accesses at their first fault, or one that others are forked from makes them all
// at once (Jit::MakeImageFallbacks): the accesses give the same after either.
TEST_CASE("x86Sim: the fallbacks of an image's accesses, made one by one or all at once", "[a64][x86sim]") {
    const std::vector<u32> accesses{0xF9400022, 0xF9000022, 0x39400022, 0x3D800020, 0xB9400C23};  // ldr, str x2; ldrb w2; str q0; ldr w3, [x1, #12]
    const std::string file = "x86sim_codegen_fallbacks." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const u64 lo = kCode, hi = kCode + 64 * 4;
    const auto start = [&](Phone& phone) {
        phone.env.code.assign(64, kSvc);
        for (size_t i = 0; i < accesses.size(); i++) {
            phone.env.code[i * 4] = accesses[i];
            phone.env.code[i * 4 + 1] = 0xD65F03C0;
        }
        phone.Start();
    };
    {
        Phone builder;
        start(builder);
        CHECK(A64::Jit::MakeImageFallbacks(*builder.shared) == 0);  // no image
        for (size_t i = 0; i < accesses.size(); i++) {
            builder.jit->Pretranslate(kCode + i * 16);
        }
        REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) != 0);
    }
    for (const bool at_once : {false, true}) {
        CAPTURE(at_once);
        Phone phone;
        start(phone);
        REQUIRE(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, true) == accesses.size());
        if (at_once) {
            CHECK(A64::Jit::MakeImageFallbacks(*phone.shared) == accesses.size());
        }
        for (size_t i = 0; i < accesses.size(); i++) {
            CAPTURE(i);
            phone.jit->SetRegister(1, 0x100000);
            phone.jit->SetRegister(2, 0x1234);
            phone.jit->SetRegister(30, hi - 4);
            phone.Run(kCode + i * 16);
            REQUIRE(phone.env.accesses.size() == 1);
            CHECK(phone.env.accesses[0].address == (i == 4 ? 0x10000C : 0x100000));
            CHECK(phone.env.written.size() == (i == 1 || i == 3 ? 1 : 0));
            if (i == 0) CHECK(phone.jit->GetRegister(2) == Env::At(0x100000));
            if (i == 1) CHECK(phone.env.written[0][0] == 0x1234);
            if (i == 2) CHECK(phone.jit->GetRegister(2) == static_cast<u8>(Env::At(0x100000)));
            if (i == 4) CHECK(phone.jit->GetRegister(3) == static_cast<u32>(Env::At(0x10000C)));
        }
        if (at_once) {
            CHECK(A64::Jit::MakeImageFallbacks(*phone.shared) == 0);
        }
    }
    std::remove(file.c_str());
}

// What a call returns to comes right behind it in the image, but has a jump of its own to it (A64EmitX64::JoinFinalJump): the blocks before
// one that is translated again, as its access faulted eight times, are not.
TEST_CASE("x86Sim: a block of the image that is translated again leaves those before it alone", "[a64][x86sim]") {
    static constexpr u32 kCallee = 32;
    const std::vector<u32> starts{0, 2, 3, 4, 5, 6, 7, kCallee};
    const std::string file = "x86sim_codegen_again." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const u64 lo = kCode, hi = kCode + 64 * 4;
    const auto start = [&](Phone& phone) {
        phone.env.code.assign(64, kSvc);
        phone.env.code[0] = 0xAA1E03F3;  // mov x19, x30
        for (u32 w = 1; w < 7; w++) {
            phone.env.code[w] = 0x94000000 | (kCallee - w);  // bl
        }
        phone.env.code[7] = 0xF9400022;  // ldr x2, [x1]
        phone.env.code[8] = 0xD65F0260;  // ret x19
        phone.env.code[kCallee] = 0x91000400;  // add x0, x0, #1
        phone.env.code[kCallee + 1] = 0xD65F03C0;
        phone.Start();
    };
    {
        Phone builder;
        start(builder);
        for (const u32 w : starts) {
            builder.jit->Pretranslate(kCode + w * 4);
        }
        REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) != 0);
    }
    Phone phone;
    start(phone);
    REQUIRE(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, true) == starts.size());
    std::remove(file.c_str());
    for (u64 run = 1; run <= 12; run++) {
        CAPTURE(run);
        phone.jit->SetRegister(0, 0);
        phone.jit->SetRegister(1, 0x100000);
        phone.jit->SetRegister(30, hi - 4);
        phone.Run(kCode);
        CHECK(phone.jit->GetRegister(0) == 6);
        CHECK(phone.jit->GetRegister(2) == Env::At(0x100000));
    }
    std::vector<u64> live;
    for (const u64 d : A64::Jit::GetDynamicDescriptors(*phone.shared, lo, hi)) {
        live.push_back(((d & ((u64{1} << 56) - 1)) - kCode) / 4);
    }
    CHECK(A64::Jit::GetSharedStats(*phone.shared).checked_retranslations == 1);
    for (const u32 w : {0, 2, 3, 4, 5, 6}) {
        CAPTURE(w);
        CHECK(std::count(live.begin(), live.end(), w) == 0);
    }
}

// A loop has other guest registers in host registers than the code around it (LoopMap). Each access faults: its callback has to see
// them all, and after eight the loop is translated again without.
TEST_CASE("x86Sim: a loop with a register map of its own, in which every access faults", "[a64][x86sim]") {
    enum class From { Live, Image, Own };
    const std::string file = "x86sim_codegen_loop." + std::to_string(getpid());
    const std::array<u8, 16> uuid{};
    const u64 lo = kCode, hi = kCode + 0x1000;
    // 1: ldr x22, [x21], #8; add x23, x23, x22; cbz x23, 2f; eor x15, x15, x23; str x15, [x25], #8; add v20.2d, v20.2d, v21.2d;
    //    subs x26, x26, #1; b.ne 1b; 2: svc
    const std::vector<u32> code{0xF84086B6, 0x8B1602F7, 0xB40000D7, 0xCA1701EF, 0xF800872F, 0x4EF58694, 0xF100075A, 0x54FFFF21, kSvc};
    for (const From from : {From::Live, From::Image, From::Own}) {
        CAPTURE(static_cast<int>(from));
        const auto program = [&](Phone& phone) {
            phone.env.code = code;
            phone.Start();
        };
        if (from != From::Live) {
            Phone builder;
            program(builder);
            std::vector<u64> next{kCode};
            for (size_t i = 0; i < next.size(); i++) {
                std::vector<u64> successors;
                builder.jit->PretranslateCollect(next[i], successors);
                for (const u64 s : successors) {
                    if (std::find(next.begin(), next.end(), s) == next.end()) {
                        next.push_back(s);
                    }
                }
            }
            REQUIRE(A64::Jit::SavePersistentCache(*builder.shared, file, uuid.data(), 1, lo, hi) >= 2);
            // They come with the block that goes into the loop, not one by one, as from the list of an image's blocks
            Phone again;
            program(again);
            size_t in_loop = 0;
            for (const u64 d : A64::Jit::ReadPersistentDescriptors(file, uuid.data(), 0)) {
                if (A64::LocationDescriptor{IR::LocationDescriptor{d}}.LoopHead()) {
                    again.jit->Pretranslate(d);
                    in_loop++;
                }
            }
            CHECK(in_loop == 2);
            CHECK(A64::Jit::GetSharedStats(*again.shared).blocks == 0);
        }
        Phone phone;
        program(phone);
        if (from != From::Live) {
            REQUIRE(A64::Jit::LoadPersistentCache(*phone.shared, file, uuid.data(), 1, lo, hi, from == From::Image) >= 2);
        }
        std::remove(file.c_str());
        for (const u64 stop_at : {u64{0}, u64{3}}) {  // of the turns: leaves in the middle
            std::array<u64, 32> r;
            for (u64 i = 0; i < 32; i++) {
                r[i] = 0x1000 * (i + 1);
            }
            r[26] = 7;
            A64::Vector v20{1, 2};
            const A64::Vector v21{3, 5};
            if (stop_at != 0) {
                r[23] = 0;
                for (u64 t = 0; t < stop_at; t++) {
                    r[23] -= Env::At(r[21] + 8 * t);
                }
            }
            for (size_t i = 0; i < 31; i++) {
                phone.jit->SetRegister(i, r[i]);
            }
            phone.jit->SetSP(r[31]);
            phone.jit->SetVector(20, v20);
            phone.jit->SetVector(21, v21);
            phone.Run(kCode);
            size_t access = 0;
            const auto seen = [&](size_t base) {
                REQUIRE(access < phone.env.accesses.size());
                const Access& a = phone.env.accesses[access++];
                CHECK(a.address == r[base]);
                for (size_t i = 0; i < 32; i++) {
                    CAPTURE(access, i);
                    CHECK((i == base || a.regs[i] == r[i]));
                }
            };
            for (;;) {
                seen(21);
                r[22] = Env::At(r[21]);
                r[21] += 8;
                r[23] += r[22];
                if (r[23] == 0) {
                    break;
                }
                r[15] ^= r[23];
                seen(25);
                r[25] += 8;
                v20 = {v20[0] + v21[0], v20[1] + v21[1]};
                if (--r[26] == 0) {
                    break;
                }
            }
            CHECK(access == phone.env.accesses.size());
            CHECK(phone.env.Registers() == r);
            CHECK(phone.jit->GetVector(20) == v20);
        }
    }
}

// Where accesses of a block have faulted often, it is translated again with a check of their addresses, which needs a register more.
TEST_CASE("x86Sim: an exclusive store in a block with address checks", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {0xF94000C5, 0x08187F4D, kSvc};  // ldr x5, [x6]; stxrb w24, w13, [x26]; svc
    phone.Start();
    std::array<u64, 32> r;
    for (u64 i = 0; i < 32; i++) {
        r[i] = 0x0102'0304'0000'0000 * (i + 1);
    }
    for (int run = 0; run < 12; run++) {
        for (size_t i = 0; i < 31; i++) {
            phone.jit->SetRegister(i, r[i]);
        }
        phone.jit->SetSP(r[31]);
        phone.Run(kCode);
        r[5] = Env::At(r[6]);
        r[24] = 1;  // nothing was reserved
        CAPTURE(run);
        CHECK(phone.env.Registers() == r);
    }
}

// A W register's value is loaded from the 64 bits of its X register's place, and may be taken from there again, but not once it is
// used as the X register that a write of a W register makes of it.
TEST_CASE("x86Sim: a W register without a host register, written to another and compared as that one's X", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {0x2A0303F3, 0xEB13003F, 0xB7000063, 0x9A9F27E5, kSvc, 0x9A9F27E5, kSvc};  // mov w19, w3; cmp x1, x19; tbnz x3, #32, 1f; cset x5, lo; svc; 1: the same
    phone.Start();
    phone.jit->SetRegister(1, 206);
    phone.jit->SetRegister(3, 0x1'0000'00CE);
    phone.Run(kCode);
    CHECK(phone.jit->GetRegister(19) == 206);
    CHECK(phone.jit->GetRegister(5) == 0);
}

// As Swift ends a step of its walk over a dictionary's bitmap: the add to x28, which has no host register, is done in memory and sets
// the host flags, and the branch is of x23, not of its result
TEST_CASE("x86Sim: a zero test after an add to a register in memory", "[a64][x86sim]") {
    Phone phone;
    phone.env.code = {
        0xD10006E8,  // sub x8, x23, #1
        0x8A170117,  // and x23, x8, x23
        0x9100079C,  // add x28, x28, #1
        0xB5000077,  // cbnz x23, +12
        0xD2800024,  // mov x4, #1
        kSvc,
        0xD2800004,  // mov x4, #0
        kSvc,
    };
    phone.Start();
    for (const u64 bits : {1, 3, 8, 12}) {
        for (const u64 count : {u64{0}, u64{5}, ~u64{0}}) {
            phone.jit->SetRegister(23, bits);
            phone.jit->SetRegister(28, count);
            phone.Run(kCode);
            INFO("bits " << bits << " count " << count);
            CHECK(phone.jit->GetRegister(23) == (bits & (bits - 1)));
            CHECK(phone.jit->GetRegister(28) == count + 1);
            CHECK(phone.jit->GetRegister(4) == static_cast<u64>((bits & (bits - 1)) == 0));
        }
    }
}
