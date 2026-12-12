/* x86Sim: differential codegen test (dynarmic_x86sim_diff).
 *
 * Runs random A64 instruction sequences with x86Sim's configuration (unchecked identity fastmem, pinned guest
 * registers, the global monitor ignored, no cycle counting) and prints one hash of the final guest state per case.
 * Two builds of dynarmic (before and after a backend change) that print the same hashes for the same case file
 * translate those cases the same way; a differing case is shown in full with `run FILE --case N --dump`.
 *
 *   dynarmic_x86sim_diff gen SEED COUNT FILE         write COUNT random cases (FOCUS=SUBS_imm,CSEL,...: mostly these)
 *   dynarmic_x86sim_diff run FILE [options]          one "case hash" line per case
 *     --interp N     interpret a block its first N runs (UserConfig::interpret_threshold; default 0: JIT only)
 *     --pin LIST     pinned guest registers (default 32,0,8 as libarm64jit; "none": no pinning)
 *     --disasm       print the host code of each case's blocks
 *   dynarmic_x86sim_diff one FILE HEX...             write one sandbox case of these instructions
 *     --case N       only case N;  --from N: cases N and later;  --dump: print the final state instead of its hash
 * A case that crashes the process (an access no fastmem fallback covers, as LSE atomics on an unmapped address) ends
 * the run: tests/A64/x86sim_diff.sh goes on after it and records it as "crash".
 *
 * Half the cases have every register (and SP) pointing into a sandbox mapped at a fixed address, some of them with
 * a top-byte tag, so loads and stores go through fastmem (and its fault path) like a guest's; the other half have
 * random registers, whose accesses mostly fault into the callbacks. The callbacks read and write the same sandbox
 * (other addresses: a pattern on read, a log on write). A case ends at `svc #0` after its instructions (and at any
 * fetch outside them); one that does not end within 200 ms is reported as "timeout".
 */

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

#include <mcl/stdint.hpp>

#include "../fuzz_util.h"
#include "../rand_int.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

using namespace Dynarmic;

namespace {

constexpr u64 kSandbox = 0x0000'0123'0000'0000ull;
constexpr u64 kSandboxSize = 4ull << 20;
constexpr u32 kSvcEnd = 0xD4000001;  // svc #0

struct Case {
    u64 pc, sp;
    u32 pstate, fpcr, n;
    u32 insns[32];
    u64 regs[31];
    u64 vecs[32][2];
    u64 mem_seed;
};

u64 Mix(u64 h, u64 v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    return h ^ (h >> 29);
}

u8* g_sandbox;
std::vector<u8> g_pristine;

void FillSandbox(u64 seed) {
    std::mt19937_64 r{seed};
    for (size_t i = 0; i < kSandboxSize; i += 8) {
        const u64 v = r();
        std::memcpy(&g_pristine[i], &v, 8);
    }
}

class Env final : public A64::UserCallbacks {
public:
    A64::Jit* jit = nullptr;
    const Case* c = nullptr;
    std::map<u64, u8> outside;  // callback writes outside the sandbox
    std::vector<std::string> events;

    static u64 Strip(u64 a) { return a & 0x00FF'FFFF'FFFF'FFFFull; }
    u8* Inside(u64 a, size_t n) {
        a = Strip(a);
        if (a >= kSandbox && a + n <= kSandbox + kSandboxSize) {
            return g_sandbox + (a - kSandbox);
        }
        return nullptr;
    }
    template<typename T>
    T Read(u64 a) {
        if (u8* p = Inside(a, sizeof(T))) {
            T v;
            std::memcpy(&v, p, sizeof(T));
            return v;
        }
        T v{};
        u8 b[sizeof(T)];
        for (size_t i = 0; i < sizeof(T); i++) {
            auto it = outside.find(a + i);
            b[i] = it != outside.end() ? it->second : u8((a + i) * 0x9d);
        }
        std::memcpy(&v, b, sizeof(T));
        return v;
    }
    template<typename T>
    void Write(u64 a, T v) {
        if (u8* p = Inside(a, sizeof(T))) {
            std::memcpy(p, &v, sizeof(T));
            return;
        }
        u8 b[sizeof(T)];
        std::memcpy(b, &v, sizeof(T));
        for (size_t i = 0; i < sizeof(T); i++) {
            outside[a + i] = b[i];
        }
    }

    std::optional<u32> MemoryReadCode(u64 vaddr) override {
        if (vaddr >= c->pc && vaddr < c->pc + 4 * c->n) {
            return c->insns[(vaddr - c->pc) / 4];
        }
        return kSvcEnd;
    }
    u8 MemoryRead8(u64 a) override { return Read<u8>(a); }
    u16 MemoryRead16(u64 a) override { return Read<u16>(a); }
    u32 MemoryRead32(u64 a) override { return Read<u32>(a); }
    u64 MemoryRead64(u64 a) override { return Read<u64>(a); }
    A64::Vector MemoryRead128(u64 a) override { return Read<A64::Vector>(a); }
    void MemoryWrite8(u64 a, u8 v) override { Write(a, v); }
    void MemoryWrite16(u64 a, u16 v) override { Write(a, v); }
    void MemoryWrite32(u64 a, u32 v) override { Write(a, v); }
    void MemoryWrite64(u64 a, u64 v) override { Write(a, v); }
    void MemoryWrite128(u64 a, A64::Vector v) override { Write(a, v); }
    template<typename T>
    bool Excl(u64 a, T v, T expected) {
        if (Read<T>(a) != expected) {
            return false;
        }
        Write(a, v);
        return true;
    }
    bool MemoryWriteExclusive8(u64 a, u8 v, u8 e) override { return Excl(a, v, e); }
    bool MemoryWriteExclusive16(u64 a, u16 v, u16 e) override { return Excl(a, v, e); }
    bool MemoryWriteExclusive32(u64 a, u32 v, u32 e) override { return Excl(a, v, e); }
    bool MemoryWriteExclusive64(u64 a, u64 v, u64 e) override { return Excl(a, v, e); }
    bool MemoryWriteExclusive128(u64 a, A64::Vector v, A64::Vector e) override { return Excl(a, v, e); }

    void InterpreterFallback(u64 pc, size_t n) override {
        events.push_back("fallback " + std::to_string(pc) + " " + std::to_string(n));
        jit->HaltExecution();
    }
    void CallSVC(u32 swi) override {
        events.push_back("svc " + std::to_string(swi));
        jit->HaltExecution();
    }
    void ExceptionRaised(u64 pc, A64::Exception e) override {
        events.push_back("exception " + std::to_string(pc) + " " + std::to_string(int(e)));
        jit->HaltExecution();
    }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 1'000'000'000; }
    u64 GetCNTPCT() override { return 0x123456789; }
};

bool ShouldTestInst(u32 instruction, u64 pc) {
    const A64::LocationDescriptor location{pc, {}};
    IR::Block block{location};
    A64::TranslateSingleInstruction(block, location, instruction);
    if (auto terminal = block.GetTerminal(); boost::get<IR::Term::Interpret>(&terminal)) {
        return false;
    }
    for (const auto& ir_inst : block) {
        switch (ir_inst.GetOpcode()) {
        case IR::Opcode::A64ExceptionRaised:
        case IR::Opcode::A64CallSupervisor:
        case IR::Opcode::A64DataCacheOperationRaised:
        case IR::Opcode::A64InstructionCacheOperationRaised:
        case IR::Opcode::A64GetCNTPCT:
            return false;
        default:
            continue;
        }
    }
    return true;
}

// FOCUS (environment, comma-separated decoder names, e.g. SUBS_imm,CSEL,CBZ): 3 of 4 instructions are one of these
u32 GenInst(u64 pc) {
    static const std::vector<InstructionGenerator> focus = [] {
        std::vector<InstructionGenerator> g;
        const char* env = std::getenv("FOCUS");
        if (!env) {
            return g;
        }
        const std::string want = std::string(",") + env + ",";
        const std::vector<std::tuple<std::string, const char*>> list{
#define INST(fn, name, bitstring) {#fn, bitstring},
#include "dynarmic/frontend/A64/decoder/a64.inc"
#undef INST
        };
        for (const auto& [fn, bits] : list) {
            if (want.find("," + fn + ",") != std::string::npos) {
                g.emplace_back(bits);
            }
        }
        return g;
    }();
    if (!focus.empty() && RandInt(0, 3) != 0) {
        for (;;) {
            const u32 inst = focus[RandInt<size_t>(0, focus.size() - 1)].Generate();
            if (ShouldTestInst(inst, pc)) {
                return inst;
            }
        }
    }
    static const std::vector<InstructionGenerator> gens = [] {
        const std::vector<std::tuple<std::string, const char*>> list{
#define INST(fn, name, bitstring) {#fn, bitstring},
#include "dynarmic/frontend/A64/decoder/a64.inc"
#undef INST
        };
        std::vector<InstructionGenerator> g;
        for (const auto& [fn, bits] : list) {
            if (fn == "UnallocatedEncoding" || fn == "MSR_reg" || fn == "MSR_imm" || fn == "MRS") {
                continue;
            }
            g.emplace_back(bits);
        }
        return g;
    }();
    for (;;) {
        const u32 inst = gens[RandInt<size_t>(0, gens.size() - 1)].Generate();
        if (ShouldTestInst(inst, pc)) {
            return inst;
        }
    }
}

void Gen(u64 seed, size_t count, const char* path) {
    detail::g_rand_int_generator.seed(u32(seed));
    FILE* f = std::fopen(path, "wb");
    for (size_t k = 0; k < count; k++) {
        Case c{};
        c.n = RandInt<u32>(1, 24);
        c.pc = RandInt<u64>(0x1000, 0x7F'FFFF'0000) & ~u64(3);
        c.pstate = RandInt<u32>(0, 0xF) << 28;
        c.fpcr = RandInt(0, 3) == 0 ? RandomFpcr() : 0;
        const bool sandbox = k % 2 == 0;
        const auto addr = [&] {
            u64 a = kSandbox + (1ull << 20) + RandInt<u64>(0, (2ull << 20) - 1);
            if (RandInt(0, 3) != 0) {
                a &= ~u64(RandInt(0, 1) ? 15 : 7);
            }
            if (RandInt(0, 15) == 0) {
                a |= u64(RandInt<u32>(1, 255)) << 56;
            }
            return a;
        };
        for (auto& r : c.regs) {
            r = sandbox ? (RandInt(0, 7) == 0 ? RandInt<u64>(0, 64) : addr()) : RandInt<u64>(0, ~u64(0));
        }
        c.sp = sandbox ? (addr() & ~u64(15) & 0x00FF'FFFF'FFFF'FFFFull) : RandInt<u64>(0, ~u64(0));
        for (auto& v : c.vecs) {
            const Vector rv = RandomVector();
            v[0] = rv[0];
            v[1] = rv[1];
        }
        for (u32 i = 0; i < c.n; i++) {
            c.insns[i] = GenInst(c.pc + 4 * i);
        }
        c.insns[c.n++] = kSvcEnd;
        c.mem_seed = RandInt<u64>(0, ~u64(0));
        std::fwrite(&c, sizeof c, 1, f);
    }
    std::fclose(f);
}

int Run(const char* path, int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    size_t interp = 0;
    long only = -1;
    size_t from = 0;
    bool dump = false;
    bool disasm = false;
    std::array<s8, 4> pin{32, 0, 8, -1};
    for (int i = 0; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--interp") {
            interp = std::strtoul(argv[++i], nullptr, 0);
        } else if (a == "--case") {
            only = std::strtol(argv[++i], nullptr, 0);
        } else if (a == "--from") {
            from = std::strtoul(argv[++i], nullptr, 0);
        } else if (a == "--disasm") {
            disasm = true;
        } else if (a == "--dump") {
            dump = true;
        } else if (a == "--pin") {
            pin = {-1, -1, -1, -1};
            const std::string l = argv[++i];
            if (l != "none") {
                size_t j = 0;
                for (const char* q = l.c_str(); *q && j < 4;) {
                    pin[j++] = s8(std::atoi(q));
                    while (*q && *q != ',') q++;
                    if (*q == ',') q++;
                }
            }
        }
    }

    std::vector<Case> cases;
    {
        FILE* f = std::fopen(path, "rb");
        if (!f) {
            std::perror(path);
            return 1;
        }
        Case c;
        while (std::fread(&c, sizeof c, 1, f) == 1) {
            cases.push_back(c);
        }
        std::fclose(f);
    }

    void* m = mmap(reinterpret_cast<void*>(kSandbox), kSandboxSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (m != reinterpret_cast<void*>(kSandbox)) {
        std::perror("sandbox");
        return 1;
    }
    g_sandbox = static_cast<u8*>(m);
    g_pristine.resize(kSandboxSize);

    Env env;
    ExclusiveMonitor monitor{1};
    static u64 tpidr = 0x1111, tpidrro = 0x2222;
    A64::UserConfig conf{&env};
    conf.global_monitor = &monitor;
    conf.fastmem_pointer = 0;
    conf.fastmem_address_space_bits = 47;
    conf.silently_mirror_fastmem = false;
    conf.fastmem_exclusive_access = true;
    conf.fastmem_unchecked = true;
    conf.recompile_on_fastmem_failure = false;
    conf.recompile_on_exclusive_fastmem_failure = false;
    conf.unsafe_optimizations = true;
    conf.optimizations |= OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
    conf.enable_cycle_counting = false;
    conf.tpidr_el0 = &tpidr;
    conf.tpidrro_el0 = &tpidrro;
    conf.interpret_threshold = interp;
    conf.pinned_regs = pin;
    conf.code_cache_size = 64 << 20;
    A64::Jit jit{conf};
    env.jit = &jit;

    std::atomic<u64> running{~u64(0)};
    std::atomic<bool> done{false};
    std::thread watchdog{[&] {
        u64 last = ~u64(0);
        int same = 0;
        while (!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const u64 r = running.load();
            same = (r == last && r != ~u64(0)) ? same + 1 : 0;
            last = r;
            if (same >= 4) {
                jit.HaltExecution(HaltReason::UserDefined2);
                same = 0;
            }
        }
    }};

    for (size_t k = 0; k < cases.size(); k++) {
        if ((only >= 0 && size_t(only) != k) || k < from) {
            continue;
        }
        const Case& c = cases[k];
        env.c = &c;
        env.outside.clear();
        env.events.clear();
        FillSandbox(c.mem_seed);
        std::memcpy(g_sandbox, g_pristine.data(), kSandboxSize);
        std::array<u64, 31> regs;
        std::memcpy(regs.data(), c.regs, sizeof regs);
        std::array<A64::Vector, 32> vecs;
        for (size_t i = 0; i < 32; i++) {
            vecs[i] = {c.vecs[i][0], c.vecs[i][1]};
        }
        jit.ClearCache();
        jit.ClearExclusiveState();
        jit.SetRegisters(regs);
        jit.SetVectors(vecs);
        jit.SetSP(c.sp);
        jit.SetPC(c.pc);
        jit.SetPstate(c.pstate);
        jit.SetFpcr(c.fpcr);
        jit.SetFpsr(0);
        tpidr = 0x1111;
        running = k;
        const HaltReason hr = jit.Run();
        running = ~u64(0);
        if (disasm) {
            jit.DumpDisassembly();
        }
        if (Has(hr, HaltReason::UserDefined2)) {
            std::printf("%zu timeout\n", k);
            continue;
        }

        const auto r = jit.GetRegisters();
        const auto v = jit.GetVectors();
        if (dump) {
            std::printf("case %zu: pc %016llx n %u pstate %08x fpcr %08x\n", k, (unsigned long long)c.pc, c.n, c.pstate, c.fpcr);
            for (u32 i = 0; i < c.n; i++) {
                std::printf("  %016llx: %08x\n", (unsigned long long)(c.pc + 4 * i), c.insns[i]);
            }
            for (size_t i = 0; i < 31; i++) {
                std::printf("x%-2zu %016llx -> %016llx\n", i, (unsigned long long)c.regs[i], (unsigned long long)r[i]);
            }
            for (size_t i = 0; i < 32; i++) {
                std::printf("v%-2zu %016llx%016llx -> %016llx%016llx\n", i, (unsigned long long)c.vecs[i][1], (unsigned long long)c.vecs[i][0], (unsigned long long)v[i][1], (unsigned long long)v[i][0]);
            }
            std::printf("sp  %016llx -> %016llx\npc  -> %016llx\nnzcv -> %08x fpsr -> %08x fpcr -> %08x tpidr -> %llx\n",
                        (unsigned long long)c.sp, (unsigned long long)jit.GetSP(), (unsigned long long)jit.GetPC(),
                        jit.GetPstate(), jit.GetFpsr(), jit.GetFpcr(), (unsigned long long)tpidr);
            for (size_t i = 0; i < kSandboxSize; i++) {
                if (g_sandbox[i] != g_pristine[i]) {
                    std::printf("mem %016llx: %02x -> %02x\n", (unsigned long long)(kSandbox + i), g_pristine[i], g_sandbox[i]);
                }
            }
            for (const auto& [a, b] : env.outside) {
                std::printf("outside %016llx: %02x\n", (unsigned long long)a, b);
            }
            for (const auto& e : env.events) {
                std::printf("event %s\n", e.c_str());
            }
            continue;
        }
        u64 h = 0;
        for (u64 x : r) h = Mix(h, x);
        for (const auto& x : v) h = Mix(Mix(h, x[0]), x[1]);
        h = Mix(h, jit.GetSP());
        h = Mix(h, jit.GetPC());
        h = Mix(h, jit.GetPstate() & 0xF000'0000);
        h = Mix(h, jit.GetFpsr());
        h = Mix(h, jit.GetFpcr());
        h = Mix(h, tpidr);
        const u64* w = reinterpret_cast<const u64*>(g_sandbox);
        for (size_t i = 0; i < kSandboxSize / 8; i++) h = Mix(h, w[i]);
        for (const auto& [a, b] : env.outside) h = Mix(Mix(h, a), b);
        for (const auto& e : env.events) h = Mix(h, std::hash<std::string>{}(e));
        std::printf("%zu %016llx\n", k, (unsigned long long)h);
    }
    done = true;
    watchdog.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "size") {
        std::printf("%zu\n", sizeof(Case));
        return 0;
    }
    if (argc >= 5 && std::string(argv[1]) == "gen") {
        Gen(std::strtoull(argv[2], nullptr, 0), std::strtoull(argv[3], nullptr, 0), argv[4]);
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "one") {  // one FILE HEX...: a sandbox case of these instructions
        detail::g_rand_int_generator.seed(1);
        Case c{};
        c.pc = 0x10000;
        for (int i = 3; i < argc && c.n < 31; i++) {
            c.insns[c.n++] = u32(std::strtoul(argv[i], nullptr, 16));
        }
        c.insns[c.n++] = kSvcEnd;
        for (auto& r : c.regs) {
            r = kSandbox + (1ull << 20) + (RandInt<u64>(0, 1ull << 20) & ~u64(15));
        }
        c.sp = kSandbox + (2ull << 20);
        FILE* f = std::fopen(argv[2], "wb");
        std::fwrite(&c, sizeof c, 1, f);
        std::fclose(f);
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "run") {
        return Run(argv[2], argc - 3, argv + 3);
    }
    std::fprintf(stderr, "usage: %s gen SEED COUNT FILE | run FILE [--interp N] [--pin LIST|none] [--case N] [--dump]\n", argv[0]);
    return 2;
}
