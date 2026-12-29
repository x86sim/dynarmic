/* x86Sim: differential codegen test (dynarmic_x86sim_diff).
 *
 * Runs random A64 instruction sequences with x86Sim's configuration (unchecked identity fastmem, pinned guest
 * registers, the global monitor ignored, no cycle counting) and prints one hash of the final guest state per case.
 * Two builds of dynarmic (before and after a backend change) that print the same hashes for the same case file
 * translate those cases the same way; a differing case is shown in full with `run FILE --case N --dump`.
 *
 *   dynarmic_x86sim_diff gen SEED COUNT FILE         write COUNT random cases (FOCUS=SUBS_imm,CSEL,...: mostly these)
 *   dynarmic_x86sim_diff loops SEED COUNT FILE       ... in loops that go round a few times, with branches, exits and loops in
 *                                                    them (compare X86SIM_A64_LOOPS=0 with the default)
 *   dynarmic_x86sim_diff run FILE [options]          one "case hash" line per case
 *     --interp N     interpret a block its first N runs (UserConfig::interpret_threshold; default 0: JIT only)
 *     --pin LIST     pinned guest registers (default 32,0,8; "none": no pinning)
 *     --disasm       print the host code of each case's blocks
 *     --shared       shared translations (as libarm64jit; default: a thread's own)
 *     --image        translate every block ahead, in the order and layout of the AOT image builder (with --shared)
 *     --patched      one instruction is another one at first: that is run, then put right and invalidated, and the case is run
 *     --saved        as --image, and saved to a file and loaded from it by a process's other translator: as an image every other
 *                    case, else as a process's own translations
 *     --nan-tests    code that looks for NaNs (default where the host has AVX: UserConfig::nan_traps)
 *     --checked      fastmem with the inline address check (X86SIM_A64_MEMCHECK=1)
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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <csignal>
#include <pthread.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/time.h>
#include <ucontext.h>

#include <mcl/stdint.hpp>

#include "../fuzz_util.h"
#include "../rand_int.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/nan_trap.h"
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

// FOCUS (environment, comma-separated decoder names, e.g. SUBS_imm,CSEL,CBZ): 3 of 4 instructions are one of these. With FEW too
// they are all on the first four registers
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
            static const bool few = std::getenv("FEW") != nullptr;
            const u32 inst = focus[RandInt<size_t>(0, focus.size() - 1)].Generate() & (few ? ~0x001C'039Cu : ~0u);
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

// An instruction for a loop: it goes on to the next one, and leaves the loops' counters alone
u32 GenLoopInst(u64 pc, const std::vector<u32>& counters) {
    for (;;) {
        const u32 inst = GenInst(pc);
        const A64::LocationDescriptor location{pc, {}};
        IR::Block block{location};
        A64::TranslateSingleInstruction(block, location, inst);
        bool good = !block.HasTerminal();
        for (const auto& i : block) {
            if (i.GetOpcode() == IR::Opcode::A64SetX || i.GetOpcode() == IR::Opcode::A64SetW) {
                good &= std::find(counters.begin(), counters.end(), static_cast<u32>(i.GetArg(0).GetA64RegRef())) == counters.end();
            }
        }
        if (good) {
            return inst;
        }
    }
}

void GenLoops(Case& c) {
    const u32 outer = RandInt<u32>(0, 28), inner = (outer + RandInt<u32>(1, 28)) % 29;
    const std::vector<u32> counters{outer, inner};
    const auto put = [&](u32 inst) { c.insns[c.n++] = inst; };
    const auto random = [&](u32 n) {
        for (; n > 0; n--) {
            put(GenLoopInst(c.pc + 4 * c.n, counters));
        }
    };
    const auto skip = [&](u32 over) {  // a branch over the next instructions
        const u32 by = over + 1, reg = RandInt<u32>(0, 30);
        switch (RandInt(0, 3)) {
        case 0: put(0x3400'0000 | RandInt<u32>(0, 1) << 24 | RandInt<u32>(0, 1) << 31 | by << 5 | reg); break;  // cbz, cbnz
        default: put(0x5400'0000 | by << 5 | RandInt<u32>(0, 13)); break;
        }
    };
    const auto back = [&](u32 counter, u32 to) {
        const u32 from = c.n;
        if (RandInt(0, 1)) {
            put(0xF100'0400 | counter << 5 | counter);  // subs x, x, #1; b.ne
            put(0x5400'0001 | (static_cast<u32>(static_cast<s32>(to) - static_cast<s32>(from + 1)) & 0x7FFFF) << 5);
        } else {
            put(0xD100'0400 | counter << 5 | counter);  // sub; cbnz
            put(0xB500'0000 | (static_cast<u32>(static_cast<s32>(to) - static_cast<s32>(from + 1)) & 0x7FFFF) << 5 | counter);
        }
    };
    c.n = 0;
    random(RandInt<u32>(0, 2));
    put(0xD280'0000 | RandInt<u32>(1, 30) << 5 | outer);  // movz
    const u32 head = c.n;
    random(RandInt<u32>(1, 5));
    const int shape = RandInt(0, 3);
    if (shape == 1) {
        const u32 over = RandInt<u32>(1, 4);
        skip(over);
        random(over);
    } else if (shape == 2) {  // a loop within it
        put(0xD280'0000 | RandInt<u32>(1, 6) << 5 | inner);
        const u32 in = c.n;
        random(RandInt<u32>(1, 5));
        back(inner, in);
    } else if (shape == 3) {  // a way out, to behind the loop
        const u32 rest = RandInt<u32>(1, 6);
        put(0x5400'0000 | (rest + 3) << 5 | RandInt<u32>(0, 13));
        random(rest);
        back(outer, head);
        random(RandInt<u32>(0, 3));
        return;
    }
    random(RandInt<u32>(0, 6));
    back(outer, head);
    random(RandInt<u32>(0, 3));
}

void Gen(u64 seed, size_t count, const char* path, bool loops) {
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
        if (loops) {
            GenLoops(c);
        } else {
            for (u32 i = 0; i < c.n; i++) {
                c.insns[i] = GenInst(c.pc + 4 * i);
            }
        }
        c.insns[c.n++] = kSvcEnd;
        c.mem_seed = RandInt<u64>(0, ~u64(0));
        std::fwrite(&c, sizeof c, 1, f);
    }
    std::fclose(f);
}

// An instruction of the case that it ends without too: no branch back, and nothing that may be a loop's counter
u32 PatchPlace(const Case& c, size_t k) {
    for (u32 i = 0; i < c.n; i++) {
        const u32 at = static_cast<u32>((k * 7 + i) % (c.n - 1)), inst = c.insns[at];
        const bool back = (inst & 0x7E00'0000) == 0x3400'0000 || (inst & 0xFF00'0000) == 0x5400'0000 ? (inst >> 23 & 1) != 0 : false;
        const bool counts = (inst & 0xDFFF'FC00) == 0xD100'0400 || (inst & 0xFFE0'0000) == 0xD280'0000;
        if (!back && !counts) {
            return at;
        }
    }
    return c.n;
}

int Run(const char* path, int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    size_t interp = 0;
    long only = -1;
    size_t from = 0;
    bool dump = false;
    bool disasm = false;
    bool checked = false;
    bool shared = false, image = false, saved = false, patched = false;
    A64::PinnedRegisters pin{32, 0, 8};
    bool nan_traps = __builtin_cpu_supports("avx");
    for (int i = 0; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--interp") {
            interp = std::strtoul(argv[++i], nullptr, 0);
        } else if (a == "--case") {
            only = std::strtol(argv[++i], nullptr, 0);
        } else if (a == "--from") {
            from = std::strtoul(argv[++i], nullptr, 0);
        } else if (a == "--nan-tests") {
            nan_traps = false;
        } else if (a == "--shared") {
            shared = true;
        } else if (a == "--image") {
            shared = image = true;
        } else if (a == "--patched") {
            patched = true;
        } else if (a == "--saved") {
            shared = image = saved = true;
        } else if (a == "--checked") {
            checked = true;
        } else if (a == "--disasm") {
            disasm = true;
        } else if (a == "--dump") {
            dump = true;
        } else if (a == "--pin") {
            pin = {};
            const std::string l = argv[++i];
            if (l != "none") {
                for (const char* q = l.c_str(); *q;) {
                    pin.Add(std::atoi(q));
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
    conf.fastmem_unchecked = !checked;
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
    conf.shared_translations = shared;
    conf.nan_traps = nan_traps;
    if (nan_traps) {
        A64::InstallNaNTrapHandler();
    }
    conf.flags_undefined_across_calls = false;  // a case is no program: every final flag counts
    const auto shared_code = shared ? A64::Jit::MakeSharedCode(conf) : nullptr;
    auto jit_ptr = shared ? std::make_unique<A64::Jit>(conf, shared_code) : std::make_unique<A64::Jit>(conf);
    std::atomic<A64::Jit*> running_jit{jit_ptr.get()};
    const std::string saved_file = "/dev/shm/x86sim_diff." + std::to_string(getpid()) + ".";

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
                running_jit.load()->HaltExecution(HaltReason::UserDefined2);
                same = 0;
            }
        }
    }};

    for (size_t k = 0; k < cases.size(); k++) {
        if ((only >= 0 && size_t(only) != k) || k < from) {
            continue;
        }
        const Case& c = cases[k];
        Case before = c;
        const u32 patch = patched ? PatchPlace(c, k) : c.n;
        if (patch < c.n) {
            before.insns[patch] = 0xD503201F;  // nop
        }
        env.c = &before;
        FillSandbox(c.mem_seed);
        std::array<u64, 31> regs;
        std::memcpy(regs.data(), c.regs, sizeof regs);
        std::array<A64::Vector, 32> vecs;
        for (size_t i = 0; i < 32; i++) {
            vecs[i] = {c.vecs[i][0], c.vecs[i][1]};
        }
        jit_ptr->ClearCache();
        if (image) {
            std::vector<u64> work{A64::LocationDescriptor{c.pc, FP::FPCR{c.fpcr}}.UniqueHash()};
            for (size_t blocks = 0; !work.empty() && blocks < 64;) {
                const u64 location = work.back();
                work.pop_back();
                blocks += jit_ptr->PretranslateCollect(location, work);
            }
        }
        std::shared_ptr<A64::Jit::SharedCode> other_code;
        std::unique_ptr<A64::Jit> other_jit;
        if (saved) {
            const u8 uuid[16]{};
            const u64 lo = c.pc & ~u64(0xFFF), hi = c.pc + 4 * c.n;
            other_code = A64::Jit::MakeSharedCode(conf);
            other_jit = std::make_unique<A64::Jit>(conf, other_code);
            if (A64::Jit::SavePersistentCache(*shared_code, saved_file, uuid, 1, lo, hi) != 0) {
                A64::Jit::LoadPersistentCache(*other_code, saved_file, uuid, 1, lo, hi, k % 2 != 0);
            }
            for (const auto& f : std::filesystem::directory_iterator("/dev/shm")) {  // the image, and what comes with one that is mapped (setarch -R)
                if (f.path().string().starts_with(saved_file)) {
                    std::error_code ec;
                    std::filesystem::remove(f.path(), ec);
                }
            }
        }
        A64::Jit& jit = saved ? *other_jit : *jit_ptr;
        env.jit = &jit;
        running_jit = &jit;
        const auto run = [&] {
            env.outside.clear();
            env.events.clear();
            std::memcpy(g_sandbox, g_pristine.data(), kSandboxSize);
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
            return hr;
        };
        if (patch < c.n) {
            run();
            jit.InvalidateCacheRange(c.pc + 4 * patch, 4);
        }
        env.c = &c;
        const HaltReason hr = run();
        running_jit = jit_ptr.get();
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
        // the cumulative exception bits (IOC..IXC, IDC) are left out: they leak from case to case through the
        // guest MXCSR copies SetFpsr does not reset (dynarmic as it was, not a codegen difference); QC is kept
        h = Mix(h, jit.GetFpsr() & 0xF800'0000);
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

// bench FILE OFFSET LEN [BLOCKS]: translation speed. Pretranslates blocks of real arm64 code (LEN bytes of FILE from
// OFFSET, e.g. a dyld shared cache's text) from a seed every 256 bytes and every successor found, up to BLOCKS
// (default 100000), and prints blocks, the time per block and a hash of the emitted code. It translates as x86Sim does
// (a shared cache at a fixed address, host calls through a stub page, the callbacks object at a fixed address), so the
// code is the same in every run: a change meant to make translating faster must leave the hash as it was.
// FILE's offset 0 is at guest 0x1c0000000, where a simulator's dyld cache text sits. LIVE=FILE.live: translate the
// blocks a process recorded (libarm64jit's .live / .bin files, those in [OFFSET, OFFSET+LEN)) instead, as it would.
class CodeEnv final : public A64::UserCallbacks {
public:
    const u8* code = nullptr;
    u64 base = 0, len = 0;
    std::optional<u32> MemoryReadCode(u64 a) override {
        if (a < base || a + 4 > base + len) {
            return 0xD4000001;
        }
        u32 w;
        std::memcpy(&w, code + (a - base), 4);
        return w;
    }
    u8 MemoryRead8(u64) override { return 0; }
    u16 MemoryRead16(u64) override { return 0; }
    u32 MemoryRead32(u64) override { return 0; }
    u64 MemoryRead64(u64) override { return 0; }
    A64::Vector MemoryRead128(u64) override { return {}; }
    void MemoryWrite8(u64, u8) override {}
    void MemoryWrite16(u64, u16) override {}
    void MemoryWrite32(u64, u32) override {}
    void MemoryWrite64(u64, u64) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    bool MemoryWriteExclusive8(u64, u8, u8) override { return true; }
    bool MemoryWriteExclusive16(u64, u16, u16) override { return true; }
    bool MemoryWriteExclusive32(u64, u32, u32) override { return true; }
    bool MemoryWriteExclusive64(u64, u64, u64) override { return true; }
    bool MemoryWriteExclusive128(u64, A64::Vector, A64::Vector) override { return true; }
    void InterpreterFallback(u64, size_t) override {}
    void CallSVC(u32) override {}
    void ExceptionRaised(u64, A64::Exception) override {}
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 0; }
    u64 GetCNTPCT() override { return 0; }
};

// PROFILE=FILE: a SIGPROF sampler for bench (this machine may have no perf): each sample is the stack (frame-pointer
// walk, 12 frames), written as hex addresses per line for llvm-symbolizer
std::vector<std::array<u64, 12>> g_samples;
std::atomic<size_t> g_nsamples{0};
u64 g_stack_lo, g_stack_hi;
void ProfHandler(int, siginfo_t*, void* uc) {
    const size_t i = g_nsamples.fetch_add(1);
    if (i >= g_samples.size()) {
        return;
    }
    auto& s = g_samples[i];
    s.fill(0);
    const auto* m = &static_cast<ucontext_t*>(uc)->uc_mcontext;
    s[0] = static_cast<u64>(m->gregs[REG_RIP]);
    u64 fp = static_cast<u64>(m->gregs[REG_RBP]);
    for (size_t k = 1; k < s.size() && fp >= g_stack_lo && fp + 16 <= g_stack_hi && (fp & 7) == 0; k++) {
        const u64* f = reinterpret_cast<const u64*>(fp);
        s[k] = f[1];
        fp = f[0];
    }
}

int Bench(const char* path, u64 off, u64 len, size_t max_blocks) {
    const char* prof = std::getenv("PROFILE");
    if (prof) {
        pthread_attr_t at;
        pthread_getattr_np(pthread_self(), &at);
        void* lo;
        size_t sz;
        pthread_attr_getstack(&at, &lo, &sz);
        g_stack_lo = reinterpret_cast<u64>(lo);
        g_stack_hi = g_stack_lo + sz;
        g_samples.resize(2'000'000);
        struct sigaction sa{};
        sa.sa_sigaction = ProfHandler;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigaction(SIGPROF, &sa, nullptr);
    }
    const int fd = open(path, O_RDONLY);
    if (fd < 0 || (off & 0xfff)) {
        std::perror(path);
        return 1;
    }
    void* map = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(off));  // read as needed (a cache's text is GBs)
    close(fd);
    if (map == MAP_FAILED) {
        std::perror("mmap");
        return 1;
    }
    // fixed addresses laid out as libarm64jit's code cache, FixedData and host_call_stubs; far from the stack and the
    // mmap area, which ASLR moves around (a cache that did not get its address could not reach the stubs)
    constexpr u64 kCodeBase = 0x200000000000ull, kCodeMb = 1024;
    void* fixed = mmap(reinterpret_cast<void*>(kCodeBase - 0x200000), 0x10000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    void* stubs = mmap(reinterpret_cast<void*>(kCodeBase - 0x400000), 1u << 20, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (fixed == MAP_FAILED || stubs == MAP_FAILED) {
        std::fprintf(stderr, "fixed addresses taken\n");  // the code cache falls back to anywhere, so check it too below
        return 1;
    }
    static_assert(sizeof(CodeEnv) <= 0x1000 && sizeof(ExclusiveMonitor) <= 0xf000);
    CodeEnv& env = *new (fixed) CodeEnv;
    auto* monitor = new (static_cast<char*>(fixed) + 0x1000) ExclusiveMonitor{1};
    env.code = static_cast<const u8*>(map);
    env.base = 0x1'c000'0000ull + off;
    env.len = len;
    A64::UserConfig conf{&env};
    conf.global_monitor = monitor;
    conf.shared_translations = true;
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
    conf.wall_clock_cntpct = true;
    conf.link_import_stubs = true;
    conf.pinned_regs = {31, 0, 8, 19, 1, 30, 20, 9, 10};
    conf.code_cache_size = kCodeMb << 20;
    A64::Jit::SetCodeCacheAddress(kCodeBase);
    A64::Jit::SetHostCallStubs(stubs, 1u << 20);
    auto shared = A64::Jit::MakeSharedCode(conf);
    if (A64::Jit::CodeCapacity(*shared) > (kCodeMb << 20) || mmap(reinterpret_cast<void*>(kCodeBase), 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != MAP_FAILED) {
        std::fprintf(stderr, "the code cache is not at %#llx\n", (unsigned long long)kCodeBase);
        return 1;
    }
    static u64 tpidr = 0, tpidrro = 0;
    A64::UserConfig tconf{&env};
    tconf.tpidr_el0 = &tpidr;
    tconf.tpidrro_el0 = &tpidrro;
    A64::Jit jit{tconf, shared};
    std::vector<u64> work, succ;
    std::vector<bool> seen(len / 4);
    const char* live = std::getenv("LIVE");
    if (live) {
        u8 uuid[16]{};
        if (FILE* lf = std::fopen(live, "rb")) {
            std::fseek(lf, 8, SEEK_SET);  // the cache UUID follows the 8-byte magic
            if (std::fread(uuid, 1, 16, lf) != 16) {
                std::fprintf(stderr, "short read\n");
            }
            std::fclose(lf);
        }
        for (u64 d : A64::Jit::ReadPersistentDescriptors(live, uuid, 0)) {
            const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{d}}.PC();
            if (pc >= env.base && pc < env.base + len) {
                work.push_back(d);
            }
        }
        std::reverse(work.begin(), work.end());
        std::printf("%zu recorded blocks in range\n", work.size());
    } else {
        for (u64 a = 0; a < len; a += 256) {
            work.push_back(A64::LocationDescriptor{env.base + a, FP::FPCR{0}}.UniqueHash());
        }
        std::reverse(work.begin(), work.end());
    }
    size_t blocks = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (prof) {
        itimerval it{{0, 200}, {0, 200}};
        setitimer(ITIMER_PROF, &it, nullptr);
    }
    while (!work.empty() && blocks < max_blocks) {
        const u64 desc = work.back();
        const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc}}.PC();
        work.pop_back();
        if (pc < env.base || pc >= env.base + len || (pc & 3) || (!live && seen[(pc - env.base) / 4])) {
            continue;
        }
        seen[(pc - env.base) / 4] = true;
        succ.clear();
        if (jit.PretranslateCollect(desc, succ)) {
            blocks++;
        }
        if (!live) {
            for (u64 s : succ) {
                work.push_back(A64::LocationDescriptor{A64::LocationDescriptor{IR::LocationDescriptor{s}}.PC(), FP::FPCR{0}}.UniqueHash());
            }
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (prof) {
        itimerval it{};
        setitimer(ITIMER_PROF, &it, nullptr);
        FILE* o = std::fopen(prof, "w");
        const size_t n = std::min(g_nsamples.load(), g_samples.size());
        for (size_t i = 0; i < n; i++) {
            for (u64 a : g_samples[i]) {
                if (a) std::fprintf(o, "%llx ", (unsigned long long)a);
            }
            std::fprintf(o, "\n");
        }
        std::fclose(o);
    }
    const u64 code_end = A64::Jit::ChunkCodeEnd(*shared);
    u64 h = 0xcbf29ce484222325ull;
    const u64* w = reinterpret_cast<const u64*>(kCodeBase);
    if (const char* d = std::getenv("DUMP")) {  // the code, for a disassembler
        FILE* o = std::fopen(d, "wb");
        std::fwrite(w, 1, code_end, o);
        std::fclose(o);
    }
    for (u64 i = 0; i < code_end / 8; i++) {
        h = Mix(h, w[i]);
    }
    std::printf("%zu blocks in %.3f s: %.2f us per block; %llu bytes of code, hash %016llx\n", blocks, s, s * 1e6 / double(blocks ? blocks : 1),
                (unsigned long long)code_end, (unsigned long long)h);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    prctl(PR_SET_DUMPABLE, 0);  // a case may crash: no core dump of each
    if (argc >= 5 && std::string(argv[1]) == "bench") {
        return Bench(argv[2], std::strtoull(argv[3], nullptr, 0), std::strtoull(argv[4], nullptr, 0), argc >= 6 ? std::strtoull(argv[5], nullptr, 0) : 100000);
    }
    if (argc == 2 && std::string(argv[1]) == "size") {
        std::printf("%zu\n", sizeof(Case));
        return 0;
    }
    if (argc >= 5 && (std::string(argv[1]) == "gen" || std::string(argv[1]) == "loops")) {
        Gen(std::strtoull(argv[2], nullptr, 0), std::strtoull(argv[3], nullptr, 0), argv[4], std::string(argv[1]) == "loops");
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
