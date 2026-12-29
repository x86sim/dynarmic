/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/interface/A64/nan_trap.h"

#if defined(__linux__) && defined(__x86_64__)

#    include <signal.h>
#    include <ucontext.h>
#    include <xmmintrin.h>

#    include <array>
#    include <cstring>
#    include <optional>
#    include <type_traits>

#    include <Zydis/Zydis.h>
#    include <mcl/stdint.hpp>

#    include "dynarmic/backend/exception_handler.h"
#    include "dynarmic/common/fp/info.h"
#    include "dynarmic/common/fp/util.h"

namespace Dynarmic::A64 {

namespace {

constexpr u32 kInvalidMask = 1 << 7;
constexpr greg_t kTrapFlag = 1 << 8;

using Vector = std::array<u8, 16>;

struct Operation {
    ZydisMnemonic mnemonic;
    int result;
    u8 length;
    Vector a, b;
};

u64 Register(const mcontext_t& m, ZydisRegister reg) {
    // by the numbers that instructions have for them
    static constexpr std::array<int, 16> greg{REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI, REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15};
    return reg == ZYDIS_REGISTER_NONE ? 0 : static_cast<u64>(m.gregs[greg[static_cast<size_t>(ZydisRegisterGetId(reg))]]);
}

// The instruction at `rip`, if it is one that translated code has for arithmetic of the guest (EmitContext::nan_traps): those of AVX.
// What gets a NaN in another way for its own use has the ones of SSE.
std::optional<Operation> Decode(const mcontext_t& m, u64 rip) {
    ZydisDecoder decoder;
    ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction ins;
    std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> ops;
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, reinterpret_cast<const void*>(rip), ZYDIS_MAX_INSTRUCTION_LENGTH, &ins, ops.data()))) {
        return std::nullopt;
    }
    bool scalar = false;
    switch (ins.mnemonic) {
    case ZYDIS_MNEMONIC_VADDSS:
    case ZYDIS_MNEMONIC_VADDSD:
    case ZYDIS_MNEMONIC_VSUBSS:
    case ZYDIS_MNEMONIC_VSUBSD:
    case ZYDIS_MNEMONIC_VMULSS:
    case ZYDIS_MNEMONIC_VMULSD:
    case ZYDIS_MNEMONIC_VDIVSS:
    case ZYDIS_MNEMONIC_VDIVSD:
    case ZYDIS_MNEMONIC_VSQRTSS:
    case ZYDIS_MNEMONIC_VSQRTSD:
        scalar = true;
        break;
    case ZYDIS_MNEMONIC_VADDPS:
    case ZYDIS_MNEMONIC_VADDPD:
    case ZYDIS_MNEMONIC_VSUBPS:
    case ZYDIS_MNEMONIC_VSUBPD:
    case ZYDIS_MNEMONIC_VMULPS:
    case ZYDIS_MNEMONIC_VMULPD:
    case ZYDIS_MNEMONIC_VDIVPS:
    case ZYDIS_MNEMONIC_VDIVPD:
    case ZYDIS_MNEMONIC_VSQRTPS:
    case ZYDIS_MNEMONIC_VSQRTPD:
        break;
    default:
        return std::nullopt;
    }
    if (ins.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || ins.avx.vector_length != 128) {
        return std::nullopt;
    }
    const auto read = [&](const ZydisDecodedOperand& op) {
        Vector v{};
        if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            std::memcpy(v.data(), &m.fpregs->_xmm[ZydisRegisterGetId(op.reg.value)], 16);
        } else {
            const u64 base = op.mem.base == ZYDIS_REGISTER_RIP ? rip + ins.length : Register(m, op.mem.base);
            const u64 address = base + Register(m, op.mem.index) * op.mem.scale + static_cast<u64>(op.mem.disp.value);
            std::memcpy(v.data(), reinterpret_cast<const void*>(address), scalar ? op.size / 8 : 16);
        }
        return v;
    };
    const Vector a = read(ops[1]);
    return Operation{ins.mnemonic, ZydisRegisterGetId(ops[0].reg.value), ins.length, a, ins.operand_count_visible == 3 ? read(ops[2]) : a};
}

template<typename FPT, size_t lanes, typename F>
Vector Compute(const Operation& op, bool root, F f) {
    using UInt = std::conditional_t<sizeof(FPT) == 4, u32, u64>;
    Vector result = op.a;  // what is above a scalar
    for (size_t i = 0; i < lanes; i++) {
        FPT a, b;
        std::memcpy(&a, op.a.data() + i * sizeof(FPT), sizeof(FPT));
        std::memcpy(&b, op.b.data() + i * sizeof(FPT), sizeof(FPT));
        asm volatile("" : "+x"(a), "+x"(b));  // with the guest's MXCSR, which gets the flags
        FPT value = f(a, b);
        asm volatile("" : "+x"(value));
        UInt bits, bits_a, bits_b;
        std::memcpy(&bits, &value, sizeof(FPT));
        if (FP::IsNaN(bits)) {
            std::memcpy(&bits_a, &a, sizeof(FPT));
            std::memcpy(&bits_b, &b, sizeof(FPT));
            bits = FP::ProcessNaNs(root ? bits_b : bits_a, bits_b).value_or(FP::FPInfo<UInt>::DefaultNaN());
        }
        std::memcpy(result.data() + i * sizeof(FPT), &bits, sizeof(FPT));
    }
    return result;
}

Vector Compute(const Operation& op) {
#    define CASES(name, root, expression)                                                                                                         \
    case ZYDIS_MNEMONIC_V##name##SS: return Compute<float, 1>(op, root, [](float a, float b) { return expression; });   \
    case ZYDIS_MNEMONIC_V##name##SD: return Compute<double, 1>(op, root, [](double a, double b) { return expression; }); \
    case ZYDIS_MNEMONIC_V##name##PS: return Compute<float, 4>(op, root, [](float a, float b) { return expression; });   \
    case ZYDIS_MNEMONIC_V##name##PD: return Compute<double, 2>(op, root, [](double a, double b) { return expression; });
    switch (op.mnemonic) {
        CASES(ADD, false, a + b)
        CASES(SUB, false, a - b)
        CASES(MUL, false, a * b)
        CASES(DIV, false, a / b)
    case ZYDIS_MNEMONIC_VSQRTSS: return Compute<float, 1>(op, true, [](float, float b) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(b))); });
    case ZYDIS_MNEMONIC_VSQRTSD: return Compute<double, 1>(op, true, [](double, double b) { return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(b))); });
    case ZYDIS_MNEMONIC_VSQRTPS: return Compute<float, 4>(op, true, [](float, float b) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(b))); });
    default: return Compute<double, 2>(op, true, [](double, double b) { return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(b))); });
    }
#    undef CASES
}

}  // namespace

bool HandleNaNTrap(int signal, const siginfo_t* info, void* raw_context) {
    auto& m = static_cast<ucontext_t*>(raw_context)->uc_mcontext;
    if (signal == SIGTRAP) {  // after the step below
        if (info->si_code != TRAP_TRACE || !(m.gregs[REG_EFL] & kTrapFlag)) {
            return false;
        }
        m.gregs[REG_EFL] &= ~kTrapFlag;
        m.fpregs->mxcsr &= ~kInvalidMask;
        return true;
    }
    if (signal != SIGFPE || info->si_code != FPE_FLTINV || (m.fpregs->mxcsr & kInvalidMask)) {
        return false;
    }
    const u64 rip = static_cast<u64>(m.gregs[REG_RIP]);
    const bool translated = Backend::IsJitCodeAddress(rip);
    if (translated) {
        Backend::OnNaNTrap(rip);
    }
    const auto op = translated ? Decode(m, rip) : std::nullopt;
    if (!op) {  // a compare, a conversion, or code of the host: it gets what it does with the exception masked
        m.fpregs->mxcsr |= kInvalidMask;
        m.gregs[REG_EFL] |= kTrapFlag;
        return true;
    }
    const u32 own = _mm_getcsr();
    _mm_setcsr(m.fpregs->mxcsr | kInvalidMask);
    const Vector result = Compute(*op);
    m.fpregs->mxcsr = _mm_getcsr() & ~kInvalidMask;
    _mm_setcsr(own);
    std::memcpy(&m.fpregs->_xmm[op->result], result.data(), 16);
    m.gregs[REG_RIP] += op->length;
    return true;
}

namespace {

std::array<struct sigaction, 2> old_action;

void Handler(int signal, siginfo_t* info, void* context) {
    if (HandleNaNTrap(signal, info, context)) {
        return;
    }
    const struct sigaction& old = old_action[signal == SIGTRAP];
    if (old.sa_flags & SA_SIGINFO) {
        old.sa_sigaction(signal, info, context);
    } else if (old.sa_handler == SIG_DFL) {
        ::signal(signal, SIG_DFL);  // it comes again
    } else if (old.sa_handler != SIG_IGN) {
        old.sa_handler(signal);
    }
}

}  // namespace

void InstallNaNTrapHandler() {
    struct sigaction action{};
    action.sa_sigaction = Handler;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    sigaction(SIGFPE, &action, &old_action[0]);
    sigaction(SIGTRAP, &action, &old_action[1]);
}

}  // namespace Dynarmic::A64

#endif
