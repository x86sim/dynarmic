/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// x86Sim: FRECPE, FRSQRTE, FRECPS and FRSQRTS of vectors, which are not left to the functions of common/fp for usual numbers, zeros and infinities

#include <array>
#include <cstring>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/type_traits/integer_of_size.hpp>
#include <oaknut/oaknut.hpp>

#include "./testenv.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/op.h"
#include "dynarmic/interface/A64/nan_trap.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

template<typename FPT>
using Lanes = std::array<FPT, 16 / sizeof(FPT)>;

struct Machine {
    A64TestEnv env;
    std::unique_ptr<A64::Jit> jit;
    explicit Machine(u32 fpcr) {
        A64::InstallNaNTrapHandler();
        oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
        code.FRECPE(V2.S4(), V0.S4());
        code.FRSQRTE(V3.S4(), V0.S4());
        code.FRECPS(V4.S4(), V0.S4(), V1.S4());
        code.FRSQRTS(V5.S4(), V0.S4(), V1.S4());
        code.B(-16);
        code.FRECPE(V2.D2(), V0.D2());
        code.FRSQRTE(V3.D2(), V0.D2());
        code.FRECPS(V4.D2(), V0.D2(), V1.D2());
        code.FRSQRTS(V5.D2(), V0.D2(), V1.D2());
        code.B(-16);
        code.FRECPE(V2.S2(), V0.S2());
        code.FRSQRTE(V3.S2(), V0.S2());
        code.FRECPS(V4.S2(), V0.S2(), V1.S2());
        code.FRSQRTS(V5.S2(), V0.S2(), V1.S2());
        code.B(-16);
        A64::UserConfig conf{&env};
        conf.nan_traps = __builtin_cpu_supports("avx");
        jit = std::make_unique<A64::Jit>(conf);
        jit->SetFpcr(fpcr);
    }
    template<typename FPT>
    Lanes<FPT> Get(size_t i) const {
        Lanes<FPT> v;
        const A64::Vector from = jit->GetVector(i);
        std::memcpy(v.data(), &from, 16);
        return v;
    }
    template<typename FPT>
    void Run(const Lanes<FPT>& a, const Lanes<FPT>& b, u64 pc) {
        A64::Vector v;
        std::memcpy(&v, a.data(), 16);
        jit->SetVector(0, v);
        std::memcpy(&v, b.data(), 16);
        jit->SetVector(1, v);
        jit->SetPC(pc);
        env.ticks_left = 5;
        jit->Run();
    }
};

int messages = 0;  // of all tests: Catch keeps each, and a wrong constant makes millions

template<typename FPT>
size_t Wrong(Machine& m, const Lanes<FPT>& a, const Lanes<FPT>& b, u32 fpcr_bits, size_t lanes = 16 / sizeof(FPT)) {
    m.Run<FPT>(a, b, lanes * sizeof(FPT) == 8 ? 40 : sizeof(FPT) == 8 ? 20 : 0);
    const FP::FPCR fpcr{fpcr_bits};
    FP::FPSR fpsr;
    size_t wrong = 0;
    for (size_t i = 0; i < a.size(); i++) {
        const std::array<FPT, 4> want{FP::FPRecipEstimate<FPT>(a[i], fpcr, fpsr), FP::FPRSqrtEstimate<FPT>(a[i], fpcr, fpsr),
                                      FP::FPRecipStepFused<FPT>(a[i], b[i], fpcr, fpsr), FP::FPRSqrtStepFused<FPT>(a[i], b[i], fpcr, fpsr)};
        for (size_t op = 0; op < 4; op++) {
            const FPT got = m.Get<FPT>(2 + op)[i];
            if (got == (i < lanes ? want[op] : 0)) {
                continue;
            }
            wrong++;
            if (messages++ < 8) {
                UNSCOPED_INFO("operation " << op << " lane " << i << std::hex << " fpcr " << fpcr_bits << ": " << u64(a[i]) << ", " << u64(b[i]) << " gives " << u64(got) << ", not " << u64(want[op]));
            }
        }
    }
    return wrong;
}

constexpr std::array<u32, 6> fpcrs{0, 1 << 22, 2 << 22, 3 << 22, 1 << 24, 1 << 25};  // rounding, flush to zero, default NaN

// An estimate is of the sign, the exponent and 8 bits of the mantissa; what is below them must not matter
template<typename FPT>
void Estimates(FPT step_of_exponents) {
    constexpr size_t below = FP::FPInfo<FPT>::explicit_mantissa_width - 8;
    for (const u32 fpcr : fpcrs) {
        Machine m{fpcr};
        size_t wrong = 0;
        Lanes<FPT> a{};
        size_t n = 0;
        for (FPT top = 0; top < FPT(1) << (sizeof(FPT) * 8 - below); top += (top & 0xFF) == 0xFF ? 1 + (step_of_exponents - 1) * 256 : 1) {
            for (const FPT low : {FPT(0), FPT(1), FPT((FPT(1) << below) - 1)}) {
                a[n++] = (top << below) | low;
                if (n == a.size()) {
                    n = 0;
                    wrong += Wrong<FPT>(m, a, {}, fpcr);
                }
            }
        }
        CHECK(wrong == 0);
    }
}

template<typename FPT>
void Steps() {
    using Info = FP::FPInfo<FPT>;
    constexpr FPT sign = Info::Zero(true), infinity = Info::Infinity(false), one = FPT(Info::exponent_bias) << Info::explicit_mantissa_width;
    std::vector<FPT> values{0, 1, Info::mantissa_mask, Info::implicit_leading_bit, one, FPT(one + 1), FPT(one + Info::implicit_leading_bit), FPT(one | (Info::implicit_leading_bit >> 1)),
                            FPT(infinity - 1), FPT(infinity - Info::implicit_leading_bit), infinity, FPT(infinity | 1), FPT(infinity | (Info::implicit_leading_bit >> 1) | 5)};
    for (size_t i = values.size(); i-- > 0;) {
        values.push_back(values[i] | sign);
    }
    for (const u32 fpcr : fpcrs) {
        Machine m{fpcr};
        size_t wrong = 0;
        for (size_t i = 0; i < values.size(); i++) {
            for (size_t j = 0; j < values.size(); j++) {
                Lanes<FPT> a{}, b{};
                for (size_t k = 0; k < a.size(); k++) {  // each next to usual ones and to unusual ones
                    a[k] = k == 0 ? values[i] : k == 1 ? one : values[(i + k) % values.size()];
                    b[k] = k == 0 ? values[j] : k == 1 ? one : values[(j + 3 * k) % values.size()];
                }
                wrong += Wrong<FPT>(m, a, b, fpcr);
                if constexpr (sizeof(FPT) == 4) {
                    a[2] = a[3] = b[2] = b[3] = 0;
                    wrong += Wrong<FPT>(m, a, b, fpcr, 2);
                }
            }
        }
        CHECK(wrong == 0);
    }
}

}  // namespace

TEST_CASE("A64: estimates of reciprocals and of those of square roots", "[a64]") {
    Estimates<u32>(1);
    Estimates<u64>(97);
}

TEST_CASE("A64: steps after estimates", "[a64]") {
    Steps<u32>();
    Steps<u64>();
}

TEST_CASE("A64: a step with a zero and an infinity is not invalid", "[a64]") {
    Machine m{0};
    constexpr u32 infinity = FP::FPInfo<u32>::Infinity(false), one = 0x3f80'0000;
    for (int i = 0; i < 2; i++) {
        m.Run<u32>({0, infinity, one, one}, {infinity, 0, one, one}, 8);  // from FRECPS on
        CHECK(m.Get<u32>(4) == Lanes<u32>{0x4000'0000, 0x4000'0000, one, one});
        CHECK(m.Get<u32>(5) == Lanes<u32>{0x3fc0'0000, 0x3fc0'0000, one, one});
    }
    CHECK(!FP::FPSR{m.jit->GetFpsr()}.IOC());
}
