/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// x86Sim: UserConfig::nan_traps: the results of invalid operations come from HandleNaNTrap

#include "dynarmic/interface/A64/nan_trap.h"

#ifdef __linux__

#    include <bit>
#    include <limits>

#    include <emmintrin.h>

#    include <catch2/catch_test_macros.hpp>
#    include <oaknut/oaknut.hpp>

#    include "./testenv.h"
#    include "dynarmic/common/fp/fpsr.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

constexpr u64 default_nan = 0x7ff8'0000'0000'0000, signalling = 0xfff0'0000'0000'1234, quiet = 0x7ff8'0000'0000'5678;

class Env final : public A64TestEnv {
public:
    double from_host = 0;
    int converted = 0;
    void CallSVC(u32) override {  // code of the host that a guest calls
        volatile double zero = 0, large = 1e300;
        from_host = zero / zero;
        converted = _mm_cvttsd_si32(_mm_set_sd(large));
    }
};

}  // namespace

TEST_CASE("A64: invalid operations that raise an exception", "[a64]") {
    if (!__builtin_cpu_supports("avx")) {
        SKIP("needs AVX");
    }
    A64::InstallNaNTrapHandler();

    Env env;
    A64::UserConfig conf{&env};
    conf.nan_traps = true;
    A64::Jit jit{conf};
    const auto run = [&](size_t ticks) {
        jit.SetPC(0);
        env.ticks_left = ticks;
        jit.Run();
    };
    const auto low = [&](size_t i) { return jit.GetVector(i)[0]; };

    SECTION("each kind of result") {
        oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
        code.FDIV(D10, D0, D0);            // makes one
        code.FADD(D11, D1, D2);            // of two, the signalling one, made quiet
        code.FMUL(D12, D2, D1);            // in this order too
        code.FSUB(D13, D2, D0);            // a quiet one stays, without an exception
        code.FSQRT(D14, D3);               // of a negative number
        code.FADD(V15.D2(), V4.D2(), V5.D2());  // one lane of two
        code.FDIV(V16.S2(), V6.S2(), V6.S2());  // none, and nothing above it
        code.FCMP(D1, D0);
        code.CSET(X0, VS);
        code.FCVTZS(W1, D7);               // does not fit
        jit.SetVector(0, {0, 0});
        jit.SetVector(1, {signalling, 0});
        jit.SetVector(2, {quiet, 0});
        jit.SetVector(3, {std::bit_cast<u64>(-4.0), 0});
        jit.SetVector(4, {std::bit_cast<u64>(std::numeric_limits<double>::infinity()), std::bit_cast<u64>(1.0)});
        jit.SetVector(5, {std::bit_cast<u64>(-std::numeric_limits<double>::infinity()), std::bit_cast<u64>(2.0)});
        jit.SetVector(6, {0x4000'0000'4000'0000, 0});
        jit.SetVector(7, {std::bit_cast<u64>(-1e10), 0});
        run(env.code_mem.size());

        CHECK(low(10) == default_nan);
        CHECK(low(11) == (signalling | 0x0008'0000'0000'0000));
        CHECK(low(12) == (signalling | 0x0008'0000'0000'0000));
        CHECK(low(13) == quiet);
        CHECK(low(14) == default_nan);
        CHECK(jit.GetVector(15) == A64::Vector{default_nan, std::bit_cast<u64>(3.0)});
        CHECK(jit.GetVector(16) == A64::Vector{0x3f80'0000'3f80'0000, 0});
        CHECK(jit.GetRegister(0) == 1);
        CHECK(jit.GetRegister(1) == 0x8000'0000);
        CHECK(FP::FPSR{jit.GetFpsr()}.IOC());
    }

    SECTION("a place that raises it often is translated again") {
        oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
        oaknut::Label loop;
        code.l(loop);
        code.FDIV(D10, D0, D0);
        code.FADD(D11, D1, D2);
        code.FADD(D12, D3, D3);
        code.SUBS(X0, X0, 1);
        code.B(NE, loop);
        jit.SetRegister(0, 2000);
        jit.SetVector(1, {signalling, 0});
        jit.SetVector(2, {quiet, 0});
        jit.SetVector(3, {std::bit_cast<u64>(1.5), 0});
        run(2000 * 5 + 1);

        CHECK(jit.GetRegister(0) == 0);
        CHECK(low(10) == default_nan);
        CHECK(low(11) == (signalling | 0x0008'0000'0000'0000));
        CHECK(low(12) == std::bit_cast<u64>(3.0));
        CHECK(FP::FPSR{jit.GetFpsr()}.IOC());
    }

    SECTION("a host function has x86's results, and the guest goes on as before") {
        oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
        code.SVC(0);
        code.FDIV(D10, D0, D0);
        run(env.code_mem.size());

        CHECK(std::bit_cast<u64>(env.from_host) == 0xfff8'0000'0000'0000);
        CHECK(env.converted == std::numeric_limits<int>::min());
        CHECK(low(10) == default_nan);
    }
}

#endif
