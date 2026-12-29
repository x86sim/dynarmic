/* This file is part of the dynarmic project.
 * Copyright (c) 2020 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>

#include <mcl/macro/architecture.hpp>
#include <mcl/stdint.hpp>

#if defined(MCL_ARCHITECTURE_X86_64)
namespace Dynarmic::Backend::X64 {
class BlockOfCode;
}  // namespace Dynarmic::Backend::X64
#elif defined(MCL_ARCHITECTURE_ARM64)
namespace oaknut {
class CodeBlock;
}  // namespace oaknut
#elif defined(MCL_ARCHITECTURE_RISCV)
namespace Dynarmic::Backend::RV64 {
class CodeBlock;
}  // namespace Dynarmic::Backend::RV64
#else
#    error "Invalid architecture"
#endif

namespace Dynarmic::Backend {

#if defined(MCL_ARCHITECTURE_X86_64)
struct FakeCall {
    u64 call_rip;
    u64 ret_rip;
    // x86Sim: a folded [base + index * scale + disp] access, whose fallback reads the address from one register: address_reg
    // (Xbyak index; -1: none) gets the sum for the call, which returns through fixup_rip: it puts address_reg's value back
    int address_reg = -1;
    int base_reg = -1;
    int index_reg = -1;
    int scale = 0;
    s64 disp = 0;
    u64 fixup_rip = 0;
    // x86Sim: where the access is in a loop with a register map of its own: A64JitState::store_pinned and load_pinned for it
    std::array<const void*, 2> pinned_routines{};
};
#elif defined(MCL_ARCHITECTURE_ARM64)
struct FakeCall {
    u64 call_pc;
};
#elif defined(MCL_ARCHITECTURE_RISCV)
struct FakeCall {
};
#else
#    error "Invalid architecture"
#endif

class ExceptionHandler final {
public:
    ExceptionHandler();
    ~ExceptionHandler();

#if defined(MCL_ARCHITECTURE_X86_64)
    void Register(X64::BlockOfCode& code);
#elif defined(MCL_ARCHITECTURE_ARM64)
    void Register(oaknut::CodeBlock& mem, std::size_t mem_size);
#elif defined(MCL_ARCHITECTURE_RISCV)
    void Register(RV64::CodeBlock& mem, std::size_t mem_size);
#else
#    error "Invalid architecture"
#endif

    bool SupportsFastmem() const noexcept;
    void SetFastmemCallback(std::function<FakeCall(u64)> cb);
    /// x86Sim: told of each invalid floating-point operation in the code (A64::HandleNaNTrap; POSIX only)
    void SetNaNTrapCallback(std::function<void(u64)> cb);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// x86Sim: true if host_pc lies in a registered JIT code block (POSIX only; async-signal-safe).
bool IsJitCodeAddress(u64 host_pc);
void OnNaNTrap(u64 host_pc);

}  // namespace Dynarmic::Backend
