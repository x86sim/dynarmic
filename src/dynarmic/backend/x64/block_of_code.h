/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <type_traits>

#include <mcl/bit/bit_field.hpp>
#include <mcl/stdint.hpp>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/callback.h"
#include "dynarmic/backend/x64/constant_pool.h"
#include "dynarmic/backend/x64/host_feature.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/cond.h"

namespace Dynarmic::Backend::X64 {

using CodePtr = const void*;

struct RunCodeCallbacks {
    std::unique_ptr<Callback> LookupBlock;
    std::unique_ptr<Callback> AddTicks;
    std::unique_ptr<Callback> GetTicksRemaining;
    bool enable_cycle_counting;
    // x86Sim Perf 14: emitted where RunCode returns to its caller (stores pinned guest registers)
    std::function<void(BlockOfCode&)> exit_hook;
    bool host_call_stack = false;  // x86Sim: guest calls are host calls (A64EmitX64::EmitCallTerminal)
    // x86Sim: stores (true) or loads the pinned guest registers that a call into C++ does not keep
    std::function<void(BlockOfCode&, bool)> pinned_around_call;
};

/// x86Sim: the next BlockOfCode is placed at this address when that range is free (shared AOT image).
void SetNextCodeCacheAddress(u64 address);
/// x86Sim RAM 13: a fixed-address page of host-call stubs (16 bytes each: jmp [rip+2]; int3 x2; u64 target) placed
/// next to the code cache. CallFunction always emits `call rel32` to a stub, so translated code (the prelude the AOT
/// image's blocks jump into) never depends on how far the host library is: the cache only needs reach to the stubs.
void SetHostCallStubs(void* base, size_t bytes);
/// Stub address for a host function, 0 when no stub page is set, it is full, or it is out of rel32 reach of `from`.
u64 HostCallStub(u64 target, u64 from);
void SetFastDispatchEntries(size_t n);  // x86Sim: entries (power of two) of FastDispatch tables made after this
/// x86Sim: the next BlockOfCode reserves an overflow code region of up to `bytes` ending at `end` (see
/// BlockOfCode::SwitchToOverflow). 0 bytes: none.
void SetNextOverflowRegion(u64 end, size_t bytes);

/// The host CPU features the emitter uses (Xbyak's CPUID view; DYNARMIC_ENABLE_CPU_FEATURE_DETECTION=0: none).
HostFeature GetHostFeatures();

class BlockOfCode final : public Xbyak::CodeGenerator {
public:
    BlockOfCode(RunCodeCallbacks cb, JitStateInfo jsi, size_t total_code_size, std::function<void(BlockOfCode&)> rcp);
    BlockOfCode(const BlockOfCode&) = delete;
    ~BlockOfCode();

    /// Call when external emitters have finished emitting their preludes.
    void PreludeComplete();

    /// Change permissions to RW. This is required to support systems with W^X enforced.
    void EnableWriting();
    /// Change permissions to RX. This is required to support systems with W^X enforced.
    void DisableWriting();

    /// Clears this block of code and resets code pointer to beginning.
    void ClearCache();
    /// Calculates how much space is remaining to use.
    size_t SpaceRemaining() const;
    /// Ensure at least codesize bytes of code cache memory are committed at the current code_ptr.
    void EnsureMemoryCommitted(size_t codesize);

    /// Runs emulated code from code_ptr.
    HaltReason RunCode(void* jit_state, CodePtr code_ptr) const;
    /// Runs emulated code from code_ptr for a single cycle.
    HaltReason StepCode(void* jit_state, CodePtr code_ptr) const;
    /// Code emitter: Returns to dispatcher
    void ReturnFromRunCode(bool mxcsr_already_exited = false);
    /// Code emitter: Returns to dispatcher, forces return to host
    void ForceReturnFromRunCode(bool mxcsr_already_exited = false);
    /// x86Sim, with host_call_stack: the bytes GenRunCode keeps between rsp and the StackLayout: the outer run's stack base,
    /// a pad, and an entry no return matches.
    static constexpr size_t kCallStackHeader = 32;
    static constexpr size_t kCallStackBytes = 64 * 1024;
    /// x86Sim: goes on in the page for rarely run code, which has room for bytes; the hot code goes on after EndCold. The
    /// pages lie between the hot ones: both have to stay in a jump's reach, and an image keeps them together.
    void BeginCold(size_t bytes);
    void EndCold();
    /// Forgets the page in use (the code pointer moved away from it).
    void ResetCold() { cold_cur = cold_end = nullptr; }

    /// jcc / cmovcc of an x86 condition code (0-15)
    void JCC(int cc, const Xbyak::Label& label, LabelType type = T_AUTO) {
        using J = void (BlockOfCode::*)(const Xbyak::Label&, LabelType);
        using X = BlockOfCode;
        static constexpr J j[16] = {&X::jo, &X::jno, &X::jb, &X::jae, &X::je, &X::jne, &X::jbe, &X::ja, &X::js, &X::jns, &X::jp, &X::jnp, &X::jl, &X::jge, &X::jle, &X::jg};
        (this->*j[cc])(label, type);
    }
    void SETCC(int cc, const Xbyak::Reg8& to) {
        (this->*std::array{&Xbyak::CodeGenerator::seto, &Xbyak::CodeGenerator::setno, &Xbyak::CodeGenerator::setb, &Xbyak::CodeGenerator::setae, &Xbyak::CodeGenerator::sete, &Xbyak::CodeGenerator::setne, &Xbyak::CodeGenerator::setbe, &Xbyak::CodeGenerator::seta,
                           &Xbyak::CodeGenerator::sets, &Xbyak::CodeGenerator::setns, &Xbyak::CodeGenerator::setp, &Xbyak::CodeGenerator::setnp, &Xbyak::CodeGenerator::setl, &Xbyak::CodeGenerator::setge, &Xbyak::CodeGenerator::setle, &Xbyak::CodeGenerator::setg}[static_cast<size_t>(cc)])(to);
    }
    void CMOVCC(int cc, const Xbyak::Reg& to, const Xbyak::Operand& from) {
        using C = void (BlockOfCode::*)(const Xbyak::Reg&, const Xbyak::Operand&);
        using X = BlockOfCode;
        static constexpr C c[16] = {&X::cmovo, &X::cmovno, &X::cmovb, &X::cmovae, &X::cmove, &X::cmovne, &X::cmovbe, &X::cmova, &X::cmovs, &X::cmovns, &X::cmovp, &X::cmovnp, &X::cmovl, &X::cmovge, &X::cmovle, &X::cmovg};
        (this->*c[cc])(to, from);
    }

    bool HostCallStack() const { return cb.host_call_stack; }
    /// Forgets the guest calls pushed so far.
    void ResetCallStack() { mov(rsp, qword[r15 + jsi.offsetof_call_stack_base]); }

    /// Code emitter: Makes guest MXCSR the current MXCSR
    void SwitchMxcsrOnEntry();
    /// Code emitter: Makes saved host MXCSR the current MXCSR
    void SwitchMxcsrOnExit();
    /// Code emitter: Enter standard ASIMD MXCSR region
    void EnterStandardASIMD();
    /// Code emitter: Leave standard ASIMD MXCSR region
    void LeaveStandardASIMD();
    /// Code emitter: Updates cycles remaining my calling cb.AddTicks and cb.GetTicksRemaining
    /// @note this clobbers ABI caller-save registers
    void UpdateTicks();
    /// Code emitter: Performs a block lookup based on current state
    /// @note this clobbers ABI caller-save registers
    /// keep_pinned: the pinned guest registers C++ does not keep are stored before and loaded after it
    void LookupBlock(bool keep_pinned = true);

    /// Code emitter: Load required flags for conditional cond from rax into host rflags
    void LoadRequiredFlagsForCondFromRax(IR::Cond cond);

    /// Code emitter: Calls the function
    template<typename FunctionPointer>
    void CallFunction(FunctionPointer fn) {
        static_assert(std::is_pointer_v<FunctionPointer> && std::is_function_v<std::remove_pointer_t<FunctionPointer>>,
                      "Supplied type must be a pointer to a function");

        u64 address = reinterpret_cast<u64>(fn);
        if (const u64 stub = HostCallStub(address, getCurr<u64>() + 5)) {
            address = stub;
        }
        const u64 distance = address - (getCurr<u64>() + 5);
        // x86Sim: a call into host code (rel32 or abs64) bakes this process's ASLR layout into the block.
        if (call_flag) {
            *call_flag = true;
        }

        if (distance >= 0x0000000080000000ULL && distance < 0xFFFFFFFF80000000ULL) {
            // Far call
            mov(rax, address);
            call(rax);
        } else {
            call(reinterpret_cast<const void*>(address));
        }
    }

    /// x86Sim: while set (A64 block emission), CallFunction marks *flag so the persistent cache skips the block
    /// (FP/vector fallbacks, NaN handlers etc. call host functions without going through RegAlloc::HostCall).
    void SetCallFlag(bool* flag) { call_flag = flag; }

    /// Code emitter: Calls the lambda. Lambda must not have any captures.
    template<typename Lambda>
    void CallLambda(Lambda l) {
        CallFunction(Common::FptrCast(l));
    }

    void ZeroExtendFrom(size_t bitsize, Xbyak::Reg64 reg) {
        switch (bitsize) {
        case 8:
            movzx(reg.cvt32(), reg.cvt8());
            return;
        case 16:
            movzx(reg.cvt32(), reg.cvt16());
            return;
        case 32:
            mov(reg.cvt32(), reg.cvt32());
            return;
        case 64:
            return;
        default:
            UNREACHABLE();
        }
    }

    Xbyak::Address Const(const Xbyak::AddressFrame& frame, u64 lower, u64 upper = 0);

    template<size_t esize>
    Xbyak::Address BConst(const Xbyak::AddressFrame& frame, u64 value) {
        return Const(frame, mcl::bit::replicate_element<u64>(esize, value),
                     mcl::bit::replicate_element<u64>(esize, value));
    }

    CodePtr GetCodeBegin() const;
    size_t GetTotalCodeSize() const;

    /// x86Sim: address space right behind a code cache that has no fixed address, mapped (and freed) with it, zeroed: for the
    /// dispatch tables, whose entries can only name code below them. nullptr: the code cache has a fixed address.
    static constexpr size_t kRoomAfterCode = 17 << 20;
    void* RoomAfterCode() const;

    /// x86Sim: the main code region (prelude, constant pool, AOT image, live code) whichever region is current.
    /// Shadows Xbyak's getCode(), which follows the current region (top_).
    const u8* getCode() const { return main_top; }
    template<class F>
    F getCode() const { return reinterpret_cast<F>(main_top); }
    /// x86Sim: shared translations never free code, so a full main region used to abort the process. When an
    /// overflow region was reserved (SetNextOverflowRegion), new code goes on there: it sits below the main region,
    /// within rel32 reach of the prelude and the constant pool. Each call moves to its next (lower) 64 MB slab;
    /// false when there is none left. SpaceRemaining() is the current slab's.
    bool SwitchToOverflow();
    bool InOverflow() const { return in_overflow; }
    size_t OverflowSize() const { return overflow_size; }
    size_t OverflowUsed() const;
    const u8* OverflowBase() const { return overflow_top; }
    /// x86Sim: end of the code written in the main region (getCurr() until the switch to the overflow region)
    const u8* MainCodeEnd() const { return in_overflow ? main_end : getCurr<const u8*>(); }
    /// x86Sim: whether a rel32 jump at `from` can reach `to`
    static bool InRel32Reach(const void* from, const void* to) {
        const s64 d = reinterpret_cast<s64>(to) - reinterpret_cast<s64>(from);
        return d > -0x7fff0000ll && d < 0x7fff0000ll;
    }

    /// x86Sim: constant-pool snapshot for persistent JIT cache (RIP targets in prelude).
    const u8* GetConstantPoolData() const { return constant_pool.Data(); }
    size_t GetConstantPoolUsedBytes() const { return constant_pool.UsedBytes(); }
    size_t GetConstantPoolTotalBytes() const { return constant_pool.TotalBytes(); }
    void RestoreConstantPool(const u8* data, size_t used_bytes, bool reuse) { constant_pool.Restore(data, used_bytes, reuse); }
    void SetConstantPoolInsertionOffset(size_t bytes) { constant_pool.SetInsertionOffset(bytes); }

    const void* GetReturnFromRunCodeAddress() const {
        return return_from_run_code[0];
    }

    const void* GetForceReturnFromRunCodeAddress() const {
        return return_from_run_code[FORCE_RETURN];
    }

    void int3() { db(0xCC); }

    /// Allocate memory of `size` bytes from the same block of memory the code is in.
    /// This is useful for objects that need to be placed close to or within code.
    /// The lifetime of this memory is the same as the code around it.
    /// x86sim: zero = false skips the memset (memory not written since it was mapped is already zero).
    void* AllocateFromCodeSpace(size_t size, bool zero = true);

    void SetCodePtr(CodePtr code_ptr);
    void EnsurePatchLocationSize(CodePtr begin, size_t size);

    // ABI registers
#ifdef _WIN32
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#else
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_RETURN2;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const Xbyak::Reg64 ABI_PARAM5;
    static const Xbyak::Reg64 ABI_PARAM6;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#endif

    JitStateInfo GetJitStateInfo() const { return jsi; }

    bool HasHostFeature(HostFeature feature) const {
        return (host_features & feature) == feature;
    }

private:
    RunCodeCallbacks cb;
    JitStateInfo jsi;

    bool prelude_complete = false;
    bool* call_flag = nullptr;
    CodePtr code_begin = nullptr;

    // x86Sim: regions (Xbyak's top_ / maxSize_ follow the current one; SetCodePtr selects by address)
    void SelectRegion(bool overflow);
    u8* main_top = nullptr;
    size_t main_max = 0;
    u8* overflow_top = nullptr;
    size_t overflow_size = 0;
    bool overflow_ready = false;  // made executable (SwitchToOverflow)
    bool in_overflow = false;
    const u8* main_end = nullptr;
    const u8* cold_cur = nullptr;  // BeginCold
    const u8* cold_end = nullptr;
    const u8* hot_cur = nullptr;
    const u8* slab_lo = nullptr;  // the overflow slab in use
    const u8* slab_hi = nullptr;

#ifdef _WIN32
    size_t committed_size = 0;
#endif

    ConstantPool constant_pool;

    using RunCodeFuncType = HaltReason (*)(void*, CodePtr);
    RunCodeFuncType run_code = nullptr;
    RunCodeFuncType step_code = nullptr;
    static constexpr size_t MXCSR_ALREADY_EXITED = 1 << 0;
    static constexpr size_t FORCE_RETURN = 1 << 1;
    std::array<const void*, 4> return_from_run_code;
    void GenRunCode(std::function<void(BlockOfCode&)> rcp);

    const HostFeature host_features;
};

}  // namespace Dynarmic::Backend::X64
