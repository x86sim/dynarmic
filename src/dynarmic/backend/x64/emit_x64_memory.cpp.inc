/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/macro/concatenate_tokens.hpp>

#define AxxEmitX64 CONCATENATE_TOKENS(Axx, EmitX64)
#define AxxEmitContext CONCATENATE_TOKENS(Axx, EmitContext)
#define AxxJitState CONCATENATE_TOKENS(Axx, JitState)
#define AxxUserConfig Axx::UserConfig

namespace {
using Vector = std::array<u64, 2>;
}

std::optional<AxxEmitX64::DoNotFastmemMarker> AxxEmitX64::ShouldFastmem(AxxEmitContext& ctx, IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !exception_handler.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.Location(), inst->GetName());
    if (do_not_fastmem.count(marker) > 0) {
        return std::nullopt;
    }
    return marker;
}

FakeCall AxxEmitX64::FastmemCallback(u64 rip_) {
    const FastmemPatchInfo* iter = fastmem_patch_info.Lookup(rip_);

    if (!iter) {
        fmt::print("dynarmic: Segfault happened within JITted code at rip = {:016x}\n", rip_);
        fmt::print("Segfault wasn't at a fastmem patch location!\n");
        fmt::print("Now dumping code.......\n\n");
        Common::DumpDisassembledX64((void*)(rip_ & ~u64(0xFFF)), 0x1000);
        ASSERT_FALSE("iter != fastmem_patch_info.end()");
    }

    FakeCall result{
        .call_rip = iter->callback,
        .ret_rip = iter->resume_rip,
    };
    PrepareFastmemCall(rip_, result);
    FoldedFaultAdjust(rip_, result);

    if (const auto mit = fastmem_recompile_markers.find(rip_); mit != fastmem_recompile_markers.end()) {
        const auto marker = mit->second;
        do_not_fastmem.insert(marker);
        InvalidateBasicBlocks({std::get<0>(marker)});
    }
    FinishFastmemCall(result);

    return result;
}

// x86Sim: a folded access ([base + disp], EmitContext::folded_adds) faulted: its fallback reads the address from one
// register. That is base, given back by folded_fixups after the call; or, when base is a guest register (pinned), another
// one with the fallback for it, as the callback may show the guest its registers (a signal handler's, a crash report's).
// Only folded accesses are fastmem sites with a displacement or an index (the others are [vaddr], or [r13 + vaddr] where
// nothing is folded and there are no folded_fixups).
void AxxEmitX64::FoldedFaultAdjust(u64 rip, FakeCall& fc) {
    ZydisDecoder decoder;
    ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction ins;
    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, reinterpret_cast<const void*>(rip), 15, &ins, ops))) {
        return;
    }
    const ZydisDecodedOperand* mem = nullptr;
    for (size_t i = 0; i < ins.operand_count_visible; i++) {
        if (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            mem = &ops[i];
        }
    }
    if (!mem || (mem->mem.disp.value == 0 && mem->mem.index == ZYDIS_REGISTER_NONE) || ZydisRegisterGetWidth(ZYDIS_MACHINE_MODE_LONG_64, mem->mem.base) != 64) {
        return;
    }
    const int reg = ZydisRegisterGetId(mem->mem.base);
    if (reg < 0 || reg >= 16 || !folded_fixups[reg]) {
        return;
    }
    int address_reg = reg;
    const auto pinned = [this](int host) { return IsPinnedHost(host) || host == A64::PinnedRegisters::hosts.back(); };  // (in a loop: LoopMap)
    if (pinned(reg)) {
        for (const auto* fallbacks : {&read_fallbacks, &write_fallbacks}) {
            if (const auto key = fallbacks->KeyOf(fc.call_rip)) {
                const auto [ordered, bitsize, vaddr_idx, value_idx] = *key;
                for (address_reg = 0; address_reg == 4 || address_reg == value_idx || pinned(address_reg);) {
                    address_reg++;
                }
                fc.call_rip = mcl::bit_cast<u64>((*fallbacks)[std::make_tuple(ordered, bitsize, address_reg, value_idx)]);
            }
        }
    }
    fc.address_reg = address_reg;
    fc.base_reg = reg;
    if (mem->mem.index != ZYDIS_REGISTER_NONE) {
        fc.index_reg = ZydisRegisterGetId(mem->mem.index);
        fc.scale = mem->mem.scale;
    }
    fc.disp = mem->mem.disp.value;
    fc.fixup_rip = folded_fixups[address_reg];
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryRead(AxxEmitContext& ctx, IR::Inst* inst) {
    const bool indexed = ctx.ComputedAtUse(inst->GetArg(1));
    auto args = ctx.reg_alloc.GetArgumentInfo(inst, indexed ? std::optional<size_t>{1} : std::nullopt);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            code.CallFunction(memory_read_128);
            ctx.reg_alloc.DefineValue(inst, xmm1);
        } else {
            ctx.reg_alloc.HostCall(inst, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    // The address must not go to the guest register that the result is hinted to: if the load faults, that one is gone
    const auto result_hint = std::exchange(ctx.reg_alloc.result_hint, std::nullopt);
    const auto sum = indexed ? std::optional{ctx.UseSum(inst->GetArg(1).GetInst())} : std::nullopt;
    const auto near = !ordered && ctx.folds_addresses && args[1].IsImmediate() ? ctx.reg_alloc.UseNearConstant(args[1].GetImmediateU64()) : std::nullopt;
    const s32 disp = near ? near->second : ctx.FoldedDisp(inst->GetArg(1));
    const Xbyak::Reg64 vaddr = sum ? sum->base : near ? near->first : ctx.reg_alloc.UseGpr(args[1]);
    ctx.reg_alloc.result_hint = result_hint;
    const bool to_xmm = (bitsize == 32 || bitsize == 64) && std::find(ctx.xmm_loads.begin(), ctx.xmm_loads.end(), inst) != ctx.xmm_loads.end();
    if (to_xmm) {
        const Xbyak::Xmm value = ctx.reg_alloc.ScratchXmm();
        const u64 at = code.getCurr<u64>();
        const Xbyak::RegExp from = sum ? sum->address : vaddr + disp;
        bitsize == 32 ? code.vmovd(value, dword[from]) : code.vmovq(value, qword[from]);
        AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(read_fallbacks[std::make_tuple(false, bitsize + kInXmm, vaddr.getIdx(), value.getIdx())])});
        ctx.reg_alloc.DefineValue(inst, value);
        ctx.upper_zero.emplace_back(inst, bitsize);
        return;
    }
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ResultGpr().getIdx();

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    const bool checks = ChecksAddress(ctx) || !fastmem_marker || conf.check_halt_on_memory_access;
    SharedLabel abort = checks ? GenSharedLabel() : nullptr, end = checks ? GenSharedLabel() : nullptr;
    Xbyak::Label unused;

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto src_ptr = EmitFastmemVAddr(code, ctx, abort ? *abort : unused, vaddr, require_abort_handling);
        ASSERT(checks || !require_abort_handling);
        ASSERT((disp == 0 && !sum) || (!require_abort_handling && !ordered));

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, sum ? sum->address : src_ptr + disp, ordered);

        if (!require_abort_handling && !conf.check_halt_on_memory_access) {
            // x86Sim RAM 3: no inline check, so no out-of-line stub: a fault calls the fallback and returns here.
            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }
        } else ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            CallFallback(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto src_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            CallFallback(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    if (end) {
        code.L(*end);
    }

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryWrite(AxxEmitContext& ctx, IR::Inst* inst) {
    const bool indexed = ctx.ComputedAtUse(inst->GetArg(1));
    auto args = ctx.reg_alloc.GetArgumentInfo(inst, indexed ? std::optional<size_t>{1} : std::nullopt);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.Use(args[1], ABI_PARAM2);
            ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
            ctx.reg_alloc.EndOfAllocScope();
            ctx.reg_alloc.HostCall(nullptr);
            code.CallFunction(memory_write_128);
        } else {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
        }
        if (ordered) {
            code.mfence();
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    auto sum = indexed ? std::optional{ctx.UseSum(inst->GetArg(1).GetInst())} : std::nullopt;
    const auto near = !ordered && ctx.folds_addresses && args[1].IsImmediate() ? ctx.reg_alloc.UseNearConstant(args[1].GetImmediateU64()) : std::nullopt;
    s32 disp = near ? near->second : ctx.FoldedDisp(inst->GetArg(1));
    Xbyak::Reg64 vaddr = sum ? sum->base : near ? near->first : ctx.reg_alloc.UseGpr(args[1]);
    if constexpr (bitsize != 128) {
        if (!ordered && ctx.folds_addresses && args[2].IsImmediate() && args[2].GetImmediateU64() == 0) {  // STR XZR
            const u64 at = code.getCurr<u64>();
            code.mov(Xbyak::AddressFrame{bitsize}[sum ? sum->address : vaddr + disp], 0);
            AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(write_fallbacks[std::make_tuple(false, bitsize, vaddr.getIdx(), int{kZeroValue})])});
            return;
        }
    }
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (!ordered && ctx.folds_addresses && args[2].IsInXmm() && code.HasHostFeature(HostFeature::AVX)) {
            const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(args[2]);
            const u64 at = code.getCurr<u64>();
            const Xbyak::RegExp to = sum ? sum->address : vaddr + disp;
            bitsize == 32 ? code.vmovd(dword[to], value) : code.vmovq(qword[to], value);
            AddFastmemSite(at, FastmemPatchInfo{code.getCurr<u64>(), mcl::bit_cast<u64>(write_fallbacks[std::make_tuple(false, bitsize + kInXmm, vaddr.getIdx(), value.getIdx())])});
            return;
        }
    }
    const int value_idx = bitsize == 128
                            ? ctx.reg_alloc.UseXmm(args[2]).getIdx()
                            : (ordered ? ctx.reg_alloc.UseScratchGpr(args[2]).getIdx() : ctx.reg_alloc.UseGpr(args[2]).getIdx());
    if ((disp != 0 || sum) && bitsize != 128 && value_idx == vaddr.getIdx()) {
        // x86Sim: the value is the base (str x1, [x1, #8]): the fault fixup would change it too
        const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
        code.lea(tmp, ptr[sum ? sum->address : vaddr + disp]);
        vaddr = tmp;
        disp = 0;
        sum.reset();
    }

    const auto wrapped_fn = write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    const bool checks = ChecksAddress(ctx) || !fastmem_marker || conf.check_halt_on_memory_access;
    SharedLabel abort = checks ? GenSharedLabel() : nullptr, end = checks ? GenSharedLabel() : nullptr;
    Xbyak::Label unused;

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto dest_ptr = EmitFastmemVAddr(code, ctx, abort ? *abort : unused, vaddr, require_abort_handling);
        ASSERT(checks || !require_abort_handling);
        ASSERT((disp == 0 && !sum) || (!require_abort_handling && !ordered));

        const auto location = EmitWriteMemoryMov<bitsize>(code, sum ? sum->address : dest_ptr + disp, value_idx, ordered);

        if (!require_abort_handling && !conf.check_halt_on_memory_access) {
            // x86Sim RAM 3: no inline check, so no out-of-line stub: a fault calls the fallback and returns here.
            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }
        } else ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            CallFallback(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto dest_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            CallFallback(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    if (end) {
        code.L(*end);
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    ASSERT_MSG(!SharedTranslations(conf), "shared translations need fastmem_exclusive_access");
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        ctx.reg_alloc.HostCall(inst, {}, args[1]);

        code.mov(code.byte[r15 + AxxJSO(exclusive_state)], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr) -> T {
                return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
    } else {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(nullptr);

        code.mov(code.byte[r15 + AxxJSO(exclusive_state)], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& ret) {
                ret = conf.global_monitor->ReadAndMark<Vector>(conf.processor_id, vaddr, [&]() -> Vector {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);

        ctx.reg_alloc.DefineValue(inst, result);
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    ASSERT_MSG(!SharedTranslations(conf), "shared translations need fastmem_exclusive_access");
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2]);
    } else {
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(inst);
    }

    Xbyak::Label end;

    code.mov(code.ABI_RETURN, u32(1));
    code.cmp(code.byte[r15 + AxxJSO(exclusive_state)], u8(0));
    code.je(end);
    code.mov(code.byte[r15 + AxxJSO(exclusive_state)], u8(0));
    code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, T value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                                    [&](T expected) -> bool {
                                                                        return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                    })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
    } else {
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.movaps(xword[code.ABI_PARAM3], xmm1);
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<Vector>(conf.processor_id, vaddr,
                                                                         [&](Vector expected) -> bool {
                                                                             return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                         })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);
    }
    code.L(end);

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveReadMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    if constexpr (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ScratchGpr().getIdx();
    const auto tmp = OwnReservation(ctx) ? std::nullopt : std::optional{ctx.reg_alloc.ScratchGpr()};
    const auto tmp2 = tmp ? std::optional{ctx.reg_alloc.ScratchGpr()} : std::nullopt;

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    if (tmp) {
        EmitExclusiveLock(code, conf, *tmp, tmp2->cvt32());
    }

    code.mov(code.byte[r15 + AxxJSO(exclusive_state)], u8(1));
    code.mov(qword[EmitExclusiveSlot(code, conf, tmp, false)], vaddr);
    if (ExclusiveVersions(ctx)) {
        EmitExclusiveVersionRead(code, vaddr, bitsize == 128 ? rax : Xbyak::Reg64{value_idx});
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        const bool checks = ChecksAddress(ctx);
        SharedLabel abort = checks ? GenSharedLabel() : nullptr, end = checks ? GenSharedLabel() : nullptr;
        Xbyak::Label unused;
        bool require_abort_handling = false;

        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        const u64 loc = mcl::bit_cast<u64>(location);
        AddFastmemSite(loc, FastmemPatchInfo{
            mcl::bit_cast<u64>(code.getCurr()),
            mcl::bit_cast<u64>(wrapped_fn),
        });
        if (conf.recompile_on_exclusive_fastmem_failure) {
            fastmem_recompile_markers.emplace(loc, *fastmem_marker);
        }

        if (require_abort_handling) {
            code.L(*end);
            ctx.deferred_emits.emplace_back([=, this] {
                code.L(*abort);
                CallFallback(wrapped_fn);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        CallFallback(wrapped_fn);
    }

    EmitWriteMemoryMov<bitsize>(code, EmitExclusiveSlot(code, conf, tmp, true), value_idx, false);

    if (tmp) {
        EmitExclusiveUnlock(code, conf, *tmp, tmp2->cvt32());
    }

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveWriteMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    const auto value = [&] {
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
            return ctx.reg_alloc.UseXmm(args[2]);
        } else {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            return ctx.reg_alloc.UseGpr(args[2]);
        }
    }();
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const auto tmp = OwnReservation(ctx) ? std::nullopt : std::optional{ctx.reg_alloc.ScratchGpr()};
    const Xbyak::Reg32 status = tmp ? ctx.reg_alloc.ScratchGpr().cvt32() : eax;  // (eax: the unlock below needs it)
    // For the check of the address, which is only on one of the ways through this code: no register can be taken there
    const auto address_tmp = !tmp && ctx.checked_memory ? std::optional{ctx.reg_alloc.ScratchGpr()} : tmp;

    const bool versions = ExclusiveVersions(ctx);
    const Xbyak::Reg64 version_ptr = !versions || bitsize == 128 ? rbx : ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg32 next_version = !versions || bitsize == 128 ? ecx : ctx.reg_alloc.ScratchGpr().cvt32();

    const auto wrapped_fn = exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value.getIdx())];

    if (tmp) {
        EmitExclusiveLock(code, conf, *tmp, eax);
    }

    SharedLabel end = GenSharedLabel(), stored = GenSharedLabel();

    const auto address_slot = EmitExclusiveSlot(code, conf, tmp, false);
    code.mov(status, u32(1));
    code.cmp(code.byte[r15 + AxxJSO(exclusive_state)], u8(0));
    code.je(*end, code.T_NEAR);
    code.cmp(qword[address_slot], vaddr);
    code.jne(*end, code.T_NEAR);

    if (tmp) {
        EmitExclusiveTestAndClear(code, conf, vaddr, *tmp, rax);
    }

    code.mov(code.byte[r15 + AxxJSO(exclusive_state)], u8(0));
    if (versions) {
        SharedLabel other = GenSharedLabel();
        EmitExclusiveVersionBegin(code, version_ptr, next_version, *other);
        ctx.deferred_emits.emplace_back([=, this] {
            code.L(*other);
            EmitExclusiveVersionOther(code, version_ptr, next_version);
            code.mov(status, u32(1));
            code.jmp(*end, code.T_NEAR);
        });
    }
    const auto value_slot = EmitExclusiveSlot(code, conf, tmp, true);

    if constexpr (bitsize == 128) {
        code.mov(rax, qword[value_slot + 0]);
        code.mov(rdx, qword[value_slot + 8]);
        if (code.HasHostFeature(HostFeature::SSE41)) {
            code.movq(rbx, value);
            code.pextrq(rcx, value, 1);
        } else {
            code.movaps(xmm0, value);
            code.movq(rbx, xmm0);
            code.punpckhqdq(xmm0, xmm0);
            code.movq(rcx, xmm0);
        }
    } else {
        EmitReadMemoryMov<bitsize>(code, rax.getIdx(), value_slot, false);
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = GenSharedLabel();
        bool require_abort_handling = false;

        const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling, address_tmp);

        const auto location = code.getCurr();

        if constexpr (bitsize == 128) {
            code.lock();
            code.cmpxchg16b(ptr[dest_ptr]);
        } else {
            switch (bitsize) {
            case 8:
                code.lock();
                code.cmpxchg(code.byte[dest_ptr], value.cvt8());
                break;
            case 16:
                code.lock();
                code.cmpxchg(word[dest_ptr], value.cvt16());
                break;
            case 32:
                code.lock();
                code.cmpxchg(dword[dest_ptr], value.cvt32());
                break;
            case 64:
                code.lock();
                code.cmpxchg(qword[dest_ptr], value.cvt64());
                break;
            default:
                UNREACHABLE();
            }
        }

        code.setnz(status.cvt8());
        if (!tmp) {
            code.movzx(status, status.cvt8());
        }

        ctx.deferred_emits.emplace_back([=, this] {
            code.L(*abort);
            CallFallback(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_exclusive_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            code.cmp(al, 0);
            code.setz(status.cvt8());
            code.movzx(status.cvt32(), status.cvt8());
            code.jmp(*stored, code.T_NEAR);
        });
    } else {
        CallFallback(wrapped_fn);
        code.cmp(al, 0);
        code.setz(status.cvt8());
        code.movzx(status.cvt32(), status.cvt8());
    }

    code.L(*stored);
    if (versions) {
        if constexpr (bitsize == 128) {  // cmpxchg16b had both registers
            code.mov(version_ptr, qword[r15 + JSO(own_excl_version_ptr)]);
            code.mov(next_version, dword[r15 + JSO(own_excl_version)]);
            code.inc(next_version);
        }
        EmitExclusiveVersionEnd(code, version_ptr, next_version);
    }

    code.L(*end);

    if (tmp) {
        EmitExclusiveUnlock(code, conf, *tmp, eax);
    }

    ctx.reg_alloc.DefineValue(inst, status);

    EmitCheckMemoryAbort(ctx, inst);
}

#undef AxxEmitX64
#undef AxxEmitContext
#undef AxxJitState
#undef AxxUserConfig
