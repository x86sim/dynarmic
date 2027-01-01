/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/vma_name.h"
#include <sys/mman.h>
#include "dynarmic/backend/x64/emit_x64.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>

#include <mcl/assert.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/backend/x64/verbose_debugging_output.h"
#include "dynarmic/common/variant_util.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

EmitContext::EmitContext(RegAlloc& reg_alloc, IR::Block& block)
        : reg_alloc(reg_alloc), block(block) {}

EmitContext::~EmitContext() = default;

Xbyak::Address EmitContext::QC(BlockOfCode& code, const Xbyak::AddressFrame& size) {
    const bool mask = &size == &code.dword;
    const size_t slot = qc_turns[mask]++ % (qc_slots / 2) + (mask ? qc_slots / 2 : 0);
    return size[code.r15 + code.GetJitStateInfo().offsetof_fpsr_qc + slot * sizeof(u32)];
}

EmitContext::Sum EmitContext::UseSum(IR::Inst* add) {
    const bool scaled = ComputedAtUse(add->GetArg(1));
    auto args = reg_alloc.GetArgumentInfo(add, scaled ? std::optional<size_t>{1} : std::nullopt);
    const Xbyak::Reg64 base = reg_alloc.UseGpr(args[0]);
    if (!scaled) {
        return {base, base + reg_alloc.UseGpr(args[1])};
    }
    IR::Inst* const shift = add->GetArg(1).GetInst();
    auto shift_args = reg_alloc.GetArgumentInfo(shift);
    return {base, base + reg_alloc.UseGpr(shift_args[0]) * (1 << shift->GetArg(1).GetU8())};
}

void EmitContext::EraseInstruction(IR::Inst* inst) {
    block.Instructions().erase(inst);
    inst->ClearArgs();
}

EmitX64::EmitX64(BlockOfCode& code)
        : code(code) {
    exception_handler.Register(code);
    // x86Sim (Speed 11): 32 B buckets, filled to at most 0.5 by default (SpringBoard: 16 MB for 210k blocks). Lookups
    // here are on the locked path only (the dispatcher uses lf_map).
    block_descriptors.max_load_factor(0.9f);
}

EmitX64::~EmitX64() = default;

EmitX64::LockFreeBlockMap::Table* EmitX64::LockFreeBlockMap::Alloc(size_t n) {
    void* p = mmap(nullptr, 16 + n * sizeof(Entry), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ASSERT(p != MAP_FAILED);
    NameVma(p, 16 + n * sizeof(Entry), "a64:lfmap");
    Table* t = static_cast<Table*>(p);  // zero pages == empty entries
    t->mask = n - 1;
    return t;
}

EmitX64::LockFreeBlockMap::LockFreeBlockMap() {
    table.store(Alloc(kFirstSize), std::memory_order_release);  // most programs have few blocks of their own; it grows
}

EmitX64::LockFreeBlockMap::~LockFreeBlockMap() {
    Table* t = table.load();
    munmap(t, 16 + (t->mask + 1) * sizeof(Entry));
}

void EmitX64::LockFreeBlockMap::Insert(Table* t, u64 k, CodePtr c) {
    for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
        const u64 e = t->e[i].key.load(std::memory_order_relaxed);
        if (e == k) {
            t->e[i].code.store(c, std::memory_order_release);
            return;
        }
        if (e == 0) {
            t->e[i].code.store(c, std::memory_order_relaxed);
            t->e[i].key.store(k, std::memory_order_release);
            return;
        }
    }
}

void EmitX64::LockFreeBlockMap::Set(u64 k, CodePtr c) {
    if (!k) return;
    Table* t = table.load(std::memory_order_relaxed);
    if (!c) {
        // Removal: clear the code pointer, keep the key (probe chains of concurrent readers stay intact).
        for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
            const u64 e = t->e[i].key.load(std::memory_order_relaxed);
            if (e == k) t->e[i].code.store(nullptr, std::memory_order_release);
            if (e == k || e == 0) return;
        }
    }
    // x86Sim (Speed 10): grow at 75% load (was 50%: the table sat 25-50% full, SpringBoard's at 32 MB). Linear
    // probing at 75% costs ~2.5 probes per hit, ~8 per miss; misses go on to translate anyway.
    if ((used + 1) * 4 > (t->mask + 1) * 3) {
        const size_t n = (t->mask + 1) * 2;
        Table* nt = Alloc(n);
        used = 0;
        for (size_t i = 0; i <= t->mask; i++) {
            const u64 e = t->e[i].key.load(std::memory_order_relaxed);
            CodePtr ec = t->e[i].code.load(std::memory_order_relaxed);
            if (e && ec) {
                Insert(nt, e, ec);
                used++;
            }
        }
        table.store(nt, std::memory_order_release);
        // Readers still in t see zeros (miss) from here on; the mapping is never unmapped.
        madvise(t, 16 + (t->mask + 1) * sizeof(Entry), MADV_DONTNEED);
        t = nt;
    }
    for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
        const u64 e = t->e[i].key.load(std::memory_order_relaxed);
        if (e == k) break;
        if (e == 0) {
            used++;
            break;
        }
    }
    Insert(t, k, c);
}

EmitX64::StaticSlotMap::Table* EmitX64::StaticSlotMap::Alloc(size_t n) {
    void* p = mmap(nullptr, 16 + n * sizeof(u64), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    ASSERT(p != MAP_FAILED);
    NameVma(p, 16 + n * sizeof(u64), "a64:slmap");
    Table* t = static_cast<Table*>(p);
    t->mask = n - 1;
    return t;
}

EmitX64::StaticSlotMap::StaticSlotMap() {
    table.store(Alloc(size_t{1} << 12), std::memory_order_release);
}

EmitX64::StaticSlotMap::~StaticSlotMap() {
    Table* t = table.load();
    munmap(t, 16 + (t->mask + 1) * sizeof(u64));
}

void EmitX64::StaticSlotMap::Set(u64 k, u32 idx, const u64* descs, size_t stride) {
    Table* t = table.load(std::memory_order_relaxed);
    if ((used + 1) * 4 > (t->mask + 1) * 3) {
        const size_t n = (t->mask + 1) * 2;
        Table* nt = Alloc(n);
        used = 0;
        for (size_t i = 0; i <= t->mask; i++) {
            const u64 e = t->e[i].load(std::memory_order_relaxed);
            if (!e || (e & 0x80000000u)) continue;
            const u64 key = descs[(static_cast<u32>(e & 0x7fffffff) - 1) * stride];
            for (size_t j = Hash(key) & nt->mask;; j = (j + 1) & nt->mask) {
                if (!nt->e[j].load(std::memory_order_relaxed)) {
                    nt->e[j].store(e, std::memory_order_relaxed);
                    break;
                }
            }
            used++;
        }
        table.store(nt, std::memory_order_release);
        madvise(t, 16 + (t->mask + 1) * sizeof(u64), MADV_DONTNEED);
        t = nt;
    }
    const u64 v = Fp(k) | (idx + 1);
    for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
        const u64 e = t->e[i].load(std::memory_order_relaxed);
        if (e == v) return;
        if (e == 0) {
            t->e[i].store(v, std::memory_order_release);
            used++;
            return;
        }
    }
}

bool EmitX64::StaticSlotMap::Has(u64 k, u32 idx) const {
    const Table* t = table.load(std::memory_order_acquire);
    const u64 v = Fp(k) | (idx + 1);
    for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
        const u64 e = t->e[i].load(std::memory_order_acquire);
        if (e == 0 || e == v) return e != 0;
    }
}

void EmitX64::StaticSlotMap::Kill(u64 k, u32 idx) {
    Table* t = table.load(std::memory_order_relaxed);
    const u64 v = Fp(k) | (idx + 1);
    for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
        const u64 e = t->e[i].load(std::memory_order_relaxed);
        if (e == 0) return;
        if (e == v) {
            t->e[i].store(e | 0x80000000u, std::memory_order_release);
            return;
        }
    }
}

void EmitX64::StaticSlotMap::Clear() {
    Table* t = table.load(std::memory_order_relaxed);
    for (size_t i = 0; i <= t->mask; i++) {
        if (const u64 e = t->e[i].load(std::memory_order_relaxed)) t->e[i].store(e | 0x80000000u, std::memory_order_release);
    }
}

void EmitX64::LockFreeBlockMap::Release() {
    if (!used) {
        return;
    }
    Table* t = table.load(std::memory_order_relaxed);
    const size_t n = t->mask + 1;
    if (n > kFirstSize) {
        table.store(Alloc(kFirstSize), std::memory_order_release);
    }
    // Readers still in t see zeros (miss), its mask among them; the mapping is never unmapped.
    madvise(t, 16 + n * sizeof(Entry), MADV_DONTNEED);
    if (n == kFirstSize) {
        t->mask = n - 1;
    }
    used = 0;
}

void EmitX64::LockFreeBlockMap::Clear() {
    Table* t = table.load(std::memory_order_relaxed);
    for (size_t i = 0; i <= t->mask; i++) {
        if (t->e[i].key.load(std::memory_order_relaxed)) t->e[i].code.store(nullptr, std::memory_order_release);
    }
}

std::optional<EmitX64::BlockDescriptor> EmitX64::GetBasicBlock(IR::LocationDescriptor descriptor) {
    const auto iter = block_descriptors.find(descriptor);
    if (iter != block_descriptors.end()) {
        return iter->second;
    }
    if (static_image.active) {
        const size_t i = static_image.Index(descriptor.Value());
        if (i < static_image.n_blocks && !static_image.Dead(i)) {
            const auto& b = static_image.blocks[i];
            const BlockDescriptor bd{static_image.code_begin + b.off, b.size, 1};
            if (!sl_map.Has(descriptor.Value(), static_cast<u32>(i))) {
                sl_map.Set(descriptor.Value(), static_cast<u32>(i), reinterpret_cast<const u64*>(static_image.blocks),
                           sizeof(StaticImage::Block) / sizeof(u64));
                static_image.registered++;
            }
            return bd;
        }
    }
    return std::nullopt;
}

u64 EmitX64::OwnerOf(CodePtr ep) const {
    for (const auto& [desc, bd] : block_descriptors) {
        if (bd.entrypoint == ep) {
            return desc.Value();
        }
    }
    if (static_image.active) {
        for (size_t i = 0; i < static_image.n_blocks; i++) {
            if (static_image.code_begin + static_image.blocks[i].off == ep) {
                return static_image.blocks[i].desc | (static_image.Dead(i) ? (u64{1} << 63) : 0);
            }
        }
    }
    return 0;
}

size_t EmitX64::StaticImage::Index(u64 desc) const {
    const Block key{desc, 0, 0};
    const Block *lo = blocks, *hi = blocks + n_blocks;
    if (pages) {
        const u64 p = (Pc(desc) >> 12) - first_page;
        if (p >= n_pages) {
            return n_blocks;
        }
        hi = blocks + pages[p + 1];
        lo = blocks + pages[p];
    }
    const Block* it = std::lower_bound(lo, hi, key, BlockLess);
    return it != hi && it->desc == desc ? static_cast<size_t>(it - blocks) : n_blocks;
}

void EmitX64::StaticImage::BuildPages() {
    own_pages.clear();
    pages = nullptr;
    first_page = n_pages = 0;
    if (!n_blocks) {
        return;
    }
    const u64 first = Pc(blocks[0].desc) >> 12, count = (Pc(blocks[n_blocks - 1].desc) >> 12) - first + 1;
    if (count > kMaxPages) {
        return;
    }
    own_pages.reserve(count + 1);
    for (size_t i = 0; i < n_blocks; i++) {
        own_pages.resize((Pc(blocks[i].desc) >> 12) - first + 1, static_cast<u32>(i));  // of this page and the empty ones before it
    }
    own_pages.push_back(static_cast<u32>(n_blocks));
    pages = own_pages.data();
    first_page = first;
    n_pages = count;
}

std::pair<const EmitX64::StaticImage::Link*, const EmitX64::StaticImage::Link*> EmitX64::StaticImage::Sites(u64 target) const {
    const Link* lo = std::lower_bound(links, links + n_links, target, [](const Link& l, u64 t) { return l.target < t; });
    const Link* hi = lo;
    while (hi != links + n_links && hi->target == target) {
        hi++;
    }
    return {lo, hi};
}

void EmitX64::StaticImage::Reset() {
    if (map) {
        munmap(map, map_len);
    }
    *this = StaticImage{};
}

void EmitX64::StaticImage::KillAll() {
    if (!active || all_dead) {
        return;
    }
    std::memset(dead.w, 0xFF, dead.size() * sizeof(u64));
    registered = 0;
    all_dead = true;
}

void EmitX64::WriteRel32(CodePtr site, CodePtr target_code_ptr, s32 stub) {
    const u8* const end = reinterpret_cast<const u8*>(site) + 4;
    if (!target_code_ptr || !BlockOfCode::InRel32Reach(end, target_code_ptr)) {
        target_code_ptr = reinterpret_cast<const u8*>(site) + stub;
    }
    const s32 rel32 = static_cast<s32>(reinterpret_cast<const u8*>(target_code_ptr) - end);
    // A jump to what starts right behind it is a nop as long, or else the host has a branch to predict there, and large programs have more
    // of those than it keeps track of. The two forms take each other's place in one store as well.
    const u64 opcode = reinterpret_cast<u64>(site) - 1;
    const u8 first = *reinterpret_cast<const u8*>(opcode);
    if ((first == 0xE9 || first == kNop5[0]) && IsWithin8(opcode)) {
        u64* const word = reinterpret_cast<u64*>(opcode & ~u64(7));
        const u64 old = __atomic_load_n(word, __ATOMIC_RELAXED);
        std::array<u8, 8> bytes = mcl::bit_cast<std::array<u8, 8>>(old);
        u8* const instruction = bytes.data() + (opcode & 7);
        if (rel32 == 0) {
            std::memcpy(instruction, kNop5.data(), 5);
        } else {
            instruction[0] = 0xE9;
            std::memcpy(instruction + 1, &rel32, 4);
        }
        if (const u64 now = mcl::bit_cast<u64>(bytes); now != old) {
            __atomic_store_n(word, now, __ATOMIC_RELEASE);
        }
        return;
    }
    s32* const at = reinterpret_cast<s32*>(reinterpret_cast<u64>(site));
    ASSERT((reinterpret_cast<u64>(at) & 7) <= 4);  // within 8 aligned bytes: the store is atomic
    if (__atomic_load_n(at, __ATOMIC_RELAXED) != rel32) {  // no store when unchanged: an image's page stays shared
        __atomic_store_n(at, rel32, __ATOMIC_RELEASE);
    }
}

void EmitX64::PatchSite(PatchInformation::Kind kind, CodePtr location, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr, s32 stub) {
    code.SetCodePtr(location);
    switch (kind) {
    case PatchInformation::JG:
        EmitPatchJg(target_desc, target_code_ptr);
        break;
    case PatchInformation::JZ:
        EmitPatchJz(target_desc, target_code_ptr);
        break;
    case PatchInformation::JMP:
        EmitPatchJmp(target_desc, target_code_ptr);
        break;
    case PatchInformation::MOV_RCX:
        EmitPatchMovRcx(target_code_ptr);
        break;
    case PatchInformation::REL32:
        WriteRel32(location, target_code_ptr, stub);
        break;
    case PatchInformation::JOINED:
        break;
    }
}

void EmitX64::PatchStaticSites(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    // x86Sim RAM 14: image sites are not linked to code outside the image (live-translated blocks) unless
    // X86SIM_A64_IMAGE_LIVE_LINK=1. Each such link wrote into a page of the mapped image and made it a private copy:
    // ~20 MB per daemon, ~1 GB per iPhone. Unlinked, the exit goes through the dispatcher (fast dispatch table).
    static const bool live_link = [] { const char* e = std::getenv("X86SIM_A64_IMAGE_LIVE_LINK"); return e && std::atoi(e) == 1; }();
    if (target_code_ptr && !live_link && static_image.Index(target_desc.Value()) >= static_image.n_blocks) {
        return;
    }
    const auto [lo, hi] = static_image.Sites(target_desc.Value());
    for (const auto* l = lo; l != hi; l++) {
        PatchSite(l->Kind(), static_image.code_begin + l->site_off, target_desc, target_code_ptr, l->Stub());
    }
}

void EmitX64::EmitVoid(EmitContext&, IR::Inst*) {
}

void EmitX64::EmitIdentity(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!args[0].IsImmediate()) {
        ctx.reg_alloc.DefineValue(inst, args[0]);
    }
}

void EmitX64::EmitBreakpoint(EmitContext&, IR::Inst*) {
    code.int3();
}

void EmitX64::EmitCallHostFunction(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, args[1], args[2], args[3]);
    code.mov(rax, args[0].GetImmediateU64());
    code.call(rax);
}

void EmitX64::PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target) {
    using namespace Xbyak::util;

    const auto block = GetBasicBlock(target);
    CodePtr target_code_ptr = block ? block->entrypoint : nullptr;  // x86Sim Perf 1: EmitPatchMovRcx picks the unlinked form

    code.mov(index_reg.cvt32(), dword[r15 + code.GetJitStateInfo().offsetof_rsb_ptr]);

    code.mov(loc_desc_reg, target.Value());

    patch_information.Add(target, PatchInformation::MOV_RCX, code.getCurr());
    EmitPatchMovRcx(target_code_ptr);

    code.mov(qword[r15 + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_location_descriptors], loc_desc_reg);
    code.mov(qword[r15 + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_codeptrs], rcx);

    code.add(index_reg.cvt32(), 1);
    code.and_(index_reg.cvt32(), u32(code.GetJitStateInfo().rsb_ptr_mask));
    code.mov(dword[r15 + code.GetJitStateInfo().offsetof_rsb_ptr], index_reg.cvt32());
}

void EmitX64::EmitVerboseDebuggingOutput(RegAlloc& reg_alloc) {
    code.sub(rsp, sizeof(RegisterData));
    code.stmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i], Xbyak::Reg64{i});
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i], Xbyak::Xmm{i});
    }
    code.lea(rax, ptr[rsp + sizeof(RegisterData) + offsetof(StackLayout, spill)]);
    code.mov(xword[rsp + offsetof(RegisterData, spill)], rax);

    reg_alloc.EmitVerboseDebuggingOutput();

    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(Xbyak::Reg64{i}, qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i]);
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(Xbyak::Xmm{i}, xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i]);
    }
    code.ldmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    code.add(rsp, sizeof(RegisterData));
}

void EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u64 unique_hash_of_target = args[0].GetImmediateU64();

    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    const Xbyak::Reg64 loc_desc_reg = ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 index_reg = ctx.reg_alloc.ScratchGpr();

    PushRSBHelper(loc_desc_reg, index_reg, IR::LocationDescriptor{unique_hash_of_target});
}

void EmitX64::EmitGetCarryFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetOverflowFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetGEFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetUpperFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetLowerFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetNZFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    const Xbyak::Reg64 nz = ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(args[0]).changeBit(bitsize);
    code.test(value, value);
    code.lahf();
    code.movzx(eax, ah);
    ctx.reg_alloc.DefineValue(inst, nz);
}

void EmitX64::EmitGetNZCVFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    const bool tested = ctx.ComputedAtUse(inst->GetArg(0));  // And32 / And64 whose result nothing reads: a test
    auto args = ctx.reg_alloc.GetArgumentInfo(tested ? inst->GetArg(0).GetInst() : inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    if (tested) {
        if (!ctx.FlagsOnly(inst)) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        }
        const bool narrow = bitsize == 32 || (args[1].FitsInImmediateS32() && args[1].GetImmediateU64() <= 0x7FFF'FFFF);  // N is 0 for both
        OpArg b = args[1].IsImmediate() && (narrow || args[1].FitsInImmediateS32()) ? OpArg{Xbyak::Reg64{0}} : OpArg{ctx.reg_alloc.UseGpr(args[1])};
        const bool immediate = args[1].IsImmediate() && (narrow || args[1].FitsInImmediateS32());
        OpArg a = ctx.reg_alloc.UseOpArg(args[0]);
        a.setBit(narrow && immediate ? 32 : bitsize);
        if (immediate) {
            code.test(*a, static_cast<u32>(args[1].GetImmediateU64()));
        } else {
            b.setBit(bitsize);
            code.test(*a, static_cast<const Xbyak::Reg&>(*b));
        }
        if (ctx.FlagsOnly(inst)) {
            ctx.reg_alloc.DefineUnread(inst);
            return;
        }
        if (code.GetJitStateInfo().nzcv_has_borrow) {
            code.stc();  // C is 0
        }
        code.lahf();
        code.mov(al, 0);
        ctx.reg_alloc.DefineValue(inst, rax);
        return;
    }
    const Xbyak::Reg64 nzcv = ctx.reg_alloc.ScratchGpr(HostLoc::RAX);  // (a mov at most)
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(args[0]).changeBit(bitsize);
    if (!HostFlagsAreOf(inst->GetArg(0))) {
        code.test(value, value);
    }
    if (ctx.FlagsOnly(inst)) {
        ctx.reg_alloc.DefineValue(inst, value);  // read by nobody
        return;
    }
    if (code.GetJitStateInfo().nzcv_has_borrow) {
        code.stc();  // C is 0
    }
    code.lahf();
    code.mov(al, 0);
    ctx.reg_alloc.DefineValue(inst, nzcv);
}

void EmitX64::EmitGetCFlagFromNZCV(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
        const u32 value = ((args[0].GetImmediateU32() >> 8) & 1) ^ u32(code.GetJitStateInfo().nzcv_has_borrow);
        code.mov(result, value);
        ctx.reg_alloc.DefineValue(inst, result);
    } else {
        const Xbyak::Reg32 result = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
        code.shr(result, 8);
        if (code.GetJitStateInfo().nzcv_has_borrow) {
            code.not_(result);
        }
        code.and_(result, 1);
        ctx.reg_alloc.DefineValue(inst, result);
    }
}

void EmitX64::EmitNZCVFromPackedFlags(EmitContext& ctx, IR::Inst* inst) {
    const u32 borrow = code.GetJitStateInfo().nzcv_has_borrow ? NZCV::x64_borrow : 0;
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.ScratchGpr().cvt32();
        u32 value = 0;
        value |= mcl::bit::get_bit<31>(args[0].GetImmediateU32()) ? (1 << 15) : 0;
        value |= mcl::bit::get_bit<30>(args[0].GetImmediateU32()) ? (1 << 14) : 0;
        value |= mcl::bit::get_bit<29>(args[0].GetImmediateU32()) ? (1 << 8) : 0;
        value |= mcl::bit::get_bit<28>(args[0].GetImmediateU32()) ? (1 << 0) : 0;
        value ^= borrow;
        code.mov(nzcv, value);
        ctx.reg_alloc.DefineValue(inst, nzcv);
    } else if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();

        code.shr(nzcv, 28);
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv, nzcv, tmp);
        if (borrow) {
            code.xor_(nzcv, borrow);
        }

        ctx.reg_alloc.DefineValue(inst, nzcv);
    } else {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

        code.shr(nzcv, 28);
        code.imul(nzcv, nzcv, NZCV::to_x64_multiplier);
        code.and_(nzcv, NZCV::x64_mask);
        if (borrow) {
            code.xor_(nzcv, borrow);
        }

        ctx.reg_alloc.DefineValue(inst, nzcv);
    }
}

void EmitX64::EmitAddCycles(size_t cycles) {
    ASSERT(cycles < std::numeric_limits<s32>::max());
    code.sub(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], static_cast<u32>(cycles));
}

int EmitX64::HostCC(IR::Cond cond, HostFlags kind) {
    enum : int { O, NO, B, AE, E, NE, BE, A, S, NS, P, NP, L, GE, LE, G };
    if (kind == HostFlags::FpAB || kind == HostFlags::FpBA) {
        // less: N; equal: ZC; greater: C; unordered: CV. ucomis: less CF, equal ZF, greater none, unordered ZF PF CF.
        const bool ab = kind == HostFlags::FpAB;
        switch (cond) {
        case IR::Cond::EQ: return kFpEqual;
        case IR::Cond::NE: return kFpNotEqual;
        case IR::Cond::VS: return P;
        case IR::Cond::VC: return NP;
        case IR::Cond::GT: return ab ? A : -1;
        case IR::Cond::LE: return ab ? BE : -1;
        case IR::Cond::GE: return ab ? AE : -1;
        case IR::Cond::LT: return ab ? B : -1;
        case IR::Cond::MI:
        case IR::Cond::CC: return ab ? -1 : A;
        case IR::Cond::PL:
        case IR::Cond::CS: return ab ? -1 : BE;
        case IR::Cond::HI: return ab ? -1 : B;
        case IR::Cond::LS: return ab ? -1 : AE;
        default: return -1;
        }
    }
    const bool sub = kind == HostFlags::Sub;
    switch (cond) {
    case IR::Cond::EQ: return E;
    case IR::Cond::NE: return NE;
    case IR::Cond::CS: return sub ? AE : B;
    case IR::Cond::CC: return sub ? B : AE;
    case IR::Cond::MI: return S;
    case IR::Cond::PL: return NS;
    case IR::Cond::VS: return O;
    case IR::Cond::VC: return NO;
    case IR::Cond::HI: return sub ? A : -1;  // Arm: C and Z together, no host condition: from the stored NZCV
    case IR::Cond::LS: return sub ? BE : -1;
    case IR::Cond::GE: return GE;
    case IR::Cond::LT: return L;
    case IR::Cond::GT: return G;
    case IR::Cond::LE: return LE;
    default: return -1;
    }
}

int EmitX64::EmitHostCond(IR::Cond cond) {
    if (host_flags_hold_nzcv) {
        if (const int cc = HostCC(cond, host_flags_kind); cc >= 0) {
            return cc;
        }
        if (host_flags_kind == HostFlags::Arm && (cond == IR::Cond::HI || cond == IR::Cond::LS)) {
            code.cmc();
            host_flags_hold_nzcv = false;
            return HostCC(cond, HostFlags::Sub);
        }
    }

    if (nzcv_pinned) {
        code.mov(eax, *nzcv_pinned);
    } else {
        code.mov(eax, dword[r15 + code.GetJitStateInfo().offsetof_cpsr_nzcv]);
    }
    code.LoadRequiredFlagsForCondFromRax(cond);  // HI / LS: C inverted, as after a sub
    if (code.GetJitStateInfo().nzcv_has_borrow) {
        return HostCC(cond, HostFlags::Sub);
    }
    return HostCC(cond, cond == IR::Cond::HI || cond == IR::Cond::LS ? HostFlags::Sub : HostFlags::Arm);
}

Xbyak::Label EmitX64::EmitCond(IR::Cond cond) {
    Xbyak::Label pass;
    const int cc = EmitHostCond(cond);
    ASSERT_MSG(cc >= 0, "Unknown cond {}", static_cast<size_t>(cond));
    if (cc == kFpEqual) {
        Xbyak::Label unordered;
        code.jp(unordered);
        code.je(pass);
        code.L(unordered);
    } else if (cc == kFpNotEqual) {
        code.jp(pass);
        code.jne(pass);
    } else {
        code.JCC(cc, pass);
    }
    return pass;
}

EmitX64::BlockDescriptor EmitX64::RegisterBlock(const IR::LocationDescriptor& descriptor, CodePtr entrypoint, size_t size) {
    if (PerfMapEnabled()) {
        PerfMapRegister(entrypoint, code.getCurr(), LocationDescriptorToFriendlyName(descriptor));
    }
    Patch(descriptor, entrypoint);

    BlockDescriptor block_desc{entrypoint, static_cast<u32>(size)};
    block_descriptors.insert({IR::LocationDescriptor{descriptor.Value()}, block_desc});
    if (keeps_lookup_tables) {
        lf_map.Set(descriptor.Value(), entrypoint);
    }
    return block_desc;
}

void EmitX64::EmitTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    Common::VisitVariant<void>(terminal, [this, initial_location, is_single_step](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (!std::is_same_v<T, IR::Term::Invalid>) {
            this->EmitTerminalImpl(x, initial_location, is_single_step);
        } else {
            ASSERT_MSG(false, "Invalid terminal");
        }
    });
}

void EmitX64::Patch(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr save_code_ptr = code.getCurr();
    patch_information.ForEachSite(target_desc, [&](PatchInformation::Kind kind, CodePtr location, s32 stub) {
        PatchSite(kind, location, target_desc, target_code_ptr, stub);
    });
    if (static_image.active) {
        PatchStaticSites(target_desc, target_code_ptr);
    }

    code.SetCodePtr(save_code_ptr);
}

void EmitX64::Unpatch(const IR::LocationDescriptor& target_desc) {
    if (patch_information.count(target_desc) || (static_image.active && static_image.Sites(target_desc.Value()).first != static_image.Sites(target_desc.Value()).second)) {
        Patch(target_desc, nullptr);
    }
}

void EmitX64::ClearCache() {
    block_descriptors.clear();
    lf_map.Clear();
    sl_map.Clear();
    patch_information.clear();
    static_image.KillAll();

    PerfMapClear();
}

void EmitX64::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& locations) {
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    for (const auto& descriptor : locations) {
        const auto it = block_descriptors.find(descriptor);
        bool known = it != block_descriptors.end();
        if (static_image.active) {
            const size_t i = static_image.Index(descriptor.Value());
            if (i < static_image.n_blocks && !static_image.Dead(i)) {
                static_image.Kill(i);
                sl_map.Kill(descriptor.Value(), static_cast<u32>(i));
                known = true;
            }
        }
        if (!known) {
            continue;
        }

        Unpatch(descriptor);

        if (it != block_descriptors.end()) {
            lf_map.Set(descriptor.Value(), nullptr);
            block_descriptors.erase(it);
        }
    }
}

}  // namespace Dynarmic::Backend::X64
