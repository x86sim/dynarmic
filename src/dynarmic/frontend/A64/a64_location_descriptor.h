/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <functional>
#include <optional>
#include <string>
#include <tuple>

#include <fmt/format.h>
#include <mcl/bit/bit_field.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::A64 {

/**
 * LocationDescriptor describes the location of a basic block.
 * The location is not solely based on the PC because other flags influence the way
 * instructions should be translated.
 */
class LocationDescriptor {
public:
    static constexpr size_t pc_bit_count = 56;
    static constexpr u64 pc_mask = mcl::bit::ones<u64>(pc_bit_count);
    static constexpr u32 fpcr_mask = 0x07C8'0000;
    static constexpr size_t fpcr_shift = 37;
    static constexpr size_t single_stepping_bit = 57;
    static_assert((pc_mask & (u64(fpcr_mask) << fpcr_shift) & (u64(1) << single_stepping_bit)) == 0);

    /// x86Sim: a block of a loop that has other guest registers in host registers than the rest (LoopHead). The bits of the PC from
    /// loop_shift on are its distance from the loop's head then, in instructions, and one more.
    static constexpr size_t loop_bit = 58;
    static constexpr size_t loop_shift = 47;
    static_assert(((u64(fpcr_mask) << fpcr_shift) >> loop_bit & 1) == 0);

    LocationDescriptor(u64 pc, FP::FPCR fpcr, bool single_stepping = false)
            : pc(pc & pc_mask), fpcr(fpcr.Value() & fpcr_mask), single_stepping(single_stepping) {}

    explicit LocationDescriptor(const IR::LocationDescriptor& o)
            : pc(PCBits(o.Value()))
            , fpcr((o.Value() >> fpcr_shift) & fpcr_mask)
            , single_stepping(mcl::bit::get_bit<single_stepping_bit>(o.Value()))
            , loop(mcl::bit::get_bit<loop_bit>(o.Value()) ? static_cast<u16>((o.Value() & pc_mask) >> loop_shift) : 0) {}

    static constexpr u64 PCBits(u64 descriptor) { return descriptor & (descriptor >> loop_bit & 1 ? mcl::bit::ones<u64>(loop_shift) : pc_mask); }

    u64 PC() const { return mcl::bit::sign_extend<pc_bit_count>(pc); }
    FP::FPCR FPCR() const { return fpcr; }
    bool SingleStepping() const { return single_stepping; }
    std::optional<u64> LoopHead() const { return loop ? std::optional{pc - u64(loop - 1) * 4} : std::nullopt; }
    /// head: of a loop below 2^47 that this is in, up to 510 instructions behind it
    LocationDescriptor InLoop(u64 head) const {
        LocationDescriptor l = *this;
        l.loop = static_cast<u16>((pc - head) / 4 + 1);
        return l;
    }
    LocationDescriptor OutsideLoop() const { return SetPC(pc); }

    bool operator==(const LocationDescriptor& o) const {
        return std::tie(pc, fpcr, single_stepping, loop) == std::tie(o.pc, o.fpcr, o.single_stepping, o.loop);
    }

    bool operator!=(const LocationDescriptor& o) const {
        return !operator==(o);
    }

    LocationDescriptor SetPC(u64 new_pc) const {
        return LocationDescriptor(new_pc, fpcr, single_stepping);
    }

    LocationDescriptor AdvancePC(int amount) const {
        return LocationDescriptor(static_cast<u64>(pc + amount), fpcr, single_stepping);
    }

    LocationDescriptor SetSingleStepping(bool new_single_stepping) const {
        return LocationDescriptor(pc, fpcr, new_single_stepping);
    }

    u64 UniqueHash() const noexcept {
        // This value MUST BE UNIQUE.
        // This calculation has to match up with EmitTerminalPopRSBHint
        const u64 fpcr_u64 = static_cast<u64>(fpcr.Value()) << fpcr_shift;
        const u64 single_stepping_u64 = static_cast<u64>(single_stepping) << single_stepping_bit;
        const u64 loop_u64 = loop ? u64(1) << loop_bit | u64(loop) << loop_shift : 0;
        return pc | fpcr_u64 | single_stepping_u64 | loop_u64;
    }

    operator IR::LocationDescriptor() const {
        return IR::LocationDescriptor{UniqueHash()};
    }

private:
    u64 pc;         ///< Current program counter value.
    FP::FPCR fpcr;  ///< Floating point control register.
    bool single_stepping;
    u16 loop = 0;
};

/**
 * Provides a string representation of a LocationDescriptor.
 *
 * @param descriptor The descriptor to get a string representation of
 */
std::string ToString(const LocationDescriptor& descriptor);

}  // namespace Dynarmic::A64

namespace std {
template<>
struct less<Dynarmic::A64::LocationDescriptor> {
    bool operator()(const Dynarmic::A64::LocationDescriptor& x, const Dynarmic::A64::LocationDescriptor& y) const noexcept {
        return x.UniqueHash() < y.UniqueHash();
    }
};
template<>
struct hash<Dynarmic::A64::LocationDescriptor> {
    size_t operator()(const Dynarmic::A64::LocationDescriptor& x) const noexcept {
        return std::hash<u64>()(x.UniqueHash());
    }
};
}  // namespace std

template<>
struct fmt::formatter<Dynarmic::A64::LocationDescriptor> : fmt::formatter<std::string> {
    template<typename FormatContext>
    auto format(Dynarmic::A64::LocationDescriptor descriptor, FormatContext& ctx) const {
        return formatter<std::string>::format(Dynarmic::A64::ToString(descriptor), ctx);
    }
};
