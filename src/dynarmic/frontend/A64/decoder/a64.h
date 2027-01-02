/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <numeric>
#include <optional>
#include <string_view>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"
#include "dynarmic/frontend/decoder/matcher.h"

namespace Dynarmic::A64 {

template<typename Visitor>
using Matcher = Decoder::Matcher<Visitor, u32>;

namespace detail {
constexpr size_t ToFastLookupIndex(u32 instruction) {
    return ((instruction >> 10) & 0x00F) | ((instruction >> 18) & 0xFF0);
}

/// Calls fn(index, matcher) for each matcher and each fast lookup index it can match (its fixed index bits with every value of the others)
template<typename Matchers, typename Fn>
constexpr void ForEachIndex(const Matchers& matchers, Fn fn) {
    for (size_t matcher = 0; matcher < matchers.size(); matcher++) {
        const size_t expect = ToFastLookupIndex(matchers[matcher].GetExpected());
        const size_t free_bits = ~ToFastLookupIndex(matchers[matcher].GetMask()) & 0xFFF;
        for (size_t bits = free_bits;; bits = (bits - 1) & free_bits) {
            fn(expect | bits, matcher);
            if (bits == 0) {
                break;
            }
        }
    }
}
}  // namespace detail

/// The matchers, most specific first, and for each fast lookup index the ones that can match it, in that order:
/// entries[first[i]] to entries[first[i + 1]], as indices into matchers. The compiler makes it: made at run time, each process had its own.
template<typename V>
struct DecodeTable {
    static constexpr auto matchers = [] {
        const std::array list{
#define INST(fn, name, bitstring) DYNARMIC_DECODER_GET_MATCHER(Matcher, fn, name, Decoder::detail::StringToArray<32>(bitstring)),
#include "./a64.inc"
#undef INST
        };

        // If a matcher has more bits in its mask it is more specific, so it should come first. Exceptions to this rule of thumb:
        constexpr std::array<std::string_view, 3> comes_first{
            "MOVI, MVNI, ORR, BIC (vector, immediate)",
            "FMOV (vector, immediate)",
            "Unallocated SIMD modified immediate",
        };
        std::array<size_t, list.size()> rank{};
        std::array<size_t, 2 * 33 + 1> place{};  // where each rank begins
        for (size_t i = 0; i < list.size(); i++) {
            const std::string_view name = list[i].GetName();
            const bool first = std::find(comes_first.begin(), comes_first.end(), name) != comes_first.end();
            rank[i] = (first ? 0 : 33) + 32 - std::popcount(list[i].GetMask());
            place[rank[i] + 1]++;
        }
        std::partial_sum(place.begin(), place.end(), place.begin());
        auto sorted = list;
        for (size_t i = 0; i < list.size(); i++) {
            sorted[place[rank[i]]++] = list[i];
        }
        return sorted;
    }();

    static constexpr auto first = [] {
        std::array<u16, 0x1001> result{};
        detail::ForEachIndex(matchers, [&](size_t i, size_t) { result[i + 1]++; });
        std::partial_sum(result.begin(), result.end(), result.begin());
        return result;
    }();
    static_assert(std::is_sorted(first.begin(), first.end()));  // (a sum past 16 bits would not be)

    static constexpr auto entries = [] {
        std::array<u16, first.back()> result{};
        auto next = first;
        detail::ForEachIndex(matchers, [&](size_t i, size_t matcher) { result[next[i]++] = static_cast<u16>(matcher); });
        return result;
    }();
};

template<typename V>
std::optional<std::reference_wrapper<const Matcher<V>>> Decode(u32 instruction) {
    using Table = DecodeTable<V>;

    const size_t index = detail::ToFastLookupIndex(instruction);
    for (u32 i = Table::first[index]; i < Table::first[index + 1]; i++) {
        const auto& matcher = Table::matchers[Table::entries[i]];
        if (matcher.Matches(instruction)) {
            return matcher;
        }
    }
    return std::nullopt;
}

}  // namespace Dynarmic::A64
