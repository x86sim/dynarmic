/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <functional>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <mcl/bit/bit_count.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"
#include "dynarmic/frontend/decoder/matcher.h"

namespace Dynarmic::A64 {

template<typename Visitor>
using Matcher = Decoder::Matcher<Visitor, u32>;

/// The matchers, most specific first, and for each fast lookup index the ones that can match it, in that order:
/// entries[first[i]] to entries[first[i + 1]], as indices into matchers. Every process has this table on its heap, so it is small.
template<typename Visitor>
struct DecodeTable {
    std::vector<Matcher<Visitor>> matchers;
    std::array<u16, 0x1001> first{};
    std::vector<u16> entries;
};

namespace detail {
inline size_t ToFastLookupIndex(u32 instruction) {
    return ((instruction >> 10) & 0x00F) | ((instruction >> 18) & 0xFF0);
}
}  // namespace detail

template<typename V>
DecodeTable<V> GetDecodeTable() {
    std::vector<Matcher<V>> list = {
#define INST(fn, name, bitstring) DYNARMIC_DECODER_GET_MATCHER(Matcher, fn, name, Decoder::detail::StringToArray<32>(bitstring)),
#include "./a64.inc"
#undef INST
    };

    std::stable_sort(list.begin(), list.end(), [](const auto& matcher1, const auto& matcher2) {
        // If a matcher has more bits in its mask it is more specific, so it should come first.
        return mcl::bit::count_ones(matcher1.GetMask()) > mcl::bit::count_ones(matcher2.GetMask());
    });

    // Exceptions to the above rule of thumb.
    const std::set<std::string> comes_first{
        "MOVI, MVNI, ORR, BIC (vector, immediate)",
        "FMOV (vector, immediate)",
        "Unallocated SIMD modified immediate",
    };

    std::stable_partition(list.begin(), list.end(), [&](const auto& matcher) {
        return comes_first.count(matcher.GetName()) > 0;
    });

    DecodeTable<V> table;
    table.matchers = std::move(list);

    // Every process builds this table before its first translation, so a matcher visits only the indices it can match
    // (its fixed index bits with every value of the others) and is never copied.
    const auto for_each_index = [&table](auto fn) {
        for (const auto& matcher : table.matchers) {
            const size_t expect = detail::ToFastLookupIndex(matcher.GetExpected());
            const size_t free_bits = ~detail::ToFastLookupIndex(matcher.GetMask()) & 0xFFF;
            for (size_t bits = free_bits;; bits = (bits - 1) & free_bits) {
                fn(expect | bits, matcher);
                if (bits == 0) {
                    break;
                }
            }
        }
    };
    for_each_index([&table](size_t i, const auto&) { table.first[i + 1]++; });
    std::partial_sum(table.first.begin(), table.first.end(), table.first.begin());
    ASSERT(std::is_sorted(table.first.begin(), table.first.end()));  // (a sum past 16 bits would not be)
    table.entries.resize(table.first.back());
    auto next = table.first;
    for_each_index([&](size_t i, const auto& matcher) {
        table.entries[next[i]++] = static_cast<u16>(&matcher - table.matchers.data());
    });
    return table;
}

template<typename V>
std::optional<std::reference_wrapper<const Matcher<V>>> Decode(u32 instruction) {
    static const auto table = GetDecodeTable<V>();

    const size_t index = detail::ToFastLookupIndex(instruction);
    for (u32 i = table.first[index]; i < table.first[index + 1]; i++) {
        const auto& matcher = table.matchers[table.entries[i]];
        if (matcher.Matches(instruction)) {
            return matcher;
        }
    }
    return std::nullopt;
}

}  // namespace Dynarmic::A64
