/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <compare>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/common/vma_name.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
class BlockRangeInformation {
public:
    void AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location);
    void ClearCache();
    tsl::robin_set<IR::LocationDescriptor> InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges);
    // x86Sim: approximate heap bytes (bucket arrays + per-page vectors), for memlog.
    std::size_t MemoryBytes() const {
        std::size_t n = page_blocks.bucket_count() * (sizeof(ProgramCounterType) + sizeof(std::vector<Entry>) + 8);
        for (const auto& [_, v] : page_blocks) n += v.capacity() * sizeof(Entry) + 16;
        return n;
    }

private:
    static constexpr ProgramCounterType kPageShift = 12;
    static constexpr ProgramCounterType PageOf(ProgramCounterType addr) { return addr >> kPageShift; }
    static constexpr u16 kLastInPage = (1 << kPageShift) - 1;
    static constexpr u16 InPage(ProgramCounterType addr) { return static_cast<u16>(addr & kLastInPage); }

    // A block and the bytes of the page that it was made from: when others of the page change, it stays. JavaScriptCore has many
    // functions in a page and rewrites a few bytes at a time.
#pragma pack(push, 4)
    struct Entry {
        u64 location;
        u16 first, last;
        auto operator<=>(const Entry&) const = default;
    };
#pragma pack(pop)

    // page index -> blocks that touch that page. x86Sim: a plain vector (12 B per block-page) instead of a robin_set
    // per page plus a block -> pages map (~150 MB for SpringBoard's 1M blocks). A multi-page block that is invalidated
    // keeps a stale entry on its other pages, which at worst invalidates a newer block of the same location early (it
    // is retranslated); AddRange takes the double ones out before a vector grows.
    tsl::robin_map<ProgramCounterType, std::vector<Entry>, std::hash<ProgramCounterType>, std::equal_to<ProgramCounterType>,
                   MetaAlloc<std::pair<ProgramCounterType, std::vector<Entry>>, kMetaRanges>>
        page_blocks;
};

}  // namespace Dynarmic::Backend
