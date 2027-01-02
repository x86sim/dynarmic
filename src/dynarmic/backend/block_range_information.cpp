/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/block_range_information.h"

#include <algorithm>

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location) {
    const ProgramCounterType first = boost::icl::first(range);
    const ProgramCounterType last = boost::icl::last(range);
    if (last < first) {
        return;
    }
    const ProgramCounterType page_lo = PageOf(first);
    const ProgramCounterType page_hi = PageOf(last);
    for (ProgramCounterType page = page_lo;; ++page) {
        auto& v = page_blocks[page];
        if (v.size() == v.capacity()) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            v.reserve(std::max<std::size_t>(v.size() * 2, 1));
        }
        v.push_back({location.Value(), page == page_lo ? InPage(first) : u16(0), page == page_hi ? InPage(last) : kLastInPage});
        if (page == page_hi) {
            break;
        }
    }
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::ClearCache() {
    page_blocks.clear();
}

template<typename ProgramCounterType>
tsl::robin_set<IR::LocationDescriptor> BlockRangeInformation<ProgramCounterType>::InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges) {
    tsl::robin_set<IR::LocationDescriptor> erase_locations;
    const auto take = [&](ProgramCounterType page, ProgramCounterType first, ProgramCounterType last) {
        const auto it = page_blocks.find(page);
        if (it == page_blocks.end()) {
            return;
        }
        const u16 lo = page == PageOf(first) ? InPage(first) : u16(0), hi = page == PageOf(last) ? InPage(last) : kLastInPage;
        auto& v = it.value();
        const auto taken = std::partition(v.begin(), v.end(), [&](const Entry& e) { return e.last < lo || e.first > hi; });
        for (auto e = taken; e != v.end(); ++e) {
            erase_locations.insert(IR::LocationDescriptor{e->location});
        }
        v.erase(taken, v.end());
        if (v.empty()) {
            page_blocks.erase(it);
        }
    };
    // Never walk page indices across a huge span (IALLU / wide IVAU used to pass [0,~0] and
    // would spin forever with a page loop). For large coverage, scan the live page map instead.
    std::uint64_t cover = 0;
    for (auto invalidate_interval : ranges) {
        const ProgramCounterType first = boost::icl::first(invalidate_interval);
        const ProgramCounterType last = boost::icl::last(invalidate_interval);
        if (last < first) {
            continue;
        }
        cover += static_cast<std::uint64_t>(PageOf(last) - PageOf(first) + 1);
    }
    constexpr std::uint64_t kMaxPageWalk = 4096;  // 16 MB of 4K pages
    std::vector<ProgramCounterType> pages;
    if (cover > kMaxPageWalk) {
        for (const auto& [page, _] : page_blocks) {
            pages.push_back(page);
        }
    }
    for (auto invalidate_interval : ranges) {
        const ProgramCounterType first = boost::icl::first(invalidate_interval);
        const ProgramCounterType last = boost::icl::last(invalidate_interval);
        if (last < first) {
            continue;
        }
        if (cover > kMaxPageWalk) {
            for (const ProgramCounterType page : pages) {
                if (page >= PageOf(first) && page <= PageOf(last)) {
                    take(page, first, last);
                }
            }
            continue;
        }
        for (ProgramCounterType page = PageOf(first);; ++page) {
            take(page, first, last);
            if (page == PageOf(last)) {
                break;
            }
        }
    }
    return erase_locations;
}

template class BlockRangeInformation<u32>;
template class BlockRangeInformation<u64>;

}  // namespace Dynarmic::Backend
