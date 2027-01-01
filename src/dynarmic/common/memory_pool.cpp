/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/memory_pool.h"

#include <array>
#include <atomic>
#include <cstdlib>

namespace Dynarmic::Common {

Pool::Pool(size_t object_size, size_t initial_pool_size)
        : Pool(object_size, initial_pool_size, initial_pool_size) {}

// x86Sim: a few first slabs kept for the next pool. The translator makes an IR block (one pool, a 28 KB first slab) per
// translated block and per instruction it looks at alone (A64MergeInterpretBlocks, the stub-link pass): a malloc + free
// each time. The process's, not each thread's: a simulator's idle threads kept 486 of them, 13 MB.
// All slabs in it have the size of the first one put in.
namespace {
std::array<std::atomic<char*>, 4> kept_slabs{};
std::atomic<size_t> kept_bytes{0};

bool Keep(char* slab, size_t bytes) {
    size_t none = 0;
    if (!kept_bytes.compare_exchange_strong(none, bytes) && none != bytes) {
        return false;
    }
    for (auto& kept : kept_slabs) {
        char* empty = nullptr;
        if (!kept.load(std::memory_order_relaxed) && kept.compare_exchange_strong(empty, slab, std::memory_order_release, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

char* TakeKept(size_t bytes) {
    if (kept_bytes.load(std::memory_order_relaxed) != bytes) {
        return nullptr;
    }
    for (auto& kept : kept_slabs) {
        if (kept.load(std::memory_order_relaxed)) {
            if (char* const slab = kept.exchange(nullptr, std::memory_order_acquire)) {
                return slab;
            }
        }
    }
    return nullptr;
}
}  // namespace

Pool::Pool(size_t object_size, size_t initial_pool_size, size_t max_pool_size)
        : object_size(object_size), slab_size(initial_pool_size), max_slab_size(max_pool_size), initial_bytes(object_size * initial_pool_size) {
    // the first slab on the first Alloc (a block may stay empty)
    current_slab = nullptr;
    current_ptr = nullptr;
    remaining = 0;
}

Pool::~Pool() {
    // The first slab (slabs[0], or current_slab when there is only one) is kept
    char* const first = slabs.empty() ? current_slab : slabs[0];
    if (first && !Keep(first, initial_bytes)) {
        std::free(first);
    }
    if (!slabs.empty()) {
        std::free(current_slab);
        for (size_t i = 1; i < slabs.size(); i++) {
            std::free(slabs[i]);
        }
    }
}

void Pool::DropKept() {
    for (auto& kept : kept_slabs) {
        std::free(kept.exchange(nullptr, std::memory_order_acquire));
    }
}

void* Pool::Alloc() {
    if (remaining == 0) {
        if (!current_slab) {
            current_slab = TakeKept(initial_bytes);
            if (current_slab) {
                current_ptr = current_slab;
                remaining = slab_size;
            } else {
                AllocateNewSlab();
            }
            void* ret = static_cast<void*>(current_ptr);
            current_ptr += object_size;
            remaining--;
            return ret;
        }
        slabs.push_back(current_slab);
        if (slab_size < max_slab_size) {
            slab_size = slab_size * 2 < max_slab_size ? slab_size * 2 : max_slab_size;
        }
        AllocateNewSlab();
    }

    void* ret = static_cast<void*>(current_ptr);
    current_ptr += object_size;
    remaining--;

    return ret;
}

void Pool::AllocateNewSlab() {
    current_slab = static_cast<char*>(std::malloc(object_size * slab_size));
    current_ptr = current_slab;
    remaining = slab_size;
}

}  // namespace Dynarmic::Common
