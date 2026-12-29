/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_loop_map.h"

#include <algorithm>

#include <boost/variant/get.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

namespace {

constexpr u64 kMaxInstructions = 256;
constexpr size_t kMaxBlocks = 16;
constexpr s64 kTurns = 2;         // how often a loop is taken to go round: many do hardly more
constexpr s64 kInnerTurns = 8;    // ... and one within it, for each time the outer one does
constexpr s64 kLeastGain = 4;     // host instructions, for each time the loop is entered

u64 PC(const IR::LocationDescriptor& l) {
    return A64::LocationDescriptor{l}.PC();
}

template<typename F>
void ForEachLink(IR::Terminal& t, F&& f) {
    if (auto* link = boost::get<IR::Term::LinkBlock>(&t)) {
        f(link->next);
    } else if (auto* fast = boost::get<IR::Term::LinkBlockFast>(&t)) {
        f(fast->next);
    } else if (auto* i = boost::get<IR::Term::If>(&t)) {
        ForEachLink(i->then_, f);
        ForEachLink(i->else_, f);
    } else if (auto* c = boost::get<IR::Term::CheckBit>(&t)) {
        ForEachLink(c->then_, f);
        ForEachLink(c->else_, f);
    }
}

// Which argument of a side exit is its target
std::optional<size_t> SideExitTarget(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A64SideExitIf:
        return 1;
    case IR::Opcode::A64SideExitIfBit:
        return 2;
    default:
        return std::nullopt;
    }
}

struct Uses {
    std::array<s64, 32> x{}, v{};
    u32 x_written = 0, v_written = 0;
    bool needs_rbx = false;
};

// false: not in a loop with a map of its own
bool Count(const IR::Block& block, s64 weight, Uses& uses) {
    const auto x = [&](size_t guest, bool written) {
        uses.x[guest] += weight;
        uses.x_written |= u32(written) << guest;
    };
    const auto v = [&](const IR::Inst& inst, bool written) {
        const size_t guest = static_cast<size_t>(inst.GetArg(0).GetA64VecRef());
        uses.v[guest] += weight;
        uses.v_written |= u32(written) << guest;
    };
    for (const auto& inst : block) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64GetW:
        case IR::Opcode::A64GetX:
            x(static_cast<size_t>(inst.GetArg(0).GetA64RegRef()), false);
            break;
        case IR::Opcode::A64SetW:
        case IR::Opcode::A64SetX:
            x(static_cast<size_t>(inst.GetArg(0).GetA64RegRef()), true);
            break;
        case IR::Opcode::A64GetSP:
            x(31, false);
            break;
        case IR::Opcode::A64SetSP:
            x(31, true);
            break;
        case IR::Opcode::A64GetS:
        case IR::Opcode::A64GetD:
        case IR::Opcode::A64GetQ:
            v(inst, false);
            break;
        case IR::Opcode::A64SetS:
        case IR::Opcode::A64SetD:
        case IR::Opcode::A64SetQ:
            v(inst, true);
            break;
        case IR::Opcode::A64ExclusiveReadMemory128:
        case IR::Opcode::A64ExclusiveWriteMemory8:
        case IR::Opcode::A64ExclusiveWriteMemory16:
        case IR::Opcode::A64ExclusiveWriteMemory32:
        case IR::Opcode::A64ExclusiveWriteMemory64:
        case IR::Opcode::A64ExclusiveWriteMemory128:
        case IR::Opcode::A64AtomicCAS128:
            uses.needs_rbx = true;
            break;
        case IR::Opcode::A64CallSupervisor:
        case IR::Opcode::A64ExceptionRaised:
        case IR::Opcode::A64SetFPCR:
        case IR::Opcode::A64InstructionSynchronizationBarrier:
        case IR::Opcode::A64InstructionCacheOperationRaised:
            return false;
        default:
            break;
        }
    }
    return true;
}

bool Choose(LoopMap& map, const Uses& uses, const A64::PinnedRegisters& pinned) {
    s64 gain = 0;
    map.x = pinned;
    map.x_written = uses.x_written;
    map.v.fill(LoopMap::kNoVec);
    map.v_written = uses.v_written;

    std::array<int, 32> order;
    for (int i = 0; i < 32; i++) {
        order[i] = i;
    }
    const auto by_use = [&](const std::array<s64, 32>& count) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return count[a] > count[b]; });
    };

    u32 has_home = 0;
    pinned.ForEach([&](int guest, int) { has_home |= u32(1) << guest; });
    by_use(uses.x);
    // The registers that the loop uses least give their places away, and the one that no guest register has otherwise is the first
    std::vector<size_t> places;
    for (size_t i = 0; i < pinned.size(); i++) {
        places.push_back(i);
    }
    std::stable_sort(places.begin(), places.end(), [&](size_t a, size_t b) { return uses.x[pinned.Guest(a)] < uses.x[pinned.Guest(b)]; });
    if (!uses.needs_rbx) {
        places.insert(places.begin(), A64::PinnedRegisters::hosts.size() - 1);
    }
    size_t place = 0;
    for (const int guest : order) {
        if (guest == 31 || (has_home >> guest & 1) != 0 || uses.x[guest] == 0) {
            continue;
        }
        if (place == places.size()) {
            break;
        }
        const bool taken = places[place] < pinned.size();
        const s64 moves = 1 + (uses.x_written >> guest & 1) + (taken ? 2 : 0);
        const s64 here = kTurns * (uses.x[guest] - (taken ? uses.x[pinned.Guest(places[place])] : 0)) - moves;
        if (here <= 0) {
            break;
        }
        map.x.Set(places[place++], guest);
        gain += here;
    }

    by_use(uses.v);
    for (size_t n = 0; n < 9; n++) {  // XMM7 to XMM15
        const int guest = order[n];
        const s64 here = kTurns * uses.v[guest] - 1 - (uses.v_written >> guest & 1);
        if (uses.v[guest] == 0 || here <= 0) {
            break;
        }
        map.v[15 - n] = guest;
        gain += here;
    }
    return gain >= kLeastGain;
}

}  // namespace

std::optional<u64> FindBranchBack(u64 head, const std::function<std::optional<u32>(u64)>& read_code) {
    std::optional<u64> back;
    u64 reach = head;  // the furthest that a branch leads to
    for (u64 pc = head; pc < head + kMaxInstructions * 4; pc += 4) {
        const auto word = read_code(pc);
        if (!word) {
            break;
        }
        const u32 i = *word;
        std::optional<u64> target;
        bool ends = false;
        if ((i & 0x1C00'0000) != 0x1400'0000) {
            continue;
        }
        if ((i & 0xFC00'0000) == 0x1400'0000) {  // b
            target = pc + (static_cast<s64>(static_cast<s32>(i << 6)) >> 4);
            ends = true;
        } else if ((i & 0xFF00'0000) == 0x5400'0000 || (i & 0x7E00'0000) == 0x3400'0000) {  // b.cond, cbz
            target = pc + static_cast<s64>(static_cast<s32>(i << 8) >> 13) * 4;
        } else if ((i & 0x7E00'0000) == 0x3600'0000) {  // tbz
            target = pc + static_cast<s64>(static_cast<s32>(i << 13) >> 18) * 4;
        } else {
            ends = (i & 0xFC00'0000) == 0x9400'0000 || (i & 0xFE00'0000) == 0xD600'0000 || (i & 0xFF00'0000) == 0xD400'0000;  // bl; br, blr, ret; brk, svc
        }
        if (target == head) {
            back = pc;
        } else if (target && *target > pc) {
            reach = std::max(reach, *target);
        }
        if (ends && pc + 4 > reach) {
            break;
        }
    }
    return back;
}

std::optional<Loop> FindLoop(IR::Block& first, u64 branch_back, const A64::PinnedRegisters& pinned, const std::function<IR::Block(IR::LocationDescriptor)>& translate) {
    const u64 head = PC(first.Location());
    std::vector<IR::Block> blocks;
    std::vector<std::vector<size_t>> to;  // the blocks that each one leads to
    blocks.push_back(std::move(first));
    const auto none = [&] {
        first = std::move(blocks.front());
        return std::nullopt;
    };
    const auto place = [&](const IR::LocationDescriptor& l) {
        return static_cast<size_t>(std::find_if(blocks.begin(), blocks.end(), [&](const IR::Block& b) { return b.Location() == l; }) - blocks.begin());
    };
    for (size_t i = 0; i < blocks.size(); i++) {
        std::vector<IR::LocationDescriptor> next;
        const auto follow = [&](const IR::LocationDescriptor& l) {
            if (PC(l) >= head && PC(l) <= branch_back) {
                next.push_back(l);
            }
        };
        bool calls = false;
        for (const auto& inst : blocks[i]) {
            calls |= inst.GetOpcode() == IR::Opcode::PushRSB;
            if (const auto arg = SideExitTarget(inst)) {
                follow(IR::LocationDescriptor{inst.GetArg(*arg).GetU64()});
            }
        }
        if (!calls) {
            IR::Terminal t = blocks[i].GetTerminal();
            ForEachLink(t, follow);
        }
        auto& links = to.emplace_back();
        for (const auto& l : next) {
            const size_t at = place(l);
            if (at == blocks.size()) {
                if (blocks.size() == kMaxBlocks) {
                    return none();
                }
                blocks.push_back(translate(l));
            }
            links.push_back(at);
        }
    }

    // The blocks that `from` may have come through since `start`: by the links backwards
    const auto through = [&](size_t from, size_t start) {
        std::vector<bool> in(blocks.size());
        in[start] = in[from] = true;
        for (bool more = true; more;) {
            more = false;
            for (size_t i = 0; i < blocks.size(); i++) {
                if (!in[i] && std::any_of(to[i].begin(), to[i].end(), [&](size_t n) { return in[n] && n != start; })) {
                    in[i] = more = true;
                }
            }
        }
        return in;
    };
    std::vector<bool> in_loop(blocks.size());
    std::vector<s64> weight(blocks.size(), 1);
    for (size_t i = 0; i < blocks.size(); i++) {
        for (const size_t n : to[i]) {
            if (n != 0 && PC(blocks[n].Location()) > PC(blocks[i].Location())) {
                continue;
            }
            const auto in = through(i, n);
            for (size_t k = 0; k < blocks.size(); k++) {
                if (n == 0) {
                    in_loop[k] = in_loop[k] || in[k];
                } else if (in[k]) {
                    weight[k] = std::min<s64>(weight[k] * kInnerTurns, 64);
                }
            }
        }
    }
    if (!in_loop[0]) {
        return none();
    }

    Loop loop;
    loop.map.head = head;
    loop.map.end = branch_back + 4;
    Uses uses;
    for (size_t i = 0; i < blocks.size(); i++) {
        if (in_loop[i] && !Count(blocks[i], weight[i], uses)) {
            return none();
        }
        loop.map.end = std::max(loop.map.end, PC(blocks[i].EndLocation()));
    }
    if (!Choose(loop.map, uses, pinned)) {
        return none();
    }

    const auto own = [&](IR::LocationDescriptor& l) {
        if (const size_t at = place(l); at != blocks.size() && in_loop[at]) {
            l = A64::LocationDescriptor{l}.InLoop(head);
        }
    };
    for (size_t i = 0; i < blocks.size(); i++) {
        if (!in_loop[i]) {
            continue;
        }
        bool calls = false;
        for (auto& inst : blocks[i]) {
            calls |= inst.GetOpcode() == IR::Opcode::PushRSB;
            if (const auto arg = SideExitTarget(inst)) {
                IR::LocationDescriptor l{inst.GetArg(*arg).GetU64()};
                own(l);
                inst.SetArg(*arg, IR::Value{l.Value()});
            }
        }
        if (!calls) {
            IR::Terminal t = blocks[i].GetTerminal();
            ForEachLink(t, own);
            blocks[i].ReplaceTerminal(std::move(t));
        }
    }
    for (size_t i = 0; i < blocks.size(); i++) {
        if (in_loop[i]) {
            blocks[i].SetLocation(A64::LocationDescriptor{blocks[i].Location()}.InLoop(head));
            loop.blocks.push_back(std::move(blocks[i]));
        }
    }
    return loop;
}

}  // namespace Dynarmic::Backend::X64
