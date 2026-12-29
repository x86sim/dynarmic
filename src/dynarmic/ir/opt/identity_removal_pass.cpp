/* This file is part of the dynarmic project.
 * Copyright (c) 2020 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <vector>

#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Optimization {

void IdentityRemovalPass(IR::Block& block) {
    static thread_local std::vector<IR::Inst*> to_invalidate;  // (one for each block was a tenth of the pass)
    to_invalidate.clear();

    auto iter = block.begin();
    while (iter != block.end()) {
        IR::Inst& inst = *iter;
        const IR::Opcode op = inst.GetOpcode();

        if (op == IR::Opcode::Void) {
            iter = block.Instructions().erase(inst);
            continue;
        }

        const size_t num_args = inst.NumArgs();
        for (size_t i = 0; i < num_args; i++) {
            IR::Value arg = inst.GetArg(i);
            if (!arg.IsIdentity()) {
                continue;
            }
            do {
                arg = arg.GetInst()->GetArg(0);
            } while (arg.IsIdentity());
            inst.SetArg(i, arg);
        }

        if (op == IR::Opcode::Identity) {
            iter = block.Instructions().erase(inst);
            to_invalidate.push_back(&inst);
        } else {
            ++iter;
        }
    }

    for (IR::Inst* inst : to_invalidate) {
        inst->Invalidate();
    }
}

}  // namespace Dynarmic::Optimization
