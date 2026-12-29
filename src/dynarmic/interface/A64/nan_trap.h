/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#if defined(__linux__) && defined(__x86_64__)

#    include <signal.h>

namespace Dynarmic::A64 {

/// x86Sim: for UserConfig::nan_traps. Whoever has the process's handlers of SIGFPE and SIGTRAP calls this first in both; true: it was
/// an invalid floating-point operation under a Jit, and the thread goes on. Neither signal may be blocked in a thread that runs guest
/// code. Async-signal-safe.
bool HandleNaNTrap(int signal, const siginfo_t* info, void* context);

/// Handlers that do only that and hand everything else on to those there were
void InstallNaNTrapHandler();

}  // namespace Dynarmic::A64

#endif
