#pragma once
// Busy-wait loops in the game's code. On the Switch a thread that polls a flag fills only its own core and costs
// nothing the others notice; on a phone the same loop keeps a big core at full clock and heats it up. The loader finds
// the short, load-only loops that can only end when another thread writes (spin_detect.h) and sends their back edge
// through a gate that counts the passes: a wait that has lasted 2 ms starts to sleep a little between polls. Short
// waits, the ones that matter for latency, are never touched.
//
// Switch: spin_gate = 1 in mhr.ini (off by default). The log has a "[spin]" line when it patches and while it throttles.

#include <string>

#include "loader/nso.h"

namespace spin {

// Before tls::patch (the patch area is still writable; tls::patch protects it). Never fails the load: a problem
// leaves the loops as they were.
void patch(Module& mod);

}  // namespace spin
