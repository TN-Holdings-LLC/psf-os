"""The Clifford twin of a compiled circuit: a ruler that needs no classical answer of the user's problem.

Twin = the compiled circuit with every RZ angle rounded to the nearest multiple of pi/2; CZ, SX, X, measurements,
barriers and their order are kept as they are. On IBM Heron, RZ is a virtual frame change, so the twin runs the same
physical pulses as the user's circuit, gate for gate (the user circuit's own non-virtual gates in the same places).
Every gate of the twin is Clifford, so its per-qubit <Z> is exact at any size by stabilizer simulation.

Use: run the twin beside the user circuit in the same job; the share of the twin's exact pattern kept by the device,
r_twin = sum z e / sum e^2 over the measured qubits, estimates the share r kept on the user circuit. If the device
error is mainly a uniform shrink, READS (MSE <= mean square / 2) is r >= 1 - 1/sqrt(2) ~ 0.293 whatever the signal's
size (TN Holdings, psf-os-lab-notebook, notes/paper9/r_thread_2026-11-13).

Limits, stated first: the twin sees the shrink, not the shape errors of the user circuit (records where the residual is
as large as the shrink, e.g. the 1D Hubbard model at U 4 with 6 steps, fail to read with r about 0.4). Whether r_twin
follows r on a device is a question for a declared test, not something this module shows. Coherent errors that depend
on the RZ angles (e.g. a static ZZ interacting with the frame) can differ between the twin and the user circuit.

The twin must be submitted as built: a later optimisation pass would merge the rounded RZ with neighbouring SX gates
and change the pulses (`check_same_schedule` guards this).


psf-os 0.4: the module is psf_verify.build.twin (moved there unchanged); these names re-export it.
"""
from __future__ import annotations

from psf_verify.build.twin import (  # noqa: F401  (re-exported: psf-os's tools and records call these names)
    HALF_PI,
    check_same_schedule,
    kept_share,
    schedule,
    twin,
    z_exact,
)
