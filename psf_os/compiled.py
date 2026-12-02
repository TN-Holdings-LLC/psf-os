"""The circuit as sent, checked and described (0.3.3rc1, candidate; the owner's decision of 2026-11-23).

The compiler may move, merge or cancel gates across a wait, so what is written is not always what waits (the
workplace VS on the compiled IPE, 2026-11-20). psf-os 0.3.0 and 0.3.1 decide the parking on the circuit as written
and check that the compiled CZ count and the noiseless output do not change; they do not look at the compiled circuit's
states. This module does, noiselessly and from the circuit alone (no noise model, no calibration number):

  waits(cc)                    every wait of a compiled circuit (a mid-circuit read with the conditionals that follow
                               it, or a run of conditionals on bits read earlier), and per waiting qubit its
                               probability of |1> over the branches (at the wait's start and the largest during it) and
                               whether it is entangled with other qubits in any branch
  check_parked(cc, plan)       refuses (ValueError) when a qubit that psf-os parked is not parked in the compiled
                               circuit: P(|1>) above 0 during the wait for a qubit parked because it was in |1> on
                               every branch, 0.5 or more for a qubit parked because it was more likely in |1>
  summary(c)                   CZ, depth and the SHA-256 of the gate sequence (conditional blocks opened, RZ in
                               (-pi, pi]: psf_os.gatehash), for the manifest and for verify across versions
  schedule(c, timing)          the circuit's length and each conditional's wait in dt from the device record's
                               durations (as soon as possible, per qubit); the decision latency of a conditional is
                               not in the record and is not counted, so a conditional's wait is a lower bound

A wait is located in a compiled circuit by its anchors, which compilation keeps: each measurement by its classical bit
and the how-many-th write to that bit, each conditional by its test (bits and value) and the how-many-th conditional
with that test. `cc` is the compiled circuit restricted to the item's qubits in logical order (feedforward.restrict).


psf-os 0.4: the module is part of psf_verify.assent (moved there unchanged, with the parts of footprint and feedforward it uses as psf_verify._sim); these names re-export it.
"""
from __future__ import annotations

from psf_verify.assent import (  # noqa: F401  (re-exported: psf-os's tools and records call these names)
    EPS,
    _cond_key,
    _dur,
    _qubit_view,
    _skip,
    _states,
    anchors,
    check_parked,
    lengths,
    plan_anchors,
    schedule,
    summary,
    summary_difference,
    wait_spans,
    waits,
    waits_record,
)
