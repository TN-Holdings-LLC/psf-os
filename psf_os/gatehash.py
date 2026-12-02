"""A circuit hash that does not depend on Qiskit's QPY format (W4).

`circuits_sha256` in a job manifest is the SHA-256 of the QPY bytes; QPY's encoding changes between Qiskit versions
(checked 2026-11-05: rebuilt circuits had the same gates, other bytes). This hash is taken over the gate list itself:
for every instruction, (name, qubit indices, clbit indices, parameters rounded to 1e-10), in order; circuits in file
order; written as canonical JSON (sorted keys, no spaces) and hashed with SHA-256. Barriers are kept (they fix which
gates run together). The circuit's name and metadata are not part of it.


psf-os 0.4: the module is part of psf_verify.assent (moved there unchanged); these names re-export it.
"""
from __future__ import annotations

from psf_verify.assent import (  # noqa: F401  (re-exported: psf-os's tools and records call these names)
    ROUND,
    _gates_open,
    _param,
    _wrap,
    circuits_digest,
    circuits_hash,
    gate_list,
    qpy_digest,
    qpy_hash,
)
