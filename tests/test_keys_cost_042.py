"""0.4.2: spec items 10 (count keys), 12 (cost with each circuit's own list) and 13 (the least CZ by KAK beside)."""
import json
import os

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from psf_os import cost as C
from psf_os import keys as K

NB = os.environ.get("TOQB_DIR")


def test_two_registers_read_over_clbits():
    from qiskit_aer.primitives import SamplerV2
    q, a, b = QuantumRegister(4, "q"), ClassicalRegister(2, "a"), ClassicalRegister(2, "b")
    qc = QuantumCircuit(q, a, b)
    qc.x(q[0])
    qc.x(q[3])
    qc.measure(q[0], a[0])
    qc.measure(q[1], a[1])
    qc.measure(q[2], b[0])
    qc.measure(q[3], b[1])
    key = next(iter(SamplerV2().run([qc], shots=50).result()[0].join_data().get_counts()))
    want = [1, 0, 0, 1]                                         # a[0], a[1], b[0], b[1] = clbits 0..3
    assert K.bits(key) == want
    assert K.bits("10 01") == want                              # the older spaced form, last register first
    assert [K.bit(key, i) for i in range(4)] == want


def test_least_cz_by_kak_beside():
    two = QuantumCircuit(2)
    two.cz(0, 1)
    two.cz(0, 1)
    one = QuantumCircuit(2)
    one.cz(0, 1)
    assert C.least_cz_by_kak(two) == 0 and C.least_cz_by_kak(one) == 1
    cf = QuantumCircuit(2, 1)
    cf.measure(0, 0)
    with cf.if_test((cf.clbits[0], 1)):
        cf.cz(0, 1)
    assert C.least_cz_by_kak(cf) is None


def test_avoid_per_circuit_length_checked():
    qc = QuantumCircuit(2)
    with pytest.raises(ValueError):
        C.job_cost([qc, qc], None, 100, avoid_per_circuit=[[]])


@pytest.mark.skipif(not NB, reason="needs the lab notebook (TOQB_DIR) for the avoid-pays records")
def test_avoid_pays_w_arm_passes_per_circuit():
    job = os.path.join(NB, "results", "avoid-pays-2026-12-14", "pays", "job")
    circuits, dev, shots = C.load_job(job)
    one = C.job_cost(circuits, dev, shots, avoid=C.Ly.avoid_pairs(json.load(open(os.path.join(
        NB, "results", "avoid-pays-2026-12-14", "avoid_edges_e.json")))))
    per = C.job_cost(circuits, dev, shots, avoid_per_circuit=C.avoid_from_records(job))
    assert one["total"]["layers"]["FAIL"] == 3                 # the W mirrors cross the list on purpose
    assert per["total"]["layers"]["FAIL"] == 0
