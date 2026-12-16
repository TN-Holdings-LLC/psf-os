"""0.4.2: R5 above MAX_QUBITS active qubits on matrix product states (the notebook's proto/r5-mps, M3 and M4), and
the two kinds of stop as types (spec item 11)."""
import numpy as np
import pytest
from qiskit import QuantumCircuit

from psf_os import footprint as F
from psf_os import mps


def same(a, b, tol=1e-9):
    assert len(a) == len(b)
    for (p1, sv, b1), (p2, st, b2) in zip(a, b):
        assert list(b1) == list(b2) and abs(p1 - p2) <= tol
        assert abs(abs(np.vdot(np.asarray(sv.data), st.dense())) - 1) <= tol


def random_circuit(rng, n):
    qc = QuantumCircuit(n, n)
    for _ in range(int(rng.integers(3, 6))):
        for q in range(n):
            g = int(rng.integers(0, 3))
            if g == 0:
                qc.rx(float(rng.uniform(0, np.pi)), q)
            elif g == 1:
                qc.ry(float(rng.uniform(0, np.pi)), q)
        for q in range(int(rng.integers(0, 2)), n - 1, 2):
            if rng.random() < 0.7:
                qc.cz(q, q + 1)
        m = int(rng.integers(0, n))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            qc.measure(m, m)
            with qc.if_test((qc.clbits[m], 1)):
                qc.x((m + 1) % n)
        elif kind == 1:
            qc.reset(m)
    qc.measure(0, 0)
    return qc


def test_mps_gives_the_state_vector_branches_up_to_14():
    rng = np.random.default_rng(1217)
    for _ in range(30):
        qc = random_circuit(rng, int(rng.integers(2, 15)))
        same(F._simulate(qc, ())[0], mps.simulate(qc, ())[0])


def chain(n):
    qc = QuantumCircuit(n, n + 1)

    def step():
        for q in range(n):
            qc.rx(0.25, q)
        for q in range(n - 1):
            qc.rzz(0.5, q, q + 1)
        for q in range(n):
            qc.rx(0.25, q)
    for q in range(0, n, 2):
        qc.x(q)
    step()
    step()
    qc.measure(n // 2, n)
    with qc.if_test((qc.clbits[n], 1)):
        qc.x(n // 2 + 1)
    step()
    step()
    qc.measure(0, 0)
    return qc


def test_above_14_runs_on_mps():
    qc = chain(20)
    with pytest.raises(ValueError):
        F._simulate(qc, ())                       # the state-vector path keeps its bound
    dist = F.exact_distribution(qc)
    assert abs(sum(dist.values()) - 1) < 1e-9
    _, wins, plan = F._decide_likely(qc)
    assert len(plan) == len(wins) == 1


def test_14_and_below_unchanged():
    qc = chain(14)
    a = F._simulate(qc, ())[0]
    b = F._simulate_any(qc, ())[0]
    assert a is not None and len(a) == len(b)
    for (p1, s1, b1), (p2, s2, b2) in zip(a, b):
        assert p1 == p2 and list(b1) == list(b2) and np.array_equal(np.asarray(s1.data), np.asarray(s2.data))


def test_work_bound_counts_the_mps_numbers():
    with pytest.raises(F.BoundExceeded):
        mps.simulate(chain(20), (), max_work=1000, bound_error=F.BoundExceeded)


def test_two_kinds_of_stop():
    inner = QuantumCircuit(2, 2)
    inner.h(0)
    inner.measure(0, 0)
    with inner.if_test((inner.clbits[0], 1)):
        inner.measure(1, 1)
    with pytest.raises(F.Unsupported):
        F._simulate_any(inner, ())
    work = QuantumCircuit(14, 14)
    for k in range(14):
        work.h(k)
    work.measure(range(14), range(14))
    with pytest.raises(F.BoundExceeded):
        F._simulate_any(work, ())
    assert issubclass(F.BoundExceeded, ValueError) and issubclass(F.Unsupported, ValueError)
