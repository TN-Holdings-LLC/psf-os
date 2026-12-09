"""0.4.1: the cost reading (psf_os.cost) and the edge-layer form and check (psf_os.layers).

Ported from the notebook's prototype tests (proto/arm-isa/tests/test_arm_isa.py, 2026-12-09): the cost and layer parts.
The swap network and the measured far CZ stay in the notebook's prototype (not in 0.4.1).
"""
import json
import os

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy

from psf_os import cli
from psf_os import cost as C
from psf_os import device as Dv
from psf_os import layers as Ly


@pytest.fixture(scope="module")
def fez():
    return Dv.fetch_fake("FakeFez")


def test_formulas():
    assert C.seconds_formula(15, 4000) == pytest.approx(18.74)
    assert C.seconds_formula(1, 1000, 1e-4) == pytest.approx(2.6 + 0.269 + 0.1)
    assert C.retention(198, 0.99) == pytest.approx(0.99 ** 396)


def test_row_without_r_has_no_retention(fez):
    a, b = sorted(next(iter(fez.working_couplers())))
    qc = QuantumCircuit(fez.num_qubits, 2)
    qc.sx(a)
    for _ in range(4):
        qc.cz(a, b)
    qc.measure([a, b], [0, 1])
    row = C.circuit_row(qc, fez)
    assert (row["cz"], row["edges"], row["cz_one_qubit"], row["layers"]) == (4, [(a, b)], 4, "PASS")
    assert "whole" not in row and row["length_dt"] is not None
    row = C.circuit_row(qc, fez, r=(0.99, 0.999))
    assert row["whole"] == [pytest.approx(0.99 ** 8), pytest.approx(0.999 ** 8)]
    assert row["one_qubit"] == [pytest.approx(0.99 ** 4), pytest.approx(0.999 ** 4)]


def test_whole_and_one_qubit_part_with_parallel_cz(fez):
    """Many CZ in parallel: the whole-circuit L falls with all of them, one qubit's only with its own."""
    edges = []
    used = set()
    for e in sorted(fez.working_couplers()):
        if not used & set(e):
            edges.append(e)
            used |= set(e)
        if len(edges) == 10:
            break
    qc = QuantumCircuit(fez.num_qubits)
    for e in edges:
        qc.cz(*e)
    res = C.job_cost([qc], fez, 1000, r=(0.99, 0.999))
    t = res["total"]
    assert t["cz_total"] == 10 and t["cz_one_qubit"] == 1
    assert t["whole_most_cz"][0] == pytest.approx(0.99 ** 20)
    assert t["one_qubit_most"][0] == pytest.approx(0.99)


def test_delays_are_priced(fez):
    q = sorted(next(iter(fez.working_couplers())))[0]
    qc = QuantumCircuit(fez.num_qubits)
    qc.delay(1000, q, unit="dt")
    qc.delay(500, q, unit="dt")
    t = C.job_cost([qc, qc], fez, 1000)["total"]
    assert t["seconds_formula_plus_delays"] - t["seconds_formula"] == pytest.approx(1000 * 2 * 1500 * fez.dt)


def _random_line_circuit(n, depth, rng):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        q = int(rng.integers(n))
        if rng.random() < 0.4 and n > 1:
            a = int(rng.integers(n - 1))
            qc.cz(a, a + 1)
        else:
            [qc.rz, qc.rx][int(rng.integers(2))](float(rng.uniform(-3, 3)), q)
            if rng.random() < 0.3:
                qc.sx(q)
    return qc


def test_layers_round_trip_same_operator():
    from qiskit.quantum_info import Operator
    rng = np.random.default_rng(5)
    for _ in range(20):
        qc = _random_line_circuit(5, 40, rng)
        lay = Ly.from_circuit(qc)
        back = Ly.to_circuit(lay)
        assert not lay.not_fitting and not lay.conditional
        assert Ly.same_wires(qc, back)
        assert Operator(qc).equiv(Operator(back))
        assert Ly.check(lay) == dict(result="PASS", problems=[])


def test_layers_report_what_does_not_fit_and_bad_layers(fez):
    qc = QuantumCircuit(3)
    qc.rzz(0.3, 0, 2)
    qc.cz(0, 1)
    lay = Ly.from_circuit(qc)
    assert lay.not_fitting == [("rzz", (0, 2))]
    assert Ly.check(lay)["result"] == "FAIL"
    with pytest.raises(ValueError):
        Ly.to_circuit(lay)
    bad = Ly.Layered(3, 0, [Ly.Layer([], [(0, 1), (1, 2)])], [])
    assert any("twice" in p for p in Ly.check(bad)["problems"])
    work = fez.working_couplers()
    off = next((a, b) for a in range(fez.num_qubits) for b in range(a + 1, fez.num_qubits) if (a, b) not in work
               and fez.qubit_ok(a) and fez.qubit_ok(b))
    assert any("not on a working coupler" in p
               for p in Ly.check(Ly.Layered(fez.num_qubits, 0, [Ly.Layer([], [off])], []), fez)["problems"])
    e = sorted(next(iter(work)))
    assert any("avoided" in p for p in Ly.check(Ly.Layered(fez.num_qubits, 0, [Ly.Layer([], [tuple(e)])], []), fez,
                                                Ly.avoid_pairs({"edges": [{"qubits": e}]}))["problems"])


def test_conditionals_are_a_separate_road(fez):
    a, b = sorted(next(iter(fez.working_couplers())))
    qc = QuantumCircuit(fez.num_qubits, 1)
    qc.sx(a)
    qc.measure(a, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.cz(a, b)
    qc.cz(a, b)
    lay = Ly.from_circuit(qc)
    assert lay.conditional and not lay.not_fitting
    assert Ly.check(lay, fez) == dict(result=Ly.OUTSIDE, problems=[])
    row = C.circuit_row(qc, fez)
    assert row["cz"] == 2 and row["layers"] == Ly.OUTSIDE   # the CZ in the block counted (every block as if it ran)


def test_conditional_cz_is_marked_an_upper_bound(fez, tmp_path, capsys):
    a, b = sorted(next(iter(fez.working_couplers())))
    qc = QuantumCircuit(fez.num_qubits, 1, name="branched")
    qc.measure(a, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.cz(a, b)
    with else_:
        qc.cz(a, b)
        qc.cz(a, b)
    plain = QuantumCircuit(fez.num_qubits, name="plain")
    plain.cz(a, b)
    row = C.circuit_row(qc, fez)
    assert (row["cz"], row["cz_upper_bound"], row["cz_note"]) == (3, True, C.UPPER)   # both branches counted
    assert C.circuit_row(plain, fez)["cz_upper_bound"] is False
    job = str(tmp_path / "job")
    _write_job(job, [qc, plain], fez, 100)
    assert cli.main(["cost", "--job", job, "--json", str(tmp_path / "c.json")]) == 0
    out = capsys.readouterr().out
    assert "branched: CZ 3 (upper bound (every branch counted))" in out
    assert "(upper bound (every branch counted) in 1 circuits)" in out
    t = json.load(open(tmp_path / "c.json"))["total"]
    assert t["cz_upper_bound_circuits"] == 1 and t["cz_note"].startswith(C.UPPER)


def _write_job(path, circuits, dev, shots):
    os.makedirs(path)
    with open(os.path.join(path, "circuits.qpy"), "wb") as f:
        qpy.dump(circuits, f)
    json.dump(dict(device=dev.to_json(), shots=shots), open(os.path.join(path, "manifest.json"), "w"))


def test_cli_cost(tmp_path, fez, capsys):
    a, b = sorted(next(iter(fez.working_couplers())))
    qc = QuantumCircuit(fez.num_qubits, 2)
    qc.cz(a, b)
    qc.measure([a, b], [0, 1])
    job = str(tmp_path / "job")
    _write_job(job, [qc, qc], fez, 1000)
    assert cli.main(["cost", "--job", job]) == 0
    out = capsys.readouterr().out
    assert "cost: 2 circuits; CZ 1..1 per circuit (2 in all) on 1 edges" in out
    assert "whole circuit" not in out and "a reading, not a rule" in out
    assert cli.main(["cost", "--job", job, "--r-low", "0.99", "--r-high", "0.999", "--json",
                     str(tmp_path / "c.json")]) == 0
    assert "whole circuit (the one with the most CZ) 0.98..1.00" in capsys.readouterr().out
    assert json.load(open(tmp_path / "c.json"))["total"]["circuits"] == 2
    with pytest.raises(SystemExit):
        cli.main(["cost", "--job", job, "--r-low", "0.99"])


NOTEBOOK = os.environ.get("PSF_OS_NOTEBOOK")


@pytest.mark.skipif(not NOTEBOOK, reason="the notebook's records: set PSF_OS_NOTEBOOK to its checkout")
def test_same_numbers_as_the_notebook_prototype():
    """The edge scan of 2026-12-07 (the notebook's record): the prototype's numbers (proto/arm-isa/outputs_2026-12-09.txt),
    with r as the notebook's split night reads it (unrounded)."""
    job = os.path.join(NOTEBOOK, "results", "edge-scan-2026-12-07", "edges", "job")
    circuits, dev, shots = C.load_job(job)
    t = C.job_cost(circuits, dev, shots, r=(0.9932417873618542, 0.9981253506762021))["total"]
    assert (t["circuits"], t["cz_min"], t["cz_max"], t["cz_total"], t["edges"]) == (15, 0, 736, 3460, 173)
    assert (t["length_dt_min"], t["length_dt_max"], t["cz_one_qubit"]) == (699, 779, 16)
    assert round(t["seconds_formula"], 1) == 18.7 and round(t["seconds_formula_plus_delays"], 1) == 18.8
    assert [round(x, 2) for x in t["whole_most_cz"]] == [0.00, 0.06]
    assert [round(x, 2) for x in t["one_qubit_most"]] == [0.90, 0.97]
    assert t["layers"] == {"PASS": 15, Ly.OUTSIDE: 0, "FAIL": 0}
