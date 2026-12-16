"""0.4.2: psf-os readout (from the notebook's gpu/readout_pre.py and tools/avoid_edges_e.py, through proto/readout)."""
import gzip
import json
import os
import shutil

import pytest

from psf_os import device as Dv
from psf_os import readout as R

NB = os.environ.get("TOQB_DIR")
need_nb = pytest.mark.skipif(not NB, reason="needs the lab notebook (TOQB_DIR) for the 2026-12-14 records")


def night():
    return os.path.join(NB, "results", "avoid-pays-2026-12-14")


@need_nb
def test_build_gives_the_recorded_circuits(tmp_path):
    from qiskit import qpy
    dev = Dv.Device.load(os.path.join(night(), "fetch_in", "ibm_fez", "dev"))
    R.build(dev, str(tmp_path / "pre"), shots=4000)
    for ones in (0, 1):
        name = f"readout_pre_ro{ones}.qpy"
        new = qpy.load(open(tmp_path / "pre" / "runs" / name, "rb"))[0]
        src = os.path.join(night(), "pre", "runs", name)
        rec = qpy.load(gzip.open(src + ".gz", "rb") if os.path.exists(src + ".gz") else open(src, "rb"))[0]
        assert [(x.operation.name, [new.find_bit(q).index for q in x.qubits]) for x in new.data] == \
               [(x.operation.name, [rec.find_bit(q).index for q in x.qubits]) for x in rec.data]


@need_nb
def test_score_and_list_give_the_recorded_night(tmp_path):
    pre = tmp_path / "pre"
    shutil.copytree(os.path.join(night(), "pre"), pre)
    doc = R.score(str(pre))
    want = json.load(open(os.path.join(night(), "pre", "readout.json")))
    assert doc["low_qubits"] == want["low_qubits"] == [25, 81, 83, 102, 113, 148]
    for q, v in want["qubits"].items():
        assert abs(doc["qubits"][q]["p0_given_0"] - v["p0_given_0"]) < 1e-12
        assert abs(doc["qubits"][q]["p1_given_1"] - v["p1_given_1"]) < 1e-12
    scan = os.path.join(NB, "results", "edge-repeat-F-2026-12-12", "edges")
    mine = R.add_reason_e(json.load(open(os.path.join(scan, "avoid_edges.json"))),
                          json.load(open(os.path.join(scan, "score.json"))), R.shares([str(pre)]))
    rec = json.load(open(os.path.join(night(), "avoid_edges_e.json")))
    assert mine["edges"] == rec["edges"] and mine["readout_low"] == rec["readout_low"]
    assert not mine["source"].startswith("/") and ":\\" not in mine["source"]


@need_nb
def test_half_a_pair_stops(tmp_path):
    pre = tmp_path / "pre"
    shutil.copytree(os.path.join(night(), "pre"), pre)
    for f in os.listdir(pre / "runs"):
        if f.endswith(".json") and json.load(open(pre / "runs" / f)).get("role") == "readout1":
            os.remove(pre / "runs" / f)
    with pytest.raises(ValueError):
        R.shares([str(pre)])


def test_where_never_absolute():
    assert R.where("/somewhere/else/edges") == "OUT/edges"
