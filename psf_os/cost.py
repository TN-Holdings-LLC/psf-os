"""The cost of a built job, read before it is sent (0.4.1; from the notebook's prototype proto/arm-isa/cost.py of
2026-12-09).

A reading, not a rule: it does not decide whether a job is sent, and it holds no threshold. From the job's circuits and
its device record (the coupling graph, the failed marks and the record's instruction lengths; no quality number) it
gives, per circuit and in all:
  - the CZ count, the edges that take a CZ, the length in dt (`psf_os.compiled.schedule` on the record's lengths);
  - the most CZ on one qubit;
  - the seconds by the formula 2.6 + 2.69e-4 x circuits x shots, plus shots x the sum of the circuits' delays (in
    seconds, by the record's dt), the delays being charged by the device;
  - only when the user gives a per-CZ retention r (its low and high ends, from the user's own records; there is no
    default), two retentions side by side: the whole circuit's L = r^(2 N_cz), and one qubit's r^(the CZ on that
    qubit, the most in the circuit). Which of the two to read depends on what the job reads: a reading of the whole
    register follows the first, a reading of each qubit (or each edge) on its own the second. For a circuit with many CZ
    in parallel they are far apart. The notebook's own example of r: 1 - 6.8e-3 to 1 - 1.9e-3 (its split night of
    2026-12-04).
The edge-layer check (`psf_os.layers`) is given in the same table. CZ inside conditional blocks are counted as if every
branch ran: for such a circuit the CZ count (and what follows from it) is an upper bound, and the circuit's line, the
total line and the JSON say so ("upper bound (every branch counted)"). Such circuits are outside the edge-layer form, a
separate road. The exit code is 1 only when a circuit fails the edge-layer check; the retentions never change it.

    psf-os cost --job JOB_DIR [--r-low X --r-high Y] [--avoid avoid_edges.json | --avoid-per-circuit] [--kak]
                [--json OUT.json]
0.4.2: --avoid-per-circuit checks each circuit against its own run record's "listed" edges (spec item 12; one list
per job stays the default); --kak prints beside each circuit the least CZ its two-qubit blocks need (spec item 13; the
count R2 reads stays the CZ as written).
"""
from __future__ import annotations

import json
import os

from psf_os import device as Dv
from psf_os import layers as Ly

SECONDS = (2.6, 2.69e-4)
UPPER = "upper bound (every branch counted)"


def seconds_formula(n_circuits, shots, delay_seconds_per_shot=0.0):
    """2.6 + 2.69e-4 x circuits x shots, plus shots x the sum of the circuits' delays in seconds."""
    return SECONDS[0] + SECONDS[1] * n_circuits * shots + shots * delay_seconds_per_shot


def retention(n_cz, r):
    """The whole circuit's L = r^(2 N_cz)."""
    return r ** (2 * n_cz)


def _cz_ops(qc):
    """(the CZ of qc with their qubits, conditional blocks opened and every branch counted; True when qc holds a
    conditional block, so that the count is an upper bound)."""
    out = []
    branched = []

    def rec(c, qmap):
        for x in c.data:
            op = x.operation
            qs = [qmap[c.find_bit(q).index] for q in x.qubits]
            if getattr(op, "blocks", None):
                branched.append(True)
                for b in op.blocks:
                    if b is not None:
                        rec(b, {j: qs[j] for j in range(len(qs))})
            elif op.name == "cz":
                out.append(tuple(qs))
    rec(qc, {i: i for i in range(qc.num_qubits)})
    return out, bool(branched)


def _delay_dt(qc):
    """The circuit's delay in dt: the longest sum over one qubit, as psf_os.job.delay_record (0.4.2: control-flow
    blocks opened, a branching block counted by its longest branch)."""
    from psf_os.job import delay_per_qubit
    return max(delay_per_qubit(qc).values(), default=0)


def least_cz_by_kak(qc):
    """0.4.2 (spec item 13, beside only): the least number of CZ the circuit's two-qubit blocks need, block by block
    (qiskit's Collect2qBlocks; each block's least CZ by the KAK (Weyl) decomposition). The count R2 reads is the CZ as
    written; this number is printed beside it. None when the circuit holds control flow (blocks not collected there)."""
    if qc.has_control_flow_op():
        return None
    from qiskit.circuit.library import CZGate
    from qiskit.converters import circuit_to_dag
    from qiskit.quantum_info import Operator
    from qiskit.synthesis import TwoQubitBasisDecomposer
    from qiskit.transpiler.passes import Collect2qBlocks
    small = qc.remove_final_measurements(inplace=False)
    small.data = [x for x in small.data if x.operation.name not in ("barrier", "delay", "measure", "reset")]
    dag = circuit_to_dag(small)
    p = Collect2qBlocks()
    p.run(dag)
    dec = TwoQubitBasisDecomposer(CZGate())
    total = 0
    for block in p.property_set["block_list"]:
        qs = sorted({q for node in block for q in node.qargs}, key=lambda q: small.find_bit(q).index)
        if len(qs) != 2 or not any(node.op.name == "cz" for node in block):
            continue
        from qiskit import QuantumCircuit
        b = QuantumCircuit(2)
        pos = {q: i for i, q in enumerate(qs)}
        for node in block:
            b.append(node.op, [pos[q] for q in node.qargs])
        total += int(dec.num_basis_gates(Operator(b).data))
    return total


def circuit_row(qc, dev, r=None, avoid=(), kak=False):
    from psf_os.compiled import schedule
    cz, upper = _cz_ops(qc)
    per_q = {}
    for e in cz:
        for q in e:
            per_q[q] = per_q.get(q, 0) + 1
    s = schedule(qc, dev.timing) if dev.timing else None
    lay = Ly.from_circuit(qc)
    chk = Ly.check(lay, dev, avoid)
    row = dict(name=qc.name, cz=len(cz), cz_upper_bound=upper, cz_note=UPPER if upper else None, edges=sorted({tuple(sorted(e)) for e in cz}),
               cz_one_qubit=max(per_q.values(), default=0),
               length_dt=None if s is None or "missing" in s else s["length_dt"],
               delay_dt=_delay_dt(qc), cz_layers=len(lay.layers), layers=chk["result"], problems=chk["problems"])
    if kak:
        row["cz_least_by_kak"] = least_cz_by_kak(qc)
    if r is not None:
        lo, hi = r
        row["whole"] = [retention(row["cz"], lo), retention(row["cz"], hi)]
        row["one_qubit"] = [lo ** row["cz_one_qubit"], hi ** row["cz_one_qubit"]]
    return row


def job_cost(circuits, dev, shots, r=None, avoid=(), avoid_per_circuit=None, kak=False):
    """avoid_per_circuit (0.4.2, spec item 12): a list, one avoid set per circuit, used in place of the one list."""
    if avoid_per_circuit is not None and len(avoid_per_circuit) != len(circuits):
        raise ValueError(f"{len(avoid_per_circuit)} avoid lists for {len(circuits)} circuits")
    rows = [circuit_row(qc, dev, r, avoid_per_circuit[k] if avoid_per_circuit is not None else avoid, kak)
            for k, qc in enumerate(circuits)]
    delay_s = sum(x["delay_dt"] for x in rows) * dev.dt if dev.dt else 0.0
    edges = set()
    for x in rows:
        edges |= {tuple(e) for e in x["edges"]}
    lens = [x["length_dt"] for x in rows if x["length_dt"] is not None]
    worst = max(rows, key=lambda x: x["cz"]) if rows else None
    total = dict(circuits=len(rows), shots=shots, cz_min=min((x["cz"] for x in rows), default=0),
                 cz_max=max((x["cz"] for x in rows), default=0), cz_total=sum(x["cz"] for x in rows),
                 edges=len(edges), length_dt_min=min(lens) if lens else None,
                 length_dt_max=max(lens) if lens else None, length_unknown=len(rows) - len(lens),
                 cz_one_qubit=max((x["cz_one_qubit"] for x in rows), default=0),
                 cz_upper_bound_circuits=sum(1 for x in rows if x["cz_upper_bound"]),
                 seconds_formula=seconds_formula(len(rows), shots) if shots else None,
                 seconds_formula_plus_delays=seconds_formula(len(rows), shots, delay_s) if shots else None,
                 layers={k: sum(1 for x in rows if x["layers"] == k) for k in ("PASS", Ly.OUTSIDE, "FAIL")})
    if r is not None and rows:
        total["whole_most_cz"] = worst["whole"]
        total["one_qubit_most"] = [r[0] ** total["cz_one_qubit"], r[1] ** total["cz_one_qubit"]]
    total["r"] = list(r) if r is not None else None
    total["cz_note"] = (f"{UPPER} in {total['cz_upper_bound_circuits']} circuits"
                        if total["cz_upper_bound_circuits"] else None)
    return dict(rows=rows, total=total)


def load_job(job_dir):
    """(circuits, device, shots) of a job folder (circuits.qpy and manifest.json, whose "device" is the record)."""
    from qiskit import qpy
    man = json.load(open(os.path.join(job_dir, "manifest.json")))
    with open(os.path.join(job_dir, "circuits.qpy"), "rb") as f:
        circuits = list(qpy.load(f))
    return circuits, Dv.Device(**man["device"]), man.get("shots")


def _r_text(r):
    return f"r 1 - {1 - r[0]:.1e} .. 1 - {1 - r[1]:.1e}"


def lines(res):
    """The table as text: one line per circuit, then the total."""
    t = res["total"]
    out = []
    for k, x in enumerate(res["rows"]):
        ln = f"{x['length_dt']} dt" if x["length_dt"] is not None else "length unknown"
        up = f" ({UPPER})" if x["cz_upper_bound"] else ""
        s = f"{k:3d} {x['name']}: CZ {x['cz']}{up} on {len(x['edges'])} edges, {x['cz_layers']} CZ layers; {ln}; " \
            f"one qubit at most {x['cz_one_qubit']} CZ"
        if "whole" in x:
            s += f"; whole {x['whole'][0]:.2f}..{x['whole'][1]:.2f}, one qubit {x['one_qubit'][0]:.2f}..{x['one_qubit'][1]:.2f}"
        if x.get("cz_least_by_kak") is not None:
            s += f"; beside: least CZ by KAK {x['cz_least_by_kak']}"
        s += f"; layers {x['layers']}"
        if x["problems"]:
            s += f" ({x['problems'][0]})"
        out.append(s)
    ln = f"{t['length_dt_min']}..{t['length_dt_max']} dt" if t["length_dt_max"] is not None else \
        "unknown (no instruction lengths in the device record)"
    s = f"cost: {t['circuits']} circuits; CZ {t['cz_min']}..{t['cz_max']} per circuit ({t['cz_total']} in all) on " \
        f"{t['edges']} edges" + (f" ({t['cz_note']})" if t["cz_note"] else "") + \
        f"; length {ln}; one qubit at most {t['cz_one_qubit']} CZ"
    if t.get("r"):
        s += f"; whole circuit (the one with the most CZ) {t['whole_most_cz'][0]:.2f}..{t['whole_most_cz'][1]:.2f}, " \
             f"one qubit {t['one_qubit_most'][0]:.2f}..{t['one_qubit_most'][1]:.2f} ({_r_text(t['r'])}; " \
             "which one to read depends on what the job reads)"
    if t["seconds_formula"] is not None:
        s += f"; {t['circuits']} x {t['shots']} shots: {t['seconds_formula']:.1f} s by the formula, " \
             f"{t['seconds_formula_plus_delays']:.1f} s with the delays"
    lc = t["layers"]
    s += f"; edge layers: PASS {lc['PASS']}, outside the form {lc[Ly.OUTSIDE]}, FAIL {lc['FAIL']}"
    out.append(s)
    out.append("cost: a reading, not a rule: it does not decide whether the job is sent")
    return out


def avoid_from_records(job_dir, runs_dir=None):
    """0.4.2 (spec item 12): per circuit, the edges its own run record lists ("listed", [] when none), from runs_dir
    (default: the job folder's sibling runs/), in the job's circuit order."""
    runs_dir = runs_dir or os.path.join(os.path.dirname(os.path.abspath(job_dir)), "runs")
    man = json.load(open(os.path.join(job_dir, "manifest.json")))
    out = []
    for p in man["pubs"]:
        rec = json.load(open(os.path.join(runs_dir, man["cells"][p["cell"]]["name"] + ".json")))
        out.append([tuple(sorted(e)) for e in rec.get("listed", [])])
    return out


def main(job_dir, r_low=None, r_high=None, avoid_file=None, json_out=None, avoid_per_circuit=False, kak=False):
    if (r_low is None) != (r_high is None):
        raise SystemExit("cost: give both --r-low and --r-high, or neither")
    if avoid_file and avoid_per_circuit:
        raise SystemExit("cost: give --avoid (one list for the job) or --avoid-per-circuit, not both")
    r = (r_low, r_high) if r_low is not None else None
    avoid = Ly.avoid_pairs(json.load(open(avoid_file))) if avoid_file else ()
    circuits, dev, shots = load_job(job_dir)
    per = avoid_from_records(job_dir) if avoid_per_circuit else None
    res = job_cost(circuits, dev, shots, r, avoid, per, kak)
    for s in lines(res):
        print(s)
    if json_out:
        json.dump(res, open(json_out, "w"), indent=1)
    return 1 if res["total"]["layers"]["FAIL"] else 0
