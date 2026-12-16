"""psf-os 0.4.2: the night's readout check as one step (from the notebook's gpu/readout_pre.py, tools/avoid_edges_v2.py
readout_shares and tools/avoid_edges_e.py, through its prototype proto/readout; the owner's decision of 2026-12-16:
psf-os takes the step, and placement takes the low qubits out through the list's reason e).

    psf-os readout build --device DEV_DIR --out OUT [--shots 4000] [--max-seconds S]
    psf-os readout score --out OUT [--below 0.90]
    psf-os readout list --list AVOID.json --scan SCAN_DIR --readout OUT [--readout OUT2 ...] --to LIST_E.json [--below 0.90]

build: two circuits on every working qubit (every qubit not marked failed), measured at once: readout0 prepares
|0...0>, readout1 |1...1> (one x on each qubit). No two-qubit gate. Records carry role readout0 / readout1 and the
measured qubits. score: per qubit P(0 | |0>) and P(1 | |1>) with binomial SEs (OUT/readout.json), and the qubits whose
smaller share is below the threshold. list: a scan's avoid list with reason e added: a scored edge touching a low
qubit (the mean over the readout pairs given); the list's own edges and reasons are kept. Rule (e) was written after
data were seen (the owner, 2026-12-13): for placing circuits only, never a word of a declaration. No calibration number
is read. The paths written are relative to the current folder when inside it, else OUT/<name>: no machine's path.
"""
from __future__ import annotations

import json
import math
import os

from psf_os.registry import sha256_file


def working_qubits(dev):
    failed = set(dev.failed_qubits)
    return [q for q in range(dev.num_qubits) if q not in failed]


def circuit(dev, qubits, ones):
    from qiskit import ClassicalRegister, QuantumCircuit
    qc = QuantumCircuit(dev.num_qubits)
    qc.add_register(ClassicalRegister(len(qubits), "meas"))
    if ones:
        for q in qubits:
            qc.x(q)
    qc.barrier(*qubits)
    for k, q in enumerate(qubits):
        qc.measure(q, k)
    return qc


def where(p):
    ap = os.path.abspath(p)
    here = os.path.abspath(os.getcwd())
    return os.path.relpath(ap, here) if ap.startswith(here + os.sep) else "OUT/" + os.path.basename(ap.rstrip(os.sep))


def build(dev, out, shots=4000, max_seconds=60, margins=None):
    from qiskit import qpy
    from psf_os import job as J
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists")
    qs = working_qubits(dev)
    runs = os.path.join(out, "runs")
    os.makedirs(runs)
    for ones in (0, 1):
        name = f"readout_pre_ro{ones}"
        qf = os.path.join(runs, name + ".qpy")
        with open(qf, "wb") as fh:
            qpy.dump([circuit(dev, qs, ones)], fh)
        rec = dict(kind="readout", psfos_role="user", device=dev.name, valid=True, shots=shots,
                   export=dict(qpy=name + ".qpy", circuits=1, sha256=sha256_file(qf)),
                   role=f"readout{ones}", chain=qs, measured=qs, cz_planned=0)
        json.dump(rec, open(os.path.join(runs, name + ".json"), "w"), indent=1)
    man = J.assemble(dev, runs, os.path.join(out, "job"), max_seconds=max_seconds, margins=margins,
                     extra=dict(readout=dict(qubits=len(qs))))
    return dict(qubits=len(qs), failed=sorted(dev.failed_qubits), circuits=2, shots=shots, limit=man.get("limit"),
                qpu_seconds_model=man["qpu_seconds_model"])


def counts_by_name(out):
    """{name: {key: count}} from OUT/job/raw_counts.json through the manifest's pubs and cells."""
    import ast
    job = os.path.join(out, "job")
    man = json.load(open(os.path.join(job, "manifest.json")))
    raw = json.load(open(os.path.join(job, "raw_counts.json")))
    cell = {c["cell"]: c["name"] for c in man["cells"]}
    res = {}
    for row in raw["rows"]:
        c = row["counts"]
        c = ast.literal_eval(c) if isinstance(c, str) else c
        res[cell[man["pubs"][int(row["pub"])]["cell"]]] = {k: int(v) for k, v in c.items()}
    return res


def _records(out):
    runs = os.path.join(out, "runs")
    return {f[:-5]: json.load(open(os.path.join(runs, f))) for f in sorted(os.listdir(runs)) if f.endswith(".json")}


def shares(outs):
    """Per qubit: the mean P(0 | |0>) over its readout0 readings and the mean P(1 | |1>) over its readout1 readings in
    the given job folders (tools/avoid_edges_v2.readout_shares' definition), with the readings' count. A qubit read
    in only one of the two is refused (ValueError): a readout pair is needed."""
    from psf_os.keys import bit
    p0, p1 = {}, {}
    for out in outs:
        cnt = counts_by_name(out)
        for nm, r in _records(out).items():
            if r.get("role") not in ("readout0", "readout1"):
                continue
            c = cnt[nm]
            n = sum(c.values())
            for j, q in enumerate(r["measured"]):
                n1 = sum(v for key, v in c.items() if bit(key, j) == 1)
                share0 = (1 + (n - 2 * n1) / n) / 2                 # as avoid_edges_v2: from <Z>, to the last bit
                (p0 if r["role"] == "readout0" else p1).setdefault(q, []).append(
                    share0 if r["role"] == "readout0" else 1 - share0)
    qs = sorted(set(p0) | set(p1))
    if not qs:
        raise ValueError("no readout0 / readout1 records in " + ", ".join(outs))
    half = [q for q in qs if q not in p0 or q not in p1]
    if half:
        raise ValueError(f"qubits read in only one of readout0 / readout1: {half[:6]} (a readout pair is needed)")
    return {q: dict(p0_given_0=sum(p0[q]) / len(p0[q]), p1_given_1=sum(p1[q]) / len(p1[q]),
                    readings=[len(p0[q]), len(p1[q])]) for q in qs}


def low_qubits(sh, below=0.90):
    return sorted(q for q, v in sh.items() if min(v["p0_given_0"], v["p1_given_1"]) < below)


def score(out, below=0.90):
    """readout_pre's score: per qubit the two shares and their SEs (OUT/readout.json), the low qubits."""
    cnt = counts_by_name(out)
    from psf_os.keys import bit
    share = {}
    for nm, r in _records(out).items():
        c = cnt[nm]
        n = sum(c.values())
        for j, q in enumerate(r["measured"]):
            n1 = sum(v for key, v in c.items() if bit(key, j) == 1)
            p = (n - n1) / n if r["role"] == "readout0" else n1 / n
            share.setdefault(q, {})["p0_given_0" if r["role"] == "readout0" else "p1_given_1"] = p
            share[q]["se0" if r["role"] == "readout0" else "se1"] = math.sqrt(p * (1 - p) / n)
    low = sorted(q for q, v in share.items() if min(v["p0_given_0"], v["p1_given_1"]) < below)
    doc = dict(below=below, qubits={str(q): v for q, v in sorted(share.items())}, low_qubits=low)
    json.dump(doc, open(os.path.join(out, "readout.json"), "w"), indent=1)
    return doc


def add_reason_e(list_doc, scan_score, sh, below=0.90, sources=None):
    """A scan's avoid list (tools/avoid_edges.py's form) with reason e added, as tools/avoid_edges_e.make."""
    def key(e):
        a, b = (int(x) for x in e.split("-")) if isinstance(e, str) else e
        return (min(a, b), max(a, b))
    scored = [key(r["edge"]) for r in scan_score["rows"]]
    low = low_qubits(sh, below)
    items = {key(i["edge"]): dict(i) for i in list_doc["edges"]}
    for e in scored:
        if set(e) & set(low):
            it = items.setdefault(e, dict(edge=f"{e[0]}-{e[1]}", qubits=list(e), reasons=[], low_qubits=[]))
            it["reasons"] = sorted(set(it["reasons"]) | {"e"})
            it["low_qubits_e"] = sorted(set(e) & set(low))
    edges = [items[k] for k in sorted(items)]
    out = dict(list_doc)
    for k, v in (sources or {}).items():
        out[k] = v
    if isinstance(out.get("source"), str) and (out["source"].startswith("/") or ":\\" in out["source"]
                                               or out["source"].startswith("..")):
        out["source"] = "OUT/" + os.path.basename(out["source"].rstrip("/\\"))
    out["rule"] = dict(list_doc.get("rule", {}), e=f"touches a qubit whose smaller readout share (P(0 | |0>), "
                                                   f"P(1 | |1>)) is below {below}")
    out["note_e"] = ("(e) is a rule added after data were seen (owner, 2026-12-13): for placing circuits only, never a "
                     "word of a declaration")
    out["low_qubits_e"] = low
    out["readout_low"] = {str(q): sh[q] for q in low}
    out["readout_judged_qubits"] = len(sh)
    c = dict(list_doc.get("counts", {}))
    c.update(e=sum("e" in i["reasons"] for i in edges), edges=len(edges), e_only=sum(i["reasons"] == ["e"] for i in edges))
    out["counts"] = c
    out["edges"] = edges
    return out


def main(argv=None):
    import argparse
    from psf_os import device as Dv
    ap = argparse.ArgumentParser(prog="psf-os readout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--device", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shots", type=int, default=4000)
    b.add_argument("--max-seconds", type=float, default=60)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--below", type=float, default=0.90)
    li = sub.add_parser("list")
    li.add_argument("--list", required=True)
    li.add_argument("--scan", required=True)
    li.add_argument("--readout", action="append", required=True)
    li.add_argument("--to", required=True)
    li.add_argument("--below", type=float, default=0.90)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        rep = build(Dv.Device.load(a.device), a.out, a.shots, a.max_seconds)
        print(f"readout build: {rep['qubits']} working qubits (failed {rep['failed']}); 2 circuits x {a.shots} shots; "
              f"limit {rep['limit']}")
        return 0
    if a.cmd == "score":
        doc = score(a.out, a.below)
        print(f"readout score: {len(doc['qubits'])} qubits; below {a.below}: {doc['low_qubits'] or 'none'}")
        return 0
    if os.path.exists(a.to):
        raise SystemExit(f"STOP: {a.to} exists")
    doc = add_reason_e(json.load(open(a.list)), json.load(open(os.path.join(a.scan, "score.json"))),
                       shares(a.readout), a.below,
                       sources=dict(source_list=where(a.list), source_scan=where(a.scan),
                                    readout=[where(x) for x in a.readout]))
    json.dump(doc, open(a.to, "w"), indent=1)
    print(f"readout list: {doc['counts']['edges']} edges, (e) {doc['counts']['e']} ({doc['counts']['e_only']} by (e) "
          f"alone); low qubits {doc['low_qubits_e']}")
    return 0
