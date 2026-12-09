"""Edge layers: a circuit read as layers of CZ on the device's edges, each after a slice of one-qubit operations, and
checked against the device record (0.4.1; from the notebook's prototype proto/arm-isa/layers.py of 2026-12-09).

The form: `Layered(n, layers, tail)`. A layer is applied as its one-qubit operations (`oneq`, in order) and then its CZ
pairs (`cz`, no qubit twice); `tail` holds the one-qubit operations after the last CZ layer. A one-qubit operation is
any operation on one qubit (rz, sx, x, delay, measure, reset, ...); barriers carry no operation and are dropped
(counted). An operation on two or more qubits other than CZ does not fit and is reported.

Circuits that branch on a mid-circuit measurement (if_else, and any other control flow) are not in the form and are not
made to fit it: they are a separate road. `from_circuit` lists them under `conditional`, and `check` passes them with
the words "outside the form (conditional operations): a separate road" (never a failure). The form holds no classical
control, on purpose.

`from_circuit` puts every operation as early as its qubits allow (as soon as possible on the CZ layers): a qubit that
has passed t CZ layers puts its next one-qubit operation into slice t, and a CZ on (a, b) goes to layer max(t_a, t_b).
The order of the operations on every qubit is kept, so `to_circuit` gives the same operations on every wire in the
same order (`same_wires`), which is the same circuit.

`check(layered, dev, avoid)` reads the form against the device record: no qubit twice in a CZ layer, every CZ on a
working coupler, no CZ on an avoided edge, no operation on a failed qubit. It reads the coupling graph and the failed
marks only (no quality number).
"""
from __future__ import annotations

from dataclasses import dataclass, field

OUTSIDE = "outside the form (conditional operations): a separate road"


@dataclass
class Layer:
    oneq: list = field(default_factory=list)   # [(name, qubit, params, clbits)]
    cz: list = field(default_factory=list)     # [(a, b)]


@dataclass
class Layered:
    n: int
    n_clbits: int
    layers: list
    tail: list
    dropped_barriers: int = 0
    not_fitting: list = field(default_factory=list)   # [(name, qubits)]: two-qubit (or more) operations other than CZ
    conditional: list = field(default_factory=list)   # [(name, qubits)]: control flow, the separate road


def _params(op):
    if op.name == "delay":
        return (op.params[0], op.unit)
    return tuple(float(p) for p in op.params)


def from_circuit(qc) -> Layered:
    t = [0] * qc.num_qubits
    layers, tail, misfit, cond, barriers = [], [], [], [], 0

    def layer(i):
        while len(layers) <= i:
            layers.append(Layer())
        return layers[i]

    pending = {}   # qubit -> one-qubit operations waiting for the qubit's next CZ (else the tail)
    for x in qc.data:
        op = x.operation
        qs = [qc.find_bit(q).index for q in x.qubits]
        if op.name == "barrier":
            barriers += 1
            continue
        if getattr(op, "blocks", None):
            cond.append((op.name, tuple(qs)))
            continue
        if op.name == "cz" and len(qs) == 2:
            a, b = qs
            L = max(t[a], t[b])
            for q in (a, b):
                for item in pending.pop(q, []):
                    layer(t[q]).oneq.append(item)
            layer(L).cz.append((a, b))
            t[a] = t[b] = L + 1
            continue
        if len(qs) == 1:
            cl = tuple(qc.find_bit(c).index for c in x.clbits)
            pending.setdefault(qs[0], []).append((op.name, qs[0], _params(op), cl))
            continue
        misfit.append((op.name, tuple(qs)))
    for q, items in pending.items():
        for item in items:
            if t[q] < len(layers):
                layer(t[q]).oneq.append(item)
            else:
                tail.append(item)
    return Layered(qc.num_qubits, qc.num_clbits, layers, tail, barriers, misfit, cond)


def _apply(qc, item):
    name, q, params, cl = item
    if name == "measure":
        qc.measure(q, cl[0])
    elif name == "delay":
        qc.delay(params[0], q, unit=params[1])
    elif name == "reset":
        qc.reset(q)
    else:
        from qiskit.circuit.library import get_standard_gate_name_mapping
        g = get_standard_gate_name_mapping()[name]
        if params:
            g = type(g)(*params)
        qc.append(g, [q])


def to_circuit(lay: Layered):
    """The circuit of a Layered that fits the form (no conditional, nothing that does not fit)."""
    if lay.conditional or lay.not_fitting:
        raise ValueError("only a circuit that fits the form can be rebuilt from its layers")
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(lay.n, lay.n_clbits)
    for L in lay.layers:
        for item in L.oneq:
            _apply(qc, item)
        for a, b in L.cz:
            qc.cz(a, b)
    for item in lay.tail:
        _apply(qc, item)
    return qc


def wires(qc):
    """Per qubit, the sequence of (name, params, qubits, clbits) of the operations on it (barriers left out)."""
    out = [[] for _ in range(qc.num_qubits)]
    for x in qc.data:
        op = x.operation
        if op.name == "barrier":
            continue
        qs = [qc.find_bit(q).index for q in x.qubits]
        cl = tuple(qc.find_bit(c).index for c in x.clbits)
        if op.name == "delay":
            par = (op.params[0], op.unit)
        else:
            par = tuple(round(float(p), 12) if isinstance(p, (int, float)) else repr(p) for p in op.params)
        for q in qs:
            out[q].append((op.name, par, tuple(sorted(qs)), cl))
    return out


def same_wires(a, b) -> bool:
    return wires(a) == wires(b)


def avoid_pairs(doc) -> list:
    """The avoided edges of an avoid list: the notebook's avoid_edges.json ({"edges": [{"qubits": [a, b], ...}]}),
    or a plain list of [a, b]."""
    edges = doc.get("edges", []) if isinstance(doc, dict) else doc
    return [tuple(sorted(e["qubits"] if isinstance(e, dict) else e)) for e in edges]


def check(lay: Layered, dev=None, avoid=()) -> dict:
    """{"result": "PASS" | "FAIL" | OUTSIDE, "problems": [...]}. A circuit with conditional operations passes with
    the words OUTSIDE (its CZ outside the blocks are still read against the record, and a problem there is a FAIL)."""
    probs = []
    for i, L in enumerate(lay.layers):
        seen = set()
        for a, b in L.cz:
            if a in seen or b in seen:
                probs.append(f"layer {i}: a qubit twice ({a}, {b})")
            seen |= {a, b}
    if lay.not_fitting:
        probs.append(f"{len(lay.not_fitting)} operations do not fit the form (first: {lay.not_fitting[0]})")
    if dev is not None:
        work = {tuple(sorted(e)) for e in dev.working_couplers()}
        failed = set(dev.failed_qubits)
        av = {tuple(sorted(e)) for e in avoid}
        for i, L in enumerate(lay.layers):
            for a, b in L.cz:
                e = tuple(sorted((a, b)))
                if e not in work:
                    probs.append(f"layer {i}: CZ {e} not on a working coupler")
                if e in av:
                    probs.append(f"layer {i}: CZ {e} on an avoided edge")
        used = {it[1] for L in lay.layers for it in L.oneq} | {v for L in lay.layers for e in L.cz for v in e}
        used |= {it[1] for it in lay.tail}
        bad = sorted(used & failed)
        if bad:
            probs.append(f"operations on failed qubits {bad[:6]}")
    if probs:
        return dict(result="FAIL", problems=probs)
    return dict(result=OUTSIDE if lay.conditional else "PASS", problems=[])
