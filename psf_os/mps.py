"""psf-os 0.4.2: R5's branching simulation on matrix product states, used above MAX_QUBITS active qubits (from the
notebook's proto/r5-mps; Vidal 2003). The same inputs, outputs and branch order as psf_os.footprint._simulate; the
state of a branch is an MPS over the active qubits instead of a state vector.

Exact up to dropping singular values below CUT x the largest. Gates on more than two qubits are refused. The bound
(the owner's decision of 2026-12-16 04:19 CET): the numbers held in all branches' tensors (the sum over branches and
sites of left bond x 2 x right bond) at most max_work, the same 2^20 budget as the state-vector path.
"""
from __future__ import annotations

import numpy as np

CUT = 1e-14


class MPS:
    """Sites 0..n-1 = the active qubits in order (site i is bit i of a little-endian state-vector index)."""

    def __init__(self, n):
        self.n = n
        self.t = []
        for _ in range(n):
            a = np.zeros((1, 2, 1), complex)
            a[0, 0, 0] = 1
            self.t.append(a)

    def copy(self):
        m = MPS.__new__(MPS)
        m.n = self.n
        m.t = [a.copy() for a in self.t]
        return m

    def size(self):
        return sum(a.size for a in self.t)

    def bond(self):
        return max(max(a.shape[0], a.shape[2]) for a in self.t)

    # ---- gates
    def one(self, u, k):
        self.t[k] = np.einsum("ab,lbr->lar", u, self.t[k])

    def _two_adjacent(self, u4, i, first_is_i):
        """u4 indexed [out_b, out_a, in_b, in_a] for qargs (a, b) (qiskit little-endian: a is the low bit);
        first_is_i: a = site i, b = site i + 1; else a = site i + 1, b = site i."""
        A, B = self.t[i], self.t[i + 1]
        th = np.einsum("lsm,mtr->lstr", A, B)                   # s = site i, t = site i + 1
        if first_is_i:                                          # a = s, b = t
            th = np.einsum("TSts,lstr->lSTr", u4, th)
        else:                                                   # a = t, b = s
            th = np.einsum("STst,lstr->lSTr", u4, th)
        l, _, _, r = th.shape
        U, S, Vh = np.linalg.svd(th.reshape(l * 2, 2 * r), full_matrices=False)
        keep = max(1, int(np.sum(S > CUT * S[0]))) if S[0] > 0 else 1
        self.t[i] = U[:, :keep].reshape(l, 2, keep)
        self.t[i + 1] = (S[:keep, None] * Vh[:keep]).reshape(keep, 2, r)

    def two(self, u, qa, qb):
        """u: the 4 x 4 matrix of a gate on qargs (qa, qb), qiskit order (qa the low bit)."""
        u4 = np.asarray(u).reshape(2, 2, 2, 2)
        swap = np.eye(4)[[0, 2, 1, 3]].reshape(2, 2, 2, 2)
        lo, hi = min(qa, qb), max(qa, qb)
        path = list(range(hi - 1, lo, -1))                      # bring site hi down next to lo
        for j in path:
            self._two_adjacent(swap, j, True)
        if qa == lo:
            self._two_adjacent(u4, lo, True)
        else:
            self._two_adjacent(u4, lo, False)
        for j in reversed(path):
            self._two_adjacent(swap, j, True)

    # ---- reading
    def _env(self, k=None, v=None):
        L = np.ones((1, 1), complex)
        for m, a in enumerate(self.t):
            if m == k:
                a = a[:, v:v + 1, :]
            L = np.einsum("ab,asc,bsd->cd", L, a, a.conj())
        return float(L[0, 0].real)

    def norm2(self):
        return self._env()

    def prob(self, k, v):
        return self._env(k, v) / self.norm2()

    def project(self, k, v, p):
        a = self.t[k].copy()
        a[:, 1 - v, :] = 0
        self.t[k] = a / np.sqrt(p * self.norm2())

    def reduced(self, k):
        L = np.ones((1, 1), complex)
        for m in range(k):
            a = self.t[m]
            L = np.einsum("ab,asc,bsd->cd", L, a, a.conj())
        R = np.ones((1, 1), complex)
        for m in range(self.n - 1, k, -1):
            a = self.t[m]
            R = np.einsum("asc,bsd,cd->ab", a, a.conj(), R)
        a = self.t[k]
        rho = np.einsum("ab,asc,btd,cd->st", L, a, a.conj(), R)
        return rho / np.trace(rho).real

    def dense(self):
        psi = np.ones((1, 1), complex)                          # (amplitude so far, right bond)
        for a in self.t:
            psi = np.einsum("pl,lsr->psr", psi, a).reshape(-1, a.shape[2])
        psi = psi.reshape([2] * self.n)                          # axes s0 .. s_{n-1}
        return psi.transpose(list(range(self.n - 1, -1, -1))).reshape(-1)   # index = sum s_i << i


def _matrix(op):
    from qiskit.quantum_info import Operator
    return Operator(op).data


def simulate(qc, stops, max_work=None, bound_error=ValueError):
    """As psf_os.footprint._simulate: (branches [(p, MPS, clbits)], dict(at, act, pos)); raises bound_error when the
    numbers held in all branches pass max_work."""
    from psf_os.footprint import _active
    act = _active(qc)
    pos = {q: i for i, q in enumerate(act)}
    n = max(len(act), 1)
    ncl = qc.num_clbits
    branches = [(1.0, MPS(n), [0] * ncl)]
    at = {}
    stops = set(stops)
    X = np.array([[0, 1], [1, 0]], complex)

    def collapse(brs, k, cb):
        new = []
        for p, st, bits in brs:
            probs = [st.prob(k, 0), st.prob(k, 1)]
            for v in (0, 1):
                if probs[v] < 1e-15:
                    continue
                s2 = st.copy()
                s2.project(k, v, probs[v])
                b2 = list(bits)
                if cb is not None:
                    b2[cb] = v
                elif v == 1:
                    s2.one(X, k)
                new.append((p * probs[v], s2, b2))
        return new

    def evolve(st, op, qs):
        st = st.copy()
        if len(qs) == 1:
            st.one(_matrix(op), qs[0])
        elif len(qs) == 2:
            st.two(_matrix(op), qs[0], qs[1])
        else:
            raise ValueError(f"{op.name} on {len(qs)} qubits: the MPS prototype takes one- and two-qubit gates only")
        return st

    def apply(brs, circ, qmap, ins_list):
        for bi in ins_list:
            name = bi.operation.name
            if name in ("barrier", "delay"):
                continue
            qs = [qmap[circ.find_bit(q).index] for q in bi.qubits]
            if name == "measure":
                raise ValueError("a measurement inside a conditional block is not supported here")
            brs = [(p, evolve(st, bi.operation, qs), b) for p, st, b in brs]
        return brs

    def check(brs):
        if max_work is not None:
            w = sum(st.size() for _, st, _ in brs)
            if w > max_work:
                raise bound_error(f"{len(brs)} branches holding {w} numbers on {n} qubits: above the bound {max_work}")

    top = {qc.find_bit(q).index: pos.get(qc.find_bit(q).index) for q in qc.qubits}
    for i, ins in enumerate(qc.data):
        check(branches)
        if i in stops:
            at[i] = list(branches)
        op = ins.operation
        name = op.name
        if name in ("barrier", "delay"):
            continue
        if name == "measure":
            branches = collapse(branches, pos[qc.find_bit(ins.qubits[0]).index], qc.find_bit(ins.clbits[0]).index)
            continue
        if name == "reset":
            branches = collapse(branches, pos[qc.find_bit(ins.qubits[0]).index], None)
            continue
        if name == "if_else":
            tgt, val = op.condition
            idx = ([qc.find_bit(x).index for x in tgt] if type(tgt).__name__ == "ClassicalRegister"
                   else [qc.find_bit(tgt).index])
            new = []
            for p, st, bits in branches:
                v = sum(bits[b] << t for t, b in enumerate(idx))
                blk = op.blocks[0] if v == int(val) else (op.blocks[1] if len(op.blocks) > 1 else None)
                if blk is not None:
                    qmap = {blk.find_bit(bq).index: top[qc.find_bit(q).index] for bq, q in zip(blk.qubits, ins.qubits)}
                    st = apply([(p, st, bits)], blk, qmap, blk.data)[0][1]
                new.append((p, st, bits))
            branches = new
            continue
        qs = [pos[qc.find_bit(q).index] for q in ins.qubits]
        branches = [(p, evolve(st, op, qs), bits) for p, st, bits in branches]
    check(branches)
    return branches, dict(at=at, act=act, pos=pos)


