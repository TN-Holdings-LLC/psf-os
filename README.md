# psf-os

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![DOI](https://zenodo.org/badge/1442836966.svg)](https://doi.org/10.5281/zenodo.24211404)

A self-checking layer between a user's circuit and an IBM heavy-hex device, without the calibration map.

psf-os is not affiliated with or endorsed by the Python Software Foundation.

**In three lines.**
- Circuits of up to 153 qubits (the kicked Ising model of IBM's 2023 utility experiment, up to 1,360 CZ) came back
  within 0.05 of the exact answer to t = 8 at theta 0.8 and 1.0 on ibm_fez and ibm_marrakesh, with no error
  mitigation, no correction and no calibration map; every answer was sealed before the run.
- Every job carries its own checks (a floor and a mirror; on rings, a sentinel), so each answer says whether it can be
  read and how much of the signal the device kept.
- Where it misses, the same table says so: theta 0.4 misses by 0.06 to 0.07 from t = 4, and deep circuits often come back as
  "does not read".

| device (2026-11-04, 22 circuits, 33 to 153 qubits) | READS | AGREES (\|M - exact\| <= 0.05) | BEATS (the better trivial guess) |
|---|---|---|---|
| ibm_marrakesh | 22 / 22 | 19 / 22 | 19 / 22 |
| ibm_fez | 22 / 22 | 18 / 22 | 20 / 22 |

- **Benchmark number:** the 2D problems at theta 0.8 and 1.0 agree with the exact answer to t = 8 on both devices
  (151-153 qubits; worst difference on fez 0.023).
- **Device user's number:** theta 0.4 misses by -0.06 to -0.07 from t = 4 on both devices (t = 2 agrees); in the 33-qubit chain the one site that
  carries the signal falls behind with depth (0.30 against 0.41 at t = 16); one day on two devices, the spread from day
  to day not measured yet. Details: [First device results](https://github.com/TN-Holdings-LLC/psf-os#first-device-results-practice-problems-through-the-user-entrance-2026-11-04).

**Quick start** (Python 3.11 or later; no IBM account; on Windows activate with `venv\Scripts\activate`). psf-os 0.4
depends on [psf-verify](https://github.com/TN-Holdings-LLC/psf-verify) 0.1, which is not on PyPI yet; install both from
their repositories:
```
python -m venv venv && . venv/bin/activate
git clone --branch v0.1.1 https://github.com/TN-Holdings-LLC/psf-verify && git clone --branch v0.4.2 https://github.com/TN-Holdings-LLC/psf-os
pip install ./psf-verify "./psf-os[sim]"
python psf-os/POC/quickstart.py OUT        # OUT: a new folder for the output
```
31 s on an 8-CPU and 62 s on a 2-CPU Linux machine (measured 2026-12-01 with 0.3.3; with 0.4.0, 36 s on 4 vCPUs on
2026-12-02; a slower PC can take several times longer): it
plants two faulty couplers in a simulated FakeFez, finds them, places rings around them and writes `OUT/summary.json`.
Simulation only, not a device result. To re-score the device records yourself: [Reproduce](https://github.com/TN-Holdings-LLC/psf-os#reproduce).

**Proof of concept:** to evaluate psf-os on your own computation (a five-minute fake-device run, the device numbers,
the request form), see [`POC/`](https://github.com/TN-Holdings-LLC/psf-os/tree/main/POC).

It places a circuit by formula (a ring by the rule, a 2D circuit by translation of its own pattern), with no search:
a 2D pattern lands edge for edge on the device's couplers, so no SWAP is added (a pattern that does not fit is refused,
not routed), and `rzz(+-pi/2)` is written as exactly one CZ; a folded ring uses fixed CZ+SWAP blocks, and the cubic
lattice prototype fixed swap schedules (at several times what a search-based router needs). It adds checks made
of the user's own circuit to the same job (a floor, a mirror, a ring sentinel), keeps a list of what it found dead,
and returns an answer card. It does not read a calibration quality number: it uses the coupling graph and the
elements marked as failed.

**Status.** 0.4.2 (2026-12-25); the release history is under [Releases](https://github.com/TN-Holdings-LLC/psf-os#releases). Every device result below was
declared (hash and time locked in git) before its data existed; the records live in
[psf-os-lab-notebook](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook).

## The checks live in psf-verify (0.4)

From 0.4 the checks made of the user's own circuit, and their read-back, are a package of their own,
[psf-verify](https://github.com/TN-Holdings-LLC/psf-verify), which psf-os depends on and which works on circuits
compiled by anyone. psf-os keeps the placement, the entrances, the device records, the exchange with IBM, the record
procedure, the ring sentinel and the scans. Its check modules keep their names (`psf_os.twin`, `psf_os.gatehash`,
`psf_os.compiled`, `user2d.floor_of`, `mirror2d.mirror`, `mirror2d.flags`, `user2d.card`, `entrance.verdict`) and call
psf-verify inside, with the same computation: the notebook's `reproduce.py` gives every committed result again with
psf-os 0.4 and psf-verify 0.1. The in-circuit rulers of the Ohm nights (string mirrors, readout pairs) are in
psf-verify; adding them to a user's job through psf-os's entrance comes in a later version.

## The cost before sending, and edge layers (0.4.1)

`psf-os cost --job JOB_DIR` reads a built job before it is sent: per circuit and in all, the CZ count, the edges, the
length in dt, the most CZ on one qubit and the seconds by the formula (with and without the delays the device charges).
Given a per-CZ retention r from your own records (`--r-low`, `--r-high`; there is no default), it puts two retentions
side by side: the whole circuit's L = r^(2 N_cz) and one qubit's r^(its CZ). Which one to read is yours: a job that reads
the whole register follows the first, a job that reads each qubit or edge on its own the second, and for many CZ in
parallel they are far apart (the notebook's edge scan of 2026-12-07: 0.00..0.06 against 0.90..0.97). It is a reading,
not a rule: it holds no threshold and does not decide whether a job is sent.

The same table carries the edge-layer check (`psf_os.layers`): a circuit read as layers of CZ on the device's edges,
each after a slice of one-qubit operations, checked against the device record (no qubit twice in a layer, working
couplers, avoided edges given with `--avoid`, no failed qubit). Circuits that branch on a mid-circuit measurement are a
separate road: outside the form, passed with those words, never failed for it. Their CZ are counted as if every
branch ran, an upper bound, and the output says so ("upper bound (every branch counted)").

## What it does differently, and what it does not do

Next to Qiskit and IBM Runtime, which aim to give any circuit the best value they can (layouts scored with the day's
error rates, results corrected by mitigation), psf-os aims to say how far a value can be trusted, for the circuit
shapes it knows:

- **No calibration map.** Placement reads the coupling graph and the elements marked as failed, never an error rate:
  the same circuit lands on the same qubits whatever the day's calibration says, so results compare across days and a
  run can be declared before the calibration is fetched.
- **Checks in the same job, reported, never used to correct.** A floor (the circuit's own CZs with nothing to
  compute), a mirror (the compiled circuit and its inverse), a ring sentinel, and the Clifford twin (the same pulses
  with an exact answer at any size) run beside the user's circuit; the answer card says whether the result reads and
  how much of the signal the device kept.
- **A defect list of its own.** Elements found dead by its scans, including defects the calibration does not show,
  are registered and avoided from then on.
- **Refusal with a reason.** A circuit that touches a failed element is not sent; a circuit whose shape the entrance
  does not recognise is refused with the reason.
- **Records anyone can re-score.** Declarations with sealed answers, raw counts and `reproduce.py`, and the readable
  depth as the yardstick.

What it does not do: general circuits (only chains, rings, 2D patterns of a lattice and 4 x M x N cubic lattices, on
IBM heavy-hex devices); error mitigation (so deep circuits often come back as "does not read"); anything a wide user
base has tested yet (0.1, used by its authors).

## First device results: practice problems through the user entrance (2026-11-04)

Twenty-two circuits with known answers, written by a user in plain Qiskit (`rz`, `rzz`, `rx`, `h`, `cx`) from the
problems' definitions, were handed to `psf-os run2d` as one batch. psf-os placed each one, added its floor and mirror,
and returned an answer card per circuit. No error mitigation, no correction, no calibration map. The answers were
computed and sealed before the runs.

- P4: the kicked Ising chain of IBM's dual-unitary experiment (arXiv 2411.00765), 33 qubits, two kick strengths,
  t = 2-16.
- P5: the kicked Ising model in the form of IBM's 2023 utility experiment, on the device's own lattice (151 qubits on
  ibm_marrakesh, 153 on ibm_fez), theta = 0.4, 0.8, 1.0, t = 2-8 (up to 1,360 CZ).

The table and the two numbers are at the top of this README. Conditions behind them:
- One day, two devices 25 minutes apart, both in a good state (floor 0.96). The spread from day to day is not
  measured yet.
- Why theta 0.4 misses: its answers are near 1, and a loss of a few percent is enough to lose to "every qubit reads 1".
- The batch ran end to end with no hand step; on fez the entrance moved P4 off a failed coupler by itself.
- Records: psf-os-lab-notebook [`practice-2026-11-04`](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/tree/main/results/practice-2026-11-04) and
  [`practice-fez-2026-11-04`](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/tree/main/results/practice-fez-2026-11-04). The same evening, a correction by the floor and the mirror
  ([fez](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/tree/main/results/corr-2026-11-04), [marrakesh](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/tree/main/results/corr-marrakesh-2026-11-04)) worked on one device and not fully on the
  other; it is on hold.

## The daily record (from 2026-11-05)

Every night, on the devices with a short queue, psf-os solves a fixed problem and a new one from a pool whose answers
were sealed (hashes committed) before release; raw values, no correction, failures recorded. Rules:
[`prereg/daily/standing_rules.md`](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/blob/main/prereg/daily/standing_rules.md); the record:
[`results/daily/RECORD.md`](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/blob/main/results/daily/RECORD.md). Each line gives the declared verdict and, beside
it, the retained share of the signal (M / M_exact) and the normalised error: the declared criterion is an absolute
difference, so a large answer can DIFFER while keeping as much signal as a small one that AGREES.

## Papers

TN Holdings' preprints on Zenodo, from the compiler work psf-os grew out of (1 to 4) to the device layer itself (5 to
12); the records behind 5 to 12 are in [psf-os-lab-notebook](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook).
Papers 1 to 6 are also listed, with their earlier versions, in
[psf-zero's README](https://github.com/TN-Holdings-LLC/psf-zero#papers).

| paper | date | title | DOI |
|---|---|---|---|
| 12 | 2026-12-02 | Rulers Inside the Circuit: What Raw Quantum Dynamics Carries, and What It Leaves, on IBM Heron | [10.5281/zenodo.24746946](https://doi.org/10.5281/zenodo.24746946) |
| 11 | 2026-11-24 | Where a Qubit Waits: Rules for Real-Time Control from Declared Device Tests on IBM Heron | [10.5281/zenodo.24496368](https://doi.org/10.5281/zenodo.24496368) |
| 10 | 2026-11-19 | Decisions No Correction of the Uncontrolled Circuit Can Reach: Real-Time Control on IBM Heron, Declared Before the Data | [10.5281/zenodo.24367001](https://doi.org/10.5281/zenodo.24367001) |
| 9 | 2026-11-16 | What Makes Raw Quantum Dynamics Readable? The Share of Signal Kept, Across 179 Results on IBM Heron | [10.5281/zenodo.24278888](https://doi.org/10.5281/zenodo.24278888) |
| 8 | 2026-11-11 | Readable Quantum Dynamics Without Error Mitigation: Dual-Unitary Chains up to 91 Qubits and 3D Lattice Tests on IBM Heron Devices | [10.5281/zenodo.24136512](https://doi.org/10.5281/zenodo.24136512) |
| 7 | 2026-11-08 | Exact Answers, No Map, No Mitigation: User-Written Circuits through a Placement-Only OS on IBM Heron r2 Devices | [10.5281/zenodo.24046673](https://doi.org/10.5281/zenodo.24046673) |
| 6 | 2026-11-02 | What Sets the Readable Depth of a Placed Ring, and How Far a Self-Checking Layer Pushes It: Scan, Register, Avoid and Repair on Three Heavy-Hex Devices Without the Calibration Map | [10.5281/zenodo.23883938](https://doi.org/10.5281/zenodo.23883938) |
| 5 (v1.1) | 2026-10-31 | Readable Depth Without the Calibration Map: Formula Placement on Heavy-Hex Devices, and a Defect the Calibration Does Not Show | [10.5281/zenodo.23827536](https://doi.org/10.5281/zenodo.23827536) |
| 4 (v1.3) | 2026-10-31 | Folding a Ring onto Heavy-Hex: Formula-Built Schedules with Provable Gate Counts, and What Their Signal Shows on Twins and Devices | [10.5281/zenodo.23826764](https://doi.org/10.5281/zenodo.23826764) |
| 3 (v1.3) | 2026-10-31 | When a Quantum Compiler Looks Like a Better Learner: Confounds in Quantum Machine Learning Comparisons | [10.5281/zenodo.23826596](https://doi.org/10.5281/zenodo.23826596) |
| 2 (v2) | 2026-09-26 | PSF-Zero: An Analytic Two-Qubit Gate Synthesizer Combined with a Verified, Ordering-Aware Layout Search | [10.5281/zenodo.22978090](https://doi.org/10.5281/zenodo.22978090) |
| 1 (v2) | 2026-09-26 | Ordering Sensitivity in Subgraph-Isomorphism Layout Search | [10.5281/zenodo.22977930](https://doi.org/10.5281/zenodo.22977930) |

**Cite as:** TN Holdings (2026). psf-os (version 0.3.3). Zenodo. [doi:10.5281/zenodo.24496267](https://doi.org/10.5281/zenodo.24496267)
(every version: [doi:10.5281/zenodo.24211404](https://doi.org/10.5281/zenodo.24211404)); metadata in [`CITATION.cff`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CITATION.cff).

## Reproduce

Three levels, from the cheapest. Each needs psf-os and a checkout of [psf-os-lab-notebook](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook), where the records live.

```
git clone --branch v0.1.1 https://github.com/TN-Holdings-LLC/psf-verify && git clone --branch v0.4.2 https://github.com/TN-Holdings-LLC/psf-os
pip install ./psf-verify "./psf-os[sim]"
git clone https://github.com/TN-Holdings-LLC/psf-os-lab-notebook && cd psf-os-lab-notebook
```

1. **Re-score from the committed counts (no IBM account, under a minute).** `python reproduce.py` runs every scorer
   unchanged on a copy of each result's committed raw counts and compares with its committed `scores.json`. On
   2026-11-05, in a fresh environment with qiskit 2.6.1, all 9 results came out the same.
2. **Recompute the exact answers.** The circuits are in each result folder (`circuits/*.qpy` and `.qasm`); the
   answers were computed by the scripts named in each folder's README (CPU for shallow depths, `gpu/*_answers.py` on a
   GPU for the deep light cones) and are checked there by two independent methods.
3. **Run the same circuits on a device.** `psf-os fetch` the device, `psf-os run2d` with the result's circuit files,
   `psf-os submit`, `psf-os collect`, then the result's scorer. A rebuild with another qiskit version gives the same
   gates (checked gate by gate, 2026-11-05) but a different QPY file hash.

Versions behind each result: [`results/ENVIRONMENT.md`](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook/blob/main/results/ENVIRONMENT.md).

## Layers for 2D circuits

| module | does |
|---|---|
| `psf_os.lattice2d` | places any edge set on Heron r2 labels by translation only: the first copy, in a fixed order, with no failed or suspect element; no search |
| `psf_os.user2d` | L6 for 2D: the user's circuit (QPY or OpenQASM) in, one job with its controls out, an answer card back; `rzz(+-pi/2)` is written exactly as one CZ (`compile.rzz_exact`) |
| `psf_os.mirror2d` | the user's circuit, a barrier, its inverse; accepted only with exactly twice the CZ count; flags qubits where the signal is lost |
| floor | the user's compiled circuit with every non-diagonal one-qubit gate removed: the same CZs, ideal ⟨Z⟩ = 1 |
| `psf_os.ibm` | `fetch` (coupling graph and failed elements only), `submit` (the job's own device only, dynamical decoupling and twirling off; nothing is sent if a circuit touches a failed element), `collect` |
| `psf_os.ledger`, `psf_os.repair2d`, `psf_os.crosstalk2d` | drafts (not declared): reliability ledger, the rule-based self-repair chain, crosstalk test pieces |
| `psf_os.grid3d` (prototype) | `psf-os run3d`: kicked Ising on an L x M x N cubic lattice placed by fixed rules (lattice rows on heavy-hex rows, bonds through the bridge qubits, an odd-even sort of rows), floor and mirror in the same job, read with `result2d`; correct without noise; costs several times what a search-based router needs (see psf-os-lab-notebook `notes/os3d_2026-11-06`) |
| `psf_os.dual`, `psf_os.kim`, `psf_os.ising2d` | the practice problems P4, P5, P6 as modules, with their exact answers |

## Real-time control (0.2.0)

| module | does |
|---|---|
| `psf_os.feedforward` | circuits with mid-circuit measurements and conditional operations decided while the circuit runs: placed on a rule-C chain with an off arm (no conditionals) and a floor arm in the same job; repeat-until-success chains; conditions on one bit or on a whole register (a table look-up, at most 32 bits); bundles and packed fixed arms; the broadcasts of a job recorded in its manifest |
| `psf_os.loop` | a night of rounds: each round's scores choose the next round's prescription (R1 overshoot, R2 frames, the rungs +M then +F, R3 stop-loss), a ledger used only on the same device with the same calibration time, the device path end to end (fetch, submit, collect, zip), `resume` without a second submission, `verify` from the records |

The experiment a loop runs is given from outside (circuits, scores, the first rule); the lab notebook's `gpu/os_loop.py`
is the one used for the RUS chain. Changes in [`CHANGELOG.md`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md).

## The circuit as sent, checked (0.3.3)

- **Parking checked after compiling.** Every build follows each compiled arm noiselessly, branch by branch, through
  every wait. A qubit parked because it was in |1> on every branch must have P(|1>) 0 during the wait; one parked
  because it was more likely in |1>, below 0.5. Otherwise the build is refused.
- **Recorded in the job's manifest** (`manifest["compiled"]`): per wait and waiting qubit, P(|1>) and whether it is entangled;
  the depth without and with psf-os's fences; per circuit a summary (CZ, depth, gate-sequence hash) that `verify`
  compares across versions in one line.
- **Lengths of time.** The device record may hold the durations of x, sx, cz, measure and reset and the timing
  constraints (lengths of time only, never an error number). A delay off the device's time grid is refused; each
  conditional's wait is estimated as a lower bound (the decision latency is in no record).
- **The loop pairs on the device by default.** Deciding across jobs needs `cross_job=True`.
- On the six recorded nights of 2026-11-21 and 22, 0.3.2 and 0.3.3 built the same files byte for byte, the manifests
  aside (the new `compiled` key, the time, the environment). With timing constraints in the device record, a delay off
  the grid is refused; a build whose parking the compiler did not keep is refused.

## Time units and the charge for delays (0.3.2)

- **dt in the device record.** The device record holds the backend's clock step `dt` (a unit of time, not a quality
  number). A delay written in µs or ns is rewritten in dt before it is saved, because QPY keeps only dt.
- **Delays recorded, with a limit.** Every job with delays records them in dt and µs. A circuit whose delay is longer
  than `DELAY_LIMIT_US` (100 µs) is refused before anything is written, unless the build says
  `allow_long_delay=True`.
- **Delays priced.** The time model adds shots × the sum of the circuits' delays, since the device charges for that
  time.
- Jobs without delays, and records without a dt, build and are priced as before.

## The likely value is parked too (0.3.1)

From 0.3.1, a build also parks every waiting qubit whose noiseless probability of |1> is above 0.5 (entangled ones
included).

- **How:** an X pair around the wait, kept by a partial fence on the parked qubits and the wait's own qubits, at those
  waits only.
- **Checks:** the same as park's, noiseless distribution and compiled CZ.
- **Evidence:** on the RUS chains, +0.097 (NF) and +0.025 (P0) against 0.3.0's default in one job (ibm_kingston,
  results/likely-park-night-2026-11-22).

```python
FF.build(dev, items, out)                        # parks the always-|1> and the likely-|1> waiting qubits
FF.build(dev, items, out, park_likely=False)     # as 0.3.0, byte for byte
with FF.park_default(True, likely=False):        # 0.3.0's defaults for a block
    ...
```

A recorded build without the "park_likely" key is rebuilt without it. A tool declared on an earlier psf-os (a version
before 0.3.1, or a commit) is refused for an item this would change, unless it says `park_likely`.

## Waiting qubits are parked in |0> (0.3.0)

From 0.3.0, a build parks every qubit that waits in |1> in every branch during a mid-circuit read or a run of
conditionals.

- **How:** X before the wait's fence, X after it. Qubits in |0>, carriers and branch-dependent qubits are left as
  they are.
- **Checks at build:** the noiseless distribution and the compiled CZ count are the same as unparked; otherwise
  the build is refused.
- **Evidence:** the weekend's test C (results/weekend-shared-night-2026-11-21; IPE n = 4, one night, one device):
  waiting in |0> kept +0.0387 (2 SE 0.0045) more than the superposition, while waiting in |1> kept no more.

```python
from psf_os import feedforward as FF
FF.build(dev, items, out)                      # parks (the default)
FF.build(dev, items, out, park=False)          # as before 0.3.0, byte for byte (e.g. a test of the unparked form)
with FF.park_default(False):                   # every build in the block unparked unless it says park=True
    ...
FF.build(dev, items, out, declared="a164fc5")  # refused: the declared psf-os did not park; say park=False or True
```

- **Rebuilding a record:** a recorded build without the "park" key is rebuilt unparked. `loop.verify` and a
  resumed night follow run.json's "park".
- **A comparison with the unparked form:** the tool says `park=False`.
- **A declared tool:** it names its psf-os with `declared=` or `PSF_OS_DECLARED`. When that version's default
  differs, a build that does not say `park` is refused.
- **Records:** every manifest records the version and the setting (`psf_os_build`). The records say where and what
  was parked.
- The same holds for `build_bundle` and `build_pack_fixed`.

## Added 2026-11-07 to 2026-11-13 (in 0.1.0)

| module | does |
|---|---|
| `psf_os.entrance`, `psf_os.entrance3d` | one entrance for a logical circuit (`psf-os entrance`): the family recognised from the circuit alone by fixed rules (chains, 2D patterns, 4 x M x N cubic lattices), placed, controls added, one job out |
| `psf_os.twin` | the Clifford twin of a compiled circuit: every RZ rounded to a multiple of pi/2, the same pulses on Heron (RZ is virtual), exact values by stabilizer simulation at any size; `kept_share` gives the share of the signal a device keeps (`--twin`) |
| `psf_os.sentinel` fallback | when the rule's ring sentinel cannot be placed (many failed qubits), the user's own qubits carry it (`--sentinel-fallback same_qubits`); the record says so |
| `psf_os.quirk`, `psf_os.quirk_chain` | the user's own quirk ledger orders placement candidates; a special condition of the placement policy, only when declared (`--special quirk_ledger --ledger L --before ISO`), never reading days after `--before` |
| `psf_os.chain`, `psf_os.strip` | chains that go round holes (rule C); honeycomb strips of Heron r2 |
| `psf_os.observables`, `psf_os.exact_tn` | Pauli-string observables beyond per-qubit Z; exact values by a light-cone tensor network (optional `tn` extra) |
| `psf_os.card`, `psf_os.report2d`, `psf_os.gatehash` | problem cards, the extended answer card, a circuit hash that does not depend on QPY |

## Layers for rings

| layer | module | does |
|---|---|---|
| L0 device | `psf_os.device` | coupling graph and failed elements of a device or a fake device; no quality number is read or stored |
| L1 scan | `psf_os.scan` | the rule's mirror echo per ring site (D = 24); dead runs (< 0.12, 3 sites or more) and weak runs (< max(0.12, half the ring median)) |
| L2 registry | `psf_os.registry` | the defect list: black paths LISTED after 2 jobs, expired after 7 days; gray paths for one day only; repair entries |
| L3 allocate | `psf_os.allocate` | the rule's placement with listed paths masked; reports what it skipped |
| L4 repair | `psf_os.repair` | local frame flip, mirror-type circuits only |
| L5 sentinel | `psf_os.sentinel` | M6 prototype: the rule's echo on the user's ring in the same job (4 circuits, no references); CLEAN / WEAK / DEAD by the registry's rules; findings enter the next registry file as gray entries of the day |
| L6 job | `psf_os.job` | a logical circuit in; the assembled job and a report out |

## Releases

0.4.2 (2026-12-25): delays inside control-flow blocks counted (rewritten in dt, held to the 100 µs limit, priced and
checked against the time grid; a branching block counts its longest branch); the job's length limit tested on the
charge formula plus a margin per device taken from the recorded charges; `psf-os readout` (the small readout job, its
shares and reason e added to an avoid list); the wait-parking decision on matrix product states above 14 active qubits;
count keys, per-circuit avoid lists and the least CZ by the KAK decomposition in `psf-os cost`; the first release on
PyPI. See [`CHANGELOG.md`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md).

0.4.1 (2026-12-09): two readings of a built job before it is sent, `psf-os cost` (CZ, edges, length, seconds, and two
retentions side by side when the user gives a per-CZ retention; a reading, not a rule) and the edge-layer check;
nothing that builds, sends or scores a job changes; see [The cost before sending, and edge layers](https://github.com/TN-Holdings-LLC/psf-os#the-cost-before-sending-and-edge-layers-041)
and [`CHANGELOG.md`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md).

0.4.0 (2026-12-02): the checks moved to psf-verify 0.1, on which psf-os now depends; psf-os's check modules keep their
names and call it (the same computation; every committed result reproduced with psf-os 0.4 and psf-verify 0.1);
see [The checks live in psf-verify](https://github.com/TN-Holdings-LLC/psf-os#the-checks-live-in-psf-verify-04) and [`CHANGELOG.md`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md).

0.3.3 (2026-11-24): the parking checked in the compiled circuit, the
waits and the fences' cost recorded, lengths of time in the device record, delays on the device's time grid, and the
loop paired by default on the device; see the sections above. A candidate is named `X.Y.ZrcN` and becomes `X.Y.Z` only when
released. 0.3.3 includes 0.3.2 (2026-11-23; tagged, not released on its own): dt in the device record, delays in dt and µs with a limit, and the delays
priced in the time model. Before it: 0.3.1 (2026-11-22): the likely value of a
waiting qubit parked in |0> by default (behind a partial fence), on top of 0.3.0's parking, paired loop and
replay; changes in [`CHANGELOG.md`](https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md). Before it: 0.3.0 (2026-11-21; parking, the paired loop,
replay) and 0.2.0 (2026-11-19; real-time control, the build rules and the compounding loop). Archived on Zenodo:
every release
[10.5281/zenodo.24211404](https://doi.org/10.5281/zenodo.24211404) (resolves to the latest), 0.1.1
[10.5281/zenodo.24211405](https://doi.org/10.5281/zenodo.24211405). The experiments behind it, and
their records, live in [psf-os-lab-notebook](https://github.com/TN-Holdings-LLC/psf-os-lab-notebook) (named TOQB until
2026-11-12; the old links redirect); every device result in this README was declared (hash and time locked in git) before its
data existed.

## Rules

The rules are taken unchanged from psf-os-lab-notebook (then TOQB) at 8d44f05: the thresholds, the run length, the 4-qubit centre path,
LISTED after 2 jobs, the 7-day expiry, and the 2-qubit overlap that makes two sightings the same defect. Changing
any of them is the owner's decision.

## Tests

`TOQB_DIR=<psf-os-lab-notebook checkout> python -m pytest -q` (the variable keeps the notebook's old name; 0.3.3:
415 passed, 1 skipped, with the notebook checked out and the optional pieces installed; 386 passed and 30 skipped
without the notebook). Checked with qiskit 2.5.2, qiskit-aer 0.17.2 and qiskit-ibm-runtime 0.49.0 (home) and qiskit
2.6.1, qiskit-aer 0.18.2 and qiskit-ibm-runtime 0.51.0 (workplace; 0.51 warns that `SamplerV2` is deprecated, which
the next version is to replace). No upper bound is pinned. On a 2-core machine the
whole suite takes about 23 minutes, 10 of them one test; `-m "not slow"` leaves out the 23 tests marked `slow` (20 s
or more each), and `PSF_OS_HEAVY=1` adds the one heavy tensor-network test, skipped by default.

| test | what it checks |
|---|---|
| T1 | the registry made from the notebook's device records equals the notebook's `list_after.json`, byte for byte |
| T2 | on FakeKingston, FakeMarrakesh and FakeFez, n = 20, 40, 72, with and without a mask: the same physical ring and two-qubit count as the notebook's `kising_echo build --arm fold:rule` |
| T3 | on FakeFez in simulation (Aer stabilizer, the echo at its Clifford point h = pi/4, a ZZ Pauli error of 0.15 after every CZ on three planted couplers known only to the test): two scans list the two planted couplers that lie on standard rings, the mask hits exactly those couplers, and the usable sites grow (n = 40: 24 -> 40, n = 72: 56 -> 72) |
| T4 | the sh6 identity (OS plan M3, second form) and the echo, entered through the L6 interface on three fake devices, return every bit without noise |
| T5 | the frame flip leaves the ideal circuit unchanged (operator equality); the repair rules |
| T6 | the chain runs through a Target wrapper that lets an error value be compared only with the failed mark and raises on any other quality read; the device record and the compiler's Target hold no quality number |
| checks (0.3.3rc1) | the candidate's name and PEP 440 order; `timing_of` reads durations and timing constraints only (a wrapper raises on any other read); a delay off the time grid refused; a parked build checked in its compiled circuit, and a parking the compiler did not keep refused; bundles and pack_fixed checked per sub-item; the circuits the same with and without timing; verify's summary line; the loop paired on the device by default |
| bridge | the notebook's `s2rc_device submit --local` runs a psf-os job folder, and psf-os scores what it writes |
| S1-S6 | sentinels: the user's circuits byte-identical with or without them; CLEAN without noise; a coupler planted after placement is flagged DEAD with a run around it; the finding is gray for that day only and adds nothing to LISTED; the time-model cap stops an over-long job; no map is read |
| Q1-Q4 | practice problems: each exact answer agrees by two independent methods; full score without noise; with planted two-qubit depolarizing errors the cluster parity and P1's read stabilizers are better on the avoiding ring; no map is read |
| user2d | P6 as a user circuit lands like P6; a gate off the lattice is refused; the floor keeps the CZs and returns to 0; run2d and the card on a local run; a batch of two circuits in one job with a card per circuit; one bad circuit refuses the batch; `rzz(+-pi/2)` is one CZ with the same unitary |
| ported | 31 of the notebook's tests (defect_list, safe_loop, qca, kising_echo, echo_tomo) on the ported code |

## Commands

A 2D circuit (or several, as one job):

```
psf-os fetch --backend ibm_fez --out DEV                                  # the saved IBM account; graph and failed marks only
psf-os run2d --device DEV --circuit a.qpy b.qasm --out RUN                # place, add floor + mirror + sentinel, assemble
psf-os submit --job RUN/job
psf-os collect --job RUN/job --wait-min 30
psf-os result2d --job RUN/job --runs RUN/runs --answers answers.json      # answer cards; answers optional
```

A ring:

```
psf-os fetch --backend fake:FakeFez --out DEV
psf-os plan --device DEV --job job.json --registry REG.json --out RUN     # no scan today -> a scan job first
psf-os submit --job RUN/scan/job --local                                  # --local: fake devices only
psf-os scan-ingest --device DEV --job RUN/scan/job --runs RUN/scan/runs --registry REG.json --out REG2.json --label s1
psf-os plan --device DEV --job job.json --registry REG2.json --out RUN2   # avoid, place, assemble
psf-os status --registry REG2.json
psf-os result --job RUN2/job/job --runs RUN2/job/runs
```

`job.json`: `{"kind": "sh6", "n": 40, "D": 12, "shots": 1000}`. Kinds: echo, sh6, qca, and the practice problems
`clifford_stab` (`k`, `seed`, optional `offset`, `max_weight`: P1, the random Clifford circuit read through a set of its output stabilizers with disjoint supports, every answer +1 or -1; `clifford_random`, read site by site, is kept for the records but cannot see a defect), `cluster_parity`, `kising_forward` (`L`, n <= 22), whose exact answers are recorded
in the job's record at build time and scored by `psf-os result`.

A built job's cost and edge-layer check (0.4.1), with your own per-CZ retention if you have one:

```
psf-os cost --job RUN/job [--r-low 0.993 --r-high 0.998] [--avoid avoid_edges.json] [--json cost.json]
```

The exit code is 1 only when a circuit fails the edge-layer check; the retentions never change it.

## Not yet

Real-time decoding beyond a table look-up (IBM runs no arithmetic in a circuit), a declared self-repair test, the spread from day to day, the Rust core (M8), a resident service; observables on the
answer card (`psf_os.observables` is not yet used by the entrance); the twin and the special condition for 3D
circuits. A job is never moved
to another device ("stay"); a result from another device than the one the job was placed for is refused.

Code ported from psf-os-lab-notebook (formerly TOQB; same rights holder) says so at the top of each file.

## Collaboration on other architectures

The checks of psf-os (floors, mirrors, in-circuit rulers, sealed answers, declared tests and re-scoring, in
psf-verify from 0.4) do not depend on the device's layout; the placement (formulas for IBM heavy-hex) and the gate
translation do. We welcome work that pairs the checks with placement for other architectures (square lattices,
trapped ions) and with other gate sets. It needs a backend that runs circuits as sent (no compiler pass that cancels a
mirror) and returns raw counts per circuit.

Contributions are released under AGPL-3.0 and credited in the changelog; contributors sign the contributor licence
agreement in `CONTRIBUTING.md`, which also lets TN Holdings LLC offer psf-os under other terms. The agreement is a
draft and not yet in force: until it is, please open an issue to discuss a contribution before writing code; no pull
request is merged before then. Papers are discussed case by case. Contact: love.os.architect@proton.me

## Contact

- Proofs of concept are handled in psf-verify, with its forms: [ask for a POC](https://github.com/TN-Holdings-LLC/psf-verify/issues/new?template=poc_request.yml) or
  [send a POC result](https://github.com/TN-Holdings-LLC/psf-verify/issues/new?template=poc_result.yml) (public issues; a result is recounted automatically and answered in a comment).
- Questions and comments on psf-os: an issue at https://github.com/TN-Holdings-LLC/psf-os/issues. Issues are public.
- Confidential matters (confidential circuits or results, a company's name, a non-disclosure agreement, a commercial
  licence, a contract): love.os.architect@proton.me.

## Licence

AGPL-3.0-only (`LICENSE`). Contributions: see `CONTRIBUTING.md` (a draft, not in force).
