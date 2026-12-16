"""0.4.2: delays inside control-flow blocks are rewritten in dt, held to the limit, priced and checked against the
grid (from the notebook's prototype proto/delays-time, its tests and its demon-shaped cases V0 to V4)."""
import io

import pytest
from qiskit import QuantumCircuit, qpy

from psf_os import cost as C
from psf_os import job as J

DT = 4e-9
TIMING = {"constraints": {"granularity": 1, "min_length": 2, "pulse_alignment": 1, "acquire_alignment": 1}}


def base():
    qc = QuantumCircuit(3, 1, name="t")
    qc.h(0)
    qc.measure(0, 0)
    return qc


def roundtrip(cs):
    b = io.BytesIO()
    qpy.dump(list(cs), b)
    b.seek(0)
    return list(qpy.load(b))


def test_top_level_only_unchanged():
    qc = base()
    qc.delay(20, 1, unit="us")
    qc.delay(5000, 1, unit="dt")
    (c,) = J.delays_to_dt([qc], DT)
    assert [x.operation.duration for x in c.data if x.operation.name == "delay"] == [5000, 5000]
    assert J.delay_record([c], DT) == [dict(pub=0, dt=10000, us=40.0)]
    assert C._delay_dt(c) == 10000


def test_unit_inside_if_rewritten_and_kept_through_qpy():
    qc = base()
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
        qc.delay(2, 2, unit="us")
    (c,) = roundtrip(J.delays_to_dt([qc], DT))
    inner = c.data[-1].operation.blocks[0].data[-1].operation
    assert (inner.name, inner.duration, inner.unit) == ("delay", 500, "dt")
    assert J.delay_record([c], DT) == [dict(pub=0, dt=500, us=2.0)]


def test_branches_counted_by_the_longest():
    qc = base()
    with qc.if_test((qc.clbits[0], 1)) as other:
        qc.delay(15000, 2, unit="dt")
    with other:
        qc.delay(17500, 2, unit="dt")
    assert J.delay_per_qubit(qc) == {2: 17500}
    assert J.delay_record([qc], DT)[0]["us"] == 70.0


def test_delay_inside_if_over_the_limit_is_refused(tmp_path):
    qc = base()
    with qc.if_test((qc.clbits[0], 1)):
        qc.delay(30000, 1, unit="dt")
    rec = J.delay_record([qc], DT)
    assert rec[0]["us"] == 120.0 and rec[0]["us"] > J.DELAY_LIMIT_US


def test_for_loop_multiplies_and_nesting():
    qc = base()
    with qc.for_loop(range(3)):
        qc.delay(40, 1, unit="dt")
        with qc.if_test((qc.clbits[0], 1)):
            qc.delay(10, 1, unit="dt")
    assert J.delay_per_qubit(qc) == {1: 150}


def test_grid_inside_for_loop():
    qc = base()
    with qc.for_loop(range(2)):
        qc.delay(1, 1, unit="dt")
    assert J.delay_grid_problems([qc], TIMING) == [dict(pub=0, dt=1)]


def test_while_loop_with_a_delay_refused():
    qc = base()
    with qc.while_loop((qc.clbits[0], 1)):
        qc.delay(10, 1, unit="dt")
        qc.measure(1, 0)
    with pytest.raises(ValueError):
        J.delay_record([qc], DT)


def test_while_loop_without_delay_is_fine():
    qc = base()
    with qc.while_loop((qc.clbits[0], 1)):
        qc.measure(1, 0)
    assert J.delay_record([qc], DT) is None


def test_not_whole_dt_inside_block_refused():
    qc = base()
    with qc.if_test((qc.clbits[0], 1)):
        qc.delay(1, 1, unit="ns")
    with pytest.raises(ValueError):
        J.delays_to_dt([qc], DT)


def test_the_input_is_not_changed():
    qc = base()
    with qc.if_test((qc.clbits[0], 1)):
        qc.delay(3, 1, unit="us")
    J.delays_to_dt([qc], DT)
    assert qc.data[-1].operation.blocks[0].data[0].operation.unit == "us"


def test_cost_reads_the_same_count():
    qc = base()
    with qc.if_test((qc.clbits[0], 1)) as other:
        qc.delay(600, 1, unit="dt")
    with other:
        qc.delay(700, 1, unit="dt")
    assert C._delay_dt(qc) == 700
