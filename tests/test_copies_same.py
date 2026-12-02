"""psf-verify 0.1 carries copies of a few psf-os functions (psf_verify._sim, from psf_os.footprint and
psf_os.feedforward). Until the two are made one, this test checks that each copy is the same as its source: the
function trees compared without docstrings and without psf-os's local import of walk (the one edit the copy
records), and the constants by value (home's instruction i of 2026-12-02). Skipped
when psf-verify is not installed."""
import ast
import inspect

import pytest

_sim = pytest.importorskip("psf_verify._sim")

from psf_os import feedforward as FF
from psf_os import footprint as FP

FUNCTIONS = [(FP, "_active"), (FP, "_reduced"), (FP, "_simulate"), (FF, "walk"), (FF, "cz_count")]
CONSTANTS = [(FP, "MAX_QUBITS"), (FP, "MAX_WORK"), (FP, "EPS")]


def _tree(module, name):
    """The function's tree, without its docstring and its local `from psf_os.feedforward import walk`, as text."""
    for node in ast.parse(inspect.getsource(module)).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            body = [b for b in body if not (isinstance(b, ast.ImportFrom) and b.module == "psf_os.feedforward"
                                            and [a.name for a in b.names] == ["walk"])]
            node.body = body
            return ast.dump(node, include_attributes=False)
    raise AssertionError(f"{module.__name__} has no function {name}")


@pytest.mark.parametrize("module,name", FUNCTIONS, ids=[n for _, n in FUNCTIONS])
def test_function_copy_is_the_same(module, name):
    assert _tree(_sim, name) == _tree(module, name), f"psf_verify._sim.{name} differs from {module.__name__}.{name}"


@pytest.mark.parametrize("module,name", CONSTANTS, ids=[n for _, n in CONSTANTS])
def test_constant_copy_is_the_same(module, name):
    assert getattr(_sim, name) == getattr(module, name)


def test_the_list_covers_every_function_of_the_copy():
    """A function added to psf_verify._sim must be added to this test too."""
    names = {n.name for n in ast.parse(inspect.getsource(_sim)).body if isinstance(n, ast.FunctionDef)}
    assert names == {name for _, name in FUNCTIONS}
