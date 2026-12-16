"""0.4.2: the limit is the charge formula plus the device's margin (the owner's decisions of 2026-12-14 and 2026-12-16;
the notebook's proto/delays-time, margin_device.py and margins.json)."""
import json

from psf_os import cost as C
from psf_os import job as J


def test_default_margins_are_the_owners():
    assert J.load_margins() == {"ibm_fez": 2, "ibm_kingston": 4, "ibm_marrakesh": 11}
    assert J.margin_for("ibm_fez") == 2 and J.margin_for("ibm_marrakesh") == 11
    assert J.margin_for("ibm_unknown") == J.NO_RECORD_MARGIN == 11


def test_limit_is_formula_plus_margin():
    lim = J.limit_seconds(18, 4000, 0.0, "ibm_fez")
    assert abs(lim["seconds_formula"] - round(C.seconds_formula(18, 4000), 2)) < 1e-9
    assert lim["margin"] == 2 and abs(lim["tested"] - round(C.seconds_formula(18, 4000) + 2, 2)) < 1e-9


def test_margins_from_the_notebooks_file(tmp_path):
    p = tmp_path / "margins.json"
    p.write_text(json.dumps({"rule": "...", "margins": {"ibm_fez": 3, "no record": 9}}))
    assert J.margin_for("ibm_fez", str(p)) == 3
    assert J.margin_for("ibm_torino", str(p)) == 9


def test_the_older_model_is_kept_beside():
    assert abs(J.qpu_seconds(18, 4000) - (18 * 0.036 + 18 * 4000 * 0.00027 + 3.0)) < 1e-12
