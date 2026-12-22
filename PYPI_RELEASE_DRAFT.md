# Putting psf-os on PyPI (DRAFT, 2026-12-18; nothing has been uploaded)

The owner's decisions of 2026-12-18: psf-os goes to PyPI with the 0.4.2 release (after the demon night), after
psf-verify; the PyPI account is a personal one; publishing is by Trusted Publishing from GitHub Actions (no API token).
This file is not part of the sdist or the wheel.

## What this branch (pypi-0.4.2) adds

- `pyproject.toml`: `readme`, `license-files`, `authors` (TN Holdings), `keywords`, `classifiers`, `[project.urls]`
  (repository, lab notebook, changelog, Zenodo's all-versions DOI, the papers' table), in psf-verify 0.1.0's form.
- `MANIFEST.in`: the changelog, citation and contribution notes, `docs/*.md` and `examples/` in the sdist
  (setuptools adds `tests/test_*.py` by itself; `POC/` and `vs_check/` stay in the repository).
- `.github/workflows/tests.yml`: the tests on push and pull request (Python 3.11 to 3.13, no notebook, not the slow
  ones, `OPENBLAS_CORETYPE=Haswell`); psf-verify from PyPI as `psf-verify==0.1.1` (changed 2026-12-22 from the git tag
  `v0.1.1`, now that 0.1.1 is on PyPI).
- `.github/workflows/publish.yml`: on a `v*` tag, build (and `twine check --strict`), then PyPI (environment `pypi`),
  the publishing job with `id-token: write`, by `pypa/gh-action-pypi-publish@release/v1`. No TestPyPI step (the
  owner, 2026-12-19); the checks before the tag are the local build installed in a new environment.
  `actions/upload-artifact@v6` and `actions/download-artifact@v7` (raised 2026-12-22 from v5 and v6: the first majors
  whose release notes say they run on Node.js 24; GitHub retired Node 20 on its runners on 2026-09-23).
  `actions/checkout@v6`, `actions/setup-python@v6` and `pypa/gh-action-pypi-publish@release/v1` are unchanged; their
  Node runtime was not looked up on 2026-12-22 (the next run's log shows whether a Node 20 warning is left).

## The release, in order

1. psf-verify is on PyPI (its own `publish.yml`).
2. psf-verify goes out as **0.1.1** (the owner, 2026-12-18 04:22 CET); `tests.yml`'s install step names
   `psf-verify==0.1.1` from PyPI (2026-12-22).
3. `pypi-0.4.2` is merged with the 0.4.2 release commit (version, CHANGELOG date, CITATION, .zenodo.json) into main;
   the tag `v0.4.2` is pushed; the `pypi` environment's approval lets the workflow publish to PyPI.

## After it is on PyPI (not before): the README

The README's sentence stays as it is until then: "psf-os 0.4 depends on psf-verify 0.1, which is not on PyPI yet;
install both from their repositories:" with the two `git clone` lines. After publishing, the Quick start and the
Reproduce section can say:

```
python -m venv venv && . venv/bin/activate
pip install "psf-os[sim]"
```

(`POC/quickstart.py` is not in the package; the Quick start then needs the repository for it, or the sentence says
where to take it from.)

## The README's links are absolute (done on 2026-12-18, home's recommendation, the owner's decision of 04:22 CET)

So that the PyPI page's links work, the README's links into the repository point at GitHub's main branch, and its
in-page anchors at the GitHub page's sections. The README also says, after its first paragraph: "psf-os is not
affiliated with or endorsed by the Python Software Foundation." (the workplace VS's commit of 2026-12-18, picked onto
this branch).

- `POC/` -> https://github.com/TN-Holdings-LLC/psf-os/tree/main/POC
- `CITATION.cff` -> https://github.com/TN-Holdings-LLC/psf-os/blob/main/CITATION.cff
- `CHANGELOG.md` -> https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md
- `CHANGELOG.md` -> https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md
- `CHANGELOG.md` -> https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md
- `CHANGELOG.md` -> https://github.com/TN-Holdings-LLC/psf-os/blob/main/CHANGELOG.md
- `#first-device-results-practice-problems-through-the-user-entrance-2026-11-04` -> https://github.com/TN-Holdings-LLC/psf-os#first-device-results-practice-problems-through-the-user-entrance-2026-11-04
- `#reproduce` -> https://github.com/TN-Holdings-LLC/psf-os#reproduce
- `#releases` -> https://github.com/TN-Holdings-LLC/psf-os#releases
- `#the-cost-before-sending-and-edge-layers-041` -> https://github.com/TN-Holdings-LLC/psf-os#the-cost-before-sending-and-edge-layers-041
- `#the-checks-live-in-psf-verify-04` -> https://github.com/TN-Holdings-LLC/psf-os#the-checks-live-in-psf-verify-04


## Checked at the workplace on 2026-12-18 (no upload, no login)

`python -m build` and `twine check --strict` pass; the wheel holds `psf_os/` and the dist-info only; in a new venv the
psf-verify wheel and then the psf-os wheel install (with numpy, qiskit, qiskit-aer and qiskit-ibm-runtime from PyPI's
index), `psf-os --help` answers, and the tests and the lab notebook's `reproduce.py` run against the installed package
(the notebook's `notes/pypi_2026-12-18/`).
