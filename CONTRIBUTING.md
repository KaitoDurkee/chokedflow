# Contributing to chokedflow

Thank you for your interest. Bug reports, reference data, and pull requests
are welcome.

## Reporting problems

Open an issue using the bug-report template. The most useful reports include
a minimal example (fluid, backend, inputs), the returned status and values,
your versions, and, for a result that looks wrong, the value you expected and
its source.

## Development setup

With pip:

```bash
git clone https://github.com/KaitoDurkee/chokedflow.git
cd chokedflow
python -m pip install -e ".[test,coolprop,dev]"
pre-commit install
```

Or with conda, which also installs Spyder:

```bash
conda env create -f environment-dev.yml
conda activate chokedflow-dev
pre-commit install
```

Run the conda command from the repository root, because the environment
installs the package in editable mode from the current directory.

`pre-commit install` runs ruff (lint and format) and basic file checks on
every commit.

## Workflow

1. Create a branch from `main`: `feature/...`, `fix/...`, `docs/...`,
   `test/...`, `chore/...`, or `release/...`.
2. Write or update tests first where practical; confirm they fail for the
   right reason.
3. Implement until the tests pass: `python -m pytest -rs`.
4. Check style and types: `ruff check .`, `ruff format --check .`, and
   `mypy`.
5. Add an entry under "Unreleased" in `CHANGELOG.md`.
6. Open a pull request using the template. CI must pass before merging.

## Code conventions

- **Numerical kernel** (`backends/`, `groups.py`, `states.py`, `solvers/`,
  `_numerics.py`): plain floats and fixed records, integer status codes, no
  exceptions in normal operation, and no global state. Failed results are
  NaN-filled using the sentinels in `backends/protocol.py` and `groups.py`.
- **Facade** (`api.py`, `fluid.py`, I/O): Pythonic conveniences; may raise
  for configuration errors.
- Crash guards belong at function entry; physical validity checks belong in
  `validation.py`, each behind its own `Checks` flag.
- SI units throughout: molar in the kernel, mass densities at the
  interface (see the basis rule below); units appear in docstrings and
  comments.
- Strings use single quotes; docstrings use triple double quotes in Google
  style. Docstrings state the formulas they implement and do not rely on
  external documents.
- **Argument order** in the kernel: the backend (or fluid constants), then
  the state variables in the order p, T, rho, h (or h_R = h/R), s (or
  sigma = s/R), including only those that apply, then the mole fractions
  `z`, then any other inputs (values to compare against, scales, starting
  points, options). Return values that are state variables, or changes in
  them, follow the same order. Function names follow it too, as in
  `state_from_pT` and `state_from_hs`. For example,
  `check_state(backend, p, T, z, where, p_label, T_label)` and
  `solve_sonic(backend, h_ref_R, sigma_ref, z, T_s, x0, opts, *, k)`.
- New status codes and mode values are appended for now; all enums are
  reordered once before 1.0.0, and are never renumbered after it.
- In the kernel (groups, states, solvers, validation, backends), every
  density is molar, in mol/m^3, and is written `rho`. At the interface
  (`Result`, and the `guess` density), an unqualified density is mass, in
  kg/m^3, and molar values carry the suffix `_molar`.

## Tests

- Prefer exact or closed-form references: e.g., the ideal-gas backend
  and the toy backends in `tests/toy_backends.py`.
- Check analytic derivatives against central finite differences.
- Check iteration counts where quadratic convergence is expected.
- For real fluids, compare against independent CoolProp-only references
  (`_brute_force_cstar` and `_brute_force_static` in
  `tests/test_coolprop.py`) that share no code or method with chokedflow.
- `benchmarks/bench_static.py` times the static-input solve against the
  brute-force reference and checks that they agree; it is not part of the
  test suite.

## Releasing

Releases are cut by the maintainer. Versions come from git tags through
setuptools-scm, and GitHub releases are immutable once published, so a
mistake is fixed with a new patch version rather than an edit.

1. Create a branch `release/vX.Y.Z` from an up-to-date `main`.
2. In `CHANGELOG.md`, rename `## [Unreleased]` to
   `## [X.Y.Z] - YYYY-MM-DD`, add a new empty `## [Unreleased]` above it,
   and update the comparison links at the end of the file:

   ```markdown
   [Unreleased]: https://github.com/KaitoDurkee/chokedflow/compare/vX.Y.Z...HEAD
   [X.Y.Z]: https://github.com/KaitoDurkee/chokedflow/compare/vA.B.C...vX.Y.Z
   ```

   where `vA.B.C` is the previous release.
3. Open a pull request titled `Release vX.Y.Z` and merge it once CI passes.
4. On GitHub, choose **Releases → Draft a new release**. Create the tag
   `vX.Y.Z` on publish, targeting `main`, and title the release `vX.Y.Z`.
5. Write the release notes as one to three sentences on what the release
   means for users, leading with anything that requires action (a
   breaking change or deprecation), followed by the version's
   `CHANGELOG.md` section, copied unchanged and without its heading.
6. Save as a draft, check the rendered preview, then publish.
7. Confirm the version locally: `git pull --tags`, reinstall with
   `python -m pip install -e .`, and check `pip show chokedflow`.
