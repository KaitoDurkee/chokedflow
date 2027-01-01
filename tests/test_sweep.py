"""Regression tests over a fixed sweep of supply states (CoolProp).

The sweep (tests/sweep_grid.py) runs 16,000 supply states, 1,600 per
CoolProp fluid over its whole equation-of-state range, in both input
modes. Contract tested here:

- Snapshot: every state's status matches the committed snapshot, its C*
  matches to 1e-9, and it takes no more Newton steps than recorded. Fewer
  steps pass; any other change fails until the snapshot is regenerated on
  purpose (python tests/sweep_grid.py) and the diff reviewed.
- The snapshot covers exactly the current grid.
- Every OK result is physical: finite, positive state properties; the
  throat below the stagnation state in pressure and density; for static
  inputs, station 1 between them, with 0 < Ma1 < 1.
- Status counts per mode stay within recorded ceilings (a readable summary
  of what the snapshot pins down): OK at least as many, and no more
  NOT_CONVERGED, BACKEND_ERROR, unstable roots, or slow solves (10 or more
  Newton steps), and no status outside the expected set.
- C* is the first maximum of the mass flux along the isentrope, checked
  with CoolProp alone on 50 fixed states (5 per fluid, 29 of them between
  T_c and 1.2 T_c at or above p_c / 2), in both modes. This is what rejects
  a converged, stable, but wrong sonic root.

References: the snapshot (this library's own earlier output), and an
independent CoolProp-only scan of the mass flux along the isentrope.
"""

import collections
import math

import pytest

pytest.importorskip('CoolProp')
import CoolProp.CoolProp as CP  # noqa: E402

from chokedflow.backends.coolprop import CoolPropBackend  # noqa: E402
from chokedflow.backends.fluid_names import FLUID_IDS  # noqa: E402
from chokedflow.inputs import StagnationInput, StaticInput  # noqa: E402
from chokedflow.solvers import stagnation, static  # noqa: E402
from chokedflow.status import Status  # noqa: E402
from sweep_grid import (  # noqa: E402
    METER,
    OPTS,
    PURE,
    grid_states,
    read_snapshot,
    run_both,
)

MODES = ('stagnation', 'static')
REL_SNAPSHOT = 1e-9  # C* is written with 12 significant digits
REL_FLUX = 1e-7  # C* vs the flux scan: worst seen 2.2e-8
SLOW = 10  # Newton steps counted as a slow solve
SHOWN = 10  # mismatches listed in a failure message

# Per mode: fewest OK results, and most of each unwanted outcome
FLOORS_OK = {'stagnation': 12034, 'static': 12074}
CEILINGS = {
    'stagnation': {
        'NOT_CONVERGED': 28,
        'BACKEND_ERROR': 9,
        'unstable': 111,
        'slow': 11,
    },
    'static': {
        'NOT_CONVERGED': 24,
        'BACKEND_ERROR': 9,
        'unstable': 110,
        'slow': 8,
    },
}
EXPECTED_STATUSES = {
    Status.OK,
    Status.OUT_OF_RANGE,
    Status.COMPRESSED_LIQUID,
    Status.TWO_PHASE,
    Status.MECHANICALLY_UNSTABLE,
    Status.THERMALLY_UNSTABLE,
    Status.NEGATIVE_PRESSURE,
    Status.NOT_CONVERGED,
    Status.BACKEND_ERROR,
}

# CoolProp names, written out here so the flux scan shares no code with
# chokedflow
COOLPROP_NAMES = {
    'air': 'Air',
    'argon': 'Argon',
    'carbon_dioxide': 'CarbonDioxide',
    'helium': 'Helium',
    'hydrogen': 'Hydrogen',
    'methane': 'Methane',
    'nitrogen': 'Nitrogen',
    'nitrous_oxide': 'NitrousOxide',
    'oxygen': 'Oxygen',
    'water': 'Water',
}

# (fluid_id, p, T) in Pa and K: OK in both modes. Per fluid, up to three
# states between T_c and 1.2 T_c at or above p_c / 2, then others; drawn
# from the grid with a fixed seed and rounded to 4 significant digits.
FLUX_STATES = [
    ('air', 2.615e6, 150.2),
    ('air', 2.615e6, 137.5),
    ('air', 3.675e6, 150.2),
    ('air', 3.389e5, 611.6),
    ('air', 7.262e6, 611.6),
    ('argon', 2.824e6, 164.5),
    ('argon', 3.589e6, 178.0),
    ('argon', 2.824e6, 178.0),
    ('argon', 1.083e6, 264.7),
    ('argon', 6.981e8, 685.5),
    ('carbon_dioxide', 6.173e6, 328.6),
    ('carbon_dioxide', 7.417e6, 328.6),
    ('carbon_dioxide', 3.870e7, 347.4),
    ('carbon_dioxide', 1.183e6, 367.2),
    ('carbon_dioxide', 1.399e8, 893.5),
    ('helium', 1.239e5, 5.562),
    ('helium', 1.681e5, 5.562),
    ('helium', 1.629e7, 60.59),
    ('helium', 2.696e4, 36.32),
    ('helium', 1.047e6, 395.6),
    ('hydrogen', 9.387e5, 38.49),
    ('hydrogen', 6.866e5, 38.49),
    ('hydrogen', 1.283e6, 38.49),
    ('hydrogen', 2.399e6, 292.8),
    ('hydrogen', 3.673e5, 65.66),
    ('methane', 1.630e7, 221.5),
    ('methane', 2.967e6, 221.5),
    ('methane', 3.942e6, 211.0),
    ('methane', 1.682e6, 243.9),
    ('methane', 3.159e4, 268.6),
    ('nitrogen', 1.824e6, 143.5),
    ('nitrogen', 2.467e6, 143.5),
    ('nitrogen', 2.467e6, 131.6),
    ('nitrogen', 2.663e4, 959.7),
    ('nitrogen', 1.892e9, 312.2),
    ('nitrous_oxide', 8.069e6, 357.8),
    ('nitrous_oxide', 4.279e6, 339.4),
    ('nitrous_oxide', 1.783e7, 348.5),
    ('nitrous_oxide', 1.530e5, 260.5),
    ('nitrous_oxide', 1.530e5, 247.1),
    ('oxygen', 9.633e6, 183.5),
    ('oxygen', 1.277e7, 183.5),
    ('oxygen', 4.131e6, 183.5),
    ('oxygen', 1.053e5, 776.3),
    ('oxygen', 9.633e6, 1113.0),
    ('water', 1.059e8, 757.8),
    ('water', 7.499e7, 721.0),
    ('water', 1.059e8, 721.0),
    ('water', 5.957e8, 1074.0),
    ('water', 2.661e7, 1021.0),
]


@pytest.fixture(scope='module')
def snapshot():
    return read_snapshot()


@pytest.fixture(scope='module')
def sweep(snapshot):
    """Each snapshot row with its current (stagnation, static) results."""
    backends = {fid: CoolPropBackend(fid) for fid in FLUID_IDS}
    return [
        (row, run_both(backends[row.fluid_id], row.p, row.T))
        for row in snapshot
    ]


def _results(sweep, mode):
    """(row, result) pairs for one mode."""
    k = MODES.index(mode)
    return [(row, pair[k]) for row, pair in sweep]


def _same_cstar(value, expected):
    if math.isnan(expected):
        return math.isnan(value)
    return value == pytest.approx(expected, rel=REL_SNAPSHOT)


def _fail_listing(problems):
    shown = '\n'.join(problems[:SHOWN])
    more = len(problems) - SHOWN
    if more > 0:
        shown += f'\n... and {more} more'
    return f'{len(problems)} states differ:\n{shown}'


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def test_snapshot_covers_the_grid(snapshot):
    grid = list(grid_states())
    assert len(snapshot) == len(grid) == len(FLUID_IDS) * 1600
    for row, (fluid_id, p, T) in zip(snapshot, grid, strict=True):
        assert row.fluid_id == fluid_id
        assert row.p == pytest.approx(p, rel=1e-14)
        assert row.T == pytest.approx(T, rel=1e-14)


@pytest.mark.parametrize('fluid_id', FLUID_IDS)
@pytest.mark.parametrize('mode', MODES)
def test_matches_snapshot(sweep, mode, fluid_id):
    problems = []
    for row, res in _results(sweep, mode):
        if row.fluid_id != fluid_id:
            continue
        status = getattr(row, f'{mode}_status')
        iterations = getattr(row, f'{mode}_iterations')
        C_star = getattr(row, f'{mode}_C_star')
        where = f'p={row.p:.6g}, T={row.T:.6g}'
        if res.status.name != status:
            problems.append(f'{where}: status {res.status.name}, was {status}')
        elif not _same_cstar(res.C_star, C_star):
            problems.append(f'{where}: C* {res.C_star!r}, was {C_star!r}')
        elif res.iterations > iterations:
            problems.append(
                f'{where}: {res.iterations} steps, was {iterations}'
            )
    assert not problems, _fail_listing(problems)


# ---------------------------------------------------------------------------
# Physical invariants and status ceilings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mode', MODES)
def test_ok_results_are_physical(sweep, mode):
    problems = []
    for row, res in _results(sweep, mode):
        if res.status != Status.OK:
            continue
        where = f'{row.fluid_id} p={row.p:.6g}, T={row.T:.6g}'
        positive = (
            'p0',
            'T0',
            'rho0',
            'p_star',
            'T_star',
            'rho_star',
            'a_star',
            'G_star',
            'C_star',
        )
        for name in positive:
            if not (0.0 < getattr(res, name) < math.inf):
                problems.append(f'{where}: {name} = {getattr(res, name)!r}')
        if not (res.p_star < res.p0 and res.rho_star < res.rho0):
            problems.append(f'{where}: throat not below stagnation')
        if res.iterations > OPTS.max_iter:
            problems.append(f'{where}: {res.iterations} steps')
        if mode == 'static':
            if not (res.p_star < res.p1 < res.p0):
                problems.append(f'{where}: p1 not between p* and p0')
            if not (res.rho_star < res.rho1 < res.rho0):
                problems.append(f'{where}: rho1 not between rho* and rho0')
            if not (0.0 < res.Ma1 < 1.0):
                problems.append(f'{where}: Ma1 = {res.Ma1!r}')
    assert not problems, _fail_listing(problems)


@pytest.mark.parametrize('mode', MODES)
def test_status_counts_within_ceilings(sweep, mode):
    results = [res for _, res in _results(sweep, mode)]
    counts = collections.Counter(res.status for res in results)
    assert set(counts) <= EXPECTED_STATUSES
    assert counts[Status.OK] >= FLOORS_OK[mode]
    ceiling = CEILINGS[mode]
    assert counts[Status.NOT_CONVERGED] <= ceiling['NOT_CONVERGED']
    assert counts[Status.BACKEND_ERROR] <= ceiling['BACKEND_ERROR']
    unstable = (
        counts[Status.MECHANICALLY_UNSTABLE]
        + counts[Status.THERMALLY_UNSTABLE]
    )
    assert unstable <= ceiling['unstable']
    slow = sum(
        1 for res in results if res.status == Status.OK
        and res.iterations >= SLOW
    )  # fmt: skip
    assert slow <= ceiling['slow']


# ---------------------------------------------------------------------------
# C* against the first mass-flux maximum (CoolProp only)
# ---------------------------------------------------------------------------


def _first_max_cstar(fluid_id, p0, T0, n=400, span=1.0e3):
    """C* at the first maximum of rho u along the isentrope, CoolProp only.

    Works on a mass basis. From the stagnation state, steps down the
    isentrope in n log-spaced pressures to p0 / span; at each, energy
    gives u = sqrt(2 (h0 - h)). The first interior maximum of G = rho u is
    the choked throat; a golden-section search on its bracket refines it.
    Stops at the saturation dome or where CoolProp fails. Shares no code
    with chokedflow.

    Returns:
        C* = G* sqrt(R_s T0) / p0, or None if no maximum is found.
    """
    s = CP.AbstractState('HEOS', COOLPROP_NAMES[fluid_id])
    s.update(CP.PT_INPUTS, p0, T0)
    h0, s0 = s.hmass(), s.smass()
    R_s = s.gas_constant() / s.molar_mass()  # J/(kg K)

    def mass_flux(p):
        s.update(CP.PSmass_INPUTS, p, s0)
        if 0.0 <= s.Q() <= 1.0:
            return None  # inside the dome
        return s.rhomass() * math.sqrt(max(2.0 * (h0 - s.hmass()), 0.0))

    ps = [p0 * span ** (-(k + 1) / n) for k in range(n)]
    Gs = []
    for p in ps:
        try:
            G = mass_flux(p)
        except ValueError:
            return None
        if G is None:
            return None
        Gs.append(G)
        k = len(Gs) - 1
        if k >= 2 and Gs[k - 1] >= Gs[k - 2] and Gs[k - 1] > Gs[k]:
            break
    else:
        return None
    g = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = ps[k], ps[k - 2]  # the bracket, low to high pressure
    c, d = b - g * (b - a), a + g * (b - a)
    Gc, Gd = mass_flux(c), mass_flux(d)
    while b - a > 1e-10 * p0:
        if Gc > Gd:
            b, d, Gd = d, c, Gc
            c = b - g * (b - a)
            Gc = mass_flux(c)
        else:
            a, c, Gc = c, d, Gd
            d = a + g * (b - a)
            Gd = mass_flux(d)
    return max(Gc, Gd) * math.sqrt(R_s * T0) / p0


FLUX_IDS = [f'{f}-{p:.4g}-{T:.4g}' for f, p, T in FLUX_STATES]


@pytest.mark.parametrize('fluid_id, p, T', FLUX_STATES, ids=FLUX_IDS)
def test_stagnation_cstar_is_first_flux_maximum(fluid_id, p, T):
    res = stagnation.run(
        CoolPropBackend(fluid_id), StagnationInput(p, T), PURE, OPTS
    )
    assert res.status == Status.OK
    expected = _first_max_cstar(fluid_id, p, T)
    assert expected is not None
    assert res.C_star == pytest.approx(expected, rel=REL_FLUX)


@pytest.mark.parametrize('fluid_id, p, T', FLUX_STATES, ids=FLUX_IDS)
def test_static_cstar_is_first_flux_maximum(fluid_id, p, T):
    """C* for static inputs, on the derived stagnation state."""
    res = static.run(
        CoolPropBackend(fluid_id), StaticInput(p, T), PURE, OPTS, meter=METER
    )
    assert res.status == Status.OK
    expected = _first_max_cstar(fluid_id, res.p0, res.T0)
    assert expected is not None
    assert res.C_star == pytest.approx(expected, rel=REL_FLUX)


def test_flux_states_cover_every_fluid_and_the_near_critical_band():
    per_fluid = collections.Counter(f for f, _, _ in FLUX_STATES)
    assert per_fluid == {fid: 5 for fid in FLUID_IDS}
    near = 0
    for fluid_id, p, T in FLUX_STATES:
        c = CoolPropBackend(fluid_id).constants()
        if 1.0 <= T / c.T_c <= 1.2 and p >= 0.5 * c.p_c:
            near += 1
    assert near == 29
