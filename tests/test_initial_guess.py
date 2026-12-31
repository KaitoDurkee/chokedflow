"""Tests for the polytropic starting estimates in solvers.sonic.

Contract tested here:

- stagnation_initial_guess(T0, rho0, d0) treats the expansion as
  polytropic with the isentropic exponents at the stagnation state,

      kappa = (d ln p / d ln rho)_s = W0 / Z0
      theta = (d ln T / d ln rho)_s = B0 / C0,

  and returns (ln T*, ln rho*) with ln r = ln(2 / (kappa + 1)) /
  (kappa - 1), ln rho* = ln rho0 + ln r, and ln T* = ln T0 + theta ln r.
  If kappa is not finite and greater than 1, it returns (ln T0, ln rho0).
- static_initial_guess(T1, rho1, d1, q) uses the exponents at station 1:
  Ma1 solves the polytropic area-Mach relation with kappa1 for q (0 if
  q = 0 or the solve fails), and ln r = [ln(2 / (kappa1 + 1)) +
  ln(1 + (kappa1 - 1) / 2 Ma1^2)] / (kappa1 - 1). With q = 0 it equals
  stagnation_initial_guess at station 1. If kappa1 is not finite and
  greater than 1, it returns (ln T1, ln rho1).
- For an ideal gas both estimates are exact (tested in test_sonic.py and
  test_sonic_approach.py).
- The exponents W/Z and B/C are the isentropic derivatives: checked
  against finite differences along CoolProp isentropes.
- On real-gas states where the former ideal-gas estimates were slow or
  failed, the solve converges within a few Newton steps in both modes.
"""

import math

import pytest

from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.groups import derived
from chokedflow.inputs import Meter, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.solvers import stagnation, static
from chokedflow.solvers.sonic import (
    stagnation_initial_guess,
    static_initial_guess,
)
from chokedflow.status import Status

PURE = (1.0,)
OPTS = SolverOptions()
T0 = 300.0
RHO0 = 2000.0
REL = 1e-14


def _ideal_derived(gamma=1.4):
    be = IdealGasBackend('toy', M=0.028, gamma=gamma)
    status, Lr, L0 = be.eval_groups(T0, RHO0, PURE)
    assert status == Status.OK
    return derived(Lr, L0, T0, RHO0)


def _with_exponents(kappa, theta, Z=0.8, C=3.0):
    """Derived quantities with chosen kappa = W / Z and theta = B / C."""
    return _ideal_derived()._replace(Z=Z, W=kappa * Z, C=C, B=theta * C)


def _expected(lnT, lnrho, kappa, theta, Ma=0.0):
    lnr = (
        math.log(2.0 / (kappa + 1.0))
        + math.log(1.0 + 0.5 * (kappa - 1.0) * Ma * Ma)
    ) / (kappa - 1.0)
    return (lnT + theta * lnr, lnrho + lnr)


# ---------------------------------------------------------------------------
# stagnation_initial_guess
# ---------------------------------------------------------------------------

EXPONENTS = [
    (1.4, 0.4),  # ideal-gas pair
    (1.3, 0.25),  # real gas: theta != kappa - 1
    (2.5, 0.9),  # dense gas
    (1.05, 0.6),  # near 1
    (1.8, -0.1),  # B < 0: temperature rises on expansion
]


@pytest.mark.parametrize('kappa, theta', EXPONENTS)
def test_stagnation_formula(kappa, theta):
    d0 = _with_exponents(kappa, theta)
    lnT, lnrho = stagnation_initial_guess(T0, RHO0, d0)
    eT, erho = _expected(math.log(T0), math.log(RHO0), kappa, theta)
    assert lnT == pytest.approx(eT, rel=REL)
    assert lnrho == pytest.approx(erho, rel=REL)


def test_stagnation_uses_W_over_Z_not_W():
    """Same W, different Z: the estimate must change with kappa = W / Z."""
    a = stagnation_initial_guess(T0, RHO0, _with_exponents(1.5, 0.5, Z=1.0))
    b = stagnation_initial_guess(
        T0, RHO0, _with_exponents(1.5 / 0.75, 0.5, Z=0.75)
    )  # W = 1.5 in both
    assert a != b


def test_stagnation_uses_B_over_C_for_temperature():
    """theta changes T* only; rho* depends on kappa alone."""
    a = stagnation_initial_guess(T0, RHO0, _with_exponents(1.5, 0.3))
    b = stagnation_initial_guess(T0, RHO0, _with_exponents(1.5, 0.7))
    assert a[1] == b[1]
    assert a[0] != b[0]


@pytest.mark.parametrize(
    'W, Z',
    [
        (1.0, 1.0),  # kappa = 1 exactly
        (0.8, 1.0),  # kappa < 1
        (0.5, 0.9),  # kappa < 1
        (math.nan, 1.0),  # kappa NaN
        (math.inf, 1.0),  # kappa infinite
    ],
)
def test_stagnation_fallback(W, Z):
    d0 = _ideal_derived()._replace(W=W, Z=Z)
    assert stagnation_initial_guess(T0, RHO0, d0) == (
        math.log(T0),
        math.log(RHO0),
    )


def test_stagnation_kappa_just_above_one_is_finite():
    """ln r = ln(2 / (kappa + 1)) / (kappa - 1) tends to -1/2."""
    d0 = _with_exponents(1.0 + 1e-9, 0.4)
    lnT, lnrho = stagnation_initial_guess(T0, RHO0, d0)
    assert lnrho - math.log(RHO0) == pytest.approx(-0.5, abs=1e-8)
    assert lnT - math.log(T0) == pytest.approx(-0.2, abs=1e-8)


# ---------------------------------------------------------------------------
# static_initial_guess
# ---------------------------------------------------------------------------


def _area_mach_mach(q, kappa):
    """Subsonic Ma with A* / A1 = q for a polytrope, by bisection.

    Written independently of the library: A / A* as a function of Ma.
    """

    def area_ratio(Ma):
        return (1.0 / Ma) * (
            2.0 / (kappa + 1.0) * (1.0 + 0.5 * (kappa - 1.0) * Ma * Ma)
        ) ** (0.5 * (kappa + 1.0) / (kappa - 1.0))

    lo, hi = 1e-12, 1.0  # area_ratio decreases from +inf to 1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if area_ratio(mid) > 1.0 / q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize('kappa, theta', EXPONENTS)
@pytest.mark.parametrize('q', [0.1, 0.36, 0.7])
def test_static_formula(kappa, theta, q):
    d1 = _with_exponents(kappa, theta)
    lnT, lnrho = static_initial_guess(T0, RHO0, d1, q)
    Ma = _area_mach_mach(q, kappa)
    eT, erho = _expected(math.log(T0), math.log(RHO0), kappa, theta, Ma)
    assert lnT == pytest.approx(eT, rel=1e-10)
    assert lnrho == pytest.approx(erho, rel=1e-10)


@pytest.mark.parametrize('kappa, theta', EXPONENTS)
def test_static_q_zero_equals_stagnation_estimate(kappa, theta):
    d1 = _with_exponents(kappa, theta)
    assert static_initial_guess(T0, RHO0, d1, 0.0) == stagnation_initial_guess(
        T0, RHO0, d1
    )


def test_static_uses_W_over_Z():
    a = static_initial_guess(T0, RHO0, _with_exponents(1.5, 0.5, Z=1.0), 0.4)
    b = static_initial_guess(
        T0, RHO0, _with_exponents(1.5 / 0.75, 0.5, Z=0.75), 0.4
    )
    assert a != b


def test_static_approach_velocity_moves_throat_up():
    """A larger q (faster approach) gives a throat closer to station 1."""
    d1 = _with_exponents(1.3, 0.25)
    lnT_a, lnrho_a = static_initial_guess(T0, RHO0, d1, 0.1)
    lnT_b, lnrho_b = static_initial_guess(T0, RHO0, d1, 0.6)
    assert lnrho_b > lnrho_a
    assert lnT_b > lnT_a


@pytest.mark.parametrize(
    'W, Z', [(1.0, 1.0), (0.8, 1.0), (math.nan, 1.0), (math.inf, 1.0)]
)
def test_static_fallback(W, Z):
    d1 = _ideal_derived()._replace(W=W, Z=Z)
    assert static_initial_guess(T0, RHO0, d1, 0.36) == (
        math.log(T0),
        math.log(RHO0),
    )


# ---------------------------------------------------------------------------
# The exponents are the isentropic derivatives (CoolProp isentropes)
# ---------------------------------------------------------------------------

ISENTROPE_STATES = [
    ('nitrogen', 'Nitrogen', 200.0, 6000.0),
    ('methane', 'Methane', 250.0, 8000.0),
    ('carbon_dioxide', 'CarbonDioxide', 320.0, 7000.0),
    ('argon', 'Argon', 160.0, 12000.0),
]


@pytest.mark.parametrize('fid, cp_name, T, rho', ISENTROPE_STATES)
def test_exponents_match_isentrope(fid, cp_name, T, rho):
    pytest.importorskip('CoolProp')
    import CoolProp.CoolProp as CP

    from chokedflow.backends.coolprop import CoolPropBackend

    be = CoolPropBackend(fid)
    status, Lr, L0 = be.eval_groups(T, rho, PURE)
    assert status == Status.OK
    d = derived(Lr, L0, T, rho)

    state = CP.AbstractState('HEOS', cp_name)
    state.update(CP.DmolarT_INPUTS, rho, T)
    s = state.smolar()
    h = 1e-5
    lnp, lnT = [], []
    for sign in (1.0, -1.0):
        state.update(CP.DmolarSmolar_INPUTS, rho * math.exp(sign * h), s)
        lnp.append(math.log(state.p()))
        lnT.append(math.log(state.T()))
    kappa_fd = (lnp[0] - lnp[1]) / (2.0 * h)
    theta_fd = (lnT[0] - lnT[1]) / (2.0 * h)
    assert d.W / d.Z == pytest.approx(kappa_fd, rel=1e-6)
    assert d.B / d.C == pytest.approx(theta_fd, rel=1e-6)


# ---------------------------------------------------------------------------
# Real-gas convergence (states from the starting-guess sweep)
#
# Step limits are a little above the polytropic estimate's counts. For
# comparison, the former ideal-gas estimates took 20 (air, stagnation),
# 13 (argon, both modes), and 50 without converging (carbon dioxide,
# static).
# ---------------------------------------------------------------------------

REAL_GAS = [
    ('air', 20.0e6, 150.0, 6, 6),
    ('argon', 20.0e6, 200.0, 14, 8),
    ('carbon_dioxide', 6.0e6, 320.0, 4, 4),
    ('helium', 30.0e6, 50.0, 5, 5),
    ('hydrogen', 70.0e6, 300.0, 5, 5),
    ('methane', 10.0e6, 250.0, 5, 5),
    ('methane', 25.0e6, 300.0, 6, 6),
    ('nitrous_oxide', 6.0e6, 320.0, 5, 5),
]
METER = Meter(d=0.006, D=0.01, Cd=0.98)


def _coolprop(fid):
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    return CoolPropBackend(fid)


@pytest.mark.parametrize('fid, p, T, n_stag, n_static', REAL_GAS)
def test_real_gas_stagnation_steps(fid, p, T, n_stag, n_static):
    res = stagnation.run(_coolprop(fid), StagnationInput(p, T), PURE, OPTS)
    assert res.status == Status.OK
    assert res.iterations <= n_stag


@pytest.mark.parametrize('fid, p, T, n_stag, n_static', REAL_GAS)
def test_real_gas_static_steps(fid, p, T, n_stag, n_static):
    res = static.run(
        _coolprop(fid), StaticInput(p, T), PURE, OPTS, meter=METER
    )
    assert res.status == Status.OK
    assert res.iterations <= n_static
