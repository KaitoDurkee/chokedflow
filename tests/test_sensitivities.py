"""Tests for the stagnation sensitivities d ln C* / d ln p0, d ln C* / d ln T0.

These are the sensitivity coefficients used to propagate uncertainty in the
stagnation pressure and temperature into C*. Contract tested here:

- sensitivities(d0, d_star, T0, J, T_s) returns the two coefficients from
  the implicit function theorem, using the Jacobian at the converged sonic
  state. A singular Jacobian gives (NaN, NaN); nothing raises.
- run() fills Result.dlnCstar_dlnp0 and Result.dlnCstar_dlnT0 only when
  SolverOptions.sensitivities is set; otherwise, and on any solve failure,
  they stay NaN. A throat state flagged OUT_OF_RANGE keeps its values, so
  its sensitivities are computed too. Requesting sensitivities adds no
  message.

References:

- Ideal gas with constant heat capacities: C* depends only on gamma, so
  both coefficients are exactly zero.
- Constant-virial toy: C* depends on p0 and T0 only through B p0 / (R T0),
  so the two coefficients are exact negatives of each other.
- Central finite differences of C* from run(), in ln p0 and ln T0, for the
  virial toy and for CoolProp fluids. With a step of 1e-4 the truncation
  error is below 1e-7 for every case here.
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.inputs import Meter, StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.solvers.sonic import (
    jacobian,
    solve_sonic,
    stagnation_initial_guess,
)
from chokedflow.solvers.stagnation import run, sensitivities
from chokedflow.states import state_from_pT
from chokedflow.status import Checks, Status
from toy_backends import FailingBackend, LimitedBackend, VirialBackend

PURE = (1.0,)
OPTS = SolverOptions(checks=Checks.NONE)
OPTS_SENS = dataclasses.replace(OPTS, sensitivities=True)

H_FD = 1e-4  # central-difference step in ln p0 and ln T0
ABS_FD = 2e-7  # analytic vs finite difference
ABS_ZERO = 1e-12  # exact-zero cases
REL_IDENTITY = 1e-10  # exact identities


def _kernel_inputs(backend, p0, T0):
    """d0, d_star, T0, J, T_s at the converged sonic state, by hand."""
    R = backend.constants().R
    status, rho0, d0, _ = state_from_pT(backend, R, p0, T0, PURE, OPTS)
    assert status == Status.OK
    status, x, d_star, _, _ = solve_sonic(
        backend,
        T0 * d0.H,
        d0.S,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    assert status == Status.OK
    J = jacobian(d_star, math.exp(x[0]), T0)
    return d0, d_star, T0, J, T0


def _fd(backend, p0, T0):
    """Central differences of ln C* from run()."""

    def ln_cstar(p, T):
        res = run(backend, StagnationInput(p, T), PURE, OPTS)
        assert res.status == Status.OK
        return math.log(res.C_star)

    up, dn = math.exp(H_FD), math.exp(-H_FD)
    d_p = (ln_cstar(p0 * up, T0) - ln_cstar(p0 * dn, T0)) / (2.0 * H_FD)
    d_T = (ln_cstar(p0, T0 * up) - ln_cstar(p0, T0 * dn)) / (2.0 * H_FD)
    return d_p, d_T


# ---------------------------------------------------------------------------
# sensitivities(): kernel function
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gamma', [1.3, 1.4, 5.0 / 3.0])
@pytest.mark.parametrize('p0, T0', [(1.0e5, 300.0), (2.0e7, 800.0)])
def test_ideal_gas_is_exactly_zero(gamma, p0, T0):
    be = IdealGasBackend('nitrogen', M=0.028, gamma=gamma)
    d_p, d_T = sensitivities(*_kernel_inputs(be, p0, T0))
    assert abs(d_p) < ABS_ZERO
    assert abs(d_T) < ABS_ZERO


@pytest.mark.parametrize('B, p0', [(5.0e-5, 20.0e6), (-1.0e-4, 3.0e6)])
def test_virial_coefficients_are_opposite(B, p0):
    d_p, d_T = sensitivities(*_kernel_inputs(VirialBackend(B), p0, 300.0))
    assert d_p != 0.0
    assert d_T == pytest.approx(-d_p, rel=REL_IDENTITY)


def test_virial_sign_follows_B():
    """Repulsive B > 0 lowers C* as p0 rises; attractive B < 0 raises it."""
    d_rep, _ = sensitivities(*_kernel_inputs(VirialBackend(5e-5), 2e7, 300.0))
    d_att, _ = sensitivities(*_kernel_inputs(VirialBackend(-1e-4), 3e6, 300.0))
    assert d_rep < 0.0 < d_att


def test_returns_plain_floats():
    out = sensitivities(*_kernel_inputs(VirialBackend(5e-5), 2e7, 300.0))
    assert len(out) == 2
    assert all(type(v) is float for v in out)


def test_singular_jacobian_gives_nan():
    d0, d_star, T0, _, T_s = _kernel_inputs(VirialBackend(5e-5), 2e7, 300.0)
    d_p, d_T = sensitivities(d0, d_star, T0, (0.0, 0.0, 0.0, 0.0), T_s)
    assert math.isnan(d_p)
    assert math.isnan(d_T)


# ---------------------------------------------------------------------------
# Analytic vs finite differences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('B, p0', [(5.0e-5, 20.0e6), (-1.0e-4, 3.0e6)])
def test_virial_matches_finite_differences(B, p0):
    be = VirialBackend(B)
    res = run(be, StagnationInput(p0, 300.0), PURE, OPTS_SENS)
    d_p, d_T = _fd(be, p0, 300.0)
    assert res.dlnCstar_dlnp0 == pytest.approx(d_p, abs=ABS_FD)
    assert res.dlnCstar_dlnT0 == pytest.approx(d_T, abs=ABS_FD)


COOLPROP_CASES = [
    ('methane', 10.0e6, 300.0),
    ('nitrogen', 20.0e6, 300.0),
    ('carbon_dioxide', 10.0e6, 400.0),
    ('hydrogen', 30.0e6, 300.0),
    ('water', 10.0e6, 700.0),
    ('air', 5.0e6, 300.0),
]


@pytest.mark.parametrize(
    'fid, p0, T0', COOLPROP_CASES, ids=[c[0] for c in COOLPROP_CASES]
)
def test_coolprop_matches_finite_differences(fid, p0, T0):
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    be = CoolPropBackend(fid)
    res = run(be, StagnationInput(p0, T0), PURE, OPTS_SENS)
    assert res.status == Status.OK
    d_p, d_T = _fd(be, p0, T0)
    assert res.dlnCstar_dlnp0 == pytest.approx(d_p, abs=ABS_FD)
    assert res.dlnCstar_dlnT0 == pytest.approx(d_T, abs=ABS_FD)


def test_coolprop_low_pressure_limit():
    """As p0 -> 0 the gas is ideal, so C* no longer depends on p0.

    The T0 coefficient stays nonzero: methane's heat capacity varies with
    temperature even in the ideal-gas limit.
    """
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    be = CoolPropBackend('methane')
    res = run(be, StagnationInput(1.0e3, 300.0), PURE, OPTS_SENS)
    assert abs(res.dlnCstar_dlnp0) < 1.0e-4
    assert abs(res.dlnCstar_dlnT0) > 1.0e-3


# ---------------------------------------------------------------------------
# run(): when the coefficients are filled
# ---------------------------------------------------------------------------


def test_run_fills_when_requested():
    res = run(
        VirialBackend(5e-5), StagnationInput(2e7, 300.0), PURE, OPTS_SENS
    )
    assert res.status == Status.OK
    assert math.isfinite(res.dlnCstar_dlnp0)
    assert math.isfinite(res.dlnCstar_dlnT0)
    assert res.message == ''


def test_run_matches_kernel_function():
    be = VirialBackend(5e-5)
    res = run(be, StagnationInput(2e7, 300.0), PURE, OPTS_SENS)
    d_p, d_T = sensitivities(*_kernel_inputs(be, 2e7, 300.0))
    assert res.dlnCstar_dlnp0 == pytest.approx(d_p, rel=1e-12)
    assert res.dlnCstar_dlnT0 == pytest.approx(d_T, rel=1e-12)


def test_run_leaves_nan_when_not_requested():
    res = run(VirialBackend(5e-5), StagnationInput(2e7, 300.0), PURE, OPTS)
    assert math.isnan(res.dlnCstar_dlnp0)
    assert math.isnan(res.dlnCstar_dlnT0)


def test_run_failure_leaves_nan():
    res = run(FailingBackend(), StagnationInput(4e6, 290.0), PURE, OPTS_SENS)
    assert res.status == Status.BACKEND_ERROR
    assert math.isnan(res.dlnCstar_dlnp0)
    assert math.isnan(res.dlnCstar_dlnT0)


def test_run_throat_out_of_range_still_computed():
    """T0 = 220 K puts T* = 183.3 K below LimitedBackend's T_min = 200 K."""
    opts = dataclasses.replace(OPTS_SENS, checks=Checks.BASIC)
    res = run(LimitedBackend(), StagnationInput(1e6, 220.0), PURE, opts)
    assert res.status == Status.OUT_OF_RANGE
    assert abs(res.dlnCstar_dlnp0) < ABS_ZERO  # exactly ideal
    assert abs(res.dlnCstar_dlnT0) < ABS_ZERO


# ---------------------------------------------------------------------------
# Sensitivities of ln mdot for stagnation inputs
# ---------------------------------------------------------------------------
# mdot = Cd (pi d^2 / 4) C* p0 sqrt(M / (R T0)), and beta does not affect a
# stagnation measurement, so the mdot coefficients follow from the C* ones:
# p0: 1 + d ln C*/d ln p0; T0: -1/2 + d ln C*/d ln T0; Cd: 1; d: 2; D: 0.

METER = Meter(0.01, 0.02, 0.99)
MDOT_STAG = [
    'dlnmdot_dlnp0',
    'dlnmdot_dlnT0',
    'dlnmdot_dlnCd',
    'dlnmdot_dlnd',
    'dlnmdot_dlnD',
]


@pytest.mark.parametrize('meter', [None, METER], ids=['no-meter', 'meter'])
def test_run_mdot_sensitivities_from_c_star(meter):
    res = run(
        VirialBackend(5e-5),
        StagnationInput(2e7, 300.0),
        PURE,
        OPTS_SENS,
        meter=meter,
    )
    assert res.dlnmdot_dlnp0 == pytest.approx(
        1.0 + res.dlnCstar_dlnp0, rel=1e-14
    )
    assert res.dlnmdot_dlnT0 == pytest.approx(
        res.dlnCstar_dlnT0 - 0.5, rel=1e-14
    )
    assert res.dlnmdot_dlnCd == 1.0
    assert res.dlnmdot_dlnd == 2.0
    assert res.dlnmdot_dlnD == 0.0


@pytest.mark.parametrize('B, p0', [(5e-5, 2e7), (-1e-4, 3e6)])
def test_run_mdot_sensitivities_match_finite_differences(B, p0):
    be = VirialBackend(B)
    T0 = 300.0
    tight = dataclasses.replace(OPTS, tol_F=1e-14, max_iter=100)
    res = run(be, StagnationInput(p0, T0), PURE, OPTS_SENS, meter=METER)

    def lnmdot(p, T):
        r = run(be, StagnationInput(p, T), PURE, tight, meter=METER)
        return math.log(r.mdot)

    h = H_FD
    fd_p = (lnmdot(p0 * math.exp(h), T0) - lnmdot(p0 * math.exp(-h), T0)) / (
        2.0 * h
    )
    fd_T = (lnmdot(p0, T0 * math.exp(h)) - lnmdot(p0, T0 * math.exp(-h))) / (
        2.0 * h
    )
    assert res.dlnmdot_dlnp0 == pytest.approx(fd_p, abs=ABS_FD)
    assert res.dlnmdot_dlnT0 == pytest.approx(fd_T, abs=ABS_FD)


def test_run_ideal_mdot_sensitivities_exact():
    """Ideal gas: mdot is proportional to p0 / sqrt(T0)."""
    from chokedflow.backends.ideal import IdealGasBackend

    be = IdealGasBackend('nitrogen', M=0.028, gamma=1.4)
    res = run(be, StagnationInput(5e6, 300.0), PURE, OPTS_SENS, meter=METER)
    assert res.dlnmdot_dlnp0 == pytest.approx(1.0, abs=ABS_ZERO)
    assert res.dlnmdot_dlnT0 == pytest.approx(-0.5, abs=ABS_ZERO)


def test_run_static_only_sensitivities_stay_nan():
    res = run(
        VirialBackend(5e-5),
        StagnationInput(2e7, 300.0),
        PURE,
        OPTS_SENS,
        meter=METER,
    )
    assert math.isnan(res.dlnmdot_dlnp1)
    assert math.isnan(res.dlnmdot_dlnT1)


def test_run_mdot_sensitivities_nan_when_not_requested():
    res = run(
        VirialBackend(5e-5),
        StagnationInput(2e7, 300.0),
        PURE,
        OPTS,
        meter=METER,
    )
    for name in MDOT_STAG:
        assert math.isnan(getattr(res, name)), name


def test_run_mdot_sensitivities_nan_on_failure():
    res = run(
        FailingBackend(),
        StagnationInput(4e6, 290.0),
        PURE,
        OPTS_SENS,
        meter=METER,
    )
    for name in MDOT_STAG:
        assert math.isnan(getattr(res, name)), name
