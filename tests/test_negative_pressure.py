"""Tests for rejecting converged states with negative pressure.

Contract tested here:

- Status.NEGATIVE_PRESSURE is appended after THERMALLY_UNSTABLE.
- A converged state must have positive pressure, p = rho R T Z > 0, that
  is Z > 0. Such roots can be stable (Q > 0 and C > 0): a liquid branch
  of the equation of state under tension, not the gas the flow model
  describes. The test is part of convergence, after the stability tests,
  so it runs at every check level, and an unstable root is reported as
  unstable first (Q, then C, then Z).
  - solvers.sonic.solve_sonic: a root with Q > 0, C > 0, and Z <= 0
    returns NEGATIVE_PRESSURE in place of OK, with the rejected root's x,
    d, iterations, and F_norm.
  - states.state_from_hs: the same, with T and rho NaN and NaN derived
    quantities.
  - states.state_from_pT needs no test of its own: its input p > 0 fixes
    Z = p / (rho R T) > 0 at convergence.
- run(), both modes, passes NEGATIVE_PRESSURE through with every state
  property NaN and a message. Previously the throat saturation check
  rejected p* <= 0 as INVALID_INPUT.

The kernel cases start Newton exactly at a negative-pressure state that is
a root by construction (its own enthalpy and entropy are the targets).
ThirdVirialBackend(-3e-4, 2e-8) has Z < 0 for 5000 < rho < 10000 mol/m^3
with Q > 0; at (300 K, 9000 mol/m^3), Z = -0.08 and Q = 0.46. For the
supply (3 MPa, 400 K), its sonic equations also have a root at
T* = 439.1 K, rho* = 9273 mol/m^3 with Z < 0, reached from a nearby guess.
"""

import dataclasses
import math

import pytest

from chokedflow.groups import derived
from chokedflow.inputs import StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.solvers import stagnation, static
from chokedflow.solvers.sonic import solve_sonic
from chokedflow.states import state_from_hs, state_from_pT
from chokedflow.status import Checks, Status
from toy_backends import NegativeCvBackend, ThirdVirialBackend, VirialBackend

PURE = (1.0,)
OPTS = SolverOptions()
OPTS_NONE = dataclasses.replace(OPTS, checks=Checks.NONE)

TENSION = ThirdVirialBackend(-3.0e-4, 2.0e-8)
TENSION_STATE = (300.0, 9000.0)
TENSION_SUPPLY = (3.0e6, 400.0)
# (T* in K, rho* in kg/m^3): molar density times M
TENSION_GUESS = (439.1, 9273.0 * TENSION.constants().M)

STATE_FIELDS = (
    'rho0', 'rho0_molar', 'T_star', 'rho_star', 'rho_star_molar',
    'p_star', 'a_star', 'G_star', 'C_star',
)  # fmt: skip


def _derived(be, T, rho):
    status, Lr, L0 = be.eval_groups(T, rho, PURE)
    assert status == Status.OK
    return derived(Lr, L0, T, rho)


def _sonic_at_own_root(be, T, rho, T_s=300.0):
    """Solve with targets taken from (T, rho), starting at (T, rho)."""
    d = _derived(be, T, rho)
    x0 = (math.log(T), math.log(rho))
    out = solve_sonic(be, T * d.E, d.S, PURE, T_s, x0, OPTS)
    return out, x0


def test_status_appended():
    assert Status.NEGATIVE_PRESSURE == 11
    members = list(Status)
    after = members[members.index(Status.THERMALLY_UNSTABLE) + 1]
    assert after == Status.NEGATIVE_PRESSURE


def test_toy_state_is_stable_with_negative_pressure():
    d = _derived(TENSION, *TENSION_STATE)
    assert d.Z == pytest.approx(1.0 - 2.7 + 1.62, rel=1e-12)
    assert d.Z < 0.0
    assert d.Q > 0.0
    assert d.C > 0.0
    assert d.W > 0.0  # a real sound speed: only the pressure is wrong


# ---------------------------------------------------------------------------
# solve_sonic
# ---------------------------------------------------------------------------


def test_solve_sonic_rejects_negative_pressure_root():
    (status, x, d, n, Fn), x0 = _sonic_at_own_root(TENSION, *TENSION_STATE)
    assert status == Status.NEGATIVE_PRESSURE
    assert n == 0
    assert x == x0
    assert d == _derived(TENSION, *map(math.exp, x0))
    assert Fn < OPTS.tol_F


def test_solve_sonic_positive_pressure_root_still_ok():
    (status, *_), _ = _sonic_at_own_root(TENSION, 300.0, 2000.0)
    assert _derived(TENSION, 300.0, 2000.0).Z > 0.0
    assert status == Status.OK


def test_mechanical_instability_reported_before_pressure():
    """VirialBackend(-1e-4) at 12000 mol/m^3: Q = -1.4 and Z = -0.2."""
    be = VirialBackend(-1.0e-4)
    d = _derived(be, 300.0, 12000.0)
    assert d.Q < 0.0 and d.Z < 0.0
    (status, *_), _ = _sonic_at_own_root(be, 300.0, 12000.0)
    assert status == Status.MECHANICALLY_UNSTABLE


def test_thermal_instability_reported_before_pressure():
    """Negative c_v and negative pressure, with Q > 0."""
    neg_cv = NegativeCvBackend(4.0e4)

    class Both:
        def eval_groups(self, T, rho, z):
            status, Lr_t, L0 = TENSION.eval_groups(T, rho, z)
            _, Lr_c, _ = neg_cv.eval_groups(T, rho, z)
            Lr = Lr_t._replace(r00=Lr_t.r00 + Lr_c.r00, r10=Lr_c.r10,
                               r20=Lr_c.r20)  # fmt: skip
            return status, Lr, L0

    be = Both()
    d = _derived(be, 150.0, 9000.0)
    assert d.Q > 0.0 and d.C < 0.0 and d.Z < 0.0
    (status, *_), _ = _sonic_at_own_root(be, 150.0, 9000.0)
    assert status == Status.THERMALLY_UNSTABLE


# ---------------------------------------------------------------------------
# state_from_hs and state_from_pT
# ---------------------------------------------------------------------------


def test_state_from_hs_rejects_negative_pressure():
    T, rho = TENSION_STATE
    d = _derived(TENSION, T, rho)
    x0 = (math.log(T), math.log(rho))
    status, T_out, rho_out, d_out, n = state_from_hs(
        TENSION, T * d.H, d.S, PURE, x0, OPTS
    )
    assert status == Status.NEGATIVE_PRESSURE
    assert n == 0
    assert math.isnan(T_out)
    assert math.isnan(rho_out)
    assert all(math.isnan(v) for v in d_out)


@pytest.mark.parametrize('p', [1.0e5, 1.0e6, 3.0e6])
def test_state_from_pT_converged_pressure_is_positive(p):
    R = TENSION.constants().R
    status, rho, d, _ = state_from_pT(TENSION, R, p, 400.0, PURE, OPTS)
    assert status == Status.OK
    assert d.Z > 0.0
    assert rho * R * 400.0 * d.Z == pytest.approx(p, rel=1e-10)


# ---------------------------------------------------------------------------
# run(): pass-through, NaN state, every check level
# ---------------------------------------------------------------------------


def _assert_negative_pressure(res):
    assert res.status == Status.NEGATIVE_PRESSURE
    assert not res.ok
    for name in STATE_FIELDS:
        assert math.isnan(getattr(res, name)), name
    assert res.message.strip() != ''


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_stagnation_negative_pressure_root(opts):
    res = stagnation.run(
        TENSION, StagnationInput(*TENSION_SUPPLY), PURE, opts, TENSION_GUESS
    )
    _assert_negative_pressure(res)
    assert res.iterations > 0
    assert res.residual_norm < OPTS.tol_F


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_static_negative_pressure_root(opts):
    res = static.run(
        TENSION, StaticInput(*TENSION_SUPPLY), PURE, opts, TENSION_GUESS
    )
    _assert_negative_pressure(res)
    assert math.isnan(res.a1)
    assert math.isnan(res.u1)
    assert math.isnan(res.Ma1)
    assert math.isnan(res.p0)


def test_run_negative_pressure_leaves_sensitivities_nan():
    opts = dataclasses.replace(OPTS, sensitivities=True)
    res = stagnation.run(
        TENSION, StagnationInput(*TENSION_SUPPLY), PURE, opts, TENSION_GUESS
    )
    assert res.status == Status.NEGATIVE_PRESSURE
    assert math.isnan(res.dlnCstar_dlnp0)
    assert math.isnan(res.dlnmdot_dlnT0)


def test_run_coolprop_air_negative_pressure_root():
    """Air at 20.2 MPa, 137.5 K: the default start reaches a stable root
    with p* = -1.58 MPa, previously reported as a failed throat saturation
    check (INVALID_INPUT)."""
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    res = stagnation.run(
        CoolPropBackend('air'), StagnationInput(2.02e7, 137.5), PURE, OPTS
    )
    _assert_negative_pressure(res)
