"""Tests for rejecting thermodynamically unstable converged states.

Contract tested here:

- Status.THERMALLY_UNSTABLE is appended after COMPRESSED_LIQUID.
- A converged state must be stable: Q > 0 (mechanical stability, positive
  isothermal compressibility) and C > 0 (thermal stability, positive
  c_v). Then W = Q + B^2 / C > 0, so the sound speed is real. The test is
  part of convergence, so it runs at every check level.
  - solvers.sonic.solve_sonic: a root with Q <= 0 returns
    MECHANICALLY_UNSTABLE, and otherwise one with C <= 0 returns
    THERMALLY_UNSTABLE, in place of OK; x, d, iterations, and F_norm are
    those of the rejected root, as for the other failures.
  - states.state_from_pT: a converged state with C <= 0 returns
    THERMALLY_UNSTABLE (Q > 0 is already enforced at every iterate),
    with rho NaN and NaN derived quantities.
  - states.state_from_hs: a converged state with Q <= 0 returns
    MECHANICALLY_UNSTABLE, and otherwise one with C <= 0 returns
    THERMALLY_UNSTABLE, with T and rho NaN and NaN derived quantities.
- run(), both modes, passes these statuses through with every state
  property NaN and a message, and never raises: previously a sonic root
  with W < 0 made the sound-speed calculation raise ValueError.

The kernel cases start Newton exactly at an unstable state that is a root
by construction (its own enthalpy and entropy are the targets), so the
solve converges in zero steps and only the stability test can reject it.
VirialBackend with B < 0 has Q = 1 + 2 B rho <= 0 beyond the spinodal;
NegativeCvBackend has C <= 0 below T_flip. The run() cases reach unstable
sonic roots of the toys from a starting guess, plus CoolProp carbon
dioxide at p0 = 20 MPa, T0 = 330 K, which has a root with Q < 0 (and
p* < 0).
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
from toy_backends import NegativeCvBackend, VirialBackend

PURE = (1.0,)
OPTS = SolverOptions()
OPTS_NONE = dataclasses.replace(OPTS, checks=Checks.NONE)

UNSTABLE = (Status.MECHANICALLY_UNSTABLE, Status.THERMALLY_UNSTABLE)

# VirialBackend(-1e-4): spinodal at rho = 5000 mol/m^3; at 8000, Q = -0.6
# and C > 0 (mechanically unstable only).
VIRIAL = VirialBackend(-1.0e-4)
VIRIAL_STATE = (300.0, 8000.0)
# NegativeCvBackend(4e4): T_flip = 178.9 K; at 150 K, C = -1.056 and
# Q = 1 (thermally unstable only).
NEG_CV = NegativeCvBackend(4.0e4)
NEG_CV_STATE = (150.0, 100.0)


def _derived(be, T, rho):
    status, Lr, L0 = be.eval_groups(T, rho, PURE)
    assert status == Status.OK
    return derived(Lr, L0, T, rho)


def _own_targets(be, T, rho):
    """(h/R, s/R, d) of the state itself, so the state is an exact root."""
    d = _derived(be, T, rho)
    return T * d.H, d.S, d


# ---------------------------------------------------------------------------
# Preconditions on the toy states
# ---------------------------------------------------------------------------


def test_status_appended():
    assert Status.THERMALLY_UNSTABLE == 10
    members = list(Status)
    after = members[members.index(Status.COMPRESSED_LIQUID) + 1]
    assert after == Status.THERMALLY_UNSTABLE


def test_virial_state_is_mechanically_unstable():
    d = _derived(VIRIAL, *VIRIAL_STATE)
    assert d.Q < 0.0
    assert d.C > 0.0
    assert d.W < 0.0


def test_negative_cv_state_is_thermally_unstable():
    d = _derived(NEG_CV, *NEG_CV_STATE)
    assert d.Q > 0.0
    assert d.C < 0.0
    assert d.C == pytest.approx(2.5 - 2.0 * 4.0e4 / 150.0**2, rel=1e-14)


def test_negative_cv_backend_is_consistent():
    """c_v from a central difference of u = R T Lambda10_tot equals R C."""
    T, rho, h = 150.0, 100.0, 1e-3

    def u_R(TT):
        status, Lr, L0 = NEG_CV.eval_groups(TT, rho, PURE)
        return TT * (Lr.r10 + L0.i10)

    cv_R = (u_R(T + h) - u_R(T - h)) / (2.0 * h)
    assert cv_R == pytest.approx(_derived(NEG_CV, T, rho).C, rel=1e-8)


# ---------------------------------------------------------------------------
# solve_sonic
# ---------------------------------------------------------------------------


def _sonic_at_own_root(be, T, rho, T_s=300.0):
    """Solve with targets taken from (T, rho), starting at (T, rho).

    The energy target uses E = H + W / 2, so (T, rho) satisfies both
    residuals exactly with k = 0.
    """
    d = _derived(be, T, rho)
    h_ref_R = T * d.E
    sigma_ref = d.S
    x0 = (math.log(T), math.log(rho))
    return solve_sonic(be, h_ref_R, sigma_ref, PURE, T_s, x0, OPTS), x0, d


def test_solve_sonic_rejects_mechanically_unstable_root():
    (status, x, d, n, Fn), x0, _ = _sonic_at_own_root(VIRIAL, *VIRIAL_STATE)
    assert status == Status.MECHANICALLY_UNSTABLE
    assert n == 0
    assert x == x0
    assert d == _derived(VIRIAL, *map(math.exp, x0))  # the rejected root
    assert Fn < OPTS.tol_F


def test_solve_sonic_rejects_thermally_unstable_root():
    (status, x, d, n, Fn), x0, _ = _sonic_at_own_root(NEG_CV, *NEG_CV_STATE)
    assert status == Status.THERMALLY_UNSTABLE
    assert n == 0
    assert x == x0
    assert d == _derived(NEG_CV, *map(math.exp, x0))
    assert Fn < OPTS.tol_F


def test_solve_sonic_mechanical_takes_precedence():
    """A virial gas with a negative-c_v term: both Q <= 0 and C <= 0."""

    class Both:
        def eval_groups(self, T, rho, z):
            status, Lr_v, L0 = VIRIAL.eval_groups(T, rho, z)
            _, Lr_c, _ = NEG_CV.eval_groups(T, rho, z)
            Lr = Lr_v._replace(r00=Lr_v.r00 + Lr_c.r00, r10=Lr_c.r10,
                               r20=Lr_c.r20)  # fmt: skip
            return status, Lr, L0

    be = Both()
    d = _derived(be, 150.0, 8000.0)
    assert d.Q < 0.0 and d.C < 0.0
    (status, *_), _, _ = _sonic_at_own_root(be, 150.0, 8000.0)
    assert status == Status.MECHANICALLY_UNSTABLE


def test_solve_sonic_stable_root_still_ok():
    (status, *_), _, d = _sonic_at_own_root(VIRIAL, 300.0, 1000.0)
    assert d.Q > 0.0 and d.C > 0.0
    assert status == Status.OK


# ---------------------------------------------------------------------------
# state_from_pT and state_from_hs
# ---------------------------------------------------------------------------


def test_state_from_pT_rejects_thermally_unstable():
    T = 150.0
    R = NEG_CV.constants().R
    p = 100.0 * R * T  # Z = 1, so rho = 100 mol/m^3
    status, rho, d, n = state_from_pT(NEG_CV, R, p, T, PURE, OPTS)
    assert status == Status.THERMALLY_UNSTABLE
    assert math.isnan(rho)
    assert all(math.isnan(v) for v in d)


def test_state_from_pT_thermally_stable_still_ok():
    T = 250.0  # above T_flip
    R = NEG_CV.constants().R
    status, rho, d, _ = state_from_pT(NEG_CV, R, 1.0e6, T, PURE, OPTS)
    assert status == Status.OK
    assert d.C > 0.0


@pytest.mark.parametrize(
    'be, state, expected',
    [
        (VIRIAL, VIRIAL_STATE, Status.MECHANICALLY_UNSTABLE),
        (NEG_CV, NEG_CV_STATE, Status.THERMALLY_UNSTABLE),
    ],
    ids=['mechanical', 'thermal'],
)
def test_state_from_hs_rejects_unstable(be, state, expected):
    T, rho = state
    h_R, sigma, _ = _own_targets(be, T, rho)
    x0 = (math.log(T), math.log(rho))
    status, T_out, rho_out, d, n = state_from_hs(
        be, h_R, sigma, PURE, x0, OPTS
    )
    assert status == expected
    assert n == 0
    assert math.isnan(T_out)
    assert math.isnan(rho_out)
    assert all(math.isnan(v) for v in d)


def test_state_from_hs_stable_still_ok():
    T, rho = 300.0, 1000.0
    h_R, sigma, _ = _own_targets(VIRIAL, T, rho)
    x0 = (math.log(T), math.log(rho))
    status, T_out, _, _, n = state_from_hs(VIRIAL, h_R, sigma, PURE, x0, OPTS)
    assert status == Status.OK
    assert T_out == pytest.approx(T, rel=1e-14)


# ---------------------------------------------------------------------------
# run(): pass-through, NaN state, never raises, every check level
# ---------------------------------------------------------------------------

STATE_FIELDS = (
    'rho0', 'rho0_molar', 'T_star', 'rho_star', 'rho_star_molar',
    'p_star', 'a_star', 'G_star', 'C_star',
)  # fmt: skip


def _assert_unstable(res, expected):
    assert res.status == expected
    assert not res.ok
    for name in STATE_FIELDS:
        assert math.isnan(getattr(res, name)), name
    assert res.message.strip() != ''


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_stagnation_thermally_unstable_supply(opts):
    res = stagnation.run(NEG_CV, StagnationInput(1.0e6, 150.0), PURE, opts)
    _assert_unstable(res, Status.THERMALLY_UNSTABLE)


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_static_thermally_unstable_station1(opts):
    res = static.run(NEG_CV, StaticInput(1.0e6, 150.0), PURE, opts)
    _assert_unstable(res, Status.THERMALLY_UNSTABLE)
    assert math.isnan(res.rho1)
    assert math.isnan(res.rho1_molar)
    assert math.isnan(res.a1)
    assert math.isnan(res.u1)
    assert math.isnan(res.Ma1)


# Unstable sonic roots reached from a starting guess. For the virial gas
# at T0 = 300 K and p0 = p_max / 2, the sonic equations also have a root at
# T* = 412.5 K, rho* = 8950 mol/m^3 with Q < 0 and W < 0; Newton started
# near it converges to it. Previously the sound speed sqrt(W R T / M)
# raised ValueError there. For NegativeCvBackend at (2 MPa, 200 K), a root
# at T* = 133.3 K has C < 0 (W > 0, so it was previously reported OK).
VIRIAL_P0 = 0.5 * VIRIAL.p_max(300.0)
# guesses are (T* in K, rho* in kg/m^3): molar density times M
VIRIAL_GUESS = (412.5, 8950.0 * VIRIAL.constants().M)
NEG_CV_GUESS = (133.0, 1520.0 * NEG_CV.constants().M)


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_stagnation_mechanically_unstable_root_does_not_raise(opts):
    res = stagnation.run(
        VIRIAL, StagnationInput(VIRIAL_P0, 300.0), PURE, opts, VIRIAL_GUESS
    )
    _assert_unstable(res, Status.MECHANICALLY_UNSTABLE)
    assert res.iterations > 0  # the solve ran and reports its progress
    assert res.residual_norm < OPTS.tol_F


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_static_mechanically_unstable_root_does_not_raise(opts):
    res = static.run(
        VIRIAL, StaticInput(VIRIAL_P0, 300.0), PURE, opts, VIRIAL_GUESS
    )
    _assert_unstable(res, Status.MECHANICALLY_UNSTABLE)
    assert math.isnan(res.a1)
    assert math.isnan(res.u1)
    assert math.isnan(res.Ma1)
    assert math.isnan(res.p0)


@pytest.mark.parametrize('opts', [OPTS, OPTS_NONE], ids=['BASIC', 'NONE'])
def test_run_stagnation_thermally_unstable_root(opts):
    res = stagnation.run(
        NEG_CV, StagnationInput(2.0e6, 200.0), PURE, opts, NEG_CV_GUESS
    )
    _assert_unstable(res, Status.THERMALLY_UNSTABLE)


def test_run_unstable_root_leaves_sensitivities_nan():
    opts = dataclasses.replace(OPTS, sensitivities=True)
    res = stagnation.run(
        VIRIAL, StagnationInput(VIRIAL_P0, 300.0), PURE, opts, VIRIAL_GUESS
    )
    assert res.status == Status.MECHANICALLY_UNSTABLE
    assert math.isnan(res.dlnCstar_dlnp0)
    assert math.isnan(res.dlnmdot_dlnT0)


def test_run_coolprop_negative_pressure_root():
    """CO2 at 20 MPa, 330 K has a root with Q < 0 and p* < 0 near
    T* = 225.7 K, rho* = 3412 mol/m^3 (reached from the former ideal-gas
    estimate); previously reported as a failed saturation check."""
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    be = CoolPropBackend('carbon_dioxide')
    res = stagnation.run(
        be,
        StagnationInput(20.0e6, 330.0),
        PURE,
        OPTS,
        (225.7, 3412.0 * be.constants().M),
    )
    _assert_unstable(res, Status.MECHANICALLY_UNSTABLE)
