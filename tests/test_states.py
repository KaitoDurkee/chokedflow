"""Tests for states.state_from_pT, which returns (status, rho, d, iterations).

Uses the ideal-gas backend (exact, zero iterations), a constant-virial toy
backend (non-ideal, closed-form answer), a failing backend (status
propagation) and, once implemented, the CoolProp backend.
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.groups import derived
from chokedflow.options import SolverOptions
from chokedflow.states import state_from_pT
from chokedflow.status import Status
from toy_backends import FailingBackend, NaNGroupBackend, VirialBackend

PURE = (1.0,)
R = R_UNIVERSAL
T_REF = 300.0
OPTS = SolverOptions()

# Density tolerance implied by tol_F = 1e-12: |F| < tol_F bounds the relative
# density error at about tol_F * Z / Q, so 1e-11 is safe for these cases.
REL_RHO = 1e-11

# Toy virial cases: (B [m^3/mol], p [Pa], max Newton steps). Newton converges
# quadratically, taking 3, 5, 3 and 4 steps; the bound leaves a margin of one
# step. A solver that converges only linearly (e.g. a wrong slope) needs
# 6-18 steps on the same cases and fails the bound.
# B p / (R T) up to ~0.4
VIRIAL_CASES = [
    (5.0e-5, 1.0e6, 4),
    (5.0e-5, 20.0e6, 6),  # strongly repulsive, Z ~ 1.3
    (-1.0e-4, 1.0e6, 4),
    (-1.0e-4, 3.0e6, 5),  # attractive, about half the spinodal pressure
]


@pytest.fixture
def ideal():
    return IdealGasBackend('oxygen', M=0.031998, gamma=1.4)


def _residual(backend, p, T, rho):
    """|rho R T Z / p - 1| at the returned state."""
    _, Lr, _ = backend.eval_groups(T, rho, PURE)
    return abs(rho * R * T * (1.0 + Lr.r01) / p - 1.0)


# ---------------------------------------------------------------------------
# Ideal gas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'p, T', [(1.0e5, 300.0), (10.0e6, 300.0), (5.0e6, 150.0)]
)
def test_ideal_exact_zero_iterations(ideal, p, T):
    status, rho, d, n = state_from_pT(ideal, R, p, T, PURE, OPTS)
    assert status == Status.OK
    assert rho == pytest.approx(p / (R * T), rel=1e-14)
    assert n == 0  # the ideal-gas initial guess is already the root


# ---------------------------------------------------------------------------
# Non-ideal toy backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('B, p, n_max', VIRIAL_CASES)
def test_virial_matches_closed_form(B, p, n_max):
    be = VirialBackend(B)
    status, rho, d, n = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    assert status == Status.OK
    assert rho == pytest.approx(be.exact_rho(p, T_REF), rel=REL_RHO)


@pytest.mark.parametrize('B, p, n_max', VIRIAL_CASES)
def test_virial_converges_quadratically(B, p, n_max):
    """Newton with the exact slope needs only a few steps."""
    be = VirialBackend(B)
    status, _, _, n = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    assert status == Status.OK
    assert 1 <= n <= n_max


@pytest.mark.parametrize('B, p, n_max', VIRIAL_CASES)
def test_residual_below_tolerance(B, p, n_max):
    be = VirialBackend(B)
    _, rho, _, _ = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    assert _residual(be, p, T_REF, rho) < OPTS.tol_F


@pytest.mark.parametrize('B, p, n_max', VIRIAL_CASES)
def test_returned_derived_belongs_to_returned_rho(B, p, n_max):
    """No stale state: d equals a fresh evaluation at the returned rho."""
    be = VirialBackend(B)
    _, rho, d, _ = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    _, Lr_fresh, L0_fresh = be.eval_groups(T_REF, rho, PURE)
    assert d == derived(Lr_fresh, L0_fresh, T_REF, rho)


def test_returned_state_is_stable():
    be = VirialBackend(-1.0e-4)
    _, _, d, _ = state_from_pT(be, R, 3.0e6, T_REF, PURE, OPTS)
    assert d.Q > 0.0


def test_returned_derived_satisfies_pressure():
    """d.Z at the returned state reproduces the requested pressure."""
    be = VirialBackend(5.0e-5)
    p = 20.0e6
    _, rho, d, _ = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    assert rho * R * T_REF * d.Z == pytest.approx(p, rel=REL_RHO)


def test_not_converged_derived_belongs_to_last_iterate():
    """On NOT_CONVERGED, d is the derived state at the returned rho."""
    be = VirialBackend(5.0e-5)
    opts = dataclasses.replace(OPTS, max_iter=1)
    status, rho, d, _ = state_from_pT(be, R, 20.0e6, T_REF, PURE, opts)
    assert status == Status.NOT_CONVERGED
    _, Lr, L0 = be.eval_groups(T_REF, rho, PURE)
    assert d == derived(Lr, L0, T_REF, rho)


# ---------------------------------------------------------------------------
# Step limiting
# ---------------------------------------------------------------------------


def test_step_limit_is_applied():
    """A tiny max_step forces many steps but still converges.

    The step count must be at least |ln(rho*/rho0)| / max_step.

    """
    be = VirialBackend(5.0e-5)
    p = 20.0e6
    rho0 = p / (R * T_REF)
    rho_exact = be.exact_rho(p, T_REF)
    max_step = 0.01
    opts = dataclasses.replace(OPTS, max_step=max_step, max_iter=500)
    status, rho, _, n = state_from_pT(be, R, p, T_REF, PURE, opts)
    assert status == Status.OK
    assert rho == pytest.approx(rho_exact, rel=REL_RHO)
    assert n >= math.ceil(abs(math.log(rho_exact / rho0)) / max_step)


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_mechanically_unstable_start():
    """p above the spinodal (B < 0): the ideal-gas start has Q <= 0."""
    be = VirialBackend(-1.0e-4)
    p = 3.0 * be.p_max(T_REF)
    status, rho, d, n = state_from_pT(be, R, p, T_REF, PURE, OPTS)
    assert status == Status.MECHANICALLY_UNSTABLE
    assert n == 0
    assert math.isnan(rho)
    assert all(math.isnan(v) for v in d)


def test_not_converged_when_iterations_exhausted():
    """One iteration cannot solve a strongly non-ideal case.

    Only the status and count are checked: what rho holds on failure is a
    documented choice (NaN or last iterate), not part of this contract.
    """
    be = VirialBackend(5.0e-5)
    opts = dataclasses.replace(OPTS, max_iter=1)
    status, _, _, n = state_from_pT(be, R, 20.0e6, T_REF, PURE, opts)
    assert status == Status.NOT_CONVERGED
    assert n == 1


def test_backend_error_propagates():
    status, rho, d, _ = state_from_pT(
        FailingBackend(), R, 1.0e6, T_REF, PURE, OPTS
    )
    assert status == Status.BACKEND_ERROR
    assert math.isnan(rho)
    assert all(math.isnan(v) for v in d)


@pytest.mark.parametrize(
    'p, T',
    [
        (0.0, T_REF),
        (-1.0, T_REF),
        (math.nan, T_REF),
        (math.inf, T_REF),
        (1.0e6, 0.0),
        (1.0e6, -1.0),
        (1.0e6, math.nan),
        (1.0e6, math.inf),
    ],
)
def test_invalid_input(ideal, p, T):
    status, rho, d, n = state_from_pT(ideal, R, p, T, PURE, OPTS)
    assert status == Status.INVALID_INPUT
    assert math.isnan(rho)
    assert all(math.isnan(v) for v in d)
    assert n == 0


# ---------------------------------------------------------------------------
# CoolProp (skipped until the backend is implemented)
# ---------------------------------------------------------------------------


def _coolprop(fluid_id):
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    try:
        return CoolPropBackend(fluid_id)
    except NotImplementedError:
        pytest.skip('CoolPropBackend not implemented yet')


@pytest.mark.parametrize(
    'fluid_id, cp_name, p, T',
    [
        ('methane', 'Methane', 10.0e6, 300.0),
        ('methane', 'Methane', 8.0e6, 250.0),
        ('oxygen', 'Oxygen', 7.0e6, 220.0),
        ('nitrogen', 'Nitrogen', 3.0e6, 300.0),
    ],
)
def test_coolprop_matches_reference_density(fluid_id, cp_name, p, T):
    import CoolProp.CoolProp as CP

    be = _coolprop(fluid_id)
    R_eos = be.constants().R
    status, rho, _, n = state_from_pT(be, R_eos, p, T, PURE, OPTS)
    assert status == Status.OK
    assert rho == pytest.approx(
        CP.PropsSI('Dmolar', 'P', p, 'T', T, cp_name), rel=1e-12
    )
    assert n <= 8


# ---------------------------------------------------------------------------
# NaN groups must never produce an OK result
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('field', ['r01', 'r02'])
def test_nan_group_never_ok(field):
    """r01 = NaN makes F and Q NaN; r02 = NaN makes Q NaN."""
    status, rho, d, n = state_from_pT(
        NaNGroupBackend(field), R, 1.0e6, T_REF, PURE, OPTS
    )
    assert status != Status.OK
