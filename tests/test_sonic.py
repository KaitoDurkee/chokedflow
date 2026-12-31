"""Tests for the shared sonic-state kernel with stagnation inputs (k = 0).

Covers stagnation_initial_guess, residuals, jacobian, solve_sonic and
critical_flow_function. Backends:

- Ideal gas: the sonic state and C* are known in closed form.
- Constant-virial toy (tests/toy_backends.py): non-ideal, checked against an
  independent brute-force maximisation of the mass flux along the isentrope.
- Failing backend: status propagation.

Unknowns are x = (ln T*, ln rho*). The scaling temperature T_s is T0.
Approach kinetic energy (k > 0) and sonic_response are tested in
test_sonic_approach.py.
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.groups import derived
from chokedflow.options import SolverOptions
from chokedflow.solvers.sonic import (
    critical_flow_function,
    jacobian,
    residuals,
    solve_sonic,
    stagnation_initial_guess,
)
from chokedflow.status import Status
from toy_backends import FailingBackend, NaNGroupBackend, VirialBackend

PURE = (1.0,)
R = R_UNIVERSAL
OPTS = SolverOptions()

GAMMAS = [1.3, 1.4, 5.0 / 3.0]
P0, T0 = 5.0e6, 300.0

# Toy virial cases: (B [m^3/mol], p0 [Pa], max Newton steps)
VIRIAL_CASES = [
    (5.0e-5, 5.0e6, 6),
    (5.0e-5, 20.0e6, 6),
    (-1.0e-4, 1.0e6, 6),
    (-1.0e-4, 3.0e6, 6),
]

REL = 1e-13  # closed-form comparisons
REL_FD = 1e-7  # finite-difference comparisons
REL_BRUTE = 1e-11  # brute-force C* (observed agreement ~1e-13 or better)


def _ideal(gamma):
    return IdealGasBackend('ideal', M=0.03, gamma=gamma)


def _ideal_cstar(gamma):
    return math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def _stagnation(backend, p0, T0, rho0):
    """h0/R, sigma0 = s0/R, and the derived quantities d0 at a known
    stagnation density."""
    status, Lr, L0 = backend.eval_groups(T0, rho0, PURE)
    assert status == Status.OK
    d0 = derived(Lr, L0, T0, rho0)
    return T0 * d0.H, d0.S, d0


def _derived_at(backend, x):
    T, rho = math.exp(x[0]), math.exp(x[1])
    status, Lr, L0 = backend.eval_groups(T, rho, PURE)
    assert status == Status.OK
    return derived(Lr, L0, T, rho), T


def _virial_setup(B, p0):
    be = VirialBackend(B)
    rho0 = be.exact_rho(p0, T0)
    h0_R, sigma0, d0 = _stagnation(be, p0, T0, rho0)
    return be, rho0, h0_R, sigma0, d0


# ---------------------------------------------------------------------------
# Independent reference: brute-force maximum of the mass flux on the isentrope
# ---------------------------------------------------------------------------


def _rho_on_isentrope(backend, T, sigma0, rho_start):
    """Newton in ln(rho) for S(T, rho) = sigma0, using D_delta S = -B."""
    v = math.log(rho_start)
    for _ in range(50):
        d, _ = _derived_at(backend, (math.log(T), v))
        dv = (d.S - sigma0) / d.B
        v += dv
        if abs(dv) < 1e-15:
            break
    return math.exp(v)


def _brute_force_cstar(backend, p0, T0, rho0, h0_R, sigma0):
    """C* = max over T of R rho sqrt(2 T0 (h0/R - T H)) / p0 on the isentrope.

    Golden-section search in T; independent of the sonic-state residuals.
    """

    def cstar_at(T):
        rho = _rho_on_isentrope(backend, T, sigma0, rho0)
        d, _ = _derived_at(backend, (math.log(T), math.log(rho)))
        dh = h0_R - T * d.H
        return R * rho * math.sqrt(2.0 * T0 * max(dh, 0.0)) / p0

    a, b = 0.6 * T0, 0.99 * T0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, e = b - phi * (b - a), a + phi * (b - a)
    fc, fe = cstar_at(c), cstar_at(e)
    while b - a > 1e-9 * T0:
        if fc > fe:
            b, e, fe = e, c, fc
            c = b - phi * (b - a)
            fc = cstar_at(c)
        else:
            a, c, fc = c, e, fe
            e = a + phi * (b - a)
            fe = cstar_at(e)
    return cstar_at(0.5 * (a + b))


# ---------------------------------------------------------------------------
# stagnation_initial_guess
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gamma', GAMMAS)
def test_initial_guess_ideal_closed_form(gamma):
    rho0 = P0 / (R * T0)
    _, _, d0 = _stagnation(_ideal(gamma), P0, T0, rho0)
    lnT, lnrho = stagnation_initial_guess(T0, rho0, d0)
    assert math.exp(lnT) == pytest.approx(2.0 * T0 / (gamma + 1.0), rel=REL)
    assert math.exp(lnrho) == pytest.approx(
        rho0 * (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0)), rel=REL
    )


# ---------------------------------------------------------------------------
# residuals and jacobian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gamma', GAMMAS)
def test_residuals_zero_at_ideal_sonic_state(gamma):
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, d0 = _stagnation(be, P0, T0, rho0)
    x = stagnation_initial_guess(T0, rho0, d0)  # exact for an ideal gas
    d, T = _derived_at(be, x)
    F1, F2 = residuals(d, T, h0_R, sigma0, T0)
    assert abs(F1) < 1e-12
    assert abs(F2) < 1e-12


@pytest.mark.parametrize('gamma', GAMMAS)
def test_residuals_energy_first_then_entropy(gamma):
    """F1 is the energy residual and F2 the entropy residual."""
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, _ = _stagnation(be, P0, T0, rho0)
    d, T = _derived_at(be, (math.log(0.9 * T0), math.log(0.7 * rho0)))
    k = 3.0e-7
    F1, F2 = residuals(d, T, h0_R, sigma0, T0, k=k)
    assert F1 == (T * d.E - 0.5 * k * d.g - h0_R) / T0
    assert F2 == d.S - sigma0


@pytest.mark.parametrize('gamma', GAMMAS)
def test_jacobian_ideal_gas_is_lower_triangular(gamma):
    """For an ideal gas the energy residual does not depend on density, so
    with (energy, entropy) against (ln T, ln rho) the Jacobian is lower
    triangular: the energy equation fixes T, then entropy fixes rho."""
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    d, T = _derived_at(be, (math.log(0.85 * T0), math.log(0.6 * rho0)))
    J11, J12, J21, J22 = jacobian(d, T, T0)
    assert J12 == 0.0
    assert J21 == pytest.approx(d.C, rel=1e-15)
    assert J22 == pytest.approx(-1.0, rel=1e-15)
    assert J11 > abs(J21)  # the energy row leads in ln T


def _jacobian_fd_check(backend, h0_R, sigma0, x, k=0.0):
    def F(xx):
        d, T = _derived_at(backend, xx)
        return residuals(d, T, h0_R, sigma0, T0, k=k)

    d, T = _derived_at(backend, x)
    J = jacobian(d, T, T0, k=k)
    h = 1e-6
    cols = []
    for j in range(2):
        xp, xm = list(x), list(x)
        xp[j] += h
        xm[j] -= h
        Fp, Fm = F(xp), F(xm)
        cols.append(((Fp[0] - Fm[0]) / (2 * h), (Fp[1] - Fm[1]) / (2 * h)))
    fd = (
        cols[0][0],
        cols[1][0],
        cols[0][1],
        cols[1][1],
    )  # (J11, J12, J21, J22)
    scale = max(1.0, max(abs(v) for v in J))
    for name, a, b in zip(('J11', 'J12', 'J21', 'J22'), J, fd, strict=True):
        assert abs(a - b) <= REL_FD * scale, name


@pytest.mark.parametrize('gamma', GAMMAS)
def test_jacobian_vs_fd_ideal(gamma):
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, d0 = _stagnation(be, P0, T0, rho0)
    lnT, lnrho = stagnation_initial_guess(T0, rho0, d0)
    # Evaluate deliberately off the solution
    _jacobian_fd_check(be, h0_R, sigma0, (lnT + 0.05, lnrho - 0.1))


@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_jacobian_vs_fd_virial(B, p0, n_max):
    be, rho0, h0_R, sigma0, d0 = _virial_setup(B, p0)
    lnT, lnrho = stagnation_initial_guess(T0, rho0, d0)
    _jacobian_fd_check(be, h0_R, sigma0, (lnT + 0.05, lnrho - 0.1))


# ---------------------------------------------------------------------------
# critical_flow_function
# ---------------------------------------------------------------------------


def test_critical_flow_function_formula():
    g_star, T0_, p0 = 3.2e9, 290.0, 4.0e6
    assert critical_flow_function(R, p0, T0_, g_star) == pytest.approx(
        R * math.sqrt(g_star * T0_) / p0, rel=1e-15
    )


# ---------------------------------------------------------------------------
# solve_sonic: ideal gas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gamma', GAMMAS)
def test_solve_sonic_ideal_closed_form(gamma):
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, d0 = _stagnation(be, P0, T0, rho0)
    status, x, d, n, Fnorm = solve_sonic(
        be,
        h0_R,
        sigma0,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    assert status == Status.OK
    assert n <= 1  # the ideal-gas guess is already the solution
    assert Fnorm < OPTS.tol_F
    assert math.exp(x[0]) == pytest.approx(2.0 * T0 / (gamma + 1.0), rel=REL)
    assert critical_flow_function(R, P0, T0, d.g) == pytest.approx(
        _ideal_cstar(gamma), rel=REL
    )


@pytest.mark.parametrize('gamma', GAMMAS)
def test_solve_sonic_ideal_from_poor_guess(gamma):
    """A deliberately offset start still converges to the closed form."""
    be = _ideal(gamma)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, d0 = _stagnation(be, P0, T0, rho0)
    lnT, lnrho = stagnation_initial_guess(T0, rho0, d0)
    status, x, d, n, _ = solve_sonic(
        be, h0_R, sigma0, PURE, T0, (lnT + 0.1, lnrho - 0.2), OPTS
    )
    assert status == Status.OK
    assert critical_flow_function(R, P0, T0, d.g) == pytest.approx(
        _ideal_cstar(gamma), rel=REL
    )


# ---------------------------------------------------------------------------
# solve_sonic: non-ideal toy backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_solve_sonic_virial_matches_brute_force(B, p0, n_max):
    be, rho0, h0_R, sigma0, d0 = _virial_setup(B, p0)
    status, x, d, n, Fnorm = solve_sonic(
        be,
        h0_R,
        sigma0,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    assert status == Status.OK
    assert Fnorm < OPTS.tol_F
    c_star = critical_flow_function(R, p0, T0, d.g)
    c_brute = _brute_force_cstar(be, p0, T0, rho0, h0_R, sigma0)
    assert c_star == pytest.approx(c_brute, rel=REL_BRUTE)
    # Real-gas effect is visible: C* differs from the ideal value
    assert abs(c_star / _ideal_cstar(1.3) - 1.0) > 1e-3


@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_solve_sonic_virial_converges_quadratically(B, p0, n_max):
    be, rho0, h0_R, sigma0, d0 = _virial_setup(B, p0)
    status, _, _, n, _ = solve_sonic(
        be,
        h0_R,
        sigma0,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    assert status == Status.OK
    assert 1 <= n <= n_max


@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_solve_sonic_returns_consistent_state(B, p0, n_max):
    """Returned Derived belongs to the returned x, with small residuals."""
    be, rho0, h0_R, sigma0, d0 = _virial_setup(B, p0)
    _, x, d, _, _ = solve_sonic(
        be,
        h0_R,
        sigma0,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    d_fresh, T = _derived_at(be, x)
    assert d == d_fresh
    F1, F2 = residuals(d_fresh, T, h0_R, sigma0, T0)
    assert max(abs(F1), abs(F2)) < OPTS.tol_F


def test_solve_sonic_step_limit():
    """A tiny max_step takes more steps but reaches the same state."""
    be, rho0, h0_R, sigma0, d0 = _virial_setup(5.0e-5, 20.0e6)
    x0 = stagnation_initial_guess(T0, rho0, d0)
    _, x_ref, _, n_ref, _ = solve_sonic(be, h0_R, sigma0, PURE, T0, x0, OPTS)
    opts = dataclasses.replace(OPTS, max_step=0.002, max_iter=500)
    status, x, _, n, _ = solve_sonic(be, h0_R, sigma0, PURE, T0, x0, opts)
    assert status == Status.OK
    assert n > n_ref
    assert x[0] == pytest.approx(x_ref[0], abs=1e-12)
    assert x[1] == pytest.approx(x_ref[1], abs=1e-12)


# ---------------------------------------------------------------------------
# solve_sonic: failure modes
# ---------------------------------------------------------------------------


def test_solve_sonic_not_converged():
    """max_iter = 0 evaluates the guess only, which is not the root."""
    be, rho0, h0_R, sigma0, d0 = _virial_setup(5.0e-5, 20.0e6)
    opts = dataclasses.replace(OPTS, max_iter=0)
    status, x, d, n, Fnorm = solve_sonic(
        be,
        h0_R,
        sigma0,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        opts,
    )
    assert status == Status.NOT_CONVERGED
    assert n == 0
    assert Fnorm >= OPTS.tol_F


def test_solve_sonic_backend_error():
    status, x, d, n, Fnorm = solve_sonic(
        FailingBackend(),
        0.0,
        0.0,
        PURE,
        T0,
        (math.log(250.0), math.log(1000.0)),
        OPTS,
    )
    assert status == Status.BACKEND_ERROR
    assert all(math.isnan(v) for v in x)
    assert all(math.isnan(v) for v in d)
    assert n == 0


# ---------------------------------------------------------------------------
# solve_sonic: NaN states must never be reported as converged
#
# Python's max() drops a NaN depending on argument order, so a combined norm
# like max(|F1|, |F2|) can hide one. These cases put the NaN in either
# residual while the other is ~0 (the start is the exact ideal-gas solution).
# ---------------------------------------------------------------------------

# r02 = NaN -> Q, W, E, F1 are NaN; S and F2 are unaffected.
# i00 = NaN -> S and F2 are NaN; E and F1 are unaffected.
NAN_CASES = [('r02', 'F1'), ('i00', 'F2')]


def _nan_case(field):
    be = NaNGroupBackend(field)
    clean = _ideal(1.4)
    rho0 = P0 / (R * T0)
    h0_R, sigma0, d0 = _stagnation(clean, P0, T0, rho0)
    return be, h0_R, sigma0, stagnation_initial_guess(T0, rho0, d0)


@pytest.mark.parametrize('field, nan_residual', NAN_CASES)
def test_solve_sonic_nan_residual_never_ok(field, nan_residual):
    be, h0_R, sigma0, x0 = _nan_case(field)
    status, x, d, n, Fnorm = solve_sonic(be, h0_R, sigma0, PURE, T0, x0, OPTS)
    assert status != Status.OK


@pytest.mark.parametrize('field, nan_residual', NAN_CASES)
def test_solve_sonic_nan_residual_reported_in_norm(field, nan_residual):
    """If the solve stops on a state with a NaN residual, F_norm says so."""
    be, h0_R, sigma0, x0 = _nan_case(field)
    status, x, d, n, Fnorm = solve_sonic(be, h0_R, sigma0, PURE, T0, x0, OPTS)
    assert status != Status.OK
    if status in (Status.SINGULAR_JACOBIAN, Status.NOT_CONVERGED):
        assert math.isnan(Fnorm)


def test_solve_sonic_nan_with_zero_iterations():
    """max_iter = 0: the only evaluation has a NaN residual; still not OK."""
    be, h0_R, sigma0, x0 = _nan_case('r02')
    opts = dataclasses.replace(OPTS, max_iter=0)
    status, _, _, n, Fnorm = solve_sonic(be, h0_R, sigma0, PURE, T0, x0, opts)
    assert status == Status.NOT_CONVERGED
    assert n == 0
    assert math.isnan(Fnorm)
