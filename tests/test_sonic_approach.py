"""Tests for the shared sonic-state kernel with an approach velocity (k > 0).

Covers residuals, jacobian, and solve_sonic with k > 0, sonic_response,
and reference_response.
With k > 0 the reference state is the upstream static state (station 1),
k = (Cd beta^2 / rho1)^2, and the energy residual includes the approach
kinetic energy (k / 2) g*, so that h0 / R = h1 / R + (k / 2) g*. Backends:

- Ideal gas: the throat state follows from the isentropic area-Mach
  relation with area ratio q = Cd beta^2.
- Constant-virial toy: the throat must equal a stagnation solve at
  h0 = h1 + kinetic energy, checked against the brute-force C*.

Helpers and cases are shared with test_sonic.py.
"""

import dataclasses
import math

import pytest

from chokedflow.solvers.sonic import (
    critical_flow_function,
    jacobian,
    reference_response,
    residuals,
    solve_sonic,
    sonic_response,
    stagnation_initial_guess,
)
from chokedflow.states import state_from_pT
from chokedflow.status import Status
from test_sonic import (
    GAMMAS,
    OPTS,
    P0,
    PURE,
    REL_BRUTE,
    T0,
    VIRIAL_CASES,
    R,
    _brute_force_cstar,
    _derived_at,
    _ideal,
    _ideal_cstar,
    _jacobian_fd_check,
    _rho_on_isentrope,
    _stagnation,
    _virial_setup,
)

# ---------------------------------------------------------------------------
# Approach kinetic energy (k > 0): closed forms and identities
# ---------------------------------------------------------------------------

# Effective area ratios q = Cd beta^2 (k = (q / rho1)^2)
QS = [0.1, 0.25, 0.5]


def _area_ratio(gamma, mach):
    """Isentropic A / A* at Mach number mach."""
    e = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    return (
        2.0 / (gamma + 1.0) * (1.0 + 0.5 * (gamma - 1.0) * mach**2)
    ) ** e / mach


def _subsonic_mach(gamma, q):
    """Subsonic Mach number with A / A* = 1 / q, by plain bisection."""
    lo, hi = 1e-9, 1.0  # A / A* decreases from +inf to 1 on this branch
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _area_ratio(gamma, mid) > 1.0 / q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _ideal_static_case(gamma, q):
    """Station 1 at (P0, T0) and the exact throat state for ratio q."""
    be = _ideal(gamma)
    rho1 = P0 / (R * T0)
    h1_R, sigma1, d1 = _stagnation(be, P0, T0, rho1)
    mach1 = _subsonic_mach(gamma, q)
    T0_exact = T0 * (1.0 + 0.5 * (gamma - 1.0) * mach1**2)
    rho0_exact = rho1 * (T0_exact / T0) ** (1.0 / (gamma - 1.0))
    T_star = 2.0 * T0_exact / (gamma + 1.0)
    rho_star = rho0_exact * (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0))
    k = (q / rho1) ** 2
    exact = {
        'T0': T0_exact,
        'p0': rho0_exact * R * T0_exact,
        'T_star': T_star,
        'rho_star': rho_star,
    }
    return be, rho1, h1_R, sigma1, d1, k, exact


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_residuals_zero_at_ideal_static_state(gamma, q):
    be, _, h1_R, sigma1, _, k, exact = _ideal_static_case(gamma, q)
    x = (math.log(exact['T_star']), math.log(exact['rho_star']))
    d, T = _derived_at(be, x)
    F1, F2 = residuals(d, T, h1_R, sigma1, T0, k=k)
    assert abs(F1) < 1e-12
    assert abs(F2) < 1e-12


def test_residuals_and_jacobian_default_k_is_zero():
    be, rho0, h0_R, sigma0, d0 = _virial_setup(5.0e-5, 20.0e6)
    lnT, lnrho = stagnation_initial_guess(T0, rho0, d0)
    d, T = _derived_at(be, (lnT + 0.05, lnrho - 0.1))
    assert residuals(d, T, h0_R, sigma0, T0) == residuals(
        d, T, h0_R, sigma0, T0, k=0.0
    )
    assert jacobian(d, T, T0) == jacobian(d, T, T0, k=0.0)


def test_residuals_k_term_is_half_k_g():
    """F1 changes by exactly -(k / 2) g / T_s when k is switched on."""
    be, rho0, h0_R, sigma0, d0 = _virial_setup(-1.0e-4, 3.0e6)
    d, T = _derived_at(be, stagnation_initial_guess(T0, rho0, d0))
    k = (0.3 / rho0) ** 2
    F1a, F2a = residuals(d, T, h0_R, sigma0, T0)
    F1b, F2b = residuals(d, T, h0_R, sigma0, T0, k=k)
    assert F2b == F2a
    assert F1b - F1a == pytest.approx(-0.5 * k * d.g / T0, rel=1e-12)


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_jacobian_vs_fd_ideal_with_k(gamma, q):
    be, rho1, h1_R, sigma1, d1, k, _ = _ideal_static_case(gamma, q)
    lnT, lnrho = stagnation_initial_guess(T0, rho1, d1)
    _jacobian_fd_check(be, h1_R, sigma1, (lnT + 0.05, lnrho - 0.1), k=k)


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_jacobian_vs_fd_virial_with_k(B, p0, n_max, q):
    be, rho1, h1_R, sigma1, d1 = _virial_setup(B, p0)
    k = (q / rho1) ** 2
    lnT, lnrho = stagnation_initial_guess(T0, rho1, d1)
    _jacobian_fd_check(be, h1_R, sigma1, (lnT + 0.05, lnrho - 0.1), k=k)


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_solve_sonic_ideal_with_approach_velocity(gamma, q):
    """Area-Mach closed form, starting from the k = 0 estimate."""
    be, rho1, h1_R, sigma1, d1, k, exact = _ideal_static_case(gamma, q)
    status, x, d, n, Fnorm = solve_sonic(
        be,
        h1_R,
        sigma1,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho1, d1),
        OPTS,
        k=k,
    )
    assert status == Status.OK
    assert Fnorm < OPTS.tol_F
    assert math.exp(x[0]) == pytest.approx(exact['T_star'], rel=1e-12)
    assert math.exp(x[1]) == pytest.approx(exact['rho_star'], rel=1e-12)
    # C* at the exact stagnation state is the ideal value, whatever q is
    c_star = critical_flow_function(R, exact['p0'], exact['T0'], d.g)
    assert c_star == pytest.approx(_ideal_cstar(gamma), rel=1e-12)


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_solve_sonic_virial_with_k_converges_quadratically(B, p0, n_max, q):
    """Exact k terms in the Jacobian: few steps from the k = 0 guess."""
    be, rho1, h1_R, sigma1, d1 = _virial_setup(B, p0)
    status, _, _, n, _ = solve_sonic(
        be,
        h1_R,
        sigma1,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho1, d1),
        OPTS,
        k=(q / rho1) ** 2,
    )
    assert status == Status.OK
    assert n <= 5


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_solve_sonic_ideal_with_k_converges_quadratically(gamma, q):
    be, rho1, h1_R, sigma1, d1, k, _ = _ideal_static_case(gamma, q)
    status, _, _, n, _ = solve_sonic(
        be,
        h1_R,
        sigma1,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho1, d1),
        OPTS,
        k=k,
    )
    assert status == Status.OK
    assert n <= 3


def _stagnation_from_h(backend, T1, rho1, h0_R, sigma1):
    """(T0, rho0) on the isentrope sigma1 with T H = h0_R, by bisection."""

    def excess(T):
        rho = _rho_on_isentrope(backend, T, sigma1, rho1)
        d, _ = _derived_at(backend, (math.log(T), math.log(rho)))
        return T * d.H - h0_R

    lo, hi = T1, 1.5 * T1
    assert excess(lo) < 0.0 < excess(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if excess(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    T = 0.5 * (lo + hi)
    return T, _rho_on_isentrope(backend, T, sigma1, rho1)


@pytest.mark.parametrize('q', QS)
@pytest.mark.parametrize('B, p0, n_max', VIRIAL_CASES)
def test_solve_sonic_virial_with_k_matches_stagnation_solve(B, p0, n_max, q):
    """With k > 0 the throat is the stagnation throat of h0 = h1 + KE."""
    be, rho1, h1_R, sigma1, d1 = _virial_setup(B, p0)
    k = (q / rho1) ** 2
    status, x, d, _, _ = solve_sonic(
        be,
        h1_R,
        sigma1,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho1, d1),
        OPTS,
        k=k,
    )
    assert status == Status.OK
    h0_R = h1_R + 0.5 * k * d.g  # approach kinetic energy, actual flow
    T0_k, rho0_k = _stagnation_from_h(be, T0, rho1, h0_R, sigma1)
    assert T0_k > T0
    d0_k, _ = _derived_at(be, (math.log(T0_k), math.log(rho0_k)))
    p0_k = rho0_k * R * T0_k * d0_k.Z
    _, _, d0_k = _stagnation(be, p0_k, T0_k, rho0_k)
    status, x_ref, d_ref, _, _ = solve_sonic(
        be,
        h0_R,
        sigma1,
        PURE,
        T0_k,
        stagnation_initial_guess(T0_k, rho0_k, d0_k),
        OPTS,
    )
    assert status == Status.OK
    assert x[0] == pytest.approx(x_ref[0], abs=1e-11)
    assert x[1] == pytest.approx(x_ref[1], abs=1e-11)
    c_star = critical_flow_function(R, p0_k, T0_k, d.g)
    c_brute = _brute_force_cstar(be, p0_k, T0_k, rho0_k, h0_R, sigma1)
    assert c_star == pytest.approx(c_brute, rel=REL_BRUTE)


# ---------------------------------------------------------------------------
# sonic_response: implicit-function step, checked by finite differences
# ---------------------------------------------------------------------------

TIGHT = dataclasses.replace(OPTS, tol_F=1e-14, max_iter=100)
REL_RESP = 1e-6  # central differences on converged solves


def _lng_star(backend, h1_R, sigma1, x0, k):
    status, _, d, _, _ = solve_sonic(
        backend, h1_R, sigma1, PURE, T0, x0, TIGHT, k=k
    )
    assert status == Status.OK
    return math.log(d.g)


def _response_cases():
    cases = []
    for gamma in GAMMAS:
        cases.append(('ideal', gamma, 0.25))
    for B, p0, _ in VIRIAL_CASES:
        for q in (0.0, 0.25, 0.5):
            cases.append(('virial', (B, p0), q))
    return cases


def _response_setup(kind, params, q):
    if kind == 'ideal':
        be = _ideal(params)
        rho1 = P0 / (R * T0)
        h1_R, sigma1, d1 = _stagnation(be, P0, T0, rho1)
    else:
        be, rho1, h1_R, sigma1, d1 = _virial_setup(*params)
    k = (q / rho1) ** 2
    x0 = stagnation_initial_guess(T0, rho1, d1)
    status, x, d, _, _ = solve_sonic(
        be, h1_R, sigma1, PURE, T0, x0, TIGHT, k=k
    )
    assert status == Status.OK
    J = jacobian(d, math.exp(x[0]), T0, k=k)
    return be, h1_R, sigma1, x, d, J, k


def _check_fd(analytic, plus, minus, h):
    fd = (plus - minus) / (2.0 * h)
    assert abs(analytic - fd) <= REL_RESP * max(1.0, abs(fd))


@pytest.mark.parametrize('kind, params, q', _response_cases())
def test_sonic_response_entropy_direction(kind, params, q):
    be, h1_R, sigma1, x, d, J, k = _response_setup(kind, params, q)
    status, dlng = sonic_response(J, d, T0, 0.0, 1.0, k=k)
    assert status == Status.OK
    h = 1e-5
    _check_fd(
        dlng,
        _lng_star(be, h1_R, sigma1 + h, x, k),
        _lng_star(be, h1_R, sigma1 - h, x, k),
        h,
    )


@pytest.mark.parametrize('kind, params, q', _response_cases())
def test_sonic_response_enthalpy_direction(kind, params, q):
    be, h1_R, sigma1, x, d, J, k = _response_setup(kind, params, q)
    status, dlng = sonic_response(J, d, T0, 1.0, 0.0, k=k)
    assert status == Status.OK
    h = 1e-3  # K, in h_ref / R
    _check_fd(
        dlng,
        _lng_star(be, h1_R + h, sigma1, x, k),
        _lng_star(be, h1_R - h, sigma1, x, k),
        h,
    )


@pytest.mark.parametrize(
    'kind, params, q', [c for c in _response_cases() if c[2] > 0.0]
)
def test_sonic_response_k_direction(kind, params, q):
    be, h1_R, sigma1, x, d, J, k = _response_setup(kind, params, q)
    status, dlng = sonic_response(J, d, T0, 0.0, 0.0, k=k, dlnk=1.0)
    assert status == Status.OK
    assert dlng != 0.0
    h = 1e-5
    _check_fd(
        dlng,
        _lng_star(be, h1_R, sigma1, x, k * math.exp(h)),
        _lng_star(be, h1_R, sigma1, x, k * math.exp(-h)),
        h,
    )


@pytest.mark.parametrize('kind, params, q', _response_cases())
def test_sonic_response_is_linear(kind, params, q):
    """A combined direction equals the weighted sum of single ones."""
    _, _, _, _, d, J, k = _response_setup(kind, params, q)
    _, a = sonic_response(J, d, T0, 0.0, 1.0, k=k)
    _, b = sonic_response(J, d, T0, 1.0, 0.0, k=k)
    _, c = sonic_response(J, d, T0, 0.0, 0.0, k=k, dlnk=1.0)
    _, combined = sonic_response(J, d, T0, -2.0, 0.3, k=k, dlnk=0.7)
    assert combined == pytest.approx(0.3 * a - 2.0 * b + 0.7 * c, rel=1e-12)


def test_sonic_response_k_zero_ignores_dlnk():
    _, _, _, _, d, J, _ = _response_setup('virial', (5.0e-5, 5.0e6), 0.0)
    assert sonic_response(J, d, T0, 1.5, 0.4) == sonic_response(
        J, d, T0, 1.5, 0.4, k=0.0, dlnk=3.0
    )


def test_sonic_response_singular_jacobian():
    _, _, _, _, d, _, _ = _response_setup('ideal', 1.4, 0.25)
    status, dlng = sonic_response((1.0, 2.0, 2.0, 4.0), d, T0, 0.0, 1.0)
    assert status == Status.SINGULAR_JACOBIAN
    assert math.isnan(dlng)


# ---------------------------------------------------------------------------
# reference_response: how a state fixed by (p, T) moves with p and T
# ---------------------------------------------------------------------------
# reference_response(d_ref, T_ref, dlnp, dlnT) -> (dlnrho, dh_R, dsigma):
# the changes in ln rho, h/R (K), and s/R for relative changes in p and T.
# Checked against finite differences of state_from_pT, which fixes the
# state from (p, T) exactly as the mode solvers do.

DIRECTIONS = [(1.0, 0.0), (0.0, 1.0), (0.3, -0.7)]
REL_REF_FD = 1e-7


def _state_at(backend, p, T):
    """(ln rho, h/R, sigma, d) of the state fixed by (p, T)."""
    R_eos = backend.constants().R
    status, rho, d, _ = state_from_pT(backend, R_eos, p, T, PURE, TIGHT)
    assert status == Status.OK
    return math.log(rho), T * d.H, d.S, d


def _ref_cases():
    """Ideal and virial gases, plus CoolProp fluids.

    Both toys have D_tau H = 0 (their H depends on T only through c_v, a
    constant), so only the CoolProp cases check the D_tau H term.
    """
    cases = [('ideal', gamma, P0, T0) for gamma in GAMMAS]
    for B, p0, _ in VIRIAL_CASES:
        cases.append(('virial', B, p0, T0))
    cases.append(('coolprop', 'methane', 10.0e6, 300.0))
    cases.append(('coolprop', 'carbon_dioxide', 6.0e6, 320.0))
    cases.append(('coolprop', 'nitrogen', 20.0e6, 150.0))
    return cases


def _ref_backend(kind, param):
    if kind == 'ideal':
        return _ideal(param)
    if kind == 'virial':
        return _virial_setup(param, P0)[0]
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    return CoolPropBackend(param)


@pytest.mark.parametrize('dlnp, dlnT', DIRECTIONS)
@pytest.mark.parametrize('kind, param, p, T', _ref_cases())
def test_reference_response_vs_fd(kind, param, p, T, dlnp, dlnT):
    be = _ref_backend(kind, param)
    _, _, _, d = _state_at(be, p, T)
    analytic = reference_response(d, T, dlnp, dlnT)
    h = 1e-5
    plus = _state_at(be, p * math.exp(h * dlnp), T * math.exp(h * dlnT))
    minus = _state_at(be, p * math.exp(-h * dlnp), T * math.exp(-h * dlnT))
    for i, name in enumerate(('dlnrho', 'dh_R', 'dsigma')):
        fd = (plus[i] - minus[i]) / (2.0 * h)
        scale = max(1.0, abs(fd), abs(plus[i]) * h)
        assert abs(analytic[i] - fd) <= REL_REF_FD * scale, name


@pytest.mark.parametrize('gamma', GAMMAS)
def test_reference_response_ideal_closed_form(gamma):
    """Ideal gas: rho = p / (R T), s/R = c_v/R ln T - ln rho + const, and
    h/R = (c_p / R) T + const, with c_p / R = C + 1."""
    be = _ideal(gamma)
    _, _, _, d = _state_at(be, P0, T0)
    for dlnp, dlnT in DIRECTIONS:
        dlnrho, dh_R, dsigma = reference_response(d, T0, dlnp, dlnT)
        assert dlnrho == pytest.approx(dlnp - dlnT, rel=1e-14, abs=1e-15)
        assert dsigma == pytest.approx(
            d.C * dlnT - dlnrho, rel=1e-13, abs=1e-14
        )
        assert dh_R == pytest.approx(
            (d.C + 1.0) * T0 * dlnT, rel=1e-13, abs=1e-12
        )


@pytest.mark.parametrize('kind, param, p, T', _ref_cases())
def test_reference_response_is_linear(kind, param, p, T):
    be = _ref_backend(kind, param)
    _, _, _, d = _state_at(be, p, T)
    rp = reference_response(d, T, 1.0, 0.0)
    rT = reference_response(d, T, 0.0, 1.0)
    rc = reference_response(d, T, 0.3, -0.7)
    for i in range(3):
        assert rc[i] == pytest.approx(
            0.3 * rp[i] - 0.7 * rT[i], rel=1e-12, abs=1e-12
        )


def test_reference_response_zero_change():
    be = _ideal(1.4)
    _, _, _, d = _state_at(be, P0, T0)
    assert reference_response(d, T0, 0.0, 0.0) == (0.0, 0.0, 0.0)


def test_reference_response_pressure_alone_keeps_temperature():
    """At fixed T, only the density changes, so dsigma = -B d ln rho."""
    be, _, _, _, _ = _virial_setup(5.0e-5, 20.0e6)
    _, _, _, d = _state_at(be, 20.0e6, T0)
    dlnrho, _, dsigma = reference_response(d, T0, 1.0, 0.0)
    assert dlnrho == pytest.approx(d.Z / d.Q, rel=1e-14)
    assert dsigma == pytest.approx(-d.B * dlnrho, rel=1e-14)


def test_reference_response_returns_floats():
    be = _ideal(1.4)
    _, _, _, d = _state_at(be, P0, T0)
    out = reference_response(d, T0, 1.0, 0.0)
    assert isinstance(out, tuple)
    assert len(out) == 3
    assert all(type(v) is float for v in out)
