"""Tests for stagnation.run, the full stagnation-input pipeline.

run(backend, inp, z, opts, guess=None, *, meter=None) -> Result. Contract
tested here:

- Inputs (p0, T0), mode, check level and provenance are always recorded,
  whatever the outcome.
- Non-finite or non-positive inputs give INVALID_INPUT at every check level.
- With the EOS_RANGE flag (part of Checks.BASIC), the stagnation and
  throat states are checked against the EOS limits. A stagnation state out
  of range stops the solve;
  a throat state out of range is flagged OUT_OF_RANGE but its computed
  values are kept, because the equations were solved.
- Any solve failure (stagnation density or sonic state) gives that status
  and NaN for every computed state property. iterations and residual_norm
  still report how far the solve got.
- guess is a physical (T*, rho*) pair in K and kg/m^3. A non-finite or
  non-positive guess gives INVALID_INPUT.
- message adds what status cannot say. Every non-OK result has a
  non-empty message (where and why it failed). An OK result has an empty
  message unless there is something to note. The wording is not tested.
- Sensitivities are computed only when requested; see
  test_sensitivities.py.
- The meter (d, D, beta, Cd) is recorded; without one, d and D are NaN,
  beta is 0, and Cd is 1. It does not affect the throat state or C* for
  stagnation inputs; it sets mdot = Cd (pi d^2 / 4) G*, NaN without a meter.
  The station 1 fields (p1, T1, rho1, rho1_molar, a1, u1, Ma1) stay NaN.
- Nothing raises for physical failures.

References: the ideal gas (closed form), and the constant-virial toy,
compared with the separately tested kernel pipeline and with exact
identities for that equation of state.
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.groups import derived
from chokedflow.inputs import Meter, Mode, StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers.sonic import (
    critical_flow_function,
    solve_sonic,
    stagnation_initial_guess,
)
from chokedflow.solvers.stagnation import run
from chokedflow.status import Checks, Status
from toy_backends import (
    FailingBackend,
    LimitedBackend,
    NaNGroupBackend,
    VirialBackend,
)

PURE = (1.0,)
R = R_UNIVERSAL
M = 0.028
OPTS = SolverOptions()
OPTS_NONE = dataclasses.replace(OPTS, checks=Checks.NONE)
# Presets and single flags; iterating Checks itself yields only single flags
CHECK_SETTINGS = [
    Checks.NONE,
    Checks.EOS_RANGE,
    Checks.COMPRESSED_LIQUID,
    Checks.SATURATION,
    Checks.BASIC,
    Checks.FULL,
]
OPTS_BASIC = dataclasses.replace(OPTS, checks=Checks.BASIC)

GAMMAS = [1.3, 1.4, 5.0 / 3.0]
STATES = [(1.0e5, 300.0), (5.0e6, 300.0), (2.0e7, 800.0)]

# (B [m^3/mol], p0 [Pa]) for the constant-virial toy, T0 = 300 K
VIRIAL_CASES = [(5.0e-5, 5.0e6), (5.0e-5, 20.0e6), (-1.0e-4, 3.0e6)]
T0_VIRIAL = 300.0

REL = 1e-13  # closed-form and identity comparisons
REL_PIPE = 1e-12  # run vs. the kernel pipeline called by hand

# Every state property that must be NaN when the solve fails
STATE_FIELDS = [
    'rho0',
    'rho0_molar',
    'T_star',
    'rho_star',
    'rho_star_molar',
    'p_star',
    'a_star',
    'G_star',
    'C_star',
]
THROAT_FIELDS = STATE_FIELDS[2:]


def _ideal(gamma, M=M):
    return IdealGasBackend('nitrogen', M=M, gamma=gamma)


def _closed_form(gamma, p0, T0):
    """Ideal-gas throat state in closed form."""
    rho0 = p0 / (R * T0)
    T = 2.0 * T0 / (gamma + 1.0)
    rho = rho0 * (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0))
    a = math.sqrt(gamma * R * T / M)
    c_star = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )
    return {
        'rho0': rho0 * M,
        'rho0_molar': rho0,
        'T_star': T,
        'rho_star': rho * M,
        'rho_star_molar': rho,
        'p_star': rho * R * T,
        'a_star': a,
        'G_star': rho * M * a,
        'C_star': c_star,
    }


def _assert_failed(res, status=None):
    assert not res.ok
    if status is not None:
        assert res.status == status
    else:
        assert res.status != Status.OK
    for name in STATE_FIELDS:
        assert math.isnan(getattr(res, name)), name


# ---------------------------------------------------------------------------
# Ideal gas: every state property against the closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('gamma', GAMMAS)
@pytest.mark.parametrize('p0, T0', STATES)
def test_ideal_state_closed_form(gamma, p0, T0):
    res = run(_ideal(gamma), StagnationInput(p0, T0), PURE, OPTS)
    assert res.status == Status.OK
    for name, expected in _closed_form(gamma, p0, T0).items():
        assert getattr(res, name) == pytest.approx(expected, rel=REL), name


@pytest.mark.parametrize('gamma', GAMMAS)
def test_ideal_converges_without_steps(gamma):
    """The ideal-gas initial guess is the exact solution."""
    res = run(_ideal(gamma), StagnationInput(5.0e6, 300.0), PURE, OPTS)
    assert res.status == Status.OK
    assert res.iterations == 0
    assert res.residual_norm < OPTS.tol_F


def test_result_type_and_ok():
    res = run(_ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS)
    assert isinstance(res, Result)
    assert res.ok


# ---------------------------------------------------------------------------
# Recorded inputs, mode, checks and provenance
# ---------------------------------------------------------------------------


def test_inputs_and_mode_recorded():
    res = run(_ideal(1.4), StagnationInput(4.0e6, 290.0), PURE, OPTS)
    assert res.p0 == 4.0e6
    assert res.T0 == 290.0
    assert res.mode == Mode.STAGNATION


@pytest.mark.parametrize('level', CHECK_SETTINGS)
def test_check_level_recorded(level):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StagnationInput(4.0e6, 290.0), PURE, opts)
    assert res.checks == level


def test_provenance_recorded():
    be = _ideal(1.4)
    res = run(be, StagnationInput(4.0e6, 290.0), PURE, OPTS)
    assert res.backend == be.name
    assert res.backend_version == be.version
    assert res.fluid_id == 'nitrogen'


def test_inputs_and_provenance_recorded_on_failure():
    be = FailingBackend()
    res = run(be, StagnationInput(4.0e6, 290.0), PURE, OPTS)
    assert not res.ok
    assert (res.p0, res.T0) == (4.0e6, 290.0)
    assert res.mode == Mode.STAGNATION
    assert res.backend == be.name
    assert res.backend_version == be.version
    assert res.fluid_id == be.fluid_id


def test_not_yet_computed_fields_stay_nan():
    """Saturation margin and sensitivities are not computed by default."""
    res = run(_ideal(1.4), StagnationInput(4.0e6, 290.0), PURE, OPTS)
    assert math.isnan(res.sat_margin_K)
    assert math.isnan(res.dlnCstar_dlnp0)
    assert math.isnan(res.dlnCstar_dlnT0)


# ---------------------------------------------------------------------------
# Non-ideal toy: run agrees with the kernel pipeline and with exact identities
# ---------------------------------------------------------------------------


def _pipeline(be, p0, T0):
    """Kernel pipeline by hand: exact rho0, then solve_sonic."""
    rho0 = be.exact_rho(p0, T0)
    status, Lr, L0 = be.eval_groups(T0, rho0, PURE)
    assert status == Status.OK
    d0 = derived(Lr, L0, T0, rho0)
    status, x, d, _, _ = solve_sonic(
        be,
        T0 * d0.H,
        d0.S,
        PURE,
        T0,
        stagnation_initial_guess(T0, rho0, d0),
        OPTS,
    )
    assert status == Status.OK
    return rho0, math.exp(x[0]), math.exp(x[1]), d


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_virial_matches_pipeline(B, p0):
    be = VirialBackend(B)
    res = run(be, StagnationInput(p0, T0_VIRIAL), PURE, OPTS)
    assert res.status == Status.OK
    rho0, T, rho, d = _pipeline(be, p0, T0_VIRIAL)
    assert res.rho0_molar == pytest.approx(rho0, rel=1e-11)
    assert res.T_star == pytest.approx(T, rel=REL_PIPE)
    assert res.rho_star_molar == pytest.approx(rho, rel=REL_PIPE)
    assert res.C_star == pytest.approx(
        critical_flow_function(R, p0, T0_VIRIAL, d.g), rel=REL_PIPE
    )


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_virial_throat_identities(B, p0):
    """Throat properties obey the virial EOS exactly at the reported state.

    Z = 1 + B rho, Q = 1 + 2 B rho, B_grp = 1 + B rho, C = 1/(gamma - 1),
    W = Q + B_grp^2 / C, a^2 = W R T / M.
    """
    gamma, M_toy = 1.3, 0.016  # VirialBackend defaults
    be = VirialBackend(B)
    res = run(be, StagnationInput(p0, T0_VIRIAL), PURE, OPTS)
    T, rho = res.T_star, res.rho_star_molar
    b = B * rho
    W = (1.0 + 2.0 * b) + (1.0 + b) ** 2 * (gamma - 1.0)
    a = math.sqrt(W * R * T / M_toy)
    assert res.p_star == pytest.approx(rho * R * T * (1.0 + b), rel=REL)
    assert res.a_star == pytest.approx(a, rel=REL)
    assert res.G_star == pytest.approx(rho * M_toy * a, rel=REL)


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_mass_flux_identity(B, p0):
    """G* = C* p0 sqrt(M / (R T0)): the NIST form of the ideal mass flux."""
    be = VirialBackend(B)
    res = run(be, StagnationInput(p0, T0_VIRIAL), PURE, OPTS)
    M_toy = be.constants().M
    assert res.G_star == pytest.approx(
        res.C_star * p0 * math.sqrt(M_toy / (R * T0_VIRIAL)), rel=REL
    )


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_virial_takes_newton_steps(B, p0):
    be = VirialBackend(B)
    res = run(be, StagnationInput(p0, T0_VIRIAL), PURE, OPTS)
    assert res.status == Status.OK
    assert 1 <= res.iterations <= 6
    assert res.residual_norm < OPTS.tol_F


# ---------------------------------------------------------------------------
# Warm start: guess is a physical (T*, rho*) pair
# ---------------------------------------------------------------------------


def test_warm_start_from_previous_result():
    be = VirialBackend(5.0e-5)
    inp = StagnationInput(20.0e6, T0_VIRIAL)
    cold = run(be, inp, PURE, OPTS)
    warm = run(be, inp, PURE, OPTS, guess=(cold.T_star, cold.rho_star))
    assert warm.status == Status.OK
    assert warm.iterations == 0
    assert warm.C_star == pytest.approx(cold.C_star, rel=1e-14)


def test_warm_start_from_neighbor_no_worse():
    """A neighbor's throat state is at least as good a start as the
    polytropic estimate (which is already close for the virial gas)."""
    be = VirialBackend(5.0e-5)
    prev = run(be, StagnationInput(20.0e6, T0_VIRIAL), PURE, OPTS)
    inp = StagnationInput(20.2e6, T0_VIRIAL)
    cold = run(be, inp, PURE, OPTS)
    warm = run(be, inp, PURE, OPTS, guess=(prev.T_star, prev.rho_star))
    assert warm.status == Status.OK
    assert warm.iterations <= cold.iterations
    assert warm.C_star == pytest.approx(cold.C_star, rel=REL_PIPE)


def test_poor_guess_still_converges():
    be = _ideal(1.4)
    inp = StagnationInput(5.0e6, 300.0)
    ref = _closed_form(1.4, 5.0e6, 300.0)
    res = run(
        be, inp, PURE, OPTS, guess=(1.2 * ref['T_star'], 0.7 * ref['rho_star'])
    )
    assert res.status == Status.OK
    assert res.iterations >= 1
    assert res.C_star == pytest.approx(ref['C_star'], rel=REL)


@pytest.mark.parametrize(
    'guess',
    [
        (0.0, 1000.0),
        (250.0, -1.0),
        (math.nan, 1000.0),
        (250.0, math.inf),
    ],
)
def test_invalid_guess(guess):
    res = run(_ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS, guess)
    _assert_failed(res, Status.INVALID_INPUT)


# ---------------------------------------------------------------------------
# Input guards: always on
# ---------------------------------------------------------------------------

BAD = [0.0, -1.0, math.nan, math.inf]


@pytest.mark.parametrize('level', CHECK_SETTINGS)
@pytest.mark.parametrize('bad', BAD)
def test_invalid_pressure(level, bad):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StagnationInput(bad, 300.0), PURE, opts)
    _assert_failed(res, Status.INVALID_INPUT)
    assert res.iterations == 0


@pytest.mark.parametrize('level', CHECK_SETTINGS)
@pytest.mark.parametrize('bad', BAD)
def test_invalid_temperature(level, bad):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StagnationInput(5.0e6, bad), PURE, opts)
    _assert_failed(res, Status.INVALID_INPUT)
    assert res.iterations == 0


# ---------------------------------------------------------------------------
# EOS range checks (BASIC and above only)
# ---------------------------------------------------------------------------

# LimitedBackend: T_min = 200 K, T_max = 400 K, p_max = 10 MPa, gamma = 1.4
STAG_OUT = [
    (1.0e6, 450.0),  # T0 above T_max
    (1.0e6, 180.0),  # T0 below T_min
    (2.0e7, 300.0),  # p0 above p_max
]


@pytest.mark.parametrize('p0, T0', STAG_OUT)
def test_stagnation_out_of_range_basic(p0, T0):
    res = run(LimitedBackend(), StagnationInput(p0, T0), PURE, OPTS_BASIC)
    _assert_failed(res, Status.OUT_OF_RANGE)
    assert res.iterations == 0


@pytest.mark.parametrize('p0, T0', STAG_OUT)
def test_stagnation_out_of_range_unchecked(p0, T0):
    """With checks off, the (exactly ideal) state solves normally."""
    res = run(LimitedBackend(), StagnationInput(p0, T0), PURE, OPTS_NONE)
    assert res.status == Status.OK
    assert res.C_star == pytest.approx(
        _closed_form(1.4, p0, T0)['C_star'], rel=REL
    )


def test_throat_out_of_range_basic_keeps_values():
    """T0 = 220 K gives T* = 183.3 K, below T_min = 200 K."""
    res = run(
        LimitedBackend(), StagnationInput(1.0e6, 220.0), PURE, OPTS_BASIC
    )
    assert res.status == Status.OUT_OF_RANGE
    assert not res.ok
    ref = _closed_form(1.4, 1.0e6, 220.0)
    for name in THROAT_FIELDS:
        assert getattr(res, name) == pytest.approx(ref[name], rel=REL), name


def test_throat_out_of_range_unchecked():
    res = run(LimitedBackend(), StagnationInput(1.0e6, 220.0), PURE, OPTS_NONE)
    assert res.status == Status.OK


def test_in_range_passes_basic():
    res = run(
        LimitedBackend(), StagnationInput(1.0e6, 300.0), PURE, OPTS_BASIC
    )
    assert res.status == Status.OK


# ---------------------------------------------------------------------------
# Solve failures: status passed through, state NaN, never raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('level', CHECK_SETTINGS)
def test_backend_error(level):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(FailingBackend(), StagnationInput(4.0e6, 290.0), PURE, opts)
    _assert_failed(res, Status.BACKEND_ERROR)


def test_stagnation_density_failure():
    """p0 above the virial spinodal: no stable stagnation density exists."""
    be = VirialBackend(-1.0e-4)
    p0 = 3.0 * be.p_max(T0_VIRIAL)
    res = run(be, StagnationInput(p0, T0_VIRIAL), PURE, OPTS_NONE)
    _assert_failed(res, Status.MECHANICALLY_UNSTABLE)


def test_sonic_not_converged():
    """max_iter = 0 with a poor guess: the sonic solve stops at the guess.

    The ideal gas is used so the stagnation density needs no steps and only
    the sonic solve runs out of iterations.
    """
    opts = dataclasses.replace(OPTS, max_iter=0)
    res = run(
        _ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, opts, (280.0, 1500.0)
    )
    _assert_failed(res, Status.NOT_CONVERGED)
    assert res.iterations == 0
    assert res.residual_norm >= OPTS.tol_F


@pytest.mark.parametrize('field', ['r02', 'i00', 'i10'])
def test_nan_groups_never_ok(field):
    res = run(
        NaNGroupBackend(field), StagnationInput(5.0e6, 300.0), PURE, OPTS
    )
    _assert_failed(res)


# ---------------------------------------------------------------------------
# Default message
# ---------------------------------------------------------------------------


def test_no_message_by_default():
    res = run(_ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS)
    assert res.message == ''


# ---------------------------------------------------------------------------
# Messages: every failure explains itself
# ---------------------------------------------------------------------------


def _limited_basic(p0, T0):
    return run(LimitedBackend(), StagnationInput(p0, T0), PURE, OPTS_BASIC)


FAILURES = {
    'invalid p0': lambda: run(
        _ideal(1.4), StagnationInput(-1.0, 300.0), PURE, OPTS
    ),
    'invalid T0': lambda: run(
        _ideal(1.4), StagnationInput(5.0e6, math.nan), PURE, OPTS
    ),
    'invalid guess': lambda: run(
        _ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS, (0.0, 1.0)
    ),
    'stagnation out of range': lambda: _limited_basic(1.0e6, 450.0),
    'throat out of range': lambda: _limited_basic(1.0e6, 220.0),
    'backend error': lambda: run(
        FailingBackend(), StagnationInput(4.0e6, 290.0), PURE, OPTS
    ),
    'mechanically unstable': lambda: run(
        VirialBackend(-1.0e-4),
        StagnationInput(3.0 * VirialBackend(-1.0e-4).p_max(300.0), 300.0),
        PURE,
        OPTS_NONE,
    ),
    'not converged': lambda: run(
        _ideal(1.4),
        StagnationInput(5.0e6, 300.0),
        PURE,
        dataclasses.replace(OPTS, max_iter=0),
        (280.0, 1500.0),
    ),
    'nan group r02': lambda: run(
        NaNGroupBackend('r02'), StagnationInput(5.0e6, 300.0), PURE, OPTS
    ),
    'nan group i00': lambda: run(
        NaNGroupBackend('i00'), StagnationInput(5.0e6, 300.0), PURE, OPTS
    ),
}


@pytest.mark.parametrize('case', FAILURES)
def test_failure_has_message(case):
    res = FAILURES[case]()
    assert not res.ok
    assert isinstance(res.message, str)
    assert res.message.strip() != ''


# ---------------------------------------------------------------------------
# Meter: recorded, sets mdot, and does not affect the throat state
# ---------------------------------------------------------------------------

METER = Meter(0.01, 0.02, 0.99)


def test_meter_recorded():
    res = run(
        _ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS, meter=METER
    )
    assert (res.d, res.D, res.Cd) == (METER.d, METER.D, METER.Cd)
    assert res.beta == 0.5


def test_no_meter_recorded_as_used():
    res = run(_ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS)
    assert math.isnan(res.d)
    assert math.isnan(res.D)
    assert res.beta == 0.0
    assert res.Cd == 1.0
    assert math.isnan(res.mdot)


def test_meter_recorded_on_failure():
    res = run(
        FailingBackend(),
        StagnationInput(5.0e6, 300.0),
        PURE,
        OPTS,
        meter=METER,
    )
    assert not res.ok
    assert (res.d, res.D, res.Cd) == (METER.d, METER.D, METER.Cd)
    assert math.isnan(res.mdot)


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_meter_does_not_change_throat(B, p0):
    be = VirialBackend(B)
    inp = StagnationInput(p0, T0_VIRIAL)
    with_meter = run(be, inp, PURE, OPTS, meter=METER)
    without = run(be, inp, PURE, OPTS)
    for name in STATE_FIELDS:
        assert getattr(with_meter, name) == getattr(without, name), name


@pytest.mark.parametrize('B, p0', VIRIAL_CASES)
def test_mass_flow(B, p0):
    res = run(
        VirialBackend(B),
        StagnationInput(p0, T0_VIRIAL),
        PURE,
        OPTS,
        meter=METER,
    )
    A_star = 0.25 * math.pi * METER.d**2
    assert res.mdot == pytest.approx(METER.Cd * A_star * res.G_star, rel=REL)


def test_station1_fields_stay_nan():
    res = run(
        _ideal(1.4), StagnationInput(5.0e6, 300.0), PURE, OPTS, meter=METER
    )
    for name in ('p1', 'T1', 'rho1', 'rho1_molar', 'a1', 'u1', 'Ma1'):
        assert math.isnan(getattr(res, name)), name
