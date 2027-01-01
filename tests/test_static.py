"""Tests for static.run, the static-input pipeline (p1, T1 at station 1).

run(backend, inp, z, opts, guess=None, *, meter=None) -> Result. The
upstream static state is measured in a pipe of diameter D feeding a throat
of diameter d, so the gas approaches with velocity u1. Contract tested here:

- Inputs (p1, T1), the meter (d, D, beta = d/D, Cd), mode, check level, and
  provenance are recorded on every result. Without a meter, d and D are
  NaN, beta is 0, and Cd is 1: the values the solve used.
- Guards (INVALID_INPUT at every check level): p1 and T1 finite and
  positive; guess finite and positive; d finite and positive with d < D
  (D may be inf); Cd finite and positive (not capped at 1); and
  Cd beta^2 < 1, without which no subsonic inlet state exists.
- The approach velocity comes from continuity with the actual mass flow,
  rho1 u1 = Cd beta^2 rho* a*. Station 1 also records its sound speed
  a1 = sqrt(W1 R T1 / M) and Mach number Ma1 = u1 / a1, exact on the
  converged solution (not the polytropic estimate). The stagnation state
  (p0, T0, rho0) follows from h0 = h1 + M u1^2 / 2 and s0 = s1, and C* is
  defined on it, so C* means the same in every mode.
- Identity: the throat state and C* equal those of a stagnation solve at
  the derived (p0, T0). With beta = 0 (or no meter) the result equals a
  stagnation solve at (p1, T1).
- mdot = Cd (pi d^2 / 4) G*, NaN without a meter.
- Checks (the flags in opts.checks; all of them in Checks.BASIC): station 1
  is checked first (EOS range, compressed liquid, and saturation) and a
  failure stops before solving; the throat is checked next and a failure
  is flagged with the values kept; the derived stagnation state gets the
  EOS range and compressed-liquid checks only, also flagged. The first
  failure sets the status; sat_margin_K is the throat margin, or the
  station 1 margin if the solve stopped there.
- Sensitivities (opts.sensitivities): d ln mdot / d ln of p1, T1, Cd, d,
  and D. The C* sensitivities and the stagnation-input mdot sensitivities
  stay NaN. They are computed without a meter too, since none of them
  depends on the value of d.
- Any solve failure leaves every computed state property NaN; nothing
  raises for physical failures.

References: the ideal gas (isentropic area-Mach relation with area ratio
Cd beta^2, in closed form), the constant-virial toy and CoolProp (identity
with the stagnation solve, and finite differences), and an independent
CoolProp-only brute-force solve (_brute_force_static in test_coolprop.py).
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.groups import derived
from chokedflow.inputs import Meter, Mode, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation
from chokedflow.solvers.static import run
from chokedflow.status import Checks, Status
from toy_backends import (
    FailingBackend,
    LimitedBackend,
    SaturatingBackend,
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
OPTS_SENS = dataclasses.replace(OPTS, sensitivities=True)
TIGHT = dataclasses.replace(OPTS, tol_F=1e-14, max_iter=100)

GAMMAS = [1.3, 1.4, 5.0 / 3.0]
P1, T1 = 5.0e6, 300.0
D_THROAT = 0.01  # m

# Meters (d, D, Cd): beta 0.3, 0.5, and 0.7, with Cd = 1 and Cd < 1
METERS = [
    Meter(D_THROAT, D_THROAT / 0.3, 1.0),
    Meter(D_THROAT, D_THROAT / 0.5, 1.0),
    Meter(D_THROAT, D_THROAT / 0.5, 0.99),
    Meter(D_THROAT, D_THROAT / 0.7, 0.97),
]
METER_IDS = [f'beta{m.beta:.1f}-Cd{m.Cd}' for m in METERS]

# (B [m^3/mol], p1 [Pa]) for the constant-virial toy, T1 = 300 K
VIRIAL_CASES = [(5.0e-5, 5.0e6), (5.0e-5, 20.0e6), (-1.0e-4, 3.0e6)]

REL = 1e-12  # closed forms and identities
REL_FD = 1e-6  # central finite differences of converged solves
REL_U1_BRUTE = 1e-7  # u1 vs brute force: see test_coolprop_matches_brute_force

# Every state property that must be NaN when the solve fails
STATE_FIELDS = [
    'p0',
    'T0',
    'rho0',
    'rho0_molar',
    'rho1',
    'rho1_molar',
    'a1',
    'u1',
    'Ma1',
    'T_star',
    'rho_star',
    'rho_star_molar',
    'p_star',
    'a_star',
    'G_star',
    'mdot',
    'C_star',
]
MDOT_SENS_STATIC = [
    'dlnmdot_dlnp1',
    'dlnmdot_dlnT1',
    'dlnmdot_dlnCd',
    'dlnmdot_dlnd',
    'dlnmdot_dlnD',
]
SENS_NAN_IN_STATIC = [
    'dlnCstar_dlnp0',
    'dlnCstar_dlnT0',
    'dlnmdot_dlnp0',
    'dlnmdot_dlnT0',
]


def _ideal(gamma, M=M):
    return IdealGasBackend('nitrogen', M=M, gamma=gamma)


def _area_ratio(gamma, mach):
    """Isentropic A / A* at Mach number mach."""
    e = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    t = 2.0 / (gamma + 1.0) * (1.0 + 0.5 * (gamma - 1.0) * mach**2)
    return t**e / mach


def _subsonic_mach(gamma, q):
    """Subsonic Mach number with A / A* = 1 / q, by plain bisection."""
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _area_ratio(gamma, mid) > 1.0 / q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _closed_form(gamma, p1, T1, meter):
    """Ideal-gas static-input solution in closed form."""
    q = meter.Cd * meter.beta**2
    Ma1 = _subsonic_mach(gamma, q)
    T0 = T1 * (1.0 + 0.5 * (gamma - 1.0) * Ma1**2)
    p0 = p1 * (T0 / T1) ** (gamma / (gamma - 1.0))
    rho1 = p1 / (R * T1)
    rho0 = p0 / (R * T0)
    T = 2.0 * T0 / (gamma + 1.0)
    rho = rho0 * (2.0 / (gamma + 1.0)) ** (1.0 / (gamma - 1.0))
    a = math.sqrt(gamma * R * T / M)
    G = rho * M * a
    c_star = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )
    return {
        'p0': p0,
        'T0': T0,
        'rho0': rho0 * M,
        'rho0_molar': rho0,
        'rho1': rho1 * M,
        'rho1_molar': rho1,
        'a1': math.sqrt(gamma * R * T1 / M),
        'u1': Ma1 * math.sqrt(gamma * R * T1 / M),
        'Ma1': Ma1,
        'T_star': T,
        'rho_star': rho * M,
        'rho_star_molar': rho,
        'p_star': rho * R * T,
        'a_star': a,
        'G_star': G,
        'mdot': meter.Cd * 0.25 * math.pi * meter.d**2 * G,
        'C_star': c_star,
    }


def _assert_failed(res, status=None):
    assert not res.ok
    if status is not None:
        assert res.status == status
    else:
        assert res.status != Status.OK
    assert res.message != ''
    for name in STATE_FIELDS:
        assert math.isnan(getattr(res, name)), name


def _virial(B):
    return VirialBackend(B)


# ---------------------------------------------------------------------------
# Ideal gas: every state property against the closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_ideal_closed_form(gamma, meter):
    res = run(_ideal(gamma), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    exact = _closed_form(gamma, P1, T1, meter)
    for name, value in exact.items():
        assert getattr(res, name) == pytest.approx(value, rel=REL), name


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_ideal_c_star_independent_of_meter(gamma, meter):
    """C* is defined on the derived stagnation state, so beta drops out."""
    res = run(_ideal(gamma), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    ref = stagnation.run(_ideal(gamma), StagnationInput(P1, T1), PURE, OPTS)
    assert res.C_star == pytest.approx(ref.C_star, rel=REL)


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_ideal_starting_estimate_is_the_solution(gamma, meter):
    """For an ideal gas the area-Mach estimate is exact (up to rounding).

    Starting from the beta = 0 estimate instead takes 2 or 3 steps.
    """
    res = run(_ideal(gamma), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    assert res.iterations <= 1


def test_ideal_stagnation_above_static():
    meter = METERS[2]
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.p0 > P1
    assert res.T0 > T1
    assert res.u1 > 0.0


# ---------------------------------------------------------------------------
# Reduction to the stagnation solve: beta = 0 and no meter
# ---------------------------------------------------------------------------

COMPARED = [
    'T_star',
    'rho_star',
    'p_star',
    'a_star',
    'G_star',
    'C_star',
]


@pytest.mark.parametrize(
    'meter',
    [None, Meter(D_THROAT), Meter(D_THROAT, math.inf, 0.98)],
    ids=['no-meter', 'D-inf', 'D-inf-Cd0.98'],
)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_beta_zero_equals_stagnation_solve(B, p1, meter):
    be = _virial(B)
    res = run(be, StaticInput(p1, T1), PURE, OPTS, meter=meter)
    ref = stagnation.run(be, StagnationInput(p1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    assert res.u1 == 0.0
    assert res.p0 == pytest.approx(p1, rel=REL)
    assert res.T0 == pytest.approx(T1, rel=REL)
    for name in COMPARED:
        assert getattr(res, name) == pytest.approx(
            getattr(ref, name), rel=REL
        ), name


# ---------------------------------------------------------------------------
# Identity: the throat is the stagnation throat of the derived (p0, T0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_virial_matches_stagnation_solve_at_derived_state(B, p1, meter):
    be = _virial(B)
    res = run(be, StaticInput(p1, T1), PURE, TIGHT, meter=meter)
    assert res.status == Status.OK
    assert res.p0 > p1
    ref = stagnation.run(
        be, StagnationInput(res.p0, res.T0), PURE, TIGHT, meter=meter
    )
    assert ref.status == Status.OK
    for name in [*COMPARED, 'rho0', 'mdot']:
        assert getattr(res, name) == pytest.approx(
            getattr(ref, name), rel=1e-11
        ), name


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_virial_continuity(B, p1, meter):
    """rho1 u1 A1 = Cd rho* a* A*, on the molar and the mass basis."""
    be = _virial(B)
    res = run(be, StaticInput(p1, T1), PURE, OPTS, meter=meter)
    M_be = be.constants().M
    A_star = 0.25 * math.pi * meter.d**2
    A1 = 0.25 * math.pi * meter.D**2
    assert res.rho1_molar * M_be * res.u1 * A1 == pytest.approx(
        res.mdot, rel=REL
    )
    assert res.mdot == pytest.approx(
        meter.Cd * A_star * res.rho_star_molar * M_be * res.a_star, rel=REL
    )
    # the mass densities give the same mass flow directly
    assert res.rho1 * res.u1 * A1 == pytest.approx(res.mdot, rel=REL)


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_virial_station1_sound_speed_and_mach(B, p1, meter):
    """a1 = sqrt(W1 R T1 / M) at the station 1 state, and Ma1 = u1 / a1."""
    be = _virial(B)
    res = run(be, StaticInput(p1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    c = be.constants()
    status, Lr, L0 = be.eval_groups(T1, res.rho1_molar, PURE)
    assert status == Status.OK
    d1 = derived(Lr, L0, T1, res.rho1_molar)
    assert res.a1 == pytest.approx(math.sqrt(d1.W * c.R * T1 / c.M), rel=REL)
    assert res.Ma1 == pytest.approx(res.u1 / res.a1, rel=REL)
    assert 0.0 < res.Ma1 < 1.0


@pytest.mark.parametrize('meter', [None, Meter(d=0.01, D=math.inf)],
                         ids=['no-meter', 'D-inf'])  # fmt: skip
def test_beta_zero_station1_at_rest(meter):
    """With beta = 0 the gas is at rest at station 1: u1 = Ma1 = 0."""
    res = run(_virial(5.0e-5), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    assert res.u1 == 0.0
    assert res.Ma1 == 0.0
    assert 0.0 < res.a1 < math.inf


def test_ideal_station1_mach_solves_area_mach_relation():
    """For an ideal gas, Ma1 is the subsonic root of A1 / (Cd A*) = f(Ma1)."""
    meter = METERS[-1]
    gamma = 1.4
    res = run(_ideal(gamma), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    q = meter.Cd * meter.beta**2
    assert _area_ratio(gamma, res.Ma1) == pytest.approx(1.0 / q, rel=1e-10)


def test_coolprop_station1_sound_speed_matches_flash():
    """a1 equals CoolProp's speed of sound at (p1, T1)."""
    pytest.importorskip('CoolProp')
    import CoolProp.CoolProp as CP

    from chokedflow.backends.coolprop import CoolPropBackend

    meter = METERS[-1]
    res = run(
        CoolPropBackend('nitrogen'), StaticInput(P1, T1), PURE, OPTS,
        meter=meter,
    )  # fmt: skip
    assert res.status == Status.OK
    state = CP.AbstractState('HEOS', 'Nitrogen')
    state.update(CP.PT_INPUTS, P1, T1)
    assert res.a1 == pytest.approx(state.speed_sound(), rel=1e-9)
    assert res.Ma1 == pytest.approx(res.u1 / state.speed_sound(), rel=1e-9)


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_virial_converges_quadratically(B, p1, meter):
    res = run(_virial(B), StaticInput(p1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK
    assert 1 <= res.iterations <= 6


# ---------------------------------------------------------------------------
# Recording: inputs, meter, mode, check level, and provenance
# ---------------------------------------------------------------------------


def test_result_type_and_mode():
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS)
    assert isinstance(res, Result)
    assert res.ok
    assert res.mode == Mode.STATIC


def test_inputs_and_meter_recorded():
    meter = METERS[2]
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert (res.p1, res.T1) == (P1, T1)
    assert (res.d, res.D, res.Cd) == (meter.d, meter.D, meter.Cd)
    assert res.beta == meter.d / meter.D


def test_no_meter_recorded_as_used():
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS)
    assert math.isnan(res.d)
    assert math.isnan(res.D)
    assert res.beta == 0.0
    assert res.Cd == 1.0
    assert math.isnan(res.mdot)
    assert res.u1 == 0.0


@pytest.mark.parametrize('level', CHECK_SETTINGS)
def test_check_level_recorded(level):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, opts)
    assert res.checks == level


def test_provenance_recorded():
    be = _ideal(1.4)
    res = run(be, StaticInput(P1, T1), PURE, OPTS)
    assert res.backend == be.name
    assert res.backend_version == be.version
    assert res.fluid_id == be.fluid_id


def test_inputs_and_provenance_recorded_on_failure():
    meter = METERS[1]
    res = run(FailingBackend(), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    _assert_failed(res)
    assert (res.p1, res.T1) == (P1, T1)
    assert (res.d, res.D, res.Cd) == (meter.d, meter.D, meter.Cd)
    assert res.mode == Mode.STATIC
    assert res.backend == FailingBackend.name


def test_clean_success_has_empty_message():
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=METERS[1])
    assert res.message == ''


# ---------------------------------------------------------------------------
# Input guards
# ---------------------------------------------------------------------------

BAD = [0.0, -1.0, math.nan, math.inf]


@pytest.mark.parametrize('level', CHECK_SETTINGS)
@pytest.mark.parametrize('bad', BAD)
def test_invalid_pressure(level, bad):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StaticInput(bad, T1), PURE, opts)
    _assert_failed(res, Status.INVALID_INPUT)


@pytest.mark.parametrize('level', CHECK_SETTINGS)
@pytest.mark.parametrize('bad', BAD)
def test_invalid_temperature(level, bad):
    opts = dataclasses.replace(OPTS, checks=level)
    res = run(_ideal(1.4), StaticInput(P1, bad), PURE, opts)
    _assert_failed(res, Status.INVALID_INPUT)


@pytest.mark.parametrize(
    'guess',
    [(0.0, 100.0), (250.0, -1.0), (math.nan, 100.0), (250.0, math.inf)],
)
def test_invalid_guess(guess):
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, guess)
    _assert_failed(res, Status.INVALID_INPUT)


@pytest.mark.parametrize(
    'meter',
    [
        Meter(0.0, 0.02),
        Meter(-0.01, 0.02),
        Meter(math.nan, 0.02),
        Meter(math.inf, 0.02),
        Meter(0.01, 0.01),  # beta = 1
        Meter(0.02, 0.01),  # beta > 1
        Meter(0.01, math.nan),
        Meter(0.01, 0.0),
        Meter(0.01, -0.02),
        Meter(0.01, 0.02, 0.0),
        Meter(0.01, 0.02, -0.99),
        Meter(0.01, 0.02, math.nan),
        Meter(0.01, 0.02, math.inf),
    ],
)
def test_invalid_meter(meter):
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    _assert_failed(res, Status.INVALID_INPUT)


def test_cd_above_one_allowed():
    """Cd is not capped at 1: calibrations can exceed it slightly."""
    meter = Meter(D_THROAT, D_THROAT / 0.5, 1.003)
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OK


@pytest.mark.parametrize(
    'meter',
    [Meter(0.009, 0.01, 1.25), Meter(0.0099, 0.01, 1.03)],  # q >= 1
)
def test_no_subsonic_inlet_state(meter):
    assert meter.Cd * meter.beta**2 >= 1.0
    res = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    _assert_failed(res, Status.INVALID_INPUT)


# ---------------------------------------------------------------------------
# Checks: station 1 stops, throat and derived stagnation state are flagged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'p1, T1_',
    [(5.0e6, 150.0), (5.0e6, 450.0), (2.0e7, 300.0)],
)
def test_station1_out_of_range_stops(p1, T1_):
    be = LimitedBackend(T_min=200.0, T_max=400.0, p_max=1.0e7)
    res = run(be, StaticInput(p1, T1_), PURE, OPTS, meter=METERS[1])
    _assert_failed(res, Status.OUT_OF_RANGE)
    assert 'station 1' in res.message
    assert res.iterations == 0


def test_station1_out_of_range_unchecked_solves():
    be = LimitedBackend(T_min=200.0, T_max=400.0, p_max=1.0e7)
    res = run(be, StaticInput(5.0e6, 450.0), PURE, OPTS_NONE)
    assert res.status == Status.OK


def test_station1_two_phase_stops():
    be = SaturatingBackend()
    T_dew = SaturatingBackend.T_sat(1.0e6)
    res = run(be, StaticInput(1.0e6, T_dew - 1.0), PURE, OPTS)
    _assert_failed(res, Status.TWO_PHASE)
    assert res.sat_margin_K == pytest.approx(-1.0, abs=1e-9)
    assert 'station 1' in res.message


def test_throat_two_phase_flagged_keeps_values():
    """Station 1 superheated, throat inside the dome: flagged, kept."""
    be = SaturatingBackend()
    p1 = 1.0e6
    T1_ = SaturatingBackend.T_sat(p1) + 5.0
    res = run(be, StaticInput(p1, T1_), PURE, OPTS, meter=METERS[1])
    assert res.status == Status.TWO_PHASE
    assert res.sat_margin_K < 0.0
    assert 'throat' in res.message
    for name in STATE_FIELDS:
        assert math.isfinite(getattr(res, name)), name


def test_stagnation_out_of_range_flagged_keeps_values():
    """T1 and T* inside the limits, the derived T0 above T_max."""
    meter = METERS[3]  # beta 0.7: T0 well above T1
    ref = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    T_max = 0.5 * (T1 + ref.T0)
    be = LimitedBackend(T_min=100.0, T_max=T_max, p_max=1.0e8)
    res = run(be, StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OUT_OF_RANGE
    assert 'stagnation' in res.message
    for name in STATE_FIELDS:
        assert getattr(res, name) == pytest.approx(
            getattr(ref, name), rel=REL
        ), name


def test_stagnation_out_of_range_unchecked():
    meter = METERS[3]
    ref = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    be = LimitedBackend(T_min=100.0, T_max=0.5 * (T1 + ref.T0), p_max=1e8)
    res = run(be, StaticInput(P1, T1), PURE, OPTS_NONE, meter=meter)
    assert res.status == Status.OK
    assert res.message == ''


def test_throat_failure_takes_precedence_over_stagnation():
    """Throat below T_min and stagnation above T_max: throat first."""
    meter = METERS[3]
    ref = run(_ideal(1.4), StaticInput(P1, T1), PURE, OPTS, meter=meter)
    be = LimitedBackend(
        T_min=0.5 * (ref.T_star + T1),
        T_max=0.5 * (T1 + ref.T0),
        p_max=1.0e8,
    )
    res = run(be, StaticInput(P1, T1), PURE, OPTS, meter=meter)
    assert res.status == Status.OUT_OF_RANGE
    assert 'throat' in res.message
    assert 'stagnation' in res.message


def test_throat_status_takes_precedence_over_stagnation_range():
    """Throat inside the dome and T0 above T_max: TWO_PHASE, both noted."""
    p1 = 1.0e6
    T1_ = SaturatingBackend.T_sat(p1) + 5.0
    meter = METERS[1]
    ref = run(
        SaturatingBackend(), StaticInput(p1, T1_), PURE, OPTS_NONE, meter=meter
    )
    be = SaturatingBackend(T_max=0.5 * (T1_ + ref.T0))
    res = run(be, StaticInput(p1, T1_), PURE, OPTS, meter=meter)
    assert res.status == Status.TWO_PHASE
    assert 'throat' in res.message
    assert 'stagnation' in res.message


def test_unchecked_leaves_margin_nan():
    be = SaturatingBackend()
    res = run(be, StaticInput(1.0e6, 300.0), PURE, OPTS_NONE)
    assert math.isnan(res.sat_margin_K)


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_backend_failure():
    res = run(FailingBackend(), StaticInput(P1, T1), PURE, OPTS_NONE)
    _assert_failed(res, Status.BACKEND_ERROR)


def test_station1_density_not_converged():
    """One step cannot fix a strongly non-ideal station 1 state."""
    opts = dataclasses.replace(OPTS, max_iter=1)
    res = run(_virial(5.0e-5), StaticInput(2.0e7, T1), PURE, opts)
    _assert_failed(res, Status.NOT_CONVERGED)
    assert res.iterations == 0  # the sonic solve never started


def test_sonic_solve_not_converged():
    """A poor guess and few steps: the sonic solve reports its progress."""
    opts = dataclasses.replace(OPTS, max_iter=4)
    res = run(_virial(5.0e-5), StaticInput(P1, T1), PURE, opts, (450.0, 50.0))
    _assert_failed(res, Status.NOT_CONVERGED)
    assert res.iterations == 4
    assert math.isfinite(res.residual_norm)


# ---------------------------------------------------------------------------
# Warm starts
# ---------------------------------------------------------------------------


def test_warm_start_from_previous_result():
    be = _virial(5.0e-5)
    inp = StaticInput(2.0e7, T1)
    first = run(be, inp, PURE, OPTS, meter=METERS[2])
    again = run(
        be,
        inp,
        PURE,
        OPTS,
        (first.T_star, first.rho_star),
        meter=METERS[2],
    )
    assert again.status == Status.OK
    assert again.iterations == 0
    assert again.C_star == pytest.approx(first.C_star, rel=REL)


def test_warm_start_from_neighbor_no_worse():
    be = _virial(5.0e-5)
    cold = run(be, StaticInput(2.0e7, T1), PURE, OPTS, meter=METERS[2])
    hot = StaticInput(2.0e7, 305.0)
    fresh = run(be, hot, PURE, OPTS, meter=METERS[2])
    warm = run(
        be,
        hot,
        PURE,
        OPTS,
        (cold.T_star * 305.0 / T1, cold.rho_star),
        meter=METERS[2],
    )
    assert warm.status == Status.OK
    assert warm.iterations <= fresh.iterations
    assert warm.C_star == pytest.approx(fresh.C_star, rel=REL)


# ---------------------------------------------------------------------------
# Sensitivities of ln mdot
# ---------------------------------------------------------------------------


def _mdot(be, p1, T1_, meter):
    res = run(be, StaticInput(p1, T1_), PURE, TIGHT, meter=meter)
    assert res.status == Status.OK
    return res.mdot


def _fd(f, h=1e-5):
    return (math.log(f(h)) - math.log(f(-h))) / (2.0 * h)


def _check(analytic, fd):
    assert abs(analytic - fd) <= REL_FD * max(1.0, abs(fd))


def _fd_all(be, p1, meter):
    d, D, Cd = meter.d, meter.D, meter.Cd
    e = math.exp
    return {
        'dlnmdot_dlnp1': _fd(lambda h: _mdot(be, p1 * e(h), T1, meter)),
        'dlnmdot_dlnT1': _fd(lambda h: _mdot(be, p1, T1 * e(h), meter)),
        'dlnmdot_dlnCd': _fd(
            lambda h: _mdot(be, p1, T1, Meter(d, D, Cd * e(h)))
        ),
        'dlnmdot_dlnd': _fd(
            lambda h: _mdot(be, p1, T1, Meter(d * e(h), D, Cd))
        ),
        'dlnmdot_dlnD': _fd(
            lambda h: _mdot(be, p1, T1, Meter(d, D * e(h), Cd))
        ),
    }


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('gamma', GAMMAS)
def test_ideal_sensitivities_closed_form(gamma, meter):
    """Ideal gas: mdot is proportional to p1 / sqrt(T1) at fixed q.

    With S_q = d ln G* / d ln q = (gamma + 1) Ma1^2 / (2 (1 - Ma1^2)),
    from the area-Mach relation, d ln mdot / d ln Cd = 1 + S_q,
    d ln mdot / d ln d = 2 + 2 S_q, and d ln mdot / d ln D = -2 S_q.
    """
    res = run(_ideal(gamma), StaticInput(P1, T1), PURE, OPTS_SENS, meter=meter)
    Ma1 = _closed_form(gamma, P1, T1, meter)['Ma1']
    S_q = 0.5 * (gamma + 1.0) * Ma1**2 / (1.0 - Ma1**2)
    assert res.dlnmdot_dlnp1 == pytest.approx(1.0, rel=1e-12)
    assert res.dlnmdot_dlnT1 == pytest.approx(-0.5, rel=1e-12)
    assert res.dlnmdot_dlnCd == pytest.approx(1.0 + S_q, rel=1e-9)
    assert res.dlnmdot_dlnd == pytest.approx(2.0 + 2.0 * S_q, rel=1e-9)
    assert res.dlnmdot_dlnD == pytest.approx(-2.0 * S_q, rel=1e-9)


@pytest.mark.parametrize('meter', METERS, ids=METER_IDS)
@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_virial_sensitivities_vs_fd(B, p1, meter):
    be = _virial(B)
    res = run(be, StaticInput(p1, T1), PURE, OPTS_SENS, meter=meter)
    assert res.status == Status.OK
    for name, fd in _fd_all(be, p1, meter).items():
        _check(getattr(res, name), fd)


@pytest.mark.parametrize('B, p1', VIRIAL_CASES)
def test_meter_sensitivity_relations(B, p1):
    """Cd, d, and D enter only through Cd A* and q = Cd d^2 / D^2."""
    res = run(
        _virial(B), StaticInput(p1, T1), PURE, OPTS_SENS, meter=METERS[2]
    )
    S_q = res.dlnmdot_dlnCd - 1.0
    assert res.dlnmdot_dlnd == pytest.approx(2.0 + 2.0 * S_q, rel=1e-12)
    assert res.dlnmdot_dlnD == pytest.approx(-2.0 * S_q, rel=1e-12)
    assert S_q > 0.0


@pytest.mark.parametrize('meter', [None, Meter(D_THROAT)], ids=['none', 'inf'])
def test_beta_zero_sensitivities(meter):
    """No approach velocity: the meter terms are exactly 1, 2, and 0."""
    be = _virial(5.0e-5)
    res = run(be, StaticInput(P1, T1), PURE, OPTS_SENS, meter=meter)
    ref = stagnation.run(be, StagnationInput(P1, T1), PURE, OPTS_SENS)
    assert res.dlnmdot_dlnCd == 1.0
    assert res.dlnmdot_dlnd == 2.0
    assert res.dlnmdot_dlnD == 0.0
    assert res.dlnmdot_dlnp1 == pytest.approx(ref.dlnmdot_dlnp0, rel=1e-10)
    assert res.dlnmdot_dlnT1 == pytest.approx(ref.dlnmdot_dlnT0, rel=1e-10)


def test_sensitivities_without_meter_computed():
    res = run(_virial(5.0e-5), StaticInput(P1, T1), PURE, OPTS_SENS)
    assert math.isnan(res.mdot)
    for name in MDOT_SENS_STATIC:
        assert math.isfinite(getattr(res, name)), name


def test_stagnation_only_sensitivities_stay_nan():
    res = run(
        _virial(5.0e-5), StaticInput(P1, T1), PURE, OPTS_SENS, meter=METERS[1]
    )
    for name in SENS_NAN_IN_STATIC:
        assert math.isnan(getattr(res, name)), name


def test_sensitivities_not_requested_stay_nan():
    res = run(
        _virial(5.0e-5), StaticInput(P1, T1), PURE, OPTS, meter=METERS[1]
    )
    for name in [*MDOT_SENS_STATIC, *SENS_NAN_IN_STATIC]:
        assert math.isnan(getattr(res, name)), name


def test_sensitivities_nan_on_failure():
    res = run(FailingBackend(), StaticInput(P1, T1), PURE, OPTS_SENS)
    for name in MDOT_SENS_STATIC:
        assert math.isnan(getattr(res, name)), name


def test_sensitivities_add_no_message():
    res = run(
        _virial(5.0e-5), StaticInput(P1, T1), PURE, OPTS_SENS, meter=METERS[1]
    )
    assert res.message == ''


# ---------------------------------------------------------------------------
# CoolProp: identity, brute-force reference, and finite differences
# ---------------------------------------------------------------------------


def _coolprop(fluid_id):
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    return CoolPropBackend(fluid_id)


CP_CASES = [
    ('methane', 'Methane', 10.0e6, 300.0),
    ('nitrogen', 'Nitrogen', 5.0e6, 300.0),
    ('carbon_dioxide', 'CarbonDioxide', 3.0e6, 320.0),
    ('hydrogen', 'Hydrogen', 20.0e6, 300.0),
]
CP_METERS = [METERS[0], METERS[2], METERS[3]]
CP_METER_IDS = [METER_IDS[0], METER_IDS[2], METER_IDS[3]]


@pytest.mark.parametrize('meter', CP_METERS, ids=CP_METER_IDS)
@pytest.mark.parametrize('fluid_id, cp_name, p1, T1_', CP_CASES)
def test_coolprop_matches_stagnation_solve(fluid_id, cp_name, p1, T1_, meter):
    be = _coolprop(fluid_id)
    res = run(be, StaticInput(p1, T1_), PURE, TIGHT, meter=meter)
    assert res.status == Status.OK
    ref = stagnation.run(
        be, StagnationInput(res.p0, res.T0), PURE, TIGHT, meter=meter
    )
    for name in [*COMPARED, 'rho0', 'mdot']:
        assert getattr(res, name) == pytest.approx(
            getattr(ref, name), rel=1e-10
        ), name


@pytest.mark.parametrize('meter', CP_METERS, ids=CP_METER_IDS)
@pytest.mark.parametrize('fluid_id, cp_name, p1, T1_', CP_CASES)
def test_coolprop_matches_brute_force(fluid_id, cp_name, p1, T1_, meter):
    """Independent reference: nested 1-D searches with CoolProp flashes."""
    from test_coolprop import REL_BRUTE, _brute_force_static

    be = _coolprop(fluid_id)
    res = run(be, StaticInput(p1, T1_), PURE, TIGHT, meter=meter)
    assert res.status == Status.OK
    p0, T0, c_star, u1 = _brute_force_static(
        cp_name, p1, T1_, meter.beta, meter.Cd
    )
    assert res.p0 == pytest.approx(p0, rel=REL_BRUTE)
    assert res.T0 == pytest.approx(T0, rel=REL_BRUTE)
    assert res.C_star == pytest.approx(c_star, rel=REL_BRUTE)
    # u1 comes from h0 - h1, a small difference of large enthalpies, which
    # magnifies the flash error at small beta
    assert res.u1 == pytest.approx(u1, rel=REL_U1_BRUTE)


def test_coolprop_methane_reference_case():
    """Regression values: methane, 10 MPa, 300 K, beta 0.5, Cd 0.99."""
    be = _coolprop('methane')
    res = run(be, StaticInput(10.0e6, 300.0), PURE, OPTS, meter=METERS[2])
    assert res.status == Status.OK
    assert res.u1 == pytest.approx(62.9428, rel=1e-5)
    assert res.p0 == pytest.approx(10.149662e6, rel=1e-6)
    assert res.T0 == pytest.approx(301.14387, rel=1e-7)
    assert res.C_star == pytest.approx(0.74415043, rel=1e-7)


@pytest.mark.parametrize('fluid_id, cp_name, p1, T1_', CP_CASES)
def test_coolprop_sensitivities_vs_fd(fluid_id, cp_name, p1, T1_):
    be = _coolprop(fluid_id)
    meter = METERS[2]
    res = run(be, StaticInput(p1, T1_), PURE, OPTS_SENS, meter=meter)
    assert res.status == Status.OK
    d, D, Cd = meter.d, meter.D, meter.Cd
    e = math.exp
    fds = {
        'dlnmdot_dlnp1': _fd(lambda h: _mdot(be, p1 * e(h), T1_, meter)),
        'dlnmdot_dlnT1': _fd(lambda h: _mdot(be, p1, T1_ * e(h), meter)),
        'dlnmdot_dlnCd': _fd(
            lambda h: _mdot(be, p1, T1_, Meter(d, D, Cd * e(h)))
        ),
        'dlnmdot_dlnD': _fd(
            lambda h: _mdot(be, p1, T1_, Meter(d, D * e(h), Cd))
        ),
    }
    for name, fd in fds.items():
        _check(getattr(res, name), fd)
