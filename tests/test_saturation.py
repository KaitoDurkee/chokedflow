"""Tests for the saturation-margin check.

Contract tested here:

- Backends report saturation_temperature(p, z): the dew temperature for
  p_triple <= p < p_c; NO_SATURATION for p >= p_c or an ideal gas;
  OUT_OF_RANGE below the triple-point pressure; INVALID_INPUT for a bad p;
  BACKEND_ERROR if the property library fails. FluidConstants carries
  T_triple (NaN if the backend has none).
- validation.saturation_margin(backend, p, T, z) returns (status, margin):
  - with a dew line: margin = T - T_sat(p) in K, OK if margin > 0 and
    TWO_PHASE otherwise (the threshold is fixed at zero);
  - supercritical or ideal gas: OK, margin NaN;
  - below the triple-point pressure, where only solid can form: OK if
    T > T_triple (the sublimation temperature there is always below
    T_triple), TWO_PHASE otherwise, margin NaN;
  - backend failures passed through, margin NaN.
- validation.check_state(backend, p, T, z, checks, where, p_label, T_label)
  returns (status, margin, note): it runs the checks enabled in checks, in
  the order EOS range, compressed liquid, saturation; the first failure
  sets the status, every failure adds a note (joined with '; '), and the
  note is empty when all pass. The tests here use Checks.BASIC; the flags
  are tested one by one in test_checks.py.
- run() applies check_state with opts.checks (Checks.BASIC by default):
  - stagnation state: a failure stops before solving, with the margin
    recorded;
  - throat state: a failure is flagged but the values are kept, and
    Result.sat_margin_K holds the throat margin;
  - when both checks fail, the status is the range check's;
  - at Checks.NONE nothing is checked and sat_margin_K stays NaN.

Toy cases use SaturatingBackend (ideal gas with a prescribed dew line), so
every branch has an exact expected margin. CoolProp cases check the same
behavior on real fluids against CoolProp's own dew temperatures.
"""

import dataclasses
import math

import pytest

from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.inputs import StagnationInput
from chokedflow.options import SolverOptions
from chokedflow.solvers.stagnation import run
from chokedflow.status import Checks, Status
from chokedflow.validation import check_state, saturation_margin
from toy_backends import SaturatingBackend

PURE = (1.0,)
OPTS = SolverOptions()  # BASIC by default
OPTS_NONE = dataclasses.replace(OPTS, checks=Checks.NONE)
OPTS_FULL = dataclasses.replace(OPTS, checks=Checks.FULL)
P_RATIO = (5.0 / 6.0) ** 3.5  # ideal gamma = 1.4: p* / p0
T_RATIO = 5.0 / 6.0  # T* / T0
ABS_K = 1e-9  # margins from closed forms


def _toy(**kwargs):
    return SaturatingBackend(**kwargs)


def _throat_margin(p0, T0):
    return T0 * T_RATIO - SaturatingBackend.T_sat(p0 * P_RATIO)


# ---------------------------------------------------------------------------
# saturation_margin(): every branch, exact margins
# ---------------------------------------------------------------------------


def test_margin_superheated():
    status, m = saturation_margin(_toy(), 1.0e6, 300.0, PURE)
    assert status == Status.OK
    assert m == pytest.approx(
        300.0 - SaturatingBackend.T_sat(1.0e6), abs=ABS_K
    )
    assert m > 0.0


def test_margin_inside_dome():
    status, m = saturation_margin(_toy(), 1.0e6, 180.0, PURE)
    assert status == Status.TWO_PHASE
    assert m == pytest.approx(
        180.0 - SaturatingBackend.T_sat(1.0e6), abs=ABS_K
    )
    assert m < 0.0


def test_margin_exactly_zero_is_two_phase():
    """The threshold is strict: a state on the dew line fails."""
    T = SaturatingBackend.T_sat(1.0e6)
    status, m = saturation_margin(_toy(), 1.0e6, T, PURE)
    assert status == Status.TWO_PHASE
    assert m == 0.0


def test_margin_at_triple_point_pressure_uses_dew_line():
    status, m = saturation_margin(_toy(), 1.0e4, 150.0, PURE)
    assert status == Status.OK
    assert m == pytest.approx(50.0, abs=ABS_K)


@pytest.mark.parametrize('p', [1.0e7, 5.0e7])
def test_margin_supercritical(p):
    status, m = saturation_margin(_toy(), p, 50.0, PURE)
    assert status == Status.OK
    assert math.isnan(m)


def test_margin_ideal_gas_has_no_saturation():
    be = IdealGasBackend('nitrogen', M=0.028, gamma=1.4)
    status, m = saturation_margin(be, 1.0e6, 10.0, PURE)
    assert status == Status.OK
    assert math.isnan(m)


def test_margin_below_triple_pressure_warm():
    """T > T_triple: certainly above the sublimation line."""
    status, m = saturation_margin(_toy(), 5.0e3, 100.5, PURE)
    assert status == Status.OK
    assert math.isnan(m)


@pytest.mark.parametrize('T', [100.0, 99.5, 50.0])
def test_margin_below_triple_pressure_cold(T):
    """T <= T_triple: possibly solid; flagged conservatively."""
    status, m = saturation_margin(_toy(), 5.0e3, T, PURE)
    assert status == Status.TWO_PHASE
    assert math.isnan(m)


def test_margin_backend_failure_passes_through():
    status, m = saturation_margin(_toy(fail=True), 1.0e6, 300.0, PURE)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(m)


def test_margin_invalid_pressure_passes_through():
    status, m = saturation_margin(_toy(), -1.0, 300.0, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(m)


# ---------------------------------------------------------------------------
# check_state(): range check, then saturation check, notes from both
# ---------------------------------------------------------------------------


def _check(be, p, T):
    return check_state(be, p, T, PURE, Checks.BASIC, 'station 1', 'p1', 'T1')


def test_check_state_both_pass():
    status, margin, note = _check(_toy(), 1.0e6, 300.0)
    assert status == Status.OK
    assert margin == pytest.approx(
        300.0 - SaturatingBackend.T_sat(1.0e6), abs=ABS_K
    )
    assert note == ''


def test_check_state_range_fails_only():
    status, margin, note = _check(_toy(T_min=310.0), 1.0e6, 300.0)
    assert status == Status.OUT_OF_RANGE
    assert margin > 0.0  # the saturation check still ran, and passed
    assert note.count('station 1') == 1  # one note, naming the state


def test_check_state_saturation_fails_only():
    status, margin, note = _check(_toy(), 1.0e6, 180.0)
    assert status == Status.TWO_PHASE
    assert margin == pytest.approx(
        180.0 - SaturatingBackend.T_sat(1.0e6), abs=ABS_K
    )
    assert note.count('station 1') == 1  # one note, naming the state


def test_check_state_both_fail_range_first():
    status, margin, note = _check(_toy(T_min=195.0), 1.0e6, 190.0)
    assert status == Status.OUT_OF_RANGE
    assert margin < 0.0
    assert note.count('station 1') == 2  # one note per failed check


def test_check_state_each_note_names_the_state():
    _, _, note = _check(_toy(), 1.0e6, 180.0)
    assert 'station 1' in note
    assert 'p1=' in note and 'T1=' in note


def test_check_state_below_triple_cold():
    status, margin, note = _check(_toy(), 5.0e3, 99.0)
    assert status == Status.TWO_PHASE
    assert math.isnan(margin)
    assert note != ''


def test_check_state_backend_failure():
    status, margin, note = _check(_toy(fail=True), 1.0e6, 300.0)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(margin)
    assert note != ''


def test_check_state_supercritical_passes():
    status, margin, note = _check(_toy(), 2.0e7, 300.0)
    assert status == Status.OK
    assert math.isnan(margin)
    assert note == ''


def test_ideal_backend_saturation_temperature():
    be = IdealGasBackend('nitrogen', M=0.028, gamma=1.4)
    status, T = be.saturation_temperature(1.0e5, PURE)
    assert status == Status.NO_SATURATION
    assert math.isnan(T)
    assert math.isnan(be.constants().T_triple)
    assert math.isnan(be.constants().p_triple)


# ---------------------------------------------------------------------------
# run(): stagnation check
# ---------------------------------------------------------------------------


def test_run_stagnation_below_dew_stops():
    """T_sat(1 MPa) = 192.1 K; a 190 K supply is not a gas."""
    res = run(_toy(), StagnationInput(1.0e6, 190.0), PURE, OPTS)
    assert res.status == Status.TWO_PHASE
    assert res.iterations == 0
    assert math.isnan(res.T_star) and math.isnan(res.C_star)
    assert res.message.strip() != ''


def test_run_stagnation_on_dew_line_stops():
    T0 = SaturatingBackend.T_sat(1.0e6)
    res = run(_toy(), StagnationInput(1.0e6, T0), PURE, OPTS)
    assert res.status == Status.TWO_PHASE
    assert res.iterations == 0


def test_run_stagnation_range_checked_first():
    """Out of range and below the dew line: the range status wins."""
    res = run(_toy(T_min=195.0), StagnationInput(1.0e6, 190.0), PURE, OPTS)
    assert res.status == Status.OUT_OF_RANGE


def test_run_stagnation_range_failure_records_margin():
    """Both checks run at the stagnation state; both failures are noted."""
    res = run(_toy(T_min=195.0), StagnationInput(1.0e6, 190.0), PURE, OPTS)
    assert res.status == Status.OUT_OF_RANGE
    assert res.sat_margin_K == pytest.approx(
        190.0 - SaturatingBackend.T_sat(1.0e6), abs=ABS_K
    )
    assert res.message.count('stagnation') == 2  # one note per check
    assert math.isnan(res.C_star)


def test_run_stagnation_backend_failure():
    res = run(_toy(fail=True), StagnationInput(1.0e6, 300.0), PURE, OPTS)
    assert res.status == Status.BACKEND_ERROR
    assert math.isnan(res.C_star)
    assert res.message.strip() != ''


# ---------------------------------------------------------------------------
# run(): throat check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('opts', [OPTS, OPTS_FULL], ids=['BASIC', 'FULL'])
def test_run_throat_superheated(opts):
    res = run(_toy(), StagnationInput(1.0e6, 300.0), PURE, opts)
    assert res.status == Status.OK
    assert res.sat_margin_K == pytest.approx(
        _throat_margin(1.0e6, 300.0), abs=ABS_K
    )
    assert res.message == ''


def test_run_throat_condenses_keeps_values():
    """T* = 175 K is below T_sat(p*) = 179.3 K."""
    res = run(_toy(), StagnationInput(1.0e6, 210.0), PURE, OPTS)
    assert res.status == Status.TWO_PHASE
    assert not res.ok
    assert res.T_star == pytest.approx(175.0, rel=1e-13)
    assert math.isfinite(res.C_star)
    assert res.sat_margin_K == pytest.approx(
        _throat_margin(1.0e6, 210.0), abs=ABS_K
    )
    assert res.sat_margin_K < 0.0
    assert res.message.strip() != ''


def test_run_throat_supercritical():
    res = run(_toy(), StagnationInput(3.0e7, 400.0), PURE, OPTS)
    assert res.status == Status.OK
    assert math.isnan(res.sat_margin_K)


def test_run_throat_below_triple_warm_passes():
    """p* = 7.9 kPa < p_triple; T* = 250 K > T_triple = 100 K."""
    res = run(_toy(), StagnationInput(1.5e4, 300.0), PURE, OPTS)
    assert res.status == Status.OK
    assert math.isnan(res.sat_margin_K)
    assert res.message == ''


def test_run_throat_below_triple_cold_flagged():
    """p* = 7.9 kPa < p_triple; T* = 95.8 K <= T_triple = 100 K."""
    res = run(_toy(), StagnationInput(1.5e4, 115.0), PURE, OPTS)
    assert res.status == Status.TWO_PHASE
    assert math.isnan(res.sat_margin_K)
    assert math.isfinite(res.C_star)
    assert res.message.strip() != ''


def test_run_throat_range_checked_first():
    """T* = 175 K is below T_min = 180 K and below the dew line."""
    res = run(_toy(T_min=180.0), StagnationInput(1.0e6, 210.0), PURE, OPTS)
    assert res.status == Status.OUT_OF_RANGE
    assert res.sat_margin_K == pytest.approx(
        _throat_margin(1.0e6, 210.0), abs=ABS_K
    )
    assert res.message.strip() != ''


def test_run_unchecked_leaves_margin_nan():
    res = run(_toy(), StagnationInput(1.0e6, 210.0), PURE, OPTS_NONE)
    assert res.status == Status.OK
    assert math.isnan(res.sat_margin_K)


def test_run_throat_two_phase_still_computes_sensitivities():
    opts = dataclasses.replace(OPTS, sensitivities=True)
    res = run(_toy(), StagnationInput(1.0e6, 210.0), PURE, opts)
    assert res.status == Status.TWO_PHASE
    assert abs(res.dlnCstar_dlnp0) < 1e-12  # exactly ideal
    assert abs(res.dlnCstar_dlnT0) < 1e-12


# ---------------------------------------------------------------------------
# CoolProp: real fluids
# ---------------------------------------------------------------------------


def _coolprop():
    CP = pytest.importorskip('CoolProp.CoolProp')
    from chokedflow.backends.coolprop import CoolPropBackend

    return CP, CoolPropBackend


def _dew_T(CP, cp_name, p):
    s = CP.AbstractState('HEOS', cp_name)
    s.update(CP.PQ_INPUTS, p, 1.0)
    return s.T()


# (fluid, CoolProp name, p0, T0, expected status, margin kind)
CASES = [
    ('nitrogen', 'Nitrogen', 1.0e6, 300.0, Status.OK, 'dew'),
    ('nitrogen', 'Nitrogen', 0.5e6, 105.0, Status.OK, 'dew'),  # ~0.6 K
    ('carbon_dioxide', 'CarbonDioxide', 6.0e6, 320.0, Status.OK, 'dew'),
    ('water', 'Water', 5.0e3, 320.0, Status.TWO_PHASE, 'dew'),
    ('methane', 'Methane', 10.0e6, 300.0, Status.OK, 'nan'),  # p* > p_c
    # p* below CO2's triple-point pressure, T* = 260 K > T_triple
    ('carbon_dioxide', 'CarbonDioxide', 0.9e6, 300.0, Status.OK, 'nan'),
    # p* below the triple point and T* = 200 K < T_min: range wins
    (
        'carbon_dioxide',
        'CarbonDioxide',
        0.9e6,
        235.0,
        Status.OUT_OF_RANGE,
        'nan',
    ),
    # water throat at 260 K: below T_min = 273.16 K and the dew line
    ('water', 'Water', 1.5e3, 300.0, Status.OUT_OF_RANGE, 'dew'),
]


@pytest.mark.parametrize(
    'fid, cp_name, p0, T0, status, kind',
    CASES,
    ids=[f'{c[0]}-{c[2]:.3g}-{c[3]:.0f}' for c in CASES],
)
def test_coolprop_throat_margin(fid, cp_name, p0, T0, status, kind):
    CP, CoolPropBackend = _coolprop()
    res = run(CoolPropBackend(fid), StagnationInput(p0, T0), PURE, OPTS)
    assert res.status == status
    if kind == 'dew':
        expected = res.T_star - _dew_T(CP, cp_name, res.p_star)
        assert res.sat_margin_K == pytest.approx(expected, abs=1e-8)
        assert (res.sat_margin_K > 0.0) == (status == Status.OK)
    else:
        assert math.isnan(res.sat_margin_K)


def test_coolprop_stagnation_below_dew_stops():
    """CO2 at 3 MPa condenses below 267.6 K; a 265 K supply is liquid."""
    _, CoolPropBackend = _coolprop()
    res = run(
        CoolPropBackend('carbon_dioxide'),
        StagnationInput(3.0e6, 265.0),
        PURE,
        OPTS,
    )
    assert res.status == Status.TWO_PHASE
    assert res.iterations == 0
    assert math.isnan(res.C_star)
