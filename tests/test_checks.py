"""Tests for the check flags and the compressed-liquid check.

Contract tested here:

- status.Checks is an IntFlag with one flag per physical check and named
  presets:

      NONE = 0, EOS_RANGE = 1, COMPRESSED_LIQUID = 2, SATURATION = 4,
      CROSSCHECK = 8 (reserved; no effect yet),
      BASIC = EOS_RANGE | COMPRESSED_LIQUID | SATURATION (the default),
      FULL = BASIC | CROSSCHECK (currently behaves as BASIC).

  Flags combine with |, membership is tested with `in`, and results
  record the value used. to_record() writes the name: a preset's own name,
  or the member names joined with '|' for any other combination.
- Status.COMPRESSED_LIQUID is appended after NO_SATURATION.
- validation.check_compressed_liquid(c, p, T) returns COMPRESSED_LIQUID if
  T < T_c and p >= p_c, and OK otherwise (including a NaN critical point,
  as for an ideal gas). The rule is a convention for pure and pseudo-pure
  fluids; subcritical liquid is already caught by the saturation check.
- validation.check_state(backend, p, T, z, checks, where, p_label,
  T_label) runs only the enabled checks, in the order EOS range,
  compressed liquid, saturation. The first failure sets the status and
  every failure adds a note; a disabled check adds no note, and the margin
  is NaN when the saturation check is off.
- run(), both modes, with opts.checks:
  - the supply state (stagnation, or station 1) flagged as compressed
    liquid stops before solving, with NaN state values;
  - the throat, and in static mode the derived stagnation state, flagged
    as compressed liquid keeps its values;
  - with the flag off, the same states solve normally (OK).
  Each flag enables its own check and nothing else.

Toy cases use exactly ideal backends with prescribed constants, so every
state is known in closed form: CriticalPointBackend (a critical point and
no saturation), LimitedBackend (EOS limits), and SaturatingBackend (a dew
line). For gamma = 1.4, T* / T0 = 5/6 and p* / p0 = (5/6)^3.5 = 0.5283.
"""

import dataclasses
import math
from functools import reduce
from operator import or_

import pytest

from chokedflow.backends.protocol import FluidConstants
from chokedflow.inputs import Meter, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation, static
from chokedflow.status import Checks, Status
from chokedflow.validation import check_compressed_liquid, check_state
from toy_backends import (
    CriticalPointBackend,
    LimitedBackend,
    SaturatingBackend,
)

PURE = (1.0,)
OPTS = SolverOptions()
T_RATIO = 5.0 / 6.0
P_RATIO = (5.0 / 6.0) ** 3.5
REL = 1e-12

LIQUID_ONLY = Checks.COMPRESSED_LIQUID
WITHOUT_LIQUID = Checks.EOS_RANGE | Checks.SATURATION
WITHOUT_RANGE = Checks.COMPRESSED_LIQUID | Checks.SATURATION
WITHOUT_SATURATION = Checks.EOS_RANGE | Checks.COMPRESSED_LIQUID


def _opts(checks):
    return dataclasses.replace(OPTS, checks=checks)


def _constants(T_c, p_c):
    return FluidConstants(
        R=8.314462618,
        M=0.028,
        T_c=T_c,
        p_c=p_c,
        T_triple=math.nan,
        p_triple=math.nan,
        T_min=0.0,
        T_max=math.inf,
        p_max=math.inf,
    )


# ---------------------------------------------------------------------------
# Checks: values, presets, and combination
# ---------------------------------------------------------------------------


def test_checks_values():
    assert Checks.NONE == 0
    assert Checks.EOS_RANGE == 1
    assert Checks.COMPRESSED_LIQUID == 2
    assert Checks.SATURATION == 4
    assert Checks.CROSSCHECK == 8


def test_checks_presets():
    assert Checks.BASIC == (
        Checks.EOS_RANGE | Checks.COMPRESSED_LIQUID | Checks.SATURATION
    )
    assert Checks.FULL == Checks.BASIC | Checks.CROSSCHECK


@pytest.mark.parametrize(
    'flag', [Checks.EOS_RANGE, Checks.COMPRESSED_LIQUID, Checks.SATURATION]
)
def test_basic_contains_every_physical_check(flag):
    assert flag in Checks.BASIC
    assert flag in Checks.FULL
    assert flag not in Checks.NONE


def test_crosscheck_only_in_full():
    assert Checks.CROSSCHECK not in Checks.BASIC
    assert Checks.CROSSCHECK in Checks.FULL


def test_checks_combine_and_compare_as_integers():
    combo = Checks.EOS_RANGE | Checks.SATURATION
    assert isinstance(combo, Checks)
    assert int(combo) == 5
    assert Checks.COMPRESSED_LIQUID not in combo


def test_default_options_use_basic():
    assert SolverOptions().checks == Checks.BASIC


def test_default_result_records_none():
    assert Result().checks == Checks.NONE


def test_compressed_liquid_status_appended():
    assert Status.COMPRESSED_LIQUID == 9
    members = list(Status)
    after = members[members.index(Status.NO_SATURATION) + 1]
    assert after == Status.COMPRESSED_LIQUID


@pytest.mark.parametrize(
    'checks, name',
    [
        (Checks.NONE, 'NONE'),
        (Checks.BASIC, 'BASIC'),
        (Checks.FULL, 'FULL'),
        (Checks.SATURATION, 'SATURATION'),
        (Checks.EOS_RANGE | Checks.SATURATION, 'EOS_RANGE|SATURATION'),
    ],
)
def test_record_names_and_map_back(checks, name):
    rec = Result(checks=checks).to_record()
    assert rec['checks'] == name
    parsed = reduce(or_, (Checks[n] for n in name.split('|')), Checks.NONE)
    assert parsed == checks


# ---------------------------------------------------------------------------
# check_compressed_liquid(c, p, T)
# ---------------------------------------------------------------------------

CRIT = _constants(T_c=300.0, p_c=5.0e6)


@pytest.mark.parametrize(
    'p, T',
    [
        (6.0e6, 250.0),  # well inside
        (5.0e6, 250.0),  # p exactly at p_c counts as compressed liquid
        (6.0e6, 299.999),  # just below T_c
        (1.0e9, 1.0),  # far inside
    ],
)
def test_compressed_liquid_flagged(p, T):
    assert check_compressed_liquid(CRIT, p, T) == Status.COMPRESSED_LIQUID


@pytest.mark.parametrize(
    'p, T',
    [
        (6.0e6, 300.0),  # T exactly at T_c is not below it
        (6.0e6, 350.0),  # supercritical
        (4.999e6, 250.0),  # below p_c: left to the saturation check
        (1.0e5, 250.0),  # low-pressure gas
    ],
)
def test_compressed_liquid_not_flagged(p, T):
    assert check_compressed_liquid(CRIT, p, T) == Status.OK


@pytest.mark.parametrize(
    'T_c, p_c',
    [(math.nan, math.nan), (math.nan, 5.0e6), (300.0, math.nan)],
)
def test_no_critical_point_never_flags(T_c, p_c):
    """An ideal gas has no critical point (NaN): never compressed liquid."""
    c = _constants(T_c, p_c)
    assert check_compressed_liquid(c, 1.0e9, 1.0) == Status.OK


def test_compressed_liquid_returns_status():
    out = check_compressed_liquid(CRIT, 6.0e6, 250.0)
    assert type(out) is Status


# ---------------------------------------------------------------------------
# check_state with flags
#
# SaturatingBackend: T_c = T_sat(1e7) = 238.155 K, p_c = 1e7 Pa, and
# T_sat(1 MPa) = 192.1 K.
#   (1 MPa, 190 K), T_min = 195 K: out of range and two-phase.
#   (20 MPa, 200 K): compressed liquid (p >= p_c, so no saturation).
#   (20 MPa, 200 K), T_min = 210 K: out of range and compressed liquid.
# ---------------------------------------------------------------------------


def _check(be, p, T, checks):
    return check_state(be, p, T, PURE, checks, 'station 1', 'p1', 'T1')


def test_check_state_none_runs_nothing():
    be = SaturatingBackend(T_min=195.0)
    status, margin, note = _check(be, 1.0e6, 190.0, Checks.NONE)
    assert status == Status.OK
    assert math.isnan(margin)
    assert note == ''


def test_check_state_range_only():
    be = SaturatingBackend(T_min=195.0)
    status, margin, note = _check(be, 1.0e6, 190.0, Checks.EOS_RANGE)
    assert status == Status.OUT_OF_RANGE
    assert math.isnan(margin)  # saturation check off
    assert note.count('station 1') == 1


def test_check_state_saturation_only():
    be = SaturatingBackend(T_min=195.0)
    status, margin, note = _check(be, 1.0e6, 190.0, Checks.SATURATION)
    assert status == Status.TWO_PHASE
    assert margin == pytest.approx(
        190.0 - SaturatingBackend.T_sat(1.0e6), abs=1e-9
    )
    assert note.count('station 1') == 1


def test_check_state_liquid_only():
    status, margin, note = _check(
        SaturatingBackend(), 2.0e7, 200.0, LIQUID_ONLY
    )
    assert status == Status.COMPRESSED_LIQUID
    assert math.isnan(margin)
    assert note.count('station 1') == 1
    assert 'p1=' in note and 'T1=' in note


def test_check_state_liquid_off_passes():
    status, margin, note = _check(
        SaturatingBackend(), 2.0e7, 200.0, WITHOUT_LIQUID
    )
    assert status == Status.OK
    assert math.isnan(margin)  # supercritical pressure: no dew line
    assert note == ''


def test_check_state_liquid_under_basic():
    status, _, note = _check(SaturatingBackend(), 2.0e7, 200.0, Checks.BASIC)
    assert status == Status.COMPRESSED_LIQUID
    assert note.count('station 1') == 1


def test_check_state_range_before_liquid():
    be = SaturatingBackend(T_min=210.0)
    status, _, note = _check(be, 2.0e7, 200.0, Checks.BASIC)
    assert status == Status.OUT_OF_RANGE
    assert note.count('station 1') == 2  # one note per failed check


def test_check_state_liquid_with_range_off():
    be = SaturatingBackend(T_min=210.0)
    status, _, note = _check(be, 2.0e7, 200.0, WITHOUT_RANGE)
    assert status == Status.COMPRESSED_LIQUID
    assert note.count('station 1') == 1


def test_check_state_saturation_off_leaves_margin_nan():
    status, margin, note = _check(
        SaturatingBackend(), 1.0e6, 180.0, WITHOUT_SATURATION
    )
    assert status == Status.OK
    assert math.isnan(margin)
    assert note == ''


def test_check_state_crosscheck_bit_alone_runs_nothing():
    be = SaturatingBackend(T_min=195.0)
    status, margin, note = _check(be, 1.0e6, 190.0, Checks.CROSSCHECK)
    assert status == Status.OK
    assert math.isnan(margin)
    assert note == ''


# ---------------------------------------------------------------------------
# Stagnation mode
# ---------------------------------------------------------------------------

# Supply (5 MPa, 300 K) with T_c = 350 K, p_c = 4 MPa: compressed liquid.
SUPPLY_LIQUID = CriticalPointBackend(T_c=350.0, p_c=4.0e6)
# Supply (10 MPa, 300 K) with T_c = 260 K, p_c = 5 MPa: the supply is
# supercritical, but the throat (250 K, 5.283 MPa) is compressed liquid.
THROAT_LIQUID = CriticalPointBackend(T_c=260.0, p_c=5.0e6)


def _stag(be, p0, T0, checks):
    return stagnation.run(be, StagnationInput(p0, T0), PURE, _opts(checks))


@pytest.mark.parametrize('checks', [Checks.BASIC, LIQUID_ONLY, Checks.FULL])
def test_stagnation_supply_liquid_stops(checks):
    res = _stag(SUPPLY_LIQUID, 5.0e6, 300.0, checks)
    assert res.status == Status.COMPRESSED_LIQUID
    assert not res.ok
    assert res.iterations == 0
    assert math.isnan(res.rho0)
    assert math.isnan(res.T_star)
    assert math.isnan(res.C_star)
    assert res.message.count('stagnation') == 1
    assert res.checks == checks


@pytest.mark.parametrize('checks', [Checks.NONE, WITHOUT_LIQUID])
def test_stagnation_supply_liquid_unchecked_solves(checks):
    res = _stag(SUPPLY_LIQUID, 5.0e6, 300.0, checks)
    assert res.status == Status.OK
    assert res.T_star == pytest.approx(300.0 * T_RATIO, rel=REL)


def test_stagnation_supply_at_critical_temperature_not_liquid():
    res = _stag(SUPPLY_LIQUID, 5.0e6, 350.0, Checks.BASIC)
    assert res.status == Status.OK


def test_stagnation_supply_at_critical_pressure_is_liquid():
    res = _stag(SUPPLY_LIQUID, 4.0e6, 300.0, Checks.BASIC)
    assert res.status == Status.COMPRESSED_LIQUID


@pytest.mark.parametrize('checks', [Checks.BASIC, LIQUID_ONLY])
def test_stagnation_throat_liquid_flagged_keeps_values(checks):
    res = _stag(THROAT_LIQUID, 1.0e7, 300.0, checks)
    assert res.status == Status.COMPRESSED_LIQUID
    assert not res.ok
    assert res.T_star == pytest.approx(250.0, rel=REL)
    assert res.p_star == pytest.approx(1.0e7 * P_RATIO, rel=REL)
    assert math.isfinite(res.C_star)
    assert res.message.count('throat') == 1


@pytest.mark.parametrize('checks', [Checks.NONE, WITHOUT_LIQUID])
def test_stagnation_throat_liquid_unchecked(checks):
    res = _stag(THROAT_LIQUID, 1.0e7, 300.0, checks)
    assert res.status == Status.OK
    assert res.message == ''


def test_stagnation_throat_liquid_still_computes_sensitivities():
    opts = dataclasses.replace(OPTS, checks=Checks.BASIC, sensitivities=True)
    res = stagnation.run(
        THROAT_LIQUID, StagnationInput(1.0e7, 300.0), PURE, opts
    )
    assert res.status == Status.COMPRESSED_LIQUID
    assert math.isfinite(res.dlnCstar_dlnp0)
    assert math.isfinite(res.dlnCstar_dlnT0)


# Each flag enables only its own check, at the stagnation state.
# LimitedBackend (T_min = 200 K): (1 MPa, 180 K) is out of range only.
# SaturatingBackend: (1 MPa, 190 K) is two-phase only.
# SUPPLY_LIQUID: (5 MPa, 300 K) is compressed liquid only.
ONE_FAILURE = [
    ('range', LimitedBackend(), 1.0e6, 180.0, Checks.EOS_RANGE,
     Status.OUT_OF_RANGE),
    ('liquid', SUPPLY_LIQUID, 5.0e6, 300.0, Checks.COMPRESSED_LIQUID,
     Status.COMPRESSED_LIQUID),
    ('saturation', SaturatingBackend(), 1.0e6, 190.0, Checks.SATURATION,
     Status.TWO_PHASE),
]  # fmt: skip
ONE_FAILURE_IDS = [case[0] for case in ONE_FAILURE]
OTHER_FLAGS = [
    Checks.EOS_RANGE,
    Checks.COMPRESSED_LIQUID,
    Checks.SATURATION,
]


@pytest.mark.parametrize(
    'kind, be, p0, T0, flag, status', ONE_FAILURE, ids=ONE_FAILURE_IDS
)
def test_stagnation_flag_enables_its_check(kind, be, p0, T0, flag, status):
    res = _stag(be, p0, T0, flag)
    assert res.status == status, kind
    assert res.iterations == 0


@pytest.mark.parametrize(
    'kind, be, p0, T0, flag, status', ONE_FAILURE, ids=ONE_FAILURE_IDS
)
def test_stagnation_other_flags_skip_the_check(kind, be, p0, T0, flag, status):
    others = reduce(or_, (f for f in OTHER_FLAGS if f != flag), Checks.NONE)
    res = _stag(be, p0, T0, others)
    assert res.status == Status.OK, kind
    assert res.T_star == pytest.approx(T0 * T_RATIO, rel=REL)


def test_stagnation_margin_nan_without_saturation_flag():
    res = _stag(SaturatingBackend(), 1.0e6, 300.0, WITHOUT_SATURATION)
    assert res.status == Status.OK
    assert math.isnan(res.sat_margin_K)


def test_stagnation_margin_recorded_with_saturation_flag():
    res = _stag(SaturatingBackend(), 1.0e6, 300.0, Checks.SATURATION)
    assert res.status == Status.OK
    assert res.sat_margin_K == pytest.approx(
        300.0 * T_RATIO - SaturatingBackend.T_sat(1.0e6 * P_RATIO), abs=1e-9
    )


@pytest.mark.parametrize(
    'checks',
    [Checks.EOS_RANGE | Checks.SATURATION, Checks.CROSSCHECK, Checks.FULL],
)
def test_stagnation_records_checks(checks):
    res = _stag(SUPPLY_LIQUID, 5.0e6, 400.0, checks)
    assert res.checks == checks


# ---------------------------------------------------------------------------
# Static mode
# ---------------------------------------------------------------------------

METER = Meter(d=0.006, D=0.01, Cd=1.0)  # beta = 0.6, q = 0.36


def _static(be, p1, T1, checks, meter=METER):
    return static.run(
        be, StaticInput(p1, T1), PURE, _opts(checks), meter=meter
    )


@pytest.mark.parametrize('checks', [Checks.BASIC, LIQUID_ONLY])
def test_static_station1_liquid_stops(checks):
    res = _static(SUPPLY_LIQUID, 5.0e6, 300.0, checks)
    assert res.status == Status.COMPRESSED_LIQUID
    assert res.iterations == 0
    assert math.isnan(res.a1)
    assert math.isnan(res.u1)
    assert math.isnan(res.Ma1)
    assert math.isnan(res.p0)
    assert math.isnan(res.C_star)
    assert math.isnan(res.mdot)
    assert res.message.count('station 1') == 1


@pytest.mark.parametrize('checks', [Checks.NONE, WITHOUT_LIQUID])
def test_static_station1_liquid_unchecked_solves(checks):
    res = _static(SUPPLY_LIQUID, 5.0e6, 300.0, checks)
    assert res.status == Status.OK
    assert math.isfinite(res.mdot)


def _derived_stagnation_case():
    """Station 1 just below p_c; the derived p0 is above it.

    T_c = 400 K is above every temperature in the case, and p_c = 5 MPa
    lies between p1 = 4.9 MPa and the derived p0; the throat pressure is
    about half of p0, so only the derived stagnation state is flagged.
    """
    be = CriticalPointBackend(T_c=400.0, p_c=5.0e6)
    ref = _static(be, 4.9e6, 250.0, Checks.NONE)
    assert ref.status == Status.OK
    assert ref.p1 < 5.0e6 <= ref.p0
    assert ref.T0 < 400.0
    assert ref.p_star < 5.0e6
    return be, ref


@pytest.mark.parametrize('checks', [Checks.BASIC, LIQUID_ONLY])
def test_static_derived_stagnation_liquid_flagged(checks):
    be, ref = _derived_stagnation_case()
    res = _static(be, 4.9e6, 250.0, checks)
    assert res.status == Status.COMPRESSED_LIQUID
    assert res.p0 == ref.p0
    assert res.C_star == ref.C_star
    assert res.mdot == ref.mdot
    assert res.message.count('stagnation') == 1


def test_static_derived_stagnation_liquid_unchecked():
    be, _ = _derived_stagnation_case()
    res = _static(be, 4.9e6, 250.0, WITHOUT_LIQUID)
    assert res.status == Status.OK
    assert res.message == ''


def test_static_throat_liquid_flagged_keeps_values():
    """No meter: the throat is the stagnation throat of (p1, T1)."""
    res = _static(THROAT_LIQUID, 1.0e7, 300.0, Checks.BASIC, meter=None)
    assert res.status == Status.COMPRESSED_LIQUID
    assert res.T_star == pytest.approx(250.0, rel=REL)
    assert res.message.count('throat') == 1


@pytest.mark.parametrize(
    'kind, be, p1, T1, flag, status', ONE_FAILURE, ids=ONE_FAILURE_IDS
)
def test_static_flag_enables_its_check(kind, be, p1, T1, flag, status):
    res = _static(be, p1, T1, flag)
    assert res.status == status, kind
    assert res.iterations == 0


@pytest.mark.parametrize(
    'kind, be, p1, T1, flag, status', ONE_FAILURE, ids=ONE_FAILURE_IDS
)
def test_static_other_flags_skip_the_check(kind, be, p1, T1, flag, status):
    others = reduce(or_, (f for f in OTHER_FLAGS if f != flag), Checks.NONE)
    res = _static(be, p1, T1, others)
    assert res.status == Status.OK, kind


@pytest.mark.parametrize(
    'checks', [Checks.EOS_RANGE | Checks.SATURATION, Checks.FULL]
)
def test_static_records_checks(checks):
    res = _static(SUPPLY_LIQUID, 5.0e6, 400.0, checks)
    assert res.checks == checks
