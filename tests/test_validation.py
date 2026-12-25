"""Tests for the opt-in validity checks in chokedflow.validation.

Covers check_inputs_pT and check_eos_range. saturation_margin and
crosscheck_max_flux are not yet implemented and are not tested here.
"""

import math

import pytest

from chokedflow.backends.protocol import FluidConstants
from chokedflow.status import Status
from chokedflow.validation import check_eos_range, check_inputs_pT

BAD_VALUES = [0.0, -1.0, math.nan, math.inf, -math.inf]

LIMITED = FluidConstants(
    R=8.314462618,
    M=0.028,
    T_c=126.192,
    p_c=3.3958e6,
    T_min=63.151,
    T_max=2000.0,
    p_max=2.2e9,
)
UNBOUNDED = FluidConstants(
    R=8.314462618,
    M=0.028,
    T_c=math.nan,
    p_c=math.nan,
    T_min=0.0,
    T_max=math.inf,
    p_max=math.inf,
)


# ---------------------------------------------------------------------------
# check_inputs_pT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('p, T', [(1.0e5, 300.0), (1.0e-3, 1.0e-3)])
def test_inputs_ok(p, T):
    assert check_inputs_pT(p, T) == Status.OK


@pytest.mark.parametrize('bad', BAD_VALUES)
def test_inputs_bad_pressure(bad):
    assert check_inputs_pT(bad, 300.0) == Status.INVALID_INPUT


@pytest.mark.parametrize('bad', BAD_VALUES)
def test_inputs_bad_temperature(bad):
    assert check_inputs_pT(1.0e5, bad) == Status.INVALID_INPUT


def test_inputs_returns_status_type():
    assert isinstance(check_inputs_pT(1.0e5, 300.0), Status)


# ---------------------------------------------------------------------------
# check_eos_range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'p, T', [(1.0e5, 300.0), (2.0e9, 64.0), (1.0e3, 1999.0)]
)
def test_range_inside(p, T):
    assert check_eos_range(LIMITED, p, T) == Status.OK


@pytest.mark.parametrize(
    'p, T',
    [
        (1.0e5, 60.0),  # below T_min
        (1.0e5, 2500.0),  # above T_max
        (3.0e9, 300.0),  # above p_max
    ],
)
def test_range_outside(p, T):
    assert check_eos_range(LIMITED, p, T) == Status.OUT_OF_RANGE


@pytest.mark.parametrize(
    'p, T',
    [
        (1.0e5, LIMITED.T_min),
        (1.0e5, LIMITED.T_max),
        (LIMITED.p_max, 300.0),
    ],
)
def test_range_limits_are_exclusive(p, T):
    """The documented limits are strict: T_min < T < T_max, p < p_max."""
    assert check_eos_range(LIMITED, p, T) == Status.OUT_OF_RANGE


@pytest.mark.parametrize('p, T', [(1.0e5, 1.0e-6), (1.0e12, 1.0e5)])
def test_range_unbounded_always_inside(p, T):
    """An ideal gas has T_min = 0 and infinite maxima."""
    assert check_eos_range(UNBOUNDED, p, T) == Status.OK


@pytest.mark.parametrize('p, T', [(math.nan, 300.0), (1.0e5, math.nan)])
def test_range_nan_is_never_inside(p, T):
    """A NaN state must not pass, even though no comparison is True."""
    assert check_eos_range(LIMITED, p, T) == Status.OUT_OF_RANGE
