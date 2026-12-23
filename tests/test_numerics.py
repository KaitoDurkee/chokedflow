"""Tests for the internal numerics helpers: clamp and limit_step."""

import math

import pytest

from chokedflow._numerics import clamp, limit_step


# ---------------------------------------------------------------------------
# clamp
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('x, expected', [
    (0.3, 0.3),        # inside
    (-2.0, -0.5),      # below
    (2.0, 0.5),        # above
    (-0.5, -0.5),      # lower bound exactly
    (0.5, 0.5),        # upper bound exactly
    (-math.inf, -0.5),
    (math.inf, 0.5),
])
def test_clamp(x, expected):
    assert clamp(x, -0.5, 0.5) == expected


def test_clamp_nan_passes_through():
    assert math.isnan(clamp(math.nan, -0.5, 0.5))


def test_clamp_returns_input_object_when_inside():
    x = 0.123456789
    assert clamp(x, 0.0, 1.0) == x


# ---------------------------------------------------------------------------
# limit_step
# ---------------------------------------------------------------------------

def test_limit_step_unchanged_within_limit():
    dx = (0.1, -0.2)
    assert limit_step(dx, 0.5) == dx


def test_limit_step_at_limit_unchanged():
    dx = (0.5, -0.25)
    assert limit_step(dx, 0.5) == dx


def test_limit_step_scales_to_limit():
    out = limit_step((2.0, -1.0), 0.5)
    assert max(abs(d) for d in out) == pytest.approx(0.5, rel=1e-15)


def test_limit_step_preserves_direction():
    dx = (3.0, -1.5, 0.75, -6.0)
    out = limit_step(dx, 0.5)
    s = out[0] / dx[0]
    assert s > 0.0
    for a, b in zip(dx, out):
        assert b == pytest.approx(s * a, rel=1e-15)


def test_limit_step_single_component_matches_clamp():
    for d in (-3.0, -0.2, 0.0, 0.2, 3.0):
        assert limit_step((d,), 0.5)[0] == pytest.approx(clamp(d, -0.5, 0.5), rel=1e-15)


def test_limit_step_zero_vector():
    assert limit_step((0.0, 0.0), 0.5) == (0.0, 0.0)


def test_limit_step_returns_tuple():
    assert isinstance(limit_step((2.0, 1.0), 0.5), tuple)
    assert isinstance(limit_step((0.1, 0.1), 0.5), tuple)


@pytest.mark.parametrize('dx', [(math.nan, 0.1), (0.1, math.nan), (math.nan, 2.0), (2.0, math.nan)])
def test_limit_step_nan_propagates(dx):
    """A NaN component must never be silently replaced by a finite value."""
    out = limit_step(dx, 0.5)
    assert any(math.isnan(d) for d in out)