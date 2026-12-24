"""Tests for the internal numerics helpers: clamp, limit_step and solve_2x2."""

import math

import pytest

from chokedflow._numerics import clamp, limit_step, solve_2x2
from chokedflow.status import Status

# ---------------------------------------------------------------------------
# clamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x, expected',
    [
        (0.3, 0.3),  # inside
        (-2.0, -0.5),  # below
        (2.0, 0.5),  # above
        (-0.5, -0.5),  # lower bound exactly
        (0.5, 0.5),  # upper bound exactly
        (-math.inf, -0.5),
        (math.inf, 0.5),
    ],
)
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
    for a, b in zip(dx, out, strict=True):
        assert b == pytest.approx(s * a, rel=1e-15)


def test_limit_step_single_component_matches_clamp():
    for d in (-3.0, -0.2, 0.0, 0.2, 3.0):
        assert limit_step((d,), 0.5)[0] == pytest.approx(
            clamp(d, -0.5, 0.5), rel=1e-15
        )


def test_limit_step_zero_vector():
    assert limit_step((0.0, 0.0), 0.5) == (0.0, 0.0)


def test_limit_step_returns_tuple():
    assert isinstance(limit_step((2.0, 1.0), 0.5), tuple)
    assert isinstance(limit_step((0.1, 0.1), 0.5), tuple)


@pytest.mark.parametrize(
    'dx', [(math.nan, 0.1), (0.1, math.nan), (math.nan, 2.0), (2.0, math.nan)]
)
def test_limit_step_nan_propagates(dx):
    """A NaN component must never be silently replaced by a finite value."""
    out = limit_step(dx, 0.5)
    assert any(math.isnan(d) for d in out)


# ---------------------------------------------------------------------------
# solve_2x2: solves [[j11, j12], [j21, j22]] (x1, x2) = (b1, b2)
# ---------------------------------------------------------------------------


def _check_solution(J, b, x):
    j11, j12, j21, j22 = J
    r1 = j11 * x[0] + j12 * x[1] - b[0]
    r2 = j21 * x[0] + j22 * x[1] - b[1]
    scale = max(abs(v) for v in J) * max(abs(v) for v in x) + max(
        abs(v) for v in b
    )
    assert abs(r1) <= 1e-14 * scale and abs(r2) <= 1e-14 * scale


def test_solve_2x2_known_system():
    # 2 x1 + 1 x2 = 5, 1 x1 + 3 x2 = 10  ->  x = (1, 3)
    status, x1, x2 = solve_2x2(2.0, 1.0, 1.0, 3.0, 5.0, 10.0)
    assert status == Status.OK
    assert x1 == pytest.approx(1.0, rel=1e-15)
    assert x2 == pytest.approx(3.0, rel=1e-15)


def test_solve_2x2_identity():
    assert solve_2x2(1.0, 0.0, 0.0, 1.0, -2.5, 7.0) == (Status.OK, -2.5, 7.0)


def test_solve_2x2_off_diagonal_only():
    # [[0, 2], [3, 0]] x = (4, 9)  ->  x = (3, 2)
    status, x1, x2 = solve_2x2(0.0, 2.0, 3.0, 0.0, 4.0, 9.0)
    assert status == Status.OK
    assert (x1, x2) == pytest.approx((3.0, 2.0), rel=1e-15)


@pytest.mark.parametrize(
    'J',
    [
        (1.0e8, 2.0e8, 3.0, 4.0),  # rows on very different scales
        (
            1.0e-20,
            0.0,
            0.0,
            1.0e-20,
        ),  # tiny entries: det = 1e-40 but well conditioned
        (1.0e20, 1.0, 1.0, 1.0e20),  # huge entries
    ],
)
def test_solve_2x2_scale_invariant(J):
    """The singularity test must be relative to the entries, not absolute."""
    b = (1.0, 2.0)
    status, x1, x2 = solve_2x2(*J, *b)
    assert status == Status.OK
    _check_solution(J, b, (x1, x2))


@pytest.mark.parametrize(
    'J',
    [
        (1.0, 2.0, 2.0, 4.0),  # rows exactly proportional
        (0.0, 0.0, 0.0, 0.0),  # zero matrix
        (1.0e-20, 2.0e-20, 2.0e-20, 4.0e-20),  # proportional and tiny
        (3.0, 0.0, 6.0, 0.0),  # zero column
    ],
)
def test_solve_2x2_singular(J):
    status, x1, x2 = solve_2x2(*J, 1.0, 2.0)
    assert status == Status.SINGULAR_JACOBIAN
    assert math.isnan(x1) and math.isnan(x2)


@pytest.mark.parametrize(
    'args',
    [
        (math.nan, 1.0, 1.0, 3.0, 5.0, 10.0),
        (2.0, 1.0, 1.0, math.nan, 5.0, 10.0),
    ],
)
def test_solve_2x2_nan_matrix_is_singular(args):
    """A NaN matrix entry must not produce a finite answer."""
    status, x1, x2 = solve_2x2(*args)
    assert status == Status.SINGULAR_JACOBIAN
    assert math.isnan(x1) and math.isnan(x2)


def test_solve_2x2_nan_rhs_propagates():
    status, x1, x2 = solve_2x2(2.0, 1.0, 1.0, 3.0, math.nan, 10.0)
    assert math.isnan(x1) or math.isnan(x2)
