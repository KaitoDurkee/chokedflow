"""Tests for the internal numerics helpers.

Covers clamp, limit_step, solve_2x2, and bisect.
"""

import math

import pytest

from chokedflow._numerics import bisect, clamp, limit_step, solve_2x2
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


# ---------------------------------------------------------------------------
# bisect: finds x in the bracket [x1, x2] with f(x) = 0
# ---------------------------------------------------------------------------


def _counting(f):
    """Wrap f so that the wrapper records each argument it is called with."""
    calls: list[float] = []

    def wrapped(x):
        calls.append(x)
        return f(x)

    return wrapped, calls


@pytest.mark.parametrize(
    'f, x1, x2, root',
    [
        (lambda x: x * x - 2.0, 1.0, 2.0, math.sqrt(2.0)),  # increasing
        (lambda x: 2.0 - x * x, 1.0, 2.0, math.sqrt(2.0)),  # decreasing
        (lambda x: x * x - 2.0, 2.0, 1.0, math.sqrt(2.0)),  # x1 > x2
        (lambda x: x * x - 2.0, -2.0, -1.0, -math.sqrt(2.0)),  # negative
        (math.cos, 1.0, 2.0, 0.5 * math.pi),  # transcendental
        (lambda x: x - 1.0e-6, 0.0, 1.0, 1.0e-6),  # small root
        (lambda x: x - 1.0e6, 0.0, 1.0e7, 1.0e6),  # large root
    ],
)
def test_bisect_finds_root(f, x1, x2, root):
    status, x = bisect(f, x1, x2)
    assert status == Status.OK
    assert abs(x - root) <= 1e-12 * abs(root)


def test_bisect_dew_line_like_residual():
    """A steep Clausius-Clapeyron-shaped residual, as in the dew fallback."""
    T_target: float = 87.3

    def residual(T):
        return math.exp(20.0 * (1.0 - 100.0 / T)) - math.exp(
            20.0 * (1.0 - 100.0 / T_target)
        )

    status, T = bisect(residual, 60.0, 130.0)
    assert status == Status.OK
    assert T == pytest.approx(T_target, rel=1e-12)


@pytest.mark.parametrize('rtol', [1e-3, 1e-6, 1e-9, 1e-12])
def test_bisect_meets_rtol(rtol):
    root: float = 1.0 / 3.0
    status, x = bisect(lambda x: x - root, 0.0, 1.0, rtol=rtol)
    assert status == Status.OK
    assert abs(x - root) <= rtol * abs(root)


def test_bisect_looser_rtol_needs_fewer_evaluations():
    f_loose, loose = _counting(lambda x: x * x - 2.0)
    f_tight, tight = _counting(lambda x: x * x - 2.0)
    bisect(f_loose, 1.0, 2.0, rtol=1e-6)
    bisect(f_tight, 1.0, 2.0, rtol=1e-12)
    assert len(loose) < len(tight)


def test_bisect_evaluation_count_is_logarithmic():
    """Each endpoint once, then one call per halving of the bracket."""
    f, calls = _counting(lambda x: x * x - 2.0)
    status, _ = bisect(f, 1.0, 2.0, rtol=1e-12)
    assert status == Status.OK
    # width 1 down to about 1e-12 * sqrt(2): 40 halvings
    assert len(calls) <= 2 + 41


def test_bisect_evaluates_only_inside_bracket():
    f, calls = _counting(lambda x: x * x - 2.0)
    bisect(f, 1.0, 2.0)
    assert all(1.0 <= x <= 2.0 for x in calls)


@pytest.mark.parametrize(
    'f, x1, x2, expected',
    [
        (lambda x: x - 1.0, 1.0, 2.0, 1.0),  # root at x1
        (lambda x: x - 2.0, 1.0, 2.0, 2.0),  # root at x2
        (lambda x: x - 1.5, 1.0, 2.0, 1.5),  # first midpoint is the root
    ],
)
def test_bisect_exact_root_returned_exactly(f, x1, x2, expected):
    status, x = bisect(f, x1, x2)
    assert status == Status.OK
    assert x == expected


def test_bisect_exact_root_at_endpoint_stops_early():
    f, calls = _counting(lambda x: x - 1.0)
    bisect(f, 1.0, 2.0)
    assert len(calls) <= 2


def test_bisect_jump_converges_to_discontinuity():
    """A sign change without a root still narrows to where the sign flips."""
    c: float = 0.7

    def step(x):
        return -1.0 if x < c else 1.0

    status, x = bisect(step, 0.0, 1.0)
    assert status == Status.OK
    assert abs(x - c) <= 1e-12 * c


@pytest.mark.parametrize(
    'f',
    [
        lambda x: x * x + 1.0,  # both ends positive
        lambda x: -(x * x) - 1.0,  # both ends negative
    ],
)
def test_bisect_no_sign_change_is_invalid(f):
    status, x = bisect(f, 1.0, 2.0)
    assert status == Status.INVALID_INPUT
    assert math.isnan(x)


def test_bisect_degenerate_bracket_without_root_is_invalid():
    status, x = bisect(lambda x: x - 2.0, 1.0, 1.0)
    assert status == Status.INVALID_INPUT
    assert math.isnan(x)


@pytest.mark.parametrize(
    'x1, x2',
    [
        (math.nan, 2.0),
        (1.0, math.nan),
        (-math.inf, 2.0),
        (1.0, math.inf),
    ],
)
def test_bisect_non_finite_bracket_is_invalid(x1, x2):
    status, x = bisect(lambda x: x - 1.5, x1, x2)
    assert status == Status.INVALID_INPUT
    assert math.isnan(x)


@pytest.mark.parametrize('rtol', [0.0, -1e-12, math.nan, math.inf])
def test_bisect_invalid_rtol(rtol):
    status, x = bisect(lambda x: x - 1.5, 1.0, 2.0, rtol=rtol)
    assert status == Status.INVALID_INPUT
    assert math.isnan(x)


@pytest.mark.parametrize('max_iter', [0, -1])
def test_bisect_invalid_max_iter(max_iter):
    status, x = bisect(lambda x: x - 1.5, 1.0, 2.0, max_iter=max_iter)
    assert status == Status.INVALID_INPUT
    assert math.isnan(x)


@pytest.mark.parametrize('nan_at', ['x1', 'x2', 'interior'])
def test_bisect_nan_from_f_is_backend_error(nan_at):
    """A NaN residual must stop the search, never steer it."""

    def f(x):
        if (
            (nan_at == 'x1' and x == 1.0)
            or (nan_at == 'x2' and x == 2.0)
            or (nan_at == 'interior' and 1.0 < x < 2.0)
        ):
            return math.nan
        return x - 1.5

    status, x = bisect(f, 1.0, 2.0)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(x)


def test_bisect_nan_late_in_search_is_backend_error():
    def f(x):
        return math.nan if abs(x - 0.4) < 1e-3 else x - 0.4

    status, x = bisect(f, 0.0, 1.0)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(x)


def test_bisect_not_converged_returns_bracket_midpoint():
    root: float = 1.0 / 3.0
    f, calls = _counting(lambda x: x - root)
    status, x = bisect(f, 0.0, 1.0, max_iter=3)
    assert status == Status.NOT_CONVERGED
    # three halvings of a unit bracket leave a width of 1/8
    assert abs(x - root) <= 1.0 / 16.0
    assert 0.0 < x < 1.0
    assert len(calls) == 2 + 3


def test_bisect_converges_at_max_iter_boundary():
    """Exactly the halvings needed, and no more, must still report OK."""

    def f(x):
        return x - 1.0 / 3.0

    counted, calls = _counting(f)
    bisect(counted, 0.0, 1.0, rtol=1e-3)
    n: int = len(calls) - 2  # halvings needed
    status, _ = bisect(f, 0.0, 1.0, rtol=1e-3, max_iter=n)
    assert status == Status.OK
    status, _ = bisect(f, 0.0, 1.0, rtol=1e-3, max_iter=n - 1)
    assert status == Status.NOT_CONVERGED


def test_bisect_returns_status_and_float():
    status, x = bisect(lambda x: x * x - 2.0, 1, 2)
    assert type(status) is Status
    assert type(x) is float
