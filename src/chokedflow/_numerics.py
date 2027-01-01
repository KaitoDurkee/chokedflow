"""Small numerical helpers for the kernel solvers.

Plain-float functions with no dependencies beyond the standard library, so
they translate directly to other languages.
"""

import math
from collections.abc import Callable

from chokedflow.backends.protocol import NAN
from chokedflow.status import Status

# Relative determinant threshold, about 50 machine epsilons
SINGULAR_EPS: float = 1e-14


def clamp(val: float, lo: float, hi: float) -> float:
    """Limit val to [lo, hi]. NaN passes through unchanged."""
    return lo if val < lo else (hi if val > hi else val)


def limit_step(dx: tuple[float, ...], max_step: float) -> tuple[float, ...]:
    """Scale dx so that max |dx_i| <= max_step, preserving direction."""
    m: float = max(abs(d) for d in dx)
    if m <= max_step:
        return dx
    s: float = max_step / m
    return tuple(s * d for d in dx)


def solve_2x2(
    j11: float,
    j12: float,
    j21: float,
    j22: float,
    b1: float,
    b2: float,
    *,
    eps: float = SINGULAR_EPS,
) -> tuple[Status, float, float]:
    """Solve [[j11, j12], [j21, j22]] x = (b1, b2) by Cramer's rule.

    The determinant is computed with Kahan's fused-multiply-add algorithm,
    which is accurate even under severe cancellation. The matrix is treated
    as singular when |det| <= eps * (|j11 j22| + |j12 j21|), a test relative
    to the size of the entries and therefore independent of their scale.
    A NaN entry is also treated as singular.

    This detects singular or numerically singular matrices; it is not a
    condition-number test.

    Args:
        j11: Matrix entry, row 1, column 1.
        j12: Matrix entry, row 1, column 2.
        j21: Matrix entry, row 2, column 1.
        j22: Matrix entry, row 2, column 2.
        b1: Right-hand side, row 1.
        b2: Right-hand side, row 2.
        eps: Relative singularity threshold. Keyword-only.

    Returns:
        (Status.OK, x1, x2) on success, or (Status.SINGULAR_JACOBIAN, nan,
        nan) if the matrix is singular by the test above.

    """
    # Kahan's algorithm to minimize det calculation floating point error
    w = j12 * j21
    e = math.fma(-j12, j21, w)  # rounding error of w
    det = math.fma(j11, j22, -w) + e

    scale: float = abs(j11 * j22) + abs(w)
    if not (abs(det) > eps * scale):
        # Singular, numerically singular, or NaN
        return (Status.SINGULAR_JACOBIAN, NAN, NAN)
    inv: float = 1.0 / det

    x1: float = (b1 * j22 - j12 * b2) * inv
    x2: float = (j11 * b2 - b1 * j21) * inv

    return (Status.OK, x1, x2)


def solve_4x4(
    J: tuple[float, ...], b: tuple[float, ...]
) -> tuple[Status, tuple[float, ...]]:
    """Not implemented yet: reserved for recovery-temperature inputs."""
    raise NotImplementedError


def bisect(
    f: Callable[[float], float],
    x1: float,
    x2: float,
    *,
    rtol: float = 1e-12,
    max_iter: int = 100,
) -> tuple[Status, float]:
    """Find a root of f in the bracket between x1 and x2 by bisection.

    f(x1) and f(x2) must have opposite signs; x1 and x2 may be given in
    either order. Each iteration evaluates f once, at the midpoint of the
    bracket, and keeps the half in which the sign changes. The search stops
    when |x_pos - x_neg| <= rtol * max(|x_neg|, |x_pos|), where x_neg and
    x_pos are the current bracket ends with f < 0 and f > 0, and returns the
    midpoint of that bracket, whose relative error is then at most about
    rtol / 2. If f is exactly zero at an endpoint or a midpoint, that point
    is returned at once.

    The tolerance is relative only, so a root at x = 0 cannot meet it; the
    search then ends with NOT_CONVERGED. If f changes sign without passing
    through zero, as at a jump, the search converges to the point where the
    sign changes.

    Args:
        f: Function of one variable. It is called once at each end of the
            bracket and once per iteration, and should return NaN, not
            raise, when it fails.
        x1: One end of the bracket.
        x2: The other end of the bracket.
        rtol: Relative tolerance on the width of the bracket. Keyword-only.
        max_iter: Maximum number of bisection iterations. Keyword-only.

    Returns:
        A tuple (status, x). Status is OK when a root is found to within
        rtol or exactly; INVALID_INPUT if x1 or x2 is not finite, rtol is not
        finite and positive, max_iter is less than 1, or f(x1) and f(x2)
        have the same sign; BACKEND_ERROR if f returns NaN; or NOT_CONVERGED
        if max_iter iterations do not meet the tolerance. x is the root on
        OK, the midpoint of the last bracket on NOT_CONVERGED, and NaN
        otherwise.

    """
    if not (-math.inf < x1 < math.inf):
        return (Status.INVALID_INPUT, NAN)
    if not (-math.inf < x2 < math.inf):
        return (Status.INVALID_INPUT, NAN)
    if not (0.0 < rtol < math.inf):
        return (Status.INVALID_INPUT, NAN)
    if not (max_iter >= 1):
        return (Status.INVALID_INPUT, NAN)

    f_x1: float = f(x1)
    f_x2: float = f(x2)

    if f_x1 == 0.0:
        return (Status.OK, x1)
    if f_x2 == 0.0:
        return (Status.OK, x2)
    if not (f_x1 == f_x1):  # NaN check
        return (Status.BACKEND_ERROR, NAN)
    if not (f_x2 == f_x2):  # NaN check
        return (Status.BACKEND_ERROR, NAN)
    if (f_x1 < 0.0) == (f_x2 < 0.0):
        # Sign is the same between f(x1) and f(x2)
        return (Status.INVALID_INPUT, NAN)

    x_neg: float
    x_pos: float
    if f_x1 < 0.0:
        x_neg = x1
        x_pos = x2
    else:  # f_x1 > 0.0
        x_neg = x2
        x_pos = x1

    # Bisection search
    for _ in range(max_iter):
        x_mid: float = 0.5 * (x_neg + x_pos)
        f_mid: float = f(x_mid)
        if not (f_mid == f_mid):  # NaN check
            return (Status.BACKEND_ERROR, NAN)
        if f_mid == 0.0:
            return (Status.OK, x_mid)
        if f_mid < 0.0:
            x_neg = x_mid
        else:  # f_mid > 0.0
            x_pos = x_mid
        if abs(x_pos - x_neg) <= rtol * max(abs(x_neg), abs(x_pos)):
            return (Status.OK, 0.5 * (x_neg + x_pos))
    # max_iter has been exceeded
    return (Status.NOT_CONVERGED, 0.5 * (x_neg + x_pos))
