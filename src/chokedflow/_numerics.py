"""Small numerical helpers for the kernel solvers.

Plain-float functions with no dependencies beyond the standard library, so
they translate directly to other languages.
"""

import math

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


def solve_4x4(J: tuple, b: tuple) -> tuple[Status, tuple]:
    """Gaussian elimination with partial pivoting."""
    raise NotImplementedError
