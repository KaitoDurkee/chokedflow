"""Small dense linear solves written out explicitly (no library dependency)."""

from chokedflow.status import Status


def solve_2x2(j11: float, j12: float, j21: float, j22: float,
              b1: float, b2: float) -> tuple[Status, float, float]:
    """Solve [[j11, j12], [j21, j22]] x = b by Cramer's rule.

    Returns SINGULAR_JACOBIAN if |det| is below a scaled threshold.
    """
    raise NotImplementedError


def solve_4x4(J: tuple, b: tuple) -> tuple[Status, tuple]:
    """Gaussian elimination with partial pivoting for the Mode 3 system."""
    raise NotImplementedError
