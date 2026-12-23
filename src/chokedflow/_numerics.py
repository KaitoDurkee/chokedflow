from chokedflow.status import Status


def clamp(val: float, lo: float, hi: float) -> float:
    """Limit x to [lo, hi]. NaN passes through unchanged."""
    return lo if val < lo else (hi if val > hi else val)


def limit_step(dx: tuple[float, ...], max_step: float) -> tuple[float, ...]:
    """Scale dx so that max |dx_i| <= max_step, preserving direction."""
    m: float = max(abs(d) for d in dx)
    if m <= max_step:
        return dx
    s: float = max_step / m
    return tuple(s * d for d in dx)


def solve_2x2(j11: float, j12: float, j21: float, j22: float,
              b1: float, b2: float) -> tuple[Status, float, float]:
    """Solve [[j11, j12], [j21, j22]] x = b by Cramer's rule.

    Returns SINGULAR_JACOBIAN if |det| is below a scaled threshold.
    """
    raise NotImplementedError


def solve_4x4(J: tuple, b: tuple) -> tuple[Status, tuple]:
    """Gaussian elimination with partial pivoting for the RecoveryInput system."""
    raise NotImplementedError
