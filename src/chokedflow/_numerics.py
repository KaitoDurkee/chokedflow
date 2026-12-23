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