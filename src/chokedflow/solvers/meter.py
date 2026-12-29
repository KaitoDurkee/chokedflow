"""Meter helpers shared by the mode solvers.

Record the meter on a Result and form the actual mass flow from the ideal
throat mass flux. Neither function raises: a meter is recorded before the
solver validates it, so even an invalid one must be recordable.
"""

import math

from chokedflow.backends.protocol import NAN
from chokedflow.inputs import Meter
from chokedflow.results import Result


def record_meter(res: Result, meter: Meter | None) -> None:
    """Record the meter, or the values used without one, on a result.

    With a meter, d, D, and Cd are copied, and beta = d / D is recorded if
    D is positive (0 for D = inf), NaN otherwise. Without a meter, d and D
    are NaN, and beta = 0 and Cd = 1: the values the solve uses for an
    infinite upstream area and an ideal meter.

    Args:
        res: Result to update in place.
        meter: Meter geometry and discharge coefficient, or None.

    """
    if meter is None:
        res.d = NAN
        res.D = NAN
        res.beta = 0.0
        res.Cd = 1.0
        return
    res.d = meter.d  # m
    res.D = meter.D  # m
    res.Cd = meter.Cd
    if meter.D > 0.0:
        res.beta = meter.d / meter.D
    else:
        res.beta = NAN


def mass_flow(G_star: float, meter: Meter | None) -> float:
    """Return the actual mass flow through the meter.

    mdot = Cd A* G*, with A* = pi d^2 / 4 the geometric throat area.

    Args:
        G_star: Ideal throat mass flux, kg/(m^2 s).
        meter: Meter geometry and discharge coefficient, or None.

    Returns:
        The mass flow in kg/s, or NaN without a meter.

    """
    if meter is None:
        return NAN
    d2: float = meter.d * meter.d  # m^2
    return meter.Cd * 0.25 * math.pi * d2 * G_star  # kg/s
