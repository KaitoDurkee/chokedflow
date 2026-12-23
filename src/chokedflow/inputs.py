"""Input records, one class per input mode. SI units, no validation on construction.

The input class identifies the mode; ports use an integer mode id instead.
"""

from dataclasses import dataclass

MODE_STAGNATION = 1


@dataclass(frozen=True, slots=True)
class StagnationInput:
    """Mode 1: upstream stagnation state."""

    p0: float   # Pa
    T0: float   # K

    mode = MODE_STAGNATION
