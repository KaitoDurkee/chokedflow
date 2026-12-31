"""Input records: measured upstream conditions and instrument descriptions.

SI units throughout.

Each input class describes one way of specifying the upstream thermodynamic
state and identifies its solver through a Mode. Inputs hold only measured
state. The instruments are described separately, so one description can
serve a whole batch of runs:

- Meter: the flow restriction's geometry and discharge coefficient.
- TemperatureProbe: the temperature probe's recovery factor.

Records are plain containers: nothing is validated on construction. Validity
checks are applied by the solvers according to the requested check flags.
"""

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar


class Mode(IntEnum):
    """Input mode, identifying which solver an input uses.

    The integer values are part of the public specification: they are used by
    array-based ports and appear in stored output. Never renumber or reuse a
    value; append new modes only.

    The member name ('STAGNATION', 'STATIC', or 'RECOVERY') is the text form
    used in tabular output; Mode[name] maps it back.

    """

    STAGNATION = 1  # p0, T0
    STATIC = 2  # p1, T1; uses Meter
    RECOVERY = 3  # p1, T_rec; uses Meter and TemperatureProbe


@dataclass(frozen=True, slots=True)
class StagnationInput:
    """Upstream stagnation state.

    Use when the stagnation pressure and temperature are known directly, for
    example from a large plenum where the approach velocity is negligible.
    The Meter does not affect the sonic-state solve for this input type; it
    sets the mass flow.

    Attributes:
        p0: Stagnation pressure, Pa.
        T0: Stagnation temperature, K.

    """

    p0: float  # Pa
    T0: float  # K

    mode: ClassVar[Mode] = Mode.STAGNATION


@dataclass(frozen=True, slots=True)
class StaticInput:
    """Upstream static state at the pressure tap (station 1).

    Use when the static pressure and static temperature are measured in the
    upstream pipe. The approach velocity is solved for, so the Meter's
    diameter ratio d / D and discharge coefficient are used in the
    sonic-state solve.

    Attributes:
        p1: Static pressure at station 1, Pa.
        T1: Static temperature at station 1, K.

    """

    p1: float  # Pa
    T1: float  # K

    mode: ClassVar[Mode] = Mode.STATIC


@dataclass(frozen=True, slots=True)
class RecoveryInput:
    """Upstream static pressure and probe recovery temperature (station 1).

    Use when the temperature is measured with a probe that partially
    recovers the flow's kinetic energy. The static temperature and approach
    velocity are solved for together with the sonic state, using the Meter
    and the TemperatureProbe's recovery factor.

    Attributes:
        p1: Static pressure at station 1, Pa.
        T_rec: Probe recovery temperature, K.

    """

    p1: float  # Pa
    T_rec: float  # K

    mode: ClassVar[Mode] = Mode.RECOVERY


@dataclass(frozen=True, slots=True)
class Meter:
    """Flow meter geometry and discharge coefficient.

    Describes the restriction (critical flow venturi, nozzle, or orifice),
    not the flow. The defaults, D = inf and Cd = 1, give an ideal meter fed
    from an infinite upstream area, for which the static and recovery modes
    reduce to the stagnation solve.

    Attributes:
        d: Geometric throat diameter, m. Sets the throat area
            A* = pi d^2 / 4 used for the mass flow.
        D: Upstream internal pipe diameter at the pressure tap, m; inf for
            an infinite upstream area.
        Cd: Discharge coefficient, the ratio of actual to ideal mass flow.
            A constant for now; a correlation or model may replace it later.

    """

    d: float  # m
    D: float = math.inf  # m; inf = infinite upstream area
    Cd: float = 1.0  # actual / ideal mass flow

    @property
    def beta(self) -> float:
        """Diameter ratio d / D (dimensionless); 0 when D is inf."""
        return self.d / self.D


@dataclass(frozen=True, slots=True)
class TemperatureProbe:
    """Temperature probe used with recovery-temperature inputs.

    Describes the instrument, not the flow. The recovery factor is defined
    in enthalpy:

        r = (h_rec - h1) / (h0 - h1),

    which equals the temperature form (T_rec - T1) / (T0 - T1) only for
    constant c_p. r = 0 reads the static temperature and r = 1 reads the
    stagnation temperature. The recovery enthalpy h_rec is evaluated at
    (p1, T_rec).

    The default, r = 1, is a probe that reads stagnation temperature.

    Attributes:
        r: Recovery factor (enthalpy-based). Dimensionless; expected
            0 <= r <= 1. A constant for now; a model of its dependence on
            Mach and Reynolds number may replace it later.

    """

    r: float = 1.0  # (h_rec - h1) / (h0 - h1)
