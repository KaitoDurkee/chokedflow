"""CoolProp backend (HEOS by default).

Holds one AbstractState per instance. Not thread-safe: create one backend per
thread. eval_groups performs exactly one update(DmolarT_INPUTS, rho, T) call,
then reads tau, delta and the alpha^r / alpha^0 derivatives.

Assembly (scale factors cancel, so tau-delta derivatives give the Lambda groups):

    Lambda^r_xy = tau^x delta^y d^(x+y) alphar / (d tau^x d delta^y)
    Lambda^0_x0 = tau^x d^x alpha0 / d tau^x

Note CoolProp's method names put delta first (d3alphar_dDelta_dTau2 is
x = 2, y = 1, i.e. r21).
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import (
    FluidConstants,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.status import Status

# Canonical chokedflow fluid id -> CoolProp fluid string
_FLUID_NAMES = {
    'oxygen': 'Oxygen',
    'methane': 'Methane',
    'nitrogen': 'Nitrogen',
    'hydrogen': 'Hydrogen',
}


class CoolPropBackend:
    name = 'coolprop'

    def __init__(self, fluid_id: str, eos: str = 'HEOS') -> None:
        """Create the AbstractState and cache FluidConstants (molar R and M)."""
        self.fluid_id = fluid_id
        self.version = ''
        raise NotImplementedError

    def constants(self) -> FluidConstants:
        """Return cached constants."""
        raise NotImplementedError

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        """One update, then assemble fourteen groups.

        Pure fluids ignore z. Catch CoolProp exceptions here and return
        BACKEND_ERROR; nothing above this layer should see one.
        """
        raise NotImplementedError

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Vapor pressure via a Q = 1, T update."""
        raise NotImplementedError
