"""CoolProp property backend (HEOS by default).

Each instance holds one CoolProp AbstractState and is not thread-safe:
create one backend per thread. eval_groups performs exactly one
update(DmolarT_INPUTS, rho, T) call, then reads tau, delta and the
derivatives of alpha^r and alpha^0.

The Lambda groups are assembled from CoolProp's reduced derivatives. The
reducing scale factors cancel, so

    Lambda^r_xy = tau^x delta^y d^(x+y) alpha^r / (d tau^x d delta^y)
    Lambda^0_x0 = tau^x d^x alpha^0 / d tau^x

CoolProp's method names list delta before tau: d3alphar_dDelta_dTau2 is
x = 2, y = 1, i.e. Lambda^r_21 (r21), not r12.
"""

from collections.abc import Sequence

from chokedflow.backends.protocol import (
    FluidConstants,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.status import Status

# Canonical chokedflow fluid id -> CoolProp fluid string
_COOLPROP_NAMES: dict[str, str] = {
    'air': 'Air',
    'argon': 'Argon',
    'carbon_dioxide': 'CarbonDioxide',
    'helium': 'Helium',
    'hydrogen': 'Hydrogen',
    'methane': 'Methane',
    'nitrogen': 'Nitrogen',
    'nitrous_oxide': 'NitrousOxide',
    'oxygen': 'Oxygen',
    'water': 'Water',
}


class CoolPropBackend:
    """Backend protocol implementation using CoolProp.

    Attributes:
        name: Backend identifier, 'coolprop'.
        version: CoolProp version string, recorded in results.
        fluid_id: Canonical chokedflow fluid identifier.

    """

    name = 'coolprop'

    def __init__(self, fluid_id: str, eos: str = 'HEOS') -> None:
        """Create the AbstractState and cache the fluid constants.

        Construction is setup, not kernel code, so failures raise.

        Args:
            fluid_id: Canonical chokedflow fluid identifier, e.g. 'methane'.
            eos: CoolProp backend string. 'HEOS' (default) uses CoolProp's
                Helmholtz equations of state; 'REFPROP' would route the same
                calls through REFPROP where it is installed.

        Raises:
            ValueError: If fluid_id is not a known fluid, or CoolProp cannot
                create the state.

        """
        self.fluid_id = fluid_id
        self.version = ''
        raise NotImplementedError

    def constants(self) -> FluidConstants:
        """Return the fluid constants cached at construction.

        R and M are molar, taken from the equation of state itself so that
        they are consistent with its groups.

        Returns:
            Constants in SI molar units.

        """
        raise NotImplementedError

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        """Evaluate all fourteen groups at (T, rho) with one CoolProp update.

        CoolProp exceptions are caught here and reported as BACKEND_ERROR;
        nothing above this layer sees one.

        Args:
            T: Temperature, K. Must be finite and > 0.
            rho: Molar density, mol/m^3. Must be finite and > 0.
            z: Mole fractions. Ignored for a pure fluid.

        Returns:
            A tuple (status, residual, ideal). Status is OK on success,
            INVALID_INPUT if T or rho is not finite and positive, or
            BACKEND_ERROR if CoolProp fails; both group records are
            NaN-filled whenever status is not OK.

        """
        raise NotImplementedError

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the vapor (dew) pressure at T via a Q = 1, T update.

        Args:
            T: Temperature, K.
            z: Mole fractions. Ignored for a pure fluid.

        Returns:
            A tuple (status, p_sat) with p_sat in Pa. Status is
            NO_SATURATION, with p_sat NaN, if T >= T_c; BACKEND_ERROR,
            with p_sat NaN, if CoolProp fails (for example below the
            triple point).

        """
        raise NotImplementedError
