"""CoolProp property backend (HEOS by default).

Supported fluids and the names they can be given (canonical IDs, CoolProp
and REFPROP names, and chemical formulas) are defined in
chokedflow.backends.fluid_names; this module maps each canonical ID to
CoolProp's own fluid name. The constants reported for a fluid, including
its gas constant R, are those of its own equation of state.

Each instance holds one CoolProp AbstractState and is not thread-safe:
create one backend per thread. eval_groups performs exactly one
update(DmolarT_INPUTS, rho, T) call, then reads tau, delta, and the
derivatives of alpha^r and alpha^0.

The Lambda groups are assembled from CoolProp's reduced derivatives. The
reducing scale factors cancel, so

    Lambda^r_xy = tau^x delta^y d^(x+y) alpha^r / (d tau^x d delta^y)
    Lambda^0_x0 = tau^x d^x alpha^0 / d tau^x

CoolProp's method names list delta before tau: d3alphar_dDelta_dTau2 is
x = 2, y = 1, i.e. Lambda^r_21 (r21), not r12.

CoolProp reports failures as ValueError. eval_groups and
saturation_pressure catch only that type and return BACKEND_ERROR, so a
programming error (such as a misspelled method) still raises where it
occurs instead of being reported as a property failure.
"""

import math
from collections.abc import Sequence

import CoolProp
from CoolProp import CoolProp as CP

from chokedflow.backends.fluid_names import canonical_fluid_id
from chokedflow.backends.protocol import (
    NAN,
    NAN_IDEAL,
    NAN_RESIDUAL,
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

    Supports the fluids listed in chokedflow.backends.fluid_names.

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
            fluid_id: Fluid name or formula, e.g. 'methane', 'Methane',
                'CH4', or 'CarbonDioxide'; resolved to the canonical ID.
            eos: CoolProp backend string. 'HEOS' (default) uses CoolProp's
                Helmholtz equations of state; 'REFPROP' would route the same
                calls through REFPROP where it is installed.

        Raises:
            ValueError: If fluid_id is not a known fluid, or CoolProp cannot
                create the state.

        """
        self.fluid_id: str = canonical_fluid_id(fluid_id)
        try:
            self._state: CP.AbstractState = CP.AbstractState(
                eos, _COOLPROP_NAMES[self.fluid_id]
            )
        except Exception as err:
            raise ValueError(
                f'cannot create CoolProp state with eos={eos!r}: {err}'
            ) from err
        self.version: str = CoolProp.__version__
        self._constants: FluidConstants = FluidConstants(
            R=self._state.gas_constant(),  # J/(mol-K)
            M=self._state.molar_mass(),  # kg/mol
            T_c=self._state.T_critical(),  # K
            p_c=self._state.p_critical(),  # Pa
            T_min=self._state.Tmin(),  # K
            T_max=self._state.Tmax(),  # K
            p_max=self._state.pmax(),  # Pa
        )
        # Use the triple point temperature as the lower bound for saturation
        self._T_triple: float = self._state.Ttriple()  # K

    def constants(self) -> FluidConstants:
        """Return the fluid constants cached at construction.

        R and M are molar, taken from the equation of state itself so that
        they are consistent with its groups.

        Returns:
            Constants in SI molar units.

        """
        return self._constants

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
        if not (0.0 < T < math.inf and 0.0 < rho < math.inf):
            return (Status.INVALID_INPUT, NAN_RESIDUAL, NAN_IDEAL)

        try:
            self._state.update(CP.DmolarT_INPUTS, rho, T)
            t: float = self._state.tau()
            t2: float = t * t
            t3: float = t2 * t

            d: float = self._state.delta()
            d2: float = d * d
            d3: float = d2 * d

            r00: float = self._state.alphar()
            r10: float = t * self._state.dalphar_dTau()
            r01: float = d * self._state.dalphar_dDelta()
            r20: float = t2 * self._state.d2alphar_dTau2()
            r11: float = t * d * self._state.d2alphar_dDelta_dTau()
            r02: float = d2 * self._state.d2alphar_dDelta2()
            r30: float = t3 * self._state.d3alphar_dTau3()
            r21: float = t2 * d * self._state.d3alphar_dDelta_dTau2()
            r12: float = t * d2 * self._state.d3alphar_dDelta2_dTau()
            r03: float = d3 * self._state.d3alphar_dDelta3()

            i00: float = self._state.alpha0()
            i10: float = t * self._state.dalpha0_dTau()
            i20: float = t2 * self._state.d2alpha0_dTau2()
            i30: float = t3 * self._state.d3alpha0_dTau3()
        except ValueError:
            return (Status.BACKEND_ERROR, NAN_RESIDUAL, NAN_IDEAL)

        return (
            Status.OK,
            ResidualGroups(r00, r10, r01, r20, r11, r02, r30, r21, r12, r03),
            IdealGroups(i00, i10, i20, i30),
        )

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the vapor (dew) pressure at T via a Q = 1, T update.

        Args:
            T: Temperature, K.
            z: Mole fractions. Ignored for a pure fluid.

        Returns:
            A tuple (status, p_sat) with p_sat in Pa. Status is OK on
            success; INVALID_INPUT if T is not finite and positive;
            NO_SATURATION if T >= T_c; OUT_OF_RANGE if T is below the
            triple point, where CoolProp would extrapolate; or
            BACKEND_ERROR if CoolProp fails. p_sat is NaN whenever
            status is not OK.

        """
        if not (0.0 < T < math.inf):
            return (Status.INVALID_INPUT, NAN)
        if T >= self._constants.T_c:
            return (Status.NO_SATURATION, NAN)
        if T < self._T_triple:
            return (Status.OUT_OF_RANGE, NAN)

        try:
            self._state.update(CP.QT_INPUTS, 1.0, T)
            p_sat: float = self._state.p()  # Pa
        except ValueError:
            return (Status.BACKEND_ERROR, NAN)

        return (Status.OK, p_sat)
