"""Backend protocol: the only contract between the solver and an EOS.

Conventions follow Bell (teqp) and NIST:

* Molar basis: T in K, rho in mol/m^3, R in J/(mol-K) (each equation of
  state's own value), M in kg/mol.
* Natural variables (T, rho, z); no reducing variables in the core.
* Helmholtz groups, first index = order in 1/T, second = order in rho:

      Lambda_xy = (1/T)^x rho^y d^(x+y) alpha / (d(1/T)^x d rho^y)

* Superscripts: r (residual), 0 (ideal gas), tot = 0 + r.

A backend returns the ten residual groups and the four ideal-gas
temperature groups. The ideal-gas density groups are universal
(Lambda^0_01 = 1, Lambda^0_02 = -1, Lambda^0_03 = 2, mixed = 0) and are
never returned.

The field order of ResidualGroups and IdealGroups is part of the public
specification. Array-based ports use double[10] and double[4] with the
index constants below (0-based; add 1 for MATLAB/Fortran).
"""

import math
from collections.abc import Sequence
from typing import NamedTuple, Protocol

from chokedflow.status import Status

# Residual group indices: by total order, then descending 1/T order
I_R00, I_R10, I_R01, I_R20, I_R11 = range(5)
I_R02, I_R30, I_R21, I_R12, I_R03 = range(5, 10)
# Ideal-gas temperature group indices
I_I00, I_I10, I_I20, I_I30 = range(4)


class ResidualGroups(NamedTuple):
    """Residual Helmholtz groups Lambda^r_xy at one state.

    Lambda^r_xy = (1/T)^x rho^y d^(x+y) alpha^r / (d(1/T)^x d rho^y). The
    field order is fixed: by total order, then descending order in 1/T.

    Attributes:
        r00: Lambda^r_00, the residual reduced Helmholtz energy.
        r10: Lambda^r_10.
        r01: Lambda^r_01.
        r20: Lambda^r_20.
        r11: Lambda^r_11.
        r02: Lambda^r_02.
        r30: Lambda^r_30.
        r21: Lambda^r_21.
        r12: Lambda^r_12.
        r03: Lambda^r_03.

    """

    r00: float
    r10: float
    r01: float
    r20: float
    r11: float
    r02: float
    r30: float
    r21: float
    r12: float
    r03: float


class IdealGroups(NamedTuple):
    """Ideal-gas temperature groups Lambda^0_x0 at one state.

    These are the temperature derivatives of the ideal-gas part,
    Lambda^0_x0 = (1/T)^x d^x alpha^0 / d(1/T)^x. The density groups of the
    ideal-gas part are universal constants and are not stored.

    Attributes:
        i00: Lambda^0_00, the ideal-gas reduced Helmholtz energy, including
            its ln(rho) term.
        i10: Lambda^0_10.
        i20: Lambda^0_20.
        i30: Lambda^0_30.

    """

    i00: float  # includes the ln(rho) term
    i10: float
    i20: float
    i30: float


class FluidConstants(NamedTuple):
    """Fixed per-fluid constants, read once when the backend is created.

    SI molar units throughout.

    Attributes:
        R: Gas constant of the equation of state, J/(mol-K). Each EOS
            has its own value.
        M: Molar mass, kg/mol.
        T_c: Critical temperature, K; NaN if not applicable.
        p_c: Critical pressure, Pa; NaN if not applicable.
        T_min: Lower temperature limit of the EOS, K.
        T_max: Upper temperature limit of the EOS, K.
        p_max: Upper pressure limit of the EOS, Pa.

    """

    R: float  # gas constant of the EOS, J/(mol-K)
    M: float  # molar mass, kg/mol
    T_c: float  # critical temperature, K (nan if not applicable)
    p_c: float  # critical pressure, Pa (nan if not applicable)
    T_triple: float  # triple-point temperature, K (nan if not applicable)
    p_triple: float  # triple-point pressure, Pa (nan if not applicable)
    T_min: float  # EOS lower temperature limit, K
    T_max: float  # EOS upper temperature limit, K
    p_max: float  # EOS upper pressure limit, Pa


class Backend(Protocol):
    """Interface every property backend implements.

    Kernel methods return (status, value, ...) instead of raising, so the
    same control flow works in C, Fortran, and MATLAB ports. Composition z
    is passed on every call (teqp style); pure fluids pass (1.0,).

    Attributes:
        name: Backend identifier, e.g. 'ideal' or 'coolprop'.
        version: Backend library version, recorded in results.
        fluid_id: Canonical chokedflow fluid identifier.

    """

    name: str  # e.g. 'ideal', 'coolprop'
    version: str  # backend library version, recorded in results
    fluid_id: str  # canonical chokedflow fluid identifier

    def constants(self) -> FluidConstants:
        """Return the fixed fluid constants, without an EOS evaluation.

        Returns:
            Constants in SI molar units.

        """
        ...

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        """Evaluate all fourteen groups at (T, rho, z).

        Exactly one EOS evaluation per call.

        Args:
            T: Temperature, K.
            rho: Molar density, mol/m^3.
            z: Mole fractions; (1.0,) for a pure fluid.

        Returns:
            A tuple (status, residual, ideal). If status is not OK, both
            group records are NaN-filled.

        """
        ...

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the saturation (dew) pressure at T.

        Args:
            T: Temperature, K.
            z: Mole fractions; (1.0,) for a pure fluid.

        Returns:
            A tuple (status, p_sat) with p_sat in Pa. Status is OK on
            success; INVALID_INPUT if T is not finite and positive;
            NO_SATURATION if no two-phase region exists at T (T >= T_c, or
            an ideal gas); OUT_OF_RANGE if T is below the triple point; or
            BACKEND_ERROR if the property library fails. p_sat is NaN
            whenever status is not OK.

        """
        ...

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the saturation (dew) temperature at p.

        Args:
            p: Pressure, Pa.
            z: Mole fractions; (1.0,) for a pure fluid.

        Returns:
            A tuple (status, T_sat) with T_sat in K. Status is OK on
            success; INVALID_INPUT if p is not finite and positive;
            NO_SATURATION if no two-phase region exists at p (p >= p_c, or
            an ideal gas); OUT_OF_RANGE if p is below the triple-point
            pressure, where only vapor and solid can coexist; or
            BACKEND_ERROR if the property library fails. T_sat is NaN
            whenever status is not OK.

        """
        ...

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the dynamic viscosity at (T, rho).

        Args:
            T: Temperature, K.
            rho: Molar density, mol/m^3.
            z: Mole fractions; (1.0,) for a pure fluid.

        Returns:
            A tuple (status, mu) with mu in Pa s. Status is OK on
            success; INVALID_INPUT if T or rho is not finite and
            positive; NO_VISCOSITY if the backend has no viscosity model
            for the fluid; or BACKEND_ERROR if the property library
            fails (including a state inside the saturation dome). mu is
            NaN whenever status is not OK.

        """
        ...


# Sentinel records: NaN-filled on failure; zero residual for ideal gases
NAN: float = math.nan
NAN_RESIDUAL: ResidualGroups = ResidualGroups(*([NAN] * 10))
NAN_IDEAL: IdealGroups = IdealGroups(NAN, NAN, NAN, NAN)
ZERO_RESIDUAL: ResidualGroups = ResidualGroups(*([0.0] * 10))
