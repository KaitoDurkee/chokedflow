"""Backend protocol: the only contract between the solver and an EOS.

Conventions follow Bell (teqp) and NIST:

* molar basis: T in K, rho in mol/m^3, R universal (J/(mol-K)), M in kg/mol
* natural variables (T, rho, z); no reducing variables in the core
* Helmholtz groups, first index = order in 1/T, second = order in rho:

      Lambda_xy = (1/T)^x rho^y d^(x+y) alpha / (d(1/T)^x d rho^y)

* superscripts: r (residual), 0 (ideal gas), tot = 0 + r

A backend returns the ten residual groups and the four ideal-gas temperature
groups. The ideal-gas density groups are universal (Lambda^0_01 = 1,
Lambda^0_02 = -1, Lambda^0_03 = 2, mixed = 0) and are never returned.

Field order of ResidualGroups and IdealGroups is part of the public
specification. Array-based ports use double[10] and double[4] with the index
constants below (0-based; add 1 for MATLAB/Fortran).
"""

import math
from typing import NamedTuple, Protocol, Sequence

from chokedflow.status import Status

# Residual group indices: by total order, then descending 1/T order
I_R00, I_R10, I_R01, I_R20, I_R11, I_R02, I_R30, I_R21, I_R12, I_R03 = range(10)
# Ideal-gas temperature group indices
I_I00, I_I10, I_I20, I_I30 = range(4)


class ResidualGroups(NamedTuple):
    """Lambda^r_xy at one state. Order is fixed."""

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
    """Lambda^0_x0 at one state (temperature derivatives of the ideal-gas part)."""

    i00: float   # includes the ln(rho) term
    i10: float
    i20: float
    i30: float


class FluidConstants(NamedTuple):
    """Fixed per-fluid constants, read once when the backend is created. SI molar units."""

    R: float        # universal gas constant used by the EOS, J/(mol-K)
    M: float        # molar mass, kg/mol
    T_c: float      # critical temperature, K (nan if not applicable)
    p_c: float      # critical pressure, Pa (nan if not applicable)
    T_min: float    # EOS lower temperature limit, K
    T_max: float    # EOS upper temperature limit, K
    p_max: float    # EOS upper pressure limit, Pa


class Backend(Protocol):
    """Interface every property backend implements.

    Kernel methods return (status, value...) instead of raising, so the same
    control flow works in C, Fortran and MATLAB ports. Composition z is passed
    on every call (teqp style); pure fluids pass (1.0,).
    """

    name: str           # e.g. 'ideal', 'coolprop'
    version: str        # backend library version, recorded in results
    fluid_id: str       # canonical chokedflow fluid identifier

    def constants(self) -> FluidConstants:
        """Return fixed fluid constants (no EOS evaluation)."""
        ...

    def eval_groups(self, T: float, rho: float,
                    z: Sequence[float]) -> tuple[Status, ResidualGroups, IdealGroups]:
        """Evaluate all fourteen groups at (T, rho, z). One EOS evaluation."""
        ...

    def saturation_pressure(self, T: float, z: Sequence[float]) -> tuple[Status, float]:
        """Saturation (dew) pressure at T in Pa; NO_SATURATION if no two-phase region exists at T (T >= T_c, or an ideal gas)"""
        ...


# Sentinel records: NaN-filled on failure; zero residual for ideal gases
NAN: float = math.nan
NAN_RESIDUAL: ResidualGroups = ResidualGroups(*([NAN] * 10))
NAN_IDEAL: IdealGroups = IdealGroups(NAN, NAN, NAN, NAN)
ZERO_RESIDUAL: ResidualGroups = ResidualGroups(*([0.0] * 10))