"""Calorically perfect ideal-gas property backend.

The reduced Helmholtz energy is

    alpha^r = 0
    alpha^0 = ln(rho) - n ln(T) + c1 + c2 / T,    n = c_v / R = 1 / (gamma - 1)

where c1 and c2 set the reference state. They cancel in every solver
residual, so both are taken as zero. All residual groups are therefore
zero, and the ideal-gas groups are closed-form. Because the sonic state and
C* are then known exactly, this backend serves as a reference for testing
the solvers.

A thermally perfect variant, with c_p varying with temperature, would change
only the ideal-gas groups.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.protocol import (
    NAN,
    NAN_IDEAL,
    NAN_RESIDUAL,
    ZERO_RESIDUAL,
    FluidConstants,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.status import Status

R_UNIVERSAL = 8.31446261815324  # J/(mol-K), CODATA 2018 value


class IdealGasBackend:
    """Calorically perfect ideal-gas backend.

    Implements the Backend protocol for an ideal gas with constant heat
    capacities. The residual Helmholtz energy is zero, and the ideal-gas part
    is

        alpha^0 = ln(rho) - n ln(T),    n = c_v / R = 1 / (gamma - 1),

    with the reference-state constants set to zero.

    All groups are closed-form, so this backend serves as an exact baseline
    for testing the solvers.

    Attributes:
        name: Backend identifier, 'ideal'.
        version: Backend implementation version.
        fluid_id: Fluid label; any string (no properties are looked up).
        M: Molar mass, kg/mol.
        R: Universal gas constant, J/(mol-K).
        gamma: Ratio of specific heats, c_p / c_v.

    """

    name = 'ideal'
    version = '1'

    def __init__(
        self, fluid_id: str, *, M: float, gamma: float, R: float = R_UNIVERSAL
    ) -> None:
        """Create the backend and precompute the constant ideal-gas groups.

        Args:
            fluid_id: Fluid label, recorded in results. Any string; no
                properties are looked up.
            M: Molar mass, kg/mol. Keyword-only.
            gamma: Ratio of specific heats, c_p / c_v. Keyword-only.
            R: Universal gas constant, J/(mol-K). Defaults to the exact
                CODATA 2018 value. Keyword-only.

        Raises:
            ValueError: If gamma is not finite and > 1, or if M or R is
                not finite and > 0.

        """
        if not (math.isfinite(gamma) and gamma > 1.0):
            raise ValueError(f'gamma must be finite and > 1, got {gamma!r}')
        if not (math.isfinite(M) and M > 0.0):
            raise ValueError(f'M must be finite and > 0, got {M!r}')
        if not (math.isfinite(R) and R > 0.0):
            raise ValueError(f'R must be finite and > 0, got {R!r}')

        self.fluid_id = fluid_id
        self.M = M  # kg/mol
        self.R = R  # J/(mol-K); NOT specific gas constant
        self.gamma = gamma  # -, equal to c_p / c_v

        n: float = 1.0 / (gamma - 1.0)
        self._i10 = n  # -, Lambda^0_10 = c_v/R
        self._i20 = -n  # -, Lambda^0_20 = -c_v/R
        self._i30 = 2.0 * n  # -, Lambda^0_30 = 2 * c_v/R

    def constants(self) -> FluidConstants:
        """Return the fixed fluid constants.

        An ideal gas has no critical point and no equation-of-state limits,
        so T_c and p_c are NaN, T_min is 0, and T_max and p_max are
        infinite.

        Returns:
            Constants in SI molar units.

        """
        return FluidConstants(
            R=self.R,
            M=self.M,
            T_c=NAN,
            p_c=NAN,
            T_triple=NAN,
            p_triple=NAN,
            T_min=0.0,
            T_max=math.inf,
            p_max=math.inf,
        )

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        """Evaluate the Helmholtz groups at (T, rho).

        The residual groups are identically zero. The ideal-gas groups are

            Lambda^0_00 = ln(rho) - n ln(T)
            Lambda^0_10 = n
            Lambda^0_20 = -n
            Lambda^0_30 = 2n

        with n = c_v / R.

        Args:
            T: Temperature, K. Must be finite and > 0.
            rho: Molar density, mol/m^3. Must be finite and > 0.
            z: Mole fractions. Ignored (this backend represents a single
                fixed composition).

        Returns:
            A tuple (status, residual, ideal). On success, status is
            Status.OK, residual is ZERO_RESIDUAL, and ideal holds the four
            groups above. If T or rho is not finite and positive, status is
            Status.INVALID_INPUT and both group records are NaN-filled.

        """
        if not (0.0 < T < math.inf and 0.0 < rho < math.inf):
            return (Status.INVALID_INPUT, NAN_RESIDUAL, NAN_IDEAL)

        i00: float = math.log(rho) - self._i10 * math.log(T)  # Lambda^0_00
        return (
            Status.OK,
            ZERO_RESIDUAL,
            IdealGroups(i00, self._i10, self._i20, self._i30),
        )

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the saturation pressure at T.

        An ideal gas never condenses, so no saturation state exists.

        Args:
            T: Temperature, K.
            z: Mole fractions. Ignored.

        Returns:
            Always (Status.NO_SATURATION, nan).

        """
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        """Return the saturation temperature at p.

        An ideal gas never condenses, so no saturation state exists.

        Args:
            p: Pressure, Pa.
            z: Mole fractions. Ignored.

        Returns:
            Always (Status.NO_SATURATION, nan).

        """
        return (Status.NO_SATURATION, NAN)
