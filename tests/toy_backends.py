"""Test-only backends with exact, closed-form behavior.

These exist so the solvers can be tested on non-ideal gases before (and
independently of) the CoolProp backend.
"""

import math
from collections.abc import Sequence

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.backends.protocol import (
    NAN,
    NAN_IDEAL,
    NAN_RESIDUAL,
    FluidConstants,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.status import Status


class VirialBackend:
    """Ideal gas plus a constant second virial coefficient.

    alpha^r = B rho, with B independent of T. Then

        Lambda^r_00 = Lambda^r_01 = B rho,   all other residual groups = 0
        Z = 1 + B rho,   Q = 1 + 2 B rho
        p = rho R T (1 + B rho)

    so the density at (p, T) is the positive root of a quadratic:

        rho = (sqrt(1 + 4 B p / (R T)) - 1) / (2 B).

    For B < 0, p(rho) has a maximum p_max = -R T / (4 B) at the spinodal
    rho = -1 / (2 B), beyond which Q <= 0.
    """

    name = 'toy-virial'
    version = '1'

    def __init__(
        self,
        B: float,
        *,
        M: float = 0.016,
        gamma: float = 1.3,
        R: float = R_UNIVERSAL,
    ) -> None:
        self.fluid_id = 'toy'
        self.B = B
        self.R = R
        self._ideal = IdealGasBackend('toy', M=M, gamma=gamma, R=R)

    def constants(self) -> FluidConstants:
        return self._ideal.constants()

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        status, _, L0 = self._ideal.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN_RESIDUAL, NAN_IDEAL)
        b = self.B * rho
        Lr = ResidualGroups(b, 0.0, b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return (Status.OK, Lr, L0)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def exact_rho(self, p: float, T: float) -> float:
        """Closed-form density at (p, T), stable for small |B p / (R T)|."""
        x = 4.0 * self.B * p / (self.R * T)
        # (sqrt(1 + x) - 1) / (2B) rewritten to avoid cancellation
        return 2.0 * p / (self.R * T) / (1.0 + math.sqrt(1.0 + x))

    def p_max(self, T: float) -> float:
        """Spinodal pressure for B < 0."""
        return -self.R * T / (4.0 * self.B)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class FailingBackend:
    """Always reports a backend error, to test status propagation."""

    name = 'toy-failing'
    version = '1'
    fluid_id = 'toy'

    def constants(self) -> FluidConstants:
        return FluidConstants(
            R=R_UNIVERSAL,
            M=0.016,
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
        return (Status.BACKEND_ERROR, NAN_RESIDUAL, NAN_IDEAL)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.BACKEND_ERROR, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.BACKEND_ERROR, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.BACKEND_ERROR, NAN)


class NaNGroupBackend:
    """Ideal gas whose evaluations report OK but contain one NaN group.

    Simulates a backend fault that slips past its own status reporting, to
    check that solvers never report convergence on a NaN state.

    Args:
        field: Name of the group to replace with NaN, e.g. 'r02' (residual)
            or 'i00' (ideal).
    """

    name = 'toy-nan'
    version = '1'
    fluid_id = 'toy'

    def __init__(self, field: str, *, gamma: float = 1.4) -> None:
        self.field = field
        self._ideal = IdealGasBackend('toy', M=0.03, gamma=gamma)

    def constants(self) -> FluidConstants:
        return self._ideal.constants()

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        status, Lr, L0 = self._ideal.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, Lr, L0)
        if self.field in ResidualGroups._fields:
            Lr = Lr._replace(**{self.field: NAN})
        else:
            L0 = L0._replace(**{self.field: NAN})
        return (Status.OK, Lr, L0)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class LimitedBackend:
    """Ideal gas that reports finite EOS validity limits.

    The properties are exactly ideal everywhere; only constants() changes.
    This separates the range checks from the solve: with checks off, a state
    outside the limits still solves exactly.

    Args:
        T_min: Lower temperature limit, K.
        T_max: Upper temperature limit, K.
        p_max: Upper pressure limit, Pa.
        gamma: Ratio of specific heats.
    """

    name = 'toy-limited'
    version = '1'
    fluid_id = 'toy'

    def __init__(
        self,
        *,
        T_min: float = 200.0,
        T_max: float = 400.0,
        p_max: float = 1.0e7,
        gamma: float = 1.4,
    ) -> None:
        self._ideal = IdealGasBackend('toy', M=0.028, gamma=gamma)
        self._constants = self._ideal.constants()._replace(
            T_min=T_min, T_max=T_max, p_max=p_max
        )

    def constants(self) -> FluidConstants:
        return self._constants

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        return self._ideal.eval_groups(T, rho, z)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class SaturatingBackend:
    """Ideal gas with a prescribed saturation (dew) line.

    The properties are exactly ideal (gamma = 1.4), so the throat state is
    known in closed form: T* = T0 / 1.2 and p* = p0 (5/6)^3.5. The dew line
    is T_sat(p) = 100 K + (20 K) ln(p / 1e4 Pa) between the triple point
    (1e4 Pa, 100 K) and the critical point (1e7 Pa). This gives exact,
    controllable cases for every branch of the saturation checks.

    Args:
        T_min: Lower EOS temperature limit, K, for range-check precedence
            tests.
        fail: If True, saturation_temperature reports BACKEND_ERROR.
    """

    name = 'toy-saturating'
    version = '1'
    fluid_id = 'toy'
    T_TRIPLE = 100.0
    P_TRIPLE = 1.0e4
    P_CRIT = 1.0e7

    def __init__(
        self,
        *,
        T_min: float = 0.0,
        T_max: float = math.inf,
        fail: bool = False,
    ) -> None:
        self._ideal = IdealGasBackend('toy', M=0.028, gamma=1.4)
        self._fail = fail
        self._constants = self._ideal.constants()._replace(
            T_c=self.T_sat(self.P_CRIT),
            p_c=self.P_CRIT,
            T_triple=self.T_TRIPLE,
            p_triple=self.P_TRIPLE,
            T_min=T_min,
            T_max=T_max,
        )

    @classmethod
    def T_sat(cls, p: float) -> float:
        return cls.T_TRIPLE + 20.0 * math.log(p / cls.P_TRIPLE)

    def constants(self) -> FluidConstants:
        return self._constants

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        return self._ideal.eval_groups(T, rho, z)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)  # not used by the solvers

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        if self._fail:
            return (Status.BACKEND_ERROR, NAN)
        if not (0.0 < p < math.inf):
            return (Status.INVALID_INPUT, NAN)
        if p >= self.P_CRIT:
            return (Status.NO_SATURATION, NAN)
        if p < self.P_TRIPLE:
            return (Status.OUT_OF_RANGE, NAN)
        return (Status.OK, self.T_sat(p))

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class CriticalPointBackend:
    """Ideal gas that reports a finite critical point and no saturation.

    The properties are exactly ideal everywhere (so the throat state is
    known in closed form), and saturation_temperature always reports
    NO_SATURATION, so only the compressed-liquid check can flag a state.
    With checks off, a state flagged as compressed liquid still solves
    exactly.

    Args:
        T_c: Critical temperature, K.
        p_c: Critical pressure, Pa.
        gamma: Ratio of specific heats.
    """

    name = 'toy-critical'
    version = '1'
    fluid_id = 'toy'

    def __init__(self, *, T_c: float, p_c: float, gamma: float = 1.4) -> None:
        self._ideal = IdealGasBackend('toy', M=0.028, gamma=gamma)
        self._constants = self._ideal.constants()._replace(T_c=T_c, p_c=p_c)

    def constants(self) -> FluidConstants:
        return self._constants

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        return self._ideal.eval_groups(T, rho, z)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class NegativeCvBackend:
    """Ideal gas plus a temperature-only residual that drives c_v negative.

    alpha^r = kappa / T^2, independent of density. With u = 1/T,

        Lambda^r_00 = kappa u^2,   Lambda^r_10 = Lambda^r_20 = 2 kappa u^2,
        all other residual groups = 0,

    which satisfies the closure rules exactly. Then Z = Q = B = 1 and

        C = c_v / R = 1 / (gamma - 1) - 2 kappa / T^2,

    so C <= 0 (thermally unstable) for T <= T_flip = sqrt(2 kappa (gamma -
    1)), while the density at (p, T) is still p / (R T).

    Args:
        kappa: Coefficient of the residual term, K^2.
        gamma: Ratio of specific heats of the ideal-gas part.
    """

    name = 'toy-negative-cv'
    version = '1'
    fluid_id = 'toy'

    def __init__(self, kappa: float, *, gamma: float = 1.4) -> None:
        self.kappa = kappa
        self.gamma = gamma
        self._ideal = IdealGasBackend('toy', M=0.028, gamma=gamma)

    @property
    def T_flip(self) -> float:
        """Temperature at which C = 0, K."""
        return math.sqrt(2.0 * self.kappa * (self.gamma - 1.0))

    def constants(self) -> FluidConstants:
        return self._ideal.constants()

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        status, _, L0 = self._ideal.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN_RESIDUAL, NAN_IDEAL)
        a = self.kappa / (T * T)
        Lr = ResidualGroups(
            a, 2.0 * a, 0.0, 2.0 * a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        return (Status.OK, Lr, L0)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)


class ThirdVirialBackend:
    """Ideal gas plus constant second and third virial coefficients.

    alpha^r = B rho + C3 rho^2 / 2, with B and C3 independent of T. Then

        Lambda^r_00 = B rho + C3 rho^2 / 2
        Lambda^r_01 = B rho + C3 rho^2
        Lambda^r_02 = C3 rho^2,   all other residual groups = 0
        Z = 1 + B rho + C3 rho^2,   Q = 1 + 2 B rho + 3 C3 rho^2

    With B < 0 and C3 > 0, Z < 0 (negative pressure) on an interval of
    density where Q > 0 and C (ideal) > 0: a stable state under tension.
    For B = -3e-4 m^3/mol and C3 = 2e-8 m^6/mol^2, Z < 0 for
    5000 < rho < 10000 mol/m^3.

    Args:
        B: Second virial coefficient, m^3/mol.
        C3: Third virial coefficient, m^6/mol^2.
        M: Molar mass, kg/mol.
        gamma: Ratio of specific heats of the ideal-gas part.
    """

    name = 'toy-third-virial'
    version = '1'
    fluid_id = 'toy'

    def __init__(
        self, B: float, C3: float, *, M: float = 0.016, gamma: float = 1.3
    ) -> None:
        self.B = B
        self.C3 = C3
        self._ideal = IdealGasBackend('toy', M=M, gamma=gamma)

    def constants(self) -> FluidConstants:
        return self._ideal.constants()

    def eval_groups(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, ResidualGroups, IdealGroups]:
        status, _, L0 = self._ideal.eval_groups(T, rho, z)
        if status != Status.OK:
            return (status, NAN_RESIDUAL, NAN_IDEAL)
        b = self.B * rho
        c = self.C3 * rho * rho
        Lr = ResidualGroups(
            b + 0.5 * c, 0.0, b + c, 0.0, 0.0, c, 0.0, 0.0, 0.0, 0.0
        )
        return (Status.OK, Lr, L0)

    def saturation_pressure(
        self, T: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def saturation_temperature(
        self, p: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_SATURATION, NAN)

    def viscosity(
        self, T: float, rho: float, z: Sequence[float]
    ) -> tuple[Status, float]:
        return (Status.NO_VISCOSITY, NAN)
