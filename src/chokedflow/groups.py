"""Auxiliary groups, properties, and log-derivatives (pure functions).

No EOS calls: every function takes the Helmholtz groups (and T, rho) and
returns numbers, so it can be tested in isolation and translated line by
line.

Contents:

- Derived: the auxiliary groups, properties, and log-derivatives at a
  state.
- derived(): computes a Derived from one set of groups.
- mechanically_stable(): tests (dp/drho)_T > 0.
- NAN_DERIVED: NaN-filled Derived returned for failed evaluations.

Log-derivatives are taken in the natural variables:

    D_tau   = d/d ln(1/T) at constant rho   (= -d/d ln T)
    D_delta = d/d ln(rho) at constant T
"""

from typing import NamedTuple

from chokedflow.backends.protocol import (
    NAN,
    NAN_IDEAL,
    NAN_RESIDUAL,
    IdealGroups,
    ResidualGroups,
)


class Derived(NamedTuple):
    """Auxiliary groups, properties, and log-derivatives at one state.

    All fields are dimensionless except g. S and H depend on the backend's
    reference state; every other field is independent of it.
    Log-derivatives use D_tau = d/d ln(1/T) at constant rho and
    D_delta = d/d ln(rho) at constant T.

    Attributes:
        Z: Compressibility factor, p / (rho R T).
        Q: (dp/drho)_T / (R T); Q > 0 for a mechanically stable state.
        B: (dp/dT)_rho / (rho R).
        C: Isochoric heat capacity, c_v / R.
        S: Entropy, s / R.
        H: Enthalpy, h / (R T).
        W: Sound-speed group, M a^2 / (R T); equals gamma for an ideal gas.
        E: H + W / 2, the enthalpy plus sonic kinetic energy over R T.
        g: Mass-flux group rho^2 T W, mol^2 K / m^6; G*^2 = M R g at the
            throat.
        Dt_H: D_tau H.
        Dd_H: D_delta H.
        Dt_W: D_tau W.
        Dd_W: D_delta W.
        Dt_E: D_tau E.
        Dd_E: D_delta E.
        Dt_g: D_tau g.
        Dd_g: D_delta g.

    """

    # auxiliary groups
    Z: float  # p / (rho R T)
    Q: float  # (dp/drho)_T / (R T)
    B: float  # (dp/dT)_rho / (rho R)
    C: float  # c_v / R
    # properties
    S: float  # s / R
    H: float  # h / (R T)
    W: float  # M a^2 / (R T)
    E: float  # H + W/2
    g: float  # rho^2 T W, so G*^2 = M R g  (mol^2 K / m^6)
    # log-derivatives used by the solvers
    Dt_H: float
    Dd_H: float
    Dt_W: float
    Dd_W: float
    Dt_E: float
    Dd_E: float
    Dt_g: float
    Dd_g: float


def derived(
    Lr: ResidualGroups, L0: IdealGroups, T: float, rho: float
) -> Derived:
    """Compute auxiliary groups, properties, and log-derivatives at a state.

    Pure arithmetic on the fourteen Helmholtz groups; no EOS calls. Only the
    temperature groups combine the ideal-gas and residual parts
    (Lambda^tot_x0 = Lambda^0_x0 + Lambda^r_x0). All density-dependent groups
    are residual, because the ideal-gas density groups are universal
    constants.

    The auxiliary groups are

        Z = 1 + r01                  p / (rho R T)
        Q = 1 + 2 r01 + r02          (dp/drho)_T / (R T)
        B = 1 + r01 - r11            (dp/dT)_rho / (rho R)
        C = -Lambda^tot_20           c_v / R

    from which W = Q + B^2/C, H = Z + Lambda^tot_10, E = H + W/2, and
    g = rho^2 T W. The log-derivatives follow from the closure rules
    D_tau L_xy = x L_xy + L_(x+1)y and D_delta L_xy = y L_xy + L_x(y+1).

    Args:
        Lr: Residual groups from a backend evaluation that returned
            Status.OK.
        L0: Ideal-gas temperature groups from the same evaluation.
        T: Temperature, K, at which the groups were evaluated.
        rho: Molar density, mol/m^3, at which the groups were evaluated.

    Returns:
        The derived quantities. NaN-filled inputs (the failure sentinels)
        give NaN in every field.

    Raises:
        ZeroDivisionError: If C == 0 exactly. Impossible for a valid state
            (c_v > 0); it indicates a backend error.

    """
    # total temperature groups
    Ltot_00: float = L0.i00 + Lr.r00
    Ltot_10: float = L0.i10 + Lr.r10
    Ltot_20: float = L0.i20 + Lr.r20
    Ltot_30: float = L0.i30 + Lr.r30

    # auxiliary groups
    Z: float = 1.0 + Lr.r01  # p / (rho R T)
    Q: float = 1.0 + 2.0 * Lr.r01 + Lr.r02  # (dp/drho)_T / (R T)
    B: float = Z - Lr.r11  # (dp/dT)_rho / (rho R)
    C: float = -Ltot_20  # c_v / R

    # precomputed helper values
    Cinv: float = 1.0 / C
    Bsq_C: float = B * B * Cinv
    rho2T: float = rho * rho * T

    # properties
    S: float = Ltot_10 - Ltot_00
    H: float = Z + Ltot_10
    W: float = Q + Bsq_C
    E: float = H + 0.5 * W
    g: float = rho2T * W

    # helper log-derivatives
    Dt_Z: float = Lr.r11
    Dt_Q: float = 2.0 * Lr.r11 + Lr.r12
    Dt_B: float = -Lr.r21
    Dt_C: float = 2.0 * C - Ltot_30
    Dt_Ltot_10: float = Ltot_10 - C

    Dd_Z: float = Lr.r01 + Lr.r02
    Dd_Q: float = 2.0 * Lr.r01 + 4.0 * Lr.r02 + Lr.r03
    Dd_B: float = Lr.r01 + Lr.r02 - Lr.r11 - Lr.r12
    Dd_C: float = -Lr.r21
    Dd_Ltot_10: float = Lr.r11

    # log-derivatives used by the solvers
    Dt_H: float = Dt_Z + Dt_Ltot_10
    Dd_H: float = Dd_Z + Dd_Ltot_10
    Dt_W: float = Dt_Q + 2.0 * B * Cinv * Dt_B - Bsq_C * Cinv * Dt_C
    Dd_W: float = Dd_Q + 2.0 * B * Cinv * Dd_B - Bsq_C * Cinv * Dd_C
    Dt_E: float = Dt_H + 0.5 * Dt_W
    Dd_E: float = Dd_H + 0.5 * Dd_W
    Dt_g: float = rho2T * (Dt_W - W)
    Dd_g: float = rho2T * (2.0 * W + Dd_W)

    return Derived(
        Z,
        Q,
        B,
        C,
        S,
        H,
        W,
        E,
        g,
        Dt_H,
        Dd_H,
        Dt_W,
        Dd_W,
        Dt_E,
        Dd_E,
        Dt_g,
        Dd_g,
    )


def mechanically_stable(Lr: ResidualGroups) -> bool:
    """Check mechanical stability: (dp/drho)_T > 0.

    Evaluates Q = 1 + 2 r01 + r02 > 0. A non-positive Q means the state lies
    inside the spinodal (unstable) region or on an unphysical EOS branch.

    Args:
        Lr: Residual groups at the state.

    Returns:
        True if Q > 0. False otherwise, including when any group is NaN.

    """
    return 1.0 + 2.0 * Lr.r01 + Lr.r02 > 0.0


# Sentinel: NaN-filled Derived for failed evaluations
NAN_DERIVED: Derived = derived(NAN_RESIDUAL, NAN_IDEAL, NAN, NAN)
