"""Tests for the backend protocol, the ideal-gas backend and groups.derived().

Sections:
    1. Protocol sentinels and index constants
    2. IdealGasBackend: construction, constants, groups, invalid input
    3. derived(): ideal-gas exact values
    4. derived(): methane reference vector (CoolProp 8.1 HEOS, hard-coded)
    5. derived(): NaN propagation and C == 0
    6. mechanically_stable()
    7. Backend-agnostic finite-difference checks (closure rules and
       log-derivatives), run for every available backend

Finite-difference conventions:
    D_tau   = d/d ln(1/T) at constant rho, so T = exp(-u) with u = ln(1/T)
    D_delta = d/d ln(rho) at constant T
"""

import math

import pytest

from chokedflow.backends.ideal import R_UNIVERSAL, IdealGasBackend
from chokedflow.backends.protocol import (
    I_I00,
    I_I10,
    I_I20,
    I_I30,
    I_R00,
    I_R01,
    I_R02,
    I_R03,
    I_R10,
    I_R11,
    I_R12,
    I_R20,
    I_R21,
    I_R30,
    NAN_IDEAL,
    NAN_RESIDUAL,
    ZERO_RESIDUAL,
    IdealGroups,
    ResidualGroups,
)
from chokedflow.groups import derived, mechanically_stable
from chokedflow.status import Status

PURE = (1.0,)

# Ideal-gas test case: oxygen-like, gamma = 1.4
GAMMA = 1.4
M_O2 = 0.031998
N = 1.0 / (GAMMA - 1.0)  # c_v / R
T_REF = 300.0  # K
RHO_REF = 400.0  # mol/m^3

# Methane reference state: T = 250 K, p = 8 MPa (CoolProp 8.1 HEOS)
T_CH4 = 250.0
RHO_CH4 = 5205.5212368670855
LR_CH4 = ResidualGroups(
    -0.3010157221947028,
    -0.7111685665592151,
    -0.26065167087223323,
    -0.32466531055264225,
    -0.6596564083213332,
    0.08036604488102884,
    -0.33610534856842195,
    -0.23534687823408937,
    0.09799560192898173,
    -0.0011065254516495955,
)
L0_CH4 = IdealGroups(
    -2.2511253869349632,
    5.221515969568703,
    -3.121407758964406,
    6.918979100853939,
)
DERIVED_CH4 = {
    'Z': 0.7393483291277667,
    'Q': 0.5590627031365624,
    'B': 1.3990047374491,
    'C': 3.4460730695170483,
    'S': 7.062488512139153,
    'H': 5.249695732137254,
    'W': 1.1270176524143267,
    'E': 5.813204558344418,
    'g': 7634826501.010461,
    'Dt_H': 0.40461792517110595,
    'Dd_H': -0.8399420343125377,
    'Dt_W': -1.0812012036142562,
    'Dd_W': 0.06992057811327841,
    'Dt_E': -0.13598267663602215,
    'Dd_E': -0.8049817452558985,
    'Dt_g': -14959275753.95243,
    'Dd_g': 15743320367.92388,
}

REL = 1e-13  # tolerance for closed-form and reference-vector comparisons
REL_FD = 1e-7  # tolerance for central finite differences


@pytest.fixture
def ideal():
    return IdealGasBackend('oxygen', M=M_O2, gamma=GAMMA)


# ---------------------------------------------------------------------------
# 1. Protocol sentinels and index constants
# ---------------------------------------------------------------------------


def test_residual_index_constants_match_field_order():
    names = [
        'r00',
        'r10',
        'r01',
        'r20',
        'r11',
        'r02',
        'r30',
        'r21',
        'r12',
        'r03',
    ]
    indices = [
        I_R00,
        I_R10,
        I_R01,
        I_R20,
        I_R11,
        I_R02,
        I_R30,
        I_R21,
        I_R12,
        I_R03,
    ]
    assert list(ResidualGroups._fields) == names
    assert [ResidualGroups._fields[i] for i in indices] == names


def test_ideal_index_constants_match_field_order():
    names = ['i00', 'i10', 'i20', 'i30']
    indices = [I_I00, I_I10, I_I20, I_I30]
    assert list(IdealGroups._fields) == names
    assert [IdealGroups._fields[i] for i in indices] == names


def test_sentinels():
    assert all(math.isnan(v) for v in NAN_RESIDUAL)
    assert all(math.isnan(v) for v in NAN_IDEAL)
    assert all(v == 0.0 for v in ZERO_RESIDUAL)
    assert len(NAN_RESIDUAL) == 10 and len(ZERO_RESIDUAL) == 10
    assert len(NAN_IDEAL) == 4


# ---------------------------------------------------------------------------
# 2. IdealGasBackend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(M=M_O2, gamma=1.0),
        dict(M=M_O2, gamma=0.9),
        dict(M=M_O2, gamma=math.nan),
        dict(M=M_O2, gamma=math.inf),
        dict(M=0.0, gamma=GAMMA),
        dict(M=-0.032, gamma=GAMMA),
        dict(M=math.nan, gamma=GAMMA),
        dict(M=math.inf, gamma=GAMMA),
        dict(M=M_O2, gamma=GAMMA, R=0.0),
        dict(M=M_O2, gamma=GAMMA, R=math.nan),
    ],
)
def test_ideal_constructor_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        IdealGasBackend('x', **kwargs)


def test_ideal_constructor_is_keyword_only():
    with pytest.raises(TypeError):
        IdealGasBackend('x', M_O2, GAMMA)


def test_ideal_constants(ideal):
    c = ideal.constants()
    assert c.R == R_UNIVERSAL
    assert c.M == M_O2
    assert math.isnan(c.T_c) and math.isnan(c.p_c)
    assert c.T_min == 0.0
    assert c.T_max == math.inf and c.p_max == math.inf


def test_ideal_groups_closed_form(ideal):
    status, Lr, L0 = ideal.eval_groups(T_REF, RHO_REF, PURE)
    assert status == Status.OK
    assert Lr == ZERO_RESIDUAL
    assert L0.i00 == pytest.approx(
        math.log(RHO_REF) - N * math.log(T_REF), rel=REL
    )
    assert L0.i10 == pytest.approx(N, rel=REL)
    assert L0.i20 == pytest.approx(-N, rel=REL)
    assert L0.i30 == pytest.approx(2.0 * N, rel=REL)


@pytest.mark.parametrize(
    'T, rho',
    [
        (0.0, RHO_REF),
        (-1.0, RHO_REF),
        (math.nan, RHO_REF),
        (math.inf, RHO_REF),
        (T_REF, 0.0),
        (T_REF, -1.0),
        (T_REF, math.nan),
        (T_REF, math.inf),
    ],
)
def test_ideal_invalid_state(ideal, T, rho):
    status, Lr, L0 = ideal.eval_groups(T, rho, PURE)
    assert status == Status.INVALID_INPUT
    assert all(math.isnan(v) for v in Lr)
    assert all(math.isnan(v) for v in L0)


def test_ideal_no_saturation(ideal):
    status, p_sat = ideal.saturation_pressure(150.0, PURE)
    assert status == Status.NO_SATURATION
    assert math.isnan(p_sat)


def test_ideal_no_saturation_temperature(ideal):
    status, T_sat = ideal.saturation_temperature(1.0e6, PURE)
    assert status == Status.NO_SATURATION
    assert math.isnan(T_sat)


@pytest.mark.parametrize('bad', [0.0, -1.0, math.nan, math.inf])
def test_ideal_saturation_pressure_invalid_temperature(ideal, bad):
    """The input guard comes first, as on every backend."""
    status, p_sat = ideal.saturation_pressure(bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(p_sat)


@pytest.mark.parametrize('bad', [0.0, -1.0, math.nan, math.inf])
def test_ideal_saturation_temperature_invalid_pressure(ideal, bad):
    """The input guard comes first, as on every backend."""
    status, T_sat = ideal.saturation_temperature(bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(T_sat)


# ---------------------------------------------------------------------------
# 3. derived(): ideal-gas exact values
# ---------------------------------------------------------------------------


def test_derived_ideal_gas_exact(ideal):
    _, Lr, L0 = ideal.eval_groups(T_REF, RHO_REF, PURE)
    d = derived(Lr, L0, T_REF, RHO_REF)
    g_ideal = RHO_REF**2 * T_REF * GAMMA

    assert d.Z == 1.0
    assert d.Q == 1.0
    assert d.B == 1.0
    assert d.C == pytest.approx(N, rel=REL)
    assert d.W == pytest.approx(GAMMA, rel=REL)
    assert d.H == pytest.approx(1.0 + N, rel=REL)
    assert d.E == pytest.approx(1.0 + N + 0.5 * GAMMA, rel=REL)
    assert d.g == pytest.approx(g_ideal, rel=REL)
    # W and H are constant for a calorically perfect gas
    for name in ('Dt_H', 'Dd_H', 'Dt_W', 'Dd_W', 'Dt_E', 'Dd_E'):
        assert getattr(d, name) == pytest.approx(0.0, abs=1e-14), name
    # g = rho^2 T gamma: D_tau ln g = -1, D_delta ln g = 2
    assert d.Dt_g == pytest.approx(-g_ideal, rel=REL)
    assert d.Dd_g == pytest.approx(2.0 * g_ideal, rel=REL)


def test_derived_ideal_gas_cp_relation(ideal):
    """c_p/R = C + B^2/Q reduces to n + 1 for an ideal gas."""
    _, Lr, L0 = ideal.eval_groups(T_REF, RHO_REF, PURE)
    d = derived(Lr, L0, T_REF, RHO_REF)
    assert d.C + d.B**2 / d.Q == pytest.approx(N + 1.0, rel=REL)


# ---------------------------------------------------------------------------
# 4. derived(): methane reference vector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('name', list(DERIVED_CH4))
def test_derived_methane_reference(name):
    d = derived(LR_CH4, L0_CH4, T_CH4, RHO_CH4)
    assert getattr(d, name) == pytest.approx(DERIVED_CH4[name], rel=REL)


def test_derived_field_order():
    expected = [
        'Z',
        'Q',
        'B',
        'C',
        'S',
        'H',
        'W',
        'E',
        'g',
        'Dt_H',
        'Dd_H',
        'Dt_W',
        'Dd_W',
        'Dt_E',
        'Dd_E',
        'Dt_g',
        'Dd_g',
    ]
    d = derived(LR_CH4, L0_CH4, T_CH4, RHO_CH4)
    assert list(d._fields) == expected


# ---------------------------------------------------------------------------
# 5. derived(): NaN propagation and C == 0
# ---------------------------------------------------------------------------


def test_derived_nan_propagates():
    d = derived(NAN_RESIDUAL, NAN_IDEAL, math.nan, math.nan)
    assert all(math.isnan(v) for v in d)


def test_derived_zero_cv_raises():
    """C = -(i20 + r20) == 0 must not pass silently.

    It is impossible for a physical state, so it signals a backend error.

    """
    L0_bad = IdealGroups(0.0, 1.0, 0.0, 0.0)
    with pytest.raises(ZeroDivisionError):
        derived(ZERO_RESIDUAL, L0_bad, T_REF, RHO_REF)


# ---------------------------------------------------------------------------
# 6. mechanically_stable()
# ---------------------------------------------------------------------------


def test_stable_ideal_gas():
    assert mechanically_stable(ZERO_RESIDUAL)


def test_stable_methane_reference():
    assert mechanically_stable(LR_CH4)  # Q = 0.559


def test_unstable_negative_Q():
    # Q = 1 + 2(-0.6) + 0.1 = -0.1
    Lr = ZERO_RESIDUAL._replace(r01=-0.6, r02=0.1)
    assert not mechanically_stable(Lr)


def test_unstable_zero_Q():
    # Q = 1 + 2(-0.5) + 0.0 = 0 exactly: not stable
    Lr = ZERO_RESIDUAL._replace(r01=-0.5)
    assert not mechanically_stable(Lr)


def test_stable_nan_is_false():
    assert not mechanically_stable(NAN_RESIDUAL)


# ---------------------------------------------------------------------------
# 7. Backend-agnostic finite-difference checks
# ---------------------------------------------------------------------------


def _make_backend(kind):
    if kind == 'ideal':
        return IdealGasBackend('oxygen', M=M_O2, gamma=GAMMA)
    if kind == 'coolprop':
        pytest.importorskip('CoolProp')
        from chokedflow.backends.coolprop import CoolPropBackend

        return CoolPropBackend('methane')
    raise ValueError(kind)


# (kind, T, rho) states: ideal at the reference state; methane dense, cold
FD_CASES = [
    ('ideal', T_REF, RHO_REF),
    ('coolprop', T_CH4, RHO_CH4),
    ('coolprop', 300.0, 2000.0),
]

H_FD = 1e-5  # step in ln(1/T) and ln(rho)


def _eval(backend, u, v):
    """Groups at ln(1/T) = u, ln(rho) = v."""
    status, Lr, L0 = backend.eval_groups(math.exp(-u), math.exp(v), PURE)
    assert status == Status.OK
    return Lr, L0


def _fd_groups(backend, T, rho):
    """Central differences of every group in ln(1/T) and ln(rho)."""
    u0, v0 = -math.log(T), math.log(rho)
    Lr_tp, L0_tp = _eval(backend, u0 + H_FD, v0)
    Lr_tm, L0_tm = _eval(backend, u0 - H_FD, v0)
    Lr_dp, L0_dp = _eval(backend, u0, v0 + H_FD)
    Lr_dm, L0_dm = _eval(backend, u0, v0 - H_FD)
    dt_r = [(a - b) / (2 * H_FD) for a, b in zip(Lr_tp, Lr_tm, strict=True)]
    dd_r = [(a - b) / (2 * H_FD) for a, b in zip(Lr_dp, Lr_dm, strict=True)]
    dt_0 = [(a - b) / (2 * H_FD) for a, b in zip(L0_tp, L0_tm, strict=True)]
    dd_0 = [(a - b) / (2 * H_FD) for a, b in zip(L0_dp, L0_dm, strict=True)]
    return (
        ResidualGroups(*dt_r),
        ResidualGroups(*dd_r),
        IdealGroups(*dt_0),
        IdealGroups(*dd_0),
    )


def _close(fd, exact, scale):
    """Compare with a tolerance relative to the magnitude of the groups."""
    return abs(fd - exact) <= REL_FD * max(1.0, abs(scale))


@pytest.mark.parametrize('kind, T, rho', FD_CASES)
def test_closure_rules_residual(kind, T, rho):
    """D_tau r_xy = x r_xy + r_(x+1)y and D_delta r_xy = y r_xy + r_x(y+1),
    checked for every group of total order <= 2."""
    backend = _make_backend(kind)
    _, Lr, _ = backend.eval_groups(T, rho, PURE)
    dt, dd, _, _ = _fd_groups(backend, T, rho)
    r = Lr._asdict()
    scale = max(abs(v) for v in Lr)
    for x in range(3):
        for y in range(3 - x):
            name = f'r{x}{y}'
            exact_t = x * r[name] + r[f'r{x + 1}{y}']
            exact_d = y * r[name] + r[f'r{x}{y + 1}']
            assert _close(getattr(dt, name), exact_t, scale), f'D_tau {name}'
            assert _close(getattr(dd, name), exact_d, scale), f'D_delta {name}'


@pytest.mark.parametrize('kind, T, rho', FD_CASES)
def test_closure_rules_ideal(kind, T, rho):
    """D_tau i_x0 = x i_x0 + i_(x+1)0; D_delta i00 = 1 (from ln rho),
    D_delta i_x0 = 0 for x >= 1."""
    backend = _make_backend(kind)
    _, _, L0 = backend.eval_groups(T, rho, PURE)
    _, _, dt, dd = _fd_groups(backend, T, rho)
    i = L0._asdict()
    scale = max(abs(v) for v in L0)
    for x in range(3):
        name = f'i{x}0'
        exact_t = x * i[name] + i[f'i{x + 1}0']
        assert _close(getattr(dt, name), exact_t, scale), f'D_tau {name}'
    assert _close(dd.i00, 1.0, scale), 'D_delta i00'
    for name in ('i10', 'i20', 'i30'):
        assert _close(getattr(dd, name), 0.0, scale), f'D_delta {name}'


@pytest.mark.parametrize('kind, T, rho', FD_CASES)
def test_derived_log_derivatives(kind, T, rho):
    """Analytic D_tau and D_delta of H, W, E, g match central differences."""
    backend = _make_backend(kind)
    u0, v0 = -math.log(T), math.log(rho)

    def d_at(u, v):
        Lr, L0 = _eval(backend, u, v)
        return derived(Lr, L0, math.exp(-u), math.exp(v))

    d0 = d_at(u0, v0)
    tp, tm = d_at(u0 + H_FD, v0), d_at(u0 - H_FD, v0)
    dp, dm = d_at(u0, v0 + H_FD), d_at(u0, v0 - H_FD)
    for q in ('H', 'W', 'E', 'g'):
        fd_t = (getattr(tp, q) - getattr(tm, q)) / (2 * H_FD)
        fd_d = (getattr(dp, q) - getattr(dm, q)) / (2 * H_FD)
        scale = abs(getattr(d0, q))
        assert _close(fd_t, getattr(d0, f'Dt_{q}'), scale), f'Dt_{q}'
        assert _close(fd_d, getattr(d0, f'Dd_{q}'), scale), f'Dd_{q}'
