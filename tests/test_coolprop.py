"""Tests for the CoolProp backend (HEOS equations of state).

Contract tested here:

- Ten fluids, each with a lowercase canonical ID. Word names (the
  canonical ID, the CoolProp name, and the REFPROP name) match in any case.
  Chemical formulas match exactly, because case carries meaning in a
  formula ('CO2', not 'co2'); REFPROP's names for CO2 and N2O are formulas
  and follow the same rule. fluid_id always stores the canonical name.
  ASHRAE refrigerant numbers (R744, ...) are not accepted.
- Unknown fluids (including fluids CoolProp knows but chokedflow does not
  list) and invalid eos strings raise ValueError.
- constants() reports the values of the fluid's own equation of state,
  including its own gas constant R.
- eval_groups() reproduces CoolProp's properties through the group
  relations; non-finite or non-positive inputs give INVALID_INPUT, and any
  CoolProp exception gives BACKEND_ERROR. Group records are NaN whenever
  status is not OK, and nothing raises.
- saturation_pressure(): INVALID_INPUT for a bad T, NO_SATURATION for
  T >= T_c, OUT_OF_RANGE below the triple point, BACKEND_ERROR if CoolProp
  fails, and CoolProp's dew pressure otherwise.
- End to end, solve() matches an independent brute-force maximization of
  the mass flux along the isentrope, computed with CoolProp alone.

The backend keeps its CoolProp AbstractState in the attribute _state; one
test replaces it to force a CoolProp failure.
"""

import math

import pytest

CoolProp = pytest.importorskip('CoolProp')
CP = pytest.importorskip('CoolProp.CoolProp')

from chokedflow import Fluid, StagnationInput, Status, solve  # noqa: E402
from chokedflow.backends.coolprop import CoolPropBackend  # noqa: E402
from chokedflow.groups import derived  # noqa: E402

PURE = (1.0,)

# (canonical ID, CoolProp name, formula or None)
FLUIDS = [
    ('methane', 'Methane', 'CH4'),
    ('oxygen', 'Oxygen', 'O2'),
    ('hydrogen', 'Hydrogen', 'H2'),
    ('carbon_dioxide', 'CarbonDioxide', 'CO2'),
    ('nitrous_oxide', 'NitrousOxide', 'N2O'),
    ('nitrogen', 'Nitrogen', 'N2'),
    ('air', 'Air', None),
    ('helium', 'Helium', 'He'),
    ('water', 'Water', 'H2O'),
    ('argon', 'Argon', 'Ar'),
]
IDS = [f[0] for f in FLUIDS]
ALIASES = [(fid, formula) for fid, _, formula in FLUIDS if formula]

# REFPROP fluid-file names that are words, not formulas
REFPROP_WORDS = [
    ('methane', 'METHANE'),
    ('oxygen', 'OXYGEN'),
    ('hydrogen', 'HYDROGEN'),
    ('nitrogen', 'NITROGEN'),
    ('air', 'AIR'),
    ('helium', 'HELIUM'),
    ('water', 'WATER'),
    ('argon', 'ARGON'),
]

REL_PROP = 1e-10  # property reconstruction from the groups
REL_BRUTE = 1e-9  # chokedflow C* vs brute force (CoolProp flash precision)


def _state(cp_name):
    return CP.AbstractState('HEOS', cp_name)


# ---------------------------------------------------------------------------
# Construction and names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_construct_canonical(fid, cp_name, formula):
    be = CoolPropBackend(fid)
    assert be.name == 'coolprop'
    assert be.fluid_id == fid
    assert be.version == CoolProp.__version__


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_canonical_name_any_case(fid, cp_name, formula):
    for spelling in (fid.upper(), fid.title(), fid.capitalize()):
        assert CoolPropBackend(spelling).fluid_id == fid


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_coolprop_name_any_case(fid, cp_name, formula):
    for spelling in (cp_name, cp_name.upper(), cp_name.lower()):
        assert CoolPropBackend(spelling).fluid_id == fid


@pytest.mark.parametrize(
    'fid, name', REFPROP_WORDS, ids=[r[1] for r in REFPROP_WORDS]
)
def test_refprop_name_any_case(fid, name):
    for spelling in (name, name.lower(), name.title()):
        assert CoolPropBackend(spelling).fluid_id == fid


@pytest.mark.parametrize('fid, formula', ALIASES, ids=[a[1] for a in ALIASES])
def test_formula_alias(fid, formula):
    """Includes REFPROP's CO2 and N2O, which are formulas."""
    assert CoolPropBackend(formula).fluid_id == fid


@pytest.mark.parametrize(
    'bad',
    [
        'ch4',  # formulas are case-sensitive
        'co2',  # accepted by CoolProp, rejected here
        'h2o',  # accepted by CoolProp, rejected here
        'HE',
        'n2o',
        'h2O',
        'Co2',
        'R744',  # refrigerant numbers are not accepted
        'R50',
        'propane',  # known to CoolProp, not listed by chokedflow
        'carbon dioxide',  # space instead of underscore
        'argon2',
        '',
        ' methane',
    ],
)
def test_unknown_fluid(bad):
    with pytest.raises(ValueError):
        CoolPropBackend(bad)


def test_invalid_eos():
    with pytest.raises(ValueError, match="eos='NOT_A_BACKEND'"):
        CoolPropBackend('methane', eos='NOT_A_BACKEND')


# ---------------------------------------------------------------------------
# constants()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_constants_match_eos(fid, cp_name, formula):
    s = _state(cp_name)
    c = CoolPropBackend(fid).constants()
    assert c.R == s.gas_constant()
    assert c.M == s.molar_mass()
    assert c.T_c == s.T_critical()
    assert c.p_c == s.p_critical()
    assert c.T_triple == s.Ttriple()
    s.update(CP.QT_INPUTS, 1.0, s.Ttriple())
    assert c.p_triple == pytest.approx(s.p(), rel=1e-12)
    assert c.T_min == s.Tmin()
    assert c.T_max == s.Tmax()
    assert c.p_max == s.pmax()


def test_gas_constant_is_per_fluid():
    """Each EOS has its own R; the backend must not substitute CODATA."""
    R = {fid: CoolPropBackend(fid).constants().R for fid in IDS}
    assert R['oxygen'] != R['methane']
    assert R['water'] != R['methane']


# ---------------------------------------------------------------------------
# eval_groups(): properties through the group relations
# ---------------------------------------------------------------------------


def _states(cp_name):
    """A moderate gas state and a dense supercritical state."""
    s = _state(cp_name)
    Tc, pc = s.T_critical(), s.p_critical()
    out = []
    for T, p in ((1.2 * Tc, 0.5 * pc), (1.5 * Tc, 2.0 * pc)):
        s.update(CP.PT_INPUTS, p, T)
        out.append((T, s.rhomolar()))
    return out


PROPERTY_CASES = [
    (fid, cp_name, T, rho)
    for fid, cp_name, _ in FLUIDS
    for T, rho in _states(cp_name)
]
PROPERTY_IDS = [f'{c[0]}-{i % 2}' for i, c in enumerate(PROPERTY_CASES)]


def _close(a, b, scale):
    return abs(a - b) <= REL_PROP * max(abs(b), scale)


@pytest.mark.parametrize(
    'fid, cp_name, T, rho', PROPERTY_CASES, ids=PROPERTY_IDS
)
def test_properties_match_coolprop(fid, cp_name, T, rho):
    be = CoolPropBackend(fid)
    status, Lr, L0 = be.eval_groups(T, rho, PURE)
    assert status == Status.OK
    d = derived(Lr, L0, T, rho)
    c = be.constants()
    R, M = c.R, c.M

    s = _state(cp_name)
    s.update(CP.DmolarT_INPUTS, rho, T)
    dpdrho_T = s.first_partial_deriv(CP.iP, CP.iDmolar, CP.iT)
    dpdT_rho = s.first_partial_deriv(CP.iP, CP.iT, CP.iDmolar)
    cp_over_R = d.C + d.B * d.B / d.Q

    assert _close(rho * R * T * d.Z, s.p(), 0.0)
    assert _close(R * T * d.H, s.hmolar(), R * T)
    assert _close(R * d.S, s.smolar(), R)
    assert _close(R * d.C, s.cvmolar(), 0.0)
    assert _close(R * cp_over_R, s.cpmolar(), 0.0)
    assert _close(math.sqrt(d.W * R * T / M), s.speed_sound(), 0.0)
    assert _close(R * T * d.Q, dpdrho_T, 0.0)
    assert _close(rho * R * d.B, dpdT_rho, 0.0)


def test_composition_ignored_for_pure_fluid():
    be = CoolPropBackend('methane')
    assert be.eval_groups(300.0, 2000.0, (1.0,)) == be.eval_groups(
        300.0, 2000.0, ()
    )


# ---------------------------------------------------------------------------
# eval_groups(): guards and CoolProp failures
# ---------------------------------------------------------------------------

BAD = [0.0, -1.0, math.nan, math.inf]


def _all_nan(groups):
    return all(math.isnan(v) for v in groups)


@pytest.mark.parametrize('bad', BAD)
def test_invalid_temperature(bad):
    status, Lr, L0 = CoolPropBackend('methane').eval_groups(bad, 2000.0, PURE)
    assert status == Status.INVALID_INPUT
    assert _all_nan(Lr) and _all_nan(L0)


@pytest.mark.parametrize('bad', BAD)
def test_invalid_density(bad):
    status, Lr, L0 = CoolPropBackend('methane').eval_groups(300.0, bad, PURE)
    assert status == Status.INVALID_INPUT
    assert _all_nan(Lr) and _all_nan(L0)


def test_coolprop_exception_is_backend_error():
    """CoolProp raises for this absurd density; the backend must not."""
    status, Lr, L0 = CoolPropBackend('methane').eval_groups(
        300.0, 1.0e300, PURE
    )
    assert status == Status.BACKEND_ERROR
    assert _all_nan(Lr) and _all_nan(L0)


def test_recovers_after_backend_error():
    be = CoolPropBackend('methane')
    before = be.eval_groups(300.0, 2000.0, PURE)
    be.eval_groups(300.0, 1.0e300, PURE)
    assert be.eval_groups(300.0, 2000.0, PURE) == before


# ---------------------------------------------------------------------------
# saturation_pressure()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_matches_coolprop(fid, cp_name, formula):
    be = CoolPropBackend(fid)
    s = _state(cp_name)
    T_tr, Tc = s.Ttriple(), s.T_critical()
    for T in (T_tr, T_tr + 0.5 * (Tc - T_tr), 0.99 * Tc):
        s.update(CP.QT_INPUTS, 1.0, T)
        status, p = be.saturation_pressure(T, PURE)
        assert status == Status.OK, T
        assert p == pytest.approx(s.p(), rel=1e-12), T


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_at_or_above_critical(fid, cp_name, formula):
    be = CoolPropBackend(fid)
    Tc = be.constants().T_c
    for T in (Tc, 1.1 * Tc):
        status, p = be.saturation_pressure(T, PURE)
        assert status == Status.NO_SATURATION, T
        assert math.isnan(p)


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_below_triple_point(fid, cp_name, formula):
    """CoolProp extrapolates silently here; the backend must refuse."""
    be = CoolPropBackend(fid)
    T = 0.99 * _state(cp_name).Ttriple()
    status, p = be.saturation_pressure(T, PURE)
    assert status == Status.OUT_OF_RANGE
    assert math.isnan(p)


@pytest.mark.parametrize('bad', BAD)
def test_saturation_invalid_temperature(bad):
    status, p = CoolPropBackend('methane').saturation_pressure(bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(p)


class _FailingState:
    """Stands in for a CoolProp AbstractState whose every update fails."""

    def update(self, *args):
        raise ValueError('forced CoolProp failure')


def test_saturation_coolprop_exception_is_backend_error():
    be = CoolPropBackend('methane')
    be._state = _FailingState()
    status, p = be.saturation_pressure(150.0, PURE)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(p)


# ---------------------------------------------------------------------------
# saturation_temperature()
# ---------------------------------------------------------------------------


def _p_triple(s):
    s.update(CP.QT_INPUTS, 1.0, s.Ttriple())
    return s.p()


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_temperature_on_dew_line(fid, cp_name, formula):
    """CoolProp's dew pressure at the returned T reproduces p."""
    be = CoolPropBackend(fid)
    s = _state(cp_name)
    p_tr, pc = _p_triple(s), s.p_critical()
    for p in (p_tr, 1.5 * p_tr, math.sqrt(p_tr * pc), 0.99 * pc):
        status, T = be.saturation_temperature(p, PURE)
        assert status == Status.OK, p
        assert T == pytest.approx(s.Ttriple(), rel=1e-12) or T > s.Ttriple()
        assert T < s.T_critical(), p
        s.update(CP.QT_INPUTS, 1.0, T)
        assert s.p() == pytest.approx(p, rel=1e-9), p


def test_saturation_temperature_air_low_pressure():
    """CoolProp's direct (p, Q) dew calculation fails for pseudo-pure air
    between its triple-point pressure (2.43 kPa) and about 12 kPa; the
    backend must still return the dew temperature there."""
    be = CoolPropBackend('air')
    s = _state('Air')
    for p in (2.5e3, 5.0e3, 1.0e4):
        status, T = be.saturation_temperature(p, PURE)
        assert status == Status.OK, p
        s.update(CP.QT_INPUTS, 1.0, T)
        assert s.p() == pytest.approx(p, rel=1e-9), p


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_temperature_inverts_pressure(fid, cp_name, formula):
    be = CoolPropBackend(fid)
    s = _state(cp_name)
    p = math.sqrt(_p_triple(s) * s.p_critical())
    _, T = be.saturation_temperature(p, PURE)
    _, p_back = be.saturation_pressure(T, PURE)
    assert p_back == pytest.approx(p, rel=1e-9)
    _, T_back = be.saturation_temperature(p_back, PURE)
    assert T_back == pytest.approx(T, rel=1e-9)


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_temperature_at_or_above_critical(fid, cp_name, formula):
    be = CoolPropBackend(fid)
    pc = be.constants().p_c
    for p in (pc, 2.0 * pc):
        status, T = be.saturation_temperature(p, PURE)
        assert status == Status.NO_SATURATION, p
        assert math.isnan(T)


@pytest.mark.parametrize('fid, cp_name, formula', FLUIDS, ids=IDS)
def test_saturation_temperature_below_triple_point(fid, cp_name, formula):
    """CoolProp extrapolates the dew line here; the backend must refuse."""
    be = CoolPropBackend(fid)
    p = 0.99 * _p_triple(_state(cp_name))
    status, T = be.saturation_temperature(p, PURE)
    assert status == Status.OUT_OF_RANGE
    assert math.isnan(T)


@pytest.mark.parametrize('bad', BAD)
def test_saturation_temperature_invalid_pressure(bad):
    status, T = CoolPropBackend('methane').saturation_temperature(bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(T)


def test_saturation_temperature_coolprop_exception_is_backend_error():
    be = CoolPropBackend('methane')
    be._state = _FailingState()
    status, T = be.saturation_temperature(1.0e6, PURE)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(T)


# ---------------------------------------------------------------------------
# End to end: solve() against an independent CoolProp-only reference
# ---------------------------------------------------------------------------


def _max_flux_on_isentrope(s, s0, h0, p0):
    """Largest mass flux rho u on the isentrope s0, using CoolProp only.

    Works on a mass basis throughout. At each static pressure p on the
    isentrope, energy conservation gives u = sqrt(2 (h0 - h)). The choked
    (sonic) throat is where rho u is largest; golden-section search on p
    finds it. Shares no code with chokedflow.

    Args:
        s: CoolProp AbstractState, updated in place.
        s0: Specific entropy of the isentrope, J/(kg K).
        h0: Specific stagnation enthalpy, J/kg.
        p0: Stagnation pressure, Pa; the search spans 0.2 p0 to 0.95 p0.

    Returns:
        The maximum mass flux G*, kg/(m^2 s).
    """

    def mass_flux(p):
        s.update(CP.PSmass_INPUTS, p, s0)
        return s.rhomass() * math.sqrt(2.0 * (h0 - s.hmass()))

    g = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = 0.2 * p0, 0.95 * p0
    c, d = b - g * (b - a), a + g * (b - a)
    Gc, Gd = mass_flux(c), mass_flux(d)
    while b - a > 1e-9 * p0:
        if Gc > Gd:
            b, d, Gd = d, c, Gc
            c = b - g * (b - a)
            Gc = mass_flux(c)
        else:
            a, c, Gc = c, d, Gd
            d = a + g * (b - a)
            Gd = mass_flux(d)
    return max(Gc, Gd)


def _brute_force_cstar(cp_name, p0, T0):
    """C* from maximizing rho u along the isentrope, using CoolProp only."""
    s = _state(cp_name)
    s.update(CP.PT_INPUTS, p0, T0)
    s0, h0 = s.smass(), s.hmass()
    R_s = s.gas_constant() / s.molar_mass()  # J/(kg K), specific
    G_star = _max_flux_on_isentrope(s, s0, h0, p0)
    return G_star * math.sqrt(R_s * T0) / p0


def _brute_force_static(cp_name, p1, T1, beta, Cd):
    """Static-input solution from nested 1-D searches, using CoolProp only.

    Works on a mass basis throughout. Station 1 is fixed by (p1, T1). For a
    trial stagnation pressure p0 on the isentrope s1, energy gives the
    approach velocity u1 = sqrt(2 (h0 - h1)), and the inner search gives
    the ideal throat mass flux G*(p0). Continuity with the actual mass
    flow, rho1 u1 = Cd beta^2 G*, fixes p0; bisection finds it.

    Returns:
        (p0, T0, C_star, u1) in Pa, K, dimensionless, and m/s.
    """
    s = _state(cp_name)
    s.update(CP.PT_INPUTS, p1, T1)
    s1, h1, rho1 = s.smass(), s.hmass(), s.rhomass()
    R_s = s.gas_constant() / s.molar_mass()  # J/(kg K), specific
    q = Cd * beta**2
    if q == 0.0:
        # No approach velocity: station 1 is the stagnation state
        return p1, T1, _brute_force_cstar(cp_name, p1, T1), 0.0

    def stagnation(p0):
        """(h0, T0, u1) of the stagnation state at p0 on the isentrope."""
        s.update(CP.PSmass_INPUTS, p0, s1)
        h0, T0 = s.hmass(), s.T()
        return h0, T0, math.sqrt(max(2.0 * (h0 - h1), 0.0))

    def continuity(p0):
        """Inlet mass flux minus the actual throat mass flux per A1."""
        h0, _, u1 = stagnation(p0)
        return rho1 * u1 - q * _max_flux_on_isentrope(s, s1, h0, p0)

    lo, hi = p1, 1.5 * p1
    assert continuity(lo) <= 0.0 < continuity(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if continuity(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    p0 = 0.5 * (lo + hi)
    h0, T0, u1 = stagnation(p0)
    G_star = _max_flux_on_isentrope(s, s1, h0, p0)
    return p0, T0, G_star * math.sqrt(R_s * T0) / p0, u1


# Single-phase throat in every case
SOLVE_CASES = [
    ('methane', 'Methane', 10.0e6, 300.0),
    ('oxygen', 'Oxygen', 10.0e6, 300.0),
    ('hydrogen', 'Hydrogen', 30.0e6, 300.0),
    ('carbon_dioxide', 'CarbonDioxide', 10.0e6, 400.0),
    ('nitrous_oxide', 'NitrousOxide', 5.0e6, 450.0),
    ('nitrogen', 'Nitrogen', 20.0e6, 300.0),
    ('air', 'Air', 5.0e6, 300.0),
    ('helium', 'Helium', 20.0e6, 300.0),
    ('water', 'Water', 10.0e6, 700.0),
    ('argon', 'Argon', 10.0e6, 300.0),
]


@pytest.mark.parametrize(
    'fid, cp_name, p0, T0', SOLVE_CASES, ids=[c[0] for c in SOLVE_CASES]
)
def test_solve_matches_brute_force(fid, cp_name, p0, T0):
    res = solve(Fluid(fid), StagnationInput(p0, T0))
    assert res.status == Status.OK
    assert res.C_star == pytest.approx(
        _brute_force_cstar(cp_name, p0, T0), rel=REL_BRUTE
    )


def test_methane_reference_case():
    """CH4 at 10 MPa and 300 K, verified independently during design."""
    res = solve(Fluid('CH4'), StagnationInput(10.0e6, 300.0))
    assert res.status == Status.OK
    assert res.fluid_id == 'methane'
    assert res.backend == 'coolprop'
    assert res.backend_version == CoolProp.__version__
    assert res.T_star == pytest.approx(254.2119, abs=5e-5)
    assert res.C_star == pytest.approx(0.744134, abs=5e-7)
    assert 1 <= res.iterations <= 6
