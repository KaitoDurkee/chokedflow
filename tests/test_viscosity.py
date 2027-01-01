"""Tests for Backend.viscosity (dynamic viscosity at a state).

Contract tested here:

- viscosity(T, rho, z) -> (status, mu), mu in Pa s, at temperature T (K)
  and molar density rho (mol/m^3). mu is NaN whenever status is not OK,
  and nothing raises.
- Input guard first, on every backend: T or rho not finite and positive
  gives INVALID_INPUT, even where no viscosity model exists.
- Ideal-gas backend: an optional constant viscosity mu (keyword-only,
  finite and positive, else ValueError). With it, viscosity() returns it
  at every valid state; without it, NO_VISCOSITY. Fluid passes mu through
  to the backend.
- CoolProp backend: CoolProp's viscosity at the (T, rho) state for every
  fluid that has a viscosity model; NO_VISCOSITY for nitrous oxide, which
  has none in CoolProp; BACKEND_ERROR for a state CoolProp rejects (inside
  the saturation dome, or an absurd density) or any other CoolProp
  failure; the backend recovers after an error; composition is ignored
  for a pure fluid.
- Status.NO_VISCOSITY is appended to the enum (value 12), is documented,
  and, like NO_SATURATION, is informational: no viscosity model exists.

Reference: CoolProp's PropsSI('V', 'T', T, 'Dmolar', rho, name), a code
path independent of the backend's AbstractState.
"""

import math

import pytest

from chokedflow import Fluid
from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.status import Status

PURE = (1.0,)
M_N2 = 0.0280134  # kg/mol
GAMMA = 1.4
MU_N2 = 1.78e-5  # Pa s, nitrogen near 300 K and 1 bar
BAD = [0.0, -1.0, math.nan, math.inf]
REL_MU = 1e-12  # same library, same state: agreement to rounding


# ---------------------------------------------------------------------------
# Status.NO_VISCOSITY
# ---------------------------------------------------------------------------


def test_status_appended():
    assert Status.NO_VISCOSITY == 12
    members = list(Status)
    after = members[members.index(Status.NEGATIVE_PRESSURE) + 1]
    assert after == Status.NO_VISCOSITY


def test_every_status_is_documented():
    doc = Status.__doc__ or ''
    missing = [s.name for s in Status if f'{s.name}:' not in doc]
    assert not missing


# ---------------------------------------------------------------------------
# Ideal-gas backend
# ---------------------------------------------------------------------------


def _ideal(**kwargs):
    return IdealGasBackend('nitrogen', M=M_N2, gamma=GAMMA, **kwargs)


def test_ideal_without_mu_has_no_viscosity():
    status, mu = _ideal().viscosity(300.0, 40.0, PURE)
    assert status == Status.NO_VISCOSITY
    assert math.isnan(mu)


@pytest.mark.parametrize(
    'T, rho', [(300.0, 40.0), (50.0, 1.0e4), (3.0e3, 1.0)]
)
def test_ideal_constant_viscosity(T, rho):
    status, mu = _ideal(mu=MU_N2).viscosity(T, rho, PURE)
    assert status == Status.OK
    assert mu == MU_N2


def test_ideal_mu_recorded():
    assert _ideal(mu=MU_N2).mu == MU_N2
    assert _ideal().mu is None


@pytest.mark.parametrize('with_mu', [False, True], ids=['no-mu', 'mu'])
@pytest.mark.parametrize('bad', BAD)
def test_ideal_invalid_temperature(bad, with_mu):
    be = _ideal(mu=MU_N2) if with_mu else _ideal()
    status, mu = be.viscosity(bad, 40.0, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(mu)


@pytest.mark.parametrize('with_mu', [False, True], ids=['no-mu', 'mu'])
@pytest.mark.parametrize('bad', BAD)
def test_ideal_invalid_density(bad, with_mu):
    be = _ideal(mu=MU_N2) if with_mu else _ideal()
    status, mu = be.viscosity(300.0, bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(mu)


@pytest.mark.parametrize('bad', [0.0, -1.0e-5, math.nan, math.inf])
def test_ideal_constructor_rejects_invalid_mu(bad):
    with pytest.raises(ValueError):
        _ideal(mu=bad)


def test_fluid_passes_mu_to_ideal_backend():
    fluid = Fluid('nitrogen', backend='ideal', M=M_N2, gamma=GAMMA, mu=MU_N2)
    status, mu = fluid.backend.viscosity(300.0, 40.0, fluid.z)
    assert status == Status.OK
    assert mu == MU_N2


# ---------------------------------------------------------------------------
# CoolProp backend
# ---------------------------------------------------------------------------

CP = pytest.importorskip('CoolProp.CoolProp')

from chokedflow.backends.coolprop import CoolPropBackend  # noqa: E402

# (canonical ID, CoolProp name) for the fluids with a viscosity model
WITH_MODEL = [
    ('air', 'Air'),
    ('argon', 'Argon'),
    ('carbon_dioxide', 'CarbonDioxide'),
    ('helium', 'Helium'),
    ('hydrogen', 'Hydrogen'),
    ('methane', 'Methane'),
    ('nitrogen', 'Nitrogen'),
    ('oxygen', 'Oxygen'),
    ('water', 'Water'),
]
WITHOUT_MODEL = ['nitrous_oxide']

# (p, T) in Pa and K, per fluid: a dilute gas, a dense supercritical state,
# and a cold state; all single-phase and inside each EOS range
STATES = {
    'air': [(1.0e5, 300.0), (3.0e7, 300.0), (2.0e6, 140.0)],
    'argon': [(1.0e5, 300.0), (3.0e7, 300.0), (2.0e6, 160.0)],
    'carbon_dioxide': [(1.0e5, 300.0), (3.0e7, 350.0), (5.0e6, 310.0)],
    'helium': [(1.0e5, 300.0), (3.0e7, 300.0), (2.0e6, 20.0)],
    'hydrogen': [(1.0e5, 300.0), (3.0e7, 300.0), (2.0e6, 40.0)],
    'methane': [(1.0e5, 300.0), (3.0e7, 300.0), (5.0e6, 200.0)],
    'nitrogen': [(1.0e5, 300.0), (3.0e7, 300.0), (4.0e6, 130.0)],
    'oxygen': [(1.0e5, 300.0), (3.0e7, 300.0), (6.0e6, 160.0)],
    'water': [(1.0e5, 400.0), (3.0e7, 700.0), (1.0e6, 500.0)],
}
CASES = [(fid, name, p, T) for fid, name in WITH_MODEL for p, T in STATES[fid]]
CASE_IDS = [f'{fid}-{p:.0e}-{T:.0f}' for fid, _, p, T in CASES]


def _rho(name, p, T):
    return CP.PropsSI('Dmolar', 'P', p, 'T', T, name)  # mol/m^3


def test_fluid_lists_cover_every_coolprop_fluid():
    from chokedflow.backends.fluid_names import FLUID_IDS

    listed = sorted([fid for fid, _ in WITH_MODEL] + WITHOUT_MODEL)
    assert listed == sorted(FLUID_IDS)


@pytest.mark.parametrize('fid, name, p, T', CASES, ids=CASE_IDS)
def test_matches_coolprop(fid, name, p, T):
    rho = _rho(name, p, T)
    status, mu = CoolPropBackend(fid).viscosity(T, rho, PURE)
    assert status == Status.OK
    expected = CP.PropsSI('V', 'T', T, 'Dmolar', rho, name)
    assert mu == pytest.approx(expected, rel=REL_MU)
    assert 0.0 < mu < math.inf


@pytest.mark.parametrize('fid', WITHOUT_MODEL)
def test_no_viscosity_model(fid):
    status, mu = CoolPropBackend(fid).viscosity(300.0, 40.0, PURE)
    assert status == Status.NO_VISCOSITY
    assert math.isnan(mu)


def test_coolprop_confirms_no_model():
    """Nitrous oxide really has no viscosity model in CoolProp."""
    s = CP.AbstractState('HEOS', 'NitrousOxide')
    s.update(CP.DmolarT_INPUTS, 40.0, 300.0)
    with pytest.raises(ValueError):
        s.viscosity()


@pytest.mark.parametrize('fid', ['methane', 'nitrous_oxide'])
@pytest.mark.parametrize('bad', BAD)
def test_invalid_temperature(fid, bad):
    status, mu = CoolPropBackend(fid).viscosity(bad, 40.0, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(mu)


@pytest.mark.parametrize('fid', ['methane', 'nitrous_oxide'])
@pytest.mark.parametrize('bad', BAD)
def test_invalid_density(fid, bad):
    status, mu = CoolPropBackend(fid).viscosity(300.0, bad, PURE)
    assert status == Status.INVALID_INPUT
    assert math.isnan(mu)


def test_two_phase_state_is_backend_error():
    """CoolProp defines no viscosity inside the saturation dome."""
    s = CP.AbstractState('HEOS', 'Methane')
    s.update(CP.QT_INPUTS, 0.5, 150.0)
    status, mu = CoolPropBackend('methane').viscosity(
        150.0, s.rhomolar(), PURE
    )
    assert status == Status.BACKEND_ERROR
    assert math.isnan(mu)


def test_absurd_density_is_backend_error():
    status, mu = CoolPropBackend('methane').viscosity(300.0, 1.0e300, PURE)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(mu)


class _FailingState:
    """Stands in for a CoolProp AbstractState whose every update fails."""

    def update(self, *args):
        raise ValueError('forced CoolProp failure')


def test_coolprop_exception_is_backend_error():
    be = CoolPropBackend('methane')
    be._state = _FailingState()
    status, mu = be.viscosity(300.0, 40.0, PURE)
    assert status == Status.BACKEND_ERROR
    assert math.isnan(mu)


def test_recovers_after_backend_error():
    be = CoolPropBackend('methane')
    before = be.viscosity(300.0, 40.0, PURE)
    be.viscosity(300.0, 1.0e300, PURE)
    assert be.viscosity(300.0, 40.0, PURE) == before


def test_viscosity_leaves_groups_unchanged():
    """A viscosity call between group evaluations changes nothing."""
    be = CoolPropBackend('methane')
    before = be.eval_groups(300.0, 2000.0, PURE)
    be.viscosity(200.0, 5000.0, PURE)
    assert be.eval_groups(300.0, 2000.0, PURE) == before


def test_composition_ignored_for_pure_fluid():
    be = CoolPropBackend('methane')
    assert be.viscosity(300.0, 40.0, (1.0,)) == be.viscosity(300.0, 40.0, ())
