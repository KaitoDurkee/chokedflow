"""Tests for mass-basis densities at the interface.

Contract tested here:

- Result.rho0, Result.rho1, and Result.rho_star are mass densities in
  kg/m^3; Result.rho0_molar, Result.rho1_molar, and Result.rho_star_molar
  are the molar densities in mol/m^3, each placed directly after its mass
  field. rho = M rho_molar, with M the backend's molar mass.
- The density in guess = (T*, rho*) is a mass density in kg/m^3, so a
  converged result's (T_star, rho_star) is a valid warm start as is.
- The kernel stays molar; the conversion happens only when results are
  filled in and when the guess is read.
- Every other field is unchanged: p, T, u1, a*, G*, mdot, C*, and the
  sensitivities do not depend on the basis.
"""

import dataclasses
import math

import pytest

from chokedflow.inputs import Meter, StagnationInput, StaticInput
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import stagnation, static
from chokedflow.status import Status
from toy_backends import VirialBackend

PURE = (1.0,)
OPTS = SolverOptions()
METER = Meter(d=0.006, D=0.01, Cd=0.98)
BE = VirialBackend(5.0e-5)  # M = 0.016 kg/mol
M = BE.constants().M
PAIRS = [
    ('rho0', 'rho0_molar'),
    ('rho1', 'rho1_molar'),
    ('rho_star', 'rho_star_molar'),
]


def _stag():
    return stagnation.run(BE, StagnationInput(20.0e6, 300.0), PURE, OPTS)


def _static():
    return static.run(BE, StaticInput(20.0e6, 300.0), PURE, OPTS, meter=METER)


def test_molar_fields_follow_their_mass_fields():
    names = [f.name for f in dataclasses.fields(Result)]
    for mass, molar in PAIRS:
        assert names.index(molar) == names.index(mass) + 1


def test_molar_fields_default_to_nan():
    res = Result()
    for _, molar in PAIRS:
        assert math.isnan(getattr(res, molar))


@pytest.mark.parametrize('mass, molar', [PAIRS[0], PAIRS[2]])
def test_stagnation_mass_is_M_times_molar(mass, molar):
    res = _stag()
    assert res.status == Status.OK
    assert math.isfinite(getattr(res, molar))
    assert getattr(res, mass) == M * getattr(res, molar)


def test_stagnation_leaves_station1_nan():
    res = _stag()
    assert math.isnan(res.rho1)
    assert math.isnan(res.rho1_molar)


@pytest.mark.parametrize('mass, molar', PAIRS)
def test_static_mass_is_M_times_molar(mass, molar):
    res = _static()
    assert res.status == Status.OK
    assert math.isfinite(getattr(res, molar))
    assert getattr(res, mass) == M * getattr(res, molar)


def test_mass_flux_uses_mass_density():
    """G* = rho* a* with the mass density, with no factor of M."""
    res = _stag()
    assert res.G_star == pytest.approx(res.rho_star * res.a_star, rel=1e-14)


def test_static_continuity_with_mass_densities():
    """rho1 u1 A1 = mdot = Cd A* rho* a*, all in mass units."""
    res = _static()
    A1 = 0.25 * math.pi * METER.D**2
    A_star = 0.25 * math.pi * METER.d**2
    assert res.rho1 * res.u1 * A1 == pytest.approx(res.mdot, rel=1e-12)
    assert METER.Cd * A_star * res.rho_star * res.a_star == pytest.approx(
        res.mdot, rel=1e-12
    )


@pytest.mark.parametrize('mode', ['stagnation', 'static'])
def test_guess_is_mass_density(mode):
    """A converged (T*, rho*) is a valid warm start: zero Newton steps. The
    same density in mol/m^3 (a unit mix-up) is far from the root."""
    if mode == 'stagnation':
        ref = _stag()
        inp, kw, fn = StagnationInput(20.0e6, 300.0), {}, stagnation.run
    else:
        ref = _static()
        inp, kw, fn = StaticInput(20.0e6, 300.0), {'meter': METER}, static.run
    warm = fn(BE, inp, PURE, OPTS, (ref.T_star, ref.rho_star), **kw)
    assert warm.status == Status.OK
    assert warm.iterations == 0
    assert warm.rho_star == ref.rho_star
    wrong = fn(BE, inp, PURE, OPTS, (ref.T_star, ref.rho_star_molar), **kw)
    assert wrong.iterations > 0


def test_coolprop_mass_density_matches_flash():
    """rho* in kg/m^3 equals CoolProp's mass density at the throat."""
    pytest.importorskip('CoolProp')
    import CoolProp.CoolProp as CP

    from chokedflow.backends.coolprop import CoolPropBackend

    res = stagnation.run(
        CoolPropBackend('methane'), StagnationInput(10.0e6, 300.0), PURE, OPTS
    )
    assert res.status == Status.OK
    state = CP.AbstractState('HEOS', 'Methane')
    state.update(CP.DmolarT_INPUTS, res.rho_star_molar, res.T_star)
    assert res.rho_star == pytest.approx(state.rhomass(), rel=1e-14)
    state.update(CP.PT_INPUTS, 10.0e6, 300.0)
    assert res.rho0 == pytest.approx(state.rhomass(), rel=1e-10)
