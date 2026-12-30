"""Tests for the facade: Fluid and api.solve.

The facade may raise for setup errors (unknown backend, bad backend
arguments, unsupported input types) but never for physical failures, which
are reported through Result.status.
"""

import dataclasses
import math

import pytest

import chokedflow
from chokedflow.api import solve
from chokedflow.backends.ideal import IdealGasBackend
from chokedflow.fluid import Fluid
from chokedflow.inputs import (
    Meter,
    Mode,
    RecoveryInput,
    StagnationInput,
    StaticInput,
)
from chokedflow.options import SolverOptions
from chokedflow.results import Result
from chokedflow.solvers import static
from chokedflow.solvers.stagnation import run
from chokedflow.status import CheckLevel, Status

IDEAL_KW = {'M': 0.028, 'gamma': 1.4}
INP = StagnationInput(5.0e6, 300.0)


def _n2():
    return Fluid('nitrogen', backend='ideal', **IDEAL_KW)


def _same_result(a, b):
    """Field-by-field equality, treating NaN as equal to NaN."""
    for f in dataclasses.fields(Result):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, float) and math.isnan(x):
            assert isinstance(y, float) and math.isnan(y), f.name
        else:
            assert x == y, f.name


# ---------------------------------------------------------------------------
# Fluid
# ---------------------------------------------------------------------------


def test_fluid_ideal_constructs_backend():
    fluid = _n2()
    assert isinstance(fluid.backend, IdealGasBackend)
    assert fluid.backend.name == 'ideal'
    assert fluid.fluid_id == 'nitrogen'
    assert fluid.backend.fluid_id == 'nitrogen'
    assert fluid.backend.M == IDEAL_KW['M']
    assert fluid.backend.gamma == IDEAL_KW['gamma']


def test_fluid_caches_constants():
    fluid = _n2()
    assert fluid.constants == fluid.backend.constants()


def test_fluid_default_composition():
    assert _n2().z == (1.0,)


def test_fluid_composition_stored_as_tuple():
    fluid = Fluid('nitrogen', backend='ideal', z=[1.0], **IDEAL_KW)
    assert fluid.z == (1.0,)
    assert isinstance(fluid.z, tuple)


def test_fluid_repr():
    text = repr(_n2())
    assert 'nitrogen' in text
    assert 'ideal' in text


def test_fluid_unknown_backend():
    with pytest.raises(ValueError):
        Fluid('nitrogen', backend='no-such-backend')


def test_fluid_ideal_missing_arguments():
    with pytest.raises(TypeError):
        Fluid('nitrogen', backend='ideal')


def test_fluid_ideal_bad_arguments():
    with pytest.raises(ValueError):
        Fluid('nitrogen', backend='ideal', M=0.028, gamma=0.9)


def test_fluid_default_backend_is_coolprop():
    pytest.importorskip('CoolProp')
    fluid = Fluid('methane')
    assert fluid.backend.name == 'coolprop'
    assert fluid.fluid_id == 'methane'


@pytest.mark.parametrize(
    'given, canonical',
    [('CH4', 'methane'), ('Methane', 'methane'), ('CO2', 'carbon_dioxide')],
)
def test_fluid_takes_canonical_id_from_backend(given, canonical):
    pytest.importorskip('CoolProp')
    assert Fluid(given).fluid_id == canonical


def test_fluid_backend_name_any_case():
    fluid = Fluid('nitrogen', backend='Ideal', **IDEAL_KW)
    assert fluid.backend.name == 'ideal'


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------


def test_solve_matches_run():
    fluid = _n2()
    _same_result(
        solve(fluid, INP),
        run(fluid.backend, fluid.z, INP, SolverOptions()),
    )


def test_solve_default_options():
    res = solve(_n2(), INP)
    assert res.checks == SolverOptions().checks


def test_solve_passes_options():
    opts = SolverOptions(checks=CheckLevel.NONE)
    assert solve(_n2(), INP, opts).checks == CheckLevel.NONE


def test_solve_passes_guess():
    fluid = _n2()
    cold = solve(fluid, StagnationInput(5.0e6, 300.0))
    hot = StagnationInput(5.0e6, 310.0)
    guess = (cold.T_star * 310.0 / 300.0, cold.rho_star)
    _same_result(
        solve(fluid, hot, guess=guess),
        run(fluid.backend, fluid.z, hot, SolverOptions(), guess),
    )


def test_solve_result_fields():
    res = solve(_n2(), INP)
    assert res.ok
    assert res.mode == Mode.STAGNATION
    assert res.fluid_id == 'nitrogen'
    assert res.backend == 'ideal'


METER = Meter(0.01, 0.02, 0.99)


def test_solve_static_dispatches_to_static_run():
    fluid = _n2()
    inp = StaticInput(5.0e6, 300.0)
    _same_result(
        solve(fluid, inp, meter=METER),
        static.run(fluid.backend, fluid.z, inp, SolverOptions(), meter=METER),
    )


def test_solve_static_result_fields():
    res = solve(_n2(), StaticInput(5.0e6, 300.0), meter=METER)
    assert res.ok
    assert res.mode == Mode.STATIC
    assert res.p0 > 5.0e6


def test_solve_static_without_meter():
    fluid = _n2()
    inp = StaticInput(5.0e6, 300.0)
    _same_result(
        solve(fluid, inp),
        static.run(fluid.backend, fluid.z, inp, SolverOptions()),
    )


def test_solve_static_passes_options_and_guess():
    fluid = _n2()
    inp = StaticInput(5.0e6, 300.0)
    opts = SolverOptions(sensitivities=True)
    first = solve(fluid, inp, opts, meter=METER)
    guess = (first.T_star, first.rho_star)
    _same_result(
        solve(fluid, inp, opts, guess, meter=METER),
        static.run(fluid.backend, fluid.z, inp, opts, guess, meter=METER),
    )


def test_solve_stagnation_passes_meter():
    fluid = _n2()
    _same_result(
        solve(fluid, INP, meter=METER),
        run(fluid.backend, fluid.z, INP, SolverOptions(), meter=METER),
    )
    assert solve(fluid, INP, meter=METER).mdot > 0.0


def test_solve_meter_is_keyword_only():
    with pytest.raises(TypeError):
        solve(_n2(), INP, None, None, METER)


def test_solve_physical_failure_does_not_raise():
    res = solve(_n2(), StagnationInput(-1.0, 300.0))
    assert res.status == Status.INVALID_INPUT


@pytest.mark.parametrize(
    'inp',
    [
        RecoveryInput(5.0e6, 300.0),
        (5.0e6, 300.0),
    ],
)
def test_solve_unsupported_input(inp):
    with pytest.raises(TypeError):
        solve(_n2(), inp)


# ---------------------------------------------------------------------------
# Package namespace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'name',
    [
        'solve',
        'Fluid',
        'StagnationInput',
        'SolverOptions',
        'Result',
        'Status',
        'CheckLevel',
        'Mode',
    ],
)
def test_public_names(name):
    assert name in chokedflow.__all__
    assert hasattr(chokedflow, name)
