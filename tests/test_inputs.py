"""Tests for the input records in chokedflow.inputs.

Each record carries its Mode as a class-level constant, not a field: the
mode is fixed by the record type and cannot be passed, changed, or
disagree with the type.

Meter(d, D=inf, Cd=1.0) describes the restriction: throat diameter d
(required), upstream pipe diameter D (inf for an infinite upstream area),
and discharge coefficient Cd. beta = d / D is derived, not stored. Records
are not validated on construction; the solvers check them.
"""

import dataclasses
import math

import pytest

from chokedflow.inputs import (
    Meter,
    Mode,
    RecoveryInput,
    StagnationInput,
    StaticInput,
)

RECORDS = [
    (StagnationInput, Mode.STAGNATION, ('p0', 'T0')),
    (StaticInput, Mode.STATIC, ('p1', 'T1')),
    (RecoveryInput, Mode.RECOVERY, ('p1', 'T_rec')),
]
IDS = [cls.__name__ for cls, _, _ in RECORDS]


@pytest.mark.parametrize('cls, mode, names', RECORDS, ids=IDS)
def test_mode_value(cls, mode, names):
    assert cls.mode == mode
    assert cls(1.0e5, 300.0).mode == mode


@pytest.mark.parametrize('cls, mode, names', RECORDS, ids=IDS)
def test_mode_is_not_a_field(cls, mode, names):
    assert tuple(f.name for f in dataclasses.fields(cls)) == names


@pytest.mark.parametrize('cls, mode, names', RECORDS, ids=IDS)
def test_mode_not_accepted_positionally(cls, mode, names):
    with pytest.raises(TypeError):
        cls(1.0e5, 300.0, mode)


@pytest.mark.parametrize('cls, mode, names', RECORDS, ids=IDS)
def test_mode_not_accepted_by_keyword(cls, mode, names):
    with pytest.raises(TypeError):
        cls(1.0e5, 300.0, mode=mode)


@pytest.mark.parametrize('cls, mode, names', RECORDS, ids=IDS)
def test_mode_not_in_repr_or_equality(cls, mode, names):
    a, b = cls(1.0e5, 300.0), cls(1.0e5, 300.0)
    assert a == b
    assert 'mode' not in repr(a)


# ---------------------------------------------------------------------------
# Meter
# ---------------------------------------------------------------------------


def test_meter_fields():
    assert tuple(f.name for f in dataclasses.fields(Meter)) == ('d', 'D', 'Cd')


def test_meter_defaults():
    m = Meter(0.01)
    assert m.D == math.inf
    assert m.Cd == 1.0
    assert m.beta == 0.0


def test_meter_requires_throat_diameter():
    with pytest.raises(TypeError):
        Meter()


def test_meter_beta_is_derived():
    m = Meter(0.01, 0.04, 0.99)
    assert m.beta == 0.25
    assert 'beta' not in (f.name for f in dataclasses.fields(Meter))


def test_meter_is_frozen():
    m = Meter(0.01, 0.04)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.d = 0.02


def test_meter_not_validated_on_construction():
    m = Meter(-1.0, math.nan, 0.0)
    assert m.d == -1.0
    assert math.isnan(m.D)
