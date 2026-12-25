"""Tests for the input records in chokedflow.inputs.

Each record carries its Mode as a class-level constant, not a field: the
mode is fixed by the record type and cannot be passed, changed, or
disagree with the type.
"""

import dataclasses

import pytest

from chokedflow.inputs import Mode, RecoveryInput, StagnationInput, StaticInput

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
