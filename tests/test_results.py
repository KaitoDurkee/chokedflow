"""Tests for Result.to_record(), the flat output schema.

Contract:

- Keys are exactly the dataclass field names, in field order. Properties
  such as ok are not fields and are not included.
- Enum fields (status, mode, checks) are written as their member names,
  as plain str, so CSV files are readable and map back with Enum[name].
- Every other value is passed through unchanged; NaN stays NaN.
- The schema version is file metadata, not a column.
- The record is a new dict: changing it does not change the Result.
"""

import dataclasses
import math

import pytest

from chokedflow.inputs import Mode
from chokedflow.results import Result
from chokedflow.status import Checks, Status

ENUM_FIELDS = {'status': Status, 'mode': Mode, 'checks': Checks}


def _sample():
    return Result(
        status=Status.OK,
        mode=Mode.STAGNATION,
        p0=5.0e6,
        T0=300.0,
        rho0=2004.6,
        T_star=250.0,
        rho_star=1270.6,
        p_star=2.64e6,
        a_star=322.3,
        G_star=11466.0,
        C_star=0.6847,
        iterations=3,
        residual_norm=2.0e-15,
        checks=Checks.BASIC,
        backend='ideal',
        backend_version='1',
        fluid_id='nitrogen',
        message='',
    )


def test_keys_are_field_names_in_order():
    rec = _sample().to_record()
    assert list(rec) == [f.name for f in dataclasses.fields(Result)]


def test_no_schema_version_column():
    rec = _sample().to_record()
    assert not any('schema' in key.lower() for key in rec)


def test_ok_property_not_a_column():
    assert 'ok' not in _sample().to_record()


@pytest.mark.parametrize('name, enum', ENUM_FIELDS.items())
def test_enums_written_as_names(name, enum):
    res = _sample()
    rec = res.to_record()
    assert type(rec[name]) is str
    assert rec[name] == getattr(res, name).name


@pytest.mark.parametrize('name, enum', ENUM_FIELDS.items())
def test_enum_names_map_back(name, enum):
    res = _sample()
    rec = res.to_record()
    assert enum[rec[name]] == getattr(res, name)


@pytest.mark.parametrize(
    'status', [Status.NOT_CONVERGED, Status.OUT_OF_RANGE, Status.TWO_PHASE]
)
def test_failure_status_name(status):
    res = dataclasses.replace(_sample(), status=status)
    assert res.to_record()['status'] == status.name


def test_other_values_pass_through():
    res = _sample()
    rec = res.to_record()
    for f in dataclasses.fields(Result):
        if f.name in ENUM_FIELDS:
            continue
        value = getattr(res, f.name)
        if isinstance(value, float) and math.isnan(value):
            assert math.isnan(rec[f.name]), f.name
        else:
            assert rec[f.name] == value, f.name
        assert type(rec[f.name]) is type(value), f.name


def test_nan_stays_nan():
    res = _sample()  # sat_margin_K and sensitivities left at NaN
    rec = res.to_record()
    for name in ('sat_margin_K', 'dlnCstar_dlnp0', 'dlnCstar_dlnT0'):
        assert math.isnan(rec[name]), name


def test_default_result_converts():
    """The starting record that run() fills in must also be writable."""
    rec = Result().to_record()
    assert list(rec) == [f.name for f in dataclasses.fields(Result)]
    assert rec['status'] == Result().status.name


def test_record_is_a_copy():
    res = _sample()
    rec = res.to_record()
    rec['T_star'] = -1.0
    rec['status'] = 'CHANGED'
    assert res.T_star == 250.0
    assert res.status == Status.OK
    assert res.to_record()['T_star'] == 250.0


def test_field_names_and_order():
    """The output schema: column names and order are public API."""
    assert [f.name for f in dataclasses.fields(Result)] == [
        'status',
        'mode',
        'd',
        'D',
        'beta',
        'Cd',
        'p0',
        'T0',
        'rho0',
        'rho0_molar',
        'p1',
        'T1',
        'rho1',
        'rho1_molar',
        'a1',
        'u1',
        'Ma1',
        'p_star',
        'T_star',
        'rho_star',
        'rho_star_molar',
        'a_star',
        'G_star',
        'C_star',
        'mdot',
        'iterations',
        'residual_norm',
        'checks',
        'sat_margin_K',
        'dlnCstar_dlnp0',
        'dlnCstar_dlnT0',
        'dlnmdot_dlnp0',
        'dlnmdot_dlnT0',
        'dlnmdot_dlnp1',
        'dlnmdot_dlnT1',
        'dlnmdot_dlnCd',
        'dlnmdot_dlnd',
        'dlnmdot_dlnD',
        'backend',
        'backend_version',
        'fluid_id',
        'message',
    ]


def test_new_fields_default_to_nan():
    res = Result()
    for name in (
        'p1',
        'T1',
        'rho1',
        'a1',
        'u1',
        'Ma1',
        'd',
        'D',
        'beta',
        'Cd',
        'mdot',
        'dlnmdot_dlnp0',
        'dlnmdot_dlnT0',
        'dlnmdot_dlnp1',
        'dlnmdot_dlnT1',
        'dlnmdot_dlnCd',
        'dlnmdot_dlnd',
        'dlnmdot_dlnD',
    ):
        assert math.isnan(getattr(res, name)), name
