"""Consistency tests for the fluid-name tables.

The tables are written out by hand (they translate directly to other
languages and every accepted spelling can be found by search), so these
tests keep them in step with each other and with each backend:

- chokedflow.backends.fluid_names: FLUID_IDS (canonical IDs), FORMULAS (exact,
  case-sensitive), WORD_NAMES (lowercase), and canonical_fluid_id().
- chokedflow.backends.coolprop: _COOLPROP_NAMES (canonical ID -> CoolProp
  name).

Adding a fluid means adding it to FLUID_IDS, WORD_NAMES, each backend's
name table, and FORMULAS if it has a formula; these tests fail if any of
those is missed.
"""

import pytest

from chokedflow.backends.fluid_names import (
    FLUID_IDS,
    FORMULAS,
    WORD_NAMES,
    canonical_fluid_id,
)

# ---------------------------------------------------------------------------
# Table shape and conventions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'name, keys',
    [
        ('FLUID_IDS', list(FLUID_IDS)),
        ('FORMULAS', list(FORMULAS)),
        ('WORD_NAMES', list(WORD_NAMES)),
    ],
)
def test_sorted_by_key(name, keys):
    assert keys == sorted(keys), name


def test_fluid_ids_unique():
    assert len(set(FLUID_IDS)) == len(FLUID_IDS)


@pytest.mark.parametrize('fid', FLUID_IDS)
def test_fluid_id_is_lowercase_word(fid):
    assert fid == fid.lower()
    assert fid.replace('_', '').isalpha()


@pytest.mark.parametrize('key', list(WORD_NAMES))
def test_word_names_are_lowercase(key):
    assert key == key.lower()


@pytest.mark.parametrize('formula', list(FORMULAS))
def test_formulas_have_a_capital_letter(formula):
    """Every element symbol starts with a capital, so every formula does."""
    assert formula != formula.lower()


def test_formulas_and_word_names_are_disjoint():
    assert not set(FORMULAS) & set(WORD_NAMES)


# ---------------------------------------------------------------------------
# Every table points at canonical IDs, and every ID is reachable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('formula, fid', FORMULAS.items())
def test_formula_targets_are_canonical(formula, fid):
    assert fid in FLUID_IDS


@pytest.mark.parametrize('name, fid', WORD_NAMES.items())
def test_word_name_targets_are_canonical(name, fid):
    assert fid in FLUID_IDS


@pytest.mark.parametrize('fid', FLUID_IDS)
def test_canonical_id_is_a_word_name(fid):
    assert WORD_NAMES[fid] == fid


def test_each_fluid_has_at_most_one_formula():
    targets = list(FORMULAS.values())
    assert len(targets) == len(set(targets))


# ---------------------------------------------------------------------------
# canonical_fluid_id()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('fid', FLUID_IDS)
def test_resolve_canonical(fid):
    assert canonical_fluid_id(fid) == fid
    assert canonical_fluid_id(fid.upper()) == fid


@pytest.mark.parametrize('formula, fid', FORMULAS.items())
def test_resolve_formula_exact(formula, fid):
    assert canonical_fluid_id(formula) == fid


@pytest.mark.parametrize('formula', list(FORMULAS))
def test_formula_wrong_case_rejected(formula):
    for spelling in {formula.lower(), formula.upper()} - {formula}:
        if spelling.lower() in WORD_NAMES:
            continue  # a lowercase spelling that is also a word name
        with pytest.raises(ValueError):
            canonical_fluid_id(spelling)


@pytest.mark.parametrize('bad', ['', 'propane', 'R744', 'carbon dioxide'])
def test_resolve_unknown(bad):
    with pytest.raises(ValueError):
        canonical_fluid_id(bad)


# ---------------------------------------------------------------------------
# CoolProp backend table
# ---------------------------------------------------------------------------


def _coolprop_names():
    pytest.importorskip('CoolProp')
    from chokedflow.backends.coolprop import _COOLPROP_NAMES

    return _COOLPROP_NAMES


def test_coolprop_covers_every_fluid():
    names = _coolprop_names()
    assert list(names) == list(FLUID_IDS)  # same IDs, same (sorted) order


def test_coolprop_names_resolve_to_their_id():
    for fid, cp_name in _coolprop_names().items():
        assert WORD_NAMES[cp_name.lower()] == fid, cp_name


def test_refprop_names_resolve_to_their_id():
    """REFPROP names as CoolProp records them: words in any case, formulas
    exactly (REFPROP names CO2 and N2O by formula)."""
    CP = pytest.importorskip('CoolProp.CoolProp')
    for fid, cp_name in _coolprop_names().items():
        rp_name = CP.get_fluid_param_string(cp_name, 'REFPROP_name')
        if rp_name in FORMULAS:
            assert FORMULAS[rp_name] == fid, rp_name
        else:
            assert WORD_NAMES[rp_name.lower()] == fid, rp_name
