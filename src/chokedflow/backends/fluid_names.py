"""Canonical fluid identifiers and the rules for resolving fluid names.

Every real-gas backend identifies fluids by a canonical chokedflow ID: a
lowercase word such as 'methane' or 'carbon_dioxide'. This module holds
the list of supported IDs and the tables that map the spellings users
write onto them, so that every backend resolves names in the same way.

Accepted spellings:

- Word names match in any case: the canonical ID ('carbon_dioxide'), the
  CoolProp name ('CarbonDioxide'), and the REFPROP name ('METHANE').
  Except for carbon_dioxide and nitrous_oxide, all three are the same word
  and share one entry in WORD_NAMES.
- Chemical formulas match exactly, because case carries meaning in a
  formula: 'CO2' is accepted, but 'co2' and 'Co2' are not. REFPROP names
  carbon dioxide and nitrous oxide by formula, so 'CO2' and 'N2O' also
  cover those REFPROP names.

Formulas are checked first, then word names; anything else is rejected.
Refrigerant numbers (such as R744) are not accepted.

Each backend keeps its own table from canonical ID to the name its
property library expects. Adding a fluid therefore means adding it to
FLUID_IDS, WORD_NAMES (its canonical ID and any library name that differs
from it), FORMULAS (if it has a formula), and each backend's name table.

Attributes:
    FLUID_IDS: Canonical IDs of the supported fluids, sorted.
    FORMULAS: Chemical formula -> canonical ID; matched exactly.
    WORD_NAMES: Lowercase word name -> canonical ID; matched after
        lowercasing the input.

"""

# Canonical chokedflow fluid id -> CoolProp fluid string
FLUID_IDS: tuple[str, ...] = (
    'air',
    'argon',
    'carbon_dioxide',
    'helium',
    'hydrogen',
    'methane',
    'nitrogen',
    'nitrous_oxide',
    'oxygen',
    'water',
)


# Chemical formula -> canonical chokedflow fluid id
FORMULAS: dict[str, str] = {
    'Ar': 'argon',
    'CH4': 'methane',
    'CO2': 'carbon_dioxide',
    'H2': 'hydrogen',
    'H2O': 'water',
    'He': 'helium',
    'N2': 'nitrogen',
    'N2O': 'nitrous_oxide',
    'O2': 'oxygen',
}


# Lowercase word name (canonical, CoolProp, REFPROP) -> canonical chokedflow id
WORD_NAMES: dict[str, str] = {
    'air': 'air',
    'argon': 'argon',
    'carbon_dioxide': 'carbon_dioxide',
    'carbondioxide': 'carbon_dioxide',
    'helium': 'helium',
    'hydrogen': 'hydrogen',
    'methane': 'methane',
    'nitrogen': 'nitrogen',
    'nitrous_oxide': 'nitrous_oxide',
    'nitrousoxide': 'nitrous_oxide',
    'oxygen': 'oxygen',
    'water': 'water',
}


def canonical_fluid_id(name: str) -> str:
    """Return the canonical fluid ID for a fluid name or formula.

    Formulas are matched exactly (case-sensitive); word names are matched
    after lowercasing. See the module docstring for the accepted
    spellings.

    Args:
        name: Fluid name as written by the user, e.g. 'CH4', 'Methane',
            or 'carbon_dioxide'.

    Returns:
        The canonical ID, e.g. 'methane'.

    Raises:
        ValueError: If name is not a recognized fluid name or formula.

    """
    if name in FORMULAS:
        return FORMULAS[name]

    key: str = name.lower()
    if key in WORD_NAMES:
        return WORD_NAMES[key]

    raise ValueError(
        f'fluid must be one of {FLUID_IDS} or their formulas, got {name!r}'
    )
