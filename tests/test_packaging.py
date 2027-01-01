"""The package ships its py.typed marker (PEP 561)."""

from importlib.resources import files


def test_py_typed_marker_is_installed():
    assert files('chokedflow').joinpath('py.typed').is_file()
