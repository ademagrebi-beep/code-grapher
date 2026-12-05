"""Makes ``src/`` importable without installing the package (works for unittest and pytest)."""
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_TESTS_DIR, "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import importlib.abc as _importlib_abc
import importlib.util as _importlib_util
import os as _os
import sys as _sys


class _DirectFileFinder(_importlib_abc.MetaPathFinder):
    """Fallback finder when FUSE readdir cache omits newly written .py files."""

    def find_spec(self, fullname, path, target=None):
        search_dirs = list(path) if path else [p for p in _sys.path if isinstance(p, str) and _os.path.isdir(p)]
        mod_name = fullname.rpartition(".")[2]
        for entry in search_dirs:
            candidate = _os.path.join(entry, mod_name + ".py")
            if _os.path.isfile(candidate):
                return _importlib_util.spec_from_file_location(fullname, candidate)
        return None


if not any(type(f).__name__ == "_DirectFileFinder" for f in _sys.meta_path):
    _sys.meta_path.append(_DirectFileFinder())
