"""Import the tool packages (fastldsc, fastgreml, fastprscs, fasttwas) from the in-memory
API modules.

A tool package is always taken from the same checkout as this `falconer` package: the
API modules call into the tool's internals, so the two must match.  This holds whether
the checkout is installed (`pip install -e .`, see pyproject.toml), only on sys.path, or a
second working copy next to an installed one.  The package is loaded from its directory
directly, without adding anything to sys.path."""
import importlib
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIRS = {'fastldsc': 'ldsc', 'fastgreml': 'greml', 'fastprscs': 'prscs', 'fasttwas': 'twas'}


def tool_dir(name):
    return os.path.join(ROOT, _DIRS[name], name)


def import_tool(name, sub=None):
    """The tool package `name` (or its submodule `name.sub`) of this checkout."""
    d = tool_dir(name)
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(d, '__init__.py'),
                                                      submodule_search_locations=[d])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    else:
        have = os.path.dirname(os.path.realpath(getattr(mod, '__file__', None) or ''))
        if have != os.path.realpath(d):
            raise ImportError('%s is already imported from %s, but falconer is the checkout at %s: '
                              'both must come from the same checkout' % (name, have, ROOT))
    return mod if sub is None else importlib.import_module(name + '.' + sub)
