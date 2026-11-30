"""Import the tool packages (fastldsc, fastgreml, fastprscs, fasttwas) from the in-memory
API modules.

After `pip install -e .` they are top-level packages (see pyproject.toml).  In a plain
checkout that is only on sys.path (PYTHONPATH=<checkout>), the tool directory is put on the
path first, as the `falconer` command does for the tool it runs."""
import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIRS = {'fastldsc': 'ldsc', 'fastgreml': 'greml', 'fastprscs': 'prscs', 'fasttwas': 'twas'}


def import_tool(name, sub=None):
    """The tool package `name` (or its submodule `name.sub`)."""
    full = name if sub is None else name + '.' + sub
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
    d = os.path.join(ROOT, _DIRS[name])
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(full)
