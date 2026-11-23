"""fastgreml: REML for dense-GRM mixed models."""
import os
import sys

__version__ = '0.1.0'

# the suite's shared core (falconer) lives next to the tool directories
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
