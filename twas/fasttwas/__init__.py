"""fasttwas: TWAS weights, association, post-processing and FOCUS."""
import os
import sys

# the suite's shared core (falconer) lives next to the tool directories
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
