"""fastldsc: LD Score regression, MESC and SLDP."""
import os
import sys

# the suite's shared core (falconer) and the TWAS weights engine (fasttwas) live next to this
# tool's directory
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_ROOT, os.path.join(_ROOT, 'twas')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
