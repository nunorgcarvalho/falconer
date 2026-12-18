"""pytest configuration for tests/api.

Stage B transmission runs exclusively on the compiled C kernel (`_transmission.c`).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
