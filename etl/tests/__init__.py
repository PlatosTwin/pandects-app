# Test modules import shared helpers as `from fakes import ...`. Under
# `unittest discover -s tests` this folder is already on sys.path; this line
# makes the same import work for `python -m unittest tests.test_x`.
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.append(_TESTS_DIR)
