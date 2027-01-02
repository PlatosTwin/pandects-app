"""Backend tests.

Importing this package installs the test env guard (``support/env.py``)
before any test module imports ``backend.app``. Run the suite as the package:
``python -m unittest discover -s backend/tests -t .``.
"""

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
