"""Pytest path setup.

Ensures the ``watcher`` package (located in this directory) is importable when
tests are run from inside ``instrumentation/watcher/`` via
``python -m pytest tests/test_config.py``. The parent directory
(``instrumentation/``) is added to ``sys.path`` so that
``from watcher.config import ...`` resolves.
"""

import sys
from pathlib import Path

_PARENT = str(Path(__file__).resolve().parent.parent)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
