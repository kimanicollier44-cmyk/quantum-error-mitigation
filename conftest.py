"""Root conftest: make the project root importable for bare `pytest`."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
