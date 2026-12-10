"""Runs tests/test_mil.py without pytest (for an environment that has torch but no pytest)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import conftest  # noqa: F401,E402
import test_mil  # noqa: E402
for name in dir(test_mil):
    if name.startswith("test_"):
        getattr(test_mil, name)()
        print("ok", name)
