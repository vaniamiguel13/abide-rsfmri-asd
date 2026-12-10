import sys
from pathlib import Path

# the package is not installed; make src/ importable for every test module, whatever the collection order
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
