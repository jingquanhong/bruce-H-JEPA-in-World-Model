"""Keep legacy offline tests importable after grouping under tests/."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"simulation"), str(ROOT/"control")]

sys.path.insert(0,str(ROOT))
