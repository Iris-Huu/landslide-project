"""Compatibility entry: inspect completed results; no test inference."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.training.read_completed_results import main

if __name__ == "__main__":
    main('segformer')
