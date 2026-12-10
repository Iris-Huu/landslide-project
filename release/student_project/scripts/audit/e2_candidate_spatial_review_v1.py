"""Compatibility entry; current spatial review uses all seven C/D grids."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.audit.e2_candidate_spatial_review_v2 import main
if __name__ == "__main__": main()
