"""Repository paths: the raw data (python -m langsteer.data) and the results of the experiments.

LANGSTEER_RESULTS, if set, moves the results elsewhere (e.g. to rerun a study without touching the stored results).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw_data"
RESULTS = Path(os.environ.get("LANGSTEER_RESULTS", ROOT / "experiments" / "results"))
