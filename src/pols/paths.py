"""Repository paths: the raw data (python -m pols.data) and the experiments' result folders."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw_data"
EXPERIMENTS = ROOT / "experiments"
PAPER_FIGURES = ROOT / "paper" / "figures"  # where the paper_*.py scripts write the paper's tables and figures
