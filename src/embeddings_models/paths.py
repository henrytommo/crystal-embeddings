"""Where data lives. Everything under data/ is gitignored."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JARVIS_DIR = ROOT / "data" / "inputs" / "jarvis"
OUTPUT_DIR = ROOT / "data" / "embeddings_exploration"
DATASET_DIR = OUTPUT_DIR / "dataset"
RUNS_DIR = OUTPUT_DIR / "runs"
