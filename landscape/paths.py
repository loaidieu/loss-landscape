from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"        # MNIST, UCI digits, the text file
RUNS_DIR = PROJECT_ROOT / "runs"        # one folder per training run
RESULTS_DIR = PROJECT_ROOT / "results"  # experiment outputs (.npz + figures)
