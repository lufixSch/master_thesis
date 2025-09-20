"""Constans used accross the project"""

from pathlib import Path

# Common paths
PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
CODE_DIR = PROJECT_DIR / "code"
LOG_DIR = PROJECT_DIR / "logs"
PLOT_DIR = PROJECT_DIR / "plots"

# Fuzz factor for numeric expressions
EPSILON = 1e-10
