"""FastAPI backend of the Motor Health platform."""

import sys
from pathlib import Path

# The backend reuses the feature engineering / inference code of ``ml_pipeline``
# (single source of truth for training and serving), which lives at the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
