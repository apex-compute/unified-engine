#!/usr/bin/env python3
"""Download, compile, and run Ternary Bonsai 8B from this model folder."""
from pathlib import Path
import sys


MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR.parent))

from bonsai.bonsai_test import main


if __name__ == '__main__':
    raise SystemExit(main(model_size='8b', model_dir=MODEL_DIR))
