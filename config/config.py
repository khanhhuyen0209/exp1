# =============================================================================
# config/config.py — Dempster-EDL
# -----------------------------------------------------------------------------
# Single source of truth. Only file you need to edit.
# =============================================================================

import os

# ── Dataset ───────────────────────────────────────────────────────────────────
ID_DATASET = 'cifar10'   # 'cifar10' | 'cifar100'

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS = 200
NUM_RUNS   = 5
BATCH_SIZE = 64
SEED       = 42

# ── λ head configuration ──────────────────────────────────────────────────────
# Log-uniform spacing for λ generation
NUM_HEADS  = 10
LAMBDA_MIN = 0.01
LAMBDA_MAX = 3.0

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR   = './data'
OUTPUT_DIR = './outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def out(filename: str) -> str:
    return os.path.join(OUTPUT_DIR, filename)
