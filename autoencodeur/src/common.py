import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

AE_ROOT = Path(__file__).resolve().parents[1]
ROOT = AE_ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from clustering import to_tslearn
from config import PROCESSED_DIR, RESULTS_DIR, SEED
from features import postprandial_deltas

AE_RESULTS = AE_ROOT / "results"
AE_FIGURES = AE_RESULTS / "figures"
AE_RESULTS.mkdir(parents=True, exist_ok=True)
AE_FIGURES.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(os.environ.get("AE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
EPOCHS = int(os.environ.get("AE_EPOCHS", 100))


def load_data():
    meta = pd.read_csv(PROCESSED_DIR / "meals.csv")
    curves = np.load(PROCESSED_DIR / "curves.npy")
    rel = np.load(PROCESSED_DIR / "rel_minutes.npy")
    deltas, t, _ = postprandial_deltas(curves, rel)
    X3, scale = to_tslearn(deltas)
    X = X3[:, :, 0].astype(np.float32)
    return meta, curves, rel, deltas, t, X, scale


def reference_labels(k):
    df = pd.read_csv(RESULTS_DIR / f"k{k}" / "repas_avec_groupes.csv")
    return df["cluster"].to_numpy()
