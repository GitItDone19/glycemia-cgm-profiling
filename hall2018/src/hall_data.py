import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HALL_ROOT = Path(__file__).resolve().parents[1]
ROOT = HALL_ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "autoencodeur" / "src"))

from features import baseline_values, postprandial_deltas

RAW = ROOT / "data" / "raw" / "hall2018"
HALL_RESULTS = HALL_ROOT / "results"
HALL_FIGURES = HALL_RESULTS / "figures"
HALL_RESULTS.mkdir(parents=True, exist_ok=True)
HALL_FIGURES.mkdir(parents=True, exist_ok=True)

GRID_REL = np.arange(-30, 121, 5)
MEAL_TYPES = ["CF", "PB", "Bar"]
MEAL_NAMES = {"CF": "Céréales et lait", "PB": "Sandwich beurre de cacahuète", "Bar": "Barre protéinée"}
DIAGNOSIS_ORDER = ["non-diabetic", "pre-diabetic", "diabetic"]
DIAGNOSIS_LABELS = {"non-diabetic": "Non diabétique", "pre-diabetic": "Prédiabète", "diabetic": "Diabète"}
MAX_GAP_MIN = 25


def clinical_table():
    con = sqlite3.connect(RAW / "s014.raw")
    table = pd.read_sql("select * from clinical", con)
    con.close()
    for col in ("A1C", "SSPG", "BMI", "FBG", "Age"):
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table.set_index("userID")


def resample_curve(times, values):
    rel = (times - times.iloc[0]).dt.total_seconds().to_numpy() / 60.0 - 30.0
    order = np.argsort(rel)
    rel, values = rel[order], values.to_numpy(dtype=float)[order]
    if rel[0] > GRID_REL[0] + 5 or rel[-1] < GRID_REL[-1] - 5:
        return None
    if np.max(np.diff(rel)) > MAX_GAP_MIN:
        return None
    return np.interp(GRID_REL, rel, values)


def load_meal_curves():
    raw = pd.read_csv(RAW / "s015.raw", sep="\t", parse_dates=["time"])
    raw["GlucoseValue"] = pd.to_numeric(raw["GlucoseValue"].replace({"Low": 40, "High": 400}), errors="coerce")
    raw = raw.dropna(subset=["GlucoseValue"])
    rows, curves, dropped = [], [], []
    for (user, meal), g in raw.groupby(["userID", "Meal"], sort=True):
        curve = resample_curve(g["time"], g["GlucoseValue"])
        parts = meal.split()
        if curve is None:
            dropped.append((user, meal))
            continue
        rows.append({"userID": user, "meal": meal, "meal_type": parts[0], "replicate": int(parts[1])})
        curves.append(curve)
    meta = pd.DataFrame(rows)
    curves = np.array(curves)
    return meta, curves, dropped


def meal_deltas(curves):
    deltas, t, base = postprandial_deltas(curves, GRID_REL)
    return deltas, t, base


def complete_persons(meta):
    counts = meta.groupby(["userID", "meal_type"]).size().unstack(fill_value=0)
    return counts.index[(counts[MEAL_TYPES] >= 1).all(axis=1)].tolist()
