import re

import numpy as np
import pandas as pd

from config import (
    BASELINE_WINDOW_MIN,
    MAX_GAP_MIN,
    MAX_MISSING_FRACTION,
    MIN_CARBS_G,
    MIN_GAP_NEXT_MEAL_MIN,
    POST_MEAL_MIN,
    PRE_MEAL_MIN,
    PROCESSED_DIR,
    RAW_DIR,
    STATUS_LABELS,
    STATUS_THRESHOLDS,
    STEP_MIN,
)

MEAL_MAP = {"breakfast": "Petit-déjeuner", "lunch": "Déjeuner", "dinner": "Dîner", "snack": "Collation", "snacks": "Collation"}


def participant_files():
    files = sorted(RAW_DIR.glob("CGMacros-*.csv"))
    return {int(re.search(r"(\d+)", f.stem).group(1)): f for f in files}


def load_participant(path, sensor="Libre GL"):
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").drop_duplicates("Timestamp").set_index("Timestamp")
    full_index = pd.date_range(df.index.min().floor("min"), df.index.max().ceil("min"), freq="1min")
    glucose = df[sensor].reindex(full_index)
    glucose = glucose.where((glucose >= 40) & (glucose <= 400))
    missing_mask = glucose.isna()
    glucose = glucose.interpolate(method="time", limit=MAX_GAP_MIN, limit_area="inside")
    meals = df.loc[df["Meal Type"].notna(), ["Meal Type", "Calories", "Carbs", "Protein", "Fat", "Fiber"]].copy()
    meals["Meal Type"] = meals["Meal Type"].astype(str).str.strip().str.lower().str.replace(r"\s*\d+$", "", regex=True).map(MEAL_MAP)
    meals = meals[meals["Meal Type"].notna()]
    return glucose, missing_mask, meals


def merge_close_meals(meals, window_min=30):
    if meals.empty:
        return meals
    meals = meals.sort_index()
    groups = (meals.index.to_series().diff() > pd.Timedelta(minutes=window_min)).cumsum()
    agg = {"Meal Type": "first", "Calories": "sum", "Carbs": "sum", "Protein": "sum", "Fat": "sum", "Fiber": "sum"}
    merged = meals.groupby(groups.values).agg(agg)
    merged.index = meals.index.to_series().groupby(groups.values).first().values
    return merged


def extract_meal_windows(pid, glucose, missing_mask, meals):
    rel = np.arange(-PRE_MEAL_MIN, POST_MEAL_MIN + 1, STEP_MIN)
    records, curves = [], []
    meals = merge_close_meals(meals)
    times = meals.index.to_list()
    for i, t0 in enumerate(times):
        row = meals.iloc[i]
        next_gap = (times[i + 1] - t0).total_seconds() / 60 if i + 1 < len(times) else np.inf
        prev_gap = (t0 - times[i - 1]).total_seconds() / 60 if i > 0 else np.inf
        if next_gap < MIN_GAP_NEXT_MEAL_MIN or prev_gap < PRE_MEAL_MIN:
            continue
        if not np.isfinite(row["Carbs"]) or row["Carbs"] <= MIN_CARBS_G:
            continue
        stamps = t0 + pd.to_timedelta(rel, unit="min")
        window_1min = pd.date_range(stamps[0], stamps[-1], freq="1min")
        raw_missing = missing_mask.reindex(window_1min, fill_value=True).mean()
        if raw_missing > MAX_MISSING_FRACTION:
            continue
        values = glucose.reindex(stamps).to_numpy(dtype=float)
        if np.isnan(values).any():
            values = pd.Series(values).interpolate(limit_direction="both").to_numpy()
        if np.isnan(values).any():
            continue
        records.append(
            {
                "participant": pid,
                "meal_time": t0,
                "meal_type": row["Meal Type"],
                "calories": row["Calories"],
                "carbs": row["Carbs"],
                "protein": row["Protein"],
                "fat": row["Fat"],
                "fiber": row["Fiber"],
                "hour": t0.hour + t0.minute / 60,
                "missing_fraction": raw_missing,
            }
        )
        curves.append(values)
    return pd.DataFrame(records), np.array(curves).reshape(-1, len(rel)), rel


def load_bio():
    bio_path = RAW_DIR / "bio.csv"
    bio = pd.read_csv(bio_path)
    bio.columns = [c.strip() for c in bio.columns]
    id_col = next(c for c in bio.columns if c.lower() in ("subject", "participant", "id", "subject id"))
    bio = bio.rename(columns={id_col: "participant"})
    bio["participant"] = bio["participant"].astype(int)
    a1c_col = next(c for c in bio.columns if c.lower().startswith("a1c"))
    fg_col = next(c for c in bio.columns if c.lower().startswith("fasting glu"))
    keep = {a1c_col: "hba1c", fg_col: "fasting_glucose", "BMI": "bmi", "Age": "age", "Gender": "gender"}
    bio = bio.rename(columns=keep)[["participant", *keep.values()]]
    bio["status"] = pd.cut(
        bio["hba1c"],
        bins=[-np.inf, STATUS_THRESHOLDS[0], STATUS_THRESHOLDS[1], np.inf],
        labels=list(STATUS_LABELS),
        right=False,
    )
    return bio


def build_dataset(sensor="Libre GL"):
    all_meta, all_curves, rel = [], [], None
    for pid, path in participant_files().items():
        glucose, missing_mask, meals = load_participant(path, sensor)
        meta, curves, rel = extract_meal_windows(pid, glucose, missing_mask, meals)
        if len(meta):
            all_meta.append(meta)
            all_curves.append(curves)
    meta = pd.concat(all_meta, ignore_index=True)
    curves = np.vstack(all_curves)
    bio = load_bio()
    meta = meta.merge(bio, on="participant", how="left")
    meta.to_csv(PROCESSED_DIR / "meals.csv", index=False)
    np.save(PROCESSED_DIR / "curves.npy", curves)
    np.save(PROCESSED_DIR / "rel_minutes.npy", rel)
    return meta, curves, rel
