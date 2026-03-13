import numpy as np
import pandas as pd

from config import BASELINE_WINDOW_MIN, RETURN_TOLERANCE


def baseline_values(curves, rel):
    mask = (rel <= 0) & (rel >= -BASELINE_WINDOW_MIN)
    return curves[:, mask].mean(axis=1)


def postprandial_deltas(curves, rel):
    base = baseline_values(curves, rel)
    post = rel >= 0
    return curves[:, post] - base[:, None], rel[post], base


def extract_features(curves, rel):
    deltas, t, base = postprandial_deltas(curves, rel)
    rows = []
    for d, b in zip(deltas, base):
        pos = np.clip(d, 0, None)
        i_peak = int(np.argmax(d))
        peak = d[i_peak]
        after = d[i_peak:]
        back = np.where(after <= RETURN_TOLERANCE)[0]
        returned = len(back) > 0 and peak > RETURN_TOLERANCE
        return_time = t[i_peak + back[0]] if returned else (t[0] if peak <= RETURN_TOLERANCE else np.nan)
        i_120 = np.searchsorted(t, 120)
        early = t <= 60
        rise_rate = (peak / max(t[i_peak], 1)) if t[i_peak] > 0 else 0.0
        fall = d[i_peak:]
        fall_t = t[i_peak:]
        decline_rate = np.polyfit(fall_t, fall, 1)[0] if len(fall) >= 3 else 0.0
        rows.append(
            {
                "baseline": b,
                "iauc": np.trapezoid(pos, t),
                "auc_total": np.trapezoid(d, t),
                "peak_delta": peak,
                "peak_abs": b + peak,
                "time_to_peak": t[i_peak],
                "return_time": return_time,
                "returned": bool(returned or peak <= RETURN_TOLERANCE),
                "delta_120": d[i_120],
                "delta_180": d[-1],
                "iauc_0_60": np.trapezoid(pos[early], t[early]),
                "rise_rate": rise_rate,
                "decline_rate": decline_rate,
                "cv_post": np.std(b + d) / np.mean(b + d),
            }
        )
    return pd.DataFrame(rows)
