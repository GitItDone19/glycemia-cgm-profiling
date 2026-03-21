import numpy as np
import pandas as pd
from scipy import stats

from config import SEED, STATUS_LABELS


def cramers_v(table):
    chi2 = stats.chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, c = table.shape
    return np.sqrt(chi2 / (n * (min(r, c) - 1)))


def cluster_status_association(meta, labels):
    df = meta.assign(cluster=labels).dropna(subset=["status"])
    table = pd.crosstab(df["status"], df["cluster"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return table, {"chi2": chi2, "dof": dof, "p_value": p, "cramers_v": cramers_v(table)}


def participant_profiles(meta, labels, k):
    df = meta.assign(cluster=labels)
    frac = pd.crosstab(df["participant"], df["cluster"], normalize="index").reindex(columns=range(k), fill_value=0)
    frac.columns = [f"frac_c{c}" for c in frac.columns]
    bio = df.groupby("participant")[["hba1c", "fasting_glucose", "bmi", "age", "status"]].first()
    out = frac.join(bio)
    out["n_meals"] = df.groupby("participant").size()
    out["dominant_cluster"] = frac.to_numpy().argmax(axis=1)
    out["severity_index"] = (frac.to_numpy() * np.arange(k)).sum(axis=1) / (k - 1)
    return out


def permutation_test_participants(meta, labels, n_perm=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    df = meta.assign(cluster=labels).dropna(subset=["status"])
    pids = df["participant"].unique()
    status_by_pid = df.groupby("participant")["status"].first()
    observed = cramers_v(pd.crosstab(df["status"], df["cluster"]))
    null = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = pd.Series(rng.permutation(status_by_pid.to_numpy()), index=status_by_pid.index)
        null[i] = cramers_v(pd.crosstab(df["participant"].map(shuffled), df["cluster"]))
    return observed, (np.sum(null >= observed) + 1) / (n_perm + 1), null


def features_by_cluster(features, labels):
    df = features.assign(cluster=labels)
    summary = df.groupby("cluster").agg(
        n=("iauc", "size"),
        iauc_median=("iauc", "median"),
        peak_median=("peak_delta", "median"),
        time_to_peak_median=("time_to_peak", "median"),
        return_time_median=("return_time", "median"),
        returned_pct=("returned", lambda s: 100 * s.mean()),
        baseline_median=("baseline", "median"),
        delta_120_median=("delta_120", "median"),
    )
    tests = {}
    for col in ["iauc", "peak_delta", "time_to_peak", "delta_120", "baseline"]:
        groups = [g[col].dropna().to_numpy() for _, g in df.groupby("cluster")]
        tests[col] = stats.kruskal(*groups).pvalue
    return summary, tests


def within_participant_consistency(meta, labels, n_perm=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    df = meta.assign(cluster=labels)

    def score(lab):
        d = df.assign(cluster=lab)
        return d.groupby("participant")["cluster"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).mean()

    observed = score(labels)
    null = np.array([score(rng.permutation(labels)) for _ in range(n_perm)])
    return observed, (np.sum(null >= observed) + 1) / (n_perm + 1), null.mean()


def status_order():
    return list(STATUS_LABELS)
