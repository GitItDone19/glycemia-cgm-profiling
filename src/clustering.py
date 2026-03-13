import numpy as np
from joblib import Parallel, delayed
from numba import njit, prange
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import dtw

from config import MAX_ITER, N_INIT, SAKOE_CHIBA_RADIUS, SEED

DTW_PARAMS = {"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": SAKOE_CHIBA_RADIUS}


def to_tslearn(deltas, scale=None):
    scale = float(np.std(deltas)) if scale is None else scale
    return (deltas / scale)[:, :, None], scale


@njit(cache=True)
def _dtw_band(a, b, r):
    n, m = a.shape[0], b.shape[0]
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - r)
        hi = min(m, i + r)
        for j in range(lo, hi + 1):
            d = (a[i - 1] - b[j - 1]) ** 2
            best = acc[i - 1, j - 1]
            if acc[i - 1, j] < best:
                best = acc[i - 1, j]
            if acc[i, j - 1] < best:
                best = acc[i, j - 1]
            acc[i, j] = d + best
    return np.sqrt(acc[n, m])


@njit(parallel=True, cache=True)
def _cdist(A, B, r, symmetric):
    na, nb = A.shape[0], B.shape[0]
    out = np.zeros((na, nb))
    for i in prange(na):
        start = i + 1 if symmetric else 0
        for j in range(start, nb):
            out[i, j] = _dtw_band(A[i], B[j], r)
    if symmetric:
        for i in range(na):
            for j in range(i + 1, nb):
                out[j, i] = out[i, j]
    return out


def dtw_matrix(X, Y=None):
    A = np.ascontiguousarray(X[:, :, 0])
    if Y is None:
        return _cdist(A, A, SAKOE_CHIBA_RADIUS, True)
    return _cdist(A, np.ascontiguousarray(Y[:, :, 0]), SAKOE_CHIBA_RADIUS, False)


def check_against_tslearn(X, n=20):
    D = dtw_matrix(X[:n])
    ref = np.array([[dtw(X[i], X[j], **DTW_PARAMS) for j in range(n)] for i in range(n)])
    return float(np.abs(D - ref).max())


def fit_kmeans(X, k, seed=SEED, n_init=N_INIT, metric="dtw"):
    model = TimeSeriesKMeans(
        n_clusters=k,
        metric=metric,
        metric_params=DTW_PARAMS if metric == "dtw" else None,
        n_init=n_init,
        max_iter=MAX_ITER,
        max_iter_barycenter=20,
        init="k-means++",
        random_state=seed,
        n_jobs=None,
    )
    labels = model.fit_predict(X)
    return model, labels


def order_by_peak(model, labels):
    peaks = model.cluster_centers_[:, :, 0].max(axis=1)
    order = np.argsort(peaks)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    model.cluster_centers_ = model.cluster_centers_[order]
    return model, remap[labels]


def silhouette_dtw(D, labels):
    if len(np.unique(labels)) < 2:
        return np.nan
    return silhouette_score(D, labels, metric="precomputed")


def assign_to_centers(X, centers, metric="dtw"):
    if metric == "euclidean":
        A = X[:, :, 0]
        B = centers[:, :, 0]
        d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)
    return dtw_matrix(X, centers).argmin(axis=1)


def jaccard_matched(ref, other, k_ref, k_other):
    J = np.zeros((k_ref, k_other))
    for a in range(k_ref):
        A = ref == a
        for b in range(k_other):
            B = other == b
            union = np.logical_or(A, B).sum()
            J[a, b] = np.logical_and(A, B).sum() / union if union else 0.0
    return J.max(axis=1)


def _one_bootstrap(X, idx, k, seed, n_init, metric):
    model, _ = fit_kmeans(X[idx], k, seed=seed, n_init=n_init, metric=metric)
    return model.cluster_centers_


def bootstrap_participants(X, participants, ref_labels, k, n_boot, seed=SEED, n_init=2, n_jobs=6, ref_centers=None, metric="dtw"):
    rng = np.random.default_rng(seed)
    uniq = np.unique(participants)
    index_by_pid = {p: np.where(participants == p)[0] for p in uniq}
    tasks = []
    for _ in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index_by_pid[p] for p in sample])
        tasks.append((idx, int(rng.integers(1e9))))
    all_centers = Parallel(n_jobs=n_jobs)(delayed(_one_bootstrap)(X, idx, k, s, n_init, metric) for idx, s in tasks)
    aris, jaccards, centers, means = [], [], [], []
    ref = None if ref_centers is None else ref_centers[:, :, 0]
    for c in all_centers:
        full = assign_to_centers(X, c, metric)
        aris.append(adjusted_rand_score(ref_labels, full))
        jaccards.append(jaccard_matched(ref_labels, full, k, k))
        centers.append(c[:, :, 0])
        if ref is not None:
            cost = np.array([[np.linalg.norm(r - x) for x in c[:, :, 0]] for r in ref])
            _, cols = linear_sum_assignment(cost)
            means.append(np.array([X[full == j, :, 0].mean(axis=0) if np.any(full == j) else np.full(X.shape[1], np.nan) for j in cols]))
    return np.array(aris), np.array(jaccards), centers, (np.array(means) if means else None)


def align_centers(ref_centers, centers):
    aligned = []
    for c in centers:
        cost = np.array([[np.linalg.norm(r - x) for x in c] for r in ref_centers])
        _, cols = linear_sum_assignment(cost)
        aligned.append(c[cols])
    return np.array(aligned)
