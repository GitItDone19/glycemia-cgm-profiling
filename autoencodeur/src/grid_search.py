import common
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold

from clustering import dtw_matrix
from common import AE_RESULTS, SEED, load_data, reference_labels
from model import encode, reconstruction_mse, train_autoencoder

GRID = {"latent_dim": [2, 3, 4, 6, 8], "channels": [8, 16, 32], "lr": [1e-3, 3e-3]}
GMM_GRID = {"n_components": [2, 3, 4], "covariance_type": ["full", "diag"]}
N_SEEDS = 3
N_FOLDS = 5


def validation_mse(X, participants, cfg):
    scores = []
    for tr, va in GroupKFold(n_splits=N_FOLDS).split(X, groups=participants):
        model = train_autoencoder(X[tr], cfg["channels"], cfg["latent_dim"], cfg["lr"], SEED)
        scores.append(reconstruction_mse(model, X[va]))
    return float(np.mean(scores)), float(np.std(scores))


def fit_gmm(Z, n_components, covariance_type, seed, n_init=5):
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        n_init=n_init,
        max_iter=300,
        random_state=seed,
    )
    gmm.fit(Z)
    return gmm


def evaluate_config(cfg, X, participants, D_dtw, refs):
    val_mean, val_sd = validation_mse(X, participants, cfg)
    embeddings, train_mse = [], []
    for s in range(N_SEEDS):
        model = train_autoencoder(X, cfg["channels"], cfg["latent_dim"], cfg["lr"], SEED + s)
        embeddings.append(encode(model, X))
        train_mse.append(reconstruction_mse(model, X))
    rows = []
    for n_comp, cov in itertools.product(GMM_GRID["n_components"], GMM_GRID["covariance_type"]):
        labels, bics = [], []
        for s, Z in enumerate(embeddings):
            gmm = fit_gmm(Z, n_comp, cov, SEED + s)
            labels.append(gmm.predict(Z))
            bics.append(gmm.bic(Z))
        sil = [silhouette_score(D_dtw, l, metric="precomputed") if len(np.unique(l)) > 1 else np.nan for l in labels]
        seed_ari = [adjusted_rand_score(labels[i], labels[j]) for i in range(N_SEEDS) for j in range(i + 1, N_SEEDS)]
        row = {
            **cfg,
            "n_components": n_comp,
            "covariance_type": cov,
            "val_mse": val_mean,
            "val_mse_sd": val_sd,
            "train_mse": float(np.mean(train_mse)),
            "silhouette_dtw": float(np.nanmean(sil)),
            "seed_ari": float(np.mean(seed_ari)),
            "bic": float(np.mean(bics)),
            "min_cluster_share": float(np.mean([np.bincount(l, minlength=n_comp).min() / len(l) for l in labels])),
            "ari_vs_dtw_kmeans": float(np.mean([adjusted_rand_score(refs[n_comp], l) for l in labels])) if n_comp in refs else np.nan,
        }
        rows.append(row)
    return rows


def run_grid():
    t0 = time.time()
    meta, _, _, _, _, X, _ = load_data()
    participants = meta["participant"].to_numpy()
    D_dtw = dtw_matrix(X[:, :, None])
    refs = {k: reference_labels(k) for k in (2, 3)}
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows = []
    for i, cfg in enumerate(configs, 1):
        rows.extend(evaluate_config(cfg, X, participants, D_dtw, refs))
        pd.DataFrame(rows).to_csv(AE_RESULTS / "grid_search.csv", index=False)
        best = max(rows[-6:], key=lambda r: r["silhouette_dtw"])
        print(f"[{time.time() - t0:7.1f}s] {i}/{len(configs)} {cfg} val_mse={rows[-1]['val_mse']:.4f} best_sil={best['silhouette_dtw']:.3f}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run_grid()
