import common
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from clustering import jaccard_matched
from common import AE_RESULTS, SEED, load_data
from grid_search import fit_gmm
from model import encode, reconstruct, train_autoencoder

MSE_TOLERANCE = 1.25


def minmax(s):
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def select_config(grid, n_components):
    g = grid[grid["n_components"] == n_components].copy()
    eligible = g[g["val_mse"] <= MSE_TOLERANCE * g["val_mse"].min()].copy()
    eligible = eligible[eligible["min_cluster_share"] >= 0.03]
    eligible["score"] = 0.5 * minmax(eligible["silhouette_dtw"]) + 0.5 * minmax(eligible["seed_ari"])
    ranked = eligible.sort_values("score", ascending=False)
    return ranked.iloc[0].to_dict(), ranked


def order_components(X, labels, k):
    peaks = np.array([X[labels == c].max(axis=1).mean() for c in range(k)])
    order = np.argsort(peaks)
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap


def fit_pipeline(X_train, cfg, seed):
    model = train_autoencoder(X_train, int(cfg["channels"]), int(cfg["latent_dim"]), float(cfg["lr"]), seed)
    Z = encode(model, X_train)
    gmm = fit_gmm(Z, int(cfg["n_components"]), cfg["covariance_type"], seed, n_init=10)
    return model, gmm


def fit_final(X, cfg):
    model, gmm = fit_pipeline(X, cfg, SEED)
    Z = encode(model, X)
    k = int(cfg["n_components"])
    raw = gmm.predict(Z)
    remap = order_components(X, raw, k)
    labels = remap[raw]
    proba = np.zeros_like(gmm.predict_proba(Z))
    proba[:, remap] = gmm.predict_proba(Z)
    return model, gmm, Z, labels, proba


def bootstrap_pipeline(X, participants, ref_labels, cfg, n_boot, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(participants)
    index_by_pid = {p: np.where(participants == p)[0] for p in uniq}
    k = int(cfg["n_components"])
    aris, jaccards = [], []
    t0 = time.time()
    for b in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index_by_pid[p] for p in sample])
        model, gmm = fit_pipeline(X[idx], cfg, int(rng.integers(1e9)))
        labels = gmm.predict(encode(model, X))
        aris.append(adjusted_rand_score(ref_labels, labels))
        jaccards.append(jaccard_matched(ref_labels, labels, k, k))
        if (b + 1) % 10 == 0:
            print(f"[{time.time() - t0:7.1f}s] bootstrap {b + 1}/{n_boot} ARI median={np.median(aris):.3f}", flush=True)
    return np.array(aris), np.array(jaccards)


def main(ks, n_boot):
    meta, _, _, _, _, X, _ = load_data()
    participants = meta["participant"].to_numpy()
    grid = pd.read_csv(AE_RESULTS / "grid_search.csv")
    chosen = {}
    for k in ks:
        cfg, ranked = select_config(grid, k)
        ranked.head(10).to_csv(AE_RESULTS / f"top_configs_k{k}.csv", index=False)
        print(f"k={k} configuration retenue:", {a: cfg[a] for a in ["latent_dim", "channels", "lr", "covariance_type", "val_mse", "silhouette_dtw", "seed_ari", "ari_vs_dtw_kmeans"]}, flush=True)
        model, gmm, Z, labels, proba = fit_final(X, cfg)
        np.savez(AE_RESULTS / f"final_k{k}.npz", labels=labels, latent=Z, proba=proba, recon=reconstruct(model, X), history=np.array(model.history))
        aris, jacc = bootstrap_pipeline(X, participants, labels, cfg, n_boot, seed=SEED + k)
        np.savez(AE_RESULTS / f"bootstrap_k{k}.npz", aris=aris, jaccards=jacc)
        chosen[k] = {
            "config": {a: (float(cfg[a]) if a in ("lr", "val_mse", "silhouette_dtw", "seed_ari", "bic", "ari_vs_dtw_kmeans") else cfg[a]) for a in ["latent_dim", "channels", "lr", "n_components", "covariance_type", "val_mse", "silhouette_dtw", "seed_ari", "bic", "ari_vs_dtw_kmeans"]},
            "bootstrap_ari_median": float(np.median(aris)),
            "bootstrap_ari_ci95": [float(np.percentile(aris, 2.5)), float(np.percentile(aris, 97.5))],
            "bootstrap_jaccard_mean_per_cluster": jacc.mean(axis=0).round(3).tolist(),
            "cluster_sizes": np.bincount(labels, minlength=k).tolist(),
        }
        for key, value in chosen[k]["config"].items():
            if isinstance(value, (np.integer,)):
                chosen[k]["config"][key] = int(value)
        with open(AE_RESULTS / "chosen_configs.json", "w", encoding="utf-8") as f:
            json.dump(chosen, f, indent=2, ensure_ascii=False)
    print(json.dumps(chosen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--n-boot", type=int, default=100)
    args = parser.parse_args()
    main(args.k, args.n_boot)
