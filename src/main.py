import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from tslearn.metrics import cdist_dtw

import plots
from analysis import (
    cluster_status_association,
    features_by_cluster,
    participant_profiles,
    permutation_test_participants,
    within_participant_consistency,
)
from clustering import (
    align_centers,
    bootstrap_participants,
    dtw_matrix,
    fit_kmeans,
    order_by_peak,
    silhouette_dtw,
    to_tslearn,
)
from config import K_RANGE, N_BOOTSTRAP, RESULTS_DIR, SEED
from features import extract_features, postprandial_deltas
from preprocessing import build_dataset, load_participant, participant_files


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def select_k(X, D, participants, n_boot_k):
    rows = []
    for k in K_RANGE:
        model, labels = fit_kmeans(X, k)
        _, labels_e = fit_kmeans(X, k, metric="euclidean")
        aris, _, _ = bootstrap_participants(X, participants, labels, k, n_boot_k, seed=SEED + k, n_init=1)
        rows.append(
            {
                "k": k,
                "silhouette_dtw": silhouette_dtw(D, labels),
                "silhouette_euclid": silhouette_dtw(D, labels_e),
                "inertia": model.inertia_,
                "ari_mean": aris.mean(),
                "ari_std": aris.std(),
                "min_cluster_size": int(np.bincount(labels).min()),
            }
        )
        print(rows[-1], flush=True)
    sel = pd.DataFrame(rows)
    sil = (sel["silhouette_dtw"] - sel["silhouette_dtw"].min()) / (sel["silhouette_dtw"].max() - sel["silhouette_dtw"].min())
    stab = sel["ari_mean"]
    sel["score"] = 0.5 * sil + 0.5 * stab
    eligible = sel[sel["min_cluster_size"] >= 0.03 * len(X)]
    best_k = int(eligible.loc[eligible["score"].idxmax(), "k"])
    return sel, best_k


def main(n_boot, n_boot_k, fixed_k=None, skip_selection=False):
    t0 = time.time()
    meta, curves, rel = build_dataset()
    log(f"{len(meta)} repas retenus, {meta['participant'].nunique()} participants", t0)

    pid0, path0 = next(iter(participant_files().items()))
    g_interp, missing, meals0 = load_participant(path0)
    day = g_interp.index.min().normalize() + pd.Timedelta(days=1)
    sl = slice(day, day + pd.Timedelta(days=1))
    plots.plot_preprocessing_example(g_interp.where(~missing)[sl], g_interp[sl], meals0[sl])

    deltas, t, _ = postprandial_deltas(curves, rel)
    features = extract_features(curves, rel)
    X, scale = to_tslearn(deltas)
    participants = meta["participant"].to_numpy()

    D = dtw_matrix(X)
    log("matrice DTW calculée", t0)

    sel_path = RESULTS_DIR / "selection_k.csv"
    if skip_selection and sel_path.exists():
        sel = pd.read_csv(sel_path)
        best_k = int(sel.loc[sel["score"].idxmax(), "k"])
    else:
        sel, best_k = select_k(X, D, participants, n_boot_k)
        sel.to_csv(sel_path, index=False)
        plots.plot_k_selection(sel, best_k)
    selected_k = best_k
    if fixed_k:
        best_k = fixed_k
    out = RESULTS_DIR / f"k{best_k}"
    out.mkdir(parents=True, exist_ok=True)
    plots.set_output_dir(out / "figures")
    log(f"k selectionne = {selected_k}, k analyse = {best_k}", t0)

    model, labels = fit_kmeans(X, best_k, n_init=10)
    model, labels = order_by_peak(model, labels)
    centers = model.cluster_centers_
    sil = silhouette_dtw(D, labels)
    _, labels_e = fit_kmeans(X, best_k, metric="euclidean", n_init=10)
    sil_e = silhouette_dtw(D, labels_e)
    plots.plot_centroids(deltas, t, labels, scale)

    summary, kw = features_by_cluster(features, labels)
    summary.to_csv(out / "descripteurs_par_groupe.csv")
    plots.plot_features(features, labels)

    aris, jacc, boot_centers, boot_means = bootstrap_participants(X, participants, labels, best_k, n_boot, seed=SEED, ref_centers=centers)
    ref_means = np.array([X[labels == c, :, 0].mean(axis=0) for c in range(best_k)])
    plots.plot_bootstrap(aris, jacc, ref_means, boot_means, t, scale)
    log("bootstrap terminé", t0)

    table, assoc = cluster_status_association(meta, labels)
    table.to_csv(out / "contingence_statut_groupe.csv")
    v_obs, p_perm, _ = permutation_test_participants(meta, labels)
    profiles = participant_profiles(meta, labels, best_k)
    profiles.to_csv(out / "profils_participants.csv")
    rho, p_rho = plots.plot_clinical(table, profiles)
    plots.plot_participant_heatmap(profiles, best_k)
    consist, p_consist, consist_null = within_participant_consistency(meta, labels)

    emb = TSNE(n_components=2, metric="precomputed", init="random", perplexity=40, random_state=SEED).fit_transform(D)
    plots.plot_embedding(emb, labels, meta["status"].astype(str).to_numpy())

    carbs_rho = features.assign(carbs=meta["carbs"]).corr(method="spearman").loc["carbs", "iauc"]

    meta.assign(cluster=labels).join(features).to_csv(out / "repas_avec_groupes.csv", index=False)

    results = {
        "n_meals": int(len(meta)),
        "n_participants": int(meta["participant"].nunique()),
        "meals_per_participant_median": float(meta.groupby("participant").size().median()),
        "status_counts_participants": meta.groupby("participant")["status"].first().value_counts().to_dict(),
        "k": best_k,
        "k_selected_by_criterion": selected_k,
        "cluster_sizes": np.bincount(labels).tolist(),
        "silhouette_dtw_kmeans": float(sil),
        "silhouette_euclid_kmeans_on_dtw": float(sil_e),
        "ari_dtw_vs_euclid": float(adjusted_rand_score(labels, labels_e)),
        "bootstrap_n": n_boot,
        "bootstrap_ari_median": float(np.median(aris)),
        "bootstrap_ari_ci95": [float(np.percentile(aris, 2.5)), float(np.percentile(aris, 97.5))],
        "bootstrap_jaccard_mean_per_cluster": jacc.mean(axis=0).round(3).tolist(),
        "kruskal_p_features": {k_: float(v) for k_, v in kw.items()},
        "status_chi2": {k_: float(v) for k_, v in assoc.items()},
        "status_cramers_v_participant_permutation_p": float(p_perm),
        "severity_vs_hba1c_spearman": [float(rho), float(p_rho)],
        "within_participant_dominant_share": float(consist),
        "within_participant_dominant_share_null": float(consist_null),
        "within_participant_p": float(p_consist),
        "carbs_vs_iauc_spearman": float(carbs_rho),
    }
    with open(out / "resultats.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print(summary.round(1).to_string())
    print(table)
    log("terminé", t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--n-boot-k", type=int, default=20)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--skip-selection", action="store_true")
    args = parser.parse_args()
    main(args.n_boot, args.n_boot_k, args.k, args.skip_selection)
