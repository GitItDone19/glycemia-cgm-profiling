import common
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_samples, silhouette_score

from analysis import cluster_status_association, participant_profiles
from clustering import bootstrap_participants, dtw_matrix, fit_kmeans, order_by_peak
from common import AE_FIGURES, AE_RESULTS, RESULTS_DIR, SEED, load_data, reference_labels
from features import extract_features
from improvements import cv_scores, participant_descriptor_table

sns.set_theme(style="whitegrid", context="notebook")
METHOD_COLORS = {"k-means DTW (descripteurs/DTW)": "#2a6f97", "k-means euclidien": "#9aa5b1", "Auto-encodeur + GMM": "#e9a03b"}
NAMES = list(METHOD_COLORS)
FEATURE_LABELS = {
    "iauc": "iAUC",
    "peak_delta": "Pic Δ",
    "time_to_peak": "Temps au pic",
    "return_time": "Temps de retour",
    "delta_120": "Δ à 120 min",
    "baseline": "Glycémie pré-repas",
    "carbs": "Glucides du repas",
    "hour": "Heure du repas",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(AE_FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def align_to_reference(ref, other, k):
    C = np.zeros((k, k), dtype=int)
    for a, b in zip(ref, other):
        C[a, b] += 1
    rows, cols = linear_sum_assignment(-C)
    mapping = np.empty(k, dtype=int)
    mapping[cols] = rows
    return mapping[other], C


def partition_metrics(name, labels, k, meta, X3, D_dtw, D_euc, status_by_pid, boot, desc_table):
    profiles = participant_profiles(meta, labels, k)
    p = profiles.dropna(subset=["hba1c"])
    rho, p_rho = stats.spearmanr(p["hba1c"], p["severity_index"])
    _, assoc = cluster_status_association(meta, labels)
    cols = [c for c in profiles.columns if c.startswith("frac_c")]
    pids = status_by_pid.index
    y3 = status_by_pid.astype(str).to_numpy()
    y2 = np.where(y3 == "Normoglycémique", "normal", "dysglycemie")
    acc3 = cv_scores(profiles.loc[pids, cols].to_numpy(), y3, n_perm=100)
    acc2 = cv_scores(profiles.loc[pids, cols].to_numpy(), y2, n_perm=100)
    return {
        "methode": name,
        "k": k,
        "tailles": np.bincount(labels, minlength=k).tolist(),
        "silhouette_dtw": float(silhouette_score(D_dtw, labels, metric="precomputed")),
        "silhouette_euclid": float(silhouette_score(D_euc, labels, metric="precomputed")),
        "ari_boot_median": boot["median"],
        "ari_boot_q025": boot["q025"],
        "ari_boot_q975": boot["q975"],
        "spearman_hba1c": float(rho),
        "spearman_p": float(p_rho),
        "cramers_v": float(assoc["cramers_v"]),
        "precision_3_classes": acc3["accuracy"],
        "precision_3_classes_p": acc3["p_permutation"],
        "precision_normal_vs_dysglycemie": acc2["accuracy"],
        "precision_normal_vs_dysglycemie_p": acc2["p_permutation"],
    }


def disagreement_analysis(k, labels_dtw, labels_ae, proba, meta, features, D_dtw):
    aligned, C = align_to_reference(labels_dtw, labels_ae, k)
    disagree = aligned != labels_dtw
    df = features.copy()
    df["carbs"] = meta["carbs"].to_numpy()
    df["hour"] = meta["hour"].to_numpy()
    rows = []
    for col, label in FEATURE_LABELS.items():
        a = df.loc[~disagree, col].dropna()
        d = df.loc[disagree, col].dropna()
        u = stats.mannwhitneyu(d, a)
        iqr = np.subtract(*np.percentile(df[col].dropna(), [75, 25]))
        rows.append(
            {
                "descripteur": label,
                "mediane_accord": float(a.median()),
                "mediane_desaccord": float(d.median()),
                "difference_standardisee": float((d.median() - a.median()) / iqr) if iqr > 0 else 0.0,
                "p_mann_whitney": float(u.pvalue),
            }
        )
    feat_table = pd.DataFrame(rows)
    sil_dtw = silhouette_samples(D_dtw, labels_dtw, metric="precomputed")
    certainty = proba.max(axis=1)
    summary = {
        "k": k,
        "accord_pct": float(100 * (1 - disagree.mean())),
        "n_desaccords": int(disagree.sum()),
        "ari": float(adjusted_rand_score(labels_dtw, labels_ae)),
        "nmi": float(normalized_mutual_info_score(labels_dtw, labels_ae)),
        "certitude_gmm_accord_mediane": float(np.median(certainty[~disagree])),
        "certitude_gmm_desaccord_mediane": float(np.median(certainty[disagree])) if disagree.any() else np.nan,
        "silhouette_dtw_accord_mediane": float(np.median(sil_dtw[~disagree])),
        "silhouette_dtw_desaccord_mediane": float(np.median(sil_dtw[disagree])) if disagree.any() else np.nan,
        "p_certitude": float(stats.mannwhitneyu(certainty[disagree], certainty[~disagree]).pvalue) if disagree.any() else np.nan,
        "p_silhouette": float(stats.mannwhitneyu(sil_dtw[disagree], sil_dtw[~disagree]).pvalue) if disagree.any() else np.nan,
    }
    by_type = pd.crosstab(meta["meal_type"], disagree, normalize="index")
    summary["taux_desaccord_par_type_repas"] = {str(i): float(by_type.loc[i, True]) if True in by_type.columns else 0.0 for i in by_type.index}
    status = meta["status"].astype(str)
    summary["taux_desaccord_par_statut"] = {s: float(disagree[status == s].mean()) for s in status.unique()}
    chi = stats.chi2_contingency(pd.crosstab(status, disagree))
    summary["p_desaccord_vs_statut"] = float(chi[1])
    return aligned, disagree, C, feat_table, summary, sil_dtw, certainty


def plot_metrics(table, k):
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2))
    specs = [
        ("silhouette_dtw", "Silhouette (distance DTW)"),
        ("silhouette_euclid", "Silhouette (distance euclidienne)"),
        ("ari_boot_median", "Stabilité bootstrap (ARI médian, IC 95 %)"),
        ("spearman_hba1c", "Sévérité vs HbA1c (Spearman)"),
        ("precision_3_classes", "Précision statut (3 classes)"),
    ]
    for ax, (col, title) in zip(axes, specs):
        vals = [table.loc[table["methode"] == n, col].iloc[0] for n in NAMES]
        err = None
        if col == "ari_boot_median":
            lo = [vals[i] - table.loc[table["methode"] == n, "ari_boot_q025"].iloc[0] for i, n in enumerate(NAMES)]
            hi = [table.loc[table["methode"] == n, "ari_boot_q975"].iloc[0] - vals[i] for i, n in enumerate(NAMES)]
            err = [lo, hi]
        ax.bar(range(3), vals, color=[METHOD_COLORS[n] for n in NAMES], yerr=err, capsize=4)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["DTW", "Euclid.", "AE+GMM"])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
    fig.suptitle(f"Comparaison des trois approches (k = {k})", y=1.03)
    save(fig, f"01_comparaison_k{k}")


def plot_disagreement(k, t, deltas, labels_dtw, aligned, disagree, C, feat_table, certainty, sil_dtw):
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    sns.heatmap(C, annot=True, fmt="d", cmap="Blues", ax=axes[0], xticklabels=[f"AE G{i}" for i in range(k)], yticklabels=[f"DTW G{i}" for i in range(k)], cbar=False)
    axes[0].set_title("Table de contingence des deux partitions")
    palette = sns.color_palette("viridis", k)
    for a in range(k):
        for b in range(k):
            m = (labels_dtw == a) & (aligned == b)
            if m.sum() < 10:
                continue
            style = "-" if a == b else "--"
            axes[1].plot(t, deltas[m].mean(axis=0), style, color=palette[a], lw=2.6 if a == b else 1.8, label=f"DTW {a} / AE {b} (n={m.sum()})")
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_title("Profil moyen de chaque case (tirets = désaccord)")
    axes[1].set_xlabel("Minutes après le repas")
    axes[1].set_ylabel("Δ glucose (mg/dL)")
    axes[1].legend(fontsize=7)
    d = pd.DataFrame({"certitude GMM": certainty, "silhouette DTW": sil_dtw, "Accord": np.where(disagree, "Désaccord", "Accord")})
    mel = d.melt(id_vars="Accord")
    sns.boxplot(data=mel, x="variable", y="value", hue="Accord", palette={"Accord": "#8fb8d8", "Désaccord": "#e9a03b"}, ax=axes[2], fliersize=1.5)
    axes[2].set_title("Les désaccords sont-ils aux frontières ?")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")
    ft = feat_table.sort_values("difference_standardisee")
    axes[3].barh(ft["descripteur"], ft["difference_standardisee"], color=["#e9a03b" if p < 0.05 else "#b9c2cc" for p in ft["p_mann_whitney"]])
    axes[3].axvline(0, color="gray", lw=0.8)
    axes[3].set_title("Repas en désaccord vs accord\n(écart de médiane / IQR ; orange : p < 0,05)")
    save(fig, f"02_ecarts_k{k}")


def plot_latent(k, Z, labels_dtw, labels_ae, disagree):
    pcs = PCA(n_components=2).fit_transform(Z) if Z.shape[1] > 2 else Z
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    palette = sns.color_palette("viridis", k)
    for ax, lab, title in [(axes[0], labels_ae, "Groupes auto-encodeur + GMM"), (axes[1], labels_dtw, "Groupes k-means DTW")]:
        sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=lab, palette=palette, s=12, linewidth=0, ax=ax)
        ax.set_title(title)
    sns.scatterplot(x=pcs[~disagree, 0], y=pcs[~disagree, 1], color="#b9c2cc", s=10, linewidth=0, ax=axes[2], label="Accord")
    sns.scatterplot(x=pcs[disagree, 0], y=pcs[disagree, 1], color="#d1495b", s=16, linewidth=0, ax=axes[2], label="Désaccord")
    axes[2].set_title("Où sont les désaccords dans l'espace latent")
    for ax in axes:
        ax.set_xlabel("Composante 1 de l'espace latent")
        ax.set_ylabel("Composante 2")
    save(fig, f"03_espace_latent_k{k}")


def plot_latent_meaning(Z, features, meta, name="04_signification_axes_latents"):
    cols = ["iauc", "peak_delta", "time_to_peak", "delta_120", "return_time", "baseline"]
    pcs = PCA(n_components=min(Z.shape[1], 4)).fit_transform(Z)
    mat = np.array([[stats.spearmanr(pcs[:, i], features[c].fillna(features[c].median()))[0] for c in cols] for i in range(pcs.shape[1])])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, xticklabels=[FEATURE_LABELS[c] for c in cols], yticklabels=[f"Axe {i + 1}" for i in range(pcs.shape[1])])
    ax.set_title("Corrélation (Spearman) entre axes latents (ACP) et descripteurs")
    save(fig, name)


def plot_reconstruction(X, recon, t, name="05_reconstruction"):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), 8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
    for ax, i in zip(axes.ravel(), idx):
        ax.plot(t, X[i], color="#2a6f97", lw=2, label="Originale")
        ax.plot(t, recon[i], color="#e9a03b", lw=2, ls="--", label="Reconstruite")
        ax.set_title(f"Repas {i}", fontsize=9)
    axes[0, 0].legend(fontsize=8)
    mse = float(np.mean((X - recon) ** 2))
    fig.suptitle(f"Reconstruction par l'auto-encodeur (EQM = {mse:.3f}, variance expliquée = {1 - mse / X.var():.1%})", y=1.02)
    save(fig, name)


def plot_grid(grid):
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for r, k in enumerate([2, 3]):
        g = grid[grid["n_components"] == k]
        for c, (col, title, cmap) in enumerate([("silhouette_dtw", "Silhouette (DTW)", "viridis"), ("seed_ari", "Stabilité aux graines (ARI)", "viridis"), ("val_mse", "EQM de validation (participants non vus)", "viridis_r")]):
            pv = g.groupby(["latent_dim", "channels"])[col].mean().unstack()
            sns.heatmap(pv, annot=True, fmt=".3f", cmap=cmap, ax=axes[r, c], cbar=False)
            axes[r, c].set_title(f"{title} — {k} composantes")
            axes[r, c].set_xlabel("Nombre de filtres")
            axes[r, c].set_ylabel("Dimension latente")
    save(fig, "06_recherche_grille")


def plot_bootstrap(boots, k, name_prefix="07_bootstrap"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for n, aris in boots.items():
        if aris is not None:
            sns.kdeplot(aris, ax=ax, label=f"{n} (médiane {np.median(aris):.2f})", color=METHOD_COLORS[n], fill=True, alpha=0.25, clip=(0, 1))
    ax.set_xlabel("ARI contre la partition de référence")
    ax.set_title(f"Stabilité par bootstrap des participants (k = {k})")
    ax.legend(fontsize=8)
    save(fig, f"{name_prefix}_k{k}")


def main(ks):
    meta, curves, rel, deltas, t, X, scale = load_data()
    X3 = X[:, :, None]
    participants = meta["participant"].to_numpy()
    features = extract_features(curves, rel)
    desc_table = participant_descriptor_table(meta, features)
    status_by_pid = meta.groupby("participant")["status"].first()
    D_dtw = dtw_matrix(X3)
    D_euc = cdist(X, X)
    grid = pd.read_csv(AE_RESULTS / "grid_search.csv")
    plot_grid(grid)

    all_rows, all_disagree, all_feat = [], {}, []
    for k in ks:
        ae = np.load(AE_RESULTS / f"final_k{k}.npz")
        boot_ae = np.load(AE_RESULTS / f"bootstrap_k{k}.npz")["aris"]
        labels_ae = ae["labels"]
        labels_dtw = reference_labels(k)
        with open(RESULTS_DIR / f"k{k}" / "resultats.json", encoding="utf-8") as f:
            p1 = json.load(f)
        model_e, labels_e = fit_kmeans(X3, k, n_init=10, metric="euclidean")
        model_e, labels_e = order_by_peak(model_e, labels_e)
        boot_e, _, _, _ = bootstrap_participants(X3, participants, labels_e, k, 100, seed=SEED + k, n_init=2, metric="euclidean")
        boots = {
            NAMES[0]: {"median": p1["bootstrap_ari_median"], "q025": p1["bootstrap_ari_ci95"][0], "q975": p1["bootstrap_ari_ci95"][1]},
            NAMES[1]: {"median": float(np.median(boot_e)), "q025": float(np.percentile(boot_e, 2.5)), "q975": float(np.percentile(boot_e, 97.5))},
            NAMES[2]: {"median": float(np.median(boot_ae)), "q025": float(np.percentile(boot_ae, 2.5)), "q975": float(np.percentile(boot_ae, 97.5))},
        }
        partitions = {NAMES[0]: labels_dtw, NAMES[1]: labels_e, NAMES[2]: labels_ae}
        rows = [partition_metrics(n, partitions[n], k, meta, X3, D_dtw, D_euc, status_by_pid, boots[n], desc_table) for n in NAMES]
        table = pd.DataFrame(rows)
        table.to_csv(AE_RESULTS / f"comparaison_k{k}.csv", index=False)
        all_rows.append(table)
        plot_metrics(table, k)
        plot_bootstrap({NAMES[1]: boot_e, NAMES[2]: boot_ae}, k)

        agreement = {
            "ari_dtw_vs_ae": float(adjusted_rand_score(labels_dtw, labels_ae)),
            "ari_dtw_vs_euclid": float(adjusted_rand_score(labels_dtw, labels_e)),
            "ari_euclid_vs_ae": float(adjusted_rand_score(labels_e, labels_ae)),
        }
        aligned, disagree, C, feat_table, summary, sil_dtw, certainty = disagreement_analysis(k, labels_dtw, labels_ae, ae["proba"], meta, features, D_dtw)
        summary.update(agreement)
        feat_table.to_csv(AE_RESULTS / f"ecarts_descripteurs_k{k}.csv", index=False)
        pd.DataFrame(C, index=[f"DTW_G{i}" for i in range(k)], columns=[f"AE_G{i}" for i in range(k)]).to_csv(AE_RESULTS / f"contingence_dtw_ae_k{k}.csv")
        all_disagree[k] = summary
        plot_disagreement(k, t, deltas, labels_dtw, aligned, disagree, C, feat_table, certainty, sil_dtw)
        plot_latent(k, ae["latent"], labels_dtw, aligned, disagree)
        meta.assign(dtw=labels_dtw, euclid=labels_e, ae=labels_ae, ae_aligned=aligned, desaccord=disagree, certitude_ae=certainty, silhouette_dtw=sil_dtw).to_csv(AE_RESULTS / f"repas_partitions_k{k}.csv", index=False)
        if k == ks[0]:
            plot_latent_meaning(ae["latent"], features, meta)
            plot_reconstruction(X, ae["recon"], t)
        print(table.drop(columns=["tailles"]).round(3).T.to_string(), flush=True)
        print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)

    pd.concat(all_rows).to_csv(AE_RESULTS / "comparaison_globale.csv", index=False)
    with open(AE_RESULTS / "ecarts_resume.json", "w", encoding="utf-8") as f:
        json.dump(all_disagree, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main([2, 3])
