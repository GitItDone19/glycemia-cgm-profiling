import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from scipy.signal import savgol_filter

from config import FIGURES_DIR, STATUS_LABELS

sns.set_theme(style="whitegrid", context="notebook")
OUT = {"dir": FIGURES_DIR}


def set_output_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    OUT["dir"] = path


def smooth(curve):
    return savgol_filter(curve, 9, 2, mode="nearest")


def cluster_colors(k):
    return sns.color_palette("viridis", k)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT["dir"] / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing_example(glucose_raw, glucose_interp, meals, name="01_pretraitement_exemple"):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(glucose_interp.index, glucose_interp.values, color="tab:blue", lw=1.2, label="Glycémie (interpolée)")
    gaps = glucose_raw.isna() & glucose_interp.notna()
    ax.scatter(glucose_interp.index[gaps], glucose_interp[gaps], s=4, color="tab:orange", label="Valeurs interpolées", zorder=3)
    for t, row in meals.iterrows():
        ax.axvline(t, color="tab:red", ls="--", lw=0.8)
        ax.text(t, ax.get_ylim()[1] * 0.97, row["Meal Type"], rotation=90, va="top", ha="right", fontsize=8, color="tab:red")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title("Exemple de série CGM et découpage par repas")
    ax.legend(loc="upper left")
    save(fig, name)


def plot_k_selection(sel, best_k, name="02_choix_k"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(sel["k"], sel["silhouette_dtw"], "o-", label="k-means DTW")
    axes[0].plot(sel["k"], sel["silhouette_euclid"], "s--", label="k-means euclidien")
    axes[0].set_title("Coefficient de silhouette (distance DTW)")
    axes[0].legend()
    axes[1].plot(sel["k"], sel["inertia"], "o-", color="tab:gray")
    axes[1].set_title("Inertie intra-groupe (DTW)")
    axes[2].errorbar(sel["k"], sel["ari_mean"], yerr=sel["ari_std"], fmt="o-", color="tab:green", capsize=3)
    axes[2].set_title("Stabilité bootstrap (ARI moyen)")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.axvline(best_k, color="tab:red", ls=":", lw=1.2)
        ax.set_xlabel("Nombre de groupes k")
    save(fig, name)


def plot_centroids(deltas, t, labels, scale, name="03_profils_types"):
    k = len(np.unique(labels))
    colors = cluster_colors(k)
    fig, axes = plt.subplots(1, k, figsize=(4 * k, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for c in range(k):
        ax = axes[c]
        members = deltas[labels == c]
        for m in members[: 200]:
            ax.plot(t, m, color=colors[c], alpha=0.08, lw=0.8)
        q25, q50, q75 = np.percentile(members, [25, 50, 75], axis=0)
        ax.fill_between(t, q25, q75, color=colors[c], alpha=0.3, label="IQR")
        ax.plot(t, q50, color="black", lw=1.5, ls="--", label="Médiane")
        ax.plot(t, members.mean(axis=0), color=colors[c], lw=3, label="Moyenne du groupe")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"Groupe {c}  (n={len(members)})")
        ax.set_xlabel("Minutes après le repas")
    axes[0].set_ylabel("Δ glucose vs. pré-repas (mg/dL)")
    axes[0].legend(loc="upper right", fontsize=8)
    save(fig, name)


def plot_features(features, labels, name="04_descripteurs_par_groupe"):
    df = features.assign(Groupe=labels)
    cols = [("iauc", "iAUC 0–180 min (mg/dL·min)"), ("peak_delta", "Pic Δ (mg/dL)"), ("time_to_peak", "Temps au pic (min)"),
            ("return_time", "Temps de retour (min)"), ("delta_120", "Δ à 120 min (mg/dL)"), ("baseline", "Glycémie pré-repas (mg/dL)")]
    k = len(np.unique(labels))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, title) in zip(axes.ravel(), cols):
        sns.boxplot(data=df, x="Groupe", y=col, hue="Groupe", palette=cluster_colors(k), legend=False, ax=ax, fliersize=1.5)
        ax.set_title(title)
        ax.set_ylabel("")
    save(fig, name)


def plot_bootstrap(aris, jaccards, ref_centers, aligned, t, scale, name="05_robustesse_bootstrap"):
    k = ref_centers.shape[0]
    colors = cluster_colors(k)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    sns.histplot(aris, bins=20, ax=axes[0], color="tab:green")
    axes[0].axvline(np.median(aris), color="black", ls="--")
    axes[0].set_title(f"ARI vs. partition de référence\nmédiane={np.median(aris):.2f}")
    axes[0].set_xlabel("Adjusted Rand Index")
    jdf = pd.DataFrame(jaccards, columns=[f"G{c}" for c in range(k)]).melt(var_name="Groupe", value_name="Jaccard")
    sns.boxplot(data=jdf, x="Groupe", y="Jaccard", hue="Groupe", palette=colors, legend=False, ax=axes[1])
    axes[1].axhline(0.75, color="tab:red", ls=":", label="Seuil 'stable' (Hennig)")
    axes[1].axhline(0.5, color="tab:orange", ls=":", label="Seuil 'dissous'")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].set_title("Stabilité par groupe (Jaccard)")
    for c in range(k):
        lo, hi = np.nanpercentile(aligned[:, c] * scale, [2.5, 97.5], axis=0)
        axes[2].fill_between(t, lo, hi, color=colors[c], alpha=0.3)
        axes[2].plot(t, ref_centers[c] * scale, color=colors[c], lw=2.5, label=f"G{c}")
    axes[2].set_title("Profils moyens : IC 95 % bootstrap")
    axes[2].set_xlabel("Minutes après le repas")
    axes[2].legend(fontsize=8)
    save(fig, name)


def plot_clinical(table, profiles, name="06_lien_statut_glycemique"):
    k = table.shape[1]
    colors = cluster_colors(k)
    prop = table.div(table.sum(axis=1), axis=0).reindex([s for s in STATUS_LABELS if s in table.index])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    left = np.zeros(len(prop))
    for c in prop.columns:
        axes[0].barh(prop.index.astype(str), prop[c], left=left, color=colors[c], label=f"G{c}")
        left += prop[c].to_numpy()
    axes[0].set_xlabel("Proportion des repas")
    axes[0].set_title("Composition en profils selon le statut (HbA1c)")
    axes[0].legend(ncol=k, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8)
    p = profiles.dropna(subset=["hba1c"])
    rho, pval = stats.spearmanr(p["hba1c"], p["severity_index"])
    sns.scatterplot(data=p, x="hba1c", y="severity_index", hue="status", hue_order=list(STATUS_LABELS), s=60, ax=axes[1])
    sns.regplot(data=p, x="hba1c", y="severity_index", scatter=False, color="gray", ax=axes[1])
    axes[1].set_title(f"Indice de sévérité vs HbA1c (ρ de Spearman={rho:.2f}, p={pval:.1e})")
    axes[1].set_xlabel("HbA1c (%)")
    axes[1].set_ylabel("Indice de sévérité (0–1)")
    save(fig, name)
    return rho, pval


def plot_embedding(emb, labels, status, name="07_projection_tsne"):
    k = len(np.unique(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=labels, palette=cluster_colors(k), s=12, ax=axes[0], linewidth=0)
    axes[0].set_title("t-SNE sur distance DTW — groupes")
    sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=status, hue_order=list(STATUS_LABELS), s=12, ax=axes[1], linewidth=0)
    axes[1].set_title("t-SNE sur distance DTW — statut glycémique")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, name)


def plot_participant_heatmap(profiles, k, name="08_profils_participants"):
    p = profiles.sort_values(["hba1c"]).dropna(subset=["hba1c"])
    mat = p[[f"frac_c{c}" for c in range(k)]].to_numpy()
    fig, ax = plt.subplots(figsize=(max(8, len(p) * 0.25), 3.5))
    sns.heatmap(mat.T, cmap="mako_r", ax=ax, cbar_kws={"label": "Proportion des repas"},
                xticklabels=[f"{pid}\n{a:.1f}" for pid, a in zip(p.index, p["hba1c"])], yticklabels=[f"G{c}" for c in range(k)])
    ax.set_xlabel("Participant (id / HbA1c %), trié par HbA1c")
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title("Répartition des profils post-prandiaux par participant")
    save(fig, name)
