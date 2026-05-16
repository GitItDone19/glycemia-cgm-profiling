import hall_data as hd
import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform
from scipy.stats import fisher_exact, kruskal, mannwhitneyu, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from clustering import dtw_matrix
from common import SEED, load_data
from model import encode, train_autoencoder

METHODS = {"desc": "Descripteurs + k-means", "dtw": "DTW + classification hiérarchique", "ae": "Auto-encodeur + GMM"}
COLORS = {"desc": "#2a6f97", "dtw": "#e76f51", "ae": "#6a994e"}
LATENT_DIM, CHANNELS, LR = 8, 32, 3e-3
N_AE_SEEDS = 5


def log(msg, t0):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def trapezoid_positive(d, t):
    return np.trapezoid(np.clip(d, 0, None), t, axis=-1)


def descriptors(curves, t):
    peak = curves.max(axis=-1)
    return {"iauc": trapezoid_positive(curves, t), "peak": peak, "time_to_peak": t[curves.argmax(axis=-1)], "delta_end": curves[..., -1]}


def icc_two(a, b):
    x = np.stack([a, b], axis=1)
    n = len(x)
    grand = x.mean()
    msb = 2 * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum() / n
    return float((msb - msw) / (msb + msw))


def build_dataset():
    meta, curves, dropped = hd.load_meal_curves()
    persons = hd.complete_persons(meta)
    keep = meta["userID"].isin(persons).to_numpy()
    meta, curves = meta[keep].reset_index(drop=True), curves[keep]
    deltas, t, base = hd.meal_deltas(curves)
    return meta, deltas, t, persons, len(dropped)


def person_tensor(meta, deltas, persons):
    out = np.zeros((len(persons), len(hd.MEAL_TYPES), deltas.shape[1]))
    for i, p in enumerate(persons):
        for j, m in enumerate(hd.MEAL_TYPES):
            idx = np.where((meta["userID"] == p) & (meta["meal_type"] == m))[0]
            out[i, j] = deltas[idx].mean(axis=0)
    return out


def reproducibility(meta, deltas, t):
    d = descriptors(deltas, t)
    rows = []
    for m in hd.MEAL_TYPES:
        pairs = []
        for p, g in meta[meta["meal_type"] == m].groupby("userID"):
            if set(g["replicate"]) == {1, 2}:
                i1 = g.index[g["replicate"] == 1][0]
                i2 = g.index[g["replicate"] == 2][0]
                pairs.append((i1, i2))
        a, b = np.array(pairs).T
        for name in ("iauc", "peak"):
            rho, p_rho = spearmanr(d[name][a], d[name][b])
            rows.append({"repas": m, "descripteur": name, "n_personnes": len(pairs), "icc": icc_two(d[name][a], d[name][b]), "spearman": float(rho), "spearman_p": float(p_rho)})
    return pd.DataFrame(rows)


def within_between_ratio(meta, X_scaled):
    ratios = []
    for m in hd.MEAL_TYPES:
        sub = meta[meta["meal_type"] == m]
        idx = sub.index.to_numpy()
        D = dtw_matrix(X_scaled[idx][:, :, None])
        users = sub["userID"].to_numpy()
        same = users[:, None] == users[None, :]
        np.fill_diagonal(same, False)
        diff = users[:, None] != users[None, :]
        ratios.append({"repas": m, "dtw_meme_personne": float(np.median(D[same])), "dtw_personnes_differentes": float(np.median(D[diff]))})
    out = pd.DataFrame(ratios)
    out["rapport"] = out["dtw_meme_personne"] / out["dtw_personnes_differentes"]
    return out


def order_labels(labels, severity, k):
    means = np.array([severity[labels == c].mean() if np.any(labels == c) else -np.inf for c in range(k)])
    remap = np.empty(k, dtype=int)
    remap[np.argsort(means)] = np.arange(k)
    return remap[labels]


def assign_by_distance(D, idx, labels_idx, k):
    out = np.zeros(D.shape[0], dtype=int)
    for p in range(D.shape[0]):
        out[p] = int(np.argmin([D[p, idx[labels_idx == c]].mean() if np.any(labels_idx == c) else np.inf for c in range(k)]))
    return out


def fit_predict_factory(method, k, Z_desc, D_dtw, Z_ae, seed, params):
    if method == "desc":
        def fp(idx):
            km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z_desc[idx])
            return km.predict(Z_desc)
    elif method == "dtw":
        def fp(idx):
            sub = D_dtw[np.ix_(idx, idx)]
            tree = linkage(squareform(sub, checks=False), method=params["linkage"])
            lab = fcluster(tree, k, criterion="maxclust") - 1
            return assign_by_distance(D_dtw, idx, lab, k)
    else:
        def fp(idx):
            gm = GaussianMixture(n_components=k, covariance_type=params["cov"], n_init=10, random_state=seed, reg_covar=1e-3).fit(Z_ae[idx])
            return gm.predict(Z_ae)
    return fp


MIN_GROUP = 4
DTW_LINKAGES = ("average", "complete", "weighted")
AE_COVARIANCES = ("spherical", "tied", "diag")
AE_PCA_DIMS = (2, 3, 4)


def select_params(method, k, Z_desc, D_dtw, lat, seed):
    n = D_dtw.shape[0]
    if method == "desc":
        return {}, None
    if method == "dtw":
        candidates = [({"linkage": l}, None) for l in DTW_LINKAGES]
    else:
        candidates = [({"cov": c, "n_pca": d}, PCA(d, random_state=SEED).fit_transform(lat)) for c in AE_COVARIANCES for d in AE_PCA_DIMS]
    best, best_score = None, -np.inf
    for params, Z in candidates:
        lab = fit_predict_factory(method, k, Z_desc, D_dtw, Z, seed, params)(np.arange(n))
        if len(np.unique(lab)) < k or np.bincount(lab, minlength=k).min() < MIN_GROUP:
            continue
        D = D_dtw if method == "dtw" else cdist(Z, Z)
        score = silhouette_score(D, lab, metric="precomputed")
        if score > best_score:
            best, best_score = (params, Z), score
    if best is None:
        best = candidates[0]
    return best


def bootstrap(fp, ref, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(ref)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(idx)) < max(k + 1, 5):
            continue
        aris.append(adjusted_rand_score(ref, fp(idx)))
    return np.array(aris)


def association(labels, clin):
    k = int(labels.max()) + 1
    groups = [clin.loc[labels == c] for c in range(k)]
    row = {}
    for var in ("SSPG", "A1C", "BMI"):
        vals = [g[var].dropna().to_numpy() for g in groups]
        if all(len(v) > 1 for v in vals):
            row[f"kruskal_p_{var}"] = float(kruskal(*vals)[1]) if k > 1 else np.nan
        else:
            row[f"kruskal_p_{var}"] = np.nan
        valid = clin[var].notna().to_numpy()
        rho, p = spearmanr(labels[valid], clin[var].to_numpy()[valid])
        row[f"spearman_{var}"], row[f"spearman_p_{var}"] = float(rho), float(p)
    dys = (clin["diagnosis"] != "non-diabetic").to_numpy().astype(int)
    row["nmi_diagnostic"] = float(normalized_mutual_info_score(dys, labels))
    row["part_dysglycemiques_par_groupe"] = [round(float(dys[labels == c].mean()), 2) if np.any(labels == c) else None for c in range(k)]
    if k == 2:
        table = [[int(((labels == c) & (dys == v)).sum()) for v in (0, 1)] for c in (0, 1)]
        row["fisher_p_diagnostic"] = float(fisher_exact(table)[1])
    else:
        row["fisher_p_diagnostic"] = np.nan
    return row


def train_transfer_models(n_seeds):
    _, _, _, deltas_cgm, _, _, _ = load_data()
    n_pts = len(hd.GRID_REL[hd.GRID_REL >= 0])
    Dc = deltas_cgm[:, :n_pts]
    scale = float(Dc.std())
    Xtr = (Dc / scale).astype(np.float32)
    models = [train_autoencoder(Xtr, CHANNELS, LATENT_DIM, LR, SEED + s) for s in range(n_seeds)]
    return models, scale, Dc


def transfer_assignment(Xh, Dc, scale, labels_cgm):
    centers = np.stack([(Dc[labels_cgm == c] / scale).mean(axis=0) for c in range(labels_cgm.max() + 1)])[:, :, None]
    D = dtw_matrix(Xh[:, :, None], centers)
    return D.argmin(axis=1)


def figure_curves(meta, deltas, t, clin):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    dys = meta["userID"].map(clin["diagnosis"]).ne("non-diabetic")
    for ax, m in zip(axes, hd.MEAL_TYPES):
        for flag, label, color in ((False, "Non diabétique", "#2a9d8f"), (True, "Prédiabète ou diabète", "#d1495b")):
            sel = (meta["meal_type"] == m).to_numpy() & (dys == flag).to_numpy()
            mean, sd = deltas[sel].mean(axis=0), deltas[sel].std(axis=0)
            ax.plot(t, mean, color=color, lw=2.5, label=f"{label} (n={sel.sum()})")
            ax.fill_between(t, mean - sd, mean + sd, color=color, alpha=0.15)
        ax.set_title(hd.MEAL_NAMES[m])
        ax.set_xlabel("Minutes après le repas")
    axes[0].set_ylabel("Δ glycémie (mg/dL)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "01_courbes_par_repas.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_repro(meta, deltas, t, repro):
    d = descriptors(deltas, t)["iauc"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, m in zip(axes, hd.MEAL_TYPES):
        xs, ys = [], []
        for p, g in meta[meta["meal_type"] == m].groupby("userID"):
            if set(g["replicate"]) == {1, 2}:
                xs.append(d[g.index[g["replicate"] == 1][0]])
                ys.append(d[g.index[g["replicate"] == 2][0]])
        ax.scatter(xs, ys, color="#2a6f97", s=40)
        lim = max(max(xs), max(ys)) * 1.05
        ax.plot([0, lim], [0, lim], "--", color="grey")
        icc = repro[(repro["repas"] == m) & (repro["descripteur"] == "iauc")]["icc"].iloc[0]
        ax.set_title(f"{hd.MEAL_NAMES[m]}\nICC = {icc:.2f}")
        ax.set_xlabel("iAUC, 1ʳᵉ prise (mg/dL·min)")
    axes[0].set_ylabel("iAUC, 2ᵉ prise (mg/dL·min)")
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "02_reproductibilite.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_methods(summary):
    d = summary[summary["k"] == 2].copy()
    d["methode"] = d["methode_cle"].map(METHODS)
    d["mlogp"] = -np.log10(d["mannwhitney_p_SSPG"].astype(float))
    panels = [("silhouette_dtw", "Silhouette (distance DTW)"), ("ari_boot_median", "Stabilité bootstrap (ARI médian)"), ("mlogp", "Séparation de la résistance à l'insuline (−log10 p, SSPG)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (col, title) in zip(axes, panels):
        ax.bar(d["methode"], d[col], color=[COLORS[c] for c in d["methode_cle"]])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=15, labelsize=8)
    axes[2].axhline(-np.log10(0.05), color="tab:red", ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "03_comparaison_methodes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_clinical(persons_table):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for c, key in enumerate(METHODS):
        for r, var in enumerate(("SSPG", "A1C")):
            ax = axes[r, c]
            col = f"groupe_{key}_k2"
            sns.boxplot(data=persons_table, x=col, y=var, ax=ax, color="#dbe7f0", fliersize=0)
            sns.stripplot(data=persons_table, x=col, y=var, hue="diagnostic", ax=ax, palette={"Non diabétique": "#2a9d8f", "Prédiabète": "#e9c46a", "Diabète": "#d1495b"}, size=7)
            ax.set_title(f"{METHODS[key]}\n{var}", fontsize=10)
            ax.set_xlabel("Groupe")
            if not (r == 0 and c == 0):
                ax.get_legend().remove()
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "04_groupes_vs_clinique.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_transfer(persons_table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = list(hd.DIAGNOSIS_LABELS.values())
    sns.boxplot(data=persons_table, x="diagnostic", y="part_repas_forts", order=order, ax=axes[0], color="#dbe7f0", fliersize=0)
    sns.stripplot(data=persons_table, x="diagnostic", y="part_repas_forts", order=order, ax=axes[0], color="#2a6f97", size=7)
    axes[0].set_ylabel("Part de repas « réponse forte »")
    axes[0].set_xlabel("")
    axes[1].scatter(persons_table["SSPG"], persons_table["part_repas_forts"], color="#2a6f97", s=45)
    axes[1].set_xlabel("SSPG (résistance à l'insuline)")
    axes[1].set_ylabel("Part de repas « réponse forte »")
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "05_transfert_cgmacros.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_latent(Z_ae, persons_table):
    P = PCA(2).fit_transform(Z_ae)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=persons_table["diagnostic"], palette={"Non diabétique": "#2a9d8f", "Prédiabète": "#e9c46a", "Diabète": "#d1495b"}, s=80, ax=axes[0])
    axes[0].set_title("Espace latent (appris sur CGMacros), par diagnostic")
    sc = axes[1].scatter(P[:, 0], P[:, 1], c=persons_table["SSPG"], cmap="viridis", s=80)
    plt.colorbar(sc, ax=axes[1], label="SSPG")
    axes[1].set_title("Espace latent, par résistance à l'insuline")
    for ax in axes:
        ax.set_xlabel("Composante 1")
        ax.set_ylabel("Composante 2")
    fig.tight_layout()
    fig.savefig(hd.HALL_FIGURES / "06_espace_latent.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(n_boot):
    t0 = time.time()
    meta, deltas, t, persons, n_dropped = build_dataset()
    clin_all = hd.clinical_table()
    clin = clin_all.loc[persons]
    log(f"{len(persons)} personnes, {len(meta)} courbes retenues ({n_dropped} écartées pour trous ou troncature)", t0)

    repro = reproducibility(meta, deltas, t)
    scale_h = float(deltas.std())
    wb = within_between_ratio(meta, (deltas / scale_h).astype(np.float64))
    repro.to_csv(hd.HALL_RESULTS / "reproductibilite.csv", index=False)
    wb.to_csv(hd.HALL_RESULTS / "reproductibilite_dtw.csv", index=False)
    log("reproductibilité:\n" + repro.round(3).to_string() + "\n" + wb.round(3).to_string(), t0)

    P = person_tensor(meta, deltas, persons)
    feats = descriptors(P, t)
    F = np.concatenate([feats[k] for k in ("iauc", "peak", "time_to_peak", "delta_end")], axis=1)
    Z_desc = StandardScaler().fit_transform(F)
    severity = feats["iauc"].mean(axis=1)

    Ps = (P / scale_h).astype(np.float64)
    D_dtw = sum(dtw_matrix(Ps[:, j, :, None]) for j in range(P.shape[1]))
    D_desc = cdist(Z_desc, Z_desc)

    models, scale_c, Dc = train_transfer_models(N_AE_SEEDS)
    Xh = (deltas / scale_c).astype(np.float32)
    latents = []
    for m in models:
        Zm = encode(m, Xh)
        per_person = np.stack([Zm[meta["userID"].to_numpy() == p].mean(axis=0) for p in persons])
        latents.append(StandardScaler().fit_transform(per_person))
    Z_ae = PCA(2, random_state=SEED).fit_transform(latents[0])
    log("auto-encodeur de transfert entraîné (5 graines)", t0)

    rows, store = [], {}
    for k in (2, 3):
        for key in METHODS:
            params, Z_use = select_params(key, k, Z_desc, D_dtw, latents[0], SEED)
            fp = fit_predict_factory(key, k, Z_desc, D_dtw, Z_use, SEED, params)
            raw_ref = fp(np.arange(len(persons)))
            ref = order_labels(raw_ref, severity, k)
            aris = bootstrap(fp, raw_ref, k, n_boot, SEED + k)
            ari_seeds = []
            if key == "ae":
                zs = [PCA(params["n_pca"], random_state=SEED).fit_transform(L) for L in latents]
                labs = [GaussianMixture(n_components=k, covariance_type=params["cov"], n_init=10, random_state=SEED, reg_covar=1e-3).fit(Z).predict(Z) for Z in zs]
                ari_seeds = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
            row = {
                "methode_cle": key,
                "methode": METHODS[key],
                "k": k,
                "parametres": json.dumps(params),
                "tailles": np.bincount(ref, minlength=k).tolist(),
                "silhouette_dtw": float(silhouette_score(D_dtw, ref, metric="precomputed")) if len(np.unique(ref)) > 1 else np.nan,
                "silhouette_descripteurs": float(silhouette_score(D_desc, ref, metric="precomputed")) if len(np.unique(ref)) > 1 else np.nan,
                "ari_boot_median": float(np.median(aris)),
                "ari_boot_q025": float(np.percentile(aris, 2.5)),
                "ari_boot_q975": float(np.percentile(aris, 97.5)),
                "ari_entre_graines_ae": float(np.mean(ari_seeds)) if ari_seeds else np.nan,
            }
            assoc = association(ref, clin)
            row.update(assoc)
            if k == 2:
                for var in ("SSPG", "A1C"):
                    a = clin[var][ref == 0].dropna()
                    b = clin[var][ref == 1].dropna()
                    row[f"mannwhitney_p_{var}"] = float(mannwhitneyu(a, b)[1]) if len(a) > 1 and len(b) > 1 else np.nan
            rows.append(row)
            store[(key, k)] = ref
            log(f"{key} k={k}: tailles={row['tailles']} sil_dtw={row['silhouette_dtw']:.3f} ARI boot={row['ari_boot_median']:.3f} p_SSPG(kruskal)={row['kruskal_p_SSPG']:.3g}", t0)

    summary = pd.DataFrame(rows)
    summary.to_csv(hd.HALL_RESULTS / "comparaison_personnes.csv", index=False)

    agree = {}
    for k in (2, 3):
        for a in METHODS:
            for b in METHODS:
                if a < b:
                    agree[f"ari_{a}_vs_{b}_k{k}"] = float(adjusted_rand_score(store[(a, k)], store[(b, k)]))

    ceiling = {}
    for var in ("SSPG", "A1C", "BMI"):
        valid = clin[var].notna().to_numpy()
        rho, p = spearmanr(severity[valid], clin[var].to_numpy()[valid])
        ceiling[var] = {"spearman": float(rho), "p": float(p)}

    cgm_labels = pd.read_csv(hd.ROOT / "results" / "k2" / "repas_avec_groupes.csv")["cluster"].to_numpy()
    assigned = transfer_assignment(Xh, Dc, scale_c, cgm_labels)
    strong = pd.Series(assigned, index=meta["userID"]).groupby(level=0).mean().reindex(persons)

    table = pd.DataFrame({"userID": persons, "diagnostic": clin["diagnosis"].map(hd.DIAGNOSIS_LABELS).to_numpy(), "A1C": clin["A1C"].to_numpy(), "SSPG": clin["SSPG"].to_numpy(), "BMI": clin["BMI"].to_numpy(), "severite_iauc": severity, "part_repas_forts": strong.to_numpy()})
    for key in METHODS:
        for k in (2, 3):
            table[f"groupe_{key}_k{k}"] = store[(key, k)]
    table.to_csv(hd.HALL_RESULTS / "personnes.csv", index=False)

    transfer = {}
    for var in ("SSPG", "A1C"):
        valid = table[var].notna().to_numpy()
        rho, p = spearmanr(table.loc[valid, "part_repas_forts"], table.loc[valid, var])
        transfer[f"spearman_{var}"] = {"rho": float(rho), "p": float(p)}
    dys = table["diagnostic"] != "Non diabétique"
    transfer["mannwhitney_p_dysglycemie"] = float(mannwhitneyu(table.loc[dys, "part_repas_forts"], table.loc[~dys, "part_repas_forts"])[1])
    transfer["part_repas_forts_par_diagnostic"] = table.groupby("diagnostic")["part_repas_forts"].mean().round(3).to_dict()
    transfer["part_globale_repas_forts"] = float(assigned.mean())

    extra = {"n_personnes": len(persons), "n_courbes": int(len(meta)), "n_courbes_ecartees": int(n_dropped), "diagnostics": clin["diagnosis"].value_counts().to_dict(), "accord_entre_methodes": agree, "plafond_severite_vs_clinique": ceiling, "transfert_cgmacros": transfer, "n_bootstrap": n_boot}
    with open(hd.HALL_RESULTS / "resume.json", "w", encoding="utf-8") as f:
        json.dump(extra, f, indent=2, ensure_ascii=False)

    figure_curves(meta, deltas, t, clin_all)
    figure_repro(meta, deltas, t, repro)
    figure_methods(summary)
    figure_clinical(table)
    figure_transfer(table)
    figure_latent(Z_ae, table)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(summary.drop(columns=["methode_cle", "part_dysglycemiques_par_groupe"]).round(3).to_string())
    print(json.dumps(extra, indent=2, ensure_ascii=False))
    log("termine", t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args()
    main(args.n_boot)
