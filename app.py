import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import PROCESSED_DIR, RESULTS_DIR
from features import postprandial_deltas

AE_RESULTS = ROOT / "autoencodeur" / "results"
STATUS_ORDER = ["Normoglycémique", "Prédiabète", "DT2"]
STATUS_COLORS = {"Normoglycémique": "#2a9d8f", "Prédiabète": "#e9c46a", "DT2": "#d1495b"}
GROUP_COLORS = ["#2a6f97", "#e76f51", "#6a994e", "#9b5de5"]
METHOD_COLUMNS = {"k-means DTW": "dtw", "k-means euclidien": "euclid", "Auto-encodeur + GMM": "ae"}

st.set_page_config(page_title="Profils de glycémie", page_icon="📈", layout="wide")


@st.cache_data
def load_signals():
    meta = pd.read_csv(PROCESSED_DIR / "meals.csv")
    curves = np.load(PROCESSED_DIR / "curves.npy")
    rel = np.load(PROCESSED_DIR / "rel_minutes.npy")
    deltas, t, base = postprandial_deltas(curves, rel)
    return meta, curves, rel, deltas, t, base


@st.cache_data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def mean_band_figure(deltas, t, labels, names, title):
    fig = go.Figure()
    for g in np.unique(labels):
        sub = deltas[labels == g]
        color = GROUP_COLORS[int(g) % len(GROUP_COLORS)]
        q25, q50, q75 = np.percentile(sub, [25, 50, 75], axis=0)
        fig.add_trace(go.Scatter(x=np.r_[t, t[::-1]], y=np.r_[q75, q25[::-1]], fill="toself", fillcolor=color, opacity=0.18, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=t, y=sub.mean(axis=0), mode="lines", line=dict(color=color, width=3), name=f"{names[int(g)]} (n={len(sub)})"))
    fig.update_layout(title=title, xaxis_title="Minutes après le repas", yaxis_title="Δ glycémie (mg/dL)", height=430, legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
    return fig


def group_names(k):
    return {2: ["Réponse modérée", "Réponse forte"], 3: ["Réponse plate", "Réponse modérée", "Réponse élevée"]}[k]


def status_share_figure(meals, label_col, names):
    tab = pd.crosstab(meals["status"], meals[label_col]).reindex(STATUS_ORDER)
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for g in share.columns:
        fig.add_trace(go.Bar(x=share.index, y=share[g], name=names[int(g)], marker_color=GROUP_COLORS[int(g) % len(GROUP_COLORS)]))
    fig.update_layout(barmode="stack", yaxis_title="% des repas", height=380, margin=dict(t=30), legend=dict(orientation="h", y=-0.2))
    return fig


def page_overview():
    meta, *_ = load_signals()
    st.title("Profils de glycémie post-prandiale")
    st.caption("Classification non supervisée de réponses glycémiques (CGMacros, PhysioNet) et représentations latentes par auto-encodeur.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Repas analysés", f"{len(meta):,}".replace(",", " "))
    c2.metric("Participants", meta["participant"].nunique())
    c3.metric("Repas par participant (médiane)", int(meta.groupby("participant").size().median()))
    c4.metric("Fenêtre", "−30 à +180 min")
    left, right = st.columns(2)
    parts = meta.drop_duplicates("participant")
    counts = parts["status"].value_counts().reindex(STATUS_ORDER)
    fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=STATUS_COLORS, labels={"x": "Statut (HbA1c)", "y": "Participants"})
    fig.update_layout(showlegend=False, height=340, title="Répartition des participants")
    left.plotly_chart(fig, width="stretch")
    fig = px.histogram(parts, x="hba1c", color="status", color_discrete_map=STATUS_COLORS, nbins=20, labels={"hba1c": "HbA1c (%)"})
    fig.update_layout(height=340, title="HbA1c des participants", legend_title="")
    right.plotly_chart(fig, width="stretch")
    st.subheader("Synthèse des méthodes")
    glob = load_csv(AE_RESULTS / "comparaison_globale.csv")
    view = glob[["methode", "k", "silhouette_dtw", "ari_boot_median", "spearman_hba1c", "precision_normal_vs_dysglycemie"]].copy()
    view.columns = ["Méthode", "k", "Silhouette (DTW)", "Stabilité bootstrap (ARI)", "Spearman vs HbA1c", "Précision normal/dysglycémie"]
    st.dataframe(view.round(3), width="stretch", hide_index=True)
    st.image(str(RESULTS_DIR / "figures" / "01_pretraitement_exemple.png"), caption="Exemple de prétraitement")


def page_project1():
    meta, curves, rel, deltas, t, base = load_signals()
    st.title("Projet 1 : groupes par k-means DTW")
    k = st.radio("Nombre de groupes", [2, 3], horizontal=True)
    names = group_names(k)
    res = load_json(RESULTS_DIR / f"k{k}" / "resultats.json")
    meals = load_csv(RESULTS_DIR / f"k{k}" / "repas_avec_groupes.csv")
    labels = meals["cluster"].to_numpy()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Silhouette DTW", f"{res['silhouette_dtw_kmeans']:.2f}")
    c2.metric("ARI bootstrap (médiane)", f"{res['bootstrap_ari_median']:.2f}")
    c3.metric("Spearman sévérité/HbA1c", f"{res['severity_vs_hba1c_spearman'][0] if isinstance(res['severity_vs_hba1c_spearman'], list) else res['severity_vs_hba1c_spearman']:.2f}")
    c4.metric("Tailles", " / ".join(str(x) for x in res["cluster_sizes"]))
    left, right = st.columns(2)
    left.plotly_chart(mean_band_figure(deltas, t, labels, names, "Profil moyen et intervalle interquartile"), width="stretch")
    right.plotly_chart(status_share_figure(meals, "cluster", names), width="stretch")
    st.subheader("Descripteurs par groupe")
    desc = load_csv(RESULTS_DIR / f"k{k}" / "descripteurs_par_groupe.csv")
    st.dataframe(desc.round(1), width="stretch", hide_index=True)
    st.subheader("Participants")
    part = load_csv(RESULTS_DIR / f"k{k}" / "profils_participants.csv")
    fig = px.scatter(part, x="hba1c", y="severity_index", color="status", color_discrete_map=STATUS_COLORS, size="n_meals", hover_data=["participant"], labels={"hba1c": "HbA1c (%)", "severity_index": "Indice de sévérité"}, category_orders={"status": STATUS_ORDER})
    fig.update_layout(height=420, legend_title="")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Choix de k")
    sel = load_csv(RESULTS_DIR / "selection_k.csv")
    c1, c2 = st.columns(2)
    fig = px.line(sel, x="k", y=["silhouette_dtw", "ari_mean", "score"], markers=True, labels={"value": "Valeur", "variable": "Critère"})
    fig.update_layout(height=360)
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(sel.round(3), width="stretch", hide_index=True)
    with st.expander("Tests statistiques"):
        st.json({a: res[a] for a in ["status_chi2", "status_cramers_v_participant_permutation_p", "severity_vs_hba1c_spearman", "within_participant_dominant_share", "within_participant_dominant_share_null", "kruskal_p_features"] if a in res})


def page_autoencoder():
    meta, curves, rel, deltas, t, base = load_signals()
    st.title("Projet 2 : auto-encodeur convolutif et GMM")
    k = st.radio("Nombre de composantes", [2, 3], horizontal=True)
    chosen = load_json(AE_RESULTS / "chosen_configs.json")[str(k)]
    cfg = chosen["config"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dimension latente", cfg["latent_dim"])
    c2.metric("Canaux", cfg["channels"])
    c3.metric("MSE validation", f"{cfg['val_mse']:.4f}")
    c4.metric("ARI bootstrap (médiane)", f"{chosen['bootstrap_ari_median']:.2f}")
    final = load_npz(AE_RESULTS / f"final_k{k}.npz")
    parts = load_csv(AE_RESULTS / f"repas_partitions_k{k}.csv")
    labels = final["labels"]
    tab_grid, tab_latent, tab_recon, tab_boot = st.tabs(["Recherche sur grille", "Espace latent", "Reconstruction", "Stabilité"])
    with tab_grid:
        grid = load_csv(AE_RESULTS / "grid_search.csv")
        g = grid[grid["n_components"] == k].copy()
        g["latent_dim"] = g["latent_dim"].astype(str)
        fig = px.scatter(g, x="val_mse", y="silhouette_dtw", color="latent_dim", symbol="covariance_type", size="channels", hover_data=["channels", "lr", "seed_ari", "bic"], labels={"val_mse": "MSE de validation (par participant)", "silhouette_dtw": "Silhouette DTW"})
        fig.update_layout(height=470, legend_title="Dim. latente")
        st.plotly_chart(fig, width="stretch")
        top = load_csv(AE_RESULTS / f"top_configs_k{k}.csv")
        st.caption("Dix meilleures configurations retenues par le score (silhouette DTW et accord entre graines)")
        st.dataframe(top.round(4), width="stretch", hide_index=True)
        st.caption(f"Grille complète : {len(grid)} lignes")
        st.dataframe(grid.sort_values("val_mse").round(4), width="stretch", hide_index=True, height=300)
    with tab_latent:
        Z = final["latent"]
        Zc = Z - Z.mean(axis=0)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        P = Zc @ vt[:2].T
        names = [f"Groupe {i}" for i in range(k)]
        df = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1], "Groupe AE": [names[i] for i in labels], "Statut": parts["status"], "iAUC": load_csv(RESULTS_DIR / "k2" / "repas_avec_groupes.csv")["iauc"]})
        c1, c2 = st.columns(2)
        fig = px.scatter(df, x="PC1", y="PC2", color="Groupe AE", opacity=0.7)
        fig.update_layout(height=430, title="Coloré par groupe de l'auto-encodeur")
        c1.plotly_chart(fig, width="stretch")
        fig = px.scatter(df, x="PC1", y="PC2", color="iAUC", color_continuous_scale="Viridis", opacity=0.7)
        fig.update_layout(height=430, title="Coloré par iAUC")
        c2.plotly_chart(fig, width="stretch")
        st.plotly_chart(mean_band_figure(deltas, t, labels, names, "Profil moyen par groupe de l'auto-encodeur"), width="stretch")
    with tab_recon:
        scale = float(np.std(deltas))
        recon = final["recon"] * scale
        history = final["history"]
        fig = px.line(y=history, labels={"x": "Époque", "y": "MSE d'entraînement"}, log_y=True)
        fig.update_layout(height=320, title="Courbe d'apprentissage")
        st.plotly_chart(fig, width="stretch")
        idx = st.slider("Repas", 0, len(deltas) - 1, 0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=deltas[idx], name="Observé", line=dict(width=3, color="#2a6f97")))
        fig.add_trace(go.Scatter(x=t, y=recon[idx], name="Reconstruit", line=dict(width=3, dash="dash", color="#e76f51")))
        fig.update_layout(height=380, xaxis_title="Minutes après le repas", yaxis_title="Δ glycémie (mg/dL)", title=f"Repas {idx} (participant {parts.loc[idx, 'participant']}, {parts.loc[idx, 'meal_type']})")
        st.plotly_chart(fig, width="stretch")
        err = np.sqrt(((recon - deltas) ** 2).mean(axis=1))
        st.caption(f"Erreur quadratique moyenne de reconstruction : médiane {np.median(err):.1f} mg/dL")
    with tab_boot:
        boot = load_npz(AE_RESULTS / f"bootstrap_k{k}.npz")
        fig = px.histogram(x=boot["aris"], nbins=25, labels={"x": "ARI contre la partition de référence"})
        fig.add_vline(x=float(np.median(boot["aris"])), line_dash="dash", annotation_text="médiane")
        fig.update_layout(height=360, title="ARI sur 100 rééchantillonnages de participants (ré-entraînement complet)")
        st.plotly_chart(fig, width="stretch")
        jac = pd.DataFrame(boot["jaccards"], columns=[f"Groupe {i}" for i in range(k)]).melt(var_name="Groupe", value_name="Jaccard")
        fig = px.box(jac, x="Groupe", y="Jaccard", points="all")
        fig.update_layout(height=340)
        st.plotly_chart(fig, width="stretch")
        st.json(chosen)


def page_comparison():
    meta, curves, rel, deltas, t, base = load_signals()
    st.title("Comparaison des trois approches")
    k = st.radio("k", [2, 3], horizontal=True)
    comp = load_csv(AE_RESULTS / f"comparaison_k{k}.csv")
    metrics = {
        "silhouette_dtw": "Silhouette (DTW)",
        "silhouette_euclid": "Silhouette (euclidienne)",
        "ari_boot_median": "Stabilité bootstrap (ARI)",
        "spearman_hba1c": "Spearman vs HbA1c",
        "precision_normal_vs_dysglycemie": "Précision normal/dysglycémie",
        "precision_3_classes": "Précision 3 classes",
    }
    choice = st.multiselect("Métriques", list(metrics), default=list(metrics)[:4], format_func=lambda m: metrics[m])
    if choice:
        long = comp.melt(id_vars="methode", value_vars=choice, var_name="metrique", value_name="valeur")
        long["metrique"] = long["metrique"].map(metrics)
        fig = px.bar(long, x="metrique", y="valeur", color="methode", barmode="group", color_discrete_sequence=GROUP_COLORS, labels={"valeur": "Valeur", "metrique": "", "methode": ""})
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    st.dataframe(comp.drop(columns=["tailles"]).round(3), width="stretch", hide_index=True)
    st.subheader("Analyse des écarts DTW contre auto-encodeur")
    summary = load_json(AE_RESULTS / "ecarts_resume.json")[str(k)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accord", f"{summary['accord_pct']:.0f} %")
    c2.metric("ARI DTW / AE", f"{summary['ari']:.2f}")
    c3.metric("NMI", f"{summary['nmi']:.2f}")
    c4.metric("Repas en désaccord", summary["n_desaccords"])
    parts = load_csv(AE_RESULTS / f"repas_partitions_k{k}.csv")
    left, right = st.columns(2)
    cont = load_csv(AE_RESULTS / f"contingence_dtw_ae_k{k}.csv").set_index(load_csv(AE_RESULTS / f"contingence_dtw_ae_k{k}.csv").columns[0])
    fig = px.imshow(cont, text_auto=True, color_continuous_scale="Blues", aspect="auto", labels={"x": "Auto-encodeur", "y": "k-means DTW", "color": "Repas"})
    fig.update_layout(height=360, title="Table de contingence")
    left.plotly_chart(fig, width="stretch")
    rate = parts.groupby("status")["desaccord"].mean().reindex(STATUS_ORDER) * 100
    fig = px.bar(x=rate.index, y=rate.values, color=rate.index, color_discrete_map=STATUS_COLORS, labels={"x": "Statut", "y": "% de désaccords"})
    fig.update_layout(height=360, showlegend=False, title="Désaccords selon le statut glycémique")
    right.plotly_chart(fig, width="stretch")
    left, right = st.columns(2)
    fig = px.box(parts, x="desaccord", y="silhouette_dtw", points=False, labels={"desaccord": "Désaccord", "silhouette_dtw": "Silhouette DTW du repas"})
    fig.update_layout(height=360, title="Les désaccords se situent à la frontière des groupes")
    left.plotly_chart(fig, width="stretch")
    rate = parts.groupby("meal_type")["desaccord"].mean() * 100
    fig = px.bar(x=rate.index, y=rate.values, labels={"x": "Type de repas", "y": "% de désaccords"})
    fig.update_layout(height=360, title="Désaccords selon le type de repas")
    right.plotly_chart(fig, width="stretch")
    st.subheader("Écarts sur les descripteurs")
    st.dataframe(load_csv(AE_RESULTS / f"ecarts_descripteurs_k{k}.csv").round(4), width="stretch", hide_index=True)
    names = [f"Groupe {i}" for i in range(k)]
    cols = st.columns(3)
    for col, (label, key) in zip(cols, METHOD_COLUMNS.items()):
        col.plotly_chart(mean_band_figure(deltas, t, parts[key].to_numpy(), names, label), width="stretch")


def page_explorer():
    meta, curves, rel, deltas, t, base = load_signals()
    st.title("Explorateur de repas")
    k = st.radio("k", [2, 3], horizontal=True)
    parts = load_csv(AE_RESULTS / f"repas_partitions_k{k}.csv")
    final = load_npz(AE_RESULTS / f"final_k{k}.npz")
    only_diff = st.checkbox("Seulement les repas en désaccord DTW / auto-encodeur")
    pool = parts[parts["desaccord"]] if only_diff else parts
    pid = st.selectbox("Participant", sorted(pool["participant"].unique()))
    sub = pool[pool["participant"] == pid]
    labels = [f"{r.meal_time[:16]} · {r.meal_type} · {int(r.carbs)} g glucides" for r in sub.itertuples()]
    pick = st.selectbox("Repas", range(len(sub)), format_func=lambda i: labels[i])
    row = sub.iloc[pick]
    i = int(sub.index[pick])
    c1, c2, c3 = st.columns(3)
    c1.metric("Statut", row["status"], f"HbA1c {row['hba1c']}")
    c2.metric("Groupe DTW / euclidien / AE", f"{int(row['dtw'])} / {int(row['euclid'])} / {int(row['ae'])}")
    c3.metric("Certitude du GMM", f"{row['certitude_ae']:.2f}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rel, y=curves[i], mode="lines+markers", line=dict(color="#2a6f97", width=3), name="Glycémie"))
    fig.add_vline(x=0, line_dash="dot", annotation_text="repas")
    fig.add_hline(y=float(base[i]), line_dash="dash", line_color="#888", annotation_text="ligne de base")
    fig.update_layout(height=420, xaxis_title="Minutes par rapport au repas", yaxis_title="Glycémie (mg/dL)")
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.dataframe(pd.DataFrame({"Composition": ["Glucides (g)", "Protéines (g)", "Lipides (g)", "Fibres (g)", "Calories"], "Valeur": [row["carbs"], row["protein"], row["fat"], row["fiber"], row["calories"]]}), hide_index=True, width="stretch")
    proba = final["proba"][i]
    fig = px.bar(x=[f"Groupe {j}" for j in range(k)], y=proba, labels={"x": "", "y": "Probabilité GMM"})
    fig.update_layout(height=260, title="Appartenance selon le GMM")
    c2.plotly_chart(fig, width="stretch")


def page_improvements():
    st.title("Améliorations du projet 1")
    comp = load_csv(RESULTS_DIR / "amelioration" / "dtw_vs_euclidien.csv")
    pred = load_csv(RESULTS_DIR / "amelioration" / "prediction_statut.csv")
    st.subheader("DTW contre euclidien, avec et sans collations")
    c1, c2 = st.columns(2)
    fig = px.bar(comp, x="k", y="ari_boot_median", color="methode", barmode="group", facet_col="scenario", error_y=comp["ari_boot_q975"] - comp["ari_boot_median"], error_y_minus=comp["ari_boot_median"] - comp["ari_boot_q025"], labels={"ari_boot_median": "ARI bootstrap"})
    fig.update_layout(height=400, title="Stabilité")
    c1.plotly_chart(fig, width="stretch")
    fig = px.bar(comp, x="k", y="silhouette_dtw", color="methode", barmode="group", facet_col="scenario")
    fig.update_layout(height=400, title="Silhouette (DTW)")
    c2.plotly_chart(fig, width="stretch")
    st.dataframe(comp.drop(columns=["tailles"]).round(3), width="stretch", hide_index=True)
    st.subheader("Précision de prédiction du statut")
    task = st.radio("Tâche", sorted(pred["tache"].unique()), horizontal=True)
    p = pred[pred["tache"] == task].sort_values("accuracy")
    fig = go.Figure(go.Bar(x=p["accuracy"], y=p["entree"], orientation="h", error_x=dict(type="data", array=p["accuracy_sd"]), marker_color="#2a6f97", name="Précision"))
    fig.add_vline(x=float(p["chance_majoritaire"].iloc[0]), line_dash="dash", annotation_text="classe majoritaire")
    fig.update_layout(height=700, xaxis_title="Précision (validation croisée par participant)")
    st.plotly_chart(fig, width="stretch")


def page_hall():
    st.title("Partie 3 : repas tests standardisés (Hall 2018)")
    st.caption("30 personnes, 3 petits-déjeuners standardisés pris deux fois, glycémie de −30 à +120 min. Les groupes sont des groupes de personnes.")
    hall = ROOT / "hall2018" / "results"
    summary = load_json(hall / "resume.json")
    comp = load_csv(hall / "comparaison_personnes.csv")
    persons = load_csv(hall / "personnes.csv")
    repro = load_csv(hall / "reproductibilite.csv")
    wb = load_csv(hall / "reproductibilite_dtw.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Personnes", summary["n_personnes"])
    c2.metric("Courbes de repas", summary["n_courbes"])
    d = summary["diagnostics"]
    c3.metric("Non diabétiques", d.get("non-diabetic", 0))
    c4.metric("Prédiabète / diabète", f"{d.get('pre-diabetic', 0)} / {d.get('diabetic', 0)}")
    tab_rep, tab_grp, tab_tr, tab_curves = st.tabs(["Reproductibilité", "Groupes de personnes", "Transfert depuis CGMacros", "Courbes"])
    with tab_rep:
        st.write("Une même personne réagit-elle pareil quand elle mange deux fois le même repas ?")
        view = repro.copy()
        view["repas"] = view["repas"].map(lambda m: {"CF": "Céréales et lait", "PB": "Sandwich", "Bar": "Barre"}[m])
        st.dataframe(view.round(3), width="stretch", hide_index=True)
        st.dataframe(wb.round(3), width="stretch", hide_index=True)
        st.caption("Rapport inférieur à 1 : deux prises du même repas par la même personne sont plus proches (DTW) que deux personnes différentes.")
        st.image(str(hall / "figures" / "02_reproductibilite.png"))
    with tab_grp:
        k = st.radio("k", [2, 3], horizontal=True, key="hall_k")
        view = comp[comp["k"] == k].drop(columns=["methode_cle"])
        st.dataframe(view.round(3), width="stretch", hide_index=True)
        if k == 2:
            st.image(str(hall / "figures" / "03_comparaison_methodes.png"))
            st.image(str(hall / "figures" / "04_groupes_vs_clinique.png"))
        else:
            st.warning("À k = 3, les groupes sont de très petite taille (1 à 2 personnes) pour la plupart des méthodes : 30 personnes ne suffisent pas pour trois groupes.")
        st.image(str(hall / "figures" / "06_espace_latent.png"))
        st.json(summary["accord_entre_methodes"])
    with tab_tr:
        tr = summary["transfert_cgmacros"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Spearman part de repas forts vs SSPG", f"{tr['spearman_SSPG']['rho']:.2f}", f"p = {tr['spearman_SSPG']['p']:.4f}")
        c2.metric("Spearman vs HbA1c", f"{tr['spearman_A1C']['rho']:.2f}", f"p = {tr['spearman_A1C']['p']:.2f}")
        c3.metric("Test non diabétique vs dysglycémique", f"p = {tr['mannwhitney_p_dysglycemie']:.3f}")
        st.write("Part moyenne de repas classés « réponse forte » par les groupes appris sur CGMacros :", tr["part_repas_forts_par_diagnostic"])
        st.image(str(hall / "figures" / "05_transfert_cgmacros.png"))
    with tab_curves:
        st.image(str(hall / "figures" / "01_courbes_par_repas.png"))
        st.dataframe(persons.round(3), width="stretch", hide_index=True)


PAGES = {
    "Vue d'ensemble": page_overview,
    "Projet 1 · k-means DTW": page_project1,
    "Projet 2 · Auto-encodeur": page_autoencoder,
    "Comparaison et écarts": page_comparison,
    "Explorateur de repas": page_explorer,
    "Améliorations": page_improvements,
    "Partie 3 · Hall 2018": page_hall,
}

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("CGMacros · PhysioNet 1.0.0")

PAGES[page]()
