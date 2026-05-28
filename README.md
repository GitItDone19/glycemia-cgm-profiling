# Classification de profils glycémiques post-prandiaux

Classification non supervisée des réponses glycémiques après repas à partir de données CGM continues.

## Données

**CGMacros** (PhysioNet, CC BY-NC-SA 4.0) — 45 participants, ~10 jours de glycémie en continu, composition de chaque repas, HbA1c.

## Méthode

- Découpage des courbes par repas (−30 à +180 min, pas de 5 min) → 1 391 courbes
- K-means avec distance DTW (bande de Sakoe-Chiba) et barycentres DBA
- Choix de k par silhouette + stabilité bootstrap des participants

**Résultat : k = 2** (silhouette 0,71, ARI bootstrap 0,78, p = 2×10⁻⁴)

## Projets

| Dossier | Description |
|---|---|
| `src/` | Pipeline DTW k-means (Projet 1) |
| `autoencodeur/` | Auto-encodeur convolutif + GMM (Projet 2) |
| `hall2018/` | Validation externe sur données Hall 2018 (Partie 3) |

## Installation

```bash
pip install -r requirements.txt
python src/download.py data/raw
python src/main.py
```

## Interface

```bash
streamlit run app.py
```

## Source

CGMacros v1.0.0 : https://physionet.org/content/cgmacros/1.0.0/
