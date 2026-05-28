# Projet 2 : Auto-encodeur convolutif + GMM

Représentation des 1 391 courbes post-prandiales dans un espace latent par auto-encodeur convolutif (PyTorch), puis clustering par modèle de mélange gaussien (GMM).

## Méthode

1. **Modèle** : 3 convolutions 1D → espace latent 8D → décodeur symétrique (perte MSE)
2. **Recherche sur grille** : dimension latente × canaux × taux d'apprentissage, GMM (k = 2 à 4)
3. **Validation** : validation croisée par participant (GroupKFold 5), stabilité bootstrap (100 tirages)
4. **Comparaison** avec k-means DTW et k-means euclidien (ARI, silhouette, lien HbA1c)

**Résultat k = 2** : Spearman ρ = 0,79 vs HbA1c, ARI bootstrap médian 0,73

## Lancer

Prérequis : avoir exécuté `python src/main.py` à la racine.

```bash
cd autoencodeur/src
python grid_search.py
python final_model.py --k 2 3 --n-boot 100
python compare.py
```
