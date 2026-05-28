# Partie 3 : Validation externe — Hall et al. 2018

Vérification des groupes appris sur CGMacros sur un jeu indépendant où tous les participants mangent les mêmes repas standardisés.

## Données

Hall et al., *Glucotypes reveal new patterns of glucose dysregulation*, PLoS Biology 2018.

30 participants, 3 repas standardisés pris chacun deux fois (cornflakes, sandwich, barre protéinée), glycémie −30 à +150 min.

## Méthode

- Reproductibilité intra-personne (ICC par repas)
- Clustering de personnes par 3 méthodes : descripteurs + k-means, DTW + hiérarchique, auto-encodeur + GMM
- Transfert des groupes CGMacros (k = 2) vers les repas Hall, corrélation avec SSPG et HbA1c

**Résultats** : ICC = 0,81 (céréales), ρ = 0,72 vs SSPG, les 3 méthodes concordent (ARI = 0,84)

## Lancer

Placer `s014.raw`, `s015.raw`, `s016.raw` dans `data/raw/hall2018/` (fichiers S5–S7 de l'article).

```bash
cd hall2018/src
python analyse.py --n-boot 200
```
