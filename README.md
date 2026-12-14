# Prévision de pluie à J+1 pour Fès (LSTM, PyTorch)

Prédire s'il pleuvra demain (≥ 1 mm) à Fès à partir des 7 derniers jours de mesures météo, et comparer un LSTM à des modèles de référence simples.

## Résumé

- **Données** : météo journalière de Fès, 2005-2025, 7 634 jours exploitables (du 7 janvier 2005 au 1er décembre 2025), via l'API Open-Meteo.
- **Variables** : température moyenne, humidité relative, pression de surface, vent maximal, nébulosité, précipitations.
- **Cible** : `pluie_demain` = 1 si les précipitations du lendemain atteignent 1 mm.
- **Entrée des modèles** : fenêtre glissante de 7 jours.
- **Découpage temporel** (jamais aléatoire) : entraînement 2005-2019 (5 472 jours), validation 2020-2021 (731), test 2022-2025 (1 431 jours dont 214 pluvieux).
- **Seuil de décision** choisi sur la validation (maximisation du CSI), jamais sur le test.

## Résultats (jeu de test)

| Modèle | POD | FAR | CSI | AUC |
|---|---|---|---|---|
| Persistance | 0,50 | 0,50 | 0,33 | 0,71 |
| Climatologie (par mois) | 0,64 | 0,77 | 0,20 | 0,67 |
| Régression logistique | 0,57 | 0,46 | 0,38 | 0,87 |
| MLP (10 graines) | 0,62 ± 0,04 | 0,52 ± 0,03 | 0,37 ± 0,00 | 0,866 ± 0,002 |
| **LSTM (10 graines)** | 0,64 ± 0,03 | 0,49 ± 0,03 | **0,40 ± 0,01** | **0,875 ± 0,002** |

POD : proportion de jours de pluie détectés. FAR : proportion de fausses alarmes parmi les alertes. CSI : score global qui pénalise à la fois les pluies ratées et les fausses alarmes.

![ROC](roc.png)
![CSI](csi.png)
![Pluie par mois](pluie_par_mois.png)

## Lecture des résultats

- Tous les modèles appris battent nettement la persistance (CSI 0,37-0,40 contre 0,33 ; AUC ~0,87 contre 0,71).
- Le LSTM obtient les meilleurs scores, avec un **gain modeste** sur la régression logistique (CSI 0,40 contre 0,38).
- Ce gain est à interpréter avec prudence : le test ne contient que 214 jours pluvieux, et les 10 graines ne mesurent que la variabilité de l'entraînement, pas celle de l'échantillon de test.

## Limites

- **Une seule station** (Fès) : les résultats ne sont pas généralisables à d'autres villes ou climats.
- **Un seul horizon** (J+1) : J+2 et J+3 n'ont pas été évalués.
- **Données de réanalyse / modèle** (Open-Meteo), pas des mesures brutes de station.
- **Période de test plus sèche** : 15,0 % de jours de pluie sur le test, contre 20,6 % à l'entraînement et 18,3 % à la validation (19,3 % sur l'ensemble). Le test ne contient que 214 jours pluvieux : les écarts de CSI entre modèles appris sont à interpréter avec prudence, et le décalage de distribution entre entraînement et test peut influencer le choix du seuil.
- Seuil de décision optimisé sur la validation (CSI), donc sensible à ce choix.
- La régression logistique n'a été évaluée qu'une fois (modèle déterministe) ; l'incertitude liée à l'échantillon de test n'est pas quantifiée (pas de bootstrap).

## Méthode

1. Téléchargement et nettoyage des données, création de la cible.
2. Baselines : persistance, climatologie mensuelle, régression logistique (classes pondérées).
3. PyTorch : MLP (entrée aplatie) puis LSTM (une couche, 32 unités, dropout 0,3), perte `BCEWithLogitsLoss` avec `pos_weight` pour compenser la rareté de la pluie, sélection du meilleur modèle selon l'AUC de validation.
4. Évaluation sur 10 graines aléatoires (moyenne ± écart-type).

La normalisation est calculée sur l'entraînement uniquement.

## Reproduire

```bash
pip install requests pandas numpy scikit-learn torch matplotlib
jupyter notebook prévision de pluie à J+1 pour Fès (LSTM, PyTorch).ipynb
```

Le notebook télécharge les données directement depuis Open-Meteo (aucune clé requise).

## Pistes d'amélioration

- Ablation par variable (LSTM sans la pression, sans l'humidité, etc.).
- Intervalles de confiance par bootstrap sur le test.
- Horizons J+2 et J+3, autres stations.
- Évaluation sur des observations de station plutôt que sur des données de réanalyse.
