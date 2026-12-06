# Résultats et historique des soumissions

Compétition Kaggle *churn-prediction-26-27* : prédire, pour chaque utilisateur, s'il résilie
(`Cancellation Confirmation`) dans les 10 jours après le 20/11/2018. Métrique : balanced accuracy (BA).
Validation interne temporelle : features calculées à des dates de coupure passées, utilisateurs groupés.
V1-V4 : journal de `experiments.ipynb` (section 7) ; nos étapes 1-4 sont les sections 8 à 13 du même notebook.

| Étape | Fichier soumis | Idée principale | Kaggle public |
|---|---|---|---|
| V1 (Quiterie) | | HistGradientBoosting, fenêtre 20 j, seuil 0,66 (F1) | 0,59083 |
| V2 (Quiterie) | | LogReg, fenêtre 30 j, validation temporelle, seuil 0,69 (F1) | 0,58046 |
| V3 (Quiterie, `notebook.ipynb`) | `submission.csv` | LogReg, fenêtre 20 j, seuil 0,49 (balanced accuracy) | 0,66085 |
| V4 (Quiterie) | | HistGradientBoosting + features de rythme | 0,64597 |
| 1 | `submission_xgboost.csv` | XGBoost + 7 coupures d'entraînement | 0,65162 |
| 2 | `submission_ensemble.csv` | validation sur 4 coupures + ensemble de modèles | 0,65204 |
| 3 | `submission_mech_4grp_lgbm.csv` | groupes de simulation + risque de churn « mécanique » | 0,68679 |

## Étape 1 — XGBoost et coupures d'entraînement supplémentaires (`experiments.ipynb`, sections 8-9)

- 7 coupures d'entraînement (du 21/10 au 10/11, tous les 3 jours) au lieu de 3 ; la validation reste sur le 10/11.
- XGBoost réglé à la main : BA de validation 0,693, contre 0,686 pour la régression logistique de départ.
- **Mais Kaggle public 0,65162 < 0,66085** : avec une seule coupure de validation (~660 churners), un écart de
  0,007 relève du bruit, et choisir la meilleure configuration sur cette validation sur-ajuste.
- `src/profile_features.py` : taux de visite de certaines pages par niveau free/paid + features de publicités.
  Testé sur les 3 coupures d'origine : 0,681 (LogReg) et 0,679 (XGBoost), donc **pas de gain**.

## Étape 2 — Validation multi-coupures et ensemble de modèles (sections 10-11)

- `src/validation_multi.py` : validation sur 4 coupures (30/10, 02/11, 05/11, 08/11) au lieu d'une seule,
  pour ne plus se laisser piéger par le bruit.
- `src/extra_features.py` : type d'appareil, zone géographique, régularité des sessions, diversité d'écoute,
  tendance d'activité. **Aucun gain** (tout reste à ±0,005).
- Moyenner les probabilités de plusieurs modèles (LogReg + HistGB + LightGBM) est plus stable d'une coupure à
  l'autre. Kaggle public 0,65204 : on plafonne autour de 0,65-0,66, il faut un signal d'un autre type.

## Étape 3 — Groupes de simulation et risque de churn « mécanique » (section 12)

- **Mécanisme** : la page `Cancel` n'est atteinte que depuis `Downgrade`, `Roll Advert`, `Settings` et
  `Thumbs Down`, avec une probabilité fixe qui dépend du niveau (free/paid). Le risque d'un utilisateur est donc
  ≈ nombre de visites de ces pages × probabilité de transition vers `Cancel`. Aucune dépendance au genre, à
  l'appareil, à l'ancienneté, à l'heure ou à la région.
- **4 simulations** mélangées dans les données, repérables par le compteur de `sessionId` (une bande « rapide »
  et 3 lignes « lentes » qui se séparent vers les jours 9-12). Le taux de churn à 10 jours va de ~1,5 % à ~8 %
  selon la simulation. *Idée tirée du rapport d'exploration partagé dans l'équipe*, vérifiée puis implémentée
  dans `src/mech_features.py`. C'est un artefact de la génération des données (il ne se transposerait pas à un
  vrai service).
- Features : groupe de simulation + risque = Σ visites × P(Cancel | page, niveau, simulation) sur 3, 7 et
  20 jours, probabilités estimées uniquement avant chaque coupure (pas de fuite).
- Modèle : LightGBM sans pondération des classes (probabilités calibrées), moyenne de 5 graines ; seuil =
  probabilité moyenne prédite sur le test.

| Validation interne | BA (3 coupures) | BA (coupures tous les 3 jours) |
|---|---|---|
| features de base | 0,678 | 0,682 |
| + risque mécanique sans les simulations | 0,671 | 0,686 |
| + 2 groupes de simulation | 0,692 | 0,700 |
| + 4 groupes de simulation | **0,698** | **0,706** |

Kaggle public : **0,68679** (+0,026 sur notre meilleur score précédent).
