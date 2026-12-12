# Résultats et historique des soumissions

## Modèle présenté dans le rapport (sans groupes de simulation)

Le modèle final du rapport n'utilise pas les groupes de simulation déduits de `sessionId` :
ces identifiants sont arbitraires et n'existeraient pas pour un vrai service.

- Modèle : moyenne de `lgbm_ref` (avec les 2 features de stacking), `lgbm_lent` et d'une régression
  logistique (avec stacking), entraînés sur la population complète, lignes actives dans les 7 jours
  après la coupure. 88 features + 2 prédictions empilées.
- Validation (6 coupures × 2 découpages = 12 comparaisons, lignes actives à 7 jours, seuil = probabilité
  moyenne) : **BA 0,652, AUC 0,706**.
- Seuil sur le test : 0,0587 ; 37,8 % des utilisateurs signalés (1 097 sur 2 904).
- Avec les groupes de simulation, la même validation donne 0,675 (meilleur sur les 12 comparaisons) ;
  la soumission Kaggle finale (0,670 privé) les utilisait.
- Testé sans gain sans les groupes : apprendre le risque de chaque utilisateur au lieu du label 0/1
  (BA 0,646 seul, 0,651 en moyenne avec le modèle final).

Reproduire (depuis la racine, avec `data/train.parquet` et `data/test.parquet`) :

    python nogroups/build.py nogroups      # ou groups
    python nogroups/validate.py nogroups 0 # puis 1 pour le 2e découpage
    python nogroups/final_model.py         # seuil et prédictions du test

Les sections suivantes retracent l'historique des expériences, dont celles avec les groupes.

Compétition Kaggle *churn-prediction-26-27* : prédire, pour chaque utilisateur, s'il résilie
(`Cancellation Confirmation`) dans les 10 jours après le 20/11/2018. Métrique : balanced accuracy (BA).
Validation interne temporelle : features calculées à des dates de coupure passées, utilisateurs groupés.
V1-V4 : journal de `experiments.ipynb` (section 7) ; nos étapes 1-10 sont les sections 8 à 19 du même notebook.

| Étape | Fichier soumis | Idée principale | Kaggle public |
|---|---|---|---|
| V1 (Quiterie) | | HistGradientBoosting, fenêtre 20 j, seuil 0,66 (F1) | 0,59083 |
| V2 (Quiterie) | | LogReg, fenêtre 30 j, validation temporelle, seuil 0,69 (F1) | 0,58046 |
| V3 (Quiterie, `notebook.ipynb`) | `submission.csv` | LogReg, fenêtre 20 j, seuil 0,49 (balanced accuracy) | 0,66085 |
| V4 (Quiterie) | | HistGradientBoosting + features de rythme | 0,64597 |
| 1 | `submission_xgboost.csv` | XGBoost + 7 coupures d'entraînement | 0,65162 |
| 2 | `submission_ensemble.csv` | validation sur 4 coupures + ensemble de modèles | 0,65204 |
| 3 | `submission_mech_4grp_lgbm.csv` | groupes de simulation + risque de churn « mécanique » | 0,68679 |
| 4 | `submission_m4s_melange.csv` | historique complet + risque lissé + mélange de modèles | 0,69751 |
| 5 | `submission_intensite_melange.csv` | features d'intensité (activité future estimée) | 0,70606 |
| 6 | `submission_intensite_stacking.csv` | stacking « activité future » | 0,70697 |
| 7 | `submission_v7_probas_train.csv` | correction : probabilités du test estimées sur le train seul | 0,70787 |
| 8 | `submission_v8_interactions.csv` | + régression logistique avec interactions simulation × risque | 0,70290 |
| 9 | `submission_v9_population_complete.csv` | population complète : utilisateurs du test aux coupures passées | **0,71337** |
| 10 | `submission_v11_actifs7_cibles_douces.csv` | test = survivants actifs dans les 7 jours : modèles « actifs » + cibles débruitées | 0,70985 |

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

## Étape 4 — Historique complet, risque lissé et mélange de modèles (section 13)

- Risque mécanique calculé aussi sur **tout l'historique** : AUC 0,753 seul, contre 0,734 sur 20 jours.
- Risque **lissé** : nombre d'événements par niveau × taux de risque moyen par événement de la simulation,
  moins bruité que le comptage des 4 pages sur les fenêtres courtes.
- Mélange (moyenne des probabilités) de 2 LightGBM et d'une régression logistique.

| Validation interne (coupures tous les 3 jours) | BA | AUC |
|---|---|---|
| LightGBM, features de l'étape 3 | 0,706 | 0,769 |
| LightGBM, nouvelles features | 0,707 | 0,773 |
| Régression logistique, nouvelles features | 0,705 | 0,771 |
| **Mélange LightGBM ×2 + régression logistique** | **0,711** | **0,777** |

Kaggle public : **0,69751**.

**Pistes testées sans gain** : réglages d'hyperparamètres de LightGBM, entraînement limité aux coupures récentes
ou pondéré par récence, coupures quotidiennes, features comportementales supplémentaires.

**Plafond** : un « oracle » qui connaîtrait le nombre exact de visites futures de chaque utilisateur n'atteint
qu'environ 0,70-0,72 de BA (le reste est le hasard du simulateur). Le leaderboard public ne porte que sur une
partie du test (~50 churners) : un écart de ±0,03 entre deux soumissions peut être du hasard, d'où le choix de
juger les pistes sur la validation interne.
*Corrigé à l'étape 5 : cet oracle est biaisé, ce n'est pas un plafond (voir l'étape 5).*

## Étape 5 — Features d'intensité (`experiments.ipynb`, section 14)

- `src/intensity_features.py` (33 features) : risque et activité **pondérés par la récence** (demi-vies de 1 à
  45 jours), **rythme des sessions** (écart moyen entre sessions, temps depuis la dernière activité, « retard »),
  **dynamique du niveau** free/paid.
- Validation sur 6 coupures (30/10, 31/10, 02/11, 05/11, 08/11, 10/11), même mélange qu'à l'étape 4 :

| | BA | AUC |
|---|---|---|
| Mélange, features de l'étape 4 | 0,7113 | 0,7770 |
| **Mélange + features d'intensité** | **0,7129** | **0,7798** |

Kaggle public : **0,70606** (73 prédictions changées par rapport à l'étape 4).

**Correction de l'étape 4** : l'« oracle » qui connaît les visites futures n'est pas un plafond. Il est biaisé, car
un utilisateur qui résilie cesse de visiter des pages : sur les mêmes coupures, il fait 0,675 de BA, moins que nos
modèles. Le vrai plafond est inconnu.

## Étape 6 — Stacking « activité future » (section 15)

- `src/stacking.py` : deux régresseurs LightGBM prédisent l'intensité des 10 jours qui suivent la coupure (risque
  futur et nombre d'événements futurs, par jour d'exposition). Leurs prédictions, hors échantillon pour le train
  (GroupKFold par utilisateur), deviennent 2 features de `lgbm_ref` et de la régression logistique ; `lgbm_lent`
  reste sans stacking.

| Validation (6 coupures) | BA | AUC |
|---|---|---|
| Mélange de l'étape 5 | 0,7129 | 0,7798 |
| **Mélange avec stacking** | **0,7141** | **0,7820** |

Kaggle public : **0,70697**.

## Étape 7 — Correction : probabilités du test estimées sur le train seul (section 16)

- **Bug** : pour les features du test, les probabilités P(Cancel | page, niveau, simulation) étaient estimées sur
  train + test. Or le test ne contient aucune annulation (les utilisateurs qui ont résilié avant le 20/11 sont tous
  dans le train) : elles étaient sous-estimées d'environ 16 %.
- Un classifieur qui cherche à distinguer le train au 20/11 du test atteignait une AUC de 0,911 ; une fois les
  probabilités estimées sur le train seul, **0,605**. Le vrai décalage entre train et test est faible.
- Mêmes modèles, seules les features du test changent : 36 prédictions.

Kaggle public : **0,70787**.

## Étape 8 — Régression logistique avec interactions (section 17)

- 4e modèle : régression logistique avec les interactions groupe de simulation × risque (479 features,
  C = 0,05). Meilleur modèle seul en validation (BA 0,7139) ; mélange à 4 modèles : 0,7170.
- **Kaggle public 0,70290**, en baisse. Le gain de validation vient entièrement d'utilisateurs qui ne reviennent
  pas dans les 10 jours : sur les lignes « actives » (au moins un événement dans les 10 jours), 0,6912 contre
  0,6913. Or le test compte moins d'utilisateurs absents depuis longtemps que le train à la même date (absents
  depuis 10 jours ou plus : 15,6 % contre 25,5 %).
- **Depuis, les pistes sont jugées sur les lignes de validation actives** ; l'étape 7 reste la référence.

## Étape 9 — Population complète (section 18)

- Une quinzaine de pistes testées sans gain sur les lignes actives (liste dans la section 18) : toutes entre 0,685
  et 0,694, contre 0,6913 pour l'étape 7. Un bootstrap apparié montre qu'un écart d'environ 0,002 commence à être
  significatif.
- **Le découpage train / test n'est pas aléatoire** : le train contient tous les utilisateurs qui ont résilié avant
  le 20/11 (4 271) et 14 869 survivants ; le test, 2 904 survivants nettement plus actifs (19 événements par jour en
  médiane contre 12,8). Aux coupures passées, ces utilisateurs sont de vrais négatifs absents de l'apprentissage.
- `src/population.py` : on les ajoute aux coupures d'entraînement avec le label 0.

| Validation sur la population complète (train + test, lignes actives) | BA |
|---|---|
| Étape 7 (train seul) | 0,6770 |
| **Population complète** | **0,6785** |

Le gain vient des premières coupures ; il est nul ou légèrement négatif aux dernières. Cette population est plus
difficile à classer (0,677 contre 0,689 sans les utilisateurs du test) : le vrai score sur le test est probablement
autour de 0,68.

Kaggle public : **0,71337**, notre meilleur score.

## Étape 10 — Le test : des survivants actifs dans les 7 jours (section 19)

- **Comment le test a été tiré** : la part du test parmi les survivants au 20/11 est proportionnelle à leur
  probabilité prédite d'être actifs dans les 7 jours suivants (rapport constant, entre 0,21 et 0,25, sur tous les
  déciles ; ce n'est pas le cas à 3 ni à 10 jours). Le test est donc, à peu près, un tirage au hasard d'environ
  24 % des survivants **actifs dans les 7 jours après le 20/11**.
- **Nouveau critère de validation** : population complète, lignes actives dans les 7 jours qui suivent la coupure.
- **Modèles « actifs 7 jours »** : les 3 classifieurs appris sur les seules lignes actives dans les 7 jours.
- **Cibles débruitées** : un non-churner reçoit la probabilité qu'il avait de résilier, vu ses visites des 10 jours
  suivants : 1 − exp(−H), où H = somme des P(Cancel | page, niveau, simulation) de ces visites. Les churners gardent 1.
  LightGBM en régression (entropie croisée) ; régression logistique sur les lignes dupliquées et pondérées.

| 12 comparaisons, lignes actives à 7 jours | BA moyenne | Bat l'étape 9 |
|---|---|---|
| Étape 9 (population complète) | 0,6716 | |
| Modèles « actifs 7 jours » | 0,6750 | 8 / 12 |
| Cibles débruitées | 0,6757 | 11 / 12 |
| **Mélange des 6 modèles** | **0,6775** | **11 / 12** |

- Une soumission intermédiaire (lignes des utilisateurs du test pondérées ×2, +0,0008 en validation, dans le bruit)
  a fait 0,70532 sur Kaggle ; elle n'est pas conservée.
- **Kaggle public 0,70985**, juste sous l'étape 9 (0,71337) : 62 prédictions d'écart, dans le bruit.

**Sélection finale conseillée** : l'étape 10 (la meilleure en validation, sur le critère qui imite le test) et
l'étape 9 (meilleur score public).

**Pistes testées ensuite (09/12), sans gain** par rapport à l'étape 10 (6 coupures) : lignes du test pondérées ×2
(−0,0009), étape 1 en régression de Poisson (−0,0017), masse douce des non-churners ×0,5 ou ×2 (−0,0020 et
−0,0015), modèles plus gros (−0,0007 à −0,0029), pondération par récence (−0,0024 à +0,0001), recalibrage par
groupe de simulation (au mieux ±0,001, même avec les facteurs exacts de chaque coupure). Les réglages de l'étape 10
semblent être un optimum pour cette approche.
