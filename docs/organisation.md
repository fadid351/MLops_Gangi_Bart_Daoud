# Organisation du travail en groupe

## Membres

| Membre | GitHub |
|---|---|
| Daoud | @fadid351 |
| Gangi | @silviogangi |
| Bart | @frantrab08 |

Tout le code passe par une branche `feature/*` (ou `fix/*`) créée depuis `develop`, puis une
Pull Request vers `develop` relue par un autre membre. `main` ne reçoit que la version finale.

## Travail en équipe

Le projet a été conçu et réalisé ensemble par les trois membres. Les choix importants (métriques,
découpage en jobs, feature engineering, analyse d'équité) ont été discutés en groupe, le code a été
écrit en partie à plusieurs, et chaque Pull Request a été relue par un autre membre.

## Déroulé du projet

| Étape | Contenu | Livrable |
|---|---|---|
| 1. Mise en place | Structure du repo, branches `main` / `develop`, CI GitHub Actions | Squelette MLOps |
| 2. Données et EDA | Chargement, nettoyage, statistiques descriptives | `01_eda.ipynb`, décisions de preprocessing |
| 3. Modélisation (version 1) | Pipeline, 6 modèles, validation croisée, tuning, MLflow | `02_modeling.ipynb`, runs MLflow |
| 4. Chaîne de jobs | 5 jobs autonomes `raw → interim → processed → model → reports`, `make pipeline` | `scripts/`, `src/`, `Makefile` |
| 5. Feature engineering | Variables créées, mesure de leur apport, ablation | `03_feature_engineering.ipynb`, jeu `engineered` |
| 6. Interprétation et équité | SHAP, équité par sexe et origine, variables proxy | `04_interpretation.ipynb`, `reports/fairness_*.csv` |
| 7. Mise à disposition | API FastAPI branchée sur le modèle retenu | `make serve`, `/docs` |
| 8. Finalisation | Corrections après relecture, README, merge `develop` → `main`, tag `v1.0` | Release |

## La chaîne de jobs

| Job | Commande | Entrée → sortie |
|---|---|---|
| 1. Collecte | `python scripts/download_data.py` | UCI → `data/raw/` |
| 2. Nettoyage | `python -m src.data.make_dataset` | `data/raw/` → `data/interim/` |
| 3. Feature engineering | `python -m src.features.build_features` | `data/interim/` → `data/processed/` |
| 4. Entraînement | `python -m src.models.train` | `data/processed/train.csv` → `models/` |
| 5. Évaluation | `python -m src.models.evaluate` | `models/` + `data/processed/test.csv` → `reports/` |

`make pipeline` enchaîne les cinq jobs.

## Décisions prises en équipe

| Décision | Raison |
|---|---|
| Métrique principale ROC-AUC (plus PR-AUC et F1) | Indépendante du seuil, robuste au déséquilibre des classes |
| Découpage officiel train / test UCI | Test jamais vu pendant le développement, utilisé une seule fois |
| Un script par étape, qui écrit son résultat sur disque | Chaque étape peut être relancée et vérifiée seule |
| Variables créées une fois par le job `features` ; preprocessing dans un `Pipeline` sklearn | Pas de fuite de données ; l'API applique la même fonction `add_features` aux données brutes |
| Jeu de variables `engineered` par défaut | Neutre pour le Gradient Boosting, +1,6 pt de ROC-AUC pour la régression logistique |
| Code dans `src/`, notebooks pour l'analyse | Code testable et réutilisable |
| Tests sur données synthétiques | La CI tourne sans télécharger le dataset |
| `data/raw/` versionné, fichiers générés non versionnés | Fichiers UCI petits et site parfois indisponible ; le reste se recrée avec `make pipeline` |
| MLflow optionnel (`--no-mlflow`) | Les jobs tournent même sans MLflow |
| Analyse d'équité (sexe, origine) | Variables sensibles identifiées pendant l'EDA |
