# MLops_Gangi_Bart_Daoud

Projet MLOps — Master 2 Data Science
Équipe : Gangi · Bart · Daoud

---

## Objectif

Prédire si une personne gagne **plus de 50 000 $ par an** à partir de ses caractéristiques
socio-démographiques, en suivant les bonnes pratiques MLOps : code versionné et testé,
expériences suivies dans MLflow, modèle servi par une API, CI automatisée.

- **Données** : [UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult),
  recensement américain de 1994, 48 842 individus, 14 variables.
- **Tâche** : classification binaire (`<=50K` / `>50K`), classes déséquilibrées (~76 % / 24 %).
- **Démarche** : statistiques descriptives → feature engineering → comparaison de 6 modèles →
  optimisation → choix argumenté → évaluation finale, interprétation (SHAP) et analyse d'équité → API.
- **Production** : une chaîne de 5 jobs autonomes `raw → interim → processed → model → reports`.

## Résultats

Validation croisée stratifiée à 5 plis sur le train (32 561 lignes), puis évaluation unique
sur le jeu de test officiel (16 281 lignes). Modèles optimisés, variables `engineered`,
scores de test au seuil 0,5 (`reports/cv_tuned.csv`, `reports/test_metrics_all_models.csv`).

| Modèle | ROC-AUC (CV) | ROC-AUC (test) | PR-AUC (test) | F1 (test) | Accuracy (test) |
|---|---|---|---|---|---|
| Baseline (classe majoritaire) | 0,500 | — | — | 0,000 | 0,759 (CV) |
| KNN (défaut) | 0,897 | — | — | — | — |
| Régression logistique | 0,914 | 0,911 | 0,781 | 0,672 | 0,858 |
| Arbre de décision | 0,907 | 0,904 | 0,759 | 0,638 | 0,857 |
| Random Forest | 0,920 | 0,918 | 0,809 | 0,684 | 0,867 |
| **Gradient Boosting** | **0,929** | **0,927** | **0,825** | **0,709** | **0,873** |

**Modèle retenu : Gradient Boosting** (`HistGradientBoostingClassifier`), avec un seuil de
décision de **0,37** optimisé pour le F1 : sur le test, **F1 = 0,72**, precision = 0,68,
recall = 0,77.

**Feature engineering** ([`03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb)) :
10 variables créées (tranches d'âge et d'heures, niveau d'études, regroupements du statut marital,
du secteur, des métiers et des pays, indicateurs de capital). Elles font gagner à la régression
logistique +1,6 pt de ROC-AUC et +5 pts de PR-AUC ; elles sont neutres pour le Gradient Boosting,
qui trouve ces seuils seul.

Pourquoi : meilleur sur toutes les métriques, très stable entre les plis (écart-type 0,0015),
même score en test qu'en validation croisée (pas de surapprentissage), entraînement en 2,5 s.
D'après SHAP, les variables les plus importantes sont le statut marital (25 %), l'âge (18 %),
le capital net (16 %) et le niveau d'études (10 %). Justification complète dans
[`02_modeling.ipynb`](notebooks/02_modeling.ipynb) (section 9) et
[`04_interpretation.ipynb`](notebooks/04_interpretation.ipynb).

**Équité** : le modèle détecte moins bien les femmes qui gagnent plus de 50K (recall 0,68 contre
0,78 pour les hommes) ; il reproduit les inégalités présentes dans les données de 1994. Retirer
`sex` et `race` réduit l'écart sans perte de performance, mais ne le supprime pas (`relationship`
sert de variable proxy du sexe).

## Installation

```bash
git clone https://github.com/fadid351/MLops_Gangi_Bart_Daoud.git
cd MLops_Gangi_Bart_Daoud
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
make install                                        # ou : pip install -r requirements.txt
```

## Utilisation

Toutes les commandes se lancent depuis la racine du repo.

### Chaîne de jobs

Chaque étape est un script autonome : elle lit les fichiers produits par la précédente, écrit les
siens, et peut être relancée seule.

| Job | Commande | Entrée → sortie |
|---|---|---|
| 1. Téléchargement | `make data` · `python scripts/download_data.py` | UCI → `data/raw/` |
| 2. Nettoyage | `make dataset` · `python -m src.data.make_dataset` | `data/raw/` → `data/interim/` |
| 3. Feature engineering | `make features` · `python -m src.features.build_features` | `data/interim/` → `data/processed/` |
| 4. Entraînement | `make train` · `python -m src.models.train` | `data/processed/train.csv` → `models/` |
| 5. Évaluation | `make evaluate` · `python -m src.models.evaluate` | `models/` + `data/processed/test.csv` → `reports/` |

```bash
make pipeline      # les 5 jobs à la suite (~5 min)
make pipeline-fast # version rapide, pour vérifier que tout tourne
```

Le job d'entraînement ne lit jamais le jeu de test ; le job d'évaluation l'utilise une seule fois et
ajoute ses métriques au run MLflow de l'entraînement. Options : `--fast`, `--no-mlflow`,
`--feature-set base|engineered`, `--data-dir`.

### Autres commandes

```bash
make mlflow-ui     # interface MLflow : http://localhost:5000
make serve         # API : http://localhost:8000/docs
make test          # tests + couverture
make lint          # vérification du style (ruff)
```

Analyse détaillée et commentée dans les notebooks :
- [`01_eda.ipynb`](notebooks/01_eda.ipynb) : statistiques descriptives et décisions de preprocessing ;
- [`02_modeling.ipynb`](notebooks/02_modeling.ipynb) : comparaison, tuning, choix, test, interprétation, équité (version 1, variables d'origine) ;
- [`03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb) : création de variables, mesure de leur apport, ablation ;
- [`04_interpretation.ipynb`](notebooks/04_interpretation.ipynb) : SHAP (global et individuel), équité approfondie, variables proxy.

### Exemple d'appel à l'API

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 45, "workclass": "Private", "education-num": 13,
  "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial",
  "relationship": "Husband", "race": "White", "sex": "Male",
  "capital-gain": 0, "capital-loss": 0, "hours-per-week": 50,
  "native-country": "United-States"}'
# -> {"probabilite_50k": 0.81, "prediction": ">50K", "seuil": 0.3677}
```

Routes : `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch`.

## Structure du projet

```
MLops_Gangi_Bart_Daoud/
├── data/
│   ├── raw/                  # adult.data, adult.test
│   ├── interim/              # données nettoyées (job make_dataset)
│   └── processed/            # données + variables créées (job build_features)
├── models/                   # model.joblib, model_meta.json, candidates/ (job train)
├── notebooks/                # 01_eda, 02_modeling, 03_feature_engineering, 04_interpretation
├── reports/                  # résultats (CSV, summary.json) et figures
├── scripts/download_data.py
├── src/
│   ├── config.py             # chemins, colonnes, graine aléatoire
│   ├── data/
│   │   ├── load_data.py      # téléchargement, chargement, nettoyage, lecture/écriture des splits
│   │   ├── make_dataset.py   # job 2 : raw -> interim (+ contrôles qualité)
│   │   └── eda.py            # fonctions de statistiques descriptives
│   ├── features/
│   │   └── build_features.py # job 3 : feature engineering + preprocessing
│   ├── models/
│   │   ├── models.py         # modèles candidats, grilles, tuning
│   │   ├── train.py          # job 4 : CV, tuning, seuil, sauvegarde + MLflow
│   │   ├── evaluate.py       # job 5 : évaluation sur le test + fonctions de métriques
│   │   └── tracking.py       # suivi MLflow partagé par train et evaluate
│   └── api/
│       ├── predictor.py      # logique de prédiction
│       └── main.py           # API FastAPI
├── tests/                    # pytest, sur données synthétiques (pas de téléchargement)
├── docs/organisation.md      # répartition du travail
├── .github/                  # CI, templates de PR et d'issues
├── requirements.txt
├── Makefile
└── README.md
```

## Méthodologie

**Préparation** (justifiée par l'EDA) :
- valeurs manquantes (`?`) imputées par la modalité la plus fréquente ;
- `capital-gain` / `capital-loss` transformées en log(1+x) ;
- `fnlwgt` (poids de sondage) et `education` (redondante avec `education-num`) supprimées ;
- one-hot encoding avec regroupement des modalités rares ; standardisation.

**Feature engineering** (`src/features/build_features.py`) : transformations déterministes
(tranches, regroupements, indicateurs) qui n'apprennent rien des données ; elles sont écrites dans
`data/processed/` et rejouées par un transformer `FeatureEngineer` en tête du pipeline.

Pipeline du modèle : `FeatureEngineer → ColumnTransformer → modèle`. Les étapes qui apprennent
(imputation, standardisation, one-hot) sont réapprises à chaque pli : **aucune fuite de données**,
et l'API reçoit les données brutes.

**Évaluation** :
- découpage officiel train (32 561) / test (16 281) ; le test n'est utilisé qu'une fois ;
- validation croisée stratifiée à 5 plis ;
- métrique principale **ROC-AUC**, complétée par **F1** et **PR-AUC**
  (l'accuracy est trompeuse avec 76 % de `<=50K`) ;
- seuil de décision optimisé pour le F1 sur des prédictions hors échantillon du train.

**Choix du modèle** : performance, stabilité entre les plis, temps de calcul, interprétabilité.

**Suivi MLflow** : un run d'entraînement avec un sous-run par modèle testé (paramètres, scores de CV),
le modèle final, puis les métriques de test et les figures ajoutées par le job d'évaluation.

**Limites** : données de 1994 ; le modèle reproduit des inégalités selon le sexe et l'origine
(voir l'analyse d'équité) ; seuil à adapter à l'usage ; artefact du recensement : une plus-value
entre 3 000 et 7 000 $ est associée à des revenus <=50K (35 % de >50K contre 99 % au-delà de 7 000 $),
et le modèle l'a appris.

## Workflow Git

- `main` — branche stable, protégée
- `develop` — branche d'intégration
- `feature/<nom>` — une branche par tâche, PR vers `develop` relue par un autre membre

Détails : [`CONTRIBUTING.md`](CONTRIBUTING.md) et [`docs/organisation.md`](docs/organisation.md).

## Membres

| Membre | GitHub | Rôle principal |
|--------|--------|----------------|
| Daoud  | @fadid351 | Socle MLOps : structure du repo, CI, chargement des données |
| Gangi  | @silviogng | Statistiques descriptives, tests, documentation, entraînement final |
| Bart   | @frantrab08 | Preprocessing, modèles, suivi MLflow, API |
