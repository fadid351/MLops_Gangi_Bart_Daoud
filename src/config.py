"""Constantes du projet : chemins, colonnes, graine aléatoire.

Tout ce qui est « réglage global » est centralisé ici pour éviter
les valeurs codées en dur dans les notebooks et les scripts.
"""

import os
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# La variable d'environnement ADULT_DATA_DIR permet de pointer vers un autre dossier.
DATA_RAW = Path(os.environ.get("ADULT_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
# Chaîne des données :  raw (brut UCI) -> interim (nettoyé) -> processed (avec features)
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"            # chargé par l'API
MODEL_META_PATH = MODELS_DIR / "model_meta.json"    # nom, seuil, métriques du modèle
CANDIDATES_DIR = MODELS_DIR / "candidates"          # modèles optimisés non retenus (comparaison)
# Mode --fast (vérification rapide) : sorties isolées pour ne pas écraser les résultats officiels.
REPORTS_FAST_DIR = REPORTS_DIR / "fast"
MODELS_FAST_DIR = MODELS_DIR / "fast"
SPLIT_FILES = {"train": "train.csv", "test": "test.csv"}  # noms des fichiers interim / processed
MLFLOW_EXPERIMENT = "adult-income"

UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
RAW_FILES = {"train": "adult.data", "test": "adult.test"}

# --- Reproductibilité --------------------------------------------------------
RANDOM_STATE = 42

# --- Colonnes ----------------------------------------------------------------
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]
TARGET = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

# Variables numériques très asymétriques (beaucoup de 0) -> transformation log.
SKEWED_FEATURES = ["capital-gain", "capital-loss"]
NUMERIC_FEATURES = ["age", "education-num", "hours-per-week"]
CATEGORICAL_FEATURES = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
# fnlwgt : poids de sondage du recensement, pas une caractéristique de l'individu.
# education : redondante avec education-num (bijection).
DROPPED_FEATURES = ["fnlwgt", "education"]

# Variables utilisées pour l'analyse d'équité (fairness) du modèle final.
SENSITIVE_FEATURES = ["sex", "race"]

# --- Feature engineering -----------------------------------------------------
# Variables créées par src.features.build_features.add_features (voir notebook 03).
ENGINEERED_FEATURES = [
    "tranche_age",       # âge découpé en 6 tranches (relation non linéaire avec la cible)
    "tranche_heures",    # temps partiel / temps plein / heures sup / très long
    "niveau_etudes",     # education-num regroupé en 6 niveaux de diplôme
    "statut_marital",    # marié / célibataire / anciennement marié
    "secteur",           # workclass regroupé : privé / public / indépendant / chef d'entreprise
    "region_origine",    # 41 pays -> 5 régions
    "a_plus_value",      # 1 si capital-gain > 0
    "a_moins_value",     # 1 si capital-loss > 0
    "capital_net",       # capital-gain - capital-loss, en log signé
]

# Jeux de variables donnés au preprocessing. "base" = variables d'origine (version 1 du projet),
# "engineered" = variables d'origine regroupées + variables créées (retenu après le notebook 03).
FEATURE_SETS = {
    "base": {
        "numeric": NUMERIC_FEATURES,
        "skewed": SKEWED_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
    },
    "engineered": {
        "numeric": NUMERIC_FEATURES + ["a_plus_value", "a_moins_value", "capital_net"],
        "skewed": SKEWED_FEATURES,
        "categorical": [
            "secteur",
            "statut_marital",
            "occupation",
            "relationship",
            "race",
            "sex",
            "region_origine",
            "tranche_age",
            "tranche_heures",
            "niveau_etudes",
        ],
    },
}
DEFAULT_FEATURE_SET = "engineered"
