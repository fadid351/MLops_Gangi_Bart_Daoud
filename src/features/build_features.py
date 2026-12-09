"""Job 3 — feature engineering : data/interim/ -> data/processed/.

Deux niveaux :

1. **Création de variables** (`add_features`, `FeatureEngineer`) : transformations
   *déterministes*, ligne par ligne (tranches, regroupements, indicateurs). Elles
   n'apprennent rien des données, donc les appliquer avant la séparation train / test
   ne crée aucune fuite. Le job écrit le résultat dans data/processed/ (données
   inspectables, versionnables), et `FeatureEngineer` rejoue exactement le même
   calcul dans le pipeline du modèle : l'API peut ainsi recevoir les variables brutes.

2. **Preprocessing** (`build_preprocessor`) : imputation, log, standardisation,
   one-hot. Ces étapes *apprennent* (médianes, moyennes, modalités) : elles restent
   dans le pipeline scikit-learn et sont réapprises dans chaque pli de validation croisée.

Usage (depuis la racine du repo) :
    python -m src.features.build_features
    python -m src.features.build_features --in-dir data/interim --out-dir data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    DEFAULT_FEATURE_SET,
    ENGINEERED_FEATURES,
    FEATURE_SETS,
)

# --- Règles de regroupement --------------------------------------------------
# Les taux de >50K par modalité (notebook 01) guident les regroupements : on réunit
# des modalités de comportement proche et on isole celles qui se distinguent.

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]

HOURS_BINS = [0, 34, 40, 49, np.inf]
HOURS_LABELS = ["temps_partiel", "temps_plein", "heures_sup", "tres_long"]

# education-num (1 à 16) -> niveau de diplôme. Le taux de >50K saute à 13 (Bachelors).
EDUCATION_BINS = [0, 8, 9, 10, 12, 13, np.inf]
EDUCATION_LABELS = ["sans_diplome", "lycee", "fac_sans_diplome", "bac_plus_2", "licence", "master_doctorat"]

MARITAL_GROUPS = {
    "Married-civ-spouse": "marie",
    "Married-AF-spouse": "marie",
    "Never-married": "celibataire",
    "Divorced": "anciennement_marie",
    "Separated": "anciennement_marie",
    "Widowed": "anciennement_marie",
    "Married-spouse-absent": "anciennement_marie",
}

WORKCLASS_GROUPS = {
    "Private": "prive",
    "Federal-gov": "public",
    "State-gov": "public",
    "Local-gov": "public",
    "Self-emp-not-inc": "independant",
    "Self-emp-inc": "chef_entreprise",  # 56 % de >50K : à ne pas mélanger aux indépendants
    "Without-pay": "sans_emploi",
    "Never-worked": "sans_emploi",
}

OCCUPATION_GROUPS = {
    "Prof-specialty": "cadre_intellectuel",
    "Exec-managerial": "cadre_intellectuel",
    "Tech-support": "cadre_intellectuel",
    "Sales": "commercial_administratif",
    "Adm-clerical": "commercial_administratif",
    "Craft-repair": "ouvrier",
    "Machine-op-inspct": "ouvrier",
    "Transport-moving": "ouvrier",
    "Handlers-cleaners": "ouvrier",
    "Farming-fishing": "ouvrier",
    "Other-service": "services",
    "Priv-house-serv": "services",
    "Protective-serv": "securite_defense",
    "Armed-Forces": "securite_defense",
}

_LATIN_AMERICA = [
    "Mexico", "Puerto-Rico", "El-Salvador", "Cuba", "Jamaica", "Dominican-Republic", "Guatemala",
    "Columbia", "Haiti", "Nicaragua", "Peru", "Ecuador", "Trinadad&Tobago", "Honduras",
]
_EUROPE_CANADA = [
    "Germany", "Canada", "England", "Italy", "Poland", "Portugal", "France", "Greece", "Ireland",
    "Yugoslavia", "Hungary", "Scotland", "Holand-Netherlands",
]
_ASIA = [
    "Philippines", "India", "China", "Vietnam", "Japan", "Taiwan", "Iran", "Hong", "Cambodia",
    "Thailand", "Laos", "South",  # "South" = Corée du Sud dans la documentation UCI
]
REGION_GROUPS = {
    "United-States": "etats_unis",
    "Outlying-US(Guam-USVI-etc)": "etats_unis",
    **{c: "amerique_latine" for c in _LATIN_AMERICA},
    **{c: "europe_canada" for c in _EUROPE_CANADA},
    **{c: "asie" for c in _ASIA},
}

MISSING = "inconnu"   # valeur manquante dans une variable regroupée (information en soi)
OTHER = "autre"       # modalité jamais vue (ex. nouveau pays envoyé à l'API)


def _group(values: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Applique un regroupement ; NaN -> "inconnu", modalité inconnue -> "autre"."""
    grouped = values.map(mapping).fillna(OTHER)
    return pd.Series(np.where(values.isna(), MISSING, grouped), index=values.index, dtype=object)


def signed_log1p(x) -> np.ndarray:
    """log(1 + |x|) en conservant le signe : compresse les montants extrêmes, positifs ou négatifs."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les variables de ENGINEERED_FEATURES à une copie de `df`.

    Fonction pure et idempotente : la relancer sur sa propre sortie recalcule les
    mêmes valeurs à partir des colonnes d'origine.
    """
    out = df.copy()
    out["tranche_age"] = pd.cut(out["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    out["tranche_heures"] = pd.cut(out["hours-per-week"], HOURS_BINS, labels=HOURS_LABELS).astype(str)
    out["niveau_etudes"] = pd.cut(out["education-num"], EDUCATION_BINS, labels=EDUCATION_LABELS).astype(str)
    out["statut_marital"] = _group(out["marital-status"], MARITAL_GROUPS)
    out["secteur"] = _group(out["workclass"], WORKCLASS_GROUPS)
    out["famille_metier"] = _group(out["occupation"], OCCUPATION_GROUPS)
    out["region_origine"] = _group(out["native-country"], REGION_GROUPS)

    gain = out["capital-gain"].fillna(0)
    loss = out["capital-loss"].fillna(0)
    out["a_plus_value"] = (gain > 0).astype(int)
    out["a_moins_value"] = (loss > 0).astype(int)
    out["capital_net"] = signed_log1p(gain - loss)
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """`add_features` sous forme de transformer scikit-learn (première étape du pipeline).

    Il n'apprend rien (`fit` ne fait que mémoriser les noms de colonnes) : le même
    calcul s'applique à l'entraînement, à l'évaluation et dans l'API.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.feature_names_out_ = np.asarray(add_features(X.head(1)).columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_features(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


def build_preprocessor(
    numeric: list[str] | None = None,
    skewed: list[str] | None = None,
    categorical: list[str] | None = None,
    min_frequency: float = 0.005,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> ColumnTransformer:
    """Construit le ColumnTransformer appliqué avant chaque modèle.

    - numériques : imputation par la médiane puis standardisation ;
    - asymétriques (capital-gain / capital-loss) : log(1 + x) puis standardisation ;
    - catégorielles : imputation par la modalité la plus fréquente puis one-hot.
      Les modalités représentant moins de `min_frequency` des lignes sont
      regroupées (utile pour native-country qui a ~40 pays très rares).

    Args:
        feature_set: "base" (variables d'origine) ou "engineered" (variables créées par
            add_features). Les listes numeric / skewed / categorical, si fournies,
            remplacent celles du jeu choisi.

    Les colonnes non listées (fnlwgt, education...) sont ignorées.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set doit valoir {list(FEATURE_SETS)}, pas {feature_set!r}")
    cols = FEATURE_SETS[feature_set]
    numeric = cols["numeric"] if numeric is None else numeric
    skewed = cols["skewed"] if skewed is None else skewed
    categorical = cols["categorical"] if categorical is None else categorical

    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    skewed_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("skew", skewed_pipe, skewed),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main(in_dir: Path | str = DATA_INTERIM, out_dir: Path | str = DATA_PROCESSED) -> dict[str, Path]:
    """Exécute le job : lit interim/, ajoute les variables, écrit processed/."""
    from src.data.load_data import load_split, save_split

    outputs = {}
    for split in ("train", "test"):
        df = load_split(split, in_dir, job_hint="python -m src.data.make_dataset")
        enriched = add_features(df)
        outputs[split] = save_split(enriched, split, out_dir)
        print(f"[{split}] {df.shape[1]} -> {enriched.shape[1]} colonnes -> {outputs[split]}")
    print(f"Variables créées : {', '.join(ENGINEERED_FEATURES)}")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--in-dir", type=Path, default=DATA_INTERIM)
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED)
    args = parser.parse_args()
    main(args.in_dir, args.out_dir)
