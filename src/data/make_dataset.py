"""Job 2 — nettoyage : data/raw/ -> data/interim/.

Lit les fichiers bruts UCI (adult.data, adult.test), les nettoie (espaces, "?" -> NaN,
étiquettes ">50K." du test harmonisées), vérifie leur qualité puis écrit
data/interim/train.csv et data/interim/test.csv.

Ce job ne crée aucune variable : c'est le rôle du job suivant (build_features).

Usage (depuis la racine du repo) :
    python -m src.data.make_dataset
    python -m src.data.make_dataset --raw-dir data/raw --out-dir data/interim
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import COLUMNS, DATA_INTERIM, DATA_RAW, NEGATIVE_LABEL, POSITIVE_LABEL, TARGET
from src.data.load_data import load_raw, save_split


def validate(df: pd.DataFrame, split: str) -> dict:
    """Contrôles qualité bloquants + petit rapport (affiché par le job).

    Lève une ValueError si le schéma n'est pas celui attendu : mieux vaut arrêter
    la chaîne ici que d'entraîner un modèle sur des données corrompues.
    """
    if list(df.columns) != COLUMNS:
        raise ValueError(f"[{split}] colonnes inattendues : {list(df.columns)}")
    if df.empty:
        raise ValueError(f"[{split}] aucune ligne lue")
    labels = set(df[TARGET].unique())
    if not labels <= {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError(f"[{split}] modalités de la cible inattendues : {labels}")
    if (df["age"] < 0).any() or (df["hours-per-week"] <= 0).any():
        raise ValueError(f"[{split}] valeurs numériques impossibles (âge ou heures)")
    return {
        "lignes": len(df),
        "doublons": int(df.duplicated().sum()),
        "taux_50k": round(float((df[TARGET] == POSITIVE_LABEL).mean()), 4),
        "manquants": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
    }


def main(raw_dir: Path | str = DATA_RAW, out_dir: Path | str = DATA_INTERIM) -> dict[str, Path]:
    """Exécute le job et renvoie les chemins des fichiers écrits."""
    outputs = {}
    for split in ("train", "test"):
        df = load_raw(split, raw_dir)
        report = validate(df, split)
        outputs[split] = save_split(df, split, out_dir)
        print(f"[{split}] {report} -> {outputs[split]}")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW)
    parser.add_argument("--out-dir", type=Path, default=DATA_INTERIM)
    args = parser.parse_args()
    main(args.raw_dir, args.out_dir)
