"""Job 4 — entraînement : data/processed/train.csv -> models/.

Étapes :
    1. Chargement du jeu d'entraînement déjà enrichi par le job features (le jeu de
       test n'est PAS lu ici). Le pipeline entraîné = preprocessing + modèle.
    2. Validation croisée (5 plis) de tous les modèles avec leurs réglages par défaut.
    3. Optimisation des hyperparamètres des candidats.
    4. Choix du modèle final (meilleure ROC-AUC en validation croisée).
    5. Choix du seuil de décision qui maximise le F1 (prédictions hors échantillon).
    6. Sauvegarde : models/model.joblib + models/model_meta.json (lus par l'API et par
       le job evaluate) et models/candidates/ (modèles optimisés, pour la comparaison).

L'évaluation sur le jeu de test est un job séparé : `python -m src.models.evaluate`.

Chaque modèle testé devient un « run » MLflow (paramètres, métriques, figures, modèle).
Interface : `mlflow ui` puis http://localhost:5000.

Usage (depuis la racine du repo) :
    python -m src.models.train                          # complet
    python -m src.models.train --fast                   # rapide, écrit dans models/fast/ et reports/fast/
    python -m src.models.train --feature-set base       # sans le feature engineering
    python -m src.models.train --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    DATA_PROCESSED,
    DEFAULT_FEATURE_SET,
    FEATURE_SETS,
    MODELS_DIR,
    MODELS_FAST_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    REPORTS_FAST_DIR,
)
from src.data.load_data import load_split, split_X_y
from src.features.build_features import check_columns
from src.models.evaluate import CV_SCORING, best_threshold, cross_validate_models, plot_cv_comparison
from src.models.models import PARAM_DISTRIBUTIONS, get_pipelines, save_model, tune
from src.models.tracking import Tracker, save_figure


def slugify(name: str) -> str:
    """'Régression logistique' -> 'regression_logistique' (nom de fichier sûr)."""
    table = str.maketrans("éèêàâîôûç", "eeeaaiouc")
    return re.sub(r"[^a-z0-9]+", "_", name.lower().translate(table)).strip("_")


def main(
    fast: bool = False,
    use_mlflow: bool = True,
    feature_set: str = DEFAULT_FEATURE_SET,
    data_dir: Path | str = DATA_PROCESSED,
    models_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> dict:
    """Exécute le job. Par défaut : models/ et reports/ (ou models/fast/ et reports/fast/ avec fast)."""
    start = time.time()
    models_dir = Path(models_dir or (MODELS_FAST_DIR if fast else MODELS_DIR))
    reports_dir = Path(reports_dir or (REPORTS_FAST_DIR if fast else REPORTS_DIR))
    figures_dir = reports_dir / "figures"
    model_path, meta_path = models_dir / "model.joblib", models_dir / "model_meta.json"
    reports_dir.mkdir(parents=True, exist_ok=True)
    n_iter, cv = (3, 3) if fast else (20, 5)
    tracker = Tracker(use_mlflow)

    # 1. Données (déjà enrichies par le job features) --------------------------
    train = load_split("train", data_dir, job_hint="python -m src.features.build_features")
    X_train, y_train = split_X_y(train)
    check_columns(X_train, feature_set)
    print(f"Train : {X_train.shape}, taux >50K : {y_train.mean():.1%}, variables : {feature_set}")

    with tracker.run("entrainement"):
        tracker.log(
            params={"cv_folds": cv, "n_iter": n_iter, "n_train": len(X_train), "feature_set": feature_set}
        )

        # 2. Comparaison des modèles par défaut ----------------------------------
        print("\n[2] Validation croisée des modèles par défaut...")
        pipelines = get_pipelines(feature_set=feature_set)
        cv_default = cross_validate_models(pipelines, X_train, y_train, cv=cv)
        cv_default.to_csv(reports_dir / "cv_default.csv", index=False)
        cv_default_table = cv_default[["modele", "roc_auc_mean", "f1_mean", "pr_auc_mean", "fit_time_s"]]
        for _, row in cv_default.iterrows():
            with tracker.run(f"defaut - {row['modele']}", nested=True):
                tracker.log(
                    params=pipelines[row["modele"]].named_steps["model"].get_params(),
                    metrics={f"cv_{m}": row[f"{m}_mean"] for m in CV_SCORING},
                    tags={"etape": "defaut", "modele": row["modele"]},
                )
        print(cv_default_table.round(4))
        tracker.artifact(reports_dir / "cv_default.csv")
        save_figure(
            lambda ax: plot_cv_comparison(cv_default, ax=ax), "cv_comparison.png", tracker, figures_dir
        )

        # 3. Tuning --------------------------------------------------------------
        print(f"\n[3] Tuning ({n_iter} combinaisons par modèle)...")
        searches, tuned_rows = {}, []
        for name in PARAM_DISTRIBUTIONS:
            search = tune(name, X_train, y_train, n_iter=n_iter, cv=cv, feature_set=feature_set)
            searches[name] = search
            i = search.best_index_
            row = {
                "modele": name,
                "roc_auc_mean": search.best_score_,
                "roc_auc_std": search.cv_results_["std_test_score"][i],
                "fit_time_s": search.cv_results_["mean_fit_time"][i],
                "best_params": json.dumps(search.best_params_, default=str),
            }
            tuned_rows.append(row)
            with tracker.run(f"tune - {name}", nested=True):
                tracker.log(
                    params=search.best_params_,
                    metrics={"cv_roc_auc": row["roc_auc_mean"], "cv_roc_auc_std": row["roc_auc_std"]},
                    tags={"etape": "tuning", "modele": name},
                )
            print(f"  {name:25s} ROC-AUC = {search.best_score_:.4f}")
        cv_tuned = pd.DataFrame(tuned_rows).sort_values("roc_auc_mean", ascending=False)
        cv_tuned.to_csv(reports_dir / "cv_tuned.csv", index=False)
        tracker.artifact(reports_dir / "cv_tuned.csv")

        # 4. Choix du modèle final -----------------------------------------------
        best_name = cv_tuned.iloc[0]["modele"]
        best_model = searches[best_name].best_estimator_
        print(f"\n[4] Modèle retenu : {best_name}")

        # 5. Seuil de décision (prédictions hors échantillon sur le train) --------
        oof_scores = cross_val_predict(
            best_model,
            X_train,
            y_train,
            cv=StratifiedKFold(cv, shuffle=True, random_state=RANDOM_STATE),
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        threshold, oof_f1 = best_threshold(y_train, oof_scores)
        print(f"[5] Seuil optimal F1 : {threshold:.3f} (F1 hors échantillon = {oof_f1:.4f})")

        # 6. Sauvegarde ----------------------------------------------------------
        save_model(best_model, model_path)
        candidates = {}
        for name, search in searches.items():
            path = models_dir / "candidates" / f"{slugify(name)}.joblib"
            save_model(search.best_estimator_, path)
            candidates[name] = path.relative_to(models_dir).as_posix()  # relatif à models_dir

        meta = {
            "modele": best_name,
            "feature_set": feature_set,
            "hyperparametres": searches[best_name].best_params_,
            "seuil": threshold,
            "cv_roc_auc": float(cv_tuned.iloc[0]["roc_auc_mean"]),
            "oof_f1": oof_f1,
            "candidats": candidates,
            "mlflow_run_id": tracker.run_id,
            "duree_entrainement_s": round(time.time() - start, 1),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

        tracker.log(
            params={"modele_retenu": best_name, "seuil": round(threshold, 4)},
            metrics={"cv_roc_auc_final": meta["cv_roc_auc"], "oof_f1": oof_f1},
        )
        tracker.artifact(meta_path)
        tracker.model(best_model, fallback_path=model_path)

    print(f"\nTerminé en {meta['duree_entrainement_s']} s. Modèle : {model_path}")
    print("Étape suivante : python -m src.models.evaluate" + (" --fast" if fast else ""))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--fast", action="store_true", help="moins d'itérations, pour tester")
    parser.add_argument("--no-mlflow", action="store_true", help="désactive le suivi MLflow")
    parser.add_argument("--feature-set", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET)
    parser.add_argument("--data-dir", type=Path, default=DATA_PROCESSED)
    args = parser.parse_args()
    main(fast=args.fast, use_mlflow=not args.no_mlflow, feature_set=args.feature_set, data_dir=args.data_dir)
