"""Tests du feature engineering et de la chaîne de jobs raw -> interim -> processed -> model -> reports.

Tout tourne sur les données synthétiques de conftest.py, dans des dossiers temporaires :
les vrais fichiers de data/, models/ et reports/ ne sont jamais modifiés.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.config import ENGINEERED_FEATURES, FEATURE_SETS
from src.data import make_dataset
from src.data.load_data import load_raw, load_split, split_X_y
from src.features import build_features
from src.features.build_features import add_features, build_preprocessor, check_columns
from src.models import evaluate, tracking, train
from src.models.models import make_pipeline, get_models

# --- Feature engineering -----------------------------------------------------


def test_add_features_creates_all_columns(raw_dir):
    df = add_features(load_raw("train", raw_dir))
    assert set(ENGINEERED_FEATURES) <= set(df.columns)
    assert df[ENGINEERED_FEATURES].isna().sum().sum() == 0


def test_add_features_is_idempotent(raw_dir):
    once = add_features(load_raw("train", raw_dir))
    twice = add_features(once)
    pd.testing.assert_frame_equal(once, twice)


def test_groupings_on_known_values():
    df = pd.DataFrame(
        {
            "age": [22, 40, 70],
            "workclass": ["Self-emp-inc", "State-gov", np.nan],
            "education-num": [9, 13, 16],
            "marital-status": ["Never-married", "Married-civ-spouse", "Widowed"],
            "occupation": ["Exec-managerial", "Craft-repair", np.nan],
            "capital-gain": [0, 5000, 0],
            "capital-loss": [0, 0, 1500],
            "hours-per-week": [20, 40, 60],
            "native-country": ["United-States", "Mexico", "Atlantis"],
        }
    )
    out = add_features(df)
    assert list(out["tranche_age"]) == ["17-25", "36-45", "66+"]
    assert list(out["secteur"]) == ["chef_entreprise", "public", "inconnu"]
    assert list(out["niveau_etudes"]) == ["lycee", "licence", "master_doctorat"]
    assert list(out["statut_marital"]) == ["celibataire", "marie", "anciennement_marie"]
    assert list(out["region_origine"]) == ["etats_unis", "amerique_latine", "autre"]
    assert list(out["tranche_heures"]) == ["temps_partiel", "temps_plein", "tres_long"]
    assert list(out["a_plus_value"]) == [0, 1, 0]
    assert out["capital_net"].iloc[2] < 0 < out["capital_net"].iloc[1]


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_preprocessor_on_each_feature_set(raw_dir, feature_set):
    X, _ = split_X_y(load_raw("train", raw_dir))
    Xt = build_preprocessor(feature_set=feature_set).fit_transform(add_features(X))
    assert not np.isnan(Xt).any()


def test_unknown_feature_set():
    with pytest.raises(ValueError):
        build_preprocessor(feature_set="inexistant")


def test_pipeline_uses_processed_columns(raw_dir):
    """Le pipeline = preprocessing + modèle : il lit les variables créées par le job features."""
    X, y = split_X_y(add_features(load_raw("train", raw_dir)))
    pipe = make_pipeline(get_models()["Régression logistique"]).fit(X, y)
    assert list(pipe.named_steps) == ["prep", "model"]
    assert pipe.predict_proba(X.head(4)).shape == (4, 2)
    names = pipe[:-1].get_feature_names_out()
    assert any(n.startswith("tranche_age_") for n in names)


def test_check_columns_rejects_interim_data(raw_dir):
    """Données non enrichies (data/interim/) : message clair qui renvoie au job features."""
    X, _ = split_X_y(load_raw("train", raw_dir))
    check_columns(X, "base")  # le jeu "base" n'utilise que les variables d'origine
    with pytest.raises(ValueError, match="build_features"):
        check_columns(X, "engineered")


# --- Chaîne de jobs ----------------------------------------------------------


def test_jobs_raw_to_processed(raw_dir, tmp_path):
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    make_dataset.main(raw_dir, interim)
    build_features.main(interim, processed)

    train_interim = load_split("train", interim)
    train_processed = load_split("train", processed)
    assert len(train_interim) == len(train_processed) == 600
    assert not set(ENGINEERED_FEATURES) & set(train_interim.columns)
    assert set(ENGINEERED_FEATURES) <= set(train_processed.columns)
    assert len(load_split("test", processed)) == 300


def test_validate_rejects_bad_target(raw_dir):
    df = load_raw("train", raw_dir)
    df.loc[0, "income"] = "beaucoup"
    with pytest.raises(ValueError, match="cible"):
        make_dataset.validate(df, "train")


def test_missing_interim_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_dataset"):
        build_features.main(tmp_path / "vide", tmp_path / "out")


def test_train_then_evaluate(raw_dir, tmp_path):
    """Jobs 4 et 5 de bout en bout, sorties redirigées vers un dossier temporaire."""
    processed = tmp_path / "processed"
    make_dataset.main(raw_dir, tmp_path / "interim")
    build_features.main(tmp_path / "interim", processed)

    models_dir, reports = tmp_path / "models", tmp_path / "reports"
    dirs = {"models_dir": models_dir, "reports_dir": reports}

    meta = train.main(fast=True, use_mlflow=False, data_dir=processed, **dirs)
    assert (models_dir / "model.joblib").exists()
    assert 0 < meta["seuil"] < 1
    assert len(meta["candidats"]) == 4

    summary = evaluate.main(
        use_mlflow=False,
        data_dir=processed,
        n_repeats=1,
        **dirs,
    )
    assert 0 <= summary["test"]["seuil_optimal"]["roc_auc"] <= 1
    assert (reports / "fairness_sex.csv").exists()
    assert (reports / "figures" / "roc_curves.png").exists()
    all_models = pd.read_csv(reports / "test_metrics_all_models.csv", index_col=0)
    assert len(all_models) == 4
    assert json.loads((reports / "summary.json").read_text(encoding="utf-8"))["modele"] == meta["modele"]
    # Importance par permutation : seulement les colonnes lues par le modèle.
    importances = pd.read_csv(reports / "permutation_importance.csv")
    assert "fnlwgt" not in set(importances["variable"])


def test_evaluate_without_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="train"):
        evaluate.main(use_mlflow=False, models_dir=tmp_path / "vide")


def test_fast_mode_writes_to_separate_folders():
    """--fast ne doit pas écraser models/ et reports/ : sorties dans les sous-dossiers fast/."""
    from src.config import MODELS_DIR, MODELS_FAST_DIR, REPORTS_DIR, REPORTS_FAST_DIR

    assert MODELS_FAST_DIR.parent == MODELS_DIR and MODELS_FAST_DIR != MODELS_DIR
    assert REPORTS_FAST_DIR.parent == REPORTS_DIR and REPORTS_FAST_DIR != REPORTS_DIR
    with pytest.raises(FileNotFoundError, match="train --fast"):
        evaluate.main(use_mlflow=False, fast=True, models_dir=MODELS_FAST_DIR / "inexistant")


def test_tracker_unknown_run_opens_new_run(tmp_path, capsys):
    """Run MLflow introuvable (ex. mlflow.db supprimée) : avertissement et nouveau run."""
    mlflow = pytest.importorskip("mlflow")
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    try:
        tracker = tracking.Tracker(True)
        with tracker.run("evaluation", run_id="0123456789abcdef0123456789abcdef"):
            assert tracker.run_id != "0123456789abcdef0123456789abcdef"
        assert "introuvable" in capsys.readouterr().out
    finally:
        mlflow.set_tracking_uri(previous_uri)
