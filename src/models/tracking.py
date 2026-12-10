"""Suivi des expériences MLflow, partagé par les jobs train et evaluate.

MLflow est optionnel : si la bibliothèque est absente ou désactivée (--no-mlflow),
toutes les méthodes ne font rien et les jobs tournent quand même.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre graphique : on enregistre les figures
import matplotlib.pyplot as plt  # noqa: E402

from src.config import FIGURES_DIR, MLFLOW_EXPERIMENT  # noqa: E402

try:
    import mlflow
    import mlflow.sklearn
except ImportError:  # MLflow est optionnel : les scripts fonctionnent sans
    mlflow = None


class Tracker:
    """Petite surcouche de MLflow qui ne fait rien si MLflow est absent ou désactivé."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and mlflow is not None
        if enabled and mlflow is None:
            print("MLflow non installé : pas de suivi des expériences (pip install mlflow).")
        if self.enabled:
            mlflow.set_experiment(MLFLOW_EXPERIMENT)

    def run(self, name: str | None = None, nested: bool = False, run_id: str | None = None):
        """Ouvre un run (nouveau, imbriqué, ou existant si run_id est donné).

        Si le run demandé n'existe plus (base MLflow supprimée ou autre machine),
        on affiche un avertissement et on ouvre un nouveau run nommé `name`.
        """
        if not self.enabled:
            return nullcontext()
        if run_id:
            try:
                mlflow.get_run(run_id)
                return mlflow.start_run(run_id=run_id)
            except mlflow.exceptions.MlflowException:
                print(f"Avertissement : run MLflow {run_id} introuvable, nouveau run {name!r}.")
        return mlflow.start_run(run_name=name, nested=nested)

    @property
    def run_id(self) -> str | None:
        """Identifiant du run actif (enregistré dans model_meta.json pour le job evaluate)."""
        if self.enabled and mlflow.active_run():
            return mlflow.active_run().info.run_id
        return None

    def log(self, params: dict | None = None, metrics: dict | None = None, tags: dict | None = None):
        if not self.enabled:
            return
        if params:
            mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
        if metrics:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        if tags:
            mlflow.set_tags(tags)

    def artifact(self, path: Path | str):
        if self.enabled:
            mlflow.log_artifact(str(path))

    def model(self, model, fallback_path: Path | str, name: str = "model"):
        if not self.enabled:
            return
        try:
            mlflow.sklearn.log_model(model, name=name, serialization_format="cloudpickle")
        except Exception as e:  # selon la version de MLflow
            print(f"Modèle non enregistré par MLflow ({type(e).__name__}) : ajout du fichier joblib.")
            mlflow.log_artifact(str(fallback_path))


def save_figure(
    draw, filename: str, tracker: Tracker, figures_dir: Path | str = FIGURES_DIR, figsize=(9, 6)
) -> Path:
    """Dessine avec `draw(ax)`, enregistre dans `figures_dir` (reports/figures/) et envoie à MLflow."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    draw(ax)
    fig.tight_layout()
    path = figures_dir / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    tracker.artifact(path)
    return path
