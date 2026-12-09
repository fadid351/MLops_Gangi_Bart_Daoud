.PHONY: install data dataset features train train-fast evaluate pipeline pipeline-fast mlflow-ui serve test lint clean

# Pipeline de jobs : chaque étape lit la sortie de la précédente et peut être relancée seule.
#   data      : UCI              -> data/raw/
#   dataset   : data/raw/        -> data/interim/    (nettoyage + contrôles qualité)
#   features  : data/interim/    -> data/processed/  (feature engineering)
#   train     : processed/train  -> models/          (validation croisée, tuning, seuil)
#   evaluate  : models/ + test   -> reports/         (métriques, équité, figures)

install:
	pip install -r requirements.txt

data:
	python scripts/download_data.py

dataset:
	python -m src.data.make_dataset

features:
	python -m src.features.build_features

train:
	python -m src.models.train

train-fast:
	python -m src.models.train --fast

evaluate:
	python -m src.models.evaluate

pipeline: data dataset features train evaluate

pipeline-fast: data dataset features train-fast
	python -m src.models.evaluate --fast

mlflow-ui:
	mlflow ui --port 5000

serve:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check .

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
