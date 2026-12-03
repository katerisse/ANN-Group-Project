PYTHON ?= .venv/bin/python
PIP ?= $(PYTHON) -m pip
DATA_CONFIG ?= configs/data.toml
BASE_CONFIG ?= configs/base.toml

.PHONY: setup test manifest embed train evaluate aggregate ghost clean

setup:
	$(PIP) install -r requirements.txt

test:
	$(PYTHON) -m pytest

manifest:
	$(PYTHON) scripts/build_imagenet_manifest.py --config $(DATA_CONFIG)

embed:
	$(PYTHON) scripts/extract_embeddings.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG)

train:
	$(PYTHON) scripts/train_clip.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG)

evaluate:
	$(PYTHON) scripts/evaluate_clip.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG)

aggregate:
	$(PYTHON) scripts/aggregate.py --input-glob 'results/tables/main_seed*.csv' --output results/tables/main.csv

# Cheap end-to-end smoke run on a few real ImageNet classes with random weights.
ghost:
	$(PYTHON) scripts/build_imagenet_manifest.py --config $(DATA_CONFIG) --ghost --allow-shortfall --output data/manifests/ghost.csv
	$(PYTHON) scripts/extract_embeddings.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG) --manifest data/manifests/ghost.csv --output artifacts/embeddings/ghost.npz --random-init --limit 256
	$(PYTHON) scripts/train_clip.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG) --manifest data/manifests/ghost.csv --embeddings artifacts/embeddings/ghost.npz --output artifacts/checkpoints/ghost.pt --probes artifacts/checkpoints/ghost_probes.joblib --random-init --steps 5 --batch-size 8
	$(PYTHON) scripts/evaluate_clip.py --data-config $(DATA_CONFIG) --base-config $(BASE_CONFIG) --manifest data/manifests/ghost.csv --embeddings artifacts/embeddings/ghost.npz --checkpoint artifacts/checkpoints/ghost.pt --probes artifacts/checkpoints/ghost_probes.joblib --output results/tables/main_ghost.csv --random-init --bootstrap-samples 20

clean:
	rm -rf artifacts/embeddings artifacts/checkpoints results/tables/main_seed*.csv results/tables/*_resources.csv
