# CEM-Qwen REIMS Pipeline

This repository contains the implementation of **Agent-Guided Relational Concept Discovery**, an interpretable framework for surgical margin assessment using mass spectrometry. The method learns clinically meaningful spectral concepts and integrates reasoning-agent feedback, metabolic database information, and knowledge graph relationships to guide tissue classification. By linking model predictions to relevant *m/z* regions, metabolites, and biological pathways, the framework aims to improve both diagnostic performance and the interpretability of intraoperative cancer detection.


## Repository layout

- `train.py` — main training entry point. Discovers discriminative m/z ranges, trains the CEM, requests Qwen interpretations, and optionally updates the knowledge graph.
- `ramp_db.py` — schema-tolerant SQLite client for querying RaMP by m/z range.
- `ramp.py` — compact RaMP query interface used by training.
- `kg_utils.py` — persistent knowledge graph creation, update, export, and neighborhood queries.
- `requirements.txt` — Python dependencies.

Generated datasets, checkpoints, RaMP databases, concept outputs, and graph exports are intentionally excluded from version control.

## Setup

Use Python 3.10 or newer and create an isolated environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build when training on an NVIDIA GPU. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for the command matching your CUDA version.

## Input data

`--emb_dataset_path` must point to an `.npz` file containing:

- `emb_train`, `y_train`
- `emb_val`, `y_val`
- `emb_test`, `y_test`

When Qwen concept updates are enabled, provide `--raw_dataset_path` with `X_train` and `y_train`. The spectral bins are mapped to m/z values using `--mz_min` and `--mz_bin`.

Labels greater than `1` are converted to `0` by the existing pipeline, preserving its original binary-class behavior.

## Training

Minimal run without RaMP:

```bash
python train.py \
  --emb_dataset_path data/embeddings.npz \
  --use_concepts 0 \
  --output_model_path outputs/cem_model.pt
```

Run with RaMP annotations, guideline matching, and knowledge-graph exports:

```bash
python train.py \
  --emb_dataset_path data/embeddings.npz \
  --raw_dataset_path data/raw_spectra.npz \
  --ramp_db_path data/RaMP.sqlite \
  --guidelines_json_path data/guidelines.json \
  --literature_excel_path data/literature.xlsx \
  --concept_output_dir outputs/concepts \
  --kg_graphml_path outputs/kg/kg.graphml \
  --kg_json_path outputs/kg/kg.json \
  --kg_html_path outputs/kg/kg.html \
  --output_model_path outputs/cem_qwen_model.pt
```

Use `python train.py --help` to see all tuning parameters. Set `--kg_enable 0` to skip graph updates, or pass an empty `--kg_html_path` to skip the optional interactive HTML export.

## RaMP query utility

You can inspect a single m/z interval independently of training:

```bash
python ramp_db.py --db data/RaMP.sqlite --mz_min 700 --mz_max 701 --mode negative --adducts "[M-H]-" --out results/ramp_query.json
```

## Outputs

- Model checkpoint: value of `--output_model_path`
- Concept metadata: value of `--concept_metadata_path`
- Per-concept JSON files: value of `--concept_output_dir`
- Knowledge graph: GraphML, node-link JSON, and optionally HTML values configured with `--kg_*_path`

## Notes

The Qwen model is loaded from Hugging Face using `--model_id` (default: `Qwen/Qwen2.5-7B-Instruct`). Downloading gated or private models may require prior Hugging Face authentication. RaMP SQLite data, patient data, and trained model weights should remain local unless they are explicitly approved for sharing.