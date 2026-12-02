# Dataset and reproduction guide

Run commands from the repository root. The tracked [result report](../reports/final_held_out_test_report.md) and [metric snapshot](../reports/final_held_out_test_metrics.json) contain the reported results. Training, evaluation, and exact verification are separate operations; downloading the dataset alone does not reproduce the archived scores.

## Environment

The experiments used Python 3.13, a CUDA-capable NVIDIA GPU (RTX 5060 Ti for the reported runs), and the lockfile. Install `uv`, then run:

```sh
uv sync --locked --all-extras
uv run --all-extras jupyter lab
```

Use the project virtual environment as the Jupyter kernel. `requirements.txt` is an export of the lockfile including all optional dependencies; regenerate it with `uv export --locked --all-extras --no-hashes --no-emit-project --no-header --output-file requirements.txt`. GPU drivers, external model weights, the pinned YOLOv5 repository, and optional service credentials are not included in that file. `uv sync` is the preferred setup. First runs can require network access and significant storage and compute.

## Download the audited data

The shared COCO archive was published at [Google Drive](https://drive.google.com/file/d/1WWIY89soGJR2hDTC6zQyS0NiTU_e5AgV/view?usp=sharing); access and availability depend on the owner. It is approximately 2.9 GiB. The local archive used in this project had SHA-256 `9f0c1839e2d0a5103698615af431677b320f3e2007ec1e5e549b0c423f8ca66a`. Confirm the hash before extraction:

```sh
mkdir -p data
uv run --with gdown gdown 'https://drive.google.com/uc?id=1WWIY89soGJR2hDTC6zQyS0NiTU_e5AgV' -O data/squirrel-v2-audited-coco.zip
sha256sum data/squirrel-v2-audited-coco.zip
unzip -q data/squirrel-v2-audited-coco.zip -d data/
```

If download access fails, obtain the same archive from its owner. Check for `data/squirrel-v2-audited-coco/.complete.json` and `train`, `valid`, and `test` annotation files. Counts are 5,988/1,282/1,284 images and 6,379/1,350/1,380 boxes. The notebook and export code enforce more extensive identity checks. The archive is not tracked in Git. Preserve any image-specific license and attribution requirements from iNaturalist and the source dataset.

The raw-source audit is a different workflow. It requires the original `data/squirrel-v2-clean` and reviewed audit decisions under `output/v2_annotation/audit_v2/`, which are not included in the repository. Do not claim the published export can be rebuilt solely from this checkout. See the audit and export commands in the root README and inspect their `--help` options before running them.

## Re-run experiments

Open the following notebooks from Jupyter and run cells in order, reviewing configuration and GPU probes before training:

1. `code/notebooks/squirrel_detection_rfdetr_medium_v2.ipynb`
2. `code/notebooks/squirrel_detection_yolo26_medium_v2.ipynb`
3. `code/notebooks/squirrel_detection_yolov5_medium_v2.ipynb`
4. `code/notebooks/squirrel_detection_model_comparison_v2.ipynb` after compatible runs exist.

Training is expensive: the saved experiments completed 50, 140, and 177 epochs respectively. Generated output and checkpoints are ignored by Git. Re-running is a new experiment and may differ across environments or hardware. Validation selects the checkpoints and confidence thresholds; the held-out test set is reserved for final evaluation. See the result report for run identifiers, checkpoint SHA-256 values, dataset fingerprint, settings, and per-model selection criteria.

## Reproduce the archived scores

Exact recomputation requires the original ignored run directories, best checkpoints, predictions, dataset, and manifests identified in the report. These files are not supplied by this Git checkout; obtain them from the project owner and verify their hashes. The checked-in JSON is a results snapshot, not a substitute for those source artifacts. Report source links name paths in the original author's checkout and may need adjustment on another machine. The original archive was verified against the saved scores; no new end-to-end run was performed as part of this documentation update.
