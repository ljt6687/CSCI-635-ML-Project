# Reproducing and reviewing the project

Run commands from the repository root. Reading saved results, verifying their integrity, retraining, and recomputing metrics from raw predictions are different operations.

## Review the submitted results

No dataset or GPU is needed to read the [final report](../reports/final_held_out_test_report.md), [experiment evidence](../reports/experiments/README.md), [metrics snapshot](../reports/final_held_out_test_metrics.json) or [presentation](../presentation/squirrel_final_presentation_rit.pptx).

```sh
python3 code/scripts/check_submission.py
```

This checks local structure, documentation links, notebook syntax/format and the hashes/consistency of saved evidence. It does not perform new inference.

## Install the experiment environment

The project uses Python 3.13 and a `uv.lock` file. Install `uv`, then:

```sh
uv sync --locked --all-extras
uv run --all-extras python code/run_tests.py
uv run --all-extras jupyter lab
```

Select the project's `.venv` kernel. Re-run `uv sync` after moving to the new layout because package source now lives under `code/src/`. A CUDA-capable NVIDIA GPU is needed for the documented full training workflows; fixture tests and reading reports do not require it. The recorded hardware was an RTX 5060 Ti. GPU drivers are external system requirements.

If using pip instead of uv, create a Python 3.13 virtual environment, install `requirements.txt`, then install this project with `pip install --no-deps -e .`. The requirements file contains the locked dependency export, not the project package itself. Regenerate it with:

```sh
uv export --locked --all-extras --no-hashes --no-emit-project --no-header --output-file requirements.txt
```

`.env.example` lists optional service credentials. The final audited dataset can be downloaded separately without Roboflow credentials. ClearML tracking is optional where the notebook configuration allows it; leave tracking disabled when those credentials are unavailable. Never put credentials in notebook cells or commit `.env` files.

## Prepare the data

Follow [the data guide](../../data/README.md). Verify the archive SHA-256, extract it under `data/`, and run the dataset checks before opening training cells. The tracked [identity manifest](../../data/dataset_manifest.json) records categories, split counts and annotation hashes.

The three baselines use the same immutable COCO export. YOLO conversion preserves split membership, image bytes, categories and annotations while mapping COCO IDs 1–11 to YOLO IDs 0–10. The notebooks validate the data and stop on incompatible manifests or changed pixels rather than silently changing the split.

## Train and evaluate

1. Open `code/notebooks/squirrel_detection_rfdetr_medium_v2.ipynb`.
2. Review configuration, data checks and the GPU memory probe before starting the 50-epoch training cell.
3. Complete `code/notebooks/squirrel_detection_yolo26_medium_v2.ipynb` and `code/notebooks/squirrel_detection_yolov5_medium_v2.ipynb` similarly. Each permits up to 200 epochs with early stopping.
4. Run `code/notebooks/squirrel_detection_model_comparison_v2.ipynb` once compatible completed runs exist.

The archived experiments completed 50/140/177 epochs and used seed 42. RF-DETR used 576-pixel input and class-aware sampling. YOLO used 640 pixels and natural sampling. Native optimization, augmentation and checkpoint criteria differ. Use the shared final evaluator for comparison.

Model checkpoints and confidence thresholds are chosen on validation data before test evaluation. Training writes timestamped ignored run directories under `output/`, `output_yolo26/` and `output_yolov5/`. Resume from a compatible full-state checkpoint as described in [the detailed workflow reference](workflows.md). A best-weight inference export is not necessarily a full training-state checkpoint.

## Exact archived-score recomputation

The tracked reports agree with the comparison snapshot within 1e-9. That saved-data consistency check does not recompute scores from raw predictions. The report records an earlier full recomputation and its tolerance.

Repeating that full recomputation needs the original dataset, per-image predictions, checkpoints and run manifests. Use the [artifact registry](../../data/artifacts.json) to download the dataset and checkpoints and verify their SHA-256 hashes. Use the saved [experiment outputs](../../README.md#experiment-outputs-and-downloads) for the published predictions and request any remaining original run files from the project owner. The curated report files can then be regenerated with:

```sh
python3 code/scripts/curate_experiment_reports.py --artifact-root /path/to/original/project
```

The curator copies a defined set of small reports and checks their metrics/dataset identity. It does not train, infer or tune a threshold. The [evidence manifest](../reports/experiments/manifest.json) preserves original relative source paths and hashes. Historical absolute paths inside copied original records describe their source machine and are not required destination paths.

## Earlier and optional workflows

The earlier one-class RF-DETR notebook and the separate Colab YOLOv5 notebook remain under `code/notebooks/`. The Colab notebook uses `/content/drive` paths and is not a local equivalent of the final original-YOLOv5 comparison. The raw-data audit needs inputs and reviewed decisions that are not supplied by the audited download. See [workflows.md](workflows.md) for these distinctions.

Presentation authoring uses Codex's Artifact Tool runtime separately from the ML environment. Its source is under `code/presentation/`, and the [presentation guide](../presentation/README.md) records fonts, figure sources and licenses.
