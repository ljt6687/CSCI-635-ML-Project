# Code guide

Run project commands from the repository root. Install the project with `uv sync --locked --all-extras` before opening the notebooks. The package source lives under `code/src/`; `pyproject.toml` configures this location.

| Directory | Purpose |
| --- | --- |
| `notebooks/` | Executed experiments and the common model comparison |
| `src/csci_635_ml_project/` | Immutable data conversion, training orchestration and common detection evaluation |
| `src/repair_splits.py` | Earlier split-repair helpers |
| `scripts/` | Dataset acquisition-manifest, audit, review, export and bounded smoke commands |
| `tests/` | Fixture-based unit tests and notebook checks |
| `presentation/` | Slide and figure authoring code, separate from ML training |

## Main experiments

- `notebooks/squirrel_detection_rfdetr_medium_v2.ipynb`: final multiclass RF-DETR workflow.
- `notebooks/squirrel_detection_yolo26_medium_v2.ipynb`: YOLO26, primary and secondary heads.
- `notebooks/squirrel_detection_yolov5_medium_v2.ipynb`: original YOLOv5 baseline.
- `notebooks/squirrel_detection_model_comparison_v2.ipynb`: completed-run comparison, with identity and protocol checks.

The notebook `squirrel_detection_rfdetr_medium.ipynb` is the earlier single-class workflow. `Squirrel_Detection_YOLOv5.ipynb` is a separate Colab workflow with `/content/drive` paths; it does not define the primary three-model comparison. Saved notebook outputs are retained as historical execution records, including original machine paths. Current setup commands use the new directory layout.

## Tests

```sh
uv run --all-extras python code/run_tests.py
```

The runner inserts this checkout's code into the Python path, including for subprocess tests. It uses fixtures and does not start model training or download datasets. A separate integration-test class for the earlier `squirrel-v2-clean` export skips when that optional dataset is absent. Running notebook training cells or `code/scripts/smoke_yolo_baselines.py` is a separate operation and can require a GPU and downloads.

Dataset audit/export commands retain their outputs under ignored root-level `output/` and `data/` paths. Moving the scripts does not change their source data or experiment settings. Use `--help` to inspect individual commands before invoking an export or a training smoke run.
