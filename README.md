# Squirrel detection and species classification

Final project for **CISC 635: Introduction to Machine Learning**, Rochester Institute of Technology.

## Abstract

We compare RF-DETR Medium, YOLO26 Medium, and original YOLOv5 Medium on a reviewed dataset of 8,554 images and 9,109 bounding boxes covering ten squirrel species and a generic squirrel category. The models share an audited train/validation/test partition and a common final evaluator. RF-DETR achieved the highest held-out COCO mAP50–95, 66.11%, followed by YOLO26 at 53.13% and YOLOv5 at 50.39%. This is a one-seed comparison of model-specific training configurations. Missed detections remain a substantial limitation, and individual re-identification is future work.

## Team

| Developer | RIT username |
| --- | --- |
| Sunil Shrestha | ss3813 |
| Md Abu Bakar Siddique | ms7607 |
| Lorenzo Tantalo | ljt6687 |

## For the examiner

Start with the [examiner guide](resources/docs/examiner_guide.md). The results and presentation can be reviewed without downloading the dataset or running training.

| What to inspect | Where to find it |
| --- | --- |
| Final presentation | [RIT-themed deck: 19 main + 8 backup slides](resources/presentation/squirrel_final_presentation_rit.pptx) |
| Final experimental report | [Held-out comparison](resources/reports/final_held_out_test_report.md) |
| Original metrics, curves and training histories | [Experiment evidence index](resources/reports/experiments/README.md) |
| Experiment outputs and best model weights | [Experiment outputs and downloads](#experiment-outputs-and-downloads) |
| Full-precision comparison data | [Verification snapshot](resources/reports/final_held_out_test_metrics.json) |
| Implementations and notebooks | [Code guide](code/README.md) |
| Dataset access and identity | [Data guide](data/README.md) |
| Environment and reproduction commands | [Reproduction guide](resources/docs/reproducibility.md) |
| Instructor's requirements | [Project guideline](resources/guidelines/project_guidelines.pdf) and [presentation rubric](resources/guidelines/presentation_guidelines.png) |
| Lorenzo's Implementation & Work | [Lorenzo's Implementation](lorenzo-implementation) |

## Required repository structure

```text
code/                       Scripts, package source, notebooks and tests
  notebooks/                Three-model experiments, comparison and older workflows
  src/csci_635_ml_project/   Data conversion, training orchestration and evaluation
  scripts/                  Data audit/review/export and verification commands
  tests/                    Unit tests and notebook checks
  presentation/             Slide/figure authoring code
resources/                  Presentation, references, documentation and reports
  presentation/             Current final slides, figures, credits and fonts
  reports/                  Comparison report and curated original evidence
  docs/                     Examiner, reproduction, workflow and validation guides
  guidelines/               Supplied instructor requirements
  paper/                    Historical manuscript status
  references.md             Model, dataset and evaluation references
data/                       Download instructions and small identity manifests
experiments/                Per-model reports, evaluation outputs and weight download links
README.md                   Project overview, team and entry points
requirements.txt            Exported dependency versions, including optional extras
pyproject.toml              Python package/dependency configuration
uv.lock                     Locked environment
```

Large datasets, downloaded weights, credentials and generated run directories are ignored by Git. `data/` contains their setup instructions and identity metadata rather than multi-gigabyte binaries.

## Experiment outputs and downloads

The [`experiments/`](experiments/) folder contains saved training plots, validation and test metrics, predictions, and HTML reports for the three models. Each `weights/best.md` page is tracked in Git and contains a Google Drive download link for the model's best checkpoint, along with its usage disclaimer. Git tracks the Markdown pages, and Google Drive hosts the checkpoint files.

| Model | Experiment report | Best model weights |
| --- | --- | --- |
| RF-DETR Medium | [Report](experiments/refdetr/report.html) | [Download page](experiments/refdetr/weights/best.md) |
| YOLO26 Medium | [Report](experiments/yolo26/report.html) | [Download page](experiments/yolo26/weights/best.md) |
| Original YOLOv5 Medium | [Report](experiments/yolov5/report.html) | [Download page](experiments/yolov5/weights/best.md) |

## Quick verification without a dataset

The submission checker uses only Python's standard library:

```sh
python3 code/scripts/check_submission.py
```

It checks the submitted structure, local documentation links, notebook syntax/format, reported counts, evidence hashes and excluded large artifacts. This verifies repository contents rather than model accuracy from new inference.

For the full fixture-based test suite, install the environment first:

```sh
uv sync --locked --all-extras
uv run --all-extras python code/run_tests.py
```

Use Python 3.13. These tests do not train models or download the dataset. The integration-test class for the earlier raw `squirrel-v2-clean` export skips when that optional data is absent. See [the validation record](resources/docs/submission_validation.md) for the actual checks performed.

## Run the final experiments

1. Follow [data/README.md](data/README.md) to obtain and verify the audited COCO archive.
2. Run `uv sync --locked --all-extras` from the repository root.
3. Start Jupyter with `uv run --all-extras jupyter lab` and select the project environment.
4. Open and run these notebooks in order, reviewing their configuration and GPU probes before training:

| Notebook | Purpose |
| --- | --- |
| [RF-DETR multiclass](code/notebooks/squirrel_detection_rfdetr_medium_v2.ipynb) | RF-DETR training and evaluation |
| [YOLO26 multiclass](code/notebooks/squirrel_detection_yolo26_medium_v2.ipynb) | Primary and secondary YOLO26 heads |
| [Original YOLOv5 multiclass](code/notebooks/squirrel_detection_yolov5_medium_v2.ipynb) | Pinned original YOLOv5 baseline |
| [Model comparison](code/notebooks/squirrel_detection_model_comparison_v2.ipynb) | Compare compatible completed runs |

Full training requires substantial GPU compute. The archived runs used an NVIDIA GeForce RTX 5060 Ti and completed 50, 140 and 177 epochs respectively. Retraining is a new experiment and may differ across environments. Exact recomputation of the archived scores additionally requires the original external checkpoints and predictions, identified in [data/artifacts.json](data/artifacts.json).

The [detailed workflow reference](resources/docs/workflows.md) documents audit/export, resuming runs, optional tracking and the earlier single-class experiment. The separate Colab notebook is preserved under `code/notebooks/` and is not the source of the primary three-model comparison.

## Interpretation and remaining work

Checkpoint/threshold selection uses validation data, while final scores use the held-out test set. The model configurations differ in input size, sampling, optimization and duration, so the ranking does not isolate architecture effects. The saved RF-DETR and YOLO timing protocols also differ. The project guideline asks for traditional and neural models; the completed comparison contains three neural detectors, and the traditional-model component remains outstanding. The [report](resources/reports/final_held_out_test_report.md) records these limits and further error analysis.
