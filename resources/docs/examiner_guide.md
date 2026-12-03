# Examiner guide

This is the starting point for assessing the final project. The repository follows the instructor's three required top-level directories. Run all commands below from the repository root.

## Suggested reading order

1. Open the [final presentation](../presentation/squirrel_final_presentation_rit.pptx) for the problem, methods, findings and limitations. The main talk is slides 1–19; hidden backup slides 20–27 cover architectures, settings, epochs, additional matrices, dataset preparation/distributions and split QA. See the [backup index](../presentation/README.md#backup-slide-index).
2. Read the [held-out report](../reports/final_held_out_test_report.md) for the complete three-model comparison, class-level results and error breakdown.
3. Use the [experimental evidence index](../reports/experiments/README.md) to inspect original metrics, F1/PR curves, confusion matrices, training histories and benchmark protocols.
4. Inspect the [code guide](../../code/README.md), final experiment notebooks and common metric implementation.
5. Follow the [data guide](../../data/README.md) and [reproduction guide](reproducibility.md) if executing the experiments.

Steps 1–4 do not require downloading the dataset or starting a training run.

## Rubric-to-artifact map

| Instructor requirement | Evidence in the repository |
| --- | --- |
| `code/`: scripts, notebooks, implementations | `code/scripts/`, `code/notebooks/`, `code/src/`, `code/tests/` |
| `resources/`: sources, notes and final slides | [References](../references.md), [documentation](reproducibility.md), [current slides](../presentation/squirrel_final_presentation_rit.pptx) |
| `data/`: data and pretrained-model setup | [Download guide](../../data/README.md), [identity manifest](../../data/dataset_manifest.json), [artifact registry](../../data/artifacts.json) |
| Project title, abstract, developers, run guide | [Root README](../../README.md) |
| Dependency list | [requirements.txt](../../requirements.txt), [pyproject.toml](../../pyproject.toml), [lockfile](../../uv.lock) |
| Preprocessing, cleaning, split design | Audit/export scripts and [workflow reference](workflows.md) |
| Modeling and model selection | RF-DETR/YOLO notebooks, saved configurations and frozen thresholds |
| Training/test evaluation and analysis | [Report](../reports/final_held_out_test_report.md), original histories and metrics |
| Visible group contributions | Existing Git author/merge history and the team listed in the root README |

The [supplied project guideline](../guidelines/project_guidelines.pdf) asks for both traditional and neural models. The completed comparison evaluates three neural detectors. That traditional-model requirement is an acknowledged scope gap, not something this reorganization resolves. A separate classical classification baseline is listed as future work in the presentation.

## Where the final implementation lives

| File or directory | Role |
| --- | --- |
| [RF-DETR v2 notebook](../../code/notebooks/squirrel_detection_rfdetr_medium_v2.ipynb) | Audited multiclass training and evaluation |
| [YOLO26 v2 notebook](../../code/notebooks/squirrel_detection_yolo26_medium_v2.ipynb) | YOLO26 primary and NMS-free heads |
| [YOLOv5 v2 notebook](../../code/notebooks/squirrel_detection_yolov5_medium_v2.ipynb) | Pinned original YOLOv5 implementation |
| [Comparison notebook](../../code/notebooks/squirrel_detection_model_comparison_v2.ipynb) | Compatible-run checks and model comparison |
| [baseline_data.py](../../code/src/csci_635_ml_project/baseline_data.py) | Immutable COCO-to-YOLO conversion and identity checks |
| [baseline_reports.py](../../code/src/csci_635_ml_project/baseline_reports.py) | Shared COCO and operating-point evaluation |
| [Audit script](../../code/scripts/audit_squirrel_v2_purity.py) | Source quality and duplication checks |
| [Audited exporter](../../code/scripts/export_squirrel_v2_audited_coco.py) | Reviewed, immutable COCO export |

## Verification levels

| Command/action | What it establishes | Additional inputs |
| --- | --- | --- |
| `python3 code/scripts/check_submission.py` | Layout, links, syntax, saved-report agreement and SHA-256 integrity | Python standard library |
| `uv run --all-extras python code/run_tests.py` | Fixture tests for data/evaluation/workflow contracts | Installed project environment |
| `python3 code/scripts/check_submission.py --dataset data/squirrel-v2-audited-coco` | Annotation hashes, counts, manifest identity and class mapping | Downloaded audited dataset |
| Run experiment notebooks | A new training/evaluation experiment | Dataset, dependencies, GPU and compute time |
| Recompute exact archived scores | Re-evaluation of original model predictions/checkpoints | Original external run artifacts |

The checker does not establish new model accuracy. Saved-report consistency is distinct from the historical raw-prediction recomputation described in the report. The actual cleanup validation scope is recorded in [submission_validation.md](submission_validation.md).

## Historical material

The earlier single-class RF-DETR notebook and the separate Colab notebook are retained with their original outputs. Their paths and protocols differ from the final three-model comparison. The first slide draft is under `resources/presentation/archive/`; the current deck is linked above. The historical paper draft is not bundled and should not be mistaken for a revised final manuscript. [Manuscript status](../paper/README.md) explains the source-description correction.

The cleanup history is intentionally staged. Inspect it with `git log --oneline` and individual changes with `git show <commit>`. The reorganization preserves prior contributor commits and notebook contents.
