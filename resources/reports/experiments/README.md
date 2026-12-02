# Archived experiment evidence

This bundle contains selected original reports from the completed experiments, copied on December 2, 2026. It includes metrics, confusion matrices, confidence/PR curves, training histories, configuration, dataset manifests and benchmark records. It contains no model checkpoints, raw prediction arrays, full datasets or image galleries.

## Start with the common evaluation

The [comparison report](../final_held_out_test_report.md) and [full-precision snapshot](../final_held_out_test_metrics.json) are the primary results. Native training losses and native validation AP can differ in implementation across model families; compare the final shared evaluator's scores. Frozen confidence thresholds were selected using validation, not the held-out test set.

| Model | Test metrics | Validation metrics | Training history | Training curves |
| --- | --- | --- | --- | --- |
| RF-DETR Medium | [JSON](rfdetr/reports/test/metrics.json) | [JSON](rfdetr/reports/valid/metrics.json) | [CSV](rfdetr/reports/training_history.csv) | [Plot](rfdetr/reports/training_validation_metrics.png) |
| YOLO26 Medium, primary accuracy head | [JSON](yolo26/reports/test/metrics.json) | [JSON](yolo26/reports/valid/metrics.json) | [CSV](yolo26/reports/training_history.csv) | [Plot](yolo26/reports/validation_metrics.png) |
| Original YOLOv5 Medium | [JSON](yolov5/reports/test/metrics.json) | [JSON](yolov5/reports/valid/metrics.json) | [CSV](yolov5/reports/training_history.csv) | [Plot](yolov5/reports/validation_metrics.png) |
| YOLO26 secondary NMS-free head | [JSON](yolo26/reports/end2end/test/metrics.json) | [JSON](yolo26/reports/end2end/valid/metrics.json) | Same checkpoint as primary head | Separate threshold |

Each model directory contains the original configuration, dataset manifest, completion record and frozen-threshold record. The older RF-DETR report lacks a native per-class CSV; the common derived per-class values and confusion counts are in the verification snapshot.

## Plots and class-level results

- RF-DETR: [test confusion matrix](rfdetr/reports/test/multiclass_confusion_matrix.png), [validation confidence curves](rfdetr/reports/valid/precision_recall_f1_confidence.png), [training losses](rfdetr/reports/training_losses.png).
- YOLO26: [test confusion matrix](yolo26/reports/test/confusion_counts.png), [per-class metrics](yolo26/reports/test/per_class_metrics.csv), [validation confidence curves](yolo26/reports/valid/confidence_curves.png), [training losses](yolo26/reports/training_validation_losses.png).
- YOLOv5: [test confusion matrix](yolov5/reports/test/confusion_counts.png), [per-class metrics](yolov5/reports/test/per_class_metrics.csv), [validation confidence curves](yolov5/reports/valid/confidence_curves.png), [training losses](yolov5/reports/training_validation_losses.png).

Some archived JSON records include original machine paths. They are historical artifact identifiers, not instructions to use those paths on another machine. The links in this index point to files included in Git.

## Provenance and verification

[manifest.json](manifest.json) records the relative original path, byte count and SHA-256 for every copied file, along with the dataset fingerprint and source run identifiers. The curator checks all saved test COCO/operating values against the verification snapshot within 1e-9 and checks the shared dataset identity fields before copying. That comparison verifies agreement among saved reports. It does not rerun inference or recompute metrics from raw predictions.

To check the files in a fresh clone:

```sh
python3 code/scripts/check_submission.py
```

To regenerate this exact bundle from the original external artifacts, use:

```sh
python3 code/scripts/curate_experiment_reports.py --artifact-root /path/to/original/project
```

The curator refuses to replace changed evidence. For a different experiment or changed source report, choose a new destination and document its identity.

## Timing limits

The saved YOLO26/YOLOv5 CPU and GPU benchmarks use a common protocol and can be compared within that protocol. RF-DETR's archived timing uses different controls and does not establish a fair three-model speed ranking. All training time/resource values are measurements from the original runs, not new measurements made during this repository cleanup.
