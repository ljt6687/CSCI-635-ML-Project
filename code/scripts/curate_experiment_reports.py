"""Copy a small, traceable evidence bundle from completed experiment runs.

No training/inference is performed. Raw predictions, weights, image galleries,
logs and service credentials are excluded by the explicit filename allowlist.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    'rfdetr': 'output/runs/20260926T153802Z-v2-f35e9e',
    'yolo26': 'output_yolo26/runs/20260928T202126Z-e14d4f',
    'yolov5': 'output_yolov5/runs/20260929T154035Z-d7f2b6',
}
TOP = ['config.json', 'dataset_manifest.json', 'decision_threshold.json', 'training_complete.json']
TRAIN = ['training_history.csv', 'training_validation_metrics.png', 'training_losses.png',
         'training_resources.png', 'class_distribution.csv', 'multiclass_split_distribution.png',
         'training_validation_losses.png', 'validation_metrics.png', 'resources.png',
         'learning_rates.png', 'validation_test_comparison.csv']
EVAL = ['metrics.json', 'confidence_curves.csv', 'confidence_curves.png',
        'precision_recall_f1_confidence.png', 'multiclass_confusion_matrix.png',
        'confusion_counts.csv', 'confusion_normalized.csv', 'confusion_counts.png',
        'confusion_normalized.png', 'per_class_metrics.csv', 'micro_pr.png',
        'per_class_pr.png', 'coco_summary.txt']


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_once(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f'Refusing to replace changed evidence: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def verify_run(run: Path, key: str, snapshot: dict, secondary: bool = False) -> None:
    base = run / 'reports' / ('end2end' if secondary else '')
    actual = json.loads((base / 'test/metrics.json').read_text())
    expected = snapshot['models']['yolo26_end2end' if secondary else key]
    if abs(actual['confidence_threshold'] - expected['confidence_threshold']) > 1e-12:
        raise ValueError(f'Frozen threshold mismatch: {key}')
    for section in ('coco', 'operating'):
        for metric, value in expected[section].items():
            if (not math.isfinite(value) or not math.isfinite(actual[section][metric])
                    or abs(actual[section][metric] - value) > 1e-9):
                raise ValueError(f'Metric mismatch: {key}/{section}/{metric}')
    manifest = json.loads((run / 'dataset_manifest.json').read_text())
    for field in ('categories', 'annotation_hashes', 'split_counts', 'annotation_counts',
                  'source_fingerprint', 'source_image_fingerprint', 'audit_decisions_sha256'):
        if manifest[field] != snapshot['manifest'][field]:
            raise ValueError(f'Dataset identity mismatch: {key}/{field}')


def curate(artifact_root: Path, destination: Path) -> dict:
    snapshot_path = ROOT / 'resources/reports/final_held_out_test_metrics.json'
    snapshot = json.loads(snapshot_path.read_text())
    files = []
    for key, relative in RUNS.items():
        source_run = artifact_root / relative
        verify_run(source_run, key, snapshot)
        if key == 'yolo26':
            verify_run(source_run, key, snapshot, secondary=True)
        selected = TOP + [f'reports/{name}' for name in TRAIN]
        for split in ('valid', 'test'):
            selected += [f'reports/{split}/{name}' for name in EVAL]
            if key == 'yolo26':
                selected += [f'reports/end2end/{split}/{name}' for name in EVAL]
        selected += [f'benchmarks/{head}/{device}.json'
                     for head in ('accuracy', 'end2end') for device in ('cpu', 'cuda')]
        for relative_file in sorted(set(selected)):
            source = source_run / relative_file
            if not source.is_file():
                continue
            data = source.read_bytes()
            if len(data) > 5_000_000:
                raise ValueError(f'Unexpectedly large report: {source}')
            target = destination / key / relative_file
            write_once(target, data)
            files.append({'path': target.relative_to(destination).as_posix(),
                          'source_path': f'{relative}/{relative_file}',
                          'bytes': len(data), 'sha256': digest(data)})
    manifest = {'schema_version': 1, 'kind': 'curated_archived_experiment_reports',
                'generated_by': 'code/scripts/curate_experiment_reports.py',
                'dataset_fingerprint': snapshot['dataset_fingerprint'],
                'snapshot_sha256': digest(snapshot_path.read_bytes()),
                'primary_runs': RUNS, 'metric_comparison_tolerance': 1e-9,
                'primary_and_secondary_test_metrics_match_snapshot': True,
                'raw_predictions_and_checkpoints_included': False,
                'files': files}
    write_once(destination / 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode())
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--destination', type=Path,
                        default=ROOT / 'resources/reports/experiments')
    args = parser.parse_args()
    result = curate(args.artifact_root.resolve(), args.destination.resolve())
    print(f"Copied {len(result['files'])} verified report files "
          f"({sum(f['bytes'] for f in result['files']):,} bytes).")
