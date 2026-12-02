"""Detect changed evidence and incompatible archived metrics before publication."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.check_submission import validate_snapshot, verify_file_manifest
from scripts.curate_experiment_reports import verify_run, write_once

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = json.loads((ROOT / 'resources/reports/final_held_out_test_metrics.json').read_text())


class SubmissionEvidenceTests(unittest.TestCase):
    def test_hash_manifest_rejects_changed_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'metrics.json').write_bytes(b'{"score": 1}')
            original = (root / 'metrics.json').read_bytes()
            manifest = {'files': [{'path': 'metrics.json', 'bytes': len(original),
                                  'sha256': hashlib.sha256(original).hexdigest()}]}
            self.assertEqual(verify_file_manifest(root, manifest), 1)
            (root / 'metrics.json').write_bytes(b'{"score": 2}')
            with self.assertRaisesRegex(ValueError, 'hash/size mismatch'):
                verify_file_manifest(root, manifest)

    def test_evidence_path_cannot_leave_bundle(self):
        with self.assertRaisesRegex(ValueError, 'escapes'):
            verify_file_manifest(Path('.'), {'files': [{'path': '../metrics.json'}]})

    def test_operating_counts_must_match_dataset_support(self):
        snapshot = copy.deepcopy(SNAPSHOT)
        snapshot['models']['rfdetr']['operating']['tp'] += 1
        with self.assertRaisesRegex(ValueError, 'denominator mismatch'):
            validate_snapshot(snapshot)

    def test_publisher_preserves_changed_existing_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'report.json'
            write_once(path, b'original')
            with self.assertRaisesRegex(ValueError, 'Refusing to replace'):
                write_once(path, b'changed')
            self.assertEqual(path.read_bytes(), b'original')

    def test_saved_metric_threshold_and_finiteness_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'reports/test').mkdir(parents=True)
            source = ROOT / 'resources/reports/experiments/rfdetr'
            (root / 'dataset_manifest.json').write_bytes((source / 'dataset_manifest.json').read_bytes())
            original = json.loads((source / 'reports/test/metrics.json').read_text())
            path = root / 'reports/test/metrics.json'
            changed = copy.deepcopy(original)
            changed['confidence_threshold'] = .1
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'threshold mismatch'):
                verify_run(root, 'rfdetr', SNAPSHOT)
            changed = copy.deepcopy(original)
            changed['coco']['mAP_50_95'] = float('nan')
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'Metric mismatch'):
                verify_run(root, 'rfdetr', SNAPSHOT)
