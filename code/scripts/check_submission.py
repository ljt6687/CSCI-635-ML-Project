"""Read-only submission checks using Python 3.11+ standard libraries.

Checks saved artifacts and source structure. Does not execute notebook cells,
train a model, perform inference or fetch any remote URL.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
IDENTITY_FIELDS = ('source_fingerprint', 'source_image_fingerprint', 'audit_decisions_sha256',
                   'categories', 'annotation_hashes', 'split_counts', 'annotation_counts')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_snapshot(snapshot: dict) -> None:
    manifest = snapshot['manifest']
    require(sum(manifest['split_counts'].values()) == 8554, 'Image total mismatch')
    require(sum(manifest['annotation_counts'].values()) == 9109, 'Object total mismatch')
    require(len(manifest['categories']) == 11, 'Class count mismatch')
    fingerprint = hashlib.sha256(json.dumps(
        {k: manifest[k] for k in IDENTITY_FIELDS}, sort_keys=True).encode()).hexdigest()
    require(fingerprint == snapshot['dataset_fingerprint'], 'Dataset fingerprint mismatch')
    support = manifest['annotation_counts']['test']
    for name, model in snapshot['models'].items():
        operating = model['operating']
        tp, fp, fn = [operating[k] for k in ('tp', 'fp', 'fn')]
        require(tp + fn == support, f'{name}: object denominator mismatch')
        for key, expected in [('precision', tp / (tp + fp)), ('recall', tp / support),
                              ('f1', 2 * tp / (2 * tp + fp + fn))]:
            actual = operating[key]
            require(math.isfinite(actual) and abs(actual - expected) < 1e-9,
                    f'{name}: inconsistent {key}')
        matrix = model['confusion']
        require(len(matrix) == 12 and all(len(row) == 12 for row in matrix),
                f'{name}: confusion matrix dimensions')
        correct = sum(matrix[i][i] for i in range(11))
        wrong = sum(matrix[i][j] for i in range(11) for j in range(11) if i != j)
        missed = sum(matrix[i][11] for i in range(11))
        spurious = sum(matrix[11][:11])
        require((correct, wrong + missed, wrong + spurious) == (tp, fn, fp),
                f'{name}: confusion/operating mismatch')


def verify_file_manifest(base: Path, manifest: dict) -> int:
    seen = set()
    for row in manifest['files']:
        relative = Path(row['path'])
        require(not relative.is_absolute() and '..' not in relative.parts,
                'Evidence path escapes the bundle')
        require(row['path'] not in seen, 'Duplicate evidence path')
        seen.add(row['path'])
        path = base / relative
        require(path.is_file(), f'Missing evidence: {relative}')
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                f'Evidence hash/size mismatch: {relative}')
    return len(seen)


def check(root: Path, dataset: Path | None = None) -> dict:
    completed = []
    required = ['README.md', 'requirements.txt', 'pyproject.toml', 'uv.lock',
                'code/README.md', 'code/run_tests.py',
                'resources/docs/examiner_guide.md', 'resources/docs/reproducibility.md',
                'resources/docs/submission_validation.md', 'resources/references.md',
                'resources/guidelines/project_guidelines.pdf',
                'resources/guidelines/presentation_guidelines.png',
                'data/README.md', 'data/dataset_manifest.json', 'data/artifacts.json']
    for relative in required:
        require((root / relative).is_file(), f'Missing required file: {relative}')
    for folder in ('code', 'resources', 'data'):
        require((root / folder).is_dir(), f'Missing required directory: {folder}')
    require(not any((root / old).exists() for old in ('scripts', 'src', 'tests', 'reports')),
            'Old implementation/report directories still exist at the root')
    package = tomllib.loads((root / 'pyproject.toml').read_text())
    require(package['tool']['uv']['build-backend']['module-root'] == 'code/src',
            'Package source root does not match the submission layout')
    require(len((root / 'requirements.txt').read_text().splitlines()) > 20,
            'Requirements export is empty/incomplete')
    completed.append('required_layout_and_package_configuration')

    markdown = [root / 'README.md', root / 'data/README.md', *sorted((root / 'code').rglob('*.md')),
                *sorted((root / 'resources').rglob('*.md'))]
    link_count = 0
    for document in markdown:
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', document.read_text()):
            target = target.strip().strip('<>')
            if urlsplit(target).scheme or target.startswith('#'):
                continue
            target = unquote(target.split('#', 1)[0])
            require(not Path(target).is_absolute(), f'Nonportable link in {document.relative_to(root)}')
            require((document.parent / target).exists(),
                    f'Broken link in {document.relative_to(root)}: {target}')
            link_count += 1
    completed.append(f'local_documentation_links:{link_count}')

    compiled, magic_cells = 0, 0
    notebooks = sorted((root / 'code/notebooks').glob('*.ipynb'))
    require(len(notebooks) == 6, 'Expected six preserved notebooks')
    for notebook in notebooks:
        data = json.loads(notebook.read_text())
        require(data['nbformat'] == 4 and isinstance(data['cells'], list), f'Invalid notebook: {notebook}')
        for cell in data['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])
            if any(line.lstrip().startswith(('%', '!')) for line in source.splitlines()):
                require(notebook.name == 'Squirrel_Detection_YOLOv5.ipynb', 'Unexpected notebook magic')
                magic_cells += 1
                continue
            compile(source, str(notebook), 'exec')
            compiled += 1
    for source in (root / 'code').rglob('*.py'):
        compile(source.read_text(), str(source), 'exec')
    completed.append(f'notebooks:6;compiled_cells:{compiled};colab_magic_cells_not_compiled:{magic_cells}')

    snapshot_file = root / 'resources/reports/final_held_out_test_metrics.json'
    snapshot = json.loads(snapshot_file.read_text())
    validate_snapshot(snapshot)
    require(json.loads((root / 'data/dataset_manifest.json').read_text()) == snapshot['manifest'],
            'Tracked dataset manifest differs from result snapshot')
    base = root / 'resources/reports/experiments'
    manifest = json.loads((base / 'manifest.json').read_text())
    count = verify_file_manifest(base, manifest)
    require(manifest['snapshot_sha256'] == sha(snapshot_file), 'Evidence snapshot identity changed')
    # Import a standard-library-only sibling through the code namespace.
    sys.path.insert(0, str(root / 'code'))
    from scripts.curate_experiment_reports import verify_run
    for key in ('rfdetr', 'yolo26', 'yolov5'):
        verify_run(base / key, key, snapshot)
    verify_run(base / 'yolo26', 'yolo26', snapshot, secondary=True)
    registry = json.loads((root / 'data/artifacts.json').read_text())
    require(registry['dataset']['dataset_fingerprint'] == snapshot['dataset_fingerprint'],
            'Artifact registry dataset identity mismatch')
    require(registry['dataset']['annotation_sha256'] == snapshot['manifest']['annotation_hashes'],
            'Artifact registry annotation hashes mismatch')
    for key, model in registry['models'].items():
        completion = json.loads((base / key / 'training_complete.json').read_text())
        require(model['checkpoint_sha256'] == completion['sha256'], f'Checkpoint identity mismatch: {key}')
        require(model['frozen_confidence_threshold'] == snapshot['models'][key]['confidence_threshold'],
                f'Artifact registry threshold mismatch: {key}')
    completed.append(f'archived_report_hashes:{count};four_head_saved_metric_parity;dataset_identity')

    deck = root / 'resources/presentation/squirrel_final_presentation_rit.pptx'
    with ZipFile(deck) as archive:
        require(archive.testzip() is None, 'Presentation ZIP integrity failure')
        slides = [name for name in archive.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml', name)]
        require(len(slides) == 27, 'Final presentation should contain 19 main + 8 backup slides')
        for index in range(1, 28):
            slide = ElementTree.fromstring(archive.read(f'ppt/slides/slide{index}.xml'))
            hidden = slide.get('show', '1') in ('0', 'false')
            require(hidden == (index >= 20), f'Unexpected slide-show visibility: {index}')
        for name in archive.namelist():
            if name.endswith('.xml'):
                ElementTree.fromstring(archive.read(name))
        require(b'Roboto' in archive.read('ppt/theme/theme1.xml'), 'Presentation font theme changed')
    completed.append('presentation:19_main+8_hidden_backup_slides;xml_integrity;roboto_theme')

    if (root / '.git').exists():
        tracked = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z']).decode().split('\0')
        tracked = [root / item for item in tracked if item]
    else:
        tracked = [p for directory in ('code', 'resources') for p in (root / directory).rglob('*') if p.is_file()]
        tracked += [p for p in (root / 'data').iterdir() if p.is_file()]
    forbidden_suffixes = {'.pt', '.pth', '.ckpt', '.safetensors', '.onnx'}
    for file in tracked:
        require(file.stat().st_size < 100_000_000, f'File exceeds ordinary GitHub limit: {file}')
        require(file.suffix.lower() not in forbidden_suffixes, f'Model binary tracked: {file}')
        if file.is_relative_to(root / 'data'):
            require(file.parent == root / 'data' and file.name in ('README.md', 'dataset_manifest.json', 'artifacts.json'),
                    f'Unexpected data binary/source in submission: {file}')
    completed.append('tracked_file_sizes_and_external_binary_exclusions')

    if dataset is not None:
        actual = json.loads((dataset / '.complete.json').read_text())
        require(all(actual[k] == snapshot['manifest'][k] for k in IDENTITY_FIELDS), 'Downloaded dataset identity mismatch')
        for split in ('train', 'valid', 'test'):
            path = dataset / split / '_annotations.coco.json'
            require(sha(path) == actual['annotation_hashes'][split], f'Annotation hash mismatch: {split}')
            data = json.loads(path.read_text())
            require(len(data['images']) == actual['split_counts'][split], f'Image count mismatch: {split}')
            require(len(data['annotations']) == actual['annotation_counts'][split], f'Object count mismatch: {split}')
            require([row['name'] for row in sorted(data['categories'], key=lambda c: c['id'])] == actual['categories'],
                    f'Category mapping mismatch: {split}')
        completed.append('optional_dataset_manifest_annotation_hashes_counts_categories;pixels_not_rehashed')
    return {'status': 'pass', 'checks': completed, 'inference_performed': False,
            'training_performed': False, 'remote_urls_checked': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--json', type=Path, help='Optional local verification receipt')
    args = parser.parse_args()
    try:
        result = check(args.root.resolve(), args.dataset.resolve() if args.dataset else None)
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        raise SystemExit(f'Submission check failed: {error}')
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
