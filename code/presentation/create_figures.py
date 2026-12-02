"""Render presentation figures from archived metrics and predictions.

Run from any directory. Set SQUIRREL_ARTIFACT_ROOT to the original experiment
checkout to refresh photo panels. Curves and confusion use tracked evidence.
"""
import collections
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[2] / 'resources/presentation'
REPO = HERE.parents[1]
SOURCE = Path(os.environ.get('SQUIRREL_ARTIFACT_ROOT', REPO)).resolve()
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
for path in (HERE / 'fonts').glob('*.ttf'):
    font_manager.fontManager.addfont(str(path))
plt.rcParams.update({
    'font.family': 'Roboto', 'font.size': 17,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': '#222222', 'text.color': '#222222',
    'savefig.facecolor': 'white',
})

fig, ax = plt.subplots(figsize=(10.5, 5.6), layout='constrained')
for name, slug, color, threshold, style in [
    ('RF-DETR', 'rfdetr', '#F76902', .65, '-'),
    ('YOLO26', 'yolo26', '#333333', .62, '--'),
    ('YOLOv5', 'yolov5', '#7C878E', .61, ':'),
]:
    with (HERE / 'evidence' / f'{slug}_validation_confidence.csv').open() as f:
        rows = list(csv.DictReader(f))
    x = [float(r['threshold']) for r in rows]
    y = [float(r['f1']) for r in rows]
    ax.plot(x, y, color=color, lw=3.2, ls=style, label=name)
    idx = min(range(len(x)), key=lambda i: abs(x[i] - threshold))
    ax.scatter(x[idx], y[idx], s=75, color=color, zorder=5)
ax.set(xlabel='Confidence threshold', ylabel='Validation micro F1',
       xlim=(0, 1), ylim=(0, 1))
ax.grid(alpha=.15)
ax.legend(loc='lower center', ncol=3, frameon=False, fontsize=15)
fig.savefig(OUT / 'validation_f1.png', dpi=180)
plt.close(fig)

snapshot = json.loads((REPO / 'resources/reports/final_held_out_test_metrics.json').read_text())
counts = np.asarray(snapshot['models']['rfdetr']['confusion'])
labels = ['C. erythraeus', 'S. aureogaster', 'S. carolinensis', 'S. granatensis',
          'S. griseus', 'S. lis', 'S. niger', 'S. vulgaris',
          'T. douglasii', 'T. hudsonicus', 'Generic', 'Unmatched']
fig, ax = plt.subplots(figsize=(9, 7.5), layout='constrained')
ax.imshow(counts, cmap='Oranges', vmin=0, vmax=110)
ax.set_xticks(range(12), labels, rotation=48, ha='right', fontsize=12)
ax.set_yticks(range(12), labels, fontsize=12)
ax.set_xlabel('Predicted label', fontsize=15)
ax.set_ylabel('Ground-truth label', fontsize=15)
for i in range(12):
    for j in range(12):
        value = int(counts[i, j])
        if value:
            ax.text(j, i, str(value), ha='center', va='center', fontsize=11,
                    color='white' if value > 68 else '#222222')
fig.savefig(OUT / 'rfdetr_confusion.png', dpi=180)
plt.close(fig)

annotation_path = SOURCE / 'data/squirrel-v2-audited-coco/test/_annotations.coco.json'
if annotation_path.exists():
    data = json.loads(annotation_path.read_text())
    predictions = json.loads((SOURCE / 'output/runs/20260926T153802Z-v2-f35e9e/reports/test/predictions.json').read_text())
    images = {row['id']: row for row in data['images']}
    categories = {row['id']: row['name'] for row in data['categories']}
    annotations = collections.defaultdict(list)
    for annotation in data['annotations']:
        annotations[annotation['image_id']].append(annotation)

    for image_id in (3, 98):
        image = images[image_id]
        pixels = np.asarray(Image.open(SOURCE / 'data/squirrel-v2-audited-coco/test' / image['file_name']).convert('RGB'))
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), layout='constrained')
        for axis in axes:
            axis.imshow(pixels)
            axis.axis('off')
        for annotation in annotations[image_id]:
            x, y, w, h = annotation['bbox']
            axes[0].add_patch(Rectangle((x, y), w, h, fill=False, lw=3.5, edgecolor='#F76902'))
        axes[0].set_title('Ground truth', fontsize=20, fontweight='bold')
        retained = [row for row in predictions[str(image_id)] if row['score'] >= .65]
        for row in retained:
            x1, y1, x2, y2 = row['box']
            axes[1].add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, lw=3.5, edgecolor='#009CBD'))
        axes[1].set_title('RF-DETR prediction' if retained else 'No prediction at 0.65', fontsize=20, fontweight='bold')
        fig.savefig(OUT / f'example_{image_id}.png', dpi=165)
        plt.close(fig)

    for image_id, annotated in [(14, True), (45, False)]:
        image = images[image_id]
        pixels = np.asarray(Image.open(SOURCE / 'data/squirrel-v2-audited-coco/test' / image['file_name']).convert('RGB'))
        fig, ax = plt.subplots(figsize=(5.5, 5.6), layout='constrained')
        ax.imshow(pixels)
        ax.axis('off')
        if annotated:
            for annotation in annotations[image_id]:
                x, y, w, h = annotation['bbox']
                ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=3.5, edgecolor='#F76902'))
        fig.savefig(OUT / f'introduction_{image_id}.png', dpi=165, bbox_inches='tight', pad_inches=.02)
        plt.close(fig)
else:
    print('Photo figures retained: set SQUIRREL_ARTIFACT_ROOT to regenerate them.')
