# Dataset and model artifacts

This directory holds local datasets and downloaded model files. Git tracks only this guide and the small [dataset manifest](dataset_manifest.json) and [artifact registry](artifacts.json). Dataset images, ZIP archives and weights remain ignored.

## Final audited dataset

Download [squirrel-v2-audited-coco.zip from Google Drive](https://drive.google.com/file/d/1WWIY89soGJR2hDTC6zQyS0NiTU_e5AgV/view). The link is the project owner's published export; availability/access was not independently tested during this repository cleanup. If Drive requests access or applies a quota, obtain the archive from its owner.

The original archive contains 3,102,339,517 bytes (about 2.89 GiB) and expands to 3,109,632,431 bytes. Allow roughly 7 GB for both copies, plus additional storage for checkpoints and experiment outputs. Its SHA-256 is:

```text
9f0c1839e2d0a5103698615af431677b320f3e2007ec1e5e549b0c423f8ca66a
```

Run from the repository root:

```sh
mkdir -p data
uv run --with gdown gdown 'https://drive.google.com/uc?id=1WWIY89soGJR2hDTC6zQyS0NiTU_e5AgV' -O data/squirrel-v2-audited-coco.zip
sha256sum data/squirrel-v2-audited-coco.zip
unzip -q data/squirrel-v2-audited-coco.zip -d data/
python3 code/scripts/check_submission.py --dataset data/squirrel-v2-audited-coco
```

Compare the printed archive hash before extracting. On macOS, use `shasum -a 256` if `sha256sum` is unavailable. Manual download to the same path works as well. The checker verifies annotation hashes, class order, split counts and manifest identity; the training/export code performs further pixel and bounding-box checks.

Expected layout:

```text
data/squirrel-v2-audited-coco/
  .complete.json
  export_summary.json
  decisions_applied.json
  train/_annotations.coco.json
  train/*.jpg
  valid/_annotations.coco.json
  valid/*.jpg
  test/_annotations.coco.json
  test/*.jpg
```

| Split | Images | Boxes |
| --- | --- | --- |
| Training | 5,988 | 6,379 |
| Validation | 1,282 | 1,350 |
| Test | 1,284 | 1,380 |
| Total | 8,554 | 9,109 |

The ten named species and the `generic_squirrel` class appear in the tracked manifest. Source labels identify 8,451 iNaturalist images and 103 images from other collections. Follow the original per-image license and attribution requirements; this repository does not grant a new license over source imagery.

## Pretrained and final weights

The experiment notebooks obtain their pretrained model assets through the native RF-DETR/YOLO workflows. Original YOLOv5 uses a pinned upstream revision, recorded in the code and result reports.

The final experiment checkpoints are not hosted in Git and no public checkpoint download URL is recorded. [artifacts.json](artifacts.json) provides each checkpoint hash, original run identity and frozen confidence threshold. To recompute the exact saved results, request the original checkpoints, predictions and run manifests from the project owner, verify the hashes, and follow the reproduction guide. Retraining the supplied notebooks is also possible, but it is a new run rather than a guarantee of identical scores.

## Rebuilding from raw sources

The raw `squirrel-v2-clean` images, source metadata and reviewed audit decisions are separate external inputs. They are not reconstructed by unzipping the audited export. The audit/export scripts preserve those inputs and require matching source fingerprints and passing reviewed decisions. Use the [workflow reference](../resources/docs/workflows.md) if those inputs are available.
