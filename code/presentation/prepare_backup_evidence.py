"""Freeze compact backup-slide statistics from the audited annotation files.

No inference or training. Annotation hashes must match the submitted manifest.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]

def prepare(artifact_root):
    manifest=json.loads((ROOT/'data/dataset_manifest.json').read_text())
    ratios=[]; areas=[]; image_box_counts=Counter(); classes={}; hashes={}
    for split in ('train','valid','test'):
        path=artifact_root/'data/squirrel-v2-audited-coco'/split/'_annotations.coco.json'
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest != manifest['annotation_hashes'][split]:
            raise ValueError(f'Annotation hash mismatch: {split}')
        hashes[split]=digest;doc=json.loads(raw);images={r['id']:r for r in doc['images']}
        support=Counter();counts=Counter(a['image_id'] for a in doc['annotations'])
        for image in doc['images']:
            support[image['species_label']]+=1
            ratios.append(image['width']/image['height'])
            image_box_counts[counts[image['id']]]+=1
        classes[split]=dict(support)
        for ann in doc['annotations']:
            image=images[ann['image_id']];x,y,w,h=ann['bbox']
            if not (0 <= x and 0 <= y and w > 0 and h > 0):
                raise ValueError(f'Invalid box in {split}: {ann["id"]}')
            areas.append(w*h/(image['width']*image['height']))
    def histogram(values,edges):
        bins=[0]*(len(edges)-1)
        for value in values:
            for i in range(len(bins)):
                if edges[i]<=value<edges[i+1] or (i==len(bins)-1 and value==edges[-1]):
                    bins[i]+=1;break
            else:raise ValueError(f'Unbinned value {value}')
        return {'edges':edges,'counts':bins}
    output={'annotation_sha256':hashes,'image_count':sum(image_box_counts.values()),
        'box_count':len(areas),'class_image_counts':classes,'categories':manifest['categories'],
        'objects_per_image':dict(sorted(image_box_counts.items())),
        'single_object_image_percent':100*image_box_counts[1]/sum(image_box_counts.values()),
        'image_aspect_ratio_median':statistics.median(ratios),
        'image_aspect_ratio':histogram(ratios,[0,.5,.75,1,1.25,1.5,2,3,10]),
        'box_area_fraction_median':statistics.median(areas),
        'box_area_fraction':histogram(areas,[i/10 for i in range(11)]),
        'scope':'All audited train/validation/test exported annotation coordinates; not raw-image pixels'}
    target=ROOT/'resources/presentation/evidence/backup_data_stats.json'
    target.write_text(json.dumps(output,indent=2)+'\n')
    print({k:output[k] for k in ('image_count','box_count','single_object_image_percent','image_aspect_ratio_median','box_area_fraction_median')})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-root',required=True,type=Path)
    prepare(parser.parse_args().artifact_root)
