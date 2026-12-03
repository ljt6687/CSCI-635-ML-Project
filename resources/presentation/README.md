# Course presentation

The current deck is `squirrel_final_presentation_rit.pptx`, prepared for **CISC 635: Introduction to Machine Learning**. It uses the RIT orange (`#F76902`), white and neutral palette and Roboto throughout. Roboto Regular and Bold are bundled under `fonts/` with their SIL Open Font License. Install these fonts locally if a presentation viewer substitutes another typeface.

## Outline

| Guideline section | Slides | Content |
| --- | --- | --- |
| Title | 1 | Project, team, course, institution, preparation date |
| Introduction | 2–4 | Problem, motivation, challenges, objective, contribution |
| Methods and experiments | 5–10 | Dataset, cleaning, imbalance, transfer learning, training, model selection, metrics |
| Results | 11–14 | Test scores, validation/test comparison, confusion matrix, examples |
| Conclusions | 15–17 | Findings, limitations, future work |
| Acknowledgments | 18 | Team, sources and photo credits |
| Closing | 19 | Thank you and questions |
| Backup | 20–27 | Compact Q&A appendix (hidden during the main slide show) |

The course connections describe methods actually used in the project: supervised learning from boxes/species labels, transfer learning from pretrained models, class-aware sampling, validation-based selection, early stopping, and detection metrics. We have not claimed to implement cross-validation, a traditional baseline, or controlled architecture ablations. HOG + SVM is proposed as a future species-classification baseline on labeled crops.

## Backup slide index

The main talk remains 19 slides. Slides 20–27 are hidden in PowerPoint so normal playback ends at “Thank you.” Use Slide Sorter or Presenter View to select them during questions; unhide them if your viewer does not support jumping to hidden slides.

| Slide | Backup topic |
| --- | --- |
| 20 / B1 | RF-DETR, YOLO26 and YOLOv5 architecture diagrams |
| 21 / B2 | Training hyperparameters, resolved optimizer and configuration choices |
| 22 / B3 | Native validation metrics across training epochs |
| 23 / B4 | YOLO26 test confusion matrix |
| 24 / B5 | YOLOv5 test confusion matrix |
| 25 / B6 | Refined dataset preparation workflow |
| 26 / B7 | Image/class distribution, image shapes and relative box areas |
| 27 / B8 | Split QA, perceptual hashing and leakage controls |

Annotation narration reflects the team’s clarification: an assisting bbox model proposed annotations, and **most images and boxes received sufficient model-assisted manual review in PyLabel**. This is not a claim of exhaustive review of every image. The workflow shows the accepted process, without discarded attempts.

The hyperparameter table distinguishes loader batch from gradient accumulation: RF-DETR used 8 × 2; both YOLO loaders used 16 and their native recipes target nominal batch 64 after warm-up. YOLO26’s production log resolves `optimizer=auto` to MuSGD, LR 0.01 and momentum 0.9. The models use different native recipes; no hyperparameter search or controlled architecture ablation is claimed. Selected settings and source hashes are in [`backup_training_settings.json`](evidence/backup_training_settings.json).

## Figure evidence

`figures/validation_f1.png` plots the archived **validation** confidence curves for the three primary models. Their source CSVs are tracked under `evidence/`, copied without modification from each final run's `reports/valid/confidence_curves.csv`:

- RF-DETR: `output/runs/20260926T153802Z-v2-f35e9e/`
- YOLO26: `output_yolo26/runs/20260928T202126Z-e14d4f/`
- YOLOv5: `output_yolov5/runs/20260929T154035Z-d7f2b6/`

`figures/rfdetr_confusion.png` uses the checked-in `resources/reports/final_held_out_test_metrics.json`. Rows are ground truth, columns predictions. The final column represents missed localization, and the final row unmatched predictions. These plots show saved results, not new experiments.

The photo panels use audited test images and the archived RF-DETR predictions at confidence 0.65. Qualitative examples do not estimate frequencies or establish causes. Images were resized and annotated where a box is shown. The attribution/license comes from the archived `output/v2_annotation/source_manifest.jsonl`:

- `introduction_14.png`: skitterbug, [observation 10232873](https://www.inaturalist.org/observations/10232873), photo 34162910, CC BY, *Sciurus carolinensis*.
- `introduction_45.png`: eebee, [observation 105468081](https://www.inaturalist.org/observations/105468081), photo 176966357, CC BY, *Tamiasciurus douglasii*.
- `example_3.png`: Alex, [observation 100292762](https://www.inaturalist.org/observations/100292762), photo 167373121, CC BY, *Sciurus griseus*.
- `example_98.png`: sudomir, [observation 113632550](https://www.inaturalist.org/observations/113632550), photo 191961548, CC BY, *Sciurus niger*.

The manifest records `cc-by` without a license version. Source links are also recorded in the relevant slide notes.

`figures/backup/epoch_metrics.png` uses the three tracked `experiments/*/reports/training_history.csv` files. RF-DETR uses its EMA columns. These **native validation metrics** show training progress and differ from the common final evaluator used in the main comparison. [`backup_epoch_summary.json`](evidence/backup_epoch_summary.json) records completed epochs and native curve maxima, not a claim about the RF-DETR saved-checkpoint epoch.

The two backup confusion matrices use the same frozen test snapshot as the main RF-DETR matrix (YOLO26 confidence 0.62; YOLOv5 0.61; IoU 0.50). The distribution plot uses [`backup_data_stats.json`](evidence/backup_data_stats.json), computed from the verified final COCO annotations. Class bars count images by source species label; relative box area uses each image’s own dimensions. It is not COCO’s fixed pixel-area definition of small objects.

The data diagrams are editable shapes and connectors. Perceptual hashes (Hamming distance ≤4), observation groups and reviewed related scenes form connected risk groups; groups stay within a split. Exact duplicates are removed separately. These checks reduce known leakage risks and do not prove independence of all scenes, photographers or pretraining sources. The export gates also require consistent source fingerprints, passing QA and no unresolved cases. Details and sources are in the slide notes and [`export_squirrel_v2_audited_coco.py`](../../code/scripts/export_squirrel_v2_audited_coco.py).

## Regeneration

The figure script resolves tracked evidence relative to this repository. Recreate the curves and confusion plot with:

```sh
uv run python code/presentation/create_figures.py
```

Refreshing the photo panels requires the original run directory and audited dataset from [the reproduction guide](../docs/reproducibility.md):

```sh
SQUIRREL_ARTIFACT_ROOT=/path/to/original/project uv run python code/presentation/create_figures.py
```

Recreate the backup plots from tracked evidence (no dataset download needed):

```sh
uv run python code/presentation/create_backup_figures.py
```

Refresh the distribution statistics only after installing the audited dataset:

```sh
uv run python code/presentation/prepare_backup_evidence.py --artifact-root /path/to/project
```

This checks all three annotation SHA-256 values against `data/dataset_manifest.json` before writing statistics. `backup_training_settings.json` is a curated extract of the original native configurations/log, with hashes and relative source paths; it is not an inferred tuning result.

`code/presentation/build_presentation.mjs` calls `backup_slides.mjs` to create 19 main slides plus eight hidden backup slides. It authors editable slide text, diagrams, tables, and the main performance chart with `@oai/artifact-tool`. This authoring tool is supplied by the Codex presentation runtime and is separate from the ML project environment. Set `ARTIFACT_TOOL_MODULE` to its `artifact_tool.mjs` path if it is not installed in Node's module search path, and set `SKIA_FONT_ROOTS` to this directory's `fonts/`. Set `PRESENTATION_SKILL_DIR` to the presentation skill directory containing `container_tools/` when using a different bundled runtime installation. The builder writes its candidate and previews under `.presentation-build/`; validate the candidate before replacing the current deck. No training or inference is performed by presentation generation.

Design references: [RIT colors](https://www.rit.edu/brandportal/colors), [Roboto font source](https://github.com/google/fonts/tree/main/ofl/roboto). The bundled static regular/bold instances were generated from the upstream variable Roboto font using fontTools. This deck uses RIT colors rather than an official university PowerPoint template.
