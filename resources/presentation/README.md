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

The course connections describe methods actually used in the project: supervised learning from boxes/species labels, transfer learning from pretrained models, class-aware sampling, validation-based selection, early stopping, and detection metrics. We have not claimed to implement cross-validation, a traditional baseline, or controlled architecture ablations. HOG + SVM is proposed as a future species-classification baseline on labeled crops.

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

## Regeneration

The figure script resolves tracked evidence relative to this repository. Recreate the curves and confusion plot with:

```sh
uv run python code/presentation/create_figures.py
```

Refreshing the photo panels requires the original run directory and audited dataset from [the reproduction guide](../docs/reproducibility.md):

```sh
SQUIRREL_ARTIFACT_ROOT=/path/to/original/project uv run python code/presentation/create_figures.py
```

`code/presentation/build_presentation.mjs` authors editable slide text, diagrams, tables, and the main performance chart with `@oai/artifact-tool`. This authoring tool is supplied by the Codex presentation runtime and is separate from the ML project environment. Set `ARTIFACT_TOOL_MODULE` to its `artifact_tool.mjs` path if it is not installed in Node's module search path, and set `SKIA_FONT_ROOTS` to this directory's `fonts/`. The builder writes its candidate and previews under `.presentation-build/`; validate the candidate before replacing the current deck. No training or inference is performed by presentation generation.

Design references: [RIT colors](https://www.rit.edu/brandportal/colors), [Roboto font source](https://github.com/google/fonts/tree/main/ofl/roboto). The bundled static regular/bold instances were generated from the upstream variable Roboto font using fontTools. This deck uses RIT colors rather than an official university PowerPoint template.
