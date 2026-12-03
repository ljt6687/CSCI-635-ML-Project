# Submission validation record

Checks completed December 2, 2026. This records the scope of the repository cleanup, not a new model-training experiment.

| Check | Outcome |
| --- | --- |
| Required `code/`, `resources/`, `data/` layout and package configuration | Passed |
| Local Markdown links in submitted documentation | Passed |
| Notebook preservation | All six notebooks matched their original tracked bytes before relocation |
| Notebook format/syntax | Six notebooks read successfully; 58 ordinary Python code cells compiled; five Colab magic cells were retained without Python compilation |
| Fixture/unit suite | `Ran 96 tests`; `OK (skipped=1)` |
| Optional raw-data integration class | Skipped because the earlier `squirrel-v2-clean` dataset is not installed in this checkout |
| Clean export without `.git`, local data, weights or run directories | Submission checker and the same fixture suite passed |
| Saved evidence | 110 files, 5,592,492 bytes, verified against the SHA-256 manifest |
| Saved metric agreement | All COCO/operating values for the three primary models and YOLO26 secondary head matched the comparison snapshot within 1e-9 |
| Dataset metadata | Tracked manifest/fingerprint and original annotation hashes/counts/class order matched |
| Dataset archive | Original external ZIP SHA-256 matched `data/artifacts.json` |
| Original checkpoints | All three external checkpoint SHA-256 values matched the registry |
| Dependency export | `requirements.txt` matched a fresh locked all-extras export; `uv lock --check --offline` passed |
| Python package | Wheel built with `uv build --wheel --force-pep517`; all six package modules present; isolated wheel import/entry-point smoke check passed |
| Presentation file | ZIP/XML integrity, 19 slides and Roboto theme passed; cleanup changed source-reference notes, not slide layouts |
| Ordinary Git file limits | No tracked file at or above 100 MB; no downloaded model binaries or dataset archives tracked |
| Whitespace | `git diff --check` passed |

The [machine-readable submission check](../reports/submission_checks.json) records the default read-only checks. Run them again with:

```sh
python3 code/scripts/check_submission.py
uv run --all-extras python code/run_tests.py
```

The optional dataset verification was run against the original external audited COCO directory. It checked the completion manifest, annotation hashes, split counts and category mapping. It did not rehash every decoded image. The archive itself and the three original checkpoint binaries were hashed separately.

## What this does not establish

No full environment reinstall, model retraining, new inference, raw-prediction score recomputation or common three-model latency benchmark was performed during cleanup. External download access was not tested. The original run reports and notebook outputs retain their original execution dates and protocols.

The paper draft is not bundled. The traditional-model requirement remains an acknowledged scope gap. These limitations are documented so repository organization is not mistaken for additional experimental work.

## Integration

During main-branch integration, the original checkout had the optional raw dataset available. The full suite there completed `Ran 103 tests` with `OK` and no skips, including the seven raw-data integration cases that are unavailable in a clean export. The read-only submission checker also passed on the merged main layout.

The staged cleanup commits preserve the earlier contributor history. Main-branch integration is performed only after the submitted files and tests pass. The final merge and resulting branch state are visible in Git history rather than embedded as a self-referential commit hash in this document.

## Backup-slide update: December 3, 2026

The deck now contains 19 main slides and eight hidden Q&A slides. The appendix adds model architectures, recorded hyperparameters, native epoch curves, YOLO confusion matrices, a refined preparation workflow, distributions and split QA. Slide 6 clarifies that most images and boxes received sufficient model-assisted manual review in PyLabel. Slide 8 distinguishes YOLO loader batch 16 from native accumulation toward nominal batch 64.

The distribution statistics were computed from the audited COCO annotations after matching all three annotation hashes. Epoch plots use tracked training histories, and confusion matrices use the frozen final test snapshot. No training, inference or threshold selection was rerun.

The final file passed the bundled package, layout, Roboto font, native table/chart and embedded-workbook checks with zero findings and zero layout warnings. It was reimported and all 27 slides rendered with the presentation runtime. Slides 6 and 8 are the only changed main-slide renders; the remaining 17 match the original renders. The original performance chart and worksheet contents were preserved; an explicit Roboto default style was added to the existing embedded workbook. These checks do not establish native PowerPoint opening.

The read-only submission checker and fixture suite passed again (`Ran 96 tests`, `OK (skipped=1)`). The optional raw-data integration class remains skipped in this worktree. See the [appendix evidence summary](../presentation/evidence/backup_validation.json) and [backup index](../presentation/README.md#backup-slide-index).
