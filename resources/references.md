# References

## Models and evaluation

- Robinson et al., *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*: [paper](https://arxiv.org/abs/2511.09554), [official implementation](https://github.com/roboflow/rf-detr). The project environment pins RF-DETR 1.10.1.
- Ultralytics, *YOLO26: Unified Real-Time End-to-End Vision Models*: [paper](https://arxiv.org/abs/2606.03748), [official model documentation](https://docs.ultralytics.com/models/yolo26/). The project pins Ultralytics 8.4.164 and evaluates the primary and NMS-free heads separately.
- Ultralytics YOLOv5: [original repository](https://github.com/ultralytics/yolov5), [pinned revision](https://github.com/ultralytics/yolov5/tree/402e17ddf820996f51a191cbb798376e1144f069). This project uses original YOLOv5 rather than YOLOv5u.
- Lin et al., *Microsoft COCO: Common Objects in Context*: [paper](https://arxiv.org/abs/1405.0312), [detection evaluation](https://cocodataset.org/#detection-eval). Final reports use pycocotools bounding-box metrics.

## Data and annotation

- [iNaturalist](https://www.inaturalist.org/): the primary image source, with original observation/photo provenance retained outside Git. This project does not identify its collection as the published iNaturalist recognition benchmark.
- The audited source labels also include smaller `harrybaines` and `meyer_trailcam` collections. The split-level provenance and counts are in [the dataset manifest](../data/dataset_manifest.json); the full per-image source manifest is an external raw-data input.
- [PyLabel](https://github.com/pylabel-project/pylabel): annotation review tooling used during dataset preparation.
- [Earlier one-class Roboflow dataset](https://universe.roboflow.com/root-and-nut/squirrel-re-id-training-v1-fzpbr/dataset/6): relevant to the historical single-class workflow, not a replacement for the final audited eleven-class export.
- Dataset download, identity, license responsibilities and external checkpoint status are described in [data/README.md](../data/README.md).

## Submission and design

- [Instructor's project guideline](guidelines/project_guidelines.pdf).
- [Instructor's presentation rubric](guidelines/presentation_guidelines.png), preserved from the supplied screenshot.
- [RIT color guide](https://www.rit.edu/brandportal/colors).
- [Roboto font source](https://github.com/google/fonts/tree/main/ofl/roboto), with the bundled [SIL Open Font License](presentation/fonts/OFL.txt).
- [Presentation figure credits and generation instructions](presentation/README.md).

References are provided as links rather than redistributing copies of third-party research papers. Dataset photos used in the slides carry the source-specific credits recorded in the presentation guide and slide notes.
