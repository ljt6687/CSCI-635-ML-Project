# yolov5 Medium — squirrel v2

11-class object detector, fine-tuned at 640 pixels.
Class order, frozen confidence thresholds, dataset identity, and checkpoint hash are in model_metadata.json.
Validation/test reports are in ../reports; CPU/GPU timings are in ../benchmarks.
Original YOLOv5 checkpoints require the pinned original repository, not the YOLOv5u loader.
The two YOLO26 heads require independent checkpoint loads before inference fusion.
