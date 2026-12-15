# chinee-apple-cv-benchmark

[![dinov3-kmeans-cluster](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nutboltu/chinee-apple-cv-benchmark/blob/main/pipelines/dinov3-kmeans-cluster/kmeans_colab.ipynb)
[![dinov3-linear-probe](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nutboltu/chinee-apple-cv-benchmark/blob/main/pipelines/dinov3-linear-probe/probe_colab.ipynb)
[![yolo11-seg](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nutboltu/chinee-apple-cv-benchmark/blob/main/pipelines/yolo11-seg/yolo_colab.ipynb)
[![yolo11-seg A2 paired](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nutboltu/chinee-apple-cv-benchmark/blob/main/pipelines/yolo11-seg/a2_paired_colab.ipynb)
[![yolov8-seg](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nutboltu/chinee-apple-cv-benchmark/blob/main/pipelines/yolov8-seg/yolov8_colab.ipynb)


PhD research repository for evaluating computer-vision models on detecting
**Chinee apple** (*Ziziphus mauritiana*) - a Weed of National Significance in
Australia that invades rangelands and pastures and is difficult to distinguish
from surrounding vegetation in aerial and ground imagery.

Each subdirectory is a self-contained experiment: a single model family, its
runtime, and the scripts used to evaluate it on Chinee apple imagery.

## Experiments

| Directory | Model | Task | Status |
| --- | --- | --- | --- |
| [`pipelines/dinov3-kmeans-cluster/`](./pipelines/dinov3-kmeans-cluster) | DINOv3 ViT | **Annotation-free.** KMeans over frozen patch tokens, then a human picks which cluster is the weed, once per run. Needs no labels, but needs a person every time. | Stage 1 |
| [`pipelines/dinov3-linear-probe/`](./pipelines/dinov3-linear-probe) | DINOv3 ViT-B/16 and ViT-L/16 | **Supervised.** Logistic-regression head on frozen tokens, trained on the CVAT and SAM3 polygons. Trains once, then runs unattended. Patch AP 0.75 dry and 0.97 wet, instance mAP 0.12 and 0.27, over five paired splits a season. | Trained |
| [`pipelines/yolo11-seg/`](./pipelines/yolo11-seg) | YOLO11-seg | **Supervised, fine-tuned.** Instance segmentation trained end to end on the same CVAT and SAM3 polygons. Nothing frozen, so it has the spatial prior the probe lacks and predicts separated plants rather than a dense score map. | Scripted, not yet trained |
| [`pipelines/yolov8-seg/`](./pipelines/yolov8-seg) | YOLOv8-seg | **Supervised, fine-tuned.** The same pipeline on the previous Ultralytics line, sharing one implementation through the root `yoloseg` package. Exists to test, on this data, the claim that YOLO11 beats v8-seg at equal parameter count. | Scripted, not yet trained |
| [`pipelines/dinov3-cafe/`](./pipelines/dinov3-cafe) | DINOv3.txt ViT-L/16 + CAFe-DINO | **Open-vocabulary, no training.** Text prompts such as "chinee apple" against cost-aggregated DINOv3 text-image similarity, giving full-resolution masks. Add a class by changing the prompt, not by retraining. The notebook also carries an older CLS-saliency demo and a crop-based probe, both superseded by dinov3-linear-probe. | Exploratory |
| [`triage/`](./triage) | - (Pillow only) | **Pre-annotation triage.** Narrows thousands of UAV frames to the ones actually containing chinee apple, before anything reaches CVAT. EXIF/GPS manifest → GPS dedup (~84% frame overlap, so ~2/3 are redundant) → one threaded proxy pass → bulk keep/skip in an HTML page or contact sheets → list of originals to annotate. | Tool |
| [`annotations/`](./annotations) | - | **Dataset preparation.** Tiles 8192x5460 stills into 1024x1024, detects the cardboard ground-truth markers, keeps only tiles containing one, batches them for CVAT, and filters the finished exports down to annotated frames. | Tool |
| [`metrics/`](./metrics) | - | **Shared metrics.** Backbone-agnostic patch, mask and instance scoring (AP, IoU, Dice, COCO mAP) so every pipeline reports comparable numbers. | Shared |

More experiments (e.g. supervised detectors, segmentation backbones,
fine-tuned classifiers) will be added as sibling directories.

## Layout

```
chinee-apple-cv-benchmark/
├── README.md            ← you are here
├── annotations/         ← tiling, marker detection, CVAT task prep and export
├── datasets/            ← imagery (gitignored, not in the clone)
│   └── matured-dry-30m/
│       ├── raw/         ← source stills
│       └── processed/   ← tiles, batches, CVAT exports
├── backbones/           ← shared DINO loading + patch tokens
├── metrics/             ← shared scoring, used by every pipeline
├── splits/              ← the probe's splits as frame lists, so pipelines pair up
├── pipelines/           ← one folder per model/approach
│   ├── dinov3-kmeans-cluster/  annotation-free, pick a cluster
│   ├── dinov3-linear-probe/    trained on CVAT + SAM3 polygons
│   ├── yolo11-seg/             fine-tuned instance segmentation
│   ├── yolov8-seg/             the same, on the YOLOv8 line
│   └── dinov3-cafe/            open-vocabulary, prompted with text
├── tools/               ← not pipelines
│   └── colab-ssh/         SSH into a Colab VM
└── triage/              ← pre-annotation frame triage
```

The imagery is deliberately outside git. Clone the repo, then point the
scripts at wherever you keep `datasets/`.

## Adding a new pipeline

1. Create a directory under `pipelines/` named after the model or approach.
2. Include a short README covering the model, the dataset split, how to run
   it, and what it produces.
3. Pin dependencies in a local `requirements.txt` so runs stay reproducible.
4. Take features from `backbones/` and score with `metrics/` rather than
   rolling your own, so results stay comparable across pipelines.
5. Add a row to the table above.

## Target weed

Chinee apple (*Ziziphus mauritiana*) - thorny shrub / small tree, dense
canopy, small ovate leaves. Visual cues used by these experiments include
leaf shape, canopy texture, and (where in season) fruit colour.
