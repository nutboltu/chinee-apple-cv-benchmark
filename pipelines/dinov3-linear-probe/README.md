# dinov3-linear-probe — logistic regression head on frozen DINO tokens

Supervised localization of chinee apple, trained on the CVAT and SAM3 polygon
annotations. The backbone is frozen and never fine-tuned. The only thing
trained is a 769 number head, so this runs on a free Colab T4 in minutes.

```
tile + polygons -> mask -> patch-grid coverage -> {positive, negative, ignore}
frozen ViT patch tokens -> L2 norm -> logistic regression -> p(weed)
```

Contrast with [`../dinov3-kmeans-cluster`](../dinov3-kmeans-cluster), which needs no labels
but requires a human to pick the right cluster every time. This pipeline needs
labels once and then runs unattended.

## Why logistic regression

A strong self-supervised backbone is trained so that a straight line separates
classes in feature space, which is what "linear probe" measures. Over 20
configurations, five heads by two resolutions by two smoothing settings, patch
AP spans only 0.758 to 0.771. A random forest and a small MLP land within noise
of logistic regression, so the simplest of equals wins. Run `compare.py` to
reproduce that table on your own split.

`compare.py` ranks those configurations on an inner validation fold carved out
of the training frames, never on the test split, and prints that column as
`rankAP` beside the test column. Reading a winner off the test column is
selection bias even when the winner is not the top row, which is what the
earlier version of this script invited. On the dry set the inner fold picks
logistic regression at 448 px, the configuration this pipeline uses. The test
column would have picked the MLP at 448 px instead.

## Files

| file | purpose |
| --- | --- |
| `train_probe.py` | CVAT polygons to a trained head. `--dry-run` reports label geometry with no backbone. |
| `predict.py` | Run a trained head on any imagery. Heatmap, mask, overlay and a plant list. |
| `compare.py` | Score several heads and resolutions on one split so rows are comparable. |
| `ablate_labels.py` | Train the same head under every label-transfer rule on cached tokens, scored against one frozen evaluation set. |
| `threshold_audit.py` | Score one model at a training-fitted and a test-fitted threshold, so the difference between them is measured rather than assumed. |
| `probe_colab.ipynb` | The whole loop end to end on a free GPU. |

Scoring comes from the shared [`metrics`](../../metrics) package, and features
from the shared [`backbones`](../../backbones) package.

## Two seasons, two shape kinds

The pipeline runs on either dataset. What differs is how CVAT exported the
annotations, and it is not cosmetic.

| | `matured-dry-30m` | `matured-wet-30m` |
| --- | --- | --- |
| CVAT exports | `batch_*.zip` | `wet_batch_*.zip` |
| Shapes | 202 polygons | 400 masks, 9 polygons |
| Annotated tiles | 180 of 620 | 260 of 300 |
| Source frames | 56 | 41 |

SAM3 produces a raster mask. CVAT writes it out as a `<mask>` element holding a
run-length encoding unless the annotator converts it to a polygon first, which
happened on the dry tasks and not on the wet ones. `read_cvat_zips` reads both
kinds and `tile_mask` rasterises either, so a tile may freely hold a mix.

This mattered more than it sounds. A reader that takes only `<polygon>` finds 9
shapes in the wet export instead of 409, and nothing raises, because an export
with no polygons is indistinguishable from a task nobody annotated. The
`yolo11-seg` converter cannot consume masks at all, so it now refuses the wet
export rather than quietly building a dataset from 2 percent of the labels.

## Run

```bash
# wet season
P=../../datasets/matured-wet-30m/processed
python train_probe.py --zips "$P/wet_batch_*.zip" --tiles $P --crib $P/tile_markers.csv

# dry season
P=../../datasets/matured-dry-30m/processed
python train_probe.py --zips "$P/batch_*.zip" --tiles $P --crib $P/v1/tile_markers.csv

python predict.py --probe probe_out/probe.joblib --image my_tile.jpg --out preds
python compare.py --zips "$P/batch_*.zip" --tiles $P --img-sizes 448 768
```

Add `--dry-run` to either training command to report the label geometry without
loading a backbone. It is the fastest way to confirm a new export was read
properly, because it prints the shape counts.

```
annotated tiles in export : 260
shapes                    : 409  (9 polygons, 400 masks)
```

The scripts default to DINOv3. Loading it needs both Meta's code and the
checkpoint, so clone the repo and point at your weights. DINOv2 remains
loadable through `--family dinov2` as an ungated way to exercise the pipeline
without the gated weights, but it is no longer a comparator and no reported
number uses it.

```bash
pip install torchmetrics termcolor omegaconf ftfy
git clone https://github.com/facebookresearch/dinov3.git /content/dinov3
... --family dinov3 --repo /content/dinov3 --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth
```

Those four packages are not optional. Meta's `hubconf.py` imports their
segmentation and dinotxt heads, so loading even a plain ViT-B/16 backbone pulls
in `torchmetrics` and `termcolor`, and fails with `ModuleNotFoundError` without
them.

The notebook defaults to DINOv3 and clones the repo for you.

## Where results go

Locally, wherever `--out` points. In the notebook, predictions are written to
`/content` first and then copied to Drive in one step, under
`MyDrive/chinee-apple/predictions/<date>_<backbone>_<resolution>/`, with a zip
of the same run beside it. Writing hundreds of small files straight to a
mounted Drive is slow, and a timestamped folder means runs never overwrite each
other and stay identifiable months later.

## Measured baseline

DINOv3 ViT-B/16 at 448px, decision threshold fitted on training cells. Means
over five paired splits per season, three by-photograph seeds and both
site-held-out directions.

| level | metric | dry | wet |
| --- | --- | --- | --- |
| patch | AP | 0.746 | 0.970 |
| patch | F1 | 0.733 | 0.941 |
| mask | IoU / Dice | 0.474 / 0.600 | 0.793 / 0.868 |
| instance | mAP@[.50:.95] | 0.117 | 0.270 |

The single honest headline is the site-held-out mean, 0.706 patch AP on the dry
season and 0.953 on the wet one. Anything from a by-photograph split is an upper
bound, because the frames overlap.

## Capacity does not help

ViT-L/16 is 3.5x the parameters of ViT-B/16, 303.2M against 85.7M, with
1024-dimensional tokens on the same 28x28 grid. Under an identical protocol it
gains 0.008 patch AP on the dry set and 0.002 on the wet set, and loses 0.011
and 0.009 of mask IoU. Per-split differences run from -0.012 to +0.038, so the
sign is not stable, and extraction costs 2.8x as much per tile.

```bash
python ablate_labels.py ... --arch dinov3_vitl16 --weights /path/vitl16.pth \
    --variants full --no-sweep --out vitl_out
```

So the representation is not the binding constraint on this task. The labels
are, which is what the label ablation above found independently.

## Three things that decide whether those numbers mean anything

**Grouping the split by source frame is necessary and not sufficient.** Tiles
are cut 8 by 6 from one frame and the bottom row overlaps the row above by 684
px, so a random split over tiles leaks outright. Grouping by frame stops that.

It does not stop the frames overlapping each other, which is the larger leak. A
Zenmuse P1 at 30 m with the 35 mm lens covers about 30.8 by 20.5 m, and
consecutive frames sit a median 4.1 m apart, so neighbours share 80 percent or
more of their ground. On the wet split every one of the 13 held-out frames sat
within 4.2 m of a training frame, so the same plants were on both sides.

Run `annotations/spatial_blocks.py` and pass `--blocks`. It reads each frame's
EXIF GPS, joins frames closer than one footprint into a block, and the split
then groups by patch of ground. Both datasets have two sites about 23 km apart,
so a genuinely clean holdout exists for each. Any number produced without
`--blocks` is an upper bound.

```bash
python ../../annotations/spatial_blocks.py --dataset matured-wet-30m --buffer 100
python train_probe.py ... --blocks "$P/frame_blocks.csv"
```

**Empty tiles are not negatives.** 440 of 620 tiles came back unannotated, but
that means nobody annotated them, not that they hold no chinee apple. All
negatives are drawn from inside annotated tiles. Using the empty ones as
background costs 0.077 patch AP, 0.159 mask IoU and 0.051 instance mAP on the
dry set, measured by `ablate_labels.py` over five matched splits. It is the one
label rule in this pipeline that pays for itself.

**Instance mAP is far below patch AP.** This is a good per-patch classifier and
a weak instance detector, because the head has no spatial prior and canopies
fragment. A light convolutional decoder over the token grid is the principled
fix, not threshold tuning.

**The threshold is a choice, not a measurement.** AP and ROC AUC integrate over
every threshold. Precision, recall, F1, mask IoU, Dice and every instance score
are read off one operating point, and runs before December 2026 took that point
from the split they were scoring, which hands those six numbers the answers.
`threshold_audit.py` measures what it was worth. On the wet set almost nothing,
0.002 of mean mask IoU and at most 0.011 on any split. On the dry set it
mattered: mean recall fell 0.097 and mean Dice fell 0.040 once the threshold was
fitted on the training cells, and on the dry small-site hold-out the test-fitted
threshold dropped from 0.657 to 0.353 and bought 0.110 of mask IoU. Patch AP and
ROC AUC did not move at all, on any split, in either season. `metrics.report`
now names the source in `patch["threshold_source"]` and warns when it is the
test split.

## What the label transfer is actually worth

`ablate_labels.py` trains the same logistic head under each label rule on the
same cached tokens, and scores every variant against one frozen evaluation
label set per split, so the comparison measures the model rather than the
labels moving. Five splits per season, three by-photograph seeds and both
site-held-out directions. The decision threshold comes from the training cells,
never the test split.

Four of the five rules change nothing. Means over the five splits, dry then wet.

| label rule | dry AP / IoU / mAP | wet AP / IoU / mAP |
| --- | --- | --- |
| Full rule, as published | 0.746 / 0.474 / 0.117 | 0.970 / 0.793 / 0.270 |
| No ignore band, majority label at 0.50 | 0.747 / 0.484 / 0.120 | 0.968 / 0.796 / 0.275 |
| Centre-pixel label | 0.747 / 0.485 / 0.120 | 0.969 / 0.797 / 0.277 |
| Soft labels on coverage | 0.748 / 0.480 / 0.121 | 0.968 / 0.794 / 0.272 |
| Marker cells not ignored | 0.748 / 0.480 / 0.120 | 0.969 / 0.792 / 0.267 |
| Unannotated tiles used as background | 0.669 / 0.315 / 0.066 | 0.963 / 0.734 / 0.236 |

The ignore band, the centre-pixel alternative, soft labels and masking the
cardboard all land within 0.011 of the full rule on every metric, in both
seasons, and several of them are marginally ahead. Sweeping the two coverage
thresholds over nine pairs moves patch AP by at most 0.004 on dry and 0.001 on
wet. So the boundary-aware part of the rule is a reasonable default, not a
source of accuracy, and the pipeline should not be described as if it were.

The one rule that earns its place is refusing to treat unannotated tiles as
background. It is worth 0.077 patch AP on the dry set, where 440 of 620 tiles
sat in a CVAT task with nothing drawn, and 0.007 on the wet set, where only 40
of 300 did. The size of the gain tracks how much of the data is unlabelled
rather than empty, which is the shape a positive-unlabelled problem has.

```bash
P=../../datasets/matured-wet-30m/processed
python ablate_labels.py --zips "$P/wet_batch_*.zip" --tiles $P \
    --crib $P/tile_markers.csv --blocks $P/frame_blocks.csv \
    --dataset matured-wet-30m --family dinov3 --repo /path/dinov3 \
    --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth
```

Tokens are cached under `.feature_cache/<dataset>_<family>_<size>px`, about
2 MB a tile, so the backbone runs once and later experiments on the same tokens
cost only their fits.
