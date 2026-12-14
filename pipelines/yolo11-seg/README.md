# yolo11-seg - fine-tuned instance segmentation on the CVAT canopy polygons

Supervised instance segmentation of chinee apple, trained end to end on the
same CVAT and SAM3 polygons as [`../dinov3-linear-probe`](../dinov3-linear-probe).
Where the probe freezes a self-supervised backbone and fits a 769 number head,
this updates every weight and predicts separated objects rather than a dense
score map.

```
CVAT polygon (x1,y1,x2,y2,...)  ->  normalised ring  ->  YOLO-seg label
frozen nothing. backbone + neck + seg head, fine-tuned from COCO weights
```

## How the annotations map onto YOLO

The CVAT export is `CVAT for images 1.1`, one `<polygon>` per plant:

```xml
<image name="DJI_20251118124919_0185_r0_c5.jpg" width="1024" height="1024">
  <polygon label="chinee_apple_matured_dry_30m" source="semi-auto"
           points="752.00,770.00,749.00,773.00,747.00,782.00,..."/>
</image>
```

YOLO-seg wants one text file per image, one line per instance, class id then
the ring as xy pairs normalised by image width and height:

```
0 0.734375 0.751953125 0.7314453125 0.7548828125 0.7294921875 0.763671875 ...
```

So the conversion is a divide by 1024 and a reorder. `cvat_to_yolo.py` does it
and the round trip is lossless: rasterising the written labels back and
comparing against the CVAT rings gives IoU 1.000000 on all 180 tiles. Four
things about this dataset are not that mechanical, and they are where a
careless conversion quietly costs you the experiment.

### The wet season exports are masks, not polygons

The dry tasks came back as `<polygon>`. The wet tasks came back as `<mask>`,
CVAT's run-length raster, which is what SAM3 produces when the annotator does
not convert it on export. 400 of the 409 wet shapes are masks.

A YOLO segmentation label is a ring, so a raster has to be traced first.
`cvat_to_yolo.py` decodes the RLE, traces the boundary with Moore neighbour
tracing, and thins the result with Douglas-Peucker at `--mask-simplify`,
default 1px. The tracer is written against numpy and scipy rather than OpenCV,
so the conversion keeps its promise of running on a laptop with no torch and no
ultralytics.

| | polygons, dry | masks, wet |
| --- | --- | --- |
| shapes | 202 | 409, of which 400 traced |
| round trip IoU, mean | 1.000000 | 0.986 |
| tiles at or above 0.90 | 180 of 180 | 255 of 260 |
| median points per ring | 310 | 209 |

Two losses are real and worth stating. **Only the largest blob of each mask is
kept.** A SAM3 mask averages 5.5 connected blobs, but the largest holds 99.4
percent of the area and the median blob is 10 pixels, so keeping the speckle
would multiply the instance count several fold to recover a fraction of a
percent of area. One annotated shape stays one YOLO instance. Four tiles fall
below 0.80 IoU, and those are masks with two genuinely large lobes where the
smaller is dropped. **Holes are not traced**, because a single ring cannot
express one, which is the same compromise the polygon path already makes.

Tracing at 1px costs 0.003 mean IoU against tracing every pixel step, and cuts
the median ring from 2073 points to 209. Pass `--mask-simplify 0` to keep the
full staircase.

**One ring per instance, no holes.** YOLO-seg carries a single closed ring, so
there is nowhere to put a hole or an ignore region. The probe exploits both: it
punches the cardboard markers out of the mask and drops boundary patches
between 10% and 50% coverage. Neither is expressible here, which forces the
marker decision into image space (below) and means boundary pixels are simply
trained as whatever side of the ring they fall on.

**Attributes are lost, and were never recorded.** `cvat_labels.json` defines
`marker_uid`, `class` (blue/pink/blank/unsure) and `partial`. The exports carry
none of them, the label element's `<attributes>` block is empty, so the task was
run without them. Nothing is dropped in conversion because nothing is there. If
the arrow colour is ever meant to become a second class, it has to be
re-annotated or joined back through `tile_markers.csv` on `marker_uid`.

**The label name differs from the docs.** The exports say
`chinee_apple_matured_dry_30m`, `annotations/ANNOTATION.md` and
`cvat_labels.json` say `chinee_apple_matured_30m`. Harmless with one class, and
the converter reads whatever is in the file, but it is worth fixing before a
second class makes the mismatch ambiguous.

**Empty tiles are not background.** 440 of the 620 tiles came back with no
polygon. That records that nobody annotated them, not that they hold no chinee
apple. YOLO trains every pixel outside a ring as background, so including those
tiles teaches the model to suppress the plants it is meant to find. Only the 180
annotated tiles are written. `--background-frac` adds them anyway, for the
ablation that demonstrates the point.

## Which YOLO, and why

**Segmentation, not detection.** Measured over the 202 annotated polygons:

| | value |
| --- | --- |
| instances | 202 over 180 tiles, 1.12 per tile |
| polygon area, median | 20% of a 1024x1024 tile |
| bounding box area, median | 27% of the tile, p95 73% |
| clipped by a tile edge | 129 / 202, 64% |
| instances under 32x32 px | 0 |

These are large, sprawling, non-convex, mostly edge-truncated canopies. A box
around one covers a quarter of the tile and says almost nothing about where the
plant is, and two such boxes score high IoU whether or not the masks agree. The
polygons are already drawn and the repo already reports mask IoU and Dice, so
`-seg` is both the cheaper and the more informative target. This is also the
opposite of the usual aerial-imagery problem: there are no small objects here at
all, so none of the small-object tricks apply.

**yolo11s-seg, with yolov8s-seg as the comparison.** YOLO11 is the current
Ultralytics segmentation line and is reported to beat v8-seg at equal parameter
count. That claim is from COCO and has not been checked on this data, so
`--model yolov8s-seg.pt` runs the same pipeline on the v8 line and settles it
here. Both families go through one code path, exactly as the probe pipeline
takes `--family dinov3` (or the ungated `dinov2` fallback) rather than carrying two copies of
itself. Run names and output folders derive from the model stem, so a v8 run
and a v11 run never collide. On size, the binding constraint is 145 training
instances over 39 source frames, not capacity, so `s` (about 10M parameters) is
the default and `n`/`m` are a sweep rather than an upgrade path. Run
`--model yolo11n-seg.pt` and `--model yolo11m-seg.pt` and report all three
before believing any one of them.

**1024px.** Tiles are 1024 native. The objects are large enough that 640 keeps
their geometry, but the class cue here is canopy texture and leaf detail on a
brown dry-season shrub, and that is what downsampling destroys. 1024 is the
default, `--imgsz 640` is about 2.5x faster and is the honest speed comparison.

**Vertical flips and full rotation.** Ultralytics ships `flipud=0.0` and
`degrees=0.0` because COCO photographs have a ground plane. These are nadir UAV
frames with no canonical up, so both are turned on. At 130 training tiles that
matters more than the model size does.

A note for publication: Ultralytics is AGPL-3.0, which reaches any code you
distribute that links it. The other pipelines in this repo are Apache or
CC-BY-NC backbones, so this one is the only directory with that constraint.

## Where the code lives

The conversion, training and scoring code is shared with
[`../yolov8-seg`](../yolov8-seg) and lives in the repo-root
[`yoloseg`](../../yoloseg) package, beside `backbones` and `metrics`. The
scripts in this directory are entry points that set the default model, so a fix
reaches both families at once.

## Files

| file | purpose |
| --- | --- |
| `cvat_to_yolo.py` | CVAT exports to a YOLO-seg dataset, split by source frame. `--dry-run` reports the geometry with no writes. Needs only pillow and numpy. |
| `train_yolo.py` | Fine-tune and validate. `--show-config` prints every setting and loads no torch. |
| `evaluate.py` | Re-score with the shared `metrics` package on the shared grid. `--self-test` checks the metric plumbing with no model. |
| `yolo_colab.ipynb` | The whole loop end to end on a free T4. The notebook calls the scripts above rather than reimplementing them, so a run there and a run on the command line train the same model. |

## Run

```bash
# wet season
P=../../datasets/matured-wet-30m/processed
python cvat_to_yolo.py --zips "$P/wet_batch_*.zip" --tiles $P --crib $P/tile_markers.csv \
    --out yolo_dataset
python train_yolo.py --data yolo_dataset --model yolov8s-seg.pt   # the v8 line

# dry season
P=../../datasets/matured-dry-30m/processed
python cvat_to_yolo.py --zips "$P/batch_*.zip" --tiles $P --crib $P/v1/tile_markers.csv \
    --out yolo_dataset
python train_yolo.py --data yolo_dataset
python evaluate.py --weights runs/yolo11s-seg_1024px/weights/best.pt --data yolo_dataset
python -m metrics.render eval_out/metrics.json --format md
```

The conversion is worth checking before booking a GPU:

```bash
python cvat_to_yolo.py --zips "$P/batch_*.zip" --tiles $P --dry-run
python evaluate.py --self-test
```

## The cardboard has to come out of the imagery

The field markers are white cardboard that exists only because this was a
ground-truthing flight, and each board was placed beside its target plant. They
are 0.12% of annotated mask area, which is why the probe can afford to drop
those pixels in label space, but each board is about 166x171px, roughly 2.7% of
a tile, and usually sits just outside the canopy it marks.

A detector sees the whole tile at once, so it can learn "cardboard, therefore
canopy next to it" and then score well on this set and find nothing on an
unmarked flight. A single-ring polygon cannot express an ignore region, so
`cvat_to_yolo.py` overwrites each board with texture copied from one box-height
away in the same tile, which keeps local texture statistics roughly intact
rather than swapping a white constant for a grey one. `--keep-markers` disables
it and is the ablation that measures how much the boards were worth.

## Scoring, and why there are two instance numbers

Ultralytics prints its own mask mAP, but it runs its own NMS and matches at full
resolution, while every other pipeline here is scored by `metrics/` on a 32x32
patch grid. Putting both in one table would read as a comparison and would not
be one, so `train_yolo.py` records the Ultralytics figures in
`train_summary.json` and `evaluate.py` writes the comparable ones to
`metrics.json`.

`metrics.instance_map` builds instances from connected components, because a
per-patch probe has no notion of an object. That is the right call for the probe
and the wrong one for a detector, since it merges two adjacent canopies and
discards exactly the instance separation that justifies training one. So
`evaluate.py` reports both, under `instance`:

- `mAP_50_95`, connected components, comparable with the probe
- `native_mAP_50_95`, YOLO's own instances, same 101-point AP convention

### The component metric cannot reach 1.0

Feed the ground truth back in as a perfect prediction and score it the
component way, and it does not score 1.0, because components cannot separate
canopies that touch. On the 17 held-out frames:

| scoring grid | smooth, min_size | perfect prediction scores | instances resolved |
| --- | --- | --- | --- |
| 32x32 | 1, 8 (the probe's tuned default) | **0.605** mAP, 0.842 AP@0.50 | 49 of 57 |
| 32x32 | 0, 4 | 0.927 mAP, 0.960 AP@0.50 | 55 of 57 |
| 64x64 | 1, 8 | 0.755 mAP, 0.911 AP@0.50 | 53 of 57 |
| 1024px | 0, 4 | 0.852 mAP, 0.867 AP@0.50 | 67 of 57 |

So dinov3-linear-probe's instance mAP of 0.147 should be read against a ceiling
of 0.605, not against 1.0. It is about 24% of what that metric can award, not
15%. The `smooth=1` closing that the probe needed in order to stop fragmenting
its own canopies is itself costing a third of the ceiling by merging real
neighbours, and at 1024px the metric starts inventing instances, 67 components
for 57 plants, by splitting single canopies at narrow waists.

`evaluate.py` recomputes this ceiling on whatever split and settings it is given
and writes it into `metrics.json` as `component_ceiling_mAP_50_95`, so the
figure never travels without its bound.

## What to expect

No trained numbers yet, so this directory has no measured baseline row. Two
predictions worth recording in advance, because they are what the experiment is
for:

**Instance mAP should beat the probe's 0.147 clearly.** A detector has the
spatial prior the probe lacks, which the probe's own README names as the
principled fix. If it does not, the 180 tile dataset is the binding constraint
and the next move is more annotation, not more model.

**Patch AP may well lose to the probe's 0.805.** A frozen DINOv3 backbone saw
142M images, this fine-tunes from COCO on 130 tiles. Being beaten per-patch
while winning per-instance is the expected and informative outcome, not a
contradiction, and it is the argument for a light convolutional decoder on
frozen DINO features as a third design.

## Honest limits

**Sparse annotation is the floor on all of this.** Only the plant each cardboard
pointed at was annotated. Where a tile holds unmarked chinee apple, those pixels
are trained as background, and the model is penalised at evaluation for finding
them. This depresses precision and the true precision is unknown, not merely
unmeasured. Nothing in this pipeline fixes it, it needs exhaustive annotation of
a subset of tiles to even quantify.

**57 held-out instances.** Every figure from this split carries wide error bars.
Re-run with `--seed 1`, `--seed 2` and so on and report the spread, which is
what `cvat_to_yolo.py` records the seed in `split.json` for.

**Grouping the split by source frame is necessary and not sufficient.** Tiles
are cut 8x6 from one 8192x5460 frame and the bottom row overlaps the row above
by 684px, so splitting over tiles leaks outright. Grouping by frame stops that,
and does not stop the frames overlapping each other.

A Zenmuse P1 at 30 m with the 35 mm lens covers about 30.8 by 20.5 m, and
consecutive frames sit a median 4.1 m apart, so neighbours share 80 percent or
more of their ground. Every number on the dry and wet YOLO pages was produced
without this fix and should be read as an upper bound.

```bash
python ../../annotations/spatial_blocks.py --dataset matured-wet-30m --buffer 100
python cvat_to_yolo.py ... --blocks "$P/frame_blocks.csv" --val-groups block_03
```

`--val-groups` names the held-out block, so the site swap can be run in both
directions rather than left to a shuffle.

## Training on the probe's splits

The published comparison was not paired. The wet probe was scored on 13 frames
and 149 plants and this detector on 12 frames and 113 plants, and the detector
was never site held out at all, so the two columns measured different test sets
as much as they measured different models.

`../../splits/*.json` holds the probe's splits as explicit frame lists, written
by `../dinov3-linear-probe/export_splits.py` and committed, so the detector can
be handed the probe's own split with no coordination.

```bash
P=../../datasets/matured-wet-30m/processed
TEST=$(python -c "import json;print(' '.join(json.load(open('../../splits/matured-wet-30m.json'))['site held out, block_01']['test']))")

python ../../yoloseg/cvat_to_yolo.py --zips "$P/wet_batch_*.zip" --tiles $P \
    --crib $P/tile_markers.csv --out yolo_dataset --val-groups $TEST --symlink
python ../../yoloseg/train_yolo.py --data yolo_dataset --epochs 300 --seed 0 \
    --no-val --cache ram --fast --resume
python ../../yoloseg/evaluate.py --weights runs/*/weights/last.pt --data yolo_dataset \
    --split val --thresh-from-train
```

Note the three details that make the comparison fair.

**`--val-groups` with no `--blocks`.** The split unit is then the source frame,
and the held-out frames are exactly the ones the probe held out. Passing
`--blocks` as well would regroup them and undo the pairing.

**`--thresh-from-train` is not optional.** It costs one extra inference pass over
the training split and fits the decision threshold there. Without it the detector
keeps a threshold chosen on the split being scored while the probe does not, and
every column from precision rightwards flatters the detector. Measured on the
probe, that practice was worth up to 0.110 of mask IoU on the dry season.

**`--no-val` and `last.pt`.** The YOLO `val` split is the probe's test split, so
per-epoch validation would choose `best.pt` and stop early on the frames being
scored, the same leak as the threshold one moved to the checkpoint. With
`--no-val` the run trains a fixed number of epochs and reports the last one. It
also removes most of the run time on the wet `block_01` direction, where the
held-out split is twice the size of the training split. Earlier detector rows
used `best.pt` selected on val and are not comparable to these.

`a2_paired_colab.ipynb` does the whole thing on Colab and prints a JSON block to
paste back. It writes runs to Drive, skips finished ones and resumes interrupted
ones, so a disconnect costs one epoch rather than the session. An L4 runtime is
the sweet spot: batch 8 at 1024 px and enough CPU cores to keep up with the
augmentation, which is what a free T4's two cores cannot do.
