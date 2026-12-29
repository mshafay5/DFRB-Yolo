# Reproducibility

The code follows the text of the paper. This page lists what the paper fixes, what it leaves open, and what is missing.

## Stated in the paper

| Setting | Value |
|---|---|
| Block | after the neck C3k2 stages at P3 and P4; local ratio 0.75 and 0.50; wide kernel 9x9; γ starts at 0.001 |
| Epochs | 100 |
| Ablation seeds | 42, 123, 2024 |
| Canopy weights | Low 1, Mid 2, High 3 |
| Partitions | by plant; Fold 1 is the fixed test set |
| Environment | RTX 4090, Python 3.9.23, PyTorch 2.7.1, Ultralytics 8.4.44 |

This repository pins Ultralytics 8.4.45. Version 8.4.44 was withdrawn from PyPI because `YOLO("model.pt").train()` could
skip the pretrained weights. The scripts always pass the weights explicitly, which loads them in both versions.

## Not stated, so chosen here

| Setting | Choice | Change it with |
|---|---|---|
| Image size, batch size | 640, 16 | `--imgsz`, `--batch` |
| Optimiser, learning rate, augmentation | Ultralytics defaults | |
| Seed of single runs | 42 | `--seed` |
| Checkpoint to evaluate | `last.pt` | `--checkpoint best` in `run_experiments.py` |
| Confidence and NMS IoU for counting | 0.25, 0.7 | `--conf`, `--iou` |
| Channels in local-only and wide-only variants | the single branch gets all channels | |
| Variance in Lin's coefficient | 1/n, as in Lin (1989) | |

Ultralytics selects `best.pt` on the `val` partition. The paper has no separate validation partition, so here `val` is the
held-out partition and `best.pt` has seen it. `last.pt` avoids that.

The text places both blocks before detection, so the P4 head reads the P4 block. The network diagram in Figure 3 draws
the P4 head from the C3k2 stage instead. The code follows the text.

## Not included

- Trained weights.
- The full NutriTrack dataset and the partition lists of the public benchmarks. See [DATASETS.md](DATASETS.md).
- RT-DETR-r18vd and Faster R-CNN training. [detection-benchmarking](https://github.com/mshafay5/detection-benchmarking)
  trains RT-DETR R18 and Faster R-CNN R50-FPN v2, with its own protocol.

Training on several GPUs at once has not been tested.
