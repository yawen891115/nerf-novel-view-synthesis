# NeRF: novel view synthesis

A PyTorch implementation of [Neural Radiance Fields](https://arxiv.org/abs/2003.08934) for Blender-format scenes: a
positional-encoded MLP predicts density and view-dependent color, a coarse model guides importance sampling for a fine
model, and volume rendering turns both into images and depth maps. Training logs go to TensorBoard; evaluation reports
PSNR, SSIM and LPIPS; `render_video.py` renders a camera orbit.

*Written in 2026 from the paper; the repository records no training run or benchmark numbers.*

## Quick start

```bash
pip install -r requirements.txt
python scripts/make_toy_scene.py --out data/toy_scene           # a small generated scene, no download
python train.py --config configs/smoke.yaml --device cpu
python evaluate.py --expdir logs/smoke --lpips none --device cpu
```

For the Blender Lego scene (`data/nerf_synthetic/lego`, or `bash scripts/download_blender.sh`):

```bash
python train.py --config configs/lego_paper.yaml
python evaluate.py --expdir logs/lego_paper --split test --testskip 1 --lpips vgg
python render_video.py --expdir logs/lego_paper --frames 120
```

| Config | Resolution | Samples (coarse + fine) | Steps |
|---|---:|---:|---:|
| `lego_paper.yaml` | 800 × 800 | 64 + 128 | 500,000 |
| `lego_quick.yaml` | 400 × 400 | 64 + 64 | 100,000 |

Re-running a training command resumes from the latest checkpoint (model, optimizer, step and RNG state); changing the
recipe needs a new `expname`. `evaluate.py` writes `metrics.json` with per-image and mean scores plus the checkpoint and
data hashes.

## Results

This repository records no Lego training run. The paper reports 32.54 PSNR, 0.961 SSIM and 0.050 LPIPS for Lego
(Table 4); those are the authors' numbers, not measurements of this code. Run the commands above to produce your own.
`pytest` runs 21 tests on CPU (13 seconds), including a train, resume, evaluate and render cycle on a generated scene.

## Layout

| Path | Contents |
|---|---|
| `nerf/` | Data and rays, encoding, MLP, sampling, rendering, metrics, checkpoints |
| `train.py`, `evaluate.py`, `render_video.py` | Entry points |
| `configs/`, `scripts/`, `tests/` | Settings, toy-scene and download helpers, tests |

Based on [bmild/nerf](https://github.com/bmild/nerf) and [yenchenlin/nerf-pytorch](https://github.com/yenchenlin/nerf-pytorch);
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). An earlier implementation is at
[commit 25fe4d6](https://github.com/yawen891115/nerf-novel-view-synthesis/tree/25fe4d69078ff7581e478629b3da192b1c854fca).
