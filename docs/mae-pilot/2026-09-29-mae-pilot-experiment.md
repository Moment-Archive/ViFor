# MAE reconstruction-error pilot

This pilot verifies the complete pipeline with three images per group:

- `real`: three COCO 2017 validation images
- `fake`: three Stable Diffusion 2.1 generated images
- `local_edit`: three SAGI-D validation `sp` images, each with a ground-truth mask

The sample list and provenance are recorded in `experiments/pilot_manifest.csv`.
Nine samples are only for checking the pipeline; they are not enough for a
statistical conclusion about the three populations.

Data sources:

- COCO 2017: <https://cocodataset.org/#download> (three validation images are
  fetched from the `merve/coco` Hugging Face mirror because the official host
  has a TLS certificate mismatch on this machine)
- Stable Diffusion 2.1 samples:
  <https://huggingface.co/datasets/Doub7e/stable-diffusion-2-1_obj15_set4_seed100-rectified>
- SAGI-D: <https://www.kaggle.com/datasets/giakop/sagi-d>

To reproduce the local sample folder:

```bash
python scripts/prepare_pilot_data.py
```

The Kaggle CLI may request `kaggle auth login` if anonymous public downloads
are not available in a later client version.

## Run

```bash
conda activate localing_edit
cd /home/deepfake/localing_edit/mae

python scripts/run_pilot_experiment.py \
  --checkpoint checkpoints/mae_visualize_vit_large.pth \
  --model mae_vit_large_patch16 \
  --repeats 8 \
  --device auto
```

Use `--device cpu` if CUDA is unavailable. The default `--device auto` selects
CUDA only when the installed PyTorch build supports it.

## Measurement

For seed `k`, `M_k(p)` is 1 only when pixel `p` belongs to a masked MAE patch.
The saved error map is

```text
E(p) = sum_k M_k(p) * mean_RGB(|x_ori(p) - x_hat_k(p)|)
       -------------------------------------------------
                         sum_k M_k(p)
```

The primary scalar, `masked_region_mae_repeated`, averages all masked-pixel
error observations across the repeated masks. Padding pixels are excluded.

For SAGI-D, the runner additionally reports:

- `gt_inside_mae`, `gt_outside_mae`, and their ratio
- pixel AUROC and average precision
- diagnostic oracle-best F1 and IoU

Oracle F1/IoU select a threshold from the same image and must not be reported as
final test performance. In the full experiment, select one localization
threshold on a validation split and freeze it for the test split.

## Outputs

`outputs/pilot/all_results.csv` contains one row per image and
`outputs/pilot/group_summary.csv` contains group mean/sample standard deviation.
Each image directory contains:

- `comparison.png`: original, one-seed `x_vis`, aggregated reconstruction,
  error heatmap, overlay, and (for SAGI-D) the ground-truth mask
- `pixel_error_heatmap.png` and `patch_error_heatmap.png`
- `metrics.json` and `per_seed_metrics.csv`
- `pixel_error.npy` for subsequent numerical analysis

The fixed heatmap scale defaults to `[0, 0.5]` RGB intensity error for every
image. Do not min-max normalize each image separately when comparing groups.
