# FLAME

This repository contains the FLAME code needed for inference, evaluation, and training.

## 1. Install

```bash
conda create -n flame python=3.10 -y
conda activate flame
pip install -r FLAME/requirements.txt
```

## 2. Prepare checkpoints

Prepare the SAM2 base checkpoint:

```text
FLAME/sam2configs/sam2.1_hiera_base_plus.pt
```

Download the [FLAME-v2s checkpoint and configuration (v0.2.0)](https://github.com/phoenixnir/FLAME/releases/tag/v0.2.0).
The inference and evaluation scripts detect v2s from the checkpoint and generate
the extra image views automatically. Keep the input size at 512 pixels.

If you previously downloaded [v0.1.0](https://github.com/phoenixnir/FLAME/releases/tag/v0.1.0),
the weights have the same filename. Save a copy before running these commands
if you need the earlier weights. The JSON configuration is unchanged.

Run from the repository root.

```bash
mkdir -p FLAME/checkpoints
wget -O FLAME/checkpoints/flame_g2_ladmulti_sam2.pth \
  https://github.com/phoenixnir/FLAME/releases/download/v0.2.0/flame_g2_ladmulti_sam2.pth
wget -O FLAME/checkpoints/model_params.json \
  https://github.com/phoenixnir/FLAME/releases/download/v0.2.0/model_params.json
```

SHA-256 checksums

```text
0a7925ea975cef27c0b4ae1fd881d844533b42af427402834cdc9f0950b5a3b8  flame_g2_ladmulti_sam2.pth
e46391983ca732313d1dc306e14ef3799c67a5bdf899a54a5fac8fef7e87ed42  model_params.json
```

## 3. Prepare data

The default dataset configuration is:

```text
FLAME/configs/datasets_default.json
```

Edit `data_root` and/or each dataset `path` in this file to match your local dataset layout. Relative dataset paths are resolved under `data_root`.

The default config contains training and validation entries for MagicBrush and SID:

```text
data/
  magicbrush_multiedit_train/
  magicbrush_multiedit_val/
  sid_train/
  sid_validation/
```

Each dataset directory should follow the expected FLAME dataset structure used by `LocalForgeryDataset`.

## 4. Train and validate

By default, `train.py` uses `FLAME/configs/datasets_default.json` for both training and validation:

```bash
python FLAME/train.py \
  --dataset_config FLAME/configs/datasets_default.json \
  --sam_config FLAME/sam2configs/sam2.1_hiera_b+.yaml \
  --sam_ckpt FLAME/sam2configs/sam2.1_hiera_base_plus.pt \
  --sam_backend sam2 \
  --img_size 512 \
  --train_force_resize \
  --val_force_resize
```

For all available training options, run:

```bash
python FLAME/train.py --help
```

## 5. Evaluate one dataset directory

```bash
python FLAME/test_dataset.py \
  --dataset /path/to/dataset \
  --model FLAME/checkpoints/flame_g2_ladmulti_sam2.pth \
  --config FLAME/checkpoints/model_params.json \
  --output FLAME/outputs/eval_run \
  --device cuda
```

## 6. Run single-image inference

```bash
python FLAME/test.py \
  --image path/to/edited_image.png \
  --source path/to/original_image.png \
  --mask path/to/ground_truth_mask.png \
  --model FLAME/checkpoints/flame_g2_ladmulti_sam2.pth \
  --config FLAME/checkpoints/model_params.json \
  --output FLAME/outputs/prediction.png \
  --device cuda
```

`--source` and `--mask` can be omitted if unavailable.

## License

The FLAME source code and project-authored configuration files are licensed
under the [Apache License 2.0](LICENSE). This grant also covers the
project-authored code at commit
[`5d3d42f32934d64a898fd4fd05a815a9a3e32ebf`](https://github.com/phoenixnir/FLAME/commit/5d3d42f32934d64a898fd4fd05a815a9a3e32ebf)
and both model files from [release v0.1.0](https://github.com/phoenixnir/FLAME/releases/tag/v0.1.0),
`flame_g2_ladmulti_sam2.pth` and `model_params.json`.

The license permits internal offline evaluation, including evaluation for a
commercial product, and commercial inference without separate permission
from the FLAME project. For redistribution, follow Section 4 of the license,
including its requirements for the license text, change notices, and
applicable attribution notices.

See [NOTICE](NOTICE) for the bundled SAM 2.1 configuration and MagicBrush
demo samples. The separately downloaded SAM 2.1 base checkpoint is provided
under [Meta's Apache-2.0 terms](https://github.com/facebookresearch/sam2#license).
The training datasets are available under their respective providers' terms.
