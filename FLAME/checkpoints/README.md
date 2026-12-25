# Checkpoints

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

The SAM2 base checkpoint should be placed at:

```text
FLAME/sam2configs/sam2.1_hiera_base_plus.pt
```

Alternatively, pass your local SAM2 checkpoint path with `--sam_ckpt` when training.
