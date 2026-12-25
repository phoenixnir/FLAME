# Checkpoints

The FLAME checkpoint is distributed through GitHub Releases rather than committed to the repository.

Download page:

```text
https://github.com/phoenixnir/FLAME/releases/tag/v0.2.0
```

Direct downloads:

```bash
wget -O FLAME/checkpoints/flame_g2_ladmulti_sam2.pth \
  https://github.com/phoenixnir/FLAME/releases/download/v0.2.0/flame_g2_ladmulti_sam2.pth
wget -O FLAME/checkpoints/model_params.json \
  https://github.com/phoenixnir/FLAME/releases/download/v0.2.0/model_params.json
```

Checkpoint SHA256:

```text
0a7925ea975cef27c0b4ae1fd881d844533b42af427402834cdc9f0950b5a3b8  flame_g2_ladmulti_sam2.pth
```

The SAM2 base checkpoint should be placed at:

```text
FLAME/sam2configs/sam2.1_hiera_base_plus.pt
```

Alternatively, pass your local SAM2 checkpoint path with `--sam_ckpt` when training.
