"""Table 2 for two upstream models. Use --scores for a CPU replay, omit it for GPU inference.

From the edit_detect directory:
  python table2_baselines.py --scores results/all_predictions.csv
  python table2_baselines.py --model SparseViT --dataset CoCoGLIDE
  python table2_baselines.py --model SAFIRE --dataset CoCoGLIDE

The single file needs the data manifest (dataset,file,label), and for inference
the two upstream code directories, the chosen checkpoint and the dataset ZIP.
--protocol excel matches the existing Excel. For a shared sample set use common.
"""

import argparse
import csv
import io
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ARCHIVES = {
    "MagicBrush": "MagicBrush.zip",
    "SID": "SID.zip",
    "CoCoGLIDE": "glide.zip",
    "AutoSplice": "AutoSplice.zip",
}
MODELS = ("SAFIRE", "SparseViT")


def select(items, ds, model, protocol):
    if ds == "MagicBrush":
        real = {Path(f).stem: f for f, y in items.items() if not y}
        edits = sorted(
            (f for f, y in items.items() if y), key=lambda f: int(Path(f).stem)
        )
        if protocol == "common":
            return "unique_real", list(items)
        if model == "SAFIRE":
            last = {Path(f).parent.name: f for f in edits}
            return "last_turn", [*real.values(), *last.values()]
        return "per_turn", edits + [real[Path(f).parent.name] for f in edits]
    if ds == "AutoSplice":
        q = "JPEG75" if model == "SparseViT" and protocol == "excel" else "JPEG100"
        return q, [f for f, y in items.items() if not y or f"/Forged_{q}/" in f]
    return "all", list(items)


def predictor(args):
    import cv2
    import torch

    cv2.setNumThreads(1)
    sys.path.insert(0, str((args.repos / args.model).resolve()))
    safire = args.model == "SAFIRE"
    if safire:
        from networks.safire_model import AdaptorSAM
        from networks.safire_predictor_binary import SafirePredictor
        from segment_anything import sam_model_registry

        sam = sam_model_registry["vit_b_adaptor"](checkpoint="")
        net = AdaptorSAM(sam.image_encoder, sam.mask_decoder, sam.prompt_encoder)
    else:
        from SparseViT_Mul import SparseViT_Mul
        from utils.sparsevit_transforms import get_albu_transforms

        transform = get_albu_transforms(type_="resize", outputsize=512)
        net = SparseViT_Mul()
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(
            args.weights / (args.model.lower() + ".pth"),
            map_location="cpu",
            weights_only=True,
        )["model"]
    net.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.items()}, strict=True
    )
    net.eval().cuda()
    if safire:
        engine = SafirePredictor(
            net,
            points_per_side=16,
            points_per_batch=256,
            pred_iou_thresh=0,
            stability_score_thresh=0,
            box_nms_thresh=0,
        )

    @torch.inference_mode()
    def infer(rgb, filename):
        if safire:
            np.random.seed(zlib.crc32(filename.encode()))
            _, prob, _ = engine.safire_predict(cv2.resize(rgb, (1024, 1024)))
            return float(prob.max())
        x = transform(image=rgb)["image"][None].cuda()
        _, prob = net(x, x.new_zeros(1, 1, 512, 512))
        return float(prob[0, 0].amax())

    return infer


def predict(args, infer, ds, files):
    from PIL import Image

    with zipfile.ZipFile(args.data / ARCHIVES[ds]) as z:
        result = {}
        for f in dict.fromkeys(files):
            rgb = np.asarray(Image.open(io.BytesIO(z.read(f))).convert("RGB"))
            result[f] = infer(rgb, f)
        return result


def evaluate(items, files, scores):
    labels = np.array([items[f] for f in files])
    values = np.array([scores[f] for f in files], dtype=np.float64)
    if set(labels) != {0, 1} or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Check input labels and probability maps")
    return float(((values > 0.5) == labels).mean()), float(
        average_precision_score(labels, values)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--dataset", choices=ARCHIVES)
    p.add_argument("--protocol", choices=["excel", "common"], default="excel")
    p.add_argument("--scores", type=Path, help="Reuse the existing all_predictions.csv")
    p.add_argument("--manifest", type=Path, default=Path("results/manifest.csv"))
    for name in ("repos", "weights", "data"):
        p.add_argument("--" + name, type=Path, default=Path(name))
    args = p.parse_args()
    if not args.scores and not args.model:
        p.error("Choose one model for inference or supply --scores")
    with (args.scores or args.manifest).open(encoding="utf-8-sig") as h:
        rows = list(csv.DictReader(h))
    infer = None if args.scores else predictor(args)
    print("model,dataset,protocol,n,ACC,AP")
    for model in [args.model] if args.model else MODELS:
        for ds in [args.dataset] if args.dataset else ARCHIVES:
            group = [r for r in rows if r["dataset"] == ds]
            items = {r["file"]: int(r["label"]) for r in group}
            if len(group) != len(items):
                raise ValueError(f"Duplicate input filename in {ds}")
            protocol, files = select(items, ds, model, args.protocol)
            scores = (
                {r["file"]: float(r[model + "_map_max"]) for r in group}
                if args.scores
                else predict(args, infer, ds, files)
            )
            print(
                model,
                ds,
                protocol,
                len(files),
                *evaluate(items, files, scores),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    main()
