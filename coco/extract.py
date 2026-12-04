#!/usr/bin/env python3
import functools
import json
import os
from os.path import join

import hydra
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from pytorch_ood.utils import ToRGB
from pytorch_ood.dataset.img import (
    Textures,
    iNaturalist,
    Places365,
    NINCO,
    FoolingImages,
    ImageNetO,
)

from shared import merge_overlapping_dino_predictions
from dataset import COCODataset


def collate_fn(samples, classes):
    imgs, idxs = zip(*samples)
    sizes = [im.size[::-1] for im in imgs]  # (H, W)
    texts = [classes] * len(imgs)
    return list(imgs), sizes, list(map(int, idxs)), texts


class IndexDataset(Dataset):
    """Wrap a (img, target) dataset to return (img, idx)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img = self.base[i][0]
        return img, i


def make_loader(base_ds, bs, workers, prefetch, pin, persistent, classes):
    ds = IndexDataset(base_ds)
    collate = functools.partial(collate_fn, classes=classes)
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=(workers > 0 and persistent),
        prefetch_factor=(prefetch if workers > 0 else None),
        collate_fn=collate,
        drop_last=False,
    )


@hydra.main(config_path="config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    root = cfg.paths.datasets

    print(root)
    pin = True
    persistent = True
    batch_size = 2
    workers = 4
    prefetch = 2

    coco_root = join(root, "coco")

    datasets = {
        # "COCO-train": COCODataset(root=coco_root, split="train"),
        # "COCO-val": COCODataset(root=coco_root, split="val"),
        # "Textures": Textures(root=root, transform=ToRGB(), download=True),
        # "Places365": Places365(root=root, transform=ToRGB(), download=True),
        # "iNaturalist": iNaturalist(root=root, transform=ToRGB(), download=True),
        # "NINCO": NINCO(root=root, transform=ToRGB(), download=True),
        # "FoolingImages": FoolingImages(root=root, transform=ToRGB(), download=True),
        "ImageNetO": ImageNetO(root=root, transform=ToRGB(), download=True),
    }

    model_id = "IDEA-Research/grounding-dino-base"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    pred_dir = cfg.paths.predictions_dino
    os.makedirs(pred_dir, exist_ok=True)

    for dataset_name, base in datasets.items():
        out_path = join(pred_dir, f"predictions-{dataset_name}.json")
        if os.path.exists(out_path):
            print(f"Skipping {dataset_name} (already extracted)")
            continue

        print(f"Extracting for {dataset_name}")
        loader = make_loader(
            base,
            batch_size,
            workers,
            prefetch,
            pin,
            persistent,
            [str(s) for s in cfg.dino_labels],
        )

        all_predictions = []
        for images, sizes, idxs, texts in tqdm(loader):
            inputs = processor(
                images=images, text=texts, return_tensors="pt", padding=True
            )
            for k, v in list(inputs.items()):
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device, non_blocking=True)

            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.float16
            ):
                outputs = model(**inputs)

            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=0.2,
                target_sizes=sizes,
            )

            for j, res in enumerate(results):
                preds = [
                    {
                        "label": l,
                        "score": float(s.item()),
                        "box": [round(x, 2) for x in b.tolist()],
                    }
                    for b, s, l in zip(res["boxes"], res["scores"], res["text_labels"])
                ]

                preds = merge_overlapping_dino_predictions(preds, thresh=0.4)
                all_predictions.append(
                    {
                        "index": int(idxs[j]),
                        "predictions": preds,
                        "img_size": images[j].size,
                    }
                )

        with open(out_path, "w") as f:
            json.dump(all_predictions, f, indent=2)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    import multiprocessing as mp

    try:
        mp.set_start_method("forkserver")
    except RuntimeError:
        pass
    main()
