#!/usr/bin/env python3
import argparse, json, functools, os
from os.path import join

import hydra
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from pytorch_ood.utils import ToRGB
from pytorch_ood.dataset.img import (
    LSUNCrop,
    LSUNResize,
    Textures,
    TinyImageNetCrop,
    TinyImageNetResize,
    iNaturalist,
    Places365,
    UniformNoise,
    GaussianNoise,
    NINCO,
    FoolingImages,
    ImageNetO,
)

from shared import merge_overlapping_dino_predictions
from dataset import (
    CelebA,
    DesaturatedSubset,
    RotatedSubset,
    gray_pool_indices,
    rotation_test_subset,
)


# ---------- Top-level, picklable collate ----------
def collate_fn(samples, classes):
    imgs, idxs = zip(*samples)
    sizes = [im.size[::-1] for im in imgs]  # (H, W)
    texts = [classes] * len(imgs)  # per-image list[str]
    # return simple Python containers (picklable)
    return list(imgs), sizes, list(map(int, idxs)), texts


# ---------- Dataset wrapper ----------
class IndexDataset(Dataset):
    """Wrap a (img, target) dataset to return (img, idx)."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img = self.base[i][0]  # ignore target
        return img, i


def make_loader(base_ds, bs, workers, prefetch, pin, persistent, classes):
    ds = IndexDataset(base_ds)
    collate = functools.partial(collate_fn, classes=classes)  # picklable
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
    os.environ.setdefault(
        "TOKENIZERS_PARALLELISM", "false"
    )  # avoid tokenizer thread spam in workers

    root = cfg.paths.datasets
    pin = True
    persistent = True
    batch_size = 2
    workers = 4
    prefetch = 2

    start_seed = cfg.get("start_seed", 0)
    n_seeds = cfg.get("n_seeds", 1)

    model_id = "IDEA-Research/grounding-dino-base"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    data = CelebA(root=join(root, "celeba"))

    for seed in range(start_seed, start_seed + n_seeds):
        print(f"Running for seed {seed}")
        train_data, val_data, test_data = random_split(
            data, [150000, 2599, 50000], generator=torch.Generator().manual_seed(seed)
        )

        datasets = {
            f"CelebA-train-split-{seed}": train_data,
            f"CelebA-test-split-{seed}": test_data,
            f"CelebA-valid-split-{seed}": val_data,
            # "LSUNCrop": LSUNCrop(root=root, transform=ToRGB(), download=True),
            # "LSUNResize": LSUNResize(root=root, transform=ToRGB(), download=True),
            # "Textures": Textures(root=root, transform=ToRGB(), download=True),
            # "TinyImageNetCrop": TinyImageNetCrop(
            #     root=root, transform=ToRGB(), download=True
            # ),
            # "TinyImageNetResize": TinyImageNetResize(
            #     root=root, transform=ToRGB(), download=True
            # ),
            # "iNaturalist": iNaturalist(root=root, transform=ToRGB(), download=True),
            # "Places365": Places365(root=root, transform=ToRGB(), download=True),
            # "UniformNoise": UniformNoise(length=1000, transform=ToRGB()),
            # "GaussianNoise": GaussianNoise(length=1000, transform=ToRGB()),
            # "NINCO": NINCO(root=root, transform=ToRGB(), download=True),
            # "FoolingImages": FoolingImages(root=root, transform=ToRGB(), download=True),
            # "ImageNetO": ImageNetO(root=root, transform=ToRGB(), download=True),
        }

        if seed == 0:
            # Rotated-CelebA OOD variants for the spatial-reasoning experiment: a
            # fixed 5k subset of seed 0's test split, rotated by right angles,
            # re-run through DINO (DINO is not rotation-invariant, so the
            # detections genuinely change). Deliberately not repeated per seed --
            # this is a fixed OOD probe, not part of the per-seed ID split.
            rot_subset = rotation_test_subset(len(test_data))
            datasets["CelebA-rot90-split-0"] = RotatedSubset(test_data, rot_subset, 90)
            datasets["CelebA-rot180-split-0"] = RotatedSubset(test_data, rot_subset, 180)
            datasets["CelebA-rot270-split-0"] = RotatedSubset(test_data, rot_subset, 270)

            # Grayscale covariate-shift probe (P1.5). A single *pooled* pass over
            # a fixed 20k sample of the FULL Celeb-A index range, keyed on the
            # global image index -- not on positions inside this seed's test
            # split. DINO's output depends on the image alone, so one pass
            # serves every seed; preprocess.py slices it per seed afterwards.
            # Deliberately not built from `test_data` (see DesaturatedSubset's
            # docstring on why RotatedSubset's positional keying is unsound).
            datasets["CelebA-gray-pool"] = DesaturatedSubset(
                data, gray_pool_indices(n_images=len(data)), factor=0.0
            )

        # Optional opt-in filter (default: unchanged full behaviour). Lets a
        # single new dataset be extracted without re-running the (very
        # expensive) standard CelebA-train/test/valid passes that already exist.
        only_datasets = cfg.get("only_datasets", None)
        if only_datasets:
            keep = set(only_datasets)
            missing = keep - set(datasets)
            if missing:
                raise ValueError(f"only_datasets names unknown datasets: {sorted(missing)}")
            datasets = {k: v for k, v in datasets.items() if k in keep}

        for dataset_name, base in datasets.items():
            out_path = join(
                cfg.paths.predictions_dino, f"predictions-{dataset_name}.json"
            )
            if dataset_name == "CelebA-gray-pool" and os.path.exists(out_path):
                # the pooled grayscale pass is the only expensive artifact of the
                # P1.5 probe and is seed-independent -- make re-running free.
                print(f"{out_path} exists, skipping {dataset_name}")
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
                # non_blocking copies when pin_memory=True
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

                # `idxs` are positions within `base`. For the pooled grayscale
                # probe we must write the GLOBAL Celeb-A index instead, so the
                # per-seed slicing downstream is unambiguous.
                global_index = getattr(base, "global_indices", None)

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
                            "index": (
                                int(global_index[idxs[j]])
                                if global_index is not None
                                else int(idxs[j])
                            ),
                            "predictions": preds,
                            "img_size": images[j].size,
                        }
                    )

            # Write directly into the dino predictions dir using the (canonical)
            # dataset name as the file stem, so preprocess.py / test.py can find it.
            os.makedirs(cfg.paths.predictions_dino, exist_ok=True)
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
