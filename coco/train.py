import logging
import os
from os.path import join

import hydra
import torch
from pytorch_ood.utils import ToRGB, ToUnknown
from pytorch_ood.utils import fix_random_seed
from pytorch_ood.dataset.img import (
    Textures,
    iNaturalist,
    Places365,
    NINCO,
    FoolingImages,
    ImageNetO,
)
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.models import (
    ResNet50_Weights,
    resnet50,
)
from torchvision.transforms import ToTensor, Resize, Compose, Normalize
from tqdm import tqdm

from dataset import COCODataset
from shared import (
    seed_worker,
    extract_logits,
    extract_features,
    extract_and_update_data,
)

log = logging.getLogger(__name__)

NUM_COCO_CATEGORIES = 80


def Model(num_classes, pretrained=True):
    if pretrained:
        model = resnet50(num_classes=1000, weights=ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = resnet50(num_classes=1000, weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_model(cfg, train_data, val_data):
    """Train a multi-label ResNet-50 with BCE loss on COCO categories."""

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True,
        num_workers=10,
        worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=cfg.inference.batch_size,
        shuffle=False,
        num_workers=10,
        worker_init_fn=seed_worker,
    )

    model = Model(num_classes=NUM_COCO_CATEGORIES, pretrained=cfg.pretrained).to(
        cfg.device
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = SGD(
        model.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=1e-5
    )
    sched = CosineAnnealingLR(optimizer, T_max=cfg.epochs * len(train_loader))

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        bar = tqdm(train_loader, desc=f"epoch {epoch}")
        for inputs, y in bar:
            inputs = inputs.to(cfg.device)
            labels = y.float().to(cfg.device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            sched.step()

            running_loss = 0.8 * running_loss + 0.2 * loss.item()
            bar.set_postfix({"loss": running_loss, "lr": sched.get_last_lr()[0]})

        # Validation: report mean per-class AP-style accuracy proxy (mean F1 at 0.5 threshold)
        model.eval()
        tp = torch.zeros(NUM_COCO_CATEGORIES)
        fp = torch.zeros(NUM_COCO_CATEGORIES)
        fn = torch.zeros(NUM_COCO_CATEGORIES)
        with torch.no_grad():
            for inputs, y in val_loader:
                inputs = inputs.to(cfg.device)
                logits = model(inputs).cpu()
                preds = (torch.sigmoid(logits) > 0.5).long()
                tp += ((preds == 1) & (y == 1)).sum(dim=0)
                fp += ((preds == 1) & (y == 0)).sum(dim=0)
                fn += ((preds == 0) & (y == 1)).sum(dim=0)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        log.info(f"Epoch {epoch}: mean F1 = {f1.mean().item():.4f}")

    return model


def extract_for_dataset(cfg, model, dataset, output_path):
    if os.path.exists(output_path):
        log.info(f"{output_path} exists, skipping")
        return
    loader = DataLoader(
        dataset,
        batch_size=cfg.inference.batch_size,
        shuffle=False,
        num_workers=10,
        worker_init_fn=seed_worker,
    )
    logits, ys = extract_logits(model, loader, cfg.device)
    features, _ = extract_features(model, loader, cfg.device)
    data = {
        "label-logits": logits.half(),
        "label-features": features.half(),
        "label-labels": ys,
    }
    log.info(f"Saving {output_path} (logits {logits.shape}, labels {ys.shape})")
    torch.save(data, output_path)


@hydra.main(config_path="config", config_name="train.yaml", version_base="1.2")
def main(cfg):
    trans = Compose(
        [
            ToRGB(),
            ToTensor(),
            Resize((224, 224), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    os.makedirs(cfg.paths.predictions, exist_ok=True)
    os.makedirs(cfg.paths.models, exist_ok=True)

    coco_root = join(cfg.paths.datasets, "coco")

    for seed in range(cfg.n_seeds):
        log.info(f"Running for seed {seed}")
        fix_random_seed(seed)

        train_data = COCODataset(root=coco_root, split="train", transforms=trans)
        val_data = COCODataset(root=coco_root, split="val", transforms=trans)

        log.info(f"Train Dataset length: {len(train_data)}")
        log.info(f"Val Dataset length: {len(val_data)}")

        model_path = join(cfg.paths.models, f"model-label-{seed:05d}.pt")
        if os.path.exists(model_path):
            log.info(f"Loading existing model from {model_path}")
            model = torch.load(model_path, map_location="cpu", weights_only=False)
        else:
            log.info("Training multi-label ResNet-50 on COCO")
            model = train_model(cfg, train_data, val_data)
            torch.save(model, model_path)

        model = model.to(cfg.device).eval()

        # Extract logits/features for ID train + val
        extract_for_dataset(
            cfg,
            model,
            train_data,
            join(cfg.paths.predictions, f"data-COCO-train-{seed:05d}.pt"),
        )
        extract_for_dataset(
            cfg,
            model,
            val_data,
            join(cfg.paths.predictions, f"data-COCO-val-{seed:05d}.pt"),
        )

        # Extract for OOD datasets
        ood_classes = {
            "Textures": Textures,
            "Places365": Places365,
            "iNaturalist": iNaturalist,
            "NINCO": NINCO,
            "FoolingImages": FoolingImages,
            "ImageNetO": ImageNetO,
        }
        for name, ds_cls in ood_classes.items():
            ds = ds_cls(
                root=cfg.paths.datasets,
                transform=trans,
                target_transform=ToUnknown(),
                download=True,
            )
            extract_for_dataset(
                cfg,
                model,
                ds,
                join(cfg.paths.predictions, f"data-{name}-{seed:05d}.pt"),
            )


if __name__ == "__main__":
    main()
