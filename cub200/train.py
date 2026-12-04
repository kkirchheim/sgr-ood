#!/usr/bin/env python3
""" """
import logging
import os
from os.path import join

import hydra
import torch
import torchvision.transforms as T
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
from pytorch_ood.utils import ToRGB
from pytorch_ood.utils import fix_random_seed, ToUnknown
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights, Wide_ResNet50_2_Weights, \
    wide_resnet50_2
from torchvision.transforms import Compose, Normalize
from tqdm import tqdm

from dataset import CUB200
from shared import extract_and_update_data, ViTFeatureExtractor, GroundingDinoSwinFeatureExtractor

log = logging.getLogger(__name__)


def seed_worker(worker_id):
    fix_random_seed(worker_id)



def Model(backbone, num_classes=None, pretrained=True, *args, **kwargs):

    log.info(f"Pretrained: {pretrained}")
    if backbone == "resnet18":
        if pretrained:
            model = resnet18(num_classes=1000, weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = resnet18(num_classes=1000, weights=None)

        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone in ("resnet50", "resnet50-pretrained"):
        if pretrained:
            model = resnet50(num_classes=1000, weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            model = resnet50(num_classes=1000, weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "wrn":
        if pretrained:
            model = wide_resnet50_2(
                num_classes=1000, weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2
            )
        else:
            model = wide_resnet50_2(num_classes=1000, weights=None)

        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "vit":
        model = ViTFeatureExtractor(num_classes=num_classes, pretrained=pretrained)
    elif backbone == "grounding-dino-swin":
        model = GroundingDinoSwinFeatureExtractor(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    return model


def train_model(cfg, att_index, num_classes, train_data, val_data, test_data):
    """
    train a model for the given attribute index
    """

    train_loader = DataLoader(
        train_data,
        batch_size=16,
        shuffle=True,
        num_workers=10,
        worker_init_fn=seed_worker,
    )

    # val_loader = DataLoader(
    #     val_data,
    #     batch_size=8,
    #     shuffle=False,
    #     num_workers=10,
    #     worker_init_fn=seed_worker,
    # )

    test_loader = DataLoader(
        test_data,
        batch_size=16,
        shuffle=False,
        num_workers=10,
        worker_init_fn=seed_worker,
    )

    model = Model(cfg.backbone, num_classes=num_classes, pretrained=cfg.pretrained)
    model = model.to(cfg.device)

    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.01,
        momentum=0.9,
        nesterov=True,
        weight_decay=1e-5,
    )
    sched = CosineAnnealingLR(optimizer, T_max=cfg.epochs * len(train_loader))

    for epoch in range(cfg.epochs):
        running_loss = 0.0
        model.train()
        bar = tqdm(train_loader)
        for inputs, y in bar:
            labels = y[:, att_index].long()
            inputs, labels = inputs.to(cfg.device), labels.to(cfg.device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # log.info(f"{labels.unique().tolist()}")
            running_loss = 0.8 * running_loss + 0.2 * loss.item()
            bar.set_postfix({"loss": running_loss, "lr": sched.get_last_lr()[0]})
            sched.step()

        correct = 0
        total = 0

        with torch.no_grad():
            model.eval()

            for inputs, y in tqdm(test_loader, desc="Testing"):
                # labels = y[:, att_index].long()
                labels = y[:, att_index]
                inputs, labels = inputs.to(cfg.device), labels.to(cfg.device)

                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        log.info(f"Accuracy of the network on the test images: {correct / total:.2%}")

    return model


def load_models(cfg, attributes, seed):
    """ """
    models = {}

    for att in attributes:
        target_path = join(cfg.paths.models, f"model-{att}-{seed:05d}.pt")
        if os.path.exists(target_path):
            log.info(f"Loading model from {target_path}")
            model = torch.load(target_path, map_location="cpu", weights_only=False)
            models[att] = model.cpu()

    return models


@hydra.main(config_path="config", config_name="train.yaml", version_base="1.2")
def main(cfg):

    train_transform = T.Compose(
        [
            ToRGB(),
            T.Resize(256),  # smaller side to 256
            T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            T.ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = T.Compose(
        [
            ToRGB(),
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    os.makedirs(cfg.paths.predictions, exist_ok=True)
    os.makedirs(cfg.paths.models, exist_ok=True)

    start_seed = cfg.get("start_seed", 0)
    for seed in range(start_seed, start_seed + cfg.n_seeds):
        extract_for_seed(cfg, seed, train_transform, val_transform)


def extract_for_seed(cfg, seed: int, train_transform: Compose, val_transform: Compose):
    fix_random_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    # 11788 images
    log.info(f"Dataset: {cfg.paths.root}")
    data_train = CUB200(
        root=cfg.paths.root,
        train=True,
        transform=train_transform,
        attributes=cfg.attributes,
    )
    data_test = CUB200(
        root=cfg.paths.root,
        train=False,
        transform=val_transform,
        attributes=cfg.attributes,
    )

    log.info(f"train: {len(data_train)}")
    log.info(f"test: {len(data_test)}")
    data_val = data_train

    models = load_models(cfg, cfg.attributes, seed)

    for index, att in enumerate(cfg.attributes):
        if att in models:
            log.info(f"Model for {att} already exists, skipping...")
            continue

        num_classes = 2 if att != "class" else 200
        log.info(f"Training model for {att=} ({index=}) with {num_classes=}")

        model = train_model(
            cfg,
            att_index=index,
            num_classes=num_classes,
            train_data=data_train,
            val_data=data_val,
            test_data=data_test,
        )
        models[att] = model.cpu()
        torch.save(model, join(cfg.paths.models, f"model-{att}-{seed:05d}.pt"))

    log.info(f"Extracting...")

    data_train = CUB200(
        root=cfg.paths.root,
        train=True,
        transform=val_transform,
        attributes=cfg.attributes,
    )

    data_test = CUB200(
        root=cfg.paths.root,
        train=False,
        transform=val_transform,
        attributes=cfg.attributes,
    )

    output_path = join(cfg.paths.predictions, f"data-CUB200-train-{seed:05d}.pt")
    extract_and_update_data(cfg, models, output_path, data_train)

    output_path = join(cfg.paths.predictions, f"data-CUB200-val-{seed:05d}.pt")
    extract_and_update_data(cfg, models, output_path, data_val)

    output_path = join(cfg.paths.predictions, f"data-CUB200-test-{seed:05d}.pt")
    extract_and_update_data(cfg, models, output_path, data_test)

    datasets = {
        d.__name__: d
        for d in (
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
    }

    for dataset_name, dataset_c in datasets.items():
        log.info(f"Extracting for {dataset_name}")

        output_path = join(cfg.paths.predictions, f"data-{dataset_name}-{seed:05d}.pt")

        if dataset_name in ["GaussianNoise", "UniformNoise"]:
            data_out = dataset_c(
                length=1000,
                transform=val_transform,
                target_transform=ToUnknown(),
                seed=1234,
            )
        else:
            data_out = dataset_c(
                root=cfg.paths.root,
                transform=val_transform,
                target_transform=ToUnknown(),
                download=True,
            )

        extract_and_update_data(cfg, models, output_path, data_out)


if __name__ == "__main__":
    main()
