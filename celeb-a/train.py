import logging
import os
from os.path import join

import hydra
import torch
from pytorch_ood.utils import ToRGB, ToUnknown
from pytorch_ood.utils import fix_random_seed
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torchvision.models import (
    resnet18,
    wide_resnet50_2,
    Wide_ResNet50_2_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    resnet50,
)
from torchvision.transforms import ToTensor, Resize, Compose, Normalize
from tqdm import tqdm

from dataset import CelebA, RotatedSubset, rotation_test_subset
from shared import (
    seed_worker,
    AccuracyMeter,
    ViTFeatureExtractor,
    GroundingDinoSwinFeatureExtractor,
    extract_all,
    extract_and_update_data,
)

log = logging.getLogger(__name__)


def Model(backbone, num_classes=None, pretrained=True, *args, **kwargs):

    log.info(f"Pretrained: {pretrained}")
    if backbone == "resnet18":
        if pretrained:
            model = resnet18(num_classes=1000, weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = resnet18(num_classes=1000, weights=None)

        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone == "resnet50":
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


def train_model(cfg, att_index, num_classes, train_data, val_data):
    """
    train a model for the given attribute index
    """

    train_loader = DataLoader(
        train_data,
        batch_size=32,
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

    model = Model(
        backbone=cfg.backbone, num_classes=num_classes, pretrained=cfg.pretrained
    ).to(cfg.device)

    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.01,
        momentum=0.9,
        nesterov=True,
        weight_decay=1e-5,
    )
    sched = CosineAnnealingLR(optimizer, T_max=cfg.epochs * len(train_loader))
    accuracy_meter = AccuracyMeter(window_size=50)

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

            running_loss = 0.8 * running_loss + 0.2 * loss.item()
            # Compute predictions
            _, predicted = torch.max(outputs.data, dim=1)

            # Update accuracy meter with predictions and labels
            accuracy_meter.update(predicted, labels)
            window_accuracy = accuracy_meter.compute()

            # Update progress bar with loss and windowed accuracy
            bar.set_postfix(
                {
                    "loss": running_loss,
                    "accuracy": window_accuracy * 100,
                    "lr": sched.get_last_lr()[0],
                }
            )
            sched.step()

        correct = 0
        total = 0

        with torch.no_grad():
            model.eval()

            for inputs, y in val_loader:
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

    for att in attributes + ["oe"]:
        target_path = join(cfg.paths.models, f"model-{att}-{seed:05d}.pt")
        if os.path.exists(target_path):
            log.info(f"Loading model from {target_path}")
            model = torch.load(target_path, map_location="cpu", weights_only=False)
            models[att] = model.cpu()

    return models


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

    start_seed = cfg.get("start_seed", 0)
    for seed in range(start_seed, start_seed + cfg.n_seeds):
        log.info(f"Running for seed {seed}")
        fix_random_seed(seed)
        g = torch.Generator()
        g.manual_seed(seed)

        data = CelebA(root=join(cfg.paths.datasets, "celeba"), transforms=trans)
        train_data, val_data, test_data = random_split(
            data, [150000, 2599, 50000], generator=torch.Generator().manual_seed(seed)
        )

        log.info(f"Train Dataset length: {len(train_data)}")
        log.info(f"Test Dataset length: {len(test_data)}")

        attributes = cfg.attributes
        models = load_models(cfg, attributes, seed)

        # index of attributes
        att_indices = [data.attributes().index(i) for i in attributes]

        for index, att in zip(att_indices, attributes):
            if att in models:
                log.info(f"Model for {att} already exists, skipping...")
                continue

            log.info(f"Training model for {att}...")
            model = train_model(
                cfg,
                att_index=index,
                num_classes=2,
                train_data=train_data,
                val_data=test_data,
            )
            models[att] = model.cpu()
            torch.save(model, join(cfg.paths.models, f"model-{att}-{seed:05d}.pt"))

        # Rotated-CelebA OOD variants (spatial-reasoning experiment): extract
        # neural reps for the same fixed 5k test subset that the DINO
        # scene-graph extraction uses, so baselines can be evaluated on them.
        # Done before extract_all so it does not depend on the standard OOD
        # datasets being available/downloadable.
        rot_subset = rotation_test_subset(len(test_data))
        for angle in (90, 180, 270):
            name = f"CelebA-rot{angle}-split-0"
            out_path = join(cfg.paths.predictions, f"data-{name}-{seed:05d}.pt")
            log.info(f"Extracting neural reps for {name} -> {out_path}")
            ds = RotatedSubset(
                test_data, rot_subset, angle, target_transform=ToUnknown()
            )
            extract_and_update_data(cfg, models, out_path, ds)

        extract_all(
            cfg,
            models,
            seed,
            test_data,
            train_data,
            trans,
            val_data=None,
            dataset_name="CelebA",
        )


if __name__ == "__main__":
    main()
