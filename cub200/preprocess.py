#!/usr/bin/env python3
"""
Load predictions from DINO in json and transform to graph tensor format.

This "format" consists of two tensors, one with the graph data, one indicating the presence of objects.

"""

import hydra
from pytorch_ood.utils import fix_random_seed
from os.path import join
import os
import json
import logging

from torch import Tensor
from tqdm.auto import tqdm
import torch
import pandas as pd
from typing import List, Dict

from shared import (
    compute_bbox_properties,
    categorize_object_size,
    categorize_object_aspect,
    categorize_object_location,
    create_graph_tensor,
)

log = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    fix_random_seed(cfg.seed)

    max_objects = cfg.max_objects

    pred_dir = cfg.paths.predictions_dino
    dino_labels = cfg.dino_labels
    class_labels = cfg.classes


    for dataset_name in [
        "CUB200-train",
        "CUB200-test",
        "Textures",
        # "LSUNCrop",
        # "LSUNResize",
        # "TinyImageNetCrop",
        # "TinyImageNetResize",
        "Places365",
        "iNaturalist",
        # "GaussianNoise",
        # "UniformNoise",
        "FoolingImages",
        "NINCO",
        "ImageNetO",
    ]:
        tensor_path = join(pred_dir, f"{dataset_name}-o{max_objects}.graph.pt")
        if not os.path.exists(tensor_path):
            log.info(f"Creating graph tensors for {dataset_name} ...")
            json_path = join(pred_dir, f"predictions-{dataset_name}.json")
            present_tensor, graph_tensor = prep(
                cfg, dino_labels, class_labels, json_path, max_objects
            )
            torch.save({"present": present_tensor, "graph": graph_tensor}, tensor_path)
        else:
            log.info(f"Tensor for {dataset_name} exists, skipping")

    log.info(f"Finished")


def prep(cfg, dino_labels, class_labels, json_path: str, max_objects) -> tuple[Tensor, Tensor]:
    log.info(f"Loading from  {json_path} ...")
    json_data = json.load(open(json_path, "r"))

    all_frame_indices = set([entry["index"] for entry in json_data])

    log.info(f"Creating feature dataframe ...")
    df = create_feature_dataframe_cub200(json_data, text_labels=dino_labels, class_labels=class_labels)
    log.info(f"Creating training tensors ...")
    graph_tensor, present_tensor = create_graph_tensor(
        df,
        all_frame_indices,
        attributes=cfg.attributes,
        relations=cfg.relations,
        max_objects=max_objects,
    )
    return present_tensor, graph_tensor


def create_feature_dataframe_cub200(
    frames: List[Dict], text_labels, class_labels, threshold=0.2
) -> pd.DataFrame:
    """Process DINO prediction results into a structured DataFrame.
    Basically, we

    loop over all frames
        loop over all detected objects
            extract features based on the predictions of dino

    Args:
        frames: List of prediction dictionaries containing bounding boxes and scores
        text_labels: Labels for the predictions
        threshold: Confidence threshold for filtering predictions

    Returns:
        pd.DataFrame: Processed predictions with computed features
    """
    data = []

    colors = ["grey", "black", "yellow", "brown", "white", "buff"]
    patterns = ["solid", "striped", "plain", "multi_colored"]

    log.debug(text_labels)

    for n, frame in tqdm(list(enumerate(frames))):

        # real image size [W, H] from extraction; categorize_object_location needs it
        # (boxes are in original-image pixels). Fall back to the legacy 224x224 only
        # if a frame lacks img_size (e.g. Textures, whose json index ordering differs).
        img_size = frame.get("img_size")
        img_size = tuple(img_size) if img_size else (224, 224)

        for o, obj in enumerate(frame["predictions"]):

            label = obj["label"].lower().replace(" ", "_")  # .lower().replace(" ", "_")
            if obj["score"] < threshold or label not in text_labels:
                log.debug(f"skipping {obj['score']} - {label}")
                continue
            else:
                # pass
                log.debug(f"got {label}")

            entry = {"frame": n, "object": o, "score": obj["score"]}

            color_name = extract_color_from_dino_label(colors, label)
            entry["color"] = colors.index(color_name) if color_name in colors else 0

            pattern_name = extract_pattern_from_dino_label(label, patterns)
            entry["pattern"] = (
                patterns.index(pattern_name) if pattern_name in patterns else 0
            )

            # clean color and pattern from label, basically extract normalized class name
            # as given by class name list
            cleaned_label = extract_class_from_dino_label(label, patterns, colors)
            # log.info(f"Cleaned label {cleaned_label}")
            entry["label"] = class_labels.index(cleaned_label)

            # bounding box stuff
            bbox = compute_bbox_properties(obj["box"])

            entry["size"] = categorize_object_size(bbox)
            entry["aspect"] = categorize_object_aspect(bbox)
            entry["location"] = categorize_object_location(bbox, img_size=img_size)

            xmin, ymin, xmax, ymax = obj["box"]
            entry["xmin"] = xmin
            entry["ymin"] = ymin
            entry["xmax"] = xmax
            entry["ymax"] = ymax

            data.append(entry)

    df = pd.DataFrame(data)

    log.info(f"Total Objects: {df.size}")
    return df


def extract_class_from_dino_label(label, patterns: list[str], colors: list[str]) -> str:
    cleaned_label = label
    for c in colors:
        if c in cleaned_label:
            # log.info(f"remove {c} from {l}")
            cleaned_label = cleaned_label.replace(c + "_", "")

    for p in patterns:
        if p in cleaned_label:
            # log.info(f"remove {p} from {l}")
            cleaned_label = cleaned_label.replace(p + "_", "")
            cleaned_label = cleaned_label.replace("_pattern", "")
    return cleaned_label


def extract_pattern_from_dino_label(label, patterns: list[str]) -> str:
    pattern_name = None
    for pattern in patterns:
        if pattern in label:
            pattern_name = pattern
            break
    return pattern_name


def extract_color_from_dino_label(colors: list[str], label) -> str:
    color_name = None
    for color in colors:
        if color in label:
            color_name = color
            break
    return color_name


if __name__ == "__main__":
    main()
