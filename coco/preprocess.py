#!/usr/bin/env python3
"""
Load predictions from DINO in json and transform to graph tensor format.

This "format" consists of two tensors, one with the graph data, one indicating
the presence of objects.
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


def create_category_value_map(classes):
    return {
        "label": {
            k.replace(" ", "_").replace("-", "_"): n for n, k in enumerate(classes)
        },
        "size": {
            "small": 0,
            "medium": 1,
            "large": 2,
        },
        "location": {
            "center": 0,
            "upper_right": 1,
            "upper_left": 2,
            "lower_left": 3,
            "lower_right": 4,
        },
        "aspect": {
            "wide": 2,
            "tall": 0,
            "square": 1,
        },
        "rel_position": {
            "left": 2,
            "right": 3,
            "above": 1,
            "below": 0,
        },
        "containment": {
            "inside": 1,
            "outside": 0,
        },
    }


@hydra.main(config_path="config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    fix_random_seed(cfg.seed)

    max_objects = cfg.max_objects

    pred_dir = cfg.paths.predictions_dino
    dino_labels = cfg.dino_labels

    for dataset_name in [
        # "COCO-train",
        # "COCO-val",
        # "Textures",
        # "Places365",
        # "iNaturalist",
        # "NINCO",
        # "FoolingImages",
        "ImageNetO",
    ]:
        tensor_path = join(pred_dir, f"{dataset_name}-o{max_objects}.graph.pt")
        if not os.path.exists(tensor_path):
            log.info(f"Creating graph tensors for {dataset_name} ...")
            json_path = join(pred_dir, f"predictions-{dataset_name}.json")
            present_tensor, graph_tensor = prep(
                cfg, dino_labels, json_path, max_objects
            )
            torch.save({"present": present_tensor, "graph": graph_tensor}, tensor_path)
        else:
            log.info(f"Tensor for {dataset_name} exists, skipping")

    log.info(f"Finished")


def prep(cfg, dino_labels, json_path: str, max_objects) -> tuple[Tensor, Tensor]:
    log.info(f"Loading from  {json_path} ...")
    json_data = json.load(open(json_path, "r"))

    indices = set([entry["index"] for entry in json_data])

    log.info(f"Creating feature dataframe ...")
    df = create_feature_dataframe_coco(json_data, text_labels=dino_labels)
    log.info(f"Creating training tensors ...")
    train_tensor, train_present = create_graph_tensor(
        df,
        indices,
        attributes=cfg.attributes,
        relations=cfg.relations,
        max_objects=max_objects,
    )
    return train_present, train_tensor


def create_feature_dataframe_coco(
    frames: List[Dict], text_labels, threshold=0.2
) -> pd.DataFrame:
    """Process DINO prediction results into a structured DataFrame for COCO."""
    data = []

    for n, frame in tqdm(list(enumerate(frames))):

        if "img_size" in frame:
            img_size = frame["img_size"]
        else:
            img_size = (224, 224)

        for o, obj in enumerate(frame["predictions"]):

            label = obj["label"]

            if obj["score"] < threshold or label not in text_labels:
                continue

            entry = {
                "frame": n,
                "object": o,
                "label": text_labels.index(label),
                "score": obj["score"],
            }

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


if __name__ == "__main__":
    main()
