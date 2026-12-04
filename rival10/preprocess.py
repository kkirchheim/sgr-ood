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


def create_category_value_map(cfg):
    category_value_map = {
        "label": {
            k.replace(" ", "_").replace("-", "_"): n for n, k in enumerate(cfg.classes)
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
        "color": {
            c: n
            for n, c in enumerate(["grey", "black", "yellow", "brown", "white", "buff"])
        },
        "pattern": {
            p: n for n, p in enumerate(["solid", "striped", "plain", "multi_colored"])
        },
    }
    return category_value_map


log = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    fix_random_seed(cfg.seed)

    max_objects = cfg.max_objects

    pred_dir = cfg.paths.predictions_dino
    dino_labels = cfg.dino_labels

    for dataset_name in [
        "RIVAL10-train",
        "RIVAL10-test",
        "Textures",
        "ImageNetO",
        "Places365",
        "iNaturalist",
        "FoolingImages",
        "NINCO",
    ]:

        tensor_path = join(pred_dir, f"{dataset_name}-o{max_objects}.graph.pt")
        if not os.path.exists(tensor_path):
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
    df = create_feature_dataframe_celeba(json_data, text_labels=dino_labels)
    log.info(f"Creating training tensors ...")
    train_tensor, train_present = create_graph_tensor(
        df,
        indices,
        attributes=cfg.attributes,
        relations=cfg.relations,
        max_objects=max_objects,
    )
    return train_present, train_tensor


def create_feature_dataframe_celeba(
    frames: List[Dict], text_labels, threshold=0.2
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

    for n, frame in tqdm(list(enumerate(frames))):

        # real image size [W, H] from extraction; categorize_object_location needs it
        # (boxes are in original-image pixels, not 224x224). Fall back to 224x224 only
        # if a frame lacks img_size.
        img_size = frame.get("img_size")
        img_size = tuple(img_size) if img_size else (224, 224)

        for o, obj in enumerate(frame["predictions"]):

            label = obj["label"].lower().replace(" ", "_")

            if obj["score"] < threshold or label not in text_labels:
                # log.debug(f"skipping {obj['score']} - {label}")
                continue
            else:
                pass
                # log.debug(f"got {label}")

            entry = {"frame": n, "object": o, "label": text_labels.index(label)}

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


if __name__ == "__main__":
    main()
