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

from dataset import celeba_split_indices, gray_probe_indices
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

    # one CelebA-{train,test}-split-{seed} pair per seed extract.py was run
    # for (matches train.py's per-seed classifier splits); -valid- is
    # extracted by extract.py too but not consumed anywhere downstream, so no
    # tensor is built for it here.
    celeba_seeds = range(
        cfg.get("start_seed", 0), cfg.get("start_seed", 0) + cfg.get("n_seeds", 1)
    )
    celeba_split_datasets = [f"CelebA-train-split-{s}" for s in celeba_seeds] + [
        f"CelebA-test-split-{s}" for s in celeba_seeds
    ]

    for ood_dataset in celeba_split_datasets + [
        "Textures",
        "Places365",
        "iNaturalist",
        "NINCO",
        "FoolingImages",
        "ImageNetO",
        # rotated-CelebA OOD variants (spatial-reasoning experiment) -- a
        # fixed seed-0-only subset, deliberately not seed-ranged
        "CelebA-rot90-split-0",
        "CelebA-rot180-split-0",
        "CelebA-rot270-split-0",
    ]:
        tensor_path = join(pred_dir, f"{ood_dataset}-o{max_objects}.graph.pt")
        if not os.path.exists(tensor_path):
            log.info(f"Creating graph tensors for {ood_dataset} ...")
            json_path = join(pred_dir, f"predictions-{ood_dataset}.json")
            present_tensor, graph_tensor = prep(
                cfg, dino_labels, json_path, max_objects
            )
            torch.save({"present": present_tensor, "graph": graph_tensor}, tensor_path)
        else:
            log.info(f"Tensor for {ood_dataset} exists, skipping")

    prep_gray_pool(cfg, dino_labels, pred_dir, max_objects)

    log.info(f"Finished")


def prep_gray_pool(cfg, dino_labels, pred_dir, max_objects):
    """Grayscale covariate-shift probe (P1.5).

    Builds one graph tensor for the pooled 20k grayscale DINO pass, then slices
    it into per-seed probes `CelebA-gray-split-{s}-o{m}.graph.pt` for all ten
    seeds (pure CPU indexing, so all ten are built even if only one is used).

    Row order is *established*, not assumed: create_graph_tensor emits row i for
    the i-th entry of the prediction JSON (it matches `df.frame == i`, and
    `frame` is the enumeration position in that JSON -- the `indices` argument
    is only ever consulted for its length). The JSON is written in ascending
    global-index order by extract.py, which is asserted here.
    """
    json_path = join(pred_dir, f"predictions-CelebA-gray-pool.json")
    if not os.path.exists(json_path):
        log.info("No grayscale-pool predictions found, skipping gray probe")
        return

    pool_path = join(pred_dir, f"CelebA-gray-pool-o{max_objects}.graph.pt")
    pool_indices = [int(e["index"]) for e in json.load(open(json_path, "r"))]
    if not os.path.exists(pool_path):
        log.info("Creating graph tensors for CelebA-gray-pool ...")
        present_tensor, graph_tensor = prep(
            cfg, dino_labels, json_path, max_objects, sorted_global_index=True
        )
        torch.save({"present": present_tensor, "graph": graph_tensor}, pool_path)
    else:
        log.info("Tensor for CelebA-gray-pool exists, skipping")

    pool = torch.load(pool_path, weights_only=False)
    graph, present = pool["graph"], pool["present"]
    assert graph.shape[0] == len(pool_indices) == present.shape[0]

    pos_of_global = {g: i for i, g in enumerate(pool_indices)}
    for seed in range(10):
        probe = gray_probe_indices(seed)
        rows = [pos_of_global[g] for g in probe]
        # row i of the slice must be probe[i]
        assert [pool_indices[r] for r in rows] == probe
        train, _, test = celeba_split_indices(seed)
        assert not (set(probe) & set(train)), f"probe leaks into train for seed {seed}"
        assert set(probe) <= set(test)
        name = f"CelebA-gray-split-{seed}"
        torch.save(
            {"present": present[rows], "graph": graph[rows]},
            join(pred_dir, f"{name}-o{max_objects}.graph.pt"),
        )
        # global indices of each row, so downstream neural extraction can key
        # on the image rather than on a positional coincidence
        torch.save(probe, join(pred_dir, f"{name}.indices.pt"))
        log.info(f"Wrote {name}: {len(rows)} rows")


def prep(
    cfg, dino_labels, json_path: str, max_objects, sorted_global_index: bool = False
) -> tuple[Tensor, Tensor]:
    log.info(f"Loading from  {json_path} ...")
    json_data = json.load(open(json_path, "r"))

    frame_indices = [int(entry["index"]) for entry in json_data]
    if sorted_global_index:
        # pooled grayscale probe: the `index` field holds the GLOBAL Celeb-A
        # index, so pin the row order explicitly instead of relying on a set
        # (whose only role here is to supply `len`).
        assert len(set(frame_indices)) == len(frame_indices), "duplicate indices in JSON"
        assert frame_indices == sorted(frame_indices), "JSON not in sorted global-index order"
        indices = frame_indices
    else:
        indices = set(frame_indices)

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

        if "img_size" in frame:
            img_size = frame["img_size"]
        else:
            img_size = (224, 224)

        for o, obj in enumerate(frame["predictions"]):

            label = obj["label"]  # .lower().replace(" ", "_")

            if obj["score"] < threshold or label not in text_labels:
                # print(f"skipping {obj['score']} - {label}")
                # log.debug(f"skipping {obj['score']} - {label}")
                continue
            else:
                pass
                # log.debug(f"got {label}")

            entry = {
                "frame": n,
                "object": o,
                "label": text_labels.index(label),
                "score": obj["score"],
            }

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
