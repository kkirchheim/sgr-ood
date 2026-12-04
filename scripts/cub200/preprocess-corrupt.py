#!/usr/bin/env python3
"""
Perception-robustness rebuttal study (reviewer c6VW): generate corrupted graph
tensors for the ID-test split + the standard OOD sets by intervening on raw
Grounding-DINO detections *before* predicate construction, then reusing the
existing, unchanged `prep()` from preprocess.py to build graph tensors from
the corrupted detections. This automatically propagates corruption into
geometry-derived unary predicates (size/aspect/location) and all binary
relations (rel_position/containment), since those are recomputed from box
coordinates either way.

Produces tensors named `{dataset}-o{max_objects}-corrupt-{mode}-{severity}.graph.pt`
alongside the existing clean `{dataset}-o{max_objects}.graph.pt` files.
"""
import hydra
from pytorch_ood.utils import fix_random_seed
from os.path import join
import os
import sys
import json
import tempfile
import logging
import zlib

import torch

from shared import corrupt_json_detections
# moved from cub200/ into scripts/cub200/; preprocess.py stays in cub200/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cub200"))
from preprocess import prep

log = logging.getLogger(__name__)

ID_TEST_SPLIT = "CUB200-test"

# matches config/test.yaml's `datasets:` (the 5 standard OOD sets used for eval)
OOD_DATASETS = ["Places365", "iNaturalist", "ImageNetO", "FoolingImages", "NINCO"]

MODES = {
    "drop": [0.1, 0.25, 0.5],
    "relabel": [0.1, 0.25, 0.5],
    "boxjitter": [0.05, 0.1, 0.2],
}


@hydra.main(config_path="../../cub200/config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    fix_random_seed(cfg.seed)

    max_objects = cfg.max_objects
    pred_dir = cfg.paths.predictions_dino
    dino_labels = cfg.dino_labels
    class_labels = cfg.classes

    dataset_names = [ID_TEST_SPLIT] + OOD_DATASETS

    for dataset_name in dataset_names:
        json_path = join(pred_dir, f"predictions-{dataset_name}.json")
        json_data = json.load(open(json_path, "r"))

        for mode, severities in MODES.items():
            for severity in severities:
                suffix = f"{mode}-{severity:.2f}"
                tensor_path = join(
                    pred_dir, f"{dataset_name}-o{max_objects}-corrupt-{suffix}.graph.pt"
                )
                if os.path.exists(tensor_path):
                    log.info(f"Tensor for {dataset_name} ({suffix}) exists, skipping")
                    continue

                seed = zlib.crc32(f"{cfg.seed}-{dataset_name}-{mode}-{severity}".encode()) % (2**31)
                corrupted = corrupt_json_detections(
                    json_data, mode=mode, severity=severity, vocab=dino_labels, seed=seed
                )

                with tempfile.NamedTemporaryFile(
                    "w", suffix=".json", delete=False
                ) as f:
                    json.dump(corrupted, f)
                    tmp_path = f.name
                try:
                    present_tensor, graph_tensor = prep(
                        cfg, dino_labels, class_labels, tmp_path, max_objects
                    )
                finally:
                    os.unlink(tmp_path)

                torch.save(
                    {"present": present_tensor, "graph": graph_tensor}, tensor_path
                )
                log.info(f"Saved {tensor_path}")

    log.info("Finished")


if __name__ == "__main__":
    main()
