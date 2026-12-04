#!/usr/bin/env python3
""" """
import os
from typing import List

import hydra
import pandas as pd
import torch.nn
from omegaconf import OmegaConf

from compiler import ConstraintCompiler
from detectors import *
from graph_detector import (
    MLNGCombinedDetector,
    MLNGDetector,
    MLNGFusionDetector,
    MLNGMahaDetector,
    MLNGViMDetector,
    MLNGWeightedViMDetector,
)
from mln import MLN
from preprocess import create_category_value_map
from shared import PLL_LOSSES, build_domain
from shared import train_mln_pseudo, load_scene_graphs, load_scene_graph

log = logging.getLogger(__name__)


def prep_data(data):

    data = {
        key.lower()
        .replace("-", "_")
        .replace("_logits", "-logits")
        .replace("_features", "-features")
        .replace("_labels", "-labels"): value
        for key, value in data.items()
    }

    log.info(list(data.keys()))

    if "label-labels" in data:
        data["labels"] = data["label-labels"]
    else:
        data["labels"] = data["labels"]

    return data


@hydra.main(config_path="config", config_name="test.yaml", version_base="1.2")
def main(cfg):
    log.info("\n" + OmegaConf.to_yaml(cfg))
    log.info(f"Output-dir: {get_output_dir()}")
    try:
        results = []
        for seed in range(cfg.n_seeds):
            log.info(f"Seed: {seed}")
            detectors = fit_all_detectors(cfg, seed)
            log.info(f"Detectors: {len(detectors)}")
            result = evaluate_all(cfg, seed, detectors)
            results.append(result)

        df = pd.concat(results)
        df.to_pickle(join(get_output_dir(), "results.pkl"))
        df.to_csv(join(get_output_dir(), "results.csv"))

        agg_results = (
            df.groupby(["Method", "Dataset"])
            .agg(["mean"])
            .groupby(["Method"])
            .agg(["mean", "sem"])[["AUROC", "AUPR-IN", "AUPR-OUT", "FPR95TPR"]]
        )
        log.info("\n" + agg_results.to_string())

        agg_results.to_pickle(join(get_output_dir(), "results-agg.pkl"))
        agg_results.to_csv(join(get_output_dir(), "results-agg.csv"))

    except Exception as e:
        log.exception(e)
    return float("-inf")


def get_constraints(cfg: OmegaConf):
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}
    log.info(attribute_index_map)

    log.info(create_category_value_map(cfg.classes))
    compiler = ConstraintCompiler(
        attribute_index_map, category_value_map=create_category_value_map(cfg.classes),
        grounding=cfg.mln.get("grounding", "leading"),
    )

    namespace = {}
    global_namespace = {
        "torch": torch,
    }

    for constraint_str in cfg.constraints:
        constraint_name = (
            constraint_str.replace(" ", "_")
            .replace("->", "implies")
            .replace("!=", "_neq_")
            .replace("=", "_eq_")
            .replace("(", "_")
            .replace(")", "_")
            .replace(",", "")
        )

        generated_code = compiler.compile(constraint_str, constraint_name)
        log.debug(generated_code)
        exec(generated_code, global_namespace, namespace)

    rule_fn = list(namespace.values())
    return rule_fn


def fit_all_detectors(cfg, seed) -> List[Detector]:

    # OOD dataset will not be used for fitting; just need any to satisfy the loader
    _, _, train_graph = load_scene_graphs(
        cfg, ood_dataset="Textures", split_seed=seed
    )

    constraints = get_constraints(cfg)[:]
    detectors = []

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]
        log.info(f"Limiting number of rules to {len(constraints)}")

    category_value_map = create_category_value_map(cfg.classes)

    domain = build_domain(category_value_map, cfg.attributes, cfg.relations, loss=cfg.mln.loss)

    mln = MLN(constraints=constraints, domain=domain)
    torch.nn.init.constant_(mln.w.data, cfg.mln.init)

    if cfg.mln.loss in PLL_LOSSES:
        train_mln_pseudo(
            cfg.device,
            cfg.mln.lr,
            cfg.mln.epochs,
            mln,
            train_graph.graph,
            train_graph.present,
            pll_batch_size=cfg.mln.get("pll_batch_size", None),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    torch.save(mln.w.data, join(get_output_dir(), f"mln-{seed}.pt"))

    detectors.extend(initialize_detectors(cfg, mln, seed, train_graph))
    return detectors


def initialize_detectors(cfg, mln, seed, train_graph) -> List[Detector]:
    label_net = torch.load(
        join(cfg.paths.models, f"model-{cfg.target_att}-{seed:05d}.pt"),
        weights_only=False,
    )

    w, b = get_weights_and_biases(label_net)

    # Hyperparameters below (ViM d, DICE p, NCI alpha, KNN k, GEN gamma/M,
    # NECO d) were tuned once via Textures-val grid search
    # (scratch/coco/hpo.py, using pytorch_ood's own GridSearch) and are
    # hardcoded here rather than re-searched on every run.
    vim = ViMDetector(
        w, b, attribute=cfg.target_att, target_att_index=cfg.target_att_index, d=128
    )
    dice = DICEDetector(
        w, b, attribute=cfg.target_att, target_att_index=cfg.target_att_index, p=30
    )
    maha = MahalanobisDetector(
        attribute=cfg.target_att, target_att_index=cfg.target_att_index
    )

    head = torch.nn.Linear(w.shape[0], w.shape[1], dtype=torch.float32)
    head.weight.data = w.float()
    head.bias.data = b.float()
    head = head.to(cfg.device)

    nci = NCIDetector(head, alpha=0.001, attribute=cfg.target_att)
    # SHE excluded: crashes with a CUDA indexing assert on COCO's multi-label
    # setup (pytorch_ood's SHE builds per-class prototypes via the
    # classifier head's argmax-predicted class, unlike KNN/fDBD/GEN/NECO
    # which are feature/logit-only and don't hit this) -- needs its own
    # investigation before it can be trusted here, not resolved in this pass.
    knn = KNNDetector(attribute=cfg.target_att, k=50)
    fdbd = FDBDDetector(head, attribute=cfg.target_att)
    gen = GENDetector(attribute=cfg.target_att, gamma=0.01, M=100)
    neco = NECODetector(attribute=cfg.target_att, d=100)
    ebo = EBODetector(attribute=cfg.target_att)

    detectors: List[Detector] = [
        nci,
        vim,
        dice,
        maha,
        MSPDetector(attribute=cfg.target_att),
        ebo,
        knn,
        fdbd,
        gen,
        neco,
        MLNGDetector(mln),
        *[
            MLNGViMDetector(
                mln,
                vim,
                name=f"MLN+ViM ({f})",
                attribute=cfg.target_att,
                dist=cfg.fit_score_dist,
                fusion=f,
            )
            for f in ["multiplicative", "additive", "min", "max"]
        ],
        *[
            MLNGMahaDetector(
                mln,
                maha,
                name=f"MLN+Mahalanobis ({f})",
                attribute=cfg.target_att,
                dist=cfg.fit_score_dist,
                fusion=f,
            )
            for f in ["multiplicative", "additive", "min", "max"]
        ],
        MLNGFusionDetector(mln, ebo, name="MLN+EBO", dist=cfg.fit_score_dist),
        MLNGFusionDetector(mln, dice, name="MLN+DICE", dist=cfg.fit_score_dist),
        MLNGFusionDetector(mln, nci, name="MLN+NCI", dist=cfg.fit_score_dist),
        # MCM excluded: COCO has no CLIP features extracted.
    ]

    if cfg.get("use_weighted_fusion", False):
        # Ported from rival10/test.py (2026-11-04): fusion weights tuned on the ID fitting split
        # vs Textures, see MLNGWeightedViMDetector. Textures is also the KB search's validation
        # set and is excluded from the reported mean.
        tex_neural = prep_data(torch.load(
            join(cfg.paths.predictions, f"data-Textures-{seed:05d}.pt"), weights_only=False))
        tex_graph = load_scene_graph("Textures", cfg.paths.predictions_dino, cfg.max_objects)
        detectors.extend(
            MLNGWeightedViMDetector(
                mln, vim, (tex_neural, tex_graph), name=f"MLN+ViM ({f})",
                attribute=cfg.target_att, dist=cfg.fit_score_dist, fusion=f,
            )
            for f in ["weighted-interp", "weighted-free"]
        )

    fitting_data = torch.load(
        join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
        weights_only=False,
    )
    fitting_data = prep_data(fitting_data)

    for detector in detectors:
        if isinstance(detector, MLNGCombinedDetector):
            detector.fit(cfg, fitting_data, train_graph)
        else:
            detector.fit(cfg, fitting_data)

    return detectors


def evaluate_all(cfg, seed, detectors: List[Detector]) -> pd.DataFrame:
    m = cfg.max_objects

    # load ID neural rep data
    path = join(cfg.paths.predictions, f"data-{cfg.validate_on}-{seed:05d}.pt")
    log.info(f"Loading test ID data from {path}")
    id_neural_reps = torch.load(path, weights_only=False)
    id_neural_reps = prep_data(id_neural_reps)

    # load ID graph data
    id_graph = load_scene_graph(cfg.validate_on, cfg.paths.predictions_dino, m)

    result_dfs = []

    for dataset_name in cfg.datasets:
        ood_graph = load_scene_graph(dataset_name, cfg.paths.predictions_dino, m)

        path = join(cfg.paths.predictions, f"data-{dataset_name}-{seed:05d}.pt")
        log.info(f"Evaluating on dataset '{dataset_name}' from '{path}'")
        ood_neural_reps = torch.load(path, weights_only=False)
        ood_neural_reps = prep_data(ood_neural_reps)

        for detector in detectors:
            log.info(f"Evaluating {detector} on dataset '{dataset_name}'")

            if isinstance(detector, MLNGCombinedDetector):
                metrics = detector.evaluate(
                    cfg,
                    id_neural_reps,
                    id_graph.graph,
                    id_graph.present,
                    ood_neural_reps,
                    ood_graph.graph,
                    ood_graph.present,
                    dataset_name=dataset_name,
                )
            elif isinstance(detector, MLNGDetector):
                metrics = detector.evaluate(
                    cfg.device,
                    id_graph.graph,
                    id_graph.present,
                    ood_graph.graph,
                    ood_graph.present,
                    dataset_name=dataset_name,
                )
            else:
                metrics = detector.evaluate(
                    cfg, id_neural_reps, ood_neural_reps, dataset_name=dataset_name
                )

            if hasattr(detector, "to"):
                detector.to("cpu")

            result = pd.DataFrame([{k: v * 100 for k, v in metrics.compute().items()}])
            result["Dataset"] = dataset_name
            result["Method"] = detector.name
            result["Seed"] = seed
            result_dfs.append(result)

    return pd.concat(result_dfs)


if __name__ == "__main__":
    main()
