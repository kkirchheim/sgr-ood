#!/usr/bin/env python3
""" """
import os
from functools import lru_cache
import logging
from os.path import join
import re
import torch
import torch.nn
from typing import List
import hydra
import pandas as pd
from omegaconf import OmegaConf

from compiler import ConstraintCompiler
from shared import PLL_LOSSES, build_domain
from shared import get_output_dir, train_mln_pseudo, SceneGraph
from detectors import *
from mln import MLN
from graph_detector import (
    MLNGCombinedDetector,
    MLNGDetector,
    MLNGFusionDetector,
    MLNGMahaDetector,
    MLNGViMDetector,
    MLNGWeightedViMDetector,
    WeightedFusionDetector,
    MyLogicDetector,
    ProjectedLabelMLNDetector,
    RelationsOnlyMLNDetector,
    UnaryOnlyMLNDetector,
    build_object_frequency_detector,
    build_relation_frequency_detector,
    build_object_count_detector,
    build_graph_knn_detector,
    build_graph_knn_detector_kb_restricted,
    build_atom_freq_detector_kb_restricted,
    build_graph_knn_detector_mln_features,
    build_atom_freq_detector_mln_features,
)

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _cub200_class_names():
    """Derive the 200 species names (in class-index order) from cub-labels.csv's
    path column, e.g. '001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    df = pd.read_csv("cub-labels.csv")
    folder = df["path"].apply(lambda p: p.split("/")[-2])
    mapping = (
        pd.DataFrame({"class": df["class"], "folder": folder})
        .drop_duplicates()
        .sort_values("class")
    )
    names = [
        f.split(".", 1)[1].replace("_", " ") for f in mapping["folder"].tolist()
    ]
    assert len(names) == 200, f"expected 200 CUB-200 classes, got {len(names)}"
    return names


def build_mcm_detector(cfg):
    from transformers import CLIPModel, CLIPTokenizer
    from shared import clip_text_embeddings

    clip_name = cfg.get("clip_model", "openai/clip-vit-base-patch16")
    clip_model = (
        CLIPModel.from_pretrained(clip_name, use_safetensors=True)
        .to(cfg.device)
        .eval()
    )
    tokenizer = CLIPTokenizer.from_pretrained(clip_name)

    text_embeddings = clip_text_embeddings(
        clip_model, tokenizer, _cub200_class_names(), cfg.device
    )
    clip_model.cpu()
    return MCMDetector(text_embeddings=text_embeddings)


_PREDICATE_NAME_PATTERN = re.compile(r"([A-Za-z_]\w*)\s*\(")
_LABEL_ATOM_PATTERN = re.compile(
    r"label\s*\(\s*([A-Za-z_]\w*)\s*\)\s*=\s*([A-Za-z_]\w*)"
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


def prep_data(data):

    data = {
        key.lower()
        .replace("-", "_")
        .replace("_logits", "-logits")
        .replace("_features", "-features")
        .replace("_labels", "-labels"): value
        for key, value in data.items()
    }

    # log.info(list(data.keys()))

    if "class-labels" in data:
        data["labels"] = data["class-labels"]
    else:
        data["labels"] = data["labels"]
    # data["labels"] = data["class-labels"]
    # print(list(data.keys()))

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

        # Average over the 5 OOD datasets first (per seed), THEN compute SEM
        # across the 10 seed-rows -- gives genuine cross-seed standard error,
        # matching the "different random seeds" framing in the paper's table
        # captions. The previous groupby(["Method","Dataset"]) order computed
        # SEM across datasets instead (after averaging away seeds first),
        # which is a different statistic that silently collapses to a
        # near-zero-information "0.00" for any seed-invariant detector's
        # cross-DATASET spread being mistaken for cross-seed spread -- see
        # experiments/2026-09-19-graph-knn-baseline-promotion.md's SEM-
        # convention-fix section. Point-estimate "mean" values are unaffected
        # (grouping order doesn't change the overall mean under this fully-
        # crossed seeds x datasets design).
        agg_results = (
            df.groupby(["Method", "Seed"])[["AUROC", "AUPR-IN", "AUPR-OUT", "FPR95TPR"]]
            .agg(["mean"])
            .groupby(["Method"])
            .agg(["mean", "sem"])[["AUROC", "AUPR-IN", "AUPR-OUT", "FPR95TPR"]]
        )
        log.info("\n" + agg_results.to_string())

        agg_results.to_pickle(join(get_output_dir(), "results-agg.pkl"))
        agg_results.to_csv(join(get_output_dir(), "results-agg.csv"))

        # r = agg_results.loc["MLN+Ensemble"]["AUROC"]["mean"]["mean"]

        # writer = SummaryWriter(get_output_dir())
        # writer.add_hparams(dict(cfg.mln), metric_dict={"AUROC": r})

        # return r

    except Exception as e:
        log.exception(e)
    return float("-inf")


@lru_cache(maxsize=10)
def load_scene_graph_data(cfg, seed, ood_dataset, corrupt_suffix=None):
    """
    :param corrupt_suffix: perception-robustness study -- if set (e.g. "drop-0.25"),
        loads the corrupted `-corrupt-{corrupt_suffix}.graph.pt` variant for the
        ID (validate_on) and OOD tensors. MLN training data (mln.train_on) is
        always loaded clean.
    """
    max_objects = cfg.max_objects

    log.info(f"Loading data for ID train/val/test and OOD {ood_dataset} ...")

    tensor_path = join(
        cfg.paths.predictions_dino, f"{cfg.mln.train_on}-o{max_objects}.graph.pt"
    )
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"{tensor_path}")
    else:
        log.info(f"Loading ID (train) graph tensors from {tensor_path}")
        t = torch.load(tensor_path)
        train_tensor = t["graph"]
        train_present = t["present"]

    id_suffix = f"-corrupt-{corrupt_suffix}" if corrupt_suffix else ""
    tensor_path = join(
        cfg.paths.predictions_dino,
        f"{cfg.validate_on}-o{max_objects}{id_suffix}.graph.pt",
    )
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"{tensor_path}")
    else:
        log.info(f"Loading ID (val) graph tensors from {tensor_path}")
        t = torch.load(tensor_path)
        id_tensor = t["graph"]
        id_present = t["present"]

    log.debug(f"{id_tensor.shape=} {id_present.shape=}")

    tensor_path = join(
        cfg.paths.predictions_dino,
        f"{ood_dataset}-o{max_objects}{id_suffix}.graph.pt",
    )
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"{tensor_path}")
    else:
        log.info(f"Loading OOD graph tensors from {tensor_path}")
        t = torch.load(tensor_path)
        ood_tensor = t["graph"]
        ood_present = t["present"]

    return id_tensor, id_present, ood_tensor, ood_present, train_tensor, train_present


def get_constraints(cfg: OmegaConf, normalize: bool = False, damln: bool = False):
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}
    log.info(attribute_index_map)
    compiler = ConstraintCompiler(
        attribute_index_map, category_value_map=create_category_value_map(cfg),
        grounding=cfg.mln.get("grounding", "leading"),
    )

    # Create a dedicated namespace dictionary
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

        generated_code = compiler.compile(
            constraint_str, constraint_name, normalize=normalize, damln=damln
        )

        log.debug(generated_code)

        # Execute the generated code within this namespace
        exec(generated_code, global_namespace, namespace)

    rule_fn = list(namespace.values())
    return rule_fn


def get_projected_label_constraint_strings(cfg: OmegaConf) -> List[str]:
    rewritten = []
    dropped = []

    for constraint in cfg.constraints:
        predicate_names = _PREDICATE_NAME_PATTERN.findall(constraint)
        if any(name != "label" for name in predicate_names):
            dropped.append(constraint)
            continue

        rewritten_constraint = _LABEL_ATOM_PATTERN.sub(r"\2(\1)", constraint)
        rewritten.append(rewritten_constraint)

    if dropped:
        log.info(f"Dropping {len(dropped)} non-label constraints for label-only MLN")
        for constraint in dropped:
            log.debug(f"Dropped constraint: {constraint}")

    if not rewritten:
        log.warning("No label-only constraints remain for projected MLN")

    return rewritten


def get_projected_label_constraints(cfg: OmegaConf):
    compiler = ConstraintCompiler(
        {label: idx for idx, label in enumerate(cfg.classes)},
        category_value_map={},
        grounding=cfg.mln.get("grounding", "leading"),
    )

    namespace = {}
    global_namespace = {
        "torch": torch,
    }

    for constraint_str in get_projected_label_constraint_strings(cfg):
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
        exec(generated_code, global_namespace, namespace)

    return list(namespace.values())


def get_unary_only_constraint_strings(cfg: OmegaConf) -> List[str]:
    dropped = []
    kept = []
    relation_names = set(cfg.relations)

    for constraint in cfg.constraints:
        predicate_names = _PREDICATE_NAME_PATTERN.findall(constraint)
        if any(name in relation_names for name in predicate_names):
            dropped.append(constraint)
            continue
        kept.append(constraint)

    if dropped:
        log.info(
            f"Dropping {len(dropped)} relational constraints for unary-only MLN"
        )
        for constraint in dropped:
            log.debug(f"Dropped relational constraint: {constraint}")

    if not kept:
        log.warning("No unary-only constraints remain for unary-only MLN")

    return kept


def get_unary_only_constraints(cfg: OmegaConf):
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}
    compiler = ConstraintCompiler(
        attribute_index_map,
        category_value_map=create_category_value_map(cfg),
        grounding=cfg.mln.get("grounding", "leading"),
    )

    namespace = {}
    global_namespace = {
        "torch": torch,
    }

    for constraint_str in get_unary_only_constraint_strings(cfg):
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
        exec(generated_code, global_namespace, namespace)

    return list(namespace.values())


def get_relations_only_constraint_strings(cfg: OmegaConf) -> List[str]:
    """Complement of get_unary_only_constraint_strings: keep only constraints
    that mention at least one relational predicate (rel_position, containment),
    dropping every pure-unary constraint."""
    dropped = []
    kept = []
    relation_names = set(cfg.relations)

    for constraint in cfg.constraints:
        predicate_names = _PREDICATE_NAME_PATTERN.findall(constraint)
        if any(name in relation_names for name in predicate_names):
            kept.append(constraint)
        else:
            dropped.append(constraint)

    if dropped:
        log.info(
            f"Dropping {len(dropped)} unary-only constraints for relations-only MLN"
        )
        for constraint in dropped:
            log.debug(f"Dropped unary constraint: {constraint}")

    if not kept:
        log.warning("No relational constraints remain for relations-only MLN")

    return kept


def get_relations_only_constraints(cfg: OmegaConf):
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}
    compiler = ConstraintCompiler(
        attribute_index_map,
        category_value_map=create_category_value_map(cfg),
        grounding=cfg.mln.get("grounding", "leading"),
    )

    namespace = {}
    global_namespace = {
        "torch": torch,
    }

    for constraint_str in get_relations_only_constraint_strings(cfg):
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
        exec(generated_code, global_namespace, namespace)

    return list(namespace.values())


def fit_all_detectors(cfg, seed) -> List[Detector]:

    # OOD dataset will not be used
    id_tensor, id_present, ood_tensor, ood_present, train_tensor, train_present = (
        load_scene_graph_data(cfg, seed, ood_dataset="Textures")
    )

    constraints = get_constraints(cfg)[:]
    detectors = []

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]
        log.info(f"Limiting number of rules to {len(constraints)}")

    category_value_map = create_category_value_map(cfg)

    domain = build_domain(category_value_map, cfg.attributes, cfg.relations, loss=cfg.mln.loss)

    #  data_normal = get_predictions(data, cfg.attributes[:-1])
    mln = MLN(constraints=constraints, domain=domain)
    torch.nn.init.constant_(mln.w.data, cfg.mln.init)

    if cfg.mln.loss in PLL_LOSSES:
        train_mln_pseudo(
            cfg.device,
            cfg.mln.lr,
            cfg.mln.epochs,
            mln,
            train_tensor,
            train_present,
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )

        log.info(f"MLN weights: {mln.w.data}")
        # train_mln_pseudo(cfg, mln, data_train)
    else:
        raise ValueError()

    torch.save(mln.w.data, join(get_output_dir(), f"mln-{seed}.pt"))

    train_graph = SceneGraph(train_tensor, train_present)
    detectors.extend(initialize_detectors(cfg, mln, seed, train_graph))

    # Ablation detectors (opt-in via config flags).
    if cfg.get("use_unary_only_mln", False):
        detectors.append(build_unary_only_detector(cfg, train_graph))
    if cfg.get("use_relations_only_mln", False):
        detectors.append(build_relations_only_detector(cfg, train_graph))
    if cfg.get("use_presence_only_mln", False):
        detectors.append(build_projected_label_detector(cfg, train_graph))
    if cfg.get("use_normalized_mln", False):
        detectors.append(build_normalized_mln_detector(cfg, train_graph))
    if cfg.get("use_damln_mln", False):
        detectors.append(build_damln_detector(cfg, train_graph))
    if cfg.get("use_object_freq", False):
        detectors.append(build_object_frequency_detector(cfg, train_graph, category_value_map))
    if cfg.get("use_object_count", False):
        detectors.append(build_object_count_detector(cfg))
    if cfg.get("use_relation_freq", False):
        detectors.append(build_relation_frequency_detector(cfg, train_graph, category_value_map))
    if cfg.get("use_graph_knn", False):
        gk_det = build_graph_knn_detector(cfg, train_graph, category_value_map, k=cfg.get("graph_knn_k", 5))
        detectors.append(gk_det)
        vim_det = next((d for d in detectors if d.name == "ViM"), None)
        if vim_det is not None:
            gk_vim_det = MLNGFusionDetector(gk_det, vim_det, name="GraphKNN+ViM", dist=cfg.fit_score_dist)
            # initialize_detectors() already ran its own internal fit loop
            # before returning, so baselines/fusions appended here (after
            # that call) are never picked up by any later generic loop --
            # this detector must fit itself explicitly, same fitting_data
            # convention initialize_detectors() used internally.
            gk_vim_fitting_data = prep_data(
                torch.load(
                    join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
                    weights_only=False,
                )
            )
            gk_vim_det.fit(cfg, gk_vim_fitting_data, train_graph)
            detectors.append(gk_vim_det)
    if cfg.get("use_graph_knn_kb_restricted", False):
        gk_kb_det = build_graph_knn_detector_kb_restricted(
            cfg, train_graph, category_value_map, cfg.constraints, k=cfg.get("graph_knn_k", 5)
        )
        detectors.append(gk_kb_det)
        vim_det = next((d for d in detectors if d.name == "ViM"), None)
        if vim_det is not None:
            gk_kb_vim_det = MLNGFusionDetector(
                gk_kb_det, vim_det, name=f"{gk_kb_det.name}+ViM", dist=cfg.fit_score_dist
            )
            # See the analogous use_graph_knn block above: initialize_detectors()
            # already ran its own internal fit loop before returning, so this
            # must fit itself explicitly.
            gk_kb_vim_fitting_data = prep_data(
                torch.load(
                    join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
                    weights_only=False,
                )
            )
            gk_kb_vim_det.fit(cfg, gk_kb_vim_fitting_data, train_graph)
            detectors.append(gk_kb_vim_det)
    if cfg.get("use_atom_freq_kb_restricted", False):
        af_kb_det = build_atom_freq_detector_kb_restricted(cfg, train_graph, category_value_map, cfg.constraints)
        detectors.append(af_kb_det)
        vim_det = next((d for d in detectors if d.name == "ViM"), None)
        if vim_det is not None:
            # AtomFreq, not GraphKNN, is the correct "mln" role for this
            # low-dimensional/discrete vocab when fusing with ViM: kNN's
            # score collapses onto a handful of tied values here (heavy
            # exact-duplicate clustering, see AtomFreqDetector's docstring),
            # so GraphKNN (KB-atoms)+ViM degenerates to ~= GraphKNN (KB-atoms)
            # alone under multiplicative fusion -- confirmed empirically
            # 2026-09-20 (see experiments/2026-09-20-graph-knn-vim-fusion-bug.md).
            af_kb_vim_det = MLNGFusionDetector(
                af_kb_det, vim_det, name=f"{af_kb_det.name}+ViM", dist=cfg.fit_score_dist
            )
            # See the use_graph_knn block above: initialize_detectors() already
            # ran its own internal fit loop before returning, so this must fit
            # itself explicitly.
            af_kb_vim_fitting_data = prep_data(
                torch.load(
                    join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
                    weights_only=False,
                )
            )
            af_kb_vim_det.fit(cfg, af_kb_vim_fitting_data, train_graph)
            detectors.append(af_kb_vim_det)
    if cfg.get("use_graph_knn_mln_features", False):
        gk_mlnf_det = build_graph_knn_detector_mln_features(cfg, train_graph, mln, k=cfg.get("graph_knn_k", 5))
        detectors.append(gk_mlnf_det)
        vim_det = next((d for d in detectors if d.name == "ViM"), None)
        if vim_det is not None:
            gk_mlnf_vim_det = MLNGFusionDetector(
                gk_mlnf_det, vim_det, name=f"{gk_mlnf_det.name}+ViM", dist=cfg.fit_score_dist
            )
            # See the analogous use_graph_knn block above: initialize_detectors()
            # already ran its own internal fit loop before returning, so this
            # must fit itself explicitly.
            gk_mlnf_vim_fitting_data = prep_data(
                torch.load(
                    join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
                    weights_only=False,
                )
            )
            gk_mlnf_vim_det.fit(cfg, gk_mlnf_vim_fitting_data, train_graph)
            detectors.append(gk_mlnf_vim_det)
    if cfg.get("use_atom_freq_mln_features", False):
        af_mlnf_det = build_atom_freq_detector_mln_features(cfg, train_graph, mln)
        detectors.append(af_mlnf_det)
        vim_det = next((d for d in detectors if d.name == "ViM"), None)
        if vim_det is not None:
            # See the use_atom_freq_kb_restricted block above: AtomFreq, not
            # GraphKNN, is the correct "mln" role here when fusing with ViM.
            af_mlnf_vim_det = MLNGFusionDetector(
                af_mlnf_det, vim_det, name=f"{af_mlnf_det.name}+ViM", dist=cfg.fit_score_dist
            )
            af_mlnf_vim_fitting_data = prep_data(
                torch.load(
                    join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"),
                    weights_only=False,
                )
            )
            af_mlnf_vim_det.fit(cfg, af_mlnf_vim_fitting_data, train_graph)
            detectors.append(af_mlnf_vim_det)

    if cfg.get("use_weighted_fusion", False):
        # Tuned-weight fusion (weighted-interp, see WeightedFusionDetector) for every fused
        # detector that is not already weighted: SGR+X for each neural X (ViM has its own
        # MLNGWeightedViMDetector) and the knowledge-free controls fused with ViM. Same holdout
        # (ID fitting split vs Textures) as SGR+ViM (weighted-*).
        from shared import load_scene_graph as _load_graph
        holdout = (
            prep_data(torch.load(join(cfg.paths.predictions, f"data-Textures-{seed:05d}.pt"), weights_only=False)),
            _load_graph("Textures", cfg.paths.predictions_dino, cfg.max_objects),
        )
        fitting_data = prep_data(torch.load(
            join(cfg.paths.predictions, f"data-{cfg.fit_score_dist_on}-{seed:05d}.pt"), weights_only=False))
        bases = [d for d in detectors if isinstance(d, MLNGCombinedDetector)
                 and not isinstance(d, (MLNGViMDetector, WeightedFusionDetector))
                 and d.fusion == "multiplicative"]
        for base in bases:
            wdet = WeightedFusionDetector(base, holdout)
            wdet.fit(cfg, fitting_data, train_graph)
            detectors.append(wdet)

    return detectors


def build_normalized_mln_detector(cfg, train_graph: SceneGraph) -> MLNGDetector:
    """Domain-size-aware MLN: each formula's statistic is the *fraction* of
    present groundings that are true (count / P**k) instead of the raw count,
    making the energy invariant to the number of detected objects. Kept as a
    separate detector so the canonical MLN and existing results are unaffected.
    """
    constraints = get_constraints(cfg, normalize=True)

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]

    category_value_map = create_category_value_map(cfg)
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
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"Normalized MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    return MLNGDetector(mln, name="MLN (normalized)")


def build_damln_detector(cfg, train_graph: SceneGraph) -> MLNGDetector:
    """Domain-Size Aware MLN (Mittal et al., AISTATS 2019): each formula's
    statistic is scaled by P^(V - a_min) -- the connection count of its
    worst-connected predicate occurrence -- rather than the raw canonical
    count. See compiler.compile_constraint(damln=True) for the derivation.
    Kept as a separate detector so the canonical MLN is unaffected."""
    constraints = get_constraints(cfg, damln=True)

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]

    category_value_map = create_category_value_map(cfg)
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
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"DA-MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    return MLNGDetector(mln, name="MLN (DA-MLN)")


def build_projected_label_detector(cfg, train_graph: SceneGraph) -> ProjectedLabelMLNDetector:
    constraints = get_projected_label_constraints(cfg)

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]
        log.info(
            f"Limiting label-only MLN to {len(constraints)} projected constraints"
        )

    domain = [range(2) for _ in cfg.classes]
    mln = MLN(constraints=constraints, domain=domain)
    torch.nn.init.constant_(mln.w.data, cfg.mln.init)

    label_channel = (list(cfg.attributes) + list(cfg.relations)).index("label")
    detector = ProjectedLabelMLNDetector(
        mln=mln,
        label_names=list(cfg.classes),
        label_channel=label_channel,
    )

    projected_train_graph, projected_train_present = detector.project(
        train_graph.graph,
        train_graph.present,
    )

    if cfg.mln.loss in PLL_LOSSES:
        train_mln_pseudo(
            cfg.device,
            cfg.mln.lr,
            cfg.mln.epochs,
            mln,
            projected_train_graph,
            projected_train_present,
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"Projected label-only MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    return detector


def build_unary_only_detector(cfg, train_graph: SceneGraph) -> UnaryOnlyMLNDetector:
    constraints = get_unary_only_constraints(cfg)

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]
        log.info(
            f"Limiting unary-only MLN to {len(constraints)} filtered constraints"
        )

    category_value_map = create_category_value_map(cfg)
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
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"Unary-only MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    return UnaryOnlyMLNDetector(mln=mln)


def build_relations_only_detector(
    cfg, train_graph: SceneGraph
) -> RelationsOnlyMLNDetector:
    """Ablation: complement of the unary-only MLN -- keep only constraints that
    mention a relational predicate, dropping pure-unary ones."""
    constraints = get_relations_only_constraints(cfg)

    if "ablation_n_rules" in cfg and cfg.ablation_n_rules:
        constraints = constraints[: cfg.ablation_n_rules]
        log.info(
            f"Limiting relations-only MLN to {len(constraints)} filtered constraints"
        )

    category_value_map = create_category_value_map(cfg)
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
            pll_batch_size=cfg.mln.get("pll_batch_size", cfg.mln.get("batch_size", None)),
            line_search_fn=cfg.mln.get("line_search", None),
        )
        log.info(f"Relations-only MLN weights: {mln.w.data}")
    else:
        raise ValueError()

    return RelationsOnlyMLNDetector(mln=mln)


def initialize_detectors(cfg, mln, seed, train_graph) -> List[Detector]:

    # Per-detector opt-out guards (mirrors the use_object_freq/use_graph_knn
    # style ablation flags in fit_all_detectors). `use_baselines` is a single
    # blanket default for all of them -- set use_baselines=false to run only
    # SGR (MLN)/MyLogicDetector plus whatever ablation flags are explicitly
    # turned on (e.g. use_graph_knn=true), skipping every neural baseline and
    # MLN+X fusion (including MCM's CLIP/HuggingFace Hub load, the slowest
    # part of this function) -- or flip individual `use_<name>` flags for
    # finer control while leaving the rest at their use_baselines default.
    use_baselines = cfg.get("use_baselines", True)

    label_net = torch.load(
        join(cfg.paths.models, f"model-{cfg.target_att}-{seed:05d}.pt"),
        weights_only=False,
    )

    w, b = get_weights_and_biases(label_net)

    head = torch.nn.Linear(w.shape[0], w.shape[1], dtype=torch.float32)
    head.weight.data = w.float()
    head.bias.data = b.float()
    head = head.to(cfg.device)

    detectors: List[Detector] = [
        MyLogicDetector(constraints=mln.constraints),
        MLNGDetector(mln),
    ]

    # Hyperparameters below (ViM d, DICE p, NCI alpha, KNN k, GEN gamma/M,
    # NECO d) were tuned once via Textures-val grid search
    # (scratch/cub200/hpo.py, using pytorch_ood's own GridSearch) and are
    # hardcoded here rather than re-searched on every run.
    vim = None
    if cfg.get("use_vim", use_baselines):
        # ViM's d is backbone-dependent: d=512 was tuned against resnet50's
        # 2048-dim features (backbone-ablation study, scratch/cub200/
        # hpo_vim_backbone.py) -- reused as-is for resnet18/vit only
        # degenerates (feature dim 512/768 leaves ~0 residual dims ->
        # NaN/near-random AUROC), so those two got their own re-tuned d.
        # grounding-dino-swin (1024-dim features) re-tuned 2026-09-20 via
        # scratch/cub200/hpo.py backbone=grounding-dino-swin, see
        # experiments/2026-09-20-swin-backbone-baseline-hpo.md.
        _vim_d_by_backbone = {"resnet18": 256, "vit": 16, "grounding-dino-swin": 16}
        vim_d = _vim_d_by_backbone.get(cfg.backbone, min(512, w.shape[1] - 1))
        vim = ViMDetector(
            w, b, attribute=cfg.target_att, target_att_index=cfg.target_att_index, d=vim_d
        )
        detectors.append(vim)
        detectors.extend(
            MLNGViMDetector(
                mln, vim, name=f"SGR+ViM ({f})", attribute=cfg.target_att,
                dist=cfg.fit_score_dist, fusion=f,
            )
            for f in ["multiplicative", "additive", "min", "max"]
        )

        if cfg.get("use_weighted_fusion", False):
            # fusion weights tuned on the ID fitting split vs Textures, see MLNGWeightedViMDetector
            tex_neural = prep_data(torch.load(
                join(cfg.paths.predictions, f"data-Textures-{seed:05d}.pt"), weights_only=False))
            from shared import load_scene_graph as _load_graph
            tex_graph = _load_graph("Textures", cfg.paths.predictions_dino, cfg.max_objects)
            detectors.extend(
                MLNGWeightedViMDetector(
                    mln, vim, (tex_neural, tex_graph), name=f"SGR+ViM ({f})",
                    attribute=cfg.target_att, dist=cfg.fit_score_dist, fusion=f,
                )
                for f in ["weighted-interp", "weighted-free"]
            )

    dice = None
    if cfg.get("use_dice", use_baselines):
        dice = DICEDetector(
            w, b, attribute=cfg.target_att, target_att_index=cfg.target_att_index, p=10
        )
        detectors.append(dice)

    maha = None
    if cfg.get("use_mahalanobis", use_baselines):
        maha = MahalanobisDetector(
            attribute=cfg.target_att, target_att_index=cfg.target_att_index
        )
        detectors.append(maha)
        detectors.extend(
            MLNGMahaDetector(
                mln, maha, name=f"SGR+Mahalanobis ({f})", attribute=cfg.target_att,
                dist=cfg.fit_score_dist, fusion=f,
            )
            for f in ["multiplicative", "additive", "min", "max"]
        )

    she = None
    if cfg.get("use_she", use_baselines):
        she = SHEDetector(
            head=head, attribute=cfg.target_att, target_att_index=cfg.target_att_index
        )
        detectors.append(she)

    nci = None
    if cfg.get("use_nci", use_baselines):
        nci = NCIDetector(head, alpha=0.0, attribute=cfg.target_att)
        detectors.append(nci)

    neco = None
    if cfg.get("use_neco", use_baselines):
        # d=1500 tuned for resnet50-pretrained; grounding-dino-swin re-tuned
        # 2026-09-20 (see ViM's backbone-dict comment above for the HPO ref).
        _neco_d_by_backbone = {"grounding-dino-swin": 750}
        neco = NECODetector(attribute=cfg.target_att, d=_neco_d_by_backbone.get(cfg.backbone, 1500))
        detectors.append(neco)

    # react = ReActDetector(head, attribute=cfg.target_att)  # TODO: revisit (see detectors.py fix)

    mcm = None
    if cfg.get("use_mcm", use_baselines):
        mcm = build_mcm_detector(cfg)
        detectors.append(mcm)

    knn = None
    if cfg.get("use_knn", use_baselines):
        knn = KNNDetector(attribute=cfg.target_att, k=50)
        detectors.append(knn)

    fdbd = None
    if cfg.get("use_fdbd", use_baselines):
        fdbd = FDBDDetector(head, attribute=cfg.target_att)
        detectors.append(fdbd)

    gen = None
    if cfg.get("use_gen", use_baselines):
        # gamma=0.5/M=10 tuned for resnet50-pretrained; grounding-dino-swin
        # re-tuned 2026-09-20 (see ViM's backbone-dict comment above).
        _gen_params_by_backbone = {"grounding-dino-swin": (0.01, 200)}
        gen_gamma, gen_m = _gen_params_by_backbone.get(cfg.backbone, (0.5, 10))
        gen = GENDetector(attribute=cfg.target_att, gamma=gen_gamma, M=gen_m)
        detectors.append(gen)

    ebo = None
    if cfg.get("use_ebo", use_baselines):
        ebo = EBODetector(attribute=cfg.target_att)
        detectors.append(ebo)

    caref = None
    if cfg.get("use_caref", use_baselines):
        caref = CARefDetector(attribute=cfg.target_att)
        detectors.append(caref)

    cadref = None
    if cfg.get("use_cadref", use_baselines):
        cadref = CADRefDetector(w, attribute=cfg.target_att, logit_method="energy")
        detectors.append(cadref)

    msp = None
    if cfg.get("use_msp", use_baselines):
        msp = MSPDetector(attribute=cfg.target_att)
        detectors.append(msp)

    # single-fusion-variant baselines: only fuse if the base detector was built above
    for base_det, base_name in [
        (ebo, "EBO"), (dice, "DICE"), (nci, "NCI"), (mcm, "MCM"), (msp, "MSP"),
        (she, "SHE"), (knn, "KNN"), (fdbd, "fDBD"), (gen, "GEN"),
        (caref, "CARef"), (cadref, "CADRef"), (neco, "NECO"),
    ]:
        if base_det is not None:
            detectors.append(
                MLNGFusionDetector(mln, base_det, name=f"SGR+{base_name}", dist=cfg.fit_score_dist)
            )

    detectors.extend([
        # MLNUntrainedDetector(
        #     constraints=mln.constraints, name="MLN-Untrained", attributes=cfg.attributes, domain=mln.domain
        # ),
        # LogicEnsembleDetector(
        #     constraints=mln.constraints,
        #     name="Logic+Ensemble",
        #     ensemble_attributes=ensemble_atts,
        #     mln_attributes=cfg.graph_attributes,
        # ),
        # MLNEnsembleDetector(
        #     mln,
        #     ensemble_attributes=ensemble_atts,
        #     mln_attributes=cfg.graph_attributes,
        # ),
        # MLNViMDetector(
        #     mln,
        #     vim,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
        # MLNEBODetector(
        #     mln,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
        # MLNDICEDetector(
        #     mln,
        #     dice,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
        # MLNMahalanobisDetector(
        #     mln,
        #     maha,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
        # MLNMSPDetector(mln, mln_attributes=cfg.graph_attributes, attribute=cfg.target_att),
        # MLNReActDetector(
        #     mln,
        #     react,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
        # MLNSHEDetector(
        #     mln,
        #     she,
        #     mln_attributes=cfg.graph_attributes,
        #     attribute=cfg.target_att,
        #     dist=cfg.fit_score_dist,
        # ),
    ])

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

    path = join(cfg.paths.predictions, f"data-CUB200-test-{seed:05d}.pt")
    log.info(f"Loading test ID data from {path}")
    id_data = torch.load(path, weights_only=False)
    id_data = prep_data(id_data)

    result_dfs = []

    for dataset_name in cfg.datasets:
        id_graph_tensor, id_graph_present, ood_graph_tensor, ood_graph_present, _, _ = (
            load_scene_graph_data(
                cfg,
                seed,
                ood_dataset=dataset_name,
                corrupt_suffix=cfg.get("corrupt_suffix", None),
            )
        )

        path = join(cfg.paths.predictions, f"data-{dataset_name}-{seed:05d}.pt")
        log.info(f"Evaluating on dataset '{dataset_name}' from '{path}'")
        ood_data = torch.load(path, weights_only=False)
        # ood_data = {key.lower(): value for key, value in ood_data.items()}
        ood_data = prep_data(ood_data)

        log.debug(f"{ood_data['labels'].shape=}")
        log.debug(f"{ood_graph_tensor.shape=}")

        log.debug(f"{id_data['labels'].shape=}")
        log.debug(f"{id_graph_tensor.shape=}")

        for detector in detectors:
            log.info(f"Evaluating {detector} on dataset '{dataset_name}'")

            if isinstance(detector, MLNGCombinedDetector):
                # normal detector + graph
                metrics = detector.evaluate(
                    cfg,
                    id_data,
                    id_graph_tensor,
                    id_graph_present,
                    ood_data,
                    ood_graph_tensor,
                    ood_graph_present,
                    dataset_name=dataset_name,
                    seed=seed,
                )
            elif isinstance(detector, (MLNGDetector, MyLogicDetector)):
                # graph only detector (evaluate takes a device)
                metrics = detector.evaluate(
                    cfg.device,
                    id_graph_tensor,
                    id_graph_present,
                    ood_graph_tensor,
                    ood_graph_present,
                    dataset_name=dataset_name,
                    seed=seed,
                )
            else:
                # normal detector
                metrics = detector.evaluate(
                    cfg, id_data, ood_data, dataset_name=dataset_name, seed=seed
                )

            if hasattr(detector, "to"):
                # unload to cpu
                detector.to("cpu")

            result = pd.DataFrame([{k: v * 100 for k, v in metrics.compute().items()}])
            result["Dataset"] = dataset_name
            result["Method"] = detector.name
            result["Seed"] = seed
            result_dfs.append(result)

    return pd.concat(result_dfs)


if __name__ == "__main__":
    main()
