import gc
import logging
import os
import sys
from collections import defaultdict
from functools import lru_cache
from os.path import join

import numpy as np
import psutil
import torch
from torch import nn

from compiler import ConstraintCompiler
from evo import Individual, log as log, Fitness
from graph_detector import MLNGDetector
from mln import MLN
from shared import PLL_LOSSES, MLNDomain, train_mln_pseudo, file_lock, get_machine_lock_file

from .individual import ConstraintSet

# alpha: 0.0
# compiler: None
# domain: None
# n_seeds: 1
# # cfg: None
# dataset: "Textures"
# validate_on: "COCO-train"
#
# mln:
# train_on: "COCO-train"
# loss: "pseudo"
# epochs: 1
# batch_size: 2048
# lr: 0.1
# progress: False
# init: 0.0


class FitnessAUROC(Fitness):
    def __init__(self, compiler: ConstraintCompiler, domain, alpha, n_seeds, dataset, train_on, validate_on, mln, paths,
                 binary_channels=None):
        self.compiler = compiler
        self.alpha = alpha
        self.n_seeds = n_seeds
        self.dataset = dataset
        self.train_on = train_on
        self.validate_on = validate_on

        # hydra.utils.instantiate turns build_domain()'s MLNDomain into a ListConfig and drops its
        # relation channels, so evo-mining.py passes them separately (None = pseudo-legacy)
        self.domain = MLNDomain(domain)
        if binary_channels is not None:
            self.domain.binary_channels = frozenset(int(c) for c in binary_channels)
        self.mln_cfg = mln
        self.paths_cfg = paths
        self.mln = MLN(constraints=[], domain=self.domain)

    def fitness(self, individual: ConstraintSet) -> dict:

        constraints = self.compile_constraints(individual)

        r = defaultdict(list)
        process = psutil.Process()

        try:
            for seed in range(self.n_seeds):
                mbytes_used = process.memory_info().rss / 1024 / 1024
                log.debug(f"Loading data for seed {seed} - {mbytes_used}M")

                (
                    id_tensor,
                    id_present,
                    ood_tensor,
                    ood_present,
                    train_tensor,
                    train_present,
                ) = self.load_data(ood_dataset=self.dataset, seed=seed)

                mbytes_used = process.memory_info().rss / 1024 / 1024
                log.debug(f"Training on seed {seed} - {mbytes_used}M")
                detector = self.create_detector(
                    # NOTE: remove bounds
                    self.mln_cfg,
                    constraints,
                    train_tensor,  # [:10000],
                    train_present,  # [:10000],
                )

                mbytes_used = process.memory_info().rss / 1024 / 1024
                log.debug(f"Evaluating on {seed} - {mbytes_used}M")
                metrics = detector.evaluate(
                    self.mln_cfg.device, id_tensor, id_present, ood_tensor, ood_present
                )

                for metric, value in metrics.compute().items():
                    r[metric].append(value)

                # guarded: the f-string's .item() syncs the GPU even when debug is off
                if log.isEnabledFor(logging.DEBUG):
                    for c, w in zip(individual.constraints, detector.mln.w.data):
                        log.debug(f"Constraint {w.item():.2f}: '{c}'")

        except ValueError as e:

            gc.collect()

            log.warning(f"Encountered ValueError while training model: {e}")

            return {
                "complexity": None,
                "performance": None,
                "performances": None,
                "fitness": 0,
            }
        except FileNotFoundError as e:
            log.exception(f"Encountered FileNotFoundError while training model: {e}")
            sys.exit(1)

        except Exception as e:
            log.exception(e)
            return {
                "complexity": None,
                "performance": None,
                "performances": None,
                "fitness": -1,
            }

        fitness = self._compute_fitness(individual, r)
        # TODO: change computation of complexity
        complexity = len(individual.constraints)
        # complexity = sum([len(c) for c in individual.constraints])

        # log.info(f"Results: {r['AUROC']}")

        return {
            "complexity": complexity,
            "auroc": np.array(r["AUROC"]).mean(),
            "aupr-id": np.array(r["AUPR-IN"]).mean(),
            "aupr-ood": np.array(r["AUPR-OUT"]).mean(),
            "fpr95": np.array(r["FPR95TPR"]).mean(),
            "fitness": fitness,
        }

    def _compute_fitness(self, individual, metrics):
        performance = sum(metrics["AUROC"]) / len(metrics["AUROC"])
        complexity = sum([len(c) for c in individual.constraints])
        fitness = performance - self.alpha * complexity
        return fitness

    def create_detector(
        self, mln_cfg, constraints, data_train, data_present
    ) -> MLNGDetector:
        self.mln.constraints = constraints
        self.mln.w = nn.Parameter(
            torch.randn(size=(len(self.mln.constraints),), dtype=torch.double)
        )
        torch.nn.init.constant_(self.mln.w.data, mln_cfg.init)

        if mln_cfg.loss in PLL_LOSSES:  # , use_prog=self.cfg.mln.progress
            # def train_mln_pseudo(device, lr, epochs, model, data, present, pll_batch_size=None):
            train_mln_pseudo(
                self.mln_cfg.device,
                self.mln_cfg.lr,
                self.mln_cfg.epochs,
                self.mln,
                data_train,
                data_present,
                pll_batch_size=self.mln_cfg.pll_batch_size,
                line_search_fn=self.mln_cfg.get("line_search", None),
                cache_counts=self.mln_cfg.get("cache_counts", True),
            )
        else:
            raise ValueError

        from graph_detector import MLNGDetector

        detector = MLNGDetector(mln=self.mln)

        return detector

    def compile_constraints(self, individual):
        # Prepare the global namespace with torch and index constants
        global_namespace = {
            "torch": torch,
        }
        # Create a dedicated namespace dictionary
        namespace = {}
        for constraint in individual.constraints:
            constraint = str(constraint)
            # input_constraint = "male -> not makeup"
            constraint_name = "_" + constraint.replace(" ", "_").replace(
                "->", "implies"
            ).replace("(", "").replace(")", "").replace("!=", "_neq_").replace(
                "=", "_eq_"
            ).replace(
                ",", ""
            )

            # log.debug(
            #    f"compiling constraint '{constraint}' to name '{constraint_name}'"
            # )
            generated_code = self.compiler.compile(constraint, name=constraint_name)

            # log.debug(generated_code)
            # Execute the generated code within this namespace
            exec(generated_code, global_namespace, namespace)
        rules = list(namespace.values())
        return rules

    # def process_predictions(self, j, threshold=0.2) -> pd.DataFrame:
    #     data = []
    #
    #     for prediction in j:
    #         entry = {}
    #
    #         # use counts
    #         counter = Counter(
    #             [
    #                 f["label"]
    #                 for f in prediction["predictions"]
    #                 if f["score"] > threshold
    #             ]
    #         )
    #
    #         for label in self.cfg.text_labels:
    #             entry[f"two_plus_{label}"] = counter[label.replace("-", " - ")] > 1
    #
    #         for label in self.cfg.text_labels:
    #             entry[label] = counter[label.replace("-", " - ")] > 0
    #
    #         # use sizes of bounding boxes
    #         for label in self.cfg.text_labels:
    #             ps = [
    #                 p
    #                 for p in prediction["predictions"]
    #                 if p["label"] == label and p["score"] > threshold
    #             ]
    #
    #             # max should be 50176
    #             props = [compute_bbox_properties(obj["box"]) for obj in ps]
    #             entry[f"all_size_{label}_large"] = all(
    #                 [(p["area"] > 25000) for p in props]
    #             )
    #
    #         for label in self.cfg.text_labels:
    #             ps = [
    #                 p
    #                 for p in prediction["predictions"]
    #                 if p["label"] == label and p["score"] > threshold
    #             ]
    #
    #             props = [compute_bbox_properties(obj["box"]) for obj in ps]
    #             entry[f"all_size_{label}_small"] = all(
    #                 [(p["area"] < 2500) for p in props]
    #             )
    #
    #         data.append(entry)
    #
    #     df = pd.DataFrame(data)
    #     return df

    @lru_cache(maxsize=10)
    # prevent multiple processes from loading at the same time
    @file_lock(get_machine_lock_file())
    def load_data(self, ood_dataset, **kwargs):
        """ """
        max_objects = self.mln_cfg.max_objects
        load_dir = self.paths_cfg.predictions_dino
        tensor_path = join(load_dir, f"{self.train_on}-o{max_objects}.graph.pt")

        if not os.path.exists(tensor_path):
            raise FileNotFoundError(tensor_path)

        log.info(f"Loading training tensors ...")
        data = torch.load(tensor_path, weights_only=False)
        train_tensor = data["graph"]
        train_present = data["present"]

        log.info(train_tensor.shape)
        log.info(train_present[0])
        log.info(f"Present: {train_present.sum()}")

        tensor_path = join(
            load_dir,
            f"{self.validate_on}-o{max_objects}.graph.pt",
        )

        if not os.path.exists(tensor_path):
            raise FileNotFoundError(tensor_path)

        log.info(f"Loading validation tensors ...")
        data = torch.load(tensor_path, weights_only=False)
        id_tensor = data["graph"]
        id_present = data["present"]

        tensor_path = join(load_dir, f"{ood_dataset}-o{max_objects}.graph.pt")
        if not os.path.exists(tensor_path):
            raise FileNotFoundError(tensor_path)

        log.info(f"Loading OOD tensors ...")
        data = torch.load(tensor_path, weights_only=False)

        ood_tensor = data["graph"]
        ood_present = data["present"]

        # Cached on the device once: every fitness() call reuses these tensors, and
        # the .to(device) in train_mln_pseudo / MLNGDetector.evaluate is then a no-op
        # instead of a pageable host-to-device copy of all graphs per evaluation.
        device = self.mln_cfg.device
        return tuple(
            t.to(device)
            for t in (
                id_tensor,
                id_present,
                ood_tensor,
                ood_present,
                train_tensor,
                train_present,
            )
        )
