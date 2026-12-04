from dataclasses import dataclass
from itertools import product
from os.path import join
from typing import List, Dict, Any, Callable, Tuple
import re
import ast
import random
import copy
from collections import defaultdict

import hydra
import pandas as pd
import torch
from pytorch_ood.dataset.img import (
    TinyImageNetCrop,
    Textures,
    LSUNResize,
    LSUNCrop,
    TinyImageNetResize,
    iNaturalist,
    Places365,
    UniformNoise,
    GaussianNoise,
    NINCO,
    FoolingImages,
    ImageNetO,
)
from pytorch_ood.utils import fix_random_seed, ToUnknown
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from collections import deque
import time
import logging
from torch.optim import LBFGS
import functools

log = logging.getLogger(__name__)


logging.getLogger("httpcore.http11").setLevel(logging.WARNING)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
logging.getLogger("httpcore.connection").setLevel(logging.WARNING)
logging.getLogger("openai._base_client").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)


def get_output_dir():
    return hydra.core.hydra_config.HydraConfig.get().runtime.output_dir


def scores_filename(dataset_name: str, detector_name: str, seed=None) -> str:
    """Filename for a detector's raw per-instance ID/OOD scores, saved by
    each Detector.evaluate() override. Includes the seed (when given) so
    multi-seed runs don't overwrite each other's raw scores on disk -- prior
    to 2026-09-20 this omitted the seed entirely, so only the last-completed
    seed's raw scores ever survived a multi-seed run.
    """
    suffix = f"-{seed:05d}" if seed is not None else ""
    return f"scores-{dataset_name.lower()}-{detector_name.lower()}{suffix}.pt"


def get_machine_lock_file():
    return f"/tmp/lock-{os.environ.get('SLURM_JOB_ID', 'default')}.lock"


@dataclass
class SceneGraph:
    graph: torch.Tensor
    present: torch.Tensor

    def __len__(self) -> int:
        return len(self.graph)

    @classmethod
    def load(cls, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        t = torch.load(path)
        return cls(t["graph"], t["present"])

    def to_dict(self):
        return {"graph": self.graph, "present": self.present}

    @classmethod
    def from_dict(cls, d):
        return cls(d["graph"], d["present"])

    def save(self, path: str):
        torch.save(self.to_dict(), path)



def compile_constraints(compiler, constraints):
    global_namespace = {"torch": torch}
    namespace = {}
    for constraint in constraints:
        constraint_str = str(constraint)
        constraint_name = (
            "_" + constraint_str
            .replace(" ", "_")
            .replace("->", "implies")
            .replace("(", "")
            .replace(")", "")
            .replace("!=", "_neq_")
            .replace("=", "_eq_")
            .replace(",", "")
        )
        generated_code = compiler.compile(constraint_str, name=constraint_name)
        exec(generated_code, global_namespace, namespace)
    return list(namespace.values())


# mln.loss values that train by pseudo-likelihood (train_mln_pseudo); they differ only in
# the domain build_domain() returns, i.e. in which cells are flipped
PLL_LOSSES = ("pseudo", "pseudo-legacy")


class MLNDomain(list):
    """Per-channel value ranges of the scene-graph tensor, plus the indices of the relation
    channels (`binary_channels`; None = unknown, train_mln_pseudo then guesses)."""

    binary_channels = None


def build_domain(category_value_map, attributes, relations, loss="pseudo") -> MLNDomain:
    """The MLN domain for pseudo-likelihood training, by `mln.loss`.

    pseudo         (fixed 2026-11-01) one range per channel in channel order (attributes,
                   then relations); relation channels are flipped over object pairs.
    pseudo-legacy  sgr-ood: ranges in category_value_map key order, channel type guessed
                   from the range size (<= 2 values = binary). rel_position (4 values) is
                   then never flipped on object pairs, and on CUB-200 (key order differs
                   from channel order) color, pattern, rel_position and containment get
                   each other's ranges.
    """
    if loss == "pseudo-legacy":
        return MLNDomain(range(len(v)) for c, v in category_value_map.items()
                         if c in attributes or c in relations)
    if loss != "pseudo":
        raise ValueError(f"Unknown MLN loss {loss!r}; pseudo-likelihood losses: {PLL_LOSSES}")
    channels = list(attributes) + list(relations)
    domain = MLNDomain(range(len(category_value_map[c])) for c in channels)
    domain.binary_channels = frozenset(range(len(attributes), len(channels)))
    return domain


def evaluate_constraint_set(device, mln_cfg, constraints, domain, train_graph, id_graph, ood_graphs, log=None):
    from mln import MLN
    from graph_detector import MLNGDetector
    import torch.nn as nn

    if log is None:
        log = logging.getLogger(__name__)

    mln = MLN(constraints=constraints, domain=domain)
    mln.w = nn.Parameter(torch.zeros(len(constraints), dtype=torch.double))
    if getattr(mln_cfg, 'init', 0.0) != 0.0:
        torch.nn.init.constant_(mln.w.data, mln_cfg.init)

    if getattr(mln_cfg, 'loss', 'pseudo') in PLL_LOSSES:
        train_mln_pseudo(
            device,
            mln_cfg.lr,
            mln_cfg.epochs,
            mln,
            train_graph.graph,
            train_graph.present,
            pll_batch_size=getattr(mln_cfg, 'pll_batch_size', None),
            line_search_fn=getattr(mln_cfg, 'line_search', None),
        )
    else:
        raise ValueError(f"Unknown MLN loss: {mln_cfg.loss}")

    detector = MLNGDetector(mln=mln)

    results = {}
    for ds_name, ood_graph in ood_graphs.items():
        metrics = detector.evaluate(
            device,
            id_graph.graph,
            id_graph.present,
            ood_graph.graph,
            ood_graph.present,
        )
        results[ds_name] = {k: v * 100 for k, v in metrics.compute().items()}

    return results


@functools.lru_cache(maxsize=50)
def load_scene_graph(
    name: str, base_path: str, max_objects: int, corrupt_suffix: str = None
) -> SceneGraph:
    """
    :param name: name of the dataset
    :param corrupt_suffix: if set (e.g. "drop-0.25"), loads the perception-corruption
        variant `{name}-o{max_objects}-corrupt-{corrupt_suffix}.graph.pt` produced by
        `preprocess-corrupt.py` instead of the clean tensor. Used by the perception-
        robustness study; leave unset for normal (clean) evaluation.
    """
    if corrupt_suffix:
        path = join(base_path, f"{name}-o{max_objects}-corrupt-{corrupt_suffix}.graph.pt")
    else:
        path = join(base_path, f"{name}-o{max_objects}.graph.pt")
    return SceneGraph.load(path)


def load_scene_graphs(cfg, ood_dataset, split_seed=None, corrupt_suffix=None):
    """
    :param corrupt_suffix: perception-robustness study -- if set, loads the
        corrupted variant for the ID (validate_on) and OOD graphs only.
        mln.train_on is always loaded clean.
    """
    base = cfg.paths.predictions_dino
    m = cfg.max_objects
    train = load_scene_graph(cfg.mln.train_on, base, m)
    test = load_scene_graph(cfg.validate_on, base, m, corrupt_suffix)
    ood = load_scene_graph(ood_dataset, base, m, corrupt_suffix)
    return test, ood, train


class Timer:
    """Context manager for timing code execution.

    Args:
        task_name: Name of the task being timed
    """

    def __init__(self, task_name: str):
        self.task_name = task_name

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        elapsed_time = time.perf_counter() - self.start_time
        logging.info(f"{self.task_name} took {elapsed_time:.4f} seconds")


@torch.no_grad()
def extract_logits(model, loader, device):
    """Extract logits from a model for given data loader.

    Args:
        model: Neural network model to extract logits from
        loader: DataLoader containing input data
        device: Device to run inference on (CPU/GPU)

    Returns:
        tuple: (logits tensor, labels tensor)
    """
    model.eval()
    model.to(device)
    ys = []
    y_hats = []

    for x, y in tqdm(loader, desc="Extracting Logits"):
        y_hats.append(model(x.to(device)))
        ys.append(y.to(device))

    y_hats = torch.cat(y_hats, dim=0).cpu()
    ys = torch.cat(ys, dim=0).cpu()
    return y_hats, ys


@torch.no_grad()
def extract_features(model, loader, device):
    """Extract features from intermediate layers of a model.

    Args:
        model: Neural network model to extract features from
        loader: DataLoader containing input data
        device: Device to run inference on (CPU/GPU)

    Returns:
        tuple: (features tensor, labels tensor)
    """
    model.eval()
    ys = []
    y_hats = []

    for x, y in tqdm(loader, desc="Extracting Features"):
        x = x.to(device)

        if hasattr(model, "features"):
            y_hats.append(model.features(x).cpu())
        else:
            x = model.conv1(x)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)

            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)

            x = model.avgpool(x)
            x = torch.flatten(x, 1)

            y_hats.append(x.cpu())

        ys.append(y.to(device))

    y_hats = torch.cat(y_hats, dim=0).cpu()
    ys = torch.cat(ys, dim=0).cpu()
    return y_hats, ys


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def clip_transform(image_size=224):
    """Standard CLIP preprocessing (resize + center crop + CLIP normalization),
    built as a torchvision Compose so it slots into the same Dataset(transform=...)
    pattern used for the ResNet/ViT backbones elsewhere in this file."""
    from torchvision.transforms import (
        Resize,
        CenterCrop,
        ToTensor,
        Normalize,
        Compose,
        InterpolationMode,
    )
    from pytorch_ood.utils import ToRGB

    return Compose(
        [
            ToRGB(),
            Resize(image_size, interpolation=InterpolationMode.BICUBIC, antialias=True),
            CenterCrop(image_size),
            ToTensor(),
            Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )


@torch.no_grad()
def clip_text_embeddings(clip_model, tokenizer, class_names, device, template="a photo of a {}."):
    """Compute L2-normalized CLIP text embeddings for a list of class names,
    in the order given (row i corresponds to class_names[i])."""
    prompts = [template.format(c.replace("_", " ")) for c in class_names]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    text_features = clip_model.get_text_features(**inputs)
    return torch.nn.functional.normalize(text_features, dim=-1).cpu()


@torch.no_grad()
def extract_clip_features(clip_model, loader, device):
    clip_model.eval()
    clip_model.to(device)
    feats = []
    for x, _ in tqdm(loader, desc="Extracting CLIP features"):
        feats.append(clip_model.get_image_features(pixel_values=x.to(device)).cpu())
    return torch.cat(feats, dim=0)


def extract_and_update_clip_data(clip_model, output_path, data_raw, device, batch_size=128):
    """Adds a 'clip-features' key to an existing (or new) prediction .pt file,
    mirroring extract_and_update_data's additive merge pattern so CLIP features
    can live alongside the ResNet/ViT features already extracted for the same
    (deterministically-ordered) dataset instance."""
    if not os.path.exists(output_path):
        log.info(f"Writing to {output_path}")
        data = {}
    else:
        log.info(f"Loading {output_path}")
        data = torch.load(output_path)

    data = {k.lower(): v for k, v in data.items()}

    if "clip-features" not in data:
        loader = DataLoader(
            data_raw,
            batch_size=batch_size,
            shuffle=False,
            num_workers=10,
            worker_init_fn=seed_worker,
        )
        log.info(f"Extracting CLIP features for {output_path}")
        data["clip-features"] = extract_clip_features(clip_model, loader, device).half()
        torch.save(data, output_path)
    else:
        log.info(f"CLIP features already present in {output_path}, skipping")


def extract_all_clip(cfg, clip_model, seed, test_data, train_data, dataset_name, device):
    """CLIP-feature counterpart to extract_all: extracts ID train/test + all
    standard OOD datasets and merges 'clip-features' into the same prediction
    files extract_all produces. test_data/train_data must already use
    clip_transform() rather than the ResNet/ViT ImageNet transform."""
    output_path = join(cfg.paths.predictions, f"data-{dataset_name}-train-{seed:05d}.pt")
    extract_and_update_clip_data(clip_model, output_path, train_data, device)

    output_path = join(cfg.paths.predictions, f"data-{dataset_name}-test-{seed:05d}.pt")
    extract_and_update_clip_data(clip_model, output_path, test_data, device)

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
    trans = clip_transform()
    for name, dataset_c in datasets.items():
        log.info(f"Extracting CLIP features for {name}")
        output_path = join(cfg.paths.predictions, f"data-{name}-{seed:05d}.pt")

        if name in ("GaussianNoise", "UniformNoise"):
            data_out = dataset_c(length=1000, transform=trans, target_transform=ToUnknown())
        else:
            data_out = dataset_c(
                root=cfg.paths.datasets,
                transform=trans,
                target_transform=ToUnknown(),
                download=True,
            )

        extract_and_update_clip_data(clip_model, output_path, data_out, device)


def seed_worker(worker_id):
    fix_random_seed(worker_id)


def extract_and_update_data(cfg, models, output_path, data, store_features=True):
    """
    :param store_features: if False, skip extracting/storing the (large)
        `{att}-features` tensor entirely -- only `{att}-logits`/`{att}-labels`
        are written. Safe whenever nothing downstream reads that attribute's
        features (e.g. RIVAL10/Celeb-A concept-detector attributes, which are
        only ever consumed via their logits in this project's mining/eval
        scripts -- unlike the main label/target-attribute classifier, whose
        features feed ViM/Mahalanobis/etc and must keep store_features=True).
    """
    train_loader = DataLoader(
        data,
        batch_size=32,
        shuffle=False,
        num_workers=10,
        worker_init_fn=seed_worker,
    )
    modified = False

    if not os.path.exists(output_path):
        log.info(f"Writing to {output_path}")
        data = {}
    else:
        log.info(f"Loading {output_path}")
        data = torch.load(output_path)

    data = {k.lower(): v for k, v in data.items()}

    log.info(list(data.keys()))

    for att, model in models.items():
        key = att.lower()
        if f"{key}-logits" not in data:
            modified = True
            log.info(f"Extracting logits for {att}")
            logits, ys = extract_logits(model, train_loader, cfg.device)
            update = {f"{key}-logits": logits.half(), f"{key}-labels": ys}
            if store_features:
                features, ys = extract_features(model, train_loader, cfg.device)
                update[f"{key}-features"] = features.half()
            data.update(update)
            model.cpu()

    if modified:
        torch.save(data, output_path)


def pseudo_log_likelihood(model, U, present, domain_ts, idx_pairs):
    """
    Vectorized PLL: one energy() call per channel, batched over all (i,j).
    """
    return pll_from_counts(model.w, pll_counts(model, U, present, domain_ts, idx_pairs))


@torch.no_grad()
def pll_counts(model, U, present, domain_ts, idx_pairs):
    """The weight-independent part of the PLL: per channel, the count of every
    constraint in every single-atom flip of every sample, plus which value was
    observed and which flips are of present objects.

    Returns one (counts (m, B, N, K) int16 or double, k_obs (B, N), mask (B, N)) per
    non-empty channel.
    """
    B, C, O, _ = U.shape

    # Prepare for all channels:
    U_base = U.unsqueeze(1).unsqueeze(2)  # → (B, 1, 1, C, O, O)
    present_12 = present.unsqueeze(1).unsqueeze(2)  # → (B, 1, 1, O)

    out = []
    for c in range(C):
        domain_c = domain_ts[c]  # (K,)
        K = domain_c.size(0)
        pairs = idx_pairs[c]  # list of (i,j)
        N = len(pairs)
        if N == 0:
            continue

        # Build big U:
        # shape (B, N, K, C, O, O)
        U_big = U_base.expand(B, N, K, C, O, O).clone()

        # Build big present:
        # shape (B*N*K,)
        present_big = present_12.expand(B, N, K, O).reshape(  # → (B, N, K, O)
            B * N * K, O
        )

        # Overwrite every (i,j) pair in one go:
        # We'll do it in a tiny Python loop, but it's just memory writes,
        # not costly kernels.
        rows = domain_c.unsqueeze(0).unsqueeze(0)  # → (1, 1, K)
        for n, (i, j) in enumerate(pairs):
            # shape (B, K)
            U_big[:, n, :, c, i, j] = rows

        # Constraint counts of every flipped world, as MLN.score evaluates them
        x = U_big.view(B * N * K, C, O, O)
        # constraint axis first, so every counts[i] is contiguous
        counts = torch.empty((len(model.constraints), B, N, K), dtype=torch.double, device=U.device)
        for i, f in enumerate(model.constraints):
            counts[i] = f(x, present_big).double().view(B, N, K)
        del U_big, x
        # Grounding counts are integers (at most O^2), so int16 holds them exactly at a quarter
        # of the memory; pll_from_counts converts back. Fractional counts (normalized / DA-MLN
        # variants) stay double.
        if counts.numel() and counts.abs().max() < 2**15 and torch.equal(counts, counts.round()):
            counts = counts.to(torch.int16)

        # which value was observed, per grounding:
        obs_vals = U[:, c, [i for i, _ in pairs], [j for _, j in pairs]]
        # obs_vals: (B, N)
        eq = obs_vals.unsqueeze(-1) == domain_c.view(1, 1, K)
        k_obs = eq.float().argmax(dim=2)  # (B, N)

        mask = (
            present[:, [i for i, _ in pairs]] & present[:, [j for _, j in pairs]]
        ).double()  # (B, N)

        out.append((counts, k_obs, mask))
    return out


def pll_atoms(domain_sizes, O, binary_channels=None):
    """The ground atoms of the pseudo-likelihood: per channel, the (i, j) cells that are
    flipped. With `binary_channels` (from build_domain) a relation channel's atoms are the
    object pairs (off-diagonal: the diagonal of a relation channel is a structural 0) and
    every other channel's atoms are the diagonal cells. Without it (loss=pseudo-legacy, sgr-ood's
    rule) a channel counts as binary iff its domain has <= 2 values, so rel_position
    (4 values) is only flipped on the diagonal."""
    idx_pairs = []
    for c, K in enumerate(domain_sizes):
        if binary_channels is not None:
            if c in binary_channels:
                pairs = [(i, j) for i in range(O) for j in range(O) if i != j]
            else:
                pairs = [(i, i) for i in range(O)]
        elif K > 2:
            # unary: only diagonals
            pairs = [(i, i) for i in range(O)]
        else:
            # binary: full O×O grid
            pairs = [(i, j) for i in range(O) for j in range(O)]
        idx_pairs.append(pairs)
    return idx_pairs


def pll_from_counts(w, channel_counts):
    """PLL for weights w from the cached pll_counts(): one cheap pass per L-BFGS
    function evaluation instead of re-evaluating every constraint."""
    if not channel_counts:
        raise ValueError("no non-empty channel")
    first = channel_counts[0][0]
    pll = torch.zeros(first.shape[1], dtype=torch.double, device=first.device)
    for counts, k_obs, mask in channel_counts:
        m, B, N, K = counts.shape
        # Log-potentials E = sum_i w_i * n_i, in the same order and precision as
        # MLN.score. Log space, not exp(E): no exp() can overflow.
        E = torch.zeros((B, N, K), dtype=torch.double, device=counts.device)
        for i in range(m):
            E = E + counts[i].double() * w[i]

        e_obs = E.gather(2, k_obs.unsqueeze(-1)).squeeze(-1)  # (B, N)
        # log P(observed value | rest) = E_obs - logsumexp_k E_k
        log_cond = e_obs - torch.logsumexp(E, dim=2)  # (B, N)

        pll = pll + (log_cond * mask).sum(dim=1)
    return pll


def train_mln_pseudo(
    device, lr, epochs, model, data, present, pll_batch_size=None, line_search_fn=None,
    cache_counts=True,
):
    """
    Uses L-BFGS but avoids per-loop tensor creation/movement.

    cache_counts=False recomputes the counts of each chunk in every L-BFGS evaluation instead
    of holding all of them: same result, less memory. The cache holds (m, B, N, K) doubles per
    channel, which for COCO (~80 labels, O_max=8) is tens of GB for the training set.
    """
    # Move once
    data = data.to(device)
    present = present.to(device)
    model.to(device)
    model.train()

    # An ablation sub-KB can end up empty (e.g. relations-only on a purely-unary
    # KB). With no learnable weights there is nothing to optimise; the MLN then
    # scores every sample as 0 (constant), yielding AUROC 0.5. Skip LBFGS to avoid
    # building an optimizer over an empty parameter set.
    if model.w.numel() == 0:
        log.warning("MLN has no constraints; skipping training (constant scores).")
        return

    B, C, O, _ = data.shape

    # Precompute domain tensors on device
    domain_ts = [
        torch.tensor(model.domain[c], dtype=data.dtype, device=device) for c in range(C)
    ]

    binary_channels = getattr(model, "binary_channels", None)
    if binary_channels is None:
        binary_channels = getattr(model.domain, "binary_channels", None)
    idx_pairs = pll_atoms([d.numel() for d in domain_ts], O, binary_channels)

    # epochs = L-BFGS iterations on the full batch. line_search_fn=None keeps
    # torch's fixed step (t = lr * min(1, 1/|g|_1) on the first iteration, lr after).
    optimizer = LBFGS(
        model.parameters(), lr=lr, max_iter=epochs, line_search_fn=line_search_fn
    )

    # The counts do not depend on the weights: evaluate the constraints once, then
    # every L-BFGS function evaluation only re-weights them (pll_from_counts).
    starts = [0] if not pll_batch_size else list(range(0, B, pll_batch_size))
    step = B if not pll_batch_size else pll_batch_size

    def counts(s):
        return pll_counts(model, data[s : s + step], present[s : s + step], domain_ts, idx_pairs)

    chunks = [counts(s) for s in starts] if cache_counts else None

    def chunk_iter():
        return iter(chunks) if cache_counts else (counts(s) for s in starts)

    def closure():
        optimizer.zero_grad()
        if not pll_batch_size:
            pll = pll_from_counts(model.w, next(chunk_iter()))
            loss = -pll.mean()
            loss.backward()
            return loss

        total_loss = torch.zeros((), dtype=torch.double, device=device)
        for chunk in chunk_iter():
            pll = pll_from_counts(model.w, chunk)
            batch_loss = -pll.sum() / B
            batch_loss.backward()
            total_loss += batch_loss.detach()

        return total_loss

    loss0 = optimizer.step(closure)
    if epochs > 1 and log.isEnabledFor(logging.DEBUG):
        # debug only: the search calls this for every fitness evaluation
        state = optimizer.state[optimizer._params[0]]
        log.debug(
            f"L-BFGS: {state.get('n_iter')} iterations, {state.get('func_evals')} evaluations, "
            f"loss {float(loss0):.6f} -> {float(state.get('prev_loss', float('nan'))):.6f}"
        )
    return model


class AccuracyMeter:
    def __init__(self, window_size=50):
        """
        Initializes the accuracy meter with a specified window size.

        Parameters:
        - window_size (int): The number of batches to keep in the moving window.
        """
        self.window_size = window_size
        self.correct_window = deque(maxlen=window_size)
        self.total_window = deque(maxlen=window_size)

    def update(self, preds, labels):
        """
        Updates the moving window with the latest batch's predictions and labels.

        Parameters:
        - preds (torch.Tensor): Predicted labels.
        - labels (torch.Tensor): True labels.
        """
        # Calculate the number of correct predictions
        correct_count = (preds == labels).sum().item()
        total_count = labels.size(0)

        # Update the deque with the new values
        self.correct_window.append(correct_count)
        self.total_window.append(total_count)

    def compute(self):
        """
        Computes the accuracy over the current window.

        Returns:
        - (float): Accuracy over the current window.
        """
        # Sum the values in the window to get total correct and total instances
        window_correct = sum(self.correct_window)
        window_total = sum(self.total_window)

        # Calculate accuracy, handling the case where window_total is zero
        return window_correct / window_total if window_total > 0 else 0.0

    def reset(self):
        """
        Resets the accuracy meter.
        """
        self.correct_window.clear()
        self.total_window.clear()


import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch import nn, Tensor


class ViTFeatureExtractor(torch.nn.Module):
    def __init__(self, num_classes, pretrained: bool = True):
        super(ViTFeatureExtractor, self).__init__()
        if pretrained:
            log.info("Loading pretrained ViT model")
            self.trafo = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            log.info("Creating ViT model")
            self.trafo = vit_b_16()
        self.trafo.heads[-1] = nn.Linear(768, num_classes)

    def features(self, x):
        x = self.trafo._process_input(x)
        n = x.shape[0]

        # Expand the class token to the full batch
        batch_class_token = self.trafo.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = self.trafo.encoder(x)

        # Classifier "token" as used by standard language architectures
        x = x[:, 0]
        return x

    def forward(self, x: torch.Tensor):
        # Reshape and permute the input tensor
        x = self.trafo._process_input(x)
        n = x.shape[0]

        # Expand the class token to the full batch
        batch_class_token = self.trafo.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        x = self.trafo.encoder(x)

        # Classifier "token" as used by standard language architectures
        x = x[:, 0]

        x = self.trafo.heads(x)

        return x


class GroundingDinoSwinFeatureExtractor(torch.nn.Module):
    """
    Frozen Swin-B image backbone extracted from Grounding DINO (the same
    backbone weights used for scene graph extraction in extract.py), with a
    linear probe head. Lets baseline neural detectors (Mahalanobis, ViM, ...)
    share identical visual features with the scene-graph extractor, so any
    SGR-vs-baseline gap can't be attributed to different visual backbones.

    Only the raw conv/vision backbone is kept (`model.model.backbone`), which
    takes just pixel_values/pixel_mask and produces multi-scale feature maps
    before any text fusion happens -- so it never sees the Grounding DINO
    text prompts. The backbone is always kept in eval mode and its forward
    pass is run under no_grad, so only the linear head is trained.
    """

    def __init__(
        self,
        num_classes,
        pretrained: bool = True,
        model_name: str = "IDEA-Research/grounding-dino-base",
    ):
        super(GroundingDinoSwinFeatureExtractor, self).__init__()
        from transformers import AutoModelForZeroShotObjectDetection, AutoConfig

        log.info(f"Loading Grounding DINO Swin backbone: {model_name} (pretrained={pretrained})")
        if pretrained:
            full_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        else:
            full_model = AutoModelForZeroShotObjectDetection(AutoConfig.from_pretrained(model_name))
        self.backbone = full_model.model.backbone
        del full_model

        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        out_channels = self.backbone.conv_encoder.intermediate_channel_sizes[-1]
        self.classifier = nn.Sequential(nn.Linear(out_channels, num_classes))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, x):
        with torch.no_grad():
            pixel_mask = torch.ones(
                (x.shape[0], x.shape[-2], x.shape[-1]), dtype=torch.bool, device=x.device
            )
            feature_maps, _ = self.backbone(x, pixel_mask)
            last_feature_map, _ = feature_maps[-1]
            return last_feature_map.mean(dim=(-2, -1))

    def forward(self, x: torch.Tensor):
        return self.classifier(self.features(x))


def file_lock(lock_filename, sleep_interval=0.1):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Try to acquire the lock by creating the lock file atomically.
            while True:
                try:
                    fd = os.open(lock_filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    log.info(f"Lock file {lock_filename} acquired.")
                    break  # Lock acquired.
                except FileExistsError:
                    time.sleep(sleep_interval)  # Wait and retry if lock exists.
            try:
                return func(*args, **kwargs)
            finally:
                os.close(fd)
                os.remove(lock_filename)

        return wrapper

    return decorator


def extract_all(
    cfg, models, seed, test_data, train_data, trans, val_data, dataset_name, store_features=True
):
    """Extract features and logits from models for all datasets.

    Args:
        cfg: Configuration object containing parameters
        models: Dictionary of models to extract from
        seed: Random seed for reproducibility
        test_data: Test dataset
        train_data: Training dataset
        trans: Data transformations to apply
        val_data: Validation dataset
        store_features: see extract_and_update_data -- set False to skip
            storing (large) per-attribute feature tensors when nothing
            downstream needs them (e.g. concept-detector attributes only
            ever consumed via their logits).
    """
    output_path = join(
        cfg.paths.predictions, f"data-{dataset_name}-train-{seed:05d}.pt"
    )
    extract_and_update_data(cfg, models, output_path, train_data, store_features=store_features)

    if val_data is not None:
        output_path = join(
            cfg.paths.predictions, f"data-{dataset_name}-val-{seed:05d}.pt"
        )
        extract_and_update_data(cfg, models, output_path, val_data, store_features=store_features)

    output_path = join(cfg.paths.predictions, f"data-{dataset_name}-test-{seed:05d}.pt")
    extract_and_update_data(cfg, models, output_path, test_data, store_features=store_features)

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
                transform=trans,
                target_transform=ToUnknown(),
            )
        else:
            data_out = dataset_c(
                root=cfg.paths.datasets,
                transform=trans,
                target_transform=ToUnknown(),
                download=True,
            )

        extract_and_update_data(cfg, models, output_path, data_out, store_features=store_features)


def corrupt_json_detections(
    json_data: List[Dict],
    mode: str,
    severity: float,
    vocab: List[str],
    seed: int,
    default_img_size=(224, 224),
) -> List[Dict]:
    """
    Apply a synthetic perception-corruption to raw Grounding-DINO detection JSON
    (perception-robustness rebuttal study). Operates on the same frame/predictions
    schema consumed by every dataset's `create_feature_dataframe_*`, i.e. before
    any predicate (unary or binary) is derived from box geometry -- so downstream
    attributes (size/aspect/location) and relations (rel_position/containment),
    which are all recomputed from box coordinates, are automatically consistent
    with the corrupted detections.

    Modes:
      - "drop":       remove each detection independently w.p. `severity`.
      - "relabel":    replace each detection's label w.p. `severity`, sampled
                       uniformly from `vocab` excluding the original label.
      - "boxjitter":  perturb every detection's box regardless of `severity`
                       being a probability -- here `severity` is the Gaussian
                       std-dev, applied relative to box width/height so it is
                       comparable across object scales:
                         x' = x + eps_x * w,  y' = y + eps_y * h
                         w' = w * (1 + eps_w), h' = h * (1 + eps_h)
                       with eps_* ~ N(0, severity^2). Result is clipped to the
                       image bounds and to a minimum positive area.

    `severity == 0` is a no-op for all three modes (returned as an equivalent,
    but still deep-copied, structure) -- useful as a sanity check that the
    corrupted pipeline reproduces the existing clean-data numbers.
    """
    assert mode in ("drop", "relabel", "boxjitter"), f"Unknown corruption mode {mode}"
    rng = random.Random(seed)

    out = copy.deepcopy(json_data)

    for frame in out:
        img_size = frame.get("img_size", default_img_size)
        W, H = img_size
        preds = frame.get("predictions", [])

        if mode == "drop":
            frame["predictions"] = [p for p in preds if rng.random() >= severity]

        elif mode == "relabel":
            for p in preds:
                if rng.random() < severity:
                    choices = [l for l in vocab if l != p["label"]]
                    if choices:
                        p["label"] = rng.choice(choices)

        elif mode == "boxjitter":
            for p in preds:
                xmin, ymin, xmax, ymax = p["box"]
                w, h = xmax - xmin, ymax - ymin

                eps_x, eps_y, eps_w, eps_h = (
                    rng.gauss(0, severity) for _ in range(4)
                )

                new_xmin = xmin + eps_x * w
                new_ymin = ymin + eps_y * h
                new_w = max(w * (1 + eps_w), 1e-3)
                new_h = max(h * (1 + eps_h), 1e-3)

                new_xmax = new_xmin + new_w
                new_ymax = new_ymin + new_h

                # clip to image bounds, keep a minimum positive area
                new_xmin = min(max(new_xmin, 0.0), W - 1e-3)
                new_ymin = min(max(new_ymin, 0.0), H - 1e-3)
                new_xmax = min(max(new_xmax, new_xmin + 1e-3), W)
                new_ymax = min(max(new_ymax, new_ymin + 1e-3), H)

                p["box"] = [new_xmin, new_ymin, new_xmax, new_ymax]

    return out


def compute_bbox_properties(b):
    xmin, ymin, xmax, ymax = b
    w, h = xmax - xmin, ymax - ymin
    area = w * h
    cx, cy = xmin + w / 2, ymin + h / 2
    aspect = w / h
    return dict(width=w, height=h, area=area, centroid=(cx, cy), aspect_ratio=aspect)


def categorize_object_location(
    bbox: dict, img_size=(224, 224), center_box_ratio=0.30
) -> int:
    """
    Classify centroid into 5 regions:
      0: center rectangle, sized by center_box_ratio of image width and height
      1: upper-right, 2: upper-left, 3: lower-left, 4: lower-right
    center_box_ratio can be float or tuple (rx, ry).
    """
    cx, cy = bbox["centroid"]
    if isinstance(center_box_ratio, (list, tuple)):
        rx, ry = center_box_ratio
    else:
        rx = ry = float(center_box_ratio)

    W, H = img_size
    mid_x, mid_y = W / 2, H / 2
    off_x, off_y = rx * W, ry * H

    if (mid_x - off_x) <= cx <= (mid_x + off_x) and (mid_y - off_y) <= cy <= (
        mid_y + off_y
    ):
        return 0
    elif cx >= mid_x and cy <= mid_y:
        return 1  # upper right
    elif cx < mid_x and cy <= mid_y:
        return 2  # upper left
    elif cx < mid_x and cy > mid_y:
        return 3  # lower left
    else:
        return 4  # lower right


def categorize_object_aspect(bbox: dict) -> int:
    if bbox["aspect_ratio"] > 1.5:
        aspect = 2  # wide
    elif bbox["aspect_ratio"] < 0.66:
        aspect = 0  # tall
    else:
        aspect = 1  # square
    return aspect


def categorize_object_size(bbox: dict) -> int:
    """
    TODO: adjust to image size
    """
    if bbox["area"] > 25000:
        size = 2  # large
    elif bbox["area"] < 2500:
        size = 0  # small
    else:
        size = 1  # medium
    return size


def create_graph_tensor(df, indices, attributes, relations, max_objects):
    """
    Create a graph tensor from a dataframe containing bounding boxes and scores
    """
    log.info(f"Extracting {attributes} ...")
    B = len(indices)

    C = len(attributes) + len(relations)  # number of channels
    O = max_objects  # max number of objects to consider
    graph_tensor = torch.zeros(B, C, O, O)

    # indicates if objects are present
    # 0 means not present, 1 means present
    present_tensor = torch.zeros(B, O).bool()

    log.info(graph_tensor.shape)

    skipped = 0

    if len(df) == 0:
        log.warning(f"Empty dataframe, skipping")
        return graph_tensor, present_tensor

    for frame_idx, _ in enumerate(tqdm(indices)):
        # select frame
        frame_data = df[df.frame == frame_idx]

        if "score" in frame_data.columns:
            # make sure highes score objects are being selected
            frame_data = frame_data.sort_values(by="score", ascending=False)

        if len(frame_data) == 0:
            # log.info(f"Empty frame, skipping")
            # No Detected Objects -> skip
            skipped += 1
            continue

        # log.info(f"Frame {b}, objects: {len(frame_data)}")

        # set values for attribute channels
        for channel_idx, attribute in enumerate(attributes):
            att_values = torch.tensor(frame_data[attribute].values).float()
            present = min(len(att_values), O)

            for obj_idx in range(present):
                graph_tensor[frame_idx, channel_idx, obj_idx, obj_idx] = att_values[
                    obj_idx
                ]

                # assemble tensor indicating object presence
                present_tensor[frame_idx, obj_idx] = 1

        # set values for relation channels, currently based on position of objects
        for channel_idx, relation in enumerate(relations, start=len(attributes)):
            position_values = torch.tensor(
                frame_data[["xmin", "ymin", "xmax", "ymax"]].values
            ).float()
            present = min(len(position_values), O)

            for o1, o2 in product(range(present), repeat=2):
                if o1 == o2:
                    # assume no self-relations
                    continue

                if relation == "rel_position":
                    # 1 if o1 is above o2, 0 if o1 is below o2, 2 if o1 is left of o2, 3 if o1 is right of o2
                    bbox1 = position_values[o1]
                    bbox2 = position_values[o2]
                    # Store "o2 wrt o1" at [o1, o2] (subject = SECOND index). The
                    # constraint compiler reads a binary atom R(x, y) at cell [y, x]
                    # (subject = second), so storing subject-first here would make
                    # directional relations (below/above, left/right) evaluate inverted
                    # -- e.g. "mouth below eye" would be violated on real faces. The
                    # containment channel already stores subject-second (determine_
                    # containment returns "is o2 inside o1"), so only rel_position
                    # needs the swapped operand order to be consistent.
                    position = determine_rel_position(bbox2, bbox1)
                    graph_tensor[frame_idx, channel_idx, o1, o2] = position
                elif relation == "containment":
                    bbox1 = position_values[o1]
                    bbox2 = position_values[o2]
                    containment = determine_containment(bbox1, bbox2)
                    graph_tensor[frame_idx, channel_idx, o1, o2] = containment
                else:
                    raise ValueError(f"Unknown relation {relation}")

    log.info(
        f"Skipped {skipped} frames while creating tensor graph because of no detections"
    )
    log.info(f"Present: {present_tensor.sum()}")
    return graph_tensor, present_tensor


def determine_containment(bbox1: Tensor, bbox2: Tensor) -> float:
    """
    is more than half of o2 covered by o1?
    """
    xmin1, ymin1, xmax1, ymax1 = bbox1
    xmin2, ymin2, xmax2, ymax2 = bbox2

    # Calculate intersection area
    x_left = max(xmin1, xmin2)
    x_right = min(xmax1, xmax2)
    y_top = max(ymin1, ymin2)
    y_bottom = min(ymax1, ymax2)

    if x_right > x_left and y_bottom > y_top:
        intersection = (x_right - x_left) * (y_bottom - y_top)
        # Calculate area of box o2
        area_o2 = (xmax2 - xmin2) * (ymax2 - ymin2)
        # Calculate ratio of intersection to box o2 area
        ratio = intersection / area_o2
        # Set tensor to 1 if ratio > 0.5
        containment = float(ratio > 0.5)
    else:
        containment = 0.0
    return containment


def determine_rel_position(bbox1: Tensor, bbox2: Tensor) -> int:
    """
    Determines the relative position of bbox1 (o1) w.r.t. bbox2 (o2).

    NOTE: parameters were previously declared as (bbox2, bbox1) while the
    caller passes (box_o1, box_o2), which inverted the vertical/horizontal
    encoding (the value labelled "below" actually meant "above", etc.). The
    body's comments already assume bbox1=o1, bbox2=o2, so swapping the
    parameter order to match the call fixes the inversion.
    """
    center_y1 = (bbox1[1] + bbox1[3]) / 2  # y center of bbox1
    center_y2 = (bbox2[1] + bbox2[3]) / 2  # y center of bbox2

    center_x1 = (bbox1[0] + bbox1[2]) / 2  # x center of bbox1
    center_x2 = (bbox2[0] + bbox2[2]) / 2  # x center of bbox2

    x_diff = abs(center_x1 - center_x2)
    y_diff = abs(center_y1 - center_y2)

    if y_diff > x_diff:  # vertical relationship dominates
        if center_y1 < center_y2:
            position = 1  # o1 is above o2
        else:
            position = 0  # o1 is below o2
    else:  # horizontal relationship dominates
        if center_x1 < center_x2:
            position = 2  # o1 is left of o2
        else:
            position = 3  # o1 is right of o2
    return position


def tensor_to_graph_json(
    t: Tensor,
    present: Tensor,
    category_value_map: Dict[str, Dict[str, int]],
    node_channels: List[str],
    edge_channels: List[str],
) -> Dict:

    channels = node_channels + edge_channels

    outputs = []

    n_objects = 0
    for i in present:
        if i == 1:
            n_objects += 1
        else:
            break

    if "label" in channels:
        i = channels.index("label")
        lookup = {v: k for k, v in category_value_map["label"].items()}
        names = [f"{lookup[int(t[i,n,n].item())]}{n}" for n in range(n_objects)]
    else:
        names = [f"x{n}" for n in range(100)]  # assume that are less than 100 nodes

    for i, c in enumerate(channels):
        channel = t[i]

        lookup = {v: k for k, v in category_value_map[c].items()}

        if c in node_channels:
            try:
                for j in range(n_objects):
                    v = lookup[int(channel[j, j])]
                    output = f"{c}({names[j]}) = {v}"
                    outputs.append(output)
            except KeyError:
                log.warning(f"unknown value for {c} {int(channel[j, j])}")
                continue
        elif c in edge_channels:
            try:
                for j in range(n_objects):
                    for k in range(n_objects):

                        if j == k:
                            continue

                        # cell [j, k] holds object k w.r.t. object j, and the compiler reads
                        # R(x, y) at [y, x]; so this cell is the atom R(k, j) ("k is v of j").
                        # Printing R(j, k) showed the LLM every relation reversed (2026-11-03).
                        v = lookup[int(channel[j, k])]
                        output = f"{c}({names[k]},{names[j]}) = {v}"
                        outputs.append(output)
            except KeyError:
                log.warning(f"unknown value for {c} {int(channel[j, k])}")
                continue
        else:
            # this should not happen
            raise Exception()

    return _atoms_to_graph(outputs)


# accept ids like x0, nose0, node_12, A, _tmp3
_UNARY = re.compile(r"^\s*(\w+)\(\s*([A-Za-z_]\w*)\s*\)\s*=\s*(.+?)\s*$")
_BINARY = re.compile(
    r"^\s*(\w+)\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)\s*=\s*(.+?)\s*$"
)


def _coerce_atoms(source):
    """Accept list[str] or a string with the Python list literal or newline/comma-separated atoms."""
    if isinstance(source, (list, tuple)):
        return [str(s).strip() for s in source]
    if isinstance(source, str):
        s = source.strip()
        # Try to parse a Python list literal.
        try:
            val = ast.literal_eval(s)
            if isinstance(val, (list, tuple)) and all(isinstance(x, str) for x in val):
                return list(val)
        except Exception:
            pass
        # Fallback: strip brackets and split by lines or commas.
        s = s.strip("[]")
        parts = []
        for raw in s.replace("\r", "").split("\n"):
            for piece in raw.split(","):
                t = piece.strip()
                if not t:
                    continue
                if (t[0] == t[-1] == "'") or (t[0] == t[-1] == '"'):
                    t = t[1:-1]
                parts.append(t)
        return parts
    raise TypeError("Provide a list[str] or a string containing the list.")


def _split_suffix(nid: str):
    """Return (prefix, numeric_suffix_or_none, has_number) for natural sorting."""
    m = re.match(r"^(.*?)(\d+)$", nid)
    if m:
        return (m.group(1), int(m.group(2)), 1)
    return (nid, -1, 0)


def _atoms_to_graph(
    atoms,
    node_predicates=("label", "size", "location", "aspect", "color", "pattern"),
    edge_predicates=("rel_position", "containment"),
    include_self_edges=True,
):
    lines = _coerce_atoms(atoms)

    node_attrs = defaultdict(dict)  # id -> {attr: value}
    nodes_seen = set()
    first_seen = {}  # id -> sequence index for stability
    edges = []  # [{source,target,type,value}]

    node_predicates = set(node_predicates)

    seq = 0
    for line in lines:
        m = _BINARY.match(line)
        if m:
            pred, s, t, val = m.groups()
            for nid in (s, t):
                if nid not in first_seen:
                    first_seen[nid] = seq
                    seq += 1
            nodes_seen.update((s, t))
            if include_self_edges or s != t:
                edges.append({"source": s, "target": t, "type": pred, "value": val})
            continue

        m = _UNARY.match(line)
        if m:
            pred, x, val = m.groups()
            if x not in first_seen:
                first_seen[x] = seq
                seq += 1
            nodes_seen.add(x)
            # store attribute regardless; caller filters by node_predicates if desired
            node_attrs[x][pred] = val
            continue

        raise ValueError(f"Unparsable atom: {line!r}")

    # natural sort by (prefix, numeric suffix), fallback to first-seen for ties
    nodes = []
    for nid in sorted(nodes_seen, key=lambda z: (_split_suffix(z), first_seen[z])):
        attrs = node_attrs.get(nid, {})
        nodes.append({"id": nid, "attrs": attrs} if attrs else {"id": nid})

    return {"nodes": nodes, "edges": edges}


def assign_local_gpu(env_var="CUDA_VISIBLE_DEVICES"):
    """
    Pin each MPI rank on the same node to a distinct GPU (round-robin)
    without any MPI collectives. Relies on one of:
      - OMPI_COMM_WORLD_LOCAL_RANK (OpenMPI)
      - MPI_LOCALRANKID      (MPICH/Intel MPI)
      - PMI_LOCAL_RANK       (PMI-based runtimes)
      - SLURM_LOCALID        (SLURM)
    """
    import os

    # 1) detect local rank from env
    for k in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "PMI_LOCAL_RANK",
        "SLURM_LOCALID",
    ):
        if k in os.environ:
            local_rank = int(os.environ[k])
            break
    else:
        raise RuntimeError(
            "Could not detect local MPI rank – " "are you running under MPI or SLURM?"
        )

    # 2) count GPUs
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No GPUs found on this node")

    # 3) round-robin pick and mask
    gpu_id = local_rank % n_gpus

    # If the caller pre-restricted visibility (e.g. CUDA_VISIBLE_DEVICES=1,2,4),
    # gpu_id is an index into that filtered list. Writing a bare integer back
    # would later be re-interpreted by CUDA against the *unfiltered* physical
    # device list at context-creation time, silently escaping the restriction.
    # Resolve gpu_id back to the original entry (index or UUID) instead.
    prior = os.environ.get(env_var)
    if prior:
        entries = [e.strip() for e in prior.split(",") if e.strip()]
        if len(entries) == n_gpus:
            os.environ[env_var] = entries[gpu_id]
            return gpu_id

    os.environ[env_var] = str(gpu_id)
    return gpu_id


##############################################################


##############################################################
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, xi2 - xi1), max(0.0, yi2 - yi1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / (area(a) + area(b) - inter + 1e-12)


def inter_over_min(a, b):
    # robust when small duplicates sit inside a larger box
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, xi2 - xi1), max(0.0, yi2 - yi1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    return inter / max(area(a), area(b), 1e-12)


def merge_component(indices, boxes, scores, score_reduce="max"):
    xs1 = min(boxes[i][0] for i in indices)
    ys1 = min(boxes[i][1] for i in indices)
    xs2 = max(boxes[i][2] for i in indices)
    ys2 = max(boxes[i][3] for i in indices)
    if score_reduce == "max":
        sc = max(scores[i] for i in indices)
    elif score_reduce == "mean":
        sc = sum(scores[i] for i in indices) / len(indices)
    # elif score_reduce == "area_weighted":
    #     w = [area(boxes[i]) for i in indices]
    #     sc = sum(scores[i] * w[i2] for i2, _ in enumerate(indices)) / (sum(w) + 1e-12)
    else:
        sc = max(scores[i] for i in indices)
    return [xs1, ys1, xs2, ys2], sc


def merge_overlapping_dino_predictions(
    detections: List[Dict],
    thresh: float = 0.5,
    overlap_metric: str = "iou",  # "iou" or "inter_over_min"
    score_reduce: str = "max",
) -> List[Dict]:
    metric: Callable[
        [Tuple[float, float, float, float], Tuple[float, float, float, float]], float
    ]
    metric = iou if overlap_metric == "iou" else inter_over_min

    # group by label
    by_label = defaultdict(list)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        # normalize to x1< x2, y1< y2 in case upstream swaps
        x1, x2 = (x1, x2) if x1 <= x2 else (x2, x1)
        y1, y2 = (y1, y2) if y1 <= y2 else (y2, y1)
        by_label[d["label"]].append(([x1, y1, x2, y2], float(d.get("score", 0.0))))

    merged = []
    for label, items in by_label.items():
        boxes = [b for b, _ in items]
        scores = [s for _, s in items]
        n = len(boxes)
        # build adjacency by threshold
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if metric(boxes[i], boxes[j]) >= thresh:
                    adj[i].append(j)
                    adj[j].append(i)
        # BFS connected components
        seen = [False] * n
        for i in range(n):
            if seen[i]:
                continue
            q = deque([i])
            seen[i] = True
            comp = [i]
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        q.append(v)
                        comp.append(v)
            # merge this component
            mbox, mscore = merge_component(comp, boxes, scores, score_reduce)
            merged.append({"label": label, "score": mscore, "box": mbox})
    return merged
