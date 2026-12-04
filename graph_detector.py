""" """

import math
import re
from os.path import join
from typing import Dict

import scipy
from pytorch_ood.utils import OODMetrics
from scipy.stats import cramervonmises
import numpy as np
from sklearn.neighbors import NearestNeighbors

from detectors import (
    Detector,
    ViMDetector,
    batch_predict_features,
    SHEDetector,
    MahalanobisDetector,
    KLMatchingDetector,
)
import torch

import logging

from shared import get_output_dir, scores_filename
from torchmetrics.functional.classification import binary_auroc, binary_precision_recall_curve, binary_roc
from torchmetrics.utilities.compute import auc
from pytorch_ood.utils.metrics import fpr_at_tpr
from pytorch_ood.utils.utils import is_unknown

log = logging.getLogger(__name__)


@torch.no_grad()
def _compute_metrics_fast(scores_id, scores_ood):
    """Compute OOD metrics on GPU, avoiding the 175ms binary_roc(thresholds=1000) bottleneck."""
    scores = torch.cat([scores_id, scores_ood])
    labels = torch.cat([
        torch.ones(scores_id.shape[0], device=scores_id.device),
        -torch.ones(scores_ood.shape[0], device=scores_ood.device),
    ])
    labels_bin = is_unknown(labels).long()
    scores_s, idx = torch.sort(scores, stable=True)
    labels_s = labels_bin[idx]

    auroc = binary_auroc(scores_s, labels_s)
    p, r, _ = binary_precision_recall_curve(scores_s, labels_s)
    aupr_out = auc(r, p)
    p, r, _ = binary_precision_recall_curve(-scores_s, 1 - labels_s)
    aupr_in = auc(r, p)
    fpr95 = fpr_at_tpr(scores_s, labels_s)

    # AUTC via binary_roc(thresholds=None) — O(N log N), not O(N*1000)
    fpr_v, tpr_v, thr_v = binary_roc(scores_s, labels_s, thresholds=None)
    aufpr = auc(thr_v, fpr_v)
    aufnr = auc(thr_v, 1 - tpr_v)
    autc = (aufpr + aufnr) / 2

    return {"AUROC": auroc, "AUTC": autc, "AUPR-IN": aupr_in, "AUPR-OUT": aupr_out, "FPR95TPR": fpr95}


class MyLogicDetector(Detector):
    """Strict (non-probabilistic) logical constraint satisfaction: the sole
    signal is whether *every* grounded constraint holds, with no MLN weighting
    or soft relaxation. Score is -1 if all constraints are satisfied, 0 if any
    single one is violated -- the "hard logic" baseline the MLN's weighted
    energy is meant to improve on.
    """

    def __init__(self, constraints, name="LogicOOD"):
        super().__init__(name)
        self.constraints = constraints

    def fit(self, cfg, fitting_data):
        pass

    @torch.no_grad()
    def predict(self, data, present):
        valid = torch.stack(
            [f(data, present) for f in self.constraints], dim=1
        ).all(dim=1)
        return -valid.float()

    @torch.no_grad()
    def evaluate(
        self,
        device,
        id_tensor,
        id_present,
        ood_tensor,
        ood_present,
        dataset_name: str = None,
        normalize=False,
        seed=None,
    ) -> OODMetrics:
        scores_id_raw = self.predict(
            id_tensor.to(device), id_present.to(device)
        ).squeeze()
        scores_ood_raw = self.predict(
            ood_tensor.to(device), ood_present.to(device)
        ).squeeze()

        # see MLNGDetector.evaluate: min-max into [0,1] to avoid torchmetrics'
        # auto-sigmoid saturating AUROC to 0.5 (not an issue here since scores
        # are already in {-1, 0}, but kept for consistency/robustness).
        # Normalization only feeds the metrics computation -- the .pt dump
        # keeps the true, un-normalized raw scores.
        scores_min = torch.cat([scores_id_raw, scores_ood_raw]).min().item()
        scores_max = torch.cat([scores_id_raw, scores_ood_raw]).max().item()

        if scores_max != scores_min:
            factor = 1 / (scores_max - scores_min)
            scores_id = (scores_id_raw - scores_min) * factor
            scores_ood = (scores_ood_raw - scores_min) * factor
        else:
            scores_id = scores_id_raw
            scores_ood = scores_ood_raw

        scores_id = scores_id.float()
        scores_ood = scores_ood.float()
        scores_id_raw = scores_id_raw.float()
        scores_ood_raw = scores_ood_raw.float()

        result_tensors = _compute_metrics_fast(scores_id, scores_ood)

        class _PrecomputedMetrics:
            def __init__(self, d):
                self._d = d

            def compute(self):
                return {k: v.item() for k, v in self._d.items()}

        if dataset_name:
            torch.save(
                {"ID": scores_id_raw, "OOD": scores_ood_raw},
                join(
                    get_output_dir(),
                    scores_filename(dataset_name, self.name, seed),
                ),
            )

        return _PrecomputedMetrics(result_tensors)


class MLNGDetector(Detector):
    """
    Uses the negative energy as score
    """

    def __init__(self, mln, name="SGR"):
        super().__init__(name)
        self.mln = mln

    @torch.no_grad()
    def predict(self, data, present):
        scores = self.mln.score(data, present)
        return -scores

    @torch.no_grad()
    def evaluate(
        self,
        device,
        id_tensor,
        id_present,
        ood_tensor,
        ood_present,
        dataset_name: str = None,
        normalize=False,
        seed=None,
    ) -> OODMetrics:
        """ """
        # log.debug(f"Evaluating {self.name}")
        metrics = OODMetrics()

        scores_id_raw = self.predict(
            id_tensor.to(device), id_present.to(device)
        ).squeeze()
        scores_ood_raw = self.predict(
            ood_tensor.to(device), ood_present.to(device)
        ).squeeze()

        # torchmetrics' binary_auroc auto-applies sigmoid to any score outside
        # [0,1] (documented behaviour), which saturates to exactly 0/1 in
        # float32 for |x| gtrsim 20 -- silently collapsing AUROC to ~0.5 for
        # any detector whose raw score magnitude is large. Min-max normalizing
        # into [0,1] (shift AND scale) keeps the same rank order while
        # *guaranteeing* sigmoid is never auto-applied -- scale-only (divide
        # by range, no shift) is NOT sufficient: scores tightly clustered far
        # from zero still land at a huge magnitude after dividing by their
        # tiny range, re-triggering the same collapse (confirmed empirically).
        # `normalize` kept as a parameter for backwards compatibility but no
        # longer meaningfully optional -- this is a correctness fix, not a
        # style choice. Normalization only feeds the metrics computation --
        # the .pt dump keeps the true, un-normalized raw scores.
        scores_min = torch.cat([scores_id_raw, scores_ood_raw]).min().item()
        scores_max = torch.cat([scores_id_raw, scores_ood_raw]).max().item()

        if scores_max != scores_min:
            factor = 1 / (scores_max - scores_min)
            scores_id = (scores_id_raw - scores_min) * factor
            scores_ood = (scores_ood_raw - scores_min) * factor
        else:
            scores_id = scores_id_raw
            scores_ood = scores_ood_raw

        scores_id = scores_id.float()
        scores_ood = scores_ood.float()
        scores_id_raw = scores_id_raw.float()
        scores_ood_raw = scores_ood_raw.float()

        result_tensors = _compute_metrics_fast(scores_id, scores_ood)

        class _PrecomputedMetrics:
            def __init__(self, d):
                self._d = d
            def compute(self):
                return {k: v.item() for k, v in self._d.items()}

        if dataset_name:
            torch.save({"ID": scores_id_raw, "OOD": scores_ood_raw},
                join(get_output_dir(),
                     scores_filename(dataset_name, self.name, seed)))

        return _PrecomputedMetrics(result_tensors)


class UnaryOnlyMLNDetector(MLNGDetector):
    """Ablation: MLN restricted to the unary-only sub-KB (every constraint that
    mentions a relational predicate -- rel_position, containment -- is dropped).

    The energy computation is identical to ``MLNGDetector``; the only difference
    is the constraint set, which is built by
    ``test.get_unary_only_constraints()``. Kept as a distinct class so it can be
    identified by type and reported under its own name.
    """

    def __init__(self, mln, name="MLN (unary-only)"):
        super().__init__(mln, name=name)


class RelationsOnlyMLNDetector(MLNGDetector):
    """Ablation: the exact complement of :class:`UnaryOnlyMLNDetector` -- the MLN
    is restricted to constraints that *do* mention a relational predicate, so
    every pure-unary (attribute-only) constraint is dropped.

    Together with the unary-only detector this decomposes the KB into its
    attribute and structural halves.
    """

    def __init__(self, mln, name="MLN (relations-only)"):
        super().__init__(mln, name=name)


class ProjectedLabelMLNDetector(MLNGDetector):
    """Ablation: collapses the whole scene graph into a single node carrying only
    per-class *presence* flags ("bag of objects").

    All geometry, attributes, object counts and pairing are discarded; the only
    signal that survives is *which object types appear* in the image. The
    constraints are the label-only sub-KB rewritten as unary presence predicates
    (``label(x) = a_face`` -> ``a_face(x)``), built by
    ``test.get_projected_label_constraints()`` over a domain of ``range(2)`` per
    class.

    The projection runs inside :meth:`predict`, so the inherited
    ``MLNGDetector.evaluate`` works unchanged. The builder must project the
    training graph before calling ``train_mln_pseudo`` (see
    ``test.build_projected_label_detector``).
    """

    def __init__(self, mln, label_names, name="MLN (presence-only)", label_channel=0):
        super().__init__(mln, name=name)
        self.label_names = list(label_names)
        self.label_channel = label_channel

    def project(self, graph, present):
        """Collapse a ``[B, C, O, O]`` scene graph to a ``[B, n_classes, 1, 1]``
        presence tensor with a single ``[B, 1]`` present mask.

        ``proj[b, c, 0, 0] == 1`` iff some *present* object in image ``b`` carries
        label ``c`` (i.e. the class appears anywhere in the scene).
        """
        B = graph.shape[0]
        n = len(self.label_names)
        # diagonal of the label channel = each object's class id, shape [B, O]
        labels = graph[:, self.label_channel].diagonal(dim1=1, dim2=2)
        pres = present.to(torch.bool)
        proj = torch.zeros(B, n, 1, 1, dtype=graph.dtype, device=graph.device)
        for c in range(n):
            proj[:, c, 0, 0] = ((labels == c) & pres).any(dim=1).to(graph.dtype)
        proj_present = torch.ones(B, 1, dtype=torch.bool, device=graph.device)
        return proj, proj_present

    @torch.no_grad()
    def predict(self, data, present):
        proj, proj_present = self.project(data, present)
        return super().predict(proj, proj_present)


class ObjectFrequencyDetector(MLNGDetector):
    """Control baseline (WACV rebuttal): ignores logical structure entirely.
    Outlier score is the average -log p(label) of each detected object's
    label, where p is the ID-training empirical label frequency. Answers
    whether SGR's advantage comes from actual constraint reasoning or merely
    from exploiting object-frequency statistics.

    Subclasses ``MLNGDetector`` purely to reuse its ``evaluate`` (score
    normalization / AUROC sigmoid-saturation fix / score dumping) -- ``mln``
    is never touched, so ``MLNGDetector.__init__`` is deliberately skipped.
    """

    def __init__(self, log_probs, label_channel=0, epsilon=1e-6, name="ObjectFreq"):
        Detector.__init__(self, name)
        self.log_probs = log_probs
        self.label_channel = label_channel
        self.epsilon = epsilon

    @torch.no_grad()
    def predict(self, data, present):
        n_labels = self.log_probs.shape[0]
        labels = data[:, self.label_channel].diagonal(dim1=-2, dim2=-1).long()
        labels = labels.clamp(min=0, max=n_labels - 1)
        pres = present.to(torch.bool)

        nll = -self.log_probs.to(data.device)[labels]
        nll = torch.where(pres, nll, torch.zeros_like(nll))
        n_present = pres.sum(dim=1)

        score = nll.sum(dim=1) / n_present.clamp(min=1).to(nll.dtype)
        # no detections at all -> treat as maximally anomalous, not neutral
        score = torch.where(
            n_present == 0, torch.full_like(score, -math.log(self.epsilon)), score
        )
        return score


class RelationFrequencyDetector(MLNGDetector):
    """Control baseline (WACV rebuttal): the relational counterpart of
    ``ObjectFrequencyDetector``. Outlier score is the average -log p(subject
    label, relation value, object label) over every ordered pair of detected
    objects, using ID-training empirical triple frequencies. Flags unusual
    *configurations* of otherwise-common objects (e.g. "mouth above eye")
    without any compiled constraint or MLN weight.

    Accumulates over every relation channel (e.g. rel_position AND
    containment) into a single combined score, matching the single-number
    framing of the ablation (not a per-relation-type breakdown).
    """

    def __init__(self, tables, channels, label_channel=0, epsilon=1e-6, name="RelationFreq"):
        Detector.__init__(self, name)
        self.tables = tables
        self.channels = channels
        self.label_channel = label_channel
        self.epsilon = epsilon

    @torch.no_grad()
    def predict(self, data, present):
        B, _, O, _ = data.shape
        pres = present.to(torch.bool)
        pair_mask = pres.unsqueeze(2) & pres.unsqueeze(1)
        eye = torch.eye(O, dtype=torch.bool, device=data.device).unsqueeze(0)
        pair_mask = pair_mask & ~eye

        total_nll = torch.zeros(B, device=data.device)
        total_n = torch.zeros(B, device=data.device)

        for table, channel in zip(self.tables, self.channels):
            n_labels, _, n_vals = table.shape
            labels = data[:, self.label_channel].diagonal(dim1=-2, dim2=-1).long()
            labels = labels.clamp(min=0, max=n_labels - 1)
            subj = labels.unsqueeze(2).expand(B, O, O)
            obj = labels.unsqueeze(1).expand(B, O, O)
            relvals = data[:, channel].long().clamp(min=0, max=n_vals - 1)

            nll = -table.to(data.device)[subj, obj, relvals]
            total_nll = total_nll + torch.where(
                pair_mask, nll, torch.zeros_like(nll)
            ).sum(dim=(1, 2))
            total_n = total_n + pair_mask.sum(dim=(1, 2)).to(total_n.dtype)

        score = total_nll / total_n.clamp(min=1)
        # no valid pairs at all (< 2 detections) -> maximally anomalous
        score = torch.where(
            total_n == 0, torch.full_like(score, -math.log(self.epsilon)), score
        )
        return score


def build_object_frequency_detector(
    cfg, train_graph, category_value_map, epsilon=1e-6
) -> ObjectFrequencyDetector:
    """Counts ID-training object-label frequencies and returns a fitted
    ``ObjectFrequencyDetector``. Generic across datasets: only assumes the
    shared scene-graph schema (attributes[0] == "label"), verified to hold
    for rival10/celeb-a/cub200.
    """
    label_channel = list(cfg.attributes).index("label")
    n_labels = len(category_value_map["label"])

    labels = train_graph.graph[:, label_channel].diagonal(dim1=-2, dim2=-1).long()
    present = train_graph.present.to(torch.bool)
    valid_labels = labels[present]

    counts = torch.bincount(valid_labels, minlength=n_labels).float()
    probs = counts / counts.sum().clamp(min=1)
    log_probs = torch.log(probs.clamp(min=epsilon))

    return ObjectFrequencyDetector(log_probs, label_channel=label_channel, epsilon=epsilon)


def build_relation_frequency_detector(
    cfg, train_graph, category_value_map, epsilon=1e-6
) -> RelationFrequencyDetector:
    """Counts ID-training (subject label, relation value, object label) triple
    frequencies for every relation channel and returns a fitted
    ``RelationFrequencyDetector``. Generic across datasets, see
    ``build_object_frequency_detector``.
    """
    label_channel = list(cfg.attributes).index("label")
    n_labels = len(category_value_map["label"])
    relations = list(cfg.relations)

    graph, present = train_graph.graph, train_graph.present.to(torch.bool)
    N, _, O, _ = graph.shape
    labels = graph[:, label_channel].diagonal(dim1=-2, dim2=-1).long()
    subj = labels.unsqueeze(2).expand(N, O, O)
    obj = labels.unsqueeze(1).expand(N, O, O)
    pair_mask = present.unsqueeze(2) & present.unsqueeze(1)
    eye = torch.eye(O, dtype=torch.bool, device=graph.device).unsqueeze(0)
    pair_mask = pair_mask & ~eye

    tables, channels = [], []
    for i, relation in enumerate(relations):
        channel = len(cfg.attributes) + i
        n_vals = len(category_value_map[relation])

        relvals = graph[:, channel].long().clamp(min=0, max=n_vals - 1)
        idx = (subj * n_labels + obj) * n_vals + relvals
        idx = idx[pair_mask]

        counts = torch.bincount(idx, minlength=n_labels * n_labels * n_vals).float()
        probs = counts / counts.sum().clamp(min=1)
        log_probs = torch.log(probs.clamp(min=epsilon)).view(n_labels, n_labels, n_vals)

        tables.append(log_probs)
        channels.append(channel)

    return RelationFrequencyDetector(
        tables, channels, label_channel=label_channel, epsilon=epsilon
    )


class ObjectCountDetector(MLNGDetector):
    """Control baseline: outlier score is simply -(# detected objects) --
    fewer detections looks more anomalous. No fitting/KB/vocab needed at
    all (unlike ObjectFrequencyDetector, which weighs by ID-training label
    frequency). Strong AUROC but poor FPR95 empirically (mostly separates on
    raw detection count, not label identity or structure) -- see
    scripts/objcount.py (former standalone form, superseded by this
    pipeline-integrated version) and experiments/2026-09-19-graph-knn-
    baseline-promotion.md's ObjectCount section.

    Subclasses ``MLNGDetector`` purely to reuse its ``evaluate()`` (score
    normalization / AUROC sigmoid-saturation fix / score dumping) -- ``mln``
    is never touched, same trick ``ObjectFrequencyDetector`` uses.
    """

    def __init__(self, name="ObjectCount"):
        Detector.__init__(self, name)

    @torch.no_grad()
    def predict(self, data, present):
        return -present.to(torch.bool).sum(dim=1).double()


def build_object_count_detector(cfg) -> ObjectCountDetector:
    """No fitting needed -- kept as a build_* function purely for naming
    symmetry with build_object_frequency_detector/build_relation_frequency_detector.
    """
    return ObjectCountDetector()


class AtomVocab:
    """Flattens a scene graph into a fixed count vector over "atoms":
      - unary atom  = (attr_idx, value, object's own label), e.g. (color, black, beak)
      - binary atom = (rel_idx, value, label_x, label_y), e.g. (rel_position, above, eye, nose)
    ordered pairs (self-pairs excluded), both relation channels merged into
    ONE joint vocabulary (not per-channel like RelationFrequencyDetector).
    No standalone label-existence atom: count(label=L) is already exactly
    recoverable as a marginal of the unary counts, so ObjectFreq/RelationFreq
    are provably a linear projection of this model's sufficient statistics.

    Vocabulary is fixed at fit() time (ID-training data only); atoms seen
    later that aren't in the vocab are dropped (OOV), never added. See
    scratch/cub200/graph_density_baselines.py (Phase 1 prototype) and
    experiments/2026-09-19-cub200-graph-density-baseline.md /
    2026-09-19-graph-knn-baseline-promotion.md for the full design rationale.

    Generic across datasets via cfg.attributes/cfg.relations +
    category_value_map (rival10/celeb-a share a 4-attribute schema, cub200
    adds color/pattern) -- same convention as
    build_object_frequency_detector/build_relation_frequency_detector.

    Counting is vectorized (integer atom-key encoding + torch.unique/
    searchsorted + scatter_add_), not a per-row Python loop -- needed for
    celeb-a's 150k-image CelebA-train, refit once per seed.
    """

    def __init__(self, cfg, category_value_map):
        self.attributes = list(cfg.attributes)
        self.relations = list(cfg.relations)
        self.label_channel = self.attributes.index("label")
        self.n_labels = len(category_value_map["label"])
        # Shared stride per atom type so different attrs'/relations' key
        # ranges never collide, regardless of that attr's own value count.
        self.max_attr_vals = max(
            len(category_value_map[a]) for a in self.attributes if a != "label"
        )
        self.max_rel_vals = max(len(category_value_map[r]) for r in self.relations)
        self.unary_stride = self.max_attr_vals * self.n_labels
        self.binary_stride = self.max_rel_vals * self.n_labels * self.n_labels
        self.unary_keys = None  # sorted unique int64 tensor, set by fit()
        self.binary_keys = None
        self.n_unary_atoms = 0
        self.n_binary_atoms = 0
        self.oov_rate_ = None  # diagnostic from the most recent transform() call

    @property
    def dim(self):
        return self.n_unary_atoms + self.n_binary_atoms

    def _unary_raw(self, graph, present):
        """Returns (keys[M], image_idx[M]) for every present unary (non-label) atom."""
        labels = graph[:, self.label_channel].diagonal(dim1=-2, dim2=-1).long()
        pres = present.bool()
        all_keys, all_img = [], []
        for attr_idx, attr_name in enumerate(self.attributes):
            if attr_name == "label":
                continue
            vals = graph[:, attr_idx].diagonal(dim1=-2, dim2=-1).long()
            img_idx, obj_idx = torch.nonzero(pres, as_tuple=True)
            v = vals[img_idx, obj_idx]
            l = labels[img_idx, obj_idx]
            key = attr_idx * self.unary_stride + v * self.n_labels + l
            all_keys.append(key)
            all_img.append(img_idx)
        return torch.cat(all_keys), torch.cat(all_img)

    def _binary_raw(self, graph, present):
        """Returns (keys[M], image_idx[M]) for every ordered present pair's atom."""
        O = graph.shape[2]
        labels = graph[:, self.label_channel].diagonal(dim1=-2, dim2=-1).long()
        pres = present.bool()
        pair_mask = pres.unsqueeze(2) & pres.unsqueeze(1)
        eye = torch.eye(O, dtype=torch.bool, device=graph.device).unsqueeze(0)
        pair_mask = pair_mask & ~eye

        subj = labels.unsqueeze(2).expand(-1, O, O)
        obj = labels.unsqueeze(1).expand(-1, O, O)

        all_keys, all_img = [], []
        for rel_idx, rel_name in enumerate(self.relations):
            channel = len(self.attributes) + rel_idx
            relvals = graph[:, channel].long()
            img_idx, x_idx, y_idx = torch.nonzero(pair_mask, as_tuple=True)
            rv = relvals[img_idx, x_idx, y_idx]
            s = subj[img_idx, x_idx, y_idx]
            o = obj[img_idx, x_idx, y_idx]
            key = (
                rel_idx * self.binary_stride
                + rv * self.n_labels * self.n_labels
                + s * self.n_labels
                + o
            )
            all_keys.append(key)
            all_img.append(img_idx)
        return torch.cat(all_keys), torch.cat(all_img)

    def fit(self, train_graph):
        u_keys, _ = self._unary_raw(train_graph.graph, train_graph.present)
        b_keys, _ = self._binary_raw(train_graph.graph, train_graph.present)
        self.unary_keys = torch.unique(u_keys, sorted=True)
        self.binary_keys = torch.unique(b_keys, sorted=True)
        self.n_unary_atoms = int(self.unary_keys.numel())
        self.n_binary_atoms = int(self.binary_keys.numel())
        return self

    def fit_keys(self, unary_keys, binary_keys):
        """Fit to an explicit, externally-supplied vocabulary instead of
        deriving it from training data -- used by
        ``build_graph_knn_detector_kb_restricted`` to restrict GraphKNN to
        only the atoms a given KB's constraints reference (a fairness
        control: KB authoring/evolution is itself an implicit atom
        selection, so an unrestricted GraphKNN sees strictly more
        information than any single KB's rules ever use)."""
        self.unary_keys = torch.as_tensor(sorted(unary_keys), dtype=torch.int64)
        self.binary_keys = torch.as_tensor(sorted(binary_keys), dtype=torch.int64)
        self.n_unary_atoms = int(self.unary_keys.numel())
        self.n_binary_atoms = int(self.binary_keys.numel())
        return self

    @staticmethod
    def _lookup(keys, vocab_keys):
        """Vectorized vocab lookup via searchsorted; returns (valid_mask, col_idx).
        An empty vocab_keys (e.g. a KB-restricted vocab with zero relational
        constraints -- see build_graph_knn_detector_kb_restricted) means
        everything is OOV; torch.searchsorted/indexing into a 0-size tensor
        would otherwise raise."""
        if vocab_keys.numel() == 0:
            return torch.zeros_like(keys, dtype=torch.bool), torch.zeros_like(keys)
        pos = torch.searchsorted(vocab_keys, keys)
        pos_c = pos.clamp(max=vocab_keys.numel() - 1)
        valid = (pos < vocab_keys.numel()) & (vocab_keys[pos_c] == keys)
        return valid, pos_c

    def transform(self, graph, present) -> np.ndarray:
        """Returns a [N, D] float32 count matrix. OOV atoms (not in the
        training-built vocab) are dropped, never added."""
        # Integer bookkeeping only, so a GPU gives the same counts; on the CPU this was
        # ~90% of GraphKNN's time (rival10 profile, 2026-10-29).
        dev = torch.device("cuda") if torch.cuda.is_available() else graph.device
        graph, present = graph.to(dev), present.to(dev)
        N = graph.shape[0]
        D = self.dim
        X = torch.zeros(N, D, dtype=torch.float32, device=dev)

        u_keys, u_img = self._unary_raw(graph, present)
        valid_u, col_u = self._lookup(u_keys, self.unary_keys.to(dev))
        flat_u = u_img[valid_u] * D + col_u[valid_u]
        X.view(-1).scatter_add_(0, flat_u, torch.ones_like(flat_u, dtype=torch.float32))

        b_keys, b_img = self._binary_raw(graph, present)
        valid_b, col_b = self._lookup(b_keys, self.binary_keys.to(dev))
        flat_b = b_img[valid_b] * D + (self.n_unary_atoms + col_b[valid_b])
        X.view(-1).scatter_add_(0, flat_b, torch.ones_like(flat_b, dtype=torch.float32))

        n_total = u_keys.numel() + b_keys.numel()
        n_oov = (u_keys.numel() - int(valid_u.sum())) + (b_keys.numel() - int(valid_b.sum()))
        self.oov_rate_ = n_oov / max(n_total, 1)
        return X.cpu().numpy()


class GraphKNNDetector(MLNGDetector):
    """Control baseline: flattens the scene graph into an atom-count vector
    (``AtomVocab``) and scores by distance to the k-th nearest ID-training
    neighbor (L2-normalized rows -- cosine-equivalent). No logical structure
    at all -- purely nonparametric density estimation over the same symbolic
    representation SGR's MLN reasons over, meant to be a much harder control
    than ``ObjectFrequencyDetector``/``RelationFrequencyDetector``. See
    experiments/2026-09-19-cub200-graph-density-baseline.md /
    2026-09-19-graph-knn-baseline-promotion.md for how this compares to SGR
    (Phase 1 prototype found it lands very close to SGR on cub200).

    Subclasses ``MLNGDetector`` purely to reuse its ``evaluate()`` (the
    AUROC-sigmoid-saturation-safe score normalization) -- ``mln`` is never
    touched, same trick ``ObjectFrequencyDetector`` uses.
    """

    def __init__(self, vocab: AtomVocab, nn_index: NearestNeighbors, k: int, name="GraphKNN"):
        Detector.__init__(self, name)
        self.vocab = vocab
        self.nn_index = nn_index
        self.k = k
        self._train_gpu = None

    @torch.no_grad()
    def _kth_distance(self, Xn: np.ndarray, chunk: int = 1024, margin: int = 32) -> np.ndarray:
        """Distance to the k-th nearest training row. sklearn on the CPU took ~80% of a celeb-a
        test.py seed (dim ~1250). On a GPU: a float32 ||a||^2 + ||b||^2 - 2ab pass picks the
        k + margin nearest candidates, and the k-th is taken from their exact float64 distances.
        The k-th distance does not depend on how ties are ordered, so it is the same value
        (max |diff| to sklearn 4e-16 on 60k x 8k synthetic count vectors)."""
        if not torch.cuda.is_available():
            return self.nn_index.kneighbors(Xn)[0][:, -1]
        if self._train_gpu is None:
            T64 = torch.as_tensor(np.asarray(self.nn_index._fit_X), dtype=torch.float64, device="cuda")
            T32 = T64.float()
            self._train_gpu = (T64, T32, (T32 * T32).sum(1))
        T64, T32, t2 = self._train_gpu
        m = min(self.k + margin, T64.shape[0])
        Q64 = torch.as_tensor(Xn, dtype=torch.float64, device="cuda")
        out = []
        for i in range(0, Q64.shape[0], chunk):
            q64 = Q64[i:i + chunk]
            q32 = q64.float()
            d2 = (q32 * q32).sum(1, keepdim=True) + t2[None, :] - 2.0 * q32 @ T32.T
            cand = d2.topk(m, dim=1, largest=False).indices                       # (c, m)
            exact = ((T64[cand] - q64[:, None, :]) ** 2).sum(-1)                  # (c, m)
            out.append(exact.topk(self.k, dim=1, largest=False).values[:, -1].sqrt())
        return torch.cat(out).cpu().numpy()

    @torch.no_grad()
    def predict(self, data, present):
        X = self.vocab.transform(data, present)
        Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
        return torch.as_tensor(self._kth_distance(Xn), dtype=torch.float32, device=data.device)

    @torch.no_grad()
    def score(self, graph, present):
        """MLN.score()-compatible interface (high = ID-like), so this
        detector can be plugged into MLNGFusionDetector/MLNGCombinedDetector
        in place of an actual MLN -- lets GraphKNN fuse with any neural
        baseline (e.g. ViM) via the exact same uniform-dist calibration
        machinery used for MLN+X fusions, instead of a bespoke standalone
        script. Just the negated kNN distance (high distance = novel = OOD,
        so negating gives high = typical = ID, matching MLN.score()'s sign
        convention exactly).
        """
        return -self.predict(graph, present)


class AtomFreqDetector(MLNGDetector):
    """For low-dimensional discrete atom-count vocabularies (e.g. a
    KB-restricted GraphKNN with 2-20 dims), kNN is the wrong density
    estimator: (a) L2-normalization collapses magnitude ((1,0) and (5,0)
    become the same point, an all-zero row becomes exactly 0), and (b) with
    heavy exact-duplicate clustering typical of a handful of small discrete
    count dimensions, the k-th neighbor distance is 0 for most points
    regardless of true rarity -- empirically confirmed (2026-09-19
    diagnostics, experiments/2026-09-19-graph-knn-baseline-promotion.md):
    raw-count AUROC is nearly identical to L2-normalized AUROC (ruling out
    (a) as the dominant driver), while score distributions collapse onto a
    handful of tied values (rival10's expert-KB-restricted GraphKNN: 100%
    of some OOD datasets' images land at the exact minimum score -- (b)).

    The natural model for such data is the empirical frequency of the exact
    count-vector "state" v, Laplace/add-alpha smoothed:
        p_hat(v) = (count_train(v) + alpha) / (N_train + alpha * (S + 1))
    where S = number of distinct states observed in training (the "+1"
    reserves probability mass for states never seen in training). Score =
    -log p_hat(v), higher = more anomalous (rarer/unseen state), same
    score-direction convention as every other detector here.
    """

    def __init__(self, vocab, state_counts: dict, n_train: int, alpha: float, name="AtomFreq"):
        Detector.__init__(self, name)
        self.vocab = vocab
        self.state_counts = state_counts
        self.n_train = n_train
        self.alpha = alpha
        self.n_states = len(state_counts)
        self.denom = n_train + alpha * (self.n_states + 1)

    @torch.no_grad()
    def predict(self, data, present):
        X = self.vocab.transform(data.cpu(), present.cpu())
        counts = np.array([self.state_counts.get(tuple(row.tolist()), 0.0) for row in X])
        p = (counts + self.alpha) / self.denom
        return torch.as_tensor(-np.log(p), dtype=torch.float32, device=data.device)

    @torch.no_grad()
    def score(self, graph, present):
        """MLN.score()-compatible interface (high = ID-like) -- see
        GraphKNNDetector.score(), same purpose. Unlike GraphKNNDetector,
        AtomFreqDetector is the right "mln" role for MLNGFusionDetector when
        the vocab is low-dimensional/discrete (KB-atoms, MLN-features): its
        score is -log p_hat(v), a smooth function of the exact-duplicate
        state counts rather than a coarse ~10-50-bin kNN-distance step
        function, so fusing it multiplicatively with a continuous detector
        (e.g. ViM) doesn't just collapse onto AtomFreq's own ranking.
        """
        return -self.predict(graph, present)


def build_atom_freq_detector_kb_restricted(
    cfg, train_graph, category_value_map, constraints, alpha: float = 1.0, name="AtomFreq (KB-atoms)"
) -> AtomFreqDetector:
    """Same KB-restricted vocabulary as build_graph_knn_detector_kb_restricted
    (KBAtomVocab), but scored via smoothed empirical frequency of the exact
    atom-count state instead of kNN distance -- see AtomFreqDetector's
    docstring for why this is the right control for a handful of discrete
    dimensions."""
    vocab = KBAtomVocab(cfg, category_value_map).fit_from_constraints(constraints)
    X_train = vocab.transform(train_graph.graph, train_graph.present)
    state_counts = {}
    for row in X_train:
        key = tuple(row.tolist())
        state_counts[key] = state_counts.get(key, 0.0) + 1.0
    log.info(
        f"{name}: vocab dim={vocab.dim} (from {len(constraints)} constraints), "
        f"{len(state_counts)} distinct training states, alpha={alpha}"
    )
    return AtomFreqDetector(vocab, state_counts, X_train.shape[0], alpha, name=name)


class KBAtomVocab:
    """Richer KB-restricted atom vocabulary, used only by the
    ``*_kb_restricted`` controls (a handful to a few dozen dims -- small
    enough that a straightforward per-atom vectorized count is simplest and
    just as fast at this scale, unlike ``AtomVocab``'s integer-key/
    searchsorted machinery which exists for the ~1000-3000-dim unrestricted
    vocabulary).

    Extends ``AtomVocab``'s (attr,value,label)/(relation,value,label,label)
    atom types with three more, found necessary by the 2026-09-19
    within-group-score diagnostic (experiments/
    2026-09-19-graph-knn-baseline-promotion.md): grouping ID-test images by
    their restricted count vector, 58-100% of images sharing an IDENTICAL
    vector across all 3 datasets still got different MLN scores -- proving
    a "predicate must share a variable with a label(v)=... predicate"
    extraction silently drops information SGR's MLN energy actually uses:
      - unary_marginal: e.g. ``size(x) = medium`` with no ``label(x)=...``
        for x anywhere in the constraint -> count of objects with this
        attr=value, ANY label (rival10's expert KB uses this heavily: bare
        size/location existence facts with no attached label).
      - label_only: e.g. ``label(x) = tail`` with no other attribute for x
        -> count of objects with this label, any attributes (most of
        rival10's expert KB: 17 of its 30 rules are bare label existence).
      - cooccur: e.g. ``exists x exists y (label(x)=A and label(y)=B)`` with
        NO actual relation predicate connecting x and y (all of rival10's
        "relational-sounding" rules are this form, not a real
        rel_position/containment term) -> count_A * count_B, a proxy for
        how many (x,y) groundings satisfy the conjunction, matching how an
        MLN's grounding-based energy scales with abundance rather than a
        single presence/absence bit.
    """

    def __init__(self, cfg, category_value_map):
        self.attributes = list(cfg.attributes)
        self.relations = list(cfg.relations)
        self.label_channel = self.attributes.index("label")
        self.category_value_map = category_value_map
        self.n_labels = len(category_value_map["label"])
        self.atoms = []  # ordered list of atom-spec tuples; index = column

    @property
    def dim(self):
        return len(self.atoms)

    def fit_from_constraints(self, constraints):
        self.atoms = _extract_kb_atoms_rich(constraints, self)
        return self

    def transform(self, graph, present) -> np.ndarray:
        N, C, O, _ = graph.shape
        labels = graph[:, self.label_channel].diagonal(dim1=-2, dim2=-1).long()
        pres = present.bool()
        if not self.atoms:
            return np.zeros((N, 0), dtype=np.float32)

        pair_mask = eye = subj = obj = None  # lazily built only if a binary atom exists
        cols = []
        for atom in self.atoms:
            kind = atom[0]
            if kind == "unary":
                _, attr_idx, val_idx, label_idx = atom
                vals = graph[:, attr_idx].diagonal(dim1=-2, dim2=-1).long()
                match = (vals == val_idx) & (labels == label_idx) & pres
                cols.append(match.sum(dim=1).float())
            elif kind == "unary_marginal":
                _, attr_idx, val_idx = atom
                vals = graph[:, attr_idx].diagonal(dim1=-2, dim2=-1).long()
                match = (vals == val_idx) & pres
                cols.append(match.sum(dim=1).float())
            elif kind == "label_only":
                _, label_idx = atom
                match = (labels == label_idx) & pres
                cols.append(match.sum(dim=1).float())
            elif kind == "binary":
                _, rel_idx, val_idx, lx, ly = atom
                if pair_mask is None:
                    pair_mask = pres.unsqueeze(2) & pres.unsqueeze(1)
                    eye = torch.eye(O, dtype=torch.bool, device=graph.device).unsqueeze(0)
                    pair_mask = pair_mask & ~eye
                    subj = labels.unsqueeze(2).expand(-1, O, O)
                    obj = labels.unsqueeze(1).expand(-1, O, O)
                channel = len(self.attributes) + rel_idx
                relvals = graph[:, channel].long()
                match = (relvals == val_idx) & (subj == lx) & (obj == ly) & pair_mask
                cols.append(match.sum(dim=(1, 2)).float())
            elif kind == "cooccur":
                _, la, lb = atom
                count_a = ((labels == la) & pres).sum(dim=1).float()
                count_b = ((labels == lb) & pres).sum(dim=1).float()
                cols.append(count_a * count_b)
        X = torch.stack(cols, dim=1)
        return X.numpy()


def _extract_kb_atoms_rich(constraints, vocab: "KBAtomVocab"):
    """Walks compiler.py's Lark AST (Pred/BinOp/_hoist_quantifiers_unique)
    to build the ordered atom-spec list KBAtomVocab.transform consumes. See
    KBAtomVocab's docstring for the atom kinds and why each is needed."""
    from lark import Lark, Tree
    from compiler import grammar as _grammar, ASTMaker, Pred, BinOp, _hoist_quantifiers_unique

    parser = Lark(_grammar, parser="lalr", transformer=ASTMaker())
    cvm = vocab.category_value_map
    seen, atoms = set(), []

    def add(atom):
        if atom not in seen:
            seen.add(atom)
            atoms.append(atom)

    def _collect_preds(node, out):
        if isinstance(node, Tree):
            if node.children:
                _collect_preds(node.children[0], out)
            return
        if isinstance(node, Pred):
            out.append(node)
            return
        if isinstance(node, BinOp):
            _collect_preds(node.left, out)
            _collect_preds(node.right, out)
            return

    for constraint_str in constraints:
        ast_root = parser.parse(constraint_str)
        _, body = _hoist_quantifiers_unique(ast_root)
        preds = []
        _collect_preds(body, preds)

        by_var = {}
        for p in preds:
            if len(p.vars) == 1:
                by_var.setdefault(p.vars[0], []).append(p)
        label_strs_by_var = {
            v: [p.const for p in ps if p.name == "label"] for v, ps in by_var.items()
        }

        for v, ps in by_var.items():
            label_strs = label_strs_by_var.get(v, [])
            non_label_preds = [
                p for p in ps if p.name != "label" and p.name in vocab.attributes
            ]
            if label_strs:
                for p in non_label_preds:
                    if p.const not in cvm.get(p.name, {}):
                        continue
                    attr_idx = vocab.attributes.index(p.name)
                    val_idx = cvm[p.name][p.const]
                    for label_str in label_strs:
                        if label_str in cvm["label"]:
                            add(("unary", attr_idx, val_idx, cvm["label"][label_str]))
                if not non_label_preds:
                    # pure "label(x) = X", nothing else asserted about x
                    for label_str in label_strs:
                        if label_str in cvm["label"]:
                            add(("label_only", cvm["label"][label_str]))
            else:
                # attribute(s) asserted about x, but no label(x)=... anywhere
                for p in non_label_preds:
                    if p.const not in cvm.get(p.name, {}):
                        continue
                    attr_idx = vocab.attributes.index(p.name)
                    val_idx = cvm[p.name][p.const]
                    add(("unary_marginal", attr_idx, val_idx))

        has_relation_pred = False
        for p in preds:
            if len(p.vars) == 2 and p.name in vocab.relations:
                if p.const not in cvm.get(p.name, {}):
                    continue
                has_relation_pred = True
                rel_idx = vocab.relations.index(p.name)
                val_idx = cvm[p.name][p.const]
                x, y = p.vars
                for lx_str in label_strs_by_var.get(x, []):
                    if lx_str not in cvm["label"]:
                        continue
                    lx = cvm["label"][lx_str]
                    for ly_str in label_strs_by_var.get(y, []):
                        if ly_str not in cvm["label"]:
                            continue
                        add(("binary", rel_idx, val_idx, lx, cvm["label"][ly_str]))

        if not has_relation_pred:
            # implicit (non-relational) co-occurrence: two different
            # label-bearing vars conjoined in the same constraint, e.g.
            # "exists x exists y label(x)=A and label(y)=B" -- rival10's
            # expert KB uses this form exclusively for all its "relational"
            # rules.
            label_vars = [v for v, strs in label_strs_by_var.items() if strs]
            for i in range(len(label_vars)):
                for j in range(i + 1, len(label_vars)):
                    va, vb = label_vars[i], label_vars[j]
                    for la_str in label_strs_by_var[va]:
                        if la_str not in cvm["label"]:
                            continue
                        la = cvm["label"][la_str]
                        for lb_str in label_strs_by_var[vb]:
                            if lb_str not in cvm["label"]:
                                continue
                            lb = cvm["label"][lb_str]
                            lo, hi = min(la, lb), max(la, lb)
                            add(("cooccur", lo, hi))

    return atoms


def build_graph_knn_detector_kb_restricted(
    cfg, train_graph, category_value_map, constraints, k: int = 5, name="GraphKNN (KB-atoms)"
) -> GraphKNNDetector:
    """Fairness control: KB authoring/evolution is itself an implicit atom
    selection (a KB's rules only ever reference a handful of atoms out of
    the full space ``build_graph_knn_detector`` uses) -- so an unrestricted
    GraphKNN sees strictly more information than any single KB's rules ever
    use, which conflates "logic vs. statistics" with
    "statistics-with-everything vs. logic-with-a-hand-picked-subset". This
    restricts GraphKNN's vocabulary to exactly the atoms ``constraints``
    references (via ``KBAtomVocab``), holding atom selection fixed at what
    the KB chose, to isolate whether the *logical form* still adds value.
    """
    vocab = KBAtomVocab(cfg, category_value_map).fit_from_constraints(constraints)
    X_train = vocab.transform(train_graph.graph, train_graph.present)
    Xn_train = X_train / np.clip(np.linalg.norm(X_train, axis=1, keepdims=True), 1e-12, None)
    k_eff = min(k, Xn_train.shape[0])
    nn_index = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Xn_train)
    log.info(
        f"{name}: vocab dim={vocab.dim} (from {len(constraints)} constraints), k={k_eff}"
    )
    return GraphKNNDetector(vocab, nn_index, k_eff, name=name)


class MLNFeatureVocab:
    """n(x): the MLN's own per-constraint satisfaction-COUNT feature vector
    -- lossless by construction, since ``mln.constraints`` are exactly the
    compiled callables ``MLN.score()`` itself uses
    (``E(x) = sum_i w_i * n(x)[i]``, see mln.py). Unlike ``AtomVocab``/
    ``KBAtomVocab`` (both hand-rolled reconstructions of "what atoms the KB
    references" from constraint TEXT, found lossy for any constraint using
    forall/implication -- confirmed via a within-group MLN-score-variance
    diagnostic, 2026-09-19), this needs no parsing or reconstruction at all:
    each dimension is literally the grounded satisfaction count
    ``compile_constraint`` emits for one constraint (number of true
    groundings, e.g. how many objects satisfy an existential, or how many
    of the O=5 slots satisfy a universal's material-conditional form).

    Used for the "does the MLN's log-linear WEIGHTING add value beyond the
    selected logical FEATURES" control: compare SGR itself (weights fit via
    pseudo-likelihood) against a density model (kNN / empirical frequency)
    over this exact same n(x), fit independently on ID data. If density ~=
    SGR, the value is in which formulas were selected, not how they're
    weighted; if SGR wins, the weighting matters too.
    """

    def __init__(self, mln):
        self.mln = mln
        self.dim = len(mln.constraints)

    def transform(self, graph, present) -> np.ndarray:
        with torch.no_grad():
            cols = [f(graph, present).double() for f in self.mln.constraints]
            X = torch.cat(cols, dim=1)
        return X.cpu().numpy()


def build_graph_knn_detector_mln_features(
    cfg, train_graph, mln, k: int = 5, name="GraphKNN (MLN-features)"
) -> GraphKNNDetector:
    """kNN over the MLN's own lossless n(x) -- see MLNFeatureVocab."""
    vocab = MLNFeatureVocab(mln)
    X_train = vocab.transform(train_graph.graph, train_graph.present)
    Xn_train = X_train / np.clip(np.linalg.norm(X_train, axis=1, keepdims=True), 1e-12, None)
    k_eff = min(k, Xn_train.shape[0])
    nn_index = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Xn_train)
    log.info(f"{name}: dim={vocab.dim} (MLN's own constraint-count features), k={k_eff}")
    return GraphKNNDetector(vocab, nn_index, k_eff, name=name)


def build_atom_freq_detector_mln_features(
    cfg, train_graph, mln, alpha: float = 1.0, name="AtomFreq (MLN-features)"
) -> AtomFreqDetector:
    """Empirical-frequency density over the MLN's own lossless n(x) -- see
    MLNFeatureVocab and AtomFreqDetector (why frequency, not kNN, is the
    right density model for a handful of discrete dimensions)."""
    vocab = MLNFeatureVocab(mln)
    X_train = vocab.transform(train_graph.graph, train_graph.present)
    state_counts = {}
    for row in X_train:
        key = tuple(row.tolist())
        state_counts[key] = state_counts.get(key, 0.0) + 1.0
    log.info(
        f"{name}: dim={vocab.dim}, {len(state_counts)} distinct training states, alpha={alpha}"
    )
    return AtomFreqDetector(vocab, state_counts, X_train.shape[0], alpha, name=name)


def build_graph_knn_detector(
    cfg, train_graph, category_value_map, k: int = 5
) -> GraphKNNDetector:
    """Fits an ``AtomVocab`` + kNN reference index on ID-training data.
    Generic across datasets, see ``AtomVocab``/``build_object_frequency_detector``.
    """
    vocab = AtomVocab(cfg, category_value_map).fit(train_graph)
    X_train = vocab.transform(train_graph.graph, train_graph.present)
    Xn_train = X_train / np.clip(np.linalg.norm(X_train, axis=1, keepdims=True), 1e-12, None)
    k_eff = min(k, Xn_train.shape[0])
    nn_index = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Xn_train)
    log.info(
        f"GraphKNN: vocab dim={vocab.dim} (unary={vocab.n_unary_atoms} "
        f"binary={vocab.n_binary_atoms}), k={k_eff}, train OOV rate={vocab.oov_rate_:.4%}"
    )
    return GraphKNNDetector(vocab, nn_index, k_eff)


class MLNGCombinedDetector(Detector):
    """
    Base class for detectors that combine MLN probabilities with another OOD score (like ViM, DICE, etc.)
    and apply a genextreme calibration on the second OOD score.
    """

    def __init__(
        self,
        name,
        mln,
        second_detector_predict_func,
        dist="genextreme",
        fusion="multiplicative",
    ):
        super().__init__(name)
        self.mln = mln
        self.second_predict = second_detector_predict_func
        self.params = None
        self.dist_name = dist
        self.dist = getattr(scipy.stats, dist)
        self.fusion = fusion
        self.mln_params = None

    def fit_params(self, scores_val):
        scores_val = scores_val.detach().cpu()
        self.params = self.dist.fit(scores_val)
        res = cramervonmises(scores_val, self.dist_name, self.params)
        log.info(
            f"Fitting {str(self.__class__).split('.')[-1][:-2]} p={res.pvalue:.5f}"
        )

    def fit_mln_params(self, cfg, graph_tensor, present_tensor):
        scores = (
            self.mln.score(graph_tensor.to(cfg.device), present_tensor.to(cfg.device))
            .detach()
            .cpu()
            .squeeze()
        )
        mln_scores = -scores
        self.mln_params = self.dist.fit(mln_scores)
        res = cramervonmises(mln_scores, self.dist_name, self.mln_params)
        log.info(f"Fitting MLN dist for {self.name}: p={res.pvalue:.5f}")

    @torch.no_grad()
    def predict(self, cfg, logit_data, graph_tensor, present_data):

        mln_p = (
            self.mln.score(graph_tensor.to(cfg.device), present_data.to(cfg.device))
            .cpu()
            .squeeze()
        )
        second_scores = self.second_predict(cfg, logit_data)

        log.debug(f"Base model score shape: {second_scores.shape}")
        log.debug(f"Graph model score shape: {mln_p.shape}")

        if self.dist:
            second_ood = 1.0 - self.dist.sf(second_scores, *self.params)
        else:
            second_ood = second_scores

        second_ood = torch.as_tensor(second_ood, dtype=torch.float32)
        mln_ood = torch.as_tensor(
            1.0 - self.dist.sf((-mln_p).numpy(), *self.mln_params), dtype=torch.float32
        )

        if self.fusion == "additive":
            return mln_ood + second_ood
        if self.fusion == "min":
            return torch.minimum(mln_ood, second_ood)
        if self.fusion == "max":
            return torch.maximum(mln_ood, second_ood)
        if self.fusion == "multiplicative":
            return mln_ood * second_ood

        raise ValueError(f"Unknown fusion: {self.fusion}")

    @torch.no_grad()
    def evaluate(
        self,
        cfg,
        id_data: Dict,
        graph_in_data,
        present_id_data,
        ood_data: Dict,
        graph_ood_data,
        present_ood_data,
        dataset_name: str = None,
        seed=None,
    ) -> OODMetrics:

        # log.debug(f"Evaluating {self.name}")
        metrics = OODMetrics()

        log.debug(f"{graph_in_data.shape=} {present_id_data.shape=}")
        scores_id_raw = self.predict(cfg, id_data, graph_in_data, present_id_data).squeeze()
        scores_ood_raw = self.predict(
            cfg, ood_data, graph_ood_data, present_ood_data
        ).squeeze()

        # torchmetrics' binary_auroc auto-applies sigmoid to any score outside
        # [0,1] (documented behaviour), which saturates to exactly 0/1 in
        # float32 for |x| gtrsim 20 -- silently collapsing AUROC to ~0.5 for
        # any detector whose raw score magnitude is large (e.g. multiplicative
        # fusion scores involving exp(mln_score) can grow large). Min-max
        # normalizing into [0,1] (shift AND scale) keeps the same rank order
        # while *guaranteeing* sigmoid is never auto-applied -- scale-only
        # (divide by range, no shift) is NOT sufficient: scores tightly
        # clustered far from zero still land at a huge magnitude after
        # dividing by their tiny range, re-triggering the same collapse
        # (confirmed empirically on NECO's CUB-200 scores). Normalization
        # only feeds the metrics computation -- the .pt dump keeps the true,
        # un-normalized fused scores (self.predict()'s raw output).
        scores_min = torch.cat([scores_id_raw, scores_ood_raw]).min().item()
        scores_max = torch.cat([scores_id_raw, scores_ood_raw]).max().item()

        if scores_max != scores_min:
            factor = 1 / (scores_max - scores_min)
            scores_id = (scores_id_raw - scores_min) * factor
            scores_ood = (scores_ood_raw - scores_min) * factor
        else:
            scores_id = scores_id_raw
            scores_ood = scores_ood_raw

        metrics.update(scores_id, torch.ones(scores_id.shape[0], device=scores_id.device))
        metrics.update(scores_ood, -torch.ones(scores_ood.shape[0], device=scores_ood.device))

        if dataset_name:
            torch.save(
                {
                    "ID": scores_id_raw,
                    "OOD": scores_ood_raw,
                },
                join(
                    get_output_dir(),
                    scores_filename(dataset_name, self.name, seed),
                ),
            )

        return metrics


class MLNGViMDetector(MLNGCombinedDetector):
    def __init__(
        self,
        mln,
        vim_detector: ViMDetector,
        name="SGR+ViM",
        attribute="label",
        **kwargs,
    ):
        super().__init__(name, mln, self._predict_vim, **kwargs)
        self.vim_detector = vim_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data, fitting_graph=None):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.vim_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)
        if fitting_graph is not None:
            self.fit_mln_params(cfg, fitting_graph.graph, fitting_graph.present)

    def _predict_vim(self, cfg, in_data_raw):
        log.debug(f"Vim Features: {in_data_raw[f'{self.attribute}-features'].shape=}")

        return self.vim_detector.detector.predict_features(
            in_data_raw[f"{self.attribute}-features"].to(cfg.device)
        ).cpu()


class MLNGWeightedViMDetector(MLNGViMDetector):
    """SGR+ViM with fusion weights tuned on held-out data: the two calibrated scores
    (the same per-detector calibration as every other fusion rule) are combined as
      weighted-interp: a * sgr + (1 - a) * vim,   a in {0, 0.01, ..., 1}
      weighted-free:   u * sgr + v * vim,         (u, v) in {-1, -0.9, ..., 1}^2 \\ (0, 0)
    and the weights maximise AUROC of the ID fitting split (the one the calibration and
    the KB search validate on) against Textures. Only the direction of (u, v) matters for
    AUROC; the free grid also allows a negative weight, i.e. flipping a component.
    Ties go to the first grid point; the chosen weights are logged and kept in
    self.weights."""

    def __init__(self, mln, vim_detector, holdout, name="SGR+ViM (weighted)", **kwargs):
        super().__init__(mln, vim_detector, name=name, **kwargs)
        self.holdout = holdout  # (prepped Textures neural reps, Textures SceneGraph)
        self.weights = None

    @torch.no_grad()
    def _components(self, cfg, neural, graph, present):
        mln_p = self.mln.score(graph.to(cfg.device), present.to(cfg.device)).cpu().squeeze()
        second = self.second_predict(cfg, neural)
        s = torch.as_tensor(1.0 - self.dist.sf((-mln_p).numpy(), *self.mln_params), dtype=torch.float64)
        v = torch.as_tensor(1.0 - self.dist.sf(second, *self.params), dtype=torch.float64)
        return s, v

    def fit(self, cfg, fitting_data, fitting_graph=None):
        super().fit(cfg, fitting_data, fitting_graph)
        tex_neural, tex_graph = self.holdout
        s_id, v_id = self._components(cfg, fitting_data, fitting_graph.graph, fitting_graph.present)
        s_ood, v_ood = self._components(cfg, tex_neural, tex_graph.graph, tex_graph.present)
        self.weights = tune_fusion_weights(cfg, self.name, self.fusion, s_id, v_id, s_ood, v_ood)

    @torch.no_grad()
    def predict(self, cfg, logit_data, graph_tensor, present_data):
        s, v = self._components(cfg, logit_data, graph_tensor, present_data)
        u, w = self.weights
        return (u * s + w * v).float()


def tune_fusion_weights(cfg, name, fusion, s_id, v_id, s_ood, v_ood):
    """Grid search of the fusion weights (first, second) on held-out data (ID label 0, OOD 1),
    see MLNGWeightedViMDetector. Returns the first grid point of maximal AUROC."""
    S = torch.cat([s_id, s_ood]).to(cfg.device)
    V = torch.cat([v_id, v_ood]).to(cfg.device)
    y = torch.cat([torch.zeros(len(s_id)), torch.ones(len(s_ood))]).long().to(cfg.device)
    if fusion == "weighted-interp":
        grid = [(a / 100, 1 - a / 100) for a in range(101)]
    elif fusion == "weighted-free":
        g = [i / 10 for i in range(-10, 11)]
        grid = [(u, v) for u in g for v in g if (u, v) != (0, 0)]
    else:
        raise ValueError(f"Unknown fusion: {fusion}")
    aurocs = [binary_auroc(u * S + v * V, y).item() for u, v in grid]
    best = int(np.argmax(aurocs))
    log.info(f"{name}: weights (sgr, vim) = {grid[best]}, holdout AUROC {aurocs[best]:.5f} "
             f"(sgr only {binary_auroc(S, y).item():.5f}, vim only {binary_auroc(V, y).item():.5f})")
    return grid[best]


class WeightedFusionDetector(MLNGCombinedDetector):
    """Weighted fusion on top of an existing (fitted) fused detector `base`: the same two
    calibrated components base fuses (its "mln" role -- SGR, GraphKNN, AtomFreq, ... -- and its
    second detector), combined as a * first + (1 - a) * second with a tuned on held-out data
    exactly as in MLNGWeightedViMDetector. Lets every SGR+X and every control+ViM get tuned
    weights without a bespoke class per detector. The log line keeps the "(sgr, vim)" wording of
    MLNGWeightedViMDetector; read it as (first, second)."""

    def __init__(self, base: MLNGCombinedDetector, holdout, fusion="weighted-interp"):
        stem = re.sub(r" \((multiplicative|additive|min|max)\)$", "", base.name)
        super().__init__(f"{stem} ({fusion})", base.mln, base.second_predict,
                         dist=base.dist_name, fusion=fusion)
        self.base = base
        self.holdout = holdout  # (prepped Textures neural reps, Textures SceneGraph)
        self.weights = None

    @torch.no_grad()
    def _components(self, cfg, neural, graph, present):
        b = self.base
        first = b.mln.score(graph.to(cfg.device), present.to(cfg.device)).cpu().squeeze()
        second = torch.as_tensor(b.second_predict(cfg, neural)).cpu()
        s = torch.as_tensor(1.0 - b.dist.sf((-first).numpy(), *b.mln_params), dtype=torch.float64)
        v = torch.as_tensor(1.0 - b.dist.sf(second.numpy(), *b.params), dtype=torch.float64)
        return s, v

    def fit(self, cfg, fitting_data, fitting_graph=None):
        if self.base.params is None or self.base.mln_params is None:
            self.base.fit(cfg, fitting_data, fitting_graph)
        tex_neural, tex_graph = self.holdout
        s_id, v_id = self._components(cfg, fitting_data, fitting_graph.graph, fitting_graph.present)
        s_ood, v_ood = self._components(cfg, tex_neural, tex_graph.graph, tex_graph.present)
        self.weights = tune_fusion_weights(cfg, self.name, self.fusion, s_id, v_id, s_ood, v_ood)

    @torch.no_grad()
    def predict(self, cfg, logit_data, graph_tensor, present_data):
        s, v = self._components(cfg, logit_data, graph_tensor, present_data)
        u, w = self.weights
        return (u * s + w * v).float()


class MLNGSHEDetector(MLNGCombinedDetector):
    def __init__(
        self,
        mln,
        she_detector: SHEDetector,
        name="SGR+SHE",
        attribute="label",
        **kwargs,
    ):
        super().__init__(name, mln, self._predict_she, **kwargs)
        self.she_detector = she_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data, fitting_graph=None):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.she_detector.detector,
            fitting_data[f"{self.attribute}-features"].float(),
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)
        if fitting_graph is not None:
            self.fit_mln_params(cfg, fitting_graph.graph, fitting_graph.present)

    def _predict_she(self, cfg, in_data_raw):
        return self.she_detector.detector.predict_features(
            in_data_raw[f"{self.attribute}-features"].to(cfg.device).float()
        ).cpu()


class MLNGMahaDetector(MLNGCombinedDetector):
    def __init__(
        self,
        mln,
        maha_detector: MahalanobisDetector,
        name="SGR+Mahalanobis",
        attribute="label",
        **kwargs,
    ):
        super().__init__(name, mln, self._predict_maha, **kwargs)
        self.maha_detector = maha_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data, fitting_graph=None):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.maha_detector.detector,
            fitting_data[f"{self.attribute}-features"].float(),
            128,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)
        if fitting_graph is not None:
            self.fit_mln_params(cfg, fitting_graph.graph, fitting_graph.present)

    def _predict_maha(self, cfg, in_data_raw):
        return batch_predict_features(
            self.maha_detector.detector,
            in_data_raw[f"{self.attribute}-features"].float(),
            128,
            cfg.device,
        ).cpu()


class MLNGKLMatchingDetector(MLNGCombinedDetector):
    def __init__(
        self,
        mln,
        klm_detector: KLMatchingDetector,
        name="SGR+KLMatching",
        attribute="label",
        **kwargs,
    ):
        super().__init__(name, mln, self._predict_klm, **kwargs)
        self.klm_detector = klm_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data, fitting_graph=None):
        log.info(f"Fitting {self.name}")
        logits = fitting_data[f"{self.attribute}-logits"].float()
        labels = logits.argmax(dim=1)
        self.klm_detector.detector.fit_logits(logits, labels)

        scores_val = self.klm_detector.detector.predict_logits(logits).cpu()
        self.fit_params(scores_val)
        if self.fusion != "multiplicative" and fitting_graph is not None:
            self.fit_mln_params(cfg, fitting_graph.graph, fitting_graph.present)

    def _predict_klm(self, cfg, in_data_raw):
        logits = in_data_raw[f"{self.attribute}-logits"].float()
        return self.klm_detector.detector.predict_logits(logits).cpu()


class MLNGFusionDetector(MLNGCombinedDetector):
    """Generic MLN + arbitrary secondary-detector fusion. Wraps any existing
    standalone Detector that already implements .predict(cfg, data), instead
    of needing a bespoke MLNG<X>Detector subclass per baseline (the pattern
    MLNGViMDetector/MLNGSHEDetector/MLNGMahaDetector/MLNGKLMatchingDetector
    each hand-roll above). The wrapped detector must already have been
    .fit() elsewhere in the same detectors list -- standard convention in
    this pipeline: the standalone entry runs first in the list and shares
    the same object, so by the time this wrapper's own .fit() runs, calling
    .predict() on it already reflects a fitted detector.
    """

    def __init__(self, mln, detector, name=None, **kwargs):
        super().__init__(name or f"SGR+{detector.name}", mln, self._predict, **kwargs)
        self.detector = detector

    def fit(self, cfg, fitting_data, fitting_graph=None):
        log.info(f"Fitting {self.name}")
        scores_val = torch.as_tensor(self.detector.predict(cfg, fitting_data)).float().cpu()
        self.fit_params(scores_val)
        if fitting_graph is not None:
            self.fit_mln_params(cfg, fitting_graph.graph, fitting_graph.present)

    def _predict(self, cfg, data):
        return torch.as_tensor(self.detector.predict(cfg, data)).float().cpu()
