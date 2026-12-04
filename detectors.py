import logging
from os.path import join
from typing import Dict

import pytorch_ood.api
import torch
from pytorch_ood.detector import (
    MaxSoftmax,
    Entropy,
    EnergyBased,
    Mahalanobis,
    ViM,
    DICE,
    SHE,
    ReAct,
    NCI,
    KLMatching,
    KNN,
    GEN,
    fDBD,
)
from pytorch_ood.utils import OODMetrics
from scipy.stats import genextreme, cramervonmises
from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader
import scipy

from shared import get_output_dir, scores_filename

log = logging.getLogger(__name__)


class Detector:
    def __init__(self, name):
        self.name = name

    def fit(self, cfg, fitting_data) -> None:
        pass

    def predict(self, cfg, in_data_raw) -> Tensor:
        # Should return a tensor of scores (higher = more likely OOD)
        raise NotImplementedError()

    def __repr__(self):
        return self.name

    @torch.no_grad()
    def evaluate(
        self, cfg, id_data: Dict, ood_data: Dict, dataset_name: str = None, seed=None
    ) -> OODMetrics:
        """ """
        # log.debug(f"Evaluating {self.name}")
        metrics = OODMetrics()
        scores_id_raw = self.predict(cfg, id_data).squeeze()
        scores_ood_raw = self.predict(cfg, ood_data).squeeze()

        # torchmetrics' binary_auroc auto-applies sigmoid to any score outside
        # [0,1] (documented behaviour: "if preds has values outside [0,1]
        # range we consider the input to be logits and will auto apply
        # sigmoid"). float32 sigmoid saturates to exactly 0/1 for |x| gtrsim 20,
        # which silently collapses AUROC to ~0.5 for detectors whose raw score
        # magnitude is large (e.g. SHE's unnormalized feature-pattern inner
        # products, in the hundreds) -- confirmed via a real reproduction
        # (torchmetrics 0.50 vs sklearn 0.96 on identical scores/labels).
        # Min-max normalizing into [0,1] (shift AND scale, not just scale)
        # keeps the same rank order (so AUROC/FPR95/etc. are unaffected) while
        # *guaranteeing* torchmetrics never auto-applies sigmoid at all --
        # scale-only (divide by range, no shift) is NOT sufficient: scores
        # that are tightly clustered far from zero (e.g. NECO's ratios, all
        # within [-1, -0.99]) still land at a huge magnitude after dividing by
        # their tiny range, re-triggering the exact same saturation collapse
        # (confirmed: 3/5 CUB-200 OOD sets silently collapsed to exactly 0.5
        # AUROC under the scale-only version of this fix).
        # NOTE: normalization is only applied to the metrics.update() calls
        # below -- the .pt dump always keeps the true, un-normalized raw
        # scores (scores_id_raw/scores_ood_raw), so downstream re-analysis of
        # the saved scores isn't stuck with a run-relative [0,1] rescale.
        scores_min = torch.cat([scores_id_raw, scores_ood_raw]).min().item()
        scores_max = torch.cat([scores_id_raw, scores_ood_raw]).max().item()

        if scores_max != scores_min:
            factor = 1 / (scores_max - scores_min)
            scores_id = (scores_id_raw - scores_min) * factor
            scores_ood = (scores_ood_raw - scores_min) * factor
        else:
            scores_id = scores_id_raw
            scores_ood = scores_ood_raw

        metrics.update(scores_id.float(), torch.ones(scores_id.shape[0]))
        metrics.update(scores_ood.float(), -torch.ones(scores_ood.shape[0]))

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


@torch.no_grad()
def batch_predict_features(
    detector: pytorch_ood.api.Detector, features, batch_size, device
):
    dataset = TensorDataset(features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_predictions = []
    for batch in dataloader:
        batch_features = batch[0].to(device).float()
        # log.info(f"Batch size {batch_features.shape[0]}, device {batch_features.device}, precision {batch_features.dtype}")
        predictions = detector.predict_features(batch_features)
        all_predictions.append(predictions)

    return torch.cat(all_predictions, dim=0).cpu()


class MSPDetector(Detector):
    def __init__(self, attribute="label"):
        super().__init__("MSP")
        self.detector = MaxSoftmax(model=None)
        self.attribute = attribute

    def predict(self, cfg, data):
        return self.detector.score(data[f"{self.attribute}-logits"])


class EntropyDetector(Detector):
    def __init__(self, attribute="label"):
        super().__init__("Entropy")
        self.detector = Entropy(model=None)
        self.attribute = attribute

    def predict(self, cfg, data):
        return self.detector.score(data[f"{self.attribute}-logits"])


class EBODetector(Detector):
    def __init__(self, attribute="label"):
        super().__init__("EBO")
        self.detector = EnergyBased(model=None)
        self.attribute = attribute

    def predict(self, cfg, data):
        return self.detector.score(data[f"{self.attribute}-logits"])


class KLMatchingDetector(Detector):
    def __init__(self, attribute="label"):
        super().__init__("KLMatching")
        self.detector = KLMatching(model=None)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")
        logits = fitting_data[f"{self.attribute}-logits"].float()
        # Pass argmax of training logits as labels so every class the model
        # will predict at test time has a fitted typical posterior.
        labels = logits.argmax(dim=1)
        self.detector.fit_logits(logits, labels)

    def predict(self, cfg, data):
        logits = data[f"{self.attribute}-logits"].float()
        return self.detector.predict_logits(logits)


class MahalanobisDetector(Detector):
    def __init__(self, attribute="label", target_att_index=0):
        super().__init__("Mahalanobis")
        self.detector = Mahalanobis(encoder=None)
        self.attribute = attribute
        self.target_att_index = target_att_index

    def fit(self, cfg, data):
        # log.info(
        #     f"Fitting {self.name} on {self.attribute} with {data[f'{self.attribute}-features'].shape}"
        # )
        log.info(f"Mahalanobis Classes: {len(data['labels'].unique().tolist())}")

        # Fit on cfg.device so the fitted means/precision live on the same
        # device that predict_features moves inputs to (pytorch_ood's
        # Mahalanobis does not relocate its buffers at predict time).
        self.detector.fit_features(
            data[f"{self.attribute}-features"].to(cfg.device).float(),
            data["labels"][:, self.target_att_index].to(cfg.device),
        )

    def predict(self, cfg, data):
        return batch_predict_features(
            self.detector, data[f"{self.attribute}-features"], 1024, cfg.device
        )


def _logit_score_energy(logits):
    return torch.logsumexp(logits, dim=1)


def _logit_score_msp(logits):
    return torch.softmax(logits, dim=1).max(dim=1).values


def _logit_score_maxlogit(logits):
    return logits.max(dim=1).values


def _logit_score_gen(logits, gamma=0.1):
    M = max(10, logits.shape[-1] // 10)
    smax = torch.softmax(logits, dim=1)
    probs_sorted = torch.sort(smax, dim=1).values[:, -M:]
    scores = torch.sum(probs_sorted**gamma * (1 - probs_sorted) ** gamma, dim=1)
    return 1 / scores.clamp(min=1e-12)


_LOGIT_SCORES = {
    "energy": _logit_score_energy,
    "msp": _logit_score_msp,
    "maxlogit": _logit_score_maxlogit,
    "gen": _logit_score_gen,
}


class CARefDetector(Detector):
    """CARef (Ling et al., precursor to CADRef, CVPR 2025): relative-feature
    OOD detector. For each class, computes the mean penultimate-layer
    feature over ID *training* images the classifier itself predicts as that
    class (grouped by predicted class, not ground truth -- same reference
    frame is used at fit- and predict-time). Score is the L1 deviation of a
    test feature from its own predicted class's mean, normalized by the
    feature's own L1 norm.

    Reference: https://github.com/LingAndZero/CADRef (ood_methods/CARef.py).
    No fine-tuning, no auxiliary OOD data -- purely post-hoc on the already-
    cached features/logits, like ViM/Mahalanobis/NECO.
    """

    def __init__(self, attribute="label", name="CARef"):
        super().__init__(name)
        self.attribute = attribute
        self.class_mean = None

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")
        feats = fitting_data[f"{self.attribute}-features"].float().cpu()
        logits = fitting_data[f"{self.attribute}-logits"].float().cpu()
        pred = logits.argmax(dim=1)
        n_classes = logits.shape[1]
        overall_mean = feats.mean(dim=0)
        means = []
        for c in range(n_classes):
            sel = feats[pred == c]
            means.append(sel.mean(dim=0) if len(sel) > 0 else overall_mean)
        self.class_mean = torch.stack(means)

    def predict(self, cfg, data):
        feats = data[f"{self.attribute}-features"].float().cpu()
        logits = data[f"{self.attribute}-logits"].float().cpu()
        pred = logits.argmax(dim=1)
        tm = self.class_mean[pred]
        feat_norm = feats.norm(dim=1, p=1).clamp(min=1e-12)
        return (tm - feats).norm(dim=1, p=1) / feat_norm  # higher = more OOD


class CADRefDetector(CARefDetector):
    """CADRef (Ling et al., CVPR 2025): decouples CARef's relative-feature
    deviation into class-weight-aligned ("excitatory") and opposed
    ("inhibitory") components using the sign of the classifier's own final-
    layer weights for the predicted class, each normalized by a logit-based
    confidence score (`logit_method`, one of energy/msp/maxlogit/gen -- the
    paper's own default is energy, kept here rather than re-tuned).

    Reference: https://github.com/LingAndZero/CADRef (ood_methods/CADRef.py).
    """

    def __init__(self, w, attribute="label", logit_method="energy", name="CADRef"):
        super().__init__(attribute=attribute, name=name)
        self.w = w.float().cpu()
        self.logit_method = logit_method.lower()
        self.global_mean_logit_score = None

    def fit(self, cfg, fitting_data):
        super().fit(cfg, fitting_data)
        logits = fitting_data[f"{self.attribute}-logits"].float().cpu()
        self.global_mean_logit_score = (
            _LOGIT_SCORES[self.logit_method](logits).mean().clamp(min=1e-12)
        )

    def predict(self, cfg, data):
        feats = data[f"{self.attribute}-features"].float().cpu()
        logits = data[f"{self.attribute}-logits"].float().cpu()
        pred = logits.argmax(dim=1)

        tm = self.class_mean[pred]
        dist = feats - tm
        sg = self.w[pred].sign()

        ep_dist = (dist * sg).clamp(min=0)
        en_dist = (dist * -sg).clamp(min=0)
        feat_norm = feats.norm(dim=1, p=1).clamp(min=1e-12)
        ep_error = ep_dist.norm(dim=1, p=1) / feat_norm
        en_error = en_dist.norm(dim=1, p=1) / feat_norm

        logit_score = _LOGIT_SCORES[self.logit_method](logits).clamp(min=1e-12)
        return ep_error / logit_score + en_error / self.global_mean_logit_score


class NECODetector(Detector):
    """
    Neural Collapse based OOD detector (Ammar et al., NECO: NEural Collapse
    Based Out-of-distribution detection, ICLR 2024).
    Reference implementation: https://gitlab.com/drti/neco (ood_methods.py:neco).

    Standardizes ID-train penultimate-layer features (zero mean, unit
    variance per dimension -- matches the reference's sklearn StandardScaler
    step, without which PCA is dominated by whichever raw feature dims
    happen to have the largest scale), fits a full-rank PCA basis on them,
    and scores test points by how much of their (standardized) feature norm
    falls inside the top-d principal subspace: ID features concentrate near
    this subspace under neural collapse, so a low projected/total norm ratio
    indicates OOD.

    `d` (the reference calls it `neco_dim`) is a tuned hyperparameter in the
    reference implementation, not derived from the feature geometry -- chosen
    per dataset via `scratch/<dataset>/hpo.py` (Textures-val grid search) and
    passed in fixed here.
    """

    def __init__(self, attribute="label", d=None):
        super().__init__("NECO")
        self.attribute = attribute
        self.d = d
        self.mean = None
        self.std = None
        self.components = None  # full Vh basis, (P, P); truncated at self.d in predict

    def _standardize(self, feats):
        return (feats - self.mean) / self.std

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")
        feats = fitting_data[f"{self.attribute}-features"].float().cpu()
        self.mean = feats.mean(dim=0, keepdim=True)
        self.std = feats.std(dim=0, keepdim=True).clamp(min=1e-8)

        centered = self._standardize(feats)
        _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        self.components = Vh.T  # (P, P)

        self.d = self.components.shape[1] if self.d is None else min(self.d, self.components.shape[1])
        log.info(f"{self.name}: retaining {self.d}/{self.components.shape[1]} principal components")

    def predict(self, cfg, data):
        feats = data[f"{self.attribute}-features"].float().cpu()
        centered = self._standardize(feats)
        proj = centered @ self.components[:, : self.d]
        ratio = proj.norm(dim=1) / centered.norm(dim=1).clamp(min=1e-12)
        return -ratio  # higher = more OOD-like (matches this project's Detector convention)


class MCMDetector(Detector):
    """
    Maximum Concept Matching (Ming et al., NeurIPS 2022) using a fixed CLIP
    encoder. Zero-shot: no fitting on ID data required. Operates on
    precomputed 'clip-features' and a fixed set of class text embeddings.
    """

    def __init__(self, text_embeddings, temperature=100.0):
        super().__init__("MCM")
        from pytorch_ood.detector import MCM

        self.detector = MCM(
            encoder=None, text_embeddings=text_embeddings, temperature=temperature
        )

    def predict(self, cfg, data):
        return batch_predict_features(
            self.detector, data["clip-features"], 1024, cfg.device
        )


class ViMDetector(Detector):
    def __init__(self, w, b, attribute="label", target_att_index=0, d=64):
        super().__init__("ViM")
        self.detector = ViM(encoder=None, d=d, w=w, b=b)
        self.attribute = attribute
        self.target_att_index = target_att_index

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")
        self.detector.fit_features(
            fitting_data[f"{self.attribute}-features"],
            fitting_data["labels"][:, self.target_att_index],
        )

    def predict(self, cfg, data):
        predictions = self.detector.predict_features(
            data[f"{self.attribute}-features"].to(cfg.device)
        )
        return predictions


from torch import nn

class NCIDetector(Detector):
    def __init__(self, head,  alpha=0.0, attribute="label"):
        super().__init__("NCI")
        self.detector = NCI(encoder=None, head=head, alpha=alpha)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")
        self.detector.fit_features(
            fitting_data[f"{self.attribute}-features"]
        )

    def predict(self, cfg, data):
        predictions = self.detector.predict_features(
            data[f"{self.attribute}-features"].to(cfg.device)
        )
        return predictions


class DICEDetector(Detector):
    def __init__(self, w, b, attribute="label", target_att_index=0, p=90):
        super().__init__("DICE")
        # NOTE: `p` is a percentile in [0, 100] (pytorch_ood's DICE takes the
        # p-th percentile of per-class weight contributions as its masking
        # threshold) -- a previous default of p=0.25 was on the wrong scale
        # (effectively the 0.0025 quantile, masking almost nothing), which is
        # why DICE tracked plain EBO almost exactly in every reported table.
        self.detector = DICE(encoder=None, w=w, b=b, p=p)
        # self.params = None
        self.attribute = attribute
        self.target_att_index = target_att_index

    def fit(self, cfg, data):
        log.info(f"Fitting {self.name}")
        self.detector.fit_features(
            data[f"{self.attribute}-features"],
            data["labels"][:, self.target_att_index],
        )
        # scores_val = self.detector.predict_features(data[f"{self.attribute}-features"])
        # self.params = genextreme.fit(scores_val.cpu())

    def predict(self, cfg, data):
        predictions = batch_predict_features(
            self.detector, data[f"{self.attribute}-features"], 1024, cfg.device
        )
        return predictions


class SHEDetector(Detector):
    def __init__(self, head, attribute="label", target_att_index=0):
        super().__init__("SHE")
        self.detector = SHE(encoder=None, head=head)
        # self.params = None
        self.attribute = attribute
        self.target_att_index = target_att_index

    def fit(self, cfg, data):
        # log.info(
        #     f"Fitting {self.name} on classes: {data['labels'][:, self.target_att_index].unique()} with {data['labels'].shape=}"
        # )
        self.detector.fit_features(
            data[f"{self.attribute}-features"].float(),
            data["labels"][:, self.target_att_index],
        )

    def predict(self, cfg, data):
        predictions = batch_predict_features(
            self.detector, data[f"{self.attribute}-features"], 1024, cfg.device
        )
        return predictions


class KNNDetector(Detector):
    """Deep Nearest Neighbors (Sun et al., 2022). Distance to the k-th
    nearest ID-train neighbor in feature space; higher = more OOD-like."""

    def __init__(self, attribute="label", k=50):
        super().__init__("KNN")
        self.detector = KNN(encoder=None, k=k)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        feats = fitting_data[f"{self.attribute}-features"].float()
        self.detector.fit_features(feats, torch.ones(feats.shape[0]))

    def predict(self, cfg, data):
        return batch_predict_features(
            self.detector, data[f"{self.attribute}-features"], 1024, cfg.device
        )


class FDBDDetector(Detector):
    """Fast Decision Boundary Distance (Liu et al., 2024). Closed-form
    distance from a sample's features to the classifier's decision
    boundaries, normalized by distance to the ID-train feature mean."""

    def __init__(self, head, attribute="label"):
        super().__init__("fDBD")
        self.detector = fDBD(encoder=None, head=head)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        feats = fitting_data[f"{self.attribute}-features"].float().to(cfg.device)
        self.detector.fit_features(feats)

    def predict(self, cfg, data):
        return batch_predict_features(
            self.detector, data[f"{self.attribute}-features"], 1024, cfg.device
        )


class GENDetector(Detector):
    """Generalized ENtropy score (Liu et al., CVPR 2023). Power-transformed
    softmax score; logits-only, no fitting required."""

    def __init__(self, attribute="label", gamma=0.1, M=None):
        super().__init__("GEN")
        self.detector = GEN(model=None, gamma=gamma, M=M)
        self.attribute = attribute

    def predict(self, cfg, data):
        logits = data[f"{self.attribute}-logits"].float()
        return self.detector.predict_logits(logits)


class ReActDetector(Detector):
    def __init__(self, head, attribute="label"):
        super().__init__("ReAct")
        self.detector = ReAct(backbone=None, head=head)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        feats = fitting_data[f"{self.attribute}-features"].float().cpu()
        self.detector.fit_feature_maps(feats, torch.ones(feats.shape[0]))

    def predict(self, cfg, data):
        feats = data[f"{self.attribute}-features"].float().to(cfg.device)
        return self.detector.predict_feature_maps(feats).cpu()


class MLNDetector(Detector):
    def __init__(self, mln, name="MLN", attributes=None):
        super().__init__(name)
        if attributes is None:
            attributes = ["label", "color", "shape", "oe"]
        self.attributes = attributes

        self.mln = mln

    def predict(self, cfg, data):
        predictions = get_predictions(data, self.attributes)
        scores = self.mln.energy(predictions.to(cfg.device)).cpu()
        return -scores


class EnsembleDetector(Detector):
    def __init__(self, attributes=None):
        super().__init__("Ensemble")
        if attributes is None:
            attributes = ["label", "color", "shape"]
        self.attributes = attributes

    def predict(self, cfg, in_data_raw):
        score = ensemble_score(in_data_raw, self.attributes)
        return score


class LogicDetector(Detector):
    def __init__(self, constraints, name="Logic", attributes=None):
        super().__init__(name)
        if attributes is None:
            attributes = ["label", "color", "shape", "oe"]

        self.attributes = attributes

        self.constraints = constraints

    def predict(self, cfg, data_raw):
        predictions = get_predictions(data_raw, self.attributes)
        valid = torch.stack([f(predictions) for f in self.constraints], dim=1).all(
            dim=1
        )
        return -valid.float()


def get_weights_and_biases(nn):
    if hasattr(nn, "fc"):
        return nn.fc.weight, nn.fc.bias
    elif hasattr(nn, "fc0"):
        # shared model
        return nn.fc0.weight, nn.fc0.bias
    elif hasattr(nn, "classifier"):
        return nn.classifier[-1].weight, nn.classifier[-1].bias
    elif hasattr(nn, "trafo"):
        return nn.trafo.heads[-1].weight, nn.trafo.heads[-1].bias
    else:
        raise ValueError("No known classifier head found.")


def get_predictions(data, attributes):
    predictions = torch.stack(
        [data[f"{att}-logits"].max(dim=1).indices for att in attributes],
        dim=1,
    )
    return predictions


class MLNCombinedDetector(Detector):
    """
    Base class for detectors that combine MLN probabilities with another OOD score (like ViM, DICE, etc.)
    and apply a genextreme calibration on the second OOD score.
    """

    def __init__(
        self,
        name,
        mln,
        second_detector_predict_func,
        mln_attributes=None,
        dist="genextreme",
    ):
        super().__init__(name)
        if mln_attributes is None:
            mln_attributes = ["label", "color", "shape", "oe"]

        self.mln_attributes = mln_attributes

        self.mln = mln
        self.second_predict = second_detector_predict_func
        self.params = None

        self.dist_name = dist

        if dist is None or dist == "None":
            self.dist = None
        else:
            self.dist = getattr(scipy.stats, dist)

    def fit_params(self, scores_val):

        if self.dist is None:
            self.auto_hpo(scores_val)
        else:
            self.params = self.dist.fit(scores_val.cpu())
            res = cramervonmises(scores_val.cpu(), self.dist_name, self.params)
            log.info(
                f"Fitting {str(self.__class__).split('.')[-1][:-2]} p={res.pvalue:.5f}"
            )

    def auto_hpo(
        self,
        scores_val,
        candidate_dists=None,
    ):
        if candidate_dists is None:
            candidate_dists = [
                "alpha",
                "genhyperbolic",
                "invweibull",
                "johnsonsb",
                "genextreme",
            ]
        import numpy as np

        best_p = -np.inf
        best_params = None
        best_dist = None
        best_name = None

        for candidate in candidate_dists:
            try:
                cand_dist = getattr(scipy.stats, candidate)
                cand_params = cand_dist.fit(scores_val.cpu())
                res = cramervonmises(scores_val.cpu(), candidate, cand_params)
                p_val = res.pvalue
                log.info(f"Candidate {candidate} yielded p-value {p_val:.5f}")

                if p_val > best_p:
                    best_p = p_val
                    best_params = cand_params
                    best_dist = cand_dist
                    best_name = candidate
            except Exception as e:
                log.warning(f"Fitting {candidate} failed: {e}")
                continue

        if best_dist is not None:
            self.dist = best_dist
            self.dist_name = best_name
            self.params = best_params
            log.info(
                f"Automatic HPO selected distribution {best_name} with p-value {best_p:.5f}"
            )
        else:
            log.error("Automatic HPO failed to select a suitable distribution.")

    @torch.no_grad()
    def predict(self, cfg, data):
        predictions = get_predictions(data, self.mln_attributes)
        mln_p = self.mln.energy(predictions.to(cfg.device)).cpu().squeeze()
        second_scores = self.second_predict(cfg, data)

        if self.dist:
            p_values = self.dist.sf(second_scores, *self.params)
        else:
            p_values = second_scores

        return -mln_p * p_values


def ensemble_score(data, attributes):
    scores = (
        -torch.stack(
            [
                data[f"{att}-logits"].softmax(dim=1).max(dim=1).values
                for att in attributes
            ],
            dim=1,
        )
        .mean(dim=1)
        .double()
        .cpu()
    )
    return scores


class MLNEnsembleDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        name="MLN+Ensemble",
        ensemble_attributes=None,
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_ensemble, mln_attributes=mln_attributes, **kwargs
        )

        if ensemble_attributes is None:
            ensemble_attributes = ["label", "color", "shape"]

        self.ensemble_attributes = ensemble_attributes

    def fit(self, cfg, fitting_data):
        # log.info(f"Fitting {self.name} on {self.ensemble_attributes}")
        scores = ensemble_score(fitting_data, self.ensemble_attributes)
        self.fit_params(scores)

    def _predict_ensemble(self, cfg, data):
        scores = ensemble_score(data, self.ensemble_attributes)
        return scores


class MLNViMDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        vim_detector: ViMDetector,
        name="MLN+ViM",
        attribute="label",
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_vim, mln_attributes=mln_attributes, **kwargs
        )
        self.vim_detector = vim_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.vim_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)

    def _predict_vim(self, cfg, in_data_raw):
        return self.vim_detector.detector.predict_features(
            in_data_raw[f"{self.attribute}-features"].to(cfg.device)
        ).cpu()


class MLNDICEDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        dice_detector: DICEDetector,
        name="MLN+DICE",
        attribute="label",
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_dice, mln_attributes=mln_attributes, **kwargs
        )
        self.dice_detector = dice_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.dice_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)

    def _predict_dice(self, cfg, data):
        return batch_predict_features(
            self.dice_detector.detector,
            data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        )


class MLNSHEDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        she_detector: SHEDetector,
        name="MLN+SHE",
        attribute="label",
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_she, mln_attributes=mln_attributes, **kwargs
        )
        self.she_detector = she_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.she_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)

    def _predict_she(self, cfg, data):
        return batch_predict_features(
            self.she_detector.detector,
            data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        )


class MLNReActDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        react_detector: ReActDetector,
        name="MLN+ReAct",
        attribute="label",
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_she, mln_attributes=mln_attributes, **kwargs
        )
        self.react_detector = react_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name}")

        scores_val = batch_predict_features(
            self.react_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)

    def _predict_she(self, cfg, data):
        return batch_predict_features(
            self.react_detector.detector,
            data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        )


class MLNMahalanobisDetector(MLNCombinedDetector):
    def __init__(
        self,
        mln,
        maha_detector: MahalanobisDetector,
        name="MLN+Mahalanobis",
        attribute="label",
        mln_attributes=None,
        **kwargs,
    ):
        super().__init__(
            name, mln, self._predict_maha, mln_attributes=mln_attributes, **kwargs
        )
        self.maha_detector = maha_detector
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        log.info(f"Fitting {self.name} on {self.attribute}")

        scores_val = batch_predict_features(
            self.maha_detector.detector,
            fitting_data[f"{self.attribute}-features"],
            1024,
            cfg.device,
        ).cpu()
        self.fit_params(scores_val)

    def _predict_maha(self, cfg, in_data_raw):
        return batch_predict_features(
            self.maha_detector.detector,
            in_data_raw[f"{self.attribute}-features"],
            1024,
            cfg.device,
        )


class MLNEBODetector(MLNCombinedDetector):
    def __init__(
        self, mln, name="MLN+EBO", attribute="label", mln_attributes=None, **kwargs
    ):
        super().__init__(name, mln, self._predict_ebo, mln_attributes, **kwargs)
        self.ebo = EnergyBased(model=None)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        scores_val = self.ebo.predict_logits(
            fitting_data[f"{self.attribute}-logits"]
        ).cpu()
        self.fit_params(scores_val)

    def _predict_ebo(self, cfg, in_data_raw):
        return self.ebo.predict_logits(in_data_raw[f"{self.attribute}-logits"]).cpu()


class MLNMSPDetector(MLNCombinedDetector):
    def __init__(
        self, mln, name="MLN+MSP", attribute="label", mln_attributes=None, **kwargs
    ):
        super().__init__(
            name, mln, self._predict_msp, mln_attributes=mln_attributes, **kwargs
        )
        self.msp = MaxSoftmax(model=None)
        self.attribute = attribute

    def fit(self, cfg, fitting_data):
        scores_val = self.msp.predict_logits(
            fitting_data[f"{self.attribute}-logits"]
        ).cpu()
        self.fit_params(scores_val)

    def _predict_msp(self, cfg, in_data_raw):
        return self.msp.predict_logits(in_data_raw[f"{self.attribute}-logits"]).cpu()


class LogicEnsembleDetector(Detector):
    def __init__(
        self,
        constraints,
        name="Logic+Ensemble",
        mln_attributes=None,
        ensemble_attributes=None,
    ):

        super().__init__(name=name)
        if ensemble_attributes is None:
            ensemble_attributes = ["label", "color", "shape"]
        if mln_attributes is None:
            mln_attributes = ["label", "color", "shape", "oe"]
        self.constraints = constraints
        self.mln_attributes = mln_attributes
        self.ensemble_attributes = ensemble_attributes

    def predict(self, cfg, in_data_raw):
        data = torch.stack(
            [
                in_data_raw[f"{att}-logits"].max(dim=1).indices
                for att in self.mln_attributes
            ],
            dim=1,
        )
        valid = (
            torch.stack([f(data) for f in self.constraints], dim=1)
            .all(dim=1)
            .float()
            .squeeze()
        )

        ensemble_scores = torch.stack(
            [
                in_data_raw[f"{att}-logits"].softmax(dim=1).max(dim=1).values
                for att in self.ensemble_attributes
            ],
            dim=1,
        ).mean(dim=1)
        return -valid * ensemble_scores
