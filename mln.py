import torch
import torch.nn as nn
from torch import Tensor
import logging

log = logging.getLogger(__name__)


class MLN(nn.Module):
    """
    A simple markov logic network
    """

    def __init__(self, constraints, domain=None):
        super(MLN, self).__init__()
        self.constraints = constraints
        self.w = nn.Parameter(
            torch.randn(size=(len(self.constraints),), dtype=torch.double),
            requires_grad=True,
        )
        torch.nn.init.constant_(self.w.data, 0.0)
        self.domain = domain

        if not domain:
            raise ValueError

        self.state_space = None
        # log.info(f"State space size: {self.state_space.size()}, {self.state_space.dtype} {self.state_space.shape[1] * self.state_space.shape[0] * 8 / 1024 / 1024}MB")
        self.domain = domain

    def to(self, device):
        """
        Offload state space to device
        """
        super().to(device)
        # self.state_space = self.state_space.to(device)

    def score(self, x, present):
        """Linear combination of weighted constraint features,
        ``E(x) = sum_i w_i * phi_i(x)``.

        This is the quantity the OOD detectors turn into an outlier score
        (the score is ``-E``). It is deliberately *not* used during training:
        the pseudo-likelihood needs the exponentiated, unnormalized potential
        ``exp(E)``, which is what :meth:`energy` returns.
        """
        e = torch.zeros(size=(x.shape[0], 1), device=x.device, dtype=torch.double)
        for i, f in enumerate(self.constraints):
            fx = f(x, present).double()
            e += fx * self.w[i]
        return e.squeeze()

    def energy(self, x, present):
        # Unnormalized categorical potential exp(E) used by the pseudo-likelihood
        # training (shared.train_mln_pseudo). Equivalent to the previous
        # log-sum-exp round-trip, which reduced to exactly exp(E).
        return self.score(x, present).exp()
