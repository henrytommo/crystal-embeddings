"""SiteSetModel: the simplest trainable crystal embedding.

    each site:  group + period + f-block (+ Wyckoff letter) embeddings,
                with log(multiplicity) -> small MLP -> site vector
    crystal:    mean of site vectors weighted by multiplicity
                + space-group embedding + normalised lattice features
                -> MLP -> z (the embedding) -> linear -> property

The mean makes the result independent of site order.
"""

import torch
from torch import nn

from embeddings_models.features import (LATTICE_FEATURES, N_FBLOCK, N_GROUPS, N_PERIODS,
                                        WYCKOFF_LETTERS)


class SiteSetModel(nn.Module):
    def __init__(self, lattice_mean, lattice_std, site_dim=32, sg_dim=16, hidden=64,
                 z_dim=16, use_letter=True):
        super().__init__()
        self.use_letter = use_letter
        # +1 everywhere: index 0 is padding
        self.group = nn.Embedding(N_GROUPS + 1, site_dim)
        self.period = nn.Embedding(N_PERIODS + 1, site_dim)
        self.fblock = nn.Embedding(N_FBLOCK + 1, site_dim)
        self.letter = nn.Embedding(len(WYCKOFF_LETTERS) + 1, site_dim)
        self.site_mlp = nn.Sequential(
            nn.Linear(site_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, site_dim)
        )
        self.sg = nn.Embedding(231, sg_dim)
        self.to_z = nn.Sequential(
            nn.Linear(site_dim + sg_dim + len(LATTICE_FEATURES), hidden), nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )
        self.head = nn.Linear(z_dim, 1)
        # training-set statistics, stored so a saved model is self-contained
        self.register_buffer("lattice_mean", torch.as_tensor(lattice_mean))
        self.register_buffer("lattice_std", torch.as_tensor(lattice_std))

    def embed(self, batch):
        """batch: dict of tensors from features.featurize -> z, shape (n, z_dim)."""
        site = self.group(batch["group"]) + self.period(batch["period"]) + self.fblock(batch["fblock"])
        if self.use_letter:
            site = site + self.letter(batch["letter"])
        mult = batch["multiplicity"]
        log_mult = torch.log(mult.clamp(min=1)).unsqueeze(-1)
        site = self.site_mlp(torch.cat([site, log_mult], dim=-1))

        weights = (mult / mult.sum(dim=1, keepdim=True)).unsqueeze(-1)  # padding has weight 0
        pooled = (site * weights).sum(dim=1)

        lattice = (batch["lattice"] - self.lattice_mean) / self.lattice_std
        return self.to_z(torch.cat([pooled, self.sg(batch["sg"]), lattice], dim=-1))

    def forward(self, batch):
        return self.head(self.embed(batch)).squeeze(-1)
