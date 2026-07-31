"""Slice-Selection Policy scorer for the S3DIS segmentor (main paper, supp. B.2).

Implements the bilinear-tanh scorer q_{t,m} = w^T tanh(W_u b_{t-1} + W_g g_m)
that supplementary B.2 says was trained everywhere in the paper; the "dot" form
is kept only as a legacy option.
"""

import torch
import torch.nn as nn


class SSP(nn.Module):
    def __init__(self, belief_dim: int, geo_dim: int = 8,
                 d_ssp: int = 128, score_form: str = "tanh"):
        super().__init__()
        assert score_form in {"tanh", "dot"}
        self.key_proj   = nn.Linear(belief_dim, d_ssp, bias=False)
        self.query_proj = nn.Linear(geo_dim, d_ssp, bias=False)
        self.scale      = d_ssp ** -0.5
        self.score_form = score_form
        if score_form == "tanh":
            self.w_score = nn.Parameter(torch.zeros(d_ssp))
            nn.init.normal_(self.w_score, std=d_ssp ** -0.5)

    def forward(
        self,
        belief:   torch.Tensor,
        geo:      torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        key   = self.key_proj(belief)
        query = self.query_proj(geo)
        if self.score_form == "tanh":
            # q_{t,m} = w^T tanh(W_u b_{t-1} + W_g g_m)
            scores = torch.tanh(key.unsqueeze(1) + query) @ self.w_score
        else:
            scores = (query * key.unsqueeze(1)).sum(-1) * self.scale
        return scores.masked_fill(vis_mask, -1e9)
