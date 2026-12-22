"""Standalone PyTorch implementation of SeqCPR.

SeqCPR (Multi-Step Cross-Pairwise Ranking for Sequential Recommendation) is a
zero-extra-parameter, zero-inference-overhead auxiliary ranking objective for
sequential recommendation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn


def compute_item_gammas(item_counts, tau: float) -> Tuple[np.ndarray, float]:
    """Compute per-item shrinkage exponents gamma_x and interaction-weighted mean gamma_h.

    Args:
        item_counts: 1D array-like of item interaction counts (slot 0 is padding).
        tau: Nonnegative Empirical-Bayes shrinkage prior strength.
            tau == 0.0 yields pure Euclidean geometry (gamma = 0).

    Returns:
        Tuple of (gamma_arr, gamma_h).
    """
    tau = float(tau)
    if tau < 0.0:
        raise ValueError(f"tau must be nonnegative, got {tau}")

    cnt = np.asarray(item_counts, dtype=np.float32)
    if cnt.ndim != 1 or len(cnt) < 2:
        raise ValueError(f"Expected 1D item_counts with padding slot 0, got shape {cnt.shape}")

    if tau == 0.0:
        return np.zeros_like(cnt, dtype=np.float32), 0.0

    gamma_arr = tau / (tau + np.maximum(cnt, 0.0))
    gamma_arr[0] = 1.0
    weights = np.maximum(cnt[1:], 0.0)
    w_sum = float(weights.sum())
    gamma_h = float((gamma_arr[1:] * weights).sum() / w_sum) if w_sum > 0.0 else 1.0
    return gamma_arr, gamma_h


def lse_tilted_exchange(
    margin: torch.Tensor,
    intra_mask: torch.Tensor,
    cross_mask: torch.Tensor,
    beta_intra: float,
) -> torch.Tensor:
    """Unified bias-invariant listwise exchange loss with intra-category importance tilt.

    Computes ``mean_i log(1 + sum_{j in intra(i)} beta_intra * exp(m_ij)
                             + sum_{j in cross(i)} exp(m_ij))``
    in log space over rows that contain at least one valid exchange pair.
    """
    union_mask = intra_mask | cross_mask
    valid_rows = union_mask.any(dim=1)
    if not valid_rows.any():
        return margin.new_zeros(())

    sub_m = margin[valid_rows]
    sub_intra = intra_mask[valid_rows]
    sub_union = union_mask[valid_rows]

    log_beta = math.log(float(beta_intra))
    if log_beta != 0.0:
        sub_m = sub_m + sub_intra.to(sub_m.dtype) * log_beta

    masked_m = sub_m.masked_fill(~sub_union, float("-inf"))
    zeros = masked_m.new_zeros((masked_m.size(0), 1))
    return torch.logsumexp(torch.cat((masked_m, zeros), dim=1), dim=1).mean()


class SeqCPR(nn.Module):
    """Zero-extra-parameter Empirical-Bayes degree-adaptive radial gauge + tilted cross-user CPR.

    Args:
        topics: 1D array-like mapping item id -> category id (0 means padding / uncategorized).
        item_counts: 1D array-like of item interaction frequencies in FIT (slot 0 is padding).
        tau: Empirical-Bayes shrinkage prior strength (>= 0; 0 disables radial normalization).
        alpha_uc: Weight of the unified SeqCPR auxiliary loss term.
        beta_intra: Importance tilt factor (> 0) applied to same-category cross-user pairs.
        base_scale: Target squared-norm reference scale for spherical shrinkage.
        k_pos: Maximum number of causal transitions sampled per sequence (including final target).
        seed: Random seed for causal trajectory sub-sampling.
    """

    def __init__(
        self,
        topics,
        item_counts,
        tau: float = 50.0,
        alpha_uc: float = 1.0,
        beta_intra: float = 2.0,
        base_scale: float = 4.5,
        k_pos: int = 8,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if float(tau) < 0.0:
            raise ValueError(f"tau must be nonnegative, got {tau}")
        if float(beta_intra) <= 0.0:
            raise ValueError(f"beta_intra must be positive, got {beta_intra}")

        gamma_arr, gamma_h = compute_item_gammas(item_counts, tau)

        self.topics = np.asarray(topics, dtype=np.int32)
        self.tau = float(tau)
        self.alpha_uc = float(alpha_uc)
        self.beta_intra = float(beta_intra)
        self.base_scale = float(base_scale)
        self.k_pos = int(k_pos)
        self.rng = np.random.RandomState(int(seed) + 29)
        self.gamma_h = float(gamma_h)

        self.register_buffer("gamma_item", torch.as_tensor(gamma_arr, dtype=torch.float32))

    def sample_transitions(
        self,
        seq: np.ndarray,
        users: np.ndarray,
        targets: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Sample final FIT transition plus up to ``k_pos - 1`` earlier causal transitions per row."""
        rows, poss, u_ids, x_ids, c_ids = [], [], [], [], []
        last_pos = seq.shape[1] - 1
        topics = self.topics

        for b in range(len(seq)):
            row = seq[b]
            if np.count_nonzero(row) < 2:
                continue
            user_b = int(users[b])
            tgt_b = int(targets[b])
            cat_b = int(topics[tgt_b])
            if cat_b > 0:
                rows.append(b)
                poss.append(last_pos)
                u_ids.append(user_b)
                x_ids.append(tgt_b)
                c_ids.append(cat_b)

            if self.k_pos > 1 and last_pos >= 1:
                prefix_counts = np.cumsum(row[:-1] > 0)
                nxt = row[1:]
                candidates = np.flatnonzero(
                    (row[:-1] > 0) & (nxt > 0) & (topics[nxt] > 0) & (prefix_counts >= 2)
                )
                if len(candidates):
                    if len(candidates) > self.k_pos - 1:
                        chosen = self.rng.choice(candidates, size=self.k_pos - 1, replace=False)
                    else:
                        chosen = candidates
                    for t in chosen:
                        t_int = int(t)
                        x_t = int(row[t_int + 1])
                        rows.append(b)
                        poss.append(t_int)
                        u_ids.append(user_b)
                        x_ids.append(x_t)
                        c_ids.append(int(topics[x_t]))

        if len(rows) < 2:
            return None
        return (
            np.asarray(rows, dtype=np.int64),
            np.asarray(poss, dtype=np.int64),
            np.asarray(u_ids, dtype=np.int64),
            np.asarray(x_ids, dtype=np.int64),
            np.asarray(c_ids, dtype=np.int64),
        )

    def transform_representations(
        self,
        h: torch.Tensor,
        e_raw: torch.Tensor,
        x_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Empirical-Bayes degree-adaptive radial gauge (pure Euclidean at ``tau=0``)."""
        if self.tau == 0.0:
            return h, e_raw

        h_norm = h.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
        h_rep = (self.base_scale ** (0.5 * self.gamma_h)) * (h / h_norm.pow(self.gamma_h))

        g_x = self.gamma_item[x_t].unsqueeze(-1)
        e_norm = e_raw.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
        e_scale = torch.exp((0.5 * math.log(self.base_scale)) * g_x)
        e_rep = e_scale * (e_raw / e_norm.pow(g_x))
        return h_rep, e_rep

    def transition_loss(
        self,
        h: torch.Tensor,
        item_embedding: nn.Embedding,
        u_ids,
        x_ids,
        c_ids,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute weighted SeqCPR loss and detached unweighted exchange loss from transitions."""
        device = h.device
        u_t = torch.as_tensor(u_ids, dtype=torch.long, device=device)
        x_t = torch.as_tensor(x_ids, dtype=torch.long, device=device)
        c_t = torch.as_tensor(c_ids, dtype=torch.long, device=device)

        diff_user = u_t[:, None] != u_t[None, :]
        same_cat = c_t[:, None] == c_t[None, :]
        diff_item = x_t[:, None] != x_t[None, :]
        intra_mask = diff_user & same_cat & diff_item
        cross_mask = diff_user & (~same_cat) & diff_item

        if self.alpha_uc > 0.0 and (intra_mask.any() or cross_mask.any()):
            h_rep, e_rep = self.transform_representations(h, item_embedding(x_t), x_t)
            sim_mat = h_rep @ e_rep.T
            d_item = sim_mat - sim_mat.diagonal()[:, None]
            m_item = d_item + d_item.T
            loss_ebg = lse_tilted_exchange(m_item, intra_mask, cross_mask, self.beta_intra)
        else:
            loss_ebg = h.new_zeros(())

        total = self.alpha_uc * loss_ebg
        return total, loss_ebg.detach()

    def forward(
        self,
        states: torch.Tensor,
        item_embedding: nn.Embedding,
        seq: np.ndarray,
        users: np.ndarray,
        targets: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample causal transitions from a batch and compute the SeqCPR auxiliary loss."""
        sampled = self.sample_transitions(seq, users, targets)
        if sampled is None:
            zero = states.new_zeros(())
            return zero, zero.detach()
        rows, poss, u_ids, x_ids, c_ids = sampled
        device = states.device
        row_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos_t = torch.as_tensor(poss, dtype=torch.long, device=device)
        return self.transition_loss(states[row_t, pos_t], item_embedding, u_ids, x_ids, c_ids)

    def loss(
        self,
        model: nn.Module,
        states: torch.Tensor,
        seq: np.ndarray,
        users: np.ndarray,
        targets: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience alias compatible with models exposing ``model.item_emb``."""
        return self.forward(states, model.item_emb, seq, users, targets)


# Preserve the former public class name for existing callers.
EmpiricalBayesGaugeCPR = SeqCPR
