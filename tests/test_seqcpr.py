"""Unit tests for the standalone SeqCPR PyTorch module (CPU only)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seqcpr import SeqCPR, compute_item_gammas, lse_tilted_exchange


def _make_synthetic_batch(seed: int = 42):
    rng = np.random.RandomState(seed)
    num_items = 40
    num_cats = 6
    batch_size = 16
    seq_len = 12
    dim = 16

    topics = np.zeros(num_items + 1, dtype=np.int32)
    topics[1:] = rng.randint(1, num_cats + 1, size=num_items)

    item_counts = np.zeros(num_items + 1, dtype=np.float32)
    item_counts[1:] = rng.randint(1, 300, size=num_items).astype(np.float32)

    seq = np.zeros((batch_size, seq_len), dtype=np.int64)
    for b in range(batch_size):
        length = int(rng.randint(3, seq_len + 1))
        seq[b, -length:] = rng.randint(1, num_items + 1, size=length)

    users = np.arange(batch_size, dtype=np.int64)
    targets = rng.randint(1, num_items + 1, size=batch_size).astype(np.int64)

    torch.manual_seed(seed)
    states = torch.randn(batch_size, seq_len, dim, requires_grad=True)
    item_emb = nn.Embedding(num_items + 1, dim, padding_idx=0)
    return topics, item_counts, seq, users, targets, states, item_emb


def test_zero_extra_parameters():
    topics, item_counts, *_ = _make_synthetic_batch()
    for tau in (0.0, 20.0, 50.0, 150.0):
        aux = SeqCPR(topics, item_counts, tau=tau)
        assert sum(p.numel() for p in aux.parameters()) == 0


def test_euclidean_identity_at_tau_zero():
    topics, item_counts, _, _, _, states, item_emb = _make_synthetic_batch()
    aux = SeqCPR(topics, item_counts, tau=0.0, seed=1)
    assert aux.gamma_h == 0.0
    assert torch.all(aux.gamma_item == 0.0)

    h = states[:, -1].detach()
    x_t = torch.arange(1, 17, dtype=torch.long)
    e_raw = item_emb(x_t).detach()
    h_rep, e_rep = aux.transform_representations(h, e_raw, x_t)
    assert torch.allclose(h_rep, h)
    assert torch.allclose(e_rep, e_raw)


def test_spherical_limit_large_tau():
    topics, item_counts, _, _, _, states, item_emb = _make_synthetic_batch()
    base_scale = 4.5
    aux = SeqCPR(topics, item_counts, tau=1e9, base_scale=base_scale, seed=1)
    target_norm = math.sqrt(base_scale)

    h = states[:, -1].detach()
    x_t = torch.arange(1, 17, dtype=torch.long)
    e_raw = item_emb(x_t).detach()
    h_rep, e_rep = aux.transform_representations(h, e_raw, x_t)

    assert torch.allclose(h_rep.norm(dim=-1), torch.full((h.size(0),), target_norm), atol=1e-4)
    assert torch.allclose(e_rep.norm(dim=-1), torch.full((e_raw.size(0),), target_norm), atol=1e-4)


def test_bias_invariance():
    torch.manual_seed(7)
    n, d = 24, 16
    h = torch.randn(n, d)
    e = torch.randn(n, d)
    sim = h @ e.T
    bias = torch.randn(n) * 3.0
    sim_biased = sim + bias[None, :]

    d_clean = sim - sim.diagonal()[:, None]
    m_clean = d_clean + d_clean.T

    d_biased = sim_biased - sim_biased.diagonal()[:, None]
    m_biased = d_biased + d_biased.T

    max_err = float((m_clean - m_biased).abs().max().item())
    assert max_err < 1e-5, f"Expected exact item-bias invariance, got max_err={max_err}"


def test_loss_and_gradients_across_configs():
    for tau in (0.0, 50.0):
        for k_pos in (1, 8):
            for beta_intra in (1.0, 2.0):
                topics, item_counts, seq, users, targets, states, item_emb = _make_synthetic_batch()
                aux = SeqCPR(
                    topics,
                    item_counts,
                    tau=tau,
                    alpha_uc=1.0,
                    beta_intra=beta_intra,
                    k_pos=k_pos,
                    seed=0,
                )
                total, unweighted = aux(states, item_emb, seq, users, targets)
                assert total.ndim == 0 and torch.isfinite(total).item()
                assert unweighted.ndim == 0 and torch.isfinite(unweighted).item()
                assert not unweighted.requires_grad

                total.backward()
                assert states.grad is not None and torch.isfinite(states.grad).all().item()
                assert float(states.grad.abs().sum().item()) > 0.0
                assert item_emb.weight.grad is not None and torch.isfinite(item_emb.weight.grad).all().item()
                assert float(item_emb.weight.grad.abs().sum().item()) > 0.0


def test_lse_tilted_exchange_edge_case():
    m = torch.zeros(3, 3)
    empty = torch.zeros(3, 3, dtype=torch.bool)
    out = lse_tilted_exchange(m, empty, empty, beta_intra=2.0)
    assert float(out.item()) == 0.0


def test_compute_item_gammas_validation():
    topics, item_counts, *_ = _make_synthetic_batch()
    g_arr, g_h = compute_item_gammas(item_counts, tau=50.0)
    assert g_arr.shape == item_counts.shape
    assert float(g_arr[0]) == 1.0
    assert 0.0 < g_h < 1.0

    for bad_tau in (-1.0, -0.01):
        try:
            compute_item_gammas(item_counts, tau=bad_tau)
            raise AssertionError("Expected ValueError for negative tau")
        except ValueError:
            pass


def main():
    test_zero_extra_parameters()
    test_euclidean_identity_at_tau_zero()
    test_spherical_limit_large_tau()
    test_bias_invariance()
    test_loss_and_gradients_across_configs()
    test_lse_tilted_exchange_edge_case()
    test_compute_item_gammas_validation()
    print("ALL SeqCPR UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
