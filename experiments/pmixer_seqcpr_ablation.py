"""Standalone 8-variant paper ablation study for SeqCPR across all 5 datasets + LaTeX/Markdown table export."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import official_sasrec as native
import pmixer_dgsr_v6_run as v6
import pmixer_seqcpr_final_run as ebg
import pmixer_sh_cpr_run as v3
import pmixer_sh_cpr_suite as suite
import pmixer_ssl_run as runner
import pmixer_uc_cpr_v4_run as v4
from official_cpr_data import digest
from pmixer_sasrec_fit_speed import model_class
from standard_ssl_rank import METRICS as RANK_METRICS


OUT_ROOT = HERE / "ebg_cpr_ablation_runs"
ALL_DATASETS = ("sports", "beauty", "yelp", "ml1m", "kuairand")
DEFAULT_SEEDS = ebg.DEFAULT_SEEDS

VARIANTS = (
    ("ebg_cpr_full", "SeqCPR (Full)", dict()),
    ("ab_uniform_mean_gamma", "w/ Uniform Mean γ̄* (No Degree Adapt.)", dict(gauge_mode="uniform_mean")),
    ("ab_fixed_spherical", "w/ Fixed Spherical (γ = 1.0)", dict(gauge_mode="fixed_1")),
    ("ab_fixed_euclidean", "w/ Fixed Euclidean (γ = 0.0)", dict(gauge_mode="fixed_0")),
    ("ab_no_cat_tilt", "w/o Category Tilt (β_intra = 1.0)", dict(beta_intra=1.0)),
    ("ab_cross_cat_only", "w/o Intra-Category Pairs (Cross-Only)", dict(pair_mode="cross_only")),
    ("ab_single_step", "w/o Multi-Step Trajectory (k_pos = 1)", dict(k_pos=1)),
    ("ab_pairwise_softplus", "w/ Pairwise Softplus (No Listwise LSE)", dict(agg_mode="softplus")),
    ("ab_with_temporal", "+ Temporal Exchange (β_temp = 1.0, Pruned)", dict(beta_temp=1.0)),
)


def softplus_tilted_exchange(margin, intra_mask, cross_mask, beta_intra):
    """Weighted pairwise softplus counterpart (removes listwise LogSumExp competition)."""
    union_mask = cross_mask | intra_mask
    if not union_mask.any():
        return margin.new_zeros(())
    weights = cross_mask.to(margin.dtype) + float(beta_intra) * intra_mask.to(margin.dtype)
    sp = F.softplus(margin[union_mask])
    w = weights[union_mask]
    return (w * sp).sum() / w.sum().clamp_min(1.0)


class AblatableEBGCPR(nn.Module):
    """Zero-extra-parameter SeqCPR module supporting all systematic component ablations."""

    def __init__(
        self,
        topics,
        item_counts,
        tau=50.0,
        alpha_uc=1.0,
        beta_intra=2.0,
        base_scale=ebg.BASE_SCALE,
        k_pos=ebg.K_POS,
        gauge_mode="eb_degree",
        pair_mode="both",
        agg_mode="lse",
        beta_temp=0.0,
        seed=0,
    ):
        super().__init__()
        if float(tau) < 0.0:
            raise ValueError(f"tau must be nonnegative, got {tau}")
        if float(beta_intra) <= 0.0:
            raise ValueError(f"beta_intra must be positive, got {beta_intra}")
        if float(beta_temp) < 0.0:
            raise ValueError(f"beta_temp must be nonnegative, got {beta_temp}")
        if gauge_mode not in ("eb_degree", "uniform_mean", "fixed_1", "fixed_0"):
            raise ValueError(f"Unsupported gauge_mode: {gauge_mode}")
        if pair_mode not in ("both", "cross_only"):
            raise ValueError(f"Unsupported pair_mode: {pair_mode}")
        if agg_mode not in ("lse", "softplus"):
            raise ValueError(f"Unsupported agg_mode: {agg_mode}")

        cnt = np.asarray(item_counts, dtype=np.float32)
        if cnt.ndim != 1 or len(cnt) < 2:
            raise ValueError(f"Expected 1D item_counts with padding slot 0, got shape {cnt.shape}")

        self.topics = np.asarray(topics, dtype=np.int32)
        self.tau = float(tau)
        self.alpha_uc = float(alpha_uc)
        self.beta_intra = float(beta_intra)
        self.base_scale = float(base_scale)
        self.k_pos = int(k_pos)
        self.gauge_mode = str(gauge_mode)
        self.pair_mode = str(pair_mode)
        self.agg_mode = str(agg_mode)
        self.beta_temp = float(beta_temp)
        self.rng = np.random.RandomState(int(seed) + 29)

        if self.gauge_mode == "fixed_1":
            gamma_arr = np.ones_like(cnt, dtype=np.float32)
            gamma_h = 1.0
        elif self.gauge_mode == "fixed_0" or (self.tau == 0.0 and self.gauge_mode in ("eb_degree", "uniform_mean")):
            gamma_arr = np.zeros_like(cnt, dtype=np.float32)
            gamma_h = 0.0
        else:
            gamma_eb = self.tau / (self.tau + np.maximum(cnt, 0.0))
            gamma_eb[0] = 1.0
            weights = np.maximum(cnt[1:], 0.0)
            w_sum = float(weights.sum())
            gamma_h = float((gamma_eb[1:] * weights).sum() / w_sum) if w_sum > 0.0 else 1.0
            if self.gauge_mode == "uniform_mean":
                gamma_arr = np.full_like(cnt, gamma_h, dtype=np.float32)
                gamma_arr[0] = 1.0
            else:
                gamma_arr = gamma_eb

        self.gamma_h = float(gamma_h)
        self.register_buffer("gamma_item", torch.as_tensor(gamma_arr, dtype=torch.float32))

    def sample_transitions(self, seq, users, targets):
        """Sample final FIT transition plus up to k_pos - 1 earlier causal transitions per row."""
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

    def transform_representations(self, h, e_raw, x_t):
        """Apply radial gauge according to gauge_mode."""
        if self.gamma_h == 0.0 and self.gauge_mode in ("fixed_0", "eb_degree", "uniform_mean"):
            return h, e_raw
        h_norm = h.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
        h_rep = (self.base_scale ** (0.5 * self.gamma_h)) * (h / h_norm.pow(self.gamma_h))

        g_x = self.gamma_item[x_t].unsqueeze(-1)
        e_norm = e_raw.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
        e_scale = torch.exp((0.5 * math.log(self.base_scale)) * g_x)
        e_rep = e_scale * (e_raw / e_norm.pow(g_x))
        return h_rep, e_rep

    def loss(self, model, states, seq, users, targets):
        sampled = self.sample_transitions(seq, users, targets)
        if sampled is None:
            zero = states.new_zeros(())
            return zero, zero.detach()
        rows, poss, u_ids, x_ids, c_ids = sampled
        device = states.device
        row_t = torch.as_tensor(rows, dtype=torch.long, device=device)
        pos_t = torch.as_tensor(poss, dtype=torch.long, device=device)
        return self.transition_loss(states[row_t, pos_t], model.item_emb, u_ids, x_ids, c_ids)

    def transition_loss(self, h, item_embedding, u_ids, x_ids, c_ids):
        device = h.device
        u_t = torch.as_tensor(u_ids, dtype=torch.long, device=device)
        x_t = torch.as_tensor(x_ids, dtype=torch.long, device=device)
        c_t = torch.as_tensor(c_ids, dtype=torch.long, device=device)

        diff_user = u_t[:, None] != u_t[None, :]
        same_cat = c_t[:, None] == c_t[None, :]
        diff_item = x_t[:, None] != x_t[None, :]

        cross_mask = diff_user & (~same_cat) & diff_item
        if self.pair_mode == "cross_only":
            intra_mask = torch.zeros_like(cross_mask)
        else:
            intra_mask = diff_user & same_cat & diff_item
        temp_mask = (~diff_user) & diff_item

        has_pairs = intra_mask.any() or cross_mask.any() or (self.beta_temp > 0.0 and temp_mask.any())
        if self.alpha_uc > 0.0 and has_pairs:
            h_rep, e_rep = self.transform_representations(h, item_embedding(x_t), x_t)
            sim_mat = h_rep @ e_rep.T
            d_item = sim_mat - sim_mat.diagonal()[:, None]
            m_item = d_item + d_item.T
            if self.agg_mode == "softplus":
                loss_ab = softplus_tilted_exchange(m_item, intra_mask, cross_mask, self.beta_intra)
            elif self.beta_temp > 0.0:
                loss_ab = v6.lse_double_gauge_exchange(
                    m_item, intra_mask, cross_mask, temp_mask, self.beta_intra, self.beta_temp
                )
            else:
                loss_ab = v4.lse_tilted_exchange(m_item, intra_mask, cross_mask, self.beta_intra)
        else:
            loss_ab = h.new_zeros(())

        return self.alpha_uc * loss_ab, loss_ab.detach()


def load_dataset_choice(dataset):
    choice_path = ebg.OUT_ROOT / dataset / "tuning" / "CHOICE.json"
    if not choice_path.is_file():
        raise FileNotFoundError(f"Missing VALID CHOICE.json for {dataset}: {choice_path}")
    return json.loads(choice_path.read_text(encoding="utf-8"))


def build_variant_cfg(choice, overrides):
    sel = choice["selected"]
    cfg = {
        "tau": float(sel["tau"]),
        "alpha_uc": float(sel["alpha_uc"]),
        "beta_intra": float(sel["beta_intra"]),
        "base_scale": float(sel.get("base_scale", ebg.BASE_SCALE)),
        "k_pos": int(sel.get("k_pos", ebg.K_POS)),
        "gauge_mode": "eb_degree",
        "pair_mode": "both",
        "agg_mode": "lse",
        "beta_temp": 0.0,
    }
    cfg.update(overrides)
    return cfg


def _try_alias_result(dataset, seed, variant, cfg):
    """Safely reuse mathematically identical completed sealed TEST checkpoints."""
    full_path = ebg.OUT_ROOT / dataset / "selected" / f"seed-{seed}" / "TEST_RESULT.json"
    if variant == "ebg_cpr_full" and full_path.is_file():
        return json.loads(full_path.read_text(encoding="utf-8")), str(full_path)

    if cfg["tau"] == 0.0 and variant in ("ab_uniform_mean_gamma", "ab_fixed_euclidean") and full_path.is_file():
        return json.loads(full_path.read_text(encoding="utf-8")), f"alias:{full_path}"

    if (
        variant == "ab_with_temporal"
        and cfg["tau"] == 0.0
        and cfg["alpha_uc"] == 1.0
        and cfg["beta_intra"] == 2.0
        and cfg["k_pos"] == 8
    ):
        v6_g0_path = v6.OUT_ROOT / dataset / "dgsr_ab_cand_b_only_g0" / f"seed-{seed}" / "TEST_RESULT.json"
        if v6_g0_path.is_file():
            return json.loads(v6_g0_path.read_text(encoding="utf-8")), f"alias:{v6_g0_path}"
    return None, None


def run_ablation_seed(dataset, seed, variant, cfg, label_cache):
    seed_dir = OUT_ROOT / dataset / variant / f"seed-{seed}"
    test_path = seed_dir / "TEST_RESULT.json"
    if test_path.is_file():
        print(f"[SKIP] {dataset} {variant} seed={seed}", flush=True)
        return json.loads(test_path.read_text(encoding="utf-8"))

    alias_payload, alias_src = _try_alias_result(dataset, seed, variant, cfg)
    if alias_payload is not None:
        print(f"[ALIAS] {dataset} {variant} seed={seed} <- {alias_src}", flush=True)
        return alias_payload

    seed_dir.mkdir(parents=True, exist_ok=True)
    tape, data_dir, kind = suite.get_runtime(dataset)
    train, spec = tape.load()
    _, items = runner.dimensions(dataset, spec)
    excluded = tape.blocked(train)
    item_counts = np.bincount(train["targets"].astype(np.int64, copy=False), minlength=items + 1)

    model = runner.build_model(dataset, spec, "ours", seed)
    aux = AblatableEBGCPR(
        train["categories"],
        item_counts=item_counts,
        tau=cfg["tau"],
        alpha_uc=cfg["alpha_uc"],
        beta_intra=cfg["beta_intra"],
        base_scale=cfg["base_scale"],
        k_pos=cfg["k_pos"],
        gauge_mode=cfg["gauge_mode"],
        pair_mode=cfg["pair_mode"],
        agg_mode=cfg["agg_mode"],
        beta_temp=cfg["beta_temp"],
        seed=seed,
    ).cuda()
    assert sum(p.numel() for p in aux.parameters()) == 0
    optimizer = torch.optim.Adam(list(model.parameters()), lr=native.OPTIONS["lr"], betas=(0.9, 0.98))

    fit_rng = np.random.RandomState(seed)
    steps = 0
    curve_ndcg10 = []
    best_weights = None
    started = perf_counter()

    print(
        f"FIT {dataset} {variant} seed={seed} gamma_h={aux.gamma_h:.4f} cfg={json.dumps(cfg)} "
        f"GPU={torch.cuda.get_device_name()}",
        flush=True,
    )

    for epoch in range(1, native.OPTIONS["epochs"] + 1):
        model.train()
        aux.train()
        order = fit_rng.permutation(len(train["targets"]))
        size = native.OPTIONS["batch_size"]
        for first in range(0, len(order), size):
            ids = order[first:first + size]
            seq, users, targets = tape.batch(train, ids)
            optimizer.zero_grad(set_to_none=True)
            neg = runner.negatives(targets, users, items, excluded, fit_rng)
            states = model.log2feats(seq)
            main_loss = runner.rank_loss(model, states[:, -1], targets, neg)
            aux_loss, ab_val = aux.loss(model, states, seq, users, targets)
            loss = main_loss + aux_loss
            loss.backward()
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 1000 == 0:
                print(
                    f"Epoch {epoch} update {steps} loss {loss.item():.6f} "
                    f"(main={main_loss.item():.4f}, ab={ab_val.item():.4f})",
                    flush=True,
                )
        if not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite loss on {dataset} {variant} seed={seed}")

        measured = tape.valid(model, spec)
        val_ndcg10 = float(measured) if dataset == "kuairand" else float(measured["metrics"]["NDCG@10"])
        if not curve_ndcg10 or val_ndcg10 > max(curve_ndcg10):
            best_weights = {name: t.detach().to("cpu", copy=True) for name, t in model.state_dict().items()}
        curve_ndcg10.append(val_ndcg10)
        print(
            f"VALID {dataset} {variant} ep={epoch} NDCG@10={val_ndcg10:.8f} elapsed={perf_counter() - started:.1f}s",
            flush=True,
        )

    best_epoch = 1 + int(np.argmax(curve_ndcg10))
    weights_path = seed_dir / "BEST.pt"
    pending_pt = weights_path.with_suffix(".pending")
    torch.save(best_weights, pending_pt)
    pending_pt.replace(weights_path)

    ckpt_meta_path = seed_dir / "CHECKPOINT.json"
    ckpt_meta_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "variant": variant,
                "seed": seed,
                **cfg,
                "gamma_h": aux.gamma_h,
                "best_epoch": best_epoch,
                "valid_ndcg10": curve_ndcg10,
                "updates": steps,
                "elapsed_seconds": perf_counter() - started,
                "weights_sha256": digest(weights_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model.load_state_dict(best_weights, strict=True)
    if kind == "kuairand":
        policies = suite.evaluate_kuairand_test(model, seed_dir, seed, variant, label_cache)
        test_payload = {
            "dataset": dataset,
            "variant": variant,
            "seed": seed,
            **cfg,
            "gamma_h": aux.gamma_h,
            "best_epoch": best_epoch,
            "valid_best_ndcg10": max(curve_ndcg10),
            "policies": policies,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
            "test_used_for_selection": False,
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        r_m, o_m = policies["randomized"], policies["ordinary"]
        print(
            f"TEST kuairand {variant} seed={seed} (ep={best_epoch}) | "
            f"RAND N@10={r_m['ndcg10']:.4f} | ORD N@10={o_m['ndcg10']:.4f}",
            flush=True,
        )
    else:
        test_metrics = v3.evaluate_sealed_test(model, spec, data_dir)
        test_payload = {
            "dataset": dataset,
            "variant": variant,
            "seed": seed,
            **cfg,
            "gamma_h": aux.gamma_h,
            "best_epoch": best_epoch,
            "valid_best_ndcg10": max(curve_ndcg10),
            "metrics": test_metrics,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
            "test_used_for_selection": False,
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        m = test_metrics["metrics"]
        print(
            f"TEST {dataset} {variant} seed={seed} (ep={best_epoch}) | "
            f"AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} N@5={m['NDCG@5']:.4f} N@10={m['NDCG@10']:.4f} H@10={m['Hit@10']:.4f}",
            flush=True,
        )

    del model, aux, optimizer, best_weights
    gc.collect()
    torch.cuda.empty_cache()
    return test_payload


def _agg_compact(vals):
    return {
        m: {
            "mean": mean(v[m] for v in vals),
            "sd": stdev(v[m] for v in vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
        for m in RANK_METRICS
    }


def _agg_kuairand(vals):
    out = {
        m: {
            "mean": mean(v[m] for v in vals),
            "sd": stdev(v[m] for v in vals) if len(vals) > 1 else 0.0,
        }
        for m in suite.KR_METRICS
    }
    out["n"] = len(vals)
    return out


def export_paper_ablation_tables(all_summaries):
    """Write publication-ready 5-dataset summary + detailed Markdown and LaTeX ablation tables."""
    md = [
        "# SeqCPR Systematic Ablation Study (3-Seed Sealed TEST)",
        "",
        "## Cross-Dataset NDCG@10 Overview (`mean ± sd`, Δ% vs. Full SeqCPR)",
        "",
        "| Variant | Sports | Beauty | Yelp | ML-1M | KuaiRand (Rand) | KuaiRand (Ord) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        "% Auto-generated by pmixer_seqcpr_ablation.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Ablation study of SeqCPR across five datasets (3-seed sealed TEST \texttt{NDCG@10}, mean $\pm$ sd, with relative $\Delta\%$ vs.\ Full).}",
        r"\label{tab:ebg-cpr-ablation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant & Sports & Beauty & Yelp & ML-1M & KuaiRand (Rand) & KuaiRand (Ord) \\",
        r"\midrule",
    ]

    cols = (
        ("sports", None),
        ("beauty", None),
        ("yelp", None),
        ("ml1m", None),
        ("kuairand", "randomized"),
        ("kuairand", "ordinary"),
    )

    for var_key, var_label, _ in VARIANTS:
        row_md = []
        row_tex = []
        for ds, pol in cols:
            ds_sum = all_summaries.get(ds)
            if not ds_sum or var_key not in ds_sum.get("variants", {}):
                row_md.append("—")
                row_tex.append("--")
                continue
            v_data = ds_sum["variants"][var_key]
            if pol is None:
                st = v_data["NDCG@10"]
                rel = ds_sum.get("delta_vs_full", {}).get(var_key, {}).get("rel_ndcg10_pct", 0.0)
            else:
                st = v_data[pol]["ndcg10"]
                rel = ds_sum.get("delta_vs_full", {}).get(var_key, {}).get(pol, {}).get("rel_ndcg10_pct", 0.0)
            d_str = "" if var_key == "ebg_cpr_full" else f" ({rel:+.1f}%)"
            d_tex = "" if var_key == "ebg_cpr_full" else f" ({rel:+.1f}\\%)"
            cell_md = f"{st['mean']:.4f} ± {st['sd']:.4f}{d_str}"
            cell_tex = f"${st['mean']:.4f} \\pm {st['sd']:.4f}${d_tex}"
            if var_key == "ebg_cpr_full":
                cell_md = f"**{cell_md}**"
                cell_tex = rf"\textbf{{{st['mean']:.4f} $\pm$ {st['sd']:.4f}}}"
            row_md.append(cell_md)
            row_tex.append(cell_tex)
        lbl_md = f"**{var_label}**" if var_key == "ebg_cpr_full" else var_label
        lbl_tex = (
            var_label.replace("γ̄*", r"$\bar{\gamma}^*$")
            .replace("γ", r"$\gamma$")
            .replace("β_intra", r"$\beta_{\mathrm{intra}}$")
            .replace("β_temp", r"$\beta_{\mathrm{temp}}$")
            .replace("k_pos", r"$k_{\mathrm{pos}}$")
        )
        if var_key == "ebg_cpr_full":
            lbl_tex = rf"\textbf{{{lbl_tex}}}"
        md.append(f"| {lbl_md} | {' | '.join(row_md)} |")
        tex.append(f"{lbl_tex} & {' & '.join(row_tex)} \\\\")
        if var_key == "ebg_cpr_full":
            tex.append(r"\midrule")

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    # Append detailed per-dataset metric breakdowns to Markdown
    md.extend(["", "## Per-Dataset Full Metrics", ""])
    for ds in ALL_DATASETS:
        ds_sum = all_summaries.get(ds)
        if not ds_sum:
            continue
        md.append(f"### {ds.upper()} (anchor: `{json.dumps(ds_sum['anchor'])}`)")
        md.append("")
        if ds == "kuairand":
            for pol in ("randomized", "ordinary"):
                md.append(f"#### {pol.title()} Exposure")
                md.append("| Variant | AUC | MRR | NDCG@5 | NDCG@10 | Δ% N@10 |")
                md.append("|---|---:|---:|---:|---:|---:|")
                for var_key, var_label, _ in VARIANTS:
                    if var_key not in ds_sum["variants"]:
                        continue
                    p = ds_sum["variants"][var_key][pol]
                    rel = ds_sum["delta_vs_full"][var_key][pol]["rel_ndcg10_pct"]
                    d = "—" if var_key == "ebg_cpr_full" else f"{rel:+.2f}%"
                    md.append(
                        f"| {var_label} | {p['auc']['mean']:.4f} | {p['mrr']['mean']:.4f} | "
                        f"{p['ndcg5']['mean']:.4f} | {p['ndcg10']['mean']:.4f} | {d} |"
                    )
                md.append("")
        else:
            md.append("| Variant | AUC | MRR | NDCG@5 | NDCG@10 | Hit@5 | Hit@10 | Δ% N@10 |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for var_key, var_label, _ in VARIANTS:
                if var_key not in ds_sum["variants"]:
                    continue
                v = ds_sum["variants"][var_key]
                rel = ds_sum["delta_vs_full"][var_key]["rel_ndcg10_pct"]
                d = "—" if var_key == "ebg_cpr_full" else f"{rel:+.2f}%"
                md.append(
                    f"| {var_label} | {v['AUC']['mean']:.4f} | {v['MRR']['mean']:.4f} | "
                    f"{v['NDCG@5']['mean']:.4f} | {v['NDCG@10']['mean']:.4f} | "
                    f"{v['Hit@5']['mean']:.4f} | {v['Hit@10']['mean']:.4f} | {d} |"
                )
            md.append("")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "PAPER_ABLATION_TABLE.md").write_text("\n".join(md), encoding="utf-8")
    (OUT_ROOT / "PAPER_ABLATION_TABLE.tex").write_text("\n".join(tex), encoding="utf-8")


def summarize_dataset(dataset, choice, all_var_results):
    ds_dir = OUT_ROOT / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)
    variants_out = {}
    deltas = {}

    if dataset == "kuairand":
        for var_key, _, _ in VARIANTS:
            if var_key in all_var_results:
                res_list = all_var_results[var_key]
                variants_out[var_key] = {
                    pol: _agg_kuairand([r["policies"][pol] for r in res_list])
                    for pol in ("randomized", "ordinary")
                }
        full_v = variants_out["ebg_cpr_full"]
        for var_key, stats in variants_out.items():
            deltas[var_key] = {}
            for pol in ("randomized", "ordinary"):
                b = full_v[pol]["ndcg10"]["mean"]
                c = stats[pol]["ndcg10"]["mean"]
                deltas[var_key][pol] = {
                    "delta_ndcg10": c - b,
                    "rel_ndcg10_pct": 100.0 * (c - b) / b if b else 0.0,
                }
    else:
        for var_key, _, _ in VARIANTS:
            if var_key in all_var_results:
                variants_out[var_key] = _agg_compact([r["metrics"]["metrics"] for r in all_var_results[var_key]])
        full_v = variants_out["ebg_cpr_full"]
        b_n10 = full_v["NDCG@10"]["mean"]
        b_auc = full_v["AUC"]["mean"]
        for var_key, stats in variants_out.items():
            c_n10 = stats["NDCG@10"]["mean"]
            deltas[var_key] = {
                "delta_ndcg10": c_n10 - b_n10,
                "rel_ndcg10_pct": 100.0 * (c_n10 - b_n10) / b_n10 if b_n10 else 0.0,
                "delta_auc": stats["AUC"]["mean"] - b_auc,
            }

    ds_summary = {
        "dataset": dataset,
        "anchor": choice["selected"],
        "seeds": list(DEFAULT_SEEDS),
        "variants": variants_out,
        "delta_vs_full": deltas,
    }
    (ds_dir / "ABLATION_SUMMARY_TEST.json").write_text(json.dumps(ds_summary, indent=2), encoding="utf-8")

    all_summaries = {}
    for ds in ALL_DATASETS:
        sp = OUT_ROOT / ds / "ABLATION_SUMMARY_TEST.json"
        if sp.is_file():
            all_summaries[ds] = json.loads(sp.read_text(encoding="utf-8"))
    (OUT_ROOT / "ALL_ABLATIONS_SUMMARY_TEST.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    export_paper_ablation_tables(all_summaries)
    return ds_summary


def run_self_test():
    """CPU self-test for AblatableEBGCPR: 0 params, causality, exact v5/v6/ebg equivalences, grads, bias invariance."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    num_items, num_cats = 64, 6
    topics = np.zeros(num_items + 1, dtype=np.int32)
    topics[1:] = rng.randint(1, num_cats + 1, size=num_items)
    item_counts = np.zeros(num_items + 1, dtype=np.int64)
    item_counts[1:] = rng.randint(1, 200, size=num_items)

    args = SimpleNamespace(**native.OPTIONS, device="cpu", norm_first=False)
    model = model_class()(100, num_items, args)
    seq = rng.randint(1, num_items + 1, size=(32, 16)).astype(np.int32)
    seq[:4, :8] = 0
    users = np.arange(32, dtype=np.int64)
    targets = rng.randint(1, num_items + 1, size=32).astype(np.int64)

    # 1) Strict causality
    model.eval()
    with torch.no_grad():
        seq_mut = seq.copy()
        seq_mut[:, -1] = (seq_mut[:, -1] % num_items) + 1
        s_a = model.log2feats(seq)
        s_b = model.log2feats(seq_mut)
        causal_err = float((s_a[:, -2] - s_b[:, -2]).abs().max().item())
        assert causal_err == 0.0, f"Causality violated: {causal_err}"

    # 2) Zero extra params & finite non-zero gradients across all 9 variants
    model.train()
    for var_key, _, overrides in VARIANTS:
        kw = dict(tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        kw.update(overrides)
        aux = AblatableEBGCPR(topics, item_counts, **kw)
        assert sum(p.numel() for p in aux.parameters()) == 0, f"Nonzero params on {var_key}"
        states = model.log2feats(seq)
        loss, ab_val = aux.loss(model, states, seq, users, targets)
        assert torch.isfinite(loss).item() and loss.item() > 0.0 and torch.isfinite(ab_val).item()
        loss.backward()
        assert model.item_emb.weight.grad is not None and torch.isfinite(model.item_emb.weight.grad).all()
        assert model.item_emb.weight.grad.abs().max().item() > 0.0
        model.zero_grad(set_to_none=True)

    # 3) Exact equivalences & additive bias invariance
    with torch.no_grad():
        states = model.log2feats(seq)
        ab_full = AblatableEBGCPR(topics, item_counts, tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        ebg_ref = ebg.EmpiricalBayesGaugeCPR(topics, item_counts, tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        l1, _ = ab_full.loss(model, states, seq, users, targets)
        l2, _ = ebg_ref.loss(model, states, seq, users, targets)
        eq_ebg = float((l1 - l2).abs().item())
        assert eq_ebg < 1e-6, f"EBG equivalence failed: {eq_ebg}"

        ab_t0_unif = AblatableEBGCPR(
            topics, item_counts, tau=0.0, alpha_uc=1.0, beta_intra=2.0, gauge_mode="uniform_mean", seed=0
        )
        ab_t0_f0 = AblatableEBGCPR(
            topics, item_counts, tau=0.0, alpha_uc=1.0, beta_intra=2.0, gauge_mode="fixed_0", seed=0
        )
        ebg_t0 = ebg.EmpiricalBayesGaugeCPR(topics, item_counts, tau=0.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        l_u, _ = ab_t0_unif.loss(model, states, seq, users, targets)
        l_f, _ = ab_t0_f0.loss(model, states, seq, users, targets)
        l_0, _ = ebg_t0.loss(model, states, seq, users, targets)
        eq_t0 = max(float((l_u - l_0).abs().item()), float((l_f - l_0).abs().item()))
        assert eq_t0 < 1e-6, f"tau=0 alias equivalence failed: {eq_t0}"

        ab_temp = AblatableEBGCPR(
            topics, item_counts, tau=0.0, alpha_uc=1.0, beta_intra=2.0, beta_temp=1.0, seed=0
        )
        v6_g0 = v6.DoubleGaugeSpectralRadialCL(
            topics, item_counts, hidden_units=args.hidden_units, gamma_mode="fixed_0", alpha_uc=1.0, beta_intra=2.0, beta_temp=1.0, seed=0
        )
        lt1, _ = ab_temp.loss(model, states, seq, users, targets)
        lt2, _ = v6_g0.loss(model, states, seq, users, targets)
        eq_v6_g0 = float((lt1 - lt2).abs().item())
        assert eq_v6_g0 < 1e-6, f"v6 beta_temp=1 alias equivalence failed: {eq_v6_g0}"

        # Additive bias invariance
        sampled = ab_full.sample_transitions(seq, users, targets)
        rows, poss, u_ids, x_ids, c_ids = sampled
        h = states[torch.as_tensor(rows), torch.as_tensor(poss)]
        u_t = torch.as_tensor(u_ids, dtype=torch.long)
        x_t = torch.as_tensor(x_ids, dtype=torch.long)
        c_t = torch.as_tensor(c_ids, dtype=torch.long)
        diff_u = u_t[:, None] != u_t[None, :]
        same_c = c_t[:, None] == c_t[None, :]
        diff_x = x_t[:, None] != x_t[None, :]
        intra = diff_u & same_c & diff_x
        cross = diff_u & (~same_c) & diff_x
        temp = (~diff_u) & diff_x
        a_u = torch.randn(h.size(0), 1)
        b_i = torch.randn(1, num_items + 1)

        max_bias = 0.0
        for var_key, _, overrides in VARIANTS:
            kw = dict(tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
            kw.update(overrides)
            aux = AblatableEBGCPR(topics, item_counts, **kw)
            h_rep, e_rep = aux.transform_representations(h, model.item_emb(x_t), x_t)
            sim = h_rep @ e_rep.T
            sim_sh = sim + a_u + b_i[0, x_t][None, :]
            m_o = (sim - sim.diagonal()[:, None]) + (sim - sim.diagonal()[:, None]).T
            m_s = (sim_sh - sim_sh.diagonal()[:, None]) + (sim_sh - sim_sh.diagonal()[:, None]).T
            in_m = torch.zeros_like(cross) if aux.pair_mode == "cross_only" else intra
            if aux.agg_mode == "softplus":
                lo = softplus_tilted_exchange(m_o, in_m, cross, aux.beta_intra)
                ls = softplus_tilted_exchange(m_s, in_m, cross, aux.beta_intra)
            elif aux.beta_temp > 0.0:
                lo = v6.lse_double_gauge_exchange(m_o, in_m, cross, temp, aux.beta_intra, aux.beta_temp)
                ls = v6.lse_double_gauge_exchange(m_s, in_m, cross, temp, aux.beta_intra, aux.beta_temp)
            else:
                lo = v4.lse_tilted_exchange(m_o, in_m, cross, aux.beta_intra)
                ls = v4.lse_tilted_exchange(m_s, in_m, cross, aux.beta_intra)
            max_bias = max(max_bias, float((ls - lo).abs().item()))
        assert max_bias < 1e-5, f"Bias invariance failed: {max_bias}"

    print(
        f"SELF-TEST PASSED | variants={len(VARIANTS)} extra_params=0 causal_err={causal_err:.1e} "
        f"eq_ebg={eq_ebg:.2e} eq_t0={eq_t0:.2e} eq_v6_g0={eq_v6_g0:.2e} max_bias_err={max_bias:.2e}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS), choices=ALL_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.self_test:
        run_self_test()
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "queue.log"
    label_cache = {}
    with open(log_path, "a", encoding="utf-8") as lf:
        tee_out = v3.TeeStream(sys.stdout, lf)
        tee_err = v3.TeeStream(sys.stderr, lf)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            for dataset in args.datasets:
                choice = load_dataset_choice(dataset)
                all_var_results = {}
                for var_key, _, overrides in VARIANTS:
                    cfg = build_variant_cfg(choice, overrides)
                    all_var_results[var_key] = [
                        run_ablation_seed(dataset, seed, var_key, cfg, label_cache) for seed in args.seeds
                    ]
                summarize_dataset(dataset, choice, all_var_results)


if __name__ == "__main__":
    main()
