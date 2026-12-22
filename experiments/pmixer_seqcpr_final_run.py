"""Standalone runner for SeqCPR final model with exact 7-trial VALID selection (TUNING_SEED=26112111)."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import official_sasrec as native
import pmixer_dgsr_v6_run as v6
import pmixer_sh_cpr_run as v3
import pmixer_sh_cpr_suite as suite
import pmixer_ssl_run as runner
import pmixer_uc_cpr_v4_run as v4
import pmixer_uc_cpr_v5_valid_run as v5
from official_cpr_data import digest
from pmixer_sasrec_fit_speed import model_class
from standard_ssl_rank import METRICS as RANK_METRICS


OUT_ROOT = HERE / "ebg_cpr_final_runs"
VARIANT_NAME = "ebg_cpr_final"
TUNING_SEED = 26112111
DEFAULT_SEEDS = (26112103, 26112104, 26112105)
ALL_DATASETS = ("sports", "beauty", "yelp", "kuairand", "ml1m")
BASE_SCALE = 4.5
K_POS = 8
TAU_GRID = (0.0, 20.0, 50.0, 150.0)
ALPHA_GRID = (0.5, 1.0, 1.5)
BETA_GRID = (1.0, 2.0)
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 2.0


def trial_tag(tau, alpha_uc, beta_intra):
    return f"t{float(tau):g}_a{float(alpha_uc):g}_b{float(beta_intra):g}"


class EmpiricalBayesGaugeCPR(nn.Module):
    """Zero-extra-parameter Empirical-Bayes degree-adaptive radial gauge + single-term tilted cross-user CPR."""

    def __init__(
        self,
        topics,
        item_counts,
        tau=50.0,
        alpha_uc=1.0,
        beta_intra=2.0,
        base_scale=BASE_SCALE,
        k_pos=K_POS,
        seed=0,
    ):
        super().__init__()
        if float(tau) < 0.0:
            raise ValueError(f"tau must be nonnegative, got {tau}")
        if float(beta_intra) <= 0.0:
            raise ValueError(f"beta_intra must be positive, got {beta_intra}")

        cnt = np.asarray(item_counts, dtype=np.float32)
        if cnt.ndim != 1 or len(cnt) < 2:
            raise ValueError(f"Expected 1D item_counts with padding slot 0, got shape {cnt.shape}")

        self.topics = np.asarray(topics, dtype=np.int32)
        self.tau = float(tau)
        self.alpha_uc = float(alpha_uc)
        self.beta_intra = float(beta_intra)
        self.base_scale = float(base_scale)
        self.k_pos = int(k_pos)
        self.rng = np.random.RandomState(int(seed) + 29)

        if self.tau == 0.0:
            gamma_arr = np.zeros_like(cnt, dtype=np.float32)
            gamma_h = 0.0
        else:
            gamma_arr = self.tau / (self.tau + np.maximum(cnt, 0.0))
            gamma_arr[0] = 1.0
            weights = np.maximum(cnt[1:], 0.0)
            w_sum = float(weights.sum())
            gamma_h = float((gamma_arr[1:] * weights).sum() / w_sum) if w_sum > 0.0 else 1.0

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
        """Apply Empirical-Bayes degree-adaptive radial gauge (pure Euclidean at tau=0)."""
        if self.tau == 0.0:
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
        intra_mask = diff_user & same_cat & diff_item
        cross_mask = diff_user & (~same_cat) & diff_item

        if self.alpha_uc > 0.0 and (intra_mask.any() or cross_mask.any()):
            h_rep, e_rep = self.transform_representations(h, item_embedding(x_t), x_t)
            sim_mat = h_rep @ e_rep.T
            d_item = sim_mat - sim_mat.diagonal()[:, None]
            m_item = d_item + d_item.T
            loss_ebg = v4.lse_tilted_exchange(m_item, intra_mask, cross_mask, self.beta_intra)
        else:
            loss_ebg = h.new_zeros(())

        total = self.alpha_uc * loss_ebg
        return total, loss_ebg.detach()


def train_fit_valid(dataset, seed, tau, alpha_uc, beta_intra, *, base_scale=BASE_SCALE, k_pos=K_POS):
    """Run 5 epochs FIT + VALID NDCG@10 selection without touching TEST."""
    tape, data_dir, kind = suite.get_runtime(dataset)
    train, spec = tape.load()
    _, items = runner.dimensions(dataset, spec)
    excluded = tape.blocked(train)
    item_counts = np.bincount(train["targets"].astype(np.int64, copy=False), minlength=items + 1)

    model = runner.build_model(dataset, spec, "ours", seed)
    aux = EmpiricalBayesGaugeCPR(
        train["categories"],
        item_counts=item_counts,
        tau=tau,
        alpha_uc=alpha_uc,
        beta_intra=beta_intra,
        base_scale=base_scale,
        k_pos=k_pos,
        seed=seed,
    ).cuda()
    assert sum(p.numel() for p in aux.parameters()) == 0
    optimizer = torch.optim.Adam(list(model.parameters()), lr=native.OPTIONS["lr"], betas=(0.9, 0.98))

    fit_rng = np.random.RandomState(seed)
    steps = 0
    curve_ndcg10 = []
    curve_auc = []
    best_weights = None
    started = perf_counter()

    print(
        f"FIT {dataset} tau={tau:g} gamma_h={aux.gamma_h:.4f} alpha_uc={alpha_uc:g} "
        f"beta_intra={beta_intra:g} k_pos={k_pos} seed={seed} targets={len(train['targets'])} "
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
            aux_loss, ebg_val = aux.loss(model, states, seq, users, targets)
            loss = main_loss + aux_loss
            loss.backward()
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 1000 == 0:
                print(
                    f"Epoch {epoch} update {steps} loss {loss.item():.6f} "
                    f"(main={main_loss.item():.4f}, ebg={ebg_val.item():.4f})",
                    flush=True,
                )
        if not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite loss on {dataset} seed={seed} ({tau}, {alpha_uc}, {beta_intra})")

        measured = tape.valid(model, spec)
        if dataset == "kuairand":
            val_ndcg10 = float(measured)
            val_auc = None
            auc_str = "N/A"
        else:
            val_ndcg10 = float(measured["metrics"]["NDCG@10"])
            val_auc = float(measured["metrics"]["AUC"])
            auc_str = f"{val_auc:.6f}"
        if not curve_ndcg10 or val_ndcg10 > max(curve_ndcg10):
            best_weights = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        curve_ndcg10.append(val_ndcg10)
        if val_auc is not None:
            curve_auc.append(val_auc)
        print(
            f"VALID epoch {epoch} NDCG@10 {val_ndcg10:.8f} AUC {auc_str} "
            f"elapsed {perf_counter() - started:.1f}s",
            flush=True,
        )

    best_epoch = 1 + int(np.argmax(curve_ndcg10))
    return SimpleNamespace(
        model=model,
        spec=spec,
        data_dir=data_dir,
        kind=kind,
        best_weights=best_weights,
        best_epoch=best_epoch,
        valid_ndcg10=curve_ndcg10,
        valid_best_ndcg10=max(curve_ndcg10),
        valid_auc=curve_auc if curve_auc else None,
        updates=steps,
        elapsed_seconds=perf_counter() - started,
        gamma_h=aux.gamma_h,
    )


def plan_and_tune(eval_fn):
    """Execute exact 7-trial 3-stage sequential VALID coordinate selection."""
    cache = {}
    history = []

    def probe(tau, alpha_uc, beta_intra, stage):
        key = (float(tau), float(alpha_uc), float(beta_intra))
        if key not in cache:
            score, meta = eval_fn(float(tau), float(alpha_uc), float(beta_intra), stage)
            cache[key] = (float(score), meta)
            history.append(
                {
                    "stage": stage,
                    "tau": key[0],
                    "alpha_uc": key[1],
                    "beta_intra": key[2],
                    "valid_best_ndcg10": float(score),
                    **meta,
                }
            )
        return cache[key][0]

    # Stage 1: tau in {0, 20, 50, 150} (4 trials)
    s1 = [(t, probe(t, DEFAULT_ALPHA, DEFAULT_BETA, "stage1_tau")) for t in TAU_GRID]
    best_tau = max(s1, key=lambda x: x[1])[0]

    # Stage 2: alpha_uc in {0.5, 1.0, 1.5} (+2 trials, reusing DEFAULT_ALPHA=1.0)
    s2 = [(a, probe(best_tau, a, DEFAULT_BETA, "stage2_alpha")) for a in ALPHA_GRID]
    best_alpha = max(s2, key=lambda x: x[1])[0]

    # Stage 3: beta_intra in {1.0, 2.0} (+1 trial, reusing DEFAULT_BETA=2.0)
    s3 = [(b, probe(best_tau, best_alpha, b, "stage3_beta")) for b in BETA_GRID]
    best_beta, best_score = max(s3, key=lambda x: x[1])

    selected_gamma_h = cache[(float(best_tau), float(best_alpha), float(best_beta))][1].get("gamma_h")
    return {
        "selected": {
            "tau": float(best_tau),
            "alpha_uc": float(best_alpha),
            "beta_intra": float(best_beta),
            "gamma_h": selected_gamma_h,
            "base_scale": BASE_SCALE,
            "k_pos": K_POS,
        },
        "best_valid_ndcg10": float(best_score),
        "trial_count": len(history),
        "trials": history,
    }


def tune_dataset(dataset):
    """Run exact 7-trial VALID selection on TUNING_SEED without ever opening TEST."""
    tuning_dir = OUT_ROOT / dataset / "tuning"
    choice_path = tuning_dir / "CHOICE.json"
    if choice_path.is_file():
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
        print(
            f"[SKIP TUNING] {dataset} already has CHOICE.json -> {json.dumps(choice['selected'])} "
            f"(VALID N@10={choice['best_valid_ndcg10']:.6f})",
            flush=True,
        )
        return choice

    tuning_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== 7-TRIAL VALID TUNING ({dataset.upper()}, tuning_seed={TUNING_SEED}) ===", flush=True)

    def eval_trial(tau, alpha_uc, beta_intra, stage):
        tag = trial_tag(tau, alpha_uc, beta_intra)
        tdir = tuning_dir / tag
        tdir.mkdir(parents=True, exist_ok=True)
        res_path = tdir / "VALID_RESULT.json"
        if res_path.is_file():
            payload = json.loads(res_path.read_text(encoding="utf-8"))
            print(
                f"[SKIP TRIAL] {dataset} {tag} VALID N@10={payload['valid_best_ndcg10']:.6f}",
                flush=True,
            )
            return payload["valid_best_ndcg10"], {
                "tag": tag,
                "best_epoch": payload["best_epoch"],
                "gamma_h": payload["gamma_h"],
            }
        run = train_fit_valid(dataset, TUNING_SEED, tau, alpha_uc, beta_intra)
        payload = {
            "dataset": dataset,
            "stage": stage,
            "tag": tag,
            "tuning_seed": TUNING_SEED,
            "tau": tau,
            "alpha_uc": alpha_uc,
            "beta_intra": beta_intra,
            "gamma_h": run.gamma_h,
            "base_scale": BASE_SCALE,
            "k_pos": K_POS,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "valid_ndcg10": run.valid_ndcg10,
            "valid_auc": run.valid_auc,
            "updates": run.updates,
            "elapsed_seconds": run.elapsed_seconds,
            "test_used_for_selection": False,
        }
        res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return run.valid_best_ndcg10, {
            "tag": tag,
            "best_epoch": run.best_epoch,
            "gamma_h": run.gamma_h,
        }

    summary = plan_and_tune(eval_trial)
    choice = {
        "dataset": dataset,
        "variant": VARIANT_NAME,
        "tuning_seed": TUNING_SEED,
        "grids": {"tau": list(TAU_GRID), "alpha_uc": list(ALPHA_GRID), "beta_intra": list(BETA_GRID)},
        "base_scale": BASE_SCALE,
        "k_pos": K_POS,
        "test_used_for_selection": False,
        **summary,
    }
    choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print(
        f"SELECTED {dataset.upper()} ({choice['trial_count']} trials, seed={TUNING_SEED}): "
        f"{json.dumps(choice['selected'])} | VALID N@10={choice['best_valid_ndcg10']:.6f}",
        flush=True,
    )
    return choice


def _prior_version_roots(dataset):
    return (
        (HERE / "sh_cpr_runs" / dataset / suite.V3_VARIANT, suite.V3_VARIANT),
        (v4.OUT_ROOT / dataset / v4.DEFAULT_VARIANT, v4.DEFAULT_VARIANT),
        (v5.OUT_ROOT / dataset / "selected", v5.VARIANT_NAME),
        (v6.OUT_ROOT / dataset / v6.FULL_VARIANT, v6.FULL_VARIANT),
    )


def print_compact_final_comparison(dataset, seed, selected_cfg, own_metrics):
    print(f"--- SAME-SEED TEST COMPARISON ({dataset}, seed={seed}) ---", flush=True)
    for arm in ("base", "ours", "cl4srec", "iclrec"):
        p = HERE / "pmixer_runs" / dataset / arm / "runs" / f"seed-{seed}" / "TEST_RESULT.json"
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))["metrics"]["metrics"]
            print(
                f"  {arm:<28} AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} "
                f"N@5={m['NDCG@5']:.4f} N@10={m['NDCG@10']:.4f} H@10={m['Hit@10']:.4f}",
                flush=True,
            )
    for folder, name in _prior_version_roots(dataset):
        p = folder / f"seed-{seed}" / "TEST_RESULT.json"
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))["metrics"]["metrics"]
            print(
                f"  {name:<28} AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} "
                f"N@5={m['NDCG@5']:.4f} N@10={m['NDCG@10']:.4f} H@10={m['Hit@10']:.4f}",
                flush=True,
            )
    m = own_metrics["metrics"]
    tag = trial_tag(selected_cfg["tau"], selected_cfg["alpha_uc"], selected_cfg["beta_intra"])
    lbl = f"{VARIANT_NAME}({tag})"
    print(
        f"  {lbl:<28} AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} "
        f"N@5={m['NDCG@5']:.4f} N@10={m['NDCG@10']:.4f} H@10={m['Hit@10']:.4f}",
        flush=True,
    )


def print_kuairand_final_comparison(own_payload, *, is_summary=False):
    eight_path = HERE / "pmixer_runs" / "kuairand" / "EIGHT_METHOD_POLICIES_RESULT.json"
    eight = json.loads(eight_path.read_text(encoding="utf-8")) if eight_path.is_file() else None
    header = "3-SEED SUMMARY" if is_summary else f"SEED={own_payload['seed']}"
    print(f"--- KUAIRAND TEST COMPARISON ({header}) ---", flush=True)
    for policy in ("randomized", "ordinary"):
        print(f"  [{policy}]", flush=True)
        if eight is not None:
            means = eight["full_policy"][policy]["mean_and_seed_sd"]
            for arm in ("base", "ours", "cl4srec", "iclrec"):
                if arm in means:
                    m = means[arm]
                    print(
                        f"    {arm:<28} (3-seed) | AUC={m['auc']['mean']:.4f} MRR={m['mrr']['mean']:.4f} "
                        f"N@5={m['ndcg5']['mean']:.4f} N@10={m['ndcg10']['mean']:.4f}",
                        flush=True,
                    )
        for root, name in _prior_version_roots("kuairand"):
            if is_summary:
                sp = root / "SUMMARY_TEST.json"
                if sp.is_file():
                    m = json.loads(sp.read_text(encoding="utf-8"))[policy]
                    print(
                        f"    {name:<28} (n={m['n']})     | AUC={m['auc']['mean']:.4f} MRR={m['mrr']['mean']:.4f} "
                        f"N@5={m['ndcg5']['mean']:.4f} N@10={m['ndcg10']['mean']:.4f}",
                        flush=True,
                    )
            else:
                sp = root / f"seed-{own_payload['seed']}" / "TEST_RESULT.json"
                if sp.is_file():
                    m = json.loads(sp.read_text(encoding="utf-8"))["policies"][policy]
                    print(
                        f"    {name:<28} (1-seed) | AUC={m['auc']:.4f} MRR={m['mrr']:.4f} "
                        f"N@5={m['ndcg5']:.4f} N@10={m['ndcg10']:.4f}",
                        flush=True,
                    )
        if is_summary:
            m = own_payload[policy]
            print(
                f"    {VARIANT_NAME:<28} (n={m['n']})     | AUC={m['auc']['mean']:.4f} MRR={m['mrr']['mean']:.4f} "
                f"N@5={m['ndcg5']['mean']:.4f} N@10={m['ndcg10']['mean']:.4f}",
                flush=True,
            )
        else:
            m = own_payload["policies"][policy]
            print(
                f"    {VARIANT_NAME:<28} (1-seed) | AUC={m['auc']:.4f} MRR={m['mrr']:.4f} "
                f"N@5={m['ndcg5']:.4f} N@10={m['ndcg10']:.4f}",
                flush=True,
            )


def run_selected_seed(dataset, seed, choice, label_cache):
    sel = choice["selected"]
    seed_dir = OUT_ROOT / dataset / "selected" / f"seed-{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    test_path = seed_dir / "TEST_RESULT.json"
    ckpt_meta_path = seed_dir / "CHECKPOINT.json"
    weights_path = seed_dir / "BEST.pt"

    if test_path.is_file():
        print(f"[SKIP] {dataset} {VARIANT_NAME} seed={seed} already has TEST_RESULT.json", flush=True)
        payload = json.loads(test_path.read_text(encoding="utf-8"))
        if dataset == "kuairand":
            print_kuairand_final_comparison(payload, is_summary=False)
        else:
            print_compact_final_comparison(dataset, seed, sel, payload["metrics"])
        return payload

    run = train_fit_valid(dataset, seed, sel["tau"], sel["alpha_uc"], sel["beta_intra"])
    pending_pt = weights_path.with_suffix(".pending")
    torch.save(run.best_weights, pending_pt)
    pending_pt.replace(weights_path)

    ckpt_meta = {
        "dataset": dataset,
        "variant": VARIANT_NAME,
        "seed": seed,
        "tuning_seed": choice["tuning_seed"],
        **sel,
        "gamma_h": run.gamma_h,
        "best_epoch": run.best_epoch,
        "valid_ndcg10": run.valid_ndcg10,
        "valid_auc": run.valid_auc,
        "updates": run.updates,
        "elapsed_seconds": run.elapsed_seconds,
        "weights_sha256": digest(weights_path),
    }
    ckpt_meta_path.write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")

    # Restore best VALID checkpoint and evaluate TEST strictly once
    run.model.load_state_dict(run.best_weights, strict=True)
    if run.kind == "kuairand":
        policies = suite.evaluate_kuairand_test(run.model, seed_dir, seed, VARIANT_NAME, label_cache)
        test_payload = {
            "dataset": dataset,
            "variant": VARIANT_NAME,
            "seed": seed,
            **sel,
            "gamma_h": run.gamma_h,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "policies": policies,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        r_m, o_m = policies["randomized"], policies["ordinary"]
        print(
            f"TEST kuairand {VARIANT_NAME} seed={seed} (best_epoch={run.best_epoch}) | "
            f"RAND[AUC={r_m['auc']:.4f} MRR={r_m['mrr']:.4f} N@5={r_m['ndcg5']:.4f} N@10={r_m['ndcg10']:.4f}] | "
            f"ORD[AUC={o_m['auc']:.4f} MRR={o_m['mrr']:.4f} N@5={o_m['ndcg5']:.4f} N@10={o_m['ndcg10']:.4f}]",
            flush=True,
        )
        print_kuairand_final_comparison(test_payload, is_summary=False)
    else:
        test_metrics = v3.evaluate_sealed_test(run.model, run.spec, run.data_dir)
        test_payload = {
            "dataset": dataset,
            "variant": VARIANT_NAME,
            "seed": seed,
            **sel,
            "gamma_h": run.gamma_h,
            "best_epoch": run.best_epoch,
            "valid_best_ndcg10": run.valid_best_ndcg10,
            "metrics": test_metrics,
            "checkpoint_sha256": digest(ckpt_meta_path),
            "weights_sha256": digest(weights_path),
        }
        test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
        m = test_metrics["metrics"]
        print(
            f"TEST {dataset} {VARIANT_NAME} seed={seed} (best_epoch={run.best_epoch}) | "
            f"AUC={m['AUC']:.4f} MRR={m['MRR']:.4f} N@5={m['NDCG@5']:.4f} "
            f"N@10={m['NDCG@10']:.4f} Hit@5={m['Hit@5']:.4f} Hit@10={m['Hit@10']:.4f}",
            flush=True,
        )
        print_compact_final_comparison(dataset, seed, sel, test_metrics)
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


def _update_all_datasets_summary():
    all_out = {}
    for ds in ALL_DATASETS:
        sp = OUT_ROOT / ds / "selected" / "SUMMARY_TEST.json"
        if sp.is_file():
            all_out[ds] = json.loads(sp.read_text(encoding="utf-8"))
    (OUT_ROOT / "ALL_DATASETS_SUMMARY_TEST.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")


def summarize_final(dataset, seeds, choice, seed_results):
    sel_dir = OUT_ROOT / dataset / "selected"
    sel_dir.mkdir(parents=True, exist_ok=True)
    if dataset == "kuairand":
        summary = {
            "dataset": "kuairand",
            "variant": VARIANT_NAME,
            "selected": choice["selected"],
            "tuning_seed": choice["tuning_seed"],
            "seeds": list(seeds),
        }
        for pol in ("randomized", "ordinary"):
            vals = [r["policies"][pol] for r in seed_results]
            summary[pol] = {
                metric: {
                    "mean": mean(v[metric] for v in vals),
                    "sd": stdev(v[metric] for v in vals) if len(vals) > 1 else 0.0,
                }
                for metric in suite.KR_METRICS
            }
            summary[pol]["n"] = len(vals)
        eight_path = HERE / "pmixer_runs" / "kuairand" / "EIGHT_METHOD_POLICIES_RESULT.json"
        if eight_path.is_file():
            eight = json.loads(eight_path.read_text(encoding="utf-8"))
            summary["baselines"] = {
                pol: eight["full_policy"][pol]["mean_and_seed_sd"] for pol in ("randomized", "ordinary")
            }
        for root, name in _prior_version_roots("kuairand"):
            sp = root / "SUMMARY_TEST.json"
            if sp.is_file():
                s = json.loads(sp.read_text(encoding="utf-8"))
                summary[name] = {pol: s[pol] for pol in ("randomized", "ordinary")}
        (sel_dir / "SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print_kuairand_final_comparison(summary, is_summary=True)
        _update_all_datasets_summary()
        return summary

    rows = {}
    for arm in v3.LEADERBOARD_ARMS:
        vals = []
        for seed in seeds:
            p = HERE / "pmixer_runs" / dataset / arm / "runs" / f"seed-{seed}" / "TEST_RESULT.json"
            if p.is_file():
                vals.append(json.loads(p.read_text(encoding="utf-8"))["metrics"]["metrics"])
        if vals:
            rows[arm] = _agg_compact(vals)
    for root, name in _prior_version_roots(dataset):
        vals = []
        for seed in seeds:
            p = root / f"seed-{seed}" / "TEST_RESULT.json"
            if p.is_file():
                vals.append(json.loads(p.read_text(encoding="utf-8"))["metrics"]["metrics"])
        if vals:
            rows[name] = _agg_compact(vals)
    rows[VARIANT_NAME] = _agg_compact([r["metrics"]["metrics"] for r in seed_results])

    summary = {
        "dataset": dataset,
        "variant": VARIANT_NAME,
        "selected": choice["selected"],
        "tuning_seed": choice["tuning_seed"],
        "seeds": list(seeds),
        "leaderboard": rows,
    }
    (sel_dir / "SUMMARY_TEST.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== SeqCPR FINAL TEST LEADERBOARD ({dataset.upper()}, {len(seeds)} seeds, selected={json.dumps(choice['selected'])}) ===",
        flush=True,
    )
    for name, stats in rows.items():
        print(
            f"{name:<28} n={stats['AUC']['n']} | "
            f"AUC={stats['AUC']['mean']:.4f} MRR={stats['MRR']['mean']:.4f} "
            f"N@5={stats['NDCG@5']['mean']:.4f} N@10={stats['NDCG@10']['mean']:.4f} "
            f"H@5={stats['Hit@5']['mean']:.4f} H@10={stats['Hit@10']['mean']:.4f}",
            flush=True,
        )
    print("", flush=True)
    _update_all_datasets_summary()
    return summary


def run_self_test():
    """CPU unit test: causality, 0 extra params, gradients, bias invariance, v5/v6 equivalence, monotonicity, 7-trial planner."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    num_items = 64
    num_cats = 6
    topics = np.zeros(num_items + 1, dtype=np.int32)
    topics[1:] = rng.randint(1, num_cats + 1, size=num_items)
    item_counts = np.zeros(num_items + 1, dtype=np.int64)
    item_counts[1:] = rng.randint(1, 300, size=num_items)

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
        s_orig = model.log2feats(seq)
        s_mut = model.log2feats(seq_mut)
        causal_err = (s_orig[:, -2] - s_mut[:, -2]).abs().max().item()
        assert causal_err == 0.0, f"Causality violated: {causal_err}"

    # 2) Zero extra params & finite gradients across all TAU_GRID x BETA_GRID + monotonicity check
    model.train()
    for tau in TAU_GRID:
        for beta in BETA_GRID:
            aux = EmpiricalBayesGaugeCPR(
                topics, item_counts=item_counts, tau=tau, alpha_uc=1.0, beta_intra=beta, seed=0
            )
            extra_params = sum(p.numel() for p in aux.parameters())
            assert extra_params == 0, f"Expected 0 extra params, got {extra_params}"
            if tau > 0.0:
                deg_order = np.argsort(item_counts[1:])
                g_sorted = aux.gamma_item[1:].numpy()[deg_order]
                c_sorted = item_counts[1:][deg_order]
                diffs = np.diff(g_sorted)
                c_diffs = np.diff(c_sorted)
                assert np.all(diffs[c_diffs > 0] < 0.0), f"Non-monotonic gamma_item for tau={tau}"
            states = model.log2feats(seq)
            loss, l_ebg = aux.loss(model, states, seq, users, targets)
            assert torch.isfinite(loss).item() and loss.item() > 0.0 and torch.isfinite(l_ebg).item()
            loss.backward()
            assert model.item_emb.weight.grad is not None and torch.isfinite(model.item_emb.weight.grad).all()
            assert model.attention_layers[0].in_proj_weight.grad is not None
            assert torch.isfinite(model.attention_layers[0].in_proj_weight.grad).all()
            model.zero_grad(set_to_none=True)

    # 3) Exact additive bias invariance + equivalence at tau=0 (vs v5 g=0) & tau=50 (vs v6 A-only)
    bias_errs = {}
    with torch.no_grad():
        states = model.log2feats(seq)
        aux_ref = EmpiricalBayesGaugeCPR(
            topics, item_counts=item_counts, tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0
        )
        sampled = aux_ref.sample_transitions(seq, users, targets)
        assert sampled is not None
        rows, poss, u_ids, x_ids, c_ids = sampled
        h = states.detach()[torch.as_tensor(rows), torch.as_tensor(poss)]
        u_t = torch.as_tensor(u_ids, dtype=torch.long)
        x_t = torch.as_tensor(x_ids, dtype=torch.long)
        c_t = torch.as_tensor(c_ids, dtype=torch.long)

        diff_user = u_t[:, None] != u_t[None, :]
        same_cat = c_t[:, None] == c_t[None, :]
        diff_item = x_t[:, None] != x_t[None, :]
        intra_mask = diff_user & same_cat & diff_item
        cross_mask = diff_user & (~same_cat) & diff_item

        a_u = torch.randn(h.size(0), 1)
        b_item = torch.randn(1, num_items + 1)

        for tau in TAU_GRID:
            aux_t = EmpiricalBayesGaugeCPR(
                topics, item_counts=item_counts, tau=tau, alpha_uc=1.0, beta_intra=2.0, seed=0
            )
            h_rep, e_rep = aux_t.transform_representations(h, model.item_emb(x_t), x_t)
            sim = h_rep @ e_rep.T
            sim_sh = sim + a_u + b_item[0, x_t][None, :]
            d_o = sim - sim.diagonal()[:, None]
            d_s = sim_sh - sim_sh.diagonal()[:, None]
            lo = v4.lse_tilted_exchange(d_o + d_o.T, intra_mask, cross_mask, 2.0)
            ls = v4.lse_tilted_exchange(d_s + d_s.T, intra_mask, cross_mask, 2.0)
            err = (ls - lo).abs().item()
            assert err < 1e-5, f"Bias invariance failed for tau={tau}: {err}"
            bias_errs[tau] = err

        v5_g0 = v5.SingleTermAdaptiveUCCPR(topics, gamma=0.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        ebg_t0 = EmpiricalBayesGaugeCPR(topics, item_counts=item_counts, tau=0.0, alpha_uc=1.0, beta_intra=2.0, seed=0)
        l_v5, _ = v5_g0.loss(model, states, seq, users, targets)
        l_t0, _ = ebg_t0.loss(model, states, seq, users, targets)
        eq_v5_g0 = (l_v5 - l_t0).abs().item()
        assert eq_v5_g0 < 1e-6, f"tau=0 equivalence vs v5 failed: {eq_v5_g0}"

        v6_aonly = v6.DoubleGaugeSpectralRadialCL(
            topics,
            item_counts=item_counts,
            hidden_units=args.hidden_units,
            gamma_mode="degree_adaptive",
            alpha_uc=1.0,
            beta_intra=2.0,
            beta_temp=0.0,
            seed=0,
        )
        ebg_t50 = EmpiricalBayesGaugeCPR(
            topics, item_counts=item_counts, tau=50.0, alpha_uc=1.0, beta_intra=2.0, seed=0
        )
        l_v6, _ = v6_aonly.loss(model, states, seq, users, targets)
        l_t50, _ = ebg_t50.loss(model, states, seq, users, targets)
        eq_v6_aonly = (l_v6 - l_t50).abs().item()
        assert eq_v6_aonly < 1e-6, f"tau=50 equivalence vs v6 Cand-A-only failed: {eq_v6_aonly}"

    # 4) Verify 3-stage planner executes exact 7 unique trials
    seen = set()

    def mock_eval(t, a, b, stage):
        key = (t, a, b)
        assert key not in seen, f"Duplicate trial scheduled: {key}"
        seen.add(key)
        score = 0.2 - 0.001 * abs(t - 20.0) - 0.01 * abs(a - 1.5) - 0.005 * abs(b - 1.0)
        return score, {"tag": trial_tag(t, a, b), "gamma_h": float(t / (t + 25.0)) if t > 0 else 0.0}

    plan_res = plan_and_tune(mock_eval)
    assert plan_res["trial_count"] == 7 and len(seen) == 7, f"Expected 7 unique trials, got {plan_res['trial_count']}"
    assert (
        plan_res["selected"]["tau"] == 20.0
        and plan_res["selected"]["alpha_uc"] == 1.5
        and plan_res["selected"]["beta_intra"] == 1.0
    )

    print(
        f"SELF-TEST PASSED | extra_params=0 causal_err={causal_err:.1e} "
        f"bias_t0={bias_errs[0.0]:.2e} bias_t20={bias_errs[20.0]:.2e} "
        f"bias_t50={bias_errs[50.0]:.2e} bias_t150={bias_errs[150.0]:.2e} "
        f"eq_v5_g0={eq_v5_g0:.2e} eq_v6_aonly={eq_v6_aonly:.2e} planned_trials={plan_res['trial_count']}",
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
                choice = tune_dataset(dataset)
                seed_results = []
                for seed in args.seeds:
                    res = run_selected_seed(dataset, seed, choice, label_cache)
                    seed_results.append(res)
                summarize_final(dataset, args.seeds, choice, seed_results)


if __name__ == "__main__":
    main()
